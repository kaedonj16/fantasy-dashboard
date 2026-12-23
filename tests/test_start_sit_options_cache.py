"""Tests for the Start/Sit options response cache, the per-row
bundle/live split, and the Lineup Lab single-flight + Redis client reuse.

The options endpoint used to re-run the full ~1,300-line build on every
call while the Lineup Lab served a comparable payload from a three-tier
cache. /api/start-sit-options now goes through _get_start_sit_options:
an in-process tier keyed by (league, season, viewer, week, ctx
signature, profile-inputs signature, guests) with a per-entry TTL
(300s, 30s while a game of the week is live) plus a Redis shared tier
mirroring the Lab's envelope. Bundles also apply per row now: a guest
or a DEF no longer forces the whole roster onto the live path.
"""

import threading
import time

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


WEEK = 5
PROJ = {"rb1": 20.0, "rb2": 14.0, "rb3": 11.0, "rb4": 8.0, "qb1": 22.0,
        "rbR": 17.0, "rbF": 9.0, "NO": 9.5}
NAMES = {"rb1": "Runner One", "rb2": "Runner Two", "rb3": "Runner Three",
         "rb4": "Runner Four", "qb1": "Quarter Back", "rbR": "Rival Runner",
         "rbF": "Free Runner"}
TEAMS = {"rb1": "KC", "rb2": "BUF", "rb3": "MIA", "rb4": "DEN",
         "qb1": "KC", "rbR": "DAL", "rbF": "NYJ"}
POS = {p: ("QB" if p in ("qb1",) else "RB") for p in NAMES}
SCHED = [{"home": "KC", "away": "BUF"}, {"home": "MIA", "away": "DEN"},
         {"home": "DAL", "away": "NYJ"}, {"home": "GB", "away": "CHI"}]
LIVE_SCHED = [{"home": "KC", "away": "BUF", "gameStatusCode": "1"}]

BASE = "/api/start-sit-options?platform=sleeper&league_id=L1&season=2026"


def _ss_ctx(viewer_roster_id=1, with_def=False):
    idx = {p: {"pos": POS[p], "position": POS[p], "team": TEAMS[p],
               "full_name": NAMES[p], "name": NAMES[p], "injury_status": ""}
           for p in NAMES}
    roster = ["rb1", "rb2", "rb3", "rb4", "qb1"] + (["NO"] if with_def else [])
    positions = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "BN", "BN", "BN"]
    if with_def:
        positions.append("DEF")
    return {
        "viewer": {"viewer_roster_id": viewer_roster_id},
        "current_week": WEEK,
        "rosters": [
            {"roster_id": 1, "owner_id": "me-user",
             "players": roster,
             "reserve": [], "taxi": [], "metadata": {"team_name": "My Team"}},
            {"roster_id": 2, "owner_id": "rival-user", "players": ["rbR"],
             "reserve": [], "taxi": [], "metadata": {"team_name": "Rival Team"}},
        ],
        "users": [{"user_id": "me-user", "display_name": "Kaedon"},
                  {"user_id": "rival-user", "display_name": "Rival Rick"}],
        "players_index": idx,
        "players": idx,
        "roster_positions": positions,
        "scoring_settings": {},
        "raw_scoring_settings": {},
        "proj_by_week": {WEEK: {"projections": dict(PROJ)}},
    }


@pytest.fixture
def ss_env(offline_client, monkeypatch):
    """Options route wired to the fixture ctx, with a counting builder."""
    import app as appmod
    import data_building.start_score_bundle as bundle_mod
    import data_building.weekly_metrics as wm_mod
    import utils.game_conditions as gc_mod
    import utils.utils as uu_mod

    appmod._SS_OPTIONS_CACHE.clear()
    appmod._SS_STRIP_CACHE.clear()
    monkeypatch.setattr(appmod, "_session_signed_in", lambda: True)
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: _ss_ctx())
    rows = [{"id": p, "name": NAMES[p], "position": POS[p], "team": TEAMS[p],
             "value": 5000, "sf_value": 5000, "pos_rank_label": "RB1"}
            for p in NAMES]
    monkeypatch.setattr(appmod, "get_model_value_table_cached",
                        lambda *a, **k: rows)
    monkeypatch.setattr(appmod, "_matchup_rank_table",
                        lambda *a, **k: ({}, 32, None, None))
    monkeypatch.setattr(appmod, "_fpts_against_effective", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_load_team_play_volume", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_season_weekstat_points",
                        lambda *a, **k: ((), ()))
    monkeypatch.setattr(appmod, "_load_season_weekly_points", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_load_season_snap_totals", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "build_projections_by_week", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "start_score_pos_anchors", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_oline_for_player", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "_ss_game_env", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "_ss_qb_situation", lambda *a, **k: None)
    monkeypatch.setattr(bundle_mod, "variant_for_exact_scoring",
                        lambda *a, **k: None)
    monkeypatch.setattr(bundle_mod, "load_start_score_bundles",
                        lambda *a, **k: {})
    monkeypatch.setattr(wm_mod, "get_usage_trends", lambda *a, **k: {})
    monkeypatch.setattr(gc_mod, "build_week_conditions", lambda *a, **k: {})
    monkeypatch.setattr(uu_mod, "load_week_projection", lambda *a, **k: {})
    monkeypatch.setattr(uu_mod, "load_week_sched", lambda *a, **k: list(SCHED))
    builds = {"n": 0}
    _orig_build = appmod._build_start_sit_options

    def _counting(*a, **k):
        builds["n"] += 1
        return _orig_build(*a, **k)

    monkeypatch.setattr(appmod, "_build_start_sit_options", _counting)
    yield offline_client, builds
    appmod._SS_OPTIONS_CACHE.clear()
    appmod._SS_STRIP_CACHE.clear()


def _rb_rows(payload):
    return {p["player_id"]: p for p in payload["positions"]["RB"]}


# ── Response cache ────────────────────────────────────────────────────────

def test_repeat_request_serves_from_cache_without_rebuild(ss_env):
    client, builds = ss_env
    r1 = client.get(BASE)
    r2 = client.get(BASE)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.get_json() == r2.get_json()
    assert builds["n"] == 1
    # A different guest set is a different entry, not a cache collision.
    r3 = client.get(BASE + "&guests=rbF")
    assert r3.status_code == 200
    assert builds["n"] == 2


def test_cache_entry_ttl_is_standard_when_no_game_live(ss_env):
    import app as appmod
    client, builds = ss_env
    assert client.get(BASE).status_code == 200
    (entry,) = list(appmod._SS_OPTIONS_CACHE.values())
    assert entry[1] == appmod._SS_OPTIONS_TTL


def test_cache_entry_ttl_is_short_while_a_game_is_live(ss_env, monkeypatch):
    import app as appmod
    import utils.utils as uu_mod
    monkeypatch.setattr(uu_mod, "load_week_sched",
                        lambda *a, **k: list(LIVE_SCHED))
    client, builds = ss_env
    assert client.get(BASE).status_code == 200
    (entry,) = list(appmod._SS_OPTIONS_CACHE.values())
    assert entry[1] == appmod._SS_OPTIONS_LIVE_TTL
    # The TTL helper itself reads the same schedule signal.
    assert appmod._ss_options_ttl(2026, WEEK) == appmod._SS_OPTIONS_LIVE_TTL


def test_ctx_signature_change_busts_cache(ss_env, monkeypatch):
    import app as appmod
    client, builds = ss_env
    assert client.get(BASE).status_code == 200
    assert builds["n"] == 1
    # Roster membership changes -> ctx signature changes -> rebuild.
    changed = _ss_ctx()
    changed["rosters"][0]["players"] = ["rb1", "rb2", "rb3", "qb1"]
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: changed)
    assert client.get(BASE).status_code == 200
    assert builds["n"] == 2


def test_profile_signature_change_busts_cache(ss_env, monkeypatch):
    import data_building.player_distributions as pd_mod
    client, builds = ss_env
    assert client.get(BASE).status_code == 200
    assert builds["n"] == 1
    # A mid-week players-index change (injury news) invalidates via the
    # profile-inputs signature in the key.
    monkeypatch.setattr(pd_mod, "profile_inputs_signature",
                        lambda *a, **k: "changed-signature")
    assert client.get(BASE).status_code == 200
    assert builds["n"] == 2


def test_error_responses_are_not_cached(ss_env, monkeypatch):
    import app as appmod
    client, builds = ss_env
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: _ss_ctx(viewer_roster_id=None))
    assert client.get(BASE).status_code == 409
    assert client.get(BASE).status_code == 409
    assert builds["n"] == 2
    assert not appmod._SS_OPTIONS_CACHE


class _FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self.store[key] = value


def test_options_served_from_shared_tier_when_in_process_cold(ss_env,
                                                              monkeypatch):
    import app as appmod
    client, builds = ss_env
    fake_redis = _FakeRedis()
    monkeypatch.setattr(appmod, "_lab_redis_client", lambda: fake_redis)
    r1 = client.get(BASE)
    assert r1.status_code == 200
    assert builds["n"] == 1
    assert fake_redis.store  # the build was mirrored to the shared tier
    # Simulate a worker recycle: the in-process tier is wiped, the shared
    # tier still holds the payload inside its TTL window.
    appmod._SS_OPTIONS_CACHE.clear()
    r2 = client.get(BASE)
    assert r2.status_code == 200
    assert builds["n"] == 1  # no rebuild
    assert r2.get_json() == r1.get_json()


# ── Per-row bundle/live split ─────────────────────────────────────────────

def test_mixed_roster_only_uncovered_rows_go_live(ss_env, monkeypatch):
    import app as appmod
    import data_building.start_score_bundle as bundle_mod
    client, builds = ss_env
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: _ss_ctx(with_def=True))
    monkeypatch.setattr(bundle_mod, "variant_for_exact_scoring",
                        lambda *a, **k: "ppr")
    # Only rb1 is bundle-covered; rb2/rb3/rb4/qb1 and the DEF are not.
    monkeypatch.setattr(
        bundle_mod, "load_start_score_bundles",
        lambda *a, **k: {"rb1": {"proj_pts": 99.0, "season_ppg": 33.3,
                                 "recent_ppg": 31.1, "last4_ppg": 32.2}})
    derived = {"n": 0}

    def _fake_derive(*a, **k):
        derived["n"] += 1
        return {"rb2": {"played_games": 5, "season_ppg": 12.34,
                        "recent_ppg": 11.0, "last4_ppg": 10.0}}

    monkeypatch.setattr(bundle_mod, "derive_start_sit_inputs", _fake_derive)
    payload = client.get(BASE).get_json()
    rows = _rb_rows(payload)
    # The covered row kept its bundle inputs.
    assert rows["rb1"]["proj_pts"] == 99.0
    assert rows["rb1"]["season_ppg"] == 33.3
    # The uncovered row was built from the live derivation, which ran
    # because at least one row needed it.
    assert derived["n"] >= 1
    assert rows["rb2"]["season_ppg"] == 12.3
    assert rows["rb2"]["proj_pts"] == 14.0
    # The DEF row (never bundle-covered) is built live from the week's
    # projection map instead of dragging the whole roster live.
    def_rows = {p["player_id"]: p for p in payload["positions"]["DEF"]}
    assert def_rows["NO"]["proj_pts"] == 9.5


def test_full_bundle_coverage_skips_live_gatherings(ss_env, monkeypatch):
    import data_building.start_score_bundle as bundle_mod
    client, builds = ss_env
    roster = ["rb1", "rb2", "rb3", "rb4", "qb1"]
    monkeypatch.setattr(bundle_mod, "variant_for_exact_scoring",
                        lambda *a, **k: "ppr")
    monkeypatch.setattr(
        bundle_mod, "load_start_score_bundles",
        lambda *a, **k: {pid: {"proj_pts": 99.0, "last4_ppg": 21.0}
                         for pid in roster})
    derived = {"n": 0}

    def _fake_derive(*a, **k):
        derived["n"] += 1
        return {}

    monkeypatch.setattr(bundle_mod, "derive_start_sit_inputs", _fake_derive)
    payload = client.get(BASE).get_json()
    assert _rb_rows(payload)["rb1"]["proj_pts"] == 99.0
    # No row needed live inputs: the live derivation never ran, not even
    # through the lazy last-4 fallback (the bundles carry last4_ppg).
    assert derived["n"] == 0


# ── Lineup Lab rider: single-flight + Redis client reuse ─────────────────

_LAB_URL = "/api/lineup-lab?platform=sleeper&league_id=L1&season=2026&week=4"


def test_lab_concurrent_cold_requests_share_one_build(offline_client,
                                                      monkeypatch):
    import app as appmod
    import data_building.lineup_lab as lab_mod

    appmod._LAB_PAYLOAD_CACHE.clear()
    appmod._LAB_PAYLOAD_INFLIGHT.clear()
    monkeypatch.setattr(appmod, "_session_signed_in", lambda: True)
    monkeypatch.setattr(
        appmod, "get_league_ctx_from_cache",
        lambda *a, **k: {"viewer": {"viewer_roster_id": 7},
                         "current_week": 4})
    calls = {"n": 0}
    calls_lock = threading.Lock()

    def slow_build(**kwargs):
        with calls_lock:
            calls["n"] += 1
        time.sleep(0.5)
        return {"week": kwargs["week"],
                "you": {"roster_id": kwargs["viewer_roster_id"]},
                "n_sims": 2000}

    monkeypatch.setattr(lab_mod, "build_lineup_lab_payload", slow_build)
    results = {}

    def _hit(i):
        c = appmod.app.test_client()
        r = c.get(_LAB_URL)
        results[i] = (r.status_code, r.get_json())

    threads = [threading.Thread(target=_hit, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert len(results) == 4
    assert all(code == 200 for code, _ in results.values())
    assert len({str(p) for _, p in results.values()}) == 1
    assert calls["n"] == 1
    assert not appmod._LAB_PAYLOAD_INFLIGHT
    appmod._LAB_PAYLOAD_CACHE.clear()


def test_lab_redis_client_is_reused_per_url(monkeypatch):
    import sys
    import types

    import app as appmod

    built = {"n": 0}

    class _FakeClient:
        pass

    fake_redis_mod = types.ModuleType("redis")

    def _from_url(url, **kwargs):
        built["n"] += 1
        return _FakeClient()

    fake_redis_mod.from_url = _from_url
    monkeypatch.setitem(sys.modules, "redis", fake_redis_mod)
    monkeypatch.setenv("REDIS_URL", "redis://example:6379/0")
    saved = dict(appmod._LAB_REDIS_CLIENTS)
    appmod._LAB_REDIS_CLIENTS.clear()
    try:
        c1 = appmod._lab_redis_client()
        c2 = appmod._lab_redis_client()
        assert c1 is not None and c1 is c2
        assert built["n"] == 1
        # A different URL gets its own client.
        monkeypatch.setenv("REDIS_URL", "redis://other:6379/0")
        c3 = appmod._lab_redis_client()
        assert c3 is not None and c3 is not c1
        assert built["n"] == 2
    finally:
        appmod._LAB_REDIS_CLIENTS.clear()
        appmod._LAB_REDIS_CLIENTS.update(saved)
