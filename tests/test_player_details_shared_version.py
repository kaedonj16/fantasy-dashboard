"""Shared value-table version + cross-worker claim for player-details,
and the shared/finalized render cache for /api/weekly-week.

Dec 29 diagnosis, three failure shapes pinned here:

1. The player-details payload cache keyed on ``_MODEL_VALUE_CACHE_TS``,
   a per-worker ``time.time()``: two workers never share the float, so
   the Redis layer was unreachable cross-worker and four workers built
   the same player's payload concurrently (13.5s/14.5s/9.0s/5.3s). The
   key now carries a content-derived version of the value table --
   identical content, identical version, on every worker.
2. The in-process build coalescing had no cross-worker counterpart:
   a shared-store claim (SET NX + lease) now single-flights cold builds
   across workers; siblings wait for the shared entry and only build
   themselves when the claim expires unfulfilled.
3. /api/weekly-week's render cache was in-process with a 12s TTL, so
   its real off-live traffic (sporadic week fetches hours apart) always
   paid a full 3.4-6.5s render -- including finalized weeks whose
   render can never change. Renders now also live in the shared store,
   and finalized weeks get a 24h TTL while the current week keeps 12s.
"""
import threading
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

import app as appmod  # noqa: E402
import dashboard_services.player_details_store as pds  # noqa: E402

PID = "7564"
LID = "1312067280816832512"
URL = (
    f"/api/player-details/{PID}?league_id={LID}"
    "&platform=sleeper&season=2026&league_type=1qb&league_size=10"
)

TABLE_V1 = [
    {"id": "7564", "value_1qb": 9000, "value_sf": 9500},
    {"id": "1001", "value_1qb": 5000, "value_sf": 5200},
]
TABLE_V2 = [
    {"id": "7564", "value_1qb": 9100, "value_sf": 9500},  # one value moved
    {"id": "1001", "value_1qb": 5000, "value_sf": 5200},
]


# ── Fake shared store (stands in for Redis across "workers") ────────────────

class FakeSharedStore:
    """In-memory player_details_store replacement. One instance is the
    shared backend; clearing app-level in-process caches simulates a
    request landing on a different gunicorn worker."""

    def __init__(self):
        self.data = {}    # redis key -> (ts, payload)
        self.claims = {}  # redis key -> token

    def enabled(self):
        return True

    def get_json(self, namespace, key_parts, ttl_seconds):
        raw = self.data.get(pds.make_key(namespace, key_parts))
        if not raw:
            return None
        ts, payload = raw
        if ttl_seconds is not None and time.time() - ts >= float(ttl_seconds):
            return None
        return {"ts": ts, "payload": payload}

    def set_json(self, namespace, key_parts, payload, ts, ttl_seconds):
        self.data[pds.make_key(namespace, key_parts)] = (float(ts), payload)
        return True

    def claim(self, namespace, key_parts, lease_seconds):
        key = pds.make_key(namespace, key_parts)
        if key in self.claims:
            return None
        token = f"tok-{id(self)}-{len(self.claims)}-{time.time()}"
        self.claims[key] = token
        return token

    def claim_held(self, namespace, key_parts):
        return pds.make_key(namespace, key_parts) in self.claims

    def release_claim(self, namespace, key_parts, token):
        key = pds.make_key(namespace, key_parts)
        if self.claims.get(key) != token:
            return False
        del self.claims[key]
        return True


@pytest.fixture()
def shared_store(monkeypatch):
    store = FakeSharedStore()
    for name in ("enabled", "get_json", "set_json",
                 "claim", "claim_held", "release_claim"):
        monkeypatch.setattr(pds, name, getattr(store, name))
    return store


@pytest.fixture(autouse=True)
def _clean_state():
    appmod._PLAYER_DETAILS_CACHE.clear()
    appmod._PD_BUILD_EVENTS.clear()
    monkeypatch_cleanup = (
        appmod._MODEL_VALUE_CACHE, appmod._MODEL_VALUE_CACHE_TS,
        appmod._MODEL_VALUE_CACHE_VERSION,
        appmod._MODEL_VALUE_CACHE_VERSION_FOR)
    appmod._MV_SHARED_TS_MEMO.clear()
    yield
    appmod._PLAYER_DETAILS_CACHE.clear()
    appmod._PD_BUILD_EVENTS.clear()
    (appmod._MODEL_VALUE_CACHE, appmod._MODEL_VALUE_CACHE_TS,
     appmod._MODEL_VALUE_CACHE_VERSION,
     appmod._MODEL_VALUE_CACHE_VERSION_FOR) = monkeypatch_cleanup
    appmod._MV_SHARED_TS_MEMO.clear()


def _set_table(monkeypatch, table, ts):
    """Assign table + stamp the way the production rebuild sites do:
    together, with the shared version noted for the pair."""
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE", table)
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", ts)
    appmod._note_model_value_table(table)
    appmod._MV_SHARED_TS_MEMO.clear()


# ── Handler build harness (mirrors test_player_details_payload_cache) ───────

class _Counter:
    def __init__(self):
        self.n = 0


def _warm_ctx():
    return {
        "rosters": [
            {"roster_id": 1, "owner_id": "owner-1", "players": [PID]},
        ],
        "users": [
            {"user_id": "owner-1", "metadata": {"team_name": "Team Alpha"}},
        ],
        "scoring_settings": {"rec": 1.0},
    }


def _mock_build(monkeypatch):
    builds = _Counter()

    import dashboard_services.api as svc_api
    import dashboard_services.adp_service as adp_service
    import utils.data_cache as data_cache

    monkeypatch.setattr(
        data_cache, "load_relevant_index",
        lambda pid, index: {PID: {
            "full_name": "Ja'Marr Chase", "position": "WR", "team": "CIN",
            "injury_status": None,
        }},
    )
    monkeypatch.setattr(svc_api, "get_league", lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(svc_api, "get_nfl_state", lambda *a, **k: {
        "week": 0, "season": 2026, "season_type": "regular",
    }, raising=False)
    monkeypatch.setattr(adp_service, "fetch_sleeper_adp", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_league", lambda *a, **k: {})
    monkeypatch.setattr(
        appmod, "get_normalized_scoring_settings", lambda *a, **k: {"rec": 1.0})
    monkeypatch.setattr(
        appmod, "get_league_ctx_from_cache", lambda *a, **k: _warm_ctx())
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "get_player_value_history", lambda *a, **k: [])
    monkeypatch.setattr(
        appmod, "_player_nfl_eligibility", lambda *a, **k: (False, False))

    def _weekly_points(*a, **k):
        builds.n += 1
        return {}

    monkeypatch.setattr(appmod, "_load_season_weekly_points", _weekly_points)
    monkeypatch.setattr(appmod, "_player_details_cache_active", lambda: True)
    return builds


def _next_worker(monkeypatch, ts):
    """Simulate the next request landing on a sibling worker: its
    in-process caches are empty and its local rebuild stamp differs,
    but it holds identical table content (noted with its own stamp,
    exactly as that worker's rebuild would)."""
    appmod._PLAYER_DETAILS_CACHE.clear()
    appmod._PD_BUILD_EVENTS.clear()
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", ts)
    appmod._note_model_value_table(appmod._MODEL_VALUE_CACHE)


# ── 1. Shared version derivation ────────────────────────────────────────────

def test_shared_version_identical_across_worker_stamps(monkeypatch):
    _set_table(monkeypatch, TABLE_V1, 1000.0)
    v_a = appmod._model_value_shared_version()
    assert v_a.startswith("mv:")

    _set_table(monkeypatch, TABLE_V1, 2000.0)  # same content, new stamp
    v_b = appmod._model_value_shared_version()
    assert v_b == v_a


def test_shared_version_changes_with_table_content(monkeypatch):
    _set_table(monkeypatch, TABLE_V1, 1000.0)
    v_a = appmod._model_value_shared_version()
    _set_table(monkeypatch, TABLE_V2, 1000.0)
    assert appmod._model_value_shared_version() != v_a


def test_shared_version_falls_back_to_local_stamp_without_table(monkeypatch):
    _set_table(monkeypatch, None, 1234.0)
    assert appmod._model_value_shared_version() == "ts:1234.0"
    _set_table(monkeypatch, [], 99.0)
    assert appmod._model_value_shared_version() == "ts:99.0"


def test_shared_ts_canonical_across_workers(monkeypatch, shared_store):
    _set_table(monkeypatch, TABLE_V1, 1000.0)
    ts_a = appmod._model_value_shared_ts()
    assert ts_a == 1000.0  # first builder publishes its stamp

    _set_table(monkeypatch, TABLE_V1, 2000.0)  # sibling, same content
    assert appmod._model_value_shared_ts() == 1000.0  # canonical stamp

    _set_table(monkeypatch, TABLE_V2, 3000.0)  # genuine rebuild
    assert appmod._model_value_shared_ts() == 3000.0


# ── 2. Payload cache shared across workers ──────────────────────────────────

def test_second_worker_serves_first_workers_build(monkeypatch, shared_store):
    builds = _mock_build(monkeypatch)
    _set_table(monkeypatch, TABLE_V1, 1000.0)
    client = appmod.app.test_client()

    first = client.get(URL)
    assert first.status_code == 200
    after_first = builds.n
    assert after_first >= 1

    _next_worker(monkeypatch, 2000.0)
    second = client.get(URL)
    assert second.status_code == 200
    assert second.get_json() == first.get_json()
    assert builds.n == after_first  # no second build on the sibling worker


def test_version_change_busts_shared_entries(monkeypatch, shared_store):
    builds = _mock_build(monkeypatch)
    _set_table(monkeypatch, TABLE_V1, 1000.0)
    client = appmod.app.test_client()

    assert client.get(URL).status_code == 200
    after_first = builds.n

    # A genuine value-table rebuild: new content, new stamp, new worker.
    _set_table(monkeypatch, TABLE_V2, 3000.0)
    appmod._PLAYER_DETAILS_CACHE.clear()
    resp = client.get(URL)
    assert resp.status_code == 200
    assert builds.n > after_first  # old-version entry was NOT served


def test_bundle_round_trips_fresh_across_workers(monkeypatch, shared_store):
    import dashboard_services.player_precompute as pc

    _set_table(monkeypatch, TABLE_V1, 1000.0)
    appmod._player_bundle_put(
        PID, 2026, "1qb", 10,
        {"player_id": PID, "value_history": [{"value_1qb": 9000}]})

    # Sibling worker: different local stamp, same content, cold locals.
    _set_table(monkeypatch, TABLE_V1, 2000.0)
    pc._LOCAL.clear()
    bundle, status = appmod._player_bundle_get(PID, 2026, "1qb", 10)
    assert status == "fresh"  # exact-key hit, not the stale-pointer path
    assert bundle is not None and bundle["player_id"] == PID


# ── 3. Cross-worker claim ───────────────────────────────────────────────────

def _payload_key():
    version = appmod._model_value_shared_version()
    return (PID, "sleeper", LID, 2026, "1qb", 10, "", version, False, False)


def test_claim_held_by_sibling_serves_its_payload(monkeypatch, shared_store):
    builds = _mock_build(monkeypatch)
    _set_table(monkeypatch, TABLE_V1, 1000.0)
    key = _payload_key()
    build_key = key  # non-slim: build key == payload key

    # A sibling worker already holds the build claim for this key.
    foreign = shared_store.claim("pdclaim", build_key, 60)
    assert foreign

    seeded = {"player_id": PID, "seeded_by_sibling": True}

    def _land_payload():
        time.sleep(0.5)
        shared_store.set_json("pd", key, seeded, time.time(), 900)

    threading.Thread(target=_land_payload, daemon=True).start()

    client = appmod.app.test_client()
    resp = client.get(URL)
    assert resp.status_code == 200
    assert resp.get_json() == seeded  # served from the sibling's build
    assert builds.n == 0              # this worker never built


def test_claim_unfulfilled_falls_back_to_own_build(monkeypatch, shared_store):
    builds = _mock_build(monkeypatch)
    _set_table(monkeypatch, TABLE_V1, 1000.0)
    monkeypatch.setattr(appmod, "_PD_WAIT_CORE_S", 0.6)

    foreign = shared_store.claim("pdclaim", _payload_key(), 60)
    assert foreign  # held, but no payload ever lands

    client = appmod.app.test_client()
    resp = client.get(URL)
    assert resp.status_code == 200
    assert builds.n >= 1  # waited, then built it ourselves


def test_shared_store_down_degrades_to_local_build(monkeypatch):
    builds = _mock_build(monkeypatch)
    _set_table(monkeypatch, TABLE_V1, 1000.0)

    def _boom(*a, **k):
        raise RuntimeError("redis down")

    for name in ("get_json", "set_json", "claim", "claim_held",
                 "release_claim"):
        monkeypatch.setattr(pds, name, _boom)
    monkeypatch.setattr(pds, "enabled", lambda: True)

    client = appmod.app.test_client()
    resp = client.get(URL)
    assert resp.status_code == 200
    assert builds.n >= 1


# ── Store claim primitives (against a fake Redis client) ────────────────────

class _FakeRedis:
    def __init__(self):
        self.kv = {}

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.kv:
            return None
        self.kv[key] = value
        return True

    def exists(self, key):
        return 1 if key in self.kv else 0

    def get(self, key):
        return self.kv.get(key)

    def delete(self, key):
        return 1 if self.kv.pop(key, None) is not None else 0


def test_store_claim_primitives(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.delenv("PLAYER_DETAILS_REDIS", raising=False)
    monkeypatch.setattr(pds, "_redis_client", lambda: fake)

    token = pds.claim("pdclaim", ("k", 1), 60)
    assert token
    assert pds.claim("pdclaim", ("k", 1), 60) is None  # already held
    assert pds.claim_held("pdclaim", ("k", 1)) is True
    assert pds.release_claim("pdclaim", ("k", 1), "wrong") is False
    assert pds.claim_held("pdclaim", ("k", 1)) is True  # not ours to free
    assert pds.release_claim("pdclaim", ("k", 1), token) is True
    assert pds.claim_held("pdclaim", ("k", 1)) is False
    assert pds.claim("pdclaim", ("k", 1), 60)  # claimable again


# ── 4. /api/weekly-week shared + finalized render cache ─────────────────────

import pandas as pd  # noqa: E402


def _fake_ctx(viewer_rid="7", finalized_through=0):
    df = pd.DataFrame()
    if finalized_through:
        df = pd.DataFrame({
            "week": list(range(1, finalized_through + 1)),
            "finalized": [True] * finalized_through,
        })
    return {
        "df_weekly": df,
        "roster_map": {},
        "players_map": {},
        "proj_by_week": {},
        "rosters": [],
        "users": [],
        "team_game_lookup": {},
        "matchups_by_week": {},
        "statuses": {},
        "players_index": {},
        "teams_index": {},
        "season": 2026,
        "current_week": 5,
        "weeks": 18,
        "resolved_league_id": "L1",
        "viewer": {"viewer_roster_id": viewer_rid},
        "roster_positions": [],
        "scoring_settings": {},
        "raw_scoring_settings": None,
        "league_settings": {},
        "league": {},
        "offseason_mode": False,
        "proj_by_roster": {},
    }


@pytest.fixture()
def weekly_week_env(monkeypatch, shared_store):
    import dashboard_services.ai.weekly_recap as recap_mod
    import dashboard_services.matchups as matchups_mod
    import dashboard_services.pages.history_page as history_mod
    import utils.standings_divisions as divisions_mod

    appmod._WEEKLY_WEEK_RENDER_CACHE.clear()
    builds = {"top": 0}
    state = {"viewer_rid": "7", "finalized_through": 4}

    def _top(*a, **k):
        builds["top"] += 1
        return f"TOP{builds['top']}"

    monkeypatch.setattr(
        appmod, "get_league_ctx_from_cache",
        lambda *a, **k: _fake_ctx(state["viewer_rid"],
                                   state["finalized_through"]))
    # Viewer identity is resolved per request from the session
    # resolver (2026-12-30 badge-leak fix), never from the shared
    # ctx's stamp; the fixture models identity through it.
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league",
        lambda *a, **k: {"viewer_roster_id": state["viewer_rid"]})
    monkeypatch.setattr(appmod, "ensure_weekly_bits", lambda ctx: None)
    monkeypatch.setattr(appmod, "render_weekly_top_scorers_for_week", _top)
    monkeypatch.setattr(appmod, "_render_weekly_highlights", lambda *a, **k: "HL")
    monkeypatch.setattr(
        appmod, "render_matchup_carousel_weeks", lambda *a, **k: "CAROUSEL")
    monkeypatch.setattr(appmod, "_compute_fpts_against", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_games_scheduled_today", lambda *a, **k: False)
    monkeypatch.setattr(
        recap_mod, "get_cached_gotw_selection", lambda *a, **k: None)
    monkeypatch.setattr(history_mod, "weekly_wrapped_url", lambda *a, **k: "")
    monkeypatch.setattr(
        divisions_mod, "roster_division_map", lambda *a, **k: {})
    monkeypatch.setattr(
        matchups_mod, "build_slide_proj_lookups", lambda *a, **k: ({}, {}, {}))
    monkeypatch.setattr(
        matchups_mod, "slide_shared_lookups", lambda *a, **k: ({}, {}, {}))
    monkeypatch.setattr(
        matchups_mod, "make_margin_lookup", lambda *a, **k: {})
    monkeypatch.setattr(
        matchups_mod, "build_league_scores_list", lambda *a, **k: [])
    return appmod, builds, state, shared_store


def _ww_key(week):
    return ("sleeper", "L1", 2026, week, "7", False)


def _backdate_shared(store, key, seconds):
    raw_key = pds.make_key("ww", key)
    ts, payload = store.data[raw_key]
    store.data[raw_key] = (ts - seconds, payload)


_WW_FINAL_URL = "/api/weekly-week?platform=sleeper&season=2026&league_id=L1&week=3&ls=0"
_WW_CURRENT_URL = "/api/weekly-week?platform=sleeper&season=2026&league_id=L1&week=5&ls=0"


def test_finalized_week_serves_cross_worker_from_shared(weekly_week_env):
    appmod, builds, _state, store = weekly_week_env
    client = appmod.app.test_client()

    first = client.get(_WW_FINAL_URL)
    assert first.status_code == 200
    assert builds["top"] == 1

    # Sibling worker an hour later: in-process cache cold, the shared
    # entry is far past the 12s live window but inside the finalized
    # week's 24h TTL.
    appmod._WEEKLY_WEEK_RENDER_CACHE.clear()
    _backdate_shared(store, _ww_key(3), 3600)

    second = client.get(_WW_FINAL_URL)
    assert second.status_code == 200
    assert builds["top"] == 1  # no rebuild on the sibling worker
    assert second.get_json()["top_html"] == "TOP1"
    assert second.headers.get("ETag") == first.headers.get("ETag")


def test_current_week_keeps_short_ttl(weekly_week_env):
    appmod, builds, _state, store = weekly_week_env
    client = appmod.app.test_client()

    first = client.get(_WW_CURRENT_URL)
    assert first.status_code == 200
    assert builds["top"] == 1

    appmod._WEEKLY_WEEK_RENDER_CACHE.clear()
    _backdate_shared(store, _ww_key(5), 60)  # past 12s, far inside 24h

    second = client.get(_WW_CURRENT_URL)
    assert second.status_code == 200
    assert builds["top"] == 2  # current week rebuilt: no long-TTL leak
    assert second.get_json()["top_html"] == "TOP2"


def test_weekly_week_ttl_classes():
    assert appmod._weekly_week_render_ttl(3, 4) == 24 * 3600.0
    assert appmod._weekly_week_render_ttl(4, 4) == 24 * 3600.0
    assert appmod._weekly_week_render_ttl(5, 4) == 12.0
    assert appmod._weekly_week_render_ttl(5, 0) == 12.0
