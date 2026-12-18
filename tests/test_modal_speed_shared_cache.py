"""PR A modal-speed fixes: shared-store caches + bundle league history.

- /api/player-value-history routes through the shared cached reader
  (LRU + Redis "vh"), not the raw reader.
- Metric-ranks and advanced-trend routes carry a 300s server response
  cache (shared-store backed, PRO flag in the key).
- Position ranks (data_building) mirror to the shared store.
- Def rankings aggregate once per season for all teams, shared store.
- Player-team shared parts are keyed per (team, season); the depth
  base chart assembles per-player only when provably identical.
- League value history from the #3807 bundle: fresh bundle + the
  TE-premium serve-time transform equals the full-build output for a
  standard league and a TE-premium league; stale bundles never serve.

Shared-store tests use the FakeRedis pattern from
test_player_details_speed_v2 (monkeypatched store client, no real
Redis, no sys.modules stubs).
"""
from __future__ import annotations

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")


class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True


class BoomRedis:
    def get(self, key):
        raise RuntimeError("redis down")

    def setex(self, key, ttl, value):
        raise RuntimeError("redis down")


@pytest.fixture()
def fake_store(monkeypatch):
    import dashboard_services.player_details_store as store

    fake = FakeRedis()
    monkeypatch.setattr(store, "_redis_client", lambda: fake)
    monkeypatch.setenv("REDIS_URL", "redis://fake:6379/0")
    monkeypatch.setenv("PLAYER_DETAILS_REDIS", "1")
    return fake


@pytest.fixture()
def boom_store(monkeypatch):
    import dashboard_services.player_details_store as store

    monkeypatch.setattr(store, "_redis_client", lambda: BoomRedis())
    monkeypatch.setenv("REDIS_URL", "redis://fake:6379/0")
    monkeypatch.setenv("PLAYER_DETAILS_REDIS", "1")
    return store


# ── 1. Value-history route through the cached reader ────────────────────

def _pb_client():
    from flask import Flask

    import routes.players_bp as pb

    app = Flask(__name__)
    app.register_blueprint(pb.players_bp)
    return app.test_client(), pb


def test_value_history_route_uses_cached_reader(monkeypatch, fake_store):
    client, pb = _pb_client()
    pb._VALUE_HISTORY_ROUTE_CACHE.clear()
    calls = []

    def _fake(player_id, **kwargs):
        calls.append(kwargs)
        return [{"as_of_date": "2026-10-29", "value": 42.0}]

    monkeypatch.setattr(pb, "get_player_value_history", _fake)

    r1 = client.get("/api/player-value-history/P1?days=365")
    r2 = client.get("/api/player-value-history/P1?days=365")
    assert r1.status_code == r2.status_code == 200
    assert r1.get_json() == r2.get_json()
    assert len(calls) == 1  # second request served from the LRU

    # "Second worker": local LRU cleared, shared store serves.
    pb._VALUE_HISTORY_ROUTE_CACHE.clear()
    r3 = client.get("/api/player-value-history/P1?days=365")
    assert r3.get_json() == r1.get_json()
    assert len(calls) == 1


def test_value_history_route_fail_soft_when_redis_down(monkeypatch, boom_store):
    client, pb = _pb_client()
    pb._VALUE_HISTORY_ROUTE_CACHE.clear()
    calls = []

    def _fake(player_id, **kwargs):
        calls.append(kwargs)
        return [{"as_of_date": "2026-10-29", "value": 7.0}]

    monkeypatch.setattr(pb, "get_player_value_history", _fake)
    r1 = client.get("/api/player-value-history/P9?days=30")
    r2 = client.get("/api/player-value-history/P9?days=30")
    assert r1.status_code == r2.status_code == 200
    assert r1.get_json()["history"][0]["value"] == 7.0
    assert len(calls) == 1  # in-process LRU still serves the repeat


def test_cached_reader_service_local_and_shared_layers(monkeypatch, fake_store):
    from dashboard_services.value_history_cache import cached_value_history

    calls = []

    def _reader(player_id, **kwargs):
        calls.append(kwargs)
        return [{"value": 1.0}]

    local: dict = {}
    rows = cached_value_history(
        "PX", days=30, league_type="1qb", league_size=10,
        reader=_reader, local_cache=local)
    assert rows == [{"value": 1.0}] and len(calls) == 1
    # Dynasty does not pass scoring_type (app.py monkeypatch contract).
    assert "scoring_type" not in calls[0]
    rows = cached_value_history(
        "PX", days=30, league_type="1qb", league_size=10,
        scoring_type="redraft", reader=_reader, local_cache=local)
    assert calls[-1]["scoring_type"] == "redraft"
    # Local cleared -> shared layer serves the dynasty rows.
    local.clear()
    rows = cached_value_history(
        "PX", days=30, league_type="1qb", league_size=10,
        reader=_reader, local_cache=local)
    assert rows == [{"value": 1.0}] and len(calls) == 2


# ── 4a/4b. Metric-ranks + advanced-trend response caches ────────────────

@pytest.fixture()
def bp_caches():
    import routes.players_bp as bp

    bp._METRICS_RESPONSE_CACHE.clear()
    yield bp
    bp._METRICS_RESPONSE_CACHE.clear()


def test_metric_ranks_response_cache_hit(monkeypatch, bp_caches, fake_store):
    import app as appmod
    import data_building.advanced_metrics as am
    import routes.players_bp as bp

    calls = []

    def _ranks(pid, season=None):
        calls.append(pid)
        return {"position": "WR", "season": season or 2025,
                "ranks": {"yards_per_target": 3},
                "counts": {"yards_per_target": 50}, "bounds": {}}

    monkeypatch.setattr(am, "get_player_metric_ranks", _ranks)
    monkeypatch.setattr(am, "get_player_value_metrics",
                        lambda *a, **k: {"ranks": {}, "bounds": {},
                                         "metrics": {}})
    monkeypatch.setattr(bp, "_request_has_pro", lambda: True)

    client = appmod.app.test_client()
    url = "/api/player-metric-ranks/777001?season=2025"
    r1 = client.get(url)
    r2 = client.get(url)
    assert r1.status_code == r2.status_code == 200
    assert r1.get_json() == r2.get_json()
    assert len(calls) == 1

    # Shared layer: local cleared, still no recompute.
    bp._METRICS_RESPONSE_CACHE.clear()
    r3 = client.get(url)
    assert r3.get_json() == r1.get_json()
    assert len(calls) == 1


def test_advanced_trend_response_cache_hit(monkeypatch, bp_caches, fake_store):
    import app as appmod
    import data_building.advanced_metrics as am
    import routes.players_bp as bp

    calls = []

    def _by_season(pid, season):
        calls.append((pid, season))
        return {"player_id": pid, "position": "WR", "season": season,
                "yards_per_target": 8.5, "games": 10}

    monkeypatch.setattr(am, "get_available_seasons_for_player",
                        lambda pid: [2025])
    monkeypatch.setattr(am, "get_player_metrics_by_season", _by_season)
    monkeypatch.setattr(am, "get_player_metric_ranks",
                        lambda pid, season=None: {"ranks": {}, "counts": {}})
    monkeypatch.setattr(bp, "_request_has_pro", lambda: False)

    client = appmod.app.test_client()
    url = "/api/player-advanced-metrics-trend/777002"
    r1 = client.get(url)
    assert r1.status_code == 200, r1.get_data(as_text=True)
    assert len(calls) == 1
    r2 = client.get(url)
    assert r2.get_json() == r1.get_json()
    assert len(calls) == 1  # per-season loop did not re-run


def test_metrics_response_cache_fail_soft(monkeypatch, bp_caches, boom_store):
    import routes.players_bp as bp

    bp._metrics_cache_put(("k", 1), {"a": 1})
    assert bp._metrics_cache_get(("k", 1)) == {"a": 1}


# ── 4c. Def rankings: one aggregation per season, shared ────────────────

def test_def_rankings_all_teams_one_aggregation(monkeypatch, fake_store):
    import app as appmod
    # The route's aggregation now lives in the def_rankings service
    # (its own shared + local caches, season-keyed): clear its local
    # cache too so a sibling suite's 2026 precompute cannot serve here.
    from dashboard_services import def_rankings as _dr
    _dr.clear_local()

    week1 = {
        "JAX": {"pts_allow": 10, "yds_allow": 250, "sack": 3, "int": 1, "fum_rec": 1},
        "KC": {"pts_allow": 24, "yds_allow": 380, "sack": 1, "int": 0, "fum_rec": 0},
        "BUF": {"pts_allow": 17, "yds_allow": 300, "sack": 2, "int": 2, "fum_rec": 0},
    }
    calls = []

    def _rows(season, week):
        calls.append(week)
        return week1 if week == 1 else {}

    monkeypatch.setattr(appmod, "_week_stat_index_rows", _rows)
    monkeypatch.setattr(appmod, "load_teams_index",
                        lambda: {"JAX": {}, "KC": {}, "BUF": {}})
    monkeypatch.setattr(appmod, "_compute_defense_vs_position",
                        lambda season: {"teams": {}})
    appmod._DEF_RANKINGS_CACHE.clear()

    client = appmod.app.test_client()
    r1 = client.get("/api/player-def-rankings/JAX?season=2026")
    assert r1.status_code == 200
    assert r1.get_json()["metrics"]["pts_allow_pg"]["rank"] == 1
    n_calls = len(calls)
    assert n_calls > 0

    # Another team: same aggregation, no new week-file pass.
    r2 = client.get("/api/player-def-rankings/KC?season=2026")
    assert r2.status_code == 200
    assert r2.get_json()["metrics"]["pts_allow_pg"] == {
        "value": 24.0, "rank": 3, "teams": 3}
    assert len(calls) == n_calls

    # Shared layer: local cleared and the week files now "down" -- the
    # shared all-teams entry still serves.
    appmod._DEF_RANKINGS_CACHE.clear()
    monkeypatch.setattr(appmod, "_week_stat_index_rows",
                        lambda season, week: (_ for _ in ()).throw(
                            AssertionError("recomputed")))
    r3 = client.get("/api/player-def-rankings/BUF?season=2026")
    assert r3.status_code == 200
    assert r3.get_json()["team"] == "BUF"
    _dr.clear_local()


# ── 4d. Player-team shared parts ────────────────────────────────────────

def test_team_shared_cache_roundtrip_via_shared_store(fake_store):
    import app as appmod

    key = ("__team__", "KC", 2025, "7")
    parts = ("KC", 2025, "7")
    appmod._TEAM_PAYLOAD_CACHE.pop(key, None)
    appmod._team_shared_cache_put(key, "ptm", parts, {"ranks": {"x": 1}})
    appmod._TEAM_PAYLOAD_CACHE.pop(key, None)  # simulate second worker
    got = appmod._team_shared_cache_get(key, "ptm", parts)
    assert got == {"ranks": {"x": 1}}
    appmod._TEAM_PAYLOAD_CACHE.pop(key, None)


def test_depth_chart_for_focus_stamps_copy_only():
    import app as appmod

    base = {
        "WR": [
            {"id": "1", "name": "A", "is_focus": False, "team_targets": 186},
            {"id": "2", "name": "B", "is_focus": False, "team_targets": 186},
        ],
        "RB": [{"id": "3", "name": "C", "is_focus": False, "team_targets": 186}],
    }
    out = appmod._depth_chart_for_focus(base, "2", "WR")
    assert out is not None
    focus = next(r for r in out["WR"] if r["id"] == "2")
    assert focus["is_focus"] is True
    assert out["WR"][0]["is_focus"] is False
    # The shared base is never mutated.
    assert all(r["is_focus"] is False for rows in base.values() for r in rows)


def test_depth_chart_for_focus_rejects_unprovable_cases():
    import app as appmod

    base = {"WR": [{"id": "1", "is_focus": False, "team_targets": 186}]}
    # Focus player absent from the base (no depth-chart order / pushed
    # past the limit): the focused build must run instead.
    assert appmod._depth_chart_for_focus(base, "99", "WR") is None
    # Team target total missing in the base (focus fallback could
    # compute one in a focused build): not provably identical.
    base2 = {"WR": [{"id": "1", "is_focus": False, "team_targets": None}]}
    assert appmod._depth_chart_for_focus(base2, "1", "WR") is None


def test_player_team_route_uses_team_keyed_shared_parts():
    from pathlib import Path

    src = Path("app.py").read_text(encoding="utf-8")
    body = src.split("def api_player_team", 1)[1].split("\ndef ", 1)[0]
    assert '("__team__", team' in body
    assert '("__depth__", team' in body
    assert "_depth_chart_for_focus" in body


# ── 3. League history from the bundle + serve-time transform ────────────

_BUNDLE_DYN = [
    {"as_of_date": "2026-10-01", "value": 100.0, "value_1qb": 100.0,
     "value_sf": 120.0, "delta_from_prev": 5.0},
    {"as_of_date": "2026-10-02", "value": 110.0, "value_1qb": 110.0,
     "value_sf": 132.0, "delta_from_prev": 10.0},
]
_BUNDLE_RD = [
    {"as_of_date": "2026-10-01", "value": 700.0, "value_1qb": 700.0,
     "value_sf": 650.0, "delta_from_prev": 100.0},
]


def _fake_bundle(monkeypatch, bundle, status="fresh"):
    import dashboard_services.player_precompute as pc

    def _get(player_id, season, lt, ls, model_ts, now=None,
             allow_stale=True, store=None):
        if not allow_stale and status != "fresh":
            return None, None
        return bundle, status

    monkeypatch.setattr(pc, "get_bundle", _get)


def test_bundle_history_standard_league_unchanged(monkeypatch):
    import app as appmod

    bundle = {"value_history": [dict(r) for r in _BUNDLE_DYN],
              "value_history_redraft": [dict(r) for r in _BUNDLE_RD]}
    _fake_bundle(monkeypatch, bundle)
    out = appmod._bundle_history_for_league(
        "555", 2026, "1qb", 10, "TE", {"rec": 1.0})
    assert out is not None
    dyn, rd = out
    assert dyn == _BUNDLE_DYN and rd == _BUNDLE_RD


def test_bundle_history_te_premium_league_transform(monkeypatch):
    import app as appmod

    bundle = {"value_history": [dict(r) for r in _BUNDLE_DYN],
              "value_history_redraft": [dict(r) for r in _BUNDLE_RD]}
    _fake_bundle(monkeypatch, bundle)
    out = appmod._bundle_history_for_league(
        "555", 2026, "1qb", 10, "TE", {"bonus_rec_te": 1.0})
    assert out is not None
    dyn, rd = out
    # Dynasty: points x1.2, delta NOT scaled (full-build semantics).
    assert dyn[-1]["value_1qb"] == 132.0
    assert dyn[-1]["value_sf"] == 158.4
    assert dyn[-1]["value"] == 132.0
    assert dyn[-1]["delta_from_prev"] == 10.0
    # Redraft: points and delta both x1.2.
    assert rd[-1]["value_1qb"] == 840.0
    assert rd[-1]["delta_from_prev"] == 120.0
    # The bundle's stored rows were not mutated (serve-time copies).
    assert bundle["value_history"][-1]["value_1qb"] == 110.0
    assert bundle["value_history_redraft"][-1]["delta_from_prev"] == 100.0


def test_bundle_history_te_premium_non_te_unchanged(monkeypatch):
    import app as appmod

    bundle = {"value_history": [dict(r) for r in _BUNDLE_DYN],
              "value_history_redraft": [dict(r) for r in _BUNDLE_RD]}
    _fake_bundle(monkeypatch, bundle)
    out = appmod._bundle_history_for_league(
        "555", 2026, "1qb", 10, "WR", {"bonus_rec_te": 1.0})
    assert out is not None
    assert out[0] == _BUNDLE_DYN and out[1] == _BUNDLE_RD


def test_bundle_history_stale_never_serves(monkeypatch):
    import app as appmod

    bundle = {"value_history": [dict(r) for r in _BUNDLE_DYN],
              "value_history_redraft": [dict(r) for r in _BUNDLE_RD]}
    _fake_bundle(monkeypatch, bundle, status="stale")
    assert appmod._bundle_history_for_league(
        "555", 2026, "1qb", 10, "TE", {"bonus_rec_te": 1.0}) is None
