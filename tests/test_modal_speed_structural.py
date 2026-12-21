"""Modal speed, structural fixes (PR B): one shared weekly-series build,
pool-level role precompute, news stale-while-revalidate, def-rankings
shared precompute, and the league deferred bundle split.

Server behavior is pinned through service-level calls and the Flask test
client with the heavy seams stubbed; client changes are pinned at the
source level.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import app as appmod

ROOT = Path(__file__).resolve().parents[1]
PM = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
APPJS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
RANKINGS = (ROOT / "static" / "rankings.js").read_text(encoding="utf-8")

PID = "4046"
SEASON = 2026


class _FakeStore:
    """In-memory stand-in for player_details_store (envelope semantics)."""

    def __init__(self):
        self.data = {}

    def get_json(self, namespace, key_parts, ttl_seconds):
        hit = self.data.get((namespace, repr(tuple(key_parts))))
        if hit is None:
            return None
        ts, payload = hit
        if ttl_seconds is not None and time.time() - ts >= ttl_seconds:
            return None
        return {"ts": ts, "payload": payload}

    def set_json(self, namespace, key_parts, payload, ts, ttl_seconds):
        self.data[(namespace, repr(tuple(key_parts)))] = (ts, payload)
        return True


# ── 6. Shared weekly series ──────────────────────────────────────────────

def test_scoring_sig_matches_game_logs_cache_key():
    from dashboard_services import weekly_series as ws

    scoring = dict(appmod._DEFAULT_MODAL_SCORING)
    key = appmod._game_logs_cache_key(PID, SEASON, scoring)
    assert key == f"{PID}|{SEASON}|{ws.scoring_sig(scoring)}"


def test_weekly_series_shared_store_roundtrip_and_copy_isolation():
    from dashboard_services import weekly_series as ws

    store = _FakeStore()
    ws.clear_local()
    rows = [{"week": 1, "fantasy_pts": 30.0, "stats": {"pass_yd": 300}}]
    ws.put_series(PID, SEASON, "sig1", rows, "BUF", store=store)
    hit = ws.get_series(PID, SEASON, "sig1", store=store)
    assert hit == {"rows": rows, "season_team": "BUF"}
    # A different scoring signature is a different series.
    assert ws.get_series(PID, SEASON, "sig2", store=store) is None
    ws.clear_local()


def test_game_logs_and_recent_form_share_one_build(monkeypatch):
    """Both routes consume _weekly_series_base: stub it once and both
    endpoints serve its rows (recent-form = base only; game-logs scoped
    to the requested season adds nothing when projections are empty)."""
    from dashboard_services import weekly_series as ws

    ws.clear_local()
    appmod._GAME_LOGS_CACHE.clear()
    appmod._RECENT_FORM_CACHE.clear()
    rows = [{"week": 1, "date": "20260913", "opponent": "KC",
             "fantasy_pts": 30.0, "stats": {"pass_yd": 300}}]
    calls = []

    def fake_base(pid, season_year, scoring, meta, team):
        calls.append((pid, season_year))
        return ([dict(r) for r in rows], "BUF")

    monkeypatch.setattr(appmod, "_weekly_series_base", fake_base)
    monkeypatch.setattr(appmod, "_player_nfl_eligibility",
                        lambda pid, season: (True, False))
    monkeypatch.setattr(appmod, "_ensure_sleeper_week_files",
                        lambda season: None)
    monkeypatch.setattr(appmod, "_PLAYER_DETAIL_YEARS_CACHE", {SEASON})
    monkeypatch.setattr(appmod, "_PLAYER_DETAIL_YEARS_CACHE_TS", time.time())
    monkeypatch.setattr(appmod, "_prefetch_week_projections",
                        lambda season: None)
    from utils import utils as _u
    monkeypatch.setattr(_u, "load_relevant_index",
                        lambda *a, **k: {PID: {"team": "BUF", "pos": "QB"}})
    monkeypatch.setattr(_u, "load_week_projection", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_players_index", lambda: {})

    client = appmod.app.test_client()
    gl = client.get(f"/api/player-game-logs/{PID}?season={SEASON}")
    assert gl.status_code == 200
    glj = gl.get_json()
    # Season scoping: only the requested season ships.
    assert set(glj["game_logs_by_year"]) == {str(SEASON)}
    assert glj["game_logs_by_year"][str(SEASON)][0]["fantasy_pts"] == 30.0

    rf = client.get(f"/api/player-recent-form/{PID}?season={SEASON}")
    assert rf.status_code == 200
    rfj = rf.get_json()
    # The two feeds agree on the shared base rows for the season;
    # game-logs' own projection layer may add its matchup-rank tags
    # (opp_rank/opp_total) and finish ranks on top of the base.
    _base = [{k: v for k, v in row.items()
              if k not in ("opp_rank", "opp_total", "rank")}
             for row in glj["game_logs_by_year"][str(SEASON)]]
    assert rfj["game_logs_by_year"][str(SEASON)] == _base
    assert rfj["season_teams"] == glj["season_teams"] == {str(SEASON): "BUF"}
    assert calls == [(PID, SEASON), (PID, SEASON)]
    appmod._GAME_LOGS_CACHE.clear()
    appmod._RECENT_FORM_CACHE.clear()


def test_game_logs_all_years_opt_in(monkeypatch):
    """all_years=1 restores the historic multi-season payload (compare /
    rankings quicklook); the default stays scoped."""
    from dashboard_services import weekly_series as ws

    ws.clear_local()
    appmod._GAME_LOGS_CACHE.clear()
    calls = []

    def fake_base(pid, season_year, scoring, meta, team):
        calls.append(season_year)
        return ([{"week": 1, "fantasy_pts": 10.0, "stats": {}}], "BUF")

    monkeypatch.setattr(appmod, "_weekly_series_base", fake_base)
    monkeypatch.setattr(appmod, "_player_nfl_eligibility",
                        lambda pid, season: (True, False))
    monkeypatch.setattr(appmod, "_ensure_sleeper_week_files",
                        lambda season: None)
    monkeypatch.setattr(appmod, "_PLAYER_DETAIL_YEARS_CACHE", {2025, SEASON})
    monkeypatch.setattr(appmod, "_PLAYER_DETAIL_YEARS_CACHE_TS", time.time())
    monkeypatch.setattr(appmod, "_prefetch_week_projections",
                        lambda season: None)
    from utils import utils as _u
    monkeypatch.setattr(_u, "load_relevant_index",
                        lambda *a, **k: {PID: {"team": "BUF", "pos": "QB"}})
    monkeypatch.setattr(_u, "load_week_projection", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_players_index", lambda: {})

    client = appmod.app.test_client()
    scoped = client.get(f"/api/player-game-logs/{PID}?season={SEASON}")
    assert set(scoped.get_json()["game_logs_by_year"]) == {str(SEASON)}
    assert calls == [SEASON]

    calls.clear()
    appmod._GAME_LOGS_CACHE.clear()
    full = client.get(f"/api/player-game-logs/{PID}?season={SEASON}&all_years=1")
    assert set(full.get_json()["game_logs_by_year"]) == {"2025", str(SEASON)}
    assert calls == [SEASON, 2025]  # newest first, as before
    appmod._GAME_LOGS_CACHE.clear()


def test_game_logs_caller_pins():
    # Compare genuinely renders all years: it opts in explicitly.
    body = APPJS.split("function _cmpLoadGameLogs", 1)[1].split(
        "\nfunction ", 1)[0]
    assert "&all_years=1" in body
    # Rankings quicklook picks the newest season with games from the
    # payload: it opts in too (its fetch carries no season param).
    assert "'/api/player-game-logs/' + encodeURIComponent(p.id) + '?all_years=1'" in RANKINGS
    # The modal Stats tab opts in too: it renders every season's game log,
    # newest first (Kaedon, 2026-12-21: it used to show all the games).
    stats = PM.split("let logsUrl = `/api/player-game-logs/", 1)[1].split("`", 1)[0]
    assert "&all_years=1" in stats


def test_weekly_metrics_route_consumes_shared_service(monkeypatch):
    import routes.players_bp as bp
    from dashboard_services import weekly_series as ws

    bp._METRICS_RESPONSE_CACHE.clear()
    ws.clear_local()
    calls = []

    def fake_weeks(pid, season):
        calls.append((pid, season))
        return [{"week": 1, "snap_pct": 92.0}]

    monkeypatch.setattr(ws, "get_weekly_metrics_weeks", fake_weeks)
    monkeypatch.setattr(bp, "get_nfl_state",
                        lambda: {"season": SEASON, "season_type": "reg"})
    client = appmod.app.test_client()
    resp = client.get(f"/api/player-weekly-metrics/{PID}?season={SEASON}")
    assert resp.status_code == 200
    assert resp.get_json() == {"player_id": PID, "season": SEASON,
                               "weeks": [{"week": 1, "snap_pct": 92.0}]}
    assert calls == [(PID, SEASON)]
    bp._METRICS_RESPONSE_CACHE.clear()


# ── 7. Player role pool precompute ───────────────────────────────────────

def _role_pool():
    def series(weeks_pts):
        return [{"week": i + 1, "targets": 8, "carries": 2, "receptions": 6,
                 "snap_pct": 80.0, "target_share": 25.0, "carry_share": 10.0,
                 "rec_yards": 70, "rush_yards": 10, "ppr_pts": pts,
                 "rz_targets": 1, "rz_carries": 0}
                for i, pts in enumerate(weeks_pts)]

    return {
        "1": {"pos": "WR", "team": "BUF", "name": "Alpha",
              "series": series([20, 22, 18, 21, 19, 20])},
        "2": {"pos": "WR", "team": "BUF", "name": "Beta",
              "series": series([10, 9, 11, 10, 8, 9])},
        "3": {"pos": "WR", "team": "MIA", "name": "Gamma",
              "series": series([15, 14, 16, 15, 13, 14])},
        "4": {"pos": "RB", "team": "BUF", "name": "Delta",
              "series": series([12, 13, 11, 12, 14, 12])},
    }


def test_pool_computed_matches_full_compute_pool():
    from dashboard_services import player_roles as pr

    pool = _role_pool()
    win = {p: {**e, "series": pr._window_series(e["series"], "season")}
           for p, e in pool.items()}
    full = pr.compute_pool(win, {})
    pr.clear_pool_computed_cache()
    cached = pr._pool_computed("WR", SEASON, "season", win, {})
    assert set(cached) == {"1", "2", "3"}
    for pid in cached:
        assert cached[pid]["score"] == full[pid]["score"]
        assert cached[pid]["axes"] == full[pid]["axes"]
        assert cached[pid]["feats"] == full[pid]["feats"]
        assert cached[pid]["feat_pct"] == full[pid]["feat_pct"]
    # Second call is a cache hit (same object served back).
    again = pr._pool_computed("WR", SEASON, "season", win, {})
    assert again is cached
    pr.clear_pool_computed_cache()


def test_pool_computed_shared_store_hit(monkeypatch):
    from dashboard_services import player_roles as pr
    from dashboard_services import player_details_store as store_mod

    store = _FakeStore()
    monkeypatch.setattr(store_mod, "get_json", store.get_json)
    monkeypatch.setattr(store_mod, "set_json", store.set_json)
    pool = _role_pool()
    win = {p: {**e, "series": e["series"]} for p, e in pool.items()}
    pr.clear_pool_computed_cache()
    first = pr._pool_computed("WR", SEASON, "season", win, {})
    assert any(ns == "rolepool" for ns, _k in store.data)
    pr.clear_pool_computed_cache()  # simulate a recycled worker
    second = pr._pool_computed("WR", SEASON, "season", win, {})
    assert second == first
    pr.clear_pool_computed_cache()


def test_role_payload_default_path_uses_pool_cache(monkeypatch):
    from dashboard_services import player_roles as pr

    pool = _role_pool()
    monkeypatch.setattr(pr, "load_pool", lambda season: pool)
    monkeypatch.setattr(pr, "get_pbp_tables", lambda season, window: None)
    monkeypatch.setattr(pr, "load_pa_feats", lambda win_pool, season: {})
    pr.clear_pool_computed_cache()
    payload = pr.build_player_payload("1", SEASON, "season")
    assert payload is not None and payload["player_id"] == "1"
    # Direct compute_pool over the full pool must produce the same role.
    direct = pr.build_player_payload(
        "1", SEASON, "season", pool=pool, tables=None, pa_feats={})
    assert payload["role"] == direct["role"]
    assert payload["comparables"] == direct["comparables"]
    pr.clear_pool_computed_cache()


def test_timeline_subpool_compute_shared_across_players(monkeypatch):
    from dashboard_services import player_roles as pr

    pool = _role_pool()
    calls = []
    real_compute = pr.compute_pool

    def counting(pool_arg, feats=None):
        calls.append(1)
        return real_compute(pool_arg, feats)

    monkeypatch.setattr(pr, "compute_pool", counting)
    pr.clear_pool_computed_cache()
    pr.build_player_payload("1", SEASON, "season", pool=pool,
                            tables=None, pa_feats={})
    first_calls = len(calls)
    assert first_calls > 1  # main compute + per-week timeline computes
    pr.build_player_payload("2", SEASON, "season", pool=pool,
                            tables=None, pa_feats={})
    # Second player: only its own main compute runs; every timeline
    # sub-pool compute is a fingerprint cache hit.
    assert len(calls) - first_calls == 1
    pr.clear_pool_computed_cache()


def test_no_early_fetch_role_or_news_in_modal_source():
    body = PM.split("function _pmStartEarlyFetches", 1)[1].split(
        "\nfunction ", 1)[0]
    assert "/api/player-role/" not in body
    assert "/api/player-news/" not in body
    # The lazy loaders remain: role via the Advanced sub-tab switch,
    # news via the Overview section loader.
    assert "if (sub === 'role') pmRoleLoad(false);" in PM
    assert "function _pmLoadNews()" in PM


def test_pbp_tables_shared_roundtrip():
    from dashboard_services import player_roles as pr

    tables = pr.build_pbp_tables_from_rows([
        {"play_type": "pass", "week": 1, "passer_player_id": "Q1",
         "receiver_player_id": "W1", "pass_location": "left",
         "air_yards": 15, "complete_pass": 1, "yards_after_catch": 5,
         "yards_gained": 20, "pass_touchdown": 0, "interception": 0,
         "first_down_pass": 1},
        {"play_type": "run", "week": 1, "rusher_player_id": "R1",
         "run_location": "left", "run_gap": "end", "yards_gained": 7,
         "rush_touchdown": 0, "first_down_rush": 1, "down": 1,
         "ydstogo": 10},
    ], {}, {1}, {1}, {1}, "season", True)
    encoded = pr._tables_encode(tables)
    import json as _json
    _json.dumps(encoded)  # must be JSON-safe for the shared store
    assert pr._tables_decode(encoded) == tables


# ── 8. News SWR ──────────────────────────────────────────────────────────

def test_news_swr_stale_serves_and_refreshes_in_background():
    from dashboard_services import news_swr

    news_swr.clear_local()
    store = _FakeStore()
    calls = []

    def builder_v1():
        calls.append(1)
        return {"player_id": PID, "news": [{"t": "old"}], "signals": [],
                "blurbs": [], "sources_failed": []}

    # Cold miss: synchronous build.
    out = news_swr.get_or_refresh(PID, builder_v1, store=store)
    assert out["news"] == [{"t": "old"}] and calls == [1]

    def builder_v2():
        calls.append(2)
        return {"player_id": PID, "news": [{"t": "new"}], "signals": [],
                "blurbs": [], "sources_failed": []}

    # Stale copy (past FRESH, inside STALE): served immediately, refresh
    # runs in the background.
    stale_now = time.time() + news_swr.FRESH_TTL_SECONDS + 60
    out = news_swr.get_or_refresh(PID, builder_v2, store=store, now=stale_now)
    assert out["news"] == [{"t": "old"}]
    assert news_swr.wait_for_refresh(PID, timeout=5.0)
    assert calls == [1, 2]
    # The refreshed copy is now the cached one.
    out = news_swr.get_or_refresh(PID, builder_v2, store=store)
    assert out["news"] == [{"t": "new"}]
    assert calls == [1, 2]  # fresh hit: no further build
    news_swr.clear_local()


def test_news_swr_cold_miss_is_synchronous():
    from dashboard_services import news_swr

    news_swr.clear_local()
    out = news_swr.get_or_refresh(
        "9999", lambda: {"player_id": "9999", "news": [1], "signals": [],
                         "blurbs": [], "sources_failed": []},
        store=_FakeStore())
    assert out["news"] == [1]
    news_swr.clear_local()


def test_news_route_uses_swr(monkeypatch):
    import routes.players_bp as bp
    from dashboard_services import news_swr

    news_swr.clear_local()
    monkeypatch.setattr(
        bp, "_build_player_news_payload",
        lambda pid: {"player_id": pid, "name": "Josh Allen",
                     "news": [{"t": "x"}], "signals": [], "blurbs": [],
                     "sources_failed": []})
    client = appmod.app.test_client()
    resp = client.get(f"/api/player-news/{PID}")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["news"] == [{"t": "x"}] and data["name"] == "Josh Allen"
    news_swr.clear_local()


# ── 9. Def rankings shared precompute ────────────────────────────────────

def _def_rows(season, week):
    if week > 2:
        return {}
    return {
        "KC": {"pts_allow": 20.0, "yds_allow": 300.0, "sack": 2.0,
               "int": 1.0, "fum_rec": 0.0},
        "BUF": {"pts_allow": 10.0, "yds_allow": 250.0, "sack": 3.0,
                "int": 0.0, "fum_rec": 1.0},
    }


def test_def_rankings_precompute_and_payload():
    from dashboard_services import def_rankings as dr

    dr.clear_local()
    pre = dr.compute_season_def_rankings(
        SEASON, _def_rows, ["BUF", "KC"], {"KC": {"QB": {"rank": 5}}})
    payload = dr.payload_for(pre, "KC", SEASON)
    assert payload == {
        "team": "KC", "season": SEASON, "games": 2,
        "metrics": {
            "pts_allow_pg": {"value": 20.0, "rank": 2, "teams": 2},
            "yds_allow_pg": {"value": 300.0, "rank": 2, "teams": 2},
            "sacks": {"value": 4.0, "rank": 2, "teams": 2},
            "takeaways": {"value": 2.0, "rank": 1, "teams": 2},
        },
        "vs_position": {"QB": {"rank": 5}},
    }
    buf = dr.payload_for(pre, "BUF", SEASON)
    assert buf["metrics"]["pts_allow_pg"] == {"value": 10.0, "rank": 1,
                                               "teams": 2}


def test_def_rankings_shared_hit_skips_rebuild():
    from dashboard_services import def_rankings as dr

    dr.clear_local()
    store = _FakeStore()
    builds = []

    def builder():
        builds.append(1)
        return dr.compute_season_def_rankings(SEASON, _def_rows,
                                              ["BUF", "KC"], {})

    first = dr.get_season_def_rankings(SEASON, builder, store=store)
    assert builds == [1]
    dr.clear_local()  # recycled worker: local cache gone
    second = dr.get_season_def_rankings(SEASON, builder, store=store)
    assert second == first and builds == [1]  # shared hit, never slower
    dr.clear_local()


def test_def_rankings_route_uses_precompute(monkeypatch):
    from dashboard_services import def_rankings as dr

    dr.clear_local()
    appmod._DEF_RANKINGS_CACHE.clear()
    monkeypatch.setattr(appmod, "load_teams_index",
                        lambda: {"KC": {}, "BUF": {}})
    monkeypatch.setattr(appmod, "_week_stat_index_rows",
                        lambda season, week: _def_rows(season, week))
    monkeypatch.setattr(appmod, "_compute_defense_vs_position",
                        lambda season: {"teams": {}})
    client = appmod.app.test_client()
    resp = client.get(f"/api/player-def-rankings/KC?season={SEASON}")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["games"] == 2
    assert data["metrics"]["pts_allow_pg"]["value"] == 20.0
    appmod._DEF_RANKINGS_CACHE.clear()
    dr.clear_local()


# ── 10. League deferred split ────────────────────────────────────────────

_BUNDLE = {
    "player_id": PID, "deferred": True,
    "value_history": [{"value": 1.0}],  # must NOT be served for a league
    "value_history_redraft": [],
    "value_trend": {"x": 1},
    "prospect_data": {"grade": 88.0},
    "has_prospect_data": True,
    "on_breakout_board": True,
    "has_breakout_call": True,
    "breakout_call": {"id": 7},
    "playoff_sos": {"rank": 99},  # must NOT be served for a league
    "has_game_logs": True,
    "has_advanced_metrics": True,
    "is_rookie": True,
    "stats": {"ppg": 1.0},
}

_CORE = {
    "player_id": PID, "name": "Josh Allen", "position": "QB",
    "team": "BUF",
    "stats": {"ppg": 25.0, "ppg_rank": 2, "ppg_ovr_rank": 3,
              "ppg_season": SEASON, "ppg_games": 10, "total_pts": 250.0,
              "total_pts_rank": 2, "total_pts_ovr_rank": 3,
              "scoring_data_status": "unavailable"},
}


def test_league_split_takes_independent_sections_from_bundle(monkeypatch):
    # The independent sections' builds must be SKIPPED, not recomputed.
    def boom(*a, **k):
        raise AssertionError("independent section build ran in the split")

    monkeypatch.setattr(appmod, "_prospect_data_for_player", boom)
    monkeypatch.setattr(appmod, "_player_nfl_eligibility_cached", boom)
    monkeypatch.setattr(appmod, "_breakout_flags_cached", boom)
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "_cached_value_history",
                        lambda pid, **k: [{"value_1qb": 50.0,
                                           "value_sf": 60.0, "value": 50.0}])
    monkeypatch.setattr(appmod, "_playoff_sos_for",
                        lambda *a, **k: (3, 32, "easy"))
    monkeypatch.setattr(appmod, "_playoff_sos_weeks_for", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "_playoff_fpts_max", lambda *a, **k: None)
    from utils import utils as _u
    monkeypatch.setattr(_u, "load_relevant_index",
                        lambda *a, **k: {PID: {"pos": "QB", "team": "BUF"}})

    out = appmod._player_details_deferred_league_split(
        PID, SEASON, "sleeper", "L1", "1qb", 10, dict(_CORE), dict(_BUNDLE))
    assert out is not None
    # Independent sections from the bundle:
    assert out["prospect_data"] == {"grade": 88.0}
    assert out["has_prospect_data"] is True
    assert out["on_breakout_board"] is True
    assert out["breakout_call"] == {"id": 7}
    assert out["has_game_logs"] is True
    assert out["has_advanced_metrics"] is True
    assert out["is_rookie"] is True
    # League-varying fields from the league build, NOT the bundle:
    assert out["playoff_sos"]["rank"] == 3
    assert out["value_history"] == [{"value_1qb": 50.0, "value_sf": 60.0,
                                     "value": 50.0}]
    assert out["stats"]["ppg"] == 25.0
    assert set(out) == set(appmod._player_details_deferred_subset(
        {"player_id": PID, "stats": {}}))


def test_league_split_no_bundle_falls_back(monkeypatch):
    # The handler only calls the split with a bundle + core payload; a
    # missing bundle means today's path (bundle get returns (None, None)
    # and the split is never invoked). Pin the get's contract instead:
    bundle, status = appmod._player_bundle_get("nope-" + PID, SEASON,
                                               "1qb", 10)
    assert bundle is None and status is None
    out = appmod._player_details_deferred_league_split(
        PID, SEASON, "sleeper", "L1", "1qb", 10, dict(_CORE), None)
    assert out is None
