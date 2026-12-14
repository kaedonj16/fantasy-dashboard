"""Bandwidth fixes (Dec 14 audit, PR A): slim league-players views and
cacheable fetches for the Draft Room / Cheat Sheet / Trade Intel, the
ScoreZone live cache's ETag-only polling, the shared my-leagues accessor,
and weekly-bulk response caching."""
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).parents[1]


def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ── Draft Room slim view ─────────────────────────────────────────────────────

def test_slim_draft_payload_keeps_room_fields_and_every_row():
    from dashboard_services.league_players_board import slim_draft_payload

    payload = {
        "tier_thresholds": {"1qb": {"12": [100]}},
        "adp_sources": {"startup": "sleeper"},
        "forward_adp": {"available": False},
        "players": [
            {
                "id": "1", "name": "Starter WR", "position": "WR",
                "team": "DET", "age": 24.1, "bye_week": 5,
                "injury": "Questionable", "years_exp": 3,
                "value": 800, "sf_value": 700, "value_12": 810,
                "redraft_value_1qb": 90, "avg_pick": 12.4,
                "sf_avg_pick": 11.0, "rookie_avg_pick": 3.2,
                "adp_n": 40, "sf_adp_n": 30, "rookie_adp_n": 12,
                "adp_by_source": {"sleeper": {"avg_pick": 12.0}},
                "proj_ppg": 16.2, "proj_ppg_by": {"ppr": 16.2},
                "market_vs_adp_1qb": -3, "sf_market_vs_adp": -5,
                "market_vs_adp": -4,
                "prospect_score": 88, "prospect_tier": 1,
                "breakout_score": 42, "projected_role": "WR1",
                "rank_change_7d": 2, "is_rookie": False,
                "espnHeadshot": "https://example/x.png",
                "vorp": 40, "calibration_source": "internal",
            },
            {
                "id": "k", "name": "Kicker", "position": "K",
                "value": 10, "avg_pick": 180.0,
            },
            {
                "id": "pick", "name": "2027 1.01", "position": "PICK",
                "value": 999,
            },
            {
                "id": "r", "name": "Rookie RB", "position": "RB",
                "value": 0, "is_rookie": True,
            },
        ],
    }

    slim = slim_draft_payload(payload)
    # The room filters pool membership itself: no row is dropped.
    assert [p["id"] for p in slim["players"]] == ["1", "k", "pick", "r"]
    row = slim["players"][0]
    for key in ("bye_week", "injury", "years_exp", "adp_n", "sf_adp_n",
                "rookie_adp_n", "market_vs_adp_1qb", "sf_market_vs_adp",
                "prospect_score", "breakout_score", "projected_role",
                "proj_ppg_by", "adp_by_source", "espnHeadshot"):
        assert key in row, key
    assert "vorp" not in row
    assert "calibration_source" not in row
    # Top-level blocks the room reads pass through intact.
    assert slim["tier_thresholds"] == payload["tier_thresholds"]
    assert slim["adp_sources"] == payload["adp_sources"]
    assert slim["forward_adp"] == payload["forward_adp"]
    # Input is not mutated.
    assert payload["players"][0]["vorp"] == 40


def test_draft_room_fetches_the_slim_view_with_default_cache():
    script = _read("static/draft_room.js")
    assert "var params = ['view=draft'];" in script
    assert "return fetch(url).then(function(r){" in script


# ── Cheat Sheet: slim view was already used; no-store was the leak ──────────

def test_cheat_sheet_prefetch_uses_default_cache():
    from dashboard_services.pages.cheat_sheet_page import build_cheat_sheet_body

    body = build_cheat_sheet_body("league-123", 2026, "sleeper", is_superflex=True)
    assert "view=board" in body
    assert "fetch(url)" in body
    assert "no-store" not in body


def test_cheat_sheet_no_store_only_on_explicit_refresh():
    script = _read("static/cheat_sheet.js")
    assert "function loadPlayers(forceFresh)" in script
    assert "if (forceFresh) fetchOpts.cache = 'no-store';" in script
    assert "loadPlayers(true)" in script
    # The league-players load path no longer hard-codes no-store fetches
    # (the separate /api/schedule fetch keeps its own no-store).
    assert "fetch(url, fetchOpts)" in script
    assert "cache: 'no-store', signal: playerAbort" not in script


# ── Trade Intel: search view covers its player search ────────────────────────

def test_trade_intel_search_uses_the_search_view():
    src = _read("dashboard_services/pages/trade_intel_page.py")
    assert "fetch('/api/league-players?view=search')" in src
    assert "fetch('/api/league-players', " not in src


# ── ScoreZone live cache: ETag polling, gated modal re-arm ──────────────────

def test_sz_live_cache_has_no_cache_buster():
    script = _read("static/app.js")
    assert "&_cb=" not in script
    assert "scorezone-data?scope=league" in script


def test_sz_modal_rearm_is_gated_to_visible_live_games():
    script = _read("static/app.js")
    assert "function _gameLive(data, pid)" in script
    assert "if (document.hidden) return;" in script
    assert "if (!_gameLive(window.__brSzLiveCache.peek('full'), pid)) return;" in script
    # Lite-first movement check before pulling the full payload again.
    assert "window.__brSzLiveCache.get('lite', 0, function (lite)" in script


# ── my-leagues: one shared accessor, no private bypasses ────────────────────

def test_my_leagues_reads_go_through_the_shared_accessor():
    script = _read("static/app.js")
    # The old private bypass shape is gone; the only direct fetch of the
    # endpoint is the shared accessor's own (single-flight) request.
    assert "await fetch('/api/my-leagues', { cache: 'no-store' })" not in script
    assert "inflight = fetch('/api/my-leagues', {cache:'no-store'" in script
    assert script.count("window.brGetMyLeagues()") >= 2


# ── weekly-bulk: leaderboard-style caching + ETag ────────────────────────────

@pytest.fixture
def stub_bulk(monkeypatch):
    import data_building.advanced_metrics as am

    def _fake(season=None, week_start=None, week_end=None, position=None,
              limit=5000, offset=0):
        return {"byId": {"1": {"name": "Test Player"}}, "keys": []}

    monkeypatch.setattr(am, "get_all_weekly_metrics_bulk", _fake)
    from dashboard_services import api as _api
    _api.get_nfl_state.clear_cache()
    return am


def test_weekly_bulk_response_is_cacheable_with_etag(offline_client, stub_bulk):
    resp = offline_client.get("/api/advanced-metrics/weekly-bulk")
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control") == "private, max-age=300"
    etag = resp.headers.get("ETag")
    assert etag
    again = offline_client.get(
        "/api/advanced-metrics/weekly-bulk", headers={"If-None-Match": etag}
    )
    assert again.status_code == 304
