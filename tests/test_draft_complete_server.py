"""Server/data fixes for completed historical drafts (PR 2 of the
completed-draft audit): immutable picks get a real cache TTL, past-season
draft pools become ETag-cacheable, settled-season playoff odds are
suppressed, and headshot URLs are unified at one combiner width.
"""
from __future__ import annotations

from pathlib import Path

import pytest

flask = pytest.importorskip("flask")

REPO = Path(__file__).resolve().parents[1]
APP_PY = (REPO / "app.py").read_text(encoding="utf-8")
API_PY = (REPO / "dashboard_services" / "api.py").read_text(encoding="utf-8")
BP_PY = (REPO / "routes" / "draft_api_bp.py").read_text(encoding="utf-8")
ROOM_JS = (REPO / "static" / "draft_room.js").read_text(encoding="utf-8")
PAGE_PY = (REPO / "dashboard_services" / "pages" / "draft_room_page.py").read_text(encoding="utf-8")


# ── Picks TTL ───────────────────────────────────────────────────────────────

def test_completed_picks_have_long_ttl_variant():
    assert "@ttl_cache(ttl=3600)\ndef get_draft_picks_completed" in API_PY
    # The live variant keeps its 1s TTL for polling.
    assert "@ttl_cache(ttl=1)\ndef get_draft_picks" in API_PY


def test_live_route_uses_completed_cache_only_when_complete():
    assert "get_draft_picks_completed as _gdp_done" in BP_PY
    assert 'if str(draft.get("status") or "") == "complete":' in BP_PY


@pytest.fixture
def live_client(monkeypatch):
    import dashboard_services.api as api
    import routes.draft_api_bp as bp

    calls = {"live": 0, "done": 0}
    state = {"status": "complete"}

    def fake_draft(_did):
        return {
            "status": state["status"], "type": "season", "season": 2025,
            "league_id": "L1", "settings": {"rounds": 2, "teams": 2},
            "draft_order": {}, "start_time": 0,
        }

    def fake_live(_did):
        calls["live"] += 1
        return [{"player_id": "1", "pick_no": 1, "round": 1, "draft_slot": 1,
                 "picked_by": "u1", "metadata": {"first_name": "A", "last_name": "B"}}]

    def fake_done(_did):
        calls["done"] += 1
        return [{"player_id": "1", "pick_no": 1, "round": 1, "draft_slot": 1,
                 "picked_by": "u1", "metadata": {"first_name": "A", "last_name": "B"}}]

    monkeypatch.setattr(api, "get_draft", fake_draft)
    monkeypatch.setattr(api, "get_draft_picks", fake_live)
    monkeypatch.setattr(api, "get_draft_picks_completed", fake_done)
    monkeypatch.setattr(bp, "_live_draft_type", lambda *a, **k: "startup")
    monkeypatch.setattr(bp, "get_users", lambda *a, **k: [])
    monkeypatch.setattr(bp, "get_traded_picks", lambda *a, **k: [])
    monkeypatch.setattr(bp, "get_rosters", lambda *a, **k: [])

    app = flask.Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(bp.draft_api_bp)
    with app.test_client() as c:
        c._calls = calls  # type: ignore[attr-defined]
        c._state = state  # type: ignore[attr-defined]
        yield c


def test_complete_draft_reads_completed_picks_cache(live_client):
    resp = live_client.get("/api/draft/live?platform=sleeper&draft_id=D1")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "complete"
    assert live_client._calls == {"live": 0, "done": 1}


def test_drafting_draft_reads_live_picks(live_client):
    live_client._state["status"] = "drafting"
    resp = live_client.get("/api/draft/live?platform=sleeper&draft_id=D1")
    assert resp.status_code == 200
    assert live_client._calls == {"live": 1, "done": 0}


# ── Historical pool caching ─────────────────────────────────────────────────

def test_historical_draft_view_is_cacheable_past_seasons_only():
    assert "board_cacheable=bool(_view_draft and _want_season < _cur_season)" in APP_PY


# ── Odds suppression / headshots / preconnect ───────────────────────────────

def test_odds_suppressed_for_settled_past_season():
    sec = ROOM_JS.split("function recapShowsPlayoffOdds(){", 1)[1].split("}", 1)[0]
    assert "Number(state.season) < Number(cfg.currentSeason)" in sec


def test_headshot_combiner_width_unified_at_160():
    assert "_drHiResHeadshot(p.espnHeadshot, 128)" not in ROOM_JS
    assert "_drHiResHeadshot(p.espnHeadshot, 160)" in ROOM_JS
    assert "_drHiResHeadshot(espnHeadshot, 160)" in ROOM_JS
    assert "_drHiResHeadshot(hs, 160)" in ROOM_JS


def test_page_preconnects_headshot_cdns():
    assert '<link rel="preconnect" href="https://a.espncdn.com">' in PAGE_PY
    assert '<link rel="preconnect" href="https://sleepercdn.com">' in PAGE_PY
