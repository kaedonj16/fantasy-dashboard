"""Generic-body viewer restores (the other #3934/#3936/#3930 casualties).

Three Dec 22 conversion casualties, one PR:

FIX 1 (offseason dashboard, #3934): page_dashboard builds the
offseason body generic (viewer-stripped, cached per league), but the
offseason builder had no lazy mounts -- its season review card, Front
Office prompt, and projected playoff-odds tile are viewer-gated, so
they rendered "" for everyone and the Report tab opened empty. The
generic offseason body now carries mounts for all three, filled per
viewer from /api/dashboard-section exactly like the in-season body
(gm dispatches on the ctx's offseason_mode; review reuses the
in-season renderer; os_playoff is the offseason tile).

FIX 2 (recap premium gate, #3936): pinned end-to-end in
tests/test_recap_batch_perf.py; the builder-level pins live here --
build_recap_body hands the gate the snapshot's account_id, so the
verdict is a function of the identity the shared-body cache key
carries, never of the live session running the build.

FIX 3 (Weekly Hub swaps chip, #3930): the league-cached generic hub
body baked the "N swaps" chip from ctx["lineup_swap_count"], a value
only the Lineup tab build sets -- for whoever built it last on that
worker's shared ctx. The generic body now renders no chip; the
/api/weekly-tab response carries the requesting viewer's own count
and the client stamps it on every Lineup fill.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

ROOT = Path(__file__).resolve().parents[1]
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")
HUB_SRC = (ROOT / "dashboard_services" / "pages" / "weekly_hub_page.py").read_text(encoding="utf-8")
OS_SRC = (ROOT / "dashboard_services" / "pages" / "offseason_dashboard_page.py").read_text(encoding="utf-8")


# ── FIX 1: offseason dashboard ─────────────────────────────────────────

@pytest.fixture()
def offseason_env(monkeypatch):
    """Neutralize the app-level offseason dependencies that need a
    real league ctx (value tables, teams overview, sim caches)."""
    import app as appmod

    monkeypatch.setattr(
        appmod, "_render_season_review_card",
        lambda ctx, rid, dfw, ts: "REVIEW-CARD" if rid else "")
    monkeypatch.setattr(appmod, "_render_do_next_waiver_card",
                        lambda *a, **k: "")
    monkeypatch.setattr(appmod, "build_teams_overview", lambda **kw: {})
    monkeypatch.setattr(
        appmod, "render_dashboard_teams_sidebar",
        lambda ctx, teams_ctx, filled_label=None: ("", "Teams"))
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "load_pick_value_table", lambda: {})
    monkeypatch.setattr(appmod, "_league_is_redraft", lambda ctx: False)
    monkeypatch.setattr(appmod, "_waiver_value_keys",
                        lambda ctx: ("value", "value"))
    monkeypatch.setattr(appmod, "_nfl_regular_season_kickoff_ms",
                        lambda season: None)
    monkeypatch.setattr(appmod, "_ranking_movement", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_playoff_sim_cached", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "_playoff_tile_from_cache",
                        lambda *a, **k: None)
    monkeypatch.setattr(appmod, "_section_title_link",
                        lambda *a, **k: "Snapshot")
    monkeypatch.setattr(appmod, "_team_pick_value", lambda *a, **k: 0.0)
    monkeypatch.setattr(appmod, "te_premium_from_settings", lambda s: None)
    monkeypatch.setattr(appmod, "apply_te_premium", lambda v, pos, tep: v)
    monkeypatch.setattr(appmod, "url_for", lambda *a, **k: "/x")
    from dashboard_services.pages import offseason_dashboard_page as osp
    return osp


def _os_ctx(viewer):
    return {
        "league": {"name": "L", "settings": {}},
        "platform": "sleeper", "season": 2026, "league_id": "L1",
        "rosters": [], "users": [], "roster_map": {},
        "picks_by_roster": {}, "players_index": {}, "players_map": {},
        "teams_index": {}, "viewer": viewer,
        "df_weekly": None, "team_stats": None, "latest_draft": None,
        "draft_capital_available": True, "scoring_settings": {},
        "offseason_mode": True,
    }


def test_offseason_generic_body_carries_mounts_not_viewer_cards(offseason_env):
    osp = offseason_env
    ctx = _os_ctx({"viewer_roster_id": 2, "viewer_team_name": "Alpha"})
    body = osp.build_offseason_dashboard_body(ctx, generic=True)
    # All three viewer pieces ride as lazy mounts in their slots.
    assert 'data-dash-section="gm"' in body
    assert 'data-dash-section="review"' in body
    assert 'data-dash-section="os_playoff"' in body
    report = body.index('id="os-jump-report"')
    assert report < body.index('data-dash-section="gm"')
    assert report < body.index('data-dash-section="review"')
    # Nothing viewer-specific is baked into the cached body, even
    # though the ctx handed in carried a viewer stamp.
    assert "Generate Report" not in body
    assert "REVIEW-CARD" not in body
    assert "os-playoff-tile" not in body
    assert "Alpha" not in body
    # The redesign's viewer pieces ride as mounts too: the hero wraps
    # the generic league hero, and the rail cards + Trade Matches are
    # invisible mounts in their slots.
    assert 'data-dash-section="hero"' in body
    assert 'data-dash-section="os_shape"' in body
    assert 'data-dash-section="os_capital"' in body
    assert 'data-dash-section="os_trend"' in body
    assert 'data-dash-section="os_matches"' in body
    # The removed right-rail Roster sidebar never renders.
    assert "os-sidebar-shell" not in body
    # The fill script ships with the body and polls the section API
    # for exactly the offseason sections (the SECTIONS list the
    # re-arm surface iterates).
    assert ("var SECTIONS = ['hero', 'gm', 'review', 'os_playoff', 'os_shape', "
            "'os_capital', 'os_trend', 'os_matches'];") in " ".join(body.split())
    assert "/api/dashboard-section?section=" in body
    # The shared ctx was copied, not stripped in place.
    assert ctx["viewer"] == {"viewer_roster_id": 2,
                             "viewer_team_name": "Alpha"}


def test_offseason_direct_body_renders_viewer_pieces_inline(offseason_env):
    osp = offseason_env
    ctx = _os_ctx({"viewer_roster_id": 2, "viewer_team_name": "Alpha"})
    body = osp.build_offseason_dashboard_body(ctx)
    # The non-generic path is unchanged: real cards inline, no mounts.
    assert 'data-dash-section' not in body
    assert "Generate Report" in body
    assert 'data-viewer-roster-id="2"' in body
    assert "REVIEW-CARD" in body
    assert 'id="os-playoff-tile"' in body
    assert 'data-roster="2"' in body
    # A guest's direct body has none of the viewer pieces.
    guest = osp.build_offseason_dashboard_body(_os_ctx({}))
    assert "Generate Report" not in guest
    assert "os-playoff-tile" not in guest


def test_offseason_gm_section_renderer(offseason_env):
    osp = offseason_env
    out = osp.dashboard_offseason_gm_section_html(
        _os_ctx({"viewer_roster_id": 2, "viewer_team_name": "Alpha"}))
    assert "Front Office Report" in out
    assert "Generate Report" in out
    assert 'data-viewer-roster-id="2"' in out
    assert "Alpha" in out
    # No resolved roster: empty, and the client removes the mount.
    assert osp.dashboard_offseason_gm_section_html(_os_ctx({})) == ""


def test_offseason_playoff_section_renderer(offseason_env):
    osp = offseason_env
    out = osp.dashboard_offseason_playoff_section_html(
        _os_ctx({"viewer_roster_id": 2}))
    assert 'id="os-playoff-tile"' in out
    assert 'data-roster="2"' in out
    # The tile's own fill script rides inside the fragment so the
    # section swap re-activates it.
    assert "/api/playoff-odds?" in out
    assert osp.dashboard_offseason_playoff_section_html(_os_ctx({})) == ""
    # In-season ctxs answer "" -- their dashboard has its own tile.
    in_season = _os_ctx({"viewer_roster_id": 2})
    in_season["offseason_mode"] = False
    assert osp.dashboard_offseason_playoff_section_html(in_season) == ""


def test_dashboard_section_endpoint_dispatches_offseason(offseason_env,
                                                         monkeypatch):
    import app as appmod

    os_ctx = _os_ctx({"viewer_roster_id": 2, "viewer_team_name": "Alpha"})
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: os_ctx)

    def get(section):
        with appmod.app.test_request_context(
                f"/api/dashboard-section?section={section}"
                "&platform=sleeper&league_id=L1&season=2026"):
            resp = appmod.api_dashboard_section()
        return resp.get_json()

    gm = get("gm")
    assert gm["ready"] is True
    assert "Front Office Report" in gm["html"]
    assert "cc-fo-card" not in gm["html"]  # offseason markup, not in-season
    review = get("review")
    assert review["ready"] is True
    assert review["html"] == "REVIEW-CARD"  # the shared in-season renderer
    tile = get("os_playoff")
    assert tile["ready"] is True
    assert 'id="os-playoff-tile"' in tile["html"]

    # The same section name on an in-season ctx keeps the in-season card.
    in_ctx = {
        "league_id": "L1", "current_season": 2026, "platform": "sleeper",
        "viewer": {"viewer_roster_id": 2}, "offseason_mode": False,
    }
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: in_ctx)
    gm_in = get("gm")
    assert gm_in["ready"] is True
    assert "cc-fo-card" in gm_in["html"]
    # os_playoff is offseason-only even when asked on an in-season ctx.
    assert get("os_playoff")["html"] == ""


# ── FIX 3: Weekly Hub swaps chip ───────────────────────────────────────

def test_hub_generic_body_never_bakes_swap_chip():
    # The chip count comes from the per-request Lineup build only:
    # generic builds render none, the client stamps it on fill.
    assert 'None if generic else ctx.get("lineup_swap_count")' in HUB_SRC
    assert "window.__hubSetSwapChip" in HUB_SRC
    # Both Lineup fill paths (generic lazy fill + baked-panel refill)
    # stamp the chip from the tab response.
    assert HUB_SRC.count("d.swap_count") >= 2
    assert HUB_SRC.count("__hubSetSwapChip") >= 3


def test_weekly_tab_endpoint_returns_viewer_swap_count(monkeypatch):
    import app as appmod

    ctx = {"league_id": "L1"}
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    monkeypatch.setattr(appmod, "ensure_weekly_bits", lambda c: None)

    def fake_optimal(c):
        c["lineup_swap_count"] = 3
        return "OPTIMAL-HTML"

    monkeypatch.setattr(appmod, "build_optimal_body", fake_optimal)
    monkeypatch.setattr(appmod, "build_scout_body", lambda c: "SCOUT-HTML")

    with appmod.app.test_request_context(
            "/api/weekly-tab?platform=sleeper&league_id=L1"
            "&season=2026&tab=optimal"):
        payload = appmod.api_weekly_tab().get_json()
    assert payload["ready"] is True
    assert payload["html"] == "OPTIMAL-HTML"
    assert payload["swap_count"] == 3

    with appmod.app.test_request_context(
            "/api/weekly-tab?platform=sleeper&league_id=L1"
            "&season=2026&tab=scout"):
        payload = appmod.api_weekly_tab().get_json()
    assert payload["html"] == "SCOUT-HTML"
    assert "swap_count" not in payload


def test_build_optimal_body_always_stamps_swap_count(monkeypatch):
    from dashboard_services.pages import optimal_page

    # History-only build (This Week unavailable): a stale count left
    # on the shared ctx by an earlier request is cleared, not served.
    monkeypatch.setattr(optimal_page, "_build_lineup_this_week",
                        lambda ctx: ("", None))
    monkeypatch.setattr(optimal_page, "_build_optimal_history",
                        lambda ctx: "HISTORY")
    ctx = {"lineup_swap_count": 7}
    assert optimal_page.build_optimal_body(ctx) == "HISTORY"
    assert ctx["lineup_swap_count"] is None

    # Normal build: the count is this build's own.
    monkeypatch.setattr(optimal_page, "_build_lineup_this_week",
                        lambda ctx: ("THIS-WEEK", 4))
    ctx = {"lineup_swap_count": 7}
    out = optimal_page.build_optimal_body(ctx)
    assert "THIS-WEEK" in out
    assert ctx["lineup_swap_count"] == 4


# ── FIX 2 (builder level): recap premium gate reads the snapshot ───────

def _recap_ctx():
    scores = {1: [100, 90, 110, 95], 2: [105, 99, 101, 88],
              3: [120, 80, 90, 100]}
    rows = []
    for wk in (1, 2, 3):
        for i, rid in enumerate((1, 2, 3, 4)):
            rows.append({"week": wk, "roster_id": rid,
                         "owner": f"Team {rid}",
                         "points": float(scores[wk][i]),
                         "points_against": float(scores[wk][3 - i]),
                         "matchup_id": (i // 2) + 1, "finalized": True,
                         "avatar": ""})
    df = pd.DataFrame(rows)

    def side(rid, pts):
        return {"roster_id": str(rid), "name": f"Team {rid}",
                "lineup_is_historical": True, "starters": [], "bench": [],
                "pts_total": float(pts), "avatar": ""}

    mbw = {wk: [{"matchup_id": 1, "left": side(1, scores[wk][0]),
                 "right": side(2, scores[wk][1])},
                {"matchup_id": 2, "left": side(3, scores[wk][2]),
                 "right": side(4, scores[wk][3])}]
           for wk in (1, 2, 3)}
    from dashboard_services.service import finalize_team_stats
    return {
        "platform": "sleeper", "season": 2026, "league_id": "GATE-L",
        "df_weekly": df,
        "roster_map": {str(i): f"Team {i}" for i in (1, 2, 3, 4)},
        "users": [], "league": {"settings": {"playoff_week_start": 14}},
        "league_settings": {"playoff_week_start": 14},
        "rosters": [{"roster_id": i, "owner_id": str(i), "players": [],
                     "starters": [],
                     "settings": {"wins": 2, "losses": 1, "ties": 0,
                                  "fpts": 300, "fpts_decimal": 0}}
                    for i in (1, 2, 3, 4)],
        "matchups_by_week": mbw,
        "roster_positions": ["QB", "RB", "WR", "FLEX"],
        "players_index": {}, "players_map": {},
        "model_value_table": [],
        "team_stats": finalize_team_stats(df, {}, mbw, [], 3),
        "current_week": 4,
    }


@pytest.fixture()
def recap_gate_env(monkeypatch):
    """Record the premium gate's arguments; keep the rest of the
    recap build's heavy/AI dependencies inert."""
    import app as appmod
    import dashboard_services.ai.weekly_recap as ai_mod
    import dashboard_services.recap_calculations as calc_mod
    from dashboard_services.pages import recap_page

    calls = []

    def fake_gate(username, user_id, league_id, platform="sleeper",
                  season=None, **kw):
        calls.append(kw)
        return False

    monkeypatch.setattr(appmod, "has_premium_for_viewer", fake_gate)
    monkeypatch.setattr(ai_mod, "get_weekly_ai_recap_teaser",
                        lambda: ("TEASER", ""))
    monkeypatch.setattr(ai_mod, "get_weekly_ai_recap",
                        lambda **kw: ("FULL", ""))
    monkeypatch.setattr(calc_mod, "upcoming_week_applicable",
                        lambda *a, **k: False)
    monkeypatch.setattr(appmod, "ensure_activity_bits", lambda ctx: None)
    monkeypatch.setattr(appmod, "ensure_injury_bits", lambda ctx: None)
    return recap_page, calls


def test_recap_build_passes_snapshot_account_to_gate(recap_gate_env):
    recap_page, calls = recap_gate_env
    snap = {"viewer_roster_id": "1", "viewer_username": "alice",
            "viewer_user_id": "u1", "account_id": 4242}
    body = recap_page.build_recap_body(
        _recap_ctx(), selected_week=3, viewer_snapshot=snap)
    assert "TEASER" in body  # the recorded gate answered False
    # The gate judged the snapshot's account -- the identity the
    # shared-body cache key carries -- not any live session.
    assert calls == [{"account_id": 4242}]


def test_recap_build_guest_snapshot_passes_explicit_no_account(recap_gate_env):
    recap_page, calls = recap_gate_env
    snap = {"viewer_roster_id": "", "viewer_username": None,
            "viewer_user_id": None, "account_id": None}
    recap_page.build_recap_body(
        _recap_ctx(), selected_week=3, viewer_snapshot=snap)
    # A guest snapshot passes an explicit None: the gate must not fall
    # back to the session of whoever runs the build.
    assert calls == [{"account_id": None}]


def test_recap_build_without_snapshot_account_keeps_session_gate(recap_gate_env):
    recap_page, calls = recap_gate_env
    # Legacy snapshots (no account_id key at all) keep the gate's
    # default session read, exactly as before this fix.
    snap = {"viewer_roster_id": "1", "viewer_username": "alice",
            "viewer_user_id": "u1"}
    recap_page.build_recap_body(
        _recap_ctx(), selected_week=3, viewer_snapshot=snap)
    assert calls == [{}]
