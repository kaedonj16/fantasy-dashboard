"""Weekly Hub centered three-column rework (Kaedon, 2026-12-29).

Approved mock: weekly-hub-centered-matchup-mock. Desktop: League Scores
in a slim LEFT rail, the matchup as the CENTER hero, Scorers/Scout/
Lineup in a slim RIGHT rail, both rails sticky, the desktop My Matchup /
League Scores toggle gone, Top Scorers at exactly 3 per position.
Mobile keeps the current tab behaviour as ONE sticky bar with five
tabs labelled Matchups / League / Scorers / Scout / Lineup.

2026-12-30 follow-ups: the League tab is "League", not "Scores"
(Scores next to Scorers read as a duplicate); the right rail tabs are
Scorers / Lineup only - Scout and Playoff Path are launcher cards
opening .for-modal modals, and Lineup renders the compact rail shape.
"""
from __future__ import annotations

import os
import re

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _read(*parts):
    with open(os.path.join(_ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def test_hub_reflow_builds_three_columns_with_rails():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert "wk-hub-three wk-desktop-three" in src
    assert "hub-rail hub-rail-left card" in src
    assert "League Scores" in src
    # The League Scores view node moves into the left rail on desktop
    # and back into the shell on mobile.
    assert "leftRail.appendChild(leagueView)" in src
    assert "lsTabs.insertAdjacentElement('afterend', leagueView)" in src
    # Desktop loads the rail immediately (no toggle click exists there).
    assert "window.brEnsureLeagueScores" in src


def test_hub_three_column_geometry_and_sticky_rails_in_css():
    css = _read("static", "dashboard.css")
    start = css.index("Weekly Hub centered three-column")
    block = css[start:start + 4000]
    # The mock's measured geometry: 262px left, fluid center, 302px
    # right, 16px gap.
    assert "grid-template-columns: 262px minmax(0, 1fr) 302px" in block
    assert "gap: 16px" in block
    assert ".wk-hub-three .hub-rail-left" in block
    assert ".wk-hub-three .wk-hub-col-tabs" in block
    assert block.count("position: sticky") >= 2
    # Desktop toggle hidden in the three-column layout.
    assert ".wk-desktop-three .ls-tabs { display: none; }" in block
    # Banned pill radius must never appear anywhere in the sheet.
    assert "border-radius: 999px" not in css


def test_hub_mobile_five_tab_labels():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    # The five mobile tabs: Matchups / League / Scorers / Scout /
    # Lineup (Kaedon, 2026-12-30: "League", not "Scores").
    assert 'data-tab="league">League</button>' in src
    assert 'data-tab="league">Scores</button>' not in src
    assert 'data-tab="matchups">Matchups</button>' in src
    assert 'data-tab="scorers">Scorers</button>' in src
    assert 'data-tab="scout">Scout</button>' in src
    assert 'data-tab="optimal">Lineup' in src
    # Mobile tab bar sticks under the nav.
    css = _read("static", "dashboard.css")
    start = css.index("Weekly Hub centered three-column")
    block = css[start:start + 9000]
    assert "#weeklyLeftTabs .tab-bar" in block
    assert "position: sticky" in block


def test_ls_live_dot_only_in_live_label_and_winner_bold():
    css = _read("static", "dashboard.css")
    # Exactly one live-dot rule family: the ::before on the LIVE label.
    assert ".ls-status.is-live::before" in css
    assert ".ls-team.is-winner .ls-team-name" in css
    js = _read("static", "app.js")
    # The client stamps the winner class for finals and carries the
    # roster ids the desktop rail click needs to swap the center slide.
    assert "is-winner" in js
    assert "data-ls-lrid" in js
    assert "window.brEnsureLeagueScores" in js
    # Rail clicks resolve the slide by roster pair via scrollToIndex.
    assert "hub-rail-left .ls-card" in js
    assert "window.scrollToIndex" in js


def test_hub_rail_density_and_single_column_scorers():
    css = _read("static", "dashboard.css")
    start = css.index("Weekly Hub centered three-column")
    block = css[start:start + 6000]
    # Rail rows drop the meta / projection / win bar so names fit.
    assert ".hub-rail-left .ls-team-meta" in block
    assert ".hub-rail-left .ls-team-proj" in block
    assert ".hub-rail-left .ls-card .m-win-bar" in block
    # Scorers stack in one column inside the 302px right rail.
    assert ".wk-hub-three #weeklyLeftTabs.wk-desktop .wk-scorers-grid" in block
    assert "grid-template-columns: minmax(0, 1fr)" in block


def test_hub_scorers_exactly_three_per_position_call_sites():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert "top_n=3" in src
    assert "top_n=5" not in src


def test_rail_team_names_wrap_never_ellipsize():
    # Kaedon, 2026-12-30: left-rail team names truncated mid-word.
    # The shared .ls-team-name rule is nowrap/ellipsis; the hub's
    # League Scores view (desktop rail AND mobile Scores panel, same
    # node) must override it to wrap.
    css = _read("static", "dashboard.css")
    rail = css.index(".hub-rail-left .ls-team-name {")
    rail_block = css[rail:rail + 400]
    assert "white-space: normal" in rail_block
    assert "text-overflow: clip" in rail_block
    view = css.index('.weekly-hub [data-ls-view="league"] .ls-team-name {')
    view_block = css[view:view + 400]
    assert "white-space: normal" in view_block
    assert "overflow: visible" in view_block


def test_rail_scorers_use_mock_compact_geometry():
    # Kaedon, 2026-12-30: port the mock's compact Top Scorers rows.
    # The wide-column desktop fill (flex: 1 rows sharing the panel
    # height) must be off inside the rail, and the rows take the
    # mock's measured compact values.
    css = _read("static", "dashboard.css")
    start = css.index("Top Scorers compactness ported from the approved mock")
    block = css[start:start + 3500]
    assert ".wk-hub-three #weeklyLeftTabs.wk-desktop .wk-srow { flex: none; }" in block
    assert "grid-template-columns: 14px 38px minmax(0, 1fr) 56px" in block
    assert "height: 50px" in block
    assert ".wk-hub-three .wk-srow[data-top] { height: 58px; }" in block
    assert ".wk-hub-three .wk-pos-head { height: 36px; }" in block
    assert ".wk-hub-three .wk-nm { font-size: 13.5px; }" in block
    assert ".wk-hub-three .wk-tm { font-size: 11.5px; }" in block


def test_highlights_band_gone_from_hub_page():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert "week-leaders-band" not in src
    assert "wk-leaders-strip" not in src
    assert "_render_weekly_highlights" not in src


def test_scout_is_a_modal_not_a_rail_panel():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    # No Scout tab panel in the tab-panels stack anymore.
    assert '<div class="tab-panel" data-tab="scout">' not in src
    # The report renders inside the .for-modal shell, filled by the
    # same lazy slot the tab used to carry.
    assert 'id="hubScoutModal"' in src
    assert 'id="hubScoutModalBody">{scout_panel_content}' in src
    assert "data-hub-lazy-tab='scout'" in src
    # Rail launcher card with the summary slot the fill stamps.
    assert 'data-hub-open="scout"' in src
    assert "data-hub-scout-summary" in src
    assert "__hubSetScoutSummary" in src
    # The Scout tab button is mobile-only (opens the modal via
    # wkActivateTab's scout case + the capture-phase interception).
    assert 'class="tab-btn wk-scout-tab" data-tab="scout"' in src
    assert "if (tab === 'scout') {{" in src
    assert "hubOpenModal('hubScoutModal')" in src
    css = _read("static", "dashboard.css")
    assert "#weeklyLeftTabs .wk-scout-tab { display: none; }" in css
    assert "#weeklyLeftTabs.wk-desktop .wk-scout-tab { display: none; }" in css
    # The overlay's display:flex must not defeat the hidden attribute.
    assert ".hub-modal-overlay[hidden] { display: none; }" in css


def test_playoff_path_launcher_and_modal_gated_like_the_tab():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert "_hub_playoff_path_live" in src
    assert 'data-hub-open="path"' in src
    assert 'id="hubPathModal"' in src
    assert 'id="playoffPathPanel"' in src
    # The modal loader mirrors initPlayoffPath: same endpoints, same
    # renderers, gate-no removes the launchers.
    assert "/api/playoff-scenarios" in src
    assert "_renderBracketPath" in src
    assert "_renderPlayoffPath" in src
    # Mobile copy of the launcher inside the Matchups panel.
    assert "hub-launcher-mobile" in src


def test_playoff_path_gate_helper_windows():
    import pytest

    pytest.importorskip("pandas")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "weekly_hub_page_gate",
        os.path.join(_ROOT, "dashboard_services", "pages",
                     "weekly_hub_page.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gate = mod._hub_playoff_path_live
    # pws 15 -> 14 regular weeks. Final-weeks window: 1..5 left.
    assert gate(15, 10, 9, False, False) is True    # 5 weeks left
    assert gate(15, 9, 8, False, False) is False    # 6 weeks left
    assert gate(15, 14, 13, False, False) is True   # 1 week left
    # Playoff mode: current week at/after the playoff start.
    assert gate(15, 15, 14, False, False) is True
    assert gate(15, 17, 16, True, False) is True
    # Fail closed: unknown playoff start, offseason.
    assert gate(0, 10, 9, False, False) is False
    assert gate(None, 10, 9, False, False) is False
    assert gate(15, 10, 9, False, True) is False


def test_weekly_tab_endpoint_carries_scout_summary_and_lineup_rail():
    src = _read("app.py")
    block = src[src.index("def api_weekly_tab"):]
    block = block[:block.index("@app.route", 10)]
    assert '"scout_summary": ctx.get("scout_summary")' in block
    assert "render_lineup_rail_html(ctx)" in block
    # No rail data -> the compact no-lineup note, never the wide body.
    assert "render_lineup_rail_fallback_html(ctx)" in block


def test_lineup_rail_chip_follows_slot_with_site_normalisations():
    from dashboard_services.pages.optimal_page import (
        render_lineup_rail_html,
    )

    ctx = {"_lw_rail_data": {
        "week": 17, "opp_name": "Opp", "actual": 10.0, "optimal": 10.0,
        "missed": 0.0,
        "starters": [
            {"slot": "FLEX", "pid": "a", "name": "Flex Guy", "pos": "WR",
             "team": "BAL", "pts": 17.2, "optimal_pid": "a",
             "optimal_name": "Flex Guy"},
            {"slot": "K", "pid": "b", "name": "Kicker Guy", "pos": "PK",
             "team": "CIN", "pts": 7.8, "optimal_pid": "b",
             "optimal_name": "Kicker Guy"},
            {"slot": "SUPER/FLEX", "pid": "c", "name": "Second QB",
             "pos": "QB", "team": "BUF", "pts": 21.0,
             "optimal_pid": "c", "optimal_name": "Second QB"},
        ],
        "bench": [], "swaps": [],
    }}
    rail = render_lineup_rail_html(ctx)
    # FLEX starter wears the FLEX chip, not his WR colour.
    assert "pos-badge FLEX lw-rslot'>FLEX<" in rail
    # Sleeper PK normalises to the K chip (a PK class does not exist
    # in the badge set and rendered invisible).
    assert "pos-badge K lw-rslot'>K<" in rail
    assert "pos-badge PK" not in rail
    # Superflex uses the badge set's short SF form.
    assert "pos-badge SF lw-rslot'>SF<" in rail


def test_lineup_rail_fallback_is_compact_with_full_toggle():
    from dashboard_services.pages.optimal_page import (
        render_lineup_rail_fallback_html,
    )

    html = render_lineup_rail_fallback_html({})
    assert "lw-rail" in html and "lw-rempty" in html
    assert "data-lw-full-toggle" in html
    assert "lw-table" not in html


def test_hub_modal_polish_and_scorer_name_wrap_css():
    css = _read("static", "dashboard.css")
    # Both hub modals share the wide .for-modal template.
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert src.count("for-modal hub-modal hub-modal-wide") == 2
    # Loading bodies pre-sized; mobile sheet mirrors the player modal.
    assert ".hub-modal [data-hub-lazy-tab]" in css
    assert "#playoffPathPanel { min-height: 340px; }" in css
    assert ".hub-modal {\n        height: 88dvh;" in css
    # Rail scorer names wrap instead of ellipsizing.
    assert ".wk-hub-three .wk-nm {" in css
    assert "#weeklyLeftTabs.wk-mobile .wk-nm {" in css
    # Phone header: the header row wraps (controls drop to their own
    # right-aligned line) instead of clipping the week select off the
    # card's right edge when ScoreZone and the Wrapped pill coexist.
    assert ".weekly-hub .week-selector { margin-left: auto; }" in css


def test_lineup_rail_render_is_compact_and_complete():
    import pytest

    pytest.importorskip("pandas")
    from dashboard_services.pages.optimal_page import (
        build_optimal_body,
        render_lineup_rail_html,
    )

    players = {
        "q1": {"name": "Josh Allen", "pos": "QB", "team": "BUF"},
        "r1": {"name": "Bijan Robinson", "pos": "RB", "team": "ATL"},
        "r2": {"name": "Weak Back", "pos": "RB", "team": "NYJ"},
        "w1": {"name": "Ja'Marr Chase", "pos": "WR", "team": "CIN"},
        "t1": {"name": "Trey McBride", "pos": "TE", "team": "ARI"},
        "b1": {"name": "Bench Back", "pos": "RB", "team": "DAL"},
        "oq": {"name": "Justin Herbert", "pos": "QB", "team": "LAC"},
        "or1": {"name": "Saquon Barkley", "pos": "RB", "team": "PHI"},
    }
    proj = {"q1": 24.0, "r1": 18.0, "r2": 8.0, "w1": 19.0, "t1": 11.0,
            "b1": 14.5, "oq": 22.0, "or1": 20.0}
    mine = ["q1", "r1", "r2", "w1", "t1"]
    ctx = {
        "viewer": {"viewer_roster_id": "1"},
        "platform": "sleeper",
        "league_id": "L1",
        "season": 2026,
        "current_week": 8,
        "roster_positions": ["QB", "RB", "WR", "TE", "FLEX"],
        "rosters": [
            {"roster_id": 1, "players": mine + ["b1"], "starters": mine},
            {"roster_id": 2, "players": ["oq", "or1"], "starters": ["oq", "or1"]},
        ],
        "roster_map": {"1": "You", "2": "Fire Riley"},
        "players_index": players,
        "matchups_by_week": {8: [{
            "left": {"roster_id": "1", "starters": [{"pid": p} for p in mine]},
            "right": {"roster_id": "2",
                      "starters": [{"pid": "oq"}, {"pid": "or1"}]},
        }]},
        "statuses": {8: {"statuses": {}}},
        "proj_by_week": {8: proj},
    }
    build_optimal_body(ctx)
    rail = render_lineup_rail_html(ctx)
    assert "lw-rail" in rail
    # Summary line: current 80.0, optimal 86.5, 6.5 left on the bench.
    assert "80.0" in rail and "86.5" in rail and "6.5" in rail
    assert "Left on bench" in rail
    # Starters in slot order on compact rows; no wide table anywhere.
    assert "lw-rrow" in rail and "lw-table" not in rail
    assert rail.index("Josh Allen") < rail.index("Bijan Robinson")
    # The best move is called out from the real swap data.
    assert "Bench Back" in rail and "Weak Back" in rail
    # Bench collapsed underneath.
    assert "<details class='lw-rbench'>" in rail
    # No rail data (e.g. a failed build) renders nothing, never a shell.
    assert render_lineup_rail_html({}) == ""


def test_scout_summary_stamped_from_real_edges():
    from dashboard_services.pages.scout_page import build_scout_body

    ctx = {
        "viewer": {"viewer_roster_id": "1"},
        "platform": "sleeper",
        "league_id": "L1",
        "season": 2026,
        "current_week": 3,
        "offseason_mode": False,
        "rosters": [
            {"roster_id": 1, "players": ["111"], "starters": ["111"]},
            {"roster_id": 2, "players": ["222"], "starters": ["222"]},
        ],
        "roster_map": {"1": "You", "2": "Rival FC"},
        "standings_map": {"2": {"wins": 3, "losses": 1, "pf": 412.4, "pa": 355.1}},
        "players_index": {
            "111": {"name": "You Star", "pos": "QB", "team": "BUF"},
            "222": {"name": "Rival Star", "pos": "WR", "team": "KC"},
        },
        "matchups_by_week": {3: [{
            "left": {"roster_id": "1", "starters": [{"pid": "111"}]},
            "right": {"roster_id": "2", "starters": [{"pid": "222"}]},
        }]},
        "statuses": {3: {"statuses": {}}},
        "proj_by_week": {3: {"111": 21.0, "222": 18.4}},
        "weekly_pts_map": {},
        "prior_pts_map": {},
        "prior_season": None,
    }
    build_scout_body(ctx)
    summary = ctx.get("scout_summary")
    assert summary and summary["opponent"] == "Rival FC"
    # Your only edge is QB 21.0 vs nothing: their softest spot is QB.
    assert summary["soft_group"] == "QB"
    # Fail closed: a build that never resolves a matchup stamps nothing.
    empty = {"viewer": {"viewer_roster_id": "1"}}
    build_scout_body(empty)
    assert "scout_summary" not in empty
