"""Weekly Hub centered three-column rework (Kaedon, 2026-12-29).

Approved mock: weekly-hub-centered-matchup-mock. Desktop: League Scores
in a slim LEFT rail, the matchup as the CENTER hero, Scorers/Scout/
Lineup in a slim RIGHT rail, both rails sticky, the desktop My Matchup /
League Scores toggle gone, Top Scorers at exactly 3 per position.
Mobile keeps the current tab behaviour as ONE sticky bar with five
tabs labelled Matchups / League / Scorers / Scout / Lineup.

2026-12-30 follow-ups: the League tab is "League", not "Scores"
(Scores next to Scorers read as a duplicate); Lineup renders the
compact rail shape. Scout and Playoff Path briefly sat in the rail
as launcher cards under the panels; Kaedon ruled the same day that
they belong in the tab bar at the top (Scorers / Lineup / Scout /
Playoff Path), the Scout / Playoff Path tabs firing their .for-modal
modals instead of switching panels. Later the same day: the hub is
contained at the .shell-data width (1400px), both rails restyled to
the mock (League Scores header meta, placement/status card heads,
initials avatars, Playoff Bracket + Highlights blocks at the bottom
of the left rail; scorer rows with initials discs and wrapping team
names), and the "Your matchup" badge leak is fixed at the build:
hub League Scores payloads are viewer-free and the client stamps
is_you from the actual viewer's roster id. Round 2 (still
2026-12-30): the rails flatten to one panel each (no card inside a
card), the game rows and scorer rows compact (30px discs), the
VIEWING tag and the badge text are removed (a star after the
viewer's own team name is the only marker), the Playoff Bracket
block comes back out of the rail, and Highlights stays as a styled
flat section with no markers. Round 3 (still 2026-12-30): every
colour experiment on the Highlights block (icon chips, sky values,
a heading tick, a per-row sky wash) was tried and rejected, and
Kaedon's final ruling is "go back to what you had originally" -
the block ships in its round-2 form exactly. Round 3's only code
changes: long Top Scorers player names step down a size by length
tier (render_top_three stamps .wk-nm-s1/.wk-nm-s2) so they hold
one line instead of wrapping, and the Scorers panel/rows carry
less horizontal padding.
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
    assert 'data-tab="scout" data-hub-open="scout">Scout</button>' in src
    assert 'data-tab="optimal">Lineup' in src
    # Mobile tab bar sticks under the nav.
    css = _read("static", "dashboard.css")
    start = css.index("Weekly Hub centered three-column")
    block = css[start:start + 18000]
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
    block = css[start:start + 4200]
    assert ".wk-hub-three #weeklyLeftTabs.wk-desktop .wk-srow { flex: none; }" in block
    assert "grid-template-columns: 14px 32px minmax(0, 1fr) 56px" in block
    assert "height: 44px" in block
    assert ".wk-hub-three .wk-srow[data-top] { height: 50px; }" in block
    assert ".wk-hub-three .wk-pos-head { height: 32px; }" in block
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
    # Scout is a TAB at the top of the rail (Kaedon, 2026-12-30:
    # "they should be tabs at the top") carrying the modal hook; the
    # launcher cards under the panels are gone.
    assert 'data-tab="scout" data-hub-open="scout"' in src
    assert "hub-launcher" not in src.replace("rzm-hub-launcher", "")
    assert "_hub_launchers_html" not in src
    assert "data-hub-scout-summary" not in src
    # The tab opens the modal via wkActivateTab's scout case + the
    # capture-phase interception, at every width.
    assert 'class="tab-btn wk-scout-tab" data-tab="scout"' in src
    assert "if (tab === 'scout') {{" in src
    assert "hubOpenModal('hubScoutModal')" in src
    css = _read("static", "dashboard.css")
    # The Scout tab is no longer hidden on desktop.
    assert "#weeklyLeftTabs .wk-scout-tab { display: none; }" not in css
    assert "#weeklyLeftTabs.wk-desktop .wk-scout-tab { display: none; }" not in css
    # The overlay's display:flex must not defeat the hidden attribute.
    assert ".hub-modal-overlay[hidden] { display: none; }" in css


def test_playoff_path_tab_and_modal_gated_like_the_tab():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert "_hub_playoff_path_live" in src
    assert 'data-hub-open="path"' in src
    assert 'id="hubPathModal"' in src
    assert 'id="playoffPathPanel"' in src
    # The modal loader mirrors initPlayoffPath: same endpoints, same
    # renderers, gate-no removes the entries.
    assert "/api/playoff-scenarios" in src
    assert "_renderBracketPath" in src
    assert "_renderPlayoffPath" in src
    # Playoff Path is a tab in the rail bar (gated by _path_live) ...
    assert 'class="tab-btn wk-path-tab" data-tab="path"' in src
    assert "if (tab === 'path') {{" in src
    assert "__hubOpenPath" in src
    # ... and on mobile a tab-style button at the TOP of the Matchups
    # panel (no room for a sixth tab; the bottom launcher card is gone).
    assert "hub-path-mobile-btn" in src
    assert "hub-launcher-mobile" not in src
    css = _read("static", "dashboard.css")
    # Desktop hides the in-panel row; mobile hides the real tab.
    assert ".hub-path-mobile-row { display: none; }" in css
    assert "#weeklyLeftTabs .wk-path-tab { display: none; }" in css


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


# ── 2026-12-30 rail restyle: containment, mock rails, badge fix ──────

def test_hub_contained_at_shell_data_width_desktop_only():
    css = _read("static", "dashboard.css")
    start = css.index("Weekly Hub containment + rail restyle")
    block = css[start:start + 1500]
    # The mock is a contained, centered column; 1400px is the site's
    # sanctioned .shell-data width. Desktop scope only - mobile and
    # the center column's own rules are untouched by this section.
    assert ".page-layout.weekly-hub" in block
    assert "max-width: 1400px" in block
    assert "margin-inline: auto" in block
    assert "@media (min-width: 1100px)" in block


def test_hub_ls_payloads_are_viewer_free_star_stamped_client_side():
    """Regression for the live badge leak (Kaedon, 2026-12-30): the
    3rd Place Game carried a "Your matchup" badge for a viewer whose
    team had no game that week. Hub League Scores payloads ride
    cached bodies / the weekly-week render cache, so they must be
    built with NO viewer: the viewer's-team star is stamped by the
    client from window._viewerRid, never baked at build time.
    Round 2 (same day): the badge itself is gone entirely - no
    "Your matchup" text anywhere in the hub render; a small star
    after the viewer's own team name is the only marker."""
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    # The embedded payload is built viewer-free in both hub builds.
    assert 'default_matchups, "", _ls_statuses, _ls_proj_map' in src
    app = _read("app.py")
    # /api/weekly-week: same viewer-free payload build ...
    assert 'matchups, "", status_by_pid, _api_ls_proj_map' in app
    # ... and its viewer is resolved from the request, not read off
    # the shared league ctx's stamp.
    wk = app[app.index("def api_weekly_week"):]
    wk = wk[:wk.index("@app.route", 10)]
    assert "get_viewer_session_for_league(" in wk
    assert '(ctx.get("viewer") or {}).get("viewer_roster_id")' not in wk
    # Client: a payload's baked flag can only survive when it agrees
    # with the actual viewer's rid - the render re-derives is_you
    # whenever a viewer rid exists, and the payloads above never
    # carry one in the first place.
    js = _read("static", "app.js")
    assert "is_you is re-derived client-side" in js
    # The marker is the star, stamped per team from the roster id,
    # and the badge text is gone from the render entirely.
    assert "ls-you-star" in js and "fa-star" in js
    assert "ls-you-badge" not in js
    assert "Your matchup" not in js[js.index("Weekly hub: League Scores tab"):]
    # The payload builder carries the per-side flag the star falls
    # back to on per-request API payloads (viewer-free builds leave
    # it False; the client stamp above is what lights it in the hub).
    mu = _read("dashboard_services", "matchups.py")
    assert '"is_you": bool(viewer_rid) and rid == str(viewer_rid)' in mu


def test_bracket_summary_from_confirmed_bracket_only():
    pytest_mod = __import__("pytest")
    pytest_mod.importorskip("pandas")
    from dashboard_services.matchups import build_playoff_bracket_summary

    def game(rid_a, name_a, pts_a, rid_b, name_b, pts_b, tag_kw):
        m = {
            "left": {"roster_id": rid_a, "name": name_a, "pts_total": pts_a},
            "right": {"roster_id": rid_b, "name": name_b, "pts_total": pts_b},
        }
        m.update(tag_kw)
        return m

    champ = game("7", "Trustfund QBs", 134.5, "5", "Pitt Playoff Poopers",
                 120.0, {"bracket": "winners", "bracket_round": 3,
                         "bracket_total_rounds": 3})
    third = game("4", "Fire Lincoln Riley", 120.4, "6",
                 "Make Kamaraca Great Again", 117.8,
                 {"bracket": "winners", "placement": 3})
    fifth = game("1", "Nunky Figgas", 123.9, "3", "reg season warriors",
                 102.3, {"bracket": "winners", "placement": 5})
    plain = game("2", "A", 10.0, "8", "B", 9.0, {})
    mbw = {16: [champ, third, fifth, plain]}
    out = build_playoff_bracket_summary(mbw, last_final_week=16,
                                        playoff_week_start=15)
    labels = [o["label"] for o in out]
    assert labels == ["Champion", "3rd place", "5th place"]
    assert out[0]["winner"] == "Trustfund QBs"
    assert out[0]["status"] == "final"
    assert out[1]["winner"] == "Fire Lincoln Riley"
    assert out[2]["winner"] == "Nunky Figgas"
    # Not-yet-final week: in-progress line with the leader first.
    out2 = build_playoff_bracket_summary(mbw, last_final_week=15,
                                         playoff_week_start=15)
    assert out2 and out2[0]["status"] == "in"
    # No bracket provenance anywhere: fail closed, no block.
    assert build_playoff_bracket_summary({16: [plain]}, 16, 15) == []
    assert build_playoff_bracket_summary(mbw, 16, None) == []


def test_highlights_summary_matches_the_four_items():
    import pytest

    pytest.importorskip("pandas")
    import pandas as pd

    import app as appmod

    df = pd.DataFrame([
        {"week": 16, "owner": "Trustfund QBs", "roster_id": 7,
         "matchup_id": 1, "points": 134.5, "proj": 120.0, "finalized": True},
        {"week": 16, "owner": "Pitt Playoff Poopers", "roster_id": 5,
         "matchup_id": 1, "points": 120.0, "proj": 118.0, "finalized": True},
        {"week": 16, "owner": "Fire Lincoln Riley", "roster_id": 4,
         "matchup_id": 2, "points": 120.4, "proj": 110.0, "finalized": True},
        {"week": 16, "owner": "Make Kamaraca Great Again", "roster_id": 6,
         "matchup_id": 2, "points": 117.8, "proj": 109.0, "finalized": True},
    ])
    items = appmod._weekly_highlights_summary(df, 16)
    assert [i["label"] for i in items] == [
        "Highest Score", "Lowest Score", "Closest Game", "Biggest Blowout"]
    assert items[0]["name"] == "Trustfund QBs" and items[0]["value"] == 134.5
    assert items[1]["name"] == "Make Kamaraca Great Again"
    assert items[2]["value"] == 2.6  # 120.4 - 117.8
    assert items[3]["value"] == 14.5  # 134.5 - 120.0
    # Fail closed: no data, no items.
    assert appmod._weekly_highlights_summary(pd.DataFrame(), 16) == []


def test_rail_blocks_ride_the_ls_payload_and_render_in_hub():
    src = _read("dashboard_services", "pages", "weekly_hub_page.py")
    assert '"highlights": _ls_highlights' in src
    app = _read("app.py")
    assert '"highlights": _api_ls_highlights' in app
    js = _read("static", "app.js")
    assert "_lsHighlightsHtml" in js and "Highlights" in js
    # Round 2 (Kaedon, 2026-12-30): the Playoff Bracket block is
    # unhooked from the hub rail entirely - no payload key, no
    # renderer. The helper stays in matchups.py for other surfaces.
    assert '"bracket"' not in src
    assert '"bracket": _api_ls_bracket' not in app
    assert "_lsBracketHtml" not in js
    # Rail header meta slot is built by the reflow and stamped by the
    # render ("Week 16 · 1 live").
    assert "data-hub-rail-meta" in src
    assert "data-hub-rail-meta" in js


def test_rail_ls_card_mock_treatment_css():
    css = _read("static", "dashboard.css")
    start = css.index("League Scores rows, mock treatment")
    block = css[start:start + 6000]
    # Round 2 flattening (Kaedon, 2026-12-30): the game rows are
    # flat sections of the one rail panel - no card chrome of their
    # own, hairline dividers between games, compact type.
    assert ".ls-card {" in block and "border: none" in block
    assert "background: transparent" in block
    assert ".ls-card + .ls-card" in block
    assert "border-top: 1px solid var(--border)" in block
    # The open game gets only the subtle row highlight.
    assert ".ls-card.is-viewing" in block and "background: var(--accent-soft)" in block
    # The viewer's-team star, and the styled Highlights rows.
    assert ".ls-you-star" in block
    assert ".ls-head-tags" in block and ".ls-head-status" in block
    assert ".ls-ava" in block
    assert ".ls-block" in block and ".ls-hl-label" in block
    assert ".ls-hl-row + .ls-hl-row" in block
    # Gone entirely: the VIEWING chip, the bracket block styles and
    # the "Your matchup" badge class.
    assert "ls-viewing-chip" not in css
    assert "ls-brk" not in css
    assert "ls-you-badge" not in css
    # No banned pill radius anywhere in the new block.
    assert "border-radius: 999px" not in block


def test_scorer_rows_initials_disc_and_team_name_wrap():
    css = _read("static", "dashboard.css")
    # The initials disc (position colour) survives as the headshot's
    # load-failure fallback after the live-review revert to busts.
    assert ".wk-ava {" in css
    assert "background: var(--wk-pos)" in css
    # Team names in the scorer meta line wrap, never ellipsize
    # (Kaedon, 2026-12-30: "fix truncation for top scorers teams") -
    # the same treatment the League rail names got. Player names
    # (.wk-nm) keep their ellipsis treatment.
    tm = css.index("#weeklyLeftTabs .wk-tm {")
    tm_block = css[tm:tm + 300]
    assert "white-space: normal" in tm_block
    assert "text-overflow: clip" in tm_block
    nm = css.index("\n.wk-nm {")
    nm_block = css[nm:nm + 300]
    assert "text-overflow: ellipsis" in nm_block


def test_highlights_rows_are_the_typography_pass():
    # Live review (Kaedon, 2026-12-30, supersedes the round-3
    # plain-rows ruling): the round-2 rows read as "bland text", so
    # the block gets a typography pass - a thin sky accent bar at
    # each item's left edge, label small-caps muted with the value
    # bold at the right, and every team on its OWN line (name
    # semibold, score right). Two-team items stack; the middot-joined
    # one-liner is gone. His standing rejections still hold: no
    # icons, no diamonds, no pills, no avatar discs, no row wash,
    # and the only sky is the accent bar itself (the var(--accent)
    # token, never a value colour).
    js = _read("static", "app.js")
    assert "_LS_HL_ICONS" not in js
    for gone in ("ls-hl-ico", "ls-hl-pill", "ls-hl-num", "hl-marker"):
        assert gone not in js
    # Stacked team lines, margin as the value line.
    assert 'class="ls-hl-team"' in js and 'class="ls-hl-tscore"' in js
    assert 'class="ls-hl-top"' in js and '<span class="ls-hl-val">' in js
    assert "Number(it.value || 0).toFixed(1) + ' pt'" in js
    # The old middot join is gone from the renderer.
    assert "' · '" not in js[js.index("_lsHighlightsHtml"):js.index("_lsHighlightsHtml") + 2600]
    css = _read("static", "dashboard.css")
    start = css.index(".ls-hl-row {")
    block = css[start:start + 2600]
    assert ".ls-hl-row::before" in block and "width: 3px" in block
    assert "background: var(--accent)" in block
    assert ".ls-hl-row + .ls-hl-row { border-top: 1px solid var(--border); }" in block
    assert ".ls-hl-tname" in block and "font-weight: 600" in block
    for gone in (".ls-hl-ico", ".ls-hl-pill", ".ls-hl-num", ".ls-hl-marker",
                 ".ls-block-title::after"):
        assert gone not in css


def test_scorer_long_names_get_fit_tier():
    # Round 3: long player names step DOWN a size (tier class from
    # render_top_three) so they hold one line; short names untiered.
    import pytest

    pytest.importorskip("pandas")
    from dashboard_services.service import render_top_three

    top_by_pos = {"WR": [
        {"pid": "1", "name": "Jaxon Smith-Njigba", "nfl": "SEA",
         "pts": 27.2, "owner_id": "x"},
        {"pid": "2", "name": "Christian McCaffrey", "nfl": "SF",
         "pts": 24.0, "owner_id": "x"},
        {"pid": "3", "name": "Josh Allen", "nfl": "BUF",
         "pts": 20.0, "owner_id": "x"},
    ]}
    html_out = render_top_three(top_by_pos, [], {}, positions=["WR"])
    assert "wk-nm wk-nm-s1 player-clickable" in html_out  # 18 chars
    assert "wk-nm wk-nm-s2 player-clickable" in html_out  # 19 chars
    assert "class='wk-nm player-clickable' style" in html_out  # 10 chars
    css = _read("static", "dashboard.css")
    # Desktop rail steps, floored at 11px, one line (nowrap).
    assert ".wk-hub-three .wk-nm.wk-nm-s1 { font-size: 12px; white-space: nowrap; }" in css
    assert ".wk-hub-three .wk-nm.wk-nm-s2 { font-size: 11px; white-space: nowrap; }" in css
    assert ".wk-hub-three .wk-srow[data-top] .wk-nm.wk-nm-s1 { font-size: 13.5px; }" in css
    assert ".wk-hub-three .wk-srow[data-top] .wk-nm.wk-nm-s2 { font-size: 12px; }" in css
    # Mobile Scorers panel steps.
    assert "#weeklyLeftTabs:not(.wk-desktop) .wk-nm.wk-nm-s1" in css
    assert "#weeklyLeftTabs:not(.wk-desktop) .wk-nm.wk-nm-s2" in css


def test_scorers_padding_reduced_in_rail_and_mobile():
    # Round 3 (Kaedon, 2026-12-30): the Scorers panel/rows carry
    # noticeably less horizontal padding so rows use more of the
    # rail width - desktop rail panel 10px -> 4px and rows 2px -> 0,
    # mobile panel 12px -> 6px and rows 4px -> 0.
    css = _read("static", "dashboard.css")
    assert ".wk-hub-three .wk-scorers-panel { padding: 4px 4px 10px; }" in css
    assert "padding: 4px 4px 6px;" in css
    assert "padding: 4px 10px 6px" not in css
    assert "padding: 4px 10px 10px" not in css
    assert "#weeklyLeftTabs:not(.wk-desktop) .wk-scorers-panel { padding: 4px 6px 8px; }" in css
    assert "#weeklyLeftTabs:not(.wk-desktop) .wk-srow { padding: 0; }" in css


def test_rail_tab_bar_four_tabs_compact():
    css = _read("static", "dashboard.css")
    start = css.index("Rail tab bar: four tabs share the 302px rail")
    block = css[start:start + 1600]
    assert ".wk-hub-three #weeklyLeftTabs .tab-btn" in block
    assert 'data-tab="path"] { order: 4; }' in block
    assert "font-size: 12.5px" in block
