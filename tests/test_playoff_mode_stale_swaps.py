"""Playoff-mode stale swaps (PR #3666 follow-up tier).

Once a league's playoffs start, surfaces that were built around the
regular season switch to the bracket reality: hero Record/PF read as
final with a title funnel, Standings opens on the playoff picture,
portfolio posture runs on alive status + title odds, Power Rankings
rank the alive field first, ROS opens on the playoff window, the live
matchup names what each side needs, the hero collapses to the
championship game in final week, and opponent updates surface in-page.

Behavioral tests run the real pure helpers; surface wiring is pinned
with source contracts, the same style as the other playoff suites.
Pre-playoff behaviour must stay byte-identical everywhere.
"""

import math
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
DASH_PY = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
    encoding="utf-8"
)
STANDINGS_PAGE_PY = (
    ROOT / "dashboard_services" / "pages" / "standings_page.py"
).read_text(encoding="utf-8")
PORTFOLIO_SUMMARY_PY = (
    ROOT / "dashboard_services" / "portfolio_summary.py"
).read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
RANKINGS_JS = (ROOT / "static" / "rankings.js").read_text(encoding="utf-8")
DASH_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

from dashboard_services.matchups import playoff_need_line  # noqa: E402
from dashboard_services.pages.dashboard_page import (  # noqa: E402
    championship_hero_tile,
    playoff_opponent_updates,
)
from dashboard_services.portfolio_board import (  # noqa: E402
    alive_count_line,
    playoff_posture_for,
)
from utils.standings import bracket_alive_rids, bracket_final_rids  # noqa: E402


# ---------------------------------------------------------------------------
# Item 6: the live "what you need" line (deficit + 0.1, one-decimal scores)
# ---------------------------------------------------------------------------

def test_need_line_trailing_one_player_left():
    assert playoff_need_line(100.0, 118.1, ["Trey McBride"], []) == (
        "Need 18.2 from Trey McBride")


def test_need_line_trailing_several_players_left():
    assert playoff_need_line(100.0, 118.1, ["A", "B"], []) == (
        "Need 18.2 from your 2 remaining players")


def test_need_line_leading_opponent_one_left():
    assert playoff_need_line(120.0, 95.5, [], ["Josh Allen"]) == (
        "Opponent needs 24.6 from Josh Allen to pass you")


def test_need_line_leading_opponent_several_left():
    assert playoff_need_line(120.0, 95.5, [], ["A", "B"]) == (
        "Opponent needs 24.6 from their 2 remaining players to pass you")


def test_need_line_no_line_cases():
    # Tied with nobody left: nothing to sweat.
    assert playoff_need_line(100.0, 100.0, [], []) == ""
    # Trailing with nobody left: decided, no line.
    assert playoff_need_line(90.0, 100.0, [], []) == ""
    # Leading with the opponent out of players: decided, no line.
    assert playoff_need_line(110.0, 100.0, ["A"], []) == ""
    # Missing scores: no line, never a fake number.
    assert playoff_need_line(None, 100.0, ["A"], []) == ""


def test_need_line_wiring_is_playoff_gated():
    # The slide only receives the playoff flag in playoff weeks, and the
    # dashboard passes it only when its playoff-week gate is on.
    assert "playoff_need: bool = False" in (
        ROOT / "dashboard_services" / "matchups.py").read_text(encoding="utf-8")
    assert "playoff_need=_dash_playoff_week" in DASH_PY
    assert ".m-need-line" in DASH_CSS


# ---------------------------------------------------------------------------
# Item 7: championship week collapse
# ---------------------------------------------------------------------------

def test_championship_collapse_for_finalist():
    assert championship_hero_tile(
        1, {"1", "4"}, 1, 4, "Mine", "I love Riley", 0.61) == (
        "Championship", "61%", "vs I love Riley")


def test_championship_no_collapse_for_semifinalist():
    # The final's participants are set and the viewer is not one.
    assert championship_hero_tile(
        2, {"1", "4"}, 1, 4, "A", "B", 0.61) is None


def test_championship_no_collapse_when_undetermined():
    assert championship_hero_tile(1, None, 1, 4, "A", "B", 0.61) is None
    assert championship_hero_tile(1, set(), 1, 4, "A", "B", 0.61) is None
    # Finalist but the current matchup is not the final.
    assert championship_hero_tile(1, {"1", "4"}, 1, 3, "A", "B", 0.61) is None
    # No win probability to headline with.
    assert championship_hero_tile(1, {"1", "4"}, 1, 4, "A", "B", None) is None


def test_bracket_final_rids_direct_and_decided_feeders_only():
    bracket = [
        {"r": 1, "m": 1, "t1": 1, "t2": 2, "w": 1, "l": 2},
        {"r": 1, "m": 2, "t1": 3, "t2": 4},
        {"r": 2, "m": 3, "t1_from": {"w": 1}, "t2_from": {"w": 2}},
    ]
    # Only the decided feeder's winner is confirmed in the final.
    assert bracket_final_rids(bracket) == {"1"}
    bracket[1]["w"] = 4
    bracket[1]["l"] = 3
    assert bracket_final_rids(bracket) == {"1", "4"}
    # No bracket / no final yet: an empty set, which never collapses.
    assert bracket_final_rids([]) == set()


def test_championship_wiring_precedes_title_tile():
    assert "championship_hero_tile(" in DASH_PY
    # The championship game wins over the title tile when both exist.
    assert DASH_PY.index("if _champ_game:") < DASH_PY.index("elif _title_filled:")


# ---------------------------------------------------------------------------
# Item 8: opponent updates (in-page tier; no change-detection store exists)
# ---------------------------------------------------------------------------

def test_opponent_updates_out_ir_and_empty_slot():
    starters = [{"pid": "9", "name": "Josh Allen"}, None,
                {"pid": "7", "name": "Filler"}]
    index = {"9": {"injury_status": "Out"}, "7": {"injury_status": "IR"}}
    lines = playoff_opponent_updates(starters, index)
    assert "Opponent has an empty starter slot" in lines
    assert "Josh Allen is Out" in lines
    assert "Filler is on IR" in lines


def test_opponent_updates_quiet_when_healthy():
    starters = [{"pid": "9", "name": "Josh Allen"}]
    assert playoff_opponent_updates(starters, {"9": {}}) == []
    assert playoff_opponent_updates([], {}) == []
    # Questionable alone is not an update.
    assert playoff_opponent_updates(
        starters, {"9": {"injury_status": "Questionable"}}) == []


def test_opponent_updates_wiring_is_playoff_gated():
    assert "playoff_opponent_updates(" in DASH_PY
    assert "Opponent update: " in DASH_PY
    assert "if (_dash_playoff_week and _dash_matchups" in DASH_PY


# ---------------------------------------------------------------------------
# Bracket alive set (items 3 and 4 share it)
# ---------------------------------------------------------------------------

def test_bracket_alive_rids_excludes_decided_losers_only():
    bracket = [
        {"r": 1, "m": 1, "t1": 1, "t2": 2, "w": 1, "l": 2},
        {"r": 1, "m": 2, "t1": 3, "t2": 4},
    ]
    assert bracket_alive_rids(bracket) == {"1", "3", "4"}
    assert bracket_alive_rids([]) is None
    assert bracket_alive_rids(None) is None


# ---------------------------------------------------------------------------
# Item 1: hero Record/PF final tags + title funnel
# ---------------------------------------------------------------------------

def test_hero_final_tags_and_funnel_wiring():
    assert '_final_tag = " · Final" if _dash_playoff_week else ""' in DASH_PY
    assert "_standing + _rec_stamp + _final_tag" in DASH_PY
    assert "_dash_ord(_pf_rank) + _rec_stamp + _final_tag" in DASH_PY
    # The funnel rides the title tile subline from the champ sim rows.
    assert "Semis {_fmt_playoff_pct_display(_crow_viewer['semis_pct'])}" in DASH_PY
    assert "Final {_fmt_playoff_pct_display(_crow_viewer['final_pct'])}" in DASH_PY
    # The client fill mirrors the same funnel.
    assert "sub = 'Semis ' + poFmtPct(row.semis_pct)" in DASH_PY


# ---------------------------------------------------------------------------
# Item 2: standings in playoffs (final tag + picture-first default)
# ---------------------------------------------------------------------------

def _load_standings_gate():
    start = APP_PY.index("def _fmt_playoff_pct_display")
    end = APP_PY.index("# Cache for share card HTML", start)
    ns = {"math": math}
    exec(APP_PY[start:end], ns)
    gstart = APP_PY.index("def _standings_playoffs_started")
    gend = APP_PY.index("def _playoff_rules_confirm_note", gstart)
    ns["_league_rules"] = lambda ctx: (ctx or {}).get("_league_rules") or {}
    exec(APP_PY[gstart:gend], ns)
    return ns["_standings_playoffs_started"]


GATE = _load_standings_gate()
CTX15 = {"_league_rules": {"playoff_week_start": 15}, "current_week": 15}


def test_standings_gate_fires_at_playoff_start():
    assert GATE(CTX15) is True
    assert GATE({**CTX15, "current_week": 17}) is True


def test_standings_gate_quiet_before_playoffs():
    assert GATE({**CTX15, "current_week": 14}) is False
    # No settings anywhere: the standings surface's long-standing
    # default playoff start (15) applies, same as its odds panel.
    assert GATE({"current_week": 14}) is False
    assert GATE({"current_week": 17}) is True


def test_standings_gate_week_capped_view_is_not_playoff_mode():
    # A historical view capped at week 13 (13 games played) must not
    # read as playoff mode even when the calendar week is past start.
    # team_stats is the standings DataFrame at the real call site.
    import pandas as pd

    stats = pd.DataFrame({"Wins": [7, 7, 7, 7], "Losses": [6, 6, 6, 6],
                          "Ties": [0, 0, 0, 0]})
    assert GATE(CTX15, stats) is False
    stats = pd.DataFrame({"Wins": [8, 8, 8, 8], "Losses": [6, 6, 6, 6],
                          "Ties": [0, 0, 0, 0]})
    assert GATE(CTX15, stats) is True


def test_standings_final_tag_and_picture_first_wiring():
    assert "Final regular-season standings" in APP_PY
    assert "final_tag=_po_started_st" in APP_PY
    assert '"playoffs_started": _po_started_st' in APP_PY
    assert 'panels.get("playoffs_started")' in STANDINGS_PAGE_PY
    # Power surface: with a real bracket the Playoff Picture tab and
    # panel take the default-active slot from Power Rankings.
    assert "if playoffs_started and has_playoff_bracket:" in APP_PY


# ---------------------------------------------------------------------------
# Item 4: power rankings alive-first, formula untouched
# ---------------------------------------------------------------------------

def test_power_rankings_alive_first_wiring():
    assert "if playoffs_started and alive_rids:" in APP_PY
    assert "pwr-row--elim" in APP_PY
    assert "pwr-elim-head" in APP_PY
    assert ".pwr-row--elim" in DASH_CSS
    # Title odds ride along on alive rows when the champ rows exist.
    assert "\"<div class='pwr-title-odds'>Title \"" in APP_PY


# ---------------------------------------------------------------------------
# Item 3: portfolio posture driver + alive-first + count line
# ---------------------------------------------------------------------------

def test_playoff_posture_driver():
    assert playoff_posture_for(alive=False, title_pct=None) == (
        "Eliminated", "longshot")
    assert playoff_posture_for(alive=False, title_pct=40.0) == (
        "Eliminated", "longshot")
    assert playoff_posture_for(alive=True, title_pct=25.9) == (
        "Contend", "contend")
    assert playoff_posture_for(alive=True, title_pct=8.0) == (
        "Fringe", "fringe")
    assert playoff_posture_for(alive=True, title_pct=2.0) == (
        "Long Shot", "longshot")
    assert playoff_posture_for(alive=True, title_pct=None) == (
        "Alive", "contend")
    # Nothing known: no override, existing behaviour stands.
    assert playoff_posture_for(alive=None, title_pct=None) is None


def test_alive_count_line_counts_known_leagues_only():
    leagues = [
        {"playoffs_started": True, "playoff_alive": True},
        {"playoffs_started": True, "playoff_alive": False},
        {"playoffs_started": True, "playoff_alive": True},
        {"playoffs_started": False, "playoff_alive": None},
        {},
    ]
    assert alive_count_line(leagues) == "Still alive in 2 of 3 leagues"
    assert alive_count_line([{"playoffs_started": False}]) == ""
    assert alive_count_line([]) == ""


def test_portfolio_playoff_wiring():
    # Summary attach + inline summary both run the playoff driver.
    assert "playoff_posture_for(" in PORTFOLIO_SUMMARY_PY
    assert "playoff_state_for_ctx(" in PORTFOLIO_SUMMARY_PY
    assert "playoff_state_for_ctx(" in (
        ROOT / "routes" / "user_pages_bp.py").read_text(encoding="utf-8")
    # Page: alive-first sort, eliminated dim class + CSS, count line.
    assert "_pf_po_group" in APP_PY
    assert "pf-lg-eliminated" in APP_PY
    # 2026-12-16: whole-card opacity is gone (it muted the checkbox,
    # star and kebab too); muting is per content element via the class,
    # and no eliminated rule may touch the tools/controls container.
    assert ".pf-lg-card.pf-lg-eliminated{opacity:.55;}" not in APP_PY
    assert ".pf-lg-card.pf-lg-eliminated .pf-lg-rec{" in APP_PY
    assert "pf-lg-eliminated .pf-lg-tools" not in APP_PY
    assert "alive_count_line" in APP_PY
    # Client hydration mirrors the dim class from the summary fields.
    assert "data.playoff_alive === false" in APP_JS
    # Warm-cache only: the state helper never blocks on a cold sim.
    assert "block=False" in (
        ROOT / "dashboard_services" / "portfolio_board.py").read_text(
            encoding="utf-8")


# ---------------------------------------------------------------------------
# Item 5: ROS playoff window label + default
# ---------------------------------------------------------------------------

def test_ros_playoff_wiring():
    # The league page shell carries the league's playoff window.
    assert "window.__rosPlayoff=" in APP_PY
    # rankings.js: label, manual-pick guard, and the playoff default.
    assert "Playoff ROS · Weeks " in RANKINGS_JS
    assert "prRosWindowTouched" in RANKINGS_JS
    assert "prRosWindow = 'playoffs';" in RANKINGS_JS
    assert "prRosPlayoffInfo.playoffs_started" in RANKINGS_JS


def test_ros_playoff_window_scopes_to_its_own_series():
    # The playoffs window's fields come from the playoff series alone
    # (the loader slices it to weeks >= the playoff start), so ordering
    # by the playoff window is ordering over the remaining playoff
    # weeks only, with the existing formula unchanged.
    pytest.importorskip("numpy")
    from utils.ros_rankings import compute_player_ros

    base = dict(
        played_games=12, season_ppg=15.0, last4_ppg=16.0, last4_games=4,
        touches_per_game=14.0, targets_per_game=6.0, is_team_top=False,
        season_out=False, sched_rank=None,
    )
    out = compute_player_ros(
        "WR", windows={"all": [30.0, 30.0, 10.0, 10.0, 10.0],
                       "stretch": [10.0, 10.0],
                       "playoffs": [10.0, 10.0, 10.0]}, **base)
    assert out is not None
    assert out["ros_playoff_ppg"] < out["ros_ppg"]
    assert out["ros_playoff_games"] == 3
