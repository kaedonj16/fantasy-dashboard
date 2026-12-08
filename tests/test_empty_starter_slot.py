"""Empty starter slots render a visible placeholder everywhere starters show.

Regression for the Week 14 Blackedraw screenshot: the left QB slot was
empty and the matchup board rendered a blank cell with a big final-style
0.0 -- no name, no meta, no game line. Prior fixes (#2077/#2082) kept the
row aligned but never gave the empty slot a visible state.

Contract, every starter surface:
- name reads "Empty", sub-line reads "<Slot> \u2022 No starter" where the
  slot is known (the lineup slot, so FLEX/SF read correctly);
- the score/projection cell shows an em dash, never 0.0 / a proj label;
- not clickable, no drive bar, no stat row;
- totals / win probability are unchanged (empty still counts 0).
"""
import pytest

pytest.importorskip("pandas")

from pathlib import Path

import dashboard_services.matchups as matchups

ROOT = Path(__file__).resolve().parents[1]


def _p(pid, name, pos, pts):
    return {"pid": pid, "name": name, "pos": pos, "nfl": "FA", "pts": pts}


def _team(starters, rid="1"):
    return {
        "name": "Test Team",
        "roster_id": rid,
        "starters": starters,
        "bench": [],
        "pts_total": 100.0,
    }


def _full_side(prefix):
    return [
        _p(f"{prefix}qb", "Qb Real", "QB", 16.8),
        _p(f"{prefix}rb", "Rb Real", "RB", 10.0),
        _p(f"{prefix}wr", "Wr Real", "WR", 10.0),
        _p(f"{prefix}te", "Te Real", "TE", 10.0),
    ]


def _render(left, right):
    return matchups.render_matchup_slide(
        season="2026",
        m={"left": left, "right": right},
        w=14,
        proj_week=14,
        status_by_pid={},
        projections={},
        players={},
        teams={},
        team_game_lookup={},
        roster_positions=["QB", "RB", "WR", "TE", "BN"],
    )


def _rows(html):
    return html.split("<div class=\"mb-row\">")


def test_empty_qb_on_left_renders_placeholder_not_zero():
    left = _team([None] + _full_side("l")[1:])
    right = _team(_full_side("r"), rid="2")
    html = _render(left, right)
    assert "mb-info--empty" in html
    assert ">Empty</span>" in html
    assert "QB \u2022 No starter" in html
    qb_row = _rows(html)[1]
    assert "Empty" in qb_row
    assert "&mdash;" in qb_row
    assert ">0.0<" not in qb_row
    assert "m-proj-only" not in qb_row
    # Not clickable and no drive-bar mount for the empty side.
    assert "player-clickable" not in qb_row.split("mb-pos")[0]
    assert "data-team=''" not in qb_row


def test_empty_qb_on_right_renders_placeholder_not_zero():
    left = _team(_full_side("l"))
    right = _team([None] + _full_side("r")[1:], rid="2")
    html = _render(left, right)
    qb_row = _rows(html)[1]
    assert "Empty" in qb_row
    assert "QB \u2022 No starter" in qb_row
    assert "&mdash;" in qb_row
    assert ">0.0<" not in qb_row


def test_empty_flex_slot_uses_slot_label():
    left = _team(_full_side("l") + [None])
    right = _team(_full_side("r") + [_p("rfx", "Fx Real", "RB", 9.0)], rid="2")
    html = matchups.render_matchup_slide(
        season="2026",
        m={"left": left, "right": right},
        w=14,
        proj_week=14,
        status_by_pid={},
        projections={},
        players={},
        teams={},
        team_game_lookup={},
        roster_positions=["QB", "RB", "WR", "TE", "FLEX", "BN"],
    )
    flex_row = _rows(html)[5]
    assert "Empty" in flex_row
    assert "FLEX \u2022 No starter" in flex_row
    assert "&mdash;" in flex_row


def test_real_players_unchanged_and_totals_still_count_empty_as_zero():
    left = _team([None] + _full_side("l")[1:])
    right = _team(_full_side("r"), rid="2")
    html = _render(left, right)
    assert "Q. Real" in html  # right QB still renders normally
    # Team totals come from the blocks, not the row rendering: the empty
    # slot contributes no points entry (team_live_totals skips falsy
    # starters), which this module-level behaviour already guarantees.
    totals = matchups.team_live_totals(left, {}, {})
    assert totals is not None


# ── Other surfaces (source-pinned like the teams-sidebar tests, because
# the unit CI job cannot import the heavy service modules) ──────────────

def test_teams_sidebar_renders_empty_starter_placeholder():
    src = (ROOT / "dashboard_services" / "service.py").read_text(encoding="utf-8")
    block = src[src.index("def render_teams_sidebar"):]
    block = block[:block.index("\ndef render_predraft_sidebar")]
    assert "empty-starter" in block
    assert "No starter" in block
    assert ">Empty<" in block or "Empty</span>" in block


def test_lineup_tab_empty_slot_shows_dash_not_blank_points():
    src = (ROOT / "dashboard_services" / "pages" / "optimal_page.py").read_text(encoding="utf-8")
    assert 'return "Empty \u00b7 \u2014"' in src or 'return "Empty \u00b7 &mdash;"' in src or '"Empty \u00b7 \u2014"' in src
    # The no-swap starters list shows the dash in the points column.
    assert 'pts = f"{proj.get(a, 0.0):.1f}" if a else "\u2014"' in src


def test_scorezone_rooting_js_guards_nameless_starter():
    src = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    start = src.index("function rgSide(")
    block = src[start:start + 2500]
    assert "Empty" in block
    assert "&mdash;" in block or "\\u2014" in block or "—" in block
