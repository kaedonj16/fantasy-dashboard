"""Completed-draft mode for the Draft Room: a finished draft is a review
page, not a live room. Source-level contracts (repo convention for
draft_room.js) plus the page-builder markup the gating relies on.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("flask")

REPO = Path(__file__).resolve().parents[1]
ROOM_JS = (REPO / "static" / "draft_room.js").read_text(encoding="utf-8")
ROOM_CSS = (REPO / "static" / "draft_room.css").read_text(encoding="utf-8")
PAGE_PY = (REPO / "dashboard_services" / "pages" / "draft_room_page.py").read_text(encoding="utf-8")


def _section(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def test_render_side_skips_live_only_panes_when_complete():
    sec = _section(ROOM_JS, "function renderSide(){", "function _leaguePaneSig()")
    assert "var done = _draftComplete();" in sec
    assert "if (!done){" in sec
    gated = sec.split("if (!done){", 1)[1].split("}", 1)[0]
    assert "renderBA();" in gated
    assert "renderQueue();" in gated
    assert "renderNeedsMatrix();" in gated
    # My Team + League grades still render in complete mode.
    assert "renderNeeds();" in sec.split("if (!done){", 1)[1]
    assert "renderLeaguePane();" in sec


def test_complete_chrome_hides_pool_head_and_dead_panels():
    sec = _section(ROOM_JS, "function _applyCompleteChrome(){", "function renderSide(){")
    for el in ("drPoolHead", "drBaList", "drQueuePanel", "drNeedsPanel"):
        assert el in sec
    assert "done ? 'Draft Grades' : 'League Activity'" in sec
    assert "dr-is-complete" in sec


def test_complete_bar_is_first_in_pool_panel_before_pool_head():
    assert PAGE_PY.index('id="drCompleteBar"') < PAGE_PY.index('id="drPoolHead"')
    for el in ('id="drQueuePanel"', 'id="drMyTeamPanel"', 'id="drNeedsPanel"',
               'id="drLeaguePanel"', 'id="drLeagueHeadTitle"', 'id="drBoardError"'):
        assert el in PAGE_PY


def test_show_complete_sidebar_waits_for_pool_and_defers_odds():
    sec = _section(ROOM_JS, "function showCompleteSidebar(){", "function resetSideTabs(){")
    assert "if (!players || !players.length) return;" in sec
    assert "requestAnimationFrame" in sec
    assert "refreshServerPlayoffOdds(gradeAllTeams())" in sec


def test_grade_all_teams_is_memoized_per_board_state():
    assert "_gradeAllSignature" in ROOM_JS
    sec = _section(ROOM_JS, "function gradeAllTeams(){", "function _applyFieldCurve(")
    assert "_gradeAllCache" in sec
    assert "return _gradeAllCache" in sec


def test_header_names_completed_draft_and_hides_practice():
    sec = _section(ROOM_JS, "function renderStatus(){", "function userNextPick(){")
    assert "Draft \\u00b7 Complete" in sec or "Draft · Complete" in sec
    assert "drPractice" in sec
    assert ".dr-timer-ring" in sec


def test_pool_load_error_has_visible_host_when_complete():
    sec = _section(ROOM_JS, "loadPlayers failed", "function initKeepers(){")
    assert "drBoardError" in sec


def test_mobile_complete_mode_unfixes_bottom_sheet():
    assert "body.dr-is-complete .dr-side" in ROOM_CSS
    assert "body.dr-is-complete .dr-cols { padding-bottom: 0; }" in ROOM_CSS
