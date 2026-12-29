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


# ── Completed-draft overview layout (approved mock port) ──────────────────

def test_overview_markup_tabs_and_ghost_actions():
    for el in ('id="drCompleteView"', 'id="drCvBoardMount"', 'id="drSummaryBar"',
               'id="drCvGrades"', 'id="drCvMyTeam"', 'id="drCvSummaryBtn"',
               'id="drCvDeepDiveBtn"', 'id="drCvShareBtn"',
               'data-cvtab="overview"', 'data-cvtab="grades"', 'data-cvtab="myteam"'):
        assert el in PAGE_PY
    # The overview container lives after the live 3-column room it replaces.
    assert PAGE_PY.index('id="drCompleteView"') > PAGE_PY.index('id="drCols"')


def test_complete_chrome_removes_live_effects():
    sec = _section(ROOM_JS, "function _applyCompleteChrome(){", "function renderSide(){")
    # Progress strip and cheat sheet are live-draft effects: hidden when done.
    assert "drProgressLine" in sec
    assert "drOptsCheatSheet" in sec
    assert "_applyCompleteLayout(done);" in sec


def test_complete_layout_moves_panels_and_restores():
    assert "function _applyCompleteLayout(done){" in ROOM_JS
    sec = _section(ROOM_JS, "function _applyCompleteLayout(done){", "function _summaryHighlightsHtml(){")
    assert "boardMount.appendChild(boardPanel);" in sec
    assert "gradesPane.appendChild(leaguePanel);" in sec
    assert "myTeamPane.appendChild(myTeamPanel);" in sec
    assert "cols.style.display = 'none';" in sec
    # Leaving complete mode restores every panel to its original slot.
    assert "m.parent.insertBefore(m.el, m.next);" in sec
    rst = _section(ROOM_JS, "function resetSideTabs(){", "function runBanner(){")
    assert "_applyCompleteLayout(false);" in rst


def test_ghost_actions_delegate_to_complete_bar_buttons():
    for ghost, target in (("drCvSummaryBtn", "drCompleteSummaryBtn"),
                          ("drCvDeepDiveBtn", "drCompleteDeepDiveBtn"),
                          ("drCvShareBtn", "drCompleteShareBtn")):
        assert "delegate('%s', '%s');" % (ghost, target) in ROOM_JS


def test_render_status_completed_board_header():
    sec = _section(ROOM_JS, "function renderStatus(){", "function userNextPick(){")
    # No picks chip, no pick pill, kicker becomes the season + type label.
    assert "bc.style.display = done ? 'none' : '';" in sec
    assert "ppEl.style.display = done ? 'none' : '';" in sec
    assert "bk.textContent = ((_bkYr ? _bkYr + ' ' : '') + _bkTl).toUpperCase();" in sec


def test_summary_bar_shares_grade_and_projection_passes():
    assert "function _myProjSummary(mine){" in ROOM_JS
    needs = _section(ROOM_JS, "function renderNeeds(){", "function _draftRecapHtml(")
    assert "_myProjSummary(mine)" in needs
    bar = _section(ROOM_JS, "function renderSummaryBar(){", "function _applyCompleteChrome(){")
    assert "gradeTeam()" in bar
    assert "_myProjSummary(myPicksList())" in bar
    assert "_summaryHighlightsHtml()" in bar
    assert "renderSummaryBar();" in _section(ROOM_JS, "function renderSide(){", "function _leaguePaneSig()")


def test_completed_board_fixed_174_columns_and_inline_pick_number():
    board = _section(ROOM_JS, "function buildBoard(){", "function cellPosVar(")
    assert "'36px repeat(' + teams + ', 174px)'" in board
    inner = _section(ROOM_JS, "function cellInner(pn){", "function buildBoard(){")
    # Complete cells carry the pick number inline; the live top-right band
    # markup is untouched for live boards.
    assert "dr-cell-pickno" in inner
    assert "'<span class=\"dr-cell-num\">' + roundPickStr(pn) + '</span>'" in inner


def test_overview_css_matches_mock_measurements():
    assert ".dr-cv-tab { border: 0; background: transparent; padding: 5px 13px;" in ROOM_CSS
    assert ".dr-sb-grade { display: flex; align-items: center; gap: 10px; flex: 0 0 148px;" in ROOM_CSS
    assert ".dr-sb-proj { flex: 0 0 168px; border-left: 1px solid var(--border); padding-left: 20px; }" in ROOM_CSS
    assert ".dr-sb-metrics { flex: 1; min-width: 0; display: grid; gap: 18px; }" in ROOM_CSS
    assert "body.dr-is-complete .dr-ph { width: 46px; }" in ROOM_CSS
    assert "body.dr-is-complete .dr-cell-top { gap: 0; min-height: 42px; }" in ROOM_CSS
    assert "body.dr-is-complete .dr-cell-body { padding: 4px 3px 4px 5px;" in ROOM_CSS
    # dashboard.css's retired board copy sets margin-left:58px on the cell
    # body and padding-right on the name; complete mode must zero both or
    # the text column collapses beside the headshot rail.
    assert "align-self: stretch; margin-left: 0; }" in ROOM_CSS
    assert "body.dr-is-complete .dr-cell-name { font-size: 13px; line-height: 1.1; padding-right: 0;" in ROOM_CSS
    assert "body.dr-is-complete .dr-cell { height: auto; min-height: 64px; }" in ROOM_CSS
    # The ported overview section introduces no pill radius.
    overview_css = ROOM_CSS.split("Completed-draft overview", 1)[1].split("Deep Dive analyzer", 1)[0]
    assert "999px" not in overview_css
