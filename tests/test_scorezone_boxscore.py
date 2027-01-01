"""Source contracts for the ScoreZone game box score button + sheet.

The button lives on the filtered-game NFL board (rendered only when the user
is filtered to one NFL game) and opens a bottom sheet with that game's box
score: a team toggle plus full player (QB/RB/WR/TE/K/DEF) stat tables fetched
from /api/player-team-boxscore.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
DASHBOARD_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _board_fn():
    start = SCOREZONE_JS.index("function _renderNflBoard()")
    # Ends right before the next section comment / function.
    end = SCOREZONE_JS.index("// Compact centered status for an NFL game pill.")
    return SCOREZONE_JS[start:end]


def _boxscore_button_fn():
    # The button markup lives in this helper so both board render paths
    # (the shared app.js renderer branch and the scorezone.js fallback) stay
    # in sync.
    start = SCOREZONE_JS.index("function _boxScoreButtonHtml()")
    end = SCOREZONE_JS.index("function _renderNflBoard()")
    return SCOREZONE_JS[start:end]


# ── Button placement: filtered-game board only ──────────────────────────
def test_boxscore_button_renders_inside_filtered_game_board():
    board = _board_fn()
    button = _boxscore_button_fn()
    # Unfiltered view renders nothing at all, so the button cannot leak there.
    assert "if (_filters.nfl === 'all') return '';" in board
    assert "data-boxscore-game" in button
    assert "Box score" in button
    # Both render paths attach it: the shared app.js renderer branch (the one
    # that actually runs on the real page) and the scorezone.js fallback.
    assert board.count("_boxScoreButtonHtml()") >= 2


def test_boxscore_button_is_not_in_the_shared_board_renderer_itself():
    # The shared window._rzRenderGameBoard (app.js) is also used by the player
    # modal, so the button must not live inside it. The ScoreZone filtered view
    # appends the button at its own call site instead. (The Matchups game
    # sheet fetches the same endpoint from app.js, so the pin targets the
    # button contract, not the endpoint string.)
    app_js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "_boxScoreButtonHtml" not in app_js
    assert "data-boxscore-game" not in app_js
    board = _board_fn()
    branch = board.split("if (window._rzRenderGameBoard) {", 1)[1].split("\n    }", 1)[0]
    assert "_boxScoreButtonHtml()" in branch


def test_boxscore_button_rides_inside_the_drive_wrap_on_the_shared_path():
    # 2026-12-17 tightening: on the shared-renderer path the button is
    # passed into the field board (fbBoxScore) and rides at the right end
    # of the LIVE DRIVE block inside .rz-fb-drive-wrap -- no full-width
    # row under the board. The sibling append remains only as the
    # fallback for boards that render no field board (no drive wrap).
    board = _board_fn()
    branch = board.split("if (window._rzRenderGameBoard) {", 1)[1].split("\n    }", 1)[0]
    assert "fbBoxScore: _boxScoreButtonHtml()" in branch
    assert "rz-fb-drive-wrap" in branch
    # The shared renderer only forwards the caller-supplied markup; the
    # button contract itself still never lives in app.js (see the pin
    # above), it just gains the drive wrap + pass-through.
    assert "boxScore:options.fbBoxScore" in APP_JS
    assert "rz-fb-drive-wrap" in APP_JS
    assert "extra.boxScore" in APP_JS


def test_boxscore_pill_css_at_the_drive_wrap():
    block = DASHBOARD_CSS.split(".rz-fb-drive-wrap .rz-boxscore-btn {", 1)[1].split("}", 1)[0]
    # Out of flow, vertically centred against both drive rows, compact.
    assert "position: absolute" in block
    assert "translateY(-50%)" in block
    assert "width: auto" in block
    assert "999px" not in block
    # Phone reserve so the pill never overlaps the drive text.
    assert ".rz-fb-drive-wrap .rz-fb-drive { font-size: 11px; padding-right: 44px; }" in DASHBOARD_CSS
    # Phone: the pill is icon-only (label text hidden, table icon stays);
    # desktop keeps icon + text. The button carries an aria-label so the
    # icon-only state stays named. Refined 2026-12-19: minuscule 19px
    # table SVG, thin lines, 38px-wide button with a 40px tap height.
    # gap: 0 keeps the icon centred: the base button's 8px flex gap would
    # otherwise sit between the icon and the hidden label text and push
    # the icon left, leaving a wide empty flank on its right.
    assert ".rz-fb-drive-wrap .rz-boxscore-btn { font-size: 0; gap: 0; padding: 2px; width: 38px; min-height: 40px; }" in DASHBOARD_CSS
    assert ".rz-fb-drive-wrap .rz-boxscore-btn .rz-boxscore-ico svg { width: 19px; height: 19px; }" in DASHBOARD_CSS
    assert 'aria-label="Box score"' in _boxscore_button_fn()
    # The old grid/waffle glyph is gone; the icon is an inline table SVG
    # (outer frame, filled header row, name column, row divider).
    button = _boxscore_button_fn()
    assert "▦" not in button
    assert '<svg viewBox="0 0 24 24"' in button
    assert 'fill="currentColor"' in button
    # Thin lines (about half the original 1.7/1.5 stroke weight) and a
    # symmetric frame: x=2 + width=20 centres the artwork in the 24-wide
    # viewBox with equal 2-unit padding on both sides.
    assert 'stroke-width="0.9"' in button
    assert 'stroke-width="0.8"' in button
    assert '<rect x="2" y="3" width="20" height="18"' in button


def test_boxscore_button_carries_the_filtered_game_id():
    button = _boxscore_button_fn()
    assert 'data-boxscore-game="' in button
    # Bound to the single canonical filter, not a second selection state.
    assert "_esc(_filters.nfl)" in button


# ── Click wiring ─────────────────────────────────────────────────────────
def test_board_button_click_opens_the_sheet_via_delegation():
    assert "[data-boxscore-game]" in SCOREZONE_JS
    assert "_openBoxScore(" in SCOREZONE_JS


def test_sheet_mounts_outside_rz_root():
    # The board re-renders on every poll; the sheet must survive that.
    # Two appends: the backdrop and the sheet itself.
    assert SCOREZONE_JS.count("document.body.appendChild") >= 2


# ── Data path ────────────────────────────────────────────────────────────
def test_sheet_fetches_the_shared_boxscore_endpoint():
    assert "/api/player-team-boxscore" in SCOREZONE_JS
    assert "game_id=" in SCOREZONE_JS or "game_id" in SCOREZONE_JS


def test_sheet_covers_loading_error_and_pregame_states():
    src = SCOREZONE_JS
    assert "Try again" in src  # error + retry
    assert "data-box-retry" in src
    assert "once the game begins" in src  # pregame message passthrough


# ── Team toggle + skill-player tables ─────────────────────────────────────
def test_sheet_has_a_team_toggle():
    assert "data-box-team" in SCOREZONE_JS
    assert "_BOX_SKILL_POS" in SCOREZONE_JS


def test_sheet_shows_skill_positions_plus_kickers_and_defense():
    m = re.search(r"var _BOX_SKILL_POS = \{([^}]*)\}", SCOREZONE_JS)
    assert m, "position map missing"
    body = m.group(1)
    for pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
        assert pos in body
    assert "Kickers" in body and "Defense" in body
    # The Matchups game-sheet port in app.js renders the same payload and
    # must carry the same groups, or the two box scores disagree.
    m2 = re.search(r"var GS_BOX_POS = \{([^}]*)\}", APP_JS)
    assert m2, "game sheet position map missing"
    for pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
        assert pos in m2.group(1)


def test_boxscore_fp_scores_kickers_and_defense_from_cells():
    # K: 3 per made FG + 1 per made XP parsed out of the made/attempted
    # cell strings. DEF is the single team-unit row: sacks 1, INT 2, FR 2,
    # defensive TD 6; PA / YA / tackles / PD / FF stay unscored and there
    # are no points-allowed tiers in the site's scoring defaults.
    for src, fn in ((SCOREZONE_JS, "_boxFantasyPts"), (APP_JS, "gsBoxFantasyPts")):
        assert f"pos === 'K'" in src and f"pos === 'DEF'" in src
        assert "made(c.fg) * 3 + made(c.xp)" in src
        assert "num(c.sacks) + num(c.def_int) * 2 + num(c.fr) * 2 + num(c.def_td) * 6" in src
        # The FP call sites pass the group position through.
        assert f"{fn}(p.cells, gr.pos)" in src


def test_sheet_tables_render_from_endpoint_columns():
    # Columns come from the payload (columns[].label), cells from players[].cells.
    assert "gr.columns" in SCOREZONE_JS
    assert "p.cells" in SCOREZONE_JS or "(p.cells || {})" in SCOREZONE_JS


def test_sheet_player_rows_tap_through_to_the_player_modal():
    assert "data-pid" in SCOREZONE_JS.split("rz-bs-pname")[0][-2000:] or \
        'data-pid="' in SCOREZONE_JS
    assert "openPlayerModal" in SCOREZONE_JS


def test_sheet_closes_via_x_backdrop_and_escape():
    assert "data-box-close" in SCOREZONE_JS
    assert "_closeBoxScore" in SCOREZONE_JS
    assert "Escape" in SCOREZONE_JS


def test_sheet_pull_down_to_close_is_wired():
    # The sheet renders a grab handle, so a downward pull must actually
    # drag and close it: touch handlers on the sheet, a head/handle drag
    # zone, a body-at-top gate (a scrolled body keeps scrolling), and a
    # close threshold with snap-back below it.
    assert "sheet.addEventListener('touchstart'" in SCOREZONE_JS
    assert "sheet.addEventListener('touchmove'" in SCOREZONE_JS
    assert "sheet.addEventListener('touchend'" in SCOREZONE_JS
    assert "'.rz-bs-handle'" in SCOREZONE_JS and "'.rz-bs-head'" in SCOREZONE_JS
    assert "_boxSheetEls.body.scrollTop" in SCOREZONE_JS
    assert "drag.delta > 90" in SCOREZONE_JS
    # The drag zones opt out of browser gesture claiming.
    handle = DASHBOARD_CSS.split(".rz-bs-handle {", 1)[1].split("}", 1)[0]
    head = DASHBOARD_CSS.split(".rz-bs-head {", 1)[1].split("}", 1)[0]
    assert "touch-action: none" in handle
    assert "touch-action: none" in head


# ── CSS ──────────────────────────────────────────────────────────────────
def test_boxscore_css_exists_without_pill_radii():
    for cls in (".rz-boxscore-btn", ".rz-bs-sheet", ".rz-bs-backdrop",
                ".rz-bs-teams", ".rz-bs-team", "table.rz-bs-table"):
        assert cls in DASHBOARD_CSS, cls
    # New styles must not use the banned 999px pill radius.
    start = DASHBOARD_CSS.index("/* ── Box score button + sheet (filtered-game board) ── */")
    end = DASHBOARD_CSS.index("/* ── On-deck strip (games kicking off soon) ── */")
    block = DASHBOARD_CSS[start:end]
    assert "999px" not in block
    assert "border-radius: var(--radius)" in block  # button radius, not a pill


# ── No-jump contracts (scroll lock ownership, stable height, deferral) ──
def _sheet_block():
    start = SCOREZONE_JS.index("// ── Game box score sheet ──")
    end = SCOREZONE_JS.index("// ── End game box score sheet ──")
    return SCOREZONE_JS[start:end]


def test_sheet_never_sets_body_overflow():
    # The background scroll lock belongs to the central br-scroll-lock in
    # app.js (its overlay observer already covers .rz-bs-sheet). The
    # sheet's own synchronous body overflow:hidden made that lock
    # misdetect a body-scrolled page as window-scrolled and pin it,
    # shifting the background up by exactly the scroll offset while the
    # sheet was open (Playwright-measured at scroll 300/600/1200).
    block = _sheet_block()
    assert "document.body.style.overflow" not in block


def test_poll_paints_defer_while_sheet_open():
    # _render and _partialUpdate are the only DOM paint paths a poll or
    # stream refresh can take; both must defer (state still updates)
    # while the sheet is open, and _closeBoxScore flushes one catch-up.
    render_head = SCOREZONE_JS.split("function _render() {", 1)[1][:200]
    assert "_boxSheetIsOpen()" in render_head
    assert "_boxDeferredRender = true" in render_head
    patch_head = SCOREZONE_JS.split("function _partialUpdate() {", 1)[1][:200]
    assert "_boxSheetIsOpen()" in patch_head
    assert "_boxDeferredPatch = true" in patch_head
    block = _sheet_block()
    assert "var _boxDeferredPatch = false;" in block
    assert "var _boxDeferredRender = false;" in block
    close = block.split("function _closeBoxScore()", 1)[1].split(
        "function _boxSheetKey", 1)[0]
    assert "_boxDeferredRender" in close and "_render()" in close
    assert "_boxDeferredPatch" in close and "_partialUpdate()" in close


def test_sheet_height_is_fixed_not_content_driven():
    # A content-driven height opened at the ~200px Loading sheet and
    # snapped ~365px taller when the tables landed. The sheet must open
    # at its final height.
    sheet = DASHBOARD_CSS.split(".rz-bs-sheet {", 1)[1].split("}", 1)[0]
    assert "height: 88vh;" in sheet
    assert "height: 88dvh;" in sheet


# ── TEAM toggle state + team-stats comparison ────────────────────────────
def _teamcmp_block():
    start = SCOREZONE_JS.index("function _boxTeamStatsHtml(")
    end = SCOREZONE_JS.index("function _boxSheetBodyHtml(")
    return SCOREZONE_JS[start:end]


def test_sheet_toggle_has_a_team_button_between_the_teams():
    body = SCOREZONE_JS.split("function _boxSheetBodyHtml(", 1)[1].split(
        "function _renderBoxSheet()", 1)[0]
    assert "[away.team, 'TEAM', home.team]" in body
    # TEAM is a persistent toggle state: the default-team guard must not
    # reset it back to a real team key on the next render.
    assert "s.team === 'TEAM'" in body


def test_teamcmp_renders_payload_rows_on_the_shared_grid():
    block = _teamcmp_block()
    assert "rz-bs-teamcmp" in block
    assert "rz-bs-col-val" in block and "rz-bs-col-lab" in block
    assert "r.away_num" in block and "r.home_num" in block
    # Lower-is-better rows flip the leader.
    assert "r.kind === 'lower'" in block
    # Bars only on counting rows, share-based against the combined total.
    assert "r.kind === 'counting'" in block
    assert "aNum / (aNum + hNum)" in block
    assert "hNum / (aNum + hNum)" in block


def test_teamcmp_css_uses_one_shared_class_set_on_40_20_40():
    css = DASHBOARD_CSS.split("team-stats comparison", 1)[1].split(
        "/* ── Trade Hub", 1)[0]
    assert "col.rz-bs-col-val { width: 40%; }" in css
    assert "col.rz-bs-col-lab { width: 20%; }" in css
    assert ".rz-bs-teamcmp-track" in css and ".rz-bs-teamcmp-fill" in css
    assert "#38bdf8" in css  # leader bar is the site sky
    assert "999px" not in css


def test_teamcmp_css_matches_the_approved_mock():
    # Mock parity (box-score-team-stats-mock): no zebra banding from
    # the global even-row rule, values and bar tracks stop 16px short
    # of the center label, and values stay vertically centered when
    # the label wraps to two lines.
    css = DASHBOARD_CSS.split("team-stats comparison", 1)[1].split(
        "/* ── Trade Hub", 1)[0]
    assert "tbody tr:nth-child(even)" in css
    assert "background: transparent;" in css
    assert "vertical-align: middle;" in css
    assert "padding-right: 16px;" in css
    assert "padding-left: 16px;" in css
    assert "tr.has-bar td" in css
    # Counting rows carry the has-bar step in both builders (ScoreZone
    # sheet and the Matchups game-sheet port in app.js).
    assert 'class="has-bar"' in _teamcmp_block()
    app_block = APP_JS.split("function gsBoxTeamStatsHtml(", 1)[1].split(
        "function gsBoxFantasyPts(", 1)[0]
    assert 'class="has-bar"' in app_block


# ── Behavioral harness (real shipped JS, extracted by source) ────────────
def test_frontend_boxscore_harness_passes():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS boxscore harness")
    harness = ROOT / "tests" / "scorezone_boxscore_harness.mjs"
    proc = subprocess.run(
        [node, str(harness)], capture_output=True, text=True, cwd=str(ROOT)
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
