"""Draft Room fixes from Kaedon's 2026-12-11 screenshots:

1. The CPU sim died at pick 1.01 with "No legal players remain" when a bad
   ADP feed pushed every player's ADP far past the current pick and the
   Gaussian weights underflowed to 0 board-wide.
2. Every filled board cell kept its "Last pick" flag forever because the
   board paints incrementally and the previous cell was never repainted.
3. The Queue / My Team rail is collapsible and the board takes its space.
4. Padding: the Edit Setup modal footer sat flush against the card edges
   and the command bar had no vertical breathing room.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "static" / "draft_room.js").read_text()
CSS = (ROOT / "static" / "draft_room.css").read_text()
PAGE = (ROOT / "dashboard_services" / "pages" / "draft_room_page.py").read_text()


# ── 1. Sim can never starve while the pool is non-empty ──────────────────────

def test_sim_weight_underflow_floor():
    assert "if (!(w > 0)) w = 1e-12;" in JS


def test_fallback_pick_has_second_tier():
    # _fallbackLegalPick falls back to the best remaining player overall
    # when every remaining player is at a position cap.
    assert "var ranked = (legal.length ? legal : all).sort(" in JS
    assert "return ranked[0] || null;" in JS


# ── 2. Last pick flag moves with the pick ────────────────────────────────────

def test_commit_pick_repaints_previous_last_cell():
    assert "var _prevJust = justPick;" in JS
    assert "if (_prevJust && _prevJust !== pn && state.picks[_prevJust]) paintCell(_prevJust);" in JS


def test_undo_reflags_new_last_pick():
    assert "justPick = _upn; break;" in JS


# ── 3. Collapsible rail ──────────────────────────────────────────────────────

def test_rail_collapse_markup():
    assert 'id="drRailCollapse"' in PAGE
    assert 'id="drRailOpen"' in PAGE
    assert "initRailCollapse" in JS
    assert "dr-rail-collapsed" in JS


def test_rail_collapsed_grid_gives_board_the_space():
    assert ".dr-main.dr-rail-collapsed .dr-cols { grid-template-columns: minmax(0,1fr) minmax(300px,400px); }" in CSS
    assert ".dr-main.dr-rail-collapsed .dr-rail { display: none; }" in CSS


# ── 4. Padding ───────────────────────────────────────────────────────────────

def test_setup_modal_footer_inset_matches_card():
    assert ".dr-setup-card.wz .dr-setup-edit-cta { margin-top: 0; padding: 16px 22px 22px; }" in CSS


def test_cmdbar_has_vertical_padding():
    assert "min-height: 58px; padding: 8px 14px;" in CSS


# ── 5. Settings popover was hidden inside the command bar ────────────────────

def test_opts_panel_escapes_clipped_ancestors_at_every_width():
    # The panel's old desktop home (.dr-status-right) no longer exists in the
    # page, so it stayed inside .dr-cmdbar, whose overflow-x:auto clips its
    # vertical overflow too -- the opened panel was hidden in the bar's
    # scroll area. It now body-appends and fixed-positions like mobile did.
    assert "if (panel.parentNode !== document.body) document.body.appendChild(panel);" in JS
    assert "CSS-anchored dropdown below the gear" not in JS


# ── 6. YOU pill on the board ─────────────────────────────────────────────────

def test_you_pill_on_board_has_real_padding():
    assert "border-radius: 6px; padding: 5px 14px; line-height: 1.3; }" in CSS
    # The hybrid navy header (PR #3581) left-aligns the pill over the seat
    # name; the roomier gap/padding from the fix batch carries over.
    assert "align-items: flex-start; gap: 4px; padding: 8px 6px; }" in CSS
