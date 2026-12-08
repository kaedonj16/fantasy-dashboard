"""League switcher menu must stay on-screen on phones.

The chrome league menu (.br-ctx-menu) is absolutely positioned with
left:0 against .br-ctx-league-wrap, i.e. against the league pill. On a
phone the pill starts past the logo, so a menu up to 80vw wide anchored
there runs off the right edge of the screen (Kaedon screenshot,
2026-12-08: platform labels at the screen edge, menu border clipped).

The mobile fix follows the notification panel pattern in the same
sheet: at phone widths the wrap stops being the positioning context
(position: static) and the menu anchors to the top nav itself, inset
12px on both sides, hanging below the nav. Desktop positioning is
untouched.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _block(selector):
    assert selector in CSS, f"missing rule: {selector}"
    return CSS.split(selector, 1)[1].split("}")[0]


def test_mobile_menu_anchors_to_top_nav_inset_both_sides():
    block = _block(".top-nav.br-mnav .br-ctx-menu {")
    assert "left: 12px" in block
    assert "right: 12px" in block
    assert "width: auto" in block
    assert "max-width: none" in block
    # top resolves against the nav (not the pill) once the wrap is static.
    assert "top: calc(100% + 8px)" in block


def test_mobile_wrap_is_not_the_positioning_context():
    block = _block(".top-nav.br-mnav .br-ctx-league-wrap {")
    assert "position: static" in block


def test_desktop_menu_still_anchors_to_pill():
    block = _block("\n.br-ctx-menu {")
    assert "position: absolute" in block
    assert "left: 0" in block
    assert "max-width: min(360px, 80vw)" in block
