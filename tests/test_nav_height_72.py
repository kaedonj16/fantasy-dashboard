"""Desktop nav shrink to 72px (2026-12-30, Kaedon picked 72 from the
nav-height mock).

Measured with a Playwright harness (real nav markup + the real
stylesheets, Chromium, safe-area insets 0):

- before: .top-nav = 99.17px at >=1025px (180px logo, 74.2px tall,
  12px vertical padding), 67.03px at 1024px, 58.91px at <=768px;
- after: exactly 72.0px at 1440 / 1280 / 1025px in light AND dark
  (144px logo capped 59px tall + 6px vertical padding + 1px border),
  with 1024px and <=768px byte-identical heights to before.

The shrink is scoped to @media (min-width: 1025px) so the tablet and
phone nav rules are untouched, and every sticky offset that clears
the desktop bar either tracks the shared --rz-nav-h token (updated to
the new measured height) or was shifted by the same -27px delta.
These tests pin the source contracts behind those measurements.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
LANDING = (ROOT / "static" / "landing_lite.css").read_text(encoding="utf-8")
SEO = (ROOT / "static" / "seo_lite.css").read_text(encoding="utf-8")
DRAFT = (ROOT / "static" / "draft_room.css").read_text(encoding="utf-8")
ACTIVITY = (ROOT / "dashboard_services" / "pages" / "activity_page.py").read_text(
    encoding="utf-8")
PUBLIC_BP = (ROOT / "routes" / "public_bp.py").read_text(encoding="utf-8")


def _desktop_nav_block(css: str) -> str:
    m = re.search(
        r"@media \(min-width: 1025px\) \{\s*\.top-nav \{[^}]*\}[^}]*"
        r"\.nav-left \.site-logo[^{]*\{[^}]*\}\s*\}",
        css)
    assert m, "desktop (min-width: 1025px) nav shrink block missing"
    return m.group(0)


# ── The 72px desktop bar ────────────────────────────────────────────────────
def test_desktop_nav_padding_and_logo_make_72px():
    for css in (CSS, LANDING, SEO):
        block = _desktop_nav_block(css)
        # 6px top/bottom padding (safe-area inset still wins in a PWA).
        assert "padding-top: max(6px, env(safe-area-inset-top));" in block
        assert "padding-bottom: 6px;" in block
        # 144px wide, capped 59px tall so light (512x211) and dark
        # (512x216) logos render the same height: 59 + 6 + 6 + 1 = 72.
        assert "width: 144px;" in block
        assert "max-height: 59px;" in block


def test_desktop_block_wins_over_base_logo_rules():
    # The shrink block must come AFTER the base .nav-left .site-logo
    # rule (same specificity, so source order decides) or the 180px
    # base width silently wins back.
    for css in (CSS, LANDING, SEO):
        base = css.index(".nav-left .site-logo {")
        shrink = css.index("@media (min-width: 1025px)", base)
        assert shrink > base


def test_tablet_and_phone_nav_rules_untouched():
    # <=1024px logo step and <=768px phone bar keep their old geometry.
    assert "width: 102px;" in CSS  # 769-1024 logo
    assert "--rz-nav-h: calc(55px + max(12px, env(safe-area-inset-top)));" in CSS
    assert "--rz-nav-h: calc(49px + max(10px, env(safe-area-inset-top)));" in CSS


# ── Sticky offsets track the new height ─────────────────────────────────────
def test_rz_nav_h_desktop_value_is_72():
    # (measured height - top pad) + the nav's own max(pad, inset) formula.
    assert "--rz-nav-h: calc(66px + max(6px, env(safe-area-inset-top)));" in CSS
    assert "--rz-nav-h: calc(87px" not in CSS  # the old 99px value is gone


def test_hub_sticky_offsets_use_72_fallback():
    assert "var(--rz-nav-h, 99px)" not in CSS
    assert CSS.count("var(--rz-nav-h, 72px)") >= 6


def test_sidebar_and_drawer_and_filterbar_track_the_token():
    assert "top: calc(var(--rz-nav-h, 72px) + 9px);" in CSS  # .page-sidebar: 81px
    assert "top: var(--rz-nav-h, 72px);" in CSS  # .td-drawer
    assert ".it-filterbar { position: sticky; top: var(--rz-nav-h, 72px);" in CSS
    # Teams sidebar viewport cap was derived from the old 108px top.
    assert "max-height: calc(100vh - 156px);" in CSS
    assert "max-height: calc(100vh - 183px);" not in CSS


def test_draft_room_sticky_chain_shifted_by_the_same_delta():
    # cmdbar 89 -> 62, progress line 147 -> 120, side panels 199 -> 172
    # (each -27px, the exact desktop nav delta), caps follow.
    assert "position: sticky; top: 62px; z-index: 50;" in DRAFT
    assert ".dr-progressline { position: sticky; top: 120px;" in DRAFT
    assert DRAFT.count("top: 172px;") == 2
    assert DRAFT.count("max-height: calc(100vh - 184px);") == 2
    assert "top: 89px" not in DRAFT and "top: 199px" not in DRAFT


def test_page_level_desktop_offsets_shifted():
    # Activity news rail (min-width: 1101px) 90 -> 63.
    assert ".act-news-col {{ position: sticky; top: 63px; }}" in ACTIVITY
    # Guide article titles on desktop (min-width: 1025px) 108 -> 81;
    # the all-widths/mobile 72px value is unchanged.
    assert "scroll-margin-top:81px;" in PUBLIC_BP
    assert ".guide-cat-anchor{display:block;height:0;scroll-margin-top:72px;}" in PUBLIC_BP
