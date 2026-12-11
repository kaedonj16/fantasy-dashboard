"""ScoreZone compact matchup strip: corner status pill + hero arrow fixes.

Kaedon's direction (2026-12-10): the Live status trailing team B's score
in row 2 read as part of that team's line, and the carousel arrows sat on
top of the peeking card's names and scrolled to mid-card positions. The
status now rides a pill on the card's top-right corner (the placement he
picked from the mock), and the arrows sit in gutters and scroll exactly
one card. Source-assertion style, matching test_scorezone_game_strip.py.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
DASHBOARD_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _strip_item():
    hero = SCOREZONE_JS.split("function _renderHeroCards()", 1)[1].split(
        "function _renderLeaguesSummary", 1
    )[0]
    item = hero[hero.index("var stripItem"):]
    return item[: item.index("if (_scope === 'user')")]


def _css_block(selector):
    return DASHBOARD_CSS.split(selector, 1)[1].split("}", 1)[0]


# ── Corner pill: status leaves row 2 ────────────────────────────────────────
def test_status_no_longer_rides_the_second_row():
    item = _strip_item()
    # The old in-row status span is gone from the renderer and the CSS.
    assert "rz-mcs-status" not in item
    assert "rz-mcs-status" not in SCOREZONE_JS
    assert ".rz-mcs-status" not in DASHBOARD_CSS
    # Both rows are name + score only: stripStatus is consulted exactly
    # once in stripItem, for the pill.
    assert item.count("stripStatus(ms)") == 1


def test_corner_pill_markup_and_states():
    item = _strip_item()
    # Pill is built from the same stripStatus values, with a dot span.
    assert '<span class="rz-mcs-pill' in item
    assert "rz-mcs-pill-dot" in item
    # One pill class per real state; the unknown state falls through to
    # '' so a '–' matchup renders NO pill.
    assert "ms.state === 'live' ? ' is-live'" in item
    assert "ms.state === 'final' ? ' is-final'" in item
    assert "ms.state === 'toplay' ? ' is-toplay' : ''" in item
    assert "var pill = pillCls" in item
    # The pill is inserted into the strip, before the two team rows.
    assert "+ pill" in item
    assert item.index("+ pill") < item.index("_esc(nameA)")


def test_corner_pill_css_straddles_the_top_right_border():
    pill = _css_block(".rz-mcs-pill {")
    assert "position: absolute" in pill
    assert "top: -8px" in pill
    assert "right: 10px" in pill
    assert "border-radius: 99px" in pill
    assert "font-size: 11px" in pill and "font-weight: 700" in pill
    # The banned pill radius appears nowhere in the stylesheet.
    assert "border-radius: 999px" not in DASHBOARD_CSS
    live = _css_block(".rz-mcs-pill.is-live {")
    assert "var(--rz-live)" in live
    assert "color-mix" in live  # green tint derived from the live token
    # The strip anchors the pill and no longer clips it.
    strip = _css_block(".rz-mc-strip {")
    assert "position: relative" in strip
    assert "overflow: visible" in strip


# ── Arrows: gutters, one-card scroll, single smooth driver ──────────────────
def test_arrows_sit_in_gutters_on_desktop_and_hide_on_phone():
    row = _css_block(".rz-hero-cards-row {")
    assert "padding: 14px 40px 6px 40px" in row
    # The phone block lands right after the arrow-off rule: arrows hidden,
    # pre-gutter padding restored.
    after_off = DASHBOARD_CSS.split(".rz-hero-arrow.rz-arrow-off", 1)[1][:700]
    assert "@media (max-width: 768px)" in after_off
    assert ".rz-hero-arrow" in after_off and "display: none" in after_off
    assert "padding: 14px 40px 6px 0" in after_off


def test_arrow_click_scrolls_exactly_one_card_with_one_smooth_driver():
    seg = SCOREZONE_JS.split("function scrollByDir", 1)[1].split(
        "querySelectorAll('[data-hero-arrow]')", 1
    )[0]
    # One card = first card's width + the 10px row gap, card-aligned
    # under scroll-snap; the old 0.8x-viewport amount is only a fallback.
    assert "card.offsetWidth + 10" in seg
    assert "row.scrollBy({ left: dir * amt })" in seg
    # Smoothness is owned by the row's CSS scroll-behavior alone; the one
    # scrollBy call carries no behavior option of its own.
    assert seg.count("scrollBy") == 1
    assert "scrollBy({ left: dir * amt, " not in seg
    row = _css_block(".rz-hero-cards-row {")
    assert "scroll-behavior: smooth" in row
