"""ScoreZone compact matchup strip: corner status pill + hero arrow fixes.

Kaedon's direction (2026-12-10): the Live status trailing team B's score
in row 2 read as part of that team's line, and the carousel arrows sat on
top of the peeking card's names and scrolled to mid-card positions. The
status now rides a pill on the card's top-right corner (the placement he
picked from the mock), and the arrows sit in gutters and scroll exactly
one card. Follow-up (2026-12-13): the arrows still felt dead in live
games, so both this strip and the NFL game strip now share one scroll
helper that scrolls to an explicit target and preserves that target
across poll refreshes, the game strip gained the same arrows, and
tapping the selected strip card now clears the selection. Second
follow-up (2026-12-13, reproduced in a Playwright harness with the real
CSS/JS): the global button:active press dropped the arrows 16px out
from under the click (clicks ate themselves), the hero row's missing
scroll-padding misaligned every snap position by 40px, and poll
restores animated smoothly from 0. All three are pinned below.
Third follow-up (2026-12-13): the symmetric 40px left gutter read as a
big empty gap before the first pill, so both strips now keep only the
right arrow gutter, and the strip's expand step is gone entirely --
tapping a strip selects it, tapping the selected strip clears it.
Source-assertion style, matching test_scorezone_game_strip.py.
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


def test_row_top_padding_clears_the_corner_pill():
    # Regression (Kaedon, 2026-12-20): the Live pill rendered flat-topped
    # on desktop. The pill straddles the strip's top border at top:-8px,
    # and the cards row is overflow-x:auto, which clips anything that
    # rises above the row's padding box -- so the row's top padding is
    # the pill's headroom. The 2026-12-17 spacing pass tightened the
    # desktop top padding to 6px (< 8px protrusion) and the pill
    # clipped; the phone rule kept 14px and never clipped. Both widths
    # must keep at least the pill's protrusion plus its border, with
    # the shipped value at 14px like the pill CSS comment states.
    pill = _css_block(".rz-mcs-pill {")
    assert "top: -8px" in pill
    row = _css_block(".rz-hero-cards-row {")
    assert "overflow-x: auto" in row
    assert "padding: 14px 40px 2px 0" in row
    after_off = DASHBOARD_CSS.split(".rz-hero-arrow.rz-arrow-off", 1)[1][:700]
    assert "padding: 14px 40px 6px 0" in after_off


# ── Arrows: gutters, one-card scroll, single smooth driver ──────────────────
def test_arrows_sit_in_gutters_on_desktop_and_hide_on_phone():
    row = _css_block(".rz-hero-cards-row {")
    # No left gutter on desktop: the first card sits flush at the content
    # edge (the left arrow is hidden at scroll start, so a left gutter
    # read as a big empty gap). Only the right gutter remains, for the
    # next arrow over the peek card.
    assert "padding: 14px 40px 2px 0" in row  # top is pill headroom, see test_row_top_padding_clears_the_corner_pill
    assert "scroll-padding-inline: 0 40px" in row
    # The phone block lands right after the arrow-off rule: arrows hidden,
    # same flush-left padding.
    after_off = DASHBOARD_CSS.split(".rz-hero-arrow.rz-arrow-off", 1)[1][:700]
    assert "@media (max-width: 768px)" in after_off
    assert ".rz-hero-arrow" in after_off and "display: none" in after_off
    assert "padding: 14px 40px 6px 0" in after_off


def test_arrow_click_scrolls_to_an_explicit_target_with_one_smooth_driver():
    # The destination is the next item's snapped position (its offsetLeft
    # minus the row's left gutter padding, clamped to the scroll range),
    # applied with scrollTo. The old relative scrollBy could snap straight
    # back to the card the viewer was already on.
    target = SCOREZONE_JS.split("function _stripTargetFor", 1)[1].split(
        "function _wireStripScroll", 1
    )[0]
    assert "item.offsetLeft - gutter" in target
    assert "Math.min(Math.max(item.offsetLeft - gutter, 0), maxScroll)" in target
    assert "pos > x + 3" in target and "pos < x - 3" in target
    wire = SCOREZONE_JS.split("function _wireStripScroll", 1)[1].split(
        "function _updateHeroArrows", 1
    )[0]
    assert "row.scrollTo({ left: target })" in wire
    assert "scrollBy" not in wire
    # Smoothness is owned by the row's CSS scroll-behavior alone; the
    # scrollTo call carries no behavior option of its own.
    assert "scrollTo({ left: target, " not in wire
    row = _css_block(".rz-hero-cards-row {")
    assert "scroll-behavior: smooth" in row


def test_both_strips_share_the_one_scroll_helper():
    hero = SCOREZONE_JS.split("function _wireHeroScroll()", 1)[1].split(
        "function _renderScopeToggle", 1
    )[0]
    assert "_wireStripScroll(" in hero
    assert "'hero-arrow'" in hero and "_heroStripScroll" in hero
    game = SCOREZONE_JS.split("function _wireGameStrip(", 1)[1].split(
        "function _wireHeroCards", 1
    )[0]
    assert "_wireStripScroll(" in game
    assert "'game-arrow'" in game and "_gameStripScroll" in game
    assert "'.rz-game-pill'" in game
    # One shared arrow rule in the stylesheet, not per-strip variants.
    assert ".rz-hero-arrow,\n.rz-game-arrow {" in DASHBOARD_CSS
    assert ".rz-hero-arrow.rz-arrow-off,\n.rz-game-arrow.rz-arrow-off" in DASHBOARD_CSS


def test_poll_refresh_restores_the_arrow_target_not_the_stale_position():
    # While an arrow scroll is in flight, _partialUpdate restores the
    # recorded target for BOTH strips instead of the scrollLeft captured
    # when the refresh started (which rolled clicks back).
    assert "_stripRestoreLeft(_heroStripScroll, prevScrollLeft)" in SCOREZONE_JS
    assert "_stripRestoreLeft(_gameStripScroll, prevScroll)" in SCOREZONE_JS
    restore = SCOREZONE_JS.split("function _stripRestoreLeft", 1)[1].split(
        "function _updateStripArrows", 1
    )[0]
    assert "_stripTargetLive(state) ? state.targetLeft : prevScrollLeft" in restore
    # The target clears once reached, and manual wheel/touch clears it too.
    wire = SCOREZONE_JS.split("function _wireStripScroll", 1)[1].split(
        "function _updateHeroArrows", 1
    )[0]
    assert "state.targetLeft = target" in wire
    assert "Math.abs(row.scrollLeft - state.targetLeft) <= 3" in wire
    assert "state.targetLeft = null" in wire
    assert "'touchstart'" in wire


# ── Game strip arrows: same scroller, gutters, phone rule ───────────────────
def test_game_strip_renders_both_arrows_in_a_scroller():
    strip = SCOREZONE_JS.split("function _renderGameStrip()", 1)[1].split(
        "function _renderFilterChips", 1
    )[0]
    assert "rz-game-scroller" in strip
    assert 'class="rz-game-arrow left rz-arrow-off" data-game-arrow="-1"' in strip
    assert 'class="rz-game-arrow right rz-arrow-off" data-game-arrow="1"' in strip
    assert "hidden" in strip
    # Arrows wrap the scroll row, left before it and right after it.
    assert strip.index('data-game-arrow="-1"') < strip.index("rz-game-strip-scroll")
    assert strip.index('data-game-arrow="1"') > strip.index("rz-game-strip-scroll")


def test_game_strip_arrows_sit_in_gutters_and_hide_on_phone():
    scroll = _css_block(".rz-game-strip-scroll {")
    # Same asymmetric treatment as the hero strip: content gutter on the
    # left (no empty gap before the first pill), 40px arrow gutter only
    # on the right.
    assert "padding: 3px 40px 7px var(--rz-content-gutter)" in scroll
    assert "scroll-padding-inline: var(--rz-content-gutter) 40px" in scroll
    assert "scroll-behavior: smooth" in scroll
    after = DASHBOARD_CSS.split(".rz-game-strip-scroll::-webkit-scrollbar", 1)[1][:600]
    assert "@media (max-width: 768px)" in after
    assert ".rz-game-arrow" in after and "display: none" in after
    assert "padding: 3px var(--rz-content-gutter) 7px" in after


# ── Follow-up (2026-12-13, measured): press drop + snap misalignment ───────
def test_arrow_active_state_keeps_the_centering_transform():
    # The global button:active press (translateY(1px), specificity 0,1,1)
    # beat the arrows' single-class translateY(-50%): while pressed, an
    # arrow dropped 16px (measured), out from under a click landing in
    # its upper half, so the mouseup hit the card below and the click
    # never fired. The grouped :active rule (0,2,0) keeps centering.
    active = _css_block(".rz-hero-arrow:active,")
    assert ".rz-game-arrow:active" in DASHBOARD_CSS.split(
        ".rz-hero-arrow:active,", 1
    )[1].split("{", 1)[0]
    assert "transform: translateY(-50%)" in active


def test_hero_row_scroll_padding_matches_its_gutter():
    # _stripTargetFor computes targets as offsetLeft minus the left
    # gutter (derived from the computed paddingLeft); scroll-padding-
    # inline equal to the gutters makes that the item's actual snap
    # position. The hero row's left gutter is now 0 on desktop too, so
    # snap positions equal the item positions themselves; the 40px
    # right gutter remains for the next arrow.
    row = _css_block(".rz-hero-cards-row {")
    assert "scroll-padding-inline: 0 40px" in row
    # Phone padding is the same asymmetric shape (0 left / 40px right);
    # its snap padding follows it.
    after_off = DASHBOARD_CSS.split(".rz-hero-arrow.rz-arrow-off", 1)[1][:700]
    assert "scroll-padding-inline: 0 40px" in after_off


def test_poll_restore_is_applied_instantly_not_smooth_animated():
    # Both rows carry CSS scroll-behavior:smooth, so a plain scrollLeft
    # restore on the fresh node animated from 0 on every poll. The
    # restore now goes through _setStripScrollLeft, which suspends
    # smooth behavior for the assignment.
    helper = SCOREZONE_JS.split("function _setStripScrollLeft", 1)[1].split(
        "function _updateStripArrows", 1
    )[0]
    assert "row.style.scrollBehavior = 'auto'" in helper
    assert "row.scrollLeft = left" in helper
    assert "_setStripScrollLeft(newRow, heroRestore)" in SCOREZONE_JS
    assert "_setStripScrollLeft(newScrollEl, gameRestore)" in SCOREZONE_JS


# ── Selected strip card: tapping it again clears the selection ──────────────
def test_selected_strip_card_tap_clears_the_selection():
    wire = SCOREZONE_JS.split("function _wireHeroCards()", 1)[1].split(
        "var _STRIP_TARGET_TTL_MS", 1
    )[0]
    # The toggle condition matches the rendered selected state (_heroMid
    # is what stripItem renders as selected) and sits in the strip branch,
    # before the plain select path. The strip is a pure toggle now: there
    # is no expansion state anywhere in the script.
    assert "_heroExpanded" not in SCOREZONE_JS
    assert "if (_heroMid === mid)" in wire
    clear = wire.split("if (_heroMid === mid)", 1)[1].split("return;", 1)[0]
    assert "_heroMid = null" in clear
    # The clear mirrors the data-clear-hero chip handler exactly.
    assert "_heroTouched = true" in clear
    assert "_savePrefs()" in clear
    assert "_feedPage = 0" in clear
    assert wire.index("if (_heroMid === mid)") < wire.index("_heroMid = mid;")
