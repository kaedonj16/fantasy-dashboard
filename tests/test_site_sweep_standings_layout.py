"""Site-sweep standings layout contracts (Dec 30).

1. Detailed standings table: on desktop the table runs ~1,470px wide
   inside a ~930px two-col column. Its .st-tblscroll wrapper already
   scrolled horizontally, but the scrollbar sat at the foot of a
   full-height table (below the fold), so the columns past Win % read
   as cut off. The fix bounds the standings wrapper's scroll region
   (#stStandingsInner only, min-width 641px) so the horizontal
   scrollbar stays in the viewport; the thead / Seed / Team panes are
   already sticky inside it.

2. Playoff Picture bracket cards: the resting loser treatment struck
   the team name and the record/PF sub-line through. At card sizes
   (11-12.5px) the line-through on .pb-tname is drawn once per inline
   box inside it (seed span + name span, different metrics), banding
   into a smear over the glyphs, and the struck PF numbers read as
   garbled. The fix keeps the eliminated read (row dimmed, name/sub
   muted) with no resting strike; the recap bracket animation still
   draws its own strike via the ::after line.
"""
import pathlib
import re

CSS = pathlib.Path(__file__).resolve().parent.parent / "static" / "dashboard.css"


def _css() -> str:
    return CSS.read_text()


def _block_after(css: str, marker: str) -> str:
    """Return the first {...} block following `marker`."""
    i = css.index(marker)
    j = css.index("{", i)
    k = css.index("}", j)
    return css[j + 1:k]


def test_standings_scroll_region_bounded_on_desktop():
    css = _css()
    marker = "#stStandingsInner .st-tblscroll {"
    assert marker in css, "bounded standings scroll-region rule missing"
    # It must live inside a min-width:641px media query (touch widths
    # keep the natural-height page scroll).
    media_at = css.rfind("@media (min-width: 641px)", 0, css.index(marker))
    assert media_at != -1, "scroll-region rule is not in a min-width:641px block"
    body = _block_after(css, marker)
    assert re.search(r"max-height\s*:\s*calc\(100vh", body), \
        "standings scroll region must be height-bounded"
    assert re.search(r"overflow-y\s*:\s*auto", body), \
        "standings scroll region must scroll vertically inside the bound"


def test_standings_scrollbar_styled_visible():
    css = _css()
    assert "#stStandingsInner .st-tblscroll::-webkit-scrollbar" in css
    assert "#stStandingsInner .st-tblscroll::-webkit-scrollbar-thumb" in css


def test_shares_scroll_wrapper_not_bounded():
    """The Value Share table (sibling wrapper under #stSharesInner)
    keeps its stretch layout; the bound is standings-only."""
    css = _css()
    i = css.index("#stStandingsInner .st-tblscroll {")
    region = css[i:i + 400]
    assert "stSharesInner" not in region


def test_bracket_loser_has_no_resting_strike():
    css = _css()
    body = _block_after(css, ".pb-trow--loser .pb-tname,")
    assert "line-through" not in body, \
        "bracket loser name/sub must not carry a resting line-through"
    assert "var(--text-muted)" in body, \
        "bracket loser name/sub keep the muted eliminated treatment"


def test_bracket_loser_row_still_dimmed():
    css = _css()
    body = _block_after(css, ".pb-trow--loser {")
    assert re.search(r"opacity\s*:\s*\.55", body), \
        "bracket loser row keeps the .55 dim"


def test_bracket_winner_treatment_unchanged():
    css = _css()
    body = _block_after(css, ".pb-trow--winner .pb-tname {")
    assert "800" in body
