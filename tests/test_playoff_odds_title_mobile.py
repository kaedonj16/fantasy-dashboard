"""Playoff Odds Title column on mobile.

The Title column always rendered in JS (gated by
``championship_page_visible`` + a present ``title_pct``), but at phone
widths it landed past the scroll edge of the .po-wrap: last data column,
~540px into a ~390px scroll view, widened by its SF/F sub-line. The fix
is a phone-only CSS block that tightens the funnel so Title fits on
screen. These are source contracts in the repo's usual style.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static/dashboard.css").read_text(encoding="utf-8")
APP_JS = (ROOT / "static/app.js").read_text(encoding="utf-8")

_MARKER = "Playoff Odds: Title column on mobile"


def _mobile_block():
    start = CSS.index(_MARKER)
    media_start = CSS.index("@media (max-width: 640px)", start)
    # The block ends at the first closing brace at column 0 after it.
    end = CSS.index("\n}\n", media_start)
    return CSS[media_start:end]


def test_mobile_title_block_exists_in_phone_media_query():
    assert _MARKER in CSS
    block = _mobile_block()
    assert "@media (max-width: 640px)" in block


def test_mobile_block_lets_table_fit_phone_width():
    block = _mobile_block()
    # The old phone floor (min-width: 420px) is released so the table can
    # shrink to the viewport instead of forcing Title off-screen.
    assert re.search(r"\.po-table\s*\{\s*min-width:\s*0;", block)
    # Team column narrows (ellipsis already applies) and the Playoff %
    # column gives up its desktop min-width.
    assert "table.po-table td.po-team" in block
    assert re.search(r"max-width:\s*92px", block)
    assert re.search(r"\.po-table \.po-odds\s*\{\s*min-width:\s*68px", block)


def test_mobile_block_wraps_title_subline():
    block = _mobile_block()
    # .po-title is nowrap on desktop, which makes the SF/F sub-line hold
    # the whole cell wide; on phones it must be allowed to wrap.
    assert re.search(r"\.po-table \.po-title\s*\{\s*white-space:\s*normal", block)
    assert re.search(r"\.po-table \.po-top\s*\{\s*white-space:\s*normal", block)


def test_no_rule_hides_title_column():
    # No .po-title rule anywhere may display:none the column, at any width.
    for m in re.finditer(r"([^{}]*\.po-title[^{}]*)\{([^{}]*)\}", CSS):
        assert "display" not in m.group(2) or "none" not in m.group(2), m.group(0)


def test_desktop_title_rule_unchanged():
    # The base (desktop) .po-title rule keeps its centered nowrap form;
    # the phone overrides are scoped to the media block above.
    m = re.search(r"^\.po-title\s*\{([^}]*)\}", CSS, re.M)
    assert m, "base .po-title rule missing"
    assert "text-align: center" in m.group(1)
    assert "white-space: nowrap" in m.group(1)


def test_sticky_team_column_preserved_for_scrolling_tables():
    # When the table still scrolls (Outlook column appended), Team sticks.
    assert "table.po-table td.po-team" in CSS
    sticky = re.search(r"table\.po-table th\.po-team,\s*table\.po-table td\.po-team\s*\{([^}]*)\}", CSS)
    assert sticky and "position: sticky" in sticky.group(1)


def test_title_gating_unchanged_in_js():
    fn_start = APP_JS.index("function _renderPlayoffOdds(data)")
    fn_end = APP_JS.index("function _poScenClass", fn_start)
    fn_src = APP_JS[fn_start:fn_end]
    # Column renders only when the backend gate is on AND title data is
    # present; otherwise no header and no cell (never an empty column).
    assert "const showTitle = !!data.championship_page_visible" in fn_src
    assert "odds.some(t => t.title_pct != null)" in fn_src
    assert "const titleHdr  = showTitle ? '<th class=\"po-title\">Title</th>' : '';" in fn_src
    assert "const titleCell = showTitle" in fn_src
    # Values keep the desktop formatter.
    assert "fmtProjPct(t.title_pct)" in fn_src
