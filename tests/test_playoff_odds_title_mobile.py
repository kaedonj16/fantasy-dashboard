"""Playoff Odds Title column on mobile.

The Title column always rendered in JS (gated by
``championship_page_visible`` + a present ``title_pct``), but at phone
widths it landed past the scroll edge of the .po-wrap: last data column,
~540px into a ~390px scroll view, widened by its SF/F sub-line. Letting
Title wrap backfired once the Outlook column was appended: Title became
the only compressible column and was crushed to ~55px, so the SF/F
sub-line stacked token by token and every row ballooned. The fix gives
Title a floor width and keeps it (and its sub-line) on one line; the
table scrolls inside .po-wrap instead of squeezing, and the Outlook
pill shrinks to phone size. Team names likewise stop truncating: they
wrap to a second line in a wider sticky column. These are source
contracts in the repo's usual style.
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
    # The old phone floor (min-width: 420px) is released for the plain
    # funnel so it can shrink to the viewport.
    assert re.search(r"\.po-table\s*\{\s*min-width:\s*0;", block)
    # Team column widens and wraps (see the team-name test below) and
    # the Playoff % column gives up its desktop min-width.
    assert "table.po-table td.po-team" in block
    assert re.search(r"max-width:\s*136px", block)
    assert re.search(r"\.po-table \.po-odds\s*\{\s*min-width:\s*68px", block)


def test_mobile_team_names_wrap_instead_of_truncating():
    block = _mobile_block()
    # The older phone block truncates team names (nowrap + ellipsis at
    # 110px); this block must override it so full names wrap to a second
    # line in the sticky column instead of ending in "...".
    team = re.search(r"table\.po-table th\.po-team,\s*table\.po-table td\.po-team\s*\{([^}]*)\}", block)
    assert team, "mobile .po-team override missing"
    assert "white-space: normal" in team.group(1)
    assert "overflow: visible" in team.group(1)
    assert "text-overflow: clip" in team.group(1)
    assert "min-width: 118px" in team.group(1)


def test_mobile_block_gives_title_a_floor_instead_of_crushing_it():
    block = _mobile_block()
    # Title and its SF/F sub-line stay on one line at a floor width; the
    # table scrolls inside .po-wrap rather than squeezing Title.
    assert re.search(r"\.po-table \.po-title\s*\{\s*white-space:\s*nowrap;\s*min-width:\s*88px", block)
    assert re.search(r"\.po-table \.po-title-sub\s*\{\s*white-space:\s*nowrap", block)
    # Top Seed values stay on one line too (its header may still wrap).
    assert re.search(r"\.po-table \.po-top\s*\{\s*white-space:\s*normal", block)
    assert re.search(r"table\.po-table td\.po-top\s*\{\s*white-space:\s*nowrap", block)
    # Floor widths keep the whole funnel readable: Title tables get
    # ~496px, and tables with the appended Outlook column get ~628px.
    assert re.search(r"table\.po-table:has\(\.po-title\)\s*\{\s*min-width:\s*496px", block)
    assert re.search(r"table\.po-table:has\(\.po-outlook\)\s*\{\s*min-width:\s*628px", block)


def test_mobile_outlook_pill_shrinks_to_phone_size():
    block = _mobile_block()
    # The desktop pill is a fixed 172px wide, which is most of the scroll
    # on a phone; on phones it sizes to its text instead.
    pill = re.search(r"\.po-table \.po-out-pill\s*\{([^}]*)\}", block)
    assert pill, "mobile .po-out-pill override missing"
    assert "width: auto" in pill.group(1)
    assert "min-width: 116px" in pill.group(1)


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


def test_subtitle_renders_outside_the_scroll_wrap():
    # .po-wrap is the horizontal scroll container; the subtitle must be a
    # sibling BEFORE it so the text stays put while the table scrolls.
    fn_start = APP_JS.index("function _renderPlayoffOdds(data)")
    fn_end = APP_JS.index("function _poScenClass", fn_start)
    fn_src = APP_JS[fn_start:fn_end]
    assert fn_src.index('<p class="po-subtitle">') < fn_src.index('<div class="po-wrap">')
    # The subtitle still lands inside the panel, so the scenario
    # annotator's lookup keeps working.
    assert "panel.querySelector('.po-subtitle')" in APP_JS


def test_title_odds_explainer_removed():
    # The "Title odds come from a separate playoff sim..." explainer is
    # gone entirely: no markup, no dead CSS rule.
    assert "po-champ-note" not in APP_JS
    assert "po-champ-note" not in CSS
    assert "Title odds come from a separate playoff sim" not in APP_JS
    # The Title column and its SF/F sub-line are data, not the explainer;
    # they stay.
    fn_start = APP_JS.index("function _renderPlayoffOdds(data)")
    fn_end = APP_JS.index("function _poScenClass", fn_start)
    fn_src = APP_JS[fn_start:fn_end]
    assert "po-title-sub" in fn_src
    assert "SF ${fmtProjPct(t.semis_pct)}%" in fn_src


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
