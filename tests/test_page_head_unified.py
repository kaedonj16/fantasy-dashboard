"""Unified page-head pattern (Kaedon, 2026-12-05).

One shared .page-head / .page-head-title / .page-head-sub component for
every main page: a real H1 at 22px/800 (20px on phones), left-aligned,
no global sky underline, and subtitles that carry context only (season,
week, format, class year, updated date) -- never explainer, marketing or
instruction prose. Header controls keep their IDs and behaviour; the
Advanced Metrics command bar in particular is restyled, not rebuilt.

Source-text tests: these builders are exercised end-to-end elsewhere;
here we pin the header contract itself so a page cannot drift back to a
bespoke title block or a prose subtitle.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


CSS = _src("static/dashboard.css")


def test_shared_component_tokens():
    assert ".page-head-title {" in CSS
    block = CSS[CSS.index(".page-head-title {"):CSS.index(".page-head-title {") + 400]
    assert "font-size: var(--text-lg);" in block  # 22px
    assert "font-weight: 800;" in block
    assert "text-align: left;" in block
    assert ".page-head-title::after { content: none; display: none; }" in CSS
    sub = CSS[CSS.index(".page-head-sub {"):CSS.index(".page-head-sub {") + 300]
    assert "font-size: 13px;" in sub
    assert "font-weight: 500;" in sub
    assert "color: var(--text-subtle);" in sub
    # Phone size for the unified title.
    assert ".page-head-title { font-size: 20px; }" in CSS


def test_prospects_head_and_pool_line_removal():
    page = _src("dashboard_services/pages/rookies_page.py")
    js = _src("static/prospects.js")
    assert '<h1 id="rookiesTitle" class="page-head-title">Rookie Prospects</h1>' in page
    assert 'id="rkClassLine"' in page
    assert "rkPoolLine" not in page
    assert "rkPoolLine" not in js
    # The percentile pool still feeds the modal; only the header prose went.
    assert "rkPercentilePool = data.percentile_pool" in js
    assert "getElementById('rkClassLine')" in js
    # Export keeps its handler.
    assert 'onclick="rkExportCSV()"' in page


def test_players_head_and_context_subtitles():
    page = _src("dashboard_services/pages/players_page.py")
    js = _src("static/rankings.js")
    assert '<h1 class="page-head-title">Player Rankings</h1>' in page
    assert '<span id="prSubtitle">By dynasty value</span>' in page
    assert "'By this-season redraft value'" in js
    assert "All players ranked by" not in js


def test_explainer_subtitles_deleted():
    assert "Remaining schedules ranked easiest to hardest" not in _src(
        "dashboard_services/pages/schedule_page.py")
    keeper = _src("dashboard_services/pages/_keeper_render.py")
    assert "Who’s worth keeping? Surplus" not in keeper
    assert '<p class="page-head-sub">{_subtitle}</p>' in keeper
    assert "Actionable insights from" not in _src(
        "dashboard_services/pages/trade_intel_page.py")
    assert "Explore thousands of real Sleeper trades" not in _src("routes/trade_bp.py")
    assert "Two players side by side, or add a third" not in _src("routes/seo_pages_bp.py")
    assert "Read-only analytics for commissioners" not in _src(
        "dashboard_services/pages/commissioner_page.py")


def test_trade_intel_keeps_live_count_context():
    src = _src("dashboard_services/pages/trade_intel_page.py")
    assert "From <span data-ti-dynasty-count>…</span> real dynasty trades." in src
    assert '<h1 class="page-head-title">Trade Intelligence</h1>' in src


def test_advanced_metrics_command_bar_intact():
    src = _src("dashboard_services/pages/advanced_metrics_page.py")
    for marker in (
        'id="amCmdBar"', 'id="amSearchExpand"', 'id="amSearch"',
        'id="amSearchClear"', 'id="amGraphBtn"', 'id="amFilterToggle"',
        'id="amFilterBadge"', 'id="amFilterSheet"',
        '<h1 class="am-cmd-title">Advanced Metrics</h1>',
    ):
        assert marker in src, marker


def test_no_title_pages_gained_heads():
    assert '<h1 class="page-head-title">Standings</h1>' in _src(
        "dashboard_services/pages/standings_page.py")
    assert '<h1 class="page-head-title">Teams</h1>' in _src(
        "dashboard_services/pages/teams_page.py")
    assert '<h1 class="page-head-title">Waivers</h1>' in _src(
        "dashboard_services/pages/waivers_page.py")
    assert '<h1 class="page-head-title">Awards</h1>' in _src("app.py")
    # Scout lost its page head on purpose (Kaedon, 2026-12-18): it renders
    # inside the Weekly Hub, whose tab already says Scout, so the head was
    # a dual title stacked over the Gameplan card header.
    assert "<h1 class='page-head-title'>Scout</h1>" not in _src(
        "dashboard_services/pages/scout_page.py")


def test_draft_recap_chip_radius_and_title_size():
    src = _src("dashboard_services/pages/draft_recap_page.py")
    chip = src[src.index(".drc-chip{"):src.index(".drc-chip{") + 260]
    assert "border-radius:8px" in chip
    assert "999px" not in chip
    assert ".drc-title{font-size:22px;" in src


def test_dashboard_exempt():
    # Dashboard + Offseason Hub files carry no page-head markup.
    assert "page-head" not in _src("dashboard_services/pages/dashboard_page.py")
    assert "page-head" not in _src(
        "dashboard_services/pages/offseason_dashboard_page.py")


def test_guest_dvt_seo_paragraph_below_table():
    app = _src("app.py")
    assert '<h1 class="page-head-title" style="margin:0 0 8px;">Dynasty Trade Value Chart</h1>' in app
    # The 543-char-class SEO paragraph still exists, verbatim...
    assert "dynasty fantasy football trade values</strong> for every relevant" in app
    # ...and now composes AFTER the rankings body, not above it.
    compose = app.index("body_html = _h1 + body_html + _intro")
    assert compose > app.index("These are <strong>dynasty fantasy football trade values</strong>")


def test_oline_context_line_and_methodology_below_table():
    src = _src("routes/public_bp.py")
    assert '<p class="page-head-sub">Season {season}' in src
    table_at = src.index('<table class="pub-oline-table"')
    methodology_at = src.index("Unit ratings on a 0&ndash;100 scale", table_at)
    assert methodology_at > table_at
