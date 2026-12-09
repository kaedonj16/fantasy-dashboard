"""Clinch Scenarios surfaces: the standings banner (the only entry
point on Standings), the modal it opens, and the Playoff Path sub tab.

These are source level checks in the style of test_playoff_path_tab.py:
the banner slot is server rendered above the standings card, the table
markup itself is untouched, the client fills the slot only when the
scenarios payload carries a live clinch object, and the Path panel
gains a Clinch Scenarios sub tab rendering the same shared component.
"""
import pathlib

import pytest

pytest.importorskip("flask")
pd = pytest.importorskip("pandas")
pytest.importorskip("numpy")

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
STANDINGS_PY = (
    ROOT / "dashboard_services" / "pages" / "standings_page.py"
).read_text(encoding="utf-8")
CHANGELOG_PY = (
    ROOT / "dashboard_services" / "changelog.py"
).read_text(encoding="utf-8")
EM_DASH = "—"


def _section(src, start, end):
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


# --- Standings banner -------------------------------------------------------

def test_banner_slot_sits_above_the_standings_card():
    slot = STANDINGS_PY.index("data-clinch-banner")
    card = STANDINGS_PY.index('id="stStandingsInner"')
    assert slot < card
    # The slot carries the league identity the client fetches with.
    assert "data-league-id" in STANDINGS_PY
    assert "data-platform" in STANDINGS_PY


def test_banner_is_filled_only_when_clinch_shows():
    fn = _section(APP_JS, "function initClinchBanner", "function openClinchModal")
    # Out of window or nothing at stake: the slot stays empty, so no
    # banner and no placeholder render on Standings.
    assert "if (!clinch || !clinch.show) return;" in fn
    assert "scen.clinch" in fn
    assert "/api/playoff-scenarios" in fn


def test_banner_copy_and_button():
    fn = _section(APP_JS, "function initClinchBanner", "function openClinchModal")
    assert "Clinch scenarios" in fn
    assert "View scenarios" in fn
    assert "can clinch a berth" in fn
    assert "in the bye race" in fn
    assert "can be eliminated" in fn
    assert "already clinched" in fn
    assert "CLINCH_TROPHY_SVG" in fn
    assert EM_DASH not in fn


def test_banner_is_wired_into_page_init():
    assert "initClinchBanner(root);" in APP_JS


def test_banner_css_uses_site_banner_grammar():
    block = _section(CSS, ".clinch-banner {", ".clinch-banner-trophy")
    assert "border-radius: var(--radius)" in block
    assert "border: 1px solid var(--border)" in block
    assert "background: var(--card)" in block
    btn = _section(CSS, ".clinch-banner-btn {", ".clinch-banner-btn:hover")
    assert "border-radius: var(--radius-pill)" in btn
    assert "#122d4b" in btn


# --- Modal ------------------------------------------------------------------

def test_modal_uses_site_modal_family_and_shared_renderer():
    fn = _section(APP_JS, "function openClinchModal", "function closeClinchModal")
    assert "for-modal-overlay clinch-modal-overlay" in fn
    assert "for-modal-head" in fn
    assert "for-modal-body clinch-modal-body" in fn
    assert "_renderClinchScenarios(clinch, viewerRid, { head: false })" in fn


def test_clinch_component_styles():
    assert ".clinch-table tr.clinch-s-bye td" in CSS
    assert "inset 4px 0 0 var(--pp-bye)" in CSS
    assert ".clinch-line-label" in CSS
    assert ".clinch-or" in CSS


def test_clinch_rows_have_no_background_tints():
    # Kaedon's call: the bye / bubble background washes come off the
    # clinch rows; every row sits on the plain surface and the inset
    # status bar carries the color. (Scoped to the clinch component:
    # the Playoff Picture rows keep their own tints.)
    assert "tr.clinch-s-bye td { background" not in CSS
    assert "tr.clinch-s-bub td { background" not in CSS
    assert "inset 4px 0 0 var(--warning)" in CSS


def test_clinch_rows_pinned_against_global_zebra():
    # Regression: the global zebra rule (tbody tr:nth-child(even)
    # paints var(--row)) sits later in dashboard.css and greyed every
    # even clinch row, the cut line row shifting the count. Clinch
    # rows are not a status encoding, so the component pins them to
    # the card surface with a selector that outranks the global rule
    # on specificity: .clinch-table plus :nth-child(even).
    assert ".clinch-table tbody tr:nth-child(even)" in CSS
    block = _section(CSS, ".clinch-table tbody tr,",
                     ".clinch-line {")
    assert "background: var(--card)" in block
    # The fix is scoped: the global zebra rule itself is untouched,
    # so every other table keeps its striping.
    assert "tbody tr:nth-child(even) {\n    background: var(--row);\n}" in CSS


def test_clinch_v2_component_styles():
    # Needs line, per path lines with an "or" hairline divider, and
    # result words as the most prominent token in a segment.
    assert ".clinch-needs" in CSS
    assert ".clinch-ordiv" in CSS
    assert ".clinch-path" in CSS
    assert ".clinch-res-win" in CSS
    assert ".clinch-res-loss" in CSS
    assert "color: var(--win)" in CSS
    assert "color: var(--loss)" in CSS


def test_shared_renderer_needs_line_and_points_segments():
    fn = _section(APP_JS, "function _renderClinchScenarios",
                  "const CLINCH_TROPHY_SVG")
    assert "_clinchNeedsHtml" in APP_JS
    assert "Needs: " in APP_JS
    # The honest fallback when the 1 seed cannot be settled on results.
    assert "runs through the tiebreaks" in APP_JS
    assert "A loss eliminates them." in APP_JS
    # Points conditions render: a margin on a head to head loss (only
    # "Lose" carries the result treatment) and a stay-ahead segment.
    assert "by less than" in fn or "by less than" in APP_JS
    assert "on points (up" in APP_JS
    assert "clinch-ordiv" in fn
    assert EM_DASH not in fn


# --- Shared component -------------------------------------------------------

def test_shared_renderer_uses_picture_row_system():
    fn = _section(APP_JS, "function _renderClinchScenarios",
                  "const CLINCH_TROPHY_SVG")
    assert "path-table clinch-table" in fn
    assert "pp-ctx" in fn
    assert "pp-legend" in fn
    assert "pp-cut" in fn
    assert "Playoff cut line" in fn
    assert "path-you-tag" in fn
    # Site status words.
    for word in ("Bye", "Clinched", "Bubble", "Out"):
        assert word in fn
    # Terse condition language and the seeding only / locked lines.
    assert "Clinches a berth" in fn
    assert "Clinches the bye" in fn
    assert "Clinches the 1 seed" in fn
    assert "Eliminated if" in fn
    assert "seeding only" in fn
    assert "The 1 seed is locked up" in fn
    # Already eliminated teams are a footer line, not rows.
    assert "Eliminated: " in fn
    assert EM_DASH not in fn


# --- Playoff Path sub tab ---------------------------------------------------

def test_path_panel_has_clinch_sub_tab():
    assert "{ key: 'clinch', label: 'Clinch Scenarios', html: clinchTabHtml }" in APP_JS
    fn = _section(APP_JS, "const clinchTabHtml", "const subTabs")
    assert "scen.clinch && scen.clinch.show" in fn
    assert "_renderClinchScenarios(scen.clinch, viewerRid, {})" in fn


# --- API --------------------------------------------------------------------

def test_api_ships_clinch_payload_from_the_engine():
    assert "compute_clinch_paths" in APP_PY
    assert '"clinch": clinch' in APP_PY
    assert '"eliminated_names"' in APP_PY


def test_api_passes_points_conditions_through():
    # Margin conditions on a self loss and stay-ahead points
    # conditions reach the client with names resolved.
    assert '"margin_below"' in APP_PY or "margin_below" in APP_PY
    assert '"kind": "points"' in APP_PY
    assert '"first_live"' in APP_PY


# --- Changelog ----------------------------------------------------------------

def test_changelog_entry_is_newest_and_clean():
    head = CHANGELOG_PY[:CHANGELOG_PY.index('"date": "2026-12-05"')]
    assert "Clinch Scenarios" in head
    assert '"/standings"' in head
    assert EM_DASH not in head
