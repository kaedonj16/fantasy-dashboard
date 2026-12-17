"""Header CSS regressions for League Health + Rookie Prospects.

Both pages rendered a stray 300px sky bar under the title: dashboard.css's
global ``h1::after`` (a centered accent bar for standalone hero titles)
leaks into any h1 that does not opt out. Both pages' action buttons also
use ``.btn`` classes that dashboard.css never defines, so they fell back
to UA button padding (1px 6px, ~22px tall) next to full-height inputs.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_rookies_title_suppresses_global_h1_bar_and_export_button_is_styled():
    from dashboard_services.pages.rookies_page import build_prospects_body

    body = build_prospects_body(False)
    # Title opt-out from the global centered h1::after bar.
    assert "#rookiesTitle::after { display: none; }" in body
    # Export (.btn btn-ghost btn-sm) gets real geometry scoped to the card:
    # dashboard.css defines none of those classes.
    assert "#prospectsCard .btn-ghost" in body
    assert "min-height: 32px" in body
    assert "background: transparent" in body


def test_rookies_mobile_controls_are_compact():
    """Phone controls regression (Kaedon's 2026-12-02 screenshot, then
    the 2026-12-16 compact rework on the Player Rankings template):
    the position pills rendered as 44px square tiles stranded left,
    the redundant class tag took a centered row of its own, and
    Class/Sort stacked label-over-select like form fields. The compact
    stack must keep: no tag row, position chips sharing ONE row with
    the Sort chip, the slim class line, and the 40px phone heights
    (44px only under the coarse-pointer floor)."""
    from dashboard_services.pages.rookies_page import build_prospects_body

    body = build_prospects_body(False)
    # The "2027 Class" pill is gone entirely (Kaedon, 2026-12-02):
    # no element, no CSS, no JS writes to it.
    assert "rkClassTag" not in body
    assert "rkActiveSettings" not in body
    assert "active-setting" not in body
    assert ".filter-sort { min-width: 0; flex-direction: row;" in body
    assert ".filter-positions .pos-pill { flex: 1 1 0; min-width: 0;" in body
    assert "#prospectsCard .card-header { flex-wrap: nowrap !important; }" in body
    assert ".filter-search input { height: 40px; }" in body
    # One chip row: position chips + the single Sort chip (Rankings
    # .pr-sort-chip geometry), and no All position chip.
    assert 'id="rkSortChip"' in body
    assert 'id="rkSortMenu"' in body
    # (The Class strength panel keeps its own All segment; the board's
    # position row must not.)
    assert 'onclick="rkTogglePos(\'ALL\')"' not in body
    assert 'pos-pill active' not in body
    assert ".rk-sort-chip { flex: none;" in body
    assert "min-height: 36px; padding: 6px 12px; " \
           "border-radius: var(--radius-pill);" in body
    # Slim line carries the class selector (a real select, CSD
    # enhanced) and the Featured / All toggle as text controls.
    assert 'class="rk-slim-line"' in body
    assert 'id="rkClass"' in body
    assert 'class="rk-slim-toggle view-pill active"' in body


def test_rookies_export_icon_uses_current_color():
    """Export moved to the count line (Rankings pattern) and its icon
    is an inline SVG in currentColor: the old download-solid.png is a
    black glyph and was invisible on the dark card (Kaedon,
    2026-12-16)."""
    from dashboard_services.pages.rookies_page import build_prospects_body

    body = build_prospects_body(False)
    assert "download-solid.png" not in body
    assert 'class="rk-count-row"' in body
    assert 'stroke="currentColor"' in body
    assert 'onclick="rkExportCSV()"' in body


def test_players_export_icon_uses_current_color():
    """Same fix as Prospects, on the Player Rankings count row: the
    download-solid.png glyph is solid black (no theme filter covers
    it), so it rendered black in light mode and invisible on the
    dark card. The icon is an inline SVG in currentColor instead."""
    from dashboard_services.pages.players_page import build_players_shell

    body = build_players_shell()
    assert "download-solid.png" not in body
    assert 'id="prCountRow"' in body
    assert 'stroke="currentColor"' in body
    assert 'onclick="prExportCSV()"' in body


def test_rookies_sort_chip_and_no_all_chip_js():
    """The Sort chip JS mirrors Rankings: rkPickSort closes the menu
    and sets the key, the hidden #rkSort select stays the sync target,
    the chip label syncs, and rkTogglePos treats an empty filter set
    as all positions (no All chip to toggle)."""
    js = _read("static/prospects.js")
    assert "function rkToggleSortMenu(force)" in js
    assert "function rkPickSort(key)" in js
    assert "function rkSyncSortChip()" in js
    assert "RK_SORT_LABELS" in js
    block = js.split("function rkTogglePos(pos)")[1].split("\n  }")[0]
    assert "p === 'ALL' ? rkPosFilters.size === 0" not in block
    assert "aria-pressed" in block


def test_prospect_modal_sticky_header_carries_a_close_button():
    """The hero close (.rc-actions) scrolls away with the modal
    content; the sticky mini header that slides in on scroll must
    carry its own close, in both modal builders (page + app.js
    fallback), and the compare view's top bar sticks for the same
    reason."""
    from dashboard_services.pages.rookies_page import build_prospects_body

    body = build_prospects_body(False) + "\n" + (Path(__file__).parent.parent / "static" / "prospects.js").read_text(encoding="utf-8")
    assert '<button class="rc-mini-close" onclick="rkCloseModal()"' in body
    app_js = _read("static/app.js")
    assert '<button class="rc-mini-close" onclick="rkCloseModal()"' in app_js
    # No tier title on the sticky bar in either builder (Kaedon,
    # 2026-12-03): grade number only, the band label lives in the
    # hero grade context.
    assert "MiniBand" not in body
    assert "MiniBand" not in app_js
    css = _read("static/dashboard.css")
    assert ".rc-mini-band" not in css
    assert ".rc-mini-close {" in css
    cmp_top = re.search(r"\.rc-cmp-top \{([^}]*)\}", css)
    assert cmp_top and "position: sticky" in cmp_top.group(1)


def test_league_health_title_left_aligned_without_global_h1_bar():
    src = _read("dashboard_services/pages/commissioner_page.py")
    # The content is left-aligned; the h1 must be too (the global h1 rule
    # centers it). The title now uses the shared .page-head-title class,
    # which carries the left-align + bar opt-out in dashboard.css.
    assert '<h1 class="page-head-title" style="margin-bottom:8px;">League Health</h1>' in src
    css = _read("static/dashboard.css")
    assert ".page-head-title::after { content: none; display: none; }" in css
    # Opt-out from the global centered h1::after sky bar, in the page's own
    # always-rendered style block.
    assert ".lh-wrap > h1::after {{ display:none; }}" in src


def test_league_health_invite_is_a_slim_row_and_copy_button_is_styled():
    src = _read("dashboard_services/pages/commissioner_page.py")
    # Direction A: the invite is a slim flex row at the bottom of the page,
    # not a headed card with a visible link input.
    assert 'id="lhLeagueInvite"' in src
    assert "#lhLeagueInvite {{ display:flex; align-items:center;" in src
    assert "lhInvitePath" not in src
    assert "data-invite-path=" in src
    # Copy button (.btn, undefined in dashboard.css) gets real geometry
    # instead of the 22px UA fallback.
    assert "#lhInviteCopy {{ padding:8px 14px; font-size:13px;" in src
