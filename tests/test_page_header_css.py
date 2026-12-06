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
    """Phone controls regression (Kaedon's 2026-12-02 screenshot): the
    position pills rendered as 44px square tiles stranded left, the
    redundant class tag took a centered row of its own, Class/Sort
    stacked label-over-select like form fields, and Export wrapped
    under the subtitle. The page-local mobile rules must keep: pills
    as one even segmented row, no tag row, inline select labels, and
    Export pinned to the title row."""
    from dashboard_services.pages.rookies_page import build_prospects_body

    body = build_prospects_body(False)
    # The "2027 Class" pill is gone entirely (Kaedon, 2026-12-02):
    # no element, no CSS, no JS writes to it.
    assert "rkClassTag" not in body
    assert "rkActiveSettings" not in body
    assert "active-setting" not in body
    assert ".filter-sort { min-width: 0; flex-direction: row;" in body
    assert "#prospectsCard .filter-sort .csd-wrap { flex: 1; min-width: 0; }" in body
    assert ".filter-positions .pos-pill { flex: 1 1 0; min-width: 0;" in body
    assert "#prospectsCard .card-header { flex-wrap: nowrap !important; }" in body
    assert ".filter-search input { height: 44px; }" in body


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
