"""Tests for the fallback prospect modal's parity with the report card.

The prospects page renders its report card with the rkRc* functions in
rookies_page.py. Every other page reaches the modal through
openProspectModal in static/app.js, which renders the same report card
(the rcfRc* port) from the player endpoint's merged payload. The
report-card styles are shared from static/dashboard.css (they used to
live in the prospects page's own <style> block, which no other page
could see). These tests pin that arrangement; rendering behavior is
verified by the Playwright QA harness.

Synthetic data only; no DB needed.
"""

import os
import sys

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()

def _page_source():
    """The prospects page renderer as shipped: the body builder's
    markup (rookies_page.py) plus the externalized rk* bundle
    (static/prospects.js, Batch 1 shell diet)."""
    return (_read("dashboard_services/pages/rookies_page.py")
            + "\n" + _read("static/prospects.js"))



def _fallback_region(app_js):
    start = app_js.index("Prospect report card modal (shared)")
    end = app_js.index("// closePlayerModal lives in static/player_modal.js")
    return app_js[start:end]


class TestSharedStyles:
    def test_report_card_css_lives_in_dashboard_css(self):
        css = _read("static/dashboard.css")
        assert ".rc-hero {" in css
        assert ".rc-arch-ev" in css
        assert ".rc-season-grid" in css
        # The shared block must sit before the merged icons.css block,
        # which the merge script owns.
        assert css.index(".rc-hero {") < css.index("MERGED: icons.css")

    def test_page_no_longer_embeds_the_modal_css(self):
        from dashboard_services.pages.rookies_page import build_prospects_body

        html = build_prospects_body(False) + "\n" + _read("static/prospects.js")
        assert ".rc-hero {" not in html
        # The page's own renderers and structure are untouched.
        assert "function rkRcRenderGrade" in html
        assert 'id="rkRcGradeSection"' in html
        assert "function rkOpenModal" in html


class TestFallbackPort:
    def test_open_prospect_modal_renders_the_report_card(self):
        app_js = _read("static/app.js")
        region = _fallback_region(app_js)
        assert "function openProspectModal" in region
        assert "function rcfOpenReportCard" in region
        assert "/api/prospects/player/" in region
        for fn in ("rcfRcRenderArch", "rcfRcRenderGrade", "rcfRcRenderChart",
                   "rcfRcRenderSeasonTable", "rcfRcRenderMetrics",
                   "rcfRcRenderNotes", "rcfRcRenderComps", "rcfRcSetupMini"):
            assert "function " + fn in region, fn

    def test_old_fallback_design_is_gone(self):
        app_js = _read("static/app.js")
        assert "rkModalStyles" not in app_js
        region = _fallback_region(app_js)
        assert "rk-comp-row" not in region
        assert "Draft Cap." not in region
        # Kaedon's colors only: no amber anywhere in the port.
        assert "#f59e0b" not in region

    def test_shell_matches_the_page_shell(self):
        region = _fallback_region(_read("static/app.js"))
        assert "max-width:1080px" in region
        assert "function createRkModalIfMissing" in region


class TestHeadshotAndMobileGradeRoleRow:
    """White compact header modeled on the player modal: the headshot
    is a bare cutout in the header, grade and role share one bar
    under it, confidence sits in the Grade Breakdown section, and
    no In-Season or In Progress pill renders anywhere."""

    def test_headshot_is_a_bare_cutout(self):
        css = _read("static/dashboard.css")
        assert ".rc-headshot { width: 176px;" in css
        assert "object-fit: cover; object-position: 50% 0; background: transparent;" in css
        assert "border-bottom: 4px solid #38bdf8" not in css

    def test_white_header_and_grade_role_bar(self):
        css = _read("static/dashboard.css")
        assert ".rc-hero { background: var(--card);" in css
        # Calm structure: the header is identity only; the grade and
        # the projected role share one connected bar under it.
        assert ".rc-topbar { display: grid;" in css
        assert 'class="rc-hero-right"' not in css
        # The modal name is scoped: an unscoped .rc-name (recap rows)
        # already exists and must not be restyled.
        assert "#rkModalContent .rc-name {" in css
        page = _page_source()
        region = _fallback_region(_read("static/app.js"))
        for src in (page, region):
            assert 'class="rc-topbar"' in src
            assert 'class="rc-hero-right"' not in src
            assert 'class="rc-strip"' not in src

    def test_both_renderers_wrap_hero_and_arch(self):
        page = _page_source()
        region = _fallback_region(_read("static/app.js"))
        assert 'class="rc-headwrap"' in page
        assert 'class="rc-headwrap"' in region
        # The sticky mini sits before the wrap in both, so it can stick
        # for the modal's whole scroll.
        assert page.index('id="rkRcMini"') < page.index('class="rc-headwrap"')
        assert region.index('id="rcfRcMini"') < region.index('class="rc-headwrap"')
        for src in (page, region):
            assert 'class="rc-name"' in src

    def test_compare_view_exists_in_both_renderers(self):
        page = _page_source()
        region = _fallback_region(_read("static/app.js"))
        css = _read("static/dashboard.css")
        for src in (page, region):
            assert 'data-rk-compare="1"' in src
            assert "Compare Prospects" in src
            assert "Scouting Notes" in src
        for fn in ("rkCmpOpen", "rkCmpRender", "rkCmpPick", "rkCmpNoteCol"):
            assert "function " + fn in page, fn
        for fn in ("rcfCmpOpen", "rcfCmpRender", "rcfCmpPick", "rcfCmpNoteCol"):
            assert "function " + fn in region, fn
        assert 'id="rkCompareView"' in page
        assert 'id="rcfCompareView"' in region
        # Shared compare styles live with the rest of the report card.
        for cls in (".rc-cmp-face", ".rc-cmp2-row", ".rc-cmp3-row",
                    ".rc-cmp-notes", ".rc-cmp-note-list"):
            assert cls in css, cls

    def test_no_in_season_or_in_progress_pills(self):
        page = _read("dashboard_services/pages/rookies_page.py")
        region = _fallback_region(_read("static/app.js"))
        css = _read("static/dashboard.css")
        for src in (page, region, css):
            assert "rc-inseason-pill" not in src
            assert "rc-livepill" not in src
            assert "rc-inprog" not in src
        assert "rkSeasonTag" not in page
        assert ">In-Season<" not in page
        assert ">In Progress<" not in page
        assert ">In Progress<" not in region


class TestNameBlockSitsBelowHeaderActions:
    """The header actions (Compare / star / close) are absolutely
    positioned at the top right of the modal. The name + meta block
    used to be vertically centered beside the headshot, which put the
    name line at the buttons' height and let a long name slide under
    them (Jeremiah Smith lost his surname on phones). The block is
    bottom-anchored instead, so the name line sits below the buttons
    row; the phone hero band is tall enough that even the shortest
    header (initials tile, square cutout) keeps it there."""

    def test_nameblock_is_bottom_anchored_not_centered(self):
        import re

        css = _read("static/dashboard.css")
        assert (".rc-nameblock { min-width: 0; flex: 1; "
                "align-self: flex-end;") in css
        blocks = re.findall(r"\.rc-nameblock \{([^}]*)\}", css)
        assert blocks, "no .rc-nameblock rules found"
        # No breakpoint rule may re-center the block.
        assert all("align-self: center" not in b for b in blocks)

    def test_phone_hero_band_clears_the_actions_row(self):
        css = _read("static/dashboard.css")
        # In the <=1024px block the hero keeps a 120px floor so the
        # bottom-anchored name line clears the 44px actions row even
        # when no tall headshot stretches the band.
        assert ".rc-hero { min-height: 120px; }" in css

    def test_both_renderers_emit_the_nameblock(self):
        page = _page_source()
        region = _fallback_region(_read("static/app.js"))
        for src in (page, region):
            assert 'class="rc-nameblock"' in src
            assert src.index('class="rc-nameblock"') < src.index(
                'class="rc-name"')
