"""Tests for the mobile report-card treatment in the prospect modal.

Kaedon approved the settled mobile mock ("good, build it", 2026-11-24):
de-crowded single-column phone layout, a Grade Breakdown section
(component percentiles with a generated soft-spot line), a strict
Season Lines phone grid (Dom column, YoY delta), and a sticky
mini-header that appears once the hero scrolls out of the modal's
own scroll container. These tests pin the shipped page structure;
behavior is verified by the Playwright QA harness.

Synthetic data only; no DB needed.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_services.pages.rookies_page import build_prospects_body


def _html():
    # Body + the externalized prospects bundle (static/prospects.js,
    # Batch 1 shell diet): the modal markup asserted on here is
    # JS-rendered, so it lives in the bundle now, not the document.
    from pathlib import Path as _P
    _js = (_P(__file__).parent.parent / "static" / "prospects.js").read_text(encoding="utf-8")
    return build_prospects_body(False) + "\n" + _js


class TestGradeBreakdown:
    def test_section_and_renderer_present(self):
        html = _html()
        assert 'id="rkRcGradeSection"' in html
        assert 'id="rkRcGradeBreakdown"' in html
        assert "Grade Breakdown" in html
        assert "function rkRcRenderGrade" in html

    def test_grade_section_precedes_production(self):
        # Same relative position in both layouts: the Grade Breakdown
        # section comes before Production by Year in the main column.
        html = _html()
        assert html.index("rkRcGradeSection") < html.index("Production by Year")

    def test_soft_spot_line_is_gone(self):
        # The Becker display fix deleted the generated soft-spot
        # read line: it was built from percentiles the modal no
        # longer shows, and it produced false reads.
        html = _html()
        assert "is the soft spot" not in html
        assert "every other component" not in html

    def test_side_note_names_the_pool(self):
        # The breakdown shows component scores now, and the side
        # note says so.
        html = _html()
        assert "Component scores" in html

    def test_components_are_the_payload_percentiles(self):
        html = _html()
        for key in ("production", "efficiency", "breakout", "competition"):
            assert "key: '" + key + "'" in html


class TestMobileStructure:
    def test_no_in_season_pill(self):
        # Kaedon's rule (2026-11-28): no pill or badge labels a season
        # as in-season or in progress anywhere on the display.
        html = _html()
        assert 'id="rkRcInSeason"' not in html
        assert "rc-inseason-pill" not in html

    def test_class_standing_is_a_rail_sibling(self):
        # The rail panels reorder independently of the comparables
        # on phones, so they sit beside the comps section in the
        # rail, not inside it. Rail order (2026-12-11): the Market
        # panel first, Class Standing below it, comps last.
        html = _html()
        market = html.index('id="rkRcMarket"')
        standing = html.index('id="rkRcStanding"')
        comps = html.index('id="rkRcComps"')
        assert market < standing < comps

    def test_phone_section_order_classes(self):
        html = _html()
        for cls in ("rc-sec-grade", "rc-sec-prod", "rc-sec-season",
                    "rc-sec-metrics", "rc-sec-notes", "rc-comps-section"):
            assert cls in html

    def test_season_grid_builder_and_dom_source(self):
        html = _html()
        assert "function rkRcSeasonGrid" in html
        assert "rc-season-grid" in html
        assert "advanced_seasons" in html
        assert "function rkRcRateDelta" in html

    def test_metric_percentile_word_span(self):
        # The word "percentile" rides in a span the phone layout
        # hides, leaving the compact "97th" label at the bar's end.
        html = _html()
        assert "rc-mpct-word" in html


class TestStickyMiniHeader:
    def test_mini_markup_present(self):
        html = _html()
        assert 'id="rkRcMini"' in html
        assert 'id="rkRcMiniGrade"' in html
        # No tier title on the sticky bar (Kaedon, 2026-12-03): the
        # band label ("Great Prospect") stays in the hero grade
        # context only, never mirrored into the mini header.
        assert 'id="rkRcMiniBand"' not in html
        assert "rc-mini-band" not in html
        assert "rc-mini-initials" in html

    def test_observer_watches_hero_in_scroll_container(self):
        html = _html()
        assert "function rkRcSetupMini" in html
        assert "IntersectionObserver" in html
        assert "root: content" in html
        assert "rkModalContent" in html

    def test_reduced_motion_disables_the_slide(self):
        # The report-card styles moved to the shared dashboard.css
        # (the app.js fallback modal renders the same card), so the
        # reduced-motion rule is pinned there now.
        import os
        css_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static", "dashboard.css")
        with open(css_path) as f:
            css = f.read()
        assert "prefers-reduced-motion" in css
        assert ".rc-mini" in css
