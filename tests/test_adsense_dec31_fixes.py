"""AdSense Dec 31 fixes (2026-12-24): the below-the-table content depth
pass that answers the Dec 24 "Low value content" rejection.

Pins:
- ROS below-table editorial is per-position unique (was verbatim
  identical on all seven ROS pages).
- /prospects SEO section carries the full grade method (bands,
  capital-free future outlook, FAQ), not a bare table explainer.
- /metrics carries a server-rendered SEO section: explainer prose
  always, and a real leaderboard snapshot table when rows exist
  (never an empty rendered table).
- /contact prints a plain mailto address in the body copy.
- Guide pages byline the named founder (hoodiekj) and carry an
  author block.
- The Dec 24 guides exist at long-form depth and the three revised
  Oct 2 guides carry their honest 2026-12-24 updated date.
"""

import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _words(html_text: str) -> int:
    text = re.sub(r"<[^>]+>", " ", html_text)
    return len(text.split())


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


# ── ROS editorial de-duplication ────────────────────────────────────────────

def test_ros_how_to_use_is_unique_per_position():
    from dashboard_services.pages.dynasty_pages import _ros_how_to_use_html

    positions = [None, "QB", "RB", "WR", "TE", "DEF", "K"]
    blocks = [_ros_how_to_use_html("Weeks 16 to 17", p) for p in positions]
    # Every page gets a materially different block, at real depth.
    assert len(set(blocks)) == len(positions)
    for block in blocks:
        assert _words(block) >= 400, "ROS editorial thinned out"
        assert "—" not in block
        assert "{span}" not in block
        assert "Weeks 16 to 17" in block


def test_ros_bodies_carry_position_editorial():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload = {"players": {}, "window": {"start_week": 16, "end_week": 17},
               "updated": "December 24, 2026"}
    qb = build_ros_rankings_body(payload, [], position="QB")
    rb = build_ros_rankings_body(payload, [], position="RB")
    assert "Rushing is the tiebreaker" in qb
    assert "Running back rest-of-season value is a volume bet" in rb
    assert "Rushing is the tiebreaker" not in rb


# ── Prospects method section ────────────────────────────────────────────────

def test_prospects_seo_section_carries_full_method():
    from dashboard_services.pages.rookies_page import prospects_seo_section

    section = prospects_seo_section(2027)
    assert _words(section) >= 400
    for band in ("Elite", "Great", "Good", "Average", "Day 3"):
        assert band in section
    assert "future outlook" in section
    assert "draft capital" in section.lower()
    assert "—" not in section


def test_prospects_page_renders_method_section(offline_client):
    html = _html(offline_client, "/prospects")
    assert "How the" in html and "prospect rankings work" in html
    assert "Prospect grades FAQ" in html


# ── Metrics SSR section ─────────────────────────────────────────────────────

def test_metrics_seo_section_renders_rows_and_prose():
    from dashboard_services.pages.advanced_metrics_page import (
        build_metrics_seo_section)

    rows = [{"name": "Fixture Back", "position": "RB", "team": "BUF",
             "games": 12, "value": 21.5, "season": 2026}]
    section = build_metrics_seo_section(rows, 2026)
    assert "Fixture Back" in section
    assert "21.50" in section
    assert _words(section) >= 350
    assert "—" not in section


def test_metrics_seo_section_never_renders_an_empty_table():
    from dashboard_services.pages.advanced_metrics_page import (
        build_metrics_seo_section)

    section = build_metrics_seo_section([], None)
    assert "am-ssr-table" not in section
    assert "What these advanced metrics mean" in section


def test_metrics_page_serves_ssr_section(offline_client):
    html = _html(offline_client, "/metrics")
    assert "What these advanced metrics mean" in html


# ── Contact + byline ────────────────────────────────────────────────────────

def test_contact_body_prints_plain_mailto(offline_client):
    html = _html(offline_client, "/contact")
    assert 'write to us at' in html
    assert '<a href="mailto:admin@brfantasy.com">admin@brfantasy.com</a>' in html


def test_guide_byline_names_founder_and_author_block(offline_client):
    html = _html(offline_client, "/guides/dynasty-offseason-calendar")
    assert "founder of BR Fantasy" in html
    assert "About the author" in html
    assert "hoodiekj" in html


# ── New + revised guides ────────────────────────────────────────────────────

def test_new_guides_are_long_form():
    from routes.guides_content import GUIDES, guide_word_count

    for slug in ("dynasty-offseason-calendar", "selling-aging-veterans",
                 "rookie-pick-values-offseason"):
        guide = GUIDES[slug]
        assert guide["published"] == "2026-12-24"
        assert guide["updated"] == "2026-12-24"
        assert guide_word_count(guide["body"]) >= 900
        assert guide["body"].count('<h2 class="static-section-title">') >= 5
        assert "highlight-box" in guide["body"]
        assert "—" not in guide["body"]


def test_revised_guides_carry_honest_update_date():
    from routes.guides_content import GUIDES

    for slug in ("buy-low-sell-high", "positional-aging-curves",
                 "dynasty-rebuild-strategy"):
        assert GUIDES[slug]["updated"] == "2026-12-24", slug


def test_new_guides_render(offline_client):
    for slug in ("dynasty-offseason-calendar", "selling-aging-veterans",
                 "rookie-pick-values-offseason"):
        html = _html(offline_client, f"/guides/{slug}")
        assert "In this guide" in html
