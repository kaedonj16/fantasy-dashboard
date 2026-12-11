"""Pins for the landing background contract after the professionalism pass.

The fixed full-page animated graph is gone (Kaedon, 2026-12-11): no
.ld-bg layer, no draw/bar keyframes, no SMIL pulse in the markup, and no
graph-paper grid on the body in light mode. The graph survives as ONE
static signature: a faint sky line painted by .ld-hero-card::after,
confined to the hero card's bottom edge. .home-page keeps its stacking
context and page padding (bottom now the 26px section rhythm).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LITE = (ROOT / "static" / "landing_lite.css").read_text(encoding="utf-8")
DASH = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")


def test_home_page_frame_kept_with_26px_bottom_padding():
    for css in (LITE, DASH):
        assert re.search(
            r"\.home-page \{ display: block; max-width: 1180px;"
            r" padding: 28px 20px 26px; position: relative; z-index: 0; \}", css)


def test_no_fixed_animated_background_graph():
    for css in (LITE, DASH):
        assert ".ld-bg {" not in css
        assert "@keyframes ldDraw" not in css
        assert "@keyframes ldBar" not in css
        assert ".ld-pulse" not in css
    assert "_LANDING_BG_SVG" not in APP_PY
    assert "animateMotion" not in APP_PY
    assert "landing_bg_svg" not in APP_PY


def test_no_graph_paper_body_grid():
    for css in (LITE, DASH):
        assert "background-size: 56px 56px" not in css
        assert not re.search(
            r"body:has\(\.home-page\) \{\s*background-image: linear-gradient\(#eef2f6",
            css)


def test_hero_static_graph_signature():
    """The one creative signature: a static sky graph line confined to
    the hero card, faded at its left edge, with the card's content
    layered above it. No animation may ride on it."""
    for css in (LITE, DASH):
        assert ".ld-hero-card::after" in css
        after = css[css.index(".ld-hero-card::after"):]
        after = after[:after.index("}")]
        assert "stroke='%230284c7'" in after
        assert "mask-image: linear-gradient(to right, transparent, #000 32%)" in after
        assert "animation" not in after
        assert ".ld-hero-card > * { position: relative; z-index: 1; }" in css


def test_publisher_card_unchanged():
    for css in (LITE, DASH):
        inner = re.search(r"\.home-publisher-inner \{([^}]*)\}", css)
        assert inner and "background: var(--card);" in inner.group(1)
        assert inner and "border: 1px solid var(--border);" in inner.group(1)
        assert inner and "border-radius: 20px;" in inner.group(1)
