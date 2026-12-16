"""Desktop top-nav spacing tightening (Kaedon-approved mock, 2026-12-16).

The desktop bar read too spread out: pill labels sat 36px apart
(14px pill padding on both sides + an 8px container gap) and the utility
icon cluster (search / watchlist / bell / gear) sat 12px apart on 36px
buttons, with a 20px grid gap between the last pill and the search icon.

After: pill padding 6px 8px + container gap 2px (18px between labels),
utility buttons 32px with a 2px utility-bar gap, and a 6px top-nav grid
gap (the center column is right-aligned, so that gap is the visible
space between the last pill and the search icon).

Mobile keeps its own overrides (<=768px / <=1280px blocks set their own
pill padding, container gap and 32px utility buttons); this test pins
the BASE (desktop) rules only.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Strip comments first: several nav comments quote braces (e.g. the
# `button { margin-top: 4px }` note inside .nav-pill), which would
# otherwise end a naive first-`}` block split early.
CSS = re.sub(r"/\*.*?\*/", "", (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8"), flags=re.S)


def _base_block(selector: str) -> str:
    """First `selector { ... }` block in the file (the base rule)."""
    start = CSS.index(f"\n{selector} {{")
    return CSS[start:CSS.index("}", start)]


def test_nav_pill_padding_tightened():
    block = _base_block(".nav-pill")
    assert "padding: 6px 8px" in block
    assert "padding: 6px 14px" not in block
    # Pill height is unchanged: only the horizontal padding shrank.
    assert "min-height: 36px" in block


def test_pills_container_gap_tightened():
    block = _base_block(".nav-pills-container")
    assert "gap: 2px" in block


def test_top_nav_grid_gap_is_the_pill_to_icons_gap():
    block = _base_block(".top-nav")
    assert "grid-template-columns: auto 1fr auto" in block
    assert "gap: 6px" in block


def test_utility_cluster_tightened():
    bar = _base_block(".nav-utility-bar")
    assert "gap: 2px" in bar
    btn = _base_block(".utility-icon-btn")
    assert "width: 32px" in btn
    assert "height: 32px" in btn


def test_mobile_overrides_untouched():
    # The <=1280px br-mnav collapse keeps its own stacked-menu gap, and
    # the <=768px block already sized utility buttons at 32px.
    collapse = CSS.index("@media (max-width: 1280px)")
    mid = CSS[collapse:CSS.index(".nav-pills-container.nav-open", collapse)]
    assert "gap: 4px" in mid
    mobile = CSS.index(".utility-icon-btn {", CSS.index("@media (max-width: 768px)"))
    block = CSS[mobile:CSS.index("}", mobile)]
    assert "width: 32px" in block
