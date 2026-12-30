"""Hero strip stats must all fit inside the strip's existing width.

Kaedon's screenshot (2026-12-29): on the league hub hero strip for
"reg season warriors", the fourth stat (This week) was clipped off the
right edge ("THIS WEE!"). Cause: .os-hero-strip-stats was a horizontal
scroller (overflow-x: auto) whose cells were flex-shrink: 0, so each
cell took its content's full width -- the Record cell's long sub text
("2nd in Blacked - 3rd seed - through Week 14 - Final") alone ate
~244px -- and the row's total width overflowed the strip, whose own
overflow: hidden then cut the last stat.

The fix keeps the strip's outer width untouched: the stats row no
longer scrolls, the four cells share the available width equally and
can shrink (flex: 1 1 0 + min-width: 0), labels/values stay on one
line, and sub text wraps inside its own cell. Verified by measurement
(Playwright, real dashboard.css): at a 762px strip the stats row went
from scrollWidth 598 > clientWidth 528 with the 4th cell ending at
809px (outside) to scrollWidth == clientWidth with all four cells
inside; 640-1200px strips and the 390px phone grid also pass.
"""
from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CSS = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _base_rule(selector: str) -> str:
    """The first (un-media-queried) rule block for a selector."""
    m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", _CSS)
    assert m, f"no base rule for {selector}"
    return m.group(1)


def test_stats_row_never_scrolls_sideways():
    rule = _base_rule(".os-hero-strip-stats")
    assert "overflow-x: auto" not in rule, "hero stats row must not scroll"
    assert re.search(r"overflow:\s*hidden\s*;", rule), \
        "hero stats row must clip, not scroll, at the strip's fixed width"
    assert re.search(r"min-width:\s*0\s*;", rule), \
        "hero stats row must be allowed to shrink inside the strip"


def test_stat_cells_share_the_strip_width():
    rule = _base_rule(".os-hero-strip-stat")
    assert re.search(r"flex:\s*1 1 0\s*;", rule), \
        "each of the four stats must take an equal share of the strip"
    assert re.search(r"min-width:\s*0\s*;", rule), \
        "stat cells must shrink below their content width"
    assert "flex-shrink: 0" not in rule, \
        "flex-shrink: 0 is what pushed the fourth stat off the strip"


def test_labels_and_values_stay_on_one_line():
    for sel in (".os-hero-strip-stat .sl", ".os-hero-strip-stat .sv"):
        rule = _base_rule(sel)
        assert re.search(r"white-space:\s*nowrap\s*;", rule), \
            f"{sel} must not wrap mid-label/value"


def test_strip_still_renders_four_stats():
    src = (_ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
        encoding="utf-8")
    assert "_strip_stats[:4]" in src, "the strip renders exactly four stats"
