"""Focused tests for the trade-database unified toolbar.

History: the 2026-10-22 rework replaced a flex:1 search card beside a
ragged filter column with ONE toolbar card (search row on top, hairline
divider, one row of labeled groups, Sort as a fourth group pinned
right).

The 2026-12-20 cleanup (approved mock) keeps that one-card structure
and tightens it: the two sides form one joined unit with a real swap
button centered on the divider, Format / League type / Trades within
all share ONE compact segmented template (.tdb-seg), and Sort moves
OUT of the panel onto the results-count line as a compact inline
control. All filter behavior (classes, data attrs, onclick handlers,
the tdbSort select) is unchanged.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE_SRC = (ROOT / "routes" / "trade_bp.py").read_text(encoding="utf-8")


def _rule(selector: str) -> str:
    m = re.search(re.escape(selector) + r"\s*\{\{(.*?)\}\}", PAGE_SRC, re.S)
    assert m, f"no inline CSS rule found for {selector}"
    return m.group(1)


def test_toolbar_is_one_card():
    rule = _rule(".tdb-toolbar")
    assert "display: block" in rule
    assert "background: var(--card)" in rule
    assert "border: 1px solid var(--border)" in rule
    assert "border-radius: 14px" in rule


def test_search_row_carries_no_card_chrome_of_its_own():
    rule = _rule(".tdb-sides-row.tdb-search-card")
    assert "border: none" in rule
    assert "padding: 0" in rule


def test_old_filter_column_is_gone():
    assert "tdb-filter-col" not in PAGE_SRC
    assert "tdb-sort-label" not in PAGE_SRC
    # The sort group no longer lives inside the filter panel.
    assert "tdb-fgroup-sort" not in PAGE_SRC
    assert "tdb-sort-wrap" not in PAGE_SRC


def test_filter_row_is_labeled_groups_with_hairline_divider():
    rule = _rule(".tdb-filter-row")
    assert "display: flex" in rule
    assert "border-top: 1px solid" in rule
    assert "align-items: flex-end" in rule
    for label in ("Format", "League type", "Trades within"):
        assert f">{label}<" in PAGE_SRC


def test_sort_lives_on_the_results_line():
    # Sort is a compact labeled control on the results-count line,
    # after the summary and before the trade grid.
    assert '<div class="tdb-results-line">' in PAGE_SRC
    assert '<label class="tdb-fgroup-label" for="tdbSort">Sort</label>' in PAGE_SRC
    line_rule = _rule(".tdb-results-line")
    assert "display: flex" in line_rule
    sort_rule = _rule(".tdb-sort-inline")
    assert "margin-left: auto" in sort_rule
    assert PAGE_SRC.index('id="tdbSummary"') < PAGE_SRC.index('id="tdbSort"')
    assert PAGE_SRC.index('id="tdbSort"') < PAGE_SRC.index('id="tdbList"')


def test_filter_behavior_is_unchanged():
    # Same chip classes, data attrs and handlers as before the rework.
    for val in ("all", "1qb", "sf"):
        assert f'data-lt="{val}"' in PAGE_SRC
        assert f"tdbFilter('{val}')" in PAGE_SRC
    for val in ("all", "dynasty", "redraft", "keeper"):
        assert f'data-lf="{val}"' in PAGE_SRC
        assert f"tdbFormatFilter('{val}')" in PAGE_SRC
    for val in ("all", "7d", "30d", "90d"):
        assert f'data-tr="{val}"' in PAGE_SRC
        assert f"tdbRangeFilter('{val}')" in PAGE_SRC
    assert 'id="tdbSort"' in PAGE_SRC
    assert 'onchange="tdbSortChange(this.value)"' in PAGE_SRC


def test_phone_stacks_groups_full_width():
    # The toolbar's phone block is the max-600 block that restyles
    # .tdb-toolbar (a separate one-liner block handles the card list).
    start = PAGE_SRC.find("@media(max-width: 600px) {{\n        .tdb-toolbar")
    assert start != -1, "toolbar phone media block not found"
    block = PAGE_SRC[start:start + 2400]
    assert ".tdb-fgroup {{ width: 100%; }}" in block
    # Segmented groups go full width and their buttons share the row.
    assert ".tdb-seg {{ width: 100%;" in block
    assert ".tdb-seg > button {{ flex: 1;" in block
    # The stacked sides stay joined: the swap wrapper overlaps the seam
    # and the button rotates to the vertical swap direction.
    assert ".tdb-sep-wrap {{ flex-direction: row; align-self: center; width: auto; height: 36px; margin: -28px auto; }}" in block
    assert ".tdb-side-sep {{ transform: rotate(90deg);" in block
