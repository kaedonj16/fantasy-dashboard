"""Dynasty trade value chart: positional nav links (2027-01-01).

The chart page rendered its QB/RB/WR/TE buttons as in-page filters only
and never linked the crawlable /rankings/dynasty-qb|rb|wr|te pages,
orphaning four sitemap-listed pages from the highest-intent dynasty
surface. The chart now renders the same shared .rnk-pos-nav component
the rankings hub uses (one template, no variant), additively: the
in-page filter buttons and their script are unchanged.
"""
from __future__ import annotations

import re

from dashboard_services.pages.dynasty_pages import (
    build_dynasty_value_chart_body,
    build_rankings_hub_body,
)

_VALUE_TABLE = [
    {"name": "Player A", "position": "QB", "team": "KC", "age": 28,
     "value": 900, "sf_value": 950, "rank_change_7d": 1},
    {"name": "Player B", "position": "RB", "team": "SF", "age": 26,
     "value": 700, "sf_value": 690, "rank_change_7d": -2},
    {"name": "Player C", "position": "WR", "team": "CIN", "age": 25,
     "value": 500, "sf_value": 480, "rank_change_7d": 0},
    {"name": "Player D", "position": "TE", "team": "LV", "age": 24,
     "value": 300, "sf_value": 290, "rank_change_7d": 3},
]

_POSITIONS = ("qb", "rb", "wr", "te")


def _chart() -> str:
    return build_dynasty_value_chart_body(_VALUE_TABLE, as_of_date="January 2027")


def _nav_block(body: str) -> str:
    m = re.search(r'<div class="rnk-pos-nav">.*?</div>', body, re.S)
    assert m, "no .rnk-pos-nav block rendered"
    return m.group(0)


def test_chart_links_every_positional_rankings_page_once():
    nav = _nav_block(_chart())
    for pos in _POSITIONS:
        assert nav.count(f'href="/rankings/dynasty-{pos}?format=1qb"') == 1
    assert nav.count('href="/rankings/dynasty?format=1qb"') == 1  # All


def test_chart_nav_uses_the_shared_rankings_component_classes():
    nav = _nav_block(_chart())
    assert nav.count('class="rnk-nav-btn"') == 5
    # The chart is not itself a rankings page: nothing is marked current.
    assert "rnk-nav-btn-active" not in nav


def test_chart_inpage_position_filters_unchanged():
    body = _chart()
    for pos in ("All", "QB", "RB", "WR", "TE"):
        assert f'class="otc-day-filter dvt-pos-btn' in body
        assert f'data-pos="{pos}"' in body
    # The filter script still wires the buttons.
    assert 'querySelectorAll(".dvt-pos-btn")' in body


def test_hub_nav_still_marks_the_current_position_active():
    body = build_rankings_hub_body(
        _VALUE_TABLE, position="QB", format="sf", show_all=True,
        as_of_date="January 1, 2027",
    )
    nav = _nav_block(body)
    assert ('<a class="rnk-nav-btn rnk-nav-btn-active" '
            'href="/rankings/dynasty-qb?format=sf&show=all">QB</a>') in nav
    for pos in ("rb", "wr", "te"):
        assert f'href="/rankings/dynasty-{pos}?format=sf&show=all"' in nav
