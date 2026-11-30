"""Rank medal chips: rank_mark() output classes and the shared CSS treatment.

Every rank is a uniform 24px square chip. 1/2/3 carry the gold/silver/bronze
medal gradients borrowed from .dyn-rank; 4+ keep the plain bordered chip at
the same size. These tests pin both the helper output and the CSS values so
the treatment cannot drift back to bare numerals for the podium.
"""
from __future__ import annotations

import re
from pathlib import Path

from dashboard_services.rank_medals import rank_mark

CSS = (Path(__file__).resolve().parent.parent / "static" / "dashboard.css").read_text(
    encoding="utf-8")


def _rule(selector: str) -> str:
    # Anchored at line start so scoped overrides (long selectors ending in
    # the same class) are not mistaken for the base rule.
    m = re.search(r"(?m)^" + re.escape(selector) + r" \{([^}]*)\}", CSS)
    assert m, f"{selector} rule missing"
    return m.group(1)


def test_rank_mark_podium_classes():
    assert 'class="rank rank-first">1<' in rank_mark(1, wrap=False)
    assert 'class="rank rank-second">2<' in rank_mark(2, wrap=False)
    assert 'class="rank rank-third">3<' in rank_mark(3, wrap=False)


def test_rank_mark_plain_for_four_plus_and_fallback():
    assert 'class="rank-plain">4<' in rank_mark(4, wrap=False)
    assert 'class="rank-plain">12<' in rank_mark(12, wrap=False)
    assert 'class="rank-plain">–<' in rank_mark("–", wrap=False)


def test_rank_chip_is_uniform_24px_square():
    base = _rule(".rank")
    assert "width: 24px" in base
    assert "height: 24px" in base
    assert "border-radius: var(--radius-sm)" in base
    plain = _rule(".rank-plain")
    assert "width: 24px" in plain
    assert "height: 24px" in plain
    assert "border: 1px solid var(--border)" in plain
    assert "background: var(--card)" in plain


def test_medal_gradients_match_dyn_rank_values():
    first = _rule(".rank-first")
    assert "linear-gradient(135deg, #fcd34d, #f59e0b)" in first
    assert "color: #3f2d03" in first
    second = _rule(".rank-second")
    assert "linear-gradient(135deg, #eef2f7, #a9b6c7)" in second
    assert "color: #27303d" in second
    third = _rule(".rank-third")
    assert "linear-gradient(135deg, #eabb92, #c2803f)" in third
    assert "color: #3a2408" in third
    # The podium rules must not fall back to bare-numeral text colors.
    for rule in (first, second, third):
        assert "background:" in rule


def test_standings_override_does_not_mute_medals():
    m = re.search(
        r"@media \(min-width: 769px\)\s*\{\s*"
        r'\.standings-table\[data-page="standings"\] \.rank-first',
        CSS)
    assert m, "desktop standings rank override missing"
    block = CSS[m.start():m.start() + 900]
    assert "width: 24px" in block
    assert "background: transparent" not in block
