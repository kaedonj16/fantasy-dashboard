"""Uniform panel spacing on the league hub (.os-layout stacks).

Kaedon's screenshots (2026-12-16): the space between hub panels was
uneven - tight after Injury Watch, wide after the matchup, wider still
after Usage Risers/Fallers and Front Office. Cause: the phone stack's
flex gap (12px) was only part of the spacing; each panel family added
its own bottom margin on top (hero/matchup 16px, .os-card 18px, action
queue 4px, and 0 for a rail's :last-child, whose DOM parent is its rail
rather than the visual stack), so the visible gap depended on which
panels were neighbours. A dismissed Next Steps card also left its
zero-height queue in the flow, consuming both neighbouring gaps.

The fix makes the single 16px layout/column gap the only spacing:
panel bottom margins are zeroed inside .os-layout, every .os-layout
gap is 16px, and an empty action queue takes no slot. These guards
assert that contract statically, like the other dashboard CSS tests.
"""
from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CSS = _ROOT / "static" / "dashboard.css"


def _css() -> str:
    return _CSS.read_text(encoding="utf-8")


def test_columns_stack_with_the_single_gap():
    css = _css()
    m = re.search(
        r"\.os-left-col, \.os-main-col, \.os-right-col\s*\{[^}]*gap:\s*16px\s*;",
        css,
    )
    assert m, "hub columns must stack their panels with the 16px gap"


def test_panel_margins_zeroed_inside_os_layout():
    css = _css()
    m = re.search(
        r"\.os-layout \.os-card,\s*\.os-layout \.os-hero-card,[^}]*"
        r"\.os-layout \.weekly-rz-cta\s*\{\s*margin-bottom:\s*0\s*;",
        css,
    )
    assert m, "one rule must zero every hub panel family's bottom margin"
    for sel in (
        ".os-hero-strip",
        ".os-side-plain",
        ".os-matchup-preview",
        ".os-action-queue",
        ".os-sidebar-shell",
    ):
        assert f".os-layout {sel}" in m.group(0), f"reset misses {sel}"


def test_phone_stack_gap_matches_desktop_rhythm():
    css = _css()
    start = css.index("Mobile dashboard reorg")
    block = css[start:start + 1500]
    assert re.search(r"\.os-layout\s*\{\s*(?:/\*.*?\*/\s*)?gap:\s*16px\s*;", block, re.S), \
        "phone stack gap must be the same 16px as the columns/grid"
    assert "gap: 12px" not in block, "the old 12px phone gap must not return"


def test_empty_action_queue_takes_no_slot():
    css = _css()
    assert re.search(
        r"\.os-layout \.os-action-queue:empty,[^}]*\{\s*display:\s*none\s*;",
        css,
    ), "an empty/dismissed Next Steps queue must not consume flex gaps"
