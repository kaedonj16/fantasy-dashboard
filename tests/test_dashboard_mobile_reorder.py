"""Mobile dashboard stack order (approved mock: mobile-dashboard-layout).

Phone-only (<=768px): the flattened .os-layout stack runs hero, Jump
to bar, ScoreZone alert banner (both always above the recap cards,
Kaedon 2026-12-31), Your Recap (the matchup card in its recap state),
Season in Review (moved near the top on mobile only, right under Your
Recap), Next Steps, Injury Watch, Usage Movers,
Front Office, Standings, League Activity, League Awards. The order lives in the CSS
`order` values of the mobile reorg block. Usage Movers is ONE merged card
(Risers section + Fallers section inside it, approved 2026-12-18) that
renders the same on desktop and mobile: there is no separate Fallers
card and no rule hiding it outside the phone breakpoint. These guards
assert the contract statically, like the other dashboard placement tests.
"""
from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PAGE = _ROOT / "dashboard_services" / "pages" / "dashboard_page.py"
_CSS = _ROOT / "static" / "dashboard.css"


def _page() -> str:
    return _PAGE.read_text(encoding="utf-8")


def _css() -> str:
    return _CSS.read_text(encoding="utf-8")


def _mobile_reorg_block(css: str) -> str:
    start = css.index("Mobile dashboard reorg")
    end = css.index("MERGED: icons.css", start)
    return css[start:end]


def _order(block: str, selector: str) -> int:
    m = re.search(
        r"\.os-layout \." + re.escape(selector) + r"\s*\{\s*order:\s*(\d+)\s*;",
        block,
    )
    assert m, f"no mobile order rule for .{selector}"
    return int(m.group(1))


def test_merged_usage_movers_card_renders_once_in_main_column():
    src = _page()
    # No separate fallers render anywhere: the merged card is the only
    # usage-movers surface, and it sits in the main column.
    assert "usage_fallers_html" not in src
    assert src.count("{usage_movers_html}") == 1
    main = src[src.index('class="os-main-col"'):src.index('class="os-right-col')]
    assert "{usage_movers_html}" in main


def test_no_fallers_card_is_hidden_on_desktop():
    css = _css()
    # The old mobile-only Fallers card (and its display:none base rule)
    # is gone: the merged card shows on desktop and mobile alike.
    assert "usage-fallers-card" not in css
    assert not re.search(
        r"\.usage-movers-card\s*\{\s*display:\s*none", css
    ), "merged Usage movers card must not be hidden at any width"


def test_left_rail_restored_in_phone_stack():
    # The <=1280px jump-tab block hides a non-tab-panel left rail with no
    # active tab child; the in-season hub stacks sections instead of
    # tabbing, so the phone reorg block must restore the rail (offseason's
    # tab-panel rail stays untouched) or Front Office/Standings vanish.
    block = _mobile_reorg_block(_css())
    assert re.search(
        r"\.os-layout > \.os-left-col:not\(\.os-tab-panel\)\s*\{"
        r"\s*display:\s*contents\s*!important\s*;",
        block,
    ), "mobile reorg block must restore the in-season left rail on phones"


def test_mobile_stack_order():
    css = _css()
    anchor = css.index("Approved mobile flow")
    block = css[anchor:anchor + 2500]
    expected = [
        "os-hero-strip",       # hero stays on top
        "dash-jump-nav",       # Jump to bar: always above the recap cards
        "weekly-rz-cta",       # ScoreZone alert banner: always above them too
        "os-matchup-preview",  # Your Recap / Your Matchup, above the review
        "cc-sr-card",          # Season in Review right under Your Recap (2026-12-31)
        "os-action-queue",     # Next Steps
        "cc-inj-card",         # Injury Watch
        "usage-movers-card",   # Usage Movers (Risers + Fallers, one card)
        "cc-fo-card",          # Front Office
        "cc-st-card",          # Standings
        "cc-act-card",         # League Activity
        "cc-aw-card",          # League Awards
    ]
    orders = [_order(block, sel) for sel in expected]
    assert orders == sorted(orders), f"mobile stack order wrong: {orders}"
    # No ties in the top run: Jump (2) and the alert banner (3) sit
    # above Your Recap (4) and Season in Review (5), always (Kaedon,
    # 2026-12-31). Every value in the stack is distinct.
    assert orders[1] == 2, f"Jump bar order wrong: {orders}"
    assert orders[2] == 3, f"alert banner order wrong: {orders}"
    assert orders[3] == 4, f"Your Recap order wrong: {orders}"
    assert orders[4] == 5, f"Season in Review order wrong: {orders}"
    assert len(set(orders)) == len(orders), f"duplicate order values: {orders}"
