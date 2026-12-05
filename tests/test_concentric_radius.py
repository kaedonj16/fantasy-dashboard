"""Concentric border radii: nested children must not reuse the parent radius.

The rule (stated at the token definitions in dashboard.css): a child
nested inside a rounded parent uses

    inner radius = outer radius - inset

where the inset is the padding/gap between the parent's edge and the
child, floored at 0. Flush children (inset 0) keep the parent radius on
the touching corners only; standalone cards/buttons keep the full
token. This file pins the derived tokens, the rule comment, and every
child rule the site-wide concentric pass (2026-12-05) converted, so a
later edit cannot quietly hand a nested child its parent's full radius
again. Pure CSS-text test: no app import.

Parent -> child pairs pinned below (parent radius / inset -> child):

* .br-ctx-menu (12 / 6) -> .br-ctx-menu-item
* .tm-menu (12 / 6) -> .tm-menu-item (shell raised 6 -> 12 to match the
  other menus; the old 6px shell floored its items to square)
* .otc-search-dropdown (12 / 6) -> .otc-dropdown-item
* .otc-mini-tabs (6 / 2) -> .otc-mini-tab
* #teamsAnalyticsTabs (6 / 2) -> its .tab-btn
* .otc-main-tabs.compact (6 / 2) -> its .otc-main-tab
* .otc-main-tabs (12 / 3) -> .otc-main-tab and .br-slide-ind
* #weeklyLeftTabs .tab-bar (12 / 3) -> its .tab-btn
* .gs-tabs .tab-bar (12 / 3) -> its .tab-btn
* .pm-trends-mode (12 / 3) -> .pm-trends-mode-btn
* .compare-trends-mode (12 / 3) -> .compare-trends-mode-btn
* .pm-trades-toggle (12 / 3) -> .pm-trades-toggle-btn
* .sched-view-toggle (12 / 3) -> .sched-view-btn
* .rnk-pos-nav (12 / 3) -> .rnk-nav-btn
* .rz-scope-toggle-row (12 / 3) -> its .rz-scope-btn
* .otc-sugg-player-dropdown (12 / 4) -> .otc-sugg-dropdown-item
* .rz-scope-toggle (12 / 4) -> .rz-scope-btn
* .rz-tab-bar / .rz-set-tabs (12 / 4) -> .rz-tab-btn
* .os-jump-nav (12 / 5) -> its button
* .seg-light (8 / 2) -> its span
* .pm-adp-tabs (8 / 3) -> .pm-adp-tab
* .ls-tabs (8 / 3) -> .ls-tab
* .rc-cmp-results (10 / 4) -> .rc-cmp-opt
* .teams-ptabs (10 / 3) -> its button
* .teams-mode-toggle (10 / 3) -> its button and .teams-mode-thumb
* .opt-seg (20 / 3) -> .opt-seg-btn
* .path-subtabs (20 / 3) -> .path-subtab-btn
* .path-metric-seg (20 / 3) -> .path-metric-btn
* .rz-moment-card (12 / 8) -> .rz-moment-media
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _block(anchor: str) -> str:
    """Return the declaration block of the first rule starting at anchor."""
    start = CSS.index(anchor)
    open_brace = CSS.index("{", start)
    close_brace = CSS.index("}", open_brace)
    return CSS[open_brace + 1:close_brace]


def _radius(anchor: str) -> str:
    match = re.search(r"border-radius:\s*([^;]+);", _block(anchor))
    assert match, f"no border-radius in rule at {anchor!r}"
    return match.group(1).strip()


def test_concentric_rule_comment_and_tokens_exist():
    assert "Concentric radii" in CSS
    assert "inner radius = outer radius - inset" in CSS
    assert "--radius-inner-3: calc(var(--radius) - 3px)" in CSS
    assert "--radius-inner-4: calc(var(--radius) - 4px)" in CSS
    assert "--radius-sm-inner: calc(var(--radius-sm) - 2px)" in CSS


def test_token_arithmetic_matches_the_rule():
    # Site tokens: --radius 12px, --radius-sm 6px, --radius-pill 8px.
    assert "--radius: 12px" in CSS
    assert "--radius-sm: 6px" in CSS
    assert "--radius-pill: 8px" in CSS
    # Derived tokens resolve to outer - inset.
    assert 12 - 3 == 9   # --radius-inner-3
    assert 12 - 4 == 8   # --radius-inner-4
    assert 6 - 2 == 4    # --radius-sm-inner


# anchor -> expected border-radius for every converted child rule.
INNER_3 = "var(--radius-inner-3)"
INNER_4 = "var(--radius-inner-4)"
SM_INNER = "var(--radius-sm-inner)"

CHILD_RULES = {
    # --radius shell, 6px inset -> calc(var(--radius) - 6px)
    ".br-ctx-menu-item {": "calc(var(--radius) - 6px)",
    ".tm-menu-item {": "calc(var(--radius) - 6px)",
    ".otc-dropdown-item {": "calc(var(--radius) - 6px)",
    # --radius-sm shell, 2px inset -> --radius-sm-inner (4px)
    ".otc-mini-tab {": SM_INNER,
    "#teamsAnalyticsTabs .tab-btn {": SM_INNER,
    ".otc-main-tabs.compact .otc-main-tab {": SM_INNER,
    # --radius shell, 3px inset -> --radius-inner-3 (9px)
    ".otc-main-tab {\n    padding: 7px 16px;": INNER_3,
    ".otc-main-tabs .br-slide-ind {": INNER_3,
    "#weeklyLeftTabs .tab-btn {\n    padding: 7px 17px;": INNER_3,
    ".gs-tabs .tab-btn {": INNER_3,
    ".pm-trends-mode-btn {": INNER_3,
    ".compare-trends-mode-btn {": INNER_3,
    ".pm-trades-toggle-btn {": INNER_3,
    ".sched-view-btn {": INNER_3,
    ".rnk-nav-btn {\n    display: inline-flex;": INNER_3,
    ".rz-scope-toggle-row .rz-scope-btn {": INNER_3,
    # --radius shell, 4px inset -> --radius-inner-4 (8px)
    ".otc-sugg-dropdown-item {": INNER_4,
    ".rz-scope-btn {\n    flex: 1;": INNER_4,
    ".rz-tab-btn {\n    flex: 1;": INNER_4,
    # --radius shell, 5px inset -> 7px
    ".os-jump-nav button {": "calc(var(--radius) - 5px)",
    # --radius-pill shell -> calc(var(--radius-pill) - inset)
    ".seg-light span {": "calc(var(--radius-pill) - 2px)",
    ".pm-adp-tab {": "calc(var(--radius-pill) - 3px)",
    ".ls-tab {": "calc(var(--radius-pill) - 3px)",
    # Literal shells: child radius is the computed literal.
    ".rc-cmp-opt {": "6px",                       # 10px shell, 4px inset
    ".teams-ptabs button {\n    border: none;\n    background: transparent;\n    padding: 8px 22px;": "7px",  # 10px, 3px
    ".teams-mode-toggle button {\n    position: relative;": "7px",  # 10px, 3px
    ".teams-mode-thumb {": "7px",                 # 10px, 3px
    ".opt-seg-btn {": "17px",                     # 20px, 3px
    ".path-subtab-btn{": "17px",                  # 20px, 3px
    ".path-metric-btn{": "17px",                  # 20px, 3px
    ".rz-moment-media {": "4px",                  # 12px, 8px
}


def test_converted_child_rules_use_concentric_radius():
    for anchor, expected in CHILD_RULES.items():
        actual = _radius(anchor)
        assert actual == expected, f"{anchor}: {actual!r} != {expected!r}"


def test_tm_menu_shell_matches_the_other_menus():
    # Raised from --radius-sm so its 6px-inset items stay rounded (6px),
    # matching .br-ctx-menu instead of flooring to square.
    assert _radius(".tm-menu {") == "var(--radius)"


def test_no_banned_stadium_radius():
    # 999px is banned in dashboard.css (contract suites assert this too).
    assert not re.search(r"border-radius:\s*999px", CSS)
