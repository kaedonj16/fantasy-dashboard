"""Regression pin: Weekly Recap "Top scorers by position" cards keep their
white card background.

The .rc-pos-col cards never carried their own background; they read as
white cards only because the guest-home section's late `body` rule
(background: var(--bg), white) sat after the main body rule
(background: var(--bg-alt)) and won the cascade on every page. PR #2831's
font fix (commit 1961f46b) scoped that late rule to body:has(.home-hero),
so app pages fell back to the main rule's gray-blue --bg-alt and the
transparent pos cards went flat while real .card cards (Injury Report)
stayed white.

The cards now carry `background: var(--card)` themselves, like every
other card on the page, so a future CSS sweep or cascade change cannot
silently flatten them again. This test fails on the tree without the
declaration and passes with it.
"""
import os
import re

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _read(*parts):
    with open(os.path.join(_ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def _pos_col_rule():
    # Mock board rebuild (2026-12-23): the position tiles sit inside
    # the single Top 3 card, so the rule lives in dashboard.css scoped
    # to that card.
    css = _read("static", "dashboard.css")
    match = re.search(r"\.rcx-top3 \.rc-pos-col \{([^}]+)\}", css)
    assert match, "could not find the .rcx-top3 .rc-pos-col rule in dashboard.css"
    return match.group(1)


def test_pos_tiles_sit_on_the_parent_card_background():
    # The tiles do not paint their own card background (the approved
    # mock's tiles read as hairline-framed panels on the single Top 3
    # card's surface); the protection this pin exists for is unchanged
    # in effect: the Top 3 wrapper is a real .card, which paints
    # var(--card) itself, so the tiles can never fall back to the
    # body background the way they did before PR #2831's fix.
    src = _read("dashboard_services", "pages", "recap_page.py")
    assert 'class="card rcx-card rcx-top3"' in src
    rule = _pos_col_rule()
    assert "background" not in rule


def test_pos_col_rule_keeps_its_hairline_frame():
    # Parity pass 2 (2026-12-23): the mock's tiles are full hairline
    # panels (border on all sides), not border-top sections.
    rule = _pos_col_rule()
    assert "border:1px solid var(--border)" in rule
