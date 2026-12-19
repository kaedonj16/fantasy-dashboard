"""Usage movers compact single-row layout (approved mock, 2026-12-18).

One row per player in the merged Risers/Fallers card, three columns:
name with position/team stacked under it on the left, the Season and
Last 3 bars stacked in the middle, and the delta chip over the stat
readout on the right. One uniform column gap on both sides of the bars
(16px desktop, 12px at <=640px, 10px at <=560px, with tighter name
columns at those breakpoints). Bars carry no per-bar text labels; a
one-time legend in the card header explains them.
"""
import os
import re

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_CSS_PATH = os.path.join(_ROOT, "static", "dashboard.css")


def _read_css():
    with open(_CSS_PATH, encoding="utf-8") as fh:
        return fh.read()


def _rule_body(css, selector):
    """Return the declaration body of the first rule for `selector`."""
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css)
    assert match, f"rule not found: {selector}"
    return re.sub(r"\s+", " ", match.group(1)).strip().lower()


def test_row_is_single_row_three_column_grid():
    body = _rule_body(_read_css(), ".usage-mover")
    assert "display: grid" in body
    assert "grid-template-columns: 146px minmax(0, 1fr) 118px" in body
    # One uniform gap value: the same spacing on both sides of the bars.
    assert re.search(r"(?<!column-)gap: 16px;", body), body
    assert "grid-template-areas" not in body


def test_name_wraps_never_truncates_with_ellipsis():
    # Kaedon's live phone screenshot (2026-12-18): "Jakobi Mey...",
    # "Quinshon J...", "Jeremiyah L..." truncated in the 100px phone
    # name column. Names wrap to two lines instead; the bars column
    # (minmax(0, 1fr)) is what shrinks.
    body = _rule_body(_read_css(), ".usage-mover .um-name")
    assert "white-space: normal" in body
    assert "overflow: visible" in body
    assert "line-height: 1.15" in body
    assert "overflow-wrap: break-word" in body
    assert "text-overflow" not in body
    assert "ellipsis" not in body
    assert "nowrap" not in body
    assert "overflow: hidden" not in body


def test_columns_center_vertically_when_name_wraps():
    # Kaedon (2026-12-18): when a wrapped name makes the row taller,
    # the middle bars and the right delta/stat column must center on
    # the row height, not sit at the top.
    body = _rule_body(_read_css(), ".usage-mover")
    assert "align-items: center" in body
    # Neither the bars nor the right column may opt out of centering.
    for selector in (".usage-mover .um-bars", ".usage-mover .um-side"):
        col = _rule_body(_read_css(), selector)
        assert "align-self: flex-start" not in col
        assert "align-self: start" not in col


def test_name_column_stacks_name_over_position_team():
    body = _rule_body(_read_css(), ".usage-mover .um-main")
    assert "flex-direction: column" in body
    assert "min-width: 0" in body


def test_bars_stack_in_the_middle_column():
    body = _rule_body(_read_css(), ".usage-mover .um-bars")
    assert "flex-direction: column" in body
    bar = _rule_body(_read_css(), ".usage-mover .um-bar")
    assert "height: 5px" in bar


def test_no_per_bar_labels_legend_lives_in_card_header():
    css = _read_css()
    assert ".um-bar-lab" not in css
    legend = _rule_body(css, ".usage-movers-card .um-legend")
    assert "display: flex" in legend
    with open(os.path.join(_ROOT, "app.py"), encoding="utf-8") as fh:
        app_src = fh.read()
    assert '<span class="um-swatch um-swatch-season"></span>Season' in app_src
    assert '<span class="um-swatch um-swatch-recent"></span>Last 3' in app_src
    assert "um-bar-lab" not in app_src


def test_right_column_stacks_chip_over_detail():
    side = _rule_body(_read_css(), ".usage-mover .um-side")
    assert "flex-direction: column" in side
    assert "align-items: flex-end" in side
    detail = _rule_body(_read_css(), ".usage-mover .um-detail")
    assert "text-align: right" in detail


def test_delta_chip_keeps_small_radius_never_pill():
    body = _rule_body(_read_css(), ".usage-mover .um-delta")
    assert "border-radius: var(--radius-sm)" in body
    assert "999px" not in _read_css().split(".usage-mover")[1].split("}")[0]


def test_mobile_breakpoints_tighten_columns_with_uniform_gaps():
    css = _read_css()
    m640 = re.search(r"@media \(max-width: 640px\) \{\s*\.usage-mover \{([^}]*)\}", css)
    assert m640, "640px usage-mover rule missing"
    body640 = re.sub(r"\s+", " ", m640.group(1)).lower()
    assert "grid-template-columns: 112px minmax(0, 1fr) 100px" in body640
    assert "gap: 12px" in body640
    m560 = re.search(r"@media \(max-width: 560px\) \{\s*\.usage-mover \{([^}]*)\}", css)
    assert m560, "560px usage-mover rule missing"
    body560 = re.sub(r"\s+", " ", m560.group(1)).lower()
    assert "grid-template-columns: 100px minmax(0, 1fr) 92px" in body560
    assert "gap: 10px" in body560


def test_fallers_section_is_a_divider_not_a_second_card():
    css = _read_css()
    down = _rule_body(css, ".usage-movers-card .um-section-down")
    assert "border-top: 1px solid" in down
    # The old mobile-only Fallers card is gone entirely.
    assert "usage-fallers-card" not in css
