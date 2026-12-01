"""Rankings table redesign contracts (mobile fold-in of the AM table fix).

On phones the .rnk-table boards (ROS rankings, dynasty trade values)
drop the Games and Sched columns at <=640px. The surviving layout used
to be fully auto: the value columns drifted apart across the stretched
name column, and the name cell's flex-wrap let the pos badge / team /
role drop under the name and stretch the row. The redesign pins the
data columns to fixed widths (headers carry the same classes, so the
sticky header stays matched to its columns), lets the name column take
exactly the leftover space, and keeps every chip on the name line.
Desktop rules are untouched: everything lives in the <=640px block.
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS = open(os.path.join(_ROOT, "static", "dashboard.css"), encoding="utf-8").read()


def _mobile_rnk_block(css):
    """The balanced-brace @media block that drops Games/Sched on phones."""
    marker = css.index(".rnk-table .rnk-col-games,")
    start = css.rindex("@media (max-width: 640px)", 0, marker)
    depth = 0
    i = css.index("{", start)
    while True:
        ch = css[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return css[start:i + 1]
        i += 1


def test_data_columns_pin_to_fixed_widths_on_mobile():
    block = _mobile_rnk_block(CSS)
    # Fixed layout is what makes the pins real in a table whose name
    # column has a large min-content (long name + role label).
    assert ".rnk-table {" in block
    assert "table-layout: fixed;" in block
    assert ".rnk-table .rnk-val {" in block
    assert "width: 76px;" in block
    # min-width too: auto layout treats width as a guide and would
    # squeeze the value columns under a long name otherwise.
    assert "min-width: 76px;" in block
    assert ".rnk-table .rnk-age {" in block
    assert "width: 56px;" in block
    assert "min-width: 56px;" in block


def test_badges_stay_on_the_name_line_on_mobile():
    block = _mobile_rnk_block(CSS)
    assert ".rnk-table td.rnk-name-cell {" in block
    assert "flex-wrap: nowrap;" in block
    # The name truncates instead of pushing chips to a second line.
    assert ".rnk-player-link {" in block
    assert "text-overflow: ellipsis;" in block
    assert "white-space: nowrap;" in block
    assert ".rnk-pos-badge," in block
    assert "flex-shrink: 0;" in block


def test_desktop_name_cell_still_wraps_and_columns_stay_auto():
    # The base rules are outside the phone block and unchanged.
    base = CSS[CSS.index(".rnk-name-cell {"):CSS.index(".rnk-player-link {")]
    assert "flex-wrap: wrap;" in base
    assert ".rnk-table {\n    width: 100%;" in CSS


def test_sticky_header_and_player_column_survive():
    # The header sticks inside the panel (desktop) / under the top nav
    # (phones), and the Player corner cell sticks on both axes.
    assert ".rnk-table thead th {" in CSS
    assert "position: sticky;" in CSS
    block = _mobile_rnk_block(CSS)
    assert ".rnk-table thead th {" in block
    assert "top: 60px;" in block
    assert ".rnk-table th.rnk-player," in CSS
    assert ".rnk-table td.rnk-name-cell {" in CSS


def test_no_banned_pill_radius_in_rankings_block():
    block = _mobile_rnk_block(CSS)
    assert "border-radius: 999px" not in block
    assert "border-radius:999px" not in block
