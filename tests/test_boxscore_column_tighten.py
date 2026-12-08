"""Box-score stat columns: tightened and aligned across position groups.

Both sheets that render .rz-bs-table (ScoreZone's own box-score sheet in
scorezone.js and the Matchups game sheet's Stats tab in app.js) share one
column system: fixed table layout, a colgroup with FP at 48px and every
stat column at 52px, the name column absorbing the leftover width, and an
inline min-width of 128 + 48 + 52*n per table so a wide group scrolls
instead of squeezing - at that min-width the name column is exactly 128px,
which is the FP column's sticky offset.

Alignment pass (2026-12-07, approved mock): n is no longer each group's
own column count. Every group in a panel renders the same number of stat
slots -- the widest rendered group, floored at 4 -- and narrower groups
pad with empty .rz-bs-pad cells, so FP and the stat columns land in the
exact same x position in QB/RB/WR/TE instead of FP drifting with each
group's own table width. Stat headers and values are centred like the FP
column, and player names are never truncated: the name cell wraps.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")


def _base_table_block() -> str:
    return CSS.split("table.rz-bs-table {", 1)[1].split(".rz-bs-empty", 1)[0]


def test_both_builders_emit_the_tight_colgroup():
    for js in (SCOREZONE_JS, APP_JS):
        assert 'class="rz-bs-cname"' in js
        assert 'class="rz-bs-cfp"' in js
        assert 'class="rz-bs-cstat"' in js
        # Inline min-width: 128 name floor + 48 FP + 52 per stat slot,
        # on the sortable table itself.
        assert "(176 + 52 * slotCount)" in js
        assert 'data-sortable style="min-width:' in js


def test_both_builders_share_one_slot_grid_across_groups():
    for js in (SCOREZONE_JS, APP_JS):
        # The slot count is the widest rendered group's column count,
        # floored at the mock's 4 slots...
        assert "Math.max(m, r.cols.length)" in js
        assert "}, 4);" in js
        # ...and narrower groups pad header, body and colgroup with the
        # same empty slot cells, so every table has identical tracks.
        assert "'<th scope=\"col\" class=\"rz-bs-pad\"></th>'" in js
        assert "'<td class=\"rz-bs-pad\"></td>'" in js
        assert "'<col class=\"rz-bs-cstat\">'" in js
        assert "+ padHead + '</tr>'" in js
        assert "+ cells + padCells + '</tr>'" in js
        assert "+ padCols + '</colgroup>'" in js


def test_css_column_widths_are_tight_and_uniform():
    assert "table-layout: fixed" in CSS
    assert "table.rz-bs-table col.rz-bs-cfp { width: 48px; }" in CSS
    assert "table.rz-bs-table col.rz-bs-cstat { width: 52px; }" in CSS
    # The old loose widths are gone from the tightened column block.
    block = CSS.split("Tight, uniform stat columns")[-1].split("Trade Hub")[0]
    assert "width: 68px" not in block
    assert "width: 56px" not in block
    assert "width: 52px" in block and "width: 48px" in block


def test_stat_cells_are_centered_like_the_fp_column():
    block = _base_table_block()
    th = re.search(r"table\.rz-bs-table th \{(.*?)\}", block, flags=re.S)
    assert th and "text-align: center" in th.group(1)
    td = re.search(r"table\.rz-bs-table td \{(.*?)\}", block, flags=re.S)
    assert td and "text-align: center" in td.group(1)
    # The name column (first child) is the one left-aligned exception.
    assert "table.rz-bs-table td:first-child { text-align: left; }" in block


def test_box_score_names_are_never_truncated():
    block = _base_table_block()
    pname = re.search(r"table\.rz-bs-table td\.rz-bs-pname \{(.*?)\}", block, flags=re.S)
    assert pname and "white-space: normal" in pname.group(1)
    # No clipping machinery anywhere on the box-score table: stat cells
    # dropped their nowrap too, and no rz-bs rule ellipsizes.
    td = re.search(r"table\.rz-bs-table td \{(.*?)\}", block, flags=re.S)
    assert td and "white-space: nowrap" not in td.group(1)
    assert "text-overflow: ellipsis" not in block
    assert "text-overflow:ellipsis" not in block


def test_fp_sticky_offset_matches_name_floor():
    # FP sticks at the name column's floor width (128px), which the
    # builders' min-width formula guarantees at scroll widths.
    sticky_section = CSS.split("fantasy points column")[-1].split("Group title")[0]
    assert "left: 128px" in sticky_section
    assert "left: 108px" not in sticky_section
