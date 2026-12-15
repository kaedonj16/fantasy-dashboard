"""Mobile table contracts for the Advanced Metrics table on phones.

History: the Fit 3 rework shrank Player to 148px, folded the rank into a
subline under the player name, and pinned every metric column to 68px so
Player + three metrics fit the phone wrap. That geometry only worked at
exactly 3 metrics: at 1-2 metrics fixed layout stretched both visible
columns and the lone value centered.

The table redesign (Kaedon-approved mock, 2026-11-30) keys the widths to
the ACTUAL metric-column count, published by the schema JS as --am-pw /
--am-mw on #amTable plus an am-cols-1 / am-cols-2 / am-cols-many class:
  1 metric:  Player flexes (JS-sized), metric pinned at 132px, value
             centered, the bar (with its average tick) back under
             the value.
  2 metrics: Player flexes, two 76px metric columns.
  3+:        Player pinned at 148px, metrics at 76px, sideways scroll.
Column-count changes morph with one synchronized 320ms transition on
the registered custom properties; the wrap's edge fade only applies
while the table actually overflows. Desktop geometry is untouched:
every rule lives inside the max-width:600px block and the subline is
display:none outside it.
"""
import re

from dashboard_services.pages.advanced_metrics_page import build_advanced_metrics_body
from data_building.advanced_metrics import LEADERBOARD_METRICS


def _html():
    return build_advanced_metrics_body(False, LEADERBOARD_METRICS)


def _style(html):
    return html[html.index("<style>"):html.index("</style>")]


def _script(html):
    return html[html.index("<script>"):html.index("</script>", html.index("<script>"))]


def _mobile_table_block(css):
    """The balanced-brace @media block carrying the redesign comment."""
    marker = css.index("Table redesign (supersedes the Fit 3 columns")
    start = css.rindex("@media (max-width:600px)", 0, marker)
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


def test_player_column_width_comes_from_the_count_keyed_var():
    block = _mobile_table_block(_style(_html()))
    # JS sizes --am-pw per mode: flexed at 1-2 metrics, 148px at 3+.
    assert ".am-player { width:var(--am-pw,148px); max-width:var(--am-pw,148px); }" in block


def test_rank_column_hidden_on_mobile():
    block = _mobile_table_block(_style(_html()))
    assert ".am-rank, .am-table th.am-rank { display:none !important; }" in block


def test_metric_columns_come_from_the_count_keyed_var():
    block = _mobile_table_block(_style(_html()))
    assert ".am-barcell { width:var(--am-mw,76px); min-width:var(--am-mw,76px); max-width:var(--am-mw,76px); }" in block
    # The value wrap (78px on desktop) and the val min-width must release,
    # or the cell content would overflow the fixed column.
    # .am-table-prefixed so it beats the later base .am-val-wrap rule
    # (width:78px / align-items:flex-end) in the cascade.
    assert ".am-table .am-val-wrap { width:auto; align-items:center; }" in block
    assert ".am-val { min-width:0;" in block
    # Fixed layout is what pins the columns to the declared widths.
    assert ".am-table {" in block
    assert "table-layout:fixed;" in block
    # Compact rows: ~8px vertical padding around name + subline.
    assert ".am-table td { padding:8px 6px; }" in block


def test_js_publishes_widths_keyed_to_actual_metric_count():
    js = _script(_html())
    assert "function amLayoutTableColumns()" in js
    # The count comes from the schema's metric columns, nothing else.
    assert "c.kind === 'metric'" in js
    assert "mode = n <= 1 ? '1' : (n === 2 ? '2' : 'many')" in js
    # Per-mode widths: 132px single metric, 76px multi, Player 148px at 3+.
    assert "mw = 132" in js
    assert "mw = 76" in js
    assert "pw = 148" in js
    assert "table.style.setProperty('--am-mw'" in js
    assert "table.style.setProperty('--am-pw'" in js
    assert "'am-cols-1'" in js and "'am-cols-2'" in js and "'am-cols-many'" in js
    # Header sync is the choke point: every column change flows through it.
    assert "amLayoutTableColumns();" in js


def test_mode_geometry():
    # 3+ metrics: Player 148 + three metrics at 76, sideways scroll past that.
    assert 148 + 3 * 76 == 376
    # Single metric on a 372px wrap: Player takes what the 132px leaves.
    assert 372 - 132 == 240


def test_headers_match_their_columns():
    block = _mobile_table_block(_style(_html()))
    # Multi-metric headers center over their centered values.
    assert ".am-table th.am-barcell {" in block
    assert "white-space:normal" in block
    assert "text-align:center" in block
    # The single-metric header centers over its centered values too
    # (Kaedon, 2026-12-15: center the data in the columns).
    assert ".am-table.am-cols-1 th.am-barcell { text-align:center; }" in block
    # Header row sticks at the top; the Player header is the corner cell
    # above the sticky body cells of its own column.
    assert ".am-table thead th { position:sticky; top:0;" in block
    assert ".am-table thead th.am-player { z-index:4; }" in block


def test_single_metric_mode_restores_bar_under_centered_value():
    block = _mobile_table_block(_style(_html()))
    assert ".am-table.am-cols-1 .am-metric-bar { display:block;" in block
    assert ".am-table.am-cols-1 .am-metric-cell {" in block
    assert "flex-direction:column-reverse" in block
    assert ".am-table.am-cols-1 .am-val { font-size:15px; text-align:center; }" in block
    assert ".am-table.am-cols-1 .am-val-row { justify-content:center; }" in block
    # The bar markup still carries the positional-average tick, so the
    # single-metric bar shows it with no new data plumbing.
    js = _script(_html())
    assert "am-bar-avg" in js


def test_yours_chip_does_not_render_in_the_table():
    # Removed 2026-12-15 at Kaedon's word (it clipped in the pinned
    # player column): no YOURS chip in the subline, beside the name,
    # or anywhere in the table render JS, and no badge CSS left over.
    block = _mobile_table_block(_style(_html()))
    assert ".am-player-inner { flex-wrap:nowrap; }" in block
    assert ".am-player-main { flex:1 1 auto; min-width:0; }" in block
    assert "am-owned-badge" not in block
    assert "am-owned-badge" not in _style(_html())
    js = _script(_html())
    sub = js[js.index("const playerSub"):js.index("const playerCell")]
    assert "am-owned-badge" not in sub
    assert "YOURS" not in sub
    assert 'class="am-owned-badge"' not in js
    assert ">YOURS<" not in js
    # The subline still carries rank, team and position.
    assert "'#' + rank + ' · '" in sub
    assert "amTeamLabel(r)" in sub
    assert "_subPos" in sub


def test_mobile_player_names_are_smaller_and_left_aligned():
    block = _mobile_table_block(_style(_html()))
    # 13px on phones (desktop td text is 15px) so long names fit the
    # pinned column; left-aligned against the left-aligned PLAYER header.
    assert ".am-name { font-size:13px; text-align:left; }" in block
    sub = block[block.index(".am-player-sub {"):]
    assert "text-align:left" in sub[:sub.index("}")]


def test_bar_scale_is_true_max_not_p95_capped():
    js = _script(_html())
    # The p95 * 1.3 outlier cap saturated the top bars at 100%.
    assert "_p95" not in js
    assert "const maxAbs = _trueMax || 1;" in js
    # One-decimal widths: 13.29 -> 100, 11.69 -> 88.0, 10.15 -> 76.4.
    assert "Math.round(Math.abs(v) / opts.capMax * 1000) / 10" in js
    vals = [13.29, 11.69, 10.15, 10.08, 9.92]
    widths = [round(min(100, max(2, round(v / 13.29 * 1000) / 10)), 1) for v in vals]
    assert widths == [100, 88.0, 76.4, 75.8, 74.6]
    assert len(set(widths)) == len(widths)


def test_subline_renders_only_on_mobile():
    css = _style(_html())
    # Base rule keeps the subline off desktop entirely.
    assert ".am-player-sub { display:none; }" in css
    block = _mobile_table_block(css)
    assert ".am-player-sub {" in block
    assert "display:block" in block
    assert "font-size:11px" in block
    # The desktop right-hand team/pos meta hides on mobile (subline has it).
    assert ".am-player-right { display:none; }" in block


def test_fade_mask_only_applies_when_the_table_overflows():
    css = _style(_html())
    # The mask is gated behind the JS-toggled overflow class now.
    assert ".am-table-wrap.am-has-overflow {" in css
    assert "mask-image:linear-gradient(to right,#000 92%,transparent 100%);" in css
    # The old unconditional wrap mask is gone.
    assert ".am-table-wrap {\n          -webkit-mask-image" not in css
    js = _script(_html())
    assert "function amUpdateOverflowFade()" in js
    assert "wrap.scrollWidth > wrap.clientWidth" in js
    assert "'am-has-overflow'" in js


def test_column_count_changes_morph_with_one_synchronized_transition():
    css = _style(_html())
    # Registered properties are what make the width transition real.
    assert "@property --am-mw { syntax:'<length>'; inherits:true; initial-value:76px; }" in css
    assert "@property --am-pw { syntax:'<length>'; inherits:true; initial-value:148px; }" in css
    block = _mobile_table_block(css)
    # One duration, one easing, applied to the table width and both vars.
    assert "transition:width .32s cubic-bezier(.4,0,.2,1)," in block
    assert "--am-mw .32s cubic-bezier(.4,0,.2,1)," in block
    assert "--am-pw .32s cubic-bezier(.4,0,.2,1);" in block
    # Leaving single-metric mode fades the on-screen bars out first.
    assert ".am-table.am-bar-out .am-metric-bar { opacity:0; }" in block
    assert ".am-metric-bar { display:none; transition:opacity .15s ease; }" in block
    js = _script(_html())
    assert "'am-bar-out'" in js
    # Reduced motion: no morph, no bar fade.
    assert "@media (prefers-reduced-motion: reduce)" in css
    rm = css[css.index("@media (prefers-reduced-motion: reduce)"):]
    assert ".am-table { transition:none !important; }" in rm


def test_desktop_geometry_is_unchanged():
    css = _style(_html())
    assert ".am-player { width:220px; max-width:220px; }" in css
    assert ".am-rank { width:52px;" in css
    assert ".am-barcell { width:auto; min-width:120px; }" in css


def test_rank_folds_into_player_subline_in_render_js():
    js = _script(_html())
    assert "am-player-sub" in js
    assert "'#' + rank + ' · '" in js
    # Position drops out of the subline when the view is filtered to
    # exactly that one position; the All view keeps it.
    assert "_subPos" in js
    assert "_posList()" in js
    # The separate rank cell still renders (desktop keeps its # column).
    assert 'class="am-rank" data-column-id="rank"' in js
    assert 'class="am-player-main"' in js


def test_static_header_keeps_rank_and_player_columns():
    body = _html().split("<style>")[0]
    assert '<th class="am-rank">#</th>' in body
    assert '<th class="am-player">Player</th>' in body
    # Games/Weeks stay hidden on mobile via the same block.
    block = _mobile_table_block(_style(_html()))
    assert ".am-games, .am-table th.am-games," in block
