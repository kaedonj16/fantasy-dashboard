"""Focused tests for the Trade Database control-panel cleanup (2026-12-20).

Approved mock spec:
- Side A / Side B form one joined unit; the swap control is a real
  button centered on the divider and swaps the two selection sets.
- Format, League type and Trades within share ONE compact segmented
  template (.tdb-seg): same height, same radius token, uniform gaps.
- Selected assets render as real player rows (headshot, name,
  position · team · age, remove x) with a selected-count by the side
  label, and the search becomes "Add another player or pick..." once
  a side has a selection. NO dynasty value and NO per-side total on
  the selected rows.
- Headshots everywhere on the page (selected rows, search suggestions,
  trade rows) are boxy (site radius token, never a circle or 999px),
  sit in a transparent container with no background fill, and carry a
  1px border in the theme line color. Pick tiles share the boxy
  radius. Trade result rows themselves are otherwise untouched.

These tests read the page source (route file + the /api/players
handler in app.py); no Flask app import, no live database.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE_SRC = (ROOT / "routes" / "trade_bp.py").read_text(encoding="utf-8")
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")


def _rule(selector: str) -> str:
    m = re.search(re.escape(selector) + r"\s*\{\{(.*?)\}\}", PAGE_SRC, re.S)
    assert m, f"no inline CSS rule found for {selector}"
    return m.group(1)


def _region(start: str, end: str) -> str:
    i = PAGE_SRC.index(start)
    return PAGE_SRC[i:PAGE_SRC.index(end, i)]


def test_sides_are_one_joined_unit_with_swap_button_on_the_divider():
    sep = _rule(".tdb-side-sep")
    wrap = _rule(".tdb-sep-wrap")
    # Zero net width: the wrapper's negative margins center the button
    # on the seam (36px button, -18px each side).
    assert "width: 36px" in wrap
    assert "margin: 0 -18px" in wrap
    # Navy filled affordance with a white icon (2026-12-21 improvement).
    assert "width: 36px" in sep and "height: 36px" in sep
    assert "background: #122d4b" in sep
    assert "color: #fff" in sep
    assert "border-radius: 50%" in sep
    assert '<button type="button" class="tdb-side-sep" onclick="tdbSwapSides()"' in PAGE_SRC
    assert 'aria-label="Swap sides"' in PAGE_SRC
    assert "fa-arrow-right-arrow-left" in PAGE_SRC
    assert "&#8646;" not in PAGE_SRC
    swap = _region("window.tdbSwapSides", "window.removeTDBPlayer")
    assert "selectedA = selectedB" in swap
    assert "selectedB = tmp" in swap
    assert "renderTDBChips('A')" in swap
    assert "renderTDBChips('B')" in swap


def test_one_shared_segmented_template_for_all_filter_groups():
    for cls in ("tdb-lt-filters", "tdb-lf-filters", "tdb-tr-filters"):
        assert f"tdb-seg {cls}" in PAGE_SRC
    seg = _rule(".tdb-seg")
    assert "display: flex" in seg
    assert "gap: 6px" in seg
    btn = _rule(".tdb-seg > button")
    assert "height: 38px" in btn
    assert "border-radius: var(--radius-pill)" in btn
    assert "font-size: 13px" in btn


def test_selected_players_render_as_rows_without_value_or_total():
    chips = _region("function renderTDBChips", "window.tdbSwapSides")
    # Real player row: avatar helper + name + sub-line + remove button.
    assert "tdbSelAvatar(p)" in chips
    assert "tdb-chip-name" in chips
    assert "tdb-chip-sub" in chips
    assert "removeTDBPlayer" in chips
    # Sub-line is position · team · age, built from the selection fields.
    assert "[p.position, p.team, ageTxt]" in chips
    # No dynasty value and no side total anywhere in the selection UI.
    assert "value" not in chips.lower().replace("age value", "")
    assert "tdb-side-total" not in PAGE_SRC
    assert "side-sum" not in PAGE_SRC
    # Selected-count sits by the side label; search invites adding more.
    assert 'id="tdbSideACount" class="tdb-side-count"' in PAGE_SRC
    assert 'id="tdbSideBCount" class="tdb-side-count"' in PAGE_SRC
    assert "selected`" in chips  # "· N selected"
    assert "Add another player or pick" in chips


def test_selection_keeps_position_team_age_from_search_results():
    assert "position: p.position || '', team: p.team || ''" in PAGE_SRC
    # /api/players now passes age through (index meta first, value row
    # as fallback) so the selected row can show it.
    region = APP_SRC[APP_SRC.index("def api_players():"):]
    region = region[:region.index("def api_sparklines")]
    assert '"age": meta.get("age")' in region
    assert 'v.get("age", "")' in region


def test_headshots_are_boxy_border_only_with_no_background_fill():
    hs = _rule(".tdb-hs")
    assert "border-radius: var(--radius-pill)" in hs
    assert "background: transparent" in hs
    assert "border: 1px solid var(--border)" in hs
    # The old filled circle tile is gone everywhere on this page.
    assert "background: #dce7f2" not in PAGE_SRC
    assert ".tdb-hs {{" in PAGE_SRC and "border-radius: 50%" not in hs
    # Suggestions and selected rows reuse the same .tdb-hs frame.
    assert "tdb-hs tdb-di-hs" in PAGE_SRC
    assert "tdb-hs tdb-sel-hs" in PAGE_SRC


def test_pick_tiles_share_the_boxy_radius():
    pick = _rule(".tdb-pick-ic")
    assert "border-radius: var(--radius-pill)" in pick
    assert "border-radius: 50%" not in pick


def test_no_banned_pill_radius_on_this_page():
    assert "999px" not in PAGE_SRC
