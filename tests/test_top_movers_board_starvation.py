"""Top Movers board must not starve when hidden rows crowd the top slots.

Regression (live, Dec 18 2026): draft-pick values in player_value_history
were repriced ~3x in a week, so the top ~34 dynasty risers by delta were
ALL draft picks (e.g. "2029 2nd (Mid)" +587). get_top_movers slices its
risers/fallers to the caller's limit with picks still in the list, and
the /top-movers route asked for exactly the 20 rows the board shows.
build_risers_fallers_body then dropped every one of those 20 as
ineligible (position PICK), so the dynasty Top Risers board rendered the
empty state on every window (7/30/90d) while Top Fallers populated with
20 real players and redraft (whose pick columns did not reprice) showed
both sides. The first real player riser sat at rank ~35.

Fix contract pinned here:
- the board applies its eligibility filter (_should_skip_mover) BEFORE
  taking its board_limit rows, so hidden rows can never consume slots;
- the route fetches a candidate pool far deeper than the board size.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEO_BP = (ROOT / "routes" / "seo_pages_bp.py").read_text()


def _pick(i: int, delta: float) -> dict:
    return {"name": f"2029 {1 + i % 5}th (Mid)", "position": "PICK",
            "team": "Pick", "new_value": 800.0, "old_value": 250.0,
            "delta": delta, "player_id": f"2029_{1 + i % 5}_mid_{i}"}


def _player(name: str, delta: float, pos: str = "RB") -> dict:
    return {"name": name, "position": pos, "team": "BUF",
            "new_value": 500.0 + delta, "old_value": 500.0,
            "delta": delta, "player_id": name.replace(" ", "")}


def _body(movers: dict, **kwargs):
    from dashboard_services.pages.dynasty_pages import (
        build_risers_fallers_body,
    )

    return build_risers_fallers_body(
        movers, as_of_date="December 18, 2026", **kwargs)


def _movers(risers, fallers):
    return {"risers": risers, "fallers": fallers,
            "latest_date": "2026-12-18", "comparison_date": "2026-12-11"}


def test_picks_crowding_top_slots_do_not_starve_risers():
    # 25 picks out-delta every real player; the real risers sit below
    # the old 20-row slice. The board must reach past the picks.
    risers = [_pick(i, 600.0 - i * 10) for i in range(25)]
    risers += [_player("Deep Riser One", 60.0),
               _player("Deep Riser Two", 55.0, pos="WR")]
    fallers = [_player("Big Faller", -70.0)]
    body = _body(_movers(risers, fallers))
    assert "Deep Riser One" in body
    assert "Deep Riser Two" in body
    assert "Big Faller" in body
    assert "No movement to show yet" not in body
    # Picks themselves never render on this board.
    assert "(Mid)" not in body


def test_k_def_rows_cannot_starve_a_side_either():
    risers = [_player(f"Kicker {i}", 90.0 - i, pos="K") for i in range(3)]
    risers += [_player(f"Defense {i}", 80.0 - i, pos="DEF") for i in range(3)]
    risers += [_player("Real Riser", 10.0, pos="TE")]
    body = _body(_movers(risers, [_player("Faller", -5.0)]))
    assert "Real Riser" in body
    assert "Kicker 0" not in body
    assert "No movement to show yet" not in body


def test_fallers_side_is_protected_symmetrically():
    fallers = [_pick(i, -600.0 + i * 10) for i in range(25)]
    fallers += [_player("Deep Faller", -60.0, pos="WR")]
    body = _body(_movers([_player("Riser", 5.0)], fallers))
    assert "Deep Faller" in body
    assert "No movement to show yet" not in body


def test_board_still_caps_at_board_limit_after_filtering():
    risers = [_player(f"Riser {i:02d}", 100.0 - i) for i in range(30)]
    body = _body(_movers(risers, [_player("Faller", -5.0)]))
    # 20 risers (board limit) + 1 faller, no more.
    assert body.count('class="rf-row"') == 21
    assert "Riser 19" in body
    assert "Riser 20" not in body


def test_genuinely_empty_side_still_shows_empty_state():
    # Only picks rose and nobody fell: both sides honestly empty.
    body = _body(_movers([_pick(i, 100.0 - i) for i in range(5)], []))
    assert body.count("No movement to show yet") == 2


def test_route_fetches_a_deeper_pool_than_the_board_shows():
    seg = SEO_BP[SEO_BP.index("def top_movers_page():"):]
    seg = seg[: seg.index("\ndef ", 10)] if "\ndef " in seg[10:] else seg
    m = re.search(r"get_top_movers\(days=days, limit=(\d+)", seg)
    assert m, "top_movers_page must call get_top_movers with a limit"
    assert int(m.group(1)) > 20, (
        "the route must fetch more candidates than the 20 rows the "
        "board displays, or rows the board hides (picks/K/DEF) can "
        "occupy every fetched slot and starve a side to empty")
