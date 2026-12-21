"""Front Office rail -- Variant 4 (Kaedon, 2026-12-21).

The portfolio page is a two-column layout under the Overview card:
league cards in the main column, the Front Office board condensed
into a sticky right rail. The rail is the only Front Office on the
page. On mobile it becomes a horizontal swipe row of move cards
directly under Overview. These tests pin the layout markup, the rail
renderer contract (deadline order, real count line, no-moves state)
and the CTA's standard radius.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _league(lid="1", name="Alpha", **kw):
    lg = {
        "league_id": lid, "name": name, "platform": "sleeper",
        "season": 2026, "wins": 5, "losses": 2, "ties": 0,
        "record": "5-2", "rank": 2, "total_teams": 10, "pf": 812.4,
        "total_value": 4200.0, "all_players": {}, "streak": ["W", "W", "L"],
        "urgency": 3, "pos_user_vals": {}, "pos_league_avgs": {},
        "pos_user_pctile": {},
        "pos_user_rank": {"QB": 4, "RB": 9, "WR": 2, "TE": 6},
        "offseason": False, "team_name": "Team " + name,
        "is_favorite": False,
    }
    lg.update(kw)
    return lg


def _render(leagues, **kw):
    from app import app, build_portfolio_body
    args = dict(
        num_leagues=len(leagues), holdings=[], nfl_exposure=[],
        cross_pos={}, total_wins=5, total_losses=2, total_ties=0,
        current_week=8,
    )
    args.update(kw)
    with app.test_request_context("/"):
        return build_portfolio_body("kaedon", leagues, leagues, 2026, **args)


def test_two_column_layout_rail_beside_cards():
    html = _render([_league()])
    assert "pf-layout" in html
    assert "pf-layout-main" in html and "pf-layout-rail" in html
    # Rail is first in DOM (mobile: directly under Overview), the grid
    # areas place it in the right column on desktop.
    assert html.index("pf-layout-rail") < html.index("pf-layout-main")
    assert "grid-template-areas:'main rail'" in html
    assert "grid-template-areas:'rail' 'main'" in html  # mobile stack
    assert "position:sticky" in html
    # Insights still come after the whole layout.
    assert html.index("pf-layout") < html.index("data-portfolio-cross-league")


def test_rail_is_the_only_front_office_and_carries_cta():
    html = _render([_league()])
    assert html.count("id='pfMovesCard'") == 1
    assert "id='pfRailCount'" in html
    assert "id='pfGenBtn'" in html
    assert "Open Front Office" in html
    # CTA uses the standard site radius token, never a pill radius.
    cta_css = html[html.index(".pf-rail-cta{"):html.index(".pf-rail-cta{") + 80]
    assert "var(--radius)" in cta_css
    assert "999px" not in cta_css


def test_rail_rows_scroll_internally_and_swipe_on_mobile():
    html = _render([_league()])
    assert ".pf-rail-rows{" in html
    assert "max-height:520px;overflow-y:auto" in html
    # Mobile: horizontal swipe row, cards snap, last one peeks (76%).
    assert "flex:0 0 76%" in html
    assert "scroll-snap-type:x mandatory" in html


def test_render_rail_contract_in_app_js():
    js = (ROOT / "static" / "app.js").read_text()
    rail = js[js.index("function renderRail()"):]
    rail = rail[:rail.index("function renderBoard()")]
    # Deadline order: lock_epoch first, board rank as tiebreak.
    assert "lock_epoch" in rail
    # Count line from real data: moves across X of Y leagues.
    assert "' across '" in rail and "' leagues'" in rail
    # No-moves state, exact copy from the mock spec.
    assert "No moves right now" in rail
    assert "Nothing beats what you have." in rail
    assert "leagues scanned." in rail
    # Dismissed and done moves never reach the rail.
    assert "DISMISSED" in rail and "moveDoneState" in rail
    # The board load path renders the rail, not the full board.
    go = js[js.index("function __pfMovesGo(attempt)"):]
    assert "renderRail()" in go
