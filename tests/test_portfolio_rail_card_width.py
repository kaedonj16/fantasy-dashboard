"""Portfolio rail card-width fix (Kaedon live screenshot, 2026-12-21).

PR #3884's two-column layout kept the old full-width 3-across league
card grid inside the narrower main column, so cards squeezed to
~222px: team names truncated hard, records wrapped mid-number
("10-" / "4") and standings wrapped ("3rd /" then "10").

Fix: the rail shrinks to a fixed 296px and the main-column grid is
2 cards across at desktop widths (each card is at least as wide as
it was at full width before the rail), stepping to 1 across at
narrow widths; the phone swipe row from #3884 is untouched. Record
and standing never wrap. The Overview stat bar also centers its
cells vertically so the Leagues cell (no bar/sub-line of its own)
sits on the same center line as the barred cells.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("flask")
pytest.importorskip("pandas")

APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")


def _league(lid="1", name="Alpha", **kw):
    lg = {
        "league_id": lid, "name": name, "platform": "sleeper",
        "season": 2026, "wins": 10, "losses": 4, "ties": 0,
        "record": "10-4", "rank": 3, "total_teams": 12, "pf": 812.4,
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
        cross_pos={}, total_wins=10, total_losses=4, total_ties=0,
        current_week=15,
    )
    args.update(kw)
    with app.test_request_context("/"):
        return build_portfolio_body("kaedon", leagues, leagues, 2026, **args)


def test_rail_is_fixed_slim_and_main_grid_is_three_across():
    html = _render([_league()])
    # Rail: fixed 296px (was a 1fr share, ~342px of the 1040px page).
    assert "grid-template-columns:minmax(0,1fr) 296px" in html
    assert "grid-template-areas:'main rail'" in html
    # Main column: 3 across at desktop (2026-12-30 shrink: same
    # components, smaller text/padding, three on a row).
    assert ".pf-lg-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))" in html
    # Narrow step-down: 2 across (the <=640px swipe row still follows).
    assert "@media(max-width:1180px){.pf-lg-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}" in html


def test_record_and_standing_never_wrap():
    html = _render([_league()])
    rec = html[html.index(".pf-lg-rec{"):html.index(".pf-lg-rec{") + 200]
    assert "white-space:nowrap" in rec
    standing = html[html.index(".pf-lg-standing{"):html.index(".pf-lg-standing{") + 200]
    assert "white-space:nowrap" in standing


def test_stat_bar_cells_are_vertically_centered():
    # Row centers its cells; each cell is a centered flex column, so
    # all five big numbers share one visual center line whether or
    # not the cell carries a bar / sub-line under its label.
    assert "align-items:center;" in APP_PY.split(".pf-stat-bar{", 1)[1].split("}", 1)[0]
    stat = APP_PY.split(".pf-stat{", 1)[1].split("}", 1)[0]
    assert "justify-content:center" in stat
    assert "flex-direction:column" in stat and "align-items:center" in stat
    # The proj tile (a <button> cell) centers the same way.
    btn = APP_PY.split(".pf-stat-btn{", 1)[1].split("}", 1)[0]
    assert "justify-content:center" in btn


def test_no_banned_pill_radius_in_new_css():
    assert "border-radius:999px" not in APP_PY.split(".pf-layout{", 1)[1].split("@media (max-width:900px)", 1)[0]
