"""Eliminated league card on My Leagues (2026-12-16 design).

An eliminated card keeps the exact live-card template, slots and heights:
the Autopilot slot stays as a muted "Autopilot · Off · Season over" line,
the live matchup slot becomes a muted season-over block (Final standing +
track bar), and the palette turns down per content element via the
.pf-lg-eliminated modifier. The checkbox, favorite star and kebab are NOT
muted (no whole-card opacity, no rule targeting .pf-lg-tools).
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("pandas")
pytest.importorskip("flask")

APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")


def _league(league_id, name, wins, losses, rank, **extra):
    lg = {
        "league_id": league_id,
        "name": name,
        "platform": "sleeper",
        "season": 2026,
        "wins": wins,
        "losses": losses,
        "ties": 0,
        "record": f"{wins}-{losses}",
        "rank": rank,
        "total_teams": 10,
        "pf": 500.0,
        "total_value": 100.0,
        "all_players": {},
        "streak": ["L", "L", "L"],
        "urgency": 0,
        "pos_user_vals": {},
        "pos_league_avgs": {},
        "pos_user_pctile": {},
        "pos_user_rank": {},
        "offseason": False,
        "team_name": name,
        "is_favorite": False,
    }
    lg.update(extra)
    return lg


def _render(leagues):
    from app import app, build_portfolio_body

    tw = sum(l["wins"] for l in leagues)
    tl = sum(l["losses"] for l in leagues)
    with app.test_request_context("/"):
        return build_portfolio_body(
            "kaedon", leagues, leagues, 2026, num_leagues=len(leagues),
            total_wins=tw, total_losses=tl, current_week=16)


def _elim_html():
    elim = _league("1", "Rebuild from Hell", 3, 11, 9,
                   playoffs_started=True, playoff_alive=False)
    live = _league("2", "Caleb's Casting Couch", 10, 4, 3,
                   playoffs_started=True, playoff_alive=True)
    return _render([elim, live])


def test_eliminated_card_keeps_template_slots():
    html = _elim_html()
    assert "pf-lg-card pf-lg-eliminated" in html
    # Autopilot slot kept as a muted line so the band aligns.
    assert "pf-ap-line pf-ap-line--elim" in html
    assert "Autopilot &middot; Off &middot; Season over" in html
    # Matchup slot becomes the season-over block at the same position.
    assert "data-lg-final" in html
    assert "Season over &middot; No Week 16 matchup" in html
    assert "Final standing" in html
    # Standing bar filled to the standing position: 9th of 10 -> 90%.
    assert "style='width:90%'" in html


def test_live_card_has_no_eliminated_treatment():
    html = _elim_html()
    # Exactly one eliminated card and one season-over block in the grid.
    assert html.count("pf-lg-card pf-lg-eliminated") == 1
    assert html.count("data-lg-final") == 1
    assert html.count("class='pf-ap-line pf-ap-line--elim'") == 1


def test_eliminated_muting_is_per_element_never_whole_card():
    assert ".pf-lg-card.pf-lg-eliminated{opacity:.55;}" not in APP_PY
    assert "pf-lg-eliminated{opacity" not in APP_PY
    # Content elements are muted through the modifier...
    assert ".pf-lg-card.pf-lg-eliminated .pf-lg-rec{" in APP_PY
    assert ".pf-lg-card.pf-lg-eliminated .pf-lg-stats{" in APP_PY
    # ...and the controls container is never a muting target, so the
    # checkbox, star and kebab keep live-card colors and function.
    assert "pf-lg-eliminated .pf-lg-tools" not in APP_PY
    assert "pf-lg-eliminated .pf-lg-fav" not in APP_PY
    assert "pf-lg-eliminated .pf-lg-default" not in APP_PY
    assert "pf-lg-eliminated .pf-lg-menu-btn" not in APP_PY
