"""Two-week playoff rounds in matchup previews (PR 1, Dec 24 2026).

ESPN-shaped league: playoff_week_start 14, playoff_matchup_period_length
2, so Round 1 = Weeks 14+15 and the Championship = Weeks 16+17.

Regressions pinned here:
- Week 15 (Round 1, leg 2) must show Round 1 pairings, not the
  next round's TBD slots (the old rounds[week - start] offset did).
- Team totals aggregate both legs of the round.
- The preview stamps the round span + final-leg flag so settlement
  gates downstream never credit a win after leg 1.
- One-week leagues resolve exactly as before.
"""
from unittest import mock

import pytest

pytest.importorskip("flask")
pytest.importorskip("requests")
pytest.importorskip("pandas")

from dashboard_services.matchups import build_matchup_preview
from dashboard_services.service import (
    playoff_round_for_week,
    playoff_round_week_spans,
)

SETTINGS_2WK = {"playoff_week_start": 14, "playoff_matchup_period_length": 2}
SETTINGS_1WK = {"playoff_week_start": 14}

ROSTER_MAP = {str(i): f"Team {i}" for i in range(1, 5)}
PLAYERS = {f"p{i}": {"name": f"P{i}", "pos": "RB", "team": "KC"}
           for i in range(1, 5)}

# Round 1: 1v4, 2v3. Round 2 (championship): winners, unresolved.
BRACKET = [
    {"m": 1, "r": 1, "t1": 1, "t2": 4, "w": None, "l": None},
    {"m": 2, "r": 1, "t1": 2, "t2": 3, "w": None, "l": None},
    {"m": 3, "r": 2, "t1": None, "t2": None,
     "t1_from": {"w": 1}, "t2_from": {"w": 2}},
]

POINTS = {
    14: {1: 100.0, 4: 90.0, 2: 80.0, 3: 70.0},
    15: {1: 50.0, 4: 60.0, 2: 55.0, 3: 45.0},
    16: {1: 0.0, 4: 0.0, 2: 0.0, 3: 0.0},
    17: {1: 0.0, 4: 0.0, 2: 0.0, 3: 0.0},
}


def _rosters():
    return [
        {"roster_id": i, "owner_id": f"o{i}", "players": [f"p{i}"],
         "starters": [f"p{i}"], "reserve": [],
         "settings": {"wins": 10, "losses": 4}}
        for i in range(1, 5)
    ]


def _users():
    return [{"user_id": f"o{i}", "roster_id": i, "display_name": f"U{i}"}
            for i in range(1, 5)]


def _rows_for_week(week):
    pts = POINTS.get(week, {})
    rows = []
    for rid, p in pts.items():
        rows.append({"matchup_id": 1, "roster_id": rid, "points": p,
                     "projected_points": 100.0,
                     "starters": [f"p{rid}"], "players": [f"p{rid}"],
                     "players_points": {}})
    return rows


def _preview(week, settings):
    def _gm(platform, league_id, wk, season, **kw):
        return _rows_for_week(wk)

    brackets = {"winners": BRACKET, "losers": []}
    with mock.patch("dashboard_services.matchups.get_matchups",
                    side_effect=_gm), \
            mock.patch("dashboard_services.matchups.get_rosters",
                       return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users",
                       return_value=_users()), \
            mock.patch("dashboard_services.matchups.get_league_settings",
                       return_value={}), \
            mock.patch("dashboard_services.matchups.get_league",
                       return_value={}), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar",
                       return_value=""):
        return build_matchup_preview(
            league_id="L1", week=week, roster_map=ROSTER_MAP,
            players_map=PLAYERS, season="2026", platform="espn",
            league_settings=settings)


def _by_pair(preview):
    out = {}
    for m in preview:
        key = tuple(sorted(
            (m["left"]["roster_id"], m["right"]["roster_id"]), key=int))
        out[key] = m
    return out


# --- resolver -----------------------------------------------------------

def test_spans_two_week_rounds():
    spans = playoff_round_week_spans(14, [1, 2], SETTINGS_2WK)
    assert spans == {1: (14, 15), 2: (16, 17)}


def test_resolver_week15_is_round1_final_leg():
    info = playoff_round_for_week(14, [1, 2], SETTINGS_2WK, 15)
    assert info["round"] == 1
    assert info["span"] == (14, 15)
    assert info["is_final_leg"] is True


def test_resolver_week14_is_mid_round():
    info = playoff_round_for_week(14, [1, 2], SETTINGS_2WK, 14)
    assert info["round"] == 1
    assert info["is_final_leg"] is False
    assert info["round_complete"] is False


def test_resolver_week17_is_championship_final_leg():
    info = playoff_round_for_week(14, [1, 2], SETTINGS_2WK, 17)
    assert info["round"] == 2
    assert info["is_final_leg"] is True


def test_resolver_one_week_league_matches_old_offset():
    for wk, rnd in ((14, 1), (15, 2)):
        info = playoff_round_for_week(14, [1, 2], SETTINGS_1WK, wk)
        assert info["round"] == rnd
        assert info["span"] == (wk, wk)
        assert info["is_final_leg"] is True


# --- preview ------------------------------------------------------------

def test_week15_shows_round1_pairings_not_next_round():
    preview = _preview(15, SETTINGS_2WK)
    pairs = _by_pair(preview)
    assert set(pairs) == {("1", "4"), ("2", "3")}
    for m in preview:
        assert m["bracket_round"] == 1


def test_week15_totals_aggregate_both_legs():
    preview = _preview(15, SETTINGS_2WK)
    pairs = _by_pair(preview)
    m = pairs[("1", "4")]
    totals = {blk["roster_id"]: blk["pts_total"]
              for blk in (m["left"], m["right"])}
    assert totals == {"1": 150.0, "4": 150.0}
    proj = {blk["roster_id"]: blk["proj_total"]
            for blk in (m["left"], m["right"])}
    assert proj == {"1": 200.0, "4": 200.0}


def test_week14_stamped_mid_round_not_final_leg():
    preview = _preview(14, SETTINGS_2WK)
    assert preview
    for m in preview:
        assert m["round_span"] == [14, 15]
        assert m["round_is_final_leg"] is False
        assert m["round_cumulative"] is True


def test_week15_stamped_final_leg():
    preview = _preview(15, SETTINGS_2WK)
    for m in preview:
        assert m["round_span"] == [14, 15]
        assert m["round_is_final_leg"] is True
        assert m["mid_round_leg"] is False


def test_week14_stamped_mid_round_leg_for_settlement_gates():
    preview = _preview(14, SETTINGS_2WK)
    for m in preview:
        assert m["mid_round_leg"] is True


def test_one_week_league_week15_shows_round2():
    """No round-length in settings: the old offset behavior is kept —
    Week 15 is Round 2, whose slots are unresolved feeders (TBD)."""
    preview = _preview(15, SETTINGS_1WK)
    assert preview
    for m in preview:
        assert m["bracket_round"] == 2
        assert m["round_cumulative"] is False
        assert m["round_is_final_leg"] is True
