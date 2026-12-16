"""ESPN bracket tests built from a REAL captured payload.

The fixtures are the actual mMatchupScore schedule + mTeam
playoffSeed values of ESPN league 252353 (a public 10-team league,
4 playoff teams, two-week playoff rounds), captured 2026-12-15 from
lm-api-reads.fantasy.espn.com and trimmed to the fields the bracket
path reads. 2024 is the completed bracket; 2026 is the same league
mid-semifinals (the shape that produced the live bug: only the first
playoff round materialized, every game UNDECIDED).

The regression being pinned: the schedule used to be read from the
mMatchup view, whose entries carry no playoffTierType at all, so the
tier filter never fired and the winners bracket swept in the
consolation ladder -- the whole league rendered as one "Finals"
column. These tests fail on that behavior.
"""
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("pandas")

sys.path.insert(0, ".")

from dashboard_services.providers import espn_api

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _load(season):
    with open(os.path.join(FIXTURES, f"espn_bracket_252353_{season}.json")) as fh:
        return json.load(fh)


def _fake_league(fixture):
    settings = SimpleNamespace(**fixture["settings"])
    teams = [
        SimpleNamespace(team_id=t["id"], standing=t["playoffSeed"])
        for t in fixture["teams"]
    ]
    return SimpleNamespace(settings=settings, teams=teams)


def _bracket(season, kind):
    fixture = _load(season)
    with patch.object(espn_api, "_playoff_schedule_cached",
                      return_value=fixture["schedule"]), \
         patch.object(espn_api, "_league",
                      return_value=_fake_league(fixture)):
        return espn_api.espn_get_bracket_like("252353", season, kind)


def _field(matches):
    return {m[s] for m in matches for s in ("t1", "t2") if m.get(s) is not None}


# ---------------------------------------------------------------- 2024

def test_2024_winners_bracket_is_the_real_bracket():
    out = _bracket(2024, "winners")
    games = [m for m in out if not m.get("p")]
    assert len(games) == 3
    by_round = {}
    for m in games:
        by_round.setdefault(m["r"], []).append(m)
    assert sorted(by_round) == [1, 2]
    semis = by_round[1]
    assert {frozenset((m["t1"], m["t2"])) for m in semis} == {
        frozenset((3, 12)), frozenset((1, 10))}
    assert {m["w"] for m in semis} == {12, 10}
    final = by_round[2][0]
    assert {final["t1"], final["t2"]} == {10, 12}
    assert final["w"] == 10 and final["l"] == 12
    # The final is wired to both semifinals.
    assert final["t1_from"] and final["t1_from"].get("w") is not None
    assert final["t2_from"] and final["t2_from"].get("w") is not None
    # The field is the 4 playoff teams, not the whole league.
    assert _field(out) == {3, 1, 10, 12}
    # Match ids stay unique across the merged bracket.
    assert len({m["m"] for m in out}) == len(out)


def test_2024_placement_game_is_the_semifinal_losers():
    out = _bracket(2024, "winners")
    placement = [m for m in out if m.get("p")]
    assert len(placement) == 1
    game = placement[0]
    assert game["p"] == 3
    assert {game["t1"], game["t2"]} == {3, 1}  # the two semifinal losers
    assert game["w"] == 3
    assert game["t1_from"].get("l") is not None
    assert game["t2_from"].get("l") is not None


def test_2024_losers_bracket_is_the_consolation_ladder_only():
    out = _bracket(2024, "losers")
    assert len(out) == 6
    assert _field(out) == {11, 8, 13, 4, 5, 6}
    assert {m["r"] for m in out} == {1, 2}
    # No winners-bracket team leaks into the ladder.
    assert not (_field(out) & {3, 1, 10, 12})


def test_eight_team_field_replaces_projected_placement_game():
    """Same captured mMatchupScore field shape, extended to an
    eight-team field: the projected bracket supplies its own 3rd-place
    match, so a served placement game must replace it, not duplicate
    it."""
    def game(mid, period, tier, home, away, winner):
        return {
            "id": mid,
            "matchupPeriodId": period,
            "playoffTierType": tier,
            "winner": winner,
            "home": {"teamId": home, "totalPoints": 100.0},
            "away": {"teamId": away, "totalPoints": 90.0},
        }

    schedule = [
        game(1, 15, "WINNERS_BRACKET", 1, 8, "HOME"),
        game(2, 15, "WINNERS_BRACKET", 4, 5, "HOME"),
        game(3, 15, "WINNERS_BRACKET", 2, 7, "HOME"),
        game(4, 15, "WINNERS_BRACKET", 3, 6, "HOME"),
        game(5, 16, "WINNERS_BRACKET", 1, 4, "HOME"),
        game(6, 16, "WINNERS_BRACKET", 2, 3, "AWAY"),
        game(7, 17, "WINNERS_BRACKET", 1, 3, "AWAY"),
        game(8, 17, "WINNERS_CONSOLATION_LADDER", 4, 2, "HOME"),
    ]
    league = SimpleNamespace(
        settings=SimpleNamespace(
            reg_season_count=14,
            playoff_team_count=8,
            playoff_matchup_period_length=1,
        ),
        teams=[
            SimpleNamespace(team_id=i, standing=i)
            for i in range(1, 13)
        ],
    )
    with patch.object(espn_api, "_playoff_schedule_cached",
                      return_value=schedule), \
         patch.object(espn_api, "_league", return_value=league):
        out = espn_api.espn_get_bracket_like("252353", 2026, "winners")

    placement = [m for m in out if m.get("p")]
    assert len(out) == 8
    assert len(placement) == 1
    assert placement[0]["p"] == 3
    assert {placement[0]["t1"], placement[0]["t2"]} == {4, 2}
    assert len({m["m"] for m in out}) == len(out)


# ---------------------------------------------------------------- 2026

def test_2026_in_progress_bracket_completes_from_the_field():
    out = _bracket(2026, "winners")
    # Only the semifinals are served; the final must project, and no
    # consolation team may appear anywhere.
    assert _field(out) == {6, 11, 5, 3}
    by_round = {}
    for m in out:
        by_round.setdefault(m["r"], []).append(m)
    assert sorted(by_round) == [1, 2]
    semis = by_round[1]
    assert {frozenset((m["t1"], m["t2"])) for m in semis} == {
        frozenset((6, 3)), frozenset((11, 5))}
    final = by_round[2][0]
    assert final["t1"] is None and final["t2"] is None
    assert final["t1_from"].get("w") is not None
    assert final["t2_from"].get("w") is not None


def test_2026_undecided_games_have_no_winner_despite_live_points():
    """ESPN marks in-progress games UNDECIDED while totalPoints are
    already non-zero (99.38 vs 84.86 in the fixture). The old points
    fallback crowned the live leader mid-round."""
    out = _bracket(2026, "winners")
    semis = [m for m in out if m["r"] == 1]
    assert len(semis) == 2
    assert all(m["w"] is None and m["l"] is None for m in semis)


def test_2026_rendered_bracket_has_real_rounds():
    from dashboard_services.service import (
        playoff_bracket, playoff_round_week_spans,
    )
    out = _bracket(2026, "winners")
    names = {6: "Seed One", 11: "Seed Two", 5: "Seed Three", 3: "Seed Four"}
    meta = {str(t): {"record": "9-4", "pf": 1500.0} for t in names}
    spans = playoff_round_week_spans(
        14, [1, 2], {"playoff_matchup_period_length": 2})
    html = playoff_bracket(
        out, roster_name_map=names, roster_avatar_map={},
        team_meta=meta, playoff_week_start=14, round_weeks=spans,
        as_of_week=14,
    )
    assert "Semifinals" in html
    assert "Finals" in html
    assert "4 playoff teams" in html
    assert "Weeks 14-15" in html and "Weeks 16-17" in html
    # None of the six consolation teams is rendered.
    for tid in (1, 8, 13, 4, 10, 12):
        assert f"data-roster-id='{tid}'" not in html
