"""confirmed_placement_finish: fail-closed bracket placement reads.

Backs the live Personal Season Wrapped (Kaedon, 2026-12-30): a
current-season deck may print a finish only when a DECIDED bracket
match names it -- the winners final (1/2), a decided placement match
(p / p+1), or the losers final's loser as last place. Standings
order, absence, and undecided matches never manufacture a place.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from utils.standings import confirmed_placement_finish  # noqa: E402


# 8-team winners bracket, fully decided. Finals round carries the
# p == 1 championship plus the p == 3 / 5 / 7 placement games,
# exactly the shape Sleeper serves.
WINNERS_DECIDED = [
    {"r": 1, "m": 1, "t1": 1, "t2": 8, "w": 1, "l": 8},
    {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": 4, "l": 5},
    {"r": 1, "m": 3, "t1": 3, "t2": 6, "w": 6, "l": 3},
    {"r": 1, "m": 4, "t1": 2, "t2": 7, "w": 2, "l": 7},
    {"r": 2, "m": 5, "t1": 1, "t2": 4, "w": 1, "l": 4},
    {"r": 2, "m": 6, "t1": 6, "t2": 2, "w": 2, "l": 6},
    {"r": 3, "m": 7, "t1": 1, "t2": 2, "w": 1, "l": 2, "p": 1},
    {"r": 3, "m": 8, "t1": 4, "t2": 6, "w": 4, "l": 6, "p": 3},
    {"r": 3, "m": 9, "t1": 5, "t2": 3, "w": 5, "l": 3, "p": 5},
    {"r": 3, "m": 10, "t1": 8, "t2": 7, "w": 8, "l": 7, "p": 7},
]

# Losers bracket (loser advances), decided final with p == 1:
# roster 9 lost every game including the final.
LOSERS_DECIDED = [
    {"r": 1, "m": 1, "t1": 9, "t2": 12, "w": 12, "l": 9},
    {"r": 1, "m": 2, "t1": 10, "t2": 11, "w": 11, "l": 10},
    {"r": 2, "m": 3, "t1": 9, "t2": 10, "w": 10, "l": 9, "p": 1},
]

# No p anywhere (ESPN-style): the final is the lone last-round match
# and its slots resolve through the decided semifinal feeders.
WINNERS_FEEDER_FINAL = [
    {"r": 1, "m": 1, "t1": 1, "t2": 2, "w": 1, "l": 2},
    {"r": 1, "m": 2, "t1": 3, "t2": 4, "w": 3, "l": 4},
    {"r": 2, "m": 3, "t1": None, "t2": None,
     "t1_from": {"w": 1}, "t2_from": {"w": 2}, "w": 3, "l": 1},
]


def test_champion_and_runner_up_from_decided_final():
    assert confirmed_placement_finish(WINNERS_DECIDED, [], 1) == 1
    assert confirmed_placement_finish(WINNERS_DECIDED, [], 2) == 2
    # Roster ids compare as strings, like every other bracket read.
    assert confirmed_placement_finish(WINNERS_DECIDED, [], "1") == 1


def test_decided_placement_match_places_both_teams():
    assert confirmed_placement_finish(WINNERS_DECIDED, [], 5) == 5
    assert confirmed_placement_finish(WINNERS_DECIDED, [], 3) == 6
    assert confirmed_placement_finish(WINNERS_DECIDED, [], 4) == 3
    assert confirmed_placement_finish(WINNERS_DECIDED, [], 6) == 4


def test_feeder_resolved_final_without_p():
    assert confirmed_placement_finish(WINNERS_FEEDER_FINAL, [], 3) == 1
    assert confirmed_placement_finish(WINNERS_FEEDER_FINAL, [], 1) == 2


def test_undecided_final_manufactures_nothing():
    bracket = [dict(b) for b in WINNERS_DECIDED]
    bracket[6] = {"r": 3, "m": 7, "t1": 1, "t2": 2, "p": 1}
    assert confirmed_placement_finish(bracket, [], 1) is None
    assert confirmed_placement_finish(bracket, [], 2) is None


def test_undecided_placement_match_is_none():
    bracket = [dict(b) for b in WINNERS_DECIDED]
    bracket[8] = {"r": 3, "m": 9, "t1": 5, "t2": 3, "p": 5}
    assert confirmed_placement_finish(bracket, [], 5) is None
    assert confirmed_placement_finish(bracket, [], 3) is None


def test_duplicated_placement_place_is_ambiguous():
    bracket = WINNERS_DECIDED + [
        {"r": 3, "m": 11, "t1": 5, "t2": 8, "w": 5, "l": 8, "p": 5},
    ]
    assert confirmed_placement_finish(bracket, [], 5) is None


def test_absent_team_and_empty_brackets_are_none():
    assert confirmed_placement_finish(WINNERS_DECIDED, [], 99) is None
    assert confirmed_placement_finish([], [], 1) is None
    assert confirmed_placement_finish(None, None, 1) is None
    assert confirmed_placement_finish(WINNERS_DECIDED, [], None) is None


def test_losers_final_loser_is_last_place():
    assert confirmed_placement_finish(
        [], LOSERS_DECIDED, 9, n_teams=12) == 12
    # Without the field size the place number cannot be stated.
    assert confirmed_placement_finish([], LOSERS_DECIDED, 9) is None


def test_losers_final_winner_is_not_last():
    # Winning the toilet bowl is not last place, and no other match
    # in this bracket places them.
    assert confirmed_placement_finish(
        [], LOSERS_DECIDED, 10, n_teams=12) is None


def test_undecided_losers_final_is_none():
    bracket = [dict(b) for b in LOSERS_DECIDED]
    bracket[2] = {"r": 2, "m": 3, "t1": 9, "t2": 10, "p": 1}
    assert confirmed_placement_finish([], bracket, 9, n_teams=12) is None
