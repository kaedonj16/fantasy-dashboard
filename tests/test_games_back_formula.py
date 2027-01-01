"""Pins for the canonical games-back (GB) formula.

Standard GB of a trailing team behind a reference (leader) row:

    GB = ((W_ref - W) + (L - L_ref)) / 2

Pinned 2027-01-01 after a report of a Wrapped slide reading
"13-3 - 4.5 GB" behind a 15-1 leader: on those records the only
correct value is 2.0. Every GB figure the site renders flows
through utils.standings._games_back (utils/playoff_picture
re-exports it; the standings page and the playoff-picture status
cell read it) or the identical dict form in gm_brief, so the
formula is pinned here on the reported case plus the edge cases:
an odd win/loss-gap sum (half game), equal records (0), and
tied records (a tie is worth half a win, so it moves GB by half
a game against an otherwise equal loss column).
"""
import pytest

pytest.importorskip("flask")

from utils.standings import _games_back
from utils.playoff_picture import compute_playoff_picture
from dashboard_services.gm_brief import _games_back as _gb_dict


def test_reported_case_15_1_vs_13_3_is_2():
    # ((15 - 13) + (3 - 1)) / 2 = 2.0 -- never 4.5.
    assert _games_back(15, 1, 13, 3) == 2.0


def test_odd_gap_sum_is_a_half_game():
    assert _games_back(12, 2, 10, 3) == 1.5   # (2 + 1) / 2
    assert _games_back(10, 3, 9, 3) == 0.5    # (1 + 0) / 2


def test_equal_records_are_zero_back():
    assert _games_back(11, 3, 11, 3) == 0.0
    assert _games_back(15, 1, 15, 1) == 0.0


def test_tied_records_are_absorbed():
    # 10-3-1 vs 9-4-1 (14 played each): the W/L form already
    # prices the tie -- ((10 - 9) + (4 - 3)) / 2 = 1.0.
    assert _games_back(10, 3, 9, 4) == 1.0
    # 10-3-1 vs 10-4-0 (14 played each): same wins, but the
    # leader's tie beats the trailer's extra loss by half a game.
    assert _games_back(10, 3, 10, 4) == 0.5


def test_gm_brief_dict_form_agrees():
    leader = {"wins": 15, "losses": 1}
    chaser = {"wins": 13, "losses": 3}
    assert _gb_dict(leader, chaser) == 2.0
    assert _gb_dict(leader, leader) == 0.0


def test_playoff_picture_gb_wiring():
    # Finished 16-game season, 6 playoff spots. The picture's GB
    # is measured from the cut line: an inside team's cushion is
    # its GB over the first team out, an outside team's GB is to
    # the last team in -- both through the same formula.
    teams = [
        {"id": 1, "name": "A", "wins": 15, "losses": 1, "pf": 2400},
        {"id": 2, "name": "B", "wins": 13, "losses": 3, "pf": 2300},
        {"id": 3, "name": "C", "wins": 12, "losses": 4, "pf": 2200},
        {"id": 4, "name": "D", "wins": 11, "losses": 5, "pf": 2100},
        {"id": 5, "name": "E", "wins": 10, "losses": 6, "pf": 2000},
        {"id": 6, "name": "F", "wins": 9,  "losses": 7, "pf": 1900},
        {"id": 7, "name": "G", "wins": 8,  "losses": 8, "pf": 1800},
        {"id": 8, "name": "H", "wins": 7,  "losses": 9, "pf": 1700},
    ]
    res = {r["name"]: r for r in compute_playoff_picture(
        teams, playoff_spots=6, total_regular_weeks=16)}
    # B (13-3) inside: cushion over first-out G (8-8) is
    # ((13 - 8) + (8 - 3)) / 2 = 5.0.
    assert res["B"]["games_back"] == 5.0
    # G (8-8) outside: GB to last-in F (9-7) is
    # ((9 - 8) + (8 - 7)) / 2 = 1.0.
    assert res["G"]["games_back"] == 1.0
