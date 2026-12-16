"""Derived-bracket (Fleaflicker / MFL) field pruning + completion.

Fleaflicker and MFL publish no bracket object; their get_bracket
derives one from playoff-week matchup rows via
utils.standings.derive_or_project_bracket. Both platforms schedule
consolation games for non-qualifiers during playoff weeks (verified
live on Fleaflicker league 92916, 2026-12-15: its week-15 scoreboard
holds 6 games for a 12-team league whose playoff field is 8, and the
derived bracket served all 12 teams as one round).

These tests use the exact row shape the providers' get_matchups
returns ({roster_id, matchup_id, points, ...}) and the 92916 shape:
12 teams, 8-team field, playoffs from week 15.
"""
import sys

import pytest

pytest.importorskip("pandas")

sys.path.insert(0, ".")

from utils.standings import derive_or_project_bracket

SEEDS = list(range(101, 113))  # 12 teams in standings order
FIELD = SEEDS[:8]


def _rows(games, week=15, points=None, mfl_shape=False):
    rows = []
    for mid, (a, b) in enumerate(games, 1):
        for rid in (a, b):
            row = {"roster_id": rid, "matchup_id": mid,
                   "points": (points or {}).get(rid, 0.0)}
            if mfl_shape:
                row.update({"week": week, "players": [],
                            "starters": [], "custom_points": None})
            rows.append(row)
    return rows


# Quarterfinals in canonical seed order + two consolation games.
QF = [(101, 108), (104, 105), (102, 107), (103, 106)]
CONSOLATION = [(109, 112), (110, 111)]


def _field_of(matches):
    return {m[s] for m in matches for s in ("t1", "t2") if m.get(s) is not None}


def test_bracket_set_moment_prunes_consolation_and_completes():
    """Week 15 scheduled, nothing played: the served field is the 8
    playoff teams (not all 12), and the unplayed rounds project."""
    out = derive_or_project_bracket(
        matchups_by_week={15: _rows(QF + CONSOLATION)},
        playoff_week_start=15,
        seed_roster_ids=SEEDS,
        playoff_teams=8,
    )
    assert _field_of(out) == set(FIELD)
    by_round = {}
    for m in out:
        by_round.setdefault(m["r"], []).append(m)
    assert sorted(by_round) == [1, 2, 3]
    assert len(by_round[1]) == 4
    assert {frozenset((m["t1"], m["t2"])) for m in by_round[1]} == {
        frozenset(g) for g in QF}
    # Later rounds are projected and wired to the quarterfinals.
    for m in by_round[2] + by_round[3]:
        assert m.get("projected")
    assert by_round[2][0]["t1_from"].get("w") is not None


def test_decided_quarterfinals_resolve_into_semifinals():
    points = {101: 120.0, 108: 100.0, 104: 110.0, 105: 90.0,
              102: 130.0, 107: 80.0, 103: 115.0, 106: 95.0,
              109: 99.0, 112: 88.0, 110: 77.0, 111: 66.0}
    out = derive_or_project_bracket(
        matchups_by_week={15: _rows(QF + CONSOLATION, points=points,
                                     mfl_shape=True)},
        playoff_week_start=15,
        seed_roster_ids=SEEDS,
        playoff_teams=8,
    )
    assert _field_of(out) == set(FIELD)
    semis = [m for m in out if m["r"] == 2]
    assert {frozenset((m["t1"], m["t2"])) for m in semis} == {
        frozenset((101, 104)), frozenset((102, 103))}
    assert all(m["w"] is None for m in semis)
    qf_winners = {m["w"] for m in out if m["r"] == 1}
    assert qf_winners == {101, 104, 102, 103}


def test_unverified_stated_size_does_not_drop_real_games():
    """The live 92916 trap: the Fleaflicker adapter's unverified
    default says 6 playoff teams, but the real field is 8 and the
    quarterfinals pair (1,8), (2,7), (3,4), (5,6) in seed order.
    Pruning by the stated 6 would drop the 1v8 and 2v7 games. The
    structural inference must overrule the default."""
    games = [(101, 108), (102, 107), (103, 104), (105, 106),
             (110, 112), (109, 111)]
    out = derive_or_project_bracket(
        matchups_by_week={15: _rows(games)},
        playoff_week_start=15,
        seed_roster_ids=SEEDS,
        playoff_teams=6,  # the adapter's unverified default
    )
    assert _field_of(out) == set(FIELD)
    by_round = {}
    for m in out:
        by_round.setdefault(m["r"], []).append(m)
    assert {frozenset((m["t1"], m["t2"])) for m in by_round[1]} == {
        frozenset(g) for g in games[:4]}


def test_no_qualifying_field_keeps_legacy_passthrough():
    """Pairings that cross every seed prefix (1v12, 2v11, ...) admit
    no field inference: the games pass through unpruned rather than
    risk dropping real winners games."""
    games = [(101, 112), (102, 111), (103, 110),
             (104, 109), (105, 108), (106, 107)]
    out = derive_or_project_bracket(
        matchups_by_week={15: _rows(games)},
        playoff_week_start=15,
        seed_roster_ids=SEEDS,
        playoff_teams=8,
    )
    assert _field_of(out) == set(SEEDS)


def test_unknown_field_keeps_legacy_passthrough():
    """Without a resolved field (no seed order / playoff size), the
    derivation cannot tell consolation games apart and keeps its
    long-standing fail-soft behavior rather than guessing."""
    out = derive_or_project_bracket(
        matchups_by_week={15: _rows(QF + CONSOLATION)},
        playoff_week_start=15,
        seed_roster_ids=None,
        playoff_teams=0,
    )
    assert _field_of(out) == set(SEEDS)
