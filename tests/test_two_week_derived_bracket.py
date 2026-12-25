"""Two-week playoff rounds in derived brackets + league-rules storage.

Chunk C of the two-week playoff rounds fix (audit break #1 + the
league_rules persistence gap): Fleaflicker/MFL derive their brackets
from weekly scoreboards, and the derivation used to crown a winner per
WEEK. With a confirmed round length of 2, consecutive weeks group into
one round, scores aggregate across both legs, and a round crowns its
winner only once its second week has scored -- never off leg 1 alone.
The default (no round length anywhere) stays the historical one-week
behavior byte for byte.
"""
import pytest

from utils import league_rules as lr
from utils.standings import (
    derive_bracket_from_matchups,
    derive_or_project_bracket,
)


def _rows(*games):
    """games: (matchup_id, rid, points, rid, points) -> matchup rows."""
    rows = []
    for mid, r1, p1, r2, p2 in games:
        rows.append({"roster_id": r1, "matchup_id": mid, "points": p1})
        rows.append({"roster_id": r2, "matchup_id": mid, "points": p2})
    return rows


# R1 (weeks 14+15): 1 led leg 1 but loses the aggregate to 4;
# 2 beats 3 on aggregate. Final (weeks 16+17): 4 vs 2, 2 wins it.
_TWO_WEEK = {
    14: _rows((1, 1, 100, 4, 90), (2, 2, 80, 3, 95)),
    15: _rows((1, 1, 50, 4, 70), (2, 2, 60, 3, 40)),
    16: _rows((1, 4, 100, 2, 100)),
    17: _rows((1, 4, 30, 2, 50)),
}


def test_two_week_rounds_aggregate_and_crown_one_winner_per_round():
    games = derive_bracket_from_matchups(
        _TWO_WEEK, 14, weeks_per_round=2)
    assert len(games) == 3
    by_round = {}
    for g in games:
        by_round.setdefault(g["r"], []).append(g)
    assert sorted(by_round) == [1, 2]
    r1 = {g["w"]: g for g in by_round[1]}
    # Aggregate, not leg 1: 1 outscored 4 in week 14 (100-90) but lost
    # the round 150-160; 2 beat 3 140-135.
    assert set(r1) == {4, 2}
    assert r1[4]["l"] == 1 and r1[2]["l"] == 3
    # Shape compatibility: round's first leg supplies m / week.
    assert all(g["week"] == 14 and g["derived"] for g in by_round[1])
    final = by_round[2][0]
    assert (final["t1"], final["t2"]) == (4, 2)
    assert final["w"] == 2 and final["l"] == 4  # 130 vs 150 aggregate
    assert final["week"] == 16


def test_two_week_round_has_no_winner_after_leg_one_only():
    games = derive_bracket_from_matchups(
        {14: _TWO_WEEK[14]}, 14, weeks_per_round=2)
    assert len(games) == 2
    assert all(g["r"] == 1 for g in games)
    assert all(g["w"] is None and g["l"] is None for g in games)


def test_two_week_round_unplayed_second_leg_crowns_nobody():
    by_week = {
        14: _TWO_WEEK[14],
        15: _rows((1, 1, 0, 4, 0), (2, 2, 0, 3, 0)),
    }
    games = derive_bracket_from_matchups(by_week, 14, weeks_per_round=2)
    assert all(g["w"] is None and g["l"] is None for g in games)


def test_two_week_round_decides_only_pairings_whose_second_leg_scored():
    by_week = {
        14: _TWO_WEEK[14],
        15: _rows((1, 1, 50, 4, 70)),  # pairing 2 has no leg 2 yet
    }
    games = derive_bracket_from_matchups(by_week, 14, weeks_per_round=2)
    by_pair = {(g["t1"], g["t2"]): g for g in games}
    assert by_pair[(1, 4)]["w"] == 4
    assert by_pair[(2, 3)]["w"] is None and by_pair[(2, 3)]["l"] is None


def test_two_week_tied_aggregate_stays_undecided():
    by_week = {
        14: _rows((1, 1, 100, 4, 90)),
        15: _rows((1, 1, 50, 4, 60)),  # 150-150 aggregate
    }
    games = derive_bracket_from_matchups(by_week, 14, weeks_per_round=2)
    assert games[0]["w"] is None and games[0]["l"] is None


def test_default_one_week_behavior_unchanged():
    games = derive_bracket_from_matchups({14: _TWO_WEEK[14]}, 14)
    assert len(games) == 2
    assert {g["w"] for g in games} == {1, 3}  # per-week winners, as before
    assert all(g["r"] == 1 and g["week"] == 14 for g in games)


@pytest.mark.parametrize("bad", [None, 0, 3, "x"])
def test_unconfirmed_round_length_fails_closed_to_one_week(bad):
    games = derive_bracket_from_matchups(
        {14: _TWO_WEEK[14]}, 14, weeks_per_round=bad)
    assert {g["w"] for g in games} == {1, 3}


def test_derive_or_project_forwards_weeks_per_round():
    games = derive_or_project_bracket(
        matchups_by_week={14: _TWO_WEEK[14], 15: _TWO_WEEK[15]},
        playoff_week_start=14,
        seed_roster_ids=None,
        playoff_teams=4,
        weeks_per_round=2,
    )
    assert len(games) == 2
    assert {g["w"] for g in games} == {4, 2}
    # And without the input it keeps crowning per week.
    games = derive_or_project_bracket(
        matchups_by_week={14: _TWO_WEEK[14]},
        playoff_week_start=14,
        seed_roster_ids=None,
        playoff_teams=4,
    )
    assert {g["w"] for g in games} == {1, 3}


# ── league_rules: playoff_matchup_period_length persistence ─────────

@pytest.fixture()
def store(monkeypatch):
    holder = {"stored": None, "saved": []}

    def fake_fetch(platform, league_id, season):
        return holder["stored"]

    def fake_store(record):
        holder["saved"].append(dict(record))
        holder["stored"] = dict(record)
        return True

    monkeypatch.setattr(lr, "_fetch_record", fake_fetch)
    monkeypatch.setattr(lr, "_store_record", fake_store)
    lr._DERIVE_ATTEMPTED.clear()
    return holder


def test_period_length_is_a_rule_field_with_storage():
    assert "playoff_matchup_period_length" in lr._RULE_FIELDS
    assert "playoff_matchup_period_length" in lr._CREATE_SQL
    rec = lr._blank_record("espn", "1", 2026)
    assert rec["playoff_matchup_period_length"] is None
    row = lr._row_to_record({
        "platform": "espn", "league_id": "1", "season": 2026,
        "playoff_matchup_period_length": "2",
    })
    assert row["playoff_matchup_period_length"] == 2


def test_feed_values_carry_period_length():
    out = lr._feed_values("espn", {
        "playoff_teams": 4, "playoff_week_start": 14,
        "playoff_matchup_period_length": 2,
    })
    assert out["playoff_matchup_period_length"] == 2


def test_feed_round_trip_persists_period_length(store):
    out = lr.resolve_league_rules(
        "espn", "42", 2026,
        provider_settings={
            "playoff_teams": 4, "playoff_week_start": 14,
            "playoff_matchup_period_length": 2,
        },
        total_rosters=10,
    )
    assert out["source"] == lr.SOURCE_FEED
    assert out["playoff_matchup_period_length"] == 2
    assert store["saved"][-1]["playoff_matchup_period_length"] == 2


def test_resolved_playoff_format_returns_round_length(store):
    rec = lr._blank_record("fleaflicker", "92916", 2026)
    rec.update(
        source=lr.SOURCE_USER_CONFIRMED, playoff_teams=8,
        playoff_week_start=15, playoff_round_type=2,
        playoff_matchup_period_length=2,
    )
    store["stored"] = rec
    fmt = lr.resolved_playoff_format(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
    )
    assert fmt == {
        "playoff_teams": 8,
        "playoff_week_start": 15,
        "playoff_round_type": 2,
        "playoff_matchup_period_length": 2,
    }


def test_resolved_playoff_format_without_round_length_is_unchanged(store):
    rec = lr._blank_record("fleaflicker", "92916", 2026)
    rec.update(
        source=lr.SOURCE_USER_CONFIRMED, playoff_teams=8,
        playoff_week_start=15,
    )
    store["stored"] = rec
    fmt = lr.resolved_playoff_format(
        "fleaflicker", "92916", 2026,
        provider_settings={"playoff_teams": 6, "playoff_week_start": 15},
        total_rosters=12,
    )
    assert fmt == {"playoff_teams": 8, "playoff_week_start": 15}
