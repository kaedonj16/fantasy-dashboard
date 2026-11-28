"""Tests for the section 20.4 live room plumbing (migration 061).

The shipped R12 room price (prospect_model._room_multiplier_
for_season) reads room_games / room_mate_all_yds /
room_mate_rec_yds off each season row, and the RB efficiency
composite reads the pbp_* fields the same way. Frame rows have
carried both since gate_rows v7/v8; live rows carried neither,
because rookie_prospect_source_data had no columns and
load_prospects_from_db never selected them - every live season
priced its room at the 1.0 fail-closed default while the frame
gate that validated 3.11-3.14 includes the price
(roommate-suppression pass, 2026-11-27).

Covered here, against a fake DB (no live database):
1. Passthrough: the loader carries the stored room_*/pbp_*
   values into the season dicts the model scores.
2. The room price fires on the live path: a split-room RB
   loaded from stored rows prices production (and grade)
   above the same file loaded with NULL room fields, by the
   shipped multiplier.
3. Fail-closed: NULL room fields load as None, the multiplier
   is exactly 1.0, and the grade is identical to the same file
   with the room keys absent entirely (pre-plumbing behavior).
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import copy
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_building.rookie_pipeline import prospect_model as pm
from data_building.rookie_pipeline.pipeline import (
    load_prospects_from_db, _score_prospects)

ROOM_KEYS = ("room_games", "room_mate_all_yds", "room_mate_rec_yds")
PBP_KEYS = ("pbp_rush_att", "pbp_team_games", "pbp_exp12_rate",
            "pbp_exp20_rate", "pbp_stuff_ctx")


@pytest.fixture(autouse=True)
def _v3_model(monkeypatch):
    monkeypatch.setenv("PROSPECT_MODEL", "v3")
    monkeypatch.setenv("CFBD_PERSIST_STORE", "1")


# ── Fake DB ────────────────────────────────────────────────────────────────

class _FakeCursor:
    """psycopg-style cursor dispatching the loader's queries
    over in-memory row sets."""

    def __init__(self, state):
        self.state = state
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        s = " ".join(sql.split()).upper()
        if "FROM ROOKIE_PROFILES_SNAPSHOTS" in s:
            self._rows = []
        elif "ROOKIE_EVAL_METRICS" in s:  # per-season fallback rows
            self._rows = []
        elif "FROM ROOKIE_PROSPECT_SOURCE_DATA" in s:
            self._rows = [dict(r) for r in self.state["season_rows"]]
        elif "FROM ROOKIE_PROSPECT_ATHLETICISM" in s:
            self._rows = [dict(r) for r in self.state["ath_rows"]]
        elif "FROM ROOKIE_PROSPECT_RECRUITING" in s:
            self._rows = []
        elif "FROM ROOKIE_PROSPECT_WEPA" in s:
            self._rows = []
        elif "FROM ROOKIE_TEAM_CONTEXT" in s:
            self._rows = []
        elif "FROM ROOKIE_PROSPECTS" in s:
            self._rows = [dict(r) for r in self.state["prospect_rows"]]
        else:  # pragma: no cover - unexpected query in test
            raise AssertionError(f"Unexpected SQL in fake DB: {s[:80]}")

    def fetchall(self):
        return list(self._rows)


class _FakeConn:
    def __init__(self, state):
        self.state = state

    def cursor(self):
        return _FakeCursor(self.state)


def _season(season, gp, rush_yds, rec_yds, room=None, pbp=None):
    row = {
        "season": season, "games_played": gp,
        "pass_yards": None, "pass_tds": None, "pass_attempts": None,
        "completions": None, "interceptions": None,
        "rush_attempts": 113, "rush_yards": rush_yds, "rush_tds": 11,
        "receptions": 12, "targets": None, "receiving_yards": rec_yds,
        "receiving_tds": 1, "dominator_rating": 0.20,
        "market_share_yards": None, "market_share_tds": None,
        "yds_per_carry": None, "yds_per_reception": None,
        "yds_per_attempt": None, "completion_pct": None,
        "td_int_ratio": None, "team": "Notre Dame",
        "conference": None, "team_pass_rate": None,
        "team_pass_yards": 2900, "team_pass_tds": 25,
        "sagarin_team_rating": None, "team_total_yards": 5600,
        "team_total_tds": 60, "eval_snap_counts": None,
        "yards_after_catch": None, "yards_after_catch_per_reception": None,
        "avg_depth_of_target": None, "contested_catch_rate": None,
        "avoided_tackles": None, "drop_rate": None, "slot_rate": None,
        "wide_rate": None, "inline_rate": None, "pass_block_rate": None,
        "grades_offense": None, "grades_pass_block": None,
        "explosive_runs_10_plus": None, "breakaway_percentage": None,
        "elusive_rating": None, "pff_rushing_grade": None,
        "pff_passing_grade": None, "big_time_throw_rate": None,
        "adjusted_completion_rate": None, "pressure_to_sack_rate": None,
        "nfl_passer_rating": None,
    }
    for k in PBP_KEYS:
        row[k] = (pbp or {}).get(k)
    for k in ROOM_KEYS:
        row[k] = (room or {}).get(k)
    return row


def _state(room=None, pbp=None, drop_room_keys=False):
    """One split-room RB (a Price-shaped file): a modest own
    line next to an elite roommate line in the stored rows."""
    seasons = [
        _season(2024, 13, 651, 110, room=room, pbp=pbp),
        _season(2025, 12, 674, 90, room=room, pbp=pbp),
    ]
    if drop_room_keys:
        for s in seasons:
            for k in ROOM_KEYS + PBP_KEYS:
                s.pop(k, None)
    return {
        "prospect_rows": [{
            "player_id": "rb-split-1", "name": "Split Room Back",
            "position": "RB", "school": "Notre Dame", "age": 21.4,
            "height_inches": 70, "weight_lbs": 210,
            "draft_class_year": 2026, "early_declare": None,
        }],
        "season_rows": [dict(s, player_id="rb-split-1") for s in seasons],
        "ath_rows": [],
    }


# An elite roommate: ~137 all-purpose yards/game over 13 games.
ELITE_ROOM = {"room_games": 13, "room_mate_all_yds": 1789.0,
              "room_mate_rec_yds": 320.0}


def _load(state):
    return load_prospects_from_db(2026, _FakeConn(state))


def _score(prospects):
    return _score_prospects(copy.deepcopy(prospects), {},
                            active_season_year=2026, draft_year=2026,
                            run_date=date(2026, 11, 28))[0]


# ── 1. Passthrough ─────────────────────────────────────────────────────────

def test_loader_carries_room_and_pbp_fields():
    pbp = {"pbp_rush_att": 110, "pbp_team_games": 13,
           "pbp_exp12_rate": 0.18, "pbp_exp20_rate": 0.07,
           "pbp_stuff_ctx": -0.02}
    prospects = _load(_state(room=ELITE_ROOM, pbp=pbp))
    assert len(prospects) == 1
    seasons = prospects[0]["seasons"]
    assert len(seasons) == 2
    for s in seasons:
        assert s["room_games"] == 13
        assert s["room_mate_all_yds"] == 1789.0
        assert s["room_mate_rec_yds"] == 320.0
        assert s["pbp_rush_att"] == 110
        assert s["pbp_team_games"] == 13
        assert s["pbp_exp12_rate"] == 0.18
        assert s["pbp_exp20_rate"] == 0.07
        assert s["pbp_stuff_ctx"] == -0.02


# ── 2. The room price fires on the live path ───────────────────────────────

def test_room_price_fires_from_stored_rows():
    roomed = _score(_load(_state(room=ELITE_ROOM)))
    plain = _score(_load(_state(room=None)))
    loaded_season = _load(_state(room=ELITE_ROOM))[0]["seasons"][-1]
    mult = pm._room_multiplier_for_season(loaded_season, "RB")
    mate_pg = ELITE_ROOM["room_mate_all_yds"] / ELITE_ROOM["room_games"]
    expected = 1.0 + pm.ROOM_CFG["cap"] * pm._scale(mate_pg, 30, 150) / 100.0
    assert mult == pytest.approx(expected)
    assert mult > 1.10  # an elite mate prices well above fail-closed
    assert roomed["production_score"] > plain["production_score"]
    assert roomed["prospect_score"] > plain["prospect_score"]


# ── 3. Fail-closed: NULL room data prices exactly as before ────────────────

def test_null_room_fields_fail_closed():
    prospects = _load(_state(room=None))
    for s in prospects[0]["seasons"]:
        assert s["room_games"] is None
        assert s["room_mate_all_yds"] is None
        assert pm._room_multiplier_for_season(s, "RB") == 1.0
    with_nulls = _score(prospects)
    without_keys = _score(_load(_state(drop_room_keys=True)))
    assert with_nulls["prospect_score"] == without_keys["prospect_score"]
    assert with_nulls["production_score"] == without_keys["production_score"]
