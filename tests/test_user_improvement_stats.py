"""Focused tests for scripts/user_improvement_stats.py.

Pure aggregation is exercised directly; the DB layer is exercised through
a fake connection that mirrors the real psycopg3 API shape this script
uses: ``conn.cursor()`` as a context manager carrying execute/fetchall
(Connection itself is never asked for executemany). No live DB, no app
import, so no pandas/flask guards are needed.
"""
import importlib.util
import os
import sys
from datetime import date, datetime

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    path = os.path.join(_ROOT, "scripts", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Load the sibling first: user_improvement_stats imports its helpers.
_load("sitewide_playoff_stats")
U = _load("user_improvement_stats")


def _row(roster, pp, wins=0, losses=0, ties=0, stamp=None):
    return {
        "roster_id": roster,
        "playoff_probability": pp,
        "current_wins": wins,
        "current_losses": losses,
        "current_ties": ties,
        "calculated_at": stamp,
    }


def _snaps(league_rows):
    """{league_id: [(week, [rows])]} -> build_snapshots flat input."""
    flat = []
    for league_id, weeks in league_rows.items():
        for week, rows in weeks:
            for row in rows:
                flat.append({"league_id": league_id, "week": week, **row})
    return U.build_snapshots(flat)


# ── baseline week selection ─────────────────────────────────────────────────


def test_baseline_first_snapshot_on_or_after_added_at():
    weeks = [8, 9, 10]
    times = {8: date(2026, 10, 20), 9: date(2026, 10, 27), 10: date(2026, 11, 3)}
    week, flagged, reason = U.select_baseline_week(weeks, times, datetime(2026, 10, 25))
    assert (week, flagged, reason) == (9, False, None)


def test_baseline_predates_all_snapshots_uses_earliest_flagged():
    weeks = [8, 9]
    times = {8: date(2026, 10, 20), 9: date(2026, 10, 27)}
    week, flagged, reason = U.select_baseline_week(weeks, times, datetime(2026, 9, 1))
    assert (week, flagged, reason) == (8, True, None)


def test_baseline_missing_added_at_uses_earliest_flagged():
    week, flagged, reason = U.select_baseline_week([5, 6], {5: None, 6: None}, None)
    assert (week, flagged, reason) == (5, True, None)


def test_baseline_connected_after_latest_snapshot_excluded():
    weeks = [8, 9]
    times = {8: date(2026, 10, 20), 9: date(2026, 10, 27)}
    week, flagged, reason = U.select_baseline_week(weeks, times, datetime(2026, 12, 1))
    assert week is None
    assert reason == "connected_after_latest_snapshot"


# ── DiD math ────────────────────────────────────────────────────────────────


def _league_l1():
    """L1: user roster 1; mates 2,3,4; another site user owns roster 5."""
    return {
        "L1": [
            (8, [
                _row(1, 40.0, wins=3, losses=5, stamp=date(2026, 10, 20)),
                _row(2, 50.0, wins=4, losses=4, stamp=date(2026, 10, 20)),
                _row(3, 60.0, wins=5, losses=3, stamp=date(2026, 10, 20)),
                _row(4, 20.0, wins=2, losses=6, stamp=date(2026, 10, 20)),
                _row(5, 90.0, wins=7, losses=1, stamp=date(2026, 10, 20)),
            ]),
            (10, [
                _row(1, 70.0, wins=5, losses=5, stamp=date(2026, 11, 3)),
                _row(2, 40.0, wins=5, losses=5, stamp=date(2026, 11, 3)),
                _row(3, 60.0, wins=6, losses=4, stamp=date(2026, 11, 3)),
                _row(4, 50.0, wins=4, losses=6, stamp=date(2026, 11, 3)),
                _row(5, 10.0, wins=7, losses=3, stamp=date(2026, 11, 3)),
            ]),
        ]
    }


def _teams_l1():
    return [
        {"account_id": 1, "platform": "sleeper", "league_id": "L1",
         "roster_id": 1, "added_at": datetime(2026, 10, 18)},
        {"account_id": 2, "platform": "sleeper", "league_id": "L1",
         "roster_id": 5, "added_at": datetime(2026, 10, 18)},
    ]


def test_did_math_and_mate_median_excludes_other_user_rosters():
    result = U.compute_improvement(_teams_l1(), _snaps(_league_l1()))
    overall = result["overall"]
    assert overall["teams"] == 2
    detail = {r["roster_id"]: r for r in result["teams_detail"]}

    # Roster 1: user delta +30. Mates (2,3,4) deltas: -10, 0, +30.
    # Median 0 -> DiD +30. Roster 5 is a site user and must NOT be a mate.
    r1 = detail[1]
    assert r1["user_delta"] == 30.0
    assert r1["mate_n"] == 3
    assert r1["mate_median_delta"] == 0.0
    assert r1["did"] == 30.0
    assert r1["baseline_week"] == 8
    assert r1["latest_week"] == 10
    assert r1["window_weeks"] == 2
    assert r1["baseline_predates_connect"] is True

    # Roster 5: user delta -80; mates are still 2,3,4 (median 0) because
    # roster 1 is also a site user roster and is excluded from mates.
    r5 = detail[5]
    assert r5["user_delta"] == -80.0
    assert r5["mate_median_delta"] == 0.0
    assert r5["did"] == -80.0

    assert overall["median_user_delta"] == -25.0
    assert overall["median_did"] == -25.0
    assert overall["pct_did_positive"] == 50.0
    assert overall["pct_user_delta_positive"] == 50.0
    assert result["denominators"]["baseline_predates_connect"] == 2


def test_winpct_variant_uses_rates_not_win_totals():
    result = U.compute_improvement(_teams_l1(), _snaps(_league_l1()))
    detail = {r["roster_id"]: r for r in result["teams_detail"]}
    r1 = detail[1]
    # Roster 1 win pct: 3/8 = 37.5 -> 5/10 = 50.0, delta +12.5.
    assert r1["winpct_user_delta"] == 12.5
    # Mates win pct deltas: r2 50->50 (0), r3 62.5->60 (-2.5),
    # r4 25->40 (+15): median 0 -> winpct DiD +12.5.
    assert r1["winpct_mate_median_delta"] == 0.0
    assert r1["winpct_did"] == 12.5
    assert result["winpct"]["teams"] == 2


# ── exclusion reasons and denominators ──────────────────────────────────────


def test_exclusion_reasons_and_denominators():
    snaps = _snaps({
        # L2: only one week of snapshots.
        "L2": [(9, [_row(1, 50.0, stamp=date(2026, 10, 27)),
                    _row(2, 50.0, stamp=date(2026, 10, 27))])],
        # L3: two weeks but the only other roster is another user team,
        # so no untreated mate pair exists.
        "L3": [
            (8, [_row(1, 40.0, stamp=date(2026, 10, 20)),
                 _row(2, 60.0, stamp=date(2026, 10, 20))]),
            (10, [_row(1, 60.0, stamp=date(2026, 11, 3)),
                  _row(2, 40.0, stamp=date(2026, 11, 3))]),
        ],
    })
    teams = [
        # Unjoinable.
        {"account_id": 1, "platform": "espn", "league_id": "L9",
         "roster_id": None, "added_at": None},
        # No snapshots at all for L9.
        {"account_id": 1, "platform": "espn", "league_id": "L9",
         "roster_id": 3, "added_at": None},
        # Single snapshot week.
        {"account_id": 2, "platform": "sleeper", "league_id": "L2",
         "roster_id": 1, "added_at": datetime(2026, 10, 1)},
        # No mate pair (league mate is the other user team below).
        {"account_id": 3, "platform": "sleeper", "league_id": "L3",
         "roster_id": 1, "added_at": datetime(2026, 10, 1)},
        {"account_id": 4, "platform": "sleeper", "league_id": "L3",
         "roster_id": 2, "added_at": datetime(2026, 10, 1)},
    ]
    result = U.compute_improvement(teams, snaps)
    den = result["denominators"]
    assert den["user_teams"] == 5
    assert den["teams_in_did"] == 0
    ex = den["exclusions"]
    assert ex["unjoinable"] == 1
    assert ex["no_coverage"] == 1
    assert ex["single_snapshot"] == 1
    assert ex["no_mate_pair"] == 2
    assert result["overall"]["teams"] == 0
    assert result["overall"]["median_did"] is None


def test_per_account_and_platform_rollup():
    teams = _teams_l1() + [
        {"account_id": 1, "platform": "espn", "league_id": "L1",
         "roster_id": 2, "added_at": datetime(2026, 10, 18)},
    ]
    # Roster 2 is now also a user roster: mates for everyone shrink to
    # rosters 3 and 4 (deltas 0 and +30, median +15).
    result = U.compute_improvement(teams, _snaps(_league_l1()))
    per_account = {r["account_id"]: r for r in result["per_account"]}
    assert per_account["1"]["teams_in_did"] == 2
    # Account 1 DiDs: roster1 30-15=15, roster2 -10-15=-25 -> median -5.
    assert per_account["1"]["median_did"] == -5.0
    assert per_account["1"]["mean_user_delta"] == 10.0
    assert per_account["2"]["teams_in_did"] == 1
    assert result["by_platform"]["sleeper"]["teams"] == 2
    assert result["by_platform"]["espn"]["teams"] == 1
    assert result["by_platform"]["espn"]["median_did"] == -25.0


# ── DB layer through a fake psycopg3-shaped connection ─────────────────────


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._rows = self._conn.handler(sql, params)

    def fetchall(self):
        return self._rows


class _FakeConn:
    """Mirrors the used surface of a psycopg3 connection: cursor() only."""

    def __init__(self, handler):
        self.handler = handler

    def cursor(self):
        return _FakeCursor(self)


_COLUMNS = {
    "user_leagues": {"account_id", "platform", "league_id", "season",
                     "team_id", "added_at"},
    "account_league_visits": {"account_id", "platform", "league_id",
                              "season", "roster_id"},
    "user_league_exclusions": {"account_id", "platform", "league_id", "season"},
    "playoff_odds": {"league_id", "season", "week", "roster_id",
                     "playoff_probability", "calculated_at"},
    "playoff_odds_daily": {"league_id", "season", "snap_date", "roster_id"},
}
_USER_ROWS = [
    {"account_id": 1, "platform": "sleeper", "league_id": "L1",
     "team_id": "1", "visit_roster_id": None,
     "added_at": datetime(2026, 10, 18)},
    {"account_id": 3, "platform": "espn", "league_id": "L1",
     "team_id": None, "visit_roster_id": None,
     "added_at": datetime(2026, 10, 18)},
]
_WEEKLY_ROWS = []
for _week, _stamp in ((8, date(2026, 10, 20)), (10, date(2026, 11, 3))):
    for _src in _league_l1()["L1"]:
        if _src[0] == _week:
            for _r in _src[1]:
                _WEEKLY_ROWS.append({
                    "league_id": "L1", "week": _week,
                    "roster_id": _r["roster_id"],
                    "playoff_probability": _r["playoff_probability"],
                    "current_wins": _r["current_wins"],
                    "current_losses": _r["current_losses"],
                    "current_ties": _r["current_ties"],
                    "calculated_at": _stamp,
                })


def _handler(sql, params=None):
    if "information_schema.columns" in sql:
        return [
            {"table_name": table, "column_name": col}
            for table, cols in _COLUMNS.items()
            for col in cols
        ]
    if "FROM user_leagues" in sql:
        return _USER_ROWS
    if "FROM playoff_odds" in sql:
        return _WEEKLY_ROWS
    raise AssertionError(f"unexpected SQL: {sql}")


def test_collect_stats_end_to_end():
    conn = _FakeConn(_handler)
    result = U.collect_stats(conn, 2026)
    assert result["season"] == 2026
    den = result["denominators"]
    assert den["user_teams"] == 2
    assert den["exclusions"]["unjoinable"] == 1
    assert den["teams_in_did"] == 1
    detail = result["teams_detail"][0]
    assert detail["roster_id"] == 1
    # Mates here are rosters 2,3,4,5 (deltas -10, 0, +30, -80; median
    # -5) because roster 5 is not a user team in this fixture.
    assert detail["did"] == 35.0
    assert "USER_IMPROVEMENT_STATS" in U.summary_line(result)
    assert "first weekly snapshot" in result["baseline_definition"]
