"""Focused tests for scripts/sitewide_playoff_stats.py.

Pure aggregation is exercised directly; the DB layer is exercised through
a fake connection that mirrors the real psycopg3 API shape this script
uses: ``conn.cursor()`` as a context manager carrying execute/fetchall
(Connection itself is never asked for executemany). No live DB, no app
import, so no pandas/flask guards are needed.
"""
import importlib.util
import os

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
    "sitewide_playoff_stats.py",
)
_spec = importlib.util.spec_from_file_location("sitewide_playoff_stats", _PATH)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


# ── roster-id resolution ────────────────────────────────────────────────────


def test_parse_roster_id_only_plain_integers():
    assert S.parse_roster_id("3") == 3
    assert S.parse_roster_id(" 12 ") == 12
    assert S.parse_roster_id(None) is None
    assert S.parse_roster_id("") is None
    # ESPN owner SWIDs / platform owner ids must not join as roster ids.
    assert S.parse_roster_id("{A1B2C3D4-1111-2222-3333-444455556666}") is None
    assert S.parse_roster_id("owner-42") is None


def test_resolve_roster_id_falls_back_to_visits():
    assert S.resolve_roster_id("5", "9") == 5
    assert S.resolve_roster_id("{SWID}", "9") == 9
    assert S.resolve_roster_id(None, None) is None
    assert S.resolve_roster_id("abc", "xyz") is None


# ── title-column probe ──────────────────────────────────────────────────────


def test_find_title_column_prefers_daily_title_probability():
    cols = {
        "playoff_odds": {"league_id", "playoff_probability"},
        "playoff_odds_daily": {"league_id", "title_probability"},
    }
    assert S.find_title_column(cols) == ("playoff_odds_daily", "title_probability")


def test_find_title_column_none_when_absent():
    cols = {
        "playoff_odds": {"league_id", "playoff_probability"},
        "playoff_odds_daily": {"league_id", "playoff_probability"},
    }
    assert S.find_title_column(cols) is None
    assert S.find_title_column({}) is None


def test_find_title_column_weekly_fallback():
    cols = {"playoff_odds": {"title_pct"}, "playoff_odds_daily": set()}
    assert S.find_title_column(cols) == ("playoff_odds", "title_pct")


# ── ranking ─────────────────────────────────────────────────────────────────


def test_league_rank_map_wins_then_ties_then_avg_final():
    rows = [
        {"roster_id": 1, "current_wins": 8, "current_ties": 0, "avg_final_wins": 9.0},
        {"roster_id": 2, "current_wins": 8, "current_ties": 1, "avg_final_wins": 8.0},
        {"roster_id": 3, "current_wins": 9, "current_ties": 0, "avg_final_wins": 7.0},
    ]
    assert S.league_rank_map(rows) == {3: 1, 2: 2, 1: 3}


# ── aggregation ─────────────────────────────────────────────────────────────


def _user_teams():
    return [
        {"account_id": 1, "platform": "sleeper", "league_id": "L1", "roster_id": 1},
        {"account_id": 1, "platform": "sleeper", "league_id": "L1", "roster_id": 2},
        {"account_id": 2, "platform": "espn", "league_id": "L2", "roster_id": 1},
        # Unjoinable: counted, never guessed.
        {"account_id": 3, "platform": "espn", "league_id": "L2", "roster_id": None},
        # Joinable but no snapshot exists for L3: uncovered.
        {"account_id": 4, "platform": "yahoo", "league_id": "L3", "roster_id": 7},
    ]


def _weekly():
    return {
        "L1": [
            {"roster_id": 1, "current_wins": 9, "current_ties": 0,
             "playoff_probability": 90.0, "avg_final_wins": 10.0},
            {"roster_id": 2, "current_wins": 3, "current_ties": 0,
             "playoff_probability": 10.0, "avg_final_wins": 4.0},
        ],
        "L2": [
            {"roster_id": 1, "current_wins": 7, "current_ties": 0,
             "playoff_probability": 60.0, "avg_final_wins": 8.0},
        ],
    }


def _daily_with_title():
    return {
        "L1": [
            {"roster_id": 1, "playoff_probability": 91.0, "title_probability": 25.0},
            {"roster_id": 2, "playoff_probability": 9.0, "title_probability": 0.0},
        ],
        "L2": [
            {"roster_id": 1, "playoff_probability": 61.0, "title_probability": None},
        ],
    }


def test_compute_stats_coverage_unjoinable_and_playoff():
    result = S.compute_stats(_user_teams(), _weekly(), {}, None)
    overall = result["overall"]
    assert overall["user_teams"] == 5
    assert overall["users"] == 4
    assert overall["leagues"] == 3
    assert overall["unjoinable"] == 1
    # 3 of 5 covered; the unjoinable row and the snapshot-less L3 row are not.
    assert overall["covered"] == 3
    assert overall["coverage_pct"] == 60.0
    # Covered playoff %s are 90 / 10 / 60: two >= 50, mean 53.3.
    assert overall["n_playoff_ge_50"] == 2
    assert overall["pct_playoff_ge_50"] == 66.7
    assert overall["avg_playoff_pct"] == 53.3
    # Weekly ranks: L1 roster1 #1, roster2 #2, L2 roster1 #1 -- all top-6.
    assert overall["top6_denominator"] == 3
    assert overall["pct_top6_approx"] == 100.0
    # By platform: sleeper fully covered, yahoo not at all.
    assert result["by_platform"]["sleeper"]["coverage_pct"] == 100.0
    assert result["by_platform"]["yahoo"]["covered"] == 0
    assert result["by_platform"]["yahoo"]["coverage_pct"] == 0.0


def test_compute_stats_title_persisted_from_daily():
    result = S.compute_stats(
        _user_teams(), _weekly(), _daily_with_title(),
        ("playoff_odds_daily", "title_probability"),
    )
    overall = result["overall"]
    assert result["title_status"] == "persisted"
    assert result["title_source"] == {
        "table": "playoff_odds_daily", "column": "title_probability"}
    # L2's title is NULL, so only 2 of 3 covered carry a Title %.
    assert overall["title_covered"] == 2
    assert overall["avg_title_pct"] == 12.5
    assert overall["pct_title_gt_0"] == 50.0


def test_compute_stats_title_not_persisted_when_no_column():
    result = S.compute_stats(_user_teams(), _weekly(), _daily_with_title(), None)
    assert result["title_status"] == "not_persisted"
    assert result["overall"]["avg_title_pct"] is None


def test_compute_stats_title_all_null_is_not_persisted():
    daily = {"L1": [{"roster_id": 1, "playoff_probability": 91.0,
                     "title_probability": None}]}
    result = S.compute_stats(
        _user_teams(), _weekly(), daily,
        ("playoff_odds_daily", "title_probability"),
    )
    assert result["title_status"] == "not_persisted"
    assert result["overall"]["title_covered"] == 0


def test_compute_stats_daily_only_coverage_has_no_top6():
    daily = {"L3": [{"roster_id": 7, "playoff_probability": 75.0,
                     "title_probability": None}]}
    result = S.compute_stats(_user_teams(), {}, daily, None)
    overall = result["overall"]
    assert overall["covered"] == 1
    assert overall["avg_playoff_pct"] == 75.0
    # No weekly snapshot -> no wins/ties rank -> excluded from top-6 base.
    assert overall["top6_denominator"] == 0
    assert overall["pct_top6_approx"] is None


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

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    """Mirrors the used surface of a psycopg3 connection: cursor() only."""

    def __init__(self, handler):
        self.handler = handler

    def cursor(self):
        return _FakeCursor(self)


def _handler(columns, user_rows, weekly_rows, daily_rows):
    def handle(sql, params=None):
        if "information_schema.columns" in sql:
            return [
                {"table_name": table, "column_name": col}
                for table, cols in columns.items()
                for col in cols
            ]
        if "FROM playoff_odds_daily" in sql:
            return daily_rows
        if "FROM playoff_odds po" in sql:
            return weekly_rows
        if "FROM user_leagues" in sql:
            return user_rows
        raise AssertionError(f"unexpected SQL: {sql}")

    return handle


_BASE_COLUMNS = {
    "user_leagues": {"account_id", "platform", "league_id", "season", "team_id"},
    "account_league_visits": {"account_id", "platform", "league_id", "season", "roster_id"},
    "user_league_exclusions": {"account_id", "platform", "league_id", "season"},
    "playoff_odds": {"league_id", "season", "week", "roster_id", "playoff_probability"},
    "playoff_odds_daily": {"league_id", "season", "snap_date", "roster_id",
                            "playoff_probability", "title_probability"},
}
_USER_ROWS = [
    {"account_id": 1, "platform": "sleeper", "league_id": "L1",
     "team_id": "1", "visit_roster_id": None},
    {"account_id": 2, "platform": "espn", "league_id": "L2",
     "team_id": "{SWID}", "visit_roster_id": "4"},
    {"account_id": 3, "platform": "espn", "league_id": "L2",
     "team_id": None, "visit_roster_id": None},
]
_WEEKLY_ROWS = [
    {"league_id": "L1", "roster_id": 1, "current_wins": 9, "current_ties": 0,
     "playoff_probability": 90.0, "avg_final_wins": 10.0},
    {"league_id": "L2", "roster_id": 4, "current_wins": 6, "current_ties": 0,
     "playoff_probability": 40.0, "avg_final_wins": 7.0},
]
_DAILY_ROWS = [
    {"league_id": "L1", "roster_id": 1, "playoff_probability": 90.0,
     "avg_final_wins": 10.0, "title_probability": 20.0},
    {"league_id": "L2", "roster_id": 4, "playoff_probability": 40.0,
     "avg_final_wins": 7.0, "title_probability": 5.0},
]


def test_collect_stats_end_to_end_with_title_column():
    conn = _FakeConn(_handler(_BASE_COLUMNS, _USER_ROWS, _WEEKLY_ROWS, _DAILY_ROWS))
    result = S.collect_stats(conn, 2026)
    overall = result["overall"]
    assert result["season"] == 2026
    assert overall["user_teams"] == 3
    assert overall["unjoinable"] == 1
    assert overall["covered"] == 2
    assert overall["coverage_pct"] == 66.7
    assert overall["avg_title_pct"] == 12.5
    assert result["title_status"] == "persisted"
    assert "SITEWIDE_PLAYOFF_STATS" in S.summary_line(result)


def test_collect_stats_without_title_column_reports_not_persisted():
    columns = {k: set(v) for k, v in _BASE_COLUMNS.items()}
    columns["playoff_odds_daily"] = columns["playoff_odds_daily"] - {"title_probability"}
    daily = [{**r, "title_probability": None} for r in _DAILY_ROWS]
    conn = _FakeConn(_handler(columns, _USER_ROWS, _WEEKLY_ROWS, daily))
    result = S.collect_stats(conn, 2026)
    assert result["title_status"] == "not_persisted"
    assert result["title_source"] is None
    assert result["overall"]["covered"] == 2
