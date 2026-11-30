"""Weighted Target Share — season finalize, weekly writer, week-range
aggregation, registry contract, and snapshot persistence.

Definition: Target Share x (team pass att/game / league-average team
pass att/game), identically 100 * targets per game / league-average
team pass attempts per game over the player's own weeks (games-played
basis). The league average for a week is that week's pooled Sleeper
pass attempts (the same pool YPTPA uses) divided by the teams present
that week. Weekly rows store the week's league average as the weight,
so any week range aggregates as the exact ratio of sums
100 * SUM(targets) / SUM(weekly league averages), and the full-season
range equals the season snapshot value.

Worked example (the brief's): 28% target share on a team throwing
28 att/game with a 34 att/game league average weights to 23.1.
"""

import re
import sqlite3

import pytest


def _week(week, **kw):
    """A weekly-series row shaped like get_weekly_series_by_player's
    dict rows (values arrive as Decimal/float from psycopg)."""
    base = {"week": week, "position": "WR", "ppr_pts": 10.0, "snaps": 50.0,
            "snap_pct": 80.0, "targets": 5.0, "touches": 5.0,
            "rz_targets": 0.0, "rz_carries": 0.0, "rec_tds": 0.0,
            "rush_tds": 0.0, "pass_tds": 0.0, "rec_yards": 0.0,
            "pass_att": 0.0, "receptions": 0.0, "carries": 0.0}
    base.update(kw)
    return base


def _run_finalize(monkeypatch, series, metrics, usage):
    import data_building.weekly_metrics as wm
    from data_building import advanced_metrics as am

    monkeypatch.setattr(wm, "get_weekly_series_by_player",
                        lambda season, through_week: series)
    am.finalize_weekly_series_metrics(metrics, usage, 2025, 18)
    return {m["player_id"]: m for m in metrics}


def _two_team_series():
    """KC throws 28/week, NYJ throws 40/week: league average 34/week."""
    return {
        "9001": [_week(1, position="QB", pass_att=28.0),
                 _week(2, position="QB", pass_att=28.0)],
        "9002": [_week(1, position="QB", pass_att=40.0),
                 _week(2, position="QB", pass_att=40.0)],
        # KC WR: 28% of KC's 28 att/game = 7.84 targets/game.
        "1002": [_week(1, targets=7.84), _week(2, targets=7.84)],
        # NYJ WR: 10 targets/game on the pass-heavier team.
        "1003": [_week(1, targets=10.0), _week(2, targets=10.0)],
    }


_TWO_TEAM_USAGE = [{"id": "9001", "team": "KC"}, {"id": "9002", "team": "NYJ"},
                   {"id": "1002", "team": "KC"}, {"id": "1003", "team": "NYJ"}]
_TWO_TEAM_METRICS = [{"player_id": pid, "position": pos} for pid, pos in
                     [("9001", "QB"), ("9002", "QB"),
                      ("1002", "WR"), ("1003", "WR")]]


# --------------------------------------------------------------------------- #
# Formula
# --------------------------------------------------------------------------- #
def test_value_helper_worked_example_and_zero_denominator():
    from data_building import advanced_metrics as am

    # 28% share x (28 team att/g / 34 league att/g) = 23.1, via the
    # ratio-of-sums parts: 15.68 targets over 2 games, league sum 68.
    got = am.weighted_target_share_value(15.68, 68.0)
    assert got == pytest.approx(28.0 * 28.0 / 34.0)
    assert round(got, 1) == 23.1
    # Zero / missing league volume -> None, never a fabricated 0.
    assert am.weighted_target_share_value(10.0, 0.0) is None
    assert am.weighted_target_share_value(10.0, None) is None


def test_finalize_worked_example_and_equivalence(monkeypatch):
    by_pid = _run_finalize(monkeypatch, _two_team_series(),
                           [dict(m) for m in _TWO_TEAM_METRICS],
                           _TWO_TEAM_USAGE)

    kc = by_pid["1002"]
    assert kc["league_avg_pass_att"] == pytest.approx(34.0)
    # Locked formula form: target share x (team att/g / league att/g).
    assert kc["weighted_target_share"] == pytest.approx(28.0 * 28.0 / 34.0)
    assert round(kc["weighted_target_share"], 1) == 23.1
    # Equivalent targets-per-game form: 100 * (15.68 / 2) / 34.
    assert kc["weighted_target_share"] == pytest.approx(
        100.0 * (15.68 / 2) / 34.0)
    # Pass-heavier team: same construction, bigger real opportunity.
    assert by_pid["1003"]["weighted_target_share"] == pytest.approx(
        100.0 * 20.0 / 68.0)
    # Receiving positions only: QBs get no Weighted Target Share.
    assert by_pid["9001"]["weighted_target_share"] is None
    assert by_pid["9001"]["league_avg_pass_att"] is None


def test_finalize_zero_denominator_is_none(monkeypatch):
    # No QB rows and no attempts anywhere: the league attempted no
    # passes in this player's weeks, so the value is None, never 0.0.
    series = {"1003": [_week(1, targets=6.0)]}
    metrics = [{"player_id": "1003", "position": "WR"}]
    usage = [{"id": "1003", "team": "NYJ"}]
    by_pid = _run_finalize(monkeypatch, series, metrics, usage)
    assert by_pid["1003"]["weighted_target_share"] is None
    assert by_pid["1003"]["league_avg_pass_att"] is None


def test_finalize_traded_player_targets_aggregate(monkeypatch):
    # League averages: week 1 (30 ARI + 50 BAL) / 2 = 40,
    # week 2 (40 ARI + 20 BAL) / 2 = 30. The WR's current team is BAL
    # but his week-1 targets came with ARI; the denominator is
    # league-wide, so his targets simply sum across stints.
    series = {
        "9001": [_week(1, position="QB", pass_att=30.0),
                 _week(2, position="QB", pass_att=40.0)],
        "9002": [_week(1, position="QB", pass_att=50.0),
                 _week(2, position="QB", pass_att=20.0)],
        "2002": [_week(1, targets=8.0), _week(2, targets=7.0)],
    }
    metrics = [{"player_id": pid, "position": pos} for pid, pos in
               [("9001", "QB"), ("9002", "QB"), ("2002", "WR")]]
    usage = [{"id": "9001", "team": "ARI"}, {"id": "9002", "team": "BAL"},
             {"id": "2002", "team": "BAL"}]
    by_pid = _run_finalize(monkeypatch, series, metrics, usage)
    assert by_pid["2002"]["league_avg_pass_att"] == pytest.approx(35.0)
    assert by_pid["2002"]["weighted_target_share"] == pytest.approx(
        100.0 * 15.0 / 70.0)


# --------------------------------------------------------------------------- #
# Weekly writer + week-range aggregation
# --------------------------------------------------------------------------- #
class _FakeConn:
    """psycopg-shaped stand-in: records executes, context manager."""

    def __init__(self):
        self.executes = []

    def execute(self, sql, params=None):
        self.executes.append((sql, params))
        return self

    def fetchall(self):
        return []

    def fetchone(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _capture_weekly_rows(monkeypatch):
    import data_building.weekly_metrics as wm
    from data_building import advanced_metrics as am

    monkeypatch.setattr(wm, "get_weekly_series_by_player",
                        lambda season, through_week: _two_team_series())
    monkeypatch.setattr(am, "init_weekly_advanced_metrics_db", lambda: None)
    conn = _FakeConn()
    monkeypatch.setattr(am, "get_conn", lambda: conn)

    n = am.upsert_weighted_target_share_weekly_metrics(
        2025, 2, _TWO_TEAM_USAGE)
    # Only RB/WR/TE player-weeks: KC WR x2 + NYJ WR x2 (QB rows skipped).
    assert n == 4
    rows = {}
    for sql, params in conn.executes:
        assert "INSERT INTO player_weekly_advanced_metrics" in sql
        # Coexistence with the other weekly writers: the upsert sets
        # ONLY position + this writer's two columns, COALESCE-guarded.
        set_clause = sql.split("DO UPDATE SET", 1)[1]
        set_cols = {c.strip().split("=")[0].strip()
                    for c in set_clause.split("),")}
        assert set_cols <= {"position", "weighted_target_share",
                            "w_league_pass_att"}
        assert "expected_ppr" not in sql and "w_targets" not in set_cols
        pid, _season, week, _pos, value, weight = params
        rows[(pid, week)] = (value, weight)
    # Week values: 100 * that week's targets / that week's league avg.
    assert rows[("1002", 1)] == (pytest.approx(100.0 * 7.84 / 34.0), 34.0)
    assert rows[("1002", 2)] == (pytest.approx(100.0 * 7.84 / 34.0), 34.0)
    assert rows[("1003", 1)] == (pytest.approx(100.0 * 10.0 / 34.0), 34.0)
    return rows


def test_weekly_writer_rows_and_coexistence(monkeypatch):
    _capture_weekly_rows(monkeypatch)


def test_weekly_writer_zero_league_volume_is_none(monkeypatch):
    import data_building.weekly_metrics as wm
    from data_building import advanced_metrics as am

    monkeypatch.setattr(
        wm, "get_weekly_series_by_player",
        lambda season, through_week: {"1003": [_week(1, targets=6.0)]})
    monkeypatch.setattr(am, "init_weekly_advanced_metrics_db", lambda: None)
    conn = _FakeConn()
    monkeypatch.setattr(am, "get_conn", lambda: conn)

    n = am.upsert_weighted_target_share_weekly_metrics(
        2025, 1, [{"id": "1003", "team": "NYJ"}])
    assert n == 1
    _sql, params = conn.executes[0]
    _pid, _season, _week_no, _pos, value, weight = params
    assert value is None
    assert weight == 0.0


def test_week_range_weighted_mean_is_exact_ratio_of_sums(monkeypatch):
    from data_building import advanced_metrics as am

    rows = _capture_weekly_rows(monkeypatch)
    value_sql, min_col = am._adv_weekly_agg_sql("weighted_target_share")
    assert min_col == "SUM(w_league_pass_att)"
    # Run the range aggregation the leaderboard generates (dialect-only
    # ::float cast stripped) against the writer's stored rows in sqlite.
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE player_weekly_advanced_metrics "
               "(player_id TEXT, weighted_target_share REAL, "
               " w_league_pass_att REAL)")
    for (pid, _week_no), (value, weight) in rows.items():
        if pid == "1002":
            db.execute("INSERT INTO player_weekly_advanced_metrics "
                       "VALUES (?, ?, ?)", (pid, value, weight))
    got = db.execute(
        f"SELECT {value_sql.replace('::float', '')} "
        "FROM player_weekly_advanced_metrics").fetchone()[0]
    # Exact ratio of sums: 100 * (7.84 + 7.84) / (34 + 34), which is
    # also the season finalize value: season and range cannot disagree.
    assert got == pytest.approx(100.0 * 15.68 / 68.0, abs=1e-9)
    assert round(got, 1) == 23.1


# --------------------------------------------------------------------------- #
# Registry / dispatch contract
# --------------------------------------------------------------------------- #
def test_registry_and_range_contract():
    import inspect

    from data_building import advanced_metrics as am

    spec = am.LEADERBOARD_METRICS["weighted_target_share"]
    assert spec["label"] == "Weighted Tgt Share"
    assert spec["category"] == "Receiving"
    assert spec["positions"] == ["WR", "RB", "TE"]
    assert spec["pct"] is True
    assert spec["min_vol"] == am._V_GAMES
    assert "basic" not in spec  # opt-in column, not a default
    assert spec["desc"] == (
        "Target share weighted by team passing volume: targets per "
        "game as a percent of the league-average team pass attempts "
        "per game in games he played. The same target share counts "
        "for less on a team that rarely throws, so opportunity is "
        "comparable across offenses.")
    assert "weighted_target_share" not in am.PRO_METRICS

    # Week range routes to the adv-weekly path: registered weighted, in
    # the weekly table's column lists, and NOT in _WEEKLY_METRICS (the
    # player_weekly_metrics path has no league dimension).
    assert "weighted_target_share" in am.ADV_WEEKLY_METRIC_KEYS
    assert am.adv_weekly_metric_supported("weighted_target_share")
    assert am._ADV_WEEKLY_WEIGHTED_METRICS["weighted_target_share"] \
        == "w_league_pass_att"
    assert "weighted_target_share" in am.WEEKLY_ADV_METRIC_COLS
    assert "w_league_pass_att" in am.WEEKLY_ADV_WEIGHT_COLS
    assert am.adv_weekly_vol_spec("weighted_target_share") == \
        {"label": "Min League Att", "opts": [100, 200, 400, 600]}
    assert "weighted_target_share" not in am._WEEKLY_METRICS

    # Career aggregation list + modal ranks gate carry the key.
    career_src = inspect.getsource(am.get_player_career_metrics)
    assert "'weighted_target_share'" in career_src
    assert '"weighted_target_share": ("games", 4)' in inspect.getsource(am)


# --------------------------------------------------------------------------- #
# Snapshot persistence (round-trip / COALESCE preservation)
# --------------------------------------------------------------------------- #
class _SnapshotConn(_FakeConn):
    def execute(self, sql, params=None):
        self.executes.append((sql, params))
        return _FakeConn()


def _insert_rows(conn):
    rows = []
    for sql, p in conn.executes:
        if "INSERT INTO player_advanced_metrics" not in sql:
            continue
        cols = [c.strip() for c in
                re.search(r"\((.*?)\)\s*VALUES", sql, re.S).group(1).split(",")]
        assert len(cols) == len(p)  # placeholders/values stay aligned
        rows.append((sql, dict(zip(cols, p))))
    return rows


def test_snapshot_round_trip_and_coalesce(monkeypatch):
    from data_building import advanced_metrics as am

    monkeypatch.setattr(am, "init_advanced_metrics_db", lambda: None)
    conn = _SnapshotConn()
    monkeypatch.setattr(am, "get_conn", lambda: conn)

    am.save_metrics_snapshot([{
        "player_id": "1002", "position": "WR", "games": 2,
        "weighted_target_share": 100.0 * 15.68 / 68.0,
        "league_avg_pass_att": 34.0,
    }], "2025-10-05", season=2025)
    rows = _insert_rows(conn)
    assert len(rows) == 1
    sql, vals = rows[0]
    assert vals["weighted_target_share"] == pytest.approx(
        100.0 * 15.68 / 68.0)
    assert vals["league_avg_pass_att"] == 34.0
    # A later partial build without the keys writes NULLs and the
    # COALESCE update keeps the stored values.
    assert "weighted_target_share = COALESCE(EXCLUDED.weighted_target_share" in sql
    assert "league_avg_pass_att = COALESCE(EXCLUDED.league_avg_pass_att" in sql

    conn2 = _SnapshotConn()
    monkeypatch.setattr(am, "get_conn", lambda: conn2)
    am.save_metrics_snapshot([{
        "player_id": "1002", "position": "WR", "games": 2,
    }], "2025-10-06", season=2025)
    _sql2, vals2 = _insert_rows(conn2)[0]
    assert vals2["weighted_target_share"] is None
    assert vals2["league_avg_pass_att"] is None
