"""Claims freeze (2026-12-28): snapshot persistence for ROS boards,
pregame Win %, Front Office / Next Steps / Bye Watch recommendations,
and the value categories / profiles history tables.

The freeze must be best-effort (a failure returns False, never
raises) and must store the as-shown payload verbatim, keyed by the
identifiers in scope at generation time.
"""
import json
from contextlib import contextmanager

import pytest

pytest.importorskip("psycopg")

from dashboard_services import claims_history as ch


class _Cursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, rows):
        self.conn.many.append((sql, list(rows)))
        return self

    def execute(self, sql, params=()):
        self.conn.calls.append((sql, params))
        return self


class _FakeConn:
    def __init__(self):
        self.calls = []
        self.many = []

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        return _Cursor(self)

    def cursor(self):
        return _Cursor(self)

    def commit(self):
        pass


@pytest.fixture
def fake_db(monkeypatch):
    conn = _FakeConn()

    @contextmanager
    def _cm():
        yield conn

    monkeypatch.setattr(ch, "_get_conn", lambda: _cm())
    monkeypatch.setattr(ch, "_TABLES_READY", True)
    return conn


# ---------------------------------------------------------------------------
# Pregame Win %
# ---------------------------------------------------------------------------


def test_pregame_win_prob_writes_keyed_row(fake_db):
    assert ch.record_pregame_win_prob(
        "sleeper", "L1", 2026, 9, 3, 7, 0.62, matchup_id="m1") is True
    inserts = [c for c in fake_db.calls
               if "INSERT INTO PREGAME_WIN_PROB_SNAPSHOTS" in
               " ".join(c[0].split()).upper()]
    assert len(inserts) == 1
    params = inserts[0][1]
    assert params[:7] == ("sleeper", "L1", 2026, 9, "3", "7", "m1")
    assert params[7] == pytest.approx(0.62)


def test_pregame_win_prob_none_is_a_noop(fake_db):
    assert ch.record_pregame_win_prob(
        "sleeper", "L1", 2026, 9, 3, 7, None) is False
    assert fake_db.calls == []


def test_freeze_failures_are_swallowed(monkeypatch):
    def _boom():
        raise RuntimeError("db down")

    monkeypatch.setattr(ch, "_get_conn", _boom)
    monkeypatch.setattr(ch, "_TABLES_READY", True)
    assert ch.record_pregame_win_prob(
        "sleeper", "L1", 2026, 9, 3, 7, 0.5) is False
    assert ch.record_recommendations(
        "sleeper", "L1", 2026, 9, 3, "front_office_report", {}) is False


# ---------------------------------------------------------------------------
# Recommendation surfaces (Front Office / Next Steps / Bye Watch)
# ---------------------------------------------------------------------------


def test_record_recommendations_stores_payload_verbatim(fake_db):
    payload = {"top_moves": [{"type": "Waiver", "line": "Add X"}],
               "decision_moves": [{"kind": "waiver", "rank": 1}]}
    assert ch.record_recommendations(
        "espn", "L9", 2026, 9, 4, "front_office_report", payload) is True
    inserts = [c for c in fake_db.calls
               if "INSERT INTO FRONT_OFFICE_SNAPSHOTS" in
               " ".join(c[0].split()).upper()]
    assert len(inserts) == 1
    params = inserts[0][1]
    assert params[:6] == ("espn", "L9", 2026, 9, "4", "front_office_report")
    assert json.loads(params[6]) == payload


def test_record_recommendations_requires_identity(fake_db):
    assert ch.record_recommendations(
        "sleeper", "", 2026, 9, 4, "next_steps_queue", {}) is False
    assert ch.record_recommendations(
        "sleeper", "L1", 2026, 9, None, "next_steps_queue", {}) is False
    assert fake_db.calls == []


# ---------------------------------------------------------------------------
# ROS boards
# ---------------------------------------------------------------------------


def _ros_payload():
    players = {}
    # Enough pool depth for the replacement map / slot fill.
    specs = [("QB", 15, 24.0), ("RB", 30, 16.0), ("WR", 30, 15.0),
             ("TE", 15, 11.0)]
    n = 0
    for pos, count, top in specs:
        for i in range(count):
            n += 1
            ppg = top - i * 0.3
            players[str(1000 + n)] = {
                "ros_ppg": ppg, "ros_total": ppg * 5, "ros_games": 5,
                "ros_pos_rank": i + 1, "ros_score": 100 - i,
                "ros_weekly": [ppg] * 5,
                "ros_stretch_ppg": ppg, "ros_stretch_pos_rank": i + 1,
                "ros_playoff_ppg": ppg, "ros_playoff_pos_rank": i + 1,
            }
    return {"players": players,
            "window": {"start_week": 10, "end_week": 17}}


def test_ros_snapshot_rows_positional_and_overall(monkeypatch):
    from utils import ros_rankings

    payload = _ros_payload()
    identity = {}
    n = 0
    for pos, count, _top in [("QB", 15, 0), ("RB", 30, 0),
                             ("WR", 30, 0), ("TE", 15, 0)]:
        for i in range(count):
            n += 1
            identity[str(1000 + n)] = {
                "pos": pos, "name": f"{pos}{i + 1}", "team": "BUF"}
    monkeypatch.setattr(ros_rankings, "ros_identity_index",
                        lambda: identity)

    rows = ch.build_ros_snapshot_rows(payload, 2026)
    boards = {r["board"] for r in rows}
    assert "ros:RB" in boards and "ros_stretch:WR" in boards
    assert "ros_playoff:TE" in boards
    overall = [r for r in rows if r["board"] == "ros:overall_top50"]
    assert len(overall) == 50
    assert [r["overall_rank"] for r in overall] == list(range(1, 51))
    rb_rows = [r for r in rows if r["board"] == "ros:RB"]
    assert len(rb_rows) == 30
    assert min(r["pos_rank"] for r in rb_rows) == 1


def test_record_ros_snapshot_inserts_rows(fake_db, monkeypatch):
    monkeypatch.setattr(
        ch, "build_ros_snapshot_rows",
        lambda payload, season: [{
            "season": 2026, "start_week": 10, "board": "ros:RB",
            "player_id": "1", "player_name": "A", "team": "BUF",
            "position": "RB", "overall_rank": None, "pos_rank": 1,
            "ros_ppg": 15.0, "fields": {"ros_ppg": 15.0}}])
    assert ch.record_ros_snapshot({"players": {}}, 2026) is True
    assert len(fake_db.many) == 1
    sql, rows = fake_db.many[0]
    assert "INSERT INTO ROS_BOARD_SNAPSHOTS" in " ".join(sql.split()).upper()
    assert rows[0][3] == "1"


# ---------------------------------------------------------------------------
# Value history tables
# ---------------------------------------------------------------------------


class _DbFake:
    def __init__(self):
        self.many = []
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self

    def executemany(self, sql, rows):
        self.many.append((sql, list(rows)))

    def execute(self, sql, params=()):
        self.calls.append(sql)

    def commit(self):
        pass


def _patch_db(monkeypatch, fake):
    import dashboard_services.db as db_mod

    @contextmanager
    def _cm():
        yield fake

    monkeypatch.setattr(db_mod, "get_conn", lambda *a, **k: _cm())


def test_value_categories_history_appends_dated_rows(monkeypatch):
    from dashboard_services import value_categories as vc

    fake = _DbFake()
    _patch_db(monkeypatch, fake)
    rows = [("p1", "player", "Blue Chip", 91.5, "2026-12-01"),
            ("2027 1st", "pick", "Centerpiece", None, "2026-12-01")]
    assert vc.store_value_categories_history(rows) == 2
    hist = [(s, r) for s, r in fake.many
            if "player_value_categories_history" in s]
    assert len(hist) == 1
    # History rows are (snapshot_date, asset_id, kind, category, insulation)
    assert hist[0][1][0] == ("2026-12-01", "p1", "player", "Blue Chip", 91.5)
    assert hist[0][1][1][0] == "2026-12-01"


def test_value_profiles_history_appends_dated_rows(monkeypatch):
    from dashboard_services import value_profiles as vp

    fake = _DbFake()
    _patch_db(monkeypatch, fake)
    rows = [("p1", "1qb", "Centerpiece", "why", "TD-Propped", "twhy",
             "[]", False)]
    assert vp.store_value_profiles_history(
        rows, snap_date="2026-12-28") == 1
    hist = [(s, r) for s, r in fake.many
            if "player_value_profiles_history" in s]
    assert len(hist) == 1
    assert hist[0][1][0][0] == "2026-12-28"
    assert hist[0][1][0][1] == "p1"


# ---------------------------------------------------------------------------
# Luck index (audit follow-up 2026-12-28)
# ---------------------------------------------------------------------------


def test_record_luck_index_writes_index_and_snapshot_rows(fake_db, monkeypatch):
    monkeypatch.setattr(ch, "_LUCK_TABLES_READY", True)
    entries = [{
        "roster_id": "3", "team_name": "Team A",
        "all_play_wins": 40.0, "all_play_losses": 20.0,
        "all_play_pct": 0.667, "games": 10, "expected_wins": 6.7,
        "actual_wins": 8, "luck_delta": 1.3, "expected_seed": 4,
        "actual_rank": 2, "luck_tier": "Lucky",
        "lineup_efficiency": 0.91, "optimal_points": 1500.0,
        "actual_points": 1365.0,
    }]
    assert ch.record_luck_index("sleeper", "L1", 2026, 15, entries) is True
    sqls = [sql for sql, _rows in fake_db.many]
    assert any("INTO luck_index" in s and "snapshots" not in s for s in sqls)
    assert any("INTO luck_index_snapshots" in s for s in sqls)
    index_rows = next(rows for sql, rows in fake_db.many
                      if "INTO luck_index" in sql and "snapshots" not in sql)
    # luck_delta rides in the index row verbatim (column order per writer).
    assert 1.3 in index_rows[0]
    snap_rows = next(rows for sql, rows in fake_db.many
                     if "INTO luck_index_snapshots" in sql)
    payload = json.loads(snap_rows[0][5])
    assert payload["luck_delta"] == 1.3
    assert payload["team_name"] == "Team A"
    assert payload["expected_wins"] == 6.7


def test_record_luck_index_requires_identity(fake_db, monkeypatch):
    monkeypatch.setattr(ch, "_LUCK_TABLES_READY", True)
    assert ch.record_luck_index("sleeper", "", 2026, 15,
                                [{"roster_id": "1"}]) is False
    assert ch.record_luck_index("sleeper", "L1", 2026, 15, []) is False
    assert ch.record_luck_index("sleeper", "L1", 2026, 0,
                                [{"roster_id": "1"}]) is False
    assert ch.record_luck_index("sleeper", "L1", 2026, 15,
                                [{"team_name": "no roster"}]) is False
    assert fake_db.many == []
