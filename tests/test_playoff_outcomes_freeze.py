"""Season-end playoff outcome freeze (claims audit follow-up, 2026-12-28).

The 2026 odds grade lost every league whose provider outcomes could not
be re-fetched after the season (private ESPN leagues without working
stored creds, Yahoo leagues with no saved owner token). The freeze
persists final outcomes from the completed-season sim result at the one
moment they are known in-request. It must only ever store genuine
completed-season rows (``is_complete`` on every row), must be
best-effort (False, never raises), and must key rows by
(platform, league, season, roster).
"""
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

    def fetchall(self):
        return self.conn.rows


class _FakeConn:
    def __init__(self, rows=()):
        self.calls = []
        self.many = []
        self.rows = list(rows)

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


def _complete_rows():
    return [
        {"roster_id": 1, "team_name": "Alpha", "is_complete": True,
         "playoff_pct": 100.0, "bye_pct": 100.0, "first_seed_pct": 100.0},
        {"roster_id": 2, "team_name": "Beta", "is_complete": True,
         "playoff_pct": 100.0, "bye_pct": 0.0, "first_seed_pct": 0.0},
        {"roster_id": 3, "team_name": "Gamma", "is_complete": True,
         "playoff_pct": 0.0, "bye_pct": 0.0, "first_seed_pct": 0.0},
    ]


def test_complete_rows_freeze_outcomes(fake_db):
    assert ch.record_playoff_outcomes(
        "espn", "887776065", 2026, _complete_rows()) is True
    assert len(fake_db.many) == 1
    sql, rows = fake_db.many[0]
    assert "INSERT INTO PLAYOFF_OUTCOMES" in " ".join(sql.split()).upper()
    assert rows[0][:4] == ("espn", "887776065", 2026, "1")
    assert rows[0][5:8] == (True, True, True)     # made, bye, first seed
    assert rows[1][5:8] == (True, False, False)
    assert rows[2][5:8] == (False, False, False)


def test_monte_carlo_rows_are_never_stored(fake_db):
    rows = _complete_rows()
    for r in rows:
        r["is_complete"] = False
    assert ch.record_playoff_outcomes("sleeper", "L1", 2026, rows) is False
    assert fake_db.many == []


def test_mixed_rows_are_never_stored(fake_db):
    rows = _complete_rows()
    rows[1]["is_complete"] = False
    assert ch.record_playoff_outcomes("yahoo", "1307110", 2026, rows) is False
    assert fake_db.many == []


def test_certain_but_unflagged_rows_are_never_stored(fake_db):
    # A Monte Carlo shutout can print 100/0 without being an outcome.
    rows = [{"roster_id": 1, "playoff_pct": 100.0, "bye_pct": 0.0,
             "first_seed_pct": 0.0}]
    assert ch.record_playoff_outcomes("sleeper", "L1", 2026, rows) is False
    assert fake_db.many == []


def test_empty_rows_write_nothing(fake_db):
    assert ch.record_playoff_outcomes("espn", "L1", 2026, []) is False
    assert ch.record_playoff_outcomes("espn", "", 2026, _complete_rows()) is False
    assert fake_db.many == []


def test_db_failure_returns_false(monkeypatch):
    def _boom():
        raise RuntimeError("db down")

    monkeypatch.setattr(ch, "_get_conn", _boom)
    monkeypatch.setattr(ch, "_TABLES_READY", True)
    assert ch.record_playoff_outcomes(
        "espn", "L1", 2026, _complete_rows()) is False


def test_get_playoff_outcomes_maps_rows(monkeypatch):
    conn = _FakeConn(rows=[("1", True, True, False), ("2", False, False, False)])

    @contextmanager
    def _cm():
        yield conn

    monkeypatch.setattr(ch, "_get_conn", lambda: _cm())
    monkeypatch.setattr(ch, "_TABLES_READY", True)
    out = ch.get_playoff_outcomes("espn", "887776065", 2026)
    assert out == {
        "1": {"made_playoffs": True, "got_bye": True, "first_seed": False},
        "2": {"made_playoffs": False, "got_bye": False, "first_seed": False},
    }
    assert ch.get_playoff_outcomes("espn", "", 2026) == {}
