"""Unit tests for the value-history restatement helpers + DB pass.

After the 2026-11-30 1QB QB/TE + anchor formula fix, recent
player_value_history snapshots sit on the inflated basis; restating them
by each player's correction ratio keeps rank_change_7d / top movers from
showing a phantom cliff. The pure ratio math is tested directly; the DB
pass is tested against a fake connection mirroring the real psycopg3 API
(Connection.execute / cursor().executemany — Connection has no
executemany in psycopg3).

The DB-pass tests pin the production-timeout fix: the db pool sets a 60s
statement_timeout on every session, so the script must SET its own 900s
timeout first, and must chunk the pre-read / window read / writes so no
single statement carries the whole 14-day window.
"""
from contextlib import contextmanager
from datetime import date

import pytest

pytest.importorskip("pandas")  # data_building package import chain

import data_building.restate_value_history as restate_mod
from data_building.restate_value_history import (
    correction_ratio,
    restate_history,
    restated_value,
    window_start,
)


def test_ratio_allen_case():
    # Inflated snapshot basis 726.2, corrected current ~540.
    r = correction_ratio(726.2, 540.0)
    assert r == pytest.approx(540.0 / 726.2)
    # The last pre-fix snapshot lands exactly on the corrected value.
    assert restated_value(726.2, r) == pytest.approx(540.0)
    # An earlier, lower snapshot keeps its proportional movement.
    assert restated_value(700.0, r) == pytest.approx(700.0 * 540.0 / 726.2, abs=0.01)


def test_ratio_none_when_no_basis_or_no_current():
    assert correction_ratio(None, 540.0) is None
    assert correction_ratio(726.2, None) is None
    assert correction_ratio(0.0, 540.0) is None
    assert correction_ratio(-5.0, 540.0) is None


def test_ratio_zero_corrected_is_real():
    # Player removed by the correction: history scales to 0, not skipped.
    assert correction_ratio(300.0, 0.0) == 0.0
    assert restated_value(300.0, 0.0) == 0.0


def test_restated_value_none_passthrough():
    assert restated_value(None, 0.75) is None
    assert restated_value(500.0, None) == 500.0


def test_window_start():
    assert window_start(date(2026, 12, 1), 14) == date(2026, 11, 17)
    assert window_start(date(2026, 12, 1), 0) == date(2026, 11, 30)


# ---------------------------------------------------------------------------
# DB pass against a fake psycopg3-shaped connection.
# ---------------------------------------------------------------------------

_FIX_DATE = date(2026, 12, 1)
_D1 = date(2026, 11, 29)
_D2 = date(2026, 11, 30)


def _hist_row(pid, value, as_of=None):
    row = {"player_id": pid, "value": value, "sf_value": None,
           "value_8": None, "value_12": None, "value_14": None,
           "sf_value_8": None, "sf_value_12": None, "sf_value_14": None}
    if as_of is not None:
        row["as_of_date"] = as_of
    return row


def _current_row(pid, value):
    return {"player_id": pid, "value_1qb": value, "value_sf": None,
            "value_8": None, "value_12": None, "value_14": None,
            "sf_value_8": None, "sf_value_12": None, "sf_value_14": None}


def _dataset():
    """Allen 726.2 -> 540.0 and Bowers 800.0 -> 600.0 corrections."""
    return {
        "corrected": [_current_row("allen", 540.0),
                      _current_row("bowers", 600.0)],
        "pre": [_hist_row("allen", 726.2), _hist_row("bowers", 800.0)],
        "window": {
            _D1: [_hist_row("allen", 700.0, _D1)],
            _D2: [_hist_row("allen", 726.2, _D2),
                  _hist_row("bowers", 800.0, _D2)],
        },
    }


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)


class _FakeCursor:
    """Cursor carries executemany — Connection must not (psycopg3)."""

    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, params_seq):
        self._conn.executemany_calls.append((sql, list(params_seq)))


class _FakeConn:
    def __init__(self, dataset):
        self._ds = dataset
        self.execute_calls = []      # [(sql, params)]
        self.executemany_calls = []  # [(sql, [param dicts])]

    def execute(self, sql, params=None):
        self.execute_calls.append((sql, params))
        if "statement_timeout" in sql:
            return _FakeResult([])
        if "FROM player_values" in sql:
            return _FakeResult(self._ds["corrected"])
        if "DISTINCT as_of_date" in sql:
            return _FakeResult([{"as_of_date": d}
                                for d in sorted(self._ds["window"])])
        if "DISTINCT ON" in sql:
            batch = params[2]
            return _FakeResult([r for r in self._ds["pre"]
                                if r["player_id"] in batch])
        if "as_of_date = %s" in sql:
            return _FakeResult(self._ds["window"].get(params[1], []))
        raise AssertionError(f"unexpected SQL: {sql!r}")

    def cursor(self):
        return _FakeCursor(self)


@pytest.fixture
def fake_conn(monkeypatch):
    conn = _FakeConn(_dataset())

    @contextmanager
    def _get_conn(*args, **kwargs):
        yield conn

    monkeypatch.setattr("dashboard_services.db.get_conn", _get_conn)
    return conn


def _sqls(conn):
    return [sql for sql, _ in conn.execute_calls]


def test_session_timeout_set_first_on_read_and_write(fake_conn, monkeypatch):
    monkeypatch.setattr(restate_mod, "WRITE_BATCH_SIZE", 500)
    result = restate_history(fix_date=_FIX_DATE, days=14, apply=True)
    assert result["rows_restated"] == 3
    sqls = _sqls(fake_conn)
    # First statement on the connection is the timeout raise, and it is
    # repeated for the write checkout.
    assert "SET statement_timeout" in sqls[0]
    assert "900" in sqls[0]
    timeout_sets = [s for s in sqls if "SET statement_timeout" in s]
    assert len(timeout_sets) == 2


def test_reads_are_chunked(fake_conn, monkeypatch):
    # One player per batch forces one anchor query per player.
    monkeypatch.setattr(restate_mod, "PLAYER_BATCH_SIZE", 1)
    result = restate_history(fix_date=_FIX_DATE, days=14, apply=False)
    assert result["rows_in_window"] == 3
    assert result["would_restate"] == 3
    assert result["dry_run"] is True
    sqls = _sqls(fake_conn)
    anchor_qs = [s for s in sqls if "DISTINCT ON" in s]
    assert len(anchor_qs) == 2
    assert all("player_id = ANY" in s for s in anchor_qs)
    day_qs = [s for s in sqls if "as_of_date = %s" in s]
    assert len(day_qs) == 2  # one per snapshot date in the window
    # Dry run writes nothing.
    assert fake_conn.executemany_calls == []


def test_apply_writes_chunked_with_restated_values(fake_conn, monkeypatch):
    monkeypatch.setattr(restate_mod, "WRITE_BATCH_SIZE", 2)
    result = restate_history(fix_date=_FIX_DATE, days=14, apply=True)
    assert result["rows_restated"] == 3
    assert result["players_restated"] == 2
    # 3 updates in batches of 2 -> two executemany calls.
    assert len(fake_conn.executemany_calls) == 2
    written = [p for _, params in fake_conn.executemany_calls
               for p in params]
    by_key = {(p["player_id"], p["as_of_date"]): p for p in written}
    # Window-edge snapshot lands exactly on the corrected value.
    assert by_key[("allen", _D2)]["value"] == pytest.approx(540.0)
    assert by_key[("bowers", _D2)]["value"] == pytest.approx(600.0)
    # Earlier snapshot keeps its proportional movement.
    assert by_key[("allen", _D1)]["value"] == pytest.approx(
        round(700.0 * 540.0 / 726.2, 2))
    assert all(p["source"] == "model" for p in written)


def test_second_apply_is_noop(fake_conn, monkeypatch):
    first = restate_history(fix_date=_FIX_DATE, days=14, apply=True)
    assert first["rows_restated"] == 3
    written = [p for _, params in fake_conn.executemany_calls
               for p in params]
    # Feed the restated values back as the stored history: the pre-fix
    # anchor now sits on the corrected basis, so ratios come out 1.0.
    ds = _dataset()
    latest = {}
    window = {}
    for p in written:
        row = _hist_row(p["player_id"], p["value"], p["as_of_date"])
        window.setdefault(p["as_of_date"], []).append(row)
        if p["player_id"] not in latest or \
                p["as_of_date"] > latest[p["player_id"]]["as_of_date"]:
            latest[p["player_id"]] = row
    ds["window"] = window
    ds["pre"] = [_hist_row(pid, r["value"]) for pid, r in latest.items()]
    fake_conn._ds = ds
    fake_conn.executemany_calls.clear()
    second = restate_history(fix_date=_FIX_DATE, days=14, apply=True)
    assert second["rows_restated"] == 0
    assert fake_conn.executemany_calls == []
