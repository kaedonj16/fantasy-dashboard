"""Statement-timeout fix for the data_building model snapshot (2026-12-01).

The shared pool sets a 60s statement_timeout on every pooled connection
(dashboard_services.db, tuned so wedged WEB queries fail fast). The
2026-12-01 manual daily run's record_model_value_snapshot step -- the
data_building.player_value_history copy, which cron_daily and
build_daily_value_table actually call -- was cancelled by that cap: its
previous-value read is a DISTINCT ON over the full roster against the
ever-growing player_value_history table, and its write was a single
executemany over every row.

The dashboard_services copy of this function got the batch treatment in
83594a661 (_snapshot_conn + _SNAPSHOT_BATCH), but the cron calls this
module, so the failure survived that fix. This module now mirrors the
same pattern: SET LOCAL timeout scoped to the transaction, previous
values read in _SNAPSHOT_BATCH-sized player batches, rows written in
_SNAPSHOT_BATCH-sized executemany batches. The DISTINCT ON is
per-player independent, so batching returns identical rows.

Fakes mirror the real psycopg3 API: executemany lives only on cursors.
"""
from contextlib import contextmanager
from datetime import date

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("bs4")


# ── Fakes mirroring the real psycopg3 API ───────────────────────────────

_VALUE_COLS = ["value", "sf_value", "value_8", "value_12", "value_14",
               "sf_value_8", "sf_value_12", "sf_value_14"]


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._conn.statements.append((sql, params))

    def executemany(self, sql, seq):
        self._conn.executemany_calls.append((sql, list(seq)))


class _FakeConn:
    def __init__(self, prev_rows=None):
        self.statements = []
        self.executemany_calls = []
        self.prev_rows = prev_rows or {}
        self._last_sql = ""
        self._last_params = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        self._last_sql = sql
        self._last_params = params
        return self

    def fetchall(self):
        if "DISTINCT ON" in self._last_sql:
            # record_model_value_snapshot prev-value read:
            # params = (source, pid_batch, snapshot_date)
            _, pid_batch, _ = self._last_params
            return [self.prev_rows[pid] for pid in pid_batch
                    if pid in self.prev_rows]
        return []


def _prev_row(pid, **cols):
    row = {"player_id": pid}
    for col in _VALUE_COLS:
        row[col] = cols.get(col, 0.0)
    return row


# ── Fixture data ────────────────────────────────────────────────────────

_PLAYERS = [
    {"id": "p1", "name": "Alpha", "position": "RB", "team": "DET",
     "value": 200.0, "fc_value": 210.5},
    {"id": "p2", "name": "Bravo", "position": "WR", "team": "MIA",
     "value": 50.0, "sf_value": 60.0, "second_value": 55.0},
    {"id": "p3", "name": "Charl", "position": "QB", "team": "BUF",
     **{col: 100.0 for col in _VALUE_COLS}},
    {"id": "p4", "name": "Delta", "position": "TE", "team": "KC",
     "value": 100.0},
]
_PREV = {
    "p1": _prev_row("p1", value=100.0),
    "p3": _prev_row("p3", **{col: 100.0 for col in _VALUE_COLS}),
    "p4": _prev_row("p4", value=200.0),
}
# Default EMA (alpha 0.35): p1 value 135.0 (sf has no prev -> raw 200.0),
# p2 raw (no prev), p4 value 165.0 (sf raw 100.0). p3 blends to its prev
# on every column (0% change) -> skipped by the min-change guard.
_EXPECTED_ROWS = [
    ("2026-12-01", "p1", "Alpha", "RB", "DET",
     135.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "model", 210.5, None),
    ("2026-12-01", "p2", "Bravo", "WR", "MIA",
     50.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "model", None, 55.0),
    ("2026-12-01", "p4", "Delta", "TE", "KC",
     165.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "model", None, None),
]


def _run_snapshot(monkeypatch, pvh, batch):
    """Run record_model_value_snapshot against fresh fakes; return
    (n_written, read_conn, write_conn)."""
    monkeypatch.setattr(pvh, "init_value_history_db", lambda: None)
    monkeypatch.setattr(pvh, "_SNAPSHOT_BATCH", batch)
    read_conn = _FakeConn(prev_rows=_PREV)
    write_conn = _FakeConn()
    conns = iter([read_conn, write_conn])

    @contextmanager
    def fake_get_conn():
        yield next(conns)

    monkeypatch.setattr(pvh, "get_conn", fake_get_conn)
    n = pvh.record_model_value_snapshot(
        _PLAYERS, as_of=date(2026, 12, 1))
    return n, read_conn, write_conn


def _flatten(conn):
    return [row for _, rows in conn.executemany_calls for row in rows]


# ── Tests ───────────────────────────────────────────────────────────────

def test_snapshot_sets_local_timeout_on_both_connections(monkeypatch):
    from data_building import player_value_history as pvh

    _, read_conn, write_conn = _run_snapshot(monkeypatch, pvh, batch=250)
    for conn in (read_conn, write_conn):
        first_sql = conn.statements[0][0]
        assert "SET LOCAL statement_timeout" in first_sql
        assert str(pvh._SNAPSHOT_STATEMENT_TIMEOUT_MS) in first_sql


def test_snapshot_rows_identical_batched_or_not(monkeypatch):
    from data_building import player_value_history as pvh

    n_big, _, write_big = _run_snapshot(monkeypatch, pvh, batch=250)
    n_small, _, write_small = _run_snapshot(monkeypatch, pvh, batch=2)

    assert n_big == n_small == len(_EXPECTED_ROWS)
    assert _flatten(write_big) == _EXPECTED_ROWS
    assert _flatten(write_small) == _EXPECTED_ROWS


def test_snapshot_batches_reads_and_writes(monkeypatch):
    from data_building import player_value_history as pvh

    _, read_conn, write_conn = _run_snapshot(monkeypatch, pvh, batch=2)

    read_batches = [params[1] for sql, params in read_conn.statements
                    if "DISTINCT ON" in sql]
    assert read_batches == [["p1", "p2"], ["p3", "p4"]]
    # 3 rows written in batches of 2 -> two executemany calls (2 + 1).
    assert [len(rows) for _, rows in write_conn.executemany_calls] == [2, 1]
