"""Statement-timeout fixes for the last two daily-run casualties (2026-12-01).

The shared pool sets a 60s statement_timeout on every pooled connection
(dashboard_services.db, tuned so wedged WEB queries fail fast). After
#3344/#3345 armed the restate script and the WLS calibration, the daily
run's FAILED STEPS were down to two, both cancelled by that 60s cap:

1. build_daily_model_values -> record_model_value_snapshot: its
   previous-value read is a DISTINCT ON over the full roster against the
   ever-growing player_value_history table. The snapshot now runs
   through _snapshot_conn (SET LOCAL timeout, transaction-scoped) and
   reads/writes in _SNAPSHOT_BATCH-sized batches -- per-player
   independent, so batching returns identical rows.

2. draft_adp_crawl -> compute_adp: the full-corpus INSERT..SELECT had
   outgrown even the 10-minute SET LOCAL it carried since Oct 2026.
   The recompute now runs one upsert per segment (the aggregate's
   GROUP BY key dimensions) in a single transaction, so each statement
   scans only its segment's picks and the resulting rows are identical.

Fakes mirror the real psycopg3 API: executemany lives only on cursors.
"""
from contextlib import contextmanager
from datetime import date

import pytest

pytest.importorskip("numpy")  # player_value_history imports numpy at load


# ── Fakes mirroring the real psycopg3 API ───────────────────────────────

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
    def __init__(self, prev_values=None, segments=None, count=0):
        self.statements = []
        self.executemany_calls = []
        self.prev_values = prev_values or {}
        self.segments = segments or []
        self.count = count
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
            return [{"player_id": pid, "value": self.prev_values[pid]}
                    for pid in pid_batch if pid in self.prev_values]
        if "DISTINCT" in self._last_sql:
            # compute_adp segment enumeration
            return self.segments
        return []

    def fetchone(self):
        return {"n": self.count}


# ── 1. record_model_value_snapshot ──────────────────────────────────────

_PLAYERS = [
    {"id": "p1", "name": "Alpha", "position": "RB", "team": "DET", "value": 200.0},
    {"id": "p2", "name": "Bravo", "position": "WR", "team": "MIA", "value": 50.0},
    {"id": "p3", "name": "Charl", "position": "QB", "team": "BUF", "value": 100.1},
    {"id": "p4", "name": "Delta", "position": "TE", "team": "KC", "value": 100.0},
    {"id": "p5", "name": "Echo", "position": "RB", "team": "SF", "value": 90.0},
]
_PREV = {"p1": 100.0, "p3": 100.0, "p4": 200.0, "p5": 80.0}
# Default EMA (alpha 0.70): p1 170.0, p2 50.0 (no prev), p4 130.0, p5 87.0.
# p3 blends to 100.07, a 0.07% change < the 0.5% floor -> skipped.
_EXPECTED_ROWS = [
    ("2026-12-01", "p1", "Alpha", "RB", "DET", 170.0, "model"),
    ("2026-12-01", "p2", "Bravo", "WR", "MIA", 50.0, "model"),
    ("2026-12-01", "p4", "Delta", "TE", "KC", 130.0, "model"),
    ("2026-12-01", "p5", "Echo", "RB", "SF", 87.0, "model"),
]


def _run_snapshot(monkeypatch, pvh, batch):
    """Run record_model_value_snapshot against fresh fakes; return
    (n_written, read_conn, write_conn)."""
    monkeypatch.setattr(pvh, "init_value_history_db", lambda: None)
    monkeypatch.setattr(pvh, "_SNAPSHOT_BATCH", batch)
    read_conn = _FakeConn(prev_values=_PREV)
    write_conn = _FakeConn()
    conns = iter([read_conn, write_conn])

    @contextmanager
    def fake_get_conn(*args, **kwargs):
        yield next(conns)

    monkeypatch.setattr(pvh, "get_conn", fake_get_conn)
    n = pvh.record_model_value_snapshot(_PLAYERS, as_of=date(2026, 12, 1))
    return n, read_conn, write_conn


def test_snapshot_arms_timeout_and_batches_reads_and_writes(monkeypatch):
    import dashboard_services.player_value_history as pvh

    n, read_conn, write_conn = _run_snapshot(monkeypatch, pvh, batch=2)
    assert n == 4

    # Both transactions open with the SET LOCAL batch timeout.
    for conn in (read_conn, write_conn):
        first_sql = conn.statements[0][0]
        assert first_sql.startswith("SET LOCAL statement_timeout")
        assert str(pvh._SNAPSHOT_STATEMENT_TIMEOUT_MS) in first_sql

    # Prev-value read: 5 players at batch 2 -> 3 bounded DISTINCT ON queries.
    reads = [(s, p) for s, p in read_conn.statements if "DISTINCT ON" in s]
    assert [len(p[1]) for _, p in reads] == [2, 2, 1]

    # Writes: 4 rows at batch 2 -> 2 executemany calls, exact expected rows.
    assert [len(seq) for _, seq in write_conn.executemany_calls] == [2, 2]
    written = [row for _, seq in write_conn.executemany_calls for row in seq]
    assert written == _EXPECTED_ROWS


def test_snapshot_chunked_matches_unchunked(monkeypatch):
    """Batching must not change a single written row."""
    import dashboard_services.player_value_history as pvh

    n_small, _, write_small = _run_snapshot(monkeypatch, pvh, batch=2)
    n_big, _, write_big = _run_snapshot(monkeypatch, pvh, batch=250)
    assert n_small == n_big == 4
    rows_small = [r for _, seq in write_small.executemany_calls for r in seq]
    rows_big = [r for _, seq in write_big.executemany_calls for r in seq]
    assert rows_small == rows_big == _EXPECTED_ROWS
    # Unchunked: exactly one read query and one executemany call.
    assert len(write_big.executemany_calls) == 1


# ── 2. compute_adp segmentation ─────────────────────────────────────────

_SEGMENTS = [
    {"draft_type": "startup", "season": 2025,
     "seg_is_superflex": False, "seg_num_teams": 12},
    {"draft_type": "rookie", "season": 2025,
     "seg_is_superflex": True, "seg_num_teams": 10},
    {"draft_type": None, "season": None,
     "seg_is_superflex": False, "seg_num_teams": 12},
]


def test_compute_adp_segments_and_timeout(monkeypatch):
    import data_building.trade_intel.draft_adp_crawler as crawler

    fake = _FakeConn(segments=_SEGMENTS, count=42)

    @contextmanager
    def fake_get_conn(*args, **kwargs):
        yield fake

    monkeypatch.setattr(crawler, "get_conn", fake_get_conn)
    assert crawler.compute_adp() == 42

    sqls = [s for s, _ in fake.statements]
    # Timeout armed first, transaction-scoped, env-overridable default 10min.
    assert sqls[0].startswith("SET LOCAL statement_timeout")
    assert str(crawler._DRAFT_ADP_STATEMENT_TIMEOUT_MS) in sqls[0]

    # One upsert per segment, each restricted to its segment with
    # NULL-safe draft_type/season matching, aggregates unchanged.
    inserts = [(s, p) for s, p in fake.statements if "INSERT INTO draft_adp" in s]
    assert len(inserts) == len(_SEGMENTS)
    for (sql, params), seg in zip(inserts, _SEGMENTS):
        assert "IS NOT DISTINCT FROM" in sql
        assert "ROUND(AVG(p.pick_no)::numeric, 2)" in sql
        assert "STDDEV(p.pick_no)" in sql
        assert "ON CONFLICT (player_id, draft_type, season, is_superflex, num_teams)" in sql
        assert "GROUP BY p.player_id, d.draft_type, d.season" in sql
        assert params == (seg["draft_type"], seg["season"],
                          seg["seg_is_superflex"], seg["seg_num_teams"])

    # Still finishes with the total-row count.
    assert "SELECT COUNT(*) AS n FROM draft_adp" in sqls[-1]
