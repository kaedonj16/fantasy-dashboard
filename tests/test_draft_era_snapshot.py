"""Tests for the draft-era snapshot store (Batch 2A, migration 090).

Pure logic against an in-memory fake connection -- no DB, no network.
They pin: snapshot rows carry only what the writer resolved (NULL for
the rest), writes are first-write-wins, reads round-trip, and the
backtest harness labels segments 'true' when a snapshot exists and
'proxy' when it falls back to the live pool.
"""
import pytest

pytest.importorskip("psycopg")

from utils.draft_snapshot import (
    build_snapshot_rows,
    inputs_label,
    load_snapshot,
    write_snapshot_rows,
)


class _Cursor:
    def __init__(self, conn):
        self._conn = conn
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, rows):
        self.rowcount = 0
        for row in rows:
            self.rowcount += self._conn._insert(sql, row)


class _Result:
    def __init__(self, rows):
        self._rows = rows
        self.rowcount = len(rows)

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeConn:
    """Minimal psycopg-shaped fake honouring the snapshot SQL contract:
    INSERT ... ON CONFLICT DO NOTHING on the segment key, SELECT by
    segment. Any other SQL is a test failure."""

    def __init__(self):
        self.store = {}

    def _insert(self, sql, row):
        assert "draft_era_snapshots" in sql and "DO NOTHING" in sql
        key = (row["season"], row["draft_type"], row["is_superflex"],
               row["num_teams"], row["player_id"])
        if key in self.store:
            return 0
        self.store[key] = dict(row)
        return 1

    def execute(self, sql, params=None):
        if sql.strip().upper().startswith("INSERT"):
            return _InsertResult(self._insert(sql, params))
        if "FROM draft_era_snapshots" in sql:
            season, dtype, sf, nteams = params
            rows = [
                {"player_id": pid, **{k: v for k, v in row.items()
                                      if k not in ("season", "draft_type",
                                                   "is_superflex",
                                                   "num_teams",
                                                   "player_id")}}
                for (s, t, f, n, pid), row in self.store.items()
                if (s, t, f, n) == (season, dtype, sf, nteams)
            ]
            return _Result(rows)
        raise AssertionError(f"unexpected SQL: {sql}")

    def cursor(self):
        return _Cursor(self)


class _InsertResult:
    def __init__(self, n):
        self.rowcount = n


SEG = dict(season=2026, draft_type="startup", is_superflex=True,
           num_teams=12)


def _rows(**over):
    kw = dict(
        player_ids=["1001", "1002"],
        adp_stats={"1001": {"mean": 12.5, "std": 3.25, "sample_size": 410}},
        model_values={"1001": 8200.0},
        positions={"1001": "RB", "1002": "WR"},
    )
    kw.update(over)
    return build_snapshot_rows(**{**SEG, **kw})


def test_round_trip_write_then_read():
    conn = FakeConn()
    inserted = write_snapshot_rows(conn, _rows())
    assert inserted == 2
    snap = load_snapshot(conn, **SEG)
    assert set(snap) == {"1001", "1002"}
    r = snap["1001"]
    assert r["position"] == "RB"
    assert r["model_value"] == 8200.0
    assert r["adp_mean"] == 12.5
    assert r["adp_std"] == 3.25
    assert r["adp_sample_size"] == 410


def test_unresolved_inputs_are_null_not_fabricated():
    conn = FakeConn()
    write_snapshot_rows(conn, _rows())
    snap = load_snapshot(conn, **SEG)
    # 1002 was in no resolved map: everything but the key/position is NULL.
    r = snap["1002"]
    assert r["projected_ppg"] is None
    assert r["model_value"] is None
    assert r["tier"] is None
    assert r["adp_mean"] is None
    assert r["adp_std"] is None
    assert r["adp_sample_size"] is None
    # 1001 had no projection/tier resolved either (the crawler path
    # resolves neither) -- NULL even though value/ADP exist.
    assert snap["1001"]["projected_ppg"] is None
    assert snap["1001"]["tier"] is None


def test_first_write_wins():
    conn = FakeConn()
    write_snapshot_rows(conn, _rows())
    later = build_snapshot_rows(
        **SEG, player_ids=["1001"],
        model_values={"1001": 1.0},
        adp_stats={"1001": {"mean": 99.0, "std": 1.0, "sample_size": 5}},
    )
    inserted = write_snapshot_rows(conn, later)
    assert inserted == 0
    snap = load_snapshot(conn, **SEG)
    assert snap["1001"]["model_value"] == 8200.0
    assert snap["1001"]["adp_mean"] == 12.5


def test_segments_do_not_collide():
    conn = FakeConn()
    write_snapshot_rows(conn, _rows())
    assert load_snapshot(conn, season=2026, draft_type="rookie",
                         is_superflex=True, num_teams=12) == {}
    assert load_snapshot(conn, season=2025, draft_type="startup",
                         is_superflex=True, num_teams=12) == {}


def test_inputs_label():
    assert inputs_label({"1001": {}}) == "true"
    assert inputs_label({}) == "proxy"
    assert inputs_label(None) == "proxy"


def test_harness_labels_proxy_vs_true(monkeypatch):
    """The backtest factory consults the snapshot store: a segment with
    a snapshot is 'true' and snapshot-backed; without one it is 'proxy'
    and live-pool-backed."""
    import data_building.run_draft_backtest as bt

    live_calls = []
    snap_calls = []

    def fake_live(draft_type, is_sf, num_teams):
        live_calls.append(draft_type)
        return lambda pick: None

    def fake_snap(snapshot, draft_type, is_sf, num_teams):
        snap_calls.append(draft_type)
        return lambda pick: None

    monkeypatch.setattr(bt, "build_value_fn", fake_live)
    monkeypatch.setattr(bt, "build_snapshot_value_fn", fake_snap)
    monkeypatch.setattr(bt, "load_segment_snapshot",
                        lambda season, dt, sf, nt: {})

    factory = bt.make_value_fn_factory(12, season=2026)
    factory(False, "startup")
    assert factory.labels[(False, "startup")] == "proxy"
    assert live_calls == ["startup"] and snap_calls == []

    monkeypatch.setattr(
        bt, "load_segment_snapshot",
        lambda season, dt, sf, nt: {"1001": {"model_value": 5.0}})
    factory2 = bt.make_value_fn_factory(12, season=2026)
    factory2(True, "rookie")
    assert factory2.labels[(True, "rookie")] == "true"
    assert snap_calls == ["rookie"]


def test_snapshot_value_fn_uses_only_frozen_inputs():
    import data_building.run_draft_backtest as bt

    snapshot = {
        "1001": {"position": "RB", "model_value": 9000.0,
                 "projected_ppg": 18.0, "tier": None,
                 "adp_mean": 5.0, "adp_std": 2.0, "adp_sample_size": 300},
        "1002": {"position": "RB", "model_value": 3000.0,
                 "projected_ppg": 10.0, "tier": None,
                 "adp_mean": 40.0, "adp_std": 6.0, "adp_sample_size": 300},
        "1003": {"position": "WR", "model_value": 8000.0,
                 "projected_ppg": 16.0, "tier": 2,
                 "adp_mean": 9.0, "adp_std": 3.0, "adp_sample_size": 300},
    }
    fn = bt.build_snapshot_value_fn(snapshot, "startup", False, 12)
    out = fn({"player_id": "1001", "position": "RB"})
    assert out is not None
    assert out["value"] == 9000.0
    assert out["avg_pick"] == 5.0
    # Frozen inputs only: no current age / momentum leaks in.
    assert out["age"] is None
    assert out["rank_change_7d"] is None
    # Stored tier wins when the snapshot carries one.
    assert fn({"player_id": "1003", "position": "WR"})["tier"] == 2
    # Absent from the snapshot -> ungraded, like absent from the pool.
    assert fn({"player_id": "9999", "position": "RB"}) is None


def test_migration_090_shape():
    import pathlib
    sql = (pathlib.Path(__file__).resolve().parent.parent
           / "migrations" / "090_draft_era_snapshots.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS draft_era_snapshots" in sql
    for col in ("projected_ppg", "model_value", "tier", "adp_mean",
                "adp_std", "captured_at", "source"):
        assert col in sql
    assert "PRIMARY KEY (season, draft_type, is_superflex, num_teams, player_id)" in sql
