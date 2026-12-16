"""Wiring pins for the 2026-12-16 DB cleanup:

- the scorezone poll cron calls maybe_prune_plays (the retention that
  never fired from the in-app leader loop),
- trade-crawl recrawl picks exclude pre-2025 seasons while first-crawl
  ("new") picks stay unfiltered,
- the ops script refuses its dangerous steps without their guards.
"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# ScoreZone poll cron prune wiring
# ---------------------------------------------------------------------------

def test_scorezone_poll_main_calls_maybe_prune():
    mod = _load_script("scorezone_poll")
    src = inspect.getsource(mod.main)
    assert "maybe_prune_plays" in src


# ---------------------------------------------------------------------------
# Trade crawl season floor
# ---------------------------------------------------------------------------

class _CaptureCursor:
    def __init__(self, captured):
        self._captured = captured

    def fetchall(self):
        return []


class _CaptureConn:
    def __init__(self, captured):
        self._captured = captured

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self._captured.append((sql, params))
        return _CaptureCursor(self._captured)


def _capture_selection(monkeypatch, mode):
    from data_building.trade_intel import trade_crawler as tc

    captured = []
    conn = _CaptureConn(captured)
    monkeypatch.setattr(tc, "get_conn", lambda *a, **k: conn)
    tc._leagues_to_crawl(batch_size=100, crawl_mode=mode, recrawl_days=7)
    return tc, captured


def test_existing_mode_recrawl_picks_have_season_floor(monkeypatch):
    tc, captured = _capture_selection(monkeypatch, "existing")
    assert len(captured) >= 3  # SET LOCAL + reserve + velocity
    picks = [(q, p) for q, p in captured if "FROM trade_intel_leagues" in q]
    assert picks
    for query, params in picks:
        assert "season >= %s" in query
        assert tc.RECRAWL_MIN_SEASON in params
        assert tc.RECRAWL_MIN_SEASON == 2025


def test_both_mode_recrawl_picks_have_season_floor_new_pick_unfiltered(monkeypatch):
    tc, captured = _capture_selection(monkeypatch, "both")
    picks = [(q, p) for q, p in captured if "FROM trade_intel_leagues" in q]
    assert picks
    new_picks = [(q, p) for q, p in picks if "last_crawled_week IS NULL" in q and "ORDER BY discovered_at ASC" in q]
    assert new_picks, "expected the never-crawled pick to be captured"
    for query, _params in new_picks:
        assert "season >= %s" not in query  # first crawls drain old seasons by design
    recrawl_picks = [(q, p) for q, p in picks if (q, p) not in new_picks]
    assert recrawl_picks
    for query, params in recrawl_picks:
        assert "season >= %s" in query
        assert tc.RECRAWL_MIN_SEASON in params


def test_new_mode_has_no_season_floor(monkeypatch):
    _tc, captured = _capture_selection(monkeypatch, "new")
    picks = [(q, p) for q, p in captured if "FROM trade_intel_leagues" in q]
    assert picks
    for query, _params in picks:
        assert "season >= %s" not in query


# ---------------------------------------------------------------------------
# Ops script guards
# ---------------------------------------------------------------------------

def test_ops_script_archive_refuses_without_export_dir(capsys):
    mod = _load_script("db_cleanup")
    mod.phase2_archive(conn=None, apply=True, export_dir=None)
    out = capsys.readouterr().out
    assert "REFUSED" in out


def test_ops_script_vacuum_refuses_without_locking_flag(capsys):
    mod = _load_script("db_cleanup")
    mod.phase3_vacuum(conn=None, apply=True, locking_ok=False)
    out = capsys.readouterr().out
    assert "REFUSED" in out


def test_ops_script_phase1_lists_all_audit_indexes():
    mod = _load_script("db_cleanup")
    names = {name for name, _t, _mb, _e in mod.PHASE1_INDEXES}
    assert names == {
        "idx_draft_adp_picks_player_draft",
        "idx_tia_type",
        "idx_tia_player",
        "idx_tia_roster",
        "idx_player_value_history_date_sf_value",
        "idx_til_sf",
        "idx_tit_created",
        "idx_tit_season_week",
    }
    conditional = {name for name, _t, _mb, _e in mod.PHASE1_CONDITIONAL_INDEXES}
    assert conditional == {"idx_draft_adp_picks_draft"}


class _TxnCursor:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self._conn.executed.append(sql)
        # Any statement opens a transaction on a non-autocommit conn.
        if not self._conn._autocommit:
            self._conn.in_transaction = True

    def fetchone(self):
        return (1048576,)


class _TxnConn:
    """Fake pooled connection: like psycopg, flipping autocommit while a
    transaction is open raises."""

    def __init__(self):
        self._autocommit = False
        self.in_transaction = False
        self.executed = []
        self.commits = 0

    @property
    def autocommit(self):
        return self._autocommit

    @autocommit.setter
    def autocommit(self, value):
        if value and self.in_transaction:
            raise RuntimeError("can't change autocommit: connection in transaction")
        self._autocommit = value

    def cursor(self):
        return _TxnCursor(self)

    def commit(self):
        self.commits += 1
        self.in_transaction = False

    def rollback(self):
        self.in_transaction = False


class _BatchCursor:
    def __init__(self, rowcount):
        self.rowcount = 0
        self._next_rowcount = rowcount

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.rowcount = self._next_rowcount


class _BatchConn:
    def __init__(self, rowcount):
        self._cursor = _BatchCursor(rowcount)
        self.commits = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1


def test_ops_script_batched_delete_matches_its_call_sites():
    mod = _load_script("db_cleanup")
    # Every call site passes (conn, label, sql, params); a stray unused
    # parameter in the signature broke --phase2 --apply with a TypeError.
    assert "apply" not in inspect.signature(mod._batched_delete).parameters
    conn = _BatchConn(rowcount=3)
    total = mod._batched_delete(conn, "fake", "DELETE FROM t WHERE id IN (SELECT id FROM t LIMIT %s)", ())
    assert total == 3
    assert conn.commits == 1


def test_ops_script_phase1_apply_ends_open_transaction_before_autocommit():
    mod = _load_script("db_cleanup")
    conn = _TxnConn()
    mod._drop_indexes(conn, [("idx_fake", "some_table", 1, "scan 0")], apply=True)
    assert conn.commits >= 1
    assert conn.autocommit is True
    assert any("DROP INDEX CONCURRENTLY IF EXISTS idx_fake" in sql
               for sql in conn.executed)
