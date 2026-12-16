"""DB retention maintenance (2026-12-16 audit): thinning plan, prunes.

The thinning plan is a pure function and is tested directly, including a
simulation of get_values_as_of semantics (latest snapshot date <= target)
over the kept dates. The SQL passes are tested against a fake connection
that records statements and rowcounts.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest


from dashboard_services import db_maintenance as dm


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self._conn.statements.append((sql, params))
        self.rowcount = self._conn.rowcount
        return self

    def fetchall(self):
        return self._conn.select_rows


class _FakeConn:
    def __init__(self, select_rows=None, rowcount=3):
        self.statements = []
        self.select_rows = select_rows or []
        self.rowcount = rowcount
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def commit(self):
        self.committed = True

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql, params=None):
        cur = _FakeCursor(self)
        cur.execute(sql, params)
        return cur


@pytest.fixture()
def fake_db(monkeypatch):
    import dashboard_services.db as db

    holder = {}

    def install(conn):
        holder["conn"] = conn
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        return conn

    holder["install"] = install
    return holder


# ---------------------------------------------------------------------------
# Value-history thinning plan (pure)
# ---------------------------------------------------------------------------

def _daily(start: date, days: int):
    return [("model", start + timedelta(days=i)) for i in range(days)]


def test_thinning_keeps_recent_and_one_per_week():
    today = date(2026, 12, 16)
    start = today - timedelta(days=300)
    doomed = dm.plan_value_history_thinning(_daily(start, 300), today=today)
    doomed_dates = {d for _s, d in doomed}
    horizon = today - timedelta(days=120)
    # Nothing inside the horizon is ever deleted.
    assert all(d < horizon for d in doomed_dates)
    # Every ISO week fully older than the horizon keeps exactly its
    # latest date (the week straddling the horizon keeps its canonical
    # date, which is inside the horizon, so its old days all go; the
    # table's earliest snapshot is also always kept).
    kept_old = {
        start + timedelta(days=i)
        for i in range(300)
        if start + timedelta(days=i) < horizon
    } - doomed_dates
    weeks = {}
    for d in kept_old:
        iso = d.isocalendar()
        weeks.setdefault((iso[0], iso[1]), []).append(d)
    horizon_week = (horizon.isocalendar()[0], horizon.isocalendar()[1])
    full_old_weeks = {
        (d.isocalendar()[0], d.isocalendar()[1])
        for d in (start + timedelta(days=i) for i in range(300))
        if d < horizon
    } - {horizon_week}
    assert set(weeks) == full_old_weeks
    for week_key, week_dates in weeks.items():
        expected = 2 if week_key == (start.isocalendar()[0], start.isocalendar()[1]) else 1
        assert len(week_dates) == expected  # canonical (+ earliest in week 1)
    assert start in kept_old


def test_thinning_preserves_as_of_resolution_within_a_week():
    """Simulate get_values_as_of over kept dates: for any target date, the
    resolved snapshot date exists after thinning and is at most 7 days
    earlier than the pre-thinning resolution."""
    today = date(2026, 12, 16)
    start = today - timedelta(days=300)
    all_dates = sorted(d for _s, d in _daily(start, 300))
    doomed = {d for _s, d in dm.plan_value_history_thinning(_daily(start, 300), today=today)}
    kept = [d for d in all_dates if d not in doomed]

    def resolve(dates, target):
        eligible = [d for d in dates if d <= target]
        return eligible[-1] if eligible else None

    for offset in range(0, 300, 7):
        target = start + timedelta(days=offset)
        before = resolve(all_dates, target)
        after = resolve(kept, target)
        assert after is not None
        assert 0 <= (before - after).days <= 7


def test_thinning_is_per_source():
    today = date(2026, 12, 16)
    start = today - timedelta(days=200)
    rows = _daily(start, 200) + [
        ("calibrated", start + timedelta(days=i)) for i in range(200)
    ]
    doomed = dm.plan_value_history_thinning(rows, today=today)
    assert {s for s, _d in doomed} == {"model", "calibrated"}


# ---------------------------------------------------------------------------
# SQL passes against the fake connection
# ---------------------------------------------------------------------------

def test_thin_player_value_history_deletes_planned_dates(fake_db):
    today = date(2026, 12, 16)
    start = today - timedelta(days=200)
    rows = [
        {"source": "model", "as_of_date": start + timedelta(days=i)}
        for i in range(200)
    ]
    conn = fake_db["install"](_FakeConn(select_rows=rows, rowcount=10))
    deleted = dm.thin_player_value_history(today=today)
    deletes = [s for s in conn.statements if s[0].lstrip().upper().startswith("DELETE")]
    assert deletes, "expected DELETE statements"
    assert all("player_value_history" in sql for sql, _p in deletes)
    assert deleted == 10 * len(deletes)
    assert conn.committed


def test_prune_rookie_snapshots_keeps_latest_per_player(fake_db):
    conn = fake_db["install"](_FakeConn(rowcount=42))
    assert dm.prune_rookie_profile_snapshots(today=date(2026, 12, 16)) == 42
    sql, params = conn.statements[0]
    # The latest-per-player guard is the MAX(snapshot_date) anti-join.
    assert "MAX(s2.snapshot_date)" in sql
    assert "draft_class_year" in sql and "player_id" in sql
    assert params == (date(2026, 12, 2),)  # today - 14 days


def test_prune_analytics_events_uses_90_day_window(fake_db):
    conn = fake_db["install"](_FakeConn(rowcount=5))
    assert dm.prune_analytics_events() == 5
    sql, params = conn.statements[0]
    assert "analytics_events" in sql and params == ("90",)


def test_cleanup_app_state_injury_keys_keeps_current_week(fake_db):
    conn = fake_db["install"](_FakeConn(rowcount=2))
    assert dm.cleanup_app_state_injury_keys(2026, 15) == 2
    sql, params = conn.statements[0]
    assert "injury_last_seen_%" in sql
    assert params == ("injury_last_seen_2026_15",)


def test_purge_old_season_injury_snapshots(fake_db):
    conn = fake_db["install"](_FakeConn(rowcount=7))
    assert dm.purge_old_season_injury_snapshots(2026) == 7
    sql, params = conn.statements[0]
    assert "player_injury_snapshots" in sql and params == (2026,)


def test_maintenance_functions_fail_soft(fake_db, monkeypatch):
    import dashboard_services.db as db

    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(db, "get_conn", boom)
    assert dm.thin_player_value_history() == 0
    assert dm.prune_rookie_profile_snapshots() == 0
    assert dm.prune_analytics_events() == 0
    assert dm.cleanup_app_state_injury_keys(2026, 15) == 0
    assert dm.purge_old_season_injury_snapshots(2026) == 0


def test_run_daily_maintenance_summary(fake_db):
    fake_db["install"](_FakeConn(select_rows=[], rowcount=1))
    summary = dm.run_daily_maintenance(season=2026, week=15)
    assert set(summary) == {
        "value_history_thinned",
        "rookie_snapshots_pruned",
        "analytics_events_pruned",
        "injury_snapshots_purged",
        "app_state_injury_keys_cleaned",
    }
