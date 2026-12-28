"""Unit tests for playoff-odds movement (dashboard_services.playoff_odds_history).

The DB is faked so the ranking + week-over-week delta logic can be exercised
without a live connection.
"""
from dashboard_services import playoff_odds_history as H


# ── _rank ────────────────────────────────────────────────────────────────────

def test_rank_orders_by_playoff_then_wins():
    rows = [
        {"roster_id": "1", "playoff_probability": 40.0, "avg_final_wins": 7.0},
        {"roster_id": "2", "playoff_probability": 90.0, "avg_final_wins": 9.0},
        {"roster_id": "3", "playoff_probability": 40.0, "avg_final_wins": 8.0},  # ties #1 on prob, more wins
    ]
    assert H._rank(rows) == {"2": 1, "3": 2, "1": 3}


def test_rank_handles_missing_values():
    rows = [{"roster_id": "1"}, {"roster_id": "2", "playoff_probability": 10.0}]
    assert H._rank(rows) == {"2": 1, "1": 2}


# ── record_and_movement (faked DB) ───────────────────────────────────────────

class _FakeCur:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, handler, writes):
        self._handler = handler
        self._writes = writes

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        if "INSERT INTO playoff_odds" in sql:
            self._writes.append(params)
        return _FakeCur(self._handler(sql, params))


def _install(monkeypatch, handler, writes):
    monkeypatch.setattr(H, "_TABLE_READY", True)         # skip weekly CREATE TABLE
    monkeypatch.setattr(H, "_DAILY_TABLE_READY", True)   # skip daily CREATE TABLE
    monkeypatch.setattr(H, "get_conn", lambda: _FakeConn(handler, writes))


def test_no_movement_before_week_one(monkeypatch):
    writes = []
    _install(monkeypatch, lambda sql, p: [], writes)
    assert H.record_and_movement("L", 2026, 0, [{"roster_id": "1", "playoff_pct": 50}]) == {}


def test_movement_vs_prior_week(monkeypatch):
    writes = []

    # Prior week: team 1 led, team 2 second. This week team 2 overtakes.
    def handler(sql, params):
        if "MAX(week)" in sql:
            return [{"w": 4}]
        if "SELECT roster_id" in sql:
            return [
                {"roster_id": 1, "playoff_probability": 80.0, "avg_final_wins": 9.0},
                {"roster_id": 2, "playoff_probability": 60.0, "avg_final_wins": 8.0},
            ]
        return []
    _install(monkeypatch, handler, writes)

    odds = [
        {"roster_id": 1, "playoff_pct": 55.0, "avg_final_wins": 8.0},
        {"roster_id": 2, "playoff_pct": 85.0, "avg_final_wins": 9.0},
    ]
    mv = H.record_and_movement("L", 2026, 5, odds, write=True)
    # prev ranks: 1->1, 2->2 ; cur ranks: 2->1, 1->2
    assert mv == {"1": -1, "2": 1}
    assert len(writes) == 2   # both teams snapshotted this week


def test_get_series_returns_trend_and_delta(monkeypatch):
    writes = []

    def handler(sql, params):
        if "SELECT week, playoff_probability" in sql:
            return [{"week": 6, "playoff_probability": 40.0},
                    {"week": 7, "playoff_probability": 52.0}]
        return []
    _install(monkeypatch, handler, writes)

    out = H.get_series("L", 2026, 3)
    assert out["series"] == [{"week": 6, "pct": 40.0}, {"week": 7, "pct": 52.0}]
    assert out["current"] == 52.0
    assert out["delta"] == 12.0


def test_write_skipped_on_cache_hit(monkeypatch):
    writes = []

    def handler(sql, params):
        if "MAX(week)" in sql:
            return [{"w": None}]     # no prior snapshot
        return []
    _install(monkeypatch, handler, writes)

    H.record_and_movement("L", 2026, 5,
                          [{"roster_id": 1, "playoff_pct": 50.0}], write=False)
    assert writes == []   # cache hit → no write


# ── record_daily_and_movement (faked DB) ─────────────────────────────────────

def test_daily_no_movement_without_prior_snapshot(monkeypatch):
    writes = []

    def handler(sql, params):
        if "MAX(snap_date)" in sql:
            return [{"d": None}]     # nothing recorded on an earlier day yet
        return []
    _install(monkeypatch, handler, writes)

    mv = H.record_daily_and_movement("L", 2026, [{"roster_id": 1, "playoff_pct": 50.0}])
    assert mv == {}
    assert len(writes) == 1   # today's snapshot still written


def test_daily_movement_is_probability_delta(monkeypatch):
    writes = []

    # Yesterday: team 1 at 50%, team 2 at 60%.
    def handler(sql, params):
        if "MAX(snap_date)" in sql:
            return [{"d": "2026-08-06"}]
        if "SELECT roster_id, playoff_probability" in sql:
            return [
                {"roster_id": 1, "playoff_probability": 50.0},
                {"roster_id": 2, "playoff_probability": 60.0},
            ]
        return []
    _install(monkeypatch, handler, writes)

    odds = [
        {"roster_id": 1, "playoff_pct": 55.0},   # +5.0 (e.g. after a trade)
        {"roster_id": 2, "playoff_pct": 52.0},   # -8.0
    ]
    mv = H.record_daily_and_movement("L", 2026, odds, write=True)
    assert mv == {"1": 5.0, "2": -8.0}


def test_daily_write_skipped_on_cache_hit(monkeypatch):
    writes = []

    def handler(sql, params):
        if "MAX(snap_date)" in sql:
            return [{"d": None}]
        return []
    _install(monkeypatch, handler, writes)

    H.record_daily_and_movement("L", 2026,
                                [{"roster_id": 1, "playoff_pct": 50.0}], write=False)
    assert writes == []   # cache hit → no write


# ── Title probability persistence (claims audit fix, 2026-12-28) ─────

def test_weekly_snapshot_records_title_probability(monkeypatch):
    writes = []

    def handler(sql, params):
        if "MAX(week)" in sql:
            return [{"w": None}]
        return []
    _install(monkeypatch, handler, writes)

    H.record_and_movement(
        "L", 2026, 5,
        [{"roster_id": 1, "playoff_pct": 80.0, "title_pct": 12.5}],
        write=True)
    assert len(writes) == 1
    assert writes[0][-1] == 12.5  # title_pct lands in title_probability


class _UpdateCur:
    rowcount = 1

    def fetchone(self):
        return None

    def fetchall(self):
        return []


class _UpdateConn:
    def __init__(self, statements):
        self._statements = statements

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self._statements.append((sql, params))
        return _UpdateCur()


def test_daily_title_backfill_updates_existing_rows_only(monkeypatch):
    statements = []
    monkeypatch.setattr(H, "_DAILY_TABLE_READY", True)
    monkeypatch.setattr(H, "get_conn", lambda: _UpdateConn(statements))

    n = H.record_daily_title_probabilities(
        "L", 2026,
        [{"roster_id": 1, "title_pct": 12.5},
         {"roster_id": 2, "title_pct": None},   # not shown -> skipped
         {"roster_id": 3, "title_pct": 3.0}])
    assert n == 2
    assert len(statements) == 2
    for sql, params in statements:
        assert sql.strip().upper().startswith("UPDATE PLAYOFF_ODDS_DAILY")
        assert "INSERT" not in sql.upper()
    assert statements[0][1][0] == 12.5
    assert statements[1][1][0] == 3.0


def test_daily_title_backfill_noop_without_titles(monkeypatch):
    def _boom():
        raise AssertionError("DB must not be touched")
    monkeypatch.setattr(H, "get_conn", _boom)
    assert H.record_daily_title_probabilities(
        "L", 2026, [{"roster_id": 1, "playoff_pct": 50.0}]) == 0
