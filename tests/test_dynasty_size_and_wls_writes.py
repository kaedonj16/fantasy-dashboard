"""Dynasty size columns + WLS write-path regressions (2026-11-30).

Two production failures pinned here:

1. Raw value_8 / value_14 (and SF equivalents) were NULL for almost every
   player. The model table carries a size value per player, but
   update_player_values_with_rankings rebuilt plain dicts without the size
   keys, and save_daily_values_to_db's upsert then wrote those missing
   keys back as NULL over the raw size columns for every player it saved.
   Size 12 only LOOKED fine because serving COALESCEs in
   calibrated_value_12; sizes 8/14 have no calibrated track.

2. The WLS calibration step (wls_dynasty_10team) died on the shared pool's
   60s statement_timeout, so calibrated_value_1qb / calibrated SF never
   landed and served values equalled raw model values at the top of both
   boards. The calibration module now runs its DB work through _wls_conn
   (SET LOCAL statement_timeout, transaction-scoped) and writes in
   _WRITE_BATCH-row transactions.
"""
from contextlib import contextmanager

import pytest

pytest.importorskip("pandas")  # update_player_values imports pandas at load
pytest.importorskip("numpy")  # trade_value_model imports numpy at load
pytest.importorskip("flask")  # utils.utils chain needs flask
pytest.importorskip("bs4")  # utils.utils also imports BeautifulSoup


# ── Fakes mirroring the real psycopg3 API (cursor() context manager) ────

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
        for params in seq:
            self._conn.statements.append((sql, params))

    def fetchall(self):
        return self._conn.fetchall_result

    def fetchone(self):
        return self._conn.fetchone_result


class _FakeConn:
    def __init__(self, fetchall_result=None, fetchone_result=None):
        self.statements = []
        self.fetchall_result = fetchall_result or []
        self.fetchone_result = fetchone_result
        self.autocommit = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        return self

    def fetchall(self):
        return self.fetchall_result

    def fetchone(self):
        return self.fetchone_result

    def commit(self):
        pass

    def rollback(self):
        pass


# ── 1. Size fallback at the save boundary ───────────────────────────────

def test_size_or_fallback_prefers_model_size_value():
    from data_building.update_player_values_with_rankings import _size_or_fallback
    row = {"value_8": 812.34, "value": 900.0}
    assert _size_or_fallback(row, "value_8", row["value"]) == 812.34


def test_size_or_fallback_missing_entry_uses_headline():
    # Player with a headline value but no size-feed entry still gets a size
    # value: the documented ratio-1.0 fallback (headline itself).
    from data_building.update_player_values_with_rankings import _size_or_fallback
    assert _size_or_fallback({"value": 500.0}, "value_14", 500.0) == 500.0
    assert _size_or_fallback({"value_8": None}, "value_8", 500.0) == 500.0
    assert _size_or_fallback({"value_8": float("nan")}, "value_8", 500.0) == 500.0


# ── 2. save_daily_values_to_db carries + protects size columns ──────────

def test_save_writes_sizes_and_upsert_never_nulls_them(monkeypatch):
    import dashboard_services.db as db_mod
    from data_building.save_player_values import save_daily_values_to_db

    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://user:pass@db.example.com:5432/brfantasy")
    fake = _FakeConn()

    @contextmanager
    def fake_get_conn(*args, **kwargs):
        yield fake

    monkeypatch.setattr(db_mod, "get_conn", fake_get_conn)

    rows = [
        {"id": "111", "value": 900.0, "sf_value": 950.0, "position": "RB",
         "value_8": 800.0, "value_12": 1000.0, "value_14": 1100.0,
         "sf_value_8": 850.0, "sf_value_12": 1050.0, "sf_value_14": 1150.0},
        # No size keys at all: the upsert must not null existing DB sizes.
        {"id": "222", "value": 100.0, "sf_value": 120.0, "position": "WR"},
    ]
    saved = save_daily_values_to_db(rows)
    assert saved == 2

    inserts = [s for s, _ in fake.statements if "INSERT INTO player_values" in s]
    assert len(inserts) == 2
    sql = inserts[0]
    # Every size column is protected by COALESCE on conflict.
    for col in ("value_8", "value_12", "value_14",
                "sf_value_8", "sf_value_12", "sf_value_14"):
        assert f"{col} = COALESCE(EXCLUDED.{col}, player_values.{col})" in sql

    # The row that HAS size values passes them through as parameters.
    params_with_sizes = [
        p for _, p in fake.statements
        if p and 800.0 in p and 1150.0 in p
    ]
    assert params_with_sizes, "size values were not written for the sized row"


# ── 3. Serving returns the size values ──────────────────────────────────

def test_load_current_values_returns_size_values(monkeypatch):
    import dashboard_services.player_value_history as pvh

    db_row = {
        "id": "111", "value": 900.0, "sf_value": 950.0,
        "model_value": 900.0, "model_sf_value": 950.0,
        "value_8": 800.0, "value_12": 1000.0, "value_14": 1100.0,
        "sf_value_8": 850.0, "sf_value_12": 1050.0, "sf_value_14": 1150.0,
        "calibration_source": None, "calibration_weight": None,
        "position": "RB", "pos_rank": 1, "pos_rank_label": "RB1",
        "sf_pos_rank": 1, "sf_pos_rank_label": "RB1",
        "age": 24, "team": "DET", "years_exp": 3,
        "last_updated": None, "rank_change_7d": None,
        "pos_rank_change_7d": None, "sf_rank_change_7d": None,
        "sf_pos_rank_change_7d": None,
        "redraft_value_1qb": None, "redraft_value_sf": None,
    }
    fake = _FakeConn(fetchall_result=[db_row])

    @contextmanager
    def fake_get_conn(*args, **kwargs):
        yield fake

    monkeypatch.setattr(pvh, "get_conn", fake_get_conn)
    import utils.utils as uu
    monkeypatch.setattr(
        uu, "load_players_index",
        lambda: {"111": {"name": "Test Runner", "team": "DET", "age": 24}})
    pvh.clear_current_values_cache()

    out = pvh.load_current_values_from_db()
    assert len(out) == 1
    asset = out[0]
    assert asset["value_8"] == 800.0
    assert asset["value_14"] == 1100.0
    assert asset["sf_value_8"] == 850.0
    assert asset["sf_value_14"] == 1150.0
    pvh.clear_current_values_cache()


# ── 4. WLS connections carry the batch statement timeout ────────────────

def test_wls_conn_sets_local_statement_timeout(monkeypatch):
    import data_building.trade_intel.trade_value_model as tvm

    fake = _FakeConn()

    @contextmanager
    def fake_get_conn(*args, **kwargs):
        yield fake

    monkeypatch.setattr(tvm, "get_conn", fake_get_conn)
    with tvm._wls_conn() as conn:
        assert conn is fake
    sqls = [s for s, _ in fake.statements]
    assert any(
        s.startswith("SET LOCAL statement_timeout")
        and str(tvm._WLS_STATEMENT_TIMEOUT_MS) in s
        for s in sqls
    ), f"timeout not set; statements: {sqls}"


def test_write_calibrated_chunks_transactions(monkeypatch):
    import data_building.trade_intel.trade_value_model as tvm

    conns = []

    @contextmanager
    def fake_get_conn(*args, **kwargs):
        fake = _FakeConn(fetchall_result=[])
        conns.append(fake)
        yield fake

    monkeypatch.setattr(tvm, "get_conn", fake_get_conn)
    monkeypatch.setattr(tvm, "_WRITE_BATCH", 2)

    rows = [
        {"player_id": str(i), "calibrated_value_1qb": 100.0 + i,
         "calibrated_value_sf": 110.0 + i, "calibration_weight": 0.5,
         "calibration_source": "wls", "calibration_backing": 3.0,
         "calibration_backing_sf": 2.0}
        for i in range(5)
    ]
    written = tvm._write_calibrated(rows, league_size=10)
    assert written == 5
    # 5 rows at batch size 2 -> 3 separate connections/transactions.
    assert len(conns) == 3
    updates = [
        s for c in conns for s, _ in c.statements
        if "UPDATE player_values" in s
    ]
    assert len(updates) == 5
    # Both calibrated tracks are written (1QB + SF columns together).
    assert all("calibrated_value_1qb" in s and "calibrated_value_sf" in s
               for s in updates)
    # Every write transaction first raised its statement timeout.
    for c in conns:
        assert any(s.startswith("SET LOCAL statement_timeout")
                   for s, _ in c.statements)
