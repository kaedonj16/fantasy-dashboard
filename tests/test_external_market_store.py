"""Unit tests for dashboard_services.external_market_store (no live database).

The store publishes the daily cron's fresh FantasyCalc / DynastyProcess
scrape to the DB so the web app's market-presence filter stops reading the
months-stale CSVs committed to the repo. All DB access goes through a faked
get_conn; psycopg is only needed for the Json adapter on the save path, so
skip when the driver is absent (the CI lint shard installs neither pandas
nor psycopg).
"""
import pytest

from contextlib import contextmanager
from datetime import date, timedelta
from types import ModuleType
import sys

from dashboard_services import external_market_store as ems


@pytest.fixture()
def stub_json_adapter(monkeypatch):
    """Stand-in for psycopg.types.json.Json when the driver is absent."""
    class _FakeJson:
        def __init__(self, obj):
            self.obj = obj

    for name in ("psycopg", "psycopg.types", "psycopg.types.json"):
        mod = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["psycopg.types.json"].Json = _FakeJson
    sys.modules["psycopg"].types = sys.modules["psycopg.types"]
    sys.modules["psycopg.types"].json = sys.modules["psycopg.types.json"]
    return _FakeJson


@pytest.fixture()
def reset_tables_ready():
    ems._TABLES_READY = False
    yield
    ems._TABLES_READY = False


class _FakeConn:
    """Minimal stand-in for a psycopg connection."""

    def __init__(self, fetchall_result=None):
        self.writes = []
        self._fetchall_result = fetchall_result or []

    def execute(self, sql, args=()):
        self.writes.append((sql, args))
        return self

    def fetchall(self):
        return self._fetchall_result

    def commit(self):
        pass


def _patch_conn(monkeypatch, conn):
    @contextmanager
    def fake_get_conn(*a, **k):
        yield conn

    monkeypatch.setattr("dashboard_services.db.get_conn", fake_get_conn)


def _fc_rows():
    return [
        {"sleeper_id": "13296", "name": "Caleb Douglas", "value": 1596,
         "overall_rank": 121},
        {"sleeper_id": "99999", "name": "Deep Fringe", "value": 95},
        {"name": "No Id", "value": 5000},
    ]


def _dp_rows():
    return [
        {"player": "Caleb Douglas", "value_1qb": "743", "value_2qb": "567"},
        {"player": "Deep Fringe", "value_1qb": "3", "value_2qb": "2"},
    ]


def test_save_upserts_slim_rows_per_source(monkeypatch, reset_tables_ready,
                                           stub_json_adapter):
    conn = _FakeConn()
    _patch_conn(monkeypatch, conn)

    result = ems.save_external_market_snapshot(_fc_rows(), _dp_rows())
    assert result == {"fantasycalc": True, "dynastyprocess": True}

    upserts = [w for w in conn.writes
               if "INSERT INTO external_market_values" in w[0]]
    assert len(upserts) == 2
    by_source = {args[0]: args for _sql, args in upserts}
    fc_args = by_source["fantasycalc"]
    assert fc_args[1] == date.today()
    # Slimmed: only the fields the presence filter reads, id-less rows dropped.
    assert fc_args[2].obj == [
        {"sleeper_id": "13296", "value": 1596},
        {"sleeper_id": "99999", "value": 95},
    ]
    dp_args = by_source["dynastyprocess"]
    assert dp_args[2].obj == [
        {"player": "Caleb Douglas", "value_1qb": "743", "value_2qb": "567"},
        {"player": "Deep Fringe", "value_1qb": "3", "value_2qb": "2"},
    ]


def test_save_refuses_empty_rows(monkeypatch, reset_tables_ready):
    conn = _FakeConn()
    _patch_conn(monkeypatch, conn)

    result = ems.save_external_market_snapshot([], [])
    assert result == {"fantasycalc": False, "dynastyprocess": False}
    assert conn.writes == []


def test_save_never_raises_when_db_down(monkeypatch, reset_tables_ready):
    @contextmanager
    def boom(*a, **k):
        raise RuntimeError("db unreachable")
        yield  # pragma: no cover

    monkeypatch.setattr("dashboard_services.db.get_conn", boom)
    result = ems.save_external_market_snapshot(_fc_rows(), _dp_rows())
    assert result == {"fantasycalc": False, "dynastyprocess": False}


def test_load_returns_fresh_sources(monkeypatch, reset_tables_ready):
    today = date.today()
    conn = _FakeConn(fetchall_result=[
        ("fantasycalc", today, [{"sleeper_id": "13296", "value": 1596}]),
        ("dynastyprocess", today - timedelta(days=2),
         [{"player": "Caleb Douglas", "value_1qb": "743"}]),
    ])
    _patch_conn(monkeypatch, conn)

    snap = ems.load_external_market_snapshot()
    assert snap["fantasycalc"] == [{"sleeper_id": "13296", "value": 1596}]
    assert snap["dynastyprocess"] == [
        {"player": "Caleb Douglas", "value_1qb": "743"}]


def test_load_drops_stale_source_only(monkeypatch, reset_tables_ready):
    today = date.today()
    conn = _FakeConn(fetchall_result=[
        ("fantasycalc", today, [{"sleeper_id": "13296", "value": 1596}]),
        ("dynastyprocess", today - timedelta(days=30),
         [{"player": "Caleb Douglas", "value_1qb": "743"}]),
    ])
    _patch_conn(monkeypatch, conn)

    snap = ems.load_external_market_snapshot()
    assert "fantasycalc" in snap
    assert "dynastyprocess" not in snap


def test_load_returns_empty_when_db_down(monkeypatch, reset_tables_ready):
    @contextmanager
    def boom(*a, **k):
        raise RuntimeError("db unreachable")
        yield  # pragma: no cover

    monkeypatch.setattr("dashboard_services.db.get_conn", boom)
    assert ems.load_external_market_snapshot() == {}


def test_init_tables_runs_once(monkeypatch, reset_tables_ready):
    conn = _FakeConn()
    _patch_conn(monkeypatch, conn)

    ems.init_external_market_tables()
    ems.init_external_market_tables()
    creates = [w for w in conn.writes if "CREATE TABLE IF NOT EXISTS" in w[0]]
    assert len(creates) == 1


def test_web_filter_prefers_snapshot_and_cron_publishes():
    """Wiring pins: app.py reads rows through the snapshot-first helper and
    the daily build publishes the scrape it just ran."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    app_src = (root / "app.py").read_text(encoding="utf-8")
    assert "def _external_market_rows():" in app_src
    assert "load_external_market_snapshot" in app_src
    assert "_fc_rows, _dp_rows = _external_market_rows()" in app_src

    build_src = (root / "data_building" / "build_daily_value_table.py").read_text(
        encoding="utf-8")
    scrape_at = build_src.index("scrape_all_vendor_values()")
    save_at = build_src.index("save_external_market_snapshot(")
    assert scrape_at < save_at
