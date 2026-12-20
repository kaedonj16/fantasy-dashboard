"""Tests for the players-index DB snapshot: merge, store, and web read path.

The daily cron merges the full Sleeper payload into the curated players
index and publishes it to ``players_index_snapshot``; the web app reads
the snapshot first and falls back to the committed
``cache/players_index.json`` only when the snapshot is missing or >4 days
old. No live database: all DB access goes through a faked get_conn, and
psycopg's Json adapter is stubbed when the driver is absent (the CI lint
shard installs neither pandas nor psycopg).
"""
import pytest

from contextlib import contextmanager
from datetime import date, timedelta
from types import ModuleType
import sys

from dashboard_services import players_index_store as store
from data_building.updates import update_players


# ---------------------------------------------------------------------------
# Fixtures / fakes (mirrors tests/test_external_market_store.py)
# ---------------------------------------------------------------------------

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
    store._TABLES_READY = False
    yield
    store._TABLES_READY = False


class _FakeConn:
    """Minimal stand-in for a psycopg connection."""

    def __init__(self, fetchone_result=None):
        self.writes = []
        self._fetchone_result = fetchone_result

    def execute(self, sql, args=()):
        self.writes.append((sql, args))
        return self

    def fetchone(self):
        return self._fetchone_result

    def commit(self):
        pass


def _patch_conn(monkeypatch, conn):
    @contextmanager
    def fake_get_conn(*a, **k):
        yield conn

    monkeypatch.setattr("dashboard_services.db.get_conn", fake_get_conn)


# ---------------------------------------------------------------------------
# Merge: curated fields preserved, new players added, junk skipped
# ---------------------------------------------------------------------------

_BYES = {"SEA": 8, "ARI": 8, "NYG": 14}


def _existing():
    return {
        # Curated entry: Sleeper disagrees on pos taxonomy AND espn_id.
        "9488": {
            "name": "Jaxon Smith-Njigba",
            "team": "SEA",
            "tankId": "4430878",
            "byeWeek": 8,
            "pos": "WR",
            "bDay": "2/14/2002",
            "espnID": "4430878",
            "espnHeadshot": "https://a.espncdn.com/i/headshots/nfl/players/full/4430878.png",
            "exp": 4,
            "draft_year": 2023,
        },
        # Lineman whose committed pos (OT) Sleeper only knows as OL.
        "1001": {
            "name": "Curated Tackle",
            "team": "NYG",
            "tankId": "111",
            "byeWeek": 14,
            "pos": "OT",
            "bDay": "1/2/2000",
            "espnID": "111",
            "draft_year": 2022,
        },
    }


def _sleeper():
    return {
        "9488": {
            "full_name": "Jaxon Smith-Njigba",
            "team": "SEA",
            "position": "WR",
            "birth_date": "2002-02-14",
            "espn_id": 999999,  # disagrees with the committed espnID
            "injury_status": "Questionable",
        },
        "1001": {
            "full_name": "Curated Tackle",
            "team": "NYG",
            "position": "OL",  # coarser taxonomy than the committed OT
            "birth_date": "2000-01-02",
            "espn_id": 222,
            "injury_status": None,
        },
        # Genuinely new player (the 2026-12-20 Harrison Wallace III case).
        "13670": {
            "full_name": "Harrison Wallace III",
            "team": "ARI",
            "position": "WR",
            "birth_date": "2003-04-23",
            "espn_id": None,
            "injury_status": None,
        },
        # Junk records: no full_name (first/last only), and a non-dict.
        "20001": {"first_name": "Coach", "last_name": "Shard",
                  "team": "ARI", "position": "WR"},
        "20002": "not-a-dict",
    }


def test_merge_preserves_curated_fields_verbatim():
    merged, counts = update_players.build_merged_players_index(
        _existing(), _sleeper(), bye_by_team=_BYES
    )
    jsn = merged["9488"]
    assert jsn["espnID"] == "4430878"  # NOT Sleeper's 999999
    assert jsn["tankId"] == "4430878"
    assert jsn["draft_year"] == 2023
    assert jsn["espnHeadshot"].endswith("4430878.png")
    assert jsn["bDay"] == "2/14/2002"
    assert jsn["exp"] == 4
    tackle = merged["1001"]
    assert tackle["pos"] == "OT"  # committed taxonomy wins over Sleeper OL
    assert tackle["espnID"] == "111"
    assert counts["existing"] == 2


def test_merge_restamps_team_owned_fields():
    merged, _ = update_players.build_merged_players_index(
        _existing(), _sleeper(), bye_by_team=_BYES
    )
    # injury_status is owned by the refresh and follows the live payload.
    assert merged["9488"]["injury_status"] == "Questionable"
    assert merged["1001"]["injury_status"] == ""


def test_merge_adds_new_players_identity_only():
    merged, counts = update_players.build_merged_players_index(
        _existing(), _sleeper(), bye_by_team=_BYES
    )
    wallace = merged["13670"]
    assert wallace["name"] == "Harrison Wallace III"
    assert wallace["team"] == "ARI"
    assert wallace["pos"] == "WR"
    assert wallace["bDay"] == "4/23/2003"  # Sleeper ISO -> committed M/D/YYYY
    assert wallace["byeWeek"] == 8
    # No espn_id at Sleeper -> no fabricated provider ids, no curated fields.
    assert "espnID" not in wallace
    assert "tankId" not in wallace
    assert "draft_year" not in wallace
    assert "espnHeadshot" not in wallace
    assert counts["added"] == 1
    assert counts["total"] == 3


def test_merge_skips_junk_sleeper_records():
    merged, counts = update_players.build_merged_players_index(
        _existing(), _sleeper(), bye_by_team=_BYES
    )
    assert "20001" not in merged
    assert "20002" not in merged
    assert counts["skipped"] == 2


def test_merge_does_not_mutate_the_existing_index():
    existing = _existing()
    update_players.build_merged_players_index(
        existing, _sleeper(), bye_by_team=_BYES
    )
    assert "injury_status" not in existing["9488"]


# ---------------------------------------------------------------------------
# Store: save / load roundtrip + staleness
# ---------------------------------------------------------------------------

def test_save_and_load_roundtrip(monkeypatch, reset_tables_ready,
                                 stub_json_adapter):
    payload = {"9488": {"name": "Jaxon Smith-Njigba"}}
    conn = _FakeConn(fetchone_result=(date.today(), payload))
    _patch_conn(monkeypatch, conn)

    assert store.save_players_index_snapshot(payload) is True
    inserts = [w for w in conn.writes if "INSERT" in w[0]]
    assert len(inserts) == 1
    assert inserts[0][1][0] == store.SNAPSHOT_KEY
    assert store.load_players_index_snapshot() == payload


def test_save_refuses_empty_index(monkeypatch, reset_tables_ready):
    _patch_conn(monkeypatch, _FakeConn())
    assert store.save_players_index_snapshot({}) is False
    assert store.save_players_index_snapshot(None) is False


def test_load_missing_snapshot_returns_none(monkeypatch, reset_tables_ready):
    _patch_conn(monkeypatch, _FakeConn(fetchone_result=None))
    assert store.load_players_index_snapshot() is None


def test_load_stale_snapshot_returns_none_but_raw_load_keeps_it(
        monkeypatch, reset_tables_ready):
    payload = {"9488": {"name": "Jaxon Smith-Njigba"}}
    stale = date.today() - timedelta(days=store.MAX_SNAPSHOT_AGE_DAYS + 1)
    _patch_conn(monkeypatch, _FakeConn(fetchone_result=(stale, payload)))
    assert store.load_players_index_snapshot() is None
    # The daily merge base ignores age: yesterday's merge is still the
    # freshest curated set after missed days.
    assert store.load_players_index_snapshot(max_age_days=None) == payload


def test_load_db_error_returns_none(monkeypatch, reset_tables_ready):
    @contextmanager
    def boom(*a, **k):
        raise RuntimeError("db down")
        yield  # pragma: no cover

    monkeypatch.setattr("dashboard_services.db.get_conn", boom)
    assert store.load_players_index_snapshot() is None


# ---------------------------------------------------------------------------
# Publish: merge base preference + save wiring
# ---------------------------------------------------------------------------

def test_publish_prefers_db_snapshot_as_merge_base(monkeypatch, tmp_path):
    base = _existing()
    saved = {}

    monkeypatch.setattr(
        store, "load_players_index_snapshot",
        lambda max_age_days=store.MAX_SNAPSHOT_AGE_DAYS: base,
    )
    monkeypatch.setattr(
        store, "save_players_index_snapshot",
        lambda idx: saved.update(idx) or True,
    )
    monkeypatch.setattr(
        update_players, "_bye_by_team", lambda: dict(_BYES)
    )
    out_file = tmp_path / "players_index.json"
    monkeypatch.setattr(
        update_players, "path_players_index", lambda: str(out_file)
    )

    summary = update_players.publish_players_index_snapshot(
        sleeper_players=_sleeper()
    )
    assert summary["existing"] == 2
    assert summary["added"] == 1
    assert summary["total"] == 3
    assert summary["db_saved"] is True
    assert summary["file_written"] is True
    assert saved["13670"]["name"] == "Harrison Wallace III"
    assert out_file.exists()


# ---------------------------------------------------------------------------
# Web read path: DB first, file fallback, TTL memo
# ---------------------------------------------------------------------------

@pytest.fixture()
def data_cache_clean():
    from utils import data_cache

    # None is the never-checked sentinel; 0.0 is a real monotonic reading
    # on a young host, which would leave the memo looking fresh.
    data_cache._PLAYERS_INDEX_DB_CACHE["checked"] = None
    data_cache._PLAYERS_INDEX_DB_CACHE["data"] = None
    yield data_cache
    data_cache._PLAYERS_INDEX_DB_CACHE["checked"] = None
    data_cache._PLAYERS_INDEX_DB_CACHE["data"] = None


def test_read_path_prefers_db_snapshot(monkeypatch, data_cache_clean):
    dc = data_cache_clean
    db_index = {"1": {"name": "From DB"}}
    monkeypatch.setattr(
        store, "load_players_index_snapshot", lambda *a, **k: db_index
    )
    monkeypatch.setattr(
        dc, "read_json_cached", lambda path: {"2": {"name": "From File"}}
    )
    assert dc._load_players_index_base() is db_index


def test_read_path_falls_back_to_file_when_snapshot_missing(
        monkeypatch, data_cache_clean):
    dc = data_cache_clean
    file_index = {"2": {"name": "From File"}}
    monkeypatch.setattr(
        store, "load_players_index_snapshot", lambda *a, **k: None
    )
    monkeypatch.setattr(dc, "read_json_cached", lambda path: file_index)
    assert dc._load_players_index_base() is file_index


def test_read_path_falls_back_to_file_when_db_errors(
        monkeypatch, data_cache_clean):
    dc = data_cache_clean
    file_index = {"2": {"name": "From File"}}

    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(store, "load_players_index_snapshot", boom)
    monkeypatch.setattr(dc, "read_json_cached", lambda path: file_index)
    assert dc._load_players_index_base() is file_index


def test_read_path_checks_db_on_young_monotonic_clock(
        monkeypatch, data_cache_clean):
    # Regression (CI failure 2026-12-20): the memo's never-checked
    # sentinel was 0.0, but monotonic() is seconds since boot -- on the
    # fresh CI runner it read < TTL (300s) when these tests ran, so the
    # memo looked "just checked" and the DB snapshot was never consulted.
    # Locally the dev box's clock is hours old, so the tests passed.
    dc = data_cache_clean
    from pathlib import Path

    src = (Path(dc.__file__).read_text())
    assert '"checked": None' in src  # sentinel is None, never 0.0
    monkeypatch.setattr("time.monotonic", lambda: 120.0)
    db_index = {"1": {"name": "From DB"}}
    monkeypatch.setattr(
        store, "load_players_index_snapshot", lambda *a, **k: db_index
    )
    monkeypatch.setattr(
        dc, "read_json_cached", lambda path: {"2": {"name": "From File"}}
    )
    assert dc._load_players_index_base() is db_index


def test_read_path_memoizes_snapshot_within_ttl(monkeypatch, data_cache_clean):
    dc = data_cache_clean
    calls = []

    def load(*a, **k):
        calls.append(1)
        return {"1": {"name": "From DB"}}

    monkeypatch.setattr(store, "load_players_index_snapshot", load)
    monkeypatch.setattr(dc, "read_json_cached", lambda path: None)
    dc._load_players_index_base()
    dc._load_players_index_base()
    dc._load_players_index_base()
    assert len(calls) == 1  # one DB check per TTL window, not per call
