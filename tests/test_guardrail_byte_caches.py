"""Guardrail batch 1 (Dec 22, 2026): byte-bounded, observable caches.

Two caches that used to be count-only (or worse) get the same treatment:
an LRU bound by entry count AND total bytes, plus visibility in the
[memory] diagnostics snapshots, BEFORE their caps are raised.

1. League-players overlay + board-JSON caches (app): the overlay's old
   bound was a literal `if len > 12: clear()` -- the 13th league wiped
   the other 12 -- and the board cache pruned by a timestamp its string
   values do not carry. Caps raised here: overlay 12 -> 24 entries /
   32 MB, board 64 -> 96 entries / 64 MB, whichever bound binds first.
2. The parsed-JSON file cache (utils.data_cache): count 16 -> 32 with a
   64 MB total-file-bytes budget taken from the size already in each
   entry's (mtime_ns, size) signature.

Pass/fail frame (from the guardrail groundwork): a worker RSS
high-water > 1.6 GB sustained, or combined web RSS > 5.5 GB, is an
automatic rollback after deploy; these caches must plateau under their
byte budgets in [memory] snapshots (lp_overlay / lp_board_json labels).
"""

import sys
import types

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as appmod
import utils.data_cache as data_cache
from dashboard_services import memory_diagnostics


@pytest.fixture(autouse=True)
def _clean_lp_caches():
    appmod._LP_OVERLAY_CACHE.clear()
    appmod._LP_OVERLAY_BYTES.clear()
    appmod._LP_BOARD_JSON_CACHE.clear()
    yield
    appmod._LP_OVERLAY_CACHE.clear()
    appmod._LP_OVERLAY_BYTES.clear()
    appmod._LP_BOARD_JSON_CACHE.clear()


def _overlay_put(key, payload):
    with appmod._LP_OVERLAY_LOCK:
        appmod._lp_overlay_cache_put(key, payload)


def _payload(blob=0, players=3):
    return {"players": [{"id": str(i), "name": "x" * blob} for i in range(players)]}


# ── Overlay cache ────────────────────────────────────────────────────────────


def test_overlay_thirteenth_insert_does_not_clear():
    for i in range(13):
        _overlay_put(f"k{i}", _payload())
    assert len(appmod._LP_OVERLAY_CACHE) == 13
    assert "k0" in appmod._LP_OVERLAY_CACHE
    assert "k12" in appmod._LP_OVERLAY_CACHE


def test_overlay_count_cap_evicts_lru_only():
    for i in range(24):
        _overlay_put(f"k{i}", _payload())
    # A serve touches k0, making k1 the least recently used.
    with appmod._LP_OVERLAY_LOCK:
        appmod._LP_OVERLAY_CACHE.move_to_end("k0")
    _overlay_put("k24", _payload())
    assert len(appmod._LP_OVERLAY_CACHE) == 24
    assert "k0" in appmod._LP_OVERLAY_CACHE
    assert "k1" not in appmod._LP_OVERLAY_CACHE
    assert "k24" in appmod._LP_OVERLAY_CACHE


def test_overlay_byte_budget_binds_before_count(monkeypatch):
    monkeypatch.setattr(appmod, "_LP_OVERLAY_CACHE_MAX_BYTES", 3000)
    # Each payload serializes to ~2.1 KB: two entries break the budget
    # long before the 24-entry count cap is in sight.
    for i in range(3):
        _overlay_put(f"big{i}", _payload(blob=2000, players=1))
    assert len(appmod._LP_OVERLAY_CACHE) == 1
    assert "big2" in appmod._LP_OVERLAY_CACHE
    assert sum(appmod._LP_OVERLAY_BYTES.values()) <= 3000


# ── Board JSON cache ─────────────────────────────────────────────────────────


def test_board_count_cap_evicts_lru_only():
    for i in range(96):
        appmod._lp_board_json_cache_put(f"b{i}", "x" * 10)
    assert appmod._lp_board_json_cache_get("b0") == "x" * 10  # touch: b1 now LRU
    appmod._lp_board_json_cache_put("b96", "x" * 10)
    assert len(appmod._LP_BOARD_JSON_CACHE) == 96
    assert "b0" in appmod._LP_BOARD_JSON_CACHE
    assert "b1" not in appmod._LP_BOARD_JSON_CACHE
    assert "b96" in appmod._LP_BOARD_JSON_CACHE


def test_board_byte_budget_binds_before_count(monkeypatch):
    monkeypatch.setattr(appmod, "_LP_BOARD_JSON_CACHE_MAX_BYTES", 1000)
    for i in range(3):
        appmod._lp_board_json_cache_put(f"big{i}", "x" * 600)
    assert len(appmod._LP_BOARD_JSON_CACHE) == 1
    assert "big2" in appmod._LP_BOARD_JSON_CACHE


# ── Diagnostics visibility ───────────────────────────────────────────────────


def test_lp_stores_appear_in_memory_diagnostics(monkeypatch):
    fake_app = types.ModuleType("app")
    fake_app._LP_OVERLAY_CACHE = {"k": {"key": "k", "payload": {"players": []}}}
    fake_app._LP_BOARD_JSON_CACHE = {"b": "x" * 100}
    monkeypatch.setitem(sys.modules, "app", fake_app)
    counts = memory_diagnostics.cache_entry_counts()
    assert counts["lp_overlay"] == 1
    assert counts["lp_board_json"] == 1
    sizes = memory_diagnostics.cache_entry_sizes()
    assert sizes["lp_board_json"] is not None and sizes["lp_board_json"] >= 100
    assert "lp_overlay" in sizes


# ── Parsed-JSON file cache ───────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _clean_json_cache():
    with data_cache._JSON_CACHE_LOCK:
        data_cache._JSON_CACHE.clear()
    yield
    with data_cache._JSON_CACHE_LOCK:
        data_cache._JSON_CACHE.clear()


def _write_json(tmp_path, name, fill):
    path = tmp_path / name
    path.write_text('{"v": "' + "x" * fill + '"}', encoding="utf-8")
    return str(path)


def test_json_cache_byte_budget_evicts_lru_under_count_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(data_cache, "_JSON_CACHE_MAX", 32)
    monkeypatch.setattr(data_cache, "_JSON_CACHE_MAX_BYTES", 3000)
    paths = [_write_json(tmp_path, f"f{i}.json", 1500) for i in range(3)]
    for p in paths:
        data_cache.read_json_cached(p)
    # ~1.5 KB per file: the byte budget leaves exactly one resident even
    # though the count cap would allow all three.
    assert len(data_cache._JSON_CACHE) == 1
    assert paths[2] in data_cache._JSON_CACHE
    total = sum(entry[0][1] for entry in data_cache._JSON_CACHE.values())
    assert total <= 3000


def test_json_cache_small_working_set_uses_higher_count(tmp_path):
    paths = [_write_json(tmp_path, f"s{i}.json", 10) for i in range(20)]
    for p in paths:
        data_cache.read_json_cached(p)
    # The old count cap was 16; a small-file working set now stays whole.
    assert len(data_cache._JSON_CACHE) == 20


def test_json_cache_single_oversized_file_still_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(data_cache, "_JSON_CACHE_MAX_BYTES", 1000)
    path = _write_json(tmp_path, "big.json", 5000)
    assert data_cache.read_json_cached(path)["v"] == "x" * 5000
    assert len(data_cache._JSON_CACHE) == 1
    assert data_cache.read_json_cached(path)["v"] == "x" * 5000


def test_json_cache_signature_invalidation_still_works(tmp_path):
    path = _write_json(tmp_path, "chg.json", 10)
    assert data_cache.read_json_cached(path)["v"] == "x" * 10
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('{"v": "changed", "extra": true}')
    assert data_cache.read_json_cached(path)["v"] == "changed"
