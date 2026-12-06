"""Web memory bounds (2026-11-30): the per-worker stores behind the
recurring OOM restarts must stay capped under churn.

The stores covered here were TTL-checked on read but never evicted, so
every distinct key a visitor produced stayed resident for the life of the
worker: boxscore payloads per (game, team, focused player), Wrapped
season sweeps per league, live week-stats memos per (season, week),
play-by-play DataFrames per season, and market projection tables per
(season, week, context). These tests pin the entry caps and the
expired-entry sweeps, plus the memory-diagnostics counts the periodic
[memory] snapshot reports.
"""
import sys
import types

import pytest

pytest.importorskip("pandas")

from dashboard_services import matchups, memory_diagnostics
from dashboard_services.market_intelligence import repository as market_repo
from dashboard_services.pages import history_page
from utils import players as players_mod
from utils import rb_usage


@pytest.fixture(autouse=True)
def _clean_stores():
    players_mod._BOX_PAYLOAD_CACHE.clear()
    matchups._sleeper_live_stats_memo.clear()
    market_repo._TABLE_CACHE.clear()
    history_page._WRAPPED_PLAYER_CACHE.clear()
    history_page._WRAPPED_ROSTER_WEEK_CACHE.clear()
    with rb_usage._PBP_LOCK:
        rb_usage._PBP_CACHE.clear()
    yield
    players_mod._BOX_PAYLOAD_CACHE.clear()
    matchups._sleeper_live_stats_memo.clear()
    market_repo._TABLE_CACHE.clear()
    history_page._WRAPPED_PLAYER_CACHE.clear()
    history_page._WRAPPED_ROSTER_WEEK_CACHE.clear()
    with rb_usage._PBP_LOCK:
        rb_usage._PBP_CACHE.clear()


def test_box_payload_cache_prunes_oldest_beyond_cap():
    cap = players_mod._BOX_PAYLOAD_CACHE_MAX
    for i in range(cap + 25):
        players_mod._BOX_PAYLOAD_CACHE[(f"g{i}", "KC", "", "reg")] = (
            float(i),
            {"i": i},
        )
    players_mod._prune_box_payload_cache()
    assert len(players_mod._BOX_PAYLOAD_CACHE) == cap
    # Oldest stores evicted first; the freshest survive.
    assert ("g0", "KC", "", "reg") not in players_mod._BOX_PAYLOAD_CACHE
    assert (f"g{cap + 24}", "KC", "", "reg") in players_mod._BOX_PAYLOAD_CACHE


def test_live_stats_memo_sweeps_expired_and_caps():
    now = 10_000.0
    matchups._sleeper_live_stats_memo[(2020, 1)] = (
        now - matchups._SLEEPER_LIVE_STATS_TTL - 1.0,
        {"old": {}},
    )
    matchups._memo_live_stats((2026, 1), now, {"a": {}})
    # The already-expired week is swept on store, not left resident.
    assert (2020, 1) not in matchups._sleeper_live_stats_memo

    cap = matchups._SLEEPER_LIVE_STATS_MEMO_MAX
    for w in range(2, 2 + cap + 4):
        matchups._memo_live_stats((2026, w), now + w, {"x": {}})
    assert len(matchups._sleeper_live_stats_memo) == cap
    # Oldest weeks evicted first.
    assert (2026, 1) not in matchups._sleeper_live_stats_memo
    assert (2026, 2 + cap + 3) in matchups._sleeper_live_stats_memo


def test_pbp_cache_evicts_oldest_seasons_beyond_cap():
    with rb_usage._PBP_LOCK:
        for i, season in enumerate([2022, 2023, 2024, 2025]):
            rb_usage._PBP_CACHE[season] = (float(i), object())
        rb_usage._evict_pbp_cache()
        # Only the most recently stored _PBP_CACHE_MAX seasons survive.
        assert sorted(rb_usage._PBP_CACHE) == [2024, 2025]


def test_wrapped_caches_stay_capped_under_churn():
    cap = history_page._WRAPPED_CACHE_MAX
    for i in range(cap + 6):
        key = ("sleeper", f"L{i}", "2026")
        history_page._wrapped_cache_put(
            history_page._WRAPPED_ROSTER_WEEK_CACHE, key, {("1", 1): {"p": 1.0}}
        )
        history_page._wrapped_cache_put(
            history_page._WRAPPED_PLAYER_CACHE, key, {"mvp": i}
        )
    assert len(history_page._WRAPPED_ROSTER_WEEK_CACHE) == cap
    assert len(history_page._WRAPPED_PLAYER_CACHE) == cap
    assert ("sleeper", "L0", "2026") not in history_page._WRAPPED_ROSTER_WEEK_CACHE
    assert ("sleeper", "L0", "2026") not in history_page._WRAPPED_PLAYER_CACHE
    # Re-putting a live key updates in place without evicting another entry.
    newest = ("sleeper", f"L{cap + 5}", "2026")
    history_page._wrapped_cache_put(
        history_page._WRAPPED_ROSTER_WEEK_CACHE, newest, {("2", 1): {"p": 2.0}}
    )
    assert len(history_page._WRAPPED_ROSTER_WEEK_CACHE) == cap
    assert history_page._WRAPPED_ROSTER_WEEK_CACHE[newest] == {("2", 1): {"p": 2.0}}


def test_table_cache_put_sweeps_expired_and_caps():
    now = 500.0
    market_repo._TABLE_CACHE[(2020, 1, "week")] = (now - 1.0, {"old": {}})
    market_repo._table_cache_put((2026, 1, "week"), now + 100.0, {"p": {}}, now)
    # The already-expired table is swept on store.
    assert (2020, 1, "week") not in market_repo._TABLE_CACHE

    cap = market_repo._TABLE_CACHE_MAX
    for w in range(2, 2 + cap + 3):
        market_repo._table_cache_put(
            (2026, w, "week"), now + 100.0 + w, {"p": {}}, now
        )
    assert len(market_repo._TABLE_CACHE) == cap
    assert (2026, 1, "week") not in market_repo._TABLE_CACHE


def test_cache_entry_counts_reports_tracked_stores(monkeypatch):
    fake_app = types.ModuleType("app")
    fake_app.DASHBOARD_CACHE = {"a": {}, "b": {}}
    fake_app._WEEK_STAT_INDEX = {(2026, 1): (0.0, {})}
    monkeypatch.setitem(sys.modules, "app", fake_app)
    counts = memory_diagnostics.cache_entry_counts()
    assert counts["league_ctx"] == 2
    assert counts["week_stat_index"] == 1



def test_estimate_deep_size_counts_nested_payload():
    payload = {"players": [{"name": "x" * 100, "stats": [1.5] * 50} for _ in range(20)]}
    size = memory_diagnostics.estimate_deep_size(payload)
    assert size is not None
    # Far more than the shallow size of the outer dict alone.
    assert size > sys.getsizeof(payload) + 10_000


def test_estimate_deep_size_is_cycle_safe_and_counts_shared_once():
    shared = {"a": [1, 2, 3]}
    cyclic = {"shared": shared, "again": shared}
    cyclic["self"] = cyclic
    size = memory_diagnostics.estimate_deep_size(cyclic)
    assert size is not None
    # The shared dict (and the cycle back to the root) is counted once.
    assert size < 2 * memory_diagnostics.estimate_deep_size({"shared": shared})


def test_estimate_deep_size_returns_none_over_budget():
    payload = {"k": list(range(1000))}
    assert memory_diagnostics.estimate_deep_size(payload, max_nodes=10) is None
    deep = cursor = {}
    for _ in range(100):
        cursor["n"] = {}
        cursor = cursor["n"]
    assert memory_diagnostics.estimate_deep_size(deep) is None


def test_cache_entry_sizes_reports_tracked_stores(monkeypatch):
    fake_app = types.ModuleType("app")
    fake_app.DASHBOARD_CACHE = {"a": {"blob": "x" * 5000}, "b": {}}
    fake_app._WEEK_STAT_INDEX = {(2026, 1): (0.0, {})}
    monkeypatch.setitem(sys.modules, "app", fake_app)
    sizes = memory_diagnostics.cache_entry_sizes()
    assert sizes["league_ctx"] is not None and sizes["league_ctx"] > 5000
    assert sizes["week_stat_index"] is not None and sizes["week_stat_index"] > 0


def test_estimate_deep_size_counts_shared_object_leaf_once():
    class _Frame:
        def __sizeof__(self):
            return 1_000_000

    frame = _Frame()
    payload = {"a": {"df": frame}, "b": {"df": frame}}
    size = memory_diagnostics.estimate_deep_size(payload)
    assert size is not None
    # One shared 1MB leaf, not two.
    assert size < 1_100_000


def _ctx_entry(global_blob, marker):
    return {
        "ctx": {
            "players": global_blob,
            "rosters": [{"roster_id": marker, "players": [str(marker)] * 5}],
        },
        "ts": 0.0,
        "page_html": {},
    }


def test_league_ctx_size_reports_number_when_store_graph_exceeds_budget(monkeypatch):
    # Two entries pinning DISTINCT globals generations: each entry's graph
    # fits the per-entry budget, their union does not -- the shape that made
    # league_ctx report "?" in the Dec 6 OOM snapshots.
    monkeypatch.setattr(memory_diagnostics, "_SIZE_MAX_NODES", 400)
    blob_a = {str(i): {"name": "x" * 40} for i in range(120)}
    blob_b = {str(i): {"name": "y" * 40} for i in range(120)}
    store = {"a": _ctx_entry(blob_a, 1), "b": _ctx_entry(blob_b, 2)}
    assert memory_diagnostics.estimate_deep_size(
        store, max_nodes=memory_diagnostics._SIZE_MAX_NODES
    ) is None
    size = memory_diagnostics._league_ctx_size(store)
    assert size is not None and size > 0
    # Both generations' bytes are in the total (counted once each).
    single = memory_diagnostics._league_ctx_size({"a": _ctx_entry(blob_a, 1)})
    assert size > single


def test_league_ctx_size_counts_shared_globals_once(monkeypatch):
    blob = {str(i): {"name": "x" * 40} for i in range(50)}
    one = memory_diagnostics._league_ctx_size({"a": _ctx_entry(blob, 1)})
    three = memory_diagnostics._league_ctx_size(
        {k: _ctx_entry(blob, i) for i, k in enumerate(("a", "b", "c"))}
    )
    assert one is not None and three is not None
    # Three entries referencing the SAME globals cost barely more than one:
    # only the small per-entry slices are added, never the globals again.
    assert three < one + 5000
    assert three < 2 * one


def test_league_ctx_size_falls_back_to_slice_when_entry_unwalkable(monkeypatch):
    monkeypatch.setattr(memory_diagnostics, "_SIZE_MAX_NODES", 100)
    blob = {str(i): {"name": "x" * 40} for i in range(500)}
    store = {"a": _ctx_entry(blob, 1)}
    size = memory_diagnostics._league_ctx_size(store)
    # Still a real number (the league slice), never None / "?".
    assert size is not None and size > 0
    full = memory_diagnostics.estimate_deep_size(store["a"])
    assert full is not None and size < full


def test_cache_entry_sizes_league_ctx_never_unknown(monkeypatch):
    monkeypatch.setattr(memory_diagnostics, "_SIZE_MAX_NODES", 400)
    blob_a = {str(i): {"name": "x" * 40} for i in range(120)}
    blob_b = {str(i): {"name": "y" * 40} for i in range(120)}
    fake_app = types.ModuleType("app")
    fake_app.DASHBOARD_CACHE = {"a": _ctx_entry(blob_a, 1), "b": _ctx_entry(blob_b, 2)}
    monkeypatch.setitem(sys.modules, "app", fake_app)
    sizes = memory_diagnostics.cache_entry_sizes()
    assert sizes["league_ctx"] is not None and sizes["league_ctx"] > 0


def test_snapshot_line_keeps_counts_and_appends_sizes_and_threads(monkeypatch):
    fake_app = types.ModuleType("app")
    fake_app.DASHBOARD_CACHE = {"a": {}}
    monkeypatch.setitem(sys.modules, "app", fake_app)
    line = memory_diagnostics.format_memory_snapshot("periodic")
    assert line.startswith("[memory] periodic pid=")
    assert "caches=" in line and "league_ctx=1" in line
    assert " sizes=" in line and "league_ctx:" in line
    assert " threads=" in line
