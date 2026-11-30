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
