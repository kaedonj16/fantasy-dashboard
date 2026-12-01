"""Web memory retention, round 2 (2026-12-01): allocator retention after
long reads, and the one store round 1 missed.

The Nov 30 7:30-10:15 PM ET production [memory] snapshots proved the
named caches explain the warm-up, not the OOM: counts plateaued while RSS
kept creeping +80-140 MiB per ~10 minutes. Two gaps closed here:

1. _ACTIONS_LATEST (routes/user_pages_bp) was unbounded and uncounted:
   full finished-pass board payloads per (viewer, season, week),
   freshness-checked on read only, never pruned on write. Every scan
   kept its payload resident for the worker's lifetime.
2. The long read endpoints that preceded the kills (/api/league-players
   up to 212s, /api/player-indicators ~74-83s, Sleeper dashboard and
   dynasty trade-value chart ~90s) build full-pool transients outside
   the league-context-build / sim paths that call _release_build_memory,
   so nothing ever returned their allocator arenas. _perf_record now
   releases (throttled) after slow requests.
"""
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")
pytest.importorskip("flask")

import app as app_mod
import routes.user_pages_bp as bp_mod
from dashboard_services import memory_diagnostics


@pytest.fixture(autouse=True)
def _isolate_actions_stores():
    latest_snapshot = dict(bp_mod._ACTIONS_LATEST)
    cache_snapshot = dict(bp_mod._ACTIONS_CACHE)
    bp_mod._ACTIONS_LATEST.clear()
    bp_mod._ACTIONS_CACHE.clear()
    yield
    bp_mod._ACTIONS_LATEST.clear()
    bp_mod._ACTIONS_LATEST.update(latest_snapshot)
    bp_mod._ACTIONS_CACHE.clear()
    bp_mod._ACTIONS_CACHE.update(cache_snapshot)


def test_actions_latest_prune_drops_stale_entries():
    now = time.time()
    stale_ts = now - bp_mod._ACTIONS_FRAGMENT_TTL - 1.0
    bp_mod._ACTIONS_LATEST[("viewer:u1", 2026, 12)] = (stale_ts, {"board": {}})
    bp_mod._ACTIONS_LATEST[("viewer:u2", 2026, 12)] = (now, {"board": {}})
    bp_mod._prune_actions_latest_locked()
    assert ("viewer:u1", 2026, 12) not in bp_mod._ACTIONS_LATEST
    assert ("viewer:u2", 2026, 12) in bp_mod._ACTIONS_LATEST


def test_actions_latest_prune_caps_oldest_first():
    now = time.time()
    cap = bp_mod._ACTIONS_LATEST_MAX
    for i in range(cap + 10):
        bp_mod._ACTIONS_LATEST[(f"viewer:u{i}", 2026, 12)] = (
            now + i,
            {"board": {}},
        )
    bp_mod._prune_actions_latest_locked()
    assert len(bp_mod._ACTIONS_LATEST) == cap
    # Oldest entries evicted first; the freshest survive.
    assert ("viewer:u0", 2026, 12) not in bp_mod._ACTIONS_LATEST
    assert ("viewer:u9", 2026, 12) not in bp_mod._ACTIONS_LATEST
    assert (f"viewer:u{cap + 9}", 2026, 12) in bp_mod._ACTIONS_LATEST


def test_slow_release_hook_fires_once_per_interval(monkeypatch):
    calls = []
    monkeypatch.setattr(
        app_mod, "_release_build_memory", lambda: calls.append(1)
    )
    monkeypatch.setattr(app_mod, "_SLOW_RELEASE_LAST", 0.0)

    # Fast requests never release.
    assert app_mod._maybe_release_after_slow_request(5000.0) is False
    assert calls == []

    # First slow request releases.
    assert app_mod._maybe_release_after_slow_request(15000.0) is True
    assert len(calls) == 1

    # Second slow request inside the throttle window does not.
    assert app_mod._maybe_release_after_slow_request(120000.0) is False
    assert len(calls) == 1

    # After the interval elapses it fires again.
    monkeypatch.setattr(
        app_mod, "_SLOW_RELEASE_LAST", time.monotonic() - 61.0
    )
    assert app_mod._maybe_release_after_slow_request(15000.0) is True
    assert len(calls) == 2


def test_slow_release_hook_never_raises(monkeypatch):
    def _boom():
        raise RuntimeError("trim failed")

    monkeypatch.setattr(app_mod, "_release_build_memory", _boom)
    monkeypatch.setattr(app_mod, "_SLOW_RELEASE_LAST", 0.0)
    # A failing release must not break the serve path.
    assert app_mod._maybe_release_after_slow_request(20000.0) is True


def test_diagnostics_counts_actions_stores(monkeypatch):
    monkeypatch.setattr(
        bp_mod,
        "_ACTIONS_LATEST",
        {("viewer:u1", 2026, 12): (time.time(), {"board": {}}),
         ("viewer:u2", 2026, 12): (time.time(), {"board": {}})},
    )
    monkeypatch.setattr(
        bp_mod, "_ACTIONS_CACHE", {("viewer:u1", 2026, 12): (time.time(), {})}
    )
    counts = memory_diagnostics.cache_entry_counts()
    assert counts["actions_latest"] == 2
    assert counts["actions_cache"] == 1
