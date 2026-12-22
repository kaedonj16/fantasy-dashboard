"""Tests for the usage-trends shared-store precompute + singleflight.

get_usage_trends() used to repay a full-season scan of
player_weekly_metrics in every worker on every 600s TTL expiry, with no
singleflight (concurrent requests stampeded the scan together). Now the
daily cron precomputes the map into Redis (usage_trends_store) and the
request path reads the store on a cold cache, serves stale while one
leader rebuilds, and only scans the table when the store is missing,
stale, or down.

Fixture rows are shaped exactly like the rows _compute_usage_trends
selects (player_id, week, position, snap_pct, targets, touches,
target_share) -- the same _TrendsConn shape as
tests/test_am_trend_windows_and_mobile.py, which mirrors the real
player_weekly_metrics row dicts get_conn returns.
"""
import json
import threading
import time

import pytest

import data_building.weekly_metrics as wm
from dashboard_services import usage_trends_store as store


class _TrendsConn:
    def __init__(self, rows):
        self._rows = rows

    def execute(self, sql, params=None):
        return self

    def fetchall(self):
        return list(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _weekly_row(pid, week, pos, snap, targets, touches):
    return {
        "player_id": pid, "week": week, "position": pos,
        "snap_pct": snap, "targets": targets, "touches": touches,
        "target_share": None,
    }


ROWS = [
    # QB, 4 weeks: stat is snap_pct (100, 90, 80, 70).
    _weekly_row("qb1", 1, "QB", 100.0, 0, 5),
    _weekly_row("qb1", 2, "QB", 90.0, 0, 6),
    _weekly_row("qb1", 3, "QB", 80.0, 0, 4),
    _weekly_row("qb1", 4, "QB", 70.0, 0, 5),
    # RB, 8 weeks: series is the last 6 weeks of touches.
    *[_weekly_row("rb1", w, "RB", 50.0 + w, w, 10 + w) for w in range(1, 9)],
    # WR, 3 weeks with a null snap_pct week (snap series skips it).
    _weekly_row("wr1", 1, "WR", None, 5, 5),
    _weekly_row("wr1", 2, "WR", 60.0, 7, 7),
    _weekly_row("wr1", 3, "WR", 80.0, 9, 9),
    # One-week player: excluded entirely.
    _weekly_row("te1", 3, "TE", 40.0, 6, 6),
]


class _FakeRedis:
    def __init__(self):
        self.data = {}

    def setex(self, key, ttl, blob):
        self.data[key] = blob
        return True

    def get(self, key):
        return self.data.get(key)


@pytest.fixture()
def fake_store(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(store, "_redis_client", lambda: fake)
    monkeypatch.delenv("USAGE_TRENDS_REDIS", raising=False)
    return fake


@pytest.fixture()
def real_compute(monkeypatch):
    conn = _TrendsConn(ROWS)
    monkeypatch.setattr(wm, "get_conn", lambda: conn)
    monkeypatch.setattr(wm, "init_weekly_metrics_db", lambda: None)
    wm.clear_usage_trends_cache()
    yield
    wm.clear_usage_trends_cache()


def test_precompute_matches_live_compute_and_store_roundtrips_byte_identical(
        fake_store, real_compute):
    expected = wm._compute_usage_trends(2026)
    assert "te1" not in expected and expected["qb1"]["stat"] == "snap_pct"

    published = wm.precompute_usage_trends(2026)
    assert published == expected

    # Cold worker: no in-process entry, table scan must not run at all.
    wm.clear_usage_trends_cache()
    monkeypatch_calls = []
    wm._compute_usage_trends_orig = None  # sentinel, restored below

    def _boom(season):
        monkeypatch_calls.append(season)
        raise AssertionError("request path scanned the table despite the store")

    orig = wm._compute_usage_trends
    try:
        wm._compute_usage_trends = _boom
        got = wm.get_usage_trends(2026)
    finally:
        wm._compute_usage_trends = orig
        del wm._compute_usage_trends_orig
    assert monkeypatch_calls == []
    assert got == expected
    # Byte-identical payload semantics after the JSON store round-trip.
    assert json.dumps(got, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_store_missing_falls_back_to_compute(fake_store, monkeypatch):
    calls = []
    monkeypatch.setattr(wm, "_compute_usage_trends",
                        lambda season: calls.append(season) or {"1": {"delta": 1.0}})
    wm.clear_usage_trends_cache()
    try:
        assert wm.get_usage_trends(2026) == {"1": {"delta": 1.0}}
        assert calls == [2026]
        # The fallback compute publishes to the store for other workers.
        assert store.load(2026) is not None
    finally:
        wm.clear_usage_trends_cache()


def test_store_corrupt_falls_back_to_compute(fake_store, monkeypatch):
    fake_store.data[store.trends_key(2026)] = b"{not json"
    monkeypatch.setattr(wm, "_compute_usage_trends", lambda season: {"2": {}})
    wm.clear_usage_trends_cache()
    try:
        assert wm.get_usage_trends(2026) == {"2": {}}
    finally:
        wm.clear_usage_trends_cache()


def test_store_stale_beyond_max_age_falls_back_to_compute(fake_store, monkeypatch):
    stale = {"saved_at": time.time() - store.max_age_seconds() - 60,
             "data": {"old": {}}}
    fake_store.data[store.trends_key(2026)] = json.dumps(stale).encode()
    assert store.load(2026) is None
    monkeypatch.setattr(wm, "_compute_usage_trends", lambda season: {"new": {}})
    wm.clear_usage_trends_cache()
    try:
        assert wm.get_usage_trends(2026) == {"new": {}}
    finally:
        wm.clear_usage_trends_cache()


def test_store_kill_switch_disables_save_and_load(fake_store, monkeypatch):
    monkeypatch.setenv("USAGE_TRENDS_REDIS", "0")
    assert store.save(2026, {"1": {}}) is False
    fake_store.data[store.trends_key(2026)] = json.dumps(
        {"saved_at": time.time(), "data": {"1": {}}}).encode()
    assert store.load(2026) is None


def test_singleflight_cold_miss_computes_once(monkeypatch):
    monkeypatch.setattr(store, "_redis_client", lambda: None)
    calls = []
    barrier = threading.Barrier(8)

    def slow_compute(season):
        calls.append(season)
        time.sleep(0.25)
        return {"1": {"delta": 2.0}}

    monkeypatch.setattr(wm, "_compute_usage_trends", slow_compute)
    wm.clear_usage_trends_cache()
    results = []

    def worker():
        barrier.wait(timeout=5)
        results.append(wm.get_usage_trends(2026))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert calls == [2026]
        assert results == [{"1": {"delta": 2.0}}] * 8
    finally:
        wm.clear_usage_trends_cache()


def test_serve_stale_while_leader_rebuilds(monkeypatch):
    monkeypatch.setattr(store, "_redis_client", lambda: None)
    stale = {"1": {"delta": 0.5}}
    wm.clear_usage_trends_cache()
    wm._USAGE_TRENDS_CACHE[2026] = (time.monotonic() - wm._USAGE_TRENDS_TTL - 1, stale)

    started = threading.Event()
    release = threading.Event()

    def slow_compute(season):
        started.set()
        release.wait(timeout=10)
        return {"1": {"delta": 9.0}}

    monkeypatch.setattr(wm, "_compute_usage_trends", slow_compute)
    leader_result = []
    leader = threading.Thread(
        target=lambda: leader_result.append(wm.get_usage_trends(2026)))
    try:
        leader.start()
        assert started.wait(timeout=5)
        # Concurrent caller is served the stale map immediately, not
        # blocked behind (or duplicating) the leader's scan.
        t0 = time.monotonic()
        assert wm.get_usage_trends(2026) is stale
        assert time.monotonic() - t0 < 2.0
        release.set()
        leader.join(timeout=10)
        assert leader_result == [{"1": {"delta": 9.0}}]
        assert wm.get_usage_trends(2026) == {"1": {"delta": 9.0}}
    finally:
        release.set()
        leader.join(timeout=10)
        wm.clear_usage_trends_cache()
