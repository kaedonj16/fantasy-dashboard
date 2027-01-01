"""load_ros_map: single-flight build + startup warmup coverage.

The Dec 28 cold-path diagnosis found the ROS pool-wide build had no
build lock: after a file-signature change, concurrent requests in one
worker could each run the full build simultaneously. load_ros_map now
single-flights the build under a lock with the caches re-checked
inside it (the get_role_labels pattern), and the startup warmup warms
load_ros_map + get_role_labels so a fresh worker's first ROS hit does
not pay the cold path. These tests pin the lock behavior with the
build stubbed; the build's own math is covered by test_ros_rankings.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

import utils.ros_rankings as rr


@pytest.fixture()
def ros_env(monkeypatch):
    """load_ros_map with every external input stubbed: fixed window
    (start_week 17), fixed signature, no disk cache, no snapshot write."""
    rr._ROS_CACHE.update({"key": None, "payload": None})
    rr._ROS_LAST_GOOD.update({"key": None, "payload": None})
    monkeypatch.setattr(
        "utils.season_qualification.qualification_policy",
        lambda season: SimpleNamespace(completed_weeks=[16]),
    )
    monkeypatch.setattr(rr, "_files_signature", lambda s, w: (("sig", 1.0),))
    monkeypatch.setattr(rr, "_read_ros_disk_cache", lambda s, k: None)
    monkeypatch.setattr(rr, "_write_ros_disk_cache", lambda s, k, p: None)
    monkeypatch.setattr(
        "dashboard_services.claims_history.record_ros_snapshot",
        lambda payload, season: None,
    )
    yield
    rr._ROS_CACHE.update({"key": None, "payload": None})
    rr._ROS_LAST_GOOD.update({"key": None, "payload": None})


def _payload(marker):
    return {
        "players": {"p1": {"ros_ppg": marker}},
        "window": {"start_week": 17, "end_week": 17},
        "tier_thresholds_ros": {},
        "tier_thresholds_ros_ppg": {},
        "updated": "January 1, 2027",
    }


def test_concurrent_cold_reads_share_one_build(ros_env, monkeypatch):
    builds = []

    def _slow_build(season, start_week, updated):
        builds.append(1)
        time.sleep(0.3)
        return _payload(12.5)

    monkeypatch.setattr(rr, "_build_ros_map", _slow_build)

    results = []
    threads = [
        threading.Thread(target=lambda: results.append(rr.load_ros_map(2026)))
        for _ in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert len(builds) == 1, f"expected one shared build, got {len(builds)}"
    assert len(results) == 6
    assert all(r is results[0] for r in results)
    assert results[0]["players"]["p1"]["ros_ppg"] == 12.5


def test_second_read_is_an_inprocess_cache_hit(ros_env, monkeypatch):
    builds = []

    def _build(season, start_week, updated):
        builds.append(1)
        return _payload(9.0)

    monkeypatch.setattr(rr, "_build_ros_map", _build)
    first = rr.load_ros_map(2026)
    second = rr.load_ros_map(2026)
    assert len(builds) == 1
    assert second is first


def test_disk_payload_written_while_waiting_skips_the_build(
        ros_env, monkeypatch):
    disk_payload = _payload(7.5)
    reads = []

    def _disk(season, key):
        reads.append(1)
        # First read (before the lock) misses; by the in-lock re-check
        # another worker has persisted the build, so it hits.
        return disk_payload if len(reads) > 1 else None

    def _build(season, start_week, updated):
        raise AssertionError("build must not run when the disk re-check hits")

    monkeypatch.setattr(rr, "_read_ros_disk_cache", _disk)
    monkeypatch.setattr(rr, "_build_ros_map", _build)
    assert rr.load_ros_map(2026) is disk_payload


def test_failed_build_serves_last_good_and_retries_next_read(
        ros_env, monkeypatch):
    builds = []

    def _failing_build(season, start_week, updated):
        builds.append(1)
        return None

    monkeypatch.setattr(rr, "_build_ros_map", _failing_build)
    monkeypatch.setattr(rr, "_read_ros_last_good_disk", lambda s, w: None)
    stale = _payload(3.0)
    rr._record_ros_last_good(2026, 17, stale)

    assert rr.load_ros_map(2026) is stale
    # The stale serve is not cached under the current signature: the
    # next read retries the build.
    assert rr.load_ros_map(2026) is stale
    assert len(builds) == 2
