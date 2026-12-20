"""Parallel lane execution for the daily cron.

main() groups the steps into dependency lanes: within a lane the steps
run sequentially in the old serial order, lanes in a stage run
concurrently, and a stage finishes before the next starts. These tests
harness main() the same way test_cron_only_gate.py does (subprocess.run
records instead of launching, guards read "not fresh", the v4 derive is
a stub) and prove:

- a parallel run launches exactly the same steps as a serial run
  (same code strings, same health records, same derive count);
- a failing step stays fail-soft under parallelism: recorded once in
  _FAILED_STEPS, and later stages still run;
- the lane runner itself honors its barrier and actually overlaps;
- CRON_ONLY forces the serial path.
"""
from __future__ import annotations

import subprocess
import threading
import time

import pytest

pytest.importorskip("flask")
# cron_daily imports python-dotenv at module load; the lean unit-test CI job
# does not install it, so skip there instead of erroring collection.
pytest.importorskip("dotenv")

import cron_daily


@pytest.fixture
def harness(monkeypatch):
    """Run main() with all step execution recorded instead of performed."""
    calls = {"subprocess": [], "derive": 0, "health": []}

    def fake_run(args, **kwargs):
        calls["subprocess"].append(list(args))
        return subprocess.CompletedProcess(args=args, returncode=0)

    def fake_derive():
        calls["derive"] += 1
        return {"status": "ok"}

    monkeypatch.setattr(cron_daily.subprocess, "run", fake_run)
    monkeypatch.setattr(cron_daily, "run_derive_v4_reference", fake_derive)
    monkeypatch.setattr(
        cron_daily,
        "record_pipeline_health",
        lambda name, status, **k: calls["health"].append((name, status)),
    )
    monkeypatch.setattr(
        cron_daily,
        "get_nfl_state",
        lambda: {"season": 2026, "week": 4, "season_type": "reg"},
    )
    monkeypatch.setattr(cron_daily, "cleanup_dated_files", lambda: 0)
    monkeypatch.setattr(cron_daily, "_FAILED_STEPS", [])
    # Freshness guards read "not fresh" so guarded steps reach _run_step
    # instead of short-circuiting on files left in the checkout.
    for _guard in (
        "_vendor_values_fresh",
        "_usage_table_fresh",
        "_projection_file_fresh",
        "_model_values_fresh",
        "_trade_intel_fresh",
        "_wls_fresh",
    ):
        monkeypatch.setattr(cron_daily, _guard, lambda *a, **k: False)
    monkeypatch.delenv("APP_URL", raising=False)
    monkeypatch.delenv("CRON_SECRET", raising=False)
    monkeypatch.delenv("CRON_FORCE_REBUILD", raising=False)
    monkeypatch.delenv("VALUE_HARD_RESET", raising=False)
    monkeypatch.delenv("CRON_ONLY", raising=False)
    return calls


def _step_codes(calls):
    return [args[2] for args in calls["subprocess"] if len(args) > 2]


def _run_main_fresh(harness, monkeypatch, workers):
    """Reset the recorded state and run main() at the given lane width."""
    harness["subprocess"].clear()
    harness["health"].clear()
    harness["derive"] = 0
    monkeypatch.setattr(cron_daily, "_FAILED_STEPS", [])
    monkeypatch.setenv("CRON_PARALLEL_WORKERS", str(workers))
    cron_daily.main()
    return {
        "codes": sorted(_step_codes(harness)),
        "health": sorted(harness["health"]),
        "derive": harness["derive"],
        "failed": list(cron_daily._FAILED_STEPS),
    }


def test_parallel_run_launches_identical_steps_to_serial(harness, monkeypatch):
    serial = _run_main_fresh(harness, monkeypatch, workers=1)
    parallel = _run_main_fresh(harness, monkeypatch, workers=3)
    assert len(serial["codes"]) >= 15  # the full job really ran
    assert parallel["codes"] == serial["codes"]
    assert parallel["health"] == serial["health"]
    assert parallel["derive"] == serial["derive"] == 1
    assert parallel["failed"] == serial["failed"] == []


def test_failing_step_stays_fail_soft_in_parallel(harness, monkeypatch):
    def flaky_run(args, **kwargs):
        harness["subprocess"].append(list(args))
        rc = 1 if len(args) > 2 and "notify_top_movers" in args[2] else 0
        return subprocess.CompletedProcess(args=args, returncode=rc)

    monkeypatch.setattr(cron_daily.subprocess, "run", flaky_run)
    monkeypatch.setenv("CRON_PARALLEL_WORKERS", "3")
    cron_daily.main()
    # Recorded exactly once, with the serial job's reason string.
    assert cron_daily._FAILED_STEPS == [
        ("notify_top_movers", "exited with code 1")
    ]
    codes = _step_codes(harness)
    # Later stages still ran after the stage-1 failure.
    assert any("run_trade_value_model" in c for c in codes)       # stage 2
    assert any("rebuild_historical_warehouse" in c for c in codes)  # stage 2
    assert any("run_daily_maintenance" in c for c in codes)       # final lane
    assert harness["derive"] == 1


# ---------------------------------------------------------------------------
# The lane runner itself
# ---------------------------------------------------------------------------

def test_lane_group_overlaps_and_barriers():
    events = []
    lock = threading.Lock()

    def lane(name, delay):
        def _run():
            with lock:
                events.append((name, "start"))
            time.sleep(delay)
            with lock:
                events.append((name, "end"))
        return _run

    t0 = time.monotonic()
    cron_daily._run_lane_group(
        [lane("a", 0.4), lane("b", 0.4), lane("c", 0.4)], 3, "stage A"
    )
    stage_a_time = time.monotonic() - t0
    cron_daily._run_lane_group([lane("d", 0.05)], 3, "stage B")

    # Three 0.4s lanes overlapped instead of serializing (1.2s).
    assert stage_a_time < 0.9
    # The barrier held: every stage-A lane ended before stage B started.
    ends_a = [i for i, e in enumerate(events) if e[1] == "end" and e[0] in "abc"]
    start_d = events.index(("d", "start"))
    assert max(ends_a) < start_d


def test_lane_group_serial_order_when_one_worker():
    order = []
    lanes = [lambda: order.append(1), lambda: order.append(2),
             lambda: order.append(3)]
    cron_daily._run_lane_group(lanes, 1, "serial")
    assert order == [1, 2, 3]


def test_lane_exception_propagates_after_drain():
    done = []

    def boom():
        raise RuntimeError("guard bug")

    def slow_ok():
        time.sleep(0.2)
        done.append(True)

    with pytest.raises(RuntimeError, match="guard bug"):
        cron_daily._run_lane_group([boom, slow_ok], 2, "boom stage")
    # The sibling lane was not abandoned mid-flight.
    assert done == [True]


# ---------------------------------------------------------------------------
# Worker-count resolution
# ---------------------------------------------------------------------------

def test_parallel_workers_resolution(monkeypatch):
    monkeypatch.delenv("CRON_ONLY", raising=False)
    monkeypatch.delenv("CRON_PARALLEL_WORKERS", raising=False)
    assert cron_daily._parallel_workers() == 3
    monkeypatch.setenv("CRON_PARALLEL_WORKERS", "5")
    assert cron_daily._parallel_workers() == 5
    monkeypatch.setenv("CRON_PARALLEL_WORKERS", "0")
    assert cron_daily._parallel_workers() == 1
    monkeypatch.setenv("CRON_PARALLEL_WORKERS", "junk")
    assert cron_daily._parallel_workers() == 3


def test_cron_only_forces_serial(monkeypatch):
    monkeypatch.setenv("CRON_ONLY", "build_daily_data")
    monkeypatch.setenv("CRON_PARALLEL_WORKERS", "8")
    assert cron_daily._parallel_workers() == 1
