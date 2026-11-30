"""Aggregate heavy-gate release hardening.

_BG_HEAVY_SEM is one BoundedSemaphore shared by every heavy background
mechanism in the process. A release from a worker whose slot was already
returned (or that outlives a semaphore swap) raises ValueError, and when
that raise lands inside a worker body's finally it aborts the rest of
the cleanup: the mechanism's dedupe / in-flight mark is never discarded
and that key can never be kicked again for the life of the process. In
the 43-failure Integration run on PR #3334 exactly that exception fired
inside a playoff-sim worker, and every later background scan in the
process starved (scanned stayed 0, background refreshes never entered).

The gate's release helpers must therefore never raise, and cleanup
chained after them in a finally must always run.
"""
from __future__ import annotations

import threading

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

import app as appmod  # noqa: E402


@pytest.fixture()
def full_sem(monkeypatch):
    sem = threading.BoundedSemaphore(3)
    monkeypatch.setattr(appmod, "_BG_HEAVY_SEM", sem)
    return sem


def test_job_end_with_unowned_slot_does_not_raise(full_sem):
    # The semaphore is already full: this end owns no slot (stale or
    # foreign worker). It must be ignored, not raise.
    prev = appmod._heavy_job_start("slot")
    appmod._heavy_job_end("slot", prev)
    assert getattr(appmod._BG_HEAVY_LOCAL, "depth", 0) == 0
    # Still exactly full: the ignored release did not inflate the cap.
    assert [full_sem.acquire(blocking=False) for _ in range(3)] == [True] * 3
    assert full_sem.acquire(blocking=False) is False


def test_kick_release_with_unowned_slot_does_not_raise(full_sem):
    appmod._heavy_kick_release("slot")
    assert [full_sem.acquire(blocking=False) for _ in range(3)] == [True] * 3
    assert full_sem.acquire(blocking=False) is False


def test_cleanup_after_job_end_still_runs_when_release_is_foreign(full_sem):
    # Mirror the worker-body finally shape (release the gate, then clear
    # the dedupe mark): with a foreign release the mark clear must run.
    marks = {"league-1"}
    prev = appmod._heavy_job_start("slot")
    try:
        pass
    finally:
        appmod._heavy_job_end("slot", prev)
        marks.discard("league-1")
    assert marks == set()


def test_real_slot_round_trip_still_releases(full_sem):
    token = appmod._heavy_kick_acquire()
    assert token == "slot"
    assert full_sem.acquire(blocking=False) is True  # 2 left after ours+this
    full_sem.release()
    prev = appmod._heavy_job_start(token)
    appmod._heavy_job_end(token, prev)
    # Our slot came back: all 3 are available again.
    assert [full_sem.acquire(blocking=False) for _ in range(3)] == [True] * 3
