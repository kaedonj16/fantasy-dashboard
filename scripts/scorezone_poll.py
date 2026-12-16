#!/usr/bin/env python3
"""Own the ScoreZone play-store poll from a Render cron (looping per run).

Replaces the in-app poller thread that used to start at app import: under
gunicorn ``--preload`` that thread ran once in the master process, so deploys
silently orphaned it and ScoreZone data froze. Leadership is the same
Postgres advisory lock the in-app thread used, so overlapping runs (a slow
poll vs the next minute's cron) exit cleanly instead of double-polling.

The cron fires every minute, but a run no longer does a single
``poll_once()`` and exits: while games are live it keeps polling every
``POLL_INTERVAL_S`` until the run's budget is nearly spent, then exits
before the next tick. That restores the ~15s cadence the store poller was
designed for (see ``_leader_loop`` in utils/scorezone_store) without a new
always-on service. A poll that finds no games ends the run immediately, so
off-days and the offseason still cost one cheap discovery pass per minute.
Polls run strictly sequentially -- a slow ``poll_once()`` just leaves less
budget for the next one; they never stack.

Exit 0 on a successful run or a clean lock-held skip. Exit 1 on unexpected
errors so Render marks the run failed and it shows up in logs.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# `python scripts/scorezone_poll.py` (the Render cron) puts scripts/ on
# sys.path, not the repo root, so the project packages don't import. Add the
# repo root explicitly, matching the other cron scripts.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("scorezone-poll")

# Seconds between polls inside one cron run, and the total budget for a
# run: the next cron tick fires at +60s, so the run wraps up a few seconds
# early and never overlaps it (the advisory lock is the backstop if it
# ever did).
POLL_INTERVAL_S = 15.0
RUN_BUDGET_S = 52.0

# Injectable clock/sleep so tests can drive the loop without real waiting.
_clock = time.monotonic
_sleep = time.sleep


def run_poll_loop(poll_once, budget_s: float = RUN_BUDGET_S,
                  interval_s: float = POLL_INTERVAL_S):
    """Poll ``poll_once`` repeatedly inside one cron run.

    Returns ``(last_stats, polls)``: the final poll's stats (per-poll
    stats recount the same games/plays each pass, so they are reported,
    not summed) and how many polls the run made. Stops after the first
    poll that finds no games (idle runs stay cheap), and never starts a
    poll that could not finish a full interval inside the budget -- a
    poll that overruns simply ends the run when it returns. Exceptions
    from ``poll_once`` propagate to the caller.
    """
    started = _clock()
    polls = 0
    stats: dict = {}
    while True:
        stats = poll_once() or {}
        polls += 1
        if not stats.get("games"):
            break
        if _clock() - started + interval_s > budget_s:
            break
        _sleep(interval_s)
    return stats, polls


def main() -> int:
    import psycopg
    from psycopg.rows import dict_row

    from dashboard_services.db import get_database_url
    from utils.scorezone_store import _LEADER_LOCK_KEY, maybe_prune_plays, poll_once

    try:
        conn = psycopg.connect(get_database_url(), row_factory=dict_row)
    except Exception as exc:
        logger.warning("[scorezone-poll] db connect failed: %s", exc)
        return 1
    acquired = False
    try:
        conn.autocommit = True
        try:
            row = conn.execute(
                "SELECT pg_try_advisory_lock(%s)", (_LEADER_LOCK_KEY,)
            ).fetchone()
        except Exception as exc:
            logger.warning("[scorezone-poll] lock query failed: %s", exc)
            return 1
        if not bool(row["pg_try_advisory_lock"]):
            logger.info("[scorezone-poll] lock held elsewhere; skipping this run")
            return 0
        acquired = True
        # Retention lives here, not in the in-app leader loop: collection
        # moved to this cron, and the 2026-12-16 DB audit found the old
        # leader-loop prune never fired in production (Weeks 3-14 of
        # plays still stored). maybe_prune_plays throttles itself to
        # once a day via app_state and fails soft, so calling it on
        # every run is cheap and safe.
        try:
            pruned = maybe_prune_plays()
            if pruned:
                logger.info("[scorezone-poll] pruned %s old plays", pruned)
        except Exception as exc:
            logger.warning("[scorezone-poll] prune failed: %s", exc)
        try:
            stats, polls = run_poll_loop(poll_once)
        except Exception as exc:
            logger.warning("[scorezone-poll] poll_once failed: %s", exc)
            return 1
        logger.info(
            "[scorezone-poll] done: games=%s plays=%s polls=%s",
            stats.get("games"), stats.get("plays"), polls,
        )
        return 0
    finally:
        if acquired:
            try:
                conn.execute("SELECT pg_advisory_unlock(%s)", (_LEADER_LOCK_KEY,))
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
