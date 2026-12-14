#!/usr/bin/env python3
"""
Resumable backfill driver for the prospect maps: target zones AND
rush zones (the run map), class by class, newest class first.

Per class this runs ingestion.backfill_cfbd_targets_from_plays,
which recomposes the class from scratch (adopt_stored=False)
through the validated play parse and writes, per team-season as it
completes: targets, target zones, PBP derived aggregates, game-log
targets, and - via the same fetch's rush sink - the rush-direction
splits for every game that also passes the rush validation
(derived carries/yards == box CAR/YDS).

Resumability is layered, so a kill or a CFBD quota wall loses
little:
  * Inside a class, the backfill buffers each team-season's
    compositions and flushes them at class end (only on a
    zero-failure fetch - see the failure guard below); its writers
    are replace-semantics with a non-destructive floor, so
    re-running a class recomposes the same rows rather than
    double-adding, and never shrinks a stored player-season.
  * Across classes, this driver records per-class status in a JSON
    progress file (path via --progress) the moment a class
    finishes; a restart skips classes marked done.  A class
    interrupted mid-run is simply not marked, and its re-run is
    safe for the reason above.
  * Failure guard: the backfill buffers a class's writes and
    discards them if ANY CFBD fetch for the class failed (the
    fetch layer fails soft, so a quota wall otherwise looks like
    a thin class); the driver then records blocked_fetch_failures
    and stops.  A class is marked done only after a zero-failure
    run.  The zero-validated-rows check below remains as a
    backstop for failures the registry cannot see.
  * Run with CFBD_PERSIST_STORE=1 so every CFBD response lands in
    the persistent store and any re-run is served from it instead
    of spending quota twice.

Usage (run detached; a redeploy or shell loss kills a foreground
run, so prefer setsid/nohup with a log file):

DATABASE_URL=<url> CFBD_API_KEY=<key> CFBD_PERSIST_STORE=1 \
    setsid nohup python3 -u scripts/backfill_prospect_maps.py \
        --progress ~/workspace/prospect-maps-backfill-progress.json \
        > ~/workspace/prospect-maps-backfill.log 2>&1 &

Classes are discovered from the stored source rows unless
--draft-year pins them (repeatable).  --classes-only lists the
discovered classes and exits.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_building.rookie_pipeline import ingestion  # noqa: E402


def _discover_classes():
    """Draft class years present in the stored source rows,
    newest first."""
    from dashboard_services.db import get_conn

    years = set()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT split_part(player_id, '_', 2) AS yr "
                "FROM rookie_prospect_source_data "
                "WHERE player_id LIKE 'ROOKIE\\_%'")
            for row in cur.fetchall():
                yr = row["yr"] if isinstance(row, dict) else row[0]
                try:
                    years.add(int(yr))
                except (TypeError, ValueError):
                    continue
    return sorted(years, reverse=True)


def _load_progress(path):
    try:
        with open(path) as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_progress(path, progress):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(progress, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draft-year", type=int, action="append",
                    help="draft class year (repeatable); default: every "
                         "class discovered in the stored source rows")
    ap.add_argument("--progress", required=True,
                    help="JSON progress file (per-class status); "
                         "classes marked done are skipped")
    ap.add_argument("--classes-only", action="store_true",
                    help="list discovered classes and exit")
    ap.add_argument("--redo", action="store_true",
                    help="ignore the progress file and run every class")
    args = ap.parse_args()

    if not os.environ.get("DATABASE_URL"):
        print("[maps-backfill] DATABASE_URL is not set - the source "
              "rows, the zone tables and the response store all live "
              "in Postgres. Aborting.")
        return 2
    if not ingestion.CFBD_KEY:
        print("[maps-backfill] CFBD_API_KEY is not set - the fetch "
              "cannot run. Aborting.")
        return 2

    classes = args.draft_year or _discover_classes()
    classes = sorted(set(classes), reverse=True)
    print(f"[maps-backfill] classes (newest first): {classes}")
    if args.classes_only:
        return 0
    if not classes:
        print("[maps-backfill] no classes discovered - nothing to do")
        return 0

    progress = {} if args.redo else _load_progress(args.progress)
    for draft_year in classes:
        key = str(draft_year)
        if (progress.get(key) or {}).get("status") == "done":
            print(f"[maps-backfill] class {draft_year}: already done "
                  f"(progress file) - skipping")
            continue
        started = time.time()
        print(f"[maps-backfill] class {draft_year}: starting "
              f"(target + rush map recomposition)")
        try:
            summary = ingestion.backfill_cfbd_targets_from_plays(draft_year)
        except ingestion.CfbdBudgetExhausted as exc:
            progress[key] = {"status": "blocked_quota",
                             "detail": str(exc),
                             "at": int(started)}
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: CFBD budget "
                  f"exhausted ({exc}) - progress saved; re-run after "
                  f"the quota resets to continue with the remaining "
                  f"classes")
            return 3
        except Exception as exc:
            progress[key] = {"status": "failed",
                             "detail": f"{type(exc).__name__}: {exc}",
                             "at": int(started)}
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: FAILED - "
                  f"{type(exc).__name__}: {exc} (continuing with the "
                  f"next class; this one is not marked done)")
            continue
        if summary.get("fetch_failures"):
            # The class-level guard inside the backfill fired: at
            # least one CFBD fetch for this class failed, so the
            # backfill discarded its buffered writes and persisted
            # nothing for the class.  Do NOT mark it done (a partial
            # fold must never pass for a complete one); stop here so
            # the remaining classes are not burned the same way, and
            # let a re-run after the quota reset pick up exactly at
            # this class.
            progress[key] = {"status": "blocked_fetch_failures",
                             "detail": f"{summary['fetch_failures']} "
                                       f"CFBD fetch(es) failed during "
                                       f"the class; no writes were "
                                       f"made for it",
                             "at": int(started)}
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: BLOCKED - "
                  f"{summary['fetch_failures']} CFBD fetch(es) failed "
                  f"during the class; no writes were made for it. "
                  f"Progress saved; re-run after the quota resets.")
            return 3
        if summary.get("teams", 0) > 0 and summary.get("updated", 0) == 0:
            # The class has stored team-seasons but the run validated
            # nothing at all: the plays could not be fetched (quota
            # wall or outage - _cfbd_get fails soft to None, so this
            # is the visible symptom).  Do NOT mark the class done;
            # stop here so the remaining classes are not burned the
            # same way, and let a re-run after the reset pick up
            # exactly at this class.
            progress[key] = {"status": "blocked_no_data",
                             "detail": "team-seasons in scope but zero "
                                       "validated rows derived",
                             "at": int(started)}
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: BLOCKED - "
                  f"{summary.get('teams')} team-seasons in scope but "
                  f"zero validated rows derived (likely CFBD quota). "
                  f"Progress saved; re-run after the quota resets.")
            return 3
        progress[key] = {
            "status": "done",
            "targets_updated": summary.get("updated"),
            "team_seasons": summary.get("teams"),
            "by_season": summary.get("by_season"),
            "seconds": round(time.time() - started, 1),
            "at": int(started),
        }
        _save_progress(args.progress, progress)
        print(f"[maps-backfill] class {draft_year}: done - {summary}")

    done = [y for y in classes
            if (progress.get(str(y)) or {}).get("status") == "done"]
    print(f"[maps-backfill] finished: {len(done)}/{len(classes)} "
          f"classes done: {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
