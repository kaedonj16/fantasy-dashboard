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
    compositions only until that team-season is decided - at the
    next team-season's start or at class end - and flushes them
    then (only on a zero-unrecovered-failure window for THAT
    team-season; see the failure guard below).  Its writers are
    replace-semantics with a non-destructive floor, so re-running
    a team-season recomposes the same rows rather than
    double-adding, and never shrinks a stored player-season.  A
    kill therefore loses at most the in-flight team-season, not
    the whole class pass (the 2027-01-02 OOM lesson: the old
    class-end flush let four host memory kills each waste hours
    of composed work).
  * Progress is recorded PER TEAM-SEASON in the JSON progress
    file (path via --progress): the moment a team-season flushes,
    the driver writes it into the class's team_seasons_done list
    and saves the file; blocked team-seasons are recorded
    separately, never as complete.  A restart passes the done
    list back as a skip set, so the class resumes at its first
    unfinished team-season instead of recomposing from zero.
    Classes still record a status of their own, and a class
    marked done is skipped whole.  Progress files written by the
    old per-class driver (no team-season lists) load unchanged:
    their classes simply carry an empty skip set.
  * Failure guard: the backfill discards a team-season's
    buffered writes when any CFBD fetch in that team-season's
    window failed and was never recovered (the fetch layer fails
    soft, so a quota wall otherwise looks like a thin class);
    the driver records the class blocked_team_seasons and stops,
    so a quota wall is not burned across every remaining class.
    A class is marked done only when every team-season flushed
    (this run or an earlier one).  The zero-validated-rows check
    below remains as a backstop for failures the registry cannot
    see.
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


def _ts_key(season, team):
    """Progress-file key for one team-season."""
    return f"{int(season)}|{team}"


def _parse_ts_key(key):
    """Inverse of _ts_key; None for a malformed entry (an old or
    hand-edited progress file must never crash the driver)."""
    try:
        season, team = str(key).split("|", 1)
        return (int(season), team)
    except (TypeError, ValueError):
        return None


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
        entry = progress.get(key)
        if not isinstance(entry, dict):
            entry = {}
        if entry.get("status") == "done":
            print(f"[maps-backfill] class {draft_year}: already done "
                  f"(progress file) - skipping")
            continue
        # Team-seasons an earlier run already flushed: the backfill
        # skips them via the skip set, so the class resumes at its
        # first unfinished team-season.  Blocked team-seasons are
        # NOT skipped - absent from the skip set, they are retried.
        done_ts = [k for k in (entry.get("team_seasons_done") or [])
                   if _parse_ts_key(k) is not None]
        blocked_ts = [k for k in (entry.get("team_seasons_blocked")
                                  or [])
                      if _parse_ts_key(k) is not None]
        skip_team_seasons = {_parse_ts_key(k) for k in done_ts}
        started = time.time()
        print(f"[maps-backfill] class {draft_year}: starting "
              f"(target + rush map recomposition"
              + (f"; {len(skip_team_seasons)} team-season(s) already "
                 f"complete" if skip_team_seasons else "")
              + ")")

        def _record_team_season(season, team, outcome,
                                _entry=entry, _done=done_ts,
                                _blocked=blocked_ts):
            """Persist one team-season's outcome the moment the
            backfill decides it: a kill after this point loses
            nothing already decided."""
            ts = _ts_key(season, team)
            if outcome == "flushed":
                if ts not in _done:
                    _done.append(ts)
                if ts in _blocked:
                    _blocked.remove(ts)
            else:
                if ts not in _blocked:
                    _blocked.append(ts)
            _entry["team_seasons_done"] = sorted(_done)
            _entry["team_seasons_blocked"] = sorted(_blocked)
            if _entry.get("status") != "done":
                _entry["status"] = "in_progress"
            progress[key] = _entry
            _save_progress(args.progress, progress)

        try:
            summary = ingestion.backfill_cfbd_targets_from_plays(
                draft_year, skip_team_seasons=skip_team_seasons,
                on_team_season_done=_record_team_season)
        except ingestion.CfbdBudgetExhausted as exc:
            entry.update({"status": "blocked_quota",
                          "detail": str(exc),
                          "at": int(started)})
            progress[key] = entry
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: CFBD budget "
                  f"exhausted ({exc}) - progress saved; re-run after "
                  f"the quota resets to continue with the remaining "
                  f"classes")
            return 3
        except Exception as exc:
            entry.update({"status": "failed",
                          "detail": f"{type(exc).__name__}: {exc}",
                          "at": int(started)})
            progress[key] = entry
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: FAILED - "
                  f"{type(exc).__name__}: {exc} (continuing with the "
                  f"next class; this one is not marked done)")
            continue
        blocked_now = summary.get("blocked_team_seasons") or []
        if blocked_now:
            # The per-team-season guard inside the backfill fired
            # for these team-seasons: their CFBD fetches failed and
            # were never recovered, so their buffered writes were
            # discarded while every clean team-season flushed.  Do
            # NOT mark the class done (a blocked team-season must
            # never pass for a complete one); stop here so a quota
            # wall is not burned across the remaining classes, and
            # let a re-run pick up exactly at the blocked
            # team-seasons - the flushed ones are skipped.
            entry.update({
                "status": "blocked_team_seasons",
                "detail": f"{len(blocked_now)} team-season(s) "
                          f"blocked on unrecovered CFBD fetch "
                          f"failures: "
                          + ", ".join(f"{t} {s}"
                                      for s, t in blocked_now[:5]),
                "at": int(started)})
            progress[key] = entry
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: BLOCKED - "
                  f"{len(blocked_now)} team-season(s) blocked on "
                  f"unrecovered CFBD fetch failures (their writes "
                  f"were discarded; flushed team-seasons stand). "
                  f"Progress saved; re-run after the quota resets.")
            return 3
        if summary.get("fetch_failures"):
            # A summary with failures but no per-team-season detail
            # (the pre-2027 class-level shape): the guard fired for
            # the class as a whole and nothing was written for it.
            entry.update({
                "status": "blocked_fetch_failures",
                "detail": f"{summary['fetch_failures']} CFBD "
                          f"fetch(es) failed during the class; no "
                          f"writes were made for it",
                "at": int(started)})
            progress[key] = entry
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: BLOCKED - "
                  f"{summary['fetch_failures']} CFBD fetch(es) failed "
                  f"during the class; no writes were made for it. "
                  f"Progress saved; re-run after the quota resets.")
            return 3
        unattempted = summary.get("unattempted_team_seasons") or []
        if unattempted:
            # In-scope team-seasons the crawl never reached (a time
            # budget cut it short): the class is not complete, and
            # the summary must not let it pass for one.
            entry.update({
                "status": "incomplete_team_seasons",
                "detail": f"{len(unattempted)} team-season(s) were "
                          f"never attempted this run",
                "at": int(started)})
            progress[key] = entry
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: INCOMPLETE "
                  f"- {len(unattempted)} team-season(s) were never "
                  f"attempted. Progress saved; re-run to finish.")
            return 3
        if (summary.get("teams", 0) > 0
                and summary.get("updated", 0) == 0
                and not summary.get("flushed_team_seasons")):
            # The class has stored team-seasons but the run flushed
            # and validated nothing at all: the plays could not be
            # fetched (quota wall or outage - _cfbd_get fails soft
            # to None, so this is the visible symptom).  Do NOT mark
            # the class done; stop here so the remaining classes are
            # not burned the same way, and let a re-run after the
            # reset pick up exactly at this class.
            entry.update({"status": "blocked_no_data",
                          "detail": "team-seasons in scope but zero "
                                    "validated rows derived",
                          "at": int(started)})
            progress[key] = entry
            _save_progress(args.progress, progress)
            print(f"[maps-backfill] class {draft_year}: BLOCKED - "
                  f"{summary.get('teams')} team-seasons in scope but "
                  f"zero validated rows derived (likely CFBD quota). "
                  f"Progress saved; re-run after the quota resets.")
            return 3
        entry.update({
            "status": "done",
            "targets_updated": summary.get("updated"),
            "team_seasons": summary.get("teams"),
            "by_season": summary.get("by_season"),
            "seconds": round(time.time() - started, 1),
            "at": int(started),
        })
        entry.setdefault("team_seasons_done", sorted(done_ts))
        entry["team_seasons_blocked"] = []
        progress[key] = entry
        _save_progress(args.progress, progress)
        print(f"[maps-backfill] class {draft_year}: done - {summary}")

    done = [y for y in classes
            if (progress.get(str(y)) or {}).get("status") == "done"]
    print(f"[maps-backfill] finished: {len(done)}/{len(classes)} "
          f"classes done: {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
