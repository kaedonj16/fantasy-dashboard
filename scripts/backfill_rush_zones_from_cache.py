#!/usr/bin/env python3
"""
Backfill prospect RUSH-zone splits (the run map) from the CFBD
responses already sitting in the persistent store
(cfbd_response_cache) - no network.

The rush derivation lives inside the play-by-play targets parse
(ingestion.fetch_cfbd_targets_from_plays, rush_sink), and this
script drives it CACHE-ONLY: CFBD_PERSIST_STORE=1 makes _cfbd_get
consult the store before any network call, and CFBD_CALL_BUDGET=0
makes the first would-be network call raise before it is made, so a
team-season whose plays / roster / box scores are not all cached
simply derives nothing instead of spending quota.  Every game is
held to the same validation as a live fetch (derived receptions
must equal the box score, named coverage gate, AND derived rushing
must reconcile with the box rushing CAR/YDS exactly - sacks folded
onto the sacked player's line, kneel-downs onto the box's TEAM
line, both derived from the plays), so only honestly
validated games contribute splits.

Compositions here are adopt_stored=False (cache alone, from
scratch), and the fetch's targets bookkeeping writers
(_record_team_targets, _mark_weeks_fetched) are neutralized for the
run: a partial cache composition must never rewrite the stored
target totals or week marks.  Only rush rows are ever written, and
only with --write; a player-season whose stored rush coverage
already covers MORE games than the cache composition is left
untouched.

Usage:
DATABASE_URL=<url> python3 scripts/backfill_rush_zones_from_cache.py
        --draft-year 2027 [--draft-year 2026] [--write]
        [--player "bo jackson"]

Dry-run by default: prints how many prospect player-seasons gain
rush data from cache alone, per class and in total.
"""

import argparse
import json
import os
import sys

# Cache-only discipline must be in place BEFORE ingestion is imported
# (CFBD_KEY is read at import time; the store flags are read per call).
os.environ["CFBD_PERSIST_STORE"] = "1"
os.environ["CFBD_CALL_BUDGET"] = "0"
os.environ.setdefault("CFBD_API_KEY", "cache-only-no-network")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_building.rookie_pipeline import ingestion  # noqa: E402


def _cached_plays_scope():
    """teams_by_year from the /plays keys present in the store."""
    teams_by_year = {}
    with ingestion._persist_connect() as conn:
        with conn.cursor() as cur:
            ingestion._persist_ensure_table(cur)
            cur.execute(
                "SELECT cache_key FROM cfbd_response_cache "
                "WHERE cache_key LIKE '/plays|%'")
            keys = [r[0] for r in cur.fetchall()]
    for key in keys:
        try:
            params = json.loads(key.split("|", 1)[1])
        except Exception:
            continue
        team = params.get("team")
        year = params.get("year")
        if team and year:
            teams_by_year.setdefault(int(year), set()).add(str(team))
    return {yr: sorted(ts) for yr, ts in sorted(teams_by_year.items())}


def _class_name_keys(draft_year):
    """Prospect name keys with a stored source row, for one class."""
    from dashboard_services.db import get_conn

    prefix = ingestion._player_id_prefix(draft_year)
    names = set()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT player_id FROM rookie_prospect_source_data "
                "WHERE player_id LIKE %s", (prefix + "%",))
            for row in cur.fetchall():
                pid = row["player_id"] if isinstance(row, dict) else row[0]
                name = ingestion._name_key_from_player_id(pid, draft_year)
                if name:
                    names.add(name)
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draft-year", type=int, action="append", required=True,
                    help="draft class year (repeatable)")
    ap.add_argument("--write", action="store_true",
                    help="persist rush rows (default: dry-run)")
    ap.add_argument("--player", default=None,
                    help="also print this player's collected rush splits "
                         "(name_lower, e.g. \"bo jackson\")")
    args = ap.parse_args()

    if not os.environ.get("DATABASE_URL"):
        print("DATABASE_URL is not set - the persistent store and the "
              "rush tables both live in Postgres. Aborting.")
        return 2

    scope = _cached_plays_scope()
    n_team_seasons = sum(len(v) for v in scope.values())
    print(f"[rush-cache] cached /plays scope: {n_team_seasons} "
          f"team-seasons across {len(scope)} seasons "
          f"({', '.join(str(y) for y in scope)})")
    if not scope:
        print("[rush-cache] no cached /plays payloads - nothing to derive")
        return 0

    # A partial cache composition must never touch targets bookkeeping.
    ingestion._record_team_targets = lambda *a, **k: None
    ingestion._mark_weeks_fetched = lambda *a, **k: None

    grand_total = 0
    for draft_year in args.draft_year:
        collected = {}  # (name, season) -> {"cells": {...}, "games": n, "total": n}

        def _collect(season, team, zones_by_name, coverage_by_name):
            for name, cells in (zones_by_name or {}).items():
                if not cells:
                    continue
                key = (name, int(season))
                entry = collected.setdefault(
                    key, {"cells": {}, "games": 0, "total": 0})
                for direction, (c, y) in cells.items():
                    acc = entry["cells"].setdefault(direction, [0, 0])
                    acc[0] += c
                    acc[1] += y
                cov = (coverage_by_name or {}).get(name) or {}
                entry["games"] += int(cov.get("games_covered", 0))
                entry["total"] += int(cov.get("total", 0))

        ingestion.fetch_cfbd_targets_from_plays(
            draft_year, scope, adopt_stored=False, rush_sink=_collect)

        prospects = _class_name_keys(draft_year)
        gained = {k: v for k, v in collected.items() if k[0] in prospects}
        print(f"[rush-cache] class {draft_year}: {len(gained)} prospect "
              f"player-seasons gain rush data from cache alone")
        grand_total += len(gained)

        if args.player:
            for (name, season), entry in sorted(gained.items()):
                if name != args.player:
                    continue
                classified = sum(c for c, _y in entry["cells"].values())
                print(f"[rush-cache] {name} {season}: "
                      f"games_covered={entry['games']} "
                      f"classified={classified} total={entry['total']}")
                for direction in sorted(entry["cells"]):
                    c, y = entry["cells"][direction]
                    print(f"    {direction:<7} carries={c} yards={y}")

        if args.write:
            existing = ingestion._get_existing_rush_zone_coverage(
                draft_year, sorted({s for _n, s in gained}))
            written = skipped = 0
            for (name, season), entry in sorted(gained.items()):
                cov = {
                    "games_covered": entry["games"],
                    "classified": sum(
                        c for c, _y in entry["cells"].values()),
                    "total": entry["total"],
                }
                prev = (existing.get(name, {}).get(season) or {})
                if int(prev.get("games_covered", 0)) > cov["games_covered"]:
                    skipped += 1
                    continue
                cells = {d: (v[0], v[1])
                         for d, v in entry["cells"].items()}
                written += ingestion._write_player_rush_zones(
                    draft_year, season, {name: cells}, {name: cov})
            print(f"[rush-cache] class {draft_year}: wrote {written} "
                  f"player-seasons, skipped {skipped} already covered "
                  f"by more games")

    print(f"[rush-cache] TOTAL: {grand_total} prospect player-seasons "
          f"gain rush data from cache alone"
          + ("" if args.write else " (dry-run, nothing written)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
