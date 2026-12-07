#!/usr/bin/env python3
"""Seed cfbd_response_cache with CFBD /games responses (per season).

The Film Room's Add Game opponent picker (dashboard_services
.film_room.get_schedule) serves a player's real opponents and dates
from the CFBD /games responses held in the persistent response
store. That store only ever holds endpoints something actually
fetched, and nothing in the pipeline fetches /games — the pipeline
buys /games/players, /plays and /stats/*, never the schedule
endpoint itself — so until this seed runs, the store holds no
'/games|{...}' row for any season and the picker falls back to the
generic team list for EVERY player, live or archive.

One network call per season, ever: each season is fetched through
ingestion._cfbd_get with the persistent store on, which saves the
response under the canonical store key '/games|{"year":YYYY}' (the
key the reader's LIKE '/games|%' scan matches). A re-run is a store
hit per season and buys nothing. Past-season schedules are
immutable, so the seeded rows never go stale; a new college season
only needs one more run (or one --year) once it is played.

Seasons default to every season present in
rookie_prospect_source_data — exactly the seasons chartable
players have stored lines for, so the seed covers every season the
picker can be asked about and no others. --year (repeatable)
overrides the set explicitly.

Requires DATABASE_URL and CFBD_API_KEY in the environment (the
same pair the pipeline runs with). Dry-run by default: prints the
plan and which seasons are already stored. Pass --write to fetch.

    python scripts/seed_cfbd_games_cache.py            # dry run
    python scripts/seed_cfbd_games_cache.py --write    # seed
    python scripts/seed_cfbd_games_cache.py --write --year 2025
"""

import argparse
import os
import sys
from pathlib import Path

# The persistent store is opt-in per process; turn it on BEFORE the
# pipeline module is imported so every fetch below is stored.
os.environ["CFBD_PERSIST_STORE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_building.rookie_pipeline import ingestion  # noqa: E402


def _stored_seasons() -> list[int]:
    """Every season with a stored prospect season line."""
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT season FROM rookie_prospect_source_data "
                "WHERE season IS NOT NULL ORDER BY season")
            return [int(r["season"] if isinstance(r, dict) else r[0])
                    for r in cur.fetchall()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true",
                    help="perform the fetches (default: dry run)")
    ap.add_argument("--year", type=int, action="append", default=None,
                    help="season to seed (repeatable); default: every "
                         "season present in rookie_prospect_source_data")
    args = ap.parse_args()

    if not os.environ.get("DATABASE_URL"):
        print("DATABASE_URL is not set; the persistent store needs it.")
        return 2
    if not os.environ.get("CFBD_API_KEY"):
        print("CFBD_API_KEY is not set; there is nothing to fetch with.")
        return 2

    seasons = sorted(set(args.year)) if args.year else _stored_seasons()
    if not seasons:
        print("No seasons to seed.")
        return 0

    failures = 0
    for season in seasons:
        key = ingestion._cfbd_store_key("/games", {"year": season})
        stored = ingestion._persist_lookup(key)
        if stored is not ingestion._STORE_MISS:
            n = len(stored) if isinstance(stored, list) else 0
            print(f"{season}: already stored ({n} games) — {key}")
            continue
        if not args.write:
            print(f"{season}: MISSING — would fetch /games?year={season} "
                  f"and store as {key}")
            continue
        data = ingestion._cfbd_get("/games", {"year": season})
        if not data:
            failures += 1
            print(f"{season}: FETCH FAILED (nothing stored)")
            continue
        print(f"{season}: stored {len(data)} games — {key}")
    print(f"network calls this run: {ingestion.CFBD_NETWORK_CALLS}, "
          f"store hits: {ingestion.CFBD_STORE_HITS}")
    if failures:
        print(f"{failures} season(s) failed; re-run to retry "
              "(stored seasons are skipped).")
        return 1
    if not args.write:
        print("Dry run only — pass --write to seed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
