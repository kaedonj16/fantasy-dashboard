#!/usr/bin/env python3
"""Seed cfbd_response_cache with CFBD /stats/player/season responses.

fetch_cfbd_college_stats — the read the reference-population /
archive build grades historical classes from — pulls each season's
combined player season stats from the persistent response store
under '/stats/player/season|{"seasonType":"both","year":YYYY}'.
The store only ever holds endpoints something actually fetched with
the store on, and the combined payloads for 2016-2026 were never
among them: only the 2012-2015 rows are stored, so grading an
archive class re-buys a decade of immutable payloads (or grades
without them once the CFBD quota is gone). The payloads are
multi-MB, so the fetch has to happen in an environment that can
write them to the store — the pipeline's own, not a remote client.

The seed logic itself lives in
ingestion.ensure_cfbd_season_stats_cache and the staged pipeline
runs it automatically as a fail-soft Stage 0 on every run, so the
store seeds itself and this script is only the manual path (a
dry-run look, a single --year, or an out-of-band repair). One
network call per season, ever: each season is fetched through
ingestion._cfbd_get with the persistent store on, which saves the
response under the canonical store key. A re-run is a store hit per
season and buys nothing. Past-season stats are immutable, so the
seeded rows never go stale.

Seasons default to every season present in
rookie_prospect_source_data — the same chartable set the /games
seed covers. --year (repeatable) overrides the set explicitly.

Requires DATABASE_URL and CFBD_API_KEY in the environment (the
same pair the pipeline runs with). Dry-run by default: prints the
plan and which seasons are already stored. Pass --write to fetch.

    python scripts/seed_cfbd_season_stats_cache.py            # dry run
    python scripts/seed_cfbd_season_stats_cache.py --write    # seed
    python scripts/seed_cfbd_season_stats_cache.py --write --year 2020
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

    seasons = (sorted(set(args.year)) if args.year
               else ingestion.chartable_seasons())
    if not seasons:
        print("No seasons to seed.")
        return 0

    results = ingestion.ensure_cfbd_season_stats_cache(
        seasons, write=args.write)
    failures = 0
    for season in seasons:
        info = results.get(season) or {"status": "failed", "rows": None}
        key = ingestion._cfbd_store_key(
            "/stats/player/season",
            {"year": season, "seasonType": "both"})
        status = info["status"]
        if status == "stored":
            print(f"{season}: already stored ({info['rows']} rows) "
                  f"— {key}")
        elif status == "fetched":
            print(f"{season}: stored {info['rows']} rows — {key}")
        elif status == "missing":
            print(f"{season}: MISSING — would fetch "
                  f"/stats/player/season?year={season}&seasonType=both "
                  f"and store as {key}")
        else:
            failures += 1
            print(f"{season}: FETCH FAILED (nothing stored)")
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
