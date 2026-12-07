"""Backfill missing ESPN headshots on rookie_prospects rows.

Why this exists: the rookie pipeline only resolves headshots for the
prospects in its own ingestion set on a full run. Prospects who reach
the board through the stats/featured path (e.g. Collin Dixon, 2027,
whose stored headshot_url is NULL even though ESPN's Illinois roster
carries his photo, athlete 4923226) never pass through that fill, so
their prospect modal falls back to the initials tile forever.

This script takes every rookie_prospects row with headshot_url NULL,
runs the same ESPN roster matcher the pipeline uses
(fetch_espn_headshots_via_roster: team roster -> normalized name), and
writes the resolved URLs. Unresolved names are reported, never faked.

Usage:
    python scripts/backfill_prospect_headshots.py [--year 2027] [--apply]

Dry-run by default; --apply writes. Fails closed with no DATABASE_URL.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", type=int, default=None,
                    help="Only this draft class year (default: all years)")
    ap.add_argument("--apply", action="store_true",
                    help="Write the resolved URLs (default is dry-run)")
    args = ap.parse_args()

    if not os.getenv("DATABASE_URL", "").strip():
        print("[headshot backfill] DATABASE_URL is not set - aborting")
        return 1

    from dashboard_services.db import get_conn
    from data_building.rookie_pipeline.espn_scraper import (
        fetch_espn_headshots_via_roster,
    )

    sql = ("SELECT player_id, name, school, draft_class_year "
           "FROM rookie_prospects WHERE headshot_url IS NULL")
    params: list = []
    if args.year:
        sql += " AND draft_class_year = %s"
        params.append(args.year)
    sql += " ORDER BY draft_class_year, name"

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()]

    if not rows:
        print("[headshot backfill] no prospects are missing a headshot")
        return 0

    print(f"[headshot backfill] {len(rows)} prospects missing a headshot")
    hs_map = fetch_espn_headshots_via_roster(rows)

    resolved, unresolved = [], []
    for r in rows:
        url = hs_map.get((r["name"] or "").lower().strip())
        (resolved if url else unresolved).append((r, url))

    for r, url in resolved:
        print(f"  resolved  {r['name']} ({r['school']}, "
              f"{r['draft_class_year']}): {url}")
    for r, _ in unresolved:
        print(f"  NO MATCH  {r['name']} ({r['school']}, "
              f"{r['draft_class_year']})")

    if not args.apply:
        print(f"[headshot backfill] dry-run: {len(resolved)} resolvable, "
              f"{len(unresolved)} unmatched; re-run with --apply to write")
        return 0

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE rookie_prospects SET headshot_url = %s "
                "WHERE player_id = %s AND headshot_url IS NULL",
                [(url, r["player_id"]) for r, url in resolved],
            )
        conn.commit()
    print(f"[headshot backfill] wrote {len(resolved)} headshots, "
          f"{len(unresolved)} still unmatched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
