"""Backfill the PFR legs on stored 2025 advanced-metrics rows.

The 2025 season snapshots in prod were written before the PFR merges
(_merge_pfr_contact_yards, _merge_pfr_rec_broken_tackles,
_merge_pfr_catchable) reliably filled their columns, so the PFR legs are
NULL on every 2025 row: ybc_per_carry, yac_per_carry, avoided_tackles,
catchable_pass_pct and rec_broken_tackles_per_reception. Until this runs,
the composite scores that need a PFR leg (RB Creation, RB Blocking
Context, Passing Efficiency, Receiving Efficiency) return empty pools
for 2025, and the leg metrics themselves show nothing for that season.

The script rebuilds the season usage map from Sleeper weekly stats,
re-runs the pipeline's own three PFR merges over it (they only fill
missing values and never clobber), and writes the resulting leg values
onto each player's newest stored row for the season, only where the
stored value is still NULL. Coalesced reads (leaderboard snapshot,
metric ranks, player payloads) take the latest non-null value per
column, so filling the newest row is sufficient.

Dry-run by default: prints how many players would gain each leg.
Pass --apply to write. Re-running is safe.

Run with: python -m scripts.backfill_pfr_legs_2025 [--season 2025] [--apply]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard_services.db import get_conn
from data_building.advanced_metrics import (
    _merge_pfr_catchable,
    _merge_pfr_contact_yards,
    _merge_pfr_rec_broken_tackles,
)

LEG_COLUMNS = (
    "ybc_per_carry",
    "yac_per_carry",
    "avoided_tackles",
    "catchable_pass_pct",
    "rec_broken_tackles_per_reception",
)


def backfill(season: int, apply: bool) -> None:
    from data_building.external_data.sleeper_usage import (
        build_usage_map_for_season,
    )

    usage_map = build_usage_map_for_season(season, range(1, 19)) or {}
    print(f"usage map: {len(usage_map)} players for {season}")
    n_contact = _merge_pfr_contact_yards(usage_map, season, 18)
    n_rbt = _merge_pfr_rec_broken_tackles(usage_map, season, 18)
    n_catch = _merge_pfr_catchable(usage_map, season, 18)
    print(f"PFR merges filled: contact {n_contact}, rec broken tackles "
          f"{n_rbt}, catchable {n_catch}")

    with get_conn() as conn:
        rows = conn.execute("""
            SELECT DISTINCT ON (player_id) id, player_id,
                   ybc_per_carry, yac_per_carry, avoided_tackles,
                   catchable_pass_pct, rec_broken_tackles_per_reception
            FROM player_advanced_metrics
            WHERE season = %s
            ORDER BY player_id, as_of_date DESC NULLS LAST, id DESC
        """, (season,)).fetchall()

    updates = []
    gained = {c: 0 for c in LEG_COLUMNS}
    for row in rows:
        usage = usage_map.get(str(row["player_id"])) or {}
        sets = {}
        for col in LEG_COLUMNS:
            if row[col] is None and usage.get(col) is not None:
                sets[col] = usage[col]
                gained[col] += 1
        if sets:
            updates.append((row["id"], sets))

    print(f"stored rows: {len(rows)}; players gaining at least one leg: "
          f"{len(updates)}")
    for col in LEG_COLUMNS:
        print(f"  {col}: {gained[col]} players")

    if not apply:
        print("DRY RUN: no writes. Re-run with --apply to write.")
        return
    with get_conn() as conn:
        for row_id, sets in updates:
            assignments = ", ".join(f"{c} = %s" for c in sets)
            conn.execute(
                f"UPDATE player_advanced_metrics SET {assignments} "
                "WHERE id = %s",
                (*sets.values(), row_id),
            )
        conn.commit()
    print(f"applied updates to {len(updates)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--apply", action="store_true",
                        help="write changes (default is a dry run)")
    args = parser.parse_args()
    backfill(args.season, args.apply)
