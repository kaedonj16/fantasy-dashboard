#!/usr/bin/env python3
"""Recompute stored rookie archetype labels with the current classifier.

The prospect modal serves the STORED rookie_rankings label
(rookie_api._get_prospect_detail: the stored label wins; the
serve-time fallback fires only when it is NULL). The 2026-12-10
archetype audit fixes (R1 Developmental cap, R2 descriptor
vocabulary and spec corrections, R4 TE confidence threshold,
R5 Distributor bar) therefore
change nothing a user sees until the stored labels are recomputed.
This script is that post-merge step: it reclassifies every
rookie_rankings row from its stored season lines and profile,
exactly as the serve-time fallback assembles them
(rookie_prospects weight/age + athleticism-table forty,
placeholder-filtered source seasons), and updates the three
archetype columns where the result differs.

Rules:
  * Grades are never touched: classify_archetype is label-only and
    this script writes only archetype / archetype_receipt /
    archetype_confidence.
  * A row whose recompute returns no label keeps its stored label
    only when the stored label is also empty; a recompute that
    resolves to None over a stored label CLEARS the stored label
    (the classifier's omission is the verdict) - such rows are
    listed individually in the plan.
  * Dry-run by default: prints every planned change and writes
    nothing. Pass --write to apply. Idempotent: a second run plans
    zero updates.

    python scripts/recompute_archetype_labels.py           # dry run
    python scripts/recompute_archetype_labels.py --write   # apply
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("PROSPECT_MODEL", "v3")

SEASON_COLS = (
    "season", "games_played", "team", "conference",
    "pass_yards", "pass_tds", "pass_attempts", "completions",
    "interceptions", "rush_attempts", "rush_yards", "rush_tds",
    "receptions", "targets", "receiving_yards", "receiving_tds",
    "dominator_rating", "market_share_yards", "market_share_tds",
    "yds_per_carry", "yds_per_reception", "yds_per_attempt",
    "completion_pct", "td_int_ratio", "team_pass_yards",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true",
                    help="apply the planned updates (default: dry run)")
    args = ap.parse_args()

    from psycopg.rows import dict_row
    import psycopg

    from dashboard_services.rookie_api import _drop_placeholder_seasons
    from data_building.rookie_pipeline.prospect_archetypes import (
        classify_archetype,
    )

    url = os.environ["DATABASE_URL"]
    with psycopg.connect(url, row_factory=dict_row) as conn:
        rankings = conn.execute(
            "SELECT player_id, draft_class_year, archetype,"
            " archetype_receipt, archetype_confidence"
            " FROM rookie_rankings ORDER BY player_id").fetchall()
        prospects = {
            r["player_id"]: r for r in conn.execute(
                "SELECT player_id, name, position, weight_lbs, age"
                " FROM rookie_prospects").fetchall()}
        forty = {
            r["player_id"]: r.get("forty_yard") for r in conn.execute(
                "SELECT player_id, forty_yard"
                " FROM rookie_prospect_athleticism").fetchall()}
        seasons = {}
        for r in conn.execute(
                "SELECT player_id, source, " + ", ".join(SEASON_COLS)
                + " FROM rookie_prospect_source_data"
                " ORDER BY season").fetchall():
            seasons.setdefault(r["player_id"], []).append(dict(r))

        plan = []
        for row in rankings:
            pid = row["player_id"]
            p = prospects.get(pid) or {}
            kept = _drop_placeholder_seasons(
                [dict(s) for s in seasons.get(pid) or []])
            for s in kept:
                s.pop("source", None)
            out = classify_archetype(
                p.get("position") or "", kept,
                profile={"weight_lbs": p.get("weight_lbs"),
                         "forty_yard": forty.get(pid),
                         "age": p.get("age")})
            new = (out.get("archetype"), out.get("archetype_receipt"),
                   out.get("archetype_confidence"))
            old = (row.get("archetype"), row.get("archetype_receipt"),
                   row.get("archetype_confidence"))
            if new != old:
                plan.append((pid, p.get("name"), p.get("position"),
                             old, new, out.get("omission_reason")))

        print(f"{len(rankings)} stored rows; {len(plan)} would change")
        for pid, name, pos, old, new, reason in plan:
            print(f"  {name} ({pos}, {pid}):")
            print(f"    label:      {old[0]!r} -> {new[0]!r}"
                  + (f"  [omission: {reason}]" if reason else ""))
            print(f"    confidence: {old[2]!r} -> {new[2]!r}")
            print(f"    receipt:    {old[1]!r} -> {new[1]!r}")
        if not args.write:
            print("dry run - nothing written (pass --write to apply)")
            return 0
        with conn.cursor() as cur:
            for pid, _name, _pos, _old, new, _reason in plan:
                cur.execute(
                    "UPDATE rookie_rankings SET archetype = %s,"
                    " archetype_receipt = %s,"
                    " archetype_confidence = %s WHERE player_id = %s",
                    (new[0], new[1], new[2], pid))
        conn.commit()
        print(f"wrote {len(plan)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
