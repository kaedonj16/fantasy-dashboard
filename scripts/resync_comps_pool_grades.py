#!/usr/bin/env python3
"""Re-sync the comparables pool's grades to the archive's 3.27 finals.

The comparables pool (historical_prospect_grades) still carries
legacy-scale prospect_score values: 2,397 of its 2,400 persons differ
from the grades stored in prospect_class_archive (the 3.27 finals the
past-class boards serve). DeVonta Smith sits at 35.13 in the pool
against 90.82 in the archive. The /comparables route pre-filters the
pool at prospect_score ±10 around the REQUESTING player's
current-scale grade, so for any player graded on the current scale
the band selects the wrong slice of the pool.

This script overwrites each pool person's prospect_score with his
archive grade. Person identity is the December dedupe key —
rookie_api._comp_person_key: (normalized name, draft class year) —
reused, not reinvented. Rules:

  * A pool person matched to exactly one archive person gets the
    archive grade on every pool row he owns. Duplicate-person pool
    rows (the pool still carries a few persons twice under id/school
    variants) are REPORTED, never merged or deleted; each duplicate
    row still receives the person's one true grade, so the rows stop
    disagreeing with each other.
  * A pool person with no archive match is left untouched and listed.
  * An archive key shared by two positions (same normalized name and
    class at two positions) is disambiguated by the pool row's own
    position; a pool row whose position matches neither is ambiguous
    and skipped, listed.

Dry-run by default: prints the plan and the before/after grade
distribution, writes nothing. Pass --write to apply. Idempotent: a
second run finds every matched grade already equal and plans zero
updates.

    python scripts/resync_comps_pool_grades.py           # dry run
    python scripts/resync_comps_pool_grades.py --write   # apply
"""

import argparse
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard_services.rookie_api import _normalize_player_name


# ── Person identity (the December dedupe key) ─────────────────────

def person_key(name: Any, draft_class_year: Any):
    """(normalized name, class year) — rookie_api._comp_person_key's
    identity, applied to either store's row shape."""
    try:
        year = int(draft_class_year) if draft_class_year is not None else None
    except (TypeError, ValueError):
        year = None
    return (_normalize_player_name(name or ""), year)


def _pool_key(row: Dict[str, Any]):
    return person_key(row.get("name"), row.get("draft_class_year"))


def _archive_key(row: Dict[str, Any]):
    return person_key(row.get("player_name"), row.get("draft_class_year"))


def _grade(row: Dict[str, Any]) -> Optional[float]:
    v = row.get("prospect_score")
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ── The plan (pure; shared by the CLI and the tests) ──────────────

def plan_resync(pool_rows: List[Dict[str, Any]],
                archive_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Diff the pool against the archive. Returns:

      updates:    [{player_id, name, draft_class_year, old_grade,
                    new_grade}] — one per pool ROW whose grade changes
      in_sync:    count of matched pool rows already at the archive
                    grade (idempotency witness)
      unmatched:  [{name, draft_class_year, rows}] — pool persons with
                    no archive person; left untouched
      duplicates: [{name, draft_class_year, player_ids}] — persons
                    owning >1 pool row; reported, never merged
      ambiguous:  [{name, draft_class_year, player_id, positions}] —
                    pool rows whose person key hits archive rows at
                    2+ positions, none of them the row's own position
    """
    archive_by_key: Dict[Any, List[Dict[str, Any]]] = {}
    for r in archive_rows:
        if _grade(r) is None:
            continue
        archive_by_key.setdefault(_archive_key(r), []).append(r)

    pool_by_key: Dict[Any, List[Dict[str, Any]]] = {}
    for r in pool_rows:
        pool_by_key.setdefault(_pool_key(r), []).append(r)

    updates: List[Dict[str, Any]] = []
    in_sync = 0
    unmatched: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    ambiguous: List[Dict[str, Any]] = []

    for key, rows in sorted(pool_by_key.items(),
                            key=lambda kv: (kv[0][1] or 0, kv[0][0])):
        name, year = key
        if len(rows) > 1:
            duplicates.append({
                "name": name, "draft_class_year": year,
                "player_ids": [r.get("player_id") for r in rows],
            })
        arch = archive_by_key.get(key) or []
        if not arch:
            unmatched.append({
                "name": name, "draft_class_year": year, "rows": len(rows),
            })
            continue
        for r in rows:
            target = None
            if len(arch) == 1:
                target = arch[0]
            else:
                pos = (r.get("position") or "").upper()
                same_pos = [a for a in arch
                            if (a.get("position") or "").upper() == pos]
                # Name-form variants of one man can normalize to the
                # same key at the same position; when every candidate
                # carries the same grade the choice cannot matter.
                cands = same_pos if same_pos else arch
                if len({ _grade(a) for a in cands }) == 1 and same_pos:
                    target = same_pos[0]
            if target is None:
                ambiguous.append({
                    "name": name, "draft_class_year": year,
                    "player_id": r.get("player_id"),
                    "positions": sorted(
                        {(a.get("position") or "").upper() for a in arch}),
                })
                continue
            new_grade = _grade(target)
            old_grade = _grade(r)
            if old_grade is not None and abs(old_grade - new_grade) < 1e-9:
                in_sync += 1
                continue
            updates.append({
                "player_id": r.get("player_id"),
                "name": r.get("name"),
                "draft_class_year": year,
                "old_grade": old_grade,
                "new_grade": new_grade,
            })

    return {
        "updates": updates,
        "in_sync": in_sync,
        "unmatched": unmatched,
        "duplicates": duplicates,
        "ambiguous": ambiguous,
        "pool_persons": len(pool_by_key),
        "pool_rows": len(pool_rows),
    }


def distribution(grades: List[float]) -> Dict[str, Any]:
    """Before/after summary over the pool's non-null grades."""
    vals = sorted(g for g in grades if g is not None)
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "min": round(vals[0], 2),
        "max": round(vals[-1], 2),
        "ge_70": sum(1 for v in vals if v >= 70),
        "ge_90": sum(1 for v in vals if v >= 90),
    }


def execute_resync(pool_rows, archive_rows, write: bool, apply_fn=None):
    """Plan, optionally apply, and summarize. apply_fn(updates) is the
    only write path; dry-run never calls it."""
    plan = plan_resync(pool_rows, archive_rows)
    before = distribution([_grade(r) for r in pool_rows])
    new_by_id = {u["player_id"]: u["new_grade"] for u in plan["updates"]}
    after_rows = [
        {**r, "prospect_score": new_by_id.get(r.get("player_id"),
                                              r.get("prospect_score"))}
        for r in pool_rows
    ]
    after = distribution([_grade(r) for r in after_rows])
    applied = 0
    if write and plan["updates"]:
        if apply_fn is None:
            raise ValueError("--write needs an apply function")
        applied = apply_fn(plan["updates"])
    return {**plan, "before": before, "after": after, "applied": applied}


# ── DB side ───────────────────────────────────────────────────────

def _load_pool_rows(conn) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT player_id, name, position, draft_class_year, prospect_score "
        "FROM historical_prospect_grades"
    ).fetchall()
    return [dict(r) for r in rows]


def _load_archive_rows(conn) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT player_name, position, draft_class_year, prospect_score "
        "FROM prospect_class_archive"
    ).fetchall()
    return [dict(r) for r in rows]


def _apply_updates(conn, updates) -> int:
    n = 0
    with conn.cursor() as cur:
        for u in updates:
            cur.execute(
                "UPDATE historical_prospect_grades SET prospect_score = %s "
                "WHERE player_id = %s",
                (u["new_grade"], u["player_id"]),
            )
            n += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    conn.commit()
    return n


def _print_report(result: Dict[str, Any], write: bool) -> None:
    mode = "WRITE" if write else "DRY RUN (nothing written)"
    print(f"[comps-resync] {mode}")
    print(f"[comps-resync] pool: {result['pool_rows']} rows, "
          f"{result['pool_persons']} persons")
    print(f"[comps-resync] grade updates planned: "
          f"{len(result['updates'])} rows "
          f"({result['in_sync']} matched rows already in sync)")
    for u in result["updates"][:25]:
        print(f"    {u['name']} ({u['draft_class_year']}): "
              f"{u['old_grade']} -> {u['new_grade']}")
    if len(result["updates"]) > 25:
        print(f"    … and {len(result['updates']) - 25} more")
    print(f"[comps-resync] unmatched persons (left untouched): "
          f"{len(result['unmatched'])}")
    for u in result["unmatched"]:
        print(f"    {u['name']} ({u['draft_class_year']}): {u['rows']} row(s)")
    print(f"[comps-resync] duplicate persons (reported, NOT merged): "
          f"{len(result['duplicates'])}")
    for d in result["duplicates"]:
        print(f"    {d['name']} ({d['draft_class_year']}): "
              f"{', '.join(str(p) for p in d['player_ids'])}")
    print(f"[comps-resync] ambiguous rows (skipped): "
          f"{len(result['ambiguous'])}")
    for a in result["ambiguous"]:
        print(f"    {a['name']} ({a['draft_class_year']}) "
              f"{a['player_id']}: archive positions {a['positions']}")
    print(f"[comps-resync] pool grade distribution before: {result['before']}")
    print(f"[comps-resync] pool grade distribution after:  {result['after']}")
    if write:
        print(f"[comps-resync] rows written: {result['applied']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-sync historical_prospect_grades prospect_score "
                    "values to the prospect_class_archive 3.27 finals.")
    parser.add_argument("--write", action="store_true",
                        help="Apply the updates (default: dry run).")
    args = parser.parse_args(argv)

    if not os.environ.get("DATABASE_URL"):
        print("[comps-resync] FAIL CLOSED: DATABASE_URL not set in the "
              "environment; nothing was written.")
        return 2

    from dashboard_services.db import get_conn
    with get_conn() as conn:
        pool_rows = _load_pool_rows(conn)
        archive_rows = _load_archive_rows(conn)
        result = execute_resync(
            pool_rows, archive_rows, write=args.write,
            apply_fn=(lambda ups: _apply_updates(conn, ups))
            if args.write else None,
        )
    _print_report(result, write=args.write)
    return 0


if __name__ == "__main__":
    sys.exit(main())
