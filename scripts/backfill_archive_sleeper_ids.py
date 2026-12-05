#!/usr/bin/env python3
"""Backfill prospect_class_archive.sleeper_id (migration 074).

The player modal is keyed by sleeper_id; the archive never had the
column, so no completed-class prospect record could join to an NFL
player profile. New archive rows get their id from
build_reference_population at assembly time; this script performs
the same join for the rows already stored (classes 2016-2026).

THE JOIN, and the guard that matters: a stored archive row carries
no gsis_id, so the row is first located in its OWN class's nflverse
draft record (scripts/backtest_prospect_model._load_draft_class —
the same loader the archive was built from), keyed by normalized
name + position WITHIN that class and accepted only when the key is
unique on the draft-record side. That lookup yields the player's
gsis_id, and the sleeper_id then comes ONLY from the nflverse
gsis->sleeper crosswalk (data_building.external_data.
nflverse_metrics._gsis_to_sleeper — the prospect_accuracy_report
pattern). Names are never matched against Sleeper's player pool:
name-only linking is the verified cause of the false namesake links
on the live side (a 2027 prospect carrying an NFL receiver's id,
another carrying a cornerback's). Anything that does not resolve
cleanly — no draft record, a non-unique draft-record key, no
crosswalk entry, or two archive persons resolving to the same
sleeper_id — is left NULL and listed in the report.

Dry-run by default: prints the census, writes nothing. Pass --write
to apply. Idempotent: rows already carrying a sleeper_id are counted
and skipped, so a re-run plans only what is still missing.

    python scripts/backfill_archive_sleeper_ids.py           # dry run
    python scripts/backfill_archive_sleeper_ids.py --write   # apply
    python scripts/backfill_archive_sleeper_ids.py --years 2021 2022
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard_services.rookie_api import _normalize_player_name


def _draft_key(name: Any, position: Any):
    return (_normalize_player_name(name or ""),
            (position or "").upper())


# ── The plan (pure; shared by the CLI and the tests) ──────────────

def plan_backfill(archive_rows: List[Dict[str, Any]],
                  draft_classes: Dict[int, List[Dict[str, Any]]],
                  gsis_to_sleeper: Dict[str, str]) -> Dict[str, Any]:
    """Resolve sleeper ids for the stored archive rows.

    draft_classes maps class year -> _load_draft_class rows
    ({name, position, gsis_id, ...}). Returns:

      updates:   [{player_name, position, draft_class_year, gsis_id,
                   sleeper_id}]
      already:   rows already carrying a sleeper_id
      no_record: rows with no unique draft record in their class
      ambiguous: rows whose (name, position) key hits 2+ draft
                 records in their class
      no_crosswalk: rows whose gsis_id the crosswalk does not carry
      conflicts: rows dropped because another archive person resolved
                 to the same sleeper_id
    """
    # Per class: (norm name, position) -> gsis_id, with collisions
    # tracked — a collided key can never identify one man.
    index: Dict[int, Dict[Any, Optional[str]]] = {}
    for year, entries in draft_classes.items():
        idx: Dict[Any, Optional[str]] = {}
        for e in entries:
            gid = (e.get("gsis_id") or "").strip()
            if not gid:
                continue
            key = _draft_key(e.get("name"), e.get("position"))
            if key in idx and idx[key] != gid:
                idx[key] = None  # ambiguous: two men, one key
            else:
                idx[key] = gid
        index[year] = idx

    updates: List[Dict[str, Any]] = []
    already = 0
    no_record: List[Dict[str, Any]] = []
    ambiguous: List[Dict[str, Any]] = []
    no_crosswalk: List[Dict[str, Any]] = []
    for r in archive_rows:
        if r.get("sleeper_id"):
            already += 1
            continue
        year = r.get("draft_class_year")
        try:
            year = int(year) if year is not None else None
        except (TypeError, ValueError):
            year = None
        idx = index.get(year) or {}
        key = _draft_key(r.get("player_name"), r.get("position"))
        if key not in idx:
            no_record.append(r)
            continue
        gid = idx[key]
        if gid is None:
            ambiguous.append(r)
            continue
        sid = gsis_to_sleeper.get(gid)
        if not sid:
            no_crosswalk.append(r)
            continue
        updates.append({
            "player_name": r.get("player_name"),
            "position": r.get("position"),
            "draft_class_year": year,
            "gsis_id": gid,
            "sleeper_id": str(sid),
        })

    # One sleeper_id, one person: if two archive rows resolve to the
    # same id, the join is wrong somewhere — drop both, list them.
    by_sid: Dict[str, List[Dict[str, Any]]] = {}
    for u in updates:
        by_sid.setdefault(u["sleeper_id"], []).append(u)
    conflicts: List[Dict[str, Any]] = []
    clean: List[Dict[str, Any]] = []
    for sid, us in by_sid.items():
        if len(us) > 1:
            conflicts.extend(us)
        else:
            clean.extend(us)

    return {
        "updates": clean,
        "already": already,
        "no_record": no_record,
        "ambiguous": ambiguous,
        "no_crosswalk": no_crosswalk,
        "conflicts": conflicts,
        "total": len(archive_rows),
    }


def execute_backfill(archive_rows, draft_classes, gsis_to_sleeper,
                     write: bool, apply_fn=None):
    """Plan, optionally apply. apply_fn(updates) is the only write
    path; dry-run never calls it."""
    plan = plan_backfill(archive_rows, draft_classes, gsis_to_sleeper)
    applied = 0
    if write and plan["updates"]:
        if apply_fn is None:
            raise ValueError("--write needs an apply function")
        applied = apply_fn(plan["updates"])
    return {**plan, "applied": applied}


# ── DB / feed side ────────────────────────────────────────────────

def _load_archive_rows(conn, years: Optional[List[int]]):
    where = ""
    params: tuple = ()
    if years:
        where = " WHERE draft_class_year = ANY(%s)"
        params = (list(years),)
    order = " ORDER BY draft_class_year, player_name"
    try:
        rows = conn.execute(
            "SELECT player_name, position, draft_class_year, sleeper_id "
            "FROM prospect_class_archive" + where + order,
            params).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        # Pre-migration-074 database: the column does not exist yet,
        # so every row is unlinked by definition. The dry-run census
        # (how many rows the crosswalk CAN join) is still meaningful
        # in exactly that state, so read the rows with a NULL id
        # instead of failing.
        try:
            conn.rollback()
        except Exception:
            pass
        rows = conn.execute(
            "SELECT player_name, position, draft_class_year, "
            "NULL AS sleeper_id FROM prospect_class_archive"
            + where + order, params).fetchall()
        return [dict(r) for r in rows]


def _apply_updates(conn, updates) -> int:
    n = 0
    with conn.cursor() as cur:
        for u in updates:
            cur.execute(
                "UPDATE prospect_class_archive SET sleeper_id = %s "
                "WHERE position = %s AND draft_class_year = %s "
                "AND player_name = %s AND sleeper_id IS NULL",
                (u["sleeper_id"], u["position"], u["draft_class_year"],
                 u["player_name"]),
            )
            n += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    conn.commit()
    return n


def _print_report(result: Dict[str, Any], write: bool) -> None:
    mode = "WRITE" if write else "DRY RUN (nothing written)"
    print(f"[archive-sleeper-backfill] {mode}")
    print(f"[archive-sleeper-backfill] archive rows: {result['total']}")
    print(f"[archive-sleeper-backfill] already linked: {result['already']}")
    print(f"[archive-sleeper-backfill] resolvable (crosswalk joins): "
          f"{len(result['updates'])}")
    for label in ("no_record", "ambiguous", "no_crosswalk", "conflicts"):
        rows = result[label]
        print(f"[archive-sleeper-backfill] {label}: {len(rows)}")
        for r in rows[:15]:
            print(f"    {r.get('player_name')} "
                  f"({r.get('position')}, {r.get('draft_class_year')})")
        if len(rows) > 15:
            print(f"    … and {len(rows) - 15} more")
    if write:
        print(f"[archive-sleeper-backfill] rows written: "
              f"{result['applied']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill prospect_class_archive.sleeper_id via "
                    "the nflverse gsis crosswalk (migration 074).")
    parser.add_argument("--write", action="store_true",
                        help="Apply the updates (default: dry run).")
    parser.add_argument("--years", nargs="+", type=int, default=None,
                        help="Restrict to these draft class years "
                             "(default: every stored class).")
    args = parser.parse_args(argv)

    if not os.environ.get("DATABASE_URL"):
        print("[archive-sleeper-backfill] FAIL CLOSED: DATABASE_URL "
              "not set in the environment; nothing was written.")
        return 2

    from dashboard_services.db import get_conn
    from scripts.backtest_prospect_model import _load_draft_class
    from data_building.external_data.nflverse_metrics import (
        _gsis_to_sleeper,
    )

    with get_conn() as conn:
        archive_rows = _load_archive_rows(conn, args.years)
    years = sorted({int(r["draft_class_year"]) for r in archive_rows
                    if r.get("draft_class_year") is not None})
    draft_classes = {y: _load_draft_class(y) for y in years}
    crosswalk = _gsis_to_sleeper() or {}

    if args.write:
        with get_conn() as conn:
            result = execute_backfill(
                archive_rows, draft_classes, crosswalk, write=True,
                apply_fn=lambda ups: _apply_updates(conn, ups))
    else:
        result = execute_backfill(
            archive_rows, draft_classes, crosswalk, write=False)
    _print_report(result, write=args.write)
    return 0


if __name__ == "__main__":
    sys.exit(main())
