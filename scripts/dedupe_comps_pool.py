#!/usr/bin/env python3
"""Merge the comparables pool's duplicate-person rows (2026-12-08).

historical_prospect_grades carries six players twice again (DJ Moore,
A.J. Brown, DK Metcalf, A.J. Dillon, Ja'Marr Chase, De'Von Achane) plus
one phantom person (the migration seed's "Jaylin Hyatt" row next to the
real Jalin Hyatt row). Full analysis:
~/workspace/prospect-runs/comps_pool_dedupe_2026-12-08.log

How they got there (proven from the code and the December backups):
the pool was seeded twice over — migration 013's identity seed (now
folded into migrations/000_baseline.sql) mints HIST ids in the
collapsed spelling (HIST_2018_DJ_MOORE for 'D.J. Moore'), while the
April backtest loader minted the punctuated spelling
(HIST_2018_D_J_MOORE) from its own name source. The upserts conflict
only on player_id, so both spellings inserted and coexisted. The
2026-12-04 dedupe deleted the 12 non-canonical rows (pool 2,686 ->
2,674, live-verified), but scripts/run_migrations.py re-executes
every migrations/*.sql file on every run, so the next migration pass
re-inserted exactly the seven deleted rows that exist in the seed —
the six collapsed-spelling twins (identity fields only, grade NULL)
and 'Jaylin Hyatt' — via the seed's ON CONFLICT DO NOTHING. The
2026-12-05 grade re-sync then stamped the six twins with the person's
true archive grade, leaving the pool at 2,681 rows / 2,675 persons
with seven NULL-or-shell rows where the count should have stayed
2,674. Jaylin Hyatt's shell was never graded (no archive person
matches the misspelling) and still carries a NULL grade.

What this script does, per pair:
  * Verifies the pair is in the expected state and REFUSES the whole
    run (nothing written) if it is not: both rows share one person
    identity and position, no third row shares the identity, the two
    grades agree (the twins carry the same true grade since the
    re-sync; a disagreement means the pool moved since the analysis),
    and the rows do not carry conflicting sleeper_ids.
  * Picks the canonical row by cascade — most non-null leg scores
    (the similarity engine runs on legs), then sleeper_id present,
    then headshot present, then fuller draft record, then player_id —
    and refuses if the cascade disagrees with the expected survivor
    recorded from the analysis (state changed; a human should look).
  * Merges: every NULL field on the canonical row is filled from the
    twin (never overwriting a canonical value; the canonical row
    keeps its own display name), prospect_nfl_outcomes rows are
    repointed from the twin id to the canonical id, then the twin
    row is deleted.

Dry-run by default: prints the full plan and writes nothing. Pass
--write to apply (one transaction). Idempotent: a pair whose twin is
already gone reports "already merged" and is skipped.

DURABILITY NOTE: this script fixes today's table, but the seed in
000_baseline.sql will resurrect the shells on the next migration
run. The permanent fix is migrations/085_comps_pool_dedupe.sql
(the same merge as SQL; migrations execute in filename order, so
085 re-applies the merge after the baseline re-seeds, every run).

    python scripts/dedupe_comps_pool.py           # dry run
    python scripts/dedupe_comps_pool.py --write   # apply
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard_services.rookie_api import _normalize_player_name

GRADE_TOL = 0.011

# Columns a merge may fill on the canonical row when it is NULL there
# and set on the twin. player_id / name / position / draft_class_year
# are identity (verified equal, never filled); prospect_score is
# excluded — the grade guard requires the grades to already agree.
FILL_COLUMNS = [
    "sleeper_id", "school", "tier", "tier_label", "overall_rank",
    "position_rank", "production_score", "efficiency_score",
    "age_score", "breakout_profile_score", "athleticism_score",
    "competition_score", "draft_capital_score", "confidence_score",
    "actual_pick", "actual_round", "actual_nfl_team", "headshot_url",
    "graded_at",
]

LEG_COLUMNS = [
    "production_score", "efficiency_score", "breakout_profile_score",
    "competition_score", "athleticism_score", "age_score",
]

# (person label, expected canonical id, twin id, grade rule, identity)
# grade rule "equal": both grades non-null and within GRADE_TOL.
# grade rule "equal-or-null": the twin's grade may also be NULL (the
# Jaylin Hyatt shell was never graded; the real row carries the grade).
# identity "key": the pair must share the normalized (or squashed)
# person key. identity "explicit": the pair is a name-SPELLING variant
# (Jalin vs Jaylin — a letter difference no key collapses), so identity
# is verified structurally instead: same class year, position, school
# and surname, first names within two edits.
PAIRS = [
    ("D.J. Moore", "HIST_2018_D_J_MOORE", "HIST_2018_DJ_MOORE", "equal", "key"),
    ("A.J. Brown", "HIST_2019_A_J_BROWN", "HIST_2019_AJ_BROWN", "equal", "key"),
    ("D.K. Metcalf", "HIST_2019_D_K_METCALF", "HIST_2019_DK_METCALF", "equal", "key"),
    ("A.J. Dillon", "HIST_2020_A_J_DILLON", "HIST_2020_AJ_DILLON", "equal", "key"),
    ("Ja'Marr Chase", "HIST_2021_JA_MARR_CHASE", "HIST_2021_JAMARR_CHASE", "equal", "key"),
    ("De'Von Achane", "HIST_2023_DE_VON_ACHANE", "HIST_2023_DEVON_ACHANE", "equal", "key"),
    ("Jalin Hyatt", "HIST_2023_JALIN_HYATT", "HIST_2023_JAYLIN_HYATT",
     "equal-or-null", "explicit"),
]


def _squash(name: Any) -> str:
    """Letters-only identity — catches the Jalin/Jaylin spelling pair,
    which the route's normalized key treats as two persons."""
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", (name or "").lower())
    return re.sub(r"[^a-z]", "", n)


def person_key(row: Dict[str, Any]):
    return (_normalize_player_name(row.get("name") or ""),
            row.get("draft_class_year"))


def squash_key(row: Dict[str, Any]):
    return (_squash(row.get("name") or ""), row.get("draft_class_year"))


def _grade(row: Dict[str, Any]) -> Optional[float]:
    v = row.get("prospect_score")
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def canonical_choice(a: Dict[str, Any], b: Dict[str, Any]):
    """(keep, drop) by the stated cascade; deterministic."""
    def rank(r):
        legs = sum(1 for c in LEG_COLUMNS if r.get(c) is not None)
        return (
            legs,
            1 if r.get("sleeper_id") else 0,
            1 if r.get("headshot_url") else 0,
            1 if (r.get("actual_round") is not None
                  and r.get("actual_nfl_team")) else 0,
            float(r.get("confidence_score") or 0),
        )
    ra, rb = rank(a), rank(b)
    if ra != rb:
        return (a, b) if ra > rb else (b, a)
    return (a, b) if str(a["player_id"]) < str(b["player_id"]) else (b, a)


class Refusal(Exception):
    """The pool is not in the state the analysis recorded."""


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _same_person(a: Dict[str, Any], b: Dict[str, Any], identity: str) -> bool:
    if person_key(a) == person_key(b) or squash_key(a) == squash_key(b):
        return True
    if identity != "explicit":
        return False
    # Spelling-variant pair: same class, surname and school, and the
    # given names within two edits (Jalin / Jaylin).
    if a.get("draft_class_year") != b.get("draft_class_year"):
        return False
    na = _normalize_player_name(a.get("name") or "").split()
    nb = _normalize_player_name(b.get("name") or "").split()
    if not na or not nb or na[-1] != nb[-1]:
        return False
    if (a.get("school") or "") != (b.get("school") or ""):
        return False
    return _edit_distance(" ".join(na[:-1]), " ".join(nb[:-1])) <= 2


def plan_pair(label: str, keep_id: str, drop_id: str, rule: str,
              identity: str, pool_rows: List[Dict[str, Any]],
              outcome_ids: set) -> Dict[str, Any]:
    """Plan one pair against the full pool. Pure; raises Refusal."""
    by_id = {r["player_id"]: r for r in pool_rows}
    keep = by_id.get(keep_id)
    drop = by_id.get(drop_id)
    if keep is None:
        raise Refusal(f"{label}: canonical row {keep_id} is MISSING — "
                      "unexpected state, refusing the run")
    if drop is None:
        return {"person": label, "status": "already-merged",
                "keep": keep_id, "drop": drop_id}
    # Identity: same person, same position, no third row.
    if not _same_person(keep, drop, identity):
        raise Refusal(f"{label}: {keep_id} and {drop_id} no longer "
                      "share a person identity")
    if (keep.get("position") or "").upper() \
            != (drop.get("position") or "").upper():
        raise Refusal(f"{label}: position mismatch between the pair")
    third = [r["player_id"] for r in pool_rows
             if r["player_id"] not in (keep_id, drop_id)
             and _same_person(keep, r, identity)]
    if third:
        raise Refusal(f"{label}: a third row shares this identity: {third}")
    # Grade guard.
    gk, gd = _grade(keep), _grade(drop)
    if rule == "equal":
        if gk is None or gd is None or abs(gk - gd) > GRADE_TOL:
            raise Refusal(
                f"{label}: grades differ or are missing "
                f"({keep_id}={gk}, {drop_id}={gd}); the twins are known "
                "to carry the same true grade — refusing the run")
    else:  # equal-or-null
        if gd is not None and (gk is None or abs(gk - gd) > GRADE_TOL):
            raise Refusal(
                f"{label}: twin grade {gd} does not match canonical "
                f"grade {gk} — refusing the run")
    # Sleeper conflict guard.
    sk, sd = keep.get("sleeper_id"), drop.get("sleeper_id")
    if sk and sd and str(sk) != str(sd):
        raise Refusal(f"{label}: conflicting sleeper_ids "
                      f"({keep_id}={sk}, {drop_id}={sd})")
    # Canonical cascade must agree with the recorded expectation.
    chosen, _ = canonical_choice(keep, drop)
    if chosen["player_id"] != keep_id:
        raise Refusal(
            f"{label}: the completeness cascade now picks "
            f"{chosen['player_id']} as canonical, not {keep_id} — "
            "the pool changed since the analysis; refusing the run")
    # Merge fills: canonical NULLs the twin can supply.
    fills = {c: drop.get(c) for c in FILL_COLUMNS
             if keep.get(c) is None and drop.get(c) is not None}
    # Outcomes repoint.
    repoint = drop_id in outcome_ids
    if repoint and keep_id in outcome_ids:
        raise Refusal(
            f"{label}: prospect_nfl_outcomes has rows for BOTH ids; "
            "cannot merge outcome records automatically")
    return {"person": label, "status": "merge", "keep": keep_id,
            "drop": drop_id, "grade": gk, "fills": fills,
            "repoint_outcomes": repoint}


def plan_cleanup(pool_rows: List[Dict[str, Any]],
                 outcome_ids: set) -> List[Dict[str, Any]]:
    """Plan every pair. Pure; raises Refusal on the first bad pair —
    the run is all-or-nothing so a partial state is never applied."""
    return [plan_pair(label, keep, drop, rule, identity,
                       pool_rows, outcome_ids)
            for label, keep, drop, rule, identity in PAIRS]


# ── DB side ───────────────────────────────────────────────────────

def _load_pool_rows(conn) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM historical_prospect_grades").fetchall()
    return [dict(r) for r in rows]


def _load_outcome_ids(conn) -> set:
    rows = conn.execute(
        "SELECT player_id FROM prospect_nfl_outcomes").fetchall()
    return {r["player_id"] for r in rows}


def _apply_plan(conn, plan: List[Dict[str, Any]]) -> Dict[str, int]:
    """Apply every 'merge' entry in one transaction (the caller's
    connection context commits on clean exit)."""
    applied = {"fills": 0, "repointed": 0, "deleted": 0}
    with conn.cursor() as cur:
        for entry in plan:
            if entry["status"] != "merge":
                continue
            if entry["repoint_outcomes"]:
                cur.execute(
                    "UPDATE prospect_nfl_outcomes SET player_id = %s "
                    "WHERE player_id = %s",
                    (entry["keep"], entry["drop"]))
                applied["repointed"] += cur.rowcount or 0
            if entry["fills"]:
                cols = sorted(entry["fills"])
                cur.execute(
                    "UPDATE historical_prospect_grades SET "
                    + ", ".join(f"{c} = %s" for c in cols)
                    + " WHERE player_id = %s",
                    [entry["fills"][c] for c in cols] + [entry["keep"]])
                applied["fills"] += cur.rowcount or 0
            cur.execute(
                "DELETE FROM historical_prospect_grades "
                "WHERE player_id = %s", (entry["drop"],))
            applied["deleted"] += cur.rowcount or 0
    return applied


def _print_plan(plan: List[Dict[str, Any]], write: bool) -> None:
    mode = "WRITE" if write else "DRY RUN (nothing written)"
    print(f"[comps-dedupe] {mode}")
    for e in plan:
        if e["status"] == "already-merged":
            print(f"    {e['person']}: already merged "
                  f"({e['drop']} absent) — skip")
            continue
        fills = ", ".join(f"{c}={v!r}" for c, v in
                          sorted(e["fills"].items())) or "none"
        print(f"    {e['person']}: KEEP {e['keep']} "
              f"(grade {e['grade']}) | DELETE {e['drop']} | "
              f"fills: {fills} | outcomes repoint: "
              f"{'yes' if e['repoint_outcomes'] else 'no'}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge the comps pool's duplicate-person rows "
                    "into their canonical rows.")
    parser.add_argument("--write", action="store_true",
                        help="Apply the merges (default: dry run).")
    args = parser.parse_args(argv)

    if not os.environ.get("DATABASE_URL"):
        print("[comps-dedupe] FAIL CLOSED: DATABASE_URL not set in "
              "the environment; nothing was written.")
        return 2

    from dashboard_services.db import get_conn
    try:
        with get_conn() as conn:
            pool_rows = _load_pool_rows(conn)
            outcome_ids = _load_outcome_ids(conn)
            plan = plan_cleanup(pool_rows, outcome_ids)
            _print_plan(plan, write=args.write)
            merges = [e for e in plan if e["status"] == "merge"]
            print(f"[comps-dedupe] pool before: {len(pool_rows)} rows; "
                  f"merges planned: {len(merges)}; "
                  f"pool after: {len(pool_rows) - len(merges)} rows")
            if args.write and merges:
                applied = _apply_plan(conn, plan)
                conn.commit()
                print(f"[comps-dedupe] applied: {applied}")
    except Refusal as exc:
        print(f"[comps-dedupe] REFUSED: {exc}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
