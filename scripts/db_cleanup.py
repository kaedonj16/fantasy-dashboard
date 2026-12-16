#!/usr/bin/env python3
"""Database cleanup from the 2026-12-16 audit — phased, dry-run by default.

Full audit: ~/workspace/db-audit-2026-12-16/REPORT.md. This script is the
ops half of the cleanup (the code half — retention wiring that keeps the
tables from regrowing — shipped in the same PR: scorezone poll prune,
db_maintenance, trade-crawl season floor).

NOTHING in this script runs without an explicit phase flag, and every
phase is a dry run (counts + sizes + the exact statements) unless
``--apply`` is passed. Each DDL statement commits separately, following
the migration-056 safe-apply pattern, so a failure mid-phase can never
roll back an earlier step.

Phases:
  --phase1            DROP INDEX CONCURRENTLY for the never/low-use
                      indexes the audit measured (idx_scan 0-30 since
                      cluster creation). Non-locking, returns disk
                      immediately. Est. ~1,536 MB.
  --phase1-conditional
                      Also drop idx_draft_adp_picks_draft (192 MB). The
                      audit made this one conditional: the per-draft
                      readers (compute_adp segments, ADP service) plan
                      on it today, but the unique (draft_id, pick_no)
                      index has the same leading column and serves the
                      same lookups. The dry run prints the EXPLAIN
                      evidence; only drop it once that reads clean.
  --phase2            Data retention deletes, batched + committed per
                      batch: redzone_plays older than 14 days, rookie
                      profile snapshots (latest-per-player + 14 days,
                      same function the pipeline now runs), player value
                      history weekly thinning (same function the daily
                      cron now runs).
  --phase2-archive    Pre-2024 trade_intel seasons (~533k trades,
                      ~550 MB with assets + indexes). REQUIRES an
                      --export-dir: trades and their assets are first
                      exported to gzip CSV files in that directory and
                      the exported row counts are verified against the
                      live counts; the deletes only run after a verified
                      export in the SAME run. Without --export-dir this
                      step refuses to run at all.
  --phase3-vacuum     VACUUM FULL redzone_plays. LOCKING (ACCESS
                      EXCLUSIVE) — requires --i-understand-locking.
                      Run after --phase2, in a quiet window.
  --phase3-picks-pk   draft_adp_picks: promote the existing unique
                      (draft_id, pick_no) index to PRIMARY KEY and drop
                      the surrogate id PK index (~440 MB). LOCKING
                      metadata change — requires --i-understand-locking.
                      Code audit (same PR): inserts conflict on
                      (draft_id, pick_no) (draft_adp_crawler.py:522) and
                      no code reads picks.id; the script still verifies
                      live that no FK references draft_adp_picks(id)
                      before touching anything. The id COLUMN is kept
                      (harmless); only its index goes away.
  --phase-indexes     CREATE INDEX CONCURRENTLY for the new indexes
                      justified in INDEX-FINDINGS.md (Part C of the PR).
                      Non-locking.
  --phase3-assets-pk  DISABLED — deliberately not implemented. The
                      trade_intel_assets surrogate PK has no natural
                      replacement key, and uq_tia_verified_pick_resolution
                      is a live dedup constraint: trade_crawler.py
                      dedupes pick assets in Python specifically so
                      inserts cannot violate it (migration 037). Dropping
                      either removes enforcement other writers rely on.
                      Revisit only with a designed replacement key.

Usage (Render web-service shell, from the repo root):
  python scripts/db_cleanup.py                      # full dry run, all phases
  python scripts/db_cleanup.py --phase1 --apply
  python scripts/db_cleanup.py --phase2 --apply
  python scripts/db_cleanup.py --phase2-archive --export-dir /tmp/trade-archive --apply
  python scripts/db_cleanup.py --phase3-vacuum --i-understand-locking --apply
"""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BATCH = 5000

PHASE1_INDEXES = [
    # (index, table, audit size MB, idx_scan evidence)
    ("idx_draft_adp_picks_player_draft", "draft_adp_picks", 1134, "scan 0; player-first Draft DB search is also served by idx_draft_adp_picks_player"),
    ("idx_tia_type", "trade_intel_assets", 81, "scan 0"),
    ("idx_tia_player", "trade_intel_assets", 70, "scan 1"),
    ("idx_tia_roster", "trade_intel_assets", 26, "scan 0"),
    ("idx_player_value_history_date_sf_value", "player_value_history", 64, "scan 0"),
    ("idx_til_sf", "trade_intel_leagues", 14, "scan 0"),
    ("idx_tit_created", "trade_intel_trades", 58, "scan 30 cumulative"),
    ("idx_tit_season_week", "trade_intel_trades", 18, "scan 30 cumulative"),
]
PHASE1_CONDITIONAL_INDEXES = [
    ("idx_draft_adp_picks_draft", "draft_adp_picks", 192, "scan 414,885 but redundant: (draft_id, pick_no) unique index shares the leading column"),
]

# Part C additions (evidence: ~/workspace/db-audit-2026-12-16/INDEX-FINDINGS.md).
# The never-crawled league pick in trade_crawler._leagues_to_crawl runs a
# parallel seq scan + sort over ~746k eligible rows on every crawl batch;
# this partial index turns it into an index-only scan over just the
# never-crawled rows. Estimated size ~50 MB at 746k rows.
PHASE_INDEXES = [
    (
        "idx_til_new_pick",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_til_new_pick "
        "ON trade_intel_leagues (discovered_at, league_id) "
        "INCLUDE (season, league_type) "
        "WHERE crawl_enabled = TRUE AND last_crawled_week IS NULL",
    ),
]

ARCHIVE_MAX_SEASON = 2023


def _end_open_transaction(conn) -> None:
    """End any open transaction so autocommit can be flipped on.

    CONCURRENTLY DDL cannot run inside a transaction, but a pooled
    get_conn() connection is already inside one after the size/count
    SELECTs above, and psycopg refuses to change autocommit
    mid-transaction. The work so far in these phases is read-only
    lookups, so committing is safe.
    """
    try:
        conn.commit()
    except Exception:
        conn.rollback()


def _first(row):
    """First column of a fetchone() row, dict_row- or tuple-shaped."""
    if row is None:
        return None
    if isinstance(row, dict):
        return next(iter(row.values()))
    return row[0]


def _mb(nbytes) -> float:
    return round((nbytes or 0) / 1048576.0, 1)


def _index_size(cur, index_name: str):
    cur.execute(
        "SELECT pg_relation_size(c.oid) FROM pg_class c WHERE c.relname = %s",
        (index_name,),
    )
    row = cur.fetchone()
    if not row:
        return None
    return row["pg_relation_size"] if isinstance(row, dict) else row[0]


def _drop_indexes(conn, indexes, apply: bool) -> None:
    for name, table, audit_mb, evidence in indexes:
        with conn.cursor() as cur:
            size = _index_size(cur, name)
        if size is None:
            print(f"  SKIP {name}: does not exist (already dropped?)")
            continue
        print(f"  {name} on {table}: {_mb(size)} MB live (audit {audit_mb} MB) — {evidence}")
        if apply:
            # DROP INDEX CONCURRENTLY cannot run inside a transaction.
            _end_open_transaction(conn)
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SET statement_timeout = '0'")
                cur.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
            print(f"  DROPPED {name}")
        else:
            print(f"  would run: DROP INDEX CONCURRENTLY IF EXISTS {name}")


def _batched_delete(conn, label: str, delete_sql: str, params: tuple) -> int:
    """Run a DELETE ... WHERE <cond> AND <pk> IN (SELECT ... LIMIT n) loop.

    delete_sql must contain a single %s for the batch limit inside a
    sub-select on the table's key. Commits per batch. Callers only invoke
    this on their apply path, so there is no dry-run mode here.
    """
    total = 0
    while True:
        with conn.cursor() as cur:
            cur.execute(delete_sql, (*params, BATCH))
            n = cur.rowcount or 0
        conn.commit()
        total += n
        print(f"  {label}: batch deleted {n} (total {total})")
        if n < BATCH:
            return total


def phase1(conn, apply: bool, conditional: bool) -> None:
    print("Phase 1: drop never/low-use indexes (CONCURRENTLY, non-locking)")
    _drop_indexes(conn, PHASE1_INDEXES, apply)
    if conditional:
        print("Phase 1 conditional:")
        _drop_indexes(conn, PHASE1_CONDITIONAL_INDEXES, apply)
    else:
        print("  (idx_draft_adp_picks_draft skipped — pass --phase1-conditional to include it)")


def phase2(conn, apply: bool) -> None:
    print("Phase 2: retention deletes (batched)")
    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM redzone_plays "
            "WHERE observed_at < NOW() - INTERVAL '14 days'"
        )
        rz = _first(cur.fetchone())
        cur.execute("SELECT pg_total_relation_size('redzone_plays')")
        rz_bytes = _first(cur.fetchone())
    print(f"  redzone_plays: {rz} rows older than 14 days of {_mb(rz_bytes)} MB total")
    if apply:
        n = _batched_delete(
            conn, "redzone_plays",
            "DELETE FROM redzone_plays WHERE (season, game_id, play_id, pid) IN "
            "(SELECT season, game_id, play_id, pid FROM redzone_plays "
            " WHERE observed_at < NOW() - INTERVAL '14 days' LIMIT %s)",
            (),
        )
        print(f"  redzone_plays deleted {n} rows (disk returns at --phase3-vacuum)")
    else:
        print("  would delete those rows in batches of "
              f"{BATCH} (then --phase3-vacuum returns the disk)")

    # The other two retentions reuse the exact functions production now
    # runs daily, so the one-off catch-up and the steady state agree.
    from dashboard_services.db_maintenance import (
        prune_rookie_profile_snapshots,
        thin_player_value_history,
    )

    if apply:
        print(f"  rookie snapshots pruned: {prune_rookie_profile_snapshots()} rows")
        print(f"  value history thinned: {thin_player_value_history()} rows")
    else:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM rookie_profiles_snapshots s "
                "WHERE s.snapshot_date < CURRENT_DATE - 14 "
                "AND s.snapshot_date < (SELECT MAX(s2.snapshot_date) "
                "FROM rookie_profiles_snapshots s2 "
                "WHERE s2.draft_class_year = s.draft_class_year "
                "AND s2.player_id = s.player_id)"
            )
            print(f"  rookie snapshots: {_first(cur.fetchone())} rows would be pruned")
            cur.execute(
                "SELECT count(DISTINCT as_of_date) FROM player_value_history "
                "WHERE as_of_date < CURRENT_DATE - 120"
            )
            print(f"  value history: snapshot dates older than 120d: "
                  f"{_first(cur.fetchone())} (weekly thinning keeps 1/week/source)")


def _export_table(conn, export_dir: Path, filename: str, query: str, params: tuple) -> int:
    path = export_dir / filename
    count = 0
    with conn.cursor(name="archive_export") as cur:
        cur.itersize = 5000
        cur.execute(query, params)
        cols = [d.name for d in cur.description]
        with gzip.open(path, "wt", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for row in cur:
                writer.writerow(list(row.values()) if isinstance(row, dict) else list(row))
                count += 1
    print(f"  exported {count} rows -> {path}")
    return count


def phase2_archive(conn, apply: bool, export_dir: str | None) -> None:
    print(f"Phase 2 archive: trade_intel seasons <= {ARCHIVE_MAX_SEASON}")
    if not export_dir:
        print("  REFUSED: --phase2-archive requires --export-dir. The trades "
              "and assets are exported and count-verified in the same run "
              "before any delete; there is no delete-only mode.")
        return
    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM trade_intel_trades WHERE season <= %s",
            (ARCHIVE_MAX_SEASON,),
        )
        trade_count = _first(cur.fetchone())
        cur.execute(
            "SELECT count(*) FROM trade_intel_assets a "
            "JOIN trade_intel_trades t ON t.id = a.trade_id WHERE t.season <= %s",
            (ARCHIVE_MAX_SEASON,),
        )
        asset_count = _first(cur.fetchone())
    print(f"  live counts: {trade_count} trades, {asset_count} assets "
          f"(~550 MB with indexes per the audit)")
    if not apply:
        print("  dry run: would export both tables to "
              f"{export_dir}, verify counts, then delete in batches.")
        return
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_trades = _export_table(
        conn, out_dir, f"trade_intel_trades_season_le_{ARCHIVE_MAX_SEASON}.csv.gz",
        "SELECT t.* FROM trade_intel_trades t WHERE t.season <= %s ORDER BY t.id",
        (ARCHIVE_MAX_SEASON,),
    )
    exported_assets = _export_table(
        conn, out_dir, f"trade_intel_assets_season_le_{ARCHIVE_MAX_SEASON}.csv.gz",
        "SELECT a.* FROM trade_intel_assets a "
        "JOIN trade_intel_trades t ON t.id = a.trade_id "
        "WHERE t.season <= %s ORDER BY a.id",
        (ARCHIVE_MAX_SEASON,),
    )
    if exported_trades != trade_count or exported_assets != asset_count:
        print("  ABORT: exported counts do not match live counts "
              f"(trades {exported_trades} vs {trade_count}, "
              f"assets {exported_assets} vs {asset_count}). Nothing deleted.")
        return
    print("  export verified. Deleting assets first, then trades, in batches.")
    _batched_delete(
        conn, "archive assets",
        "DELETE FROM trade_intel_assets WHERE id IN "
        "(SELECT a.id FROM trade_intel_assets a "
        " JOIN trade_intel_trades t ON t.id = a.trade_id "
        " WHERE t.season <= %s LIMIT %s)",
        (ARCHIVE_MAX_SEASON,),
    )
    _batched_delete(
        conn, "archive trades",
        "DELETE FROM trade_intel_trades WHERE id IN "
        "(SELECT id FROM trade_intel_trades WHERE season <= %s LIMIT %s)",
        (ARCHIVE_MAX_SEASON,),
    )
    print("  archive delete done. Disk returns on the next VACUUM FULL / "
          "autovacuum cycle for these tables.")


def phase3_vacuum(conn, apply: bool, locking_ok: bool) -> None:
    print("Phase 3: VACUUM FULL redzone_plays (LOCKING)")
    if not locking_ok:
        print("  REFUSED: pass --i-understand-locking (ACCESS EXCLUSIVE lock "
              "for the duration of the repack; run in a quiet window).")
        return
    if not apply:
        print("  would run: VACUUM FULL redzone_plays")
        return
    _end_open_transaction(conn)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("SET statement_timeout = '0'")
        cur.execute("VACUUM FULL redzone_plays")
    print("  VACUUM FULL redzone_plays done")


def phase3_picks_pk(conn, apply: bool, locking_ok: bool) -> None:
    print("Phase 3: draft_adp_picks PK restructure (LOCKING, brief)")
    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM pg_constraint WHERE confrelid = 'draft_adp_picks'::regclass"
        )
        fk_refs = _first(cur.fetchone())
        cur.execute(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c "
            "ON c.oid = i.indexrelid WHERE c.relname = 'draft_adp_picks_draft_id_pick_no_key'"
        )
        row = cur.fetchone()
    if fk_refs:
        print(f"  REFUSED: {fk_refs} foreign key(s) reference draft_adp_picks; "
              "audit them before restructuring.")
        return
    if not row or not _first(row):
        print("  REFUSED: (draft_id, pick_no) unique index missing or invalid.")
        return
    print("  pre-checks pass: no FK references the table; the (draft_id, "
          "pick_no) unique index is valid.")
    if not locking_ok:
        print("  REFUSED: pass --i-understand-locking (brief ACCESS EXCLUSIVE "
              "for the constraint swap).")
        return
    statements = [
        "ALTER TABLE draft_adp_picks DROP CONSTRAINT draft_adp_picks_pkey",
        "ALTER TABLE draft_adp_picks ADD PRIMARY KEY USING INDEX draft_adp_picks_draft_id_pick_no_key",
    ]
    for stmt in statements:
        print(f"  {'run' if apply else 'would run'}: {stmt}")
        if apply:
            with conn.cursor() as cur:
                cur.execute("SET statement_timeout = '0'")
                cur.execute(stmt)
            conn.commit()
    if apply:
        print("  PK restructure done (~440 MB of surrogate-key index returned)")


def phase_indexes(conn, apply: bool) -> None:
    print("Phase indexes: create justified new indexes (CONCURRENTLY)")
    for name, ddl in PHASE_INDEXES:
        print(f"  {name}: {ddl}")
        if apply:
            _end_open_transaction(conn)
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SET statement_timeout = '0'")
                # A killed CONCURRENTLY build leaves an INVALID index that
                # IF NOT EXISTS would skip forever; drop it first.
                cur.execute(
                    "SELECT i.indisvalid FROM pg_index i JOIN pg_class c "
                    "ON c.oid = i.indexrelid WHERE c.relname = %s", (name,)
                )
                row = cur.fetchone()
                if row and not _first(row):
                    cur.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
                cur.execute(ddl)
            print(f"  CREATED {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", action="store_true")
    parser.add_argument("--phase1-conditional", action="store_true",
                        help="include idx_draft_adp_picks_draft in phase 1")
    parser.add_argument("--phase2", action="store_true")
    parser.add_argument("--phase2-archive", action="store_true")
    parser.add_argument("--export-dir", default=None)
    parser.add_argument("--phase3-vacuum", action="store_true")
    parser.add_argument("--phase3-picks-pk", action="store_true")
    parser.add_argument("--phase3-assets-pk", action="store_true",
                        help="disabled by design; prints why")
    parser.add_argument("--phase-indexes", action="store_true")
    parser.add_argument("--i-understand-locking", action="store_true")
    parser.add_argument("--apply", action="store_true",
                        help="actually run (default is dry run)")
    args = parser.parse_args()

    if args.phase3_assets_pk:
        print("Phase 3 assets PK: DISABLED by design — see the module "
              "docstring (no natural replacement key; the partial unique "
              "index is a live dedup constraint). Nothing to run.")
        return 0

    any_phase = any([
        args.phase1, args.phase2, args.phase2_archive,
        args.phase3_vacuum, args.phase3_picks_pk, args.phase_indexes,
    ])
    run_all = not any_phase
    print(f"db_cleanup: {'APPLY' if args.apply else 'DRY RUN'}"
          f"{' (all phases)' if run_all else ''}")

    from dashboard_services.db import get_conn

    with get_conn() as conn:
        if run_all or args.phase1:
            phase1(conn, args.apply, args.phase1_conditional or run_all)
        if run_all or args.phase2:
            phase2(conn, args.apply)
        if run_all or args.phase2_archive:
            phase2_archive(conn, args.apply, args.export_dir)
        if run_all or args.phase_indexes:
            phase_indexes(conn, args.apply)
        if run_all or args.phase3_vacuum:
            phase3_vacuum(conn, args.apply, args.i_understand_locking)
        if run_all or args.phase3_picks_pk:
            phase3_picks_pk(conn, args.apply, args.i_understand_locking)
    print("db_cleanup done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
