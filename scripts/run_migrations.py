#!/usr/bin/env python3
"""
Run database migrations for the subscription system.

Usage:
    python scripts/run_migrations.py

Migrations are applied ONCE and recorded in the ``schema_migrations``
table (filename + sha256 of the file contents). Later runs skip files
that are already recorded, so a deploy only pays for migrations it has
never seen. The squashed ``000_baseline.sql`` carries the final schema
of the archived 001-073 chain (see migrations/_archive/) and is itself
fully idempotent: on a database that already has the schema it is a
no-op, and it is recorded like any other migration after that first
successful pass.

Contract (unchanged): returns True when every pending migration
applied (or none were pending), False on the first failure, after
printing the error. A migration file and its schema_migrations row are
written in the same transaction, so a failed file is never recorded
and will be retried on the next run.
"""

import hashlib
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dashboard_services.db import get_conn

TRACKING_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename   TEXT PRIMARY KEY,
    checksum   TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def _checksum(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def _ensure_tracking_table():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(TRACKING_TABLE_DDL)


def _applied_migrations() -> dict:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT filename, checksum FROM schema_migrations")
            applied = {}
            for row in cur.fetchall():
                # get_conn() connections use the dict_row factory.
                if isinstance(row, dict):
                    applied[row["filename"]] = row["checksum"]
                else:
                    applied[row[0]] = row[1]
            return applied


def _apply_migration(migration_file: Path, sql: str, checksum: str):
    """Apply one migration file and record it, in a single transaction."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            cur.execute(
                "INSERT INTO schema_migrations (filename, checksum) "
                "VALUES (%s, %s) ON CONFLICT (filename) DO NOTHING",
                (migration_file.name, checksum),
            )


def run_migrations():
    """Run all pending SQL migrations in filename order."""
    migrations_dir = project_root / "migrations"

    if not migrations_dir.exists():
        print(f"Error: Migrations directory not found at {migrations_dir}")
        return False

    # Get all .sql files sorted by name. Non-recursive on purpose:
    # migrations/_archive/ holds the squashed 001-073 history and must
    # never be picked up again.
    migration_files = sorted(migrations_dir.glob("*.sql"))

    if not migration_files:
        print("No migration files found.")
        return True

    try:
        _ensure_tracking_table()
        applied = _applied_migrations()
    except Exception as e:
        print(f"✗ Error preparing schema_migrations tracking: {e}")
        import traceback
        traceback.print_exc()
        return False

    print(f"Found {len(migration_files)} migration file(s), "
          f"{len(applied)} already applied")

    for migration_file in migration_files:
        try:
            with open(migration_file, 'r') as f:
                sql = f.read()
        except Exception as e:
            print(f"✗ Error reading {migration_file.name}: {e}")
            return False

        checksum = _checksum(sql)

        if migration_file.name in applied:
            if applied[migration_file.name] != checksum:
                print(f"\nSkipping {migration_file.name} "
                      f"(already applied; WARNING: file contents have "
                      f"changed since it was applied)")
            else:
                print(f"\nSkipping {migration_file.name} (already applied)")
            continue

        print(f"\nRunning migration: {migration_file.name}")

        try:
            _apply_migration(migration_file, sql, checksum)
        except Exception as e:
            print(f"✗ Error running {migration_file.name}: {e}")
            import traceback
            traceback.print_exc()
            return False

        print(f"✓ Successfully ran {migration_file.name}")

    print("\n✓ All migrations completed successfully!")
    return True


if __name__ == "__main__":
    success = run_migrations()
    sys.exit(0 if success else 1)
