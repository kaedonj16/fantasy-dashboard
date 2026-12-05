"""Focused tests for scripts/run_migrations.py applied-migration tracking.

The fakes mirror the real psycopg3 API surface the runner uses:
``get_conn()`` yields a connection used as a context manager, and
``conn.cursor()`` is itself a context manager (psycopg3's Connection
has no executemany; only cursors execute). Rows come back as dicts,
matching db.py's dict_row connection factory.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_migrations_under_test", ROOT / "scripts" / "run_migrations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))
        normalized = " ".join(sql.split()).upper()
        if self.conn.fail_on and self.conn.fail_on in normalized:
            raise RuntimeError(f"boom: {self.conn.fail_on}")
        if normalized.startswith("SELECT FILENAME, CHECKSUM FROM SCHEMA_MIGRATIONS"):
            self._rows = [
                {"filename": name, "checksum": checksum}
                for name, checksum in sorted(self.conn.applied.items())
            ]
        elif normalized.startswith("INSERT INTO SCHEMA_MIGRATIONS"):
            filename, checksum = params
            self.conn.applied.setdefault(filename, checksum)

    def fetchall(self):
        return list(self._rows)


class FakeConnection:
    """Mirrors the psycopg3 Connection context-manager protocol."""

    def __init__(self, applied=None, fail_on=None):
        # Shared by reference on purpose: the fixture's state dict stands
        # in for the database, so every connection must see the same one.
        self.applied = applied if applied is not None else {}
        self.fail_on = fail_on
        self.executed = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.committed = True
        else:
            self.rolled_back = True
        return False

    def cursor(self):
        return FakeCursor(self)


@pytest.fixture
def runner_env(tmp_path, monkeypatch):
    module = _load_runner()
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    state = {"applied": {}, "fail_on": None, "connections": []}

    def fake_get_conn():
        conn = FakeConnection(state["applied"], state["fail_on"])
        state["connections"].append(conn)
        return conn

    monkeypatch.setattr(module, "get_conn", fake_get_conn)
    monkeypatch.setattr(module, "project_root", tmp_path)
    return module, migrations_dir, state


def _write(migrations_dir, name, sql):
    (migrations_dir / name).write_text(sql, encoding="utf-8")


def test_applies_in_order_and_records_checksums(runner_env):
    module, migrations_dir, state = runner_env
    _write(migrations_dir, "002_second.sql", "CREATE TABLE b (id INT);")
    _write(migrations_dir, "001_first.sql", "CREATE TABLE a (id INT);")

    assert module.run_migrations() is True

    ran = [sql for conn in state["connections"]
           for sql, _ in conn.executed if "CREATE TABLE A" in sql.upper()
           or "CREATE TABLE B" in sql.upper()]
    assert ran == ["CREATE TABLE a (id INT);", "CREATE TABLE b (id INT);"]
    assert state["applied"] == {
        "001_first.sql": hashlib.sha256(b"CREATE TABLE a (id INT);").hexdigest(),
        "002_second.sql": hashlib.sha256(b"CREATE TABLE b (id INT);").hexdigest(),
    }


def test_second_run_skips_everything(runner_env):
    module, migrations_dir, state = runner_env
    _write(migrations_dir, "001_first.sql", "CREATE TABLE a (id INT);")

    assert module.run_migrations() is True
    executed_before = sum(len(c.executed) for c in state["connections"])

    assert module.run_migrations() is True
    second_run_sql = [sql for conn in state["connections"]
                      for sql, _ in conn.executed][executed_before:]
    assert not any("CREATE TABLE A" in sql.upper() for sql in second_run_sql)


def test_failure_returns_false_and_does_not_record(runner_env):
    module, migrations_dir, state = runner_env
    _write(migrations_dir, "001_first.sql", "CREATE TABLE a (id INT);")
    _write(migrations_dir, "002_bad.sql", "CREATE TABLE broken (id INT);")
    state["fail_on"] = "BROKEN"

    assert module.run_migrations() is False
    assert "001_first.sql" in state["applied"]
    assert "002_bad.sql" not in state["applied"]


def test_changed_file_warns_but_still_skips(runner_env, capsys):
    module, migrations_dir, state = runner_env
    _write(migrations_dir, "001_first.sql", "CREATE TABLE a (id INT);")
    state["applied"]["001_first.sql"] = "0" * 64  # stale checksum

    assert module.run_migrations() is True
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert not any("CREATE TABLE A" in sql.upper()
                   for conn in state["connections"] for sql, _ in conn.executed)


def test_archive_directory_is_never_picked_up(runner_env):
    module, migrations_dir, state = runner_env
    archive = migrations_dir / "_archive"
    archive.mkdir()
    _write(archive, "001_old.sql", "CREATE TABLE old (id INT);")
    _write(migrations_dir, "000_baseline.sql", "CREATE TABLE base (id INT);")

    assert module.run_migrations() is True
    assert list(state["applied"]) == ["000_baseline.sql"]


def test_baseline_file_is_idempotent_shaped():
    baseline = (ROOT / "migrations" / "000_baseline.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS" in baseline
    assert "CREATE INDEX IF NOT EXISTS" in baseline
    assert "ON CONFLICT (draft_class_year) DO NOTHING" in baseline
    assert "ON CONFLICT (player_id) DO NOTHING" in baseline
    # No bare CREATE TABLE / INDEX may slip through the idempotency pass.
    for line in baseline.splitlines():
        stripped = line.strip()
        if stripped.startswith("CREATE TABLE public."):
            raise AssertionError(f"non-idempotent table: {stripped}")
        if stripped.startswith("CREATE INDEX ") and "IF NOT EXISTS" not in stripped:
            raise AssertionError(f"non-idempotent index: {stripped}")
        if stripped.startswith("CREATE UNIQUE INDEX ") and "IF NOT EXISTS" not in stripped:
            raise AssertionError(f"non-idempotent index: {stripped}")


def test_only_baseline_lives_in_migrations_root():
    root_files = sorted(p.name for p in (ROOT / "migrations").glob("*.sql"))
    # At the squash, the baseline was the ONLY root file. Since then the
    # root also carries post-baseline migrations: the runner picks up
    # migrations/*.sql in filename order, so a new migration must live
    # here to ever run. The invariant that still binds: the baseline is
    # present, and every other root file is a numbered migration after
    # the squashed chain (074+), never a stray or re-added old file.
    assert root_files[0] == "000_baseline.sql"
    for name in root_files[1:]:
        prefix = name.split("_", 1)[0]
        assert prefix.isdigit() and int(prefix) >= 74, name
    archived = sorted(p.name for p in (ROOT / "migrations" / "_archive").glob("*.sql"))
    # 74 files moved by this squash + 17 pre-existing archive files; the
    # 75th live file (001) was already byte-identical in the archive.
    assert "073_autopilot_notify_queue.sql" in archived
    assert "001_create_subscriptions.sql" in archived
    assert len(archived) >= 91
