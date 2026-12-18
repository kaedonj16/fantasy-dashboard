"""The connection pool must be keyed on the DATABASE_URL it was built from.

Regression source (2026-12-17): the integration suite began dying at the
30-minute job timeout on every PR and on main itself, with no test
failures. A faulthandler dump caught the suite wedged inside
``test_gm_brief_92916`` in ``psycopg_pool``'s ``getconn`` wait, via
``role_snapshots._ensure_table`` -> ``db.get_conn``.

Mechanism: ``db._get_pool()`` cached the pool process-wide, keyed only
on pid. Any test that setenv's a dummy DATABASE_URL (several do:
``postgres://fake``, ``postgresql://unused``, ...) and happens to
trigger the first pool build -- directly, or via a background thread
racing that env window -- poisoned the pool for the rest of the
process. Every later ``get_conn`` then burned the full checkout cycle
(30s pool timeout x 3 retries + backoff = ~93s, measured) before
raising PoolTimeout, and fail-soft callers like role_snapshots pay
that on EVERY call because a failed ensure is never cached. A handful
of poisoned callers is enough to eat the whole 30-minute job budget;
whether a given run finished depended on the race, which is why the
failures were intermittent and started the day the suite grew.

These tests pin the fix: the cached pool is keyed on its build URL,
a changed URL rebuilds, and an unset URL raises immediately instead
of serving a stale pool. They only ever BUILD pools against dummy
URLs (construction is fast); the one checkout assertion is the
unset-URL case, which must fail fast -- under the bug it took ~93s.
"""
import time

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import dashboard_services.db as db

pytestmark = pytest.mark.skipif(
    not db._POOL_AVAILABLE, reason="psycopg_pool not installed"
)

URL_A = "postgres://fake-a"
URL_B = "postgres://fake-b"


@pytest.fixture(autouse=True)
def _pool_state_isolation(monkeypatch):
    """Start each test with no cached pool and restore that state after,
    so a pool built here can never leak into another test module."""
    built = []
    orig_get_pool = db._get_pool

    def tracking_get_pool():
        pool = orig_get_pool()
        if pool is not None and pool not in built:
            built.append(pool)
        return pool

    monkeypatch.setattr(db, "_get_pool", tracking_get_pool)
    monkeypatch.setattr(db, "_pool", None)
    monkeypatch.setattr(db, "_pool_pid", None)
    monkeypatch.setattr(db, "_pool_url", None)
    yield
    for pool in built:
        try:
            pool.close()
        except Exception:
            pass


def test_same_url_reuses_pool(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL_A)
    first = db._get_pool()
    assert db._pool_url == URL_A
    assert db._get_pool() is first


def test_changed_url_rebuilds_pool(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL_A)
    first = db._get_pool()
    monkeypatch.setenv("DATABASE_URL", URL_B)
    second = db._get_pool()
    assert second is not first
    assert db._pool_url == URL_B


def test_unset_url_never_serves_stale_pool(monkeypatch):
    """The poisoning scenario: pool built under a dummy URL, env then
    restored to unset (the CI suite's real state). get_conn must raise
    the same fast RuntimeError as a cold process, not burn ~93s in
    PoolTimeout retries against the dead pool."""
    monkeypatch.setenv("DATABASE_URL", URL_A)
    db._get_pool()
    monkeypatch.delenv("DATABASE_URL")
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
        with db.get_conn():
            pass
    assert time.monotonic() - start < 10


def test_unset_url_first_build_caches_nothing(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
        db._get_pool()
    assert db._pool is None
