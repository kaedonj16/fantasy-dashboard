from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from decimal import Decimal
from typing import Iterator

logger = logging.getLogger(__name__)

# psycopg is required to actually talk to the DB, but importing this module must
# not fail without it -- many pure-logic modules (and the CI base test suite)
# import things that transitively pull in db.py without ever opening a
# connection, and a hard import here would abort pytest collection for the whole
# suite. Degrade to None; any real query path raises clearly at call time.
try:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg.types.json import set_json_dumps
    from psycopg.pq import TransactionStatus
    _PSYCOPG_AVAILABLE = True
except Exception:  # pragma: no cover - driver missing (pure test / CI base env)
    psycopg = None  # type: ignore
    dict_row = None  # type: ignore
    set_json_dumps = None  # type: ignore
    TransactionStatus = None  # type: ignore
    _PSYCOPG_AVAILABLE = False

# Connection pooling. A fresh psycopg.connect() per call pays TCP+TLS+auth +
# an isolation-level round-trip to the remote Postgres on every query; with a
# pool we reuse warm connections. Optional import so the app still runs (falling
# back to direct connections) if psycopg_pool isn't installed.
try:
    from psycopg_pool import ConnectionPool, PoolTimeout
    _POOL_AVAILABLE = True
except Exception:  # pragma: no cover - dependency missing
    ConnectionPool = None  # type: ignore
    PoolTimeout = Exception  # type: ignore
    _POOL_AVAILABLE = False

_pool = None
_pool_pid = None
_pool_url = None
_pool_lock = threading.Lock()


def _json_default(obj):
    """
    Custom JSON serializer for types that stdlib json.dumps can't handle.

    psycopg returns PostgreSQL NUMERIC columns as decimal.Decimal, and
    DATE/TIMESTAMP columns as datetime objects.  Without this hook, any
    call to psycopg's Json() with DB-sourced data raises TypeError.

    Registered globally via set_json_dumps so it applies to ALL Json()
    calls throughout the application.
    """
    if isinstance(obj, Decimal):
        # Preserve integer precision where possible
        return int(obj) if obj == obj.to_integral_value() else float(obj)
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, set):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _safe_json_dumps(obj) -> str:
    """Drop-in replacement for json.dumps used by psycopg's Json() adapter."""
    return json.dumps(obj, default=_json_default)


# Register globally so every Json() call in the application uses this encoder.
if set_json_dumps is not None:
    set_json_dumps(_safe_json_dumps)


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not set.")

    bad_tokens = ("USER", "PASSWORD", "HOST")
    if any(token in url for token in bad_tokens):
        raise RuntimeError(
            "DATABASE_URL still contains placeholder values. "
            "Replace USER, PASSWORD, and HOST with real connection details."
        )

    return url


def is_connection_healthy(conn: psycopg.Connection) -> bool:
    """Check if the database connection is still alive and usable."""
    if not conn or conn.closed:
        return False
    try:
        # Simple health check - execute a lightweight query
        conn.execute("SELECT 1")
        return True
    except Exception:
        return False


def _configure_pooled_conn(conn: psycopg.Connection) -> None:
    """Run once per pooled connection: set the session's default isolation level
    so individual checkouts don't pay a per-request SET round-trip, and bound
    every statement with a statement_timeout so a wedged query fails fast
    instead of eating a gunicorn request thread forever."""
    try:
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL READ COMMITTED")
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    try:
        _stmt_ms = int(os.getenv("PG_STATEMENT_TIMEOUT_MS", "60000"))
    except (TypeError, ValueError):
        _stmt_ms = 60000
    if _stmt_ms > 0:
        try:
            conn.execute(f"SET statement_timeout = {_stmt_ms}")
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                logger.debug("suppressed exception", exc_info=True)


def _check_pooled_conn(conn: psycopg.Connection) -> None:
    """psycopg_pool ``check`` hook: runs on every checkout, must RAISE (not
    return False) for the pool to discard the connection and try another.

    Without this, a pooled connection the server already closed (Postgres
    restarts, idle timeouts, network blips) is handed out and the first
    query dies with ``OperationalError: SSL error: unexpected eof`` -- the
    exact 500 seen on /auth/google/callback 2026-09-26.
    """
    if not is_connection_healthy(conn):
        # psycopg is always installed when the pool exists; guard anyway so
        # the hook never fails with AttributeError in odd import orders.
        err = psycopg.OperationalError if psycopg is not None else RuntimeError
        raise err("pooled connection failed checkout health check")


def _get_pool():
    """Lazily build a process-local connection pool, fork-safe under gunicorn
    ``--preload``: a pool created in the master before fork must never be shared
    across worker processes, so we rebuild when the pid changes.

    The cached pool is also keyed on the DATABASE_URL it was built from.
    A pool built while the URL pointed somewhere else (in the test suite:
    a test that setenv's a dummy DATABASE_URL and happens to trigger the
    first build, possibly via a background thread racing that window)
    must not serve the rest of the process: every checkout against a
    dead URL burns the full pool timeout x get_conn's retries (~93s),
    and fail-soft callers pay it on every call, which is what wedged
    the integration suite at the 30-minute job timeout on 2026-12-17.
    When the URL is unset, get_database_url() raises exactly as it does
    on a first build, so no stale pool is ever served."""
    global _pool, _pool_pid, _pool_url
    pid = os.getpid()
    url = get_database_url()
    if _pool is not None and _pool_pid == pid and _pool_url == url:
        return _pool
    with _pool_lock:
        if _pool is not None and _pool_pid == pid and _pool_url == url:
            return _pool
        # New process or new URL: build a fresh pool bound to this pid and
        # URL. Abandon (do NOT close) any inherited pool -- closing would
        # disturb the parent's sockets.
        # Sized for WEB_THREADS request threads per gunicorn worker, plus
        # headroom for background threads (notification cron, portfolio
        # refresh). The pool is per worker process: 2 workers x 8 = 16 max
        # connections total, well within the Postgres plan limit.
        max_size = int(os.getenv("DB_POOL_MAX", str(int(os.getenv("WEB_THREADS", "6")) + 4)))
        _pool = ConnectionPool(
            url,
            min_size=1,
            max_size=max(2, max_size),
            kwargs={"row_factory": dict_row},
            configure=_configure_pooled_conn,
            check=_check_pooled_conn,
            timeout=30.0,
            max_idle=300.0,
            name=f"brfantasy-{pid}",
            open=True,
        )
        _pool_pid = pid
        _pool_url = url
        return _pool


@contextmanager
def _get_conn_direct(autocommit: bool, retries: int) -> Iterator[psycopg.Connection]:
    """Fallback path (no psycopg_pool): a fresh connection per call."""
    url = get_database_url()
    last_err: Exception = RuntimeError("get_conn: no attempts made")
    conn = None
    for attempt in range(retries):
        try:
            conn = psycopg.connect(url, row_factory=dict_row)
            break
        except psycopg.OperationalError as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    if conn is None:
        raise last_err
    try:
        conn.autocommit = autocommit
        if not autocommit:
            conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        yield conn
        if not autocommit:
            conn.commit()
    except Exception:
        if not autocommit:
            try:
                if is_connection_healthy(conn):
                    conn.rollback()
            except Exception:
                logger.debug("suppressed exception", exc_info=True)
        raise
    finally:
        conn.close()


def _discard_stray_transaction(conn) -> None:
    """Roll back a stray open transaction on a recycled pooled connection.

    A previous borrower can leave a transaction open (killed mid-transaction,
    a commit that failed inside the pool exit, ...). psycopg refuses to change
    ``autocommit`` while the connection is INTRANS, so a single poisoned
    connection would otherwise fail every checkout that draws it. Clearing it
    here keeps one bad checkout from poisoning the whole pool.
    """
    if TransactionStatus is None:
        return
    try:
        if conn.info.transaction_status != TransactionStatus.IDLE:
            conn.rollback()
    except Exception:
        logger.debug("suppressed exception", exc_info=True)


@contextmanager
def get_conn(autocommit: bool = False, retries: int = 3) -> Iterator[psycopg.Connection]:
    if not _POOL_AVAILABLE:
        with _get_conn_direct(autocommit, retries) as conn:
            yield conn
        return

    # Check out a pooled connection, retrying transient acquisition failures
    # with backoff. The retry wraps ONLY the checkout: once a connection is
    # handed out, the caller's body runs exactly once and its exceptions
    # propagate unwrapped. (Previously the yield sat inside the retry's
    # try-block, so an OperationalError raised by the body itself -- e.g.
    # QueryCanceled from a statement timeout, which subclasses
    # OperationalError -- was mistaken for a checkout failure; the loop then
    # re-yielded and CPython raised "RuntimeError: generator didn't stop
    # after throw()", masking the real error. Hit in production 2026-10-10
    # and 2026-10-12 in draft_adp_crawl's compute_adp.)
    last_err: Exception = RuntimeError("get_conn: no attempts made")
    pool = _get_pool()
    checkout = None
    for attempt in range(retries):
        try:
            checkout = pool.connection()
            conn = checkout.__enter__()
            break
        except (psycopg.OperationalError, PoolTimeout) as e:  # type: ignore
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    else:
        raise last_err
    assert checkout is not None  # loop either breaks with a checkout or raises

    # The checkout is live here; its __exit__ must run even if the autocommit
    # flip below raises, so the connection is always returned -- rolled back
    # on error -- to the pool instead of being recycled mid-transaction.
    try:
        # The pool default is autocommit=False; flip per-checkout when
        # requested and restore before returning the connection so the next
        # borrower sees default.
        set_ac = bool(autocommit) and not conn.autocommit
        if set_ac:
            _discard_stray_transaction(conn)
            conn.autocommit = True
        try:
            yield conn
        finally:
            if set_ac:
                _discard_stray_transaction(conn)
                try:
                    conn.autocommit = False
                except Exception:
                    logger.debug("suppressed exception", exc_info=True)
    finally:
        checkout.__exit__(*sys.exc_info())
