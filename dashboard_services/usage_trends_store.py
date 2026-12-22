"""Cross-worker persistence for usage-trend maps via Redis.

``data_building.weekly_metrics.get_usage_trends()`` builds a
``{pid: {...}}`` map from a full-season scan of ``player_weekly_metrics``
(the 28s cold waiver load). The map only changes when the daily cron
rebuilds that table, yet it used to live only in each gunicorn worker's
process-local dict with a 600s TTL: every sibling worker, every worker
recycle, and every TTL expiry repaid the scan, and concurrent requests
on an expired entry stampeded it together.

This module keeps one JSON blob per season in the already-provisioned
Redis so the daily cron can precompute the map once (see
``precompute_usage_trends`` in weekly_metrics) and every worker's cold
path becomes a Redis read instead of a table scan. The payload is the
exact dict ``_compute_usage_trends`` returns -- plain JSON (str keys,
dicts, lists, floats, ints, None) by construction -- stored as an
envelope of ``{"saved_at": <float>, "data": {pid: entry, ...}}``,
mirroring ``dashboard_services/proj_store.py``.

Fail-soft by contract: every function here returns ``None``/``False``
instead of raising. Redis down, slow, corrupt, unconfigured, or disabled
via ``USAGE_TRENDS_REDIS=0`` all degrade to the pre-existing compute
path. Freshness is judged by the caller against ``saved_at``: an entry
older than the caller's max age is a miss even if Redis still holds it.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

# Storage TTL only bounds Redis memory; staleness is judged on saved_at.
STORAGE_TTL_SECONDS = 7 * 24 * 3600
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
# The cron rebuilds the source table daily; 48h tolerates one missed run
# while still refusing to serve week-old trends as if they were current.
DEFAULT_MAX_AGE_SECONDS = 48 * 3600.0

_LOGGED_ONCE: set = set()
_LOGGED_LOCK = threading.Lock()


def _log_once(reason: str, message: str) -> None:
    with _LOGGED_LOCK:
        if reason in _LOGGED_ONCE:
            return
        _LOGGED_ONCE.add(reason)
    logger.info("[usage-trends-redis] %s", message)


def _disabled() -> bool:
    return os.getenv("USAGE_TRENDS_REDIS", "1").strip() == "0"


def enabled() -> bool:
    """Kill-switch + configuration gate, checked on every call."""
    if _disabled():
        return False
    return bool((os.environ.get("REDIS_URL") or "").strip())


def max_bytes() -> int:
    try:
        return max(1024, int(os.getenv("USAGE_TRENDS_REDIS_MAX_BYTES", str(DEFAULT_MAX_BYTES))))
    except (TypeError, ValueError):
        return DEFAULT_MAX_BYTES


def max_age_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("USAGE_TRENDS_STORE_MAX_AGE", str(DEFAULT_MAX_AGE_SECONDS))))
    except (TypeError, ValueError):
        return DEFAULT_MAX_AGE_SECONDS


def trends_key(season) -> str:
    return f"usage_trends:{int(season)}"


def _redis_client():
    """Fresh client per operation (fork-safe), mirroring proj_store.

    Timeouts are bounded so a hung Redis can never stall a request for
    long. Returns None when REDIS_URL is unset or the client cannot be
    built; the kill switch is enforced by the callers so tests can
    substitute a fake client via this seam.
    """
    url = (os.environ.get("REDIS_URL") or "").strip()
    if not url:
        return None
    try:
        import redis  # type: ignore

        return redis.from_url(url, socket_timeout=3.0, socket_connect_timeout=1.5)
    except Exception:
        return None


def save(season, data) -> bool:
    """Persist a season usage-trend map; False on any failure (never raises)."""
    if _disabled():
        return False
    if not isinstance(data, dict):
        return False
    envelope = {"saved_at": time.time(), "data": data}
    try:
        blob = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        _log_once(
            "serialize",
            f"usage-trend map is not JSON-serializable ({type(exc).__name__}); "
            "skipping Redis store",
        )
        return False
    cap = max_bytes()
    if len(blob) > cap:
        _log_once(
            "size",
            f"usage-trend map is {len(blob)} bytes, over the {cap}-byte cap; "
            "skipping Redis store",
        )
        return False
    client = _redis_client()
    if client is None:
        return False
    try:
        client.setex(trends_key(season), STORAGE_TTL_SECONDS, blob)
        return True
    except Exception as exc:
        _log_once("save", f"Redis store failed ({type(exc).__name__}); continuing without it")
        return False


def load(season, max_age: Optional[float] = None) -> Optional[tuple]:
    """Return ``(saved_at, data)`` for a stored season map, or None.

    None on any miss: disabled, unconfigured, absent, corrupt,
    structurally invalid, or older than ``max_age`` seconds (defaults to
    ``max_age_seconds()``). Corrupt payloads are indistinguishable from
    a miss: the caller falls through to the normal compute path.
    """
    if _disabled():
        return None
    client = _redis_client()
    if client is None:
        return None
    try:
        raw = client.get(trends_key(season))
    except Exception as exc:
        _log_once("load", f"Redis load failed ({type(exc).__name__}); continuing without it")
        return None
    if not raw:
        return None
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        envelope = json.loads(raw)
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(envelope, dict):
        return None
    data = envelope.get("data")
    if not isinstance(data, dict):
        return None
    try:
        saved_at = float(envelope.get("saved_at") or 0)
    except (TypeError, ValueError):
        return None
    if saved_at <= 0:
        return None
    age_limit = max_age_seconds() if max_age is None else float(max_age)
    if time.time() - saved_at > age_limit:
        return None
    return (saved_at, data)
