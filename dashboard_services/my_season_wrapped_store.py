"""Redis cache for the rendered My Season Wrapped overlay.

Building the deck loops every linked league on the request thread
(collect + aggregate + render), so the rendered HTML is cached per
(account, season) for an hour; the deck only changes when one of the
account's leagues finalizes a new week. Mirrors the usage_trends_store
pattern: fresh client per operation (fork-safe), bounded timeouts,
fail-soft -- any Redis trouble degrades to a plain rebuild -- and a
kill switch via MY_SEASON_WRAPPED_STORE_DISABLED.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

TTL_SECONDS = 3600
DEFAULT_MAX_BYTES = 4_000_000

_logged: set = set()


def _log_once(kind: str, msg: str) -> None:
    if kind in _logged:
        return
    _logged.add(kind)
    logger.warning("[my-season-wrapped-store] %s", msg)


def _disabled() -> bool:
    return os.getenv("MY_SEASON_WRAPPED_STORE_DISABLED", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def enabled() -> bool:
    """Kill-switch + configuration gate, checked on every call."""
    if _disabled():
        return False
    return bool((os.environ.get("REDIS_URL") or "").strip())


def max_bytes() -> int:
    try:
        return max(1024, int(os.getenv("MY_SEASON_WRAPPED_REDIS_MAX_BYTES",
                                       str(DEFAULT_MAX_BYTES))))
    except (TypeError, ValueError):
        return DEFAULT_MAX_BYTES


def cache_key(account_id, season) -> str:
    return f"my_season_wrapped:{account_id}:{int(season)}"


def _redis_client():
    """Fresh client per operation (fork-safe), mirroring
    usage_trends_store. Returns None when REDIS_URL is unset or the
    client cannot be built; callers treat that as a cache miss."""
    url = (os.environ.get("REDIS_URL") or "").strip()
    if not url:
        return None
    try:
        import redis  # type: ignore

        return redis.from_url(url, socket_timeout=3.0,
                              socket_connect_timeout=1.5)
    except Exception:
        return None


def save(account_id, season, html) -> bool:
    """Persist one rendered overlay; False on any failure (never raises)."""
    if not enabled() or not account_id or not isinstance(html, str) or not html:
        return False
    blob = html.encode("utf-8")
    cap = max_bytes()
    if len(blob) > cap:
        _log_once(
            "size",
            f"overlay is {len(blob)} bytes, over the {cap}-byte cap; "
            "skipping Redis store",
        )
        return False
    client = _redis_client()
    if client is None:
        return False
    try:
        client.setex(cache_key(account_id, season), TTL_SECONDS, blob)
        return True
    except Exception as exc:
        _log_once("save", f"Redis store failed ({type(exc).__name__}); "
                          "continuing without it")
        return False


def load(account_id, season):
    """Return the cached overlay HTML for (account, season), or None on
    any miss: disabled, unconfigured, absent, or a Redis failure."""
    if not enabled() or not account_id:
        return None
    client = _redis_client()
    if client is None:
        return None
    try:
        raw = client.get(cache_key(account_id, season))
    except Exception as exc:
        _log_once("load", f"Redis load failed ({type(exc).__name__}); "
                          "continuing without it")
        return None
    if not raw:
        return None
    try:
        if isinstance(raw, (bytes, bytearray)):
            return raw.decode("utf-8")
        return str(raw)
    except Exception:
        return None
