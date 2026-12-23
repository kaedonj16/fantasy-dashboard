"""Stale-while-revalidate cache for the assembled per-player news payload.

/api/player-news is the modal's only section with live external calls on
a miss (ESPN athlete news + injuries, Sleeper practice report,
RotoBaller/PFT blurbs, Reddit, Google News), each behind its own
per-process source cache. A cold player on a recycled worker paid all of
those round-trips serially on the request path.

This module caches the ASSEMBLED per-player payload (the exact dict the
route returns) in the shared store (Redis via
``dashboard_services.player_details_store``, namespace ``pnews``) with a
bounded in-process fallback, under SWR semantics:

- FRESH (age < FRESH_TTL = 900s, the source caches' own TTL): serve,
  no refresh -- no freshness change from today.
- STALE (900s <= age < STALE_TTL = 3600s): serve the cached copy
  immediately and refresh in a background thread; the request never
  blocks on a live source call when any cached copy exists.
- MISS (nothing cached anywhere, or older than STALE_TTL): build
  synchronously on the request path, exactly as the route used to.

One background refresh per player at a time (in-flight set); refresh
failures keep the stale copy. Never raises into a request.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

FRESH_TTL_SECONDS = 900     # the news source caches' own TTL
STALE_TTL_SECONDS = 1800    # serve-stale bound; past it, build synchronously
STORE_TTL_SECONDS = STALE_TTL_SECONDS

_NS = "pnews"

_LOCAL: dict = {}           # player_id -> (ts, payload)
_LOCAL_LOCK = threading.Lock()
_LOCAL_MAX = 512

_INFLIGHT: set = set()
_INFLIGHT_LOCK = threading.Lock()
_THREADS: dict = {}         # player_id -> Thread (for tests/diagnostics)


def _default_store():
    try:
        from dashboard_services import player_details_store as _store
        return _store
    except Exception:
        return None


def _local_get(player_id: str):
    with _LOCAL_LOCK:
        return _LOCAL.get(str(player_id))


def _local_put(player_id: str, payload: dict, ts: float) -> None:
    with _LOCAL_LOCK:
        _LOCAL[str(player_id)] = (ts, payload)
        if len(_LOCAL) > _LOCAL_MAX:
            oldest = min(_LOCAL, key=lambda k: _LOCAL[k][0])
            _LOCAL.pop(oldest, None)


def _read(player_id: str, store=None):
    """(ts, payload) from the in-process cache or the shared store, or
    None. Age is NOT judged here -- the caller applies FRESH/STALE."""
    hit = _local_get(player_id)
    if hit is not None:
        return hit
    store = store if store is not None else _default_store()
    if store is not None:
        try:
            # Read with the stale bound as the TTL: get_json hides
            # anything older, which is exactly the miss window.
            env = store.get_json(_NS, (str(player_id),), STALE_TTL_SECONDS)
            if env is not None and isinstance(env.get("payload"), dict):
                ts = float(env.get("ts") or 0)
                if ts > 0:
                    _local_put(player_id, env["payload"], ts)
                    return ts, env["payload"]
        except Exception:
            logger.debug("[player-news-swr] shared get failed", exc_info=True)
    return None


def _write(player_id: str, payload: dict, ts: float, store=None) -> None:
    _local_put(player_id, payload, ts)
    store = store if store is not None else _default_store()
    if store is not None:
        try:
            store.set_json(_NS, (str(player_id),), payload, ts,
                           STORE_TTL_SECONDS)
        except Exception:
            logger.debug("[player-news-swr] shared put failed", exc_info=True)


def _refresh_async(player_id: str, builder: Callable[[], Optional[dict]],
                   store=None) -> bool:
    """Start the background refresh for one player. False when a refresh
    is already in flight (or the thread could not start)."""
    pid = str(player_id)
    with _INFLIGHT_LOCK:
        if pid in _INFLIGHT:
            return False
        _INFLIGHT.add(pid)

    def _run():
        try:
            payload = builder()
            if isinstance(payload, dict):
                _write(pid, payload, time.time(), store=store)
        except Exception:
            logger.debug("[player-news-swr] refresh failed for %s",
                         pid, exc_info=True)
        finally:
            with _INFLIGHT_LOCK:
                _INFLIGHT.discard(pid)

    try:
        t = threading.Thread(target=_run, name=f"news-swr-{pid}",
                             daemon=True)
        with _INFLIGHT_LOCK:
            _THREADS[pid] = t
        t.start()
        return True
    except Exception:
        with _INFLIGHT_LOCK:
            _INFLIGHT.discard(pid)
        return False


def get_or_refresh(player_id: str,
                   builder: Callable[[], Optional[dict]],
                   store=None, now: Optional[float] = None) -> Optional[dict]:
    """SWR read: fresh hit serves; stale hit serves + background
    refresh; only a true cold miss builds synchronously via builder."""
    now = float(now if now is not None else time.time())
    hit = _read(player_id, store=store)
    if hit is not None:
        ts, payload = hit
        age = now - ts
        if age < FRESH_TTL_SECONDS:
            return payload
        if age < STALE_TTL_SECONDS:
            _refresh_async(player_id, builder, store=store)
            return payload
    payload = builder()
    if isinstance(payload, dict):
        _write(player_id, payload, time.time(), store=store)
    return payload


def wait_for_refresh(player_id: str, timeout: float = 5.0) -> bool:
    """Join the in-flight background refresh for a player (tests)."""
    with _INFLIGHT_LOCK:
        t = _THREADS.get(str(player_id))
    if t is None:
        return False
    t.join(timeout)
    return not t.is_alive()


def clear_local() -> None:
    with _LOCAL_LOCK:
        _LOCAL.clear()
    with _INFLIGHT_LOCK:
        _THREADS.clear()
