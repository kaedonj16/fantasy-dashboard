"""Per-player precompute bundles for the player modal.

The modal's deferred sections (365-day value history in both formats,
value trend, prospect data, breakout flags, tab eligibility, rookie flag)
are league-independent: every viewer of a player gets the same bytes.
They used to be built on the first click, per gunicorn worker, and the
build died with every worker recycle (``--max-requests 1000`` + jitter on
a 1-worker x 4-thread server). This module stores those finished
deferred subsets in the shared store (Redis via
``dashboard_services.player_details_store``, fail-soft to a bounded
in-process dict) BEFORE any click, keyed by player + season + league
type/size + model-value timestamp, so a click is a read, not a build.

Freshness contract:
- FRESH_TTL (900s) matches the existing player-details payload TTL: a
  bundle younger than that is served as-is.
- STALE_TTL (6h) is the stale-while-recompute bound. Every field in the
  bundle is daily-cadence data (values/history refresh daily, prospect
  data is static per class, eligibility/breakout change on data
  refreshes, not intra-hour), so serving a bundle up to 6h old while a
  background recompute runs cannot show anything a same-day refresh
  would not already have shown. Past 6h the bundle is a miss and the
  caller falls back to today's on-demand build.
- The model-value timestamp is part of the exact key, so a value
  refresh invalidates the fresh entry naturally; the "latest" pointer
  (same player/format, no timestamp) is what the stale path reads when
  the timestamp has moved.

Progress for a precompute pass lives in the shared store too, so a
worker recycle mid-pass resumes where the last worker stopped instead
of restarting from the top of the pool. All store failures degrade to
the in-process fallback and never raise into a request.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

FRESH_TTL_SECONDS = 900          # matches _PLAYER_DETAILS_TTL in app.py
STALE_TTL_SECONDS = 6 * 3600     # stale-while-recompute bound (see above)
STORE_TTL_SECONDS = STALE_TTL_SECONDS
DEFAULT_MAX_PER_PASS = 60        # players per pass (each in DEFAULT_COMBOS)
# The modal's formats: both scoring types at every standard league size
# the modal serves (8, 10, 12, 14). Size-12 leagues used to get no
# bundles at all (only size 10 was precomputed), so every modal open in
# a 12-team league paid the cold deferred build; the same miss applied
# to 8- and 14-team leagues until the combo set covered them too. The
# per-pass player cap above still bounds a pass; the jobs-app
# precompute pass (scripts/precompute_portfolio_players.py) is what
# drains the larger combo set off-web.
DEFAULT_COMBOS = (("1qb", 8), ("sf", 8), ("1qb", 10), ("sf", 10),
                  ("1qb", 12), ("sf", 12), ("1qb", 14), ("sf", 14))

_BUNDLE_NS = "pdb"               # bundle payloads (exact + latest keys)
_PROGRESS_NS = "pdp"             # pass progress

# In-process fallback, used when the shared store is unconfigured, down,
# or disabled. Bounded; the shared store is the durable layer.
_LOCAL: dict = {}
_LOCAL_LOCK = threading.Lock()
_LOCAL_MAX = 2048


def max_per_pass() -> int:
    try:
        return max(1, int(os.getenv(
            "PLAYER_PRECOMPUTE_MAX_PER_PASS", str(DEFAULT_MAX_PER_PASS))))
    except (TypeError, ValueError):
        return DEFAULT_MAX_PER_PASS


def _default_store():
    try:
        from dashboard_services import player_details_store as _store
        return _store
    except Exception:
        return None


def _local_put(namespace: str, key_parts, wrapper: dict, ts: float) -> None:
    key = (namespace, repr(tuple(key_parts)))
    with _LOCAL_LOCK:
        _LOCAL[key] = (ts, wrapper)
        if len(_LOCAL) > _LOCAL_MAX:
            oldest = min(_LOCAL, key=lambda k: _LOCAL[k][0])
            _LOCAL.pop(oldest, None)


def _local_get(namespace: str, key_parts, ttl_seconds: float, now: float):
    key = (namespace, repr(tuple(key_parts)))
    with _LOCAL_LOCK:
        hit = _LOCAL.get(key)
    if not hit:
        return None
    ts, wrapper = hit
    if now - ts >= float(ttl_seconds):
        return None
    return {"ts": ts, "payload": wrapper}


def _store_get(store, namespace: str, key_parts, ttl_seconds: float,
               now: float):
    """Shared-store first, in-process fallback second. Never raises."""
    if store is not None:
        try:
            hit = store.get_json(namespace, key_parts, ttl_seconds)
            if hit is not None and isinstance(hit.get("payload"), dict):
                return hit
        except Exception:
            logger.debug("[player-precompute] shared get failed",
                         exc_info=True)
    return _local_get(namespace, key_parts, ttl_seconds, now)


def _store_put(store, namespace: str, key_parts, wrapper: dict,
               ts: float) -> bool:
    ok = False
    if store is not None:
        try:
            ok = bool(store.set_json(
                namespace, key_parts, wrapper, ts, STORE_TTL_SECONDS))
        except Exception:
            logger.debug("[player-precompute] shared put failed",
                         exc_info=True)
    _local_put(namespace, key_parts, wrapper, ts)
    return ok


def bundle_key_parts(player_id, season, league_type, league_size,
                     model_ts):
    return (str(player_id), int(season), str(league_type),
            int(league_size), float(model_ts or 0))


def latest_key_parts(player_id, season, league_type, league_size):
    return (str(player_id), int(season), str(league_type),
            int(league_size), "latest")


def put_bundle(player_id, season, league_type, league_size, model_ts,
               bundle, ts: Optional[float] = None, store=None) -> bool:
    """Store a built bundle under its exact (model-ts) key and under the
    latest pointer the stale path reads. Returns True when the shared
    store accepted it. Never raises."""
    if not isinstance(bundle, dict) or not bundle:
        return False
    ts = float(ts if ts is not None else time.time())
    wrapper = {"model_ts": float(model_ts or 0), "bundle": bundle}
    store = store if store is not None else _default_store()
    ok = _store_put(store, _BUNDLE_NS, bundle_key_parts(
        player_id, season, league_type, league_size, model_ts),
        wrapper, ts)
    _store_put(store, _BUNDLE_NS, latest_key_parts(
        player_id, season, league_type, league_size), wrapper, ts)
    return ok


def get_bundle(player_id, season, league_type, league_size, model_ts,
               now: Optional[float] = None, allow_stale: bool = True,
               store=None):
    """Return ``(bundle, status)``: status "fresh" for an exact-key hit
    inside FRESH_TTL, "stale" for any bundle inside STALE_TTL when the
    exact entry is missing/expired or the model timestamp moved, else
    ``(None, None)``. Never raises."""
    now = float(now if now is not None else time.time())
    store = store if store is not None else _default_store()
    try:
        hit = _store_get(store, _BUNDLE_NS, bundle_key_parts(
            player_id, season, league_type, league_size, model_ts),
            FRESH_TTL_SECONDS, now)
        if hit is not None:
            payload = hit.get("payload") or {}
            if isinstance(payload.get("bundle"), dict):
                return payload["bundle"], "fresh"
        if not allow_stale:
            return None, None
        # Stale candidates: the exact key past its fresh TTL, or the
        # latest pointer (covers a moved model timestamp).
        for parts in (
            bundle_key_parts(player_id, season, league_type, league_size,
                             model_ts),
            latest_key_parts(player_id, season, league_type, league_size),
        ):
            hit = _store_get(store, _BUNDLE_NS, parts,
                             STALE_TTL_SECONDS, now)
            if hit is not None:
                payload = hit.get("payload") or {}
                if isinstance(payload.get("bundle"), dict):
                    return payload["bundle"], "stale"
        return None, None
    except Exception:
        logger.debug("[player-precompute] get failed", exc_info=True)
        return None, None


def priority_order(rows, priority_ids=()) -> list:
    """Player ids in precompute order: explicitly prioritised ids first
    (rostered players, in the order given), then the valued pool by
    descending max(1QB, SF) value. Zero-value non-rookies and draft
    picks are skipped -- the modal build for them is cheap and rare.
    Deduped, ids as strings."""
    seen: set = set()
    out: list = []
    for pid in (priority_ids or ()):
        pid = str(pid or "")
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)

    def _val(row):
        try:
            return max(float(row.get("value") or 0),
                       float(row.get("sf_value") or 0))
        except (TypeError, ValueError):
            return 0.0

    valued = []
    for row in (rows or []):
        if not isinstance(row, dict):
            continue
        pid = str(row.get("id") or "")
        if not pid or pid in seen:
            continue
        if str(row.get("position") or "").upper() == "PICK":
            continue
        if _val(row) <= 0 and not row.get("is_rookie"):
            continue
        valued.append((_val(row), pid))
    valued.sort(key=lambda t: t[0], reverse=True)
    for _v, pid in valued:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def _progress_key_parts(season, model_ts):
    return (int(season), float(model_ts or 0))


def get_progress(season, model_ts, store=None) -> dict:
    """Pass progress from the shared store: {"done": [ids], "ts": float}.
    Empty on any miss/failure. Never raises."""
    store = store if store is not None else _default_store()
    hit = _store_get(store, _PROGRESS_NS,
                     _progress_key_parts(season, model_ts),
                     STORE_TTL_SECONDS, time.time())
    if hit is not None:
        payload = hit.get("payload") or {}
        done = payload.get("done")
        if isinstance(done, list):
            return {"done": [str(x) for x in done],
                    "ts": float(payload.get("ts") or hit.get("ts") or 0)}
    return {"done": [], "ts": 0.0}


def mark_done(season, model_ts, player_id, store=None) -> None:
    """Record one finished player in the shared progress. Never raises."""
    try:
        store = store if store is not None else _default_store()
        prog = get_progress(season, model_ts, store=store)
        done = prog["done"]
        if str(player_id) not in done:
            done.append(str(player_id))
        _store_put(store, _PROGRESS_NS,
                   _progress_key_parts(season, model_ts),
                   {"done": done, "ts": time.time()}, time.time())
    except Exception:
        logger.debug("[player-precompute] progress write failed",
                     exc_info=True)


def next_batch(ordered_ids, done_ids, cap: int) -> list:
    """The next resumable slice: ordered ids not yet done, up to cap."""
    done = {str(x) for x in (done_ids or ())}
    out = []
    for pid in (ordered_ids or ()):
        if str(pid) in done:
            continue
        out.append(pid)
        if len(out) >= max(1, int(cap)):
            break
    return out
