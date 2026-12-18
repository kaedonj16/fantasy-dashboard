"""Shared cached reader for per-player value history.

The modal chart, the player-details deferred build and the standalone
``/api/player-value-history`` endpoint all read the same rows from
``data_building.player_value_history.get_player_value_history``. Only the
app.py path used to go through the cached reader (256-entry in-process
LRU, 1h TTL, plus the shared Redis store under the ``vh`` namespace in
``dashboard_services.player_details_store``); the standalone endpoint
called the raw reader directly, so on a 1-worker x 4-thread server that
recycles every 1,000-2,000 requests it re-paid the DB read on nearly
every open.

This module is that cached reader, shared by both callers. The caller
supplies:

- ``reader``: the raw reader callable. app.py passes its own module
  global (so ``app.get_player_value_history`` monkeypatches keep
  working); routes/players_bp passes its module global for the same
  reason.
- ``local_cache``: the caller's in-process LRU dict, shaped
  ``key -> (ts, rows)``. app.py passes its long-standing
  ``_VALUE_HISTORY_CACHE`` so existing cache clears keep working;
  players_bp passes its own dict.

Freshness is unchanged from the app-level cache it replaces: 1h TTL in
both layers (values are rebuilt daily). Fail-soft contract matches
``player_details_store``: any shared-store problem is just a miss, and
the in-process LRU still serves. Reader exceptions propagate to the
caller (app.py's wrapper converts them to ``[]`` as before; the
blueprint route keeps its previous error behaviour).
"""
from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

VALUE_HISTORY_TTL = 3600  # values are rebuilt daily; an hour is safely fresh
VALUE_HISTORY_MAX = 256   # ~45KB/player in-process bound
SHARED_NAMESPACE = "vh"


def _lru_put(cache: dict, key, value, cap: int) -> None:
    try:
        if key in cache:
            del cache[key]
        cache[key] = value
        while len(cache) > cap:
            cache.pop(next(iter(cache)))
    except Exception:
        logger.debug("[value history] LRU put failed", exc_info=True)


def cache_key(player_id, days, league_type, league_size, scoring_type):
    st = ("redraft" if str(scoring_type or "dynasty").strip().lower()
          == "redraft" else "dynasty")
    return (str(player_id), int(days), str(league_type),
            int(league_size), st)


def cached_value_history(player_id, *, days, league_type, league_size,
                         scoring_type="dynasty", reader, local_cache,
                         always_pass_scoring_type=False):
    """Reader rows through the LRU + shared-store cache. May raise
    whatever ``reader`` raises; shared-store failures never raise."""
    key = cache_key(player_id, days, league_type, league_size, scoring_type)
    st = key[4]
    now = time.time()
    hit = local_cache.get(key)
    if hit and now - hit[0] < VALUE_HISTORY_TTL:
        local_cache[key] = local_cache.pop(key)  # LRU refresh
        return hit[1]
    # Shared cache: a sibling worker (or this worker before a recycle)
    # may already have paid the DB query. Fail-soft: any Redis problem
    # is just a miss.
    try:
        from dashboard_services import player_details_store as _pd_store
        _shared = _pd_store.get_json(SHARED_NAMESPACE, key, VALUE_HISTORY_TTL)
        if _shared is not None and isinstance(_shared.get("payload"), list):
            _rows = _shared["payload"]
            _lru_put(local_cache, key, (_shared["ts"], _rows),
                     VALUE_HISTORY_MAX)
            return _rows
    except Exception:
        logger.debug("[value history] shared cache read failed",
                     exc_info=True)
    # scoring_type is only passed for redraft unless the caller asks for
    # it always: dynasty is the reader's own default, and omitting it
    # keeps the long-standing app.py monkeypatch contract (tests stub
    # app.get_player_value_history without the kwarg) working exactly as
    # before. routes/players_bp always passed it, so it opts in.
    kwargs = {}
    if st == "redraft" or always_pass_scoring_type:
        kwargs["scoring_type"] = st
    rows = reader(
        str(player_id), days=int(days),
        league_type=str(league_type), league_size=int(league_size),
        **kwargs,
    ) or []
    _lru_put(local_cache, key, (now, rows), VALUE_HISTORY_MAX)
    try:
        from dashboard_services import player_details_store as _pd_store
        _pd_store.set_json(SHARED_NAMESPACE, key, rows, now,
                           VALUE_HISTORY_TTL)
    except Exception:
        logger.debug("[value history] shared cache write failed",
                     exc_info=True)
    return rows
