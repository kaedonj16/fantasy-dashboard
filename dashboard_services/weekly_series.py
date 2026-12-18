"""One shared per-player weekly-series service for the player modal.

Three modal endpoints used to re-derive the same per-player weekly
series independently, each under its own per-process cache:

- ``/api/player-game-logs`` (app.py) re-read the Sleeper week files,
  re-scored every week under the request's scoring settings, and joined
  the weekly advanced-metrics DB rows -- for every season on disk.
- ``/api/player-recent-form`` (app.py) was a near-copy of that build for
  one season, under a second cache.
- ``/api/player-weekly-metrics`` (routes/players_bp.py) merged the two
  DB weekly series (usage + advanced) plus the opponent map per request.

This module is the single home for those derivations and their caching:

- ``get_series`` / ``put_series``: the file-built series (schedule/bye/
  DNP rows + scored stat lines + the advanced-metrics join) for one
  (player, season, scoring signature), cached in the shared store
  (Redis via ``dashboard_services.player_details_store``, namespace
  ``wseries``) with a bounded in-process fallback. The build itself
  lives in app.py (``_weekly_series_base``) because its inputs -- the
  parse-once Sleeper week index and the schedule files -- are app.py
  internals; both file-built endpoints call that one builder, so the
  two feeds can never drift apart again.
- ``get_weekly_metrics_weeks``: the DB weekly series assembly (usage
  series + advanced series merged by week + opponent/team attachment)
  for /api/player-weekly-metrics, cached the same way (namespace
  ``wmetrics``).

Freshness: TTL_SECONDS = 300 matches the game-log / recent-form /
metrics response caches this replaces -- no freshness change. Every
store failure degrades to the in-process cache or a direct build and
never raises into a request.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

TTL_SECONDS = 300  # matches _GAME_LOGS_CACHE_TTL / _METRICS_RESPONSE_TTL

_SERIES_NS = "wseries"
_METRICS_NS = "wmetrics"

_LOCAL: dict = {}
_LOCAL_LOCK = threading.Lock()
_LOCAL_MAX = 1024


def _default_store():
    try:
        from dashboard_services import player_details_store as _store
        return _store
    except Exception:
        return None


def scoring_sig(scoring_settings) -> str:
    """The scoring signature both file-built feeds key on: md5 of the
    sorted-JSON scoring settings, first 12 hex chars -- byte-identical
    to app.py's _game_logs_cache_key signature so old and new cache keys
    agree on what "same scoring" means."""
    try:
        return hashlib.md5(
            json.dumps(scoring_settings, sort_keys=True,
                       default=str).encode("utf-8")
        ).hexdigest()[:12]
    except Exception:
        return "0"


def _local_get(namespace: str, key_parts, ttl_seconds: float, now: float):
    key = (namespace, repr(tuple(key_parts)))
    with _LOCAL_LOCK:
        hit = _LOCAL.get(key)
    if not hit:
        return None
    ts, payload = hit
    if now - ts >= float(ttl_seconds):
        return None
    return payload


def _local_put(namespace: str, key_parts, payload, ts: float) -> None:
    key = (namespace, repr(tuple(key_parts)))
    with _LOCAL_LOCK:
        _LOCAL[key] = (ts, payload)
        if len(_LOCAL) > _LOCAL_MAX:
            oldest = min(_LOCAL, key=lambda k: _LOCAL[k][0])
            _LOCAL.pop(oldest, None)


def _shared_get(namespace: str, key_parts, store=None):
    store = store if store is not None else _default_store()
    if store is None:
        return None
    try:
        hit = store.get_json(namespace, key_parts, TTL_SECONDS)
        if hit is not None:
            return hit.get("payload")
    except Exception:
        logger.debug("[weekly-series] shared get failed", exc_info=True)
    return None


def _shared_put(namespace: str, key_parts, payload, ts: float,
                store=None) -> None:
    store = store if store is not None else _default_store()
    if store is None:
        return
    try:
        store.set_json(namespace, key_parts, payload, ts, TTL_SECONDS)
    except Exception:
        logger.debug("[weekly-series] shared put failed", exc_info=True)


def get_series(player_id, season, sig, store=None) -> Optional[dict]:
    """Cached file-built series for (player, season, scoring signature):
    ``{"rows": [...], "season_team": str}`` or None on any miss."""
    parts = (str(player_id), int(season), str(sig))
    now = time.time()
    payload = _local_get(_SERIES_NS, parts, TTL_SECONDS, now)
    if payload is not None:
        return payload
    payload = _shared_get(_SERIES_NS, parts, store=store)
    if payload is not None and isinstance(payload, dict) \
            and isinstance(payload.get("rows"), list):
        _local_put(_SERIES_NS, parts, payload, now)
        return payload
    return None


def put_series(player_id, season, sig, rows, season_team, store=None) -> None:
    parts = (str(player_id), int(season), str(sig))
    payload = {"rows": rows, "season_team": season_team or ""}
    now = time.time()
    _local_put(_SERIES_NS, parts, payload, now)
    _shared_put(_SERIES_NS, parts, payload, now, store=store)


def build_weekly_metrics_weeks(player_id, season) -> list:
    """The /api/player-weekly-metrics week assembly, moved verbatim from
    routes/players_bp.py: usage series, advanced series merged in by
    week, then each week's team + opponent attached. Fail-soft per layer
    exactly as the route was (a failed layer leaves the weeks without
    that layer's fields)."""
    import logging as _logging
    _log = _logging.getLogger(__name__)
    try:
        from data_building.weekly_metrics import get_player_weekly_series
        weeks = get_player_weekly_series(player_id, season)
    except Exception as exc:
        _log.warning("[player-weekly-metrics] %s failed: %s", player_id, exc)
        weeks = []
    try:
        from data_building.advanced_metrics import get_player_weekly_adv_series
        adv = get_player_weekly_adv_series(player_id, season)
        if adv:
            by_week = {int(w["week"]): w for w in weeks
                       if w.get("week") is not None}
            for ar in adv:
                wk = int(ar.get("week"))
                tgt = by_week.get(wk)
                if tgt is None:
                    tgt = {"week": wk}
                    weeks.append(tgt)
                    by_week[wk] = tgt
                for k, v in ar.items():
                    if k != "week":
                        tgt[k] = v
            weeks.sort(key=lambda w: int(w.get("week") or 0))
    except Exception as exc:
        _log.warning("[player-weekly-metrics] adv merge %s failed: %s",
                     player_id, exc)
    try:
        from data_building.external_data.player_current_team import (
            normalize_nfl_team,
        )
        from data_building.external_data.player_team_history import (
            team_for_week,
        )
        from data_building.weekly_metrics import week_opponent_map
        _omap: dict = {}
        for w in weeks:
            wk = w.get("week")
            if wk is None:
                continue
            wk = int(wk)
            team = team_for_week(str(player_id), season, wk)
            if not team:
                continue
            w["team"] = normalize_nfl_team(team) or team
            omap = _omap.get(wk)
            if omap is None:
                omap = week_opponent_map(season, wk)
                _omap[wk] = omap
            opp = omap.get(team)
            if opp:
                w["opponent"] = opp
    except Exception as exc:
        _log.debug("[player-weekly-metrics] opponent merge %s failed: %s",
                   player_id, exc)
    return weeks


def get_weekly_metrics_weeks(player_id, season, store=None) -> list:
    """Cached ``build_weekly_metrics_weeks``: shared store first, then
    the in-process fallback, then a direct build. Never raises."""
    parts = (str(player_id), int(season))
    now = time.time()
    payload = _local_get(_METRICS_NS, parts, TTL_SECONDS, now)
    if payload is not None:
        return payload
    payload = _shared_get(_METRICS_NS, parts, store=store)
    if payload is not None and isinstance(payload, list):
        _local_put(_METRICS_NS, parts, payload, now)
        return payload
    weeks = build_weekly_metrics_weeks(player_id, season)
    _local_put(_METRICS_NS, parts, weeks, now)
    _shared_put(_METRICS_NS, parts, weeks, now, store=store)
    return weeks


def clear_local() -> None:
    with _LOCAL_LOCK:
        _LOCAL.clear()
