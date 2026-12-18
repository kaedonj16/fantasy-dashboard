"""Season defensive-rankings precompute for /api/player-def-rankings.

The route used to re-run the whole season aggregation (weeks 1-18 x
every team over the Sleeper week files, then a sort per metric) on every
per-process cache miss -- and a repeat could measure SLOWER than the
first call when it landed on a recycled worker. The aggregation is
identical for every viewer, so it is computed once per season and kept
in the shared store (Redis via
``dashboard_services.player_details_store``, namespace ``defrank``)
with a bounded in-process fallback: the first touch computes and
stores, every repeat (any worker) is a shared hit.

Freshness: TTL_SECONDS = 900 matches the route's existing
_DEF_RANKINGS_CACHE_TTL -- no freshness change. All store failures
degrade to the in-process cache or a direct compute; never raises.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

TTL_SECONDS = 900  # matches _DEF_RANKINGS_CACHE_TTL in app.py
_NS = "defrank"

_LOCAL: dict = {}           # season -> (ts, precompute)
_LOCAL_LOCK = threading.Lock()
_LOCAL_MAX = 8


def _default_store():
    try:
        from dashboard_services import player_details_store as _store
        return _store
    except Exception:
        return None


def compute_season_def_rankings(season: int, rows_fn: Callable,
                                teams, vs_teams: Optional[dict]) -> dict:
    """The season aggregation, moved verbatim from the route:
    per-team totals over weeks 1-18 plus per-metric value/rank for every
    team. ``rows_fn(season, week)`` is app.py's _week_stat_index_rows;
    ``vs_teams`` is _compute_defense_vs_position(season)["teams"].
    Returns {"totals": ..., "metrics": {team: {metric: {...}}},
    "vs_position": {team: {...}}, "teams": [...]}."""
    totals = {t: {"games": 0, "pts_allow": 0.0, "yds_allow": 0.0,
                  "sack": 0.0, "takeaways": 0.0} for t in teams}
    for _wk in range(1, 19):
        _rows = rows_fn(int(season), _wk)
        if not _rows:
            continue
        for _t in teams:
            _row = _rows.get(_t)
            if not _row:
                continue
            if _row.get("pts_allow") is None and _row.get("sack") is None:
                continue
            _tt = totals[_t]
            _tt["games"] += 1
            _tt["pts_allow"] += float(_row.get("pts_allow") or 0)
            _tt["yds_allow"] += float(_row.get("yds_allow") or 0)
            _tt["sack"] += float(_row.get("sack") or 0)
            _tt["takeaways"] += (float(_row.get("int") or 0)
                                 + float(_row.get("fum_rec") or 0))

    def _metric(team: str, metric: str, per_game: bool,
                lower_better: bool) -> dict:
        _vals = []
        for _t in teams:
            _tt = totals[_t]
            if _tt["games"] <= 0:
                continue
            _v = _tt[metric] / _tt["games"] if per_game else _tt[metric]
            _vals.append((_t, _v))
        _vals.sort(key=lambda x: x[1], reverse=not lower_better)
        _ranks: dict = {}
        _prev = None
        _rk = 0
        for _i, (_t, _v) in enumerate(_vals):
            if _prev is None or _v != _prev:
                _rk = _i + 1
                _prev = _v
            _ranks[_t] = _rk
        _mine = totals[team]
        if _mine["games"] <= 0:
            return {"value": None, "rank": None, "teams": len(_vals)}
        _v = _mine[metric] / _mine["games"] if per_game else _mine[metric]
        return {"value": round(_v, 1), "rank": _ranks.get(team),
                "teams": len(_vals)}

    metrics = {}
    for _t in teams:
        metrics[_t] = {
            "pts_allow_pg": _metric(_t, "pts_allow", True, True),
            "yds_allow_pg": _metric(_t, "yds_allow", True, True),
            "sacks": _metric(_t, "sack", False, False),
            "takeaways": _metric(_t, "takeaways", False, False),
        }
    return {
        "totals": totals,
        "metrics": metrics,
        "vs_position": vs_teams or {},
        "teams": list(teams),
    }


def payload_for(precompute: dict, abbr: str, season: int) -> dict:
    """One team's route payload from a season precompute -- the exact
    shape /api/player-def-rankings has always returned."""
    totals = (precompute or {}).get("totals") or {}
    metrics = (precompute or {}).get("metrics") or {}
    vs = (precompute or {}).get("vs_position") or {}
    return {
        "team": abbr,
        "season": season,
        "games": (totals.get(abbr) or {}).get("games", 0),
        "metrics": metrics.get(abbr) or {
            "pts_allow_pg": {"value": None, "rank": None, "teams": 0},
            "yds_allow_pg": {"value": None, "rank": None, "teams": 0},
            "sacks": {"value": None, "rank": None, "teams": 0},
            "takeaways": {"value": None, "rank": None, "teams": 0},
        },
        "vs_position": vs.get(abbr) or {},
    }


def get_season_def_rankings(season: int, builder: Callable[[], dict],
                            store=None) -> dict:
    """Shared-store first, in-process second, builder on a miss (the
    builder's result is stored for every later repeat). Never raises
    except from the builder itself, matching the old route behavior."""
    season = int(season)
    now = time.time()
    with _LOCAL_LOCK:
        hit = _LOCAL.get(season)
    if hit is not None and now - hit[0] < TTL_SECONDS:
        return hit[1]
    store = store if store is not None else _default_store()
    if store is not None:
        try:
            env = store.get_json(_NS, (season,), TTL_SECONDS)
            if env is not None and isinstance(env.get("payload"), dict):
                payload = env["payload"]
                with _LOCAL_LOCK:
                    _LOCAL[season] = (float(env.get("ts") or now), payload)
                return payload
        except Exception:
            logger.debug("[def-rankings] shared get failed", exc_info=True)
    precompute = builder()
    ts = time.time()
    with _LOCAL_LOCK:
        _LOCAL[season] = (ts, precompute)
        if len(_LOCAL) > _LOCAL_MAX:
            oldest = min(_LOCAL, key=lambda k: _LOCAL[k][0])
            _LOCAL.pop(oldest, None)
    if store is not None:
        try:
            store.set_json(_NS, (season,), precompute, ts, TTL_SECONDS)
        except Exception:
            logger.debug("[def-rankings] shared put failed", exc_info=True)
    return precompute


def clear_local() -> None:
    with _LOCAL_LOCK:
        _LOCAL.clear()
