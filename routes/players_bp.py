"""
Player data API endpoints.

Routes:
    /api/player-advanced-metrics/<player_id>
    /api/player-news/<player_id>
    /api/nfl-news
    /api/player-value-history/<player_id>
    /api/player-availability

Extracted from app.py to reduce monolith size.
Dependencies: dashboard_services.*, data_building.*, utils.* only - no app.py internals.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from datetime import date, datetime

from flask import Blueprint, jsonify, request, session

from dashboard_services.api import get_nfl_state
from data_building.player_value_history import get_player_value_history

logger = logging.getLogger(__name__)

players_bp = Blueprint("players", __name__)

# In-process LRU for the standalone value-history route, passed to
# dashboard_services.value_history_cache (the shared store is the
# durable layer; this dict mirrors app.py's _VALUE_HISTORY_CACHE shape).
_VALUE_HISTORY_ROUTE_CACHE: dict = {}  # key -> (time ts, rows list)


def _request_has_pro() -> bool:
    """Per-user PRO check for player-metric API calls. Fail closed."""
    from dashboard_services.subscriptions import has_premium_for_viewer
    try:
        return bool(has_premium_for_viewer(
            session.get("viewer_username"), session.get("viewer_user_id"),
            request.args.get("league_id"), request.args.get("platform", "sleeper"),
            None,
        ))
    except Exception:
        logger.debug("player-metrics PRO check failed", exc_info=True)
        return False

# ── Per-worker response cache for the weekly/advanced metrics routes ─────────
# Both routes are pure reads over weekly-granularity data (a 5-minute TTL
# cannot go visibly stale), but each request used to pay the full DB query
# set. Keys carry every input the payload varies by, including the PRO
# flag: the advanced payload is stripped for non-PRO viewers, so PRO and
# non-PRO responses must never share an entry. Mirrors _GAME_LOGS_CACHE.
_METRICS_RESPONSE_CACHE: dict = {}  # key -> (time ts, payload dict)
_METRICS_RESPONSE_TTL = 300  # seconds
_METRICS_RESPONSE_MAX = 256
_METRICS_RESPONSE_LOCK = threading.Lock()
# Shared-store namespace for the same response cache: the server is one
# worker recycled every 1,000-2,000 requests, so the in-process dict
# alone re-pays the underlying queries on every recycle. The shared
# layer follows the player_details_store fail-soft pattern; the
# in-process dict remains the fallback and keeps its exact TTL.
_METRICS_SHARED_NS = "mrc"


def _metrics_cache_get(key):
    with _METRICS_RESPONSE_LOCK:
        hit = _METRICS_RESPONSE_CACHE.get(key)
        if hit and time.time() - hit[0] < _METRICS_RESPONSE_TTL:
            return hit[1]
    try:
        from dashboard_services import player_details_store as _pd_store
        _shared = _pd_store.get_json(
            _METRICS_SHARED_NS, key, _METRICS_RESPONSE_TTL)
        if _shared is not None and isinstance(_shared.get("payload"), dict):
            _payload = _shared["payload"]
            with _METRICS_RESPONSE_LOCK:
                _METRICS_RESPONSE_CACHE[key] = (_shared["ts"], _payload)
            return _payload
    except Exception:
        logger.debug("[metrics cache] shared read failed", exc_info=True)
    return None


def _metrics_cache_put(key, payload) -> None:
    with _METRICS_RESPONSE_LOCK:
        _METRICS_RESPONSE_CACHE[key] = (time.time(), payload)
        if len(_METRICS_RESPONSE_CACHE) > _METRICS_RESPONSE_MAX:
            oldest = min(_METRICS_RESPONSE_CACHE,
                         key=lambda k: _METRICS_RESPONSE_CACHE[k][0])
            del _METRICS_RESPONSE_CACHE[oldest]
    try:
        from dashboard_services import player_details_store as _pd_store
        _pd_store.set_json(_METRICS_SHARED_NS, key, payload, time.time(),
                           _METRICS_RESPONSE_TTL)
    except Exception:
        logger.debug("[metrics cache] shared write failed", exc_info=True)


# Meta / non-numeric columns that ride along on a season snapshot. Blind
# float() on these 500s /api/player-advanced-metrics and the modal Adv
# Metrics tab shows "network hiccup".
_METRICS_NON_NUMERIC = frozenset({
    "player_id", "position", "id", "season", "as_of_date", "nfl_team",
})


def _jsonable_metrics(metrics: dict) -> dict:
    """Coerce a metrics row into JSON-safe numeric values for the modal.

    Season snapshots include VARCHAR (nfl_team) and boolean rookie flags.
    Those are omitted; dates are handled by the caller; non-finite numbers
    are dropped so Flask does not emit invalid JSON.
    """
    out: dict = {}
    for key, value in metrics.items():
        if key in _METRICS_NON_NUMERIC:
            continue
        if value is None:
            out[key] = None
            continue
        if isinstance(value, (bool, datetime, date)):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(number):
            continue
        out[key] = number
    return out


# ── /api/player-weekly-metrics/<player_id> ────────────────────────────────────

@players_bp.route("/api/player-weekly-metrics/<player_id>")
def api_player_weekly_metrics(player_id: str):
    """Week-by-week usage series (snap %, targets, touches, PPR pts) for the
    player modal's weekly trends view."""
    nfl_state = get_nfl_state() or {}
    season_str = (request.args.get("season") or "").strip()
    if season_str.isdigit():
        season = int(season_str)
    else:
        season = int(nfl_state.get("season") or datetime.now().year)
        # During the offseason the current season has no weeks yet.
        if str(nfl_state.get("season_type") or "").lower() == "off":
            season -= 1
    # This payload does not vary by viewer (no PRO stripping on this
    # route), so the key is just (player, resolved season).
    _wm_cache_key = ("weekly", str(player_id), season)
    _wm_cached = _metrics_cache_get(_wm_cache_key)
    if _wm_cached is not None:
        return jsonify(_wm_cached)
    # The week assembly (usage series + advanced merge + opponent
    # attachment) is the shared weekly-series service's: one build,
    # shared-store cached, consumed by this route only through it.
    from dashboard_services import weekly_series as _wseries
    weeks = _wseries.get_weekly_metrics_weeks(player_id, season)
    _wm_payload = {"player_id": str(player_id), "season": season, "weeks": weeks}
    _metrics_cache_put(_wm_cache_key, _wm_payload)
    return jsonify(_wm_payload)


# ── /api/player-advanced-metrics/<player_id> ──────────────────────────────────

@players_bp.route("/api/player-advanced-metrics/<player_id>")
def api_player_advanced_metrics(player_id: str):
    """
    Get advanced efficiency metrics for a specific player.

    Query params:
        season: NFL season year (e.g. 2025). Omit to use the default season
                (current season during regular season, most recent with data
                during offseason).

    Returns:
        {
            "player_id": "123",
            "position": "WR",
            "season": 2025,
            "available_seasons": [2025, 2024],
            "metrics": {
                "yards_per_target": 8.5,
                "catch_rate": 0.72,
                ...
            },
            "as_of_date": "2025-01-15"
        }
    """
    try:
        from data_building.advanced_metrics import (
            get_player_metrics,
            get_player_metrics_by_season,
            get_player_career_metrics,
            get_available_seasons_for_player,
            get_player_weekly_adv_range,
            parse_weeks_arg,
            get_available_metric_weeks,
            strip_premium_metrics,
            _normalize_position,
            parse_season_list,
        )

        # Determine default season from NFL state
        nfl_state = get_nfl_state() or {}
        nfl_season = int(nfl_state.get("season") or datetime.now().year)
        is_offseason = (nfl_state.get("season_type") or "").lower() == "off"

        # Parse requested season from query param. "career" or omitted = all
        # seasons. "2024,2025,2022" = combine only those years that this player
        # actually has stored (others are dropped).
        requested_raw = request.args.get("season")
        requested_seasons = (
            parse_season_list(requested_raw)
            if requested_raw and requested_raw != "career" else []
        )
        is_multi_season = len(requested_seasons) > 1
        is_career_request = (
            requested_raw == "career" or requested_raw is None
        ) and not is_multi_season
        requested_season = requested_seasons[0] if len(requested_seasons) == 1 else None

        # Optional week filter: a single week (week=) or an inclusive range
        # (week_start=/week_end=). A single week is treated as start == end.
        # Week ranges are per-season, so they are ignored for multi-year views.
        _ws = request.args.get("week_start")
        _we = request.args.get("week_end")
        _wk = request.args.get("week")
        _weeks_raw = request.args.get("weeks")
        # Non-contiguous week set (weeks=5,9,10,11,12) from the modal chip
        # selector: when present and valid it wins over the range params.
        selected_weeks = None if is_multi_season else parse_weeks_arg(_weeks_raw)
        week_lo = week_hi = None
        if selected_weeks:
            week_lo, week_hi = selected_weeks[0], selected_weeks[-1]
        elif not is_multi_season and _ws and _ws.isdigit() and _we and _we.isdigit():
            week_lo, week_hi = int(_ws), int(_we)
            if week_lo > week_hi:
                week_lo, week_hi = week_hi, week_lo
        elif not is_multi_season and _wk and _wk.isdigit():
            week_lo = week_hi = int(_wk)

        # Response cache: the payload varies by the season/week params,
        # by league (VORP/WAR use the league's team count), and by PRO
        # status (PRO metrics are stripped for non-PRO viewers), so the
        # key carries all of them. Only the success payload is stored;
        # the 404/500 paths below are never cached.
        _am_cache_key = (
            "advanced", str(player_id), requested_raw, _ws, _we, _wk,
            ",".join(str(w) for w in selected_weeks) if selected_weeks else None,
            (request.args.get("league_id") or "").strip(),
            (request.args.get("platform") or "sleeper").strip(),
            _request_has_pro(),
        )
        _am_cached = _metrics_cache_get(_am_cache_key)
        if _am_cached is not None:
            return jsonify(_am_cached)

        # Get all seasons with data for this player
        available_seasons = get_available_seasons_for_player(str(player_id))

        # Choose target season: explicit request → current (if in-season) → most recent
        if requested_season:
            target_season = requested_season
        elif is_multi_season:
            target_season = None
        elif not is_offseason and nfl_season in available_seasons:
            target_season = nfl_season
        elif available_seasons:
            target_season = available_seasons[0]  # most recent season with data
        else:
            target_season = nfl_season

        # Fetch metrics
        if is_multi_season:
            avail = set(available_seasons)
            requested_seasons = [s for s in requested_seasons if s in avail]
            if len(requested_seasons) > 1:
                metrics = get_player_career_metrics(
                    str(player_id), seasons=requested_seasons,
                )
                target_season = None
            elif len(requested_seasons) == 1:
                # Only one of the requested years exists for this player.
                is_multi_season = False
                requested_season = requested_seasons[0]
                target_season = requested_season
                metrics = get_player_metrics_by_season(str(player_id), requested_season)
            else:
                metrics = None
        elif is_career_request:
            # Career mode - aggregate across all seasons
            metrics = get_player_career_metrics(str(player_id))
            target_season = None
        elif requested_season:
            # Specific season requested
            metrics = get_player_metrics_by_season(str(player_id), requested_season)
            target_season = requested_season
        elif not is_offseason and nfl_season in available_seasons:
            # Current season (in-season)
            metrics = get_player_metrics_by_season(str(player_id), nfl_season)
            target_season = nfl_season
        elif available_seasons:
            # Most recent season with data
            target_season = available_seasons[0]
            metrics = get_player_metrics_by_season(str(player_id), target_season)
        else:
            # Fallback to latest
            metrics = get_player_metrics(str(player_id))
            target_season = None

        # Weeks that have per-week advanced metrics for the resolved season
        # (powers the modal's week picker). Only meaningful for a real season.
        available_weeks = []
        if not is_career_request and target_season:
            try:
                available_weeks = get_available_metric_weeks(str(player_id), int(target_season))
            except Exception:
                available_weeks = []

        # If a week (or week range) is requested, swap in the aggregated values.
        # The weekly store only holds the new free metrics, so season-only tiles
        # (PFF grades, role score, usage) are intentionally absent in week view.
        active_week_start = active_week_end = None
        active_weeks = None
        if week_lo is not None and not is_career_request and target_season:
            if selected_weeks:
                wk_metrics = get_player_weekly_adv_range(
                    str(player_id), int(target_season), int(week_lo), int(week_hi),
                    weeks=selected_weeks)
            else:
                wk_metrics = get_player_weekly_adv_range(
                    str(player_id), int(target_season), int(week_lo), int(week_hi))
            if wk_metrics:
                wk_metrics.setdefault("season", target_season)
                wk_metrics.setdefault("as_of_date", None)
                metrics = wk_metrics
                active_week_start, active_week_end = int(week_lo), int(week_hi)
                if selected_weeks:
                    active_weeks = list(selected_weeks)

        if not metrics:
            return jsonify({
                "player_id": str(player_id),
                "error": "No metrics available for this player"
            }), 404

        # Extract and clean metadata fields
        as_of_date = str(metrics.pop("as_of_date", None))
        season_val = metrics.pop("season", target_season)
        metrics.pop("id", None)

        metrics_payload = _jsonable_metrics(metrics)

        # Blend usage-based role score with PFF quality grades for a single
        # evaluation signal used by the modal. Role score itself is an internal
        # signal (feeds the breakout engine) and is NOT surfaced on the front
        # end -- read it from the raw metrics, then strip it from the payload.
        role = metrics.get("role_score")
        off = metrics_payload.get("grades_offense")
        rush = metrics_payload.get("pff_rushing_grade")
        ppass = metrics_payload.get("pff_passing_grade")

        quality = ppass if metrics.get("position") == "QB" else (rush or off)
        if role is not None and quality is not None:
            metrics_payload["player_evaluation_score"] = round((float(role) * 0.65) + (float(quality) * 0.35), 1)
        elif role is not None:
            metrics_payload["player_evaluation_score"] = round(float(role), 1)
        elif quality is not None:
            metrics_payload["player_evaluation_score"] = round(float(quality), 1)

        metrics_payload.pop("role_score", None)  # internal-only; never shown

        # Derive per-game rates from totals when not already present (season view).
        # expected_ppr_per_game is the free xFP metric: it anchors the Key
        # Metrics / Start-Sit views and the compare Advanced Metrics tab, while
        # the season-total expected_ppr stays PRO-gated. Deriving it here (before
        # the PRO strip below) keeps it visible to everyone.
        _g = metrics_payload.get('games')
        if _g and not is_career_request:
            for _tot, _pg in [('total_targets', 'targets_per_game'),
                               ('total_receptions', 'receptions_per_game'),
                               ('total_touches', 'touches_per_game'),
                               ('expected_ppr', 'expected_ppr_per_game')]:
                if metrics_payload.get(_tot) is not None and metrics_payload.get(_pg) is None:
                    metrics_payload[_pg] = float(metrics_payload[_tot]) / float(_g)

        # VORP/WAR: season-only value metrics, computed league-aware via the
        # same replacement-level math as the leaderboard. Skipped for career and
        # week-range views since they are full-season figures.
        if not is_career_request and active_week_start is None and target_season:
            try:
                from data_building.advanced_metrics import get_player_value_metrics
                _nt = 12
                _lid = (request.args.get("league_id") or "").strip()
                if _lid:
                    try:
                        from app import get_league_ctx_from_cache
                        _pf = (request.args.get("platform") or "sleeper").strip()
                        _vctx = get_league_ctx_from_cache(_pf, _lid, int(target_season)) or {}
                        _nt = int(_vctx.get("total_rosters") or 0) or 12
                    except Exception:
                        _nt = 12
                _vm = get_player_value_metrics(str(player_id), int(target_season), num_teams=_nt)
                for _vk, _vv in (_vm.get("metrics") or {}).items():
                    if _vv is not None:
                        metrics_payload[_vk] = float(_vv)
            except Exception:
                logger.debug("[player-advanced-metrics] value metrics unavailable", exc_info=True)

        # Strip PFF (premium) columns from the public response. The blended
        # evaluation score above already consumed the grades it needed; the raw
        # premium columns themselves are not redistributable, so they only ship
        # when EXPOSE_PREMIUM_METRICS is set (private/local use).
        metrics_payload = strip_premium_metrics(metrics_payload)

        # Strip PRO-gated metrics for non-PRO users. The leaderboard already
        # 403s these; the modal must not leak them.
        if not _request_has_pro():
            from data_building.advanced_metrics import strip_pro_metrics
            metrics_payload = strip_pro_metrics(metrics_payload)
            # player_evaluation_score is 65% role_score (PRO); don't leak it.
            metrics_payload.pop("player_evaluation_score", None)

        _am_payload = {
            "player_id": str(player_id),
            "position": _normalize_position(metrics.get("position")),
            "season": season_val,
            "week_start": active_week_start,
            "week_end": active_week_end,
            "weeks": active_weeks,
            "available_seasons": available_seasons,
            "available_weeks": available_weeks,
            "selected_seasons": requested_seasons if is_multi_season else (
                [int(target_season)] if target_season else []
            ),
            "metrics": metrics_payload,
            "as_of_date": as_of_date,
        }
        _metrics_cache_put(_am_cache_key, _am_payload)
        return jsonify(_am_payload)

    except Exception as e:
        logger.exception("[player-advanced-metrics] Error for %s", player_id)
        return jsonify({
            "player_id": str(player_id),
            "error": "Failed to retrieve metrics"
        }), 500


# ── /api/player-advanced-metrics-trend/<player_id> ────────────────────────────

@players_bp.route("/api/player-advanced-metrics-trend/<player_id>")
def api_player_advanced_metrics_trend(player_id: str):
    """Season-over-season trend for one or more advanced metrics.

    For every season the player has data, returns the metric's value plus that
    season's position-relative rank (and the size of the ranked pool), so the
    client can chart growth/decay both in absolute terms and vs. peers.

    Query params:
        metrics: comma-separated metric keys (e.g. yards_per_target,target_share).
                 Defaults to the first available metric for the player's position.
    """
    try:
        from data_building.advanced_metrics import (
            LEADERBOARD_METRICS,
            PREMIUM_METRICS,
            get_available_seasons_for_player,
            get_player_metrics_by_season,
            get_player_metric_ranks,
            strip_premium_metrics,
            premium_metrics_exposed,
            _normalize_position,
        )

        # Server response cache (300s, shared-store backed like the
        # sibling metrics routes): a repeat used to re-run the whole
        # per-season loop, including a full get_player_metric_ranks
        # call per season. The payload varies by the requested metric
        # set and by PRO status (PRO metrics are stripped from options
        # and series for non-PRO viewers), so the key carries both.
        # Only the full success payload below is stored.
        _trend_cache_key = (
            "adv-trend", str(player_id),
            (request.args.get("metrics") or "").strip(),
            _request_has_pro(),
        )
        _trend_cached = _metrics_cache_get(_trend_cache_key)
        if _trend_cached is not None:
            _trend_resp = jsonify(_trend_cached)
            _trend_resp.headers["Cache-Control"] = "private, max-age=300"
            return _trend_resp

        seasons = sorted(get_available_seasons_for_player(str(player_id)))
        if not seasons:
            return jsonify({"player_id": str(player_id), "position": None,
                            "seasons": [], "options": [], "requested": [], "series": {}})

        # Merged metrics per season (raw stored columns, premium stripped).
        per_season: dict = {}
        position = None
        _has_pro = _request_has_pro()
        from data_building.advanced_metrics import strip_pro_metrics as _strip_pro
        for yr in seasons:
            row = get_player_metrics_by_season(str(player_id), yr)
            if not row:
                continue
            if not position:
                position = _normalize_position(row.get("position"))
            _row = strip_premium_metrics(dict(row)) or {}
            # PRO metrics don't leak through the trend endpoint either.
            per_season[yr] = _strip_pro(_row, _has_pro) if not _has_pro else _row

        # Metrics trendable for THIS player: catalog entries that are stored as
        # real columns (exclude computed_sql leaderboard metrics so every point
        # is a genuine stored value) and carry data in at least one season.
        col_keys: set = set()
        for row in per_season.values():
            for k, v in row.items():
                if v is not None:
                    col_keys.add(k)

        expose_premium = premium_metrics_exposed()
        from data_building.advanced_metrics import PRO_METRICS as _PRO_METRICS
        options = []
        for key, spec in LEADERBOARD_METRICS.items():
            if spec.get("hidden") or spec.get("computed_sql"):
                continue
            if key not in col_keys:
                continue
            if not expose_premium and key in PREMIUM_METRICS:
                continue
            if not _has_pro and key in _PRO_METRICS:
                continue
            _pos = spec.get("positions") or []
            if position and _pos and position not in _pos:
                continue
            options.append({
                "key": key,
                "label": spec.get("label", key),
                "category": spec.get("category", ""),
                "pct": bool(spec.get("pct")),
                "pct_frac": bool(spec.get("pct_frac")),
                "integer": bool(spec.get("integer")),
                "lower_better": bool(spec.get("lower_better")),
                "desc": spec.get("desc", ""),
            })
        options.sort(key=lambda o: (o["category"], o["label"]))

        valid_keys = {o["key"] for o in options}
        requested = [m.strip() for m in (request.args.get("metrics") or "").split(",") if m.strip()]
        if "all" in requested:
            # Single-call mode for the modal's Season trends view: return every
            # available metric's series at once instead of making the client
            # call once for the option list and again for the series.
            requested = [o["key"] for o in options]
        else:
            requested = [m for m in requested if m in valid_keys]
        if not requested and options:
            requested = [options[0]["key"]]

        # Ranks per season (cached per position/season server-side).
        ranks_by_season: dict = {}
        for yr in per_season:
            try:
                ranks_by_season[yr] = get_player_metric_ranks(str(player_id), season=yr) or {}
            except Exception:
                ranks_by_season[yr] = {}

        series: dict = {}
        for key in requested:
            pts = []
            for yr in seasons:
                row = per_season.get(yr)
                if row is None:
                    continue
                val = row.get(key)
                rr = ranks_by_season.get(yr) or {}
                rank = (rr.get("ranks") or {}).get(key)
                count = (rr.get("counts") or {}).get(key)
                pts.append({
                    "season": yr,
                    "value": float(val) if val is not None else None,
                    "rank": int(rank) if rank is not None else None,
                    "count": int(count) if count is not None else None,
                })
            series[key] = pts

        _trend_payload = {
            "player_id": str(player_id),
            "position": position,
            "seasons": list(per_season.keys()),
            "options": options,
            "requested": requested,
            "series": series,
        }
        _metrics_cache_put(_trend_cache_key, _trend_payload)
        resp = jsonify(_trend_payload)
        resp.headers["Cache-Control"] = "private, max-age=300"
        return resp
    except Exception:
        logger.exception("[player-advanced-metrics-trend] Error for %s", player_id)
        return jsonify({"player_id": str(player_id), "position": None,
                        "seasons": [], "options": [], "requested": [], "series": {}}), 500


# ── /api/player-metric-ranks/<player_id> ──────────────────────────────────────

@players_bp.route("/api/player-metric-ranks/<player_id>")
def api_player_metric_ranks(player_id: str):
    """Position-relative volume ranks for a player in a given season.

    With ``week_start`` and ``week_end`` query params, ranks are computed over
    that week range from the weekly tables instead of season totals.
    """
    try:
        from data_building.advanced_metrics import (
            get_player_metric_ranks, get_player_weekly_metric_ranks,
            parse_weeks_arg, strip_premium_metrics)
        season = request.args.get("season")
        try:
            season = int(season) if season else None
        except (ValueError, TypeError):
            season = None

        def _int_arg(name):
            v = request.args.get(name)
            try:
                return int(v) if v not in (None, "") else None
            except (ValueError, TypeError):
                return None
        week_start = _int_arg("week_start")
        week_end = _int_arg("week_end")
        # Non-contiguous week set wins over the range params when present.
        selected_weeks = parse_weeks_arg(request.args.get("weeks"))
        if selected_weeks:
            week_start, week_end = selected_weeks[0], selected_weeks[-1]

        # Server response cache (300s, shared-store backed like the
        # sibling metrics routes): the payload varies by PRO status
        # (PRO-gated ranks are stripped for non-PRO viewers) and by
        # league (VORP/WAR use the league's team count), so the key
        # carries all of them. Only the success payload below is
        # stored; the 500 path is never cached.
        _has_pro = _request_has_pro()
        _mr_cache_key = (
            "metric-ranks", str(player_id), season, week_start, week_end,
            ",".join(str(w) for w in selected_weeks) if selected_weeks else None,
            (request.args.get("league_id") or "").strip(),
            (request.args.get("platform") or "sleeper").strip(),
            _has_pro,
        )
        _mr_cached = _metrics_cache_get(_mr_cache_key)
        if _mr_cached is not None:
            _mr_resp = jsonify(_mr_cached)
            _mr_resp.headers["Cache-Control"] = "private, max-age=300"
            return _mr_resp

        if season and week_start is not None and week_end is not None:
            if selected_weeks:
                result = get_player_weekly_metric_ranks(
                    str(player_id), season, week_start, week_end,
                    weeks=selected_weeks)
            else:
                result = get_player_weekly_metric_ranks(
                    str(player_id), season, week_start, week_end)
        else:
            result = get_player_metric_ranks(str(player_id), season=season)
            # VORP/WAR ranks are season-only (no week-range equivalent).
            try:
                from data_building.advanced_metrics import get_player_value_metrics
                _nt = 12
                _lid = (request.args.get("league_id") or "").strip()
                _vseason = season or (result.get("season") if isinstance(result, dict) else None)
                if _lid and _vseason:
                    try:
                        from app import get_league_ctx_from_cache
                        _pf = (request.args.get("platform") or "sleeper").strip()
                        _vctx = get_league_ctx_from_cache(_pf, _lid, int(_vseason)) or {}
                        _nt = int(_vctx.get("total_rosters") or 0) or 12
                    except Exception:
                        _nt = 12
                _vm = get_player_value_metrics(str(player_id), _vseason, num_teams=_nt)
                _vr = _vm.get("ranks") or {}
                if _vr and isinstance(result, dict):
                    result.setdefault("ranks", {})
                    for _rk, _rv in _vr.items():
                        if _rv is not None:
                            result["ranks"][_rk] = _rv
                # VORP/WAR position-leader bounds for leader-relative bar
                # scaling in the modal (same league-aware table, no new query).
                _vb = _vm.get("bounds") or {}
                if _vb and isinstance(result, dict):
                    result.setdefault("bounds", {})
                    for _bk, _bv in _vb.items():
                        if _bv is not None:
                            result["bounds"][_bk] = _bv
            except Exception:
                logger.debug("[player-metric-ranks] value ranks unavailable", exc_info=True)
        # Don't leak ranks for premium (PFF) metrics on the public site.
        if isinstance(result, dict) and isinstance(result.get("ranks"), dict):
            result["ranks"] = strip_premium_metrics(result["ranks"])
        if isinstance(result, dict) and isinstance(result.get("counts"), dict):
            result["counts"] = strip_premium_metrics(result["counts"])
        if isinstance(result, dict) and isinstance(result.get("bounds"), dict):
            result["bounds"] = strip_premium_metrics(result["bounds"])
        # Don't leak ranks for PRO-gated metrics to non-PRO users either.
        if not _has_pro and isinstance(result, dict):
            from data_building.advanced_metrics import strip_pro_metrics
            for _k in ("ranks", "counts", "bounds"):
                if isinstance(result.get(_k), dict):
                    result[_k] = strip_pro_metrics(result[_k], False)
        if isinstance(result, dict):
            _metrics_cache_put(_mr_cache_key, result)
        resp = jsonify(result)
        # Ranks are computed at most daily; let the browser reuse for a few
        # minutes so reopening player/compare modals is instant.
        resp.headers["Cache-Control"] = "private, max-age=300"
        return resp
    except Exception:
        logger.exception("[player-metric-ranks] Error for %s", player_id)
        return jsonify({"ranks": {}}), 500


# ── /api/player-value-history/<player_id> ─────────────────────────────────────

@players_bp.route("/api/value-categories")
def api_value_categories():
    """The current monthly value-category snapshot for the Player
    Rankings By Category view: {snapshot_date, categories} with
    categories mapping asset id (players and draft picks) to one of
    the twelve category names. Fails closed: when no snapshot exists
    the payload is empty and the page hides the view entirely."""
    from dashboard_services.value_categories import get_value_categories

    snap = get_value_categories() or {}
    return jsonify(
        {
            "snapshot_date": snap.get("snapshot_date"),
            "categories": snap.get("categories") or {},
        }
    )


@players_bp.route("/api/pick-details/<pick_id>")
def api_pick_details(pick_id: str):
    """Draft-pick modal payload: current 1QB/SF values from the pick value
    table, the pick-class ladder for the same season + round, and recent
    Trade DB trades involving that season + round of picks.

    A pick id is a class asset ("2027_1_mid", "2027_1_early", "2026_1_01"):
    there is no single owner, so no owner/via/became data exists here.
    """
    import re as _re

    m = _re.match(r"^(\d{4})_(\d+)_([a-z0-9]+)$", str(pick_id or "").strip().lower())
    if not m:
        return jsonify({"error": "bad pick id"}), 400
    pick_season, pick_round, third = int(m.group(1)), int(m.group(2)), m.group(3)

    from dashboard_services.picks import load_pick_value_table

    table_1qb = load_pick_value_table(10, is_sf=False) or {}
    table_sf = load_pick_value_table(10, is_sf=True) or {}

    _ord = {1: "1st", 2: "2nd", 3: "3rd"}

    def _pick_name(pid: str) -> str:
        mm = _re.match(r"^(\d{4})_(\d+)_([a-z0-9]+)$", str(pid))
        if not mm:
            return str(pid)
        _s, _r, _t = int(mm.group(1)), int(mm.group(2)), mm.group(3)
        _base = f"{_s} {_ord.get(_r, str(_r) + 'th')}"
        if _t in ("early", "mid", "late"):
            return f"{_base} ({_t.capitalize()})"
        if _t.isdigit():
            return f"{_s} {_r}.{int(_t):02d}"
        return _base

    prefix = f"{pick_season}_{pick_round}_"
    ladder = []
    for pid in table_1qb:
        if not str(pid).startswith(prefix):
            continue
        ladder.append({
            "id": str(pid),
            "name": _pick_name(str(pid)),
            "value": table_1qb.get(pid),
            "sf_value": table_sf.get(pid),
            "is_current": str(pid) == str(pick_id),
        })
    ladder.sort(key=lambda r: -(r["value"] or 0))

    trades = []
    try:
        from dashboard_services.db import get_conn
        from utils.utils import load_players_index

        players_map = load_players_index() or {}
        with get_conn() as conn:
            trade_rows = conn.execute(
                """
                SELECT t.id, t.transaction_id, t.created_at
                FROM trade_intel_trades t
                WHERE EXISTS (
                    SELECT 1 FROM trade_intel_assets a
                    WHERE a.trade_id = t.id AND a.asset_type = 'pick'
                      AND a.pick_season = %s AND a.pick_round = %s
                )
                ORDER BY t.created_at DESC NULLS LAST, t.id DESC
                LIMIT 6
                """,
                (pick_season, pick_round),
            ).fetchall()
            if trade_rows:
                _tids = [r["id"] for r in trade_rows]
                asset_rows = conn.execute(
                    """
                    SELECT trade_id, side, asset_type, player_id,
                           pick_season, pick_round, pick_order, pick_slot
                    FROM trade_intel_assets
                    WHERE trade_id = ANY(%s)
                    ORDER BY trade_id, side, id
                    """,
                    (_tids,),
                ).fetchall()

        def _describe(a) -> dict:
            if a["asset_type"] == "player":
                info = players_map.get(a["player_id"]) or {}
                return {"type": "player", "name": info.get("name") or a["player_id"],
                        "position": info.get("pos") or "?"}
            _s = str(a["pick_season"]) if a["pick_season"] else "?"
            _r = str(a["pick_round"]) if a["pick_round"] else "?"
            if a["pick_slot"]:
                _name = f"{_s} Pick {_r}.{str(a['pick_slot']).zfill(2)}"
            else:
                _order = a["pick_order"] or ""
                _name = f"{_s} Round {_r}" + (f" ({_order})" if _order else "")
            return {"type": "pick", "name": _name}

        _by_trade: dict = {}
        for a in asset_rows:
            _by_trade.setdefault(a["trade_id"], {"a": [], "b": []})
            _by_trade[a["trade_id"]][a["side"]].append(_describe(a))
        for r in trade_rows:
            _sides = _by_trade.get(r["id"], {"a": [], "b": []})
            if not _sides["a"] or not _sides["b"]:
                continue
            _date = None
            if r["created_at"]:
                try:
                    _date = r["created_at"].strftime("%m/%d/%y")
                except Exception:
                    _date = str(r["created_at"])[:10]
            trades.append({"date": _date, "side_a": _sides["a"], "side_b": _sides["b"]})
    except Exception:
        logger.debug("[api_pick_details] trades lookup failed", exc_info=True)
        trades = []

    return jsonify({
        "id": str(pick_id),
        "name": _pick_name(str(pick_id)),
        "season": pick_season,
        "round": pick_round,
        "value": table_1qb.get(str(pick_id)),
        "sf_value": table_sf.get(str(pick_id)),
        "ladder": ladder,
        "trades": trades,
    })


@players_bp.route("/api/player-value-history/<player_id>")
def api_player_value_history(player_id: str):
    try:
        days = int(request.args.get("days", 30))
    except (TypeError, ValueError):
        days = 30

    league_type = str(request.args.get("league_type", "1qb")).strip().lower()
    scoring_type = "redraft" if str(
        request.args.get("scoring_type", "dynasty")).strip().lower() == "redraft" else "dynasty"
    try:
        league_size = int(request.args.get("league_size", 10))
        if league_size not in (8, 10, 12, 14):
            league_size = 10
    except (TypeError, ValueError):
        league_size = 10

    # Through the shared cached reader (dashboard_services
    # .value_history_cache): the same 256-entry LRU + Redis "vh" layers
    # the player-details build uses. This route used to call the raw
    # reader directly, so it never saw either cache and re-paid the DB
    # read on nearly every modal open. The reader is resolved from this
    # module's globals at call time, so monkeypatching
    # players_bp.get_player_value_history works as before.
    from dashboard_services.value_history_cache import cached_value_history

    history = cached_value_history(
        player_id, days=max(days, 1),
        league_type=league_type, league_size=league_size,
        scoring_type=scoring_type,
        reader=get_player_value_history,
        local_cache=_VALUE_HISTORY_ROUTE_CACHE,
        always_pass_scoring_type=True,
    )
    return jsonify(
        {
            "player_id": str(player_id),
            "days": max(days, 1),
            "scoring_type": scoring_type,
            "history": history,
        }
    )


# ── /api/player-news/<player_id> ──────────────────────────────────────────────

def _build_player_news_payload(player_id: str) -> dict:
    """Assemble the /api/player-news payload from the live sources.

    This is the synchronous build the route used to run on every
    request; it is now only the news SWR layer's builder (cold miss or
    background refresh). Fail-soft per layer, exactly as before.
    """
    try:
        from utils.utils import load_players_index
        from dashboard_services.news import get_player_news

        players_index = load_players_index() or {}
        meta = players_index.get(str(player_id)) or {}
        name = meta.get("name") or meta.get("full_name") or ""
        espn_id = str(meta.get("espnID") or "").strip()
        # Build headshot URL from espnID (players_index has espnID, not espnHeadshot)
        headshot = (
            meta.get("espnHeadshot")
            or (f"https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png" if espn_id else "")
        )

        result = get_player_news(player_name=name, espn_headshot=headshot, limit=8)

        # Structured free news layer (ESPN injuries + Sleeper practice +
        # RotoBaller/PFT blurbs). Fail-soft and additive: the modal renders
        # `signals` as chips above the headline list; `news` is unchanged
        # for any other consumer.
        signals: list = []
        blurbs: list = []
        sig_failed: list = []
        try:
            from dashboard_services.news_signals import get_player_news_signals

            sig = get_player_news_signals(
                player_name=name,
                team=str(meta.get("team") or ""),
                sleeper_id=str(player_id),
            )
            signals = sig.get("signals") or []
            blurbs = sig.get("blurbs") or []
            sig_failed = sig.get("sources_failed") or []
        except Exception:
            logger.exception("[player-news] signals layer failed")

        return {
            "player_id": player_id,
            "name": name,
            "news": result["news"],
            "signals": signals,
            "blurbs": blurbs,
            "sources_failed": list(dict.fromkeys(
                (result["sources_failed"] or []) + sig_failed)),
        }
    except Exception:
        logger.exception("[player-news] error")
        return {"player_id": player_id, "news": [], "signals": [],
                "blurbs": [], "sources_failed": ["all"]}


@players_bp.route("/api/player-news/<player_id>")
def api_player_news(player_id: str):
    """Recent news headlines for a single player.

    Stale-while-revalidate over the assembled payload (shared store +
    in-process, see dashboard_services.news_swr): a fresh copy serves
    directly, a stale copy serves immediately while a background thread
    refreshes the sources, and only a true cold miss builds
    synchronously. The payload shape is unchanged.
    """
    from dashboard_services import news_swr

    payload = news_swr.get_or_refresh(
        str(player_id), lambda: _build_player_news_payload(player_id))
    if payload is None:
        payload = {"player_id": player_id, "news": [], "signals": [],
                   "blurbs": [], "sources_failed": ["all"]}
    return jsonify(payload)


# ── /api/player-availability ──────────────────────────────────────────────────

@players_bp.route("/api/player-availability")
def api_player_availability():
    """Where a player is rostered / available across the viewer's leagues.

    ``?player_id=<pid>`` for one player (the modal) or
    ``?player_ids=<pid,pid,...>`` for a batch (the nav search dropdown,
    capped). Reads only cached league contexts: a league whose context
    is not loaded reports ``unknown`` instead of triggering a build or
    a guessed status. Guests get ``signed_in: false`` and no data.
    """
    raw_ids = (request.args.get("player_ids") or "").strip()
    single = (request.args.get("player_id") or "").strip()
    if raw_ids:
        player_ids = [p.strip() for p in raw_ids.split(",") if p.strip()][:12]
    elif single:
        player_ids = [single]
    else:
        return jsonify({"ok": False, "error": "player_id required"}), 400

    account_id = session.get("account_id")
    viewer_user_id = session.get("viewer_user_id")
    if not account_id and not viewer_user_id:
        resp = jsonify({"ok": True, "signed_in": False, "players": {}})
        resp.headers["Cache-Control"] = "no-store"
        return resp

    try:
        cur_season = int((get_nfl_state() or {}).get("season") or 0) or None
    except Exception:
        cur_season = None
    try:
        from dashboard_services.accounts import resolve_my_leagues

        leagues, _season = resolve_my_leagues(
            viewer_user_id, account_id, cur_season,
            enrich_live=not bool(account_id),
        )
    except Exception:
        logger.warning("[player-availability] league resolve failed", exc_info=True)
        leagues = []

    def _ctx_getter(platform: str, league_id: str, season: int):
        # Reads only - never a synchronous provider build (7-28s would stall
        # the modal). Order: this worker's cache, then the shared Redis copy
        # every successful build persists. The local cache holds only a few
        # league contexts at once (LEAGUE_CTX_CACHE_MAX defaults to 4), so a
        # full league set is never resident locally; Redis is what makes
        # all of the viewer's leagues answerable. A miss in both reports
        # unknown, and the cache layer warms the league in the background
        # for the client's next poll.
        from app import get_league_ctx_from_cache

        ctx = get_league_ctx_from_cache(platform, league_id, season, allow_build=False)
        if ctx and ctx.get("rosters"):
            return ctx
        try:
            from app import _league_ctx_redis_load

            redis_ctx = _league_ctx_redis_load(platform, league_id, season)
            if redis_ctx and redis_ctx.get("rosters"):
                return redis_ctx
        except Exception:
            logger.debug("[player-availability] redis ctx load failed", exc_info=True)
        return ctx

    try:
        from concurrent.futures import ThreadPoolExecutor

        from dashboard_services.availability import build_availability

        league_list = list(leagues or [])
        # Fetch each league's cached context in parallel; contexts are
        # process/Redis cache reads, never provider builds (see getter).
        ctx_by_key: dict = {}
        if league_list:
            def _fetch(lg):
                platform = str(lg.get("platform") or "sleeper").lower()
                try:
                    season = int(lg.get("season") or 0)
                except (TypeError, ValueError):
                    season = 0
                key = (platform, str(lg.get("league_id")), season)
                if not season:
                    return key, None
                try:
                    return key, _ctx_getter(*key)
                except Exception:
                    return key, None

            with ThreadPoolExecutor(max_workers=4) as pool:
                for key, ctx in pool.map(_fetch, league_list):
                    ctx_by_key[key] = ctx

        # The pool threads run without a request/session context, so the
        # viewer baked into a fetched ctx is routinely the empty one a
        # background warm stored. "Mine" must come from THIS request's
        # session, so re-resolve the viewer per league here, on the request
        # thread, and hand the service shallow copies - the cached ctxs
        # themselves stay untouched.
        if ctx_by_key:
            try:
                from app import get_viewer_session_for_league

                for key, ctx in list(ctx_by_key.items()):
                    if not ctx or not ctx.get("rosters"):
                        continue
                    try:
                        viewer = get_viewer_session_for_league(
                            ctx.get("users") or [], ctx.get("rosters") or [],
                            key[0], key[1], key[2],
                        )
                    except Exception:
                        viewer = None
                    if viewer:
                        ctx_by_key[key] = {**ctx, "viewer": viewer}
            except Exception:
                logger.debug("[player-availability] viewer resolve failed", exc_info=True)

        def _getter(platform: str, league_id: str, season: int):
            return ctx_by_key.get((platform, league_id, season))

        players = build_availability(league_list, player_ids, _getter)
    except Exception:
        logger.exception("[player-availability] build failed")
        return jsonify({"ok": False, "error": "availability unavailable"}), 500

    resp = jsonify({"ok": True, "signed_in": True, "players": players})
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ── /api/nfl-news ─────────────────────────────────────────────────────────────

@players_bp.route("/api/nfl-news")
def api_nfl_news():
    """Latest NFL headlines for the activity feed sidebar (ESPN free API, 15-min cache)."""
    try:
        from dashboard_services.news import get_nfl_news
        limit = min(int(request.args.get("limit") or 15), 30)
        result = get_nfl_news(limit=limit)
        return jsonify({"news": result["news"], "sources_failed": result["sources_failed"]})
    except Exception:
        logger.exception("[nfl-news] error")
        return jsonify({"news": [], "sources_failed": ["all"]}), 200
