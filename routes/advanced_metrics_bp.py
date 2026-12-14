"""Advanced-metrics API (leaderboard, weekly-bulk, config, top role players,
breakout candidates). Extracted from app.py to shrink the monolith.

App.py internals are reached via the lazy shims below so importing this blueprint
at start-up stays free of a circular import."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime

from flask import (
    Blueprint,
    jsonify,
    request,
    session,
)

logger = logging.getLogger(__name__)

advanced_metrics_bp = Blueprint("advanced_metrics_bp", __name__)

# Module-local caches (moved verbatim from app.py -- used only by these handlers).
_ADVANCED_METRICS_TTL = 600
_ROLE_PLAYERS_CACHE: dict = {}
_ROLE_PLAYERS_CACHE_TS: dict = {}
_BREAKOUT_CACHE = None
_BREAKOUT_CACHE_TS = 0.0


# ── Lazy shims to app.py internals (resolved at request time) ─────────────────


def _request_has_premium(season=None) -> bool:
    """Per-user PRO check for advanced-metrics API calls. Fail closed."""
    from flask import session
    from dashboard_services.subscriptions import has_premium_for_viewer
    try:
        return bool(has_premium_for_viewer(
            session.get("viewer_username"), session.get("viewer_user_id"),
            request.args.get("league_id"), request.args.get("platform", "sleeper"),
            season,
        ))
    except Exception:
        logger.debug("advanced-metrics premium check failed", exc_info=True)
        return False

def get_league_ctx_from_cache(*a, **k):
    from app import get_league_ctx_from_cache as _fn
    return _fn(*a, **k)


def get_players_global(*a, **k):
    from app import get_players_global as _fn
    return _fn(*a, **k)


# ── Enriched-response cache ──────────────────────────────────────────────────
# The leaderboard builders in data_building.advanced_metrics are daily-cached,
# but the ENRICHED response built here (years_exp attach + per-row season-team
# resolution over up to 500 rows) was recomputed on every call, and the page's
# preset load fires one call per metric per season. Cache the finished payload
# keyed on the EFFECTIVE request parameters (metric, position, seasons,
# effective min_vol, combine, week range, and num_teams for value metrics).
#
# PRO safety: the cache is consulted ONLY after the per-metric gates pass
# (unknown metric 400, premium-not-exposed 403, PRO-metric-without-premium
# 403), and it is keyed without any viewer identity because the payload is
# viewer-independent once the gate has passed -- the gate itself runs on
# every request, cache hit or not, so a free viewer can never receive a PRO
# metric's payload from an entry a PRO viewer warmed.
#
# Bound: at most _LB_CACHE_MAX entries, TTL _ADVANCED_METRICS_TTL seconds
# (the module convention), oldest pruned on write.
_LB_CACHE: dict = {}
_LB_CACHE_LOCK = threading.Lock()
_LB_CACHE_MAX = 256
_LB_BATCH_MAX_METRICS = 24


def _lb_cache_get(key):
    import time as _time

    with _LB_CACHE_LOCK:
        ent = _LB_CACHE.get(key)
        if ent and _time.time() - ent[0] < _ADVANCED_METRICS_TTL:
            return ent[1]
    return None


def _lb_cache_put(key, payload):
    import time as _time

    with _LB_CACHE_LOCK:
        _LB_CACHE[key] = (_time.time(), payload)
        while len(_LB_CACHE) > _LB_CACHE_MAX:
            oldest = min(_LB_CACHE, key=lambda k: _LB_CACHE[k][0])
            _LB_CACHE.pop(oldest, None)


def _lb_enrich_ctx():
    """Per-request enrich state shared across a batch: the full players feed
    is loaded at most once, and season-team stints are resolved at most once
    per (player, season) no matter how many metrics in the batch carry the
    same player rows."""
    return {"players_global": None, "team_stints": {}}


def _lb_teams_in_season(ctx, player_id, season):
    key = (str(player_id), int(season))
    stints = ctx["team_stints"].get(key)
    if stints is None:
        from data_building.external_data.player_team_history import teams_in_season

        stints = teams_in_season(str(player_id), int(season)) or []
        ctx["team_stints"][key] = stints
    return stints


def _compute_leaderboard_payload(q, premium_check, enrich_ctx):
    """Compute one leaderboard payload. Returns (status, payload_dict).

    ``q`` maps raw query-param names to strings (the route passes
    request.args; the batch path passes per-metric overrides of the shared
    args). ``premium_check`` is a zero-arg callable for the per-user PRO
    check, evaluated lazily and at most once per request by the caller.
    Gate order (unknown metric, premium-not-exposed, PRO) and the payload
    shape are exactly the historical single-metric route's.
    """
    from data_building.advanced_metrics import (
        get_metric_leaderboard, get_weekly_range_leaderboard,
        get_adv_weekly_range_leaderboard, adv_weekly_metric_supported,
        get_situational_leaderboard, SITUATIONAL_METRICS,
        get_value_leaderboard, VALUE_METRICS,
        LEADERBOARD_METRICS, _WEEKLY_METRICS,
        PREMIUM_METRICS, premium_metrics_exposed, PRO_METRICS,
        parse_season_list,
    )

    metric = (q.get("metric") or "opportunity_share").strip()
    if metric not in LEADERBOARD_METRICS:
        return 400, {"error": "unknown metric"}
    # Premium (PFF) metrics are not displayable publicly.
    if metric in PREMIUM_METRICS and not premium_metrics_exposed():
        return 403, {"error": "metric not available"}
    # PRO intelligence metrics require a per-user subscription.
    if metric in PRO_METRICS and not premium_check():
        return 403, {"error": "pro_only"}
    position = (q.get("position") or "").strip().upper() or None
    season_str = (q.get("season") or "").strip()
    selected_seasons = parse_season_list(season_str)
    # One year stays an int (existing cache/SQL path). Several years are a list
    # so the leaderboard returns one row per player-season.
    if len(selected_seasons) > 1:
        season = selected_seasons
    elif selected_seasons:
        season = selected_seasons[0]
    else:
        season = None
    min_vol_str = (q.get("min_vol") or "").strip()
    min_vol = int(min_vol_str) if min_vol_str.isdigit() else None
    combine_raw = (q.get("combine") or "").strip().lower()
    combine = combine_raw in ("1", "true", "yes")
    week_start_str = (q.get("week_start") or "").strip()
    week_end_str   = (q.get("week_end") or "").strip()
    # Week filtering is all-or-nothing. Invalid values are ignored; valid NFL
    # weeks are clamped and reversed ranges are normalized.
    week_start = int(week_start_str) if week_start_str.isdigit() else None
    week_end   = int(week_end_str)   if week_end_str.isdigit()   else None
    if week_start is None or week_end is None:
        week_start = week_end = None
    else:
        week_start = max(1, min(18, week_start))
        week_end = max(1, min(18, week_end))
        if week_start > week_end:
            week_start, week_end = week_end, week_start

    # Last-N-games mode (the page's Last 2 / Last 4 shortcuts): instead of a
    # calendar window, each player is aggregated over his own N most recent
    # game weeks. Invalid values are ignored, like the week bounds; a
    # calendar range, when also sent, wins (the client never sends both).
    last_n_str = (q.get("last_n_games") or "").strip()
    last_n_games = int(last_n_str) if last_n_str.isdigit() else None
    if last_n_games is not None and not (1 <= last_n_games <= 18):
        last_n_games = None

    # A metric is week-filterable if it has a usage-table aggregation
    # (_WEEKLY_METRICS), an NGS/FTN/EPA weekly aggregation, or a situational
    # (play-by-play) range computation. Week ranges are season-specific, so
    # they are ignored when more than one year is selected.
    adv_weekly       = adv_weekly_metric_supported(metric)
    weekly_capable   = (metric in _WEEKLY_METRICS) or adv_weekly or (metric in SITUATIONAL_METRICS)
    is_multi_season  = isinstance(season, list)
    is_calendar_filtered = (week_start is not None and week_end is not None
                            and weekly_capable and not is_multi_season)
    is_last_n = (last_n_games is not None and weekly_capable
                 and not is_multi_season and isinstance(season, int)
                 and not is_calendar_filtered)
    is_week_filtered = is_calendar_filtered or is_last_n

    # An omitted threshold means "use the shared default for this completed
    # portion". An explicit value (including a stricter one) is never changed.
    qualification = None
    if isinstance(season, int):
        from utils.season_qualification import qualification_policy, scaled_minimum
        qualification = qualification_policy(
            season, week_start=week_start if is_calendar_filtered else None,
            week_end=week_end if is_calendar_filtered else None)
        if not min_vol_str:
            _mv = (LEADERBOARD_METRICS[metric].get("min_vol") or {})
            _opts = _mv.get("opts") or []
            _full_default = int(_opts[0]) if _opts else 1
            if is_last_n:
                # The sample is the N selected games, so scale the default
                # gate to that sample with the same linear rule the range
                # policy applies over its completed rounds.
                min_vol = scaled_minimum(_full_default, last_n_games)
            else:
                min_vol = qualification.minimum(_mv.get("col") or "games", _full_default)

    # Value metrics (VORP/WAR) are league-size aware; derive num_teams from
    # the league context when available, else standard 12-team. Resolved
    # before the cache lookup because num_teams is part of the cache key.
    # Multi-season value rows go through get_metric_leaderboard so each
    # year is computed separately and stamped.
    _num_teams = 12
    if metric in VALUE_METRICS and not is_multi_season:
        try:
            _league_id = (q.get("league_id") or "").strip()
            _platform = (q.get("platform") or "sleeper").strip()
            if _league_id:
                _ctx = get_league_ctx_from_cache(_platform, _league_id, season) or {}
                _num_teams = int(_ctx.get("total_rosters") or 0) or 12
        except Exception:
            _num_teams = 12

    # Enriched-response cache: consulted only now that the gates above have
    # passed for THIS viewer (see the _LB_CACHE note). The key carries every
    # effective parameter that shapes the payload.
    _cache_key = (
        metric, position, tuple(selected_seasons), min_vol, bool(combine),
        week_start if is_calendar_filtered else None,
        week_end if is_calendar_filtered else None,
        last_n_games if is_last_n else None,
        _num_teams if (metric in VALUE_METRICS and not is_multi_season) else None,
    )
    _cached = _lb_cache_get(_cache_key)
    if _cached is not None:
        return 200, _cached

    try:
        if metric in VALUE_METRICS and not is_multi_season:
            players = get_value_leaderboard(
                metric, position=position, season=season, num_teams=_num_teams,
            )
        elif is_week_filtered and adv_weekly and metric not in _WEEKLY_METRICS:
            players = get_adv_weekly_range_leaderboard(
                metric, position=position, season=season,
                week_start=week_start, week_end=week_end, min_vol=min_vol,
                last_n_games=last_n_games if is_last_n else None,
            )
        elif is_week_filtered and metric in SITUATIONAL_METRICS:
            players = get_situational_leaderboard(
                metric, position=position, season=season,
                week_start=week_start, week_end=week_end, limit=500,
                last_n_games=last_n_games if is_last_n else None,
            )
        elif is_week_filtered:
            players = get_weekly_range_leaderboard(
                metric, position=position, season=season,
                week_start=week_start, week_end=week_end, min_vol=min_vol,
                last_n_games=last_n_games if is_last_n else None,
            )
        else:
            players = get_metric_leaderboard(
                metric, position=position, season=season, min_vol=min_vol, combine=combine,
            )
    except Exception as e:
        # A builder failure is an error, not an empty board: returning 200
        # with players=[] made the client render the "No data yet" empty
        # state for a server fault, with no retry affordance.
        logger.exception(f"[api/advanced-metrics/leaderboard] error for metric={metric}: {e}")
        return 500, {"error": "leaderboard_failed"}

    # Attach experience so the client can offer a rookie/years-exp filter; the
    # reduced players index has no years_exp, so read the full feed (cached).
    try:
        if enrich_ctx["players_global"] is None:
            enrich_ctx["players_global"] = get_players_global() or {}
        _full_players_lb = enrich_ctx["players_global"]
        for _p in players or []:
            if "years_exp" not in _p:
                _p["years_exp"] = (
                    _full_players_lb.get(str(_p.get("player_id"))) or {}
                ).get("years_exp")
    except Exception:
        logger.debug("leaderboard years_exp enrich failed", exc_info=True)

    # Season-accurate team(s): each row must reflect the team the player was on
    # DURING this season, not his current team - otherwise a traded player (e.g.
    # Mike Evans, Tampa Bay in 2025 -> San Francisco now) drops out when you
    # filter by his old team, even though he played there that whole season.
    # teams_in_season returns every team he appeared for that season with the
    # weeks on each, so the team filter can match any of them and the UI can flag
    # a mid-season move. Only runs when a season is specified (always, from the
    # page); skipped otherwise so behavior is unchanged.
    if selected_seasons:
        try:
            from data_building.external_data.player_current_team import normalize_nfl_team
            for _p in players or []:
                years = _p.get("seasons") or (
                    [_p["season"]] if _p.get("season") is not None else selected_seasons
                )
                all_stints = []
                team_weeks: dict = {}
                for year in years:
                    try:
                        year_i = int(year)
                    except (TypeError, ValueError):
                        continue
                    for stint in _lb_teams_in_season(enrich_ctx, _p.get("player_id"), year_i):
                        # teams_in_season resolves in history form (Rams = LA);
                        # rows elsewhere carry the site form (LAR) from the
                        # players index. Stamp site form so the team filter
                        # never splits one franchise into two entries.
                        team = normalize_nfl_team(stint.get("team"))
                        if not team:
                            continue
                        stint = {**stint, "team": team}
                        all_stints.append(stint)
                        team_weeks.setdefault(team, [])
                        for wk in stint.get("weeks") or []:
                            if wk not in team_weeks[team]:
                                team_weeks[team].append(wk)
                if not all_stints:
                    continue
                _p["teams"] = list(dict.fromkeys(
                    s["team"] for s in all_stints if s.get("team")
                ))
                _p["team_weeks"] = team_weeks
                _primary = max(all_stints, key=lambda s: len(s.get("weeks") or []))
                _p["team"] = _primary["team"]
                _p["multi_team"] = len(_p["teams"]) > 1
        except Exception:
            logger.debug("leaderboard season-team enrich failed", exc_info=True)

    spec = LEADERBOARD_METRICS[metric]
    vol_col = (spec.get("min_vol") or {}).get("col") or "games"
    payload = {
        "metric": metric,
        "label": spec["label"],
        "positions": spec["positions"],
        "lower_better": bool(spec.get("lower_better")),
        "vol_col": vol_col,
        "weekly_capable": weekly_capable,
        "is_week_filtered": is_week_filtered,
        "week_start": week_start if is_calendar_filtered else None,
        "week_end": week_end if is_calendar_filtered else None,
        "last_n_games": last_n_games if is_last_n else None,
        "selected_seasons": selected_seasons,
        "combine": bool(combine) and is_multi_season,
        "qualification": ({"games_min": qualification.games_min,
            "completed_rounds": len(qualification.completed_weeks),
            "provisional": qualification.provisional, "note": qualification.note(),
            "default_min_vol": min_vol} if qualification else None),
        "players": players,
    }
    _lb_cache_put(_cache_key, payload)
    return 200, payload


def _lb_premium_check_memo():
    """A lazily-evaluated, once-per-request premium check shared by every
    metric in a (batch) request: the check reads request-level args, so one
    evaluation serves all metrics exactly as repeated calls would."""
    state = {}

    def _check():
        if "v" not in state:
            state["v"] = _request_has_premium()
        return state["v"]

    return _check


@advanced_metrics_bp.route("/api/advanced-metrics/leaderboard")
def api_advanced_metrics_leaderboard():
    """Players ranked by a single advanced metric, for the Advanced Metrics page.

    Premium-gated. Query params: metric (required, whitelisted), position (optional),
    league_id/platform (for the premium check).

    Batch mode: pass ``metrics=a,b,c`` (plus optional ``min_vol_map=a:5,b:8``
    per-metric thresholds; every other param is shared) and the response is
    ``{"results": {metric: payload | {"error": ..., "status": ...}}}`` with a
    200 status, so a preset's extra columns cost ONE request whose preamble
    (premium evaluation, players feed, season-team stints) is paid once,
    while each metric still passes its own gates.
    """
    metrics_param = (request.args.get("metrics") or "").strip()
    if metrics_param:
        return _leaderboard_batch_response(metrics_param)
    status, payload = _compute_leaderboard_payload(
        request.args, _lb_premium_check_memo(), _lb_enrich_ctx())
    resp = jsonify(payload)
    if status == 200:
        # Leaderboard data is rebuilt at most daily, so let the browser reuse
        # the response for a few minutes -- makes graph reopens / metric
        # toggles instant even across page reloads within a session.
        resp.headers["Cache-Control"] = "private, max-age=300"
    return resp, status


def _leaderboard_batch_response(metrics_param):
    raw = [m.strip() for m in metrics_param.split(",") if m.strip()]
    metrics = list(dict.fromkeys(raw))[:_LB_BATCH_MAX_METRICS]
    if not metrics:
        return jsonify({"error": "unknown metric"}), 400
    vol_map = {}
    for pair in (request.args.get("min_vol_map") or "").split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            vol_map[k.strip()] = v.strip()
    shared = dict(request.args)
    shared.pop("metrics", None)
    shared.pop("min_vol_map", None)
    premium_check = _lb_premium_check_memo()
    enrich_ctx = _lb_enrich_ctx()
    results = {}
    for m in metrics:
        q = dict(shared)
        q["metric"] = m
        if m in vol_map:
            q["min_vol"] = vol_map[m]
        status, payload = _compute_leaderboard_payload(q, premium_check, enrich_ctx)
        if status == 200:
            results[m] = payload
        else:
            results[m] = {"error": payload.get("error"), "status": status}
    resp = jsonify({"results": results})
    resp.headers["Cache-Control"] = "private, max-age=300"
    return resp


@advanced_metrics_bp.route("/api/advanced-metrics/weekly-bulk")
def api_advanced_metrics_weekly_bulk():
    """All _WEEKLY_METRICS aggregated per player for a week range, in one response.

    The query is always scoped: ``season`` defaults to the current season and
    the week range defaults to season-to-date. Results are paginated with
    ``limit`` (default 2000, hard cap 5000) and ``offset``.
    """
    from data_building.advanced_metrics import get_all_weekly_metrics_bulk

    _BAD = object()

    def _qint(name):
        raw = (request.args.get(name) or "").strip()
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return _BAD

    season = _qint("season")
    week_start = _qint("week_start")
    week_end = _qint("week_end")
    limit = _qint("limit")
    offset = _qint("offset")
    bad = next(
        (n for n, v in (("season", season), ("week_start", week_start),
                        ("week_end", week_end), ("limit", limit),
                        ("offset", offset)) if v is _BAD),
        None,
    )
    if bad:
        return jsonify({"ok": False,
                        "error": f"Invalid '{bad}' parameter: expected an integer.",
                        "code": "bad_request"}), 400

    cur_season, cur_week = _current_season_week()
    if season is None:
        season = cur_season
    if week_start is None:
        week_start = 1
    if week_end is None:
        week_end = cur_week or 18
    if not (1 <= week_start <= week_end <= 22):
        return jsonify({"ok": False,
                        "error": "Invalid week range: expected 1 <= week_start <= week_end <= 22.",
                        "code": "bad_request"}), 400
    limit = 2000 if limit is None else max(1, min(limit, 5000))
    offset = 0 if offset is None else max(0, offset)
    position = (request.args.get("position") or "").strip().upper() or None

    try:
        data = get_all_weekly_metrics_bulk(season, week_start, week_end, position,
                                           limit=limit, offset=offset)
        data = dict(data)
        data.update({"season": season, "week_start": week_start, "week_end": week_end,
                     "limit": limit, "offset": offset,
                     "returned": len(data.get("byId", {}))})
        resp = jsonify(data)
        # Same caching treatment as the sibling leaderboard handler: the
        # underlying weekly metrics are rebuilt at most daily, so let the
        # browser reuse this (large) body for a few minutes, and answer
        # conditional revalidations with a 304 via the response ETag.
        resp.headers["Cache-Control"] = "private, max-age=300"
        resp.add_etag()
        return resp.make_conditional(request)
    except Exception as e:
        logger.exception(f"[api/advanced-metrics/weekly-bulk] {e}")
        return jsonify({"ok": False, "error": "Could not load weekly metrics.",
                        "code": "internal_error"}), 500


def _current_season_week():
    """(season, week) from NFL state, with safe fallbacks for offline/test use."""
    try:
        from dashboard_services.api import get_nfl_state
        st = get_nfl_state() or {}
        season = int(st.get("season") or datetime.now().year)
        week = st.get("week")
        week = int(week) if week else None
        return season, week
    except Exception:
        return datetime.now().year, None


@advanced_metrics_bp.route("/api/advanced-metrics/movers")
def api_advanced_metrics_movers():
    """What-changed strip for the Advanced Metrics page, in one call.

    Returns {heating, cooling, outliers, note}:
    - heating: top usage-trend (opportunity_trend) risers, value >= 0.15
    - cooling: the true bottom of the same usage-trend leaderboard (fetched
      with a large limit so the descending cap cannot slice off the real
      fallers), value <= -0.15, most-negative first
    - outliers: biggest |PPR over expected| among players whose expected
      PPR/G is at least 5.0, so a tiny-sample outlier cannot top the list
    Each item: {player_id, name, team, position, value, metric} with RAW
    values (trend values are fractions; formatting is the client's job).
    One metric per group: xFP trend is never folded into heating.
    Volume minimums mirror the leaderboard route (scaled by season progress),
    so early-season lists are honest about small samples; empty lists mean
    the season is too young for trends and the client hides the strip.
    """
    from data_building.advanced_metrics import get_metric_leaderboard, LEADERBOARD_METRICS
    from utils.season_qualification import qualification_policy

    season_str = (request.args.get("season") or "").strip()
    season = int(season_str) if season_str.isdigit() else None

    # The movers strip is PRO intelligence (trend + efficiency outliers).
    if not _request_has_premium(season):
        return jsonify({"error": "pro_only", "heating": [], "cooling": [],
                        "outliers": [], "note": ""}), 403

    def _default_min_vol(metric):
        spec = LEADERBOARD_METRICS.get(metric) or {}
        mv = spec.get("min_vol") or {}
        opts = mv.get("opts") or []
        full_default = int(opts[0]) if opts else 1
        if isinstance(season, int):
            try:
                return qualification_policy(season).minimum(mv.get("col") or "games", full_default)
            except Exception:
                pass
        return full_default

    def _slim(rows, metric, n):
        out = []
        for r in (rows or [])[:n]:
            try:
                v = r.get("value")
                if v is None:
                    continue
                out.append({
                    "player_id": r.get("player_id"),
                    "name": r.get("name"),
                    "team": r.get("team"),
                    "position": r.get("position"),
                    "value": float(v),
                    "metric": metric,
                })
            except (TypeError, ValueError):
                continue
        return out

    try:
        # Large limit: cooling reads the bottom of this same descending
        # list, so the cap must not slice the real fallers off the end.
        usage = get_metric_leaderboard(
            "opportunity_trend", season=season, limit=2000,
            min_vol=_default_min_vol("opportunity_trend")) or []
        fpoe = get_metric_leaderboard(
            "ppr_over_expected_per_game", season=season, limit=200,
            min_vol=_default_min_vol("ppr_over_expected_per_game")) or []
        xfpg = get_metric_leaderboard(
            "expected_ppr_per_game", season=season, limit=500,
            min_vol=_default_min_vol("expected_ppr_per_game")) or []
    except Exception:
        logger.exception("[api/advanced-metrics/movers] leaderboard fetch failed")
        return jsonify({"heating": [], "cooling": [], "outliers": [], "note": ""})

    usage_rows = _slim(usage, "opportunity_trend", len(usage))
    # Magnitude gates: a trend that rounds to nothing (Goff's -0.04) is not
    # heating up or cooling off, whatever its sign.
    heating = [m for m in usage_rows if m["value"] >= 0.15][:8]
    cooling = [m for m in reversed(usage_rows) if m["value"] <= -0.15][:5]
    xfp_by_pid = {}
    for r in xfpg:
        try:
            xfp_by_pid[r.get("player_id")] = float(r.get("value"))
        except (TypeError, ValueError):
            continue
    outliers = [
        m for m in sorted(
            _slim(fpoe, "ppr_over_expected_per_game", 200),
            key=lambda m: abs(m["value"]), reverse=True,
        )
        if xfp_by_pid.get(m["player_id"], 0.0) >= 5.0
    ][:6]
    note = ""
    if not heating and not cooling and not outliers:
        note = "Trends need a few games of volume. Check back soon."
    return jsonify({"heating": heating, "cooling": cooling,
                    "outliers": outliers, "note": note})


@advanced_metrics_bp.route("/api/advanced-metrics/config")
def api_advanced_metrics_config():
    """Return a lightweight version of LEADERBOARD_METRICS for frontend rendering.

    Strips large internal-only keys (min_vol, computed_sql, computed_null, etc.)
    and returns only what the frontend needs: label, category, positions,
    lower_better, pct, pct_frac, efficiency, integer, weeklyCapable, basic.
    Cached with a long TTL since the config only changes with deploys.
    """
    from data_building.advanced_metrics import LEADERBOARD_METRICS, ADV_WEEKLY_METRIC_KEYS
    from data_building.advanced_metrics import _WEEKLY_METRICS  # noqa: F401 -- weekly_capable check
    from data_building.advanced_metrics import PRO_METRICS
    weekly_keys = {*_WEEKLY_METRICS.keys(), *ADV_WEEKLY_METRIC_KEYS}
    out = {}
    for key, spec in LEADERBOARD_METRICS.items():
        if spec.get("hidden"):
            continue
        out[key] = {
            "label":       spec.get("label", key),
            "category":    spec.get("category", ""),
            "positions":   spec.get("positions", []),
            "lower_better": bool(spec.get("lower_better")),
            "pct":         bool(spec.get("pct")),
            "pct_frac":    bool(spec.get("pct_frac")),
            "efficiency":  bool(spec.get("efficiency")),
            "integer":     bool(spec.get("integer")),
            "weeklyCapable": key in weekly_keys,
            "desc":        spec.get("desc", ""),
            "pro":         key in PRO_METRICS,
            "basic":       bool(spec.get("basic")),
        }
    resp = jsonify({"metrics": out})
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@advanced_metrics_bp.route("/api/advanced-metrics/top-role-players")
def api_top_role_players():
    """
    Get players with highest role scores (usage + efficiency composite).

    Query params:
        position: Filter by position (QB/RB/WR/TE) or omit for all
        limit: Max number of players (default 50)

    Returns:
        [
            {
                "player_id": "123",
                "position": "RB",
                "role_score": 78.5,
                "snap_share": 0.82,
                "opportunity_share": 18.3,
                ...
            },
            ...
        ]
    """
    try:
        global _ROLE_PLAYERS_CACHE, _ROLE_PLAYERS_CACHE_TS
        from data_building.advanced_metrics import get_top_role_players

        position = request.args.get("position")
        if position:
            position = position.upper().strip()
            if position not in ("QB", "RB", "WR", "TE"):
                position = None

        try:
            limit = int(request.args.get("limit", 50))
            limit = max(1, min(limit, 200))  # Clamp between 1-200
        except (TypeError, ValueError):
            limit = 50

        cache_key = (position, limit)
        now = time.time()
        if cache_key in _ROLE_PLAYERS_CACHE and now - _ROLE_PLAYERS_CACHE_TS.get(cache_key, 0) < _ADVANCED_METRICS_TTL:
            return jsonify(_ROLE_PLAYERS_CACHE[cache_key])

        players = get_top_role_players(position=position, limit=limit)

        # Clean up internal fields
        for player in players:
            player.pop("id", None)
            # Convert decimals to floats
            for k, v in player.items():
                if v is not None and k not in ("player_id", "position", "as_of_date"):
                    player[k] = float(v)

        _ROLE_PLAYERS_CACHE[cache_key] = players
        _ROLE_PLAYERS_CACHE_TS[cache_key] = now
        return jsonify(players)

    except Exception as e:
        logger.exception("[top-role-players] Error")
        import traceback
        traceback.print_exc()
        return jsonify([])


@advanced_metrics_bp.route("/api/advanced-metrics/breakout-candidates")
def api_advanced_metrics_breakout_candidates():
    """
    Get breakout candidates using multi-factor analysis.

    Query params:
        lookback_days: Days to analyze trends (default 14)
        min_games: Minimum games played (default 2)

    Returns:
        [
            {
                "player_id": "456",
                "name": "Player Name",
                "position": "WR",
                "age": 23.5,
                "breakout_score": 67.3,
                "score_components": {
                    "snap_increase": 15.2,
                    "opportunity_increase": 22.5,
                    "efficiency_gains": 12.1,
                    ...
                },
                "value_delta": 125.0
            },
            ...
        ]
    """
    try:
        global _BREAKOUT_CACHE, _BREAKOUT_CACHE_TS
        from data_building.advanced_metrics import detect_breakout_candidates

        try:
            lookback_days = int(request.args.get("lookback_days", 14))
            lookback_days = max(7, min(lookback_days, 90))  # Clamp 7-90 days
        except (TypeError, ValueError):
            lookback_days = 14

        try:
            min_games = int(request.args.get("min_games", 2))
            min_games = max(1, min(min_games, 10))
        except (TypeError, ValueError):
            min_games = 2

        now = time.time()
        if _BREAKOUT_CACHE is not None and now - _BREAKOUT_CACHE_TS < _ADVANCED_METRICS_TTL:
            return jsonify(_BREAKOUT_CACHE)

        candidates = detect_breakout_candidates(
            lookback_days=lookback_days,
            min_games=min_games,
        )

        _BREAKOUT_CACHE = candidates
        _BREAKOUT_CACHE_TS = now
        return jsonify(candidates)

    except Exception as e:
        logger.exception("[breakout-candidates] Error")
        import traceback
        traceback.print_exc()
        return jsonify([])


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/breakout_api_bp2.py: Extracted from app.py -- breakout_api_bp2 (see route list below).
# ────────────────────────────────────────────────────────────────────────────

# ── Lazy shims to app.py internals (resolved at request time) ──
def _compute_compare_baselines(*a, **k):
    from app import _compute_compare_baselines as _fn
    return _fn(*a, **k)

def get_model_value_table_cached(*a, **k):
    from app import get_model_value_table_cached as _fn
    return _fn(*a, **k)

def get_nfl_state(*a, **k):
    from app import get_nfl_state as _fn
    return _fn(*a, **k)


def has_premium_for_viewer(*a, **k):
    from app import has_premium_for_viewer as _fn
    return _fn(*a, **k)


def _map_in_season_breakouts(breakout_ids, players_index, values_by_id):
    """Shape engine rows into the public candidate payload."""
    candidates = []
    for b in breakout_ids or []:
        player_id = str(b.get("player_id", ""))
        player_meta = players_index.get(player_id, {})
        player_value = values_by_id.get(player_id, {})
        candidates.append({
            "player_id": player_id,
            "name": player_meta.get("name", "Unknown"),
            "team": player_meta.get("team"),
            "position": player_meta.get("pos"),
            "age": player_value.get("age"),
            "value": player_value.get("value", 0),
            "sf_value": player_value.get("sf_value", player_value.get("value", 0)),
            "pos_rank": player_value.get("pos_rank"),
            "pos_rank_label": player_value.get("pos_rank_label"),
            "breakout_score": b.get("score", 0),
        })
    return candidates


def in_season_breakout_candidates(detect_fn, players_index, values_by_id):
    """In-season breakouts from the usage/engine detector only.

    If detection fails, return [] -- never substitute 7-day value risers.
    A price move is not a breakout.
    """
    try:
        rows = detect_fn(lookback_days=14)
    except Exception:
        logger.exception("[breakout-candidates] In-season detection error")
        return []
    return _map_in_season_breakouts(rows, players_index or {}, values_by_id or {})


@advanced_metrics_bp.route("/api/breakout-candidates")
def api_breakout_candidates():
    """Alias of ``/api/breakout/candidates`` -- same envelope, same 3-preview."""
    from dashboard_services.breakout_api import candidates as canonical
    return canonical()


@advanced_metrics_bp.route("/api/offseason-breakout-candidates")
def api_offseason_breakout_candidates():
    """
    Get offseason breakout candidates based on roster changes and vacated opportunity.

    PREMIUM FEATURE - Requires active subscription.

    Identifies players who will benefit from departed teammates (FA, trades, retirements).
    Examples:
    - Mike Evans leaves TB -> Egbuka gets targets
    - Second-year WR moves up depth chart
    - Backup RB becomes lead back

    Query params:
        season: Season year (default: current year)
        min_score: Minimum breakout score (default: 40)
        position: Filter by position (QB/RB/WR/TE)
        max_per_team_position: Max candidates per team+position (default: 2, range: 1-5)

    Returns:
        [
            {
                "player_id": "789",
                "name": "Emeka Egbuka",
                "team": "TB",
                "position": "WR",
                "age": 23,
                "years_exp": 1,
                "breakout_score": 65.5,
                "projection_factors": {
                    "absolute_opportunity_increase": 25.0,
                    "relative_opportunity_increase": 18.5,
                    "team_vacancy_size": 14.0,
                    "youth_experience_bonus": 15.0
                },
                "previous_season": {
                    "targets": 45,
                    "carries": 0,
                    "snap_share": 0.42
                },
                "projected": {
                    "targets": 120,
                    "carries": 0,
                    "snap_share": 0.75
                },
                "increases": {
                    "targets": 75,
                    "carries": 0,
                    "snap_share": 0.33
                },
                "departed_players": ["Mike Evans"],
                "context": "Benefits from Mike Evans departure"
            },
            ...
        ]
    """
    try:
        from data_building.breakout_opportunity_guard import UNAVAILABLE_BREAKOUT_REASON
        from dashboard_services.breakout_api import get_breakout_candidates, _resolve_bo_season

        # Breakout candidates are a PRO feature (3-candidate preview stays on
        # /api/breakout/candidates). League-plan users need league context so
        # membership can be verified.
        league_id = request.args.get("league_id")
        platform = request.args.get("platform") or "sleeper"
        if not has_premium_for_viewer(
            session.get("viewer_username"), session.get("viewer_user_id"),
            league_id, platform, request.args.get("season"),
        ):
            return jsonify({"paywall": True, "error": "Premium required"}), 403

        season = _resolve_bo_season(request.args.get("season", type=int))
        try:
            min_score = float(request.args.get("min_score", 40))
            min_score = max(0, min(min_score, 100))
        except (TypeError, ValueError):
            min_score = 40

        position = request.args.get("position")
        if position:
            position = position.upper().strip()
            if position not in ("QB", "RB", "WR", "TE"):
                position = None

        result = get_breakout_candidates(season, min_score, limit=None)
        if not result.get("data_available", True):
            return jsonify({
                "candidates": [],
                "count": 0,
                "data_available": False,
                "reason": result.get("reason") or UNAVAILABLE_BREAKOUT_REASON,
                "season": result.get("season") or season,
            })
        candidates = list(result.get("candidates") or [])
        if position:
            candidates = [c for c in candidates if c.get("position") == position]
        return jsonify({
            "candidates": candidates,
            "count": len(candidates),
            "data_available": True,
            "season": result.get("season") or season,
        })

    except Exception as e:
        logger.info(f"[offseason-breakout-candidates] Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"candidates": [], "count": 0, "data_available": False})


@advanced_metrics_bp.route("/api/calculate-breakout-scores")
def api_calculate_breakout_scores():
    """
    Calculate and save breakout scores for all players.

    This is an admin endpoint that runs the unified breakout engine
    and saves results to the database.

    Query params:
        season: Season year (default: current year)
        min_score: Minimum score to save (default: 30)

    Returns:
        {
            "success": true,
            "candidates_calculated": 150,
            "candidates_saved": 150,
            "phase": "post_free_agency",
            "season": 2026
        }
    """
    try:
        from datetime import datetime
        from data_building.breakout_engine import BreakoutEngine
        from utils.utils import load_players_index, load_usage_table

        # Get season
        nfl_state = get_nfl_state() or {}
        default_season = int(nfl_state.get("season") or datetime.now().year)

        try:
            season = int(request.args.get("season", default_season))
        except (TypeError, ValueError):
            season = default_season

        # Get min score
        try:
            min_score = float(request.args.get("min_score", 30))
        except (TypeError, ValueError):
            min_score = 30

        # Initialize engine. Pass the live Sleeper players feed so an injured
        # starter sitting ahead of a candidate on the depth chart boosts their
        # breakout (the same "starter in front got hurt" opening used for waiver
        # targets). Best-effort -- a missing feed just leaves the score as-is.
        try:
            _full_players = get_players_global() or {}
        except Exception:
            _full_players = {}
        engine = BreakoutEngine(season=season, full_players=_full_players)

        # Get all players from usage table or players_index
        # This is a simplified version - in production you'd filter to relevant players
        usage_table = load_usage_table() or []
        players_index = load_players_index() or {}

        # Build player list (top 600 by value/relevance)
        player_list = []
        for player in usage_table[:600]:  # Limit to top 600
            player_id = player.get('player_id') or player.get('id')
            if not player_id:
                continue

            # Get additional metadata from players_index
            player_meta = players_index.get(player_id, {})

            player_list.append({
                'player_id': player_id,
                'player_name': player.get('name') or player_meta.get('full_name'),
                'team': player.get('team') or player_meta.get('team'),
                'position': player.get('position') or player_meta.get('pos'),
                'age': player_meta.get('age'),
                'years_exp': player_meta.get('years_exp', 0)
            })

        # Calculate scores
        candidates = engine.calculate_breakout_scores(player_list, min_score=min_score)

        # Save to database
        saved_count = engine.save_scores(candidates)

        return jsonify({
            "success": True,
            "candidates_calculated": len(candidates),
            "candidates_saved": saved_count,
            "phase": engine.phase,
            "season": season
        })

    except Exception:
        logger.exception("[calculate-breakout-scores] Error")
        return jsonify({"error": "Internal error", "success": False}), 500


@advanced_metrics_bp.route("/api/compare-baselines")
def api_compare_baselines():
    """Selectable tier-average opponents for the compare page (Avg WR1, RB2, ...)."""
    try:
        return jsonify({"baselines": _compute_compare_baselines()})
    except Exception:
        logger.exception("[api_compare_baselines] error")
        return jsonify({"baselines": []}), 200
