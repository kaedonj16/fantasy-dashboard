"""Extracted from app.py -- schedule_api_bp (see route list below)."""
from __future__ import annotations
import logging
import os
import json
import time
from datetime import datetime
from flask import Blueprint, jsonify, request
from utils.utils import CACHE_DIR
logger = logging.getLogger(__name__)

schedule_api_bp = Blueprint("schedule_api_bp", __name__)

# Bounded response cache for /api/schedule-strength: one handler run pays
# a ctx load plus ~14-17 provider matchup fetches, so repeat opens within
# the TTL serve the stored payload. Keyed on league/season/week/reg-weeks
# plus a roster signature, so a roster change misses immediately. Error
# responses are never cached.
_SCHED_STRENGTH_CACHE: dict = {}  # key -> (ts, payload)
_SCHED_STRENGTH_CACHE_TTL = 300  # 5 minutes
_SCHED_STRENGTH_CACHE_MAX = 200  # entries; oldest ~10% evicted past the cap

_SCHED_POS_COLORS = {"QB": "#3b82f6", "RB": "#22c55e", "WR": "#f59e0b",
                     "TE": "#a855f7", "K": "#6b7280", "DEF": "#6b7280"}


# ── Lazy shims to app.py internals (resolved at request time) ──
def _api_err(*a, **k):
    from app import _api_err as _fn
    return _fn(*a, **k)

def _build_roster_map(*a, **k):
    from app import _build_roster_map as _fn
    return _fn(*a, **k)

def _compute_schedule_grid(*a, **k):
    from app import _compute_schedule_grid as _fn
    return _fn(*a, **k)

def _matchup_cell_ease(*a, **k):
    from app import _matchup_cell_ease as _fn
    return _fn(*a, **k)

def _oline_rank_table(*a, **k):
    from app import _oline_rank_table as _fn
    return _fn(*a, **k)


def _matchup_rank_table(*a, **k):
    from app import _matchup_rank_table as _fn
    return _fn(*a, **k)

def _matchup_ratings_metadata(*a, **k):
    from app import _matchup_ratings_metadata as _fn
    return _fn(*a, **k)

def _norm_sched_team(*a, **k):
    from app import _norm_sched_team as _fn
    return _fn(*a, **k)

def _sched_rank_color(*a, **k):
    from app import _sched_rank_color as _fn
    return _fn(*a, **k)

def get_league_ctx_from_cache(*a, **k):
    from app import get_league_ctx_from_cache as _fn
    return _fn(*a, **k)

def get_league_ctx_light(*a, **k):
    from app import get_league_ctx_light as _fn
    return _fn(*a, **k)

def _prune_ttl_cache(*a, **k):
    from app import _prune_ttl_cache as _fn
    return _fn(*a, **k)

def _roster_sig(*a, **k):
    from app import _roster_sig as _fn
    return _fn(*a, **k)

def get_model_value_table_cached(*a, **k):
    from app import get_model_value_table_cached as _fn
    return _fn(*a, **k)

def get_nfl_state(*a, **k):
    from app import get_nfl_state as _fn
    return _fn(*a, **k)

def get_players_index_global(*a, **k):
    from app import get_players_index_global as _fn
    return _fn(*a, **k)

def get_rosters(*a, **k):
    from app import get_rosters as _fn
    return _fn(*a, **k)

def get_users(*a, **k):
    from app import get_users as _fn
    return _fn(*a, **k)

def load_pick_value_table(*a, **k):
    from app import load_pick_value_table as _fn
    return _fn(*a, **k)


@schedule_api_bp.route("/api/schedule")
def api_schedule():
    try:
        season = int(request.args.get("season") or 0)
        pids = [p for p in (request.args.get("pids") or "").split(",") if p]
        ws = int(request.args.get("week_start") or 1)
        we = int(request.args.get("week_end") or ws)
        if we < ws:
            ws, we = we, ws
        ws = max(1, min(ws, 18))
        we = max(1, min(we, 18))
        weeks = list(range(ws, we + 1))
        league_id = (request.args.get("league_id") or "").strip()
        platform = (request.args.get("platform") or "sleeper").strip()
        scoring = None
        if league_id:
            try:
                scoring = (get_league_ctx_light(platform, league_id, season).get("raw_scoring_settings") or {})
            except Exception:
                logger.debug("schedule scoring settings unavailable", exc_info=True)
        if not pids:
            return jsonify({"weeks": weeks, "players": [], "diagnostics": {
                "selected_season": season,
                **_matchup_ratings_metadata(season, scoring),
                "defenses_ranked": 0,
            }})
        players = _compute_schedule_grid(season, pids, weeks, scoring)
        rating_metadata = _matchup_ratings_metadata(season, scoring)
        diagnostic_info = {}
        defenses_ranked = 0
        if players:
            _rank, defenses_ranked, info, _ = _matchup_rank_table(
                season, players[0].get("pos") or "RB", scoring,
            )
            diagnostic_info = next(iter(info.values()), {})
        return jsonify({"weeks": weeks, "players": players, "diagnostics": {
            "selected_season": season,
            "completed_through_week": diagnostic_info.get("completed_through_week", 0),
            "weights": diagnostic_info.get("weights", {}),
            "baseline_season": diagnostic_info.get("baseline_season"),
            "scoring_profile": diagnostic_info.get("scoring_profile"),
            **rating_metadata,
            "cache_status": "memory-or-rebuilt",
            "defenses_ranked": defenses_ranked,
        }})
    except Exception as e:
        return _api_err("Schedule unavailable", e)


@schedule_api_bp.route("/api/oline-rankings")
def api_oline_rankings():
    """Offensive-line unit rankings (0-100, 100 = best), sorted best-to-worst.

    Query params: season (default current), metric (composite|pass_block|
    run_block, default composite). Returns {} rows until the daily cron builds
    the ratings, mirroring /api/schedule-rankings' graceful degradation."""
    try:
        season = int(request.args.get("season") or datetime.now().year)
        metric = (request.args.get("metric") or "composite").strip()
        rows = _oline_rank_table(season, metric)
        return jsonify({
            "season": season,
            "metric": metric if metric in ("composite", "pass_block", "run_block") else "composite",
            "count": len(rows),
            "rows": rows,
        })
    except Exception as e:
        logger.warning("[api_oline_rankings] failed: %s", e, exc_info=True)
        return jsonify({"season": None, "metric": "composite", "count": 0, "rows": []})


@schedule_api_bp.route("/api/schedule-rankings")
def api_schedule_rankings():
    try:
        import glob as _glob
        season    = int(request.args.get("season") or datetime.now().year)
        ws        = int(request.args.get("week_start") or 1)
        we        = int(request.args.get("week_end") or ws)
        position  = (request.args.get("position") or "RB").upper().strip()
        league_id = (request.args.get("league_id") or "").strip()
        platform  = (request.args.get("platform") or "sleeper").strip()

        ws = max(1, min(ws, 18))
        we = max(ws, min(we, 18))
        weeks = list(range(ws, we + 1))
        if position not in {"QB", "RB", "WR", "TE", "K"}:
            position = "RB"

        players_idx  = get_players_index_global() or {}

        # Build schedule lookup for requested weeks
        schedules = {}
        for w in weeks:
            try:
                from utils.utils import load_week_schedule as _lws
                games = _lws(season, w) or []
            except Exception:
                games = []
            lookup = {}
            for g in games:
                if not isinstance(g, dict): continue
                home = _norm_sched_team(g.get("home"))
                away = _norm_sched_team(g.get("away"))
                if home:
                    lookup[home] = {"opp": away, "is_home": True}
                if away:
                    lookup[away] = {"opp": home, "is_home": False}
            schedules[w] = lookup

        # Get roster pids (+ owning team name) for the on-roster badge
        roster_pids: set = set()
        owner_by_pid: dict = {}
        _sched_scoring: dict | None = None
        if league_id:
            try:
                ctx = get_league_ctx_light(platform, league_id, season)
                _sched_scoring = ctx.get("raw_scoring_settings") or {}
                # Roster's own metadata.team_name first, user resolved
                # roster-first / unique-owner-only (shared Yahoo guid
                # collapses a user_id-keyed dict onto one team).
                from dashboard_services.roster_resolve import team_name_for_roster
                for r in (ctx.get("rosters") or []):
                    tname = team_name_for_roster(r, ctx.get("users") or [])
                    for pid in (r.get("players") or []):
                        roster_pids.add(str(pid))
                        if tname:
                            owner_by_pid[str(pid)] = tname
            except Exception:
                logger.debug("suppressed exception", exc_info=True)

        # Rank exactly the league-scored, season-aware FPA value displayed in
        # each weekly cell.  Settings must be loaded before building the table.
        rank_map, total_teams, rating_info, _is_z = _matchup_rank_table(
            season, position, _sched_scoring,
        )
        rating_metadata = _matchup_ratings_metadata(season, _sched_scoring)

        # Build value lookup once - used for depth-chart cap and final sort
        value_by_pid: dict = {}
        for _p in (get_model_value_table_cached() or []):
            _pid = str(_p.get("id") or "")
            if _pid:
                value_by_pid[_pid] = max(
                    float(_p.get("value") or 0),
                    float(_p.get("value_1qb") or 0),
                    float(_p.get("value_sf") or 0),
                )

        # Load per-player actual points (completed weeks) and projections
        # (future weeks) BEFORE the cap: who is actually playing in the
        # window is the primary teammate ordering (see window_pts below).
        player_pts_actual: dict = {}
        weeks_with_stats: set  = set()
        for w in weeks:
            from utils.data_cache import glob_json_files, read_json
            sfiles = glob_json_files(os.path.join(CACHE_DIR, "sleeper_stats", f"sleeper_stats_s{season}_w{w}*.json"))
            if not sfiles:
                continue
            weeks_with_stats.add(w)
            try:
                sd = read_json(sfiles[0])
                if isinstance(sd, dict):
                    for _pid, _stats in sd.items():
                        _pts = float(_stats.get("pts_ppr") or 0)
                        if _pts > 0:
                            player_pts_actual.setdefault(str(_pid), {})[w] = round(_pts, 1)
            except Exception:
                logger.debug("suppressed exception", exc_info=True)

        player_pts_proj: dict = {}
        try:
            from utils.utils import load_week_projection as _lp
            from utils.fantasy_scoring import weekly_projection_points as _wpp
            for w in weeks:
                if w in weeks_with_stats:
                    continue
                _proj = _lp(season, w) or {}
                for _pid in _proj:
                    _pos = (players_idx.get(str(_pid)) or {}).get("pos", "")
                    _v = _wpp(_proj, _pid, _sched_scoring, _pos)
                    if _v and _v > 0:
                        player_pts_proj.setdefault(str(_pid), {})[w] = round(_v, 1)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)

        # Starter signal: total points (actual + projected) across the
        # requested window. The player actually holding the schedule fronts
        # his team's rows; model value only breaks ties among players who
        # are all playing (or all not). Value alone put a released QB
        # (Rodgers, PIT) on top while he was rostered, then a 0-value
        # backup (Howard) ahead of the actual starter (Rudolph) once both
        # starters and backups sat at value 0.
        window_pts_by_pid: dict = {}
        for _src in (player_pts_actual, player_pts_proj):
            for _pid, _wk in _src.items():
                window_pts_by_pid[_pid] = window_pts_by_pid.get(_pid, 0.0) + sum(_wk.values())

        # Depth-chart cap: keep only the top N at this position per NFL team
        # (starter first, then model value), plus any rostered players.
        # Removes the long tail of backups that share an identical schedule
        # row, without ever capping out the actual starter.
        _POS_CAP = {"QB": 2, "RB": 3, "WR": 3, "TE": 2}
        cap = _POS_CAP.get(position)
        keep_pids: set = set(roster_pids)
        if cap:
            from collections import defaultdict as _dd_team
            by_team: dict = _dd_team(list)
            for _pid, _info in players_idx.items():
                if (_info.get("pos") or "").upper() != position:
                    continue
                _team = _norm_sched_team(_info.get("team"))
                if not _team or _team == "FA":
                    continue
                by_team[_team].append((str(_pid), value_by_pid.get(str(_pid), 0.0)))
            for _team, _lst in by_team.items():
                _lst.sort(key=lambda x: (-window_pts_by_pid.get(x[0], 0.0), -x[1]))
                for _pid, _ in _lst[:cap]:
                    keep_pids.add(_pid)

        results = []
        for pid, info in players_idx.items():
            pos  = (info.get("pos") or "").upper()
            if pos != position:
                continue
            team = (info.get("team") or "").upper()
            if not team or team == "FA":
                continue
            if cap and str(pid) not in keep_pids:
                continue

            cells = []
            matchup_values = []
            adjusted_multipliers = []
            valid_wks = 0
            for w in weeks:
                game = schedules.get(w, {}).get(team)
                if not game:
                    cells.append({"week": w, "bye": True})
                    continue
                opp      = game["opp"]
                rank     = rank_map.get(opp)
                rinfo    = rating_info.get(opp, {})
                fpts_val = rinfo.get("fpts")
                rank_value = rinfo.get("rank_value")
                multiplier = rinfo.get("multiplier")
                txt, bg  = _sched_rank_color(rank, total_teams) if rank else ("#94a3b8", "transparent")
                actual   = player_pts_actual.get(str(pid), {}).get(w)
                proj     = player_pts_proj.get(str(pid), {}).get(w)
                p_pts    = actual if actual is not None else proj
                p_type   = "actual" if actual is not None else ("proj" if proj is not None else None)
                cells.append({
                    "week": w, "bye": False,
                    "opp": opp,
                    "at": "" if game["is_home"] else "@",
                    "rank": rank, "total": total_teams,
                    "fpts": round(fpts_val, 1) if fpts_val is not None else None,
                    "adjusted_percent": round(rinfo.get("adjusted_percent"), 1) if rinfo.get("adjusted_percent") is not None else None,
                    "expected_points": round(rinfo.get("expected_opponent_points"), 1) if rinfo.get("expected_opponent_points") is not None else None,
                    "adjusted_difference": round(rinfo.get("adjusted_points_over_expected"), 1) if rinfo.get("adjusted_points_over_expected") is not None else None,
                    "sample_size": rinfo.get("sample_size"), "confidence": rinfo.get("confidence"),
                    "completed_through_week": rinfo.get("completed_through_week"),
                    "txt": txt, "bg": bg,
                    "pts": p_pts, "pts_type": p_type,
                })
                if rank:
                    valid_wks += 1
                if rank_value is not None:
                    matchup_values.append(float(rank_value))
                if multiplier is not None:
                    adjusted_multipliers.append(float(multiplier))

            schedule_value = (sum(matchup_values) / len(matchup_values)) if matchup_values else None
            schedule_multiplier = (sum(adjusted_multipliers) / len(adjusted_multipliers)
                                   if adjusted_multipliers else None)

            results.append({
                "pid":        str(pid),
                "name":       info.get("name") or str(pid),
                "pos":        pos,
                "color":      _SCHED_POS_COLORS.get(pos, "#6b7280"),
                "team":       team,
                "value":      value_by_pid.get(str(pid), 0.0),
                "on_roster":  str(pid) in roster_pids,
                "owner":      owner_by_pid.get(str(pid)),
                "cells":      cells,
                "avg_rank":   None,
                "ease_score": None,
                "valid_weeks": valid_wks,
                "avg_matchup_value": schedule_value,
                "adjusted_avg_percent": round((schedule_multiplier - 1) * 100, 1) if schedule_multiplier is not None else None,
            })

        # Aggregate SOS ranks the average underlying points-allowed metric,
        # never an average of ordinal weekly ranks. Teammates share one slate.
        from utils.defensive_matchup_ratings import normalize_schedule, rank_values
        team_values = {}
        for row in results:
            if row["avg_matchup_value"] is not None:
                team_values[row["team"]] = row["avg_matchup_value"]
        team_sos_ranks, team_sos_total = rank_values(team_values)
        team_ease_scores = normalize_schedule(team_values)
        for row in results:
            row["sos_rank"] = team_sos_ranks.get(row["team"])
            row["sos_total"] = team_sos_total
            row["ease_score"] = round(team_ease_scores[row["team"]], 1) if row["team"] in team_ease_scores else None

        # Sort by ease first, then group teammates together under the player
        # actually holding that team's schedule.  Rank #1 = the playing
        # player with the easiest schedule; teammates follow immediately
        # after, starter first (window points, then model value).
        _team_max_ease: dict = {}
        for r in results:
            t = r["team"]
            if r["ease_score"] is not None and r["ease_score"] > _team_max_ease.get(t, -1):
                _team_max_ease[t] = r["ease_score"]
        results.sort(key=lambda x: (
            -_team_max_ease.get(x["team"], 0.0),  # teams with easiest schedule first
            x["team"],                             # tie-break: keep same team together
            -window_pts_by_pid.get(x["pid"], 0.0),  # within team: starter first
            -x["value"],                           # then most valuable first
        ))
        return jsonify({
            "weeks":       weeks,
            "position":    position,
            "total_teams": total_teams,
            "rankings":    results,
            "diagnostics": ({
                "selected_season": season,
                "completed_through_week": next(iter(rating_info.values()), {}).get("completed_through_week", 0),
                "weights": next(iter(rating_info.values()), {}).get("weights", {}),
                "baseline_season": next(iter(rating_info.values()), {}).get("baseline_season"),
                "scoring_profile": next(iter(rating_info.values()), {}).get("scoring_profile"),
                **rating_metadata,
                "defenses_ranked": total_teams,
                "cache_status": "memory-or-rebuilt",
            }),
        })
    except Exception as e:
        return _api_err("Schedule rankings unavailable", e)


def _projected_starter_avgs(rosters, ctx: dict, season: int, current_week: int) -> dict[str, float]:
    """Projected weekly starter scoring per roster -- same source as playoff odds."""
    roster_positions = ctx.get("roster_positions") or []
    if hasattr(roster_positions, "tolist"):
        roster_positions = roster_positions.tolist()
    scoring = ctx.get("raw_scoring_settings") or ctx.get("scoring_settings") or {}
    ppg_map: dict = {}
    pos_map: dict = {}
    try:
        from data_building.simulate_playoff_odds import build_ppg_map
        ppg_map, pos_map = build_ppg_map({
            "season": season,
            "current_week": current_week,
            "raw_scoring_settings": scoring,
            "rosters": rosters,
        })
    except Exception:
        logger.debug("schedule-strength week projections unavailable", exc_info=True)
    if not ppg_map:
        try:
            from utils.projection_resolver import resolve_projected_ppg_many
            players_index = ctx.get("players_index") or {}
            pids = {str(pid) for r in (rosters or []) for pid in (r.get("players") or [])}
            positions = {}
            for pid in pids:
                info = players_index.get(pid) or {}
                positions[pid] = str(info.get("pos") or info.get("position") or "")
            resolved = resolve_projected_ppg_many(pids, scoring, season, positions=positions)
            for pid, info in (resolved or {}).items():
                ppg = float((info or {}).get("ppg") or 0.0)
                if ppg > 0:
                    ppg_map[str(pid)] = {"ppg": ppg, "pos": positions.get(str(pid), "")}
            pos_map = {**positions, **(pos_map or {})}
        except Exception:
            logger.debug("schedule-strength season projections unavailable", exc_info=True)
    if not ppg_map:
        return {}
    try:
        from data_building.simulate_playoff_odds import _position_aware_lineup
    except Exception:
        logger.debug("schedule-strength lineup projector unavailable", exc_info=True)
        return {}
    out: dict[str, float] = {}
    for r in rosters or []:
        rid = str(r.get("roster_id") or "")
        if not rid:
            continue
        avg, _starters = _position_aware_lineup(
            r.get("players") or [], ppg_map, pos_map, roster_positions,
        )
        out[rid] = float(avg or 0.0)
    return out


@schedule_api_bp.route("/api/schedule-strength")
def api_schedule_strength():
    """
    Remaining-schedule difficulty for each team, using the same SOS formula
    as standings: opponent strength from scoring average blended with
    all-play win rate, centered per team.

    Higher ``avg_opp_points`` is a tougher remaining slate (SOS Future index,
    100 = the draw a team would expect given it cannot play itself). Playoff
    weeks are excluded. Projected starter scoring is a 4-game prior that
    fades as real results come in.

    Query params: platform, league_id, season
    """
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    league_id = (request.args.get("league_id") or "").strip()
    if not league_id:
        return jsonify({"error": "league_id required"}), 400

    nfl_state = get_nfl_state() or {}
    try:
        season = int(request.args.get("season") or nfl_state.get("season") or datetime.now().year)
    except (TypeError, ValueError):
        season = datetime.now().year

    current_week = int(nfl_state.get("leg") or nfl_state.get("week") or 0)

    try:
        from dashboard_services.platform_api import get_matchups as pf_get_matchups
        from dashboard_services.service import (
            remaining_schedule_strength,
            regular_season_length,
        )

        ctx = {}
        settings = {}
        try:
            ctx = get_league_ctx_light(platform, league_id, season) or {}
            settings = (
                (ctx.get("league") or {}).get("settings")
                or ctx.get("league_settings")
                or {}
            )
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
        # ctx-first: the resolved ctx already carries rosters / users /
        # roster_map (the map is built by this same _build_roster_map);
        # provider fetches are only the fallback when ctx lacks them.
        rosters = ctx.get("rosters") or get_rosters(platform, league_id, season) or []
        roster_map = ctx.get("roster_map") or {}
        if not roster_map:
            users = ctx.get("users") or get_users(platform, league_id, season) or []
            roster_map = _build_roster_map(users, rosters)
        reg_weeks = regular_season_length(settings)

        _ss_key = (platform, league_id, season, current_week, reg_weeks,
                   _roster_sig({"rosters": rosters}))
        _ss_hit = _SCHED_STRENGTH_CACHE.get(_ss_key)
        if _ss_hit and (time.time() - _ss_hit[0]) < _SCHED_STRENGTH_CACHE_TTL:
            return jsonify(_ss_hit[1])

        matchups_by_week: dict[int, list] = {}
        for w in range(1, reg_weeks + 1):
            try:
                week_data = pf_get_matchups(platform, league_id, w, season) or []
            except Exception:
                week_data = []
            matchups_by_week[w] = week_data

        proj = _projected_starter_avgs(rosters, ctx, season, current_week)
        results, source = remaining_schedule_strength(
            rosters,
            matchups_by_week,
            current_week=current_week,
            regular_season_weeks=reg_weeks,
            roster_names=roster_map,
            projected_avg_by_rid=proj or None,
        )

        payload = {
            "current_week": current_week,
            "weeks_remaining": max((t["games_remaining"] for t in results), default=0),
            "teams": results,
            "using_power_rankings": source == "even",
            "using_projections": source == "projected",
            "using_blend": source == "blended",
        }
        _prune_ttl_cache(_SCHED_STRENGTH_CACHE, _SCHED_STRENGTH_CACHE_MAX)
        _SCHED_STRENGTH_CACHE[_ss_key] = (time.time(), payload)
        return jsonify(payload)

    except Exception:
        logger.exception("[schedule-strength] Unexpected error")
        return jsonify({"error": "Internal error"}), 500
