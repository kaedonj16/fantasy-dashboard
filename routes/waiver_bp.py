"""Waiver wire API endpoints.

Extracted from app.py to shrink the monolith. League-context helpers still live
in app.py and are reached via the lazy shims below so importing this blueprint
at start-up stays free of a circular import.
"""
from __future__ import annotations

import copy
import hashlib
import logging
import os
import time
from datetime import datetime

from flask import (
    Blueprint,
    jsonify,
    request,
)

from dashboard_services.api import get_nfl_state
from dashboard_services.service import age_from_bday
from dashboard_services.waiver_discovery_curation import curate_big_game_discoveries
from utils.lineup_slots import canonicalize_slot as _canonicalize_slot
from utils.lineup_slots import starter_need_counts as _starter_need_counts
from utils.validation import safe_int as _safe_int
from utils.value_helpers import apply_te_premium, te_premium_from_settings
from utils.waivers import (
    build_claim_chain as _build_claim_chain_wv,
    build_streaming_plan as _build_streaming_plan_wv,
    deterministic_candidate_order as _deterministic_candidate_order,
    effective_roster_positions as _effective_roster_positions,
    forward_coverage_protected_ids as _forward_coverage_protected_ids,
    scarce_position_starter_ids as _scarce_position_starter_ids,
    suggestion_why as _suggestion_why_wv,
)
from utils.waiver_score import (
    HORIZONS as _HORIZONS,
    WAIVER_PRIME_MAX as _WAIVER_PRIME_MAX,
    WEIGHTS,
    adaptive_trend_thresholds as _adaptive_trend_thresholds,
    build_depth_index as _build_depth_index,
    depth_analysis_for_player as _depth_analysis_for_player,
    faab_recommendation as _faab_recommendation,
    horizon_weights as _horizon_weights,
    drop_seriously_hurt as _drop_seriously_hurt,    need_multiplier as _need_multiplier,
    positional_need_scores as _positional_need_scores,
    replacement_levels as _replacement_levels,
    roster_needs_drop as _roster_needs_drop,
    scarcity_multiplier as _scarcity_multiplier,
    schedule_urgency as _schedule_urgency,
    strip_bye_weeks as _strip_bye_weeks,
    usage_ratio as _usage_ratio,
    waiver_injury_note as _waiver_injury_note,
    waiver_pickup_score as _waiver_pickup_score,
    waiver_signal as _waiver_signal,
    weeks_out_from_projections as _weeks_out_from_projections,
)
from utils.streaming_targets import streaming_targets as _streaming_targets

import json

logger = logging.getLogger(__name__)

waiver_bp = Blueprint("waiver_bp", __name__)

# Only the strongest candidates by value can realistically reach the shown
# top-30, so the expensive per-candidate enrichment (depth-chart analysis and
# forward weekly-projection scoring) is bounded to this many top-by-value names
# PLUS every discovery/signal candidate. Deep-value also-rans keep their cheap
# no-signal defaults and are still ranked, they just don't each trigger ~12
# custom-scoring projection lookups. Same bounded-pool rationale the breakout
# enrichment already uses (top-150 by value ∪ signals).
_WAIVER_ENRICH_POOL = 150


# ── Shared model-value index ─────────────────────────────────────────────────
# The candidates, big-games and trending-adds handlers each used to build
# their own {player_id: row} dict over the full model value table (~7k rows)
# on every request. The table itself is already cached app-wide and the same
# list object is handed back until it rebuilds, so one index built from it
# serves all three endpoints (and later requests) until the table's identity
# changes. Rows are shared read-only, exactly as the per-endpoint builds were.
_VALUE_INDEX_MEMO: dict = {"key": None, "index": None}


def _waiver_value_index() -> dict:
    """{player_id: model-value row} for the current model value table."""
    tbl = get_model_value_table_cached() or []
    key = (id(tbl), len(tbl))
    if _VALUE_INDEX_MEMO["key"] == key and _VALUE_INDEX_MEMO["index"] is not None:
        return _VALUE_INDEX_MEMO["index"]
    index = {str(r.get("id")): r for r in tbl
             if isinstance(r, dict) and r.get("id")}
    _VALUE_INDEX_MEMO["key"] = key
    _VALUE_INDEX_MEMO["index"] = index
    return index


# ── Waiver-candidates result cache ───────────────────────────────────────────
# The candidates pipeline (value scan + per-candidate enrichment over the
# enrich pool) used to re-run in full on every page load, horizon toggle and
# K/DEF tab switch. Finished payloads are cached briefly, keyed on everything
# the response depends on: league, horizon, position tab, the personalizing
# roster id, the league context's identity, a signature of every roster in
# the league (adds/drops change the answer), the model value table's
# identity, the NFL state (usage trends / discovery week / FAAB phase) and
# the viewer's do-not-drop set. Any of those changing is a cache miss, so a
# cached payload is always one the live pipeline would have produced inside
# the TTL window.
_WAIVER_CANDIDATES_CACHE: dict = {}  # key -> (monotonic ts, payload)
# The key above already fingerprints every input that can change the
# payload (rosters, transactions delta, role states, value table, NFL
# state), so a long TTL cannot serve a stale answer; it only decides how
# often a visitor pays the full pipeline build. That build measured
# 12-28s cold on production (2026-12-09), over the Waivers page's fetch
# bound, so at 300s nearly every real visit was a cold build and the
# Best moves list errored out. One hour keeps repeat visits warm while
# any real change still misses instantly via the key.
_WAIVER_CANDIDATES_CACHE_TTL = 3600.0
_WAIVER_CANDIDATES_CACHE_MAX = 64


def _waiver_roster_signature(ctx) -> str:
    """Cheap fingerprint of every roster (membership + FAAB spend state)."""
    parts = []
    for r in (ctx.get("rosters") or []):
        if not isinstance(r, dict):
            continue
        parts.append((
            str(r.get("roster_id") or ""),
            tuple(str(p) for p in (r.get("players") or [])),
            tuple(str(p) for p in (r.get("reserve") or [])),
            tuple(str(p) for p in (r.get("taxi") or [])),
            json.dumps(r.get("settings") or {}, sort_keys=True, default=str),
        ))
    parts.sort()
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _waiver_candidates_cache_key(platform, league_id, season, horizon,
                                 position_filter, rid, ctx, delta_hash=""):
    try:
        _tbl = get_model_value_table_cached() or []
        _tbl_key = (id(_tbl), len(_tbl))
    except Exception:
        _tbl_key = None
    try:
        _nfl = get_nfl_state() or {}
        _state_key = (_nfl.get("season"), _nfl.get("week"),
                      _nfl.get("display_week"), _nfl.get("season_type"))
    except Exception:
        _state_key = None
    try:
        from flask import session as _sess_ck
        _prot = load_do_not_drop(
            _sess_ck.get("account_id"), platform, league_id) or set()
        _prot_key = tuple(sorted(str(p) for p in _prot))
    except Exception:
        _prot_key = ()
    return (
        platform, league_id, int(season), horizon, position_filter or "",
        rid or "", id(ctx), _waiver_roster_signature(ctx),
        _tbl_key, _state_key, _prot_key, delta_hash or "",
    )


def _waiver_candidates_cache_get(key):
    hit = _WAIVER_CANDIDATES_CACHE.get(key)
    if hit and (time.monotonic() - hit[0]) < _WAIVER_CANDIDATES_CACHE_TTL:
        return copy.deepcopy(hit[1])
    return None


def _waiver_candidates_cache_put(key, payload):
    _WAIVER_CANDIDATES_CACHE[key] = (time.monotonic(), copy.deepcopy(payload))
    if len(_WAIVER_CANDIDATES_CACHE) > _WAIVER_CANDIDATES_CACHE_MAX:
        oldest = min(_WAIVER_CANDIDATES_CACHE,
                     key=lambda k: _WAIVER_CANDIDATES_CACHE[k][0])
        del _WAIVER_CANDIDATES_CACHE[oldest]


# ── Lazy shims to app.py internals (resolved at request time) ─────────────────

def _api_err(*args, **kwargs):
    from app import _api_err as _fn
    return _fn(*args, **kwargs)


def get_league_ctx_from_cache(*args, **kwargs):
    from app import get_league_ctx_from_cache as _fn
    return _fn(*args, **kwargs)


def get_model_value_table_cached(*args, **kwargs):
    from app import get_model_value_table_cached as _fn
    return _fn(*args, **kwargs)


def _waiver_value_keys(*args, **kwargs):
    from app import _waiver_value_keys as _fn
    return _fn(*args, **kwargs)


def _waiver_rank_label_key(*args, **kwargs):
    from app import _waiver_rank_label_key as _fn
    return _fn(*args, **kwargs)


def get_players_global(*args, **kwargs):
    from app import get_players_global as _fn
    return _fn(*args, **kwargs)


def get_players_index_global(*args, **kwargs):
    from app import get_players_index_global as _fn
    return _fn(*args, **kwargs)


def get_viewer_session_for_league(*args, **kwargs):
    from app import get_viewer_session_for_league as _fn
    return _fn(*args, **kwargs)


def _matchup_rank_table(*args, **kwargs):
    from app import _matchup_rank_table as _fn
    return _fn(*args, **kwargs)


def _waiver_faab_context(ctx):
    """FAAB detection + season phase shared by both waiver-candidate paths.

    Returns {"enabled", "total", "waiver_type", "phase"}. ``total`` is the season
    budget (None when the league doesn't publish one); remaining budget is
    filled from the viewer's roster by the caller. Fail closed when FAAB can't
    be confirmed so a non-FAAB league never sees a bid it can't use.
    """
    _wv_settings = (ctx.get("league") or {}).get("settings") or {}
    # Sleeper's waiver_type == 2 is NOT sufficient on its own -- rolling /
    # waiver-priority leagues report the same code, so keying on it alone
    # showed a bid % to non-FAAB leagues. A genuine FAAB league always carries a
    # positive waiver_budget, so require both. ESPN uses an explicit
    # acquisition budget.
    _faab_enabled = (
        # Sleeper FAAB: waiver_type flagged AND a real budget to spend.
            (_safe_int(_wv_settings.get("waiver_type"), -1) == 2
             and _safe_int(_wv_settings.get("waiver_budget"), 0) > 0)
            or _safe_int(_wv_settings.get("acquisition_budget"), 0) > 0  # ESPN FAAB
    )
    # Season phase (#4): early adds have a whole season to pay off (bid up a
    # touch); late-season fliers rarely do (bid down).
    try:
        _phase_state = get_nfl_state() or {}
        _wk_now = int(_phase_state.get("week") or _phase_state.get("display_week") or 1)
    except Exception:
        _wk_now = 1
    if _wk_now >= 17:
        _season_phase = "playoffs"
    elif _wk_now >= 14:
        _season_phase = "late"
    elif _wk_now <= 4:
        _season_phase = "early"
    else:
        _season_phase = "mid"
    # Season budget total (Sleeper waiver_budget / ESPN acquisition_budget). None
    # when the league doesn't publish one -> guidance stays percentage-only.
    _faab_total = None
    if _safe_int(_wv_settings.get("waiver_budget"), 0) > 0:
        _faab_total = _safe_int(_wv_settings.get("waiver_budget"), 0)
    elif _safe_int(_wv_settings.get("acquisition_budget"), 0) > 0:
        _faab_total = _safe_int(_wv_settings.get("acquisition_budget"), 0)
    return {
        "enabled": _faab_enabled,
        "total": _faab_total,
        "waiver_type": "faab" if _faab_enabled else "priority",
        "phase": _season_phase,
    }


def _waiver_uses_k_def(roster_positions):
    """Whether the league starts kickers / team defenses (gates the K/DST tabs)."""
    rpos = [str(s).upper() for s in (roster_positions or [])]
    return {
        "k": "K" in rpos,
        "def": any(s in ("DEF", "DST", "D/ST") for s in rpos),
    }


def _resolve_forward_ppg(vals, feed_live):
    """Resolve a forward-projected PPG from per-week values.

    ``None`` means the projection feed itself is unavailable for the window
    (not yet published): unknown, not zero -- callers may fall back to
    backward production. ``0.0`` means a live feed carries no projection for
    the player (benched/cut: the provider no longer projects them): the
    honest forward read is zero, and substituting backward production as a
    "projection" would mislead (e.g. a benched QB flashing his old average).
    """
    if not feed_live:
        return None
    return (sum(vals) / len(vals)) if vals else 0.0


def _starting_role_signals(ctx, rosters, rid, candidate_pids,
                           players_index, season, dropped_pids=None) -> dict:
    """Starting-role signals for waiver candidates (Wave 2 spec §2.3).

    The single admission mechanism that generalizes Wave 1's
    dropped-starter bypass (§5.2B): a candidate whose current-week
    projection (the same weekly projection source the waiver path scores
    candidates with) is at or above the viewer's worst *starter* at his
    position: dedicated starters, the Superflex slot for QBs, or the
    FLEX starter for RB/WR/TE: bypasses the value floor when he either
    carries a ``promoted``/``returning`` role state or was dropped
    within the delta window. A backup's value with a starter's
    projection and a starter's job (the Brissett/Lock case) is exactly
    what this admits; a healthy backup with no promotion signal (the
    Rattler case) never enters. Never raises.
    """
    try:
        if not rid:
            return {}
        viewer = next(
            (r for r in (rosters or [])
             if str(r.get("roster_id")) == str(rid)), None)
        if viewer is None:
            return {}
        from utils.utils import load_week_projection
        from utils.fantasy_scoring import weekly_projection_points as _wpp
        from utils.waiver_role import (
            build_starting_role_signals,
            resolve_role_states,
        )

        try:
            _nfl = get_nfl_state() or {}
        except Exception:
            _nfl = {}
        _season = int(_nfl.get("season") or season or 0)
        _week = int(ctx.get("current_week") or _nfl.get("week")
                    or _nfl.get("display_week") or 1)
        if not _season:
            return {}
        week_map = load_week_projection(_season, _week) or {}
        if not week_map:
            return {}
        scoring = ctx.get("raw_scoring_settings") or {}
        mvt = _waiver_value_index()

        def _pos_of(pid):
            row = mvt.get(str(pid)) or {}
            meta = (players_index or {}).get(str(pid)) or {}
            return str(row.get("position") or row.get("pos")
                       or meta.get("pos") or meta.get("position")
                       or "").upper()

        def _team_of(pid):
            row = mvt.get(str(pid)) or {}
            meta = (players_index or {}).get(str(pid)) or {}
            return str(row.get("team") or meta.get("team") or "").upper()

        def _proj_of(pid):
            v = _wpp(week_map, str(pid), scoring, _pos_of(pid))
            try:
                return float(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        _res = {str(p) for p in (viewer.get("reserve") or [])}
        _tax = {str(p) for p in (viewer.get("taxi") or [])}
        _active = [str(p) for p in (viewer.get("players") or [])
                   if str(p) not in _res and str(p) not in _tax]
        _watch = list(dict.fromkeys(
            _active + [str(p) for p in (candidate_pids or [])]))
        _proj_by_pid = {}
        _pos_by_pid = {}
        _team_by_pid = {}
        for _pid in _watch:
            _pos_by_pid[_pid] = _pos_of(_pid)
            _team_by_pid[_pid] = _team_of(_pid)
            _p = _proj_of(_pid)
            if _p is not None:
                _proj_by_pid[_pid] = _p
        return build_starting_role_signals(
            candidate_pids=[str(p) for p in (candidate_pids or [])],
            positions_by_pid=_pos_by_pid,
            proj_by_pid=_proj_by_pid,
            roster_pids=_active,
            roster_positions=ctx.get("roster_positions") or [],
            role_states=resolve_role_states(ctx, _week),
            dropped_ids={str(p) for p in (dropped_pids or set())},
            viewer_roster=viewer,
            teams_by_pid=_team_by_pid,
        )
    except Exception:
        logger.debug("[waiver-candidates] starting-role signals skipped",
                     exc_info=True)
        return {}



@waiver_bp.route("/api/waiver-candidates")
def api_waiver_candidates():
    """
    Returns scored waiver wire candidates for a league.
    Query params: platform, league_id, season, position (optional filter)
    """
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    league_id = (request.args.get("league_id") or "").strip()
    season = int(request.args.get("season") or datetime.now().year)
    position_filter = (request.args.get("position") or "").strip().upper()
    # D/ST aliases converge on the DEF tab; K and DEF are scored by the
    # streaming rankers (matchup-based), not the skill-position composite.
    if position_filter in ("DST", "D/ST", "D-ST"):
        position_filter = "DEF"
    # Recommendation horizon (#2): this_week (personalized immediate help, the
    # in-season default), four_week, or long-term stash. The ranking weights are
    # swapped per horizon so the list meaningfully reflects the choice.
    horizon = (request.args.get("horizon") or "").strip().lower()
    _horizon_explicit = horizon in _HORIZONS
    if not _horizon_explicit:
        horizon = "four_week"

    if not league_id:
        return jsonify({"error": "league_id required"}), 400

    try:
        ctx = get_league_ctx_from_cache(platform, league_id, season)
    except Exception as e:
        return _api_err("Request failed", e)

    # Playoff mode: once the playoffs have started, an unchosen horizon
    # defaults to this_week, so suggestions frame as streamers for the
    # remaining playoff weeks instead of a generic four-week window.
    # An explicit horizon choice is always respected.
    _playoff_mode = False
    try:
        _pws_wv = int((ctx.get("league_settings") or {}).get(
            "playoff_week_start") or 0)
        _cw_wv = int(ctx.get("current_week") or 0)
        _playoff_mode = bool(_pws_wv and _cw_wv and _cw_wv >= _pws_wv)
    except (TypeError, ValueError):
        _playoff_mode = False
    if _playoff_mode and not _horizon_explicit:
        horizon = "this_week"

    # Transactions delta (spec §5.2A): the pool below is derived from the
    # cached ctx rosters, which can be up to 12h old, so a player dropped
    # an hour ago would still read as rostered. The delta nets every
    # provider transaction newer than the ctx build into the derived
    # rostered set, cached 120s per league. Fail soft: any error derives
    # exactly as before.
    _wv_delta: dict = {}
    try:
        from utils.waiver_freshness import get_transactions_delta as _get_delta
        _wv_delta = _get_delta(platform, league_id, season, ctx) or {}
    except Exception:
        logger.debug("[waiver-candidates] transactions delta skipped",
                     exc_info=True)
        _wv_delta = {}

    # Result cache (see _WAIVER_CANDIDATES_CACHE above): an identical repeat
    # request inside the TTL serves the finished payload instead of re-running
    # the pipeline below. The delta hash is part of the key so the result
    # cache can never serve a pre-delta payload.
    _role_fp = ""
    try:
        # Resolve BEFORE keying, through the same call the pipeline makes
        # below: resolving memoizes the states onto the ctx, so keying off
        # the raw ctx would fingerprint "" on the first request and the
        # states' hash on every repeat, and the repeat would never hit.
        from utils.waiver_role import resolve_role_states as _resolve_fp
        _rs_fp_src = _resolve_fp(ctx) or {}
        if _rs_fp_src:
            _role_fp = hashlib.sha256(
                repr(sorted((str(k), repr(v))
                            for k, v in _rs_fp_src.items())).encode("utf-8")
            ).hexdigest()
    except Exception:
        _role_fp = ""
    _cand_key = _waiver_candidates_cache_key(
        platform, league_id, season, horizon, position_filter,
        (request.args.get("rid") or "").strip(), ctx,
        delta_hash=(_wv_delta.get("hash") or "") + _role_fp)
    _cand_hit = _waiver_candidates_cache_get(_cand_key)
    if _cand_hit is not None:
        return jsonify(_cand_hit)

    # K / D/ST tabs: scored by the shared streaming rankers (matchup-based
    # Vegas implied totals), presented in the same ranked-list shape as the
    # skill-position candidates. Skips the skill-position pipeline entirely.
    if position_filter in ("K", "DEF"):
        _kdef_resp = _api_waiver_candidates_kdef(
            position_filter, platform, league_id, season, ctx)
        if getattr(_kdef_resp, "status_code", None) == 200:
            _kdef_payload = _kdef_resp.get_json(silent=True)
            if _kdef_payload is not None:
                _waiver_candidates_cache_put(_cand_key, _kdef_payload)
        return _kdef_resp

    rosters = ctx.get("rosters") or []
    rostered_ids = {
        str(pid)
        for r in rosters
        for pid in (r.get("players") or [])
    }
    # Apply the transactions delta: drops since the ctx build leave the
    # rostered set (they are claimable now); adds since the build join it
    # (another team's new player must stop being suggested).
    _wv_dropped: dict = {}
    try:
        from utils.waiver_freshness import (
            apply_delta_to_rostered as _apply_delta,
            dropped_within as _dropped_within,
        )
        rostered_ids = _apply_delta(rostered_ids, _wv_delta)
        _wv_dropped = _dropped_within(_wv_delta, hours=48.0)
    except Exception:
        logger.debug("[waiver-candidates] delta apply skipped", exc_info=True)
        _wv_dropped = {}

    # Detect whether the rookie draft has happened by checking if any
    # current-year rookie Sleeper ID is already on a roster
    _rookie_sids_wv: set[str] = set()
    try:
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class as _grc_wv
        from dashboard_services.db import get_conn as _gc_wv
        _ry_wv = _grc_wv()
        with _gc_wv() as _cc_wv:
            _rr_wv = _cc_wv.execute(
                "SELECT sleeper_id FROM rookie_prospects WHERE draft_class_year = %s AND sleeper_id IS NOT NULL",
                (_ry_wv,),
            ).fetchall()
        _rookie_sids_wv = {str(r["sleeper_id"]) for r in _rr_wv if r["sleeper_id"]}
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
    _rookie_draft_done_wv = bool(_rookie_sids_wv and any(sid in rostered_ids for sid in _rookie_sids_wv))

    players_index = ctx.get("players_index") or {}
    model_value_table = list(get_model_value_table_cached() or [])

    _rp_wv = ctx.get("roster_positions") or []
    # Bench capacity some providers omit from roster_positions
    # (Fleaflicker: starters only) is restored from the viewer's
    # bench_slots once the viewer roster is known below; until then
    # the raw list stands. See effective_roster_positions.
    # Pick the value column that matches this league's format (redraft vs
    # dynasty, 1QB vs Superflex) -- shared with the offseason/Season-Hub card so
    # both waiver surfaces rank and display off identical values.
    _vf_wv, _vfb_wv = _waiver_value_keys(ctx)
    _rk_wv = _waiver_rank_label_key(ctx)
    # Auto-apply the league's TE premium, exactly like the value column: a no-op
    # for non-TE-premium leagues / non-TEs.
    _tep_wv = te_premium_from_settings(ctx.get("scoring_settings"))

    # Weekly usage trends: recent role growth is the strongest waiver signal.
    # Usage trends are a live in-season signal: last-3-week average vs season
    # average. In the offseason the only data is last season's final weeks, which
    # reads as if it were current activity ("Usage Spike / +6 touches" in July),
    # so we hide usage entirely until real games return. Value/breakout signals
    # ("Breakout", "Trending Up" from value-rank movement) still show.
    # Computed up-front so a credible usage spike can admit a low-value player
    # past the static value floor (#5).
    usage_trends: dict = {}
    try:
        from data_building.weekly_metrics import get_usage_trends
        _nfl_wv = get_nfl_state() or {}
        if str(_nfl_wv.get("season_type") or "").lower() != "off":
            usage_trends = get_usage_trends(int(_nfl_wv.get("season") or season))
    except Exception:
        usage_trends = {}

    # Deterministic discovery signals that may bypass the value floor (#5): a
    # *confirmed usage spike* only. Age, raw rank movement, and league-wide
    # trending-adds are deliberately NOT here — those are popularity/noise, and
    # admitting a 0-value, past-prime veteran into "best moves" just because he's
    # being added elsewhere (a signing/return rumor) is exactly what the floor is
    # meant to block. Trending players still show in the "Trending across leagues"
    # strip; they earn a spot in the ranked list once real usage shows up.
    _signal_ids: set[str] = set()
    try:
        for _pid_u, _ut in (usage_trends or {}).items():
            if isinstance(_ut, dict) and _usage_ratio(_ut.get("stat"), _ut.get("delta")) >= 1.0:
                _signal_ids.add(str(_pid_u))
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Unexpected big games from the shared detector for the most recently
    # completed week, pre-computed by scheduled ingestion (never detected on the
    # request path). Unlike a raw trending-add, a priority/speculative discovery
    # is a real performance signal, so it may bypass the value floor and it boosts
    # the ranked score below (folded into the opportunity combine, not summed).
    _big_games: dict = {}
    try:
        from dashboard_services.waiver_discoveries import get_week_discoveries
        _nfl_bg = get_nfl_state() or {}
        _bg_season = int(_nfl_bg.get("season") or season)
        _bg_week = max(1, int(_nfl_bg.get("week") or _nfl_bg.get("display_week") or 1) - 1)
        for _d in get_week_discoveries(_bg_season, _bg_week):
            _dp = str(_d.get("player_id") or "")
            if not _dp:
                continue
            _big_games[_dp] = _d
            if _d.get("category") in ("priority", "speculative"):
                _signal_ids.add(_dp)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Starting-role floor bypass (Wave 2 spec §2.3, generalizing the
    # Wave 1 §5.2B dropped-starter bypass into the single mechanism) +
    # the "claim by" process info (spec §5.2C). The process is computed
    # only when the league settings actually carry a waiver type +
    # process time (supplied by the league-rules overlay when present);
    # never guessed. Admission candidates are the fresh drops plus any
    # player carrying a role state; the helper judges both paths with
    # the same projection test, and role states resolve fail-soft (no
    # role layer -> dropped path only, exactly as Wave 1).
    _role_signals: dict = {}
    _bypass_ids: set = set()
    _waiver_process = None
    try:
        from utils.waiver_freshness import waiver_process_info as _wp_info
        _wp_settings = dict((ctx.get("league") or {}).get("settings") or {})
        _wp_settings.update(ctx.get("league_settings") or {})
        _waiver_process = _wp_info(_wp_settings)
    except Exception:
        _waiver_process = None
    try:
        from utils.waiver_role import resolve_role_states as _resolve_rs
        _rs_candidates = set(_wv_dropped.keys())
        _rs_candidates |= set(_resolve_rs(ctx).keys())
        if _rs_candidates:
            _role_signals = _starting_role_signals(
                ctx, rosters, (request.args.get("rid") or "").strip(),
                _rs_candidates, players_index, season,
                dropped_pids=set(_wv_dropped.keys()))
            _bypass_ids = set(_role_signals.keys())
    except Exception:
        logger.debug("[waiver-candidates] starting-role bypass skipped",
                     exc_info=True)
        _role_signals = {}
        _bypass_ids = set()

    candidates = []
    for row in model_value_table:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("id") or "")
        pos = str(row.get("position") or row.get("pos") or "").upper()
        team = str(row.get("team") or players_index.get(pid, {}).get("team") or "").strip().upper()
        if not pid or pid in rostered_ids:
            continue
        if pid in _rookie_sids_wv and not _rookie_draft_done_wv:
            continue
        if team in ("", "FA", "FREE AGENT"):
            continue
        if pos not in {"QB", "RB", "WR", "TE"}:
            continue
        try:
            val = float(row.get(_vf_wv) or row.get(_vfb_wv) or 0.0)
        except Exception:
            val = 0.0
        val = apply_te_premium(val, pos, _tep_wv)
        # Floor out near-zero-value noise, UNLESS a credible opportunity signal
        # (a real usage spike or a league-wide trending-add) justifies the look
        # (#5). Age / rank-noise-only players stay filtered.
        _below_floor = val < WEIGHTS.min_value
        if _below_floor and pid not in _signal_ids and pid not in _bypass_ids:
            continue
        pmeta_wv = players_index.get(pid, {})
        precise_age_wv = age_from_bday(pmeta_wv.get("bDay"))
        try:
            age = precise_age_wv if precise_age_wv is not None else float(row.get("age") or 0)
        except Exception:
            age = 0.0
        player_name = (
                row.get("name")
                or pmeta_wv.get("name")
                or f"Player {pid}"
        )
        candidates.append({
            "player_id": pid,
            "name": player_name,
            "position": pos,
            "team": row.get("team") or players_index.get(pid, {}).get("team") or "",
            "value": val,
            "age": age,
            "pos_rank_label": row.get(_rk_wv) or row.get("pos_rank_label") or "",
            "rank_change_7d": row.get("rank_change_7d"),
            "discovery": _below_floor,   # admitted on a credible signal, not value
            # Freshness (spec §5.2): when the transactions delta says this
            # player was dropped after the ctx build, and the league's
            # waiver process when the rules record carries one.
            "dropped_at": _wv_dropped.get(pid),
            "waiver_process": _waiver_process if pid in _wv_dropped else None,
            # Starting-role override (Wave 2 spec §2.3): the signal kind
            # and the role reason the row renders as a chip/why-line.
            "starting_role": pid in _role_signals,
            "signal_kind": (_role_signals.get(pid) or {}).get("signal_kind"),
            "role_state": (_role_signals.get(pid) or {}).get("state"),
            "role_reason": (_role_signals.get(pid) or {}).get("reason"),
        })

    # Breakout scores that align with the Breakout Engine page (same season
    # resolution + eligibility gate), so the "Breakout" waiver signal never tags
    # a player the engine wouldn't call a breakout.
    #
    # Enrich a DETERMINISTIC union of discovery sources rather than the arbitrary
    # first-100-by-value slice the old code used (#5): the top candidates by value
    # PLUS every signal/discovery candidate (usage spikes, trending adds, low-value
    # surprises), so an emerging player is never denied a breakout tag just because
    # a hundred higher-value names sorted ahead of him.
    waiver_breakout: dict = {}
    try:
        _db_url = os.getenv("DATABASE_URL", "").strip()
        if _db_url and not any(t in _db_url for t in ("USER", "PASSWORD", "HOST")):
            from dashboard_services.breakout_api import aligned_breakout_scores as _abs
            _by_value = sorted(
                candidates,
                key=lambda c: (-(c.get("value") or 0.0),
                               str(c.get("player_id") or "")))
            _breakout_ids = {c["player_id"] for c in _by_value[:150]}
            _breakout_ids |= {c["player_id"] for c in candidates
                              if c.get("discovery") or str(c["player_id"]) in _signal_ids}
            waiver_breakout = _abs(
                sorted(_breakout_ids),   # deterministic, order-independent
                int(season) if season else None,
            )
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Depth-chart injury vacancies: an injured player ahead of a candidate on
    # the same team+position frees up the role directly. The reduced players_index
    # cache lacks depth_chart_order / injury_status, so pull the full Sleeper
    # players feed (get_players_global) and index it once per request.
    _depth_idx_wv: dict = {}
    _full_players_wv: dict = {}
    try:
        _full_players_wv = get_players_global() or {}
        _depth_idx_wv = _build_depth_index(_full_players_wv)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Recent PPR points-per-game as a rest-of-season production proxy (#5), also
    # reused to size injury vacancies by the vacated role's production (#7).
    _ppg_by_pid_wv: dict = {}
    try:
        from utils.utils import load_usage_table
        for _u in (load_usage_table() or []):
            if isinstance(_u, dict):
                _upid = str(_u.get("player_id") or _u.get("id") or "")
                if _upid:
                    # Table rows are wrappers {"id", ..., "usage": {...}}; the
                    # usage metrics live in the nested dict, not the wrapper.
                    _u_inner = _u.get("usage")
                    if not isinstance(_u_inner, dict):
                        _u_inner = _u
                    _ppg_by_pid_wv[_upid] = _u_inner.get("ppr_ppg")
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Upcoming weekly projections -- a player projected for ~0 points across the
    # next N weeks IS the projection provider's read on how long they're out, so
    # count the leading zero-run to get the injury timeline directly (#: weeks
    # out from projections rather than guessing from the injury label).
    _future_week_projs_wv: list = []
    _future_week_teams_wv: list = []  # parallel: set of teams playing each week
    try:
        from utils.utils import load_week_projection, load_week_schedule
        _nfl_wk = get_nfl_state() or {}
        _proj_season = int(_nfl_wk.get("season") or season)
        # Anchor on the LEAGUE's week, not the NFL state week
        # (iteration 5). The NFL week flips on Tuesday while a
        # Fleaflicker league's matchup week can lag it, so anchoring
        # here on the NFL week loaded the NEXT week's projections and
        # schedule as "this week": Spencer Rattler's card read 17.7
        # vs NYJ (his following week's line) while the league's week
        # had him at Carolina for 14.73, and the lineup evaluation
        # judged him on the wrong week's map. Every other consumer in
        # this route (role signals, the Lab) already keys off the
        # ctx week; the NFL state is only the fallback for a ctx that
        # carries no week.
        _cur_week = int(ctx.get("current_week") or ctx.get("week")
                        or _nfl_wk.get("week")
                        or _nfl_wk.get("display_week") or 1)
        _horizon = int(round(float(WEIGHTS.injury_horizon_weeks))) + 2
        for _w in range(_cur_week, _cur_week + _horizon):
            _wp = load_week_projection(_proj_season, _w) or {}
            _future_week_projs_wv.append(_wp if isinstance(_wp, dict) else {})
            _teams = set()
            for _g in (load_week_schedule(_proj_season, _w) or []):
                if isinstance(_g, dict):
                    for _side in ("away", "home"):
                        _t = str(_g.get(_side) or "").upper()
                        if _t:
                            _teams.add(_t)
            _future_week_teams_wv.append(_teams)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Opponent tags for the target week (iteration 5): from the same
    # schedule source the Lineup Lab uses, keyed to the LEAGUE's week
    # above. A candidate's tag is computed here, never inherited from
    # a model row or a bundle built for another week: the live card
    # read "17.7 proj vs NYJ" for a Saints QB whose league-week game
    # was at Carolina. A team with no game this week maps to no
    # opponent, and the card shows none rather than a wrong one.
    try:
        _opp_map_wv = _week_opponent_map(_proj_season, _cur_week)
    except Exception:
        logger.debug("[waiver-candidates] opponent map failed", exc_info=True)
        _opp_map_wv = {}

    # Depth analysis is needed both to score vacancies and to know which injured
    # players need a healthy-role season PPG. Precompute once; resolving season
    # PPG for the entire NFL player feed (thousands of ids) with custom ESPN
    # scoring routinely timed the waiver request out while Start/Sit still worked.
    # Role-signal coverage for players with NO model value row
    # (Dec 24, league 92916): the enumeration above iterates the model
    # value table only, so the starting-role bypass could never admit
    # a player the table does not carry at all -- a Superflex league
    # in a playoff semifinal was shown no QB targets at any horizon
    # because its one starting free-agent QB had no row to enumerate.
    # The bypass ids already passed the role/projection test in
    # _starting_role_signals; this pass only gives those players the
    # candidate row the main loop could not. Admission still requires
    # the role signal: a starter projection alone stays floored out
    # (the Rattler rule pinned in test_waiver_role_override).
    if _bypass_ids:
        try:
            _cand_ids_bp = {str(c.get("player_id") or "")
                            for c in candidates}
            _mvt_by_id_bp = {
                str(r.get("id") or ""): r
                for r in model_value_table if isinstance(r, dict)}
            for _pid_bp in sorted(_bypass_ids):
                _pid_bp = str(_pid_bp)
                if not _pid_bp or _pid_bp in rostered_ids \
                        or _pid_bp in _cand_ids_bp:
                    continue
                if _pid_bp in _rookie_sids_wv \
                        and not _rookie_draft_done_wv:
                    continue
                _meta_bp = players_index.get(_pid_bp) or {}
                _row_bp = _mvt_by_id_bp.get(_pid_bp) or {}
                _pos_bp = str(
                    _row_bp.get("position") or _row_bp.get("pos")
                    or _meta_bp.get("pos")
                    or _meta_bp.get("position") or "").upper()
                if _pos_bp not in {"QB", "RB", "WR", "TE"}:
                    continue
                _team_bp = str(
                    _row_bp.get("team") or _meta_bp.get("team")
                    or "").strip().upper()
                if _team_bp in ("", "FA", "FREE AGENT"):
                    continue
                try:
                    _val_bp = float(
                        _row_bp.get(_vf_wv) or _row_bp.get(_vfb_wv)
                        or 0.0)
                except Exception:
                    _val_bp = 0.0
                _val_bp = apply_te_premium(_val_bp, _pos_bp, _tep_wv)
                candidates.append({
                    "player_id": _pid_bp,
                    "name": _row_bp.get("name")
                    or _meta_bp.get("name")
                    or f"Player {_pid_bp}",
                    "position": _pos_bp,
                    "team": _row_bp.get("team")
                    or _meta_bp.get("team") or "",
                    "value": _val_bp,
                    "age": 0.0,
                    "pos_rank_label": _row_bp.get(_rk_wv)
                    or _row_bp.get("pos_rank_label") or "",
                    "rank_change_7d": _row_bp.get("rank_change_7d"),
                    "discovery": True,
                    "dropped_at": _wv_dropped.get(_pid_bp),
                    "waiver_process": (
                        _waiver_process if _pid_bp in _wv_dropped
                        else None),
                    "starting_role": True,
                    "signal_kind": (
                        _role_signals.get(_pid_bp) or {}).get(
                            "signal_kind"),
                    "role_state": (
                        _role_signals.get(_pid_bp) or {}).get("state"),
                    "role_reason": (
                        _role_signals.get(_pid_bp) or {}).get("reason"),
                })
                _cand_ids_bp.add(_pid_bp)
        except Exception:
            logger.debug("[waiver-candidates] bypass row pass skipped",
                         exc_info=True)

    # Bounded enrichment pool: the top candidates by value plus every
    # discovery/signal candidate. The heavy depth-analysis + forward-projection
    # work below runs only for these; everyone else keeps no-signal defaults and
    # is ranked on value (with a cheap backward ROS ppg). This is the single most
    # important guard against the request timing out on leagues with a large
    # unrostered pool -- previously every candidate paid the full projection cost
    # even though only the top 30 are ever shown.
    _enrich_ids: set[str] = set()
    try:
        _by_value_enrich = sorted(
            candidates,
            key=lambda c: (-(c.get("value") or 0.0),
                           str(c.get("player_id") or "")))
        _enrich_ids = {c["player_id"] for c in _by_value_enrich[:_WAIVER_ENRICH_POOL]}
        _enrich_ids |= {c["player_id"] for c in candidates
                        if c.get("discovery") or c.get("starting_role")
                        or str(c["player_id"]) in _signal_ids}
        # Iteration 3, item 2: a just-dropped player (the user's own
        # Wednesday-batch drop especially) must be enriched like a
        # signal candidate — full forward projections — so he ranks
        # on his projection instead of falling below the shown cutoff
        # unenriched (Joe Milton never appeared in Best Moves at all).
        _enrich_ids |= {str(p) for p in (_wv_dropped or {}).keys()}
    except Exception:
        # Fail open: if the pool can't be built, enrich everyone (correct, slow)
        # rather than starving the ranking of signals.
        _enrich_ids = {str(c.get("player_id") or "") for c in candidates}

    _da_cache_wv: dict = {}
    _injured_for_ppg: set[str] = set()
    for _c_pre in candidates:
        _pid_pre = str(_c_pre.get("player_id") or "")
        if not _pid_pre or _pid_pre not in _enrich_ids:
            continue
        try:
            _da_pre = _depth_analysis_for_player(
                _pid_pre, _full_players_wv, _depth_idx_wv)
        except Exception:
            _da_pre = {}
        _da_cache_wv[_pid_pre] = _da_pre or {}
        for _v_pre in (_da_pre.get("vacated") or []):
            if isinstance(_v_pre, dict):
                _vid = str(_v_pre.get("pid") or "")
                if _vid:
                    _injured_for_ppg.add(_vid)

    # Season projected PPG -- the *healthy* production of a role, used to value an
    # injury vacancy (the injured player projects ~0 while hurt, so their own
    # recent ppg understates the role). Only the injured players ahead of
    # candidates need this -- not the full players feed.
    _season_ppg_wv: dict = {}
    if _injured_for_ppg:
        try:
            from utils.projection_resolver import resolve_projected_ppg_many
            _nfl_pj = get_nfl_state() or {}
            _pj_season = int(_nfl_pj.get("season") or season)
            _ids_wv = list(_injured_for_ppg)
            _pos_wv = {}
            for pid in _ids_wv:
                _meta = _full_players_wv.get(pid) or players_index.get(pid) or {}
                _pos_wv[pid] = str(_meta.get("position") or _meta.get("pos") or "")
            _resolved_wv = resolve_projected_ppg_many(
                _ids_wv, ctx.get("raw_scoring_settings") or {}, _pj_season,
                positions=_pos_wv)
            for _pid, _row in _resolved_wv.items():
                if _row.get("ppg") is not None:
                    _season_ppg_wv[str(_pid)] = _row["ppg"]
        except Exception:
            logger.debug("suppressed exception", exc_info=True)

    # Warm the ESPN return-date cache once per request so vacancy scoring doesn't
    # re-enter the fetch path for every injured player ahead of a candidate.
    try:
        from dashboard_services.injury_return import refresh_espn_return_dates as _refresh_espn_ret
        _refresh_espn_ret()
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    def _week_pts_wv(week_map, pid):
        """Numeric weekly projection for pid, scored for the league (Sleeper's
        published total for plain leagues, recompute for custom); None when the
        player is absent from the map."""
        from utils.fantasy_scoring import weekly_projection_points
        _pos = str(
            (_full_players_wv.get(str(pid)) or players_index.get(str(pid)) or {}).get("pos") or ""
        ).upper()
        return weekly_projection_points(
            week_map, pid, ctx.get("raw_scoring_settings"), _pos
        )

    def _weeks_out_wv(pid):
        """Projection-derived weeks-out for an injured player, or None if the
        weekly projections aren't available. Bye weeks (team not scheduled) are
        stripped first so a bye isn't mistaken for a missed game."""
        if not _future_week_projs_wv:
            return None
        _pm = _full_players_wv.get(str(pid)) or players_index.get(str(pid)) or {}
        _team = str(_pm.get("team") or "").upper()
        series = [_week_pts_wv(_wm, pid) for _wm in _future_week_projs_wv]
        plays = [
            (_team in _tset) if (_tset and _team) else True
            for _tset in _future_week_teams_wv
        ]
        series = _strip_bye_weeks(series, plays)
        if all(x is None for x in series):
            return None
        return _weeks_out_from_projections(series)

    def _forward_ppg_wv(pid):
        """Mean of a player's own upcoming (non-bye) weekly projections -- a
        forward-looking production estimate (#1), better than backward ppg.

        None only when the feed itself is unavailable for the window (unknown,
        not zero). A player absent from a live feed is genuinely unprojected
        (see _resolve_forward_ppg): 0.0, never a backward-production fallback.
        """
        if not _future_week_projs_wv:
            return None
        _pm = _full_players_wv.get(str(pid)) or players_index.get(str(pid)) or {}
        _team = str(_pm.get("team") or "").upper()
        vals = []
        _feed_live = False
        for _i, _wm in enumerate(_future_week_projs_wv):
            if _wm:
                _feed_live = True
            _tset = _future_week_teams_wv[_i] if _i < len(_future_week_teams_wv) else set()
            if _tset and _team and _team not in _tset:
                continue  # bye
            _p = _week_pts_wv(_wm, pid)
            if _p is not None:
                vals.append(max(0.0, _p))
        return _resolve_forward_ppg(vals, _feed_live)

    # Upcoming schedule ease per position (#3): a soft slate nudges a candidate up.
    _matchup_by_pos_wv: dict = {}
    try:
        for _mp in ("QB", "RB", "WR", "TE"):
            _rmap, _mtot, _minfo, _mz = _matchup_rank_table(season, _mp)
            _matchup_by_pos_wv[_mp] = (_rmap or {}, int(_mtot or 0))
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Positional scarcity / value-over-replacement (#4): value above the position's
    # replacement level is worth more where the drop-off is steeper.
    _repl_by_pos_wv: dict = {}
    try:
        _vals_by_pos = {}
        for _row in model_value_table:
            if isinstance(_row, dict):
                _rpos = str(_row.get("position") or _row.get("pos") or "").upper()
                if _rpos in ("QB", "RB", "WR", "TE"):
                    try:
                        _vals_by_pos.setdefault(_rpos, []).append(
                            float(_row.get(_vf_wv) or _row.get(_vfb_wv) or 0.0)
                        )
                    except (TypeError, ValueError):
                        pass
        _teams_n = len(rosters) or 12
        _repl_cutoffs = {"QB": _teams_n * 2, "RB": _teams_n * 3,
                         "WR": _teams_n * 3, "TE": _teams_n * 1}
        _repl_by_pos_wv = _replacement_levels(_vals_by_pos, _repl_cutoffs)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # Viewer roster need (#4): a position the viewer is short on is worth more.
    _need_scores_wv: dict = {}
    try:
        _starter_reqs = _starter_need_counts(_rp_wv, extra_depth=1)
        _vsess = get_viewer_session_for_league(ctx.get("users") or [], rosters)
        _vrid = str((_vsess or {}).get("viewer_roster_id") or "")
        if _vrid:
            _vros = next((r for r in rosters if str(r.get("roster_id")) == _vrid), None)
            if _vros:
                _counts = {}
                for _pid in (_vros.get("players") or []):
                    _pp = _full_players_wv.get(str(_pid)) or players_index.get(str(_pid)) or {}
                    _ppos = str(_pp.get("position") or _pp.get("pos") or "").upper()
                    if _ppos in ("QB", "RB", "WR", "TE"):
                        _counts[_ppos] = _counts.get(_ppos, 0) + 1
                _need_scores_wv = _positional_need_scores(_counts, _starter_reqs)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    # This-week starter holes (2026-12-08): the count-based need score
    # above cannot see a hole created by THIS week's availability — a
    # rostered TE who is Out or on bye still counts as a body, so a team
    # with no startable TE got no TE need signal at all, while its three
    # healthy QBs read as merely "no bonus" and generic QB scores topped
    # the list. A hole is: fewer AVAILABLE players at a position (not
    # seriously hurt, team playing this week) than the lineup's
    # dedicated slots for it. Hole positions get the maximum need score
    # here, are guaranteed evaluation pool slots below, and their fills
    # rank by lineup gain in the team-fit ordering of the result.
    _hole_positions_wv: set = set()
    try:
        _hole_rid = str((request.args.get("rid") or "")).strip()
        _hole_ros = None
        for _cand_rid in (_hole_rid, _vrid if "_vrid" in dir() else ""):
            if _cand_rid:
                _hole_ros = next(
                    (r for r in rosters
                     if str(r.get("roster_id")) == str(_cand_rid)), None)
                if _hole_ros is not None:
                    break
        if _hole_ros is not None:
            from utils.lineup_slots import count_lineup_slots as _cls_wv
            from utils.waivers import is_seriously_hurt as _ish_wv2
            _dedicated = _cls_wv(_rp_wv or [])
            _inactive = {str(p) for p in (_hole_ros.get("reserve") or [])}
            _inactive |= {str(p) for p in (_hole_ros.get("taxi") or [])}
            _teams_wk0 = (_future_week_teams_wv[0]
                          if _future_week_teams_wv else set())
            _avail: dict = {}
            for _pid in (_hole_ros.get("players") or []):
                _pid = str(_pid)
                if _pid in _inactive:
                    continue
                _pp = _full_players_wv.get(_pid) or {}
                _pi = players_index.get(_pid) or {}
                _ppos = str(_pp.get("position") or _pp.get("pos")
                            or _pi.get("position") or _pi.get("pos")
                            or "").upper()
                if _ppos not in ("QB", "RB", "WR", "TE"):
                    continue
                _status = _pp.get("injury_status") or _pp.get("status") \
                    or _pi.get("injury_status") or _pi.get("status") or ""
                if _ish_wv2(_status):
                    continue
                _team = str(_pp.get("team") or _pi.get("team") or "").upper()
                if _teams_wk0 and _team and _team not in _teams_wk0:
                    continue  # on bye this week
                _avail[_ppos] = _avail.get(_ppos, 0) + 1
            for _pos in ("QB", "RB", "WR", "TE"):
                if _avail.get(_pos, 0) < int(_dedicated.get(_pos) or 0):
                    _hole_positions_wv.add(_pos)
                    _need_scores_wv[_pos] = 1.0
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
        _hole_positions_wv = set()

    _now_ms_wv = time.time() * 1000.0

    def _freshness_wv(injured_pids):
        # Proxy for injury recency via Sleeper's last_modified (ms): a role that
        # went stale weeks ago is largely already absorbed by whoever replaced it.
        lms = [
            _full_players_wv.get(str(p), {}).get("last_modified")
            for p in (injured_pids or [])
        ]
        lms = [x for x in lms if isinstance(x, (int, float)) and x > 0]
        if not lms:
            return 1.0
        days_old = (_now_ms_wv - max(lms)) / 86400000.0
        return max(0.6, min(1.0, 1.0 - max(0.0, days_old - 10.0) / 60.0))

    # Attach every signal the shared scorer/labeler in utils.waiver_score reads,
    # so ranking + badge reflect: usage spikes, depth-chart injury vacancies
    # (proximity/volume/freshness weighted), the candidate's own health, roster
    # need, and rest-of-season production -- not just static dynasty value.
    for c in candidates:
        # Safe defaults so a failed signal-join for one candidate can't 500 the
        # whole response (or the sort / result-building below that read these).
        c.setdefault("usage_delta", None)
        c.setdefault("usage_stat", None)
        c["injured_ahead"] = c.get("injured_ahead") or []
        c.setdefault("healthy_ahead", None)
        c["vacated"] = c.get("vacated") or []
        c.setdefault("injury_freshness", None)
        c.setdefault("self_status", "")
        c.setdefault("own_proj_ppg", None)
        c.setdefault("ros_ppg", None)
        c.setdefault("need_mult", 1.0)
        c.setdefault("schedule_ease_rank", None)
        c.setdefault("schedule_total", 0)
        c.setdefault("scarcity_mult", 1.0)
        c.setdefault("handcuff_upside", 0.0)
        try:
            ut = usage_trends.get(c["player_id"]) or {}
            c["usage_delta"] = ut.get("delta")
            c["usage_stat"] = ut.get("stat")

            _da = _da_cache_wv.get(c["player_id"]) or {}
            _inj_pids = _da.get("injured_pids_ahead") or []
            c["injured_ahead"] = _da.get("injured_ahead") or []
            c["healthy_ahead"] = _da.get("healthy_ahead") or 0

            # Handcuff upside (#8): the immediate backup to a healthy, high-usage
            # starter is a valuable stash -- if that starter goes down the role, and
            # the fantasy points, transfer wholesale. Only the direct #2 (exactly
            # one healthy body ahead) to an elite lead back earns it, scaled by that
            # starter's ROS production. RB-only: no other position concentrates a
            # role into a single handcuff the way a bell-cow backfield does.
            _hc = 0.0
            if c["position"] == "RB" and c["healthy_ahead"] == 1:
                _sp = (_da.get("healthy_pids_ahead") or [None])[0]
                if _sp is not None:
                    _sppg = _forward_ppg_wv(_sp) or _ppg_by_pid_wv.get(_sp) or 0.0
                    try:
                        _sppg = float(_sppg or 0.0)
                    except (TypeError, ValueError):
                        _sppg = 0.0
                    # ~14 ppg lead back → starts earning; ~19+ ppg bell-cow → full.
                    _hc = max(0.0, min(1.0, (_sppg - 14.0) / 5.0))
            c["handcuff_upside"] = _hc
            # Value each vacancy from the injured player's role production (healthy
            # season projected ppg, else recent ppg) and, crucially, from how long
            # they're projected to be out (leading zero-run in the weekly
            # projections) rather than a fixed guess by injury label.
            _vac = _da.get("vacated") or []
            for _v in _vac:
                _vpid = str(_v.get("pid"))
                _v["proj_ppg"] = _season_ppg_wv.get(_vpid) or _ppg_by_pid_wv.get(_vpid)
                try:
                    from dashboard_services.injury_return import weeks_out_for_player as _espn_wo
                    _espn_weeks = _espn_wo(_vpid)
                except Exception:
                    _espn_weeks = None
                if _espn_weeks is not None:
                    _v["weeks_out"] = _espn_weeks
                    _v["return_source"] = "espn"
                else:
                    _v["weeks_out"] = _weeks_out_wv(_vpid)
                    _v["return_source"] = "status"
            c["vacated"] = _vac
            c["injury_freshness"] = _freshness_wv(_inj_pids)

            _self = _full_players_wv.get(c["player_id"]) or {}
            c["self_status"] = _self.get("injury_status") or _self.get("status") or ""

            # Forward projected ppg for this candidate (#1) -- used for production
            # and, via the transfer guard (#2), to fade injury upside taken. Only
            # computed for the bounded enrichment pool; deep-value also-rans fall
            # back to the cheap backward ppg lookup so they're still ranked on
            # production without each paying the ~6-week projection scoring cost.
            _fwd_ppg = (_forward_ppg_wv(c["player_id"])
                        if c["player_id"] in _enrich_ids else None)
            c["own_proj_ppg"] = _fwd_ppg
            c["ros_ppg"] = _fwd_ppg if _fwd_ppg is not None else _ppg_by_pid_wv.get(c["player_id"])

            c["need_mult"] = _need_multiplier(c["position"], _need_scores_wv)

            # Upcoming schedule ease (#3).
            _team_up = str(_self.get("team") or players_index.get(c["player_id"], {}).get("team")
                           or c.get("team") or "").upper()
            _rmap_s, _tot_s = _matchup_by_pos_wv.get(c["position"], ({}, 0))
            c["schedule_ease_rank"] = _rmap_s.get(_team_up)
            c["schedule_total"] = _tot_s

            # Positional scarcity (#4).
            c["scarcity_mult"] = _scarcity_multiplier(c["position"], c["value"], _repl_by_pos_wv)

            # Unexpected big game -> a bounded opportunity boost (#6/#7), scored
            # from surprise * sustainability so a fluky watchlist game barely
            # registers while a sustainable priority discovery is a real bump.
            _disc = _big_games.get(c["player_id"])
            if _disc:
                try:
                    _sp = float(_disc.get("performance_surprise") or 0.0)
                    _su = float(_disc.get("role_sustainability") or 0.0)
                except (TypeError, ValueError):
                    _sp = _su = 0.0
                c["big_game_pts"] = min(_sp * _su * WEIGHTS.big_game_scale, WEIGHTS.big_game_max)
                c["big_game_category"] = _disc.get("category")
                c["big_game_priority"] = _disc.get("category") == "priority"
        except Exception:
            logger.exception("[waiver-candidates] signal join failed for %s", c.get("player_id"))
            continue

    # Horizon-aware weights (#2): this_week mutes age/long-term value and leans on
    # forward production; stash leans on value/youth and de-emphasizes this-week
    # injury opportunity. Dynasty stashes weight age/value more, using the same
    # value column the league already resolved (redraft vs dynasty).
    _is_dynasty = bool(_vf_wv and "dynasty" in str(_vf_wv).lower())
    _horizon_w = _horizon_weights(horizon, dynasty=_is_dynasty)

    def _safe_pickup_score(c):
        try:
            return _waiver_pickup_score(c, waiver_breakout, _WAIVER_PRIME_MAX, w=_horizon_w)
        except Exception:
            logger.exception("[waiver-candidates] pickup score failed for %s", c.get("player_id"))
            return 0.0

    # Deterministic multi-key order (iteration 3, item 6): score ties
    # at the shown-30 boundary previously resolved by pool-build
    # order, so a candidate could appear in one load and vanish in
    # the next with no data change.
    candidates = _deterministic_candidate_order(candidates, _safe_pickup_score)
    if position_filter and position_filter in {"QB", "RB", "WR", "TE"}:
        candidates = [c for c in candidates if c["position"] == position_filter]

    # Injury rule: in redraft, a seriously hurt player (OUT / DOUBTFUL / IR /
    # PUP / NFI / NA / SUS) is never a pickup recommendation, so drop them from
    # the ranked list entirely. Dynasty keeps them with the injury flag below
    # (an IR stash can be a real move there). self_status was joined above from
    # the full players feed.
    candidates = _drop_seriously_hurt(candidates, dynasty=_is_dynasty)

    # Zero-projection gate (iteration 2, item 7): a candidate the live
    # projection feed does not project at all — forward PPG resolves to
    # exactly 0.0 on a live feed, the provider's read that he will not
    # play — is not a Best Move, whatever his static value says. The
    # Nov 12 list carried Joe Fagnano (dropped by the viewer on Nov 5,
    # 0.00 projection) and Kenny Pickett (0.00). A starting-role signal
    # (the site's own verified starter call) exempts a player, since a
    # projection lag must not kill it, and a dead feed (forward PPG
    # None = unknown, not zero) never gates. Resolution is lazy and
    # stops once the shown 30 are settled, so deep also-rans that were
    # never going to display cost no projection lookups.
    _fwd_memo: dict = {}

    def _fwd0(pid):
        if pid not in _fwd_memo:
            try:
                _fwd_memo[pid] = _forward_ppg_wv(pid)
            except Exception:
                _fwd_memo[pid] = None
        return _fwd_memo[pid]

    _gated: list = []
    _kept = 0
    for c in candidates:
        if _kept >= 30:
            _gated.append(c)
            continue
        _fwd = c.get("own_proj_ppg")
        if _fwd is None:
            _fwd = _fwd0(c["player_id"])
        if _fwd is not None and float(_fwd or 0) == 0.0 \
                and not c.get("starting_role"):
            continue
        _gated.append(c)
        _kept += 1
    candidates = _gated

    result = []
    if position_filter:
        _shown = candidates[:30]
    else:
        # Evaluation pool (2026-12-08): the old global top-30-by-score
        # cut ran BEFORE team-fit evaluation, so a position whose
        # projections sit on a lower scale (TE ~10 ppg vs QB ~20+) could
        # be crowded out entirely — a team with no startable TE saw no
        # TE at all. Reserve per-position slots in the pool: the top
        # candidates at EACH position are evaluated, and the team-fit
        # ordering after evaluation decides the final 30.
        _shown = list(candidates[:30])
        _shown_ids = {c["player_id"] for c in _shown}
        _per_pos: dict = {}
        for c in _shown:
            _per_pos[c["position"]] = _per_pos.get(c["position"], 0) + 1
        for c in candidates[30:]:
            if len(_shown) >= 62:
                break
            if _per_pos.get(c["position"], 0) >= 8:
                continue
            if c["player_id"] in _shown_ids:
                continue
            _shown.append(c)
            _shown_ids.add(c["player_id"])
            _per_pos[c["position"]] = _per_pos.get(c["position"], 0) + 1
    # One bulk local read. SportsGameOdds ingestion is scheduled separately and
    # never runs in this request path.
    try:
        from dashboard_services.market_intelligence.repository import attach_weekly_signals as _attach_mi_wv
        from dashboard_services.market_intelligence.signals import market_opportunity as _mi_opp
        _mi_state_wv = get_nfl_state() or {}
        _mi_week_wv = int(_mi_state_wv.get("week") or _mi_state_wv.get("display_week") or 1)
        _attach_mi_wv(_shown, int(_mi_state_wv.get("season") or season), _mi_week_wv,
                      site_key="ros_ppg", scoring_settings=ctx.get("raw_scoring_settings") or {})
    except Exception:
        logger.debug("market intelligence unavailable for waivers", exc_info=True)
    from utils.model_confidence import confidence_from_inputs
    # Badge trend relative to the shown set so the (trend-sorted) list doesn't
    # read "Rising Fast" on every row.
    _fast_thr, _up_thr = _adaptive_trend_thresholds([c.get("rank_change_7d") for c in _shown])

    # Suggested FAAB bid band (% of budget). Only the top targets warrant real
    # money; a player who fills the viewer's own roster need is nudged up. A band
    # rather than a number because league budgets differ ($100 / $1000 / rolling);
    # the % reads the same regardless. Gated client-side on the league using FAAB.
    _fx = _waiver_faab_context(ctx)
    _faab_enabled = _fx["enabled"]
    _season_phase = _fx["phase"]
    _faab_total = _fx["total"]
    _faab_waiver_type = _fx["waiver_type"]
    # Remaining budget is filled from the viewer's roster below (if identifiable);
    # referenced at call time so the closure picks up the assigned value.
    _faab_remaining = None

    def _faab_for(_c):
        # List-independent (#4): the bid comes from this player's own absolute
        # composite score and context, never the displayed list's min/max, so
        # filtering or paging never changes a player's suggested bid.
        return _faab_recommendation(
            _safe_pickup_score(_c),
            budget_total=_faab_total, budget_remaining=_faab_remaining,
            waiver_type=_faab_waiver_type, season_phase=_season_phase,
            need_mult=_c.get("need_mult") or 1.0,
            handcuff_upside=_c.get("handcuff_upside") or 0.0,
            role_duration=(_c.get("role_duration")
                           if _c.get("role_duration") is not None else 1.0),
        )

    # ── Add/drop pairing: for each target, the best player on the viewer's own
    # roster to cut to make room. Prefer thinning a position where the viewer is
    # deep (esp. the add's own position); only ever suggest a drop that's a value
    # downgrade from the add, so the pairing is always a genuine upgrade. Needs
    # the viewer's roster, passed as ?rid= (the shared page cache means the client
    # supplies it, matching the window._viewerRid personalization pattern).
    # Only surface drops when the active roster is full -- otherwise they can add
    # without cutting anyone.
    _rid = (request.args.get("rid") or "").strip()
    _mvt_by_id = _waiver_value_index()
    # Keep-depth from THIS league's actual starting requirements (#3), not a fixed
    # 2QB/5RB/6WR/2TE heuristic: a position is "spare" only past its starters +
    # one bench of insurance. Superflex/FLEX/TE-premium already flow through
    # starter_need_counts, so a Superflex league wants a 2nd QB and a TE-premium
    # league values TE depth automatically.
    try:
        _keep_depth = _starter_need_counts(_rp_wv, extra_depth=1)
    except Exception:
        _keep_depth = {"QB": 2, "RB": 5, "WR": 6, "TE": 2}

    # Protected players never suggested as a cut (#3): current-class rookies (in
    # redraft only if the caller keeps them; here we protect the drafted class),
    # dynasty taxi/reserve, and the viewer's explicit "Do not drop" list.
    _protected: set[str] = set()
    try:
        from flask import session as _sess_wv
        _protected |= load_do_not_drop(_sess_wv.get("account_id"), platform, league_id)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    def _roster_val(pid: str) -> float:
        row = _mvt_by_id.get(pid) or {}
        try:
            return apply_te_premium(
                float(row.get(_vf_wv) or row.get("value") or 0.0),
                str(row.get("position") or "").upper(), _tep_wv)
        except Exception:
            return 0.0

    _drop_pool: list = []
    _pos_counts: dict = {}
    _roster_full = False
    _viewer_active: list = []
    _viewer_roster = next((r for r in rosters if str(r.get("roster_id")) == _rid), None) if _rid else None
    if _viewer_roster:
        _res = {str(p) for p in (_viewer_roster.get("reserve") or [])}
        _tax = {str(p) for p in (_viewer_roster.get("taxi") or [])}
        _active = [str(p) for p in (_viewer_roster.get("players") or [])
                   if str(p) not in _res and str(p) not in _tax]
        _viewer_active = list(_active)
        _rp_wv = _effective_roster_positions(_viewer_roster, _rp_wv)
        _slot_n = len([s for s in (_rp_wv or [])
                       if str(s).upper() not in ("IR", "TAXI", "RESERVE", "IR+")])
        _roster_full = _roster_needs_drop(len(_active), _slot_n)
        # Remaining FAAB budget for this viewer (#4): season total minus spent, so
        # dollar guidance never exceeds what they can actually bid. Sleeper reports
        # waiver_budget_used on the roster; ESPN acquisitionBudgetSpent.
        if _faab_total is not None:
            _rs = _viewer_roster.get("settings") or {}
            _used = _safe_int(_rs.get("waiver_budget_used"),
                              _safe_int(_rs.get("acquisitionBudgetSpent"), 0))
            _faab_remaining = max(0, int(_faab_total) - int(_used or 0))
        for pid in _active:
            pid = str(pid)
            row = _mvt_by_id.get(pid) or {}
            meta = players_index.get(pid, {})
            pos = str(row.get("position") or meta.get("pos") or "").upper()
            name = row.get("name") or meta.get("name") or f"Player {pid}"
            _pos_counts[pos] = _pos_counts.get(pos, 0) + 1
            # Protect dynasty rookies / taxi stashes and the viewer's explicit
            # "Do not drop" list, but do NOT auto-protect rookies in redraft (#3):
            # in a redraft league a benched rookie is a fair cut. Protected players
            # still count toward position depth (they occupy a roster spot).
            if pid in _protected or (pid in _rookie_sids_wv and _is_dynasty):
                continue
            _drop_pool.append({"player_id": pid, "name": name, "position": pos,
                               "value": _roster_val(pid)})
        _drop_pool.sort(key=lambda d: (d["value"], str(d["player_id"])))  # weakest first, deterministic

    # Scarce-position starters (best-projected QB / TE): filled in after
    # the per-week roster points are built below; _drop_for and
    # _lineup_eval_for read it at call time. A scarce starter may only
    # be dropped for an add at his OWN position (a replacement in the
    # same move), never as the generic cut for an unrelated add.
    _scarce_ids: set = set()

    def _drop_for(_c):
        if not _roster_full or not _drop_pool:
            return None
        add_val = _c.get("value") or 0.0
        add_pos = _c.get("position") or ""
        elig = [d for d in _drop_pool if d["value"] < add_val]
        elig = [d for d in elig
                if str(d["player_id"]) not in _scarce_ids
                or d["position"] == add_pos]
        if not elig:
            return None  # everyone you'd cut is worth more than the add -- hold
        same_pos = [d for d in elig
                    if d["position"] == add_pos and _pos_counts.get(add_pos, 0) > _keep_depth.get(add_pos, 3)]
        deep = [d for d in elig if _pos_counts.get(d["position"], 0) > _keep_depth.get(d["position"], 3)]
        pick = (same_pos or deep or elig)[0]
        return {"player_id": pick["player_id"], "name": pick["name"],
                "position": pick["position"], "value": round(pick["value"])}

    # ── Lineup-based team-improvement (#1): does adding the player actually raise
    # the viewer's best legal lineup, and if so who does he replace / who is cut?
    # Reuses the shared optimal-lineup solver via utils.waiver_lineup. Points come
    # from each player's own forward projection (a consistent, league-scored read),
    # so a bench add contributes no starting gain and byes/injuries drop to ~0 on
    # their own. Only runs when the viewer's roster is identified.
    def _brief(pid):
        pid = str(pid)
        meta = players_index.get(pid, {}) or _full_players_wv.get(pid, {})
        row = _mvt_by_id.get(pid) or {}
        return {"player_id": pid,
                "name": row.get("name") or meta.get("name") or f"Player {pid}",
                "position": str(row.get("position") or meta.get("pos")
                                or meta.get("position") or "").upper()}

    _roster_pts: dict = {}
    _roster_pos: dict = {}
    if _viewer_active:
        for _rpid in _viewer_active:
            _rpid = str(_rpid)
            try:
                _pp = _forward_ppg_wv(_rpid)
            except Exception:
                _pp = None
            if _pp is None:
                _pp = _ppg_by_pid_wv.get(_rpid)
            _roster_pts[_rpid] = max(0.0, float(_pp)) if _pp is not None else 0.0
            _roster_pos[_rpid] = _brief(_rpid)["position"]
    _drop_by_id = {d["player_id"]: d for d in _drop_pool}

    # Real per-week points for the next 4 weeks (item 2): the scalar
    # forward-PPG map above made horizon_gain a copy of the week gain.
    # Roster maps are built once (bounded: viewer roster x 4 weeks);
    # candidate points are scored per week inside _lineup_eval_for.
    _weekly_roster_pts: list = []
    try:
        for _wm in (_future_week_projs_wv or [])[:4]:
            if not _wm:
                _weekly_roster_pts.append({})
                continue
            _weekly_roster_pts.append({
                _rpid: (lambda _v: max(0.0, float(_v)) if _v is not None else 0.0)(
                    _week_pts_wv(_wm, _rpid))
                for _rpid in _viewer_active
            })
    except Exception:
        logger.debug("per-week roster points failed", exc_info=True)
        _weekly_roster_pts = []

    # Forward-coverage drop protection (iteration 3, item 2): a player
    # who is a projected starter at his position in a future week —
    # the coverage the GM brief maps — is never the suggested drop.
    # The Nov 19 list paired a QB add with dropping Drew Lock, her
    # Week 12 starting QB. Mutates _drop_pool in place (the lineup
    # evaluator reads it by closure) and rebuilds _drop_by_id.
    if _weekly_roster_pts and _drop_pool:
        try:
            _cov_protected = _forward_coverage_protected_ids(
                _viewer_active, _roster_pos, _weekly_roster_pts, _rp_wv)
        except Exception:
            _cov_protected = set()
        if _cov_protected:
            _drop_pool[:] = [
                d for d in _drop_pool
                if str(d["player_id"]) not in _cov_protected]
            _drop_by_id.clear()
            _drop_by_id.update(
                {d["player_id"]: d for d in _drop_pool})

    # Scarce-position starters (Dec 24, league 92916): the coverage rule
    # above protects a starter only when his backup cannot start, so a
    # starting TE with a scrub behind him (Kincaid / Taylor) stayed
    # droppable and was named as the cut for every top add. The best-
    # projected QB and TE are now marked scarce: _drop_for and
    # _lineup_eval_for may only drop one for a same-position add.
    if _weekly_roster_pts and _viewer_active:
        try:
            _scarce_ids = _scarce_position_starter_ids(
                _viewer_active, _roster_pos, _weekly_roster_pts)
        except Exception:
            _scarce_ids = set()

    def _lineup_eval_for(_c, _bscore=0.0):
        """PickupEvaluation for the viewer's roster, or None if not evaluable."""
        if not _viewer_active or not _roster_pts:
            return None
        cid = str(_c["player_id"])
        cand_pts = _c.get("ros_ppg")
        if cand_pts is None:
            return None
        pm = dict(_roster_pts)
        pm[cid] = max(0.0, float(cand_pts))
        pos = dict(_roster_pos)
        pos[cid] = _c.get("position")
        # Speculative upside lets a *promising* player surface as a stash without
        # claiming a lineup gain it doesn't produce (#1). A stash implies youth or
        # a real breakout — an aging veteran is never a "stash", so gate it on
        # being under the position's prime age (or carrying a genuine breakout).
        try:
            _age = float(_c.get("age") or 0)
        except (TypeError, ValueError):
            _age = 0.0
        _prime = _WAIVER_PRIME_MAX.get(str(_c.get("position") or "").upper(), 28)
        _young = 0 < _age < _prime
        _spec = min(1.0, float(_bscore or 0.0) / 80.0)
        if _c.get("discovery") and _young:
            _spec = max(_spec, 0.8)
        try:
            from utils.waiver_lineup import evaluate_pickup as _eval_pickup
            _weekly = None
            if _weekly_roster_pts and any(_weekly_roster_pts):
                try:
                    from utils.waivers import weekly_maps_from_per_week_points as _wk_maps
                    _cand_team = str(_c.get("team") or "").upper()
                    _cand_pts_wk = []
                    _cand_byes = []
                    for _wi, _wm in enumerate((_future_week_projs_wv or [])[:4]):
                        _cand_pts_wk.append(
                            _week_pts_wv(_wm, cid) if _wm else None)
                        _tset = (_future_week_teams_wv[_wi]
                                 if _wi < len(_future_week_teams_wv) else set())
                        _cand_byes.append(bool(
                            _tset and _cand_team and _cand_team not in _tset))
                    if _cand_pts_wk and _cand_pts_wk[0] is not None:
                        _weekly = _wk_maps(
                            _viewer_active, cid, _weekly_roster_pts,
                            _cand_pts_wk, _cand_byes)
                except Exception:
                    logger.debug("per-week eval build failed for %s", cid, exc_info=True)
                    _weekly = None
            _score_map_wv = None
            _locked_wv = None
            try:
                from utils.waivers import (
                    game_locked_starter_pids as _glsp_wv,
                    pool_score_map as _psm_wv)
                _score_map_wv = _psm_wv(
                    ctx.get("season") or season,
                    ctx.get("current_week") or ctx.get("week"),
                    ctx.get("raw_scoring_settings")
                    or ctx.get("scoring_settings")) or None
                _teams_wv = {
                    str(_pid): str((_meta or {}).get("team") or "")
                    for _pid, _meta in (players_index or {}).items()}
                _locked_wv = _glsp_wv(
                    ctx.get("season") or season,
                    ctx.get("current_week") or ctx.get("week"),
                    (_viewer_roster or {}).get("starters") or [],
                    _teams_wv) or None
            except Exception:
                _score_map_wv = None
                _locked_wv = None
            return _eval_pickup(
                cid, _c.get("position"), _viewer_active,
                _weekly or [{"pts_map": pm, "covered": True}], pos, _rp_wv,
                droppable_pids=[
                    d["player_id"] for d in _drop_pool
                    if str(d["player_id"]) not in _scarce_ids
                    or d["position"] == _c.get("position")],
                locked_starter_pids=_locked_wv,
                speculative_upside=_spec,
                week0_score_map=_score_map_wv,
            )
        except Exception:
            logger.debug("lineup eval failed for %s", cid, exc_info=True)
            return None

    _adds_by_id = {}
    try:
        for row in _sleeper_trending_adds(limit=50) or []:
            pid = str(row.get("player_id") or "")
            if pid:
                _adds_by_id[pid] = int(row.get("count") or 0)
    except Exception:
        _adds_by_id = {}

    # Injury flags for the shown rows: designation + body part from the full
    # players feed, ESPN return timeline when known (cache warmed above).
    try:
        from dashboard_services.injury_return import weeks_out_for_player as _espn_wo_row
    except Exception:
        _espn_wo_row = None

    def _injury_fields_wv(c):
        pid = str(c.get("player_id") or "")
        meta = _full_players_wv.get(pid) or {}
        status = c.get("self_status") or meta.get("injury_status") or ""
        body = meta.get("injury_body_part") or ""
        weeks = None
        if _espn_wo_row is not None:
            try:
                weeks = _espn_wo_row(pid)
            except Exception:
                weeks = None
        return {
            "injury_status": status or None,
            "injury_body_part": body or None,
            "injury_note": _waiver_injury_note(status, body, weeks),
        }

    # QB coverage (2026-10-16): the shared rule from utils.waivers. When
    # the viewer's QB room is covered in a 1QB format (healthy QBs
    # at/above the QB slot and no week in the horizon leaves fewer
    # available QBs than slots), a QB candidate's add outcome is
    # downgraded to a
    # hold below: the row stays browsable, but it cannot carry a lineup
    # gain, a drop suggestion, or the "Top move" group verdict. Without
    # this, a spot-week projection edge over the starter (Mayfield over
    # Williams) rendered as a claim recommendation for a fourth QB in a
    # 1QB league.
    _qb_covered_wv = False
    try:
        if _viewer_active:
            from utils.waivers import qb_coverage_detail as _qbc_wv
            from utils.waivers import is_seriously_hurt as _ish_wv
            _wv_pos = {str(p): str(_roster_pos.get(p) or "") for p in _viewer_active}
            _wv_inj = {}
            for _p in _viewer_active:
                _m = _full_players_wv.get(str(_p)) or {}
                _wv_inj[str(_p)] = _m.get("injury_status") or _m.get("status") or ""
            _wv_avail = []
            for _wi, _tset in enumerate((_future_week_teams_wv or [])[:4]):
                _n = 0
                for _p in _viewer_active:
                    if _wv_pos.get(str(_p)) != "QB":
                        continue
                    _m = _full_players_wv.get(str(_p)) or {}
                    _team = str(_m.get("team")
                                or (players_index.get(str(_p)) or {}).get("team")
                                or "").upper()
                    if _ish_wv(_wv_inj.get(str(_p))):
                        continue
                    if _tset and _team and _team not in _tset:
                        continue  # on bye that week
                    _n += 1
                _wv_avail.append({"week": _wi + 1,
                                  "available_by_pos": {"QB": _n}})
            _qb_covered_wv = bool(_qbc_wv(
                [str(p) for p in _viewer_active], _wv_pos, _wv_inj, _rp_wv,
                weekly_availability=_wv_avail)["covered"])
    except Exception:
        logger.debug("[waiver-candidates] QB coverage check failed", exc_info=True)
        _qb_covered_wv = False

    for c in _shown:
        try:
            sig_cls, sig_label = _waiver_signal(
                c, waiver_breakout, _WAIVER_PRIME_MAX,
                fast_thr=_fast_thr, up_thr=_up_thr,
            )
            bscore = waiver_breakout.get(c["player_id"], 0.0)
            ut = usage_trends.get(c["player_id"]) or {}
            _faab = _faab_for(c)
            _urgency = _schedule_urgency(c.get("schedule_ease_rank"), 32)

            # Lineup-based team improvement (#1) + explicit outcome (#3).
            _le = _lineup_eval_for(c, bscore)
            if _le is not None:
                _outcome = _le.outcome
                _lineup_gain = (round(_le.week_gain, 1)
                                if _le.outcome in ("add", "add_drop") else None)
                _lineup_gain_4wk = (round(_le.horizon_gain, 1)
                                    if _le.outcome in ("add", "add_drop") else None)
                _drop = (_drop_by_id.get(_le.drop_pid) if _le.drop_pid else None)
                if _drop is not None:
                    _drop = {"player_id": _drop["player_id"], "name": _drop["name"],
                             "position": _drop["position"], "value": round(_drop["value"])}
                _replaces = _brief(_le.replaces_pid) if _le.replaces_pid else None
                if (_qb_covered_wv and str(c.get("position") or "").upper() == "QB"
                        and _outcome in ("add", "add_drop")
                        and not (c.get("starting_role")
                                 and (_role_signals.get(str(c["player_id"])) or {}).get("starter_gap"))):
                    # Covered QB room: kill the claim, keep the row.
                    _outcome = "hold"
                    _lineup_gain = None
                    _lineup_gain_4wk = None
                    _drop = None
                    _replaces = None
            else:
                # No identifiable viewer roster -> league-wide guidance, no claim of
                # personalized lineup improvement.
                _outcome = None
                _lineup_gain = None
                _lineup_gain_4wk = None
                _drop = _drop_for(c)
                _replaces = None
            # Weekly projection series (next 3 weeks, None on a bye)
            # for the streaming-plan builder; evaluated rows only.
            _weekly_pts_row = None
            if _le is not None:
                try:
                    _ct_row = str(c.get("team") or "").upper()
                    _weekly_pts_row = []
                    for _wi, _wm in enumerate((_future_week_projs_wv or [])[:3]):
                        _tset = (_future_week_teams_wv[_wi]
                                 if _wi < len(_future_week_teams_wv) else set())
                        if _tset and _ct_row and _ct_row not in _tset:
                            _weekly_pts_row.append(None)
                        else:
                            _weekly_pts_row.append(
                                _week_pts_wv(_wm, str(c["player_id"]))
                                if _wm else None)
                except Exception:
                    _weekly_pts_row = None
            _confidence_inputs = sum([
                c.get("ros_ppg") is not None,
                c.get("usage_delta") is not None,
                c.get("schedule_ease_rank") is not None,
                c.get("age") is not None,
                bool(c.get("team")),
                c.get("value") is not None,
            ])
            _confidence = confidence_from_inputs(_confidence_inputs, 6)
            _market_signal = c.get("market_signal") or {}
            _market_opp = _mi_opp(c.get("market_projection"), c.get("ros_ppg"),
                                  _market_signal.get("confidence"),
                                  c.get("rostered_pct") or 0) if _market_signal else None
            _opp_wv = _opp_map_wv.get(str(c.get("team") or "").upper())
            result.append({
                "player_id": c["player_id"],
                "name": c["name"],
                "position": c["position"],
                "team": c["team"],
                # Target-week opponent from the schedule map above;
                # None (and an empty label) when the team has no game
                # this week, never a stale or borrowed opponent.
                "opponent": _opp_wv[0] if _opp_wv else None,
                "matchup": _opp_wv[1] if _opp_wv else "",
                "value": c["value"],
                "age": c["age"],
                "pos_rank_label": c["pos_rank_label"],
                "rank_change_7d": c["rank_change_7d"],
                "breakout_score": bscore,
                "signal": sig_label,
                "signal_class": sig_cls,
                "composite_score": _safe_pickup_score(c),
                "usage_delta": ut.get("delta"),
                "usage_stat": ut.get("stat"),
                "usage_series": ut.get("series"),
                "injured_ahead": len(c.get("injured_ahead") or []),
                "healthy_ahead": c.get("healthy_ahead"),
                "ros_ppg": round(c["ros_ppg"], 1) if c.get("ros_ppg") is not None else None,
                "roster_need": round((c.get("need_mult") or 1.0) - 1.0, 3),
                "scarcity": round((c.get("scarcity_mult") or 1.0) - 1.0, 3),
                "schedule_ease_rank": c.get("schedule_ease_rank"),
                "schedule_urgency": _urgency,
                # FAAB (#4): percentages (back-compat keys) plus an explicit
                # denominator, dollar amounts when a budget is known, and the mode
                # so the UI can show waiver-priority guidance instead of a bid.
                "faab_low": _faab.get("pct_low"),
                "faab_target": _faab.get("pct_target"),
                "faab_high": _faab.get("pct_high"),
                "faab_rationale": _faab.get("rationale"),
                "faab_mode": _faab.get("mode"),
                "faab_pct_denominator": _faab.get("pct_denominator"),
                "faab_dollars_low": _faab.get("low"),
                "faab_dollars_target": _faab.get("target"),
                "faab_dollars_high": _faab.get("high"),
                "faab_claim_guidance": _faab.get("claim_guidance"),
                "faab_heuristic": _faab.get("heuristic"),
                # Roster-aware outcome (#1/#3).
                "outcome": _outcome,
                # This-week starter hole at the candidate's position
                # (2026-12-08): the viewer has no available player to
                # field there this week.
                "position_hole": bool(
                    _viewer_roster is not None
                    and str(c.get("position") or "").upper()
                    in _hole_positions_wv),
                "weekly_pts": _weekly_pts_row,
                # Shared why-line (2026-12-08): the same phrasing the
                # digest, Next Steps and Front Office use, built by the
                # one builder in utils.waivers.
                "why": _suggestion_why_wv({
                    "position": c.get("position"), "outcome": _outcome,
                    "lineup_gain": _lineup_gain,
                    "starter_gap": 1.0 if (
                        _viewer_roster is not None
                        and str(c.get("position") or "").upper()
                        in _hole_positions_wv) else 0.0,
                    "replaces": _replaces, "drop": _drop,
                    "starting_role": bool(c.get("starting_role")),
                    "role_reason": c.get("role_reason"),
                }),
                "lineup_gain": _lineup_gain,
                "lineup_gain_4wk": _lineup_gain_4wk,
                "replaces": _replaces,
                "drop": _drop,
                "confidence": _confidence,
                "market_projection": c.get("market_projection"),
                "market_opportunity": _market_opp,
                "rostered_pct": c.get("rostered_pct"),
                "adds_48h": _adds_by_id.get(str(c["player_id"])),
                # Freshness (spec §5.2C): drop time + waiver process for
                # the "claim by" chip; both None for ordinary candidates.
                "dropped_at": c.get("dropped_at"),
                "waiver_process": c.get("waiver_process"),
                # Starting-role override (Wave 2 spec §2.3): rows carry
                # the role reason for the chip/why-line.
                "starting_role": bool(c.get("starting_role")),
                "signal_kind": c.get("signal_kind"),
                "role_state": c.get("role_state"),
                "role_reason": c.get("role_reason"),
                # Injury flag: never present an injured player as a clean add.
                # (Redraft already filtered serious designations out above;
                # dynasty keeps them only with this flag.)
                **_injury_fields_wv(c),
                # Unexpected big game (completed week), when this player had one.
                "big_game": (lambda d: {
                    "category": d.get("category"),
                    "surprise": d.get("performance_surprise"),
                    "sustainability": d.get("role_sustainability"),
                    "factors": (d.get("factors") or [])[:2],
                } if d else None)(_big_games.get(c["player_id"])),
            })
        except Exception:
            logger.exception("[waiver-candidates] result row failed for %s", c.get("player_id"))
            continue

    if not position_filter or _viewer_roster is not None:
        # Team-fit ordering (2026-12-08): "Best moves for your team"
        # ranks by what a move does for THIS team, not by the generic
        # pickup score that decided the evaluation pool. Real moves
        # (add / add_drop) first, by lineup gain; stashes next, by
        # score; holds and unevaluable rows last — a covered room's QB
        # stays browsable at the bottom instead of topping the list on
        # projection scale alone. Unpersonalized rows (outcome None)
        # keep score order, which is all "Top available" ever claimed.
        # Personalized POSITION views get the same ordering (2026-12-09):
        # gating this on "no filter" left the TE view ranked by the
        # generic composite, so a trending name (Raridon, +5.2) sat
        # above the best actual fill (Okonkwo, +9.2) and the page's
        # "Top move" verdict named him.
        _tier = {"add": 0, "add_drop": 0, "stash": 1, None: 1,
                 "cannot_evaluate": 2, "hold": 2}

        def _fit_key(r):
            tier = _tier.get(r.get("outcome"), 2)
            # A hole fill outranks a bigger upgrade elsewhere (2026-12-09):
            # with no startable TE, the top suggestion is the TE, even if
            # an RB upgrade is worth more points on paper — the upgrade
            # is optional, the empty slot is not.
            if tier == 0 and r.get("position_hole"):
                tier = -1
            gain = r.get("lineup_gain")
            gain_key = -float(gain) if (tier <= 0 and gain is not None) else 0.0
            return (tier, gain_key,
                    -float(r.get("composite_score") or 0),
                    str(r.get("player_id") or ""))

        result.sort(key=_fit_key)
        if not position_filter:
            result = result[:30]

    _kd_flags = _waiver_uses_k_def(_rp_wv)
    # Product analytics: waiver candidates were viewed.
    from dashboard_services import analytics as _analytics
    _analytics.track_event(
        _analytics.EVENT_WAIVERS_VIEWED,
        account_id=_analytics.account_id_from_session(),
        session_id=_analytics.ensure_anon_session_id(),
        path="/api/waiver-candidates",
        props={"platform": platform, "league_id": league_id, "count": len(result)},
    )
    _payload = {"candidates": result, "total": len(result),
                "faab_enabled": _faab_enabled,
                # True only when at least one row is a real move for
                # this team (2026-12-08): the page shows its honest
                # no-moves state instead of dressing stashes/holds up
                # as Best moves when this is False.
                "has_real_move": any(
                    r.get("outcome") in ("add", "add_drop") for r in result),
                # Drives the "link your team" banner: True only when ?rid=
                # resolved to a real roster in this league.
                "personalized": _viewer_roster is not None,
                # Claim chain + streaming plans (2026-12-08): the real
                # moves ordered as a submittable sequence, and a
                # multi-week plan for any QB/TE hole. Personalized
                # only; both builders are pure over the result rows.
                "claim_chain": (
                    _build_claim_chain_wv(result)
                    if _viewer_roster is not None else []),
                "streaming_plans": (
                    _build_streaming_plan_wv(
                        result, hole_positions=_hole_positions_wv)
                    if _viewer_roster is not None else []),
                "league_uses_k": _kd_flags["k"],
                "league_uses_def": _kd_flags["def"]}
    _waiver_candidates_cache_put(_cand_key, _payload)
    return jsonify(_payload)


def _kdef_roster_position(pid, players_index):
    """Position of a rostered player for the K/DST waiver path.

    Rostered defenses have team-abbr pids (e.g. "KC") that never appear in the
    players index, so fall back to the NFL team list to tag them DEF.
    """
    meta = (players_index or {}).get(str(pid)) or {}
    pos = str(meta.get("pos") or meta.get("position") or "").upper()
    if pos in ("K", "DEF"):
        return pos
    try:
        from utils.utils import NFL_TEAMS as _NFL_TEAMS
        if str(pid).upper() in set(_NFL_TEAMS):
            return "DEF"
    except Exception:
        pass
    return pos


def _week_opponent_map(season, week):
    """{TEAM: (opponent, "vs OPP" / "@ OPP")} for one week, from the
    same schedule source the Lineup Lab uses (iteration 5). A team
    with no game that week is simply absent from the map, so callers
    render no opponent rather than a wrong one. Never raises."""
    out = {}
    try:
        from utils.utils import load_week_schedule
        for g in (load_week_schedule(season, week) or []):
            if not isinstance(g, dict):
                continue
            home = str(g.get("home") or "").upper()
            away = str(g.get("away") or "").upper()
            if home and away:
                out[home] = (away, f"vs {away}")
                out[away] = (home, f"@ {home}")
    except Exception:
        return {}
    return out


def _forward_ppg_map(season, raw_scoring, entries):
    """{pid: forward mean of upcoming weekly projections} for a small pid list.

    Bounded helper for the K/DST waiver path: means the current week's and next
    five weeks' league-scored projections, skipping bye weeks (team not
    scheduled). The skill-position path has its own (heavier) machinery inline
    in api_waiver_candidates. Never raises; unknown pids map to None.
    ``entries`` is a list of (pid, team, pos).
    """
    out = {}
    try:
        from utils.utils import load_week_projection, load_week_schedule
        from utils.fantasy_scoring import weekly_projection_points
        nfl = get_nfl_state() or {}
        proj_season = int(nfl.get("season") or season)
        cur_week = int(nfl.get("week") or nfl.get("display_week") or 1)
        weeks = []
        for w in range(cur_week, cur_week + 6):
            wm = load_week_projection(proj_season, w) or {}
            teams = set()
            for g in (load_week_schedule(proj_season, w) or []):
                if isinstance(g, dict):
                    for side in ("away", "home"):
                        t = str(g.get(side) or "").upper()
                        if t:
                            teams.add(t)
            weeks.append((wm if isinstance(wm, dict) else {}, teams))
        for pid, team, pos in entries or []:
            pid = str(pid)
            team = str(team or "").upper()
            vals = []
            for wm, tset in weeks:
                if tset and team and team not in tset:
                    continue  # bye
                try:
                    p = weekly_projection_points(wm, pid, raw_scoring, pos or "")
                except Exception:
                    p = None
                if p is not None:
                    vals.append(max(0.0, float(p)))
            out[pid] = (sum(vals) / len(vals)) if vals else None
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
    return out


def _kdef_drop_pool(viewer_active, viewer_pos, fwd) -> list:
    """Drop pool for the K/D/ST waiver path: every active player,
    weakest first by forward projection, with a player-id tie-break.

    The tie-break matters (iteration 3, items 3/6): forward
    projections are fetched only for K/DEF players, so skill players
    tie at 0.0 and the old unstable order let whichever 0.0 player
    iterated first become the suggested drop (J.J. McCarthy, for a
    D/ST add). Whether a drop attaches at all is governed by the
    caller's true-capacity check, not by this pool.
    """
    pool = [{"player_id": pid,
             "ppg": (fwd or {}).get(pid) or 0.0,
             "position": (viewer_pos or {}).get(pid, "")}
            for pid in (viewer_active or [])]
    pool.sort(key=lambda d: (d["ppg"], str(d["player_id"])))
    return pool


def _api_waiver_candidates_kdef(position, platform, league_id, season, ctx):
    """K / D/ST waiver ranks, scored by the shared streaming rankers.

    ``position`` is "K" or "DEF". Rows are presented in the same shape as the
    skill-position candidates so the position tabs render one unified list UI:
    composite_score (FAAB scale), signal, FAAB bands, and -- when ?rid= resolves
    to the viewer's roster -- lineup gain, outcome, and a drop suggestion via
    the shared optimal-lineup solver.
    """
    rid = (request.args.get("rid") or "").strip()
    rosters = ctx.get("rosters") or []
    players_index = ctx.get("players_index") or {}
    rp = ctx.get("roster_positions") or []
    raw_scoring = ctx.get("raw_scoring_settings") or {}

    stream = _streaming_targets(ctx, season, players_index=players_index)
    in_season = bool(stream.get("in_season"))
    srows = list(stream.get("defense" if position == "DEF" else "kicker") or [])[:10]
    kd_flags = _waiver_uses_k_def(rp)

    # ── Personalization: the same ?rid= contract as the skill-position path. ──
    viewer_roster = (next((r for r in rosters if str(r.get("roster_id")) == rid), None)
                     if rid else None)
    personalized = viewer_roster is not None

    fx = _waiver_faab_context(ctx)
    faab_remaining = None
    viewer_active: list = []
    viewer_pos: dict = {}
    if viewer_roster:
        _res = {str(p) for p in (viewer_roster.get("reserve") or [])}
        _tax = {str(p) for p in (viewer_roster.get("taxi") or [])}
        viewer_active = [str(p) for p in (viewer_roster.get("players") or [])
                         if str(p) not in _res and str(p) not in _tax]
        if fx["total"] is not None:
            _rs = viewer_roster.get("settings") or {}
            _used = _safe_int(_rs.get("waiver_budget_used"),
                              _safe_int(_rs.get("acquisitionBudgetSpent"), 0))
            faab_remaining = max(0, int(fx["total"]) - int(_used or 0))
        viewer_pos = {pid: _kdef_roster_position(pid, players_index)
                      for pid in viewer_active}

    # Forward projected ppg for candidates + the viewer's whole active
    # roster. Bounded: ~10 candidates and ~20 rostered players x 6
    # weeks. Fetching only the viewer's K/DEF (the old bound) left
    # every skill player tied at 0.0 in the drop pool below, so the
    # suggested drop for a D/ST add was decided by player-id tie-break
    # among zeros -- arbitrary, not position-aware (Dec 24, league
    # 92916: every top D/ST add named the starting TE as the drop).
    _entries = [(str(r.get("player_id")), r.get("team"), position) for r in srows]
    _entries += [(pid, None, viewer_pos.get(pid, ""))
                 for pid in viewer_active]
    fwd = _forward_ppg_map(season, raw_scoring, _entries)

    # True capacity (iteration 3, item 3): Fleaflicker roster_positions
    # carry starters only, so the raw count read this roster as
    # permanently full and every add got a drop attached despite two
    # empty bench slots. Bench capacity comes from the roster itself.
    rp = _effective_roster_positions(viewer_roster, rp)
    _slot_n = len([s for s in (rp or [])
                   if str(s).upper() not in ("IR", "TAXI", "RESERVE", "IR+")])
    roster_full = bool(viewer_active) and _roster_needs_drop(len(viewer_active), _slot_n)

    # Drop pool: every active player ordered by forward projection
    # (K/DEF carry no model value, so projections are the honest
    # comparator), deterministically. See _kdef_drop_pool.
    drop_pool = _kdef_drop_pool(viewer_active, viewer_pos, fwd)

    def _brief_kd(pid):
        pid = str(pid)
        meta = players_index.get(pid, {})
        return {"player_id": pid,
                "name": meta.get("name") or pid,
                "position": viewer_pos.get(pid, "")}

    # Scarce-position starters are never the drop for a K/D/ST add
    # (the add is never a same-position replacement for a QB or TE).
    try:
        _scarce_kd = _scarce_position_starter_ids(
            viewer_active, viewer_pos, [fwd])
    except Exception:
        _scarce_kd = set()

    def _drop_for_kd(cand_ppg, cand_pos):
        if not roster_full or not drop_pool or cand_ppg is None:
            return None
        elig = [d for d in drop_pool if (d["ppg"] or 0.0) < cand_ppg]
        elig = [d for d in elig
                if str(d["player_id"]) not in _scarce_kd]
        if not elig:
            return None  # everyone you'd cut projects better than the add
        pos_count = sum(1 for d in drop_pool if d["position"] == cand_pos)
        same_spare = [d for d in elig
                      if d["position"] == cand_pos and pos_count > 1]
        pick = (same_spare or elig)[0]
        b = _brief_kd(pick["player_id"])
        return {"player_id": b["player_id"], "name": b["name"],
                "position": b["position"], "value": None}

    # Lineup-based team improvement via the shared solver (only when the
    # candidate actually has a projection; team defenses usually don't).
    pts_map = {pid: max(0.0, fwd.get(pid) or 0.0) for pid in viewer_active}
    pos_map = dict(viewer_pos)

    try:
        _adds_by_id = {}
        for row in _sleeper_trending_adds(limit=50) or []:
            _apid = str(row.get("player_id") or "")
            if _apid:
                _adds_by_id[_apid] = int(row.get("count") or 0)
    except Exception:
        _adds_by_id = {}

    from utils.model_confidence import confidence_from_inputs

    result = []
    for r in srows:
        try:
            cid = str(r.get("player_id"))
            cand_ppg = fwd.get(cid)
            score = r.get("stream_score")
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = 75.0

            outcome = None
            gain = None
            gain_4wk = None
            replaces = None
            drop = None
            le = None
            if viewer_active and cand_ppg is not None:
                pm = dict(pts_map)
                pm[cid] = max(0.0, cand_ppg)
                posm = dict(pos_map)
                posm[cid] = position
                try:
                    from utils.waiver_lineup import evaluate_pickup as _eval_pickup
                    _score_map_kd = None
                    _locked_kd = None
                    try:
                        from utils.waivers import (
                            game_locked_starter_pids as _glsp_kd,
                            pool_score_map as _psm_kd)
                        _score_map_kd = _psm_kd(
                            ctx.get("season") or season,
                            ctx.get("current_week") or ctx.get("week"),
                            ctx.get("raw_scoring_settings")
                            or ctx.get("scoring_settings")) or None
                        _teams_kd = {
                            str(_pid): str((_meta or {}).get("team") or "")
                            for _pid, _meta in (players_index or {}).items()}
                        _vroster_kd = next(
                            (r for r in rosters
                             if str(r.get("roster_id")) == rid), None) or {}
                        _locked_kd = _glsp_kd(
                            ctx.get("season") or season,
                            ctx.get("current_week") or ctx.get("week"),
                            _vroster_kd.get("starters") or [],
                            _teams_kd) or None
                    except Exception:
                        _score_map_kd = None
                        _locked_kd = None
                    le = _eval_pickup(
                        cid, position, viewer_active,
                        [{"pts_map": pm, "covered": True}], posm, rp,
                        droppable_pids=[d["player_id"] for d in drop_pool],
                        locked_starter_pids=_locked_kd,
                        week0_score_map=_score_map_kd)
                except Exception:
                    logger.debug("lineup eval failed for %s", cid, exc_info=True)
                    le = None
                if le is not None:
                    outcome = le.outcome
                    if le.outcome in ("add", "add_drop"):
                        gain = round(le.week_gain, 1)
                        gain_4wk = round(le.horizon_gain, 1)
                        replaces = _brief_kd(le.replaces_pid) if le.replaces_pid else None
                        if le.drop_pid:
                            drow = _brief_kd(le.drop_pid)
                            drop = {"player_id": drow["player_id"], "name": drow["name"],
                                    "position": drow["position"], "value": None}
            if drop is None and le is None:
                # No lineup eval ran (unlinked roster, or no projection for the
                # candidate): fall back to the projection-based pairing, which
                # still only suggests a cut when the roster is full.
                drop = _drop_for_kd(cand_ppg, position)
            if not roster_full:
                # Iteration 3, item 3: open bench slots mean the add
                # needs no drop at all, whatever any pairing suggested.
                drop = None

            _early = bool(stream.get("early_grab"))
            _tweek = stream.get("target_week")
            if position == "DEF":
                imp = r.get("opp_implied")
                imp_txt = (f"{imp:.0f} opp implied"
                           if imp is not None else "implied total unavailable")
                signal = f"Weak opposing offense · {imp_txt}"
                if _early:
                    signal = f"Week {_tweek} early grab · " + signal
                sched_txt = f"{r.get('matchup') or ''} · {imp_txt}".strip(" ·")
            else:
                imp = r.get("own_implied")
                imp_txt = (f"{imp:.0f} implied total"
                           if imp is not None else "implied total unavailable")
                signal = f"Strong offense · {imp_txt}"
                if _early:
                    signal = f"Week {_tweek} early grab · " + signal
                sched_txt = f"{r.get('matchup') or ''} · {imp_txt}".strip(" ·")
                # Playoff settle-it (2026-12-10): the shared streaming
                # ranker already re-ranked these rows by summed playoff
                # projection and stamped the totals; the label says so
                # instead of dressing the pick up as a one-week stream.
                _po_total = r.get("playoff_proj_total")
                if _po_total is not None:
                    _wks = r.get("playoff_weeks") or []
                    _wk_txt = (f"Weeks {_wks[0]}-{_wks[-1]}"
                               if len(_wks) > 1 else
                               (f"Week {_wks[0]}" if _wks else "Playoffs"))
                    if r.get("settle_pick"):
                        signal = (f"Settle-it pick · {_po_total:.1f} pts "
                                  f"{_wk_txt}")
                    else:
                        signal = f"{_po_total:.1f} pts {_wk_txt}"
                    sched_txt = (f"{r.get('matchup') or ''} · "
                                 f"{_po_total:.1f} pts {_wk_txt}").strip(" ·")

            _faab = _faab_recommendation(
                score, budget_total=fx["total"], budget_remaining=faab_remaining,
                waiver_type=fx["waiver_type"], season_phase=fx["phase"],
                need_mult=1.0)
            _conf = confidence_from_inputs(sum([
                imp is not None,
                bool(r.get("team")),
                cand_ppg is not None,
            ]), 3)
            result.append({
                "player_id": cid,
                "name": r.get("name") or cid,
                "position": position,
                "team": r.get("team") or "",
                "matchup": r.get("matchup") or "",
                "value": None,
                "age": None,
                "pos_rank_label": "",
                "rank_change_7d": None,
                "breakout_score": 0.0,
                "signal": signal,
                "signal_class": "stream",
                "composite_score": score,
                "usage_delta": None,
                "usage_stat": None,
                "usage_series": None,
                "injured_ahead": 0,
                "healthy_ahead": None,
                "vacated": [],
                "ros_ppg": round(cand_ppg, 1) if cand_ppg is not None else None,
                "roster_need": 0.0,
                "scarcity": 0.0,
                "schedule_ease_rank": None,
                "schedule_urgency": sched_txt or None,
                "faab_low": _faab.get("pct_low"),
                "faab_target": _faab.get("pct_target"),
                "faab_high": _faab.get("pct_high"),
                "faab_rationale": _faab.get("rationale"),
                "faab_mode": _faab.get("mode"),
                "faab_pct_denominator": _faab.get("pct_denominator"),
                "faab_dollars_low": _faab.get("low"),
                "faab_dollars_target": _faab.get("target"),
                "faab_dollars_high": _faab.get("high"),
                "faab_claim_guidance": _faab.get("claim_guidance"),
                "faab_heuristic": _faab.get("heuristic"),
                "outcome": outcome,
                "lineup_gain": gain,
                "lineup_gain_4wk": gain_4wk,
                "replaces": replaces,
                "drop": drop,
                "confidence": _conf,
                "market_projection": None,
                "market_opportunity": None,
                "rostered_pct": None,
                "adds_48h": _adds_by_id.get(cid),
                "big_game": None,
                "opp_implied": r.get("opp_implied"),
                "own_implied": r.get("own_implied"),
                "playoff_proj_total": r.get("playoff_proj_total"),
                "playoff_weeks": r.get("playoff_weeks"),
                "settle_pick": bool(r.get("settle_pick")),
                "target_week": r.get("target_week"),
                "early_grab": bool(r.get("early_grab")),
            })
        except Exception:
            logger.exception("[waiver-candidates] K/DEF row failed for %s",
                             (r or {}).get("player_id"))
            continue

    return jsonify({"candidates": result, "total": len(result),
                    "faab_enabled": fx["enabled"],
                    "personalized": personalized,
                    "position": position,
                    "in_season": in_season,
                    "early_grab": bool(stream.get("early_grab")),
                    "target_week": stream.get("target_week"),
                    "league_uses_k": kd_flags["k"],
                    "league_uses_def": kd_flags["def"]})


@waiver_bp.route("/api/waiver-big-games")
def api_waiver_big_games():
    """"Unexpected performances available in your league" (#6/#7).

    Reads the shared, pre-computed big-game discoveries (populated by scheduled
    ingestion — never detected on the request path) and filters them to players
    the viewer's league can still add. Keeps the shared performance/role fields
    from the detector and layers only availability on top. Best-effort: returns
    an empty list rather than erroring when discoveries haven't been ingested.
    """
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    league_id = (request.args.get("league_id") or "").strip()
    season = int(request.args.get("season") or datetime.now().year)
    if not league_id:
        return jsonify({"discoveries": [], "week": None})

    try:
        _nfl = get_nfl_state() or {}
        _dseason = int(_nfl.get("season") or season)
        # The most recently completed week (last week's games) is what "available
        # this week" is about; fall back to the display week.
        _week = _safe_int(request.args.get("week"),
                          _safe_int(_nfl.get("week"), _safe_int(_nfl.get("display_week"), 1)))
        _week = max(1, int(_week) - 1) if not request.args.get("week") else int(_week)
    except Exception:
        _dseason, _week = season, 1

    try:
        from dashboard_services.waiver_discoveries import get_week_discoveries
        discoveries = get_week_discoveries(_dseason, _week)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
        discoveries = []

    try:
        ctx = get_league_ctx_from_cache(platform, league_id, season)
    except Exception as exc:
        logger.warning("[waiver-big-games] ownership lookup failed for %s:%s", platform, league_id, exc_info=True)
        return jsonify({
            "discoveries": [], "week": _week, "season": _dseason,
            "availability": "unavailable", "retryable": True,
            "message": "Player availability could not be verified. Retry to check league rosters.",
        }), 503
    rosters = ctx.get("rosters")
    # An absent/empty/non-roster payload is not proof that every player is a
    # free agent. Provider adapters normalize player IDs before they reach this
    # context, so ownership comparisons below remain canonical per platform.
    if not isinstance(rosters, list) or not rosters or any(
        not isinstance(r, dict) or "players" not in r for r in rosters
    ):
        return jsonify({
            "discoveries": [], "week": _week, "season": _dseason,
            "availability": "unavailable", "retryable": True,
            "message": "League rosters are incomplete, so pickup availability cannot be confirmed.",
        }), 503
    if ctx.get("_cache_stale"):
        return jsonify({
            "discoveries": [], "week": _week, "season": _dseason,
            "availability": "stale", "stale": True, "retryable": True,
            "message": "Last-known rosters are stale; refresh before treating players as available.",
        }), 503
    # Owned = active + reserve + taxi, so a stashed player never shows as
    # "available" (provider identity: ids are the league's own player ids).
    rostered_ids = set()
    for r in rosters:
        for key in ("players", "reserve", "taxi"):
            for pid in (r.get(key) or []):
                if pid is not None:
                    rostered_ids.add(str(pid))

    players_index = ctx.get("players_index") or get_players_index_global() or {}
    _mvt = _waiver_value_index()
    roster_positions = ctx.get("roster_positions") or []
    superflex = any(_canonicalize_slot(slot) == "SUPER_FLEX" for slot in roster_positions)
    qb_need = False
    try:
        required_qbs = _starter_need_counts(roster_positions).get("QB", 1)
        viewer = get_viewer_session_for_league(ctx.get("users") or [], ctx.get("rosters") or []) or {}
        viewer_id = str(viewer.get("viewer_roster_id") or "")
        viewer_roster = next((r for r in (ctx.get("rosters") or [])
                              if str(r.get("roster_id")) == viewer_id), None)
        if viewer_roster:
            qb_count = sum(1 for player_id in (viewer_roster.get("players") or [])
                           if str((players_index.get(str(player_id)) or {}).get("pos") or
                                  (players_index.get(str(player_id)) or {}).get("position") or "").upper() == "QB")
            qb_need = qb_count < required_qbs
    except Exception:
        logger.debug("could not resolve viewer QB need", exc_info=True)
    try:
        value_key, fallback_key = _waiver_value_keys(ctx)
    except Exception:
        value_key, fallback_key = "value", "value"

    # Full players feed for injury flags (the reduced players_index cache lacks
    # injury_status). Fail open: no flags rather than no discoveries.
    _bg_full = {}
    try:
        _bg_full = get_players_global() or {}
    except Exception:
        _bg_full = {}

    out = []
    for d in discoveries:
        pid = str(d.get("player_id") or "")
        if not pid or pid in rostered_ids:
            continue  # already owned in this league
        meta = players_index.get(pid) or {}
        row = _mvt.get(pid) or {}
        if not meta and not row:
            continue  # can't resolve identity -> skip rather than show "Player 123"
        d = dict(d)
        d["name"] = row.get("name") or meta.get("name") or f"Player {pid}"
        d["position"] = str(row.get("position") or meta.get("pos") or "").upper()
        d["team"] = (row.get("team") or meta.get("team") or "").upper()
        d["value"] = float(row.get(value_key) or row.get(fallback_key) or row.get("value") or 0)
        # We know it's unrostered in this league; true "claimable now" (waiver vs
        # FA) needs provider transaction data we don't confirm here.
        d["availability"] = "unrostered"
        # Injury flag so a hurt breakout never reads as a clean pickup.
        _bg_fmeta = _bg_full.get(pid) or {}
        _bg_inj = _bg_fmeta.get("injury_status") or meta.get("injury_status") or ""
        _bg_body = _bg_fmeta.get("injury_body_part") or meta.get("injury_body_part") or ""
        d["injury_status"] = _bg_inj or None
        d["injury_note"] = _waiver_injury_note(_bg_inj, _bg_body)
        out.append(d)

    out = curate_big_game_discoveries(out, superflex=superflex, qb_need=qb_need)
    return jsonify({"discoveries": out, "week": _week, "season": _dseason,
                    "availability": "verified", "stale": bool(ctx.get("_cache_stale"))})


_TRENDING_ADDS_CACHE: dict = {}
_TRENDING_ADDS_TTL = 1800  # 30 min; a league-wide signal shared by all viewers


def _sleeper_trending_adds(limit: int = 25, lookback_hours: int = 48) -> list:
    """Sleeper's league-wide most-added players (add count over a lookback
    window). Cached 30 min; this is a global signal, not per-league, so every
    viewer shares one fetch. The cache holds a single 50-player snapshot per
    lookback window and callers slice it, so every surface sees numbers from
    the same fetch instead of snapshots taken minutes apart. Best-effort: any
    failure returns []."""
    key = lookback_hours
    hit = _TRENDING_ADDS_CACHE.get(key)
    if hit and (time.time() - hit[0]) < _TRENDING_ADDS_TTL:
        return hit[1][:limit]
    try:
        from dashboard_services.api import fetch_json
        data = fetch_json(
            f"/players/nfl/trending/add?lookback_hours={lookback_hours}&limit=50"
        )
        result = data if isinstance(data, list) else []
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
        result = []
    if result:
        _TRENDING_ADDS_CACHE[key] = (time.time(), result)
    return result[:limit]


@waiver_bp.route("/api/trending-adds")
def api_trending_adds():
    """Trending waiver adds across all Sleeper leagues, filtered to players the
    viewer's league can still add (not already rostered), with our value + pos
    rank joined on. Feeds the 'Trending across leagues' strip on Waivers."""
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    league_id = (request.args.get("league_id") or "").strip()
    season = int(request.args.get("season") or datetime.now().year)
    if not league_id:
        return jsonify({"trending": []})

    # Trending is a Sleeper signal; other platforms just get an empty strip.
    if platform != "sleeper":
        return jsonify({"trending": []})

    trend = _sleeper_trending_adds()
    if not trend:
        return jsonify({"trending": []})

    try:
        ctx = get_league_ctx_from_cache(platform, league_id, season)
    except Exception:
        ctx = {}
    rostered_ids = {
        str(pid)
        for r in (ctx.get("rosters") or [])
        for pid in (r.get("players") or [])
    }
    players_index = ctx.get("players_index") or get_players_index_global() or {}
    _mvt = _waiver_value_index()
    _tr_vf, _tr_vfb = _waiver_value_keys(ctx) if ctx else ("value", "value")
    _tr_rk = _waiver_rank_label_key(ctx) if ctx else "pos_rank_label"

    # Full players feed for injury flags: the reduced players_index cache lacks
    # injury_status, and a trending add must never render as a clean pickup
    # when the player is hurt. Fail open (no flags) rather than 500ing.
    _tr_full = {}
    try:
        _tr_full = get_players_global() or {}
    except Exception:
        _tr_full = {}

    out = []
    for row in trend:
        pid = str(row.get("player_id") or "")
        if not pid or pid in rostered_ids:
            continue  # can't add what you already own
        meta = players_index.get(pid) or {}
        val_row = _mvt.get(pid) or {}
        # Skip players we can't resolve in our index anywhere (neither the league
        # players index nor the value table). These render as a nameless
        # "Player 12345" card, which is noise -- drop them entirely.
        if not meta and not val_row:
            continue
        pos = str(val_row.get("position") or meta.get("pos") or "").upper()
        # Drop retired / no-NFL-team players (#4): a return/signing rumor spikes
        # add counts for players with no team, and they aren't actually claimable
        # skill contributors. D/ST is team-based, so it's exempt from this check.
        _tm = str(val_row.get("team") or meta.get("team") or "").strip().upper()
        if pos != "DEF" and _tm in ("", "FA", "FREE AGENT", "NONE", "RET"):
            continue
        if pos == "DEF":
            name = f"{(meta.get('team') or pid)} D/ST"
        else:
            name = val_row.get("name") or meta.get("name") or f"Player {pid}"
        _tr_fmeta = _tr_full.get(pid) or {}
        _tr_inj = _tr_fmeta.get("injury_status") or meta.get("injury_status") or ""
        _tr_body = _tr_fmeta.get("injury_body_part") or meta.get("injury_body_part") or ""
        out.append({
            "player_id": pid,
            "name": name,
            "position": pos,
            "team": (val_row.get("team") or meta.get("team") or "").upper(),
            "value": round(float(val_row.get(_tr_vf) or val_row.get(_tr_vfb) or val_row.get("value") or 0)),
            "pos_rank_label": val_row.get(_tr_rk) or val_row.get("pos_rank_label") or "",
            "adds": int(row.get("count") or 0),
            # Injury flag so a hurt trending player never reads as a clean add.
            "injury_status": _tr_inj or None,
            "injury_note": _waiver_injury_note(_tr_inj, _tr_body),
        })
        if len(out) >= 12:
            break
    return jsonify({"trending": out})


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/waiver_prefs_bp.py: Per-user, per-league waiver preferences — currently the "Do not drop" list.
# ────────────────────────────────────────────────────────────────────────────

_TABLE_READY = False


def _init_table():
    global _TABLE_READY
    if _TABLE_READY:
        return
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS waiver_do_not_drop (
                    scope_key   TEXT PRIMARY KEY,
                    pids        JSONB NOT NULL DEFAULT '[]'::jsonb,
                    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.commit()
        _TABLE_READY = True
    except Exception as exc:
        logger.warning("[waiver-prefs] table init failed: %s", exc)


def _scope_key(account_id, platform: str, league_id: str) -> "str | None":
    if account_id in (None, ""):
        return None
    return f"acct:{str(account_id).strip()}:{platform}:{league_id}"


def _load(scope_key: str) -> list:
    from dashboard_services.db import get_conn
    with get_conn() as conn:
        row = conn.execute(
            "SELECT pids FROM waiver_do_not_drop WHERE scope_key = %s",
            (scope_key,),
        ).fetchone()
    if not row:
        return []
    pids = row["pids"] if isinstance(row, dict) else row[0]
    if isinstance(pids, str):
        try:
            pids = json.loads(pids)
        except Exception:
            return []
    return [str(p) for p in pids] if isinstance(pids, list) else []


def _save(scope_key: str, pids: list) -> list:
    from dashboard_services.db import get_conn
    # De-dupe, keep insertion order, cap so a runaway client can't bloat the row.
    seen, clean = set(), []
    for p in pids:
        p = str(p)
        if p and p not in seen:
            seen.add(p)
            clean.append(p)
        if len(clean) >= 200:
            break
    payload = json.dumps(clean)
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO waiver_do_not_drop (scope_key, pids, updated_at)
            VALUES (%s, %s::jsonb, NOW())
            ON CONFLICT (scope_key) DO UPDATE
              SET pids = EXCLUDED.pids, updated_at = NOW()
            """,
            (scope_key, payload),
        )
        conn.commit()
    return clean


def load_do_not_drop(account_id, platform: str, league_id: str) -> set:
    """Set of protected player ids for this account + league. Best-effort: any
    failure (guest, no table yet, DB down) returns an empty set so the caller
    degrades to unprotected rather than erroring."""
    try:
        key = _scope_key(account_id, str(platform or "sleeper"), str(league_id or ""))
        if not key:
            return set()
        _init_table()
        return set(_load(key))
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
        return set()


