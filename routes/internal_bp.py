"""Internal APIs: admin ops, analytics, and the UI audit hub.

Extracted from app.py to shrink the monolith (admin_api_bp + analytics_bp +
ui_audit_bp merged)."""
from __future__ import annotations
import hmac
import logging
import os
import threading
from datetime import (
    datetime,
    timezone,
)
from flask import (
    Blueprint,
    Response,
    jsonify,
    redirect,
    request,
    session,
    url_for,
)
from extensions import limiter


def _dashboard_cache():
    # Lazy import: this module is imported by app.py during app creation,
    # so a module-level `from app import` would be circular.
    from app import DASHBOARD_CACHE

    return DASHBOARD_CACHE


import html
import json
from dashboard_services.admin_auth import ADMIN_SESSION_KEY, _configured_password, is_admin, mark_admin_session
from dashboard_services.pages.admin_portal import THEME_BOOT_SCRIPT

logger = logging.getLogger(__name__)

internal_bp = Blueprint("internal", __name__)


# ── Lazy shims to app.py internals (resolved at request time) ──
def _cache_key(*a, **k):
    from app import _cache_key as _fn
    return _fn(*a, **k)

def _page_html_tmp_path(*a, **k):
    from app import _page_html_tmp_path as _fn
    return _fn(*a, **k)

def _touch_value_cache_bust(*a, **k):
    from app import _touch_value_cache_bust as _fn
    return _fn(*a, **k)

def _touch_league_bust(*a, **k):
    from app import _touch_league_bust as _fn
    return _fn(*a, **k)

def _league_ctx_cache_valid(*a, **k):
    from app import _league_ctx_cache_valid as _fn
    return _fn(*a, **k)

def _warm_league_ctx_async(*a, **k):
    from app import _warm_league_ctx_async as _fn
    return _fn(*a, **k)

def _league_cache_ts_ms(*a, **k):
    from app import _league_cache_ts_ms as _fn
    return _fn(*a, **k)

def _nonfinal_matchup_weeks(*a, **k):
    from app import _nonfinal_matchup_weeks as _fn
    return _fn(*a, **k)

def _league_freshness_snapshot(*a, **k):
    from app import _league_freshness_snapshot as _fn
    return _fn(*a, **k)

def _live_context(*a, **k):
    from app import _live_context as _fn
    return _fn(*a, **k)

def _revalidate_league_sections(*a, **k):
    from app import _revalidate_league_sections as _fn
    return _fn(*a, **k)

def get_league_ctx_from_cache(*a, **k):
    from app import get_league_ctx_from_cache as _fn
    return _fn(*a, **k)

def _build_start_sit_pool_export(*a, **k):
    from app import build_start_sit_pool_export as _fn
    return _fn(*a, **k)

def _get_nfl_state(*a, **k):
    from app import get_nfl_state as _fn
    return _fn(*a, **k)


# In-memory model value cache (also bust across gunicorn workers via the shared
# marker in _touch_value_cache_bust). Initialized here so readers like
# /api/debug-values never hit a NameError on a fresh worker before the first
# flush; previously these names only came into existence via `global` the first
# time /api/flush-value-cache ran.
_MODEL_VALUE_CACHE = None
_MODEL_VALUE_CACHE_TS = 0


@internal_bp.route("/api/prewarm-league")
@limiter.limit("60 per minute")
def api_prewarm_league():
    """Warm a league's context cache so a later switch to it renders without the
    cold Sleeper fetch (build_league_context is the dominant switch latency).

    The league switcher calls this in the background for the viewer's other
    leagues after a page loads. It only builds the shared context that any page
    render for that league would build anyway -- no per-viewer data is returned
    (just ok/cached), so it's safe to call speculatively. Returns immediately
    when the context is already warm.

    ESPN is intentionally skipped: a full context prewarm fetches weekly box
    scores and contended with the live page / player modal. Switch navigates
    to ESPN immediately (no refresh-league wait) and reuses any warm context;
    roster-freshness polling expires it if rosters changed.
    """
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    league_id = (request.args.get("league_id") or "").strip()
    try:
        season = int(request.args.get("season") or datetime.now().year)
    except (TypeError, ValueError):
        season = datetime.now().year
    if not league_id:
        return jsonify({"ok": False, "error": "league_id required"}), 400
    if platform == "espn":
        return jsonify({"ok": True, "skipped": True, "reason": "espn"})

    key = _cache_key(platform, season, league_id)
    entry = _dashboard_cache().get(key)
    if _league_ctx_cache_valid(entry, platform, season, league_id):
        return jsonify({"ok": True, "cached": True})
    try:
        get_league_ctx_from_cache(platform, league_id, season)
    except Exception:
        logger.debug("prewarm-league failed", exc_info=True)
        return jsonify({"ok": False}), 200
    return jsonify({"ok": True, "cached": False})


def _refresh_league_authorized(
    *,
    platform: str,
    season: int,
    league_id: str,
    provided_secret: str,
    last_league_id: str,
    member_id,
    account_id,
) -> bool:
    """Pure auth decision for /api/refresh-league (session values passed in).

    Order: CRON_SECRET ops bypass, then "currently viewing this league", then
    verified league membership via the session's platform identity, then via
    the Google account: the league itself linked to the account, or a linked
    platform identity that is a verified member. (The session only carries a
    Sleeper identity after the explicit username flow, so Google-signed-in
    callers would otherwise be rejected despite the league being theirs.)
    """
    secret = os.environ.get("CRON_SECRET", "")
    if secret and provided_secret and hmac.compare_digest(provided_secret, secret):
        return True
    if str(last_league_id or "") == str(league_id):
        return True
    from dashboard_services.subscriptions import viewer_is_league_member

    if member_id and viewer_is_league_member(member_id, league_id, platform, season):
        return True
    if account_id:
        try:
            from dashboard_services.accounts import (
                list_account_platform_ids,
                list_user_leagues,
            )

            plat = (platform or "").strip().lower()
            # The league itself linked to this Google account.
            try:
                season_i = int(season) if season not in (None, "") else None
            except (TypeError, ValueError):
                season_i = None
            for lg in list_user_leagues(int(account_id)):
                if str(lg.get("platform") or "").lower() != plat:
                    continue
                if str(lg.get("league_id")) != str(league_id):
                    continue
                lg_season = lg.get("season")
                if season_i is None or lg_season in (None, "") or int(lg_season) == season_i:
                    return True
            # A linked platform identity that is a verified member (Sleeper).
            if plat == "sleeper":
                for pid in list_account_platform_ids(int(account_id), "sleeper"):
                    if viewer_is_league_member(pid, league_id, platform, season):
                        return True
        except Exception:
            logger.warning(
                "[refresh-league] account identity fallback failed", exc_info=True
            )
    return False


@internal_bp.route("/api/refresh-league", methods=["POST"])
@limiter.limit("10 per minute")
def api_refresh_league():
    """Force-expire a league context so the next request rebuilds it from source.

    Allowed when:
      - the request includes a valid ``CRON_SECRET`` (ops / automation), or
      - the caller is currently viewing this league (``last_league_id`` match), or
      - the caller is a verified member of the league, or
      - the caller's Google account has this league linked, or a linked
        platform identity that is a verified member (Sleeper).
    """
    payload = request.get_json(silent=True) or {}
    platform = (payload.get("platform") or "sleeper").strip().lower()
    league_id = (payload.get("league_id") or "").strip()
    try:
        season = int(payload.get("season") or datetime.now().year)
    except (TypeError, ValueError):
        season = datetime.now().year
    if not league_id:
        return jsonify({"error": "league_id required"}), 400

    if not _refresh_league_authorized(
        platform=platform,
        season=season,
        league_id=league_id,
        provided_secret=str(payload.get("secret") or ""),
        last_league_id=str(session.get("last_league_id") or ""),
        member_id=session.get("viewer_user_id") or session.get("viewer_username"),
        account_id=session.get("account_id"),
    ):
        return jsonify({"error": "forbidden"}), 403

    key = _cache_key(platform, season, league_id)
    _dc = _dashboard_cache()
    if key in _dc:
        # Mark for forced rebuild WITHOUT zeroing ts: the stale-fallback in
        # get_league_ctx_from_cache needs the old ts to serve last-known-good
        # data if the rebuild fails. Zeroing ts made time.time() - 0 exceed
        # the stale window, turning rebuild failures into HTTP 500s.
        _dc[key]["force_refresh"] = True
        _dc[key]["page_html"] = {}  # clear rendered HTML so pages re-render fresh
    # Sibling gunicorn workers keep their own DASHBOARD_CACHE; bump a shared
    # marker so their next read rebuilds too (otherwise Refresh only expires
    # the worker that handled the POST).
    try:
        _touch_league_bust(platform, season, league_id)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
    # Clear this worker's provider payloads immediately. Sibling workers do the
    # same just before rebuilding when they observe the shared bust marker.
    # Phase 1: matchup payloads are evicted only for the weeks the rebuild
    # will re-fetch, per the cached ctx's finalized-week watermark (no
    # cached ctx / no watermark = evict every week, as before).
    _cached_ctx = (_dc.get(key) or {}).get("ctx") if key in _dc else None
    _refetch_weeks = _nonfinal_matchup_weeks(_cached_ctx)
    if platform == "sleeper":
        try:
            from utils.utils import clear_league_provider_cache_for_league
            clear_league_provider_cache_for_league(
                league_id, matchup_weeks=_refetch_weeks)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    # Also remove /tmp files so other gunicorn workers don't serve stale HTML
    for page in ("dashboard", "activity", "teams", "graphs", "standings", "weekly"):
        try:
            path = _page_html_tmp_path(platform, season, league_id, page)
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    # Drop the archetype engine's memoized sim state + suggestion results for this
    # league, so strategy suggestions reflect the roster immediately after a refresh
    # instead of serving a cached result for the length of its TTL.
    try:
        from dashboard_services.archetype_engine import invalidate_league_caches
        invalidate_league_caches(platform, league_id, season)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
    # ESPN: drop process-cached League / globals for THIS league only so
    # post-draft rosters aren't stuck on empty pre-draft shells -- without
    # wiping every other ESPN room on the worker (player modal / live page).
    if platform == "espn":
        try:
            from dashboard_services.providers.espn_api import clear_espn_league_caches
            clear_espn_league_caches(league_id, season, weeks=_refetch_weeks)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    # Yahoo: drop this worker's cached API payloads for THIS league only.
    # _yahoo_get serves every payload from its per-process cache for up
    # to 300s and nothing evicted it, so Refresh Data could rebuild the
    # context around up-to-5-minute-old Yahoo data.
    if platform == "yahoo":
        try:
            from dashboard_services.providers.yahoo_api import clear_yahoo_league_caches
            clear_yahoo_league_caches(league_id)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    # Fleaflicker: same story, worse TTLs -- standings ride a 1800s
    # payload cache, so a refresh could serve 30-minute-old standings.
    if platform == "fleaflicker":
        try:
            from dashboard_services.providers.fleaflicker_api import (
                clear_fleaflicker_league_caches,
            )
            clear_fleaflicker_league_caches(league_id, season)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    # MFL: same story, worse TTLs -- league / standings ride an 1800s
    # payload cache and draft results 3600s, so a refresh could serve
    # up-to-an-hour-old MFL data.
    if platform == "mfl":
        try:
            from dashboard_services.providers.mfl_api import (
                clear_mfl_league_caches,
            )
            clear_mfl_league_caches(league_id, season)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    # Draft grades are peer-relative to this league. Drop cached grade payloads
    # so a switch into this room rebuilds Value/Starters against its teams.
    try:
        from app import _DRAFT_GRADES_CACHE
        for _k in list(_DRAFT_GRADES_CACHE):
            if (
                isinstance(_k, tuple) and len(_k) >= 3
                and str(_k[0]) == str(platform) and str(_k[1]) == str(league_id)
            ):
                _DRAFT_GRADES_CACHE.pop(_k, None)
    except Exception:
        logger.debug("suppressed exception", exc_info=True)
    # Kick the rebuild NOW instead of leaving it to the client's next
    # document fetch (2026-12-08: the first load after the 15-minute
    # auto-refresh window failed / never finished because expire only
    # marked force_refresh, and the client's ~22s stale-retry loop gave
    # up while the cold rebuild it was waiting on had not even started
    # until a document fetch won the build locks). The warm is the
    # existing deduplicated path: _LEAGUE_WARM_INFLIGHT plus the
    # cross-worker single-flight lock inside get_league_ctx_from_cache
    # mean exactly one build per league runs while one is in flight, on
    # this worker or a sibling. revalidate=True makes the warm force a
    # real rebuild rather than being answered by the live-window SWR
    # branch. Fail-soft: the expire itself already succeeded, and the
    # client's probe/document loop remains as the fallback.
    building = False
    try:
        # Honest building: the warm now reports whether a build is
        # actually in flight (kicked here or already running). It used
        # to report True whenever the call merely didn't raise, even
        # when the kick was dropped because the aggregate heavy slots
        # were full -- the client then polled the freshness probe for
        # a build that did not exist until its budget ran out. With
        # building=False the client skips the probe and goes straight
        # to its document path, whose fetch can win the build locks
        # itself.
        building = bool(
            _warm_league_ctx_async(platform, league_id, season, revalidate=True)
        )
    except Exception:
        logger.debug("[refresh-league] warm kick failed", exc_info=True)
    return jsonify({"ok": True, "building": building})


@internal_bp.route("/api/revalidate-league", methods=["POST"])
@limiter.limit("30 per minute")
def api_revalidate_league():
    """Section-only revalidation for the auto (on-open) refresh pass.

    Unlike /api/refresh-league (manual Refresh Data), this NEVER
    force-expires the league context: no ``force_refresh`` marker, no
    shared bust, no provider-cache or page_html clear, and no
    synchronous build. It reports which sections Phase 2 considers due
    and kicks those due sections in the background through
    ``get_league_ctx_from_cache(allow_build=False)`` while the cached
    context keeps serving, so an on-open pass settles in seconds
    instead of waiting on a full 7-28s rebuild. Same authorization as
    /api/refresh-league.
    """
    payload = request.get_json(silent=True) or {}
    platform = (payload.get("platform") or "sleeper").strip().lower()
    league_id = (payload.get("league_id") or "").strip()
    try:
        season = int(payload.get("season") or datetime.now().year)
    except (TypeError, ValueError):
        season = datetime.now().year
    if not league_id:
        return jsonify({"error": "league_id required"}), 400

    if not _refresh_league_authorized(
        platform=platform,
        season=season,
        league_id=league_id,
        provided_secret=str(payload.get("secret") or ""),
        last_league_id=str(session.get("last_league_id") or ""),
        member_id=session.get("viewer_user_id") or session.get("viewer_username"),
        account_id=session.get("account_id"),
    ):
        return jsonify({"error": "forbidden"}), 403

    result = {"due": [], "cache_ts": 0, "sections": {}, "has_ctx": False}
    try:
        result = _revalidate_league_sections(platform, league_id, season) or result
    except Exception:
        logger.debug("[revalidate-league] helper failed", exc_info=True)
    return jsonify({
        "ok": True,
        "due": list(result.get("due") or []),
        "cache_ts": int(result.get("cache_ts") or 0),
        "sections": result.get("sections") or {},
        "has_ctx": bool(result.get("has_ctx")),
    })


@internal_bp.route("/api/league-freshness", methods=["GET"])
@limiter.limit("120 per minute")
def api_league_freshness():
    """Cache-only freshness probe for the auto-refresh wait loop.

    Returns the league snapshot's last successful build time (ms, from
    _league_cache_ts_ms -- a bare DASHBOARD_CACHE read, allow_build=False
    in effect: this endpoint never builds a context, renders a page, or
    touches a provider). The client polls it after an expire while the
    kicked warm rebuilds, and fetches the full document exactly once
    when cache_ts passes the timestamp it started from, instead of
    re-fetching (and re-rendering) the whole document on every retry.
    ``building`` is True while a refresh is still unsatisfied on ANY
    worker (local force_refresh marker, or the shared bust marker is
    newer than the last completed build in the shared generation
    marker). Same authorization as /api/refresh-league.
    """
    platform = (request.args.get("platform") or "sleeper").strip().lower()
    league_id = (request.args.get("league_id") or "").strip()
    try:
        season = int(request.args.get("season") or datetime.now().year)
    except (TypeError, ValueError):
        season = datetime.now().year
    # Home has no league, so it can only ask the games-only question:
    # ``live_only=1`` answers just the (public, schedule-derived) live
    # boolean and needs no league authorization. The league probe below
    # is unchanged unless the caller passes ``live=1``.
    if (request.args.get("live_only") or "").strip() in ("1", "true", "yes"):
        live = False
        try:
            live = bool(_live_context(include_draft=False))
        except Exception:
            live = False
        return jsonify({"ok": True, "live_context": live})
    if not league_id:
        return jsonify({"error": "league_id required"}), 400

    if not _refresh_league_authorized(
        platform=platform,
        season=season,
        league_id=league_id,
        provided_secret=str(request.args.get("secret") or ""),
        last_league_id=str(session.get("last_league_id") or ""),
        member_id=session.get("viewer_user_id") or session.get("viewer_username"),
        account_id=session.get("account_id"),
    ):
        return jsonify({"error": "forbidden"}), 403

    # Cross-worker truth, not just this worker's entry: the snapshot
    # takes the newest of this worker's cache ts and the shared
    # single-flight generation marker's last-successful-build time
    # (written by every worker), and derives ``building`` from the
    # local force_refresh marker OR a shared bust newer than the last
    # completed build. A recycled/sibling worker therefore answers the
    # same ts a build anywhere produced, instead of ts=0 while the
    # build it is waiting on lands elsewhere.
    snap = {"ts_ms": 0, "building": False, "generation": 0}
    try:
        snap = _league_freshness_snapshot(platform, season, league_id) or snap
    except Exception:
        logger.debug("[league-freshness] snapshot read failed", exc_info=True)
    # Live context is opt-in (``live=1``): only the app-open gate probe
    # asks, so the wait-loop polls that share this endpoint never pay
    # for it. Server-side it is cached-source only and memoized (see
    # app._live_context); any failure answers False, which leaves the
    # client's 15-minute gate exactly as it was.
    live_context = False
    if (request.args.get("live") or "").strip() in ("1", "true", "yes"):
        try:
            live_context = bool(_live_context(platform, season, league_id))
        except Exception:
            live_context = False
    return jsonify({
        "ok": True,
        "cache_ts": int(snap.get("ts_ms") or 0),
        "building": bool(snap.get("building")),
        "live_context": live_context,
        "generation": int(snap.get("generation") or 0),
        # Phase 2: per-section build stamps (ms since epoch) when this
        # worker holds the entry. Additive only -- the auto-refresh
        # probe's cache_ts/building logic is unchanged, so no client
        # change is required to consume it.
        "sections": snap.get("sections") or {},
    })


@internal_bp.route("/api/flush-value-cache", methods=["POST"])
@limiter.limit("10 per minute")
def api_flush_value_cache():
    """
    Clear the in-memory model value cache so the next request fetches fresh data
    from the DB. Useful right after a cron run without restarting the app.

    Caller must pass the correct CRON_SECRET (same env var used by the cron job).
    """
    secret = os.environ.get("CRON_SECRET", "")
    provided = str((request.get_json(force=True, silent=True) or {}).get("secret", "") or "")
    # Require the secret to be set AND match - when CRON_SECRET is unset the
    # old `if secret and …` guard would pass any request (short-circuit on falsy).
    if not secret or not provided or not hmac.compare_digest(provided, secret):
        return jsonify({"error": "unauthorized"}), 403

    global _MODEL_VALUE_CACHE, _MODEL_VALUE_CACHE_TS
    _MODEL_VALUE_CACHE    = None
    _MODEL_VALUE_CACHE_TS = 0
    # Bump the shared marker so the OTHER gunicorn workers (which each hold their
    # own in-memory copy) also bust on their next read -- otherwise this POST only
    # clears the single worker that handled it and the rest serve stale values
    # until their 15-min TTL lapses.
    _touch_value_cache_bust()
    # Drop the memoized DB current-values table too so trade eval/suggestions and
    # rookie rankings reload fresh values instead of waiting out its TTL.
    try:
        from dashboard_services.player_value_history import clear_current_values_cache
        clear_current_values_cache()
    except Exception:
        logger.debug("[flush-value-cache] current-values cache clear failed", exc_info=True)
    # Also drop the advanced-metrics daily caches (value table, position ranks,
    # metric leaderboards) so the page/modals serve freshly rebuilt values.
    try:
        from data_building.advanced_metrics import clear_daily_caches
        clear_daily_caches()
    except Exception:
        logger.debug("[flush-value-cache] adv-metrics cache clear failed", exc_info=True)
    return jsonify({"ok": True, "message": "Model value + advanced-metrics caches cleared - next request will reload from DB."})


@internal_bp.route("/api/cron/pipeline-health", methods=["POST"])
@limiter.limit("60 per minute")
def api_cron_pipeline_health():
    """Ingest one cron step's pipeline health (called by cron_daily).

    The cron container's disk is invisible to the web container on Render, so
    the cron POSTs each step's status here and the web persists it to its own
    CACHE_DIR/pipeline_health.json, which /api/health/pipeline reads back.

    Caller must pass the correct CRON_SECRET (same env var used by the cron
    job). Fail closed when CRON_SECRET is unset.
    """
    payload = request.get_json(force=True, silent=True) or {}
    secret = os.environ.get("CRON_SECRET", "")
    provided = str(payload.get("secret") or "")
    # Require the secret to be set AND match - when CRON_SECRET is unset the
    # old `if secret and ...` guard would pass any request (short-circuit on falsy).
    if not secret or not provided or not hmac.compare_digest(provided, secret):
        return jsonify({"error": "unauthorized"}), 403
    step = str(payload.get("step") or "").strip()[:120]
    status = str(payload.get("status") or "").strip()
    if not step or status not in ("ok", "error", "timeout", "skipped"):
        return jsonify({"error": "step and a valid status (ok/error/timeout/skipped) are required"}), 400
    from utils.pipeline_health import write_step_health
    data = write_step_health(step, status)
    return jsonify({"ok": True, "step": step, "status": status, "steps": len(data)})


@internal_bp.route("/api/run-daily-cron", methods=["POST"])
@limiter.limit("5 per hour")
def api_run_daily_cron():
    """
    Trigger a full cron_daily run in a background thread.

    Caller must pass the correct CRON_SECRET:
        curl -X POST /api/run-daily-cron -H 'Content-Type: application/json' \\
             -d '{"secret": "<CRON_SECRET>"}'

    Optional: pass "force": true to delete model_values.json first so all
    freshness guards are bypassed and values are fully rebuilt from scratch.

    Returns immediately; the cron runs in the background (check server logs).
    """
    secret   = os.environ.get("CRON_SECRET", "")
    body     = request.get_json(force=True, silent=True) or {}
    provided = str(body.get("secret", "") or "")
    if not secret or not provided or not hmac.compare_digest(provided, secret):
        return jsonify({"error": "unauthorized"}), 403

    force = bool(body.get("force", False))

    def _run_cron(force_rebuild: bool):
        from utils.paths import DATA_DIR
        try:
            if force_rebuild:
                # Remove model_values.json so freshness guards are all bypassed
                _mv = DATA_DIR / "model_values.json"
                if _mv.exists():
                    _mv.unlink()
                    logger.info("[run-daily-cron] Deleted %s to force full rebuild", _mv)
                # The board anchors the top-5 average to 999.9 fresh each run (no
                # basket EMA state to reset). Deleting model_values.json above also
                # means this forced run rebuilds unclamped, then subsequent daily
                # runs apply the ±10% per-player move clamp from there.
                # Set env var so cron_daily.main() also bypasses freshness guards
                os.environ["CRON_FORCE_REBUILD"] = "1"
            from cron_daily import main as _cron_main
            logger.info("[run-daily-cron] Starting (force=%s)", force_rebuild)
            _cron_main()
            # Flush the in-memory cache so the fresh values are served immediately
            global _MODEL_VALUE_CACHE, _MODEL_VALUE_CACHE_TS
            _MODEL_VALUE_CACHE    = None
            _MODEL_VALUE_CACHE_TS = 0
            # Also bust the sibling workers (see /api/flush-value-cache).
            _touch_value_cache_bust()
            try:
                from dashboard_services.player_value_history import clear_current_values_cache
                clear_current_values_cache()
            except Exception:
                logger.debug("[run-daily-cron] current-values cache clear failed", exc_info=True)
            try:
                from data_building.advanced_metrics import clear_daily_caches
                clear_daily_caches()
            except Exception:
                logger.debug("[run-daily-cron] adv-metrics cache clear failed", exc_info=True)
            logger.info("[run-daily-cron] Completed - cache flushed")
        except Exception as _e:
            logger.error("[run-daily-cron] Failed: %s", _e, exc_info=True)

    threading.Thread(target=_run_cron, args=(force,), daemon=True).start()
    return jsonify({
        "ok":     True,
        "force":  force,
        "message": "Daily cron triggered in background - check server logs for progress.",
    })


@internal_bp.route("/api/debug-values")
@limiter.limit("30 per minute")
def api_debug_values():
    """
    Diagnostic endpoint for value provenance.

    Auth: same CRON_SECRET gate as the sibling admin endpoints
    (/api/flush-value-cache, /api/run-daily-cron). Pass the secret as
    ``?secret=``, an ``X-Cron-Secret`` header, or JSON ``{"secret": ...}``.
    Fails closed with 403 when CRON_SECRET is unset or does not match.

    Default: the top-20 players by value_1qb with their WLS/calibration columns,
    so you can confirm whether the WLS trade calibration is landing in the DB
    (calibration_backing = trade weight behind WLS; a weight near 0 means WLS is
    effectively off and the value is the vendor/engine blend).

    ?player=<sleeper_id or name>: full provenance for one player -- the
    player_values row (incl. calibration_backing), the FantasyCalc /
    DynastyProcess vendor values, and the last 14 daily history points.
    """
    # CRON_SECRET check, identical to the sibling admin endpoints: require the
    # secret to be set AND match -- when CRON_SECRET is unset the old
    # `if secret and ...` guard would pass any request (short-circuit on falsy).
    # GET has no JSON body by convention, so ?secret= and X-Cron-Secret are
    # accepted in addition to the JSON body form the POST siblings use.
    secret = os.environ.get("CRON_SECRET", "")
    provided = str(
        request.args.get("secret")
        or request.headers.get("X-Cron-Secret")
        or (request.get_json(silent=True) or {}).get("secret")
        or ""
    )
    if not secret or not provided or not hmac.compare_digest(provided, secret):
        return jsonify({"error": "unauthorized"}), 403

    _COLS = (
        "player_id, position, value_1qb, value_sf, "
        "calibrated_value_1qb, calibrated_value_sf, "
        "calibration_backing, calibration_backing_sf, "
        "calibration_source, calibration_weight, last_updated"
    )

    def _num(v):
        return float(v) if v is not None else None

    def _row_dict(r):
        return {
            "player_id":              str(r["player_id"]),
            "position":               str(r["position"] or ""),
            "value_1qb":              _num(r["value_1qb"]),
            "value_sf":               _num(r["value_sf"]),
            "calibrated_value_1qb":   _num(r["calibrated_value_1qb"]),
            "calibrated_value_sf":    _num(r["calibrated_value_sf"]),
            "calibration_backing":    _num(r["calibration_backing"]),
            "calibration_backing_sf": _num(r["calibration_backing_sf"]),
            "calibration_source":     str(r["calibration_source"] or ""),
            "calibration_weight":     _num(r["calibration_weight"]),
            "last_updated":           r["last_updated"].isoformat() if r["last_updated"] else None,
            "coalesce_gives":         (_num(r["calibrated_value_1qb"]) if r["calibrated_value_1qb"] is not None else _num(r["value_1qb"])),
        }

    try:
        from dashboard_services.db import get_conn as _gc

        # ── Optional single-player provenance (?player=id|name) ──────────────
        _player = (request.args.get("player") or "").strip()
        lookup = None
        if _player:
            from utils.utils import load_players_index as _lpi, normalize_name as _nn
            _idx = _lpi() or {}
            _ids: list = []
            if _player.isdigit() and _player in _idx:
                _ids = [_player]
            else:
                _q = _nn(_player)
                for _pid, _meta in _idx.items():
                    _nm = _nn((_meta or {}).get("name") or (_meta or {}).get("full_name") or "")
                    if _nm and (_nm == _q or (_q and _q in _nm)):
                        _ids.append(str(_pid))
                _ids = _ids[:5]

            entries = []
            if _ids:
                _ph = ",".join(["%s"] * len(_ids))
                with _gc() as _conn:
                    _prows = _conn.execute(
                        f"SELECT {_COLS} FROM player_values WHERE player_id IN ({_ph})",
                        tuple(_ids),
                    ).fetchall()
                    _pv = {str(r["player_id"]): _row_dict(r) for r in _prows}
                    _hist: dict = {}
                    _hrows = _conn.execute(
                        f"SELECT player_id, as_of_date, value, sf_value "
                        f"FROM player_value_history "
                        f"WHERE player_id IN ({_ph}) AND source = 'model' "
                        f"ORDER BY as_of_date DESC LIMIT 400",
                        tuple(_ids),
                    ).fetchall()
                    for _hr in _hrows:
                        _hid = str(_hr["player_id"])
                        _bucket = _hist.setdefault(_hid, [])
                        if len(_bucket) < 14:
                            _bucket.append({
                                "as_of_date": str(_hr["as_of_date"]),
                                "value":    _num(_hr["value"]),
                                "sf_value": _num(_hr["sf_value"]),
                            })

                # Vendor values (best-effort) for side-by-side comparison.
                _fc: dict = {}
                _dp_by_name: dict = {}
                try:
                    from data_building.external_data.external_values_scraper import (
                        load_fantasycalc_api_values, load_dynastyprocess_values,
                    )
                    for _r in (load_fantasycalc_api_values() or []):
                        _sid = str(_r.get("sleeper_id") or "").strip()
                        if _sid:
                            _fc[_sid] = _r.get("value")
                    for _r in (load_dynastyprocess_values() or []):
                        _nm = _nn(str(_r.get("player") or _r.get("name") or ""))
                        if _nm:
                            _dp_by_name[_nm] = (_r.get("value") or _r.get("value_1qb")
                                                or _r.get("dynasty_value"))
                except Exception:
                    logger.debug("[debug-values] vendor load skipped", exc_info=True)

                for _id in _ids:
                    _meta = _idx.get(_id) or {}
                    _nmk = _nn(_meta.get("name") or _meta.get("full_name") or "")
                    entries.append({
                        "player_id":            _id,
                        "name":                 _meta.get("name") or _meta.get("full_name") or "",
                        "player_values":        _pv.get(_id),
                        "fantasycalc_value":    _fc.get(_id),
                        "dynastyprocess_value": _dp_by_name.get(_nmk),
                        "history":              _hist.get(_id, []),
                    })
            lookup = {"query": _player, "matched": entries}

        with _gc() as _conn:
            rows = _conn.execute(
                f"""
                SELECT {_COLS}
                FROM player_values
                WHERE value_1qb IS NOT NULL AND value_1qb > 0
                  AND (position IS NULL OR position != 'PICK')
                ORDER BY value_1qb DESC NULLS LAST
                LIMIT 20
                """
            ).fetchall()
        import time as _time
        from utils.paths import DATA_DIR
        _mv_path = DATA_DIR / "model_values.json"
        _mv_mtime = (
            datetime.fromtimestamp(_mv_path.stat().st_mtime).isoformat()
            if _mv_path.exists() else "missing"
        )
        _cache_age = round(_time.time() - _MODEL_VALUE_CACHE_TS) if _MODEL_VALUE_CACHE_TS else None
        _basket_state = None
        _headroom_state = None
        try:
            from data_building.value_model_training import _load_state, _BASKET_STATE_KEY, _HEADROOM_STATE_KEY
            _basket_state = _load_state(_BASKET_STATE_KEY)
            _headroom_state = _load_state(_HEADROOM_STATE_KEY)
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
        _resp = {
            "model_values_json_mtime": _mv_mtime,
            "in_memory_cache_age_seconds": _cache_age,
            "in_memory_cache_size": len(_MODEL_VALUE_CACHE) if _MODEL_VALUE_CACHE else 0,
            "pipeline_state": {
                "basket_1qb": _basket_state,
                "headroom_1qb": _headroom_state,
                "note": "basket near 999.9 means _1qb_scale≈1.0 → top players capped at 999.9; reset via POST /api/run-daily-cron with force:true",
            },
            "top_players": [_row_dict(r) for r in rows],
        }
        if lookup is not None:
            _resp["lookup"] = lookup
        return jsonify(_resp)
    except Exception:
        logger.exception("[api_debug_values] Error")
        return jsonify({"error": "Internal error"}), 500


@internal_bp.route("/api/start-sit-pool-export")
@limiter.limit("30 per minute")
def api_start_sit_pool_export():
    """
    Start/sit live pool export for the Thursday board pipeline: the
    league-wide start-score pool for one week under standard PPR
    ({"rec": 1.0} -- fixed, no league context), returned as the bare
    {QB: [...], RB: [...], WR: [...], TE: [...]} object so it can be
    saved verbatim as startsit_live_pool_w{W}_ppr.json. The computation
    lives in app.build_start_sit_pool_export (the old Render-shell
    snippet, verbatim) and is cached there per (season, week).

    Auth: same CRON_SECRET gate as the sibling admin endpoints
    (/api/debug-values, /api/flush-value-cache). Pass the secret as
    ``?secret=``, an ``X-Cron-Secret`` header, or JSON ``{"secret": ...}``.
    Fails closed with 403 when CRON_SECRET is unset or does not match.

    ?week= defaults to the current NFL week (Sleeper state); ?season=
    defaults to the current year, matching /api/start-sit-options.
    503 when no start-score bundles exist for the week (batch not run or
    DB unreachable) -- never an empty pool dressed up as a real export.
    """
    # CRON_SECRET check, identical to the sibling admin endpoints: require
    # the secret to be set AND match -- when CRON_SECRET is unset the old
    # `if secret and ...` guard would pass any request (short-circuit on
    # falsy). GET has no JSON body by convention, so ?secret= and
    # X-Cron-Secret are accepted in addition to the JSON body form.
    secret = os.environ.get("CRON_SECRET", "")
    provided = str(
        request.args.get("secret")
        or request.headers.get("X-Cron-Secret")
        or (request.get_json(silent=True) or {}).get("secret")
        or ""
    )
    if not secret or not provided or not hmac.compare_digest(provided, secret):
        return jsonify({"error": "unauthorized"}), 403

    try:
        season = int(request.args.get("season") or datetime.now().year)
    except (TypeError, ValueError):
        return jsonify({"error": "invalid season"}), 400
    week_arg = request.args.get("week")
    if week_arg:
        try:
            week = int(week_arg)
        except (TypeError, ValueError):
            return jsonify({"error": "invalid week"}), 400
    else:
        try:
            week = int((_get_nfl_state() or {}).get("week") or 0)
        except (TypeError, ValueError):
            week = 0
    if week <= 0:
        return jsonify({"error": "week required"}), 400

    try:
        export = _build_start_sit_pool_export(season, week)
    except Exception:
        logger.exception("[start-sit-pool-export] build failed")
        return jsonify({"error": "Internal error"}), 500
    if export is None:
        return jsonify({
            "error": "no start/sit pool available for season %d week %d"
                     % (season, week),
        }), 503
    return jsonify(export)


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/analytics_bp.py: Admin product-analytics dashboard (Phase 1).
# ────────────────────────────────────────────────────────────────────────────

# ── Inline SVG charts ─────────────────────────────────────────────────────────

def _bars_svg(pairs, width=680, height=190, bar_color="#4f8ff7", max_bar_w=48):
    """pairs: list of (label, value). Returns an inline SVG bar chart.

    Bars are capped at max_bar_w px and centered in their slots, so a sparse
    series (e.g. a single day of data) does not render as one giant bar.
    Every nonzero value gets a label above its bar, the x axis labels every
    point (rotated when the series is dense), and the gridlines carry y-axis
    tick labels."""
    if not pairs:
        return '<p class="muted">No data yet.</p>'
    maxv = max(v for _, v in pairs) or 1
    n = len(pairs)
    rotate = n > 15
    pad_l, pad_r, pad_t, pad_b = 34, 10, 24, 58 if rotate else 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    slot = plot_w / n
    bw = min(slot * 0.64, max_bar_w)
    parts = ['<svg viewBox="0 0 %d %d" class="chart" role="img">' % (width, height)]
    for frac in (0.0, 0.5, 1.0):
        gy = pad_t + plot_h * (1 - frac)
        cls = "grid base" if frac == 0.0 else "grid"
        parts.append(
            '<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="%s"/>'
            % (pad_l, gy, width - pad_r, gy, cls)
        )
        parts.append(
            '<text x="%d" y="%.1f" text-anchor="end" class="ytick">%d</text>'
            % (pad_l - 5, gy + 3.5, round(maxv * frac))
        )
    step = 1 if rotate else max(1, n // 12)
    for i, (label, value) in enumerate(pairs):
        frac = (value / maxv) if maxv else 0
        bh = max(frac * plot_h, 2 if value else 0)
        x = pad_l + i * slot + (slot - bw) / 2
        y = pad_t + plot_h - bh
        parts.append(
            '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="2" fill="%s">'
            '<title>%s: %s</title></rect>'
            % (x, y, bw, bh, bar_color, html.escape(str(label)), value)
        )
        if value:
            parts.append(
                '<text x="%.1f" y="%.1f" text-anchor="middle" class="vallab">%s</text>'
                % (x + bw / 2, y - 5, value)
            )
        if i % step == 0 or i == n - 1:
            cx = x + bw / 2
            if rotate:
                parts.append(
                    '<text x="%.1f" y="%d" text-anchor="end" class="axis" '
                    'transform="rotate(-45 %.1f %d)">%s</text>'
                    % (cx, height - 8, cx, height - 8, html.escape(str(label)))
                )
            else:
                parts.append(
                    '<text x="%.1f" y="%d" text-anchor="middle" class="axis">%s</text>'
                    % (cx, height - 10, html.escape(str(label)))
                )
    parts.append("</svg>")
    return "".join(parts)


def _seg_path(x, y, w, h, r_top, r_bot):
    """SVG path for one bar segment: a rect rounded only at the requested
    end (r_top rounds the top corners, r_bot the bottom corners; 0 keeps
    that end square). Radii clamp to the segment, so a short segment can
    never balloon into a pill the way a plain rect rx does (an SVG rect's
    rx rounds all four corners and clamps to half the segment height)."""
    rt = max(0.0, min(r_top, w / 2.0, h))
    rb = max(0.0, min(r_bot, w / 2.0, h - rt))
    parts = ["M%.1f %.1f" % (x, y + rt)]
    if rt:
        parts.append("A%.1f %.1f 0 0 1 %.1f %.1f" % (rt, rt, x + rt, y))
    parts.append("L%.1f %.1f" % (x + w - rt, y))
    if rt:
        parts.append("A%.1f %.1f 0 0 1 %.1f %.1f" % (rt, rt, x + w, y + rt))
    parts.append("L%.1f %.1f" % (x + w, y + h - rb))
    if rb:
        parts.append("A%.1f %.1f 0 0 1 %.1f %.1f" % (rb, rb, x + w - rb, y + h))
    parts.append("L%.1f %.1f" % (x + rb, y + h))
    if rb:
        parts.append("A%.1f %.1f 0 0 1 %.1f %.1f" % (rb, rb, x, y + h - rb))
    parts.append("Z")
    return "".join(parts)


def _stacked_bars_svg(pairs, width=680, height=190, bar_color="#3b82f6",
                      dark_color="#1d4ed8", max_bar_w=48):
    """pairs: list of (label, total, signed_in, anonymous). Same geometry
    as _bars_svg, but each bar is a stack: signed-in as the darker bottom
    segment, anonymous on top in bar_color, total labeled above the bar.
    A bar with only one component renders as a single segment; zero days
    render empty."""
    if not pairs:
        return '<p class="muted">No data yet.</p>'
    maxv = max(t for _, t, _, _ in pairs) or 1
    n = len(pairs)
    rotate = n > 15
    pad_l, pad_r, pad_t, pad_b = 34, 10, 24, 58 if rotate else 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    slot = plot_w / n
    bw = min(slot * 0.64, max_bar_w)
    base = pad_t + plot_h
    parts = ['<svg viewBox="0 0 %d %d" class="chart" role="img">' % (width, height)]
    for frac in (0.0, 0.5, 1.0):
        gy = pad_t + plot_h * (1 - frac)
        cls = "grid base" if frac == 0.0 else "grid"
        parts.append(
            '<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="%s"/>'
            % (pad_l, gy, width - pad_r, gy, cls)
        )
        parts.append(
            '<text x="%d" y="%.1f" text-anchor="end" class="ytick">%d</text>'
            % (pad_l - 5, gy + 3.5, round(maxv * frac))
        )
    step = 1 if rotate else max(1, n // 12)
    for i, (label, total, signed_in, anonymous) in enumerate(pairs):
        x = pad_l + i * slot + (slot - bw) / 2
        if total:
            bh = max((total / maxv) * plot_h, 2)
            h_signed = bh * signed_in / total if signed_in else 0.0
            h_anon = bh - h_signed
            # Segments meet flush at the seam: the bottom segment rounds
            # only at the baseline, the top segment only at the top, and a
            # lone segment rounds both ends.
            if signed_in and h_signed > 0:
                parts.append(
                    '<path d="%s" fill="%s">'
                    '<title>%s: %s signed in</title></path>'
                    % (_seg_path(x, base - h_signed, bw, h_signed,
                                 0 if anonymous else 2, 2),
                       dark_color, html.escape(str(label)), signed_in)
                )
            if anonymous and h_anon > 0:
                parts.append(
                    '<path d="%s" fill="%s">'
                    '<title>%s: %s anonymous</title></path>'
                    % (_seg_path(x, base - bh, bw, h_anon,
                                 2, 0 if signed_in else 2),
                       bar_color, html.escape(str(label)), anonymous)
                )
            parts.append(
                '<text x="%.1f" y="%.1f" text-anchor="middle" class="vallab">%s</text>'
                % (x + bw / 2, base - bh - 5, total)
            )
        if i % step == 0 or i == n - 1:
            cx = x + bw / 2
            if rotate:
                parts.append(
                    '<text x="%.1f" y="%d" text-anchor="end" class="axis" '
                    'transform="rotate(-45 %.1f %d)">%s</text>'
                    % (cx, height - 8, cx, height - 8, html.escape(str(label)))
                )
            else:
                parts.append(
                    '<text x="%.1f" y="%d" text-anchor="middle" class="axis">%s</text>'
                    % (cx, height - 10, html.escape(str(label)))
                )
    parts.append("</svg>")
    return "".join(parts)


def _pct(a, b):
    """Conversion percent a/b as a short string; 'n/a' when b is 0."""
    if not b:
        return "n/a"
    return "%.1f%%" % (100.0 * a / b)


# ── Page sections ─────────────────────────────────────────────────────────────

def _section(title, body, note=""):
    note_html = '<p class="muted">%s</p>' % html.escape(note) if note else ""
    return (
        '<section class="card"><h2>%s</h2>%s%s</section>'
        % (html.escape(title), note_html, body)
    )


def _retention_table(rows):
    if not rows:
        return '<p class="muted">No data yet.</p>'
    body_rows = []
    for r in rows:
        body_rows.append(
            "<tr><th scope='row'>%s</th><td>%d</td><td>%d</td><td>%s%%</td></tr>"
            % (html.escape(r["week"]), r["active"], r["returned"], r["rate"])
        )
    return (
        '<div class="tablewrap"><table><thead><tr>'
        "<th>Week</th><th>Active users</th><th>Returned from prior week</th>"
        "<th>Return rate</th></tr></thead><tbody>%s</tbody></table></div>"
        % "".join(body_rows)
    )


_BREAKDOWN_ROWS = [
    ("All visitors, no filter", "headline"),
    ("Signed-in accounts", "signed_in"),
    ("Anonymous sessions", "anon_sessions"),
    ("Anonymous: one page only", "anon_one_and_done"),
    ("Anonymous: 2 or more pages, never signed in", "anon_engaged"),
    ("Anonymous sessions that also signed in", "anon_linked_sessions"),
    ("Users today (signed in plus engaged visitors)", "realistic_preview"),
    ("Total pageviews", "total_pageviews"),
]


def _breakdown_html(breakdown, top_paths):
    """Today's user breakdown table + top one-and-done paths line.

    Shows today's counts only. breakdown: {"utc": {...}, "ny": {...}}
    or None when the breakdown queries failed (the rest of the page
    must still render).
    """
    if not breakdown:
        return '<p class="muted">Breakdown unavailable.</p>'
    ny = breakdown.get("ny") or {}
    body_rows = []
    for label, key in _BREAKDOWN_ROWS:
        body_rows.append(
            "<tr><th scope='row'>%s</th><td>%d</td></tr>"
            % (html.escape(label), int(ny.get(key, 0) or 0))
        )
    table = (
        '<div class="tablewrap"><table><thead><tr>'
        "<th>Metric</th><th>Today</th>"
        "</tr></thead><tbody>%s</tbody></table></div>" % "".join(body_rows)
    )
    paths_html = ""
    if top_paths:
        listed = ", ".join(
            "%s: %d" % (html.escape(str(p["path"])), int(p["count"]))
            for p in top_paths
        )
        paths_html = (
            '<p class="muted">Top one-and-done paths (today): %s</p>' % listed
        )
    return table + paths_html


# ── Admin password login ───────────────────────────────────────────────────

_LOGIN_STYLE = """
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         margin: 0; padding: 24px; background: #f6f7f9; color: #1c2333; }
  .wrap { max-width: 420px; margin: 60px auto; }
  .card { background: #fff; border: 1px solid #e3e6ec; border-radius: 12px;
          padding: 24px; }
  h1 { font-size: 22px; margin: 0 0 6px; }
  .sub { color: #5b6478; font-size: 13px; margin: 0 0 18px; }
  label { display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
  input[type=password] { width: 100%; box-sizing: border-box; font-size: 15px;
      padding: 10px 12px; border: 1px solid #d4d9e3; border-radius: 8px; }
  button { margin-top: 14px; width: 100%; font-size: 15px; font-weight: 600;
      padding: 11px; border: 0; border-radius: 8px; background: #4f8ff7;
      color: #fff; cursor: pointer; }
  button:disabled { background: #a9b4c9; cursor: default; }
  .error { background: #fdecec; border: 1px solid #f3b8b8; color: #a33;
          border-radius: 8px; padding: 10px 12px; font-size: 13px;
          margin-bottom: 14px; }
  .note { background: #fff8e6; border: 1px solid #f0d98c; border-radius: 8px;
          padding: 10px 12px; font-size: 13px; margin-bottom: 14px; }
  html[data-theme="dark"] body { background: #030304; color: #e5e7eb; }
  html[data-theme="dark"] .card { background: #101012; border-color: #26262b; }
  html[data-theme="dark"] .sub { color: #94a3b8; }
  html[data-theme="dark"] input[type=password] { background: #0a0a0b;
      border-color: #334155; color: #e5e7eb; }
  html[data-theme="dark"] .error { background: #3f1d20; border-color: #7f1d1d;
      color: #fca5a5; }
  html[data-theme="dark"] .note { background: #292207; border-color: #713f12;
      color: #fde68a; }
"""


def _login_page(error="", password_configured=True):
    error_html = (
        '<div class="error">%s</div>' % html.escape(error) if error else ""
    )
    if password_configured:
        form = """
  <form method="post">
    <label for="password">Admin password</label>
    <input type="password" id="password" name="password" autocomplete="current-password" autofocus>
    <button type="submit">Log in</button>
  </form>"""
    else:
        form = (
            '<div class="note">No admin password is configured. '
            "Set the ADMIN_PASSWORD environment variable to enable password login.</div>"
            '<form method="post"><button type="submit" disabled>Log in</button></form>'
        )
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Admin login</title>
%s
<style>%s</style>
</head>
<body>
<div class="wrap"><div class="card">
  <h1>Admin login</h1>
  <p class="sub">Sign in to view the analytics dashboard.</p>
  %s%s
</div></div>
</body>
</html>""" % (THEME_BOOT_SCRIPT, _LOGIN_STYLE, error_html, form)


@internal_bp.route("/admin/login", methods=["GET"])
def admin_login_form():
    if is_admin():
        return redirect("/admin")
    return Response(
        _login_page(password_configured=bool(_configured_password())),
        mimetype="text/html",
    )


@internal_bp.route("/admin/login", methods=["POST"])
@limiter.limit("10 per minute")
def admin_login_submit():
    if is_admin():
        return redirect("/admin")
    provided = request.form.get("password") or ""
    # Password-only, unified with the scouting door: WHICH password
    # matched decides the role (dashboard_services.scouting_auth).
    from dashboard_services import scouting_auth as _sa_login
    from dashboard_services.admin_auth import clear_admin_session
    record = _sa_login.verify_password(provided)
    if record:
        _sa_login.mark_scouting_session(record["username"],
                                        record["role"])
        if record["role"] == _sa_login.ROLE_OWNER:
            # One password for the owner, everywhere in the portal:
            # the admin mark rides along, and he lands on the hub,
            # which presents both avenues.
            mark_admin_session()
            return redirect("/admin")
        # The second password is scouting-only even at this door:
        # drop any admin mark and go straight to Prospect Scouting.
        clear_admin_session()
        return redirect("/admin/scouting")
    # Generic message on purpose: do not distinguish a missing password
    # from a wrong one, or an unconfigured ADMIN_PASSWORD.
    return Response(
        _login_page(
            error="Incorrect password.",
            password_configured=bool(_configured_password()),
        ),
        mimetype="text/html",
    )


# ── Portal hub ───────────────────────────────────────────────────────────────

_HUB_STYLE = """
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         margin: 0; background: #f6f7f9; color: #1c2333; }
  .hub-wrap { max-width: 1180px; margin: 0 auto; padding: 8px 16px 24px;
              display: flex; gap: 12px; flex-wrap: wrap; }
  .hub-card { flex: 1 1 240px; background: #fff; border: 1px solid #e3e6ec;
              border-radius: 12px; padding: 22px; font-size: 17px;
              font-weight: 700; color: #122d4b; text-decoration: none; }
  html[data-theme="dark"] body { background: #030304; color: #e5e7eb; }
  html[data-theme="dark"] .hub-card { background: #101012;
      border-color: #26262b; color: #e2e8f0; }
"""


def _hub_page() -> str:
    from dashboard_services.pages.admin_portal import build_portal_header

    header = build_portal_header(
        active="", viewer_name="Owner", can_analytics=True,
        logout_href="/admin/scouting/logout")
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Admin</title>
%s
<style>%s</style>
</head>
<body>
%s
<div class="hub-wrap">
  <a class="hub-card" href="/admin/analytics">Analytics</a>
  <a class="hub-card" href="/admin/scouting">Prospect Scouting</a>
</div>
</body>
</html>""" % (THEME_BOOT_SCRIPT, _HUB_STYLE, header)


@internal_bp.route("/admin")
def admin_hub():
    """The portal hub: the owner's landing, presenting both avenues.

    The owner's alone — a second-password (grader) session never sees
    the choice and is sent straight to Prospect Scouting.
    """
    if is_admin():
        return Response(_hub_page(), mimetype="text/html")
    from dashboard_services import scouting_auth as _sa_hub
    if _sa_hub.current_user():
        return redirect("/admin/scouting")
    return redirect("/admin/login")


# ── Route ─────────────────────────────────────────────────────────────────────

def _stat_table(rows):
    """rows: list of (label, value) already-formatted strings."""
    if not rows:
        return ""
    trs = "".join(
        "<tr><th scope='row'>%s</th><td>%s</td></tr>"
        % (html.escape(str(label)), html.escape(str(value)))
        for label, value in rows
    )
    return '<div class="tablewrap"><table><tbody>%s</tbody></table></div>' % trs


def _rank_table(headers, rows):
    """A stats table with one label column plus numeric columns."""
    if not rows:
        return '<p class="muted">No data yet.</p>'
    ths = "".join("<th>%s</th>" % html.escape(str(h)) for h in headers)
    trs = []
    for r in rows:
        cells = "<th scope='row'>%s</th>" % html.escape(str(r[0])) + "".join(
            "<td>%s</td>" % format(v, ",") for v in r[1:]
        )
        trs.append("<tr>%s</tr>" % cells)
    return (
        '<div class="tablewrap"><table><thead><tr>%s</tr></thead>'
        "<tbody>%s</tbody></table></div>" % (ths, "".join(trs))
    )


def _paywall_html(summary) -> str:
    if summary is None:
        return "<p class='muted'>Paywall data unavailable.</p>"
    parts = [
        "<p class='funnel-line'>"
        f"<strong>{summary['total_views']:,}</strong> paywall views from "
        f"<strong>{summary['viewers']:,}</strong> viewers &rarr; "
        f"<strong>{summary['checkout_viewers']:,}</strong> reached checkout "
        f"({summary['checkout_pct']}%) &rarr; "
        f"<strong>{summary['subscribed_viewers']:,}</strong> subscribed "
        f"({summary['subscribed_pct']}%)"
        "</p>"
    ]
    parts.append(
        "<h3 class='subhead'>Views by surface</h3>"
        + _rank_table(
            ["Surface", "Views", "Viewers"],
            [(r["surface"], r["views"], r["viewers"]) for r in summary.get("by_surface", [])],
        )
    )
    if summary.get("by_metric"):
        parts.append(
            "<h3 class='subhead'>Views by locked metric</h3>"
            + _rank_table(
                ["Metric", "Views", "Viewers"],
                [(r["metric"], r["views"], r["viewers"]) for r in summary["by_metric"]],
            )
        )
    return "".join(parts)


def _traffic_html(sources, landings) -> str:
    if sources is None and landings is None:
        return "<p class='muted'>Traffic source data unavailable.</p>"
    parts = []
    if sources is not None:
        parts.append(
            "<h3 class='subhead'>By referrer</h3>"
            + _rank_table(
                ["Source", "Sessions", "Engaged", "Signed in"],
                [(r["source"], r["sessions"], r["engaged"], r["signed_in"]) for r in sources],
            )
        )
    if landings is not None:
        parts.append(
            "<h3 class='subhead'>Top landing pages</h3>"
            + _rank_table(
                ["Landing path", "Sessions", "Engaged"],
                [(r["path"], r["sessions"], r["engaged"]) for r in landings],
            )
        )
    return "".join(parts)


def _activation_html(cohort) -> str:
    if cohort is None:
        return "<p class='muted'>League linking data unavailable.</p>"
    parts = [
        _stat_table([
            ("Signups", f"{cohort['signups']:,}"),
            ("Linked within 24 hours", f"{cohort['linked_24h']:,} ({cohort['pct_24h']}%)"),
            ("Linked within 7 days", f"{cohort['linked_7d']:,} ({cohort['pct_7d']}%)"),
            ("Linked at any point", f"{cohort['linked_ever']:,} ({cohort['pct_ever']}%)"),
        ])
    ]
    if cohort.get("by_provider"):
        parts.append(
            "<h3 class='subhead'>First league provider (linked within 7 days)</h3>"
            + _rank_table(
                ["Provider", "Accounts"],
                [(r["provider"], r["count"]) for r in cohort["by_provider"]],
            )
        )
    return "".join(parts)


def _revenue_html(rev) -> str:
    if rev is None:
        return "<p class='muted'>Revenue data unavailable.</p>"
    return _stat_table([
        ("Checkout started (unique people)", f"{rev['checkout_identities']:,}"),
        ("PRO subscribed (events)", f"{rev['subscribed_events']:,}"),
        ("PRO subscribed (unique people)", f"{rev['subscribed_identities']:,}"),
        ("Checkout to subscribed", f"{rev['checkout_conversion_pct']}%"),
        ("PRO cancelled (events)", f"{rev['cancelled_events']:,}"),
        ("Currently active PRO subscriptions", f"{rev['active_pro_subscriptions']:,}"),
        ("New PRO subscriptions (window)", f"{rev['new_pro_subscriptions']:,}"),
    ])


def _assistant_html(summary) -> str:
    """BR Assistant usage for the current month (assistant_summary data).

    Cost is the advice log's own recorded estimate, never a recomputation;
    the coverage line says how many of the month's answers carry one.
    """
    if summary is None:
        return "<p class='muted'>Assistant data unavailable.</p>"
    cost = summary["est_cost_usd"]
    cost_str = "$%s" % (format(cost, ",.2f") if cost >= 1 else "%.4f" % cost)
    if summary["cost_rows"] >= summary["total_rows"]:
        coverage = "recorded on every answer this month"
    else:
        coverage = "recorded on %s of %s answers this month" % (
            format(summary["cost_rows"], ","), format(summary["total_rows"], ","))
    stats = _stat_table([
        ("Chats (asked questions)", format(summary["chats"], ",")),
        ("Distinct users", format(summary["users"], ",")),
        ("Proactive answers (digests)", format(summary["proactive_answers"], ",")),
        ("Estimated model cost", "%s (%s)" % (cost_str, coverage)),
        ("Tokens (in / out)", "%s / %s" % (
            format(summary["input_tokens"], ","), format(summary["output_tokens"], ","))),
        ("Free tier", "%s users, %s chats (cap %s/mo)" % (
            format(summary["by_tier"]["free"]["users"], ","),
            format(summary["by_tier"]["free"]["chats"], ","),
            format(summary["free_cap"], ","))),
        ("Paid tier", "%s users, %s chats (cap %s/mo)" % (
            format(summary["by_tier"]["paid"]["users"], ","),
            format(summary["by_tier"]["paid"]["chats"], ","),
            format(summary["paid_cap"], ","))),
        ("Users at their cap now", format(summary["users_at_cap"], ",")),
        ("Thumbs up / down", "%s / %s" % (
            format(summary["thumbs_up"], ","), format(summary["thumbs_down"], ","))),
        ("Corrections filed", format(summary["corrections"], ",")),
    ])
    intent_table = _rank_table(
        ["Question type", "Chats"],
        [(r["intent"], r["chats"]) for r in summary["by_intent"]],
    )
    grading = summary.get("grading") or {}
    grade_lines = []
    for intent in sorted(grading):
        g = grading[intent]
        if not g.get("graded") and not g.get("backlog"):
            continue
        rate = "n/a" if g.get("hit_rate") is None else "%s%%" % round(g["hit_rate"] * 100)
        grade_lines.append((
            "Grades: %s" % intent,
            "%s graded (%s hit, %s partial, %s miss), hit rate %s, %s awaiting grade" % (
                format(g["graded"], ","), format(g["hit"], ","),
                format(g["partial"], ","), format(g["miss"], ","),
                rate, format(g["backlog"], ",")),
        ))
    grading_html = (
        '<h3 class="subhead">Outcome grades (all time)</h3>' + _stat_table(grade_lines)
        if grade_lines else ""
    )
    if summary["top_users"]:
        trs = "".join(
            "<tr><th scope='row'>%s</th><td>%s</td><td>%s</td></tr>"
            % (html.escape(u["account_key"]), format(u["chats"], ","),
               html.escape(u["tier"]))
            for u in summary["top_users"]
        )
        top_table = (
            '<div class="tablewrap"><table><thead><tr>'
            "<th>Account</th><th>Chats</th><th>Tier</th>"
            "</tr></thead><tbody>%s</tbody></table></div>" % trs
        )
    else:
        top_table = "<p class='muted'>No assistant chats yet this month.</p>"
    return (
        stats
        + '<h3 class="subhead">Chats by question type</h3>' + intent_table
        + grading_html
        + '<h3 class="subhead">Top users by chats</h3>' + top_table
    )


def _feature_ranking_table(rankings) -> str:
    if rankings is None:
        return "<p class='muted'>Feature ranking unavailable.</p>"
    if rankings:
        return _sortable_rank_table(
            "anx-feat-rank",
            ["Feature", "Uses", "Unique users"],
            [(r["event"], r["uses"], r["users"]) for r in rankings],
        )
    return "<p class='muted'>No feature events yet.</p>"


# ── Analytics v2: KPI header, interactive charts, funnel viz, heatmaps ───────

def _kpi_cards(cards) -> str:
    """cards: list of (value_str, label, sub_str). Six KPI cards in a row."""
    parts = []
    for value, label, sub in cards:
        sub_html = (
            '<div class="anx-kpi-sub">%s</div>' % html.escape(sub) if sub else ""
        )
        parts.append(
            '<div class="anx-kpi"><div class="anx-kpi-num">%s</div>'
            '<div class="anx-kpi-label">%s</div>%s</div>'
            % (html.escape(value), html.escape(label), sub_html)
        )
    return '<div class="anx-kpis">%s</div>' % "".join(parts)


def _chart_json(pairs) -> str:
    """Serialize chart pairs for the embedded JSON payload (XSS-safe)."""
    return json.dumps([[str(label), int(value)] for label, value in pairs]).replace(
        "</", "<\\/"
    )


def _chart_json_split(pairs) -> str:
    """Serialize split chart rows (label, total, signed_in, anonymous) for
    the embedded JSON payload (XSS-safe)."""
    return json.dumps(
        [
            [str(label), int(total), int(signed_in), int(anonymous)]
            for label, total, signed_in, anonymous in pairs
        ]
    ).replace("</", "<\\/")


def _chart_card(chart_id, title, note, pairs, bar_color="#3b82f6",
                ranges=(14, 30), range_suffix="d", allow_line=False,
                unit="", split=False, split_dark_color="#1d4ed8") -> str:
    """Interactive chart card.

    Server-renders the static SVG (initial paint and no-JS fallback; the
    existing _bars_svg behavior Kaedon approved) plus the data as embedded
    JSON. Client JS hydrates it: hover tooltips, range buttons, and an
    optional bar/line toggle.

    With split=True, pairs are (label, total, signed_in, anonymous) rows:
    bars stack signed-in (split_dark_color, bottom) under anonymous
    (bar_color, top), a legend sits under the note, and line mode draws
    the signed-in and total series.
    """
    if split:
        static = _stacked_bars_svg(
            pairs, bar_color=bar_color, dark_color=split_dark_color
        )
        payload = _chart_json_split(pairs)
        split_attrs = ' data-split="1" data-color-dark="%s"' % html.escape(
            split_dark_color
        )
        legend = (
            '<div class="anx-legend">'
            '<span class="anx-leg"><span class="anx-swatch" style="background:%s">'
            "</span>Signed in</span>"
            '<span class="anx-leg"><span class="anx-swatch" style="background:%s">'
            "</span>Anonymous (2+ views)</span></div>"
            % (html.escape(split_dark_color), html.escape(bar_color))
        )
    else:
        static = _bars_svg(pairs, bar_color=bar_color)
        payload = _chart_json(pairs)
        split_attrs = ""
        legend = ""
    range_btns = "".join(
        '<button type="button" data-range="%d"%s>%d%s</button>'
        % (r, ' class="on"' if r == ranges[-1] else "", r, range_suffix)
        for r in ranges
    )
    type_toggle = ""
    if allow_line:
        type_toggle = (
            '<div class="anx-seg" role="group" aria-label="Chart type">'
            '<button type="button" data-type="bar" class="on">Bars</button>'
            '<button type="button" data-type="line">Line</button></div>'
        )
    controls = (
        '<div class="anx-controls" data-chart-controls="%s">'
        '<div class="anx-seg" role="group" aria-label="Range">%s</div>%s</div>'
        % (chart_id, range_btns, type_toggle)
    )
    return (
        '<section class="card anx-card"><div class="anx-card-head"><h2>%s</h2>%s</div>'
        '<p class="muted">%s</p>%s'
        '<div class="anx-chart-wrap" data-chart="%s" data-color="%s" data-unit="%s"%s>%s'
        '<script type="application/json" class="anx-chart-data">%s</script>'
        '<div class="anx-tip" hidden></div></div></section>'
        % (
            html.escape(title), controls, html.escape(note), legend,
            html.escape(chart_id), html.escape(bar_color), html.escape(unit),
            split_attrs, static, payload,
        )
    )


def _funnel_viz(f) -> str:
    """Stepped horizontal funnel: bar widths proportional to stage size,
    conversion % between steps, raw counts on every segment."""
    stages = [
        ("Visitors", f["visitors"]),
        ("Signups", f["signups"]),
        ("League linked", f["linked"]),
        ("PRO", f["pro"]),
    ]
    peak = max((count for _, count in stages), default=0) or 1
    parts = []
    for i, (name, count) in enumerate(stages):
        width = max(6.0, 100.0 * count / peak)
        parts.append(
            '<div class="anx-fstep">'
            '<div class="anx-flabel">%s</div>'
            '<div class="anx-ftrack"><div class="anx-fbar" style="width:%.1f%%">'
            '<span class="anx-fcount">%s</span></div></div></div>'
            % (html.escape(name), width, format(count, ","))
        )
        if i < len(stages) - 1:
            nxt = stages[i + 1][1]
            parts.append(
                '<div class="anx-fconv"><span aria-hidden="true">↓</span> %s convert</div>'
                % _pct(nxt, count)
            )
    return '<div class="anx-funnel">%s</div>' % "".join(parts)


def _heat_cell(text, intensity, light_text_cutoff=0.5) -> str:
    """One heatmap cell: raw text always visible, blue intensity background."""
    if intensity is None:
        return '<td class="anx-heat-na">n/a</td>'
    alpha = round(min(0.85, max(0.04, intensity * 0.85)), 3)
    color = "#fff" if alpha > light_text_cutoff else "var(--text)"
    return (
        '<td style="background:rgba(59,130,246,%s);color:%s">%s</td>'
        % (alpha, color, html.escape(text))
    )


def _cohort_heatmap_html(rows) -> str:
    """Signup-week cohort retention heatmap table.

    rows: [{cohort_week, size, w0..w5 pct|None}] oldest first. Rendered
    newest cohort on top; future weeks render as muted dashes, never 0%.
    """
    if rows is None:
        return "<p class='muted'>Return data unavailable.</p>"
    rows = [r for r in rows if r.get("size")]
    if not rows:
        return "<p class='muted'>No data yet.</p>"
    offsets = [k for k in rows[0] if k.startswith("w")]
    head = "".join("<th scope='col'>W%d</th>" % int(k[1:]) for k in offsets)
    body = []
    for r in sorted(rows, key=lambda x: x["cohort_week"], reverse=True):
        label = r["cohort_week"][5:]  # MM-DD
        cells = "".join(
            _heat_cell(
                ("%.1f%%" % v) if v is not None else "",
                (v / 100.0) if v is not None else None,
            )
            for k in offsets for v in [r.get(k)]
        )
        body.append(
            "<tr><th scope='row'>%s<div class='anx-heat-size'>%s signups</div></th>%s</tr>"
            % (html.escape(label), format(r["size"], ","), cells)
        )
    return (
        '<div class="anx-tablewrap"><table class="anx-heat"><thead><tr>'
        "<th scope='col'>Cohort</th>%s</tr></thead>"
        "<tbody>%s</tbody></table></div>"
        % (head, "".join(body))
    )


def _feature_heatmap_html(usage) -> str:
    """Feature usage by week as a heatmap: events x weeks, intensity by
    count, raw counts in every cell."""
    if usage is None:
        return "<p class='muted'>Feature heatmap unavailable.</p>"
    if not usage:
        return "<p class='muted'>No data yet.</p>"
    weeks = sorted({r["week"] for r in usage}, reverse=True)
    totals = {}
    for r in usage:
        totals[r["event"]] = totals.get(r["event"], 0) + r["count"]
    events = sorted(totals, key=lambda e: totals[e], reverse=True)
    lookup = {(r["week"], r["event"]): r["count"] for r in usage}
    peak = max(lookup.values(), default=0) or 1
    head = "".join(
        "<th scope='col'>%s</th>" % html.escape(w[5:]) for w in weeks
    )
    body = []
    for e in events:
        cells = "".join(
            _heat_cell(str(lookup.get((w, e), 0)), lookup.get((w, e), 0) / peak)
            for w in weeks
        )
        body.append(
            "<tr><th scope='row'>%s</th>%s</tr>" % (html.escape(e), cells)
        )
    return (
        '<div class="anx-tablewrap"><table class="anx-heat"><thead><tr>'
        "<th scope='col'>Feature</th>%s</tr></thead>"
        "<tbody>%s</tbody></table></div>" % (head, "".join(body))
    )


def _sortable_rank_table(table_id, headers, rows) -> str:
    """Rank table with click-to-sort column headers (client JS)."""
    if not rows:
        return '<p class="muted">No data yet.</p>'
    ths = "".join(
        '<th scope="col"><button type="button" class="anx-sortbtn" data-col="%d">'
        "%s<span class=\"anx-sort-arrow\" aria-hidden=\"true\"></span></button></th>"
        % (i, html.escape(str(h)))
        for i, h in enumerate(headers)
    )
    trs = []
    for r in rows:
        cells = "<th scope='row'>%s</th>" % html.escape(str(r[0])) + "".join(
            "<td>%s</td>" % format(v, ",")
            for v in r[1:]
        )
        trs.append("<tr>%s</tr>" % cells)
    return (
        '<div class="anx-tablewrap"><table id="%s" data-anx-sortable>'
        "<thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>"
        % (html.escape(table_id), ths, "".join(trs))
    )


@internal_bp.route("/api/analytics/paywall", methods=["POST"])
@limiter.limit("60 per minute")
def api_paywall_viewed():
    """Client beacon: a paywall or upsell nudge was displayed.

    Body: {"surface": <one of PAYWALL_SURFACES>, "metric"?: str,
    "path": "/..."}. Always 204: telemetry must never break the page,
    and invalid payloads are dropped silently rather than recorded.
    """
    import dashboard_services.analytics as _a

    try:
        payload = request.get_json(silent=True) or {}
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        return "", 204
    surface = payload.get("surface")
    path = payload.get("path")
    metric = payload.get("metric")
    if surface not in _a.PAYWALL_SURFACES:
        return "", 204
    if (
        not isinstance(path, str)
        or not path.startswith("/")
        or len(path) > 512
    ):
        return "", 204
    props: dict = {"surface": surface}
    if isinstance(metric, str) and metric.strip():
        props["metric"] = metric.strip()[:64]
    try:
        _a.track_event(
            _a.EVENT_PAYWALL_VIEWED,
            account_id=_a.account_id_from_session(),
            session_id=_a.ensure_anon_session_id(),
            path=path,
            props=props,
        )
    except Exception:
        pass
    return "", 204


# ── Analytics v2 page styles (dashboard.css design tokens) ───────────────────

_ANX_CSS = """
/* dashboard.css lays body out as a flex column, so this wrap is a flex
   item: without width:100% + min-width:0 it sizes to its widest child's
   min-content (a wide table) and the whole page renders ~650px wide on a
   phone, clipped by the body's overflow-x guard. Pin it to the viewport. */
.anx-wrap { width: 100%; min-width: 0; max-width: 1060px; margin: 0 auto; padding: var(--space-6) var(--space-4) var(--space-8); }
.anx-tabpage, .anx .card, .anx-chart-wrap { min-width: 0; }
.anx-head h1 { font-size: var(--text-xl); margin: 0 0 4px; letter-spacing: -0.01em; }
.anx-sub { color: var(--text-muted); font-size: var(--text-sm); margin: 0 0 var(--space-4); }
.anx-status { margin-bottom: var(--space-4); }
.anx-notice { background: color-mix(in srgb, var(--gold) 12%, var(--card)); border: 1px solid color-mix(in srgb, var(--gold) 45%, transparent); border-radius: var(--radius-sm); padding: var(--space-3) var(--space-4); margin-bottom: var(--space-4); font-size: var(--text-base); }
.anx .muted { color: var(--text-muted); font-size: var(--text-sm); }
/* KPI header */
.anx-kpis { display: grid; grid-template-columns: repeat(6, 1fr); gap: var(--space-3); margin-bottom: var(--space-4); }
.anx-kpi { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: var(--space-4); box-shadow: var(--shadow-sm); min-width: 0; }
.anx-kpi-num { font-size: var(--text-xl); font-weight: 800; letter-spacing: -0.02em; }
.anx-kpi-label { font-size: var(--text-sm); font-weight: 700; margin-top: 2px; }
.anx-kpi-sub { font-size: var(--text-xs); color: var(--text-muted); margin-top: 4px; line-height: 1.4; }
/* Sticky tab nav */
.anx-tabs { position: sticky; top: var(--space-2); z-index: 60; display: flex; gap: var(--space-2); overflow-x: auto; background: var(--chrome-glass); -webkit-backdrop-filter: var(--chrome-blur); backdrop-filter: var(--chrome-blur); border: 1px solid var(--border); border-radius: var(--radius); padding: var(--space-2); margin-bottom: var(--space-5); scrollbar-width: none; }
.anx-tabs::-webkit-scrollbar { display: none; }
.anx-tabs a { flex: 0 0 auto; text-decoration: none; color: var(--text-muted); font-size: var(--text-base); font-weight: 700; padding: var(--space-2) var(--space-4); border-radius: var(--radius-pill); transition: background var(--dur-fast) var(--ease-out), color var(--dur-fast) var(--ease-out); }
.anx-tabs a:hover { color: var(--text); background: var(--accent-soft); }
.anx-tabs a.on { color: var(--on-accent); background: var(--accent); }
.anx-tabpage { scroll-margin-top: 84px; margin-bottom: var(--space-6); }
.anx-tabtitle { font-size: var(--text-lg); margin: 0 0 var(--space-3); }
/* Cards */
.anx-card { background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: var(--space-5); margin-bottom: var(--space-4); box-shadow: var(--shadow-sm); }
.anx-card h2 { font-size: var(--text-md); margin: 0; }
.anx-card h3.subhead { font-size: var(--text-base); margin: var(--space-4) 0 var(--space-2); }
.anx-card-head { display: flex; justify-content: space-between; align-items: center; gap: var(--space-3); flex-wrap: wrap; margin-bottom: var(--space-2); }
.anx-controls { display: flex; gap: var(--space-2); flex-wrap: wrap; }
.anx-seg { display: inline-flex; border: 1px solid var(--border); border-radius: var(--radius-pill); overflow: hidden; background: var(--card); }
.anx-seg button { border: 0; background: transparent; color: var(--text-muted); font-size: var(--text-sm); font-weight: 700; padding: 6px 12px; cursor: pointer; font-family: inherit; }
.anx-seg button.on { background: var(--accent-soft); color: var(--text); }
.anx-seg button:hover { color: var(--text); }
/* Charts */
.anx-chart-wrap { position: relative; }
.anx-chart-wrap svg.chart { width: 100%; height: auto; display: block; }
.anx-chart-wrap .chart text.vallab { font-size: 11px; fill: var(--text-muted); font-weight: 600; }
.anx-chart-wrap .chart text.axis { font-size: 11px; fill: var(--text-subtle); }
.anx-chart-wrap .chart text.ytick { font-size: 11px; fill: var(--text-subtle); }
.anx-chart-wrap .chart line.grid { stroke: var(--grid); stroke-width: 1; }
.anx-chart-wrap .chart line.grid.base { stroke: var(--border); }
.anx-chart-wrap .chart .anx-zone { cursor: crosshair; }
.anx-tip { position: absolute; pointer-events: none; background: var(--tooltip-bg); color: var(--tooltip-fg); border: 1px solid var(--tooltip-border); border-radius: var(--tooltip-radius); padding: var(--tooltip-pad); font-size: var(--tooltip-fs); line-height: var(--tooltip-lh); box-shadow: var(--tooltip-shadow); white-space: nowrap; z-index: 5; transform: translate(-50%, -115%); }
.anx-legend { display: flex; gap: var(--space-4); flex-wrap: wrap; margin: var(--space-2) 0; font-size: var(--text-sm); color: var(--text-muted); }
.anx-leg { display: inline-flex; align-items: center; gap: 6px; }
.anx-swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
/* Tables */
/* Both wrapper classes must scroll internally: .anx-tablewrap (v2 helpers)
   and .tablewrap (the plain section helpers: breakdown, rank, stat and
   retention tables). .tablewrap previously had no rule anywhere, so its
   tables stretched the page on mobile. */
.anx-tablewrap, .anx .tablewrap { overflow-x: auto; -webkit-overflow-scrolling: touch; max-width: 100%; }
.anx table { border-collapse: collapse; width: 100%; font-size: var(--text-base); }
.anx th, .anx td { border: 1px solid var(--border); padding: 7px 10px; text-align: right; }
.anx th[scope=row], .anx thead th { text-align: left; background: var(--card-soft); }
.anx td { text-align: right; }
.anx-sortbtn { all: unset; cursor: pointer; font-weight: 700; font-size: inherit; color: inherit; display: inline-flex; align-items: center; gap: 4px; }
.anx-sortbtn:hover { color: var(--brand-blue); }
.anx-sortbtn:focus-visible { outline: 2px solid var(--brand-blue); outline-offset: 2px; border-radius: 4px; }
.anx-sort-arrow { font-size: 11px; color: var(--text-subtle); min-width: 12px; display: inline-block; }
th[aria-sort="ascending"] .anx-sort-arrow::after { content: "\\25B2"; }
th[aria-sort="descending"] .anx-sort-arrow::after { content: "\\25BC"; }
/* Funnel viz */
.anx-funnel { display: flex; flex-direction: column; gap: 6px; padding: var(--space-2) 0; }
.anx-fstep { display: grid; grid-template-columns: 130px 1fr; align-items: center; gap: var(--space-3); }
.anx-flabel { font-size: var(--text-base); font-weight: 700; text-align: right; }
.anx-ftrack { background: var(--card-soft); border-radius: var(--radius-sm); overflow: hidden; }
.anx-fbar { background: linear-gradient(90deg, var(--brand-blue), #60a5fa); border-radius: var(--radius-sm); padding: 10px 12px; color: #fff; font-weight: 800; font-size: var(--text-md); white-space: nowrap; transition: width var(--dur-med) var(--ease-out); }
.anx-fconv { display: flex; align-items: center; gap: 6px; margin-left: 142px; color: var(--win); font-size: var(--text-sm); font-weight: 700; }
/* Heatmaps */
.anx-heat td, .anx-heat th { text-align: center; min-width: 52px; }
.anx-heat th[scope=row] { text-align: left; }
.anx-heat .anx-heat-size { font-size: var(--text-xs); color: var(--text-muted); font-weight: 400; }
.anx-heat .anx-heat-na { color: var(--text-subtle); background: var(--card-soft); }
.anx .funnel-line { font-size: var(--text-base); margin: 0 0 var(--space-2); }
@media (max-width: 900px) { .anx-kpis { grid-template-columns: repeat(3, 1fr); } }
@media (max-width: 600px) {
  .anx-kpis { grid-template-columns: repeat(2, 1fr); }
  .anx-wrap { padding: var(--space-4) var(--space-3) var(--space-8); }
  .anx-card { padding: var(--space-4); }
  .anx-fstep { grid-template-columns: 1fr; gap: var(--space-1); }
  .anx-flabel { text-align: left; }
  .anx-fconv { margin-left: 0; }
  /* Compact tables: tighter cells, and long row labels (landing paths,
     feature event names) wrap instead of forcing a sideways scroll. */
  .anx th, .anx td { padding: 6px 8px; font-size: var(--text-sm); }
  .anx th[scope=row] { overflow-wrap: anywhere; }
  .anx thead th { overflow-wrap: break-word; }
  /* dashboard.css pins every thead th to white-space:nowrap, which defeats
     the wrapping above; headers must be allowed to wrap on phones. */
  .anx thead th { white-space: normal; }
  /* Heatmap row labels stay whole; that table scrolls sideways by design. */
  .anx-heat th[scope=row] { overflow-wrap: normal; }
  .anx-heat td { font-size: var(--text-xs); }
  .anx-heat td, .anx-heat th { min-width: 42px; }
  .anx-fbar { font-size: var(--text-base); padding: 8px 10px; }
  .anx-seg button { padding: 6px 9px; }
}
@media (prefers-reduced-motion: reduce) {
  .anx-fbar { transition: none; }
  .anx-tabs a { transition: none; }
}
"""

# ── Analytics v2 client JS (vanilla, no dependencies) ────────────────────────

_ANX_JS = """
(function () {
  "use strict";
  function fmt(n) { return Number(n).toLocaleString("en-US"); }

  /* Sticky tab nav: highlight the section in view. */
  var tabLinks = Array.prototype.slice.call(document.querySelectorAll("#anx-tabs a"));
  var pages = ["anx-overview", "anx-growth", "anx-engagement", "anx-revenue"]
    .map(function (id) { return document.getElementById(id); })
    .filter(Boolean);
  if ("IntersectionObserver" in window && tabLinks.length && pages.length) {
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) {
          tabLinks.forEach(function (t) {
            t.classList.toggle("on", t.getAttribute("href") === "#" + en.target.id);
          });
        }
      });
    }, { rootMargin: "-30% 0px -60% 0px" });
    pages.forEach(function (p) { obs.observe(p); });
  }

  /* Interactive charts: hover tooltips, range buttons, bar/line toggle. */
  /* One stacked-bar segment as a path, rounded only at the requested end
     (a rect's rx rounds all four corners and clamps to half the segment
     height, which turned short segments into floating pills). Radii clamp
     to the segment, mirroring _seg_path in the server renderer. */
  function segPath(x, y, w, h, rTop, rBot) {
    var rt = Math.max(0, Math.min(rTop, w / 2, h));
    var rb = Math.max(0, Math.min(rBot, w / 2, h - rt));
    var p = "M" + x.toFixed(1) + " " + (y + rt).toFixed(1);
    if (rt) p += "A" + rt.toFixed(1) + " " + rt.toFixed(1) + " 0 0 1 " + (x + rt).toFixed(1) + " " + y.toFixed(1);
    p += "L" + (x + w - rt).toFixed(1) + " " + y.toFixed(1);
    if (rt) p += "A" + rt.toFixed(1) + " " + rt.toFixed(1) + " 0 0 1 " + (x + w).toFixed(1) + " " + (y + rt).toFixed(1);
    p += "L" + (x + w).toFixed(1) + " " + (y + h - rb).toFixed(1);
    if (rb) p += "A" + rb.toFixed(1) + " " + rb.toFixed(1) + " 0 0 1 " + (x + w - rb).toFixed(1) + " " + (y + h).toFixed(1);
    p += "L" + (x + rb).toFixed(1) + " " + (y + h).toFixed(1);
    if (rb) p += "A" + rb.toFixed(1) + " " + rb.toFixed(1) + " 0 0 1 " + x.toFixed(1) + " " + (y + h - rb).toFixed(1);
    return p + "Z";
  }

  function renderChart(wrap, data, state) {
    var color = wrap.getAttribute("data-color") || "#3b82f6";
    var dark = wrap.getAttribute("data-color-dark") || color;
    var split = wrap.getAttribute("data-split") === "1";
    var unit = wrap.getAttribute("data-unit") || "";
    var n = data.length;
    var W = 680, H = 190;
    var padL = 40, padR = 10, padT = 26, padB = n > 15 ? 58 : 34;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    var maxv = 1;
    data.forEach(function (d) { if (d[1] > maxv) maxv = d[1]; });
    var slot = plotW / n;
    var s = '<svg viewBox="0 0 ' + W + " " + H + '" class="chart" role="img">';
    [0, 0.5, 1].forEach(function (frac) {
      var gy = padT + plotH * (1 - frac);
      s += '<line x1="' + padL + '" y1="' + gy.toFixed(1) + '" x2="' + (W - padR) +
        '" y2="' + gy.toFixed(1) + '" class="grid' + (frac === 0 ? " base" : "") + '"/>';
      s += '<text x="' + (padL - 6) + '" y="' + (gy + 3.5).toFixed(1) +
        '" text-anchor="end" class="ytick">' + Math.round(maxv * frac) + "</text>";
    });
    function cx(i) { return padL + i * slot + slot / 2; }
    function cy(v) { return padT + plotH - (v / maxv) * plotH; }
    if (state.type === "line") {
      function lineFor(idx, stroke) {
        var pts = data.map(function (d, i) { return cx(i).toFixed(1) + "," + cy(d[idx]).toFixed(1); });
        s += '<polyline points="' + pts.join(" ") + '" fill="none" stroke="' + stroke +
          '" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>';
        data.forEach(function (d, i) {
          s += '<circle cx="' + cx(i).toFixed(1) + '" cy="' + cy(d[idx]).toFixed(1) +
            '" r="3.5" fill="' + stroke + '"/>';
        });
      }
      if (split) {
        lineFor(2, dark);
        lineFor(1, color);
      } else {
        lineFor(1, color);
      }
    } else {
      var bw = Math.min(slot * 0.64, 48);
      data.forEach(function (d, i) {
        var v = d[1];
        var bh = Math.max((v / maxv) * plotH, v ? 2 : 0);
        var x = padL + i * slot + (slot - bw) / 2;
        var y = padT + plotH - bh;
        if (split) {
          var si = d[2], anon = d[3];
          var hSigned = v ? bh * si / v : 0;
          var hAnon = bh - hSigned;
          var base = padT + plotH;
          /* Segments meet flush at the seam: bottom segment rounds only
             at the baseline, top segment only at the top, a lone segment
             rounds both ends. Zero-height segments draw nothing. */
          if (si && hSigned > 0) {
            s += '<path d="' + segPath(x, base - hSigned, bw, hSigned, anon ? 0 : 3, 3) +
              '" fill="' + dark + '"/>';
          }
          if (anon && hAnon > 0) {
            s += '<path d="' + segPath(x, y, bw, hAnon, 3, si ? 0 : 3) +
              '" fill="' + color + '"/>';
          }
        } else {
          s += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw.toFixed(1) +
            '" height="' + bh.toFixed(1) + '" rx="3" fill="' + color + '"/>';
        }
        if (v) {
          s += '<text x="' + (x + bw / 2).toFixed(1) + '" y="' + (y - 6).toFixed(1) +
            '" text-anchor="middle" class="vallab">' + fmt(v) + "</text>";
        }
      });
    }
    var step = n > 15 ? 1 : Math.max(1, Math.floor(n / 12));
    data.forEach(function (d, i) {
      if (i % step !== 0 && i !== n - 1) return;
      var label = d[0];
      if (n > 15) {
        s += '<text x="' + cx(i).toFixed(1) + '" y="' + (H - 8) + '" text-anchor="end" class="axis" ' +
          'transform="rotate(-45 ' + cx(i).toFixed(1) + " " + (H - 8) + ')">' + label + "</text>";
      } else {
        s += '<text x="' + cx(i).toFixed(1) + '" y="' + (H - 14) + '" text-anchor="middle" class="axis">' +
          label + "</text>";
      }
    });
    data.forEach(function (d, i) {
      s += '<rect class="anx-zone" x="' + (padL + i * slot).toFixed(1) + '" y="' + padT +
        '" width="' + slot.toFixed(1) + '" height="' + plotH + '" fill="transparent" data-i="' + i + '"/>';
    });
    s += "</svg>";
    var old = wrap.querySelector("svg.chart");
    if (old) old.outerHTML = s;
    wrap._anxData = data;
    wrap._anxUnit = unit;
  }

  function initChart(wrap) {
    var raw = wrap.querySelector(".anx-chart-data");
    if (!raw) return;
    var full;
    try { full = JSON.parse(raw.textContent); } catch (e) { return; }
    if (!full.length) return;
    var chartId = wrap.getAttribute("data-chart");
    var controls = document.querySelector('[data-chart-controls="' + chartId + '"]');
    var state = { range: full.length, type: "bar" };
    var tip = wrap.querySelector(".anx-tip");

    function current() { return full.slice(-state.range); }
    function draw() { renderChart(wrap, current(), state); }

    if (controls) {
      controls.addEventListener("click", function (e) {
        var btn = e.target.closest("button");
        if (!btn) return;
        if (btn.hasAttribute("data-range")) {
          state.range = Math.min(parseInt(btn.getAttribute("data-range"), 10) || full.length, full.length);
          controls.querySelectorAll("[data-range]").forEach(function (b) {
            b.classList.toggle("on", b === btn);
          });
          draw();
        } else if (btn.hasAttribute("data-type")) {
          state.type = btn.getAttribute("data-type");
          controls.querySelectorAll("[data-type]").forEach(function (b) {
            b.classList.toggle("on", b === btn);
          });
          draw();
        }
      });
    }

    wrap.addEventListener("mousemove", function (e) {
      var zone = e.target.closest ? e.target.closest(".anx-zone") : null;
      if (!zone || !tip) { if (tip) tip.hidden = true; return; }
      var data = wrap._anxData || current();
      var d = data[parseInt(zone.getAttribute("data-i"), 10)];
      if (!d) { tip.hidden = true; return; }
      if (d.length > 3) {
        tip.textContent = d[0] + ": " + fmt(d[1]) + (wrap._anxUnit ? " " + wrap._anxUnit : "") +
          " · " + fmt(d[2]) + " signed in · " + fmt(d[3]) + " anonymous";
      } else {
        tip.textContent = d[0] + ": " + fmt(d[1]) + (wrap._anxUnit ? " " + wrap._anxUnit : "");
      }
      var rect = wrap.getBoundingClientRect();
      tip.style.left = (e.clientX - rect.left) + "px";
      tip.style.top = (e.clientY - rect.top) + "px";
      tip.hidden = false;
    });
    wrap.addEventListener("mouseleave", function () { if (tip) tip.hidden = true; });

    draw();
  }
  document.querySelectorAll(".anx-chart-wrap").forEach(initChart);

  /* Sortable tables: click a column header to sort asc/desc. */
  document.querySelectorAll("table[data-anx-sortable]").forEach(function (tbl) {
    var tbody = tbl.querySelector("tbody");
    if (!tbody) return;
    tbl.querySelectorAll("thead th").forEach(function (th, col) {
      var btn = th.querySelector(".anx-sortbtn");
      if (!btn) return;
      btn.addEventListener("click", function () {
        var dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
        tbl.querySelectorAll("thead th").forEach(function (h) { h.setAttribute("aria-sort", "none"); });
        th.setAttribute("aria-sort", dir);
        var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
        rows.sort(function (a, b) {
          var av = cellVal(a, col), bv = cellVal(b, col);
          if (av.num !== null && bv.num !== null) return dir === "ascending" ? av.num - bv.num : bv.num - av.num;
          var cmp = av.text.localeCompare(bv.text);
          return dir === "ascending" ? cmp : -cmp;
        });
        rows.forEach(function (r) { tbody.appendChild(r); });
      });
    });
    function cellVal(tr, col) {
      var cell = tr.children[col];
      var text = cell ? cell.textContent.trim() : "";
      var num = parseFloat(text.replace(/[^0-9.\\-]/g, ""));
      return { text: text, num: isNaN(num) ? null : num };
    }
  });
})();
"""


def _admin_portal_header() -> str:
    """The two-avenue admin portal shell, injected above this page.

    The viewer reached Analytics through the admin gate, so both
    avenues show; the scouting role label rides along when a scouting
    session also exists.
    """
    try:
        from dashboard_services.pages.admin_portal import build_portal_header
        from dashboard_services import scouting_auth as _sa

        return build_portal_header(
            active="analytics",
            viewer_name=("Owner" if _sa.is_owner() else
                         "Grader" if _sa.current_user() else ""),
            can_analytics=True,
            logout_href="/admin/scouting/logout" if _sa.current_user() else "")
    except Exception:
        return ""


@internal_bp.route("/admin/analytics")
def admin_analytics():
    if not is_admin():
        return redirect("/admin/login")
    try:
        from dashboard_services import analytics as _a

        dau = _a.dau_last_30_days()
        wau = _a.wau_last_12_weeks()
        signups = _a.signups_per_day()
        usage = _a.feature_usage_by_week(8)
        retention = _a.week_over_week_return()
        funnel = _a.funnel_last_30_days()
        has_events = _a.events_table_ready()
    except Exception:
        logger.exception("[analytics] admin page data failed")
        return Response(
            "<h1>Analytics unavailable</h1>"
            "<p>The stats page hit a database error. Check the server logs.</p>",
            status=500, mimetype="text/html",
        )

    dau_pairs = _a.fill_daily_dau(dau, 30, today=_a.ny_today())
    wau_pairs = _a.fill_weekly_gaps(wau, "week", "users", 12, today=_a.ny_today())
    signup_pairs = _a.fill_daily_gaps(signups, "date", "signups", 30)

    # Today's user breakdown: fetched separately so a failure here
    # can never take down the rest of the page.
    try:
        breakdown = _a.dau_breakdown()
        breakdown_paths = _a.one_and_done_top_paths(5)
    except Exception:
        logger.exception("[analytics] dau breakdown failed")
        breakdown = None
        breakdown_paths = []

    # Owner metrics: each fetched in isolation (same pattern as the
    # breakdown) so one failing query degrades only its own section.
    try:
        feature_ranking = _a.feature_usage_ranking()
    except Exception:
        logger.exception("[analytics] feature ranking failed")
        feature_ranking = None
    try:
        signed_in_retention = _a.account_retention()
    except Exception:
        logger.exception("[analytics] account retention failed")
        signed_in_retention = None
    try:
        traffic = _a.traffic_sources()
        landings = _a.top_landing_paths()
    except Exception:
        logger.exception("[analytics] traffic sources failed")
        traffic = None
        landings = None
    try:
        paywall = _a.paywall_summary()
    except Exception:
        logger.exception("[analytics] paywall summary failed")
        paywall = None
    try:
        cohort = _a.activation_cohort()
    except Exception:
        logger.exception("[analytics] activation cohort failed")
        cohort = None
    try:
        revenue = _a.revenue_summary()
    except Exception:
        logger.exception("[analytics] revenue summary failed")
        revenue = None
    try:
        signup_heatmap = _a.cohort_heatmap()
    except Exception:
        logger.exception("[analytics] cohort heatmap failed")
        signup_heatmap = None
    try:
        assistant = _a.assistant_summary()
    except Exception:
        logger.exception("[analytics] assistant summary failed")
        assistant = None

    empty_note = (
        "Event collection just started, so these charts fill in over the coming days. "
        "Signups come from the existing accounts table and are available now."
        if not has_events else ""
    )

    # Self-exclusion status: show what is filtering the numbers on this page.
    status_bits = []
    excluded_ids = sorted(_a.excluded_account_ids())
    if excluded_ids:
        status_bits.append(
            "Excluding account%s %s from all numbers below."
            % ("s" if len(excluded_ids) != 1 else "",
               ", ".join(str(i) for i in excluded_ids))
        )
    if session.get(ADMIN_SESSION_KEY):
        status_bits.append("Admin session: your visits are not recorded.")
    status_html = (
        '<p class="anx-sub anx-status">%s</p>' % " ".join(html.escape(b) for b in status_bits)
        if status_bits else ""
    )

    # KPI header: every value comes from data already fetched above; a
    # missing section degrades its card to "n/a", never invented data.
    ny_break = (breakdown or {}).get("ny") or {}

    def _kpi_num(v):
        return "n/a" if v is None else format(v, ",")

    paywall_pct = (paywall or {}).get("subscribed_pct")
    act_pct = (cohort or {}).get("pct_7d")
    kpi_cards = [
        (_kpi_num(ny_break.get("realistic_preview")), "Users today",
         "People who used the site today"),
        (_kpi_num(wau_pairs[-1][1]) if wau_pairs else "n/a", "Users this week",
         "So far this week"),
        (_kpi_num(sum(v for _, v in signup_pairs)), "Signups",
         "New accounts, last 30 days"),
        (_kpi_num((revenue or {}).get("active_pro_subscriptions")), "Active PRO",
         "Subscriptions right now"),
        (("%.1f%%" % paywall_pct) if paywall_pct is not None else "n/a",
         "Paywall to PRO",
         "Share of paywall viewers who went PRO, last 30 days"),
        (("%.1f%%" % act_pct) if act_pct is not None else "n/a",
         "Linked a league in 7 days",
         "% of new signups in last 30 days"),
    ]

    tab_overview = "".join([
        _chart_card("dau", "Users per day",
                    "Signed-in accounts plus visitors who viewed 2 or more "
                    "pages. Hover for values; switch range or chart type.",
                    dau_pairs, bar_color="#3b82f6", ranges=(14, 30),
                    allow_line=True, unit="users", split=True),
        _section("Users today, broken down",
                 _breakdown_html(breakdown, breakdown_paths),
                 "What the user count today is made of."),
    ])
    tab_growth = "".join([
        _chart_card("signups", "Signups per day",
                    "New accounts, last 30 days. "
                    "Hover for values; switch range.",
                    signup_pairs, bar_color="#f5a623", ranges=(14, 30),
                    unit="signups"),
        _section("Do new users come back?",
                 _cohort_heatmap_html(signup_heatmap),
                 "For each signup week, the share of those new users who "
                 "came back in each of the next 5 weeks. Weeks that have "
                 "not happened yet show as dashes."),
        _section("How fast new users link a league",
                 _activation_html(cohort),
                 "Accounts created in the last 30 days and how quickly "
                 "they linked their first league."),
        _section("Traffic sources", _traffic_html(traffic, landings),
                 "Where visits came from in the last 30 days. Direct "
                 "means no other site sent them here."),
    ])
    tab_engagement = "".join([
        _chart_card("wau", "Users per week",
                    "Signed-in accounts plus visitors who viewed 2 or more "
                    "pages, per week. Hover for values; switch range.",
                    wau_pairs, bar_color="#34c98e", ranges=(6, 12),
                    range_suffix="w", unit="users"),
        _section("Most used features (last 30 days)",
                 _feature_ranking_table(feature_ranking),
                 "Features ranked by how often they were used. Click a "
                 "column header to sort."),
        _section("Feature usage by week", _feature_heatmap_html(usage),
                 "How often each feature was used per week, last 8 weeks."),
        _section("Week-over-week return", _retention_table(retention),
                 "Share of each week's users who also used the site the week before."),
        _section("Returning signed-in users",
                 _retention_table(signed_in_retention)
                 if signed_in_retention is not None
                 else '<p class="muted">Returning user data unavailable.</p>',
                 "Same return rate, for signed-in accounts only, last 9 weeks."),
        _section("Assistant", _assistant_html(assistant),
                 "BR Assistant use this month. Chats are questions people "
                 "asked; proactive digests are counted separately."),
    ])
    tab_revenue = "".join([
        _section("From visitor to PRO", _funnel_viz(funnel),
                 "Totals for the last 30 days. Bar size shows how many "
                 "people reached each step."),
        _section("Paywalls", _paywall_html(paywall),
                 "Last 30 days. Shows how many people saw a paywall, "
                 "reached checkout, and went PRO."),
        _section("Revenue", _revenue_html(revenue),
                 "Last 30 days. Payment amounts are in Stripe."),
    ])

    tabs_html = (
        '<nav class="anx-tabs" id="anx-tabs" aria-label="Analytics sections">'
        '<a href="#anx-overview" class="on">Overview</a>'
        '<a href="#anx-growth">Growth</a>'
        '<a href="#anx-engagement">Engagement</a>'
        '<a href="#anx-revenue">Revenue</a></nav>'
    )

    def _tabpage(tab_id, title, inner):
        return (
            '<div class="anx-tabpage" id="%s"><h2 class="anx-tabtitle">%s</h2>%s</div>'
            % (tab_id, html.escape(title), inner)
        )

    body = (
        _kpi_cards(kpi_cards)
        + tabs_html
        + _tabpage("anx-overview", "Overview", tab_overview)
        + _tabpage("anx-growth", "Growth", tab_growth)
        + _tabpage("anx-engagement", "Engagement", tab_engagement)
        + _tabpage("anx-revenue", "Revenue", tab_revenue)
    )

    try:
        from zoneinfo import ZoneInfo
        _now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        _now_et = datetime.now(timezone.utc)
    _today = _a.ny_today()
    # Plain today line from the NY date; weekday/month names in English.
    today_label = "Today: %s" % _today.strftime("%A, %B %d, %Y").replace(" 0", " ")
    updated_label = "Updated %s ET" % _now_et.strftime("%I:%M %p").lstrip("0")
    page = (
        '<!DOCTYPE html><html lang="en"><head>'
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Product Analytics</title>'
        + THEME_BOOT_SCRIPT
        + '<link rel="stylesheet" href="/static/dashboard.css">'
        '<style>' + _ANX_CSS + '</style></head>'
        '<body class="anx"><div class="anx-wrap">'
        + _admin_portal_header()
        + '<header class="anx-head"><h1>Product Analytics</h1>'
        '<p class="anx-sub">' + html.escape(today_label) + '. ' + html.escape(updated_label) + '.</p></header>'
        + (('<div class="anx-notice">' + html.escape(empty_note) + '</div>') if empty_note else '')
        + status_html
        + body
        + '</div><script>' + _ANX_JS + '</script></body></html>'
    )
    return Response(page, mimetype="text/html")


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/ui_audit_bp.py: Local UI/UX audit hub -- only registered when ``UI_AUDIT=1``.
# ────────────────────────────────────────────────────────────────────────────

def _hub_body() -> str:
    # Lazy import: utils.ui_audit_fixture pulls pandas, which isn't installed
    # in the "Python lint & syntax" CI job. Only the ui-audit routes need it.
    from utils.ui_audit_fixture import (
        UI_AUDIT_LEAGUE_ID,
        _DEFAULT_PLATFORM,
        all_audit_hrefs,
        league_page_href,
    )

    public_links: list[tuple[str, str]] = []
    league_links: list[tuple[str, str]] = []
    for href, label in all_audit_hrefs():
        if href.startswith(f"/{_DEFAULT_PLATFORM}/"):
            league_links.append((href, label))
        else:
            public_links.append((href, label))

    def _section(title: str, links: list[tuple[str, str]]) -> str:
        rows = "".join(
            f'<li><a href="{html.escape(h)}">{html.escape(lbl)}</a>'
            f' <span class="ui-audit-path">{html.escape(h)}</span></li>'
            for h, lbl in links
        )
        return (
            f'<section class="card central ui-audit-section">'
            f'<div class="card-header"><h2>{html.escape(title)}</h2></div>'
            f'<div class="card-body"><ul class="ui-audit-links">{rows}</ul></div>'
            f"</section>"
        )

    dash = league_page_href("dashboard")
    return (
        '<style>'
        ".ui-audit-hero{margin:0 0 1rem;color:var(--text-muted);font-size:15px;line-height:1.5}"
        ".ui-audit-links{list-style:none;margin:0;padding:0;display:grid;gap:10px}"
        ".ui-audit-links a{font-weight:600}"
        ".ui-audit-path{display:block;font-size:13px;color:var(--text-muted);font-family:monospace}"
        ".ui-audit-actions{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 1.25rem}"
        ".ui-audit-actions .btn{min-height:44px}"
        "</style>"
        '<div class="ui-audit-hero">'
        "<p>Deterministic mock league <strong>UI Audit Dynasty</strong> "
        f"(<code>{UI_AUDIT_LEAGUE_ID}</code>) -- week 11, 10 teams, in-season. "
        "No live Sleeper calls.</p>"
        '<div class="ui-audit-actions">'
        f'<a class="btn btn-primary" href="{url_for("internal.bootstrap")}">'
        "Bootstrap signed-in session</a>"
        f'<a class="btn btn-secondary" href="{html.escape(dash)}">Open dashboard</a>'
        "</div></div>"
        + _section("Public & account pages", public_links)
        + _section("League pages (mock data)", league_links)
    )


@internal_bp.route("/ui-audit")
def hub():
    from utils.ui_audit_fixture import ui_audit_enabled

    if not ui_audit_enabled():
        return ("UI audit mode is off. Set UI_AUDIT=1 and restart.", 404)
    from app import render_page

    body = _hub_body()
    return render_page(
        "UI Audit Hub",
        None,
        "",
        body,
        description="Local UI/UX walkthrough catalog for BR Fantasy.",
    )


@internal_bp.route("/ui-audit/bootstrap")
def bootstrap():
    from utils.ui_audit_fixture import (
        bootstrap_viewer_session,
        league_page_href,
        ui_audit_enabled,
    )

    if not ui_audit_enabled():
        return ("UI audit mode is off.", 404)
    bootstrap_viewer_session(session)
    session.modified = True
    nxt = request.args.get("next") or league_page_href("dashboard")
    if not nxt.startswith("/"):
        nxt = league_page_href("dashboard")
    return redirect(nxt)
