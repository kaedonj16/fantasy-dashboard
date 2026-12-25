"""
League info pages: standings, waivers, weekly recap, and the scout redirect.

Routes:
    /<platform>/<season>/<league_id>/standings   (page_standings)
    /api/standings-week                           (api_standings_week)
    /<platform>/<season>/<league_id>/waivers      (page_waivers)
    /<platform>/<season>/<league_id>/recap        (page_recap)
    /<platform>/<season>/<league_id>/scout        (redirect to the Matchups scout tab)

Extracted from app.py to reduce monolith size. App.py internals are reached via
the lazy shims below so importing the blueprint at start-up stays free of a
circular import -- the real functions are only fetched when a request is served.
Page builders that have already been extracted into service modules are imported
directly.
"""
from __future__ import annotations

import hashlib
import html
import logging
import threading
import time
from datetime import datetime

from flask import Blueprint, abort, jsonify, redirect, request, session, url_for

from dashboard_services.pages.autopilot_page import build_autopilot_body
from dashboard_services.pages.waivers_page import build_waivers_body

logger = logging.getLogger(__name__)

league_pages_bp = Blueprint("league_pages", __name__)


# ── Lazy shims to app.py internals (resolved at request time) ─────────────────

def render_page(*args, **kwargs):
    from app import render_page as _fn
    return _fn(*args, **kwargs)

def get_league_ctx_from_cache(*args, **kwargs):
    from app import get_league_ctx_from_cache as _fn
    return _fn(*args, **kwargs)

def get_viewer_session_for_league(*args, **kwargs):
    from app import get_viewer_session_for_league as _fn
    return _fn(*args, **kwargs)


def _resolve_page_viewer(ctx, platform, league_id, season) -> None:
    """Re-resolve the session viewer for THIS league before the shell
    stamps window._viewerRid.

    The cached-body pages below never build a ctx on the request
    thread when the page HTML is warm, so the session keeps whatever
    roster id a previously visited league left in it, and the shell
    stamps that foreign id as this league's viewer (Kaedon,
    2026-12-22: the Blackedraw recap highlighted Make Kamaraca --
    roster 5, his team id in an ESPN league -- instead of his own
    reg season warriors, roster 1, whose stored link was correct all
    along). Resolving here also clears a stale id when the account
    has no team in this league. No-op without a warm ctx: the
    background build resolves on its own paths and the follow-up poll
    request runs this again.
    """
    try:
        if ctx:
            get_viewer_session_for_league(
                ctx.get("users") or [], ctx.get("rosters") or [],
                platform, league_id, season)
    except Exception:
        logger.debug("[page-viewer] resolve failed", exc_info=True)

def get_league(*args, **kwargs):
    from app import get_league as _fn
    return _fn(*args, **kwargs)

def build_recap_body(*args, **kwargs):
    from app import build_recap_body as _fn
    return _fn(*args, **kwargs)

def _fill_activity_section_async(*args, **kwargs):
    from app import _fill_activity_section_async as _fn
    return _fn(*args, **kwargs)


def ensure_weekly_bits(*args, **kwargs):
    from app import ensure_weekly_bits as _fn
    return _fn(*args, **kwargs)


def build_commissioner_body(*args, **kwargs):
    from app import build_commissioner_body as _fn
    return _fn(*args, **kwargs)

def get_available_history_seasons(*args, **kwargs):
    from app import get_available_history_seasons as _fn
    return _fn(*args, **kwargs)

def get_model_value_table_cached(*args, **kwargs):
    from app import get_model_value_table_cached as _fn
    return _fn(*args, **kwargs)

def _serve_cached_or_background(*args, **kwargs):
    from app import _serve_cached_or_background as _fn
    return _fn(*args, **kwargs)

def get_page_html_from_cache(*args, **kwargs):
    from app import get_page_html_from_cache as _fn
    return _fn(*args, **kwargs)

def store_page_html(*args, **kwargs):
    from app import store_page_html as _fn
    return _fn(*args, **kwargs)

def _build_tour_mock_df_weekly(*args, **kwargs):
    from app import _build_tour_mock_df_weekly as _fn
    return _fn(*args, **kwargs)

def _build_offseason_standings_body(*args, **kwargs):
    from app import _build_offseason_standings_body as _fn
    return _fn(*args, **kwargs)

def build_standings_body(*args, **kwargs):
    from app import build_standings_body as _fn
    return _fn(*args, **kwargs)

def build_standings_as_of_week(*args, **kwargs):
    from app import build_standings_as_of_week as _fn
    return _fn(*args, **kwargs)

def _standings_week_panels_cached(*args, **kwargs):
    from app import _standings_week_panels_cached as _fn
    return _fn(*args, **kwargs)

def _standings_available_weeks(*args, **kwargs):
    from app import _standings_available_weeks as _fn
    return _fn(*args, **kwargs)

def _standings_panels(*args, **kwargs):
    from app import _standings_panels as _fn
    return _fn(*args, **kwargs)

def _use_offseason_standings(ctx) -> bool:
    from app import _use_offseason_standings as _fn
    return _fn(ctx)


@league_pages_bp.route("/<platform>/<int:season>/<league_id>/standings")
def page_standings(platform: str, season: int, league_id: str):
    # The standings body carries no viewer-valued data (the one viewer-gated
    # piece, the playoff-rules confirm note, is rendered hidden and revealed
    # client-side from window._viewerRid), so it is safe to cache per league
    # and serve through the Teams/Activity cached-or-background pattern: a
    # warm body serves instantly, a cold one builds in the background while
    # the client polls a skeleton.
    def _build() -> str:
        ctx = get_league_ctx_from_cache(platform, league_id, season)
        # Before any games are on this week's slate the in-season standings
        # are all 0-0, so show the populated value-based layout. It switches
        # to in-season automatically once a regular-season game is scheduled
        # this NFL week, not only after the first week finalizes.
        if _use_offseason_standings(ctx):
            return _build_offseason_standings_body(ctx)
        return build_standings_body(ctx)

    # Cache first: a warm page body serves as-is (30-min TTL) instead of
    # re-rendering on every load. The viewer probe still runs on the hit
    # path so the shell stamps this league's viewer id (see
    # _resolve_page_viewer); the probe is cache-only and never builds.
    _cached = get_page_html_from_cache(platform, season, league_id, "standings")
    if _cached:
        _hit_ctx = get_league_ctx_from_cache(platform, league_id, season,
                                             allow_build=False)
        _resolve_page_viewer(_hit_ctx, platform, league_id, season)
        return render_page("BR Fantasy Standings", league_id, "standings", _cached, platform, season)

    # Warm tier (the Teams pattern the cached-or-background helper lacks):
    # when a ctx is already available without a build (local cache, Redis,
    # or the stale window), the body build is cheap, so serve it inline and
    # populate the page cache instead of making the reader poll a skeleton.
    # The best-effort probe returns {} on a true cold league (and kicks the
    # background warm), which falls through to the background path below.
    _warm_ctx = get_league_ctx_from_cache(platform, league_id, season,
                                          allow_build=False)
    _resolve_page_viewer(_warm_ctx, platform, league_id, season)
    if _warm_ctx:
        body = _build()
        store_page_html(platform, season, league_id, "standings", body)
        return render_page("BR Fantasy Standings", league_id, "standings", body, platform, season)

    return _serve_cached_or_background(
        platform, season, league_id, "standings",
        "BR Fantasy Standings", "standings", _build, "Loading standings")


@league_pages_bp.route("/api/standings-week")
def api_standings_week():
    """Re-render the standings/power panels as they stood through a
    chosen finalized week, for the standings page week-selector."""
    platform = request.args.get("platform", "sleeper")
    league_id = request.args.get("league_id", "")
    try:
        season = int(request.args.get("season", 0))
        week = int(request.args.get("week", 0))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "bad params"}), 400
    if not league_id or week <= 0:
        return jsonify({"ok": False, "error": "missing params"}), 400
    try:
        # Cache-only ctx: a week-selector click must never trigger a full
        # league build on this thread. A cold ctx answers pending (the
        # getter kicks a background warm; the client keeps the current
        # panels on a non-ok response), and the panels themselves are
        # memoized per ctx build, so a repeat click is a cache hit.
        ctx = get_league_ctx_from_cache(platform, league_id, season,
                                        allow_build=False)
        if not ctx:
            return jsonify({"ok": False, "pending": True})
        panels = _standings_week_panels_cached(
            ctx, platform, season, league_id, week)
        return jsonify({
            "ok": True,
            "week": week,
            "standings_html": panels["standings"],
            "power_html": panels["power"],
            "tiles_html": panels.get("tiles", ""),
            "shares_html": panels["shares"],
        })
    except Exception as e:
        logger.warning("[standings-week] render failed: %s", e, exc_info=True)
        return jsonify({"ok": False, "error": "render failed"}), 500


@league_pages_bp.route("/<platform>/<int:season>/<league_id>/waivers")
def page_waivers(platform: str, season: int, league_id: str):
    # The waivers body is a league-generic shell (all data loads client-side
    # per viewer); the only ctx read in the builder is the is_best_ball
    # boolean. Serve the cached shell when present, and on a miss use a
    # best-effort ctx so a cold league never blocks this route on a full
    # context build: allow_build=False serves a warm/stale ctx (or {} while
    # a background warm runs). With {} the Start/Sit tab shows until the
    # client learns the format, the accepted cold best-ball flash.
    cached = get_page_html_from_cache(platform, season, league_id, "waivers")
    if cached:
        return render_page("BR Fantasy Waivers", league_id, "waivers", cached, platform, season)
    ctx = get_league_ctx_from_cache(platform, league_id, season, allow_build=False)
    if not ctx:
        # No usable ctx and no cached shell: this league has never loaded
        # here, so serving a blind shell would also mask a league that
        # cannot load at all. One light league fetch (the context build's
        # own first call) separates cold-but-loadable from provider-down:
        # an outage raises ProviderUnavailableError, which the app
        # errorhandler maps to the branded 503 this page has always
        # returned on provider failure. A healthy fetch also supplies the
        # league dict the shell reads for is_best_ball, so the format is
        # known before the shell is cached below.
        _league = get_league(platform, league_id, season)
        if _league:
            ctx = {"league": _league}
    body = build_waivers_body(platform, season, league_id, ctx)
    if ctx:
        # Only cache once the format is known (a warm ctx), so a best-ball
        # league's shell is never cached with the Start/Sit tab visible.
        store_page_html(platform, season, league_id, "waivers", body)
    return render_page("BR Fantasy Waivers", league_id, "waivers", body, platform, season)


@league_pages_bp.route("/<platform>/<int:season>/<league_id>/autopilot")
def page_autopilot(platform: str, season: int, league_id: str):
    # Real Phase 1 page: stored settings, the live plan, the real
    # roster, and the audit log for the acting account's league. Gated
    # by autopilot_access (PRO + usable ESPN league).
    #
    # League chooser (Kaedon, 2026-12-21): a signed-in user who fails
    # the gate no longer hits a plain 404 (or, from nav, the paywall)
    # blind. The split entry state decides: PRO with exactly one
    # usable ESPN league elsewhere redirects straight to it; everyone
    # else signed in gets the chooser as the page state (2+ leagues,
    # the Add state at 0, the PRO · ESPN title for non-PRO). Signed
    # out stays a plain 404 so the surface does not exist publicly,
    # as does a non-PRO user landing on their one usable ESPN
    # league's own Autopilot URL (nav gives them the paywall there).
    from dashboard_services import autopilot_store as store
    from dashboard_services.autopilot_preview import autopilot_access

    account_id = session.get("account_id")
    if not account_id:
        abort(404)
    if not autopilot_access(account_id, platform, league_id, season):
        from dashboard_services.autopilot_chooser import (
            autopilot_url,
            chooser_page_body,
        )
        from dashboard_services.autopilot_preview import autopilot_entry_state

        state = autopilot_entry_state(account_id, platform, league_id, season)
        origin = (platform, season, league_id)
        if state.get("is_pro") and state.get("count") == 1:
            return redirect(autopilot_url(state["leagues"][0], origin=origin))
        if (
            platform.lower() == "espn"
            and not state.get("is_pro")
            and state.get("count") == 1
            and str(state["leagues"][0]["league_id"]) == str(league_id)
        ):
            abort(404)
        body = chooser_page_body(state, origin=origin)
        return render_page(
            "BR Fantasy Autopilot", league_id, "autopilot", body, platform, season)
    # Return context: the chooser is Autopilot-only, so a pick that
    # lands here from another league carries ?ap_from=; the page
    # offers a way back and, after rendering, the origin league is
    # restored as the session's last-active league (render_page
    # records this page's league as it does for every league page).
    _ap_from = None
    try:
        from dashboard_services.autopilot_chooser import parse_ap_from

        _ap_from = parse_ap_from(request.args.get("ap_from"))
    except Exception:
        _ap_from = None
    ctx = get_league_ctx_from_cache(platform, league_id, season, allow_build=False) or {}
    data: dict = {
        "settings": store.get_settings(account_id, platform, league_id, season),
        "kill_switch": store.get_kill_switch(account_id),
        "audit": store.list_audit(account_id, platform, league_id, season, limit=25),
        "roster": [],
        "plan": None,
        "plan_status": "",
        "plan_error": None,
    }
    settings = data["settings"]
    # Return context from the chooser (?ap_from=): the origin league's
    # name, resolved from the account's own league list when possible.
    if _ap_from:
        _ret = {"platform": _ap_from[0], "season": _ap_from[1],
                "league_id": _ap_from[2], "name": ""}
        try:
            from dashboard_services.accounts import list_user_leagues

            for _row in list_user_leagues(int(account_id)) or []:
                if (
                    str(_row.get("platform") or "").lower() == _ret["platform"]
                    and str(_row.get("league_id") or "") == _ret["league_id"]
                    and int(_row.get("season") or 0) == _ret["season"]
                ):
                    _ret["name"] = str(_row.get("name") or "")
                    break
        except Exception:
            pass
        data["return_league"] = _ret
    # Other usable leagues on the account: drives the guardrails
    # "Apply to all my leagues" action (the button renders only when
    # there is at least one other league to copy to).
    try:
        from dashboard_services.autopilot_preview import other_usable_leagues

        data["other_leagues"] = len(other_usable_leagues(
            account_id, platform, league_id, season))
    except Exception:
        data["other_leagues"] = 0
    # Waiver cascades for the current week (Phase 1.5): the queue
    # renders their proposed steps, placed claims, and outcomes.
    try:
        data["cascades"] = store.list_cascades(
            account_id, platform, league_id, season)
    except Exception:
        data["cascades"] = []
    # Next scheduled run (Thu/Sun windows from autopilot_schedule, the
    # single source of truth shared with render.yaml's cron services).
    try:
        from dashboard_services import autopilot_schedule

        data["next_run_label"] = autopilot_schedule.next_run_label()
    except Exception:
        data["next_run_label"] = None
    # Fresh roster read (best effort): feeds the protected-players
    # editor and the team identity even when no plan is built.
    state = None
    try:
        from dashboard_services.providers import espn_writes

        state = espn_writes.read_lineup_state(account_id, league_id, season)
        data["roster"] = state["entries"]
        data["team_name"] = state["team_name"]
        data["scoring_period"] = state["scoring_period_id"]
    except Exception as exc:
        data["plan_error"] = str(exc)
    # Plan: reuse the open plan, or build one on load when the league
    # is on and runnable (plan Step 3 trigger). The builder persists
    # and audits; a failed build surfaces honestly on the page.
    if (
        settings["mode"] != "off"
        and not settings["paused"]
        and not data["kill_switch"]
        and data["plan_error"] is None
    ):
        open_plan = store.get_open_plan(account_id, platform, league_id, season)
        if open_plan is not None:
            data["plan"] = open_plan
            data["plan_status"] = "planned" if open_plan.get("swaps") else "no_moves"
            data["scoring_period"] = open_plan["scoring_period"]
        else:
            try:
                from dashboard_services import autopilot_plan

                built = autopilot_plan.build_plan(
                    account_id, platform, league_id, season
                )
                data["plan_status"] = built.get("status") or ""
                if built.get("plan"):
                    data["plan"] = built["plan"]
                    data["scoring_period"] = built["plan"]["scoring_period"]
            except Exception as exc:
                logger.warning("autopilot page plan build failed", exc_info=True)
                data["plan_error"] = str(exc)
    body = build_autopilot_body(platform, season, league_id, ctx, data)
    rendered = render_page("BR Fantasy Autopilot", league_id, "autopilot", body, platform, season)
    if _ap_from:
        # Autopilot-only pick: restore the origin league as the
        # session's last-active league (render_page just recorded
        # this page's league, as it does for every league page), so
        # league context outside Autopilot never moved.
        try:
            session["last_league_id"] = _ap_from[2]
            session["last_platform"] = _ap_from[0]
            session["last_season"] = _ap_from[1]
            session["_last_active_league_key"] = (
                f"{_ap_from[0]}:{_ap_from[2]}:{_ap_from[1]}")
            from dashboard_services.accounts import set_last_active_league

            set_last_active_league(
                int(account_id), _ap_from[0], _ap_from[2], _ap_from[1])
        except Exception:
            logger.debug("autopilot ap_from restore failed", exc_info=True)
    return rendered


@league_pages_bp.route("/<platform>/<int:season>/<league_id>/scout")
def page_scout(platform: str, season: int, league_id: str):
    # Scout Report lives as a tab on the Matchups page, not its own page.
    # Redirect (keeps old links/bookmarks working) to that tab.
    return redirect(
        url_for("page_weekly", platform=platform, season=season, league_id=league_id)
        + "?tab=scout"
    )


# ── Weekly recap ──────────────────────────────────────────────────────────────

@league_pages_bp.route("/<platform>/<int:season>/<league_id>/recap")
def page_recap(platform: str, season: int, league_id: str):
    try:
        week = int(request.args.get("week") or 0) or None
    except (ValueError, TypeError):
        week = None

    def _build() -> str:
        ctx = get_league_ctx_from_cache(platform, league_id, season)
        # Reuse the same normalized historical lineups and authoritative
        # scoring as Matchups. This cached league-level hydrate avoids
        # per-team/player calls.
        ensure_weekly_bits(ctx)
        # Generic body: no session reads, no viewer data, no premium AI
        # column, no inline activity sweep (see build_recap_body). The
        # per-viewer pieces are filled client-side from the section APIs
        # below, so this body is safe to cache per league.
        return build_recap_body(ctx, selected_week=week, generic=True)

    # League name for the OG tags only: best-effort, never a blocking build.
    ctx = get_league_ctx_from_cache(platform, league_id, season, allow_build=False)
    _resolve_page_viewer(ctx, platform, league_id, season)
    league_name = html.escape((ctx.get("league") or {}).get("name") or "Fantasy League")
    week_label = f"Week {week} Recap" if week else "Weekly Recap"
    page_url = request.url
    base_url = request.host_url.rstrip("/")
    week_param = f"?week={week}" if week else ""
    og_image = f"{base_url}/{platform}/{season}/{league_id}/recap/og.png{week_param}"
    if week_param:
        og_image += f"&v={int(time.time()) // 3600}"
    else:
        og_image += f"?v={int(time.time()) // 3600}"
    og_tags = (
        f"<meta property='og:title' content='{week_label} - {league_name} | BR Fantasy'>"
        f"<meta property='og:description' content='Weekly fantasy football recap: scoreboard, highlights, and AI analysis.'>"
        f"<meta property='og:image' content='{og_image}'>"
        f"<meta property='og:image:width' content='1200'>"
        f"<meta property='og:image:height' content='630'>"
        f"<meta property='og:type' content='website'>"
        f"<meta property='og:url' content='{html.escape(page_url)}'>"
        f"<meta name='twitter:card' content='summary_large_image'>"
        f"<meta name='twitter:title' content='{week_label} - {league_name} | BR Fantasy'>"
        f"<meta name='twitter:description' content='Weekly fantasy football recap: scoreboard, highlights, and AI analysis.'>"
        f"<meta name='twitter:image' content='{og_image}'>"
    )
    return _serve_cached_or_background(
        platform, season, league_id, f"recap:{week or 'latest'}",
        "Weekly Recap", "recap", _build, "Loading weekly recap",
        og_tags=og_tags)


def _recap_snapshot() -> dict:
    """Session values the recap builder needs, captured on the request
    thread (the builder itself never reads the session).

    ``account_id`` rides along because the builder's premium gate keys
    off the Google account: the shared viewer body below is cached
    under a digest of this snapshot, so every identity the build can
    consult must be captured here -- otherwise the first builder's
    account silently decides the premium AI column for every viewer
    whose snapshot collides with his."""
    return {
        "viewer_roster_id": session.get("viewer_roster_id"),
        "viewer_username": session.get("viewer_username"),
        "viewer_user_id": session.get("viewer_user_id"),
        "account_id": session.get("account_id"),
    }


# ── Shared viewer recap body ─────────────────────────────────────────────
# The three section APIs below used to each run the FULL build_recap_body
# and extract only their own marked sections, so one recap page load paid
# for three identical viewer builds (each re-running the standings caps,
# the next-week ctx build and the AI recap payload). The viewer body is
# now built ONCE per (league, week, viewer) and kept ~5 minutes in the
# page store; every section API extracts from that single build.
#
# The variant follows the ctx, not the endpoint: while the activity
# sweep is still pending, the shared build defers it (the activity API
# keeps answering pending and kicking the background fill, exactly as
# before); once the sweep lands, the shared build is the full body. The
# full body's ai / upnext / myteam / toggle sections are byte-identical
# to the deferred build's -- defer_activity gates only the activity
# section -- so sharing one build changes no rendered output.
_RECAP_VIEWER_BODY_TTL = 300.0
_RECAP_VIEWER_LOCKS: dict = {}
_RECAP_VIEWER_LOCKS_GUARD = threading.Lock()


def _recap_viewer_body_key(week, snapshot, variant: str) -> str:
    # Every identity field the build consults is in the digest --
    # including account_id, which the premium gate reads -- so a body
    # is only ever shared between viewers with the same premium outcome.
    raw = "|".join(str((snapshot or {}).get(k) or "") for k in
                   ("viewer_user_id", "viewer_username", "viewer_roster_id",
                    "account_id"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"recap-viewer:{week or 'latest'}:{variant}:{digest}"


def _recap_viewer_body(ctx, platform, season, league_id, week, snapshot) -> str:
    """The one viewer recap body for this (league, week, viewer), built
    at most once per ~5 minutes; concurrent section calls for the same
    viewer serialize on a per-key lock so the page's three section
    requests still trigger a single build."""
    variant = "full" if ctx.get("activity_df") is not None else "defer"
    key = _recap_viewer_body_key(week, snapshot, variant)
    cached = get_page_html_from_cache(platform, season, league_id, key,
                                       ttl=_RECAP_VIEWER_BODY_TTL)
    if cached is not None:
        return cached
    lock_key = f"{platform}:{season}:{league_id}:{key}"
    with _RECAP_VIEWER_LOCKS_GUARD:
        if len(_RECAP_VIEWER_LOCKS) > 256:
            _RECAP_VIEWER_LOCKS.clear()
        lock = _RECAP_VIEWER_LOCKS.setdefault(lock_key, threading.Lock())
    with lock:
        cached = get_page_html_from_cache(platform, season, league_id, key,
                                          ttl=_RECAP_VIEWER_BODY_TTL)
        if cached is not None:
            return cached
        body = build_recap_body(ctx, selected_week=week,
                                viewer_snapshot=snapshot,
                                defer_activity=(variant == "defer"))
        store_page_html(platform, season, league_id, key, body)
        return body


def _recap_section_params():
    platform = request.args.get("platform", "sleeper")
    league_id = request.args.get("league_id", "")
    try:
        season = int(request.args.get("season", 0))
        week = int(request.args.get("week") or 0) or None
    except (TypeError, ValueError):
        return None
    if not league_id or not season:
        return None
    return platform, season, league_id, week


def _extract_marked(body: str, name: str) -> str:
    start = f"<!--recap-{name}-start-->"
    end = f"<!--recap-{name}-end-->"
    if start not in body or end not in body:
        return ""
    return body.split(start, 1)[1].split(end, 1)[0]


def _private_json(payload, status=200):
    resp = jsonify(payload)
    resp.status_code = status
    # Per-viewer section HTML: never store it in a shared or league cache.
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


@league_pages_bp.route("/api/recap-ai-column")
def api_recap_ai_column():
    """Per-viewer Weekly Story + Up Next sections for the cached recap body.

    Cache-only in spirit: a cold league ctx answers pending (the getter's
    best-effort path kicks a background warm) instead of blocking on a
    build. The response is built for this request's viewer (premium gate
    from the session snapshot) and is never cached league-keyed.
    """
    params = _recap_section_params()
    if params is None:
        return _private_json({"ready": False, "error": "bad params"}, 400)
    platform, season, league_id, week = params
    ctx = get_league_ctx_from_cache(platform, league_id, season, allow_build=False)
    if not ctx:
        return _private_json({"ready": False, "pending": True})
    try:
        ensure_weekly_bits(ctx)
        # Shared viewer body: built once per (league, week, viewer) and
        # reused by all three section APIs. While the activity sweep is
        # pending the shared build defers it, so this endpoint still
        # never pays the transactions sweep for the story sections.
        body = _recap_viewer_body(ctx, platform, season, league_id, week,
                                  _recap_snapshot())
    except Exception as e:
        logger.warning("[recap-ai-column] render failed: %s", e, exc_info=True)
        return _private_json({"ready": False, "error": "render failed"}, 500)
    return _private_json({
        "ready": True,
        "story_html": _extract_marked(body, "ai"),
        "upnext_html": _extract_marked(body, "upnext"),
    })


@league_pages_bp.route("/api/recap-activity")
def api_recap_activity():
    """League Activity section for the cached recap body.

    While the ctx's deferred activity sweep is still pending, kick the
    bounded background fill (the same helper since-last-visit uses) and
    answer pending; once it lands, extract the rendered section from a
    viewer-built body. The section itself is league-generic, but it is
    served per request and never stored in a league-keyed cache.
    """
    params = _recap_section_params()
    if params is None:
        return _private_json({"ready": False, "error": "bad params"}, 400)
    platform, season, league_id, week = params
    ctx = get_league_ctx_from_cache(platform, league_id, season, allow_build=False)
    if not ctx:
        return _private_json({"ready": False, "pending": True})
    if ctx.get("activity_df") is None:
        _fill_activity_section_async(platform, league_id, season)
        return _private_json({"ready": False, "pending": True})
    try:
        ensure_weekly_bits(ctx)
        # activity_df is present here (the pending gate above), so the
        # shared viewer body is the full build this endpoint extracts
        # from -- the same single build the other section APIs use.
        body = _recap_viewer_body(ctx, platform, season, league_id, week,
                                  _recap_snapshot())
    except Exception as e:
        logger.warning("[recap-activity] render failed: %s", e, exc_info=True)
        return _private_json({"ready": False, "error": "render failed"}, 500)
    return _private_json({
        "ready": True,
        "html": _extract_marked(body, "activity"),
    })


@league_pages_bp.route("/api/recap-my-team")
def api_recap_my_team():
    """Per-viewer League / My Team toggle + My Team view for the cached
    recap body.

    The toggle and the personal view exist only when this request's
    viewer has a team in the league: the viewer build renders both (the
    hero control between the recap-toggle markers, the view between the
    recap-myteam markers) and this endpoint returns them for the client
    to inject. ``has_team`` is false whenever the viewer build produced
    no view (anonymous, unlinked, or another league's team), and the
    client then drops its slot and shows no toggle. Cache-only like the
    other section APIs; the response is per-viewer and never cached.
    """
    params = _recap_section_params()
    if params is None:
        return _private_json({"ready": False, "error": "bad params"}, 400)
    platform, season, league_id, week = params
    ctx = get_league_ctx_from_cache(platform, league_id, season, allow_build=False)
    if not ctx:
        return _private_json({"ready": False, "pending": True})
    try:
        ensure_weekly_bits(ctx)
        # Shared viewer body (see _recap_viewer_body): the My Team view
        # reads lineups and standings, not the transactions sweep, and
        # the shared build defers the sweep while it is still pending.
        body = _recap_viewer_body(ctx, platform, season, league_id, week,
                                  _recap_snapshot())
    except Exception as e:
        logger.warning("[recap-my-team] render failed: %s", e, exc_info=True)
        return _private_json({"ready": False, "error": "render failed"}, 500)
    view_html = _extract_marked(body, "myteam")
    return _private_json({
        "ready": True,
        "has_team": bool(view_html),
        "html": view_html,
        "toggle_html": _extract_marked(body, "toggle") if view_html else "",
    })


# ── Advanced metrics leaderboard ──────────────────────────────────────────────

@league_pages_bp.route("/metrics")
@league_pages_bp.route("/<platform>/<int:season>/<league_id>/metrics")
def page_advanced_metrics(platform: str = None, season: int = None, league_id: str = None):
    """Premium Advanced Metrics leaderboard page."""
    from dashboard_services.pages.advanced_metrics_page import build_advanced_metrics_body
    from data_building.advanced_metrics import LEADERBOARD_METRICS
    from dashboard_services.subscriptions import has_premium_for_viewer
    has_premium = has_premium_for_viewer(
        session.get("viewer_username"), session.get("viewer_user_id"),
        league_id, platform or "sleeper", season,
    )
    body = build_advanced_metrics_body(
        has_premium, LEADERBOARD_METRICS, league_id, season, platform,
        is_guest=not session.get("viewer_username"),
    )
    # Crawler-visible content below the board (AdSense audit, 2026-12-24):
    # the board's rows are client-loaded, so the served HTML carried an
    # empty table to crawlers. Append a server-rendered snapshot of the
    # default metric's real leaderboard plus the metrics explainer.
    # Fail-soft: any failure still serves the explainer prose, and the
    # snapshot table is omitted rather than rendered empty.
    try:
        from dashboard_services.pages.advanced_metrics_page import (
            build_metrics_seo_section)
        _seo_rows = []
        _seo_season = None
        try:
            from data_building.advanced_metrics import get_metric_leaderboard
            # Over-fetch: the read drops unresolved rows, so pull extra
            # rows to leave the builder a full top 25 after filtering.
            _seo_rows = get_metric_leaderboard(
                "expected_ppr_per_game", limit=50) or []
            for _r in _seo_rows:
                if isinstance(_r, dict) and _r.get("season"):
                    _seo_season = int(_r["season"])
                    break
        except Exception:
            _seo_rows = []
        body = body + build_metrics_seo_section(_seo_rows, _seo_season)
    except Exception:
        pass
    # When a shared graph link is opened (?graph=1&gx=&gy=...), give it a rich
    # social preview whose image is a server-rendered screenshot of that graph.
    og_tags = ""
    if request.args.get("graph") == "1":
        gx = request.args.get("gx") or ""
        gy = request.args.get("gy") or ""
        def _mlabel(k):
            m = LEADERBOARD_METRICS.get(k) or {}
            return m.get("label") or k
        if gx and gy:
            origin = request.host_url.rstrip("/")
            from urllib.parse import urlencode as _ue
            _og_qs = {k: request.args.get(k) for k in ("gx", "gy", "gz", "gn", "season", "metric", "pos", "minvol")
                      if request.args.get(k)}
            # League-free shared links (the /metrics route) get a league-free
            # preview image; the league-scoped path keeps its own so the
            # screenshot renders with that league's context.
            if platform and season and league_id:
                og_img = f"{origin}/{platform}/{season}/{league_id}/metrics/og.png?{_ue(_og_qs)}"
            else:
                og_img = f"{origin}/metrics/og.png?{_ue(_og_qs)}"
            og_title = f"{_mlabel(gy)} vs {_mlabel(gx)} | BR Fantasy"
            og_desc = "Advanced metrics scatter: compare efficiency and opportunity across the league."
            t = html.escape(og_title, quote=True)
            d = html.escape(og_desc, quote=True)
            img = html.escape(og_img, quote=True)
            url = html.escape(request.url, quote=True)
            og_tags = (
                f"<meta property=\"og:site_name\" content=\"BR Fantasy\">"
                f"<meta property=\"og:type\" content=\"website\">"
                f"<meta property=\"og:title\" content=\"{t}\">"
                f"<meta property=\"og:description\" content=\"{d}\">"
                f"<meta property=\"og:url\" content=\"{url}\">"
                f"<meta property=\"og:image\" content=\"{img}\">"
                f"<meta property=\"og:image:width\" content=\"1200\">"
                f"<meta property=\"og:image:height\" content=\"630\">"
                f"<meta name=\"twitter:card\" content=\"summary_large_image\">"
                f"<meta name=\"twitter:title\" content=\"{t}\">"
                f"<meta name=\"twitter:description\" content=\"{d}\">"
                f"<meta name=\"twitter:image\" content=\"{img}\">"
            )
    # Guests get the lite shell: the body is server-rendered with its own
    # inline styles and a self-contained inline script (every bundle global
    # it touches is typeof-guarded, and the player modal force-loads the
    # features bundle on demand), so it paints from seo_lite.css instead of
    # splash-gating on the full dashboard bundle. Signed-in viewers are
    # unaffected (render_page only goes lite for logged-out sessions).
    # Title/meta follow the sibling boards' grammar (topic + season year +
    # brand; a dated, page-specific description) instead of the bare
    # "Advanced Metrics" title and the site-wide boilerplate description.
    from app import get_nfl_state
    from datetime import datetime as _dt
    try:
        _season_year = int((get_nfl_state() or {}).get("season") or 0) or _dt.now().year
    except Exception:
        _season_year = _dt.now().year
    _as_of = _dt.now().strftime("%B %d, %Y")
    return render_page(
        f"Advanced Metrics {_season_year} | BR Fantasy",
        league_id, "advanced-metrics", body, platform, season,
        description=(
            f"Advanced fantasy football metrics updated {_as_of}. Leaderboards "
            "for target share, expected points, efficiency, and opportunity "
            "for every QB, RB, WR, and TE."
        ),
        og_tags=og_tags, lite_js=True,
    )

# ── NFL Teams (public research page; league variant keeps nav context) ────────

@league_pages_bp.route("/nfl-teams")
@league_pages_bp.route("/<platform>/<int:season>/<league_id>/nfl-teams")
def page_nfl_teams(platform: str = None, season: int = None, league_id: str = None):
    """Public NFL team rankings page. No league connection required."""
    from dashboard_services.pages.nfl_teams_page import build_nfl_teams_body
    from app import _list_team_tab_seasons, get_nfl_state

    try:
        cur = int((get_nfl_state() or {}).get("season") or 0)
    except Exception:
        cur = 0
    import datetime as _dt
    if not cur:
        cur = _dt.datetime.now().year
    available = _list_team_tab_seasons(cur)
    try:
        want = int(request.args.get("season") or (season or cur))
    except (TypeError, ValueError):
        want = season or cur
    if want not in available:
        want = available[0] if available else cur
    team = "".join(ch for ch in str(request.args.get("team") or "").upper() if ch.isalpha())[:3]
    view = str(request.args.get("view") or "overview")
    body = build_nfl_teams_body(want, team=team, view=view, available_seasons=available)
    return render_page(
        "NFL Teams", league_id, "nfl-teams", body, platform, season,
        description="NFL team rankings: real points per game, per-game offense splits, O-line ratings, depth charts, and schedules.",
        canonical="/nfl-teams",
        # Guests get the lite shell (see page_advanced_metrics): the body is
        # server-rendered, inline-styled, and its inline script only touches
        # bundle globals behind typeof guards.
        lite_js=True,
    )

# ── Optimal lineup (redirect to the Matchups tab) ─────────────────────────────

@league_pages_bp.route("/<platform>/<int:season>/<league_id>/optimal")
def page_optimal(platform: str, season: int, league_id: str):
    # Optimal Lineup lives as a tab on the Matchups page, not its own page.
    # Redirect (keeps old links/bookmarks working) to that tab.
    return redirect(
        url_for("page_weekly", platform=platform, season=season, league_id=league_id)
        + "?tab=optimal"
    )

# ── League health / commissioner ──────────────────────────────────────────────

@league_pages_bp.route("/<platform>/<int:season>/<league_id>/league_health")
@league_pages_bp.route("/<platform>/<int:season>/<league_id>/commissioner")  # legacy redirect
def page_commissioner(platform: str, season: int, league_id: str):
    ctx = get_league_ctx_from_cache(platform, league_id, season)
    body = build_commissioner_body(ctx)
    return render_page("League Health", league_id, "league_health", body, platform, season)


# ── Graphs (league value/performance charts) ──────────────────────────────────

@league_pages_bp.route("/<platform>/<int:season>/<league_id>/graphs")
def page_graphs(platform: str, season: int, league_id: str):
    from dashboard_services.pages.graphs_page import (
        build_graphs_body, build_tour_mock_graphs_ctx, render_graphs_html)

    # Demo/mock preview only (?tour=1). Live site-tour resume uses ?tour_step=N
    # and must hit the real league path below -- do not conflate the two.
    if request.args.get("tour") and not request.args.get("tour_step"):
        try:
            mock_ctx = build_tour_mock_graphs_ctx(_build_tour_mock_df_weekly())
            body_html = build_graphs_body(mock_ctx)
        except Exception as exc:
            body_html = (
                f"<div class='card central'><div class='card-body'>"
                f"<p>Graphs preview unavailable: {exc}</p></div></div>"
            )
        return render_page("BR Fantasy Graphs", league_id, "graphs", body_html, platform, season)

    # Determining the default view needs the (shared) league context; the heavy,
    # graphs-specific work is the career aggregation, deferred below.
    ctx = get_league_ctx_from_cache(platform, league_id, season)
    default_view = "career" if bool(ctx.get("offseason_mode")) else str(season)
    view = request.args.get("view", default_view)
    members = "all" if str(request.args.get("members", "current")).lower() == "all" else "current"
    tab = str(request.args.get("tab", "perf")).lower()
    if tab not in ("perf", "value", "trends"):
        tab = "perf"

    # Resolve the /graphs URL here, in the request context, so the career
    # background build never has to call url_for off the request thread. The page
    # body is built by dashboard_services.pages.graphs_page, which takes every
    # app-level accessor as a parameter (see render_graphs_html).
    graphs_base_url = url_for("league_pages.page_graphs", platform=platform, season=season, league_id=league_id)

    # The career body is viewer-personalized (the viewer's team is
    # highlighted in every chart and the insights read "You rank ..."), but
    # it is built in a background thread with no session and cached under a
    # league-only key (Class A audit) -- so the cached copy baked an empty
    # viewer and served it to everyone. Capture this request's viewer here,
    # re-apply it inside _render, and scope the cache key by it. v3
    # invalidates the v2 entries baked without a viewer.
    viewer_snapshot = dict(ctx.get("viewer") or {})
    viewer_rid = str(viewer_snapshot.get("viewer_roster_id") or "")

    def _render(v: str, m: str, t: str) -> str:
        render_ctx = get_league_ctx_from_cache(platform, league_id, season)
        if viewer_snapshot:
            # Shallow copy: never mutate the shared cached ctx from a
            # background thread with one request's viewer.
            render_ctx = {**render_ctx, "viewer": viewer_snapshot}
        return render_graphs_html(
            platform, season, league_id, v, m,
            ctx=render_ctx,
            available_seasons=get_available_history_seasons(platform, league_id, season),
            get_ctx=get_league_ctx_from_cache,
            model_value_table=get_model_value_table_cached() or [],
            graphs_base_url=graphs_base_url,
            tab=t,
        )

    # Career view aggregates every past season (slow on a cold cache) -> build in
    # the background and show a skeleton.
    if view == "career":
        return _serve_cached_or_background(
            # v2 invalidates HTML built before career rows were keyed by stable
            # provider owner ids rather than mutable team display names.
            platform, season, league_id, f"graphs:career:v3:{members}:vwr{viewer_rid or 'anon'}",
            "BR Fantasy Graphs", "graphs",
            lambda: _render("career", members, tab),
            "Building career graphs",
        )

    # Season views build all three tab panes (18 card builders) on every
    # load, so they take the same shared page-HTML cache as career: same
    # TTL and league-bust invalidation, keyed on the viewed season + tab +
    # viewer (the body highlights the viewer's team). ``members`` has no
    # effect on season HTML (career-only filter), so it stays out of the
    # key; no finer data stamp exists at this layer, so freshness rides
    # the shared page-cache TTL/bust exactly like the career view.
    cache_view = view if view.isdigit() else str(season)
    return _serve_cached_or_background(
        platform, season, league_id,
        f"graphs:season:v1:{cache_view}:{tab}:vwr{viewer_rid or 'anon'}",
        "BR Fantasy Graphs", "graphs",
        lambda: _render(view, members, tab),
        "Building season graphs",
    )


# ── League history ────────────────────────────────────────────────────────────

@league_pages_bp.route("/<platform>/<int:season>/<league_id>/history")
def page_history(platform: str, season: int, league_id: str):
    from dashboard_services.pages.history_page import (
        build_history_body, build_tour_mock_history_ctx)
    from dashboard_services.api import resolve_league_id_for_season
    from utils.history_seasons import get_default_history_season
    # Demo/mock preview only (?tour=1). Live site-tour resume uses ?tour_step=N
    # and must hit the real league path below -- do not conflate the two.
    if request.args.get("tour") and not request.args.get("tour_step"):
        try:
            mock_ctx = build_tour_mock_history_ctx(_build_tour_mock_df_weekly())
            body_html = build_history_body(
                history_ctx=mock_ctx,
                available_seasons=[datetime.now().year - 1],
                base_platform=platform,
                base_season=season,
                base_league_id=league_id,
                selected_history_season=datetime.now().year - 1,
                resolved_history_league_id="tour_mock",
            )
        except Exception as exc:
            body_html = f"<div class='card central'><div class='card-body'><p>History preview unavailable: {exc}</p></div></div>"
        return render_page("League History", league_id, "history", body_html, platform, season)

    # Captured here (request thread); the background build must not touch request.
    selected_history_season_param = request.args.get("history_season")
    page_cache_key = f"history:{selected_history_season_param}" if selected_history_season_param else "history"

    def _build() -> str:
        available_seasons = get_available_history_seasons(platform, league_id, season)

        # First-year league case
        if not available_seasons:
            return """
        <div class="card central">
          <div class="card-body">
            <div class="bract-empty-state">
              <div class="bract-empty-title">Welcome to Your First Season!</div>
              <div class="bract-empty-copy">This is the first year of your league. Historical season data, AI-powered recaps, and year-over-year comparisons will appear here after your current season completes. Check back after championship week!</div>
            </div>
          </div>
        </div>
        """

        default_history_season = get_default_history_season(available_seasons, season)
        selected_history_season = int(selected_history_season_param or default_history_season)
        if selected_history_season not in available_seasons:
            selected_history_season = default_history_season

        resolved_history_league_id = resolve_league_id_for_season(
            platform=platform,
            league_id=league_id,
            current_season=season,
            target_season=selected_history_season,
        )
        history_ctx = get_league_ctx_from_cache(
            platform, resolved_history_league_id, selected_history_season,
        )
        return build_history_body(
            history_ctx=history_ctx,
            available_seasons=available_seasons,
            base_platform=platform,
            base_season=season,
            base_league_id=league_id,
            selected_history_season=selected_history_season,
            resolved_history_league_id=resolved_history_league_id,
        )

    return _serve_cached_or_background(
        platform, season, league_id, page_cache_key,
        "League History", "history", _build, "Building league history",
    )
