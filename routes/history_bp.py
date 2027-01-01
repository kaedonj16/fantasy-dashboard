"""History API endpoints (AI recap, summary, standings, season-trend chart).

Routes:
    /api/history/ai-recap
    /api/history/<platform>/<int:season>/<league_id>/summary
    /api/history/<platform>/<int:season>/<league_id>/standings
    /api/history/<platform>/<int:season>/<league_id>/chart

Extracted from app.py to reduce monolith size.

Dependencies:
    - extensions.limiter for the rate-limit decorator
    - dashboard_services.* for resolve_league_id_for_season, the history-page
      renderers, and get_history_ai_recap
    - app.py internals (get_league_ctx_from_cache, get_available_history_seasons,
      _api_err) are imported lazily inside the handlers to avoid a circular
      import at module load - the same pattern the other blueprints use.
"""
from __future__ import annotations

import hashlib
import logging

import pandas as pd
from flask import Blueprint, jsonify, request
from werkzeug.exceptions import HTTPException

from dashboard_services.ai.history_recap import get_history_ai_recap
from dashboard_services.api import resolve_league_id_for_season
from extensions import limiter
from utils.api_params import api_int

from dashboard_services.historical.aggregates_store import aggregates_version, load_profile_aggregates
from dashboard_services.historical.board import build_deep_panel, build_historical_trends
from dashboard_services.historical.cohorts import evaluate_cohort
from dashboard_services.historical.filters import scout_matching_players

logger = logging.getLogger(__name__)

history_bp = Blueprint("history", __name__)


# ── Wrapped overlay result cache ─────────────────────────────────────────
# Wrapped decks are rebuilt from full-season boxscore sweeps, so the
# rendered overlay HTML is cached in the shared page store (the same
# store the recap/standings pages use): completed weeks and seasons are
# immutable and cache for 24h+, while a week still in progress gets a
# short TTL. The key carries every input the render varies with -- the
# scope/team params, the per-user PRO CTA flag, and (for the season
# deck, whose Your Season slide is personal) a digest of the viewer
# identity -- so a cached deck is only ever served to a request that
# would have built exactly that deck.
_WRAPPED_TTL_DONE = 86400.0
_WRAPPED_TTL_SEASON = 7 * 86400.0
_WRAPPED_TTL_CURRENT = 300.0


def _wrapped_season_complete(history_ctx: dict) -> bool:
    """True when the provider itself says this league's season is over
    (Sleeper: post_season / complete). A live-path deck built for a
    completed season is as immutable as an archived one, so it earns
    the long cache tier; anything else (in-season, unknown status)
    keeps the short live TTL."""
    try:
        status = str((history_ctx.get("league") or {}).get("status")
                     or "").strip().lower()
    except Exception:
        return False
    return status in ("post_season", "complete", "completed")


def _wrapped_viewer_digest(viewer: dict) -> str:
    raw = "|".join(str((viewer or {}).get(k) or "") for k in
                   ("user_id", "username", "roster_id"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _wrapped_request_has_premium(platform, season, league_id) -> bool:
    """Per-user PRO check for the wrapped overlay endpoints. Fail closed."""
    from flask import session
    from dashboard_services.subscriptions import has_premium_for_viewer
    try:
        return bool(has_premium_for_viewer(
            session.get("viewer_username"), session.get("viewer_user_id"),
            league_id, platform or "sleeper", season,
        ))
    except Exception:
        logger.debug("wrapped premium check failed", exc_info=True)
        return False


@history_bp.route("/api/history/ai-recap")
@limiter.limit("10 per minute")
def history_ai_recap():
    """Generate AI-powered season recap for a specific team."""
    from app import get_league_ctx_from_cache

    league_id = request.args.get("league_id")
    season = request.args.get("season")
    roster_id = request.args.get("roster_id")
    owner_id = request.args.get("owner_id")

    if not all([league_id, season, roster_id]):
        return jsonify({"error": "Missing required parameters"}), 400

    try:
        # Get the same context that the history page uses
        platform = (request.args.get("platform") or "sleeper").strip().lower()
        base_league_id = request.args.get("base_season", season)

        # Resolve the correct league ID for the historical season
        resolved_history_league_id = resolve_league_id_for_season(
            platform=platform,
            league_id=league_id,
            current_season=int(base_league_id),
            target_season=int(season),
        )

        # Get the exact same context the history page uses
        ctx = get_league_ctx_from_cache(platform, resolved_history_league_id, int(season))
        if not ctx:
            return jsonify({"error": "League context not found"}), 404

        # Roster ids are season-local.  Resolve the requested stable provider
        # owner in the selected season and never use a team name as identity.
        if owner_id:
            from dashboard_services.historical_identity import roster_id_for_owner
            resolved_roster_id = roster_id_for_owner(ctx, owner_id)
            if resolved_roster_id is None:
                return jsonify({"error": "Owner is not a member of this season"}), 404
            roster_id = resolved_roster_id
        else:
            valid_ids = {str(r.get("roster_id")) for r in (ctx.get("rosters") or [])}
            if str(roster_id) not in valid_ids:
                return jsonify({"error": "Team is not a member of this season"}), 404

        # Generate recap
        recap_html = get_history_ai_recap(ctx, str(roster_id))

        return jsonify({"html": recap_html})

    except Exception as e:
        return jsonify({"error": "Failed to generate recap"}), 500


@history_bp.route("/api/history/<platform>/<int:season>/<league_id>/summary")
def api_history_summary(platform: str, season: int, league_id: str):
    """Get season awards/summary data."""
    from app import _api_err, get_available_history_seasons, get_league_ctx_from_cache

    try:
        from dashboard_services.pages.history_page import get_history_summary_html

        history_season = api_int("history_season", season)

        # Check if this is a valid history season
        available_seasons = get_available_history_seasons(platform, league_id, season)
        if not available_seasons:
            return jsonify({
                "html": "<div class='history-empty'>This is your first season. Historical data will be available after the season completes.</div>"
            })

        if history_season not in available_seasons:
            return jsonify({
                "html": "<div class='history-empty'>No data available for this season.</div>"
            })

        resolved_history_league_id = resolve_league_id_for_season(
            platform=platform,
            league_id=league_id,
            current_season=season,
            target_season=history_season,
        )

        history_ctx = get_league_ctx_from_cache(platform, resolved_history_league_id, history_season)
        if not history_ctx:
            return jsonify({"error": "League context not found"}), 404

        html = get_history_summary_html(history_ctx)
        return jsonify({"html": html})

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[api_history_summary] Error")
        return _api_err("Request failed", e)


def _live_personal_wrapped_gate(platform, season, league_id, ctx, team,
                                viewer):
    """Eligibility + confirmed finish for the LIVE (current-season)
    Personal Wrapped path. Returns (eligible, confirmed_finish).

    Fail-closed (Kaedon, 2026-12-30): the live deck is served only
    when the brackets positively confirm the team is done -- a named
    placement (postseason_card_info), a confirmed elimination, or a
    bracket-decided place (confirmed_placement_finish). The finish
    handed to the deck is the placement string's place when one is
    named (champion 1, runner_up 2, toilet_champion last), else the
    confirmed_placement_finish read, else None (deck omits every
    placement claim). Any failure resolves to (False, None).
    """
    try:
        from dashboard_services.pages.history_page import (
            _build_summary,
            _wrapped_all_games,
            _wrapped_resolve_team,
            _wrapped_your_season,
        )

        rid, team_name = _wrapped_resolve_team(ctx, team)
        if team_name is None and viewer:
            summary = ctx.get("summary") or _build_summary(ctx)
            probe = _wrapped_your_season(
                ctx, summary,
                _wrapped_all_games(ctx.get("df_weekly", pd.DataFrame())),
                viewer)
            if probe:
                rid, team_name = _wrapped_resolve_team(
                    ctx, probe.get("team"))
        if rid is None or team_name is None:
            return False, None

        from dashboard_services.platform_api import get_bracket
        from utils.standings import (
            confirmed_placement_finish,
            postseason_card_info,
        )

        winners = get_bracket(platform, str(league_id), "winners",
                              int(season)) or []
        losers = get_bracket(platform, str(league_id), "losers",
                             int(season)) or []
        n_teams = len(ctx.get("roster_map") or {}) or None
        finish = confirmed_placement_finish(winners, losers, rid, n_teams)
        # Read the card state as of the bracket's LAST round: the
        # helper's default (first round) would call a semifinal loser
        # "playing this round" forever, while at the last round a
        # decided loss with no later appearance reads eliminated, a
        # decided final reads placed, and a team still holding a
        # last-round match reads neither.
        _rounds = sorted({
            int(b.get("r")) for b in list(winners) + list(losers)
            if isinstance(b, dict) and str(b.get("r") or "").isdigit()
        })
        info = postseason_card_info(
            winners, losers, rid,
            _rounds[-1] if _rounds else None) or {}
        placement = info.get("placement")
        if placement == "champion":
            finish = 1
        elif placement == "runner_up":
            finish = 2
        elif placement == "toilet_champion":
            finish = n_teams
        eligible = bool(placement) or bool(info.get("eliminated")) \
            or finish is not None
        return eligible, finish
    except Exception:
        logger.debug("[api_history_wrapped] live personal gate failed",
                     exc_info=True)
        return False, None


@history_bp.route("/api/history/<platform>/<int:season>/<league_id>/wrapped")
def api_history_wrapped(platform: str, season: int, league_id: str):
    """Build the full Season Wrapped overlay (including the boxscore-backed MVP /
    position slides). Lazy-loaded on first click so the page render never blocks
    on the per-week fetches."""
    from app import _api_err, get_available_history_seasons, get_league_ctx_from_cache

    try:
        from dashboard_services.pages.history_page import (
            _build_summary,
            render_history_wrapped_overlay,
        )

        history_season = api_int("history_season", season)
        scope = str(request.args.get("scope") or "league")
        team = str(request.args.get("team") or "")

        # Live path (Kaedon, 2026-12-30): the CURRENT season is never
        # in the archived history seasons, so a personal request for
        # it used to dead-end at the gate below. A current-season
        # PERSONAL request instead builds the deck from the live
        # season, gated fail-closed on the team's confirmed postseason
        # exit (see _live_personal_wrapped_gate). League scope and
        # every other season keep the archived path untouched.
        live = (history_season == season
                and str(scope).lower() == "personal")

        if not live:
            available_seasons = get_available_history_seasons(platform, league_id, season)
            if not available_seasons or history_season not in available_seasons:
                return jsonify({"html": ""})

        resolved_history_league_id = resolve_league_id_for_season(
            platform=platform,
            league_id=league_id,
            current_season=season,
            target_season=history_season,
        )

        show_pro_cta = not _wrapped_request_has_premium(
            platform, season, resolved_history_league_id)
        # Your Season slide: resolve the signed-in viewer's team in this
        # league from the session identity (same keys the PRO check reads).
        from flask import session as _session
        viewer = {
            "user_id": _session.get("viewer_user_id"),
            "username": _session.get("viewer_username"),
            "roster_id": _session.get("viewer_roster_id"),
        }
        # Result cache (see the note at _WRAPPED_TTL_DONE): a completed
        # season's deck is immutable, so a repeat open serves the stored
        # overlay instead of paying the full-season sweeps again. The
        # cache is consulted BEFORE the league ctx loads: a hit used to
        # still pay the full ctx build (seconds of provider fetches on
        # a cold worker) before the stored deck was even checked.
        #
        # Live decks split by finality, mirroring the weekly endpoint's
        # f= key: f=1 is written only when the provider says the league
        # season is complete (and the deck is full, priors included),
        # and reads at the long season TTL; f=0 carries everything else
        # live (season running, or a priors-pending deck) at the short
        # current TTL. The archived key/TTL are unchanged.
        from app import get_page_html_from_cache, store_page_html
        _hit_key = None
        if live:
            _key_base = (f"s={scope}:t={team}:"
                         f"cta={1 if show_pro_cta else 0}:"
                         f"v={_wrapped_viewer_digest(viewer)}")
            final_key = (f"wrapped-season-live:{history_season}:"
                         f"{_key_base}:f=1")
            cache_key = (f"wrapped-season-live:{history_season}:"
                         f"{_key_base}:f=0")
            cache_ttl = _WRAPPED_TTL_CURRENT
            cached = get_page_html_from_cache(
                platform, history_season, resolved_history_league_id,
                final_key, ttl=_WRAPPED_TTL_SEASON)
            if cached is not None:
                _hit_key = final_key
            if cached is None:
                cached = get_page_html_from_cache(
                    platform, history_season, resolved_history_league_id,
                    cache_key, ttl=cache_ttl)
        else:
            final_key = None
            cache_key = (f"wrapped-season:{history_season}:s={scope}:t={team}:"
                         f"cta={1 if show_pro_cta else 0}:"
                         f"v={_wrapped_viewer_digest(viewer)}")
            cache_ttl = _WRAPPED_TTL_SEASON
            cached = get_page_html_from_cache(
                platform, history_season, resolved_history_league_id,
                cache_key, ttl=cache_ttl)
            if cached is not None:
                _hit_key = cache_key
        if cached is not None:
            if _hit_key is not None:
                # Long-tier hit (archived season, or a live deck the
                # provider calls complete): the content is immutable,
                # so keep the entry evergreen while it is actively
                # being opened -- a throttled timestamp touch instead
                # of a hard 7-day expiry followed by a cold rebuild.
                try:
                    from app import maybe_touch_page_html
                    maybe_touch_page_html(
                        platform, history_season,
                        resolved_history_league_id, _hit_key, cached)
                except Exception:
                    logger.debug("[api_history_wrapped] cache touch "
                                 "skipped", exc_info=True)
            return jsonify({"html": cached})

        history_ctx = get_league_ctx_from_cache(platform, resolved_history_league_id, history_season)
        if not history_ctx:
            return jsonify({"html": ""})

        live_finish = None
        if live:
            eligible, live_finish = _live_personal_wrapped_gate(
                platform, season, resolved_history_league_id,
                history_ctx, team, viewer)
            if not eligible:
                return jsonify({"html": ""})

        # Summary is cheap and the overlay builder needs it; cache it on
        # the ctx. (Not setdefault: that evaluates _build_summary even
        # when the ctx already carries one, and the fresh result was
        # discarded -- a full summary build paid on every open.)
        if "summary" not in history_ctx:
            history_ctx["summary"] = _build_summary(history_ctx)
        # History teaser slide: prior-season summaries for the league
        # chain, cache-only (allow_build=False) so a cold prior season
        # never triggers a build from this endpoint; when nothing is
        # cached the deck simply omits the slide.
        _priors_pending = False
        if (not history_ctx.get("prior_season_summaries")
                or not history_ctx.get("prior_season_h2h")):
            try:
                from app import build_league_history_map
                from dashboard_services.pages.history_page import (
                    _wrapped_h2h_snapshot,
                )
                _chain = build_league_history_map(
                    platform, resolved_history_league_id, season) or {}
                _priors = []
                _h2h_snaps = []
                _prior_years = 0
                for _yr in sorted(_chain):
                    if _yr >= history_season:
                        continue
                    _prior_years += 1
                    _pctx = get_league_ctx_from_cache(
                        platform, _chain[_yr], _yr, allow_build=False)
                    if not _pctx:
                        continue
                    _psum = _build_summary(_pctx)
                    _priors.append({
                        "season": _yr,
                        "champion": _psum.get("champion"),
                        "highest_week_value": _psum.get("highest_week_value"),
                        "highest_week_team": _psum.get("highest_week_team"),
                        "highest_week_week": _psum.get("highest_week_week"),
                    })
                    # All-time head-to-head for the Personal deck's
                    # Spectrum slide, from the same cached prior ctx.
                    _snap = _wrapped_h2h_snapshot(_pctx, _yr)
                    if _snap.get("games"):
                        _h2h_snaps.append(_snap)
                if _priors:
                    history_ctx["prior_season_summaries"] = _priors
                if _h2h_snaps:
                    history_ctx["prior_season_h2h"] = _h2h_snaps
                # The chain HAS prior seasons but none were cached, so
                # this deck omits the teaser / Spectrum slides only
                # because the priors are cold -- don't pin that deck in
                # the result cache; a later open (priors warm) must be
                # able to build the full deck.
                if _prior_years and not _priors and not _h2h_snaps:
                    _priors_pending = True
            except Exception:
                logger.debug("[api_history_wrapped] prior summaries skipped",
                             exc_info=True)
        html = render_history_wrapped_overlay(
            history_ctx, history_season,
            show_pro_cta=show_pro_cta,
            viewer=viewer,
            scope=scope,
            team=team,
            live=live,
            confirmed_finish=live_finish)
        if html:
            if live and not _priors_pending and \
                    _wrapped_season_complete(history_ctx):
                # Season over per the provider and the deck is full:
                # park it in the long tier.
                store_page_html(platform, history_season,
                                resolved_history_league_id, final_key, html)
            elif live:
                # Season still running, or a priors-pending deck: the
                # short tier. A pending deck used to never be stored at
                # all, so every open repaid the full build while the
                # priors stayed cold; the short TTL bounds how long the
                # priors-less deck can be served (the full deck replaces
                # it on the first open after the priors warm).
                store_page_html(platform, history_season,
                                resolved_history_league_id, cache_key, html)
            elif not _priors_pending:
                store_page_html(platform, history_season,
                                resolved_history_league_id, cache_key, html)
        return jsonify({"html": html})

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[api_history_wrapped] Error")
        return _api_err("Request failed", e)


@history_bp.route("/api/my-season/wrapped")
def api_my_season_wrapped():
    """Build the My Season Wrapped overlay: the signed-in user's season
    across ALL their connected leagues. Lazy-loaded from the Portfolio
    page launcher. {"html": ""} when the user is not signed in to an
    account, when NFL Week 17 has not ended yet (the deck's global
    gate), or when the user has fewer than 2 loadable leagues."""
    from app import _api_err, get_league_ctx_from_cache
    from flask import session as _session

    try:
        account_id = _session.get("account_id")
        if not account_id:
            return jsonify({"html": ""})

        from dashboard_services.my_season import (
            aggregate_portfolio,
            collect_my_season_leagues,
            my_season_available,
            my_season_unlocked,
        )
        from dashboard_services.pages.history_page import (
            render_my_season_wrapped_overlay,
        )

        nfl_state = {}
        try:
            from app import get_nfl_state
            nfl_state = get_nfl_state() or {}
        except Exception:
            nfl_state = {}
        season = api_int("season", 0)
        if not season:
            season = int(nfl_state.get("season") or 0)
        if not season:
            from datetime import datetime
            season = datetime.now().year
        if not my_season_unlocked(season, nfl_state):
            return jsonify({"html": ""})

        # Per-account aggregate cache (1h, Redis): the collect loop
        # below walks every linked league on the request thread, so a
        # repeat open within the hour serves the stored deck. The gate
        # checks above still run per request; only the rendered result
        # is cached.
        from dashboard_services import my_season_wrapped_store
        cached_html = my_season_wrapped_store.load(account_id, season)
        if cached_html is not None:
            return jsonify({"html": cached_html})

        leagues = collect_my_season_leagues(
            account_id, season, get_league_ctx_from_cache)
        agg = aggregate_portfolio(leagues)
        if not my_season_available(agg):
            return jsonify({"html": ""})

        display_name = (
            _session.get("account_first_name")
            or _session.get("account_email")
            or _session.get("viewer_username") or "")
        html = render_my_season_wrapped_overlay(agg, season,
                                                str(display_name))
        if html:
            my_season_wrapped_store.save(account_id, season, html)
        return jsonify({"html": html})

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[api_my_season_wrapped] Error")
        return _api_err("Request failed", e)


@history_bp.route("/api/history/<platform>/<int:season>/<league_id>/standings")
def api_history_standings(platform: str, season: int, league_id: str):
    """Get regular season standings."""
    from app import _api_err, get_available_history_seasons, get_league_ctx_from_cache

    try:
        from dashboard_services.pages.history_page import get_history_standings_html

        history_season = api_int("history_season", season)

        # Check if this is a valid history season
        available_seasons = get_available_history_seasons(platform, league_id, season)
        if not available_seasons:
            return jsonify({
                "html": "<div class='history-empty'>This is your first season. Historical standings will be available after the season completes.</div>"
            })

        if history_season not in available_seasons:
            return jsonify({
                "html": "<div class='history-empty'>No standings data available for this season.</div>"
            })

        resolved_history_league_id = resolve_league_id_for_season(
            platform=platform,
            league_id=league_id,
            current_season=season,
            target_season=history_season,
        )

        history_ctx = get_league_ctx_from_cache(platform, resolved_history_league_id, history_season)
        if not history_ctx:
            return jsonify({"error": "League context not found"}), 404

        html = get_history_standings_html(history_ctx)
        return jsonify({"html": html})

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[api_history_standings] Error")
        return _api_err("Request failed", e)


@history_bp.route("/api/history/<platform>/<int:season>/<league_id>/chart")
def api_history_chart(platform: str, season: int, league_id: str):
    """Get season trend chart data."""
    from app import _api_err, get_available_history_seasons, get_league_ctx_from_cache

    try:
        from dashboard_services.pages.history_page import _filtered_season_df

        history_season = api_int("history_season", season)

        # Check if this is a valid history season
        available_seasons = get_available_history_seasons(platform, league_id, season)
        if not available_seasons:
            return jsonify({
                "html": "<div class='history-empty'>This is your first season. Week-by-week trends will be available after the season completes.</div>"
            })

        if history_season not in available_seasons:
            return jsonify({
                "html": "<div class='history-empty'>No weekly data available for this season.</div>"
            })

        resolved_history_league_id = resolve_league_id_for_season(
            platform=platform,
            league_id=league_id,
            current_season=season,
            target_season=history_season,
        )

        history_ctx = get_league_ctx_from_cache(platform, resolved_history_league_id, history_season)
        if not history_ctx:
            return jsonify({"error": "League context not found"}), 404

        df_weekly = history_ctx.get("df_weekly", pd.DataFrame())
        chart_df = _filtered_season_df(df_weekly)

        if chart_df.empty or not {"week", "owner", "points"}.issubset(chart_df.columns):
            return jsonify({
                "html": "<div class='history-empty'>No weekly scoring data available for this season.</div>"})

        # Build chart data for each team
        chart_data = []
        for owner, grp in chart_df.groupby("owner"):
            grp = grp.sort_values("week")
            chart_data.append({
                "name": str(owner),
                "x": grp["week"].tolist(),
                "y": grp["points"].tolist(),
            })

        return jsonify({"data": chart_data})

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[api_history_chart] Error")
        return _api_err("Request failed", e)


@history_bp.route("/api/history/<platform>/<int:season>/<league_id>/sections")
def api_history_sections(platform: str, season: int, league_id: str):
    """Get season awards/summary + standings + trend chart in one call.

    Merges the three separate /summary, /standings, and /chart endpoints.
    Historical season data is immutable, so the response is cacheable.
    """
    from app import _api_err, get_available_history_seasons, get_league_ctx_from_cache

    try:
        from dashboard_services.pages.history_page import (
            _filtered_season_df,
            get_history_standings_html,
            get_history_summary_html,
        )

        history_season = api_int("history_season", season)

        available_seasons = get_available_history_seasons(platform, league_id, season)
        if not available_seasons:
            empty = "<div class='history-empty'>This is your first season. Historical data will be available after the season completes.</div>"
            return jsonify({"summary": empty, "standings": empty, "chart": {"data": []}})

        if history_season not in available_seasons:
            empty = "<div class='history-empty'>No data available for this season.</div>"
            return jsonify({"summary": empty, "standings": empty, "chart": {"data": []}})

        resolved_history_league_id = resolve_league_id_for_season(
            platform=platform,
            league_id=league_id,
            current_season=season,
            target_season=history_season,
        )

        history_ctx = get_league_ctx_from_cache(platform, resolved_history_league_id, history_season)
        if not history_ctx:
            return jsonify({"error": "League context not found"}), 404

        summary_html = get_history_summary_html(history_ctx)
        standings_html = get_history_standings_html(history_ctx)

        df_weekly = history_ctx.get("df_weekly", pd.DataFrame())
        chart_df = _filtered_season_df(df_weekly)
        chart_data = []
        if not chart_df.empty and {"week", "owner", "points"}.issubset(chart_df.columns):
            for owner, grp in chart_df.groupby("owner"):
                grp = grp.sort_values("week")
                chart_data.append({
                    "name": str(owner),
                    "x": grp["week"].tolist(),
                    "y": grp["points"].tolist(),
                })

        resp = jsonify({
            "summary": summary_html,
            "standings": standings_html,
            "chart": {"data": chart_data},
        })
        # Historical data is immutable; cacheable for an hour.
        resp.headers["Cache-Control"] = "public, max-age=3600"
        return resp

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[api_history_sections] Error")
        return _api_err("Request failed", e)


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/weekly_bp.py: Weekly API endpoints (Weekly Wrapped overlay).
# ────────────────────────────────────────────────────────────────────────────

def _weekly_wrapped_request_has_premium(platform, season, league_id) -> bool:
    """Per-user PRO check for the weekly wrapped overlay endpoint. Fail closed."""
    from flask import session
    from dashboard_services.subscriptions import has_premium_for_viewer
    try:
        return bool(has_premium_for_viewer(
            session.get("viewer_username"), session.get("viewer_user_id"),
            league_id, platform or "sleeper", season,
        ))
    except Exception:
        logger.debug("weekly wrapped premium check failed", exc_info=True)
        return False


@history_bp.route("/api/weekly/<platform>/<int:season>/<league_id>/<int:week>/wrapped")
def api_weekly_wrapped(platform: str, season: int, league_id: str, week: int):
    """Build the full Weekly Wrapped overlay for one completed week (including
    the boxscore-backed top-player / position-leader / dud slides). Returns
    {"html": ""} when the week has no completed games."""
    from app import _api_err, get_league_ctx_from_cache

    try:
        from dashboard_services.pages.history_page import (
            _wrapped_week_is_final,
            render_weekly_wrapped_overlay,
        )

        if week < 1 or week > 25:
            return jsonify({"html": ""})

        ctx = get_league_ctx_from_cache(platform, league_id, season)
        if not ctx:
            return jsonify({"html": ""})

        show_pro_cta = not _weekly_wrapped_request_has_premium(
            platform, season, league_id)
        scope = str(request.args.get("scope") or "league")
        team = str(request.args.get("team") or "")
        # Weekly Personal default: the signed-in viewer's identity (the
        # same session keys the Season Wrapped endpoint reads) lets a
        # team-less Personal request resolve to the viewer's own team.
        from flask import session as _session
        viewer = {
            "user_id": _session.get("viewer_user_id"),
            "username": _session.get("viewer_username"),
            "roster_id": _session.get("viewer_roster_id"),
        }
        # Result cache (see the note at _WRAPPED_TTL_DONE): a finalized
        # week's deck is immutable and caches for 24h; the current week
        # gets a short TTL so a re-open during games stays fresh. The
        # finality flag is part of the key, so a deck built from
        # in-progress boxscores is never promoted into the 24h tier
        # when the week finalizes -- the first post-final open rebuilds.
        from app import get_page_html_from_cache, store_page_html
        is_final = _wrapped_week_is_final(ctx, week)
        cache_key = (f"wrapped-weekly:{week}:s={scope}:t={team}:"
                     f"cta={1 if show_pro_cta else 0}:f={1 if is_final else 0}")
        # A team-less Personal deck is built for the VIEWER's own team,
        # so it is viewer-specific: fold the viewer digest into the key
        # (the same helper the Season endpoint uses) or the first
        # viewer's deck would be served to every other viewer.
        if str(scope).lower() == "personal" and not team:
            cache_key += f":v={_wrapped_viewer_digest(viewer)}"
        ttl = _WRAPPED_TTL_DONE if is_final else _WRAPPED_TTL_CURRENT
        cached = get_page_html_from_cache(platform, season, league_id,
                                          cache_key, ttl=ttl)
        if cached is not None:
            return jsonify({"html": cached})
        html = render_weekly_wrapped_overlay(
            ctx, week, show_pro_cta=show_pro_cta, scope=scope, team=team,
            viewer=viewer)
        if html:
            store_page_html(platform, season, league_id, cache_key, html)
        return jsonify({"html": html})

    except Exception as e:
        logger.exception("[api_weekly_wrapped] Error")
        return _api_err("Request failed", e)


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/wrapped_share_bp.py: Shareable public links for Wrapped decks.
# ────────────────────────────────────────────────────────────────────────────

#: Hard cap on the stored overlay HTML (a typical deck is ~10-30KB).
MAX_OVERLAY_BYTES = 200 * 1024
#: Hard cap on the share payload JSON.
MAX_SHARE_DATA_BYTES = 50 * 1024

_VALID_KINDS = ("season", "weekly")


def _share_label(kind: str, share_data: dict) -> str:
    league = str(share_data.get("league") or "League")
    team = str(share_data.get("team") or "").strip()
    if kind == "weekly" and share_data.get("week"):
        if team:
            return f"{league}: {team} Week {share_data['week']} Wrapped"
        return f"{league}: Week {share_data['week']} Wrapped"
    season = str(share_data.get("season") or "").strip()
    if team:
        return f"{league}: {team} {season} Season Wrapped".replace("  ", " ").strip(" :")
    return f"{league}: {season} Season Wrapped".replace("  ", " ").strip(" :")


@history_bp.route("/api/wrapped/share", methods=["POST"])
@limiter.limit("20 per hour")
def api_wrapped_share_create():
    """Mint a public share link for a Wrapped deck.

    Body: {kind: "season"|"weekly", ns, overlay_html, share_data}.
    Returns {"url": "<public url>"}.
    """
    from dashboard_services.wrapped_shares import create_wrapped_share, sanitize_overlay_html

    try:
        body = request.get_json(force=True, silent=True) or {}
    except Exception:
        return jsonify({"error": "Invalid JSON"}), 400

    kind = str(body.get("kind") or "").strip().lower()
    ns = str(body.get("ns") or "wrapped").strip() or "wrapped"
    overlay_html = body.get("overlay_html") or ""
    share_data = body.get("share_data") or {}

    if kind not in _VALID_KINDS:
        return jsonify({"error": "kind must be 'season' or 'weekly'"}), 400
    if not isinstance(overlay_html, str) or "wrapped-slide" not in overlay_html:
        return jsonify({"error": "overlay_html missing or invalid"}), 400
    # The overlay is untrusted client HTML rendered verbatim on a public page:
    # strip scripts, event handlers, and unsafe URLs before storing.
    overlay_html = sanitize_overlay_html(overlay_html)
    if "wrapped-slide" not in overlay_html:
        return jsonify({"error": "overlay_html missing or invalid"}), 400
    if len(overlay_html.encode("utf-8")) > MAX_OVERLAY_BYTES:
        return jsonify({"error": "Deck too large"}), 413
    if not isinstance(share_data, dict):
        return jsonify({"error": "share_data must be an object"}), 400
    import json as _json
    if len(_json.dumps(share_data).encode("utf-8")) > MAX_SHARE_DATA_BYTES:
        return jsonify({"error": "Share data too large"}), 413
    if len(ns) > 64 or not ns.replace("-", "").replace("_", "").isalnum():
        return jsonify({"error": "Invalid ns"}), 400

    label = _share_label(kind, share_data)
    try:
        token = create_wrapped_share(
            kind=kind, ns=ns, overlay_html=overlay_html,
            share_data=share_data, label=label,
        )
    except Exception:
        logger.exception("[api_wrapped_share_create] store failed")
        return jsonify({"error": "Could not create link"}), 500

    url = f"{request.host_url.rstrip('/')}/wrapped/{token}"
    return jsonify({"url": url})


@history_bp.route("/wrapped/<token>")
def wrapped_share_view(token: str):
    """Public no-auth viewer for a shared Wrapped deck. 404 when unknown/expired."""
    from dashboard_services.pages.history_page import render_wrapped_share_page
    from dashboard_services.wrapped_shares import get_wrapped_share

    share = get_wrapped_share(token)
    if not share:
        return (
            "<!DOCTYPE html><html><head><title>Link expired</title>"
            '<meta name="robots" content="noindex, nofollow"></head>'
            "<body style='background:#0b0b16;color:#fff;font-family:sans-serif;"
            "display:flex;align-items:center;justify-content:center;height:100vh;"
            "margin:0'><p>This Wrapped link has expired or doesn't exist.</p>"
            "</body></html>",
            404,
        )

    share_data = share.get("share_data") or {}
    if isinstance(share_data, str):
        import json as _json
        try:
            share_data = _json.loads(share_data)
        except Exception:
            share_data = {}

    html = render_wrapped_share_page(
        overlay_html=share.get("overlay_html") or "",
        share_data=share_data,
        label=share.get("label") or "Fantasy Wrapped",
        ns=share.get("ns") or "wrapped",
        css_url="/static/dashboard.css",
        logo_url=f"{request.host_url.rstrip('/')}/static/BR_Logo_dark.png",
    )
    from flask import Response
    return Response(html, mimetype="text/html")


# ────────────────────────────────────────────────────────────────────────────
# Merged from routes/historical_api_bp.py: Historical deep-panel API (JSON lookup, no parquet).
# ────────────────────────────────────────────────────────────────────────────

@history_bp.route("/api/historical-player/<player_id>")
def api_historical_player(player_id: str):
    """Lazy deep panel: named comps and rates from precomputed JSON leaves."""
    aggs = load_profile_aggregates()
    if not aggs:
        return jsonify({"available": False, "player_id": str(player_id or "")})
    extra = {}
    adp = request.args.get("adp")
    if adp not in (None, ""):
        extra["adp"] = adp
    redraft = request.args.get("redraft_avg_pick")
    if redraft not in (None, ""):
        extra["redraft_avg_pick"] = redraft
    pos = request.args.get("position")
    if pos:
        extra["position"] = pos
    roster = request.args.get("roster_spot")
    if roster not in (None, ""):
        extra["roster_spot"] = roster
    proj = request.args.get("proj_ppg")
    if proj not in (None, ""):
        extra["proj_ppg"] = proj
        extra["projected_ppg"] = proj
    proj_rk = request.args.get("proj_rk")
    if proj_rk not in (None, ""):
        extra["projected_positional_rank"] = proj_rk
        extra["proj_rk"] = proj_rk
    adp_rk = request.args.get("adp_rk")
    if adp_rk not in (None, ""):
        extra["adp_positional_rank"] = adp_rk
        extra["adp_rk"] = adp_rk
    try:
        payload = build_deep_panel(player_id, aggs, extra=extra or None)
        return jsonify(payload)
    except Exception:
        logger.exception("[historical-player] %s failed", player_id)
        return jsonify({"available": False, "player_id": str(player_id or "")})


@history_bp.route("/api/historical-trends")
def api_historical_trends():
    """Position-level historical trend tables for the cheat-sheet Trends tab."""
    aggs = load_profile_aggregates()
    if not aggs:
        return jsonify({"available": False, "descriptive_only": True, "not_in_ranking": True})
    try:
        payload = build_historical_trends(aggs)
        return jsonify(payload)
    except Exception:
        logger.exception("[historical-trends] failed")
        return jsonify({"available": False, "descriptive_only": True, "not_in_ranking": True})


@history_bp.route("/api/historical-cohort", methods=["POST"])
def api_historical_cohort():
    """Combined historical hit rate for selected Trends buckets. JSON index only."""
    aggs = load_profile_aggregates()
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        body = {}
    pos = body.get("position")
    filters = body.get("filters") or []
    if not isinstance(filters, list):
        filters = []
    tier = body.get("tier") or "top_12"
    if not aggs:
        return jsonify({
            "available": False,
            "descriptive_only": True,
            "not_in_ranking": True,
            "not_in_pick_score": True,
            "position": pos,
            "unknown_reason": "aggregates_missing",
        })
    try:
        payload = evaluate_cohort(
            aggs,
            position=pos,
            filters=filters,
            tier=tier,
            data_version=aggregates_version(),
        )
        # Scout matches use the same Python predicates as the cohort index.
        # board_features is request-scoped and must not enter the cohort cache.
        board_features = body.get("board_features")
        if isinstance(board_features, dict) and filters:
            payload = dict(payload)
            payload["scout_matches"] = scout_matching_players(board_features, filters)
        return jsonify(payload)
    except Exception:
        logger.exception("[historical-cohort] failed")
        return jsonify({
            "available": False,
            "descriptive_only": True,
            "not_in_ranking": True,
            "not_in_pick_score": True,
            "position": pos,
            "unknown_reason": "error",
        })

