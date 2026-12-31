"""Weekly Hub: matchups, scorers, scout, and optimal-lineup tabs.

Moved from app.py so the hub can be imported and tested without loading the
Flask monolith. Helpers that still live in app.py are lazy-imported inside
``build_weekly_hub_body`` (request time), matching teams_page.py.
"""
from __future__ import annotations

import html as _html
import logging

from dashboard_services.matchups import _no_matchups_html

logger = logging.getLogger(__name__)


def scorezone_moments_hub_html(platform: str, league_id: str, season, week=None) -> str:
    """ScoreZone Moments launcher row for the weekly hub (matchup page).

    Rendered hidden; the client fetches /api/scorezone/moments and reveals it
    only when the viewer's matchup has moments. Uses the same rzm-row markup
    and modal as the portfolio cards.
    """
    week_attr = f' data-week="{_html.escape(str(week), quote=True)}"' if week else ""
    return (
        '<div class="rzm-row rzm-hub-launcher" data-rzm-hub'
        f' data-platform="{_html.escape(str(platform), quote=True)}"'
        f' data-league-id="{_html.escape(str(league_id), quote=True)}"'
        f' data-season="{_html.escape(str(season), quote=True)}"{week_attr} hidden>'
        '<button type="button" class="rzm-row-btn" data-rzm-hub-open>'
        '<span class="rzm-row-accent"></span>'
        '<span class="rzm-play-icon" aria-hidden="true">'
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none">'
        '<path d="M8 5v14l11-7z" fill="currentColor"/>'
        '</svg></span>'
        '<span class="rzm-row-text">'
        '<span class="rzm-row-title">ScoreZone Moments</span>'
        '<span class="rzm-row-sub" data-rzm-hub-count></span>'
        '</span>'
        '<span class="rzm-row-chevron" aria-hidden="true">›</span>'
        "</button></div>"
    )


def _hub_playoff_path_live(playoff_week_start, current_week: int,
                           last_final_week: int, season_complete: bool,
                           offseason_mode: bool) -> bool:
    """Playoff Path availability for the hub's rail launcher.

    Mirrors the gate the Playoff Path tab itself uses today (the
    standings caller in app.py): the final-weeks window from
    data_building.playoff_scenarios.SHOW_WITHIN_WEEKS, counted from
    games actually played vs the regular-season length, plus playoff
    mode once the regular season is done (when the scenarios payload
    serves the bracket path instead). Fail closed: no known playoff
    start, no launcher.
    """
    if offseason_mode:
        return False
    try:
        pws = int(playoff_week_start or 0)
    except (TypeError, ValueError):
        return False
    if not pws:
        return False
    regular_weeks = pws - 1
    if season_complete or int(current_week or 0) >= pws:
        return True
    try:
        from data_building.playoff_scenarios import SHOW_WITHIN_WEEKS
    except Exception:
        return False
    return 1 <= (regular_weeks - int(last_final_week or 0)) <= SHOW_WITHIN_WEEKS


def build_weekly_hub_body(ctx: dict, generic: bool = False) -> str:
    """Weekly Hub body.

    ``generic=True`` builds the league-generic body cached per league in
    page_html: slides are not viewer-sorted and carry no viewer flags (the
    client reorders the viewer's slide first, recomputes League Scores
    is_you, and moves the Moments launcher, all from window._viewerRid and
    the slides' data-mb-*-rid attributes), and the viewer-only Scout and
    Lineup tabs render as lazy slots filled from /api/weekly-tab on first
    open. The route serves this cached generic body during NFL live
    windows too; the 20s /api/weekly-week poll refreshes the live slides.
    """
    import json

    import pandas as pd

    from app import (
        _compute_fpts_against,
        _games_live_or_imminent,
        _games_scheduled_today,
        _league_is_redraft,
        _scoring_format_from_settings,
        build_optimal_body,
        render_weekly_top_scorers_for_week,
    )
    from dashboard_services.matchups import (
        gotw_identity_for_context,
        matchup_gotw_flags,
        render_matchup_carousel_weeks,
        render_matchup_slide,
        streaks_from_matchups_by_week,
    )
    from dashboard_services.pages.history_page import weekly_wrapped_launcher_html
    from dashboard_services.pages.scout_page import (
        build_scout_body,
        platform_sign_in_hint,
    )
    from utils.league_payload import show_matchup_preview as _show_matchup_preview_for
    league_id = ctx["league_id"]
    platform = ctx["platform"]
    season = ctx["season"]  # viewed season
    rosters = ctx["rosters"]
    users = ctx["users"]
    df_weekly = ctx["df_weekly"]
    roster_map = ctx["roster_map"]
    players_map = ctx["players_map"]
    current_week = int(ctx.get("current_week") or 0)
    players_index = ctx["players_index"]
    teams_index = ctx["teams_index"]
    proj_by_week = ctx["proj_by_week"]
    weeks = int(ctx["weeks"])
    statuses = ctx["statuses"]
    team_game_lookup = ctx["team_game_lookup"]
    matchups_by_week = ctx["matchups_by_week"]
    season_complete = bool(ctx.get("season_complete", False))
    offseason_mode = bool(ctx.get("offseason_mode", False))
    _league_for_preview = dict(ctx.get("league") or {})
    if ctx.get("league_settings"):
        merged = dict(ctx["league_settings"])
        merged.update(_league_for_preview.get("settings") or {})
        _league_for_preview["settings"] = merged
    _show_matchup_preview = _show_matchup_preview_for(
        _league_for_preview,
        ctx.get("latest_draft"),
        rosters,
        is_dynasty=not _league_is_redraft(ctx),
    )

    if (
            df_weekly is not None
            and not df_weekly.empty
            and "finalized" in df_weekly.columns
            and "week" in df_weekly.columns
    ):
        finalized_df = df_weekly[df_weekly["finalized"] == True].copy()
    else:
        finalized_df = pd.DataFrame()

    if not finalized_df.empty and "week" in finalized_df.columns:
        last_final_week = int(finalized_df["week"].max())
    else:
        last_final_week = 0  # no finalized weeks yet → show projections for current week

    max_week = max(1, weeks)

    def clamp_week(w: int) -> int:
        return max(1, min(max_week, int(w)))

    from utils.matchup_schedule import resolve_display_week
    default_week = resolve_display_week(
        current_week, matchups_by_week, max_week,
        season_complete=season_complete, offseason_mode=offseason_mode,
        last_final_week=last_final_week)

    _hub_vid = "" if generic else str((ctx.get("viewer") or {}).get("viewer_roster_id") or "")
    default_matchups = sorted(
        matchups_by_week.get(default_week, []) or [],
        key=lambda m: 0 if _hub_vid and _hub_vid in (str((m.get("left") or {}).get("roster_id", "")),
                                                     str((m.get("right") or {}).get("roster_id", ""))) else 1,
    ) if _show_matchup_preview else []
    from dashboard_services.ai.weekly_recap import get_cached_gotw_selection
    _gotw_selection = get_cached_gotw_selection(
        platform, ctx.get("resolved_league_id") or league_id, season, default_week,
    )
    _gotw_key = gotw_identity_for_context(
        _gotw_selection, loaded=True, platform=platform,
        league_id=ctx.get("resolved_league_id") or league_id,
        season=season, week=default_week,
    )
    _gotw_flags = matchup_gotw_flags(default_matchups, _gotw_key)
    if not any(_gotw_flags):
        _gotw_selection = None

    # Fallback: if no Game-of-the-Week selection is cached for this week (e.g. no
    # one has generated the prior week's recap, or the viewer is not premium),
    # compute the SAME deterministic pick here and cache it so the badge appears.
    # Reuses the recap payload builder -- no AI call, no second algorithm. Only
    # for the upcoming week right after the last finalized week (GOTW is a
    # next-week concept), and wrapped so any failure just leaves the badge absent.
    _gotw_lid = ctx.get("resolved_league_id") or league_id
    if (_gotw_selection is None and _show_matchup_preview and default_matchups
            and last_final_week >= 1 and default_week == last_final_week + 1):
        try:
            from app import _build_next_week_ctx
            from dashboard_services.ai.weekly_recap import (
                build_weekly_recap_payload,
                get_cached_gotw_selection,
                save_gotw_selection,
            )
            _team_by_rid = {str(rid): name for rid, name in (roster_map or {}).items()}
            _playoff_start = int((_league_for_preview.get("settings") or {}).get("playoff_week_start") or 14)
            _nctx = _build_next_week_ctx(
                ctx, default_week, _playoff_start, _gotw_lid, season, platform, _team_by_rid,
            )
            _payload = build_weekly_recap_payload(
                df_weekly, matchups_by_week, last_final_week, _team_by_rid,
                _league_for_preview, next_week_ctx=_nctx, platform=platform,
            )
            _game = (_payload.get("next_week_preview") or {}).get("game_of_the_week") or {}
            _rids = [str(_game.get("roster_id_a") or ""), str(_game.get("roster_id_b") or "")]
            if all(_rids):
                _sel = {
                    "platform": str(platform or "").lower(), "league_id": str(_gotw_lid),
                    "season": str(season), "source_week": int(last_final_week),
                    "target_week": int(default_week), "matchup_id": _game.get("matchup_id"),
                    "roster_ids": _rids,
                }
                save_gotw_selection(platform, _gotw_lid, season, _sel)
                _gotw_selection = get_cached_gotw_selection(platform, _gotw_lid, season, default_week)
                _gotw_key = gotw_identity_for_context(
                    _gotw_selection, loaded=True, platform=platform,
                    league_id=_gotw_lid, season=season, week=default_week,
                )
                _gotw_flags = matchup_gotw_flags(default_matchups, _gotw_key)
                if not any(_gotw_flags):
                    _gotw_selection = None
        except Exception:
            logger.debug("[weekly-hub] on-demand GOTW compute failed", exc_info=True)

    # Pre-compute head-to-head records for each current-week matchup
    def _h2h_record(rid_a: str, rid_b: str) -> tuple[int, int]:
        """Return (a_wins, b_wins) across all completed weeks this season."""
        a_wins = b_wins = 0
        for wk, wk_matchups in matchups_by_week.items():
            if int(wk) >= default_week:
                continue  # only count past weeks
            for wm in wk_matchups:
                la = str((wm.get("left") or {}).get("roster_id", ""))
                ra = str((wm.get("right") or {}).get("roster_id", ""))
                if set([la, ra]) == set([rid_a, rid_b]):
                    lp = (wm.get("left") or {}).get("pts_total") or 0
                    rp = (wm.get("right") or {}).get("pts_total") or 0
                    if lp == 0 and rp == 0:
                        continue
                    if (la == rid_a and lp > rp) or (ra == rid_a and rp > lp):
                        a_wins += 1
                    else:
                        b_wins += 1
        return a_wins, b_wins

    for _m in default_matchups:
        _la = str((_m.get("left") or {}).get("roster_id", ""))
        _ra = str((_m.get("right") or {}).get("roster_id", ""))
        if _la and _ra:
            _aw, _bw = _h2h_record(_la, _ra)
            _m["h2h"] = {"left_wins": _aw, "right_wins": _bw}

    # Live overlay: on the current week with games today, re-fetch points and
    # box-score lines the ScoreZone way so the slides don't sit on the cached
    # context's stale numbers. Fail-soft: any failure renders as before.
    _hub_live_week_stats = None
    if _show_matchup_preview and default_matchups and not offseason_mode \
            and default_week == current_week:
        try:
            if _games_scheduled_today(season, current_week):
                from dashboard_services.matchups import apply_live_matchup_overlay
                default_matchups, _hub_live_week_stats = apply_live_matchup_overlay(
                    default_matchups,
                    platform=platform,
                    league_id=ctx.get("resolved_league_id") or league_id,
                    season=season, week=default_week, current_week=current_week,
                    team_game_lookup=team_game_lookup,
                    scoring_settings=ctx.get("raw_scoring_settings") or ctx.get("scoring_settings"),
                )
        except Exception:
            logger.debug("[weekly-hub] live overlay skipped", exc_info=True)
            _hub_live_week_stats = None

    _fpts_against_weekly = _compute_fpts_against(
        season,
        scoring=_scoring_format_from_settings(ctx.get("scoring_settings")),
    )
    from utils.standings_divisions import division_records_for_ctx, div_map_for_ctx
    _hub_div_records = division_records_for_ctx(ctx)
    _hub_div_by_rid = div_map_for_ctx(ctx)
    _hub_streaks = streaks_from_matchups_by_week(matchups_by_week, last_final_week)
    # ScoreZone Moments launcher: rendered under the win-probability bar of the
    # viewer's own matchup slide (not at the top of the tab). The client
    # fetches /api/scorezone/moments and reveals it when moments exist.
    _rzm_hub_html = ""
    if _show_matchup_preview and not offseason_mode:
        _rzm_hub_html = scorezone_moments_hub_html(platform, league_id, season, default_week)
    def _rzm_html_for_matchup(m):
        if not _rzm_hub_html or not _hub_vid:
            return ""
        _rids = (
            str((m.get("left") or {}).get("roster_id", "")),
            str((m.get("right") or {}).get("roster_id", "")),
        )
        return _rzm_hub_html if str(_hub_vid) in _rids else ""

    slides = [
        render_matchup_slide(
            season,
            m,
            default_week,
            last_final_week,
            status_by_pid=(statuses.get(default_week) or {}).get("statuses", {}) or {},
            projections=proj_by_week,
            players=players_index,
            teams=teams_index,
            team_game_lookup=team_game_lookup,
            fpts_against=_fpts_against_weekly,
            viewer_roster_id=_hub_vid,
            scoring_settings=ctx.get("raw_scoring_settings") or ctx.get("scoring_settings"),
            is_gotw=is_gotw,
            gotw_selection=_gotw_selection,
            roster_positions=ctx.get("roster_positions") or [],
            div_records=_hub_div_records,
            league_id=_gotw_lid,
            rzm_hub_html=_rzm_html_for_matchup(m),
            div_by_rid=_hub_div_by_rid,
            streaks=_hub_streaks,
            live_week_stats=_hub_live_week_stats,
            platform=platform,
        )
        for m, is_gotw in zip(default_matchups, _gotw_flags)
    ]
    slides_html = "".join(slides) if slides else _no_matchups_html()
    slides_by_week = {default_week: slides_html}

    matchup_html = (
        render_matchup_carousel_weeks(
            slides_by_week,
            dashboard=False,
            active_week=default_week,
            gotw_selection=_gotw_selection,
        )
        if _show_matchup_preview else ""
    )

    options = []
    for w in range(1, max_week + 1):
        sel = " selected" if w == default_week else ""
        options.append(f"<option value='{w}'{sel}>Week {w}</option>")
    week_select_html = "".join(options)

    # In-season entry point to the live ScoreZone, sitting by the week selector.
    # The button only glows green when games are actually live or imminent;
    # otherwise it's a calm neutral link so it doesn't look live 24/7.
    _rz_btn_html = ""
    if not offseason_mode:
        _rz_is_live = bool(_games_live_or_imminent(season, current_week))
        _rz_cls = "weekly-rz-btn weekly-rz-btn-live" if _rz_is_live else "weekly-rz-btn"
        _rz_dot = '<span class="weekly-rz-btn-dot" aria-hidden="true"></span>' if _rz_is_live else ""
        _rz_btn_html = (
            f'<a class="{_rz_cls}" href="./scorezone" '
            'title="Live scoring and red-zone alerts" aria-label="ScoreZone">'
            f'{_rz_dot}<i class="fa-solid fa-bullseye rz-btn-ico" aria-hidden="true"></i>ScoreZone</a>'
        )

    # Weekly Wrapped launcher: only for weeks with completed games (the helper
    # hides the button otherwise). The week-change JS below re-points it when
    # the selector moves, so one namespaced launcher covers every week.
    _weekly_wrapped_html = ""
    try:
        _weekly_wrapped_html = weekly_wrapped_launcher_html(
            ctx, platform, season, league_id, default_week)
    except Exception:
        logger.debug("weekly: wrapped launcher build failed", exc_info=True)

    top_scorers_html = render_weekly_top_scorers_for_week(
        league_id,
        df_weekly,
        roster_map,
        players_map,
        proj_by_week,
        rosters,
        default_week,
        users,
        platform,
        season,
        roster_positions=ctx.get("roster_positions") or [],
        top_n=3,
        scoring_settings=ctx.get("raw_scoring_settings")
        or ctx.get("scoring_settings"),
    )
    proj_warn_html = ""
    if not proj_by_week.get("_available"):
        proj_warn_html = (
            "<div class='card' style='margin-bottom:12px;background:#fffbeb;border:1px solid #f59e0b;'>"
            "  <div class='card-body' style='padding:10px 14px;font-size:13px;color:#92400e;'>"
            "    <strong>Projections unavailable</strong> - projected scores can't be loaded right now. "
            "    Actual scores will still appear once games are final."
            "  </div>"
            "</div>"
        )

    main_panel_html = f"""
          <div class="week-main-panel active" data-week="{default_week}">
            {proj_warn_html}
            {top_scorers_html}
          </div>
    """
    platform_js = json.dumps(platform)
    season_js = json.dumps(season)
    league_js = json.dumps(league_id)
    # Live elements (LIVE badge, auto-refresh) describe the DISPLAYED week,
    # never the current week (2026-12-31: viewing final Week 16 while Week 17
    # was the current week painted the header LIVE and armed the 20s poll for
    # a finished week). The displayed week is live when any of its starters'
    # games are in progress, or when it has a game scheduled today (game-day
    # arming, so the poll is running before kickoff). A fully final week and
    # a not-yet-started week both resolve to no live UI. The week-change
    # payload re-stamps this per week (``week_live`` in /api/weekly-week);
    # this bake covers the initial (default) week only.
    from utils.data_cache import STATUS_IN_PROGRESS as _STATUS_IN_PROGRESS
    _default_statuses = (statuses.get(default_week) or {}).get("statuses", {}) or {}
    games_today = (not offseason_mode) and (
        any(v == _STATUS_IN_PROGRESS for v in _default_statuses.values())
        or _games_scheduled_today(season, default_week))
    games_today_js = json.dumps(bool(games_today))

    _scout_sign_in_hint = platform_sign_in_hint(platform)
    _scout_unavail = (
        "<div style='padding:20px;text-align:center;color:var(--muted);font-size:0.9em;'>"
        f"Scout report unavailable - sign in with {_scout_sign_in_hint} to see your opponent's breakdown."
        "</div>"
    )
    # Scout lives in a modal now (2026-12-30): the rail carries a
    # launcher card with a one-line summary, and the report itself
    # renders inside the modal body below. The summary is viewer data
    # build_scout_body stamps on the ctx; direct builds bake it into
    # the launcher, generic bodies leave the plain line and the
    # /api/weekly-tab fill stamps the viewer's own summary client-side
    # (window.__hubSetScoutSummary), exactly like the Lineup swap chip.
    _scout_summary = None
    if generic:
        # Viewer-only tabs are lazy cache-only sections in the generic body:
        # a pending slot the client fills from /api/weekly-tab on first open
        # (the endpoint resolves the viewer per request, never cached).
        scout_panel_content = (
            "<div data-hub-lazy-tab='scout' style='padding:20px;text-align:center;"
            "color:var(--muted);font-size:0.9em;'>Loading scout report...</div>"
        )
        optimal_panel_content = (
            "<div data-hub-lazy-tab='optimal' style='padding:20px;text-align:center;"
            "color:var(--muted);font-size:0.9em;'>Loading lineup analysis...</div>"
        )
    else:
        scout_tab_html = ""
        ctx.pop("scout_summary", None)
        try:
            scout_tab_html = build_scout_body(ctx)
        except Exception:
            logger.warning(
                "weekly: scout body build failed (platform=%s season=%s league=%s)",
                platform, season, league_id, exc_info=True,
            )
        scout_panel_content = scout_tab_html if scout_tab_html else _scout_unavail
        _scout_summary = ctx.get("scout_summary")

        optimal_panel_content = ""
        # The tab-bar chip below reads the count build_optimal_body
        # stamps on the ctx; clear any value a previous request left
        # there so a build that fails before stamping can't bake a
        # stale count for this viewer either.
        ctx.pop("lineup_swap_count", None)
        try:
            optimal_panel_content = build_optimal_body(ctx)
        except (LookupError, ValueError, RuntimeError, OSError):
            logger.warning("weekly: lineup analysis unavailable", exc_info=True)
            optimal_panel_content = ("<div style='padding:20px;text-align:center;color:var(--muted);font-size:0.9em;'>"
                                     "Optimal lineup data unavailable.</div>")
        # Rail fit (2026-12-30): the Lineup tab lives in the 302px
        # rail, where the wide Current-vs-Optimal table cannot fit.
        # When the This Week build stashed its rail data, the panel
        # renders the compact rail shape (summary line, starters in
        # slot order, bench collapsed). When it could not (no game
        # this week, no usable projections), the panel renders the
        # compact no-lineup note instead of squeezing the wide body
        # into the rail. Either way the full body stays one tap away:
        # it is baked into an inert template the rail's toggle button
        # swaps in (the generic fill keeps the same contract through
        # /api/weekly-tab's rail_html + window.__hubLineupFullHtml).
        try:
            from dashboard_services.pages.optimal_page import (
                lineup_full_toggle_html,
                render_lineup_rail_fallback_html,
                render_lineup_rail_html,
            )
            _lineup_rail_html = render_lineup_rail_html(ctx)
        except Exception:
            logger.warning("weekly: lineup rail render failed", exc_info=True)
            _lineup_rail_html = ""
            lineup_full_toggle_html = None
            render_lineup_rail_fallback_html = None
        if _lineup_rail_html:
            optimal_panel_content = (
                _lineup_rail_html
                + lineup_full_toggle_html()
                + "<template id='hubLineupFullTpl'>"
                + optimal_panel_content + "</template>"
            )
        elif render_lineup_rail_fallback_html is not None:
            optimal_panel_content = (
                render_lineup_rail_fallback_html(ctx)
                + "<template id='hubLineupFullTpl'>"
                + optimal_panel_content + "</template>"
            )

    # The swap count is the building viewer's own (build_optimal_body
    # stamps it on the ctx as a side effect), so only the direct build
    # may bake it into the tab bar. The generic body is cached per
    # league: baking the count there would serve whatever a previous
    # request left on the shared ctx (or nothing) to every viewer.
    # Generic bodies render no chip; the Lineup fill stamps the
    # requesting viewer's count client-side from the tab response
    # (window.__hubSetSwapChip).
    _lw_swap_count = None if generic else ctx.get("lineup_swap_count")
    _lw_chip = (
        f'<span class="wk-tab-cnt">{int(_lw_swap_count)} swaps</span>'
        if _lw_swap_count else ""
    )

    # ── Scout / Playoff Path: rail TABS that open modals (2026-12-30) ──
    # Both are reports, not lists: they live in the right rail's tab
    # bar (Scorers / Lineup / Scout / Playoff Path), and the Scout /
    # Playoff Path tabs fire their .for-modal modals instead of
    # switching panels - the same behaviour the mobile Scout tab has
    # always had. (They briefly lived as launcher cards under the
    # rail; Kaedon ruled the same day: "they should be tabs at the
    # top.") The Scout tab carries the data-hub-open hook the modal
    # script binds; its old launcher summary line is gone with the
    # cards, so _scout_summary is no longer rendered here.
    _scout_modal_html = (
        '<div class="for-modal-overlay hub-modal-overlay" id="hubScoutModal" hidden>'
        '<div class="for-modal hub-modal hub-modal-wide" role="dialog" aria-modal="true" aria-label="Scout report">'
        '<div class="for-modal-head"><div class="for-modal-title">Scout</div>'
        '<button type="button" class="for-modal-close" data-hub-modal-close aria-label="Close">✕</button></div>'
        f'<div class="for-modal-body" id="hubScoutModalBody">{scout_panel_content}</div>'
        '</div></div>'
    )
    # Playoff Path: same treatment, gated exactly where it is today
    # (final-weeks window / playoff mode, _hub_playoff_path_live).
    # The tab carries the data attrs the modal loader needs; if the
    # scenarios payload's own gate says no once loaded, the loader
    # removes every [data-hub-open="path"] entry (tab + mobile row),
    # mirroring the old tab's removal behaviour.
    _path_live = _hub_playoff_path_live(
        (_league_for_preview.get("settings") or {}).get("playoff_week_start"),
        current_week, last_final_week, season_complete, offseason_mode,
    )
    _path_tab_html = ""
    _path_mobile_html = ""
    _path_modal_html = ""
    if _path_live:
        _path_data_attrs = (
            f' data-league-id="{_html.escape(str(league_id), quote=True)}"'
            f' data-platform="{_html.escape(str(platform), quote=True)}"'
            f' data-season="{_html.escape(str(season), quote=True)}"'
        )
        _path_tab_html = (
            '<button class="tab-btn wk-path-tab" data-tab="path" '
            'data-hub-open="path"' + _path_data_attrs + '>Playoff Path</button>'
        )
        # Mobile: the five-tab bar has no room for a sixth tab, so the
        # Matchups panel carries a tab-style Playoff Path button at
        # its top (the launcher card that sat at the panel's bottom is
        # gone). Desktop hides this row; its tab bar has the real tab.
        _path_mobile_html = (
            '<div class="hub-path-mobile-row">'
            '<button type="button" class="ls-tab hub-path-mobile-btn" '
            'data-hub-open="path"' + _path_data_attrs + '>Playoff Path</button>'
            '</div>'
        )
        _path_modal_html = (
            '<div class="for-modal-overlay hub-modal-overlay" id="hubPathModal" hidden>'
            '<div class="for-modal hub-modal hub-modal-wide" role="dialog" aria-modal="true" aria-label="Playoff Path">'
            '<div class="for-modal-head"><div class="for-modal-title">Playoff Path</div>'
            '<button type="button" class="for-modal-close" data-hub-modal-close aria-label="Close">✕</button></div>'
            '<div class="for-modal-body" id="hubPathModalBody">'
            '<div id="playoffPathPanel">'
            '<div class="playoff-odds-loading">'
            '<div class="loading-spinner-sm"></div>'
            '<span>Running simulation…</span>'
            '</div></div>'
            '</div></div></div>'
        )
    _wk_matchups_btn = (
        '<button class="tab-btn active" data-tab="matchups">Matchups</button>'
        if _show_matchup_preview else ""
    )
    # Mobile-only fifth tab (hidden at desktop widths by CSS): routes to
    # the League Scores view that lives inside the Matchups panel. The
    # five mobile tabs are labelled Matchups / League / Scorers / Scout /
    # Lineup (Kaedon, 2026-12-30: "League", not "Scores" - Scores next
    # to Scorers read as a duplicate).
    _wk_league_btn = (
        '<button class="tab-btn wk-league-tab" data-tab="league">League</button>'
        if _show_matchup_preview else ""
    )
    _wk_scorers_cls = "tab-btn" if _show_matchup_preview else "tab-btn active"
    _wk_matchups_panel = ""
    # League Scores data, embedded so the tab renders instantly from the
    # carousel's already-computed numbers instead of a separate API fetch.
    _ls_embedded_json = ""
    if _show_matchup_preview and default_matchups:
        try:
            from dashboard_services.matchups import (
                build_league_scores_list, build_slide_proj_lookups,
                make_margin_lookup, slide_shared_lookups,
            )
            _ls_statuses = (statuses.get(default_week) or {}).get("statuses", {}) or {}
            # Same slide-style lookups the carousel uses (scoring-aware
            # projections with raw-file fallback, schedule-backed live-game
            # fraction) so the tab's totals match the carousel's.
            _ls_proj_map, _ls_pid_proj, _ls_frac = build_slide_proj_lookups(
                season, default_week, last_final_week, proj_by_week,
                team_game_lookup or {},
                scoring_settings=ctx.get("raw_scoring_settings") or ctx.get("scoring_settings"),
            )
            # Card tags for the League Scores list: GOTW from the same
            # flags the slides use, Div game from the hub's division map,
            # and playoff seeds (playoff weeks only) from the site's
            # seed order over the ctx rosters.
            _ls_seed_by_rid = None
            try:
                _ls_pws = int((_league_for_preview.get("settings") or {}).get("playoff_week_start") or 0)
                if _ls_pws and int(default_week) >= _ls_pws:
                    from dashboard_services.matchups import league_scores_seed_map
                    _ls_seed_by_rid = league_scores_seed_map(
                        rosters, div_by_rid=_hub_div_by_rid,
                        div_records=_hub_div_records,
                    ) or None
            except Exception:
                _ls_seed_by_rid = None
            # Viewer-free build (viewer_rid=""): this payload is
            # embedded in bodies that get cached per league, so a
            # baked is_you would be served to every viewer (the
            # 2026-12-30 badge leak). The client stamps is_you from
            # window._viewerRid at render time.
            _ls_payload = build_league_scores_list(
                default_matchups, "", _ls_statuses, _ls_proj_map,
                proj_lookup=_ls_pid_proj, frac_lookup=_ls_frac,
                margin_lookup=make_margin_lookup(
                    team_game_lookup or {},
                    slide_shared_lookups(season, default_week)[2],
                ),
                league_id=str(league_id), season=season, week=default_week,
                gotw_flags=_gotw_flags, div_by_rid=_hub_div_by_rid,
                seed_by_rid=_ls_seed_by_rid,
            )
            # Rail block riding the same payload: the week's
            # Highlights items for the bottom of the left rail.
            # Fails closed to absent. (The Playoff Bracket block was
            # unhooked from the rail on Kaedon's 2026-12-30 round-2
            # ruling; build_playoff_bracket_summary stays in
            # matchups.py for other surfaces.)
            _ls_highlights = []
            try:
                from app import _weekly_highlights_summary
                _ls_highlights = _weekly_highlights_summary(
                    df_weekly, default_week,
                    proj_by_roster=ctx.get("proj_by_roster") or {},
                    matchups_by_week=matchups_by_week,
                    playoff_week_start=int(
                        (_league_for_preview.get("settings") or {}).get(
                            "playoff_week_start") or 0) or None,
                )
            except Exception:
                _ls_highlights = []
            _ls_embedded_json = (
                '<script type="application/json" id="ls-embedded-data">'
                + json.dumps({"matchups": _ls_payload, "week": int(default_week),
                              "highlights": _ls_highlights})
                + "</script>"
            )
        except Exception:
            logger.debug("weekly: league-scores embed failed", exc_info=True)
            _ls_embedded_json = ""
    if _show_matchup_preview:
        _ls_tabs_html = (
            f'<div class="ls-tabs" data-ls-tabs data-platform="{_html.escape(str(platform), quote=True)}"'
            f' data-league-id="{_html.escape(str(league_id), quote=True)}"'
            f' data-season="{_html.escape(str(season), quote=True)}"'
            f' data-week="{int(default_week)}">'
            '<button type="button" class="ls-tab is-active" data-ls-tab="matchup">My Matchup</button>'
            '<button type="button" class="ls-tab" data-ls-tab="league">League Scores</button>'
            "</div>"
            '<div class="ls-view" data-ls-view="league" hidden>'
            '<div class="sk-list" aria-hidden="true">'
            '<div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>'
            '<div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>'
            '<div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>'
            '</div>'
            "</div>"
        )
        # Generic bodies park the Moments launcher in a holder; the client
        # moves it under the viewer's own slide (it is viewer-placed, so no
        # slide carries it server-side in a cached body).
        _rzm_holder = (
            f'<div data-rzm-hub-holder hidden>{_rzm_hub_html}</div>'
            if generic and _rzm_hub_html else ""
        )
        _wk_matchups_panel = f"""
            <div class="tab-panel active" data-tab="matchups">
              <div class="matchups-shell">
                {_path_mobile_html}
                {_ls_tabs_html}
                {_ls_embedded_json}
                {_rzm_holder}
                <div id="weeklyMatchupsContainer">
                  {matchup_html}
                </div>
              </div>
            </div>"""
    _wk_scorers_panel_cls = "tab-panel" if _show_matchup_preview else "tab-panel active"
    show_matchups_js = json.dumps(bool(_show_matchup_preview))

    body = f"""
    <div class="page-layout weekly-hub">
      <main class="page-main">
        <div class="card weekly-hub-head-card">
          <div class="card-header-row">
            <div>
              <h1 class="page-head-title">Weekly Hub</h1>
            </div>
            <div class="week-selector">
              {_rz_btn_html}
              {_weekly_wrapped_html}
              <select id="hubWeek" class="search">
                {week_select_html}
              </select>
            </div>
          </div>
        </div>

        <div class="card-tabs weekly-hub-tabs" id="weeklyLeftTabs">
          <div class="tab-bar">
            {_wk_matchups_btn}
            {_wk_league_btn}
            <button class="{_wk_scorers_cls}" data-tab="scorers">Scorers</button>
            <button class="tab-btn" data-tab="optimal">Lineup{_lw_chip}</button>
            <button class="tab-btn wk-scout-tab" data-tab="scout" data-hub-open="scout">Scout</button>
            {_path_tab_html}
          </div>
          <div class="tab-panels">
            {_wk_matchups_panel}
            <div class="{_wk_scorers_panel_cls}" data-tab="scorers">
              <div class="week-main-panels">
                {main_panel_html}
              </div>
            </div>
            <div class="tab-panel" data-tab="optimal">
              <div id="optimalLineupContent" aria-live="polite">{optimal_panel_content}</div>
            </div>
          </div>
        </div>
      </main>
    </div>
    {_scout_modal_html}
    {_path_modal_html}

<script>
// Weekly Hub is a single one-section-at-a-time tab switcher: Matchups (default) /
// Scorers / Scout / Lineup. The matchup cards live in the Matchups panel; the
// top scorers live in the Scorers panel. (The Week Leaders highlights band
// was removed 2026-12-30: the League Scores rail carries the week now.)
// The week-change JS below finds .week-main-panels and
// #weeklyMatchupsContainer by selector regardless of which panel holds
// them, so re-renders keep working.

(function() {{
  var leagueId  = {league_js};
  var platform  = {platform_js};
  var season    = {season_js};

  var sel = document.getElementById('hubWeek');
  if (!sel) return;
  if (sel.__hubWeekBound) return;
  sel.__hubWeekBound = true;

  var matchupsContainer = document.getElementById('weeklyMatchupsContainer');
  var mainContainer = document.querySelector('.week-main-panels');

  function showLoading() {{
    // Invalidate the old week's marker before the replacement request starts.
    // No cover is drawn over the board while it loads (Kaedon, 2026-11-08):
    // the old card stays fully visible and the new content swaps in when it
    // lands. On a pull-to-refresh the .br-ptr spinner chip is the indicator,
    // and sel.disabled remains the loading/settle signal the PTR hook polls.
    if (matchupsContainer) {{
      matchupsContainer.querySelectorAll('.m-gotw-badge').forEach(function(badge) {{
        badge.remove();
      }});
    }}
    sel.disabled = true;
  }}

  function hideLoading() {{
    sel.disabled = false;
  }}

  var controller = null;
  var requestSeq = 0;

  // Verified-fresh settle record for the pull-to-refresh hook: the
  // change handler writes it when a load's fetch actually lands --
  // ok:true only after the fresh payload has rendered, ok:false from
  // failWeekChange. The hook below settles on THIS, never on the
  // selector's disabled flag flipping back (which also flips on
  // failure, so inferring success from it reported failed loads as
  // refreshed).
  window.__hubWeekLoad = window.__hubWeekLoad || {{ seq: 0, ok: false, at: 0 }};

  // Last week whose content rendered successfully. The selector is only
  // "committed" to a new week once its fetch succeeds; on failure we roll
  // the selector back so it can never disagree with the visible content.
  var lastGoodWeek = String(sel.value || '');

  function failWeekChange(w, mySeq) {{
    if (mySeq !== requestSeq) return;
    window.__hubWeekLoad = {{ seq: mySeq, ok: false, at: Date.now() }};
    if (lastGoodWeek && sel.value !== lastGoodWeek) {{
      sel.value = lastGoodWeek;
    }}
    if (window.showToast) {{
      window.showToast(
        'Could not load Week ' + w + '. Still showing Week ' + (lastGoodWeek || w) + '.',
        'error'
      );
    }}
  }}

  sel.addEventListener('change', function() {{
    var w = String(this.value || '');
    if (!w) return;

    if (controller) {{
      try {{ controller.abort(); }} catch (e) {{}}
    }}
    controller = (window.AbortController ? new AbortController() : null);

    var mySeq = ++requestSeq;
    showLoading();

    // Bound the wait: the controller was only ever aborted by the NEXT
    // week change, so a hung request left the selector disabled forever
    // (.finally only runs when fetch settles).
    // A timeout abort is not a user abort: it rolls the selector back via
    // failWeekChange below instead of being swallowed by the AbortError
    // early return.
    var weekTimedOut = false;
    var weekTimer = setTimeout(function() {{
      weekTimedOut = true;
      if (controller) {{ try {{ controller.abort(); }} catch (e) {{}} }}
    }}, 25000);

    var url =
      '/api/weekly-week?platform=' + encodeURIComponent(platform) +
      '&season=' + encodeURIComponent(season) +
      '&league_id=' + encodeURIComponent(leagueId) +
      '&week=' + encodeURIComponent(w);

    fetch(url, {{
      signal: controller ? controller.signal : undefined
    }})
      .then(function(res) {{
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      }})
      .then(function(data) {{
        if (mySeq !== requestSeq) return;
        if (!data || !data.ok) {{
          console.error('Failed to load week', w, data && data.error);
          failWeekChange(w, mySeq);
          return;
        }}

        if (mainContainer && typeof data.top_html === 'string') {{
          mainContainer.innerHTML =
            '<div class="week-main-panel active" data-week="' + w + '">' +
              data.top_html +
            '</div>';
        }}

        if (matchupsContainer && typeof data.matchups_html === 'string') {{
          // Keep the user on the matchup they are viewing across the
          // repaint (a same-week reload, e.g. pull-to-refresh, must not
          // throw them back to the first slide). On a real week change
          // the pairing is absent and the restore falls back to the
          // first slide.
          var _cvWeek = window.brCaptureCarouselView
            ? window.brCaptureCarouselView(matchupsContainer) : null;
          // An open Win % Graph must survive the repaint too: stash
          // its live panel before the swap and transplant it into the
          // fresh markup (same helpers the page-root swap uses), so
          // only the numbers change.
          var _wpgWeek = window.brWinGraphStash
            ? window.brWinGraphStash(matchupsContainer) : null;
          matchupsContainer.innerHTML = data.matchups_html;

          if (typeof window.resetMatchupCarousels === 'function') {{
            window.resetMatchupCarousels(matchupsContainer);
          }}
          if (_wpgWeek && window.brWinGraphRestore) {{
            window.brWinGraphRestore(matchupsContainer, _wpgWeek);
          }}
          if (typeof window.initPageRoot === 'function') {{
            window.initPageRoot(matchupsContainer);
          }}
          if (_cvWeek && window.brRestoreCarouselView) {{
            window.brRestoreCarouselView(matchupsContainer, _cvWeek);
          }}
          if (window.brInitMoments) window.brInitMoments(matchupsContainer);

          // League Scores: stash the payload that rode along with this week's
          // carousel data, and point the tabs at the new week, so the tab
          // renders instantly without a separate fetch.
          if (data.league_scores && data.league_scores.matchups) {{
            window._lsEmbeddedByWeek = window._lsEmbeddedByWeek || {{}};
            window._lsEmbeddedByWeek[String(data.league_scores.week || w)] = data.league_scores;
          }}
          var lsTabs = document.querySelector('[data-ls-tabs]');
          if (lsTabs) {{
            lsTabs.setAttribute('data-week', String(w));
            var lsView = document.querySelector('[data-ls-view="league"]');
            if (lsView) delete lsView.dataset.lsLoaded;
            // Desktop: the view lives in the left rail, always visible,
            // so reload it for the new week right away (the helper
            // no-ops when the view is not in the rail, i.e. mobile).
            if (window.brEnsureLeagueScores) window.brEnsureLeagueScores();
          }}
        }}

        // Weekly Wrapped follows the week selector: re-point the launcher at
        // the new week's lazy URL (dropping any already-fetched overlay) and
        // hide it when the week has no completed games yet.
        var wbtn = document.getElementById('weekly-wrappedLaunch');
        if (wbtn) {{
          wbtn.setAttribute('data-wrapped-url', data.wrapped_url || '');
          if (wbtn.__wrappedReset) wbtn.__wrappedReset();
          wbtn.style.display = (data.week_has_scores && data.wrapped_url) ? '' : 'none';
        }}

        // Tab availability follows the displayed week: re-evaluate
        // from the payload's per-request hub_tabs flags.
        if (data.hub_tabs && window.__hubApplyTabData) window.__hubApplyTabData(data.hub_tabs);

        // Live UI follows the displayed week too: a final or future
        // week carries week_live=false and loses the header badge /
        // auto-refresh; the live week turns them back on.
        if (typeof data.week_live === 'boolean' && window.__hubSetDisplayedLive) {{
          window.__hubSetDisplayedLive(data.week_live);
        }}

        lastGoodWeek = w;
        window.__hubWeekLoad = {{ seq: mySeq, ok: true, at: Date.now() }};
      }})
      .catch(function(err) {{
        if (err && err.name === 'AbortError' && !weekTimedOut) return;
        console.error('Error fetching week', w, err);
        failWeekChange(w, mySeq);
      }})
      .finally(function() {{
        clearTimeout(weekTimer);
        if (mySeq === requestSeq) hideLoading();
      }});
  }});

  // Pull-to-refresh (PWA): the core controller in app.js calls
  // window.brPageRefresh() when a top-of-page pull passes its threshold.
  // There is no parallel loader here: the hook re-invokes the EXISTING
  // week-change handler above with the currently selected week (same
  // /api/weekly-week fetch, same render, same failover), then waits for
  // that load to settle. Settle is the handler's verified outcome
  // record (__hubWeekLoad): success only when the fresh payload
  // rendered, and the hook rejects on a recorded failure so the core
  // refresh falls through instead of claiming success. Week/league selection is untouched and
  // the scroll position is restored when the refresh completes. A
  // soft-nav-detached selector drops the registration instead of
  // refreshing a dead page.
  // Direct (non-generic) builds bake the Scout / Lineup panels into
  // the page instead of lazy-filling them, so no lazy-tab refill
  // exists to call: refill both panels from the same tab endpoint the
  // generic script uses, swapping only their own hosts.
  window.__hubRefillBakedTabs = function() {{
    [['scout', document.querySelector('.tab-panel[data-tab="scout"]')],
     ['optimal', document.getElementById('optimalLineupContent')]].forEach(function(pair) {{
      var tab = pair[0], host = pair[1];
      if (!host) return;
      var tries = 0;
      function attempt() {{
        fetch('/api/weekly-tab?platform=' + encodeURIComponent(platform) +
          '&season=' + encodeURIComponent(season) +
          '&league_id=' + encodeURIComponent(leagueId) + '&tab=' + tab)
          .then(function(r) {{ return r.json(); }})
          .then(function(d) {{
            if (d && d.ready) {{
              host.innerHTML = d.html || '';
              if (window.initPageRoot) window.initPageRoot(host);
              if (tab === 'optimal' && window.__hubSetSwapChip) {{
                window.__hubSetSwapChip(
                  typeof d.swap_count === 'number' ? d.swap_count : null);
              }}
              return;
            }}
            if (tries++ < 8) setTimeout(attempt, 2000);
          }})
          .catch(function() {{ if (tries++ < 8) setTimeout(attempt, 3000); }});
      }}
      attempt();
    }});
  }};

  window.brPageRefresh = function() {{
    if (sel.isConnected === false) {{
      delete window.brPageRefresh;
      return Promise.resolve();
    }}
    var y = Math.max(window.scrollY || window.pageYOffset || 0,
      (document.documentElement && document.documentElement.scrollTop) || 0,
      (document.body && document.body.scrollTop) || 0);
    return new Promise(function(resolve, reject) {{
      var started = Date.now();
      function restoreScroll() {{
        try {{ window.scrollTo(0, y); }} catch (e) {{}}
        if (document.documentElement) document.documentElement.scrollTop = y;
        if (document.body) document.body.scrollTop = y;
      }}
      try {{ sel.dispatchEvent(new Event('change')); }}
      catch (e) {{ reject(new Error('weekly hub refresh dispatch failed')); return; }}
      var iv = setInterval(function() {{
        var elapsed = Date.now() - started;
        // Settle = the change handler recorded a VERIFIED outcome
        // for a load that started with this dispatch (__hubWeekLoad,
        // written only by the fetch's success render or by
        // failWeekChange). Success resolves; a recorded failure
        // REJECTS so the core refresh falls through to the document
        // path instead of reporting a refresh that never landed --
        // the old settle (sel.disabled flipping back) fired on
        // failure too, so failed loads read as successes. The cap
        // mirrors the handler's own 25 s fetch timeout, with margin.
        var rec = window.__hubWeekLoad;
        if (rec && rec.at >= started) {{
          clearInterval(iv);
          restoreScroll();
          if (!rec.ok) {{ reject(new Error('weekly hub load failed')); return; }}
          // The week payload does not cover the Scout / Lineup tabs:
          // refill them from /api/weekly-tab as part of the same
          // refresh (the lazy-tab refill on generic bodies, the baked
          // panel refill on direct builds; both ready-poll in the
          // background, as on first fill).
          if (window.__hubRefillLazyTabs) window.__hubRefillLazyTabs();
          else if (window.__hubRefillBakedTabs) window.__hubRefillBakedTabs();
          resolve();
          return;
        }}
        if (elapsed > 30000) {{
          clearInterval(iv);
          restoreScroll();
          reject(new Error('weekly hub load timed out'));
        }}
      }}, 100);
    }});
  }};
}})();

// ── Weekly: game-day auto-refresh ──────────────────────────────────────────────
(function() {{
  var sel = document.getElementById('hubWeek');
  if (!sel) return;

  // Live state of the DISPLAYED week (baked server-side for the initial
  // week; the week-change handler re-stamps it from the payload's
  // week_live flag, so switching to a final or future week turns the
  // badge and the poll off, and switching back to the live week turns
  // them on again).
  var _displayedLive = {games_today_js};

  // Live badge next to "Weekly Hub" h2, synced to the displayed week.
  function _syncLiveBadge() {{
    var h2 = document.querySelector('.card-header-row h1');
    if (!h2) return;
    var badge = h2.querySelector('.weekly-live-badge');
    if (_displayedLive && !badge) {{
      badge = document.createElement('span');
      badge.className = 'weekly-live-badge';
      badge.textContent = 'LIVE';
      h2.appendChild(badge);
    }} else if (!_displayedLive && badge) {{
      badge.remove();
    }}
  }}
  window.__hubSetDisplayedLive = function(on) {{
    _displayedLive = !!on;
    _syncLiveBadge();
  }};
  _syncLiveBadge();

  // Auto-refresh the week every 20 s, but only while the displayed week
  // is live: the interval stays armed so a week change can turn it back
  // on, and each tick no-ops for a final / not-yet-started displayed week.
  var _autoRefreshSeq = 0;
  // Polls never read league_scores, so ls=0 skips building it server-side;
  // the response ETag is stored and sent back so an unchanged poll answers
  // 304 with no body to download or repaint.
  var _autoWeek = '';
  var _autoEtag = null;
  setInterval(function() {{
    if (!_displayedLive) return;
    var w = String(sel.value || '');
    if (!w) return;
    if (w !== _autoWeek) {{ _autoWeek = w; _autoEtag = null; }}
    var mySeq = ++_autoRefreshSeq;
    var url = '/api/weekly-week?platform=' + encodeURIComponent({platform_js}) +
      '&season=' + encodeURIComponent({season_js}) +
      '&league_id=' + encodeURIComponent({league_js}) +
      '&week=' + encodeURIComponent(w) + '&ls=0';
    var _autoHeaders = _autoEtag ? {{ 'If-None-Match': _autoEtag }} : {{}};
    fetch(url, {{ headers: _autoHeaders }}).then(function(res) {{
      if (res.status === 304) return null; // unchanged since the last poll
      if (!res.ok) throw new Error('HTTP ' + res.status);
      var _et = res.headers.get('ETag');
      if (_et) _autoEtag = _et;
      return res.json();
    }}).then(function(data) {{
      if (!data || !data.ok || mySeq !== _autoRefreshSeq) return; // stale or error
      var mainContainer = document.querySelector('.week-main-panels');
      var matchupsContainer = document.getElementById('weeklyMatchupsContainer');
      if (mainContainer && typeof data.top_html === 'string') {{
        mainContainer.innerHTML = '<div class="week-main-panel active" data-week="' + w + '">' + data.top_html + '</div>';
      }}
      if (matchupsContainer && typeof data.matchups_html === 'string') {{
        // The 20 s live repaint must not change the matchup the user
        // is looking at: capture the visible slide before the swap
        // and restore it by pairing afterwards.
        var _cvAuto = window.brCaptureCarouselView
          ? window.brCaptureCarouselView(matchupsContainer) : null;
        // Same for an open Win % Graph: stash the live panel before
        // the swap, transplant it after -- the poll must never wipe
        // a graph the user has open.
        var _wpgAuto = window.brWinGraphStash
          ? window.brWinGraphStash(matchupsContainer) : null;
        var _applyMatchups = function() {{
          matchupsContainer.innerHTML = data.matchups_html;
          if (typeof window.resetMatchupCarousels === 'function') window.resetMatchupCarousels(matchupsContainer);
          if (_wpgAuto && window.brWinGraphRestore) window.brWinGraphRestore(matchupsContainer, _wpgAuto);
          if (typeof window.initPageRoot === 'function') window.initPageRoot(matchupsContainer);
          if (_cvAuto && window.brRestoreCarouselView) window.brRestoreCarouselView(matchupsContainer, _cvAuto);
          if (window.brInitMoments) window.brInitMoments(matchupsContainer);
        }};
        // Tween win-probability bars and count up scores that moved since the
        // last refresh; falls back to the score flash, then a plain swap,
        // when the helpers are unavailable (reduced motion snaps inside).
        if (window.brAnimateMatchupRefresh) window.brAnimateMatchupRefresh(matchupsContainer, data.matchups_html, _applyMatchups);
        else if (window.brFlashUpdates) window.brFlashUpdates(matchupsContainer, '.m-score-val', _applyMatchups);
        else _applyMatchups();
      }}
      if (data.hub_tabs && window.__hubApplyTabData) window.__hubApplyTabData(data.hub_tabs);
      // A week that goes final mid-poll turns its own badge/poll off.
      if (typeof data.week_live === 'boolean' && window.__hubSetDisplayedLive) {{
        window.__hubSetDisplayedLive(data.week_live);
      }}
    }}).catch(function() {{}});
  }}, 20000);
}})();

// Activate a weekly left-tab by name and switch its panel
function wkActivateTab(tab) {{
  var container = document.getElementById('weeklyLeftTabs');
  if (!container) return;
  // 'league' has no panel of its own: on mobile it is the League Scores
  // view inside the Matchups panel, driven through the ls-tabs machinery.
  // On desktop the League tab is hidden and the ls-tabs row inside the
  // carousel column does this job, so fall back to the desktop default.
  if (tab === 'path') {{
    // Playoff Path is a modal fired from its tab (2026-12-30), never a
    // panel: open it and leave the current panel/tab state untouched.
    var pathBtn = container.querySelector('.tab-btn[data-tab="path"]');
    if (pathBtn && window.__hubOpenPath) window.__hubOpenPath(pathBtn);
    return;
  }}
  if (tab === 'scout') {{
    // Scout is a modal now (2026-12-30), not a panel: on desktop the
    // base view stays on the rail default (Scorers). Scout still
    // carries the selected-tab state (so it survives breakpoint
    // crossings like any other tab); the modal is its view. The lazy
    // fill kicks for generic bodies, then the modal opens.
    if (window.matchMedia('(min-width: 1100px)').matches) {{
      wkActivateTab('scorers');
    }}
    container.querySelectorAll('.tab-btn').forEach(function(b) {{
      b.classList.toggle('active', b.getAttribute('data-tab') === 'scout');
    }});
    if (window.__hubFillTab) window.__hubFillTab('scout');
    if (window.hubOpenModal) window.hubOpenModal('hubScoutModal');
    return;
  }}
  if (tab === 'league') {{
    if (window.matchMedia('(min-width: 1100px)').matches) {{
      tab = 'scorers';
    }} else {{
      container.querySelectorAll('.tab-btn').forEach(function(b) {{
        b.classList.toggle('active', b.getAttribute('data-tab') === 'league');
      }});
      container.querySelectorAll('.tab-panel').forEach(function(p) {{
        p.classList.toggle('active', p.getAttribute('data-tab') === 'matchups');
      }});
      var lsLeagueBtn = document.querySelector('[data-ls-tab="league"]');
      if (lsLeagueBtn) lsLeagueBtn.click();
      return;
    }}
  }}
  container.querySelectorAll('.tab-btn').forEach(function(b) {{ b.classList.remove('active'); }});
  container.querySelectorAll('.tab-panel').forEach(function(p) {{ p.classList.remove('active'); }});
  var btn   = container.querySelector('.tab-btn[data-tab="' + tab + '"]');
  var panel = container.querySelector('.tab-panel[data-tab="' + tab + '"]');
  if (btn)   btn.classList.add('active');
  if (panel) panel.classList.add('active');
}}

// ── Per-week tab availability (Kaedon's standing rule, 2026-12-30:
// "all tabs should hide in weeks where they have no data") ─────────
// A tab renders only when it has real content for the DISPLAYED
// week: Lineup/Scout hide when the resolved viewer has no matchup
// that week; Scorers hides when the week produced no scorer rows
// (no played games and no projection pool). Playoff Path keeps its
// own availability windows and is never governed here. Flags arrive
// with every /api/weekly-week payload (hub_tabs, resolved per
// request server-side); the initial page derives the same flags from
// the DOM it was served with. An unresolved viewer (no roster id)
// keeps Lineup/Scout - tabs are hidden only on a POSITIVE
// resolved-and-no-game determination, never on a resolution failure.
// If the active tab hides, fall back to the first visible tab for
// the current mode so no orphaned active state or empty panel can
// be reached.
function wkApplyHubTabData(flags) {{
  var container = document.getElementById('weeklyLeftTabs');
  if (!container || !flags) return;
  var map = {{ scorers: flags.scorers, optimal: flags.lineup, scout: flags.scout }};
  Object.keys(map).forEach(function(name) {{
    var show = map[name];
    if (show === undefined || show === null) return;
    var btn = container.querySelector('.tab-btn[data-tab="' + name + '"]');
    if (btn) btn.classList.toggle('hub-tab-nodata', !show);
  }});
  var active = container.querySelector('.tab-btn.active');
  if (active && active.classList.contains('hub-tab-nodata')) {{
    var desktop = window.matchMedia('(min-width: 1100px)').matches;
    var order = desktop ? ['scorers', 'optimal'] : ['matchups', 'league', 'scorers', 'optimal'];
    for (var i = 0; i < order.length; i++) {{
      var b = container.querySelector('.tab-btn[data-tab="' + order[i] + '"]');
      if (b && !b.classList.contains('hub-tab-nodata') && b.style.display !== 'none') {{
        wkActivateTab(order[i]);
        break;
      }}
    }}
  }}
}}
window.__hubApplyTabData = wkApplyHubTabData;

// Initial-load derivation from the served DOM: the viewer's matchup
// presence from the week's slides (same data-mb-*-rid attributes the
// generic personalization reads), scorer presence from the rows the
// panel actually rendered. Anything indeterminate stays null, which
// wkApplyHubTabData treats as "keep".
function wkDeriveHubTabFlags() {{
  var rid = (window._viewerRid != null && String(window._viewerRid) !== '')
    ? String(window._viewerRid) : '';
  var hasMatchup = null;
  var mc = document.getElementById('weeklyMatchupsContainer');
  var slides = mc ? mc.querySelectorAll('[data-mb-left-rid], [data-mb-right-rid]') : [];
  if (rid && slides.length) {{
    hasMatchup = false;
    slides.forEach(function(s) {{
      if (s.getAttribute('data-mb-left-rid') === rid
          || s.getAttribute('data-mb-right-rid') === rid) hasMatchup = true;
    }});
  }}
  var panel = document.querySelector('#weeklyLeftTabs .wk-scorers-panel');
  var scorers = panel ? !!panel.querySelector('.wk-srow') : null;
  return {{ scorers: scorers, lineup: hasMatchup, scout: hasMatchup }};
}}

// Activate left tab from ?tab= query param (e.g. ?tab=scout, ?tab=optimal).
// Exposed globally so soft-nav can re-apply it after DOM swaps; the IIFE
// below runs it once on initial page load.
window.wkActivateTabFromUrl = function() {{
  var tabParam = new URLSearchParams(window.location.search).get('tab');
  if (!tabParam) return false;
  if (typeof wkActivateTab === 'function') {{
    var container = document.getElementById('weeklyLeftTabs');
    if (!container) return false;
    var btn = container.querySelector('.tab-btn[data-tab=\"' + tabParam + '\"]');
    if (!btn) return false;
    if (btn.classList.contains('hub-tab-nodata')) return false;
    wkActivateTab(tabParam);
    return true;
  }}
  return false;
}};
(function() {{
  window.wkActivateTabFromUrl();
}})();

// Mobile League tab routing. The generic card-tab handler toggles panels
// by data-tab and there is no league panel, so intercept League clicks in
// the capture phase (before the button's own handler runs) and drive
// wkActivateTab('league') instead. Leaving League for any other tab first
// restores the carousel view inside the Matchups panel. Bound once: the
// hub body can be swapped in again by soft navigation.
if (!window.__wkLeagueTabBound && document.addEventListener) {{
  window.__wkLeagueTabBound = true;
  document.addEventListener('click', function(e) {{
    var btn = e.target && e.target.closest ? e.target.closest('#weeklyLeftTabs .tab-btn') : null;
    if (!btn) return;
    var tab = btn.getAttribute('data-tab');
    if (tab === 'scout') {{
      // Scout opens its modal at every width (tab in the rail bar on
      // desktop, fifth tab on mobile). Stop the generic card-tab
      // handler from hunting for a scout panel that no longer exists.
      e.preventDefault();
      e.stopPropagation();
      wkActivateTab('scout');
      try {{
        var su = new URL(location.href);
        su.searchParams.set('tab', 'scout');
        history.replaceState(null, '', su.toString());
      }} catch (err) {{}}
      return;
    }}
    if (tab === 'path') {{
      // Playoff Path tab fires its modal at every width; there is no
      // path panel for the generic handler to switch to.
      e.preventDefault();
      e.stopPropagation();
      wkActivateTab('path');
      return;
    }}
    if (window.matchMedia('(min-width: 1100px)').matches) return;
    var leagueView = document.querySelector('[data-ls-view="league"]');
    var leagueShown = !!(leagueView && !leagueView.hidden);
    if (tab === 'league') {{
      e.preventDefault();
      e.stopPropagation();
      wkActivateTab('league');
      try {{
        var u = new URL(location.href);
        u.searchParams.set('tab', 'league');
        history.replaceState(null, '', u.toString());
      }} catch (err) {{}}
    }} else if (leagueShown) {{
      var mb = document.querySelector('[data-ls-tab="matchup"]');
      if (mb) mb.click();
    }}
  }}, true);
}}

// Desktop layout (>=1100px): a THREE-column row (Kaedon, 2026-12-29, approved mock
// weekly-hub-centered-matchup-mock): the League Scores list in a slim
// LEFT rail (262px, sticky), the matchup carousel as the CENTER hero
// (1fr), and the Scorers/Lineup tabs in a slim RIGHT rail (302px,
// sticky). The desktop My Matchup / League Scores toggle is gone: the
// ls-tabs node stays in the shell for mobile, but on desktop the
// League Scores view node itself moves into the left rail and loads
// immediately. Below 1100px it stays the single tab card (the mobile
// layout, five tabs: Matchups / League / Scorers / Scout / Lineup),
// Matchups first. Nodes are moved, not duplicated, so the week-change /
// live-refresh JS keeps finding them.
(function() {{
  var tabs = document.getElementById('weeklyLeftTabs');
  if (!tabs || tabs.__wkReflow) return;
  tabs.__wkReflow = true;
  var pageLayout = tabs.closest('.page-layout');
  var main = tabs.closest('.page-main');
  if (!pageLayout || !main) return;
  var mq = window.matchMedia('(min-width: 1100px)');

  // Initial tab for the first reflow: honor ?tab= when it names a real tab
  // (so the tab survives full-page reloads, including the service-worker
  // nav-fresh auto-reload), otherwise fall back to the per-mode default.
  function wkValidTabName(name) {{
    if (!name) return null;
    return tabs.querySelector('.tab-btn[data-tab="' + name + '"]') ? name : null;
  }}
  function wkCurrentTabName() {{
    var b = tabs.querySelector('.tab-btn.active');
    return wkValidTabName(b ? b.getAttribute('data-tab') : null);
  }}
  var initialTab = wkValidTabName(new URLSearchParams(window.location.search).get('tab'));

  function toDesktop(tab) {{
    if (tabs.__mode === 'desktop') return;
    var bar   = tabs.querySelector('.tab-bar');
    var mcEl  = document.getElementById('weeklyMatchupsContainer');
    var shell = mcEl ? mcEl.closest('.matchups-shell') : null;
    if (!bar || !shell) return;
    // Leaving mobile: if the League Scores view is showing inside the
    // shell, restore the carousel first (its tab machinery unhides the
    // carousel node).
    var leagueView = document.querySelector('[data-ls-view="league"]');
    if (leagueView && !leagueView.hidden) {{
      var mb = document.querySelector('[data-ls-tab="matchup"]');
      if (mb) mb.click();
    }}
    var three = document.createElement('div');
    three.className = 'wk-hub-three wk-desktop-three';
    var leftRail = document.createElement('aside');
    leftRail.className = 'hub-rail hub-rail-left card';
    leftRail.setAttribute('aria-label', 'League Scores');
    var railTitle = document.createElement('div');
    railTitle.className = 'hub-rail-title';
    var railName = document.createElement('span');
    railName.textContent = 'League Scores';
    var railMeta = document.createElement('span');
    railMeta.className = 'hub-rail-meta';
    railMeta.setAttribute('data-hub-rail-meta', '');
    railTitle.appendChild(railName);
    railTitle.appendChild(railMeta);
    leftRail.appendChild(railTitle);
    var centerCol = document.createElement('div'); centerCol.className = 'wk-hub-col wk-hub-col-match';
    var rightCol = document.createElement('div');  rightCol.className = 'wk-hub-col wk-hub-col-tabs';
    main.insertBefore(three, tabs);
    if (leagueView) {{
      // League Scores -> left rail, always visible on desktop. The
      // ls-tabs toggle stays behind in the shell (CSS hides it at this
      // width); the rail loads the list immediately instead of waiting
      // for a tab click that no longer exists here. The reflow script
      // can run before the app bundle defines brEnsureLeagueScores, so
      // retry on DOMContentLoaded and once more shortly after (the
      // loader itself is idempotent).
      leftRail.appendChild(leagueView);
      leagueView.hidden = false;
      var ensureRail = function() {{
        if (window.brEnsureLeagueScores) window.brEnsureLeagueScores();
      }};
      ensureRail();
      document.addEventListener('DOMContentLoaded', ensureRail);
      setTimeout(ensureRail, 1500);
    }}
    centerCol.appendChild(shell);       // matchup carousel -> center hero
    rightCol.appendChild(tabs);         // tabs card -> right rail
    three.appendChild(leftRail);
    three.appendChild(centerCol);
    three.appendChild(rightCol);
    var mBtn = bar.querySelector('.tab-btn[data-tab="matchups"]');
    if (mBtn) mBtn.style.display = 'none';
    wkActivateTab(tab || initialTab || 'scorers');
    tabs.classList.add('wk-desktop');
    tabs.__mode = 'desktop';
  }}

  function toMobile(tab) {{
    if (tabs.__mode === 'mobile') return;
    var bar    = tabs.querySelector('.tab-bar');
    var mPanel = tabs.querySelector('.tab-panel[data-tab="matchups"]');
    var mcEl   = document.getElementById('weeklyMatchupsContainer');
    var shell  = mcEl ? mcEl.closest('.matchups-shell') : null;
    // League Scores view -> back inside the shell, hidden, where the
    // mobile Scores tab's ls machinery expects it.
    var leagueView = document.querySelector('[data-ls-view="league"]');
    if (leagueView && shell) {{
      var lsTabs = shell.querySelector('[data-ls-tabs]');
      if (lsTabs) lsTabs.insertAdjacentElement('afterend', leagueView);
      else shell.appendChild(leagueView);
      leagueView.hidden = true;
    }}
    if (shell && mPanel) mPanel.appendChild(shell);           // matchup -> back in its tab
    var three = main.querySelector('.wk-desktop-three');
    if (three) {{ main.insertBefore(tabs, three); main.removeChild(three); }}
    if (bar) {{
      var mBtn = bar.querySelector('.tab-btn[data-tab="matchups"]');
      if (mBtn) mBtn.style.display = '';
    }}
    wkActivateTab(tab || initialTab || ({show_matchups_js} ? 'matchups' : 'scorers'));
    tabs.classList.remove('wk-desktop');
    tabs.__mode = 'mobile';
  }}

  function apply() {{ if (mq.matches) toDesktop(); else toMobile(); }}
  apply();
  // Per-week tab availability for the week the page was served with
  // (week changes re-apply from the payload's hub_tabs flags).
  if (window.__hubApplyTabData) window.__hubApplyTabData(wkDeriveHubTabFlags());
  function onMqChange() {{
    // Crossing the 1100px breakpoint must not reset the tab the user is on.
    var cur = wkCurrentTabName();
    if (mq.matches) toDesktop(cur); else toMobile(cur);
  }}
  if (mq.addEventListener) mq.addEventListener('change', onMqChange);
  else if (mq.addListener) mq.addListener(onMqChange);
}})();
</script>
""" + _WK_OPT_SEG_JS + _WK_SCOUT_SHOWALL_JS + _WK_HUB_MODALS_JS
    if generic:
        body += _hub_generic_script(platform, season, league_id)
    return body


def _hub_generic_script(platform, season, league_id) -> str:
    """Client personalization for the cached generic Weekly Hub body.

    Runs at body parse time (before the app bundle initializes the
    carousel on DOMContentLoaded):
    - moves the viewer's matchup slide first in the carousel,
    - upgrades the viewer's win moment on the current week,
    - moves the parked Moments launcher under the viewer's slide,
    - lazy-fills the Scout / Lineup tabs from /api/weekly-tab on first
      open (per-viewer, never cached).
    """
    import json as _json

    qs = (
        "platform=" + str(platform) + "&season=" + str(season)
        + "&league_id=" + str(league_id)
    )
    return f"""
<script>
(function() {{
  var qs = {_json.dumps(qs)};
  var rid = window._viewerRid;
  var hasViewer = rid !== undefined && rid !== null && String(rid) !== '';
  var mySlide = null;
  if (hasViewer) {{
    var slides = document.querySelectorAll('#weeklyMatchupsContainer .m-slide');
    slides.forEach(function(s) {{
      if (mySlide) return;
      if (s.getAttribute('data-mb-left-rid') === String(rid)
          || s.getAttribute('data-mb-right-rid') === String(rid)) mySlide = s;
    }});
    if (mySlide && mySlide.parentElement) {{
      mySlide.parentElement.insertBefore(mySlide, mySlide.parentElement.firstChild);
      if (mySlide.getAttribute('data-br-moment') === 'matchupwin'
          && mySlide.hasAttribute('data-mo-proj')) {{
        var wonSide = mySlide.getAttribute('data-mo-win');
        var wonRid = wonSide === 'left'
          ? mySlide.getAttribute('data-mb-left-rid')
          : mySlide.getAttribute('data-mb-right-rid');
        if (wonRid === String(rid)) {{
          mySlide.setAttribute('data-br-moment', 'whistle');
          mySlide.setAttribute('data-br-confetti', 'green');
          mySlide.setAttribute('data-br-confetti-delay', '250');
        }}
      }}
      var hub = document.querySelector('[data-rzm-hub-holder] [data-rzm-hub]');
      if (hub) {{
        var dots = mySlide.querySelector('.m-dots');
        if (dots) dots.insertAdjacentElement('afterend', hub);
        else mySlide.insertBefore(hub, mySlide.firstChild);
      }}
    }}
  }}
  var loaded = {{}};
  // Exposed so the modal openers (rail launcher, mobile Scout tab
  // routing) can kick the same fill the tab clicks use.
  window.__hubFillTab = fillTab;
  function fillTab(tab, force) {{
    if (loaded[tab] && !force) return;
    loaded[tab] = true;
    var slot = document.querySelector('[data-hub-lazy-tab="' + tab + '"]');
    if (!slot) return;
    var tries = 0;
    function attempt() {{
      fetch('/api/weekly-tab?' + qs + '&tab=' + tab)
        .then(function(r) {{ return r.json(); }})
        .then(function(d) {{
          if (d && d.ready) {{
            var host = tab === 'optimal'
              ? document.getElementById('optimalLineupContent') : slot.parentElement;
            // The hub's Lineup panel renders the compact rail shape
            // the endpoint built (starters, or the no-lineup note);
            // the full body is stashed for the rail's "view full
            // lineup history" toggle instead of being squeezed into
            // the rail itself.
            if (tab === 'optimal') window.__hubLineupFullHtml = d.html || '';
            var fillHtml = (tab === 'optimal' && d.rail_html) ? d.rail_html : d.html;
            if (host) host.innerHTML = fillHtml || '';
            if (window.initPageRoot) window.initPageRoot(host);
            if (tab === 'optimal' && window.__hubSetSwapChip) {{
              window.__hubSetSwapChip(
                typeof d.swap_count === 'number' ? d.swap_count : null);
            }}
            if (tab === 'scout' && window.__hubSetScoutSummary) {{
              window.__hubSetScoutSummary(d.scout_summary || null);
            }}
            return;
          }}
          if (tries++ < 8) setTimeout(attempt, 2000);
        }})
        .catch(function() {{ if (tries++ < 8) setTimeout(attempt, 3000); }});
    }}
    attempt();
  }}
  document.addEventListener('click', function(e) {{
    var btn = e.target && e.target.closest ? e.target.closest('#weeklyLeftTabs .tab-btn') : null;
    if (!btn) return;
    var tab = btn.getAttribute('data-tab');
    if (tab === 'scout' || tab === 'optimal') fillTab(tab);
  }});
  // Refresh entry point for the hub's own brPageRefresh: refill any
  // lazy tab that was filled this visit (never-filled tabs keep their
  // first-click fill). The attempt loop polls the tab endpoint until
  // it reports ready, exactly as the first fill does.
  window.__hubRefillLazyTabs = function() {{
    ['scout', 'optimal'].forEach(function(t) {{
      if (loaded[t]) fillTab(t, true);
    }});
  }};
}})();
</script>"""


_WK_HUB_MODALS_JS = """
<script>
// Scout / Playoff Path modals (2026-12-30). Both reports live in
// .for-modal shells rendered with the hub body; the rail/mobile tab
// buttons (routed through wkActivateTab) and the mobile Matchups
// panel's Playoff Path row open them via the [data-hub-open] hooks
// below. Bound once at document level: the hub body can be swapped
// in again by soft navigation.
window.hubOpenModal = function(id) {
  var o = document.getElementById(id);
  if (o) o.hidden = false;
};
window.hubCloseModal = function(o) {
  if (o) o.hidden = true;
};
// Kept for the /api/weekly-tab fill's call contract: the Scout
// launcher card that carried the summary line is gone (Scout is a
// tab now), so there is nothing to stamp - the fill's scout_summary
// is simply unused.
window.__hubSetScoutSummary = function(s) {};
(function() {
  if (window.__wkHubModalsBound) return;
  window.__wkHubModalsBound = true;

  function loadPlayoffPath(btn) {
    var panel = document.getElementById('playoffPathPanel');
    if (!panel) return;
    var TTL = 5 * 60 * 1000;
    var loadedAt = parseInt(panel.dataset.loadedAt || '0', 10);
    if (loadedAt && Date.now() - loadedAt < TTL) return;
    panel.dataset.loadedAt = String(Date.now());
    var q = '?platform=' + encodeURIComponent(btn.getAttribute('data-platform') || '') +
      '&league_id=' + encodeURIComponent(btn.getAttribute('data-league-id') || '') +
      '&season=' + encodeURIComponent(btn.getAttribute('data-season') || '');
    var scenQ = (window._viewerRid != null && String(window._viewerRid) !== '')
      ? q + '&roster_id=' + encodeURIComponent(String(window._viewerRid)) : q;
    Promise.all([
      fetch('/api/playoff-odds' + q).then(function(r) { return r.json(); }).catch(function() { return null; }),
      fetch('/api/playoff-scenarios' + scenQ).then(function(r) { return r.ok ? r.json() : null; }).catch(function() { return null; }),
    ]).then(function(res) {
      var oddsData = res[0], scen = res[1];
      if (oddsData && oddsData.is_complete && scen && scen.bracket_path) {
        // Same fallback chain as the standings Playoff Path panel: a
        // personal path with real content, else the league's real
        // bracket (the Playoff Picture tree, server-rendered), else
        // an honest one-liner - never the subtitle alone (the
        // blank-modal bug from Kaedon's live review, 2026-12-30).
        if (window._bracketPathHasContent && _bracketPathHasContent(scen.bracket_path)) {
          panel.innerHTML = _renderBracketPath(scen.bracket_path);
        } else if (scen.bracket_html && window._renderBracketHtml) {
          panel.innerHTML = _renderBracketHtml(scen.bracket_html);
        } else if (window._renderBracketUnavailable) {
          panel.innerHTML = _renderBracketUnavailable();
        } else {
          panel.innerHTML = _renderBracketPath(scen.bracket_path);
        }
        if (window.normalizeClickableAccessibility) normalizeClickableAccessibility(panel);
        return;
      }
      if (oddsData && oddsData.is_complete && scen && scen.bracket_html
          && window._renderBracketHtml) {
        panel.innerHTML = _renderBracketHtml(scen.bracket_html);
        if (window.normalizeClickableAccessibility) normalizeClickableAccessibility(panel);
        return;
      }
      if (!oddsData || oddsData.error || !oddsData.odds || !oddsData.odds.length
          || oddsData.is_complete || !scen || !scen.show) {
        // The scenarios gate says no Path for this league right now:
        // remove the entries outright (rail tab + mobile row, never
        // a placeholder), mirroring the Playoff Path tab's own
        // removal behaviour.
        document.querySelectorAll('[data-hub-open="path"]').forEach(function(el) {
          el.remove();
        });
        var ov = document.getElementById('hubPathModal');
        if (ov) ov.hidden = true;
        return;
      }
      panel.innerHTML = _renderPlayoffPath(oddsData, scen);
      if (window.normalizeClickableAccessibility) normalizeClickableAccessibility(panel);
    });
  }

  // wkActivateTab's path case routes here: open the modal and kick
  // the (TTL-guarded) scenarios load off the tab's own data attrs.
  window.__hubOpenPath = function(btn) {
    window.hubOpenModal('hubPathModal');
    if (btn) loadPlayoffPath(btn);
  };

  document.addEventListener('click', function(e) {
    var t = e.target;
    if (!t || !t.closest) return;
    var lwBtn = t.closest('[data-lw-full-toggle]');
    if (lwBtn) {
      // Swap the full Lineup body into the panel host: baked into an
      // inert template on direct builds, stashed by the lazy fill on
      // generic bodies. No source, no-op (the note stays).
      var host = document.getElementById('optimalLineupContent');
      var tpl = document.getElementById('hubLineupFullTpl');
      var full = tpl ? tpl.innerHTML : (window.__hubLineupFullHtml || '');
      if (host && full) {
        host.innerHTML = full;
        if (window.initPageRoot) window.initPageRoot(host);
      }
      return;
    }
    var opener = t.closest('[data-hub-open]');
    if (opener) {
      var kind = opener.getAttribute('data-hub-open');
      if (kind === 'scout') {
        if (window.__hubFillTab) window.__hubFillTab('scout');
        window.hubOpenModal('hubScoutModal');
      } else if (kind === 'path') {
        window.hubOpenModal('hubPathModal');
        loadPlayoffPath(opener);
      }
      return;
    }
    var closer = t.closest('[data-hub-modal-close]');
    if (closer) {
      var ov1 = closer.closest('.hub-modal-overlay');
      if (ov1) ov1.hidden = true;
      return;
    }
    if (t.classList && t.classList.contains('hub-modal-overlay')) {
      t.hidden = true;
    }
  });
  document.addEventListener('keydown', function(e) {
    if (e.key !== 'Escape') return;
    document.querySelectorAll('.hub-modal-overlay').forEach(function(o) {
      o.hidden = true;
    });
  });
})();
</script>
"""


_WK_SCOUT_SHOWALL_JS = """
<script>
// Scout threats show-all toggle. Delegated at document level (bound once)
// because the Scout fragment is lazy-filled and refilled via innerHTML by
// the hub loaders, which drops any handler (and any inline <script>) inside
// the fragment itself - that is why the button was dead on the live site.
(function() {
  if (window.__wkScoutShowAllBound) return;
  window.__wkScoutShowAllBound = true;
  document.addEventListener('click', function(e) {
    var btn = e.target && e.target.closest ? e.target.closest('[data-showall]') : null;
    if (!btn) return;
    var report = btn.closest('.scout-report');
    if (!report) return;
    var extra = report.querySelector('.scout-threat-extra');
    if (!extra) return;
    var show = extra.hidden;
    extra.hidden = !show;
    btn.textContent = show ? btn.getAttribute('data-less') : btn.getAttribute('data-more');
  });
})();
</script>
"""


_WK_OPT_SEG_JS = """
<script>
// Lineup tab "N swaps" chip. The count is viewer-specific, so the
// league-cached generic hub body never bakes it into the tab bar; the
// /api/weekly-tab response carries the requesting viewer's own count
// and every Lineup fill (first fill, refresh refill, baked-panel
// refill) stamps it here. A null / zero count removes the chip, which
// matches the direct build's rule (no chip when there are no swaps).
window.__hubSetSwapChip = function(n) {
  var btn = document.querySelector(
    '#weeklyLeftTabs .tab-btn[data-tab="optimal"]');
  if (!btn) return;
  var chip = btn.querySelector('.wk-tab-cnt');
  if (typeof n === 'number' && n > 0) {
    if (!chip) {
      chip = document.createElement('span');
      chip.className = 'wk-tab-cnt';
      btn.appendChild(chip);
    }
    chip.textContent = n + ' swaps';
  } else if (chip) {
    chip.remove();
  }
};
</script>
<script>
// Lineup This Week / History segmented switch. Delegated at document level
// (bound once) because the Lineup fragment is swapped via innerHTML by the
// opt-nav loader, which would drop any handler bound inside the fragment.
(function() {
  if (window.__wkOptSegBound) return;
  window.__wkOptSegBound = true;
  document.addEventListener('click', function(e) {
    var btn = e.target && e.target.closest ? e.target.closest('[data-opt-seg]') : null;
    if (!btn) return;
    var host = document.getElementById('optimalLineupContent');
    if (!host || !host.contains(btn)) return;
    var name = btn.getAttribute('data-opt-seg');
    host.querySelectorAll('[data-opt-seg]').forEach(function(b) {
      b.classList.toggle('active', b === btn);
    });
    host.querySelectorAll('[data-opt-panel]').forEach(function(p) {
      p.hidden = p.getAttribute('data-opt-panel') !== name;
    });
  });
})();
</script>
"""
