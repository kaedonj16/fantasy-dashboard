"""In-season dashboard HTML builder.

Moved from app.py so the Flask monolith can keep shrinking. Helpers that still
live in app.py are lazy-imported inside the builder (request time).
"""
from __future__ import annotations


def playoff_opponent_updates(opp_starters, players_index) -> list:
    """Opponent update lines for a playoff week, from the CURRENT
    opponent snapshot only (the matchup's starter list + the players
    index's status fields — the same snapshot the matchup card
    renders). A starter ruled Out or on IR, and an empty starter
    slot, are facts of this snapshot; a lineup SWAP is not claimed,
    because there is no prior opponent snapshot here to diff against.
    Returns up to 3 plain lines; [] when nothing is flagged.
    """
    lines: list = []
    starters = list(opp_starters or [])
    if any(s is None for s in starters):
        lines.append("Opponent has an empty starter slot")
    for s in starters:
        if not s:
            continue
        pid = s.get("pid")
        meta = {}
        if pid is not None:
            meta = (players_index or {}).get(pid) or (players_index or {}).get(str(pid)) or {}
        name = str(s.get("name") or meta.get("full_name") or meta.get("name") or "")
        if not name:
            continue
        inj = str(meta.get("injury_status") or "").strip().upper()
        status = str(meta.get("status") or "").strip().upper()
        if inj == "OUT" or status == "OUT":
            lines.append(f"{name} is Out")
        elif inj == "IR" or status == "IR":
            lines.append(f"{name} is on IR")
    seen: list = []
    for line in lines:
        if line not in seen:
            seen.append(line)
    return seen[:3]


def championship_hero_tile(viewer_roster_id, final_rids, left_rid,
                           right_rid, left_name, right_name,
                           left_win_prob):
    """Championship-week hero tile, or None.

    Collapses the hero odds area onto the championship game itself
    when the bracket CONFIRMS the viewer's current matchup is the
    final: the viewer and their opponent are both confirmed finalists
    (``final_rids`` from the bracket) and the matchup pairs them. The
    value is the game's own win probability for the viewer (the same
    number the matchup slide's win bar shows), so the hero never
    prints two different percentages for the same game. Anything
    unconfirmed — no bracket final, a semifinalist, a different
    opponent, no win probability — returns None and the caller keeps
    the Title Odds tile.
    """
    if not viewer_roster_id or not final_rids:
        return None
    vid = str(viewer_roster_id)
    finals = {str(r) for r in final_rids}
    if vid not in finals:
        return None
    l_rid, r_rid = str(left_rid or ""), str(right_rid or "")
    if vid == l_rid:
        opp_rid, opp_name = r_rid, right_name
        wp = left_win_prob
    elif vid == r_rid:
        opp_rid, opp_name = l_rid, left_name
        wp = None if left_win_prob is None else 1.0 - float(left_win_prob)
    else:
        return None
    if not opp_rid or opp_rid not in finals or wp is None:
        return None
    try:
        pct = round(float(wp) * 100)
    except (TypeError, ValueError):
        return None
    sub = f"vs {opp_name}" if opp_name else ""
    return ("Championship", f"{pct}%", sub)


def no_matchup_postseason_plan(info, *, winners_complete=False,
                                 losers_complete=False):
    """Dashboard no-matchup state from a ``postseason_card_info`` read.

    ``info`` is the fail-closed bracket state for the viewer (see
    utils.standings.postseason_card_info): every state returned here
    is positively confirmed by the bracket, and anything else (a team
    with a current-round match the provider did not serve, an
    appearance only in a future match or feeder spec, a partial
    bracket) returns None so the dashboard renders no postseason card
    at all rather than a manufactured one.

    ``winners_complete`` / ``losers_complete`` say the bracket's own
    final is decided; they are what turns a confirmed elimination
    into Season Over (and unlocks the league Season Recap). Returns a
    dict with ``state`` in playoff_bye / toilet_bye / eliminated /
    season_over plus the bracket facts the card renders.
    """
    if not info:
        return None
    kind = info.get("kind")
    complete = losers_complete if kind == "losers" else winners_complete
    if info.get("placement"):
        return {"state": "season_over", "kind": kind,
                "placement": info["placement"]}
    if info.get("is_bye"):
        return {
            "state": "toilet_bye" if kind == "losers" else "playoff_bye",
            "kind": kind,
            "feeding_match": info.get("feeding_match"),
            "feeding_advances": info.get("feeding_advances"),
            "next_opponent_rid": info.get("next_opponent_rid"),
            "enter_round": info.get("round"),
            "enter_round_label": info.get("round_label") or "",
        }
    if info.get("eliminated"):
        if complete:
            return {"state": "season_over", "kind": kind, "placement": None}
        return {"state": "eliminated", "kind": kind,
                "last_round_label": info.get("round_label") or ""}
    return None


def render_no_matchup_card(*, title, subtitle, body_html="",
                           extra_html="", href="", link_text="View all",
                           link_attrs=""):
    """The dashboard no-matchup card: the SAME shell as the matchup
    preview card (os-card os-matchup-preview + os-section-head), with
    the state as the title instead of a fake "This Week's Matchup".
    One shared renderer for every no-matchup state; states differ
    only in title, subtitle and the body/extra HTML they pass in.
    ``link_attrs`` is raw attribute text for the head link (the
    eliminated state marks it as the in-place recap toggle).
    """
    import html as _html

    link = ""
    if href:
        link = (
            f'<a class="os-section-link" '
            f'href="{_html.escape(str(href), quote=True)}"'
            f'{(" " + link_attrs) if link_attrs else ""}>'
            f'{_html.escape(str(link_text))} &rarr;</a>'
        )
    return f"""
    <section class="os-card os-matchup-preview" id="dash-sec-matchup">
      <div class="os-section-head">
        <div class="os-section-head-content">
          <h2 class="os-section-title">{_html.escape(str(title))}</h2>
          <div class="os-section-subtitle">{_html.escape(str(subtitle))}</div>
        </div>
        <div class="os-section-head-actions">
          {link}
        </div>
      </div>
      {body_html}
      {extra_html}
    </section>
    """


def _hero_record_details(team_rows, viewer_owner, owner_to_rid=None,
                         by_rid=None, div_records=None):
    """Shared math for the dashboard hero's "Your record" card.

    Returns a dict with ``record`` (overall record, plus the division
    record in parens in a league with 2+ divisions, e.g. ``"8-2 (5-0)"``),
    ``seed`` (playoff seed from ``assign_playoff_seeds``: division winners
    ahead of wild cards, then wins, division win%, PF, PA), ``div_place``
    (the viewer's place inside his own division in the standings table's
    within-division order, or ``None`` when divisions do not apply),
    ``div_id`` and ``use_div``. Returns ``None`` when the viewer has no row.

    ``team_rows`` are mappings with owner/Wins/Losses/Ties/PF/PA keys.
    """
    from utils.standings_divisions import (
        assign_playoff_seeds,
        division_win_pct,
        format_record,
    )

    rows = list(team_rows or [])
    if not rows or not viewer_owner:
        return None
    by_rid = by_rid or {}
    div_records = div_records or {}

    def _rid_for(owner):
        rid = (owner_to_rid or {}).get(str(owner))
        try:
            return int(rid)
        except (TypeError, ValueError):
            return None

    def _div_for(owner):
        rid_i = _rid_for(owner)
        if rid_i is None:
            return 0
        try:
            return int(by_rid.get(rid_i) or by_rid.get(str(rid_i)) or 0)
        except (TypeError, ValueError):
            return 0

    _use_div = len({d for d in (_div_for(r.get("owner")) for r in rows) if d}) >= 2

    def _div_record_for(owner):
        if not _use_div or not _div_for(owner):
            return None
        rid_i = _rid_for(owner)
        if rid_i is None:
            return None
        return div_records.get(rid_i) or div_records.get(str(rid_i)) or (0, 0, 0)

    def _num(row, key):
        try:
            return float(row.get(key, 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    for _row in rows:
        if str(_row.get("owner")) != str(viewer_owner):
            continue
        _record = format_record(
            int(_num(_row, "Wins")), int(_num(_row, "Losses")),
            int(_num(_row, "Ties")), _div_record_for(_row.get("owner")),
        )
        _viewer_div = _div_for(_row.get("owner"))
        _seed_teams = [
            {"wins": _num(r, "Wins"), "ties": _num(r, "Ties"),
             "pf": _num(r, "PF"), "pa": _num(r, "PA"),
             "division": _div_for(r.get("owner")),
             "div_record": _div_record_for(r.get("owner"))}
            for r in rows
        ]
        _seeds = assign_playoff_seeds(_seed_teams)
        _idx = next(
            i for i, r in enumerate(rows)
            if str(r.get("owner")) == str(viewer_owner)
        )
        _seed = int(_seeds[_idx])
        _div_place = None
        if _use_div and _viewer_div:
            # Place inside the viewer's own division, in the standings
            # table's within-division order.
            _group = [r for r in rows if _div_for(r.get("owner")) == _viewer_div]
            _group.sort(key=lambda r: (
                -_num(r, "Wins"),
                -division_win_pct(_div_record_for(r.get("owner"))),
                -_num(r, "PF"),
                _num(r, "PA"),
            ))
            _div_place = next(
                i + 1 for i, r in enumerate(_group)
                if str(r.get("owner")) == str(viewer_owner)
            )
        return {
            "record": _record,
            "seed": _seed,
            "div_place": (int(_div_place) if _div_place is not None else None),
            "div_id": int(_viewer_div or 0),
            "use_div": bool(_use_div and _viewer_div),
        }
    return None


def hero_record_and_rank(team_rows, viewer_owner, owner_to_rid=None,
                         by_rid=None, div_records=None):
    """``(record, rank)`` for the dashboard hero's "Your record" card.

    The record respects divisions the same way the standings tables do:
    in a league with 2+ divisions it reads ``"8-2 (5-0)"`` (overall, then
    vs division opponents). The rank is the viewer's place *inside his own
    division*, ordered the way the standings table orders a division:
    overall wins, then division win%, then PF, then PA. So 2nd in his
    division reads "2nd" even when his playoff seed is lower. Flat
    leagues get the plain record and the overall standings seed from
    ``assign_playoff_seeds`` (wins, division win%, PF, PA).

    ``team_rows`` are mappings with owner/Wins/Losses/Ties/PF/PA keys.
    Returns ``None`` when the viewer has no row.
    """
    _details = _hero_record_details(
        team_rows, viewer_owner, owner_to_rid=owner_to_rid,
        by_rid=by_rid, div_records=div_records,
    )
    if not _details:
        return None
    _rank = _details["div_place"] if _details["use_div"] else _details["seed"]
    return _details["record"], int(_rank)


def hero_record_and_standing(team_rows, viewer_owner, owner_to_rid=None,
                             by_rid=None, div_records=None, div_names=None):
    """``(record, standing)`` for the dashboard hero's "Your record" card.

    ``standing`` is the line shown under the record. In a league with 2+
    divisions it shows BOTH races: the viewer's place inside his own
    division and his playoff seed, e.g. ``"2nd in East • 3rd seed"``.
    The division label is ``div_names[div_id]`` when a real name is
    available, otherwise the line falls back to ``"2nd in division •
    3rd seed"``. Both parts show even when they are the same number
    (a division leader who is also the top seed reads ``"1st in East •
    1st seed"``). Flat leagues get just the overall ordinal, e.g.
    ``"2nd"``, exactly as the hero showed before.

    Returns ``None`` when the viewer has no row.
    """
    from utils.format import ordinal as _ordinal

    _details = _hero_record_details(
        team_rows, viewer_owner, owner_to_rid=owner_to_rid,
        by_rid=by_rid, div_records=div_records,
    )
    if not _details:
        return None
    if not _details["use_div"]:
        return _details["record"], _ordinal(_details["seed"])
    _div_id = _details["div_id"]
    _label = None
    for _key in (_div_id, str(_div_id)):
        _candidate = (div_names or {}).get(_key)
        if isinstance(_candidate, str) and _candidate.strip():
            _label = _candidate.strip()
            break
    _place = f"{_ordinal(_details['div_place'])} in {_label or 'division'}"
    _standing = f"{_place} • {_ordinal(_details['seed'])} seed"
    return _details["record"], _standing


def _dashboard_prep(ctx: dict) -> dict:
    """Finalized frame + last finalized week for a league ctx.

    Shared by build_dashboard_body and the per-viewer dashboard section
    helpers so every dashboard surface derives them identically. Tour /
    empty leagues can hand over a columnless or empty frame: missing
    ``finalized`` means "no completed weeks".
    """
    import pandas as pd

    df_weekly = ctx.get("df_weekly")
    if (
        df_weekly is not None
        and not getattr(df_weekly, "empty", True)
        and "finalized" in getattr(df_weekly, "columns", [])
    ):
        finalized_df = df_weekly[df_weekly["finalized"] == True].copy()
    else:
        finalized_df = pd.DataFrame()
    if not finalized_df.empty and "week" in finalized_df.columns:
        last_final_week = int(finalized_df["week"].max())
    else:
        last_final_week = 0
    return {"finalized_df": finalized_df, "last_final_week": last_final_week}


def _dashboard_matchup_state(ctx: dict, *, last_final_week: int) -> dict:
    """Matchup preview computation for the dashboard.

    Extracted verbatim from build_dashboard_body so the shell-first
    section API renders the identical section without rebuilding the
    whole body. Returns the assembled preview section plus the hero
    inputs the body reads from the same computation (the win probability
    the slide reports back, the sorted matchup list, the resolved
    matchup week, and the preview gate), so the hero tile and the
    matchup card can never quote two different numbers for one game.
    """
    from app import (  # noqa: E402  (lazy: avoids a circular import at module load)
        _compute_fpts_against,
        _league_is_redraft,
        _nfl_offseason_mode,
        _scoring_format_from_settings,
        html,
        logger,
        render_matchup_slide,
        url_for,
    )
    from utils.league_payload import (
        show_matchup_preview as _show_matchup_preview_for,
    )

    league_id = ctx["league_id"]
    season = ctx["current_season"]
    platform = ctx.get("platform", "sleeper")
    rosters = ctx["rosters"]
    current_week = ctx["current_week"]
    players_index = ctx["players_index"]
    teams_index = ctx["teams_index"]
    statuses = ctx["statuses"]
    proj_by_week = ctx["proj_by_week"]
    matchups_by_week = ctx["matchups_by_week"]
    team_game_lookup = ctx["team_game_lookup"]
    viewer = ctx.get("viewer") or {}
    viewer_roster_id = viewer.get("viewer_roster_id")

    _fpts_against_dash = _compute_fpts_against(
        season,
        scoring=_scoring_format_from_settings(ctx.get("scoring_settings")),
    )
    _dash_vid = str(viewer_roster_id or "")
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
    from utils.matchup_schedule import resolve_matchup_week
    matchup_week = resolve_matchup_week(current_week, matchups_by_week)
    # Playoff-week gate for the dashboard's playoff-only matchup extras
    # (need line on the slide, opponent updates, hero Final tags): the
    # matchup week has reached the league's own playoff start. Unknown
    # start = no playoff extras, never a hardcoded week.
    try:
        _pws_slide = int((ctx.get("league_settings") or {}).get(
            "playoff_week_start") or 0)
    except (TypeError, ValueError):
        _pws_slide = 0
    _dash_playoff_week = bool(
        _pws_slide and matchup_week and int(matchup_week) >= _pws_slide)
    _dash_matchups = sorted(
        matchups_by_week.get(matchup_week, []) or matchups_by_week.get(str(matchup_week), []) or [],
        key=lambda m: 0 if _dash_vid and _dash_vid in (str((m.get("left") or {}).get("roster_id", "")),
                                                       str((m.get("right") or {}).get("roster_id", ""))) else 1,
    ) if _show_matchup_preview else []
    _viewer_in_dash = bool(_dash_vid) and any(
        _dash_vid in (
            str((m.get("left") or {}).get("roster_id", "")),
            str((m.get("right") or {}).get("roster_id", "")),
        )
        for m in _dash_matchups
    )
    _dash_win_prob: dict = {}

    def _render_dash_slide_week(_m, _week):
        # Same compact slide for another week (a no-matchup state's
        # next-week game or final game). Defined beside _render_dash_slide
        # for the same reason: the preview block below keeps exactly
        # ONE direct slide render, of the viewer's own matchup.
        return render_matchup_slide(
            season,
            _m,
            _week,
            last_final_week,
            status_by_pid=(statuses.get(_week) or statuses.get(str(_week)) or {}).get("statuses", {}) or {},
            projections=proj_by_week,
            players=players_index,
            teams=teams_index,
            team_game_lookup=team_game_lookup,
            fpts_against=_fpts_against_dash,
            compact=True,
            scoring_settings=ctx.get("raw_scoring_settings") or ctx.get("scoring_settings"),
            div_records=_dash_div_records,
            div_by_rid=_dash_div_by_rid,
            league_id=str(league_id),
        )

    def _render_dash_slide(_m):
        # Bye-week feeding slide renderer, defined outside the preview
        # block below so the dashboard still renders exactly ONE slide
        # in that block (the viewer's first matchup). Its closure inputs
        # (_dash_div_records, _dash_div_by_rid, _dash_schedule_lookup)
        # are bound inside the preview block before this is ever called.
        return render_matchup_slide(
            season,
            _m,
            matchup_week,
            last_final_week,
            status_by_pid=(statuses.get(matchup_week) or statuses.get(str(matchup_week)) or {}).get("statuses", {}) or {},
            projections=proj_by_week,
            players=players_index,
            teams=teams_index,
            team_game_lookup=team_game_lookup,
            fpts_against=_fpts_against_dash,
            compact=True,
            scoring_settings=ctx.get("raw_scoring_settings") or ctx.get("scoring_settings"),
            div_records=_dash_div_records,
            div_by_rid=_dash_div_by_rid,
            league_id=str(league_id),
            schedule_lookup=_dash_schedule_lookup,
            win_prob_out=_dash_win_prob,
            viewer_roster_id=(_dash_vid or None) if _dash_playoff_week else None,
        )

    if _show_matchup_preview:
        from utils.standings_divisions import division_records_for_ctx, div_map_for_ctx
        _dash_div_records = division_records_for_ctx(ctx)
        _dash_div_by_rid = div_map_for_ctx(ctx)
        # Only the first slide is ever displayed (the sort above puts the
        # viewer's matchup first); rendering the rest was pure waste, one
        # full slide render per league matchup on every dashboard load.
        # The slide reports its win probability back through
        # _dash_win_prob so the hero tile below shows the SAME number
        # the matchup card's win bar shows, by construction.
        # One win sim: hand the compact slide the SAME schedule lookup
        # the full Matchups-page slide builds internally, so its sim
        # runs on identical inputs (compact slides never load it
        # themselves). Guarded: any failure keeps the old behaviour.
        try:
            from dashboard_services.matchups import slide_shared_lookups as _dash_shared
            _dash_schedule_lookup = _dash_shared(season, matchup_week)[2]
        except Exception:
            _dash_schedule_lookup = None
        _dash_preview_slide = render_matchup_slide(
            season,
            _dash_matchups[0],
            matchup_week,
            last_final_week,
            status_by_pid=(statuses.get(matchup_week) or statuses.get(str(matchup_week)) or {}).get("statuses", {}) or {},
            projections=proj_by_week,
            players=players_index,
            teams=teams_index,
            team_game_lookup=team_game_lookup,
            fpts_against=_fpts_against_dash,
            compact=True,
            scoring_settings=ctx.get("raw_scoring_settings") or ctx.get("scoring_settings"),
            div_records=_dash_div_records,
            div_by_rid=_dash_div_by_rid,
            league_id=str(league_id),
            schedule_lookup=_dash_schedule_lookup,
            win_prob_out=_dash_win_prob,
            viewer_roster_id=(_dash_vid or None) if _dash_playoff_week else None,
        ) if _dash_matchups else ""
        _matchup_href = ""
        try:
            _matchup_href = url_for(
                "page_weekly", platform=platform, season=season, league_id=str(league_id)
            )
        except Exception:
            _matchup_href = ""
        matchup_html = ""  # dashboard redesign: preview card uses slides[0]
    else:
        matchup_html = ""
        _dash_preview_slide = ""

    # Playoff bracket next step (playoff weeks only, from the real
    # winners bracket): a team playing this week gets a win-and-advance
    # line under its matchup; a team on a bye gets the FEEDING matchup
    # (the game whose winner it plays next) rendered in the preview
    # slot with the same slide template, instead of an empty Bye slot.
    # Anything the bracket cannot determine leaves the display exactly
    # as it was.
    _dash_next_line = ""
    _dash_bye_feeding = False
    _dash_bye_enter_label = ""
    try:
        _pws_dash = int((ctx.get("league_settings") or {}).get(
            "playoff_week_start") or 0)
        if (viewer_roster_id and _pws_dash
                and int(matchup_week or 0) >= _pws_dash
                and _show_matchup_preview):
            from dashboard_services.platform_api import (
                get_bracket as _get_bracket_dash,
            )
            from utils.standings import (
                bracket_next_step as _bns_dash,
                bracket_round_name as _brn_dash,
            )
            _wb_dash = _get_bracket_dash(
                platform, str(league_id), "winners", int(season)) or []
            _step_dash = _bns_dash(_wb_dash, viewer_roster_id)
            if _step_dash:
                _names_dash = ctx.get("roster_map") or {}

                def _nm_dash(_r):
                    return str(_names_dash.get(str(_r))
                               or _names_dash.get(_r) or "")

                _viewer_in_dash = any(
                    _dash_vid in (
                        str((m.get("left") or {}).get("roster_id", "")),
                        str((m.get("right") or {}).get("roster_id", "")),
                    )
                    for m in _dash_matchups
                )
                if _step_dash.get("is_bye") and not _viewer_in_dash:
                    _feed = _step_dash.get("feeding_match")
                    if _feed:
                        _fpair = {str(_feed.get("t1")), str(_feed.get("t2"))}
                        _feed_mu = next(
                            (m for m in _dash_matchups
                             if {str((m.get("left") or {}).get("roster_id", "")),
                                 str((m.get("right") or {}).get("roster_id", ""))}
                             == _fpair),
                            None,
                        )
                        if _feed_mu is not None:
                            _feed_slide = _render_dash_slide(_feed_mu)
                            if _feed_slide:
                                _dash_preview_slide = _feed_slide
                                _dash_bye_feeding = True
                                _rn = _brn_dash(
                                    _step_dash.get("current_round"),
                                    _step_dash.get("total_rounds"))
                                _dash_bye_enter_label = _rn
                                _dash_next_line = (
                                    "Your next opponent: winner faces you"
                                    + (f" in the {_rn}" if _rn else "")
                                )
                elif _viewer_in_dash and _step_dash.get("next_match") is not None:
                    _label_dash = ""
                    if _step_dash.get("next_opponent_rid") is not None:
                        _label_dash = _nm_dash(
                            _step_dash["next_opponent_rid"])
                    elif _step_dash.get("next_winner_of") is not None:
                        _wo = _step_dash["next_winner_of"]
                        _a = _nm_dash(_wo.get("t1"))
                        _b = _nm_dash(_wo.get("t2"))
                        if _a and _b:
                            _label_dash = f"winner of {_a} vs {_b}"
                    if _label_dash:
                        _rn = _brn_dash(
                            _step_dash.get("next_round"),
                            _step_dash.get("total_rounds"))
                        _dash_next_line = (
                            f"Winner faces {_label_dash}"
                            + (f" in the {_rn}" if _rn else "")
                        )
    except Exception:
        logger.debug("dashboard playoff next step failed", exc_info=True)
        _dash_next_line = ""
        _dash_bye_feeding = False

    # Opponent updates (playoff weeks only): facts of the CURRENT
    # opponent snapshot — a starter Out / on IR, an empty starter
    # slot — rendered as a labelled line under the matchup. No swap
    # is ever claimed: there is no prior opponent snapshot to diff.
    _dash_opp_updates: list = []
    try:
        if (_dash_playoff_week and _dash_matchups
                and not _dash_bye_feeding and _dash_vid):
            _m0 = _dash_matchups[0]
            _l0 = _m0.get("left") or {}
            _r0 = _m0.get("right") or {}
            _opp_side = None
            if str(_l0.get("roster_id", "")) == _dash_vid:
                _opp_side = _r0
            elif str(_r0.get("roster_id", "")) == _dash_vid:
                _opp_side = _l0
            if _opp_side is not None:
                _dash_opp_updates = playoff_opponent_updates(
                    _opp_side.get("starters"), players_index)
    except Exception:
        logger.debug("dashboard opponent updates failed", exc_info=True)
        _dash_opp_updates = []

    # ---- No-matchup states (Kaedon, 2026-12-22) ----
    # When the viewer has NO matchup for the resolved week, the card
    # must not present another team's game as "This Week's Matchup".
    # It renders a state card in the same shell instead (see
    # render_no_matchup_card), derived fail-closed: postseason states
    # come only from postseason_card_info's positive bracket
    # confirmation, and when nothing is confirmed the card is hidden
    # outright rather than filled with someone else's slide.
    _nomatch_plan = None
    _nomatch_slide = ""
    _nomatch_pre = ""
    _nomatch_extra = ""
    _nomatch_title = ""
    _nomatch_subtitle = ""
    _nomatch_href = ""
    _nomatch_link_text = "View all"
    _nomatch_link_attrs = ""
    _nomatch_recap_panel = ""
    _dash_hide_matchup_card = False
    if viewer_roster_id and _show_matchup_preview and not _viewer_in_dash:
        _dash_hide_matchup_card = True
        try:
            _nomatch_href = url_for(
                "page_weekly", platform=platform, season=season,
                league_id=str(league_id),
            )
        except Exception:
            _nomatch_href = ""
        _names_nm = ctx.get("roster_map") or {}

        def _nm_name(_r):
            return str(_names_nm.get(str(_r)) or _names_nm.get(_r) or "")

        def _nm_line(_text, locked=False):
            _cls = "os-matchup-next os-matchup-next-locked" if locked \
                else "os-matchup-next"
            return f'<div class="{_cls}">{html.escape(str(_text))}</div>'

        def _nm_tracker_line():
            # The Offseason Impact Tracker exists only in NFL
            # offseason mode (its page redirects and its API 404s
            # outside it), so it is a link ONLY when that signal is
            # actually on; otherwise a locked line, never a next step.
            try:
                from dashboard_services.api import (
                    get_nfl_state as _get_nfl_state_nm,
                )
                if _nfl_offseason_mode(_get_nfl_state_nm() or {}, season):
                    _th = url_for(
                        "page_impact_tracker", platform=platform,
                        season=season, league_id=str(league_id),
                    )
                    return (
                        '<div class="os-matchup-next">'
                        f'<a class="os-section-link" '
                        f'href="{html.escape(str(_th), quote=True)}">'
                        "Offseason Impact Tracker &rarr;</a></div>"
                    )
            except Exception:
                logger.debug("dashboard tracker gate failed", exc_info=True)
            return _nm_line(
                "Offseason Tracker is not available yet. It turns on "
                "only when NFL offseason mode starts.", locked=True)

        try:
            if _dash_bye_feeding:
                # Winners-bracket bye, already confirmed above: the
                # feeding game is the rendered slide. The bye is
                # stated once, in the title.
                _nomatch_plan = {"state": "playoff_bye"}
                _nomatch_slide = _dash_preview_slide
                _nomatch_title = "On Bye"
                _nomatch_subtitle = f"Week {int(matchup_week)} · Playoffs"
                _nomatch_link_text = "View bracket"
                _adv = "You advance straight to the next round."
                if _dash_bye_enter_label:
                    # Enter week = week after the feeding round's span
                    # ends (a two-week feeding round ends a week later
                    # than the old +1 assumed). The preview stamps the
                    # span on each playoff match; fall back to +1.
                    _enter_wk = int(matchup_week) + 1
                    try:
                        for _m_span in (_dash_matchups or []):
                            _sp = _m_span.get("round_span")
                            if _sp and len(_sp) == 2:
                                _enter_wk = int(_sp[1]) + 1
                                break
                    except Exception:
                        pass
                    _adv = (f"You advance straight to the "
                            f"{_dash_bye_enter_label} in Week "
                            f"{_enter_wk}.")
                _nomatch_pre = (
                    _nm_line(_adv)
                    + _nm_line("The feeding game below decides who "
                               "you get next.")
                )
            elif _dash_playoff_week:
                from dashboard_services.platform_api import (
                    get_bracket as _get_bracket_nm,
                )
                from utils.standings import (
                    bracket_final_match as _bfm_nm,
                    postseason_card_info as _pci_nm,
                )
                _wb_nm = _get_bracket_nm(
                    platform, str(league_id), "winners", int(season)) or []
                _lb_nm = _get_bracket_nm(
                    platform, str(league_id), "losers", int(season)) or []
                _rounds_nm = sorted({
                    int(b.get("r")) for b in list(_wb_nm) + list(_lb_nm)
                    if isinstance(b, dict)
                    and str(b.get("r") or "").isdigit()
                })
                _info_nm = None
                _cur_nm = None
                _spans_nm = {}
                if _rounds_nm:
                    # Shared span resolver (two-week rounds): the old
                    # week-offset mapping named the next round in a
                    # round's second week, and enter-week math assumed
                    # one week per round.
                    try:
                        from dashboard_services.service import (
                            playoff_round_for_week as _prfw_nm,
                            playoff_round_week_spans as _prws_nm,
                        )
                        _st_nm = ctx.get("league_settings") or {}
                        _spans_nm = _prws_nm(
                            _pws_slide, _rounds_nm, _st_nm) or {}
                        _ri_nm = _prfw_nm(
                            _pws_slide, _rounds_nm, _st_nm,
                            int(matchup_week or 0))
                    except Exception:
                        _ri_nm = None
                    if _ri_nm is not None:
                        _cur_nm = _ri_nm["round"]
                    else:
                        _off_nm = max(
                            0, int(matchup_week or 0) - int(_pws_slide or 0))
                        _cur_nm = _rounds_nm[min(_off_nm, len(_rounds_nm) - 1)]
                    _info_nm = _pci_nm(
                        _wb_nm, _lb_nm, _dash_vid, _cur_nm)

                def _bracket_complete(_bracket):
                    _fin = _bfm_nm(_bracket)
                    return bool(_fin and _fin.get("w") is not None)

                _plan_nm = no_matchup_postseason_plan(
                    _info_nm,
                    winners_complete=_bracket_complete(_wb_nm),
                    losers_complete=_bracket_complete(_lb_nm),
                )
                if _plan_nm is not None:
                    _state_nm = _plan_nm["state"]
                    _nomatch_plan = _plan_nm
                    if _state_nm in ("playoff_bye", "toilet_bye"):
                        _nomatch_title = "On Bye"
                        _nomatch_link_text = "View bracket"
                        _enter_nm = _plan_nm.get("enter_round")
                        _enter_week_nm = None
                        try:
                            # Enter week = first week of the enter
                            # round's span (two-week rounds shift it
                            # past the old one-week-per-round math).
                            if _spans_nm and int(_enter_nm) in _spans_nm:
                                _enter_week_nm = int(
                                    _spans_nm[int(_enter_nm)][0])
                            else:
                                _enter_week_nm = int(matchup_week) + (
                                    int(_enter_nm) - int(_cur_nm))
                        except (TypeError, ValueError):
                            _enter_week_nm = None
                        _label_nm = _plan_nm.get("enter_round_label") or ""
                        if _state_nm == "playoff_bye":
                            _nomatch_subtitle = (
                                f"Week {int(matchup_week)} · Playoffs")
                            _adv_nm = "You advance straight to the next round."
                            if _label_nm and _enter_week_nm:
                                _adv_nm = (
                                    f"You advance straight to the "
                                    f"{_label_nm} in Week {_enter_week_nm}.")
                            elif _label_nm:
                                _adv_nm = (f"You advance straight to "
                                           f"the {_label_nm}.")
                            elif _enter_week_nm:
                                _adv_nm = (f"You advance straight to "
                                           f"Week {_enter_week_nm}.")
                            _nomatch_pre = _nm_line(_adv_nm)
                            _feed_nm = _plan_nm.get("feeding_match")
                            if _feed_nm:
                                _fpair_nm = {
                                    str(_feed_nm.get("t1")),
                                    str(_feed_nm.get("t2")),
                                }
                                _feed_mu_nm = next(
                                    (m for m in _dash_matchups
                                     if {str((m.get("left") or {}).get("roster_id", "")),
                                         str((m.get("right") or {}).get("roster_id", ""))}
                                     == _fpair_nm),
                                    None,
                                )
                                if _feed_mu_nm is not None:
                                    _nomatch_slide = _render_dash_slide(
                                        _feed_mu_nm)
                                    _nomatch_pre += _nm_line(
                                        "The feeding game below decides "
                                        "who you get next.")
                            elif _plan_nm.get("next_opponent_rid"):
                                _opp_nm = _nm_name(
                                    _plan_nm["next_opponent_rid"])
                                if _opp_nm:
                                    _nomatch_pre += _nm_line(
                                        f"Next opponent: {_opp_nm}")
                            else:
                                _nomatch_pre += _nm_line(
                                    "Feeding game not confirmed in the "
                                    "bracket yet, so no opponent preview "
                                    "is shown.")
                        else:
                            _nomatch_subtitle = (
                                f"Week {int(matchup_week)} · Toilet Bowl")
                            _next_nm = "Next game: "
                            if _enter_nm:
                                _next_nm += f"Losers Round {int(_enter_nm)}"
                            if _enter_week_nm:
                                _next_nm += (
                                    f"{', ' if _enter_nm else ''}"
                                    f"Week {_enter_week_nm}")
                            _nomatch_pre = _nm_line(_next_nm + ".")
                            _feed_nm = _plan_nm.get("feeding_match")
                            if _feed_nm:
                                _fpair_nm = {
                                    str(_feed_nm.get("t1")),
                                    str(_feed_nm.get("t2")),
                                }
                                _feed_mu_nm = next(
                                    (m for m in _dash_matchups
                                     if {str((m.get("left") or {}).get("roster_id", "")),
                                         str((m.get("right") or {}).get("roster_id", ""))}
                                     == _fpair_nm),
                                    None,
                                )
                                if _feed_mu_nm is not None:
                                    _nomatch_slide = _render_dash_slide(
                                        _feed_mu_nm)
                    elif _state_nm == "eliminated":
                        # The final game really happened: render it as
                        # the compact slide it was. Your Recap (the
                        # personal Season in Review card on this
                        # dashboard) opens at elimination; the league
                        # Season Recap stays locked until the
                        # Championship is final.
                        for _w_nm in range(int(last_final_week or 0), 0, -1):
                            _found_nm = None
                            for _m_nm in (
                                    matchups_by_week.get(_w_nm, [])
                                    or matchups_by_week.get(str(_w_nm), [])
                                    or []):
                                if _dash_vid in (
                                        str((_m_nm.get("left") or {}).get("roster_id", "")),
                                        str((_m_nm.get("right") or {}).get("roster_id", ""))):
                                    _found_nm = _m_nm
                                    break
                            if _found_nm is not None:
                                _nomatch_slide = _render_dash_slide_week(
                                    _found_nm, _w_nm)
                                break
                        _nomatch_title = "Your Recap"
                        _nomatch_subtitle = f"Week {int(matchup_week)}"
                        if _plan_nm.get("last_round_label"):
                            _nomatch_subtitle += (
                                f" · {_plan_nm['last_round_label']} · Final")
                        _nomatch_link_text = "View recap"
                        _nomatch_href = "#dash-sec-season-review"
                        # Compact (Kaedon, 2026-12-29: the four stacked
                        # state lines made the card too tall): the ready
                        # line and its link share ONE row, and the two
                        # locked lines merge into one row. When the
                        # tracker is actually live its link keeps its
                        # own row instead of the merged locked text.
                        _tracker_nm = _nm_tracker_line()
                        if "os-section-link" in _tracker_nm:
                            _locked_nm = (
                                _nm_line(
                                    "League Season Recap unlocks after "
                                    "the Championship.", locked=True)
                                + _tracker_nm)
                        else:
                            _locked_nm = _nm_line(
                                "League Season Recap unlocks after the "
                                "Championship. Offseason Tracker opens "
                                "when NFL offseason mode starts.",
                                locked=True)
                        _nomatch_extra = (
                            '<div class="os-matchup-next">'
                            "Your Recap is ready. "
                            '<a class="os-section-link" '
                            'href="#dash-sec-season-review">'
                            "View Your Recap &rarr;</a></div>"
                            + _locked_nm
                        )
                        # Open in place (Kaedon, 2026-12-29): when the
                        # rail Season in Review sat at the bottom of the
                        # left column, the anchor jump clamped at the
                        # page bottom and the recap never reached the
                        # top of the screen -- the click read as "just
                        # scrolls to the bottom". Embed the same review
                        # card in a hidden panel inside THIS card and
                        # mark both recap links as its toggle; the
                        # anchor href stays as the no-JS fallback.
                        try:
                            _review_nm = dashboard_season_review_html(ctx)
                        except Exception:
                            logger.debug(
                                "dashboard recap panel failed",
                                exc_info=True)
                            _review_nm = ""
                        if _review_nm:
                            _nomatch_recap_panel = (
                                '<div class="os-recap-panel" '
                                'id="dash-recap-panel" hidden>'
                                + _review_nm + "</div>")
                            _nomatch_extra = _nomatch_extra.replace(
                                '<a class="os-section-link" '
                                'href="#dash-sec-season-review">',
                                '<a class="os-section-link" '
                                'data-recap-toggle="1" '
                                'aria-expanded="false" '
                                'href="#dash-sec-season-review">',
                            ) + _nomatch_recap_panel
                            _nomatch_link_attrs = (
                                'data-recap-toggle="1" '
                                'aria-expanded="false"')
                        # Personal Wrapped, live (Kaedon, 2026-12-30):
                        # "Your Recap" is the viewer's PERSONAL Season
                        # Wrapped deck, generated from the live season
                        # at elimination -- not the Season in Review
                        # stat card. When the cheap probe passes (the
                        # viewer's team name resolves from the roster
                        # map and the season has weekly data), the
                        # ready row's one action is the shared Wrapped
                        # launcher pointed at the endpoint's live
                        # personal path, and the head link is dropped
                        # so the card has exactly one action. The
                        # endpoint re-gates fail-closed on the team's
                        # confirmed exit, so a stale card can never
                        # serve a deck early. Probe failure keeps the
                        # in-place stat panel above, untouched.
                        try:
                            from urllib.parse import quote as _quote_nm
                            from dashboard_services.pages.history_page import (  # noqa: E501
                                _wrapped_launcher_html as _launcher_nm,
                            )
                            _df_nm = ctx.get("df_weekly")
                            if (_nm_name(viewer_roster_id)
                                    and _df_nm is not None
                                    and not getattr(_df_nm, "empty", True)):
                                _wrapped_url_nm = (
                                    f"/api/history/{platform}/{season}/"
                                    f"{league_id}/wrapped"
                                    f"?history_season={season}"
                                    "&scope=personal"
                                    f"&team={_quote_nm(str(viewer_roster_id), safe='')}")
                                _nomatch_extra = (
                                    '<div class="os-matchup-next '
                                    'os-recap-cta-row">'
                                    "Your Recap is ready. "
                                    + _launcher_nm(
                                        _wrapped_url_nm,
                                        label="View Your Recap")
                                    + "</div>"
                                    + _locked_nm
                                )
                                _nomatch_recap_panel = ""
                                _nomatch_link_attrs = ""
                                _nomatch_href = ""
                        except Exception:
                            logger.debug(
                                "dashboard recap launcher failed",
                                exc_info=True)
                    elif _state_nm == "season_over":
                        _nomatch_title = "Season Recap"
                        _nomatch_subtitle = (
                            f"Week {int(matchup_week)} · Final")
                        _nomatch_link_text = "View recap"
                        try:
                            _nomatch_href = url_for(
                                "league_pages.page_history",
                                platform=platform, season=season,
                                league_id=str(league_id),
                            )
                        except Exception:
                            _nomatch_href = ""
                        _place_nm = {
                            "champion": "Champion",
                            "runner_up": "Runner-Up",
                            "toilet_champion": "Toilet Bowl Champion",
                        }.get(_plan_nm.get("placement") or "")
                        if _place_nm:
                            _nomatch_extra = _nm_line(_place_nm)
                        _nomatch_extra += _nm_line(
                            "The Championship is final, so the full "
                            "league recap is live now.")
                        _nomatch_extra += _nm_tracker_line()
            elif _dash_matchups:
                # Regular-season bye (odd-team league): other games
                # exist this week, the viewer simply has none. The
                # rest of the card is next week only.
                _nomatch_plan = {"state": "regular_bye"}
                _nomatch_title = "On Bye"
                _nomatch_subtitle = (
                    f"Week {int(matchup_week)} · Odd-team league")
                _nomatch_link_text = "View schedule"
                _next_week_nm = int(matchup_week) + 1
                _next_mu_nm = None
                for _m_nm in (
                        matchups_by_week.get(_next_week_nm, [])
                        or matchups_by_week.get(str(_next_week_nm), [])
                        or []):
                    if _dash_vid in (
                            str((_m_nm.get("left") or {}).get("roster_id", "")),
                            str((_m_nm.get("right") or {}).get("roster_id", ""))):
                        _next_mu_nm = _m_nm
                        break
                if _next_mu_nm is not None:
                    _nomatch_slide = _render_dash_slide_week(
                        _next_mu_nm, _next_week_nm)
                    _nomatch_pre = _nm_line(
                        f"Next up · Week {_next_week_nm}")
                else:
                    _nomatch_pre = _nm_line(
                        "Next opponent not posted yet.")
        except Exception:
            logger.debug("dashboard no-matchup state failed", exc_info=True)
            _nomatch_plan = None
            _nomatch_slide = ""
            _nomatch_pre = ""
            _nomatch_extra = ""
            _nomatch_link_attrs = ""
            _nomatch_recap_panel = ""

    # ---- Matchup preview card (dashboard redesign) ----
    _matchup_preview_html = ""
    if _nomatch_plan is not None:
        _matchup_preview_html = render_no_matchup_card(
            title=_nomatch_title,
            subtitle=_nomatch_subtitle,
            body_html=_nomatch_pre + _nomatch_slide,
            extra_html=_nomatch_extra,
            href=_nomatch_href,
            link_text=_nomatch_link_text,
            link_attrs=_nomatch_link_attrs,
        )
        if _nomatch_recap_panel:
            # Delegated toggle for the in-place recap panel, bound
            # once per page: section fills and in-place refresh swaps
            # re-deliver this script with the fragment, so re-runs
            # must not stack listeners.
            _matchup_preview_html += """
<script>
(function() {
  if (window.__brRecapToggle) return;
  window.__brRecapToggle = 1;
  document.addEventListener('click', function(e) {
    var a = e.target && e.target.closest
      ? e.target.closest('[data-recap-toggle]') : null;
    if (!a) return;
    var p = document.getElementById('dash-recap-panel');
    if (!p) return;
    e.preventDefault();
    p.hidden = !p.hidden;
    document.querySelectorAll('[data-recap-toggle]').forEach(
      function(x) { x.setAttribute('aria-expanded', String(!p.hidden)); });
  });
})();
</script>"""
    elif _dash_preview_slide and not _dash_hide_matchup_card:
        _mp_href = ""
        try:
            _mp_href = url_for(
                "page_weekly", platform=platform, season=season,
                league_id=str(league_id),
            )
        except Exception:
            _mp_href = ""
        _mp_sub = f"Week {int(matchup_week)}"
        if _dash_next_line:
            _mp_sub += f" · {html.escape(_dash_next_line)}" if _dash_bye_feeding else ""
        _mp_next_html = (
            f'<div class="os-matchup-next">'
            f'{html.escape(_dash_next_line)}</div>'
            if _dash_next_line and not _dash_bye_feeding else ""
        )
        if _dash_opp_updates:
            _mp_next_html += (
                '<div class="os-section-subtitle" style="margin-top:6px">'
                "Opponent update: "
                + html.escape(" · ".join(_dash_opp_updates))
                + "</div>"
            )
        _matchup_preview_html = f"""
    <section class="os-card os-matchup-preview" id="dash-sec-matchup">
      <div class="os-section-head">
        <div class="os-section-head-content">
          <h2 class="os-section-title">This Week&apos;s Matchup</h2>
          <div class="os-section-subtitle">{_mp_sub}</div>
        </div>
        <div class="os-section-head-actions">
          <a class="os-section-link" href="{html.escape(_mp_href, quote=True)}">View all &rarr;</a>
        </div>
      </div>
      {_dash_preview_slide}
      {_mp_next_html}
    </section>
    """
    return {
        "preview_html": _matchup_preview_html,
        "win_prob": _dash_win_prob,
        "matchups": _dash_matchups,
        "matchup_week": matchup_week,
        "show_preview": _show_matchup_preview,
        "viewer_rid_str": _dash_vid,
        "playoff_week": _dash_playoff_week,
        "bye_feeding": _dash_bye_feeding,
    }


def dashboard_matchup_preview_html(ctx: dict) -> str:
    """The viewer's matchup preview section for /api/dashboard-section.

    Renders only this section from the (cache-only) ctx the endpoint
    fetched, for that ctx's per-request viewer stamp -- the same markup
    build_dashboard_body inlines on the direct path.
    """
    prep = _dashboard_prep(ctx)
    return _dashboard_matchup_state(
        ctx, last_final_week=prep["last_final_week"])["preview_html"]


def _dashboard_action_queue_html(*, do_next_waiver_html, losing_trade_html,
                                 viewer_roster_id, season, current_week,
                                 platform, league_id) -> str:
    """Action queue assembly (Next Steps + losing-streak trade card,
    urgency ordering, dismissal + coachmark scripts, and the
    link-your-team / all-set fallbacks), extracted verbatim from
    build_dashboard_body so the section API renders identical markup.
    """
    from app import html, logger  # noqa: E402  (lazy: circular import)

    # The Actions queue is the default-active tab, so it must never render blank.
    # Every card above returns "" with no viewer roster (nothing is personalized)
    # or when the roster is clean this week; without a fallback the landing tab
    # looked empty/broken. Show a "link your team" prompt when unidentified, or an
    # all-clear card when identified but there is nothing to do.
    # Urgency ordering: sort cards by deadline pressure so the most time-sensitive
    # action is on top. Lineup locks at kickoff (highest), waivers process
    # mid-week, trade window is urgent only near the deadline, roster moves have
    # no hard deadline (lowest).
    def _card_urgency(key, card_html):
        if not (card_html or "").strip():
            return 0
        if key == "nextsteps":
            return 75  # unified action queue: ranked by impact internally
        if key == "trade-losing":
            return 85  # losing teams need action now, just below urgent trades
        if key == "roster":
            return 40
        return 0

    _action_cards = [
        ("nextsteps", do_next_waiver_html),
        ("trade-losing", losing_trade_html),
    ]
    _action_cards = sorted(
        [(k, h) for k, h in _action_cards if (h or "").strip()],
        key=lambda kh: -_card_urgency(kh[0], kh[1]),
    )
    if _action_cards:
        _action_inner = "".join(h for _, h in _action_cards)
    # Dismissal: persisted per card type + day so dismissed cards stay hidden
    # until tomorrow. For signed-in accounts the source of truth is the
    # server store (/api/action-dismissals, account-scoped): the script syncs
    # from it on load and writes dismiss/undo through to it, so a dismissal
    # follows the user across devices and is shared with the portfolio page.
    # localStorage remains the paint cache (and the whole store for guests).
    # Individual Next steps actions dismiss the same way, per action id
    # (nsitem- keys in the same map).
    if _action_cards:
        import json as _json

        _dismiss_script = f"""
          <script>
          (function() {{
            var SEASON = {int(season or 0)};
            var WEEK = {int(current_week or 0)};
            var PLATFORM = {_json.dumps(str(platform or "sleeper"))};
            var LEAGUE_ID = {_json.dumps(str(league_id or ""))};
            var LS_KEY = "br-actions-dismissed";
            function dismissedMap() {{
              try {{ return JSON.parse(localStorage.getItem(LS_KEY) || "{{}}"); }}
              catch (e) {{ return {{}}; }}
            }}
            function saveMap(map) {{
              try {{ localStorage.setItem(LS_KEY, JSON.stringify(map)); }} catch (e) {{}}
            }}
            function dayStr() {{
              var d = new Date();
              return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
            }}
            function cardKey(type) {{
              return type + "-" + SEASON + "-" + WEEK + "-" + dayStr();
            }}
            function itemKey(id) {{
              return "nsitem-" + id + "-" + SEASON + "-" + WEEK + "-" + dayStr();
            }}
            // An item counts as dismissed when its own key is set, when its
            // shared cross-surface key (data-ns-key, e.g. "wv:<player_id>"
            // from a portfolio dismissal) is set, or when its whole kind was
            // dismissed from the portfolio digest ("cat:<kind>").
            function itemIsDismissed(el, map) {{
              if (!el) return false;
              if (map[itemKey(el.getAttribute("data-ns-item"))]) return true;
              var ck = el.getAttribute("data-ns-key");
              if (ck && map[ck]) return true;
              var kind = el.getAttribute("data-ns-kind");
              if (kind && map["cat:" + kind]) return true;
              return false;
            }}
            // Server sync: /api/action-dismissals is the source of truth for
            // signed-in accounts (keyed by the account, so dismissals follow
            // the user across devices and between the portfolio page and
            // this dashboard). localStorage is only the paint cache here,
            // and the whole store for guests (the endpoint reports
            // synced:false for them and sync stays off).
            var SYNC_MODE = "unknown"; // "unknown" -> "server" | "guest"
            var touchedBare = {{}}; // bare keys changed before sync resolved
            function bareFromPageKey(map, bare, on) {{
              var pageKeys = [];
              if (bare.indexOf("card:") === 0) pageKeys.push(cardKey(bare.slice(5)));
              else if (bare.indexOf(":") !== -1) pageKeys.push(bare);
              else pageKeys.push(itemKey(bare));
              for (var i = 0; i < pageKeys.length; i++) {{
                if (on) map[pageKeys[i]] = true; else delete map[pageKeys[i]];
              }}
            }}
            function persistBare(method, bare) {{
              if (SYNC_MODE === "guest") return;
              if (SYNC_MODE === "unknown") touchedBare[bare] = (method === "POST");
              try {{
                fetch("/api/action-dismissals", {{
                  method: method,
                  headers: {{ "Content-Type": "application/json" }},
                  credentials: "same-origin",
                  body: JSON.stringify({{
                    platform: PLATFORM, league_id: LEAGUE_ID,
                    season: SEASON, week: WEEK, day: dayStr(), item_key: bare
                  }})
                }}).then(function(r) {{ return r.json(); }})
                  .then(function(d) {{ if (d && d.synced === false) SYNC_MODE = "guest"; }})
                  .catch(function() {{}});
              }} catch (e) {{}}
            }}
            function syncFromServer() {{
              var qs = "?platform=" + encodeURIComponent(PLATFORM)
                + "&league_id=" + encodeURIComponent(LEAGUE_ID)
                + "&season=" + SEASON + "&week=" + WEEK
                + "&day=" + encodeURIComponent(dayStr());
              try {{
                fetch("/api/action-dismissals" + qs, {{ credentials: "same-origin" }})
                  .then(function(r) {{ return r.json(); }})
                  .then(function(d) {{
                    if (!d || !d.synced) {{ SYNC_MODE = "guest"; return; }}
                    SYNC_MODE = "server";
                    var map = {{}};
                    var keys = d.dismissed || [];
                    for (var i = 0; i < keys.length; i++) bareFromPageKey(map, keys[i], true);
                    // Re-apply anything dismissed/undone while the fetch
                    // was in flight so a fast click is never overwritten.
                    for (var bare in touchedBare) bareFromPageKey(map, bare, touchedBare[bare]);
                    saveMap(map);
                    hideDismissed();
                    var nsCards = document.querySelectorAll(".ns-card[data-action-card]");
                    for (var j = 0; j < nsCards.length; j++) refreshNsCard(nsCards[j], dismissedMap());
                  }})
                  .catch(function() {{}});
              }} catch (e) {{}}
            }}
            function refreshNsCard(card, map) {{
              if (!card) return null;
              var items = card.querySelectorAll(".ns-item[data-ns-item]");
              if (!items.length) return null;
              var remaining = 0;
              for (var i = 0; i < items.length; i++) {{
                if (!itemIsDismissed(items[i], map)) remaining++;
              }}
              var count = card.querySelector(".ns-count");
              if (count) count.textContent = remaining + " action" + (remaining !== 1 ? "s" : "");
              if (!map[cardKey("nextsteps")]) {{
                card.style.display = remaining ? "" : "none";
              }}
              var promoted = rebalanceNsFrame(card, map);
              fitNsFrame(card, map, remaining);
              return promoted;
            }}
            // Fit-the-row state, refreshed on load, dismiss, and undo.
            // The Show all toggle only earns its place while more
            // actions remain than the frame holds: at or below the
            // frame limit everything left is already visible, so the
            // toggle hides. And when exactly one action sits in the
            // frame it goes long and flat: .ns-frame-single switches
            // the item to its horizontal layout in the stylesheet.
            function fitNsFrame(card, map, remaining) {{
              var limit = parseInt(card.getAttribute("data-ns-frame-limit") || "3", 10) || 3;
              var toggle = card.querySelector(".ns-expand-toggle");
              if (toggle) toggle.style.display = remaining > limit ? "" : "none";
              var frame = card.querySelector(".ns-list:not(.ns-hidden)");
              var extra = card.querySelector(".ns-list.ns-hidden");
              var framed = 0;
              if (frame && (card.classList.contains("ns-collapsed") || !extra)) {{
                var kids = frame.querySelectorAll(".ns-item[data-ns-item]");
                for (var i = 0; i < kids.length; i++) {{
                  if (kids[i].style.display !== "none"
                      && !map[itemKey(kids[i].getAttribute("data-ns-item"))]) framed++;
                }}
              }}
              card.classList.toggle("ns-frame-single", framed === 1);
            }}
            // Collapsed view keeps its frame full: the first N remaining
            // actions (N = the server-rendered preview size, captured on
            // first run) live in the main list and later ones wait in the
            // extra list. Dismissing a framed action promotes the next
            // waiting one into the freed slot; undoing sends it back.
            // Dismissed items themselves never move lists. Returns the
            // promoted element so the caller can animate its entrance,
            // else null.
            function rebalanceNsFrame(card, map) {{
              if (!card.classList.contains("ns-collapsed")) return null;
              var frame = card.querySelector(".ns-list:not(.ns-hidden)");
              var extra = card.querySelector(".ns-list.ns-hidden");
              if (!frame || !extra) return null;
              var limit = parseInt(card.getAttribute("data-ns-frame-limit") || "0", 10);
              if (!limit) {{
                limit = frame.querySelectorAll(".ns-item[data-ns-item]").length;
                if (!limit) return null;
                card.setAttribute("data-ns-frame-limit", String(limit));
                // Stamp the server-rendered order on first run: rebalances
                // move surviving items around hidden dismissed ones, and
                // undo relies on these stamps to restore the exact slots.
                var stampKids = frame.querySelectorAll(".ns-item[data-ns-item]");
                var stampExtra = extra.querySelectorAll(".ns-item[data-ns-item]");
                var stamp = 0;
                for (var si = 0; si < stampKids.length; si++) stampKids[si].setAttribute("data-ns-order", String(stamp++));
                for (var sj = 0; sj < stampExtra.length; sj++) stampExtra[sj].setAttribute("data-ns-order", String(stamp++));
              }}
              var ordered = [];
              var frameKids = frame.querySelectorAll(".ns-item[data-ns-item]");
              var extraKids = extra.querySelectorAll(".ns-item[data-ns-item]");
              for (var i = 0; i < frameKids.length; i++) ordered.push(frameKids[i]);
              for (var j = 0; j < extraKids.length; j++) ordered.push(extraKids[j]);
              ordered.sort(function(x, y) {{
                return (parseInt(x.getAttribute("data-ns-order") || "0", 10) || 0)
                  - (parseInt(y.getAttribute("data-ns-order") || "0", 10) || 0);
              }});
              var remaining = [];
              for (var k = 0; k < ordered.length; k++) {{
                if (!itemIsDismissed(ordered[k], map)) remaining.push(ordered[k]);
              }}
              var promoted = null;
              for (var f = 0; f < remaining.length && f < limit; f++) {{
                if (remaining[f].parentNode !== frame) promoted = remaining[f];
                frame.appendChild(remaining[f]);
              }}
              for (var r = limit; r < remaining.length; r++) {{
                extra.appendChild(remaining[r]);
              }}
              return promoted;
            }}
            function hideDismissed() {{
              var map = dismissedMap();
              var cards = document.querySelectorAll("[data-action-card]");
              for (var i = 0; i < cards.length; i++) {{
                var t = cards[i].getAttribute("data-action-card");
                if (t && map[cardKey(t)]) {{
                  cards[i].style.display = "none";
                }}
              }}
              var items = document.querySelectorAll(".ns-item[data-ns-item]");
              for (var j = 0; j < items.length; j++) {{
                if (itemIsDismissed(items[j], map)) {{
                  items[j].style.display = "none";
                }}
              }}
              var nsCards = document.querySelectorAll(".ns-card[data-action-card]");
              for (var k = 0; k < nsCards.length; k++) {{
                refreshNsCard(nsCards[k], map);
              }}
            }}
            function bindDismiss() {{
              var btns = document.querySelectorAll("[data-dismiss-card]");
              for (var i = 0; i < btns.length; i++) {{
                (function(btn) {{
                  btn.addEventListener("click", function() {{
                    var t = btn.getAttribute("data-dismiss-card");
                    var card = btn.closest("[data-action-card]");
                    if (!t) return;
                    var map = dismissedMap();
                    var key = cardKey(t);
                    map[key] = true;
                    saveMap(map);
                    persistBare("POST", "card:" + t);
                    if (card) {{
                      card.style.transition = "opacity .38s cubic-bezier(0.22, 1, 0.36, 1)";
                      card.style.opacity = "0";
                      setTimeout(function() {{ card.style.display = "none"; }}, 400);
                    }}
                    if (window.brUndoToast) {{
                      window.brUndoToast("Card dismissed.", function() {{
                        var m = dismissedMap();
                        delete m[key];
                        saveMap(m);
                        persistBare("DELETE", "card:" + t);
                        if (card) {{
                          card.style.display = "";
                          requestAnimationFrame(function() {{
                            card.style.opacity = "1";
                          }});
                        }}
                      }});
                    }}
                  }});
                }})(btns[i]);
              }}
            }}
            function reducedMotion() {{
              try {{ return window.matchMedia("(prefers-reduced-motion: reduce)").matches; }}
              catch (e) {{ return false; }}
            }}
            function visibleItemSiblings(item, card) {{
              var out = [];
              if (!card) return out;
              var items = card.querySelectorAll(".ns-item[data-ns-item]");
              for (var i = 0; i < items.length; i++) {{
                if (items[i] !== item && items[i].style.display !== "none") out.push(items[i]);
              }}
              return out;
            }}
            // One shared timing for every Next steps motion (dismiss
            // fade, FLIP glide, refill rise, flatten/unflatten): a
            // gentle .38s ease-out so re-fits land softly, not snappy.
            var NS_EASE = "cubic-bezier(0.22, 1, 0.36, 1)";
            // FLIP: record sibling rects, mutate layout, then glide each
            // moved sibling from its old rect to its new one, animating
            // size as well as position, so dismissals and undo restores
            // re-fit the row smoothly (cards split the freed width on
            // desktop, stack vertically on mobile) instead of jumping.
            function flipSiblings(siblings, mutate) {{
              if (reducedMotion() || !siblings.length) {{ mutate(); return; }}
              var els = [];
              var before = [];
              for (var i = 0; i < siblings.length; i++) {{
                var r = siblings[i].getBoundingClientRect();
                if (r.width || r.height) {{ els.push(siblings[i]); before.push(r); }}
              }}
              mutate();
              var jobs = [];
              for (var j = 0; j < els.length; j++) {{
                var el = els[j];
                if (el.style.display === "none") continue;
                var now = el.getBoundingClientRect();
                if (!now.width && !now.height) continue;
                var dx = before[j].left - now.left;
                var dy = before[j].top - now.top;
                if (!dx && !dy && before[j].width === now.width && before[j].height === now.height) continue;
                jobs.push({{ el: el, old: before[j], now: now, dx: dx, dy: dy }});
              }}
              if (!jobs.length) return;
              for (var a = 0; a < jobs.length; a++) {{
                var job = jobs[a];
                job.el.style.transition = "none";
                job.el.style.flex = "none";
                job.el.style.width = job.old.width + "px";
                job.el.style.height = job.old.height + "px";
                job.el.style.transform = "translate(" + job.dx + "px, " + job.dy + "px)";
              }}
              void jobs[0].el.offsetWidth;
              for (var b = 0; b < jobs.length; b++) {{
                (function(job) {{
                  job.el.style.transition = "transform .38s " + NS_EASE + ", width .38s " + NS_EASE + ", height .38s " + NS_EASE;
                  job.el.style.width = job.now.width + "px";
                  job.el.style.height = job.now.height + "px";
                  job.el.style.transform = "";
                  setTimeout(function() {{
                    job.el.style.transition = "";
                    job.el.style.transform = "";
                    job.el.style.width = "";
                    job.el.style.height = "";
                    job.el.style.flex = "";
                  }}, 440);
                }})(jobs[b]);
              }}
            }}
            // Entrance for a promoted action: rises from just below its
            // slot while fading in, on the same .38s timing as the FLIP
            // glide, so the refill reads as one motion with the slide.
            function animateNsEnter(el) {{
              if (!el || reducedMotion()) return;
              el.style.transition = "none";
              el.style.opacity = "0";
              el.style.transform = "translateY(22px)";
              void el.offsetWidth;
              el.style.transition = "transform .38s " + NS_EASE + ", opacity .38s " + NS_EASE;
              el.style.opacity = "";
              el.style.transform = "";
              setTimeout(function() {{
                el.style.transition = "";
                el.style.transform = "";
                el.style.opacity = "";
              }}, 440);
            }}
            function bindItemDismiss() {{
              var btns = document.querySelectorAll("[data-dismiss-ns-item]");
              for (var i = 0; i < btns.length; i++) {{
                (function(btn) {{
                  btn.addEventListener("click", function() {{
                    var id = btn.getAttribute("data-dismiss-ns-item");
                    var item = btn.closest(".ns-item");
                    var card = btn.closest("[data-action-card]");
                    if (!id || !item) return;
                    var map = dismissedMap();
                    var key = itemKey(id);
                    map[key] = true;
                    // Shared cross-surface key when the action carries one
                    // (waiver adds): the server record uses it, so the same
                    // player add dismissed here stays dismissed in the
                    // portfolio digest, and vice versa.
                    var bare = item.getAttribute("data-ns-key") || id;
                    if (bare !== id) map[bare] = true;
                    saveMap(map);
                    persistBare("POST", bare);
                    var siblings = visibleItemSiblings(item, card);
                    function finishDismiss() {{
                      var promoted = null;
                      flipSiblings(siblings, function() {{
                        item.style.display = "none";
                        promoted = refreshNsCard(card, dismissedMap());
                      }});
                      animateNsEnter(promoted);
                    }}
                    if (reducedMotion()) {{
                      finishDismiss();
                    }} else {{
                      item.style.transition = "opacity .38s " + NS_EASE;
                      item.style.opacity = "0";
                      setTimeout(finishDismiss, 390);
                    }}
                    if (window.brUndoToast) {{
                      window.brUndoToast("Action dismissed.", function() {{
                        var m = dismissedMap();
                        delete m[key];
                        if (bare !== id) delete m[bare];
                        saveMap(m);
                        persistBare("DELETE", bare);
                        flipSiblings(visibleItemSiblings(item, card), function() {{
                          item.style.display = "";
                          refreshNsCard(card, dismissedMap());
                        }});
                        requestAnimationFrame(function() {{
                          item.style.opacity = "1";
                        }});
                      }});
                    }}
                  }});
                }})(btns[i]);
              }}
            }}
            if (document.readyState === "loading") {{
              document.addEventListener("DOMContentLoaded", function() {{ hideDismissed(); bindDismiss(); bindItemDismiss(); syncFromServer(); }});
            }} else {{
              hideDismissed(); bindDismiss(); bindItemDismiss(); syncFromServer();
            }}
          }})();
          </script>"""
        _action_inner += _dismiss_script
        # One-time onboarding coachmark: points first-time users at Next steps.
        _coachmark_script = """
          <script>
          (function() {
            var KEY = "br-coachmark-nextsteps-seen";
            try {
              if (localStorage.getItem(KEY)) return;
            } catch (e) { return; }
            function show() {
              var target = document.querySelector("[data-action-card='nextsteps']");
              if (!target) return;
              var tip = document.createElement("div");
              tip.setAttribute("role", "status");
              tip.style.cssText = "background:var(--accent);color:#fff;border-radius:12px;"
                + "padding:12px 16px;font-size:13px;font-weight:600;margin-bottom:12px;"
                + "display:flex;justify-content:space-between;align-items:center;gap:12px;";
              tip.innerHTML = "<span>Start here - these are your top actions this week.</span>"
                + "<button type='button' aria-label='Dismiss' style='background:none;border:none;color:#fff;"
                + "font-size:16px;cursor:pointer;line-height:1;'>&times;</button>";
              tip.querySelector("button").addEventListener("click", function() {
                tip.remove();
                try { localStorage.setItem(KEY, "1"); } catch (e) {}
              });
              target.parentNode.insertBefore(tip, target);
              setTimeout(function() {
                if (tip.parentNode) {
                  tip.remove();
                  try { localStorage.setItem(KEY, "1"); } catch (e) {}
                }
              }, 15000);
            }
            if (document.readyState === "loading") {
              document.addEventListener("DOMContentLoaded", show);
            } else {
              show();
            }
          })();
          </script>"""
        _action_inner += _coachmark_script
    elif not viewer_roster_id:
        _lm_args = (
            f"'{html.escape(str(platform), quote=True)}', "
            f"'{html.escape(str(league_id), quote=True)}', "
            f"'{html.escape(str(season), quote=True)}'"
        )
        _action_inner = f"""
          <section class="os-card os-actions-empty">
            <div class="os-section-head">
              <div class="os-section-head-content">
                <h2 class="os-section-title">Link your team to see this week's actions</h2>
                <div class="os-section-subtitle">Lineup fixes, roster moves, and waiver targets are personalized to your team.</div>
              </div>
            </div>
            <p style="margin:0 0 12px;font-size:13px;line-height:1.45;color:var(--text-muted)">
              We could not match you to a team in this league yet. Link your team and your weekly to-dos show up here.
            </p>
            <button type="button" class="recap-generate-btn"
                    onclick="if(window.linkMyTeam){{linkMyTeam({_lm_args});}}else if(window.openLinkModal){{openLinkModal();}}">
              Link my team
            </button>
          </section>"""
    else:
        _waivers_href = f"/{html.escape(str(platform), quote=True)}/{int(season)}/{html.escape(str(league_id), quote=True)}/waivers"
        _action_inner = f"""
          <section class="os-card os-actions-empty dash-allset-card">
            <div class="os-section-head">
              <div class="os-section-head-content">
                <h2 class="os-section-title">You're all set for Week {html.escape(str(current_week))}</h2>
                <div class="os-section-subtitle">No lineup, roster, or waiver moves need your attention right now.</div>
              </div>
            </div>
            <p style="margin:0;font-size:13px;line-height:1.45;color:var(--text-muted)">
              Check back after games and waivers process, or review your
              <a class="os-section-link" href="{_waivers_href}?tab=startsit">Start/Sit</a> and
              <a class="os-section-link" href="{_waivers_href}">Waivers</a> any time.
            </p>
          </section>"""

    _action_queue_html = f"""
        <div class="os-action-queue" id="os-jump-actions">{_action_inner}
        </div>"""
    return _action_queue_html




def _dashboard_gm_card_html(viewer_roster_id, league_id, season, platform) -> str:
    """Front Office Report prompt card (prompt-only until Generate
    Report), extracted verbatim from build_dashboard_body so the
    section API renders identical markup for the generic body's
    lazy mount. "" when the viewer has no roster in this league.
    """
    from app import html  # noqa: E402  (lazy: circular import at module load)

    gm_card_html = ""
    if viewer_roster_id:
        # Prompt-only until Generate Report. Serving a cached memo on first
        # paint (or generating one) made the report appear without a click.
        gm_card_html = f"""
        <section class="os-side-plain cc-fo-card" id="os-jump-report-card">
          <div class="cc-fo-head">
            <div class="cc-fo-head-icon"><i class="fa-solid fa-chart-line" aria-hidden="true"></i></div>
            <div>
              <h2 class="cc-fo-title">Front Office Report</h2>
              <div class="cc-fo-sub">Roster, trade targets, and standings analysis</div>
            </div>
            <button type="button" class="card-collapse-toggle cc-head-toggle" aria-label="Toggle section" aria-expanded="true" data-target="dash-fo-body">&#9660;</button>
          </div>
          <div class="card-collapsible-body" id="dash-fo-body">
          <div class="os-ai-copy">
            <div class="otc-ai-empty" id="gm-memo-empty">
              <div class="otc-ai-empty-sub">
                Get personalized analysis on your roster, trade targets, and standings.
              </div>
            </div>
            <button type="button" id="generateGmMemoBtn" class="cc-fo-btn"
                    data-league-id="{html.escape(str(league_id))}"
                    data-season="{html.escape(str(season))}"
                    data-platform="{html.escape(str(platform))}"
                    data-viewer-roster-id="{html.escape(str(viewer_roster_id))}">
              Generate Report
            </button>
            <div class="otc-ai-empty" id="gm-memo-loading" style="display:none;">
              <div class="otc-ai-empty-title">Analyzing Your Roster...</div>
              <div class="otc-ai-empty-sub">
                <div class="loading-spinner" style="margin: 10px auto; width: 30px; height: 30px; border: 3px solid var(--border); border-radius: 50%; border-top-color: var(--accent); animation: spin 1s linear infinite; border-right-color: transparent;"></div>
              </div>
            </div>
            <div id="gm-memo-result" style="display:none;"></div>
          </div>
          </div>
        </section>
        """
    return gm_card_html
def dashboard_action_queue_html(ctx: dict) -> str:
    """The viewer's action queue for /api/dashboard-section.

    Computes the Next Steps queue and the losing-streak trade card for
    the ctx's per-request viewer and assembles them exactly as
    build_dashboard_body does inline on the direct path.
    """
    from app import (  # noqa: E402  (lazy: circular import at module load)
        _losing_streak_trade_html,
        _render_next_steps_queue,
        get_model_value_table_cached,
        logger,
    )

    prep = _dashboard_prep(ctx)
    viewer = ctx.get("viewer") or {}
    viewer_roster_id = viewer.get("viewer_roster_id")
    do_next_waiver_html = ""
    try:
        _wv_table = list(get_model_value_table_cached() or []) or (
            ctx.get("model_value_table") or [])
        do_next_waiver_html = _render_next_steps_queue(
            ctx,
            viewer_roster_id,
            _wv_table,
            season=ctx["current_season"],
            current_week=ctx["current_week"],
            last_final_week=prep["last_final_week"],
        )
    except Exception:
        logger.debug("dashboard next-steps queue failed", exc_info=True)
    losing_trade_html = _losing_streak_trade_html(ctx, viewer_roster_id)
    return _dashboard_action_queue_html(
        do_next_waiver_html=do_next_waiver_html,
        losing_trade_html=losing_trade_html,
        viewer_roster_id=viewer_roster_id,
        season=ctx["current_season"], current_week=ctx["current_week"],
        platform=ctx.get("platform", "sleeper"), league_id=ctx["league_id"],
    )


def dashboard_season_review_html(ctx: dict) -> str:
    """The viewer's season-review card for /api/dashboard-section."""
    from app import _render_season_review_card  # noqa: E402  (lazy)

    viewer = ctx.get("viewer") or {}
    return _render_season_review_card(
        ctx, viewer.get("viewer_roster_id"),
        ctx.get("df_weekly"), ctx.get("team_stats")) or ""


def dashboard_gm_card_html(ctx: dict) -> str:
    """The viewer's Front Office prompt card for /api/dashboard-section."""
    viewer = ctx.get("viewer") or {}
    return _dashboard_gm_card_html(
        viewer.get("viewer_roster_id"), ctx["league_id"],
        ctx["current_season"], ctx.get("platform", "sleeper"))


def dashboard_hero_section_html(ctx: dict) -> str:
    """The viewer's hero strip for /api/dashboard-section.

    The generic (per-league cached) body builds its hero from a
    viewer-stripped ctx, so the strip it carries is always the
    league-generic one (Season Hub name, league-leader tiles) -- to a
    signed-in user that reads as logged-out, and no other fill ever
    rewrites it. This renders the identical strip from the cache-only
    ctx's per-request viewer stamp, so a resolved viewer sees his own
    team in the hero. Returns "" when no viewer is resolved for the
    league: the client then keeps the generic hero the body carries.
    """
    viewer = ctx.get("viewer") or {}
    if not viewer.get("viewer_roster_id"):
        return ""
    from app import _owner_to_rid_map  # noqa: E402  (lazy: circular)
    from utils.standings_divisions import (
        division_records,
        resolve_divisions,
    )

    prep = _dashboard_prep(ctx)
    mp_state = _dashboard_matchup_state(
        ctx, last_final_week=prep["last_final_week"])
    div_info = resolve_divisions(ctx)
    owner_to_rid = _owner_to_rid_map(
        roster_map=ctx.get("roster_map"), df_weekly=ctx.get("df_weekly"))
    div_records = division_records(
        ctx.get("df_weekly"), (div_info or {}).get("by_rid") or {})
    return _dashboard_hero(
        ctx, mp_state=mp_state,
        last_final_week=prep["last_final_week"],
        div_info=div_info, owner_to_rid=owner_to_rid,
        div_records=div_records)["strip_html"]


def dashboard_usage_movers_section_html(ctx: dict) -> str:
    """The viewer's Usage movers card for /api/dashboard-section.

    The card renders the viewer's own rostered players only, so the
    generic (per-league cached) body cannot carry it: it rides as an
    invisible mount and this renders the card from the cache-only
    ctx's per-request viewer stamp. Returns "" when no viewer is
    resolved or nobody on the roster qualifies -- the client then
    removes the mount. The anchor id is stamped here exactly as the
    inline path stamps it in build_dashboard_body, so the "Risers"
    jump chip lands on the filled card.
    """
    from app import _render_usage_movers  # noqa: E402  (lazy)

    viewer = ctx.get("viewer") or {}
    card = _render_usage_movers(ctx, viewer.get("viewer_roster_id")) or ""
    if card:
        card = card.replace(
            "<section", '<section id="dash-sec-risers"', 1)
    return card


def _dashboard_hero(ctx, *, mp_state, last_final_week, div_info,
                    owner_to_rid, div_records):
    """Hero strip for the dashboard: stat cards + team identity.

    Extracted verbatim from build_dashboard_body so the shell-first
    section API renders the identical strip for the ctx's per-request
    viewer (see dashboard_hero_section_html): the generic body builds
    it from a viewer-stripped ctx and so always shows the league
    tiles, while a resolved viewer gets his own team -- record,
    points rank, this week -- from the same computation the inline
    path uses, so the two can never disagree. Returns the strip HTML
    plus the playoff-tile values the body's best-ball outlook reads.
    """
    from app import (  # noqa: E402  (lazy: avoids a circular import)
        _championship_flags,
        _championship_sim_cached,
        _fmt_playoff_pct_display,
        _hero_staged_tile_from_cache,
        _playoff_sim_cached,
        _playoff_tile_from_cache,
        _title_tile_from_cache,
        compute_win_prob,
        html,
        logger,
        url_for,
    )

    league_id = ctx["league_id"]
    season = ctx["current_season"]
    platform = ctx.get("platform", "sleeper")
    current_week = ctx["current_week"]
    team_stats = ctx["team_stats"]
    proj_by_week = ctx["proj_by_week"]
    statuses = ctx["statuses"]
    team_game_lookup = ctx["team_game_lookup"]
    viewer = ctx.get("viewer") or {}
    viewer_roster_id = viewer.get("viewer_roster_id")

    _div_info = div_info
    _owner_to_rid = owner_to_rid
    _div_records = div_records
    _dash_win_prob = mp_state["win_prob"]
    _dash_matchups = mp_state["matchups"]
    matchup_week = mp_state["matchup_week"]
    _show_matchup_preview = mp_state["show_preview"]
    _dash_vid = mp_state["viewer_rid_str"]
    _dash_playoff_week = mp_state["playoff_week"]
    _dash_bye_feeding = mp_state["bye_feeding"]

    # ---- Hero stat cards -- mirror the offseason hub's hero card ----
    from utils.format import ordinal as _dash_ord

    _hero_cards: list = []
    _vname = ""
    try:
        _hs = team_stats.copy()
        _hs = _hs.sort_values(by=["Wins", "PF", "PA"], ascending=[False, False, True]).reset_index(drop=True)
        _hs["Rank"] = _hs.index + 1
        _n_teams = len(_hs)
        _vname = str(viewer.get("viewer_team_name") or "")
        _vmask = (_hs["owner"].astype(str) == _vname) if _vname else None
        if _vname and _vmask is not None and bool(_vmask.any()):
            _vrow = _hs[_vmask].iloc[0]
            # Record + standing respect divisions, matching the standings
            # rail: "8-2 (5-0)", and the line under it shows both his place
            # in his own division and his playoff seed ("2nd in East •
            # 3rd seed"). Fall back to the plain record / overall rank if
            # the mapping needed for the division math is unavailable.
            _hero_rs = hero_record_and_standing(
                _hs.to_dict("records"), _vname,
                owner_to_rid=_owner_to_rid,
                by_rid=(_div_info or {}).get("by_rid") or {},
                div_records=_div_records,
                div_names=(_div_info or {}).get("names") or {},
            )
            if _hero_rs:
                _rec, _standing = _hero_rs
            else:
                _rec = f"{int(_vrow['Wins'])}-{int(_vrow['Losses'])}"
                if int(_vrow.get("Ties", 0) or 0):
                    _rec += f"-{int(_vrow['Ties'])}"
                _standing = _dash_ord(int(_vrow['Rank']))
            # Freshness stamp (iteration 5): the hero's team_stats
            # snapshot can lag the league's current week when this
            # surface's ctx was built from an older cache than the
            # league page's. A lagging record is stamped with its
            # as-of week instead of presenting as current (the live
            # case showed 5-6 / PF 1,366 next to a 7-6 Front Office).
            try:
                _games_played = (
                    int(_vrow.get("Wins", 0) or 0)
                    + int(_vrow.get("Losses", 0) or 0)
                    + int(_vrow.get("Ties", 0) or 0)
                )
            except (TypeError, ValueError):
                _games_played = 0
            _rec_stamp = ""
            if _games_played and int(current_week or 0) >= 2 \
                    and _games_played < int(current_week) - 1:
                _rec_stamp = f" · through Week {_games_played}"
            # Playoff mode: the record and PF are final regular-season
            # numbers (PF decides nothing in a bracket), so both subs
            # carry the Final tag instead of reading as live standings.
            _final_tag = " · Final" if _dash_playoff_week else ""
            _hero_cards.append(("Your record", _rec, _standing + _rec_stamp + _final_tag))
            _pf = _hs.sort_values("PF", ascending=False).reset_index(drop=True)
            _pf_rank = int(_pf.index[_pf["owner"].astype(str) == _vname][0]) + 1
            _hero_cards.append(("Points for", f"{float(_vrow['PF']):.0f}", _dash_ord(_pf_rank) + _rec_stamp + _final_tag))
            _streak = str(_vrow.get("Streak") or "").strip()
            # Win probability for the viewer's matchup. The matchup slide
            # above already computed the number its win bar renders and
            # reported it back through _dash_win_prob — the hero reads
            # THAT number, so the two surfaces agree by construction.
            # (Recomputing here kept drifting: the hero's own sim call
            # used raw statuses and differently-built frac/margin
            # lookups, so it quoted 32% against the card's 37% for the
            # same game.) The recompute below survives only as a
            # fallback for when the slide produced no probability.
            # Only for a live/upcoming week.
            _win_sub = ""
            try:
                if _dash_matchups and matchup_week > last_final_week:
                    _m0 = _dash_matchups[0]
                    _l0 = _m0.get("left") or {}
                    _r0 = _m0.get("right") or {}
                    if _dash_vid and _dash_vid in (str(_l0.get("roster_id", "")), str(_r0.get("roster_id", ""))):
                        _wp = _dash_win_prob.get("left_win_prob")
                        if _wp is None:
                            _wp_proj = (proj_by_week.get(matchup_week) or {}).get("projections") or {}
                            _wp_status = (statuses.get(matchup_week) or {}).get("statuses", {})
                            from dashboard_services.matchups import (
                                _live_injury_map,
                                make_frac_lookup, make_margin_lookup,
                                simulate_matchup_line,
                            )
                            _wp_frac = make_frac_lookup(team_game_lookup)
                            _wp_margin = make_margin_lookup(team_game_lookup)
                            _wp_injury = _live_injury_map()
                            _line = simulate_matchup_line(
                                _l0, _r0, _wp_status, _wp_proj,
                                season=season, week=matchup_week,
                                league_id=str(league_id),
                                frac_lookup=_wp_frac, margin_lookup=_wp_margin,
                                injury_by_pid=_wp_injury,
                            )
                            if _line is not None:
                                _wp = float(_line["win_prob"])
                            else:
                                _wp = compute_win_prob(
                                    _l0, _r0, _wp_status, _wp_proj,
                                    frac_lookup=_wp_frac, margin_lookup=_wp_margin,
                                    injury_by_pid=_wp_injury,
                                )
                        if _wp is not None:
                            if str(_r0.get("roster_id", "")) == _dash_vid:
                                _wp = 1.0 - _wp
                            _win_sub = f"{round(_wp * 100)}% to win"
            except Exception:
                logger.debug("hero win prob failed", exc_info=True)
            if _win_sub and _streak:
                _tw_sub = f"{_streak} streak, {_win_sub}"
            elif _win_sub:
                _tw_sub = _win_sub
            elif _streak:
                _tw_sub = f"{_streak} streak"
            else:
                _tw_sub = (
                    f"{len(_dash_matchups)} matchups"
                    if _show_matchup_preview else "Waiting on the draft"
                )
            _hero_cards.append(("This week", f"Week {matchup_week}", _tw_sub))
        else:
            _top = _hs.iloc[0]
            _hero_cards.append(("League leader", str(_top["owner"]),
                                f"{int(_top['Wins'])}-{int(_top['Losses'])} record"))
            _hi = _hs.sort_values("PF", ascending=False).iloc[0]
            _hero_cards.append(("Most points", f"{float(_hi['PF']):.0f}", str(_hi["owner"])))
            _hero_cards.append((
                "This week", f"Week {current_week}",
                f"{len(_dash_matchups)} matchups" if _show_matchup_preview else "Waiting on the draft",
            ))
    except Exception:
        logger.debug("dashboard hero stats failed", exc_info=True)
        _hero_cards = [("This week", f"Week {current_week}", "Live scoring & standings")]

    _hero_tiles = [
        f"""<div class="os-stat-card">
              <div class="os-stat-label">{html.escape(str(_lbl))}</div>
              <div class="os-stat-value">{html.escape(str(_val))}</div>
              <div class="os-stat-sub">{html.escape(str(_sub))}</div>
            </div>"""
        for _lbl, _val, _sub in _hero_cards
    ]

    # Playoff-odds tile -- serve a warm cache on first paint; if the sim is
    # cold, kick it off in the background and let the client fill the tile.
    _po_val, _po_sub, _po_loaded = "-", "Simulating&hellip;", ""
    _po_label = "Playoff odds"
    _po_hide = False
    if viewer_roster_id:
        try:
            _warm = _playoff_sim_cached(ctx, platform, block=False) or []
            _title_pct = None
            _champ_rows = []
            if _warm:
                try:
                    from data_building.simulate_playoff_odds import (
                        remaining_regular_season_weeks as _rrw_hub,
                    )
                    _wr_hub = _rrw_hub(
                        _warm,
                        int((ctx.get("league_settings") or {}).get(
                            "playoff_week_start") or 15),
                        current_week=int(ctx.get("current_week") or 0),
                    )
                    if _championship_flags(
                            ctx, platform, _warm,
                            _wr_hub)["championship_hub_visible"]:
                        _champ_rows = _championship_sim_cached(
                            ctx, platform, _warm) or []
                        for _crow in _champ_rows:
                            if str((_crow or {}).get("roster_id")) == str(viewer_roster_id):
                                _title_pct = (_crow or {}).get("title_pct")
                                break
                except Exception:
                    logger.debug("dashboard championship prefill failed",
                                 exc_info=True)
            # Staged progression (hero tile only): the bracket's own
            # confirmed stage for this team -- chasing the semis in
            # the first playoff round, title-only from the semis on,
            # hidden on a confirmed miss, 0% on a confirmed
            # elimination. Fail-closed: no confirmed stage (partial
            # bracket, unknown field) leaves _staged None and the
            # existing Playoff/Title behaviour below runs unchanged.
            # The current round is span-derived, so a two-week round
            # never progresses mid-round.
            _stage_info = None
            if _dash_playoff_week:
                try:
                    from dashboard_services.platform_api import (
                        get_bracket as _get_bracket_stage,
                    )
                    from dashboard_services.service import (
                        playoff_round_for_week as _prfw_stage,
                        playoff_round_week_spans as _prws_stage,
                    )
                    from data_building.simulate_playoff_bracket import (
                        bracket_format as _bf_stage,
                    )
                    from utils.standings import (
                        hero_odds_stage as _hos_stage,
                    )
                    _wb_stage = _get_bracket_stage(
                        platform, str(league_id), "winners",
                        int(season)) or []
                    _lb_stage = _get_bracket_stage(
                        platform, str(league_id), "losers",
                        int(season)) or []
                    _rounds_stage = sorted({
                        int(b.get("r")) for b in _wb_stage
                        if isinstance(b, dict)
                        and str(b.get("r") or "").isdigit()
                    })
                    if _rounds_stage:
                        _settings_stage = ctx.get("league_settings") or {}
                        _pws_stage = _settings_stage.get(
                            "playoff_week_start")
                        _spans_stage = _prws_stage(
                            _pws_stage, _rounds_stage, _settings_stage)
                        _ri_stage = _prfw_stage(
                            _pws_stage, _rounds_stage, _settings_stage,
                            int(matchup_week or current_week))
                        _cur_stage = _ri_stage["round"] if _ri_stage \
                            else _rounds_stage[0]
                        _fmt_stage = _bf_stage(ctx, platform) or {}
                        _stage_info = _hos_stage(
                            _wb_stage, _lb_stage, viewer_roster_id,
                            _cur_stage,
                            field_size=_fmt_stage.get("playoff_teams"),
                            round_weeks=_spans_stage,
                            as_of_week=(int(last_final_week or 0) or None))
                except Exception:
                    logger.debug("dashboard hero odds stage failed",
                                 exc_info=True)
                    _stage_info = None
            _staged = _hero_staged_tile_from_cache(
                _warm, viewer_roster_id, _champ_rows, _stage_info,
                current_week=int(ctx.get("current_week") or 0),
                playoff_week_start=(ctx.get("league_settings") or {}).get(
                    "playoff_week_start"),
            )
            # Playoffs under way: the headline stat switches to Title
            # Odds when the championship sim has this team; otherwise the
            # tile keeps Playoff Odds exactly as before.
            _title_filled = _title_tile_from_cache(
                _warm, viewer_roster_id, _champ_rows,
                current_week=int(ctx.get("current_week") or 0),
                playoff_week_start=(ctx.get("league_settings") or {}).get(
                    "playoff_week_start"),
            )
            # Championship week: when the bracket confirms the
            # viewer's current matchup IS the final, the tile
            # collapses onto that game (its own win probability,
            # opponent as the sub) instead of the sim's Title %.
            _champ_game = None
            if _dash_playoff_week and _dash_matchups and not _dash_bye_feeding:
                try:
                    from dashboard_services.platform_api import (
                        get_bracket as _get_bracket_tile,
                    )
                    from utils.standings import (
                        bracket_final_rids as _bfr_tile,
                    )
                    _wb_tile = _get_bracket_tile(
                        platform, str(league_id), "winners",
                        int(season)) or []
                    _finals_tile = _bfr_tile(_wb_tile)
                    if _finals_tile:
                        _m0t = _dash_matchups[0]
                        _lt = _m0t.get("left") or {}
                        _rt = _m0t.get("right") or {}
                        _names_tile = ctx.get("roster_map") or {}
                        _champ_game = championship_hero_tile(
                            viewer_roster_id, _finals_tile,
                            _lt.get("roster_id"), _rt.get("roster_id"),
                            str(_names_tile.get(str(_lt.get("roster_id")))
                                or _lt.get("name") or ""),
                            str(_names_tile.get(str(_rt.get("roster_id")))
                                or _rt.get("name") or ""),
                            _dash_win_prob.get("left_win_prob"),
                        )
                except Exception:
                    logger.debug("dashboard championship tile failed",
                                 exc_info=True)
                    _champ_game = None
            if _staged and _staged.get("hide"):
                # Confirmed miss: the tile is not rendered at all
                # (both inserts below are gated on _po_hide).
                _po_hide = True
            elif _staged and _stage_info \
                    and _stage_info.get("stage") == "eliminated":
                _po_label = _staged["label"]
                _po_val = f"{_staged['pct']}%"
                _po_sub = html.escape(_staged["sub"])
                _po_loaded = " is-loaded"
            elif _champ_game:
                _po_label = _champ_game[0]
                _po_val = _champ_game[1]
                _po_sub = html.escape(_champ_game[2])
                _po_loaded = " is-loaded"
            elif _staged:
                # Semifinal stage: Semifinal Odds big, Title Odds as
                # the sub underneath. Title stage: Title Odds only.
                # (The #3666 funnel sub stays on the unstaged fallback
                # path below, untouched.)
                _po_label = _staged["label"]
                _po_val = f"{_staged['pct']}%"
                _po_sub = html.escape(_staged["sub"])
                _po_loaded = " is-loaded"
            elif _title_filled:
                _po_label = _title_filled[0]
                _po_val = f"{_title_filled[1]}%"
                _po_sub = html.escape(_title_filled[2])
                # Playoff funnel: the championship sim row carries the
                # semis / final steps behind the Title %, so an alive
                # team's sub reads as the funnel instead of a generic
                # alive line. Eliminated teams keep "Eliminated".
                try:
                    _crow_viewer = next(
                        (c for c in _champ_rows
                         if str((c or {}).get("roster_id")) == str(viewer_roster_id)),
                        None,
                    )
                    if (_crow_viewer
                            and float(_crow_viewer.get("title_pct") or 0) > 0
                            and _crow_viewer.get("semis_pct") is not None
                            and _crow_viewer.get("final_pct") is not None):
                        _po_sub = (
                            f"Semis {_fmt_playoff_pct_display(_crow_viewer['semis_pct'])}%"
                            f" · Final {_fmt_playoff_pct_display(_crow_viewer['final_pct'])}%"
                        )
                except Exception:
                    logger.debug("dashboard title funnel failed",
                                 exc_info=True)
                _po_loaded = " is-loaded"
            else:
                _filled = _playoff_tile_from_cache(
                    _warm, viewer_roster_id, title_pct=_title_pct)
                if _filled:
                    _po_val = f"{_filled[0]}%"
                    _po_sub = html.escape(_filled[1])
                    _po_loaded = " is-loaded"
        except Exception:
            logger.debug("dashboard playoff prefetch failed", exc_info=True)
        if not _po_hide:
            _playoff_tile_html = f"""<div class="os-stat-card os-stat-playoff{_po_loaded}" id="dash-playoff-tile"
              data-platform="{html.escape(str(platform))}"
              data-league="{html.escape(str(league_id))}"
              data-season="{html.escape(str(season))}"
              data-roster="{html.escape(str(viewer_roster_id))}">
              <div class="os-stat-label" id="dash-playoff-label">{_po_label}</div>
              <div class="os-stat-value" id="dash-playoff-val">{_po_val}</div>
              <div class="os-stat-sub" id="dash-playoff-sub">{_po_sub}</div>
            </div>"""
            # Slot right after the first (record) tile so it reads prominently.
            _hero_tiles.insert(1, _playoff_tile_html)

    _hero_stats_html = "".join(_hero_tiles)

    # Best-ball badge (hoisted: rendered in the hero strip next to the team name).
    _bb_badge = ""
    try:
        from utils.league_format import is_best_ball as _dash_is_bb
        if _dash_is_bb(
            ctx.get("league") or {},
            settings=(ctx.get("league_settings")
                      or (ctx.get("league") or {}).get("settings")
                      or ctx.get("settings") or {}),
        ):
            _bb_badge = (
                '<span class="os-hero-tag" style="display:inline-flex;align-items:center;'
                'margin-left:8px;padding:3px 9px;border-radius:8px;font-size:11px;font-weight:800;'
                'letter-spacing:.03em;vertical-align:middle;color:var(--accent);'
                'background:var(--accent-soft);" title="Best Ball: no weekly lineup locks">'
                'Best Ball</span>'
            )
    except Exception:
        _bb_badge = ""

    # Autopilot status chip: usable ESPN leagues under autopilot_access;
    # names the league's stored mode and links to the Autopilot page. The
    # gate fails closed, so every other viewer and league renders as before.
    _ap_chip = ""
    try:
        from dashboard_services.autopilot_preview import autopilot_surface_mode as _ap_mode_d
        _apm_d = _ap_mode_d(platform, league_id, season)
        if _apm_d:
            _ap_href_d = url_for(
                "league_pages.page_autopilot", platform=platform,
                season=season, league_id=str(league_id))
            # On the navy hero banner, follow the banner's own pill
            # treatment (.os-archetype-tag: white on translucent white)
            # on .pf-status-pill geometry, so the chip sits on navy.
            _ap_chip = (
                '<a class="pf-status-pill" href="'
                + html.escape(_ap_href_d, quote=True) + '" '
                'style="margin-left:8px;vertical-align:middle;text-decoration:none;'
                'background:rgba(255,255,255,.15);color:#fff;" '
                'title="Autopilot status: controls live on the Autopilot page">'
                f"Autopilot &middot; {html.escape(_apm_d.capitalize())}</a>"
            )
    except Exception:
        _ap_chip = ""

    # ---- Compact hero strip (dashboard redesign): team identity + 4 stats ----
    _hero_grade_badge = ""
    _hero_archetype_tag = ""
    if viewer_roster_id:
        try:
            # League-context grade (same source as the Teams page) so the
            # hero strip never disagrees with Teams on grade/window.
            from dashboard_services.ai.league_grades import viewer_league_context_grade
            _gd = viewer_league_context_grade(ctx, viewer_roster_id) or {}
            _g = str(_gd.get("grade") or "").strip()
            _w = str(_gd.get("win_window") or "").strip()
            if _g and _g.upper() != "N/A":
                _hero_grade_badge = (
                    f'<span class="os-grade-badge">{html.escape(_g)}</span>'
                )
            if _w and _w.lower() not in ("", "unknown"):
                _hero_archetype_tag = (
                    f'<span class="os-archetype-tag">{html.escape(_w)}</span>'
                )
        except Exception:
            logger.debug("dashboard hero grade failed", exc_info=True)
    _strip_stats = []
    for _sl, _sv, _ss in _hero_cards:
        _strip_stats.append(
            (html.escape(str(_sl)), html.escape(str(_sv)), html.escape(str(_ss)))
        )
    _po_strip_idx = None
    if viewer_roster_id and len(_strip_stats) >= 1 and not _po_hide:
        _strip_stats.insert(1, (_po_label, html.escape(str(_po_val)), _po_sub))
        _po_strip_idx = 1
    def _strip_stat_html(_l, _v, _s, _ids=False):
        _sub = f'<div class="ss">{_s}</div>' if _s else ""
        if _ids:
            # The odds stat carries the same ids as the playoff tile so
            # the client fill updates the strip the user actually sees.
            _sub_id = _sub.replace(
                'class="ss"', 'class="ss" id="dash-playoff-sub"', 1) if _s else (
                '<div class="ss" id="dash-playoff-sub"></div>')
            return (
                f'<div class="os-hero-strip-stat{_po_loaded}" id="dash-playoff-tile"'
                f' data-platform="{html.escape(str(platform), quote=True)}"'
                f' data-league="{html.escape(str(league_id), quote=True)}"'
                f' data-season="{html.escape(str(season), quote=True)}"'
                f' data-roster="{html.escape(str(viewer_roster_id), quote=True)}">'
                f'<div class="sl" id="dash-playoff-label">{_l}</div>'
                f'<div class="sv" id="dash-playoff-val">{_v}</div>'
                f"{_sub_id}"
                "</div>"
            )
        return (
            f'<div class="os-hero-strip-stat"><div class="sl">{_l}</div>'
            f'<div class="sv">{_v}</div>'
            f"{_sub}</div>"
        )

    _strip_stats_html = "".join(
        _strip_stat_html(_l, _v, _s, _ids=(_i == _po_strip_idx))
        for _i, (_l, _v, _s) in enumerate(_strip_stats[:4])
    )
    _hero_strip_html = f"""
    <section class="os-hero-strip">
      <div class="os-hero-strip-team">
        <div class="os-hero-strip-name">{html.escape(str(_vname or "Season Hub"))}{_bb_badge}{_ap_chip}</div>
        <div class="os-hero-strip-badges">{_hero_grade_badge}{_hero_archetype_tag}</div>
      </div>
      <div class="os-hero-strip-div"></div>
      <div class="os-hero-strip-stats">{_strip_stats_html}</div>
    </section>
    """

    return {
        "strip_html": _hero_strip_html,
        "vname": _vname,
        "po_label": _po_label,
        "po_val": _po_val,
        "po_sub": _po_sub,
    }


def build_dashboard_body(ctx: dict, defer_injury: bool = False,
                         generic: bool = False) -> str:
    from app import (  # noqa: E402  (lazy: avoids a circular import at module load)
        _scorezone_cta_state,
        _render_next_steps_queue,
        _compute_fpts_against,
        _scoring_format_from_settings,
        _owner_to_rid_map,
        _playoff_sim_cached,
        _playoff_tile_from_cache,
        _fmt_playoff_pct_display,
        _title_tile_from_cache,
        _championship_flags,
        _championship_sim_cached,
        _render_season_review_card,
        _render_usage_movers,
        _nfl_offseason_mode,
        _losing_streak_trade_html,
        _nav_icon,
        _section_title_link,
        _standings_movement,
        _league_is_redraft,
        compute_awards_alltime,
        compute_awards_season,
        compute_win_prob,
        get_model_value_table_cached,
        html,
        logger,
        render_awards_section,
        render_matchup_slide,
        render_standings_compact,
        url_for,
    )
    import pandas as pd
    from utils.league_payload import show_matchup_preview as _show_matchup_preview_for

    if generic:
        # The generic body is cached per league in page_html, so it must
        # carry no viewer data: build from a viewer-less shallow copy of
        # the ctx, whatever per-request stamp the shared ctx carries.
        # The copy also keeps this build's ctx mutations (the model
        # value table pin below) off the shared ctx. The viewer-specific
        # pieces -- matchup preview, action queue, awards -- render as
        # lazy mounts the client fills from /api/dashboard-section.
        ctx = dict(ctx)
        ctx["viewer"] = {}

    league_id = ctx["league_id"]
    season = ctx["current_season"]
    platform = ctx.get("platform", "sleeper")
    rosters = ctx["rosters"]
    users = ctx["users"]
    current_week = ctx["current_week"]
    players_map = ctx["players_map"]
    df_weekly = ctx["df_weekly"]
    team_stats = ctx["team_stats"]
    players_index = ctx["players_index"]
    teams_index = ctx["teams_index"]
    statuses = ctx["statuses"]
    proj_by_week = ctx["proj_by_week"]
    matchups_by_week = ctx["matchups_by_week"]
    picks_by_roster = ctx["picks_by_roster"]
    team_game_lookup = ctx["team_game_lookup"]

    viewer = ctx.get("viewer") or {}
    viewer_roster_id = viewer.get("viewer_roster_id")

    from utils.standings_divisions import resolve_divisions, division_records
    _div_info = resolve_divisions(ctx)
    _owner_to_rid = _owner_to_rid_map(roster_map=ctx.get("roster_map"), df_weekly=df_weekly)
    _div_records = division_records(df_weekly, (_div_info or {}).get("by_rid") or {})
    standings_html = render_standings_compact(
        team_stats, movement=_standings_movement(df_weekly),
        owner_to_rid=_owner_to_rid,
        divisions=_div_info,
        div_records=_div_records,
    )
    usage_movers_html = _render_usage_movers(ctx, viewer_roster_id)
    losing_trade_html = _losing_streak_trade_html(ctx, viewer_roster_id)
    season_review_html = _render_season_review_card(ctx, viewer_roster_id, df_weekly, team_stats)
    if generic:
        # The season review is the viewer's own card; the generic body
        # carries an invisible mount the section API fills per viewer.
        season_review_html = _DASH_REVIEW_MOUNT_HTML
    if generic:
        # The Usage movers card is likewise the viewer's own roster
        # only: the inline render above always saw the stripped
        # (empty) viewer and returned "", so the generic body carries
        # the risers mount and the section API fills the card per
        # viewer (dashboard_usage_movers_section_html).
        usage_movers_html = _DASH_RISERS_MOUNT_HTML

    # Tour / empty leagues can hand over a columnless or empty frame. Bind
    # finalized_df on every path -- awards still consume it below. Match
    # weekly_hub_page / app.py: missing `finalized` means "no completed weeks".
    _prep = _dashboard_prep(ctx)
    finalized_df = _prep["finalized_df"]
    last_final_week = _prep["last_final_week"]

    # Unified Next steps queue: one ranked action list across lineup,
    # waivers, and trades. Replaces the old waiver-only card.
    do_next_waiver_html = ""
    try:
        _wv_table = list(get_model_value_table_cached() or []) or (ctx.get("model_value_table") or [])
        do_next_waiver_html = _render_next_steps_queue(
            ctx,
            viewer_roster_id,
            _wv_table,
            season=season,
            current_week=current_week,
            last_final_week=last_final_week,
        )
    except Exception:
        logger.debug("dashboard next-steps queue failed", exc_info=True)

    _mp_state = _dashboard_matchup_state(ctx, last_final_week=last_final_week)
    _dash_win_prob = _mp_state["win_prob"]
    _dash_matchups = _mp_state["matchups"]
    matchup_week = _mp_state["matchup_week"]
    _show_matchup_preview = _mp_state["show_preview"]
    _dash_vid = _mp_state["viewer_rid_str"]
    _dash_playoff_week = _mp_state["playoff_week"]
    _dash_bye_feeding = _mp_state["bye_feeding"]
    _matchup_preview_html = (
        _DASH_MATCHUP_PENDING_HTML if generic else _mp_state["preview_html"]
    )
    # League Awards: all-time history across seasons; fall back to the
    # single-season card if the all-time computation has nothing (or fails).
    # Generic builds skip the computation entirely: the awards section is
    # a lazy mount the client fills from /api/dashboard-section, which
    # serves it cache-only with a background kick (the playoff-tile
    # pattern), so the multi-season sweep never runs on a page build.
    if generic:
        awards_html = _DASH_AWARDS_PENDING_HTML
    else:
        _awards_settings = dict(ctx.get("league_settings") or {})
        _awards_settings.update((ctx.get("league") or {}).get("settings") or {})
        _awards_alltime = compute_awards_alltime(
            platform, league_id, season, players_map, users, rosters, finalized_df,
            league_settings=_awards_settings,
        )
        if _awards_alltime:
            awards = _awards_alltime
            _awards_is_alltime = True
        else:
            awards = compute_awards_season(finalized_df, players_map, league_id, platform, season, users, rosters, league_settings=_awards_settings)
            _awards_is_alltime = False
        awards_html = render_awards_section(
            awards, alltime=_awards_is_alltime,
            team_rid_by_name=_owner_to_rid_map(
                roster_map=ctx.get("roster_map"), df_weekly=df_weekly),
        )

    ctx["model_value_table"] = list(get_model_value_table_cached() or []) or (ctx.get("model_value_table") or [])

    if generic:
        gm_card_html = _DASH_GM_MOUNT_HTML
    else:
        gm_card_html = _dashboard_gm_card_html(
            viewer_roster_id, league_id, season, platform)

    _hero = _dashboard_hero(
        ctx, mp_state=_mp_state, last_final_week=last_final_week,
        div_info=_div_info, owner_to_rid=_owner_to_rid,
        div_records=_div_records)
    _hero_strip_html = _hero["strip_html"]
    _vname = _hero["vname"]
    _po_label = _hero["po_label"]
    _po_val = _hero["po_val"]
    _po_sub = _hero["po_sub"]
    if generic:
        # The generic build strips the viewer, so its hero is the
        # league-generic strip. It rides as a lazy mount: the section
        # API re-renders the strip for the resolved viewer and the
        # client swaps it in (guests and unresolved viewers keep this
        # generic hero -- the fill unwraps the mount on an empty
        # answer instead of removing it).
        _hero_strip_html = (
            '<div data-dash-section="hero">' + _hero_strip_html + "</div>"
        )



    _viewer_team = viewer.get("viewer_team_name")
    _hero_copy = (
        f"Welcome back, {html.escape(str(_viewer_team))}. Here is what changed and what needs your attention."
        if _viewer_team else
        "What changed, what needs attention, and your next moves."
    )
    _bb_outlook_html = ""
    try:
        from utils.league_format import is_best_ball
        if is_best_ball(
            ctx.get("league") or {},
            settings=(ctx.get("league_settings")
                      or (ctx.get("league") or {}).get("settings")
                      or ctx.get("settings") or {}),
        ):
            if _viewer_team:
                _hero_copy = (
                    f"Welcome back, {html.escape(str(_viewer_team))}. Best Ball mode: "
                    "weekly Start/Sit and lineup locks are hidden. Focus on waivers and the draft."
                )
            else:
                _hero_copy = (
                    "Best Ball mode: weekly Start/Sit and lineup locks are hidden. "
                    "Focus on waivers and the draft."
                )
            # R10.3 thin season outlook -- playoff odds when available; honest v1 copy.
            _outlook_odds = ""
            if viewer_roster_id:
                if _po_val and _po_val != "-":
                    _outlook_odds = (
                        f'<div class="os-section-subtitle" style="margin-top:6px">'
                        f'{html.escape(str(_po_label))}: <strong>{html.escape(str(_po_val))}</strong>'
                        f'{(" · " + _po_sub) if _po_sub else ""}'
                        f'</div>'
                    )
                else:
                    _outlook_odds = (
                        '<div class="os-section-subtitle" style="margin-top:6px">'
                        "Odds load when the sim is ready."
                        "</div>"
                    )
            _bb_outlook_html = f"""
        <section class="os-card" id="dashBestBallOutlook">
          <div class="os-section-head">
            <div class="os-section-head-content">
              <h2 class="os-section-title">Season outlook</h2>
              <div class="os-section-subtitle">Best Ball uses automatic optimal lineups each week.</div>
            </div>
          </div>
          <p style="margin:0;font-size:13px;line-height:1.45;color:var(--text-muted)">
            Lineup locks and Start/Sit do not apply. Use playoff odds and standings for season-long outlook;
            weekly optimal lineups are automatic.
          </p>
          {_outlook_odds}
        </section>"""
    except Exception:
        _bb_outlook_html = ""

    if generic:
        _action_queue_html = _DASH_ACTIONS_PENDING_HTML
    else:
        _action_queue_html = _dashboard_action_queue_html(
            do_next_waiver_html=do_next_waiver_html,
            losing_trade_html=losing_trade_html,
            viewer_roster_id=viewer_roster_id,
            season=season, current_week=current_week,
            platform=platform, league_id=league_id,
        )

    # ScoreZone CTA: a calm pregame banner within the hour before kickoff, then a
    # pulsing live banner once a game is in progress. Shown only in that window
    # (server-computed like the nav glow); nothing renders otherwise.
    _rz_cta_html = ""
    try:
        _rz_cta_state = _scorezone_cta_state(season, current_week)
    except Exception:
        logger.debug("dashboard scorezone cta state failed", exc_info=True)
        _rz_cta_state = ""
    if _rz_cta_state:
        try:
            _rz_href = url_for(
                "page_scorezone", platform=platform, season=season, league_id=str(league_id)
            )
        except Exception:
            _rz_href = "./scorezone"
        if _rz_cta_state == "live":
            _rz_label = "LIVE"
            _rz_msg = "NFL games are live right now, track your players in real time."
            _rz_msg_short = "NFL games are live right now."
            _rz_link = "Watch on ScoreZone"
            _rz_link_short = "Watch"
        else:  # pregame
            _rz_label = "PREGAME"
            _rz_msg = "Kickoff is coming up. Get set to track your players live."
            _rz_msg_short = "Kickoff soon. Track your players live."
            _rz_link = "Open ScoreZone"
            _rz_link_short = "Open"
        # Short variants are phone-only visual duplicates (CSS swaps them in
        # at the 640px breakpoint so the slim row never truncates); they are
        # aria-hidden so assistive tech always reads the full strings.
        _rz_cta_html = (
            f'<div class="weekly-rz-cta weekly-rz-cta-{_rz_cta_state}">'
            '<span class="weekly-rz-cta-dot"></span>'
            f'<span class="weekly-rz-cta-label">{_rz_label}</span>'
            '<span class="weekly-rz-cta-text">'
            f'<span class="weekly-rz-cta-full">{_rz_msg}</span>'
            f'<span class="weekly-rz-cta-short" aria-hidden="true">{_rz_msg_short}</span>'
            '</span>'
            f'<a href="{html.escape(str(_rz_href), quote=True)}" class="weekly-rz-cta-link">'
            f'<span class="weekly-rz-cta-full">{_rz_link}</span>'
            f'<span class="weekly-rz-cta-short" aria-hidden="true">{_rz_link_short}</span>'
            ' &rarr;</a>'
            '</div>'
        )

    # ---- Command Center: league activity feed (recent trades/waivers) ----
    _activity_html = ""
    try:
        from dashboard_services.service import get_transactions_by_week
        _act_weeks = sorted({int(current_week), max(1, int(current_week) - 1)})
        _tx_by_week = get_transactions_by_week(
            str(league_id), _act_weeks, platform=platform, season=int(season)
        ) or {}
        _all_tx = []
        for _w in _act_weeks:
            for _tx in (_tx_by_week.get(_w) or []):
                if isinstance(_tx, dict):
                    _all_tx.append(_tx)
        # Newest first by created timestamp (ms).
        def _tx_ts(_t):
            try:
                return int(_t.get("created") or 0)
            except (TypeError, ValueError):
                return 0
        _all_tx.sort(key=_tx_ts, reverse=True)
        # Roster id -> display name.
        _rid_to_name = {}
        try:
            # Roster's own team_name first (shared resolver): an owner-id
            # scan collapses every team onto the first user when a provider
            # stamps one guid on all rosters (Yahoo).
            from dashboard_services.roster_resolve import team_name_for_roster
            for _r in (rosters or []):
                _rid = str(_r.get("roster_id") or _r.get("id") or "")
                _nm = team_name_for_roster(_r, users or [])
                _rid_to_name[_rid] = _nm or f"Team {_rid}"
        except Exception:
            pass
        def _pname(_pid):
            try:
                _p = (players_map or {}).get(str(_pid)) or {}
                # get_players_map stores the display name under "name".
                _nm = str(_p.get("name") or _p.get("full_name") or "").strip()
                if _nm and _nm != str(_pid):
                    return _nm
                # Sleeper D/ST entries use the team abbrev as the id (e.g. "CIN").
                _pos = str(_p.get("pos") or "").upper()
                if _pos == "DEF" or (len(str(_pid)) <= 3 and str(_pid).isupper()):
                    return f"{_pid} D/ST"
                return str(_pid)
            except Exception:
                return str(_pid)
        def _plink(_pid):
            # Player name that opens the player modal (global delegated
            # handler). Defenses and kickers stay plain text: their modal
            # is not a real player profile. Unknown ids stay plain too.
            _nm = _pname(_pid)
            try:
                _p = (players_map or {}).get(str(_pid)) or {}
                if not _p:
                    return html.escape(_nm)
                _pos = str(_p.get("pos") or _p.get("position") or "").upper()
                _is_def = _pos == "DEF" or (
                    not _pos and len(str(_pid)) <= 3 and str(_pid).isupper())
                if _is_def or _pos == "K":
                    return html.escape(_nm)
                return (
                    f"<span class='player-clickable' style='cursor:pointer;' "
                    f"data-player-id='{html.escape(str(_pid), quote=True)}' "
                    f"data-player-name='{html.escape(_nm, quote=True)}'>"
                    f"{html.escape(_nm)}</span>"
                )
            except Exception:
                return html.escape(_nm)
        def _tlink(_rid, _name):
            # Team name that opens the team modal (global .team-clickable
            # handler). Plain text when the roster id is unknown.
            if not _rid or not _name:
                return html.escape(str(_name or ""))
            return (
                f"<span class='team-clickable' style='cursor:pointer;' "
                f"data-roster-id='{html.escape(str(_rid), quote=True)}' "
                f"data-team-name='{html.escape(str(_name), quote=True)}'>"
                f"{html.escape(str(_name))}</span>"
            )
        def _rel_time(_ms):
            try:
                import datetime
                _dt = datetime.datetime.fromtimestamp(int(_ms) / 1000, tz=datetime.timezone.utc)
                _delta = datetime.datetime.now(datetime.timezone.utc) - _dt
                _hrs = int(_delta.total_seconds() // 3600)
                if _hrs < 1:
                    return "just now"
                if _hrs < 24:
                    return f"{_hrs}h ago"
                _days = _hrs // 24
                return f"{_days}d ago"
            except Exception:
                return ""
        _act_rows = []
        for _tx in _all_tx[:5]:
            _kind = str(_tx.get("type") or "")
            _ts = _rel_time(_tx.get("created"))
            _txt = ""
            if _kind == "trade":
                _rids = [str(x) for x in (_tx.get("roster_ids") or [])]
                _names = [_rid_to_name.get(r, r) for r in _rids]
                # Summarize: first team sent players to second team.
                _adds = _tx.get("adds") or {}
                _sent = []
                try:
                    for _pid, _rid in list(_adds.items())[:2]:
                        _sent.append(_plink(_pid))
                except Exception:
                    pass
                if len(_names) >= 2 and _sent:
                    _txt = (f"<strong>{_tlink(_rids[0], _names[0])}</strong> traded "
                            f"{', '.join(_sent)} to "
                            f"<strong>{_tlink(_rids[1], _names[1])}</strong>")
                elif len(_names) >= 2:
                    _txt = (f"<strong>{_tlink(_rids[0], _names[0])}</strong> traded with "
                            f"<strong>{_tlink(_rids[1], _names[1])}</strong>")
            elif _kind in ("waiver", "free_agent"):
                _adds = _tx.get("adds") or {}
                _drops = _tx.get("drops") or {}
                try:
                    _by = ""
                    _by_rid = ""
                    _rids = [str(x) for x in (_tx.get("roster_ids") or [])]
                    if _rids:
                        _by_rid = _rids[0]
                        _by = _rid_to_name.get(_rids[0], "")
                    _by_html = _tlink(_by_rid, _by) if _by else ""
                    if _adds:
                        _pn = _plink(next(iter(_adds)))
                        _txt = (f"<strong>{_by_html}</strong> claimed "
                                f"{_pn}" if _by else f"Claimed {_pn}")
                    elif _drops:
                        _pn = _plink(next(iter(_drops)))
                        _txt = (f"<strong>{_by_html}</strong> dropped "
                                f"{_pn}" if _by else f"Dropped {_pn}")
                except Exception:
                    pass
            if _txt:
                _act_rows.append(
                    '<div class="cc-act-row"><div class="cc-act-tx">' + _txt
                    + (f'<div class="cc-act-time">{html.escape(_ts)}</div>' if _ts else '')
                    + '</div></div>'
                )
        if _act_rows:
            _activity_html = (
                '<section class="os-side-plain cc-act-card" id="dash-sec-activity">'
                '<div class="cc-act-head">'
                '<div class="cc-act-head-icon"><i class="fa-solid fa-arrows-rotate" aria-hidden="true"></i></div>'
                '<div><h2 class="cc-act-title">League Activity</h2>'
                '<div class="cc-act-sub">Recent moves around the league</div></div>'
                '<button type="button" class="card-collapse-toggle cc-head-toggle" aria-label="Toggle section" aria-expanded="true" data-target="dash-act-body">&#9660;</button>'
                '</div>'
                '<div class="card-collapsible-body" id="dash-act-body">'
                + "".join(_act_rows) +
                '</div></section>'
            )
    except Exception:
        logger.debug("dashboard league activity failed", exc_info=True)
        _activity_html = ""

    # ---- Command Center: injury watch (viewer's roster only) ----
    # Shell-first mode defers this section to /api/dashboard-section so the
    # page load never pays ensure_injury_bits inline; the client fills the
    # pending mount when the section API answers (and the mount is removed
    # when the viewer has no injured players, matching the empty render).
    if defer_injury:
        _injury_watch_html = _DASH_INJURY_PENDING_HTML
    else:
        _injury_watch_html = _dashboard_injury_watch_html(ctx, viewer_roster_id)

    # Standings card subtitle: "LeagueName · N teams" (character-card header).
    _st_league_name = html.escape(str((ctx.get("league") or {}).get("name") or "League"))
    _st_team_count = len(rosters or [])
    _st_sub = (f"{_st_league_name} &middot; {_st_team_count} team"
               f"{'' if _st_team_count == 1 else 's'}")

    # Anchor ids for the mobile Jump to bar on sections rendered by
    # helpers that do not take an id (awards, usage risers).
    if awards_html:
        awards_html = awards_html.replace(
            "<section", '<section id="dash-sec-awards"', 1)
    if usage_movers_html:
        usage_movers_html = usage_movers_html.replace(
            "<section", '<section id="dash-sec-risers"', 1)

    # ---- Mobile hybrid: Tools grid + Jump to bar (phones only) ----
    # Both are display:none outside the phone breakpoint (dashboard.css),
    # so the desktop three-column layout is unchanged. Tiles are the real
    # Weekly Play tools plus the Trade Calculator, with the nav's own
    # icons and league-scoped links. Best Ball follows the nav gate:
    # the Waivers tile loses its Start/Sit half and Lineup Lab is omitted.
    _tools_html = ""
    _is_bb_tools = False
    try:
        from utils.league_format import is_best_ball as _is_bb_tools_fn
        _is_bb_tools = bool(_is_bb_tools_fn(
            ctx.get("league") or {},
            settings=(ctx.get("league_settings")
                      or (ctx.get("league") or {}).get("settings")
                      or ctx.get("settings") or {}),
        ))
    except Exception:
        _is_bb_tools = False
    try:
        def _tool_href(_ep, _suffix=""):
            try:
                return url_for(
                    _ep, platform=platform, season=season,
                    league_id=str(league_id)) + _suffix
            except Exception:
                return ""

        _tool_defs = [
            ("ScoreZone", "pulse", "page_scorezone", ""),
            ("Waivers" if _is_bb_tools else "Waivers & Start/Sit",
             "list", "league_pages.page_waivers", ""),
        ]
        if not _is_bb_tools:
            _tool_defs.append(
                ("Lineup Lab", "flask", "league_pages.page_waivers", "?tab=lab"))
        _tool_defs += [
            ("Opponent Scout", "swords", "page_weekly", "?tab=scout"),
            ("Schedule Rankings", "list", "page_schedule", ""),
            ("Trade Calculator", "swap", "trade.page_trade", ""),
        ]
        _tiles = []
        for _label, _icon, _ep, _suffix in _tool_defs:
            _href = _tool_href(_ep, _suffix)
            if not _href:
                continue
            _tiles.append(
                f'<a class="dash-tool-tile" href="{html.escape(_href, quote=True)}">'
                f'{_nav_icon(_icon, size=20)}'
                f'<span>{html.escape(_label)}</span></a>'
            )
        if _tiles:
            _tools_html = (
                '<section class="os-card dash-tools-card" id="dash-sec-tools">'
                '<div class="os-section-head"><div class="os-section-head-content">'
                '<h2 class="os-section-title">Tools</h2>'
                '</div></div>'
                f'<div class="dash-tools-grid">{"".join(_tiles)}</div>'
                '</section>'
            )
    except Exception:
        logger.debug("dashboard tools grid failed", exc_info=True)
        _tools_html = ""

    # Jump to chips: only for sections that actually rendered. The one
    # count is the Injury Watch row count, read from the rendered card
    # itself; the deferred (shell-first) card gets its count client-side
    # once the section fills. Front Office has no real count to show
    # (its card is a generate prompt), so its chip carries none.
    _jump_chips = []
    if _matchup_preview_html:
        _jump_chips.append(("Matchup", "dash-sec-matchup", None))
    _jump_chips.append(("Next Steps", "os-jump-actions", None))
    if _tools_html:
        _jump_chips.append(("Tools", "dash-sec-tools", None))
    if _injury_watch_html:
        _inj_n = None
        if not defer_injury:
            _inj_n = _injury_watch_html.count("cc-inj-row") or None
        _jump_chips.append(("Injury Watch", "dashInjuryWatch", _inj_n))
    if usage_movers_html:
        _jump_chips.append(("Risers", "dash-sec-risers", None))
    if gm_card_html:
        _jump_chips.append(("Front Office", "os-jump-report-card", None))
    _jump_chips.append(("Standings", "dash-sec-standings", None))
    if _activity_html:
        _jump_chips.append(("Activity", "dash-sec-activity", None))
    if awards_html:
        _jump_chips.append(("Awards", "dash-sec-awards", None))
    _jump_html = ""
    if len(_jump_chips) > 2:
        _chip_html = []
        for _label, _target, _count in _jump_chips:
            _badge = (
                f'<span class="dash-jump-count">{int(_count)}</span>'
                if _count else ""
            )
            _chip_html.append(
                f'<a class="dash-jump-chip" href="#{_target}">'
                f'{html.escape(_label)}{_badge}</a>'
            )
        _jump_html = (
            '<nav class="dash-jump-nav" aria-label="Jump to section">'
            '<span class="dash-jump-label">Jump to</span>'
            f'<div class="dash-jump-track">{"".join(_chip_html)}</div>'
            '</nav>'
        )

    body = f"""
    <div class="os-layout">
      <aside class="os-left-col os-side-rail">
        {gm_card_html}
        {season_review_html}
        <section class="os-side-plain cc-st-card" data-section="standings" id="dash-sec-standings" data-viewer-team="{html.escape(str(_vname or ""), quote=True)}">
          <div class="cc-st-head">
            <div class="cc-st-head-icon"><i class="fa-solid fa-clipboard-list" aria-hidden="true"></i></div>
            <div class="cc-st-head-title">{_section_title_link("Standings", "league_pages.page_standings", platform, season, league_id)}</div>
            <div class="cc-st-sub">{_st_sub}</div>
            <button type="button" class="card-collapse-toggle cc-head-toggle" aria-label="Toggle section" aria-expanded="true" data-target="dash-standings-body">&#9660;</button>
          </div>
          <div class="card-collapsible-body" id="dash-standings-body">
            {standings_html}
          </div>
        </section>
      </aside>

      <main class="os-main-col">
        {_hero_strip_html}

        {_jump_html}

        {_rz_cta_html}

        {_matchup_preview_html}

        {_action_queue_html}

        {_tools_html}

        {usage_movers_html}

        {_bb_outlook_html}

        <div id="sinceLastVisitCard" class="slv-wrap" data-slv-init="1"></div>
      </main>

      <aside class="os-right-col os-side-rail">
        {awards_html}
        {_activity_html}
        {_injury_watch_html}
      </aside>
    </div>
    <script>
    (function(){{
      // Dashboard redesign: sections stack, no jump-nav tab switching.
      // Collapse toggles still work via the shared card-collapse delegate.
    }})();
    </script>
    <script>
    (function() {{
      // Mobile hybrid behaviours (phones only; the jump bar and tools
      // grid are display:none above the phone breakpoint, and every
      // behaviour below is gated on the same media query).
      var mobile = window.matchMedia("(max-width: 768px)");
      var nav = document.querySelector(".dash-jump-nav");

      // Prune chips whose target never rendered (or was removed, e.g.
      // the deferred Injury Watch mount when the roster is healthy).
      function pruneChips() {{
        if (!nav) return;
        var chips = nav.querySelectorAll(".dash-jump-chip");
        for (var i = 0; i < chips.length; i++) {{
          var id = chips[i].getAttribute("href").slice(1);
          if (!document.getElementById(id)) chips[i].remove();
        }}
        if (!nav.querySelector(".dash-jump-chip")) nav.remove();
      }}

      // Injury count badge: read from the rendered card's own rows.
      // In shell-first mode the card fills in after load, so this runs
      // on a short poll until the pending mount resolves.
      function syncInjuryBadge() {{
        if (!nav) return true;
        var chip = nav.querySelector('.dash-jump-chip[href="#dashInjuryWatch"]');
        if (!chip) return true;
        var sec = document.getElementById("dashInjuryWatch");
        if (!sec) {{ chip.remove(); return true; }}
        if (sec.hasAttribute("data-dash-section")) return false; // still pending
        var n = sec.querySelectorAll(".cc-inj-row").length;
        var badge = chip.querySelector(".dash-jump-count");
        if (n > 0) {{
          if (!badge) {{
            badge = document.createElement("span");
            badge.className = "dash-jump-count";
            chip.appendChild(badge);
          }}
          badge.textContent = String(n);
        }} else if (badge) {{
          badge.remove();
        }}
        return true;
      }}
      pruneChips();
      if (!syncInjuryBadge()) {{
        var tries = 0;
        var timer = setInterval(function() {{
          if (syncInjuryBadge() || ++tries > 30) clearInterval(timer);
          pruneChips();
        }}, 1000);
      }}

      // Jump to chips scroll in place only: a plain anchor tap changes
      // the URL hash, pushes a history entry, and the navigation
      // handling answers that with a page reload / re-render. Intercept
      // the tap, leave the URL and history untouched, and scroll the
      // section into view; its scroll-margin-top clears the sticky top
      // chrome plus this bar. The anchors and their hrefs stay, so
      // pruning, the injury badge, and scrollspy keep reading them the
      // same way, and a chip still works as a link without this script.
      if (nav) {{
        nav.addEventListener("click", function(e) {{
          var chip = e.target.closest
            ? e.target.closest(".dash-jump-chip") : null;
          if (!chip) return;
          e.preventDefault();
          var id = (chip.getAttribute("href") || "").slice(1);
          var target = id ? document.getElementById(id) : null;
          if (!target) return;
          var reduce = window.matchMedia(
            "(prefers-reduced-motion: reduce)").matches;
          target.scrollIntoView({{
            behavior: reduce ? "auto" : "smooth", block: "start" }});
          var chips = nav.querySelectorAll(".dash-jump-chip");
          for (var k = 0; k < chips.length; k++) {{
            chips[k].classList.toggle("active", chips[k] === chip);
          }}
        }});
      }}

      // Scrollspy: the chip for the section nearest the top of the
      // viewport (under the sticky chrome) is the active one.
      if (nav) {{
        var spyChips = Array.prototype.slice.call(
          nav.querySelectorAll(".dash-jump-chip"));
        var spyTargets = spyChips.map(function(chip) {{
          return document.getElementById(chip.getAttribute("href").slice(1));
        }});
        var spyTick = false;
        function spy() {{
          spyTick = false;
          var y = window.scrollY + 150;
          var current = -1;
          for (var i = 0; i < spyTargets.length; i++) {{
            var el = spyTargets[i];
            if (!el) continue;
            var top = el.getBoundingClientRect().top + window.scrollY;
            if (top <= y) current = i;
          }}
          for (var j = 0; j < spyChips.length; j++) {{
            spyChips[j].classList.toggle("active", j === current);
          }}
          if (current >= 0) {{
            var chip = spyChips[current];
            var track = chip.parentNode;
            if (track) {{
              var target = chip.offsetLeft - track.clientWidth / 2
                + chip.clientWidth / 2;
              track.scrollTo({{ left: Math.max(0, target), behavior: "smooth" }});
            }}
          }}
        }}
        window.addEventListener("scroll", function() {{
          if (!spyTick) {{ spyTick = true; requestAnimationFrame(spy); }}
        }}, {{ passive: true }});
        spy();
      }}

      if (!mobile.matches) return;

      // Reference cards start collapsed on phones: League Activity and
      // League Awards show their header only; the shared collapse
      // toggle expands them.
      ["dash-act-body", "dash-awards-body"].forEach(function(id) {{
        var bodyEl = document.getElementById(id);
        if (!bodyEl || bodyEl.classList.contains("collapsed")) return;
        bodyEl.classList.add("collapsed");
        var toggle = document.querySelector(
          '.card-collapse-toggle[data-target="' + id + '"]');
        if (toggle) {{
          toggle.classList.add("collapsed");
          toggle.setAttribute("aria-expanded", "false");
        }}
      }});

      // Standings mini on phones: top 4 rows plus the viewer's own row;
      // every other row waits behind the Show full standings toggle.
      var stCard = document.querySelector(".cc-st-card");
      var stRows = stCard
        ? stCard.querySelectorAll(".cc-st-rows .cc-st-row") : [];
      if (stCard && stRows.length > 5) {{
        var viewerTeam = stCard.getAttribute("data-viewer-team") || "";
        var hidden = 0;
        for (var r = 0; r < stRows.length; r++) {{
          if (r < 4) continue;
          var nameEl = stRows[r].querySelector("[data-team-name]");
          var rowTeam = nameEl
            ? (nameEl.getAttribute("data-team-name") || "") : "";
          if (viewerTeam && rowTeam === viewerTeam) continue;
          stRows[r].classList.add("dash-st-extra");
          hidden++;
        }}
        // A division header whose rows are all hidden hides too.
        var divs = stCard.querySelectorAll(".cc-st-rows .cc-div");
        for (var d = 0; d < divs.length; d++) {{
          var sib = divs[d].nextElementSibling;
          var anyVisible = false;
          while (sib && !sib.classList.contains("cc-div")) {{
            if (sib.classList.contains("cc-st-row")
                && !sib.classList.contains("dash-st-extra")) anyVisible = true;
            sib = sib.nextElementSibling;
          }}
          if (!anyVisible) divs[d].classList.add("dash-st-extra");
        }}
        if (hidden > 0) {{
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "dash-st-toggle";
          btn.textContent = "Show full standings";
          btn.setAttribute("aria-expanded", "false");
          btn.addEventListener("click", function() {{
            var open = stCard.classList.toggle("dash-st-expanded");
            btn.textContent = open ? "Show less" : "Show full standings";
            btn.setAttribute("aria-expanded", open ? "true" : "false");
          }});
          var rowsWrap = stCard.querySelector(".cc-st-rows");
          if (rowsWrap && rowsWrap.parentNode) {{
            rowsWrap.parentNode.insertBefore(btn, rowsWrap.nextSibling);
          }}
        }}
      }}
    }})();
    </script>
    <script>
    (function() {{
      var el = document.getElementById('dash-playoff-tile');
      if (!el) return;
      if (el.classList.contains('is-loaded')) return;
      // Mirror of _fmt_playoff_pct_display in app.py: undecided odds read
      // at one decimal, floored to tenths so a 99.9 never displays as 100;
      // literal 100 / 0 only when the raw value is exact.
      function poFloorTenths(v) {{
        var raw = Number(v) || 0;
        if (raw >= 100) return 100;
        if (raw <= 0) return 0;
        return Math.floor(raw * 10 + 1e-9) / 10;
      }}
      function poFmtPct(v) {{
        var raw = Number(v) || 0;
        if (raw >= 100) return '100';
        if (raw <= 0) return '0';
        return poFloorTenths(raw).toFixed(1);
      }}
      var rid = el.getAttribute('data-roster');
      var qs = 'platform=' + encodeURIComponent(el.getAttribute('data-platform')) +
               '&league_id=' + encodeURIComponent(el.getAttribute('data-league')) +
               '&season=' + encodeURIComponent(el.getAttribute('data-season'));
      fetch('/api/playoff-odds?' + qs)
        .then(function(r) {{ return r.ok ? r.json() : null; }})
        .then(function(d) {{
          var odds = (d && d.odds) || [];
          var row = null;
          for (var i = 0; i < odds.length; i++) {{
            if (String(odds[i].roster_id) === String(rid)) {{ row = odds[i]; break; }}
          }}
          var valEl = document.getElementById('dash-playoff-val');
          var subEl = document.getElementById('dash-playoff-sub');
          if (!row) {{
            if (valEl) valEl.textContent = '--';
            if (subEl) subEl.textContent = 'Odds unavailable';
            el.classList.add('is-loaded');
            return;
          }}
          // Staged progression (mirror of hero_odds_stage /
          // _hero_staged_tile_from_cache): the API's bracket-confirmed
          // stage for this roster, when it carries one. No stage in
          // the map = fall through to the existing Playoff/Title
          // behaviour below, unchanged.
          var heroStage = (d.hero_stage || {{}})[String(rid)] || null;
          if (heroStage === 'missed') {{
            // Confirmed miss: hide the tile entirely.
            if (el.parentNode) el.parentNode.removeChild(el);
            return;
          }}
          var staged = null;
          if (heroStage === 'eliminated') {{
            staged = {{ label: 'Title odds', raw: 0, sub: 'Eliminated' }};
          }} else if (heroStage === 'semifinal_chase' && row.semis_pct != null
              && row.title_pct != null && Number(row.title_pct) > 0
              && Number(row.semis_pct) > 0) {{
            staged = {{ label: 'Semifinal odds', raw: Number(row.semis_pct),
              sub: 'Title odds ' + poFmtPct(row.title_pct) + '%' }};
          }} else if (heroStage === 'title' && row.title_pct != null) {{
            staged = {{ label: 'Title odds', raw: Number(row.title_pct),
              sub: Number(row.title_pct) <= 0 ? 'Eliminated'
                : ((Number(row.bye_pct) || 0) >= 100
                  ? 'Alive · First-round bye' : 'Alive in the playoffs') }};
          }}
          if (staged) {{
            var sLabelEl = document.getElementById('dash-playoff-label');
            if (sLabelEl) sLabelEl.textContent = staged.label;
            var sPct = poFloorTenths(staged.raw);
            var sSettled = staged.raw <= 0;
            if (valEl) {{
              if (window.brCountUp) window.brCountUp(valEl, {{ to: sPct, dp: sSettled ? 0 : 1, suffix: '%', dur: 800 }});
              else valEl.textContent = poFmtPct(staged.raw) + '%';
            }}
            if (subEl) subEl.textContent = staged.sub;
            el.classList.add('is-loaded');
            return;
          }}
          var rawPct = Number(row.playoff_pct) || 0;
          // Playoffs under way (mirror of _playoffs_started /
          // _title_tile_from_cache in app.py): the headline switches
          // to Title Odds when the championship sim has this team.
          var playoffsStarted = !!(d.is_complete || row.is_complete ||
            (d.playoff_week_start && d.current_week >= d.playoff_week_start));
          var titleMode = playoffsStarted && d.championship_hub_visible
            && row.title_pct != null;
          var labelEl = document.getElementById('dash-playoff-label');
          if (labelEl) labelEl.textContent = titleMode ? 'Title odds' : 'Playoff odds';
          var shownRaw = titleMode ? Number(row.title_pct) : rawPct;
          var pct = poFloorTenths(shownRaw);
          var settled = titleMode ? shownRaw <= 0 : (rawPct >= 100 || rawPct <= 0);
          if (valEl) {{
            if (window.brCountUp) window.brCountUp(valEl, {{ to: pct, dp: settled ? 0 : 1, suffix: '%', dur: 800 }});
            else valEl.textContent = poFmtPct(shownRaw) + '%';
          }}
          var sub;
          if (titleMode) {{
            if (rawPct <= 0 || shownRaw <= 0) {{
              sub = 'Eliminated';
            }} else if (row.semis_pct != null && row.final_pct != null) {{
              // Playoff funnel, mirroring the server tile: the semis /
              // final steps behind the Title %.
              sub = 'Semis ' + poFmtPct(row.semis_pct) + '% · Final ' + poFmtPct(row.final_pct) + '%';
            }} else {{
              sub = (Number(row.bye_pct) || 0) >= 100 ? 'Alive · First-round bye' : 'Alive in the playoffs';
            }}
          }} else if (d.is_complete || row.is_complete) {{
            sub = rawPct >= 100 ? 'Clinched' : (rawPct <= 0 ? 'Eliminated' : 'Playoff bound');
            if (d.championship_hub_visible && row.title_pct != null && rawPct >= 100) {{
              sub = 'Title: ' + poFmtPct(row.title_pct) + '%';
            }}
          }} else {{
            var first = poFloorTenths(row.first_seed_pct);
            var bye = poFloorTenths(row.bye_pct);
            sub = first > 0 ? (poFmtPct(row.first_seed_pct) + '% top seed')
                : (bye > 0 ? (poFmtPct(row.bye_pct) + '% first-round bye') : 'to make the playoffs');
            if (d.championship_hub_visible && row.title_pct != null) {{
              sub = bye > 0
                ? ('Title: ' + poFmtPct(row.title_pct) + '% · Bye: ' + poFmtPct(row.bye_pct) + '%')
                : ('Title: ' + poFmtPct(row.title_pct) + '%');
            }}
          }}
          if (subEl) subEl.textContent = sub;
          el.classList.add('is-loaded');
        }})
        .catch(function() {{
          var valEl = document.getElementById('dash-playoff-val');
          var subEl = document.getElementById('dash-playoff-sub');
          if (valEl) valEl.textContent = '--';
          if (subEl) subEl.textContent = 'Odds unavailable';
          el.classList.add('is-loaded');
        }});
    }})();
    </script>
    """

    if generic:
        body += _dash_generic_fill_script(platform, season, league_id)
    if defer_injury:
        body += _dash_injury_fill_script(platform, season, league_id)
    return body


# ── Generic-body lazy mounts (shell-first sections) ─────────────────────
# In a generic (per-league cached) dashboard body, the viewer-specific
# sections render as these pending mounts; the client fills each from the
# cache-only /api/dashboard-section API (see _dash_generic_fill_script)
# and removes the mount when the section renders empty for the viewer.
# The hero is the exception: the generic strip itself is the content, so
# it rides wrapped in a data-dash-section="hero" div and an empty answer
# (no viewer resolved) unwraps the mount and keeps the generic hero.
_DASH_MATCHUP_PENDING_HTML = (
    '<section class="os-card os-matchup-preview" id="dash-sec-matchup" '
    'data-dash-section="matchup">'
    '<div class="os-section-head"><div class="os-section-head-content">'
    '<h2 class="os-section-title">This Week&apos;s Matchup</h2>'
    '<div class="os-section-subtitle">Loading your matchup...</div>'
    '</div></div></section>'
)

_DASH_ACTIONS_PENDING_HTML = (
    '<div class="os-action-queue" id="os-jump-actions" '
    'data-dash-section="actions">'
    '<section class="os-card os-actions-empty">'
    '<div class="os-section-head"><div class="os-section-head-content">'
    '<h2 class="os-section-title">Next Steps</h2>'
    '<div class="os-section-subtitle">Loading your actions...</div>'
    '</div></div></section></div>'
)

_DASH_AWARDS_PENDING_HTML = (
    '<section class="os-side-plain" id="dash-sec-awards" '
    'data-dash-section="awards">'
    '<div style="padding:10px 2px;color:var(--text-muted);font-size:13px;">'
    'Loading awards...</div></section>'
)

# Invisible mounts: the filled section replaces the mount wholesale (or
# removes it when it renders empty for the viewer), so the mount itself
# needs no chrome of its own.
_DASH_GM_MOUNT_HTML = '<div data-dash-section="gm"></div>'
# The review mount carries the filled card's anchor id (same rule as
# the risers mount below): the eliminated card's "View Your Recap"
# link targets #dash-sec-season-review, and without the id on the
# mount that link is dead until the review fill lands -- and forever
# on any load where the fill is stranded. swapIn replaces the mount
# with the filled section (same id), so it never duplicates.
_DASH_REVIEW_MOUNT_HTML = (
    '<div data-dash-section="review" id="dash-sec-season-review"></div>')
# The risers mount carries the card's anchor id (like the matchup /
# awards mounts carry theirs) so the "Risers" jump chip's target
# exists from first paint; the filled card carries the same id.
_DASH_RISERS_MOUNT_HTML = (
    '<div data-dash-section="risers" id="dash-sec-risers"></div>')


def _dash_generic_fill_script(platform, season, league_id) -> str:
    """Client fill for the generic body's lazy mounts (playoff-tile
    pattern): poll the cache-only section API per section while it
    reports pending, then swap the mount for the rendered section, or
    remove the mount when the section renders empty for this viewer.
    Scripts inside a swapped fragment are re-activated after the swap
    (innerHTML-inserted scripts never run; the action queue's dismissal
    and coachmark scripts must).

    The loop never strands a section: retries continue on a capped
    backoff until the section is ready, a ready answer is always
    swapped into the mount the document holds at answer time (a swap
    during the fetch may have replaced the captured node), the loop
    re-arms immediately when the tab becomes visible, regains focus
    or is restored on pageshow -- scanning the document for mounts
    actually present, not only sections still marked pending -- and
    after a minute
    of trying a mount with a loading placeholder shows a failure note
    with a Retry button instead of loading forever (retries continue
    behind it, and a late success still swaps the section in). The
    hero mount is the one exception to the empty-removal rule: its
    generic content IS the guest view, so an empty answer (no viewer
    resolved) unwraps the mount and keeps the generic hero."""
    import json as _json

    qs = (
        "platform=" + str(platform)
        + "&season=" + str(season) + "&league_id=" + str(league_id)
    )
    return f"""
<script>
(function() {{
  var qs = {_json.dumps(qs)};
  var FAIL_AFTER_MS = 60000;
  var SECTIONS = ['hero', 'matchup', 'actions', 'awards', 'gm',
    'review', 'risers'];
  var pending = {{}};
  var flying = {{}};
  var startedAt = {{}};
  var fillWaiters = [];
  function anyPending() {{
    return SECTIONS.some(function(s) {{ return !!pending[s]; }});
  }}
  function notifyFillWaiters() {{
    if (anyPending()) return;
    var w = fillWaiters.splice(0, fillWaiters.length);
    w.forEach(function(fn) {{ fn(); }});
  }}
  function viewerSignedIn() {{
    var m = document.querySelector('meta[name="br-viewer-state"]');
    var c = m ? (m.getAttribute('content') || '') : '';
    return c.indexOf('v1:1:') === 0;
  }}
  function swapIn(section, mount, htmlText) {{
    if (!mount) return;
    if (!htmlText) {{
      if (section === 'hero') {{
        while (mount.firstChild) {{
          mount.parentNode.insertBefore(mount.firstChild, mount);
        }}
        mount.remove();
      }} else {{
        mount.remove();
      }}
      return;
    }}
    var t = document.createElement('div');
    t.innerHTML = htmlText;
    var frag = t.firstElementChild || mount;
    mount.replaceWith(frag);
    frag.querySelectorAll('script').forEach(function(old) {{
      var s = document.createElement('script');
      s.textContent = old.textContent;
      old.replaceWith(s);
    }});
  }}
  function markFailed(section, mount) {{
    if (!mount || mount.getAttribute('data-dash-failed')) return;
    var host = mount.querySelector('.os-section-subtitle');
    if (!host && /Loading/.test(mount.textContent || '')) host = mount;
    if (!host) return;
    mount.setAttribute('data-dash-failed', '1');
    host.innerHTML = 'Couldn&rsquo;t load this section. '
      + '<button type="button" data-dash-retry="' + section + '" '
      + 'style="background:none;border:none;padding:0;color:var(--accent);'
      + 'font:inherit;font-weight:700;cursor:pointer;'
      + 'text-decoration:underline;">Retry</button>';
  }}
  function retry(section, attempt) {{
    if (Date.now() - (startedAt[section] || 0) > FAIL_AFTER_MS) {{
      markFailed(section, document.querySelector(
        '[data-dash-section="' + section + '"]'));
    }}
    var delay = 2000 * Math.pow(1.6, attempt);
    if (delay > 15000) delay = 15000;
    setTimeout(function() {{ fill(section, attempt + 1); }}, delay);
  }}
  function fill(section, attempt) {{
    var mount = document.querySelector(
      '[data-dash-section="' + section + '"]');
    if (!mount) {{ pending[section] = false; notifyFillWaiters(); return; }}
    if (flying[section]) return;
    flying[section] = true;
    if (!startedAt[section]) startedAt[section] = Date.now();
    fetch('/api/dashboard-section?section=' + section + '&' + qs)
      .then(function(r) {{ return r.json(); }})
      .then(function(d) {{
        flying[section] = false;
        if (d && d.ready) {{
          if (section === 'hero' && !(d.html || '') && viewerSignedIn()) {{
            // A per-request viewer miss on the section API must not
            // make the generic league hero terminal for a signed-in
            // viewer: keep the section pending and retry instead of
            // unwrapping to the generic strip for good. Past the
            // attempt cap the chain stops with the section still
            // pending, so a rearm (visibility / focus / pageshow /
            // brRunDashboardFills) restarts it and can still land
            // the viewer's own hero.
            if (attempt < 6) retry(section, attempt);
            return;
          }}
          // A swap that landed while this fetch was in flight can
          // have replaced the mount node (the transplant carries a
          // CLONE of it into the fresh tree): swapping into the
          // captured node would paint the filled section onto a
          // detached subtree and strand the live mount -- painted
          // generic, marked done, and invisible to every retry.
          // Always swap into the mount the document holds NOW.
          var liveMount = document.querySelector(
            '[data-dash-section="' + section + '"]');
          if (liveMount) mount = liveMount;
          pending[section] = false;
          swapIn(section, mount, d.html || '');
          notifyFillWaiters();
          return;
        }}
        retry(section, attempt);
      }})
      .catch(function() {{
        flying[section] = false;
        retry(section, attempt);
      }});
  }}
  // Rearm is mount-driven, not pending-driven: a section whose
  // mount is on the page but which this loop believes is done (its
  // fill landed on a mount a swap had already replaced, or a swap
  // reintroduced a mount after the fill completed) is stranded
  // forever if rearm only restarts sections still marked pending.
  // Scan the document for mounts actually present, the same rule
  // brRunDashboardFills applies, and restart any of them.
  function rearm() {{
    SECTIONS.forEach(function(section) {{
      var mount = document.querySelector(
        '[data-dash-section="' + section + '"]');
      if (mount && !pending[section]) {{
        pending[section] = true;
        startedAt[section] = 0;
      }}
      if (pending[section]) fill(section, 0);
    }});
  }}
  document.addEventListener('visibilitychange', function() {{
    if (!document.hidden) rearm();
  }});
  window.addEventListener('focus', rearm);
  window.addEventListener('pageshow', rearm);
  document.addEventListener('click', function(e) {{
    var btn = e.target && e.target.closest
      ? e.target.closest('[data-dash-retry]') : null;
    if (!btn) return;
    var section = btn.getAttribute('data-dash-retry');
    startedAt[section] = 0;
    fill(section, 0);
  }});
  // Re-arm + completion surface for the refresh machinery (app.js):
  // a page swap can introduce mounts this loop already marked done
  // (or strand the ones it was filling), so any path that brings
  // mounts into the page calls brRunDashboardFills to re-scan the
  // document and restart fills for whatever mounts are actually
  // present. Idempotent; resolves once no section is pending.
  window.brRunDashboardFills = function() {{
    rearm();
    if (!anyPending()) return Promise.resolve();
    return new Promise(function(resolve) {{ fillWaiters.push(resolve); }});
  }};
  // In-place data refresh for sections a page swap preserved in
  // filled form: fetch the section's current markup and swap it over
  // the painted section in ONE step (the painted content is never
  // replaced by a loading placeholder first). An empty answer removes
  // the section (it now renders empty for this viewer) -- except the
  // hero, whose painted strip stays when no viewer hero resolves.
  var FILLED_IDS = {{ matchup: 'dash-sec-matchup',
    actions: 'os-jump-actions', awards: 'dash-sec-awards',
    risers: 'dash-sec-risers' }};
  function filledEl(section) {{
    if (section === 'hero') {{
      var strip = document.querySelector('.os-hero-strip');
      if (strip && !(strip.closest
          && strip.closest('[data-dash-section]'))) return strip;
      return null;
    }}
    var id = FILLED_IDS[section];
    if (!id) return null;
    var el = document.getElementById(id);
    if (el && !el.hasAttribute('data-dash-section')) return el;
    return null;
  }}
  window.brRefreshDashboardSections = function(sections) {{
    var list = (sections && sections.length ? sections : SECTIONS)
      .filter(function(s) {{ return !!filledEl(s); }});
    return Promise.all(list.map(function(section) {{
      return fetch('/api/dashboard-section?section=' + section + '&' + qs)
        .then(function(r) {{ return r.json(); }})
        .then(function(d) {{
          if (!d || !d.ready) return;
          var el = filledEl(section);
          if (!el) return;
          if (d.html) swapIn(section, el, d.html);
          else if (section !== 'hero') el.remove();
        }})
        .catch(function() {{}});
    }}));
  }};
  SECTIONS.forEach(function(section) {{
    pending[section] = true;
    fill(section, 0);
  }});
}})();
</script>"""


_DASH_INJURY_PENDING_HTML = (
    '<section class="os-side-plain cc-inj-card" id="dashInjuryWatch" '
    'data-dash-section="injury">'
    '<div class="cc-inj-head">'
    '<div class="cc-inj-head-icon"><i class="fa-solid fa-heart-crack" aria-hidden="true"></i></div>'
    '<div><h2 class="cc-inj-title">Injury Watch</h2>'
    '<div class="cc-inj-sub">Your roster</div></div>'
    '</div>'
    '<div class="card-collapsible-body" id="dash-inj-body">'
    '<div style="padding:10px 2px;color:var(--text-muted);font-size:13px;">'
    'Loading injury watch...</div>'
    '</div></section>'
)


def _dash_injury_fill_script(platform, season, league_id) -> str:
    """Client fill for the deferred Injury Watch mount (playoff-tile
    pattern): poll the cache-only section API while it reports pending,
    then swap the mount for the rendered section, or remove the mount
    when the section renders empty (no injured players on the roster).

    Same never-strand contract as the generic fill: retries continue
    on a capped backoff until ready, the loop re-arms on visibility /
    focus, and after a minute the loading line becomes a failure note
    with a Retry button instead of an eternal placeholder."""
    import json as _json

    qs = (
        "section=injury&platform=" + str(platform)
        + "&season=" + str(season) + "&league_id=" + str(league_id)
    )
    return f"""
<script>
(function() {{
  var mount = document.getElementById('dashInjuryWatch');
  if (!mount) return;
  var qs = {_json.dumps(qs)};
  var startedAt = 0;
  var flying = false;
  var done = false;
  function markFailed() {{
    if (mount.getAttribute('data-dash-failed')) return;
    var host = null;
    mount.querySelectorAll('div').forEach(function(el) {{
      if (!host && !el.children.length
          && /Loading/.test(el.textContent || '')) host = el;
    }});
    if (!host) return;
    mount.setAttribute('data-dash-failed', '1');
    host.innerHTML = 'Couldn&rsquo;t load this section. '
      + '<button type="button" data-dash-retry-injury="1" '
      + 'style="background:none;border:none;padding:0;color:var(--accent);'
      + 'font:inherit;font-weight:700;cursor:pointer;'
      + 'text-decoration:underline;">Retry</button>';
  }}
  function retry(attempt) {{
    if (Date.now() - startedAt > 60000) markFailed();
    var delay = 2000 * Math.pow(1.6, attempt);
    if (delay > 15000) delay = 15000;
    setTimeout(function() {{ attemptFill(attempt + 1); }}, delay);
  }}
  function attemptFill(attempt) {{
    if (done || flying) return;
    flying = true;
    if (!startedAt) startedAt = Date.now();
    fetch('/api/dashboard-section?' + qs)
      .then(function(r) {{ return r.json(); }})
      .then(function(d) {{
        flying = false;
        if (d && d.ready) {{
          done = true;
          // A swap during the fetch can have replaced the mount
          // node: act on the LIVE mount, never the detached one
          // this closure captured (see the generic fill's rule).
          var live = document.getElementById('dashInjuryWatch');
          if (live && live.hasAttribute('data-dash-section')) mount = live;
          if (d.html) {{
            var t = document.createElement('div');
            t.innerHTML = d.html;
            mount.replaceWith(t.firstElementChild || mount);
          }} else {{
            mount.remove();
          }}
          return;
        }}
        retry(attempt);
      }})
      .catch(function() {{ flying = false; retry(attempt); }});
  }}
  function rearm() {{
    var live = document.getElementById('dashInjuryWatch');
    if (live && live.hasAttribute('data-dash-section')) mount = live;
    if (!done) attemptFill(0);
  }}
  document.addEventListener('visibilitychange', function() {{
    if (!document.hidden) rearm();
  }});
  window.addEventListener('focus', rearm);
  window.addEventListener('pageshow', rearm);
  document.addEventListener('click', function(e) {{
    var btn = e.target && e.target.closest
      ? e.target.closest('[data-dash-retry-injury]') : null;
    if (!btn) return;
    startedAt = 0;
    attemptFill(0);
  }});
  // Re-arm surface for the refresh machinery (app.js): a page swap
  // can replace the mount this closure captured, so re-bind to the
  // live mount before restarting the fill.
  window.brRunDashboardInjuryFill = function() {{
    var live = document.getElementById('dashInjuryWatch');
    if (live && live.hasAttribute('data-dash-section')) mount = live;
    rearm();
  }};
  attemptFill(0);
}})();
</script>"""


def _dashboard_injury_watch_html(ctx: dict, viewer_roster_id) -> str:
    """Injury Watch section (viewer's roster only), extracted verbatim
    from build_dashboard_body so the shell-first section API renders the
    exact same markup as the inline path."""
    from app import ensure_injury_bits, html, logger

    _injury_watch_html = ""
    try:
        ensure_injury_bits(ctx)
        _inj_df = ctx.get("injury_df")
        _vid_s = str(viewer_roster_id or "")
        _inj_rows = []
        if _inj_df is not None and not getattr(_inj_df, "empty", True) and _vid_s:
            _has_rid = "RosterID" in getattr(_inj_df, "columns", [])
            for _, _row in _inj_df.iterrows():
                try:
                    if _has_rid and str(_row.get("RosterID") or "") != _vid_s:
                        continue
                    _st = str(_row.get("Status") or _row.get("Injury") or "").strip()
                    if not _st or _st.lower() in ("active", "healthy", ""):
                        continue
                    _pn = str(_row.get("Player") or "")
                    _pos = str(_row.get("Pos") or "")
                    # Player name opens the player modal when the row
                    # carries a real player id; defenses and kickers stay
                    # plain (their modal is not a real player profile).
                    _pid = str(_row.get("PlayerID") or "").strip()
                    if (_pid and _pid.lower() not in ("nan", "none")
                            and _pos.strip().upper() not in ("DEF", "K")):
                        _pn_html = (
                            f"<span class='player-clickable' style='cursor:pointer;' "
                            f"data-player-id='{html.escape(_pid, quote=True)}' "
                            f"data-player-name='{html.escape(_pn, quote=True)}'>"
                            f"{html.escape(_pn)}</span>"
                        )
                    else:
                        _pn_html = html.escape(_pn)
                    _inj_rows.append(
                        '<div class="cc-inj-row">'
                        f'<span><strong>{_pn_html}</strong> '
                        f'<span class="cc-muted">{html.escape(_pos)}</span></span>'
                        f'<span class="cc-inj-status">{html.escape(_st)}</span>'
                        '</div>'
                    )
                except Exception:
                    continue
                if len(_inj_rows) >= 6:
                    break
        if _inj_rows:
            _injury_watch_html = (
                '<section class="os-side-plain cc-inj-card" id="dashInjuryWatch">'
                '<div class="cc-inj-head">'
                '<div class="cc-inj-head-icon"><i class="fa-solid fa-heart-crack" aria-hidden="true"></i></div>'
                '<div><h2 class="cc-inj-title">Injury Watch</h2>'
                '<div class="cc-inj-sub">Your roster</div></div>'
                '<button type="button" class="card-collapse-toggle cc-head-toggle" aria-label="Toggle section" aria-expanded="true" data-target="dash-inj-body">&#9660;</button>'
                '</div>'
                '<div class="card-collapsible-body" id="dash-inj-body">'
                + "".join(_inj_rows) +
                '</div></section>'
            )
    except Exception:
        logger.debug("dashboard injury watch failed", exc_info=True)
        _injury_watch_html = ""
    return _injury_watch_html

