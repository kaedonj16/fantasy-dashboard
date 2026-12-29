"""Front Office Report v2: structured, data-grounded team report.

Replaces the prose-only GM memo on the Season Hub. The report is two parts:

- Card summary: verdict stamp, headline, key numbers, top move, and a
  "View full report" button. Rendered into the existing Season Hub card.
- Full report: opened as a modal. Verdict, top move, since-last-week changes,
  roster table, computed positional grades, trade targets with prefilled
  Trade Analyzer links, waiver targets, cut candidates, and a GM alert.

Design rules (from the product review):
- Grades, ranks, values, and tiers are computed server-side. The model only
  writes narrative around numbers it is given. It never invents players,
  stats, or ranks.
- Copy uses no em dashes. Records use hyphens (2-0).
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import re
from urllib.parse import quote_plus

from dashboard_services.ai.cache import (
    AI_CACHE_FALLBACK_TTL,
    build_ai_cache_key,
    load_cached_ai_text,
    save_cached_ai_text,
)
from dashboard_services.ai.client import AIRateLimitError, AIUnavailableError
from dashboard_services.ai.context_builders import (
    _ctx_is_sf,
    _record_pf_pa_for_roster,
    build_model_value_lookup,
    build_team_gm_context,
    build_trade_suggestions_context,
    ctx_scoring_type,
)
from dashboard_services.ai.prompts import (
    generate_front_office_report_result,
    normalize_trade_scoring_type,
)
from dashboard_services.ai.renderer import (
    _ai_error_notice,
    _ctx_with_playoff_odds,
    _emit_ai_html,
    ai_available,
)
from dashboard_services.providers.espn_api import safe_float
from utils.roster_strength import STARTER_THRESHOLD

logger = logging.getLogger(__name__)

# v10: Front Office League Report redesign (compact rows, rooms strip,
# Roster Intel, unified modal layout); v9 reports carry the old layout
# and must not hit. v9: reports gain the Playoff Path section
# (in-window only); v8 cached reports predate the section and must not
# hit. v8: report prose runs through the tier-language scrub (exact
# ranks collapse out of spaced/tier role forms); v7 reports can still
# carry an exact rank as role language ("RB18 type") and must not hit.
CACHE_VERSION = "v10"
_SKILL_POS = ("QB", "RB", "WR", "TE")


def _fmt_playoff_pct_display(value) -> str:
    """Playoff odds for display: one decimal, floored, so an undecided
    99.9 never rounds up to 100. A literal 100 / 0 appears only when the
    raw value is exact (clinched / eliminated). Mirrors app.py's
    _fmt_playoff_pct_display and the Playoff Odds page rule."""
    try:
        raw = float(value)
    except (TypeError, ValueError):
        return "0"
    if raw >= 100:
        return "100"
    if raw <= 0:
        return "0"
    return f"{math.floor(raw * 10 + 1e-9) / 10:.1f}"


# ──────────────────────────────────────────────────────────────────────────────
# Data builders (all computed, no model judgment)
# ──────────────────────────────────────────────────────────────────────────────

def _safe_str(v) -> str:
    return "" if v is None else str(v)


def _roster_lookup(ctx: dict, viewer_roster_id: str) -> dict | None:
    for r in ctx.get("rosters") or []:
        if str(r.get("roster_id")) == str(viewer_roster_id):
            return r
    return None


def _build_roster_rows(ctx: dict, roster: dict, model_value_lookup: dict) -> list[dict]:
    """Every rostered player with market data, sorted by value desc."""
    players_index = ctx.get("players_index") or {}
    players_map = ctx.get("players_map") or {}
    players_full = ctx.get("players") or {}
    rows: list[dict] = []
    for pid in roster.get("players") or []:
        spid = str(pid)
        mv = model_value_lookup.get(spid) or {}
        meta = players_index.get(spid) or players_map.get(spid) or {}
        full = players_full.get(spid) or {}
        name = meta.get("full_name") or meta.get("name") or mv.get("name") or "Unknown"
        pos = str(meta.get("position") or meta.get("pos") or mv.get("position") or "?").upper()
        team = meta.get("team") or mv.get("team") or "FA"
        value = round(safe_float(mv.get("value") or mv.get("model_value") or mv.get("trade_value")), 1)
        threshold = STARTER_THRESHOLD.get(pos, 350)
        role = "Starter" if value >= threshold else "Depth"
        raw_status = str(full.get("injury_status") or full.get("status") or "").strip().upper()
        injury = "" if raw_status in ("", "ACTIVE", "ACT") else raw_status
        # The player's own bye week, from whichever player record the
        # provider populated. This is the ONLY authoritative bye for
        # the player: the static teams index is a fallback for players
        # whose records carry none (see _urgent_needs).
        bye_week = None
        for _src in (meta, full, mv):
            for _key in ("bye_week", "byeWeek", "bye", "nflByeWeek"):
                _bv = _src.get(_key)
                if _bv in (None, ""):
                    continue
                try:
                    bye_week = int(_bv)
                except (TypeError, ValueError):
                    bye_week = None
                if bye_week:
                    break
            if bye_week:
                break
        trend = mv.get("rank_change_7d")
        try:
            trend = None if trend is None else float(trend)
        except (TypeError, ValueError):
            trend = None
        rows.append({
            "id": spid,
            "name": name,
            "position": pos,
            "team": team,
            "age": meta.get("age") if meta.get("age") not in (None, "") else mv.get("age"),
            "value": value,
            "pos_rank": mv.get("pos_rank"),
            "pos_rank_label": mv.get("pos_rank_label") or "",
            "role": role,
            "trend_7d": trend,
            "injury": injury,
            "bye_week": bye_week,
        })
    rows.sort(key=lambda r: r["value"], reverse=True)
    return rows


def _fo_score_map(ctx, season, week):
    """This week's pool start scores for the league, or None.

    App-process pool (utils.waivers.pool_score_map); None when no
    score-kind pool exists, so callers fall back instead of guessing.
    """
    try:
        from utils.waivers import pool_score_map
        scores = pool_score_map(
            season, week,
            (ctx or {}).get("raw_scoring_settings")
            or (ctx or {}).get("scoring_settings"))
        return scores or None
    except Exception:
        return None


def _fo_locked_starters(ctx, season, week, roster, teams_by_pid):
    try:
        from utils.waivers import game_locked_starter_pids
        return game_locked_starter_pids(
            season, week, (roster or {}).get("starters") or [],
            teams_by_pid) or None
    except Exception:
        return None


def _fill_pick(fills, *, ctx=None, season=0, week=0, scoring=None):
    """The fill-in for an unavailable starter: this week's start-score
    leader among the healthy, slot-legal bench options.

    The old pick was max by model (dynasty) value, which names the
    most valuable bench player, not the best start this week. Score
    first (pool), projection second (the week's proj map), value only
    when neither exists for a candidate.
    """
    if not fills:
        return None
    scores = {}
    if ctx is not None:
        scores = _fo_score_map(
            {"raw_scoring_settings": scoring} if scoring else ctx,
            season or (ctx or {}).get("season")
            or (ctx or {}).get("current_season"),
            week or (ctx or {}).get("current_week")
            or (ctx or {}).get("week")) or {}
    proj: dict = {}
    if ctx is not None and not scores:
        try:
            from utils.role_state import _week_projections
            proj = _week_projections(
                ctx, int(week or (ctx or {}).get("current_week") or 0)) or {}
        except Exception:
            proj = {}

    def _key(b):
        pid = str(b.get("id") or "")
        if pid in scores:
            return (2, scores[pid])
        if pid in proj:
            try:
                return (1, float(proj[pid]))
            except (TypeError, ValueError):
                pass
        return (0, safe_float(b.get("value")))

    return max(fills, key=_key)


def _grade_for_percentile(pct: float) -> str:
    if pct >= 80:
        return "A"
    if pct >= 60:
        return "B"
    if pct >= 40:
        return "C"
    if pct >= 20:
        return "D"
    return "F"


def _positional_grades(ctx: dict, viewer_roster_id: str, model_value_lookup: dict) -> list[dict]:
    """League-relative positional grades.

    Ranks come from context_builders.positional_room_ranks, the one
    shared computation (league_format_value_lookup buckets ranked by
    rank_rosters_by_position) that the My Leagues card and the Teams
    page also read, so the surfaces cannot disagree. This function
    used to re-bucket build_model_value_lookup values — a different
    format resolution — and landed a place off the card for the same
    room (QB 11th of 12 on the card, 12 of 12 here; iteration 2).
    The grade is a coarse letter off the rank percentile (2nd of 10
    is an A). ``model_value_lookup`` is still accepted for the
    callers that pass it; the ranks no longer read it.
    """
    from dashboard_services.ai.context_builders import positional_room_ranks

    n_teams = len(ctx.get("rosters") or [])
    try:
        room = positional_room_ranks(ctx)
    except Exception:
        logger.debug("[front-office] shared room ranks failed", exc_info=True)
        room = {"ranks": {}, "strengths": {}, "of": n_teams}
    ranks = room.get("ranks") or {}
    strengths = room.get("strengths") or {}
    n_teams = int(room.get("of") or n_teams)
    viewer = str(viewer_roster_id)
    grades = []
    for pos in _SKILL_POS:
        rank = (ranks.get(pos) or {}).get(viewer, n_teams)
        pct = 100.0 * (n_teams - rank) / max(n_teams - 1, 1) if n_teams > 1 else 50.0
        grades.append({
            "pos": pos,
            "grade": _grade_for_percentile(pct),
            "rank": rank,
            "of": n_teams,
            "score": round(float((strengths.get(viewer) or {}).get(pos) or 0.0), 1),
        })
    return grades


def _last_week_result(ctx: dict, viewer_roster_id: str) -> dict | None:
    """Best-effort: last completed week's result from df_weekly."""
    try:
        dfw = ctx.get("df_weekly")
        week = int(ctx.get("current_week") or 0)
        if dfw is None or week <= 1 or getattr(dfw, "empty", True):
            return None
        cols = set(dfw.columns)
        if not {"week", "points"}.issubset(cols):
            return None
        rid_col = "roster_id" if "roster_id" in cols else ("owner" if "owner" in cols else None)
        if not rid_col:
            return None
        last = week - 1
        wk = dfw[dfw["week"] == last]
        if wk.empty:
            return None
        me = wk[wk[rid_col].astype(str) == str(viewer_roster_id)]
        if me.empty:
            return None
        me_row = me.iloc[0]
        my_pts = round(float(me_row.get("points") or 0.0), 1)
        opp_pts = None
        opp_name = ""
        mid_col = "matchup_id" if "matchup_id" in cols else None
        if mid_col is not None:
            mid = me_row.get(mid_col)
            foes = wk[(wk[mid_col] == mid) & (wk[rid_col].astype(str) != str(viewer_roster_id))]
            if not foes.empty:
                foe = foes.iloc[0]
                opp_pts = round(float(foe.get("points") or 0.0), 1)
                opp_name = _safe_str(foe.get("owner") or foe.get("team_name") or "")
        # An unknown opponent score is NOT a tie: result stays empty
        # and every consumer hides the result line rather than
        # printing a fabricated T (or a 0 for the opponent).
        if opp_pts is None:
            result = ""
        elif my_pts > opp_pts:
            result = "W"
        elif my_pts < opp_pts:
            result = "L"
        else:
            result = "T"
        return {"week": last, "result": result, "pf": my_pts, "pa": opp_pts, "opponent": opp_name}
    except Exception:
        logger.debug("[front-office] last-week lookup failed", exc_info=True)
        return None


def _this_week_matchup(ctx: dict, viewer_roster_id: str) -> dict | None:
    """Best-effort: current week's opponent and their record."""
    try:
        dfw = ctx.get("df_weekly")
        week = int(ctx.get("current_week") or 0)
        if dfw is None or week < 1 or getattr(dfw, "empty", True):
            return None
        cols = set(dfw.columns)
        rid_col = "roster_id" if "roster_id" in cols else ("owner" if "owner" in cols else None)
        mid_col = "matchup_id" if "matchup_id" in cols else None
        if not rid_col or not mid_col:
            return None
        wk = dfw[dfw["week"] == week]
        me = wk[wk[rid_col].astype(str) == str(viewer_roster_id)]
        if me.empty:
            return None
        mid = me.iloc[0].get(mid_col)
        foes = wk[(wk[mid_col] == mid) & (wk[rid_col].astype(str) != str(viewer_roster_id))]
        if foes.empty:
            return None
        foe = foes.iloc[0]
        return {
            "opponent": _safe_str(foe.get("owner") or foe.get("team_name") or ""),
            "opponent_roster_id": _safe_str(foe.get("roster_id") or ""),
        }
    except Exception:
        logger.debug("[front-office] this-week lookup failed", exc_info=True)
        return None


def _trade_targets(ctx: dict, viewer_roster_id: str, scoring_type: str) -> list[dict]:
    """Top 3 trade packages from the existing suggestions engine, with
    prefilled Trade Analyzer deep links. Side A = you get, Side B = you give."""
    try:
        sugg = build_trade_suggestions_context(_ctx_with_playoff_odds(ctx, block=False), viewer_roster_id)
    except Exception:
        logger.debug("[front-office] trade suggestions failed", exc_info=True)
        return []
    if not sugg:
        return []
    partners = sorted(
        sugg.get("top_partners") or [],
        key=lambda p: float(p.get("suggestion_score") or 0),
        reverse=True,
    )[:3]
    platform = _safe_str(ctx.get("platform") or "sleeper")
    season = ctx.get("current_season") or ctx.get("season") or ""
    league_id = _safe_str(ctx.get("league_id") or "")
    # Parity guard (Wave 1 legality at the report level): a
    # designated keeper is untradeable, so a card naming one — on
    # either side — is dropped even if an engine regression let it
    # through upstream.
    try:
        from utils.league_rules import keeper_locked_ids as _klids

        _locked = {str(pid) for pid in _klids(ctx)}
    except Exception:
        _locked = set()
    # Partner viability (audit 2026-12-11): priced deals get the same
    # trade_partner_checks.evaluate_package pass potential targets
    # already get. A package the partner cannot survive (he cannot
    # field his required starters afterwards) is dropped here, the
    # same treatment vetoed potential targets get in their builder.
    # The check only fires when both rosters resolve to real player
    # rows from the value lookup; with no rows there is nothing to
    # judge, so the deal stands (the builders' partner_vetoed gate
    # covers hand-built targets in tests).
    _value_lookup = {}
    try:
        _value_lookup = build_model_value_lookup(
            ctx.get("model_value_table") or [],
            is_sf=_ctx_is_sf(ctx),
            scoring_type=scoring_type,
        )
    except Exception:
        _value_lookup = {}
    _players_index = ctx.get("players_index") or {}
    _players_map = ctx.get("players_map") or {}

    def _ordered_for(roster: dict) -> list[dict]:
        out = []
        for pid in (roster or {}).get("players") or []:
            spid = str(pid)
            mv = _value_lookup.get(spid) or {}
            meta = _players_index.get(spid) or _players_map.get(spid) or {}
            pos = str(meta.get("position") or meta.get("pos")
                      or mv.get("position") or "").upper()
            if pos not in ("QB", "RB", "WR", "TE"):
                continue
            value = round(safe_float(
                mv.get("value") or mv.get("model_value")
                or mv.get("trade_value")), 1)
            if value <= 0:
                continue
            out.append({
                "id": spid,
                "name": _safe_str(meta.get("full_name") or meta.get("name")
                                  or mv.get("name") or spid),
                "position": pos, "value": value,
                "age": meta.get("age") if meta.get("age") not in (None, "")
                else mv.get("age"),
            })
        return out

    _rosters_by_id = {
        str(r.get("roster_id") or ""): r for r in ctx.get("rosters") or []}
    _viewer_roster = _roster_lookup(ctx, viewer_roster_id) or {}
    _viewer_players = _ordered_for(_viewer_roster)

    def _partner_vetoed(partner_roster: dict, send_raw: list,
                        receive_raw: list) -> bool:
        partner_players = _ordered_for(partner_roster)
        if not partner_players or not _viewer_players:
            return False

        def _norm(rows):
            return [{
                "id": str(g.get("id") or ""),
                "name": _safe_str(g.get("name") or ""),
                "position": _safe_str(g.get("position") or ""),
                "value": safe_float(g.get("value")),
            } for g in rows or []]

        try:
            from dashboard_services.trade_partner_checks import (
                evaluate_package as _evaluate_package,
                slot_requirements as _slot_requirements,
            )

            reqs = _slot_requirements(
                roster_positions=ctx.get("roster_positions") or [],
                is_sf=bool(_ctx_is_sf(ctx)))
            try:
                from dashboard_services.keeper_core import (
                    is_keeper_format as _is_kf,
                )

                dyn_or_kp = bool(_is_kf(ctx)) or bool(ctx.get("is_dynasty"))
            except Exception:
                dyn_or_kp = False
            ev = _evaluate_package(
                partner_players=partner_players,
                viewer_players=_viewer_players,
                send=_norm(send_raw), receive=_norm(receive_raw),
                requirements=reqs, ctx=ctx,
                is_dynasty_or_keeper=dyn_or_kp)
            return not ev.get("viable")
        except Exception:
            logger.debug("[front-office] priced-deal partner check failed",
                         exc_info=True)
            return False

    targets = []
    for p in partners:
        gets = (p.get("targets_they_have") or [])[:2]
        gives = (p.get("targets_viewer_sends") or [])[:3]
        if not gets or not gives:
            continue
        if _locked and any(str(g.get("id")) in _locked
                           for g in gets + gives):
            continue
        _partner_roster = _rosters_by_id.get(str(p.get("roster_id") or "")) or {}
        if _partner_vetoed(_partner_roster, gives, gets):
            continue
        get_ids = ",".join(str(g.get("id")) for g in gets if g.get("id"))
        give_ids = ",".join(str(g.get("id")) for g in gives if g.get("id"))
        url = (
            f"/{platform}/{season}/{league_id}/trade"
            f"?a={get_ids}&b={give_ids}"
        )
        # Partner acceptance context: why they'd say yes. The suggestion
        # engine already pays from bench surplus at positions the partner
        # needs, so the overlap below is usually non-empty; the computed
        # line keeps the AI's note honest about the partner's motivation.
        rid = str(p.get("roster_id") or "")
        partner_record = ""
        try:
            partner_record = _record_pf_pa_for_roster(ctx, rid)[0] or ""
        except Exception:
            logger.debug("[front-office] partner record failed", exc_info=True)
        partner_needs = [str(n).upper() for n in (p.get("partner_needs") or [])]
        give_positions = [
            str(g.get("position") or "").upper() for g in gives
        ]
        need_overlap = [pos for pos in give_positions if pos in partner_needs]
        value_get = safe_float(p.get("value_you_get"))
        value_give = safe_float(p.get("value_you_give"))
        if need_overlap:
            why_they_say_yes = (
                f"Fills their {'/'.join(dict.fromkeys(need_overlap))} need."
            )
        elif value_give > value_get:
            why_they_say_yes = "They win the value math."
        else:
            # No evidenced motive on their side: say exactly that
            # instead of inventing one (audit 2026-12-11).
            why_they_say_yes = "No clear need match on their side."
        base = {
            "partner": _safe_str(p.get("team_name") or ""),
            "partner_record": partner_record,
            "partner_needs": partner_needs,
            "partner_direction": _safe_str(p.get("partner_direction") or ""),
            "why_they_say_yes": why_they_say_yes,
            "depth_warnings": [str(w) for w in (p.get("depth_warnings") or [])],
            "depth_checked": bool(p.get("depth_checked")),
        }
        targets.append({
            **base,
            "gets": [
                {
                    "id": str(g.get("id")),
                    "name": _safe_str(g.get("name")),
                    "position": _safe_str(g.get("position")),
                    "age": g.get("age"),
                    "value": round(safe_float(g.get("value")), 1),
                    "tier": _safe_str(g.get("tier") or ""),
                }
                for g in gets
            ],
            "gives": [
                {
                    "id": str(g.get("id")),
                    "name": _safe_str(g.get("name")),
                    "position": _safe_str(g.get("position")),
                    "value": round(safe_float(g.get("value")), 1),
                }
                for g in gives
            ],
            "fairness": p.get("fairness"),
            "fairness_label": _fairness_label(p.get("fairness"),
                                              p.get("value_you_get"),
                                              p.get("value_you_give")),
            "acceptance_rate": p.get("acceptance_rate"),
            "acceptance_label": _acceptance_label(p.get("acceptance_rate")),
            "analyzer_url": url,
        })
        # Second deal with the same partner (different need), when the
        # engine found one: it renders as its own card.
        alt = p.get("alt_deal") or {}
        alt_gets = (alt.get("gets") or [])[:2]
        alt_gives = (alt.get("gives") or [])[:3]
        if alt_gets and alt_gives:
            # Same legality + viability gates as the main deal: the
            # keeper-lock test covers the ALT's players, the partner
            # check prices the ALT package, and the why line is
            # computed from the ALT's gives, not the main deal's.
            if _locked and any(str(g.get("id")) in _locked
                               for g in alt_gets + alt_gives):
                alt_gets = []
            elif _partner_vetoed(_partner_roster, alt_gives, alt_gets):
                alt_gets = []
        if alt_gets and alt_gives:
            a_get_ids = ",".join(str(g.get("id")) for g in alt_gets if g.get("id"))
            a_give_ids = ",".join(str(g.get("id")) for g in alt_gives if g.get("id"))
            alt_overlap = [
                pos for pos in
                (str(g.get("position") or "").upper() for g in alt_gives)
                if pos in partner_needs
            ]
            alt_get_value = sum(safe_float(g.get("value")) for g in alt_gets)
            alt_give_value = sum(safe_float(g.get("value")) for g in alt_gives)
            if alt_overlap:
                alt_why = (
                    f"Fills their {'/'.join(dict.fromkeys(alt_overlap))} need."
                )
            elif alt_give_value > alt_get_value:
                alt_why = "They win the value math."
            else:
                alt_why = "No clear need match on their side."
            targets.append({
                **base,
                "why_they_say_yes": alt_why,
                "gets": [
                    {
                        "id": str(g.get("id")),
                        "name": _safe_str(g.get("name")),
                        "position": _safe_str(g.get("position")),
                        "age": g.get("age"),
                        "value": round(safe_float(g.get("value")), 1),
                        "tier": _safe_str(g.get("tier") or ""),
                    }
                    for g in alt_gets
                ],
                "gives": [
                    {
                        "id": str(g.get("id")),
                        "name": _safe_str(g.get("name")),
                        "position": _safe_str(g.get("position")),
                        "value": round(safe_float(g.get("value")), 1),
                    }
                    for g in alt_gives
                ],
                "fairness": alt.get("fairness"),
                "fairness_label": _fairness_label(
                    alt.get("fairness"),
                    sum(safe_float(g.get("value")) for g in alt_gets),
                    sum(safe_float(g.get("value")) for g in alt_gives),
                ),
                "acceptance_rate": alt.get("acceptance_rate"),
                "acceptance_label": _acceptance_label(alt.get("acceptance_rate")),
                "depth_warnings": [str(w) for w in (alt.get("depth_warnings") or [])],
                "depth_checked": bool(alt.get("depth_checked")),
                "analyzer_url": (
                    f"/{platform}/{season}/{league_id}/trade"
                    f"?a={a_get_ids}&b={a_give_ids}"
                ),
            })
    return targets[:4]


def _fairness_label(fairness, value_get=None, value_give=None) -> str:
    """Plain-language fairness for the card pill: 'Fair deal, within 5%'.

    Honesty rules (audit 2026-12-11): below the trade engine's fair
    band (FAIR_BAND_MIN = 0.80 in trade_partner_checks) a deal is not
    called fair at all, and when the viewer gains value the label
    says so — the old neutral wording hid exactly the direction that
    makes the partner refuse."""
    try:
        f = float(fairness)
    except (TypeError, ValueError):
        return ""
    if f <= 0:
        return ""
    off = max(0, int(round((1.0 - f) * 100)))
    if f < 0.80:
        return f"Lopsided deal, {off}% off even"
    try:
        get_v, give_v = float(value_get or 0), float(value_give or 0)
    except (TypeError, ValueError):
        get_v = give_v = 0.0
    if give_v > get_v > 0:
        return f"Fair deal, you add about {off}%"
    if get_v > give_v > 0:
        return f"Fair deal, you gain about {off}%"
    if off <= 2:
        return "Fair deal, even"
    return f"Fair deal, within {off}%"


def _acceptance_label(rate) -> str:
    """Acceptance estimate (5-90 scale) as a card pill label."""
    try:
        r = int(rate)
    except (TypeError, ValueError):
        return ""
    if r <= 0:
        return ""
    if r >= 60:
        return "Likely to accept"
    if r >= 40:
        return "Possible"
    return "Long shot"


# ── Headline eligibility gates (audit 2026-12-11) ───────────────────────────
# A priced deal can render as a Trade targets card while still being a
# bad headline: the partner is a long shot to accept, the "fix" is at a
# position that is already a strength, the QB room is already covered,
# the headline get cannot play, or the partner cannot field starters
# after the deal. These helpers are the single eligibility test both
# board builders (Top Moves and the decision board) apply before a
# deal may headline; section cards are unaffected except where a gate
# is applied at build time in _trade_targets itself (partner veto,
# keeper locks).

def _is_long_shot(t: dict) -> bool:
    """Acceptance below the Possible band (<40, the 'Long shot' label)."""
    if str(t.get("acceptance_label") or "") == "Long shot":
        return True
    try:
        rate = float(t.get("acceptance_rate"))
    except (TypeError, ValueError):
        return False
    return 0 < rate < 40


def _fixable_worst(grades: list[dict], holes: list[str] | None = None):
    """The worst positional grade, but only when it is actually weak:
    ranked in the bottom half of the league, or a true starter hole.
    A room ranked 3 of 10 is a strength, so nothing 'fixes' it and no
    selection bonus attaches to it."""
    if not grades:
        return None
    worst = max(grades, key=lambda g: g["rank"])
    pos = str(worst.get("pos") or "").upper()
    hole_set = {str(h or "").upper() for h in (holes or [])}
    if pos in hole_set:
        return worst
    try:
        rank, of = int(worst.get("rank") or 0), int(worst.get("of") or 0)
    except (TypeError, ValueError):
        return None
    if of > 0 and rank * 2 >= of:
        return worst
    return None


def _trade_headline_block(t: dict, *, qb: dict | None = None,
                          holes: list[str] | None = None) -> str:
    """Why a priced deal may not headline ('' when it may). Checks, in
    order: partner viability veto, acceptance floor, the headline
    get's availability, and QB coverage."""
    if t.get("partner_vetoed"):
        return "partner cannot field starters after this deal"
    if _is_long_shot(t):
        return "long shot to be accepted"
    gets = t.get("gets") or []
    if not gets:
        return "no headline get"
    for g in gets:
        canon = _inj_canonical(str(g.get("injury") or ""))
        if canon in _SERIOUS_DESIGNATIONS or canon == "QUESTIONABLE":
            return f"headline get is {canon}"
    headline = gets[0]
    if str(headline.get("position") or "").upper() == "QB":
        hole_set = {str(h or "").upper() for h in (holes or [])}
        if (qb and qb.get("covered") and not qb.get("add_allowed")
                and "QB" not in hole_set):
            return "QB room already covered"
    return ""


def _starter_bar(pos: str) -> float:
    """Starter-caliber value bar for a position, tolerant of test envs
    where STARTER_THRESHOLD is stubbed to a non-dict."""
    try:
        return float(STARTER_THRESHOLD.get(pos, 350))
    except Exception:
        return 350.0


def _position_slots(ctx: dict) -> dict[str, int]:
    """Dedicated starting slots per skill position from roster_positions.

    FLEX is fungible and not attributed (same convention as the trade
    engine's depth model); SUPER_FLEX counts toward QB. Defaults to a
    standard 1QB lineup when the league shape is unknown."""
    rp = [str(p or "").upper() for p in (ctx.get("roster_positions") or [])]
    if not rp:
        return {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
    return {
        "QB": max(1, rp.count("QB") + rp.count("SUPER_FLEX")),
        "RB": max(1, rp.count("RB")),
        "WR": max(1, rp.count("WR")),
        "TE": max(1, rp.count("TE")),
    }


_FLEX_SLOT_NAMES = ("FLEX", "WRRB_FLEX")


def _flex_slot_count(ctx: dict) -> int:
    """RB/WR/TE-eligible flex slots in the league's roster positions.
    SUPER_FLEX is not counted here: it is QB-eligible and already raises
    the QB slot count in _position_slots."""
    rp = [str(p or "").upper() for p in (ctx.get("roster_positions") or [])]
    return sum(1 for p in rp if p in _FLEX_SLOT_NAMES)


def _skill_starter_capacity(ctx: dict) -> int:
    """How many RB/WR/TE players a team starts each week: dedicated
    RB + WR + TE slots plus flex slots. A skill player ranked below
    this on his own roster is genuinely behind the starters; with two
    flex spots, a WR3 is usually NOT (Kaedon's correction, 2026-10-14)."""
    slots = _position_slots(ctx)
    return slots.get("RB", 0) + slots.get("WR", 0) + slots.get("TE", 0) + _flex_slot_count(ctx)


def _potential_trade_targets(ctx: dict, viewer_roster_id: str,
                             model_value_lookup: dict,
                             positions: list[str],
                             limit: int = 4, per_position: int = 2,
                             qb_add_allowed: bool = True) -> list[dict]:
    """Players worth pursuing at the viewer's need positions, rostered by
    leaguemates. Used when the suggestions engine cannot construct a fair
    package: the report still names who to go get instead of silently
    dropping the trade section.

    Reworked ranking: a candidate must not be seriously injured, and is
    ranked by how gettable he is: genuine surplus for his owner first,
    then depth on the partner's roster, then how close the viewer's own
    surplus package gets to fair value, never by raw value alone.
    Surplus is FLEX-AWARE: a skill player is surplus only when his rank
    among all of the partner's RB/WR/TE players falls below their total
    starting capacity (dedicated slots + flex slots), because flex
    spots absorb exactly that depth. A partner's starter can still
    appear, but only flagged as a Reach with the reason attached. The
    gap to fair and a starting-point piece from the viewer's surplus
    are reported honestly instead of an invented priced deal."""
    priority: list[str] = []
    for pos in positions or []:
        p = str(pos or "").upper()
        if p in ("QB", "RB", "WR", "TE") and p not in priority:
            priority.append(p)
    if not priority:
        return []
    if not qb_add_allowed:
        priority = [p for p in priority if p != "QB"]
        if not priority:
            return []
    prio = {pos: i for i, pos in enumerate(priority)}
    slots = _position_slots(ctx)
    players_index = ctx.get("players_index") or {}
    players_map = ctx.get("players_map") or {}
    roster_map = ctx.get("roster_map") or {}
    inj_lookup = _injury_lookup(ctx)
    viewer_rid = str(viewer_roster_id)
    # Parity (shared checks): this builder historically priced its
    # own packages with no legality pass, so it could pitch a
    # designated keeper (untradeable, Wave 1) as a target, offer the
    # viewer's own designated keeper as the payment, and pitch a
    # partner's sole starter as a "Reach". The shared layers judge
    # all three below: keeper locks filter both sides, and
    # trade_partner_checks.evaluate_package vetoes priced packages
    # the partner cannot survive.
    try:
        from utils.league_rules import keeper_locked_ids as _klids

        locked_ids = {str(pid) for pid in _klids(ctx)}
    except Exception:
        locked_ids = set()

    def _ordered_players(roster: dict, pos: str) -> list[dict]:
        out = []
        for pid in roster.get("players") or []:
            spid = str(pid)
            mv = model_value_lookup.get(spid) or {}
            meta = players_index.get(spid) or players_map.get(spid) or {}
            p = str(meta.get("position") or meta.get("pos") or mv.get("position") or "").upper()
            if p != pos:
                continue
            value = round(safe_float(mv.get("value") or mv.get("model_value") or mv.get("trade_value")), 1)
            if value <= 0:
                continue
            out.append({
                "id": spid,
                "name": _safe_str(meta.get("full_name") or meta.get("name") or mv.get("name") or spid),
                "position": pos,
                "team": _safe_str(meta.get("team") or mv.get("team") or "FA"),
                "age": meta.get("age") if meta.get("age") not in (None, "") else mv.get("age"),
                "value": value,
            })
        return sorted(out, key=lambda x: -x["value"])

    def _is_serious(pid: str) -> bool:
        return _inj_canonical(inj_lookup.get(pid) or "") in (
            "IR", "PUP", "NFI", "SUSP", "SUS", "OUT", "DOUBTFUL", "NA",
        )

    capacity = _skill_starter_capacity(ctx)
    flex_n = _flex_slot_count(ctx)

    def _skill_rank_map(roster: dict) -> dict[str, int]:
        """Player id -> rank (1 = best) among the roster's RB/WR/TE
        players by value. Compared against the flex-aware capacity to
        decide who is really behind the starters."""
        combined: list[dict] = []
        for pos in ("RB", "WR", "TE"):
            combined.extend(_ordered_players(roster, pos))
        combined.sort(key=lambda pl: -pl["value"])
        return {pl["id"]: i + 1 for i, pl in enumerate(combined)}

    # Viewer's sendable surplus: startable players who would not start
    # for the viewer either. Skill positions use the flex-aware capacity
    # (a flex starter is not a free chip); QB keeps the slot rule.
    viewer_roster = _roster_lookup(ctx, viewer_roster_id) or {}
    viewer_skill_ranks = _skill_rank_map(viewer_roster)
    surplus_pool: list[dict] = []
    surplus_by_pos: dict[str, list[dict]] = {}
    for pos in ("QB", "RB", "WR", "TE"):
        ordered = _ordered_players(viewer_roster, pos)
        bar = _starter_bar(pos)
        startable = [pl for pl in ordered if pl["value"] >= bar and not _is_serious(pl["id"])
                     and pl["id"] not in locked_ids]
        if pos == "QB":
            sendable = startable[slots.get(pos, 1):]
        else:
            sendable = [
                pl for pl in startable
                if viewer_skill_ranks.get(pl["id"], 0) > capacity
            ]
        surplus_by_pos[pos] = sendable
        surplus_pool.extend(sendable)
    surplus_pool.sort(key=lambda pl: pl["value"])

    def _package_for(target_val: float) -> tuple[float, list[dict]]:
        """Fairest cheapest-first prefix of the surplus pool (max 3)."""
        best_val, best_pkg, running = 0.0, [], 0.0
        best_fair = 0.0
        for i, pl in enumerate(surplus_pool[:3]):
            running += pl["value"]
            if running <= 0 or target_val <= 0:
                continue
            fair = min(running, target_val) / max(running, target_val)
            if fair > best_fair:
                best_fair, best_val, best_pkg = fair, running, surplus_pool[: i + 1]
        return best_val, best_pkg

    cands: list[dict] = []
    for r in ctx.get("rosters") or []:
        rid = str(r.get("roster_id") or "")
        if not rid or rid == viewer_rid:
            continue
        partner = _safe_str(roster_map.get(rid) or r.get("team_name") or f"Team {rid}")
        # Partner holes: positions where they cannot field their starters.
        partner_holes: list[str] = []
        for pos in ("QB", "RB", "WR", "TE"):
            ordered_all = _ordered_players(r, pos)
            bar = _starter_bar(pos)
            n_start = sum(1 for pl in ordered_all if pl["value"] >= bar)
            if n_start < slots.get(pos, 1):
                partner_holes.append(pos)
        partner_skill_ranks = _skill_rank_map(r)
        for pos in priority:
            ordered = _ordered_players(r, pos)
            bar = _starter_bar(pos)
            n_startable = sum(1 for pl in ordered if pl["value"] >= bar)
            for idx, cand in enumerate(ordered):
                if cand["value"] < bar:
                    continue
                depth_rank = idx + 1
                # Surplus is flex-aware: for skill positions he must fall
                # below the partner's TOTAL starting capacity (dedicated
                # slots + flex), not just his position's dedicated slots.
                # A WR3 in a two-flex league is a flex starter, not depth.
                # Starters are not excluded, but they can only ever be
                # flagged Reach (see attainability below).
                if pos == "QB":
                    skill_rank = None
                    buried = depth_rank - slots.get("QB", 1)
                    is_surplus = buried > 0
                else:
                    skill_rank = partner_skill_ranks.get(cand["id"])
                    buried = (skill_rank or 0) - capacity
                    is_surplus = buried > 0
                if _is_serious(cand["id"]):
                    continue
                if cand["id"] in locked_ids:
                    continue   # designated keeper: untradeable
                pkg_val, pkg = _package_for(cand["value"])
                gap = (min(pkg_val, cand["value"]) / max(pkg_val, cand["value"])
                       if pkg_val > 0 and cand["value"] > 0 else 0.0)
                start_piece = None
                for hole in partner_holes:
                    if surplus_by_pos.get(hole):
                        start_piece = surplus_by_pos[hole][0]
                        break
                if start_piece is None and pkg:
                    start_piece = pkg[0]
                cands.append({
                    **cand,
                    "partner": partner,
                    "partner_roster_id": rid,
                    "_pkg": pkg,
                    "partner_holes": partner_holes,
                    "depth_rank": depth_rank,
                    "skill_rank": skill_rank,
                    "buried": buried,
                    "flex_slots": flex_n,
                    "is_surplus": is_surplus,
                    "sole_starter": n_startable <= 1,
                    "gap_pct": int(round(gap * 100)),
                    "starting_point": (
                        {"name": start_piece["name"], "position": start_piece["position"]}
                        if start_piece else None
                    ),
                    "attainability": (
                        "Realistic"
                        if is_surplus and (gap >= 0.75 or (gap >= 0.60 and buried >= 2))
                        else "Reach"
                    ),
                })
    # Shared viability: a candidate carrying a priced package must
    # survive trade_partner_checks.evaluate_package (the partner
    # still fields his required starters after the deal). A package
    # that strips his sole starter is dropped here, not pitched as
    # a Reach. Candidates with no priced package stay name-only
    # targets: nothing is being offered, so nothing needs a veto.
    try:
        from dashboard_services.trade_partner_checks import (
            evaluate_package as _evaluate_package,
            slot_requirements as _slot_requirements,
        )

        _reqs = _slot_requirements(
            roster_positions=ctx.get("roster_positions") or [],
            is_sf=bool(_ctx_is_sf(ctx)))
        try:
            from dashboard_services.keeper_core import (
                is_keeper_format as _is_kf,
            )

            _dyn_or_kp = bool(_is_kf(ctx)) or bool(ctx.get("is_dynasty"))
        except Exception:
            _dyn_or_kp = False
        _rosters_by_id = {
            str(r.get("roster_id") or ""): r
            for r in ctx.get("rosters") or []}
        _viewer_players = []
        for _pos in ("QB", "RB", "WR", "TE"):
            _viewer_players.extend(_ordered_players(viewer_roster, _pos))
        _checked: list[dict] = []
        for c in cands:
            pkg = c.get("_pkg") or []
            if not pkg:
                _checked.append(c)
                continue
            partner_roster = _rosters_by_id.get(
                str(c.get("partner_roster_id") or "")) or {}
            partner_players = []
            for _pos in ("QB", "RB", "WR", "TE"):
                partner_players.extend(
                    _ordered_players(partner_roster, _pos))
            ev = _evaluate_package(
                partner_players=partner_players,
                viewer_players=_viewer_players,
                send=pkg,
                receive=[{k: c.get(k) for k in
                          ("id", "name", "position", "value")}],
                requirements=_reqs, ctx=ctx,
                is_dynasty_or_keeper=_dyn_or_kp)
            if not ev.get("viable"):
                continue
            c["partner_check"] = {
                "viable": True, "notes": ev.get("notes") or [],
            }
            if ev.get("keeper"):
                c["keeper_cost"] = ev["keeper"]
            _checked.append(c)
        cands = _checked
    except Exception:
        logger.debug("[front-office] potential-target checks failed",
                     exc_info=True)
    for c in cands:
        c.pop("_pkg", None)
    # Gettability first: surplus pieces and the players buried deepest
    # below the partner's starting group (flex included), closer to a
    # fair package, outrank a bigger name who will never move.
    cands.sort(key=lambda c: (
        prio[c["position"]],
        0 if c["is_surplus"] else 1,
        -c["buried"], -c["gap_pct"], -c["value"],
    ))
    out: list[dict] = []
    per_pos_count: dict[str, int] = {}
    for c in cands:
        if per_pos_count.get(c["position"], 0) >= per_position:
            continue
        per_pos_count[c["position"]] = per_pos_count.get(c["position"], 0) + 1
        out.append(c)
        if len(out) >= limit:
            break
    return out


def _fo_faab_context(ctx: dict, roster: dict | None) -> dict:
    """The league's real FAAB context, detected exactly as the Waivers
    page detects it (routes/waiver_bp._waiver_faab_context): Sleeper
    FAAB needs waiver_type 2 AND a positive waiver_budget (rolling
    priority leagues report the same type code), ESPN uses an explicit
    acquisition budget. Returns the selector inputs: waiver_type plus
    budget_total / budget_remaining, the remaining figure net of the
    viewer's roster-settings spend. When FAAB cannot be confirmed the
    type is "priority" and no budget is claimed, so guidance stays
    claim-based instead of inventing dollars."""
    settings: dict = {}
    for src in (ctx.get("league_settings"),
                (ctx.get("league") or {}).get("settings"),
                ctx.get("settings")):
        if isinstance(src, dict) and src:
            settings = src
            break

    def _int(key):
        try:
            return int(settings.get(key) or 0)
        except (TypeError, ValueError):
            return 0

    total = _int("waiver_budget") or _int("acquisition_budget") or None
    enabled = bool(total) and (
        _int("waiver_type") == 2 or _int("acquisition_budget") > 0)
    remaining = None
    if enabled and total:
        rsettings = (roster or {}).get("settings") or {}
        try:
            used = int(rsettings.get("waiver_budget_used")
                       or rsettings.get("acquisitionBudgetSpent") or 0)
        except (TypeError, ValueError):
            used = 0
        remaining = max(0, int(total) - used)
    return {
        "waiver_type": "faab" if enabled else "priority",
        "budget_total": int(total) if enabled and total else None,
        "budget_remaining": remaining,
    }


def _waiver_targets(ctx: dict, viewer_roster_id: str, model_value_lookup: dict,
                    scoring_type: str, weakest: list[str],
                    qb_add_allowed: bool = True,
                    hole_positions: list[str] | None = None,
                    direction: str | None = None,
                    playoff_pct=None) -> list[dict]:
    """Best free agents, from the shared waiver selector.

    Alignment (2026-12-10): this used to re-implement the selector's
    gates in report shape and never called
    ``utils.waivers.rank_team_waiver_suggestions``, so Front Office
    could pitch an add the Waivers page / Next Steps rejected (no
    lineup-gain judgement, no calendar need, no role/breakout inputs,
    a stale rostered set) and miss the add those surfaces led with.
    Now the report builds the same caller inputs Next Steps builds
    (app.py's _next_steps_waiver_claims, rebuilt here from the
    utils-level helpers because dashboard_services cannot import
    app.py): transactions-delta freshness, rookie-draft gate,
    breakout scores, per-week opportunity inputs and calendar need,
    per-position drop bars, starting-role signals, and the league's
    real FAAB budget. The selector decides; this function only maps
    its results into the report's presentation shape, so the why-line
    carries the selector's lineup-gain classification.

    QB adds stay suppressed at the pool level when the roster already
    covers the position (see _qb_context), the report's stricter
    coverage gate; the selector's own QB coverage rule also applies.
    """
    try:
        from utils.digest import (
            _calendar_need_from_availability,
            _waiver_need_context,
            waiver_add_clears_quality_bar,
            waiver_drop_bar_value,
        )
        from utils.waivers import (
            WEIGHTS as _WAIVER_WEIGHTS,
            rank_team_waiver_suggestions,
            selector_opportunity_inputs,
        )
    except Exception:
        logger.debug("[front-office] waiver selector import failed",
                     exc_info=True)
        return []
    roster = _roster_lookup(ctx, viewer_roster_id)
    if roster is None:
        return []
    is_redraft = scoring_type == "redraft"
    is_sf = bool(_ctx_is_sf(ctx))
    n_teams = len(ctx.get("rosters") or []) or 12
    holes = list(hole_positions or [])
    roster_positions = list(ctx.get("roster_positions") or [])
    players_index = ctx.get("players_index") or {}
    players_map = ctx.get("players_map") or {}
    players_full = ctx.get("players") or {}
    roster_pids = [str(p) for p in (roster.get("players") or [])]
    if not roster_pids:
        return []

    # Player facts (position / team / injury) from every index the ctx
    # carries, table rows last so a value row never overwrites a real
    # position with a blank.
    pidx: dict[str, dict] = {}
    for src in (players_index, players_map, players_full):
        for pid, meta in (src or {}).items():
            if not isinstance(meta, dict):
                continue
            entry = pidx.setdefault(str(pid), {})
            pos = str(meta.get("position") or meta.get("pos") or "").upper()
            if pos and not entry.get("position"):
                entry["position"] = pos
            team = str(meta.get("team") or "").upper()
            if team and not entry.get("team"):
                entry["team"] = team
            status = str(meta.get("injury_status") or meta.get("status") or "")
            if status and not entry.get("injury_status"):
                entry["injury_status"] = status
            name = meta.get("full_name") or meta.get("name")
            if name and not entry.get("full_name"):
                entry["full_name"] = str(name)
    tbl = ctx.get("model_value_table") or []
    value_by_pid: dict[str, float] = {}
    for pid, row in (model_value_lookup or {}).items():
        if isinstance(row, dict):
            value_by_pid[str(pid)] = safe_float(
                row.get("value") or row.get("model_value")
                or row.get("trade_value"))
    for row in tbl:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("id") or row.get("player_id") or "")
        if not pid:
            continue
        if pid not in value_by_pid:
            value_by_pid[pid] = safe_float(
                row.get("value") or row.get("model_value")
                or row.get("trade_value"))
        entry = pidx.setdefault(pid, {})
        pos = str(row.get("position") or row.get("pos") or "").upper()
        if pos and not entry.get("position"):
            entry["position"] = pos
        team = str(row.get("team") or "").upper()
        if team and not entry.get("team"):
            entry["team"] = team
    positions_by_pid = {pid: m["position"] for pid, m in pidx.items()
                        if m.get("position")}
    teams_by_pid = {pid: m["team"] for pid, m in pidx.items() if m.get("team")}
    injured_by_pid = {pid: m["injury_status"] for pid, m in pidx.items()
                      if m.get("injury_status")}

    rostered: set[str] = set()
    for r in ctx.get("rosters") or []:
        rostered.update(str(pid) for pid in (r.get("players") or []))

    season = ctx.get("current_season") or ctx.get("season")
    try:
        week = int(ctx.get("current_week") or ctx.get("week") or 0)
    except (TypeError, ValueError):
        week = 0
    try:
        season_i = int(season or 0)
    except (TypeError, ValueError):
        season_i = 0

    # Transactions delta (shared with Next Steps / waiver candidates
    # via utils.waiver_freshness): net provider transactions newer than
    # the ctx build into the rostered set, fail-soft.
    dropped: dict = {}
    try:
        from utils.waiver_freshness import (
            apply_delta_to_rostered,
            dropped_within,
            get_transactions_delta,
        )
        delta = get_transactions_delta(
            ctx.get("platform") or "sleeper", ctx.get("league_id") or "",
            season_i, ctx) or {}
        rostered = apply_delta_to_rostered(rostered, delta)
        dropped = dropped_within(delta, hours=48.0) or {}
    except Exception:
        logger.debug("[front-office] waiver delta skipped", exc_info=True)
        dropped = {}

    # Role states, resolved fail-soft exactly as Next Steps resolves
    # them: ctx-carried states first, then the waiver_role module.
    role_states: dict = {}
    try:
        from utils.waiver_role import resolve_role_states
        role_states = resolve_role_states(ctx, week or None) or {}
    except Exception:
        logger.debug("[front-office] waiver role states skipped",
                     exc_info=True)
        role_states = {}

    # Rookie-class eligibility, identical to Next Steps: this year's
    # rookies join the pool only once a classmate is rostered (the
    # rookie draft has happened). Gated on a sane DATABASE_URL like
    # the breakout lookup below; without a DB the gate stays off, the
    # same end state Next Steps reaches when its query fails.
    rookie_sids: set[str] = set()
    try:
        import os as _os
        _db_url = _os.getenv("DATABASE_URL", "").strip()
        if _db_url and not any(t in _db_url
                               for t in ("USER", "PASSWORD", "HOST")):
            from data_building.rookie_pipeline.pipeline import (
                get_active_rookie_class,
            )
            from dashboard_services.db import get_conn as _fo_get_conn
            _ry = get_active_rookie_class()
            with _fo_get_conn() as _wc:
                _rr = _wc.execute(
                    "SELECT sleeper_id FROM rookie_prospects "
                    "WHERE draft_class_year = %s AND sleeper_id IS NOT NULL",
                    (_ry,),
                ).fetchall()
            rookie_sids = {str(r["sleeper_id"]) for r in _rr
                           if r["sleeper_id"]}
    except Exception:
        logger.debug("[front-office] rookie gate skipped", exc_info=True)
        rookie_sids = set()
    rookie_draft_done = bool(
        rookie_sids and any(sid in rostered for sid in rookie_sids))

    # Candidate pool: unrostered league-wide, on an NFL team, skill
    # positions. Below-floor players enter tentatively only via a
    # fresh drop or a role state; the starting-role verdict below
    # keeps or drops them, as in Next Steps.
    min_value = float(getattr(_WAIVER_WEIGHTS, "min_value", 25.0) or 25.0)
    pool: list[dict] = []
    for row in tbl:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("id") or row.get("player_id") or "")
        if not pid or pid in rostered:
            continue
        pos = str(row.get("position") or row.get("pos")
                  or positions_by_pid.get(pid) or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        if pos == "QB" and not qb_add_allowed:
            continue
        team = str(row.get("team") or teams_by_pid.get(pid) or "").strip()
        if team.upper() in ("", "FA", "FREE AGENT", "N/A"):
            continue
        if pid in rookie_sids and not rookie_draft_done:
            continue
        val = value_by_pid.get(pid, 0.0)
        bypass = pid in dropped or pid in role_states
        if val < min_value and not bypass:
            continue
        try:
            pos_rank = row.get("pos_rank")
            pos_rank = int(pos_rank) if pos_rank not in (None, "") else None
        except (TypeError, ValueError):
            pos_rank = None
        try:
            age = float(row.get("age") or 0.0)
        except (TypeError, ValueError):
            age = 0.0
        cand = {
            "player_id": pid,
            "name": _safe_str(row.get("name") or row.get("full_name")
                              or (pidx.get(pid) or {}).get("full_name") or pid),
            "position": pos,
            "team": team,
            "value": val,
            "age": age,
            "pos_rank": pos_rank,
            "pos_rank_label": _safe_str(row.get("pos_rank_label") or ""),
            "rank_change_7d": row.get("rank_change_7d"),
            "injury_status": injured_by_pid.get(pid, ""),
            "dropped_at": dropped.get(pid),
            "dropped_bypass": pid in dropped,
            "admission_tentative": bypass,
        }
        for _k in ("ros_ppg", "own_proj_ppg", "trend_windows", "usage_stat",
                   "usage_delta", "injured_ahead", "vacated", "healthy_ahead",
                   "schedule_ease_rank", "schedule_total", "waiver_surprise",
                   "adds_count", "trending_adds", "adds_48h",
                   "playoff_schedule_ease_rank", "playoff_ease_rank",
                   "playoff_schedule_total"):
            if row.get(_k) is not None:
                cand[_k] = row[_k]
        pool.append(cand)
    if not pool:
        return []
    pool.sort(key=lambda c: -(c.get("value") or 0.0))

    # Breakout scores aligned with the Breakout Engine page, the
    # selector's speculative-upside input (same DATABASE_URL guard as
    # Next Steps).
    waiver_breakout: dict = {}
    try:
        import os as _os
        _db_url = _os.getenv("DATABASE_URL", "").strip()
        if _db_url and not any(t in _db_url
                               for t in ("USER", "PASSWORD", "HOST")):
            from dashboard_services.breakout_api import (
                aligned_breakout_scores,
            )
            waiver_breakout = aligned_breakout_scores(
                [c["player_id"] for c in pool[:100]],
                season_i or None) or {}
    except Exception:
        logger.debug("[front-office] breakout scores skipped", exc_info=True)
        waiver_breakout = {}

    # Bound the evaluated pool like Next Steps: top values, the best
    # few at each position (a pure value cut can exclude every TE),
    # plus any strong breakout or tentative admission.
    eval_pool = pool[:48]
    eval_ids = {c["player_id"] for c in eval_pool}
    per_pos: dict[str, int] = {}
    for c in eval_pool:
        per_pos[c["position"]] = per_pos.get(c["position"], 0) + 1
    for c in pool[48:]:
        if per_pos.get(c["position"], 0) < 6 and c["player_id"] not in eval_ids:
            eval_pool.append(c)
            eval_ids.add(c["player_id"])
            per_pos[c["position"]] = per_pos.get(c["position"], 0) + 1
    for c in pool[48:]:
        try:
            _bs = float((waiver_breakout or {}).get(c["player_id"]) or 0.0)
        except (TypeError, ValueError):
            _bs = 0.0
        if (_bs >= 50.0 or c.get("admission_tentative")) \
                and c["player_id"] not in eval_ids:
            eval_pool.append(c)
            eval_ids.add(c["player_id"])

    drop_bars = waiver_drop_bar_value(
        roster_pids, value_by_pid, injured_by_pid, pidx)
    try:
        need_mults, starter_gaps = _waiver_need_context(
            roster_pids, roster_positions, pidx)
    except Exception:
        need_mults, starter_gaps = {}, {}

    # Opportunity inputs: real per-week projections + calendar need,
    # from the one shared construction every selector caller uses.
    weekly_maps = None
    forward_pts: dict = {}
    calendar_need = None
    opp: dict = {}
    if season_i and week:
        opp = selector_opportunity_inputs(
            season=season_i, week=week,
            roster_pids=roster_pids,
            candidate_pids=[c["player_id"] for c in eval_pool],
            positions_by_pid=positions_by_pid,
            players_index=players_index,
            raw_scoring_settings=ctx.get("raw_scoring_settings") or {},
        )
        weekly_maps = opp.get("weekly_maps")
        forward_pts = opp.get("forward_pts_by_pid") or {}
        for c in eval_pool:
            _wp = (opp.get("weekly_pts_by_pid") or {}).get(c["player_id"])
            if _wp:
                c["weekly_pts"] = list(_wp)
                _vals = [v for v in _wp if v is not None]
                if _vals:
                    c["ros_ppg"] = round(sum(_vals) / len(_vals), 2)
        if opp.get("weekly_availability"):
            calendar_need = _calendar_need_from_availability(
                opp["weekly_availability"], roster_positions)

    # Starting-role verdict: one mechanism for both admission paths,
    # judged on current-week projections only (as in Next Steps).
    signals: dict = {}
    if eval_pool and season_i and week:
        try:
            from utils.waiver_role import build_starting_role_signals
            _wk = opp.get("weekly_pts_by_pid") or {}
            _proj: dict[str, float] = {}
            for _pid, _series in _wk.items():
                if isinstance(_series, (list, tuple)) and _series \
                        and _series[0] is not None:
                    _proj[str(_pid)] = float(_series[0])
            if _proj:
                signals = build_starting_role_signals(
                    candidate_pids=[c["player_id"] for c in eval_pool],
                    positions_by_pid=positions_by_pid,
                    proj_by_pid=_proj,
                    roster_pids=roster_pids,
                    roster_positions=roster_positions,
                    role_states=role_states,
                    dropped_ids=set(dropped.keys()),
                    viewer_roster=roster,
                    teams_by_pid=teams_by_pid,
                ) or {}
        except Exception:
            logger.debug("[front-office] starting-role check failed",
                         exc_info=True)
            signals = {}
    if any(c.get("admission_tentative") for c in eval_pool):
        keep_bypass = set(signals.keys())
        eval_pool = [c for c in eval_pool
                     if not c.get("admission_tentative")
                     or c["player_id"] in keep_bypass]

    faab_ctx = _fo_faab_context(ctx, roster)
    try:
        results = rank_team_waiver_suggestions(
            eval_pool,
            owned_ids=rostered,
            roster_pids=roster_pids,
            roster_positions=roster_positions,
            positions_by_pid=positions_by_pid,
            roster_values_by_pid=value_by_pid,
            injured_by_pid=injured_by_pid,
            teams_by_pid=teams_by_pid,
            drop_bars=drop_bars,
            starter_gaps=starter_gaps,
            need_mults=need_mults,
            calendar_need=calendar_need,
            is_redraft=is_redraft,
            is_sf=is_sf,
            n_teams=n_teams,
            breakout_by_pid=waiver_breakout,
            quality_bar_fn=waiver_add_clears_quality_bar,
            direction=direction,
            playoff_pct=playoff_pct,
            weekly_maps=weekly_maps,
            forward_pts_by_pid=forward_pts or None,
            waiver_type=faab_ctx["waiver_type"],
            budget_total=faab_ctx["budget_total"],
            budget_remaining=faab_ctx["budget_remaining"],
            competing_holes=len(holes),
            limit=4,
            require_team=True,
            hard_exclude_serious=True,
            starting_role_by_pid=signals or None,
            score_map=_fo_score_map(ctx, season_i, week),
            locked_starter_pids=_fo_locked_starters(
                ctx, season_i, week, roster, teams_by_pid),
        )
    except Exception:
        logger.debug("[front-office] waiver selector failed", exc_info=True)
        return []

    cand_by_pid = {c["player_id"]: c for c in eval_pool}
    targets: list[dict] = []
    for res in results or []:
        pid = str(res.get("player_id") or res.get("id") or "")
        cand = cand_by_pid.get(pid) or {}
        pos = str(res.get("position") or cand.get("position") or "").upper()
        why = str(res.get("why") or "").strip()
        if not why:
            if float(res.get("starter_gap") or 0) > 0 or pos in holes:
                why = f"Fills your {pos} hole"
            elif pos in (weakest or []):
                why = f"Targets your weakest room at {pos}"
            else:
                why = "Best available free agent"
        target = {
            "id": pid,
            "name": _safe_str(res.get("name") or cand.get("name")),
            "position": pos,
            "team": _safe_str(res.get("team") or cand.get("team") or "FA"),
            "age": res.get("age", cand.get("age")),
            "value": round(safe_float(res.get("value")), 1),
            "pos_rank_label": _safe_str(
                res.get("pos_rank_label") or cand.get("pos_rank_label") or ""),
            "why": why,
            "score": res.get("score"),
            "horizon": res.get("horizon"),
            "claim_guidance": res.get("claim_guidance"),
            "faab": res.get("faab"),
            "outcome": res.get("outcome"),
            "lineup_gain": res.get("lineup_gain"),
            "lineup_gain_4wk": res.get("lineup_gain_4wk"),
            "drop_pid": res.get("drop_pid"),
            "replaces_pid": res.get("replaces_pid"),
            "starter_gap": res.get("starter_gap"),
            "starting_role": bool(res.get("starting_role")),
        }
        for _k in ("adds_count", "trending_adds", "adds_48h"):
            if cand.get(_k) is not None:
                target[_k] = cand[_k]
        targets.append(target)
    return targets


def _streaming_waiver_targets(ctx: dict, roster: dict,
                              roster_rows: list[dict]) -> list[dict]:
    """K/DEF waiver targets from the shared streaming path.

    The skill-position selector never sees K/DEF; the Waivers page
    serves them from utils.waivers.streaming_targets, the same entry
    point used here. A streaming target is added only when the league
    starts the position and the viewer rosters nobody at it (the top
    streaming need), and it is marked no_drop_pair: the K/DEF drop
    logic lives on the Waivers path (projection-ordered drop pool),
    not in the report's value-based pairing."""
    try:
        from utils.waivers import streaming_targets
    except Exception:
        return []
    roster_positions = [str(s or "").upper()
                        for s in (ctx.get("roster_positions") or [])]
    players_index = ctx.get("players_index") or {}
    rostered_pos: set[str] = set()
    for pid in (roster or {}).get("players") or []:
        meta = players_index.get(str(pid)) or {}
        pos = str(meta.get("position") or meta.get("pos") or "").upper()
        if pos:
            rostered_pos.add("DEF" if pos in ("DST", "D/ST") else pos)
    for r in roster_rows or []:
        pos = str(r.get("position") or "").upper()
        if pos:
            rostered_pos.add("DEF" if pos in ("DST", "D/ST") else pos)
    season = ctx.get("current_season") or ctx.get("season")
    try:
        season_i = int(season or 0)
        week_i = int(ctx.get("current_week") or ctx.get("week") or 0)
    except (TypeError, ValueError):
        return []
    if not season_i or not week_i:
        return []
    stream = streaming_targets(ctx, season_i, week_i,
                               players_index=players_index, limit=3) or {}
    out: list[dict] = []
    for pos, key in (("DEF", "defense"), ("K", "kicker")):
        uses = stream.get("uses_def") if pos == "DEF" else stream.get("uses_k")
        if not uses or pos in rostered_pos:
            continue
        rows = stream.get(key) or []
        if not rows:
            continue
        top = rows[0]
        label = "defense" if pos == "DEF" else "kicker"
        matchup = str(top.get("matchup") or "")
        why = f"Fills your {pos} hole: top streaming {label} this week"
        if matchup:
            why += f" ({matchup})"
        out.append({
            "id": str(top.get("player_id") or ""),
            "name": _safe_str(top.get("name")),
            "position": pos,
            "team": _safe_str(top.get("team") or ""),
            "age": None,
            "value": 0.0,
            "pos_rank_label": "",
            "why": why,
            "score": top.get("stream_score"),
            "horizon": None,
            "claim_guidance": "",
            "faab": {},
            "outcome": "add",
            "streaming": True,
            "no_drop_pair": True,
        })
    return out


def _cut_candidates(roster_rows: list[dict],
                    protected_ids=None) -> list[dict]:
    """Standalone cut candidates: the value tail of the skill roster.

    Protected ids never appear: designated keepers (the shared
    league_rules lock the trade paths already honor) and players on
    the roster's reserve list, who are stashes with their own move
    (the IR slot), not drops. When a waiver add carries the shared
    selector's named drop, _drop_add_pairs uses that drop instead of
    this list (see there)."""
    protected = {str(pid) for pid in (protected_ids or ())}
    skill = [r for r in roster_rows
             if r["position"] in ("QB", "RB", "WR", "TE")]
    tail = skill[-3:][::-1] if skill else []
    # Protection applies to the tail itself: a protected player is
    # simply not a cut, never a reason to promote a star into the list.
    return [r for r in tail if str(r.get("id")) not in protected]


# ── Top Moves: deterministic candidates + hard gates ────────────────────────
# Designations that mean a player cannot help a lineup any time soon. A
# player carrying one can never be an "add" in the Top Moves, in any
# format; dynasty may still list him in Waivers as an IR stash only.
_SERIOUS_DESIGNATIONS = ("IR", "PUP", "NFI", "SUSP", "SUS", "OUT", "DOUBTFUL", "NA")


def _is_serious_designation(injury) -> bool:
    return _inj_canonical(str(injury or "")) in _SERIOUS_DESIGNATIONS


def _qb_context(ctx: dict, roster: dict, roster_rows: list[dict]) -> dict:
    """QB room facts that gate every QB suggestion in the report.

    healthy: QBs with no serious designation and no QUESTIONABLE tag.
    add_allowed: 1QB needs zero healthy QBs before a wire QB is a real
    suggestion; superflex needs fewer healthy QBs than its QB slots.
    excess: healthy QBs beyond the keep count (2 in 1QB, 3 in superflex),
    worst first: the shop candidates."""
    try:
        is_sf = bool(_ctx_is_sf(ctx))
    except Exception:
        is_sf = False
    slots = _position_slots(ctx)
    qbs = [r for r in roster_rows if str(r.get("position") or "").upper() == "QB"]
    healthy, questionable = [], []
    for r in qbs:
        canon = _inj_canonical(str(r.get("injury") or ""))
        if canon in _SERIOUS_DESIGNATIONS:
            continue
        if canon == "QUESTIONABLE":
            questionable.append(r)
        else:
            healthy.append(r)
    starter_ids = {str(pid) for pid in (roster or {}).get("starters") or []}
    starter_q = next((r for r in qbs if str(r.get("id")) in starter_ids), None)
    starter_questionable = bool(
        starter_q
        and _inj_canonical(str(starter_q.get("injury") or "")) == "QUESTIONABLE"
    )
    keep = 3 if is_sf else 2
    movable = sorted(healthy + questionable, key=lambda r: safe_float(r.get("value")))
    excess = movable[: max(0, len(movable) - keep)] if len(movable) > keep else []
    if is_sf:
        add_allowed = len(healthy) < max(2, slots.get("QB", 2))
        covered = len(healthy) >= max(2, slots.get("QB", 2))
    else:
        add_allowed = len(healthy) == 0
        covered = len(healthy) >= 1
    return {
        "is_sf": is_sf,
        "total": len(qbs),
        "healthy": len(healthy),
        "questionable": len(questionable),
        "starter_questionable_name": starter_q.get("name") if starter_questionable else "",
        "covered": covered,
        "add_allowed": add_allowed,
        "excess": excess,
    }


def _hole_positions(ctx: dict, roster_rows: list[dict]) -> list[str]:
    """Positions where the viewer cannot field their dedicated starters
    with healthy, starter-caliber players. This (not a weak grade) is
    what 'starter hole' means for the waiver quality bar."""
    slots = _position_slots(ctx)
    holes = []
    for pos in ("QB", "RB", "WR", "TE"):
        bar = _starter_bar(pos)
        n = sum(
            1 for r in roster_rows
            if str(r.get("position") or "").upper() == pos
            and safe_float(r.get("value")) >= bar
            and not _is_serious_designation(r.get("injury"))
        )
        if n < slots.get(pos, 1):
            holes.append(pos)
    return holes


def _qb_needy_team_count(ctx: dict, viewer_roster_id: str,
                         model_value_lookup: dict) -> int:
    """Other teams thinner at QB than the viewer is: fewer healthy
    starter-caliber QBs than their QB slots. Context for shopping an
    excess QB, computed from the same lookup as everything else."""
    slots = _position_slots(ctx)
    inj = _injury_lookup(ctx)
    bar = _starter_bar("QB")
    count = 0
    for r in ctx.get("rosters") or []:
        rid = str(r.get("roster_id") or "")
        if not rid or rid == str(viewer_roster_id):
            continue
        n = 0
        for pid in r.get("players") or []:
            spid = str(pid)
            mv = model_value_lookup.get(spid) or {}
            if str(mv.get("position") or "").upper() != "QB":
                continue
            if safe_float(mv.get("value")) < bar:
                continue
            if _inj_canonical(inj.get(spid) or "") in _SERIOUS_DESIGNATIONS:
                continue
            n += 1
        if n < slots.get("QB", 1):
            count += 1
    return count


def _waiver_bar_filter(waiver_targets: list[dict], roster_rows: list[dict],
                       holes: list[str]) -> list[dict]:
    """Kaedon's drop-bar rule (2026-10-07), now applied to Front Office
    waivers too: an add is suggested only if it beats the worst rostered
    player at the same position by x1.05, or it fills a true hole.
    Dynasty IR stashes are holds, not lineup adds, and are exempt."""
    worst: dict[str, float] = {}
    for r in roster_rows or []:
        pos = str(r.get("position") or "").upper()
        val = safe_float(r.get("value"))
        if pos in ("QB", "RB", "WR", "TE") and val > 0:
            if pos not in worst or val < worst[pos]:
                worst[pos] = val
    hole_set = set(holes or [])
    out = []
    for w in waiver_targets or []:
        if w.get("stash_only") or w.get("outcome") == "stash":
            # A selector-judged stash is a hold, not a lineup add: the
            # shared selector already tied it to this roster (hole,
            # room deficit, handcuff, or weakest-starter value), so
            # the value drop bar does not re-judge it here.
            out.append(w)
            continue
        pos = str(w.get("position") or "").upper()
        if pos in hole_set or pos not in worst:
            out.append(w)
            continue
        if safe_float(w.get("value")) > worst[pos] * 1.05:
            out.append(w)
    return out


def _coverage_hole_weeks(coverage: dict | None, player_id) -> list[int]:
    """Weeks in a gm_brief coverage map where this player is the
    margin at his position: he is startable that week and the
    startable count sits at (or below) the requirement, so removing
    him opens a hole. Pure over the build_coverage output."""
    if not coverage:
        return []
    pid = str(player_id or "")
    if not pid:
        return []
    weeks = []
    for wk in coverage.get("weeks") or []:
        for entry in (wk.get("positions") or {}).values():
            if not isinstance(entry, dict):
                continue
            ids = {str(s.get("id")) for s in (entry.get("startable") or [])
                   if isinstance(s, dict)}
            if pid in ids and int(entry.get("count") or 0) <= int(
                    entry.get("required") or 0):
                try:
                    weeks.append(int(wk.get("week") or 0))
                except (TypeError, ValueError):
                    pass
    return sorted({w for w in weeks if w})


def _build_top_moves(*, trade_targets: list[dict], drop_add_pairs: list[dict],
                     qb: dict, injury_rows: list[dict], roster: dict,
                     ctx: dict, grades: list[dict], holes: list[str],
                     qb_needy_count: int,
                     direction: str | None = None,
                     potential_targets: list[dict] | None = None,
                     extra_moves: list[dict] | None = None,
                     lineup_issues: list[dict] | None = None,
                     trade_deadline_passed: bool = False) -> list[dict]:
    """The report's Top Moves, computed and ranked in code. The model
    never chooses these; it only narrates around them. Every candidate
    has already passed the hard gates (QB coverage, injury, drop pairing)
    before it can be scored here.

    Selection is need-aware (iteration 4): the brief's own grades say
    which room is worst, so a viable legal target AT that position
    leads the board, ahead of the suggestions engine's list order and
    ahead of depth moves at stronger positions. The engine's first
    target used to win unconditionally, so the brief headlined RB
    targets (Breece Hall, Bhayshul Tuten) while its own grades put QB
    last of 12 and the legal Caleb/Love build-around targets sat in
    the potential list the board never read."""
    moves: list[dict] = []
    if lineup_issues:
        # The shared lineup engine's worst problem leads or joins the
        # lead: an empty slot / hurt starter is the same first move
        # Next Steps surfaces for this roster, so the report cannot
        # headline a depth trade over a lineup hole. Scores sit above
        # the trade band (90-115) for empty/injury, at its top for a
        # bye, so a genuinely room-fixing trade can still outrank a
        # bye flag but never an empty slot.
        first_issue = lineup_issues[0]
        _kind = str(first_issue.get("kind") or "")
        _score = {"empty": 135.0, "injury": 130.0, "bye": 112.0}.get(
            _kind, 115.0)
        if _kind == "bye" and str(
                first_issue.get("position") or "").upper() in ("K", "DEF"):
            # A streaming-position bye is a waiver formality, not a
            # headline: it scores below the trade band so any eligible
            # real move outranks it (audit 2026-12-11 follow-up: a
            # kicker bye once headlined the board over real moves).
            _score = 85.0
        _detail = str(first_issue.get("detail") or "")
        if _kind == "empty":
            _line = "Fix your empty starting slot"
        elif _detail:
            _line = _detail
        else:
            _line = "Fix your starting lineup"
        moves.append({
            "type": "Lineup",
            "line": _line,
            "why": "Your starting lineup has a problem this week. "
                   "Fix it before any optional move.",
            "_score": _score,
        })
    # Strength floor (audit 2026-12-11): the "fixes your room" claim,
    # the worst-room bonus, AND the headline preference for a trade at
    # that position exist only when the worst room is actually weak
    # (bottom half of the league, or a starter hole). The raw worst
    # room gets no preference: a room ranked 3 of 10 is a strength,
    # so a trade there wins the headline only on list order.
    fix_worst = _fixable_worst(grades, holes)
    fix_pos = str((fix_worst or {}).get("pos") or "").upper()
    rebuilding = str(direction or "").strip().lower() in _REBUILD_DIRECTIONS
    eligible_trades = []
    if not trade_deadline_passed:
        for cand_t in trade_targets or []:
            cand_get = (cand_t.get("gets") or [{}])[0]
            if _rebuild_age_block(cand_get.get("age"), rebuilding):
                continue
            if _trade_headline_block(cand_t, qb=qb, holes=holes):
                continue
            eligible_trades.append(cand_t)
    top_trade = None
    if fix_pos:
        top_trade = next(
            (t for t in eligible_trades
             if str((t.get("gets") or [{}])[0].get("position") or "").upper()
             == fix_pos),
            None)
    if top_trade is None and eligible_trades:
        top_trade = eligible_trades[0]
    trade_at_worst = bool(
        top_trade and fix_pos
        and str((top_trade.get("gets") or [{}])[0].get("position") or "").upper()
        == fix_pos)
    if top_trade:
        t = top_trade
        get = (t.get("gets") or [{}])[0]
        give_names = ", ".join(
            str(g.get("name") or "") for g in (t.get("gives") or [])
        )
        why_bits = []
        if trade_at_worst and fix_worst:
            why_bits.append(
                f"Fixes your {fix_worst['pos']} room, ranked {fix_worst['rank']} of {fix_worst['of']}."
            )
        if t.get("why_they_say_yes"):
            why_bits.append(str(t["why_they_say_yes"]))
        if t.get("acceptance_label"):
            why_bits.append(f"{t['acceptance_label']}.")
        score = 90.0 + safe_float(t.get("fairness")) * 10.0
        try:
            score += float(t.get("acceptance_rate") or 0) / 20.0
        except (TypeError, ValueError):
            pass
        if trade_at_worst:
            # The worst room's fix outranks every depth move below.
            score += 25.0
        moves.append({
            "type": "Trade",
            "line": f"Trade for {get.get('name')} ({get.get('position')})",
            "why": (f"You give {give_names}. " if give_names else "") + " ".join(why_bits),
            "_score": score,
        })
    if fix_pos and not trade_at_worst and not trade_deadline_passed:
        # No priced package addresses the weakest room, but a legal
        # build-around target there still leads the board: the need
        # is the brief's headline, not an honorable mention under an
        # RB depth move. Potential targets are pre-gated (keeper
        # legality + partner viability run in their builder). The
        # claim only exists when the room is genuinely weak (the
        # strength floor above), and the score is attainability-based:
        # a Realistic target takes the same +25 worst-room bonus a
        # priced worst-room trade gets, so the build-around name for
        # the weakest room still leads depth moves elsewhere (the
        # iteration-4 design); a Reach target gets no bonus and lands
        # in the low 80s, so an unpriced Reach name can never outrank
        # a priced eligible deal (which scores at least 90).
        pot = next(
            (p for p in (potential_targets or [])
             if str(p.get("position") or "").upper() == fix_pos
             and not _rebuild_age_block(p.get("age"), rebuilding)
             and not (fix_pos == "QB" and qb and qb.get("covered")
                      and not qb.get("add_allowed"))),
            None)
        if pot is not None and fix_worst:
            why_bits = [
                f"Fixes your {fix_pos} room, ranked {fix_worst['rank']} "
                f"of {fix_worst['of']}."
            ]
            if pot.get("partner"):
                why_bits.append(f"He is on {pot['partner']}.")
            if str(pot.get("attainability") or "") == "Reach":
                why_bits.append(
                    "His owner has no surplus there, so expect to pay up.")
            _gap = safe_float(pot.get("gap_pct"))
            if str(pot.get("attainability") or "") == "Reach":
                _pot_score = 78.0 + min(5.0, _gap / 20.0)
            else:
                _pot_score = 88.0 + min(10.0, _gap / 10.0) + 25.0
            moves.append({
                "type": "Trade",
                "line": f"Trade for {pot.get('name')} ({fix_pos})",
                "why": " ".join(why_bits),
                "_score": _pot_score,
            })
    top_pair = None
    for cand_p in drop_add_pairs or []:
        cand_add = cand_p.get("add") or {}
        if _rebuild_age_block(cand_add.get("age"), rebuilding):
            continue
        # Headline eligibility (audit 2026-12-11): a pair earns the
        # headline with a value win over its drop or as a true hole
        # fill, never with neither.
        cand_drop = cand_p.get("drop") or {}
        if not (safe_float(cand_add.get("value")) > safe_float(cand_drop.get("value"))
                or str(cand_add.get("position") or "").upper() in (holes or [])):
            continue
        top_pair = cand_p
        break
    if top_pair:
        p = top_pair
        drop, add = p.get("drop") or {}, p.get("add") or {}
        delta = safe_float(add.get("value")) - safe_float(drop.get("value"))
        if delta > 0:
            why_bits = [
                f"{add.get('name')} beats {drop.get('name')} on value "
                f"({safe_float(add.get('value')):g} vs {safe_float(drop.get('value')):g})."
            ]
            if str(add.get("position") or "").upper() in holes:
                why_bits.append(f"Fills your {add.get('position')} hole.")
        else:
            # Hole fill without a value win: say exactly that, never
            # a value-win claim the numbers contradict.
            why_bits = [
                f"{add.get('name')} fills your {add.get('position')} hole: "
                f"you cannot field your {add.get('position')} starters with "
                "healthy, starter-caliber players."
            ]
        moves.append({
            "type": "Waiver",
            "line": f"Drop {drop.get('name')}, add {add.get('name')}",
            "why": " ".join(why_bits),
            "_score": 80.0 + min(15.0, max(0.0, delta) / 25.0),
        })
    excess = (qb or {}).get("excess") or []
    if excess:
        # Coverage horizon (iteration 2, item 3): "excess" is a
        # current-week read. A QB can be excess today and still be the
        # ONLY startable cover at QB for a future week inside the
        # horizon — the report's top move was "Shop Joe Milton III"
        # in the exact week Milton was the team's Week 11 QB cover
        # (Lock and Sanders both bye 11). Prefer an excess QB who is
        # load-bearing in no horizon week; when every excess QB is
        # load-bearing, the move stays but its why names the hole it
        # opens, with the first such week.
        _coverage = None
        _rid = str((roster or {}).get("roster_id") or "")
        if _rid:
            try:
                from dashboard_services.gm_brief import build_coverage
                _coverage, _roles = build_coverage(ctx, _rid)
            except Exception:
                _coverage = None
        q = None
        _cover_weeks: list = []
        for _cand in excess:
            _wks = _coverage_hole_weeks(_coverage, _cand.get("id"))
            if not _wks:
                q, _cover_weeks = _cand, []
                break
            if q is None:
                q, _cover_weeks = _cand, _wks
        if q is None:
            q = excess[0]
        fmt = "superflex" if qb.get("is_sf") else "1QB"
        why_bits = [
            f"You roster {qb.get('total')} QBs in a {fmt} league. "
            f"{q.get('name')} has no path to your lineup."
        ]
        if qb_needy_count:
            why_bits.append(
                f"{qb_needy_count} team{'s' if qb_needy_count != 1 else ''} in this "
                "league are thinner at QB than you."
            )
        if _cover_weeks:
            why_bits.append(
                f"Coverage cost: he is your only startable QB cover in "
                f"Week {_cover_weeks[0]}, so shopping him opens that hole."
            )
        moves.append({
            "type": "Trade",
            "line": f"Shop {q.get('name')}",
            "why": " ".join(why_bits),
            "_score": 70.0,
        })
    # Pre-scored moves computed elsewhere (the playoff-window checklist
    # in _playoff_checklist_items) join the same ranking and the same
    # top-3 cut as every other candidate; they get no special placement.
    for _em in extra_moves or []:
        if isinstance(_em, dict) and _em.get("line"):
            moves.append({
                "type": _em.get("type") or "Roster",
                "line": _em["line"],
                "why": _em.get("why") or "",
                "_score": safe_float(_em.get("_score")) or 50.0,
            })
    rp = [str(p or "").upper() for p in (ctx.get("roster_positions") or [])]
    if "IR" in rp:
        reserve_ids = {str(pid) for pid in (roster or {}).get("reserve") or []}
        for r in injury_rows or []:
            canon = _inj_canonical(str(r.get("injury") or ""))
            if canon in ("IR", "PUP", "NFI", "OUT") and str(r.get("id")) not in reserve_ids:
                moves.append({
                    "type": "Roster",
                    "line": f"Move {r.get('name')} to the IR slot",
                    "why": "Frees a bench spot without dropping anyone. "
                           f"{r.get('name')} stays stashed while out.",
                    "_score": 60.0,
                })
                break
    moves.sort(key=lambda m: -m["_score"])
    out = []
    seen = set()
    for m in moves:
        if m["line"] in seen:
            continue
        seen.add(m["line"])
        out.append({"type": m["type"], "line": m["line"], "why": m["why"]})
        if len(out) >= 3:
            break
    return out


_REBUILD_DIRECTIONS = ("rebuild", "retool")
_REBUILD_AGE_CAP = 30.0


def _rebuild_age_block(age, rebuilding: bool) -> bool:
    """A rebuilding / retooling team is never told to acquire a 30+
    veteran (Kaedon, 2026-10-23: "if I am rebuilding, I shouldnt be
    told to go get a 30+ yr old TE"). Unknown age never blocks."""
    if not rebuilding or age in (None, ""):
        return False
    try:
        return float(age) >= _REBUILD_AGE_CAP
    except (TypeError, ValueError):
        return False


def _add_starts_this_week(ctx: dict, roster: dict, add_id: str,
                          add_pos: str):
    """Whether a waiver add actually cracks the viewer's starting
    lineup THIS week, judged on the same projection comparison the
    Lineup Lab uses (iteration 5): the role-state week projection map
    for the league's current week, run through the shared optimal-
    lineup solver. The decision board used to call every paired add
    "startable this week" off a model-value threshold, so Spencer
    Rattler (14.73) was pitched as starting over J.J. McCarthy (16.46)
    and Joe Milton (17.21) while the site's own Lab started both.

    Returns True/False when a projection comparison exists. Returns
    None when the league carries no projection map at all for the
    week (no Lab comparison exists to contradict or confirm), and
    the caller keeps its legacy value-threshold language there; a
    candidate the map cannot rate is False, never a claim.
    """
    try:
        add_id = str(add_id or "")
        if not add_id:
            return False
        from utils.role_state import _week_projections as _rs_week_proj
        week = int(ctx.get("current_week") or ctx.get("week") or 0)
        projections = _rs_week_proj(ctx, week) or {}
        if not projections:
            return None
        cand_pts = projections.get(add_id)
        if cand_pts is None or float(cand_pts) <= 0:
            return False
        from utils.waivers import optimal_starters_and_points
        players_index = ctx.get("players_index") or ctx.get("players") or {}
        roster_pids = [str(p) for p in (roster.get("players") or [])
                       if str(p) not in ("", "0")]
        if not roster_pids:
            return False

        def _pos_of(pid):
            meta = players_index.get(str(pid)) or {}
            return str(meta.get("pos") or meta.get("position") or "").upper()

        positions = {pid: _pos_of(pid) for pid in roster_pids}
        positions[add_id] = str(add_pos or "").upper()
        pts_map = {pid: float(projections.get(pid) or 0.0)
                   for pid in roster_pids}
        pts_map[add_id] = float(cand_pts)
        _starters, _pts = optimal_starters_and_points(
            pts_map, positions, ctx.get("roster_positions") or [],
            roster_pids + [add_id])
        return add_id in set(_starters or set())
    except Exception:
        return False


def _build_decision_moves(*, trade_targets: list[dict],
                          potential_targets: list[dict],
                          drop_add_pairs: list[dict],
                          waiver_targets: list[dict],
                          cut_candidates: list[dict],
                          injury_rows: list[dict], roster: dict,
                          roster_rows: list[dict], ctx: dict,
                          grades: list[dict], holes: list[str],
                          direction: str | None = None,
                          lineup_issues: list[dict] | None = None,
                          qb: dict | None = None,
                          trade_deadline_passed: bool = False) -> list[dict]:
    """The modal's decision board (v3, approved 2026-10-23): moves in
    deadline sequence, not score order, because some moves unlock the
    next one. IR first (frees the spot), then the waiver add that uses
    it, then the trade, then the lineup fix for Sunday. Every move is
    assembled from the same gated candidates as Top Moves; the model
    never chooses these either. Each move carries the ids / indices its
    in-place evidence renders from, plus a deterministic After line
    describing the post-move state from data the report already has."""
    moves: list[dict] = []
    # Strength floor (audit 2026-12-11): "fixes your room" and
    # "your worst room" language only for a genuinely weak room
    # (bottom half, or a starter hole) -- the raw worst room is a
    # strength whenever every room ranks in the top half.
    fix_worst = _fixable_worst(grades, holes)
    rebuilding = str(direction or "").strip().lower() in _REBUILD_DIRECTIONS

    # 1. IR move: a seriously-hurt player not already on reserve, when
    # the league has an IR slot. Same gate as Top Moves.
    ir_move: dict | None = None
    rp = [str(p or "").upper() for p in (ctx.get("roster_positions") or [])]
    if "IR" in rp:
        reserve_ids = {str(pid) for pid in (roster or {}).get("reserve") or []}
        for r in injury_rows or []:
            canon = _inj_canonical(str(r.get("injury") or ""))
            if canon in ("IR", "PUP", "NFI", "OUT") and str(r.get("id")) not in reserve_ids:
                if r.get("return_label") and r.get("body"):
                    lead = f"{r.get('name')} is {r['return_label']} ({r['body']}). "
                elif r.get("return_label"):
                    lead = f"{r.get('name')} is {r['return_label']}. "
                elif r.get("body"):
                    lead = f"{r.get('name')} is out ({r['body']}). "
                else:
                    lead = ""
                why = lead + "The IR slot holds him without costing you a bench spot."
                ir_move = {
                    "kind": "ir", "type": "Roster", "timing": "Do now",
                    "line": f"Move {r.get('name')} to the IR slot",
                    "why": why,
                    "after": "One open bench spot, nobody dropped.",
                    "dep": None, "injury_id": str(r.get("id") or ""),
                }
                break
    if ir_move:
        moves.append(ir_move)

    # 2. Waiver move: the top drop/add pair. The pair's add snapshot is
    # thin (name/position/value), so enrich it from the full waiver row.
    # Hard gate, held here as well as upstream: an IR stash is a hold,
    # never an immediate add, so a stash-only target can never become a
    # board move or be paired with a drop (the Pierce bug, 2026-10-23:
    # pairs were empty precisely because the only target was a stash,
    # and an unfiltered fallback resurrected him as Move 1).
    stash_names = {
        str(w.get("name")) for w in waiver_targets or [] if w.get("stash_only")
    }
    pair = None
    for cand in drop_add_pairs or []:
        cand_add = cand.get("add") or {}
        if str(cand_add.get("name")) in stash_names:
            continue
        cand_full = next(
            (w for w in waiver_targets or []
             if str(w.get("name")) == str(cand_add.get("name"))),
            {},
        )
        if cand_full.get("outcome") == "stash":
            continue
        if _rebuild_age_block(
            cand_full.get("age", cand_add.get("age")), rebuilding,
        ):
            continue
        # Headline eligibility (audit 2026-12-11): a pair headlines
        # with a value win over its drop or as a true hole fill,
        # never with neither.
        cand_drop = cand.get("drop") or {}
        if not (safe_float(cand_add.get("value")) > safe_float(cand_drop.get("value"))
                or str(cand_add.get("position") or "").upper() in (holes or [])):
            continue
        pair = cand
        break
    if pair:
        p_add, p_drop = pair.get("add") or {}, pair.get("drop") or {}
        full_add = next(
            (w for w in waiver_targets or []
             if str(w.get("name")) == str(p_add.get("name"))),
            {},
        )
        full_drop = next(
            (c for c in cut_candidates or []
             if str(c.get("name")) == str(p_drop.get("name"))),
            {},
        )
        add = {
            "id": str(full_add.get("id") or ""), "name": p_add.get("name"),
            "position": p_add.get("position"), "team": full_add.get("team") or "",
            "value": p_add.get("value"),
            "pos_rank_label": full_add.get("pos_rank_label") or "",
            "injury": full_add.get("injury") or "",
            "claim_guidance": p_add.get("claim_guidance") or full_add.get("claim_guidance") or "",
            "stash_only": bool(full_add.get("stash_only")),
        }
        drop = {
            "id": str(full_drop.get("id") or ""), "name": p_drop.get("name"),
            "position": p_drop.get("position"), "value": p_drop.get("value"),
        }
        pos = str(add.get("position") or "").upper()
        # Starter language is earned by the projection comparison,
        # not by a value threshold (iteration 5): an add who trails
        # the current starters at his position is insurance, and the
        # board says so instead of claiming he starts. Only when the
        # league carries no projection map at all does the legacy
        # value threshold speak (there is no Lab comparison to
        # contradict it there).
        _starts = _add_starts_this_week(
            ctx, roster, str(add.get("id") or ""), pos)
        if _starts is None:
            starts_now = safe_float(add.get("value")) >= STARTER_THRESHOLD.get(pos, 350)
        else:
            starts_now = _starts
        # Value-win claim only when the numbers carry it (audit
        # 2026-12-11): a hole fill whose add is worth less than the
        # drop is pitched as a hole fill, never as a value win.
        _value_win = safe_float(add.get("value")) > safe_float(drop.get("value"))
        if _value_win:
            _claim = (
                f"{add.get('name')} beats {drop.get('name')} on value "
                f"({safe_float(add.get('value')):g} vs {safe_float(drop.get('value')):g})"
            )
        else:
            _claim = (
                f"{add.get('name')} fills your {pos} hole (you cannot field "
                f"your {pos} starters with healthy, starter-caliber players)"
            )
        if starts_now:
            why_bits = [
                f"{_claim} and projects to start this week."
                if _value_win else f"{_claim} He projects to start this week."
            ]
        else:
            why_bits = [
                f"{_claim}. He is insurance at {pos} this week: your current "
                "starters still project ahead of him."
            ]
        if fix_worst and pos == fix_worst.get("pos"):
            why_bits.append(
                f"Your {pos} room ranks {fix_worst['rank']} of {fix_worst['of']}, your worst room."
            )
        elif pos in (holes or []) and _value_win:
            why_bits.append(f"Fills your {pos} hole.")
        before = sum(
            1 for r in roster_rows or []
            if str(r.get("position") or "").upper() == pos and r.get("role") == "Starter"
        )
        after_n = before + (1 if starts_now else 0)
        if starts_now and before:
            after = f"{after_n} startable {pos}s, up from {before}."
        elif starts_now:
            after = f"{add.get('name')} gives you a startable {pos}."
        else:
            after = f"{add.get('name')} joins your {pos} room as insurance and depth."
        if ir_move:
            after += (
                f" No drop needed with Move {len(moves)} done. "
                f"Without it, drop {drop.get('name')}."
            )
        else:
            after += f" You drop {drop.get('name')}."
        moves.append({
            "kind": "waiver", "type": "Waiver", "timing": "Before waivers",
            "line": f"Add {add.get('name')}",
            "why": " ".join(why_bits), "after": after, "dep": None,
            "add": add, "drop": drop,
        })
    elif waiver_targets:
        # Fallback gates (audit 2026-12-11): stash outcomes are holds,
        # never immediate adds, on this path too; and a no_drop_pair
        # target (streaming K/DEF) becomes an add-only move — the
        # streaming builder deliberately never names a skill-player
        # drop for it, so the board must not invent one either.
        w = next(
            (cand_w for cand_w in waiver_targets
             if not cand_w.get("stash_only")
             and cand_w.get("outcome") != "stash"
             and not _rebuild_age_block(cand_w.get("age"), rebuilding)),
            None,
        )
        _no_drop_pair = bool(w and w.get("no_drop_pair"))
        drop = {} if _no_drop_pair else (cut_candidates or [{}])[0]
        if w is not None:
            moves.append({
            "kind": "waiver", "type": "Waiver", "timing": "Before waivers",
            "line": f"Add {w.get('name')}",
            "why": (
                f"Top available {w.get('position')} on waivers"
                + (f", {w.get('pos_rank_label')}" if w.get("pos_rank_label") else "")
                + "."
            ),
            "after": (
                "No drop is named for a streaming add: the drop is "
                "decided on the Waivers path."
                if _no_drop_pair else
                f"You drop {drop.get('name')}." if drop.get("name") else ""
            ),
            "dep": None,
            "add": {
                "id": str(w.get("id") or ""), "name": w.get("name"),
                "position": w.get("position"), "team": w.get("team") or "",
                "value": w.get("value"),
                "pos_rank_label": w.get("pos_rank_label") or "",
                "injury": w.get("injury") or "",
                "claim_guidance": w.get("claim_guidance") or "",
                "stash_only": bool(w.get("stash_only")),
            },
            "drop": {
                "id": str(drop.get("id") or ""), "name": drop.get("name"),
                "position": drop.get("position"), "value": drop.get("value"),
            } if drop.get("name") else None,
        })

    # 3. Trade move: the top priced deal, or the top potential target
    # when the engine priced nothing. When rebuilding, deals whose
    # headline get is a 30+ veteran are skipped for the next deal
    # that fits the timeline. Headline gates (audit 2026-12-11): a
    # Long shot, a partner-vetoed deal, a deal whose headline get
    # cannot play, or a QB deal into a covered QB room is skipped
    # for the next eligible deal, as headline and as Plan B alike;
    # after the trade deadline there is no trade move at all.
    trade_idx = None
    plan_b_idx = None
    if not trade_deadline_passed:
        for i, cand_t in enumerate(trade_targets or []):
            cand_get = (cand_t.get("gets") or [{}])[0]
            if _rebuild_age_block(cand_get.get("age"), rebuilding):
                continue
            if _trade_headline_block(cand_t, qb=qb, holes=holes):
                continue
            if trade_idx is None:
                trade_idx = i
            else:
                plan_b_idx = i
                break
    if trade_idx is not None:
        t = trade_targets[trade_idx]
        get = (t.get("gets") or [{}])[0]
        give_names = " + ".join(
            str(g.get("name") or "") for g in (t.get("gives") or [])
        )
        why_bits = []
        if t.get("fairness_label") and t.get("acceptance_label"):
            why_bits.append(f"{t['fairness_label']}. {t['acceptance_label']}.")
        if fix_worst and str(get.get("position") or "").upper() == fix_worst.get("pos"):
            why_bits.append(
                f"Fixes your {fix_worst['pos']} room, ranked {fix_worst['rank']} of {fix_worst['of']}."
            )
        if t.get("why_they_say_yes"):
            why_bits.append(str(t["why_they_say_yes"]))
        after = ""
        if t.get("depth_warnings"):
            after = str(t["depth_warnings"][0])
        elif t.get("depth_checked"):
            after = "No new hole created after the trade."
        moves.append({
            "kind": "trade", "type": "Trade", "timing": "This week",
            "line": f"Offer {give_names} for {get.get('name')}" if give_names
                    else f"Trade for {get.get('name')}",
            "why": " ".join(why_bits), "after": after, "dep": None,
            "target_index": trade_idx,
            "plan_b_index": plan_b_idx,
        })
    elif potential_targets and not trade_deadline_passed:
        pot_idx = [
            i for i, cand_p in enumerate(potential_targets)
            if not _rebuild_age_block(cand_p.get("age"), rebuilding)
        ][:2]
        # Each potential target is its own move: bundling a second
        # target inside the first target's evidence made it read as
        # part of that deal (Kaedon, 2026-11-05: Javonte Williams
        # inside Target Bhayshul Tuten).
        for n_pot, idx in enumerate(pot_idx):
            p = potential_targets[idx]
            gap = int(p.get("gap_pct") or 0)
            lead = (
                "Top gettable target at a position you need."
                if n_pot == 0
                else "Another gettable target at a position you need."
            )
            why_bits = [lead]
            if gap:
                why_bits.append(f"Your surplus package reaches about {gap}% of his value.")
            moves.append({
                "kind": "potential", "type": "Trade", "timing": "This week",
                "line": f"Target {p.get('name')} ({p.get('position')})",
                "why": " ".join(why_bits), "after": "", "dep": None,
                "potential_indices": [idx],
            })

    # 4. Lineup move: a lineup starter who cannot play (OUT or worse)
    # with a healthy same-position bench player to step in. Questionable
    # starters are game-time calls and live in Hold / Watch instead.
    starter_ids = {str(pid) for pid in (roster or {}).get("starters") or []}
    if starter_ids:
        bench = [r for r in roster_rows or [] if str(r.get("id")) not in starter_ids]
        for r in injury_rows or []:
            if str(r.get("id")) not in starter_ids:
                continue
            canon = _inj_canonical(str(r.get("injury") or ""))
            if canon not in ("OUT", "DOUBTFUL", "IR", "PUP", "NFI"):
                continue
            pos = str(r.get("position") or "").upper()
            fills = [
                b for b in bench
                if str(b.get("position") or "").upper() == pos
                and not _is_serious_designation(b.get("injury"))
                and _inj_canonical(str(b.get("injury") or "")) != "QUESTIONABLE"
            ]
            if not fills:
                continue
            fill = _fill_pick(fills, ctx=ctx)
            bits = [b for b in (r.get("body"), r.get("return_label")) if b]
            why = (
                f"{r.get('name')} is {canon}"
                + (f" ({', '.join(bits)})" if bits else "")
                + f". {fill.get('name')} is already on your bench and is the fill-in."
            )
            others = [
                o for o in injury_rows or []
                if str(o.get("id")) in starter_ids
                and str(o.get("id")) != str(r.get("id"))
                and _inj_canonical(str(o.get("injury") or "")) == "QUESTIONABLE"
            ]
            after = "No zero in the lineup."
            if others:
                names = " or ".join(str(o.get("name")) for o in others[:2])
                verb = "is" if len(others) == 1 else "are"
                after += f" Nothing else changes unless {names} {verb} ruled out."
            moves.append({
                "kind": "lineup", "type": "Lineup", "timing": "Before Sunday",
                "line": f"Bench {r.get('name')}, start {fill.get('name')}",
                "why": why, "after": after, "dep": None,
                "injury_id": str(r.get("id") or ""),
                "detail_injury_ids": [str(r.get("id") or "")]
                + [str(o.get("id") or "") for o in others[:2]],
            })
            break

    # 5. Lineup move from the shared engine, when the injury-based
    # section above produced none: an empty slot or a bye starter is
    # a lineup problem too, and Next Steps already flags it, so the
    # board carries it instead of reading all-clear.
    if lineup_issues and not any(m.get("kind") == "lineup" for m in moves):
        first_issue = lineup_issues[0]
        _kind = str(first_issue.get("kind") or "")
        _detail = str(first_issue.get("detail") or "")
        if _kind == "empty":
            _line = "Fill your empty starting slot"
        elif _detail:
            _line = _detail
        else:
            _line = "Fix your starting lineup"
        moves.append({
            "kind": "lineup", "type": "Lineup", "timing": "Before Sunday",
            "line": _line,
            "why": _detail or "Your starting lineup has a problem this week.",
            "after": "No zero in the lineup." if _kind != "bye" else "",
            "dep": None,
            "injury_id": str(first_issue.get("player_id") or ""),
        })

    # Dependency tags name the actual board positions, so they are only
    # assigned once the sequence is final.
    for i, m in enumerate(moves, start=1):
        m["rank"] = i
    if ir_move is not None:
        for m in moves:
            if m["kind"] == "waiver":
                ir_move["dep"] = f"Unlocks Move {m['rank']}"
                m["dep"] = f"Needs Move {ir_move['rank']}"
    return moves


def _qb_note(qb: dict) -> dict | None:
    """The explicit QB line under Top Moves. When the room is covered it
    says so (and why no QB add appears); when there is a genuine hole it
    says that instead, so silence is never ambiguous."""
    if not qb or not qb.get("total"):
        return None
    healthy = qb.get("healthy") or 0
    if qb.get("starter_questionable_name") and qb.get("covered"):
        return {
            "covered": True,
            "lead": "QB: covered, no move.",
            "text": (
                f"{qb['starter_questionable_name']} is QUESTIONABLE, a game-time call. "
                f"You hold {healthy} healthy QB{'s' if healthy != 1 else ''} behind him, "
                "so no QB add is suggested. A QB on IR cannot play and is never an add here."
            ),
        }
    if qb.get("add_allowed"):
        return {
            "covered": False,
            "lead": "QB: real hole.",
            "text": "You have no healthy QB available to start. QB is a genuine need this week.",
        }
    return None


def _ai_top_move_ok(top_move: str, data: dict) -> bool:
    """Deterministic post-check on the model's free-text top move. The
    prompt already bars injured adds and covered-QB adds; this enforces
    it in code so a bad sentence can never reach the card or report."""
    if not top_move:
        return False
    low = f" {top_move.lower()} "
    qb = data.get("qb_context") or {}
    if qb and not qb.get("add_allowed"):
        if " add " in low and (" qb" in low or "quarterback" in low):
            return False
    for w in data.get("waiver_targets") or []:
        if w.get("stash_only") and str(w.get("name") or "").lower() in low and "add" in low:
            return False
    return True


_GM_CUT_VERBS = ("cut", "cuts", "cutting", "drop", "drops", "dropping",
                 "release", "releases", "waive", "waives")
_GM_CUT_SUPERLATIVE = re.compile(
    r"\b(cleanest|best|easiest|obvious)\s+(cuts?|drops?)\b", re.IGNORECASE)


def _validate_gm_alert(alert, data: dict) -> str:
    """Deterministic validation of the model's GM alert (audit
    2026-12-11). The alert is free text rendered as the board's
    ALERT strip, and the model used to upgrade the payload's cut
    candidates into an unqualified 'cleanest cuts' superlative.
    Rules, per sentence:

    - A sentence asserting a cut/drop superlative (cleanest/best/
      easiest/obvious cut) is dropped: the deterministic data
      carries no such ranking.
    - A sentence recommending a cut/drop of a NAMED player is kept
      only when that player is in this report's approved cut list
      (cut_candidates, which already includes the playoff
      checklist's cut rows, plus the checklist items' drop names).
    - Everything else (injury, deadline, and other payload-fact
      sentences) is kept as written.

    Returns the surviving sentences joined, possibly ''."""
    text = str(alert or "").strip()
    if not text:
        return ""
    approved: set[str] = set()
    for c in data.get("cut_candidates") or []:
        name = str(c.get("name") or "").strip().lower()
        if name:
            approved.add(name)
    for item in data.get("playoff_checklist") or []:
        name = str(item.get("drop_name") or "").strip().lower()
        if name:
            approved.add(name)
    roster_names: set[str] = set()
    for r in data.get("roster_rows") or []:
        name = str(r.get("name") or "").strip().lower()
        if name:
            roster_names.add(name)
    roster_names |= approved
    sentences = [s.strip() for s in
                 re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    kept: list[str] = []
    for sentence in sentences:
        if _GM_CUT_SUPERLATIVE.search(sentence):
            continue
        low = sentence.lower()
        named = [n for n in roster_names if n and n in low]
        has_cut_verb = any(
            re.search(rf"\b{v}\b", low) for v in _GM_CUT_VERBS)
        if named and has_cut_verb:
            if all(n in approved for n in named):
                kept.append(sentence)
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def _trade_deadline_info(ctx: dict) -> dict | None:
    """Real trade-deadline countdown from league settings.

    Sleeper keeps ``trade_deadline`` (week number) on league.settings; ESPN
    maps tradeSettings.deadlineDate onto ``trade_deadline_ts``. Returns
    {"deadline_week", "weeks_remaining"} or None when unknown/passed.
    """
    settings: dict = {}
    try:
        settings.update(ctx.get("league_settings") or {})
        settings.update((ctx.get("league") or {}).get("settings") or {})
    except Exception:
        return None
    try:
        current_week = int(ctx.get("current_week") or ctx.get("week") or 0)
    except (TypeError, ValueError):
        return None
    try:
        deadline = int(settings.get("trade_deadline") or 0)
    except (TypeError, ValueError):
        deadline = 0
    if 0 < deadline < 30:
        if current_week > deadline:
            return None  # deadline passed; the window is closed
        return {"deadline_week": deadline, "weeks_remaining": deadline - current_week}
    try:
        deadline_ts = int(settings.get("trade_deadline_ts") or 0)
    except (TypeError, ValueError):
        deadline_ts = 0
    if deadline_ts > 0:
        import time as _time

        remaining = deadline_ts - _time.time()
        if remaining < 0:
            return None
        weeks = int(remaining // (7 * 86400))
        return {
            "deadline_week": max(1, current_week + weeks),
            "weeks_remaining": weeks,
        }
    return None


def _trade_deadline_passed(ctx: dict) -> bool:
    """True only when a deadline is actually set AND already passed.

    _trade_deadline_info returns None for both 'passed' and 'no
    deadline set', so the gate needs its own read of the same
    settings (audit 2026-12-11): no deadline on file is never a
    passed deadline."""
    settings: dict = {}
    try:
        settings.update(ctx.get("league_settings") or {})
        settings.update((ctx.get("league") or {}).get("settings") or {})
    except Exception:
        return False
    try:
        current_week = int(ctx.get("current_week") or ctx.get("week") or 0)
    except (TypeError, ValueError):
        return False
    try:
        deadline = int(settings.get("trade_deadline") or 0)
    except (TypeError, ValueError):
        deadline = 0
    if 0 < deadline < 30:
        return current_week > deadline
    try:
        deadline_ts = int(settings.get("trade_deadline_ts") or 0)
    except (TypeError, ValueError):
        deadline_ts = 0
    if deadline_ts > 0:
        import time as _time

        return deadline_ts - _time.time() < 0
    return False


def _urgent_needs(ctx: dict, roster: dict, roster_rows: list[dict],
                  week: int | None) -> list[dict]:
    """Starters who won't be available soon: serious injury, a QUESTIONABLE
    tag (game-time call), or a bye in the next two weeks. Bench players with
    serious injuries are included too, since "move to IR" is the action.
    These holes jump the queue for trade/waiver priority."""
    try:
        from utils.lineup_issues import SERIOUS_INJURY_STATUSES
    except Exception:
        SERIOUS_INJURY_STATUSES = set()
    bye_by_team: dict[str, int] = {}
    try:
        from utils.utils import path_teams_index, read_json_cached

        teams = read_json_cached(path_teams_index()) or {}
        for abv, meta in teams.items():
            if not isinstance(meta, dict) or meta.get("byeWeek") is None:
                continue
            try:
                bye_by_team[str(abv).strip().upper()] = int(meta["byeWeek"])
            except (TypeError, ValueError):
                continue
    except Exception:
        logger.debug("[front-office] bye lookup failed", exc_info=True)
    rows_by_id = {str(r.get("id")): r for r in roster_rows}
    urgent: list[dict] = []
    starter_ids = {str(pid) for pid in roster.get("starters") or []}

    def _injury_entry(row: dict, on_bench: bool) -> dict | None:
        injury = str(row.get("injury") or "").strip().upper()
        if not injury:
            return None
        canon = _inj_canonical(injury)
        # Non-injury statuses (e.g. a healthy game-day "Inactive") never
        # count as injuries.
        if not _inj_is_reportable(canon):
            return None
        if canon in SERIOUS_INJURY_STATUSES:
            detail = f"{row.get('name')} is {injury}"
            if on_bench:
                detail = f"{row.get('name')} ({row.get('position')}, bench) is {injury}"
            return {
                "position": row.get("position"),
                "player": row.get("name"),
                "reason": "injury",
                "detail": detail,
            }
        if canon == "QUESTIONABLE" and not on_bench:
            return {
                "position": row.get("position"),
                "player": row.get("name"),
                "reason": "injury",
                "detail": f"{row.get('name')} is QUESTIONABLE, game-time call",
            }
        return None

    for pid in roster.get("starters") or []:
        row = rows_by_id.get(str(pid))
        if not row:
            continue
        entry = _injury_entry(row, on_bench=False)
        if entry:
            urgent.append(entry)
            continue
        # The player's own bye week is authoritative when his record
        # carries one. The teams index is a static file that can lag
        # or disagree with the feed (it priced SF's bye at 14 while
        # the feed had McCaffrey's nflByeWeek at 8, inventing a Week
        # 14 bye for the RB1 in the last regular-season week). The
        # index is only a fallback for a player whose record carries
        # no bye data at all; when neither source has one, no bye is
        # claimed, never a fabricated one.
        bye = row.get("bye_week")
        if not bye:
            bye = bye_by_team.get(str(row.get("team") or "").strip().upper())
        if bye and week and bye in (week + 1, week + 2):
            urgent.append({
                "position": row.get("position"),
                "player": row.get("name"),
                "reason": "bye",
                "detail": f"{row.get('name')} on bye week {bye}",
            })
    for pid in roster.get("players") or []:
        if str(pid) in starter_ids:
            continue
        row = rows_by_id.get(str(pid))
        if not row:
            continue
        entry = _injury_entry(row, on_bench=True)
        if entry:
            urgent.append(entry)
    return urgent


def _lineup_issues(ctx: dict, roster: dict, roster_rows: list[dict],
                   week) -> list[dict]:
    """Lineup problems from the shared engine, in the engine's order.

    Alignment (2026-12-10): the report used to run only its own
    injury/bye scan (_urgent_needs), so it could headline a waiver or
    trade move while Next Steps headlined an empty slot or a hurt
    starter for the same roster. Next Steps' lineup actions are built
    on utils.lineup_issues.find_lineup_issues; the report now runs
    that same function over its own starters (the utils-level engine
    directly, never app.py's builders) and carries its verdicts, in
    its severity order (empty slots, then injuries, then byes), into
    urgent needs and top moves."""
    try:
        from utils.lineup_issues import find_lineup_issues
    except Exception:
        return []
    starters = [str(pid) for pid in (roster or {}).get("starters") or []]
    if not starters:
        return []
    rows_by_id = {str(r.get("id")): r for r in (roster_rows or [])}
    players_index = ctx.get("players_index") or {}
    players_map = ctx.get("players_map") or {}
    players_full = ctx.get("players") or {}
    player_info: dict[str, dict] = {}
    for pid in starters:
        row = rows_by_id.get(pid) or {}
        meta = players_index.get(pid) or players_map.get(pid) or {}
        full = players_full.get(pid) or {}
        player_info[pid] = {
            "name": row.get("name") or meta.get("full_name")
                    or meta.get("name") or full.get("full_name") or "",
            "team": row.get("team") or meta.get("team")
                    or full.get("team") or "",
            "injury_status": full.get("injury_status")
                             or full.get("status")
                             or row.get("injury") or "",
        }
    season = ctx.get("current_season") or ctx.get("season")
    try:
        season_i = int(season or 0)
        week_i = int(week or ctx.get("current_week") or 0)
    except (TypeError, ValueError):
        season_i, week_i = 0, 0
    teams_playing: set[str] = set()
    if season_i and week_i:
        try:
            from utils.data_cache import load_week_schedule
            for g in (load_week_schedule(season_i, week_i) or []):
                if isinstance(g, dict):
                    for side in ("home", "away"):
                        t = str(g.get(side) or "").upper()
                        if t:
                            teams_playing.add(t)
        except Exception:
            teams_playing = set()
    try:
        issues = find_lineup_issues(
            starters, player_info, teams_playing or None)
    except Exception:
        logger.debug("[front-office] lineup issues failed", exc_info=True)
        return []
    slot_positions = [
        str(s or "").upper() for s in (ctx.get("roster_positions") or [])
        if str(s or "").upper() not in ("BN", "BENCH", "IR", "TAXI", "RESERVE")
    ]
    severity = {"empty": 0, "injury": 1, "bye": 2}
    # Empty slots arrive in starter order; their positions come from
    # the starter list itself, not the issue's index in the output.
    empty_positions = [
        slot_positions[i] for i, pid in enumerate(starters)
        if pid in ("0", "") and i < len(slot_positions)
    ]
    out: list[dict] = []
    for issue in issues or []:
        kind = str(issue.get("kind") or "")
        pid = str(issue.get("pid") or "")
        row = rows_by_id.get(pid) or {}
        pos = str(row.get("position") or "").upper()
        if kind == "empty":
            pos = empty_positions.pop(0) if empty_positions else pos
            pid = ""
        out.append({
            "position": pos,
            "player": issue.get("name") or row.get("name") or "",
            "player_id": pid,
            "reason": "lineup",
            "kind": kind,
            "severity": severity.get(kind, 3),
            "detail": str(issue.get("detail") or ""),
        })
    return out


def _merge_lineup_issues(urgent_needs: list[dict],
                         lineup_issues: list[dict]) -> list[dict]:
    """Lineup-engine verdicts first (the engine's severity order),
    then the report's own urgency entries, deduped: an urgent entry
    naming a player the engine already flagged is the same problem
    (a hurt or bye starter), so it is not listed twice. Bench injury
    entries (the IR move) have no engine counterpart and survive."""
    if not lineup_issues:
        return urgent_needs
    flagged = {str(e.get("player") or "") for e in lineup_issues
               if e.get("player")}
    merged = list(lineup_issues)
    for u in urgent_needs or []:
        if str(u.get("player") or "") in flagged:
            continue
        merged.append(u)
    return merged


# ── Injury helpers ──────────────────────────────────────────────────────────
# Severity order for sorting: IR-like > OUT > DOUBTFUL > QUESTIONABLE.
_INJ_SEVERITY = {
    "IR": 0, "PUP": 0, "NFI": 0, "SUSP": 0, "SUS": 0,
    "OUT": 1, "O": 1,
    "DOUBTFUL": 2, "D": 2,
    "QUESTIONABLE": 3, "Q": 3,
}


def _inj_canonical(status: str) -> str:
    """Single-letter Sleeper codes -> canonical designation.

    Self-contained (no module globals) so AST-extracted unit tests can exec
    it standalone.
    """
    s = str(status or "").strip().upper()
    return {"O": "OUT", "D": "DOUBTFUL", "Q": "QUESTIONABLE"}.get(s, s)


# Canonical injury designations for the report. Mirrors
# dashboard_services.injuries.INJURY_STATUSES (that module imports pandas, so
# the tuple is inlined here and in _inj_is_reportable to keep this module
# importable without pandas and exec-able by AST-extracted unit tests).
_INJURY_DESIGNATIONS = (
    "IR", "PUP", "NFI", "SUSP", "SUS", "OUT", "DOUBTFUL", "QUESTIONABLE",
)


def _inj_is_reportable(designation: str, body: str = "") -> bool:
    """True when a designation/body pair belongs on the Injury Report.

    Guards against non-injury statuses (e.g. a healthy game-day "Inactive")
    being treated as injuries. Self-contained so AST-extracted unit tests
    can exec it standalone.
    """
    if _inj_canonical(designation) in (
        "IR", "PUP", "NFI", "SUSP", "SUS", "OUT", "DOUBTFUL", "QUESTIONABLE",
    ):
        return True
    return bool(str(body or "").strip())


def _inj_severity(status: str) -> int:
    return _INJ_SEVERITY.get(str(status or "").strip().upper(), 9)


def _fmt_weeks_out(weeks_out, season_weeks_left=None) -> str:
    """'~3 wks', '~1 wk', 'this week', 'for the season', or ''.

    When the caller's season context says the expected return lands
    past the end of the regular season (Week 18), a week count is the
    wrong thing to print: say he is out for the season (Kaedon,
    2026-11-05, on a Week 9 card showing '~14.6 wks')."""
    try:
        w = round(float(weeks_out), 1)
    except (TypeError, ValueError):
        return ""
    if w <= 0.5:
        return "this week"
    if season_weeks_left is not None and w > season_weeks_left + 1:
        return "for the season"
    return f"~{w:g} {'wk' if w == 1 else 'wks'}"


def _injury_lookup(ctx: dict) -> dict[str, str]:
    """player_id -> raw injury designation, from the Sleeper players index.

    players_full first, then the lighter indexes; first non-empty wins.
    """
    lookup: dict[str, str] = {}
    for src in (ctx.get("players") or {}, ctx.get("players_index") or {},
                ctx.get("players_map") or {}):
        if not isinstance(src, dict):
            continue
        for pid, info in src.items():
            if not isinstance(info, dict):
                continue
            spid = str(pid)
            if spid in lookup:
                continue
            raw = str(info.get("injury_status") or info.get("status") or "").strip().upper()
            if raw and raw not in ("", "ACTIVE", "ACT"):
                lookup[spid] = raw
    return lookup


def _injury_df_map(ctx: dict) -> dict[str, dict] | None:
    """player_id -> {designation, body} from the league context's injury_df.

    injury_df is built by build_injury_report() during league-context
    construction from the same players snapshot the roster rows use, so it is
    the canonical injury source. Duck-typed (no pandas import) so this module
    stays importable in the pandas-free test env. Returns None when the frame
    is missing or unreadable so callers can fall back to the players index.
    """
    df = ctx.get("injury_df")
    if df is None:
        return None
    try:
        if bool(getattr(df, "empty", False)):
            return None
        records = df.to_dict("records")
    except Exception:
        logger.debug("[front-office] injury_df read failed", exc_info=True)
        return None
    out: dict[str, dict] = {}
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        pid = str(rec.get("PlayerID") or "")
        if not pid or pid in out:
            continue
        out[pid] = {
            "designation": str(rec.get("Injury") or rec.get("Status") or "").strip(),
            "body": str(rec.get("Body") or "").strip(),
        }
    return out


def _roster_injury_map(ctx: dict) -> dict[str, dict]:
    """player_id -> {designation, body} for every injured player.

    Starts from the Sleeper players index scan, then overlays the context's
    injury_df (build_injury_report(), the canonical source) where present so
    its curated designations and body parts win. The merged map covers free
    agents too, which the df (built with include_free_agents=False) omits.
    """
    players_full = ctx.get("players") or {}
    out: dict[str, dict] = {}
    for pid, designation in _injury_lookup(ctx).items():
        info = players_full.get(pid) or {}
        if not isinstance(info, dict):
            info = {}
        out[pid] = {
            "designation": designation,
            "body": str(info.get("injury_body_part") or "").strip(),
        }
    df_map = _injury_df_map(ctx)
    if df_map:
        out.update(df_map)
    return out


def _build_injury_rows(ctx: dict, roster_rows: list[dict],
                       starter_ids: set | None = None) -> list[dict]:
    """Every rostered player with an injury designation, sorted by severity.

    Designations and body parts come from _roster_injury_map (the context's
    injury_df from build_injury_report() overlaid on the Sleeper players
    index). Each row carries the ESPN-derived expected return and the roster
    action from the shared injury_plan kernel. Pure data; renders even when
    the AI is down.

    ``starter_ids`` (the roster's actual starting lineup) stamps
    ``is_starter`` on each row: the roster-row ``role`` is VALUE-based
    (Starter = value over the starter threshold), so counting flagged
    starters by role missed real lineup starters below the value bar
    (Lock, Kincaid) and the Reference summary read "0 starters
    flagged" while both were flagged (iteration 2, item 6).
    """
    try:
        from dashboard_services.injury_return import (
            injury_roster_verdict,
            weeks_out_for_player,
        )
    except Exception:
        logger.debug("[front-office] injury_return import failed", exc_info=True)
        injury_roster_verdict = None
        weeks_out_for_player = None
    inj_map = _roster_injury_map(ctx)
    # Weeks left in the regular season (Week 18 is the last), for the
    # out-for-the-season label; unknown week keeps the plain count.
    season_weeks_left = None
    try:
        season_weeks_left = max(18 - int(ctx.get("current_week")), 0)
    except (TypeError, ValueError):
        season_weeks_left = None
    rows_by_id = {str(r.get("id") or ""): r for r in roster_rows}
    rows: list[dict] = []
    for pid, info in inj_map.items():
        r = rows_by_id.get(pid)
        if r is None:
            continue
        designation = str(info.get("designation") or "").strip()
        body = str(info.get("body") or "").strip()
        if not _inj_is_reportable(designation, body):
            continue
        canon = _inj_canonical(designation)
        # A row can be reportable via its body part alone (e.g. designation
        # "Active" with a lingering body note); don't print a non-injury
        # designation as the label in that case.
        inj = canon if canon in _INJURY_DESIGNATIONS else ""
        weeks_out = None
        if weeks_out_for_player and pid:
            try:
                weeks_out = weeks_out_for_player(pid)
            except Exception:
                logger.debug("[front-office] weeks_out failed for %s", pid, exc_info=True)
        action = ""
        if injury_roster_verdict:
            try:
                verdict = injury_roster_verdict(
                    status=inj,
                    weeks_out=weeks_out,
                    player_value=r.get("value"),
                )
                action = str(verdict.get("label") or "")
            except Exception:
                logger.debug("[front-office] injury verdict failed for %s", pid, exc_info=True)
        raw_return = _fmt_weeks_out(weeks_out, season_weeks_left=season_weeks_left)
        if canon == "QUESTIONABLE":
            # A questionable player is not "out" (iteration 2, item 6):
            # the old label printed "out this week" next to the
            # QUESTIONABLE pill for any questionable player whose
            # weeks-out resolved near zero — the report called Lock
            # and Kincaid out while the Start/Sit Advisor said START
            # both. The label carries the game-time-decision framing
            # the rest of the report already uses for questionable
            # starters; a duration is never attached to it.
            return_label = "game-time decision"
        elif raw_return:
            return_label = f"out {raw_return}"
        else:
            return_label = ""
        rows.append({
            "id": pid,
            "name": r.get("name"),
            "position": r.get("position"),
            "team": r.get("team"),
            "role": r.get("role"),
            "injury": inj,
            "body": body,
            "weeks_out": weeks_out,
            "return_label": return_label,
            "action": action,
            "is_starter": bool(starter_ids) and pid in starter_ids,
        })
    rows.sort(key=lambda r: (_inj_severity(r["injury"]), str(r.get("name") or "")))
    return rows


def _opponent_injuries(ctx: dict, this_week: dict | None) -> dict:
    """This week's opponent: top 3 injured starters by severity.

    Injury data comes from _roster_injury_map (the context's injury_df from
    build_injury_report() overlaid on the Sleeper players index).
    """
    out = {"entries": [], "line": ""}
    try:
        opp_rid = str((this_week or {}).get("opponent_roster_id") or "")
        if not opp_rid:
            return out
        roster = next(
            (r for r in ctx.get("rosters") or []
             if str(r.get("roster_id")) == opp_rid),
            None,
        )
        if not roster:
            return out
        inj_map = _roster_injury_map(ctx)
        players_index = ctx.get("players_index") or {}
        players_map = ctx.get("players_map") or {}
        entries = []
        for pid in roster.get("starters") or []:
            spid = str(pid)
            info = inj_map.get(spid)
            if not info:
                continue
            designation = str(info.get("designation") or "").strip()
            body = str(info.get("body") or "").strip()
            if not _inj_is_reportable(designation, body):
                continue
            canon = _inj_canonical(designation)
            name = ""
            for src in (players_index, players_map):
                pinfo = (src or {}).get(spid) or {}
                name = pinfo.get("full_name") or pinfo.get("name") or name
                if name:
                    break
            entries.append({
                "name": name or spid,
                "injury": canon if canon in _INJURY_DESIGNATIONS else "",
                "body": body,
            })
        entries.sort(key=lambda e: _inj_severity(e["injury"]))
        entries = entries[:3]
        out["entries"] = entries
        out["line"] = ", ".join(
            f"{e['name']} ({e['injury'] or e['body'] or 'injury'})"
            for e in entries
        )
    except Exception:
        logger.debug("[front-office] opponent injuries failed", exc_info=True)
    return out


def _apply_urgency(trade_targets: list[dict], waiver_targets: list[dict],
                   urgent_needs: list[dict]) -> None:
    """Flag + bubble up targets that fill an urgent (bye/injury) hole."""
    urgent_by_pos: dict[str, str] = {}
    for u in urgent_needs:
        pos = str(u.get("position") or "").upper()
        if pos and pos not in urgent_by_pos:
            urgent_by_pos[pos] = str(u.get("detail") or "")
    if not urgent_by_pos:
        return
    for t in trade_targets:
        positions = {
            str(g.get("position") or "").upper() for g in (t.get("gets") or [])
        }
        hit = next((p for p in positions if p in urgent_by_pos), "")
        if hit:
            t["urgent"] = True
            t["urgent_reason"] = urgent_by_pos[hit]
    # Urgency promotes only eligible deals (audit 2026-12-11): a
    # Long shot stays in list order no matter how urgent its
    # position is, so the board builders never inherit it at index 0
    # on a bye/injury/questionable trigger alone. (Inlined: this
    # function is exec'd standalone by the improvements test harness.)
    def _long_shot(t: dict) -> bool:
        if str(t.get("acceptance_label") or "") == "Long shot":
            return True
        try:
            rate = float(t.get("acceptance_rate"))
        except (TypeError, ValueError):
            return False
        return 0 < rate < 40

    trade_targets.sort(
        key=lambda t: (0 if (t.get("urgent") and not _long_shot(t)) else 1))
    for w in waiver_targets:
        pos = str(w.get("position") or "").upper()
        if pos in urgent_by_pos:
            w["urgent"] = True
            w["urgent_reason"] = urgent_by_pos[pos]
    waiver_targets.sort(key=lambda w: (0 if w.get("urgent") else 1))


def _annotate_waiver_alternatives(trade_targets: list[dict],
                                 waiver_targets: list[dict]) -> None:
    """Don't trade for what the wire can fix: if a free agent at the same
    position is worth at least half the trade target, flag it so the note
    can say 'add X for free instead'."""
    for t in trade_targets:
        gets = t.get("gets") or []
        if not gets:
            continue
        primary = gets[0]
        pos = str(primary.get("position") or "").upper()
        val = safe_float(primary.get("value"))
        if val <= 0:
            continue
        alt = next(
            (
                w for w in waiver_targets
                if str(w.get("position") or "").upper() == pos
                and safe_float(w.get("value")) >= 0.5 * val
            ),
            None,
        )
        if alt:
            t["waiver_alternative"] = {
                "name": _safe_str(alt.get("name")),
                "value": alt.get("value"),
            }


def _drop_add_pairs(cut_candidates: list[dict],
                    waiver_targets: list[dict],
                    roster_rows: list[dict] | None = None,
                    protected_ids: set | None = None) -> list[dict]:
    """Pair each waiver add with its drop. This is the actual move,
    not two lists.

    When the shared selector named the drop for this add (its
    lineup-gain evaluation chose drop_pid and value-confirmed the
    claim against that exact player), that drop wins: the report
    never substitutes its value-tail cut for the selector's judged
    drop. Adds without a selector drop fall back to the cleanest
    cut candidate: same-position first, else the cheapest remaining.

    Protected players (designated keepers + the reserve list, the
    set the build computes for _cut_candidates) are never a drop on
    ANY path (audit 2026-12-11): a selector drop_pid naming one is
    rejected and the pair falls back to the cut candidates, which
    are already protection-filtered."""
    protected = {str(pid) for pid in (protected_ids or set())}
    pairs: list[dict] = []
    used: set[str] = set()
    rows_by_id = {str(r.get("id")): r for r in (roster_rows or [])}
    for w in waiver_targets or []:
        drop = None
        drop_pid = str(w.get("drop_pid") or "")
        if (drop_pid and drop_pid not in used and drop_pid in rows_by_id
                and drop_pid not in protected):
            drop = rows_by_id[drop_pid]
        if drop is None:
            cands = [c for c in cut_candidates if str(c.get("id")) not in used]
            if not cands:
                break
            same_pos = [
                c for c in cands
                if str(c.get("position") or "").upper()
                == str(w.get("position") or "").upper()
            ]
            pool = same_pos or cands
            drop = min(pool, key=lambda c: safe_float(c.get("value")))
        used.add(str(drop.get("id")))
        pairs.append({
            "drop": {
                "id": str(drop.get("id") or ""),
                "name": _safe_str(drop.get("name")),
                "position": _safe_str(drop.get("position")),
                "value": drop.get("value"),
            },
            "add": {
                "name": _safe_str(w.get("name")),
                "position": _safe_str(w.get("position")),
                "value": w.get("value"),
                "age": w.get("age"),
                "claim_guidance": w.get("claim_guidance"),
                "faab": w.get("faab"),
                "horizon": w.get("horizon"),
            },
        })
    return pairs


def _exclude_hurt_waiver_targets(waiver_targets: list[dict],
                                 scoring_type: str) -> list[dict]:
    """Dart hardening: seriously-hurt players can never be waiver "add"
    candidates in redraft.

    Uses the canonical utils.waiver_score.SERIOUS_INJURY_STATUSES set (lazy
    import, like _urgent_needs, so this stays importable without the full
    app stack). Dynasty keeps hurt players but labels them stash-only so the
    report prices them as stashes, never as immediate adds.
    """
    try:
        from utils.waiver_score import SERIOUS_INJURY_STATUSES
    except Exception:
        SERIOUS_INJURY_STATUSES = set()

    def _serious(w: dict) -> bool:
        return _inj_canonical(str(w.get("injury") or "")) in SERIOUS_INJURY_STATUSES

    targets = list(waiver_targets or [])
    if scoring_type == "redraft":
        return [w for w in targets if not _serious(w)]
    for w in targets:
        if _serious(w):
            w["stash_only"] = True
    return targets


def _movers_by_sign(rows: list[dict], *, rising: bool, n: int = 3) -> list[dict]:
    """Top 7-day rank movers in ONE direction. The sign filter is the
    point: without it, when fewer than n players moved the requested
    way, the other column backfilled with players who moved the
    OPPOSITE way and rendered them with the wrong arrow (Kaedon
    audit, 2026-11-05)."""
    cands = []
    for r in rows or []:
        t = r.get("trend_7d")
        if not t:
            continue
        if rising and t > 0:
            cands.append(r)
        elif not rising and t < 0:
            cands.append(r)
    cands.sort(key=lambda r: r["trend_7d"], reverse=rising)
    return [
        {"id": r.get("id"), "name": r["name"], "position": r["position"],
         "trend_7d": r["trend_7d"]}
        for r in cands[:n]
    ]


def _build_playoff_path(ctx: dict, viewer_roster_id: str) -> dict | None:
    """Playoff Path block for the report: posture, this week's fork, and
    the games to root for, all from the two shared payloads the Standings
    Playoff Path tab reads — the cached sim rows on ``ctx["playoff_odds"]``
    (attached by ``_ctx_with_playoff_odds``, never a private sim run) and
    ``compute_scenarios`` assembled from ``build_sim_state`` exactly as
    ``/api/playoff-scenarios`` assembles it.

    Exists only inside the scenarios window (``scen["show"]``: the final
    five regular-season weeks) and only when the viewer's sim row is
    present. Any gap — cold sim cache, season over, outside the window —
    returns None and the report renders exactly as before: no section,
    no placeholder. Fail-soft like the rest of this module.
    """
    try:
        rows = ctx.get("playoff_odds") or []
        row = next(
            (r for r in rows
             if isinstance(r, dict)
             and str(r.get("roster_id")) == str(viewer_roster_id)),
            None,
        )
        if row is None:
            return None

        from data_building.playoff_scenarios import (
            compute_scenarios,
            scenario_summary,
        )
        from data_building.simulate_playoff_odds import _n_byes, build_sim_state

        state = build_sim_state(ctx, str(ctx.get("platform") or "sleeper"))
        if not state:
            return None
        settings = ctx.get("league_settings") or {}
        divisions = int(settings.get("divisions") or 0) >= 2
        division_map: dict = {}
        if divisions:
            for r in ctx.get("rosters") or []:
                rid = r.get("roster_id")
                if rid is None:
                    continue
                try:
                    div = int((r.get("settings") or {}).get("division") or 0)
                except (TypeError, ValueError):
                    div = 0
                if div:
                    division_map[int(rid)] = div
        sim_teams = state.get("teams") or []
        scen_teams = [
            {"roster_id": t["roster_id"], "wins": t.get("wins", 0),
             "ties": t.get("ties", 0), "pf": t.get("pf", 0.0),
             "division": division_map.get(int(t["roster_id"]))}
            for t in sim_teams
        ]
        playoff_teams = int(state.get("playoff_teams") or 6)
        n_byes = _n_byes(playoff_teams)
        scen = compute_scenarios(
            scen_teams, state.get("matchups") or {}, playoff_teams,
            n_byes=n_byes, divisions=divisions,
        )
        if not scen.get("show"):
            return None
        entry = None
        for rid_key, e in (scen.get("teams") or {}).items():
            if str(rid_key) == str(viewer_roster_id):
                entry = e
                break
        if entry is None:
            return None

        name_by_rid = {int(t["roster_id"]): t.get("name") for t in sim_teams}

        # Current seed: standings order (wins, then points-for), the same
        # order the scenarios seeding uses.
        def _standings_key(t):
            return (float(t.get("wins", 0)) + 0.5 * float(t.get("ties", 0)),
                    float(t.get("pf", 0.0) or 0.0))

        seed = None
        for i, t in enumerate(
                sorted(sim_teams, key=_standings_key, reverse=True)):
            if str(t.get("roster_id")) == str(viewer_roster_id):
                seed = i + 1
                break

        # The viewer's remaining games in week order (for earliest clinch).
        own_weeks: list[int] = []
        for wk in sorted((state.get("matchups") or {}).keys(), key=lambda k: int(k)):
            for pair in (state.get("matchups") or {}).get(wk) or []:
                if not pair or len(pair) < 2:
                    continue
                if str(pair[0]) == str(viewer_roster_id) \
                        or str(pair[1]) == str(viewer_roster_id):
                    own_weeks.append(int(wk))
                    break
        wins_to_clinch = entry.get("wins_to_clinch")
        earliest_clinch_week = None
        if isinstance(wins_to_clinch, int) and wins_to_clinch >= 1 \
                and len(own_weeks) >= wins_to_clinch:
            earliest_clinch_week = own_weeks[wins_to_clinch - 1]

        # This week's stakes: the viewer's win/lose fork from their sim
        # row. Requires the impact-week splits; a bye-week viewer (null
        # splits) keeps posture + root-for with no stakes block.
        stakes = None
        fork = []
        for label, win_key, lose_key in (
            ("Playoffs", "playoff_if_win", "playoff_if_lose"),
            ("Bye", "bye_if_win", "bye_if_lose"),
            ("1 seed", "first_seed_if_win", "first_seed_if_lose"),
        ):
            w, l = row.get(win_key), row.get(lose_key)
            if w is not None and l is not None:
                fork.append({"label": label, "if_win": w, "if_lose": l})
        next_game = entry.get("next_game") or {}
        if fork and next_game.get("opp") is not None:
            stakes = {
                "week": row.get("impact_week") or next_game.get("week"),
                "opponent": name_by_rid.get(int(next_game["opp"])),
                "fork": fork,
            }

        # Root for: the other first-week games that move the viewer's
        # playoff odds, biggest swing first. The side to root for is the
        # one whose win leaves the viewer's odds higher.
        root_for = []
        for g in row.get("root_for") or []:
            pa, pb = g.get("playoff_if_a"), g.get("playoff_if_b")
            if pa is None or pb is None:
                continue
            a_name = name_by_rid.get(int(g["a"]))
            b_name = name_by_rid.get(int(g["b"]))
            if not a_name or not b_name:
                continue
            root_for.append({
                "a_name": a_name,
                "b_name": b_name,
                "root_name": a_name if pa >= pb else b_name,
                "other_name": b_name if pa >= pb else a_name,
                "root_pct": max(pa, pb),
                "other_pct": min(pa, pb),
                "delta": round(abs(pa - pb), 1),
            })
        root_for.sort(key=lambda g: g["delta"], reverse=True)

        return {
            "seed": seed,
            "playoff_pct": row.get("playoff_pct"),
            "bye_pct": row.get("bye_pct") if n_byes else None,
            "magic_number": wins_to_clinch,
            "status": entry.get("status"),
            "summary": scenario_summary(entry),
            "can_clinch_this_week": bool(entry.get("clinch_if_win_next")),
            "earliest_clinch_week": earliest_clinch_week,
            "stakes": stakes,
            "root_for": root_for[:3],
        }
    except Exception:
        logger.debug("[front-office] playoff path failed", exc_info=True)
        return None


def _playoff_checklist_items(ctx: dict, roster: dict,
                             roster_rows: list[dict],
                             model_value_lookup: dict | None = None,
                             *, current_week=None, season=None) -> dict:
    """Playoff-window checklist for the report (Kaedon's 2026-12-09 thread).

    The report cannot call app.py's _next_steps_playoff_checklist_actions
    (app.py imports this package, so that import would be circular), so
    this runs the same shared logic in utils/playoff_checklist directly,
    over the report's own roster rows, exactly as the app.py helper does.
    Gating is identical: utils.playoff_checklist.playoff_window decides,
    active only from playoff_week_start - 2 through the last playoff
    week and only for weeks still left. Outside the window this returns
    empty and the report's data is unchanged.

    Returns {"items", "moves", "cut_rows"}: items are the citable
    findings ({kind, line, why, drop_name, add_name}), moves are the
    same findings pre-scored for _build_top_moves, and cut_rows are the
    roster rows of the decoration drops, for cut_candidates.
    """
    empty = {"items": [], "moves": [], "cut_rows": []}
    try:
        from utils.playoff_checklist import (
            decoration_cuts, def_pair_check, playoff_window,
            summed_window_points)

        league = ctx.get("league") or {}
        settings = league.get("settings") or {}
        league_settings = ctx.get("league_settings") or {}
        pws = (league_settings.get("playoff_week_start")
               or settings.get("playoff_week_start"))
        try:
            cw = int(current_week or ctx.get("current_week") or 0)
        except (TypeError, ValueError):
            cw = 0
        win = playoff_window(cw, pws)
        if not win["active"] or not win["weeks_left"]:
            return empty
        weeks = win["weeks_left"]
        try:
            season_i = int(season or ctx.get("current_season")
                           or ctx.get("season") or 0)
        except (TypeError, ValueError):
            season_i = 0
        if not season_i:
            return empty

        rows_by_id = {str(r.get("id")): r for r in roster_rows or []
                      if isinstance(r, dict) and r.get("id") is not None}
        players_index = ctx.get("players_index") or {}
        players_map = ctx.get("players_map") or {}
        try:
            from utils.utils import NFL_TEAMS as _NFL_TEAMS
        except Exception:
            _NFL_TEAMS = []

        def _meta(pid):
            return players_index.get(pid) or players_map.get(pid) or {}

        def _pos(pid):
            row = rows_by_id.get(str(pid)) or {}
            pos = str(row.get("position") or _meta(pid).get("pos")
                      or _meta(pid).get("position") or "").upper()
            if pos in ("K", "DEF", "QB", "TE"):
                return pos
            if str(pid).upper() in set(_NFL_TEAMS):
                return "DEF"
            return pos

        def _name(pid):
            if _pos(pid) == "DEF":
                return f"{str(pid).upper()} D/ST"
            row = rows_by_id.get(str(pid)) or {}
            return (str(row.get("name") or _meta(pid).get("name")
                        or _meta(pid).get("full_name") or pid).strip()
                    or str(pid))

        _res = {str(p) for p in (roster.get("reserve") or [])}
        _tax = {str(p) for p in (roster.get("taxi") or [])}
        active = [str(p) for p in (roster.get("players") or [])
                  if str(p) not in _res and str(p) not in _tax]
        if not active:
            return empty
        positions = {pid: _pos(pid) for pid in active}

        from utils.data_cache import load_week_projection
        from utils.projections import weekly_projection_points
        raw_scoring = ctx.get("raw_scoring_settings") or {}
        weekly_def_pts: dict = {}
        weekly_k_pts: dict = {}
        k_pids = [p for p in active if positions.get(p) == "K"]
        for w in weeks:
            wm = load_week_projection(season_i, w) or {}
            weekly_def_pts[w] = {
                t: weekly_projection_points(wm, t, raw_scoring, "DEF")
                for t in _NFL_TEAMS}
            weekly_k_pts[w] = {
                p: weekly_projection_points(wm, p, raw_scoring, "K")
                for p in k_pids}

        rosters = ctx.get("rosters") or []
        rostered_all = {str(p) for r in rosters
                        for p in (r.get("players") or [])}
        avail_defs = [t for t in _NFL_TEAMS if t not in rostered_all]
        roster_defs = [p for p in active if positions.get(p) == "DEF"]
        pair = (def_pair_check(roster_defs, avail_defs, weekly_def_pts,
                               weeks)
                if roster_defs else None)

        values: dict = {}
        for pid, row in rows_by_id.items():
            try:
                v = float(row.get("value"))
            except (TypeError, ValueError):
                continue
            if v:
                values[pid] = v
        for pid, mv in (model_value_lookup or {}).items():
            if not isinstance(mv, dict):
                continue
            for _k in ("value", "model_value", "trade_value"):
                try:
                    v = float(mv.get(_k))
                except (TypeError, ValueError):
                    continue
                if v:
                    values[str(pid)] = v
                    break
        te_values = []
        for row in ctx.get("model_value_table") or []:
            if not isinstance(row, dict) or row.get("id") is None:
                continue
            try:
                v = float(row.get("value"))
            except (TypeError, ValueError):
                continue
            if str(row.get("position") or row.get("pos")
                   or "").upper() == "TE":
                te_values.append((v, str(row["id"])))
        elite_te = {pid for _v, pid in sorted(te_values, reverse=True)[:3]}

        k_totals = summed_window_points(weekly_k_pts, k_pids, weeks)
        forward = {p: t for p, t in k_totals.items() if t is not None}

        # Coverage for the decoration cuts, mirroring the Next Steps
        # caller in app.py: every week still to be played (current
        # week through the last playoff week), the roster rows' own
        # bye weeks, and per-week QB/TE projections for the feed's
        # bye signature. Dynasty leagues never get the QB/TE cuts.
        coverage_weeks = (list(range(cw, weeks[-1] + 1))
                          if cw and cw < weeks[-1] else list(weeks))
        qb_te_pids = [p for p in active
                      if positions.get(p) in ("QB", "TE")]
        weekly_qb_te_pts: dict = {}
        for w in coverage_weeks:
            wm = load_week_projection(season_i, w) or {}
            weekly_qb_te_pts[w] = {
                p: weekly_projection_points(wm, p, raw_scoring,
                                            positions[p])
                for p in qb_te_pids}
        qt_totals = summed_window_points(weekly_qb_te_pts, qb_te_pids,
                                         weeks)
        forward.update({p: t for p, t in qt_totals.items()
                        if t is not None})
        bye_weeks_map: dict = {}
        for p in active:
            _bw = (rows_by_id.get(p) or {}).get("bye_week")
            if _bw in (None, ""):
                _bw = _meta(p).get("bye_week") or _meta(p).get("byeWeek")
            try:
                bye_weeks_map[p] = int(_bw) if _bw else None
            except (TypeError, ValueError):
                bye_weeks_map[p] = None

        wk_span = (f"Weeks {weeks[0]}-{weeks[-1]}" if len(weeks) > 1
                   else f"Week {weeks[0]}")
        if pair:
            purpose = (f"the freed spot is for {_name(pair['add_pid'])}, "
                       f"the D/ST pair add covering Week {pair['weak_week']}")
        else:
            purpose = ("the freed spot is for a playoff D/ST pair add "
                       "or a handcuff stash")
        cuts = decoration_cuts(
            roster_pids=active, positions=positions,
            roster_positions=ctx.get("roster_positions"),
            values=values, forward_pts=forward,
            injury_status={p: str((rows_by_id.get(p) or {}).get("injury")
                                   or _meta(p).get("injury_status") or "")
                           for p in active},
            elite_te_pids=elite_te, purpose=purpose,
            is_dynasty=(ctx_scoring_type(ctx) == "dynasty"),
            bye_weeks=bye_weeks_map, coverage_weeks=coverage_weeks,
            weekly_pts=weekly_qb_te_pts)

        def _pts_txt(v):
            return f"{v:.1f}" if v is not None else "no"

        items: list[dict] = []
        moves: list[dict] = []
        cut_rows: list[dict] = []
        if pair:
            add_name = _name(pair["add_pid"])
            weak = pair["weak_week"]
            roster_names = " and ".join(_name(p)
                                        for p in pair["roster_pids"])
            if pair["kind"] == "def_pair_redundant":
                _line = f"Add {add_name} for Week {weak}"
                _why = (f"Both of your defenses ({roster_names}) have a "
                        f"weak Week {weak} projection "
                        f"({_pts_txt(pair['roster_week_pts'])} pts at "
                        f"best). {add_name} projects "
                        f"{_pts_txt(pair['add_week_pts'])} that week; "
                        f"{_name(pair['drop_pid'])} is the redundant body "
                        f"it replaces.")
            else:
                _line = f"Add {add_name} to pair with {roster_names}"
                _why = (f"{roster_names} projects "
                        f"{_pts_txt(pair['roster_week_pts'])} pts in "
                        f"Week {weak}, a bottom-third playoff matchup. "
                        f"{add_name} projects "
                        f"{_pts_txt(pair['add_week_pts'])} that week, and "
                        f"the pair covers {wk_span}.")
            items.append({
                "kind": pair["kind"], "line": _line, "why": _why,
                "drop_name": (_name(pair["drop_pid"])
                              if pair.get("drop_pid") else None),
                "add_name": add_name,
            })
            moves.append({"type": "Waiver", "line": _line, "why": _why,
                          "_score": 88.0})
            if pair.get("drop_pid") and pair["drop_pid"] in rows_by_id:
                cut_rows.append(rows_by_id[pair["drop_pid"]])

        _cut_reason = {
            "cut_second_kicker": (
                "Second kicker on the roster: settle on one kicker "
                f"for {wk_span} and stop streaming the spot"),
            "cut_backup_qb": (
                "Backup QB in a 1QB league: no byes remain in the "
                f"playoff weeks, so your starter covers {wk_span}"),
            "cut_second_te": (
                "Second TE behind an elite TE who starts every "
                "playoff week"),
        }
        for cut in cuts[:2]:
            drop_pid = cut["drop_pid"]
            reason = _cut_reason.get(cut["kind"], "Playoff decoration")
            if cut["kind"] == "cut_second_te" and cut.get("keep_pids"):
                reason = (f"Second TE behind {_name(cut['keep_pids'][0])}, "
                          f"an elite TE who starts every playoff week")
            _line = f"Cut {_name(drop_pid)} ({positions.get(drop_pid) or ''})"
            _why = f"{reason}; {cut['purpose']}."
            items.append({
                "kind": cut["kind"], "line": _line, "why": _why,
                "drop_name": _name(drop_pid), "add_name": None,
            })
            moves.append({"type": "Roster", "line": _line, "why": _why,
                          "_score": 72.0})
            if drop_pid in rows_by_id:
                cut_rows.append(rows_by_id[drop_pid])
        return {"items": items, "moves": moves, "cut_rows": cut_rows}
    except Exception:
        logger.debug("front office playoff checklist failed", exc_info=True)
        return empty


def build_front_office_data(ctx: dict, viewer_roster_id: str, *,
                            model_value_lookup: dict | None = None,
                            roster_rows: list | None = None,
                            grades: list | None = None) -> dict | None:
    """Assemble every computed input the report needs. Returns None when the
    roster cannot be resolved.

    The cache probe in get_front_office_report may hand in the value
    lookup / roster rows / grades it already computed for the report
    fingerprint; they are the identical computations this function would
    run, so a probe miss does not pay for them twice."""
    odds_ctx = _ctx_with_playoff_odds(ctx, block=False)
    team_ctx = build_team_gm_context(odds_ctx, viewer_roster_id)
    if not team_ctx:
        return None
    scoring_type = normalize_trade_scoring_type(team_ctx.get("scoring_type") or ctx_scoring_type(ctx))
    roster = _roster_lookup(ctx, viewer_roster_id)
    if not roster:
        return None
    if model_value_lookup is None:
        model_value_lookup = build_model_value_lookup(
            ctx.get("model_value_table") or [],
            is_sf=_ctx_is_sf(ctx),
            scoring_type=scoring_type,
        )
    if roster_rows is None:
        roster_rows = _build_roster_rows(ctx, roster, model_value_lookup)
    if grades is None:
        grades = _positional_grades(ctx, viewer_roster_id, model_value_lookup)
    weakest = list(team_ctx.get("weakest_positions") or [])
    if not weakest:
        weakest = [g["pos"] for g in sorted(grades, key=lambda g: g["rank"], reverse=True)[:2]]

    def _movers(rows: list[dict], *, rising: bool, n: int = 3) -> list[dict]:
        return _movers_by_sign(rows, rising=rising, n=n)

    last_week = _last_week_result(ctx, viewer_roster_id)
    this_week = _this_week_matchup(ctx, viewer_roster_id)
    week = team_ctx.get("week")
    trade_targets = _trade_targets(ctx, viewer_roster_id, scoring_type)
    qb_ctx = _qb_context(ctx, roster, roster_rows)
    # Deadline gate (audit 2026-12-11): once the league's trade
    # deadline has passed there are no trade suggestions at all —
    # no board move, no Top Move, no section cards, no Analyze
    # links. The render swaps the section for a deadline note.
    _deadline_passed = _trade_deadline_passed(ctx)
    if _deadline_passed:
        trade_targets = []
    hole_positions = _hole_positions(ctx, roster_rows)
    waiver_targets = _waiver_targets(ctx, viewer_roster_id, model_value_lookup,
                                     scoring_type, weakest,
                                     qb_add_allowed=qb_ctx["add_allowed"],
                                     hole_positions=hole_positions,
                                     direction=team_ctx.get("direction"),
                                     playoff_pct=team_ctx.get("playoff_pct"))
    _protected_cuts: set[str] = {
        str(pid) for pid in (roster.get("reserve") or [])}
    try:
        from utils.league_rules import keeper_locked_ids as _klids
        _protected_cuts.update(_klids(ctx, [str(viewer_roster_id)]))
    except Exception:
        logger.debug("[front-office] keeper locks for cuts skipped",
                     exc_info=True)
    cut_candidates = _cut_candidates(roster_rows, _protected_cuts)
    # Playoff-window checklist (PR #3554): the D/ST pair add and the
    # decoration cuts, from the same utils.playoff_checklist logic the
    # Next Steps queue reads. Empty outside the playoff window, so the
    # report is unchanged the rest of the season. The decoration drops
    # join cut_candidates (so drop/add pairing can use the freed spot)
    # and the findings join Top Moves via extra_moves below.
    _checklist = _playoff_checklist_items(
        ctx, roster, roster_rows, model_value_lookup,
        current_week=week, season=team_ctx.get("season"))
    _cut_ids = {str(c.get("id")) for c in cut_candidates}
    for _row in _checklist["cut_rows"]:
        # Same protection as every other cut path (audit 2026-12-11):
        # a checklist row naming a designated keeper or a reserve-list
        # player never joins the pairing pool.
        if str(_row.get("id")) in _protected_cuts:
            continue
        if str(_row.get("id")) not in _cut_ids:
            cut_candidates.append(_row)
            _cut_ids.add(str(_row.get("id")))
    urgent_needs = _urgent_needs(ctx, roster, roster_rows, week)
    lineup_issues = _lineup_issues(ctx, roster, roster_rows, week)
    urgent_needs = _merge_lineup_issues(urgent_needs, lineup_issues)
    _apply_urgency(trade_targets, waiver_targets, urgent_needs)
    # Potential targets backstop: when no fair package exists, still name
    # the players worth pursuing at the need positions so the full report
    # always carries a trade targets section.
    if trade_targets or _deadline_passed:
        potential_targets: list[dict] = []
    else:
        need_positions = [u.get("position") for u in urgent_needs] + list(weakest)
        potential_targets = _potential_trade_targets(
            ctx, viewer_roster_id, model_value_lookup, need_positions,
            qb_add_allowed=qb_ctx["add_allowed"],
        )
        # Deep link into the Trade Hub's Build around search (Targets
        # sub-tab), pre-loaded with this player. The hub reads ?build=.
        _ba_platform = _safe_str(ctx.get("platform") or "sleeper")
        _ba_season = ctx.get("season") or ""
        _ba_league = ctx.get("league_id") or ""
        for _pt in potential_targets:
            _pt["build_url"] = (
                f"/{_ba_platform}/{_ba_season}/{_ba_league}/trade"
                f"?tab=hub&build={_pt.get('id')}&name={quote_plus(str(_pt.get('name') or ''))}"
            )
    injury_rows = _build_injury_rows(
        ctx, roster_rows,
        starter_ids={str(p) for p in (roster.get("starters") or [])},
    )
    # Roster table shows the ESPN return estimate next to the injury pill.
    wo_by_id = {r["id"]: r["weeks_out"] for r in injury_rows}
    # The injury rows already resolved the season-aware label; carry
    # its fragment so the roster table agrees with the report instead
    # of re-deriving a bare week count.
    wo_lbl_by_id = {
        r["id"]: (r.get("return_label") or "").removeprefix("out ")
        for r in injury_rows
    }
    for r in roster_rows:
        if r.get("injury"):
            r["weeks_out"] = wo_by_id.get(r["id"])
            r["weeks_out_label"] = wo_lbl_by_id.get(r["id"]) or None
    # Injury pills on the players the report recommends acquiring. Gated on
    # reportable designations so non-injury statuses never get a pill.
    inj_map = _roster_injury_map(ctx)
    for t in trade_targets:
        for g in t.get("gets") or []:
            info = inj_map.get(str(g.get("id")) or "") or {}
            desig = str(info.get("designation") or "")
            g["injury"] = desig if _inj_is_reportable(desig, info.get("body")) else ""
    for w in waiver_targets:
        info = inj_map.get(str(w.get("id")) or "") or {}
        desig = str(info.get("designation") or "")
        w["injury"] = desig if _inj_is_reportable(desig, info.get("body")) else ""
    for p in potential_targets:
        info = inj_map.get(str(p.get("id")) or "") or {}
        desig = str(info.get("designation") or "")
        p["injury"] = desig if _inj_is_reportable(desig, info.get("body")) else ""
    # Dart hardening: a seriously-hurt player can never be an "add"
    # candidate in redraft; dynasty keeps them labeled stash-only.
    waiver_targets = _exclude_hurt_waiver_targets(waiver_targets, scoring_type)
    # Waiver alternatives were annotated from the pre-filter list; recompute
    # so a hurt free agent is never pitched as the reason to skip a trade.
    for t in trade_targets:
        t.pop("waiver_alternative", None)
    waiver_targets = _waiver_bar_filter(waiver_targets, roster_rows, hole_positions)
    # K/DEF from the shared streaming path, only at a true hole (the
    # league starts the position and the viewer rosters nobody there).
    waiver_targets = waiver_targets + _streaming_waiver_targets(
        ctx, roster, roster_rows)
    _annotate_waiver_alternatives(trade_targets, waiver_targets)
    opponent_injuries = _opponent_injuries(ctx, this_week)
    # IR stashes (dynasty) are holds, not adds: they never pair with a
    # drop and never become a Top Move.
    pair_targets = [w for w in waiver_targets
                    if not w.get("stash_only") and not w.get("no_drop_pair")]
    drop_add_pairs = _drop_add_pairs(cut_candidates, pair_targets,
                                     roster_rows=roster_rows,
                                     protected_ids=_protected_cuts)
    top_moves = _build_top_moves(
        trade_targets=trade_targets,
        drop_add_pairs=drop_add_pairs,
        qb=qb_ctx,
        injury_rows=injury_rows,
        roster=roster,
        ctx=ctx,
        grades=grades,
        holes=hole_positions,
        qb_needy_count=_qb_needy_team_count(ctx, viewer_roster_id, model_value_lookup),
        direction=team_ctx.get("direction"),
        potential_targets=potential_targets,
        extra_moves=_checklist["moves"],
        lineup_issues=lineup_issues,
        trade_deadline_passed=_deadline_passed,
    )
    decision_moves = _build_decision_moves(
        trade_targets=trade_targets,
        potential_targets=potential_targets,
        drop_add_pairs=drop_add_pairs,
        waiver_targets=waiver_targets,
        cut_candidates=cut_candidates,
        injury_rows=injury_rows,
        roster=roster,
        roster_rows=roster_rows,
        ctx=ctx,
        grades=grades,
        holes=hole_positions,
        direction=team_ctx.get("direction"),
        lineup_issues=lineup_issues,
        qb=qb_ctx,
        trade_deadline_passed=_deadline_passed,
    )
    # Freshness stamp (iteration 5): when the record snapshot lags
    # the league's current week, the header chips say so instead of
    # presenting the stale record as current. Imported lazily: the
    # FO test harnesses stub context_builders with a fixed name set,
    # and a missing stamp must degrade to no stamp, never a crash.
    try:
        from dashboard_services.ai.context_builders import (
            record_stamp as _record_stamp)
        _stamp = _record_stamp(ctx, viewer_roster_id, roster)
    except Exception:
        _stamp = None
    # Playoffs phase: once the playoffs have started, the report's
    # headline odds switch from Playoff Odds to Title Odds from the
    # separate championship sim (warm cache only, Hub gating, same as
    # the Season Hub tile). Any gap leaves title_pct None and every
    # render keeps Playoff Odds exactly as before.
    _title_pct = None
    _playoffs_started_fo = False
    try:
        from app import (
            _championship_flags as _fo_champ_flags,
            _championship_sim_cached as _fo_champ_cached,
            _playoffs_started as _fo_playoffs_started,
        )
        from data_building.simulate_playoff_odds import (
            remaining_regular_season_weeks as _fo_rrw,
        )
        _fo_rows = odds_ctx.get("playoff_odds") or []
        _fo_pws = (ctx.get("league_settings") or {}).get("playoff_week_start")
        _playoffs_started_fo = _fo_playoffs_started(
            _fo_rows,
            current_week=int(ctx.get("current_week") or 0),
            playoff_week_start=_fo_pws,
        )
        if _playoffs_started_fo and _fo_rows:
            _fo_wr = _fo_rrw(
                _fo_rows,
                int(_fo_pws or 15),
                current_week=int(ctx.get("current_week") or 0),
            )
            if _fo_champ_flags(
                    ctx, str(ctx.get("platform") or "sleeper"),
                    _fo_rows, _fo_wr)["championship_hub_visible"]:
                for _fo_crow in (_fo_champ_cached(
                        ctx, str(ctx.get("platform") or "sleeper"),
                        _fo_rows) or []):
                    if str((_fo_crow or {}).get("roster_id")) == str(viewer_roster_id):
                        _title_pct = (_fo_crow or {}).get("title_pct")
                        break
    except Exception:
        logger.debug("[front-office] title odds skipped", exc_info=True)
        _title_pct = None
    data = {
        "team_name": team_ctx.get("team_name"),
        "raw_scoring_settings": ctx.get("raw_scoring_settings")
        or ctx.get("scoring_settings"),
        "record": team_ctx.get("record"),
        "record_stamp": _stamp,
        "season": team_ctx.get("season"),
        "week": team_ctx.get("week"),
        "season_phase": team_ctx.get("season_phase"),
        "scoring_type": scoring_type,
        "direction": team_ctx.get("direction"),
        "playoff_pct": team_ctx.get("playoff_pct"),
        "title_pct": _title_pct,
        "playoffs_started": _playoffs_started_fo,
        "playoff_status": team_ctx.get("playoff_status"),
        "playoff_rank": team_ctx.get("playoff_rank"),
        "points_for": team_ctx.get("points_for"),
        "points_against": team_ctx.get("points_against"),
        "weakest_positions": weakest,
        "grades": grades,
        "roster_rows": roster_rows,
        "starter_ids": sorted(
            str(p) for p in (roster.get("starters") or [])),
        "risers_7d": _movers(roster_rows, rising=True),
        "fallers_7d": _movers(roster_rows, rising=False),
        "last_week": last_week,
        "this_week": this_week,
        "trade_targets": trade_targets,
        "potential_trade_targets": potential_targets,
        "waiver_targets": waiver_targets,
        "cut_candidates": cut_candidates,
        "playoff_checklist": _checklist["items"],
        "drop_add_pairs": drop_add_pairs,
        "top_moves": top_moves,
        "decision_moves": decision_moves,
        "qb_note": _qb_note(qb_ctx),
        "qb_context": qb_ctx,
        "urgent_needs": urgent_needs,
        "lineup_issues": lineup_issues,
        "injury_rows": injury_rows,
        "opponent_injuries": opponent_injuries,
        "playoff_path": _build_playoff_path(odds_ctx, viewer_roster_id),
        "trade_deadline": _trade_deadline_info(ctx),
        "trade_deadline_passed": _deadline_passed,
        "draft_grade": team_ctx.get("draft_grade"),
    }
    if scoring_type != "redraft":
        data["future_picks"] = team_ctx.get("future_picks") or []
    return data


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

def _fallback_ai(data: dict, reason: str = "") -> dict:
    direction = _safe_str(data.get("direction") or "bubble")
    return {
        "verdict": None,
        "headline": f"{data.get('team_name') or 'This team'} profiles as a {direction} team.",
        "posture": "",
        "top_move": "",
        "trade_notes": {},
        "waiver_notes": {},
        "gm_alert": "",
        "_fallback": reason or True,
    }


def _targets_fingerprint(ctx: dict, model_value_lookup: dict) -> str:
    """Compact summary of the report's computed-target inputs.

    The fingerprint used to cover only the viewer's record / grades /
    top values / injuries, so a waiver-pool or trade-target change
    alone (a new top free agent, a rival's roster move) served the
    cached report while the Waivers page had already moved on. This
    summary is computed from the probe's existing value lookup (no
    rescan): the top of the unrostered pool plus every roster's top
    values, hashed. Any change to either target surface busts the
    cached report; an unchanged league hashes identically."""
    rostered: set[str] = set()
    for r in ctx.get("rosters") or []:
        rostered.update(str(pid) for pid in (r.get("players") or []))
    pool: list[tuple[float, str]] = []
    for pid, row in (model_value_lookup or {}).items():
        if not isinstance(row, dict) or str(pid) in rostered:
            continue
        pos = str(row.get("position") or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        pool.append((safe_float(row.get("value")), str(pid)))
    pool.sort(key=lambda t: (-t[0], t[1]))
    parts = ["pool:" + ",".join(f"{pid}:{val:g}" for val, pid in pool[:6])]
    for r in sorted(ctx.get("rosters") or [],
                    key=lambda r: str(r.get("roster_id"))):
        tops: list[tuple[float, str]] = []
        for pid in (r.get("players") or []):
            row = (model_value_lookup or {}).get(str(pid)) or {}
            if isinstance(row, dict):
                tops.append((safe_float(row.get("value")), str(pid)))
        tops.sort(key=lambda t: (-t[0], t[1]))
        parts.append(
            f"r{r.get('roster_id')}:" + ",".join(
                f"{pid}:{val:g}" for val, pid in tops[:3]))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _front_office_cache_key(ctx: dict, viewer_roster_id: str, *, week, season,
                            record, grades, roster_rows,
                            targets_fingerprint: str = "") -> str:
    """The report fingerprint, unchanged: every field is an input the
    rendered report actually depends on, so a key match means the cached
    report is the report the full build would render inputs for."""
    return build_ai_cache_key("front_office_report", {
        "rid": str(viewer_roster_id),
        "week": week,
        "season": season,
        "league": _safe_str(ctx.get("league_id")),
        "record": record,
        "grades": [(g["pos"], g["grade"], g["rank"]) for g in grades or []],
        "top_values": [r["value"] for r in (roster_rows or [])[:8]],
        # Injury designations change on their own schedule; without this a
        # status change would serve the 12h-cached report with stale injuries.
        "injuries": sorted(
            f"{r['id']}:{_inj_canonical(r.get('injury') or '')}"
            for r in (roster_rows or []) if r.get("injury")
        ),
        # Waiver-pool / trade-target inputs (see _targets_fingerprint):
        # a targets-only change must not serve the stale cached report.
        "targets": targets_fingerprint,
    }, CACHE_VERSION)


def _front_office_probe(ctx: dict, viewer_roster_id: str):
    """Cheap cache probe, run BEFORE the full data build.

    The fingerprint's fields all have cheap ctx-only sources (the same
    helpers the build itself uses): week/season are ctx stamps, record
    comes from _record_pf_pa_for_roster, and grades / top values /
    injuries come from the value lookup over the model table. Returns
    (cache_key, precomputed) where precomputed carries the lookup /
    roster rows / grades for the build to reuse on a miss, or
    (None, None) when the viewer's roster cannot be resolved and only
    the full build can decide."""
    roster = _roster_lookup(ctx, viewer_roster_id)
    if not roster:
        return None, None
    scoring_type = normalize_trade_scoring_type(ctx_scoring_type(ctx))
    lookup = build_model_value_lookup(
        ctx.get("model_value_table") or [],
        is_sf=_ctx_is_sf(ctx),
        scoring_type=scoring_type,
    )
    roster_rows = _build_roster_rows(ctx, roster, lookup)
    grades = _positional_grades(ctx, viewer_roster_id, lookup)
    record = _record_pf_pa_for_roster(ctx, str(viewer_roster_id), roster)[0]
    cache_key = _front_office_cache_key(
        ctx, viewer_roster_id,
        week=ctx.get("current_week"), season=ctx.get("current_season"),
        record=record, grades=grades, roster_rows=roster_rows,
        targets_fingerprint=_targets_fingerprint(ctx, lookup))
    precomputed = {"model_value_lookup": lookup,
                   "roster_rows": roster_rows, "grades": grades}
    return cache_key, precomputed


def get_front_office_report(ctx: dict, viewer_roster_id: str, force_refresh: bool = False) -> dict:
    """Build the full report. Returns {card_html, report_html, verdict, cached}.

    Never blocks on a cold playoff Monte Carlo (see renderer._ctx_with_playoff_odds).
    """
    cache_key = None
    precomputed: dict = {}
    if not force_refresh:
        # Fingerprint first: a warm cache entry serves without paying
        # build_front_office_data (GM context, trade suggestions, waiver
        # scans) just to discover the report was already rendered.
        cache_key, precomputed = _front_office_probe(ctx, viewer_roster_id)
        precomputed = precomputed or {}
        if cache_key:
            cached = load_cached_ai_text(cache_key)
            if cached:
                try:
                    obj = json.loads(cached)
                    return {
                        "card_html": _emit_ai_html(obj.get("card_html") or ""),
                        "report_html": _emit_ai_html(obj.get("report_html") or ""),
                        "verdict": obj.get("verdict"),
                        "cached": True,
                    }
                except Exception:
                    logger.debug("[front-office] bad cache entry, regenerating", exc_info=True)

    data = build_front_office_data(ctx, viewer_roster_id, **precomputed)
    if not data:
        return {"card_html": "", "report_html": "", "verdict": None, "cached": False}

    if cache_key is None:
        cache_key = _front_office_cache_key(
            ctx, viewer_roster_id,
            week=data.get("week"), season=data.get("season"),
            record=data.get("record"), grades=data.get("grades"),
            roster_rows=data.get("roster_rows"))

    cache_ttl = None
    if not ai_available():
        ai = _fallback_ai(data, reason="ai_disabled")
        card_html = render_front_office_card_html(data, ai)
        report_html = render_front_office_report_html(data, ai)
    else:
        try:
            ai = generate_front_office_report_result(data)
            card_html = render_front_office_card_html(data, ai)
            report_html = render_front_office_report_html(data, ai)
        except (AIRateLimitError, AIUnavailableError) as e:
            reason = "rate limited" if isinstance(e, AIRateLimitError) else "service unavailable"
            logger.warning("[front-office] %s: %s", reason, e)
            ai = _fallback_ai(data, reason=reason)
            notice = _ai_error_notice(reason)
            card_html = render_front_office_card_html(data, ai)
            report_html = notice + render_front_office_report_html(data, ai)
            # Transient failure: cache briefly so the next view retries the AI
            # call instead of serving the "unavailable" notice for 12 hours.
            cache_ttl = AI_CACHE_FALLBACK_TTL
        except Exception:
            logger.exception("[front-office] unexpected error")
            ai = _fallback_ai(data, reason="error")
            notice = _ai_error_notice()
            card_html = render_front_office_card_html(data, ai)
            report_html = notice + render_front_office_report_html(data, ai)
            cache_ttl = AI_CACHE_FALLBACK_TTL

    # Claims freeze (2026-12-28): this is the one point where a fresh
    # generation's recommendations exist as data (the cache stores
    # only rendered HTML, and cache hits return far above without
    # reaching here). Persist the as-shown lists verbatim so Front
    # Office advice can be graded later. Best-effort; never blocks
    # the report.
    try:
        from dashboard_services.claims_history import record_recommendations

        record_recommendations(
            ctx.get("platform"), ctx.get("league_id"),
            data.get("season"), data.get("week"), viewer_roster_id,
            "front_office_report",
            {
                "top_moves": data.get("top_moves"),
                "decision_moves": data.get("decision_moves"),
                "waiver_targets": data.get("waiver_targets"),
                "cut_candidates": data.get("cut_candidates"),
                "trade_targets": data.get("trade_targets"),
                "potential_trade_targets": data.get("potential_trade_targets"),
                "drop_add_pairs": data.get("drop_add_pairs"),
                "ai": ai,
            },
        )
    except Exception:
        logger.debug("[front-office] claims freeze failed", exc_info=True)

    save_cached_ai_text(cache_key, json.dumps({
        "card_html": card_html,
        "report_html": report_html,
        "verdict": ai.get("verdict"),
    }, ensure_ascii=False), ttl=cache_ttl)
    return {
        "card_html": _emit_ai_html(card_html),
        "report_html": _emit_ai_html(report_html),
        "verdict": ai.get("verdict"),
        "cached": False,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Renderers
# ──────────────────────────────────────────────────────────────────────────────

_VERDICT_STYLE = {
    "BUY": ("#1a7f4b", "BUY"),
    "HOLD": ("#8a6d1b", "HOLD"),
    "SELL DEPTH": ("#b3541e", "SELL DEPTH"),
    "PRIORITIZE WAIVERS": ("#0369a1", "PRIORITIZE WAIVERS"),
    "SELL VETERANS": ("#b3541e", "SELL VETERANS"),
    "REBUILD AGGRESSIVELY": ("#a33333", "REBUILD AGGRESSIVELY"),
}


def _verdict_stamp(verdict: str | None, size: str = "md") -> str:
    if not verdict:
        return ""
    color, label = _VERDICT_STYLE.get(str(verdict).upper(), ("#334155", str(verdict).upper()))
    cls = "for-stamp for-stamp-sm" if size == "sm" else "for-stamp"
    # Long labels (PRIORITIZE WAIVERS, SELL VETERANS, REBUILD AGGRESSIVELY)
    # get the small wrapped treatment on the card so the stamp cannot
    # squeeze the headline (F3, approved 2026-10-14); CSS scopes it to the
    # card masthead, the modal hero stamp is unaffected.
    if len(label) > 10:
        cls += " for-stamp-long"
    return (
        f"<div class='{cls}' style='border-color:{color};color:{color};'>"
        f"<span>{html.escape(label)}</span></div>"
    )


def _fo_row(title, sub="", tag="", side="", side_small="", note="") -> str:
    """ONE shared compact row for the redesigned report: title bold with
    an inline muted sub/tag, a right-aligned bold side with its small
    detail inline, and an optional full-width muted note under it."""
    sub_html = (
        f" <span class='for-muted for-drow-sub'>{html.escape(str(sub))}</span>"
        if sub else ""
    )
    tag_html = (
        f" <span class='for-drow-tag'>{html.escape(str(tag))}</span>"
        if tag else ""
    )
    side_small_html = (
        f" <span class='for-drow-side-small'>{html.escape(str(side_small))}</span>"
        if side_small else ""
    )
    side_html = (
        f"<div class='for-drow-side'>{html.escape(str(side))}{side_small_html}</div>"
        if (side or side_small) else ""
    )
    note_html = (
        f"<div class='for-drow-note'>{html.escape(str(note))}</div>"
        if note else ""
    )
    return (
        "<div class='for-drow'>"
        f"<div class='for-drow-main'><span class='for-drow-title'>"
        f"{html.escape(str(title or ''))}</span>{sub_html}{tag_html}</div>"
        f"{side_html}{note_html}</div>"
    )


def _posture_chip(verdict, light: bool = False) -> str:
    """Inline posture chip (no rotation, no stamp): verdict color at
    12% tint with the verdict color as text."""
    if not verdict:
        return ""
    color, label = _VERDICT_STYLE.get(
        str(verdict).upper(), ("#334155", str(verdict).upper()))
    cls = "for-posture-chip for-posture-chip-light" if light else "for-posture-chip"
    return (
        f"<span class='{cls}' style='background:{color}1f;color:{color}'>"
        f"{html.escape(label.title() if len(label) > 10 else label)}</span>"
    )


def _overall_grade(grades: list[dict]) -> str:
    if not grades:
        return ""
    pcts = []
    for g in grades:
        try:
            of, rank = int(g.get("of") or 0), int(g.get("rank") or 0)
        except (TypeError, ValueError):
            continue
        pcts.append(100.0 * (of - rank) / (of - 1) if of > 1 else 50.0)
    if not pcts:
        return ""
    return _grade_for_percentile(sum(pcts) / len(pcts))


def _room_action(pos: str, grade_row: dict, data: dict) -> str:
    pos = str(pos or "").upper()
    qb = data.get("qb_context") or {}
    weakest = [str(w or "").upper() for w in (data.get("weakest_positions") or [])]
    urgent_pos = {
        str(u.get("position") or "").upper() for u in (data.get("urgent_needs") or [])
    }
    inj_rows = data.get("injury_rows") or []
    starter_inj_pos = {
        str(r.get("position") or "").upper()
        for r in inj_rows if r.get("is_starter")
    }
    q_starter_pos = {
        str(r.get("position") or "").upper()
        for r in inj_rows
        if r.get("is_starter")
        and _inj_canonical(str(r.get("injury") or "")) == "QUESTIONABLE"
    }
    if pos == "QB":
        if qb.get("excess"):
            return "Trade chip"
        if "QB" in urgent_pos or ("QB" in weakest and not qb.get("covered")):
            return "Needs cover"
        if qb.get("covered"):
            return "Set"
        return "Hold"
    if weakest and pos == weakest[0] and (
            pos in urgent_pos or pos in starter_inj_pos):
        return "Needs cover"
    if pos in q_starter_pos:
        return "Check actives"
    if str(grade_row.get("grade") or "").upper() in ("A", "B"):
        return "Set"
    return "Hold"


def _rooms_strip_html(data: dict, hero: bool = False,
                      include_team: bool = True) -> str:
    """Rooms strip, ONE template shared by the card and the modal hero /
    Position rooms section. Each segment is position + grade on one
    baseline line with its action label on one line below. The card
    passes include_team=False: its Team Grade is the panel's top tier,
    so the strip is tier 2 with the four positions only."""
    grades = data.get("grades") or []
    if not grades:
        return ""
    overall = _overall_grade(grades)
    verdict = data.get("verdict") or data.get("ai_verdict")
    team_action = ""
    if verdict:
        _c, _label = _VERDICT_STYLE.get(
            str(verdict).upper(), ("", str(verdict)))
        team_action = _label.title()
    elif data.get("direction"):
        team_action = str(data["direction"]).replace("_", " ").title()
    elif data.get("playoff_status"):
        team_action = str(data["playoff_status"])
    segs = [("Team", overall, team_action)] if include_team else []
    for g in grades:
        pos = str(g.get("pos") or "").upper()
        segs.append((pos, str(g.get("grade") or ""), _room_action(pos, g, data)))
    seg_html = "".join(
        "<div class='for-room-seg'>"
        "<span class='for-room-top'>"
        f"<span class='for-room-pos'>{html.escape(pos)}</span>"
        f"<span class='for-room-grade'>{html.escape(grade)}</span></span>"
        f"<span class='for-room-act'>{html.escape(act)}</span></div>"
        for pos, grade, act in segs
    )
    # Depth is one clean stat line; the health-report counts ride as a
    # separate callout, never as extra clauses wrapped into the line.
    depth_clauses: list[str] = []
    health_clauses: list[str] = []
    roster_rows = data.get("roster_rows") or []
    if roster_rows:
        for pos in _SKILL_POS:
            n = sum(
                1 for r in roster_rows
                if str(r.get("position") or "").upper() == pos)
            if n:
                depth_clauses.append(f"{pos} {n}")
        inj_by_pos: dict[str, int] = {}
        for r in data.get("injury_rows") or []:
            p = str(r.get("position") or "").upper()
            if p:
                inj_by_pos[p] = inj_by_pos.get(p, 0) + 1
        for pos in _SKILL_POS:
            if inj_by_pos.get(pos):
                health_clauses.append(
                    f"{pos} {inj_by_pos[pos]} on the health report")
    note_html = (
        f"<div class='for-rooms-note'>Depth: {html.escape(' · '.join(depth_clauses))} rostered</div>"
        if depth_clauses else ""
    )
    if health_clauses:
        note_html += (
            "<div class='for-rooms-health'>"
            f"{html.escape(' · '.join(health_clauses))}</div>"
        )
    cls = "for-rooms for-rooms-hero" if hero else "for-rooms"
    if not include_team:
        cls += " for-rooms-pos"
    return f"<div class='{cls}'>{seg_html}</div>{note_html}"


def _intel_lines(data: dict, ai: dict) -> list[dict]:
    """Roster Intel lines, derived ONLY from the report payload.
    No Downgrade row: nothing in the payload grounds one, so it is
    omitted rather than fabricated."""
    lines: list[dict] = []
    grades = data.get("grades") or []
    if grades:
        best = sorted(grades, key=lambda g: int(g.get("rank") or 99))[:2]
        if best:
            poss = [str(g.get("pos") or "") for g in best]
            side = " · ".join(str(g.get("grade") or "") for g in best)
            note = ", ".join(
                f"{g.get('pos')} ranks {g.get('rank')} of {g.get('of')}"
                for g in best)
            lines.append({
                "label": "Strength",
                "title": f"Strength: {' + '.join(poss)}",
                "side": side, "side_small": "", "note": note,
                "summary": f"{' + '.join(poss)} lead ({side}): {note}",
            })
    qb = data.get("qb_context") or {}
    excess = qb.get("excess") or []
    if excess:
        first = excess[0] or {}
        fmt = "Superflex" if qb.get("is_sf") else "1QB"
        lines.append({
            "label": "Surplus",
            "title": "Surplus: QB",
            "side": "Trade chip",
            "side_small": str(first.get("name") or ""),
            "note": f"{qb.get('total')} QBs rostered in a {fmt} league",
            "summary": (
                f"QB surplus: {first.get('name') or 'extra QB'} is a trade chip "
                f"({qb.get('total')} rostered, {fmt})"),
        })
    elif data.get("trade_targets"):
        t0 = (data.get("trade_targets") or [])[0]
        gives = ", ".join(
            str(g.get("name") or "") for g in (t0.get("gives") or []) if g.get("name"))
        if gives:
            lines.append({
                "label": "Surplus",
                "title": f"Surplus: {gives}",
                "side": "", "side_small": "",
                "note": "The priced deal pays from here.",
                "summary": f"Surplus: {gives} funds the priced deal",
            })
    weakest = [str(w or "").upper() for w in (data.get("weakest_positions") or [])]
    if weakest:
        pos = weakest[0]
        urgent = next(
            (u for u in (data.get("urgent_needs") or [])
             if str(u.get("position") or "").upper() == pos), None)
        grow = next((g for g in grades if str(g.get("pos") or "").upper() == pos), None)
        note = ""
        if urgent and urgent.get("detail"):
            note = str(urgent["detail"])
        elif grow:
            note = f"ranks {grow.get('rank')} of {grow.get('of')}"
        lines.append({
            "label": "Need",
            "title": f"Need: {pos} cover" if urgent else f"Need: {pos}",
            "side": "", "side_small": "", "note": note,
            "summary": f"Need: {pos}" + (f": {note}" if note else ""),
        })
    targets = data.get("trade_targets") or []
    if targets and not data.get("trade_deadline_passed"):
        t0 = targets[0]
        gets = t0.get("gets") or []
        if gets:
            get_name = str(gets[0].get("name") or "")
            note_bits = [
                str(x) for x in (t0.get("fairness_label"), t0.get("why_they_say_yes"))
                if x
            ]
            lines.append({
                "label": "Upgrade",
                "title": f"Upgrade: {get_name}",
                "side": str(t0.get("partner") or ""), "side_small": "",
                "note": " ".join(note_bits),
                "summary": (
                    f"Upgrade: {get_name}"
                    + (f" from {t0.get('partner')}" if t0.get("partner") else "")
                    + (f" ({note_bits[0]})" if note_bits else "")),
            })
    window_label = data.get("direction") or data.get("playoff_status") or ""
    odds_bits = []
    pct, pct_label = data.get("playoff_pct"), "playoff odds"
    if data.get("playoffs_started") and data.get("title_pct") is not None:
        pct, pct_label = data.get("title_pct"), "title odds"
    if pct is not None:
        try:
            float(pct)
            odds_bits.append(f"{_fmt_playoff_pct_display(pct)}% {pct_label}")
        except (TypeError, ValueError):
            pass
    if data.get("record"):
        odds_bits.append(f"Record {data['record']}")
    if window_label or odds_bits:
        verdict = (ai or {}).get("verdict")
        _c, vlabel = _VERDICT_STYLE.get(
            str(verdict).upper(), ("", str(verdict or ""))) if verdict else ("", "")
        lines.append({
            "label": "Window",
            "title": f"Window: {str(window_label).replace('_', ' ').title() if window_label else 'Season'}",
            "side": vlabel.title() if vlabel else "", "side_small": "",
            "note": " · ".join(odds_bits),
            "summary": (
                f"Window: {str(window_label).replace('_', ' ').title() if window_label else 'Season'}"
                + (f": {' · '.join(odds_bits)}" if odds_bits else "")),
        })
    return lines


def _roster_intel_html(data: dict, ai: dict) -> str:
    lines = _intel_lines(data, ai)
    if not lines:
        return ""
    rows = "".join(
        _fo_row(ln["title"], tag=ln["label"], side=ln.get("side", ""),
                side_small=ln.get("side_small", ""), note=ln.get("note", ""))
        for ln in lines
    )
    return (
        "<section class='for-msec' id='forIntel'>"
        "<div class='for-sec-title'>Roster Intel</div>"
        f"{rows}</section>"
    )


def _injury_row_compact_html(r: dict) -> str:
    """Health section row: one line, name / pos-team / status tag /
    body, with the short action pinned right."""
    canon = _inj_canonical(str(r.get("injury") or ""))
    tag_cls = (
        "for-inj-tag for-inj-tag-bad"
        if canon in ("OUT", "IR", "PUP", "NFI", "DOUBTFUL")
        else "for-inj-tag for-inj-tag-warn"
    )
    tag = (
        f" <span class='{tag_cls}'>{html.escape(str(r.get('injury') or ''))}</span>"
        if r.get("injury") else ""
    )
    body = (
        f" <span class='for-muted'>{html.escape(str(r['body']))}</span>"
        if r.get("body") else ""
    )
    action = str(r.get("action") or "").rstrip(".").strip()
    act = (
        f"<span class='for-inj-compact-act'>{html.escape(action)}</span>"
        if action else ""
    )
    return (
        "<div class='for-inj-compact'>"
        f"<span class='for-inj-name'>{html.escape(str(r.get('name') or ''))}</span> "
        f"<span class='for-muted'>{html.escape(str(r.get('position') or ''))}"
        f" · {html.escape(str(r.get('team') or ''))}</span>{tag}{body}{act}</div>"
    )


def _health_html(data: dict, opp_html: str = "") -> str:
    rows = data.get("injury_rows") or []
    counts = {"QUESTIONABLE": 0, "OUT": 0, "IR": 0}
    for r in rows:
        canon = _inj_canonical(str(r.get("injury") or ""))
        if canon == "QUESTIONABLE":
            counts["QUESTIONABLE"] += 1
        elif canon == "OUT":
            counts["OUT"] += 1
        elif canon in ("IR", "PUP", "NFI"):
            counts["IR"] += 1
    chips = []
    if counts["QUESTIONABLE"]:
        chips.append(f"{counts['QUESTIONABLE']} questionable")
    if counts["OUT"]:
        chips.append(f"{counts['OUT']} out")
    if counts["IR"]:
        chips.append(f"{counts['IR']} IR")
    poss = {str(r.get("position") or "").upper() for r in rows if r.get("position")}
    if rows and len(poss) == 1:
        chips.append(f"all at {next(iter(poss))}")
    chips_html = (
        "<div class='for-health-chips'>"
        + "".join(
            f"<span class='for-chip'>{html.escape(c)}</span>" for c in chips)
        + "</div>"
        if chips else ""
    )
    if rows:
        body_html = "".join(_injury_row_compact_html(r) for r in rows)
    else:
        body_html = (
            "<div class='for-muted'>No rostered players carry an injury "
            "designation.</div>"
        )
    return (
        "<section class='for-msec' id='forHealth'>"
        "<div class='for-sec-title'>Health</div>"
        f"{opp_html}{chips_html}{body_html}</section>"
    )


def _card_health_line(rows: list[dict]) -> str:
    """Card health ONE line: last names grouped by designation."""
    if not rows:
        return ""

    def _last(name) -> str:
        parts = str(name or "").split()
        return parts[-1] if parts else ""

    def _names(group) -> str:
        return ", ".join(_last(r.get("name")) for r in group if r.get("name"))

    q = [r for r in rows if _inj_canonical(str(r.get("injury") or "")) == "QUESTIONABLE"]
    out_rows = [r for r in rows if _inj_canonical(str(r.get("injury") or "")) == "OUT"]
    ir = [
        r for r in rows
        if _inj_canonical(str(r.get("injury") or "")) in ("IR", "PUP", "NFI")
    ]
    clauses = []
    if q:
        clauses.append(f"{_names(q)} Q")
    if out_rows:
        clauses.append(f"{_names(out_rows)} out")
    if ir:
        clauses.append(f"{_names(ir)} IR")
    if not clauses:
        # Other designations (DOUBTFUL etc.): name them plainly.
        clauses.append(", ".join(
            f"{_last(r.get('name'))} {r.get('injury')}" for r in rows))
    poss = {str(r.get("position") or "").upper() for r in rows if r.get("position")}
    prefix = f"{next(iter(poss))}: " if len(poss) == 1 else "Health: "
    return (
        f"<div class='for-health-line'>{html.escape(prefix + ' · '.join(clauses))}</div>"
    )


def _fmt_trend(trend) -> str:
    if trend is None:
        return ""
    try:
        t = float(trend)
    except (TypeError, ValueError):
        return ""
    if t > 0:
        return f"<span class='for-trend-up'>▲{t:g}</span>"
    if t < 0:
        return f"<span class='for-trend-down'>▼{abs(t):g}</span>"
    return ""


def _injury_row_html(r: dict) -> str:
    # The designation pill rides the meta line, not the name line: in
    # the two-column grid the name line wraps badly when the pill,
    # position, and team all compete for the same narrow row.
    meta_bits = [p for p in (r.get("body"), r.get("return_label")) if p]
    pill = (
        f"<span class='for-inj'>{html.escape(str(r.get('injury') or ''))}</span>"
        if r.get("injury") else ""
    )
    meta_inner = " ".join(x for x in (pill, html.escape(" · ".join(meta_bits))) if x)
    meta = f"<div class='for-inj-meta'>{meta_inner}</div>" if meta_inner else ""
    action = (
        f"<div class='for-inj-action'>{html.escape(r['action'])}</div>"
        if r.get("action") else ""
    )
    return (
        "<li class='for-inj-row'>"
        f"<div><span class='for-inj-name'>{html.escape(str(r.get('name') or ''))}</span> "
        f"<span class='for-muted'>{html.escape(str(r.get('position') or ''))}"
        f" · {html.escape(str(r.get('team') or ''))}</span>{meta}</div>"
        f"{action}</li>"
    )


def _injury_section_html(rows: list[dict], *, title: bool = True) -> str:
    """Full injury report section for the modal. Deterministic: renders from
    computed data with no AI dependency."""
    if not rows:
        if not title:
            return "<div class='for-muted'>No rostered players carry an injury designation.</div>"
        return (
            "<div class='for-sec'><div class='for-sec-title'>Injury report</div>"
            "<div class='for-muted'>No rostered players carry an injury designation.</div></div>"
        )
    items = [_injury_row_html(r) for r in rows]
    grid = f"<ul class='for-inj-list for-inj-grid'>{''.join(items)}</ul>"
    if not title:
        return grid
    return (
        "<div class='for-sec'><div class='for-sec-title'>Injury report</div>"
        f"{grid}</div>"
    )


def _injury_card_html(rows: list[dict]) -> str:
    """Compact injury summary for the Season Hub card."""
    if not rows:
        return ""
    items = []
    for r in rows[:3]:
        meta = " · ".join(
            p for p in (r.get("body"), r.get("return_label")) if p
        )
        action = (
            f"<span class='for-inj-act'>{html.escape(str(r['action']))}</span>"
            if r.get("action") else ""
        )
        # Same two-line grammar as the modal's injury rows: the name
        # gets its own line, the pill + body/return meta sit under it.
        # The old single flex line squeezed the meta into a word-per-
        # line column next to a long pill (Kaedon, 2026-11-05).
        pill = (
            f"<span class='for-inj'>{html.escape(str(r.get('injury') or ''))}</span>"
            if r.get("injury") else ""
        )
        meta_inner = " ".join(
            x for x in (pill, html.escape(meta)) if x
        )
        meta_html = (
            f"<div class='for-inj-meta'>{meta_inner}</div>" if meta_inner else ""
        )
        items.append(
            "<li class='for-card-inj-row'>"
            "<div class='for-card-inj-main'>"
            f"<span class='for-inj-name'>{html.escape(str(r.get('name') or ''))}</span>"
            f"{meta_html}</div>"
            + action
            + "</li>"
        )
    more = ""
    if len(rows) > 3:
        more = (
            f"<span class='for-muted'>+{len(rows) - 3} more in the full report</span>"
        )
    return (
        "<div class='for-card-inj'><div class='for-card-inj-head'>"
        f"<span class='for-lbl'>Injuries</span>{more}</div>"
        f"<ul>{''.join(items)}</ul></div>"
    )


_POS_AVATAR_BG = {"QB": "#2563eb", "RB": "#1a7f4b", "WR": "#c2410c", "TE": "#7c3aed"}


def _pos_avatar(pos: str) -> str:
    p = html.escape(str(pos or "?").upper())
    bg = _POS_AVATAR_BG.get(str(pos or "").upper(), "#64748b")
    return f"<span class='for-avatar' style='background:{bg}'>{p}</span>"


def _pos_chip(pos: str) -> str:
    p = str(pos or "").upper()
    if p not in _POS_AVATAR_BG:
        return ""
    return f"<span class='for-pos-chip for-pos-{p.lower()}'>{html.escape(p)}</span>"


def _dot_pill(label: str, amber: bool = False) -> str:
    if not label:
        return ""
    cls = "for-dot for-dot-amber" if amber else "for-dot"
    return (
        f"<span class='for-pill'><span class='{cls}'></span>"
        f"{html.escape(label)}</span>"
    )


def _top_moves_html(data: dict, ai: dict) -> str:
    """Top Moves section: the deterministic ranked list when it exists,
    else the model's single top move after the code-level guard. The QB
    note (covered or real hole) renders under the list either way."""
    moves = data.get("top_moves") or []
    note = data.get("qb_note") or {}
    note_html = ""
    if note.get("lead"):
        note_html = (
            "<div class='for-covered'>"
            f"<strong>{html.escape(str(note['lead']))}</strong> "
            f"<span class='for-muted'>{html.escape(str(note.get('text') or ''))}</span></div>"
        )
    if moves:
        cards = []
        for i, m in enumerate(moves, start=1):
            why = (
                f"<div class='for-move-why'>{html.escape(str(m.get('why') or ''))}</div>"
                if m.get("why") else ""
            )
            cards.append(
                "<div class='for-move-card'>"
                f"<div class='for-move-rank'>{i}</div>"
                "<div class='for-move-main'>"
                f"<div class='for-move-line'>{html.escape(str(m.get('line') or ''))}</div>"
                f"{why}</div>"
                f"<span class='for-move-type'>{html.escape(str(m.get('type') or ''))}</span>"
                "</div>"
            )
        return (
            "<div class='for-sec'><div class='for-sec-title'>Top moves</div>"
            "<div class='for-sec-sub'>Ranked by what actually improves your starting lineup. "
            "Every add names its drop.</div>"
            f"<div class='for-moves-list'>{''.join(cards)}</div>{note_html}</div>"
        )
    raw_move = str(ai.get("top_move") or "")
    if raw_move and _ai_top_move_ok(raw_move, data):
        return (
            "<div class='for-sec'><div class='for-sec-title'>Top move</div>"
            f"<div class='for-card-move'><div>{html.escape(raw_move)}</div></div>"
            f"{note_html}</div>"
        )
    if note_html:
        return f"<div class='for-sec'>{note_html}</div>"
    return ""


def render_front_office_card_html(data: dict, ai: dict) -> str:
    """Condensed summary for the Season Hub card (redesign v10):
    posture chip + headline, one meta line, Team Grade box with the
    shared rooms strip, Roster Intel box, one health line, tight Top
    Move, quiet week-result row. No key tiles, no verdict stamp."""
    verdict = ai.get("verdict")
    headline = html.escape(str(ai.get("headline") or ""))
    _moves = data.get("top_moves") or []
    top_why = ""
    if _moves:
        top_move = html.escape(str(_moves[0].get("line") or ""))
        top_why = html.escape(str(_moves[0].get("why") or ""))
    elif _ai_top_move_ok(str(ai.get("top_move") or ""), data):
        top_move = html.escape(str(ai.get("top_move") or ""))
    else:
        top_move = ""
    week = data.get("week")
    week_lbl = f"Week {week}" if week else ""
    team = html.escape(str(data.get("team_name") or ""))

    chip = _posture_chip(verdict)
    sub = f"{team}" if team else ""
    if week_lbl:
        sub = f"{sub} · {week_lbl}" if sub else week_lbl
    # Headline is full-width and left-aligned; the posture chip rides
    # inline on the team/week line under it, never in its own column.
    subrow = ""
    if chip or sub:
        subrow = (
            "<div class='for-card-subrow'>"
            + (chip or "")
            + (f"<span class='for-card-sub'>{sub}</span>" if sub else "")
            + "</div>"
        )
    mast_main = ""
    if headline or subrow:
        mast_main = (
            "<div class='for-card-mast-main'>"
            + (f"<div class='for-card-headline'>{headline}</div>" if headline else "")
            + subrow
            + "</div>"
        )
    verdict_block = (
        f"<div class='for-card-verdict'>{mast_main}</div>"
        if mast_main else ""
    )

    # Meta line: only present fields, one muted line.
    meta_bits: list[str] = []
    if data.get("record"):
        meta_bits.append(html.escape(str(data["record"])))
    if data.get("points_for") is not None:
        try:
            meta_bits.append(f"{float(data['points_for']):g} points scored")
        except (TypeError, ValueError):
            meta_bits.append(f"{html.escape(str(data['points_for']))} points scored")
    pct = data.get("playoff_pct")
    pct_label = "playoff odds"
    if data.get("playoffs_started") and data.get("title_pct") is not None:
        pct = data.get("title_pct")
        pct_label = "title odds"
    if pct is not None:
        try:
            float(pct)
            meta_bits.append(f"{_fmt_playoff_pct_display(pct)}% {pct_label}")
        except (TypeError, ValueError):
            pass
    meta_html = (
        f"<div class='for-card-meta'>{' · '.join(meta_bits)}</div>"
        if meta_bits else ""
    )

    # Team Grade box: overall letter + shared rooms strip.
    grades = data.get("grades") or []
    tgrade_html = ""
    if grades:
        strip_data = dict(data)
        strip_data["verdict"] = verdict
        overall = _overall_grade(grades)
        build_label = (
            str(data.get("direction") or "").replace("_", " ").title()
            or (str(verdict).title() if verdict else "")
        )
        build_html = (
            f"<div class='for-tgrade-sub'>{html.escape(build_label)} build</div>"
            if build_label else ""
        )
        tgrade_html = (
            "<div class='for-tgrade'>"
            "<div class='for-tgrade-main'>"
            f"<span class='for-tgrade-letter'>{html.escape(overall)}</span>"
            "<div><span class='for-lbl'>Team Grade</span>"
            f"{build_html}</div></div>"
            f"{_rooms_strip_html(strip_data, hero=False, include_team=False)}"
            "</div>"
        )

    # Roster Intel box: first 4 lines as label + one-line summary rows.
    intel_html = ""
    intel = _intel_lines(data, ai)[:4]
    if intel:
        rows = "".join(
            "<div class='for-intel-row'>"
            f"<span class='for-intel-label'>{html.escape(ln['label'])}</span>"
            f"<span class='for-intel-summary'>{html.escape(ln['summary'])}</span>"
            "</div>"
            for ln in intel
        )
        intel_html = f"<div class='for-intel-box'>{rows}</div>"

    health_html = _card_health_line(data.get("injury_rows") or [])

    move_html = ""
    if top_move:
        why_html = (
            f"<div class='for-move-why for-card-move-why'>{top_why}</div>"
            if top_why else ""
        )
        move_html = (
            "<div class='for-card-move'>"
            "<div class='for-move-main'>"
            "<span class='for-lbl'>Top move</span>"
            f"<div class='for-move-txt'>{top_move}</div>{why_html}</div>"
            "<span class='for-move-arrow' aria-hidden='true'>→</span></div>"
        )

    # Quiet week-result row (playoff odds already live in the meta line).
    lw = data.get("last_week") or {}
    week_row = ""
    if lw.get("result") and lw.get("pf") is not None:
        pa = lw.get("pa")
        score_txt = f"{lw['pf']}-{pa}" if pa is not None else f"{lw['pf']}"
        week_row = _fo_row(
            f"Week {lw.get('week')} result",
            side=f"{lw['result']} {score_txt}",
            note=f"vs {lw['opponent']}" if lw.get("opponent") else "",
        )
        week_row = week_row.replace(
            "class='for-drow'", "class='for-drow for-drow-quiet'", 1)

    return f"""
    <div class='for-card-summary'>
      {verdict_block}
      {meta_html}
      {tgrade_html}
      {intel_html}
      {health_html}
      {move_html}
      {week_row}
      <button type='button' class='for-view-full' id='forViewFullBtn'>View full report →</button>
    </div>
    """


def _grades_html(grades: list[dict]) -> str:
    cards = []
    for g in grades:
        pct = 100.0 * (g["of"] - g["rank"]) / max(g["of"] - 1, 1) if g["of"] > 1 else 50.0
        letter = str(g["grade"]).lower()
        cards.append(
            f"<div class='for-grade-card for-grade-{html.escape(letter)}'>"
            f"<div class='for-grade-pos'>{html.escape(g['pos'])}</div>"
            f"<div class='for-grade-letter'>{html.escape(g['grade'])}</div>"
            f"<div class='for-grade-rank'>{g['rank']} of {g['of']}</div>"
            f"<div class='for-grade-bar'><span style='width:{pct:.0f}%'></span></div>"
            f"</div>"
        )
    return f"<div class='for-grades'>{''.join(cards)}</div>"


def _roster_table_html(rows: list[dict]) -> str:
    body = []
    for r in rows:
        age = "" if r.get("age") in (None, "") else f"{float(r['age']):.1f}".rstrip("0").rstrip(".")
        inj = ""
        if r.get("injury"):
            label = str(r["injury"])
            wo = r.get("weeks_out_label") or _fmt_weeks_out(r.get("weeks_out"))
            if wo:
                label = f"{label} · {wo}"
            inj = f" <span class='for-inj'>{html.escape(label)}</span>"
        body.append(
            "<tr>"
            f"<td class='for-td-name'>{html.escape(r['name'])}{inj}</td>"
            f"<td>{html.escape(r['position'])}</td>"
            f"<td>{html.escape(r['team'])}</td>"
            f"<td class='for-td-num'>{age}</td>"
            f"<td class='for-td-num'>{r['value']:g}</td>"
            f"<td>{html.escape(r['pos_rank_label'])}</td>"
            f"<td><span class='for-role for-role-{r['role'].lower()}'>{r['role']}</span></td>"
            f"<td class='for-td-num'>{_fmt_trend(r.get('trend_7d'))}</td>"
            "</tr>"
        )
    return (
        "<div class='for-table-wrap'><table class='for-table'>"
        "<thead><tr><th>Player</th><th>Pos</th><th>Team</th><th>Age</th>"
        "<th>Value</th><th>Pos rank</th><th>Role</th><th>Trend</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _changes_html(data: dict) -> str:
    moves = []
    lw = data.get("last_week") or {}
    score_html = ""
    if lw.get("result"):
        opp = f" vs {html.escape(lw['opponent'])}" if lw.get("opponent") else ""
        pa = lw.get("pa")
        score = f"{lw['pf']}-{pa}" if pa is not None else f"{lw['pf']}"
        _res = str(lw["result"]).upper()
        badge = (
            "for-score-w" if _res.startswith("W")
            else "for-score-l" if _res.startswith("L")
            else "for-score-t"
        )
        score_html = (
            "<div class='for-score-row'>"
            f"<span class='{badge}'>{html.escape(str(lw['result']))}</span>"
            f"<span><strong>Week {lw['week']}</strong> {html.escape(str(score))}"
            f"<span class='for-muted'>{opp}</span></span>"
            "</div>"
        )
    ups = [_move_row(m, up=True) for m in data.get("risers_7d") or []]
    downs = [_move_row(m, up=False) for m in data.get("fallers_7d") or []]
    if not score_html and not ups and not downs:
        return ""
    cols = []
    if ups:
        cols.append(
            "<div class='for-moves-col'><div class='for-moves-col-title for-up'>Risers</div>"
            f"<ul class='for-moves'>{''.join(ups)}</ul></div>"
        )
    if downs:
        cols.append(
            "<div class='for-moves-col'><div class='for-moves-col-title for-down'>Fallers</div>"
            f"<ul class='for-moves'>{''.join(downs)}</ul></div>"
        )
    moves_html = f"<div class='for-two-col for-moves-cols'>{''.join(cols)}</div>" if cols else ""
    # The rank these movers are measured on is the league's own value
    # model: call it dynasty only in dynasty leagues.
    fmt_word = "" if str(data.get("scoring_type") or "").lower() == "redraft" else "dynasty "
    return (
        "<div class='for-sec'><div class='for-sec-title'>Since last week</div>"
        f"{score_html}{moves_html}"
        f"<div class='for-sec-note'>Spots gained or lost in {fmt_word}trade-value rank vs 7 days ago.</div>"
        "</div>"
    )


def _move_row(m: dict, up: bool) -> str:
    delta = abs(m["trend_7d"]) if m.get("trend_7d") is not None else 0
    cls = "for-up" if up else "for-down"
    arrow = "&#9650;" if up else "&#9660;"
    name = html.escape(m["name"])
    pid = str(m.get("id") or "")
    if pid:
        name_html = (
            f"<span class='player-clickable' data-player-id='{html.escape(pid, quote=True)}'"
            f" data-player-name='{html.escape(m['name'], quote=True)}'><strong>{name}</strong></span>"
        )
    else:
        name_html = f"<strong>{name}</strong>"
    return (
        "<li class='for-move'>"
        f"<span class='for-move-delta {cls}'>{arrow} {delta:g}</span>"
        f"<span class='for-move-body'>{name_html}"
        f"<span class='for-muted'> {html.escape(m['position'])}</span></span>"
        "</li>"
    )


def _swap_player_row(p: dict) -> str:
    inj = (
        f" <span class='for-inj'>{html.escape(str(p['injury']))}</span>"
        if p.get("injury") else ""
    )
    age = f" · age {p['age']}" if p.get("age") not in (None, "") else ""
    return (
        "<div class='for-swap-player'>"
        f"{_pos_avatar(p.get('position'))}"
        f"<span class='for-swap-name'>{html.escape(str(p.get('name') or ''))}</span>{inj} "
        f"{_pos_chip(p.get('position'))}"
        f"<span class='for-swap-meta'>{html.escape(age)}</span>"
        f"<span class='for-swap-val'>{safe_float(p.get('value')):g}</span>"
        "</div>"
    )


def _trade_card_html(t: dict, trade_notes: dict) -> str:
    """One priced deal as a Swap card (the design Kaedon picked): the
    trade itself is the visual, Get and Give boxes with a swap arrow
    between them, then one footer line carrying fairness, the why, and
    the post-trade depth result. No label-row walls."""
    get = t["gets"][0]
    note = str(trade_notes.get(get["id"]) or "")
    why = note or str(t.get("why_they_say_yes") or "")
    if t.get("urgent") and t.get("urgent_reason"):
        why = f"Urgent: {t['urgent_reason']}. {why}".strip()
    alt = t.get("waiver_alternative") or {}
    if alt.get("name"):
        why = (why + f" Free alternative: {alt['name']} is on waivers.").strip()
    meta_bits = [
        str(x) for x in (t.get("partner_record"), t.get("partner_direction")) if x
    ]
    meta_html = (
        f" <span class='for-muted'>({html.escape(' · '.join(meta_bits))})</span>"
        if meta_bits else ""
    )
    tier = str(get.get("tier") or "")
    tier_html = ""
    if tier == "buy_low":
        tier_html = " <span class='for-tier-tag'>Buy-low</span>"
    elif tier == "elite":
        tier_html = " <span class='for-tier-tag'>Elite</span>"
    depth_html = ""
    if t.get("depth_warnings"):
        depth_html = (
            "<div class='for-swap-depth'>"
            f"{html.escape(str(t['depth_warnings'][0]))}</div>"
        )
    elif t.get("depth_checked"):
        depth_html = (
            "<div class='for-swap-depth'>After the trade: no new hole created.</div>"
        )
    get_rows = "".join(_swap_player_row(g) for g in t["gets"])
    give_rows = "".join(_swap_player_row(g) for g in t["gives"])
    return (
        "<div class='for-swap-card'>"
        "<div class='for-swap-head'>"
        f"<div class='for-swap-who'>With <strong>{html.escape(str(t.get('partner') or ''))}</strong>"
        f"{meta_html}{tier_html}</div>"
        f"{_dot_pill(str(t.get('acceptance_label') or ''), amber=(str(t.get('acceptance_label') or '') == 'Long shot'))}"
        "</div>"
        "<div class='for-swap-grid'>"
        f"<div class='for-swap-side for-swap-get'><div class='for-swap-lbl'>You get</div>{get_rows}</div>"
        "<div class='for-swap-arrow'><span>&#8596;</span></div>"
        f"<div class='for-swap-side for-swap-give'><div class='for-swap-lbl'>You give</div>{give_rows}</div>"
        "</div>"
        "<div class='for-swap-foot'>"
        f"{_dot_pill(str(t.get('fairness_label') or ''))}"
        f"<span class='for-swap-why'>{html.escape(why)}</span>"
        f"<a class='for-analyze-lite' href='{html.escape(str(t.get('analyzer_url') or ''), quote=True)}'>Analyze &rarr;</a>"
        "</div>"
        f"{depth_html}"
        "</div>"
    )


def _trade_targets_html(targets: list[dict], trade_notes: dict) -> str:
    if not targets:
        return ""
    cards = [_trade_card_html(t, trade_notes) for t in targets]
    return (
        "<div class='for-sec'><div class='for-sec-title'>Trade targets</div>"
        "<div class='for-sec-sub'>Ranked by fairness and how likely they are to say yes, "
        "not by player value. Every deal is checked so it does not leave you short at a position.</div>"
        f"<div class='for-targets'>{''.join(cards)}</div></div>"
    )


def _potential_trade_targets_html(potential: list[dict]) -> str:
    """Fallback trade section for when the suggestions engine prices no
    fair deal: name the players worth pursuing at the team's need
    positions, without an invented give side. With no targets at all,
    render the section with an explicit empty state (same contract as
    the Injury report section) instead of vanishing."""
    if not potential:
        return (
            "<div class='for-sec'><div class='for-sec-title'>Trade targets</div>"
            "<div class='for-muted'>No clear trade targets right now. "
            "No leaguemate surplus matches your needs at a fair price.</div></div>"
        )
    rows = []
    for p in potential:
        why, gap_start = _potential_why(p)
        note = why + (f" {gap_start}" if gap_start else "")
        sub_bits = [str(p.get("position") or ""), str(p.get("partner") or "")]
        if p.get("injury"):
            sub_bits.append(str(p["injury"]))
        rows.append(_fo_row(
            str(p.get("name") or ""),
            sub=" · ".join(b for b in sub_bits if b),
            tag=str(p.get("attainability") or ""),
            side=f"{safe_float(p.get('value')):g}",
            note=note,
        ))
        if p.get("build_url"):
            rows.append(
                f"<div class='for-drow-note'><a class='for-analyze-lite' "
                f"href='{html.escape(str(p['build_url']), quote=True)}'>Build around</a></div>"
            )
    return (
        "<div class='for-sec'><div class='for-sec-title'>Potential trade targets</div>"
        "<div class='for-sec-sub'>No fair priced deal yet. Ranked by how gettable they are, "
        "with the honest gap to fair.</div>"
        f"{''.join(rows)}</div>"
    )


def _potential_why(p: dict) -> tuple[str, str]:
    """(why, gap+start text) for a potential target, shared by the
    legacy prow card and the compact _fo_row section row."""
    pos = str(p.get("position") or "")
    rank = int(p.get("depth_rank") or 0)
    flex_n = int(p.get("flex_slots") or 0)
    flex_txt = f"{flex_n} flex spot{'s' if flex_n != 1 else ''}"
    if p.get("sole_starter"):
        why = (
            f"He is their only startable {pos}, so he does not move "
            f"without a {pos} going back."
        )
    elif p.get("is_surplus"):
        if flex_n:
            why = (
                f"{pos}{rank} on their team, outside their starting group "
                f"even with {flex_txt} filled. Startable depth at a position you need."
            )
        else:
            why = (
                f"{pos}{rank} on their team, behind their starters. "
                "Startable depth at a position you need."
            )
    elif rank:
        if flex_n and pos in ("RB", "WR", "TE"):
            why = (
                f"{pos}{rank} on their team. With {flex_txt}, he is in their "
                "starting group, so this takes a real package."
            )
        else:
            why = f"{pos}{rank} on their team. He starts for them, so this takes a real package."
    else:
        why = "Startable depth at a position you need."
    gap = int(p.get("gap_pct") or 0)
    gap_txt = ""
    if gap > 0:
        gap_txt = f" Your surplus package reaches about {gap}% of his value."
        if gap >= 75:
            gap_txt += " Close."
        elif gap < 65:
            gap_txt += " Not close enough to lead with."
    start = p.get("starting_point") or {}
    start_txt = ""
    if start.get("name") and gap > 0:
        start_txt = f" Start with {start['name']}"
        holes = p.get("partner_holes") or []
        if start.get("position") in holes:
            start_txt += f", where they are thin at {start['position']}"
        start_txt += "."
    return why, (gap_txt + start_txt).strip()


def _potential_row_html(p: dict) -> str:
    inj = (
        f" <span class='for-inj'>{html.escape(str(p['injury']))}</span>"
        if p.get("injury") else ""
    )
    pos = str(p.get("position") or "")
    why, gap_start = _potential_why(p)
    gap_txt = f" {gap_start}" if gap_start else ""
    attn = str(p.get("attainability") or "")
    build_btn = ""
    if p.get("build_url"):
        build_btn = (
            f"<a class='for-analyze for-prow-btn' "
            f"href='{html.escape(str(p['build_url']), quote=True)}'>Build around</a>"
        )
    return (
        "<div class='for-prow'>"
        f"{_pos_avatar(pos)}"
        "<div class='for-prow-main'>"
        f"<div class='for-prow-top'><span class='for-prow-name'>{html.escape(str(p.get('name') or ''))}</span>{inj} "
        f"{_pos_chip(pos)}"
        f"<span class='for-muted'>{safe_float(p.get('value')):g} · {html.escape(str(p.get('partner') or ''))}</span></div>"
        f"<div class='for-prow-sub'>{html.escape(why)}"
        f"<span class='for-muted'>{html.escape(gap_txt)}</span></div>"
        "</div>"
        f"<div class='for-prow-side'>{_dot_pill(attn, amber=(attn == 'Reach'))}{build_btn}</div>"
        "</div>"
    )


def _waivers_cuts_html(data: dict, ai: dict) -> str:
    """Waivers & cuts as shared _fo_row rows: adds, cuts, pairs."""
    wnotes = (ai or {}).get("waiver_notes") or {}
    rows: list[str] = []
    for w in data.get("waiver_targets") or []:
        sub_bits = [str(w.get("position") or ""), str(w.get("team") or "")]
        if w.get("pos_rank_label"):
            sub_bits.append(str(w["pos_rank_label"]))
        if w.get("injury"):
            sub_bits.append(str(w["injury"]))
        if w.get("stash_only"):
            sub_bits.append("IR stash only")
        notes = [
            str(x) for x in (
                wnotes.get(w.get("id")) if w.get("id") else "",
                w.get("why"), w.get("claim_guidance"),
                (f"Urgent: {w.get('urgent_reason')}" if w.get("urgent") else ""),
            ) if x
        ]
        rows.append(_fo_row(
            str(w.get("name") or ""),
            sub=", ".join(b for b in sub_bits if b),
            side="Add", note=" ".join(notes),
        ))
    for c in data.get("cut_candidates") or []:
        try:
            val = f"{float(c.get('value') or 0):g}"
        except (TypeError, ValueError):
            val = str(c.get("value") or "")
        rows.append(_fo_row(
            str(c.get("name") or ""),
            sub=f"{c.get('position') or ''} · value {val}",
            side="Cut",
        ))
    for p in data.get("drop_add_pairs") or []:
        drop = p.get("drop") or {}
        add = p.get("add") or {}
        rows.append(_fo_row(
            f"Drop {drop.get('name') or ''} → Add {add.get('name') or ''}",
            sub=f"{drop.get('position') or ''} → {add.get('position') or ''}",
            side="Swap",
        ))
    if not rows:
        return ""
    return (
        "<div class='for-sec'><div class='for-sec-title'>Waivers and cuts</div>"
        f"{''.join(rows)}</div>"
    )


def _watch_text(data: dict) -> str:
    """The Watch line for the board's hold box: a questionable starter
    at a non-QB position. QB questionables are already covered by the
    QB note; a questionable starter needs no move unless he is ruled
    out, and the fill-in is the best healthy BENCH player at the
    position.

    Starter means the actual starting lineup (injury-row ``is_starter``
    / the report's ``starter_ids``), not the value-based role: the old
    role check let the fill-in pool include every rostered player at
    the position, so the brief named Jaxon Smith-Njigba, already a
    starter, as Christian Watson's fill-in, when the real plug was
    bench DJ Moore. Hand-built data with neither stamp falls back to
    the value role on both sides, as before."""
    roster_rows = data.get("roster_rows") or []
    starter_ids = {str(x) for x in (data.get("starter_ids") or [])}

    def _is_starter(row: dict) -> bool:
        if "is_starter" in row:
            return bool(row.get("is_starter"))
        if starter_ids:
            return str(row.get("id")) in starter_ids
        return row.get("role") == "Starter"

    try:
        _week = int(data.get("week") or 0)
    except (TypeError, ValueError):
        _week = 0

    def _on_bye(row: dict) -> bool:
        # A fill-in on bye this week is not a fill-in (audit
        # 2026-12-11): the old line named him anyway and said no
        # move was needed, leaving a zero in the lineup.
        if not _week:
            return False
        try:
            return int(row.get("bye_week") or 0) == _week
        except (TypeError, ValueError):
            return False

    for r in data.get("injury_rows") or []:
        if _inj_canonical(str(r.get("injury") or "")) != "QUESTIONABLE":
            continue
        pos = str(r.get("position") or "").upper()
        if not pos or pos == "QB" or not _is_starter(r):
            continue
        fills = [
            b for b in roster_rows
            if str(b.get("position") or "").upper() == pos
            and str(b.get("id")) != str(r.get("id"))
            and not _is_starter(b)
            and not _is_serious_designation(b.get("injury"))
            and _inj_canonical(str(b.get("injury") or "")) != "QUESTIONABLE"
            and not _on_bye(b)
        ]
        if fills:
            fill = _fill_pick(fills, ctx={
                "season": data.get("season"),
                "current_week": data.get("week"),
                "raw_scoring_settings": data.get("raw_scoring_settings"),
            })
            return (
                f"<strong>{html.escape(str(r.get('name') or ''))} ({pos}) questionable.</strong> "
                f"No {pos} move unless he is ruled out. "
                f"Your {fill.get('name')} is the fill-in if he sits."
            )
        return (
            f"<strong>{html.escape(str(r.get('name') or ''))} ({pos}) questionable.</strong> "
            f"No healthy {pos} fill-in is available on your bench, so a "
            f"{pos} move IS needed if he is ruled out."
        )
    return ""


def _hold_watch_html(data: dict, ai: dict) -> str:
    """Hold / Watch / Alert rows under the decision board. The QB note
    renders as Hold when the room is covered and as an Alert when there
    is a real hole; the model's GM alert only appears here when it has
    something to say (it used to sit at the very bottom of the modal)."""
    rows = []
    note = data.get("qb_note") or {}
    if note.get("lead"):
        tag = "Hold" if note.get("covered") else "Alert"
        rows.append(
            "<div class='for-holdrow'>"
            f"<span class='for-holdtag'>{tag}</span>"
            f"<span><strong>{html.escape(str(note['lead']))}</strong> "
            f"{html.escape(str(note.get('text') or ''))}</span></div>"
        )
    watch = _watch_text(data)
    if watch:
        rows.append(
            "<div class='for-holdrow'>"
            f"<span class='for-holdtag'>Watch</span><span>{watch}</span></div>"
        )
    gm_alert = _validate_gm_alert(ai.get("gm_alert"), data)
    if gm_alert:
        rows.append(
            "<div class='for-holdrow'>"
            "<span class='for-holdtag'>Alert</span>"
            f"<span>{html.escape(gm_alert)}</span></div>"
        )
    if not rows:
        return ""
    return f"<div class='for-holdbox'>{''.join(rows)}</div>"


def _move_evidence_html(move: dict, data: dict, ai: dict) -> str:
    """The evidence that lives inside a board move (v3): each move
    carries the rows or cards its call rests on, so nothing below the
    board has to be re-read to act on it."""
    kind = move.get("kind")
    rows_by_id = {
        str(r.get("id") or ""): r for r in data.get("injury_rows") or []
    }
    if kind == "ir":
        r = rows_by_id.get(str(move.get("injury_id") or ""))
        if not r:
            return ""
        return f"<ul class='for-inj-list'>{_injury_row_html(r)}</ul>"
    if kind == "waiver":
        add, drop = move.get("add") or {}, move.get("drop") or {}
        notes = ai.get("waiver_notes") or {}
        note = str(notes.get(str(add.get("id") or "")) or "") or str(add.get("claim_guidance") or "")
        rank = f" · {html.escape(str(add['pos_rank_label']))}" if add.get("pos_rank_label") else ""
        team = f", {html.escape(str(add['team']))}" if add.get("team") else ""
        a_inj = (
            f" <span class='for-inj'>{html.escape(str(add['injury']))}</span>"
            if add.get("injury") else ""
        )
        a_stash = (
            " <span class='for-lbl-inline'>IR stash only</span>"
            if add.get("stash_only") else ""
        )
        note_html = f"<div class='for-pick-note'>{html.escape(note)}</div>" if note else ""
        items = [
            "<li class='for-pick'>"
            "<span class='for-pick-badge for-add'>+</span>"
            f"<div class='for-pick-body'><strong>{html.escape(str(add.get('name') or ''))}</strong>{a_inj}{a_stash} "
            f"<span class='for-muted'>{html.escape(str(add.get('position') or ''))}{team} · value {safe_float(add.get('value')):g}{rank}</span>"
            f"{note_html}</div></li>"
        ]
        if drop.get("name"):
            label = "Fallback drop" if move.get("dep") else "Drop"
            d_note = (
                "<div class='for-pick-note'>Only if the IR move is skipped "
                "and no bench spot is open.</div>" if move.get("dep") else ""
            )
            items.append(
                "<li class='for-pick'>"
                "<span class='for-pick-badge for-cut'>&minus;</span>"
                f"<div class='for-pick-body'><strong>{label}: {html.escape(str(drop.get('name') or ''))}</strong> "
                f"<span class='for-muted'>{html.escape(str(drop.get('position') or ''))} · value {safe_float(drop.get('value')):g}</span>"
                f"{d_note}</div></li>"
            )
        return f"<ul class='for-picklist'>{''.join(items)}</ul>"
    if kind == "trade":
        targets = data.get("trade_targets") or []
        idx = int(move.get("target_index") or 0)
        if idx >= len(targets):
            return ""
        out = _trade_card_html(targets[idx], ai.get("trade_notes") or {})
        pb = move.get("plan_b_index")
        if pb is not None and int(pb) < len(targets):
            t2 = targets[int(pb)]
            get2 = (t2.get("gets") or [{}])[0]
            pos2 = str(get2.get("position") or "")
            out += (
                "<div class='for-prow' style='margin-top:10px'>"
                f"{_pos_avatar(pos2)}"
                "<div class='for-prow-main'>"
                f"<div class='for-prow-top'><span class='for-prow-name'>Plan B: {html.escape(str(get2.get('name') or ''))}</span> "
                f"{_pos_chip(pos2)}"
                f"<span class='for-muted'>{safe_float(get2.get('value')):g} · {html.escape(str(t2.get('partner') or ''))}</span></div>"
                "<div class='for-prow-sub'>If the offer above is declined. "
                f"<span class='for-muted'>{html.escape(str(t2.get('why_they_say_yes') or ''))}</span></div>"
                "</div>"
                f"<div class='for-prow-side'>{_dot_pill(str(t2.get('acceptance_label') or ''), amber=(str(t2.get('acceptance_label') or '') == 'Long shot'))}"
                f"{_dot_pill(str(t2.get('fairness_label') or ''))}</div>"
                "</div>"
            )
        return out
    if kind == "potential":
        potential = data.get("potential_trade_targets") or []
        rows = [
            _potential_row_html(potential[i])
            for i in (move.get("potential_indices") or [0])
            if int(i) < len(potential)
        ]
        return f"<div class='for-targets'>{''.join(rows)}</div>" if rows else ""
    if kind == "lineup":
        ids = move.get("detail_injury_ids") or [move.get("injury_id")]
        items = [
            _injury_row_html(rows_by_id[str(i)])
            for i in ids if str(i) in rows_by_id
        ]
        if not items:
            return ""
        out = f"<ul class='for-inj-list for-inj-grid'>{''.join(items)}</ul>"
        opp = data.get("opponent_injuries") or {}
        if opp.get("entries"):
            out += (
                "<div class='for-opp-inj'><span class='for-lbl-inline'>Opponent missing</span> "
                f"{html.escape(str(opp.get('line') or ''))}</div>"
            )
        return out
    return ""


def _decision_board_html(data: dict, ai: dict) -> str:
    """The 'Do this first' board at the top of the modal (v3, approved
    2026-10-23): sequenced decision moves with timing pills, dependency
    tags, After lines, and their evidence in place. Returns '' when
    there are no decision moves, and the caller falls back to the
    legacy report layout."""
    moves = data.get("decision_moves") or []
    if not moves:
        return ""
    cards = []
    for m in moves:
        dep = (
            f"<span class='for-dep'>{html.escape(str(m['dep']))}</span>"
            if m.get("dep") else ""
        )
        why = (
            f"<div class='for-decide-why'>{html.escape(str(m['why']))}</div>"
            if m.get("why") else ""
        )
        after = (
            f"<div class='for-after'><strong>After this:</strong> "
            f"{html.escape(str(m['after']))}</div>"
            if m.get("after") else ""
        )
        timing = str(m.get("timing") or "")
        when_cls = "for-when" if timing in ("Before waivers", "Before Sunday") else "for-when soon"
        evidence = _move_evidence_html(m, data, ai)
        detail = ""
        if evidence:
            detail = (
                "<details class='for-detail' open>"
                "<summary><span>Evidence</span></summary>"
                f"<div class='for-detail-body'>{evidence}</div></details>"
            )
        cards.append(
            "<div class='for-decide-row'>"
            f"<div class='for-decide-rank'>{int(m.get('rank') or 0)}</div>"
            "<div class='for-decide-main'>"
            f"<div class='for-decide-line'>{html.escape(str(m.get('line') or ''))}{dep}</div>"
            f"{why}{after}</div>"
            "<div class='for-decide-side'>"
            f"<span class='{when_cls}'>{html.escape(timing)}</span>"
            "</div>"
            f"{detail}"
            "</div>"
        )
    n = len(cards)
    return (
        "<div class='for-decide' id='forBoard'>"
        "<div class='for-decide-head'><div class='for-decide-title'>Do this first</div>"
        f"<span class='for-pill'><span class='for-dot'></span>{n} move{'s' if n != 1 else ''}, in order</span></div>"
        "<div class='for-decide-sub'>In deadline order. The evidence for each move is inside it. "
        "Nothing below this board asks you to decide anything.</div>"
        f"<div class='for-decide-list'>{''.join(cards)}</div>"
        f"{_hold_watch_html(data, ai)}"
        "</div>"
    )


def _playoff_path_html(data: dict) -> str:
    """The Playoff Path section: deterministic stakes under the moves.
    Renders '' unless build_front_office_data produced the block (the
    scenarios window is open and the sim row was warm), so out-of-window
    reports are byte-identical to before."""
    pp = data.get("playoff_path") or {}
    if not pp:
        return ""
    bits = []
    if pp.get("seed"):
        bits.append(f"Seed {int(pp['seed'])}")
    if pp.get("playoff_pct") is not None:
        bits.append(f"{_fmt_playoff_pct_display(pp['playoff_pct'])}% playoff odds")
    if pp.get("bye_pct") is not None:
        bits.append(f"{_fmt_playoff_pct_display(pp['bye_pct'])}% bye odds")
    magic = pp.get("magic_number")
    if isinstance(magic, int) and magic >= 1:
        bits.append(f"Magic number {magic}")
    if pp.get("can_clinch_this_week"):
        bits.append("Can clinch this week")
    elif pp.get("earliest_clinch_week"):
        bits.append(f"Earliest clinch: Week {int(pp['earliest_clinch_week'])}")
    if pp.get("summary"):
        bits.append(str(pp["summary"]))
    posture_line = " · ".join(bits)
    rows = [_fo_row(
        "Playoff odds" if pp.get("playoff_pct") is not None else "Playoff path",
        side=f"Seed {int(pp['seed'])}" if pp.get("seed") else "",
        note=posture_line,
    )]
    stakes = pp.get("stakes") or {}
    if stakes.get("fork"):
        fork_bits = [
            f"{f['label']} {_fmt_playoff_pct_display(f['if_win'])}% with a win, "
            f"{_fmt_playoff_pct_display(f['if_lose'])}% with a loss"
            for f in stakes["fork"]
        ]
        rows.append(_fo_row(
            "This week",
            sub=f"vs {stakes['opponent']}" if stakes.get("opponent") else "",
            note=" · ".join(fork_bits),
        ))
    for g in pp.get("root_for") or []:
        rows.append(_fo_row(
            f"Root for {g.get('root_name') or ''}",
            sub=f"over {g.get('other_name') or ''}",
            side=f"{_fmt_playoff_pct_display(g.get('root_pct'))}%",
            side_small=f"vs {_fmt_playoff_pct_display(g.get('other_pct'))}%",
            note=(
                f"your odds go {_fmt_playoff_pct_display(g.get('root_pct'))}% vs "
                f"{_fmt_playoff_pct_display(g.get('other_pct'))}%"),
        ))
    return (
        "<section class='for-msec' id='forPlayoff'>"
        "<div class='for-sec-title'>Playoff picture</div>"
        f"<div id='forPlayoffPath'>{''.join(rows)}</div>"
        "</section>"
    )


def _reference_html(data: dict, grades_html: str, roster_html: str,
                    injury_grid_html: str, opp_html: str) -> str:
    """The Reference section under the board (v3): grades in the open,
    the full injury report and roster behind collapsed bars. Nothing
    here asks for a decision."""
    inj_rows = data.get("injury_rows") or []
    roster_rows = data.get("roster_rows") or []
    # Count LINEUP starters (is_starter, stamped from the roster's
    # actual starters), not the value-based role: a flagged starter
    # below the value threshold (Lock, Kincaid) used to leave this at
    # 0 while the same report flagged both (iteration 2, item 6).
    starters_flagged = sum(1 for r in inj_rows if r.get("is_starter"))
    inj_summary = (
        f"{len(inj_rows)} player{'s' if len(inj_rows) != 1 else ''}"
        + (f", {starters_flagged} starter{'s' if starters_flagged != 1 else ''} flagged"
           if inj_rows else "")
        + ". The rows behind the board moves are inside those moves."
    )
    bars = (
        "<details class='for-collapse-wrap'>"
        "<summary class='for-collapse'><span><strong>Injury report</strong> "
        f"<span class='for-muted'>· {html.escape(inj_summary)}</span></span>"
        "<span class='for-act'>Show all</span></summary>"
        f"<div class='for-collapse-body'>{opp_html}{injury_grid_html}</div></details>"
        "<details class='for-collapse-wrap'>"
        "<summary class='for-collapse'><span><strong>Roster</strong> "
        f"<span class='for-muted'>· {len(roster_rows)} players</span></span>"
        "<span class='for-act'>Show table</span></summary>"
        f"<div class='for-collapse-body'>{roster_html}</div></details>"
    )
    return (
        "<div class='for-sec' id='forReference'>"
        "<div class='for-sec-head'><div class='for-sec-title'>Reference</div>"
        "<span class='for-xref soft'>Nothing to decide</span></div>"
        f"{grades_html}{bars}"
        "</div>"
    )


def _decision_tight_html(data: dict, ai: dict) -> str:
    """Top Move section body for the unified layout: decision moves as
    tight cards (24px rank tile, line, why, timing side) with NO
    <details> evidence, plus the hold/watch box. '' when no moves."""
    moves = data.get("decision_moves") or []
    if not moves:
        return ""
    cards = []
    for m in moves:
        dep = (
            f" <span class='for-dep'>{html.escape(str(m['dep']))}</span>"
            if m.get("dep") else ""
        )
        why = (
            f"<div class='for-decide-why'>{html.escape(str(m['why']))}</div>"
            if m.get("why") else ""
        )
        after = (
            f"<div class='for-after'><strong>After this:</strong> "
            f"{html.escape(str(m['after']))}</div>"
            if m.get("after") else ""
        )
        timing = str(m.get("timing") or "")
        when_cls = (
            "for-when" if timing in ("Before waivers", "Before Sunday")
            else "for-when soon"
        )
        cards.append(
            "<div class='for-decide-row for-decide-tight'>"
            f"<div class='for-decide-rank for-rank-sm'>{int(m.get('rank') or 0)}</div>"
            "<div class='for-decide-main'>"
            f"<div class='for-decide-line'>{html.escape(str(m.get('line') or ''))}{dep}</div>"
            f"{why}{after}</div>"
            "<div class='for-decide-side'>"
            f"<span class='{when_cls}'>{html.escape(timing)}</span>"
            "</div></div>"
        )
    n = len(cards)
    return (
        "<div class='for-decide' id='forBoard'>"
        "<div class='for-decide-head'><div class='for-decide-title'>Do this first</div>"
        f"<span class='for-pill'><span class='for-dot'></span>{n} move{'s' if n != 1 else ''}, in order</span></div>"
        "<div class='for-decide-sub'>In deadline order.</div>"
        f"<div class='for-decide-list'>{''.join(cards)}</div>"
        f"{_hold_watch_html(data, ai)}"
        "</div>"
    )


def render_front_office_report_html(data: dict, ai: dict) -> str:
    """Full modal report (redesign v10): ONE unified layout for both
    the board and no-board cases. Hero (navy, rooms strip) -> quick
    nav -> Top move, Roster Intel, Trade targets, Waivers, Position
    rooms, Playoff picture, Since last week, Health, then the roster
    table collapsed at the very end."""

    verdict = ai.get("verdict")
    headline = html.escape(str(ai.get("headline") or ""))
    posture = html.escape(str(ai.get("posture") or ""))
    team = html.escape(str(data.get("team_name") or "Front Office Report"))
    week = data.get("week")
    rec = data.get("record")
    pct = data.get("playoff_pct")

    changes_html = _changes_html(data)
    if data.get("trade_deadline_passed"):
        targets_inner = (
            "<div class='for-sec'><div class='for-sec-title'>Trade targets</div>"
            "<div class='for-muted'>The trade deadline has passed in this league, "
            "so no trades are suggested.</div></div>"
        )
    else:
        targets_inner = _trade_targets_html(
            data.get("trade_targets") or [], ai.get("trade_notes") or {})
        if not targets_inner:
            targets_inner = _potential_trade_targets_html(
                data.get("potential_trade_targets") or [])
    waivers_inner = _waivers_cuts_html(data, ai)
    roster_html = _roster_table_html(data.get("roster_rows") or [])

    opp = data.get("opponent_injuries") or {}
    opp_html = ""
    if opp.get("entries"):
        opp_html = (
            "<div class='for-opp-inj'><span class='for-lbl-inline'>Opponent missing</span> "
            f"{html.escape(str(opp.get('line') or ''))}</div>"
        )

    # Top move: tight decision cards, else the legacy top-moves block;
    # the GM alert rides at the end of this section (in the hold box
    # on the board path, as a compact alert row on the fallback path).
    tight = _decision_tight_html(data, ai)
    if tight:
        top_inner = tight
    else:
        top_inner = _top_moves_html(data, ai)
        gm_alert = _validate_gm_alert(ai.get("gm_alert"), data)
        if gm_alert:
            top_inner += (
                "<div class='for-holdbox'><div class='for-holdrow'>"
                "<span class='for-holdtag'>Alert</span>"
                f"<span>{html.escape(gm_alert)}</span></div></div>"
            )
    top_section = (
        f"<section class='for-msec' id='forTopMove'>{top_inner}</section>"
        if top_inner else ""
    )
    intel_section = _roster_intel_html(data, ai)
    trades_section = (
        f"<section class='for-msec' id='forTrades'>{targets_inner}</section>"
    )
    waivers_section = (
        f"<section class='for-msec' id='forWaivers'>{waivers_inner}</section>"
        if waivers_inner else ""
    )
    strip_data = dict(data)
    strip_data["verdict"] = verdict
    rooms_strip = _rooms_strip_html(strip_data, hero=False)
    rooms_section = (
        "<section class='for-msec' id='forRooms'>"
        "<div class='for-sec-title'>Position rooms</div>"
        f"{rooms_strip}</section>"
        if rooms_strip else ""
    )
    path_section = _playoff_path_html(data)
    lastweek_section = (
        f"<section class='for-msec' id='forLastWeek'>{changes_html}</section>"
        if changes_html else ""
    )
    health_section = _health_html(data, opp_html)

    roster_rows = data.get("roster_rows") or []
    roster_details = ""
    if roster_rows:
        roster_details = (
            "<details class='for-collapse-wrap'>"
            "<summary class='for-collapse'><span><strong>Roster</strong> "
            f"<span class='for-muted'>· {len(roster_rows)} players</span></span>"
            "<span class='for-act'>Show table</span></summary>"
            f"<div class='for-collapse-body'>{roster_html}</div></details>"
        )

    # Quick nav: only sections that rendered, in page order.
    nav_items = []
    if top_section:
        nav_items.append(("forTopMove", "Top move"))
    if intel_section:
        nav_items.append(("forIntel", "Roster intel"))
    nav_items.append(("forTrades", "Trade targets"))
    if waivers_section:
        nav_items.append(("forWaivers", "Waivers"))
    if rooms_section:
        nav_items.append(("forRooms", "Position rooms"))
    if path_section:
        nav_items.append(("forPlayoff", "Playoff picture"))
    if lastweek_section:
        nav_items.append(("forLastWeek", "Since last week"))
    nav_items.append(("forHealth", "Health"))
    nav_html = (
        "<div class='for-quicknav for-jumpbar'>"
        + "".join(
            f"<button type='button' data-for-jump='{sid}' data-for-tab='1'>{label}</button>"
            for sid, label in nav_items
        )
        + "</div>"
    )

    # Hero: navy, team small, headline, plain meta line, light posture
    # chip, rooms strip (hero variant) at the bottom.
    meta_bits = []
    if week:
        meta_bits.append(f"Week {html.escape(str(week))}")
    if rec:
        meta_bits.append(html.escape(str(rec)))
    _hpct, _hlabel = pct, "playoff odds"
    if data.get("playoffs_started") and data.get("title_pct") is not None:
        _hpct, _hlabel = data.get("title_pct"), "title odds"
    if _hpct is not None:
        try:
            float(_hpct)
            meta_bits.append(f"{_fmt_playoff_pct_display(_hpct)}% {_hlabel}")
        except (TypeError, ValueError):
            pass
    if data.get("record_stamp"):
        meta_bits.append(f"Record {html.escape(str(data['record_stamp']))}")
    td = data.get("trade_deadline")
    if isinstance(td, dict):
        try:
            wl = int(td.get("weeks_remaining"))
        except (TypeError, ValueError):
            wl = None
        if wl is not None and wl >= 0:
            meta_bits.append(
                "Trade deadline: this week" if wl == 0
                else f"Trade deadline: {wl} wk" if wl == 1
                else f"Trade deadline: {wl} wks")
    meta_html = (
        f"<div class='for-hero-meta'>{' · '.join(meta_bits)}</div>"
        if meta_bits else ""
    )
    chip_html = _posture_chip(verdict, light=True)
    posture_html = (
        f"<p class='for-hero-posture'>{posture}</p>" if posture else ""
    )
    hero_strip = _rooms_strip_html(strip_data, hero=True)
    hero_strip_html = (
        f"<div class='for-hero-strip'>{hero_strip}</div>" if hero_strip else ""
    )
    headline_html = (
        f"<h3 class='for-headline for-hero-headline'>{headline}</h3>"
        if headline else ""
    )

    return f"""
    <div class='for-report'>
      <div class='for-hero'>
        <div class='for-hero-main'>
          <div class='for-hero-team'>{team}</div>
          {headline_html}
          {meta_html}
          {chip_html}{posture_html}
        </div>
        {hero_strip_html}
      </div>
      {nav_html}
      {top_section}
      {intel_section}
      {trades_section}
      {waivers_section}
      {rooms_section}
      {path_section}
      {lastweek_section}
      {health_section}
      {roster_details}
    </div>
    """


def _hero_chips_html(week, rec, pct, trade_deadline=None, record_stamp=None,
                     odds_label="playoff odds") -> str:
    """Small stat pills under the team name: week, record, playoff odds
    (title odds once the playoffs have started), trade deadline
    countdown."""
    chips = []
    if week:
        chips.append(f"<span class='for-chip'>Week {html.escape(str(week))}</span>")
    if rec:
        chips.append(f"<span class='for-chip'>{html.escape(str(rec))}</span>")
    if record_stamp:
        chips.append(
            f"<span class='for-chip'>Record {html.escape(str(record_stamp))}</span>")
    if pct is not None:
        try:
            float(pct)
            chips.append(
                f"<span class='for-chip for-chip-hot'>{_fmt_playoff_pct_display(pct)}% {html.escape(str(odds_label))}</span>"
            )
        except (TypeError, ValueError):
            pass
    if isinstance(trade_deadline, dict):
        try:
            weeks_left = int(trade_deadline.get("weeks_remaining"))
        except (TypeError, ValueError):
            weeks_left = None
        if weeks_left is not None and weeks_left >= 0:
            label = (
                "Trade deadline: this week" if weeks_left == 0
                else f"Trade deadline: {weeks_left} wk" if weeks_left == 1
                else f"Trade deadline: {weeks_left} wks"
            )
            hot = " for-chip-hot" if weeks_left <= 3 else ""
            chips.append(f"<span class='for-chip{hot}'>{html.escape(label)}</span>")
    if not chips:
        return ""
    return f"<div class='for-hero-chips'>{''.join(chips)}</div>"
