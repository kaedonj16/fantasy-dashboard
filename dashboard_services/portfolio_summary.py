"""Account-scoped portfolio summaries with section-level failure isolation."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

logger = logging.getLogger(__name__)
POSITIONS = ("QB", "RB", "WR", "TE")


class ContextPending(RuntimeError):
    """The passive portfolio reader scheduled a warm but has no context yet."""


def cache_key(account_id, platform, league_id, season):
    return (int(account_id), str(platform).lower(), str(league_id), int(season))


def _read_persistent(key):
    """Best-effort Postgres SWR cache. Absence of DB must not break a card."""
    try:
        from dashboard_services.accounts import init_accounts_tables
        from dashboard_services.db import get_conn
        init_accounts_tables()
        with get_conn() as conn:
            row = conn.execute(
                "SELECT summary FROM portfolio_summary_cache WHERE account_id=%s AND platform=%s AND league_id=%s AND season=%s",
                key,
            ).fetchone()
        if not row:
            return None
        raw = row.get("summary") if hasattr(row, "get") else row[0]
        return raw if isinstance(raw, dict) else json.loads(raw)
    except Exception:
        logger.debug("portfolio SWR read unavailable", exc_info=True)
        return None


def get_cached_summary(account_id, platform, league_id, season):
    return _read_persistent(cache_key(account_id, platform, league_id, season))


def get_cached_summaries(account_id, keys):
    """Bulk variant of get_cached_summary for the /portfolio page build.

    ``keys`` is an iterable of (platform, league_id, season) triples for ONE
    account. Returns a dict keyed by cache_key(...) with the stored summary
    for every key that has one, fetched with a single query instead of one
    pooled-connection round trip per league (the page previously paid N
    sequential reads for an N-league portfolio).

    Returns None when the read itself is unavailable (DB down / driver
    missing), so callers can fall back to the per-league read; an empty dict
    means the read ran and no summaries are stored.
    """
    wanted = []
    seen = set()
    for platform, league_id, season in keys or []:
        try:
            key = cache_key(account_id, platform, league_id, season)
        except (TypeError, ValueError):
            continue
        if key not in seen:
            seen.add(key)
            wanted.append(key)
    if not wanted:
        return {}
    try:
        from dashboard_services.accounts import init_accounts_tables
        from dashboard_services.db import get_conn
        init_accounts_tables()
        placeholders = ",".join("(%s,%s,%s)" for _ in wanted)
        params = [int(account_id)]
        for _acct, platform, league_id, season in wanted:
            params.extend((platform, league_id, season))
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT platform, league_id, season, summary"
                " FROM portfolio_summary_cache"
                " WHERE account_id=%s"
                f" AND (platform, league_id, season) IN (VALUES {placeholders})",
                params,
            ).fetchall()
    except Exception:
        logger.debug("portfolio SWR bulk read unavailable", exc_info=True)
        return None
    out = {}
    for row in rows or []:
        if hasattr(row, "get"):
            platform, league_id = row.get("platform"), row.get("league_id")
            season, raw = row.get("season"), row.get("summary")
        else:
            platform, league_id, season, raw = row[0], row[1], row[2], row[3]
        try:
            key = cache_key(account_id, platform, league_id, season)
            out[key] = raw if isinstance(raw, dict) else json.loads(raw)
        except (TypeError, ValueError):
            # A malformed stored row reads as a cache miss for that league
            # only (the per-league read has the same fail-soft contract).
            continue
    return out


def _store_persistent(key, value):
    try:
        from dashboard_services.accounts import init_accounts_tables
        from dashboard_services.db import get_conn
        init_accounts_tables()
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO portfolio_summary_cache(account_id,platform,league_id,season,summary,updated_at)
                   VALUES(%s,%s,%s,%s,%s,now()) ON CONFLICT(account_id,platform,league_id,season)
                   DO UPDATE SET summary=EXCLUDED.summary,updated_at=now()""",
                (*key, json.dumps(value)),
            )
            conn.commit()
    except Exception:
        logger.debug("portfolio SWR write unavailable", exc_info=True)


def invalidate_reconnect_required_summaries(account_id, platform="yahoo"):
    """Drop cached ``reconnect_required`` summaries for an account's leagues.

    build_league_summary persists the reconnect_required state (so readers
    stop serving the last "ready" summary for a dead connection), but nothing
    rebuilt it after a successful reconnect, and the league picker reads the
    cache with no freshness check -- the league showed "needs reconnect"
    indefinitely even though the connection was healthy again. Called from
    the Yahoo OAuth callback once fresh tokens are saved. Fail-soft like the
    other cache helpers: a cache failure must never break a reconnect.
    Returns the number of rows deleted (0 when unavailable).
    """
    try:
        from dashboard_services.accounts import init_accounts_tables
        from dashboard_services.db import get_conn
        init_accounts_tables()
        with get_conn() as conn:
            cur = conn.execute(
                """DELETE FROM portfolio_summary_cache
                   WHERE account_id=%s AND platform=%s
                     AND summary->>'state' = 'reconnect_required'""",
                (int(account_id), str(platform).lower()),
            )
            conn.commit()
        return int(getattr(cur, "rowcount", 0) or 0)
    except Exception:
        logger.debug("portfolio reconnect-cache invalidation unavailable",
                     exc_info=True)
        return 0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2


def first_non_null(row, names, default=None):
    """Read aliases without treating a legitimate 0.0 as missing."""
    for name in names:
        value = row.get(name)
        if value is not None:
            try:
                if value != value:  # NaN
                    continue
            except Exception:
                pass
            return value
    return default


def recent_streak(df_weekly, roster_id, limit=3):
    """Chronological results for the last finalized games in the canonical schema."""
    if df_weekly is None or getattr(df_weekly, "empty", True):
        return []
    rows = df_weekly[df_weekly["roster_id"].astype(str) == str(roster_id)]
    if "finalized" in rows.columns:
        rows = rows[rows["finalized"] == True]
    if "week" in rows.columns:
        rows = rows.sort_values("week").tail(limit)
    out = []
    for _, row in rows.iterrows():
        points = first_non_null(row, ("points", "pts", "PF"))
        against = first_non_null(row, ("points_against", "opp_pts", "PA"))
        if points is None or against is None:
            continue
        out.append("W" if float(points) > float(against) else ("L" if float(points) < float(against) else "T"))
    return out


def last_finalized_week_result(df_weekly, roster_id):
    """(week, 'W'/'L'/'T') for the most recently finalized week.

    Returns (None, None) when there is no finalized week yet (e.g. week 1
    before any games complete). The caller decides whether "last week" is
    meaningful (it isn't during week 1).
    """
    if df_weekly is None or getattr(df_weekly, "empty", True):
        return None, None
    rows = df_weekly[df_weekly["roster_id"].astype(str) == str(roster_id)]
    if "finalized" in rows.columns:
        rows = rows[rows["finalized"] == True]
    if getattr(rows, "empty", False) or "week" not in rows.columns:
        return None, None
    rows = rows.sort_values("week")
    last = rows.iloc[-1]
    try:
        week = int(last["week"])
    except (TypeError, ValueError):
        return None, None
    points = first_non_null(last, ("points", "pts", "PF"))
    against = first_non_null(last, ("points_against", "opp_pts", "PA"))
    if points is None or against is None:
        return week, None
    result = "W" if float(points) > float(against) else ("L" if float(points) < float(against) else "T")
    return week, result


def classify_failure(exc):
    text = f"{type(exc).__name__} {exc}".lower()
    if "timeout" in text:
        return "transient_timeout"
    if "429" in text or "rate limit" in text:
        return "rate_limited"
    if any(x in text for x in ("401", "403", "credential", "auth")):
        return "auth_required"
    if "404" in text or "deleted" in text:
        return "league_deleted"
    if "5xx" in text or any(x in text for x in ("500", "502", "503", "504", "unavailable")):
        return "provider_5xx"
    return "unknown"


def build_league_summary(account_id, membership, context_loader):
    """Load one context once, then independently derive every card section."""
    started = time.monotonic()
    platform = str(membership.get("platform") or "sleeper").lower()
    league_id = str(membership.get("league_id") or "")
    season = int(membership.get("season") or 0)
    base = {"platform": platform, "league_id": league_id, "season": season,
            "name": membership.get("name") or "Unknown"}
    sections = {name: {"status": "loading"} for name in ("core", "record", "streak", "position_rankings")}
    if membership.get("connection_status") == "reauth_required":
        result = {**base, "state": "reconnect_required", "failure_category": "auth_required",
                  "sections": sections, "message": "Reconnect provider",
                  "generated_at": datetime.now(timezone.utc).isoformat()}
        # Persist it: the ready-only store below would otherwise leave the
        # last "ready" summary in the cache forever, and cache readers
        # (picker posture, /api/portfolio/card's stale fallback) would keep
        # serving the league as healthy after its connection died.
        _store_persistent(cache_key(account_id, platform, league_id, season), result)
        return result
    ctx = context_loader(platform, league_id, season)
    if platform == "espn" and (not ctx or ctx.get("_cache_stale")):
        # ESPN access can die mid-session without the membership ever being
        # flagged reauth_required (the anonymous None-cookies denial, or
        # stored cookies ESPN starts rejecting): the context then freezes
        # at its last-good snapshot and the card keeps serving it as if
        # healthy, with only a timestamp hinting otherwise. When the ESPN
        # provider has a CURRENT denial on record -- a memo written only
        # by a fresh ESPN refusal, never inferred from cached data -- the
        # honest card state is the same reconnect prompt the flagged path
        # renders. A fresh (successfully rebuilt) context outranks the
        # memo: live loads are working again, whatever an earlier window
        # recorded.
        try:
            from dashboard_services.providers.espn_api import espn_denial_current
            _denied = espn_denial_current(league_id, season)
        except Exception:
            _denied = False
        if _denied:
            result = {**base, "state": "reconnect_required",
                      "failure_category": "auth_required",
                      "sections": sections, "message": "Reconnect provider",
                      "generated_at": datetime.now(timezone.utc).isoformat()}
            _store_persistent(
                cache_key(account_id, platform, league_id, season), result)
            return result
    if not ctx:
        raise ContextPending("league context is warming")
    rosters, league = ctx.get("rosters") or [], ctx.get("league") or {}
    from dashboard_services.accounts import resolve_account_viewer_for_league
    viewer = resolve_account_viewer_for_league(int(account_id), platform, league_id, season, ctx.get("users") or [], rosters)
    rid = str((viewer or {}).get("viewer_roster_id") or "")
    roster = next((r for r in rosters if str(r.get("roster_id") or "") == rid), None)
    if not roster:
        return {**base, "state": "team_not_linked", "failure_category": "team_unlinked", "sections": sections,
                "message": "Team not linked yet"}

    from dashboard_services.display_names import team_label_from_user
    owner_id = str(roster.get("owner_id") or "")
    owner = next((u for u in (ctx.get("users") or []) if str(u.get("user_id") or "") == owner_id), None)
    result = {**base, "name": league.get("name") or base["name"],
              "team_name": team_label_from_user(owner, roster, fallback=""), "sections": sections}
    sections["core"] = {"status": "ready"}

    try:
        from dashboard_services.ai.context_builders import (
            portfolio_record_and_rank,
            record_stamp as _record_stamp,
        )
        wins, losses, ties, pf, rank = portfolio_record_and_rank(ctx, rid, roster)
        result.update(wins=wins, losses=losses, ties=ties, pf=round(pf, 1), rank=rank,
                      total_teams=int(ctx.get("total_rosters") or len(rosters) or 0),
                      record=f"{wins}-{losses}" + (f"-{ties}" if ties else ""))
        # Freshness (iteration 5): the summary is persistently cached,
        # so a record built from an older snapshot must carry its
        # as-of week in the payload rather than presenting as current.
        result["record_week"] = int(wins or 0) + int(losses or 0) + int(ties or 0)
        result["record_stamp"] = _record_stamp(ctx, rid, roster)
        sections["record"] = {"status": "ready"}
    except Exception as exc:
        sections["record"] = {"status": "unavailable", "failure_category": classify_failure(exc)}

    try:
        result["streak"] = recent_streak(ctx.get("df_weekly"), rid)
        sections["streak"] = {"status": "ready"}
    except Exception:
        sections["streak"] = {"status": "unavailable", "failure_category": "analytics_unavailable"}

    # Last-week result for the portfolio "Last Week" aggregate stat. Same
    # finalized-week source as the streak; (None, None) before week 1's games.
    try:
        _lw_week, _lw_result = last_finalized_week_result(ctx.get("df_weekly"), rid)
        result["last_week"] = _lw_week
        result["last_week_result"] = _lw_result
    except Exception:
        result["last_week"] = None
        result["last_week_result"] = None

    result["pos_user_rank"] = {pos: None for pos in POSITIONS}
    # The portfolio archetype badge (build_portfolio_body) ratios the user's
    # weighted positional strength against the league median. Without these
    # two fields the badge degrades to "Balanced" for every account card --
    # the inline Sleeper-only summary computes them, this builder must too.
    result["pos_user_vals"] = {}
    result["pos_league_avgs"] = {}
    values = {}
    try:
        from dashboard_services.ai.context_builders import (
            league_format_value_lookup,
            positional_room_ranks,
        )
        from utils.roster_strength import strength_percentile
        values = league_format_value_lookup(ctx)
        if not values:
            raise ValueError("model values unavailable")
        # The one shared room-rank computation (iteration 2, item 7):
        # the same helper Front Office grades and the Teams page read,
        # so a room rank can never differ between the card and the
        # report again.
        _room = positional_room_ranks(ctx)
        _strengths, ranks = _room.get("strengths") or {}, _room.get("ranks") or {}
        result["pos_user_rank"] = {pos: (ranks.get(pos) or {}).get(rid) for pos in POSITIONS}
        result["pos_user_pctile"] = {pos: None for pos in POSITIONS}
        for pos in POSITIONS:
            league_strengths = [s.get(pos, 0.0) for s in _strengths.values()]
            user_strength = (_strengths.get(rid) or {}).get(pos, 0.0)
            result["pos_user_pctile"][pos] = strength_percentile(user_strength, league_strengths)
            # Same median basis as the inline summary (the "avgs" name is
            # historical; the badge's >1.10 ratio is against the median team).
            result["pos_user_vals"][pos] = user_strength
            result["pos_league_avgs"][pos] = _median(league_strengths) or 1
        sections["position_rankings"] = {"status": "ready"}
    except Exception:
        sections["position_rankings"] = {"status": "unavailable", "failure_category": "analytics_unavailable"}

    player_ids = [str(p) for p in (roster.get("players") or [])]
    all_players = {}
    total_value = 0.0
    for pid in player_ids:
        v = values.get(pid) or {}
        val = float(v.get("value") or 0)
        total_value += val
        meta = ctx.get("players_index", {}).get(pid) or {}
        pos = (v.get("position") or meta.get("pos") or "").upper()
        all_players[pid] = {
            "name": v.get("name") or meta.get("name") or f"Player {pid}",
            "position": pos,
            "value": val,
            "pos_rank": v.get("pos_rank_label") or "",
            "nfl_team": (v.get("team") or meta.get("team") or "").upper(),
        }
    result.update(
        all_players=all_players,
        total_value=round(total_value, 1),
        offseason=bool(ctx.get("offseason_mode")),
        urgency=result.get("wins", 0) - result.get("losses", 0) + (result.get("rank") or 0) * -0.1,
    )

    result["state"] = "ready" if all(s["status"] == "ready" for s in sections.values()) else "partial"
    now = datetime.now(timezone.utc).isoformat()
    # ``generated_at`` describes this inexpensive derived summary. Freshness in
    # the UI must instead describe the authoritative league-context fetch; a
    # cache read or partial derivation is not a provider sync.
    synced_at = ctx.get("_cache_synced_at") or ctx.get("last_successful_sync_at")
    result.update(
        generated_at=now,
        last_successful_sync_at=synced_at,
        refreshed_at=synced_at,  # compatibility alias for existing clients
        stale=bool(ctx.get("_cache_stale")),
        _cache_stale=bool(ctx.get("_cache_stale")),
        partial=result["state"] == "partial",
    )
    # Playoff odds + posture for the v25 portfolio cards and board headers.
    # Cache-only: odds_for_ctx never runs the sim inline; a cold sim
    # backgrounds and the fields stay None until a later summary build.
    try:
        from dashboard_services.portfolio_board import (
            odds_for_ctx, playoff_posture_for, playoff_state_for_ctx,
            posture_for, window_posture_for,
        )
        _odds = odds_for_ctx(ctx, platform, rid)
        # Teams-parity window posture from this same pass's value table;
        # the degraded odds fallback only when window inputs are missing.
        _win = window_posture_for(
            ctx, rosters, values, rid, odds_pct=_odds.get("pct"))
        if _win:
            _posture_label, _posture_cls = _win["label"], _win["cls"]
            _posture_color, _posture_shape = _win["color"], _win["shape"]
        else:
            from dashboard_services.ai.context_builders import ctx_scoring_type
            _posture_label, _posture_cls = posture_for(
                _odds.get("pct"), result.get("wins"), result.get("losses"),
                is_redraft=ctx_scoring_type(ctx) == "redraft")
            _posture_color, _posture_shape = "", ""
        # Playoff mode: once this league's playoffs have started, the
        # posture driver switches to alive status + title odds (the
        # regular-season odds saturate at 100 for every playoff team).
        # This drives the existing posture pill only — no odds stat is
        # added to the card.
        _pstate = playoff_state_for_ctx(ctx, platform, rid,
                                        account_id=account_id)
        if _pstate.get("playoffs_started"):
            _pposture = playoff_posture_for(
                alive=_pstate.get("alive"),
                title_pct=_pstate.get("title_pct"))
            if _pposture:
                _posture_label, _posture_cls = _pposture
                _posture_color, _posture_shape = "", ""
        result.update(
            playoff_odds_pct=_odds.get("pct"),
            playoff_odds_delta=_odds.get("delta"),
            posture=_posture_label,
            posture_cls=_posture_cls,
            posture_color=_posture_color,
            posture_shape=_posture_shape,
            playoffs_started=bool(_pstate.get("playoffs_started")),
            playoff_alive=_pstate.get("alive"),
            postseason_kind=_pstate.get("postseason_kind"),
            postseason_round=_pstate.get("postseason_round"),
            postseason_round_label=_pstate.get("postseason_round_label"),
            playoff_seed=_pstate.get("playoff_seed"),
            postseason_is_bye=bool(_pstate.get("postseason_is_bye")),
            postseason_placement=_pstate.get("postseason_placement"),
            # Cold-sim / no-bracket builds carry postseason_unknown:
            # the SWR layer treats such a summary as needing rebuild
            # instead of final (see _cached_summary_fresh), so a
            # field-less postseason state can no longer lock in for a
            # whole TTL. The card's strip falls back to the matchup
            # payload's fresh bracket state in the meantime.
            postseason_unknown=bool(_pstate.get("postseason_unknown")),
            postseason_unknown_reason=_pstate.get(
                "postseason_unknown_reason"),
            title_odds_pct=_pstate.get("title_pct"),
            playoff_race=bool(_pstate.get("race")),
            championship_week=bool(_pstate.get("championship_week")),
        )
    except Exception:
        logger.debug("[portfolio] odds attach failed", exc_info=True)
    # Don't cache partial summaries: a transient record failure would otherwise
    # persist in the cache and keep serving a record-less card with no retry.
    if result["state"] == "ready":
        _store_persistent(cache_key(account_id, platform, league_id, season), result)
    logger.info("[portfolio] league=%s provider=%s core=%s record=%s streak=%s position_rank=%s total_ms=%d",
                league_id, platform, sections["core"]["status"], sections["record"]["status"],
                sections["streak"]["status"], sections["position_rankings"]["status"],
                round((time.monotonic() - started) * 1000))
    return result
