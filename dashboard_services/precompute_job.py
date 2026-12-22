"""Off-web precompute pass for portfolio summaries (jobs app).

Portfolio summaries used to be built only from web paths: the page's
background refresh pool, /api/portfolio/card kicks, and
/api/portfolio/summary's inline build when the league context was warm.
A cold or expired summary therefore always landed on a user-facing
load -- the first portfolio render after a deploy, a TTL expiry, or a
worker recycle paid the derivation (or waited on the same bounded web
pool that was serving the page).

This module is the orchestration core for the jobs-app pass in
scripts/precompute_portfolio_players.py: enumerate every linked league
across every account, and build each summary into the existing Postgres
portfolio_summary_cache via build_league_summary, so web reads are
cache hits. Everything here is dependency-injected and fail-soft per
league: one broken provider/league never stops the pass, and progress
is logged as it goes so a bounded run can be re-run to continue (the
freshness skip makes re-runs cheap -- already-fresh summaries are not
rebuilt).

The context loader is the caller's choice. The script passes the app's
get_league_ctx_from_cache with allow_build=True: building a league
context is exactly the work that must NOT happen on a web worker, and
it is safe here because this process serves no requests (the built
context also lands in the shared league-ctx store the web workers
read).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Matches the non-game-day SWR TTL in routes/user_pages_bp
# (_PORTFOLIO_SWR_TTL_S): a summary younger than this is what the web
# would serve as fresh anyway, so rebuilding it off-web buys nothing.
DEFAULT_SUMMARY_TTL_S = 60 * 60


def summary_is_fresh(cached, ttl_s, now_ts=None) -> bool:
    """True when a cached summary's generated_at is within ttl_s.

    Mirrors _cached_summary_fresh in routes/user_pages_bp, plus its
    postseason_unknown rule: a summary built while the playoff sim was
    cold must never read as final, so it is always rebuilt here too.
    Never raises; a malformed entry is a miss.
    """
    if not isinstance(cached, dict):
        return False
    if cached.get("postseason_unknown"):
        return False
    try:
        gen = datetime.fromisoformat(str(cached.get("generated_at") or ""))
    except (TypeError, ValueError):
        return False
    if gen.tzinfo is None:
        gen = gen.replace(tzinfo=timezone.utc)
    now = time.time() if now_ts is None else float(now_ts)
    age = now - gen.timestamp()
    return 0 <= age <= float(ttl_s)


def rostered_player_ids(ctx) -> list:
    """Every rostered player id in a league context, deduped, in
    roster order. Used to prioritise the player-bundle precompute on
    players someone actually rosters. Never raises."""
    out: list = []
    seen: set = set()
    try:
        for roster in (ctx or {}).get("rosters") or []:
            for pid in (roster or {}).get("players") or []:
                pid = str(pid or "")
                if pid and pid not in seen:
                    seen.add(pid)
                    out.append(pid)
    except Exception:
        logger.debug("[precompute-job] roster harvest failed", exc_info=True)
    return out


def run_portfolio_pass(
    season,
    *,
    account_ids,
    leagues_for_account,
    cached_summary,
    build_summary,
    context_loader,
    ttl_s=DEFAULT_SUMMARY_TTL_S,
    max_leagues=0,
    force=False,
    deadline=None,
    now_ts=None,
) -> dict:
    """Build portfolio summaries for every linked league, off-web.

    Dependencies (all callables, so tests never touch the DB or app):
    - account_ids: iterable of account ids to enumerate.
    - leagues_for_account(account_id) -> membership dicts (the
      resolve_account_leagues shape).
    - cached_summary(account_id, platform, league_id, season) -> the
      stored summary dict or None.
    - build_summary(account_id, membership, context_loader) -> the
      built summary (build_league_summary; it persists as a side
      effect).
    - context_loader(platform, league_id, season) -> ctx dict; passed
      straight through to build_summary.

    Bounded by max_leagues (0 = no bound) and deadline (a monotonic
    timestamp; checked between leagues). Fail-soft per league: an
    exception counts as failed (or pending for ContextPending) and the
    pass continues. Returns a stats dict; also collects rostered
    player ids from every context the loader produced, in
    stats["rostered_ids"], for the player-bundle pass.
    """
    from dashboard_services.portfolio_summary import ContextPending

    stats = {
        "accounts": 0, "leagues": 0, "built": 0, "skipped_fresh": 0,
        "skipped_season": 0, "pending": 0, "failed": 0,
        "rostered_ids": [],
    }
    rostered_seen: set = set()
    season = int(season or 0)

    def _harvest(ctx):
        for pid in rostered_player_ids(ctx):
            if pid not in rostered_seen:
                rostered_seen.add(pid)
                stats["rostered_ids"].append(pid)

    def _loader(platform, league_id, yr):
        ctx = context_loader(platform, league_id, yr)
        if ctx:
            _harvest(ctx)
        return ctx

    for account_id in account_ids or []:
        if deadline is not None and time.monotonic() > deadline:
            logger.info("[precompute-job] deadline reached, stopping")
            break
        try:
            memberships = leagues_for_account(account_id) or []
        except Exception:
            stats["failed"] += 1
            logger.warning(
                "[precompute-job] league enumeration failed account=%s",
                account_id, exc_info=True)
            continue
        stats["accounts"] += 1
        for membership in memberships:
            if max_leagues and stats["leagues"] >= int(max_leagues):
                return stats
            if deadline is not None and time.monotonic() > deadline:
                logger.info("[precompute-job] deadline reached, stopping")
                return stats
            platform = str((membership or {}).get("platform") or "").lower()
            league_id = str((membership or {}).get("league_id") or "")
            m_season = int((membership or {}).get("season") or 0)
            if not platform or not league_id or (season and m_season != season):
                stats["skipped_season"] += 1
                continue
            stats["leagues"] += 1
            try:
                if not force:
                    cached = cached_summary(
                        account_id, platform, league_id, m_season)
                    if summary_is_fresh(cached, ttl_s, now_ts=now_ts):
                        stats["skipped_fresh"] += 1
                        continue
                result = build_summary(account_id, dict(membership), _loader)
                state = (result or {}).get("state")
                # Every non-raising return counts as built work:
                # ready/partial are the derived summaries, and the
                # terminal states (team_not_linked, reconnect_required)
                # are persisted by build_league_summary itself.
                stats["built"] += 1
                logger.info(
                    "[precompute-job] summary account=%s %s:%s season=%s "
                    "state=%s (%s/%s)",
                    account_id, platform, league_id, m_season, state,
                    stats["built"] + stats["skipped_fresh"],
                    stats["leagues"])
            except ContextPending:
                stats["pending"] += 1
                logger.info(
                    "[precompute-job] context pending account=%s %s:%s",
                    account_id, platform, league_id)
            except Exception:
                stats["failed"] += 1
                logger.warning(
                    "[precompute-job] summary failed account=%s %s:%s",
                    account_id, platform, league_id, exc_info=True)
    return stats
