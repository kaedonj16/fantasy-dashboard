#!/usr/bin/env python3
"""
Off-web precompute: portfolio summaries + player modal bundles.

Runs in the jobs app (Coolify, from the render.yaml declaration), never
on a web worker. Two passes, both resumable and fail-soft per item:

1. Portfolio summaries. For every account with linked leagues, build
   each league's summary into the Postgres portfolio_summary_cache via
   build_league_summary, unless the cached entry is still fresh
   (default TTL 60 min, matching the web SWR window). The league
   context loader is allowed to BUILD contexts here -- that provider
   work is exactly what must not happen on a web worker, and the built
   context also lands in the shared league-ctx store the web workers
   read. Before this job, summaries were only ever built from web
   paths (the page refresh pool, card kicks, or inline in
   /api/portfolio/summary), so a cold/expired summary always landed on
   a user-facing load.

2. Player bundles. Bounded passes of the existing per-player
   precompute (dashboard_services/player_precompute, now covering
   league sizes 8, 10, 12 AND 14), prioritised by the players rostered in the
   leagues pass 1 just walked, then by value. Progress lives in the
   shared store, so a bounded run resumes where the last one stopped
   instead of restarting from the top of the pool.

Bounded: --max-leagues, --max-player-passes and --time-budget-minutes
cap a run; whatever is left is picked up by the next scheduled run.

Usage:
    python -m scripts.precompute_portfolio_players
    python -m scripts.precompute_portfolio_players --force
    python -m scripts.precompute_portfolio_players --skip-players
    python -m scripts.precompute_portfolio_players --max-leagues 20
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("precompute_portfolio_players")


def _season_default() -> int:
    try:
        from dashboard_services.api import get_nfl_state
        return int((get_nfl_state() or {}).get("season")
                   or datetime.now().year)
    except Exception:
        return datetime.now().year


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=0,
                        help="season to precompute (default: NFL state)")
    parser.add_argument("--max-leagues", type=int, default=0,
                        help="cap leagues built this run (0 = all)")
    parser.add_argument("--max-player-passes", type=int, default=6,
                        help="player precompute passes (60 players each)")
    parser.add_argument("--ttl-minutes", type=int, default=60,
                        help="skip summaries fresher than this")
    parser.add_argument("--time-budget-minutes", type=int, default=50,
                        help="stop starting new work after this long")
    parser.add_argument("--force", action="store_true",
                        help="rebuild summaries even when fresh")
    parser.add_argument("--skip-portfolio", action="store_true")
    parser.add_argument("--skip-players", action="store_true")
    args = parser.parse_args(argv)

    season = int(args.season or 0) or _season_default()
    deadline = time.monotonic() + max(1, int(args.time_budget_minutes)) * 60
    logger.info("[precompute] start season=%s force=%s", season, args.force)

    # The app import wires the league-context loader, the model value
    # table and the player precompute runner. This process serves no
    # requests, so the heavy inits the web workers share are safe here
    # (same pattern as scripts/measure_player_precompute.py).
    import app as app_mod
    from dashboard_services import precompute_job
    from dashboard_services.accounts import (
        list_account_ids_with_leagues, resolve_account_leagues,
    )
    from dashboard_services.portfolio_summary import (
        build_league_summary, get_cached_summary,
    )

    rostered_ids: list = []
    if not args.skip_portfolio:
        account_ids = list_account_ids_with_leagues()
        logger.info("[precompute] %s accounts with linked leagues",
                    len(account_ids))
        if not account_ids:
            logger.warning(
                "[precompute] no accounts enumerated (DB unavailable?); "
                "skipping portfolio pass")
        else:
            stats = precompute_job.run_portfolio_pass(
                season,
                account_ids=account_ids,
                leagues_for_account=lambda aid: resolve_account_leagues(
                    aid, current_season=season),
                cached_summary=get_cached_summary,
                build_summary=build_league_summary,
                context_loader=lambda p, lid, yr: (
                    app_mod.get_league_ctx_from_cache(
                        p, lid, yr, allow_build=True)),
                ttl_s=max(1, int(args.ttl_minutes)) * 60,
                max_leagues=int(args.max_leagues or 0),
                force=bool(args.force),
                deadline=deadline,
            )
            rostered_ids = stats.pop("rostered_ids", [])
            logger.info("[precompute] portfolio pass done: %s", stats)

    if not args.skip_players:
        _run_player_passes(app_mod, season, rostered_ids,
                           max_passes=int(args.max_player_passes or 0),
                           deadline=deadline)
    logger.info("[precompute] done season=%s", season)
    return 0


def _run_player_passes(app_mod, season, priority_ids, *, max_passes,
                       deadline) -> None:
    """Bounded, resumable player-bundle passes, rostered players first.

    Each pass builds the next 60 unfinished players (progress is in the
    shared store). Stops when the ordered pool is fully done, the pass
    cap is hit, or the time budget runs out -- the next scheduled run
    resumes from the shared progress.
    """
    if max_passes <= 0:
        return
    try:
        from dashboard_services import player_precompute as pc
        table = app_mod.get_model_value_table_cached() or []
        model_ts = app_mod._MODEL_VALUE_CACHE_TS
        ordered = pc.priority_order(table, priority_ids)
        if not ordered:
            logger.info("[precompute] player pool empty, skipping")
            return
        for i in range(max_passes):
            done = pc.get_progress(season, model_ts)["done"]
            batch = pc.next_batch(ordered, done, pc.max_per_pass())
            if not batch:
                logger.info(
                    "[precompute] player pool complete (%s players)",
                    len(ordered))
                return
            logger.info(
                "[precompute] player pass %s/%s: %s players "
                "(%s/%s already done)",
                i + 1, max_passes, len(batch), len(done), len(ordered))
            app_mod._run_player_precompute(season, tuple(priority_ids))
            if time.monotonic() > deadline:
                logger.info("[precompute] time budget reached in "
                            "player passes")
                return
    except Exception:
        logger.warning("[precompute] player passes failed", exc_info=True)


if __name__ == "__main__":
    raise SystemExit(main())
