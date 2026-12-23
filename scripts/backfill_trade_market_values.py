"""
Backfill / refresh the precomputed per-trade market values.

Why this exists
---------------
``/api/trade-database`` value sorts used to aggregate
SUM(weighted_market_value) over every player asset of every trade in
the season on every click. Migration 089 added
``trade_intel_trades.market_value_1qb`` / ``market_value_sf`` and the
endpoint now sorts on those columns (falling back to the live
aggregate for rows still NULL, so results are identical at every
stage). Crawl ingest maintains the columns for new trades; this job
handles everything else:

- First run = the backfill for the ~250k existing trades.
- Nightly runs refresh every row, because trade_intel_player_stats
  values move as the model updates and the precomputed totals must be
  re-derived, not just filled once.

Idempotent and resumable: work proceeds in id-ordered batches with a
commit per batch, and ``--missing-only`` walks only rows still NULL,
so re-running after a kill resumes where the fill stopped.

Runs as its own cron (trade-market-values, nightly) and by hand:

    python scripts/backfill_trade_market_values.py                  # refresh all
    python scripts/backfill_trade_market_values.py --missing-only   # fill NULLs only
    python scripts/backfill_trade_market_values.py --season 2026    # one season
    python scripts/backfill_trade_market_values.py --dry-run        # count only
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

# Running `python scripts/...` puts scripts/ on sys.path, not the repo
# root, so `import data_building` fails. Add the root explicitly.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument(
        "--missing-only", action="store_true",
        help="only recompute rows whose value columns are still NULL "
             "(backfill mode; the default full run refreshes every row)")
    parser.add_argument("--season", type=int, default=None,
                        help="restrict to one season")
    parser.add_argument("--dry-run", action="store_true",
                        help="report how many trades would be processed, write nothing")
    args = parser.parse_args()

    from dashboard_services.db import get_conn
    from data_building.trade_intel.market_value_precompute import (
        refresh_market_values,
    )

    with get_conn() as conn:
        conn.execute("SET statement_timeout = '30min'")
        if args.dry_run:
            clauses = []
            params: list = []
            if args.missing_only:
                clauses.append("(market_value_1qb IS NULL OR market_value_sf IS NULL)")
            if args.season:
                clauses.append("season = %s")
                params.append(args.season)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            row = conn.execute(
                f"SELECT COUNT(*) AS n FROM trade_intel_trades {where}", params
            ).fetchone()
            n = int(row["n"]) if isinstance(row, dict) else int(row[0])
            logger.info("[market-values] dry run: %d trades would be processed", n)
            return 0
        result = refresh_market_values(
            conn,
            batch_size=args.batch_size,
            missing_only=args.missing_only,
            season=args.season,
        )
    logger.info(
        "[market-values] done: %d trades in %d batches (last id %d)",
        result["trades"], result["batches"], result["last_id"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
