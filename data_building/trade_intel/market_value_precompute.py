"""Precomputed per-trade market-value totals for the Trade Database.

``/api/trade-database`` value sorts rank a trade by the total market
value of its player assets: SUM over player assets of the trade-season
``trade_intel_player_stats.weighted_market_value_*`` (COALESCE 0; draft
picks carry no market value). That GROUP BY over every asset of every
trade in the season (~250k trades) used to run on every value-sort
click. The totals now live on ``trade_intel_trades`` itself
(``market_value_1qb`` / ``market_value_sf``, migration 089), maintained
here:

- at crawl ingest: ``trade_crawler`` and ``contrib`` call
  :func:`recompute_trade_values` for each newly inserted trade, and
- by ``scripts/backfill_trade_market_values.py`` (the nightly
  ``trade-market-values`` job), which refreshes every row (stats values
  move as the model updates) and doubles as the backfill for existing
  rows.

NULL means "not computed yet". The endpoint falls back to the live
aggregate for NULL rows only, so sort order and totals are identical
before, during, and after the backfill.

The aggregate expression below is the endpoint's original expression
verbatim -- do not "improve" it without changing both places together;
the parity test (tests/test_trade_db_value_parity.py) pins them equal.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# The endpoint's original value aggregate, restricted to a set of trade
# ids. Both weighted columns are computed in one pass so the 1QB and SF
# totals can never disagree about which assets/season fed them.
_AGGREGATE_SQL = """
    SELECT a.trade_id AS tid,
           SUM(COALESCE(s.weighted_market_value_1qb, 0)) AS v1,
           SUM(COALESCE(s.weighted_market_value_sf, 0)) AS vsf
    FROM trade_intel_assets a
    JOIN trade_intel_trades tt ON tt.id = a.trade_id
    LEFT JOIN trade_intel_player_stats s
      ON s.player_id = a.player_id AND s.season = tt.season
    WHERE a.asset_type = 'player' AND a.trade_id = ANY(%s)
    GROUP BY a.trade_id
"""


def recompute_trade_values(conn, trade_ids) -> int:
    """Recompute ``market_value_1qb`` / ``market_value_sf`` for trades.

    Trades whose assets include no players (pick-only) get 0, matching
    the endpoint's ``COALESCE(tv.trade_value, 0)``. Returns the number
    of trade rows updated. Runs on the caller's connection/transaction.
    """
    ids = [int(t) for t in trade_ids]
    if not ids:
        return 0
    cur = conn.execute(
        f"""
        UPDATE trade_intel_trades t
        SET market_value_1qb = COALESCE(agg.v1, 0),
            market_value_sf = COALESCE(agg.vsf, 0)
        FROM (SELECT unnest(%s::bigint[]) AS tid) wanted
        LEFT JOIN ({_AGGREGATE_SQL}) agg ON agg.tid = wanted.tid
        WHERE t.id = wanted.tid
        """,
        (ids, ids),
    )
    return cur.rowcount or 0


def refresh_market_values(
    conn,
    *,
    batch_size: int = 5000,
    missing_only: bool = False,
    season: Optional[int] = None,
    start_after: int = 0,
) -> dict:
    """Walk trades in id order, recomputing values batch by batch.

    Commits after each batch, so a killed run loses at most one batch.
    With ``missing_only`` the walk only visits rows still NULL, which
    makes re-runs resume the backfill where it stopped; a full run
    refreshes every row (the nightly job -- stats values move as the
    model updates, so precomputed totals must be re-derived, not just
    filled once). Returns progress counters including ``last_id`` so a
    caller can resume a full run explicitly.
    """
    last = int(start_after)
    total = 0
    batches = 0
    while True:
        clauses = ["id > %s"]
        params: list = [last]
        if missing_only:
            clauses.append("(market_value_1qb IS NULL OR market_value_sf IS NULL)")
        if season:
            clauses.append("season = %s")
            params.append(int(season))
        rows = conn.execute(
            f"SELECT id FROM trade_intel_trades "
            f"WHERE {' AND '.join(clauses)} ORDER BY id LIMIT %s",
            params + [int(batch_size)],
        ).fetchall()
        if not rows:
            break
        ids = [r["id"] if isinstance(r, dict) else r[0] for r in rows]
        recompute_trade_values(conn, ids)
        try:
            conn.commit()
        except Exception:
            logger.debug("[market-values] batch commit skipped", exc_info=True)
        total += len(ids)
        batches += 1
        last = int(ids[-1])
        if len(ids) < batch_size:
            break
    return {"trades": total, "batches": batches, "last_id": last}
