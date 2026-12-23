-- Trade Database value-sort speed: /api/trade-database value_desc /
-- value_asc used to aggregate SUM(weighted_market_value) over every
-- player asset of every trade in the season (GROUP BY trade_id over
-- ~250k trades) on every click, before sorting.
--
-- Precompute the two totals the sort needs onto the trade row itself.
-- market_value_1qb / market_value_sf are exactly the endpoint's old
-- aggregate (SUM over player assets of the trade-season stats row's
-- weighted_market_value_*, COALESCE 0), maintained at crawl ingest
-- (data_building/trade_intel/market_value_precompute.py) and refreshed
-- nightly by scripts/backfill_trade_market_values.py, whose first run
-- is also the backfill for existing rows.
--
-- NULL means "not computed yet": the endpoint falls back to the live
-- aggregate for NULL rows only, so ordering is identical before,
-- during, and after the backfill lands. numeric(14,2) so sums and
-- ordering match the numeric aggregate exactly (no float drift).
-- Additive only.
ALTER TABLE trade_intel_trades
    ADD COLUMN IF NOT EXISTS market_value_1qb numeric(14,2),
    ADD COLUMN IF NOT EXISTS market_value_sf numeric(14,2);

-- (season, value DESC, id DESC) matches the endpoint's steady-state
-- ORDER BY market_value_* DESC, t.id DESC exactly (and reads backward
-- for the ASC sort), so value sorts stop at LIMIT + 1 rows like the
-- date sort does since migration 052.
CREATE INDEX IF NOT EXISTS idx_tit_season_value_1qb
    ON trade_intel_trades (season, market_value_1qb DESC NULLS LAST, id DESC);
CREATE INDEX IF NOT EXISTS idx_tit_season_value_sf
    ON trade_intel_trades (season, market_value_sf DESC NULLS LAST, id DESC);

-- The endpoint probes for not-yet-backfilled rows per season before
-- choosing the direct-column sort; these partial indexes keep that
-- probe near-empty in steady state (they shrink as the backfill runs).
CREATE INDEX IF NOT EXISTS idx_tit_value_1qb_pending
    ON trade_intel_trades (season) WHERE market_value_1qb IS NULL;
CREATE INDEX IF NOT EXISTS idx_tit_value_sf_pending
    ON trade_intel_trades (season) WHERE market_value_sf IS NULL;
