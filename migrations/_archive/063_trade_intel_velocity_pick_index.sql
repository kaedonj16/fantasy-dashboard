-- 063: Supporting index for the trade crawler's league-selection picks.
--   _leagues_to_crawl (data_building/trade_intel/trade_crawler.py) picks
--   each crawl batch from trade_intel_leagues with per-format velocity
--   queries shaped as: crawl_enabled = TRUE AND league_type = <fmt> AND
--   (staleness OR) ORDER BY last_trade_at DESC NULLS LAST,
--   last_crawled_at ASC NULLS FIRST ... LIMIT n. The table passed ~396k
--   rows in Nov 2026 and the only indexes were (season),
--   (crawl_enabled, last_crawled_at), (is_superflex) and
--   (last_trade_at DESC NULLS LAST): nothing leads with league_type, so
--   every pick was a full scan plus sort, and the picks intermittently
--   exceeded the pooled 60s statement_timeout (QueryCanceled in the
--   trade-recrawl cron 2026-11-27 and 2026-11-29). This index gives the
--   planner a per-format slice already ordered by the velocity keys;
--   the INCLUDE columns are exactly the selection queries' SELECT list,
--   so a pick that streams from the index needs no heap fetch.
--   Partial on crawl_enabled = TRUE because every selection query
--   carries that predicate and disabled leagues are never picked.
--   Plain CREATE INDEX per repo convention: run_migrations executes
--   each file inside one transaction (CONCURRENTLY cannot run there),
--   and at ~400k narrow rows the build is seconds. The SET LOCAL below
--   follows the 037/045 precedent so the build itself is never the
--   statement a default timeout kills.

SET LOCAL statement_timeout = '30min';

CREATE INDEX IF NOT EXISTS idx_til_velocity_pick
    ON trade_intel_leagues (league_type, last_trade_at DESC NULLS LAST,
                            last_crawled_at ASC NULLS FIRST)
    INCLUDE (league_id, season, last_crawled_week)
    WHERE crawl_enabled = TRUE;
