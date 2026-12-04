-- 072: Rank basis for rookie value history snapshots.
--
-- rookie_value_history rows written before the board rank restamp
-- carry an overall_rank stamped on the pre-blend TALENT grade while
-- their prospect_score is the post-blend (capital) grade: the two
-- numbers on the same row describe different orderings. The pipeline
-- now restamps ranks on the final grade at the end of every run and
-- stamps the history rows it writes with rank_basis = 'final';
-- rank-delta lookups (rookie_api._get_rank_deltas) use only
-- same-basis rows as baselines, so movement arrows never compare a
-- talent-basis rank against a final-grade rank.
--
-- The column is nullable TEXT with no default: rows written before
-- this migration read NULL, which means "legacy talent-basis rank",
-- never a final-basis baseline. If rank semantics change again, the
-- stamp literal changes with it (pipeline.RANK_BASIS_FINAL and
-- rookie_api._RANK_BASIS must match).
--
-- Sequencing is soft: upsert_rankings probes for the column and
-- keeps the legacy INSERT shape until this migration lands, and
-- _get_rank_deltas degrades to no arrows while the column is
-- absent, so code and migration can land in either order.

ALTER TABLE rookie_value_history
    ADD COLUMN IF NOT EXISTS rank_basis TEXT;
