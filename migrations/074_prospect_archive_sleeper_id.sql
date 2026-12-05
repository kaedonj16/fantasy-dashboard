-- 074: Sleeper identity for the past-class archive.
--
-- The standard player modal is keyed by sleeper_id; the archive
-- (prospect_class_archive, migration 058) never had the column, so
-- its identity stopped at (position, draft_class_year, player_name)
-- and no archive row could join to an NFL player profile. That is
-- why the player modal's Rookie tab only ever fired for the two
-- most recent classes: every older player's prospect record existed
-- in the archive with no key the modal could look it up by.
--
-- The column is populated ONLY through the nflverse gsis crosswalk:
-- scripts/build_reference_population.py resolves each archive row's
-- gsis_id (which it already loads from the nflverse draft record)
-- through data_building.external_data.nflverse_metrics'
-- gsis->sleeper crosswalk at row assembly, and
-- scripts/backfill_archive_sleeper_ids.py performs the same join
-- for the stored 2016-2026 rows. Name matching against Sleeper's
-- player pool is never used: it is the verified cause of the false
-- namesake links on the live side (a 2027 prospect carrying an NFL
-- receiver's id, another carrying a cornerback's). A player with no
-- crosswalk entry stays NULL, which means "not joinable", and the
-- modal simply keeps not showing a prospect block for him.
--
-- Nullable TEXT, no default. The partial index keeps the modal's
-- sleeper_id -> archive row lookup off the NULL bulk.
-- Sequencing: run this migration BEFORE deploying code that reads
-- or writes the column (the archive readers in rookie_api fall back
-- to the pre-074 SELECT when the column is absent, so a
-- pre-migration deploy keeps serving boards, just without the join).

ALTER TABLE prospect_class_archive
    ADD COLUMN IF NOT EXISTS sleeper_id TEXT;

CREATE INDEX IF NOT EXISTS idx_prospect_class_archive_sleeper_id
    ON prospect_class_archive (sleeper_id)
    WHERE sleeper_id IS NOT NULL;
