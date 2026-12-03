-- 071: Scouting notes for the past-class archive.
--
-- Live prospects carry the model's stored scouting notes in
-- rookie_rankings.key_reasons (the bullet string _build_reasons
-- builds at grade time); the modal's Scouting Notes section renders
-- that string verbatim. prospect_class_archive (migration 058)
-- never had the column: scripts/build_reference_population.py
-- computed the same scores - key_reasons included - for every
-- archive row and discarded the text, so past-class modals had no
-- notes to show.
--
-- The column is nullable TEXT with no default: rows written before
-- this migration read NULL, which means "no notes stored", never an
-- empty note. The archive regeneration run fills it per row from a
-- fresh score of the player's stored file; players whose file is
-- too thin for honest notes stay NULL and the modal omits the
-- section, exactly as it omits any other unstored section.
--
-- The builder now also writes the column (build_archive_rows /
-- _ARCHIVE_UPSERT_SQL), so a future archive regrade refreshes the
-- notes alongside the grades instead of discarding them again.
-- Display-only data: key_reasons never feeds any prospect score.
-- Sequencing: run this migration BEFORE deploying code that reads
-- or writes the column (the archive board reader in rookie_api
-- falls back to the pre-071 SELECT when the column is absent, so a
-- pre-migration deploy keeps serving boards, just without notes).

ALTER TABLE prospect_class_archive
    ADD COLUMN IF NOT EXISTS key_reasons TEXT;
