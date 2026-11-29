-- 062: Fragment coverage flag on rookie_prospect_source_data.
--   CFBD's FCS coverage is game-partial: for FCS schools it typically
--   covers only a few games per year (FBS matchups, playoffs), and
--   both the season endpoint and the /games/players GP source
--   aggregate only the covered games. The fetch used to store the
--   result as a complete season with no marker (James Robinson's
--   2018 stored as one covered game: 22 att / 184 yds; Carson
--   Wentz's file stored as one season at GP 1). The fetch now flags
--   an FCS season whose games_played covers an implausibly small
--   share of the team's games (partial_coverage = TRUE) at build
--   time, so the repair pass can find these rows and verify them
--   against Sports Reference instead of the model pricing them as
--   complete seasons. The stats themselves are stored as fetched;
--   the flag is a data-quality marker, not a correction.
--   Sequencing (the migration-059 lesson): run this migration
--   BEFORE deploying code that writes the column. Existing rows
--   default to FALSE; the historical fragment rows are only marked
--   when the queued backfill rebuilds them through the fixed fetch.

ALTER TABLE rookie_prospect_source_data
    ADD COLUMN IF NOT EXISTS partial_coverage BOOLEAN NOT NULL DEFAULT FALSE;

COMMENT ON COLUMN rookie_prospect_source_data.partial_coverage IS
    'TRUE when the fetch flagged this season as partial source coverage: an FCS season whose games_played covers an implausibly small share of the team''s games (CFBD FCS coverage is game-partial). Stats are stored as fetched; verify against Sports Reference before trusting the row. FALSE = no such flag.';
