-- 066: Weekly snapshots of public NFL draft big boards.
--   prospect_board_snapshots: one row per (source, snapshot_date,
--     player). Written weekly by the cron step prospect_board_snapshots
--     (data_building/rookie_pipeline/draft_board_snapshots.py).
--     board_rank is the source's rank; proj_round is the source's
--     projected round where it publishes one; avg_rank / mock_adp /
--     n_sources are the PFN consensus fields; extra holds the rest
--     (outlet ranks, tier text, measurables).
-- Display / research only: nothing here feeds a prospect score. The
-- point is history - measuring how well a November board predicts
-- compared with an April board and the actual pick.
-- The writer also runs CREATE TABLE IF NOT EXISTS (same pattern as 064).

CREATE TABLE IF NOT EXISTS prospect_board_snapshots (
    source         TEXT    NOT NULL,
    snapshot_date  DATE    NOT NULL,
    draft_year     INTEGER NOT NULL,
    player_key     TEXT    NOT NULL,
    player_name    TEXT    NOT NULL,
    position       TEXT,
    school         TEXT,
    board_rank     INTEGER NOT NULL,
    proj_round     INTEGER,
    avg_rank       REAL,
    mock_adp       REAL,
    n_sources      INTEGER,
    extra          JSONB,
    fetched_at     TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (source, snapshot_date, player_key)
);
CREATE INDEX IF NOT EXISTS idx_board_snapshots_year_player
    ON prospect_board_snapshots (draft_year, player_key, snapshot_date);
