-- Injury-out marks for the Win % graph (Kaedon, 2026-12-20).
--
-- A starter ruled out mid-game changes the win odds the moment the
-- designation lands, but ScoreZone stores only plays, so the play
-- stream carries no timestamp for it. The first live slide poll that
-- observes the Out designation records one mark per (matchup, player),
-- timestamped with that observation; the Win % graph rebuild places
-- its injury key moment at the mark. Created idempotently by
-- dashboard_services.sunday_drama.ensure_injury_marks_table as well.
CREATE TABLE IF NOT EXISTS matchup_injury_marks (
    id BIGSERIAL PRIMARY KEY,
    league_id TEXT NOT NULL,
    season TEXT NOT NULL,
    week INTEGER NOT NULL,
    matchup_key TEXT NOT NULL,
    pid TEXT NOT NULL,
    side TEXT NOT NULL,
    player_name TEXT,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_matchup_injury_marks_unique
    ON matchup_injury_marks (league_id, season, week, matchup_key, pid);
