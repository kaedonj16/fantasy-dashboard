-- 065: Play-by-play derived metrics for prospect profiles.
--   rookie_prospect_pbp_derived: per player-season aggregates derived
--     from the SAME validated games as the target counts and target
--     zones (ingestion.fetch_cfbd_targets_from_plays): red-zone and
--     goal-line usage with team denominators, third-down usage, the
--     air-yards vs yards-after-catch split on completions with a
--     charted throw point (exclusions counted, never papered over),
--     game-script splits from the play feed's own score fields, and
--     chunk dependency (top-3 play yards over the season total).
--     Red-zone convention: the ball is in the red zone when the line
--     of scrimmage is at or inside the opponent 20 (yardsToGoal <=
--     20); inside the 5 is yardsToGoal <= 5.
--   rookie_prospect_pbp_game_logs: per player-season game lines from
--     the /games/players box scores (the same payloads that ground
--     games-played counting and target validation): one entry per
--     game the box score records him in, with the opponent and a
--     top-10-defense flag computed at write time from CFBD team
--     season stats (totalYardsOpponent per game).  The profile API
--     derives consistency (median game, best game, boom rate) and
--     the vs-top-defenses split from these lines at read time.
-- Display-only data: none of this ever feeds a prospect score.
-- Sequencing: run this migration BEFORE deploying code that reads
-- these tables (the ingestion writers also CREATE TABLE IF NOT
-- EXISTS as a belt-and-braces, following the target-zones pattern).

CREATE TABLE IF NOT EXISTS rookie_prospect_pbp_derived (
    player_id          TEXT    NOT NULL,
    season             INTEGER NOT NULL,
    team               TEXT,
    games_covered      INTEGER NOT NULL DEFAULT 0,
    plays_targets      INTEGER NOT NULL DEFAULT 0,
    plays_carries      INTEGER NOT NULL DEFAULT 0,
    tgt_rz             INTEGER NOT NULL DEFAULT 0,
    team_tgt_rz        INTEGER NOT NULL DEFAULT 0,
    car_rz             INTEGER NOT NULL DEFAULT 0,
    team_car_rz        INTEGER NOT NULL DEFAULT 0,
    car_inside5        INTEGER NOT NULL DEFAULT 0,
    tgt_3rd            INTEGER NOT NULL DEFAULT 0,
    team_tgt_3rd       INTEGER NOT NULL DEFAULT 0,
    car_3rd            INTEGER NOT NULL DEFAULT 0,
    team_car_3rd       INTEGER NOT NULL DEFAULT 0,
    air_classified     INTEGER NOT NULL DEFAULT 0,
    air_excluded       INTEGER NOT NULL DEFAULT 0,
    air_yards          INTEGER NOT NULL DEFAULT 0,
    air_rec_yards      INTEGER NOT NULL DEFAULT 0,
    tgt_lead           INTEGER NOT NULL DEFAULT 0,
    tgt_trail          INTEGER NOT NULL DEFAULT 0,
    tgt_tied           INTEGER NOT NULL DEFAULT 0,
    tgt_script_missing INTEGER NOT NULL DEFAULT 0,
    tgt_yds_lead       INTEGER NOT NULL DEFAULT 0,
    tgt_yds_trail      INTEGER NOT NULL DEFAULT 0,
    car_lead           INTEGER NOT NULL DEFAULT 0,
    car_trail          INTEGER NOT NULL DEFAULT 0,
    car_tied           INTEGER NOT NULL DEFAULT 0,
    car_script_missing INTEGER NOT NULL DEFAULT 0,
    car_yds_lead       INTEGER NOT NULL DEFAULT 0,
    car_yds_trail      INTEGER NOT NULL DEFAULT 0,
    rec_yds_total      INTEGER NOT NULL DEFAULT 0,
    rec_top3           JSONB   NOT NULL DEFAULT '[]'::jsonb,
    rush_yds_total     INTEGER NOT NULL DEFAULT 0,
    rush_top3          JSONB   NOT NULL DEFAULT '[]'::jsonb,
    updated_at         TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (player_id, season)
);

CREATE TABLE IF NOT EXISTS rookie_prospect_pbp_game_logs (
    player_id   TEXT    NOT NULL,
    season      INTEGER NOT NULL,
    games       JSONB   NOT NULL DEFAULT '[]'::jsonb,
    updated_at  TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (player_id, season)
);

COMMENT ON TABLE rookie_prospect_pbp_derived IS
    'Per player-season play-by-play aggregates (red-zone/goal-line usage, third-down usage, air vs YAC, game-script splits, chunk dependency) from validated CFBD play-by-play. Display only; never feeds a grade.';
COMMENT ON TABLE rookie_prospect_pbp_game_logs IS
    'Per player-season game lines from CFBD box scores: opponent, vs-top-10-defense flag, passing/rushing/receiving lines per recorded game. Display only; never feeds a grade.';
