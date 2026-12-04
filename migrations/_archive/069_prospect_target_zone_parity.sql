-- 069: Per-cell parity fields for prospect target zones, so the
--   prospect target map can carry the same field set as the Roles
--   tab's target map (player_roles._zone_payload).
--   rookie_prospect_target_zones gains, per depth x direction cell:
--     receptions  - completions among the cell's classified targets
--     touchdowns  - receiving TDs scored from the cell
--     big_catches - completions of 20+ yards from the cell
--     air_yards   - summed air yards over the cell's classified
--                   targets (the aDOT basis; per-cell avg depth is
--                   air_yards / targets)
--   All four are derived by the same validated play-by-play parse
--   that produces targets/yards (ingestion.fetch_cfbd_targets_from_
--   plays), from the same validated games, so they inherit the
--   targets discipline exactly.
--   The columns are NULLABLE with no default: rows composed before
--   this migration keep NULL, which means "this composition
--   predates the fields" - never zero.  A composition that adopts
--   a NULL-parity stored cell keeps the composed cell's parity
--   fields NULL (unknown stays unknown) until a full
--   recomposition (adopt_stored=False) fills the player-season
--   uniformly; the profile API only emits the Roles-shaped map
--   for uniform-parity player-seasons.
--   rookie_prospect_target_zone_team_totals: per (season, team),
--     the composed air-yards total over every classified target in
--     the team-season's validated games, roster-wide - the
--     denominator for a player's air-yards share.  Recorded by the
--     composition with the same adopt discipline as the splits;
--     absence of a row means the total is unknown (pre-069
--     composition), never zero.
-- Display-only data: zone splits never feed any prospect score.
-- Sequencing: run this migration BEFORE deploying code that reads
-- these columns (the ingestion writers also apply the same DDL as
-- a belt-and-braces, following the 064 pattern; the profile API
-- falls back to the pre-069 SELECT when the columns are absent).

ALTER TABLE rookie_prospect_target_zones
    ADD COLUMN IF NOT EXISTS receptions INTEGER;

ALTER TABLE rookie_prospect_target_zones
    ADD COLUMN IF NOT EXISTS touchdowns INTEGER;

ALTER TABLE rookie_prospect_target_zones
    ADD COLUMN IF NOT EXISTS big_catches INTEGER;

ALTER TABLE rookie_prospect_target_zones
    ADD COLUMN IF NOT EXISTS air_yards INTEGER;

CREATE TABLE IF NOT EXISTS rookie_prospect_target_zone_team_totals (
    season     INT NOT NULL,
    team       TEXT NOT NULL,
    air_yards  INT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (season, team)
);
