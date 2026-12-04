-- 064: Target zone splits for prospect profiles (the "target map").
--   rookie_prospect_target_zones: per player-season, targets and
--     receiving yards split by throw depth (behind / short /
--     intermediate / deep) and direction (left / middle / right),
--     derived from CFBD play-by-play text by the same validated parse
--     that produces target counts (ingestion.fetch_cfbd_targets_from_
--     plays): a game contributes only when its derived receptions
--     equal the box score and its named-receiver coverage clears the
--     gate, so the splits inherit the targets discipline exactly.
--   rookie_prospect_target_zone_coverage: per player-season honesty
--     counters - how many validated games the splits were composed
--     from, and how many of the derived targets were classifiable
--     into a zone (classified_targets of total_targets). The profile
--     API reads these to decide whether the map may be shown and how
--     to caption it; games_covered is counted at write time from the
--     validated game set, never inferred from target totals.
-- Display-only data: zone splits never feed any prospect score.
-- Sequencing: run this migration BEFORE deploying code that reads
-- these tables (the ingestion writers also CREATE TABLE IF NOT
-- EXISTS as a belt-and-braces, following the team-totals pattern).

CREATE TABLE IF NOT EXISTS rookie_prospect_target_zones (
    player_id   TEXT    NOT NULL,
    season      INTEGER NOT NULL,
    depth       TEXT    NOT NULL,
    direction   TEXT    NOT NULL,
    targets     INTEGER NOT NULL DEFAULT 0,
    yards       INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (player_id, season, depth, direction)
);

CREATE TABLE IF NOT EXISTS rookie_prospect_target_zone_coverage (
    player_id          TEXT    NOT NULL,
    season             INTEGER NOT NULL,
    games_covered      INTEGER NOT NULL DEFAULT 0,
    classified_targets INTEGER NOT NULL DEFAULT 0,
    total_targets      INTEGER NOT NULL DEFAULT 0,
    updated_at         TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (player_id, season)
);

COMMENT ON TABLE rookie_prospect_target_zones IS
    'Targets and receiving yards by throw depth x direction per player-season, from validated CFBD play-by-play. Display only; never feeds a grade.';
COMMENT ON TABLE rookie_prospect_target_zone_coverage IS
    'Per player-season zone-split coverage: validated games composed, classified targets of derived total targets. Written with the splits, never inferred.';
