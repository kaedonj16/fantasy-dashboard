-- 061: Prospect model section 20.4 live plumbing - PBP rate and
-- measured-room columns on rookie_prospect_source_data.
--   pbp_* (section 20.4 of the ceiling-attainability design):
--     per-season play-by-play rushing reads for the RB efficiency
--     composite (prospect_model._rb_efficiency_of_raw): the
--     reconstructed attempt count, the team's games in the PBP
--     file, and the explosive-12 / explosive-20 / team-contexted
--     stuff rates from the build_rb_pbp_rates derivation. The
--     frame (gate_rows) has carried these fields since v7; the
--     live source rows never did, so live RB seasons always fell
--     back to the pair read. The backfill that populates them is
--     the section 20.4 step-3 job; the columns land first.
--   room_* (round 12 / R12, shipped in model 3.11 and carried
--     through 3.14): the measured room price
--     (_room_multiplier_for_season) reads room_games,
--     room_mate_all_yds (RB) and room_mate_rec_yds (WR/TE) off
--     each season row. Frame rows carry the aggregates from
--     build_room_aggregates.py; live rows carried none, so every
--     live season priced its room at the 1.0 fail-closed default
--     while the frame gate that validated 3.11-3.14 includes the
--     price (ablation: RB P -.0041 / WR P -.0050). Populated for
--     the live classes by
--     scripts/backfill_prospect_room_aggregates.py.
-- All columns nullable: a season with no aggregates keeps NULLs
-- and prices exactly as before (the model fails closed on
-- missing room/PBP data by design). Rate/yard aggregates are
-- DOUBLE PRECISION because the model's scale arithmetic reads
-- them as floats end to end.
-- Sequencing (the migration-059 lesson): run this migration
-- BEFORE deploying code that selects these columns, and run the
-- backfill before expecting live grades to move.

ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS pbp_rush_att      INTEGER;
ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS pbp_team_games    INTEGER;
ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS pbp_exp12_rate    DOUBLE PRECISION;
ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS pbp_exp20_rate    DOUBLE PRECISION;
ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS pbp_stuff_ctx     DOUBLE PRECISION;
ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS room_games        INTEGER;
ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS room_mate_all_yds DOUBLE PRECISION;
ALTER TABLE rookie_prospect_source_data ADD COLUMN IF NOT EXISTS room_mate_rec_yds DOUBLE PRECISION;

COMMENT ON COLUMN rookie_prospect_source_data.room_games IS
    'Games played by the season''s top roommate line (section 20.4 room plumbing): the per-game denominator the measured room price reads. NULL = no room aggregates for this season; the room price fails closed at 1.0.';
COMMENT ON COLUMN rookie_prospect_source_data.room_mate_all_yds IS
    'Top roommate''s all-purpose yards (rush + receiving) for this player-season, from the pooled live prospect pool. Read by the RB room price.';
COMMENT ON COLUMN rookie_prospect_source_data.room_mate_rec_yds IS
    'Top roommate''s receiving yards for this player-season, from the pooled live prospect pool. Read by the WR/TE room price.';
