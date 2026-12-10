-- 086: Year-4 outcome columns for prospect_nfl_outcomes.
--
-- prospect_nfl_outcomes (migration 044, folded into 000_baseline.sql)
-- was designed for scripts/prospect_accuracy_report.py's three-year
-- window: ppr_y1..y3 / games_y1..y3 only, with ppr_peak,
-- ppr_cumulative, is_hit and hit_season all defined on that window.
-- The prospect modal's cohort feature needs each archive player's
-- best season across his first FOUR NFL years (the gate definition),
-- and the store it read instead (player_weekly_metrics) is a partial
-- Sleeper cache that never carried most 2016-2018 players at all:
-- 41% of linked archive players in those classes have zero weekly
-- rows in their whole four-year window, which is why the cohort
-- classes stop at 2019. The verified replacement source is nflverse
-- season stats keyed by gsis (diagnosis:
-- ~/workspace/prospect-runs/early_seasons_outcomes_2026-12-10.md).
--
-- This migration adds the two year-4 columns, typed and defaulted
-- exactly like their year 1-3 siblings. Nothing else changes:
-- ppr_peak, ppr_cumulative, is_hit and hit_season KEEP their
-- original three-year definitions, because
-- prospect_accuracy_report.py computes and reads them on that basis
-- (its aggregates join on is_hit) — a four-year value in those
-- fields would silently change the accuracy loop's meaning.
-- Readers that need the four-year peak (the cohort feature) derive
-- it from the per-year columns ppr_y1..ppr_y4.
--
-- The table currently holds 0 rows, so the columns land on an
-- empty table; the statements are idempotent either way.
-- Sequencing: apply BEFORE populating the table from the nflverse
-- source (the populate script fails closed until these columns
-- exist) and before deploying cohort code that reads ppr_y4.

ALTER TABLE prospect_nfl_outcomes
    ADD COLUMN IF NOT EXISTS ppr_y4 numeric(8,2) NOT NULL DEFAULT 0;

ALTER TABLE prospect_nfl_outcomes
    ADD COLUMN IF NOT EXISTS games_y4 integer NOT NULL DEFAULT 0;
