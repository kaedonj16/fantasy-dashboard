-- 085_comps_pool_dedupe.sql
--
-- Merge the comparables pool's duplicate-person rows into their
-- canonical rows. Full analysis:
-- ~/workspace/prospect-runs/comps_pool_dedupe_2026-12-08.log
--
-- Why this must live in a migration: migration 013's identity seed
-- (folded into 000_baseline.sql) mints HIST ids in the collapsed
-- spelling (HIST_2018_DJ_MOORE for 'D.J. Moore') while the backtest
-- loader minted the punctuated spelling (HIST_2018_D_J_MOORE), so
-- six players (plus the seed's 'Jaylin Hyatt' misspelling next to
-- the real Jalin Hyatt) exist twice in historical_prospect_grades.
-- scripts/run_migrations.py re-executes every migrations/*.sql on
-- every run in filename order, and the seed's ON CONFLICT DO NOTHING
-- resurrects any deleted seeded row — that is exactly how the
-- 2026-12-04 data dedupe (pool 2,686 -> 2,674) silently reverted to
-- 2,681 rows by 2026-12-05. This file runs AFTER 000_baseline.sql on
-- every pass, so each pass ends merged: the baseline may resurrect
-- a shell, this file re-merges it in the same run.
--
-- Per pair: fill the canonical row's NULL fields from the twin
-- (COALESCE — a canonical value is never overwritten), repoint
-- prospect_nfl_outcomes rows to the canonical id (only when the
-- canonical id has none), then delete the twin. The delete is
-- guarded: it fires only when the two rows' grades agree within
-- 0.011 (the twins carry the same true grade since the 2026-12-05
-- re-sync), or, for the never-graded Jaylin Hyatt shell, when the
-- twin's grade is NULL. Every statement is a no-op once the pair is
-- merged, so the file is idempotent. The Python twin of this file,
-- scripts/dedupe_comps_pool.py, performs the same merge with loud
-- refusal on any unexpected state; run it first for a dry-run plan.

-- D.J. Moore (2018): keep the legged row, drop the seed shell.
UPDATE historical_prospect_grades k SET
    sleeper_id = COALESCE(k.sleeper_id, t.sleeper_id),
    school = COALESCE(k.school, t.school),
    tier = COALESCE(k.tier, t.tier),
    tier_label = COALESCE(k.tier_label, t.tier_label),
    overall_rank = COALESCE(k.overall_rank, t.overall_rank),
    position_rank = COALESCE(k.position_rank, t.position_rank),
    production_score = COALESCE(k.production_score, t.production_score),
    efficiency_score = COALESCE(k.efficiency_score, t.efficiency_score),
    age_score = COALESCE(k.age_score, t.age_score),
    breakout_profile_score = COALESCE(k.breakout_profile_score, t.breakout_profile_score),
    athleticism_score = COALESCE(k.athleticism_score, t.athleticism_score),
    competition_score = COALESCE(k.competition_score, t.competition_score),
    draft_capital_score = COALESCE(k.draft_capital_score, t.draft_capital_score),
    confidence_score = COALESCE(k.confidence_score, t.confidence_score),
    actual_pick = COALESCE(k.actual_pick, t.actual_pick),
    actual_round = COALESCE(k.actual_round, t.actual_round),
    actual_nfl_team = COALESCE(k.actual_nfl_team, t.actual_nfl_team),
    headshot_url = COALESCE(k.headshot_url, t.headshot_url),
    graded_at = COALESCE(k.graded_at, t.graded_at)
FROM historical_prospect_grades t
WHERE k.player_id = 'HIST_2018_D_J_MOORE' AND t.player_id = 'HIST_2018_DJ_MOORE';
UPDATE prospect_nfl_outcomes SET player_id = 'HIST_2018_D_J_MOORE'
WHERE player_id = 'HIST_2018_DJ_MOORE'
  AND NOT EXISTS (SELECT 1 FROM prospect_nfl_outcomes o
                  WHERE o.player_id = 'HIST_2018_D_J_MOORE');
DELETE FROM historical_prospect_grades t
WHERE t.player_id = 'HIST_2018_DJ_MOORE'
  AND EXISTS (SELECT 1 FROM historical_prospect_grades k
              WHERE k.player_id = 'HIST_2018_D_J_MOORE'
                AND k.prospect_score IS NOT NULL
                AND t.prospect_score IS NOT NULL
                AND abs(k.prospect_score - t.prospect_score) <= 0.011);

-- A.J. Brown (2019)
UPDATE historical_prospect_grades k SET
    sleeper_id = COALESCE(k.sleeper_id, t.sleeper_id),
    school = COALESCE(k.school, t.school),
    tier = COALESCE(k.tier, t.tier),
    tier_label = COALESCE(k.tier_label, t.tier_label),
    overall_rank = COALESCE(k.overall_rank, t.overall_rank),
    position_rank = COALESCE(k.position_rank, t.position_rank),
    production_score = COALESCE(k.production_score, t.production_score),
    efficiency_score = COALESCE(k.efficiency_score, t.efficiency_score),
    age_score = COALESCE(k.age_score, t.age_score),
    breakout_profile_score = COALESCE(k.breakout_profile_score, t.breakout_profile_score),
    athleticism_score = COALESCE(k.athleticism_score, t.athleticism_score),
    competition_score = COALESCE(k.competition_score, t.competition_score),
    draft_capital_score = COALESCE(k.draft_capital_score, t.draft_capital_score),
    confidence_score = COALESCE(k.confidence_score, t.confidence_score),
    actual_pick = COALESCE(k.actual_pick, t.actual_pick),
    actual_round = COALESCE(k.actual_round, t.actual_round),
    actual_nfl_team = COALESCE(k.actual_nfl_team, t.actual_nfl_team),
    headshot_url = COALESCE(k.headshot_url, t.headshot_url),
    graded_at = COALESCE(k.graded_at, t.graded_at)
FROM historical_prospect_grades t
WHERE k.player_id = 'HIST_2019_A_J_BROWN' AND t.player_id = 'HIST_2019_AJ_BROWN';
UPDATE prospect_nfl_outcomes SET player_id = 'HIST_2019_A_J_BROWN'
WHERE player_id = 'HIST_2019_AJ_BROWN'
  AND NOT EXISTS (SELECT 1 FROM prospect_nfl_outcomes o
                  WHERE o.player_id = 'HIST_2019_A_J_BROWN');
DELETE FROM historical_prospect_grades t
WHERE t.player_id = 'HIST_2019_AJ_BROWN'
  AND EXISTS (SELECT 1 FROM historical_prospect_grades k
              WHERE k.player_id = 'HIST_2019_A_J_BROWN'
                AND k.prospect_score IS NOT NULL
                AND t.prospect_score IS NOT NULL
                AND abs(k.prospect_score - t.prospect_score) <= 0.011);

-- D.K. Metcalf (2019)
UPDATE historical_prospect_grades k SET
    sleeper_id = COALESCE(k.sleeper_id, t.sleeper_id),
    school = COALESCE(k.school, t.school),
    tier = COALESCE(k.tier, t.tier),
    tier_label = COALESCE(k.tier_label, t.tier_label),
    overall_rank = COALESCE(k.overall_rank, t.overall_rank),
    position_rank = COALESCE(k.position_rank, t.position_rank),
    production_score = COALESCE(k.production_score, t.production_score),
    efficiency_score = COALESCE(k.efficiency_score, t.efficiency_score),
    age_score = COALESCE(k.age_score, t.age_score),
    breakout_profile_score = COALESCE(k.breakout_profile_score, t.breakout_profile_score),
    athleticism_score = COALESCE(k.athleticism_score, t.athleticism_score),
    competition_score = COALESCE(k.competition_score, t.competition_score),
    draft_capital_score = COALESCE(k.draft_capital_score, t.draft_capital_score),
    confidence_score = COALESCE(k.confidence_score, t.confidence_score),
    actual_pick = COALESCE(k.actual_pick, t.actual_pick),
    actual_round = COALESCE(k.actual_round, t.actual_round),
    actual_nfl_team = COALESCE(k.actual_nfl_team, t.actual_nfl_team),
    headshot_url = COALESCE(k.headshot_url, t.headshot_url),
    graded_at = COALESCE(k.graded_at, t.graded_at)
FROM historical_prospect_grades t
WHERE k.player_id = 'HIST_2019_D_K_METCALF' AND t.player_id = 'HIST_2019_DK_METCALF';
UPDATE prospect_nfl_outcomes SET player_id = 'HIST_2019_D_K_METCALF'
WHERE player_id = 'HIST_2019_DK_METCALF'
  AND NOT EXISTS (SELECT 1 FROM prospect_nfl_outcomes o
                  WHERE o.player_id = 'HIST_2019_D_K_METCALF');
DELETE FROM historical_prospect_grades t
WHERE t.player_id = 'HIST_2019_DK_METCALF'
  AND EXISTS (SELECT 1 FROM historical_prospect_grades k
              WHERE k.player_id = 'HIST_2019_D_K_METCALF'
                AND k.prospect_score IS NOT NULL
                AND t.prospect_score IS NOT NULL
                AND abs(k.prospect_score - t.prospect_score) <= 0.011);

-- A.J. Dillon (2020)
UPDATE historical_prospect_grades k SET
    sleeper_id = COALESCE(k.sleeper_id, t.sleeper_id),
    school = COALESCE(k.school, t.school),
    tier = COALESCE(k.tier, t.tier),
    tier_label = COALESCE(k.tier_label, t.tier_label),
    overall_rank = COALESCE(k.overall_rank, t.overall_rank),
    position_rank = COALESCE(k.position_rank, t.position_rank),
    production_score = COALESCE(k.production_score, t.production_score),
    efficiency_score = COALESCE(k.efficiency_score, t.efficiency_score),
    age_score = COALESCE(k.age_score, t.age_score),
    breakout_profile_score = COALESCE(k.breakout_profile_score, t.breakout_profile_score),
    athleticism_score = COALESCE(k.athleticism_score, t.athleticism_score),
    competition_score = COALESCE(k.competition_score, t.competition_score),
    draft_capital_score = COALESCE(k.draft_capital_score, t.draft_capital_score),
    confidence_score = COALESCE(k.confidence_score, t.confidence_score),
    actual_pick = COALESCE(k.actual_pick, t.actual_pick),
    actual_round = COALESCE(k.actual_round, t.actual_round),
    actual_nfl_team = COALESCE(k.actual_nfl_team, t.actual_nfl_team),
    headshot_url = COALESCE(k.headshot_url, t.headshot_url),
    graded_at = COALESCE(k.graded_at, t.graded_at)
FROM historical_prospect_grades t
WHERE k.player_id = 'HIST_2020_A_J_DILLON' AND t.player_id = 'HIST_2020_AJ_DILLON';
UPDATE prospect_nfl_outcomes SET player_id = 'HIST_2020_A_J_DILLON'
WHERE player_id = 'HIST_2020_AJ_DILLON'
  AND NOT EXISTS (SELECT 1 FROM prospect_nfl_outcomes o
                  WHERE o.player_id = 'HIST_2020_A_J_DILLON');
DELETE FROM historical_prospect_grades t
WHERE t.player_id = 'HIST_2020_AJ_DILLON'
  AND EXISTS (SELECT 1 FROM historical_prospect_grades k
              WHERE k.player_id = 'HIST_2020_A_J_DILLON'
                AND k.prospect_score IS NOT NULL
                AND t.prospect_score IS NOT NULL
                AND abs(k.prospect_score - t.prospect_score) <= 0.011);

-- Ja'Marr Chase (2021)
UPDATE historical_prospect_grades k SET
    sleeper_id = COALESCE(k.sleeper_id, t.sleeper_id),
    school = COALESCE(k.school, t.school),
    tier = COALESCE(k.tier, t.tier),
    tier_label = COALESCE(k.tier_label, t.tier_label),
    overall_rank = COALESCE(k.overall_rank, t.overall_rank),
    position_rank = COALESCE(k.position_rank, t.position_rank),
    production_score = COALESCE(k.production_score, t.production_score),
    efficiency_score = COALESCE(k.efficiency_score, t.efficiency_score),
    age_score = COALESCE(k.age_score, t.age_score),
    breakout_profile_score = COALESCE(k.breakout_profile_score, t.breakout_profile_score),
    athleticism_score = COALESCE(k.athleticism_score, t.athleticism_score),
    competition_score = COALESCE(k.competition_score, t.competition_score),
    draft_capital_score = COALESCE(k.draft_capital_score, t.draft_capital_score),
    confidence_score = COALESCE(k.confidence_score, t.confidence_score),
    actual_pick = COALESCE(k.actual_pick, t.actual_pick),
    actual_round = COALESCE(k.actual_round, t.actual_round),
    actual_nfl_team = COALESCE(k.actual_nfl_team, t.actual_nfl_team),
    headshot_url = COALESCE(k.headshot_url, t.headshot_url),
    graded_at = COALESCE(k.graded_at, t.graded_at)
FROM historical_prospect_grades t
WHERE k.player_id = 'HIST_2021_JA_MARR_CHASE' AND t.player_id = 'HIST_2021_JAMARR_CHASE';
UPDATE prospect_nfl_outcomes SET player_id = 'HIST_2021_JA_MARR_CHASE'
WHERE player_id = 'HIST_2021_JAMARR_CHASE'
  AND NOT EXISTS (SELECT 1 FROM prospect_nfl_outcomes o
                  WHERE o.player_id = 'HIST_2021_JA_MARR_CHASE');
DELETE FROM historical_prospect_grades t
WHERE t.player_id = 'HIST_2021_JAMARR_CHASE'
  AND EXISTS (SELECT 1 FROM historical_prospect_grades k
              WHERE k.player_id = 'HIST_2021_JA_MARR_CHASE'
                AND k.prospect_score IS NOT NULL
                AND t.prospect_score IS NOT NULL
                AND abs(k.prospect_score - t.prospect_score) <= 0.011);

-- De'Von Achane (2023)
UPDATE historical_prospect_grades k SET
    sleeper_id = COALESCE(k.sleeper_id, t.sleeper_id),
    school = COALESCE(k.school, t.school),
    tier = COALESCE(k.tier, t.tier),
    tier_label = COALESCE(k.tier_label, t.tier_label),
    overall_rank = COALESCE(k.overall_rank, t.overall_rank),
    position_rank = COALESCE(k.position_rank, t.position_rank),
    production_score = COALESCE(k.production_score, t.production_score),
    efficiency_score = COALESCE(k.efficiency_score, t.efficiency_score),
    age_score = COALESCE(k.age_score, t.age_score),
    breakout_profile_score = COALESCE(k.breakout_profile_score, t.breakout_profile_score),
    athleticism_score = COALESCE(k.athleticism_score, t.athleticism_score),
    competition_score = COALESCE(k.competition_score, t.competition_score),
    draft_capital_score = COALESCE(k.draft_capital_score, t.draft_capital_score),
    confidence_score = COALESCE(k.confidence_score, t.confidence_score),
    actual_pick = COALESCE(k.actual_pick, t.actual_pick),
    actual_round = COALESCE(k.actual_round, t.actual_round),
    actual_nfl_team = COALESCE(k.actual_nfl_team, t.actual_nfl_team),
    headshot_url = COALESCE(k.headshot_url, t.headshot_url),
    graded_at = COALESCE(k.graded_at, t.graded_at)
FROM historical_prospect_grades t
WHERE k.player_id = 'HIST_2023_DE_VON_ACHANE' AND t.player_id = 'HIST_2023_DEVON_ACHANE';
UPDATE prospect_nfl_outcomes SET player_id = 'HIST_2023_DE_VON_ACHANE'
WHERE player_id = 'HIST_2023_DEVON_ACHANE'
  AND NOT EXISTS (SELECT 1 FROM prospect_nfl_outcomes o
                  WHERE o.player_id = 'HIST_2023_DE_VON_ACHANE');
DELETE FROM historical_prospect_grades t
WHERE t.player_id = 'HIST_2023_DEVON_ACHANE'
  AND EXISTS (SELECT 1 FROM historical_prospect_grades k
              WHERE k.player_id = 'HIST_2023_DE_VON_ACHANE'
                AND k.prospect_score IS NOT NULL
                AND t.prospect_score IS NOT NULL
                AND abs(k.prospect_score - t.prospect_score) <= 0.011);

-- Jalin Hyatt (2023): the seed's 'Jaylin Hyatt' row (pick 71) is a
-- phantom — the real player is Jalin Hyatt, pick 73, whose row is
-- canonical. The shell was never graded, so its delete guard also
-- accepts a NULL twin grade.
UPDATE historical_prospect_grades k SET
    sleeper_id = COALESCE(k.sleeper_id, t.sleeper_id),
    tier = COALESCE(k.tier, t.tier),
    tier_label = COALESCE(k.tier_label, t.tier_label),
    overall_rank = COALESCE(k.overall_rank, t.overall_rank),
    position_rank = COALESCE(k.position_rank, t.position_rank),
    production_score = COALESCE(k.production_score, t.production_score),
    efficiency_score = COALESCE(k.efficiency_score, t.efficiency_score),
    age_score = COALESCE(k.age_score, t.age_score),
    breakout_profile_score = COALESCE(k.breakout_profile_score, t.breakout_profile_score),
    athleticism_score = COALESCE(k.athleticism_score, t.athleticism_score),
    competition_score = COALESCE(k.competition_score, t.competition_score),
    draft_capital_score = COALESCE(k.draft_capital_score, t.draft_capital_score),
    confidence_score = COALESCE(k.confidence_score, t.confidence_score),
    headshot_url = COALESCE(k.headshot_url, t.headshot_url),
    graded_at = COALESCE(k.graded_at, t.graded_at)
FROM historical_prospect_grades t
WHERE k.player_id = 'HIST_2023_JALIN_HYATT' AND t.player_id = 'HIST_2023_JAYLIN_HYATT';
UPDATE prospect_nfl_outcomes SET player_id = 'HIST_2023_JALIN_HYATT'
WHERE player_id = 'HIST_2023_JAYLIN_HYATT'
  AND NOT EXISTS (SELECT 1 FROM prospect_nfl_outcomes o
                  WHERE o.player_id = 'HIST_2023_JALIN_HYATT');
DELETE FROM historical_prospect_grades t
WHERE t.player_id = 'HIST_2023_JAYLIN_HYATT'
  AND EXISTS (SELECT 1 FROM historical_prospect_grades k
              WHERE k.player_id = 'HIST_2023_JALIN_HYATT'
                AND (t.prospect_score IS NULL
                     OR abs(k.prospect_score - t.prospect_score) <= 0.011));
