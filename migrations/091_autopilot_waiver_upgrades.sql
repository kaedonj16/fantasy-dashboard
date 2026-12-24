-- Autopilot waiver upgrades (Kaedon, 2026-12-24).
--
-- Plans now carry waiver_upgrades alongside coverage_gaps: a healthy
-- starter (including K and DEF) whom a free agent outscores by the
-- x1.05 waiver bar gets a ranked target list for the waiver cascade,
-- in the same shape as a coverage gap. The runtime table init in
-- autopilot_store adds the same column idempotently; this migration
-- is the durable record for managed deploys.

ALTER TABLE autopilot_plans
    ADD COLUMN IF NOT EXISTS waiver_upgrades JSONB NOT NULL DEFAULT '[]'::jsonb;
