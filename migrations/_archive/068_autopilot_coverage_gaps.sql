-- Autopilot coverage gaps: a plan's bye / no-game holes (starting slots
-- no rostered player can fill at a real score), each carrying a ranked
-- list of free-agent pickup targets for the Phase 1.5 waiver cascade.
-- Rides the plan row as JSONB like swaps / lineup_items / issues.
-- The runtime also adds this column idempotently from
-- dashboard_services/autopilot_store.py (init_autopilot_tables),
-- following the same pattern as migration 060.

ALTER TABLE autopilot_plans
    ADD COLUMN IF NOT EXISTS coverage_gaps JSONB NOT NULL DEFAULT '[]'::jsonb;
