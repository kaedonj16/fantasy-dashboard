-- Autopilot Phase 1.5: waiver cascade state, one row per coverage gap
-- per week. A cascade carries the gap's ranked pickup targets (from
-- the plan's coverage_gaps, migration 068), walks down the list one
-- claim per day until the spot is filled or the targets run out, and
-- records every attempt. The runtime also creates this table
-- idempotently from dashboard_services/autopilot_store.py
-- (init_autopilot_tables), following the same pattern as migration
-- 060; this file is the canonical DDL record.

CREATE TABLE IF NOT EXISTS autopilot_waiver_cascades (
    id              SERIAL PRIMARY KEY,
    account_id      INTEGER NOT NULL,
    platform        TEXT NOT NULL,
    league_id       TEXT NOT NULL,
    season          INTEGER NOT NULL,
    scoring_period  INTEGER NOT NULL,
    plan_id         INTEGER,
    gap_slot        TEXT NOT NULL,
    gap_slot_id     INTEGER,
    gap_reason      TEXT,
    starter_id      INTEGER,
    starter_name    TEXT,
    targets         JSONB NOT NULL DEFAULT '[]'::jsonb,
    current_index   INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'proposed',
    claim_id        TEXT,
    claim_target_id INTEGER,
    claim_drop_id   INTEGER,
    claim_bid       INTEGER,
    claim_placed_at TIMESTAMPTZ,
    attempts        JSONB NOT NULL DEFAULT '[]'::jsonb,
    stop_reason     TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT valid_autopilot_cascade_status CHECK (
        status IN ('proposed', 'awaiting_processing',
                   'filled', 'exhausted', 'stopped')
    ),
    UNIQUE (account_id, platform, league_id, season,
            scoring_period, gap_slot_id)
);

CREATE INDEX IF NOT EXISTS idx_autopilot_cascades_league
    ON autopilot_waiver_cascades(account_id, platform, league_id, season, status);
