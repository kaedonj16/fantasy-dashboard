-- Autopilot notification batching (Kaedon, 2026-12-04): routine
-- reports (clean lineup executions, filled coverage gaps) are not
-- emailed one action at a time. They queue here and flush as one
-- compiled summary per league at the end of an Autopilot cron pass.
-- Action-needed events (failures, needs-attention, exhausted or
-- stopped cascades, missed runs, Approve moves-waiting) never queue;
-- they dispatch immediately. The runtime also creates this table
-- idempotently from dashboard_services/autopilot_store.py
-- (init_autopilot_tables), following the same pattern as migration
-- 060; this file is the canonical DDL record.

CREATE TABLE IF NOT EXISTS autopilot_notify_queue (
    id          SERIAL PRIMARY KEY,
    account_id  INTEGER NOT NULL,
    platform    TEXT NOT NULL,
    league_id   TEXT NOT NULL,
    season      INTEGER NOT NULL,
    kind        TEXT NOT NULL,
    payload     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_autopilot_notify_queue_league
    ON autopilot_notify_queue(account_id, platform, league_id, season, created_at);
