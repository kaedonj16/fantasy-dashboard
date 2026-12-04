-- Autopilot missed-run watchdog: append-only record of missed-run
-- notifications, one row per (league, window). The runtime also
-- creates this table idempotently from
-- dashboard_services/autopilot_store.py (init_autopilot_tables);
-- this file is the canonical DDL record, mirroring migration 060's
-- shape.
--
-- The UNIQUE constraint is the dedup: the watchdog claims a window
-- with INSERT ... ON CONFLICT DO NOTHING before notifying, so a
-- missed window can only ever be claimed (and notified) once, no
-- matter how many watchdog passes observe it.

CREATE TABLE IF NOT EXISTS autopilot_watchdog_notices (
    id              SERIAL PRIMARY KEY,
    account_id      INTEGER NOT NULL,
    platform        TEXT NOT NULL,
    league_id       TEXT NOT NULL,
    season          INTEGER NOT NULL,
    scoring_period  INTEGER NOT NULL,
    window_start    TIMESTAMPTZ NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (account_id, platform, league_id, season,
            scoring_period, window_start)
);

COMMENT ON TABLE autopilot_watchdog_notices IS
    'Append-only missed-run watchdog claims: one notification per league window';
