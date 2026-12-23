-- Draft-era input snapshots (Draft Grading Fix Plan, Batch 2A).
--
-- Every historical grade and backtest in this repo is built from inputs
-- resolved at grading time: segment ADP from the current draft_adp
-- aggregate, model values from the current player_values row, and
-- projections resolved live (utils/projections.py). Nothing froze what
-- those inputs were when a draft was graded, so a 2023 draft re-graded
-- today is partly graded with today's information (research report
-- 2026-12-22 #03, gaps G1/G2).
--
-- This table is the freeze point. When the draft ADP crawler grades a
-- draft (compute_and_store_grade_summary), it also writes one row per
-- drafted player capturing the inputs it actually resolved for that
-- draft's segment: the model value, and the segment ADP mean / std /
-- sample size. Projected PPG and tier are carried as columns but stay
-- NULL until a caller resolves them on this path (the crawler resolves
-- neither today); a NULL means "not captured", never a fetched or
-- fabricated value.
--
-- Grain: one row per (season, draft_type, is_superflex, num_teams,
-- player_id) -- exactly the draft_adp segment key (migration 015).
-- Every input stored here is segment-level by construction: ADP is a
-- segment aggregate, and the model value is the pool value for the
-- segment's format (1QB vs SF). A per-draft grain would duplicate the
-- same segment values once per draft (~130k drafts) without adding
-- information. First write wins (the writer uses ON CONFLICT DO
-- NOTHING): the earliest capture for a segment is the draft-era one,
-- and later crawls must not overwrite it with newer values -- that
-- immutability is the entire point of the table.
--
-- Additive only: no existing table or column changes.
CREATE TABLE IF NOT EXISTS draft_era_snapshots (
    season          INTEGER     NOT NULL,
    draft_type      TEXT        NOT NULL,   -- 'startup' | 'rookie' | 'redraft'
    is_superflex    BOOLEAN     NOT NULL DEFAULT FALSE,
    num_teams       INTEGER     NOT NULL DEFAULT 12,
    player_id       TEXT        NOT NULL,
    position        TEXT,
    projected_ppg   NUMERIC(8,3),
    model_value     NUMERIC(12,2),
    tier            INTEGER,
    adp_mean        NUMERIC(7,2),
    adp_std         NUMERIC(7,2),
    adp_sample_size INTEGER,
    source          TEXT,                   -- writer that captured the row
    captured_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (season, draft_type, is_superflex, num_teams, player_id)
);

CREATE INDEX IF NOT EXISTS idx_draft_era_snapshots_segment
    ON draft_era_snapshots (season, draft_type, is_superflex, num_teams);
