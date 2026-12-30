-- Win % graph freezes (Kaedon, 2026-12-29): the first successful FINAL
-- build of a matchup's win % graph is persisted here so a finished
-- matchup keeps its graph after the ScoreZone play store's 7-day
-- retention prunes the underlying plays and after Sleeper's state week
-- rolls over. One small JSONB payload (points + key plays, the
-- /api/matchups/win-graph response body) per matchup, keyed by
-- platform / league / season / week / both roster ids in rendered
-- order. Mirrors dashboard_services/win_graph_freeze.py, which also
-- creates the table idempotently.
CREATE TABLE IF NOT EXISTS win_graph_freezes (
    platform TEXT NOT NULL,
    league_id TEXT NOT NULL,
    season INTEGER NOT NULL,
    week INTEGER NOT NULL,
    left_roster_id TEXT NOT NULL,
    right_roster_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    frozen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (platform, league_id, season, week,
                 left_roster_id, right_roster_id)
);
