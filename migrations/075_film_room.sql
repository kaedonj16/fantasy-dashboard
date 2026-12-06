-- 075: Film Room — Prospect Scouting film charting (admin portal).
--
-- One film_players row per prospect charted (linked to the site's real
-- prospect identity: rookie_prospects.player_id for live classes, or
-- prospect_class_archive.id carried in player_ref as 'ARCHIVE_<id>').
-- Each (player, charted_position, grader) triple is one film_chartings
-- row: the two Film Room users grade fully independently, and a player
-- can be charted at more than one position (tweeners) without grades
-- ever mixing positions or graders. Games and plays hang off the
-- charting. A game carries its own complete flag (a state marker, not
-- a save: every entry autosaves) and updated_at as its last-edited
-- stamp.
-- Per-play trait marks live in film_plays.marks as JSONB
-- ({trait name: -2..2}); a trait absent from the object (or null) means
-- the trait did not appear on that play. Film grades are NEVER stored:
-- they are computed on read from the stored marks
-- (dashboard_services/film_room.py).

CREATE TABLE IF NOT EXISTS film_players (
    id                  SERIAL PRIMARY KEY,
    player_ref          TEXT NOT NULL UNIQUE,
    prospect_player_id  TEXT,
    archive_id          INTEGER,
    sleeper_id          TEXT,
    player_name         TEXT NOT NULL,
    record_position     TEXT NOT NULL,
    school              TEXT,
    draft_class_year    INTEGER,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS film_chartings (
    id                  SERIAL PRIMARY KEY,
    film_player_id      INTEGER NOT NULL REFERENCES film_players(id) ON DELETE CASCADE,
    charted_position    TEXT NOT NULL,
    grader              TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (film_player_id, charted_position, grader)
);

CREATE TABLE IF NOT EXISTS film_games (
    id                  SERIAL PRIMARY KEY,
    charting_id         INTEGER NOT NULL REFERENCES film_chartings(id) ON DELETE CASCADE,
    opponent            TEXT NOT NULL DEFAULT '',
    game_date           DATE,
    film_source         TEXT NOT NULL DEFAULT '',
    is_complete         BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS film_plays (
    id                  SERIAL PRIMARY KEY,
    game_id             INTEGER NOT NULL REFERENCES film_games(id) ON DELETE CASCADE,
    play_number         INTEGER NOT NULL,
    down                SMALLINT,
    distance            TEXT NOT NULL DEFAULT '',
    situation           TEXT NOT NULL DEFAULT '',
    play_result         TEXT NOT NULL DEFAULT '',
    marks               JSONB NOT NULL DEFAULT '{}'::jsonb,
    notes               TEXT NOT NULL DEFAULT '',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_film_chartings_player
    ON film_chartings (film_player_id);
CREATE INDEX IF NOT EXISTS idx_film_chartings_grader
    ON film_chartings (grader);
CREATE INDEX IF NOT EXISTS idx_film_games_charting
    ON film_games (charting_id);
CREATE INDEX IF NOT EXISTS idx_film_plays_game
    ON film_plays (game_id, play_number);
