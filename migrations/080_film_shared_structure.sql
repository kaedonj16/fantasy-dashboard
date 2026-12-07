-- 080: Film Room — shared games/plays structure, per-scout ratings.
--
-- Kaedon's ruling (2026-12-06): the STRUCTURE belongs to the player,
-- the RATING belongs to the scout. Before this migration every
-- charting (player, position, grader) owned its own games and plays,
-- so the second scout had to re-enter the same games and the same
-- play rows (downs, distances, situations, results) before rating
-- anything. Now games and plays hang off (player, charted position)
-- and are shared by both scouts; what stays private per scout moves
-- out to its own tables:
--
--   * film_play_marks (play, grader): the scout's trait marks
--     (JSONB, as film_plays.marks held them) and notes for one play.
--   * film_game_completions (game, grader): a game's complete flag
--     becomes one row per scout who marked it complete; it locks
--     THAT scout's marks and freezes the game's structure for both.
--
-- Data carry is lossless: every existing game/play becomes the
-- shared structure (added_by = the grader whose charting owned it),
-- every game's is_complete becomes that grader's completion row,
-- and every play's marks/notes move to a film_play_marks row under
-- their original author. The legacy columns are dropped only after
-- the carry, in this same file.

CREATE TABLE IF NOT EXISTS film_play_marks (
    play_id             INTEGER NOT NULL REFERENCES film_plays(id) ON DELETE CASCADE,
    grader              TEXT NOT NULL,
    marks               JSONB NOT NULL DEFAULT '{}'::jsonb,
    notes               TEXT NOT NULL DEFAULT '',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (play_id, grader)
);

CREATE TABLE IF NOT EXISTS film_game_completions (
    game_id             INTEGER NOT NULL REFERENCES film_games(id) ON DELETE CASCADE,
    grader              TEXT NOT NULL,
    completed_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (game_id, grader)
);

-- Games become shared: they key on (player, charted position) and
-- remember which scout added them.
ALTER TABLE film_games ADD COLUMN IF NOT EXISTS film_player_id INTEGER
    REFERENCES film_players(id);
ALTER TABLE film_games ADD COLUMN IF NOT EXISTS charted_position TEXT;
ALTER TABLE film_games ADD COLUMN IF NOT EXISTS added_by TEXT NOT NULL DEFAULT '';

UPDATE film_games g
SET film_player_id = c.film_player_id,
    charted_position = c.charted_position,
    added_by = c.grader
FROM film_chartings c
WHERE c.id = g.charting_id AND g.film_player_id IS NULL;

-- A completed game was completed by the grader who owned it.
INSERT INTO film_game_completions (game_id, grader)
SELECT g.id, c.grader
FROM film_games g
JOIN film_chartings c ON c.id = g.charting_id
WHERE g.is_complete
ON CONFLICT DO NOTHING;

-- Plays remember their author the same way, and each play's
-- marks/notes move under their original author.
ALTER TABLE film_plays ADD COLUMN IF NOT EXISTS added_by TEXT NOT NULL DEFAULT '';

UPDATE film_plays p
SET added_by = c.grader
FROM film_games g
JOIN film_chartings c ON c.id = g.charting_id
WHERE p.game_id = g.id AND p.added_by = '';

INSERT INTO film_play_marks (play_id, grader, marks, notes)
SELECT p.id, c.grader, p.marks, p.notes
FROM film_plays p
JOIN film_games g ON g.id = p.game_id
JOIN film_chartings c ON c.id = g.charting_id
WHERE p.marks <> '{}'::jsonb OR p.notes <> ''
ON CONFLICT DO NOTHING;

-- Every game had a charting (charting_id was NOT NULL), so the
-- backfill above covers all rows; pin the shared key NOT NULL and
-- drop the per-author columns the model replaces.
ALTER TABLE film_games ALTER COLUMN film_player_id SET NOT NULL;
ALTER TABLE film_games ALTER COLUMN charted_position SET NOT NULL;
ALTER TABLE film_games DROP COLUMN IF EXISTS charting_id;
ALTER TABLE film_games DROP COLUMN IF EXISTS is_complete;
ALTER TABLE film_plays DROP COLUMN IF EXISTS marks;
ALTER TABLE film_plays DROP COLUMN IF EXISTS notes;

CREATE INDEX IF NOT EXISTS idx_film_games_player_pos
    ON film_games (film_player_id, charted_position);
CREATE INDEX IF NOT EXISTS idx_film_play_marks_grader
    ON film_play_marks (grader);
