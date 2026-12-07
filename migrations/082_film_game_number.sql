-- 082: Film Room — the game-number anchor on shared plays.
--
-- Kaedon's caveat (2026-12-07): when several scouts chart the same
-- player, the first scout adds plays but skips the ones the player
-- is not in. Rows numbered by ADD order hide those skips — the
-- second scout, watching the film in game order, cannot tell which
-- game plays are missing or where a play they spot belongs. So
-- every play now carries its GAME NUMBER: the offense's play number
-- in the game's real sequence (the numbering a scout charting "the
-- first 46 plays of their offense" already thinks in). The grid
-- displays game numbers, renders the gaps between them as "not
-- charted" lines, and adds/renumbers/drag all key on them.
--
-- Backfill: existing plays take game numbers from their current
-- play_number ORDER within each game (dense rank, not the raw
-- play_number value — a play deleted before this migration must not
-- leave a phantom "not charted" gap). Plays were added in game
-- sequence under the shared-structure model, so the k-th play of a
-- game is game play k.
--
-- The unique index hardens the service rule (one play per game
-- number per game); NULLs never conflict, so a legacy row that
-- somehow missed the backfill cannot block writes.

ALTER TABLE film_plays ADD COLUMN IF NOT EXISTS game_number INTEGER;

UPDATE film_plays p
SET game_number = r.rn
FROM (
    SELECT id,
           ROW_NUMBER() OVER (
               PARTITION BY game_id
               ORDER BY play_number ASC, id ASC) AS rn
    FROM film_plays
) r
WHERE r.id = p.id AND p.game_number IS NULL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_film_plays_game_number
    ON film_plays (game_id, game_number);
