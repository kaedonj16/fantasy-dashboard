-- 084: Film Room — split the single Situation select into two.
--
-- The old situation vocabulary mixed three axes into one mutually
-- exclusive pick: play type (Play-action, RPO, Screen, Deep shot),
-- field zone (Red zone, Goal line), and clock (Two-minute). A
-- play-action pass from the 8 in the two-minute drill is all three,
-- and the single select forced one, so the per-trait situation
-- counts quietly lost the other two. Every play now carries one
-- Type and one Context:
--
--   play_type:    Standard, Play-action, RPO, Screen, Deep shot,
--                 Broken play (new: the called play dies, the QB
--                 scrambles, everyone improvises)
--   play_context: Open field, Red zone, Goal line, Two-minute
--                 (fixed boundary: Goal line is inside the 5,
--                 Red zone is the 6 to the 20)
--
-- Backfill, per stored situation value: a type value becomes that
-- Type with Context Open field; a zone/clock value becomes Type
-- Standard with that value as the Context; a blank (or
-- off-vocabulary) situation stays blank in both. The old situation
-- column is left in place and is no longer written.

ALTER TABLE film_plays ADD COLUMN IF NOT EXISTS play_type TEXT NOT NULL DEFAULT '';
ALTER TABLE film_plays ADD COLUMN IF NOT EXISTS play_context TEXT NOT NULL DEFAULT '';

UPDATE film_plays
SET play_type = CASE situation
        WHEN 'Standard' THEN 'Standard'
        WHEN 'Play-action' THEN 'Play-action'
        WHEN 'RPO' THEN 'RPO'
        WHEN 'Screen' THEN 'Screen'
        WHEN 'Deep shot' THEN 'Deep shot'
        WHEN 'Red zone' THEN 'Standard'
        WHEN 'Goal line' THEN 'Standard'
        WHEN 'Two-minute' THEN 'Standard'
        ELSE ''
    END,
    play_context = CASE situation
        WHEN 'Standard' THEN 'Open field'
        WHEN 'Play-action' THEN 'Open field'
        WHEN 'RPO' THEN 'Open field'
        WHEN 'Screen' THEN 'Open field'
        WHEN 'Deep shot' THEN 'Open field'
        WHEN 'Red zone' THEN 'Red zone'
        WHEN 'Goal line' THEN 'Goal line'
        WHEN 'Two-minute' THEN 'Two-minute'
        ELSE ''
    END
WHERE situation IS NOT NULL AND situation <> ''
  AND play_type = '' AND play_context = '';
