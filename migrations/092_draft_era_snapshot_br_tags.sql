-- BR tags on draft-era snapshots (Buy / Fade / Upside Shot, v1).
--
-- The tag that was live for a segment's draft season is a draft-era
-- input like any other: when the draft ADP crawler writes a snapshot
-- row while a BR tag edition is live for that season, it also stores
-- the player's frozen tag (verb / confidence / edition) on the row.
-- First-write-wins (ON CONFLICT DO NOTHING on the writer) keeps the
-- earliest capture, so a later crawl can never repaint a newer
-- opinion onto an old draft. Drafts graded before an edition existed
-- keep NULL: no retroactive tags, ever.
--
-- Additive only: three nullable columns, no existing column changes.
ALTER TABLE draft_era_snapshots
    ADD COLUMN IF NOT EXISTS br_tag_verb TEXT,
    ADD COLUMN IF NOT EXISTS br_tag_confidence TEXT,
    ADD COLUMN IF NOT EXISTS br_tag_edition TEXT;
