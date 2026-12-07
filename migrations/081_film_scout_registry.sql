-- 081: Film Room — the scout registry (supersedes the exactly-two-
-- passwords model of 077-079).
--
-- Login stays password-only: WHICH password matches decides who you
-- are. The owner is ADMIN_PASSWORD (not stored here). Every other
-- scout is a row in film_graders: the password IS the identity, so
-- each scout has their own password, and the owner manages the whole
-- registry from the portal's Scouts card (add / label / set / reveal
-- / remove). The row the second-password model kept under the fixed
-- key 'grader' becomes scout #1: it gains a display label here, and
-- its key, hash, encrypted copy, and every mark/completion authored
-- under 'grader' are untouched, so the current second scout loses
-- nothing.
--
-- label is a display name the owner sets to tell scouts apart in
-- status lists; it is NOT a credential (nothing is typed but the
-- password at sign-in) and it is editable without touching the key,
-- so authorship stays stable across renames. New scouts get a
-- generated key (label slug + short suffix) at creation; keys never
-- change after that.
--
-- Removal stays the tombstone from 077: disabled = TRUE with the
-- credentials cleared — sign-in stops at once and live sessions
-- revoke on their next request, while the scout's marks and
-- completions remain in the film tables under their key.

ALTER TABLE film_graders ADD COLUMN IF NOT EXISTS label TEXT;

UPDATE film_graders
SET label = 'Scout 1'
WHERE username = 'grader' AND (label IS NULL OR label = '');
