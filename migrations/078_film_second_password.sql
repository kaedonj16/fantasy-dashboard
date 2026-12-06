-- 078: Film Room — password-only portal login (supersedes the
-- username-based grader model of 077).
--
-- There are no usernames anymore: exactly two passwords exist. The
-- owner's is ADMIN_PASSWORD (not stored here); the second password —
-- scouting-only, set by the owner from inside the portal — is the
-- single film_graders row under the fixed grader identity 'grader',
-- stored as a Werkzeug hash, exactly as 077 established. Any other
-- rows are leftovers of the username model and are meaningless now
-- (scouting_auth reads only the 'grader' row), so they are removed
-- rather than left to confuse the store.

DELETE FROM film_graders WHERE username <> 'grader';
