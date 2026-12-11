-- 087: Guide poll votes.
--
-- Reader polls on the Dynasty Outlook guides and the Carnell Tate
-- trade-poll guide (the same polls the X threads ran). One row is one
-- browser's vote: the voter is a random token from a long-lived
-- httpOnly cookie, never an account, and the PRIMARY KEY on
-- (poll_id, voter_token) is the dedupe: a repeat vote is a no-op, not
-- a second vote and never a vote change. Poll ids and option keys are
-- validated server-side against the registry in routes/guide_polls.py;
-- this table stores keys only, never labels. Results are served as
-- percentages only; raw counts never leave the server.
--
-- The runtime also creates this table idempotently on first use
-- (routes/guide_polls.py), so this migration and the code are
-- interchangeable, following the same pattern as 083.

CREATE TABLE IF NOT EXISTS guide_poll_votes (
    poll_id     TEXT NOT NULL,
    option_key  TEXT NOT NULL,
    voter_token TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (poll_id, voter_token)
);
