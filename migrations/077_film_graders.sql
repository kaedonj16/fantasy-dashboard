-- 077: Film Room — portal-managed graders (Prospect Scouting).
--
-- The second grader can be added from inside the portal by the owner
-- (Kaedon) instead of only through the FILM_ROOM_USERS env var: the
-- app cannot rewrite its own env on Render, so portal-added graders
-- persist here. password_hash is a Werkzeug password hash, exactly as
-- scripts/film_room_user.py generates for FILM_ROOM_USERS entries;
-- plaintext passwords are never stored. scouting_auth accepts BOTH
-- stores: an env entry stays valid, a row here shadows the env hash
-- for the same username, and a row with disabled = TRUE revokes that
-- username entirely (the portal's Remove on an env-configured grader
-- writes such a tombstone row, since the env entry itself cannot be
-- deleted from inside the app).

CREATE TABLE IF NOT EXISTS film_graders (
    username            TEXT PRIMARY KEY,
    password_hash       TEXT,
    disabled            BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
