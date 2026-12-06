-- 079: Film Room — encrypted copy of the second password.
--
-- The second password stays verifiable through its Werkzeug hash
-- (password_hash, migrations 077/078), but the owner also needs to
-- VIEW it from the portal's Passwords card, which a hash cannot do.
-- set_second_password therefore also stores a Fernet-encrypted copy
-- here (dashboard_services.scouting_auth, keyed from the server
-- credential secret, the same derivation accounts.py uses for stored
-- provider credentials). The encrypted copy is written on set/change
-- and cleared with the row on remove. It is never logged and never
-- returned anywhere except the owner-only reveal endpoint.

ALTER TABLE film_graders ADD COLUMN IF NOT EXISTS password_enc TEXT;
