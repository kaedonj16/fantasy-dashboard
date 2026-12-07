-- 083: Per-account default league.
--
-- A user can set one of their saved leagues as the default: opening the
-- site then goes straight to that league instead of the league picker.
-- Stored on accounts next to the last_active_* columns, following the
-- same pattern (nullable TEXT/INTEGER, no default). The runtime also
-- adds these via init_accounts_tables, so this migration and the code
-- are interchangeable; a default pointing at a league the account no
-- longer owns is ignored at resolution time, never an error.

ALTER TABLE accounts ADD COLUMN IF NOT EXISTS default_platform TEXT;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS default_league_id TEXT;
ALTER TABLE accounts ADD COLUMN IF NOT EXISTS default_season INTEGER;
