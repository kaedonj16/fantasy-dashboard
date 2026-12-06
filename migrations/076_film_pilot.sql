-- 076: Film Room — Blind Pilot set + pilot state.
--
-- The Kaedon-approved blind pilot set (2026-12-06): 51 players
-- (2025 class: 26, 2026 class: 25), seeded from
-- prospect-runs/film_pilot_candidates_2026-12-06.md. Rows carry the
-- candidate identity only (name, class, position, school); the
-- player_ref is resolved at serve time by exact
-- name + class + position against rookie_prospects /
-- prospect_class_archive — the same records the Film Room picker
-- uses — never stored here, never fuzzy-matched.
--
-- film_pilot_state is a single-row (id = 1) settings row: while
-- is_complete is FALSE the pilot is active and the server rejects
-- new chartings / new games for non-pilot players. Marking the
-- pilot complete only unlocks charting; it touches no prospect
-- model, grade, or gate panel.

CREATE TABLE IF NOT EXISTS film_pilot_players (
    id                SERIAL PRIMARY KEY,
    player_name       TEXT NOT NULL,
    draft_class_year  INTEGER NOT NULL,
    position          TEXT NOT NULL,
    school            TEXT,
    sort_order        INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (player_name, draft_class_year, position)
);

CREATE TABLE IF NOT EXISTS film_pilot_state (
    id            INTEGER PRIMARY KEY,
    is_complete   BOOLEAN NOT NULL DEFAULT FALSE,
    completed_by  TEXT,
    completed_at  TIMESTAMPTZ,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO film_pilot_state (id, is_complete)
VALUES (1, FALSE)
ON CONFLICT (id) DO NOTHING;

INSERT INTO film_pilot_players
    (player_name, draft_class_year, position, school, sort_order)
VALUES
    ('Jaxson Dart', 2025, 'QB', 'Mississippi', 1),
    ('Kyle McCord', 2025, 'QB', 'Syracuse', 2),
    ('Cam Ward', 2025, 'QB', 'Miami', 3),
    ('Shedeur Sanders', 2025, 'QB', 'Colorado', 4),
    ('Tyler Shough', 2025, 'QB', 'Louisville', 5),
    ('Ashton Jeanty', 2025, 'RB', 'Boise State', 6),
    ('Omarion Hampton', 2025, 'RB', 'North Carolina', 7),
    ('TreVeyon Henderson', 2025, 'RB', 'Ohio State', 8),
    ('Quinshon Judkins', 2025, 'RB', 'Ohio State', 9),
    ('Kaleb Johnson', 2025, 'RB', 'Iowa', 10),
    ('Dylan Sampson', 2025, 'RB', 'Tennessee', 11),
    ('Cam Skattebo', 2025, 'RB', 'Arizona State', 12),
    ('Tetairoa McMillan', 2025, 'WR', 'Arizona', 13),
    ('Travis Hunter', 2025, 'WR', 'Colorado', 14),
    ('Emeka Egbuka', 2025, 'WR', 'Ohio State', 15),
    ('Luther Burden III', 2025, 'WR', 'Missouri', 16),
    ('Tai Felton', 2025, 'WR', 'Maryland', 17),
    ('Jayden Higgins', 2025, 'WR', 'Iowa State', 18),
    ('Matthew Golden', 2025, 'WR', 'Texas', 19),
    ('Elic Ayomanor', 2025, 'WR', 'Stanford', 20),
    ('Isaac TeSlaa', 2025, 'WR', 'Arkansas', 21),
    ('Colston Loveland', 2025, 'TE', 'Michigan', 22),
    ('Tyler Warren', 2025, 'TE', 'Penn State', 23),
    ('Oronde Gadsden II', 2025, 'TE', 'Syracuse', 24),
    ('Harold Fannin Jr.', 2025, 'TE', 'Bowling Green', 25),
    ('Elijah Arroyo', 2025, 'TE', 'Miami', 26),
    ('Fernando Mendoza', 2026, 'QB', 'Indiana', 27),
    ('Ty Simpson', 2026, 'QB', 'Alabama', 28),
    ('Cade Klubnik', 2026, 'QB', 'Clemson', 29),
    ('Carson Beck', 2026, 'QB', 'Miami', 30),
    ('Drew Allar', 2026, 'QB', 'Penn State', 31),
    ('Jeremiyah Love', 2026, 'RB', 'Notre Dame', 32),
    ('Jadarian Price', 2026, 'RB', 'Notre Dame', 33),
    ('Eli Heidenreich', 2026, 'RB', 'Navy', 34),
    ('Emmett Johnson', 2026, 'RB', 'Nebraska', 35),
    ('Nicholas Singleton', 2026, 'RB', 'Penn State', 36),
    ('Jonah Coleman', 2026, 'RB', 'Washington', 37),
    ('Carnell Tate', 2026, 'WR', 'Ohio State', 38),
    ('Jordyn Tyson', 2026, 'WR', 'Arizona State', 39),
    ('Makai Lemon', 2026, 'WR', 'USC', 40),
    ('KC Concepcion', 2026, 'WR', 'Texas A&M', 41),
    ('Denzel Boston', 2026, 'WR', 'Washington', 42),
    ('Omar Cooper Jr.', 2026, 'WR', 'Indiana', 43),
    ('Germie Bernard', 2026, 'WR', 'Alabama', 44),
    ('Antonio Williams', 2026, 'WR', 'Clemson', 45),
    ('Elijah Sarratt', 2026, 'WR', 'Indiana', 46),
    ('Kenyon Sadiq', 2026, 'TE', 'Oregon', 47),
    ('Eli Stowers', 2026, 'TE', 'Vanderbilt', 48),
    ('Max Klare', 2026, 'TE', 'Ohio State', 49),
    ('Justin Joly', 2026, 'TE', 'N.C. State', 50),
    ('Oscar Delp', 2026, 'TE', 'Georgia', 51)
ON CONFLICT (player_name, draft_class_year, position) DO NOTHING;
