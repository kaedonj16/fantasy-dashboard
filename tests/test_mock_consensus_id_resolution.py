"""Consensus/entry writes resolve ids to the prospect store's own
id form (2026-12-16, the Jackson Harris audits).

The 2027 class lives in two id dialects: the original 62 players
carry the bundled seed file's lowercase ids
('ROOKIE_2027_jeremiah_smith', 'ROOKIE_2027_terrance_carter_jr.',
'ROOKIE_2027_treydez_green') because the seed populated the store,
while intake/discovery write the canonical uppercase mint
('ROOKIE_2027_JACKSON_HARRIS'). Writers that mint an id from a name
(the scraped-entry writers, the scraped consensus builder) produce
the uppercase form, so before this fix:

- the entry writers' EXISTS gate compared the uppercase mint
  against lowercase stored ids and silently skipped every scraped
  mock entry for the seed class (2027 stored zero entries);
- a consensus map keyed in the wrong dialect would persist rows
  that join to nobody, silently suppressing the projected pick.

The fix: build_seed_consensus mints keys from name + class year
(never the seed file's raw id), and every persisted row passes
through pipeline._stored_id_resolver — exact match, case fold, or
punctuation-insensitive fold — landing on the store's own id, or
is dropped with a warning instead of written unjoinable.

Also pinned here: the modal's serve-time season loader
(rookie_api._SEASON_COLS) must carry every input the model's
per-season production price reads, or the priced-season price the
modal prints diverges from the grade's own price for the same
season (Harris 2025 printed 67.4 against the graded 62.97 on the
same basis before the loader grew the team/room columns).

Synthetic data only; no DB needed.
"""

import os
import sys

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_building"))

from data_building.rookie_pipeline.mock_draft_consensus import (  # noqa: E402
    build_mock_draft_consensus_from_scraped, player_id_for)
from data_building.rookie_pipeline.pipeline import (  # noqa: E402
    build_seed_consensus, upsert_mock_consensus)


class TestCanonicalMint:
    def test_player_id_for(self):
        assert player_id_for(2027, "Jeremiah Smith") == \
            "ROOKIE_2027_JEREMIAH_SMITH"
        assert player_id_for(2027, "Terrance Carter Jr.") == \
            "ROOKIE_2027_TERRANCE_CARTER_JR"
        assert player_id_for(2027, "Trey'Dez Green") == \
            "ROOKIE_2027_TREY_DEZ_GREEN"

    def test_scraped_consensus_mints_canonical_ids(self):
        out = build_mock_draft_consensus_from_scraped(
            [{"player_name": "Terrance Carter Jr.", "position": "TE",
              "school": "Texas Tech", "projected_pick": 54}], 2027)
        assert list(out) == ["ROOKIE_2027_TERRANCE_CARTER_JR"]


class TestSeedConsensusMinting:
    def test_lowercase_seed_id_is_not_trusted(self):
        # The production seed shape: the file's own id is lowercase.
        out = build_seed_consensus([{
            "player_id": "ROOKIE_2027_jeremiah_smith",
            "name": "Jeremiah Smith", "draft_class_year": 2027,
            "projected_pick": 2, "position": "WR",
            "school": "Ohio State"}])
        assert list(out) == ["ROOKIE_2027_JEREMIAH_SMITH"]
        assert out["ROOKIE_2027_JEREMIAH_SMITH"]["mock_sources"] == \
            ["seed_consensus"]

    def test_seed_id_with_trailing_period_is_not_trusted(self):
        out = build_seed_consensus([{
            "player_id": "ROOKIE_2027_terrance_carter_jr.",
            "name": "Terrance Carter Jr.", "draft_class_year": 2027,
            "projected_pick": 54, "position": "TE",
            "school": "Texas Tech"}])
        assert list(out) == ["ROOKIE_2027_TERRANCE_CARTER_JR"]


class _FakeCursor:
    """Minimal cursor: answers the resolver's prospect-id SELECT
    from a fixed stored-id list and records consensus INSERTs."""

    def __init__(self, stored_ids):
        self._stored = list(stored_ids)
        self._rows = []
        self.inserts = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        flat = " ".join(str(sql).split()).upper()
        if flat.startswith("SELECT PLAYER_ID FROM ROOKIE_PROSPECTS"):
            self._rows = [{"player_id": p} for p in self._stored]
            self.rowcount = len(self._rows)
        elif flat.startswith("INSERT INTO ROOKIE_MOCK_DRAFT_CONSENSUS"):
            self.inserts.append(params["player_id"])
            self.rowcount = 1
        else:  # SAVEPOINT / RELEASE
            self.rowcount = 0

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, stored_ids):
        self.cur = _FakeCursor(stored_ids)

    def cursor(self):
        return self.cur


def _consensus_entry(**over):
    # Entry-backed (num_mocks_used > 0): these tests pin ID
    # resolution at the write, and since model 3.29 a seed-only
    # entry (0 mocks, not an actual pick) is never persisted at
    # all — see test_prospect_v329.py for that gate.
    entry = {
        "projected_round": 1, "projected_pick": 2,
        "projected_pick_low": 2, "projected_pick_high": 2,
        "projected_draft_capital_score": 90.0, "num_mocks_used": 3,
        "consensus_confidence": 80.0, "mock_sources": ["cbs", "pfn"],
    }
    entry.update(over)
    return entry


class TestUpsertResolvesToStoredId:
    def test_uppercase_key_lands_on_lowercase_stored_id(self):
        conn = _FakeConn(["ROOKIE_2027_jeremiah_smith"])
        saved = upsert_mock_consensus(
            {"ROOKIE_2027_JEREMIAH_SMITH": _consensus_entry()}, 2027, conn)
        assert saved == 1
        assert conn.cur.inserts == ["ROOKIE_2027_jeremiah_smith"]

    def test_lowercase_key_lands_on_uppercase_stored_id(self):
        conn = _FakeConn(["ROOKIE_2027_JACKSON_HARRIS"])
        saved = upsert_mock_consensus(
            {"ROOKIE_2027_jackson_harris": _consensus_entry()}, 2027, conn)
        assert saved == 1
        assert conn.cur.inserts == ["ROOKIE_2027_JACKSON_HARRIS"]

    def test_apostrophe_dialect_resolves_by_squashed_fold(self):
        # Seed stores 'treydez_green'; the mint is 'TREY_DEZ_GREEN'.
        conn = _FakeConn(["ROOKIE_2027_treydez_green"])
        saved = upsert_mock_consensus(
            {"ROOKIE_2027_TREY_DEZ_GREEN": _consensus_entry()}, 2027, conn)
        assert saved == 1
        assert conn.cur.inserts == ["ROOKIE_2027_treydez_green"]

    def test_unresolvable_key_is_dropped_not_written(self):
        conn = _FakeConn(["ROOKIE_2027_jeremiah_smith"])
        saved = upsert_mock_consensus(
            {"ROOKIE_2027_NOBODY_REAL": _consensus_entry()}, 2027, conn)
        assert saved == 0
        assert conn.cur.inserts == []


# ── Serve-time season loader / model price parity (Item 3) ──────
# Jackson Harris's real stored 2025 line (Hawai'i, Mountain West):
# the audit case. Graded per-season prices through the shipped
# model: 69.69 with GP=10 stored, 62.97 with GP NULL (the basis his
# Dec-13 grade was struck on). The modal printed 67.4 because its
# loader never selected team_pass_yards, so the dominator priced
# off the stored-rating fallback instead of the pass-share branch.
HARRIS_SEASONS = [
    {"season": 2023, "games_played": 3, "team": "Stanford",
     "conference": "Pac-12", "receptions": 3, "receiving_yards": 67,
     "receiving_tds": 0, "dominator_rating": 0.016,
     "market_share_yards": 0.016, "market_share_tds": 0.0,
     "team_pass_yards": 2796, "sagarin_team_rating": None,
     "room_games": None, "room_mate_all_yds": None,
     "room_mate_rec_yds": None},
    {"season": 2024, "games_played": 2, "team": "Stanford",
     "conference": "ACC", "receptions": 3, "receiving_yards": 19,
     "receiving_tds": 1, "dominator_rating": 0.025,
     "market_share_yards": 0.005, "market_share_tds": 0.034,
     "team_pass_yards": 2295, "sagarin_team_rating": None,
     "room_games": None, "room_mate_all_yds": None,
     "room_mate_rec_yds": None},
    {"season": 2025, "games_played": 10, "team": "Hawai'i",
     "conference": "Mountain West", "receptions": 49,
     "receiving_yards": 963, "receiving_tds": 12,
     "dominator_rating": 0.306, "market_share_yards": 0.187,
     "market_share_tds": 0.316, "team_pass_yards": 3778,
     "sagarin_team_rating": None, "room_games": None,
     "room_mate_all_yds": None, "room_mate_rec_yds": None},
    {"season": 2026, "games_played": 12, "team": "LSU",
     "conference": "SEC", "receptions": 61, "receiving_yards": 925,
     "receiving_tds": 9, "dominator_rating": 0.321,
     "market_share_yards": 0.179, "market_share_tds": 0.196,
     "team_pass_yards": 3388, "sagarin_team_rating": None,
     "room_games": None, "room_mate_all_yds": None,
     "room_mate_rec_yds": None},
]


def _stripped_to_serve_cols(seasons):
    from dashboard_services.rookie_api import _SEASON_COLS
    keep = set(_SEASON_COLS)
    return [{k: v for k, v in s.items() if k in keep} for s in seasons]


class TestServePriceParity:
    def test_serve_loaded_seasons_price_like_the_model(self):
        from dashboard_services.rookie_api import _production_prices
        full, priced_full = _production_prices(
            "WR", [dict(s) for s in HARRIS_SEASONS])
        serve, priced_serve = _production_prices(
            "WR", _stripped_to_serve_cols(HARRIS_SEASONS))
        assert priced_full == priced_serve == 2025
        assert serve == full
        # The audit's graded values on this basis (GP as stored).
        assert full[2025] == 69.69
        assert full[2026] == 61.67

    def test_parity_holds_on_the_gp_null_basis(self):
        from dashboard_services.rookie_api import _production_prices
        nulled = [dict(s, games_played=None) for s in HARRIS_SEASONS]
        full, _ = _production_prices("WR", [dict(s) for s in nulled])
        serve, _ = _production_prices(
            "WR", _stripped_to_serve_cols(nulled))
        assert serve == full
        # The basis his Dec-13 grade was struck on: 62.97, not the
        # 67.4 the modal printed before the loader fix.
        assert full[2025] == 62.97
