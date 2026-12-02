"""Sink player-id resolution: the live-class targets disease.

Stored player_ids are built by ingestion._slug() - UPPERCASE with
punctuation stripped (ROOKIE_2027_JEREMIAH_SMITH; class 2026 is
189/189 uppercase-suffixed, class 2027 81/143).  The production
target / zone / PBP writers used to construct the id as
prefix + lowercase-name-with-underscores, which matches NO stored
row, so every production recomposition silently wrote zero rows for
those players (root-caused by the December 2026 program, which
worked around it with driver-level sinks resolving real ids).

The writers now resolve the prospect's ACTUAL stored player_id by
inverting the stored ids (_stored_player_id_resolver), the same
inversion the readers use.  These tests pin that behavior on a fake
DB whose stored ids are uppercase: a composition keyed by lowercase
roster name must land on the uppercase stored id, for targets,
zones, PBP derived rows, and game logs alike.
"""

import json
import os
import sys

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402


class _FakeCursor:
    """Fake cursor in the test_target_zones / test_pbp_derived_pack
    pattern, plus one piece of simulated DB semantics: an UPDATE on
    rookie_prospect_source_data reports rowcount 1 only when the
    player_id it targets is actually a stored id."""

    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.statements.append((sql, params))
        self.rowcount = 0
        if "SELECT player_id FROM rookie_prospect_source_data" in sql:
            self._rows = [{"player_id": pid}
                          for pid in self.conn.valid_ids]
        elif "UPDATE rookie_prospect_source_data" in sql:
            # params: (targets, player_id, season)
            self.rowcount = 1 if params[1] in self.conn.valid_ids else 0
            self._rows = []
        elif "FROM rookie_prospect_pbp_game_logs" in sql:
            self._rows = self.conn.log_rows
        else:
            self._rows = []
        return self

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, valid_ids, log_rows=None):
        self.valid_ids = valid_ids
        self.log_rows = log_rows or []
        self.statements = []
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self)

    def commit(self):
        self.committed = True


def _patch_db(monkeypatch, conn):
    import dashboard_services.db as db

    monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)


def _inserts(conn, table):
    return [p for s, p in conn.statements
            if f"INSERT INTO {table}" in s]


UPPER_SMITH = "ROOKIE_2027_JEREMIAH_SMITH"


class TestUppercaseStoredIds:
    """The December disease, reproduced: stored id uppercase,
    composition keyed by lowercase roster name."""

    def test_targets_update_lands_on_uppercase_id(self, monkeypatch):
        conn = _FakeConn({UPPER_SMITH})
        _patch_db(monkeypatch, conn)
        updated, skipped = ing._write_player_targets(
            2027, 2026, {"jeremiah smith": 109},
            {"jeremiah smith": {2026: 94}})
        assert (updated, skipped) == (1, 0)
        updates = [p for s, p in conn.statements
                   if "UPDATE rookie_prospect_source_data" in s]
        assert updates == [(109, UPPER_SMITH, 2026)]

    def test_zones_land_on_uppercase_id(self, monkeypatch):
        conn = _FakeConn({UPPER_SMITH})
        _patch_db(monkeypatch, conn)
        n = ing._write_player_target_zones(
            2027, 2026,
            {"jeremiah smith": {("deep", "left"): (5, 120)}},
            {"jeremiah smith": {"games_covered": 3, "classified": 5,
                                "total": 6}})
        assert n == 1
        # Migration 069 widened the INSERT with the parity columns;
        # a (targets, yards) composition writes them NULL.
        assert _inserts(conn, "rookie_prospect_target_zones") == [
            (UPPER_SMITH, 2026, "deep", "left", 5, 120,
             None, None, None, None)]
        cov = _inserts(conn, "rookie_prospect_target_zone_coverage")
        assert cov and cov[0][0] == UPPER_SMITH

    def test_pbp_derived_lands_on_uppercase_id(self, monkeypatch):
        conn = _FakeConn({UPPER_SMITH})
        _patch_db(monkeypatch, conn)
        row = {k: 0 for k in ing._PBP_COUNTER_KEYS}
        row.update({"team": "Ohio State", "games_covered": 3,
                    "rec_top3": [50, 30], "rush_top3": [25]})
        n = ing._write_player_pbp_derived(
            2027, 2026, {"jeremiah smith": row})
        assert n == 1
        inserts = _inserts(conn, "rookie_prospect_pbp_derived")
        assert len(inserts) == 1
        assert inserts[0][0] == UPPER_SMITH

    def test_game_logs_land_on_uppercase_id_and_merge_stored(
            self, monkeypatch):
        existing = [{"g": 1, "opp": "Akron", "rec_yds": 50}]
        conn = _FakeConn({UPPER_SMITH}, log_rows=[
            {"player_id": UPPER_SMITH, "season": 2026,
             "games": existing}])
        _patch_db(monkeypatch, conn)
        n = ing._write_player_game_logs(2027, 2026, {
            "jeremiah smith": [{"g": 2, "opp": "Maryland",
                                "rec_yds": 99}]})
        assert n == 1
        inserts = _inserts(conn, "rookie_prospect_pbp_game_logs")
        assert len(inserts) == 1
        assert inserts[0][0] == UPPER_SMITH
        games = json.loads(inserts[0][2])
        # The stored game survived the merge under the resolved id.
        assert [g["g"] for g in games] == [1, 2]


class TestResolutionForms:
    def test_lowercase_stored_id_still_resolves(self, monkeypatch):
        pid = "ROOKIE_2027_jeremiah_smith"
        conn = _FakeConn({pid})
        _patch_db(monkeypatch, conn)
        n = ing._write_player_target_zones(
            2027, 2026,
            {"jeremiah smith": {("deep", "left"): (5, 120)}},
            {"jeremiah smith": {"games_covered": 3, "classified": 5,
                                "total": 6}})
        assert n == 1
        assert _inserts(conn, "rookie_prospect_target_zones") == [
            (pid, 2026, "deep", "left", 5, 120,
             None, None, None, None)]

    def test_punctuation_roster_spelling_resolves(self, monkeypatch):
        # Stored slug strips the periods (KC_CONCEPCION); the roster
        # composition keys him "k.c. concepcion".
        pid = "ROOKIE_2026_KC_CONCEPCION"
        conn = _FakeConn({pid})
        _patch_db(monkeypatch, conn)
        n = ing._write_player_target_zones(
            2026, 2025,
            {"k.c. concepcion": {("short", "middle"): (4, 33)}},
            {"k.c. concepcion": {"games_covered": 2, "classified": 4,
                                 "total": 4}})
        assert n == 1
        assert _inserts(conn, "rookie_prospect_target_zones") == [
            (pid, 2025, "short", "middle", 4, 33,
             None, None, None, None)]

    def test_non_prospect_names_write_nothing(self, monkeypatch):
        conn = _FakeConn({UPPER_SMITH})
        _patch_db(monkeypatch, conn)
        updated, skipped = ing._write_player_targets(
            2027, 2026, {"random roster": 12}, {})
        assert (updated, skipped) == (0, 0)
        assert not [s for s, _p in conn.statements
                    if "UPDATE rookie_prospect_source_data" in s]
        assert ing._write_player_target_zones(
            2027, 2026,
            {"random roster": {("deep", "left"): (5, 120)}},
            {"random roster": {"games_covered": 1, "classified": 5,
                               "total": 5}}) == 0
        row = {k: 0 for k in ing._PBP_COUNTER_KEYS}
        assert ing._write_player_pbp_derived(
            2027, 2026, {"random roster": row}) == 0
        assert ing._write_player_game_logs(
            2027, 2026, {"random roster": [{"g": 1}]}) == 0

    def test_ambiguous_name_key_is_dropped(self, monkeypatch):
        # Two distinct stored ids invert to the same name key: the
        # resolver refuses to guess, exactly like the December
        # driver-level workaround.
        conn = _FakeConn({"ROOKIE_2027_JOHN_SMITH",
                          "ROOKIE_2027_John_Smith"})
        _patch_db(monkeypatch, conn)
        n = ing._write_player_target_zones(
            2027, 2026,
            {"john smith": {("deep", "left"): (5, 120)}},
            {"john smith": {"games_covered": 1, "classified": 5,
                            "total": 5}})
        assert n == 0


class TestResolver:
    def test_resolver_inverts_stored_ids(self, monkeypatch):
        conn = _FakeConn({UPPER_SMITH})
        _patch_db(monkeypatch, conn)
        import dashboard_services.db as db

        with db.get_conn() as c:
            with c.cursor() as cur:
                resolver = ing._stored_player_id_resolver(cur, 2027, 2026)
        assert resolver["jeremiah smith"] == UPPER_SMITH
        assert ing._resolve_player_id(resolver, "jeremiah smith") \
            == UPPER_SMITH
        assert ing._resolve_player_id(resolver, "nobody here") is None
