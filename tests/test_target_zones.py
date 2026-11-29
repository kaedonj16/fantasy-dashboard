"""Target maps: per-player target zone splits from play-by-play.

The derivation extends the validated targets parse: direction from
the play text's descriptor, depth from air yards (line of scrimmage
vs the text's target point) with the descriptor as fallback.  A
target with neither stays unclassified - per game, classified +
unclassified == derived targets, always.  Storage replaces a
player-season's rows per composition (never double-adds), and the
profile API emits the splits with their honestly counted coverage.

Fixtures use real Ohio State 2026 play texts (Jeremiah Smith, week 6
vs Maryland) with the line of scrimmage set explicitly.
"""

import glob
import os
import sys

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402

SMITH_DEEP_LEFT_TD = (
    "Shotgun #10 J.Sayin pass complete short left to #4 J.Smith "
    "caught at Maryla44, for 40 yards to the Maryla00 TOUCHDOWN")
SMITH_DEEP_RIGHT_INC = (
    "Shotgun #10 J.Sayin pass incomplete deep right to #4 J.Smith "
    "thrown to Maryla18 broken up by #5 D.Carey")


def _play(text, **kw):
    play = {"playText": text, "offense": "Ohio State",
            "defense": "Maryland", "gameId": 401858483}
    play.update(kw)
    return play


def _roster_maps():
    return ing._build_roster_maps([
        {"firstName": "Jeremiah", "lastName": "Smith", "jersey": 4},
        {"firstName": "Julian", "lastName": "Sayin", "jersey": 10},
    ])


class TestClassifyTargetZone:
    def test_short_left_from_air_yards(self):
        # LOS at the Maryland 50 (yardsToGoal 50), caught at the
        # Maryland 44: air yards = 50 - 44 = 6 -> short.
        play = _play(SMITH_DEEP_LEFT_TD, yardsToGoal=50, yardsGained=40)
        assert ing._classify_target_zone(play) == ("short", "left")

    def test_air_yards_beat_the_descriptor(self):
        # Same text, LOS at the Maryland 40: the catch point is 4
        # yards BEHIND the line -> behind, despite "short" wording.
        play = _play(SMITH_DEEP_LEFT_TD, yardsToGoal=40, yardsGained=40)
        assert ing._classify_target_zone(play) == ("behind", "left")

    def test_deep_right_from_air_yards(self):
        # LOS at the Maryland 45, thrown to the Maryland 18:
        # air yards = 45 - 18 = 27 -> deep.
        play = _play(SMITH_DEEP_RIGHT_INC, yardsToGoal=45, yardsGained=0)
        assert ing._classify_target_zone(play) == ("deep", "right")

    def test_descriptor_fallback_without_a_target_point(self):
        play = _play(
            "Shotgun #10 J.Sayin pass incomplete deep right to "
            "#4 J.Smith broken up by #5 D.Carey")
        assert ing._classify_target_zone(play) == ("deep", "right")

    def test_screen_wording_is_behind(self):
        play = _play(
            "Shotgun #10 J.Sayin pass complete screen left to "
            "#4 J.Smith for 2 yards")
        assert ing._classify_target_zone(play) == ("behind", "left")

    def test_no_descriptor_no_zone(self):
        play = _play(
            "Shotgun #10 J.Sayin pass complete to #4 J.Smith for "
            "12 yards to the Maryla30", yardsToGoal=42, yardsGained=12)
        assert ing._classify_target_zone(play) is None


class TestDeriveGameZones:
    def test_zones_partition_the_derived_targets(self):
        by_jersey, by_name, roster_names = _roster_maps()
        plays = [
            _play(SMITH_DEEP_LEFT_TD, id="p1", yardsToGoal=50,
                  yardsGained=40),
            _play(SMITH_DEEP_RIGHT_INC, id="p2", yardsToGoal=45,
                  yardsGained=0),
            _play("Shotgun #10 J.Sayin pass complete to #4 J.Smith "
                  "for 12 yards to the Maryla30",
                  id="p3", yardsToGoal=42, yardsGained=12),
            _play("Shotgun #10 J.Sayin rush middle for 3 yards",
                  id="p4", yardsGained=3),
        ]
        derived = ing._derive_game_targets(
            plays, "Ohio State", by_jersey, by_name, roster_names)
        assert derived["targets"]["jeremiah smith"] == 3
        assert derived["receptions"]["jeremiah smith"] == 2
        zones = derived["zones"]["jeremiah smith"]
        assert zones[("short", "left")] == {"targets": 1, "yards": 40}
        assert zones[("deep", "right")] == {"targets": 1, "yards": 0}
        classified = sum(c["targets"] for c in zones.values())
        unclassified = derived["targets"]["jeremiah smith"] - classified
        assert classified == 2
        assert unclassified == 1
        # The invariant: zones + unclassified == derived targets.
        assert classified + unclassified == 3


class _FakeCursor:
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
        if "FROM rookie_prospect_source_data" in sql:
            self._rows = [{"player_id": pid}
                          for pid in self.conn.valid_ids]
        else:
            self._rows = []
        return self

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, valid_ids):
        self.valid_ids = valid_ids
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


class TestWritePlayerTargetZones:
    def test_recomposition_replaces_never_adds(self, monkeypatch):
        import dashboard_services.db as db

        prefix = ing._player_id_prefix(2027)
        pid = prefix + "jeremiah_smith"
        conn = _FakeConn({pid})
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        n = ing._write_player_target_zones(
            2027, 2026,
            {"jeremiah smith": {("deep", "left"): (5, 120)}},
            {"jeremiah smith": {"games_covered": 3, "classified": 5,
                                "total": 6}})
        assert n == 1
        first = list(conn.statements)
        assert any("DELETE FROM rookie_prospect_target_zones" in s
                   for s, _p in first)
        inserts = [p for s, p in first
                   if "INSERT INTO rookie_prospect_target_zones" in s]
        assert inserts == [(pid, 2026, "deep", "left", 5, 120)]

        conn.statements.clear()
        n = ing._write_player_target_zones(
            2027, 2026,
            {"jeremiah smith": {("short", "left"): (3, 30)}},
            {"jeremiah smith": {"games_covered": 4, "classified": 3,
                                "total": 3}})
        assert n == 1
        second = list(conn.statements)
        # The second composition deletes first and inserts ONLY its
        # own cells: the deep/left cell from composition one is gone,
        # not added to.
        assert any("DELETE FROM rookie_prospect_target_zones" in s
                   for s, _p in second)
        inserts = [p for s, p in second
                   if "INSERT INTO rookie_prospect_target_zones" in s]
        assert inserts == [(pid, 2026, "short", "left", 3, 30)]

    def test_non_prospect_names_are_not_written(self, monkeypatch):
        import dashboard_services.db as db

        conn = _FakeConn(set())
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        n = ing._write_player_target_zones(
            2027, 2026,
            {"random roster": {("deep", "left"): (5, 120)}},
            {"random roster": {"games_covered": 3, "classified": 5,
                               "total": 6}})
        assert n == 0


class _ApiCursor:
    def __init__(self, rows=None, row=None):
        self._rows = rows or []
        self._row = row

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._row


class _ApiConn:
    def __init__(self, zone_rows, cov_row):
        self.zone_rows = zone_rows
        self.cov_row = cov_row

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        if "target_zone_coverage" in sql:
            return _ApiCursor(row=self.cov_row)
        if "rookie_prospect_target_zones" in sql:
            return _ApiCursor(rows=self.zone_rows)
        return _ApiCursor()


class TestTargetZonesPayload:
    def test_payload_shape(self, monkeypatch):
        import dashboard_services.db as db
        from dashboard_services.rookie_api import _target_zones_payload

        zone_rows = [
            {"season": 2026, "depth": "deep", "direction": "left",
             "targets": 5, "yards": 120},
            {"season": 2026, "depth": "short", "direction": "middle",
             "targets": 3, "yards": 30},
            {"season": 2025, "depth": "deep", "direction": "left",
             "targets": 9, "yards": 200},
        ]
        cov = {"games_covered": 11, "classified_targets": 8,
               "total_targets": 10}
        conn = _ApiConn(zone_rows, cov)
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        payload = _target_zones_payload(
            "ROOKIE_2027_jeremiah_smith",
            [{"season": 2026, "games_played": 11},
             {"season": 2025, "games_played": 13}])
        assert payload["season"] == 2026  # latest season WITH splits
        assert payload["games_covered"] == 11
        assert payload["games_played"] == 11
        assert payload["classified_share"] == 0.8
        assert len(payload["cells"]) == 12
        by_cell = {(c["depth"], c["direction"]): c
                   for c in payload["cells"]}
        assert by_cell[("deep", "left")]["targets"] == 5
        assert by_cell[("deep", "left")]["yards"] == 120
        assert by_cell[("behind", "right")]["targets"] == 0

    def test_no_splits_no_payload(self, monkeypatch):
        import dashboard_services.db as db
        from dashboard_services.rookie_api import _target_zones_payload

        conn = _ApiConn([], None)
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        assert _target_zones_payload("ROOKIE_2027_nobody", []) is None


class TestSurfaces:
    def test_migration_creates_both_tables(self):
        hits = glob.glob(os.path.join(_REPO, "migrations", "064_*.sql"))
        assert hits, "migration 064 missing"
        sql = open(hits[0]).read()
        assert "rookie_prospect_target_zones" in sql
        assert "rookie_prospect_target_zone_coverage" in sql

    def test_both_modal_renderers_carry_the_map(self):
        page = open(os.path.join(
            _REPO, "dashboard_services", "pages", "rookies_page.py")).read()
        app = open(os.path.join(_REPO, "static", "app.js")).read()
        css = open(os.path.join(_REPO, "static", "dashboard.css")).read()
        assert "function rkRcRenderTargetMap" in page
        assert "function rcfRcRenderTargetMap" in app
        assert "Target Map" in page and "Target Map" in app
        assert "Targets by depth and direction" in page
        assert "Targets by depth and direction" in app
        assert ".rc-zmap" in css
