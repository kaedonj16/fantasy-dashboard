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
                  yardsGained=40, playType="Passing Touchdown",
                  scoring=True),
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
        # The TD completion: air 50-44=6 (short), 40 yards on the
        # catch (a 20+ chunk), typed a passing TD by the feed.
        assert zones[("short", "left")] == {
            "targets": 1, "yards": 40, "receptions": 1,
            "touchdowns": 1, "big_catches": 1, "air_yards": 6}
        # The incompletion: air 45-18=27 (deep), no reception, but
        # its air yards still land (the aDOT basis counts attempts).
        assert zones[("deep", "right")] == {
            "targets": 1, "yards": 0, "receptions": 0,
            "touchdowns": 0, "big_catches": 0, "air_yards": 27}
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
        # A (targets, yards) pair is a pre-069 composition: the
        # parity columns write NULL (unknown), never zero.
        assert inserts == [(pid, 2026, "deep", "left", 5, 120,
                            None, None, None, None)]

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
        assert inserts == [(pid, 2026, "short", "left", 3, 30,
                            None, None, None, None)]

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


class TestIsReceivingTd:
    def test_play_type_signal(self):
        play = _play(SMITH_DEEP_LEFT_TD, playType="Passing Touchdown")
        assert ing._is_receiving_td(play)

    def test_scoring_flag_signal(self):
        play = _play(
            "Shotgun #10 J.Sayin pass complete short right to "
            "#4 J.Smith caught at Maryla02, for 3 yards to the "
            "Maryla00", playType="Pass Reception", scoring=True)
        assert ing._is_receiving_td(play)

    def test_nullified_td_is_not_a_td(self):
        # Real shape (Ohio State-Michigan 2026): the text says
        # TOUCHDOWN, but the feed types the play "Penalty" and
        # flags it non-scoring - the score was wiped out.
        play = _play(
            "Shotgun #10 J.Sayin pass complete deep left to "
            "#4 J.Smith caught at Maryla00, for 20 yards to the "
            "Maryla00 TOUCHDOWN nullified by penalty",
            playType="Penalty", scoring=False)
        assert not ing._is_receiving_td(play)

    def test_plain_completion_is_not_a_td(self):
        play = _play(
            "Shotgun #10 J.Sayin pass complete short right to "
            "#4 J.Smith caught at Maryla30, for 8 yards",
            playType="Pass Reception", scoring=False)
        assert not ing._is_receiving_td(play)


class TestDeriveGameParity:
    """Per-cell parity fields from real Ohio State 2026 play texts
    (the Michigan game), hand-computed."""

    def _roster(self):
        return ing._build_roster_maps([
            {"firstName": "Lincoln", "lastName": "Fahey", "jersey": 13},
            {"firstName": "Jeremiah", "lastName": "Smith", "jersey": 4},
            {"firstName": "Nate", "lastName": "Roberts", "jersey": 83},
        ])

    def _play(self, text, **kw):
        play = {"playText": text, "offense": "Ohio State",
                "defense": "Michigan", "gameId": 9001}
        play.update(kw)
        return play

    def test_per_cell_parity_fields(self):
        by_jersey, by_name, roster_names = self._roster()
        plays = [
            # Smith TD, short right: air 5-5=0, 5 yards.
            self._play(
                "Shotgun #13 L.Fahey pass complete short right to "
                "#4 J.Smith caught at Michig05, for 5 yards to the "
                "Michig00 TOUCHDOWN, clock 13:29",
                id="t1", playType="Passing Touchdown", scoring=True,
                yardsToGoal=5, yardsGained=5),
            # Smith TD, deep left: air 30-0=30, a 20+ catch.
            self._play(
                "Shotgun #13 L.Fahey pass complete deep left to "
                "#4 J.Smith caught at Mich00, for 30 yards to the "
                "Mich00 TOUCHDOWN, clock 01:45",
                id="t2", playType="Passing Touchdown", scoring=True,
                yardsToGoal=30, yardsGained=30),
            # Smith TD by the scoring flag alone (no TOUCHDOWN in
            # the text, ordinary play type): air 3-2=1, short right.
            self._play(
                "Shotgun #13 L.Fahey pass complete short right to "
                "#4 J.Smith caught at Michig02, for 3 yards to the "
                "Michig00",
                id="t3", playType="Pass Reception", scoring=True,
                yardsToGoal=3, yardsGained=3),
            # Smith TD by play type alone: air 6-4=2, short middle.
            self._play(
                "Shotgun #13 L.Fahey pass complete short middle to "
                "#4 J.Smith caught at Michig04, for 6 yards to the "
                "Michig00",
                id="t4", playType="Passing Touchdown",
                yardsToGoal=6, yardsGained=6),
            # Smith incompletion, deep right: air 45-18=27 counts
            # toward the cell's air yards, nothing else.
            self._play(
                "Shotgun #13 L.Fahey pass incomplete deep right to "
                "#4 J.Smith thrown to Michig18 broken up",
                id="t5", playType="Pass Incompletion",
                yardsToGoal=45, yardsGained=0),
            # Roberts 19 yards: air 60-(100-43)=3, short right,
            # just under the 20+ chunk line.
            self._play(
                "#13 L.Fahey pass complete short right to "
                "#83 N.Roberts caught at OhioSt43, for 19 yards to "
                "the Michig41, 1ST DOWN",
                id="t6", playType="Pass Reception",
                yardsToGoal=60, yardsGained=19),
            # Roberts 25 yards: air 39-28=11 makes it intermediate
            # despite the "short" wording, and a 20+ catch.
            self._play(
                "Shotgun #13 L.Fahey pass complete short left to "
                "#83 N.Roberts caught at Michig28, for 25 yards to "
                "the Michig14, 1ST DOWN",
                id="t7", playType="Pass Reception",
                yardsToGoal=39, yardsGained=25),
        ]
        derived = ing._derive_game_targets(
            plays, "Ohio State", by_jersey, by_name, roster_names)
        smith = derived["zones"]["jeremiah smith"]
        assert smith[("short", "right")] == {
            "targets": 2, "yards": 8, "receptions": 2,
            "touchdowns": 2, "big_catches": 0, "air_yards": 1}
        assert smith[("deep", "left")] == {
            "targets": 1, "yards": 30, "receptions": 1,
            "touchdowns": 1, "big_catches": 1, "air_yards": 30}
        assert smith[("short", "middle")] == {
            "targets": 1, "yards": 6, "receptions": 1,
            "touchdowns": 1, "big_catches": 0, "air_yards": 2}
        assert smith[("deep", "right")] == {
            "targets": 1, "yards": 0, "receptions": 0,
            "touchdowns": 0, "big_catches": 0, "air_yards": 27}
        roberts = derived["zones"]["nate roberts"]
        assert roberts[("short", "right")] == {
            "targets": 1, "yards": 19, "receptions": 1,
            "touchdowns": 0, "big_catches": 0, "air_yards": 3}
        assert roberts[("intermediate", "left")] == {
            "targets": 1, "yards": 25, "receptions": 1,
            "touchdowns": 0, "big_catches": 1, "air_yards": 11}
        # Cell receptions partition the derived receptions (every
        # completion here was classified).
        for name in ("jeremiah smith", "nate roberts"):
            cell_rec = sum(c["receptions"]
                           for c in derived["zones"][name].values())
            assert cell_rec == derived["receptions"][name]


class _StoreCursor:
    """A fake cursor backed by a real little store, so the zone
    writers and readers round-trip against each other."""

    def __init__(self, store):
        self.store = store
        self._rows = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        if s.startswith("DELETE FROM rookie_prospect_target_zones"):
            pid, season = params
            self.store["zones"] = [
                r for r in self.store["zones"]
                if not (r["player_id"] == pid and r["season"] == season)]
        elif s.startswith("INSERT INTO rookie_prospect_target_zones"):
            keys = ("player_id", "season", "depth", "direction",
                    "targets", "yards", "receptions", "touchdowns",
                    "big_catches", "air_yards")
            self.store["zones"].append(dict(zip(keys, params)))
        elif s.startswith(
                "INSERT INTO rookie_prospect_target_zone_team_totals"):
            season, team, air = params
            self.store["team_air"][(season, team)] = air
        elif "FROM rookie_prospect_target_zone_team_totals" in s:
            (years,) = params
            self._rows = [
                {"season": sn, "team": tm, "air_yards": a}
                for (sn, tm), a in self.store["team_air"].items()
                if sn in years]
        elif "FROM rookie_prospect_target_zones" in s:
            prefix, years = params
            stem = prefix.rstrip("%")
            self._rows = [
                r for r in self.store["zones"]
                if r["player_id"].startswith(stem)
                and r["season"] in years]
        elif "FROM rookie_prospect_source_data" in s:
            self._rows = [{"player_id": pid}
                          for pid in self.store["valid_ids"]]
        else:
            self._rows = []
        return self

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _StoreConn:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _StoreCursor(self.store)

    def commit(self):
        pass


class TestZoneParityStorage:
    def _store(self, monkeypatch):
        import dashboard_services.db as db

        prefix = ing._player_id_prefix(2027)
        store = {"zones": [], "team_air": {},
                 "valid_ids": {prefix + "jeremiah_smith",
                               prefix + "bo_jackson"}}
        monkeypatch.setattr(db, "get_conn",
                            lambda *a, **k: _StoreConn(store))
        return store

    def test_parity_round_trip(self, monkeypatch):
        self._store(monkeypatch)
        cells = {("deep", "left"): (5, 120, 4, 1, 2, 128),
                 ("short", "middle"): (3, 30, 3, 0, 0, 12)}
        n = ing._write_player_target_zones(
            2027, 2026, {"jeremiah smith": cells},
            {"jeremiah smith": {"games_covered": 3, "classified": 8,
                                "total": 9}})
        assert n == 1
        got = ing._get_existing_target_zones(2027, [2026])
        assert got["jeremiah smith"][2026] == cells

    def test_legacy_write_reads_back_null_parity(self, monkeypatch):
        self._store(monkeypatch)
        n = ing._write_player_target_zones(
            2027, 2026, {"bo jackson": {("deep", "left"): (5, 120)}},
            {"bo jackson": {"games_covered": 3, "classified": 5,
                            "total": 6}})
        assert n == 1
        got = ing._get_existing_target_zones(2027, [2026])
        assert got["bo jackson"][2026][("deep", "left")] == (
            5, 120, None, None, None, None)

    def test_team_air_totals_round_trip(self, monkeypatch):
        self._store(monkeypatch)
        assert ing._get_team_zone_air_totals([2026]) == {}
        ing._record_team_zone_air_totals(2026, "Ohio State", 700)
        assert ing._get_team_zone_air_totals([2026]) == {
            (2026, "Ohio State"): 700}
        ing._record_team_zone_air_totals(2026, "Ohio State", 750)
        assert ing._get_team_zone_air_totals([2026]) == {
            (2026, "Ohio State"): 750}


def _box_payload(game_id, rec_by_name):
    return [{
        "id": game_id,
        "teams": [
            {"team": "Ohio State", "categories": [
                {"name": "receiving", "types": [
                    {"name": "REC", "athletes": [
                        {"name": n, "stat": str(c)}
                        for n, c in rec_by_name.items()]}]}]},
            {"team": "Maryland", "categories": []},
        ],
    }]


class TestAdoptLegacyParity:
    """Fetch-level parity discipline: a fresh composition records
    the team air total and emits full parity cells; an adopt-mode
    run over a pre-069 stored composition sums targets/yards but
    keeps the adopted cells' parity fields NULL (unknown stays
    unknown) and records no team air total."""

    GAME_B = [
        _play("Shotgun #10 J.Sayin pass complete short left to "
              "#4 J.Smith caught at Maryla08, for 8 yards",
              id="b1", gameId=9002, week=7, yardsToGoal=10,
              yardsGained=8, down=2, offenseScore=14, defenseScore=7),
        _play("Shotgun #10 J.Sayin pass complete deep right to "
              "#4 J.Smith caught at Maryla00, for 30 yards to the "
              "Maryla00 TOUCHDOWN",
              id="b2", gameId=9002, week=7, playType="Passing Touchdown",
              scoring=True, yardsToGoal=30, yardsGained=30, down=1,
              offenseScore=14, defenseScore=7),
    ]
    GAME_A = [
        _play("Shotgun #10 J.Sayin pass complete short left to "
              "#4 J.Smith caught at Maryla08, for 8 yards",
              id="a1", gameId=9001, week=6, yardsToGoal=10,
              yardsGained=8, down=2, offenseScore=7, defenseScore=7),
    ]

    def _run_fetch(self, monkeypatch, plays_payload, box_by_week,
                   tracked, stored, stored_zones, stored_cov, zone_sink,
                   air_records):
        import datetime

        roster = [
            {"firstName": "Jeremiah", "lastName": "Smith", "jersey": 4},
            {"firstName": "Julian", "lastName": "Sayin", "jersey": 10},
        ]

        def _get(path, params=None, **kw):
            if path == "/roster":
                return roster
            if path == "/plays":
                # The real API returns only the requested week's plays.
                return [p for p in plays_payload
                        if p.get("week") == (params or {}).get("week")]
            if path == "/games/players":
                return box_by_week.get((params or {}).get("week"))
            return None

        monkeypatch.setattr(ing, "_cfbd_get", _get)
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        monkeypatch.setattr(ing, "_today",
                            lambda: datetime.date(2027, 1, 15))
        monkeypatch.setattr(ing, "_get_existing_targets",
                            lambda *a: stored)
        monkeypatch.setattr(ing, "_get_fetched_weeks",
                            lambda *a: tracked)
        monkeypatch.setattr(ing, "_get_team_targets_baselines",
                            lambda *a: {})
        monkeypatch.setattr(ing, "_get_existing_target_zones",
                            lambda *a: stored_zones)
        monkeypatch.setattr(ing, "_get_existing_target_zone_coverage",
                            lambda *a: stored_cov)
        monkeypatch.setattr(ing, "_get_existing_pbp_derived",
                            lambda *a: {})
        monkeypatch.setattr(ing, "_get_team_zone_air_totals",
                            lambda *a: {})
        monkeypatch.setattr(
            ing, "_record_team_zone_air_totals",
            lambda season, team, air: air_records.append(
                (season, team, air)))
        monkeypatch.setattr(ing, "_record_team_targets",
                            lambda *a, **k: None)
        monkeypatch.setattr(ing, "_mark_weeks_fetched",
                            lambda *a, **k: None)
        return ing.fetch_cfbd_targets_from_plays(
            2027, {2026: ["Ohio State"]}, zone_sink=zone_sink,
            pbp_sink=lambda s, t, rows: None)

    def test_fresh_composition_records_team_air(self, monkeypatch):
        zones_out, air_records = {}, []
        boxes = {7: _box_payload(9002, {"Jeremiah Smith": 2})}
        self._run_fetch(
            monkeypatch, list(self.GAME_B), boxes, {}, {}, {}, {},
            lambda s, t, zones, cov: zones_out.update(zones),
            air_records)
        smith = zones_out["jeremiah smith"]
        assert smith[("short", "left")] == (1, 8, 1, 0, 0, 2)
        assert smith[("deep", "right")] == (1, 30, 1, 1, 1, 30)
        # Team air = the fold's air yards, roster-wide: 2 + 30.
        assert air_records == [(2026, "Ohio State", 32)]

    def test_adopt_over_legacy_keeps_parity_null(self, monkeypatch):
        zones_out, air_records = {}, []
        boxes = {6: _box_payload(9001, {"Jeremiah Smith": 1}),
                 7: _box_payload(9002, {"Jeremiah Smith": 2})}
        stored = {"jeremiah smith": {2026: {
            "targets": 1, "team": "Ohio State"}}}
        stored_zones = {"jeremiah smith": {2026: {
            ("short", "left"): (1, 8, None, None, None, None)}}}
        stored_cov = {"jeremiah smith": {2026: {
            "games_covered": 1, "classified": 1, "total": 1}}}
        self._run_fetch(
            monkeypatch, list(self.GAME_A) + list(self.GAME_B), boxes,
            {2026: {"Ohio State": {6}}}, stored, stored_zones,
            stored_cov,
            lambda s, t, zones, cov: zones_out.update(zones),
            air_records)
        smith = zones_out["jeremiah smith"]
        # Targets/yards adopt-sum (1 stored + 1 fresh); the parity
        # fields stay NULL - the fresh fold cannot speak for the
        # stored game.
        assert smith[("short", "left")] == (2, 16, None, None, None, None)
        # A cell the stored composition never had is fully known.
        assert smith[("deep", "right")] == (1, 30, 1, 1, 1, 30)
        # No stored team air total exists to adopt onto, so the
        # composed total is unknown: nothing is recorded.
        assert air_records == []


class _MapApiCursor:
    def __init__(self, rows=None, row=None):
        self._rows = rows or []
        self._row = row

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._row


class _MapApiConn:
    def __init__(self, zone_rows, cov_row, team_air_row=None):
        self.zone_rows = zone_rows
        self.cov_row = cov_row
        self.team_air_row = team_air_row

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def rollback(self):
        pass

    def execute(self, sql, params=None):
        if "target_zone_team_totals" in sql:
            return _MapApiCursor(row=self.team_air_row)
        if "target_zone_coverage" in sql:
            return _MapApiCursor(row=self.cov_row)
        if "rookie_prospect_target_zones" in sql:
            return _MapApiCursor(rows=self.zone_rows)
        return _MapApiCursor()


class TestTargetMapPayload:
    SEASONS = [{"season": 2026, "games_played": 11,
                "team": "Ohio State"}]
    COV = {"games_covered": 11, "classified_targets": 10,
           "total_targets": 12}

    def _payload(self, monkeypatch, zone_rows, team_air_row=None):
        import dashboard_services.db as db
        from dashboard_services.rookie_api import _target_zones_payload

        conn = _MapApiConn(zone_rows, self.COV, team_air_row)
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        return _target_zones_payload(
            "ROOKIE_2027_jeremiah_smith", self.SEASONS)

    def test_roles_shape_from_parity_cells(self, monkeypatch):
        zone_rows = [
            {"season": 2026, "depth": "deep", "direction": "left",
             "targets": 5, "yards": 118, "receptions": 4,
             "touchdowns": 1, "big_catches": 2, "air_yards": 128},
            {"season": 2026, "depth": "intermediate",
             "direction": "right", "targets": 2, "yards": 10,
             "receptions": 1, "touchdowns": 0, "big_catches": 0,
             "air_yards": 30},
            {"season": 2026, "depth": "short", "direction": "middle",
             "targets": 3, "yards": 30, "receptions": 3,
             "touchdowns": 0, "big_catches": 0, "air_yards": 12},
        ]
        payload = self._payload(monkeypatch, zone_rows,
                                {"air_yards": 700})
        # The legacy shape is untouched.
        assert payload["season"] == 2026
        assert payload["classified_share"] == round(10 / 12, 4)
        assert len(payload["cells"]) == 12
        tm = payload["target_map"]
        assert tm["kind"] == "receiving"
        assert tm["volume"] == 10
        assert tm["thin"] is False
        zones = {(z["row"], z["col"]): z for z in tm["zones"]}
        assert len(zones) == 12
        deep_left = zones[("Deep", "left")]
        assert deep_left["primary"] == 5
        assert deep_left["secondary"] == 4
        assert deep_left["share_primary"] == 50.0
        assert deep_left["share_secondary"] == 50.0
        assert deep_left["avg_depth"] == 25.6
        assert deep_left["catch_rate"] == 80.0
        assert deep_left["td"] == 1
        inter_right = zones[("Inter", "right")]
        assert inter_right["share_primary"] == 20.0
        assert inter_right["share_secondary"] == 12.5
        assert inter_right["avg_depth"] == 15.0
        assert inter_right["catch_rate"] == 50.0
        short_mid = zones[("Short", "middle")]
        assert short_mid["share_primary"] == 30.0
        assert short_mid["catch_rate"] == 100.0
        behind_left = zones[("Behind", "left")]
        assert behind_left["primary"] == 0
        assert behind_left["catch_rate"] is None
        assert behind_left["avg_depth"] == 0.0
        assert tm["td_cells"] == [
            {"row": "Deep", "col": "left", "count": 1}]
        assert tm["big_cells"] == [{"row": "Deep", "col": "left"}]
        summary = tm["summary"]
        assert summary["adot"] == 17.0          # 170 air / 10 targets
        assert summary["air_yards_share"] == 24.3   # 170 / 700
        assert summary["catch_rate"] == 80.0    # 8 / 10
        assert summary["ypt_or_ypa"] == 15.8    # 158 yards / 10
        assert summary["deep_rate"] == 50.0
        assert summary["comp_pct"] == 80.0

    def test_no_team_air_total_no_share(self, monkeypatch):
        zone_rows = [
            {"season": 2026, "depth": "deep", "direction": "left",
             "targets": 5, "yards": 118, "receptions": 4,
             "touchdowns": 1, "big_catches": 2, "air_yards": 128},
        ]
        payload = self._payload(monkeypatch, zone_rows, None)
        summary = payload["target_map"]["summary"]
        assert summary["adot"] == 25.6
        assert summary["air_yards_share"] is None

    def test_legacy_rows_emit_no_target_map(self, monkeypatch):
        zone_rows = [
            {"season": 2026, "depth": "deep", "direction": "left",
             "targets": 5, "yards": 120},
        ]
        payload = self._payload(monkeypatch, zone_rows)
        assert payload["target_map"] is None
        assert len(payload["cells"]) == 12

    def test_mixed_parity_rows_emit_no_target_map(self, monkeypatch):
        zone_rows = [
            {"season": 2026, "depth": "deep", "direction": "left",
             "targets": 5, "yards": 118, "receptions": 4,
             "touchdowns": 1, "big_catches": 2, "air_yards": 128},
            {"season": 2026, "depth": "short", "direction": "middle",
             "targets": 3, "yards": 30, "receptions": None,
             "touchdowns": None, "big_catches": None,
             "air_yards": None},
        ]
        payload = self._payload(monkeypatch, zone_rows)
        assert payload["target_map"] is None


class TestSurfaces:
    def test_migration_creates_both_tables(self):
        hits = glob.glob(os.path.join(_REPO, "migrations", "_archive", "064_*.sql"))
        assert hits, "migration 064 missing"
        sql = open(hits[0]).read()
        assert "rookie_prospect_target_zones" in sql
        assert "rookie_prospect_target_zone_coverage" in sql

    def test_parity_migration_adds_the_cell_fields(self):
        hits = glob.glob(os.path.join(_REPO, "migrations", "_archive", "069_*.sql"))
        assert hits, "migration 069 missing"
        sql = open(hits[0]).read()
        for col in ("receptions", "touchdowns", "big_catches",
                    "air_yards"):
            assert col in sql
        assert "rookie_prospect_target_zone_team_totals" in sql

    def test_both_modal_renderers_carry_the_map(self):
        # The rookies modal renderer moved out of rookies_page.py's
        # inline page into static/prospects.js (Batch 1 shell diet);
        # read the builder and its bundle together as the page surface.
        page = (open(os.path.join(
            _REPO, "dashboard_services", "pages", "rookies_page.py")).read()
            + "\n" + open(os.path.join(
                _REPO, "static", "prospects.js")).read())
        app = open(os.path.join(_REPO, "static", "app.js")).read()
        css = open(os.path.join(_REPO, "static", "dashboard.css")).read()
        assert "function rkRcRenderTargetMap" in page
        assert "function rcfRcRenderTargetMap" in app
        assert "Target Map" in page and "Target Map" in app
        assert "Targets by depth and direction" in page
        assert "Targets by depth and direction" in app
        assert ".rc-zmap" in css
