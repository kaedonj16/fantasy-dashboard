"""Play-by-play derived metrics pack (migration 065).

One derivation pass over the same validated games as the target
counts: red-zone / goal-line usage, third-down usage, air vs YAC,
game-script splits, chunk dependency, plus consistency and
vs-top-defenses from the box-score game logs.  Fixtures are
hand-computed: the red-zone boundary sits at exactly the 20 (in)
and the 21 (out), the goal-line boundary at exactly the 5 (in) and
the 6 (out), a completion with no charted throw point and a
scoring-summary completion both land in the air exclusion count,
and every split invariant is asserted exactly.
"""

import glob
import inspect
import json
import os
import sys

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402


def _play(text, **kw):
    play = {"playText": text, "offense": "Ohio State",
            "defense": "Maryland", "gameId": 9001}
    play.update(kw)
    return play


def _roster_maps():
    return ing._build_roster_maps([
        {"firstName": "Jeremiah", "lastName": "Smith", "jersey": 4},
        {"firstName": "Bo", "lastName": "Jackson", "jersey": 25},
        {"firstName": "Julian", "lastName": "Sayin", "jersey": 10},
    ])


def _game_plays():
    """One Ohio State offensive game, hand-computed below."""
    return [
        # Smith 1: deep completion, air 45-30=15, trailing.
        _play("Shotgun #10 J.Sayin pass complete deep left to "
              "#4 J.Smith caught at Maryla30, for 35 yards to the "
              "Maryla05", id="s1", yardsToGoal=45, yardsGained=35,
              down=2, offenseScore=7, defenseScore=14),
        # Smith 2: snapped AT the 20 (red zone), third down, tied,
        # air 20-12=8.
        _play("Shotgun #10 J.Sayin pass complete short right to "
              "#4 J.Smith caught at Maryla12, for 8 yards",
              id="s2", yardsToGoal=20, yardsGained=8, down=3,
              offenseScore=14, defenseScore=14),
        # Smith 3: snapped at the 21 (NOT red zone), incomplete,
        # leading.  Air yards never count on an incompletion.
        _play("Shotgun #10 J.Sayin pass incomplete deep middle to "
              "#4 J.Smith thrown to Maryla02", id="s3", yardsToGoal=21,
              yardsGained=0, down=1, offenseScore=21, defenseScore=14),
        # Smith 4: completion with no charted throw point and no
        # score fields: air exclusion + script missing.
        _play("Shotgun #10 J.Sayin pass complete to #4 J.Smith for "
              "12 yards to the OhioSt48", id="s4", yardsToGoal=40,
              yardsGained=12, down=2),
        # Smith 5: scoring-summary completion (33-yd TD): real yards
        # and a chunk play, but no charted throw point.
        _play("Jeremiah Smith 33 Yd pass from Julian Sayin "
              "(Connor Hawkins Kick)", id="s5",
              playType="Passing Touchdown", yardsToGoal=33,
              yardsGained=33, down=2, offenseScore=28, defenseScore=14),
        # Duplicate of s1 (same play id): never double counts.
        _play("Shotgun #10 J.Sayin pass complete deep left to "
              "#4 J.Smith caught at Maryla30, for 35 yards to the "
              "Maryla05", id="s1", yardsToGoal=45, yardsGained=35,
              down=2, offenseScore=7, defenseScore=14),
        # Bo 6: goal-line TD carry from the 4, trailing.
        _play("#25 B.Jackson rush middle for 4 yards gain to the "
              "Maryla00 TOUCHDOWN", id="b6", playType="Rushing Touchdown",
              yardsToGoal=4, yardsGained=4, down=2,
              offenseScore=7, defenseScore=14),
        # Bo 7: snapped AT the 5 (inside the 5), third down, tied.
        _play("#25 B.Jackson rush right for 2 yards gain to the "
              "Maryla03", id="b7", playType="Rush", yardsToGoal=5,
              yardsGained=2, down=3, offenseScore=14, defenseScore=14),
        # Bo 8: snapped at the 6 (red zone, NOT inside the 5), leading.
        _play("#25 B.Jackson rush left for 6 yards gain to the "
              "Maryla00 TOUCHDOWN", id="b8", playType="Rush",
              yardsToGoal=6, yardsGained=6, down=1,
              offenseScore=21, defenseScore=14),
        # Bo 9: snapped AT the 20 (red zone), trailing.
        _play("#25 B.Jackson rush middle for 3 yards gain to the "
              "Maryla17", id="b9", playType="Rush", yardsToGoal=20,
              yardsGained=3, down=2, offenseScore=7, defenseScore=14),
        # Bo 10: snapped at the 21 (NOT red zone), third down, no
        # score fields.
        _play("#25 B.Jackson rush right for 9 yards gain to the "
              "Maryla12", id="b10", playType="Rush", yardsToGoal=21,
              yardsGained=9, down=3),
        # Bo 11: scoring-summary carry, 12 yards from the 12, leading.
        _play("Bo Jackson 12 Yd Run (Connor Hawkins Kick)", id="b11",
              playType="Rushing Touchdown", yardsToGoal=12,
              yardsGained=12, down=1, offenseScore=28, defenseScore=14),
        # Sayin: a third-down keeper (feeds the team denominator).
        _play("#10 J.Sayin rush left for 3 yards", id="q1",
              playType="Rush", yardsToGoal=50, yardsGained=3, down=3,
              offenseScore=0, defenseScore=0),
        # The other team's offense: ignored entirely.
        {"playText": "#0 D.Williams rush right for 4 yards",
         "offense": "Maryland", "defense": "Ohio State",
         "gameId": 9001, "id": "x1", "playType": "Rush",
         "yardsToGoal": 30, "yardsGained": 4, "down": 1,
         "offenseScore": 14, "defenseScore": 28},
    ]


class TestDeriveGamePbp:
    def _derived(self):
        by_jersey, by_name, roster_names = _roster_maps()
        return ing._derive_game_targets(
            _game_plays(), "Ohio State", by_jersey, by_name, roster_names)

    def test_smith_splits(self):
        e = self._derived()["pbp"]["jeremiah smith"]
        assert e["plays_targets"] == 4
        assert e["tgt_rz"] == 1          # only the snap at the 20
        assert e["tgt_3rd"] == 1
        assert (e["tgt_lead"], e["tgt_trail"], e["tgt_tied"],
                e["tgt_script_missing"]) == (1, 1, 1, 1)
        assert e["tgt_yds_trail"] == 35
        assert e["tgt_yds_lead"] == 0    # the leading target was incomplete

    def test_smith_air_yac_partition(self):
        e = self._derived()["pbp"]["jeremiah smith"]
        # Charted completions: air 15 + 8 = 23 on 35 + 8 = 43 yards.
        assert e["air_classified"] == 2
        assert e["air_yards"] == 23
        assert e["air_rec_yards"] == 43
        # Excluded: the no-throw-point completion + the summary TD.
        assert e["air_excluded"] == 2
        # Invariant: classified + excluded == detailed completions
        # (3) + summary completions (1).
        assert e["air_classified"] + e["air_excluded"] == 4
        # Yardage totals and chunk list include the summary TD.
        assert e["rec_yds_total"] == 88
        assert e["rec_top"] == [35, 33, 12]

    def test_bo_carries_and_boundaries(self):
        e = self._derived()["pbp"]["bo jackson"]
        assert e["plays_carries"] == 6
        # RZ: snaps at 4, 5, 6, 20 and the summary carry at 12.
        # NOT the snap at the 21.
        assert e["car_rz"] == 5
        # Inside the 5: snaps at 4 and exactly 5.  NOT the 6.
        assert e["car_inside5"] == 2
        assert e["car_3rd"] == 2
        assert (e["car_lead"], e["car_trail"], e["car_tied"],
                e["car_script_missing"]) == (2, 2, 1, 1)
        assert e["car_yds_lead"] == 18   # 6 + the 12-yard summary TD
        assert e["car_yds_trail"] == 7   # 4 + 3
        assert e["rush_yds_total"] == 36
        assert e["rush_top"] == [12, 9, 6]

    def test_script_invariant_holds_for_everyone(self):
        for _name, e in self._derived()["pbp"].items():
            assert (e["tgt_lead"] + e["tgt_trail"] + e["tgt_tied"]
                    + e["tgt_script_missing"]) == e["plays_targets"]
            assert (e["car_lead"] + e["car_trail"] + e["car_tied"]
                    + e["car_script_missing"]) == e["plays_carries"]

    def test_team_denominators_count_every_named_player(self):
        pbp = self._derived()["pbp"]
        assert sum(e["tgt_rz"] for e in pbp.values()) == 1
        assert sum(e["car_rz"] for e in pbp.values()) == 5
        assert sum(e["tgt_3rd"] for e in pbp.values()) == 1
        # Bo's two + Sayin's keeper.
        assert sum(e["car_3rd"] for e in pbp.values()) == 3


class TestTop3Merge:
    def test_merge_keeps_the_true_top_three(self):
        assert ing._top3_merge([40, 10], [35, 33, 12]) == [40, 35, 33]
        assert ing._top3_merge([], []) == []
        assert ing._top3_merge([5]) == [5]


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


class TestWritePlayerPbpDerived:
    def test_recomposition_replaces_never_adds(self, monkeypatch):
        import dashboard_services.db as db

        prefix = ing._player_id_prefix(2027)
        pid = prefix + "bo_jackson"
        conn = _FakeConn({pid})
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        row = {k: 0 for k in ing._PBP_COUNTER_KEYS}
        row.update({"team": "Ohio State", "games_covered": 3,
                    "car_rz": 9, "team_car_rz": 40,
                    "rec_top3": [50, 30], "rush_top3": [25]})
        n = ing._write_player_pbp_derived(2027, 2026, {"bo jackson": row})
        assert n == 1
        first = list(conn.statements)
        assert any("DELETE FROM rookie_prospect_pbp_derived" in s
                   for s, _p in first)
        inserts = [p for s, p in first
                   if "INSERT INTO rookie_prospect_pbp_derived" in s]
        assert len(inserts) == 1
        params = inserts[0]
        assert params[0] == pid and params[1] == 2026
        assert params[2] == "Ohio State"
        assert json.loads(params[-2]) == [50, 30]
        assert json.loads(params[-1]) == [25]

        conn.statements.clear()
        row2 = dict(row, car_rz=2, team_car_rz=11)
        n = ing._write_player_pbp_derived(2027, 2026, {"bo jackson": row2})
        assert n == 1
        second = list(conn.statements)
        # The second composition deletes first: nothing of the first
        # composition survives to be added to.
        assert any("DELETE FROM rookie_prospect_pbp_derived" in s
                   for s, _p in second)

    def test_non_prospect_names_are_not_written(self, monkeypatch):
        import dashboard_services.db as db

        conn = _FakeConn(set())
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        row = {k: 0 for k in ing._PBP_COUNTER_KEYS}
        n = ing._write_player_pbp_derived(
            2027, 2026, {"random roster": row})
        assert n == 0


class TestWritePlayerGameLogs:
    def test_merge_by_game_id_replaces_and_appends(self, monkeypatch):
        import dashboard_services.db as db

        prefix = ing._player_id_prefix(2027)
        pid = prefix + "jeremiah_smith"
        existing = [{"g": 1, "opp": "Akron", "rec_yds": 50},
                    {"g": 2, "opp": "Maryland", "rec_yds": 60}]
        conn = _FakeConn({pid}, log_rows=[
            {"player_id": pid, "season": 2026, "games": existing}])
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        n = ing._write_player_game_logs(2027, 2026, {
            "jeremiah smith": [{"g": 2, "opp": "Maryland", "rec_yds": 99},
                               {"g": 3, "opp": "Rutgers", "rec_yds": 10}]})
        assert n == 1
        inserts = [p for s, p in conn.statements
                   if "INSERT INTO rookie_prospect_pbp_game_logs" in s]
        assert len(inserts) == 1
        games = json.loads(inserts[0][2])
        assert [g["g"] for g in games] == [1, 2, 3]
        # Game 2 was REPLACED by the re-derived line, not duplicated.
        assert games[1]["rec_yds"] == 99


    def test_rederived_line_preserves_merged_targets(self, monkeypatch):
        import dashboard_services.db as db

        prefix = ing._player_id_prefix(2027)
        pid = prefix + "jeremiah_smith"
        existing = [{"g": 1, "opp": "Akron", "rec_yds": 50, "targets": 7},
                    {"g": 2, "opp": "Maryland", "rec_yds": 60}]
        conn = _FakeConn({pid}, log_rows=[
            {"player_id": pid, "season": 2026, "games": existing}])
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        ing._write_player_game_logs(2027, 2026, {
            "jeremiah smith": [{"g": 1, "opp": "Akron", "rec_yds": 55,
                                "receptions": 5}]})
        inserts = [p for s, p in conn.statements
                   if "INSERT INTO rookie_prospect_pbp_game_logs" in s]
        games = json.loads(inserts[0][2])
        # The box fields were replaced by the re-derived line; the
        # play-by-play-owned target count survived the replacement.
        assert games[0]["rec_yds"] == 55 and games[0]["receptions"] == 5
        assert games[0]["targets"] == 7


class TestPersistGameLogTargets:
    def test_targets_land_on_stored_lines_by_game_id(self, monkeypatch):
        import dashboard_services.db as db

        prefix = ing._player_id_prefix(2027)
        pid = prefix + "jeremiah_smith"
        existing = [{"g": 1, "opp": "Akron", "rec_yds": 50},
                    {"g": 2, "opp": "Maryland", "rec_yds": 60}]
        conn = _FakeConn({pid}, log_rows=[
            {"player_id": pid, "season": 2026, "games": existing}])
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        n = ing._persist_game_log_targets(
            2027, {2026: {"jeremiah smith": {2: 9, 99: 4}}})
        assert n == 1
        inserts = [p for s, p in conn.statements
                   if "INSERT INTO rookie_prospect_pbp_game_logs" in s]
        games = json.loads(inserts[-1][2])
        by_g = {g["g"]: g for g in games}
        assert by_g[2]["targets"] == 9
        # Game 99 has no stored line: the count has nowhere honest
        # to land and is dropped, never turned into a phantom line.
        assert 99 not in by_g
        assert "targets" not in by_g[1]

    def test_apostrophe_roster_name_resolves_to_stored_lines(
            self, monkeypatch):
        import dashboard_services.db as db

        # Stored logs key off the _slug() id (apostrophe stripped
        # into a word boundary: JA_MARR_CHASE -> "ja marr chase"),
        # while the composition keys the roster spelling
        # ("ja'marr chase").  The merge must resolve through the
        # writer's resolver, not the raw key alone.
        prefix = ing._player_id_prefix(2021)
        pid = prefix + "JA_MARR_CHASE"
        existing = [{"g": 401110725, "opp": "Georgia Southern",
                     "rec_yds": 21}]
        conn = _FakeConn({pid}, log_rows=[
            {"player_id": pid, "season": 2019, "games": existing}])
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        n = ing._persist_game_log_targets(
            2021, {2019: {"ja'marr chase": {401110725: 3}}})
        assert n == 1
        inserts = [p for s, p in conn.statements
                   if "INSERT INTO rookie_prospect_pbp_game_logs" in s]
        games = json.loads(inserts[-1][2])
        assert games[0]["targets"] == 3


class TestBoxGameLines:
    def test_volume_types_extracted(self):
        game = {
            "id": 43,
            "teams": [
                {"team": "Ohio State", "categories": [
                    {"name": "passing", "types": [
                        {"name": "C/ATT", "athletes": [
                            {"name": "Julian Sayin", "stat": "12/20"}]},
                        {"name": "YDS", "athletes": [
                            {"name": "Julian Sayin", "stat": "210"}]},
                        {"name": "INT", "athletes": [
                            {"name": "Julian Sayin", "stat": "1"}]}]},
                    {"name": "rushing", "types": [
                        {"name": "CAR", "athletes": [
                            {"name": "Bo Jackson", "stat": "14"}]},
                        {"name": "YDS", "athletes": [
                            {"name": "Bo Jackson", "stat": "88"}]}]},
                    {"name": "receiving", "types": [
                        {"name": "REC", "athletes": [
                            {"name": "Jeremiah Smith", "stat": "6"}]},
                        {"name": "YDS", "athletes": [
                            {"name": "Jeremiah Smith", "stat": "120"}]}]},
                ]},
                {"team": "Maryland", "categories": []},
            ],
        }
        entries = ing._box_game_lines(game)
        sayin = entries["Ohio State"]["julian sayin"]
        assert sayin["pass_cmp"] == 12 and sayin["pass_att"] == 20
        assert sayin["pass_int"] == 1 and sayin["pass_yds"] == 210
        bo = entries["Ohio State"]["bo jackson"]
        assert bo["rush_att"] == 14 and bo["rush_yds"] == 88
        smith = entries["Ohio State"]["jeremiah smith"]
        assert smith["receptions"] == 6 and smith["rec_yds"] == 120

    def test_lines_extracted_per_team(self):
        game = {
            "id": 42,
            "teams": [
                {"team": "Ohio State", "categories": [
                    {"name": "receiving", "types": [
                        {"name": "YDS", "athletes": [
                            {"name": "Jeremiah Smith", "stat": "120"}]},
                        {"name": "TD", "athletes": [
                            {"name": "Jeremiah Smith", "stat": "2"}]}]},
                    {"name": "rushing", "types": [
                        {"name": "YDS", "athletes": [
                            {"name": "Jeremiah Smith", "stat": "15"}]}]},
                ]},
                {"team": "Maryland", "categories": []},
            ],
        }
        entries = ing._box_game_lines(game)
        line = entries["Ohio State"]["jeremiah smith"]
        assert line["rec_yds"] == 120 and line["rec_td"] == 2
        assert line["rush_yds"] == 15 and line["pass_yds"] == 0


class TestTopDefenses:
    def _stats_rows(self, n_teams=12, weak_games=None):
        rows = []
        for i in range(n_teams):
            rows.append({"team": f"Team {i}", "statName": "games",
                         "statValue": 12})
            rows.append({"team": f"Team {i}",
                         "statName": "totalYardsOpponent",
                         "statValue": 3000 + i * 100})
        if weak_games:
            rows.append({"team": "Tiny Sample", "statName": "games",
                         "statValue": weak_games})
            rows.append({"team": "Tiny Sample",
                         "statName": "totalYardsOpponent",
                         "statValue": 100})
        return rows

    def test_top_ten_by_yards_allowed_per_game(self, monkeypatch):
        monkeypatch.setattr(ing, "_cfbd_get",
                            lambda *a, **k: self._stats_rows(weak_games=3))
        top = ing._top_defenses(2026)
        assert top is not None and len(top) == 10
        assert "Team 0" in top and "Team 9" in top
        assert "Team 10" not in top
        # 100 yards allowed over 3 games would rank first without
        # the minimum-games gate.
        assert "Tiny Sample" not in top

    def test_too_thin_to_rank_returns_none(self, monkeypatch):
        monkeypatch.setattr(ing, "_cfbd_get",
                            lambda *a, **k: self._stats_rows(n_teams=6))
        assert ing._top_defenses(2026) is None
        monkeypatch.setattr(ing, "_cfbd_get", lambda *a, **k: None)
        assert ing._top_defenses(2026) is None


class TestDeriveGameLogs:
    def test_opponent_and_top10_flag(self, monkeypatch):
        box = [{
            "id": 42,
            "teams": [
                {"team": "Ohio State", "categories": [
                    {"name": "receiving", "types": [
                        {"name": "YDS", "athletes": [
                            {"name": "Jeremiah Smith", "stat": "120"}]}]}]},
                {"team": "Team 0", "categories": [
                    {"name": "receiving", "types": [
                        {"name": "YDS", "athletes": [
                            {"name": "Someone Else", "stat": "10"}]}]}]},
            ],
        }]
        stats = []
        for i in range(12):
            stats.append({"team": f"Team {i}", "statName": "games",
                          "statValue": 12})
            stats.append({"team": f"Team {i}",
                          "statName": "totalYardsOpponent",
                          "statValue": 3000 + i * 100})

        def _get(path, params=None, **kw):
            if path == "/games/players":
                return box
            if path == "/stats/season":
                return stats
            return None

        monkeypatch.setattr(ing, "_cfbd_get", _get)
        monkeypatch.setattr(ing, "_candidate_weeks", lambda y, t: [6])
        monkeypatch.setattr(ing, "CFBD_KEY", "test")
        logs = ing.derive_pbp_game_logs(
            2027, {2026: ["Ohio State"]}, name_keys={"jeremiah smith"})
        lines = logs["jeremiah smith"][2026]
        assert len(lines) == 1
        assert lines[0]["opp"] == "Team 0"
        assert lines[0]["vs_top10"] is True   # Team 0 allows the fewest
        assert lines[0]["rec_yds"] == 120
        # The name filter kept the other team's player out.
        assert "someone else" not in logs


def _box_payload(game_id, rec_by_name, week):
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


class TestFetchComposition:
    """The full fetch with a fake CFBD: validated games fold into
    the pbp_sink composition, and a second run composes stored +
    new without double-counting the already-tracked week."""

    def _run_fetch(self, monkeypatch, plays_payload, box_by_week,
                   tracked, stored_pbp, sink, gt_sink=None):
        import datetime

        roster = [
            {"firstName": "Jeremiah", "lastName": "Smith", "jersey": 4},
            {"firstName": "Bo", "lastName": "Jackson", "jersey": 25},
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
        monkeypatch.setattr(ing, "_get_existing_targets", lambda *a: {})
        monkeypatch.setattr(ing, "_get_fetched_weeks",
                            lambda *a: tracked)
        monkeypatch.setattr(ing, "_get_team_targets_baselines",
                            lambda *a: {})
        monkeypatch.setattr(ing, "_get_existing_pbp_derived",
                            lambda *a: stored_pbp)
        monkeypatch.setattr(ing, "_record_team_targets",
                            lambda *a, **k: None)
        monkeypatch.setattr(ing, "_mark_weeks_fetched",
                            lambda *a, **k: None)
        return ing.fetch_cfbd_targets_from_plays(
            2027, {2026: ["Ohio State"]}, pbp_sink=sink,
            game_targets_sink=gt_sink)

    def test_composition_and_no_double_count(self, monkeypatch):
        game_a = [dict(p, week=6) for p in _game_plays()]
        box_a = _box_payload(9001, {"Jeremiah Smith": 4}, 6)
        collected = {}

        def _sink(season, team, rows):
            collected.update(rows)

        self._run_fetch(monkeypatch, game_a, {6: box_a}, {}, {}, _sink)
        smith = collected["jeremiah smith"]
        assert smith["games_covered"] == 1
        assert smith["plays_targets"] == 4
        assert smith["tgt_rz"] == 1 and smith["team_tgt_rz"] == 1
        assert smith["air_classified"] == 2 and smith["air_excluded"] == 2
        bo = collected["bo jackson"]
        assert bo["plays_carries"] == 6 and bo["car_rz"] == 5
        assert bo["team_car_rz"] == 5 and bo["team_car_3rd"] == 3

        # Second run: game A is in a tracked week (skipped), game B
        # is new; stored aggregates from run one compose underneath.
        game_b = [
            _play("Shotgun #10 J.Sayin pass complete short left to "
                  "#4 J.Smith caught at Maryla08, for 8 yards",
                  id="t1", gameId=9002, week=7, yardsToGoal=10,
                  yardsGained=8, down=2, offenseScore=14,
                  defenseScore=7),
            _play("#25 B.Jackson rush middle for 3 yards gain to the "
                  "Maryla00 TOUCHDOWN", id="t2", gameId=9002, week=7,
                  playType="Rushing Touchdown", yardsToGoal=3,
                  yardsGained=3, down=1, offenseScore=14, defenseScore=7),
        ]
        box_b = _box_payload(9002, {"Jeremiah Smith": 1}, 7)
        stored = {"jeremiah smith": {2026: dict(smith)},
                  "bo jackson": {2026: dict(bo)},
                  "julian sayin": {2026: dict(collected["julian sayin"])}}
        collected2 = {}
        self._run_fetch(
            monkeypatch, game_a + game_b, {6: box_a, 7: box_b},
            {2026: {"Ohio State": {6}}}, stored,
            lambda s, t, rows: collected2.update(rows))
        smith2 = collected2["jeremiah smith"]
        assert smith2["games_covered"] == 2
        assert smith2["plays_targets"] == 5     # 4 + 1, never 4 + 4 + 1
        assert smith2["tgt_rz"] == 2
        assert smith2["team_tgt_rz"] == 2
        bo2 = collected2["bo jackson"]
        assert bo2["games_covered"] == 2
        assert bo2["car_rz"] == 6 and bo2["team_car_rz"] == 6
        assert bo2["car_inside5"] == 3


    def test_game_targets_sink_gets_validated_per_game_counts(
            self, monkeypatch):
        game_a = [dict(p, week=6) for p in _game_plays()]
        box_a = _box_payload(9001, {"Jeremiah Smith": 4}, 6)
        gt_collected = {}

        def _gt_sink(season, team, per_game_by_name):
            season_map = gt_collected.setdefault(int(season), {})
            for name, per_game in per_game_by_name.items():
                season_map.setdefault(name, {}).update(per_game)

        self._run_fetch(monkeypatch, game_a, {6: box_a}, {}, {},
                        lambda s, t, rows: None, gt_sink=_gt_sink)
        # The same validated game reaches the sink keyed by its game
        # id, carrying the post-validation target count the season
        # totals fold (5 for Smith: 4 detailed-parse targets plus
        # the scoring-summary completion _validate_game filled in -
        # the pbp aggregate's plays_targets=4 counts the detailed
        # parse only, by its own documented convention).
        assert gt_collected[2026]["jeremiah smith"] == {9001: 5}


class TestAdoptCompositionGuard:
    """The zone/PBP adopt merge must never sum a fresh fold onto a
    stored composition it overlaps (the Texas / Texas A&M doubling):
    when the stored splits cover games whose week marks were lost,
    an adopt-mode run re-derives those games, and the emit must
    REPLACE the stored composition with the fresh fold.  A stored
    composition that merely disagrees with the stored targets column
    trips the loud composition-invariant warning instead."""

    def _run_fetch(self, monkeypatch, plays_payload, box_by_week,
                   tracked, stored, stored_zones, stored_cov, stored_pbp,
                   zone_sink, pbp_sink):
        import datetime

        roster = [
            {"firstName": "Jeremiah", "lastName": "Smith", "jersey": 4},
            {"firstName": "Bo", "lastName": "Jackson", "jersey": 25},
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
        monkeypatch.setattr(ing, "_get_existing_targets", lambda *a: stored)
        monkeypatch.setattr(ing, "_get_fetched_weeks",
                            lambda *a: tracked)
        monkeypatch.setattr(ing, "_get_team_targets_baselines",
                            lambda *a: {})
        monkeypatch.setattr(ing, "_get_existing_target_zones",
                            lambda *a: stored_zones)
        monkeypatch.setattr(ing, "_get_existing_target_zone_coverage",
                            lambda *a: stored_cov)
        monkeypatch.setattr(ing, "_get_existing_pbp_derived",
                            lambda *a: stored_pbp)
        monkeypatch.setattr(ing, "_record_team_targets",
                            lambda *a, **k: None)
        monkeypatch.setattr(ing, "_mark_weeks_fetched",
                            lambda *a, **k: None)
        return ing.fetch_cfbd_targets_from_plays(
            2027, {2026: ["Ohio State"]}, zone_sink=zone_sink,
            pbp_sink=pbp_sink)

    def _fresh_composition(self, monkeypatch):
        """Run one clean composition of game A; return its emits."""
        game_a = [dict(p, week=6) for p in _game_plays()]
        box_a = _box_payload(9001, {"Jeremiah Smith": 4}, 6)
        zones_out, pbp_out = {}, {}

        def _zsink(season, team, zones, cov):
            zones_out.update(zones)
            zones_out["__cov__"] = cov

        def _psink(season, team, rows):
            pbp_out.update(rows)

        self._run_fetch(monkeypatch, game_a, {6: box_a}, {}, {}, {}, {},
                        {}, _zsink, _psink)
        return game_a, box_a, zones_out, pbp_out

    def test_adopt_recomposition_replaces_never_sums(self, monkeypatch,
                                                     capsys):
        game_a, box_a, zones1, pbp1 = self._fresh_composition(monkeypatch)
        cov1 = zones1.pop("__cov__")
        smith_cov1 = cov1["jeremiah smith"]
        assert smith_cov1["games_covered"] == 1
        fresh_total = smith_cov1["total"]
        smith_pbp1 = pbp1["jeremiah smith"]
        fresh_pbp_targets = smith_pbp1["plays_targets"]

        # Second run: the stored composition survives but its week
        # marks are (partially) lost - only an unrelated week remains
        # tracked - so the adopt-mode fold re-derives game A.  The
        # emits must yield the fresh composition, not stored + fresh.
        stored_targets = {
            n: {2026: {"targets": fresh_total, "team": "Ohio State"}}
            for n in ("jeremiah smith",)}
        stored_zones = {"jeremiah smith": {2026: dict(zones1[
            "jeremiah smith"])}}
        stored_cov = {"jeremiah smith": {2026: dict(smith_cov1)}}
        stored_pbp = {n: {2026: dict(r)} for n, r in pbp1.items()}
        zones2, pbp2 = {}, {}

        def _zsink2(season, team, zones, cov):
            zones2.update(zones)
            zones2["__cov__"] = cov

        result = self._run_fetch(
            monkeypatch, game_a, {6: box_a},
            {2026: {"Ohio State": {3}}}, stored_targets, stored_zones,
            stored_cov, stored_pbp, _zsink2,
            lambda s, t, rows: pbp2.update(rows))
        out = capsys.readouterr().out
        assert "double-count guard" in out
        cov2 = zones2.pop("__cov__")
        assert cov2["jeremiah smith"]["games_covered"] == 1
        assert cov2["jeremiah smith"]["total"] == fresh_total  # not 2x
        assert zones2["jeremiah smith"] == zones1["jeremiah smith"]
        assert pbp2["jeremiah smith"]["games_covered"] == 1
        assert (pbp2["jeremiah smith"]["plays_targets"]
                == fresh_pbp_targets)                          # not 2x
        assert pbp2["bo jackson"]["games_covered"] == 1
        # The targets path keeps its adopt composition (stored + new)
        # exactly as before - only the zone/PBP merges changed.
        assert result["jeremiah smith"][2026]["targets"] == 2 * fresh_total

    def test_invariant_warning_on_asymmetric_stored_state(
            self, monkeypatch, capsys):
        game_a = [dict(p, week=6) for p in _game_plays()]
        game_b = [
            _play("Shotgun #10 J.Sayin pass complete short left to "
                  "#4 J.Smith caught at Maryla08, for 8 yards",
                  id="t1", gameId=9002, week=7, yardsToGoal=10,
                  yardsGained=8, down=2, offenseScore=14,
                  defenseScore=7),
        ]
        box_a = _box_payload(9001, {"Jeremiah Smith": 4}, 6)
        box_b = _box_payload(9002, {"Jeremiah Smith": 1}, 7)
        # Stored state is asymmetric: coverage claims 30 targets over
        # 1 game while the targets column says 22.  Games accounting
        # is consistent (1 stored + 1 new == 2 seen), so no overlap
        # replacement fires - but the composed totals disagree and
        # the invariant warning must fire loudly.
        stored_targets = {"jeremiah smith": {2026: {
            "targets": 22, "team": "Ohio State"}}}
        stored_zones = {"jeremiah smith": {2026: {("short", "left"):
                                                  (30, 100)}}}
        stored_cov = {"jeremiah smith": {2026: {
            "games_covered": 1, "classified": 30, "total": 30}}}
        zones_out = {}

        def _zsink(season, team, zones, cov):
            zones_out.update(cov)

        self._run_fetch(
            monkeypatch, game_a + game_b, {6: box_a, 7: box_b},
            {2026: {"Ohio State": {6}}}, stored_targets, stored_zones,
            stored_cov, {}, _zsink, lambda s, t, rows: None)
        out = capsys.readouterr().out
        assert "composition invariant violated" in out
        assert "jeremiah smith" in out
        # Log-only: the composed composition is still handed off
        # (stored 30 + 1 new == 31 coverage vs 22 + 1 == 23 targets).
        assert zones_out["jeremiah smith"]["total"] == 31
        assert zones_out["jeremiah smith"]["games_covered"] == 2


# ── API payload ────────────────────────────────────────────────────

def _agg_row(**over):
    row = {k: 0 for k in ing._PBP_COUNTER_KEYS}
    row.update({"season": 2026, "team": "Ohio State",
                "games_covered": 11, "plays_targets": 90,
                "plays_carries": 12, "tgt_rz": 13, "team_tgt_rz": 54,
                "car_rz": 4, "team_car_rz": 40, "car_inside5": 2,
                "tgt_3rd": 20, "team_tgt_3rd": 80, "car_3rd": 2,
                "team_car_3rd": 30, "tgt_lead": 40, "tgt_trail": 30,
                "car_lead": 5, "car_trail": 5,
                "air_classified": 60, "air_excluded": 9,
                "air_yards": 420, "air_rec_yards": 780,
                "rec_yds_total": 900, "rec_top3": [120, 95, 80],
                "rush_yds_total": 60, "rush_top3": [20, 15, 10]})
    row.update(over)
    return row


def _log_lines():
    vals = [40, 55, 60, 70, 80, 90, 100, 110, 120, 130, 200]
    top10 = {40, 60, 200}
    return [{"g": i + 1, "opp": "Team X",
             "vs_top10": v in top10, "pass_yds": 0, "pass_td": 0,
             "rush_yds": 0, "rush_td": 0, "rec_yds": v, "rec_td": 0}
            for i, v in enumerate(vals)]


class _PbpApiCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _PbpApiConn:
    def __init__(self, agg_rows, log_rows):
        self.agg_rows = agg_rows
        self.log_rows = log_rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        if "pbp_game_logs" in sql:
            return _PbpApiCursor(self.log_rows)
        if "pbp_derived" in sql:
            return _PbpApiCursor(self.agg_rows)
        return _PbpApiCursor([])


class TestPbpPayload:
    def _payload(self, monkeypatch, agg_rows, log_rows, position="WR",
                 seasons=None):
        import dashboard_services.db as db
        from dashboard_services.rookie_api import _pbp_derived_payload

        conn = _PbpApiConn(agg_rows, log_rows)
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        return _pbp_derived_payload(
            "ROOKIE_2027_jeremiah_smith",
            seasons if seasons is not None
            else [{"season": 2026, "games_played": 11}], position)

    def test_rows_built_from_counted_aggregates(self, monkeypatch):
        # The fixture player is a WR (the _payload default): he
        # gets the target family and none of the carry family
        # (position scope, Kaedon 2026-12-17 - the full per-position
        # matrix is pinned in TestPositionScope below).
        log_rows = [{"season": 2026, "games": _log_lines()}]
        block, rows = self._payload(monkeypatch, [_agg_row()], log_rows)
        assert block["season"] == 2026
        assert block["games_covered"] == 11
        assert block["games_played"] == 11
        by_label = {r["label"]: r for r in rows}
        assert by_label["Red-zone target share"]["value"] == "24%"
        assert by_label["Red-zone target share"]["detail"] == (
            "13 of 54 team targets inside the 20 · 2026")
        assert "Red-zone carry share" not in by_label
        assert "Carries inside the 5" not in by_label
        assert by_label["Third-down target share"]["value"] == "25%"
        assert "Third-down carry share" not in by_label
        assert by_label["Targets while trailing"]["value"] == "43%"
        assert "Carries while trailing" not in by_label
        # Air 420 on 60 charted catches = 7.0; YAC 360/60 = 6.0,
        # 360 of 780 yards after the catch = 46%.
        assert by_label["Air yards per catch"]["value"] == "7.0"
        assert by_label["YAC per reception"]["value"] == "6.0"
        assert "46%" in by_label["YAC per reception"]["detail"]
        # Chunk: (120+95+80) of 900 receiving yards = 33%.
        assert by_label["Top-3 play share"]["value"] == "33%"
        # Consistency: median of the 11 lines is 90, best 200, boom
        # (>=100 scrimmage) in 5 of 11 games = 45%.
        assert by_label["Median game"]["value"] == "90"
        assert "best game 200" in by_label["Median game"]["detail"]
        assert by_label["Boom games"]["value"] == "45%"
        # Vs top-10: flagged games are 40, 60, 200 -> 100 per game;
        # overall mean is 1055/11 -> 96.
        assert by_label["Vs top-10 defenses"]["value"] == "100"
        assert "96 per game overall" in (
            by_label["Vs top-10 defenses"]["detail"])

    def test_coverage_gate_hides_plays_rows_only(self, monkeypatch):
        # 5 of 11 games covered: the play-by-play rows stay hidden;
        # the game-log rows (11 recorded games) still render.
        log_rows = [{"season": 2026, "games": _log_lines()}]
        _block, rows = self._payload(
            monkeypatch, [_agg_row(games_covered=5)], log_rows)
        labels = {r["label"] for r in rows}
        assert "Red-zone target share" not in labels
        assert "Air yards per catch" not in labels
        assert "Median game" in labels

    def test_no_data_no_payload(self, monkeypatch):
        block, rows = self._payload(monkeypatch, [], [])
        assert block is None and rows == []

    def test_qb_consistency_uses_passing(self, monkeypatch):
        games = [{"g": i + 1, "opp": "Team X", "vs_top10": False,
                  "pass_yds": v, "pass_td": td, "rush_yds": 0,
                  "rush_td": 0, "rec_yds": 0, "rec_td": 0}
                 for i, (v, td) in enumerate(
                     [(200, 1), (250, 2), (310, 2), (180, 0),
                      (290, 3)])]
        log_rows = [{"season": 2026, "games": games}]
        _block, rows = self._payload(
            monkeypatch, [], log_rows, position="QB",
            seasons=[{"season": 2026, "games_played": 5}])
        by_label = {r["label"]: r for r in rows}
        assert by_label["Median game"]["value"] == "250"
        # Boom: 310 (300+ yards) and 290 with 3 TDs -> 2 of 5.
        assert by_label["Boom games"]["value"] == "40%"
        assert "300+ passing yards or 3+ passing TDs" in (
            by_label["Boom games"]["detail"])


class TestPositionScope:
    """Position scope for the play-by-play rows (Kaedon 2026-12-17):
    the carry family renders only for RB/QB, the target family only
    for RB/WR/TE.  The aggregate fixture clears every volume gate,
    so any missing row below is missing because of position alone."""

    CARRY = {"Red-zone carry share", "Carries inside the 5",
             "Third-down carry share", "Carries while trailing"}
    TARGET = {"Red-zone target share", "Third-down target share",
              "Targets while trailing", "Air yards per catch",
              "YAC per reception"}

    def _labels(self, monkeypatch, position):
        import dashboard_services.db as db
        from dashboard_services.rookie_api import _pbp_derived_payload

        conn = _PbpApiConn([_agg_row()], [])
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        _block, rows = _pbp_derived_payload(
            "ROOKIE_2027_x", [{"season": 2026, "games_played": 11}],
            position)
        return {r["label"] for r in rows}

    def test_wr_gets_targets_never_carries(self, monkeypatch):
        labels = self._labels(monkeypatch, "WR")
        assert self.TARGET <= labels
        assert not (self.CARRY & labels)

    def test_te_gets_targets_never_carries(self, monkeypatch):
        labels = self._labels(monkeypatch, "TE")
        assert self.TARGET <= labels
        assert not (self.CARRY & labels)

    def test_rb_gets_both_families(self, monkeypatch):
        labels = self._labels(monkeypatch, "RB")
        assert self.TARGET <= labels
        assert self.CARRY <= labels
        # The RB carry values are the counted ones, unchanged.
        import dashboard_services.db as db
        from dashboard_services.rookie_api import _pbp_derived_payload

        conn = _PbpApiConn([_agg_row()], [])
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        _block, rows = _pbp_derived_payload(
            "ROOKIE_2027_x", [{"season": 2026, "games_played": 11}],
            "RB")
        by_label = {r["label"]: r for r in rows}
        assert by_label["Red-zone carry share"]["value"] == "10%"
        assert by_label["Carries inside the 5"]["value"] == "2"
        assert by_label["Third-down carry share"]["value"] == "7%"
        assert by_label["Carries while trailing"]["value"] == "50%"

    def test_qb_gets_carries_never_targets(self, monkeypatch):
        labels = self._labels(monkeypatch, "QB")
        assert self.CARRY <= labels
        assert not (self.TARGET & labels)


class TestSurfaces:
    def test_migration_creates_both_tables(self):
        hits = glob.glob(os.path.join(_REPO, "migrations", "_archive", "065_*.sql"))
        assert hits, "migration 065 missing"
        sql = open(hits[0]).read()
        assert "rookie_prospect_pbp_derived" in sql
        assert "rookie_prospect_pbp_game_logs" in sql

    def test_both_renderers_merge_rows_into_metric_breakdown(self):
        # The rookies renderer JS moved out of rookies_page.py's inline
        # page into static/prospects.js (Batch 1 shell diet); read the
        # builder and its bundle together as the page surface.
        page = (open(os.path.join(
            _REPO, "dashboard_services", "pages", "rookies_page.py")).read()
            + "\n" + open(os.path.join(
                _REPO, "static", "prospects.js")).read())
        app = open(os.path.join(_REPO, "static", "app.js")).read()
        css = open(os.path.join(_REPO, "static", "dashboard.css")).read()
        api = open(os.path.join(
            _REPO, "dashboard_services", "rookie_api.py")).read()
        for src in (page, app):
            # The rows ride the shared derived_metrics list (merged
            # in the API); the renderers group them via these keys.
            assert "derived_metrics" in src
            assert "'Usage'" in src
            assert "Red-zone target share" in src
            assert "Air yards per catch" in src
            assert "Median game" in src
            # Compact rows (2026-12-02): the entry detail no longer
            # stacks under the name; its leading fraction rides the
            # value as rc-m-frac text and the provenance moved to the
            # section's one-line MetricsProv statement.
            assert "rc-m-frac" in src
            assert "MetricsProv" in src
        assert ".rc-m-frac" in css
        # The API appends the play rows to derived_metrics itself.
        assert 'detail["derived_metrics"] = list(detail["derived_metrics"]) + _pbp_rows' in api

    def test_backfill_script_exists_and_is_dry_run_first(self):
        path = os.path.join(
            _REPO, "scripts", "backfill_pbp_derived_from_cache.py")
        src = open(path).read()
        assert "CFBD_CALL_BUDGET" in src
        assert "pbp_sink" in src
        assert "derive_pbp_game_logs" in src


class TestProvenanceGuard:
    """The new code paths must never touch the banned families:
    charted-data fields (licensed, cannot be sold), the formula
    index that wears a measured stat's name, and route estimates."""

    BANNED = ("slot_rate", "contested", "drop_rate", "eval_perf_vs_top_def",
              "routes_run", "yprr", "tprr", "elusive", "pff",
              "avoided_tackles", "reception_perception")

    def test_new_functions_are_clean(self):
        from dashboard_services import rookie_api as api

        sources = [
            inspect.getsource(ing._resolve_rusher),
            inspect.getsource(ing._script_state),
            inspect.getsource(ing._top_defenses),
            inspect.getsource(ing.derive_pbp_game_logs),
            inspect.getsource(ing._write_player_pbp_derived),
            inspect.getsource(ing._write_player_game_logs),
            inspect.getsource(api._pbp_derived_payload),
            inspect.getsource(api._pbp_aggregate_rows),
            inspect.getsource(api._pbp_log_rows),
        ]
        blob = "\n".join(sources).lower()
        for banned in self.BANNED:
            assert banned not in blob, banned

    def test_backfill_and_migration_are_clean(self):
        for rel in ("scripts/backfill_pbp_derived_from_cache.py",
                    "migrations/_archive/065_prospect_pbp_derived.sql"):
            src = open(os.path.join(_REPO, rel)).read().lower()
            for banned in self.BANNED:
                assert banned not in src, (rel, banned)
