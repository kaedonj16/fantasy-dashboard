"""Rush zones (the run map): per-player rush direction splits.

The rush-direction analogue of the target zones: direction from the
play text's word after "rush" (left / middle / right - middle is the
interior bucket), folded per player from games in which THAT
player's derived rushing reconciles with his box score rushing
CAR/YDS exactly.  The gate is per player (2027-01-01): one rusher's
mismatch excludes only his own splits from the game, never the
whole game's - the whole-game gate it replaced failed ~1,000 of
~1,000 games in a class run and banked nothing at all.  The
reconciliation speaks the box's NCAA accounting, both halves proven
against the cached Ohio State vs Miami 2025 payloads: sacks count
as rushing attempts for the sacked QB in the box (Sayin's line was
exactly his 5 sacks, 5 CAR for -42 YDS) and kneel-downs are
credited to a " Team" pseudo-rusher (exactly the QB's kneels).
A carry with no direction word (the scoring-summary form) stays
unclassified - per game, classified + unclassified == derived
carries, always.  Storage replaces a player-season's rows per
composition (never double-adds), counted with honest coverage:
games_covered counts only the games that player himself banked.

Fixtures use the real Ohio State play texts from the PBP pack tests
(Bo Jackson's hand-computed game) and the real CFBD text forms in
the repo's fixtures ("rush left guard" from the data-sources tests).
"""

import datetime as _dt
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


class TestClassifyRushDirection:
    def test_middle(self):
        play = _play("#25 B.Jackson rush middle for 4 yards gain to "
                     "the Maryla00 TOUCHDOWN")
        assert ing._classify_rush_direction(play) == "middle"

    def test_left_and_right(self):
        assert ing._classify_rush_direction(_play(
            "#25 B.Jackson rush left for 6 yards gain to the "
            "Maryla00 TOUCHDOWN")) == "left"
        assert ing._classify_rush_direction(_play(
            "#25 B.Jackson rush right for 2 yards gain to the "
            "Maryla03")) == "right"

    def test_gap_suffixed_form_reads_the_direction_word_only(self):
        # Real form (Ohio State 2026 fixture): "rush left guard" -
        # the direction is left; the gap word is never a split.
        play = _play("Shotgun #32 I.West rush left guard for 5 yards "
                     "to the OhioSt30")
        assert ing._classify_rush_direction(play) == "left"
        play = _play("Shotgun #32 I.West rush right tackle for 3 yards")
        assert ing._classify_rush_direction(play) == "right"

    def test_keeper_form(self):
        play = _play("#10 J.Sayin rush left for 3 yards")
        assert ing._classify_rush_direction(play) == "left"

    def test_summary_form_has_no_direction(self):
        play = _play("Bo Jackson 12 Yd Run (Connor Hawkins Kick)")
        assert ing._classify_rush_direction(play) is None

    def test_pass_play_has_no_direction(self):
        play = _play("Shotgun #10 J.Sayin pass complete short left to "
                     "#4 J.Smith for 12 yards")
        assert ing._classify_rush_direction(play) is None

    def test_rush_without_a_direction_word(self):
        play = _play("#25 B.Jackson rush for 3 yards")
        assert ing._classify_rush_direction(play) is None


def _bo_game_plays():
    """Bo Jackson's hand-computed game (from the PBP pack tests):
    detailed carries middle 4 (TD), right 2, left 6 (TD), middle 3,
    right 9, plus a 12-yard scoring-summary carry with no direction.
    plays_carries 6, rush yards 36."""
    return [
        _play("#25 B.Jackson rush middle for 4 yards gain to the "
              "Maryla00 TOUCHDOWN", id="b6", playType="Rushing Touchdown",
              yardsToGoal=4, yardsGained=4),
        _play("#25 B.Jackson rush right for 2 yards gain to the "
              "Maryla03", id="b7", playType="Rush", yardsToGoal=5,
              yardsGained=2),
        _play("#25 B.Jackson rush left for 6 yards gain to the "
              "Maryla00 TOUCHDOWN", id="b8", playType="Rush",
              yardsToGoal=6, yardsGained=6),
        _play("#25 B.Jackson rush middle for 3 yards gain to the "
              "Maryla17", id="b9", playType="Rush", yardsToGoal=20,
              yardsGained=3),
        _play("#25 B.Jackson rush right for 9 yards gain to the "
              "Maryla12", id="b10", playType="Rush", yardsToGoal=21,
              yardsGained=9),
        _play("Bo Jackson 12 Yd Run (Connor Hawkins Kick)", id="b11",
              playType="Rushing Touchdown", yardsToGoal=12,
              yardsGained=12),
        _play("#10 J.Sayin rush left for 3 yards", id="q1",
              playType="Rush", yardsToGoal=50, yardsGained=3),
        # The other team's offense: ignored entirely.
        {"playText": "#0 D.Williams rush right for 4 yards",
         "offense": "Maryland", "defense": "Ohio State",
         "gameId": 9001, "id": "x1", "playType": "Rush",
         "yardsToGoal": 30, "yardsGained": 4},
    ]


class TestDeriveGameRushZones:
    def _derived(self):
        by_jersey, by_name, roster_names = _roster_maps()
        return ing._derive_game_targets(
            _bo_game_plays(), "Ohio State", by_jersey, by_name,
            roster_names)

    def test_direction_splits(self):
        zones = self._derived()["rush_zones"]["bo jackson"]
        assert zones == {
            "middle": {"carries": 2, "yards": 7},
            "right": {"carries": 2, "yards": 11},
            "left": {"carries": 1, "yards": 6},
        }

    def test_partition_invariant(self):
        derived = self._derived()
        zones = derived["rush_zones"]["bo jackson"]
        classified = sum(c["carries"] for c in zones.values())
        total = derived["pbp"]["bo jackson"]["plays_carries"]
        # The 12-yard summary carry is the one unclassified carry.
        assert classified == 5
        assert total == 6
        assert classified + 1 == total
        # Yards partition the same way (36 total, 12 unclassified).
        assert sum(c["yards"] for c in zones.values()) == 24

    def test_keeper_counts_too(self):
        zones = self._derived()["rush_zones"]["julian sayin"]
        assert zones == {"left": {"carries": 1, "yards": 3}}


# ── NCAA accounting: sacks and kneel-downs ──────────────────────
# Real CFBD forms, verified against the cached Ohio State vs Miami
# 2025 payloads: sacks are typed "Sack" ("Shotgun #10 J.Sayin
# sacked for loss of 10 yards to the OSU17 (#3 A.Mesidor)") and the
# box counts them as rushing attempts for the sacked QB (Sayin's
# box line in that game is exactly his 5 sacks: 5 CAR for -42 YDS);
# kneels are typed "Rush" ("Kneel down by #11 C.Beck at MIA30 for
# loss of 1 yard") and the box credits them to a " Team" line
# (Miami's is exactly Beck's two kneels: 2 CAR for -2 YDS).  The
# parse buckets both in their own fields - never as carries - and
# the rush gate reconciles them exactly (see TestFetchRushSink).


def _sayin_sack_plays():
    """Sayin's five sacks from the real game: -10, -6, -13, -4, -9
    (box: 5 CAR for -42 YDS, and no other rushing line for him)."""
    return [
        _play(f"Shotgun #10 J.Sayin sacked for loss of {yds} yards "
              f"to the Maryla17 (#3 A.Mesidor)", id=f"s{i}",
              playType="Sack", yardsToGoal=73, yardsGained=-yds)
        for i, yds in enumerate((10, 6, 13, 4, 9))
    ]


class TestDeriveSacksKneels:
    def _derived(self, plays):
        by_jersey, by_name, roster_names = _roster_maps()
        return ing._derive_game_targets(
            plays, "Ohio State", by_jersey, by_name, roster_names)

    def test_sacks_bucket_exactly_the_box_line(self):
        derived = self._derived(_sayin_sack_plays())
        assert derived["sacks"] == {
            "julian sayin": {"carries": 5, "yards": -42}}
        # Sacks are not carries in the PBP counters, ever.
        assert "julian sayin" not in derived["pbp"]
        assert derived["sack_kneel_unresolved"] == 0

    def test_kneels_bucket_to_the_kneeler(self):
        derived = self._derived([
            _play("Kneel down by #10 J.Sayin at Maryla40 for loss "
                  "of 1 yard", id="k1", playType="Rush",
                  yardsToGoal=60, yardsGained=-1),
            _play("(0:39) Kneel down by #10 J.Sayin at Maryla41 for "
                  "loss of 1 yard", id="k2", playType="Rush",
                  yardsToGoal=61, yardsGained=-1),
        ])
        assert derived["kneels"] == {
            "julian sayin": {"carries": 2, "yards": -2}}
        assert "julian sayin" not in derived["pbp"]
        assert derived["sack_kneel_unresolved"] == 0

    def test_unresolved_sack_is_counted_not_dropped(self):
        derived = self._derived([
            _play("Shotgun #99 Q.Unknown sacked for loss of 8 yards",
                  id="s9", playType="Sack", yardsToGoal=60,
                  yardsGained=-8),
        ])
        assert derived["sacks"] == {}
        assert derived["sack_kneel_unresolved"] == 1

    def test_sacks_do_not_enter_rush_zones_or_coverage_totals(self):
        derived = self._derived(_bo_game_plays() + _sayin_sack_plays())
        # Sayin's only rush-zone entry stays his 3-yard keeper.
        assert derived["rush_zones"]["julian sayin"] == {
            "left": {"carries": 1, "yards": 3}}
        assert derived["pbp"]["julian sayin"]["plays_carries"] == 1


def _box_payload(rushing, receiving=None, game_id=9001):
    """One /games/players payload: Ohio State + Maryland entries."""
    def _team(name, rush, rec):
        cats = []
        if rush is not None:
            cats.append({"name": "rushing", "types": [
                {"name": "CAR", "athletes": [
                    {"name": n, "stat": str(v["carries"])}
                    for n, v in rush.items()]},
                {"name": "YDS", "athletes": [
                    {"name": n, "stat": str(v["yards"])}
                    for n, v in rush.items()]},
            ]})
        if rec is not None:
            cats.append({"name": "receiving", "types": [
                {"name": "REC", "athletes": [
                    {"name": n, "stat": str(v)} for n, v in rec.items()]},
            ]})
        return {"team": name, "categories": cats}

    return [{"id": game_id, "teams": [
        _team("Ohio State", rushing, receiving),
        _team("Maryland", {}, {}),
    ]}]


class TestBoxRushing:
    def test_reads_car_and_yds(self):
        payload = _box_payload(
            {"Bo Jackson": {"carries": 6, "yards": 36},
             "Julian Sayin": {"carries": 1, "yards": 3}})
        out = ing._box_rushing(payload, 9001, "Ohio State", set())
        assert out == {"bo jackson": {"carries": 6, "yards": 36},
                       "julian sayin": {"carries": 1, "yards": 3}}

    def test_game_not_found(self):
        payload = _box_payload({"Bo Jackson": {"carries": 6, "yards": 36}})
        assert ing._box_rushing(payload, 4242, "Ohio State", set()) is None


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


class TestWritePlayerRushZones:
    def test_recomposition_replaces_never_adds(self, monkeypatch):
        import dashboard_services.db as db

        prefix = ing._player_id_prefix(2027)
        pid = prefix + "bo_jackson"
        conn = _FakeConn({pid})
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)

        n = ing._write_player_rush_zones(
            2027, 2026,
            {"bo jackson": {"middle": (10, 44), "left": (5, 30)}},
            {"bo jackson": {"games_covered": 3, "classified": 15,
                            "total": 17}})
        assert n == 1
        stmts = list(conn.statements)
        assert any("DELETE FROM rookie_prospect_rush_zones" in s
                   for s, _p in stmts)
        inserts = [p for s, p in stmts
                   if "INSERT INTO rookie_prospect_rush_zones" in s]
        assert inserts == [(pid, 2026, "left", 5, 30),
                           (pid, 2026, "middle", 10, 44)]
        cov = [p for s, p in stmts
               if "INSERT INTO rookie_prospect_rush_zone_coverage" in s]
        assert cov == [(pid, 2026, 3, 15, 17)]

        conn.statements.clear()
        n = ing._write_player_rush_zones(
            2027, 2026,
            {"bo jackson": {"right": (4, 20)}},
            {"bo jackson": {"games_covered": 4, "classified": 4,
                            "total": 4}})
        assert n == 1
        inserts = [p for s, p in conn.statements
                   if "INSERT INTO rookie_prospect_rush_zones" in s]
        # Only the new composition's cells: the old middle/left rows
        # were deleted first, not added to.
        assert inserts == [(pid, 2026, "right", 4, 20)]

    def test_non_prospect_names_are_not_written(self, monkeypatch):
        import dashboard_services.db as db

        conn = _FakeConn(set())
        monkeypatch.setattr(db, "get_conn", lambda *a, **k: conn)
        n = ing._write_player_rush_zones(
            2027, 2026,
            {"random roster": {"middle": (3, 9)}},
            {"random roster": {"games_covered": 1, "classified": 3,
                               "total": 3}})
        assert n == 0


@pytest.fixture()
def rush_fetch_env(monkeypatch):
    """
    Drive fetch_cfbd_targets_from_plays over one finished-season
    (2025) Ohio State game with a fake transport; every DB read the
    fetch makes is stubbed empty so the run is a from-scratch fold.
    """
    state = {"plays": [], "box": {}, "roster": [], "marked": []}
    monkeypatch.setattr(ing, "CFBD_KEY", "test-key")
    monkeypatch.setattr(ing, "_today", lambda: _dt.date(2026, 9, 26))
    monkeypatch.setattr(ing.time, "sleep", lambda _s: None)
    monkeypatch.setattr(ing, "_get_existing_targets", lambda *a, **k: {})
    monkeypatch.setattr(ing, "_get_fetched_weeks", lambda *a, **k: {})
    monkeypatch.setattr(ing, "_get_team_targets_baselines",
                        lambda *a, **k: {})
    monkeypatch.setattr(ing, "_get_existing_rush_zones", lambda *a, **k: {})
    monkeypatch.setattr(ing, "_get_existing_rush_zone_coverage",
                        lambda *a, **k: {})
    monkeypatch.setattr(
        ing, "_mark_weeks_fetched",
        lambda kind, season, team, weeks: state["marked"].append(
            (kind, season, team, tuple(weeks))))
    monkeypatch.setattr(ing, "_record_team_targets", lambda *a, **k: None)

    def fake_cfbd_get(path, params=None, retries=2):
        params = params or {}
        if path == "/plays":
            # The real API returns only the requested week's plays.
            return [p for p in state["plays"]
                    if p.get("week") == params.get("week")]
        if path == "/games/players":
            return state["box"].get((params["year"], params["week"]), [])
        if path == "/roster":
            return state["roster"]
        raise AssertionError(f"Unexpected path in fake transport: {path}")

    monkeypatch.setattr(ing, "_cfbd_get", fake_cfbd_get)
    return state


def _fahey_game_plays():
    """One 2025 Ohio State game (id 555, week 3): Smith 2 REC on 3
    targets (full named coverage), Jackson 5 carries for 27 yards -
    middle 2 for 7, right 1 for 2, left 1 for 6, and a 12-yard
    scoring-summary carry with no direction."""
    osu = "Ohio State"
    def p(pid, text, **kw):
        play = {"playText": text, "offense": osu, "defense": "Ball State",
                "gameId": 555, "id": pid, "week": 3}
        play.update(kw)
        return play

    return [
        p(1, "Shotgun #13 L.Fahey pass complete deep middle to "
             "#4 J.Smith caught at BallSt20, for 30 yards to the "
             "BallSt10", playType="Pass Reception", yardsToGoal=50,
             yardsGained=30),
        p(2, "Shotgun #13 L.Fahey pass complete short right to "
             "#4 J.Smith caught at OhioSt35, for 5 yards to the "
             "OhioSt40", playType="Pass Reception", yardsToGoal=60,
             yardsGained=5),
        p(3, "Shotgun #13 L.Fahey pass incomplete deep right to "
             "#4 J.Smith thrown to BallSt15",
             playType="Pass Incompletion", yardsToGoal=45, yardsGained=0),
        p(4, "#25 B.Jackson rush middle for 4 yards gain to the "
             "BallSt46", playType="Rush", yardsToGoal=50, yardsGained=4),
        p(5, "#25 B.Jackson rush middle for 3 yards gain to the "
             "BallSt43", playType="Rush", yardsToGoal=46, yardsGained=3),
        p(6, "#25 B.Jackson rush right for 2 yards gain to the "
             "BallSt41", playType="Rush", yardsToGoal=43, yardsGained=2),
        p(7, "#25 B.Jackson rush left for 6 yards gain to the "
             "BallSt35", playType="Rush", yardsToGoal=41, yardsGained=6),
        p(8, "Bo Jackson 12 Yd Run (Connor Hawkins Kick)",
          playType="Rushing Touchdown", yardsToGoal=35, yardsGained=12),
    ]


_ROSTER_2025 = [
    {"firstName": "Luke", "lastName": "Fahey", "jersey": 13},
    {"firstName": "Jeremiah", "lastName": "Smith", "jersey": 4},
    {"firstName": "Bo", "lastName": "Jackson", "jersey": 25},
]


class TestFetchRushSink:
    def _run(self, state, box_rushing):
        state["roster"] = _ROSTER_2025
        state["plays"] = _fahey_game_plays()
        state["box"] = {(2025, 3): _box_payload(
            box_rushing, {"Jeremiah Smith": 2}, game_id=555)}
        collected = {}

        def _sink(season, team, zones_by_name, coverage_by_name):
            collected["season"] = season
            collected["team"] = team
            collected["zones"] = zones_by_name
            collected["coverage"] = coverage_by_name

        result = ing.fetch_cfbd_targets_from_plays(
            2026, {2025: ["Ohio State"]}, adopt_stored=False,
            rush_sink=_sink)
        return result, collected

    def test_rush_validated_game_folds_splits_and_coverage(
            self, rush_fetch_env):
        result, collected = self._run(
            rush_fetch_env, {"Bo Jackson": {"carries": 5, "yards": 27}})
        # The game also validated for targets as usual.
        assert result["jeremiah smith"][2025]["targets"] == 3
        assert collected["zones"]["bo jackson"] == {
            "middle": (2, 7), "right": (1, 2), "left": (1, 6)}
        # Coverage: 1 rush-validated game, 4 classified of 5 carries
        # (the summary carry is honestly unclassified).
        assert collected["coverage"]["bo jackson"] == {
            "games_covered": 1, "classified": 4, "total": 5}

    def test_rush_mismatch_game_contributes_no_splits(
            self, rush_fetch_env):
        # Box says 6 carries; the parse proves 5.  Jackson is the
        # game's only rusher, so his exclusion empties the fold.
        # The game still counts for targets (its REC gate passed)
        # but the run map gets nothing from a player whose totals
        # it cannot prove.
        result, collected = self._run(
            rush_fetch_env, {"Bo Jackson": {"carries": 6, "yards": 27}})
        assert result["jeremiah smith"][2025]["targets"] == 3
        assert collected == {}

    def test_yardage_mismatch_also_fails(self, rush_fetch_env):
        result, collected = self._run(
            rush_fetch_env, {"Bo Jackson": {"carries": 5, "yards": 30}})
        assert result["jeremiah smith"][2025]["targets"] == 3
        assert collected == {}

    # ── The sack/kneel game: same Fahey game, plus Sayin keeper
    # (1 for 3), two Sayin sacks (-10, -7) and one Sayin kneel
    # (-1).  NCAA box terms: Sayin 3 CAR for -14 YDS (keeper +
    # sacks), a Team line of 1 CAR for -1 YDS (the kneel), Jackson
    # untouched at 5 for 27.
    def _run_sack_game(self, state, box_rushing):
        state["roster"] = _ROSTER_2025 + [
            {"firstName": "Julian", "lastName": "Sayin", "jersey": 10}]
        osu = "Ohio State"

        def p(pid, text, **kw):
            play = {"playText": text, "offense": osu,
                    "defense": "Ball State", "gameId": 555,
                    "id": pid, "week": 3}
            play.update(kw)
            return play

        state["plays"] = _fahey_game_plays() + [
            p(20, "#10 J.Sayin rush left for 3 yards gain to the "
                  "BallSt30", playType="Rush", yardsToGoal=33,
              yardsGained=3),
            p(21, "Shotgun #10 J.Sayin sacked for loss of 10 yards "
                  "to the BallSt43 (#3 A.Mesidor)", playType="Sack",
              yardsToGoal=33, yardsGained=-10),
            p(22, "Shotgun #10 J.Sayin sacked for loss of 7 yards "
                  "to the BallSt50 (#3 A.Mesidor)", playType="Sack",
              yardsToGoal=43, yardsGained=-7),
            p(23, "Kneel down by #10 J.Sayin at BallSt44 for loss "
                  "of 1 yard", playType="Rush", yardsToGoal=44,
              yardsGained=-1),
        ]
        state["box"] = {(2025, 3): _box_payload(
            box_rushing, {"Jeremiah Smith": 2}, game_id=555)}
        collected = {}

        def _sink(season, team, zones_by_name, coverage_by_name):
            collected["zones"] = zones_by_name
            collected["coverage"] = coverage_by_name

        result = ing.fetch_cfbd_targets_from_plays(
            2026, {2025: ["Ohio State"]}, adopt_stored=False,
            rush_sink=_sink)
        return result, collected

    _SACK_GAME_BOX = {
        "Bo Jackson": {"carries": 5, "yards": 27},
        "Julian Sayin": {"carries": 3, "yards": -14},
        "Team": {"carries": 1, "yards": -1},
    }

    def test_sack_and_kneel_game_now_folds(self, rush_fetch_env):
        result, collected = self._run_sack_game(
            rush_fetch_env, dict(self._SACK_GAME_BOX))
        assert result["jeremiah smith"][2025]["targets"] == 3
        assert collected["zones"]["bo jackson"] == {
            "middle": (2, 7), "right": (1, 2), "left": (1, 6)}
        # Only the keeper is a carry: sacks and the kneel never
        # enter Sayin's rush splits or coverage totals.
        assert collected["zones"]["julian sayin"] == {"left": (1, 3)}
        assert collected["coverage"]["julian sayin"] == {
            "games_covered": 1, "classified": 1, "total": 1}
        assert collected["coverage"]["bo jackson"] == {
            "games_covered": 1, "classified": 4, "total": 5}

    def test_sack_line_off_by_a_yard_excludes_only_sayin(
            self, rush_fetch_env):
        # Sayin's folded line (keeper + sacks) is 3 for -14; the
        # box says -13.  Per-player gate: Sayin alone is excluded,
        # Jackson's exact line still banks.
        box = dict(self._SACK_GAME_BOX)
        box["Julian Sayin"] = {"carries": 3, "yards": -13}
        result, collected = self._run_sack_game(rush_fetch_env, box)
        assert result["jeremiah smith"][2025]["targets"] == 3
        assert collected["zones"] == {"bo jackson": {
            "middle": (2, 7), "right": (1, 2), "left": (1, 6)}}
        assert collected["coverage"] == {"bo jackson": {
            "games_covered": 1, "classified": 4, "total": 5}}

    def test_kneel_without_a_team_line_excludes_only_the_kneeler(
            self, rush_fetch_env):
        # The box has no Team line for Sayin's kneel: the kneel
        # aggregate cannot be reconciled, so the kneeler sits the
        # game out.  Jackson has no kneels and banks on his own
        # exact line.
        box = dict(self._SACK_GAME_BOX)
        del box["Team"]
        result, collected = self._run_sack_game(rush_fetch_env, box)
        assert result["jeremiah smith"][2025]["targets"] == 3
        assert collected["zones"] == {"bo jackson": {
            "middle": (2, 7), "right": (1, 2), "left": (1, 6)}}
        assert collected["coverage"] == {"bo jackson": {
            "games_covered": 1, "classified": 4, "total": 5}}

    def test_team_line_beyond_the_kneels_excludes_only_the_kneeler(
            self, rush_fetch_env):
        box = dict(self._SACK_GAME_BOX)
        box["Team"] = {"carries": 2, "yards": -2}
        result, collected = self._run_sack_game(rush_fetch_env, box)
        assert result["jeremiah smith"][2025]["targets"] == 3
        assert collected["zones"] == {"bo jackson": {
            "middle": (2, 7), "right": (1, 2), "left": (1, 6)}}
        assert collected["coverage"] == {"bo jackson": {
            "games_covered": 1, "classified": 4, "total": 5}}

    # ── Per-player gate: one rusher's single-carry gap (the
    # Dec-14 shape: derived 18 vs box 19) no longer voids the
    # whole game, and coverage counts only the games each player
    # himself banked.
    def _run_two_rusher_games(self, state, box_by_week):
        """Game 555 (week 3): Fahey game + a Sayin keeper, with the
        caller's box.  Game 556 (week 4): Jackson alone, 2 carries
        for 9, box-exact, no passes (provably pass-less)."""
        state["roster"] = _ROSTER_2025 + [
            {"firstName": "Julian", "lastName": "Sayin", "jersey": 10}]
        osu = "Ohio State"

        def p(pid, text, game, week, **kw):
            play = {"playText": text, "offense": osu,
                    "defense": "Ball State", "gameId": game,
                    "id": pid, "week": week}
            play.update(kw)
            return play

        state["plays"] = _fahey_game_plays() + [
            p(20, "#10 J.Sayin rush left for 3 yards gain to the "
                  "BallSt30", 555, 3, playType="Rush", yardsToGoal=33,
              yardsGained=3),
            p(30, "#25 B.Jackson rush middle for 4 yards gain to "
                  "the BallSt46", 556, 4, playType="Rush",
              yardsToGoal=50, yardsGained=4),
            p(31, "#25 B.Jackson rush middle for 5 yards gain to "
                  "the BallSt41", 556, 4, playType="Rush",
              yardsToGoal=46, yardsGained=5),
        ]
        state["box"] = box_by_week
        collected = {}

        def _sink(season, team, zones_by_name, coverage_by_name):
            collected["zones"] = zones_by_name
            collected["coverage"] = coverage_by_name

        result = ing.fetch_cfbd_targets_from_plays(
            2026, {2025: ["Ohio State"]}, adopt_stored=False,
            rush_sink=_sink)
        return result, collected

    def test_one_rusher_mismatch_banks_the_other_and_coverage_is_per_player(
            self, rush_fetch_env):
        # Game 555: box credits Jackson 6 carries (derived 5 - the
        # single-carry gap), Sayin exact at 1 for 3.  Game 556:
        # Jackson exact at 2 for 9.
        box_by_week = {
            (2025, 3): _box_payload(
                {"Bo Jackson": {"carries": 6, "yards": 27},
                 "Julian Sayin": {"carries": 1, "yards": 3}},
                {"Jeremiah Smith": 2}, game_id=555),
            (2025, 4): _box_payload(
                {"Bo Jackson": {"carries": 2, "yards": 9}},
                {}, game_id=556),
        }
        result, collected = self._run_two_rusher_games(
            rush_fetch_env, box_by_week)
        assert result["jeremiah smith"][2025]["targets"] == 3
        # Game 555 banks only Sayin; game 556 banks Jackson.
        assert collected["zones"]["julian sayin"] == {"left": (1, 3)}
        assert collected["zones"]["bo jackson"] == {"middle": (2, 9)}
        # Coverage is per player-game: Jackson is NOT credited with
        # game 555 (his line failed there), Sayin not with 556.
        assert collected["coverage"]["julian sayin"] == {
            "games_covered": 1, "classified": 1, "total": 1}
        assert collected["coverage"]["bo jackson"] == {
            "games_covered": 1, "classified": 2, "total": 2}
