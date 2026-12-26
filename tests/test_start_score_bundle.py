"""Tests for the daily precomputed start/sit score bundles.

Covers: the exact-scoring gate (variant_for_exact_scoring), the batch build
with stubbed data sources, the request-time read path, and the key equivalence
property — a score computed from bundle inputs must equal the score from the
live-gathered inputs the endpoint used before.
"""
import json

import pytest

from data_building import start_score_bundle as ssb
from utils.proj_variant import pick_proj_variant
from utils.start_sit_score import compute_start_score


# ---------------------------------------------------------------------------
# Exact-scoring gate
# ---------------------------------------------------------------------------

def test_variant_round_trip():
    for variant, scoring in ssb.VARIANT_SCORING.items():
        assert pick_proj_variant(scoring) == variant


@pytest.mark.parametrize("settings,want", [
    ({"rec": 1.0, "pass_td": 4}, "ppr"),
    ({"rec": 0.5}, "half_ppr"),
    ({"rec": 0.0, "pass_td": 4}, "std"),
    ({"rec": 1.0, "bonus_rec_te": 0.5}, "tep"),
    ({"rec": 1.0, "pass_td": 6}, "6pt_ppr"),
    ({"rec": 0.5, "pass_td": 6}, "6pt_half"),
    ({"rec": 1.0, "pass_td": 6, "bonus_rec_te": 0.5}, "6pt_tep"),
    # Exotic leagues must NOT use the fast path.
    ({"rec": 0.75}, None),                       # fractional PPR
    ({"rec": 1.0, "bonus_rec_te": 1.0}, None),   # non-canonical TE premium
    ({"rec": 1.0, "rec_yd": 0.15}, None),        # custom yardage rate
    ({"rec": 1.0, "bonus_rec_rb": 1}, None),     # exotic bonus
    ({"rec": 1.0, "pass_td": 5}, None),          # non-4/6 pass TD
    ({}, None),                                  # missing rec is ambiguous
    ({"rec": 1.0, "pass_td": 4, "rec_fd": 0.5}, None),  # first-down points
])
def test_variant_for_exact_scoring(settings, want):
    assert ssb.variant_for_exact_scoring(settings) == want


# ---------------------------------------------------------------------------
# Weekly scoring pass (fixture files)
# ---------------------------------------------------------------------------

def _write_stat_file(tmp_path, season, week, rows):
    p = tmp_path / f"sleeper_stats_s{season}_w{week}.json"
    p.write_text(json.dumps(rows))
    return str(p)


def _line(**kw):
    base = {"position": "RB", "rush_yd": 50, "rush_td": 0, "rec": 2,
            "rec_yd": 15, "fum_lost": 0}
    base.update(kw)
    return base


def test_variant_week_points_matches_live_scorers(tmp_path, monkeypatch):
    from utils.fantasy_scoring import week_stat_points, score_stats
    from utils.season_qualification import qualification_policy

    season = 2026
    _write_stat_file(tmp_path, season, 1, {"1": _line(rush_yd=100, rush_td=1)})
    _write_stat_file(tmp_path, season, 2, {"1": _line(rush_yd=20)})
    _write_stat_file(tmp_path, season, 3, {"1": _line(rush_yd=0, rec=0, rec_yd=0)})
    monkeypatch.setattr(ssb, "_stat_files",
                        lambda s: [str(tmp_path / f"sleeper_stats_s{s}_w{w}.json")
                                   for w in (1, 2, 3)])
    monkeypatch.setattr(
        "utils.projections.qualification_policy",
        lambda s: type("Q", (), {"completed_weeks": (1, 2, 3)})())

    scoring = dict(ssb.VARIANT_SCORING["half_ppr"])
    weekstat, weekly = ssb._variant_week_points(season, scoring)

    # weekstat: >0 filter, week_stat_points scorer, no TE flag.
    exp1 = week_stat_points(_line(rush_yd=100, rush_td=1), scoring, "")
    exp2 = week_stat_points(_line(rush_yd=20), scoring, "")
    exp3 = week_stat_points(_line(rush_yd=0, rec=0, rec_yd=0), scoring, "")
    rec = weekstat["1"]
    assert rec["n"] == sum(1 for e in (exp1, exp2, exp3) if e > 0)
    assert rec["sum"] == pytest.approx(sum(e for e in (exp1, exp2, exp3) if e > 0))
    # weekly: every stat line counts (no >0 filter), score_stats with position.
    assert weekly["1"] == pytest.approx([
        score_stats(_line(rush_yd=100, rush_td=1), scoring, "RB"),
        score_stats(_line(rush_yd=20), scoring, "RB"),
        score_stats(_line(rush_yd=0, rec=0, rec_yd=0), scoring, "RB"),
    ])

    # weekstat itself is unchanged (it still feeds nothing but its own
    # contract); the rating's form/usage inputs come from
    # derive_start_sit_inputs, covered by its own test below.


def test_derive_start_sit_inputs_played_weeks(tmp_path, monkeypatch):
    """Played weeks are participation weeks (gp >= 1 or a snap count
    present): a participated week with no points line counts as a real
    0.0 game (the Jonah Coleman Week 1 2026 shape: gp=1, 3 snaps, zero
    touches, Sleeper emits no pts_ppr). A row with neither marker is a
    did-not-play row and never counts. Recent form is the last 3 PLAYED
    weeks; usage is the absolute per-game delta of opportunities (RB) /
    targets (WR) from the raw stat rows."""
    from utils.fantasy_scoring import week_stat_points

    season = 2026
    scoring = dict(ssb.VARIANT_SCORING["ppr"])
    rb = "101"
    # w2 is a participation week for the RB: dressed, 3 snaps, played,
    # but no production and no points line. It counts, as 0.0.
    # w6 is a did-not-play row: bookkeeping keys only, no gp, no snaps.
    rows = {
        1: {rb: {"position": "RB", "gp": 1, "off_snp": 40, "pts_ppr": 10.0, "rush_att": 8, "rec_tgt": 2,
                 "rush_yd": 100, "rec": 0, "rec_yd": 0}},
        2: {rb: {"position": "RB", "gp": 1, "off_snp": 3}},
        3: {rb: {"position": "RB", "gp": 1, "off_snp": 40, "pts_ppr": 20.0, "rush_att": 10, "rec_tgt": 4,
                 "rush_yd": 200, "rec": 0, "rec_yd": 0}},
        4: {rb: {"position": "RB", "gp": 1, "off_snp": 40, "pts_ppr": 30.0, "rush_att": 14, "rec_tgt": 4,
                 "rush_yd": 300, "rec": 0, "rec_yd": 0}},
        5: {rb: {"position": "RB", "gp": 1, "off_snp": 40, "pts_ppr": 40.0, "rush_att": 18, "rec_tgt": 4,
                 "rush_yd": 400, "rec": 0, "rec_yd": 0}},
        6: {rb: {"position": "RB", "gms_active": 1.0, "pos_rank_ppr": 999.0}},
    }
    for w, payload in rows.items():
        _write_stat_file(tmp_path, season, w, payload)
    monkeypatch.setattr(ssb, "_stat_files",
                        lambda s: [str(tmp_path / f"sleeper_stats_s{s}_w{w}.json")
                                   for w in (1, 2, 3, 4, 5, 6)])
    monkeypatch.setattr("utils.utils.load_players_index",
                        lambda: {rb: {"pos": "RB", "team": "DET"}})
    ssb._DERIVE_CACHE.clear()

    out = ssb.derive_start_sit_inputs(season, scoring)
    inp = out[rb]
    scored = [week_stat_points(rows[w][rb], scoring, "") for w in (1, 2, 3, 4, 5)]
    assert scored[1] == 0.0  # the participation week scores zero
    assert inp["played_games"] == 5  # w2 counts; the w6 DNP row does not
    assert inp["season_ppg"] == pytest.approx(sum(scored) / 5)
    assert inp["recent_ppg"] == pytest.approx(sum(scored[-3:]) / 3)
    # Display-only L4 (the compare rows labeled "L4 PPG"): last 4 played,
    # which here includes the 0.0 week and differs from the last-3 input.
    assert inp["last4_ppg"] == pytest.approx(sum(scored[-4:]) / 4)
    assert inp["last4_ppg"] != pytest.approx(inp["recent_ppg"])
    # Opportunities per played week: 10, 0, 14, 18, 22.
    assert inp["usage_season_avg"] == pytest.approx(12.8)
    assert inp["usage_delta"] == pytest.approx(5.2)
    ssb._DERIVE_CACHE.clear()


@pytest.mark.parametrize("row,want", [
    # Snaps present: they decide.
    ({"gp": 1, "off_snp": 40, "rush_att": 8}, True),
    ({"gp": 1, "off_snp": 3}, True),          # played, zero production
    ({"gp": 1, "off_snp": 0, "st_snp": 8}, False),   # explicit zero
    # The Sean Tucker shape (2026 Weeks 11/13): gp stamped, special-
    # teams snaps and returns only, the feed omits off_snp entirely.
    ({"gp": 1, "st_snp": 8, "kr": 3, "kr_yd": 88}, False),
    ({"gp": 1, "st_snp": 1}, False),
    # Snap data missing: evidence of his own unit's work decides.
    ({"gp": 1, "rush_att": 5, "rush_yd": 60}, True),
    ({"gp": 1, "rec_tgt": 2}, True),
    ({"gp": 1, "xpm": 2, "xpa": 2}, True),    # kicker: no off_snp ever
    ({"gp": 1, "sack": 2.0, "pts_allow": 9.0}, True),  # team defense
    ({"gp": 1, "off_snp": "junk", "rush_att": 2}, True),   # junk -> evidence
    ({"gp": 1, "off_snp": "junk"}, False),
    # Pure bookkeeping: never a game.
    ({"gms_active": 1.0, "pos_rank_ppr": 999.0}, False),
    ({"gp": 1}, False),
    ({}, False),
])
def test_row_is_played_week(row, want):
    assert ssb._row_is_played_week(row) is want


def test_derive_excludes_special_teams_only_weeks(tmp_path, monkeypatch):
    """A special-teams-only week is not a played game (Kaedon,
    2026-12-17): the player dressed and the feed stamps gp=1, but he
    took zero offensive snaps, so the week must enter no form window,
    no season average and not the cap's last-4 window. Sean Tucker's
    2026 is the case: ST-only Weeks 11/13 sat in his last-4 as 0.0
    games and, with the projection cap judging that window, buried a
    starter-priced Week 15 line. Weeks with offensive snaps and zero
    production still count as 0.0 games, and a week whose snap data
    is missing still counts on offensive evidence."""
    from utils.fantasy_scoring import week_stat_points

    season = 2026
    scoring = dict(ssb.VARIANT_SCORING["ppr"])
    rb = "201"
    rows = {
        1: {rb: {"position": "RB", "gp": 1, "off_snp": 40, "tm_off_snp": 60,
                 "rush_att": 8, "rec_tgt": 2, "rush_yd": 100,
                 "rec": 0, "rec_yd": 0}},
        2: {rb: {"position": "RB", "gp": 1, "off_snp": 35, "tm_off_snp": 60,
                 "rush_att": 10, "rec_tgt": 4, "rush_yd": 200,
                 "rec": 0, "rec_yd": 0}},
        # ST-only: gp stamped, returns and ST snaps, no off_snp key.
        3: {rb: {"position": "RB", "gp": 1, "st_snp": 8, "tm_off_snp": 60,
                 "tm_st_snp": 25, "kr": 3, "kr_yd": 88}},
        4: {rb: {"position": "RB", "gp": 1, "off_snp": 8, "tm_off_snp": 60,
                 "rush_att": 4, "rec_tgt": 1, "rush_yd": 20,
                 "rec": 1, "rec_yd": 9}},
        # ST-only with an explicit zero snap count.
        5: {rb: {"position": "RB", "gp": 1, "off_snp": 0, "tm_off_snp": 60,
                 "st_snp": 5}},
        # No snap data at all, but real offensive work: counts.
        6: {rb: {"position": "RB", "gp": 1, "rush_att": 5, "rec_tgt": 0,
                 "rush_yd": 60, "rec": 0, "rec_yd": 0}},
        # Played (20 snaps), zero production: a real 0.0 game.
        7: {rb: {"position": "RB", "gp": 1, "off_snp": 20, "tm_off_snp": 60}},
    }
    for w, payload in rows.items():
        _write_stat_file(tmp_path, season, w, payload)
    monkeypatch.setattr(ssb, "_stat_files",
                        lambda s: [str(tmp_path / f"sleeper_stats_s{s}_w{w}.json")
                                   for w in (1, 2, 3, 4, 5, 6, 7)])
    monkeypatch.setattr("utils.utils.load_players_index",
                        lambda: {rb: {"pos": "RB", "team": "TB"}})
    ssb._DERIVE_CACHE.clear()

    out = ssb.derive_start_sit_inputs(season, scoring)
    inp = out[rb]
    played = [week_stat_points(rows[w][rb], scoring, "")
              for w in (1, 2, 4, 6, 7)]
    assert played[-1] == 0.0  # the no-production week is a real 0.0
    assert inp["played_games"] == 5  # weeks 3 and 5 never happened
    assert inp["season_ppg"] == pytest.approx(sum(played) / 5)
    assert inp["recent_ppg"] == pytest.approx(sum(played[-3:]) / 3)
    assert inp["last4_ppg"] == pytest.approx(sum(played[-4:]) / 4)
    # Usage runs on the same played sample: 10, 14, 5, 5, 0.
    assert inp["usage_season_avg"] == pytest.approx(34 / 5)
    ssb._DERIVE_CACHE.clear()


def test_derive_kicker_weeks_count_on_kicking_evidence(tmp_path, monkeypatch):
    """Kicker rows never carry off_snp; their played weeks stand on
    kicking evidence, and a bookkeeping / no-kick week still does not
    count. Guards the snap fallback from emptying non-snap units."""
    season = 2026
    scoring = dict(ssb.VARIANT_SCORING["ppr"])
    pk = "301"
    rows = {
        1: {pk: {"position": "PK", "gp": 1, "xpm": 2, "xpa": 2,
                 "fgm": 1, "fga": 1}},
        2: {pk: {"position": "PK", "gms_active": 1.0,
                 "pos_rank_ppr": 999.0}},
        3: {pk: {"position": "PK", "gp": 1, "st_snp": 10}},
    }
    for w, payload in rows.items():
        _write_stat_file(tmp_path, season, w, payload)
    monkeypatch.setattr(ssb, "_stat_files",
                        lambda s: [str(tmp_path / f"sleeper_stats_s{s}_w{w}.json")
                                   for w in (1, 2, 3)])
    monkeypatch.setattr("utils.utils.load_players_index",
                        lambda: {pk: {"pos": "PK", "team": "DAL"}})
    ssb._DERIVE_CACHE.clear()

    out = ssb.derive_start_sit_inputs(season, scoring)
    assert out[pk]["played_games"] == 1
    ssb._DERIVE_CACHE.clear()


# ---------------------------------------------------------------------------
# Fake DB + build
# ---------------------------------------------------------------------------

class _FakeResult:
    def __init__(self, rows=None, one=None):
        self._rows = rows or []
        self._one = one or {}

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._one


class _FakeCursor:
    """Mirrors psycopg3: executemany lives on the cursor, not the connection."""
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, rows):
        self._conn.statements.append(sql)
        self._conn.written.extend(rows)
        return _FakeResult()


class _FakeConn:
    """Captures writes; serves canned reads. Context-manager compatible."""
    def __init__(self, read_rows=None, count=0):
        self.read_rows = read_rows or []
        self.count = count
        self.written = []   # executemany payloads
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql, params=None):
        self.statements.append(sql)
        if "COUNT(*)" in sql:
            return _FakeResult(one={"n": self.count})
        if sql.strip().upper().startswith("SELECT"):
            return _FakeResult(rows=self.read_rows)
        return _FakeResult()


def _patch_build_deps(monkeypatch, tmp_path):
    """Stub every external data source the batch touches."""
    monkeypatch.setattr("dashboard_services.api.get_nfl_state",
                        lambda: {"season": 2026, "week": 4})
    monkeypatch.setattr(ssb, "init_start_score_db", lambda: None)
    import utils.utils as uu
    monkeypatch.setattr(uu, "load_players_index", lambda: {
        "1": {"pos": "RB", "team": "DET", "injury_status": "Questionable"},
        "2": {"pos": "WR", "team": "GB", "injury_status": ""},
    })
    monkeypatch.setattr(uu, "load_week_sched", lambda s, w: [
        {"home": "DET", "away": "GB", "gameDate": "2026-09-27"},
    ])
    import data_building.weekly_metrics as wm
    monkeypatch.setattr(wm, "get_usage_trends", lambda season: {
        "1": {"delta": 2.5, "season_avg": 18.0},
    })
    import utils.game_conditions as gc
    monkeypatch.setattr(gc, "build_week_conditions",
                        lambda s, w, games: {
                            "DET": {"implied_total": 24.5,
                                    "weather": {"kind": "wind"}},
                            "GB": {"implied_total": 21.0, "weather": {}},
                        })
    import dashboard_services.team_play_volume as tpv
    monkeypatch.setattr(tpv, "load_team_play_volume", lambda season: {
        "teams": {"DET": {}, "GB": {}}, "nfl_avg_plays_faced_pg": 63.0})
    monkeypatch.setattr(uu, "load_week_projection", lambda s, w: {
        "1": {"raw_stats": {"rush_yd": 80}, "ppr": 14.2, "half_ppr": 13.1,
              "std": 12.0, "tep": 14.2, "6pt_ppr": 14.2, "6pt_half": 13.1,
              "6pt_tep": 14.2},
    })
    import data_building.fetch_projections as fp
    # Season PPG must never substitute for a weekly line (a zeroed/absent
    # week means Sleeper has the player at 0.0). Loud sentinel: if the
    # season fallback ever comes back, bundle proj_pts becomes 99.0 and
    # the assertions below fail.
    monkeypatch.setattr(fp, "fetch_sleeper_season_ppg_variants",
                        lambda season, players_index=None: {
                            "1": {"ppr": 99.0}, "2": {"ppr": 99.0}})
    import utils.start_sit_context as ssc
    monkeypatch.setattr(ssc, "expected_plays_context",
                        lambda teams, team, opp, avg: {
                            "expected_team_plays": 65.0,
                            "league_average_plays": 63.0})
    monkeypatch.setattr(ssc, "role_confidence_from_trend", lambda ut: 0.8)
    import utils.fantasy_scoring as fs
    # Mirror the real weekly_projection_points signature (week map + pid):
    # the old stub took the single entry, which is how the batch's wrong
    # call site stayed hidden -- it raised TypeError on the real function
    # for every player and silently fell back to season PPG.
    def _stub_wpp(week_map, pid, scoring, pos=""):
        entry = (week_map or {}).get(str(pid))
        if not isinstance(entry, dict):
            return None
        return float(entry.get("ppr") or 0)
    monkeypatch.setattr(fs, "weekly_projection_points", _stub_wpp)
    monkeypatch.setattr(ssb, "_variant_week_points",
                        lambda season, scoring: ({"1": {"sum": 40.0, "n": 4,
                                                       "last4": [10.0, 10.0, 10.0, 10.0]}},
                                                {"1": [10.0, 10.0, 10.0, 10.0]}))
    monkeypatch.setattr(ssb, "derive_start_sit_inputs",
                        lambda season, scoring: {
                            "1": {"season_ppg": 10.0, "recent_ppg": 10.0,
                                  "last4_ppg": 12.0,
                                  "usage_delta": 2.5, "usage_season_avg": 18.0,
                                  "played_games": 4}})
    import utils.consistency as cons
    monkeypatch.setattr(cons, "blended_consistency_profile",
                        lambda cur, prior, pos="", **kw: {"bust_rate": 0.25})
    monkeypatch.setattr(ssb, "_load_oline_ratings",
                        lambda season: {"DET": {"run_block": 70.0}})


def test_build_writes_bundles_for_all_variants(tmp_path, monkeypatch):
    _patch_build_deps(monkeypatch, tmp_path)
    conns = []

    def _fake_get_conn(*a, **k):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            c = _FakeConn()
            conns.append(c)
            yield c
        return _cm()

    monkeypatch.setattr("dashboard_services.db.get_conn", _fake_get_conn)

    summary = ssb.build_start_score_bundles()
    assert summary["ok"], summary
    assert summary["players"] == 2
    assert summary["variants"] == 12
    assert summary["rows"] == 24

    writer = conns[-1]
    assert any("PRUNE" in s.upper() or "DELETE FROM start_score_bundle" in s
               for s in writer.statements)
    assert len(writer.written) == 24
    by_key = {(r[2], r[3]): json.loads(r[4]) for r in writer.written}
    ppr = by_key[("1", "ppr")]
    assert ppr["pos"] == "RB"
    assert ppr["team"] == "DET"
    assert ppr["opponent"] == "GB"
    assert ppr["on_bye"] is False
    assert ppr["proj_pts"] == 14.2
    assert ppr["season_ppg"] == 10.0
    assert ppr["recent_ppg"] == 10.0
    assert ppr["last4_ppg"] == 12.0
    assert ppr["bust_rate"] == 0.25
    assert ppr["usage_delta"] == 2.5
    assert ppr["usage_season_avg"] == 18.0
    assert ppr["played_games"] == 4
    assert ppr["implied_total"] == 24.5
    assert ppr["weather_kind"] == "wind"
    assert ppr["oline_index"] == 70.0
    assert ppr["expected_team_plays"] == 65.0
    assert ppr["role_confidence"] == 0.8
    # Batch-time injury is stored for reference only.
    assert ppr["injury_status"] == "Questionable"
    # Player 2 has no projection entry and no usage trend: still gets a bundle.
    w2 = by_key[("2", "ppr")]
    assert w2["proj_pts"] == 0.0
    assert w2["usage_delta"] is None


def test_build_zeroed_and_absent_players_stay_zero(tmp_path, monkeypatch):
    """Sleeper zeroes a doubtful/out player's week by dropping their stat
    line (ADP-only row, filtered out of the cache) or publishing an
    explicit 0. Both must bundle as proj_pts 0.0 -- never refilled from
    season PPG -- so they cannot outrank healthy players on Start/Sit."""
    _patch_build_deps(monkeypatch, tmp_path)
    import utils.utils as uu
    # Player 1: explicit 0.0 line this week. Player 2: absent entirely.
    monkeypatch.setattr(uu, "load_week_projection", lambda s, w: {
        "1": {"raw_stats": {}, "ppr": 0.0, "half_ppr": 0.0, "std": 0.0,
              "tep": 0.0, "6pt_ppr": 0.0, "6pt_half": 0.0, "6pt_tep": 0.0},
    })
    conns = []

    def _fake_get_conn(*a, **k):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            c = _FakeConn()
            conns.append(c)
            yield c
        return _cm()

    monkeypatch.setattr("dashboard_services.db.get_conn", _fake_get_conn)

    summary = ssb.build_start_score_bundles()
    assert summary["ok"], summary
    by_key = {(r[2], r[3]): json.loads(r[4]) for r in conns[-1].written}
    for variant in ssb.VARIANT_SCORING:
        assert by_key[("1", variant)]["proj_pts"] == 0.0
        assert by_key[("2", variant)]["proj_pts"] == 0.0
    # Season form is still carried as its own context field.
    assert by_key[("1", "ppr")]["season_ppg"] == 10.0


def test_build_never_raises_without_db(monkeypatch):
    monkeypatch.setattr("dashboard_services.api.get_nfl_state",
                        lambda: {"season": 2026, "week": 4})

    def _boom(*a, **k):
        raise RuntimeError("no db")

    monkeypatch.setattr("dashboard_services.db.get_conn", _boom)
    # init is best-effort; build must surface ok=False, not raise.
    summary = ssb.build_start_score_bundles()
    assert summary["ok"] is False


# ---------------------------------------------------------------------------
# Next-week build + two-week prune (2026-12-26)
# ---------------------------------------------------------------------------

class _ParamConn(_FakeConn):
    """_FakeConn that also records execute() params."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return super().execute(sql, params)


def _install_param_conns(monkeypatch):
    conns = []

    def _fake_get_conn(*a, **k):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            c = _ParamConn()
            conns.append(c)
            yield c
        return _cm()

    monkeypatch.setattr("dashboard_services.db.get_conn", _fake_get_conn)
    return conns


def test_build_also_builds_next_week_and_prune_keeps_both(
        tmp_path, monkeypatch):
    """State week 4 with a Week 5 schedule: one daily build writes
    bundles for BOTH weeks, and every prune keeps both (season, week)
    pairs -- the table holds current + next, nothing older."""
    _patch_build_deps(monkeypatch, tmp_path)
    conns = _install_param_conns(monkeypatch)

    summary = ssb.build_start_score_bundles()
    assert summary["ok"], summary
    assert summary["week"] == 4
    assert summary["next_week"] is not None
    assert summary["next_week"]["ok"], summary["next_week"]
    assert summary["next_week"]["week"] == 5

    written_weeks = {r[1] for c in conns for r in c.written}
    assert written_weeks == {4, 5}
    deletes = [(sql, params) for c in conns for (sql, params) in c.calls
               if "DELETE FROM start_score_bundle" in sql]
    assert deletes
    for sql, params in deletes:
        # Two kept pairs in the clause, both weeks in the params.
        assert sql.count("(season = %s AND week = %s)") == 2
        assert list(params) == [2026, 4, 2026, 5]


def test_build_skips_next_week_at_week_18(tmp_path, monkeypatch):
    """Week 18 is the last regular-season week: no Week 19 build, and
    the prune keeps only Week 18."""
    _patch_build_deps(monkeypatch, tmp_path)
    monkeypatch.setattr("dashboard_services.api.get_nfl_state",
                        lambda: {"season": 2026, "week": 18})
    conns = _install_param_conns(monkeypatch)

    summary = ssb.build_start_score_bundles()
    assert summary["ok"], summary
    assert summary["week"] == 18
    assert summary["next_week"] is None
    assert {r[1] for c in conns for r in c.written} == {18}


def test_build_skips_next_week_without_schedule(tmp_path, monkeypatch):
    """No games scheduled for week + 1 (e.g. the schedule file has not
    rolled over): only the current week is built."""
    _patch_build_deps(monkeypatch, tmp_path)
    import utils.utils as uu
    monkeypatch.setattr(uu, "load_week_sched", lambda s, w: (
        [{"home": "DET", "away": "GB", "gameDate": "2026-09-27"}]
        if w == 4 else []))
    conns = _install_param_conns(monkeypatch)

    summary = ssb.build_start_score_bundles()
    assert summary["ok"], summary
    assert summary["next_week"] is None
    assert {r[1] for c in conns for r in c.written} == {4}


# ---------------------------------------------------------------------------
# Bundle-existence probe
# ---------------------------------------------------------------------------

class _ProbeResult:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _ProbeConn:
    def __init__(self, row):
        self._row = row

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        return _ProbeResult(self._row)


def _install_probe_conn(monkeypatch, row):
    def _fake_get_conn(*a, **k):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            yield _ProbeConn(row)
        return _cm()

    monkeypatch.setattr("dashboard_services.db.get_conn", _fake_get_conn)


def test_bundles_exist_true_when_a_row_is_present(monkeypatch):
    _install_probe_conn(monkeypatch, {"x": 1})
    assert ssb.start_score_bundles_exist(2026, 17, "ppr") is True


def test_bundles_exist_false_when_no_rows(monkeypatch):
    _install_probe_conn(monkeypatch, None)
    assert ssb.start_score_bundles_exist(2026, 17, "ppr") is False


def test_bundles_exist_none_when_the_check_itself_fails(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("no db")

    monkeypatch.setattr("dashboard_services.db.get_conn", _boom)
    # Inconclusive is NOT "absent": callers must fall back to their
    # normal load path, not treat a dead DB as an empty table.
    assert ssb.start_score_bundles_exist(2026, 17, "ppr") is None
    assert ssb.start_score_bundles_exist(2026, 17, "") is None


# ---------------------------------------------------------------------------
# Read path
# ---------------------------------------------------------------------------

def test_load_bundles_parses_rows(monkeypatch):
    rows = [
        {"player_id": "1", "bundle": json.dumps({"proj_pts": 14.2})},
        {"player_id": "2", "bundle": {"proj_pts": 9.5}},
    ]
    conns = []

    def _fake_get_conn(*a, **k):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            c = _FakeConn(read_rows=rows)
            conns.append(c)
            yield c
        return _cm()

    monkeypatch.setattr("dashboard_services.db.get_conn", _fake_get_conn)
    out = ssb.load_start_score_bundles(2026, 4, "ppr", ["1", "2"])
    assert out == {"1": {"proj_pts": 14.2}, "2": {"proj_pts": 9.5}}


def test_load_bundles_empty_on_db_failure(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr("dashboard_services.db.get_conn", _boom)
    assert ssb.load_start_score_bundles(2026, 4, "ppr", ["1"]) == {}
    assert ssb.start_score_bundles_ready(2026, 4, "ppr", ["1"]) is False


def test_bundles_ready_counts(monkeypatch):
    conns = []

    def _fake_get_conn(count):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            c = _FakeConn(count=count)
            conns.append(c)
            yield c
        return _cm()

    monkeypatch.setattr("dashboard_services.db.get_conn", lambda *a, **k: _fake_get_conn(2))
    assert ssb.start_score_bundles_ready(2026, 4, "ppr", ["1", "2"]) is True
    monkeypatch.setattr("dashboard_services.db.get_conn", lambda *a, **k: _fake_get_conn(1))
    assert ssb.start_score_bundles_ready(2026, 4, "ppr", ["1", "2"]) is False


# ---------------------------------------------------------------------------
# Equivalence: bundle inputs score identically to live-gathered inputs
# ---------------------------------------------------------------------------

def test_bundle_score_matches_live_score():
    """The request path must produce the same score from bundle inputs as the
    old live path did from the same values (same pure function, same args)."""
    live_inputs = dict(
        proj_pts=14.2, on_bye=False, recent_ppg=11.0, season_ppg=10.5,
        usage_delta=2.5, usage_season_avg=18.0, injury_status="Questionable",
        implied_total=24.5, bust_rate=0.25, weather_kind="wind",
        position="RB", oline_index=70.0,
        expected_team_plays=65.0, league_average_plays=63.0,
        role_confidence=0.8,
    )
    bundle = {
        "proj_pts": 14.2, "recent_ppg": 11.0, "season_ppg": 10.5,
        "usage_delta": 2.5, "usage_season_avg": 18.0,
        "implied_total": 24.5, "bust_rate": 0.25, "weather_kind": "wind",
        "oline_index": 70.0, "expected_team_plays": 65.0,
        "league_average_plays": 63.0, "role_confidence": 0.8,
        # Batch-time injury is ignored: the request overlays the live status.
        "injury_status": "",
    }
    live_score, live_factors, live_dem = compute_start_score(**live_inputs)
    bundle_score, bundle_factors, bundle_dem = compute_start_score(
        bundle["proj_pts"], on_bye=False,
        recent_ppg=bundle["recent_ppg"], season_ppg=bundle["season_ppg"],
        usage_delta=bundle["usage_delta"],
        usage_season_avg=bundle["usage_season_avg"],
        injury_status=live_inputs["injury_status"],  # live overlay
        implied_total=bundle["implied_total"], bust_rate=bundle["bust_rate"],
        weather_kind=bundle["weather_kind"], position="RB",
        oline_index=bundle["oline_index"],
        expected_team_plays=bundle["expected_team_plays"],
        league_average_plays=bundle["league_average_plays"],
        role_confidence=bundle["role_confidence"],
    )
    assert bundle_score == live_score
    assert bundle_factors == live_factors
    assert bundle_dem == live_dem


def test_live_injury_overlay_beats_batch_status():
    """The request still overlays the live status: a Q tag reported after
    the batch ran must surface as the row's tag. Since the 2026-10 rework
    the Q tag is display-only, so the score itself no longer moves."""
    kwargs = dict(proj_pts=14.2, recent_ppg=11.0, season_ppg=10.5,
                  position="RB")
    healthy, _, _ = compute_start_score(injury_status=None, **kwargs)
    # Batch saw him healthy (injury_status=""), live map now says Q.
    live_q, _, dem = compute_start_score(injury_status="Questionable", **kwargs)
    assert dem == "questionable"
    assert live_q == healthy
