"""Win probability vs a mid-game ruled-out starter (Kaedon, 2026-12-20).

A starter injured mid-game and marked Out will not play again, so his
remaining projection must go to zero the moment the designation lands:
the analytic model (compute_win_prob), the Lineup Lab sim
(simulate_matchup_line) and the shared live totals (team_live_totals)
all bank his points and carry no remaining slice. Questionable /
Doubtful change nothing, and final handling is unchanged. A pregame
Out starter is zeroed too when his proj_map entry still carries a
real projection (the feed does not always price him at ~0).

Injury maps here use the REAL Sleeper players-feed shape
({pid: "Out" / "Questionable" / ...}, title-case values straight off
``injury_status``), the same map app._live_injury_status_map returns.

The graph tests use play payloads shaped exactly like
utils.scorezone_store rows (as in tests/test_win_prob_graph.py) plus
sunday_drama injury marks ({pid, ts} first-observation epochs).
"""
from __future__ import annotations

import datetime

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("numpy")

from zoneinfo import ZoneInfo

_ET = ZoneInfo("America/New_York")


def _m():
    from dashboard_services import matchups
    return matchups


def _team(prefix, pts=10.0, proj=20.0):
    return {"starters": [
        {"pid": f"{prefix}{i}", "pos": pos, "nfl": "KC", "pts": pts}
        for i, pos in enumerate(["QB", "RB", "WR", "TE"])
    ]}


PROJ = {f"{s}{i}": 20.0 for s in ("L", "R") for i in range(4)}
STATUSES = {f"{s}{i}": "in_progress" for s in ("L", "R") for i in range(4)}


def _prob(injury=None, statuses=None, proj=None):
    m = _m()
    return m.compute_win_prob(
        _team("L"), _team("R"), statuses or STATUSES, proj or PROJ,
        frac_lookup=lambda p: 0.5, injury_by_pid=injury,
    )


# ── analytic model ──────────────────────────────────────────────────────────

def test_out_starter_remaining_zeroed_and_prob_drops():
    base = _prob()
    out = _prob(injury={"L0": "Out"})
    assert base == pytest.approx(0.5, abs=0.02)
    # L0's remaining slice (~10 pts at frac 0.5 on a 20 proj) is gone.
    assert out < base - 0.05


def test_out_on_right_raises_left_prob():
    base = _prob()
    out = _prob(injury={"R1": "Out"})
    assert out > base + 0.05


def test_questionable_and_doubtful_do_not_zero():
    base = _prob()
    assert _prob(injury={"L0": "Questionable"}) == pytest.approx(base)
    assert _prob(injury={"L0": "Doubtful"}) == pytest.approx(base)
    assert _prob(injury={"L0": "IR"}) == pytest.approx(base)


def test_pregame_out_with_real_projection_is_zeroed():
    # A pregame Out starter whose proj_map entry still carries his
    # full projection (20.0 here) must be zeroed by the designation:
    # the old code left not-yet-started players in the pending branch
    # on the assumption the feed projection already priced an Out
    # starter at ~0, and with a non-zero projection that assumption
    # priced him at the full 20.0 (base prob came back unchanged).
    statuses = {pid: "not_started" for pid in STATUSES}
    base = _prob(statuses=statuses)
    out = _prob(injury={"L0": "Out"}, statuses=statuses)
    assert base == pytest.approx(0.5, abs=0.02)
    assert out < base - 0.05
    # Questionable pregame still changes nothing.
    assert _prob(injury={"L0": "Questionable"}, statuses=statuses) == (
        pytest.approx(base))


def test_pregame_out_sim_zeroes_like_analytic(monkeypatch):
    _stub_profiles(monkeypatch)
    m = _m()
    statuses = {pid: "not_started" for pid in STATUSES}
    base = m.simulate_matchup_line(
        _team("L", pts=0.0), _team("R", pts=0.0), statuses, PROJ,
        season=2026, week=3)
    out = m.simulate_matchup_line(
        _team("L", pts=0.0), _team("R", pts=0.0), statuses, PROJ,
        season=2026, week=3, injury_by_pid={"L0": "Out"})
    assert base is not None and out is not None
    assert out["win_prob"] < base["win_prob"] - 0.03
    assert out["total"] < base["total"]


def test_team_live_totals_zeroes_pregame_out_starter():
    m = _m()
    team = _team("L", pts=0.0)
    statuses = {pid: "not_started" for pid in STATUSES}
    _, base = m.team_live_totals(team, statuses, PROJ)
    _, out_total = m.team_live_totals(
        team, statuses, PROJ, injury_by_pid={"L0": "Out"})
    # L0's full 20.0 projection is gone; the other starters are
    # untouched, so the header total agrees with the win-prob paths.
    assert base == pytest.approx(80.0)
    assert out_total == pytest.approx(60.0)
    _, q_total = m.team_live_totals(
        team, statuses, PROJ, injury_by_pid={"L0": "Questionable"})
    assert q_total == pytest.approx(base)


def test_final_out_handling_unchanged():
    statuses = {pid: "final" for pid in STATUSES}
    assert _prob(statuses=statuses) == pytest.approx(
        _prob(injury={"L0": "Out"}, statuses=statuses))


def test_is_ruled_out_real_feed_values():
    m = _m()
    assert m.is_ruled_out({"1": "Out"}, "1")
    assert m.is_ruled_out({"1": "OUT"}, 1)
    assert not m.is_ruled_out({"1": "Questionable"}, "1")
    assert not m.is_ruled_out({"1": "Doubtful"}, "1")
    assert not m.is_ruled_out({}, "1")
    assert not m.is_ruled_out(None, "1")


# ── shared live totals ──────────────────────────────────────────────────────

def test_team_live_totals_zero_remaining_for_out_starter():
    m = _m()
    team = _team("L")
    _, base = m.team_live_totals(
        team, STATUSES, PROJ, frac_lookup=lambda p: 0.5)
    _, out_total = m.team_live_totals(
        team, STATUSES, PROJ, frac_lookup=lambda p: 0.5,
        injury_by_pid={"L0": "Out"})
    # L0 banks only his 10 actual; every other starter is untouched.
    assert out_total == pytest.approx(base - 10.0)
    _, q_total = m.team_live_totals(
        team, STATUSES, PROJ, frac_lookup=lambda p: 0.5,
        injury_by_pid={"L0": "Questionable"})
    assert q_total == pytest.approx(base)


# ── Lineup Lab sim parity ───────────────────────────────────────────────────

def _stub_profiles(monkeypatch):
    import data_building.player_distributions as pd

    def fake_build(requests, season, week, ctx=None):
        out = {}
        for req in requests:
            mean = float(req.get("mean") or 0.0)
            out[str(req.get("player_id"))] = {
                "player_id": str(req.get("player_id")),
                "pos": req.get("pos") or "",
                "mean": mean,
                "std": 2.0 + 0.35 * mean,
                "skew_alpha": 2.0,
                "dud_risk": 0.05,
            }
        return out

    monkeypatch.setattr(pd, "build_profiles", fake_build)
    monkeypatch.setattr(pd, "correlation_pairs", lambda pids, season: {})


def test_sim_line_zeroes_out_starter_like_analytic(monkeypatch):
    _stub_profiles(monkeypatch)
    m = _m()
    base = m.simulate_matchup_line(
        _team("L"), _team("R"), STATUSES, PROJ, season=2026, week=3,
        frac_lookup=lambda p: 0.5)
    out = m.simulate_matchup_line(
        _team("L"), _team("R"), STATUSES, PROJ, season=2026, week=3,
        frac_lookup=lambda p: 0.5, injury_by_pid={"L0": "Out"})
    assert base is not None and out is not None
    assert out["win_prob"] < base["win_prob"] - 0.03
    assert out["total"] < base["total"]


# ── Win % graph: injury-out key moment ──────────────────────────────────────

SCORING = {
    "pass_yd": 0.04, "pass_td": 4, "pass_int": -2,
    "rush_yd": 0.1, "rush_td": 6,
    "rec": 1, "rec_yd": 0.1, "rec_td": 6,
}


def _ts(day, hour, minute):
    return datetime.datetime(2026, 9, day, hour, minute, tzinfo=_ET).timestamp()


def _starter(pid, name, pos, nfl):
    return {"pid": pid, "name": name, "pos": pos, "nfl": nfl}


G_LEFT = [
    _starter("LQB", "Left QB", "QB", "KC"),
    _starter("LRB", "Left RB", "RB", "KC"),
    _starter("LWR", "Left WR", "WR", "KC"),
    _starter("LTE", "Left TE", "TE", "KC"),
]
G_RIGHT = [
    _starter("RQB", "Right QB", "QB", "BUF"),
    _starter("RRB", "Right RB", "RB", "BUF"),
    _starter("RWR", "Right WR", "WR", "BUF"),
    _starter("RTE", "Right TE", "TE", "BUF"),
]
G_PROJ = {p["pid"]: v for p, v in zip(G_LEFT + G_RIGHT,
                                      [20, 15, 14, 10, 20, 15, 14, 10])}
_GAME = "20260927_KC@BUF"  # Sunday 2026-09-27, 1 PM window


def _play(play_id, seq, ts, quarter, clock, pid, name, team, stat_line,
          is_td=False):
    return {
        "play_id": play_id, "seq": seq, "game_id": _GAME,
        "quarter": quarter, "clock": clock, "down": "1", "distance": "10",
        "yard_line": "BUF 25", "play_text": "play", "pid": pid,
        "name": name, "team": team, "stat_line": stat_line,
        "is_td": is_td, "_observed_ts": ts,
    }


def _plays():
    return [
        _play("a", 1, _ts(27, 13, 5), "1", "12:00", "LQB", "Left QB", "KC",
              {"pass_yds": 40, "pass_cmp": 3, "pass_att": 4}),
        _play("b", 2, _ts(27, 13, 20), "1", "8:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 30, "pass_cmp": 2, "pass_att": 3}),
        _play("c", 3, _ts(27, 13, 45), "2", "10:00", "LRB", "Left RB", "KC",
              {"carries": 4, "rush_yds": 18}),
        _play("d", 4, _ts(27, 14, 10), "2", "4:00", "RRB", "Right RB", "BUF",
              {"carries": 3, "rush_yds": 12}),
        _play("e", 5, _ts(27, 14, 40), "3", "9:00", "LQB", "Left QB", "KC",
              {"pass_yds": 25, "pass_cmp": 2, "pass_att": 2}),
        _play("f", 6, _ts(27, 15, 5), "3", "3:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 20, "pass_cmp": 1, "pass_att": 2}),
        _play("g", 7, _ts(27, 15, 50), "4", "0:30", "RRB", "Right RB", "BUF",
              {"carries": 1, "rush_yds": 3}),
    ]


def _series(plays, **kw):
    from dashboard_services import win_prob_graph as wpg
    return wpg.build_series(
        left_starters=G_LEFT, right_starters=G_RIGHT, proj_map=G_PROJ,
        scoring_settings=SCORING, plays=plays, **kw)


def test_graph_injury_out_key_moment_at_five_percent_swing():
    # LWR (proj 14, nothing banked) is first observed Out midway
    # through Q2: his whole remaining slice vanishes at that step.
    out = _series(_plays(), injury_events=[
        {"pid": "LWR", "ts": _ts(27, 13, 55)}])
    assert out is not None
    keys = [p for p in out["points"] if p.get("key")]
    injury_keys = [p for p in keys if p["key"].get("kind") == "injury_out"]
    assert len(injury_keys) == 1
    pt = injury_keys[0]
    assert pt["key"]["name"] == "Left WR"
    assert pt["key"]["text"] == "Ruled Out"
    assert pt["key"]["pts"] == 0.0
    # The swing hurts left, so the benefiting side is right.
    assert pt["key"]["side"] == "right"
    assert pt["ts"] == pytest.approx(_ts(27, 13, 55))
    idx = out["points"].index(pt)
    assert pt["left_prob"] < out["points"][idx - 1]["left_prob"] - 0.05


def test_graph_final_rebuild_retains_injury_key_moment():
    # Persistence contract: the mark was recorded live (durable
    # store), so the COMPLETED-week rebuild (is_final, no live
    # clipping) still places the injury step and its key moment.
    # Nothing is reconstructed -- no mark would mean no step.
    out = _series(_plays(), is_final=True, injury_events=[
        {"pid": "LWR", "ts": _ts(27, 13, 55)}])
    assert out is not None and out["live"] is False
    injury_keys = [
        p for p in out["points"]
        if p.get("key") and p["key"].get("kind") == "injury_out"
    ]
    assert len(injury_keys) == 1
    assert injury_keys[0]["key"]["text"] == "Ruled Out"


def test_graph_injury_out_below_threshold_is_not_key():
    # LTE ruled out in the final minute: once the Q4 0:30 play is
    # processed the sweep's clock fraction is ~0.01, so his remaining
    # slice is worth almost nothing and zeroing it swings under 5%:
    # the step is in the sweep but no key moment is marked.
    plays = _plays() + [
        _play("h", 8, _ts(27, 15, 55), "4", "0:10", "RQB", "Right QB", "BUF",
              {"pass_yds": 5, "pass_cmp": 1, "pass_att": 1}),
    ]
    out = _series(plays, injury_events=[
        {"pid": "LTE", "ts": _ts(27, 15, 54)}])
    assert out is not None
    assert not [
        p for p in out["points"]
        if p.get("key") and p["key"].get("kind") == "injury_out"
    ]


def test_graph_no_mark_no_injury_step():
    plain = _series(_plays())
    marked = _series(_plays(), injury_events=[
        {"pid": "ZZZ", "ts": _ts(27, 13, 55)}])  # not a starter
    assert plain is not None and marked is not None
    assert len(marked["points"]) == len(plain["points"])
    assert marked["points"][-1]["left_prob"] == pytest.approx(
        plain["points"][-1]["left_prob"])


# ── sunday_drama injury marks store ─────────────────────────────────────────

class _MarksFakeConn:
    """List-backed stand-in for the marks table only."""

    def __init__(self):
        self.rows = []

    def execute(self, sql, params=None):
        flat = " ".join(str(sql).split())
        upper = flat.upper()

        class _Res:
            def __init__(self, rows):
                self._rows = rows

            def fetchall(self):
                return self._rows

        if "CREATE TABLE" in upper or "CREATE UNIQUE INDEX" in upper or "CREATE INDEX" in upper:
            return _Res([])
        if "INSERT INTO MATCHUP_INJURY_MARKS" in upper:
            (league_id, season, week, key, pid, side, name, ts) = params
            self.rows.append({
                "league_id": league_id, "season": season, "week": week,
                "matchup_key": key, "pid": pid, "side": side,
                "player_name": name, "observed_at": ts,
            })
            return _Res([])
        if upper.startswith("SELECT PID FROM"):
            league_id, season, week, key = params
            return _Res([
                {"pid": r["pid"]} for r in self.rows
                if r["league_id"] == league_id and r["season"] == season
                and r["week"] == week and r["matchup_key"] == key
            ])
        if upper.startswith("SELECT PID, SIDE"):
            league_id, season, week, key = params
            return _Res([
                {"pid": r["pid"], "side": r["side"],
                 "player_name": r["player_name"],
                 "observed_at": r["observed_at"]}
                for r in self.rows
                if r["league_id"] == league_id and r["season"] == season
                and r["week"] == week and r["matchup_key"] == key
            ])
        raise AssertionError(f"unexpected SQL: {flat[:80]}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_injury_marks_first_observation_only(monkeypatch):
    from dashboard_services import sunday_drama as drama
    conn = _MarksFakeConn()
    drama.reset_injury_marks_cache()
    monkeypatch.setattr(drama, "_get_conn", lambda: conn)
    kw = dict(league_id="L1", season="2026", week=15, matchup_key="mid:7")
    mark = [{"pid": "42", "side": "left", "name": "Some Back"}]
    assert drama.record_injury_marks(marks=mark, **kw) == 1
    # A later poll seeing the same player Out writes nothing new.
    assert drama.record_injury_marks(marks=mark, **kw) == 0
    got = drama.get_injury_marks(**kw)
    assert len(got) == 1
    assert got[0]["pid"] == "42" and got[0]["side"] == "left"
    assert got[0]["name"] == "Some Back"
    assert got[0]["ts"] is not None and got[0]["ts"] > 0
