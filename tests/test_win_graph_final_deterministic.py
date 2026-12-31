"""Final-game win odds (Kaedon, 2026-12-31, refined same day).

Three rules, all regression-pinned here:

1. A FINAL matchup's collapsed head renders NO .m-win-bar at all --
   only the Win % Graph toggle affordance (label + chevron). Live and
   pregame matchups keep the bar exactly as before.
2. Deterministic odds override the model in the shared math
   (compute_win_prob) and in the graph series sweep: a team whose
   score is final (every starter final / no remaining projection) and
   that has already been outscored on banked points is 0% to win
   (opponent 100%) from the moment that state is true, even while the
   opponent still has players left to play.
3. A final-and-AHEAD team whose opponent still has players left is
   NOT snapped: fantasy scoring is unbounded, so that state stays
   model-priced. Both-final ends exactly 1.0 / 0.0, tie 0.5.

Play payloads are shaped exactly like the ScoreZone store rows the
existing win-graph suite uses (see tests/test_win_prob_graph.py), and
the series runs through the real compute_win_prob.
"""
from __future__ import annotations

import datetime

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

from zoneinfo import ZoneInfo

from dashboard_services import matchups as mmod
from dashboard_services import win_prob_graph as wpg

_ET = ZoneInfo("America/New_York")

SCORING = {
    "pass_yd": 0.04, "pass_td": 4, "pass_int": -2,
    "rush_yd": 0.1, "rush_td": 6,
    "rec": 1, "rec_yd": 0.1, "rec_td": 6,
}


def _ts(day: int, hour: int, minute: int) -> float:
    return datetime.datetime(2026, 9, day, hour, minute, tzinfo=_ET).timestamp()


def _starter(pid, name, pos, nfl):
    return {"pid": pid, "name": name, "pos": pos, "nfl": nfl}


LEFT = [
    _starter("LQB", "Left QB", "QB", "KC"),
    _starter("LRB", "Left RB", "RB", "KC"),
    _starter("LWR", "Left WR", "WR", "KC"),
    _starter("LTE", "Left TE", "TE", "KC"),
]
RIGHT = [
    _starter("RQB", "Right QB", "QB", "BUF"),
    _starter("RRB", "Right RB", "RB", "BUF"),
    _starter("RWR", "Right WR", "WR", "DAL"),
    _starter("RTE", "Right TE", "TE", "DAL"),
]
PROJ = {p["pid"]: v for p, v in zip(LEFT + RIGHT, [20, 15, 14, 10, 20, 15, 14, 10])}

_G1 = "20260927_KC@BUF"   # Sun 1 PM: all of Left, half of Right
_G2 = "20260927_DAL@NYG"  # Sun 4 PM: the rest of Right


def _play(play_id, seq, game_id, ts, quarter, clock, pid, name, team,
          stat_line, is_td=False):
    return {
        "play_id": play_id, "seq": seq, "game_id": game_id,
        "quarter": quarter, "clock": clock, "down": "1", "distance": "10",
        "yard_line": "BUF 25", "play_text": "play", "pid": pid, "name": name,
        "team": team, "stat_line": stat_line, "is_td": is_td,
        "_observed_ts": ts,
    }


def _series(plays, **kw):
    return wpg.build_series(
        left_starters=LEFT, right_starters=RIGHT, proj_map=PROJ,
        scoring_settings=SCORING, plays=plays, **kw,
    )


def _team(rows):
    return {"starters": rows}


def _p(pid, pos, pts):
    return {"pid": pid, "pos": pos, "pts": pts}


# ── shared math: compute_win_prob ─────────────────────────────────────────

def test_compute_final_and_trailing_is_zero_even_with_opponent_pending():
    # Left: every starter final, 50.0 banked. Right: 60.0 already
    # banked plus a not-started starter with a full projection left.
    left = _team([_p("a", "QB", 30.0), _p("b", "RB", 20.0)])
    right = _team([_p("c", "QB", 60.0), _p("d", "WR", 0.0)])
    status = {"a": mmod.STATUS_FINAL, "b": mmod.STATUS_FINAL,
              "c": mmod.STATUS_FINAL, "d": mmod.STATUS_NOT_STARTED}
    prob = mmod.compute_win_prob(left, right, status, {"d": 25.0})
    assert prob == 0.0


def test_compute_final_and_trailing_mirror_is_one():
    left = _team([_p("a", "QB", 60.0), _p("b", "WR", 0.0)])
    right = _team([_p("c", "QB", 30.0), _p("d", "RB", 20.0)])
    status = {"a": mmod.STATUS_FINAL, "b": mmod.STATUS_NOT_STARTED,
              "c": mmod.STATUS_FINAL, "d": mmod.STATUS_FINAL}
    prob = mmod.compute_win_prob(left, right, status, {"b": 25.0})
    assert prob == 1.0


def test_compute_final_and_ahead_vs_pending_stays_model():
    # Left final at 100, right banked 50 with a live projection left:
    # NOT decided (the pending side can still score), so the model --
    # with its clamp -- answers, never a snap to 1.0.
    left = _team([_p("a", "QB", 60.0), _p("b", "RB", 40.0)])
    right = _team([_p("c", "QB", 50.0), _p("d", "WR", 0.0)])
    status = {"a": mmod.STATUS_FINAL, "b": mmod.STATUS_FINAL,
              "c": mmod.STATUS_FINAL, "d": mmod.STATUS_NOT_STARTED}
    prob = mmod.compute_win_prob(left, right, status, {"d": 25.0})
    assert prob is not None and 0.5 < prob < 1.0


def test_compute_both_final_exact_and_tie():
    left = _team([_p("a", "QB", 60.0)])
    right = _team([_p("c", "QB", 50.0)])
    status = {"a": mmod.STATUS_FINAL, "c": mmod.STATUS_FINAL}
    assert mmod.compute_win_prob(left, right, status, {}) == 1.0
    assert mmod.compute_win_prob(right, left, status, {}) == 0.0
    tied = _team([_p("c", "QB", 60.0)])
    assert mmod.compute_win_prob(left, tied, status, {}) == 0.5


# ── graph series: pin from the decided moment on ──────────────────────────

def _left_final_trailing_plays():
    return [
        # Left banks almost nothing in the 1 PM game.
        _play("l1", 1, _G1, _ts(27, 13, 5), "1", "12:00", "LQB", "Left QB",
              "KC", {"pass_yds": 10, "pass_cmp": 1, "pass_att": 1}),
        # Right's QB (same game) blows past Left's total.
        _play("r1", 2, _G1, _ts(27, 13, 20), "1", "6:00", "RQB", "Right QB",
              "BUF", {"pass_yds": 100, "pass_td": 1}, is_td=True),
        _play("r2", 3, _G1, _ts(27, 14, 5), "2", "9:00", "RQB", "Right QB",
              "BUF", {"pass_yds": 100, "pass_td": 1}, is_td=True),
        # Left's last play of the game: Left is final from here.
        _play("l2", 4, _G1, _ts(27, 15, 50), "4", "0:30", "LRB", "Left RB",
              "KC", {"rush_yds": 5, "carries": 1}),
        # Right's 4 PM players keep scoring afterwards.
        _play("r3", 5, _G2, _ts(27, 16, 40), "1", "10:00", "RWR", "Right WR",
              "DAL", {"rec": 1, "rec_yds": 40, "rec_td": 1}, is_td=True),
        _play("r4", 6, _G2, _ts(27, 18, 10), "3", "5:00", "RTE", "Right TE",
              "DAL", {"rec": 1, "rec_yds": 12}),
    ]


def test_series_pins_to_zero_once_left_final_and_trailing():
    out = _series(_left_final_trailing_plays())
    assert out is not None
    probs = [p["left_prob"] for p in out["points"]]
    # Pregame and the undecided early points are model-priced.
    assert probs[0] > 0.0
    first_zero = probs.index(0.0)
    # The pin lands no later than Left's last 1 PM play (series point
    # index 4: pregame + 4 game-1 plays) ...
    assert first_zero <= 4
    # ... and every point from there on stays exactly 0.0, including
    # the 4 PM points and the end of the series.
    assert all(p == 0.0 for p in probs[first_zero:])
    assert probs[-1] == 0.0


def test_series_final_ends_exactly_one_and_terminal_flat():
    plays = [
        _play("l1", 1, _G1, _ts(27, 13, 5), "1", "12:00", "LQB", "Left QB",
              "KC", {"pass_yds": 100, "pass_td": 1}, is_td=True),
        _play("l2", 2, _G1, _ts(27, 14, 5), "2", "9:00", "LQB", "Left QB",
              "KC", {"pass_yds": 100, "pass_td": 1}, is_td=True),
        _play("r1", 3, _G1, _ts(27, 15, 50), "4", "0:30", "RQB", "Right QB",
              "BUF", {"pass_yds": 10, "pass_cmp": 1, "pass_att": 1}),
        _play("r2", 4, _G2, _ts(27, 16, 40), "1", "10:00", "RWR", "Right WR",
              "DAL", {"rec": 1, "rec_yds": 9}),
    ]
    out = _series(plays, is_final=True)
    assert out is not None
    assert out["points"][-1]["left_prob"] == 1.0
    assert out["points"][-2]["left_prob"] == 1.0


def test_series_final_tie_ends_half():
    plays = [
        _play("l1", 1, _G1, _ts(27, 13, 5), "1", "12:00", "LQB", "Left QB",
              "KC", {"pass_yds": 10, "pass_cmp": 1, "pass_att": 1}),
        _play("r1", 2, _G1, _ts(27, 15, 50), "4", "0:30", "RQB", "Right QB",
              "BUF", {"pass_yds": 10, "pass_cmp": 1, "pass_att": 1}),
    ]
    out = _series(plays, is_final=True)
    assert out is not None
    assert out["points"][-1]["left_prob"] == 0.5


def test_series_final_ahead_vs_pending_not_snapped_mid_slate():
    # Left's whole team is in the 1 PM game and banks a big lead;
    # Right's 4 PM players have not played yet at that point. Left is
    # final and ahead -- NOT decided -- so the point right after the
    # 1 PM game ends must stay model-priced (< 1.0).
    plays = [
        _play("l1", 1, _G1, _ts(27, 13, 5), "1", "12:00", "LQB", "Left QB",
              "KC", {"pass_yds": 100, "pass_td": 1}, is_td=True),
        _play("l2", 2, _G1, _ts(27, 14, 30), "3", "8:00", "LQB", "Left QB",
              "KC", {"pass_yds": 100, "pass_td": 1}, is_td=True),
        _play("r1", 3, _G1, _ts(27, 15, 50), "4", "0:30", "RQB", "Right QB",
              "BUF", {"pass_yds": 10, "pass_cmp": 1, "pass_att": 1}),
        _play("r2", 4, _G2, _ts(27, 16, 40), "1", "10:00", "RWR", "Right WR",
              "DAL", {"rec": 1, "rec_yds": 9}),
    ]
    out = _series(plays)
    assert out is not None
    mid = [p for p in out["points"] if p["ts"] == _ts(27, 15, 50)]
    # Model-priced (here below 0.5, because Right's pending mean is
    # large) -- crucially NOT snapped to 1.0 by the deterministic rule.
    assert mid and 0.0 < mid[0]["left_prob"] < 1.0


# ── slide head: final = toggle only, no bar ───────────────────────────────

def _slide(monkeypatch, week, proj_week, statuses=None, **kw):
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda season, w: {})
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_: {})
    monkeypatch.setattr(mmod, "simulate_matchup_line", lambda *a, **k: None)

    def team(name, rid, total):
        return {"name": name, "roster_id": rid,
                "starters": [{"pid": rid + "q", "name": name + " QB",
                              "pos": "QB", "nfl": "BUF", "pts": total}],
                "bench": [], "pts_total": total, "proj_total": 110.0}

    matchup = {"left": team("Left", "1", 120.0),
               "right": team("Right", "2", 100.0)}
    return mmod.render_matchup_slide(
        "2026", matchup, week, proj_week, statuses or {}, {}, {}, {}, {},
        **kw)


def test_final_slide_head_has_no_win_bar_but_keeps_graph_toggle(monkeypatch):
    html = _slide(monkeypatch, 4, 4, league_id="L1", platform="sleeper")
    assert "m-wpg--final" in html
    assert "m-wpg-toggle" in html
    assert "Win % Graph" in html
    assert "m-win-bar" not in html
    assert "m-wp-pct" not in html
    assert "m-wp-track" not in html
    # Approved mock v3 placement: the toggle rides the team-names row
    # (inside .m-espn-teams, in the centre slot between the two team
    # blocks), NOT in the win-bar position above that row.
    teams_at = html.index("m-espn-teams")
    toggle_at = html.index("m-wpg-toggle")
    assert toggle_at > teams_at
    assert html.index("m-wpg--final") < teams_at


def test_live_week_all_final_slide_also_drops_the_bar(monkeypatch):
    # The live week whose games just ended (week not yet rolled):
    # every starter final -> final treatment, toggle only.
    html = _slide(monkeypatch, 5, 4,
                  statuses={"1q": "final", "2q": "final"},
                  league_id="L1", platform="sleeper")
    assert "m-wpg-toggle" in html
    assert "m-win-bar" not in html


def test_closed_bar_percentages_visible_and_hide_when_graph_open():
    # Steer 2 (Kaedon, 2026-12-31): every bar that still renders --
    # live / decided-early games, Weekly Hub included -- shows both
    # percentages in the closed state at the bar row's ends; when the
    # graph opens, the in-graph legend takes over and the bar labels
    # hide. Final games have no bar at all (above), so no exception.
    import os
    css = open(os.path.join(os.path.dirname(__file__), "..", "static",
                            "dashboard.css"), encoding="utf-8").read()
    assert ".weekly-hub .m-head .m-win-bar .m-wp-pct { display: none; }" not in css
    assert ".m-wpg.is-open .m-win-bar .m-wp-pct" in css
    block = css[css.index(".m-wpg.is-open .m-win-bar .m-wp-pct"):]
    assert "visibility: hidden;" in block[:200]


def test_live_slide_keeps_bar_while_games_in_progress(monkeypatch):
    html = _slide(monkeypatch, 5, 4,
                  statuses={"1q": "in_progress", "2q": "in_progress"},
                  league_id="L1", platform="sleeper")
    assert "m-win-bar" in html
    assert "m-wpg-toggle" not in html
