"""Win % graph: rebuild math, key-play selection, window bucketing, gate.

The play payloads here are shaped exactly like the rows
``utils.scorezone.extract_pbp_plays`` emits and ``scorezone_store``
persists (play_id / seq / game_id / quarter / clock / play_text / pid /
name / team / stat_line / is_td, plus the store's ``_observed_ts``), the
same shape tests/test_scorezone_store.py fixtures use. Scoring runs
through the real ``week_stats_line_points`` and the real
``compute_win_prob``: nothing about the model is faked.
"""
from __future__ import annotations

import datetime

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

from zoneinfo import ZoneInfo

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
    _starter("RWR", "Right WR", "WR", "BUF"),
    _starter("RTE", "Right TE", "TE", "BUF"),
]
PROJ = {p["pid"]: v for p, v in zip(LEFT + RIGHT, [20, 15, 14, 10, 20, 15, 14, 10])}

_GAME = "20260927_KC@BUF"  # Sunday 2026-09-27, 1 PM window


def _play(play_id, seq, ts, quarter, clock, pid, name, team, stat_line,
          text="play", is_td=False):
    return {
        "play_id": play_id, "seq": seq, "game_id": _GAME,
        "quarter": quarter, "clock": clock, "down": "1", "distance": "10",
        "yard_line": "BUF 25", "play_text": text, "pid": pid, "name": name,
        "team": team, "stat_line": stat_line, "is_td": is_td,
        "_observed_ts": ts,
    }


def _series(plays, **kw):
    return wpg.build_series(
        left_starters=LEFT, right_starters=RIGHT, proj_map=PROJ,
        scoring_settings=SCORING, plays=plays, **kw,
    )


# ── window bucketing ────────────────────────────────────────────────────────

def test_window_buckets_follow_kickoff_slots():
    assert wpg.window_for_ts(_ts(24, 20, 15)) == 1   # Thu night
    assert wpg.window_for_ts(_ts(27, 13, 5)) == 2    # Sun 1 PM
    assert wpg.window_for_ts(_ts(27, 16, 30)) == 3   # Sun 4 PM
    assert wpg.window_for_ts(_ts(27, 20, 20)) == 4   # Sun night
    assert wpg.window_for_ts(_ts(28, 20, 15)) == 5   # Mon night


def test_window_buckets_reject_off_slate_days():
    assert wpg.window_for_ts(_ts(30, 12, 0)) is None  # Wednesday
    assert wpg.window_for_ts(_ts(29, 12, 0)) is None  # Tuesday
    assert wpg.window_for_ts(None) is None
    assert wpg.window_for_ts("junk") is None


def test_game_window_comes_from_first_play_not_wall_clock():
    # A 1 PM game whose last play is observed at 4:20 PM stays in the
    # Sun 1 PM window: windows are game slots, not clock slices.
    plays = [
        _play("a", 1, _ts(27, 13, 2), "1", "13:00", "LQB", "Left QB", "KC",
              {"pass_yds": 5, "pass_cmp": 1, "pass_att": 1}),
        _play("b", 2, _ts(27, 16, 20), "4", "0:05", "LQB", "Left QB", "KC",
              {"pass_yds": 5, "pass_cmp": 1, "pass_att": 1}),
    ]
    out = _series(plays)
    assert out is not None
    assert all(p["window"] == 2 for p in out["points"][1:])


# ── game clock fractions ────────────────────────────────────────────────────

def test_game_frac_remaining():
    assert wpg.game_frac_remaining("1", "15:00") == pytest.approx(1.0)
    assert wpg.game_frac_remaining("1", "10:47") == pytest.approx((2700 + 647) / 3600)
    assert wpg.game_frac_remaining("4", "0:32") == pytest.approx(32 / 3600)
    assert wpg.game_frac_remaining("5", "10:00") == 0.0   # overtime
    assert wpg.game_frac_remaining("", "") is None
    assert wpg.game_frac_remaining("2", "junk") is None


# ── availability gate ───────────────────────────────────────────────────────

def test_graph_window_open_thu_through_tue_only():
    thu = datetime.datetime(2026, 9, 24, 12, 0, tzinfo=_ET)
    tue = datetime.datetime(2026, 9, 29, 12, 0, tzinfo=_ET)
    wed = datetime.datetime(2026, 9, 30, 12, 0, tzinfo=_ET)
    assert wpg.graph_window_open(thu, 2026, 4, 2026, 4)
    assert wpg.graph_window_open(tue, 2026, 4, 2026, 4)
    assert not wpg.graph_window_open(wed, 2026, 4, 2026, 4)


def test_graph_window_open_finished_week_survives_rollover():
    # Kaedon, 2026-12-29: Sleeper rolls its state week to 17 on Tuesday
    # while display_week is still 16, and the old current-week-only gate
    # killed every finished Week 16 graph that morning. A finished week
    # of the current season is now always open (rebuild while the plays
    # survive, frozen series after they prune), any day of the week.
    wed = datetime.datetime(2026, 9, 30, 12, 0, tzinfo=_ET)
    assert wpg.graph_window_open(wed, 2026, 5, 2026, 4)
    assert wpg.graph_window_open(wed, 2026, 17, 2026, 16)


def test_graph_window_open_still_closed_for_future_and_other_seasons():
    mon = datetime.datetime(2026, 9, 28, 12, 0, tzinfo=_ET)
    assert not wpg.graph_window_open(mon, 2026, 4, 2026, 5)   # future week
    assert not wpg.graph_window_open(mon, 2026, 4, 2025, 4)   # other season
    assert not wpg.graph_window_open(mon, 2026, 4, "x", 4)
    assert not wpg.graph_window_open(mon, 2026, 4, 2026, 0)


# ── rebuild math ────────────────────────────────────────────────────────────

def _comeback_plays():
    return [
        _play("p1", 1, _ts(27, 13, 2), "1", "13:00", "LQB", "Left QB", "KC",
              {"pass_yds": 12, "pass_cmp": 1, "pass_att": 1}, "complete 12"),
        _play("p1", 1, _ts(27, 13, 2), "1", "13:00", "LWR", "Left WR", "KC",
              {"rec": 1, "rec_yds": 12}, "complete 12"),
        _play("p2", 2, _ts(27, 15, 50), "3", "2:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 40, "pass_td": 1, "pass_cmp": 1, "pass_att": 1},
              "deep TD pass", is_td=True),
        _play("p2", 2, _ts(27, 15, 50), "3", "2:00", "RWR", "Right WR", "BUF",
              {"rec": 1, "rec_yds": 40, "rec_td": 1}, "deep TD pass", is_td=True),
        _play("p3", 3, _ts(27, 16, 14), "4", "0:10", "LQB", "Left QB", "KC",
              {"pass_yds": 60, "pass_td": 1, "pass_cmp": 1, "pass_att": 1},
              "bomb TD", is_td=True),
        _play("p3", 3, _ts(27, 16, 14), "4", "0:10", "LWR", "Left WR", "KC",
              {"rec": 1, "rec_yds": 60, "rec_td": 1}, "bomb TD", is_td=True),
    ]


def test_series_starts_at_pregame_and_ends_at_final():
    out = _series(_comeback_plays())
    assert out is not None
    pts = out["points"]
    assert pts[0]["window"] == 0 and pts[0]["x"] == 0.0
    assert pts[0]["left_prob"] == pytest.approx(0.5, abs=0.02)
    # Left wins 22.08 - 16.60 on banked plays, so the line ends at 1.0
    # and holds flat to the right edge.
    assert pts[-1]["x"] == 6.0
    assert pts[-1]["left_prob"] == pytest.approx(1.0)
    assert pts[-1]["left_pts"] == pytest.approx(22.08)
    assert pts[-1]["right_pts"] == pytest.approx(16.60)


def test_series_banks_points_under_league_scoring():
    out = _series(_comeback_plays())
    after_first = out["points"][1]
    # LQB: 12 pass yds * 0.04 = 0.48; LWR: 1 rec + 12 * 0.1 = 2.20.
    assert after_first["left_pts"] == pytest.approx(2.68)
    assert after_first["right_pts"] == pytest.approx(0.0)


def test_series_uses_viewing_league_scoring():
    # Same plays, no PPR: the reception point disappears from the totals.
    out = wpg.build_series(
        left_starters=LEFT, right_starters=RIGHT, proj_map=PROJ,
        scoring_settings={**SCORING, "rec": 0}, plays=_comeback_plays(),
    )
    assert out["points"][1]["left_pts"] == pytest.approx(1.68)


def test_series_none_without_captured_plays():
    assert _series([]) is None
    bench_only = [
        _play("x", 1, _ts(27, 13, 2), "1", "13:00", "NOBODY", "Sub", "KC",
              {"rush_yds": 4}),
    ]
    assert _series(bench_only) is None


def test_series_ignores_no_play_rows():
    plays = _comeback_plays()
    plays.append(_play("np", 9, _ts(27, 16, 15), "4", "0:05", "LWR",
                       "Left WR", "KC", {"rec": 1, "rec_yds": 60, "rec_td": 1},
                       "nullified", is_td=True))
    plays[-1]["is_no_play"] = True
    out = _series(plays)
    assert out["points"][-1]["left_pts"] == pytest.approx(22.08)


# ── live clipping: no future windows (Kaedon 2026-12-17) ───────────────────

def _thu_sun_plays():
    thu_game = "20260924_KC@BUF"  # Thursday 2026-09-24
    plays = []
    for base in _comeback_plays():
        plays.append(base)
    thu = _play("t1", 1, _ts(24, 20, 20), "1", "10:00", "LQB", "Left QB",
                "KC", {"pass_yds": 12, "pass_cmp": 1, "pass_att": 1},
                "complete 12")
    thu["game_id"] = thu_game
    thu2 = _play("t1", 1, _ts(24, 20, 20), "1", "10:00", "LWR", "Left WR",
                 "KC", {"rec": 1, "rec_yds": 12}, "complete 12")
    thu2["game_id"] = thu_game
    return [thu, thu2] + plays


def test_series_live_clip_drops_future_windows():
    # "Now" is Thursday night: only the Thu plays have happened. The
    # Sunday plays exist in the store fixture but are in the future, so
    # they (and their windows) must not appear, and no flat terminal
    # point may carry the current probability to the right edge.
    now = _ts(24, 21, 0)
    out = _series(_thu_sun_plays(), now_ts=now, is_final=False)
    assert out is not None
    assert out["live"] is True
    # Elapsed windows PLUS the next upcoming one (Sun 1 PM, index 2),
    # which stands empty: no points land in it (Kaedon 2026-12-20).
    assert out["elapsed_windows"] == [0, 1, 2]
    pts = out["points"]
    assert all(p["window"] in (0, 1) for p in pts)
    assert all(p["ts"] is None or p["ts"] <= now for p in pts)
    assert pts[-1]["x"] < 2.0
    assert all(p["x"] != 6.0 for p in pts)
    # The large end percentages are the CURRENT ones: the last point is
    # the last elapsed (Thursday) point, not a Sunday result.
    assert pts[-1]["left_pts"] == pytest.approx(2.68)


def test_series_live_sun_1pm_shows_sun_4pm_window_empty():
    # Kaedon 2026-12-20, verbatim: "if it's sun 1 pm, I wanna see the
    # sun 4 pm window but empty." Now is Sunday 2 PM: the Sun 1 PM
    # game has begun, Sun 4 PM (index 3) is the next window and must
    # be in the shown span with NO points in it, and nothing beyond
    # it (no Sun night / Mon night) is shown.
    now = _ts(27, 14, 0)
    out = _series(_comeback_plays(), now_ts=now, is_final=False)
    assert out is not None
    assert out["live"] is True
    assert out["elapsed_windows"] == [0, 2, 3]
    assert out["windows"][3] == "Sun 4 PM"
    assert all(p["window"] in (0, 2) for p in out["points"])
    assert all(p["ts"] is None or p["ts"] <= now for p in out["points"])


def test_series_live_saturday_next_window_is_sun_1pm():
    # Saturday slate (has_sat axis): during Saturday the shown span
    # ends at the next window, Sun 1 PM (index 3 on the shifted axis),
    # standing empty; the Saturday label rule is untouched (the
    # window exists only because this slate has a Saturday game).
    sat_game = "20260926_KC@BUF"  # Saturday 2026-09-26
    plays = [
        _play("s1", 1, _ts(26, 17, 2), "1", "13:00", "LRB", "Left RB", "KC",
              {"carries": 1, "rush_yds": 10, "rush_td": 1}, is_td=True),
        _play("s2", 2, _ts(26, 18, 30), "2", "5:00", "LRB", "Left RB", "KC",
              {"carries": 1, "rush_yds": 4}),
    ]
    for p in plays:
        p["game_id"] = sat_game
    out = _series(plays, now_ts=_ts(26, 19, 0), is_final=False)
    assert out is not None
    assert out["windows"] == wpg.WINDOWS_SAT
    assert out["elapsed_windows"] == [0, 2, 3]
    assert out["windows"][3] == "Sun 1 PM"
    assert all(p["window"] in (0, 2) for p in out["points"])


def test_series_live_mon_night_has_no_next_window():
    # Once Mon night is the current window there is no next window:
    # the shown span tops out at the last window (full-week span).
    out = _series(_comeback_plays(), now_ts=_ts(28, 21, 0), is_final=False)
    assert out is not None
    assert out["live"] is True
    assert out["elapsed_windows"][-1] == 5
    assert all(w <= 5 for w in out["elapsed_windows"])


def _mon_night_plays():
    mon_game = "20260928_KC@BUF"  # Monday 2026-09-28
    plays = [
        _play("m1", 1, _ts(28, 20, 20), "1", "13:00", "LQB", "Left QB", "KC",
              {"pass_yds": 12, "pass_cmp": 1, "pass_att": 1}, "complete 12"),
        _play("m1", 1, _ts(28, 20, 20), "1", "13:00", "LWR", "Left WR", "KC",
              {"rec": 1, "rec_yds": 12}, "complete 12"),
        _play("m2", 2, _ts(28, 21, 20), "3", "7:30", "LQB", "Left QB", "KC",
              {"pass_yds": 60, "pass_td": 1, "pass_cmp": 1, "pass_att": 1},
              "bomb TD", is_td=True),
        _play("m2", 2, _ts(28, 21, 20), "3", "7:30", "LWR", "Left WR", "KC",
              {"rec": 1, "rec_yds": 60, "rec_td": 1}, "bomb TD", is_td=True),
    ]
    for p in plays:
        p["game_id"] = mon_game
    return plays


def test_series_live_mon_night_last_point_stays_inside_the_axis():
    # Kaedon 2026-12-21: mid-Q3 on Monday night, the newest point sat
    # exactly ON the axis max (6.0 of 6.0) -- its dot half-clipped off
    # the board and the Mon window read as finished while the game
    # still had a quarter and a half left. The window span is built
    # from captured plays only, so the newest play always landed at
    # fx = 1.0; with no next window to pad it, that is the edge. The
    # live span now extends to the game's expected end, so the last
    # point sits where the game clock puts it: Q3 7:30 left is 62.5%
    # of the game gone, ~60% across the window.
    out = _series(_mon_night_plays(), now_ts=_ts(28, 21, 30), is_final=False)
    assert out is not None
    assert out["live"] is True
    assert out["axis_units"] == 6
    last = out["points"][-1]
    assert last["window"] == 5
    assert last["x"] < out["axis_units"]
    assert 5.5 < last["x"] < 5.75
    assert out["current_x"] == pytest.approx(last["x"])
    assert all(p["x"] < out["axis_units"] for p in out["points"])


def test_series_final_with_now_keeps_full_graph():
    out = _series(_comeback_plays(), now_ts=_ts(29, 12, 0), is_final=True)
    assert out is not None
    assert out["live"] is False
    assert out["elapsed_windows"] == [0, 1, 2, 3, 4, 5]
    assert out["points"][-1]["x"] == 6.0
    assert out["points"][-1]["left_prob"] == pytest.approx(1.0)


def test_series_no_now_keeps_full_graph_legacy():
    out = _series(_comeback_plays())
    assert out["live"] is False
    assert out["points"][-1]["x"] == 6.0


# ── key-play selection ──────────────────────────────────────────────────────

def test_key_play_is_top_scorer_on_the_play():
    out = _series(_comeback_plays())
    keys = [p for p in out["points"] if p.get("key")]
    assert keys, "the two TD plays should clear the 5% swing bar"
    bomb = [p for p in keys if p["key"]["name"] == "Left WR"]
    assert bomb, "the game-winning bomb must be a key play"
    key = bomb[0]["key"]
    # LWR scored 1 + 6.0 + 6 = 13.0 on the play, more than LQB's 6.4.
    assert key["pts"] == pytest.approx(13.0)
    assert key["side"] == "left"
    assert key["text"] == "60 Yard Touchdown Catch"


# ── key-play attribution: swing is play-points-only ─────────────────────
# Kaedon's screenshot (2026-12-20): a 2-yard Javonte Williams run worth
# +0.20 was labelled a +24% key play because the step's recompute also
# applied the state changes since the previous point (clock plunge /
# game flipping final). The fake model below prices BOTH banked points
# (1% per point of margin) AND game state (up to +30% as the game clock
# runs out / the game goes final), so a step where the two coincide
# separates them: the old bundled delta fails, the isolated swing is
# exactly the points term.

def _fake_prob_state_and_points(left, right, status, proj_map,
                                frac_lookup=None, **kw):
    lb = sum(float(p.get("pts") or 0) for p in left["starters"])
    rb = sum(float(p.get("pts") or 0) for p in right["starters"])
    fracs = []
    for team in (left, right):
        for p in team["starters"]:
            st = status.get(p["pid"])
            if st == "final":
                fracs.append(0.0)
            elif st == "in_progress":
                f = frac_lookup(p) if frac_lookup else None
                fracs.append(1.0 if f is None else float(f))
    state = 1.0 - (sum(fracs) / len(fracs)) if fracs else 0.0
    prob = 0.5 + 0.01 * (lb - rb) + 0.30 * state
    return max(0.0, min(1.0, prob))


def test_tiny_play_at_a_big_state_change_is_not_a_key_play():
    plays = [
        _play("s1", 1, _ts(27, 13, 2), "1", "13:00", "LRB", "Left RB", "KC",
              {"carries": 1, "rush_yds": 10}),
        # +0.20 on a 2-yard run, but it is also the game's last starter
        # play: at this step the game flips final and the state term
        # jumps the full +30%. The bundled delta would be ~+29%.
        _play("s2", 2, _ts(27, 16, 14), "4", "0:05", "LRB", "Left RB", "KC",
              {"carries": 1, "rush_yds": 2}),
    ]
    out = _series(plays, win_prob_fn=_fake_prob_state_and_points)
    assert out is not None
    tiny = [p for p in out["points"] if p["seq_no"] == 1][0]
    # The LINE still reflects the full state change...
    assert tiny["left_prob"] == pytest.approx(0.812)
    # ...but the play's credited swing is only its own points:
    # 0.20 pts * 1% per point of margin.
    assert tiny["swing"] == pytest.approx(0.002)
    # And nothing in the series is a key play.
    assert all(p["key"] is None for p in out["points"])


def test_genuine_td_still_clears_key_bar_with_points_only_swing():
    plays = [
        _play("g1", 1, _ts(27, 13, 2), "2", "10:00", "RRB", "Right RB", "BUF",
              {"carries": 1, "rush_yds": 2}),
        _play("g2", 2, _ts(27, 13, 20), "2", "9:50", "LQB", "Left QB", "KC",
              {"pass_yds": 60, "pass_td": 1, "pass_cmp": 1, "pass_att": 1},
              "bomb TD", is_td=True),
        _play("g2", 2, _ts(27, 13, 20), "2", "9:50", "LWR", "Left WR", "KC",
              {"rec": 1, "rec_yds": 60, "rec_td": 1}, "bomb TD", is_td=True),
    ]
    out = _series(plays, win_prob_fn=_fake_prob_state_and_points)
    assert out is not None
    td = [p for p in out["points"] if p["seq_no"] == 1][0]
    # Points on the play: LWR 13.0 + LQB 6.4 = 19.4 -> +19.4% at the
    # fake model's 1% per point, with no state noise mixed in.
    assert td["swing"] == pytest.approx(0.194)
    assert td["key"] is not None
    assert td["key"]["name"] == "Left WR"
    assert td["key"]["text"] == "60 Yard Touchdown Catch"


# ── TD + two-point conversion: ONE key play (Kaedon 2026-12-18) ──────────

SCORING_2PT = {**SCORING, "pass_2pt": 2, "rec_2pt": 2, "rush_2pt": 2}


def _series_2pt(plays, **kw):
    return wpg.build_series(
        left_starters=LEFT, right_starters=RIGHT, proj_map=PROJ,
        scoring_settings=SCORING_2PT, plays=plays, **kw,
    )


def _td_conv_plays_packed():
    # ScoreZone packs a TD and its conversion into ONE booth line: the
    # conversion actors arrive as extra rows on the SAME play_id.
    return _comeback_plays() + [
        _play("p3", 3, _ts(27, 16, 14), "4", "0:10", "LQB", "Left QB", "KC",
              {"pass_2pt": 1}, "bomb TD, conversion good"),
        _play("p3", 3, _ts(27, 16, 14), "4", "0:10", "LWR", "Left WR", "KC",
              {"rec_2pt": 1}, "bomb TD, conversion good"),
    ]


def _td_conv_plays_separate():
    # The same sequence when the try is captured as its OWN play
    # immediately after the touchdown play.
    return _comeback_plays() + [
        _play("p4", 4, _ts(27, 16, 15), "4", "0:10", "LQB", "Left QB", "KC",
              {"pass_2pt": 1}, "conversion good"),
        _play("p4", 4, _ts(27, 16, 15), "4", "0:10", "LWR", "Left WR", "KC",
              {"rec_2pt": 1}, "conversion good"),
    ]


def test_short_play_text_td_outranks_conversion_on_a_merged_line():
    s = wpg.short_play_text
    # A line carrying both the TD and the conversion (merged extractor
    # shape) labels as the touchdown, never the conversion.
    assert s({"pass_yds": 14, "pass_td": 1, "pass_2pt": 1}, True) \
        == "14 Yard Touchdown Pass"
    assert s({"rec": 1, "rec_yds": 16, "rec_td": 1, "rec_2pt": 1}, True) \
        == "16 Yard Touchdown Catch"
    # A pure conversion line still labels as a conversion.
    assert s({"pass_2pt": 1}) == "Two-Point Conversion Pass"


def test_td_conversion_packed_play_is_one_key_play_td_primary():
    out = _series_2pt(_td_conv_plays_packed())
    keys = [p["key"] for p in out["points"] if p.get("key")]
    bomb = [k for k in keys if k["name"] == "Left WR"]
    assert len(bomb) == 1
    key = bomb[0]
    # TD is the headline; the conversion rides underneath as sub_text.
    assert key["text"] == "60 Yard Touchdown Catch"
    assert key["sub_text"] == "Two-Point Conversion Pass"
    # Combined points: TD catch 13.0 + conversion (2 pass + 2 catch).
    assert key["pts"] == pytest.approx(17.0)
    # No key play anywhere headlines a two-point conversion here.
    assert all(not k["text"].startswith("Two-Point") for k in keys)


def test_td_and_following_conversion_play_merge_into_one_point():
    packed = _series_2pt(_td_conv_plays_packed())
    separate = _series_2pt(_td_conv_plays_separate())
    # The separate conversion play adds NO series point of its own and
    # banks the same totals: both capture shapes give the same graph.
    assert len(separate["points"]) == len(packed["points"])
    assert separate["points"][-1]["left_pts"] \
        == pytest.approx(packed["points"][-1]["left_pts"])
    keys = [p["key"] for p in separate["points"] if p.get("key")]
    bomb = [k for k in keys if k["name"] == "Left WR"][0]
    assert bomb["text"] == "60 Yard Touchdown Catch"
    assert bomb["sub_text"] == "Two-Point Conversion Pass"
    assert bomb["pts"] == pytest.approx(17.0)
    assert all(not k["text"].startswith("Two-Point") for k in keys)


def test_qb_td_plus_conversion_credits_combined_points_not_conversion():
    # Kaedon's screenshot case: the QB threw the TD and the conversion
    # (the receiver is not a starter, so the QB is the hero). The key
    # play is the TD pass at the combined 6.56, not a "Two-Point
    # Conversion Pass" carrying the TD's points.
    plays = [
        _play("q1", 1, _ts(27, 13, 2), "1", "13:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 30, "pass_cmp": 1, "pass_att": 1}, "complete 30"),
        _play("q1", 1, _ts(27, 13, 2), "1", "13:00", "RWR", "Right WR", "BUF",
              {"rec": 1, "rec_yds": 30}, "complete 30"),
        _play("q2", 2, _ts(27, 16, 14), "4", "0:10", "LQB", "Left QB", "KC",
              {"pass_yds": 14, "pass_td": 1, "pass_cmp": 1, "pass_att": 1},
              "TD pass", is_td=True),
        _play("q2", 2, _ts(27, 16, 14), "4", "0:10", "LQB", "Left QB", "KC",
              {"pass_2pt": 1}, "TD pass, conversion good"),
    ]
    out = _series_2pt(plays)
    keys = [p["key"] for p in out["points"] if p.get("key")]
    assert len(keys) == 1
    key = keys[0]
    assert key["name"] == "Left QB"
    assert key["text"] == "14 Yard Touchdown Pass"
    assert key["sub_text"] == "Two-Point Conversion Pass"
    # 14 * 0.04 + 4 (TD) + 2 (conversion) = 6.56.
    assert key["pts"] == pytest.approx(6.56)


def test_endpoint_key_carries_sub_text(monkeypatch):
    client = _win_graph_client(monkeypatch, _td_conv_plays_packed())
    # The endpoint test client prices plays under SCORING (no 2pt keys),
    # so only the label plumbing is asserted here; combined points are
    # covered by the build_series tests above.
    body = client.get(_URL).get_json()
    keys = [p["key"] for p in body["points"] if p.get("key")]
    bomb = [k for k in keys if k["name"] == "Left WR"][0]
    assert bomb["text"] == "60 Yard Touchdown Catch"
    assert bomb["sub_text"] == "Two-Point Conversion Pass"


def test_select_key_points_threshold_and_cap():
    points = []
    for i in range(12):
        points.append({
            "swing": 0.06 + i * 0.01, "seq_no": i, "key": None,
            "_key_info": {"pid": str(i)},
        })
    points.append({"swing": 0.049, "seq_no": 99, "key": None,
                   "_key_info": {"pid": "small"}})
    selected = wpg.select_key_points(points)
    assert len(selected) == wpg.KEY_CAP == 8
    kept = {p["seq_no"] for p in selected}
    # The eight biggest swings (seq 4..11) survive; the sub-threshold
    # play is never selected.
    assert kept == set(range(4, 12))
    assert all(p["key"] is not None for p in selected)
    assert points[-1]["key"] is None


def test_select_key_points_below_threshold_marks_nothing():
    points = [{"swing": 0.03, "seq_no": 0, "key": None, "_key_info": {"pid": "a"}}]
    assert wpg.select_key_points(points) == []
    assert points[0]["key"] is None


# ── succinct key-play text ──────────────────────────────────────────────

def test_short_play_text_is_succinct_not_booth_narrative():
    s = wpg.short_play_text
    # Kaedon's examples (2026-12-17): just what the play was.
    assert s({"rec": 1, "rec_yds": 16, "rec_td": 1}, True) == "16 Yard Touchdown Catch"
    assert s({"carries": 1, "rush_yds": 24, "rush_td": 1}, True) == "24 Yard Rushing Touchdown"
    assert s({"pass_yds": 40, "pass_td": 1}, True) == "40 Yard Touchdown Pass"
    # Non-TD swings keep the same shape, minus the touchdown.
    assert s({"rec": 1, "rec_yds": 42}) == "42 Yard Catch"
    assert s({"carries": 1, "rush_yds": 28}) == "28 Yard Run"
    assert s({"pass_yds": 42}) == "42 Yard Pass"
    # Kicks, conversions, defense.
    assert s({"fgm": 1, "fg_yds": 38}) == "38 Yard Field Goal"
    assert s({"rec_2pt": 1}) == "Two-Point Conversion Catch"
    assert s({"def_td": 1, "def_int": 1}, True) == "Interception Return Touchdown"
    assert s({"def_int": 1}) == "Interception"
    assert s({"sacks": 1}) == "Sack"
    # Nothing classifiable: no invented description.
    assert s({}) == ""
    assert s({"targets": 1}) == ""
    assert s(None) == ""


def test_win_graph_client_module_present():
    # The server shell + endpoint are useless without the client module,
    # which is self-initializing (nothing references it by name). Batch A
    # cleanup #3731 removed it as "dead" for exactly that reason; this
    # pin keeps a future cleanup from silently killing the graph again.
    from pathlib import Path

    src = Path("static/app.js").read_text(encoding="utf-8")
    assert "window.brWinGraph" in src
    assert "querySelectorAll('[data-wpg]')" in src
    assert "/api/matchups/win-graph" in src


# ── slide rendering ─────────────────────────────────────────────────────────

def _slide(monkeypatch, week, proj_week, statuses=None, **kw):
    from dashboard_services import matchups as mmod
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

    matchup = {"left": team("Left", "1", 120.0), "right": team("Right", "2", 100.0)}
    return mmod.render_matchup_slide(
        "2026", matchup, week, proj_week, statuses or {}, {}, {}, {}, {}, **kw)


def test_completed_week_slide_ships_graph_not_turning_points(monkeypatch):
    html = _slide(monkeypatch, 4, 4, league_id="L1", platform="sleeper")
    assert "data-wpg" in html
    assert "m-wpg--final" in html
    assert "Turning points" not in html
    assert "m-drama-history" not in html


def test_live_week_slide_bar_carries_graph_affordance(monkeypatch):
    # A starter in progress means captured plays can exist: the graph
    # affordance shows.
    html = _slide(monkeypatch, 5, 4, statuses={"1q": "in_progress"},
                  league_id="L1", platform="sleeper")
    assert "m-win-bar" in html
    assert "data-wpg" in html
    assert "Win % Graph" in html
    assert 'data-left-rid="1"' in html and 'data-right-rid="2"' in html


def test_pregame_slide_hides_win_graph_until_available(monkeypatch):
    # No starter has started, so no plays can have been captured: the
    # slide keeps the plain win bar with no graph hint or component.
    html = _slide(monkeypatch, 5, 4, league_id="L1", platform="sleeper")
    assert "m-win-bar" in html
    assert "Win % Graph" not in html
    assert "data-wpg" not in html


def test_wpg_chevron_uses_theme_colour_not_navy():
    # Kaedon (2026-12-19): the chevron was hardcoded navy #122d4b and
    # invisible in dark mode. It takes the theme muted text colour,
    # same as the hint label beside it.
    import os
    css = open(os.path.join(os.path.dirname(__file__), "..", "static",
                            "dashboard.css"), encoding="utf-8").read()
    block = css[css.index(".m-wpg-chev {"):][:500]
    assert "color: var(--text-muted);" in block
    assert "color: #122d4b" not in block


def test_slide_without_platform_keeps_plain_bar(monkeypatch):
    html = _slide(monkeypatch, 4, 4, league_id="L1")
    assert "data-wpg" not in html


# ── store-backed wrapper ────────────────────────────────────────────────────

def test_build_matchup_graph_fetches_week_scoped_plays():
    seen = {}

    def fake_fetch(season, pids, week=None):
        seen.update(season=season, pids=set(pids), week=week)
        return _comeback_plays()

    out = wpg.build_matchup_graph(
        season=2026, week=4, left_starters=LEFT, right_starters=RIGHT,
        proj_map=PROJ, scoring_settings=SCORING, plays_fetcher=fake_fetch,
    )
    assert out is not None
    assert seen["season"] == 2026 and seen["week"] == 4
    assert seen["pids"] == {p["pid"] for p in LEFT + RIGHT}


def test_build_matchup_graph_none_when_store_empty():
    out = wpg.build_matchup_graph(
        season=2026, week=4, left_starters=LEFT, right_starters=RIGHT,
        proj_map=PROJ, scoring_settings=SCORING,
        plays_fetcher=lambda *a, **k: [],
    )
    assert out is None


# ── endpoint ────────────────────────────────────────────────────────────────

def _win_graph_client(monkeypatch, plays, players_index=None):
    from flask import Flask

    import routes.user_pages_bp as bp

    if players_index is None:
        players_index = {
            "LWR": {"espnHeadshot": "https://a.espncdn.com/i/headshots/nfl/players/full/999.png"},
        }
    monkeypatch.setattr(
        bp, "get_nfl_state",
        lambda *a, **k: {"season_type": "reg", "season": 2026, "week": 4, "leg": 4},
    )
    monkeypatch.setattr(
        bp, "get_league_ctx_from_cache",
        lambda *a, **k: {
            "resolved_league_id": "L1",
            "raw_scoring_settings": SCORING,
            "players_index": players_index,
        },
    )

    def fake_matchups(platform, league_id, season, week, ctx):
        left = {"roster_id": "1", "name": "Left Team", "starters": LEFT}
        right = {"roster_id": "2", "name": "Right Team", "starters": RIGHT}
        return ([{"left": left, "right": right}], {}, PROJ)

    monkeypatch.setattr(bp, "_build_live_matchups", fake_matchups)
    monkeypatch.setattr(
        "utils.scorezone_store.get_plays_for_pids",
        lambda season, pids, **k: plays,
    )
    # The Thu-Tue gate reads the wall clock; pin it open for the route
    # test (the gate itself is unit-tested above).
    monkeypatch.setattr(wpg, "graph_window_open", lambda *a, **k: True)
    bp._WIN_GRAPH_CACHE.clear()

    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(bp.user_pages_bp)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"
    return client


_URL = ("/api/matchups/win-graph?platform=sleeper&league_id=L1"
        "&season=2026&week=4&left_rid=1&right_rid=2")


def test_endpoint_returns_series_with_key_play(monkeypatch):
    client = _win_graph_client(monkeypatch, _comeback_plays())
    body = client.get(_URL).get_json()
    assert body["available"] is True
    assert body["teams"]["left"]["name"] == "Left Team"
    assert body["windows"] == wpg.WINDOWS
    # Live contract: elapsed windows + current x travel with the series
    # (the fake statuses are empty, so the matchup is treated as live;
    # every fixture play is in the past, so nothing is clipped away).
    assert "elapsed_windows" in body and 0 in body["elapsed_windows"]
    assert 2 in body["elapsed_windows"]
    assert body["current_x"] is not None
    points = body["points"]
    assert points[0]["left_prob"] == pytest.approx(0.5, abs=0.02)
    assert points[-1]["left_prob"] == pytest.approx(1.0)
    keys = [p["key"] for p in points if p.get("key")]
    assert keys
    bomb = [k for k in keys if k["name"] == "Left WR"][0]
    assert bomb["side"] == "left"
    assert bomb["pts"] == pytest.approx(13.0)
    assert bomb["text"] == "60 Yard Touchdown Catch"
    # The URL now comes back as the combiner crop (w=180 for the 84px
    # popover bust, 2026-12-22 image right-sizing), still keyed to the
    # player's ESPN id path.
    assert "/999.png" in bomb["headshot"]


def test_endpoint_unavailable_without_plays(monkeypatch):
    client = _win_graph_client(monkeypatch, [])
    body = client.get(_URL).get_json()
    assert body["available"] is False
    assert body["points"] == []


def test_endpoint_unavailable_for_unknown_matchup(monkeypatch):
    client = _win_graph_client(monkeypatch, _comeback_plays())
    body = client.get(_URL.replace("left_rid=1", "left_rid=99")).get_json()
    assert body["available"] is False


def test_endpoint_requires_sign_in(monkeypatch):
    client = _win_graph_client(monkeypatch, _comeback_plays())
    with client.session_transaction() as sess:
        sess.clear()
    body = client.get(_URL).get_json()
    assert body["available"] is False


def test_endpoint_headshot_built_from_espn_id_only(monkeypatch):
    # The canonical players index carries an espnID for most players but
    # no stored espnHeadshot string (Parker Washington, Sleeper pid 9487,
    # is one: espnID 4432620, no URL). The endpoint must still build the
    # headshot URL, or the key-play popover renders without a bust.
    client = _win_graph_client(
        monkeypatch, _comeback_plays(),
        players_index={"LWR": {"espnID": "4432620"}},
    )
    body = client.get(_URL).get_json()
    keys = [p["key"] for p in body["points"] if p.get("key")]
    bomb = [k for k in keys if k["name"] == "Left WR"][0]
    # Built from the espnID as before, then right-sized through the
    # combiner at w=180 (2026-12-22 image pass).
    assert bomb["headshot"] == (
        "https://a.espncdn.com/combiner/i?img="
        "/i/headshots/nfl/players/full/4432620.png"
        "&w=180&scale=crop&cquality=100"
    )


# ── client renderer: popover visibility ───────────────────────────────

from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]


def _css_rule(css, selector):
    i = css.index(selector + " {")
    return css[i:css.index("}", i)]


def test_popover_overflows_panel_once_expand_settles():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # JS marks the component settled when the expand transition ends...
    assert "m-wpg--settled" in js
    assert "grid-template-rows" in js
    # ...and only then may the popover paint outside the panel inner,
    # whose overflow:hidden (needed by the expand animation) otherwise
    # clips the bottom of a key popover taller than the chart stage.
    rule = _css_rule(css, ".m-wpg--settled .m-wpg-panel-in")
    assert "overflow: visible" in rule


# ── client fixes: labels, cursor, hover, collapse (Kaedon 2026-12-17) ──────

def test_window_labels_sit_above_percentage_row():
    from dashboard_services.matchups import _wpg_panel_html

    html = _wpg_panel_html()
    assert html.index("m-wpg-windows") < html.index("m-wpg-legend")


def test_graph_cursor_is_default_not_crosshair():
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    rule = _css_rule(css, ".m-wpg-chart svg")
    assert "cursor: default" in rule
    assert "crosshair" not in css[css.index("/* Win % graph"):css.index(".m-wpg-pop {")]


def test_popover_shows_on_hover_not_drag():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    wpg = js[js.index("window.brWinGraph = (function"):]
    wpg = wpg[:wpg.index("window.brRzm")]
    # Hover is bound to the CHART element only, and only fires when
    # the pointer is over the graph's own SVG surface: hovering the
    # legend, the window labels or the panel padding shows nothing,
    # and leaving the chart hides the popover. (Before this, hover
    # was handled inside the drag wiring on the full-plot hit rect.)
    assert "chart.addEventListener('pointermove'" in wpg
    assert "chart.addEventListener('pointerleave'" in wpg
    assert "st.svg.contains(ev.target)" in wpg
    assert "ev.pointerType === 'touch' || ev.buttons" in wpg
    # The hit rect's own pointermove is drag-scrub only now.
    hit_move = wpg[wpg.index("hit.addEventListener('pointermove'"):]
    hit_move = hit_move[:hit_move.index("hit.addEventListener('pointerleave'")]
    assert "if (!scrubbing) return;" in hit_move
    assert "showPop" in hit_move


# ── key markers + popover delta + line-only hover (Kaedon 2026-12-18) ─────

def _wpg_js():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    wpg = js[js.index("window.brWinGraph = (function"):]
    return wpg[:wpg.index("window.brRzm")]


def test_key_marker_is_navy_dot_with_white_ring_not_diamond():
    wpg = _wpg_js()
    # Option 1: solid navy dot with a white ring on the line, a larger
    # version of the scrub dot (r=4, same fill/stroke treatment).
    assert "'<circle cx=\"' + p.x" in wpg
    assert 'r="7" fill="' in wpg
    assert 'stroke="#ffffff" stroke-width="2.2"' in wpg
    assert "m-wpg-scrubdot" in wpg and 'r="4" fill="' in wpg
    # The diamond is gone: no polygon marker anywhere in the module.
    assert "<polygon" not in wpg
    assert "0,-6.5 5,0 0,6.5 -5,0" not in wpg


def test_key_markers_render_instantly_no_fade_or_stagger():
    wpg = _wpg_js()
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    marker = wpg[wpg.index("m-wpg-keymark"):]
    marker = marker[:marker.index("</g>")]
    # No per-marker animation delay / stagger in the render, and no
    # pop-in keyframes left in the stylesheet.
    assert "animation" not in marker
    assert "wpgPop" not in css
    assert "wpgPop" not in wpg


def test_popover_delta_green_smaller_left_of_benefiting_pct():
    wpg = _wpg_js()
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # The delta is the point's recorded play-points-only swing,
    # signed from the left team's perspective and flipped for a
    # right-side key play; it is NOT the displayed jump from the
    # previous point (that bundles clock/status changes into the
    # play's credit). A point with no recorded swing shows no delta.
    # It renders inside a wrapper that sits the delta immediately
    # left of the benefiting team's percentage (pctCell is used for
    # both rows; the wrapper only appears on the key's side).
    assert "m-wpg-pop-delta" in wpg
    assert "m-wpg-pop-pctwrap" in wpg
    assert "key && p.swing != null" in wpg
    assert "key.side === 'left' ? p.swing : -p.swing" in wpg
    assert "prevSrc" not in wpg
    assert "key.sub_text" in wpg
    # Plain green text, smaller than the 15px percentage, centered
    # with it; no pill/background on the delta.
    rule = _css_rule(css, ".m-wpg-pop-delta")
    assert "font-size: 10.5px" in rule
    assert "color: #4ade80" in rule
    assert "background" not in rule
    assert "border-radius" not in rule
    wrap = _css_rule(css, ".m-wpg-pop-pctwrap")
    assert "align-items: center" in wrap
    pct = _css_rule(css, ".m-wpg-pop-pct")
    assert "font-size: 15px" in pct


def test_hover_popover_only_when_pointer_is_on_the_line():
    wpg = _wpg_js()
    # A transparent hit path follows the line exactly...
    assert "m-wpg-linehit" in wpg
    assert 'stroke-width="16"' in wpg
    assert 'pointer-events="stroke"' in wpg
    # ...and the chart hover handler gates on the pointer's distance
    # to the line: off the line it hides the popover and shows
    # nothing; a key marker (which sits on the line) always counts.
    hover = wpg[wpg.index("chart.addEventListener('pointermove'"):]
    hover = hover[:hover.index("chart.addEventListener('pointerleave'")]
    assert "Math.abs(y - hp.y) <= 11" in hover
    assert "hidePop(el, st); return;" in hover
    assert "closest('.m-wpg-keymark')" in hover
    # The key snap may substitute the snapped key point for the
    # nearest point, but only after the same line-only gate passes
    # (near the line at either point's height).
    assert "keySnapPix(st, ev.clientX)" in hover
    assert "showPop(el, st, sel || hp)" in hover


def test_open_state_survives_dom_swap_rerender():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    wpg = js[js.index("window.brWinGraph = (function"):]
    wpg = wpg[:wpg.index("window.brRzm")]
    # Open state is kept in module memory keyed by matchup (not only on
    # the DOM node a refresh can replace), and init restores it.
    assert "_openKeys" in wpg
    assert "_openKeys[compKey(el)] = true" in wpg
    assert "delete _openKeys[compKey(el)]" in wpg
    assert "st.restoreOpen = true" in wpg


def test_client_clips_fill_to_elapsed_but_all_window_labels_render():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "elapsed_windows" in js
    # The panel MARKUP still carries every label and no label is ever
    # greyed out (the 2026-12-17 m-wpg-win-off hiding stays dead).
    # Since 2026-12-20 the live label ROW is sliced client-side to
    # the shown span (elapsed + next window; see
    # test_client_live_axis_spans_elapsed_plus_next_only) -- a span
    # slice, not a per-label off state.
    assert "m-wpg-win-off" not in js
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert "m-wpg-win-off" not in css
    from dashboard_services.matchups import _WPG_WINDOW_LABELS, _wpg_panel_html

    html = _wpg_panel_html()
    for label in _WPG_WINDOW_LABELS:
        assert f"<span>{label}</span>" in html
    assert len(_WPG_WINDOW_LABELS) == 6


def _wpg_js() -> str:
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    wpg = js[js.index("window.brWinGraph = (function"):]
    return wpg[:wpg.index("window.brRzm")]


def test_restore_after_swap_is_instant_no_animation():
    wpg = _wpg_js()
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # The restore paths (transplant adoption AND the fallback rebuild)
    # open with the instant flag; the no-anim guard kills the panel /
    # chevron transitions and the keymark pop while it is on.
    assert "openGraph(el, st, true)" in wpg
    assert "if (instant) el.classList.add('m-wpg--noanim')" in wpg
    assert "transition: none" in css[css.index(".m-wpg--noanim .m-wpg-panel"):css.index(".m-wpg--noanim .m-wpg-keymark")]
    assert ".m-wpg--noanim .m-wpg-keymark" in css
    # The line draw-in is skipped for a no-anim (restored) node.
    assert "!el.classList.contains('m-wpg--noanim')" in wpg
    # The normal user-click open does NOT pass the instant flag, so it
    # keeps the expand animation.
    click = wpg[wpg.index("document.addEventListener('click'"):]
    assert "openGraph(el, st);" in click
    assert "openGraph(el, st, true)" not in click
    # A fallback restore never resurrects a popover.
    assert "st.pinned = null;" in wpg


def test_swap_machinery_transplants_open_graph_panels():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    wpg = _wpg_js()
    # The module keeps per-matchup state in module memory and exposes
    # the stash/restore pair the swap machinery calls.
    assert "var _states = {};" in wpg
    assert "window.brWinGraphStash = stashPanels;" in wpg
    assert "window.brWinGraphRestore = restorePanels;" in wpg
    assert "st.transplanted = true" in wpg
    # Full-root swap: stash before innerHTML is replaced, restore after.
    root_swap = js[js.index("function applyNewRoot"):]
    root_swap = root_swap[:root_swap.index("window.brSwapPageRoot")]
    assert "window.brWinGraphStash(curRoot)" in root_swap
    assert root_swap.index("brWinGraphStash") < root_swap.index("curRoot.innerHTML")
    assert root_swap.index("curRoot.innerHTML") < root_swap.index("brWinGraphRestore")
    # Section swap: same transplant around the unit replacement.
    unit = js[js.index("function swapUnit"):]
    unit = unit[:unit.index("reexecScripts(imported);")]
    assert "window.brWinGraphStash(cur)" in unit
    assert "window.brWinGraphRestore(imported, wpgStash)" in unit
    # Adoption: the transplanted component reuses the surviving state
    # and refreshes numbers only -- the line is never redrawn on swap.
    assert "if (st.transplanted && st.rendered)" in wpg
    assert "refreshNumbers(el, st);" in wpg
    assert "delete _fetchCache[key];" in wpg


def test_section_swap_preserves_open_graph_client_mounts():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    swap = js[js.index("window.brSwapChangedSections"):]
    swap = swap[:swap.index("window.brSectionSwapBlockedRoot") if "window.brSectionSwapBlockedRoot" in swap else len(swap)]
    preserved = js[js.index("function preserved(el)"):]
    preserved = preserved[:preserved.index("var active = document.activeElement;")]
    # The open graph's chart/popover/legend mounts are preserved in a
    # section swap (their fresh shells are empty, so nothing is
    # withheld); the win bar and scores around them swap normally.
    assert "el.classList.contains('m-wpg-chart')" in preserved
    assert "el.classList.contains('m-wpg-pop')" in preserved
    assert "el.classList.contains('m-wpg-legend')" in preserved
    assert "el.closest('[data-wpg].is-open')" in preserved
    assert "wpgLegendShell" in js


def test_line_path_is_smoothed_curves_markers_stay_raw():
    wpg = _wpg_js()
    # The line is built by the Catmull-Rom smoothing path builder with
    # cubic curve commands -- not the old monotone path and not a
    # polyline of straight segments.
    assert "function smoothPath(pts, h)" in wpg
    assert "var line = smoothPath(pts, h);" in wpg
    assert "monoPath" not in wpg
    smooth = wpg[wpg.index("function smoothPath(pts, h)"):]
    smooth = smooth[:smooth.index("function fmtTime")]
    assert "'C'" in smooth or '"C"' in smooth or "'C' +" in smooth or "+ 'C'" in smooth or "'C' +" in smooth
    assert "clamp" in smooth
    # Key markers and hover points stay on the raw pixel points.
    assert "pts.forEach(function (p, i)" in wpg
    assert "data-wpg-key" in wpg


def test_smooth_path_node_behavior():
    """Behavioral (node): the extracted smoothPath emits cubic curves
    through the true points and never overshoots the plot y-range or
    a segment's own endpoints on a big swing."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    smooth = wpg[wpg.index("function smoothPath(pts, h)"):]
    smooth = smooth[:smooth.index("\n  }\n") + len("\n  }\n")]
    harness = (
        "var PADT = 12, H = 190, PADB = 8;\n" + smooth + r"""
function ys(d){ return (d.match(/-?\d+(?:\.\d+)?/g) || []).map(Number); }
var step = smoothPath([{x:6,y:150},{x:60,y:150},{x:110,y:60},{x:200,y:60},{x:300,y:150}]);
if (step.indexOf('C') === -1) process.exit(2);
if (step.indexOf('L') !== -1) process.exit(3);
if (step.indexOf('M6,150') !== 0) process.exit(4);
if (!/,150$/.test(step.replace(/\s+$/,'')) && step.lastIndexOf('300,150') === -1) process.exit(5);
var nums = ys(step);
for (var i = 1; i < nums.length; i += 2) {
  if (nums[i] < 12 || nums[i] > 182) process.exit(6);
}
var swing = smoothPath([{x:6,y:178},{x:100,y:14},{x:200,y:178}]);
var sn = ys(swing);
for (var j = 1; j < sn.length; j += 2) {
  if (sn[j] < 12 || sn[j] > 182) process.exit(7);
}
process.exit(0);
"""
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "smooth_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


def test_key_popover_grows_with_content():
    import re

    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = re.findall(r"\.m-wpg-pop--key \{(.*?)\}", css, re.S)
    # No height at all on the key popover (desktop or mobile): it is
    # pure content height, matching the approved mock. A fixed height
    # made long play text spill past the card's bottom edge, and a
    # min-height floor left dead space under short content.
    for r in rules:
        assert "height:" not in r


# ── follow-ups: blank chart after hub refresh, def label side, legend ──
# (Kaedon 2026-12-17, phone screenshot: panel open, labels + legend
# visible, chart mount empty; "SF ON DEFENSE" left-aligned over the
# right player's right-aligned stats; duplicate team names in legend)

def test_chart_needs_render_node_behavior():
    """Behavioral (node): the render decision openGraph makes for a
    replacement node. The screenshot state is rendered=true on the
    surviving state + a fresh panel whose chart mount has no SVG:
    the old code trusted rendered and never re-rendered, leaving the
    panel open with an empty chart. The transplant case (mount
    already holds the live SVG) must NOT re-render."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    fn = wpg[wpg.index("function chartNeedsRender(panel, st)"):]
    fn = fn[:fn.index("\n  }\n") + len("\n  }\n")]
    harness = fn + r"""
function panelWith(svg) {
  var mount = { querySelector: function (sel) { return svg; } };
  return { querySelector: function (sel) {
    return sel === '.m-wpg-chart' ? mount : null; } };
}
var SVG = {};
// Never rendered: render.
if (chartNeedsRender(panelWith(null), { rendered: false }) !== true) process.exit(2);
// THE SCREENSHOT STATE: state rendered into a discarded node, the
// replacement panel's chart mount is empty: must render.
if (chartNeedsRender(panelWith(null), { rendered: true }) !== true) process.exit(3);
// Transplant: the live SVG is already in this panel: no redraw.
if (chartNeedsRender(panelWith(SVG), { rendered: true }) !== false) process.exit(4);
// No panel at all: nothing to render into.
if (chartNeedsRender(null, { rendered: true }) !== false) process.exit(5);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "needs_render_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


def test_blank_chart_after_refresh_is_healed():
    wpg = _wpg_js()
    # openGraph renders via the per-node decision, not the state's
    # rendered flag alone.
    assert "if (chartNeedsRender(panel, st))" in wpg
    # The fallback restore (any replacement the transplant missed, e.g.
    # the Weekly Hub's own innerHTML re-renders in weekly_hub_page.py,
    # which never call brWinGraphStash/Restore) also refreshes the
    # legend numbers after rebuilding, like the transplant path does.
    init = wpg[wpg.index("function initComponent(el)"):]
    init = init[:init.index("function initAll")]
    assert "openGraph(el, st, true); refreshNumbers(el, st);" in init
    # Stash/restore cover swap units INSIDE the component too (panel /
    # stage replacements), not only units at or above the host.
    assert wpg.count("scope.closest('[data-wpg]')") >= 2
    assert "hosts.indexOf(anc) === -1" in wpg
    # Self-heal: a mutation pass that finds an open component whose
    # chart mount lost its SVG re-renders it instead of leaving the
    # panel blank.
    assert "function healOpenGraphs()" in wpg
    heal = wpg[wpg.index("function healOpenGraphs()"):]
    heal = heal[:heal.index("if (typeof MutationObserver")]
    assert "chart.querySelector('svg')" in heal
    assert "renderChart(el, st);" in heal
    observer = wpg[wpg.index("new MutationObserver"):]
    assert "healOpenGraphs();" in observer


def test_legend_row_is_percentages_only():
    from dashboard_services.matchups import _wpg_panel_html

    html = _wpg_panel_html()
    # Percentages stay (left % left, right % right); the team names
    # are gone -- the matchup header directly below the panel already
    # shows them big with usernames and records.
    assert "data-wpg-leg-l" in html and "data-wpg-leg-r" in html
    assert "wpg-leg-name" not in html
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # Nothing else may depend on the removed name spans: the legend
    # updater no longer writes them and the dead CSS rule is gone.
    assert "data-wpg-leg-name" not in js
    assert ".m-wpg-leg-name" not in css


def test_on_defense_label_aligns_with_player_side():
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # The right player's drive-bar mount is a .mb-fld-span-r grid
    # sibling of his cell, NOT inside .mb-cell-r (matchups.py renders
    # left_fld/right_fld as direct .mb-row children), so the def label
    # rule must key off the span class the same way the stat row keys
    # off .mb-stat-row.mb-cell-r -- otherwise the right label paints
    # left over right-aligned stat lines.
    rule_at = css.index(".mb-fld-span-r .mb-fld-def")
    rule = css[css.rindex("}", 0, rule_at) + 1:css.index("}", rule_at)]
    assert "text-align: right" in rule
    src = (_ROOT / "dashboard_services" / "matchups.py").read_text(encoding="utf-8")
    assert "mb-fld mb-fld-span-r" in src
    assert "mb-fld mb-fld-span-l" in src


# ── fixed 0-100 layout: aligned inset, taller chart, open hides H2H ──
# (Kaedon 2026-12-18: chose the mock's Fixed variant -- no dynamic
# zoom. The plot's edges align with the team names below, the chart
# is taller on mobile, and while a card's graph is open on mobile its
# H2H lines and odds line hide so the chart gets their room. Desktop
# refinements, same day: the open graph was way too big on desktop,
# so the rendered height is capped there, and the H2H / odds hide is
# mobile only -- on desktop both stay visible with the graph open.)

def test_fixed_domain_zero_side_pads_and_taller_plot():
    wpg = _wpg_js()
    # Geometry line: taller 640x400 plot (the approved mock's
    # ~340x214 aspect) with zero side pads, so x=0 and x=6 land on
    # the SVG's own edges.
    assert "var W = 640, H = 400, PADL = 0, PADR = 0, PADT = 12, PADB = 8;" in wpg
    # The domain stays FIXED 0-100: yPix maps probability directly
    # onto the plot and the gridlines sit at the fixed quartiles.
    # No domain fitting / zoom machinery may creep back in.
    assert "function yPix(prob, h) { return PADT + (1 - prob) * ((h || H) - PADT - PADB); }" in wpg
    assert "[0.25, 0.5, 0.75]" in wpg
    assert "computeDomain" not in wpg
    assert "PADL = 6" not in wpg and "H = 190" not in wpg


def test_fixed_domain_node_behavior():
    """Behavioral (node): with the module's real geometry constants,
    xPix spans the full SVG width edge to edge and yPix is the fixed
    0-100 mapping (1.0 at the top pad, 0.0 at the baseline, 0.5 dead
    centre) -- the Fixed variant, no fitted domain."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    geo = wpg[wpg.index("var W = 640"):wpg.index(";", wpg.index("var W = 640")) + 1]
    fns = wpg[wpg.index("function xPix(x, units)"):]
    fns = fns[:fns.index("function fmtTime")]
    harness = geo + "\n" + fns + r"""
if (xPix(0) !== 0) process.exit(2);
if (xPix(6) !== W) process.exit(3);
if (xPix(7, 7) !== W) process.exit(8);
if (xPix(6, 7) >= W) process.exit(9);
if (yPix(1) !== PADT) process.exit(4);
if (yPix(0) !== H - PADB) process.exit(5);
if (Math.abs(yPix(0.5) - (PADT + (H - PADT - PADB) / 2)) > 0.001) process.exit(6);
if (H !== 400 || W !== 640) process.exit(7);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "fixed_geo_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


def test_graph_rows_carry_no_extra_side_inset():
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # Stage, window labels and legend carry no horizontal padding of
    # their own. The only side inset left is .m-head's own 12px --
    # the same inset the team-name rows (.m-espn-teams, no padding of
    # its own inside the head) sit at -- so the line's edges align
    # vertically with the team names.
    assert "padding: 4px 0 0" in _css_rule(css, ".m-wpg-stage")
    assert "padding: 4px 0 0" in _css_rule(css, ".m-wpg-windows")
    assert "padding: 2px 0 10px" in _css_rule(css, ".m-wpg-legend")
    assert "padding: 10px 12px" in _css_rule(css, ".m-head")
    # First and last window labels sit flush with the plot edges;
    # the middle labels stay centred over their windows.
    assert "text-align: left" in _css_rule(css, ".m-wpg-windows span:first-child")
    assert "text-align: right" in _css_rule(css, ".m-wpg-windows span:last-child")


def test_open_graph_hides_h2h_and_odds_line_on_same_card():
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # One rule, scoped by :has to the .m-head whose own graph is open
    # (never page-wide): every home of the H2H lines plus the odds
    # line hide while the graph is open and return when it closes.
    for sel in (".m-espn-badges-c", ".m-espn-h2h", ".m-h2h-under", ".m-line"):
        assert f".m-head:has(.m-wpg.is-open) {sel}" in css
    block = css[css.index(".m-head:has(.m-wpg.is-open) .m-espn-badges-c"):]
    block = block[:block.index("}")]
    assert "display: none" in block
    # MOBILE ONLY (Kaedon 2026-12-18): exactly one copy of the hide
    # rule exists, and it sits INSIDE the (max-width: 640px) block --
    # on desktop the H2H lines and odds line stay visible with the
    # graph open. Brace depth from the media opener to the rule
    # proves the nesting.
    assert css.count(".m-head:has(.m-wpg.is-open) .m-espn-badges-c") == 1
    rule_at = css.index(".m-head:has(.m-wpg.is-open) .m-espn-badges-c")
    media_at = css.rindex("@media (max-width: 640px)", 0, rule_at)
    between = css[media_at:rule_at]
    assert between.count("{") - between.count("}") >= 1
    # The hidden blocks are real markup in the same head the component
    # renders into (matchups.py slide template / line renderer).
    src = (_ROOT / "dashboard_services" / "matchups.py").read_text(encoding="utf-8")
    assert 'class="m-espn-h2h"' in src
    assert "m-h2h-under" in src
    assert 'class=\\"m-line\\"' in src


def test_desktop_height_cap_wiring():
    wpg = _wpg_js()
    # The cap constant and the render-time chooser keyed to the same
    # 640px breakpoint the card CSS uses.
    assert "var DESKTOP_H_CAP = 230;" in wpg
    assert "window.matchMedia('(max-width: 640px)').matches" in wpg
    # renderChart picks the height for THIS render, stores it on the
    # state, and builds the viewBox + hit rect from it -- so the
    # rendered height, the line geometry and the scrub math agree.
    assert "var h = chartHeight(chart);" in wpg
    assert "st.H = h;" in wpg
    assert "'<svg viewBox=\"0 0 ' + W + ' ' + h + '\"" in wpg
    assert "var scaleY = stageH / (st.H || H);" in wpg
    # No aspect-distorting stretch anywhere in the module.
    assert "preserveAspectRatio" not in wpg


def test_desktop_height_cap_node_behavior():
    """Behavioral (node): chartHeight keeps the approved tall 400
    viewBox at phone widths, and on desktop picks a viewBox height
    whose RENDERED height (container width x h / W) stays at the
    230px cap, with a 120 floor for ultra-wide containers; yPix with
    an explicit height maps the fixed 0-100 domain onto that height."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    geo = wpg[wpg.index("var W = 640"):wpg.index(";", wpg.index("var W = 640")) + 1]
    cap = wpg[wpg.index("var DESKTOP_H_CAP"):wpg.index(";", wpg.index("var DESKTOP_H_CAP")) + 1]
    fns = wpg[wpg.index("function chartHeight"):]
    fns = fns[:fns.index("function fmtTime")]
    harness = geo + "\n" + cap + "\n" + fns + r"""
var MOBILE = false;
var window = { matchMedia: function () { return { matches: MOBILE }; } };
// Phone width: tall approved plot, untouched by the cap.
MOBILE = true;
if (chartHeight({ clientWidth: 366 }) !== 400) process.exit(2);
MOBILE = false;
// Desktop card ~700px wide: rendered height lands on the cap.
var h700 = chartHeight({ clientWidth: 676 });
if (Math.abs(676 * h700 / W - 230) > 1) process.exit(3);
// Wider desktop card: same rendered cap, shorter viewBox.
var hWide = chartHeight({ clientWidth: 976 });
if (Math.abs(976 * hWide / W - 230) > 1) process.exit(4);
if (!(hWide < h700 && h700 < 400)) process.exit(5);
// Unknown container width falls back to the cap itself.
if (chartHeight({ clientWidth: 0 }) !== 230) process.exit(6);
if (chartHeight(null) !== 230) process.exit(7);
// Ultra-wide: the viewBox height never drops below the 120 floor.
if (chartHeight({ clientWidth: 2400 }) !== 120) process.exit(8);
// yPix honours an explicit height: fixed domain on the capped plot.
if (yPix(1, h700) !== PADT) process.exit(9);
if (yPix(0, h700) !== h700 - PADB) process.exit(10);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "desktop_cap_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


# ── scrub readouts: popover only, top chip removed (Kaedon 2026-12-18)
# On scrub, THREE places used to update to the hovered point: the top
# ride chip, the popover, and the bottom corner percentages. Rulings:
# only the popover shows the hovered point, the corners are the "now"
# readout and stay on the latest point for the whole scrub, and the
# top chip is not necessary at all -- it is removed entirely (the
# current percentages live in the corners and the card header).

def test_scrub_updates_popover_only_chip_removed_corners_stay_current():
    wpg = _wpg_js()
    show = wpg[wpg.index("function showPop(el, st, pixPoint)"):]
    show = show[:show.index("function nearestPix")]
    # The hovered point still drives the popover itself (its time,
    # team rows and score line are built from p inside showPop).
    assert "m-wpg-pop-time" in show
    assert "m-wpg-pop-score" in show
    # showPop must never write the bottom corner legend: no
    # updateLegend call in the hover path at all. renderChart,
    # refreshNumbers and hidePop own the corners and always feed
    # them the latest point.
    assert "updateLegend" not in show
    # The top ride chip is GONE: no element, no writes to it anywhere
    # in the client module, and no CSS rule for it.
    assert "m-wpg-ride" not in wpg
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".m-wpg-ride" not in css
    # hidePop still pins the corners back to the last point.
    hide = wpg[wpg.index("function hidePop(el, st)"):]
    hide = hide[:hide.index("function showPop")]
    assert "updateLegend(el, st, st.pix[st.pix.length - 1].src)" in hide
    # A numbers refresh updates the corners even mid-hover (they are
    # the now readout; the old !st.pinned guard existed only because
    # showPop used to drive them to the hovered point).
    assert "if (!st.pinned) updateLegend" not in wpg
    assert "updateLegend(el, st, body.points[body.points.length - 1]);" in wpg


def test_showpop_node_behavior_popover_only():
    """Behavioral (node): the real showPop, run against a fake DOM,
    writes the HOVERED point into the popover, creates NO top chip
    element (it was removed entirely), and never touches the corner
    legend elements at all."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    body = wpg[wpg.index("function esc(s)"):]
    body = body[:body.index("function nearestPix")]
    harness = (
        "var W = 640, H = 400;\n"
        "var window = {};\n"
        "var document = { createElement: function () { return "
        "{ className: '', textContent: '', style: {} }; } };\n"
        + body + r"""
var pop = { innerHTML: '', className: '', hidden: true, offsetWidth: 180, offsetHeight: 90,
  style: { setProperty: function () {} }, classList: { toggle: function () {} } };
var stage = { clientWidth: 640, clientHeight: 400, _added: 0,
  querySelector: function () { return null; },
  appendChild: function (n) { this._added += 1; } };
var legL = { textContent: 'NOWL' }, legR = { textContent: 'NOWR' };
var el = { querySelector: function (sel) {
  if (sel === '.m-wpg-pop') return pop;
  if (sel === '.m-wpg-stage') return stage;
  if (sel === '[data-wpg-leg-l]') return legL;
  if (sel === '[data-wpg-leg-r]') return legR;
  return null; } };
var lastSrc = { left_prob: 0.30, ts: 1760000000, left_pts: 40, right_pts: 55 };
var st = { el: el, svg: null, H: 400, pinned: null,
  data: { teams: { left: { name: 'Lefties' }, right: { name: 'Righties' } } },
  pix: [{ src: { left_prob: 0.5, ts: 1759900000, left_pts: 0, right_pts: 0 } }, { src: lastSrc }] };
var hovered = { x: 100, y: 200, src: { left_prob: 0.08, ts: 1760000000, left_pts: 10.4, right_pts: 21.84, key: null } };
showPop(el, st, hovered);
// Popover shows the HOVERED point: 8% / 92% and its score line.
if (pop.hidden !== false) process.exit(2);
if (pop.innerHTML.indexOf('8%') === -1) process.exit(3);
if (pop.innerHTML.indexOf('92%') === -1) process.exit(4);
if (pop.innerHTML.indexOf('10.40') === -1) process.exit(5);
// No top chip is created or appended during the hover any more.
if (stage._added !== 0) process.exit(6);
// Bottom corners were never written by the hover path.
if (legL.textContent !== 'NOWL') process.exit(8);
if (legR.textContent !== 'NOWR') process.exit(9);
process.exit(0);
"""
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "pop_only_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


# ── close-before-paint race + scrub/PTR hardening (Kaedon 2026-12-19) ────
# Phone screenshot: he opened the graph and closed it before it painted
# in, and the chart, window labels and legend ghosted over the player
# rows below the collapsed panel. Two races caused it: (1) a tap while
# the series fetch was still in flight was treated as a second OPEN, so
# the graph painted after he had already backed out; (2) the expand's
# settle signals (transitionend + 550ms fallback) were not close-aware,
# so a settle landing after a fast close re-added .m-wpg--settled to
# the closed component, un-clipping its panel inner. Plus the PTR half:
# scrubbing the graph at the top of the hub armed pull-to-refresh.

def test_second_tap_before_paint_cancels_the_pending_open():
    wpg = _wpg_js()
    click = wpg[wpg.index("document.addEventListener('click'"):]
    click = click[:click.index("// Tapping anywhere outside")]
    # A tap while an open is in flight cancels it instead of queueing
    # a second open, and the fetch callback re-checks the intent and
    # its sequence before painting anything.
    assert "if (st.pendingOpen) { closeGraph(el); return; }" in click
    assert "if (!st.pendingOpen || st.openSeq !== seq) return;" in click
    # closeGraph itself cancels the intent and invalidates in-flight
    # open callbacks.
    close = wpg[wpg.index("function closeGraph(el)"):]
    close = close[:close.index("\n  }\n") + len("\n  }\n")]
    assert "st.pendingOpen = false;" in close
    assert "st.openSeq = (st.openSeq || 0) + 1;" in close


def test_settle_signals_never_land_on_a_closed_graph():
    wpg = _wpg_js()
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    # The settle callback itself refuses to mark a closed component.
    assert "if (!el.classList.contains('is-open')) return;" in wpg
    # closeGraph disarms both settle signals (timer + transitionend).
    assert "function clearSettle(el, st)" in wpg
    close = wpg[wpg.index("function closeGraph(el)"):]
    close = close[:close.index("\n  }\n") + len("\n  }\n")]
    assert "clearSettle(el, st);" in close
    # CSS belt-and-braces: a closed component's panel inner is clipped
    # even if a settled class somehow lingers on it.
    rule = _css_rule(css, ".m-wpg:not(.is-open) .m-wpg-panel-in")
    assert "overflow: hidden" in rule
    # The draw-in frame also bails when the graph closed before it
    # painted, instead of animating into the collapsed panel.
    assert "lineEl.style.strokeDasharray = 'none';" in wpg


def test_ptr_never_arms_from_inside_the_graph_stage():
    js = (_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ptr = js[js.index("/* br-ptr:start */"):js.index("/* br-ptr:end */")]
    # The scrub surface is a hard touchstart block in blockedTarget
    # (behavioral coverage: case 35 of the PTR node harness).
    blocked = ptr[ptr.index("function blockedTarget(node)"):]
    blocked = blocked[:blocked.index("\n  }\n") + len("\n  }\n")]
    assert "m-wpg-stage|m-wpg-chart" in blocked


def test_scrolling_matchups_closes_the_graph():
    wpg = _wpg_js()
    # Capture-phase scroll listener (scroll does not bubble) scoped
    # to matchup carousel tracks, rAF-throttled per track.
    assert "document.addEventListener('scroll', function (ev) {" in wpg
    assert "t.classList.contains('m-track')" in wpg
    assert "__brWpgScrollRaf" in wpg
    # The close decision: any open graph whose slide is not the
    # track's nearest slide closes; the visible slide's graph stays.
    fn = wpg[wpg.index("function closeGraphsOffSlide(track)"):]
    fn = fn[:fn.index("\n  }\n") + len("\n  }\n")]
    assert "Math.abs(s.offsetLeft - track.scrollLeft)" in fn
    assert "host.closest('.m-slide') !== slides[idx]" in fn
    assert "closeGraph(host);" in fn


def test_close_graphs_off_slide_node_behavior():
    """Behavioral (node): extracted closeGraphsOffSlide with a fake
    track. The graph on the nearest slide stays open; a graph on any
    other slide closes; a snap-back scroll (nearest unchanged) closes
    nothing."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    fn = wpg[wpg.index("function closeGraphsOffSlide(track)"):]
    fn = fn[:fn.index("\n  }\n") + len("\n  }\n")]
    harness = fn + r"""
var closed = [];
function closeGraph(host) { closed.push(host._name); }
function slide(off) { return { offsetLeft: off }; }
function host(name, itsSlide) {
  return { _name: name, closest: function () { return itsSlide; } };
}
var s0 = slide(0), s1 = slide(400), s2 = slide(800);
var g0 = host('g0', s0), g1 = host('g1', s1);
var track = {
  scrollLeft: 0,
  querySelectorAll: function (sel) {
    return sel === '.m-slide' ? [s0, s1, s2] : [g0, g1];
  },
};
// On slide 0: only the slide-1 graph closes.
closeGraphsOffSlide(track);
if (closed.join(',') !== 'g1') process.exit(2);
// Scrolled to slide 1: now the slide-0 graph closes.
closed = [];
track.scrollLeft = 410;
closeGraphsOffSlide(track);
if (closed.join(',') !== 'g0') process.exit(3);
// Snap-back territory (nearest is still slide 1): same result, the
// slide-1 graph is never closed by its own carousel settling.
closed = [];
track.scrollLeft = 380;
closeGraphsOffSlide(track);
if (closed.join(',') !== 'g0') process.exit(4);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "off_slide_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


def test_close_graphs_off_slide_ignores_carousel_restore():
    """Behavioral (node): a carousel-view restore stamps the track
    (__brCarouselRestoredAt); while that stamp is fresh,
    closeGraphsOffSlide is a no-op even if the track momentarily reads
    an early slide as nearest -- the restore's own scroll must never
    close the graph that was just transplanted onto the viewed slide
    (Kaedon 2026-12-21). Once the stamp is stale, the normal
    off-slide close applies again."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    fn = wpg[wpg.index("function closeGraphsOffSlide(track)"):]
    fn = fn[:fn.index("\n  }\n") + len("\n  }\n")]
    harness = fn + r"""
var closed = [];
function closeGraph(host) { closed.push(host._name); }
function slide(off) { return { offsetLeft: off }; }
function host(name, itsSlide) {
  return { _name: name, closest: function () { return itsSlide; } };
}
var s0 = slide(0), s1 = slide(400);
var g1 = host('g1', s1);
var track = {
  scrollLeft: 0,
  __brCarouselRestoredAt: Date.now(),
  querySelectorAll: function (sel) {
    return sel === '.m-slide' ? [s0, s1] : [g1];
  },
};
// Mid-restore: nearest reads slide 0, but the stamp is fresh, so the
// slide-1 graph must NOT close.
closeGraphsOffSlide(track);
if (closed.length !== 0) process.exit(2);
// Stamp stale: the same geometry closes the off-slide graph as usual.
closed = [];
track.__brCarouselRestoredAt = Date.now() - 10000;
closeGraphsOffSlide(track);
if (closed.join(',') !== 'g1') process.exit(3);
// No stamp at all (ordinary user scroll): closes as usual.
closed = [];
delete track.__brCarouselRestoredAt;
closeGraphsOffSlide(track);
if (closed.join(',') !== 'g1') process.exit(4);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "off_slide_restore_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Saturday window (Kaedon 2026-12-19) ───────────────────────────────────
# Late-season Saturday slates are regular, but window_for_ts bucketed
# Saturday to None, so a Saturday game's plays were dropped from the
# series whole: its points never banked and its players read as
# not-started in every recompute. Now Saturday takes its own window
# after Thursday (shifting Sun/Mon by one) ONLY in a series whose
# slate actually has a Saturday game, and the label list travels with
# the series so the client shows the Saturday label only then.

def test_window_buckets_saturday_only_with_saturday_slate():
    # 2026-09-26 is a Saturday.
    assert wpg.window_for_ts(_ts(26, 17, 0), has_sat=True) == 2
    assert wpg.window_for_ts(_ts(26, 17, 0)) is None
    assert wpg.window_for_ts(_ts(26, 17, 0), has_sat=False) is None
    # With a Saturday window, Sunday and Monday shift by one.
    assert wpg.window_for_ts(_ts(27, 13, 5), has_sat=True) == 3
    assert wpg.window_for_ts(_ts(27, 16, 30), has_sat=True) == 4
    assert wpg.window_for_ts(_ts(27, 20, 20), has_sat=True) == 5
    assert wpg.window_for_ts(_ts(28, 20, 15), has_sat=True) == 6
    # Thursday never moves.
    assert wpg.window_for_ts(_ts(24, 20, 15), has_sat=True) == 1


def test_series_with_saturday_game_banks_points_and_shifts_axis():
    sat_game = "20260926_KC@BUF"
    plays = [
        _play("s1", 1, _ts(26, 17, 2), "1", "13:00", "LRB", "Left RB", "KC",
              {"carries": 1, "rush_yds": 10, "rush_td": 1}, is_td=True),
        _play("u1", 2, _ts(27, 13, 5), "1", "13:00", "LQB", "Left QB", "KC",
              {"pass_yds": 5, "pass_cmp": 1, "pass_att": 1}),
    ]
    plays[0]["game_id"] = sat_game
    out = _series(plays)
    assert out is not None
    # The axis carries the Saturday window and label.
    assert out["windows"] == wpg.WINDOWS_SAT
    assert out["axis_units"] == 7
    pts = out["points"]
    # The Saturday TD is a real series point in window 2, with its
    # points banked (before the fix this play vanished entirely).
    sat_pts = [p for p in pts if p["window"] == 2]
    assert sat_pts and sat_pts[0]["left_pts"] == pytest.approx(7.0)
    # The Sunday 1 PM play lands in the shifted window 3.
    assert any(p["window"] == 3 for p in pts)
    # The terminal flat point spans the full 7-unit axis.
    assert pts[-1]["x"] == pytest.approx(7.0)


def test_series_without_saturday_keeps_six_window_axis():
    out = _series(_comeback_plays())
    assert out is not None
    assert out["windows"] == wpg.WINDOWS
    assert out["axis_units"] == 6
    assert out["points"][-1]["x"] == pytest.approx(6.0)


def test_client_uses_series_axis_and_labels():
    wpg_js = _wpg_js()
    # The x scale comes from the series' axis_units, not a fixed 6;
    # a live render maps points through the display span derived
    # from it (elapsed + next window), never a hardcoded span.
    assert "function xPix(x, units)" in wpg_js
    assert "xPix(p.x, dispUnits)" in wpg_js
    assert "st.data.axis_units" in wpg_js
    # The label row is rewritten from the series' own labels, so the
    # Saturday label appears only when the series carries it.
    assert "function syncWindowLabels(el, st)" in wpg_js
    assert "st.data.windows" in wpg_js
    assert "row.dataset.wpgLabels" in wpg_js


# ── axis span = elapsed + next window, key snap, open-on-latest ──
# Kaedon 2026-12-20: the full-week axis squeezed elapsed play into
# the left ~40% and stacked the newest key plays within ~20px, so
# the latest key moment could not be scrubbed to. Approved fix: the
# live plot spans elapsed windows plus the NEXT upcoming window
# (empty), scrubbing snaps to a key play only within a narrow
# radius, and a user open lands on the most recent key play's
# popover. A key play stepper was explicitly rejected: none exists.

def test_client_live_axis_spans_elapsed_plus_next_only():
    wpg_js = _wpg_js()
    # The display span derives from the server's elapsed_windows
    # (whose last entry is the next window) for live graphs only;
    # final graphs keep the full axis_units span.
    assert "var dispUnits = st.data && st.data.live" in wpg_js
    assert "Math.min(units, maxElapsed + 1)" in wpg_js
    assert "st.dispUnits = dispUnits;" in wpg_js
    # Labels slice to the same span: windows beyond the next one do
    # not even label on a live graph.
    assert "labels.slice(0, st.dispUnits)" in wpg_js
    # A numbers refresh maps its hover points through the SAME span
    # the painted line uses, so scrub stays registered to the line.
    assert "xPix(p.x, st.dispUnits || st.units)" in wpg_js


def test_no_key_play_stepper_anywhere():
    wpg_js = _wpg_js()
    assert "stepper" not in wpg_js.lower()
    assert "Key play 3 of 3" not in wpg_js


def test_open_lands_on_latest_key_play_popover():
    wpg_js = _wpg_js()
    assert "function latestKeyPix(st)" in wpg_js
    open_fn = wpg_js[wpg_js.index("function openGraph(el, st, instant)"):]
    open_fn = open_fn[:open_fn.index("function clearSettle")]
    # The auto-pop sits AFTER the instant-restore early return, so a
    # swap restore never resurrects a popover; only a user open (the
    # non-instant path) shows the latest key play, and only when no
    # popover is already pinned.
    auto = open_fn.index("latestKeyPix(st)")
    assert open_fn.index("if (instant)") < auto
    assert "if (!st.pinned)" in open_fn
    assert "showPop(el, st, latestKey)" in open_fn


def test_key_snap_node_behavior():
    """Behavioral (node): the real scrubPix/keySnapPix. A touch
    within 10 screen px of a key marker lands on the key play even
    when an ordinary point is nearer; outside the radius the
    ordinary nearest point wins, so intermediate points (and their
    percentages-only popover) stay reachable."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg_js = _wpg_js()
    fns = wpg_js[wpg_js.index("function nearestPix"):]
    fns = fns[:fns.index("function wireScrub")]
    harness = "var W = 640, H = 400;\n" + fns + r"""
// Chart renders 320 screen px wide: 1 screen px = 2 viewBox units,
// so the 10px snap radius is 20 viewBox units.
var st = {
  svg: { getBoundingClientRect: function () { return { left: 0, width: 320 }; } },
  pix: [
    { x: 100, y: 200, src: { key: null } },
    { x: 190, y: 160, src: { key: { text: 'TD' } } },
    { x: 205, y: 150, src: { key: null } },
    { x: 420, y: 220, src: { key: null } },
  ],
};
// clientX 100 -> viewBox x 200: the ordinary point at 205 is nearer
// than the key at 190, but 10 units is inside the snap radius.
if (scrubPix(st, 100) !== st.pix[1]) process.exit(2);
// clientX 30 -> x 60: far from the key (130 > 20), nearest ordinary.
if (scrubPix(st, 30) !== st.pix[0]) process.exit(3);
// clientX 108 -> x 216: the ordinary point at 205 is nearer, and the
// key at 190 is 26 units = 13 screen px away, outside the narrowed
// 10px radius (it would have snapped under the old 24px radius).
if (scrubPix(st, 108) !== st.pix[2]) process.exit(7);
// clientX 210 -> x 420: an intermediate ordinary point far from any
// key marker stays exactly itself.
if (scrubPix(st, 210) !== st.pix[3]) process.exit(4);
// The latest key helper finds the only key point.
if (latestKeyPix(st) !== st.pix[1]) process.exit(5);
if (KEY_SNAP_PX !== 10) process.exit(6);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "key_snap_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


# ── endpoint payload shape + cache TTLs (Kaedon 2026-12-28) ──────────
# The key-play popover's "+x.x%" delta never rendered: the client
# gates it on p.swing != null, the series records a swing per point,
# but the endpoint rebuilt each point WITHOUT the swing field, so
# the payload never carried it. And final graphs were rebuilt after
# the same 45s cache as live ones, feeding the slow open.

def test_endpoint_points_carry_swing_for_key_delta(monkeypatch):
    client = _win_graph_client(monkeypatch, _comeback_plays())
    body = client.get(_URL).get_json()
    assert body["available"] is True
    # The payload shape itself: every point carries its swing, not
    # just a string-presence check on the handler source.
    assert all("swing" in p for p in body["points"])
    keys = [p for p in body["points"] if p.get("key")]
    assert keys
    bomb = [p for p in keys if p["key"]["name"] == "Left WR"][0]
    # A key play cleared the 5% bar on its recorded play-points-only
    # swing; for the left team's bomb that swing is positive, which
    # is exactly the delta the popover renders beside its new %.
    assert bomb["swing"] is not None
    assert bomb["swing"] >= 0.05


def _final_win_graph_client(monkeypatch):
    """The endpoint harness with every starter's game final."""
    import routes.user_pages_bp as bp

    client = _win_graph_client(monkeypatch, _comeback_plays())

    def fake_matchups(platform, league_id, season, week, ctx):
        left = {"roster_id": "1", "name": "Left Team", "starters": LEFT}
        right = {"roster_id": "2", "name": "Right Team", "starters": RIGHT}
        statuses = {p["pid"]: "final" for p in LEFT + RIGHT}
        return ([{"left": left, "right": right}], statuses, PROJ)

    monkeypatch.setattr(bp, "_build_live_matchups", fake_matchups)
    bp._WIN_GRAPH_CACHE.clear()
    return client, bp


def test_endpoint_final_graph_cached_for_hours(monkeypatch):
    client, bp = _final_win_graph_client(monkeypatch)
    body = client.get(_URL).get_json()
    assert body["available"] is True
    assert body["live"] is False
    (key, entry), = bp._WIN_GRAPH_CACHE.items()
    ts, cached, ttl = entry
    assert ttl == bp._WIN_GRAPH_FINAL_TTL_S
    assert ttl > 3600
    # An hour later the entry is far past the live TTL but inside
    # the final one: the cached body is served even though the play
    # store now returns nothing (no rebuild is paid on reopen).
    bp._WIN_GRAPH_CACHE[key] = (ts - 3600, cached, ttl)
    monkeypatch.setattr(
        "utils.scorezone_store.get_plays_for_pids", lambda *a, **k: [])
    body2 = client.get(_URL).get_json()
    assert body2["available"] is True
    assert body2["points"] == body["points"]


def test_endpoint_live_graph_cache_keeps_brief_ttl(monkeypatch):
    import routes.user_pages_bp as bp

    client = _win_graph_client(monkeypatch, _comeback_plays())
    body = client.get(_URL).get_json()
    assert body["available"] is True
    assert body["live"] is True
    (key, entry), = bp._WIN_GRAPH_CACHE.items()
    ts, cached, ttl = entry
    assert ttl == bp._WIN_GRAPH_TTL_S == 45
    # Sixty seconds on, a live entry is stale and rebuilt; with an
    # empty play store the rebuild honestly reports unavailable.
    bp._WIN_GRAPH_CACHE[key] = (ts - 60, cached, ttl)
    monkeypatch.setattr(
        "utils.scorezone_store.get_plays_for_pids", lambda *a, **k: [])
    body2 = client.get(_URL).get_json()
    assert body2["available"] is False


# ── instant open + live prefetch (Kaedon 2026-12-28) ─────────────────
# The graph "took a long time to be usable and opened with a delay":
# the click used to sit on the win bar until the series fetch
# resolved. Now the panel expands into a loading state on the click
# itself, and live components prefetch their series when their
# slide enters the viewport (the final components already did).

def test_click_opens_panel_immediately_in_loading_state():
    wpg = _wpg_js()
    css = (_ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert "function openLoading(el, st)" in wpg
    loading = wpg[wpg.index("function openLoading(el, st)"):]
    loading = loading[:loading.index("\n  }\n") + len("\n  }\n")]
    assert "el.classList.add('is-open', 'm-wpg--loading');" in loading
    # The click expands into the loading state BEFORE the fetch's
    # callback can paint anything.
    click = wpg[wpg.index("document.addEventListener('click'"):]
    assert click.index("openLoading(el, st);") < click.index(
        "ensureData(el, st, function (ok)")
    # Painting the chart drops the loading state, and closing clears
    # it too, so a cancelled load never leaves the class behind.
    open_fn = wpg[wpg.index("function openGraph(el, st, instant)"):]
    assert "el.classList.remove('m-wpg--loading');" in open_fn
    close = wpg[wpg.index("function closeGraph(el)"):]
    close = close[:close.index("\n  }\n") + len("\n  }\n")]
    assert "'m-wpg--loading'" in close
    # The panel carries the loading line; CSS shows it only while
    # the component carries the loading class.
    from dashboard_services.matchups import _wpg_panel_html
    assert 'class="m-wpg-loading"' in _wpg_panel_html()
    rule = _css_rule(css, ".m-wpg--loading .m-wpg-loading")
    assert "display: block" in rule
    base = _css_rule(css, ".m-wpg-loading")
    assert "display: none" in base


def test_live_components_prefetch_series_on_view():
    wpg = _wpg_js()
    init = wpg[wpg.index("function initComponent(el)"):]
    init = init[:init.index("function initAll")]
    # A non-final component fetches in the background when its slide
    # enters the viewport, mirroring the final components' observer
    # (which watches the slide for the same reason).
    assert "watchLive = el.closest('.m-slide')" in init
    assert "ioLive.observe(watchLive);" in init
    assert "ensureData(el, st, function () {});" in init
    # The live observer is registered before the final one, and the
    # fetch routes through ensureData/fetchGraph, whose st.data /
    # _fetchCache dedupe means a viewed slide is never fetched twice.
    assert init.index("ioLive.observe(watchLive);") < init.index(
        "io.observe(watch);")
