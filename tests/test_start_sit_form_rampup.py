"""Ramp-up exemption for the FORM windows (Kaedon, 2026-12-24).

Extends the projection cap's Dec-17 ramp-up exemption to the rest of
the rating's recent windows: a first game back after a real layoff
(2+ missed team games, ``FORM_RAMP_MIN_ABSENCE``) drops out of
recent PPG, last-4 PPG, the usage delta's recent side and the snap
trend in ``data_building.start_score_bundle.derive_start_sit_inputs``,
each window extending back over earlier played weeks to stay
full-size. The game stays in the season averages and the played-game
count. The cap keeps its 1+ line; the form windows hold the higher
one because ramp-up is a multi-week-layoff phenomenon -- a one-week
return at a full workload is real form evidence (the case
tests/test_start_sit_lead_form.py's injury-exit RB pins: out one
week, back at 80% of the snaps for his best game of the season, and
that game stays in his form).

Why: Tee Higgins' Week 16 board line. The cap side was fixed on
2026-12-17, but his form windows still ran over W10/W11/W14/W15 --
the W14 return (71.2% snap share, 6 targets, 7.6 points after
missing Weeks 12-13) counted as a full dud in the last-3, the last-4
blend, the usage delta and the snap trend at once, and his score
landed at 14.02 on a 17.2 projection (WR24) while Rome Odunze, on
clean windows, scored 16.84 on a 13.8 projection. With the return
game out of the windows (and W15's full return game -- 8 targets,
21.6 points -- in), his inputs read season 17.7 / recent 15.2 /
last-4 16.4 and the same legs score him ~16.4 before the small
residual factors: the neighborhood of his projection rank, not a
gift -- his usage delta stays negative, because his target volume
genuinely dipped around the absence.

The exemption is symmetric and absence-keyed, never name-keyed: a
return game that went OFF also leaves the windows (it is not role
evidence either way, the line the cap already drew), and a player
with no layoff in his lookback -- still slumping, or steadily
producing -- derives byte-identical inputs to before.
"""
import json

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from utils.start_sit import form_usage_inputs


def _write_stat_file(tmp_path, season, week, rows):
    p = tmp_path / f"sleeper_stats_s{season}_w{week}.json"
    p.write_text(json.dumps(rows))
    return str(p)


def _wr(rec, rec_yd, tgt, off_snp, tm_off_snp=60):
    return {"position": "WR", "gp": 1, "off_snp": off_snp,
            "tm_off_snp": tm_off_snp, "rec": rec, "rec_yd": rec_yd,
            "rec_tgt": tgt}


def _qb():
    return {"position": "QB", "gp": 1, "off_snp": 60,
            "tm_off_snp": 60, "pass_yd": 250, "pass_td": 2}


def _derive(monkeypatch, ssb, tmp_path, weeks, index):
    monkeypatch.setattr(
        ssb, "_stat_files",
        lambda s: [str(tmp_path / f"sleeper_stats_s{s}_w{w}.json")
                   for w in weeks])
    monkeypatch.setattr("utils.utils.load_players_index", lambda: index)
    monkeypatch.setattr(ssb, "_load_weekly_expected_map",
                        lambda season, column: {})
    ssb._DERIVE_CACHE.clear()
    scoring = dict(ssb.VARIANT_SCORING["ppr"])
    out = ssb.derive_start_sit_inputs(2026, scoring)
    ssb._DERIVE_CACHE.clear()
    return out


# KC core that takes the field every week, so KC team games register
# in the weeks "100" misses (the team calendar the return
# identification reads).
_KC_CORE = {
    "900": _qb(),                                   # KC QB
    "901": _wr(5, 60, 7, 50),                       # KC WR2
}

# "100": solid W1-W4, a dip game W5, misses W6-W7 (KC plays both),
# a reduced-snap return W8 (35/60 snaps, 3 targets, 4.0 points),
# then a full game W9.
_HUNDRED = {
    1: _wr(5, 50, 7, 54),    # 10.0
    2: _wr(5, 50, 7, 54),    # 10.0
    3: _wr(6, 60, 8, 54),    # 12.0
    4: _wr(6, 60, 8, 54),    # 12.0
    5: _wr(4, 40, 6, 54),    # 8.0
    8: _wr(2, 20, 3, 35),    # 4.0 -- the ramp return
    9: _wr(7, 70, 9, 54),    # 14.0
}


def test_return_game_excluded_from_form_windows(tmp_path, monkeypatch):
    from data_building import start_score_bundle as ssb

    index = {
        "100": {"pos": "WR", "team": "KC"},
        "900": {"pos": "QB", "team": "KC"},
        "901": {"pos": "WR", "team": "KC"},
    }
    for w in range(1, 10):
        rows = dict(_KC_CORE)
        if w in _HUNDRED:
            rows["100"] = _HUNDRED[w]
        _write_stat_file(tmp_path, 2026, w, rows)
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 10), index)
    e = out["100"]

    # The season line and the played count keep the return game.
    assert e["season_ppg"] == pytest.approx(70.0 / 7)
    assert e["played_games"] == 7
    # Recent windows read the non-return games [1..5, 9] and extend
    # back: last-3 is [3, 5, 9] games' points (12, 8, 14), not the
    # raw last-3 (8, 4, 14) that charged the ramp game as a dud.
    assert e["recent_ppg"] == pytest.approx((12.0 + 8.0 + 14.0) / 3)
    assert e["last4_ppg"] == pytest.approx((12.0 + 12.0 + 8.0 + 14.0) / 4)
    # Usage delta: season side keeps every game (48 targets / 7),
    # the recent side reads the window games [3, 5, 9] (8, 6, 9).
    assert e["usage_delta"] == pytest.approx(
        (8.0 + 6.0 + 9.0) / 3 - 48.0 / 7)
    # Snap trend: the return's 35/60 share is out; the window shares
    # are flat 0.9, so no phantom role collapse.
    assert e["snap_trend"] == pytest.approx(0.0)


def test_no_absence_windows_unchanged(tmp_path, monkeypatch):
    """A player still slumping with no layoff derives exactly the
    raw-window inputs: every recent game counts, duds included."""
    from data_building import start_score_bundle as ssb

    index = {
        "200": {"pos": "WR", "team": "DET"},
        "290": {"pos": "QB", "team": "DET"},
    }
    # Declining every week, never misses a team game.
    lines = {1: _wr(7, 70, 9, 54), 2: _wr(6, 60, 8, 54),
             3: _wr(5, 50, 7, 48), 4: _wr(4, 40, 6, 48),
             5: _wr(3, 30, 5, 42), 6: _wr(2, 20, 4, 42)}
    for w in range(1, 7):
        _write_stat_file(tmp_path, 2026, w,
                         {"290": _qb(), "200": lines[w]})
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 7), index)
    e = out["200"]

    pts = [14.0, 12.0, 10.0, 8.0, 6.0, 4.0]
    assert e["season_ppg"] == pytest.approx(sum(pts) / 6)
    assert e["recent_ppg"] == pytest.approx((8.0 + 6.0 + 4.0) / 3)
    assert e["last4_ppg"] == pytest.approx((10.0 + 8.0 + 6.0 + 4.0) / 4)
    assert e["usage_delta"] == pytest.approx(
        (6.0 + 5.0 + 4.0) / 3 - 39.0 / 6)
    # Shares [0.9, 0.9, 0.8, 0.8, 0.7, 0.7]: last-4 trend is
    # mean(0.7, 0.7) - mean(0.8, 0.8) -- the real slide stands.
    assert e["snap_trend"] == pytest.approx(-0.1)


def test_one_week_absence_return_stays_in_form(tmp_path, monkeypatch):
    """A one-week absence is under the form exemption's line: the
    return game counts in the form windows like any other game
    (the cap's 1+ exemption is a separate, shallower rule)."""
    from data_building import start_score_bundle as ssb

    index = {
        "300": {"pos": "WR", "team": "KC"},
        "900": {"pos": "QB", "team": "KC"},
        "901": {"pos": "WR", "team": "KC"},
    }
    # Plays W1-W4, misses only W5, returns W6 with a dud, plays W7.
    lines = {1: _wr(6, 60, 8, 54), 2: _wr(6, 60, 8, 54),
             3: _wr(6, 60, 8, 54), 4: _wr(6, 60, 8, 54),
             6: _wr(2, 20, 3, 54), 7: _wr(6, 60, 8, 54)}
    for w in range(1, 8):
        rows = dict(_KC_CORE)
        if w in lines:
            rows["300"] = lines[w]
        _write_stat_file(tmp_path, 2026, w, rows)
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 8), index)
    e = out["300"]

    pts = [12.0, 12.0, 12.0, 12.0, 4.0, 12.0]
    assert e["recent_ppg"] == pytest.approx(sum(pts[-3:]) / 3)
    assert e["last4_ppg"] == pytest.approx(sum(pts[-4:]) / 4)


def test_form_usage_inputs_window_arguments():
    """Unit level: window lists drive only the recent windows; the
    season line and played count always read the full lists, and
    omitting the window lists reproduces the legacy result."""
    pts = [10.0, 10.0, 12.0, 12.0, 8.0, 4.0, 14.0]
    usage = [7.0, 7.0, 8.0, 8.0, 6.0, 3.0, 9.0]
    legacy = form_usage_inputs(pts, usage)
    assert legacy["recent_ppg"] == pytest.approx((8.0 + 4.0 + 14.0) / 3)
    assert legacy["last4_ppg"] == pytest.approx((12.0 + 8.0 + 4.0 + 14.0) / 4)

    win = [0, 1, 2, 3, 4, 6]  # index 5 (the 4.0 game) is the return
    out = form_usage_inputs(
        pts, usage,
        window_points=[pts[i] for i in win],
        window_usage=[usage[i] for i in win])
    assert out["season_ppg"] == legacy["season_ppg"]
    assert out["played_games"] == legacy["played_games"]
    assert out["usage_season_avg"] == legacy["usage_season_avg"]
    assert out["recent_ppg"] == pytest.approx((12.0 + 8.0 + 14.0) / 3)
    assert out["last4_ppg"] == pytest.approx((12.0 + 12.0 + 8.0 + 14.0) / 4)
    assert out["usage_delta"] == pytest.approx(
        (8.0 + 6.0 + 9.0) / 3 - 48.0 / 7)
    # An empty window list falls back to the full lists, never to 0.
    fallback = form_usage_inputs(pts, usage, window_points=[],
                                 window_usage=[])
    assert fallback == legacy
