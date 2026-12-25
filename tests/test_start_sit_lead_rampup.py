"""Ramp-up exemption for the LEAD-FILTERED form windows (Kaedon,
2026-12-24 follow-up to tests/test_start_sit_form_rampup.py).

#3976 extended the projection cap's ramp-up exemption to the raw
form windows: a first game back after a real layoff (2+ missed team
games, ``FORM_RAMP_MIN_ABSENCE``) drops out of recent PPG, last-4
PPG, the usage delta's recent side and the snap trend, the game
staying in the season line. But a non-lead player is scored on his
LEAD-FILTERED inputs whenever his room lead is active
(``utils.start_sit.lead_adjusted_score_inputs``), and the shared-
games derivations (``season_ppg_lead`` / ``recent_ppg_lead`` /
``usage_delta_lead`` / ``snap_trend_lead`` / ``last4_ppg_lead``)
still read the raw played lists -- so Tee Higgins, whose lead
Ja'Marr Chase played every game Higgins played, derived shared
inputs identical to his raw ones and stayed at 14.02 after the
#3976 fix deployed and the bundle rebuilt. This follow-up applies
the same cleansing to the shared windows, keyed on the same
``form_return_weeks`` set: the shared season line keeps every
shared game, the shared recent windows and snap trend drop the
return game and extend back over earlier shared games.

The exemption stays symmetric and absence-keyed, never name-keyed:
a lead-path player with no layoff in his lookback derives
byte-identical ``*_lead`` inputs to before, a one-week absence
stays under the form line (the return game counts), and a player
still slumping with no return game stays dragged.
"""
import json

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from utils.start_sit import lead_filtered_last4_ppg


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


# The KC room lead: on the field every week at 10 targets a game, so
# he is the room's season-usage lead and every game the non-lead
# plays is a shared game -- the Higgins/Chase shape, where the lead
# filter by itself changes nothing and only the cleansing can.
_LEAD_LINE = _wr(6, 60, 10, 54)     # 12.0 points, 10 targets

# "100": solid W1-W4, a dip game W5, misses W6-W7 (KC plays both),
# a reduced-snap return W8 (35/60 snaps, 3 targets, 4.0 points),
# then a full game W9. Same lines as the raw-window test in
# tests/test_start_sit_form_rampup.py.
_HUNDRED = {
    1: _wr(5, 50, 7, 54),    # 10.0
    2: _wr(5, 50, 7, 54),    # 10.0
    3: _wr(6, 60, 8, 54),    # 12.0
    4: _wr(6, 60, 8, 54),    # 12.0
    5: _wr(4, 40, 6, 54),    # 8.0
    8: _wr(2, 20, 3, 35),    # 4.0 -- the ramp return
    9: _wr(7, 70, 9, 54),    # 14.0
}


def test_lead_windows_drop_the_return_game(tmp_path, monkeypatch):
    from data_building import start_score_bundle as ssb

    index = {
        "100": {"pos": "WR", "team": "KC"},
        "900": {"pos": "QB", "team": "KC"},
        "901": {"pos": "WR", "team": "KC"},
    }
    for w in range(1, 10):
        rows = {"900": _qb(), "901": _LEAD_LINE}
        if w in _HUNDRED:
            rows["100"] = _HUNDRED[w]
        _write_stat_file(tmp_path, 2026, w, rows)
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 10), index)
    e = out["100"]

    assert e["lead_pid"] == "901"
    # The shared season line keeps the return game, exactly as the
    # raw season line does: with every game shared, the two season
    # lines are the same number.
    assert e["season_ppg_lead"] == pytest.approx(70.0 / 7)
    assert e["season_ppg_lead"] == pytest.approx(e["season_ppg"])
    # The shared recent windows read the non-return shared games
    # [1..5, 9] and extend back, so every lead input lands on the
    # cleansed raw input -- before this follow-up the lead values
    # were the raw-window ones (recent (8+4+14)/3, last-4
    # (12+8+4+14)/4) and the cleansing never reached this player.
    assert e["recent_ppg_lead"] == pytest.approx((12.0 + 8.0 + 14.0) / 3)
    assert e["recent_ppg_lead"] == pytest.approx(e["recent_ppg"])
    assert e["last4_ppg_lead"] == pytest.approx(
        (12.0 + 12.0 + 8.0 + 14.0) / 4)
    assert e["last4_ppg_lead"] == pytest.approx(e["last4_ppg"])
    # Usage delta: season side keeps every shared game (48 targets
    # over 7), the recent side reads the window games [3, 5, 9].
    assert e["usage_delta_lead"] == pytest.approx(
        (8.0 + 6.0 + 9.0) / 3 - 48.0 / 7)
    assert e["usage_delta_lead"] == pytest.approx(e["usage_delta"])
    # Snap trend: the return's 35/60 share is out of the shared
    # trend too; the remaining shares are flat 0.9.
    assert e["snap_trend_lead"] == pytest.approx(0.0)
    assert e["snap_trend_lead"] == pytest.approx(e["snap_trend"])


def test_lead_windows_no_absence_byte_identical(tmp_path, monkeypatch):
    """A lead-path player with no layoff -- still slumping, every
    game shared -- derives exactly the raw-window lead inputs:
    every recent game counts, duds included, on both paths."""
    from data_building import start_score_bundle as ssb

    index = {
        "200": {"pos": "WR", "team": "DET"},
        "201": {"pos": "WR", "team": "DET"},
        "290": {"pos": "QB", "team": "DET"},
    }
    # Declining every week, never misses a team game.
    lines = {1: _wr(7, 70, 9, 54), 2: _wr(6, 60, 8, 54),
             3: _wr(5, 50, 7, 48), 4: _wr(4, 40, 6, 48),
             5: _wr(3, 30, 5, 42), 6: _wr(2, 20, 4, 42)}
    for w in range(1, 7):
        _write_stat_file(tmp_path, 2026, w,
                         {"290": _qb(), "201": _wr(6, 60, 12, 54),
                          "200": lines[w]})
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 7), index)
    e = out["200"]

    assert e["lead_pid"] == "201"
    # Raw-window values, computed by hand: the slump stands at full
    # weight in the lead inputs, identical to the raw inputs.
    assert e["season_ppg_lead"] == pytest.approx(e["season_ppg"])
    assert e["recent_ppg_lead"] == pytest.approx((8.0 + 6.0 + 4.0) / 3)
    assert e["recent_ppg_lead"] == pytest.approx(e["recent_ppg"])
    assert e["last4_ppg_lead"] == pytest.approx(
        (10.0 + 8.0 + 6.0 + 4.0) / 4)
    assert e["last4_ppg_lead"] == pytest.approx(e["last4_ppg"])
    assert e["usage_delta_lead"] == pytest.approx(
        (6.0 + 5.0 + 4.0) / 3 - 39.0 / 6)
    assert e["usage_delta_lead"] == pytest.approx(e["usage_delta"])
    assert e["snap_trend_lead"] == pytest.approx(-0.1)
    assert e["snap_trend_lead"] == pytest.approx(e["snap_trend"])


def test_lead_windows_one_week_absence_return_stays(tmp_path,
                                                    monkeypatch):
    """A one-week absence is under the form exemption's line on the
    lead path too: the return game counts in the shared windows
    like any other game (the same depth line as the raw windows)."""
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
        rows = {"900": _qb(), "901": _LEAD_LINE}
        if w in lines:
            rows["300"] = lines[w]
        _write_stat_file(tmp_path, 2026, w, rows)
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 8), index)
    e = out["300"]

    assert e["lead_pid"] == "901"
    pts = [12.0, 12.0, 12.0, 12.0, 4.0, 12.0]
    assert e["recent_ppg_lead"] == pytest.approx(sum(pts[-3:]) / 3)
    assert e["last4_ppg_lead"] == pytest.approx(sum(pts[-4:]) / 4)
    assert e["recent_ppg_lead"] == pytest.approx(e["recent_ppg"])
    assert e["last4_ppg_lead"] == pytest.approx(e["last4_ppg"])


def test_lead_filtered_last4_exclude_weeks():
    """Unit level: the exclusion drops the player's return weeks
    from the shared window and the window extends back over
    earlier shared games; omitting it reproduces the legacy
    values, and an exclusion that would empty the shared list is
    not applied."""
    pts = [10.0, 10.0, 12.0, 12.0, 8.0, 4.0, 14.0]
    weeks = [1, 2, 3, 4, 5, 8, 9]      # W8 is the return game
    lead_weeks = {1, 2, 3, 4, 5, 8, 9}  # the lead played them all
    assert lead_filtered_last4_ppg(pts, weeks, lead_weeks) == (
        pytest.approx((12.0 + 8.0 + 4.0 + 14.0) / 4))
    assert lead_filtered_last4_ppg(
        pts, weeks, lead_weeks, exclude_weeks={8}) == (
        pytest.approx((12.0 + 12.0 + 8.0 + 14.0) / 4))
    # Exclusion empties the shared list: the shared window stands.
    assert lead_filtered_last4_ppg(
        [10.0, 20.0], [1, 2], {1, 2}, exclude_weeks={1, 2}) == (
        pytest.approx(15.0))
    # No shared games at all: the unfiltered fallback stands, with
    # or without an exclusion set.
    assert lead_filtered_last4_ppg(
        [1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 3, 4, 5], {9},
        exclude_weeks={5}) == pytest.approx((2.0 + 3.0 + 4.0 + 5.0) / 4)
