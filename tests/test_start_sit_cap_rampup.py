"""Ramp-up exemption for the projection cap (Kaedon, 2026-12-17).

The cap's evidence window (``exp_last4_ppg``, derived in
``data_building.start_score_bundle.derive_start_sit_inputs``) excludes
a player's first game back after 1+ missed team games, and the window
extends back over earlier played weeks to stay at 4 games. A return
game is identified the same way the first-game-back absence count
identifies a layoff: consecutive non-bye team games missed since the
previous played week (bye weeks are on nobody's team calendar, so
they never count). The exemption began as the cap's alone (2026-12-17);
since 2026-12-24 the form windows and the snap trend drop the return
game the same way (see tests/test_start_sit_form_rampup.py) -- the
Dec-17 version left the ramp game charged a second time through the
form blend, the form/usage factors and the snap trend, which is what
the Week 16 Higgins board (17.2 projection, 14.02 score, WR24) ran
into after the cap side was already fixed.

Why: Tee Higgins' Week 15 board line. His last-4-played window was
W9/W10/W11/W14 -- half of it the injury-shortened W11 and the W14
return after missing W12-W13 -- and the cap cut the WR group's
highest projection (17.8) on that evidence while the form blend
charged the same thin window a second time. With the return game out
of the cap's window his evidence is the W8-W11 workload (12.17
expected) and the cap barely binds instead of cutting ~2 points of
score (14.76 -> ~17.5, WR20 -> WR12 on the Week 15 board).

Backtest gate (W6-W14 battery, exemption off vs on, shipped boards):
pairwise 65.6 -> 65.8, LOCKED/START/FLEX/SIT tier means
18.10/13.45/11.42/10.17 -> 18.15/13.47/11.32/10.15, LOCKED+START
beating the SIT median 72.8% -> 73.0%, points captured 73.6/74.9 ->
73.7/74.8. No meaningful regression.
"""
import json

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from utils.start_sit import cap_projection


def _write_stat_file(tmp_path, season, week, rows):
    p = tmp_path / f"sleeper_stats_s{season}_w{week}.json"
    p.write_text(json.dumps(rows))
    return str(p)


def _wr_line(rec=5, rec_yd=60):
    return {"position": "WR", "gp": 1, "off_snp": 50,
            "rec": rec, "rec_yd": rec_yd, "rec_tgt": 7}


def _qb_line():
    return {"position": "QB", "gp": 1, "off_snp": 60,
            "pass_yd": 250, "pass_td": 2}


def _patch_derive(monkeypatch, ssb, tmp_path, weeks, index, exp_map):
    monkeypatch.setattr(
        ssb, "_stat_files",
        lambda s: [str(tmp_path / f"sleeper_stats_s{s}_w{w}.json")
                   for w in weeks])
    monkeypatch.setattr("utils.utils.load_players_index", lambda: index)
    monkeypatch.setattr(ssb, "_load_weekly_expected_map",
                        lambda season, column: exp_map)
    ssb._DERIVE_CACHE.clear()


def _derive(monkeypatch, ssb, tmp_path, weeks, index, exp_map):
    _patch_derive(monkeypatch, ssb, tmp_path, weeks, index, exp_map)
    scoring = dict(ssb.VARIANT_SCORING["ppr"])
    out = ssb.derive_start_sit_inputs(2026, scoring)
    ssb._DERIVE_CACHE.clear()
    return out


# KC core that takes the field every week, so KC team games register
# in every week a file exists for (the team calendar the return
# identification reads).
_KC_CORE = {
    "900": _qb_line(),          # KC QB
    "901": _wr_line(),          # KC WR2
}


def test_return_game_excluded_from_cap_window(tmp_path, monkeypatch):
    """Higgins shape: two missed weeks, a quiet return game, and the
    cap must not bind off the ramp game -- while the form window
    keeps it."""
    from data_building import start_score_bundle as ssb

    index = {
        "100": {"pos": "WR", "team": "KC"},
        "900": {"pos": "QB", "team": "KC"},
        "901": {"pos": "WR", "team": "KC"},
    }
    played_weeks = {1, 2, 3, 4, 7, 8}   # misses 5-6, returns week 7
    for w in range(1, 9):
        rows = dict(_KC_CORE)
        if w in played_weeks:
            # Week 7 is the ramp game: 1 catch for 10 (2.0 pts).
            rows["100"] = (_wr_line(rec=1, rec_yd=10) if w == 7
                           else _wr_line())
        _write_stat_file(tmp_path, 2026, w, rows)
    exp_map = {"100": {2: 20.0, 3: 20.0, 4: 20.0, 7: 2.0, 8: 20.0}}
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 9), index,
                  exp_map)

    # Cap window is the last 4 played NON-return weeks [2, 3, 4, 8]:
    # the W7 return drops out and the window extends back to W2.
    assert out["100"]["exp_last4_ppg"] == pytest.approx(20.0)
    # Against a 25.0 projection the trigger is 17.5: the exempted
    # evidence (20.0) stands the projection up...
    assert cap_projection(25.0, out["100"]["exp_last4_ppg"]) == 25.0
    # ...where the un-exempted window [3, 4, 7, 8] (15.5) would have
    # capped it to 15.5 / 0.70.
    assert cap_projection(25.0, 15.5) == pytest.approx(15.5 / 0.70)
    # Since 2026-12-24 the form windows are exempted too: last-4
    # reads the non-return played weeks [2, 3, 4, 8], and the return
    # game survives only in the season line (9.5, not 11.0).
    assert out["100"]["last4_ppg"] == pytest.approx(11.0)
    assert out["100"]["recent_ppg"] == pytest.approx(11.0)
    assert out["100"]["season_ppg"] == pytest.approx(
        (11.0 * 5 + 2.0) / 6)


def test_cap_still_binds_without_return_in_window(tmp_path, monkeypatch):
    """A genuinely stale projection still caps: the player's only
    return game is old, his current last-4 window carries no return,
    and thin recent evidence caps the line as before."""
    from data_building import start_score_bundle as ssb

    index = {
        "100": {"pos": "WR", "team": "KC"},
        "900": {"pos": "QB", "team": "KC"},
        "901": {"pos": "WR", "team": "KC"},
    }
    # Misses only week 2 (return week 3); plays 1, 3-8. The last-4
    # window [5, 6, 7, 8] contains no return game.
    for w in range(1, 9):
        rows = dict(_KC_CORE)
        if w != 2:
            rows["100"] = _wr_line()
        _write_stat_file(tmp_path, 2026, w, rows)
    exp_map = {"100": {5: 5.0, 6: 5.0, 7: 5.0, 8: 5.0}}
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 9), index,
                  exp_map)

    assert out["100"]["exp_last4_ppg"] == pytest.approx(5.0)
    # The Rice shape still caps exactly as before the exemption.
    assert cap_projection(15.3, out["100"]["exp_last4_ppg"]) == (
        pytest.approx(5.0 / 0.70))


def test_bye_week_is_not_an_absence(tmp_path, monkeypatch):
    """No-absence regression: a team bye inside the lookback is not a
    layoff, so the week after the bye is not a return game and the
    cap window is the plain last-4 played weeks."""
    from data_building import start_score_bundle as ssb

    index = {
        "100": {"pos": "WR", "team": "KC"},
        "900": {"pos": "QB", "team": "KC"},
        "901": {"pos": "WR", "team": "KC"},
        "200": {"pos": "WR", "team": "DET"},
    }
    # KC has NO rows in week 3 (its bye -- no KC team game), while
    # DET plays, so week 3 exists as a file week. "100" plays every
    # KC game: 1, 2, 4, 5.
    for w in range(1, 6):
        rows = {"200": _wr_line()}
        if w != 3:
            rows.update(_KC_CORE)
            rows["100"] = _wr_line()
        _write_stat_file(tmp_path, 2026, w, rows)
    exp_map = {"100": {1: 8.0, 2: 12.0, 4: 16.0, 5: 20.0}}
    out = _derive(monkeypatch, ssb, tmp_path, range(1, 6), index,
                  exp_map)

    # Plain last-4 mean over [1, 2, 4, 5]: W4 was not exempted as a
    # return, because KC played no game in week 3 to miss.
    assert out["100"]["exp_last4_ppg"] == pytest.approx(
        (8.0 + 12.0 + 16.0 + 20.0) / 4)
