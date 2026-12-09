"""Week-specific availability (bye weeks) must hit the playoff sim at
full weight, in every remaining week it applies to.

Regression for the Week 14 Blackedraw case: a 10-3 team missing its ARI
and DAL starters on bye (the only Week 14 bye teams) showed 54.5% bye
odds while its own Next Steps fork said win -> 99.9% / lose -> 0.1% and
its matchup projection said ~42% to win. Two dilutions caused it:

1. The blended mean took only projection_weight (27.8% at 13 games
   played) of that week's projection, so ~72% of the bye shortfall was
   washed out by a season average earned with those starters playing.
2. A player absent from the week's projection map was credited with the
   positional fallback average in the optimal-lineup build, phantom
   points for a starter who scores 0 that week.

The fix: on a real weekly slate, a rostered player who projects in a
normal (reference) week but not in this week's map is unavailable —
excluded from the lineup — and the net shortfall (normal optimal total
minus this week's optimal total, i.e. after the bench replacement the
lineup actually fields) comes off the blended mean in full.
"""
from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from data_building.simulate_playoff_odds import (  # noqa: E402
    _build_reference_ppg_map,
    _compute_week_profiles,
    _lineup_with_replacements,
    _projection_actual_weights,
    _team_week_profile,
)

SLOTS = ["QB", "RB", "WR", "TE"]
POS = {
    "qb1": "QB", "rb1": "RB",
    "wr_star": "WR", "wr_bench": "WR",
    "te_star": "TE", "te_bench": "TE",
}
ROSTER = list(POS)

# A normal week: every starter projects.
REFERENCE = {
    "qb1": {"ppg": 20.0, "pos": "QB"},
    "rb1": {"ppg": 15.0, "pos": "RB"},
    "wr_star": {"ppg": 18.0, "pos": "WR"},
    "wr_bench": {"ppg": 8.0, "pos": "WR"},
    "te_star": {"ppg": 16.0, "pos": "TE"},
    "te_bench": {"ppg": 5.0, "pos": "TE"},
}
NORMAL_TOTAL = 20.0 + 15.0 + 18.0 + 16.0  # 69

# The bye week: wr_star and te_star have no projection (their NFL teams
# are on bye); the bench replacements project 8 and 5.
BYE_WEEK = {
    pid: info for pid, info in REFERENCE.items()
    if pid not in ("wr_star", "te_star")
}
BYE_TOTAL = 20.0 + 15.0 + 8.0 + 5.0  # 48

# 13 games played -> projection 5/18, actual 13/18 (the Week 14 case).
PROJ_W, ACT_W = _projection_actual_weights(13)


def _profile(ppg_map, **kw):
    return _team_week_profile(
        ROSTER, ppg_map, POS, SLOTS,
        hist_avg=NORMAL_TOTAL, hist_std=20.0,
        projection_weight=PROJ_W, **kw,
    )


def test_bye_shortfall_applies_at_full_weight():
    """Missing two starters on bye: the mean drops by the full net
    shortfall (69 - 48 = 21), not by 27.8% of it."""
    profile = _profile(BYE_WEEK, reference_ppg_map=REFERENCE, week_is_real=True)
    assert profile["mean"] == pytest.approx(BYE_TOTAL)
    old_blend = PROJ_W * BYE_TOTAL + ACT_W * NORMAL_TOTAL
    assert profile["mean"] < old_blend - 10  # nowhere near the diluted value


def test_bye_players_get_no_phantom_fallback_points():
    """The optimal lineup for the bye week must not credit the absent
    starters with the positional average: the lineup total is the real
    replacement total, and the absent pids are not among the starters."""
    total, starters, _ = _lineup_with_replacements(
        ROSTER, BYE_WEEK, POS, SLOTS,
        unavailable_pids={"wr_star", "te_star"},
    )
    assert total == pytest.approx(BYE_TOTAL)
    starter_pids = {pid for _, _, pid in starters}
    assert "wr_star" not in starter_pids
    assert "te_star" not in starter_pids
    assert {"wr_bench", "te_bench"} <= starter_pids


def test_normal_week_is_unchanged_blend():
    """No absences -> the reference path collapses to the existing blend."""
    profile = _profile(REFERENCE, reference_ppg_map=REFERENCE, week_is_real=True)
    assert profile["mean"] == pytest.approx(NORMAL_TOTAL)


def test_no_reference_map_keeps_legacy_blend():
    """Callers without a reference map (older sim states, direct calls)
    keep the exact legacy behaviour."""
    legacy = _profile(BYE_WEEK)
    profile = _profile(BYE_WEEK, reference_ppg_map=None, week_is_real=True)
    assert profile["mean"] == pytest.approx(legacy["mean"])


def test_fallback_week_is_not_treated_as_real():
    """A sparse week whose map fell back to the season baseline must not
    mark anyone unavailable: absence there means 'not yet published',
    not 'out this week'."""
    profile = _profile(BYE_WEEK, reference_ppg_map=REFERENCE, week_is_real=False)
    legacy = _profile(BYE_WEEK)
    assert profile["mean"] == pytest.approx(legacy["mean"])


def test_multi_week_absence_is_not_a_week_specific_shortfall():
    """A player absent from the reference map too (out multiple weeks)
    is not restored into normal_proj, so no shortfall is charged."""
    ref = {pid: info for pid, info in REFERENCE.items() if pid != "wr_star"}
    # Only te_star is week-specific here: normal = 20+15+8+16 = 59, and
    # with hist_avg at that same 59 the mean is the pure bye-week total.
    profile = _team_week_profile(
        ROSTER, BYE_WEEK, POS, SLOTS,
        hist_avg=59.0, hist_std=20.0, projection_weight=PROJ_W,
        reference_ppg_map=ref, week_is_real=True,
    )
    assert profile["mean"] == pytest.approx(BYE_TOTAL)


def test_compute_week_profiles_threads_the_adjustment():
    """End to end through _compute_week_profiles: a real slate (>=50
    entries, not the season-baseline object) gets the full-weight
    shortfall; the same map passed AS the baseline object does not."""
    big_week = dict(BYE_WEEK)
    for i in range(60):
        big_week[f"filler{i}"] = {"ppg": 1.0, "pos": "WR"}
    weights = {1: {"games_played": 13, "projection_weight": PROJ_W,
                   "actual_weight": ACT_W}}
    profiles = _compute_week_profiles(
        {1: ROSTER}, {14: big_week}, POS, SLOTS,
        {1: NORMAL_TOTAL}, {1: 20.0}, weights,
        season=2026, reference_ppg_map=REFERENCE, season_ppg_map=REFERENCE,
    )
    assert profiles[14][1]["mean"] == pytest.approx(BYE_TOTAL)

    profiles = _compute_week_profiles(
        {1: ROSTER}, {14: big_week}, POS, SLOTS,
        {1: NORMAL_TOTAL}, {1: 20.0}, weights,
        season=2026, reference_ppg_map=REFERENCE, season_ppg_map=big_week,
    )
    legacy = _profile(BYE_WEEK)
    assert profiles[14][1]["mean"] != pytest.approx(BYE_TOTAL)
    assert profiles[14][1]["mean"] > legacy["mean"] - 15  # diluted, not full


def test_bye_in_a_later_remaining_week_also_full_weight():
    """The adjustment is per-week, not a first-week special case: with
    Weeks 12 and 13 remaining and the bye falling in Week 13, Week 12
    keeps the normal blend and Week 13 takes the full shortfall."""
    def _big(m):
        out = dict(m)
        for i in range(60):
            out[f"filler{i}"] = {"ppg": 1.0, "pos": "WR"}
        return out

    weights = {1: {"games_played": 13, "projection_weight": PROJ_W,
                   "actual_weight": ACT_W}}
    profiles = _compute_week_profiles(
        {1: ROSTER}, {12: _big(REFERENCE), 13: _big(BYE_WEEK)}, POS, SLOTS,
        {1: NORMAL_TOTAL}, {1: 20.0}, weights,
        season=2026, reference_ppg_map=REFERENCE,
        season_ppg_map={"season": {"ppg": 1.0, "pos": "QB"}},
    )
    assert profiles[12][1]["mean"] == pytest.approx(NORMAL_TOTAL)
    assert profiles[13][1]["mean"] == pytest.approx(BYE_TOTAL)


def test_implausible_swing_fails_closed_to_legacy_blend():
    """If the week map is missing most of the roster (a partial slate
    that passed the size check, or an id mismatch), the implied swing
    is far beyond any real bye week: the profile must fall back to the
    legacy blend instead of charging a fabricated shortfall."""
    sparse_week = {"qb1": REFERENCE["qb1"], "rb1": REFERENCE["rb1"]}
    profile = _profile(sparse_week, reference_ppg_map=REFERENCE,
                       week_is_real=True)
    legacy = _profile(sparse_week)
    assert profile["mean"] == pytest.approx(legacy["mean"])
    assert profile["mean"] > BYE_TOTAL  # not the fabricated full charge


def _big(m):
    out = dict(m)
    for i in range(60):
        out[f"filler{i}"] = {"ppg": 1.0, "pos": "WR"}
    return out


_WEIGHTS = {1: {"games_played": 13, "projection_weight": PROJ_W,
                "actual_weight": ACT_W}}
_TEAM_MAP = {"qb1": "BUF", "rb1": "BUF", "wr_star": "DAL",
             "wr_bench": "BUF", "te_star": "ARI", "te_bench": "BUF"}
_BYE_TEAMS = {14: {"DAL", "ARI"}}


def test_schedule_bye_excludes_player_who_still_projects():
    """Fix 2: bye status comes from the schedule, not projection
    absence. Even when the week map (wrongly) carries full projections
    for the bye players, they are out and the net shortfall is charged
    in full: proj = 48 (bench in), normal = 69, hist = 69 -> 48."""
    profiles = _compute_week_profiles(
        {1: ROSTER}, {14: _big(REFERENCE)}, POS, SLOTS,
        {1: NORMAL_TOTAL}, {1: 20.0}, _WEIGHTS,
        season=2026, reference_ppg_map=REFERENCE, season_ppg_map={},
        player_team_map=_TEAM_MAP, bye_teams_by_week=_BYE_TEAMS,
    )
    assert profiles[14][1]["mean"] == pytest.approx(BYE_TOTAL)


def test_schedule_bye_applies_on_fallback_week_map():
    """Fix 2: a week whose projection map fell back to the season
    baseline still honours schedule byes — the schedule is independent
    evidence and needs no real-slate gate."""
    big = _big(REFERENCE)
    profiles = _compute_week_profiles(
        {1: ROSTER}, {14: big}, POS, SLOTS,
        {1: NORMAL_TOTAL}, {1: 20.0}, _WEIGHTS,
        season=2026, reference_ppg_map=REFERENCE,
        season_ppg_map=big,  # week map IS the fallback object
        player_team_map=_TEAM_MAP, bye_teams_by_week=_BYE_TEAMS,
    )
    assert profiles[14][1]["mean"] == pytest.approx(BYE_TOTAL)


def test_no_schedule_data_keeps_projection_inference_only():
    """Without schedule inputs, a projecting player is never removed."""
    profiles = _compute_week_profiles(
        {1: ROSTER}, {14: _big(REFERENCE)}, POS, SLOTS,
        {1: NORMAL_TOTAL}, {1: 20.0}, _WEIGHTS,
        season=2026, reference_ppg_map=REFERENCE, season_ppg_map={},
    )
    assert profiles[14][1]["mean"] == pytest.approx(NORMAL_TOTAL)


def test_bye_teams_derived_from_schedule(monkeypatch):
    """The bye set is the NFL teams with no game in that week's
    schedule file (2026 Week 14: ARI and DAL sit)."""
    import data_building.simulate_playoff_odds as spo
    import utils.utils as uu
    games = [{"home": "BUF", "away": "MIA"}, {"home": "KC", "away": "DEN"},
             {"home": "NYJ", "away": "NE"}, {"home": "GB", "away": "CHI"},
             {"home": "MIN", "away": "DET"}, {"home": "SF", "away": "SEA"},
             {"home": "LAR", "away": "PHI"}, {"home": "BAL", "away": "PIT"},
             {"home": "CIN", "away": "CLE"}, {"home": "IND", "away": "HOU"},
             {"home": "JAX", "away": "TEN"}, {"home": "ATL", "away": "CAR"},
             {"home": "NO", "away": "TB"}, {"home": "LV", "away": "LAC"},
             {"home": "NYG", "away": "WAS"}]
    monkeypatch.setattr(uu, "load_week_schedule",
                        lambda season, week: games)
    monkeypatch.setattr(uu, "load_teams_index",
                        lambda: {t: {} for t in spo._ALL_NFL_TEAMS},
                        raising=False)
    byes = spo._bye_teams_by_week(2026, [14])
    assert byes[14] == {"ARI", "DAL"}


def test_lineup_uncertainty_variance_added(monkeypatch):
    """Fix 1 (variance): a profile that fields a lineup carries the
    per-slot lineup-execution variance on top of the blended variance;
    with the per-slot std zeroed the same profile is exactly the old
    blended std."""
    import math

    import data_building.simulate_playoff_odds as spo
    _, starters, repls = _lineup_with_replacements(
        ROSTER, REFERENCE, POS, SLOTS)
    base_var = (
        PROJ_W * spo._team_std_from_starters(starters, None) ** 2
        + ACT_W * 20.0 ** 2
    )
    profile = _profile(REFERENCE)
    assert profile["std"] == pytest.approx(
        math.sqrt(base_var + spo._lineup_execution_variance(starters, repls)),
        abs=0.02)

    monkeypatch.setattr(spo, "_LINEUP_EXEC_SLOT_STD", 0.0)
    assert _profile(REFERENCE)["std"] == pytest.approx(
        math.sqrt(base_var), abs=0.02)


def test_lineup_execution_variance_tracks_contestability():
    """Locked-in stars carry almost no execution variance; rotated
    coin-flip slots carry it. Same starters, same everything — only
    the bench strength (the starter-vs-replacement gaps) differs."""
    import data_building.simulate_playoff_odds as spo
    pos2 = dict(POS, qb_bench="QB")
    roster2 = ROSTER + ["qb_bench"]
    locked = dict(REFERENCE, qb_bench={"ppg": 8.0, "pos": "QB"},
                  wr_bench={"ppg": 6.0, "pos": "WR"},
                  te_bench={"ppg": 4.0, "pos": "TE"})
    coinflip = dict(REFERENCE, qb_bench={"ppg": 19.0, "pos": "QB"},
                    wr_bench={"ppg": 17.0, "pos": "WR"},
                    te_bench={"ppg": 15.0, "pos": "TE"})
    kw = dict(hist_avg=NORMAL_TOTAL, hist_std=5.0, projection_weight=PROJ_W)
    p_locked = _team_week_profile(roster2, locked, pos2, SLOTS, **kw)
    p_flip = _team_week_profile(roster2, coinflip, pos2, SLOTS, **kw)
    # Same optimal starters and totals in both worlds...
    assert p_locked["mean"] == pytest.approx(p_flip["mean"])
    # ...but the rotated lineup's distribution is wider.
    assert p_flip["std"] > p_locked["std"] + 0.5
    # And the pure function agrees: big gaps -> ~0, no gaps -> full.
    _, s1, r1 = _lineup_with_replacements(roster2, locked, pos2, SLOTS)
    _, s2, r2 = _lineup_with_replacements(roster2, coinflip, pos2, SLOTS)
    assert spo._lineup_execution_variance(s1, r1) < 0.5 * spo._lineup_execution_variance(s2, r2)
    assert spo._lineup_execution_variance(s2, r2) > 2.0 * 9.0


def test_injury_loss_at_full_weight():
    """Fix 3: a starter lost in a simulated week costs the full
    starter-minus-replacement gap in that week's realised score — not
    the gap scaled by projection_weight (27.8% at 13 games played)."""
    import numpy as np
    _, starters, repls = _lineup_with_replacements(
        ROSTER, REFERENCE, POS, SLOTS)
    expected = np.array(
        [max(s - r, 0.0) for (_, s, _), r in zip(starters, repls)],
        dtype=np.float32,
    )
    profile = _profile(REFERENCE)
    assert np.allclose(profile["lost"], expected)
    # TE gap is the largest: te_star 16 vs te_bench 5, unscaled.
    assert profile["lost"].max() == pytest.approx(11.0)


def test_reference_map_baseline_wins_prev_week_fills_gaps(monkeypatch):
    """In the reference map, the upcoming week's value is a player's
    normal value (current role); last week's map only fills gaps —
    chiefly a player on bye this week, who is absent from the baseline.
    """
    import utils.fantasy_scoring as fs
    import utils.utils as uu

    prev_multi = {f"p{i}": {"pts": 3.0} for i in range(60)}
    prev_multi["role_changed"] = {"pts": 99.0}
    prev_multi["on_bye"] = {"pts": 17.0}
    monkeypatch.setattr(uu, "get_week_projections_cached",
                        lambda season, week, fetch: prev_multi)
    monkeypatch.setattr(uu, "fetch_week_projections",
                        lambda season, week, rss: prev_multi)
    monkeypatch.setattr(fs, "projection_points",
                        lambda variants, rss, pos: variants["pts"])
    pos_map = {"role_changed": "WR", "on_bye": "WR"}
    season_map = {"role_changed": {"ppg": 10.0, "pos": "WR"}}

    ref = _build_reference_ppg_map(2026, [14], {}, pos_map, season_map)
    assert ref["role_changed"]["ppg"] == pytest.approx(10.0)  # baseline wins
    assert ref["on_bye"]["ppg"] == pytest.approx(17.0)        # prev fills gap
