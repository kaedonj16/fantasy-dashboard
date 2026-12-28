"""Phase 3 ROS legs: availability cap, return discount, shrinkage.

Covers utils/ros_rankings.py's 2026-12-28 legs (claims audit Phase 3):
a currently-out player is capped at his position's mean season PPG, a
returner is shaded by the Start/Sit first-game-back ladder until his
per-game usage re-proves for 2 games, and the season anchor is shrunk
toward the position mean by games played wherever it enters ROS (the
QB blend and the divergence guard's anchors).
"""
import pytest

pytest.importorskip("pandas")

from utils.ros_rankings import (
    availability_capped,
    compute_player_ros,
    derive_return_state,
    divergence_guard_cap,
    return_discount_factor,
    shrunk_season_ppg,
)


def _ros(position, **kw):
    base = dict(
        played_games=8, season_ppg=15.0, last4_ppg=16.0, last4_games=4,
        touches_per_game=14.0, targets_per_game=6.0, is_team_top=False,
        season_out=False,
        windows={"all": [20.0, 20.0, 20.0], "stretch": [20.0, 20.0],
                 "playoffs": [20.0]},
        sched_rank=None,
    )
    base.update(kw)
    return compute_player_ros(position, **base)


# ── Shrinkage ───────────────────────────────────────────────────────────────

def test_shrinkage_pulls_short_sample_toward_position_mean():
    # Walker's shape: 24.5 PPG over 8 games, RB mean 13 -> 20.33, not 24.5
    assert shrunk_season_ppg(24.5, 8, 13.0) == pytest.approx(
        (8 * 24.5 + 4 * 13.0) / 12)
    # A full season is barely moved.
    assert shrunk_season_ppg(24.5, 17, 13.0) == pytest.approx(
        (17 * 24.5 + 4 * 13.0) / 21)


def test_shrinkage_never_guesses_a_mean():
    assert shrunk_season_ppg(24.5, 8, None) == 24.5
    assert shrunk_season_ppg(None, 8, 13.0) is None


def test_shrinkage_reaches_qb_blend():
    # QB: 0.4*20 fwd + 0.3*16 form + 0.3 * shrunk(24.5, 8, mean 20 = 23.0)
    out = _ros("QB", season_ppg=24.5, position_mean_season_ppg=20.0,
               pass_attempts_per_game=32.0)
    assert out["ros_ppg"] == pytest.approx(0.4 * 20 + 0.3 * 16 + 0.3 * 23.0)


def test_shrinkage_reaches_guard_anchor():
    # A feed price the raw 24.5 anchor would shield (24.5*1.25 = 30.6)
    # is capped once the anchor is shrunk to 20.33 (cap 25.4).
    shrunk = shrunk_season_ppg(24.5, 8, 13.0)
    assert divergence_guard_cap(
        28.0, played_games=8, season_ppg=shrunk, last4_ppg=16.0,
        played_last4_team_games=4) == pytest.approx(shrunk * 1.25)
    assert divergence_guard_cap(
        28.0, played_games=8, season_ppg=24.5, last4_ppg=16.0,
        played_last4_team_games=4) == 28.0


# ── Availability cap ────────────────────────────────────────────────────────

def test_availability_capped_signals():
    assert availability_capped("Out", None, None)
    assert availability_capped("IR", None, None)
    assert availability_capped(None, 2, None)
    assert availability_capped(None, 0, 0)
    assert availability_capped(None, 1, None, first_forward_week_dark=True)
    assert not availability_capped(None, 1, None,
                                   first_forward_week_dark=False)
    assert not availability_capped("Questionable", 0, 2)
    assert not availability_capped(None, None, None)


def test_availability_cap_limits_ppg_to_position_mean():
    out = _ros("RB", injury_status="Out", position_mean_season_ppg=13.0)
    assert out["ros_ppg"] == pytest.approx(13.0)
    assert out["ros_availability_capped"] is True


def test_availability_cap_fires_on_two_week_absence():
    out = _ros("RB", absence_weeks=2, position_mean_season_ppg=13.0)
    assert out["ros_ppg"] == pytest.approx(13.0)


def test_healthy_player_is_not_capped():
    out = _ros("RB", injury_status="Questionable", absence_weeks=0,
               played_last2_calendar_weeks=2,
               position_mean_season_ppg=13.0)
    assert out["ros_ppg"] == pytest.approx(20.0)
    assert "ros_availability_capped" not in out


def test_availability_cap_without_mean_leaves_price():
    # No position mean in the pipeline: the cap never guesses.
    out = _ros("RB", injury_status="Out")
    assert out["ros_ppg"] == pytest.approx(20.0)


# ── Return state + discount ─────────────────────────────────────────────────

def test_derive_return_state_counts_games_back():
    team = [1, 2, 3, 4, 5, 6, 7, 8]
    # Missed weeks 5-6 (team games), back for 7-8: 2 back, absence 2.
    assert derive_return_state(team, [1, 2, 3, 4, 7, 8]) == (2, 2)
    # One game back.
    assert derive_return_state(team[:7], [1, 2, 3, 4, 7]) == (1, 2)
    # Never missed: no return state.
    assert derive_return_state(team, team) == (None, None)
    # Currently absent (last played is not the team's last game).
    assert derive_return_state(team, [1, 2, 3, 4, 7]) == (None, None)


def test_return_discount_factor_ladder_and_reproof():
    # Start/Sit ladder: 2-3 missed -> 0.95, 4+ -> 0.90, 1 -> 0.98.
    assert return_discount_factor(1, 2, 0.50) == pytest.approx(0.95)
    assert return_discount_factor(1, 4, None) == pytest.approx(0.90)
    assert return_discount_factor(1, 1, None) == pytest.approx(0.98)
    # 2 games back but usage still under the re-proof line: discounted.
    assert return_discount_factor(2, 2, 0.50) == pytest.approx(0.95)
    # 2 games back with usage re-proven: clear.
    assert return_discount_factor(2, 2, 0.90) == pytest.approx(1.0)
    assert return_discount_factor(3, 2, 1.10) == pytest.approx(1.0)
    # No return state: neutral.
    assert return_discount_factor(None, None, None) == pytest.approx(1.0)


def test_return_discount_shades_ros_ppg_until_reproven():
    # Lamb's shape: back 1 game from a 2-week absence, targets halved.
    out = _ros("WR", games_since_return=1, return_absence_weeks=2,
               return_usage_ratio=0.52)
    assert out["ros_ppg"] == pytest.approx(20.0 * 0.95)
    # Same return, usage re-proven over 2 games: untouched.
    out = _ros("WR", games_since_return=2, return_absence_weeks=2,
               return_usage_ratio=0.95)
    assert out["ros_ppg"] == pytest.approx(20.0)
