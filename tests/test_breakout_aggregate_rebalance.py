"""PR6 aggregate rebalance: offseason weights, delta trajectory, 70 cap
when no competition/change signal."""
from datetime import date

import pytest

from data_building.breakout_engine.config import PHASE_WEIGHTS
comp = pytest.importorskip("data_building.breakout_engine.components")
_offseason_role_trajectory_score = comp._offseason_role_trajectory_score
phases_mod = pytest.importorskip("data_building.breakout_engine.phases")
PhaseDetector = phases_mod.PhaseDetector


def test_offseason_weights_sum_and_values():
    w = PHASE_WEIGHTS["offseason"]
    assert w == {"opportunity_opened": 0.20, "competition_removed": 0.00,
                 "competition_added_penalty": 0.10, "team_environment": 0.00,
                 "player_readiness": 0.20, "role_trajectory": 0.25,
                 "confidence": 0.15}
    # competition_removed zeroed by the 2026-12-30 ablation audit; the
    # aggregate renormalizes by active weight, so the dict sums to 0.90.
    assert sum(w.values()) == pytest.approx(0.90)


def _traj(trend_factor, team=None):
    prev = {"snap_share": 0.77, "targets": 107, "carries": 5, "games": 16,
            "trend_factor": trend_factor}
    score, det = _offseason_role_trajectory_score("p1", date(2026, 3, 1), prev, team, "TE")
    return score, det


def test_flat_big_role_no_longer_826():
    score, det = _traj(1.0)
    assert det["trend_score"] <= 35 and det["level_score"] <= 35
    assert det["sample_score"] <= 15 and det["team_bonus"] <= 15
    assert score < 70  # was 82.6 for Fannin/Warren under the level formula


def test_rising_role_beats_flat_role():
    flat, _ = _traj(1.0)
    rising, det = _traj(1.45)
    assert det["trend_score"] == pytest.approx(35.0)
    assert rising > flat + 15


def test_no_change_signal_caps_aggregate_at_70():
    comps = {"opportunity_opened": 0.0, "competition_removed": 0.0,
             "competition_added_penalty": 0.0, "team_environment": 90.0,
             "player_readiness": 95.0, "role_trajectory": 95.0,
             "confidence": 100.0}
    agg = PhaseDetector.calculate_aggregate_score(comps, "offseason")
    assert agg <= 70.0


def test_change_signal_can_exceed_70():
    comps = {"opportunity_opened": 90.0, "competition_removed": 60.0,
             "competition_added_penalty": 0.0, "team_environment": 90.0,
             "player_readiness": 95.0, "role_trajectory": 95.0,
             "confidence": 100.0}
    agg = PhaseDetector.calculate_aggregate_score(comps, "offseason")
    assert agg > 70.0


def test_competition_removed_value_does_not_move_offseason_aggregate():
    # Ablation audit 2026-12-30: competition_removed's offseason weight is
    # 0.00, so for a player who qualifies via opportunity_opened either way,
    # the aggregate must be identical whatever competition_removed says.
    base = {"opportunity_opened": 90.0, "competition_added_penalty": 0.0,
            "team_environment": 90.0, "player_readiness": 95.0,
            "role_trajectory": 95.0, "confidence": 100.0}
    low = PhaseDetector.calculate_aggregate_score(
        {**base, "competition_removed": 0.0}, "offseason")
    high = PhaseDetector.calculate_aggregate_score(
        {**base, "competition_removed": 100.0}, "offseason")
    assert high == pytest.approx(low)
