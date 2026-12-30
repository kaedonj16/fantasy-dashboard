"""PR7 calibration tune: per-position uplift fitted to the surfaced-board
backtest, softened compounding discounts, and the hit/projection coherence
guard. Guards the knobs so a future change re-opens the bias question
deliberately, not silently."""
import pytest

pytest.importorskip("pandas")

from data_building.breakout_engine import multitask_predictions as mp


def test_pr7_uplift_values():
    # PR7 fitted WR 1.22 / TE 1.15 on targets 2023+2024 board bias, confirmed
    # on 2025. RB was already calibrated (-0.10) and is deliberately left at
    # 1.00. WR was refit to 1.00 on 2026-12-30: on the canonical graded
    # candidate pools the 1.22 multiplier overshot (bias +1.52 recent /
    # +0.52 pooled); at 1.00 both pools land inside +/-0.75 with MAE
    # improved. See the _SEASON_PPR_UPLIFT comment in multitask_predictions.
    assert mp._SEASON_PPR_UPLIFT["WR"] == 1.00
    assert mp._SEASON_PPR_UPLIFT["TE"] == 1.15
    assert mp._SEASON_PPR_UPLIFT["RB"] == 1.00
    assert mp._SEASON_PPR_UPLIFT["QB"] == 1.08


def test_expected_games_pr7_floor():
    assert mp._expected_games(17) == 17.0
    # 10-game prior: clamp floor 0.85 -> 17 * (0.5 + 0.5*0.85)
    assert mp._expected_games(10) == pytest.approx(15.725)
    assert mp._expected_games(0) == 17.0


def _pred(monkeypatch, proj_targets, prior_ppg=12.0, hit=0.90):
    monkeypatch.setattr(mp, "calculate_hit_probability", lambda *a, **k: hit)
    prev = {"ppr_ppg": prior_ppg, "games": 17, "targets": 100,
            "carries": 5, "rec_tds": 5.0}
    eff = {"yards_per_target": 8.0, "catch_rate": 0.65, "yards_per_carry": 4.3}
    pu = {"targets": proj_targets, "carries": 5, "snap_share": 0.7}
    return mp.compute_multitask_predictions(
        position="WR", breakout_score=70, readiness_score=80,
        confidence_score=80, role_trajectory_score=70, projected_usage=pu,
        efficiency_metrics=eff, prev_usage=prev, age=24)


def test_coherence_guard_caps_hit_on_decline(monkeypatch):
    out = _pred(monkeypatch, proj_targets=40)  # tiny volume -> decline
    assert out["season1_ppr"] / 17.0 < 12.0
    assert out["hit_probability"] == 0.50


def test_coherence_guard_caps_hit_on_flat(monkeypatch):
    # Volume tuned so the projection lands at ~prior x1.02 — flat, well
    # under the x1.15 hit bar, so an elite hit% is the same contradiction
    # as an outright decline (Kaedon 2026-12-14: flat projections carrying
    # top hit% on the surfaced board). 122 targets (vs 100 at the PR7
    # calibration) because the 2026-12-30 WR uplift refit (1.22 -> 1.00)
    # repriced the same volume lower; the guard semantics are unchanged.
    out = _pred(monkeypatch, proj_targets=122)
    ppg = out["season1_ppr"] / 17.0
    assert 12.0 <= ppg < 12.0 * 1.05
    assert out["hit_probability"] == 0.50


def test_coherence_guard_leaves_growth_alone(monkeypatch):
    out = _pred(monkeypatch, proj_targets=130)  # growth projection
    assert out["season1_ppr"] / 17.0 >= 12.0
    assert out["hit_probability"] == 0.90


def test_growth_cap_headroom_value():
    # Fitted on the canonical backtest grid (+5/+6/+7/+8): +6 unbinds the
    # pool (rows at the cap 350 -> 6 of 1,176) with pooled board bias inside
    # +/-0.75 in both poolings; +8 breaches the gate (RB +0.82).
    assert mp._GROWTH_CAP_MIN_HEADROOM_PPG == 6.0


def _cap_pred(prior_ppg, proj_targets, pos="WR", prior_targets=60,
              ypt=7.0, cr=0.60, share=None):
    prev = {"ppr_ppg": prior_ppg, "games": 17, "targets": prior_targets,
            "carries": 10, "rec_tds": 3.0}
    eff = {"yards_per_target": ypt, "catch_rate": cr, "yards_per_carry": 4.5}
    pu = {"targets": proj_targets, "carries": 10, "snap_share": 0.7}
    return mp.compute_multitask_predictions(
        position=pos, breakout_score=70, readiness_score=80,
        confidence_score=80, role_trajectory_score=70, projected_usage=pu,
        efficiency_metrics=eff, prev_usage=prev, age=24,
        contested_share_targets=share)


def test_growth_cap_headroom_unbinds_low_prior():
    # Prior 5.0 PPG: the old percentage cap was 7.75 PPG (the Matthew Golden
    # structural ban). This raw projection (~10.1 PPG) sits between the old
    # cap and the headroom cap (11.0) and must survive whole.
    out = _cap_pred(5.0, 85)
    ppg = out["season1_ppr"] / 17.0
    assert ppg > 5.0 * 1.35 + 1.0  # above the OLD cap
    assert ppg < 5.0 + mp._GROWTH_CAP_MIN_HEADROOM_PPG  # under the new cap


def test_growth_cap_headroom_still_caps_low_prior():
    # Absurd volume on the same low prior: the headroom is a cap, not a
    # removal — the projection lands exactly at prior + HEADROOM.
    out = _cap_pred(5.0, 400, ypt=9.0, cr=0.70)
    assert out["season1_ppr"] / 17.0 == pytest.approx(
        5.0 + mp._GROWTH_CAP_MIN_HEADROOM_PPG)


def test_growth_cap_percentage_term_governs_established_prior():
    # RB prior 14.5: the x1.35 term (20.575 PPG) exceeds prior + HEADROOM
    # (20.5), so the percentage cap is the binding one — and still binds.
    out = _cap_pred(14.5, 500, pos="RB", prior_targets=80, ypt=9.0, cr=0.70)
    assert out["season1_ppr"] / 17.0 == pytest.approx(14.5 * 1.35 + 1.0, abs=0.02)
