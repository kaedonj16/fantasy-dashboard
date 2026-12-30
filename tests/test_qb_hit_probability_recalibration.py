"""QB hit-probability recalibration (2026-12-30).

QB has no fitted block in hit_probability_model.json — it borrows _global —
and the shipped QB probabilities are badly miscalibrated on the canonical
graded pool (score seasons 2016-2024, n=49 graded QBs, 30 hits / 61.2%
realized): CITM -0.198, Brier 0.561 vs 0.237 for the base-rate forecaster,
AUC 0.240. calculate_hit_probability therefore Platt-recalibrates the QB
model output with the _QB_RECAL_* constants (LOSO on the graded pool:
CITM +0.009, Brier 0.207). These tests pin the wiring:

  - the layer applies to QB only while QB borrows the _global block,
  - it never touches RB/WR/TE outputs,
  - it switches off if a model ever gives QB its own fitted block.
"""
import math

import pytest

mp = pytest.importorskip("data_building.breakout_engine.multitask_predictions")

N = len(mp._HIT_MODEL_FEATURES)


def _block(coef, intercept, mean=0.0, std=1.0):
    return {"mean": [mean] * N, "std": [std] * N, "coef": list(coef), "intercept": intercept}


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _recal(p):
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return _sigmoid(mp._QB_RECAL_SLOPE * math.log(p / (1.0 - p)) + mp._QB_RECAL_INTERCEPT)


def test_qb_borrowing_global_block_is_recalibrated(monkeypatch):
    # _global-only model, intercept 3.0 -> raw prob sigmoid(3) ~= 0.953.
    model = {"features": list(mp._HIT_MODEL_FEATURES),
             "positions": {"_global": _block([0.0] * N, 3.0)}}
    monkeypatch.setattr(mp, "_load_hit_model", lambda: model)
    p = mp.calculate_hit_probability(10, 10, 10, "QB")
    expected = round(min(max(_recal(_sigmoid(3.0)), 0.01), 0.95), 3)
    assert p == pytest.approx(expected, abs=1e-9)
    assert p != 0.95  # the recalibration actually moved it


def test_other_positions_are_not_recalibrated(monkeypatch):
    model = {"features": list(mp._HIT_MODEL_FEATURES),
             "positions": {"_global": _block([0.0] * N, 3.0)}}
    monkeypatch.setattr(mp, "_load_hit_model", lambda: model)
    # RB also borrows _global in this fake model; only QB gets the layer.
    assert mp.calculate_hit_probability(10, 10, 10, "RB") == 0.95
    assert mp.calculate_hit_probability(10, 10, 10, "WR") == 0.95
    assert mp.calculate_hit_probability(10, 10, 10, "TE") == 0.95


def test_qb_with_own_block_skips_recalibration(monkeypatch):
    model = {"features": list(mp._HIT_MODEL_FEATURES),
             "positions": {"_global": _block([0.0] * N, -3.0),
                           "QB": _block([0.0] * N, 3.0)}}
    monkeypatch.setattr(mp, "_load_hit_model", lambda: model)
    assert mp.calculate_hit_probability(10, 10, 10, "QB") == 0.95


def test_committed_model_qb_matches_recal_of_raw_model_output():
    model = mp._load_hit_model()
    assert model is not None and "QB" not in (model.get("positions") or {})
    feats = {f: 50.0 for f in mp._HIT_MODEL_FEATURES}
    raw = mp._hit_prob_from_model(model, "QB", feats)
    got = mp.calculate_hit_probability(
        50, feats["player_readiness_score"], feats["confidence_score"], "QB",
        opportunity_score=feats["opportunity_opened_score"],
        role_trajectory_score=feats["role_trajectory_score"],
        competition_removed_score=feats["competition_removed_score"],
        team_environment_score=feats["team_environment_score"])
    assert got == pytest.approx(round(min(max(_recal(raw), 0.01), 0.95), 3), abs=1e-9)


def test_committed_model_other_positions_match_raw_model_output():
    model = mp._load_hit_model()
    feats = {f: 50.0 for f in mp._HIT_MODEL_FEATURES}
    for pos in ("RB", "WR", "TE"):
        raw = mp._hit_prob_from_model(model, pos, feats)
        got = mp.calculate_hit_probability(
            50, feats["player_readiness_score"], feats["confidence_score"], pos,
            opportunity_score=feats["opportunity_opened_score"],
            role_trajectory_score=feats["role_trajectory_score"],
            competition_removed_score=feats["competition_removed_score"],
            team_environment_score=feats["team_environment_score"])
        assert got == pytest.approx(round(min(max(raw, 0.01), 0.95), 3), abs=1e-9)


def test_recalibration_compresses_extremes_toward_base_rate():
    # The shipped QB outputs run to the clamps; the recalibrated values must
    # sit in a sane band around the graded pool's 61.2% realized rate.
    for raw in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95):
        out = mp._qb_recalibrated(raw)
        assert 0.25 <= out <= 0.96
    # Negative slope: a higher shipped prob recalibrates LOWER (the global
    # block's QB ranking is inverted on the graded pool — see module note).
    assert mp._qb_recalibrated(0.9) < mp._qb_recalibrated(0.1)
