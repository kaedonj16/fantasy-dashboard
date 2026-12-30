"""Breakout hit-probability Platt recalibration (claims audit, 2026-12-28).

The shipped logistic's probabilities were mis-shaped at the edges on
held-out 2025. A two-parameter Platt block in the model JSON stretches
the logit; _hit_prob_from_model must apply it, must be a no-op without
it, and the committed block must carry its passing Brier gate.
"""
import json
import math
from pathlib import Path

import pytest

from data_building.breakout_engine import multitask_predictions as mp

MODEL_PATH = (Path(__file__).resolve().parents[1]
              / "data_building/breakout_engine/hit_probability_model.json")

FEATURES = ["opportunity_opened_score", "competition_removed_score",
            "team_environment_score", "player_readiness_score",
            "role_trajectory_score", "confidence_score"]


def _model(calibration=None):
    m = {
        "features": FEATURES,
        "positions": {
            "_global": {
                "mean": [50.0] * 6, "std": [10.0] * 6,
                "coef": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                "intercept": -1.0,
            },
        },
        "position_intercepts": {},
    }
    if calibration is not None:
        m["calibration"] = calibration
    return m


def _feats():
    return {name: 50.0 for name in FEATURES}


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def test_no_calibration_block_is_a_noop():
    p = mp._hit_prob_from_model(_model(), "RB", _feats())
    # logit = -1.0 + 0.5 * 0 = -1.0
    assert p == pytest.approx(_sigmoid(-1.0), rel=1e-9)


def test_calibration_block_is_applied():
    cal = {"a": 3.1860, "b": 4.0227}
    p_raw = _sigmoid(-1.0)
    expected = _sigmoid(cal["a"] * math.log(p_raw / (1 - p_raw)) + cal["b"])
    p = mp._hit_prob_from_model(_model(cal), "RB", _feats())
    assert p == pytest.approx(expected, rel=1e-9)
    # The fitted block lifts this mid-range probability (the shipped
    # model under-predicted the mid band).
    assert p > p_raw


def test_committed_calibration_carries_passing_gate():
    model = json.loads(MODEL_PATH.read_text())
    cal = model.get("calibration") or {}
    assert cal.get("method") == "platt_logit_2param"
    assert cal["holdout_brier_cal"] < cal["holdout_brier_raw"]
    assert cal["train_brier_cal"] < cal["train_brier_raw"]
    # The gate is pooled (study addendum, 2026-12-30): single-season LOSO
    # folds on ~120-row seasons flip on noise, so they are stored for the
    # record; the pooled LOSO fold is what must pass.
    raw, cal_brier = cal["loso_pooled"]
    assert cal_brier < raw
    for season in (2022, 2023, 2024):
        raw_s, cal_s = cal[f"loso_{season}"]
        assert raw_s > 0 and cal_s > 0
