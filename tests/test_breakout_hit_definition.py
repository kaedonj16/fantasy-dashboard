"""PR4: one hit definition (grading 1.15x), boosts removed, curve capped,
Platt intercept for global-borrowing positions, retrained model has no
hand-curve positions."""
import json
import pathlib

import pytest

mp = pytest.importorskip("data_building.breakout_engine.multitask_predictions")

MODEL = json.loads((pathlib.Path(__file__).resolve().parents[1] /
                    "data_building/breakout_engine/hit_probability_model.json").read_text())


def test_model_trained_on_canonical_definition():
    assert "1.15x prior PPG" in MODEL["hit_def"]
    assert ">= 7 PPG" in MODEL["hit_def"]
    assert MODEL["target"] == "breakout"


def test_no_curve_positions_and_te_has_own_block():
    assert MODEL["curve_positions"] == []
    assert "TE" in MODEL["positions"]  # fitted block, not the hand curve
    assert MODEL["positions"]["TE"]["auc"] >= MODEL["positions"]["_global"]["auc"]


def test_qb_uses_global_plus_platt_intercept():
    assert "QB" not in MODEL["positions"]
    assert MODEL["position_intercepts"]["QB"] == pytest.approx(0.5483, abs=0.01)
    feats = {f: 50.0 for f in mp._HIT_MODEL_FEATURES}
    with_intercept = mp._hit_prob_from_model(MODEL, "QB", feats)
    bare = dict(MODEL); bare["position_intercepts"] = {}
    without = mp._hit_prob_from_model(bare, "QB", feats)
    assert with_intercept > without  # positive QB intercept lifts the global block


def test_curve_boosts_removed_and_cap_binds(monkeypatch):
    monkeypatch.setattr(mp, "_load_hit_model", lambda: None)
    # TE score 80 on the old curve+boosts gave ~0.48+0.13. Now capped at
    # 2.5 * TE base rate (0.12) = 0.30 with no additive boosts.
    p = mp.calculate_hit_probability(80, 90, 90, "TE", opportunity_score=100,
                                     role_trajectory_score=100)
    assert p <= 2.5 * mp._BASE_HIT_RATE["TE"] + 1e-9
    assert p == pytest.approx(0.30, abs=0.011)


def test_trainer_defaults_are_canonical():
    src = (pathlib.Path(__file__).resolve().parents[1] /
           "data_building/breakout_engine/train_hit_probability.py").read_text()
    assert 'default="breakout"' in src
    assert "default=1.15" in src
    assert "default=0.0" in src
