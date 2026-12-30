"""PR4: one hit definition (grading 1.15x), boosts removed, curve capped,
global-borrowing positions served by the fitted model (Platt intercept
when thin, the plain _global block once a position clears the hit bar),
retrained model has no hand-curve positions."""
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


def test_qb_uses_global_block():
    assert "QB" not in MODEL["positions"]
    assert "QB" not in MODEL["curve_positions"]
    # v2 (pooled 2018-2024 retrain): QB has 25 training hits, above the
    # trainer's 15-hit min-hits bar, so QB borrows the _global block
    # directly. The v1 model (2022-2024 only, 10 QB hits) needed the
    # Platt intercept correction for that borrow; the intercept path is
    # only for sub-15-hit borrowers, and the hand curve is never used.
    assert "QB" not in (MODEL.get("position_intercepts") or {})
    feats = {f: 50.0 for f in mp._HIT_MODEL_FEATURES}
    p = mp._hit_prob_from_model(MODEL, "QB", feats)
    assert p is not None and 0.0 < p < 1.0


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
