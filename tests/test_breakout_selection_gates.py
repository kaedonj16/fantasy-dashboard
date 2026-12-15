"""PR5 selection gates: sophomore ceilings, TE top-N 10, regression
disqualifier deleted -> projected_decline flag, TE readiness threshold 85."""
import pathlib

import pytest

from data_building.breakout_engine import config as cfg

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_min_exp_is_1_and_sophomore_ceilings():
    assert cfg.ESTABLISHED_PPG_MIN_EXP == 1
    assert cfg.ESTABLISHED_PRODUCER_PPG_SOPHOMORE == {
        "QB": 19.0, "RB": 14.0, "WR": 14.0, "TE": 12.0}


def test_ceiling_helper():
    f = cfg.established_ppg_ceiling
    assert f("TE", 0) is None
    assert f("TE", 1) == 12.0
    assert f("TE", 2) == cfg.ESTABLISHED_PRODUCER_PPG["TE"] == 10.5
    # Screenshot trio stay eligible as sophomores (a real leap is plausible):
    assert 11.65 < f("TE", 1) and 11.09 < f("TE", 1)
    # ...but a sophomore already at TE1-3 level does not:
    assert 12.5 >= f("TE", 1)


def test_te_top_n_is_10():
    assert cfg.ESTABLISHED_PRODUCER_TOP_N["TE"] == 10


def test_regression_disqualifier_deleted_flag_stored():
    src = (ROOT / "data_building/breakout_engine/build_historical_scores.py").read_text()
    assert "skipped_regression += 1" not in src
    assert 'result["projected_decline"]' in src


def test_te_readiness_threshold_split():
    assert cfg.TE_ESTABLISHED_TARGETS == 85
    assert cfg.WR_ESTABLISHED_TARGETS == 60
    src = (ROOT / "data_building/breakout_engine/components.py").read_text()
    assert "TE_ESTABLISHED_TARGETS if position == \"TE\"" in src


def test_readiness_te_70_targets_not_established():
    comp = pytest.importorskip("data_building.breakout_engine.components")
    calculate_player_readiness_score = comp.calculate_player_readiness_score
    meta = {"age": 24, "years_exp": 3}
    te70, det_te = calculate_player_readiness_score(
        "p1", "TE", 2025, meta, {"targets": 70, "carries": 0, "games": 17})
    wr70, _ = calculate_player_readiness_score(
        "p2", "WR", 2025, meta, {"targets": 70, "carries": 0, "games": 17})
    te90, _ = calculate_player_readiness_score(
        "p3", "TE", 2025, meta, {"targets": 90, "carries": 0, "games": 17})
    # 70 targets: WR clears established (+20 usage baseline), TE does not (needs 85).
    assert wr70 > te70
    assert te90 > te70
