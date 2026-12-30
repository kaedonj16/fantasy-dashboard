"""Round 3 scoring: (1) the aggregate curve slope softens 2.3 -> 1.45 so
the raw-aggregate middle - where actual breakouts concentrate - is not
crushed under the board floor; (2) the board blend gains a projected-
growth term (0.20, delta damped 0.85) carved out of the hit-probability weight, mirrored in
season_grading so the graded track record ranks identically."""
import pytest

pytest.importorskip("pandas")
bapi = pytest.importorskip("dashboard_services.breakout_api")
sg = pytest.importorskip("data_building.breakout_engine.season_grading")
phases = pytest.importorskip("data_building.breakout_engine.phases")
config = pytest.importorskip("data_building.breakout_engine.config")


def test_curve_slope_softened():
    assert config.BREAKOUT_CURVE_SLOPE == pytest.approx(1.45)
    assert config.BREAKOUT_CURVE_PIVOT == pytest.approx(55.0)


def test_mid_profile_no_longer_crushed():
    # A Golden-like component profile (2025 build). At slope 2.3 under the
    # original weights this scored 22.5; the 1.45 slope lifted it to ~34.5.
    # The 2026-12-30 ablation audit then zeroed competition_removed's
    # offseason weight (the component is anti-predictive on 786 graded
    # candidates), and this profile leans on competition_removed = 69 --
    # exactly the shape the ablation discredits -- so it now lands at
    # ~29.9: still below the board floor on components alone (the growth
    # blend term is what can lift such a profile), and still far above
    # the ~15 the 2.3 slope would give the same profile today.
    comps = {
        "opportunity_opened": 25.0,
        "competition_removed": 69.0,
        "competition_added_penalty": -4.0,
        "team_environment": 39.0,
        "player_readiness": 68.0,
        "role_trajectory": 30.0,
        "confidence": 55.0,
    }
    score = phases.PhaseDetector.calculate_aggregate_score(comps, "offseason")
    assert score == pytest.approx(29.9, abs=0.6)
    assert score > 25.0


def test_growth_score_scaling_and_clamps():
    g = bapi._projected_growth_score
    # +2 PPG growth, damped 0.85 -> (1.7+1)/6 = 0.45
    assert g({"season1_ppr": 12 * 17, "prev_ppr_ppg": 10.0}) == pytest.approx(0.45)
    # Flat projection -> (0+1)/6 (damping does not move a zero delta)
    assert g({"season1_ppr": 10 * 17, "prev_ppr_ppg": 10.0}) == pytest.approx(1 / 6)
    # Deep decline clamps to 0; huge growth clamps to 1.
    assert g({"season1_ppr": 5 * 17, "prev_ppr_ppg": 10.0}) == 0.0
    assert g({"season1_ppr": 20 * 17, "prev_ppr_ppg": 10.0}) == 1.0
    # Missing fields fail soft to None.
    assert g({"breakout_opportunity_score": 50}) is None
    assert g({"season1_ppr": "x", "prev_ppr_ppg": 10.0}) is None


def test_blend_includes_growth_term():
    cand = {"breakout_opportunity_score": 50, "hit_probability": 0.30,
            "season1_ppr": 12 * 17, "prev_ppr_ppg": 10.0}
    # weights: 0.5 score / 0.3 hit prob / 0.2 growth(0.45)
    # 0.5*0.50 + 0.3*0.30 + 0.2*0.45 = 0.43
    assert bapi._breakout_blend(cand) == pytest.approx(0.43, abs=1e-4)


def test_blend_fail_soft_without_projection():
    cand = {"breakout_opportunity_score": 50, "hit_probability": 0.30}
    # Old two-term form: 0.5*0.50 + 0.5*0.30 = 0.40
    assert bapi._breakout_blend(cand) == pytest.approx(0.40, abs=1e-4)


def test_blend_growth_rewards_projected_step_change():
    mover = {"breakout_opportunity_score": 40, "hit_probability": 0.10,
             "season1_ppr": 14 * 17, "prev_ppr_ppg": 10.0}
    flat = {"breakout_opportunity_score": 40, "hit_probability": 0.10,
            "season1_ppr": 10 * 17, "prev_ppr_ppg": 10.0}
    assert bapi._breakout_blend(mover) > bapi._breakout_blend(flat)


def test_season_grading_mirror_matches_api():
    row = {"breakout_opportunity_score": 50, "hit_probability": 0.30,
           "season1_ppr": 12 * 17, "prev_ppr_ppg": 10.0}
    assert sg._board_blend(row) == pytest.approx(
        bapi._breakout_blend(row), abs=1e-4)
    # The DB loader's cd_ extract keys resolve identically.
    row_cd = {"breakout_opportunity_score": 50, "hit_probability": 0.30,
              "cd_season1_ppr": 12 * 17, "cd_prev_ppr_ppg": 10.0}
    assert sg._board_blend(row_cd) == pytest.approx(
        bapi._breakout_blend(row), abs=1e-4)
    # And the fail-soft path matches too.
    bare = {"breakout_opportunity_score": 50, "hit_probability": 0.30}
    assert sg._board_blend(bare) == pytest.approx(
        bapi._breakout_blend(bare), abs=1e-4)
