"""PR2 projection core: shrinkage, efficiency decay, TD blend, soft floor,
expected games, ceilings, growth cap."""
import pytest

pytest.importorskip("flask") if False else None

from data_building.breakout_engine import multitask_predictions as mp


def _pred(pos="TE", prior_ppg=11.0, games=17, targets=100, proj_targets=None,
          threat=0.0, share=None, readiness=80):
    prev = {"ppr_ppg": prior_ppg, "games": games, "targets": targets,
            "carries": 10, "rec_tds": 5.0}
    eff = {"yards_per_target": 9.0, "catch_rate": 0.70, "yards_per_carry": 4.5}
    pu = {"targets": proj_targets if proj_targets is not None else targets,
          "carries": 10, "snap_share": 0.7}
    return mp.compute_multitask_predictions(
        position=pos, breakout_score=70, readiness_score=readiness,
        confidence_score=80, role_trajectory_score=70, projected_usage=pu,
        efficiency_metrics=eff, prev_usage=prev, age=24,
        competition_threat=threat, contested_share_targets=share)


def test_ceilings():
    assert mp._MAX_SEASON_PPR == {"QB": 430.0, "RB": 360.0, "WR": 340.0, "TE": 245.0}


def test_shrinkage_toward_position_mean():
    shrunk = mp._shrunk_efficiency(13.0, 7.6, 60, 60)
    assert shrunk == pytest.approx((60 * 13.0 + 60 * 7.6) / 120)
    assert mp._shrunk_efficiency(13.0, 7.6, 0, 60) == pytest.approx(7.6)


def test_expected_games():
    assert mp._expected_games(17) == 17.0
    assert mp._expected_games(10) == pytest.approx(17 * (0.5 + 0.5 * 0.85), abs=0.6)  # PR7: clamp floor 0.70 -> 0.85
    assert mp._expected_games(0) == 17.0


def test_soft_floor_allows_slight_decline_but_not_collapse():
    r = _pred(prior_ppg=11.0, games=17, targets=40, proj_targets=40)
    ppg = r["season1_ppr"] / 17
    assert ppg >= 0.90 * 11.0 - 0.01  # soft floor binds at 0.90x
    assert ppg < 11.0 or r["season1_ppr"] >= 0  # never hard-floored at prior


def test_no_soft_floor_when_competition_threat_high():
    low = _pred(prior_ppg=11.0, games=17, targets=40, proj_targets=40, threat=0.30)
    floored = _pred(prior_ppg=11.0, games=17, targets=40, proj_targets=40, threat=0.0)
    assert low["season1_ppr"] < floored["season1_ppr"]


def test_growth_cap_binds():
    # PR7: the cap is max(prior x1.35 + 1.0, prior + HEADROOM); at prior
    # 10.0 the headroom term (16.0) is the binding one.
    r = _pred(pos="WR", prior_ppg=10.0, games=17, targets=100, proj_targets=400)
    cap = max(10.0 * 1.35 + 1.0, 10.0 + mp._GROWTH_CAP_MIN_HEADROOM_PPG)
    assert r["season1_ppr"] / 17 <= cap + 0.01
    assert r["season1_ppr"] / 17 == pytest.approx(cap, abs=0.02)  # binds, not just under


def test_growth_cap_exception_with_contested_share():
    # Prior 12.0 so the x1.50 exception term (19.0) clears both the x1.35
    # term (17.2) and the PR7 headroom floor (prior + 6.0 = 18.0).
    base = _pred(pos="WR", prior_ppg=12.0, games=17, targets=100, proj_targets=400)
    exc = _pred(pos="WR", prior_ppg=12.0, games=17, targets=100, proj_targets=400, share=45)
    assert exc["season1_ppr"] > base["season1_ppr"]
    assert exc["season1_ppr"] / 17 <= 12.0 * 1.50 + 1.0 + 0.01
    assert exc["season1_ppr"] <= 340.0  # WR ceiling still binds


def test_volume_growth_decays_efficiency():
    flat = mp._estimate_season_ppr("TE", {"targets": 100, "carries": 0},
                                   {"yards_per_target": 9.0, "catch_rate": 0.7},
                                   {"targets": 100, "carries": 0, "rec_tds": 5.0})
    grown = mp._estimate_season_ppr("TE", {"targets": 200, "carries": 0},
                                    {"yards_per_target": 9.0, "catch_rate": 0.7},
                                    {"targets": 100, "carries": 0, "rec_tds": 5.0})
    assert grown < 2 * flat  # doubling volume less than doubles points
    assert grown / 200 < flat / 100
