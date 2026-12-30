"""Named-test library legs in the season breakout engine.

Covers breakout_engine_test_legs_brief_2026-12-25.md Steps 1, 2 and 2b:
adjusted (games-played) share legs in readiness, the exp-2 profile
qualification path, the exp-1 rookie-profile candidate path, TE
watchlist-only treatment, the empty QB library, and the rule that missing
adjusted data is no signal (never a fabricated default).
"""
import pytest

pytest.importorskip("pandas")

from data_building.breakout_engine.components import (
    calculate_player_readiness_score,
    _share_fraction,
)
from data_building.breakout_engine.config import (
    SHARE_BUCKETS_WR_TARGET,
    READINESS_SHARE_MAX,
    READINESS_SHARE_TE_MAX,
)
from data_building.breakout_engine.phases import PhaseDetector
from data_building.breakout_engine.profile_gates import evaluate_library_profile


# ── profile gates: exp-2 incumbent tests ────────────────────────────────────

def test_wr_22_25_passes():
    r = evaluate_library_profile(
        "WR", 2, {"adj_target_share": 0.24, "adj_air_share": 0.28, "games": 15})
    assert r["passed"] and r["test"] == "WR 22/25" and r["path"] == "exp2"


def test_wr_22_25_fails_under_either_leg():
    r = evaluate_library_profile(
        "WR", 2, {"adj_target_share": 0.24, "adj_air_share": 0.20, "games": 15})
    assert not r["passed"] and not r["data_missing"]


def test_rb_60_10_passes():
    r = evaluate_library_profile(
        "RB", 2, {"snap_share": 0.63, "adj_target_share": 0.11, "games": 16})
    assert r["passed"] and r["test"] == "RB 60/10"


def test_rb_55_7_passes_when_60_10_fails():
    # Split-backfield shape: snap between 55% and 60%, thin target share,
    # efficient receiving — the Gibbs profile 60/10 structurally misses.
    r = evaluate_library_profile(
        "RB", 2, {"snap_share": 0.57, "adj_target_share": 0.06, "games": 16,
                  "receptions": 52, "receiving_yards": 416})
    assert r["passed"] and r["test"] == "RB 55/7" and r["path"] == "exp2"


def test_rb_60_10_takes_precedence_when_both_pass():
    r = evaluate_library_profile(
        "RB", 2, {"snap_share": 0.63, "adj_target_share": 0.11, "games": 16,
                  "receptions": 60, "receiving_yards": 480})
    assert r["passed"] and r["test"] == "RB 60/10"


def test_rb_55_7_fails_under_ypr_leg():
    r = evaluate_library_profile(
        "RB", 2, {"snap_share": 0.57, "adj_target_share": 0.06, "games": 16,
                  "receptions": 50, "receiving_yards": 300})
    assert not r["passed"]


def test_rb_55_7_requires_library_games_floor():
    # Same rates over 8 games: the library mined 55/7 on gp >= 10 seasons,
    # so the ypr leg stays dark and the gate cannot open.
    from data_building.breakout_engine.profile_gates import (
        _yards_per_reception)
    usage = {"snap_share": 0.57, "adj_target_share": 0.06, "games": 8,
             "receptions": 30, "receiving_yards": 240}
    assert _yards_per_reception(usage) is None
    r = evaluate_library_profile("RB", 2, usage)
    assert not r["passed"]


def test_rb_55_7_missing_receptions_cannot_pass():
    from data_building.breakout_engine.profile_gates import (
        _yards_per_reception)
    usage = {"snap_share": 0.57, "adj_target_share": 0.06, "games": 16}
    assert _yards_per_reception(usage) is None
    r = evaluate_library_profile("RB", 2, usage)
    assert not r["passed"]


def test_rb_55_7_flag_off_restores_60_10_only(monkeypatch):
    import data_building.breakout_engine.profile_gates as pg
    monkeypatch.setattr(pg, "PROFILE_GATE_RB_557_ENABLED", False)
    r = evaluate_library_profile(
        "RB", 2, {"snap_share": 0.57, "adj_target_share": 0.06, "games": 16,
                  "receptions": 52, "receiving_yards": 416})
    assert not r["passed"] and r["test"] == "RB 60/10"


def test_te_15_15_is_watchlist_only():
    r = evaluate_library_profile(
        "TE", 2, {"adj_target_share": 0.17, "adj_air_share": 0.16, "games": 16})
    assert r["watchlist_pass"] and not r["passed"]


def test_qb_has_no_gate():
    r = evaluate_library_profile(
        "QB", 2, {"adj_target_share": 0.9, "adj_air_share": 0.9, "games": 16})
    assert r["path"] is None and not r["passed"]


def test_missing_adjusted_data_cannot_pass():
    r = evaluate_library_profile("WR", 2, {"games": 15})
    assert not r["passed"] and r["data_missing"]


def test_full_season_share_is_not_a_substitute():
    # Only the v1 full-season target_share present: the adjusted legs must
    # stay dark rather than silently reading the weaker definition.
    r = evaluate_library_profile(
        "WR", 2, {"target_share": 0.30, "games": 15})
    assert not r["passed"] and r["data_missing"]


# ── profile gates: exp-1 rookie-profile candidate path ──────────────────────
# The path ships HELD (PROFILE_GATE_EXP1_ENABLED defaults False, 2026-12-30:
# backward eras flatter it, the recent window graded 1/7). These tests cover
# the path's logic with the flag switched on; the hold itself is tested below.

def _exp1_on(monkeypatch):
    monkeypatch.setattr(
        "data_building.breakout_engine.profile_gates.PROFILE_GATE_EXP1_ENABLED",
        True)


def test_exp1_held_by_default():
    from data_building.breakout_engine.config import PROFILE_GATE_EXP1_ENABLED
    assert PROFILE_GATE_EXP1_ENABLED is False
    r = evaluate_library_profile(
        "WR", 1, {"rec_yards": 900, "games": 16, "yards_per_target": 8.4})
    assert r["path"] is None and not r["passed"]


def test_wr_exp1_volume_efficiency_passes(monkeypatch):
    _exp1_on(monkeypatch)
    r = evaluate_library_profile(
        "WR", 1, {"rec_yards": 900, "games": 16, "yards_per_target": 8.4})
    assert r["passed"] and r["path"] == "exp1"


def test_rb_exp1_receiving_pair_passes(monkeypatch):
    _exp1_on(monkeypatch)
    r = evaluate_library_profile(
        "RB", 1, {"adj_target_share": 0.12, "adj_rec_yd_share": 0.07,
                  "games": 15, "rush_yards": 300})
    assert r["passed"] and "receiving" in r["test"]


def test_rb_exp1_carry_pair_passes(monkeypatch):
    _exp1_on(monkeypatch)
    r = evaluate_library_profile(
        "RB", 1, {"adj_carry_share": 0.45, "rush_yards": 850, "games": 16,
                  "adj_target_share": 0.03, "adj_rec_yd_share": 0.01})
    assert r["passed"] and "carry" in r["test"]


def test_exp3_has_no_profile_path():
    # Year 3 frame was rejected for the engine (persistence, not step-change).
    r = evaluate_library_profile(
        "WR", 3, {"adj_target_share": 0.30, "adj_air_share": 0.35, "games": 16})
    assert r["path"] is None and not r["passed"]


# ── aggregate gate integration ──────────────────────────────────────────────

_GATE_SCORES = {
    "opportunity_opened": 20.0, "competition_removed": 10.0,
    "competition_added_penalty": 0.0, "team_environment": 70.0,
    "player_readiness": 49.0, "role_trajectory": 59.0, "confidence": 80.0,
}


def test_profile_pass_opens_qualification_gate():
    from data_building.breakout_engine.config import BREAKOUT_GATE_FAIL_CAP
    base = PhaseDetector.calculate_aggregate_score(_GATE_SCORES, "offseason")
    prof = PhaseDetector.calculate_aggregate_score(
        _GATE_SCORES, "offseason", profile_gate={"passed": True})
    assert base == BREAKOUT_GATE_FAIL_CAP
    assert prof > BREAKOUT_GATE_FAIL_CAP


def test_watchlist_pass_does_not_open_gate():
    from data_building.breakout_engine.config import BREAKOUT_GATE_FAIL_CAP
    watch = PhaseDetector.calculate_aggregate_score(
        _GATE_SCORES, "offseason",
        profile_gate={"passed": False, "watchlist_pass": True})
    assert watch == BREAKOUT_GATE_FAIL_CAP


def test_default_callers_unaffected():
    # No profile_gate argument = pre-change behavior exactly.
    a = PhaseDetector.calculate_aggregate_score(_GATE_SCORES, "offseason")
    b = PhaseDetector.calculate_aggregate_score(
        _GATE_SCORES, "offseason", profile_gate=None)
    assert a == b


# ── readiness share legs ────────────────────────────────────────────────────

def _readiness(position, prev_usage, years_exp=2):
    meta = {"age": 23, "years_exp": years_exp}
    return calculate_player_readiness_score(
        "p1", position, 2026, meta, prev_usage)


def test_share_fraction_buckets_and_missing():
    assert _share_fraction(None, SHARE_BUCKETS_WR_TARGET) is None
    assert _share_fraction(0.26, SHARE_BUCKETS_WR_TARGET) == 1.0
    assert _share_fraction(0.22, SHARE_BUCKETS_WR_TARGET) == 0.85
    assert _share_fraction(0.0, SHARE_BUCKETS_WR_TARGET) == 0.0


def test_wr_readiness_rewards_adjusted_shares():
    base = {"games": 15, "targets": 90, "yards_per_target": 7.0,
            "catch_rate": 0.62}
    with_shares = dict(base, adj_target_share=0.24, adj_air_share=0.28)
    s_base, d_base = _readiness("WR", base)
    s_new, d_new = _readiness("WR", with_shares)
    assert d_new["share_data_available"] and d_new["share_score"] > 0
    assert not d_base["share_data_available"] and d_base["share_score"] == 0
    assert s_new > s_base


def test_te_share_credit_capped_at_watchlist_weight():
    usage = {"games": 16, "targets": 95, "yards_per_target": 7.5,
             "catch_rate": 0.68, "adj_target_share": 0.20,
             "adj_air_share": 0.20}
    _, d = _readiness("TE", usage)
    assert 0 < d["share_score"] <= READINESS_SHARE_TE_MAX


def test_rb_readiness_uses_yards_per_rec_and_fd():
    base = {"games": 16, "carries": 180, "targets": 50, "receptions": 40,
            "yards_per_carry": 4.4, "yards_per_target": 6.0,
            "rec_yards": 360}
    with_fd = dict(base, rush_fd_rate=0.27)
    _, d_base = _readiness("RB", base)
    _, d_fd = _readiness("RB", with_fd)
    assert d_fd["fd_efficiency_score"] > 0
    assert d_base["fd_efficiency_score"] == 0


def test_qb_readiness_has_no_share_legs():
    usage = {"games": 16, "pass_attempts": 500, "attempts": 500,
             "yards_per_attempt": 7.4, "pass_td_rate": 0.045,
             "adj_target_share": 0.5, "adj_air_share": 0.5}
    _, d = _readiness("QB", usage, years_exp=2)
    assert d["share_score"] == 0


def test_readiness_share_score_within_max():
    usage = {"games": 17, "targets": 150, "yards_per_target": 8.0,
             "catch_rate": 0.66, "adj_target_share": 0.30,
             "adj_air_share": 0.35, "fd_per_target": 0.46}
    _, d = _readiness("WR", usage)
    assert d["share_score"] <= READINESS_SHARE_MAX
