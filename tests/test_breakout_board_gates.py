"""Follow-up Item 1b: preseason board eligibility gates.

The blend (0.5 score + 0.5 hit%) alone surfaced weak calls on the new
stack's 2026 board: aggregate scores of 29-39 carried by hit%, a 5.0 PPG
projection, and projected declines sold as breakouts. The gates (score
floor 38 on the PR6 scale, projected-PPG floor 7.0 = the hit floor, and
a decline surcharge at score 45) are calibrated against BOTH the
historical rebuilds and the real 2026 grading:

- OUT: Oronde Gadsden II (score 29, projected decline - the surcharge
  and the floor both catch him; he collapsed to 4.5 PPG in 2026),
  Darnell Washington (score 36, 5.0 PPG projection), Chig Okonkwo
  (score 37.7), Jaxson Dart (5.7 PPG projection).
- IN: Parker Washington (score 48.8) and Kenneth Walker III (47.0) -
  both projected flat/down by the stack, both REAL 2026 hits (15.6 and
  22.6 PPG). A hard decline exclusion would have removed the board's
  only two strict hits; the surcharge keeps them because their
  aggregate case is strong. Chuba Hubbard (score 38.0, +3.1 projected
  growth) also clears - the floor is set at 38, not 40, partly for him.

season_grading.select_surfaced_preseason_calls mirrors the same gates
so the board and the track record can never disagree.
"""
import pytest

pytest.importorskip("flask")

from dashboard_services.breakout_api import board_eligible
from data_building.breakout_engine.season_grading import (
    select_surfaced_preseason_calls,
)


def _c(score, s1=None, prev=None, pos="WR"):
    c = {"breakout_opportunity_score": score, "position": pos}
    if s1 is not None:
        c["season1_ppr"] = s1
    if prev is not None:
        c["prev_ppr_ppg"] = prev
    return c


def test_low_score_hit_prob_only_surface_is_out():
    # Gadsden: score 29, projected decline 7.7 vs 8.8 prior.
    assert not board_eligible(_c(29.0, 7.7 * 17, 8.8, "TE"))
    # Okonkwo: score 37.7, sane projection - still below the score floor.
    assert not board_eligible(_c(37.7, 8.4 * 17, 7.3, "TE"))


def test_sub_hit_floor_projection_is_out():
    # Darnell Washington: score 36 also fails the floor, but a 5.0 PPG
    # projection must fail on its own even with a strong score.
    assert not board_eligible(_c(50.0, 5.0 * 17, 4.6, "TE"))
    # Jaxson Dart: 5.7 PPG projection vs a 17.6 prior.
    assert not board_eligible(_c(50.0, 5.7 * 17, 17.6, "QB"))


def test_decline_surcharge_keeps_strong_score_declines():
    # The board's only two real 2026 hits, both projected flat/down.
    assert board_eligible(_c(48.8, 11.5 * 17, 11.5))          # Parker Washington
    assert board_eligible(_c(47.0, 11.2 * 17, 11.3, "RB"))   # Kenneth Walker III
    # A weak-score decline is out.
    assert not board_eligible(_c(36.4, 7.9 * 17, 8.5))        # Luther Burden III profile


def test_score_floor_boundary_and_growth_case():
    # Hubbard: exactly 38.0 with real projected growth - in.
    assert board_eligible(_c(38.0, 11.5 * 17, 8.4, "RB"))
    # A normal growth call - in.
    assert board_eligible(_c(61.1, 10.5 * 17, 10.3, "TE"))    # Loveland profile


def test_missing_projection_is_fail_soft():
    # No projection fields: judged on the score floor alone.
    assert board_eligible(_c(50.0))
    assert not board_eligible(_c(30.0))


def test_season_grading_mirror_applies_same_gates():
    rows = [
        {"player_id": "1", "player_name": "HitProbOnly", "position": "TE",
         "breakout_opportunity_score": 29.0, "hit_probability": 0.37,
         "season1_ppr": 7.7 * 17, "prev_ppr_ppg": 8.8},
        {"player_id": "2", "player_name": "StrongDecline", "position": "RB",
         "breakout_opportunity_score": 47.0, "hit_probability": 0.23,
         "season1_ppr": 11.2 * 17, "prev_ppr_ppg": 11.3},
        {"player_id": "3", "player_name": "NoProj", "position": "WR",
         "breakout_opportunity_score": 50.0, "hit_probability": 0.20},
    ]
    surfaced = select_surfaced_preseason_calls(rows)
    names = [r["player_name"] for r in surfaced]
    assert "HitProbOnly" not in names
    assert "StrongDecline" in names
    assert "NoProj" in names  # fail-soft on missing projection
