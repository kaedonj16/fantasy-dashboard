"""Tests for prospect model v3.23: QB-EFF-RUSH.

The shipped QB efficiency leg was passing-only (YPA / completion %
/ TD:INT), so it priced none of the rushing efficiency that is a
rushing QB's NFL value. On the frame-v10 panel the rushing cohort
(career college rushing share of QB fantasy output >= 25%, n=75)
read efficiency 46.8 against 56.5 for pocket passers while
out-producing them; production already prices rushing (3.11), so
only this leg was blind to it.

3.23 blends the finished passing leg with a career rushing
efficiency read at career attempt weights:
    eff' = (pass_att * eff_pass + rush_att * eff_rush)
           / (pass_att + rush_att)
    eff_rush = 0.5 * scale(YPC, 3, 7)
             + 0.5 * scale(rush TD/att, .01, .08)
on career totals - the lab's exact scales and edge cases
(family_diag_gate.py, Item 3 of the capital/archetype program,
2026-12-03). A QB with no career attempts, or no passing
efficiency read, is unchanged; zero rush attempts are unchanged
by construction (zero weight). QB only: RB/WR/TE legs are
byte-identical to 3.20.

Gate, built code on frame v10 + the yardstick panel vs the
shipped 3.20 control: QB TOT +.0159/+.0184/Poor 0.0, PEAK
+.0084/+.0081/0.0, PPG +.0017/+.0088/0.0; RB/WR/TE grades
byte-identical to the control on every frame row. The lab's
transform read TOT +.0172/+.0170, PEAK +.0133/+.0085, PPG
+.0078/+.0100 with movers Lamar Jackson +4.59, Anthony
Richardson +4.57, Malik Willis +3.86, Josh Allen +0.33: its
grade recompute was a linear leg-weight approximation, while
the built grade also passes through the peak/trim blend and
the translation adjustment, so built movers read Lamar +5.98
(76.29 -> 82.27), Willis +4.69, Richardson +3.80, Allen +0.27.
The per-player efficiency legs themselves reproduce the lab
formula exactly (Lamar 39.54 -> 58.05, the lab's 58.0).

Version note: 3.23 is an independent parallel PR; the number
assumes merge order 3.21 -> 3.22 -> 3.23 and is renumbered at
merge time if the order changes.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import prospect_model as pm


class TestVersion:
    def test_model_version_is_323(self):
        assert pm.MODEL_VERSION == "3.28"


def _season(**kw):
    s = {"season": 2025, "team": "Texas", "conference": "SEC",
         "games_played": 12, "pass_attempts": 400, "pass_yards": 3200,
         "completions": 260, "pass_tds": 24, "interceptions": 8,
         "rush_attempts": 0, "rush_yards": 0, "rush_tds": 0}
    s.update(kw)
    return s


class TestRushEfficiencyScales:
    def test_scale_bounds(self):
        # YPC at/below 3 and TD rate at/below .01 both floor at 0.
        s = [_season(rush_attempts=100, rush_yards=300, rush_tds=1)]
        assert pm._qb_rush_efficiency_score(s) == pytest.approx(0.0)
        # YPC at/above 7 and TD rate at/above .08 both cap at 100.
        s = [_season(rush_attempts=100, rush_yards=700, rush_tds=8)]
        assert pm._qb_rush_efficiency_score(s) == pytest.approx(100.0)

    def test_scale_midpoints(self):
        # YPC 5.0 -> 50; TD rate .045 -> 50; the halves average 50.
        s = [_season(rush_attempts=200, rush_yards=1000, rush_tds=9)]
        assert pm._qb_rush_efficiency_score(s) == pytest.approx(50.0)

    def test_career_totals_not_season_average(self):
        # Two seasons: the read prices the summed career line
        # (200 att, 1000 yds, 9 TD), not the mean of season reads.
        s = [_season(season=2024, rush_attempts=50, rush_yards=100,
                     rush_tds=0),
             _season(season=2025, rush_attempts=150, rush_yards=900,
                     rush_tds=9)]
        assert pm._qb_rush_efficiency_score(s) == pytest.approx(50.0)

    def test_zero_rush_attempts_has_no_rushing_read(self):
        assert pm._qb_rush_efficiency_score([_season()]) is None
        assert pm._qb_rush_efficiency_score([]) is None


class TestAttemptWeightedBlend:
    def test_attempt_weighting(self):
        # eff_pass 80 at 300 pass att; rush read 75 at 100 att
        # (YPC 6.0 -> 75, TD rate .06 -> 71.43: rush eff 73.21).
        seasons = [_season(pass_attempts=300, rush_attempts=100,
                           rush_yards=600, rush_tds=6)]
        rush_eff = 0.5 * 75.0 + 0.5 * ((0.06 - 0.01) / 0.07 * 100.0)
        expected = (300 * 80.0 + 100 * rush_eff) / 400
        out = pm._qb_attempt_weighted_efficiency(80.0, seasons)
        assert out == pytest.approx(expected)

    def test_zero_rush_qb_unchanged(self):
        seasons = [_season(rush_attempts=0, rush_yards=0, rush_tds=0)]
        assert pm._qb_attempt_weighted_efficiency(63.5, seasons) == 63.5

    def test_no_attempts_at_all_unchanged(self):
        seasons = [_season(pass_attempts=0, rush_attempts=0)]
        assert pm._qb_attempt_weighted_efficiency(52.0, seasons) == 52.0

    def test_missing_passing_read_stays_missing(self):
        seasons = [_season(rush_attempts=100, rush_yards=600,
                           rush_tds=6)]
        assert pm._qb_attempt_weighted_efficiency(None, seasons) is None

    def test_missing_rush_fields_read_as_zero_attempts(self):
        s = _season()
        for k in ("rush_attempts", "rush_yards", "rush_tds"):
            s.pop(k)
        assert pm._qb_attempt_weighted_efficiency(63.5, [s]) == 63.5


class TestEfficiencyLegIntegration:
    def test_rushing_qb_leg_beats_identical_pocket_qb(self):
        pocket = [_season()]
        rusher = [_season(rush_attempts=120, rush_yards=780,
                          rush_tds=9)]
        eff_pocket = pm.calc_efficiency_score(copy.deepcopy(pocket), "QB")
        eff_rusher = pm.calc_efficiency_score(copy.deepcopy(rusher), "QB")
        assert eff_rusher > eff_pocket

    def test_zero_rush_qb_leg_equals_impl(self):
        seasons = [_season()]
        assert pm.calc_efficiency_score(
            copy.deepcopy(seasons), "QB") == \
            pm._calc_efficiency_score_impl(copy.deepcopy(seasons), "QB")

    def test_leg_matches_lab_formula_on_career_totals(self):
        seasons = [_season(season=2024, pass_attempts=300,
                           rush_attempts=80, rush_yards=520,
                           rush_tds=6),
                   _season(season=2025, pass_attempts=400,
                           rush_attempts=120, rush_yards=780,
                           rush_tds=9)]
        eff_pass = pm._calc_efficiency_score_impl(
            copy.deepcopy(seasons), "QB")
        pa, ra = 700, 200
        ypc, tdr = 1300 / 200, 15 / 200
        rush_eff = (0.5 * pm._scale(ypc, 3.0, 7.0)
                    + 0.5 * pm._scale(tdr, 0.01, 0.08))
        expected = (pa * eff_pass + ra * rush_eff) / (pa + ra)
        out = pm.calc_efficiency_score(copy.deepcopy(seasons), "QB")
        assert out == pytest.approx(expected)

    def test_non_qb_legs_untouched_by_wrapper(self):
        rb = [{"season": 2025, "team": "Texas", "conference": "SEC",
               "games_played": 12, "rush_attempts": 200,
               "rush_yards": 1100, "rush_tds": 12, "receptions": 30,
               "receiving_yards": 240}]
        assert pm.calc_efficiency_score(copy.deepcopy(rb), "RB") == \
            pm._calc_efficiency_score_impl(copy.deepcopy(rb), "RB")
        te = [{"season": 2025, "team": "Texas", "conference": "SEC",
               "games_played": 12, "receptions": 60, "targets": 80,
               "receiving_yards": 720, "receiving_tds": 6}]
        assert pm.calc_efficiency_score(copy.deepcopy(te), "TE") == \
            pm._calc_efficiency_score_impl(copy.deepcopy(te), "TE")


def _qb_prospect(rush_attempts, rush_yards, rush_tds):
    seasons = [
        {"season": 2024, "team": "Texas", "conference": "SEC",
         "games_played": 12, "pass_attempts": 380, "pass_yards": 3000,
         "completions": 247, "pass_tds": 22, "interceptions": 8,
         "rush_attempts": rush_attempts // 2,
         "rush_yards": rush_yards // 2, "rush_tds": rush_tds // 2},
        {"season": 2025, "team": "Texas", "conference": "SEC",
         "games_played": 12, "pass_attempts": 400, "pass_yards": 3200,
         "completions": 260, "pass_tds": 24, "interceptions": 8,
         "rush_attempts": rush_attempts - rush_attempts // 2,
         "rush_yards": rush_yards - rush_yards // 2,
         "rush_tds": rush_tds - rush_tds // 2},
    ]
    return {"name": "Blend Fixture", "position": "QB",
            "school": "Texas", "player_id": "TEST_V323_FIXTURE",
            "draft_class_year": 2026, "age": 22.0,
            "athleticism": None, "seasons": seasons}


class TestScoreProspectIntegration:
    def test_elite_rusher_scores_higher_than_pocket_twin(self):
        pocket = pm.score_prospect(_qb_prospect(0, 0, 0), None,
                                   skip_sagarin=True)
        rusher = pm.score_prospect(_qb_prospect(240, 1560, 18), None,
                                   skip_sagarin=True)
        assert rusher["efficiency_score"] > pocket["efficiency_score"]
        assert rusher["prospect_score"] > pocket["prospect_score"]

    def test_poor_rusher_barely_moves(self):
        # The Josh Allen shape: a 3.18-YPC career prices its
        # rushing read near the floor, so the blend barely moves.
        pocket = pm.score_prospect(_qb_prospect(0, 0, 0), None,
                                   skip_sagarin=True)
        allen = pm.score_prospect(_qb_prospect(240, 763, 12), None,
                                  skip_sagarin=True)
        assert allen["efficiency_score"] - pocket["efficiency_score"] \
            < 3.0
