"""Tests for prospect model v3.19: the RB pedigree dose.

Kaedon delegated the recruiting-dial decision on 2026-12-02
("you do what correlates best") after the December program
measured the dose curve report-only. The December sweep ran on
the 3.11-era lab worktree (round11_lab -> round6_lab ->
wt-model311), so the ladder was re-measured on the shipped 3.18
model before choosing: same recruiting-carrying frame
(gate_rows_v6.json; 401 of 564 RB profiles carry a priced
recruiting leg), same dose construction (recruiting set to the
dose, every other RB leg scaled by (1-dose)/(1-0.0332)).

Ladder on 3.18 code (RB Pearson / Spearman / Poor>=70):
  shipped 0.0332   .4793 / .4888 / 8.6
  0.00             .4780 / .4917 / 6.9
  0.02             .4772 / .4874 / 8.6
  0.04             .4804 / .4877 / 8.6
  0.06             .4831 / .4857 / 6.9
  0.08             .4853 / .4830 / 6.9
  0.10             .4871 / .4806 / 8.6
  0.12             .4885 / .4797 / 8.6
  0.14             .4894 / .4762 / 8.6
  0.16             .4900 / .4746 / 8.6
  0.18             .4903 / .4739 / 8.6
  0.20             .4903 / .4716 / 8.6

Selection criterion (pre-registered for the delegation): the
highest Pearson dose whose Spearman is within 0.005 of the
shipped dose's Spearman (.4888, so S >= .4838) and whose
Poor>=70 does not worsen vs shipped (<= 8.6). Dose 0.08 misses
the Spearman band by 0.0008 and every higher dose is further
out, so the winner is 0.06: Pearson +.0038, Spearman -.0031,
Poor>=70 improves 8.6 -> 6.9. Anchors at 0.06 vs shipped:
Najee Harris 86.73 -> 87.33, Fournette 91.81 -> 92.17,
Bijan Robinson 92.25 -> 92.45, McCaffrey 96.26 -> 96.15,
Elliott 92.67 -> 92.40.

The standard gate frame (gate_rows_v9) carries no recruiting
data at all, so the dose is inert there by construction; the
v6 frame is the only instrument that can see this change.

3.19 ships the dose exactly as measured: RB recruiting 0.06,
the other RB legs rescaled by (1-0.06)/(1-0.0332) and rounded
to the tables' 4-decimal convention (the set sums to 0.9999,
the same rounding slack the F12 RB set shipped with). QB/WR/TE
tables are byte-identical to 3.18.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import prospect_model as pm

# The 3.18 (F12) RB table: the dose construction rescales this.
RB_318 = {"production": 0.2305, "utilization": 0.1367,
          "efficiency": 0.1433, "age": 0.1587, "breakout": 0.146,
          "athleticism": 0.0936, "competition": 0.0472,
          "environment": 0.0044, "durability": 0.0063,
          "recruiting": 0.0332}

RB_319 = {"production": 0.2241, "utilization": 0.1329,
          "efficiency": 0.1393, "age": 0.1543, "breakout": 0.142,
          "athleticism": 0.091, "competition": 0.0459,
          "environment": 0.0043, "durability": 0.0061,
          "recruiting": 0.06}

DOSE = 0.06


class TestVersion:
    def test_model_version_is_319(self):
        assert pm.MODEL_VERSION == "3.28"


class TestPedigreeDose:
    def test_rb_recruiting_weight_is_the_chosen_dose(self):
        assert pm.POSITION_WEIGHTS["RB"]["recruiting"] == DOSE

    def test_rb_table_is_the_rescaled_set(self):
        assert pm.POSITION_WEIGHTS["RB"] == RB_319

    def test_rescale_identity_holds(self):
        # Every non-recruiting RB leg is its 3.18 value scaled by
        # (1-dose)/(1-0.0332), up to the tables' 4-decimal rounding.
        scale = (1.0 - DOSE) / (1.0 - RB_318["recruiting"])
        for leg, base in RB_318.items():
            if leg == "recruiting":
                continue
            assert pm.POSITION_WEIGHTS["RB"][leg] == pytest.approx(
                base * scale, abs=5e-5), leg

    def test_other_positions_untouched(self):
        assert pm.POSITION_WEIGHTS["QB"]["recruiting"] == 0.0332
        assert pm.POSITION_WEIGHTS["WR"]["recruiting"] == 0.0345
        assert pm.POSITION_WEIGHTS["TE"]["recruiting"] == 0.0324

    def test_all_tables_still_sum_to_one(self):
        for pos, weights in pm.POSITION_WEIGHTS.items():
            assert abs(sum(weights.values()) - 1.0) < 0.001, pos

    def test_calibration_mirror_matches(self):
        from data_building.rookie_pipeline.historical_calibration import (
            REFINED_POSITION_WEIGHTS,
        )
        assert REFINED_POSITION_WEIGHTS["RB"] == pm.POSITION_WEIGHTS["RB"]


def _rb_prospect(recruiting):
    seasons = []
    for (yr, gp, att, yds, tds, rec, ryds, rtds, dom) in (
            (2024, 12, 190, 1020, 10, 24, 205, 1, 0.28),
            (2025, 13, 225, 1310, 13, 31, 268, 2, 0.33)):
        seasons.append({
            "season": yr, "games_played": gp, "team": "State U",
            "conference": "SEC", "rush_attempts": att,
            "rush_yards": yds, "rush_tds": tds, "receptions": rec,
            "receiving_yards": ryds, "receiving_tds": rtds,
            "targets": 38, "dominator_rating": dom,
            "market_share_yards": 0.19, "market_share_tds": 0.24,
            "team_pass_yards": 3300, "team_total_yards": 5800,
            "team_pass_tds": 26, "team_total_tds": 54,
            "yds_per_carry": round(yds / att, 2),
            "yds_per_reception": round(ryds / rec, 2)})
    p = {"name": "Dose Fixture", "position": "RB", "school": "State U",
         "player_id": "TEST_DOSE_FIXTURE", "draft_class_year": 2026,
         "age": 21.5, "conference": "SEC", "height_inches": 73,
         "weight_lbs": 205, "athleticism": None, "early_declare": True,
         "transfer_history": [], "seasons": seasons}
    if recruiting is not None:
        p["recruiting"] = recruiting
    return p


_ELITE_RECRUITING = {"stars": 5, "composite_rating": 0.9984,
                     "national_rank": 2, "position_rank": 1,
                     "recruit_class_year": 2021,
                     "committed_school": "State U"}


class TestDosePricesPedigree:
    def test_elite_pedigree_raises_the_grade(self):
        with_rec = pm.score_prospect(
            _rb_prospect(_ELITE_RECRUITING), None, skip_sagarin=True)
        without = pm.score_prospect(
            _rb_prospect(None), None, skip_sagarin=True)
        assert with_rec["recruiting_score"] is not None
        assert with_rec["prospect_score"] > without["prospect_score"]

    def test_shipped_table_prices_pedigree_above_the_318_table(self):
        # The same elite-pedigree fixture grades higher under the
        # shipped 3.19 table than under the 3.18 table: the dose
        # increase is what moved it, not a leg change.
        prospect = _rb_prospect(_ELITE_RECRUITING)
        shipped = pm.score_prospect(
            copy.deepcopy(prospect), None, skip_sagarin=True)
        saved = pm.POSITION_WEIGHTS["RB"]
        try:
            pm.POSITION_WEIGHTS["RB"] = dict(RB_318)
            at_318 = pm.score_prospect(
                copy.deepcopy(prospect), None, skip_sagarin=True)
        finally:
            pm.POSITION_WEIGHTS["RB"] = saved
        assert shipped["prospect_score"] > at_318["prospect_score"]
