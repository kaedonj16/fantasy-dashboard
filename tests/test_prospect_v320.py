"""Tests for prospect model v3.20: QB FCS conference resolution.

The v3.14 backstop prices a profile with NO schedule data of
its own from its school's classification of record. A QB whose
rows DO carry schedule data naming real FCS conferences fell
outside it: 'CAA' and 'Coastal Athletic' are not CONF_QUALITY
keys, so _conf_quality fell through to the neutral 0.72
default and the seasons priced at competition ~49.09 with an
~8.6% level toll instead of the FCS price (0.48 -> competition
5.45, a ~32% toll). The December data program populated the
real conference strings and silently reopened the hole 3.14
closed: Derek Robertson (Monmouth) graded QB1 of the 2026
class at 82.75 on near-face-value FCS counting production
(diagnosis: ~/workspace/prospect-runs/
robertson_qb1_diagnosis_2026-12-02.log). Kaedon, 2026-12-02:
"he shouldn't be that high."

3.20 resolves per season at scoring time, QB profiles only:
a season at FCS level (an FCS conference name; a label that
is no FBS conference in the table, played for the profile's
own FCS-classified school; or no label on an FCS-classified
school's file) is relabelled "FCS" on copies, and every
downstream price reads the model's existing FCS table value.
A transfer's FCS seasons price FCS whatever his final school
(Joe Fagnano's Maine seasons: 71.96 -> 71.67 on the live 2026
board). The all-positions form was measured and rejected: it
taxed the RB/WR/TE small-school cohort (TE worst) for no
gain there, so RB/WR/TE scoring is byte-identical to 3.19.

Measured on the built code, frame v10 (full population):
QB P .4511 / S .5083 / Poor>=70 23.8 (3.19 baseline .4647 /
.5114 / 23.8); RB/WR/TE per-player grades byte-identical to
3.19. The lab's school-gated external transform read P .4513
/ S .5080 / Poor 23.8; the +-0.0003 delta is the four
transfer QBs (Brosmer, DiNucci, Zappe, Sanders) whose FCS
seasons the per-season resolution also prices. Live 2026
board under the arm (diagnosis rescore of stored data):
Robertson 82.75 -> 62.53 (QB12), Mendoza QB1 at an unchanged
81.82; top 5 Mendoza 81.82, Beck 72.62, Klubnik 71.81,
Fagnano 71.67, Pavia 71.61.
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
    def test_model_version_is_320(self):
        assert pm.MODEL_VERSION == "3.26"


def _fcs_qb(conference_by_year, position="QB", school="Monmouth"):
    """A Robertson-shaped file: team-less unlabelled 2021,
    then Maine/Monmouth seasons carrying the given labels."""
    labels = {2023: conference_by_year[0], 2024: conference_by_year[1],
              2025: conference_by_year[2]}
    seasons = [
        {"season": 2021, "team": None, "conference": None,
         "games_played": 8, "pass_attempts": 238, "pass_yards": 1505,
         "pass_tds": 12, "interceptions": 4, "rush_attempts": 12,
         "rush_yards": 4},
        {"season": 2023, "team": "Maine", "conference": labels[2023],
         "games_played": 11, "pass_attempts": 397, "pass_yards": 2876,
         "pass_tds": 25, "interceptions": 13, "rush_attempts": 60,
         "rush_yards": -92},
        {"season": 2024, "team": "Monmouth", "conference": labels[2024],
         "games_played": 12, "pass_attempts": 434, "pass_yards": 3937,
         "pass_tds": 31, "interceptions": 6, "rush_attempts": 55,
         "rush_yards": -34},
        {"season": 2025, "team": "Monmouth", "conference": labels[2025],
         "games_played": 7, "pass_attempts": 265, "pass_yards": 2439,
         "pass_tds": 27, "interceptions": 5, "rush_attempts": 30,
         "rush_yards": -55},
    ]
    return {"name": "FCS Fixture", "position": position,
            "school": school, "player_id": "TEST_FCS_FIXTURE",
            "draft_class_year": 2026, "age": None,
            "athleticism": None, "seasons": seasons}


class TestResolver:
    def test_fcs_conference_names_resolve(self):
        seasons = _fcs_qb(("CAA", "Coastal Athletic",
                           "Coastal Athletic"))["seasons"]
        out = pm._resolve_qb_fcs_seasons(seasons, "Monmouth")
        assert [s["conference"] for s in out] == ["FCS"] * 4

    def test_originals_are_not_mutated(self):
        seasons = _fcs_qb(("CAA", "Coastal Athletic",
                           "Coastal Athletic"))["seasons"]
        pm._resolve_qb_fcs_seasons(seasons, "Monmouth")
        assert seasons[1]["conference"] == "CAA"
        assert seasons[0]["conference"] is None

    def test_fbs_seasons_pass_through(self):
        seasons = [
            {"season": 2024, "team": "California", "conference": "ACC"},
            {"season": 2025, "team": "Indiana", "conference": "Big Ten"},
        ]
        out = pm._resolve_qb_fcs_seasons(seasons, "Indiana")
        assert [s["conference"] for s in out] == ["ACC", "Big Ten"]

    def test_transfer_fcs_seasons_resolve_per_season(self):
        # The Fagnano form: FCS seasons price FCS even when the
        # profile's school is the FBS school he transferred to.
        seasons = [
            {"season": 2022, "team": "Maine", "conference": "CAA"},
            {"season": 2025, "team": "UConn", "conference": "American"},
        ]
        out = pm._resolve_qb_fcs_seasons(seasons, "UConn")
        assert [s["conference"] for s in out] == ["FCS", "American"]

    def test_unlabelled_season_on_fbs_file_is_not_fcs(self):
        seasons = [{"season": 2021, "team": None, "conference": None}]
        out = pm._resolve_qb_fcs_seasons(seasons, "Indiana")
        assert out[0]["conference"] is None


class TestFCSQBPricesFCS:
    def test_competition_leg_is_the_fcs_value(self):
        sc = pm.score_prospect(
            _fcs_qb(("CAA", "Coastal Athletic", "Coastal Athletic")),
            None, skip_sagarin=True)
        # The FCS table price (competition 5.45), not the
        # neutral-default 49.09 the unrecognized names drew.
        assert sc["competition_score"] == pytest.approx(5.45, abs=0.01)

    def test_grade_equals_prelabelled_fcs_file(self):
        named = pm.score_prospect(
            _fcs_qb(("CAA", "Coastal Athletic", "Coastal Athletic")),
            None, skip_sagarin=True)
        prelabelled = pm.score_prospect(
            _fcs_qb(("FCS", "FCS", "FCS")), None, skip_sagarin=True)
        assert named["prospect_score"] == prelabelled["prospect_score"]
        assert named["production_score"] == \
            prelabelled["production_score"]


class TestScopeGuards:
    def test_rb_with_same_conference_strings_is_untouched(self):
        rb = _fcs_qb(("CAA", "Coastal Athletic", "Coastal Athletic"),
                     position="RB")
        for s in rb["seasons"]:
            s["rush_attempts"] = 180
            s["rush_yards"] = 950
            s["rush_tds"] = 11
            s["receptions"] = 24
            s["receiving_yards"] = 210
            s["receiving_tds"] = 1
        sc = pm.score_prospect(rb, None, skip_sagarin=True)
        # No resolution outside QB scoring: the unrecognized
        # names still draw the neutral default, exactly as 3.19.
        assert sc["competition_score"] == pytest.approx(49.09, abs=0.01)

    def test_fbs_qb_is_untouched(self):
        seasons = [
            {"season": 2024, "team": "Indiana", "conference": "Big Ten",
             "games_played": 13, "pass_attempts": 380,
             "pass_yards": 3200, "pass_tds": 30, "interceptions": 7,
             "rush_attempts": 60, "rush_yards": 210},
            {"season": 2025, "team": "Indiana", "conference": "Big Ten",
             "games_played": 14, "pass_attempts": 410,
             "pass_yards": 3500, "pass_tds": 36, "interceptions": 6,
             "rush_attempts": 55, "rush_yards": 240},
        ]
        p = {"name": "FBS Fixture", "position": "QB",
             "school": "Indiana", "player_id": "TEST_FBS_FIXTURE",
             "draft_class_year": 2026, "age": 22.0,
             "athleticism": None, "seasons": seasons}
        sc = pm.score_prospect(copy.deepcopy(p), None,
                               skip_sagarin=True)
        # A career Big Ten file prices at the Big Ten value.
        assert sc["competition_score"] == pytest.approx(94.55, abs=0.01)
