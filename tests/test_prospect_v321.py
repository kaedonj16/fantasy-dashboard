"""Tests for prospect model v3.21: the B2 peak-share dock.

The Dixon labs (2026-12-03) started from Collin Dixon's file:
a 2027 WR whose two evidence legs (athleticism, recruiting)
were both unmeasured, so their combined base weight (.1147)
redistributed onto his priced legs and the ceiling blend paid
its full .74 peak share on a thin file. Lab A (trim variants)
and Lab B1 (median pricing of missing legs) both died at the
gate. B2 - dock the peak share by the missing-weight fraction
when 2+ priced legs are missing - was the only variant with a
pulse, and only on the live-basis retest did it clear the bar:

  frame v10 (recruiting/experience/durability absent pool-wide,
  trigger firing on ~90%): QB -.0030/.0000/-4.8 Poor,
  RB +.0036/+.0059/-3.5, WR +.0021/+.0024/+0.0,
  TE -.0054/-.0035/+0.0 - gated out on the QB/TE Pearson dips.

  live basis (payloads reassembled with the stored grades' own
  machinery; control reproduced all 2,265 stored 3.20 grades
  exactly): B2 deltas vs the live control QB +.0015/+.0024/+0.0,
  RB +.0053/+.0080/+0.0, WR +.0013/+.0020/+0.0,
  TE +.0063/+.0097/+0.0 - all eight P/S cells positive, Poor
  identical at every position, 76 movers >= 2, no producer
  (career PPR >= 300) taxed >= 4 (hardest: Lamar Jackson -3.19;
  the frame run's named cost, Dallas Goedert -7.84, inverts to
  +1.00 live - it was a substrate artifact). Dixon himself:
  92.21 -> 91.93 (dock .1147, alpha .74 -> .625).

The rule as shipped is the rule as tested, verbatim: the census
counts a leg missing when its base POSITION_WEIGHTS weight is
positive and its raw value is None (QB breakout excluded - it
is unpriced by design at QB; age counted on prospect age;
QB experience counted), and _blend_grade applies
alpha = max(0, alpha - miss_frac) when miss_n >= 2.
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
    def test_model_version_is_321(self):
        assert pm.MODEL_VERSION == "3.23"


# A 4-leg priced list stays below trim_min_legs (5), so the
# blend is a clean mean/peak mix and the expected values below
# are exact arithmetic, not approximations of the trim path.
LEGS = [("production", 0.30, 90.0), ("efficiency", 0.25, 80.0),
        ("age", 0.20, 70.0), ("competition", 0.25, 60.0)]


def _mean_peak(legs, pos):
    tw = sum(w for _, w, _ in legs)
    mean = sum(w * v for _, w, v in legs) / tw
    top = pm._peak_set(legs, pos=pos)
    pw = sum(w for _, w, _ in top)
    peak = sum(w * v for _, w, v in top) / pw
    return mean, peak


class TestBlendDock:
    def test_silent_below_two_missing(self):
        base = pm._blend_grade(LEGS, "WR")
        assert pm._blend_grade(LEGS, "WR", miss_n=0,
                               miss_frac=0.30) == base
        assert pm._blend_grade(LEGS, "WR", miss_n=1,
                               miss_frac=0.30) == base

    def test_fires_at_exactly_two_and_dock_is_the_fraction(self):
        mean, peak = _mean_peak(LEGS, "WR")
        alpha = 0.74 - 0.10
        expected = (1.0 - alpha) * mean + alpha * peak
        got = pm._blend_grade(LEGS, "WR", miss_n=2, miss_frac=0.10)
        assert got == pytest.approx(expected)

    def test_dock_floors_at_zero_peak_share(self):
        mean, _ = _mean_peak(LEGS, "WR")
        # A fraction at or beyond alpha zeroes the peak share;
        # it never goes negative (the grade is the plain mean).
        assert pm._blend_grade(LEGS, "WR", miss_n=3,
                               miss_frac=0.74) == pytest.approx(mean)
        assert pm._blend_grade(LEGS, "WR", miss_n=4,
                               miss_frac=0.95) == pytest.approx(mean)

    def test_qb_docks_against_the_qb_alpha(self):
        mean, peak = _mean_peak(LEGS, "QB")
        alpha = 0.30 - 0.12
        expected = (1.0 - alpha) * mean + alpha * peak
        got = pm._blend_grade(LEGS, "QB", miss_n=2, miss_frac=0.12)
        assert got == pytest.approx(expected)

    def test_no_peak_no_dock_effect(self):
        mean, _ = _mean_peak(LEGS, "WR")
        got = pm._blend_grade(LEGS, "WR", allow_peak=False,
                              miss_n=5, miss_frac=0.50)
        assert got == pytest.approx(mean)


def _wr_full():
    return {
        "name": "Full File", "position": "WR", "school": "Ohio State",
        "player_id": "TEST_V321_FULL", "draft_class_year": 2026,
        "age": 21.5,
        "athleticism": {"forty_yard_dash": 4.42, "vertical_jump": 38.5,
                        "broad_jump": 128, "bench_press": 16,
                        "three_cone": 6.85, "shuttle": 4.1,
                        "height_inches": 73, "weight": 205},
        "recruiting": {"composite_rating": 0.97},
        "seasons": [
            {"season": 2024, "team": "Ohio State",
             "conference": "Big Ten", "games_played": 13,
             "receptions": 70, "receiving_yards": 1050,
             "receiving_tds": 9, "rush_attempts": 5, "rush_yards": 40,
             "team_pass_yards": 3800, "team_total_yards": 6100,
             "team_receptions": 260, "team_receiving_yards": 3800,
             "team_receiving_tds": 34},
            {"season": 2025, "team": "Ohio State",
             "conference": "Big Ten", "games_played": 13,
             "receptions": 88, "receiving_yards": 1360,
             "receiving_tds": 13, "rush_attempts": 6, "rush_yards": 52,
             "team_pass_yards": 3950, "team_total_yards": 6300,
             "team_receptions": 275, "team_receiving_yards": 3950,
             "team_receiving_tds": 38},
        ],
    }


def _capture_census(prospect):
    """Score with _blend_grade wrapped to record the census the
    scorer passes, plus the priced list it blended."""
    captured = {}
    orig = pm._blend_grade

    def wrap(priced, pos=None, allow_peak=True, trim_block=(), **kw):
        captured["priced"] = list(priced)
        captured["allow_peak"] = allow_peak
        captured.update(kw)
        return orig(priced, pos, allow_peak=allow_peak,
                    trim_block=trim_block, **kw)

    pm._blend_grade = wrap
    try:
        sc = pm.score_prospect(copy.deepcopy(prospect), None,
                               skip_sagarin=True)
    finally:
        pm._blend_grade = orig
    return sc, captured


class TestCensusWiring:
    def test_full_file_census_is_zero(self):
        _, cap = _capture_census(_wr_full())
        assert cap["miss_n"] == 0
        assert cap["miss_frac"] == 0.0

    def test_thin_wr_counts_both_evidence_legs(self):
        p = _wr_full()
        p["athleticism"] = None
        p["recruiting"] = None
        sc, cap = _capture_census(p)
        assert sc["athleticism_score"] is None
        assert sc["recruiting_score"] is None
        w = pm.POSITION_WEIGHTS["WR"]
        assert cap["miss_n"] == 2
        # The Dixon dock, exactly: .0802 + .0345 of base weight.
        assert cap["miss_frac"] == pytest.approx(
            w["athleticism"] + w["recruiting"])
        assert cap["miss_frac"] == pytest.approx(0.1147, abs=1e-4)

    def test_qb_breakout_is_never_counted(self):
        # The v320 FBS fixture: breakout is None at QB (unpriced
        # by design) and must not enter the census; the counted
        # legs are athleticism + environment + recruiting.
        p = {"name": "FBS Fixture", "position": "QB",
             "school": "Indiana", "player_id": "TEST_V321_QB",
             "draft_class_year": 2026, "age": 22.0,
             "athleticism": None,
             "seasons": [
                 {"season": 2024, "team": "Indiana",
                  "conference": "Big Ten", "games_played": 13,
                  "pass_attempts": 380, "pass_yards": 3200,
                  "pass_tds": 30, "interceptions": 7,
                  "rush_attempts": 60, "rush_yards": 210},
                 {"season": 2025, "team": "Indiana",
                  "conference": "Big Ten", "games_played": 14,
                  "pass_attempts": 410, "pass_yards": 3500,
                  "pass_tds": 36, "interceptions": 6,
                  "rush_attempts": 55, "rush_yards": 240},
             ]}
        sc, cap = _capture_census(p)
        assert sc["breakout_profile_score"] is None
        w = pm.POSITION_WEIGHTS["QB"]
        assert cap["miss_n"] == 3
        assert cap["miss_frac"] == pytest.approx(
            w["athleticism"] + w["environment"] + w["recruiting"])


class TestDockEndToEnd:
    def _grade_with_census(self, prospect, strip):
        orig = pm._blend_grade

        def wrap(priced, pos=None, allow_peak=True, trim_block=(),
                 **kw):
            if strip:
                kw = dict(kw, miss_n=0, miss_frac=0.0)
            return orig(priced, pos, allow_peak=allow_peak,
                        trim_block=trim_block, **kw)

        pm._blend_grade = wrap
        try:
            return pm.score_prospect(copy.deepcopy(prospect), None,
                                     skip_sagarin=True)
        finally:
            pm._blend_grade = orig

    def test_thin_file_grades_lower_with_the_dock(self):
        p = _wr_full()
        p["athleticism"] = None
        p["recruiting"] = None
        docked = self._grade_with_census(p, strip=False)
        undocked = self._grade_with_census(p, strip=True)
        assert docked["prospect_score"] < undocked["prospect_score"]

    def test_full_file_is_untouched_by_the_dock(self):
        docked = self._grade_with_census(_wr_full(), strip=False)
        undocked = self._grade_with_census(_wr_full(), strip=True)
        assert docked["prospect_score"] == undocked["prospect_score"]


class TestChimeraUntouched:
    """The attainability contract: a profile with every leg
    measured produces a zero census, so the dock cannot touch
    it - the p99 chimera's path to 97+ runs through the plain
    shipped blend. (The frame-level attainability test itself
    is test_prospect_v313.TestPhase6bAttainability.)"""

    def test_full_file_grade_is_the_undocked_blend(self):
        sc, cap = _capture_census(_wr_full())
        plain = pm._blend_grade(cap["priced"], "WR",
                                allow_peak=cap["allow_peak"])
        assert cap["miss_n"] == 0
        # prospect_score is the blend plus the (bounded, separately
        # reported) translation adjustment, clipped to [0, 99.9]:
        # with a zero census the blend term is the plain shipped one.
        expected = pm._clip(plain + sc["translation_adjustment"],
                            0.0, 99.9)
        assert sc["prospect_score"] == pytest.approx(expected,
                                                     abs=0.02)
