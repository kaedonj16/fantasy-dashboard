"""Model 3.27 - the QB stature tax + Arm D (mid-band RB
athleticism halving), two blend-stage mechanisms from the
2026-12-04 weakness labs (stature_lab / midband_rb_lab), each
gated on the TOT/PEAK/PPG panel before the build.

Stature (QB only): a deficit-only linear tax on the finished
talent grade, -2.0 per inch below 6'1" (73"), floored at -10,
applied AFTER the priced blend and BEFORE capital blending -
payload legs, the B2 census, weights and trim are untouched, and
a missing height is no adjustment (never a default, never a
dock). The naive forms are evidence-dead: the shortest drafted
QBs out-produce everyone (exceptionality selection), OLS on
height conditional on talent is undetectable, and every
symmetric form pays tall busts (Paxton Lynch +10 under the
symmetric dose-2 form). What survives is a small translation
tax on rank outcomes, strongest on PPG. Named effects on the
stored basis: Young 95.19 -> 90.99, Kyler 93.27 -> 89.07,
Mayfield (measured exactly 73") untouched.

Arm D (RB only): production >= 55, athleticism <= 40 and
production - athleticism >= 20 halves athleticism's priced
weight, the freed weight redistributed pro-rata - Arm B's
mechanics at half strength for the band Arm B's production-70
floor cannot reach. It is the one survivor of five mid-band
arms: the band's separators (age, breakout) are already the
model's heaviest pricing, and re-weighting them (arms C/E)
failed the gate decisively. 25 fires a decade, +0.26..+0.86.
INTERACTION RULE: Arm B (production >= 70 lone-outlier
exclusion) runs first and removes the leg from the priced list,
so Arm D can never fire on an Arm B file - exclusion beats
halving wherever both could apply.
"""
import os
import sys

import pytest

pytest.importorskip("pandas")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "data_building"))

os.environ.setdefault("PROSPECT_MODEL", "v3")

from rookie_pipeline import prospect_model as pm  # noqa: E402
from rookie_pipeline.market_blend import blend  # noqa: E402


def _season(year, team, att=0, yds=0, rec=0, rec_yds=0, tgts=None,
            gp=12, dom=0.20, **kw):
    s = {"season": year, "team": team, "games_played": gp,
         "rush_attempts": att, "rush_yards": yds, "rush_tds": 8,
         "receptions": rec, "receiving_yards": rec_yds,
         "targets": tgts, "dominator_rating": dom,
         "pass_attempts": 0, "pass_yards": 0, "pass_tds": 0}
    s.update(kw)
    return s


# ── version ─────────────────────────────────────────────────────

def test_model_version_is_327():
    assert pm.MODEL_VERSION == "3.28"


# ── stature: the tax function ───────────────────────────────────

def test_stature_five_ten_is_minus_six_exact():
    assert pm._qb_stature_adjustment(70.0) == -6.0


def test_stature_six_even_is_minus_two():
    assert pm._qb_stature_adjustment(72.0) == -2.0


def test_stature_exactly_six_one_is_zero():
    assert pm._qb_stature_adjustment(73.0) == 0.0


def test_stature_taller_is_zero_never_a_bonus():
    assert pm._qb_stature_adjustment(76.0) == 0.0
    assert pm._qb_stature_adjustment(79.0) == 0.0


def test_stature_floor_is_minus_ten():
    # 5'5" is 8 inches of deficit (-16 raw): the floor binds.
    assert pm._qb_stature_adjustment(65.0) == -10.0
    assert pm._qb_stature_adjustment(60.0) == -10.0


def test_stature_missing_height_is_no_adjustment():
    assert pm._qb_stature_adjustment(None) == 0.0
    assert pm._qb_stature_adjustment("") == 0.0
    assert pm._qb_stature_adjustment(0) == 0.0


# ── stature: score level ────────────────────────────────────────

def _qb(height=None):
    def s(year):
        return {"season": year, "team": "State U", "games_played": 13,
                "pass_attempts": 420, "pass_yards": 3600,
                "pass_tds": 32, "interceptions": 8,
                "rush_attempts": 60, "rush_yards": 320, "rush_tds": 4,
                "receptions": 0, "receiving_yards": 0, "targets": None,
                "dominator_rating": 0.30}
    p = {"player_id": "QB1", "name": "Test Qb", "position": "QB",
         "school": "State U", "age": 21.5,
         "seasons": [s(2023), s(2024), s(2025)],
         "athleticism": {"forty_yard": 4.55, "weight_lbs": 215}}
    if height is not None:
        p["height_inches"] = height
    return p


def test_stature_score_level_exact_deltas():
    base = pm.score_prospect(_qb(73.0), {}, skip_sagarin=True)
    short = pm.score_prospect(_qb(70.0), {}, skip_sagarin=True)
    six = pm.score_prospect(_qb(72.0), {}, skip_sagarin=True)
    assert short["prospect_score"] == pytest.approx(
        base["prospect_score"] - 6.0, abs=0.011)
    assert six["prospect_score"] == pytest.approx(
        base["prospect_score"] - 2.0, abs=0.011)


def test_stature_missing_height_scores_like_six_one():
    base = pm.score_prospect(_qb(73.0), {}, skip_sagarin=True)
    unknown = pm.score_prospect(_qb(None), {}, skip_sagarin=True)
    assert unknown["prospect_score"] == base["prospect_score"]


def test_stature_legs_untouched_by_the_tax():
    # The tax moves the finished grade only: every payload leg is
    # identical between the taxed and untaxed file.
    base = pm.score_prospect(_qb(73.0), {}, skip_sagarin=True)
    short = pm.score_prospect(_qb(70.0), {}, skip_sagarin=True)
    for leg in ("production_score", "efficiency_score",
                "competition_score", "athleticism_score"):
        assert short[leg] == base[leg]


def test_stature_non_qb_with_a_deficit_is_untouched():
    def rb(height=None):
        p = _band_rb(4.62)
        if height is not None:
            p["height_inches"] = height
        return p
    assert (pm.score_prospect(rb(70.0), {}, skip_sagarin=True)
            ["prospect_score"]
            == pm.score_prospect(rb(None), {}, skip_sagarin=True)
            ["prospect_score"])


def test_stature_taxed_talent_feeds_the_capital_blend():
    # The lab's blend inversion, forward: Young's stored talent
    # 93.13 at 5'10" taxes to 87.13, and the shipped blend at
    # pick 1 prices the taxed talent at 90.99 (from stored 95.19).
    taxed = 93.13 + pm._qb_stature_adjustment(70.0)
    assert blend(93.13, 1, "QB") == pytest.approx(95.19, abs=0.011)
    assert blend(taxed, 1, "QB") == pytest.approx(90.99, abs=0.011)
    # Kyler, same height, pick 1: 90.39 -> 89.07.
    assert blend(90.39 + pm._qb_stature_adjustment(70.0), 1,
                 "QB") == pytest.approx(89.07, abs=0.011)
    # Mayfield measured exactly 73.0: no tax, no move.
    assert blend(84.11 + pm._qb_stature_adjustment(73.0), 1,
                 "QB") == pytest.approx(88.88, abs=0.011)


# ── Arm D: mid-band athleticism halving ─────────────────────────

def _band_rb(forty, yds=1400, dom=0.30, att=205):
    seasons = [
        _season(2024, "State U", att=att - 15, yds=yds - 150, rec=24,
                rec_yds=210, dom=dom - 0.02),
        _season(2025, "State U", att=att, yds=yds, rec=28,
                rec_yds=240, dom=dom)]
    return {"player_id": "RB1", "name": "Band Back",
            "position": "RB", "school": "State U", "age": 21.5,
            "seasons": seasons,
            "athleticism": {"forty_yard": forty, "weight_lbs": 218}}


def test_arm_d_fixture_legs_sit_in_the_trigger_band():
    g = pm.score_prospect(_band_rb(4.62), {}, skip_sagarin=True)
    assert 55.0 <= g["production_score"] < 70.0
    assert g["athleticism_score"] <= 40.0
    assert g["production_score"] - g["athleticism_score"] >= 20.0


def test_arm_d_fires_leg_still_priced_at_half_strength():
    # Same file, worse testing: the grade still moves (the leg is
    # priced, unlike Arm B's exclusion) but by roughly half the
    # full-price sensitivity of the sub-55 file below.
    fire_slow = pm.score_prospect(_band_rb(4.62), {}, skip_sagarin=True)
    fire_slower = pm.score_prospect(_band_rb(4.78), {},
                                    skip_sagarin=True)
    d_fire = fire_slow["prospect_score"] - fire_slower["prospect_score"]
    assert d_fire > 0.0
    low_slow = pm.score_prospect(
        _band_rb(4.62, yds=1150, dom=0.24, att=185), {},
        skip_sagarin=True)
    low_slower = pm.score_prospect(
        _band_rb(4.78, yds=1150, dom=0.24, att=185), {},
        skip_sagarin=True)
    assert low_slow["production_score"] < 55.0  # below the floor
    d_full = low_slow["prospect_score"] - low_slower["prospect_score"]
    assert d_fire < 0.75 * d_full


def test_arm_d_no_fire_when_athleticism_above_40():
    # Forty 4.53 prices athleticism at 43.84 (> 40) with the gap
    # condition met (23.4): only the athleticism ceiling blocks.
    # Against the 4.52 twin (also untreated), the per-point
    # sensitivity is the FULL price - roughly double the fire
    # pair's in test_arm_d_fires.
    g453 = pm.score_prospect(_band_rb(4.53), {}, skip_sagarin=True)
    g452 = pm.score_prospect(_band_rb(4.52), {}, skip_sagarin=True)
    assert g453["athleticism_score"] > 40.0
    assert (g453["production_score"] - g453["athleticism_score"]
            >= 20.0)
    per_point = ((g452["prospect_score"] - g453["prospect_score"])
                 / (g452["athleticism_score"]
                    - g453["athleticism_score"]))
    fire_slow = pm.score_prospect(_band_rb(4.62), {}, skip_sagarin=True)
    fire_slower = pm.score_prospect(_band_rb(4.78), {},
                                    skip_sagarin=True)
    per_point_fire = (
        (fire_slow["prospect_score"] - fire_slower["prospect_score"])
        / (fire_slow["athleticism_score"]
           - fire_slower["athleticism_score"]))
    assert per_point > 1.5 * per_point_fire


def test_arm_d_no_fire_when_gap_below_20():
    # Production 56.80 (in band), athleticism 39.65 (under the
    # ceiling), gap 17.15: only the gap blocks the fire. The
    # 4.62 twin of the same file (gap 43.4) DOES fire and grades
    # higher despite a 26-point worse athleticism leg - possible
    # only because the fired leg is priced at half weight.
    gap = pm.score_prospect(_band_rb(4.54, yds=1300, dom=0.28,
                                     att=210), {}, skip_sagarin=True)
    assert 55.0 <= gap["production_score"] < 70.0
    assert gap["athleticism_score"] <= 40.0
    assert gap["production_score"] - gap["athleticism_score"] < 20.0
    fired = pm.score_prospect(_band_rb(4.62, yds=1300, dom=0.28,
                                       att=210), {}, skip_sagarin=True)
    assert (fired["production_score"] - fired["athleticism_score"]
            >= 20.0)
    assert fired["prospect_score"] > gap["prospect_score"]


def test_arm_b_precedence_exclusion_beats_halving():
    # Production >= 70 with the same terrible testing: Arm B
    # removes the leg outright (its trigger reads the priced
    # list before Arm D), so worse testing cannot move the grade
    # at all - Arm D's halving never gets a leg to halve.
    def producer(forty):
        seasons = [
            _season(2024, "State U", att=235, yds=1850, rec=36,
                    rec_yds=320, tgts=46, dom=0.40),
            _season(2025, "State U", att=250, yds=2000, rec=40,
                    rec_yds=360, tgts=50, dom=0.44)]
        return {"player_id": "RB2", "name": "Producer Back",
                "position": "RB", "school": "State U", "age": 21.5,
                "seasons": seasons,
                "athleticism": {"forty_yard": forty,
                                "weight_lbs": 218}}
    g_slow = pm.score_prospect(producer(4.62), {}, skip_sagarin=True)
    g_slower = pm.score_prospect(producer(4.78), {},
                                 skip_sagarin=True)
    assert g_slow["production_score"] >= 70.0
    assert g_slow["athleticism_score"] <= 40.0
    assert g_slower["prospect_score"] == g_slow["prospect_score"]
