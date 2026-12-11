"""Model 3.28 — the two QB mechanisms from accuracy Round 1
(2026-12-08), each split-class gated in both directions before
the build:

1. Early-declare credit (QB only): a QB whose file holds 1-3
   counting-stat seasons earns +3.0 on the age leg. The age leg
   prices how old he is; it never priced that he left with
   eligibility remaining (partial Spearman of the declare flag
   vs outcome given the age leg: +.13 EARLY / +.07 LATE at QB).
   The same bonus failed the gate at RB/WR/TE, so it is QB-only,
   and the derivation is from the season lines themselves (the
   stored early_declare flag is unpopulated on this basis).

2. Production x efficiency interaction (QB only, inside
   _blend_grade): a QB production print is priced down when the
   efficiency leg underneath it is weak (< 60):
   production *= 1 - 0.15 * (60 - efficiency) / 60, applied to
   the priced production value before the blend. Volume compiled
   against soft efficiency is the frame's named QB overgrade
   shape (Tune / Ehlinger cohort); efficient producers are
   untouched by construction.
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


# ── version ─────────────────────────────────────────────────────

def test_model_version_is_328():
    assert pm.MODEL_VERSION == "3.28"


# ── interaction: exact priced-blend arithmetic ──────────────────

def test_interaction_prices_down_soft_efficiency_production():
    priced = [("production", 1.0, 90.0), ("efficiency", 1.0, 50.0)]
    # production 90 -> 90 * (1 - 0.15 * 10 / 60) = 87.75 at QB.
    assert pm._blend_grade(list(priced), pos="QB") == pytest.approx(68.875)
    # Non-QB: untouched, plain mean.
    assert pm._blend_grade(list(priced), pos="RB") == pytest.approx(70.0)
    assert pm._blend_grade(list(priced), pos="WR") == pytest.approx(70.0)


def test_interaction_scales_with_the_efficiency_gap():
    priced = [("production", 1.0, 80.0), ("efficiency", 1.0, 40.0)]
    # production 80 -> 80 * (1 - 0.15 * 20 / 60) = 76.0 at QB.
    assert pm._blend_grade(list(priced), pos="QB") == pytest.approx(58.0)


def test_interaction_never_fires_at_or_above_60_efficiency():
    priced = [("production", 1.0, 90.0), ("efficiency", 1.0, 60.0)]
    assert pm._blend_grade(list(priced), pos="QB") == \
        pm._blend_grade(list(priced), pos="RB") == pytest.approx(75.0)
    priced = [("production", 1.0, 90.0), ("efficiency", 1.0, 85.0)]
    assert pm._blend_grade(list(priced), pos="QB") == pytest.approx(87.5)


# ── declare credit: season-count derivation, QB only ────────────

def _season(year, pos):
    s = {"season": year, "team": "State U", "games_played": 13,
         "pass_attempts": 0, "pass_yards": 0, "pass_tds": 0,
         "interceptions": 0, "rush_attempts": 60, "rush_yards": 320,
         "rush_tds": 4, "receptions": 0, "receiving_yards": 0,
         "targets": None, "dominator_rating": 0.30}
    if pos == "QB":
        s.update({"pass_attempts": 420, "pass_yards": 3600,
                  "pass_tds": 32, "interceptions": 8})
    if pos == "WR":
        s.update({"receptions": 70, "receiving_yards": 1050,
                  "targets": 110})
    return s


def _prospect(pos, years):
    return {"player_id": f"{pos}1", "name": f"Test {pos}",
            "position": pos, "school": "State U", "age": 21.5,
            "seasons": [_season(y, pos) for y in years],
            "athleticism": {"forty_yard": 4.55, "weight_lbs": 215}}


def test_declare_credit_qb_three_seasons_plus_three_on_age_leg():
    three = pm.score_prospect(_prospect("QB", [2023, 2024, 2025]),
                              {}, skip_sagarin=True)
    four = pm.score_prospect(_prospect("QB", [2022, 2023, 2024, 2025]),
                             {}, skip_sagarin=True)
    assert three["age_score"] == pytest.approx(four["age_score"] + 3.0)


def test_declare_credit_qb_one_and_two_seasons_also_earn_it():
    four = pm.score_prospect(_prospect("QB", [2022, 2023, 2024, 2025]),
                             {}, skip_sagarin=True)
    for years in ([2025], [2024, 2025]):
        out = pm.score_prospect(_prospect("QB", years), {},
                                skip_sagarin=True)
        assert out["age_score"] == pytest.approx(four["age_score"] + 3.0)


def test_declare_credit_never_fires_off_qb():
    three = pm.score_prospect(_prospect("WR", [2023, 2024, 2025]),
                              {}, skip_sagarin=True)
    four = pm.score_prospect(_prospect("WR", [2022, 2023, 2024, 2025]),
                             {}, skip_sagarin=True)
    assert three["age_score"] == pytest.approx(four["age_score"])
