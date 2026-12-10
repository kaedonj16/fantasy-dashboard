"""Targets-integrity guard: two stored-targets shapes are
pipeline fragments, not data, and score_prospect reads them as
missing, on copies, at its single entry, so every leg prices the
receptions proxy instead of the fragment: (1) targets below the
season's receptions (a receiver cannot catch more passes than he
was thrown - the targets feed is a separate step that can
partially land, and the source-data upsert can mix a fresh
targets value with a fuller receptions line); (2) targets at or
above receptions, on at least 20 targets, with an implied catch
rate over 90% (the catch-rate arm, Kaedon's rulings 2026-12-10;
the 20-target minimum is his second ruling the same day). The
utilization leg otherwise trusts any targets > 0, and a fragment
can zero a receiving component outright (the audit's extreme
case: a TE season stored with 18 targets against 47 receptions
priced utilization at 2.10 where the receptions proxy reads
77.92).

Pinned here: the guard fires only on those two shapes; a catch
rate of exactly 90% is NOT over 90% and passes; an over-90% rate
on fewer than 20 targets passes too (the arm's floor - the base
arm has none, impossibility needs none); plausible targets and
absent targets pass through untouched; the caller's season
dicts are never mutated.

Synthetic data only; no DB needed.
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


# ── the guard function ──────────────────────────────────────────

def test_fragment_targets_read_as_missing():
    season = {"season": 2026, "targets": 18, "receptions": 47}
    guarded = pm._season_targets_guarded(season)
    assert guarded["targets"] is None
    assert guarded["receptions"] == 47


def test_guard_returns_a_copy_and_never_mutates():
    season = {"season": 2026, "targets": 5, "receptions": 13}
    guarded = pm._season_targets_guarded(season)
    assert guarded is not season
    assert season["targets"] == 5


def test_targets_above_receptions_untouched():
    season = {"season": 2026, "targets": 70, "receptions": 47}
    assert pm._season_targets_guarded(season) is season


# ── the catch-rate arm (targets >= receptions, rate over 90%,
#    on at least 20 targets) ──

def test_catch_rate_over_90_read_as_missing():
    # The Marsh shape: 54 targets, 49 receptions = 90.7%.
    season = {"season": 2026, "targets": 54, "receptions": 49}
    guarded = pm._season_targets_guarded(season)
    assert guarded["targets"] is None
    assert guarded["receptions"] == 49
    assert guarded is not season
    assert season["targets"] == 54


def test_targets_equal_to_receptions_guarded_by_catch_rate_arm():
    # 47/47 is a 100% implied catch rate: over 90%, so the arm
    # fires even though the base arm (targets < receptions) does
    # not.
    season = {"season": 2026, "targets": 47, "receptions": 47}
    assert pm._season_targets_guarded(season)["targets"] is None


def test_catch_rate_exactly_90_is_not_over_90():
    for targets, receptions in [(50, 45), (10, 9), (100, 90)]:
        season = {"season": 2026, "targets": targets,
                  "receptions": receptions}
        assert pm._season_targets_guarded(season) is season


def test_catch_rate_just_over_90_guarded():
    season = {"season": 2026, "targets": 100, "receptions": 91}
    assert pm._season_targets_guarded(season)["targets"] is None


def test_tiny_volume_perfect_rate_below_the_floor_passes():
    # The catch-rate arm's 20-target minimum (Kaedon's ruling
    # 2026-12-10): a 1-target, 1-reception line (a QB trick-play
    # reception) is a 100% implied catch rate, but a handful of
    # targets can honestly be caught in full, so the line passes
    # untouched. Same for the 8/8 shape that motivated the floor.
    for targets, receptions in [(1, 1), (8, 8), (5, 5)]:
        season = {"season": 2025, "targets": targets,
                  "receptions": receptions}
        assert pm._season_targets_guarded(season) is season


def test_catch_rate_arm_floor_boundary():
    # 19 targets at a 100% rate: below the floor, passes.
    season = {"season": 2026, "targets": 19, "receptions": 19}
    assert pm._season_targets_guarded(season) is season
    # 18 targets, 17 receptions (94.4%): below the floor, passes.
    season = {"season": 2026, "targets": 18, "receptions": 17}
    assert pm._season_targets_guarded(season) is season
    # 20 targets, 19 receptions (95.0%): at the floor and over
    # 90%, guarded.
    season = {"season": 2026, "targets": 20, "receptions": 19}
    assert pm._season_targets_guarded(season)["targets"] is None


def test_base_arm_has_no_volume_floor():
    # Targets below receptions is impossible at any volume: a
    # 3-target, 9-reception line is guarded by the base arm even
    # though it sits far below the catch-rate arm's floor.
    season = {"season": 2026, "targets": 3, "receptions": 9}
    guarded = pm._season_targets_guarded(season)
    assert guarded["targets"] is None
    assert guarded is not season


def test_absent_targets_untouched():
    season = {"season": 2026, "targets": None, "receptions": 47}
    assert pm._season_targets_guarded(season) is season
    season2 = {"season": 2026, "receptions": 47}
    assert pm._season_targets_guarded(season2) is season2


def test_targets_without_receptions_untouched():
    season = {"season": 2026, "targets": 30, "receptions": None}
    assert pm._season_targets_guarded(season) is season


# ── the utilization leg reads the proxy for a guarded season ────

def test_utilization_prices_proxy_not_fragment():
    season = {"season": 2026, "games_played": 11, "targets": 18,
              "receptions": 47, "receiving_yards": 569}
    raw = pm._utilization_of_season(season, "TE")
    guarded = pm._utilization_of_season(
        pm._season_targets_guarded(season), "TE")
    missing = pm._utilization_of_season(
        {**season, "targets": None}, "TE")
    assert guarded == missing
    assert guarded != raw


def test_utilization_prices_proxy_not_catch_rate_fragment():
    season = {"season": 2026, "games_played": 11, "targets": 54,
              "receptions": 49, "receiving_yards": 858}
    raw = pm._utilization_of_season(season, "WR")
    guarded = pm._utilization_of_season(
        pm._season_targets_guarded(season), "WR")
    missing = pm._utilization_of_season(
        {**season, "targets": None}, "WR")
    assert guarded == missing
    assert guarded != raw


# ── end to end through score_prospect ───────────────────────────

def _season(year, team, rec=0, rec_yds=0, tgts=None, gp=12, dom=0.25):
    return {"season": year, "team": team, "games_played": gp,
            "rush_attempts": 0, "rush_yards": 0, "rush_tds": 0,
            "receptions": rec, "receiving_yards": rec_yds,
            "receiving_tds": 4, "targets": tgts,
            "dominator_rating": dom,
            "pass_attempts": 0, "pass_yards": 0, "pass_tds": 0}


def _wr(fragment_targets):
    return {
        "player_id": "TEST_WR", "name": "Test Receiver",
        "position": "WR", "age": 21.5, "draft_class_year": 2027,
        "school": "LSU",
        "seasons": [
            _season(2025, "LSU", rec=40, rec_yds=600, tgts=62),
            _season(2026, "LSU", rec=47, rec_yds=700,
                    tgts=fragment_targets, dom=0.30),
        ],
        "athleticism": {},
    }


def test_score_with_fragment_equals_score_with_targets_missing():
    frag = pm.score_prospect(_wr(18), {}, skip_sagarin=True)
    missing = pm.score_prospect(_wr(None), {}, skip_sagarin=True)
    assert frag["prospect_score"] == missing["prospect_score"]
    assert frag["utilization_score"] == missing["utilization_score"]


def test_score_with_catch_rate_fragment_equals_missing():
    # 47 receptions on 52 targets is a 90.4% implied catch rate:
    # the arm fires and the score is the targets-missing score.
    frag = pm.score_prospect(_wr(52), {}, skip_sagarin=True)
    missing = pm.score_prospect(_wr(None), {}, skip_sagarin=True)
    assert frag["prospect_score"] == missing["prospect_score"]
    assert frag["utilization_score"] == missing["utilization_score"]


def test_score_with_plausible_catch_rate_keeps_targets_read():
    # 47 receptions on 53 targets is 88.7%: under the ceiling, so
    # the targets read stands and differs from the missing read.
    valid = pm.score_prospect(_wr(53), {}, skip_sagarin=True)
    missing = pm.score_prospect(_wr(None), {}, skip_sagarin=True)
    assert valid["utilization_score"] != missing["utilization_score"]


def test_score_with_valid_targets_is_not_the_missing_read():
    valid = pm.score_prospect(_wr(72), {}, skip_sagarin=True)
    missing = pm.score_prospect(_wr(None), {}, skip_sagarin=True)
    assert valid["utilization_score"] != missing["utilization_score"]


def test_score_prospect_does_not_mutate_input_seasons():
    prospect = _wr(18)
    pm.score_prospect(prospect, {}, skip_sagarin=True)
    assert prospect["seasons"][1]["targets"] == 18
