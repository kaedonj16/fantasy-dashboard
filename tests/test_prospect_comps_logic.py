"""Comparable-player matching: profile-fit similarity, ranking, headshots.

The old logic matched on grade alone inside a +-5 band, so opposite
profiles with the same total ranked as identical comps. The similarity
now blends grade proximity with the component-leg profile both players
share, the pool widens to +-10, and each comp carries a resolved
headshot (stored URL, else the Sleeper CDN thumb by sleeper_id).
"""
import pytest

pytest.importorskip("flask")

from dashboard_services.rookie_api import (
    _comp_headshot,
    _comp_similarity,
    _rank_comparables,
)


def _cand(name, score, **legs):
    row = {
        "player_id": "HIST_" + name.replace(" ", "_").upper(),
        "name": name, "position": "WR", "draft_class_year": 2020,
        "school": "State", "prospect_score": score, "tier": 1,
        "tier_label": "Elite", "overall_rank": 1, "position_rank": 1,
        "actual_pick": 10, "actual_round": 1, "actual_nfl_team": "DAL",
        "headshot_url": None, "sleeper_id": None,
    }
    row.update(legs)
    return row


PROSPECT = {
    "prospect_score": 90.0,
    "production_score": 95.0, "efficiency_score": 60.0,
    "breakout_profile_score": 90.0, "competition_score": 85.0,
    "athleticism_score": 70.0, "age_score": 80.0,
}


def test_profile_fit_beats_same_grade_opposite_profile():
    twin = _cand("Profile Twin", 90.0, production_score=94.0,
                 efficiency_score=62.0, breakout_profile_score=88.0,
                 competition_score=84.0, athleticism_score=71.0,
                 age_score=79.0)
    opposite = _cand("Opposite", 90.0, production_score=55.0,
                     efficiency_score=98.0, breakout_profile_score=50.0,
                     competition_score=60.0, athleticism_score=99.0,
                     age_score=40.0)
    sim_twin, _ = _comp_similarity(PROSPECT, twin)
    sim_opp, _ = _comp_similarity(PROSPECT, opposite)
    assert sim_twin > sim_opp
    ranked = _rank_comparables(PROSPECT, [opposite, twin])
    assert ranked[0]["name"] == "Profile Twin"
    assert ranked[0]["similarity"] == sim_twin


def test_grade_only_fallback_when_legs_missing():
    bare = _cand("Bare", 88.0)
    sim, gap = _comp_similarity(PROSPECT, bare)
    assert gap == 2.0
    assert sim == 80  # grade-only: 100 * (1 - 2/10)


def test_similarity_clamped_to_50_99():
    far = _cand("Far", 80.0, production_score=10.0, efficiency_score=10.0,
                breakout_profile_score=10.0, competition_score=10.0,
                athleticism_score=10.0, age_score=10.0)
    sim, _ = _comp_similarity(PROSPECT, far)
    assert 50 <= sim <= 99


def test_ranking_caps_at_five_and_orders_by_similarity():
    rows = [_cand(f"P{i}", 90.0 - i, production_score=95.0 - i * 5,
                  efficiency_score=60.0, breakout_profile_score=90.0,
                  competition_score=85.0, athleticism_score=70.0,
                  age_score=80.0) for i in range(8)]
    ranked = _rank_comparables(PROSPECT, rows)
    assert len(ranked) == 5
    sims = [r["similarity"] for r in ranked]
    assert sims == sorted(sims, reverse=True)


def test_headshot_resolution_order():
    assert _comp_headshot({"headshot_url": "https://img/x.png",
                           "sleeper_id": "123"}) == "https://img/x.png"
    assert _comp_headshot({"headshot_url": None, "sleeper_id": "123"}) == \
        "https://sleepercdn.com/content/nfl/players/thumb/123.jpg"
    assert _comp_headshot({"headshot_url": None, "sleeper_id": None}) == ""
    ranked = _rank_comparables(PROSPECT, [_cand("Shot", 90.0, sleeper_id="999")])
    assert ranked[0]["headshot"].endswith("/999.jpg")


def test_components_payload_rounded_and_partial():
    ranked = _rank_comparables(PROSPECT, [_cand(
        "Legs", 90.0, production_score=94.6, efficiency_score=61.5,
        breakout_profile_score=88.2)])
    comps = ranked[0]["components"]
    assert comps == {"production": 95, "efficiency": 62, "breakout": 88}


def test_weak_matches_are_cut_by_the_floor():
    weak = _cand("Weak", 84.0, production_score=30.0, efficiency_score=30.0,
                 breakout_profile_score=30.0, competition_score=30.0,
                 athleticism_score=30.0, age_score=30.0)
    sim, _ = _comp_similarity(PROSPECT, weak)
    assert sim < 60
    assert _rank_comparables(PROSPECT, [weak]) == []


def test_draft_capital_leg_counts_toward_profile():
    base = dict(production_score=94.0, efficiency_score=62.0,
                breakout_profile_score=88.0, competition_score=84.0,
                athleticism_score=71.0, age_score=79.0)
    prospect = dict(PROSPECT, projected_draft_capital_score=95.0)
    same_cap = _cand("SameCap", 90.0, draft_capital_score=94.0, **base)
    no_cap = _cand("NoCap", 90.0, draft_capital_score=30.0, **base)
    sim_same, _ = _comp_similarity(prospect, same_cap)
    sim_no, _ = _comp_similarity(prospect, no_cap)
    assert sim_same > sim_no
