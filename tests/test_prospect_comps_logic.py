"""Comparable-player matching: profile-fit similarity, ranking, headshots.

The old logic matched on grade alone inside a +-5 band, so opposite
profiles with the same total ranked as identical comps. The similarity
now blends grade proximity with the component-leg profile both players
share, the pool widens to +-10, and each comp carries a resolved
headshot (stored URL, else the Sleeper CDN thumb by sleeper_id).
"""
import pytest

pytest.importorskip("flask")

import dashboard_services.rookie_api as ra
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


def test_no_comp_without_shared_real_legs():
    # A candidate sharing fewer than COMP_MIN_SHARED_REAL_LEGS
    # real leg pairs is not a comp at any grade proximity: the
    # grade-only fallback is gone (two near-empty files used to
    # match each other on grade alone).
    bare = _cand("Bare", 88.0)
    sim, gap = _comp_similarity(PROSPECT, bare)
    assert gap == 2.0
    assert sim is None
    assert _rank_comparables(PROSPECT, [bare]) == []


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
    ranked = _rank_comparables(PROSPECT, [_cand(
        "Shot", 90.0, sleeper_id="999", production_score=94.0,
        efficiency_score=62.0, breakout_profile_score=88.0,
        competition_score=84.0, athleticism_score=71.0,
        age_score=79.0)])
    assert ranked[0]["headshot"].endswith("/999.jpg")


def test_components_payload_rounded_and_partial():
    ranked = _rank_comparables(PROSPECT, [_cand(
        "Legs", 90.0, production_score=94.6, efficiency_score=61.5,
        breakout_profile_score=88.2, competition_score=84.0)])
    comps = ranked[0]["components"]
    # Capital is the serve-time curve value for the candidate's
    # actual pick (10 -> 89.29), not a stored column.
    assert comps == {"production": 95, "efficiency": 62,
                     "breakout": 88, "competition": 84, "capital": 89}


def test_weak_matches_are_cut_by_the_floor():
    weak = _cand("Weak", 84.0, production_score=30.0, efficiency_score=30.0,
                 breakout_profile_score=30.0, competition_score=30.0,
                 athleticism_score=30.0, age_score=30.0)
    sim, _ = _comp_similarity(PROSPECT, weak)
    assert sim < 60
    assert _rank_comparables(PROSPECT, [weak]) == []


def _fake_index(monkeypatch, by_name):
    monkeypatch.setattr(ra, "_players_index_by_name", lambda: by_name)


# --- Pool-duplicate guard: one row per person -----------------------
# The historical pool carried Ja'Marr Chase twice (a 'LSU' row and a
# 'Louisiana State' row, identical legs), and both rendered in the
# modal. _rank_comparables now dedupes by normalized name + class.

_CHASE_LEGS = dict(production_score=100.0, efficiency_score=100.0,
                   breakout_profile_score=85.0, competition_score=100.0,
                   athleticism_score=78.0, age_score=95.0)


def _chase_row(player_id, school, **over):
    row = _cand("Ja'Marr Chase", 100.0, **_CHASE_LEGS)
    row.update({"player_id": player_id, "school": school,
                "draft_class_year": 2021})
    row.update(over)
    return row


def test_school_variant_duplicate_returns_person_once():
    elite = {"prospect_score": 98.0, "production_score": 100.0,
             "efficiency_score": 100.0, "breakout_profile_score": 85.0,
             "competition_score": 100.0, "athleticism_score": 78.0,
             "age_score": 95.0}
    rows = [_chase_row("HIST_2021_JAMARR_CHASE", "LSU"),
            _chase_row("HIST_2021_JA_MARR_CHASE", "Louisiana State")]
    ranked = _rank_comparables(elite, rows)
    names = [r["name"] for r in ranked]
    assert names == ["Ja'Marr Chase"]


def test_duplicate_keeps_highest_similarity_row():
    elite = {"prospect_score": 98.0, "production_score": 100.0,
             "efficiency_score": 100.0, "breakout_profile_score": 85.0,
             "competition_score": 100.0, "athleticism_score": 78.0,
             "age_score": 95.0}
    off_profile = _chase_row("HIST_2021_JAMARR_CHASE", "LSU",
                             efficiency_score=70.0)
    exact = _chase_row("HIST_2021_JA_MARR_CHASE", "Louisiana State")
    ranked = _rank_comparables(elite, [off_profile, exact])
    assert len(ranked) == 1
    assert ranked[0]["player_id"] == "HIST_2021_JA_MARR_CHASE"
    assert ranked[0]["similarity"] == 91


def test_initials_variant_duplicate_merges():
    a = _cand("D.J. Moore", 90.0, production_score=94.0,
              efficiency_score=62.0, breakout_profile_score=88.0,
              competition_score=84.0, athleticism_score=71.0,
              age_score=79.0)
    b = _cand("DJ Moore", 90.0, production_score=94.0,
              efficiency_score=62.0, breakout_profile_score=88.0,
              competition_score=84.0, athleticism_score=71.0,
              age_score=79.0)
    ranked = _rank_comparables(PROSPECT, [a, b])
    assert len(ranked) == 1


def test_same_name_different_class_years_not_merged():
    a = _cand("Chris Smith", 90.0, production_score=94.0,
              efficiency_score=62.0, breakout_profile_score=88.0,
              competition_score=84.0, athleticism_score=71.0,
              age_score=79.0)
    b = _cand("Chris Smith", 90.0, production_score=94.0,
              efficiency_score=62.0, breakout_profile_score=88.0,
              competition_score=84.0, athleticism_score=71.0,
              age_score=79.0)
    b["draft_class_year"] = 2019
    ranked = _rank_comparables(PROSPECT, [a, b])
    assert len(ranked) == 2


def test_dedupe_runs_before_the_five_cap():
    rows = [_cand(f"P{i}", 90.0 - i, production_score=95.0 - i * 5,
                  efficiency_score=60.0, breakout_profile_score=90.0,
                  competition_score=85.0, athleticism_score=70.0,
                  age_score=80.0) for i in range(5)]
    dupe = dict(rows[0])
    dupe["player_id"] = "HIST_P0_AGAIN"
    dupe["school"] = "State University"
    ranked = _rank_comparables(PROSPECT, rows + [dupe])
    assert len(ranked) == 5
    assert len({r["name"] for r in ranked}) == 5


class _FakeConn:
    def __init__(self, calls):
        self.calls = calls

    def execute(self, sql, params=None):
        self.calls.append((sql, params))

    def commit(self):
        self.calls.append(("COMMIT", None))


class _FakeConnCtx:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return _FakeConn(self.calls)

    def __exit__(self, *exc):
        return False


def test_index_resolver_exact_match(monkeypatch):
    _fake_index(monkeypatch, {"jamarr chase": [("7564", "WR")]})
    row = {"name": "Ja'Marr Chase", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) == "7564"
    assert _comp_headshot(row) == \
        "https://sleepercdn.com/content/nfl/players/thumb/7564.jpg"


def test_index_resolver_suffix_and_punctuation_variant(monkeypatch):
    # The index stores "Marvin Harrison Jr."; the historical row
    # stores "Marvin Harrison Jr". Both normalize to the same key.
    assert ra._normalize_player_name("Marvin Harrison Jr.") == \
        ra._normalize_player_name("Marvin Harrison Jr") == "marvin harrison"
    _fake_index(monkeypatch, {"marvin harrison": [("11628", "WR")]})
    row = {"name": "Marvin Harrison Jr", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) == "11628"


def test_index_resolver_position_mismatch_rejected(monkeypatch):
    _fake_index(monkeypatch, {"chris smith": [("111", "RB")]})
    row = {"name": "Chris Smith", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) is None
    assert _comp_headshot(row) == ""


def test_index_resolver_duplicate_name_ambiguity_rejected(monkeypatch):
    _fake_index(monkeypatch, {"sam smith": [("1", "WR"), ("2", "WR")]})
    row = {"name": "Sam Smith", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) is None
    assert _comp_headshot(row) == ""


def test_index_resolver_missing_index_returns_empty(monkeypatch):
    _fake_index(monkeypatch, {})
    row = {"name": "Ja'Marr Chase", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) is None
    assert _comp_headshot(row) == ""


def test_rank_comparables_resolves_headshot_and_persists(monkeypatch):
    _fake_index(monkeypatch, {"real comp": [("4242", "WR")]})
    calls = []
    monkeypatch.setattr("dashboard_services.db.get_conn",
                        lambda: _FakeConnCtx(calls))
    comp = _cand("Real Comp", 90.0, production_score=94.0,
                 efficiency_score=62.0, breakout_profile_score=88.0,
                 competition_score=84.0, athleticism_score=71.0,
                 age_score=79.0)
    ranked = _rank_comparables(PROSPECT, [comp])
    assert ranked[0]["headshot"] == \
        "https://sleepercdn.com/content/nfl/players/thumb/4242.jpg"
    # headshot_url stays the raw stored value (NULL here).
    assert ranked[0]["headshot_url"] is None
    updates = [c for c in calls if "UPDATE historical_prospect_grades" in c[0]]
    assert updates and updates[0][1] == ("4242", comp["player_id"])


def test_draft_capital_leg_counts_toward_profile():
    # The capital pair is priced from PICKS on the one curve at
    # serve time (the prospect's projected value vs the candidate's
    # actual pick); the candidate's stored draft_capital_score
    # column is a legacy scale and no longer drives the leg — both
    # rows below store the opposite of their pick to prove it.
    base = dict(production_score=94.0, efficiency_score=62.0,
                breakout_profile_score=88.0, competition_score=84.0,
                athleticism_score=71.0, age_score=79.0)
    prospect = dict(PROSPECT, projected_draft_capital_score=95.0)
    same_cap = _cand("SameCap", 90.0, draft_capital_score=2.0,
                     actual_pick=7, **base)
    no_cap = _cand("NoCap", 90.0, draft_capital_score=99.0,
                   actual_pick=200, **base)
    sim_same, _ = _comp_similarity(prospect, same_cap)
    sim_no, _ = _comp_similarity(prospect, no_cap)
    assert sim_same > sim_no
