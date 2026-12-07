"""Comparables defect fixes (2026-12-05): like-for-like capital,
placeholder-pair evidence, the collapsed-row similarity evidence
and the Compare button wiring.

Defect A: the similarity's capital pair compared a live
prospect's projected capital score (stamped by the market layer
from his implied pick, on the current position pick curve)
against candidates' stored draft_capital_score, a legacy scale
(only 172 of 823 stored values equal curve(actual pick)). Both
sides are now recomputed from picks on the one curve at serve
time; the stored candidate column no longer drives the leg.

Defect B: two near-empty files used to match each other at 90 —
their shared "legs" were the model's neutral placeholders
(production / efficiency / breakout at exactly 52.0, age at
exactly 50.0) agreeing with each other. Placeholder pairs are
not evidence: a pair needs at least COMP_MIN_SHARED_REAL_LEGS
real shared legs to be a comp at all, and its similarity is
capped by an evidence ceiling (50 + 7 per shared real leg).
"""
import pathlib

import pytest

pytest.importorskip("flask")

import dashboard_services.rookie_api as ra
from dashboard_services.rookie_api import (
    _comp_capital_value,
    _comp_real_pairs,
    _comp_similarity,
    _rank_comparables,
)
from data_building.rookie_pipeline.market_blend import capital_score

ROOT = pathlib.Path(__file__).resolve().parents[1]

FULL_LEGS = dict(production_score=94.0, efficiency_score=62.0,
                 breakout_profile_score=88.0, competition_score=84.0,
                 athleticism_score=71.0, age_score=79.0)


def _row(name, score, year=2020, pos="WR", pick=10, **legs):
    row = {
        "player_id": "HIST_" + name.replace(" ", "_").upper(),
        "name": name, "position": pos, "draft_class_year": year,
        "school": "State", "prospect_score": score, "tier": 1,
        "tier_label": "Elite", "overall_rank": 1, "position_rank": 1,
        "actual_pick": pick, "actual_round": 1, "actual_nfl_team": "DAL",
        "headshot_url": None, "sleeper_id": None,
    }
    row.update(legs)
    return row


def _prospect(score=90.0, **kw):
    p = {"prospect_score": score, "position": "WR"}
    p.update(FULL_LEGS)
    p.update(kw)
    return p


# ── Defect A: capital priced from picks, one curve, both sides ──────

def test_stored_capital_column_no_longer_drives_the_leg():
    # Same pick, wildly different stored columns -> identical
    # capital value and identical similarity.
    prospect = _prospect(projected_draft_capital_score=2.0)
    low = _row("Stored Low", 90.0, pick=236, draft_capital_score=0.85,
               **FULL_LEGS)
    high = _row("Stored High", 90.0, pick=236, draft_capital_score=88.0,
                **FULL_LEGS)
    assert _comp_capital_value(low, candidate=True) == \
        capital_score(236, "WR") == 2.0
    assert _comp_capital_value(high, candidate=True) == 2.0
    assert _comp_similarity(prospect, low) == \
        _comp_similarity(prospect, high)


def test_capital_pair_uses_the_actual_pick():
    prospect = _prospect(projected_draft_capital_score=2.0)
    cand = _row("First Rounder", 90.0, pick=22, draft_capital_score=0.85,
                **FULL_LEGS)
    pairs = dict((label, (pv, cv)) for label, pv, cv
                 in _comp_real_pairs(prospect, cand))
    pv, cv = pairs["Draft capital"]
    assert pv == 2.0
    assert cv == capital_score(22, "WR")  # 74.13, not the stored 0.85


def test_undrafted_candidate_prices_at_the_below_board_pick():
    cand = _row("Undrafted", 40.0, pick=None, **FULL_LEGS)
    assert _comp_capital_value(cand, candidate=True) == \
        capital_score(262, "WR") == 2.0


def test_archive_prospect_capital_comes_from_his_actual_pick():
    # Archive detail rows carry actual_pick and no projected
    # column; before the fix their capital pair was always skipped.
    prospect = _prospect(actual_pick=18)
    prospect.pop("projected_draft_capital_score", None)
    assert _comp_capital_value(prospect, candidate=False) == \
        capital_score(18, "WR")


def test_prospect_without_any_pick_basis_skips_the_capital_pair():
    prospect = _prospect()  # no actual pick, no projected value
    cand = _row("Picked", 90.0, pick=10, **FULL_LEGS)
    labels = [label for label, _pv, _cv in _comp_real_pairs(prospect, cand)]
    assert "Draft capital" not in labels
    assert len(labels) == 6


# ── Defect B: placeholder pairs are not evidence ────────────────────

# The stored files behind the audit's example (production dump,
# 2026-12-05): Joe Callahan '16 comped to Dustin Vaughan '14 at 90.
CALLAHAN = dict(production_score=52.0, efficiency_score=52.0,
                breakout_profile_score=52.0, competition_score=None,
                athleticism_score=None, age_score=70.92,
                draft_capital_score=0.72)
VAUGHAN = dict(production_score=52.0, efficiency_score=None,
               breakout_profile_score=52.0, competition_score=None,
               athleticism_score=55.0, age_score=65.54,
               draft_capital_score=0.72)


def test_callahan_vaughan_no_longer_match():
    prospect = _row("Joe Callahan", 33.16, year=2016, pos="QB",
                    pick=None, **CALLAHAN)
    cand = _row("Dustin Vaughan", 31.43, year=2014, pos="QB",
                pick=None, **VAUGHAN)
    # Real shared pairs: age and (undrafted) capital only — the
    # production and breakout "agreements" are 52.0 = 52.0, the
    # model's neutral placeholder on both sides.
    labels = [label for label, _pv, _cv in _comp_real_pairs(prospect, cand)]
    assert labels == ["Age", "Draft capital"]
    sim, _gap = _comp_similarity(prospect, cand)
    assert sim is None
    assert _rank_comparables(prospect, [cand]) == []


def test_placeholder_pairs_do_not_count_or_appear():
    legs = dict(production_score=52.0, efficiency_score=52.0,
                breakout_profile_score=52.0, competition_score=84.0,
                athleticism_score=71.0, age_score=79.0)
    prospect = _prospect(projected_draft_capital_score=2.0, **legs)
    cand = _row("Same Absence", 90.0, pick=236, **legs)
    labels = [label for label, _pv, _cv in _comp_real_pairs(prospect, cand)]
    assert labels == ["Competition", "Athleticism", "Age", "Draft capital"]
    sim, _gap = _comp_similarity(prospect, cand)
    assert sim is not None  # 4 real pairs: eligible, on real evidence only


def test_age_at_the_neutral_is_not_evidence():
    prospect = _prospect(age_score=50.0)
    cand = _row("No Birthdate", 90.0, age_score=88.0, **{
        k: v for k, v in FULL_LEGS.items() if k != "age_score"})
    labels = [label for label, _pv, _cv in _comp_real_pairs(prospect, cand)]
    assert "Age" not in labels


def test_threshold_boundary_three_real_legs_is_not_a_comp():
    three = dict(production_score=94.0, efficiency_score=62.0,
                 breakout_profile_score=88.0)
    prospect = _prospect()
    cand = _row("Three Legs", 90.0, pick=None, **three)
    # Capital is skipped (the prospect carries no pick basis), so
    # the pair shares exactly the three legs above.
    sim, _gap = _comp_similarity(prospect, cand)
    assert sim is None
    four = dict(three, competition_score=84.0)
    cand4 = _row("Four Legs", 90.0, pick=None, **four)
    sim4, _gap4 = _comp_similarity(prospect, cand4)
    assert sim4 is not None


def test_evidence_ceiling_caps_thin_pairs():
    # Identical profiles and identical grades: the raw similarity
    # is 99 at any leg count, so the return value is exactly the
    # evidence ceiling for the shared real legs.
    def twin_pair(n_real):
        legs = dict(production_score=80.0, efficiency_score=80.0,
                    breakout_profile_score=80.0, competition_score=80.0,
                    athleticism_score=80.0, age_score=80.0)
        keys = ["production_score", "efficiency_score",
                "breakout_profile_score", "competition_score",
                "athleticism_score", "age_score"]
        use = {k: legs[k] for k in keys[:n_real]}
        prospect = {"prospect_score": 90.0, "position": "WR", **use}
        cand = _row("Twin", 90.0, pick=None, **use)
        if n_real == 7:
            prospect["projected_draft_capital_score"] = \
                capital_score(10, "WR")
            cand["actual_pick"] = 10
        return prospect, cand

    sim4, _ = _comp_similarity(*twin_pair(4))
    assert sim4 == 78
    sim5, _ = _comp_similarity(*twin_pair(5))
    assert sim5 == 85
    sim7, _ = _comp_similarity(*twin_pair(7))
    assert sim7 == 99


# ── Payload: closest-pairs evidence + archive id + curve capital ────

def test_ranked_payload_carries_closest_archive_id_and_curve_capital():
    prospect = _prospect(projected_draft_capital_score=76.3)
    cand = _row("Treylon Burks", 90.0, year=2022, pick=18,
                draft_capital_score=3.0, **FULL_LEGS)
    ranked = _rank_comparables(prospect, [cand])
    assert len(ranked) == 1
    comp = ranked[0]
    assert comp["archive_id"] == ra.archive_player_id(2022, "WR",
                                                      "Treylon Burks")
    assert comp["archive_id"].startswith("ARCHIVE_2022_WR_")
    # Components price capital off the pick (18), not the stored 3.0.
    assert comp["components"]["capital"] == round(capital_score(18, "WR"))
    closest = comp["closest"]
    assert 1 <= len(closest) <= 3
    gaps = [abs(p["prospect"] - p["comp"]) for p in closest]
    assert gaps == sorted(gaps)
    assert {p["label"] for p in closest} <= {
        "Production", "Efficiency", "Breakout", "Competition",
        "Athleticism", "Age", "Draft capital"}


def test_closest_never_cites_a_placeholder_pair():
    legs = dict(production_score=52.0, efficiency_score=62.0,
                breakout_profile_score=88.0, competition_score=84.0,
                athleticism_score=71.0, age_score=79.0)
    prospect = _prospect(**legs)
    cand = _row("Placeholder Twin", 90.0, pick=None, **legs)
    ranked = _rank_comparables(prospect, [cand])
    assert ranked
    # Production agrees at exactly 0 gap — and is still not cited,
    # because 52.0 = 52.0 is the same absence, not a resemblance.
    assert "Production" not in {p["label"] for p in ranked[0]["closest"]}


# ── Notes consumer: the same similarity, the same honesty ───────────

def test_comp_bullet_names_nothing_for_a_placeholder_file():
    from data_building.rookie_pipeline.prospect_model import _comp_bullet
    score = {"draft_class_year": 2016, "prospect_score": 33.16,
             "position": "QB", **CALLAHAN}
    pool = [_row("Dustin Vaughan", 31.43, year=2014, pos="QB",
                 pick=None, **VAUGHAN)]
    assert _comp_bullet(score, "QB", pool) == ""


def test_comp_bullet_still_names_a_real_match():
    from data_building.rookie_pipeline.prospect_model import _comp_bullet
    score = {"draft_class_year": 2027, "prospect_score": 90.0,
             "position": "WR",
             "projected_draft_capital_score": capital_score(10, "WR"),
             **FULL_LEGS}
    pool = [_row("Real Comp", 90.0, year=2020, pick=10, **FULL_LEGS)]
    line = _comp_bullet(score, "WR", pool)
    assert "Real Comp" in line


# ── Renderers: evidence line + Compare button in both ───────────────

def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


@pytest.mark.parametrize("rel,fn", [
    ("static/app.js", "rcfRcOpenCompCompare"),
    ("static/prospects.js", "rkRcOpenCompCompare"),
])
def test_renderers_show_evidence_line_and_compare_button(rel, fn):
    src = _read(rel)
    assert "rc-comp-why" in src
    assert "c.closest" in src
    assert "data-comp-cmp" in src
    assert fn in src
    # The button loads the comp into the existing Prospect Compare
    # (right side + open), it does not toggle the leg panel.
    assert "CmpState.right" in src
    assert "CmpOpen()" in src


@pytest.mark.parametrize("rel", ["static/app.js", "static/prospects.js"])
def test_renderers_put_sim_and_compare_on_their_own_foot_row(rel):
    # The rail is 262px of content width: avatar + name/meta/evidence
    # + similarity + Compare + chevron on ONE flex line squeezed the
    # info column to ~26px and stacked every word on its own line
    # (Kaedon's 2026-12-07 Dixon screenshot). The similarity and the
    # Compare button now sit on a foot row under the info, and the
    # evidence pairs read prospect/comp instead of a flat number
    # chain joined by middots.
    src = _read(rel)
    assert "rc-comp-foot" in src
    assert "p.prospect + '/' + p.comp" in src
    assert "p.prospect + ' · ' + p.comp" not in src


def test_comp_foot_styles_present():
    css = _read("static/dashboard.css")
    assert ".rc-comp-foot" in css
    block = css[css.index(".rc-comp-foot {"):css.index(".rc-comp-foot {") + 300]
    assert "padding: 0 0 11px 53px;" in block
    assert ".rc-comp-foot .rc-comp-cmp { margin-left: auto; }" in css


def test_compare_styles_present_and_no_banned_radius():
    css = _read("static/dashboard.css")
    assert ".rc-comp-why" in css
    assert ".rc-comp-cmp" in css
    block = css[css.index(".rc-comp-why"):css.index(".rc-comp-cmp") + 400]
    assert "999px" not in block
