"""Acceptance tests for the 2026-12-10 archetype audit fixes
(R1-R7; report: prospect-runs/archetype_audit_2026-12-10.md).

R1  Developmental is capped at 60 whenever any role fit reaches
    60 (the Sadiq case: a .083-share miss on the old protective
    gate let "Developmental" headline the class's top TE).
R2  Descriptor corrections inside the existing fit architecture:
    "Slasher" replaces "Home-Run Threat" (whose inverse-dominator
    input contradicted the label), Committee Back's peaked mid
    bands are flattened and a feature gate bars it for backs with
    a feature marker, "Slot" is renamed "Chain Mover" (the spec
    measures short-area volume, not alignment), Blocking TE is
    capped without an inline frame or with a real receiving role,
    Deep Threat is capped under 14 yards per catch, and Pocket
    Passer is de-overlapped from Distributor.
R4  TE starter-volume seasons: 25+ receptions OR a 10+ game
    season (the audit's named blockers play 11-15 games a year
    and catch 2-22 passes; no catches-only bar sees them).
R5  Distributor cannot be the primary below 64% completions.
R6  rookie_api._archetype_fits_payload discloses the top two
    fits plus any capped fit beyond them, capped marked.
R7a A classification with seasons but no usable basis season
    reports omission_reason "no_basis_season", distinct from a
    rule omission.
"""

import copy

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

from data_building.rookie_pipeline.prospect_archetypes import (
    _starter_volume_seasons,
    classify_archetype,
)


def _classify(pos, seasons, profile=None):
    return classify_archetype(pos, copy.deepcopy(seasons),
                              profile=profile or {})


BAUGH_SEASONS = [
    {"season": 2026, "games_played": 12, "rush_attempts": 220,
     "rush_yards": 1170, "rush_tds": 9, "yds_per_carry": 5.32,
     "receptions": 24, "receiving_yards": 210,
     "dominator_rating": 0.344, "market_share_yards": 0.30},
]

MIDDLING_SEASONS = [
    {"season": 2026, "games_played": 12, "rush_attempts": 184,
     "rush_yards": 900, "rush_tds": 6, "yds_per_carry": 4.9,
     "receptions": 22, "receiving_yards": 180,
     "dominator_rating": 0.24, "market_share_yards": 0.22},
]

SADIQ_SEASONS = [
    {"season": 2024, "games_played": 13, "receptions": 24,
     "receiving_yards": 308, "receiving_tds": 2,
     "market_share_yards": 0.09, "yds_per_reception": 12.8},
    {"season": 2025, "games_played": 13, "receptions": 51,
     "receiving_yards": 560, "receiving_tds": 8,
     "market_share_yards": 0.16, "yds_per_reception": 11.0},
]


class TestR1DevelopmentalCap:
    def test_sadiq_shaped_te_is_not_developmental(self):
        r = _classify("TE", SADIQ_SEASONS,
                      {"weight_lbs": 245, "forty_yard": 4.39,
                       "age": 21.1})
        assert r["archetype"].split(" · ")[0] == "Two-Way TE"
        assert "Developmental" in r["fits_capped"]
        assert r["fits"]["Developmental"] <= 60.0

    def test_true_project_keeps_developmental(self):
        seasons = [
            {"season": 2026, "games_played": 11, "receptions": 12,
             "receiving_yards": 118, "receiving_tds": 1,
             "market_share_yards": 0.04, "yds_per_reception": 9.8},
        ]
        r = _classify("TE", seasons,
                      {"weight_lbs": 238, "forty_yard": 4.62,
                       "age": 20.4})
        assert r["archetype"] == "Developmental"


class TestR2RunningBackDescriptors:
    def test_baugh_shaped_back_is_a_slasher(self):
        r = _classify("RB", BAUGH_SEASONS,
                      {"weight_lbs": 225, "age": 21.0})
        assert r["archetype"].split(" · ")[0] == "Slasher"
        assert "Committee Back" not in r["archetype"]
        # The feature gate capped Committee at 50 (dom .344).
        assert r["fits"]["Committee Back"] <= 50.0
        assert "Committee Back" in r["fits_capped"]

    def test_middling_back_can_still_be_committee(self):
        r = _classify("RB", MIDDLING_SEASONS,
                      {"weight_lbs": 208, "age": 21.5})
        assert r["archetype"] == "Committee Back"

    def test_feature_share_back_is_never_committee(self):
        seasons = [
            {"season": 2026, "games_played": 12, "rush_attempts": 210,
             "rush_yards": 1050, "rush_tds": 7, "yds_per_carry": 5.0,
             "receptions": 18, "receiving_yards": 150,
             "dominator_rating": 0.32, "market_share_yards": 0.30},
        ]
        r = _classify("RB", seasons, {"weight_lbs": 200, "age": 21.0})
        assert r["fits"]["Committee Back"] <= 50.0
        assert (r["archetype"] or "").split(" · ")[0] != "Committee Back"

    def test_unmeasured_back_cannot_headline_slasher(self):
        # Size-speed is the label's claim; with neither measured
        # the fit is capped (the Hardy fixture shape: elite volume
        # and efficiency, no weight, no forty).
        seasons = [
            {"season": 2025, "games_played": 12, "rush_attempts": 253,
             "rush_yards": 1645, "rush_tds": 16, "yds_per_carry": 6.5,
             "receptions": 8, "receiving_yards": 54,
             "dominator_rating": 0.36, "market_share_yards": 0.30},
        ]
        r = _classify("RB", seasons, {"age": 21.9})
        assert "Slasher" in r["fits_capped"]
        assert r["fits"]["Slasher"] <= 70.0


class TestR2ReceiverAndTightEndDescriptors:
    def test_receiving_role_te_is_not_blocking(self):
        # The Raridon shape: 252 lb, 40 receiving yards a game at
        # a low team share. Blocking is capped; a two-way read wins.
        seasons = [
            {"season": 2025, "games_played": 13, "receptions": 45,
             "receiving_yards": 522, "receiving_tds": 3,
             "market_share_yards": 0.087, "yds_per_reception": 11.6},
        ]
        r = _classify("TE", seasons, {"weight_lbs": 252, "age": 21.8})
        assert r["fits"]["Blocking TE"] <= 55.0
        assert "Blocking TE" in r["fits_capped"]
        assert r["archetype"].split(" · ")[0] != "Blocking TE"

    def test_true_blocker_keeps_blocking_label(self):
        seasons = [
            {"season": 2025, "games_played": 13, "receptions": 16,
             "receiving_yards": 240, "receiving_tds": 1,
             "market_share_yards": 0.05, "yds_per_reception": 15.0},
        ]
        r = _classify("TE", seasons, {"weight_lbs": 258, "age": 22.0})
        assert r["archetype"] == "Blocking TE"

    def test_underneath_wr_deep_threat_is_capped(self):
        # 12.4 yards per catch is an underneath profile however
        # the TD rate spiked: Deep Threat caps at 60.
        seasons = [
            {"season": 2026, "games_played": 12, "receptions": 74,
             "receiving_yards": 920, "receiving_tds": 15,
             "dominator_rating": 0.24, "market_share_yards": 0.16,
             "yds_per_reception": 12.4},
        ]
        r = _classify("WR", seasons,
                      {"weight_lbs": 198, "forty_yard": 4.38,
                       "age": 21.3})
        assert r["fits"]["Deep Threat"] <= 60.0
        assert "Deep Threat" in r["fits_capped"]

    def test_short_area_volume_wr_is_a_chain_mover(self):
        seasons = [
            {"season": 2026, "games_played": 12, "receptions": 84,
             "receiving_yards": 840, "receiving_tds": 5,
             "dominator_rating": 0.22, "market_share_yards": 0.20,
             "yds_per_reception": 10.0},
        ]
        r = _classify("WR", seasons,
                      {"weight_lbs": 180, "forty_yard": 4.45,
                       "age": 21.0})
        assert r["archetype"].split(" · ")[0] == "Chain Mover"
        assert "Slot" not in r["archetype"]


class TestR4TeVolumeSeasons:
    def test_te_thresholds(self):
        assert _starter_volume_seasons(
            "TE", [{"receptions": 25, "games_played": 12}]) == 1
        # The blockers' form: a full season of games, few catches.
        assert _starter_volume_seasons(
            "TE", [{"receptions": 5, "games_played": 12}]) == 1
        assert _starter_volume_seasons(
            "TE", [{"receptions": 5, "games_played": 6}]) == 0

    def test_wr_threshold_unchanged(self):
        assert _starter_volume_seasons(
            "WR", [{"receptions": 39, "games_played": 12}]) == 0
        assert _starter_volume_seasons(
            "WR", [{"receptions": 40, "games_played": 12}]) == 1


def _qb_seasons(cmp_pct, pass_tds=30, ypa=8.4):
    return [{"season": 2025, "games_played": 13, "pass_attempts": 430,
             "completion_pct": cmp_pct, "pass_yards": 3600,
             "pass_tds": pass_tds, "td_int_ratio": 3.0,
             "yds_per_attempt": ypa, "rush_yards": 60, "rush_tds": 1,
             "team_total_yards": 5200}]


class TestR5DistributorBar:
    def test_distributor_cannot_headline_under_64(self):
        # Distributor is the raw top fit at 61% completions on a
        # short, accurate, low-depth line; the bar rotates it out
        # and the next fit headlines.
        r = _classify("QB", _qb_seasons(61.0, pass_tds=24, ypa=7.2),
                      {"weight_lbs": 215, "age": 21.5})
        assert r["archetype"] is not None
        assert r["archetype"].split(" · ")[0] != "Distributor"
        assert "Distributor" not in r["archetype"]

    def test_distributor_allowed_at_66(self):
        r = _classify("QB", _qb_seasons(66.5),
                      {"weight_lbs": 215, "age": 21.5})
        assert r["archetype"].split(" · ")[0] == "Distributor"


class TestR6FitsPayload:
    def test_top_two_plus_capped_third(self):
        from dashboard_services.rookie_api import _archetype_fits_payload
        arch = {"fits": {"Gunslinger": 80.5, "Pocket Passer": 75.0,
                         "Distributor": 68.0, "Dual-Threat": 42.0},
                "fits_capped": ["Distributor"]}
        out = _archetype_fits_payload(arch)
        assert [e["label"] for e in out] == [
            "Gunslinger", "Pocket Passer", "Distributor"]
        assert out[2]["capped"] is True
        assert out[0]["capped"] is False
        assert out[0]["fit"] == 80.5

    def test_no_capped_no_extra_entries(self):
        from dashboard_services.rookie_api import _archetype_fits_payload
        out = _archetype_fits_payload(
            {"fits": {"Workhorse": 82.3, "Slasher": 80.7},
             "fits_capped": []})
        assert [e["label"] for e in out] == ["Workhorse", "Slasher"]


class TestR7OmissionReason:
    def test_no_basis_season_is_distinct(self):
        seasons = [
            {"season": 2025, "games_played": None,
             "rush_attempts": 200, "rush_yards": 939, "rush_tds": 8,
             "yds_per_carry": 4.7, "receptions": 20,
             "receiving_yards": 150, "dominator_rating": 0.28,
             "market_share_yards": 0.25},
        ]
        r = _classify("RB", seasons, {"weight_lbs": 205})
        assert r["archetype"] is None
        assert r["omission_reason"] == "no_basis_season"

    def test_no_seasons_reason(self):
        r = _classify("RB", [], {})
        assert r["archetype"] is None
        assert r["omission_reason"] == "no_seasons"
