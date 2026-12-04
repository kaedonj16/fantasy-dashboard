"""Tests for prospect model v3.17: charted data removed from
grading.

Kaedon's 2026-11-29 licensing ruling: PFF (and likewise SIS /
Reception Perception) consumer data is licensed
personal/non-commercial only, so charted fields must not be
loaded into BR Fantasy's pipeline, grades, notes, or profiles.
PR #3316 stripped the scouting-notes builder; the footprint
audit that followed (prospect-runs/
charted-data-footprint-audit-2026-11-29.md) found the grading
path still priced charted data through 18 read sites: season-row
columns loaded by the pipeline (yards_after_catch_per_reception
multipliers in production, the WR efficiency 70/30 YAC blend,
the contested-catch translation adjustment) and eval metrics
the Sunday evaluation pipeline built from the same columns
(yprr, contested, avg_depth_of_target, explosive_run_rate,
yac_per_att, the Reception Perception family, and the
PFF-named pff_passing_grade / pff_rushing_grade fields), plus
modeled proxies occupying two of the slots (the aDOT proxy and
the RB yards-after-contact proxy).

3.17's removal semantics: a charted-family input is treated as
ABSENT - the adjustment simply does not fire, exactly as it
already did not for players who never had the data. Leg weights
are not renormalized; the legs already handle missing
components for the majority of players. rookie_sources.py stops
producing the metrics: the DIRECT_MAP charted entries and the
PPA-to-PFF-grade mappings are removed, and the Derived source's
charted-family proxy handlers are unwired.

Lab (prospect-runs/charted-removal-lab-2026-11-29.md): the
gate frame carries zero charted exposure (0 of 2,265 profiles -
the substrate predates the adv_metrics load), so the frame gate
is byte-identical to 3.16 at every position (QB .4187/.4639/
19.0, RB .4763/.4855/7.0, WR .4034/.4728/9.5, TE .4295/.3721/
5.1, verified byte-for-byte against the shipped rescore_316).
The live exposure sits in the 2026 class's loaded seasons and
in stored eval metrics. The lab's read-only live pass (old code
reproduced the stored 3.16 grades exactly, 332/332) found 145
of 189 players in the 2026 class changing, 29 by 2+ points,
almost all down (charted inputs were net-inflating the loaded
class; max Eric McAlister -5.12, Makai Lemon 87.13 -> 82.12);
the 2027 class moved at most 1.41 (the Derived proxies stopping
firing). Anchors held: Smith 97.51 and Love 93.86 unchanged.

The killer guard below: a fixture prospect WITH every charted
column and eval metric populated grades IDENTICALLY - every
leg and the final grade - to the same fixture with them absent,
at every position. Under 3.16 the WR fixture moved +7.30
(production 78.63 -> 92.41, efficiency 67.51 -> 100.0,
translation -1.5); under 3.17 the two are the same player.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import prospect_model as pm
from data_building.rookie_pipeline.rookie_sources import (
    DerivedRookieMetricsSource,
    ProspectSeasonStatsSource,
    RookieMetricSpec,
)


class TestVersion:
    def test_model_version_is_317(self):
        assert pm.MODEL_VERSION == "3.26"


# ── fixtures ─────────────────────────────────────────────────────

def _prospect(name, pos, seasons, eval_metrics=None):
    p = {"name": name, "position": pos, "school": "State U",
         "player_id": f"TEST_{name.upper().replace(' ', '_')}",
         "draft_class_year": 2026, "age": 21.5, "conference": "SEC",
         "height_inches": 73, "weight_lbs": 205, "athleticism": None,
         "early_declare": True, "transfer_history": [],
         "seasons": seasons}
    if eval_metrics is not None:
        p["_eval_metrics"] = eval_metrics
    return p


def _wr_seasons(charted):
    out = []
    for (yr, gp, rec, yds, tds, tgt, dom, mkt) in (
            (2024, 12, 62, 940, 8, 95, 0.31, 0.24),
            (2025, 13, 78, 1240, 11, 118, 0.36, 0.28)):
        s = {"season": yr, "games_played": gp, "team": "State U",
             "conference": "SEC", "receptions": rec,
             "receiving_yards": yds, "receiving_tds": tds,
             "targets": tgt, "rush_attempts": 5, "rush_yards": 30,
             "rush_tds": 0, "dominator_rating": dom,
             "market_share_yards": mkt, "market_share_tds": 0.22,
             "team_pass_yards": 3900, "team_total_yards": 5600,
             "team_pass_tds": 30, "team_total_tds": 52,
             "yds_per_reception": round(yds / rec, 2)}
        if charted:
            s.update({"yards_after_catch_per_reception": 7.6,
                      "yards_after_catch": 590,
                      "contested_catch_rate": 28.0,
                      "slot_rate": 22.0, "wide_rate": 74.0,
                      "avg_depth_of_target": 13.5, "drop_rate": 4.0})
        out.append(s)
    return out


_WR_EVAL = {
    "yprr": {"value": 2.65, "confidence": 0.88},
    "contested_catch_rate": {"value": 68.0, "confidence": 0.86},
    "contested_catch_rate_rp": {"value": 62.0, "confidence": 0.86},
    "avg_depth_of_target": {"value": 13.5, "confidence": 0.84},
    "success_rate_vs_press": {"value": 78.0, "confidence": 0.85},
    "success_rate_vs_man": {"value": 68.0, "confidence": 0.85},
    "success_rate_vs_zone": {"value": 75.0, "confidence": 0.85},
    "tackle_break_rate": {"value": 22.0, "confidence": 0.80},
    "route_target_rate": {"value": 38.0, "confidence": 0.85},
    "yac_per_att": {"value": 7.1, "confidence": 0.80},
    "tprr": {"value": 0.34, "confidence": 0.28},
}


def _te_seasons(charted):
    out = []
    for (yr, gp, rec, yds, tds, tgt, dom, mkt) in (
            (2024, 12, 41, 520, 5, 58, 0.20, 0.14),
            (2025, 13, 56, 760, 7, 74, 0.26, 0.18)):
        s = {"season": yr, "games_played": gp, "team": "State U",
             "conference": "SEC", "receptions": rec,
             "receiving_yards": yds, "receiving_tds": tds,
             "targets": tgt, "rush_attempts": 2, "rush_yards": 9,
             "rush_tds": 0, "dominator_rating": dom,
             "market_share_yards": mkt, "market_share_tds": 0.16,
             "team_pass_yards": 3900, "team_total_yards": 5600,
             "team_pass_tds": 30, "team_total_tds": 52,
             "yds_per_reception": round(yds / rec, 2)}
        if charted:
            s.update({"yards_after_catch_per_reception": 5.6,
                      "yards_after_catch": 310,
                      "contested_catch_rate": 55.0,
                      "inline_rate": 40.0, "slot_rate": 35.0,
                      "avg_depth_of_target": 9.5, "drop_rate": 3.0})
        out.append(s)
    return out


_TE_EVAL = {
    "yprr": {"value": 2.2, "confidence": 0.88},
    "contested_catch_rate": {"value": 58.0, "confidence": 0.86},
    "avg_depth_of_target": {"value": 9.5, "confidence": 0.84},
    "yac_per_att": {"value": 6.2, "confidence": 0.80},
    "tprr": {"value": 0.30, "confidence": 0.28},
}


def _rb_seasons(charted):
    out = []
    for (yr, gp, att, yds, tds, rec, ryds, rtds, dom) in (
            (2024, 12, 190, 1020, 10, 24, 205, 1, 0.28),
            (2025, 13, 225, 1310, 13, 31, 268, 2, 0.33)):
        s = {"season": yr, "games_played": gp, "team": "State U",
             "conference": "SEC", "rush_attempts": att,
             "rush_yards": yds, "rush_tds": tds, "receptions": rec,
             "receiving_yards": ryds, "receiving_tds": rtds,
             "targets": 38, "dominator_rating": dom,
             "market_share_yards": 0.19, "market_share_tds": 0.24,
             "team_pass_yards": 3300, "team_total_yards": 5800,
             "team_pass_tds": 26, "team_total_tds": 54,
             "yds_per_carry": round(yds / att, 2),
             "yds_per_reception": round(ryds / rec, 2)}
        if charted:
            s.update({"breakaway_percentage": 24.0,
                      "explosive_runs_10_plus": 18,
                      "avoided_tackles": 55, "elusive_rating": 82.0,
                      "yards_after_catch_per_reception": 8.9,
                      "yards_after_catch": 240})
        out.append(s)
    return out


_RB_EVAL = {
    "yac_per_att": {"value": 3.9, "confidence": 0.80},
    "explosive_run_rate": {"value": 0.24, "confidence": 0.78},
    "pff_rushing_grade": {"value": 88.0, "confidence": 0.82},
    "mtf_per_att": {"value": 0.21, "confidence": 0.72},
}


def _qb_seasons(charted):
    out = []
    for (yr, gp, att, comp, yds, tds, ints) in (
            (2024, 12, 390, 262, 3400, 28, 8),
            (2025, 13, 430, 296, 3950, 34, 9)):
        s = {"season": yr, "games_played": gp, "team": "State U",
             "conference": "SEC", "pass_attempts": att,
             "completions": comp, "pass_yards": yds,
             "pass_tds": tds, "interceptions": ints,
             "completion_pct": round(100.0 * comp / att, 1),
             "yds_per_attempt": round(yds / att, 2),
             "td_int_ratio": round(tds / ints, 2),
             "rush_attempts": 62, "rush_yards": 330, "rush_tds": 5,
             "dominator_rating": 0.0, "market_share_yards": 0.0,
             "team_pass_yards": 3600, "team_total_yards": 5700,
             "team_pass_tds": 32, "team_total_tds": 50}
        if charted:
            s.update({"big_time_throw_rate": 6.1,
                      "pressure_to_sack_rate": 18.0,
                      "adjusted_completion_rate": 74.0})
        out.append(s)
    return out


# nfl_passer_rating is box-score-derived and survives 3.17: it is
# in BOTH QB variants, so the guard also proves the surviving
# self-derived adjustment is untouched.
_QB_EVAL_BARE = {
    "nfl_passer_rating": {"value": 104.2, "confidence": 0.95},
}
_QB_EVAL_LOADED = dict(
    _QB_EVAL_BARE,
    pff_passing_grade={"value": 91.0, "confidence": 0.82},
)


def _score(p):
    return pm.score_prospect(copy.deepcopy(p), None, skip_sagarin=True)


class TestChartedInputsGradeIdentically:
    """The killer guard: charted inputs populated vs absent -
    the same player, the same grade, every leg."""

    def _assert_identical(self, bare, loaded):
        sb, sl = _score(bare), _score(loaded)
        assert sl == sb

    def test_wr(self):
        self._assert_identical(
            _prospect("Guard Wr", "WR", _wr_seasons(False)),
            _prospect("Guard Wr", "WR", _wr_seasons(True), _WR_EVAL))

    def test_te(self):
        self._assert_identical(
            _prospect("Guard Te", "TE", _te_seasons(False)),
            _prospect("Guard Te", "TE", _te_seasons(True), _TE_EVAL))

    def test_rb(self):
        self._assert_identical(
            _prospect("Guard Rb", "RB", _rb_seasons(False)),
            _prospect("Guard Rb", "RB", _rb_seasons(True), _RB_EVAL))

    def test_qb(self):
        self._assert_identical(
            _prospect("Guard Qb", "QB", _qb_seasons(False),
                      _QB_EVAL_BARE),
            _prospect("Guard Qb", "QB", _qb_seasons(True),
                      _QB_EVAL_LOADED))


class TestLegLevel:
    def test_wr_efficiency_is_yards_per_reception_alone(self):
        bare = pm.calc_efficiency_score(_wr_seasons(False), "WR")
        loaded = pm.calc_efficiency_score(
            _wr_seasons(True), "WR", eval_metrics=_WR_EVAL)
        assert loaded == bare

    def test_wr_production_ignores_charted(self):
        bare = pm.calc_production_score(
            _wr_seasons(False), "WR", skip_sagarin=True)
        loaded = pm.calc_production_score(
            _wr_seasons(True), "WR", eval_metrics=_WR_EVAL,
            skip_sagarin=True)
        assert loaded == bare

    def test_te_production_ignores_charted(self):
        bare = pm.calc_production_score(
            _te_seasons(False), "TE", skip_sagarin=True)
        loaded = pm.calc_production_score(
            _te_seasons(True), "TE", eval_metrics=_TE_EVAL,
            skip_sagarin=True)
        assert loaded == bare

    def test_rb_production_ignores_charted(self):
        bare = pm.calc_production_score(
            _rb_seasons(False), "RB", skip_sagarin=True)
        loaded = pm.calc_production_score(
            _rb_seasons(True), "RB", eval_metrics=_RB_EVAL,
            skip_sagarin=True)
        assert loaded == bare

    def test_translation_is_zero_with_contested_loaded(self):
        p = _prospect("Guard Wr", "WR", _wr_seasons(True))
        adj = pm.calc_translation_adjustment(
            p, "WR", None, 80.0, 70.0, 60.0)
        assert adj == 0.0


class TestSourcesStopped:
    """rookie_sources.py no longer produces the charted family."""

    REMOVED_DIRECT = {
        "alignment_slot_pct", "alignment_wide_pct",
        "alignment_inline_pct", "contested_catch_rate",
        "yac_per_att", "mtf_per_att", "explosive_run_rate",
        "pass_block_snaps", "avg_depth_of_target", "yprr",
        "pff_rushing_grade", "pff_passing_grade",
        "success_rate_vs_press", "success_rate_vs_man",
        "success_rate_vs_zone", "contested_catch_rate_rp",
        "tackle_break_rate", "route_target_rate",
    }

    def test_direct_map_has_no_charted_entries(self):
        dm = ProspectSeasonStatsSource.DIRECT_MAP
        assert self.REMOVED_DIRECT.isdisjoint(dm.keys())
        # The self-derived counting mapping survives.
        assert "snap_counts" in dm

    def test_direct_source_produces_nothing_charted(self):
        src = ProspectSeasonStatsSource()
        player = {"name": "Guard Wr", "position": "WR",
                  "draft_class_year": 2026,
                  "seasons": [{"season": 2025}]}
        season = dict(_wr_seasons(True)[-1])
        season.update({"slot_rate": 22.0, "wide_rate": 74.0,
                       "inline_rate": 4.0, "pass_block_rate": 0.1,
                       "explosive_runs_10_plus": 12,
                       "cfbd_rushing_ppa": 0.30,
                       "cfbd_passing_ppa": 0.30})
        specs = [RookieMetricSpec(n) for n in
                 sorted(self.REMOVED_DIRECT | {"snap_counts"})]
        out = src.fetch_player_season_metrics(player, season, specs)
        assert self.REMOVED_DIRECT.isdisjoint(out.keys())

    def test_derived_source_no_longer_manufactures_charted_metrics(self):
        src = DerivedRookieMetricsSource()
        player = {"name": "Guard Wr", "position": "WR",
                  "draft_class_year": 2026}
        season = dict(_wr_seasons(False)[-1])
        names = ["yprr", "tprr", "yac_per_att", "mtf_per_att",
                 "avg_depth_of_target"]
        specs = [RookieMetricSpec(n) for n in names]
        out = src.fetch_player_season_metrics(player, season, specs)
        assert out == {}
