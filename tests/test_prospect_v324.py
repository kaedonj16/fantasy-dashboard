"""Tests for prospect model v3.24: realized draft capital.

Kaedon, 2026-12-04: "You should actually add it for the
retroactive grading." The 3.22 blend priced EXPECTED capital
(pre-draft board snapshots) and lived only in the live pipeline
path, so the historical build's stored grades carried no capital
at all - and a finished class with no snapshots (2026) got none
either, its actual #1 overall pick included (Mendoza's stored
3.23 grade was the pure talent grade).

3.24 keeps the blend's exact form (canonical weights QB .30 /
RB .20 / WR .30 / TE .25, +/-10 cap, the same pick curve) and
changes only the capital input for a class whose draft is
complete: the player's ACTUAL pick, applied by
market_blend.apply_realized_market. It runs in the historical
build (scripts/build_reference_population.py prices every class
it grades from the draft-class record) and in the live pipeline
once the consensus map carries actual picks (the draft-complete
overlay in build_consensus_from_db_entries is the only writer of
is_actual_pick entries; the realized blend supersedes the board
read there). A scored player absent from the pick record was not
drafted and prices at pick 262, the live design's no-read rule.
Pre-draft classes keep board-expected capital; score_prospect
still never reads a pick; PROSPECT_MARKET_BLEND=0 disables BOTH
capital forms.

Gate (Phase-1 lab on stored 3.23 grades, yardstick panel
TOT/PEAK/PPG, OPP diagnostic only): every cell improves on both
correlations (TOT P +.054 to +.130, S +.032 to +.099) and Poor
improves or is flat in all 12 cells. Circularity on the record:
corr(capital_score, TOT) Spearman .58-.63 vs corr(capital_score,
OPP) -.11 to +.37 - at RB/WR/TE essentially all of the pick's
outcome signal is the opportunity channel, the same tradeoff
accepted for expected capital in 3.22. Distribution cost on the
archive population: 80+ 151 -> 87, 94+ 6 -> 10; blind-spot
census 118 -> 167. Lab:
~/workspace/prospect-runs/realized_capital_2026-12-04.log.

The spot-check pins below are the lab's exact values on stored
3.23 grades (talent -> blended), so the built path is pinned to
the gated numbers, not to a re-derivation.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import market_blend as MB
from data_building.rookie_pipeline import prospect_model as pm

_spec = importlib.util.spec_from_file_location(
    "build_reference_population",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "build_reference_population.py"))
refpop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refpop)


class TestVersion:
    def test_model_version_is_324(self):
        assert pm.MODEL_VERSION == "3.25"


def _one(player_id, name, pos, talent):
    prospects = [{"player_id": player_id, "name": name, "position": pos}]
    scores = [{"player_id": player_id, "prospect_score": talent}]
    return scores, prospects


class TestApplyRealizedMarket:
    def test_pick_one_prices_like_pick_one(self, monkeypatch):
        # Mendoza's lab values (live-board basis): the #1 overall
        # pick's capital score is 100 at QB weight .30.
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s, p = _one("mendoza", "Fernando Mendoza", "QB", 77.54)
        m = MB.apply_realized_market(s, p, {"mendoza": 1})
        assert m["matched"] == 1 and m["blended"] == 1
        assert m["below_board"] == 0
        assert s[0]["prospect_score"] == pytest.approx(84.28)
        assert s[0]["talent_score"] == 77.54
        assert s[0]["market_pick"] == 1.0
        assert s[0]["market_sources"] == {"actual": 1.0}
        assert s[0]["projected_draft_capital_score"] == 100.0
        assert s[0]["capital_delta"] == pytest.approx(6.74)

    def test_lab_spot_checks_exact(self, monkeypatch):
        # The Phase-1 lab's named values on stored 3.23 grades.
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        cases = [
            # (name, pos, talent, pick, expected blended)
            ("Joe Burrow", "QB", 85.11, 1, 89.58),
            ("Alvin Kamara", "RB", 74.48, 67, 70.70),
            ("George Kittle", "TE", 64.33, 146, 54.33),   # -10 cap
            ("Tyreek Hill", "WR", 39.46, 165, 30.88),
            ("Austin Ekeler", "RB", 56.37, None, 46.37),  # UDFA, cap
        ]
        for name, pos, talent, pick, expected in cases:
            pid = name.lower().replace(" ", "_")
            s, p = _one(pid, name, pos, talent)
            pick_map = {} if pick is None else {pid: pick}
            MB.apply_realized_market(s, p, pick_map)
            assert s[0]["prospect_score"] == pytest.approx(expected), name

    def test_absent_and_none_and_explicit_262_all_price_at_262(
            self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        results = []
        for pick_map in ({}, {"x": None}, {"x": 262}):
            s, p = _one("x", "Late Rounder", "WR", 80.0)
            m = MB.apply_realized_market(s, p, pick_map)
            results.append(s[0]["prospect_score"])
            assert s[0]["market_pick"] == MB.BELOW_BOARD_PICK
        assert results[0] == results[1] == results[2]
        # ...but the recorded source differs: an explicit 262 in
        # the record is a drafted-at-262 read, absence is not.
        s, p = _one("x", "Late Rounder", "WR", 80.0)
        MB.apply_realized_market(s, p, {"x": 262})
        assert s[0]["market_sources"] == {"actual": 262.0}
        s, p = _one("x", "Late Rounder", "WR", 80.0)
        m = MB.apply_realized_market(s, p, {})
        assert s[0]["market_sources"] == {"below_board": 262.0}
        assert m["below_board"] == 1 and m["matched"] == 0

    def test_kill_switch_disables_realized_too(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "0")
        s, p = _one("mendoza", "Fernando Mendoza", "QB", 77.54)
        m = MB.apply_realized_market(s, p, {"mendoza": 1})
        assert m["enabled"] is False and m["blended"] == 0
        assert s[0]["prospect_score"] == 77.54  # talent stands
        # Fields are still attached for display, as on the board path.
        assert s[0]["talent_score"] == 77.54
        assert s[0]["market_pick"] == 1.0
        assert "capital_delta" not in s[0]

    def test_supersedes_a_board_blend_without_double_blending(
            self, monkeypatch):
        # A row the board path already blended carries talent_score;
        # the realized blend must recompute from talent, not from
        # the board-blended prospect_score.
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        prospects = [{"player_id": "w", "name": "Wide Out",
                      "position": "WR"}]
        scores = [{"player_id": "w", "prospect_score": 93.0,
                   "talent_score": 90.0}]
        MB.apply_realized_market(scores, prospects, {"w": 200})
        assert scores[0]["prospect_score"] == MB.blend(90.0, 200, "WR")
        assert scores[0]["prospect_score"] != MB.blend(93.0, 200, "WR")

    def test_non_skill_position_untouched(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s, p = _one("cb", "Corner Back", "CB", 88.0)
        m = MB.apply_realized_market(s, p, {"cb": 5})
        assert s[0]["prospect_score"] == 88.0
        assert "market_pick" not in s[0]
        assert m["blended"] == 0 and m["matched"] == 0


class TestBuilderPickMap:
    def test_keys_match_prospect_player_ids(self):
        draft_class = [
            {"gsis_id": "00-1", "name": "Drafted One", "draft_pick": 15},
            {"gsis_id": "", "name": "Slug Pick", "draft_pick": 200},
            {"gsis_id": "00-3", "name": "Undrafted Three",
             "draft_pick": None},
        ]
        pick_map = refpop._realized_pick_map(draft_class)
        assert pick_map == {"00-1": 15, "slug-pick": 200}


class TestLivePipelineWiring:
    """pipeline._score_prospects: realized capital fires only when
    the consensus map carries actual picks (draft complete)."""

    def _smith(self):
        import test_prospect_v32 as fx
        return copy.deepcopy(fx.SMITH)

    def test_actual_pick_consensus_prices_realized(self, monkeypatch):
        monkeypatch.setenv("PROSPECT_MODEL", "v3")
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        from data_building.rookie_pipeline import pipeline
        consensus = {"T_smith": {
            "projected_pick": 2, "is_actual_pick": True,
            "projected_draft_capital_score": 100.0}}
        scores = pipeline._score_prospects(
            [self._smith()], consensus, draft_year=2026)
        row = scores[0]
        assert row["market_sources"] == {"actual": 2.0}
        assert row["market_pick"] == 2.0
        assert row["prospect_score"] == MB.blend(
            row["talent_score"], 2, "WR")

    def test_pre_draft_consensus_leaves_the_board_path_alone(
            self, monkeypatch):
        monkeypatch.setenv("PROSPECT_MODEL", "v3")
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        from data_building.rookie_pipeline import pipeline
        consensus = {"T_smith": {
            "projected_pick": 2, "is_actual_pick": False,
            "projected_draft_capital_score": 100.0}}
        scores = pipeline._score_prospects(
            [self._smith()], consensus, draft_year=2026)
        row = scores[0]
        assert (row.get("market_sources") or {}).get("actual") is None


class TestTalentContractUnchanged:
    def test_score_prospect_never_reads_a_pick(self):
        # The attainability/chimera contract binds the talent grade:
        # score_prospect's signature and behavior are untouched by
        # the capital layers (3.22/3.24 are post-blends).
        import inspect
        from data_building.rookie_pipeline import prospect_model
        params = inspect.signature(
            prospect_model.score_prospect).parameters
        assert not any("pick" in name for name in params)
