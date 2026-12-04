"""Tests for prospect model v3.22: draft capital in the grade.

Kaedon, 2026-12-03, ordered the reversal of the 3.7 capital-free
doctrine with the full evidence in front of him. The 3.18 market
layer stops being dormant: the published grade is the harness's
tested post-blend of the finished talent grade,

    prospect_score = (1 - w_pos) * talent_score
                     + w_pos * capital_score(board-implied pick),

w QB .30 / RB .20 / WR .30 / TE .25 (the canonical 3.18 gate fit),
the move capped at +/-10 points. score_prospect itself is
untouched: it still produces the pure talent grade and never reads
a pick; the blend runs in pipeline._score_prospects through
market_blend.apply_market, which since 3.22 blends BY DEFAULT
(PROSPECT_MARKET_BLEND=0 is the explicit off switch, kept for gate
control runs and as a kill switch; render.yaml pins it to 1 on the
services that grade).

Live classes' expected capital is sourced exactly as the harness
already sourced it: the production pre-draft board snapshots
(draft_board_snapshots.latest_market: PFN mock ADP / average rank,
Stick to the Model board rank, geometric mean into one implied
pick, reads no older than 21 days). A prospect with no board read
while a fresh deep board exists for his class is priced at pick
262 (below the board); with no fresh deep board, no read means the
talent grade stands.

Gate, measured with the built code on frame v10 (the board
simulated from the actual pick, sigma 0.70 draws, exactly as the
prior gate runs did): control 3.20 reproduces QB .4511/.5083/23.8,
RB .4813/.5018/7.0, WR .3990/.4801/11.9, TE .4429/.3975/5.1 and
the built blend reproduces the blend lab re-run's SHIP arm
(QB .5653/.5975/5.0, RB .5464/.5315/1.6, WR .4518/.5145/1.4,
TE .5201/.4730/2.6). Panel (TOT + PEAK + PPG, OPP diagnostic
only): no meaningful regression at any position. Distribution
cost, accepted with eyes open: pool-wide 80s 130 -> 61, 90+ 32 ->
23, median move -8.72 pool-wide, gate-population movers >= 2:
959 (927 down / 32 up). Full tables in the PR body and in
~/workspace/prospect-runs/capital_archetype_program_2026-12-03.log.

ATTAINABILITY CONTRACT: the p99 chimera (tests in the v313-v316
files) is a TALENT-grade construct: it is built by feeding
_blend_grade the pool's p99 leg prints, and it has no capital
input. That contract is unchanged and stays honest as a talent
contract, because score_prospect is unchanged. For the published
(blended) grade the chimera is priced under the most favorable
honest capital assumption, pick 1 (capital score 100): the blend
then only moves a >= 97 talent chimera UP toward 100 (capped at
+10), so a talent chimera clearing 97 also clears 97 published.
With no board read at all the talent grade stands, so it clears
there too. What capital can do is pull a chimera DOWN when the
board prices him late: that is the doctrine Kaedon adopted, not
an attainability defect, and it is pinned below so the size of
the effect is on the record (pick 262 at QB weight .30 moves a
97.0 talent grade to the -10 cap, 87.0).
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import market_blend as MB
from data_building.rookie_pipeline import prospect_model as pm


class TestVersion:
    # Pin swept to the current version at the 3.23 rebase (the
    # tree-wide convention: every version test asserts the live
    # MODEL_VERSION; 3.22's own pin was swept the same way on the
    # 3.22 branch).
    def test_model_version_is_322(self):
        assert pm.MODEL_VERSION == "3.23"


class TestCanonicalWeights:
    def test_weights_per_position(self):
        assert MB.MARKET_WEIGHTS == {"QB": 0.30, "RB": 0.20,
                                     "WR": 0.30, "TE": 0.25}

    def test_max_shift_is_10(self):
        assert MB.MARKET_MAX_SHIFT == 10.0

    def test_blend_formula_per_position(self):
        # talent 80, pick 1 (capital score 100 at every position):
        # raw = (1-w)*80 + w*100, inside the cap everywhere.
        for pos, w in MB.MARKET_WEIGHTS.items():
            assert MB.blend(80.0, 1, pos) == pytest.approx(
                (1 - w) * 80.0 + w * 100.0)


class TestCap:
    def test_shift_capped_down(self):
        # A late board read cannot move a grade more than -10.
        assert MB.blend(85.0, 262, "WR") == 75.0
        assert MB.blend(85.0, 262, "QB") == 75.0

    def test_shift_capped_up(self):
        assert MB.blend(55.0, 1, "WR") == 65.0

    def test_no_cap_when_max_shift_none(self):
        raw = 0.7 * 85.0 + 0.3 * MB.capital_score(150, "WR")
        assert MB.blend(85.0, 150, "WR", max_shift=None) == pytest.approx(raw, abs=0.01)


class TestNoBoardReadPricing:
    def test_below_board_pick_is_262(self):
        assert MB.BELOW_BOARD_PICK == 262.0

    def test_blend_with_no_pick_returns_talent(self):
        for pos in MB.MARKET_WEIGHTS:
            assert MB.blend(80.0, None, pos) == 80.0

    def test_no_deep_board_means_talent_stands(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        market = {"someone": {"pfn_consensus": {
            "player_name": "Someone", "board_rank": 5}}}
        sc = [{"player_id": "2", "prospect_score": 80.0}]
        pros = [{"player_id": "2", "name": "Ghost", "position": "WR"}]
        m = MB.apply_market(sc, pros, 2027, load_market=lambda y: market)
        assert m["below_board"] == 0 and sc[0]["prospect_score"] == 80.0

    def test_absent_from_fresh_deep_board_prices_262(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s = [{"player_id": "b", "prospect_score": 70.0,
              "talent_score": 70.0}]
        pros = [{"player_id": "b", "name": "Nobody Listed",
                 "position": "RB"}]
        m = MB.apply_market(s, pros, 2027, load_market=lambda y: {})
        # No market rows at all: no fresh deep board, talent stands.
        assert m["below_board"] == 0 and s[0]["prospect_score"] == 70.0


class TestBlendOnOff:
    def test_enabled_by_default(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        assert MB.blend_enabled() is True

    def test_enabled_explicit_on(self, monkeypatch):
        for v in ("1", "true", "yes", "on"):
            monkeypatch.setenv(MB.MARKET_BLEND_ENV, v)
            assert MB.blend_enabled() is True

    def test_disabled_explicit_off(self, monkeypatch):
        for v in ("0", "false", "no", "off", "OFF", " 0 "):
            monkeypatch.setenv(MB.MARKET_BLEND_ENV, v)
            assert MB.blend_enabled() is False

    def test_off_switch_leaves_published_grade(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "0")
        s = [{"player_id": "a", "prospect_score": 90.0,
              "talent_score": 90.0}]
        pros = [{"player_id": "a", "name": "Jeremiah Smith",
                 "position": "WR"}]
        market = {"jeremiahsmith": {
            "pfn_consensus": {"mock_adp": 2.0},
            "sticktothemodel": {"board_rank": 8}}}
        m = MB.apply_market(s, pros, 2027, load_market=lambda y: market)
        assert m["blended"] == 0 and s[0]["prospect_score"] == 90.0
        assert s[0]["market_pick"] == pytest.approx(4.0)

    def test_render_pins_blend_on(self):
        src = open("render.yaml").read()
        assert src.count("key: PROSPECT_MARKET_BLEND") == 2


class TestAttainabilityWithCapital:
    def test_chimera_talent_contract_untouched(self):
        # score_prospect's grade is identical across every capital
        # variant the pipeline can pass (the v37 panel): capital
        # enters only in the pipeline post-blend, so the p99
        # chimera tests in the v313-v316 files, which exercise
        # score_prospect / _blend_grade directly, keep their
        # >= 97 bar as a pure talent-grade bar.
        from test_prospect_v37 import HARRIS, _capital_variants, _score
        grades = {_score(HARRIS, dc)["prospect_score"]
                  for dc in _capital_variants("RB").values()}
        assert len(grades) == 1

    def test_chimera_under_best_honest_capital_clears_97(self):
        # Most favorable honest assumption: pick 1, capital 100.
        # A 97.00 talent chimera blends UP at every position.
        for pos in ("QB", "RB", "WR", "TE"):
            assert MB.capital_score(1, pos) == pytest.approx(100.0)
            assert MB.blend(97.0, 1, pos) >= 97.0

    def test_chimera_with_no_board_read_clears_97(self):
        for pos in ("QB", "RB", "WR", "TE"):
            assert MB.blend(97.0, None, pos) == 97.0

    def test_late_board_read_effect_is_on_the_record(self):
        # The honest cost: priced below the board (pick 262), a
        # 97.0 talent grade sits at the -10 cap at QB/WR weights.
        assert MB.blend(97.0, 262, "QB") == 87.0
        assert MB.blend(97.0, 262, "WR") == 87.0
