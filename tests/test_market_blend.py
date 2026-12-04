"""Tests for the market layer (market_blend.py) and the gate's market
test helpers (gate.fit_market_weight / noisy_picks / board_sigma)."""

import pytest

# The CI lint job installs no scientific stack (only requests /
# beautifulsoup4 / flask), so numpy must be import-or-skipped before
# importing it or the module under test -- otherwise collection raises
# ModuleNotFoundError (a hard error) instead of skipping. Same convention
# as tests/test_playoff_strength_blend.py.
pytest.importorskip("numpy")

import numpy as np  # noqa: E402

from data_building.rookie_pipeline import gate as G
from data_building.rookie_pipeline import market_blend as MB


def _prospects():
    return [{"player_id": "a", "name": "Jeremiah Smith", "position": "WR"},
            {"player_id": "b", "name": "Nobody Listed", "position": "RB"}]


def _scores():
    return [{"player_id": "a", "prospect_score": 90.0, "talent_score": 90.0},
            {"player_id": "b", "prospect_score": 70.0, "talent_score": 70.0}]


def _market(_year):
    return {"jeremiahsmith": {
        "pfn_consensus": {"mock_adp": 2.0, "avg_rank": 1.0, "board_rank": 1},
        "sticktothemodel": {"mock_adp": None, "avg_rank": None,
                            "board_rank": 8}}}


class TestMarketPick:
    def test_geometric_mean_of_sources(self):
        mp = MB.market_pick(_market(2027)["jeremiahsmith"])
        assert mp["pick"] == pytest.approx(4.0)  # sqrt(2 * 8)
        assert mp["sources"] == {"pfn_consensus": 2.0, "sticktothemodel": 8.0}

    def test_no_sources(self):
        assert MB.market_pick({}) is None


class TestApplyMarket:
    def test_on_by_default_blends(self, monkeypatch):
        # 3.22: the blend is the shipped grade; no env var needed.
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027, load_market=_market)
        assert m["enabled"] is True and m["matched"] == 1
        assert m["blended"] == 2
        assert s[0]["market_pick"] == pytest.approx(4.0)
        assert s[0]["projected_draft_capital_score"] == 100.0
        # WR weight .30 toward a pick-4 capital score of 100.
        assert s[0]["prospect_score"] == pytest.approx(0.7 * 90 + 0.3 * 100)
        assert s[0]["talent_score"] == 90.0
        # Absent from a fresh deep board: priced below the board.
        assert s[1]["market_pick"] == MB.BELOW_BOARD_PICK
        assert m["below_board"] == 1

    def test_explicit_off_leaves_grades(self, monkeypatch):
        for off in ("0", "false", "no", "off"):
            monkeypatch.setenv(MB.MARKET_BLEND_ENV, off)
            s = _scores()
            m = MB.apply_market(s, _prospects(), 2027, load_market=_market)
            assert m["enabled"] is False and m["blended"] == 0
            assert s[0]["prospect_score"] == 90.0
            # Market fields still attach for display when off.
            assert s[0]["market_pick"] == pytest.approx(4.0)

    def test_zero_weights_never_blend_even_when_enabled(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "1")
        for pos in ("QB", "RB", "WR", "TE"):
            monkeypatch.setitem(MB.MARKET_WEIGHTS, pos, 0.0)
        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027, load_market=_market)
        assert m["blended"] == 0 and s[0]["prospect_score"] == 90.0

    def test_enabled_with_weight_blends(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "1")
        monkeypatch.setitem(MB.MARKET_WEIGHTS, "WR", 0.25)
        s = _scores()
        MB.apply_market(s, _prospects(), 2027, load_market=_market)
        assert s[0]["prospect_score"] == pytest.approx(0.75 * 90 + 0.25 * 100)
        assert s[0]["talent_score"] == 90.0
        assert s[0]["capital_delta"] == pytest.approx(2.5)
        # RB weight is .20 but not on the deep board: pulled down, capped.
        assert s[1]["prospect_score"] == pytest.approx(
            max(60.0, 0.8 * 70 + 0.2 * MB.capital_score(262, "RB")))

    def test_db_failure_is_soft(self):
        def boom(_):
            raise RuntimeError("no table")
        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027, load_market=boom)
        assert "no table" in m["error"] and s[0]["prospect_score"] == 90.0


def _cap(p, pos):
    return MB.capital_score(p, pos)


class TestGateMarket:
    def test_noise_zero_is_identity_and_deterministic(self):
        p = [1, 50, 200]
        assert list(G.noisy_picks(p, 0.0, 3)) == [1, 50, 200]
        a, b = G.noisy_picks(p, 0.7, 1), G.noisy_picks(p, 0.7, 1)
        assert np.array_equal(a, b)

    def test_fit_finds_weight_when_pick_carries_signal(self):
        rng = np.random.default_rng(0)
        pick = rng.integers(1, 250, 600).astype(float)
        cap = np.array([_cap(p, "WR") for p in pick])
        y = cap + 30 * rng.normal(size=600)
        grade = 60 + 0.3 * (y - y.mean()) / y.std() * 10 + 8 * rng.normal(size=600)
        w, _ = G.fit_market_weight(grade, pick, y, "WR", 0.0, _cap)
        assert w > 0.2

    def test_fit_stays_at_zero_when_pick_is_noise(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=600)
        grade = y + 0.5 * rng.normal(size=600)
        pick = rng.integers(1, 250, 600).astype(float)
        w, _ = G.fit_market_weight(grade, pick, y, "WR", 0.0, _cap)
        assert w <= 0.1

    def test_board_sigma_recovers_noise(self):
        rng = np.random.default_rng(2)
        actual = rng.integers(1, 250, 5000).astype(float)
        board = actual * np.exp(0.5 * rng.normal(size=5000))
        assert G.board_sigma(board, actual) == pytest.approx(0.5, abs=0.03)


def test_shipped_weights_are_the_canonical_set():
    # Gate fit at sigma 0.70 (see market_blend.MARKET_WEIGHTS).
    assert MB.MARKET_WEIGHTS == {"QB": 0.30, "RB": 0.20, "WR": 0.30,
                                 "TE": 0.25}
    assert MB.MARKET_MAX_SHIFT == 10.0


def test_render_enables_the_blend_where_it_grades():
    # 3.22 (Kaedon, 2026-12-03): the blend is the shipped grade;
    # render.yaml pins it on for the web service and the daily cron.
    src = open("render.yaml").read()
    assert src.count("key: PROSPECT_MARKET_BLEND") == 2


def test_latest_market_filters_stale_snapshots():
    import inspect
    from data_building.rookie_pipeline import draft_board_snapshots as B
    assert "CURRENT_DATE - %s::int" in inspect.getsource(B.latest_market)
    assert B.MAX_SNAPSHOT_AGE_DAYS == 21


class TestFixes:
    def test_shift_is_capped_both_ways(self):
        assert MB.blend(85, 150, "WR") == 75.0          # was 63.49 uncapped
        assert MB.blend(85, 150, "QB") == 75.0          # was 44.28
        assert MB.blend(55, 1, "WR") == 65.0            # upward capped too
        assert MB.blend(85, 150, "WR", max_shift=None) == pytest.approx(63.49)

    def test_absent_never_beats_ranked_low(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "1")
        market = {"lowguy": {"sticktothemodel": {
            "player_name": "Low Guy", "school": "X", "position": "WR",
            "board_rank": 600}}}
        pros = [{"player_id": "1", "name": "Low Guy", "position": "WR",
                 "school": "X"},
                {"player_id": "2", "name": "Ghost Guy", "position": "WR",
                 "school": "Y"}]
        sc = [{"player_id": "1", "prospect_score": 80.0},
              {"player_id": "2", "prospect_score": 80.0}]
        m = MB.apply_market(sc, pros, 2027, load_market=lambda y: market)
        assert sc[1]["prospect_score"] <= sc[0]["prospect_score"]
        assert m["unmatched_high"] == ["Ghost Guy (WR, Y) 80.0"]

    def test_no_deep_board_means_no_below_board_penalty(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "1")
        market = {"someone": {"pfn_consensus": {"board_rank": 5,
                                                "player_name": "Someone"}}}
        sc = [{"player_id": "2", "prospect_score": 80.0}]
        pros = [{"player_id": "2", "name": "Ghost", "position": "WR"}]
        m = MB.apply_market(sc, pros, 2027, load_market=lambda y: market)
        assert sc[0]["prospect_score"] == 80.0 and m["below_board"] == 0

    def test_loose_match_last_name_school_position(self):
        market = {"chrisbell": {"sticktothemodel": {
            "player_name": "Chris Bell", "school": "Louisville",
            "position": "WR", "board_rank": 40}}}
        idx = MB._MarketIndex(market)
        hit = idx.lookup({"name": "Christopher Bell Jr.",
                          "school": "Louisville", "position": "WR"})
        assert hit["sticktothemodel"]["board_rank"] == 40
        assert idx.lookup({"name": "Chris Bell", "school": "Ohio State",
                           "position": "WR"}) == market["chrisbell"]
        assert idx.lookup({"name": "Christopher Bell", "school": "Ohio State",
                           "position": "WR"}) == {}

    def test_loose_match_refuses_ambiguity(self):
        market = {
            "ajones": {"s": {"player_name": "A Jones", "school": "Texas",
                             "position": "WR", "board_rank": 1}},
            "bjones": {"s": {"player_name": "B Jones", "school": "Texas",
                             "position": "WR", "board_rank": 2}}}
        idx = MB._MarketIndex(market)
        assert idx.lookup({"name": "C Jones", "school": "Texas",
                           "position": "WR"}) == {}

    def test_gate_blend_uses_the_same_cap(self):
        g = np.array([85.0])
        out = G.blend_scores(g, [150], "WR", 0.30, MB.capital_score,
                             MB.MARKET_MAX_SHIFT)
        assert out[0] == pytest.approx(MB.blend(85, 150, "WR"))
