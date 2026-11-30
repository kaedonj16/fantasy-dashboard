"""Tests for the market layer (market_blend.py) and the gate's market
test helpers (gate.fit_market_weight / noisy_picks / board_sigma)."""

import numpy as np
import pytest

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
    def test_off_by_default_leaves_grades(self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        s = _scores()
        m = MB.apply_market(s, _prospects(), 2027, load_market=_market)
        assert m["matched"] == 1 and m["blended"] == 0
        assert s[0]["prospect_score"] == 90.0
        assert s[0]["market_pick"] == pytest.approx(4.0)
        assert s[0]["projected_draft_capital_score"] == 100.0
        assert "market_pick" not in s[1]

    def test_zero_weights_never_blend_even_when_enabled(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "1")
        monkeypatch.setitem(MB.MARKET_WEIGHTS, "WR", 0.0)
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
        # No market read: talent grade stands.
        assert s[1]["prospect_score"] == 70.0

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


def test_shipped_318_weights():
    # Gate fit at sigma 0.70 (see market_blend.MARKET_WEIGHTS).
    assert MB.MARKET_WEIGHTS == {"QB": 0.55, "RB": 0.20, "WR": 0.30,
                                 "TE": 0.25}


def test_render_turns_the_blend_on_where_it_grades():
    src = open("render.yaml").read()
    assert src.count("key: PROSPECT_MARKET_BLEND") == 2


def test_latest_market_filters_stale_snapshots():
    import inspect
    from data_building.rookie_pipeline import draft_board_snapshots as B
    assert "CURRENT_DATE - %s::int" in inspect.getsource(B.latest_market)
    assert B.MAX_SNAPSHOT_AGE_DAYS == 21
