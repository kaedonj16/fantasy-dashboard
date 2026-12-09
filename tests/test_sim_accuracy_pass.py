"""Accuracy pass 2b: injury-status-aware hazards, known-out (IR)
exclusion, opponent correlation in the draw layer, and the dashboard
hero quoting the same win probability as the matchup card.

- A starter's current Questionable / Doubtful designation raises his
  in-sim injury hazard, decaying over the remaining weeks; an IR / PUP
  / NFI designation removes him from the lineup and the baseline in
  every remaining week; a current Out designation is a week-specific
  absence for the first remaining week.
- Opponents' drawn totals share a game-environment factor, so their
  scores co-move (corr ~ _GAME_ENV_CORR) while each team's own mean
  and std are preserved; non-opponents stay independent.
- The signed-in hero's "X% to win" comes from simulate_matchup_line —
  the same model as the matchup slides' win bar — not the analytic
  compute_win_prob it used before (40% hero vs 42% card, same game).
"""
from __future__ import annotations

import pytest

pytest.importorskip("numpy")

import numpy as np  # noqa: E402

import data_building.simulate_playoff_odds as spo  # noqa: E402
from data_building.simulate_playoff_odds import (  # noqa: E402
    _lineup_with_replacements,
    _status_hazard_mult,
    _team_week_profile,
)

SLOTS = ["QB", "RB", "WR", "TE"]
POS = {
    "qb1": "QB", "rb1": "RB",
    "wr_star": "WR", "wr_bench": "WR",
    "te_star": "TE", "te_bench": "TE",
}
ROSTER = list(POS)
REFERENCE = {
    "qb1": {"ppg": 20.0, "pos": "QB"},
    "rb1": {"ppg": 15.0, "pos": "RB"},
    "wr_star": {"ppg": 18.0, "pos": "WR"},
    "wr_bench": {"ppg": 8.0, "pos": "WR"},
    "te_star": {"ppg": 16.0, "pos": "TE"},
    "te_bench": {"ppg": 5.0, "pos": "TE"},
}
NORMAL_TOTAL = 69.0
PROJ_W = 5.0 / 18.0
ACT_W = 1.0 - PROJ_W


def test_status_hazard_mult_decays():
    assert _status_hazard_mult("QUESTIONABLE", 0) == pytest.approx(2.0)
    assert _status_hazard_mult("QUESTIONABLE", 1) == pytest.approx(1.5)
    assert _status_hazard_mult("QUESTIONABLE", 2) == pytest.approx(1.25)
    assert _status_hazard_mult("DOUBTFUL", 0) == pytest.approx(3.0)
    assert _status_hazard_mult("ACTIVE", 0) == pytest.approx(1.0)
    assert _status_hazard_mult("", 0) == pytest.approx(1.0)


def test_hazard_mult_applies_to_the_designated_starter():
    _, starters, _ = _lineup_with_replacements(ROSTER, REFERENCE, POS, SLOTS)
    qb_idx = [pid for _, _, pid in starters].index("qb1")
    base = _team_week_profile(
        ROSTER, REFERENCE, POS, SLOTS, NORMAL_TOTAL, 20.0, PROJ_W)
    boosted = _team_week_profile(
        ROSTER, REFERENCE, POS, SLOTS, NORMAL_TOTAL, 20.0, PROJ_W,
        hazard_mult_by_pid={"qb1": 2.0})
    assert boosted["haz"][qb_idx] == pytest.approx(base["haz"][qb_idx] * 2.0)
    others = [i for i in range(len(starters)) if i != qb_idx]
    for i in others:
        assert boosted["haz"][i] == pytest.approx(base["haz"][i])


def test_known_out_player_removed_from_lineup_and_baseline():
    """IR: te_star is not a starter (te_bench is), and he is not
    restored into any normal-week baseline either — the mean is the
    plain blend of the lineup that remains."""
    profile = _team_week_profile(
        ROSTER, REFERENCE, POS, SLOTS, NORMAL_TOTAL, 20.0, PROJ_W,
        known_out_pids={"te_star"})
    remaining = [p for p in ROSTER if p != "te_star"]
    total, starters, _ = _lineup_with_replacements(
        remaining, REFERENCE, POS, SLOTS)
    assert "te_star" not in {pid for _, _, pid in starters}
    assert profile["mean"] == pytest.approx(
        PROJ_W * total + ACT_W * NORMAL_TOTAL, abs=0.01)


def _flat_profile(mean=110.0, std=25.0):
    return {"mean": mean, "std": std,
            "lost": np.array([], dtype=np.float32),
            "haz": np.array([], dtype=np.float32)}


def test_opponents_scores_correlated_others_independent():
    teams = [{"roster_id": r, "avg": 110.0, "std": 25.0} for r in (1, 2, 3, 4)]
    profiles = {14: {r: _flat_profile() for r in (1, 2, 3, 4)}}
    matchups = {14: [(1, 2), (3, 4)]}
    score_map, _, _ = spo._simulate_week_scores(
        teams, matchups, profiles, 6000, seed=42)
    s = {r: score_map[14][r] for r in (1, 2, 3, 4)}
    corr_opp = float(np.corrcoef(s[1], s[2])[0, 1])
    corr_cross = float(np.corrcoef(s[1], s[3])[0, 1])
    assert corr_opp > 0.08            # shared game factor (~0.15)
    assert abs(corr_cross) < 0.05     # different game: independent
    # Marginals preserved: each team's mean/std stay its own.
    for r in (1, 2, 3, 4):
        assert float(s[r].mean()) == pytest.approx(110.0, abs=2.0)
        assert float(s[r].std()) == pytest.approx(25.0, abs=2.0)


def test_game_factor_is_symmetric_for_the_pair():
    g1 = spo._game_factor(7, 14, 3, 9, 128)
    g2 = spo._game_factor(7, 14, 9, 3, 128)
    assert np.array_equal(g1, g2)


def test_hero_win_prob_uses_the_slide_model():
    """Source pin: the dashboard hero must price its win% with
    simulate_matchup_line (the slides' model), falling back to
    compute_win_prob only when the sim returns None."""
    import pathlib
    src = pathlib.Path(spo.__file__).with_name("simulate_playoff_odds.py")
    page = src.parents[1] / "dashboard_services" / "pages" / "dashboard_page.py"
    text = page.read_text()
    hero = text[text.index("Win probability for the viewer's matchup"):]
    hero = hero[:hero.index("except Exception")]
    assert "simulate_matchup_line" in hero
    assert hero.index("simulate_matchup_line") < hero.index("compute_win_prob")


def test_hero_win_prob_comes_from_the_slide():
    """Even after the hero moved to the Lab sim it still drifted from
    the card (32% vs 37%): the hero's own sim call used raw statuses
    and differently-built frac/margin lookups. Now the slide reports
    the exact probability its win bar renders through win_prob_out,
    the dashboard passes that dict in, and the hero reads it BEFORE
    any recompute of its own."""
    import pathlib
    root = pathlib.Path(spo.__file__).resolve().parents[1]
    dash = (root / "dashboard_services" / "pages" / "dashboard_page.py").read_text()
    matchups = (root / "dashboard_services" / "matchups.py").read_text()
    assert "win_prob_out: Optional[dict] = None" in matchups
    assert 'win_prob_out["left_win_prob"] = float(l_prob)' in matchups
    assert "win_prob_out=_dash_win_prob" in dash
    hero = dash[dash.index("Win probability for the viewer's matchup"):]
    hero = hero[:hero.index("except Exception")]
    assert hero.index('_dash_win_prob.get("left_win_prob")') < hero.index(
        "simulate_matchup_line")


def test_injury_status_map_never_blocks_on_a_slow_feed(monkeypatch):
    """The players feed is ~38MB; a sim build must not sit blocked on
    it. With the feed hanging, the map gives up after the bounded wait
    and returns {} (the build runs on position-average hazards)."""
    import time as _time

    import dashboard_services.api as api
    spo._INJURY_STATUS_CACHE["ts"] = 0.0
    spo._INJURY_STATUS_CACHE["map"] = {}
    monkeypatch.setattr(spo, "_INJURY_FEED_WAIT_SEC", 0.2)

    def _slow_players():
        _time.sleep(5)
        return {}

    monkeypatch.setattr(api, "get_nfl_players", _slow_players)
    start = _time.time()
    assert spo._injury_status_map() == {}
    assert _time.time() - start < 2.0
