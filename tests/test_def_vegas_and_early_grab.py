"""Regression tests: DEF Vegas factor + Week-14 grab-a-week-early streamers.

Item 4 (bug): ``_vegas_mult`` / ``compute_start_score`` used to score a
DEF on its OWN team's implied total with the offensive direction (high
own total -> boost). A defense is helped by a LOW *opponent* implied
total, so DEF now uses ``opp_implied_total`` inverted, and its own total
is never used. Kickers keep the old direction (high own total = good).

Item 5: in the week before the playoffs (Week 14 for a Week-15 start),
``streaming_targets`` evaluates Week 15 instead and labels the rows as
early grabs.

On main, the DEF tests fail (DEF gets the offensive treatment / no
``opp_implied_total`` parameter) and the early-grab tests fail (Week 14
evaluates Week 14, no ``early_grab``/``target_week`` in the result).
"""
import sys
import types

import pytest

# utils.start_sit pulls bs4 via utils.nfl; the lint CI shard may not have
# it, so skip there instead of failing collection (repo convention).
pytest.importorskip("bs4")

from utils.start_sit_score import _vegas_mult, compute_start_score  # noqa: E402
from utils.streaming_targets import streaming_targets  # noqa: E402


# ── Item 4: _vegas_mult ──────────────────────────────────────────────────────

def test_def_vegas_uses_low_opponent_total_as_boost():
    # Opponent implied 17 (weak offense) -> DEF boost; 28 -> haircut.
    assert _vegas_mult(24.0, "DEF", opp_implied_total=17.0) == pytest.approx(1.04)
    assert _vegas_mult(24.0, "DEF", opp_implied_total=28.0) < 1.0
    assert _vegas_mult(24.0, "DEF", opp_implied_total=22.0) == pytest.approx(1.0)


def test_def_vegas_never_uses_own_total():
    # A huge own-team total must NOT boost (or move) a DEF without an
    # opponent total: neutral, not the old offensive boost.
    assert _vegas_mult(30.0, "DEF") == 1.0
    assert _vegas_mult(15.0, "DEF") == 1.0
    # And with an opponent total, the own total is irrelevant.
    assert (_vegas_mult(30.0, "DEF", opp_implied_total=17.0)
            == _vegas_mult(15.0, "DEF", opp_implied_total=17.0))


def test_kicker_vegas_unchanged_high_own_total_good():
    assert _vegas_mult(28.0, "K") > 1.0
    assert _vegas_mult(15.0, "K") < 1.0
    # A kicker is not affected by an opponent-total argument.
    assert _vegas_mult(28.0, "K", opp_implied_total=17.0) == _vegas_mult(28.0, "K")


def test_offense_vegas_unchanged():
    assert _vegas_mult(28.0, "WR") > 1.0
    assert _vegas_mult(15.0, "QB") < 1.0


def test_compute_start_score_def_uses_opponent_total():
    _, good, _ = compute_start_score(
        10.0, position="DEF", implied_total=28.0, opp_implied_total=17.0)
    _, bad, _ = compute_start_score(
        10.0, position="DEF", implied_total=17.0, opp_implied_total=28.0)
    assert good["vegas"] > 1.0
    assert bad["vegas"] < 1.0
    # Own total alone: neutral Vegas for a DEF (the old code boosted the
    # 28.0 case to ~1.04 and haircut the 17.0 case).
    _, own_only, _ = compute_start_score(
        10.0, position="DEF", implied_total=28.0)
    assert own_only["vegas"] == 1.0


def test_compute_start_score_kicker_still_uses_own_total():
    _, factors, _ = compute_start_score(
        10.0, position="K", implied_total=28.0, opp_implied_total=17.0)
    assert factors["vegas"] > 1.0


# ── Item 5: grab-a-week-early ────────────────────────────────────────────────

SCHED_W14 = [{"home": "KC", "away": "BUF", "gameDate": "20261213"}]
SCHED_W15 = [{"home": "MIA", "away": "NE", "gameDate": "20261220"}]
IMPLIED_W14 = {"KC": 28.0, "BUF": 24.0}
IMPLIED_W15 = {"MIA": 17.0, "NE": 19.0}

PLAYERS = {
    "k_mia": {"pos": "K", "team": "MIA", "name": "MIA Kicker"},
    "k_kc": {"pos": "K", "team": "KC", "name": "KC Kicker"},
}
RPOS = ["QB", "RB", "WR", "TE", "K", "DEF", "BN"]


def _ctx(**over):
    ctx = {"current_week": 14, "roster_positions": list(RPOS),
           "rosters": [], "players_index": dict(PLAYERS)}
    ctx.update(over)
    return ctx


@pytest.fixture
def sched_by_week(monkeypatch):
    seen_weeks = []

    def _sched(season, week):
        seen_weeks.append(week)
        return list(SCHED_W15 if week == 15 else SCHED_W14)

    def _conds(season, week, games):
        imp = IMPLIED_W15 if week == 15 else IMPLIED_W14
        return {t: {"implied_total": v} for t, v in imp.items()}

    cache_stub = types.ModuleType("utils.data_cache")
    cache_stub.load_week_sched = _sched
    conds_stub = types.ModuleType("utils.start_sit")
    conds_stub.build_week_conditions = _conds
    monkeypatch.setitem(sys.modules, "utils.data_cache", cache_stub)
    monkeypatch.setitem(sys.modules, "utils.start_sit", conds_stub)
    import utils.data_cache as dc
    import utils.start_sit as ss
    monkeypatch.setattr(dc, "load_week_sched", _sched)
    monkeypatch.setattr(ss, "build_week_conditions", _conds)
    return seen_weeks


def test_week14_evaluates_week15_and_labels_early_grab(sched_by_week):
    res = streaming_targets(_ctx(current_week=14), 2026)
    assert res["early_grab"] is True
    assert res["target_week"] == 15
    assert sched_by_week == [15]
    # Week-15 matchup: NE faces MIA (17) is the top defense; KC/BUF (the
    # Week-14 game) never appear.
    assert [r["player_id"] for r in res["defense"]] == ["NE", "MIA"]
    assert all(r["target_week"] == 15 and r["early_grab"] for r in res["defense"])
    assert [r["player_id"] for r in res["kicker"]] == ["k_mia"]


def test_week13_still_evaluates_current_week(sched_by_week):
    res = streaming_targets(_ctx(current_week=13), 2026)
    assert res["early_grab"] is False
    assert res["target_week"] == 13
    assert sched_by_week == [13]


def test_early_grab_respects_league_playoff_start(sched_by_week):
    # A league whose playoffs start Week 16 grabs early in Week 15, not 14.
    res14 = streaming_targets(_ctx(current_week=14, playoff_week_start=16), 2026)
    assert res14["early_grab"] is False and res14["target_week"] == 14
    res15 = streaming_targets(_ctx(current_week=15, playoff_week_start=16), 2026)
    assert res15["early_grab"] is True and res15["target_week"] == 16
