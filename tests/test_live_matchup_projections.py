"""Live matchup projections: a player's projection updates as their game plays.

Before kickoff a starter shows the pregame projection. Once their game is in
progress the matchup page shows a *live projected finish* -- the pregame
projection moved by a shrunk share of the to-date surplus over pregame pace
-- instead of a frozen pregame number. These contracts guard that behaviour
and the shared helpers (game_fraction_remaining / live_projected_final) it
is built on.
"""
from __future__ import annotations

import pytest


def _matchups():
    pytest.importorskip("flask")
    pytest.importorskip("requests")
    from dashboard_services import matchups as mmod
    return mmod


def test_game_fraction_remaining_by_state():
    m = _matchups()
    f = m.game_fraction_remaining
    # Scheduled -> whole game ahead; final -> none left.
    assert f({"gameStatusCode": "0"}) == 1.0
    assert f({"gameStatusCode": "2"}) == 0.0
    # Start of Q1 (15:00 on the clock) is effectively the full game.
    assert f({"gameStatusCode": "1", "lineScore": {"period": "1"}, "gameClock": "15:00"}) == pytest.approx(1.0)
    # End of the first half (Q2, 0:00) -> exactly half of regulation remains.
    assert f({"gameStatusCode": "1", "lineScore": {"period": "2"}, "gameClock": "0:00"}) == pytest.approx(0.5)
    # Mid third quarter.
    assert f({"gameStatusCode": "1", "lineScore": {"period": "3"}, "gameClock": "7:30"}) == pytest.approx(0.375)
    # Late fourth quarter -> almost over.
    assert f({"gameStatusCode": "1", "lineScore": {"period": "4"}, "gameClock": "2:00"}) == pytest.approx(2.0 / 60.0)
    # Overtime: regulation spent, treat as essentially over.
    assert f({"gameStatusCode": "1", "lineScore": {"period": "OT"}, "gameClock": "8:00"}) == pytest.approx(0.02)
    # ESPN-style "Q2" period label parses the same as "2".
    assert f({"gameStatusCode": "1", "lineScore": {"period": "Q2"}, "gameClock": "0:00"}) == pytest.approx(0.5)


def test_game_fraction_remaining_unknown_returns_none():
    m = _matchups()
    f = m.game_fraction_remaining
    # No game, or a live game with no readable quarter -> undeterminable.
    assert f(None) is None
    assert f({"gameStatusCode": "1"}) is None
    assert f({}) is None


def test_live_projected_final_anchored_without_position():
    m = _matchups()
    half = {"gameStatusCode": "1", "lineScore": {"period": "2"}, "gameClock": "0:00"}
    # The anchored model ignores position: at halftime a 4.0 start on a
    # 16.0 pregame is a -4.0 surplus, believed at 0.5 ** 0.65, so the
    # finish regresses toward the pregame number instead of the old
    # banked-plus-clock 12.0.
    assert m.live_projected_final(4.0, 16.0, half) == pytest.approx(13.45, abs=0.01)
    late = {"gameStatusCode": "1", "lineScore": {"period": "4"}, "gameClock": "7:30"}
    # 18.0 banked late on a 16.0 pregame: surplus +4.0 over pregame pace,
    # believed at 0.875 ** 0.65 by then.
    assert m.live_projected_final(18.0, 16.0, late) == pytest.approx(19.67, abs=0.01)
    # Unknown progress falls back to the pregame projection (prior behaviour).
    assert m.live_projected_final(4.0, 16.0, None, pos="QB") == pytest.approx(16.0)


def test_surplus_shrink_reacts_to_over_and_under_performance():
    m = _matchups()
    # At halftime the finish is the pregame number plus the believed share
    # of the to-date surplus. An on-pace player lands right on their
    # projection...
    assert m.live_final_from_frac(8.0, 16.0, 0.5, "QB") == pytest.approx(16.0)
    # ...a cold start is marked down below the pregame number...
    cold = m.live_final_from_frac(4.0, 16.0, 0.5, "QB")
    assert 4.0 < cold < 16.0
    # ...and a hot start is marked up above it.
    hot = m.live_final_from_frac(12.0, 16.0, 0.5, "QB")
    assert hot > 16.0
    # The old banked-plus-clock model sat at a flat 12.0 for the cold case
    # (4 banked + half the pregame rate); anchoring regresses toward the
    # pregame total, so the shrink model is strictly less pessimistic
    # there, and position no longer changes the answer.
    assert cold > 12.0
    assert cold == pytest.approx(m.live_final_from_frac(4.0, 16.0, 0.5, ""))


def test_surplus_shrink_is_damped_early_and_position_blind():
    m = _matchups()
    # One early score barely moves the number: at ~5% elapsed the belief
    # factor is ~0.14, so a first-drive TD on a 12.0 pregame lifts the
    # finish by under a point instead of the old banked-plus-clock 18.4.
    early = m.live_final_from_frac(7.0, 12.0, 0.95, "WR")
    assert early == pytest.approx(12.91, abs=0.01)
    # Kicker / defense scoring is lumpy, which is what the shrink is for:
    # they take the same anchored model, no pace extrapolation anywhere.
    assert m.live_final_from_frac(3.0, 8.0, 0.5, "K") == pytest.approx(7.36, abs=0.01)
    assert m.live_final_from_frac(6.0, 7.0, 0.5, "DEF") == pytest.approx(8.59, abs=0.01)
    # An unreadable fraction returns the pregame projection unchanged.
    assert m.live_final_from_frac(4.0, 16.0, None, "QB") == pytest.approx(16.0)


def test_surplus_shrink_week14_regression_case():
    """Kaedon's Week 14 Blackedraw case (2026-12-13): Riley's four live
    BUF/GB starters in Q2 (13:17 left) projected 79.1 combined under the
    old banked-plus-pace model vs 63.3 on Sleeper; his team showed 174.5
    vs Sleeper's 158.7 while the other side matched to the decimal. The
    anchored model puts the four at ~65 and the team at ~160.5."""
    m = _matchups()
    r = 43.28 / 60.0  # Q2, 13:17 on the clock
    cases = [(11.3, 17.12), (3.3, 16.45), (8.8, 10.60), (10.9, 12.91)]
    total = sum(m.live_final_from_frac(a, p, r, "RB") for a, p in cases)
    assert total == pytest.approx(65.1, abs=0.5)
    # Three of the four had already scored a TD: a banked TD must not be
    # re-projected. Cook (11.3 banked incl. a TD, 17.12 pregame) finishes
    # under 21, not at the old model's 25.0.
    assert m.live_final_from_frac(11.3, 17.12, r, "RB") < 21.0
    # The finish never drops below the banked actual.
    assert m.live_final_from_frac(40.0, 16.0, 0.5, "RB") >= 40.0


def test_team_live_totals_projects_in_progress_finish_with_frac_lookup():
    m = _matchups()
    team = {"starters": [{"pid": "a", "nfl": "KC", "pts": 4.0, "pos": "QB"}]}
    proj = {"a": 16.0}
    tgl = {"KC": {"gameStatusCode": "1", "lineScore": {"period": "2"}, "gameClock": "0:00"}}
    frac = m.make_frac_lookup(tgl)

    actual, live = m.team_live_totals(team, {"a": m.STATUS_IN_PROGRESS}, proj, frac_lookup=frac)
    assert actual == pytest.approx(4.0)
    # Live projected finish (surplus-shrunk for a QB, cold start at
    # halftime), not frozen at the 4.0 already scored and below the flat
    # pregame 16.0.
    assert live == pytest.approx(13.45, abs=0.01)

    # Without the lookup, the old behaviour holds: in-progress freezes at actual.
    _, live_frozen = m.team_live_totals(team, {"a": m.STATUS_IN_PROGRESS}, proj)
    assert live_frozen == pytest.approx(4.0)


def test_team_live_totals_not_started_uses_pregame_projection():
    m = _matchups()
    team = {"starters": [{"pid": "a", "nfl": "KC", "pts": 0.0, "pos": "QB"}]}
    proj = {"a": 16.0}
    tgl = {"KC": {"gameStatusCode": "0"}}
    frac = m.make_frac_lookup(tgl)
    _, live = m.team_live_totals(team, {"a": m.STATUS_NOT_STARTED}, proj, frac_lookup=frac)
    assert live == pytest.approx(16.0)


def test_win_prob_uses_live_remaining_projection():
    m = _matchups()
    # Left QB is crushing their projection at halftime; right QB is on pace.
    left = {"starters": [{"pid": "l", "nfl": "KC", "pts": 20.0, "pos": "QB"}]}
    right = {"starters": [{"pid": "r", "nfl": "SF", "pts": 8.0, "pos": "QB"}]}
    proj = {"l": 18.0, "r": 18.0}
    status = {"l": m.STATUS_IN_PROGRESS, "r": m.STATUS_IN_PROGRESS}
    tgl = {
        "KC": {"gameStatusCode": "1", "lineScore": {"period": "2"}, "gameClock": "0:00"},
        "SF": {"gameStatusCode": "1", "lineScore": {"period": "2"}, "gameClock": "0:00"},
    }
    frac = m.make_frac_lookup(tgl)

    live_p = m.compute_win_prob(left, right, status, proj, frac_lookup=frac)
    # Live model: left projects ~25 (shrunk surplus), right ~17 -> left favoured.
    assert live_p > 0.5

    # The frozen model banks both at their current points (20 vs 8) with no
    # pending variance, so it snaps to a near-certain result. The live model,
    # carrying remaining projection as variance, should be less extreme.
    frozen_p = m.compute_win_prob(left, right, status, proj)
    assert live_p < frozen_p


def test_win_prob_statless_in_progress_starter_banks_zero_keeps_projection():
    """Fleaflicker's boxscore omits a points entry entirely for a starter
    who has not recorded a stat yet (Sleeper emits an explicit 0.0). That
    starter banks 0 -- exactly like an explicit 0.0 -- and his projection
    still counts toward the remaining slice, instead of voiding the whole
    matchup's win probability (the portfolio card then showed no win bar).
    """
    m = _matchups()
    status = {"l": m.STATUS_IN_PROGRESS, "r": m.STATUS_FINAL}
    proj = {"l": 14.0, "r": 18.0}
    tgl = {"GB": {"gameStatusCode": "1", "lineScore": {"period": "1"}, "gameClock": "7:30"}}
    frac = m.make_frac_lookup(tgl)
    right = {"starters": [{"pid": "r", "nfl": "DAL", "pts": 10.0, "pos": "WR"}]}

    def _left(pts):
        return {"starters": [{"pid": "l", "nfl": "GB", "pts": pts, "pos": "WR"}]}

    p_missing = m.compute_win_prob(_left(None), right, status, proj, frac_lookup=frac)
    p_zero = m.compute_win_prob(_left(0.0), right, status, proj, frac_lookup=frac)
    assert p_missing is not None
    assert p_missing == pytest.approx(p_zero)
    # Half the game left of a 14.0 projection against 10 banked: a real,
    # contested probability, not a snap verdict from the 0 banked alone.
    assert 0.05 < p_missing < 0.95


def test_win_prob_statless_final_starter_counts_as_zero():
    """A starter who finishes with no recorded stat (true zero / DNP) keeps
    pts=None in a Fleaflicker-shaped feed forever; he must count as the 0 he
    scored, not void the result."""
    m = _matchups()
    status = {"l": m.STATUS_FINAL, "r": m.STATUS_FINAL}
    proj = {"l": 20.0, "r": 18.0}
    right = {"starters": [{"pid": "r", "nfl": "DAL", "pts": 10.0, "pos": "WR"}]}

    def _left(pts):
        return {"starters": [{"pid": "l", "nfl": "GB", "pts": pts, "pos": "WR"}]}

    p_missing = m.compute_win_prob(_left(None), right, status, proj)
    p_zero = m.compute_win_prob(_left(0.0), right, status, proj)
    assert p_missing is not None
    assert p_missing == pytest.approx(p_zero)
    assert p_missing == 0.0  # 0 banked vs 10 banked, nothing left to play


def test_win_prob_floors_team_variance_to_realistic_cv():
    """A full pregame lineup's spread must reflect team-level dispersion
    (CV ~0.20, fit 2026-09-29 from 2023-2025 cached game logs), not the tight
    independent per-player sum that ran the win bar to 1%/99%. Summing nine
    independent starter variances dilutes the team total by ~1/sqrt(9); the
    floor restores a realistic coefficient of variation."""
    from math import erf, sqrt

    m = _matchups()
    # Nine even starters per side; left projects 165, right 126 (a 39-pt margin).
    left = {"starters": [{"pid": f"l{i}", "pts": 0.0, "pos": "WR"} for i in range(9)]}
    right = {"starters": [{"pid": f"r{i}", "pts": 0.0, "pos": "WR"} for i in range(9)]}
    proj = {f"l{i}": 165.0 / 9 for i in range(9)}
    proj.update({f"r{i}": 126.0 / 9 for i in range(9)})
    status = {pid: m.STATUS_NOT_STARTED for pid in proj}

    p = m.compute_win_prob(left, right, status, proj)

    # Analytic value with the CV floor active on both sides (it dominates the
    # independent sum for a full lineup).
    cv = 0.20
    var = (cv * 165.0) ** 2 + (cv * 126.0) ** 2
    z = (165.0 - 126.0) / (sqrt(var) * sqrt(2))
    expected = 0.5 * (1 + erf(z))
    assert p == pytest.approx(expected, abs=1e-6)
    # Well short of the old near-certain read (~92% before the floor).
    assert p < 0.85


def _render_live_slide(monkeypatch, *, status, actual, proj, game):
    m = _matchups()
    monkeypatch.setattr("dashboard_services.api.get_nfl_state", lambda: {})
    monkeypatch.setattr(m, "load_week_stats", lambda *a, **k: {})
    monkeypatch.setattr(m, "load_week_schedule", lambda *a, **k: [])
    monkeypatch.setattr(m, "load_teams_index", lambda: {})
    monkeypatch.setattr(m, "build_offense_rankings", lambda *a: {})
    monkeypatch.setattr(m, "get_nfl_scores_for_date", lambda *a: None)
    monkeypatch.setattr("utils.data_cache.load_week_projection", lambda *a, **k: {})

    matchup = {
        "left": {
            "roster_id": "1", "name": "Team A", "avatar": "", "record": "1-0",
            "pts_total": actual, "proj_total": proj,
            "starters": [{"pid": "p1", "name": "Patrick Mahomes", "pos": "QB", "pts": actual, "nfl": "KC"}],
        },
        "right": {
            "roster_id": "2", "name": "Team B", "avatar": "", "record": "0-1",
            "pts_total": 0.0, "proj_total": 0.0, "starters": [],
        },
        "h2h": {},
    }
    return m.render_matchup_slide(
        "2025", matchup, w=3, proj_week=2,
        status_by_pid={"p1": status},
        projections={3: {"projections": {"p1": proj}}},
        players={}, teams={},
        team_game_lookup={"KC": game} if game else {},
    )


def test_slide_shows_live_projected_finish_for_in_progress_player(monkeypatch):
    m = _matchups()
    half = {"gameStatusCode": "1", "lineScore": {"period": "2"}, "gameClock": "0:00"}
    # QB, actual 4.0 at halftime on a 16.0 pregame -> surplus-shrunk finish 13.5.
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_IN_PROGRESS, actual=4.0, proj=16.0, game=half,
    )
    # The live projected finish is rendered; the frozen pregame 16.0 is not the
    # projection shown for the in-progress starter.
    assert "13.5" in html
    assert ">16.0<" not in html


def test_slide_keeps_pregame_projection_before_kickoff(monkeypatch):
    m = _matchups()
    scheduled = {"gameStatusCode": "0"}
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_NOT_STARTED, actual=0.0, proj=16.0, game=scheduled,
    )
    # Not started -> the pregame projection is shown as-is.
    assert "16.0" in html



def test_slide_promotes_not_started_when_live_lookup_says_in_progress(monkeypatch):
    """Regression (2026-11-22, Warren): status_by_pid is built from the
    on-disk week schedule, whose kickoff epoch for PIT @ PHI stayed in the
    future while the game was in Q2, so the row rendered the 15.8-style
    PROJ long after kickoff. The slide's live scoreboard lookup -- the same
    feed that paints the Q2 clock and drive bar -- says the game is in
    progress, and that verdict must promote the row to live scoring."""
    m = _matchups()
    # Live code with a kickoff epoch still hours away: the exact shape that
    # used to read "pre" everywhere the epoch was consulted.
    live_wrong_epoch = {
        "gameStatusCode": "1", "lineScore": {"period": "2"}, "gameClock": "0:00",
        "gameTime_epoch": 4102444800,  # 2100-01-01: unmistakably future
    }
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_NOT_STARTED, actual=4.0, proj=16.0,
        game=live_wrong_epoch,
    )
    # Promoted: banked 4.0 with the surplus-shrunk live finish (13.5 at
    # halftime on a 16.0 pregame), not the proj-only pregame rendering.
    assert "13.5" in html
    assert ">16.0<" not in html
    assert "mb-preproj-label" not in html


def test_slide_does_not_promote_when_live_lookup_is_pregame(monkeypatch):
    m = _matchups()
    scheduled = {"gameStatusCode": "0", "gameTime_epoch": 4102444800}
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_NOT_STARTED, actual=0.0, proj=16.0,
        game=scheduled,
    )
    # A pregame live verdict never promotes: pregame projection as-is.
    assert "16.0" in html
    assert "mb-preproj-label" in html


def _future_kickoff_game():
    """Live-scoreboard shape for a game that has not kicked off yet:
    scheduled code with a kickoff epoch still ahead of run time."""
    import time

    return {
        "gameStatusCode": "0",
        "gameStatus": "Scheduled",
        "gameTime_epoch": str(time.time() + 2 * 3600),
    }


def test_slide_demotes_stale_final_when_live_lookup_says_pregame(monkeypatch):
    """Regression (2026-11-29, Judkins/Jeanty): the frozen on-disk schedule
    had LV @ CLE at 1:00 PM, the game moved to 8:20 PM, and the stale epoch
    window flipped both backs to FINAL hours before kickoff -- their rows
    rendered a final 0.0 with no projection while the kickoff line on the
    same row read 8:20 PM. The live scoreboard verdict (scheduled, kickoff
    epoch in the future, no banked points) must demote the row back to
    not-started so it shows its projection."""
    m = _matchups()
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_FINAL, actual=0.0, proj=16.0,
        game=_future_kickoff_game(),
    )
    assert "mb-preproj-label" in html
    assert "mb-preproj m-proj-only'>16.0<" in html


def test_slide_demotes_stale_in_progress_when_live_lookup_says_pregame(monkeypatch):
    m = _matchups()
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_IN_PROGRESS, actual=0.0, proj=16.0,
        game=_future_kickoff_game(),
    )
    assert "mb-preproj-label" in html
    assert "16.0" in html


def test_slide_does_not_demote_final_with_banked_points(monkeypatch):
    """A player who actually scored keeps his final line even if a lagging
    live row still reads scheduled: banked points are proof the game played."""
    m = _matchups()
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_FINAL, actual=12.0, proj=16.0,
        game=_future_kickoff_game(),
    )
    assert "mb-preproj-label" not in html
    assert ">12.0<" in html


def test_slide_does_not_demote_final_without_future_kickoff_epoch(monkeypatch):
    """A scheduled code alone is not demotion evidence: with no parseable
    future kickoff epoch on the live row, the final status stands."""
    m = _matchups()
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_FINAL, actual=0.0, proj=16.0,
        game={"gameStatusCode": "0", "gameStatus": "Scheduled"},
    )
    assert "mb-preproj-label" not in html


def test_slide_does_not_demote_when_live_lookup_says_final(monkeypatch):
    m = _matchups()
    html = _render_live_slide(
        monkeypatch, status=m.STATUS_FINAL, actual=0.0, proj=16.0,
        game={"gameStatusCode": "2", "gameStatus": "Final"},
    )
    assert "mb-preproj-label" not in html
