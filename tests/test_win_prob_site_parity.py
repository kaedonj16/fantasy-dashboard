"""Win % parity: My Leagues cards + /api/matchup/league-scores must quote
the same win probability as the rest of the site for the same game.

The matchup slides, the League Scores list builder (build_league_scores_list)
and the dashboard hero all price a game with simulate_matchup_line (the
Lineup Lab sim) first, with margin_lookup, falling back to the analytic
compute_win_prob only when the sim returns no line. The two endpoints in
routes/user_pages_bp.py used to run the analytic model unconditionally
with no margin_lookup, so a My Leagues card could read e.g. 40% while
the matchup slide for the same game read 42% (the Dec 9 hero bug, one
surface over). Both endpoints now route through _site_win_prob_left.
The helper also forwards the live injury map to both models (resolving
it from the Sleeper feed when the caller passes none, as
build_league_scores_list does): it used to forward none, so these
surfaces priced a ruled-out starter's remaining projection that the
slide price for the same game excluded.
"""
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]


def _endpoint(name):
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    return source.split(f"def {name}")[1].split("\n@user_pages_bp.route")[0]


def test_portfolio_card_endpoint_uses_site_win_prob():
    endpoint = _endpoint("api_portfolio_matchup")
    assert "_site_win_prob_left" in endpoint
    assert "make_margin_lookup" in endpoint
    assert "_margin_lookup" in endpoint
    # Priced in the matchup's original left/right order, converted to
    # the viewer's side -- never priced you-first.
    assert "_pair_left, _pair_right" in endpoint
    assert "_viewer_is_left" in endpoint
    # No direct analytic-only pricing left in the endpoint.
    assert "compute_win_prob(" not in endpoint


def test_league_scores_endpoint_uses_site_win_prob():
    endpoint = _endpoint("api_matchup_league_scores")
    assert "_site_win_prob_left" in endpoint
    assert "make_margin_lookup" in endpoint
    assert "compute_win_prob(" not in endpoint


def test_helper_prices_sim_first_with_margin_lookup(monkeypatch):
    import dashboard_services.matchups as matchups
    import routes.user_pages_bp as bp

    calls = {}

    def fake_sim(left, right, status, proj, **kw):
        calls["sim"] = (left, right, kw)
        return {"win_prob": 0.63}

    def fake_analytic(left, right, status, proj, **kw):
        calls["analytic"] = (left, right, kw)
        return 0.5

    monkeypatch.setattr(matchups, "simulate_matchup_line", fake_sim)
    monkeypatch.setattr(matchups, "compute_win_prob", fake_analytic)

    left, right = {"roster_id": "1"}, {"roster_id": "2"}
    margin = object()
    injury = {"L0": "Out"}
    out = bp._site_win_prob_left(
        left, right, {}, {}, frac_lookup=None, margin_lookup=margin,
        season=2026, week=15, league_id="lg1", injury_by_pid=injury)
    assert out == 0.63
    # Original order preserved and both lookups forwarded to the sim.
    assert calls["sim"][0] is left and calls["sim"][1] is right
    assert calls["sim"][2]["margin_lookup"] is margin
    assert calls["sim"][2]["league_id"] == "lg1"
    # The injury map is forwarded too: the slides and the League
    # Scores list builder zero a ruled-out starter's remaining
    # projection, so this helper must price the same game the same way.
    assert calls["sim"][2]["injury_by_pid"] is injury
    assert "analytic" not in calls


def test_helper_falls_back_to_analytic_when_sim_has_no_line(monkeypatch):
    import dashboard_services.matchups as matchups
    import routes.user_pages_bp as bp

    monkeypatch.setattr(
        matchups, "simulate_matchup_line", lambda *a, **k: None)
    seen = {}

    def fake_analytic(left, right, status, proj, **kw):
        seen.update(kw)
        return 0.41

    monkeypatch.setattr(matchups, "compute_win_prob", fake_analytic)
    margin = object()
    injury = {"R1": "Out"}
    out = bp._site_win_prob_left(
        {"roster_id": "1"}, {"roster_id": "2"}, {}, {},
        margin_lookup=margin, season=2026, week=15, league_id="lg1",
        injury_by_pid=injury)
    assert out == 0.41
    # The fallback is the faithful analytic call: margin_lookup included
    # (the old endpoints omitted it, which alone skewed the number),
    # and the injury map reaches the analytic model as well.
    assert seen["margin_lookup"] is margin
    assert seen["injury_by_pid"] is injury


def test_helper_resolves_live_injury_map_when_omitted(monkeypatch):
    import dashboard_services.matchups as matchups
    import routes.user_pages_bp as bp

    resolved = {"L0": "Out"}
    monkeypatch.setattr(matchups, "_live_injury_map", lambda: resolved)
    seen = {}

    def fake_sim(left, right, status, proj, **kw):
        seen.update(kw)
        return {"win_prob": 0.57}

    monkeypatch.setattr(matchups, "simulate_matchup_line", fake_sim)
    out = bp._site_win_prob_left(
        {"roster_id": "1"}, {"roster_id": "2"}, {}, {},
        season=2026, week=15, league_id="lg1")
    assert out == 0.57
    # Same resolution build_league_scores_list performs when its
    # caller passes no map: the live feed map, forwarded to the model.
    assert seen["injury_by_pid"] is resolved


def test_helper_real_analytic_prices_midgame_out_like_slides():
    # End-to-end through the real analytic model (no season/week, so
    # the helper goes straight to compute_win_prob): a mid-game
    # ruled-out starter's remaining projection must move this
    # surface's price, as it does on the slides.
    import routes.user_pages_bp as bp

    def team(prefix):
        return {"starters": [
            {"pid": f"{prefix}{i}", "pos": pos, "nfl": "KC", "pts": 10.0}
            for i, pos in enumerate(["QB", "RB", "WR", "TE"])
        ]}

    proj = {f"{s}{i}": 20.0 for s in ("L", "R") for i in range(4)}
    statuses = {f"{s}{i}": "in_progress" for s in ("L", "R") for i in range(4)}
    frac = lambda p: 0.5  # noqa: E731
    base = bp._site_win_prob_left(
        team("L"), team("R"), statuses, proj, frac_lookup=frac,
        injury_by_pid={})
    out = bp._site_win_prob_left(
        team("L"), team("R"), statuses, proj, frac_lookup=frac,
        injury_by_pid={"L0": "Out"})
    assert base == pytest.approx(0.5, abs=0.02)
    assert out < base - 0.05


def test_helper_returns_none_when_neither_model_can_price(monkeypatch):
    import dashboard_services.matchups as matchups
    import routes.user_pages_bp as bp

    monkeypatch.setattr(
        matchups, "simulate_matchup_line", lambda *a, **k: None)

    def boom(*a, **k):
        raise ValueError("no data")

    monkeypatch.setattr(matchups, "compute_win_prob", boom)
    assert bp._site_win_prob_left(
        {"roster_id": "1"}, {"roster_id": "2"}, {}, {},
        season=2026, week=15, league_id="lg1") is None
