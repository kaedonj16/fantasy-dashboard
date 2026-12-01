"""The carousel matchup line: spread / moneyline / total from one Lab sim.

The slide's win probability and its line come from a single Monte Carlo
run on the Lineup Lab's distribution model (player_distributions
profiles: empirical std / skew / dud risk around the projection mean).
These tests pin the line math (half-point rounding, fair moneyline
conversion, pick'em), the hide rule when a team has no usable projection
data, and the slide rendering (one slim line, favorite's full name, no
label, win bar driven by the sim).
"""
from __future__ import annotations

import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("numpy")


def _mod():
    from dashboard_services import matchups as mmod
    return mmod


def _stub_profiles(monkeypatch):
    """Deterministic Lab profiles: std ~35% of the mean, mild skew/dud."""
    import data_building.player_distributions as pd

    def fake_build(requests, season, week, ctx=None):
        out = {}
        for req in requests:
            mean = float(req.get("mean") or 0.0)
            out[str(req.get("player_id"))] = {
                "player_id": str(req.get("player_id")),
                "pos": req.get("pos") or "",
                "mean": mean,
                "std": 2.0 + 0.35 * mean,
                "skew_alpha": 2.0,
                "dud_risk": 0.05,
                "n_games": 8.0,
                "spike": None,
                "factors": {},
            }
        return out

    monkeypatch.setattr(pd, "build_profiles", fake_build)
    monkeypatch.setattr(pd, "correlation_pairs", lambda pids, season, ctx=None: {})


def _team(rid, name, starters):
    return {
        "roster_id": rid, "name": name, "avatar": "", "record": "3-2",
        "pts_total": 0.0, "proj_total": sum(p[2] for p in starters),
        "starters": [
            {"pid": pid, "name": pid, "pos": pos, "nfl": "KC", "pts": 0.0}
            for pid, pos, _ in starters
        ],
    }


_LEFT = [("qb_l", "QB", 25.0), ("rb_l", "RB", 15.0)]          # 40.0
_RIGHT = [("wr_r", "WR", 12.0), ("wr2_r", "WR", 18.6), ("te_r", "TE", 15.0)]  # 45.6


def _fixture():
    left = _team("1", "Team A", _LEFT)
    right = _team("2", "Team B", _RIGHT)
    proj = {pid: p for pid, _, p in _LEFT + _RIGHT}
    statuses = {pid: "not_started" for pid in proj}
    return left, right, proj, statuses


def test_round_to_half():
    m = _mod()
    assert m._round_to_half(31.24) == 31.0
    assert m._round_to_half(31.26) == 31.5
    assert m._round_to_half(-22.25) == -22.5
    assert m._round_to_half(0.1) == 0.0
    assert m._round_to_half(258.0) == 258.0


def test_american_odds_both_signs_and_pickem():
    m = _mod()
    assert m._american_odds(0.5) == -100
    assert m._american_odds(0.75) == -300
    assert m._american_odds(0.25) == 300
    # Clamped: a 99.9% favorite prices at the 0.99 cap, not infinity.
    assert m._american_odds(0.999) == -9900
    assert m._american_odds(0.001) == 9900


def test_sim_line_favors_higher_projected_team(monkeypatch):
    m = _mod()
    _stub_profiles(monkeypatch)
    left, right, proj, statuses = _fixture()
    line = m.simulate_matchup_line(
        left, right, statuses, proj, season=2026, week=6, seed=7)
    assert line is not None
    # Right projects 45.6 vs 40.0: right is the favorite, left win prob
    # sits below 50%, and the moneylines are a fair pair.
    assert line["win_prob"] < 0.5
    assert line["fav_side"] == "right"
    assert line["spread"] < 0
    assert line["fav_ml"] < 0 < line["dog_ml"]
    # Median total lands near the combined projection (85.6).
    assert abs(line["total"] - 85.6) <= 6.0
    # Spread and total are on the half point.
    assert (line["spread"] * 2) == int(line["spread"] * 2)
    assert (line["total"] * 2) == int(line["total"] * 2)


def test_sim_line_deterministic_for_same_inputs(monkeypatch):
    m = _mod()
    _stub_profiles(monkeypatch)
    left, right, proj, statuses = _fixture()
    a = m.simulate_matchup_line(
        left, right, statuses, proj, season=2026, week=6, seed=11)
    b = m.simulate_matchup_line(
        left, right, statuses, proj, season=2026, week=6, seed=11)
    assert a == b


def test_sim_line_pickem(monkeypatch):
    m = _mod()
    _stub_profiles(monkeypatch)
    left = _team("1", "Team A", _LEFT)
    right = _team("2", "Team B", _LEFT)
    proj = {pid: p for pid, _, p in _LEFT}
    statuses = {pid: "not_started" for pid in proj}
    line = m.simulate_matchup_line(
        left, right, statuses, proj, season=2026, week=6, seed=3)
    assert line is not None
    assert line["spread"] == 0.0
    assert abs(line["win_prob"] - 0.5) < 0.05
    html = m.render_matchup_line_html(line, left, right)
    assert "PK" in html


def test_sim_line_hidden_without_projection_data(monkeypatch):
    m = _mod()
    _stub_profiles(monkeypatch)
    left, right, _, statuses = _fixture()
    # No projections at all: neither team has anything to price.
    line = m.simulate_matchup_line(
        left, right, statuses, {}, season=2026, week=6, seed=5)
    assert line is None
    assert m.render_matchup_line_html(None, left, right) == ""


def test_line_html_format():
    m = _mod()
    left, right, _, _ = _fixture()
    line = {
        "win_prob": 0.85, "spread": -31.5, "total": 258.0,
        "fav_side": "left", "fav_ml": -556, "dog_ml": 556,
    }
    html = m.render_matchup_line_html(line, left, right)
    assert "<b class=\"m-line-fav\">Team A</b> <b>-31.5</b>" in html
    assert "ML <b>-556/+556</b>" in html
    assert "O/U <b>258.0</b>" in html
    assert "BR LINE" not in html
    assert "sim" not in html.lower()


def test_slide_renders_line_and_sim_win_bar(monkeypatch):
    m = _mod()
    _stub_profiles(monkeypatch)
    monkeypatch.setattr("dashboard_services.api.get_nfl_state", lambda: {})
    monkeypatch.setattr(m, "load_week_stats", lambda *a, **k: {})
    monkeypatch.setattr(m, "load_week_schedule", lambda *a, **k: [])
    monkeypatch.setattr(m, "load_teams_index", lambda: {})
    monkeypatch.setattr(m, "build_offense_rankings", lambda *a: {})
    monkeypatch.setattr(m, "get_nfl_scores_for_date", lambda *a: None)
    monkeypatch.setattr("utils.data_cache.load_week_projection", lambda *a, **k: {})

    left, right, proj, statuses = _fixture()
    html = m.render_matchup_slide(
        "2026", {"left": left, "right": right, "h2h": {}}, 6, 5,
        status_by_pid=statuses,
        projections={6: {"projections": proj}},
        players={}, teams={},
        team_game_lookup={},
    )
    # The win bar exists and favors the higher-projected team (the sim's
    # verdict, same as the analytic model's direction here).
    bar = re.search(
        r"Win probability: Team A (\d+) percent, Team B (\d+) percent", html)
    assert bar, "win probability bar missing"
    assert int(bar.group(2)) > 50
    # One slim line under the team names: favorite's full name, spread,
    # moneyline pair, total. No label, no sim points.
    line = re.search(r'<div class="m-line">(.*?)</div>', html, re.S)
    assert line, "matchup line missing from slide"
    inner = line.group(1)
    assert "Team B" in inner
    assert "ML <b>-" in inner and "/+" in inner
    assert "O/U <b>" in inner
    assert "BR LINE" not in inner
