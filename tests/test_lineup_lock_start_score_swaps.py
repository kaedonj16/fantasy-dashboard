"""Lineup-lock bench-upgrade pushes rank on the blended start score.

Kaedon 2026-12-17: the lineup push notifications' bench upgrades ran on
raw projections only (``projection_upgrades`` over
``build_projections_by_week``), so a push could tell an owner to sit the
player Start/Sit would start. This is the same divergence Next Steps
(2026-12-05) and the portfolio board (2026-12-16) already fixed.

The lock push now mirrors those surfaces: the solver runs on
``start_score_pool_scores`` under the league's own scoring settings,
overlaid on the projection map; the score path floors at a 0.5 gain
(scores compress projection gaps, and under 0.5 is a coin flip), the
projection fallback keeps its 2.0 bar, unscored players keep their
projection, and copy quotes the gain in start score only when both sides
of the swap carry a pool score.
"""
from __future__ import annotations

import sys
import time
import types

import pytest

pytest.importorskip("flask")

import dashboard_services.api as api_mod
import dashboard_services.db as dbmod
import dashboard_services.platform_api as plat_mod
import utils.push_notifications as pn

HOUR = 3600


class _FakeResult:
    def __init__(self, query=""):
        self._query = query

    def fetchall(self):
        if "FROM push_subscriptions" in self._query:
            return [{
                "endpoint": "https://push.example/ep1",
                "p256dh": "k", "auth": "a", "prefs": None,
                "owner_id": "o1", "account_key": "",
            }]
        return []

    def fetchone(self):
        return None


class _FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        return _FakeResult(query)

    def commit(self):
        pass


def _run_lock_send(monkeypatch, *, players, rosters, proj_map, pool=None,
                   scoring_settings=None):
    """Drive _lineup_lock_send with fakes; return captured push bodies.

    ``pool`` is the dict the fake ``start_score_pool_scores`` returns;
    None leaves the fake app module without that function at all, which
    is the fail-open path (pool build unavailable -> projections).
    """
    captured = []

    monkeypatch.setattr(dbmod, "get_conn", lambda *a, **k: _FakeConn())
    monkeypatch.setattr(pn, "_app_state_get", lambda conn, key: None)
    monkeypatch.setattr(pn, "_app_state_set", lambda conn, key, val: None)
    monkeypatch.setattr(pn, "_get_subscribed_leagues",
                        lambda: [("L1", "sleeper")])
    monkeypatch.setattr(pn, "_league_display_name",
                        lambda *a: "League of Greatness")
    monkeypatch.setattr(
        pn, "_send_with_digest",
        lambda rows, title, body, url="/", tag="update", **kw:
            captured.append(body) or 1,
    )
    monkeypatch.setattr(api_mod, "get_nfl_players", lambda: players)
    monkeypatch.setattr(plat_mod, "get_rosters", lambda *a: rosters)
    monkeypatch.setattr(plat_mod, "get_league", lambda *a: {
        "roster_positions": ["RB", "RB"],
        "scoring_settings": scoring_settings or {"rec": 1.0},
    })

    fake_app = types.ModuleType("app")
    fake_app.build_projections_by_week = (
        lambda season, week, *a: {int(week): {"projections": proj_map}}
    )
    if pool is not None:
        fake_app.start_score_pool_scores = (
            lambda season, week, ss=None: pool
        )
    monkeypatch.setitem(sys.modules, "app", fake_app)

    now = time.time()
    game = {"home": "GB", "away": "CHI",
            "gameTime_epoch": str(int(now + HOUR))}
    pn._lineup_lock_send(
        [game], 2026, 9,
        dedupe_key="lineup_lock_day", dedupe_value="2026-9-x",
        tag="lineup-lock-2026-9-x",
        kickoff_line="Monday night players lock in about an hour.",
        soon_line="Monday night players lock soon.",
        log_label="mon",
        week_games=[game],
    )
    return captured


def _players():
    return {
        "projstar": {"full_name": "Proj Star", "team": "GB",
                     "injury_status": "", "position": "RB"},
        "anchor": {"full_name": "Anchor Back", "team": "GB",
                   "injury_status": "", "position": "RB"},
        "scorestar": {"full_name": "Score Star", "team": "GB",
                      "injury_status": "", "position": "RB"},
    }


def _rosters():
    return [{
        "owner_id": "o1", "roster_id": 1,
        "starters": ["projstar", "anchor"],
        "players": ["projstar", "anchor", "scorestar"],
    }]


# Projections say start Proj Star (11.5) over Score Star (9.7); the
# blended start score says the opposite (10.9 vs 11.4).
_PROJ = {"projstar": 11.5, "anchor": 15.0, "scorestar": 9.7}


def _pool(scorestar_score):
    return {
        "kind": "score",
        "by_pid": {
            "projstar": 10.9, "anchor": 14.0,
            "scorestar": scorestar_score,
        },
        "by_pos": {},
    }


def test_score_driven_swap_pushes_despite_projection_order(monkeypatch):
    captured = _run_lock_send(
        monkeypatch, players=_players(), rosters=_rosters(),
        proj_map=_PROJ, pool=_pool(11.4),
    )
    assert len(captured) == 1
    assert "Sit Proj Star for Score Star (+0.5 start score)" in captured[0]
    assert "proj)" not in captured[0]


def test_score_gain_under_half_point_is_a_coin_flip_no_push(monkeypatch):
    captured = _run_lock_send(
        monkeypatch, players=_players(), rosters=_rosters(),
        proj_map=_PROJ, pool=_pool(11.3),  # +0.4 start score only
    )
    assert captured == []


def test_pool_unavailable_falls_back_to_projection_bar(monkeypatch):
    # No start_score_pool_scores on the app module: the old projection
    # behavior is untouched, including its 2.0 projected-point bar.
    proj = {"projstar": 5.0, "anchor": 15.0, "scorestar": 9.0}
    captured = _run_lock_send(
        monkeypatch, players=_players(), rosters=_rosters(),
        proj_map=proj, pool=None,
    )
    assert len(captured) == 1
    assert "Sit Proj Star for Score Star (+4.0 proj)" in captured[0]

    proj_small = {"projstar": 5.0, "anchor": 15.0, "scorestar": 6.0}
    captured = _run_lock_send(
        monkeypatch, players=_players(), rosters=_rosters(),
        proj_map=proj_small, pool=None,
    )
    assert captured == []


def test_format_lineup_lock_swap_units():
    from utils.lineup_issues import format_lineup_lock_swap

    assert format_lineup_lock_swap(
        {"in": "a", "out": "b", "gain": 0.5, "gain_unit": "start score"},
        "Score Star", "Proj Star",
    ) == "Sit Proj Star for Score Star (+0.5 start score)"
    # Untagged swaps keep the historical projection wording.
    assert format_lineup_lock_swap(
        {"in": "a", "out": "b", "gain": 3.25}, "Bench WR", "Start WR",
    ) == "Sit Start WR for Bench WR (+3.2 proj)"
