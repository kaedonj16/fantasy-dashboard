"""Scout bench pivots must price on the blended start score.

The Scout verdict, totals, win prob and Positional Edge stay
projection-based (the edges sum to the margin), but the advice layer —
their bench pivot — used to compare raw projections only, contradicting
Start/Sit. These tests pin the score path: a bench player with a higher
projection but a lower start score is not a pivot, a genuine score
upgrade surfaces with score-quoting copy, and with no pool scores the
legacy projection behavior remains as the fail-open fallback.
"""
from __future__ import annotations

import pytest

# build_scout_body reaches app.py (pandas at module load) through the
# start-score pool. The fast "lint" CI shard has flask but not pandas,
# so guard first; these tests run in the full-dependency shard.
pytest.importorskip("pandas")

import app as app_module  # noqa: E402

from dashboard_services.pages.scout_page import build_scout_body  # noqa: E402


def _ctx(bench_proj):
    players = {
        "q1": {"name": "You QB", "pos": "QB", "team": "BUF"},
        "oq": {"name": "Opp QB", "pos": "QB", "team": "JAX"},
        "or1": {"name": "Opp RB One", "pos": "RB", "team": "TEN"},
        "or2": {"name": "Opp RB Two", "pos": "RB", "team": "LV"},
        "ow1": {"name": "Opp WR", "pos": "WR", "team": "LAC"},
        "ot1": {"name": "Opp TE", "pos": "TE", "team": "SF"},
        "ob1": {"name": "Javonte Williams", "pos": "RB", "team": "DAL"},
    }
    proj = {"q1": 25.0, "oq": 16.0, "or1": 18.9, "or2": 12.9,
            "ow1": 15.0, "ot1": 14.0, "ob1": bench_proj}
    theirs = ["oq", "or1", "or2", "ow1", "ot1"]
    return {
        "viewer": {"viewer_roster_id": "1"},
        "platform": "sleeper",
        "league_id": "L1",
        "season": 2026,
        "current_week": 15,
        "offseason_mode": False,
        "roster_positions": ["QB", "RB", "RB", "WR", "TE"],
        "rosters": [
            {"roster_id": 1, "players": ["q1"], "starters": ["q1"],
             "settings": {"wins": 8, "losses": 6}},
            {"roster_id": 2, "players": theirs + ["ob1"], "starters": theirs,
             "settings": {"wins": 7, "losses": 7}},
        ],
        "roster_map": {"1": "You", "2": "Rival"},
        "standings_map": {"1": {"wins": 8, "losses": 6},
                          "2": {"wins": 7, "losses": 7}},
        "players_index": players,
        "matchups_by_week": {15: [{
            "left": {"roster_id": "1", "starters": [{"pid": "q1"}]},
            "right": {"roster_id": "2",
                      "starters": [{"pid": p} for p in theirs]},
        }]},
        "statuses": {15: {"statuses": {}}},
        "proj_by_week": {15: proj},
        "weekly_pts_map": {},
        "prior_pts_map": {},
        "prior_season": None,
    }


def _with_pool(monkeypatch, scores):
    if scores is None:
        pool = {"kind": None, "by_pos": {}, "by_pid": {}}
    else:
        pool = {"kind": "score", "by_pos": {}, "by_pid": dict(scores)}
    monkeypatch.setattr(
        app_module, "start_score_pool_scores", lambda *a, **k: pool)


def test_higher_projection_lower_score_is_not_a_pivot(monkeypatch):
    # Javonte out-projects their RB2 14.8 to 12.9, but his start score
    # (10.0) is below the starter's (13.0): no live pivot.
    _with_pool(monkeypatch, {"ob1": 10.0, "or1": 17.0, "or2": 13.0})
    html = build_scout_body(_ctx(14.8))
    assert "Bench · thin" in html
    assert "Bench · live" not in html


def test_genuine_score_pivot_surfaces_with_score_copy(monkeypatch):
    # Javonte projects LESS than their RB2 (11.0 vs 12.9) but his start
    # score is higher (15.0 vs 12.0): the pivot fires and quotes scores.
    _with_pool(monkeypatch, {"ob1": 15.0, "or1": 17.0, "or2": 12.0})
    html = build_scout_body(_ctx(11.0))
    assert "Bench · live" in html
    assert ("Javonte Williams's start score is 15.0 vs their RB2 "
            "starter Opp RB Two's 12.0.") in html


def test_projection_fallback_keeps_the_old_call(monkeypatch):
    # No pool scores at all: the legacy projection pivot remains.
    _with_pool(monkeypatch, None)
    html = build_scout_body(_ctx(14.8))
    assert "Bench · live" in html
    assert ("Javonte Williams (14.8) out-projects their RB2 starter "
            "Opp RB Two (12.9)") in html
