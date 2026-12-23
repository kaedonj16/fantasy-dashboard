"""Season finishes on /api/player-game-logs: each year present in
game_logs_by_year gains a total-points positional finish (season_finishes),
computed from _season_rank_rows' pos_total arrays the same way the
player-details hero correction ranks totals. Cache hits serve the stored
finishes; legacy 4-element cache tuples serve {}.
"""
from __future__ import annotations

import time
from array import array
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import app as appmod

ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SCORING = appmod._DEFAULT_MODAL_SCORING


@pytest.fixture()
def gl_cache():
    appmod._GAME_LOGS_CACHE.clear()
    yield
    appmod._GAME_LOGS_CACHE.clear()


def test_cache_hit_serves_stored_season_finishes(monkeypatch, gl_cache):
    monkeypatch.setattr(appmod, "_player_nfl_eligibility",
                        lambda pid, season: (True, False))
    key = appmod._game_logs_cache_key("4046", 2025, _DEFAULT_SCORING)
    appmod._GAME_LOGS_CACHE[key] = (
        time.time(),
        {2025: [{"week": 1, "opponent": "BUF", "fantasy_pts": 12.5}]},
        {2025: "KC"},
        True,
        {2025: 2},  # season_finishes, stored with the payload on the miss
    )
    data = appmod.app.test_client().get(
        "/api/player-game-logs/4046?season=2025").get_json()
    assert data["season_finishes"] == {"2025": 2}


def test_cache_hit_legacy_tuple_serves_empty_finishes(monkeypatch, gl_cache):
    monkeypatch.setattr(appmod, "_player_nfl_eligibility",
                        lambda pid, season: (True, False))
    key = appmod._game_logs_cache_key("4046", 2025, _DEFAULT_SCORING)
    appmod._GAME_LOGS_CACHE[key] = (
        time.time(),
        {2025: [{"week": 1, "opponent": "BUF", "fantasy_pts": 12.5}]},
        {2025: "KC"},
        True,  # pre-finishes tuple: no 5th element
    )
    data = appmod.app.test_client().get(
        "/api/player-game-logs/4046?season=2025").get_json()
    assert data["season_finishes"] == {}


def test_miss_computes_total_points_finish(monkeypatch, gl_cache):
    from utils import utils as _u

    monkeypatch.setattr(appmod, "_player_nfl_eligibility",
                        lambda pid, season: (True, False))
    monkeypatch.setattr(appmod, "_ensure_sleeper_week_files", lambda season: None)
    monkeypatch.setattr(appmod, "_PLAYER_DETAIL_YEARS_CACHE", {2025})
    monkeypatch.setattr(appmod, "_PLAYER_DETAIL_YEARS_CACHE_TS", time.time())
    monkeypatch.setattr(appmod, "_prefetch_week_projections", lambda season: None)
    monkeypatch.setattr(appmod, "_load_matchup_ratings", lambda yr: {})
    monkeypatch.setattr(appmod, "_weekly_finish_ranks", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_players_index", lambda *a, **k: {})
    monkeypatch.setattr(_u, "load_relevant_index",
                        lambda *a, **k: {"4046": {"pos": "WR", "team": "KC"}})
    monkeypatch.setattr(_u, "load_week_projection", lambda *a, **k: {})

    game = {"week": 1, "date": "20250907", "opponent": "BUF",
            "fantasy_pts": 30.0,
            "stats": {"rec": 5, "rec_tgt": 7, "rec_yd": 80, "rec_td": 1}}
    monkeypatch.setattr(appmod, "_weekly_series_base",
                        lambda *a, **k: ([game], "KC"))
    # WR totals pool: 10 / 20 / 30 / 40. The player's raw total is 30.0,
    # so the total-points finish is 1 + (4 - bisect_right(..., 30)) = 2.
    monkeypatch.setattr(appmod, "_season_rank_rows", lambda yr, scoring: {
        "pos_total": {"WR": array("d", [10.0, 20.0, 30.0, 40.0])},
        "pos_ppg": {"WR": array("d", [1.0, 2.0, 3.0, 4.0])},
    })
    monkeypatch.setattr(appmod, "_load_season_weekly_points",
                        lambda yr, scoring: {"4046": [30.0]})

    client = appmod.app.test_client()
    data = client.get("/api/player-game-logs/4046?season=2025").get_json()
    assert data["season_finishes"] == {"2025": 2}

    # The miss stored the finishes as the tuple's 5th element, and the
    # follow-up hit serves the identical payload.
    key = appmod._game_logs_cache_key("4046", 2025, _DEFAULT_SCORING)
    assert appmod._GAME_LOGS_CACHE[key][4] == {2025: 2}
    second = client.get("/api/player-game-logs/4046?season=2025").get_json()
    assert second == data
