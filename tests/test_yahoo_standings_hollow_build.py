"""Regression: Yahoo league 1307110 Standings painted a false empty.

Kaedon (2026-12-02, in-season, NFL Week 14) saw only "No standings data
available for this season yet." on his Yahoo league's Standings page.

Two code-level defects made that false empty possible:

1. ``build_league_context`` fans league/users/rosters out in parallel and
   only re-raises a small tuple of provider exception types for those core
   tasks. A Yahoo failure -- an OAuth token refresh failure surfacing as a
   plain ``requests.HTTPError`` 401, or ``YahooLeagueAccessDenied`` -- fell
   into the generic handler, was logged once, and the build continued with
   ``league={}``, ``users=[]``, ``rosters=[]``. With no rosters,
   ``build_tables`` has no owners to seed standings from, so the finished
   context carried an empty ``team_stats`` -- and that hollow context was
   cached as a *successful* build (local cache, Redis for sibling workers,
   generation marked success), so the false empty stuck for hours.

2. ``build_tables`` converted matchup points with ``float(m.get("points"))``
   outside its try block. The Yahoo provider deliberately returns
   ``points=None`` when Yahoo provides no total for a team-week ("None means
   Yahoo did not provide a score"), so one scoreless row raised ``TypeError``
   and killed the entire standings build for every week.

These tests pin: a core provider failure raises an honest provider error
instead of producing a hollow context, a Yahoo access denial surfaces as an
authentication error, a scoreless Yahoo row degrades to 0.0 instead of
crashing the build, and a hollow context is never resurrected from Redis.
"""
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import app as appmod  # noqa: E402
import dashboard_services.service as service  # noqa: E402
from dashboard_services.providers.base import (  # noqa: E402
    ProviderAuthenticationError,
    ProviderUnavailableError,
)
from dashboard_services.providers.yahoo_api import YahooLeagueAccessDenied  # noqa: E402


# ── build_tables: Yahoo scoreless rows must not crash the build ─────────────

def _yahoo_users_rosters(n=10):
    users = [{
        "user_id": f"g{i}", "display_name": f"Owner{i}", "username": f"Owner{i}",
        "metadata": {"team_name": f"Team {i}"},
    } for i in range(1, n + 1)]
    rosters = [{
        "roster_id": i, "owner_id": f"g{i}",
        "metadata": {"team_name": f"Team {i}"},
    } for i in range(1, n + 1)]
    return users, rosters


def _pairings(n=10):
    return [(i, i + 1) for i in range(1, n, 2)]


def test_build_tables_yahoo_none_points_do_not_crash(monkeypatch):
    """Yahoo rows for the not-yet-played current week carry points=None;
    the build must still produce standings from the finalized weeks."""
    monkeypatch.setattr(
        service, "get_nfl_state",
        lambda: {"season": 2026, "season_type": "regular", "week": 14, "leg": 14},
    )
    monkeypatch.setattr(service, "build_matchups_by_week", lambda *a, **k: {})

    def _matchups(platform, league_id, week, season):
        rows = []
        for mid, (a, b) in enumerate(_pairings(), start=1):
            rows.append({"roster_id": a, "matchup_id": mid, "points": 100.0 + a})
            rows.append({"roster_id": b, "matchup_id": mid, "points": 90.0 + b})
        if week == 14:  # current week, no Yahoo totals yet
            for r in rows:
                r["points"] = None
        return rows

    monkeypatch.setattr(service, "get_matchups", _matchups)
    users, rosters = _yahoo_users_rosters()

    df_weekly, team_stats, _ = service.build_tables(
        league_id="1307110", max_week=14, players={}, users=users,
        rosters=rosters, season=2026, platform="yahoo",
    )

    assert len(team_stats) == 10
    assert set(team_stats["owner"]) == {f"Team {i}" for i in range(1, 11)}
    # Finalized weeks 1-13 still produced real records.
    assert (team_stats["Wins"] + team_stats["Losses"]) .max() == 13
    # The scoreless week is present at 0.0 rather than crashing the build.
    assert (df_weekly[df_weekly["week"] == 14]["points"] == 0.0).all()


# ── build_league_context: core provider failures must not go hollow ─────────

def _stub_ctx_dependencies(appmod, monkeypatch, *, league, users, rosters):
    monkeypatch.setattr(appmod, "get_league", league)
    monkeypatch.setattr(appmod, "get_users", users)
    monkeypatch.setattr(appmod, "get_rosters", rosters)
    monkeypatch.setattr(appmod, "get_drafts", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_nfl_state", lambda *a, **k: {
        "season": 2026, "season_type": "regular", "week": 14, "leg": 14,
    })
    monkeypatch.setattr(appmod, "_regular_season_week_with_games", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "sync_league_globals", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_players_global", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_players_index", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_teams_index", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_players_map", lambda players: {})
    monkeypatch.setattr(
        appmod, "build_tables",
        lambda **k: (
            pd.DataFrame({"week": [1]}),
            pd.DataFrame({"owner": ["Team 1"], "Wins": [1], "PF": [101.0]}),
            {"1": "Team 1"},
        ),
    )
    monkeypatch.setattr(appmod, "get_nfl_scores_for_date", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "build_team_game_lookup", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "get_viewer_session_for_league", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_load_rookie_rankings_for_ctx", lambda: [])


def test_core_provider_http_failure_raises_instead_of_hollow_ctx(monkeypatch):
    """A Yahoo 401 (token refresh failure) on the core fetches used to be
    swallowed, producing a cached context whose standings are a false
    "No standings data available for this season yet." It must surface as
    a provider-unavailable error so nothing hollow is cached."""
    def _boom(*a, **k):
        raise requests.HTTPError("401 Client Error: Unauthorized")

    _stub_ctx_dependencies(
        appmod, monkeypatch, league=_boom, users=_boom, rosters=_boom)

    with pytest.raises(ProviderUnavailableError):
        appmod.build_league_context("yahoo", "1307110", 2026)


def test_yahoo_access_denied_raises_auth_error(monkeypatch):
    """YahooLeagueAccessDenied on a core fetch is an access problem (403),
    not an empty league."""
    def _denied(*a, **k):
        raise YahooLeagueAccessDenied("not a member of 470.l.1307110")

    _stub_ctx_dependencies(
        appmod, monkeypatch,
        league=lambda *a, **k: {"league_id": "1307110", "season": 2026, "name": "Yahoo League"},
        users=_denied, rosters=_denied)

    with pytest.raises(ProviderAuthenticationError):
        appmod.build_league_context("yahoo", "1307110", 2026)


def test_core_provider_success_still_builds_ctx(monkeypatch):
    """Control: when the core fetches succeed, the build proceeds as before."""
    users, rosters = _yahoo_users_rosters(2)
    _stub_ctx_dependencies(
        appmod, monkeypatch,
        league=lambda *a, **k: {
            "league_id": "1307110", "season": 2026, "name": "Yahoo League",
            "settings": {}, "scoring_settings": {}, "roster_positions": [],
            "total_rosters": 2,
        },
        users=lambda *a, **k: users,
        rosters=lambda *a, **k: rosters)

    ctx = appmod.build_league_context("yahoo", "1307110", 2026)
    assert ctx["rosters"] == rosters
    assert not ctx["team_stats"].empty


# ── Redis: a hollow context must never be resurrected ───────────────────────

def test_redis_load_rejects_hollow_ctx(monkeypatch):
    """A hollow in-season ctx stored by a sibling worker (empty team_stats,
    not offseason) must not be served to this worker; loading falls through
    to a real build instead."""
    from dashboard_services import league_ctx_store as store

    class FakeRedis:
        def __init__(self):
            self.data = {}

        def get(self, key):
            return self.data.get(key)

        def setex(self, key, ttl, value):
            self.data[key] = value
            return True

    fake = FakeRedis()
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.delenv("LEAGUE_CTX_REDIS", raising=False)
    monkeypatch.setattr(store, "_redis_client", lambda: fake)
    store._LOGGED_ONCE.clear()

    hollow = {
        "platform": "yahoo", "league": {}, "league_id": "1307110",
        "resolved_league_id": "1307110", "season": 2026,
        "rosters": [], "users": [], "traded": [],
        "current_season": 2026, "current_week": 14, "current_leg": 14,
        "season_type": "regular", "season_complete": False, "weeks": 14,
        "df_weekly": pd.DataFrame(), "team_stats": pd.DataFrame(),
        "roster_map": {}, "injury_df": None, "activity_df": None,
        "standings_map": {}, "picks_by_roster": {},
        "draft_capital_available": False, "team_game_lookup": {},
        "scoring_settings": {}, "raw_scoring_settings": {},
        "roster_positions": [], "league_settings": {}, "total_rosters": 0,
        "mode": "in_season", "offseason_mode": False,
        "drafts": [], "latest_draft": None,
    }
    appmod._league_ctx_redis_store("yahoo", 2026, "1307110", hollow, time.time(), 1)

    from dashboard_services import league_singleflight
    monkeypatch.setattr(
        league_singleflight, "read_generation",
        lambda *a: {"generation": 1, "completed_at": 0.0})
    monkeypatch.setattr(appmod, "_league_bust_mtime", lambda *a: 0.0)
    monkeypatch.setattr(appmod, "get_players_global", lambda: {})
    monkeypatch.setattr(appmod, "get_players_map", lambda players: {})
    monkeypatch.setattr(appmod, "load_players_index", lambda: {})
    monkeypatch.setattr(appmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "_load_rookie_rankings_for_ctx", lambda: [])
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league", lambda *a, **k: {})

    key = appmod._cache_key("yahoo", 2026, "1307110")
    appmod.DASHBOARD_CACHE.pop(key, None)
    try:
        assert appmod._league_ctx_redis_load("yahoo", "1307110", 2026) is None
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)
