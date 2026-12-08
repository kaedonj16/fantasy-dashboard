"""League page: a Yahoo dead-token 401 must surface a reconnect prompt.

Companion to test_yahoo_reauth_prompt.py. On the league page the Yahoo 401
used to become a generic ProviderUnavailableError ("Temporarily
unavailable") because build_league_context only special-cased
YahooLeagueAccessDenied, and handle_provider_auth only had an ESPN
reconnect branch. These tests pin: YahooAuthExpired from a core fetch
becomes ProviderAuthenticationError, the auth handler renders a Reconnect
Yahoo action for a Yahoo league route, and a generic outage still renders
the generic page with no reconnect action.
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import pandas as pd  # noqa: E402

import app as appmod  # noqa: E402
import dashboard_services.service as service  # noqa: E402
from dashboard_services.providers.base import (  # noqa: E402
    ProviderAuthenticationError,
    ProviderUnavailableError,
)
from dashboard_services.providers.yahoo_api import YahooAuthExpired  # noqa: E402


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


def test_yahoo_auth_expired_core_failure_raises_auth_error(monkeypatch):
    """A YahooAuthExpired on the core fetches is an auth failure (403 /
    reconnect), not a generic provider outage (503)."""
    def _dead(*a, **k):
        raise YahooAuthExpired(
            "401 Client Error: Yahoo authorization rejected "
            "(refresh token no longer valid; reconnect required)")

    _stub_ctx_dependencies(appmod, monkeypatch, league=_dead, users=_dead,
                           rosters=_dead)
    with pytest.raises(ProviderAuthenticationError):
        appmod.build_league_context("yahoo", "1307110", 2026)


def test_auth_handler_offers_reconnect_yahoo_on_yahoo_route():
    with appmod.app.test_request_context("/yahoo/2026/1307110/dashboard"):
        body, status = appmod.handle_provider_auth(
            ProviderAuthenticationError("Yahoo authorization expired"))
    assert status == 403
    assert "Reconnect Yahoo" in body
    assert "/auth/yahoo" in body
    assert "reauth=1" in body
    assert "league_id=1307110" in body


def test_unavailable_handler_stays_generic_for_yahoo_outage():
    with appmod.app.test_request_context("/yahoo/2026/1307110/dashboard"):
        body, status = appmod.handle_provider_unavailable(
            ProviderUnavailableError("Core league data failed to load"))
    assert status == 503
    assert "Temporarily unavailable" in body
    assert "Reconnect Yahoo" not in body
