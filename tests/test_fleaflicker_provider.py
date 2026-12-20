from datetime import datetime
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

import pytest

from dashboard_services.providers.base import (
    ProviderAuthenticationError, ProviderUnavailableError,
)
from dashboard_services.providers.fleaflicker_api import (
    FleaflickerProvider, _CACHE, _FAIL_CACHE, _OPTIONAL_FAIL, _TX_BY_WEEK,
    _XWALK, _FAIL_TTL, _flea_pro_team, _flea_is_defense, _flea_dst_canonical,
    _fleaflicker_draft_status,
    _fleaflicker_sleeper_league_type, _fantasy_week_from_ms,
    _name_index_from_players,
    _normalize_fleaflicker_draft_status, _pick_canonical, login,
)


def _stub_utils(monkeypatch):
    """utils.utils pulls the full web stack; stub only the DEF-path symbols."""
    import sys
    import types

    mod = types.ModuleType("utils.utils")
    mod.NFL_TEAMS = ["SF", "JAX", "WAS", "LAR", "KC", "NE", "BAL"]
    mod.TEAM_ABBR_ALIASES = {
        "WAS": "WSH", "WSH": "WAS", "JAC": "JAX", "JAX": "JAC",
        "LA": "LAR", "LAR": "LA",
    }
    _aliases = {
        "49ers": "SF", "san francisco 49ers": "SF", "49ers d/st": "SF",
        "wsh": "WAS", "jac": "JAX", "la": "LAR",
    }

    def canon_team(t):
        if not t:
            return None
        t0 = str(t).strip()
        if "D/ST" in t0 or "DST" in t0:
            t0 = t0.replace("D/ST", "").replace("DST", "").strip()
        return _aliases.get(t0.lower(), t0.upper())

    mod.canon_team = canon_team
    monkeypatch.setitem(sys.modules, "utils.utils", mod)
    return mod


def response(payload, status=200):
    result = Mock(status_code=status, headers={}, cookies={})
    result.json.return_value = payload
    result.raise_for_status.return_value = None
    result.text = ""
    return result


@pytest.fixture(autouse=True)
def clear_cache():
    import dashboard_services.providers.fleaflicker_api as flea
    _CACHE.clear()
    _FAIL_CACHE.clear()
    _OPTIONAL_FAIL.clear()
    _TX_BY_WEEK.clear()
    _XWALK.clear()
    flea._LEAGUE_BREAKER.clear()
    flea._XWALK_WARN_TS = 0.0


def test_normalizes_league_users_rosters_and_matchups(monkeypatch):
    provider = FleaflickerProvider()
    payloads = {
        "FetchLeagueStandings": {
            "league": {"id": 14153, "name": "Dynasty", "size": 2},
            "divisions": [{"teams": [
                {"id": 1, "name": "Owls", "owners": [{"id": 9, "displayName": "Ada"}]},
                {"id": 2, "name": "Bears", "owners": [{"id": 8, "displayName": "Bea"}]},
            ]}],
        },
        "FetchLeagueRules": {
            "rosterPositions": [{"label": "QB", "start": 1}, {"label": "RB", "start": 2}],
            "groups": [{"scoringRules": [{"category": {"abbreviation": "TD"}, "points": {"value": 6}}]}],
        },
        "FetchLeagueRosters": {
            "rosters": [{"team": {"id": 1}, "players": [
                {"proPlayer": {"id": 9, "nameFull": "Known Player", "position": "QB"}},
                {"proPlayer": {"id": 404, "nameFull": "Unknown", "position": "WR"}},
            ]}],
        },
        "FetchRoster": {
            "groups": [{
                "group": "START",
                "slots": [{
                    "position": {"label": "QB", "group": "START"},
                    "leaguePlayer": {
                        "proPlayer": {"id": 9, "nameFull": "Known Player", "position": "QB"},
                    },
                }],
            }, {
                "group": "BENCH",
                "slots": [{
                    "position": {"label": "BN", "group": "BENCH"},
                    "leaguePlayer": {
                        "proPlayer": {"id": 404, "nameFull": "Unknown", "position": "WR"},
                    },
                }],
            }],
        },
        "FetchLeagueScoreboard": {
            "games": [{
                "id": "g1",
                "home": {"id": 1},
                "away": {"id": 2},
                "homeScore": {"score": {"value": 101.5}},
                "awayScore": {"score": {"value": 99}},
            }],
        },
    }
    monkeypatch.setattr(provider, "_call", lambda method, *a, **k: payloads[method])
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {"9": "canon-9"})
    league = provider.get_league("14153", 2026)
    assert league["total_rosters"] == 2
    assert league["settings"]["type"] == 0
    assert league["settings"]["league_type"] == "redraft"
    assert league["roster_positions"] == ["QB", "RB", "RB"]
    user = provider.get_users("14153", 2026)[0]
    assert user["user_id"] == "1"
    assert user["metadata"]["flea_owner_id"] == "9"
    roster = provider.get_rosters("14153", 2026)[0]
    assert roster["owner_id"] == "1"
    assert roster["metadata"]["team_name"] == "Owls"
    assert roster["players"] == ["canon-9"]
    assert roster["starters"] == ["canon-9"]
    assert roster["metadata"]["unmapped_player_count"] == 1
    assert provider.get_matchups("14153", 2026, 1)[0]["points"] == 101.5


def test_resolve_fleaflicker_team_id_matches_owner_or_team():
    from dashboard_services.providers.fleaflicker_api import resolve_fleaflicker_team_id
    users = [
        {"user_id": "1020439", "roster_id": 1020439,
         "metadata": {"team_name": "East Bay Biters", "flea_owner_id": "532417"}},
    ]
    assert resolve_fleaflicker_team_id(users, team_id="1020439") == "1020439"
    assert resolve_fleaflicker_team_id(users, flea_user_id="532417") == "1020439"
    assert resolve_fleaflicker_team_id(users, flea_user_id="999") is None


def test_build_roster_map_uses_fleaflicker_team_names():
    from utils.league_payload import build_roster_map
    users = [
        {"user_id": "1", "display_name": "Ada",
         "metadata": {"team_name": "Owls", "flea_owner_id": "9"}},
    ]
    rosters = [{"roster_id": 1, "owner_id": "1", "metadata": {"team_name": "Owls"}}]
    assert build_roster_map(users, rosters) == {"1": "Owls"}


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_upstream_timeout_is_safe(mock_get):
    mock_get.side_effect = ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        FleaflickerProvider().get_league("14153", 2026)


@patch("dashboard_services.providers.fleaflicker_api._request_post")
def test_login_returns_token_without_exposing_password(mock_post):
    mock_post.return_value = response({"user": {"token": "abc123", "id": 532417}})
    session = login("a@b.com", "secret")
    assert session == {"token": "abc123", "user_id": "532417"}
    body = mock_post.call_args.kwargs.get("json") or {}
    assert body == {"loginId": "a@b.com", "password": "secret"}
    assert "email" not in body
    params = mock_post.call_args.kwargs.get("params") or {}
    assert params.get("sport") == "NFL"
    # Callers must never persist the password; only the token is returned.
    assert "password" not in session


@patch("dashboard_services.providers.fleaflicker_api._request_post")
def test_login_failure_is_auth_error(mock_post):
    mock_post.return_value = response({"failure": "LOGIN_INVALID_PASSWORD"})
    with pytest.raises(ProviderAuthenticationError):
        login("a@b.com", "bad")


@patch("dashboard_services.providers.fleaflicker_api._request_post")
def test_login_html_400_from_wrong_field_is_unavailable(mock_post):
    """Regression: posting ``email`` instead of ``loginId`` returns HTML 400."""
    html = response("<!DOCTYPE html><html>Error 400</html>", status=400)
    html.headers = {"Content-Type": "text/html;charset=utf-8"}
    html.text = "<!DOCTYPE html><html>Error 400</html>"
    html.json.side_effect = ValueError("no json")
    mock_post.return_value = html
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        login("a@b.com", "secret")


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_rules_request_omits_season_by_default(mock_get):
    """FetchLeagueRules OpenAPI has no season; passing one returns HTML 400 upstream."""
    mock_get.return_value = response({"rosterPositions": []})
    FleaflickerProvider()._call("FetchLeagueRules", "92916", 2026)
    params = mock_get.call_args.kwargs["params"]
    assert "season" not in params
    assert params["league_id"] == 92916


@pytest.mark.parametrize("method,extra", [
    ("FetchLeagueTransactions", {}),
    ("FetchTrades", {"filter": "TRADES_COMPLETED"}),
    ("FetchTeamPicks", {"team_id": 1}),
    ("FetchLeagueBoxscore", {"fantasy_game_id": 58530021, "scoring_period": 1}),
])
@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_no_season_endpoints_omit_season(mock_get, method, extra):
    """Passing season to these OpenAPI methods returns HTML 400 upstream."""
    mock_get.return_value = response({"items": [], "trades": [], "picks": [], "lineups": []})
    FleaflickerProvider()._call(method, "92916", 2026, **extra)
    params = mock_get.call_args.kwargs["params"]
    assert "season" not in params, method
    assert params["league_id"] == 92916


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_html_forbidden_is_unavailable_not_private_auth(mock_get):
    html = response("<html>Forbidden</html>", status=403)
    html.headers = {"Content-Type": "text/html"}
    html.text = "<html>Forbidden</html>"
    html.json.side_effect = ValueError("no json")
    mock_get.return_value = html
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        FleaflickerProvider()._call("FetchLeagueStandings", "14153", 2026)


def test_get_league_survives_rules_failure(monkeypatch):
    provider = FleaflickerProvider()

    def fake_call(method, *a, **k):
        if method == "FetchLeagueRules":
            raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
        return {
            "league": {"id": 14153, "name": "Dynasty", "size": 2},
            "divisions": [{"teams": [{"id": 1, "name": "Owls", "owners": [{"id": 9}]}]}],
            "season": 2026,
        }

    monkeypatch.setattr(provider, "_call", fake_call)
    league = provider.get_league("14153", 2026)
    assert league["name"] == "Dynasty"
    assert league["roster_positions"] == []


def test_get_league_marks_playoff_format_unverified(monkeypatch):
    # Fleaflicker's API never publishes playoff settings; the settings
    # values are defaults and must say so (Wave 1) so the league-rules
    # record -- not this payload -- becomes the source of truth.
    provider = FleaflickerProvider()

    def fake_call(method, *a, **k):
        if method == "FetchLeagueRules":
            return {"rosterPositions": []}
        return {
            "league": {"id": 14153, "name": "Dynasty", "size": 12},
            "divisions": [{"teams": [{"id": 1, "name": "Owls",
                                      "owners": [{"id": 9}]}]}],
            "season": 2026,
        }

    monkeypatch.setattr(provider, "_call", fake_call)
    league = provider.get_league("14153", 2026)
    assert league["settings"]["playoff_format_verified"] is False
    assert league["settings"]["playoff_teams"] == 6
    assert league["settings"]["playoff_week_start"] == 15


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_preview_survives_rules_season_html_400(mock_get):
    """Regression: rules+season HTML 400 used to 503 the whole /preview path."""
    standings = response({
        "league": {"id": 92916, "name": "All American All Star League", "size": 12},
        "divisions": [{"teams": [{"id": 1, "name": "East Bay Biters", "owners": [{"id": 9}]}]}],
        "season": 2026,
    })
    rules_ok = response({"rosterPositions": [{"label": "QB", "start": 1}]})
    rules_bad = response("<!DOCTYPE html><html>Error 400</html>", status=400)
    rules_bad.headers = {"Content-Type": "text/html;charset=utf-8"}
    rules_bad.text = "<!DOCTYPE html><html>Error 400</html>"
    rules_bad.json.side_effect = ValueError("no json")

    def side_effect(url, **kwargs):
        params = kwargs.get("params") or {}
        if "FetchLeagueStandings" in url:
            return standings
        if "FetchLeagueRules" in url:
            if "season" in params:
                return rules_bad
            return rules_ok
        raise AssertionError(f"unexpected url {url}")

    mock_get.side_effect = side_effect
    league = FleaflickerProvider().get_league("92916", 2026)
    assert league["name"] == "All American All Star League"
    assert league["roster_positions"] == ["QB"]


def test_get_league_exposes_scheduled_draft_day(monkeypatch):
    provider = FleaflickerProvider()
    draft_ms = 1_735_689_600_000  # Aug 2025-ish
    monkeypatch.setattr(
        provider,
        "_call",
        lambda method, *a, **k: {
            "league": {
                "id": 92916,
                "name": "All American",
                "size": 12,
                "draft_status": "NOT_YET_DRAFTED",
                "draft_live_time_epoch_milli": str(draft_ms),
            },
            "divisions": [{"teams": [{"id": 1, "name": "Owls", "owners": [{"id": 9}]}]}],
            "season": 2026,
        } if method == "FetchLeagueStandings" else {"groups": []},
    )
    league = provider.get_league("92916", 2026)
    assert league["draft_day"] == draft_ms
    assert league["settings"]["draft_status"] == "NOT_YET_DRAFTED"


def test_get_drafts_reports_upcoming_start_time_and_status(monkeypatch):
    provider = FleaflickerProvider()
    draft_ms = 1_735_689_600_000

    def fake_call(method, *a, **k):
        if method == "FetchLeagueStandings":
            return {
                "league": {
                    "id": 92916,
                    "draft_status": "NOT_YET_DRAFTED",
                    "draft_live_time_epoch_milli": str(draft_ms),
                },
            }
        if method == "FetchLeagueDraftBoard":
            return {"rows": [], "is_in_progress": False}
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    drafts = provider.get_drafts("92916", 2026)
    assert len(drafts) == 1
    assert drafts[0]["start_time"] == draft_ms
    assert drafts[0]["status"] == "pre_draft"
    assert drafts[0]["picks"] == []


@pytest.mark.parametrize(
    ("max_keepers", "teams", "sleeper_type", "label"),
    [
        (0, 12, 0, "redraft"),
        (2, 12, 1, "keeper"),
        (25, 12, 2, "dynasty"),
    ],
)
def test_fleaflicker_sleeper_league_type_mapping(max_keepers, teams, sleeper_type, label):
    assert _fleaflicker_sleeper_league_type(max_keepers, teams) == (sleeper_type, label)


def test_get_league_detects_keeper_league(monkeypatch):
    provider = FleaflickerProvider()
    monkeypatch.setattr(
        provider,
        "_call",
        lambda method, *a, **k: {
            "league": {
                "id": 92916,
                "name": "Keeper League",
                "size": 12,
                "maxKeepers": 3,
            },
            "divisions": [{"teams": [{"id": 1, "name": "Owls", "owners": [{"id": 9}]}]}],
            "season": 2026,
        } if method == "FetchLeagueStandings" else {"groups": []},
    )
    league = provider.get_league("92916", 2026)
    assert league["settings"]["type"] == 1
    assert league["settings"]["league_type"] == "keeper"
    assert league["settings"]["max_keepers"] == 3
    # Protobuf omits the default NOT_YET_DRAFTED enum; persist it so keeper
    # rosters from last year are not treated as an already-run draft.
    assert league["settings"]["draft_status"] == "NOT_YET_DRAFTED"


def test_omitted_draft_status_is_not_yet_drafted():
    assert _fleaflicker_draft_status({}) == "NOT_YET_DRAFTED"
    assert _fleaflicker_draft_status({"name": "X"}) == "NOT_YET_DRAFTED"
    assert _normalize_fleaflicker_draft_status(None, pick_count=12) == "pre_draft"
    assert _normalize_fleaflicker_draft_status("", pick_count=12) == "pre_draft"


def test_get_drafts_omitted_status_ignores_last_year_board(monkeypatch):
    """Keeper leagues roll last year's board; omitted status must stay pre-draft."""
    provider = FleaflickerProvider()
    draft_ms = 1_735_689_600_000

    def fake_call(method, *a, **k):
        if method == "FetchLeagueStandings":
            return {
                "league": {
                    "id": 92916,
                    # draft_status omitted — protobuf default NOT_YET_DRAFTED
                    "maxKeepers": 3,
                    "draft_live_time_epoch_milli": str(draft_ms),
                },
            }
        if method == "FetchLeagueDraftBoard":
            return {
                "rows": [{
                    "round": 1,
                    "cells": [{
                        "team": {"id": 1},
                        "player": {"proPlayer": {"id": 99, "nameFull": "Player", "position": "QB"}},
                    }],
                }],
                "is_in_progress": False,
            }
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    drafts = provider.get_drafts("92916", 2026)
    assert drafts[0]["status"] == "pre_draft"
    assert drafts[0]["picks"] == []


def test_get_drafts_marks_post_draft_complete(monkeypatch):
    provider = FleaflickerProvider()
    draft_ms = 1_735_689_600_000

    def fake_call(method, *a, **k):
        if method == "FetchLeagueStandings":
            return {
                "league": {
                    "id": 92916,
                    "draft_status": "POST_DRAFT",
                    "draft_live_time_epoch_milli": str(draft_ms),
                },
            }
        if method == "FetchLeagueDraftBoard":
            return {
                "rows": [{
                    "round": 1,
                    "cells": [{
                        "team": {"id": 1},
                        "player": {"proPlayer": {"id": 99, "nameFull": "Player", "position": "QB"}},
                    }],
                }],
                "is_in_progress": False,
            }
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    drafts = provider.get_drafts("92916", 2026)
    assert drafts[0]["status"] == "complete"
    assert len(drafts[0]["picks"]) == 1


def test_positions_canonicalizes_fleaflicker_flex_sf_and_dst():
    """Fleaflicker labels must become Sleeper slots or draft-room drops them."""
    slots = FleaflickerProvider._positions({
        "rosterPositions": [
            {"label": "QB", "group": "START", "start": 1},
            {"label": "RB", "group": "START", "start": 2},
            {"label": "WR", "group": "START", "start": 2},
            {"label": "TE", "group": "START", "start": 1},
            {"label": "RB/WR/TE", "group": "START", "start": 1,
             "eligibility": ["RB", "WR", "TE"]},
            {"label": "QB/RB/WR/TE", "group": "START", "start": 1,
             "eligibility": ["QB", "RB", "WR", "TE"]},
            {"label": "K", "group": "START", "start": 1},
            {"label": "D/ST", "group": "START", "start": 1},
            {"label": "BN", "group": "BENCH", "max": 6},
            {"label": "IR", "group": "INJURED", "max": 2},
        ],
    })
    assert slots == [
        "QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "SUPER_FLEX", "K", "DEF",
    ]


def test_positions_detects_superflex_from_permuted_label_and_object_eligibility():
    """Fleaflicker superflex slots must be recognized even when the label lists
    positions in an order the alias table doesn't enumerate, or eligibility comes
    back as position objects rather than plain strings. Otherwise an SF league is
    misread as 1QB and the trade calc / strategy run in the wrong format."""
    from utils.lineup_slots import is_superflex_lineup

    slots = FleaflickerProvider._positions({
        "rosterPositions": [
            {"label": "QB", "group": "START", "start": 1},
            {"label": "RB", "group": "START", "start": 2},
            {"label": "WR", "group": "START", "start": 2},
            {"label": "TE", "group": "START", "start": 1},
            # Ordering not in SUPERFLEX_SLOT_NAMES; label tokens must still resolve.
            {"label": "TE/QB/RB/WR", "group": "START", "start": 1},
            # Unrecognized label; SF-ness only visible via object-shaped
            # eligibility. The old code returned the raw label and dropped it.
            {"label": "OffPlayer", "group": "START", "start": 1,
             "eligibility": [{"label": "QB"}, {"label": "RB"},
                             {"label": "WR"}, {"label": "TE"}]},
            {"label": "BN", "group": "BENCH", "max": 6},
        ],
    })
    assert slots.count("SUPER_FLEX") == 2, slots
    assert is_superflex_lineup(slots)


def test_positions_skips_bench_even_when_start_is_set():
    slots = FleaflickerProvider._positions({
        "roster_positions": [
            {"label": "QB", "group": "START", "start": 1},
            {"label": "BN", "group": "BENCH", "start": 6},
        ],
    })
    assert slots == ["QB"]


def test_positions_treats_start_group_with_omitted_start_as_one_slot():
    # A START row with neither ``start`` nor a roster cap is one slot.
    slots = FleaflickerProvider._positions({
        "rosterPositions": [
            {"label": "QB", "group": "START"},
            {"label": "RB/WR/TE", "group": "START"},
            {"label": "BN", "group": "BENCH"},
        ],
    })
    assert slots == ["QB", "FLEX"]


def test_positions_drops_capped_position_universe_rows_without_start():
    """Real-shape regression (captured FetchLeagueRules, league 92916).

    The rules payload lists every position Fleaflicker supports as
    START-group rows with a ``max`` roster cap but no ``start`` (P, CB, S,
    EDR, IL, LB here). Those positions do not start in this league, and
    counting them expanded the board from 10 slots to 16, painting six
    phantom 0.0 rows under the matchup.
    """
    slots = FleaflickerProvider._positions({
        "rosterPositions": [
            {"label": "QB", "group": "START", "start": 1, "min": 2, "max": 4,
             "eligibility": ["QB"]},
            {"label": "RB", "group": "START", "start": 2, "min": 2, "max": 6,
             "eligibility": ["RB"]},
            {"label": "WR", "group": "START", "start": 2, "min": 2, "max": 6,
             "eligibility": ["WR"]},
            {"label": "TE", "group": "START", "start": 1, "min": 2, "max": 4,
             "eligibility": ["TE"]},
            {"label": "QB/WR/TE", "group": "START", "start": 1,
             "eligibility": ["QB", "WR", "TE"]},
            {"label": "RB/WR/TE", "group": "START", "start": 1,
             "eligibility": ["RB", "WR", "TE"]},
            {"label": "K", "group": "START", "start": 1, "min": 1, "max": 3,
             "eligibility": ["K"]},
            {"label": "D/ST", "group": "START", "start": 1, "min": 1, "max": 3,
             "eligibility": ["D/ST"]},
            {"label": "IR", "group": "INJURED", "start": 3,
             "eligibility": ["QB", "RB"]},
            {"label": "BN", "max": 10},
            {"label": "P", "group": "START", "max": 1, "eligibility": ["P"]},
            {"label": "CB", "group": "START", "max": 1, "eligibility": ["CB"]},
            {"label": "S", "group": "START", "max": 1, "eligibility": ["S"]},
            {"label": "EDR", "group": "START", "max": 1, "eligibility": ["EDR"]},
            {"label": "IL", "group": "START", "max": 1, "eligibility": ["IL"]},
            {"label": "LB", "group": "START", "max": 1, "eligibility": ["LB"]},
            {"label": "TAXI", "group": "TAXI", "eligibility": ["QB", "RB"]},
        ],
    })
    assert slots == [
        "QB", "RB", "RB", "WR", "WR", "TE", "SUPER_FLEX", "FLEX", "K", "DEF",
    ]


def test_pick_canonical_resolves_diminutive_first_name_on_exact_miss():
    """Fleaflicker says "Kenny Gainwell"; the index says Kenneth Gainwell."""
    by_name = {"kenneth gainwell": [("RB", "TB", "7567")]}
    assert _pick_canonical(by_name, "kenny gainwell", "RB", "TB") == "7567"
    # The variant path still arbitrates on position: a same-name player at
    # another position must not steal the match.
    by_name = {
        "kenneth gainwell": [("DB", "TB", "9999"), ("RB", "TB", "7567")],
    }
    assert _pick_canonical(by_name, "kenny gainwell", "RB", "TB") == "7567"


def test_pick_canonical_exact_name_beats_diminutive_variant():
    by_name = {
        "kenny gainwell": [("RB", "TB", "1111")],
        "kenneth gainwell": [("RB", "TB", "7567")],
    }
    assert _pick_canonical(by_name, "kenny gainwell", "RB", "TB") == "1111"


def test_positions_restricted_flex_labels_stay_distinct():
    slots = FleaflickerProvider._positions({
        "rosterPositions": [
            {"label": "RB/WR", "group": "START", "start": 1,
             "eligibility": ["RB", "WR"]},
            {"label": "WR/TE", "group": "START", "start": 1,
             "eligibility": ["WR", "TE"]},
            {"label": "RB/TE", "group": "START", "start": 1,
             "eligibility": ["RB", "TE"]},
        ],
    })
    assert slots == ["RB_WR", "WR_TE", "RB_TE"]


def test_positions_generic_flex_uses_eligibility_for_wr_rb_only():
    slots = FleaflickerProvider._positions({
        "rosterPositions": [
            {"label": "FLEX", "group": "START", "start": 1,
             "eligibility": ["RB", "WR"]},
            {"label": "", "group": "START", "start": 1,
             "eligibility": ["WR", "TE"]},
        ],
    })
    assert slots == ["RB_WR", "WR_TE"]


def test_positions_flex_with_qb_eligibility_is_superflex():
    slots = FleaflickerProvider._positions({
        "rosterPositions": [
            {"label": "FLEX", "group": "START", "start": 1,
             "eligibility": ["QB", "RB", "WR", "TE"]},
        ],
    })
    assert slots == ["SUPER_FLEX"]


def test_positions_falls_back_to_standings_roster_requirements():
    slots = FleaflickerProvider._positions(
        {},
        league={
            "rosterRequirements": {
                "positions": [
                    {"label": "QB", "group": "START", "start": 1},
                    {"label": "QB/RB/WR/TE", "group": "START", "start": 1},
                    {"label": "D/ST", "group": "START", "start": 1},
                ],
            },
        },
    )
    assert slots == ["QB", "SUPER_FLEX", "DEF"]


def test_get_league_uses_standings_slots_when_rules_fail(monkeypatch):
    provider = FleaflickerProvider()

    def fake_call(method, *a, **k):
        if method == "FetchLeagueRules":
            raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
        return {
            "league": {
                "id": 14153, "name": "Dynasty", "size": 2,
                "rosterRequirements": {
                    "positions": [
                        {"label": "QB", "group": "START", "start": 1},
                        {"label": "RB/WR/TE", "group": "START", "start": 1},
                    ],
                },
            },
            "divisions": [{"teams": [{"id": 1, "name": "Owls", "owners": [{"id": 9}]}]}],
            "season": 2026,
        }

    monkeypatch.setattr(provider, "_call", fake_call)
    league = provider.get_league("14153", 2026)
    assert league["roster_positions"] == ["QB", "FLEX"]


def test_get_rosters_uses_fetch_roster_starters_when_bulk_list_exists(monkeypatch):
    provider = FleaflickerProvider()

    def fake_call(method, *args, **kwargs):
        if method == "FetchLeagueRosters":
            return {
                "rosters": [{
                    "team": {"id": 1, "name": "Owls"},
                    "players": [
                        {"proPlayer": {"id": 9, "nameFull": "Starter QB", "position": "QB"}},
                        {"proPlayer": {"id": 10, "nameFull": "Bench RB", "position": "RB"}},
                    ],
                }],
            }
        if method == "FetchLeagueStandings":
            return {
                "league": {"id": 14153, "name": "Dynasty", "size": 1},
                "divisions": [{"teams": [{"id": 1, "name": "Owls"}]}],
            }
        if method == "FetchRoster":
            return {
                "groups": [
                    {
                        "group": "START",
                        "slots": [{
                            "position": {"label": "QB", "group": "START"},
                            "leaguePlayer": {
                                "proPlayer": {"id": 9, "nameFull": "Starter QB", "position": "QB"},
                            },
                        }],
                    },
                    {
                        "group": "BENCH",
                        "slots": [{
                            "position": {"label": "RB", "group": "BENCH"},
                            "leaguePlayer": {
                                "proPlayer": {"id": 10, "nameFull": "Bench RB", "position": "RB"},
                            },
                        }],
                    },
                ],
            }
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {"9": "canon-qb", "10": "canon-rb"})
    roster = provider.get_rosters("14153", 2026)[0]
    assert roster["players"] == ["canon-qb", "canon-rb"]
    assert roster["starters"] == ["canon-qb"]
    assert "canon-rb" not in roster["starters"]
    # No isKeeper flags anywhere in this payload: designation data was
    # not supplied, so the roster must NOT carry a keepers list (key
    # presence is the known/unknown signal for keeper enforcement).
    assert "keepers" not in roster


def test_get_rosters_captures_designated_keepers_from_all_groups(monkeypatch):
    # Real-shape FetchRoster (league 92916, verified live 2026-11-04):
    # isKeeper rides on leaguePlayer and appears in START, BENCH and IR
    # groups alike; non-keepers omit the key entirely.
    provider = FleaflickerProvider()

    def slot(pid, name, pos, group, keeper=False):
        lp = {"proPlayer": {"id": pid, "nameFull": name, "position": pos}}
        if keeper:
            lp["isKeeper"] = True
        return {"position": {"label": pos, "group": group},
                "leaguePlayer": lp}

    def fake_call(method, *args, **kwargs):
        if method == "FetchLeagueRosters":
            return {"rosters": [{
                "team": {"id": 1, "name": "Owls"},
                "players": [
                    {"proPlayer": {"id": 9, "nameFull": "Keeper QB", "position": "QB"}},
                    {"proPlayer": {"id": 10, "nameFull": "Plain RB", "position": "RB"}},
                    {"proPlayer": {"id": 11, "nameFull": "Keeper WR", "position": "WR"}},
                    {"proPlayer": {"id": 12, "nameFull": "Keeper TE", "position": "TE"}},
                ],
            }]}
        if method == "FetchLeagueStandings":
            return {
                "league": {"id": 14153, "name": "Dynasty", "size": 1},
                "divisions": [{"teams": [{"id": 1, "name": "Owls"}]}],
            }
        if method == "FetchRoster":
            return {"groups": [
                {"group": "START", "slots": [
                    slot(9, "Keeper QB", "QB", "START", keeper=True),
                    slot(10, "Plain RB", "RB", "START"),
                ]},
                {"group": "BENCH", "slots": [
                    slot(11, "Keeper WR", "WR", "BENCH", keeper=True),
                ]},
                {"group": "IR", "slots": [
                    slot(12, "Keeper TE", "TE", "IR", keeper=True),
                ]},
            ]}
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {
        "9": "canon-qb", "10": "canon-rb", "11": "canon-wr", "12": "canon-te"})
    roster = provider.get_rosters("14153", 2026)[0]
    assert roster["players"] == ["canon-qb", "canon-rb", "canon-wr", "canon-te"]
    assert sorted(roster["keepers"]) == ["canon-qb", "canon-te", "canon-wr"]


def test_get_rosters_captures_keepers_from_bulk_fallback(monkeypatch):
    # When FetchRoster is unavailable, keeper flags on the bulk entries
    # (same leaguePlayer shape) are captured instead.
    provider = FleaflickerProvider()

    def fake_call(method, *args, **kwargs):
        if method == "FetchLeagueRosters":
            return {"rosters": [{
                "team": {"id": 1, "name": "Owls"},
                "players": [
                    {"proPlayer": {"id": 9, "nameFull": "Keeper QB", "position": "QB"},
                     "isKeeper": True},
                    {"proPlayer": {"id": 10, "nameFull": "Plain RB", "position": "RB"}},
                ],
            }]}
        if method == "FetchLeagueStandings":
            return {
                "league": {"id": 14153, "name": "Dynasty", "size": 1},
                "divisions": [{"teams": [{"id": 1, "name": "Owls"}]}],
            }
        if method == "FetchRoster":
            raise ProviderUnavailableError("down")
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {
        "9": "canon-qb", "10": "canon-rb"})
    roster = provider.get_rosters("14153", 2026)[0]
    assert roster["keepers"] == ["canon-qb"]


def test_get_rosters_captures_injury_and_news_designations(monkeypatch):
    # Real-shape capture (league 92916, live 2026-11-05; trimmed fixture
    # in tests/fixtures/fleaflicker_roster_designations.json): injury
    # rides on proPlayer in BOTH FetchLeagueRosters and FetchRoster as
    # {typeAbbreviaition, description, severity, typeFull}; news rides
    # only on FetchRoster's leaguePlayer.proPlayer as a list of
    # {timeEpochMilli, contents, title?, url?} items.
    import json
    from pathlib import Path

    fixture = json.loads((
        Path(__file__).parent / "fixtures"
        / "fleaflicker_roster_designations.json"
    ).read_text(encoding="utf-8"))
    provider = FleaflickerProvider()

    def fake_call(method, *args, **kwargs):
        if method == "FetchLeagueRosters":
            return fixture["FetchLeagueRosters"]
        if method == "FetchLeagueStandings":
            return {
                "league": {"id": 92916, "name": "All American", "size": 2},
                "divisions": [{"teams": [
                    {"id": 643462, "name": "Tua in the Pink"},
                    {"id": 700001, "name": "Rival Team"},
                ]}],
            }
        if method == "FetchRoster":
            if kwargs.get("team_id") == 643462:
                return fixture["FetchRoster"]
            raise ProviderUnavailableError("no detail for rival")
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {
        "14722": "canon-lock", "17004": "canon-kyren",
        "13770": "canon-darnold", "13775": "canon-lamar"})
    rosters = provider.get_rosters("92916", 2026)
    by_id = {r["roster_id"]: r for r in rosters}

    mine = by_id[643462]["player_designations"]
    # FetchRoster capture wins for Lock: severity + type + body part,
    # the Sleeper-shaped status, and the latest titled news item.
    lock = mine["canon-lock"]
    assert lock["injury_severity"] == "QUESTIONABLE"
    assert lock["injury_type"] == "Questionable"
    assert lock["injury_abbrev"] == "Q"
    assert lock["injury_description"] == "Elbow"
    assert lock["injury_status"] == "Questionable"
    assert lock["news_title"] == \
        "Drew Lock (elbow) limited at practice Wednesday"
    assert lock["news_time_epoch_milli"] == 1793846296000
    # A healthy player with no injury and no news carries no designation.
    assert "canon-kyren" not in mine

    rival = by_id[700001]["player_designations"]
    # Bulk-only capture (FetchRoster unavailable): injury is captured,
    # news is not (the bulk payload carries none).
    darnold = rival["canon-darnold"]
    assert darnold["injury_severity"] == "OUT"
    assert darnold["injury_status"] == "Out"
    assert "news_title" not in darnold
    # Injured Reserve typeFull maps to the Sleeper-shaped IR status even
    # though Fleaflicker's severity reads OUT.
    lamar = rival["canon-lamar"]
    assert lamar["injury_severity"] == "OUT"
    assert lamar["injury_type"] == "Injured Reserve"
    assert lamar["injury_status"] == "IR"


def test_flea_player_designation_helper_shapes():
    from dashboard_services.providers.fleaflicker_api import (
        _flea_player_designation,
    )
    assert _flea_player_designation({}) is None
    assert _flea_player_designation({"id": 1, "position": "QB"}) is None
    assert _flea_player_designation("not a dict") is None
    out = _flea_player_designation({"injury": {
        "typeAbbreviaition": "D", "description": "Ankle",
        "severity": "DOUBTFUL", "typeFull": "Doubtful"}})
    assert out["injury_status"] == "Doubtful"
    assert out["injury_severity"] == "DOUBTFUL"


def test_name_index_reads_pos_and_keeps_both_lamars():
    def norm(name):
        return (name or "").strip().lower()

    index = {
        "4881": {"name": "Lamar Jackson", "pos": "QB", "team": "BAL"},
        "6994": {"name": "Lamar Jackson", "pos": "CB", "team": "ATL"},
        "7525": {"name": "DeVonta Smith", "pos": "WR", "team": "PHI"},
        "13977": {"name": "DeVonta Smith", "position": "CB", "team": "CAR"},
    }
    by_name = _name_index_from_players(index, norm)
    assert _pick_canonical(by_name, "lamar jackson", "QB") == "4881"
    assert _pick_canonical(by_name, "lamar jackson", "CB") == "6994"
    assert _pick_canonical(by_name, "devonta smith", "WR") == "7525"
    # Fleaflicker QB/WR must not fall through to the IDP namesake.
    assert _pick_canonical(by_name, "lamar jackson", "") == "4881"
    assert _pick_canonical(by_name, "devonta smith", "") == "7525"


def test_pick_canonical_legacy_tuple_map_still_works():
    by_name = {("lamar jackson", "QB"): "4881", ("lamar jackson", "CB"): "6994"}
    assert _pick_canonical(by_name, "lamar jackson", "QB") == "4881"
    assert _pick_canonical(by_name, "lamar jackson", "CB") == "6994"


def test_pick_canonical_uses_nfl_team_for_namesakes():
    def norm(name):
        return (name or "").strip().lower()

    index = {
        "4881": {"name": "Lamar Jackson", "pos": "QB", "team": "BAL"},
        "6994": {"name": "Lamar Jackson", "pos": "CB", "team": "ATL"},
        "7525": {"name": "DeVonta Smith", "pos": "WR", "team": "PHI"},
        "13977": {"name": "DeVonta Smith", "position": "CB", "team": "CAR"},
        "4984": {"name": "Josh Allen", "pos": "QB", "team": "BUF"},
        "5846": {"name": "Josh Allen", "pos": "DE", "team": "JAX"},
        "1": {"name": "Terry McLaurin", "pos": "WR", "team": "WAS"},
    }
    by_name = _name_index_from_players(index, norm)
    # Team alone (Fleaflicker sometimes omits position on boxscore rows).
    assert _pick_canonical(by_name, "lamar jackson", "", "BAL") == "4881"
    assert _pick_canonical(by_name, "lamar jackson", "", "ATL") == "6994"
    assert _pick_canonical(by_name, "devonta smith", "", "PHI") == "7525"
    assert _pick_canonical(by_name, "devonta smith", "", "CAR") == "13977"
    assert _pick_canonical(by_name, "josh allen", "QB", "BUF") == "4984"
    assert _pick_canonical(by_name, "josh allen", "DE", "JAX") == "5846"
    # WAS/WSH schedule alias.
    assert _pick_canonical(by_name, "terry mclaurin", "WR", "WSH") == "1"


def test_flea_pro_team_reads_abbrev_and_nested():
    assert _flea_pro_team({"proTeamAbbreviation": "BAL"}) == "BAL"
    assert _flea_pro_team({"proTeam": {"abbreviation": "PHI"}}) == "PHI"
    assert _flea_pro_team({"pro_team": {"abbreviation": "car"}}) == "CAR"
    assert _flea_pro_team({}) == ""


def test_flea_is_defense_recognizes_dst_positions():
    assert _flea_is_defense({"position": "D/ST"})
    assert _flea_is_defense({"position": "DST"})
    assert _flea_is_defense({"position": "DEF"})
    assert _flea_is_defense({"position": "Defense"})
    assert not _flea_is_defense({"position": "QB"})
    assert not _flea_is_defense({"position": "CB"})  # IDP is not a team defense
    assert not _flea_is_defense({})


def test_flea_dst_canonical_maps_team_code(monkeypatch):
    _stub_utils(monkeypatch)
    # Team abbrev on the proPlayer.
    assert _flea_dst_canonical({"position": "D/ST", "proTeamAbbreviation": "SF"}) == "SF"
    # Nested proTeam object.
    assert _flea_dst_canonical(
        {"position": "D/ST", "proTeam": {"abbreviation": "WAS"}}
    ) == "WAS"
    # Legacy abbrev folds onto the site canonical code (WSH -> WAS, JAC -> JAX).
    assert _flea_dst_canonical({"position": "D/ST", "proTeamAbbreviation": "WSH"}) == "WAS"
    assert _flea_dst_canonical({"position": "D/ST", "proTeamAbbreviation": "JAC"}) == "JAX"
    # No team code: fall back to the full name.
    assert _flea_dst_canonical(
        {"position": "D/ST", "nameFull": "San Francisco 49ers"}
    ) == "SF"


def test_canonical_lookup_resolves_defense_without_name_or_xwalk(monkeypatch):
    _stub_utils(monkeypatch)
    # Empty crosswalk and name index: the name/id paths would drop the D/ST,
    # but the defense branch maps it to the team code.
    pro = {"id": 8888, "nameFull": "San Francisco 49ers",
           "position": "D/ST", "proTeamAbbreviation": "SF"}
    assert FleaflickerProvider._canonical_lookup(pro, {}, {}) == "SF"


def test_get_matchups_includes_defense_starter_and_points(monkeypatch):
    _stub_utils(monkeypatch)
    provider = FleaflickerProvider()
    scoreboard = {"games": [{
        "id": 58530021,
        "home": {"id": 1}, "away": {"id": 2},
        "homeScore": {"score": {"value": 120.0}},
        "awayScore": {"score": {"value": 100.0}},
    }]}
    boxscore = {"lineups": [{
        "group": "START",
        "slots": [
            {"position": {"label": "QB", "group": "START"},
             "home": {"proPlayer": {"id": 9, "nameFull": "Star QB", "position": "QB"},
                      "viewingActualPoints": {"value": 25.0}},
             "away": {"proPlayer": {"id": 19, "nameFull": "Other QB", "position": "QB"},
                      "viewingActualPoints": {"value": 20.0}}},
            {"position": {"label": "D/ST", "group": "START"},
             "home": {"proPlayer": {"id": 8888, "nameFull": "San Francisco 49ers",
                                    "position": "D/ST", "proTeamAbbreviation": "SF"},
                      "viewingActualPoints": {"value": 12.5}},
             "away": {"proPlayer": {"id": 8889, "nameFull": "Washington Commanders",
                                    "position": "D/ST", "proTeamAbbreviation": "WAS"},
                      "viewingActualPoints": {"value": 7.0}}},
        ],
    }]}

    def fake_call(method, *a, **k):
        if method == "FetchLeagueScoreboard":
            return scoreboard
        if method == "FetchLeagueBoxscore":
            return boxscore
        raise AssertionError(f"unexpected method {method}")

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {})

    rows = provider.get_matchups("14153", 2026, 17)
    home = next(r for r in rows if r["roster_id"] == 1)
    away = next(r for r in rows if r["roster_id"] == 2)
    # The D/ST is a starter, resolved to its team code, with its own points.
    assert "SF" in home["starters"]
    assert home["players_points"]["SF"] == 12.5
    assert "WAS" in away["starters"]
    assert away["players_points"]["WAS"] == 7.0


def test_fleaflicker_scoring_maps_group_abbreviations():
    rules = {
        "groups": [
            {"label": "Passing", "scoringRules": [
                {
                    "category": {"abbreviation": "Yd", "nameSingular": "Passing Yard"},
                    "points": {"value": 1}, "pointsPer": {"value": 0.04}, "forEvery": 25,
                },
                {
                    "category": {"abbreviation": "TD", "nameSingular": "Passing TD"},
                    "points": {"value": 4}, "forEvery": 1,
                },
                {
                    "category": {"abbreviation": "INT", "nameSingular": "Interception"},
                    "points": {"value": -2}, "forEvery": 1,
                },
            ]},
            {"label": "Rushing", "scoringRules": [
                {
                    "category": {"abbreviation": "Yd", "nameSingular": "Rushing Yard"},
                    "points": {"value": 1}, "pointsPer": {"value": 0.1}, "forEvery": 10,
                },
                {
                    "category": {"abbreviation": "TD", "nameSingular": "Rushing TD"},
                    "points": {"value": 6}, "forEvery": 1,
                },
            ]},
            {"label": "Receiving", "scoringRules": [
                {
                    "category": {"abbreviation": "Rec", "nameSingular": "Catch"},
                    "points": {"value": 1}, "pointsPer": {"value": 1.0}, "forEvery": 1,
                },
                {
                    "category": {"abbreviation": "Yd", "nameSingular": "Receiving Yard"},
                    "points": {"value": 1}, "pointsPer": {"value": 0.1}, "forEvery": 10,
                },
                {
                    "category": {"abbreviation": "TD", "nameSingular": "Receiving TD"},
                    "points": {"value": 6}, "forEvery": 1,
                },
            ]},
            {"label": "Misc", "scoringRules": [
                {
                    "category": {"abbreviation": "Fum", "nameSingular": "Fumble"},
                    "points": {"value": -2}, "forEvery": 1,
                },
            ]},
        ]
    }
    out = FleaflickerProvider._scoring(rules)
    assert out["pass_yd"] == 0.04
    assert out["pass_td"] == 4.0
    assert out["pass_int"] == -2.0
    assert out["rush_yd"] == 0.1
    assert out["rush_td"] == 6.0
    assert out["rec"] == 1.0
    assert out["rec_yd"] == 0.1
    assert out["rec_td"] == 6.0
    assert out["fum_lost"] == -2.0
    assert "TD" not in out
    assert "Yd" not in out

    from utils.fantasy_scoring import projection_points
    pts = projection_points(
        {"raw_stats": {
            "pass_yd": 250, "pass_td": 2, "rush_yd": 20,
            "pts_ppr": 20.0, "pts_std": 18.0,
        }},
        out, "QB",
    )
    assert pts == 20.0


def test_fleaflicker_receiving_stats_group_maps_ppr():
    rules = {"groups": [{
        "label": "Receiving Stats",
        "scoringRules": [{
            "category": {"abbreviation": "Rec", "nameSingular": "Receptions"},
            "points": {"value": 1}, "pointsPer": {"value": 1.0}, "forEvery": 1,
        }],
    }]}
    assert FleaflickerProvider._scoring(rules)["rec"] == 1.0


def test_fleaflicker_dst_reception_exception_does_not_replace_ppr():
    rules = {"groups": [{
        "label": "Receiving",
        "scoringRules": [
            {
                "category": {"abbreviation": "Rec", "nameSingular": "Catch"},
                "pointsPer": {"value": 0}, "applyTo": ["D/ST"],
            },
            {
                "category": {"abbreviation": "Rec", "nameSingular": "Catch"},
                "pointsPer": {"value": 1.0}, "applyTo": ["WR", "RB", "TE"],
            },
        ],
    }]}
    out = FleaflickerProvider._scoring(rules)
    assert out["rec"] == 1.0


def test_fleaflicker_ppr_start_sit_uses_ppr_not_standard():
    from utils.fantasy_scoring import projection_points, week_stat_points
    from utils.league_scoring import normalize_league_scoring

    rules = {"groups": [{"label": "Receiving Stats", "scoring_rules": [
        {
            "category": {"abbreviation": "Rec", "name_singular": "Catch"},
            "points": {"value": 1}, "points_per": {"value": 1.0}, "for_every": 1,
            "apply_to": ["WR", "RB", "TE"],
        },
        {
            "category": {"abbreviation": "Yd", "name_singular": "Receiving Yard"},
            "points_per": {"value": 0.1}, "for_every": 10,
        },
        {
            "category": {"abbreviation": "TD", "name_singular": "Receiving TD"},
            "points": {"value": 6}, "for_every": 1,
        },
    ]}]}
    scoring = normalize_league_scoring("fleaflicker", FleaflickerProvider._scoring(rules))
    stats = {
        "rec": 8, "rec_yd": 95, "rec_td": 0.7,
        "pts_ppr": 22.5, "pts_half_ppr": 18.5, "pts_std": 14.5,
    }
    assert scoring["rec"] == 1.0
    assert projection_points({"raw_stats": stats}, scoring, "WR") == 22.5
    assert week_stat_points(stats, scoring, "WR") == 22.5


def test_fleaflicker_scoring_divides_points_by_for_every():
    rules = {"groups": [{"label": "Passing", "scoring_rules": [
        {"category": {"abbreviation": "Yd"}, "points": {"value": 1}, "for_every": 25},
    ]}]}
    assert FleaflickerProvider._scoring(rules)["pass_yd"] == 0.04


def _standard_flea_rules_with_bonuses():
    """All American All Star League (92916) shape: standard scoring + milestones."""
    return {"groups": [
        {"label": "Passing", "scoringRules": [
            {
                "category": {"abbreviation": "Cmp", "nameSingular": "Passing Completion"},
                "points": {"value": 2}, "boundLower": 25,
                "description": "2 extra points when total Passing Completions is greater than or equal to 25",
            },
            {
                "category": {"abbreviation": "Yd", "nameSingular": "Passing Yard"},
                "points": {"value": 1}, "pointsPer": {"value": 0.05}, "forEvery": 20,
                "description": "1 point for every 20 Passing Yards (0.05 per)",
            },
            {
                "category": {"abbreviation": "Yd", "nameSingular": "Passing Yard"},
                "points": {"value": 1}, "boundLower": 300,
                "description": "1 extra point when total Passing Yards is greater than or equal to 300",
            },
            {
                "category": {"abbreviation": "TD", "nameSingular": "Passing TD"},
                "points": {"value": 4}, "forEvery": 1,
            },
            {
                "category": {"abbreviation": "INT", "nameSingular": "Interception"},
                "points": {"value": -2}, "forEvery": 1,
            },
        ]},
        {"label": "Rushing", "scoringRules": [
            {
                "category": {"abbreviation": "Yd", "nameSingular": "Rushing Yard"},
                "points": {"value": 1}, "pointsPer": {"value": 0.1}, "forEvery": 10,
            },
            {
                "category": {"abbreviation": "TD", "nameSingular": "Rushing TD"},
                "points": {"value": 6}, "forEvery": 1,
            },
        ]},
        {"label": "Receiving", "scoringRules": [
            {
                "category": {"abbreviation": "Rec", "nameSingular": "Catch"},
                "points": {"value": 2}, "boundLower": 9,
                "description": "2 extra points when total Catches is greater than or equal to 9",
                "template": "${points} extra points when total ${categoryPlural} is greater than or equal to ${boundLower}",
            },
            {
                "category": {"abbreviation": "Yd", "nameSingular": "Receiving Yard"},
                "points": {"value": 1}, "pointsPer": {"value": 0.1}, "forEvery": 10,
            },
            {
                "category": {"abbreviation": "Yd", "nameSingular": "Receiving Yard"},
                "points": {"value": 1}, "boundLower": 150,
                "description": "1 extra point when total Receiving Yards is greater than or equal to 150",
            },
            {
                "category": {"abbreviation": "TD", "nameSingular": "Receiving TD"},
                "points": {"value": 6}, "forEvery": 1,
            },
        ]},
        {"label": "Defense", "scoringRules": [
            {
                "category": {"abbreviation": "INT", "nameSingular": "Interception"},
                "points": {"value": 2}, "forEvery": 1,
            },
        ]},
    ]}


def test_fleaflicker_threshold_bonuses_are_not_per_stat_rates():
    out = FleaflickerProvider._scoring(_standard_flea_rules_with_bonuses())
    assert out["pass_yd"] == 0.05
    assert out["pass_td"] == 4.0
    assert out["pass_int"] == -2.0
    assert out["rush_yd"] == 0.1
    assert out["rec_yd"] == 0.1
    assert out["rec_td"] == 6.0
    # No reception rule on Fleaflicker = standard league, stated explicitly
    # (a *missing* rec now defaults to PPR in normalize_league_scoring).
    assert out["rec"] == 0.0
    assert out.get("def_int") == 2.0


def test_fleaflicker_standard_league_is_not_ppr():
    from utils.league_scoring import normalize_league_scoring

    raw = FleaflickerProvider._scoring(_standard_flea_rules_with_bonuses())
    norm = normalize_league_scoring("fleaflicker", raw)
    assert norm["rec"] == 0.0


def test_fleaflicker_standard_weekly_proj_is_not_one_point_per_yard():
    from utils.fantasy_scoring import projection_points
    from utils.league_scoring import normalize_league_scoring

    ss = normalize_league_scoring(
        "fleaflicker", FleaflickerProvider._scoring(_standard_flea_rules_with_bonuses()),
    )
    pts = projection_points(
        {"raw_stats": {
            "rec": 6.0, "rec_yd": 83.0, "rec_td": 0.5,
            "pts_ppr": 17.3, "pts_half_ppr": 14.3, "pts_std": 11.3,
        }},
        ss, "WR",
    )
    assert pts < 20
    assert pts != 83.0
    assert pts == pytest.approx(11.3, abs=0.2)


def test_matchup_preview_screenshot_is_not_one_point_per_yard():
    """All American Week 1 preview painted Josh Allen 268.9 / Jeanty 83.2 / JSN 111.9.

    Those were Sleeper yardage totals scored at 1 pt/yard because a 150/300-yard
    milestone extra overwrote the real 0.05 / 0.1 rates.
    """
    from utils.fantasy_scoring import projection_points
    from utils.league_scoring import normalize_league_scoring

    ss = normalize_league_scoring(
        "fleaflicker", FleaflickerProvider._scoring(_standard_flea_rules_with_bonuses()),
    )
    allen = projection_points(
        {"raw_stats": {
            "pass_yd": 235.21, "pass_td": 1.8, "pass_int": 0.6,
            "rush_yd": 26.3, "rush_td": 0.55, "fum_lost": 0.2,
        }},
        ss, "QB",
    )
    jeanty = projection_points(
        {"raw_stats": {"rush_yd": 59.38, "rec_yd": 15.71, "rec": 2.0, "rush_td": 0.4}},
        ss, "RB",
    )
    jsn = projection_points(
        {"raw_stats": {"rec_yd": 94.17, "rush_yd": 1.85, "rec": 6.0, "rec_td": 0.5}},
        ss, "WR",
    )
    assert allen < 40
    assert jeanty < 20
    assert jsn < 20
    assert allen != pytest.approx(268.9, abs=1)
    assert jeanty != pytest.approx(83.2, abs=1)
    assert jsn != pytest.approx(111.9, abs=1)


def test_get_matchups_uses_boxscore_slot_order(monkeypatch):
    provider = FleaflickerProvider()
    payloads = {
        "FetchLeagueScoreboard": {
            "games": [{
                "id": 77,
                "home": {"id": 1},
                "away": {"id": 2},
                "homeScore": {"score": {"value": 0}},
                "awayScore": {"score": {"value": 0}},
            }],
        },
        "FetchLeagueBoxscore": {
            "lineups": [{
                "group": "START",
                "slots": [
                    {
                        "position": {"label": "QB", "group": "START"},
                        "home": {
                            "proPlayer": {"id": 9, "nameFull": "Bo Nix", "position": "QB"},
                            "viewingActualPoints": {"value": 0},
                        },
                        "away": {
                            "proPlayer": {
                                "id": 8, "nameFull": "Lamar Jackson", "position": "QB",
                            },
                            "viewingActualPoints": {"value": 0},
                        },
                    },
                    {
                        "position": {"label": "RB", "group": "START"},
                        "home": {
                            "proPlayer": {
                                "id": 10, "nameFull": "Bijan Robinson", "position": "RB",
                            },
                        },
                        "away": {
                            "proPlayer": {
                                "id": 11, "nameFull": "Breece Hall", "position": "RB",
                            },
                        },
                    },
                ],
            }],
        },
    }
    monkeypatch.setattr(provider, "_call", lambda method, *a, **k: payloads[method])
    monkeypatch.setattr(
        provider, "_canonical_map",
        lambda *a, **k: {"9": "nix", "8": "lamar", "10": "bijan", "11": "breece"},
    )
    monkeypatch.setattr(provider, "_build_name_index", lambda: {})
    rows = provider.get_matchups("14153", 2026, 1)
    home = next(r for r in rows if r["roster_id"] == 1)
    away = next(r for r in rows if r["roster_id"] == 2)
    assert home["starters"] == ["nix", "bijan"]
    assert away["starters"] == ["lamar", "breece"]
    assert home["matchup_id"] == away["matchup_id"]


def test_scoreboard_keeps_fleaflicker_team_projected_points(monkeypatch):
    """Fleaflicker scoreboard publishes homeScore/awayScore.projected; empty
    boxscore starters used to paint dashboard matchup headers as 0.0."""
    provider = FleaflickerProvider()
    payloads = {
        "FetchLeagueScoreboard": {
            "games": [{
                "id": 77,
                "home": {"id": 1},
                "away": {"id": 2},
                "homeScore": {
                    "yetToPlay": 8,
                    "score": {"formatted": "0"},
                    "projected": {"value": 118.42, "formatted": "118.42"},
                },
                "awayScore": {
                    "yetToPlay": 8,
                    "score": {"formatted": "0"},
                    "projected": {"value": 104.10, "formatted": "104.10"},
                },
            }],
        },
        "FetchLeagueBoxscore": {"lineups": [{"group": "START", "slots": [
            {"position": {"label": "QB", "group": "START"}},
        ]}]},
    }
    monkeypatch.setattr(provider, "_call", lambda method, *a, **k: payloads[method])
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {})
    monkeypatch.setattr(provider, "_build_name_index", lambda: {})
    rows = provider.get_matchups("14153", 2026, 1)
    by_rid = {r["roster_id"]: r for r in rows}
    assert by_rid[1]["projected_points"] == pytest.approx(118.42)
    assert by_rid[2]["projected_points"] == pytest.approx(104.10)
    assert by_rid[1]["points"] == 0.0
    # The provider published one genuinely empty official starting slot.
    assert by_rid[1]["starters"] == ["0"]
    assert by_rid[1]["starters_points"] == [None]
    assert by_rid[2]["starters"] == ["0"]


def test_fleaflicker_bracket_projects_from_seeds(monkeypatch):
    provider = FleaflickerProvider()
    monkeypatch.setattr(provider, "get_league", lambda *a, **k: {
        "settings": {"playoff_week_start": 15, "playoff_teams": 6},
    })
    monkeypatch.setattr(provider, "get_matchups", lambda *a, **k: [])
    monkeypatch.setattr(provider, "_playoff_seeds", lambda *a, **k: [1, 2, 3, 4, 5, 6])
    games = provider.get_bracket("14153", 2026, "winners")
    # Complete projected bracket for a 6-team field: 2 first-round games,
    # 2 semifinals (bye seeds 1 and 2 enter there), 1 final.
    assert len(games) == 5
    field = {g[s] for g in games for s in ("t1", "t2") if g[s] is not None}
    assert field == {1, 2, 3, 4, 5, 6}
    assert all(g.get("projected") for g in games)
    assert provider.get_bracket("14153", 2026, "losers") == []


def _standings_92916_shape():
    """12-team, 3-division standings payload in the real 92916 shape.

    recordOverall.rank is Fleaflicker's own PF-first order (Fearless 1st
    among the 7-2 teams); the site's standings seeds differ and are what
    the bracket must use: division winners first (Triple B II 3-0 in
    division, dolphins fan 3-0, Fearless 2-1), then wild cards by wins ->
    division win% -> PF (Spartyhater's 2-1 division record puts him 4th
    despite the lowest PF of the 5-4 group).
    """
    def team(tid, name, w, l, dw, dl, pf, pa, rank):
        return {
            "id": tid, "name": name,
            "recordOverall": {"wins": w, "losses": l, "ties": 0, "rank": rank},
            "recordDivision": {"wins": dw, "losses": dl, "ties": 0},
            "pointsFor": {"value": pf}, "pointsAgainst": {"value": pa},
        }

    return {
        "league": {"id": 92916, "name": "All American All Star League",
                   "size": 12},
        "season": 2026,
        "divisions": [
            {"name": "Division 1", "teams": [
                team(11, "Fearless And Ready To Rumble", 7, 2, 2, 1, 1183.4, 928.8, 1),
                team(12, "Password is Taco", 5, 4, 1, 2, 1094.0, 1052.2, 4),
                team(13, "American Dream", 5, 4, 1, 2, 944.95, 946.6, 7),
                team(14, "East Bay Biters", 3, 6, 2, 1, 967.05, 987.9, 10),
            ]},
            {"name": "Division 2", "teams": [
                team(21, "Triple B II", 7, 2, 3, 0, 1053.7, 861.7, 2),
                team(22, "Spartyhater", 5, 4, 2, 1, 997.8, 901.6, 6),
                team(23, "FLASHOVERS", 5, 4, 1, 2, 1078.7, 1106.0, 5),
                team(24, "Filler Four", 2, 7, 0, 3, 700.0, 1000.0, 11),
            ]},
            {"name": "Division 3", "teams": [
                team(31, "dolphins fan", 7, 2, 3, 0, 1043.6, 900.0, 3),
                team(32, "Filler Five", 4, 5, 1, 2, 850.0, 950.0, 8),
                team(33, "Filler Six", 3, 6, 1, 2, 800.0, 990.0, 9),
                team(34, "Filler Seven", 1, 8, 0, 3, 600.0, 1100.0, 12),
            ]},
        ],
    }


# Standings seed order for the fixture above (see its docstring).
_SEEDS_92916 = [21, 31, 11, 22, 12, 23, 13, 32, 14, 33, 24, 34]


def test_playoff_seeds_use_standings_seed_order(monkeypatch):
    provider = FleaflickerProvider()
    payload = _standings_92916_shape()
    monkeypatch.setattr(
        provider, "_call", lambda method, *a, **k: payload)
    assert provider._playoff_seeds("92916", 2026) == _SEEDS_92916


def _bracket_provider(monkeypatch, resolved_record):
    provider = FleaflickerProvider()
    monkeypatch.setattr(provider, "get_league", lambda *a, **k: {
        "total_rosters": 12,
        "settings": {"playoff_week_start": 15, "playoff_teams": 6},
    })
    monkeypatch.setattr(provider, "get_matchups", lambda *a, **k: [])
    payload = _standings_92916_shape()
    monkeypatch.setattr(
        provider, "_call", lambda method, *a, **k: payload)
    from utils import league_rules as lr
    monkeypatch.setattr(
        lr, "resolve_league_rules", lambda *a, **k: resolved_record)
    return provider


def test_bracket_uses_resolved_format_over_raw_default(monkeypatch):
    # Provider settings say 6 (the unverified Fleaflicker default); the
    # resolved rules record says 8, Week 15. The Picture must show the
    # 8-team field: 4 first-round games, no byes, seeds matching the
    # standings order.
    provider = _bracket_provider(monkeypatch, {
        "source": "user_confirmed", "playoff_teams": 8,
        "playoff_week_start": 15,
    })
    games = provider.get_bracket("92916", 2026, "winners")
    field = {g[s] for g in games for s in ("t1", "t2") if g[s] is not None}
    assert field == set(_SEEDS_92916[:8])
    by_round = {}
    for g in games:
        by_round.setdefault(g["r"], []).append(g)
    assert {r: len(gs) for r, gs in by_round.items()} == {1: 4, 2: 2, 3: 1}
    round1_pairs = {
        tuple(sorted((g["t1"], g["t2"]))) for g in by_round[1]
    }
    # Canonical 8-team pairings in standings seed order: 1v8, 4v5, 2v7, 3v6.
    assert round1_pairs == {(21, 32), (12, 22), (13, 31), (11, 23)}


def test_bracket_keeps_default_when_no_resolved_format(monkeypatch):
    # No trusted record (default_unverified only): today's 6-team
    # projection is unchanged.
    provider = _bracket_provider(monkeypatch, {
        "source": "default_unverified", "playoff_teams": 6,
        "playoff_week_start": 15,
    })
    games = provider.get_bracket("92916", 2026, "winners")
    field = {g[s] for g in games for s in ("t1", "t2") if g[s] is not None}
    assert field == set(_SEEDS_92916[:6])
    assert len(games) == 5


def _et_ms(year, month, day, hour=12):
    return int(datetime(year, month, day, hour, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1000)


def test_fantasy_week_from_ms_clamps_preweek_and_skips_old_seasons():
    # 2026 Labor Day is Sep 7; fantasy week 1 starts Tuesday Sep 8.
    assert _fantasy_week_from_ms(_et_ms(2026, 9, 4), 2026) == 1
    assert _fantasy_week_from_ms(_et_ms(2026, 9, 16), 2026) == 2
    assert _fantasy_week_from_ms(_et_ms(2024, 11, 3), 2026) is None
    assert _fantasy_week_from_ms(None, 2026) is None


def test_get_transactions_omits_drafts_and_buckets_by_week(monkeypatch):
    provider = FleaflickerProvider()
    week1_ms = _et_ms(2026, 9, 4)
    week2_ms = _et_ms(2026, 9, 16)

    def fake_call(method, *a, **k):
        if method == "FetchLeagueTransactions":
            return {"items": [
                {
                    "timeEpochMilli": str(week1_ms),
                    "transaction": {
                        "player": {"proPlayer": {"id": 9, "nameFull": "Deshaun Watson"}},
                        "team": {"id": 1},
                    },
                },
                {
                    "timeEpochMilli": str(week1_ms),
                    "transaction": {
                        "type": "TRANSACTION_DROP",
                        "player": {"proPlayer": {"id": 10, "nameFull": "Detroit Lions"}},
                        "team": {"id": 1},
                    },
                },
                {
                    "timeEpochMilli": str(week2_ms),
                    "transaction": {
                        "type": "TRANSACTION_CLAIM",
                        "player": {"proPlayer": {"id": 11, "nameFull": "Mac Jones"}},
                        "team": {"id": 2},
                    },
                },
                {
                    "timeEpochMilli": str(week1_ms),
                    "transaction": {
                        "type": "TRANSACTION_DRAFT",
                        "player": {"proPlayer": {"id": 9, "nameFull": "Deshaun Watson"}},
                        "team": {"id": 1},
                    },
                },
            ]}
        if method == "FetchTrades":
            return {"trades": []}
        return {}

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {
        "9": "watson", "10": "lions", "11": "mac",
    })
    monkeypatch.setattr(provider, "_build_name_index", lambda: {})

    week1 = provider.get_transactions("92916", 2026, 1)
    week2 = provider.get_transactions("92916", 2026, 2)
    assert [t["type"] for t in week1] == ["free_agent", "free_agent"]
    assert week1[0]["adds"] == {"watson": 1}
    assert week1[1]["drops"] == {"lions": 1}
    assert week2[0]["type"] == "waiver"
    assert week2[0]["adds"] == {"mac": 2}
    assert provider.get_transactions("92916", 2026, 3) == []


def test_get_transactions_keeps_unmapped_player_ids(monkeypatch):
    """Missing players_index must not drop the whole activity feed."""
    provider = FleaflickerProvider()
    ts = _et_ms(2026, 9, 4)

    def fake_call(method, *a, **k):
        if method == "FetchLeagueTransactions":
            return {"items": [{
                "timeEpochMilli": str(ts),
                "transaction": {
                    "player": {"proPlayer": {"id": 12919, "nameFull": "Deshaun Watson"}},
                    "team": {"id": 1},
                },
            }]}
        if method == "FetchTrades":
            return {"trades": []}
        return {}

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {})
    monkeypatch.setattr(provider, "_build_name_index", lambda: {})
    rows = provider.get_transactions("92916", 2026, 1)
    assert rows[0]["adds"] == {"12919": 1}


def test_get_transactions_merges_completed_trades(monkeypatch):
    provider = FleaflickerProvider()
    ts = _et_ms(2026, 9, 20)

    def fake_call(method, *a, **k):
        if method == "FetchLeagueTransactions":
            return {"items": []}
        if method == "FetchTrades":
            return {"trades": [{
                "id": 9454791,
                "status": "TRADE_STATUS_EXECUTED",
                "approvedOn": str(ts),
                "teams": [
                    {
                        "team": {"id": 1},
                        "playersObtained": [{"proPlayer": {"id": 9, "nameFull": "Cooper Kupp"}}],
                    },
                    {
                        "team": {"id": 2},
                        "playersObtained": [{"proPlayer": {"id": 11, "nameFull": "George Pickens"}}],
                        "picksObtained": [{"slot": {"round": 3}, "season": 2027}],
                    },
                ],
            }]}
        return {}

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {"9": "kupp", "11": "pickens"})
    monkeypatch.setattr(provider, "_build_name_index", lambda: {})
    rows = provider.get_transactions("92916", 2026, 2)
    assert len(rows) == 1
    trade = rows[0]
    assert trade["type"] == "trade"
    assert trade["adds"] == {"kupp": 1, "pickens": 2}
    assert trade["drops"] == {"kupp": 2, "pickens": 1}
    assert trade["draft_picks"][0]["round"] == 3
    assert trade["draft_picks"][0]["owner_id"] == 2


def test_get_transactions_does_not_refetch_for_each_week(monkeypatch):
    """18 week fetches used to hammer FetchLeagueTransactions identically."""
    provider = FleaflickerProvider()
    calls = []

    def fake_call(method, *a, **k):
        calls.append(method)
        if method == "FetchLeagueTransactions":
            return {"items": []}
        if method == "FetchTrades":
            return {"trades": []}
        return {}

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {})
    monkeypatch.setattr(provider, "_build_name_index", lambda: {})
    for week in range(1, 19):
        provider.get_transactions("92916", 2026, week)
    assert calls.count("FetchLeagueTransactions") == 1
    assert calls.count("FetchTrades") == 1


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_identical_in_flight_calls_share_one_http_request(mock_get):
    import threading
    import time as time_mod

    started = threading.Event()
    release = threading.Event()

    def slow(*_a, **_k):
        started.set()
        assert release.wait(timeout=2)
        return response({"league": {"id": 14153}})

    mock_get.side_effect = slow
    provider = FleaflickerProvider()
    errors = []
    results = []

    def run():
        try:
            results.append(provider._call("FetchLeagueStandings", "14153", 2026))
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run)
    t2 = threading.Thread(target=run)
    t1.start()
    t2.start()
    assert started.wait(timeout=2)
    time_mod.sleep(0.05)
    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert errors == []
    assert mock_get.call_count == 1
    assert len(results) == 2


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_fail_cache_ttl_is_short_not_success_ttl(mock_get, monkeypatch):
    """Draft-board failures used to be cached for the 1h success TTL."""
    clock = {"t": 1000.0}
    monkeypatch.setattr(
        "dashboard_services.providers.fleaflicker_api.time.monotonic",
        lambda: clock["t"],
    )
    mock_get.side_effect = ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
    provider = FleaflickerProvider()
    with pytest.raises(ProviderUnavailableError):
        provider._call("FetchLeagueDraftBoard", "92916", 2026, ttl=3600)
    mock_get.side_effect = None
    mock_get.return_value = response({"rows": []})
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        provider._call("FetchLeagueDraftBoard", "92916", 2026, ttl=3600)
    assert mock_get.call_count == 1
    # The failure gates retries for the short failure windows only -- the
    # per-key fail cache (_FAIL_TTL) and the per-league circuit breaker
    # (_LEAGUE_BREAKER_COOLDOWN_S) -- never the 1h success TTL: once both
    # short windows pass, the call goes live again.
    from dashboard_services.providers.fleaflicker_api import (
        _LEAGUE_BREAKER_COOLDOWN_S,
    )
    clock["t"] += max(_FAIL_TTL, _LEAGUE_BREAKER_COOLDOWN_S) + 1
    assert provider._call("FetchLeagueDraftBoard", "92916", 2026, ttl=3600) == {"rows": []}
    assert mock_get.call_count == 2


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_host_outage_skips_all_subsequent_methods(mock_get):
    """One timeout must not sequentially retry every season/week/team key."""
    mock_get.side_effect = ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
    provider = FleaflickerProvider()
    with pytest.raises(ProviderUnavailableError):
        provider._call("FetchLeagueDraftBoard", "92916", 2026)
    assert mock_get.call_count == 1
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        provider._call("FetchTeamPicks", "92916", 2026, team_id=1)
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        provider._call("FetchLeagueStandings", "92916", 2025)
    assert mock_get.call_count == 1


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_get_traded_picks_stops_after_first_team_outage(mock_get):
    standings = response({
        "league": {"id": 92916, "size": 3},
        "divisions": [{"teams": [
            {"id": 1, "name": "A"},
            {"id": 2, "name": "B"},
            {"id": 3, "name": "C"},
        ]}],
    })

    def side_effect(url, **kwargs):
        if "FetchLeagueStandings" in url:
            return standings
        raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")

    mock_get.side_effect = side_effect
    out = FleaflickerProvider().get_traded_picks("92916", 2026)
    assert out == []
    pick_calls = [c for c in mock_get.call_args_list if "FetchTeamPicks" in c.args[0]]
    assert len(pick_calls) == 1


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_get_rosters_keeps_bulk_list_after_fetchroster_outage(mock_get):
    rosters = response({
        "rosters": [
            {"team": {"id": 1, "name": "Owls"}, "players": [
                {"proPlayer": {"id": 9, "nameFull": "Known Player", "position": "QB"}},
            ]},
            {"team": {"id": 2, "name": "Bears"}, "players": [
                {"proPlayer": {"id": 8, "nameFull": "Other", "position": "WR"}},
            ]},
        ],
    })
    standings = response({
        "divisions": [{"teams": [
            {"id": 1, "name": "Owls"},
            {"id": 2, "name": "Bears"},
        ]}],
    })

    def side_effect(url, **kwargs):
        if "FetchLeagueRosters" in url:
            return rosters
        if "FetchLeagueStandings" in url:
            return standings
        if "FetchRoster" in url:
            raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
        raise AssertionError(url)

    mock_get.side_effect = side_effect
    provider = FleaflickerProvider()
    provider._canonical_map = lambda *a, **k: {"9": "canon-9", "8": "canon-8"}
    provider._build_name_index = lambda: {}
    result = provider.get_rosters("92916", 2026)
    assert {r["roster_id"] for r in result} == {1, 2}
    assert result[0]["players"] == ["canon-9"]
    assert result[1]["players"] == ["canon-8"]
    roster_calls = [c for c in mock_get.call_args_list if "FetchRoster" in c.args[0]]
    assert len(roster_calls) == 1


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_get_rosters_carries_standings_record_into_settings(mock_get):
    """Real-shape regression (captured standings, league 92916).

    FetchLeagueStandings carries recordOverall / pointsFor / pointsAgainst /
    waiverPosition per team. get_rosters used to keep only the team name and
    ship settings {}, so matchup headers showed every Fleaflicker team at
    0-0 all season (Spartyhater was 5-3, Tua in the Pink 3-5 in Week 9).
    """
    rosters = response({
        "rosters": [
            {"team": {"id": 1020439, "name": "Spartyhater"}, "players": []},
            {"team": {"id": 643462, "name": "Tua in the Pink"}, "players": []},
        ],
    })
    standings = response({
        "divisions": [{"teams": [
            {"id": 1020439, "name": "Spartyhater",
             "recordOverall": {"wins": 5, "losses": 3,
                               "winPercentage": {"value": 0.625},
                               "formatted": "5-3"},
             "pointsFor": {"value": 898.3, "formatted": "898.3"},
             "pointsAgainst": {"value": 790.75, "formatted": "790.75"},
             "streak": {"value": -1.0, "formatted": "L1"},
             "waiverPosition": 9},
            {"id": 643462, "name": "Tua in the Pink",
             "recordOverall": {"wins": 3, "losses": 5, "formatted": "3-5"},
             "pointsFor": {"value": 983.25},
             "pointsAgainst": {"value": 936.95},
             "waiverPosition": 5},
        ]}],
    })

    def side_effect(url, **kwargs):
        if "FetchLeagueRosters" in url:
            return rosters
        if "FetchLeagueStandings" in url:
            return standings
        raise ProviderUnavailableError("Fleaflicker is temporarily unavailable.")

    mock_get.side_effect = side_effect
    provider = FleaflickerProvider()
    provider._canonical_map = lambda *a, **k: {}
    provider._build_name_index = lambda: {}
    result = {r["roster_id"]: r for r in provider.get_rosters("92916", 2026)}
    sparty = result[1020439]["settings"]
    assert (sparty["wins"], sparty["losses"], sparty["ties"]) == (5, 3, 0)
    assert sparty["fpts"] == 898 and sparty["fpts_decimal"] == 30
    assert sparty["fpts_against"] == 790 and sparty["fpts_against_decimal"] == 75
    assert sparty["waiver_position"] == 9
    tua = result[643462]["settings"]
    assert (tua["wins"], tua["losses"]) == (3, 5)
    assert tua["fpts"] == 983 and tua["fpts_decimal"] == 25


def _division_standings():
    """Standings payload with two named divisions (92916 shape)."""
    def team(tid, name, wins):
        return {
            "id": tid, "name": name,
            "recordOverall": {"wins": wins, "losses": 8 - wins},
            "pointsFor": {"value": 900.0}, "pointsAgainst": {"value": 800.0},
            "waiverPosition": 1,
        }

    return {
        "league": {"id": 92916, "name": "All American All Star League",
                   "size": 4},
        "season": 2026,
        "divisions": [
            {"name": "East", "teams": [team(1, "Owls", 6), team(2, "Bears", 4)]},
            {"name": "West", "teams": [team(3, "Foxes", 5), team(4, "Wolves", 3)]},
        ],
    }


def test_get_rosters_stamps_divisions_from_standings(monkeypatch):
    # Division play lives only in the standings divisions[] grouping;
    # rosters must carry it or the standings page renders flat.
    provider = FleaflickerProvider()

    def fake_call(method, *args, **kwargs):
        if method == "FetchLeagueRosters":
            return {"rosters": [
                {"team": {"id": tid}, "players": []} for tid in (1, 2, 3, 4)
            ]}
        if method == "FetchLeagueStandings":
            return _division_standings()
        if method == "FetchRoster":
            return {"groups": []}
        raise AssertionError(method)

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {})
    monkeypatch.setattr(provider, "_build_name_index", lambda *a, **k: {})
    rosters = {r["roster_id"]: r for r in provider.get_rosters("92916", 2026)}
    assert rosters[1]["settings"]["division"] == 1
    assert rosters[2]["settings"]["division"] == 1
    assert rosters[3]["settings"]["division"] == 2
    assert rosters[4]["settings"]["division"] == 2
    assert rosters[1]["metadata"]["division_name"] == "East"
    assert rosters[4]["metadata"]["division_name"] == "West"


def test_get_league_exposes_division_count_and_names(monkeypatch):
    provider = FleaflickerProvider()

    def fake_call(method, *args, **kwargs):
        if method == "FetchLeagueRules":
            return {"rosterPositions": []}
        return _division_standings()

    monkeypatch.setattr(provider, "_call", fake_call)
    league = provider.get_league("92916", 2026)
    assert league["settings"]["divisions"] == 2
    assert league["metadata"]["provider"] == "fleaflicker"
    assert league["metadata"]["division_1"] == "East"
    assert league["metadata"]["division_2"] == "West"


def test_flat_standings_stay_division_free(monkeypatch):
    # A single unnamed bucket is NOT division play (every existing
    # Fleaflicker fixture has this shape): no settings/metadata keys.
    provider = FleaflickerProvider()
    flat = {
        "league": {"id": 14153, "name": "Dynasty", "size": 2},
        "season": 2026,
        "divisions": [{"teams": [
            {"id": 1, "name": "Owls",
             "recordOverall": {"wins": 5, "losses": 3},
             "pointsFor": {"value": 900.0}, "pointsAgainst": {"value": 800.0}},
            {"id": 2, "name": "Bears",
             "recordOverall": {"wins": 4, "losses": 4},
             "pointsFor": {"value": 850.0}, "pointsAgainst": {"value": 810.0}},
        ]}],
    }

    def fake_call(method, *args, **kwargs):
        if method == "FetchLeagueRules":
            return {"rosterPositions": []}
        if method == "FetchLeagueRosters":
            return {"rosters": [
                {"team": {"id": 1}, "players": []},
                {"team": {"id": 2}, "players": []},
            ]}
        if method == "FetchRoster":
            return {"groups": []}
        return flat

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_canonical_map", lambda *a, **k: {})
    monkeypatch.setattr(provider, "_build_name_index", lambda *a, **k: {})
    league = provider.get_league("14153", 2026)
    assert "divisions" not in league["settings"]
    assert "division_1" not in league["metadata"]
    for roster in provider.get_rosters("14153", 2026):
        assert "division" not in roster["settings"]
        assert "division_name" not in roster["metadata"]


def test_boxscore_diminutive_starter_resolves_instead_of_blank_slot(monkeypatch):
    """Week 9, league 92916: Spartyhater's RB2 rendered as a blank 0.0 row
    because Fleaflicker's "Kenny Gainwell" never matched the index's
    "Kenneth Gainwell", leaving a "0" placeholder in the starters list."""
    provider = FleaflickerProvider()
    payloads = {
        "FetchLeagueScoreboard": {"games": [{
            "id": 77, "home": {"id": 1}, "away": {"id": 2},
            "homeScore": {"score": {"value": 0}},
            "awayScore": {"score": {"value": 0}},
        }]},
        "FetchLeagueBoxscore": {"lineups": [{"group": "START", "slots": [
            {"position": {"label": "RB", "group": "START"},
             "home": {"proPlayer": {"id": 16480, "nameFull": "Kenny Gainwell",
                                    "position": "RB",
                                    "proTeamAbbreviation": "TB"}},
             "away": {"proPlayer": {"id": 11, "nameFull": "Breece Hall",
                                    "position": "RB",
                                    "proTeamAbbreviation": "NYJ"}}},
        ]}]},
        "FetchLeagueRosters": {"rosters": [
            {"team": {"id": 1}, "players": [
                {"proPlayer": {"id": 16480, "nameFull": "Kenny Gainwell",
                               "position": "RB", "proTeamAbbreviation": "TB"}},
            ]},
            {"team": {"id": 2}, "players": [
                {"proPlayer": {"id": 11, "nameFull": "Breece Hall",
                               "position": "RB", "proTeamAbbreviation": "NYJ"}},
            ]},
        ]},
    }
    monkeypatch.setattr(provider, "_call", lambda method, *a, **k: payloads[method])
    monkeypatch.setattr(provider, "_build_name_index", lambda: {
        "kenneth gainwell": [("RB", "TB", "7567")],
        "breece hall": [("RB", "NYJ", "breece")],
    })
    rows = provider.get_matchups("14153", 2026, 1)
    home = next(r for r in rows if r["roster_id"] == 1)
    assert home["starters"] == ["7567"]


def _boxscore_lineups(home_entry):
    return [{"group": "START", "slots": [
        {"position": {"label": "WR", "group": "START"}, "home": home_entry},
    ]}]


def _pro(pid, name="Zay Flowers"):
    return {"id": pid, "nameFull": name, "position": "WR",
            "proTeamAbbreviation": "BAL"}


def test_boxscore_zero_score_without_value_is_zero_not_unavailable():
    """Real-shape regression (Week 8 2026, league 92916).

    Protobuf omits zero-valued fields, so a player who scored exactly 0.0
    (Flowers: 0 catches on 5 targets; Folk: 0-for-1 FG) arrives with
    viewingActualPoints {"formatted": "0"} and no numeric value. Reading
    only the value marked the score unavailable, and the Lineup Lab then
    withheld the whole team-week as "Incomplete scoring data".
    """
    provider = FleaflickerProvider()
    entry = {"proPlayer": _pro(17595),
             "viewingActualPoints": {"formatted": "0"},
             "requestedGames": [{"game": {"status": "FINAL_SCORE"},
                                 "pointsActual": {"formatted": "0"}}]}
    out = provider._starters_from_boxscore(
        _boxscore_lineups(entry), "home", {"17595": "9997"}, {})
    assert out["players_points"] == {"9997": 0.0}
    assert out["unavailable_points"] == []


def test_boxscore_bye_player_is_zero_not_unavailable():
    """A bye player's entry has no points object; requestedGames flags
    isBye instead. His score for the week is 0.0 (his team's official
    total reconciles only that way), not missing data."""
    provider = FleaflickerProvider()
    entry = {"proPlayer": _pro(20001, "Jaxson Dart"),
             "requestedGames": [{"isBye": True, "stats": []}]}
    out = provider._starters_from_boxscore(
        _boxscore_lineups(entry), "home", {"20001": "12508"}, {})
    assert out["players_points"] == {"12508": 0.0}
    assert out["unavailable_points"] == []


def test_boxscore_dash_score_counts_zero_only_when_game_final():
    provider = FleaflickerProvider()
    base = {"proPlayer": _pro(17625, "Tank Bigsby"),
            "viewingActualPoints": {"formatted": "—"}}
    final = dict(base, requestedGames=[{
        "game": {"status": "FINAL_SCORE"}, "pointsActual": {"formatted": "—"}}])
    out = provider._starters_from_boxscore(
        _boxscore_lineups(final), "home", {"17625": "9225"}, {})
    assert out["players_points"] == {"9225": 0.0}

    scheduled = dict(base, requestedGames=[{
        "game": {"status": "SCHEDULED"}, "pointsActual": {"formatted": "—"}}])
    out = provider._starters_from_boxscore(
        _boxscore_lineups(scheduled), "home", {"17625": "9225"}, {})
    assert out["players_points"] == {}
    assert out["unavailable_points"] == ["9225"]


def test_boxscore_numeric_value_still_wins_over_formatted():
    provider = FleaflickerProvider()
    entry = {"proPlayer": _pro(17595),
             "viewingActualPoints": {"value": 19.8, "formatted": "19.8"}}
    out = provider._starters_from_boxscore(
        _boxscore_lineups(entry), "home", {"17595": "9997"}, {})
    assert out["players_points"] == {"9997": 19.8}
    assert out["unavailable_points"] == []


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_optional_methods_use_shorter_timeout(mock_get):
    mock_get.return_value = response({"rows": []})
    FleaflickerProvider()._call("FetchLeagueDraftBoard", "92916", 2026)
    assert mock_get.call_args.kwargs["timeout"] == (3, 6)
    mock_get.return_value = response({"league": {"id": 92916}})
    FleaflickerProvider()._call("FetchLeagueStandings", "92916", 2026)
    assert mock_get.call_args.kwargs["timeout"] == (5, 20)


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_canonical_map_warns_once_and_returns_empty_on_outage(mock_get, caplog):
    import logging
    mock_get.side_effect = ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
    provider = FleaflickerProvider()
    provider._build_name_index = lambda: {}
    with caplog.at_level(logging.WARNING, logger="dashboard_services.providers.fleaflicker_api"):
        assert provider._canonical_map("92916", 2026) == {}
        assert provider._canonical_map("92916", 2026) == {}
        assert provider._canonical_map("92916", 2025) == {}
    warnings = [r for r in caplog.records if "player crosswalk unavailable" in r.getMessage()]
    assert len(warnings) == 1
    assert mock_get.call_count == 1


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_get_transactions_returns_empty_on_outage_without_raising(mock_get):
    mock_get.side_effect = ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
    provider = FleaflickerProvider()
    provider._canonical_map = lambda *a, **k: {}
    provider._build_name_index = lambda: {}
    assert provider.get_transactions("92916", 2026, 1) == []
    assert provider.get_transactions("92916", 2026, 2) == []
    assert provider.get_transactions("92916", 2025, 1) == []
    tx_calls = [c for c in mock_get.call_args_list if "FetchLeagueTransactions" in c.args[0]]
    assert len(tx_calls) == 1


def test_request_get_retries_timeout_then_succeeds(monkeypatch):
    """A single transient timeout is retried; the blip does not surface."""
    import requests
    import dashboard_services.providers.fleaflicker_api as flea
    monkeypatch.setattr(flea, "_TRANSIENT_RETRY_SLEEP", 0)
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.Timeout("timed out")
        return response({"ok": True})

    monkeypatch.setattr(requests, "get", fake_get)
    result = flea._request_get("https://www.fleaflicker.com/api/FetchLeagueStandings")
    assert result.json() == {"ok": True}
    assert calls["n"] == 2


def test_request_get_raises_after_retry_exhausted(monkeypatch):
    """A genuine outage still fails fast after the retry budget is spent."""
    import requests
    import dashboard_services.providers.fleaflicker_api as flea
    monkeypatch.setattr(flea, "_TRANSIENT_RETRY_SLEEP", 0)
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        raise requests.ConnectionError("dropped")

    monkeypatch.setattr(requests, "get", fake_get)
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        flea._request_get("https://www.fleaflicker.com/api/FetchLeagueStandings")
    assert calls["n"] == 2


def test_request_get_does_not_retry_non_transient_error(monkeypatch):
    """Non-transient request errors surface immediately without a retry."""
    import requests
    import dashboard_services.providers.fleaflicker_api as flea
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        raise requests.TooManyRedirects("redirect loop")

    monkeypatch.setattr(requests, "get", fake_get)
    with pytest.raises(ProviderUnavailableError, match="invalid response"):
        flea._request_get("https://www.fleaflicker.com/api/FetchLeagueStandings")
    assert calls["n"] == 1


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_call_retries_server_error_then_succeeds(mock_get, monkeypatch):
    """A brief upstream 500 is retried once instead of 503ing the page."""
    import dashboard_services.providers.fleaflicker_api as flea
    monkeypatch.setattr(flea, "_TRANSIENT_RETRY_SLEEP", 0)
    mock_get.side_effect = [
        response({"error": "boom"}, status=500),
        response({"league": {"id": 14153, "name": "Dynasty", "size": 2}, "divisions": []}),
    ]
    out = FleaflickerProvider()._call("FetchLeagueStandings", "14153", 2026)
    assert mock_get.call_count == 2
    assert out["league"]["name"] == "Dynasty"


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_call_raises_after_server_error_retry_exhausted(mock_get, monkeypatch):
    import dashboard_services.providers.fleaflicker_api as flea
    monkeypatch.setattr(flea, "_TRANSIENT_RETRY_SLEEP", 0)
    mock_get.return_value = response({"error": "boom"}, status=500)
    with pytest.raises(ProviderUnavailableError, match="temporarily unavailable"):
        FleaflickerProvider()._call("FetchLeagueStandings", "14153", 2026)
    assert mock_get.call_count == 2


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_call_does_not_retry_not_found(mock_get):
    """Client errors (404) are not retried: retrying cannot help."""
    from dashboard_services.providers.base import LeagueNotFoundError
    mock_get.return_value = response({"error": "not found"}, status=404)
    with pytest.raises(LeagueNotFoundError):
        FleaflickerProvider()._call("FetchLeagueStandings", "14153", 2026)
    assert mock_get.call_count == 1


def _html_403_response():
    resp = Mock(status_code=403, headers={"Content-Type": "text/html"}, cookies={})
    resp.text = "<html><body>Access Denied</body></html>"
    return resp


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_waf_403_does_not_trip_host_breaker(mock_get):
    """A method-specific edge/WAF block (HTML 403 on one method while others
    succeed) must not poison the host-wide breaker and take down every method."""
    import dashboard_services.providers.fleaflicker_api as flea
    mock_get.return_value = _html_403_response()
    with pytest.raises(ProviderUnavailableError):
        FleaflickerProvider()._call("FetchLeagueScoreboard", "92916", 2026, ttl=0)
    # The per-key failure is cached, but the host breaker must stay clear.
    flea._raise_if_host_down(None)


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_5xx_still_trips_host_breaker(mock_get):
    import dashboard_services.providers.fleaflicker_api as flea
    mock_get.return_value = response("", status=500)
    with pytest.raises(ProviderUnavailableError):
        FleaflickerProvider()._call("FetchLeagueScoreboard", "92916", 2026, ttl=0)
    with pytest.raises(ProviderUnavailableError):
        flea._raise_if_host_down(None)


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_network_failure_still_trips_host_breaker(mock_get):
    import dashboard_services.providers.fleaflicker_api as flea
    mock_get.side_effect = ProviderUnavailableError("Fleaflicker is temporarily unavailable.")
    with pytest.raises(ProviderUnavailableError):
        FleaflickerProvider()._call("FetchLeagueScoreboard", "92916", 2026, ttl=0)
    with pytest.raises(ProviderUnavailableError):
        flea._raise_if_host_down(None)
