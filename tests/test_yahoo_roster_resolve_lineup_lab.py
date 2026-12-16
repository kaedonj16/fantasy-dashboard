"""Lineup Lab guest owner label under a shared Yahoo owner guid.

Both rosters carry the caller's guid as owner_id; the guest sits on the
rival roster. The label must be the RIVAL manager (resolved by roster_id),
not the first user in the list who happens to share the guid.
"""
import pytest

import data_building.lineup_lab as lab_mod
import data_building.player_distributions as pd_mod
import utils.fantasy_scoring as fs_mod
import utils.utils as utils_mod
import dashboard_services.platform_api as platform_api_mod

pytest.importorskip("flask")
yahoo_api = pytest.importorskip("dashboard_services.providers.yahoo_api")

GUID = "caller-guid-1307110"
PROJ = {"1": 22.5, "2": 18.0, "3": 16.9, "4": 14.2, "5": 9.0,
        "6": 12.0, "7": 3.0, "8": 8.0, "9": 20.0, "10": 15.0}
POS = {"1": "QB", "2": "RB", "3": "WR", "4": "WR", "5": "TE",
       "6": "RB", "7": "K", "8": "DEF", "9": "QB", "10": "RB"}
TEAM = {"1": "LAR", "2": "DET", "3": "LAR", "4": "CIN", "5": "KC",
        "6": "SF", "7": "DAL", "8": "BUF", "9": "BUF", "10": "MIA"}
STARTERS = {1: ["1", "2", "3", "5", "6", "7", "8"], 4: ["9", "10"]}
PLAYERS = {1: ["1", "2", "3", "4", "5", "6", "7", "8"], 4: ["9", "10"]}


def _team_entry(team_id, points):
    return {"team": [
        [{"team_key": f"461.l.99.t.{team_id}"},
         {"team_id": str(team_id)},
         {"name": f"Team {team_id}"}],
        {"team_points": {"coverage_type": "week", "week": "4",
                         "total": str(points)}},
    ]}


def _scoreboard_raw():
    matchups = {"count": 1, "0": {"matchup": {
        "week": "4",
        "teams": {"count": 2,
                  "0": _team_entry(1, "10.0"),
                  "1": _team_entry(4, "20.0")},
    }}}
    return {"fantasy_content": {"league": [
        {"league_key": "461.l.99", "current_week": "4"},
        {"scoreboard": {"week": "4", "0": {"matchups": matchups}}},
    ]}}


def _hydrate(access_token, league_key, week, rows):
    for row in rows:
        rid = row["roster_id"]
        row["starters"] = list(STARTERS[rid])
        row["players"] = list(PLAYERS[rid])
        row["players_points"] = {}
        row["starters_points"] = [None] * len(STARTERS[rid])


def _ctx():
    return {
        "current_week": 4,
        "rosters": [
            {"roster_id": 1, "owner_id": GUID, "league_id": "99",
             "metadata": {"team_name": "My Yahoo Team"},
             "players": list(PLAYERS[1]), "reserve": [], "taxi": None},
            {"roster_id": 4, "owner_id": GUID, "league_id": "99",
             "metadata": {"team_name": "Yahoo Rivals"},
             "players": list(PLAYERS[4]), "reserve": [], "taxi": None},
        ],
        "users": [
            {"user_id": GUID, "roster_id": 1,
             "display_name": "Viewer Manager", "username": "viewer_mgr"},
            {"user_id": GUID, "roster_id": 4,
             "display_name": "Rival Manager", "username": "rival_mgr"},
        ],
        "players_index": {
            pid: {"position": POS[pid], "pos": POS[pid], "team": TEAM[pid],
                  "full_name": f"Player {pid}", "injury_status": ""}
            for pid in PROJ
        },
        "players": {},
        "roster_positions": ["QB", "RB", "WR", "TE", "FLEX", "K", "DEF",
                             "BN", "BN"],
        "raw_scoring_settings": {},
        "scoring_settings": {},
    }


def _profiles(requests, season, week):
    out = {}
    for req in requests:
        pid = str(req["player_id"])
        mean = float(req["mean"])
        out[pid] = {"player_id": pid, "pos": req["pos"], "mean": mean,
                    "std": round(2.0 + 0.42 * mean, 2), "skew_alpha": 2.0,
                    "dud_risk": 0.0, "n_games": 3.0, "factors": {}}
    return out


@pytest.fixture
def yahoo_mocks(monkeypatch):
    monkeypatch.setattr(pd_mod, "build_profiles", _profiles)
    monkeypatch.setattr(pd_mod, "correlation_pairs",
                        lambda pids, season, ctx=None: {})
    monkeypatch.setattr(utils_mod, "load_week_projection",
                        lambda season, week: {})
    monkeypatch.setattr(utils_mod, "load_week_sched", lambda season, week: [
        {"home": "LAR", "away": "SF", "gameDate": "2026-09-27"},
        {"home": "DET", "away": "KC", "gameDate": "2026-09-27"},
        {"home": "CIN", "away": "MIA", "gameDate": "2026-09-27"},
        {"home": "DAL", "away": "BUF", "gameDate": "2026-09-28"},
    ])
    monkeypatch.setattr(fs_mod, "weekly_projection_points",
                        lambda raw, pid, scoring, pos="": PROJ.get(str(pid)))
    monkeypatch.setattr(platform_api_mod, "_yahoo_token", lambda *a, **k: "tok")
    monkeypatch.setattr(yahoo_api, "_yahoo_get", lambda *a, **k: _scoreboard_raw())
    monkeypatch.setattr(yahoo_api, "_league_key_for_season",
                        lambda *a, **k: "461.l.99")
    monkeypatch.setattr(yahoo_api, "_hydrate_yahoo_matchup_lineups", _hydrate)


def test_guest_owner_label_is_rival_manager_not_first_shared_guid_user(yahoo_mocks):
    data = lab_mod.build_lineup_lab_payload(
        ctx=_ctx(), league_id="99", viewer_roster_id=1,
        season=2026, week=4, platform="yahoo", guest_pids=["9"])
    guests = {g["player_id"]: g for g in data.get("guests") or []}
    assert guests["9"]["owner_label"] == "Rival Manager"
