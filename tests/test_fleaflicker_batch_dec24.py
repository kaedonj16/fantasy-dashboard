"""Fleaflicker batch fixes (2026-12-24, league 92916, Week 16 semifinal).

Live findings from the Thursday check, one regression test each:

1. Dashboard team_stats folded the finalized PLAYOFF quarterfinal
   into the record/PF (feed 8-6 / PF 1,751.85 showed as 9-6 / 1,877),
   and the matchup header showed site-summed phantom scores
   (122-123) for a game the feed had 0-0 with provider projections
   132.20 / 124.46.
2. Lineup Lab opponent labels came from a wrong-season schedule
   slate (2025 Week 16 opponents on 2026 Week 16 rows).
3. Waivers proposed the starting TE (Kincaid) as the drop for every
   top add, and found no QB at any horizon in a Superflex league
   (Will Howard, a projected starter, was below/absent from the
   value table the candidates are enumerated from).
4. Trade Hub pitched Caleb Williams for Moore + Harvey + Kincaid
   with no QB back to Goodfellas, whose keeper QB Maye is OUT --
   Maye satisfied their QB2 minimum on value alone -- and the Trade
   page header read "PO 0.0%" during the semifinal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("pandas")
pytest.importorskip("numpy")


# ── 1a. team_stats stop at the regular-season boundary ─────────────

def _users_rosters(n=4):
    users = [{
        "user_id": f"u{i}", "display_name": f"Owner{i}",
        "username": f"owner{i}", "metadata": {"team_name": f"Team {i}"},
    } for i in range(1, n + 1)]
    rosters = [{
        "roster_id": i, "owner_id": f"u{i}",
        "metadata": {"team_name": f"Team {i}"},
        "settings": {"wins": 0, "losses": 0, "fpts": 0, "fpts_decimal": 0},
        "players": [f"p{i}_{j}" for j in range(15)],
        "starters": [f"p{i}_{j}" for j in range(9)],
    } for i in range(1, n + 1)]
    return users, rosters


def _players(n=4):
    return {
        f"p{i}_{j}": {"name": f"Player {i}-{j}", "pos": "RB",
                      "team": "BUF", "full_name": f"Player {i}-{j}",
                      "position": "RB"}
        for i in range(1, n + 1) for j in range(15)
    }


def _matchups_4(platform, league_id, week, season, **k):
    rows = []
    for mid, (a, b) in enumerate([(1, 2), (3, 4)], start=1):
        for rid in (a, b):
            rows.append({
                "roster_id": rid, "matchup_id": mid,
                "points": float(90 + rid * 3 + week),
                "starters": [f"p{rid}_{j}" for j in range(9)],
                "players": [f"p{rid}_{j}" for j in range(15)],
                "players_points": {f"p{rid}_{j}": 5.0 for j in range(9)},
            })
    return rows


def test_build_tables_records_stop_at_regular_season(monkeypatch):
    import dashboard_services.api as api_mod
    import dashboard_services.matchups as matchups_mod
    import dashboard_services.service as service

    users, rosters = _users_rosters()
    monkeypatch.setattr(service, "get_matchups", _matchups_4)
    monkeypatch.setattr(
        service, "get_nfl_state",
        lambda: {"season": 2026, "season_type": "regular",
                 "week": 17, "leg": 17})
    monkeypatch.setattr(service, "team_avatar", lambda *a, **k: None)
    monkeypatch.setattr(matchups_mod, "get_matchups", _matchups_4)
    monkeypatch.setattr(matchups_mod, "get_users", lambda *a, **k: users)
    monkeypatch.setattr(matchups_mod, "get_rosters", lambda *a, **k: rosters)
    monkeypatch.setattr(matchups_mod, "get_league_settings",
                        lambda: {"playoff_week_start": 15})
    monkeypatch.setattr(api_mod, "get_league_settings",
                        lambda: {"playoff_week_start": 15})

    _df, stats, _rm = service.build_tables(
        league_id="L1", max_week=16, players=_players(), users=users,
        rosters=rosters, season=2026, platform="sleeper")
    by_owner = {r["owner"]: r for _, r in stats.iterrows()}
    # Team 2 outscores Team 1 every week (96+w vs 93+w). Through the
    # week-15 playoff start the regular season is 14 games; weeks 15
    # and 16 are playoff games and must not move the record or PF.
    assert by_owner["Team 2"]["Wins"] == 14
    assert by_owner["Team 2"]["G"] == 14
    assert by_owner["Team 1"]["Wins"] == 0
    assert by_owner["Team 1"]["G"] == 14


# ── 2. Schedule season integrity ───────────────────────────────────

def test_schedule_for_season_drops_wrong_season_rows():
    from utils.data_cache import _schedule_for_season
    rows = [
        {"gameID": "20251225_BUF@CLE", "season": "2025",
         "away": "BUF", "home": "CLE"},
        {"gameID": "20261225_BUF@DEN", "season": "2026",
         "away": "BUF", "home": "DEN"},
        {"gameID": "noseason", "away": "TEN", "home": "LV"},
    ]
    out = _schedule_for_season(rows, 2026)
    assert [g["gameID"] for g in out] == ["20261225_BUF@DEN", "noseason"]


def test_load_week_sched_hides_wrong_season_file(tmp_path, monkeypatch):
    import json

    import utils.data_cache as dc
    path = tmp_path / "schedule_s2026_w16.json"
    path.write_text(json.dumps([
        {"gameID": "20251225_KC@TEN", "season": "2025",
         "away": "KC", "home": "TEN"},
    ]))
    monkeypatch.setattr(dc, "path_week_schedule",
                        lambda season, week: str(path))
    # A wholly wrong-season file yields NO opponent labels, not the
    # 2025 Week 16 slate (KC@TEN was the phantom TEN label).
    assert dc.load_week_sched(2026, 16) == []


# ── 3a. Scarce-position starters are not generic drops ─────────────

def test_scarce_position_starter_ids_picks_best_qb_and_te():
    from utils.waivers import scarce_position_starter_ids
    positions = {
        "mccarthy": "QB", "rattler": "QB", "slovis": "QB",
        "kincaid": "TE", "taylor": "TE", "cmc": "RB",
    }
    weekly = [{
        "mccarthy": 17.8, "rattler": 20.5, "slovis": 0.4,
        "kincaid": 5.2, "taylor": 4.2, "cmc": 14.8,
    }]
    out = scarce_position_starter_ids(
        list(positions), positions, weekly)
    assert out == {"rattler", "kincaid"}


def test_kdef_drop_pool_orders_on_real_projections():
    from routes.waiver_bp import _kdef_drop_pool
    viewer_active = ["kincaid", "slovis", "cmc"]
    viewer_pos = {"kincaid": "TE", "slovis": "QB", "cmc": "RB"}
    # With forward projections fetched for the whole roster, the
    # weakest drop is the 0.4-point bench QB, not the starting TE.
    fwd = {"kincaid": 5.2, "slovis": 0.4, "cmc": 14.8}
    pool = _kdef_drop_pool(viewer_active, viewer_pos, fwd)
    assert pool[0]["player_id"] == "slovis"


# ── 4a. An OUT keeper QB cannot satisfy the partner QB2 minimum ────

_MAYE = {"id": "maye", "player_id": "maye", "name": "Drake Maye",
         "position": "QB", "value": 1200.0, "injury_status": "Out"}
_CALEB = {"id": "caleb", "player_id": "caleb", "name": "Caleb Williams",
          "position": "QB", "value": 900.0}
_WARD = {"id": "ward", "player_id": "ward", "name": "Cam Ward",
         "position": "QB", "value": 600.0}
_MENDOZA = {"id": "mendoza", "player_id": "mendoza",
            "name": "Fernando Mendoza", "position": "QB", "value": 300.0}


def test_out_qb_is_not_startable_on_value_alone():
    from dashboard_services.trade_partner_checks import player_startable
    # No projections layer at all: the value bar (QB 500) would clear
    # Maye without the ruled-out leg.
    assert player_startable(_MAYE, None, None, {"QB": 500.0}) is False
    assert player_startable(_CALEB, None, None, {"QB": 500.0}) is True


def test_caleb_package_without_qb_back_fails_viability():
    from dashboard_services.trade_partner_checks import evaluate_package
    send = [
        {"id": "moore", "player_id": "moore", "name": "DJ Moore",
         "position": "WR", "value": 700.0},
        {"id": "harvey", "player_id": "harvey", "name": "RJ Harvey",
         "position": "RB", "value": 650.0},
        {"id": "kincaid", "player_id": "kincaid", "name": "Dalton Kincaid",
         "position": "TE", "value": 550.0},
    ]
    ev = evaluate_package(
        partner_players=[_CALEB, _MAYE, _WARD, _MENDOZA],
        viewer_players=[],
        send=send,
        receive=[_CALEB],
        requirements={"QB": 2, "RB": 2, "WR": 2, "TE": 1},
        role_states=None, projections=None,
        value_bars={"QB": 500.0, "RB": 350.0, "WR": 350.0, "TE": 200.0},
        is_dynasty_or_keeper=True,
    )
    # Post-trade the partner's only startable QB is Ward: Maye is OUT.
    assert ev["viable"] is False
    assert ev["shortfalls"].get("QB") == {"have": 1, "need": 2}
    assert "Leaves them without a second QB" in ev["notes"]


# ── 4b. Playoff-make odds are settled once the playoffs start ──────

def _po_ctx(seed):
    return {
        "current_week": 16,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 6},
        "standings_map": {"643462": seed},
        "rosters": [{"roster_id": i} for i in range(1, 13)],
    }


def test_trade_sim_po_is_100_for_a_team_in_the_semifinal():
    from dashboard_services.archetype_engine import _acquire_sim_state
    _state, _odds, _ppg, _pos, _rp, pct = _acquire_sim_state(
        _po_ctx(6), "fleaflicker", "92916", 2026, "643462")
    assert pct == 100.0


def test_trade_sim_po_is_0_for_a_team_that_missed():
    from dashboard_services.archetype_engine import _acquire_sim_state
    _state, _odds, _ppg, _pos, _rp, pct = _acquire_sim_state(
        _po_ctx(9), "fleaflicker", "92916", 2026, "643462")
    assert pct == 0.0
