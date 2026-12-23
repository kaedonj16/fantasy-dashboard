"""Site-knowledge iteration 5 (2026-12-10, Fleaflicker league 92916).

Eight gaps found live against Tua in the Pink (7-6, 6th, PF 1,622.8,
Week 14 at Chargers Bolt up, win-and-in), one regression test each:

1. Dashboard / Standings / Portfolio / Front Office each read a
   different record snapshot (5-6, 6-6, 7-6 in one visit).
2. Lineup Lab named a phantom opponent "FREEDOMRIDER" (the opposing
   owner's account handle) instead of Chargers Bolt up.
3. Playoff Odds labeled the team "Clinched" at 7-6 with a week left;
   the PF tiebreak was held constant, so no chaser could ever pass.
4. Trade Hub residuals: Kyren the give in 5 of 7 suggestions, no
   Caleb package constructible, no keeper-legality surface.
5. Front Office / waivers pitched Spencer Rattler (14.73) as starting
   over J.J. McCarthy (16.46) and Joe Milton (17.21).
6. Advise swapped in players the Lab rated lower on projections.
7. Dashboard Next Steps said "all set" while the Front Office brief
   carried open items.
8. The #1 waiver card read "Rattler 17.7 proj vs NYJ"; the Saints
   played Carolina that week, and the maps were anchored on the NFL
   week instead of the league's week.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("pandas")


# ── 1. One record truth: freshest snapshot wins whole, stale stamps ──

def _record_ctx():
    """The live shape: standings_map frozen at 5-6 / PF 1,366 while the
    roster settings carry the true 7-6 / PF 1,622.8."""
    return {
        "current_week": 14,
        "standings_map": {
            "7": {"wins": 5, "losses": 6, "ties": 0, "pf": 1366.0,
                  "pa": 1300.0},
        },
        "rosters": [
            {"roster_id": 7, "owner_id": "7",
             "settings": {"wins": 7, "losses": 6, "ties": 0,
                          "fpts": 1622, "fpts_decimal": 80,
                          "fpts_against": 1400, "fpts_against_decimal": 0}},
            {"roster_id": 8, "owner_id": "8",
             "settings": {"wins": 6, "losses": 7, "ties": 0,
                          "fpts": 1300, "fpts_decimal": 0,
                          "fpts_against": 1500, "fpts_against_decimal": 0}},
        ],
    }


def test_record_comes_whole_from_the_freshest_snapshot():
    from dashboard_services.ai.context_builders import (
        _record_pf_pa_for_roster,
    )
    record, pf, _pa = _record_pf_pa_for_roster(_record_ctx(), "7")
    # Never the blend (stale 5 wins with fresh 6 losses): the whole
    # record is the 13-game settings snapshot.
    assert record == "7-6"
    assert pf == pytest.approx(1622.8)


def test_portfolio_record_never_blends_snapshots():
    from dashboard_services.ai.context_builders import (
        portfolio_record_and_rank,
    )
    ctx = _record_ctx()
    roster = ctx["rosters"][0]
    wins, losses, ties, pf, _rank = portfolio_record_and_rank(ctx, "7", roster)
    assert (wins, losses, ties) == (7, 6, 0)
    assert pf == pytest.approx(1622.8)


def test_record_stamp_marks_a_stale_snapshot_and_only_a_stale_one():
    from dashboard_services.ai.context_builders import record_stamp
    stale = _record_ctx()
    stale["standings_map"] = {
        "7": {"wins": 6, "losses": 6, "ties": 0, "pf": 1500.0, "pa": 1400.0},
    }
    stale["rosters"][0]["settings"] = {
        "wins": 6, "losses": 6, "ties": 0, "fpts": 1500, "fpts_decimal": 0,
        "fpts_against": 1400, "fpts_against_decimal": 0}
    # 12 games of data in a Week 14 league: stamped, not current.
    assert record_stamp(stale, "7") == "through Week 12"
    # 13 games in Week 14 is the current record: no stamp.
    assert record_stamp(_record_ctx(), "7") is None


# ── 2. Lineup Lab opponent: team name, never the owner's handle ──────

_LAB_PROJ = {"1": 22.5, "2": 18.0, "3": 16.9, "4": 14.2, "5": 9.0,
             "6": 12.0, "7": 3.0, "8": 8.0, "9": 20.0, "10": 15.0}
_LAB_POS = {"1": "QB", "2": "RB", "3": "WR", "4": "WR", "5": "TE",
            "6": "RB", "7": "K", "8": "DEF", "9": "QB", "10": "RB"}
_LAB_TEAM = {"1": "LAR", "2": "DET", "3": "LAR", "4": "CIN", "5": "KC",
             "6": "SF", "7": "DAL", "8": "BUF", "9": "BUF", "10": "MIA"}


def _lab_ctx():
    return {
        "current_week": 14,
        "rosters": [
            {"roster_id": 101, "owner_id": "101", "league_id": "92916",
             "metadata": {"team_name": "Tua in the Pink"},
             "players": ["1", "2", "3", "4", "5", "6", "7", "8"],
             "starters": ["1", "2", "3", "5", "6", "7", "8"],
             "reserve": [], "taxi": []},
            {"roster_id": 202, "owner_id": "202", "league_id": "92916",
             "metadata": {"team_name": "Chargers Bolt up"},
             "players": ["9", "10"], "starters": ["9", "10"],
             "reserve": [], "taxi": []},
        ],
        # The Fleaflicker owner record: the account handle, not a team.
        "users": [{"user_id": "202", "display_name": "FREEDOMRIDER",
                   "username": "FREEDOMRIDER"}],
        "players_index": {
            pid: {"position": _LAB_POS[pid], "pos": _LAB_POS[pid],
                  "team": _LAB_TEAM[pid], "full_name": f"Player {pid}",
                  "injury_status": ""}
            for pid in _LAB_PROJ
        },
        "players": {},
        "roster_positions": ["QB", "RB", "WR", "TE", "FLEX", "K", "DEF",
                             "BN", "BN"],
        "raw_scoring_settings": {},
        "scoring_settings": {},
    }


@pytest.fixture
def lab_mocks(monkeypatch):
    import data_building.lineup_lab as lab_mod  # noqa: F401
    import data_building.player_distributions as pd_mod
    import utils.fantasy_scoring as fs_mod
    import utils.utils as utils_mod

    def _profiles(requests, season, week):
        out = {}
        for req in requests:
            pid = str(req["player_id"])
            mean = float(req["mean"])
            out[pid] = {"player_id": pid, "pos": req["pos"], "mean": mean,
                        "std": round(2.0 + 0.42 * mean, 2),
                        "skew_alpha": 2.0, "dud_risk": 0.0, "n_games": 3.0,
                        "factors": {}}
        return out

    monkeypatch.setattr(pd_mod, "build_profiles", _profiles)
    monkeypatch.setattr(pd_mod, "correlation_pairs",
                        lambda pids, season, ctx=None: {})
    monkeypatch.setattr(utils_mod, "load_week_projection",
                        lambda season, week: {})
    monkeypatch.setattr(utils_mod, "load_week_sched",
                        lambda season, week: [
                            {"home": "LAR", "away": "SF"},
                            {"home": "DET", "away": "KC"},
                            {"home": "CIN", "away": "MIA"},
                            {"home": "DAL", "away": "BUF"},
                        ])
    monkeypatch.setattr(fs_mod, "weekly_projection_points",
                        lambda raw, pid, scoring, pos="":
                        _LAB_PROJ.get(str(pid)))


def _lab_matchups(platform, league_id, week, season, **kw):
    return [
        {"roster_id": 101, "matchup_id": 3, "week": 14,
         "starters": ["0"] * 7, "players": [], "players_points": {},
         "starters_points": [None] * 7},
        {"roster_id": 202, "matchup_id": 3, "week": 14,
         "starters": ["0"] * 2, "players": [], "players_points": {},
         "starters_points": [None] * 2},
    ]


def test_lab_opponent_is_the_team_name_not_the_owner_handle(
        monkeypatch, lab_mocks):
    import data_building.lineup_lab as lab_mod
    import dashboard_services.platform_api as platform_api_mod
    monkeypatch.setattr(platform_api_mod, "get_matchups", _lab_matchups)
    data = lab_mod.build_lineup_lab_payload(
        ctx=_lab_ctx(), league_id="92916", viewer_roster_id="101",
        season=2026, week=14, platform="fleaflicker")
    opp = data["opponent"]
    assert opp["missing"] is False
    assert opp["name"] == "Chargers Bolt up"


def test_lab_no_matchup_never_invents_an_opponent(monkeypatch, lab_mocks):
    import data_building.lineup_lab as lab_mod
    import dashboard_services.platform_api as platform_api_mod
    monkeypatch.setattr(platform_api_mod, "get_matchups",
                        lambda platform, league_id, week, season, **kw: [])
    data = lab_mod.build_lineup_lab_payload(
        ctx=_lab_ctx(), league_id="92916", viewer_roster_id="101",
        season=2026, week=14, platform="fleaflicker")
    opp = data["opponent"]
    assert opp["missing"] is True
    assert opp["roster_id"] is None
    assert opp["name"] != "FREEDOMRIDER"


# ── 3. Clinched means mathematically in ──────────────────────────────

def _team(rid, wins, losses, pf):
    return {"roster_id": rid, "wins": wins, "losses": losses, "pf": pf}


def test_exact_mode_pf_cushion_alone_never_clinches():
    from data_building.playoff_scenarios import (
        compute_scenarios, scenario_summary,
    )
    teams = [_team(i, 8, 5, 1500.0) for i in range(1, 8)]
    teams.append(_team(8, 7, 6, 1622.8))   # Tua in the Pink shape
    teams.append(_team(9, 6, 7, 1300.0))   # the chaser, ~320 PF behind
    teams += [_team(i, 3, 10, 900.0) for i in range(10, 13)]
    matchups = {14: [(8, 10), (9, 11), (1, 2), (3, 4), (5, 6), (7, 12)]}
    out = compute_scenarios(teams, matchups, playoff_teams=8)
    assert out["mode"] == "exact"
    entry = out["teams"][8]
    # Lose + chaser wins ties the record at 7 wins; the PF tiebreak is
    # future and variable, so the label cannot be Clinched.
    assert entry["status"] == "alive"
    assert entry["clinch_if_win_next"] is True
    assert scenario_summary(entry) == "Win and you're in"


def test_exact_mode_uncatchable_team_is_clinched():
    from data_building.playoff_scenarios import compute_scenarios
    teams = [_team(1, 10, 3, 1700.0)]
    teams += [_team(i, 7, 6, 1400.0) for i in range(2, 8)]
    teams += [_team(i, 4, 9, 1000.0) for i in range(8, 13)]
    matchups = {14: [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]}
    out = compute_scenarios(teams, matchups, playoff_teams=8)
    assert out["teams"][1]["status"] == "clinched"


def test_bounds_mode_pf_cushion_alone_never_clinches():
    from data_building.playoff_scenarios import compute_scenarios
    teams = [_team(i, 9, 4, 1500.0) for i in range(1, 8)]
    teams.append(_team(8, 7, 6, 1622.8))
    teams.append(_team(9, 6, 7, 1300.0))
    teams += [_team(i, 3, 10, 900.0) for i in range(10, 13)]
    matchups = {
        wk: [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
        for wk in (12, 13, 14)
    }
    out = compute_scenarios(teams, matchups, playoff_teams=8)
    assert out["mode"] == "bounds"
    assert out["teams"][8]["status"] == "alive"


def test_bounds_mode_beyond_reach_on_wins_is_clinched():
    from data_building.playoff_scenarios import compute_scenarios
    teams = [_team(1, 12, 1, 1700.0)]
    teams += [_team(i, 8, 5, 1400.0) for i in range(2, 13)]
    matchups = {
        wk: [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
        for wk in (12, 13, 14)
    }
    out = compute_scenarios(teams, matchups, playoff_teams=8)
    assert out["teams"][1]["status"] == "clinched"


# ── 4. Trade gates and QB-back construction ──────────────────────────

def _p(pid, name, pos, value):
    return {"player_id": pid, "id": pid, "name": name,
            "position": pos, "value": value}


def test_gate_rejects_kyren_plus_moore_for_golden():
    from dashboard_services.trade_partner_checks import gate_package
    partner = [
        _p("golden", "Matthew Golden", "WR", 450),
        _p("maye", "Drake Maye", "QB", 780),
        _p("ward", "Cam Ward", "QB", 502),
        _p("rb1", "Partner RB1", "RB", 500),
        _p("wr2", "Partner WR2", "WR", 420),
    ]
    viewer = [
        _p("kyren", "Kyren Williams", "RB", 950),
        _p("moore", "DJ Moore", "WR", 620),
    ]
    ok, _pkg, ev = gate_package(
        partner_players=partner, viewer_players=viewer,
        receive=[_p("golden", "Matthew Golden", "WR", 450)],
        package=[_p("moore", "DJ Moore", "WR", 620),
                 _p("kyren", "Kyren Williams", "RB", 950)],
        requirements={"QB": 2, "RB": 2, "WR": 2, "TE": 1},
        is_dynasty_or_keeper=True)
    assert ok is False
    assert ev["give_caliber_ok"] is False or ev["headline_ok"] is False


def test_gate_passes_watson_plus_mccarthy_for_caleb():
    from dashboard_services.trade_partner_checks import gate_package
    # Goodfellas shape: Maye out, Ward/Mendoza unproven. The legal
    # package returns a startable QB (McCarthy), so the partner gate
    # must let it through.
    partner = [
        _p("caleb", "Caleb Williams", "QB", 820),
        _p("maye", "Drake Maye", "QB", 780),
        _p("ward", "Cam Ward", "QB", 502),
        _p("mendoza", "Fernando Mendoza", "QB", 419),
        _p("rb1", "Partner RB1", "RB", 500),
        _p("wr1", "Partner WR1", "WR", 600),
    ]
    viewer = [
        _p("mccarthy", "J.J. McCarthy", "QB", 640),
        _p("milton", "Joe Milton III", "QB", 520),
        _p("watson", "Christian Watson", "WR", 680),
    ]
    projections = {"caleb": 21.0, "mccarthy": 17.8, "milton": 16.8}
    ok, pkg, _ev = gate_package(
        partner_players=partner, viewer_players=viewer,
        receive=[_p("caleb", "Caleb Williams", "QB", 820)],
        package=[_p("watson", "Christian Watson", "WR", 680),
                 _p("mccarthy", "J.J. McCarthy", "QB", 640)],
        requirements={"QB": 2, "RB": 2, "WR": 2, "TE": 1},
        projections=projections, is_dynasty_or_keeper=True)
    assert ok is True
    assert {a.get("player_id") for a in pkg} == {"watson", "mccarthy"}


def test_select_packages_constructs_a_qb_back_package():
    from dashboard_services import archetype_engine as ae
    # Values chosen so Watson + McCarthy prices past the normal
    # acquire band on effective value (the shape the live surface
    # never constructed) while staying inside the gate's caliber
    # band: only the QB-back construction can surface it.
    sends = [
        _p("milton", "Joe Milton III", "QB", 520),
        _p("watson", "Christian Watson", "WR", 550),
        _p("mccarthy", "J.J. McCarthy", "QB", 330),
    ]
    pkgs = ae._select_packages(
        sends, 700.0, "contending", max_pkgs=3,
        sorted_vals=[900.0 - i * 2.2 for i in range(400)],
        league_size=12, current_season=2026, target_pos="QB")
    id_sets = [frozenset(a["player_id"] for a in pkg) for pkg in pkgs]
    # A package exists that sends the QB2 (never the QB1) back with
    # the WR headliner for the QB target.
    assert frozenset({"mccarthy", "watson"}) in id_sets
    assert all("milton" not in s for s in id_sets
               if any(pid in s for pid in ("mccarthy", "watson")))


def test_select_packages_no_qb_back_for_non_qb_target():
    from dashboard_services import archetype_engine as ae
    sends = [
        _p("milton", "Joe Milton III", "QB", 520),
        _p("watson", "Christian Watson", "WR", 550),
        _p("mccarthy", "J.J. McCarthy", "QB", 330),
    ]
    pkgs = ae._select_packages(
        sends, 700.0, "contending", max_pkgs=3,
        sorted_vals=[900.0 - i * 2.2 for i in range(400)],
        league_size=12, current_season=2026, target_pos="WR")
    id_sets = [frozenset(a["player_id"] for a in pkg) for pkg in pkgs]
    assert frozenset({"mccarthy", "watson"}) not in id_sets


def test_trade_targets_keeps_caleb_for_a_two_qb_viewer(monkeypatch):
    """Endpoint shape of the live miss: the partner's QB room sits
    exactly at the Superflex floor (Caleb + Maye), so surplus_ok
    filters Caleb out; the viewer holds two startable QBs and can
    send one back, so the swap-shape exception keeps him."""
    import app as app_mod

    def _row(pid, name, pos, value, age=25):
        return {"id": pid, "name": name, "position": pos, "value": value,
                "sf_value": value, "age": age, "team": "BUF",
                "pos_rank_label": f"{pos}1", "rank_change_7d": 0}

    viewer = {"roster_id": 1, "players": [
        "mccarthy", "milton", "wr-mine", "rb-mine", "te-mine"]}
    partner = {"roster_id": 2, "players": [
        "caleb", "maye", "wr-theirs", "rb-theirs", "te-theirs"]}
    rows = [
        _row("mccarthy", "J.J. McCarthy", "QB", 1650, age=23),
        _row("milton", "Joe Milton III", "QB", 1620, age=26),
        _row("wr-mine", "My WR", "WR", 1600),
        _row("rb-mine", "My RB", "RB", 1500),
        _row("te-mine", "My TE", "TE", 800),
        _row("caleb", "Caleb Williams", "QB", 2900, age=24),
        _row("maye", "Drake Maye", "QB", 2400, age=23),
        _row("wr-theirs", "Their WR", "WR", 1200),
        _row("rb-theirs", "Their RB", "RB", 1100),
        _row("te-theirs", "Their TE", "TE", 700),
    ]
    ctx = {
        "platform": "fleaflicker", "league_id": "92916", "season": 2026,
        "rosters": [viewer, partner],
        "roster_map": {"1": "Mine", "2": "Goodfellas"},
        "model_value_table": rows,
        "players_index": {},
        "roster_positions": ["QB", "SUPER_FLEX", "RB", "RB", "WR", "WR",
                             "TE", "K", "DEF"],
        "picks_by_roster": {},
        "league_settings": {"type": 2},
    }
    monkeypatch.setattr(app_mod, "has_premium_for_viewer",
                        lambda *a, **k: True)
    monkeypatch.setattr(app_mod, "load_pick_value_table",
                        lambda *a, **k: {})
    monkeypatch.setattr(app_mod, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    client = app_mod.app.test_client()
    resp = client.get(
        "/api/trade-targets?platform=fleaflicker&league_id=92916"
        "&season=2026&viewer_roster_id=1&league_type=sf&league_size=10")
    assert resp.status_code == 200, resp.get_data(as_text=True)[:400]
    payload = resp.get_json()
    ids = set()

    def walk(node):
        if isinstance(node, dict):
            if node.get("player_id"):
                ids.add(str(node["player_id"]))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for key in ("targets", "by_position", "all_positions"):
        walk(payload.get(key))
    assert "caleb" in ids


def test_trade_surfaces_carry_the_iter5_wiring():
    """Source wiring: the suggestions engine normalizes the format
    from the league's own slots, the FO context gate checks give
    caliber, and the endpoint surfaces keeper locks."""
    ae_src = (ROOT / "dashboard_services" / "archetype_engine.py").read_text(
        encoding="utf-8")
    assert "is_superflex_lineup" in ae_src
    cb_src = (ROOT / "dashboard_services" / "ai" / "context_builders.py").read_text(
        encoding="utf-8")
    gate = cb_src[cb_src.find("def _tp_gate"):cb_src.find("def _tp_gate") + 3000]
    assert gate.count("give_caliber_ok") >= 2
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert '"keeper_locks"' in app_src


# ── 5. Insurance adds are labeled insurance ──────────────────────────

def _rattler_fixture():
    """Rattler shape: McCarthy (16.46) and Milton (17.21) both start;
    the candidate projects 14.73; Lock is out for the season (hole)."""
    roster_pids = ["mccarthy", "milton", "lock",
                   "rb1", "rb2", "wr1", "wr2", "te1"]
    positions = {
        "mccarthy": "QB", "milton": "QB", "lock": "QB",
        "rb1": "RB", "rb2": "RB", "wr1": "WR", "wr2": "WR", "te1": "TE",
        "rattler": "QB",
    }
    values = {"mccarthy": 700.0, "milton": 550.0, "lock": 10.0,
              "rb1": 500.0, "rb2": 450.0, "wr1": 600.0, "wr2": 520.0,
              "te1": 300.0}
    base_pts = {"mccarthy": 16.46, "milton": 17.21, "rb1": 12.0,
                "rb2": 11.0, "wr1": 13.0, "wr2": 12.0, "te1": 8.0,
                "lock": 0.0}
    weekly_maps = [{"pts_map": dict(base_pts), "covered": True}
                   for _ in range(4)]
    candidate = {
        "player_id": "rattler", "name": "Spencer Rattler", "position": "QB",
        "team": "NO", "value": 40.0, "pos_rank": 30,
        "weekly_projections": [14.73, 15.0, 15.0, 15.0],
    }
    kwargs = dict(
        owned_ids=set(), roster_pids=roster_pids,
        roster_positions=["QB", "QB/WR/TE", "RB", "RB", "WR", "WR",
                          "FLEX", "TE", "K", "DEF"],
        positions_by_pid=positions, roster_values_by_pid=values,
        injured_by_pid={"lock": "OUT"},
        teams_by_pid={pid: "NO" for pid in positions},
        weekly_maps=weekly_maps, min_value=25.0,
    )
    return [candidate], kwargs


def test_spot_qb_below_both_starters_is_insurance_not_a_starter():
    from utils.waivers import rank_team_waiver_suggestions
    candidates, kwargs = _rattler_fixture()
    results = rank_team_waiver_suggestions(candidates, **kwargs)
    rows = [r for r in results if r["player_id"] == "rattler"]
    assert rows, "the insurance add still surfaces (the room has a hole)"
    row = rows[0]
    assert row["signal_kind"] == "qb_insurance"
    assert row["role_state"] == "insurance"
    assert row["starting_role"] is False
    why = (row.get("why") or "").lower()
    assert "starts over" not in why
    assert "starter this week" not in why
    assert "insurance" in why


def test_front_office_starts_check_uses_lab_projections():
    from dashboard_services.ai.front_office_report import (
        _add_starts_this_week,
    )
    ctx = {
        "current_week": 14,
        "roster_positions": ["QB", "QB/WR/TE", "RB", "RB", "WR", "WR",
                             "TE"],
        "players_index": {
            "mccarthy": {"pos": "QB"}, "milton": {"pos": "QB"},
            "rattler": {"pos": "QB"}, "rb1": {"pos": "RB"},
            "rb2": {"pos": "RB"}, "wr1": {"pos": "WR"},
            "wr2": {"pos": "WR"}, "te1": {"pos": "TE"},
        },
        "projections": {"mccarthy": 16.46, "milton": 17.21,
                        "rattler": 14.73, "rb1": 12.0, "rb2": 11.0,
                        "wr1": 13.0, "wr2": 12.0, "te1": 8.0},
    }
    roster = {"players": ["mccarthy", "milton", "rb1", "rb2",
                          "wr1", "wr2", "te1"]}
    # 14.73 cracks neither QB seat: not a starter this week.
    assert _add_starts_this_week(ctx, roster, "rattler", "QB") is False
    # A projection that beats the QB2 seat is a starter.
    ctx["projections"]["rattler"] = 18.5
    assert _add_starts_this_week(ctx, roster, "rattler", "QB") is True
    # A candidate the map cannot rate is never a claim.
    del ctx["projections"]["rattler"]
    assert _add_starts_this_week(ctx, roster, "rattler", "QB") is False
    # No projection map at all: unjudged (None), and the board keeps
    # its legacy value-threshold language for that league.
    ctx["projections"] = {}
    assert _add_starts_this_week(ctx, roster, "rattler", "QB") is None


# ── 6. Advise swaps must agree with the Lab ──────────────────────────

def test_advise_swap_the_lab_rates_negative_is_dropped():
    from utils.lineups import filter_swaps_by_lab_projections
    swaps = [
        {"start": {"player_id": "sea", "name": "Seattle", "proj": 11.0},
         "sit": {"player_id": "was", "name": "Washington", "proj": 10.0},
         "gain": 1.0, "slot": "DEF"},
        {"start": {"player_id": "flowers", "name": "Flowers", "proj": 12.3},
         "sit": {"player_id": "higgins", "name": "Higgins", "proj": 12.0},
         "gain": 0.3, "slot": "FLEX"},
        {"start": {"player_id": "newrb", "name": "New RB", "proj": 9.0},
         "sit": None, "gain": 9.0, "slot": "empty"},
    ]
    lab = {"sea": 8.0, "was": 10.5, "flowers": 12.4, "higgins": 12.0}
    kept = filter_swaps_by_lab_projections(swaps, lab)
    kept_ids = {(s["start"]["player_id"]) for s in kept}
    # Seattle rates below Washington on the Lab map: contradiction gone.
    assert "sea" not in kept_ids
    # Flowers genuinely rates ahead: kept. Empty-slot fills: kept.
    assert kept_ids == {"flowers", "newrb"}
    # An empty Lab map proves nothing: everything stays.
    assert filter_swaps_by_lab_projections(swaps, {}) == swaps


# ── 7. Dashboard Next Steps consumes Front Office open items ────────

def _import_app():
    import importlib
    return importlib.import_module("app")


def _all_set_ctx():
    return {
        "platform": "sleeper", "season": 2026, "current_season": 2026,
        "league_id": "Lsk5", "current_week": 14,
        "viewer": {"viewer_roster_id": "1", "viewer_user_id": "u5"},
        "matchups_by_week": {}, "roster_map": {}, "rosters": [],
        "players_index": {}, "players_map": {},
    }


def _silence_queue_collectors(appmod, monkeypatch):
    for name in ("_next_steps_lineup_actions", "_next_steps_waiver_actions",
                 "_next_steps_trade_actions", "_next_steps_roster_actions",
                 "_next_steps_playoff_checklist_actions",
                 "_next_steps_bench_check_actions",
                 "_next_steps_attention_actions"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: [])
    monkeypatch.setattr(appmod, "_next_steps_bench_check_note",
                        lambda *a, **k: "")
    import dashboard_services.gm_brief as gb
    monkeypatch.setattr(gb, "build_gm_brief", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_nfl_state",
                        lambda: {"season": 2026, "week": 14})


def test_next_steps_all_set_blocked_by_front_office_items(monkeypatch):
    # The gate's Front Office items now come from the per-league
    # fragment the portfolio actions scan leaves behind (#3926
    # machinery), NOT from a build_front_office_data pass inline in
    # the queue -- that build was a large share of the multi-second
    # actions-section fills (Dec 23 fix). Seed the fragment the scan
    # would have left for this viewer + league.
    import time

    import routes.user_pages_bp as bp

    appmod = _import_app()
    _silence_queue_collectors(appmod, monkeypatch)
    key = (("viewer:u5", 2026, 14), "sleeper", "Lsk5", 2026)
    bp._ACTIONS_FRAGMENTS[key] = (time.time(), {
        "actions": [{
            "kind": "waiver",
            "title": "Add Spencer Rattler, drop Drew Lock",
            "detail": "Insurance at QB.",
            "href": "/sleeper/2026/Lsk5/waivers",
            "priority": 39.0,
        }],
        "board_meta": None,
    })
    try:
        with appmod.app.test_request_context("/sleeper/2026/Lsk5/dashboard"):
            html_out = appmod._render_next_steps_queue(
                _all_set_ctx(), 1, [], season=2026, current_week=14,
                last_final_week=13)
    finally:
        bp._ACTIONS_FRAGMENTS.pop(key, None)
    assert "You are all set" not in html_out
    assert "Add Spencer Rattler, drop Drew Lock" in html_out


def test_next_steps_all_set_when_front_office_is_quiet(monkeypatch):
    # No fragment for this league: the Front Office is quiet as far
    # as the gate can know without building it, and the all-set card
    # renders (the queue never builds the FO report inline).
    appmod = _import_app()
    _silence_queue_collectors(appmod, monkeypatch)
    with appmod.app.test_request_context("/sleeper/2026/Lsk5/dashboard"):
        html_out = appmod._render_next_steps_queue(
            _all_set_ctx(), 1, [], season=2026, current_week=14,
            last_final_week=13)
    assert "You are all set for Week 14." in html_out


# ── 8. Waiver opponent tags come from the target week's schedule ────

def test_week_opponent_map_uses_the_schedule(monkeypatch):
    import routes.waiver_bp as wb
    import utils.utils as uu
    monkeypatch.setattr(uu, "load_week_schedule", lambda season, week: [
        {"home": "CAR", "away": "NO"},
        {"home": "NYJ", "away": "MIA"},
    ])
    m = wb._week_opponent_map(2026, 14)
    # New Orleans plays AT Carolina: never "vs NYJ".
    assert m["NO"] == ("CAR", "@ CAR")
    assert m["CAR"] == ("NO", "vs NO")
    # A team with no game that week gets no opponent at all.
    assert "BUF" not in m


def test_waiver_route_anchors_maps_on_the_league_week():
    src = (ROOT / "routes" / "waiver_bp.py").read_text(encoding="utf-8")
    anchor = src.find('_cur_week = int(ctx.get("current_week")')
    assert anchor != -1, "future-week maps must anchor on the ctx week"
