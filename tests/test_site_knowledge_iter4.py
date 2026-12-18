"""Site-knowledge iteration 4 (2026-12-03, Fleaflicker league 92916).

Six gaps found live against Tua in the Pink, one regression test each:

1. Front Office invented a Week 14 bye for McCarthy and McCaffrey
   (their real bye is Week 8) off the static teams index.
2. The brief's Watch line named a starter (JSN) as the fill-in for a
   questionable starter (Watson); the plug is a bench player (Moore).
3. Trade Hub pitched picks-only Caleb packages with no QB back to a
   Superflex partner, and Kyren Williams as the give for Parker
   Washington / Matthew Golden (give-side caliber unchecked).
4. Waivers said "No waiver targets" at QB while a projected spot
   starter (Kedon Slovis) sat in the pool and the QB3 was out for the
   season; her lost Sanders claim was never surfaced either.
5. Advise judged the QB2 in single-QB framing (the QB/WR/TE flex seat
   was invisible to the shared slot layer) and recommended benching a
   player whose game was already final.
6. Front Office top moves headlined RB targets while its own grades
   put QB last; the legal QB targets never reached the board.

Front Office functions are AST-extracted (the report module pulls in
the OpenAI client, unavailable in the base test env), mirroring
tests/test_front_office_improvements.py. All sys.modules stubs are
monkeypatch-scoped fixtures, never import-time installs.
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _extract(mod_path: str, *names: str) -> list:
    src = (ROOT / mod_path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = set(names)
    chunks = [
        ast.get_source_segment(src, node)
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in wanted
    ]
    assert len(chunks) == len(names), f"missing fns in {mod_path}: {names}"
    return chunks


def _load(mod_path: str, names: tuple, ns_extra: dict) -> dict:
    import logging

    ns: dict = {"__name__": "iter4_test", "logger": logging.getLogger("t")}
    ns.update(ns_extra)
    for chunk in _extract(mod_path, *names):
        exec(compile(chunk, mod_path, "exec"), ns)
    return ns


# ── 1. Front Office false bye ────────────────────────────────────────

@pytest.fixture
def _teams_index_stub(monkeypatch):
    """The static teams index (the stale source): SF bye 14, MIN bye 6."""
    uu = types.ModuleType("utils.utils")
    uu.path_teams_index = lambda: "/nonexistent"
    uu.read_json_cached = lambda p: {
        "SF": {"byeWeek": 14}, "MIN": {"byeWeek": 6},
        "DET": {"byeWeek": 5},
    }
    li = types.ModuleType("utils.lineup_issues")
    li.SERIOUS_INJURY_STATUSES = {
        "OUT", "DOUBTFUL", "IR", "PUP", "SUS", "SUSP", "NA", "NFI"}
    u = types.ModuleType("utils")
    u.utils = uu
    u.lineup_issues = li
    monkeypatch.setitem(sys.modules, "utils", u)
    monkeypatch.setitem(sys.modules, "utils.utils", uu)
    monkeypatch.setitem(sys.modules, "utils.lineup_issues", li)


def _fo_urgent():
    return _load(
        "dashboard_services/ai/front_office_report.py",
        ("_inj_canonical", "_inj_is_reportable", "_urgent_needs"),
        {"safe_float": lambda v: float(v or 0),
         "_safe_str": lambda v: str(v or "")})


def test_player_own_bye_week_beats_stale_teams_index(_teams_index_stub):
    ns = _fo_urgent()
    rows = [
        {"id": "1", "name": "McCaffrey", "position": "RB", "team": "SF",
         "injury": "", "bye_week": 8},
        {"id": "2", "name": "McCarthy", "position": "QB", "team": "MIN",
         "injury": "", "bye_week": 8},
    ]
    roster = {"starters": ["1", "2"], "players": ["1", "2"]}
    # Week 13: the index would flag SF (bye 14 = week + 1). The players'
    # own bye (Week 8, long past) is authoritative: no bye is claimed.
    urgent = ns["_urgent_needs"]({}, roster, rows, 13)
    assert [u for u in urgent if u["reason"] == "bye"] == []


def test_teams_index_fallback_only_when_player_has_no_bye(_teams_index_stub):
    ns = _fo_urgent()
    rows = [
        {"id": "1", "name": "Gibbs", "position": "RB", "team": "DET",
         "injury": ""},
    ]
    roster = {"starters": ["1"], "players": ["1"]}
    urgent = ns["_urgent_needs"]({}, roster, rows, 4)
    assert [u["reason"] for u in urgent] == ["bye"]
    assert "week 5" in urgent[0]["detail"]


def test_roster_rows_carry_player_bye_week():
    ns = _load(
        "dashboard_services/ai/front_office_report.py",
        ("_build_roster_rows",),
        {"safe_float": lambda v: float(v or 0),
         "STARTER_THRESHOLD": {"QB": 500, "RB": 350, "WR": 350, "TE": 200}})
    ctx = {
        "players_index": {
            "1": {"full_name": "Christian McCaffrey", "position": "RB",
                  "team": "SF", "bye_week": 8},
        },
        "players_map": {},
        "players": {"1": {"injury_status": ""}},
    }
    rows = ns["_build_roster_rows"](
        ctx, {"players": ["1"]}, {"1": {"value": 900, "name": "CMC"}})
    assert rows[0]["bye_week"] == 8


# ── 2. Front Office plug names a starter ─────────────────────────────

def test_watch_fill_in_is_bench_never_a_starter():
    import html as _html

    ns = _load(
        "dashboard_services/ai/front_office_report.py",
        # _fill_pick/_fo_score_map ride along: the alignment sweep made
        # _watch_text pick its fill-in through the shared score-first
        # helper instead of its own max-by-value.
        ("_inj_canonical", "_is_serious_designation", "_watch_text",
         "_fill_pick", "_fo_score_map"),
        {"safe_float": lambda v: float(v or 0), "html": _html,
         "_SERIOUS_DESIGNATIONS": (
             "IR", "PUP", "NFI", "SUSP", "SUS", "OUT", "DOUBTFUL", "NA")})
    data = {
        "starter_ids": ["watson", "jsn", "cmc"],
        "injury_rows": [
            {"id": "watson", "name": "Christian Watson", "position": "WR",
             "injury": "QUESTIONABLE", "is_starter": True},
        ],
        "roster_rows": [
            {"id": "jsn", "name": "Jaxon Smith-Njigba", "position": "WR",
             "value": 950.0, "injury": ""},
            {"id": "moore", "name": "DJ Moore", "position": "WR",
             "value": 620.0, "injury": ""},
            {"id": "waddle", "name": "Jaylen Waddle", "position": "WR",
             "value": 580.0, "injury": ""},
        ],
    }
    text = ns["_watch_text"](data)
    assert "DJ Moore" in text
    assert "Smith-Njigba is the fill-in" not in text


# ── 3. Trade partner checks: give caliber + picks-only QB ────────────

def _p(pid, name, pos, value):
    return {"player_id": pid, "id": pid, "name": name,
            "position": pos, "value": value}


def test_give_headline_dwarfing_target_fails_caliber():
    from dashboard_services.trade_partner_checks import evaluate_package

    partner = [
        _p("wash", "Parker Washington", "WR", 250),
        _p("wr2", "Partner WR2", "WR", 400),
        _p("rb1", "Partner RB1", "RB", 500),
    ]
    viewer = [_p("kyren", "Kyren Williams", "RB", 950)]
    ev = evaluate_package(
        partner_players=partner, viewer_players=viewer,
        send=[_p("kyren", "Kyren Williams", "RB", 950)],
        receive=[_p("wash", "Parker Washington", "WR", 250)],
        requirements={"QB": 1, "RB": 2, "WR": 2, "TE": 1},
        is_dynasty_or_keeper=True)
    assert ev["give_caliber_ok"] is False
    assert "give_headline_exceeds_target_band" in ev["reasons"]


def test_give_caliber_exempts_spread_distribute_returns():
    from dashboard_services.trade_partner_checks import evaluate_package

    # Selling an elite stud for two starting WRs plus capital is a
    # spread return, not a single-target deal: the headline receive
    # piece is a minority of the return's total, so check 3b does not
    # bind even though the stud dwarfs any one piece.
    partner = [
        _p("wr1", "Rival WR1", "WR", 1500),
        _p("wr2", "Rival WR2", "WR", 1300),
        _p("rb1", "Partner RB1", "RB", 500),
    ]
    viewer = [_p("elite", "Elite RB", "RB", 3200)]
    ev = evaluate_package(
        partner_players=partner, viewer_players=viewer,
        send=[_p("elite", "Elite RB", "RB", 3200)],
        receive=[_p("wr1", "Rival WR1", "WR", 1500),
                 _p("wr2", "Rival WR2", "WR", 1300),
                 {"is_pick": True, "position": "PICK", "pick_round": 1,
                  "value": 600.0, "name": "2026 1st"}],
        requirements={"QB": 1, "RB": 2, "WR": 2, "TE": 1},
        is_dynasty_or_keeper=True)
    assert ev["give_caliber_ok"] is True


def test_gate_drops_kyren_for_washington_but_passes_fair_qb_deal():
    from dashboard_services.trade_partner_checks import gate_package

    partner = [
        _p("wash", "Parker Washington", "WR", 250),
        _p("wr2", "Partner WR2", "WR", 400),
        _p("rb1", "Partner RB1", "RB", 500),
        _p("rb2", "Partner RB2", "RB", 420),
    ]
    viewer = [_p("kyren", "Kyren Williams", "RB", 950)]
    ok, _pkg, ev = gate_package(
        partner_players=partner, viewer_players=viewer,
        receive=[_p("wash", "Parker Washington", "WR", 250)],
        package=[_p("kyren", "Kyren Williams", "RB", 950)],
        requirements={"QB": 1, "RB": 2, "WR": 2, "TE": 1},
        is_dynasty_or_keeper=True)
    assert ok is False
    assert ev["give_caliber_ok"] is False


def test_picks_only_caleb_drops_without_spare_qb_and_repairs_with_one():
    from dashboard_services.trade_partner_checks import gate_package

    # Goodfellas: Maye out (no projection), Ward/Mendoza unproven
    # (no projection in a supplied layer: fail closed at QB).
    partner = [
        _p("caleb", "Caleb Williams", "QB", 820),
        _p("maye", "Drake Maye", "QB", 780),
        _p("ward", "Cam Ward", "QB", 502),
        _p("mendoza", "Fernando Mendoza", "QB", 419),
        _p("rb1", "Partner RB1", "RB", 500),
    ]
    projections = {"caleb": 21.0, "mccarthy": 17.8, "milton": 16.8}
    reqs = {"QB": 2, "RB": 2, "WR": 2, "TE": 1}
    pick = {"is_pick": True, "position": "PICK", "pick_round": 1,
            "value": 500.0, "name": "2026 1.05"}

    viewer_two = [
        _p("mccarthy", "J.J. McCarthy", "QB", 640),
        _p("milton", "Joe Milton III", "QB", 520),
    ]
    ok, _pkg, ev = gate_package(
        partner_players=partner, viewer_players=viewer_two,
        receive=[_p("caleb", "Caleb Williams", "QB", 820)],
        package=[pick], requirements=reqs,
        projections=projections, is_dynasty_or_keeper=True)
    assert ok is False
    assert "QB" in ev["shortfalls"]

    # With a third startable QB, the repair path sends him back and
    # the same pick offer becomes a legal package.
    viewer_three = viewer_two + [_p("cousins", "Kirk Cousins", "QB", 380)]
    projections3 = dict(projections, cousins=15.5)
    ok3, pkg3, _ev3 = gate_package(
        partner_players=partner, viewer_players=viewer_three,
        receive=[_p("caleb", "Caleb Williams", "QB", 820)],
        package=[pick], requirements=reqs,
        projections=projections3, is_dynasty_or_keeper=True)
    assert ok3 is True
    assert any(a.get("player_id") == "cousins" for a in pkg3)


def test_surplus_ok_fails_closed_when_partner_room_unresolved():
    from dashboard_services.trade_partner_checks import surplus_ok

    target = _p("caleb", "Caleb Williams", "QB", 820)
    reqs = {"QB": 2, "RB": 2, "WR": 2, "TE": 1}
    # Empty / target-less partner data used to pass vacuously.
    assert surplus_ok(partner_players=[], target=target,
                      requirements=reqs) is False
    assert surplus_ok(
        partner_players=[_p("other", "Someone Else", "QB", 500)],
        target=target, requirements=reqs) is False


# ── 4a. Waiver QB spot starter ───────────────────────────────────────

def _waiver_qb_fixture(lock_status):
    roster_pids = ["mccarthy", "milton", "lock",
                   "rb1", "rb2", "wr1", "wr2", "te1"]
    positions = {
        "mccarthy": "QB", "milton": "QB", "lock": "QB",
        "rb1": "RB", "rb2": "RB", "wr1": "WR", "wr2": "WR", "te1": "TE",
        "slovis": "QB",
    }
    values = {"mccarthy": 700.0, "milton": 550.0, "lock": 10.0,
              "rb1": 500.0, "rb2": 450.0, "wr1": 600.0, "wr2": 520.0,
              "te1": 300.0}
    injured = {"lock": lock_status} if lock_status else {}
    base_pts = {"milton": 16.8, "rb1": 12.0, "rb2": 11.0,
                "wr1": 13.0, "wr2": 12.0, "te1": 8.0, "lock": 0.0}
    weekly_maps = []
    for wk in range(4):
        pts = dict(base_pts)
        if wk == 0:
            pts["milton"] = 16.8  # McCarthy on bye in week 0: absent
        else:
            pts["mccarthy"] = 17.8
        weekly_maps.append({"pts_map": pts, "covered": True})
    candidate = {
        "player_id": "slovis", "name": "Kedon Slovis", "position": "QB",
        "team": "ARI", "value": 5.0, "pos_rank": 45,
        "weekly_projections": [15.2, 14.5, 14.5, 14.5],
    }
    kwargs = dict(
        owned_ids=set(), roster_pids=roster_pids,
        roster_positions=["QB", "QB/WR/TE", "RB", "RB", "WR", "WR",
                          "FLEX", "TE", "K", "DEF"],
        positions_by_pid=positions, roster_values_by_pid=values,
        injured_by_pid=injured,
        teams_by_pid={pid: "ARI" for pid in positions},
        weekly_maps=weekly_maps, min_value=25.0,
    )
    return [candidate], kwargs


def test_projected_spot_starter_surfaces_when_qb_room_has_hole():
    from utils.waivers import rank_team_waiver_suggestions

    candidates, kwargs = _waiver_qb_fixture("OUT")
    results = rank_team_waiver_suggestions(candidates, **kwargs)
    slovis = [r for r in results if r["player_id"] == "slovis"]
    assert slovis, "projected starting QB must surface with a QB hole"
    assert slovis[0]["signal_kind"] == "projected_starter"


def test_spot_starter_stays_hidden_when_qb_room_is_covered():
    from utils.waivers import rank_team_waiver_suggestions

    candidates, kwargs = _waiver_qb_fixture("")
    results = rank_team_waiver_suggestions(candidates, **kwargs)
    assert [r for r in results if r["player_id"] == "slovis"] == []


# ── 4b. Lost claims ──────────────────────────────────────────────────

def _sanders_claim_tx():
    return {
        "type": "TRANSACTION_CLAIM",
        "timeEpochMilli": "1796209667000",
        "transaction": {
            "type": "TRANSACTION_CLAIM",
            "team": {"id": 1235069, "name": "East Bay Biters"},
            "player": {"proPlayer": {
                "id": 19415, "nameFull": "Shedeur Sanders",
                "position": "QB", "proTeamAbbreviation": "CLE"}},
            "waiverResolutionTeams": [
                {"team": {"id": 1235069, "name": "East Bay Biters"},
                 "waiverPosition": 4},
                {"team": {"id": 643462, "name": "Tua in the Pink"},
                 "waiverPosition": 7, "loser": True},
                {"team": {"id": 1240980, "name": "FLASHOVERS"},
                 "waiverPosition": 9, "loser": True},
            ],
        },
    }


def test_provider_preserves_waiver_resolution():
    from dashboard_services.providers.fleaflicker_api import (
        FleaflickerProvider,
    )

    tx = FleaflickerProvider()._normalize_activity_transaction(
        _sanders_claim_tx(), 2026, {}, {})
    assert tx is not None
    res = tx["metadata"]["waiver_resolution"]
    assert res["winner_team_id"] == 1235069
    assert res["winner_position"] == 4
    losers = {l["team_id"]: l for l in res["losers"]}
    assert losers[643462]["waiver_position"] == 7
    assert losers[1240980]["waiver_position"] == 9


def test_lost_claims_reports_viewer_loss_only():
    from datetime import datetime, timezone

    from dashboard_services.providers.fleaflicker_api import (
        FleaflickerProvider,
    )
    from utils.waiver_freshness import lost_claims

    tx = FleaflickerProvider()._normalize_activity_transaction(
        _sanders_claim_tx(), 2026, {}, {})
    mine = lost_claims([tx], 643462)
    assert len(mine) == 1
    assert mine[0]["winner_team_name"] == "East Bay Biters"
    assert mine[0]["winner_position"] == 4
    assert mine[0]["viewer_position"] == 7
    # The winner's own view shows no loss; a stale window hides it.
    assert lost_claims([tx], 1235069) == []
    assert lost_claims(
        [tx], 643462,
        since=datetime(2027, 1, 1, tzinfo=timezone.utc)) == []


# ── 5. Advise: Superflex framing + locked players ────────────────────

def test_qb_wr_te_slot_is_a_second_qb_seat():
    from utils.lineups import (
        canonicalize_slot,
        is_superflex_lineup,
        slot_eligible_positions,
        starter_need_counts,
        superflex_count,
    )
    from utils.trade import derive_league_thresholds

    slots = ["QB", "QB/WR/TE", "RB", "RB", "WR", "WR",
             "RB/WR/TE", "TE", "K", "DEF"]
    assert canonicalize_slot("QB/WR/TE") == "QB_WR_TE"
    assert slot_eligible_positions("QB/WR/TE") == frozenset(
        {"QB", "WR", "TE"})
    assert superflex_count(slots) == 1
    assert is_superflex_lineup(slots) is True
    assert starter_need_counts(slots)["QB"] == 3  # QB + SF seat + depth
    _thr, floors = derive_league_thresholds(slots, 12)
    assert floors["QB"] == 2


def _row(pid, score, start=False, on_bye=False, flex_eligible=False):
    return {"player_id": pid, "_score": score, "start": start,
            "on_bye": on_bye, "flex_start": False, "flex_slot": None,
            "flex_eligible": flex_eligible}


def test_seat_flex_starts_seats_qb2_in_qb_wr_te_slot():
    from utils.lineups import seat_flex_starts

    positions_out = {
        "QB": [_row("qb1", 25.0, start=True), _row("mccarthy", 19.0)],
        "RB": [_row("rb1", 20.0, start=True), _row("rb2", 18.0, start=True),
               _row("rb3", 22.0, flex_eligible=True)],
        "WR": [_row("wr1", 21.0, start=True), _row("wr2", 17.0, start=True)],
        "TE": [_row("te1", 10.0, start=True)],
    }
    reqs = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "QB_WR_TE": 1}
    flex_slots, sflex_slots = seat_flex_starts(positions_out, reqs)
    mccarthy = positions_out["QB"][1]
    # The QB2 takes the QB/WR/TE seat: a START in a Superflex league,
    # and the higher-scored RB3 may not take it (RB is not eligible).
    assert mccarthy["start"] is True
    assert mccarthy["flex_slot"] == "SUPER_FLEX"
    assert positions_out["RB"][2]["start"] is False
    assert sflex_slots == 1


def test_locked_players_never_appear_in_swap_advice():
    from utils.lineups import filter_locked_swaps

    to_start, to_sit = filter_locked_swaps(
        ["moore", "watson_locked_in"],
        ["watson", "wr2"],
        {"watson", "watson_locked_in"},
    )
    # Watson's game is final: he is never the bench recommendation,
    # and a locked bench player is never the swap-in.
    assert to_sit == ["wr2"]
    assert to_start == ["moore"]


# ── 6. Front Office prioritization ───────────────────────────────────

def _fo_top_moves():
    return _load(
        "dashboard_services/ai/front_office_report.py",
        ("_rebuild_age_block", "_is_long_shot", "_fixable_worst",
         "_trade_headline_block", "_build_top_moves"),
        {"safe_float": lambda v: float(v or 0),
         "_REBUILD_DIRECTIONS": ("rebuild", "retool"),
         "_REBUILD_AGE_CAP": 30.0,
         "_SERIOUS_DESIGNATIONS": (
             "IR", "PUP", "NFI", "SUSP", "SUS", "OUT", "DOUBTFUL", "NA"),
         "_coverage_hole_weeks": lambda cov, pid: [],
         "_inj_canonical": lambda s: str(s or "").strip().upper()})


_GRADES_QB_WORST = [
    {"pos": "QB", "grade": "F", "rank": 12, "of": 12, "score": 0.0},
    {"pos": "RB", "grade": "D", "rank": 10, "of": 12, "score": 0.0},
    {"pos": "WR", "grade": "B", "rank": 4, "of": 12, "score": 0.0},
    {"pos": "TE", "grade": "C", "rank": 6, "of": 12, "score": 0.0},
]


def _trade_target(name, pos, fairness=0.95, acceptance=80):
    return {
        "gets": [{"name": name, "position": pos, "age": 25}],
        "gives": [{"name": "Depth Piece", "position": "WR"}],
        "fairness": fairness, "acceptance_rate": acceptance,
        "why_they_say_yes": "Fills their WR need.",
        "acceptance_label": "Likely",
    }


def test_top_moves_lead_with_worst_room_trade():
    ns = _fo_top_moves()
    moves = ns["_build_top_moves"](
        trade_targets=[_trade_target("Breece Hall", "RB"),
                       _trade_target("Caleb Williams", "QB")],
        drop_add_pairs=[], qb={}, injury_rows=[], roster={}, ctx={},
        grades=_GRADES_QB_WORST, holes=[], qb_needy_count=0,
        direction="contender")
    assert moves[0]["type"] == "Trade"
    assert "Caleb Williams" in moves[0]["line"]


def test_top_moves_surface_build_around_target_for_worst_room():
    ns = _fo_top_moves()
    moves = ns["_build_top_moves"](
        trade_targets=[_trade_target("Breece Hall", "RB"),
                       _trade_target("Bhayshul Tuten", "RB")],
        drop_add_pairs=[], qb={}, injury_rows=[], roster={}, ctx={},
        grades=_GRADES_QB_WORST, holes=[], qb_needy_count=0,
        direction="contender",
        potential_targets=[
            {"name": "Caleb Williams", "position": "QB", "age": 24,
             "partner": "Goodfellas", "attainability": "Realistic"},
        ])
    assert moves[0]["type"] == "Trade"
    assert "Caleb Williams" in moves[0]["line"]
    assert "ranked 12 of 12" in moves[0]["why"]
