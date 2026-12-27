"""Bye-week coverage gaps + IR handling: planner, executor, notify, page.

Planner fixtures mirror test_autopilot_plan.py (bundles crafted so a
player's blended score equals his proj_pts). The free-agent pool is a
fake kona_player_info payload on the same fake transport. Executor
fixtures mirror test_autopilot_execute.py (POSTs apply LINEUP items
to the fake roster, so verify-by-re-read sees real post-write state).
"""
import copy

import pytest

pytest.importorskip("pandas")

from dashboard_services import autopilot_execute as exec_mod
from dashboard_services import autopilot_notify as notify_mod
from dashboard_services import autopilot_plan as plan_mod
from dashboard_services import autopilot_preview
from dashboard_services import autopilot_store as store
from dashboard_services.pages.autopilot_page import build_autopilot_body

SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
LEAGUE = "887776065"
SEASON = 2026

# ── Planner fixtures ──────────────────────────────────────────────────

CANON = {
    "101": "q1", "102": "rb1", "103": "rb2", "104": "wr1", "105": "wr2",
    "106": "te1", "107": "wr3", "108": "k1", "-16007": "KC",
    "110": "rb3", "111": "wr4", "112": "qb2", "113": "rb4", "114": "te2",
    "115": "wr5", "116": "wr6",
    "201": "fte1", "202": "fte2", "203": "fte3", "204": "fwr1",
    "205": "fte4", "206": "fte5", "207": "fte6",
}
POS = {
    "q1": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB", "rb4": "RB",
    "wr1": "WR", "wr2": "WR", "wr3": "WR", "wr4": "WR", "wr5": "WR",
    "wr6": "WR", "te1": "TE", "te2": "TE", "k1": "K", "KC": "DEF",
    "qb2": "QB", "fte1": "TE", "fte2": "TE", "fte3": "TE", "fte4": "TE",
    "fte5": "TE", "fte6": "TE", "fwr1": "WR",
}
POS_ID = {"QB": 1, "RB": 2, "WR": 3, "TE": 4, "K": 5, "DEF": 16}
ELIGIBLE = {
    "QB": [0, 20], "RB": [2, 23, 20, 21], "WR": [4, 23, 20, 21],
    "TE": [6, 23, 20, 21], "K": "skip", "DEF": [16, 20],
}
ELIGIBLE["K"] = [17, 20]
SCORES = {
    "q1": 20, "rb1": 8, "rb2": 15, "wr1": 14, "wr2": 13, "te1": 10,
    "wr3": 12, "k1": 8, "KC": 7, "rb3": 18, "wr4": 9, "qb2": 18,
    "rb4": 5, "te2": 6, "wr5": 11,
    "fte1": 11, "fte2": 14, "fte3": 12, "fte4": 13, "fte5": 10,
    "fte6": 9, "fwr1": 19,
}
BASE_SLOTS = {
    101: 0, 102: 2, 103: 2, 104: 4, 105: 4, 106: 6, 107: 23, 108: 17,
    -16007: 16, 110: 20, 111: 20, 112: 20, 113: 20, 114: 20, 115: 20,
    116: 21,
}
SLOT_COUNTS = {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "17": 1, "16": 1,
               "20": 6, "21": 1}
WAIVER_CLEAR_MS = 1796500000000  # some future epoch ms for fte3


def make_payload(slots=None, *, locked=(), injuries=None, proteams=None,
                 eligible=None):
    slots = dict(BASE_SLOTS if slots is None else slots)
    injuries = injuries or {}
    proteams = proteams or {}
    eligible = eligible or {}
    entries = []
    for pid, slot in slots.items():
        canon = CANON[str(pid)]
        pos = POS[canon]
        entries.append({
            "playerId": pid,
            "lineupSlotId": slot,
            "lineupLocked": pid in locked,
            "playerPoolEntry": {
                "id": pid,
                "lineupSlotId": slot,
                "lineupLocked": pid in locked,
                "player": {
                    "id": pid,
                    "fullName": f"Player {canon}",
                    "eligibleSlots": eligible.get(pid, ELIGIBLE[pos]),
                    "defaultPositionId": POS_ID[pos],
                    "injuryStatus": injuries.get(pid, "ACTIVE"),
                    "proTeamId": proteams.get(pid, 1),
                },
            },
        })
    return {
        "id": int(LEAGUE),
        "scoringPeriodId": 13,
        "teams": [{
            "id": 2, "name": "Cook and Ball Torture", "owners": [SWID],
            "roster": {"entries": entries},
        }],
        "settings": {
            "scoringSettings": {"scoringItems": []},
            "rosterSettings": {"lineupSlotCounts": SLOT_COUNTS},
        },
    }


def make_bundles(scores=None, *, statuses=None, byes=()):
    scores = dict(SCORES if scores is None else scores)
    statuses = statuses or {}
    out = {}
    for canon, score in scores.items():
        out[canon] = {
            "pos": POS[canon], "proj_pts": float(score),
            "recent_ppg": float(score), "season_ppg": float(score),
            "last4_ppg": float(score), "played_games": 8,
            "on_bye": canon in byes, "injury_status": statuses.get(canon),
            "team": "KC", "opponent": "DEN",
        }
    return out


def fa_entry(pid, status="FREEAGENT", *, injury="ACTIVE", clear_ms=None):
    canon = CANON[str(pid)]
    entry = {
        "id": pid, "status": status, "onTeamId": 0,
        "player": {
            "id": pid, "fullName": f"Player {canon}",
            "defaultPositionId": POS_ID[POS[canon]],
            "eligibleSlots": [6, 23, 20],
            "injuryStatus": injury, "proTeamId": 1,
        },
    }
    if clear_ms:
        entry["waiverProcessDate"] = clear_ms
    return entry


def te_pool():
    return {"players": [
        fa_entry(201), fa_entry(202),
        fa_entry(203, "WAIVERS", clear_ms=WAIVER_CLEAR_MS),
        fa_entry(204),  # a WR: never a TE-gap target despite the score
        fa_entry(205, injury="OUT"),  # cannot play himself: never a target
        fa_entry(206), fa_entry(207),
    ]}


class FakeTransport:
    def __init__(self, payload, pool=None):
        self.payload = payload
        self.pool = pool
        self.posts = []

    def get_league(self, season, league_id, params):
        return copy.deepcopy(self.payload)

    def get_free_agents(self, season, league_id, filter_obj):
        return copy.deepcopy(self.pool or {"players": []})

    def post_transaction(self, season, league_id, payload):
        self.posts.append(payload)
        return 200, {"status": "EXECUTED", "id": "txn"}


@pytest.fixture
def harness(monkeypatch):
    h = {
        "settings": dict(store.DEFAULT_SETTINGS, mode="approve"),
        "saved_plans": [],
        "audit": [],
        "bundles": make_bundles(),
        "kill": False,
    }
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda *a: {"espn_s2": "s2", "swid": SWID})
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda *a: {"espn_s2": "s2", "swid": SWID})
    monkeypatch.setattr(
        "dashboard_services.providers.espn_api._espn_to_canon_cached",
        lambda: {})
    monkeypatch.setattr(
        "dashboard_services.providers.espn_api.resolve_espn_player_id",
        lambda pid, m, player=None: CANON.get(str(pid)))
    monkeypatch.setattr(
        "data_building.start_score_bundle.load_start_score_bundles_for_scoring",
        lambda season, week, scoring, pids: {
            p: h["bundles"][p] for p in pids if p in h["bundles"]})
    monkeypatch.setattr(plan_mod, "_def_rank", lambda *a: (None, 32))
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.schedule_locked_teams",
        lambda *a, **k: set())
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: {})
    monkeypatch.setattr(store, "get_settings", lambda *a: dict(h["settings"]))
    monkeypatch.setattr(store, "get_kill_switch", lambda *a: h["kill"])

    def fake_save_plan(account_id, platform, league_id, season, plan):
        saved = dict(plan, id=100 + len(h["saved_plans"]), status="open",
                     account_id=account_id, platform=platform,
                     league_id=league_id, season=season)
        h["saved_plans"].append(saved)
        return saved

    monkeypatch.setattr(store, "save_plan", fake_save_plan)
    monkeypatch.setattr(
        store, "record_audit",
        lambda *a, **k: h["audit"].append((a, k)))
    return h


def build(h, payload, pool=None):
    return plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON,
        transport=FakeTransport(payload, pool))


# ── Coverage gaps ─────────────────────────────────────────────────────

def test_bye_gap_names_ranked_targets(harness):
    # te1 on bye; the only other TE (te2) is Out, so the slot cannot
    # be filled from the roster. The gap must name ranked FA targets.
    harness["bundles"] = make_bundles(statuses={"te2": "Out"},
                                      byes={"te1"})
    out = build(harness, make_payload(injuries={114: "OUT"}), pool=te_pool())
    plan = out["plan"]
    gaps = plan["coverage_gaps"]
    assert len(gaps) == 1
    gap = gaps[0]
    assert gap["kind"] == "coverage_gap"
    assert gap["slot"] == "TE"
    assert gap["reason"] == "bye"
    assert gap["starter_id"] == 106
    assert gap["starter_name"] == "Player te1"
    targets = gap["targets"]
    # Best first by start score, capped at 5: fte4 (Out) and fwr1
    # (wrong position) are excluded even though their scores are high.
    assert [t["canon_id"] for t in targets] == [
        "fte2", "fte3", "fte1", "fte5", "fte6"]
    assert targets[0]["score"] == pytest.approx(14.0)
    assert targets[0]["availability"] == "free_agent"
    assert targets[1]["availability"] == "waivers"
    assert targets[1]["waiver_clear"]  # a human clear-date label
    # The gap is information only: no FA pid appears in any move.
    fa_pids = {201, 202, 203, 204, 205, 206, 207}
    assert not fa_pids & {i["player_id"] for i in plan["lineup_items"]}
    # The gap persisted with the plan and was audited as planned.
    assert harness["saved_plans"][0]["coverage_gaps"] == gaps
    assert any("Coverage gap at TE" in (k.get("detail") or "")
               for _a, k in harness["audit"])


def test_bye_gap_with_roster_answer_has_no_gap(harness):
    # te2 is healthy and scored: the optimizer starts him over the
    # bye-week te1, so there is no hole to report.
    harness["bundles"] = make_bundles(byes={"te1"})
    out = build(harness, make_payload(), pool=te_pool())
    plan = out["plan"]
    assert plan["coverage_gaps"] == []
    assert any(i["player_id"] == 114 and i["to_slot"] == 6
               for i in plan["lineup_items"])


def test_no_game_gap(harness, monkeypatch):
    # te1's team (KC) has no kickoff in a complete slate: his game
    # was moved out of the week. te2 is Out, so no roster answer.
    monkeypatch.setattr(
        "dashboard_services.providers.espn_api.ESPN_PROTEAMID_TO_ABBR",
        {1: "ATL", 12: "KC"})
    slate = {team: None for team in (
        "ATL", "CIN", "CLE", "HOU", "IND", "MIA", "MIN", "TEN",
        "JAX", "BAL", "NYG", "NYJ", "SEA", "SF", "ARI", "DET")}
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: slate)
    harness["bundles"] = make_bundles(statuses={"te2": "Out"})
    out = build(harness,
                make_payload(injuries={114: "OUT"}, proteams={106: 12}),
                pool=te_pool())
    gaps = out["plan"]["coverage_gaps"]
    assert len(gaps) == 1
    assert gaps[0]["slot"] == "TE"
    assert gaps[0]["reason"] == "no_game"
    assert gaps[0]["targets"][0]["canon_id"] == "fte2"


def test_empty_slot_gap(harness):
    # No TE on the roster at all: the TE slot ends empty.
    slots = {p: s for p, s in BASE_SLOTS.items() if p not in (106, 114)}
    out = build(harness, make_payload(slots), pool=te_pool())
    gaps = out["plan"]["coverage_gaps"]
    assert len(gaps) == 1
    assert gaps[0]["reason"] == "empty"
    assert gaps[0]["starter_id"] is None
    assert gaps[0]["targets"][0]["canon_id"] == "fte2"


def test_gap_survives_a_pool_read_failure(harness):
    # A transport that cannot serve the pool read: the gap is still
    # reported, with no targets, and the plan still builds.
    class NoPool(FakeTransport):
        def get_free_agents(self, season, league_id, filter_obj):
            raise RuntimeError("pool unavailable")

    harness["bundles"] = make_bundles(statuses={"te2": "Out"},
                                      byes={"te1"})
    out = plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON,
        transport=NoPool(make_payload(injuries={114: "OUT"})))
    gaps = out["plan"]["coverage_gaps"]
    assert len(gaps) == 1
    assert gaps[0]["targets"] == []


# ── IR: activation ────────────────────────────────────────────────────

def test_healthy_ir_player_is_activated(harness):
    # wr6 sits on IR but is healthy and out-scores the WR starters:
    # the optimizer activates him into the lineup.
    harness["bundles"] = make_bundles({**SCORES, "wr6": 16})
    out = build(harness, make_payload())
    items = {(i["player_id"], i["from_slot"], i["to_slot"])
             for i in out["plan"]["lineup_items"]}
    assert any(pid == 116 and frm == 21 and to not in (20, 21)
               for pid, frm, to in items)


def test_out_ir_player_is_never_activated(harness):
    harness["bundles"] = make_bundles(
        {**SCORES, "wr6": 16}, statuses={"wr6": "Out"})
    out = build(harness, make_payload(injuries={116: "OUT"}))
    assert all(i["player_id"] != 116
               for i in out["plan"]["lineup_items"])
    assert out["plan"]["snapshot"][116] == 21


# ── IR: moves to the IR slot ──────────────────────────────────────────

def test_displaced_starter_goes_to_ir_not_bench(harness):
    # rb1 is Out; the plan benches him for rb3. With the IR slot free
    # (wr6 moved to the bench in this fixture), he goes to IR.
    slots = {**BASE_SLOTS, 116: 20}
    harness["bundles"] = make_bundles(statuses={"rb1": "Out"})
    out = build(harness, make_payload(slots, injuries={102: "OUT"}))
    items = {(i["player_id"], i["from_slot"], i["to_slot"])
             for i in out["plan"]["lineup_items"]}
    assert (102, 2, 21) in items
    assert (102, 2, 20) not in items


def test_displaced_starter_benches_when_ir_full(harness):
    # Base fixture: wr6 occupies the only IR slot, so the displaced
    # Out starter takes the bench as before.
    harness["bundles"] = make_bundles(statuses={"rb1": "Out"})
    out = build(harness, make_payload(injuries={102: "OUT"}))
    items = {(i["player_id"], i["from_slot"], i["to_slot"])
             for i in out["plan"]["lineup_items"]}
    assert (102, 2, 20) in items
    assert (102, 2, 21) not in items


def test_protected_starter_is_never_shelved(harness):
    # A protected Out starter is pinned: no benching, no IR move.
    harness["settings"]["protected_player_ids"] = [102]
    harness["bundles"] = make_bundles(statuses={"rb1": "Out"})
    out = build(harness, make_payload(injuries={102: "OUT"}))
    assert all(i["player_id"] != 102
               for i in out["plan"]["lineup_items"])


def test_bench_player_gets_standalone_ir_group(harness):
    slots = {**BASE_SLOTS, 116: 20}  # IR slot free
    harness["bundles"] = make_bundles(statuses={"rb4": "Out"})
    out = build(harness, make_payload(slots, injuries={113: "OUT"}))
    plan = out["plan"]
    ir_groups = [g for g in plan["swaps"] if g.get("kind") == "ir"]
    assert len(ir_groups) == 1
    group = ir_groups[0]
    assert group["items"] == [
        {"player_id": 113, "from_slot": 20, "to_slot": 21}]
    assert group["ir"][0]["name"] == "Player rb4"
    assert {"player_id": 113, "from_slot": 20, "to_slot": 21} \
        in plan["lineup_items"]


def test_ir_group_skipped_for_protected_locked_and_ineligible(harness):
    slots = {**BASE_SLOTS, 116: 20}
    harness["bundles"] = make_bundles(statuses={"rb4": "Out"})
    payload = make_payload(slots, injuries={113: "OUT"})
    # Protected: never shelved.
    harness["settings"]["protected_player_ids"] = [113]
    out = build(harness, payload)
    assert not [g for g in out["plan"]["swaps"] if g.get("kind") == "ir"]
    harness["settings"]["protected_player_ids"] = []
    # Locked (his game started): never moved.
    out = build(harness, make_payload(slots, locked=(113,),
                                      injuries={113: "OUT"}))
    assert not [g for g in out["plan"]["swaps"] if g.get("kind") == "ir"]
    # ESPN does not list the IR slot among his eligible slots.
    out = build(harness, make_payload(
        slots, injuries={113: "OUT"}, eligible={113: [2, 23, 20]}))
    assert not [g for g in out["plan"]["swaps"] if g.get("kind") == "ir"]
    # Problem-slots-only scope is starters only: no standalone group.
    harness["settings"]["problem_slots_only"] = True
    out = build(harness, payload)
    assert not [g for g in out["plan"]["swaps"] if g.get("kind") == "ir"]


# ── Executor fixtures ─────────────────────────────────────────────────

def exec_payload(slots, *, locked=(), injuries=None, ir_capacity=1):
    injuries = injuries or {}
    entries = []
    for pid, slot in slots.items():
        entries.append({
            "playerId": pid,
            "lineupSlotId": slot,
            "lineupLocked": pid in locked,
            "playerPoolEntry": {
                "id": pid,
                "lineupSlotId": slot,
                "lineupLocked": pid in locked,
                "player": {
                    "id": pid,
                    "fullName": f"Player {pid}",
                    "eligibleSlots": [2, 4, 23, 20, 21],
                    "defaultPositionId": 2,
                    "injuryStatus": injuries.get(pid, "ACTIVE"),
                    "proTeamId": 1,
                },
            },
        })
    return {
        "id": int(LEAGUE),
        "scoringPeriodId": 13,
        "teams": [{
            "id": 2, "name": "Team", "owners": [SWID],
            "roster": {"entries": entries},
        }],
        "settings": {
            "rosterSettings": {
                "lineupSlotCounts": {"21": ir_capacity, "20": 6}},
        },
    }


def ir_group(pid, from_slot=20):
    item = {"player_id": pid, "from_slot": from_slot, "to_slot": 21}
    return {
        "kind": "ir", "items": [item], "in": [], "out": [],
        "ir": [{"player_id": pid, "name": f"Player {pid}",
                "from_slot": from_slot, "to_slot": 21, "score": None}],
        "delta": 0.0,
    }


def swap_into_start(in_pid, out_pid, out_to=20, slot=2):
    items = [
        {"player_id": in_pid, "from_slot": 20, "to_slot": slot},
        {"player_id": out_pid, "from_slot": slot, "to_slot": out_to},
    ]
    return {
        "items": items,
        "in": [{"player_id": in_pid, "name": f"Player {in_pid}",
                "from_slot": 20, "to_slot": slot, "score": 18.0}],
        "out": [{"player_id": out_pid, "name": f"Player {out_pid}",
                 "from_slot": slot, "to_slot": out_to, "score": 0.0}],
        "delta": 18.0,
    }


class ExecTransport:
    def __init__(self, payload):
        self.payload = payload
        self.posts = []

    def get_league(self, season, league_id, params):
        return copy.deepcopy(self.payload)

    def post_transaction(self, season, league_id, payload):
        self.posts.append(payload)
        team = self.payload["teams"][0]
        by_pid = {e["playerId"]: e for e in team["roster"]["entries"]}
        for item in payload["items"]:
            entry = by_pid[item["playerId"]]
            entry["lineupSlotId"] = item["toLineupSlotId"]
            entry["playerPoolEntry"]["lineupSlotId"] = item["toLineupSlotId"]
        return 200, {"status": "EXECUTED", "id": "txn"}


@pytest.fixture
def exec_harness(monkeypatch):
    h = {
        "settings": dict(store.DEFAULT_SETTINGS, mode="approve"),
        "kill": False, "access": True, "plan": None,
        "plan_status": {}, "audit": [], "paused_calls": [],
    }

    def make_plan(groups, snapshot, mode="approve"):
        h["plan"] = {
            "id": 7, "account_id": ACCOUNT, "platform": "espn",
            "league_id": LEAGUE, "season": SEASON, "team_id": 2,
            "scoring_period": 13, "mode": mode, "status": "open",
            "snapshot": dict(snapshot), "swaps": groups,
            "lineup_items": [], "issues": [], "coverage_gaps": [],
        }
        return h["plan"]

    h["make_plan"] = make_plan
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda *a: {"espn_s2": "s2", "swid": SWID})
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda *a: {"espn_s2": "s2", "swid": SWID})
    monkeypatch.setattr(autopilot_preview, "autopilot_access",
                        lambda *a: h["access"])
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: {})
    monkeypatch.setattr(store, "get_settings", lambda *a: dict(h["settings"]))
    monkeypatch.setattr(store, "get_kill_switch", lambda *a: h["kill"])
    monkeypatch.setattr(store, "get_plan", lambda pid: h["plan"])
    monkeypatch.setattr(
        store, "set_plan_status",
        lambda pid, status: h["plan_status"].__setitem__(pid, status))
    monkeypatch.setattr(
        store, "set_paused", lambda *a: h["paused_calls"].append(a[-1]))
    monkeypatch.setattr(
        store, "record_audit", lambda *a, **k: h["audit"].append((a, k)))
    return h


def run_exec(h, transport, **kw):
    return exec_mod.execute_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, 7, transport=transport, **kw)


def test_ir_group_executes_and_verifies(exec_harness):
    slots = {2: 2, 113: 20, 5: 4}
    exec_harness["make_plan"]([ir_group(113)], slots)
    transport = ExecTransport(exec_payload(slots, injuries={113: "OUT"}))
    out = run_exec(exec_harness, transport, accepted_groups=[0])
    assert out["status"] == "executed"
    assert len(transport.posts) == 1
    posted = {(i["playerId"], i["toLineupSlotId"])
              for i in transport.posts[0]["items"]}
    assert posted == {(113, 21)}
    assert exec_harness["plan_status"][7] == "executed"


def test_cannot_play_starter_moved_to_ir_is_not_skipped(exec_harness):
    # The whole point of the move is that he cannot play: the
    # ruled-out skip must not fire for an IR destination.
    slots = {102: 2, 110: 20}
    group = swap_into_start(110, 102, out_to=21)
    exec_harness["make_plan"]([group], slots)
    transport = ExecTransport(exec_payload(slots, injuries={102: "OUT"}))
    out = run_exec(exec_harness, transport, accepted_groups=[0])
    assert out["status"] == "executed"
    posted = {(i["playerId"], i["toLineupSlotId"])
              for i in transport.posts[0]["items"]}
    assert posted == {(110, 2), (102, 21)}


def test_protected_player_never_moved_to_ir(exec_harness):
    exec_harness["settings"]["protected_player_ids"] = [113]
    slots = {2: 2, 113: 20}
    exec_harness["make_plan"]([ir_group(113)], slots)
    transport = ExecTransport(exec_payload(slots, injuries={113: "OUT"}))
    out = run_exec(exec_harness, transport, accepted_groups=[0])
    assert out["status"] == "failed"
    assert out["groups"][0]["outcome"] == "failed"
    assert "Protected players are never benched or moved to IR" \
        in out["groups"][0]["detail"]
    assert transport.posts == []


def test_second_ir_move_fails_when_capacity_fills(exec_harness):
    slots = {2: 2, 113: 20, 114: 20}
    exec_harness["make_plan"]([ir_group(113), ir_group(114)], slots)
    transport = ExecTransport(exec_payload(
        slots, injuries={113: "OUT", 114: "OUT"}, ir_capacity=1))
    out = run_exec(exec_harness, transport, accepted_groups=[0, 1])
    assert out["status"] == "partial"
    outcomes = {g["index"]: g["outcome"] for g in out["groups"]}
    assert outcomes == {0: "executed", 1: "failed"}
    failed = next(g for g in out["groups"] if g["index"] == 1)
    assert "IR slot" in failed["detail"]
    assert len(transport.posts) == 1
    posted = {(i["playerId"], i["toLineupSlotId"])
              for i in transport.posts[0]["items"]}
    assert posted == {(113, 21)}


def test_ir_activation_executes(exec_harness):
    slots = {105: 4, 116: 21}
    group = swap_into_start(116, 105, slot=4)
    group["items"][0]["from_slot"] = 21
    group["in"][0]["from_slot"] = 21
    exec_harness["make_plan"]([group], slots)
    transport = ExecTransport(exec_payload(slots))
    out = run_exec(exec_harness, transport, accepted_groups=[0])
    assert out["status"] == "executed"
    posted = {(i["playerId"], i["toLineupSlotId"])
              for i in transport.posts[0]["items"]}
    assert posted == {(116, 4), (105, 20)}


# ── Notifications: Auto-mode gap reporting ────────────────────────────

GAP = {
    "kind": "coverage_gap", "slot": "TE", "slot_id": 6, "reason": "bye",
    "starter_id": 106, "starter_name": "Player te1",
    "targets": [
        {"name": "Player fte2", "score": 14.0},
        {"name": "Player fte3", "score": 12.0},
    ],
}


class _EmailResult:
    ok = True


@pytest.fixture
def sent(monkeypatch):
    captured = {"push": [], "email": [], "queue": [], "cascades": []}

    def _queue_notification(account_id, platform, league_id, season,
                            kind, payload):
        row = {
            "id": len(captured["queue"]) + 1,
            "account_id": account_id, "platform": platform,
            "league_id": league_id, "season": season, "kind": kind,
            "payload": payload,
        }
        captured["queue"].append(row)
        return row["id"]

    def _delete_queued(ids):
        ids = set(ids or [])
        captured["queue"][:] = [
            r for r in captured["queue"] if r["id"] not in ids]
        return len(ids)

    monkeypatch.setattr(
        notify_mod.store, "get_settings",
        lambda *a: {"notify_push": True, "notify_email": True})
    monkeypatch.setattr(
        notify_mod.store, "queue_notification", _queue_notification)
    monkeypatch.setattr(
        notify_mod.store, "list_queued_notifications",
        lambda: list(captured["queue"]))
    monkeypatch.setattr(
        notify_mod.store, "delete_queued_notifications", _delete_queued)
    monkeypatch.setattr(
        notify_mod.store, "list_cascades",
        lambda *a, **kw: [
            c for c in captured["cascades"]
            if kw.get("scoring_period") is None
            or c.get("scoring_period") == kw.get("scoring_period")])
    monkeypatch.setattr(
        notify_mod, "_account_email", lambda account_id: "owner@example.com")
    monkeypatch.setattr(
        "utils.push_notifications._broadcast_account",
        lambda account_id, title, body, url, **kw: captured["push"].append(
            {"title": title, "body": body, "url": url}) or 1)
    monkeypatch.setattr(
        "utils.email.send_email",
        lambda to, subject, html_body, **kw: captured["email"].append(
            {"to": to, "subject": subject, "html": html_body,
             "text": kw.get("text")}) or _EmailResult())
    monkeypatch.setattr(
        "dashboard_services.accounts.get_saved_league_name",
        lambda account_id, platform, league_id: "Josh Allen's Twitter")
    return captured


def test_auto_gap_alarm_held_until_pass_end(sent):
    plan = {"mode": "auto", "scoring_period": 13, "swaps": [],
            "coverage_gaps": [GAP]}
    report = notify_mod.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "no_moves", "groups": []}, plan)
    # Held, not sent: the same pass's cascade step may still fill
    # the gap, so the alarm waits for the pass-end re-check.
    assert report["held"] and not report["sent"]
    assert sent["push"] == [] and sent["email"] == []
    assert len(sent["queue"]) == 1
    assert sent["queue"][0]["kind"] == "gap_alarm"
    # Still open at pass end: the flush dispatches the alarm with
    # its original frame and content.
    notify_mod.flush_queued_notifications()
    push = sent["push"][0]
    assert push["title"] == "Autopilot · Josh Allen's Twitter"
    assert "Coverage gap at TE: Player te1 is on bye" in push["body"]
    assert "Top pickup targets: Player fte2 (14.0), Player fte3 (12.0)" \
        in push["body"]
    assert sent["email"][0]["subject"] == \
        "Autopilot needs your attention · Josh Allen's Twitter"


def test_approve_gap_does_not_force_a_notification(sent):
    plan = {"mode": "approve", "scoring_period": 13, "swaps": [],
            "coverage_gaps": [GAP]}
    report = notify_mod.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "no_moves", "groups": []}, plan)
    assert report["sent"] is False
    assert sent["push"] == [] and sent["email"] == []


def test_auto_gap_rides_alongside_an_executed_move(sent):
    plan = {
        "mode": "auto", "scoring_period": 13,
        "swaps": [{"in": [{"name": "Player rb3"}],
                   "out": [{"name": "Player rb1"}], "delta": 10.0}],
        "coverage_gaps": [GAP],
    }
    result = {"status": "executed",
              "groups": [{"index": 0, "outcome": "executed"}]}
    report = notify_mod.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, result, plan)
    # Nothing sends on the spot: the clean execution queues as a
    # routine report and the gap alarm is held beside it.
    assert not report["sent"] and report["held"]
    assert sent["push"] == [] and sent["email"] == []
    assert len(sent["queue"]) == 2
    notify_mod.flush_queued_notifications()
    bodies = [p["body"] for p in sent["push"]]
    assert any("Lineup set for Week 13" in b for b in bodies)
    assert any("Coverage gap at TE" in b for b in bodies)


def test_ir_group_label_in_plan_waiting(sent):
    plan = {
        "mode": "approve", "scoring_period": 13,
        "swaps": [ir_group(113)],
    }
    plan["swaps"][0]["ir"][0]["name"] = "Player rb4"
    report = notify_mod.notify_plan_waiting(
        ACCOUNT, "espn", LEAGUE, SEASON, plan)
    assert report["sent"]
    body = sent["push"][0]["body"]
    assert "Move Player rb4 to IR" in body
    assert "start score" not in body  # no fake +0.0 delta on IR moves


# ── Scheduled pass: Auto no-moves with gaps still reports ─────────────

def test_run_league_pass_reports_auto_gaps(monkeypatch):
    from dashboard_services import autopilot_schedule as sched

    calls = []
    monkeypatch.setattr(autopilot_preview, "autopilot_access",
                        lambda *a: True)
    monkeypatch.setattr(store, "get_settings",
                        lambda *a: dict(store.DEFAULT_SETTINGS, mode="auto"))
    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan",
        lambda *a, **k: {"status": "no_moves", "plan": {
            "id": 9, "swaps": [], "coverage_gaps": [GAP], "mode": "auto"}})
    monkeypatch.setattr(
        "dashboard_services.autopilot_notify.notify_execution",
        lambda *a: calls.append(a))
    monkeypatch.setattr(
        "dashboard_services.autopilot_notify.notify_plan_waiting",
        lambda *a: calls.append(a))
    out = sched.run_league_pass(ACCOUNT, "espn", LEAGUE, SEASON)
    assert out["outcome"] == "no_moves"
    assert out["gaps"] == 1
    assert len(calls) == 1


def test_run_league_pass_approve_gaps_stay_quiet(monkeypatch):
    from dashboard_services import autopilot_schedule as sched

    calls = []
    monkeypatch.setattr(autopilot_preview, "autopilot_access",
                        lambda *a: True)
    monkeypatch.setattr(
        store, "get_settings",
        lambda *a: dict(store.DEFAULT_SETTINGS, mode="approve"))
    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan",
        lambda *a, **k: {"status": "no_moves", "plan": {
            "id": 9, "swaps": [], "coverage_gaps": [GAP], "mode": "approve"}})
    monkeypatch.setattr(
        "dashboard_services.autopilot_notify.notify_execution",
        lambda *a: calls.append(a))
    monkeypatch.setattr(
        "dashboard_services.autopilot_notify.notify_plan_waiting",
        lambda *a: calls.append(a))
    out = sched.run_league_pass(ACCOUNT, "espn", LEAGUE, SEASON)
    assert out["outcome"] == "no_moves"
    assert calls == []


# ── Page rendering ────────────────────────────────────────────────────

def _page_data(plan, mode="approve"):
    return {
        "settings": dict(store.DEFAULT_SETTINGS, mode=mode),
        "kill_switch": False, "plan": plan, "plan_status": "planned",
        "plan_error": None, "roster": [], "audit": [],
        "scoring_period": 13,
    }


def _plan_with_gap_and_ir():
    return {
        "id": 5, "scoring_period": 13, "issues": [],
        "swaps": [{
            "kind": "ir",
            "items": [{"player_id": 113, "from_slot": 20, "to_slot": 21}],
            "in": [], "out": [],
            "ir": [{"player_id": 113, "name": "Player rb4", "pos": "RB",
                    "from_slot": 20, "to_slot": 21, "score": None}],
            "delta": 0.0,
        }],
        "coverage_gaps": [dict(GAP, targets=[
            {"name": "Player fte2", "pos": "TE", "score": 14.0,
             "availability": "free_agent", "waiver_clear": None},
            {"name": "Player fte3", "pos": "TE", "score": 12.0,
             "availability": "waivers", "waiver_clear": "Tue 6:00 AM ET"},
        ])],
    }


def test_page_renders_gap_block_and_ir_row():
    body = build_autopilot_body(
        "espn", SEASON, LEAGUE, {}, _page_data(_plan_with_gap_and_ir()))
    # The IR move is a normal Accept row.
    assert "Move Player rb4 to IR" in body
    # The gap renders distinctly, with its ranked targets.
    assert "Coverage" in body
    assert "No TE available" in body
    assert "Player te1 is on bye" in body
    assert "Pickup targets, best first:" in body
    assert "Player fte2" in body and "Player fte3" in body
    assert "On waivers, clears Tue 6:00 AM ET" in body
    # Exactly one Accept button (the IR row); the gap offers none.
    assert body.count(">Accept</button>") == 1
    gap_block = body[body.index('<div class="ap-gaprow">'):
                     body.index('id="apAcceptAll"')]
    assert ">Accept</button>" not in gap_block


def test_page_gaps_only_queue_has_no_accept_all():
    plan = {"id": 5, "scoring_period": 13, "issues": [], "swaps": [],
            "coverage_gaps": [GAP]}
    body = build_autopilot_body(
        "espn", SEASON, LEAGUE, {}, _page_data(plan))
    assert "hole Autopilot cannot fill" in body
    assert "No TE available" in body
    assert 'id="apAcceptAll"' not in body
    assert ">Accept</button>" not in body


def test_page_auto_view_shows_gaps():
    body = build_autopilot_body(
        "espn", SEASON, LEAGUE, {},
        _page_data(_plan_with_gap_and_ir(), mode="auto"))
    assert "Coverage gaps the next run cannot fill:" in body
    assert "Player fte2" in body
    assert "Move Player rb4 to IR" in body
