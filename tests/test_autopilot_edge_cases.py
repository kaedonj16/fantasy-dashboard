"""Edge cases: the world changed after the plan was built.

Kaedon's class of problems (2026-11-29): a player who already played
and gets hurt cannot be swapped; a player ruled out after planning
must not be started; a game moved after planning reclassifies its
players; a real-life trade changes a player's team/bye/kickoff;
scheduled runs after the season must no-op quietly.

Fixture world (ESPN scoring period 12, Thanksgiving-shaped slate):
DET kicked off Thu 13:00, ATL plays Sun 13:00, KC Thu 20:20.

Roster (pid: slot): 1: RB starter (ATL), 2: bench (ATL),
3: FLEX starter (DET), 4: bench (DET), 5: WR starter (ATL),
6: bench (ATL). GROUP_A promotes 2 over 1 (ATL), GROUP_B promotes
4 over 3 (DET), GROUP_C promotes 6 over 5 (ATL).
"""
import copy
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("flask")
# The plan/execute import chains pull pandas.
pytest.importorskip("pandas")

from dashboard_services import autopilot_execute as exec_mod
from dashboard_services import autopilot_notify as notify_mod
from dashboard_services import autopilot_plan as plan_mod
from dashboard_services import autopilot_preview
from dashboard_services import autopilot_schedule as sched
from dashboard_services import autopilot_store as store

ET = ZoneInfo("America/New_York")
SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
LEAGUE = "887776065"
SEASON = 2026

PRO_TEAM = {"ATL": 1, "DET": 8, "KC": 12}
BASE_TEAMS = {1: "ATL", 2: "ATL", 3: "DET", 4: "DET", 5: "ATL", 6: "ATL"}
BASE_SLOTS = {1: 2, 2: 20, 3: 23, 4: 20, 5: 4, 6: 20}

KICKOFFS = {
    "DET": datetime(2026, 11, 26, 13, 0, tzinfo=ET),
    "ATL": datetime(2026, 11, 29, 13, 0, tzinfo=ET),
    "KC": datetime(2026, 11, 26, 20, 20, tzinfo=ET),
}
# A complete week (16 teams) with ATL's game moved out of it.
COMPLETE_NO_ATL = {
    team: datetime(2026, 11, 29, 13, 0, tzinfo=ET)
    for team in ("CIN", "CLE", "HOU", "IND", "MIA", "MIN", "TEN",
                 "JAX", "BAL", "NYG", "NYJ", "SEA", "SF", "ARI")
}
COMPLETE_NO_ATL["DET"] = datetime(2026, 11, 26, 13, 0, tzinfo=ET)
COMPLETE_NO_ATL["KC"] = datetime(2026, 11, 26, 20, 20, tzinfo=ET)

THU_NOON = datetime(2026, 11, 26, 12, 0, tzinfo=ET)
THU_AFTER_DET = datetime(2026, 11, 26, 14, 0, tzinfo=ET)


def swap_group(in_pid, in_from, in_to, out_pid):
    items = [
        {"player_id": in_pid, "from_slot": in_from, "to_slot": in_to},
        {"player_id": out_pid, "from_slot": in_to, "to_slot": in_from},
    ]
    return {
        "items": items,
        "in": [{"player_id": in_pid, "name": f"Player {in_pid}",
                "from_slot": in_from, "to_slot": in_to, "score": 18.0}],
        "out": [{"player_id": out_pid, "name": f"Player {out_pid}",
                 "from_slot": in_to, "to_slot": in_from, "score": 8.0}],
        "delta": 10.0,
    }


GROUP_A = swap_group(2, 20, 2, 1)
GROUP_B = swap_group(4, 20, 23, 3)
GROUP_C = swap_group(6, 20, 4, 5)


def make_payload(*, locked=(), injuries=None, teams=None):
    injuries = injuries or {}
    teams = teams or {}
    entries = []
    for pid, slot in BASE_SLOTS.items():
        abbr = teams.get(pid, BASE_TEAMS[pid])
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
                    "eligibleSlots": [2, 4, 23, 20],
                    "defaultPositionId": 2,
                    "injuryStatus": injuries.get(pid, "ACTIVE"),
                    "proTeamId": PRO_TEAM[abbr],
                },
            },
        })
    return {
        "id": int(LEAGUE),
        "scoringPeriodId": 12,
        "teams": [{
            "id": 2, "name": "Team", "owners": [SWID],
            "roster": {"entries": entries},
        }],
        "settings": {},
    }


class FakeTransport:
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


def make_plan(plan_id, groups, mode, snapshot=None):
    return {
        "id": plan_id, "account_id": ACCOUNT, "platform": "espn",
        "league_id": LEAGUE, "season": SEASON, "team_id": 2,
        "scoring_period": 12, "mode": mode, "status": "open",
        "snapshot": dict(snapshot or BASE_SLOTS),
        "swaps": groups, "lineup_items": [], "issues": [],
    }


@pytest.fixture
def harness(monkeypatch):
    h = {
        "settings": dict(store.DEFAULT_SETTINGS, mode="approve"),
        "plans": {},
        "plan_status": {},
        "audit": [],
        "kickoffs": dict(KICKOFFS),
        "build_calls": 0,
        "fresh_build": None,
    }
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda *a: {"espn_s2": "s2", "swid": SWID})
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda *a: {"espn_s2": "s2", "swid": SWID})
    monkeypatch.setattr(autopilot_preview, "autopilot_access",
                        lambda *a: True)
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: dict(h["kickoffs"]))
    monkeypatch.setattr(store, "get_settings", lambda *a: dict(h["settings"]))
    monkeypatch.setattr(store, "get_kill_switch", lambda *a: False)
    monkeypatch.setattr(store, "get_plan", lambda pid: h["plans"].get(pid))
    monkeypatch.setattr(
        store, "set_plan_status",
        lambda pid, status: h["plan_status"].__setitem__(pid, status))
    monkeypatch.setattr(store, "set_paused", lambda *a: None)
    monkeypatch.setattr(
        store, "record_audit", lambda *a, **k: h["audit"].append((a, k)))

    def fake_build_plan(*a, **k):
        h["build_calls"] += 1
        return h["fresh_build"]

    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan", fake_build_plan)
    return h


def run(h, plan_id=7, **kw):
    return exec_mod.execute_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, plan_id, **kw)


def audit_actions(h):
    return [a[4] for a, _k in h["audit"]]


def posted_moves(transport):
    return {(i["playerId"], i["toLineupSlotId"])
            for p in transport.posts for i in p["items"]}


@pytest.fixture
def notify_harness(monkeypatch):
    sent = []
    # Mode approve so tests that also execute a plan in the same test
    # are not refused at the executor's mode gate; notify itself only
    # reads the notify_push / notify_email prefs from settings.
    monkeypatch.setattr(store, "get_settings",
                        lambda *a: dict(store.DEFAULT_SETTINGS,
                                        mode="approve"))
    monkeypatch.setattr(
        notify_mod, "_send",
        lambda *a, **kw: sent.append(a) or {"push": True, "email": True})
    return sent


NOTIFY_PLAN = {"swaps": [GROUP_A, GROUP_B]}


# ── Case 1: already played + hurt is a quiet no-op ─────────────────────

def test_locked_hurt_starter_group_is_a_quiet_skip(harness, notify_harness):
    # Starter 3 (DET) played Thu 13:00 and got hurt: ESPN now flags
    # him locked AND reports him OUT. The plan (built pre-kickoff)
    # would bench him. Nothing can be done: no attempt, no failure.
    harness["plans"][7] = make_plan(7, [GROUP_B], "approve")
    transport = FakeTransport(make_payload(locked=(3,),
                                           injuries={3: "OUT"}))
    out = run(harness, transport=transport, accepted_groups=[0], now=THU_NOON)
    assert out["status"] == "skipped"
    assert out["groups"][0]["outcome"] == "skipped_locked"
    assert transport.posts == []
    actions = audit_actions(harness)
    assert "skipped" in actions and "failed" not in actions
    assert harness["plan_status"][7] == "partial"
    # And the notification layer stays silent about it.
    report = notify_mod.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, out, NOTIFY_PLAN)
    assert report["sent"] is False
    assert notify_harness == []


def test_in_progress_bench_player_cannot_be_promoted(harness):
    # Thu 14:00: DET's game is in progress. ESPN's lock flag has not
    # caught up (all False); the slate alone must bar the promotion.
    harness["plans"][7] = make_plan(7, [GROUP_B], "approve")
    transport = FakeTransport(make_payload())
    out = run(harness, transport=transport, accepted_groups=[0],
              now=THU_AFTER_DET)
    assert out["status"] == "skipped"
    assert out["groups"][0]["outcome"] == "skipped_locked"
    assert "kicked off" in out["groups"][0]["detail"]
    assert transport.posts == []


def test_executed_run_reports_lock_skip_as_informational(harness,
                                                         notify_harness):
    # Group B locks (DET kicked off), group A still executes: the
    # notification is the normal "set your lineup" frame (PR #3308's
    # league-name copy, reconciled onto this branch), with the skip
    # as a plain Not applied line, never a failure.
    harness["plans"][7] = make_plan(7, [GROUP_A, GROUP_B], "approve")
    transport = FakeTransport(make_payload())
    out = run(harness, transport=transport, accepted_groups=[0, 1],
              now=THU_AFTER_DET)
    assert out["status"] == "partial"
    report = notify_mod.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, out, NOTIFY_PLAN)
    assert report["sent"] is True
    # _send's signature: (account, platform, league, season,
    # settings, push_title, push_lines, email_subject, email_opener,
    # email_lines), with league_name passed as a keyword.
    (_acct, _plat, _lg, _sn, _settings, _push_title, push_lines,
     subject, _opener, detail_lines) = notify_harness[0]
    assert subject.startswith("Autopilot set your lineup")
    assert push_lines[0].startswith("Lineup set")
    assert any("Not applied" in line for line in detail_lines)
    assert not any("Failed:" in line for line in detail_lines)


# ── Case 2: status changed between plan and execution ──────────────────

def test_promotion_ruled_out_between_plan_and_execute(harness):
    # Bench player 2 (ATL, plays Sunday) was healthy at plan time and
    # is ruled OUT on the fresh read. Starting him is a zero: his
    # group is skipped informationally; the DET group still executes.
    harness["plans"][7] = make_plan(7, [GROUP_A, GROUP_B], "approve")
    transport = FakeTransport(make_payload(injuries={2: "OUT"}))
    out = run(harness, transport=transport, accepted_groups=[0, 1],
              now=THU_NOON)
    by_index = {g["index"]: g for g in out["groups"]}
    assert by_index[0]["outcome"] == "skipped_status"
    assert "ruled out" in by_index[0]["detail"]
    assert by_index[1]["outcome"] == "executed"
    assert out["status"] == "partial"
    assert posted_moves(transport) == {(4, 23), (3, 20)}
    actions = audit_actions(harness)
    assert "failed" not in actions


def test_suspension_also_blocks_a_promotion(harness):
    harness["plans"][7] = make_plan(7, [GROUP_A], "approve")
    transport = FakeTransport(make_payload(injuries={2: "SUSPENSION"}))
    out = run(harness, transport=transport, accepted_groups=[0], now=THU_NOON)
    assert out["groups"][0]["outcome"] == "skipped_status"
    assert transport.posts == []


def test_stale_starter_triggers_one_replan_in_auto(harness):
    # Untouched starter 5 (WR, ATL) is ruled OUT after the Auto plan
    # was built. The run replans once against fresh data and executes
    # the fresh plan (which benches 5 for 6) instead of the stale one.
    harness["settings"]["mode"] = "auto"
    harness["plans"][7] = make_plan(7, [GROUP_A], "auto")
    harness["plans"][8] = make_plan(8, [GROUP_C], "auto")
    harness["fresh_build"] = {"status": "planned",
                              "plan": harness["plans"][8]}
    transport = FakeTransport(make_payload(injuries={5: "OUT"}))
    out = run(harness, transport=transport, now=THU_NOON)
    assert harness["build_calls"] == 1
    assert out["replanned"] is True
    assert out["replanned_from"] == 7
    assert out["plan"]["id"] == 8
    assert out["status"] == "executed"
    assert posted_moves(transport) == {(6, 4), (5, 20)}
    assert not out.get("needs_attention")


def test_replan_guard_and_needs_attention_when_unfixable(harness):
    # The fresh plan still cannot fix starter 5 (its only group is the
    # unrelated GROUP_A): exactly one replan happens, the valid group
    # executes, and the run honestly flags needs_attention.
    harness["settings"]["mode"] = "auto"
    harness["plans"][7] = make_plan(7, [GROUP_A], "auto")
    harness["plans"][8] = make_plan(8, [GROUP_A], "auto")
    harness["fresh_build"] = {"status": "planned",
                              "plan": harness["plans"][8]}
    transport = FakeTransport(make_payload(injuries={5: "OUT"}))
    out = run(harness, transport=transport, now=THU_NOON)
    assert harness["build_calls"] == 1  # the guard: never a second replan
    assert out["needs_attention"] is True
    assert out["stale_starters"] == ["Player 5"]
    assert posted_moves(transport) == {(2, 2), (1, 20)}
    assert any(k.get("verification") == "stale_starter"
               for _a, k in harness["audit"])


def test_approve_mode_stale_starter_flags_attention_without_replan(harness):
    # Approve mode never executes a plan the user did not accept: the
    # accepted group runs, no replan is attempted, and the stale
    # starter is flagged for the owner's attention.
    harness["plans"][7] = make_plan(7, [GROUP_A], "approve")
    transport = FakeTransport(make_payload(injuries={5: "OUT"}))
    out = run(harness, transport=transport, accepted_groups=[0], now=THU_NOON)
    assert harness["build_calls"] == 0
    assert out["status"] == "executed"
    assert out["needs_attention"] is True
    assert out["stale_starters"] == ["Player 5"]
    assert posted_moves(transport) == {(2, 2), (1, 20)}


def test_needs_attention_notification_actually_sends(notify_harness):
    result = {"status": "nothing_to_do", "groups": [],
              "needs_attention": True, "stale_starters": ["Player 5"]}
    report = notify_mod.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, result, NOTIFY_PLAN)
    assert report["sent"] is True
    (_a, _p, _l, _s, _settings, _push_title, push_lines,
     subject, _opener, detail_lines) = notify_harness[0]
    assert subject.startswith("Autopilot needs your attention")
    assert push_lines[0] == "A move needs your attention."
    assert any("Player 5" in line for line in detail_lines)


# ── Case 3: game moved after the plan was built ────────────────────────

def test_kickoff_moved_earlier_locks_the_group(harness):
    # ATL's game was moved from Sunday to Wednesday and has already
    # been played: the fresh slate (not the plan's build-time view)
    # locks the ATL group.
    harness["kickoffs"] = dict(KICKOFFS)
    harness["kickoffs"]["ATL"] = datetime(2026, 11, 25, 20, 0, tzinfo=ET)
    harness["plans"][7] = make_plan(7, [GROUP_A], "approve")
    transport = FakeTransport(make_payload())
    out = run(harness, transport=transport, accepted_groups=[0], now=THU_NOON)
    assert out["groups"][0]["outcome"] == "skipped_locked"
    assert "kicked off" in out["groups"][0]["detail"]
    assert transport.posts == []


def test_game_moved_out_of_week_skips_promotion(harness):
    # Complete slate, ATL absent from it: ATL's game left the week.
    # Promoting an ATL player would start a zero, so GROUP_A is
    # skipped; the DET group executes; and the ATL starters the plan
    # leaves behind are honestly flagged (their replacement has no
    # game either).
    harness["kickoffs"] = dict(COMPLETE_NO_ATL)
    harness["plans"][7] = make_plan(7, [GROUP_A, GROUP_B], "approve")
    transport = FakeTransport(make_payload())
    out = run(harness, transport=transport, accepted_groups=[0, 1],
              now=THU_NOON)
    by_index = {g["index"]: g for g in out["groups"]}
    assert by_index[0]["outcome"] == "skipped_status"
    assert "moved out of this week" in by_index[0]["detail"]
    assert by_index[1]["outcome"] == "executed"
    assert out["needs_attention"] is True
    assert "Player 1" in out["stale_starters"]


def test_partial_slate_never_means_no_game(harness):
    # The thin 3-team fixture map must NOT trigger no-game reasoning:
    # with an incomplete slate the same ATL promotion executes.
    harness["plans"][7] = make_plan(7, [GROUP_A], "approve")
    transport = FakeTransport(make_payload())
    out = run(harness, transport=transport, accepted_groups=[0], now=THU_NOON)
    assert out["status"] == "executed"
    assert posted_moves(transport) == {(2, 2), (1, 20)}


# ── Case 4: real-life team change mid-week ─────────────────────────────

def test_team_changed_between_plan_and_execute(harness):
    # Player 2 was an ATL (Sunday) player at plan time; by execution
    # he has been traded to DET, whose game already kicked off. The
    # fresh entry's team governs: he is locked, the group is skipped.
    harness["plans"][7] = make_plan(7, [GROUP_A], "approve")
    transport = FakeTransport(make_payload(teams={2: "DET"}))
    out = run(harness, transport=transport, accepted_groups=[0],
              now=THU_AFTER_DET)
    assert out["groups"][0]["outcome"] == "skipped_locked"
    assert transport.posts == []


# ── Case 5: season over / no-games week is a quiet no-op ───────────────

def _row(week, gameday, gametime, away, home):
    return {
        "season": "2026", "game_type": "REG", "week": str(week),
        "gameday": gameday, "gametime": gametime,
        "away_team": away, "home_team": home,
    }


SEASON_SLATE = [
    _row(12, "2026-11-26", "13:00", "CHI", "DET"),
    _row(12, "2026-11-29", "13:00", "NO", "CIN"),
    _row(14, "2026-12-10", "20:15", "MIN", "NE"),
    _row(14, "2026-12-13", "13:00", "TB", "BAL"),
]


def test_scheduled_runs_after_season_end_are_not_due(monkeypatch):
    passes = []
    monkeypatch.setattr(sched, "_schedule_rows", lambda: list(SEASON_SLATE))
    monkeypatch.setattr(sched, "_candidate_leagues", lambda: [
        {"account_id": ACCOUNT, "platform": "espn",
         "league_id": LEAGUE, "season": SEASON},
    ])
    monkeypatch.setattr(
        sched, "run_league_pass",
        lambda *a, **k: passes.append(a) or {"outcome": "executed"})
    monkeypatch.setattr(store, "get_settings",
                        lambda *a: {"mode": "auto"})
    monkeypatch.setattr(store, "plan_exists_since", lambda *a, **k: False)
    # March 2027: the 2026 season is long over. No window is due, no
    # pass runs, nothing is planned or notified.
    summary = sched.run_scheduled_runs(
        now=datetime(2027, 3, 4, 17, 0, tzinfo=timezone.utc))
    assert passes == []
    assert summary["not_due"] == 1
    assert summary["errors"] == 0
    assert summary["details"][0]["outcome"] == "not_due"


def test_league_pass_with_no_moves_is_quiet(monkeypatch):
    notify_calls = []
    monkeypatch.setattr(autopilot_preview, "autopilot_access",
                        lambda *a: True)
    monkeypatch.setattr(store, "get_settings",
                        lambda *a: dict(store.DEFAULT_SETTINGS, mode="auto"))
    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan",
        lambda *a, **k: {"status": "no_moves",
                         "plan": {"id": 9, "swaps": []}})
    monkeypatch.setattr(
        "dashboard_services.autopilot_notify.notify_execution",
        lambda *a: notify_calls.append(a))
    monkeypatch.setattr(
        "dashboard_services.autopilot_notify.notify_plan_waiting",
        lambda *a: notify_calls.append(a))
    out = sched.run_league_pass(ACCOUNT, "espn", LEAGUE, SEASON)
    assert out["outcome"] == "no_moves"
    assert notify_calls == []


# ── Plan builder: a game moved out of the week (case 3 at build time) ──

CANON = {
    "101": "q1", "102": "rb1", "103": "rb2", "104": "wr1", "105": "wr2",
    "106": "te1", "107": "wr3", "108": "k1", "-16007": "KC",
    "110": "rb3", "111": "wr4", "112": "qb2", "113": "rb4", "114": "te2",
    "115": "wr5", "116": "wr6",
}
POS = {
    "q1": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB", "rb4": "RB",
    "wr1": "WR", "wr2": "WR", "wr3": "WR", "wr4": "WR", "wr5": "WR",
    "wr6": "WR", "te1": "TE", "te2": "TE", "k1": "K", "KC": "DEF",
    "qb2": "QB",
}
POS_ID = {"QB": 1, "RB": 2, "WR": 3, "TE": 4, "K": 5, "DEF": 16}
ELIGIBLE = {
    "QB": [0, 20], "RB": [2, 23, 20], "WR": [4, 23, 20], "TE": [6, 23, 20],
    "K": [17, 20], "DEF": [16, 20],
}
SCORES = {
    "q1": 20, "rb1": 20, "rb2": 19, "wr1": 14, "wr2": 13, "te1": 10,
    "wr3": 19, "k1": 8, "KC": 7, "rb3": 12, "wr4": 9, "qb2": 18,
    "rb4": 5, "te2": 6, "wr5": 11,
}
PLAN_SLOTS = {
    101: 0, 102: 2, 103: 2, 104: 4, 105: 4, 106: 6, 107: 23, 108: 17,
    -16007: 16, 110: 20, 111: 20, 112: 20, 113: 20, 114: 20, 115: 20,
    116: 21,
}
SLOT_COUNTS = {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "17": 1, "16": 1,
               "20": 6, "21": 1}


def _plan_payload(pro_teams):
    entries = []
    for pid, slot in PLAN_SLOTS.items():
        canon = CANON[str(pid)]
        entries.append({
            "playerId": pid,
            "lineupSlotId": slot,
            "lineupLocked": False,
            "playerPoolEntry": {
                "id": pid,
                "lineupSlotId": slot,
                "lineupLocked": False,
                "player": {
                    "id": pid,
                    "fullName": f"Player {canon}",
                    "eligibleSlots": ELIGIBLE[POS[canon]],
                    "defaultPositionId": POS_ID[POS[canon]],
                    "injuryStatus": "ACTIVE",
                    "proTeamId": PRO_TEAM[pro_teams.get(pid, "ATL")],
                },
            },
        })
    return {
        "id": int(LEAGUE),
        "scoringPeriodId": 12,
        "teams": [{
            "id": 2, "name": "Team", "owners": [SWID],
            "roster": {"entries": entries},
        }],
        "settings": {
            "scoringSettings": {"scoringItems": []},
            "rosterSettings": {"lineupSlotCounts": SLOT_COUNTS},
        },
    }


def _plan_bundles():
    return {
        canon: {
            "pos": POS[canon], "proj_pts": float(score),
            "recent_ppg": float(score), "season_ppg": float(score),
            "last4_ppg": float(score), "played_games": 8,
            "on_bye": False, "injury_status": None,
            "team": "ATL", "opponent": "MIN",
        }
        for canon, score in SCORES.items()
    }


class _PlanTransport:
    def __init__(self, payload):
        self.payload = payload

    def get_league(self, season, league_id, params):
        return copy.deepcopy(self.payload)


@pytest.fixture
def plan_harness(monkeypatch):
    h = {"kickoffs": {}}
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
    bundles = _plan_bundles()
    monkeypatch.setattr(
        "data_building.start_score_bundle.load_start_score_bundles_for_scoring",
        lambda season, week, scoring, pids: {
            p: bundles[p] for p in pids if p in bundles})
    monkeypatch.setattr(plan_mod, "_def_rank", lambda *a: (None, 32))
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: dict(h["kickoffs"]))
    monkeypatch.setattr(store, "get_settings",
                        lambda *a: dict(store.DEFAULT_SETTINGS,
                                        mode="approve"))
    monkeypatch.setattr(store, "get_kill_switch", lambda *a: False)
    monkeypatch.setattr(
        store, "save_plan",
        lambda *a: dict(a[4], id=100, status="open", account_id=a[0],
                        platform=a[1], league_id=a[2], season=a[3]))
    monkeypatch.setattr(store, "record_audit", lambda *a, **k: None)
    return h


def test_plan_benches_starter_whose_game_left_the_week(plan_harness):
    # rb1 (102, ATL) is the roster's best RB (20) and bench rb3 (110,
    # DET) is a 12 who improves nothing on score (see the control
    # test below). With a complete slate that has no ATL game, the
    # ATL starters are priced at 0 and rb3 is promoted over one of
    # them: the no-game zeroing is the only thing that can put him in.
    plan_harness["kickoffs"] = dict(COMPLETE_NO_ATL)
    payload = _plan_payload({103: "DET", 110: "DET"})
    out = plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON,
        transport=_PlanTransport(payload), now=THU_NOON)
    swaps = out["plan"]["swaps"]
    assert any([e["player_id"] for e in s["in"]] == [110] for s in swaps)
    assert any(i.get("kind") == "no_game" and i.get("name") == "Player rb1"
               for i in out["plan"]["issues"])


def test_plan_ignores_absence_on_a_partial_slate(plan_harness):
    # Same roster, but the slate load only knows two teams: absence
    # proves nothing, rb1 keeps his 20 and nobody is swapped.
    plan_harness["kickoffs"] = {
        "DET": datetime(2026, 11, 26, 13, 0, tzinfo=ET),
        "KC": datetime(2026, 11, 26, 20, 20, tzinfo=ET),
    }
    payload = _plan_payload({103: "DET", 110: "DET"})
    out = plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON,
        transport=_PlanTransport(payload), now=THU_NOON)
    assert out["status"] == "no_moves"
    assert out["plan"]["swaps"] == []
