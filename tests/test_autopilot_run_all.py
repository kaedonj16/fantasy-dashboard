"""Run all now (Autopilot, My Leagues bar).

One tap on the My Leagues bar runs the Autopilot pass for every
league the account has it on for. These tests pin the contract on
the UI suite's fakes: enumeration is the scheduler's own settings
source scoped to the acting account and filtered through
autopilot_access (Off, Sleeper, Yahoo, unusable, and other accounts
excluded entirely); an Auto league executes through the fake
transport while an Approve league only queues and notifies; paused
and kill-switched leagues come back skipped with their reasons and
no ESPN writes; a league already mid-run is skipped, never
double-run; one league's failure never stops the rest; the endpoint
404s with no session and otherwise only ever runs the caller's own
leagues; and the button renders only when at least one usable
league is on.
"""
import copy
import json
import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services import (
    autopilot_notify,
    autopilot_preview,
    autopilot_schedule,
    autopilot_store as store,
)

SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
OTHER_ACCOUNT = 999
LEAGUE = "887776065"
OTHER_LEAGUE = "2129982245"
UNUSABLE = "999999"
OFF_LEAGUE = "777001"
SEASON = 2026
OWNER_EMAIL = "owner@example.com"
NAMES = {LEAGUE: "Josh Allen's Twitter", OTHER_LEAGUE: "The Gridiron"}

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
    "q1": 20, "rb1": 8, "rb2": 15, "wr1": 14, "wr2": 13, "te1": 10,
    "wr3": 12, "k1": 8, "KC": 7, "rb3": 18, "wr4": 9, "qb2": 18,
    "rb4": 5, "te2": 6, "wr5": 11,
}
BASE_SLOTS = {
    101: 0, 102: 2, 103: 2, 104: 4, 105: 4, 106: 6, 107: 23, 108: 17,
    -16007: 16, 110: 20, 111: 20, 112: 20, 113: 20, 114: 20, 115: 20,
    116: 21,
}
SLOT_COUNTS = {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "17": 1, "16": 1,
               "20": 6, "21": 1}


def make_payload(league_id=LEAGUE):
    entries = []
    for pid, slot in BASE_SLOTS.items():
        canon = CANON[str(pid)]
        pos = POS[canon]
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
                    "eligibleSlots": ELIGIBLE[pos],
                    "defaultPositionId": POS_ID[pos],
                    "injuryStatus": "ACTIVE",
                    "proTeamId": 1,
                },
            },
        })
    return {
        "id": int(league_id),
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


def make_bundles():
    out = {}
    for canon, score in SCORES.items():
        out[canon] = {
            "pos": POS[canon], "proj_pts": float(score),
            "recent_ppg": float(score), "season_ppg": float(score),
            "last4_ppg": float(score), "played_games": 8,
            "on_bye": False, "injury_status": None,
            "team": "KC", "opponent": "DEN",
        }
    return out


class FakeTransport:
    """One shared mutable state across every constructed instance."""

    state = None  # {"payloads": {league_id: payload}, "posts": [...]}

    def __init__(self, *a, **k):
        pass

    @classmethod
    def reset(cls):
        cls.state = {
            "payloads": {LEAGUE: make_payload(LEAGUE),
                         OTHER_LEAGUE: make_payload(OTHER_LEAGUE)},
            "posts": [],
        }

    def get_league(self, season, league_id, params):
        return copy.deepcopy(self.state["payloads"][str(league_id)])

    def get_free_agents(self, season, league_id, filter_obj):
        return {"players": []}

    def post_transaction(self, season, league_id, payload):
        self.state["posts"].append((str(league_id), payload))
        team = self.state["payloads"][str(league_id)]["teams"][0]
        by_pid = {e["playerId"]: e for e in team["roster"]["entries"]}
        for item in payload["items"]:
            entry = by_pid[item["playerId"]]
            entry["lineupSlotId"] = item["toLineupSlotId"]
            entry["playerPoolEntry"]["lineupSlotId"] = item["toLineupSlotId"]
        return 200, {"status": "EXECUTED", "id": "txn"}


# ── Store fake (mirrors tests/test_autopilot_ui.py, plus the Run all
#    candidate query and quiet cascade reads) ─────────────────────────

class FakeCursor:
    def __init__(self, one=None, all_=None):
        self._one = one
        self._all = all_ or []

    def fetchone(self):
        return self._one

    def fetchall(self):
        return list(self._all)


class FakeConn:
    def __init__(self):
        self.settings = {}
        self.account_state = {}
        self.plans = {}
        self.audit = []
        self._next_plan_id = 1

    def commit(self):
        pass

    def execute(self, sql, params=None):
        sql_n = " ".join(str(sql).split())
        params = params or ()
        if sql_n.startswith(("CREATE TABLE", "CREATE INDEX", "ALTER TABLE")):
            return FakeCursor()
        if "INSERT INTO autopilot_settings" in sql_n:
            (account_id, platform, league_id, season, mode, lineups,
             problem_only, push, email, protected, paused, waivers,
             cap_claim, cap_week) = params
            self.settings[(account_id, platform, league_id, season)] = {
                "account_id": account_id, "platform": platform,
                "league_id": league_id, "season": season, "mode": mode,
                "lineups_enabled": lineups, "problem_slots_only": problem_only,
                "notify_push": push, "notify_email": email,
                "protected_player_ids": json.loads(protected),
                "paused": paused, "waivers_enabled": waivers,
                "faab_cap_per_claim": cap_claim,
                "faab_cap_per_week": cap_week,
            }
            return FakeCursor()
        if "SELECT account_id, platform, league_id, season" in sql_n \
                and "FROM autopilot_settings" in sql_n:
            rows = [dict(s) for s in self.settings.values()
                    if s["account_id"] == params[0] and s["mode"] != "off"]
            rows.sort(key=lambda s: (s["platform"], s["league_id"]))
            return FakeCursor(all_=rows)
        if "SELECT * FROM autopilot_settings" in sql_n:
            row = self.settings.get(tuple(params))
            return FakeCursor(one=dict(row) if row else None)
        if "SELECT kill_switch FROM autopilot_account_state" in sql_n:
            on = self.account_state.get(params[0])
            return FakeCursor(one={"kill_switch": on} if on is not None else None)
        if "INSERT INTO autopilot_account_state" in sql_n:
            self.account_state[params[0]] = params[1]
            return FakeCursor()
        if "UPDATE autopilot_plans SET status = 'superseded'" in sql_n:
            for plan in self.plans.values():
                if (plan["account_id"], plan["platform"], plan["league_id"],
                        plan["season"]) == tuple(params) and plan["status"] == "open":
                    plan["status"] = "superseded"
            return FakeCursor()
        if "INSERT INTO autopilot_plans" in sql_n:
            (account_id, platform, league_id, season, team_id, period, mode,
             snapshot, snap_hash, swaps, items, issues, gaps,
             upgrades) = params
            pid = self._next_plan_id
            self._next_plan_id += 1
            row = {
                "id": pid, "account_id": account_id, "platform": platform,
                "league_id": league_id, "season": season, "team_id": team_id,
                "scoring_period": period, "mode": mode, "status": "open",
                "snapshot": json.loads(snapshot), "snapshot_hash": snap_hash,
                "swaps": json.loads(swaps), "lineup_items": json.loads(items),
                "issues": json.loads(issues),
                "coverage_gaps": json.loads(gaps),
                "waiver_upgrades": json.loads(upgrades),
            }
            self.plans[pid] = row
            return FakeCursor(one=dict(row))
        if "SELECT * FROM autopilot_plans WHERE id = %s" in sql_n:
            row = self.plans.get(params[0])
            return FakeCursor(one=dict(row) if row else None)
        if "SELECT * FROM autopilot_plans" in sql_n:
            open_ = [p for p in self.plans.values()
                     if (p["account_id"], p["platform"], p["league_id"],
                         p["season"]) == tuple(params[:4]) and p["status"] == "open"]
            row = max(open_, key=lambda p: p["id"]) if open_ else None
            return FakeCursor(one=dict(row) if row else None)
        if "UPDATE autopilot_plans SET status = %s" in sql_n:
            self.plans[params[1]]["status"] = params[0]
            return FakeCursor()
        if "INSERT INTO autopilot_audit" in sql_n:
            keys = ("account_id", "platform", "league_id", "season", "plan_id",
                    "scoring_period", "action", "mode", "player_id",
                    "player_name", "from_slot", "to_slot", "score_delta",
                    "detail", "verification", "espn_status")
            row = dict(zip(keys, params))
            row["id"] = len(self.audit) + 1
            self.audit.append(row)
            return FakeCursor()
        if "SELECT * FROM autopilot_audit" in sql_n:
            rows = [r for r in self.audit
                    if (r["account_id"], r["platform"], r["league_id"],
                        r["season"]) == tuple(params[:4])]
            rows.sort(key=lambda r: -r["id"])
            return FakeCursor(all_=rows[:params[4]])
        if "FROM autopilot_waiver_cascades" in sql_n:
            return FakeCursor(all_=[])
        if "INTO autopilot_waiver_cascades" in sql_n:
            return FakeCursor(one=None)
        if "autopilot_waiver_cascades" in sql_n:
            return FakeCursor(all_=[])
        raise AssertionError(f"Unexpected SQL: {sql_n}")


class _Ctx:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, *exc):
        return False


@pytest.fixture
def env(monkeypatch):
    """Real store over FakeConn + fake ESPN + pilot access matrix,
    with the candidate query's connection patched to the same fake
    (autopilot_schedule reads it through dashboard_services.db)."""
    conn = FakeConn()
    monkeypatch.setattr(store, "_conn", lambda: _Ctx(conn))
    monkeypatch.setattr(store, "_TABLES_READY", False)
    monkeypatch.setattr(
        "dashboard_services.db.get_conn", lambda *a, **k: _Ctx(conn))
    FakeTransport.reset()
    monkeypatch.setattr(
        "dashboard_services.providers.espn_writes.EspnTransport",
        FakeTransport)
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
    bundles = make_bundles()
    monkeypatch.setattr(
        "data_building.start_score_bundle.load_start_score_bundles_for_scoring",
        lambda season, week, scoring, pids: {
            p: bundles[p] for p in pids if p in bundles})
    from dashboard_services import autopilot_plan as plan_mod
    monkeypatch.setattr(plan_mod, "_def_rank", lambda *a: (None, 32))
    # No schedule locks: the plan builder's slate source is the real
    # nflverse file otherwise, and once the fixture week's real KC
    # kickoff passes, every fixture player reads as locked and the
    # plan comes back with no moves.
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.schedule_locked_teams",
        lambda *a, **k: set())
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: {})
    monkeypatch.setattr(
        autopilot_preview, "autopilot_access",
        lambda account_id, platform, league_id, season: (
            account_id == ACCOUNT and platform == "espn"
            and str(league_id) in (LEAGUE, OTHER_LEAGUE)))
    monkeypatch.setattr(
        autopilot_notify, "_league_name",
        lambda a, p, l: NAMES.get(str(l), ""))
    notes = {"executed": [], "waiting": []}
    monkeypatch.setattr(
        autopilot_notify, "notify_execution",
        lambda *a: notes["executed"].append(a))
    monkeypatch.setattr(
        autopilot_notify, "notify_plan_waiting",
        lambda *a: notes["waiting"].append(a))
    return {"conn": conn, "notes": notes}


def _session(client, account_id=ACCOUNT, email=OWNER_EMAIL):
    with client.session_transaction() as sess:
        sess["account_id"] = account_id
        sess["account_email"] = email


def _seed(league_id, platform="espn", account_id=ACCOUNT, **updates):
    store.save_settings(account_id, platform, league_id, SEASON, updates)


def _by_league(summary):
    return {e["league_id"]: e for e in summary["leagues"]}


def _plan_for(env, league_id):
    plans = [p for p in env["conn"].plans.values()
             if p["league_id"] == league_id]
    assert plans, f"no plan stored for {league_id}"
    return max(plans, key=lambda p: p["id"])


# ── The batch: Auto executes, Approve queues ───────────────────────────

def test_run_all_auto_executes_and_approve_queues(
        offline_client, env, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PREVIEW_EMAILS", OWNER_EMAIL)
    _seed(LEAGUE, mode="auto")
    _seed(OTHER_LEAGUE, mode="approve")
    _session(offline_client)

    resp = offline_client.post("/api/autopilot/run-all", json={})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["ran"] == 2 and data["skipped"] == 0 and data["failed"] == 0

    entries = _by_league(data)
    auto = entries[LEAGUE]
    assert auto["status"] == "ran" and auto["outcome"] == "executed"
    assert auto["name"] == "Josh Allen's Twitter"
    assert auto["executed"] == len(_plan_for(env, LEAGUE)["swaps"]) > 0
    assert auto["queued"] == 0
    approve = entries[OTHER_LEAGUE]
    assert approve["status"] == "ran" and approve["outcome"] == "queued"
    assert approve["queued"] == len(
        _plan_for(env, OTHER_LEAGUE)["swaps"]) > 0
    assert approve["executed"] == 0
    assert data["executed"] == auto["executed"]
    assert data["queued"] == approve["queued"]

    # Only the Auto league wrote to ESPN; both owners' notices fired.
    posts = FakeTransport.state["posts"]
    assert len(posts) == 1 and posts[0][0] == LEAGUE
    assert len(env["notes"]["executed"]) == 1
    assert len(env["notes"]["waiting"]) == 1


# ── Enumeration: only this account's usable, on leagues ────────────────

def test_run_all_enumeration_excludes_off_other_platforms_and_accounts(env):
    _seed(LEAGUE, mode="auto")
    _seed(OTHER_LEAGUE, mode="approve")
    _seed(OFF_LEAGUE, mode="off")                       # mode Off
    _seed(UNUSABLE, mode="auto")                        # gate rejects it
    _seed("31337", platform="sleeper", mode="auto")     # not ESPN
    _seed("1307110", platform="yahoo", mode="auto")     # not ESPN
    _seed(LEAGUE, account_id=OTHER_ACCOUNT, mode="auto")  # not his

    summary = autopilot_schedule.run_account_passes(
        ACCOUNT, transport=FakeTransport())

    assert {e["league_id"] for e in summary["leagues"]} == {
        LEAGUE, OTHER_LEAGUE}
    assert summary["ran"] == 2
    # Nothing was planned or written for the excluded rows, and the
    # other account's row was never touched.
    assert {p["league_id"] for p in env["conn"].plans.values()} == {
        LEAGUE, OTHER_LEAGUE}
    assert all(p["account_id"] == ACCOUNT
               for p in env["conn"].plans.values())
    assert {post[0] for post in FakeTransport.state["posts"]} == {LEAGUE}


# ── Skips: paused, kill switch, already running ────────────────────────

def test_run_all_paused_league_skips_without_writes(env):
    _seed(LEAGUE, mode="auto", paused=True)
    _seed(OTHER_LEAGUE, mode="approve")

    summary = autopilot_schedule.run_account_passes(
        ACCOUNT, transport=FakeTransport())

    entries = _by_league(summary)
    assert entries[LEAGUE]["status"] == "skipped"
    assert entries[LEAGUE]["reason"] == "paused"
    assert entries[OTHER_LEAGUE]["status"] == "ran"
    assert summary["skipped"] == 1 and summary["ran"] == 1
    # The paused league never reached ESPN or the plan store.
    assert FakeTransport.state["posts"] == []
    assert {p["league_id"] for p in env["conn"].plans.values()} == {
        OTHER_LEAGUE}


def test_run_all_kill_switch_skips_everything(
        offline_client, env, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PREVIEW_EMAILS", OWNER_EMAIL)
    _seed(LEAGUE, mode="auto")
    _seed(OTHER_LEAGUE, mode="approve")
    store.set_kill_switch(ACCOUNT, True)
    _session(offline_client)

    resp = offline_client.post("/api/autopilot/run-all", json={})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ran"] == 0 and data["failed"] == 0
    assert data["skipped"] == 2
    assert {e["reason"] for e in data["leagues"]} == {"the kill switch is on"}
    assert FakeTransport.state["posts"] == []
    assert env["conn"].plans == {}


def test_run_all_locked_league_skips_and_the_rest_run(env):
    _seed(LEAGUE, mode="auto")
    _seed(OTHER_LEAGUE, mode="approve")
    lock = autopilot_schedule._league_lock(
        autopilot_schedule._league_key(ACCOUNT, "espn", LEAGUE, SEASON))
    lock.acquire()
    try:
        summary = autopilot_schedule.run_account_passes(
            ACCOUNT, transport=FakeTransport())
    finally:
        lock.release()

    entries = _by_league(summary)
    assert entries[LEAGUE]["status"] == "skipped"
    assert entries[LEAGUE]["reason"] == "already running"
    assert entries[OTHER_LEAGUE]["status"] == "ran"
    assert summary["skipped"] == 1 and summary["ran"] == 1
    assert FakeTransport.state["posts"] == []


# ── Failure isolation ──────────────────────────────────────────────────

def test_run_all_one_failure_does_not_stop_the_rest(env, monkeypatch):
    _seed(LEAGUE, mode="auto")
    _seed(OTHER_LEAGUE, mode="approve")
    from dashboard_services import autopilot_plan

    real_build = autopilot_plan.build_plan

    def flaky(account_id, platform, league_id, season, **k):
        if str(league_id) == OTHER_LEAGUE:
            raise RuntimeError("boom")
        return real_build(account_id, platform, league_id, season, **k)

    monkeypatch.setattr(autopilot_plan, "build_plan", flaky)

    summary = autopilot_schedule.run_account_passes(
        ACCOUNT, transport=FakeTransport())

    entries = _by_league(summary)
    assert entries[OTHER_LEAGUE]["status"] == "failed"
    assert entries[LEAGUE]["status"] == "ran"
    assert summary["ran"] == 1 and summary["failed"] == 1
    assert summary["skipped"] == 0
    assert summary["executed"] == entries[LEAGUE]["executed"] > 0
    assert {post[0] for post in FakeTransport.state["posts"]} == {LEAGUE}


# ── Endpoint gate ──────────────────────────────────────────────────────

def test_run_all_endpoint_requires_session_and_runs_only_own_leagues(
        offline_client, env):
    _seed(LEAGUE, mode="auto")

    # No session at all: the surface does not exist.
    resp = offline_client.post("/api/autopilot/run-all", json={})
    assert resp.status_code == 404
    # A signed-in account gets an answer, but the batch only ever
    # runs that account's own leagues: this account has none on,
    # so the owner's seeded league is never touched.
    _session(offline_client, account_id=OTHER_ACCOUNT,
             email="intruder@example.com")
    resp = offline_client.post("/api/autopilot/run-all", json={})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ran"] == 0 and data["skipped"] == 0
    assert data["failed"] == 0 and data["leagues"] == []
    assert env["conn"].plans == {}
    assert FakeTransport.state["posts"] == []


# ── Bar rendering: the button exists only when a league is on ──────────

def _pf_league(league_id, platform, name):
    return {
        "league_id": league_id, "name": name, "platform": platform,
        "season": SEASON, "wins": 8, "losses": 5, "rank": 3,
        "total_teams": 12, "record": "8-5", "streak": ["W", "L", "W"],
        "pos_user_vals": {}, "pos_league_avgs": {}, "pos_user_rank": {},
    }


def _pf_body(leagues):
    import app as appmod
    with appmod.app.test_request_context("/portfolio"):
        from flask import session
        session["account_id"] = ACCOUNT
        session["account_email"] = OWNER_EMAIL
        return appmod.build_portfolio_body(
            "tester", valid_leagues=leagues, all_leagues_data=leagues,
            season=SEASON, holdings=[], num_leagues=len(leagues),
            nfl_exposure=[], cross_pos={}, total_wins=32, total_losses=20,
            total_ties=0)


def test_run_all_button_renders_when_a_league_is_on(
        offline_client, env, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PREVIEW_EMAILS", OWNER_EMAIL)
    _seed(LEAGUE, mode="off")
    _seed(OTHER_LEAGUE, mode="approve")
    body = _pf_body([
        _pf_league(LEAGUE, "espn", "Josh Allen's Twitter"),
        _pf_league(OTHER_LEAGUE, "espn", "The Gridiron"),
    ])
    # The exact rendered markup (the bar controller script also
    # names the data attributes, so this matches the button itself).
    assert ("<button type='button' class='pf-ap-runall' "
            "data-ap-bar-runall>Run all now</button>") in body
    assert "<div class='pf-ap-runres' data-ap-bar-runres hidden></div>" in body


def test_run_all_button_absent_when_every_league_is_off(
        offline_client, env, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PREVIEW_EMAILS", OWNER_EMAIL)
    _seed(LEAGUE, mode="off")
    _seed(OTHER_LEAGUE, mode="off")
    body = _pf_body([
        _pf_league(LEAGUE, "espn", "Josh Allen's Twitter"),
        _pf_league(OTHER_LEAGUE, "espn", "The Gridiron"),
    ])
    # The bar itself still renders (mode control), but there is no
    # Run all row and no results line. (The controller script ships
    # either way and names the attributes, so this checks the
    # rendered elements, not the strings.)
    assert "pf-ap pf-ap-bar" in body
    assert "class='pf-ap-runall'" not in body
    assert "class='pf-ap-runrow'" not in body
    assert "class='pf-ap-runres'" not in body


def test_run_all_button_absent_with_no_usable_leagues(
        offline_client, env, monkeypatch):
    monkeypatch.setenv("AUTOPILOT_PREVIEW_EMAILS", OWNER_EMAIL)
    body = _pf_body([
        _pf_league("123456789", "sleeper", "Sleeper League"),
        _pf_league("1307110", "yahoo", "Yahoo League"),
    ])
    assert "pf-ap pf-ap-bar" not in body
    assert "class='pf-ap-runall'" not in body
