"""Autopilot Phase 1 UI tests: real page, actions, surfaces, scheduler.

Everything runs on fakes shaped like the backend suites: a FakeTransport
holding mutable per-league payloads (POSTs apply LINEUP items, so
verify-by-re-read sees real post-write state) and the store-test
FakeConn behind the real autopilot_store. autopilot_access is patched
to an access matrix (account 42, both usable ESPN leagues); the real
gate has its own suite (test_autopilot_access.py).
"""
import copy
import json
import re

import pytest

pytest.importorskip("flask")
# The plan builder's dependency chain pulls pandas; this guard also
# auto-marks the module integration (tests/conftest.py).
pytest.importorskip("pandas")

from dashboard_services import autopilot_preview, autopilot_store as store

SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
LEAGUE = "887776065"
OTHER_LEAGUE = "2129982245"
SEASON = 2026
OWNER_EMAIL = "owner@example.com"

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

    def post_transaction(self, season, league_id, payload):
        self.state["posts"].append((str(league_id), payload))
        team = self.state["payloads"][str(league_id)]["teams"][0]
        by_pid = {e["playerId"]: e for e in team["roster"]["entries"]}
        for item in payload["items"]:
            entry = by_pid[item["playerId"]]
            entry["lineupSlotId"] = item["toLineupSlotId"]
            entry["playerPoolEntry"]["lineupSlotId"] = item["toLineupSlotId"]
        return 200, {"status": "EXECUTED", "id": "txn"}


# ── Store fake (mirrors tests/test_autopilot_store.py) ─────────────────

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
        if sql_n.startswith(("CREATE TABLE", "CREATE INDEX")):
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
    """Real store over FakeConn + fake ESPN + access matrix."""
    conn = FakeConn()
    monkeypatch.setattr(store, "_conn", lambda: _Ctx(conn))
    monkeypatch.setattr(store, "_TABLES_READY", False)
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
    notes = {"executed": [], "waiting": []}
    from dashboard_services import autopilot_notify
    monkeypatch.setattr(
        autopilot_notify, "notify_execution",
        lambda *a: notes["executed"].append(a))
    monkeypatch.setattr(
        autopilot_notify, "notify_plan_waiting",
        lambda *a: notes["waiting"].append(a))
    return {"conn": conn, "notes": notes}


def _session(client, account_id=ACCOUNT):
    with client.session_transaction() as sess:
        sess["account_id"] = account_id
        sess["account_email"] = OWNER_EMAIL


def _approve_mode(env):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "approve"})


# ── Gate matrix ────────────────────────────────────────────────────────

def test_page_gate_matrix(offline_client, env):
    _session(offline_client)
    assert offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot").status_code == 200
    assert offline_client.get(f"/espn/{SEASON}/{OTHER_LEAGUE}/autopilot").status_code == 200


def test_page_chooser_for_other_accounts_and_platforms(offline_client, env):
    # League chooser (2026-12-21): a signed-in user who fails
    # autopilot_access gets the chooser page state on a direct landing
    # instead of a 404 (no league data leaks; it is the generic
    # title-plus-dropdown block). The execution gate is unchanged:
    # the API still 404s (test_api_404_for_other_account below).
    _session(offline_client, account_id=7)
    resp = offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")
    assert resp.status_code == 200
    assert "ap-chooser" in resp.get_data(as_text=True)
    _session(offline_client)
    for url in (f"/sleeper/{SEASON}/{LEAGUE}/autopilot",
                "/yahoo/2026/1307110/autopilot"):
        resp = offline_client.get(url)
        assert resp.status_code == 200, url
        assert "ap-chooser" in resp.get_data(as_text=True), url


def test_api_404_for_other_account(offline_client, env):
    _session(offline_client, account_id=7)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/mode", json={"mode": "auto"})
    assert resp.status_code == 404


# ── Real page content ──────────────────────────────────────────────────

def test_page_renders_real_plan_without_sample_wording(offline_client, env):
    _approve_mode(env)
    _session(offline_client)
    resp = offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    # Real fixture plan: rb3 (18) starts over rb1 (8) for +10.0.
    assert "Player rb3" in body
    assert "+10.0" in body
    assert "Cook and Ball Torture" in body
    assert "data-ap-accept" in body
    # Kaedon directive: no sample / preview-mock wording anywhere, and
    # no page header block (the page starts with the hero card).
    assert "sample" not in body.lower()
    assert "preview mock" not in body.lower()
    assert 'class="ap-h1"' not in body


def test_page_off_mode_shows_no_queue(offline_client, env):
    _session(offline_client)
    resp = offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")
    body = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "Autopilot is off" in body
    assert ">Accept</button>" not in body


# ── Actions ────────────────────────────────────────────────────────────

def test_accept_executes_group_and_audits(offline_client, env):
    _approve_mode(env)
    _session(offline_client)
    offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")  # builds plan
    plan_id = max(env["conn"].plans)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/execute",
        json={"plan_id": plan_id, "groups": [0]})
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["result"]["status"] == "executed"
    assert len(FakeTransport.state["posts"]) == 1
    actions = [r["action"] for r in env["conn"].audit]
    assert "executed" in actions
    assert env["notes"]["executed"], "execution notification not sent"


def test_mode_post_persists_and_surface_mode_reflects_it(offline_client, env, monkeypatch):
    _session(offline_client)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/mode", json={"mode": "auto"})
    assert resp.status_code == 200
    assert store.get_settings(ACCOUNT, "espn", LEAGUE, SEASON)["mode"] == "auto"
    # The shared surface helper (portfolio control, hero chip) reads
    # the same stored mode for the signed-in account. Since the
    # all-PRO launch the surface consults autopilot_access only: a
    # session email that was never on any pilot allowlist still sees it.
    import app as appmod
    with appmod.app.test_request_context("/"):
        from flask import session
        session["account_id"] = ACCOUNT
        session["account_email"] = "pro-member@example.com"
        assert autopilot_preview.autopilot_surface_mode(
            "espn", LEAGUE, SEASON) == "auto"
        assert autopilot_preview.autopilot_surface_mode(
            "sleeper", LEAGUE, SEASON) is None


def test_protected_players_editor_persists(offline_client, env):
    _approve_mode(env)
    _session(offline_client)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/settings",
        json={"protected_player_ids": [110, 102]})
    assert resp.status_code == 200
    assert store.get_settings(
        ACCOUNT, "espn", LEAGUE, SEASON)["protected_player_ids"] == [110, 102]
    body = offline_client.get(
        f"/espn/{SEASON}/{LEAGUE}/autopilot").get_data(as_text=True)
    assert 'data-ap-protected="[110, 102]"' in body
    assert "Player rb3" in body  # roster renders in the editor


def test_kill_switch_endpoint_blocks_execution(offline_client, env, monkeypatch):
    _approve_mode(env)
    _session(offline_client)
    offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")  # builds plan
    plan_id = max(env["conn"].plans)
    resp = offline_client.post(
        "/api/autopilot/kill-switch", json={"on": True})
    assert resp.status_code == 200
    assert store.get_kill_switch(ACCOUNT) is True
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/execute",
        json={"plan_id": plan_id, "groups": [0]})
    assert resp.get_json()["result"]["status"] == "blocked_kill_switch"
    assert FakeTransport.state["posts"] == []


# ── Mode switch performance contract ──────────────────────────────────
# Kaedon (2026-11-25): turning Auto on "took a minute" because the page
# reloaded after the mode POST and the reload paid a fresh ESPN read +
# plan build. The mode endpoint itself must stay a pure settings
# write: no plan build, no ESPN read (transport-level), no scheduler
# pass, no notifications. The page now flips the switch in place.

def test_mode_post_does_no_plan_build_or_espn_read(offline_client, env, monkeypatch):
    _session(offline_client)
    calls = {"build": 0, "read": 0, "pass": 0, "gets": 0}
    from dashboard_services import autopilot_plan, autopilot_schedule
    from dashboard_services.providers import espn_writes

    def _count(key):
        def _fn(*a, **k):
            calls[key] += 1
            return {}
        return _fn

    monkeypatch.setattr(autopilot_plan, "build_plan", _count("build"))
    monkeypatch.setattr(espn_writes, "read_lineup_state", _count("read"))
    monkeypatch.setattr(autopilot_schedule, "run_league_pass", _count("pass"))
    orig_get = FakeTransport.get_league

    def _counting_get(self, season, league_id, params):
        calls["gets"] += 1
        return orig_get(self, season, league_id, params)

    monkeypatch.setattr(FakeTransport, "get_league", _counting_get)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/mode", json={"mode": "auto"})
    assert resp.status_code == 200
    assert resp.get_json()["mode"] == "auto"
    # Persisted to the same store the page reads...
    assert store.get_settings(ACCOUNT, "espn", LEAGUE, SEASON)["mode"] == "auto"
    # ...and nothing else ran.
    assert calls == {"build": 0, "read": 0, "pass": 0, "gets": 0}
    assert FakeTransport.state["posts"] == []
    assert env["notes"]["executed"] == [] and env["notes"]["waiting"] == []


def _ap_fragment(body: str) -> str:
    """The Autopilot page's own markup + script, sliced out of the
    full page (the site chrome legitimately reloads for SW updates
    and sign-in; the Autopilot fragment must never reload)."""
    start = body.index('id="apRoot"')
    script_end = body.index("</script>", body.index("getElementById('apRoot')"))
    return body[start:script_end]


def test_page_has_no_hard_reload_and_shows_next_run(offline_client, env):
    _approve_mode(env)
    _session(offline_client)
    body = offline_client.get(
        f"/espn/{SEASON}/{LEAGUE}/autopilot").get_data(as_text=True)
    # All actions refresh in place now; a document reload in the
    # Autopilot fragment was the visible repaint Kaedon reported.
    assert "location.reload" not in _ap_fragment(body)
    # Next scheduled run + Run now live in the hero when Autopilot is on.
    assert 'id="apNextRun"' in body
    assert ">Next run</div>" in body
    assert ">Run now</button>" in body


def test_page_off_mode_hides_next_run_and_run_now(offline_client, env):
    _session(offline_client)
    body = offline_client.get(
        f"/espn/{SEASON}/{LEAGUE}/autopilot").get_data(as_text=True)
    assert 'id="apNextRun"' not in body
    assert ">Run now</button>" not in body
    assert "location.reload" not in _ap_fragment(body)


# ── Run now ────────────────────────────────────────────────────────────

def test_run_now_auto_executes(offline_client, env):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "auto"})
    _session(offline_client)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/run-now", json={})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "executed"
    assert len(FakeTransport.state["posts"]) == 1
    assert env["notes"]["executed"], "execution notification not sent"


def test_run_now_approve_queues_and_notifies_without_executing(offline_client, env):
    _approve_mode(env)
    _session(offline_client)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/run-now", json={})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "queued"
    assert FakeTransport.state["posts"] == []  # nothing executed
    assert env["conn"].plans, "plan was not stored"
    assert env["notes"]["waiting"], "moves-waiting notification not sent"
    assert env["notes"]["executed"] == []


def test_run_now_off_mode_rejected(offline_client, env):
    _session(offline_client)
    resp = offline_client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/run-now", json={})
    assert resp.status_code == 400
    assert FakeTransport.state["posts"] == []
    assert env["conn"].plans == {}


def test_run_now_already_running_conflicts(offline_client, env):
    from dashboard_services import autopilot_schedule
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "auto"})
    _session(offline_client)
    lock = autopilot_schedule._league_lock(
        autopilot_schedule._league_key(ACCOUNT, "espn", LEAGUE, SEASON))
    lock.acquire()
    try:
        resp = offline_client.post(
            f"/api/autopilot/espn/{SEASON}/{LEAGUE}/run-now", json={})
    finally:
        lock.release()
    assert resp.status_code == 409
    assert FakeTransport.state["posts"] == []


# ── Portfolio (My Leagues): slim card lines + the Option B bar ─────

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


def _pf_bar_entries(body):
    m = re.search(r"data-ap-bar-data>(.*?)</script>", body, re.S)
    assert m, "bar data script missing"
    return json.loads(m.group(1))


def test_portfolio_option_b_slim_lines_and_bar(offline_client, env, monkeypatch):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "auto"})
    store.save_settings(ACCOUNT, "espn", OTHER_LEAGUE, SEASON, {"mode": "approve"})
    leagues = [
        _pf_league(LEAGUE, "espn", "Josh Allen's Twitter"),
        _pf_league(OTHER_LEAGUE, "espn", "The Gridiron"),
        _pf_league("123456789", "sleeper", "Sleeper League"),
        _pf_league("1307110", "yahoo", "Yahoo League"),
    ]
    from dashboard_services.autopilot_schedule import (
        next_run_label, next_run_label_short)
    label = next_run_label()
    short_label = next_run_label_short()
    body = _pf_body(leagues)
    # Cards carry ONE slim status line each and NO control: the old
    # in-card control markup is gone entirely.
    assert "data-ap-control" not in body
    assert "data-ap-pf" not in body
    assert body.count("class='pf-ap-line' data-ap-line") == 2
    # Card line is concise (Kaedon, 2026-12-30): mode + day + time,
    # no "Next run", no Today/Tomorrow, no ET.
    assert f"Autopilot &middot; Auto &middot; {short_label}" in body
    assert f"Autopilot &middot; Approve &middot; {short_label}" in body
    assert "Autopilot &middot; Auto &middot; Next run" not in body
    # Exactly one bar, rendered for the first usable league, with one
    # segmented control whose selected state is the stored mode.
    assert body.count("class='pf-ap pf-ap-bar' data-ap-bar") == 1
    assert body.count("data-ap-bar-mode='off'") == 1
    assert body.count("data-ap-bar-mode='approve'") == 1
    assert body.count("data-ap-bar-mode='auto' class='ap-on'") == 1
    assert "data-ap-bar-team>Josh Allen&#x27;s Twitter</span>" in body
    assert "data-on='1'>Auto</span>" in body
    assert f"href='/espn/{SEASON}/{LEAGUE}/autopilot'" in body
    assert body.count("class='pf-ap-next' data-ap-bar-nextrun") == 1
    assert f"Next run &middot; {label}" in body
    # The embedded data covers every usable league with its stored
    # mode and the schedule helper's next-run text, and nothing else:
    # Sleeper and Yahoo contribute zero Autopilot data.
    entries = _pf_bar_entries(body)
    assert [e["league_id"] for e in entries] == [LEAGUE, OTHER_LEAGUE]
    assert [e["mode"] for e in entries] == ["auto", "approve"]
    assert all(e["next"] == label for e in entries)
    assert all(e["next_short"] == short_label for e in entries)
    assert entries[0]["team"] == "Josh Allen's Twitter"
    assert entries[0]["href"] == f"/espn/{SEASON}/{LEAGUE}/autopilot"


def test_portfolio_option_b_off_mode_line_and_bar(offline_client, env, monkeypatch):
    # Default stored mode is off: the line names Off with no next run,
    # and the bar's next-run line starts hidden.
    body = _pf_body([_pf_league(LEAGUE, "espn", "Josh Allen's Twitter")])
    assert body.count("class='pf-ap-line' data-ap-line") == 1
    assert "Autopilot &middot; Off</button>" in body
    entries = _pf_bar_entries(body)
    assert entries[0]["mode"] == "off" and entries[0]["next"] == ""
    assert "data-ap-bar-mode='off' class='ap-on'" in body
    assert "data-on='0'>Off</span>" in body
    assert "data-ap-bar-nextrun hidden" in body


def test_portfolio_option_b_no_usable_leagues_no_bar(offline_client, env, monkeypatch):
    body = _pf_body([
        _pf_league("123456789", "sleeper", "Sleeper League"),
        _pf_league("1307110", "yahoo", "Yahoo League"),
    ])
    # Leagues that cannot use Autopilot render zero Autopilot markup:
    # no slim lines, no bar, no embedded data. (The bar controller
    # script ships with the section either way and returns at once
    # when no bar exists, same as the old in-card control script.)
    assert "pf-ap-line' data-ap-line" not in body
    assert "pf-ap pf-ap-bar" not in body
    assert "data-ap-bar-data>" not in body


# ── Scheduler ──────────────────────────────────────────────────────────

def _run_scheduler(env, monkeypatch):
    from dashboard_services import autopilot_schedule
    rows = [
        {"account_id": s["account_id"], "platform": s["platform"],
         "league_id": s["league_id"], "season": s["season"]}
        for s in env["conn"].settings.values() if s["mode"] != "off"
    ]
    monkeypatch.setattr(autopilot_schedule, "_candidate_leagues", lambda: rows)
    # No slate in these tests: the due gate fails open and every
    # candidate runs, which is the routing behavior under test here.
    # Slate gating has its own fixture suite.
    monkeypatch.setattr(autopilot_schedule, "_schedule_rows", lambda: [])
    return autopilot_schedule.run_scheduled_runs(
        transport_factory=lambda *a: FakeTransport())


def test_scheduler_auto_executes_approve_only_queues(env, monkeypatch):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "auto"})
    store.save_settings(ACCOUNT, "espn", OTHER_LEAGUE, SEASON, {"mode": "approve"})
    summary = _run_scheduler(env, monkeypatch)
    assert summary["executed"] == 1
    assert summary["queued"] == 1
    posts = FakeTransport.state["posts"]
    assert len(posts) == 1 and posts[0][0] == LEAGUE  # only the Auto league wrote
    assert len(env["notes"]["executed"]) == 1
    assert len(env["notes"]["waiting"]) == 1


def test_scheduler_kill_switch_blocks_everything(env, monkeypatch):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "auto"})
    store.set_kill_switch(ACCOUNT, True)
    summary = _run_scheduler(env, monkeypatch)
    assert summary["executed"] == 0 and summary["queued"] == 0
    assert FakeTransport.state["posts"] == []


# ── Nav surfaces ───────────────────────────────────────────────────────

@pytest.fixture()
def _nav_env(monkeypatch):
    import app
    monkeypatch.setattr(
        app, "get_nfl_state",
        lambda: {"season": "2026", "season_type": "reg", "week": 4})
    monkeypatch.setattr(app, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: True)
    monkeypatch.setattr(app, "_games_live_or_imminent", lambda *a, **k: False)
    monkeypatch.setattr(app, "_breakouts_are_new", lambda: False)
    monkeypatch.setattr(app, "_nav_show_keeper", lambda *a, **k: True)
    monkeypatch.setattr(app, "_nav_is_best_ball", lambda *a, **k: False)
    return app


def test_nav_item_for_both_usable_leagues_only(_nav_env, monkeypatch):
    # Entry-state seam (2026-12-21 league chooser): on ESPN leagues the
    # PRO account has two usable ESPN leagues, so the chooser toggle
    # renders; on Sleeper the non-PRO account has exactly one, so the
    # LOCKED item renders (paywall button, never a link to /autopilot).
    def _entry(account_id, p, l, s):
        if p == "espn":
            leagues = [
                {"platform": "espn", "league_id": lid, "season": 2026,
                 "name": "ESPN League", "team_name": ""}
                for lid in (LEAGUE, OTHER_LEAGUE)
            ]
            return {"signed_in": True, "is_pro": True, "leagues": leagues,
                    "count": 2, "current_usable": True}
        return {"signed_in": True, "is_pro": False,
                "leagues": [{"platform": "espn", "league_id": LEAGUE,
                             "season": 2026, "name": "ESPN League",
                             "team_name": ""}],
                "count": 1, "current_usable": False}

    monkeypatch.setattr(autopilot_preview, "autopilot_entry_state", _entry)
    app = _nav_env
    for league_id in (LEAGUE, OTHER_LEAGUE):
        with app.app.test_request_context(f"/espn/2026/{league_id}/dashboard"):
            html = app.build_nav(league_id, "dashboard", "espn", 2026)
        menu = re.search(r"id='weeklyNavMenu'.*?</div>", html, re.S)
        assert menu and "Autopilot" in menu.group(0), league_id
    with app.app.test_request_context("/sleeper/2026/123456789/dashboard"):
        html = app.build_nav("123456789", "dashboard", "sleeper", 2026)
    menu = re.search(r"id='weeklyNavMenu'.*?</div>", html, re.S)
    assert menu and "showPaywall('autopilot')" in menu.group(0)
    assert "/autopilot" not in menu.group(0)
