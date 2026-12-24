"""Guardrail flips refresh the plan (Autopilot page fixes, 2026-12-02).

Kaedon's report from the live page: flipping a toggle like Waivers
saved the setting but left the visible plan and queue stale until the
next scheduled run, the Guardrails controls were misaligned on his
phone (the Waivers switch squeezed/clipped, the FAAB $ floated above
its input), activity times rendered in UTC, and plan entries showed
raw unrounded start scores.

These tests pin the fixes end to end on the UI suite's fakes, extended
with the cascade table and a free-agent pool: a plan-affecting flip
rebuilds the plan exactly once and the re-rendered queue reflects it
(waivers on seeds cascade proposals, waivers off removes them), a
notification flip rebuilds nothing, a paused league saves quietly,
activity times render in Eastern, and audit copy rounds scores.

Fixtures mirror tests/test_autopilot_ui.py, with te1 on bye and te2
Out so the plan carries a TE coverage gap with ranked pool targets
(the tests/test_autopilot_bye_ir.py recipe), and rb3 carrying a long
float score so the rounding assertions bite.
"""
import copy
import json
import re
from datetime import datetime, timezone

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services import autopilot_preview, autopilot_store as store
from dashboard_services.pages.autopilot_page import _fmt_time

SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
LEAGUE = "887776065"
SEASON = 2026
OWNER_EMAIL = "owner@example.com"

CANON = {
    "101": "q1", "102": "rb1", "103": "rb2", "104": "wr1", "105": "wr2",
    "106": "te1", "107": "wr3", "108": "k1", "-16007": "KC",
    "110": "rb3", "111": "wr4", "112": "qb2", "113": "rb4", "114": "te2",
    "115": "wr5", "116": "wr6",
    "201": "fte1", "202": "fte2",
}
POS = {
    "q1": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB", "rb4": "RB",
    "wr1": "WR", "wr2": "WR", "wr3": "WR", "wr4": "WR", "wr5": "WR",
    "wr6": "WR", "te1": "TE", "te2": "TE", "k1": "K", "KC": "DEF",
    "qb2": "QB", "fte1": "TE", "fte2": "TE",
}
POS_ID = {"QB": 1, "RB": 2, "WR": 3, "TE": 4, "K": 5, "DEF": 16}
ELIGIBLE = {
    "QB": [0, 20], "RB": [2, 23, 20], "WR": [4, 23, 20], "TE": [6, 23, 20],
    "K": [17, 20], "DEF": [16, 20],
}
SCORES = {
    "q1": 20, "rb1": 8, "rb2": 15, "wr1": 14, "wr2": 13, "te1": 10,
    "wr3": 12, "k1": 8, "KC": 7, "rb3": 12.322963900895566, "wr4": 9,
    "qb2": 18, "rb4": 5, "te2": 6, "wr5": 11,
    "fte1": 11, "fte2": 14,
}
BASE_SLOTS = {
    101: 0, 102: 2, 103: 2, 104: 4, 105: 4, 106: 6, 107: 23, 108: 17,
    -16007: 16, 110: 20, 111: 20, 112: 20, 113: 20, 114: 20, 115: 20,
    116: 21,
}
SLOT_COUNTS = {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "17": 1, "16": 1,
               "20": 6, "21": 1}
INJURIES = {114: "OUT"}  # te2: the only other TE cannot fill the gap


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
                    "injuryStatus": INJURIES.get(pid, "ACTIVE"),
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


def make_pool():
    players = []
    for pid, status in ((201, "FREEAGENT"), (202, "WAIVERS")):
        canon = CANON[str(pid)]
        entry = {
            "id": pid, "status": status, "onTeamId": 0,
            "player": {
                "id": pid, "fullName": f"Player {canon}",
                "defaultPositionId": POS_ID["TE"],
                "eligibleSlots": [6, 23, 20], "injuryStatus": "ACTIVE",
                "proTeamId": 1,
            },
        }
        if status == "WAIVERS":
            entry["waiverProcessDate"] = 1796500000000
        players.append(entry)
    return {"players": players}


def make_bundles():
    out = {}
    for canon, score in SCORES.items():
        out[canon] = {
            "pos": POS[canon], "proj_pts": float(score),
            "recent_ppg": float(score), "season_ppg": float(score),
            "last4_ppg": float(score), "played_games": 8,
            "on_bye": canon == "te1",
            "injury_status": "Out" if canon == "te2" else None,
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
        cls.state = {"payloads": {LEAGUE: make_payload(LEAGUE)},
                     "posts": []}

    def get_league(self, season, league_id, params):
        return copy.deepcopy(self.state["payloads"][str(league_id)])

    def get_free_agents(self, season, league_id, filter_obj):
        return copy.deepcopy(make_pool())

    def post_transaction(self, season, league_id, payload):
        self.state["posts"].append((str(league_id), payload))
        team = self.state["payloads"][str(league_id)]["teams"][0]
        by_pid = {e["playerId"]: e for e in team["roster"]["entries"]}
        for item in payload["items"]:
            entry = by_pid[item["playerId"]]
            entry["lineupSlotId"] = item["toLineupSlotId"]
            entry["playerPoolEntry"]["lineupSlotId"] = item["toLineupSlotId"]
        return 200, {"status": "EXECUTED", "id": "txn"}


# ── Store fake (mirrors tests/test_autopilot_ui.py + cascades) ─────────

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
        self.cascades = {}
        self._next_plan_id = 1
        self._next_cascade_id = 1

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
            row["created_at"] = None
            self.audit.append(row)
            return FakeCursor()
        if "SELECT * FROM autopilot_audit" in sql_n:
            rows = [r for r in self.audit
                    if (r["account_id"], r["platform"], r["league_id"],
                        r["season"]) == tuple(params[:4])]
            rows.sort(key=lambda r: -r["id"])
            return FakeCursor(all_=rows[:params[4]])
        if "INSERT INTO autopilot_waiver_cascades" in sql_n:
            (account_id, platform, league_id, season, period, plan_id,
             gap_slot, gap_slot_id, gap_reason, starter_id, starter_name,
             targets, current_index, status, attempts) = params
            for row in self.cascades.values():
                if (row["account_id"], row["platform"], row["league_id"],
                        row["season"], row["scoring_period"],
                        row["gap_slot_id"]) == (
                        account_id, platform, league_id, season, period,
                        gap_slot_id):
                    return FakeCursor(one=None)  # ON CONFLICT DO NOTHING
            cid = self._next_cascade_id
            self._next_cascade_id += 1
            row = {
                "id": cid, "account_id": account_id, "platform": platform,
                "league_id": league_id, "season": season,
                "scoring_period": period, "plan_id": plan_id,
                "gap_slot": gap_slot, "gap_slot_id": gap_slot_id,
                "gap_reason": gap_reason, "starter_id": starter_id,
                "starter_name": starter_name,
                "targets": json.loads(targets),
                "current_index": current_index, "status": status,
                "claim_id": None, "claim_target_id": None,
                "claim_drop_id": None, "claim_bid": None,
                "claim_placed_at": None, "attempts": json.loads(attempts),
                "stop_reason": None,
            }
            self.cascades[cid] = row
            return FakeCursor(one=dict(row))
        if "SELECT * FROM autopilot_waiver_cascades WHERE id = %s" in sql_n:
            row = self.cascades.get(params[0])
            return FakeCursor(one=dict(row) if row else None)
        if sql_n.startswith("UPDATE autopilot_waiver_cascades"):
            set_clause = sql_n.split(" SET ", 1)[1].split(" WHERE ", 1)[0]
            keys = re.findall(r"(\w+) = %s(?:::jsonb)?", set_clause)
            row = self.cascades[params[-1]]
            for key, val in zip(keys, params[:-1]):
                if key in ("targets", "attempts") and isinstance(val, str):
                    val = json.loads(val)
                row[key] = val
            return FakeCursor(one=dict(row))
        if "DELETE FROM autopilot_waiver_cascades" in sql_n:
            doomed = [cid for cid, r in self.cascades.items()
                      if (r["account_id"], r["platform"], r["league_id"],
                          r["season"]) == tuple(params[:4])
                      and r["status"] == "proposed"]
            for cid in doomed:
                del self.cascades[cid]
            return FakeCursor(all_=[{"id": cid} for cid in doomed])
        if "SELECT * FROM autopilot_waiver_cascades" in sql_n:
            rows = [r for r in self.cascades.values()
                    if (r["account_id"], r["platform"], r["league_id"],
                        r["season"]) == tuple(params[:4])]
            if "AND scoring_period = %s" in sql_n:
                rows = [r for r in rows
                        if r["scoring_period"] == params[4]]
            if "status IN ('proposed', 'awaiting_processing')" in sql_n:
                rows = [r for r in rows
                        if r["status"] in ("proposed", "awaiting_processing")]
            rows.sort(key=lambda r: r["id"])
            return FakeCursor(all_=[dict(r) for r in rows])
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
    """Real store over FakeConn + fake ESPN + pilot access, like the
    UI suite, with the pool read and cascade table wired in."""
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
            and str(league_id) == LEAGUE))
    return {"conn": conn}


@pytest.fixture
def builds(monkeypatch):
    """Counting wrapper over the real plan builder."""
    from dashboard_services import autopilot_plan

    real = autopilot_plan.build_plan
    counter = {"n": 0}

    def counting(*a, **k):
        counter["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(autopilot_plan, "build_plan", counting)
    return counter


def _session(client, account_id=ACCOUNT):
    with client.session_transaction() as sess:
        sess["account_id"] = account_id
        sess["account_email"] = OWNER_EMAIL


def _approve(client, env):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "approve"})
    _session(client)


def _page(client):
    resp = client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")
    assert resp.status_code == 200
    return resp.get_data(as_text=True)


def _post_settings(client, body):
    return client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/settings", json=body)


# ── Guardrail flips refresh the plan ───────────────────────────────────

def test_waivers_flip_on_rebuilds_once_and_adds_proposal(
        offline_client, env, builds):
    _approve(offline_client, env)
    body = _page(offline_client)  # builds the first plan (TE gap, no targets acted on)
    assert "No TE available" in body            # the coverage gap renders
    assert 'data-ap-cascade-accept="' not in body  # no cascade proposal yet
    assert store.list_cascades(ACCOUNT, "espn", LEAGUE, SEASON) == []

    builds["n"] = 0
    resp = _post_settings(offline_client, {"waivers_enabled": True})
    assert resp.status_code == 200
    assert resp.get_json()["plan_refreshed"] is True
    assert builds["n"] == 1  # exactly one rebuild for the flip

    cascades = store.list_cascades(ACCOUNT, "espn", LEAGUE, SEASON)
    # The TE gap proposal is the subject here; a waiver upgrade for
    # another slot may also seed since 2026-12-24 (upgrades seed
    # alongside gaps), so filter to the gap's cascade.
    cascades = [c for c in cascades if c["gap_slot"] == "TE"]
    assert len(cascades) == 1
    assert cascades[0]["status"] == "proposed"
    body = _page(offline_client)
    assert 'data-ap-cascade-accept="' in body
    # Ranked best first: fte2 (14) leads fte1 (11).
    assert "Add Player fte2 (TE) for the TE gap" in body


def test_waivers_flip_off_removes_proposals(offline_client, env, builds):
    _approve(offline_client, env)
    _page(offline_client)
    resp = _post_settings(offline_client, {"waivers_enabled": True})
    assert resp.get_json()["plan_refreshed"] is True
    assert len([c for c in store.list_cascades(
        ACCOUNT, "espn", LEAGUE, SEASON)
        if c["gap_slot"] == "TE"]) == 1

    builds["n"] = 0
    resp = _post_settings(offline_client, {"waivers_enabled": False})
    assert resp.status_code == 200
    assert resp.get_json()["plan_refreshed"] is True
    assert builds["n"] == 1
    # The unplaced proposal is gone entirely; the gap itself stays as
    # information on the re-rendered page, with no Accept surface.
    assert store.list_cascades(ACCOUNT, "espn", LEAGUE, SEASON) == []
    body = _page(offline_client)
    assert 'data-ap-cascade-accept="' not in body
    assert "No TE available" in body


def test_notify_flip_and_noop_save_trigger_no_rebuild(
        offline_client, env, builds):
    _approve(offline_client, env)
    _page(offline_client)
    builds["n"] = 0
    resp = _post_settings(offline_client, {"notify_push": False})
    assert resp.status_code == 200
    assert resp.get_json()["plan_refreshed"] is False
    assert builds["n"] == 0
    # Saving a plan-affecting key at its current value is not a flip.
    resp = _post_settings(offline_client, {"waivers_enabled": False})
    assert resp.status_code == 200
    assert resp.get_json()["plan_refreshed"] is False
    assert builds["n"] == 0


def test_paused_league_flip_saves_without_rebuild(
        offline_client, env, builds):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON,
                        {"mode": "approve", "paused": True})
    _session(offline_client)
    resp = _post_settings(offline_client, {"waivers_enabled": True})
    assert resp.status_code == 200
    # The save stands; the rebuild cannot run, so the page quietly
    # keeps the existing plan and no proposal appears.
    assert store.get_settings(
        ACCOUNT, "espn", LEAGUE, SEASON)["waivers_enabled"] is True
    assert resp.get_json()["plan_refreshed"] is False
    assert store.list_cascades(ACCOUNT, "espn", LEAGUE, SEASON) == []


def test_delete_proposed_cascades_spares_placed_claims(env):
    base = {
        "scoring_period": 13, "plan_id": 9, "gap_slot": "TE",
        "gap_reason": "bye", "starter_id": 106,
        "starter_name": "Player te1", "targets": [], "status": "proposed",
    }
    proposed = store.create_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, dict(base, gap_slot_id=6))
    placed = store.create_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON,
        dict(base, gap_slot_id=23, gap_slot="FLEX"))
    store.update_cascade(
        placed["id"], status="awaiting_processing", claim_id="claim-1")
    assert store.delete_proposed_cascades(
        ACCOUNT, "espn", LEAGUE, SEASON) == 1
    remaining = store.list_cascades(ACCOUNT, "espn", LEAGUE, SEASON)
    assert [r["id"] for r in remaining] == [placed["id"]]
    assert proposed["id"] != placed["id"]


# ── Eastern times + rounded scores ─────────────────────────────────────

def test_fmt_time_renders_eastern():
    # Dec 3, 2:56 AM UTC is Dec 2, 9:56 PM in New York: the exact
    # pair from Kaedon's screenshot.
    assert _fmt_time(datetime(2026, 12, 3, 2, 56,
                              tzinfo=timezone.utc)) == "Dec 2, 9:56 PM"
    # A naive value is read as UTC, never as the viewer's local time.
    assert _fmt_time(datetime(2026, 12, 3, 2, 56)) == "Dec 2, 9:56 PM"


def test_activity_shows_eastern_time_and_rounded_scores(
        offline_client, env):
    _approve(offline_client, env)
    env["conn"].audit.append({
        "id": 999, "account_id": ACCOUNT, "platform": "espn",
        "league_id": LEAGUE, "season": SEASON, "plan_id": None,
        "scoring_period": 13, "action": "planned", "mode": "auto",
        "player_id": None, "player_name": None, "from_slot": None,
        "to_slot": None, "score_delta": None,
        "detail": "Checked the roster", "verification": None,
        "espn_status": None,
        "created_at": datetime(2026, 12, 3, 2, 56, tzinfo=timezone.utc),
    })
    _page(offline_client)  # first load builds the plan and audits it
    body = _page(offline_client)  # the next render shows those rows
    assert "Dec 2, 9:56 PM" in body
    assert "Dec 3, 2:56 AM" not in body
    # The plan's audit copy rounds the start score to one decimal:
    # rb3's raw bundle score never reaches the page.
    assert re.search(r"Start score \d+\.\d in,", body)
    assert "12.322963900895566" not in body
    details = [r["detail"] or "" for r in env["conn"].audit]
    assert any(re.match(r"Start score \d+\.\d in,", d) for d in details)
    assert not any(re.search(r"Start score \d+\.\d{4,}", d) for d in details)


# ── Guardrails layout contract ─────────────────────────────────────────

def test_guardrail_controls_share_one_control_column(offline_client, env):
    _approve(offline_client, env)
    body = _page(offline_client)
    # Every guardrail row's control rides in the non-shrinking
    # .ap-ctl column (9 rows: 6 switches, 2 FAAB fields, Pause), so
    # no switch can be squeezed or pushed past the card edge.
    assert body.count('class="ap-ctl"') == 9
    assert ".ap-lab{flex:1 1 auto;min-width:0" in body
    assert ".ap-ctl{flex:0 0 auto" in body
    # Both FAAB fields share the one .ap-faab treatment: the $ sits
    # inline before a same-width input, never floated above it.
    assert body.count('class="ap-faab-input"') == 2
    assert "$ <input" not in body
    assert 'style="width:76px"' not in body  # no per-row inline width
