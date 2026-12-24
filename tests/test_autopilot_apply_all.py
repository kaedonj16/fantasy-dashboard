"""Apply to all my leagues (Autopilot guardrails, 2026-12-03).

Kaedon's question from the live page: "do I have to go into each
league to update the autopilot settings?" For guardrails the answer
was yes, so the Guardrails card gained an apply-to-all action: one
league's stored guardrail values copy to every other
Autopilot-usable league on the account.

These tests pin the contract on the settings-refresh suite's fakes,
extended to several leagues: exactly the seven copyable keys move
(never protected players, pause, or mode), only usable ESPN leagues
are written, a plan-affecting diff rebuilds that league's plan once
through the #3388 helper (waivers-off clears its unplaced proposals,
placed claims survive), a paused league takes the settings with no
rebuild, one league's failure never stops the batch, another
account's leagues are never touched, and the button renders only
when there is another usable league to copy to.
"""
import copy
import json
import re

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services import autopilot_preview, autopilot_store as store

SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
OTHER_ACCOUNT = 999
LEAGUE = "887776065"
LEAGUE2 = "2129982245"
LEAGUE3 = "777001"
LEAGUE4 = "777002"      # linked ESPN league the gate calls unusable
SLEEPER = "777003"
SEASON = 2026
OWNER_EMAIL = "owner@example.com"
USABLE = {LEAGUE, LEAGUE2, LEAGUE3}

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
    "wr3": 12, "k1": 8, "KC": 7, "rb3": 12.3, "wr4": 9,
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
        cls.state = {
            "payloads": {lid: make_payload(lid)
                         for lid in (LEAGUE, LEAGUE2, LEAGUE3)},
            "posts": [],
        }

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


# ── Store fake (mirrors tests/test_autopilot_settings_refresh.py) ──────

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


def _league_rows(account_id):
    """The acting account's linked leagues: three usable ESPN leagues
    this season, one linked ESPN league the gate rejects, a Sleeper
    league, and last season's row for LEAGUE2."""
    if account_id != ACCOUNT:
        return [{"platform": "espn", "league_id": "555000",
                 "season": SEASON}]
    return [
        {"platform": "espn", "league_id": LEAGUE, "season": SEASON},
        {"platform": "espn", "league_id": LEAGUE2, "season": SEASON},
        {"platform": "espn", "league_id": LEAGUE3, "season": SEASON},
        {"platform": "espn", "league_id": LEAGUE4, "season": SEASON},
        {"platform": "sleeper", "league_id": SLEEPER, "season": SEASON},
        {"platform": "espn", "league_id": LEAGUE2, "season": SEASON - 1},
    ]


@pytest.fixture
def env(monkeypatch):
    """Real store over FakeConn + fake ESPN + faked gate and league
    list, like the settings-refresh suite, with several leagues."""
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
        "dashboard_services.accounts.list_user_leagues", _league_rows)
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
    monkeypatch.setattr(
        autopilot_preview, "autopilot_access",
        lambda account_id, platform, league_id, season: (
            account_id == ACCOUNT and platform == "espn"
            and str(league_id) in USABLE and int(season) == SEASON))
    return {"conn": conn}


@pytest.fixture
def builds(monkeypatch):
    """Records the league id of every plan build, delegating to the
    real builder."""
    from dashboard_services import autopilot_plan

    real = autopilot_plan.build_plan
    calls = []

    def counting(account_id, platform, league_id, season, **k):
        calls.append(str(league_id))
        return real(account_id, platform, league_id, season, **k)

    monkeypatch.setattr(autopilot_plan, "build_plan", counting)
    return calls


def _session(client, account_id=ACCOUNT):
    with client.session_transaction() as sess:
        sess["account_id"] = account_id
        sess["account_email"] = OWNER_EMAIL


def _seed(league_id, **updates):
    store.save_settings(ACCOUNT, "espn", league_id, SEASON, updates)


def _apply_all(client):
    return client.post(
        f"/api/autopilot/espn/{SEASON}/{LEAGUE}/settings/apply-all",
        json={})


def _settings(league_id, account_id=ACCOUNT):
    return store.get_settings(account_id, "espn", league_id, SEASON)


# ── What copies, and what never does ───────────────────────────────────

def test_apply_all_copies_the_seven_keys_only(offline_client, env):
    _seed(LEAGUE, mode="approve", waivers_enabled=True,
          problem_slots_only=True, faab_cap_per_claim=25,
          faab_cap_per_week=60, notify_push=False, notify_email=True,
          protected_player_ids=[101])
    _seed(LEAGUE2, mode="auto", protected_player_ids=[110])
    _seed(LEAGUE3, mode="off")
    _session(offline_client)

    resp = _apply_all(offline_client)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["updated"] == 2
    assert data["failed"] == 0

    for league_id in (LEAGUE2, LEAGUE3):
        s = _settings(league_id)
        assert s["lineups_enabled"] is True
        assert s["waivers_enabled"] is True
        assert s["problem_slots_only"] is True
        assert s["faab_cap_per_claim"] == 25
        assert s["faab_cap_per_week"] == 60
        assert s["notify_push"] is False
        assert s["notify_email"] is True
    # Never copied: protected players, mode, pause.
    assert _settings(LEAGUE2)["protected_player_ids"] == [110]
    assert _settings(LEAGUE2)["mode"] == "auto"
    assert _settings(LEAGUE3)["mode"] == "off"
    assert _settings(LEAGUE2)["paused"] is False
    # The source league itself is untouched.
    assert _settings(LEAGUE)["protected_player_ids"] == [101]
    assert _settings(LEAGUE)["mode"] == "approve"


def test_apply_all_touches_only_usable_leagues(offline_client, env):
    _seed(LEAGUE, mode="approve", waivers_enabled=True)
    _session(offline_client)

    resp = _apply_all(offline_client)
    assert resp.status_code == 200
    assert resp.get_json()["updated"] == 2  # LEAGUE2 and LEAGUE3 only

    keys = set(env["conn"].settings)
    # The gate-rejected ESPN league, the Sleeper league, and last
    # season's row for LEAGUE2 were never written.
    assert (ACCOUNT, "espn", LEAGUE4, SEASON) not in keys
    assert (ACCOUNT, "sleeper", SLEEPER, SEASON) not in keys
    assert (ACCOUNT, "espn", LEAGUE2, SEASON - 1) not in keys
    # Nothing was written for any other account.
    assert all(k[0] == ACCOUNT for k in keys)


# ── Plan refresh per league ────────────────────────────────────────────

def test_apply_all_rebuilds_once_per_changed_league(
        offline_client, env, builds):
    _seed(LEAGUE, mode="approve", waivers_enabled=True)
    _seed(LEAGUE2, mode="approve", waivers_enabled=False)
    # LEAGUE3 already matches the source on all seven keys.
    _seed(LEAGUE3, mode="approve", waivers_enabled=True)
    _session(offline_client)

    resp = _apply_all(offline_client)
    data = resp.get_json()
    assert data["updated"] == 2
    assert data["refreshed"] == 1
    # Exactly one rebuild, for the one league whose guardrails moved.
    assert builds == [LEAGUE2]
    # The rebuild seeded LEAGUE2's TE-gap cascade proposal.
    cascades = store.list_cascades(ACCOUNT, "espn", LEAGUE2, SEASON)
    assert len(cascades) == 1
    assert cascades[0]["status"] == "proposed"
    assert store.list_cascades(ACCOUNT, "espn", LEAGUE3, SEASON) == []


def test_apply_all_waivers_off_clears_proposals_not_placed_claims(
        offline_client, env):
    _seed(LEAGUE, mode="approve", waivers_enabled=False)
    _seed(LEAGUE2, mode="approve", waivers_enabled=True)
    base = {
        "scoring_period": 13, "plan_id": 9, "gap_slot": "TE",
        "gap_reason": "bye", "starter_id": 106,
        "starter_name": "Player te1", "targets": [], "status": "proposed",
    }
    store.create_cascade(
        ACCOUNT, "espn", LEAGUE2, SEASON, dict(base, gap_slot_id=6))
    placed = store.create_cascade(
        ACCOUNT, "espn", LEAGUE2, SEASON,
        dict(base, gap_slot_id=23, gap_slot="FLEX"))
    store.update_cascade(
        placed["id"], status="awaiting_processing", claim_id="claim-1")
    _session(offline_client)

    resp = _apply_all(offline_client)
    assert resp.status_code == 200
    assert _settings(LEAGUE2)["waivers_enabled"] is False
    remaining = store.list_cascades(ACCOUNT, "espn", LEAGUE2, SEASON)
    assert [r["id"] for r in remaining] == [placed["id"]]


def test_apply_all_paused_league_gets_settings_without_rebuild(
        offline_client, env, builds):
    _seed(LEAGUE, mode="approve", waivers_enabled=True)
    # LEAGUE2 already matches the source, so it adds no noise.
    _seed(LEAGUE2, mode="approve", waivers_enabled=True)
    _seed(LEAGUE3, mode="approve", waivers_enabled=False, paused=True)
    _session(offline_client)

    resp = _apply_all(offline_client)
    data = resp.get_json()
    assert data["updated"] == 2
    assert data["refreshed"] == 0
    # The settings landed; no plan was built for the paused league.
    assert _settings(LEAGUE3)["waivers_enabled"] is True
    assert _settings(LEAGUE3)["paused"] is True
    assert not [p for p in env["conn"].plans.values()
                if p["league_id"] == LEAGUE3]


# ── Batch resilience + account scoping ─────────────────────────────────

def test_apply_all_one_failure_does_not_stop_the_batch(
        offline_client, env, monkeypatch):
    _seed(LEAGUE, mode="approve", waivers_enabled=True,
          problem_slots_only=True)
    _seed(LEAGUE2, mode="approve")
    _seed(LEAGUE3, mode="approve")
    real_save = store.save_settings

    def flaky(account_id, platform, league_id, season, updates):
        if str(league_id) == LEAGUE2:
            raise RuntimeError("boom")
        return real_save(account_id, platform, league_id, season, updates)

    monkeypatch.setattr(store, "save_settings", flaky)
    _session(offline_client)

    resp = _apply_all(offline_client)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["updated"] == 1   # LEAGUE3 still applied
    assert data["failed"] == 1    # LEAGUE2 counted, not fatal
    assert _settings(LEAGUE3)["problem_slots_only"] is True
    assert _settings(LEAGUE2)["problem_slots_only"] is False


def test_apply_all_is_gated_to_the_league_owner(offline_client, env):
    _seed(LEAGUE, mode="approve", waivers_enabled=True)
    _session(offline_client, account_id=OTHER_ACCOUNT)

    resp = _apply_all(offline_client)
    assert resp.status_code == 404
    # Only the seeded source row exists; nothing else was written.
    assert set(env["conn"].settings) == {
        (ACCOUNT, "espn", LEAGUE, SEASON)}


# ── Button visibility ──────────────────────────────────────────────────

def test_apply_all_button_renders_with_count_and_hides_without(
        offline_client, env, monkeypatch):
    _seed(LEAGUE, mode="approve")
    _session(offline_client)

    resp = offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert 'id="apApplyAllBtn"' in body
    assert "Apply to all my leagues" in body
    # The inline confirm names the count: LEAGUE2 + LEAGUE3.
    assert "Apply to your other 2 leagues?" in body

    # With no other usable league, the action does not render at all.
    monkeypatch.setattr(
        "dashboard_services.accounts.list_user_leagues",
        lambda account_id: [
            {"platform": "espn", "league_id": LEAGUE, "season": SEASON}])
    resp = offline_client.get(f"/espn/{SEASON}/{LEAGUE}/autopilot")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    # The button markup is gone (the delegated JS handler names the
    # selector either way, so this checks the rendered element).
    assert 'id="apApplyAllBtn"' not in body
    assert "Apply to your other" not in body
