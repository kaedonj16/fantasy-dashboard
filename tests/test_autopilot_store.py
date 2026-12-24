"""Autopilot store tests against an in-memory fake connection.

The fake dispatches on the store's SQL surface (psycopg3 style:
conn.execute returns a cursor). It models just enough Postgres behavior
(upserts, supersede-on-insert, append-only audit) to pin the store's
contract without a live database.
"""
import json

import pytest

from dashboard_services import autopilot_store as store

ACCOUNT = 42
LEAGUE = "887776065"
OTHER_LEAGUE = "2129982245"
SEASON = 2026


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
        self.commits = 0

    def commit(self):
        self.commits += 1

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
        if "INSERT INTO autopilot_waiver_cascades" in sql_n:
            keys = ("account_id", "platform", "league_id", "season",
                    "scoring_period", "plan_id", "gap_slot", "gap_slot_id",
                    "gap_reason", "starter_id", "starter_name", "targets",
                    "current_index", "status", "attempts")
            row = dict(zip(keys, params))
            dupe = any(
                (c["account_id"], c["platform"], c["league_id"],
                 c["season"], c["scoring_period"], c["gap_slot_id"])
                == (row["account_id"], row["platform"], row["league_id"],
                    row["season"], row["scoring_period"], row["gap_slot_id"])
                for c in self.cascades.values())
            if dupe:
                return FakeCursor()
            row.update({
                "id": self._next_cascade_id,
                "claim_id": None, "claim_target_id": None,
                "claim_drop_id": None, "claim_bid": None,
                "claim_placed_at": None, "stop_reason": None,
                "targets": json.loads(row["targets"]),
                "attempts": json.loads(row["attempts"]),
            })
            self.cascades[row["id"]] = row
            self._next_cascade_id += 1
            return FakeCursor(one=dict(row))
        if "SELECT * FROM autopilot_waiver_cascades WHERE id = %s" in sql_n:
            row = self.cascades.get(params[0])
            return FakeCursor(one=dict(row) if row else None)
        if "SELECT * FROM autopilot_waiver_cascades" in sql_n:
            rows = [r for r in self.cascades.values()
                    if (r["account_id"], r["platform"], r["league_id"],
                        r["season"]) == tuple(params[:4])]
            rows.sort(key=lambda r: r["id"])
            return FakeCursor(all_=[dict(r) for r in rows])
        if sql_n.startswith("UPDATE autopilot_waiver_cascades SET"):
            assignments = sql_n.split(" SET ", 1)[1].split(" WHERE ")[0]
            cols = [part.split(" = ")[0].strip()
                    for part in assignments.split(", ")]
            row = self.cascades[params[-1]]
            for col, value in zip(cols, params[:-1]):
                row[col] = json.loads(value) if col in (
                    "targets", "attempts") and isinstance(value, str) \
                    else value
            return FakeCursor(one=dict(row))
        raise AssertionError(f"Unexpected SQL: {sql_n}")


class _Ctx:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_db(monkeypatch):
    conn = FakeConn()
    monkeypatch.setattr(store, "_conn", lambda: _Ctx(conn))
    monkeypatch.setattr(store, "_TABLES_READY", False)
    return conn


def test_settings_defaults_when_unset(fake_db):
    s = store.get_settings(ACCOUNT, "espn", LEAGUE, SEASON)
    assert s["mode"] == "off"
    assert s["notify_push"] is True and s["notify_email"] is True
    assert s["protected_player_ids"] == []
    assert s["paused"] is False


def test_settings_round_trip_and_league_independence(fake_db):
    store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {
        "mode": "approve", "protected_player_ids": [101, 205, 99],
    })
    store.save_settings(ACCOUNT, "espn", OTHER_LEAGUE, SEASON, {"mode": "auto"})
    a = store.get_settings(ACCOUNT, "espn", LEAGUE, SEASON)
    b = store.get_settings(ACCOUNT, "espn", OTHER_LEAGUE, SEASON)
    assert a["mode"] == "approve"
    assert a["protected_player_ids"] == [101, 205, 99]  # order preserved
    assert b["mode"] == "auto"
    assert b["protected_player_ids"] == []


def test_mode_validation_and_phase15_settings(fake_db):
    with pytest.raises(ValueError):
        store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {"mode": "turbo"})
    # Phase 1.5 (waiver cascade) un-refused the waiver settings: they
    # save and round-trip; only invalid cap values still raise.
    saved = store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {
        "waivers_enabled": True, "faab_cap_per_claim": 10,
        "faab_cap_per_week": 50})
    assert saved["waivers_enabled"] is True
    assert saved["faab_cap_per_claim"] == 10
    assert saved["faab_cap_per_week"] == 50
    cleared = store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {
        "faab_cap_per_week": None})
    assert cleared["faab_cap_per_week"] is None
    with pytest.raises(ValueError):
        store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON,
                            {"faab_cap_per_claim": -5})


def test_legacy_min_gain_setting_is_ignored_not_enforced(fake_db):
    # The minimum-gain guardrail was removed (2026-12-23): a stale
    # stored value or client payload carrying any of its legacy keys
    # must not raise, must not be stored, and must not appear in the
    # settings a league reads back.
    saved = store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON, {
        "mode": "auto", "min_gain": 1.0, "gain_threshold": 1.0,
        "min_projected_gain": 1.0})
    assert saved["mode"] == "auto"
    for key in ("min_gain", "gain_threshold", "min_projected_gain"):
        assert key not in saved
    # A genuinely unknown key still raises.
    with pytest.raises(ValueError):
        store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON,
                            {"not_a_setting": 1})


def test_switching_into_auto_defaults_waivers_on(fake_db):
    # Kaedon, 2026-12-24: Auto means full autonomy, so the
    # transition into Auto turns waivers on by default.
    saved = store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON,
                                {"mode": "auto"})
    assert saved["mode"] == "auto"
    assert saved["waivers_enabled"] is True


def test_explicit_waivers_off_in_auto_save_stands(fake_db):
    # An explicit off in the same save is the user's word: it is
    # never overridden by the Auto default, only flagged on runs.
    saved = store.save_settings(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"mode": "auto", "waivers_enabled": False})
    assert saved["waivers_enabled"] is False
    # And a later non-mode save does not flip it back on either.
    saved = store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON,
                                {"paused": True})
    assert saved["waivers_enabled"] is False


def test_approve_save_does_not_default_waivers_on(fake_db):
    saved = store.save_settings(ACCOUNT, "espn", LEAGUE, SEASON,
                                {"mode": "approve"})
    assert saved["waivers_enabled"] is False


def test_plan_round_trips_waiver_upgrades(fake_db):
    upgrades = [{
        "kind": "waiver_upgrade", "slot": "K", "slot_id": 17,
        "reason": "upgrade", "starter_id": 108,
        "starter_name": "Player k1", "starter_score": 8.0,
        "targets": [{"player_id": 208, "score": 12.0}],
    }]
    saved = store.save_plan(ACCOUNT, "espn", LEAGUE, SEASON, {
        "team_id": 2, "scoring_period": 13, "mode": "auto",
        "snapshot": {1: 2}, "swaps": [], "lineup_items": [],
        "issues": [], "waiver_upgrades": upgrades,
    })
    assert saved["waiver_upgrades"] == upgrades
    assert store.get_plan(saved["id"])["waiver_upgrades"] == upgrades


def test_kill_switch_defaults_off(fake_db):
    assert store.get_kill_switch(ACCOUNT) is False
    assert store.set_kill_switch(ACCOUNT, True) is True
    assert store.get_kill_switch(ACCOUNT) is True
    assert store.get_kill_switch(999) is False


def test_new_plan_supersedes_open_plan(fake_db):
    p1 = store.save_plan(ACCOUNT, "espn", LEAGUE, SEASON, {
        "team_id": 2, "scoring_period": 13, "mode": "approve",
        "snapshot": {1: 2, 2: 20}, "swaps": [], "lineup_items": [], "issues": [],
    })
    p2 = store.save_plan(ACCOUNT, "espn", LEAGUE, SEASON, {
        "team_id": 2, "scoring_period": 13, "mode": "approve",
        "snapshot": {1: 2, 2: 20}, "swaps": [], "lineup_items": [], "issues": [],
    })
    assert store.get_plan(p1["id"])["status"] == "superseded"
    assert store.get_open_plan(ACCOUNT, "espn", LEAGUE, SEASON)["id"] == p2["id"]
    assert p1["snapshot_hash"] == p2["snapshot_hash"]


def test_audit_is_append_only_and_ordered(fake_db):
    store.record_audit(ACCOUNT, "espn", LEAGUE, SEASON, "planned", player_id=1)
    store.record_audit(ACCOUNT, "espn", LEAGUE, SEASON, "executed", player_id=1,
                       verification="verified")
    rows = store.list_audit(ACCOUNT, "espn", LEAGUE, SEASON)
    assert [r["action"] for r in rows] == ["executed", "planned"]
    assert not hasattr(store, "update_audit") and not hasattr(store, "delete_audit")
    with pytest.raises(ValueError):
        store.record_audit(ACCOUNT, "espn", LEAGUE, SEASON, "edited")


# ── Waiver cascades (Phase 1.5) ───────────────────────────────────────

def _cascade_payload(**over):
    payload = {
        "scoring_period": 13, "plan_id": 77, "gap_slot_id": 6,
        "gap_slot": "TE", "gap_reason": "bye", "starter_id": 106,
        "starter_name": "Player te1",
        "targets": [{"player_id": 201, "score": 11.0}],
        "status": "proposed",
    }
    payload.update(over)
    return payload


def test_cascade_create_get_update_round_trip(fake_db):
    row = store.create_cascade(ACCOUNT, "espn", LEAGUE, SEASON,
                               _cascade_payload())
    assert row["status"] == "proposed"
    assert row["targets"][0]["player_id"] == 201
    assert row["current_index"] == 0
    # One cascade per gap per week: the duplicate create is a no-op.
    assert store.create_cascade(ACCOUNT, "espn", LEAGUE, SEASON,
                                 _cascade_payload()) is None
    updated = store.update_cascade(
        row["id"], status="awaiting_processing", claim_id="claim-1",
        claim_target_id=201, attempts=[{"outcome": "placed"}])
    assert updated["status"] == "awaiting_processing"
    assert updated["claim_id"] == "claim-1"
    assert updated["attempts"] == [{"outcome": "placed"}]
    listed = store.list_cascades(ACCOUNT, "espn", LEAGUE, SEASON)
    assert [c["id"] for c in listed] == [row["id"]]
    assert store.get_cascade(row["id"])["claim_target_id"] == 201
    with pytest.raises(ValueError):
        store.update_cascade(row["id"], not_a_column=1)
