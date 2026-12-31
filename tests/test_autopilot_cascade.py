"""Waiver cascade (Phase 1.5): state machine, guardrails, modes, page.

Fixtures mirror test_autopilot_bye_ir.py: bundles are crafted so a
player's blended score equals his proj_pts, and the fake transport
applies waiver-family posts to a mutable payload + pending list, so
verify-by-re-read sees real post-write state. Cascade persistence is
an in-memory fake of autopilot_store's cascade functions; the real
store functions are covered by test_autopilot_store.py's patterns
against the same SQL the fake mirrors (unique gap per week).
"""
import copy
import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("pandas")

from dashboard_services import autopilot_cascade as cascade_mod
from dashboard_services import autopilot_notify as notify_mod
from dashboard_services import autopilot_plan as plan_mod
from dashboard_services import autopilot_preview
from dashboard_services import autopilot_store as store
from dashboard_services.pages.autopilot_page import build_autopilot_body

SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
LEAGUE = "887776065"
SEASON = 2026
ET = ZoneInfo("America/New_York")

CANON = {
    "101": "q1", "102": "rb1", "103": "rb2", "104": "wr1", "105": "wr2",
    "106": "te1", "107": "wr3", "108": "k1", "-16007": "KC",
    "110": "rb3", "111": "wr4", "112": "qb2", "113": "rb4", "114": "te2",
    "115": "wr5", "116": "wr6",
    "201": "fte1", "202": "fte2", "203": "fte3", "204": "frb1",
}
POS = {
    "q1": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB", "rb4": "RB",
    "wr1": "WR", "wr2": "WR", "wr3": "WR", "wr4": "WR", "wr5": "WR",
    "wr6": "WR", "te1": "TE", "te2": "TE", "k1": "K", "KC": "DEF",
    "qb2": "QB", "fte1": "TE", "fte2": "TE", "fte3": "TE",
    "frb1": "RB",
}
POS_ID = {"QB": 1, "RB": 2, "WR": 3, "TE": 4, "K": 5, "DEF": 16}
ELIGIBLE = {
    "QB": [0, 20], "RB": [2, 23, 20, 21], "WR": [4, 23, 20, 21],
    "TE": [6, 23, 20, 21], "K": [17, 20], "DEF": [16, 20],
}
SCORES = {
    "q1": 20, "rb1": 8, "rb2": 15, "wr1": 14, "wr2": 13, "te1": 10,
    "wr3": 12, "k1": 8, "KC": 7, "rb3": 18, "wr4": 9, "qb2": 18,
    "rb4": 5, "te2": 6, "wr5": 11, "wr6": 4,
    "fte1": 11, "fte2": 14, "fte3": 12, "frb1": 13,
}
BASE_SLOTS = {
    101: 0, 102: 2, 103: 2, 104: 4, 105: 4, 106: 6, 107: 23, 108: 17,
    -16007: 16, 110: 20, 111: 20, 112: 20, 113: 20, 114: 20, 115: 20,
    116: 21,
}
SLOT_COUNTS = {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "17": 1, "16": 1,
               "20": 6, "21": 1}
ACQ_PRIORITY = {
    "isUsingAcquisitionBudget": False,
    "acquisitionType": "WAIVERS_TRADITIONAL",
    "acquisitionBudget": 100, "minimumBid": 1,
    "waiverProcessDays": ["MONDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
                          "SATURDAY", "SUNDAY"],
    "waiverProcessHour": 11,
}
TARGETS = [
    {"player_id": 201, "canon_id": "fte1", "name": "Player fte1",
     "pos": "TE", "score": 11.0, "availability": "free_agent",
     "waiver_clear": None},
    {"player_id": 202, "canon_id": "fte2", "name": "Player fte2",
     "pos": "TE", "score": 14.0, "availability": "waivers",
     "waiver_clear": "Thu 3:00 AM ET"},
    {"player_id": 203, "canon_id": "fte3", "name": "Player fte3",
     "pos": "TE", "score": 12.0, "availability": "waivers",
     "waiver_clear": "Thu 3:00 AM ET"},
]


def make_bundles(scores=None):
    scores = dict(SCORES if scores is None else scores)
    return {
        canon: {
            "pos": POS[canon], "proj_pts": float(score),
            "recent_ppg": float(score), "season_ppg": float(score),
            "last4_ppg": float(score), "played_games": 8,
            "on_bye": canon == "te1", "injury_status": None,
            "team": "KC", "opponent": "DEN",
        }
        for canon, score in scores.items()
    }


def entry_for(pid, slot):
    canon = CANON[str(pid)]
    return {
        "playerId": pid, "lineupSlotId": slot, "lineupLocked": False,
        "playerPoolEntry": {
            "id": pid, "lineupSlotId": slot, "lineupLocked": False,
            "player": {
                "id": pid, "fullName": f"Player {canon}",
                "eligibleSlots": ELIGIBLE[POS[canon]],
                "defaultPositionId": POS_ID[POS[canon]],
                "injuryStatus": "ACTIVE", "proTeamId": 1,
            },
        },
    }


def make_payload(slots=None, *, acq=None, faab_spent=0):
    slots = dict(BASE_SLOTS if slots is None else slots)
    return {
        "id": int(LEAGUE),
        "scoringPeriodId": 13,
        "teams": [{
            "id": 2, "name": "Cook and Ball Torture", "owners": [SWID],
            "transactionCounter": {
                "acquisitionBudgetSpent": faab_spent, "acquisitions": 3},
            "waiverRank": 6,
            "roster": {"entries": [entry_for(p, s) for p, s in slots.items()]},
        }],
        "settings": {
            "scoringSettings": {"scoringItems": []},
            "rosterSettings": {"lineupSlotCounts": SLOT_COUNTS},
            "acquisitionSettings": dict(ACQ_PRIORITY if acq is None else acq),
        },
    }


def pool_payload(statuses=None):
    statuses = statuses or {201: "FREEAGENT", 202: "WAIVERS", 203: "WAIVERS"}
    players = []
    for pid, status in statuses.items():
        canon = CANON[str(pid)]
        entry = {
            "id": pid, "status": status, "onTeamId": 0,
            "player": {
                "id": pid, "fullName": f"Player {canon}",
                "defaultPositionId": POS_ID[POS[canon]],
                "eligibleSlots": [6, 23, 20], "injuryStatus": "ACTIVE",
                "proTeamId": 1,
            },
        }
        if status == "WAIVERS":
            entry["waiverProcessDate"] = 1796500000000
        players.append(entry)
    return {"players": players}


class FakeTransport:
    """Applies waiver posts to the payload + pending list."""

    def __init__(self, payload, pool=None, *, reject_types=()):
        self.payload = payload
        self.pool = pool if pool is not None else pool_payload()
        self.pending = []
        self.reject_types = set(reject_types)
        self.posts = []
        self._claim_seq = 0

    # reads
    def get_league(self, season, league_id, params):
        out = copy.deepcopy(self.payload)
        out["pendingTransactions"] = copy.deepcopy(self.pending)
        return out

    def get_free_agents(self, season, league_id, filter_obj):
        return copy.deepcopy(self.pool)

    # roster mutation helpers
    def _entries(self):
        return self.payload["teams"][0]["roster"]["entries"]

    def _add(self, pid):
        self._entries().append(entry_for(pid, 20))

    def _drop(self, pid):
        entries = self._entries()
        entries[:] = [e for e in entries if e["playerId"] != pid]

    # writes
    def post_transaction(self, season, league_id, payload):
        self.posts.append(copy.deepcopy(payload))
        tx_type = payload["type"]
        if tx_type in self.reject_types:
            return 409, {
                "status": "FAILED",
                "messages": ["TRAN_REJECTED_BY_TEST"],
                "details": [{"type": "TRAN_TEST",
                             "message": "rejected by the fake"}],
            }
        if tx_type == "FREEAGENT":
            for item in payload["items"]:
                if item["type"] == "ADD":
                    self._add(item["playerId"])
            return 200, {"status": "EXECUTED", "id": "txn-add"}
        if tx_type == "ROSTER":
            for item in payload["items"]:
                if item["type"] == "DROP":
                    self._drop(item["playerId"])
                elif item["type"] == "LINEUP":
                    for e in self._entries():
                        if e["playerId"] == item["playerId"]:
                            e["lineupSlotId"] = item["toLineupSlotId"]
            return 200, {"status": "EXECUTED", "id": "txn-roster"}
        if tx_type == "WAIVER" and payload["executionType"] == "CANCEL":
            rid = payload["relatedTransactionId"]
            self.pending = [tx for tx in self.pending if tx["id"] != rid]
            return 200, {"status": "CANCELED", "id": rid}
        if tx_type == "WAIVER":
            self._claim_seq += 1
            claim_id = f"claim-{self._claim_seq}"
            self.pending.append({
                "id": claim_id, "teamId": payload["teamId"],
                "type": "WAIVER", "status": "PENDING",
                "items": copy.deepcopy(payload["items"]),
                "bidAmount": payload["bidAmount"],
            })
            return 200, {"status": "PENDING", "id": claim_id}
        return 200, {"status": "EXECUTED", "id": "txn"}

    def process_pending(self, *, win=True):
        """Simulate a waiver processing run over the pending list."""
        for tx in list(self.pending):
            self.pending.remove(tx)
            if not win:
                continue
            for item in tx["items"]:
                if item["type"] == "ADD":
                    self._add(item["playerId"])
                elif item["type"] == "DROP":
                    self._drop(item["playerId"])


class FakeCascadeStore:
    def __init__(self):
        self.rows = {}
        self._next = 1

    def create(self, account_id, platform, league_id, season, cascade):
        key = (account_id, platform, str(league_id), season,
               cascade["scoring_period"], cascade.get("gap_slot_id"))
        for row in self.rows.values():
            if (row["account_id"], row["platform"], row["league_id"],
                    row["season"], row["scoring_period"],
                    row["gap_slot_id"]) == key:
                return None
        row = dict(cascade)
        row.update({
            "id": self._next, "account_id": account_id,
            "platform": platform, "league_id": str(league_id),
            "season": season, "current_index": 0,
            "claim_id": None, "claim_target_id": None,
            "claim_drop_id": None, "claim_bid": None,
            "claim_placed_at": None, "attempts": [],
            "stop_reason": None,
        })
        row["targets"] = copy.deepcopy(cascade.get("targets") or [])
        self.rows[self._next] = row
        self._next += 1
        return copy.deepcopy(row)

    def get(self, cascade_id):
        row = self.rows.get(int(cascade_id))
        return copy.deepcopy(row) if row else None

    def list(self, account_id, platform, league_id, season, *,
             scoring_period=None, active_only=False):
        out = []
        for row in self.rows.values():
            if row["account_id"] != account_id \
                    or row["league_id"] != str(league_id) \
                    or row["season"] != season:
                continue
            if scoring_period is not None \
                    and row["scoring_period"] != scoring_period:
                continue
            if active_only and row["status"] not in (
                    "proposed", "awaiting_processing"):
                continue
            out.append(copy.deepcopy(row))
        return sorted(out, key=lambda r: r["id"])

    def update(self, cascade_id, **fields):
        row = self.rows[int(cascade_id)]
        row.update(fields)
        return copy.deepcopy(row)


@pytest.fixture
def harness(monkeypatch):
    h = {
        "settings": dict(store.DEFAULT_SETTINGS, mode="auto",
                         waivers_enabled=True),
        "kill": False,
        "audit": [],
        "notes": [],
        "bundles": make_bundles(),
        "cascades": FakeCascadeStore(),
        "cred_calls": [],
    }
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda account_id, league_id, season: (
            h["cred_calls"].append(account_id),
            {"espn_s2": "s2", "swid": SWID})[1])
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda account_id: {"espn_s2": "s2", "swid": SWID})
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
    monkeypatch.setattr(autopilot_preview, "autopilot_access",
                        lambda *a: True)
    monkeypatch.setattr(store, "get_settings",
                        lambda *a: dict(h["settings"]))
    monkeypatch.setattr(store, "get_kill_switch", lambda *a: h["kill"])
    monkeypatch.setattr(store, "set_paused", lambda *a: None)
    monkeypatch.setattr(store, "get_plan", lambda plan_id: None)
    monkeypatch.setattr(store, "get_open_plan", lambda *a: None)
    monkeypatch.setattr(
        store, "record_audit",
        lambda *a, **k: h["audit"].append((a, k)))
    monkeypatch.setattr(store, "create_cascade", h["cascades"].create)
    monkeypatch.setattr(store, "get_cascade", h["cascades"].get)
    monkeypatch.setattr(store, "list_cascades", h["cascades"].list)
    monkeypatch.setattr(store, "update_cascade", h["cascades"].update)
    monkeypatch.setattr(
        notify_mod, "notify_cascade_event",
        lambda *a, **k: h["notes"].append((a, k)))
    return h


def seed(h, *, targets=None, mode=None):
    if mode:
        h["settings"]["mode"] = mode
    plan = {
        "id": 77, "scoring_period": 13,
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "TE", "slot_id": 6,
            "reason": "bye", "starter_id": 106,
            "starter_name": "Player te1",
            "targets": copy.deepcopy(targets or TARGETS),
        }],
    }
    created = cascade_mod.seed_cascades_from_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, plan)
    assert len(created) == 1
    return created[0]


def events(h):
    return [a[1].get("event") if len(a) > 1 else k.get("event")
            for a, k in [(n[0], n[1]) for n in h["notes"]]]


def note_events(h):
    out = []
    for args, kwargs in h["notes"]:
        out.append(args[4] if len(args) > 4 else kwargs.get("event"))
    return out


TUE_EVENING = datetime(2026, 12, 1, 19, 0, tzinfo=ET).astimezone(timezone.utc)
WED_EVENING = datetime(2026, 12, 2, 19, 0, tzinfo=ET).astimezone(timezone.utc)
THU_EVENING = datetime(2026, 12, 3, 19, 0, tzinfo=ET).astimezone(timezone.utc)


# ── Placement: instant free agent ─────────────────────────────────────

def test_instant_free_agent_add_fills_gap(harness):
    cascade = seed(harness)
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "filled"
    # Bench was full: the proven drop (ROSTER) goes first, then the
    # proven FREEAGENT add. The drop is the lowest-value bench player.
    assert [p["type"] for p in transport.posts] == ["ROSTER", "FREEAGENT"]
    assert transport.posts[0]["items"] == [
        {"playerId": 113, "type": "DROP", "fromTeamId": 2}]
    assert transport.posts[1]["items"] == [
        {"playerId": 201, "type": "ADD", "toTeamId": 2}]
    row = harness["cascades"].get(cascade["id"])
    assert row["status"] == "filled"
    assert row["attempts"][-1]["outcome"] == "added"
    assert note_events(harness) == ["added"]


def test_open_bench_slot_adds_without_drop(harness):
    slots = {p: s for p, s in BASE_SLOTS.items() if p != 115}
    cascade = seed(harness)
    transport = FakeTransport(make_payload(slots))
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "filled"
    assert [p["type"] for p in transport.posts] == ["FREEAGENT"]


# ── Placement: waiver claim lifecycle ─────────────────────────────────

def test_claim_placed_then_won(harness):
    cascade = seed(harness, targets=TARGETS[1:])
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    claim = transport.posts[0]
    assert claim["type"] == "WAIVER"
    assert claim["bidAmount"] is None  # priority league
    assert claim["items"] == [
        {"playerId": 202, "type": "ADD", "toTeamId": 2},
        {"playerId": 113, "type": "DROP", "fromTeamId": 2},
    ]
    row = harness["cascades"].get(cascade["id"])
    assert row["status"] == "awaiting_processing"
    assert row["claim_id"] == "claim-1"
    assert note_events(harness) == []

    transport.process_pending(win=True)
    out = cascade_mod.check_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=WED_EVENING)
    assert out["outcome"] == "filled"
    row = harness["cascades"].get(cascade["id"])
    assert row["status"] == "filled"
    assert note_events(harness) == ["won"]


def test_claim_still_pending_waits(harness):
    cascade = seed(harness, targets=TARGETS[1:])
    transport = FakeTransport(make_payload())
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    out = cascade_mod.check_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=WED_EVENING)
    assert out["outcome"] == "waiting"
    assert harness["cascades"].get(cascade["id"])["status"] == \
        "awaiting_processing"


def test_claim_failure_advances_and_places_next_target(harness):
    cascade = seed(harness, targets=TARGETS[1:])
    transport = FakeTransport(make_payload())
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    transport.process_pending(win=False)
    out = cascade_mod.check_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=WED_EVENING)
    # Auto mode: the next target's claim goes in during the same pass.
    assert out["outcome"] == "placed"
    row = harness["cascades"].get(cascade["id"])
    assert row["status"] == "awaiting_processing"
    assert row["claim_target_id"] == 203
    assert row["current_index"] == 1
    outcomes = [a["outcome"] for a in row["attempts"]]
    assert "claim_failed" in outcomes and outcomes[-1] == "placed"
    assert note_events(harness) == []


def test_claim_failure_exhausts_targets(harness):
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload())
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    transport.process_pending(win=False)
    out = cascade_mod.check_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=WED_EVENING)
    assert out["outcome"] == "exhausted"
    assert harness["cascades"].get(cascade["id"])["status"] == "exhausted"
    assert note_events(harness) == ["exhausted"]


def test_rejection_stops_cascade_without_retry(harness):
    cascade = seed(harness, targets=TARGETS[1:])
    transport = FakeTransport(make_payload(), reject_types={"WAIVER"})
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "stopped"
    row = harness["cascades"].get(cascade["id"])
    assert row["status"] == "stopped"
    assert "TRAN_REJECTED_BY_TEST" in row["stop_reason"]
    assert len(transport.posts) == 1  # no blind retry
    assert note_events(harness) == ["stopped"]


# ── Guardrails ────────────────────────────────────────────────────────

def test_below_bar_target_is_skipped_for_next(harness):
    # Every bench player scores 12+: the cheapest drop costs 12, so
    # fte1 at 11 cannot clear the 1.05 x 12 = 12.6 bar, but fte2 at
    # 14 can.
    harness["bundles"] = make_bundles({
        **SCORES, "rb4": 12, "te2": 12, "wr4": 12, "wr5": 13})
    cascade = seed(harness)
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    row = harness["cascades"].get(cascade["id"])
    assert row["claim_target_id"] == 202
    assert row["attempts"][0]["outcome"] == "below_bar"


def test_protected_player_is_never_the_drop(harness):
    harness["settings"]["protected_player_ids"] = [113]
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload())
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    # Next-lowest bench player (te2, 114) is dropped instead.
    assert transport.posts[0]["items"][1] == {
        "playerId": 114, "type": "DROP", "fromTeamId": 2}


def test_all_bench_protected_stops_without_a_write(harness):
    harness["settings"]["protected_player_ids"] = [
        110, 111, 112, 113, 114, 115]
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "stopped"
    assert "No legal drop" in harness["cascades"].get(
        cascade["id"])["stop_reason"]
    assert transport.posts == []


def test_gap_starter_is_never_the_drop(harness):
    # Pathological roster: the bye starter sits on the bench with the
    # lowest score on the team. He is still never the drop.
    slots = dict(BASE_SLOTS)
    slots[106] = 20
    slots[115] = 6  # wr5 starts at TE slot in this fixture's world
    harness["bundles"] = make_bundles({**SCORES, "te1": 1})
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload(slots))
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    dropped = transport.posts[0]["items"][1]["playerId"]
    assert dropped != 106
    assert dropped == 113


def test_faab_per_claim_cap_stops_before_any_write(harness):
    faab_acq = dict(ACQ_PRIORITY, isUsingAcquisitionBudget=True,
                    acquisitionBudget=100, minimumBid=5)
    harness["settings"]["faab_cap_per_claim"] = 3
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload(acq=faab_acq))
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "stopped"
    assert "per-claim" in harness["cascades"].get(
        cascade["id"])["stop_reason"]
    assert transport.posts == []


def test_faab_bid_is_league_minimum_and_weekly_cap_binds(harness):
    faab_acq = dict(ACQ_PRIORITY, isUsingAcquisitionBudget=True,
                    acquisitionBudget=100, minimumBid=5)
    harness["settings"]["faab_cap_per_week"] = 5
    transport = FakeTransport(make_payload(acq=faab_acq))
    first = seed(harness, targets=TARGETS[1:2])
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, first["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["bidAmount"] == 5
    # A second cascade in the same week: 5 already committed, the
    # next 5 bid would breach the weekly cap of 5.
    plan = {
        "id": 78, "scoring_period": 13,
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "K", "slot_id": 17,
            "reason": "bye", "starter_id": 108,
            "starter_name": "Player k1",
            "targets": [dict(TARGETS[1])],
        }],
    }
    created = cascade_mod.seed_cascades_from_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, plan)
    assert len(created) == 1
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, created[0]["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "stopped"
    assert "weekly FAAB cap" in harness["cascades"].get(
        created[0]["id"])["stop_reason"]


def test_credentials_resolve_for_acting_account_only(harness):
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload())
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert harness["cred_calls"], "credentials were resolved"
    assert set(harness["cred_calls"]) == {ACCOUNT}


# ── Modes ─────────────────────────────────────────────────────────────

def test_waivers_off_gates_placement(harness):
    harness["settings"]["waivers_enabled"] = False
    cascade = seed(harness)
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "gated_waivers_off"
    assert transport.posts == []


def test_kill_switch_gates_placement(harness):
    harness["kill"] = True
    cascade = seed(harness)
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "gated_kill_switch"
    assert transport.posts == []


def test_approve_proposes_and_accept_places(harness, monkeypatch):
    cascade = seed(harness, targets=TARGETS[1:], mode="approve")
    transport = FakeTransport(make_payload())
    # The evening pass now builds a plan for seeding on any weekday;
    # this test's subject is the pre-seeded cascade, so the build
    # finds no gaps.
    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan",
        lambda *a, **k: {"status": "no_moves", "plan": {
            "id": 88, "scoring_period": 13, "coverage_gaps": []}})
    monkeypatch.setattr(
        cascade_mod, "_cascade_candidate_leagues",
        lambda: [{"account_id": ACCOUNT, "platform": "espn",
                  "league_id": LEAGUE, "season": SEASON}])
    summary = cascade_mod.run_cascade_pass(
        now=WED_EVENING, transport_factory=lambda *a: transport)
    assert summary["ran"] is True
    assert transport.posts == []  # Approve never places on schedule
    out = cascade_mod.accept_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=WED_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["type"] == "WAIVER"


def test_skip_advances_without_writing(harness):
    cascade = seed(harness, mode="approve")
    out = cascade_mod.skip_cascade_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"], now=WED_EVENING)
    assert out["outcome"] == "advanced"
    row = harness["cascades"].get(cascade["id"])
    assert row["current_index"] == 1
    assert row["attempts"][-1]["outcome"] == "skipped_by_user"


def test_cancel_placed_claim(harness):
    cascade = seed(harness, targets=TARGETS[1:])
    transport = FakeTransport(make_payload())
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    out = cascade_mod.cancel_cascade_claim(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=WED_EVENING)
    assert out["outcome"] == "stopped"
    cancel = transport.posts[-1]
    assert cancel["type"] == "WAIVER"
    assert cancel["executionType"] == "CANCEL"
    assert cancel["relatedTransactionId"] == "claim-1"
    assert "items" not in cancel and "bidAmount" not in cancel
    assert transport.pending == []
    row = harness["cascades"].get(cascade["id"])
    assert row["attempts"][-1]["outcome"] == "cancelled_by_user"


# ── The evening pass ──────────────────────────────────────────────────

def test_pass_outside_evening_is_quiet(harness):
    morning = datetime(2026, 12, 1, 10, 0, tzinfo=ET).astimezone(
        timezone.utc)
    summary = cascade_mod.run_cascade_pass(now=morning)
    assert summary["ran"] is False
    assert summary["reason"] == "not_evening"


def _patch_slate(monkeypatch, *, when="future"):
    """Control the week's kickoffs for the stale-week seed guard.

    _week_stale() calls a week stale when EVERY kickoff is at or
    before the pass's clock, and that clock is not one single time:
    the evening-pass tests pin it (TUE/WED/THU_EVENING), while the
    Run now tests go through run_league_pass, which takes no `now`
    and reads the real wall clock. An absolute kickoff date is a
    time bomb here (the original 2026-12-03 20:20 ET "future"
    kickoff expired that evening and the Run now tests lost their
    cascade step). So the kickoff is anchored to BOTH clocks with
    a two-day margin: "future" sits past the later of the real now
    and the last pinned evening, "past" before the earlier of the
    real now and the first pinned evening. It cannot expire."""
    evenings = (TUE_EVENING, WED_EVENING, THU_EVENING)
    real_now = datetime.now(timezone.utc)
    if when == "future":
        kickoff = max([real_now, *evenings]) + timedelta(days=2)
    else:
        kickoff = min([real_now, *evenings]) - timedelta(days=2)
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.week_kickoffs",
        lambda season, week, rows=None: [kickoff])


def _patch_pass(monkeypatch, plan, *, slate="future"):
    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan",
        lambda *a, **k: {"status": "planned", "plan": plan})
    monkeypatch.setattr(
        cascade_mod, "_cascade_candidate_leagues",
        lambda: [{"account_id": ACCOUNT, "platform": "espn",
                  "league_id": LEAGUE, "season": SEASON}])
    _patch_slate(monkeypatch, when=slate)


def _gap_plan(targets, *, plan_id=77):
    return {
        "id": plan_id, "scoring_period": 13, "mode": "auto",
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "TE", "slot_id": 6,
            "reason": "bye", "starter_id": 106,
            "starter_name": "Player te1",
            "targets": copy.deepcopy(targets),
        }],
    }


def test_tuesday_pass_seeds_and_places_in_auto(harness, monkeypatch):
    transport = FakeTransport(make_payload())
    plan = {
        "id": 77, "scoring_period": 13, "mode": "auto",
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "TE", "slot_id": 6,
            "reason": "bye", "starter_id": 106,
            "starter_name": "Player te1",
            "targets": copy.deepcopy(TARGETS[1:]),
        }],
    }
    _patch_pass(monkeypatch, plan)
    summary = cascade_mod.run_cascade_pass(
        now=TUE_EVENING, transport_factory=lambda *a: transport)
    assert summary["seeded"] == 1
    assert summary["placed"] == 1
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    assert rows[0]["status"] == "awaiting_processing"


# ── Mid-week seeding (the gap no longer waits for Tuesday) ────────────

def test_wednesday_pass_seeds_and_adds_free_agent_in_auto(
        harness, monkeypatch):
    transport = FakeTransport(make_payload())
    _patch_pass(monkeypatch, _gap_plan(TARGETS))
    summary = cascade_mod.run_cascade_pass(
        now=WED_EVENING, transport_factory=lambda *a: transport)
    # Seeded and filled in the same Wednesday pass: the top target
    # is a free agent, so the add lands immediately.
    assert summary["seeded"] == 1
    assert summary["filled"] == 1
    assert [p["type"] for p in transport.posts] == ["ROSTER", "FREEAGENT"]
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    assert rows[0]["status"] == "filled"
    assert note_events(harness) == ["added"]


def test_wednesday_pass_seeds_proposal_in_approve(harness, monkeypatch):
    harness["settings"]["mode"] = "approve"
    transport = FakeTransport(make_payload())
    _patch_pass(monkeypatch, _gap_plan(TARGETS))
    summary = cascade_mod.run_cascade_pass(
        now=WED_EVENING, transport_factory=lambda *a: transport)
    assert summary["seeded"] == 1
    assert summary["placed"] == 0 and summary["filled"] == 0
    assert transport.posts == []  # proposal only, nothing placed
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    assert rows[0]["status"] == "proposed"


def test_wednesday_pass_places_claim_for_waivers_target(
        harness, monkeypatch):
    transport = FakeTransport(make_payload())
    _patch_pass(monkeypatch, _gap_plan(TARGETS[1:]))
    summary = cascade_mod.run_cascade_pass(
        now=WED_EVENING, transport_factory=lambda *a: transport)
    # A claim placed Wednesday night processes at the league's next
    # processing run just fine; no waiting for Tuesday.
    assert summary["seeded"] == 1
    assert summary["placed"] == 1
    assert transport.posts[0]["type"] == "WAIVER"
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    assert rows[0]["status"] == "awaiting_processing"
    assert rows[0]["claim_target_id"] == 202


def test_stale_week_gap_does_not_seed(harness, monkeypatch):
    transport = FakeTransport(make_payload())
    _patch_pass(monkeypatch, _gap_plan(TARGETS), slate="past")
    summary = cascade_mod.run_cascade_pass(
        now=WED_EVENING, transport_factory=lambda *a: transport)
    assert summary["seeded"] == 0
    assert transport.posts == []
    assert harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON) == []
    assert any(d.get("outcome") == "stale_week"
               for d in summary["details"])


# ── Run now works the cascade too ─────────────────────────────────────

def _patch_run_now(monkeypatch, plan):
    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan",
        lambda *a, **k: {"status": "no_moves", "plan": plan})
    monkeypatch.setattr(
        notify_mod, "notify_execution", lambda *a, **k: {})
    monkeypatch.setattr(
        notify_mod, "notify_plan_waiting", lambda *a, **k: {})
    _patch_slate(monkeypatch)


def test_run_now_seeds_and_fills_from_built_plan(harness, monkeypatch):
    from dashboard_services import autopilot_schedule as sched

    transport = FakeTransport(make_payload())
    plan = _gap_plan(TARGETS)
    plan["swaps"] = []
    _patch_run_now(monkeypatch, plan)
    out = sched.run_league_pass(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport)
    assert out["outcome"] == "no_moves"
    assert out["cascade"] == {"seeded": 1, "placed": 0, "filled": 1,
                              "advanced": 0, "stopped": 0}
    assert [p["type"] for p in transport.posts] == ["ROSTER", "FREEAGENT"]
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    assert rows[0]["status"] == "filled"


def test_run_now_approve_seeds_proposal_without_placing(
        harness, monkeypatch):
    from dashboard_services import autopilot_schedule as sched

    harness["settings"]["mode"] = "approve"
    transport = FakeTransport(make_payload())
    plan = _gap_plan(TARGETS)
    plan["swaps"] = []
    plan["mode"] = "approve"
    _patch_run_now(monkeypatch, plan)
    out = sched.run_league_pass(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport)
    assert out["outcome"] == "no_moves"
    assert out["cascade"]["seeded"] == 1
    assert transport.posts == []
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    assert rows[0]["status"] == "proposed"


def test_seeding_dedups_per_gap(harness):
    first = seed(harness)
    plan = {
        "id": 78, "scoring_period": 13,
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "TE", "slot_id": 6,
            "reason": "bye", "starter_id": 106,
            "starter_name": "Player te1",
            "targets": copy.deepcopy(TARGETS),
        }],
    }
    again = cascade_mod.seed_cascades_from_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, plan)
    assert again == []
    assert len(harness["cascades"].list(
        ACCOUNT, "espn", LEAGUE, SEASON)) == 1
    assert first["id"]


# ── Page ──────────────────────────────────────────────────────────────

def _page_data(harness, cascades, mode="approve"):
    return {
        "settings": dict(harness["settings"], mode=mode),
        "kill_switch": False, "audit": [], "roster": [], "plan": None,
        "plan_status": "", "plan_error": None, "cascades": cascades,
        "scoring_period": 13, "next_run_label": "Tue, Dec 1 · 7:00 PM ET",
    }


def test_page_renders_cascade_queue_in_approve(harness):
    cascade = seed(harness, mode="approve")
    body = build_autopilot_body(
        "espn", SEASON, LEAGUE, {}, _page_data(harness, [cascade]))
    assert "Waivers" in body
    assert "Player fte1" in body
    assert f'data-ap-cascade-accept="{cascade["id"]}"' in body
    assert f'data-ap-cascade-skip="{cascade["id"]}"' in body
    assert "Cascade target 1 of 3" in body
    # The waivers guardrail controls render too.
    assert 'data-ap-setting="waivers_enabled"' in body
    assert 'data-ap-cap="faab_cap_per_claim"' in body


def test_page_auto_shows_status_without_accept(harness):
    cascade = seed(harness, targets=TARGETS[1:])
    transport = FakeTransport(make_payload())
    cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    row = harness["cascades"].get(cascade["id"])
    body = build_autopilot_body(
        "espn", SEASON, LEAGUE, {}, _page_data(harness, [row], mode="auto"))
    assert "Claim placed" in body
    assert "data-ap-cascade-accept=\"" not in body
    assert f'data-ap-cascade-cancel="{cascade["id"]}"' in body


# ── Post-fill plan refresh ────────────────────────────────────────
# The plan a pass works from is built before the cascade step runs,
# so without a refresh the stored plan keeps reporting a gap the
# cascade has already filled (and keeps listing the pickup as a
# free-agent target). The fill rebuilds the stored plan when the
# open plan still carries that gap.

def _open_plan_with_te_gap(period=13):
    return {
        "id": 77, "scoring_period": period, "status": "open",
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "TE", "slot_id": 6,
            "reason": "bye", "starter_id": 106,
            "starter_name": "Player te1", "targets": [],
        }],
    }


def _build_recorder(monkeypatch, *, raises=False):
    calls = []

    def fake_build(*a, **k):
        calls.append((a, k))
        if raises:
            raise RuntimeError("read failed")
        return {"status": "planned", "plan": {}}

    monkeypatch.setattr(
        "dashboard_services.autopilot_plan.build_plan", fake_build)
    return calls


def test_fill_rebuilds_open_plan_carrying_the_gap(harness, monkeypatch):
    cascade = seed(harness)
    monkeypatch.setattr(
        store, "get_open_plan", lambda *a: _open_plan_with_te_gap())
    calls = _build_recorder(monkeypatch)
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "filled"
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[:4] == (ACCOUNT, "espn", LEAGUE, SEASON)
    assert kwargs.get("transport") is transport


def test_fill_skips_refresh_when_open_plan_is_another_week(
        harness, monkeypatch):
    cascade = seed(harness)
    monkeypatch.setattr(
        store, "get_open_plan",
        lambda *a: _open_plan_with_te_gap(period=14))
    calls = _build_recorder(monkeypatch)
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=FakeTransport(make_payload()), now=TUE_EVENING)
    assert out["outcome"] == "filled"
    assert calls == []


def test_fill_skips_refresh_when_gap_already_gone(harness, monkeypatch):
    cascade = seed(harness)
    plan = _open_plan_with_te_gap()
    plan["coverage_gaps"] = []
    monkeypatch.setattr(store, "get_open_plan", lambda *a: plan)
    calls = _build_recorder(monkeypatch)
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=FakeTransport(make_payload()), now=TUE_EVENING)
    assert out["outcome"] == "filled"
    assert calls == []


def test_fill_survives_a_failed_plan_refresh(harness, monkeypatch):
    cascade = seed(harness)
    monkeypatch.setattr(
        store, "get_open_plan", lambda *a: _open_plan_with_te_gap())
    _build_recorder(monkeypatch, raises=True)
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=FakeTransport(make_payload()), now=TUE_EVENING)
    assert out["outcome"] == "filled"
    assert harness["cascades"].get(cascade["id"])["status"] == "filled"


def test_end_to_end_fill_rebuilds_plan_without_the_gap(
        harness, monkeypatch):
    """The production chain: a real plan build over a roster whose
    TE starter is on bye reports the gap; the cascade adds the top
    free-agent target (the fake transport's roster changes with the
    post); the post-fill refresh rebuilds the plan from the same
    read path and the new plan reports no TE gap."""
    saved = []

    def fake_save_plan(account_id, platform, league_id, season, plan):
        row = dict(plan, id=100 + len(saved), status="open")
        saved.append(row)
        return row

    monkeypatch.setattr(store, "save_plan", fake_save_plan)
    monkeypatch.setattr(
        store, "get_open_plan", lambda *a: saved[-1] if saved else None)
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.schedule_locked_teams",
        lambda *a, **k: set())
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: {})
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.slate_is_complete",
        lambda *a, **k: False)
    # The free agent is the top target (mirrors the live case: the
    # cascade's first target was an instantly addable free agent).
    scores = dict(SCORES, fte1=15)
    harness["bundles"] = make_bundles(scores)
    # No second rostered TE: te1 (on bye) is the only one, so the
    # slot cannot be filled from the roster.
    slots = {p: s for p, s in BASE_SLOTS.items() if p != 114}
    transport = FakeTransport(make_payload(slots))
    built = plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport)
    plan = built["plan"]
    assert [g["slot"] for g in plan["coverage_gaps"]] == ["TE"]
    assert plan["coverage_gaps"][0]["targets"][0]["player_id"] == 201
    created = cascade_mod.seed_cascades_from_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, plan)
    # The TE gap seeds, and so does a FLEX waiver upgrade (the FA
    # WR outscores the FLEX starter past the bar): upgrades seed
    # alongside gaps since 2026-12-24. This test works the TE one.
    te_created = [c for c in created if c["gap_slot"] == "TE"]
    assert len(te_created) == 1
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, te_created[0]["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "filled"
    roster_ids = {e["playerId"] for e in transport.payload["teams"][0]
                  ["roster"]["entries"]}
    assert 201 in roster_ids
    # The fill refreshed the stored plan exactly once, and the
    # rebuilt plan (same production read path, post-add roster)
    # reports no TE gap.
    assert len(saved) == 2
    assert all(g["slot"] != "TE" for g in saved[-1]["coverage_gaps"])


# ── Page: gap/cascade reconciliation ──────────────────────────────

def _gap_plan_dict():
    return {
        "id": 77, "scoring_period": 13, "swaps": [], "issues": [],
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "TE", "slot_id": 6,
            "reason": "empty", "starter_id": None, "starter_name": None,
            "targets": [dict(TARGETS[0])],
        }],
    }


def _cascade_row(status, *, slot="TE", slot_id=6, period=13, index=0):
    return {
        "id": 5, "scoring_period": period, "status": status,
        "gap_slot": slot, "gap_slot_id": slot_id,
        "targets": copy.deepcopy(TARGETS), "current_index": index,
        "claim_target_id": 202, "stop_reason": None,
    }


def _page_with(harness, cascades, plan, mode="auto"):
    data = _page_data(harness, cascades, mode=mode)
    data["plan"] = plan
    return build_autopilot_body("espn", SEASON, LEAGUE, {}, data)


def test_page_filled_cascade_suppresses_the_gap_block(harness):
    body = _page_with(
        harness, [_cascade_row("filled")], _gap_plan_dict(), mode="auto")
    assert "TE gap filled" in body
    assert "Filled" in body
    assert "Coverage gaps the next run cannot fill" not in body
    assert "No TE available" not in body


def test_page_live_cascade_carries_the_gap_not_the_cannot_fill_block(
        harness):
    body = _page_with(
        harness, [_cascade_row("proposed")], _gap_plan_dict(), mode="approve")
    assert "Add Player fte1 (TE) for the TE gap" in body
    assert 'data-ap-cascade-accept="5"' in body
    assert "Coverage gaps the next run cannot fill" not in body
    assert "No TE available" not in body


def test_page_awaiting_cascade_suppresses_the_gap_block(harness):
    body = _page_with(
        harness, [_cascade_row("awaiting_processing")], _gap_plan_dict(),
        mode="auto")
    assert "Claim in for Player fte2 for the TE gap" in body
    assert "Coverage gaps the next run cannot fill" not in body
    assert "No TE available" not in body


def test_page_gap_without_a_cascade_still_renders(harness):
    body = _page_with(harness, [], _gap_plan_dict(), mode="auto")
    assert "Coverage gaps the next run cannot fill" in body
    assert "No TE available" in body


def test_page_exhausted_cascade_leaves_the_gap_block(harness):
    body = _page_with(
        harness, [_cascade_row("exhausted")], _gap_plan_dict(), mode="auto")
    assert "No targets left for the TE gap" in body
    assert "Coverage gaps the next run cannot fill" in body
    assert "No TE available" in body


def test_page_filled_cascade_for_another_slot_keeps_the_gap(harness):
    body = _page_with(
        harness, [_cascade_row("filled", slot="K", slot_id=17)],
        _gap_plan_dict(), mode="auto")
    assert "Coverage gaps the next run cannot fill" in body
    assert "No TE available" in body


# ── Drop order: keep-worth (2026-12-30) ────────────────────────────
# Kaedon's ruling: the drop is the player worth the least to keep,
# and it should just be logical. Keep-worth is served player value
# (league format) split across the bench cover at his position, so
# the Brown case, the only-backup-RB case, and the super-low-value
# case below all fall out of the one comparison: no start-score
# ordering, no protection classes, no thresholds.

def _value_row(canon, position, **cols):
    row = {"id": canon, "position": position, "value": None,
           "sf_value": None, "redraft_value_1qb": None,
           "redraft_value_sf": None}
    row.update(cols)
    return row


def _patch_values(monkeypatch, rows):
    monkeypatch.setattr(
        "dashboard_services.player_value_history."
        "load_current_values_from_db",
        lambda: [dict(r) for r in rows])


def _mark_out(h, *canons):
    for canon in canons:
        h["bundles"][canon]["injury_status"] = "Out"


def _rename(payload, names):
    for e in payload["teams"][0]["roster"]["entries"]:
        if e["playerId"] in names:
            e["playerPoolEntry"]["player"]["fullName"] = \
                names[e["playerId"]]
    return payload


def _k_on_bench_slots():
    # k1 rides the bench; wr5 holds the K slot in this fixture's
    # world (same license as test_gap_starter_is_never_the_drop).
    slots = dict(BASE_SLOTS)
    slots[108] = 20
    slots[115] = 17
    return slots


def test_brown_scenario_zero_start_score_rb_is_not_the_drop(
        harness, monkeypatch):
    # The Chase Brown shape (2026-12-30): three bench players price
    # at exactly 0.0 start score under stale Out tags, rb3 among
    # them and renamed to sort first alphabetically. Under the old
    # start-score order the alphabet dropped the starting-caliber
    # RB. Under keep-worth his 0.0 start score is irrelevant: his
    # 300 splits across the two bench RBs (150), while the Out K's
    # keep-worth is his full 5, the least on the bench, so the K
    # is the drop.
    _mark_out(harness, "rb3", "qb2", "k1")
    _patch_values(monkeypatch, [
        _value_row("rb3", "RB", redraft_value_1qb=300.0),
        _value_row("qb2", "QB", redraft_value_1qb=40.0),
        _value_row("k1", "K", redraft_value_1qb=5.0),
        _value_row("wr4", "WR", redraft_value_1qb=60.0),
        _value_row("rb4", "RB", redraft_value_1qb=25.0),
        _value_row("te2", "TE", redraft_value_1qb=30.0),
    ])
    cascade = seed(harness, targets=TARGETS[1:2])
    payload = _rename(make_payload(_k_on_bench_slots()), {
        110: "Aaron Aardvark", 112: "Mike Middle", 108: "Zach Zulu"})
    transport = FakeTransport(payload)
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["items"] == [
        {"playerId": 202, "type": "ADD", "toTeamId": 2},
        {"playerId": 108, "type": "DROP", "fromTeamId": 2},
    ]


def test_start_score_does_not_order_the_drop(harness, monkeypatch):
    # Replaces test_distinct_start_scores_still_order_by_start_
    # score, which pinned the doctrine Kaedon reversed on
    # 2026-12-30. rb4 owns the lowest start score on the bench (5)
    # AND the highest served value (999), and he stays; wr5, with a
    # higher start score, is the drop because his served value is
    # the lowest on the bench. (wr5's bundle is lowered to 6 only
    # so the x1.05 bar against his start score still clears: the
    # bar prices the pickup against the drop, it does not order
    # the drop.)
    harness["bundles"] = make_bundles({**SCORES, "wr5": 6})
    _patch_values(monkeypatch, [
        _value_row("rb4", "RB", redraft_value_1qb=999.0),
        _value_row("wr5", "WR", redraft_value_1qb=1.0),
    ])
    cascade = seed(harness)
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "filled"
    assert transport.posts[0]["items"] == [
        {"playerId": 115, "type": "DROP", "fromTeamId": 2}]


def test_missing_value_falls_back_behind_valued(
        harness, monkeypatch, caplog):
    # The K carries NO served value at all. He must not read as a
    # zero-value easiest drop: he sorts behind every valued
    # candidate, the valuable RB stays, and the fallback is logged.
    # The drop is the backup QB: his keep-worth is his full 40
    # (sole bench QB), still below rb3's 300 split across the two
    # bench RBs (150).
    _mark_out(harness, "rb3", "qb2", "k1")
    _patch_values(monkeypatch, [
        _value_row("rb3", "RB", redraft_value_1qb=300.0),
        _value_row("qb2", "QB", redraft_value_1qb=40.0),
        # no k1 row: no served value
    ])
    cascade = seed(harness, targets=TARGETS[1:2])
    payload = _rename(make_payload(_k_on_bench_slots()), {
        110: "Aaron Aardvark", 112: "Mike Middle", 108: "Zach Zulu"})
    transport = FakeTransport(payload)
    with caplog.at_level(
            logging.INFO,
            logger="dashboard_services.autopilot_cascade"):
        out = cascade_mod.place_current_target(
            ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
            transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["items"][1] == {
        "playerId": 112, "type": "DROP", "fromTeamId": 2}
    assert "no served value" in caplog.text
    assert "Zach Zulu" in caplog.text


def test_equal_value_breaks_on_positional_standing(
        harness, monkeypatch):
    # Equal served values, and each splits across one bench mate
    # at his position, so the keep-worth ties at 50: the deeper
    # positional standing is the more replaceable player. rb3
    # stands RB3 of three in the table; wr4 stands WR1 of one.
    # The RB goes, even though the alphabet ("Aaron Aardvark")
    # favors dropping the WR.
    _mark_out(harness, "rb3", "wr4")
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=500.0),
        _value_row("rb2", "RB", redraft_value_1qb=400.0),
        _value_row("rb3", "RB", redraft_value_1qb=100.0),
        _value_row("wr4", "WR", redraft_value_1qb=100.0),
    ])
    cascade = seed(harness, targets=TARGETS[1:2])
    payload = _rename(make_payload(), {
        110: "Zach Zulu", 111: "Aaron Aardvark"})
    transport = FakeTransport(payload)
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["items"][1] == {
        "playerId": 110, "type": "DROP", "fromTeamId": 2}


def test_drop_order_uses_superflex_values_in_sf_league(
        harness, monkeypatch):
    # Superflex league (OP slot in the payload): the SF columns
    # price the backup QB like a starter (keep-worth 900), so the
    # K (keep-worth 50) is the drop even though the QB's 1QB price
    # is the lowest of the three.
    _mark_out(harness, "rb3", "qb2", "k1")
    _patch_values(monkeypatch, [
        _value_row("rb3", "RB", redraft_value_1qb=300.0,
                   redraft_value_sf=300.0),
        _value_row("qb2", "QB", redraft_value_1qb=1.0,
                   redraft_value_sf=900.0),
        _value_row("k1", "K", redraft_value_1qb=50.0,
                   redraft_value_sf=50.0),
    ])
    payload = make_payload(_k_on_bench_slots())
    payload["settings"]["rosterSettings"]["lineupSlotCounts"] = {
        **SLOT_COUNTS, "7": 1}
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(payload)
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["items"][1] == {
        "playerId": 108, "type": "DROP", "fromTeamId": 2}


def _rb4_to_ir_slots():
    # rb4 rides the IR slot instead of the bench, so rb3 is the
    # roster's ONLY bench RB.
    slots = dict(BASE_SLOTS)
    slots[113] = 21
    return slots


def test_only_backup_rb_is_not_the_drop_despite_zero_start_score(
        harness, monkeypatch):
    # Kaedon's case (2026-12-30): the roster's only backup RB is
    # Out this week, so his start score is 0.0, and his served value
    # (80) is slightly BELOW a bench WR's (90). Start score would
    # drop him first; raw value would drop him too. Keep-worth
    # saves him with no special case: as the only bench RB his 80
    # is undiscounted, while the WR's 90 splits across the two
    # bench WRs (45), so the deeper WR spot supplies the drop.
    _mark_out(harness, "rb3")
    _patch_values(monkeypatch, [
        _value_row("rb3", "RB", redraft_value_1qb=80.0),
        _value_row("wr4", "WR", redraft_value_1qb=90.0),
        _value_row("qb2", "QB", redraft_value_1qb=200.0),
        _value_row("te2", "TE", redraft_value_1qb=150.0),
        _value_row("wr5", "WR", redraft_value_1qb=120.0),
    ])
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload(_rb4_to_ir_slots()))
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["items"] == [
        {"playerId": 202, "type": "ADD", "toTeamId": 2},
        {"playerId": 111, "type": "DROP", "fromTeamId": 2},
    ]


def test_super_low_value_sole_backup_still_drops(
        harness, monkeypatch):
    # The other side of the same comparison (Kaedon, 2026-12-30):
    # the only backup RB is worth 10 while every other candidate
    # is worth 150 or more. No exception rule is needed: his
    # keep-worth is his full 10 (sole bench RB, nothing to split
    # across), and 10 is still the least keep-worth on the bench
    # (the next lowest is wr4's 200 split across two bench WRs,
    # 100), so he is the drop, even though his start score (10)
    # is not the lowest on the bench either.
    harness["bundles"] = make_bundles({**SCORES, "rb3": 10})
    _patch_values(monkeypatch, [
        _value_row("rb3", "RB", redraft_value_1qb=10.0),
        _value_row("wr4", "WR", redraft_value_1qb=200.0),
        _value_row("qb2", "QB", redraft_value_1qb=300.0),
        _value_row("te2", "TE", redraft_value_1qb=150.0),
        _value_row("wr5", "WR", redraft_value_1qb=250.0),
    ])
    cascade = seed(harness, targets=TARGETS[1:2])
    transport = FakeTransport(make_payload(_rb4_to_ir_slots()))
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "placed"
    assert transport.posts[0]["items"] == [
        {"playerId": 202, "type": "ADD", "toTeamId": 2},
        {"playerId": 110, "type": "DROP", "fromTeamId": 2},
    ]


# ── Upgrade comparison: value + projection + recent form ───────────
# Kaedon's ruling (2026-12-30, later the same night as keep-worth):
# an upgrade swap judged on one number at a time is not logical.
# Hampton was dropped for Perine's spike week and Etienne for
# Tucker's because the x1.05 bar on the blended start score was the
# whole decision -- and the blend dilutes projection and recent
# form (20% last-4 weight, form factor capped at +/-8%) and
# carries no value at all. The gate in _upgrade_verdict compares
# the pickup against the player he displaces on all three legs:
# he must be at least as good on projection, on recent form (PPG
# over the last 3 played games), and, when both are priced, on
# keep-worth. The bar still applies on top.
#
# Fixture algebra: with season_ppg == recent_ppg the form factor is
# neutral and with last4_ppg == proj_pts the blended base is the
# projection, so a _legs_bundle player's start score equals his
# proj_pts unless a test deliberately moves last4 (the spike's
# lever) or season (the form lever) to lift the blend over the bar
# while the raw legs trail.

def _legs_bundle(canon, proj, recent, *, last4=None, season=None,
                 games=8):
    return {
        "pos": POS[canon], "proj_pts": float(proj),
        "recent_ppg": float(recent),
        "season_ppg": float(recent if season is None else season),
        "last4_ppg": float(proj if last4 is None else last4),
        "played_games": games, "on_bye": False,
        "injury_status": None, "team": "KC", "opponent": "DEN",
    }


def _seed_upgrade(h, *, starter_id=102, target_pid=204):
    plan = {
        "id": 79, "scoring_period": 13,
        "waiver_upgrades": [{
            "kind": "waiver_upgrade", "slot": "RB", "slot_id": 2,
            "reason": "upgrade", "starter_id": starter_id,
            "starter_name": "Player rb1", "starter_score": 14.0,
            "targets": [{
                "player_id": target_pid,
                "canon_id": CANON[str(target_pid)],
                "name": f"Player {CANON[str(target_pid)]}",
                "pos": "RB", "score": 16.0,
                "availability": "free_agent", "waiver_clear": None}],
        }],
    }
    created = cascade_mod.seed_cascades_from_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, plan)
    assert len(created) == 1
    return created[0]


def _place_upgrade(h, cascade):
    transport = FakeTransport(
        make_payload(), pool_payload({204: "FREEAGENT"}))
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    return out, transport


def _gate_attempt(h, cascade):
    row = h["cascades"].get(cascade["id"])
    return [a for a in row["attempts"]
            if a.get("outcome") == "not_an_upgrade"]


def test_upgrade_blocked_when_drop_leads_projection_and_form(
        harness, monkeypatch):
    # The Perine shape: the rostered starter projects for more AND
    # has scored more over the last 3 than the pickup. The pickup
    # still clears the blended bar -- one spike week inside his
    # last 4 (last4 30) lifts the blend to ~16.8 against the 14.7
    # bar -- and his served value (481) dwarfs the starter's (100).
    # Neither saves the swap: the player producing is not dropped
    # for a spike and a price tag.
    harness["bundles"] = {
        **make_bundles(),
        "rb1": _legs_bundle("rb1", 14, 15),
        "frb1": _legs_bundle("frb1", 13, 12, last4=30, season=10),
    }
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=100.0),
        _value_row("frb1", "RB", redraft_value_1qb=481.0),
    ])
    cascade = _seed_upgrade(harness)
    out, transport = _place_upgrade(harness, cascade)
    assert out["outcome"] == "exhausted"
    assert transport.posts == []
    attempts = _gate_attempt(harness, cascade)
    assert len(attempts) == 1
    assert "projects for 14.0" in attempts[0]["detail"]


def test_upgrade_blocked_when_drop_is_on_a_hot_run(
        harness, monkeypatch):
    # The Tucker shape: the starter is on a multi-week hot run
    # (16.0 PPG over his last 3). The pickup projects for more
    # this week (17 vs 14) and is worth more (300 vs 200), and his
    # blended score clears the bar (~16.3 vs ~15.3) -- but his
    # recent form (11.0) trails the run, so he is not the better
    # player right now and the swap does not fire.
    harness["bundles"] = {
        **make_bundles(),
        "rb1": _legs_bundle("rb1", 14, 16, season=13),
        "frb1": _legs_bundle("frb1", 17, 11, season=14),
    }
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=200.0),
        _value_row("frb1", "RB", redraft_value_1qb=300.0),
    ])
    cascade = _seed_upgrade(harness)
    out, transport = _place_upgrade(harness, cascade)
    assert out["outcome"] == "exhausted"
    assert transport.posts == []
    attempts = _gate_attempt(harness, cascade)
    assert len(attempts) == 1
    assert "outscored" in attempts[0]["detail"]
    assert "16.0 vs 11.0" in attempts[0]["detail"]


def test_clear_upgrade_still_fires(harness, monkeypatch):
    # The pickup leads on every leg -- projection (16 vs 11),
    # recent form (15 vs 10), and value (350 against the starter's
    # keep-worth of 300 split across the two bench RBs, 100) -- and
    # clears the bar. The swap executes exactly as before.
    harness["bundles"] = {
        **make_bundles(),
        "rb1": _legs_bundle("rb1", 11, 10),
        "frb1": _legs_bundle("frb1", 16, 15),
    }
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=300.0),
        _value_row("frb1", "RB", redraft_value_1qb=350.0),
    ])
    cascade = _seed_upgrade(harness)
    out, transport = _place_upgrade(harness, cascade)
    assert out["outcome"] == "filled"
    assert transport.posts[0]["items"] == [
        {"playerId": 102, "type": "DROP", "fromTeamId": 2}]
    assert transport.posts[1]["items"] == [
        {"playerId": 204, "type": "ADD", "toTeamId": 2}]
    roster_ids = {e["playerId"] for e in transport.payload["teams"][0]
                  ["roster"]["entries"]}
    assert 204 in roster_ids and 102 not in roster_ids


def test_one_week_spike_does_not_make_an_upgrade(
        harness, monkeypatch):
    # The pickup's last 3 games are 3, 4 and a 32-point spike:
    # his recent mark (13.0) still trails the steady starter's
    # 13.5, because one game is one game of three. His projection
    # chased the spike (16 vs 13) and his value is higher, and the
    # blend clears the bar (~16.0 vs ~13.7) -- the recent-form leg
    # is what refuses to call the spike an upgrade.
    harness["bundles"] = {
        **make_bundles(),
        "rb1": _legs_bundle("rb1", 13, 13.5, season=13),
        "frb1": _legs_bundle("frb1", 16, 13.0, last4=12, season=8),
    }
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=150.0),
        _value_row("frb1", "RB", redraft_value_1qb=400.0),
    ])
    cascade = _seed_upgrade(harness)
    out, transport = _place_upgrade(harness, cascade)
    assert out["outcome"] == "exhausted"
    assert transport.posts == []
    attempts = _gate_attempt(harness, cascade)
    assert len(attempts) == 1
    assert "13.5 vs 13.0" in attempts[0]["detail"]


def test_upgrade_blocked_when_pickup_is_worth_less_than_the_drop(
        harness, monkeypatch):
    # The value leg on its own: the pickup wins the week (proj 16
    # vs 11, form 15 vs 10) but he is a rental -- worth 120 against
    # the starter's keep-worth of 900 split across the two bench
    # RBs (300). Winning one week does not justify churning the
    # roster's most valuable bench-adjacent asset.
    harness["bundles"] = {
        **make_bundles(),
        "rb1": _legs_bundle("rb1", 11, 10),
        "frb1": _legs_bundle("frb1", 16, 15),
    }
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=900.0),
        _value_row("frb1", "RB", redraft_value_1qb=120.0),
    ])
    cascade = _seed_upgrade(harness)
    out, transport = _place_upgrade(harness, cascade)
    assert out["outcome"] == "exhausted"
    assert transport.posts == []
    attempts = _gate_attempt(harness, cascade)
    assert len(attempts) == 1
    assert "keep-worth of 300" in attempts[0]["detail"]


def test_upgrade_blocked_when_value_is_priced_on_one_side_only(
        harness, monkeypatch):
    # The starter is priced (100) and the pickup has no served
    # value at all. An unpriced player never reads as worthless,
    # so the value leg cannot be verified and the swap is held --
    # even though the pickup wins both on-field legs.
    harness["bundles"] = {
        **make_bundles(),
        "rb1": _legs_bundle("rb1", 11, 10),
        "frb1": _legs_bundle("frb1", 16, 15),
    }
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=100.0),
        # no frb1 row: no served value
    ])
    cascade = _seed_upgrade(harness)
    out, transport = _place_upgrade(harness, cascade)
    assert out["outcome"] == "exhausted"
    assert transport.posts == []
    attempts = _gate_attempt(harness, cascade)
    assert len(attempts) == 1
    assert "cannot both be priced" in attempts[0]["detail"]


def test_upgrade_blocked_when_recent_scoring_is_missing(
        harness, monkeypatch):
    # The pickup has no played games: there is no recent form to
    # compare, so the swap cannot be verified and does not fire,
    # even with the higher projection and value.
    harness["bundles"] = {
        **make_bundles(),
        "rb1": _legs_bundle("rb1", 11, 10),
        "frb1": _legs_bundle("frb1", 16, 0.0, games=0),
    }
    _patch_values(monkeypatch, [
        _value_row("rb1", "RB", redraft_value_1qb=100.0),
        _value_row("frb1", "RB", redraft_value_1qb=481.0),
    ])
    cascade = _seed_upgrade(harness)
    out, transport = _place_upgrade(harness, cascade)
    assert out["outcome"] == "exhausted"
    assert transport.posts == []
    attempts = _gate_attempt(harness, cascade)
    assert len(attempts) == 1
    assert "recent scoring is missing" in attempts[0]["detail"]


def test_gap_fill_is_not_gated_by_the_upgrade_comparison(harness):
    # A coverage gap is not a swap: the TE slot is empty, so the
    # fill executes even though the target's recent form (2.0)
    # trails the drop's (rb4, 5.0). The gate only ever runs on
    # upgrade cascades; the gap's drop is still chosen by
    # keep-worth / the fallback order, exactly as before.
    harness["bundles"] = {
        **make_bundles(),
        "fte1": _legs_bundle("fte1", 11, 2.0),
    }
    cascade = seed(harness, targets=TARGETS[:1])
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, cascade["id"],
        transport=transport, now=TUE_EVENING)
    assert out["outcome"] == "filled"
    assert transport.posts[0]["items"] == [
        {"playerId": 113, "type": "DROP", "fromTeamId": 2}]
    assert transport.posts[1]["items"] == [
        {"playerId": 201, "type": "ADD", "toTeamId": 2}]
