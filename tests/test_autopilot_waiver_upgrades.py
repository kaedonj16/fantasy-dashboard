"""Autopilot full waivers (2026-12-24): general upgrades, wider gaps,
same-pass execution, PK-labeled kickers, waivers-off surfacing.

Kaedon's order: Autopilot should do everything it technically can.
Before this build the waiver cascade only filled slots that ended
empty / bye / no-game; a rostered, active kicker having a bad year
was never replaced, an Out starter with no bench cover named no
gap, the cascade only ran on evening passes, and kickers stored
as "PK" in the player index could never get a bundle score.

Fixtures mirror test_autopilot_cascade.py: bundles are crafted so a
player's blended score equals his proj_pts, and the fake transport
applies waiver-family posts to a mutable payload, so
verify-by-re-read sees real post-write state.
"""
import copy
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("pandas")

from dashboard_services import autopilot_cascade as cascade_mod
from dashboard_services import autopilot_notify as notify_mod
from dashboard_services import autopilot_plan as plan_mod
from dashboard_services import autopilot_preview
from dashboard_services import autopilot_schedule as sched_mod
from dashboard_services import autopilot_store as store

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
    "208": "fk1", "211": "fd1", "201": "fte1",
}
POS = {
    "q1": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB", "rb4": "RB",
    "wr1": "WR", "wr2": "WR", "wr3": "WR", "wr4": "WR", "wr5": "WR",
    "wr6": "WR", "te1": "TE", "te2": "TE", "k1": "K", "KC": "DEF",
    "qb2": "QB", "fk1": "K", "fd1": "DEF", "fte1": "TE",
}
POS_ID = {"QB": 1, "RB": 2, "WR": 3, "TE": 4, "K": 5, "DEF": 16}
ELIGIBLE = {
    "QB": [0, 20], "RB": [2, 23, 20, 21], "WR": [4, 23, 20, 21],
    "TE": [6, 23, 20, 21], "K": [17, 20], "DEF": [16, 20],
}
SCORES = {
    "q1": 20, "rb1": 15, "rb2": 14, "wr1": 14, "wr2": 13, "te1": 10,
    "wr3": 12, "k1": 8, "KC": 7, "rb3": 11, "wr4": 9, "qb2": 10,
    "rb4": 5, "te2": 6, "wr5": 11, "wr6": 4,
    "fk1": 12, "fd1": 12, "fte1": 11,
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


def make_bundles(scores=None, *, statuses=None, pos_override=None):
    scores = dict(SCORES if scores is None else scores)
    statuses = statuses or {}
    pos_override = pos_override or {}
    return {
        canon: {
            "pos": pos_override.get(canon, POS[canon]),
            "proj_pts": float(score),
            "recent_ppg": float(score), "season_ppg": float(score),
            "last4_ppg": float(score), "played_games": 8,
            "on_bye": False, "injury_status": statuses.get(canon),
            "team": "KC", "opponent": "DEN",
        }
        for canon, score in scores.items()
    }


def entry_for(pid, slot, *, locked=False, injury="ACTIVE"):
    canon = CANON[str(pid)]
    return {
        "playerId": pid, "lineupSlotId": slot, "lineupLocked": locked,
        "playerPoolEntry": {
            "id": pid, "lineupSlotId": slot, "lineupLocked": locked,
            "player": {
                "id": pid, "fullName": f"Player {canon}",
                "eligibleSlots": ELIGIBLE[POS[canon]],
                "defaultPositionId": POS_ID[POS[canon]],
                "injuryStatus": injury, "proTeamId": 1,
            },
        },
    }


def make_payload(slots=None, *, locked=(), injuries=None):
    slots = dict(BASE_SLOTS if slots is None else slots)
    injuries = injuries or {}
    return {
        "id": int(LEAGUE),
        "scoringPeriodId": 13,
        "teams": [{
            "id": 2, "name": "Cook and Ball Torture", "owners": [SWID],
            "transactionCounter": {
                "acquisitionBudgetSpent": 0, "acquisitions": 3},
            "waiverRank": 6,
            "roster": {"entries": [
                entry_for(p, s, locked=p in locked,
                          injury=injuries.get(p, "ACTIVE"))
                for p, s in slots.items()]},
        }],
        "settings": {
            "scoringSettings": {"scoringItems": []},
            "rosterSettings": {"lineupSlotCounts": SLOT_COUNTS},
            "acquisitionSettings": dict(ACQ_PRIORITY),
        },
    }


def pool_payload(pids=(208,), status="FREEAGENT"):
    players = []
    for pid in pids:
        canon = CANON[str(pid)]
        entry = {
            "id": pid, "status": status, "onTeamId": 0,
            "player": {
                "id": pid, "fullName": f"Player {canon}",
                "defaultPositionId": POS_ID[POS[canon]],
                "eligibleSlots": ELIGIBLE[POS[canon]],
                "injuryStatus": "ACTIVE", "proTeamId": 1,
            },
        }
        if status == "WAIVERS":
            entry["waiverProcessDate"] = 1796500000000
        players.append(entry)
    return {"players": players}


class FakeTransport:
    """Applies waiver posts to the payload + pending list."""

    def __init__(self, payload, pool=None):
        self.payload = payload
        self.pool = pool if pool is not None else pool_payload()
        self.pending = []
        self.posts = []
        self._claim_seq = 0

    def get_league(self, season, league_id, params):
        out = copy.deepcopy(self.payload)
        out["pendingTransactions"] = copy.deepcopy(self.pending)
        return out

    def get_free_agents(self, season, league_id, filter_obj):
        return copy.deepcopy(self.pool)

    def _entries(self):
        return self.payload["teams"][0]["roster"]["entries"]

    def _add(self, pid):
        self._entries().append(entry_for(pid, 20))

    def _drop(self, pid):
        entries = self._entries()
        entries[:] = [e for e in entries if e["playerId"] != pid]

    def post_transaction(self, season, league_id, payload):
        self.posts.append(copy.deepcopy(payload))
        tx_type = payload["type"]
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
        "saved_plans": [],
        "bundles": make_bundles(),
        "cascades": FakeCascadeStore(),
    }
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda account_id, league_id, season: {
            "espn_s2": "s2", "swid": SWID})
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
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.schedule_locked_teams",
        lambda *a, **k: set())
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.kickoffs_by_team",
        lambda *a, **k: {})
    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.slate_is_complete",
        lambda *a, **k: False)
    # The stale-week seed guard reads week_kickoffs: anchor the
    # week's kickoff in the future (same pattern as
    # test_autopilot_cascade._patch_slate) so seeding is not
    # blocked as a stale week.
    from datetime import timedelta

    monkeypatch.setattr(
        "dashboard_services.autopilot_schedule.week_kickoffs",
        lambda *a, **k: [datetime.now(timezone.utc)
                          + timedelta(days=2)])
    monkeypatch.setattr(autopilot_preview, "autopilot_access",
                        lambda *a: True)
    monkeypatch.setattr(store, "get_settings",
                        lambda *a: dict(h["settings"]))
    monkeypatch.setattr(store, "get_kill_switch", lambda *a: h["kill"])
    monkeypatch.setattr(store, "set_paused", lambda *a: None)
    monkeypatch.setattr(store, "set_plan_status", lambda *a: None)
    monkeypatch.setattr(store, "get_plan", lambda plan_id: None)
    monkeypatch.setattr(store, "get_open_plan",
                        lambda *a: h["saved_plans"][-1]
                        if h["saved_plans"] else None)

    def fake_save_plan(account_id, platform, league_id, season, plan):
        saved = dict(plan, id=100 + len(h["saved_plans"]), status="open")
        h["saved_plans"].append(saved)
        return saved

    monkeypatch.setattr(store, "save_plan", fake_save_plan)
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
    monkeypatch.setattr(notify_mod, "notify_execution", lambda *a, **k: {})
    monkeypatch.setattr(
        notify_mod, "notify_plan_waiting", lambda *a, **k: {})
    return h


MORNING = datetime(2026, 12, 1, 11, 0, tzinfo=ET).astimezone(timezone.utc)


def build(h, payload, pool=None):
    return plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON,
        transport=FakeTransport(payload, pool))


def upgrades_for(plan, slot):
    return [u for u in plan.get("waiver_upgrades") or []
            if u["slot"] == slot]


# ── (a) General upgrades: the active-kicker case ─────────────────────

def test_plan_names_k_upgrade_over_active_rostered_kicker(harness):
    out = build(harness, make_payload())
    plan = out["plan"]
    assert plan["coverage_gaps"] == []
    ups = upgrades_for(plan, "K")
    assert len(ups) == 1
    up = ups[0]
    assert up["reason"] == "upgrade"
    assert up["starter_id"] == 108
    assert up["starter_score"] == pytest.approx(8.0)
    assert [t["canon_id"] for t in up["targets"]] == ["fk1"]
    assert up["targets"][0]["score"] == pytest.approx(12.0)


def test_active_kicker_replaced_same_pass_in_auto(harness):
    # The full chain on a normal run (here: a late-morning Run now,
    # not an evening pass): plan -> seed -> instant FA add, dropping
    # the displaced starter, all in one pass.
    transport = FakeTransport(make_payload())
    out = sched_mod.run_league_pass(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport)
    assert out["outcome"] == "no_moves"
    assert out["cascade"]["seeded"] >= 1
    assert out["cascade"]["filled"] >= 1
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    k_rows = [r for r in rows if r["gap_slot"] == "K"]
    assert len(k_rows) == 1
    assert k_rows[0]["gap_reason"] == "upgrade"
    assert k_rows[0]["status"] == "filled"
    # Drop of the old kicker (108) first, then the FA add of fk1.
    assert [p["type"] for p in transport.posts] == ["ROSTER", "FREEAGENT"]
    assert transport.posts[0]["items"] == [
        {"playerId": 108, "type": "DROP", "fromTeamId": 2}]
    assert transport.posts[1]["items"] == [
        {"playerId": 208, "type": "ADD", "toTeamId": 2}]
    roster_ids = {e["playerId"] for e in transport.payload["teams"][0]
                  ["roster"]["entries"]}
    assert 208 in roster_ids and 108 not in roster_ids


def test_kicker_under_the_bar_is_not_replaced(harness):
    # fk1 at 8.3 vs the starter's 8.0: 8.3 < 1.05 x 8.0 = 8.4, so
    # no upgrade is even proposed (no churn on coin flips).
    harness["bundles"] = make_bundles({**SCORES, "fk1": 8.3})
    out = build(harness, make_payload())
    assert upgrades_for(out["plan"], "K") == []


def test_protected_kicker_is_never_upgraded(harness):
    harness["settings"]["protected_player_ids"] = [108]
    out = build(harness, make_payload())
    assert upgrades_for(out["plan"], "K") == []


def test_locked_kicker_is_never_upgraded(harness):
    out = build(harness, make_payload(locked=(108,)))
    assert upgrades_for(out["plan"], "K") == []


def test_upgrade_placement_never_drops_protected_starter(harness):
    # Placement-time re-check: even with a hand-seeded upgrade
    # cascade, a protected starter is not the drop; the lowest
    # bench player is the fallback drop instead.
    harness["settings"]["protected_player_ids"] = [108]
    plan = {
        "id": 77, "scoring_period": 13,
        "waiver_upgrades": [{
            "kind": "waiver_upgrade", "slot": "K", "slot_id": 17,
            "reason": "upgrade", "starter_id": 108,
            "starter_name": "Player k1", "starter_score": 8.0,
            "targets": [{
                "player_id": 208, "canon_id": "fk1", "name": "Player fk1",
                "pos": "K", "score": 12.0, "availability": "free_agent",
                "waiver_clear": None}],
        }],
    }
    created = cascade_mod.seed_cascades_from_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, plan)
    assert len(created) == 1
    transport = FakeTransport(make_payload())
    out = cascade_mod.place_current_target(
        ACCOUNT, "espn", LEAGUE, SEASON, created[0]["id"],
        transport=transport, now=MORNING)
    assert out["outcome"] == "filled"
    dropped = transport.posts[0]["items"][0]["playerId"]
    assert dropped != 108
    assert dropped == 113  # rb4, the lowest-value bench player


def test_def_upgrade_named_too(harness):
    out = build(harness, make_payload(), pool=pool_payload((211,)))
    ups = upgrades_for(out["plan"], "DEF")
    assert len(ups) == 1
    assert ups[0]["targets"][0]["canon_id"] == "fd1"


# ── (b) Out starter with no bench cover ──────────────────────────────

def test_out_starter_without_bench_cover_gaps_and_fills_same_pass(
        harness):
    # te1 is Out, and there is no second rostered TE (te2 removed):
    # the slot is a fillable gap even though it is not empty, not a
    # bye, and not a no-game.
    slots = {p: s for p, s in BASE_SLOTS.items() if p != 114}
    harness["bundles"] = make_bundles(statuses={"te1": "Out"})
    pool = {"players": [{
        "id": 201, "status": "FREEAGENT", "onTeamId": 0,
        "player": {
            "id": 201, "fullName": "Player fte1",
            "defaultPositionId": 4, "eligibleSlots": [6, 23, 20],
            "injuryStatus": "ACTIVE", "proTeamId": 1,
        },
    }]}
    transport = FakeTransport(
        make_payload(slots, injuries={106: "OUT"}), pool)
    built = plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport)
    plan = built["plan"]
    gaps = [g for g in plan["coverage_gaps"] if g["slot"] == "TE"]
    assert len(gaps) == 1
    assert gaps[0]["reason"] == "out"
    assert gaps[0]["starter_id"] == 106
    assert gaps[0]["targets"][0]["player_id"] == 201
    # Same pass, morning: seeded and filled, no evening wait.
    step = cascade_mod.run_league_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport,
        now=MORNING, plan=plan)
    assert step["seeded"] >= 1
    assert step["filled"] >= 1
    rows = harness["cascades"].list(ACCOUNT, "espn", LEAGUE, SEASON)
    te_rows = [r for r in rows if r["gap_slot"] == "TE"]
    assert te_rows[0]["status"] == "filled"
    roster_ids = {e["playerId"] for e in transport.payload["teams"][0]
                  ["roster"]["entries"]}
    assert 201 in roster_ids


def test_protected_out_starter_names_no_gap(harness):
    harness["settings"]["protected_player_ids"] = [106]
    slots = {p: s for p, s in BASE_SLOTS.items() if p != 114}
    harness["bundles"] = make_bundles(statuses={"te1": "Out"})
    out = build(harness, make_payload(slots, injuries={106: "OUT"}))
    assert [g for g in out["plan"]["coverage_gaps"]
            if g["slot"] == "TE"] == []


# ── (c) On-run cascade step is not evening-gated ─────────────────────

def test_run_league_cascade_fills_in_the_morning(harness):
    plan = {
        "id": 77, "scoring_period": 13,
        "coverage_gaps": [{
            "kind": "coverage_gap", "slot": "K", "slot_id": 17,
            "reason": "empty", "starter_id": None, "starter_name": None,
            "targets": [{
                "player_id": 208, "canon_id": "fk1", "name": "Player fk1",
                "pos": "K", "score": 12.0, "availability": "free_agent",
                "waiver_clear": None}],
        }],
    }
    transport = FakeTransport(make_payload())
    step = cascade_mod.run_league_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport,
        now=MORNING, plan=plan)
    assert step["outcome"] == "ran"
    assert step["seeded"] == 1
    assert step["filled"] == 1


# ── (d) PK-labeled kicker bundles score ─────────────────────────────

def test_pk_labeled_bundle_scores_as_k(harness):
    scored = plan_mod._player_score(
        "fk1", harness["bundles"], SEASON, "")
    assert scored is not None and scored["pos"] == "K"
    pk_bundles = {"fk1": dict(harness["bundles"]["fk1"], pos="PK")}
    scored = plan_mod._player_score("fk1", pk_bundles, SEASON, "")
    assert scored is not None
    assert scored["pos"] == "K"
    assert scored["score"] == pytest.approx(12.0)


def test_pk_labeled_fa_kicker_becomes_an_upgrade_target(harness):
    # Real shape: the bundle built from the player index carries
    # pos "PK" for the free-agent kicker. He must still be scored
    # and named as the K upgrade target.
    harness["bundles"] = make_bundles(pos_override={"fk1": "PK"})
    out = build(harness, make_payload())
    ups = upgrades_for(out["plan"], "K")
    assert len(ups) == 1
    assert ups[0]["targets"][0]["canon_id"] == "fk1"
    assert ups[0]["targets"][0]["pos"] == "K"


def test_bundle_pos_normalization():
    from data_building.start_score_bundle import _bundle_pos

    assert _bundle_pos({"pos": "PK"}) == "K"
    assert _bundle_pos({"pos": "DST"}) == "DEF"
    assert _bundle_pos({"position": "pk"}) == "K"
    assert _bundle_pos({"pos": "WR"}) == "WR"


# ── (5) Waivers off in Auto is flagged, never silent ────────────────

def test_waivers_off_auto_league_flags_needs_attention(harness):
    harness["settings"]["waivers_enabled"] = False
    transport = FakeTransport(make_payload())
    step = cascade_mod.run_league_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=transport,
        now=MORNING, plan={"id": 1, "scoring_period": 13,
                           "coverage_gaps": []})
    assert step["outcome"] == "gated_waivers_off"
    assert step.get("waivers_off") is True
    assert step.get("needs_attention") is True
    assert transport.posts == []
    details = " ".join(
        str(k.get("detail") or "") for _a, k in harness["audit"])
    assert "waivers are off" in details.lower()
    assert "Needs attention" in details


def test_waivers_off_approve_league_stays_quiet(harness):
    harness["settings"]["mode"] = "approve"
    harness["settings"]["waivers_enabled"] = False
    step = cascade_mod.run_league_cascade(
        ACCOUNT, "espn", LEAGUE, SEASON,
        transport=FakeTransport(make_payload()), now=MORNING,
        plan={"id": 1, "scoring_period": 13, "coverage_gaps": []})
    assert step["outcome"] == "gated_waivers_off"
    assert "waivers_off" not in step

