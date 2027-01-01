"""Plan-builder tests: real diff logic over a fake ESPN transport.

Roster shapes mirror espn_api's mRoster parsing; start-score bundles are
crafted so each player's blended score equals his proj_pts (proj == recent
== season == last4 makes every factor neutral), which keeps the expected
optimal lineup computable by hand. The score engine itself is the real
utils.start_sit_score.compute_start_score.
"""
import copy

import pytest

# The plan builder's dependency chain (espn_api, start-score bundles)
# pulls pandas; the pure-Python lint shard does not install it. This
# guard also auto-marks the module integration (tests/conftest.py), so
# it runs in the full-stack CI job.
pytest.importorskip("pandas")

from dashboard_services import autopilot_plan as plan_mod
from dashboard_services import autopilot_store as store

SWID = "{11111111-2222-3333-4444-555555555555}"
ACCOUNT = 42
LEAGUE = "887776065"
SEASON = 2026

# espn pid -> (canon pid, position)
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
# espn pid -> slot
BASE_SLOTS = {
    101: 0, 102: 2, 103: 2, 104: 4, 105: 4, 106: 6, 107: 23, 108: 17,
    -16007: 16, 110: 20, 111: 20, 112: 20, 113: 20, 114: 20, 115: 20,
    116: 21,
}
SLOT_COUNTS = {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "17": 1, "16": 1,
               "20": 6, "21": 1}


def make_payload(slots=None, *, locked=(), injuries=None):
    slots = dict(BASE_SLOTS if slots is None else slots)
    injuries = injuries or {}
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
                    "eligibleSlots": ELIGIBLE[pos],
                    "defaultPositionId": POS_ID[pos],
                    "injuryStatus": injuries.get(pid, "ACTIVE"),
                    "proTeamId": 1,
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


def make_bundles(scores=None, *, statuses=None, practices=None):
    scores = dict(SCORES if scores is None else scores)
    statuses = statuses or {}
    practices = practices or {}
    out = {}
    for canon, score in scores.items():
        out[canon] = {
            "pos": POS[canon], "proj_pts": float(score),
            "recent_ppg": float(score), "season_ppg": float(score),
            "last4_ppg": float(score), "played_games": 8,
            "on_bye": False, "injury_status": statuses.get(canon),
            "practice_participation": practices.get(canon),
            "team": "KC", "opponent": "DEN",
        }
    return out


class FakeTransport:
    def __init__(self, payload):
        self.payload = payload
        self.posts = []

    def get_league(self, season, league_id, params):
        return copy.deepcopy(self.payload)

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
    # No schedule locks unless a test installs a fixture slate: the
    # plan builder's slate source is the real nflverse file otherwise.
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


def build(h, payload):
    return plan_mod.build_plan(
        ACCOUNT, "espn", LEAGUE, SEASON, transport=FakeTransport(payload))


def test_diff_yields_expected_swap(harness):
    out = build(harness, make_payload())
    assert out["status"] == "planned"
    plan = out["plan"]
    assert plan["scoring_period"] == 13
    assert len(plan["swaps"]) == 1
    swap = plan["swaps"][0]
    assert [e["player_id"] for e in swap["in"]] == [110]   # rb3 in
    assert [e["player_id"] for e in swap["out"]] == [102]  # rb1 out
    assert swap["delta"] == pytest.approx(10.0)
    assert swap["in"][0]["score"] == pytest.approx(18.0)
    items = {(i["player_id"], i["from_slot"], i["to_slot"])
             for i in plan["lineup_items"]}
    assert items == {(110, 20, 2), (102, 2, 20)}
    # The plan was persisted and audited as planned.
    assert harness["saved_plans"] and harness["saved_plans"][0]["id"] == plan["id"]
    assert any(a[4] == "planned" for a, _k in [(x[0], x[1]) for x in harness["audit"]])


def test_locked_player_is_never_moved(harness):
    # rb2 locked AND weak: without the pin the optimizer would bench him
    # for rb3. He must not appear in any item.
    harness["bundles"] = make_bundles({**SCORES, "rb2": 3})
    out = build(harness, make_payload(locked=(103,)))
    plan = out["plan"]
    assert all(i["player_id"] != 103 for i in plan["lineup_items"])
    assert plan["snapshot"][103] == 2


def test_protected_starter_is_never_benched(harness):
    harness["settings"]["protected_player_ids"] = [102]  # weak RB starter
    out = build(harness, make_payload())
    plan = out["plan"]
    assert all(i["player_id"] != 102 for i in plan["lineup_items"])
    # The improvement still happens through the other RB slot.
    assert any(i["player_id"] == 110 for i in plan["lineup_items"])


def test_problem_slots_only_keeps_only_the_fix(harness):
    harness["settings"]["problem_slots_only"] = True
    harness["bundles"] = make_bundles(statuses={"wr2": "Out"})
    out = build(harness, make_payload(injuries={105: "OUT"}))
    plan = out["plan"]
    # Only the injured-WR fix survives; the +10 RB upgrade is dropped.
    assert len(plan["swaps"]) == 1
    swap = plan["swaps"][0]
    assert [e["player_id"] for e in swap["in"]] == [115]
    assert [e["player_id"] for e in swap["out"]] == [105]
    assert any(i["kind"] == "injury" for i in plan["issues"])


def test_problem_slots_off_keeps_both_upgrades(harness):
    harness["bundles"] = make_bundles(statuses={"wr2": "Out"})
    out = build(harness, make_payload(injuries={105: "OUT"}))
    assert len(out["plan"]["swaps"]) == 2


def test_mode_off_plans_nothing(harness):
    harness["settings"]["mode"] = "off"

    class Exploding:
        def get_league(self, *a):
            raise AssertionError("transport must not be touched when off")

    out = plan_mod.build_plan(ACCOUNT, "espn", LEAGUE, SEASON,
                              transport=Exploding())
    assert out["status"] == "off"
    assert harness["saved_plans"] == []


def test_already_optimal_is_no_moves(harness):
    harness["bundles"] = make_bundles({**SCORES, "rb3": 4, "wr5": 4, "qb2": 4})
    out = build(harness, make_payload())
    assert out["status"] == "no_moves"
    assert out["plan"]["swaps"] == []


# ── No minimum-gain guardrail (Kaedon, 2026-12-23) ──────────────────
# Autopilot executes the optimal lineup exactly: any positive
# start-score gain is planned, however small. The Revenge-shaped case
# is the +0.8 one: a bench RB scoring 8.8 over a starting RB at 8.0.

@pytest.mark.parametrize("gain", [0.8, 0.6, 0.1])
def test_small_positive_gain_preference_swap_is_planned(harness, gain):
    harness["bundles"] = make_bundles({**SCORES, "rb3": 8 + gain})
    out = build(harness, make_payload())
    assert out["status"] == "planned"
    plan = out["plan"]
    assert len(plan["swaps"]) == 1
    swap = plan["swaps"][0]
    assert [e["player_id"] for e in swap["in"]] == [110]   # rb3 in
    assert [e["player_id"] for e in swap["out"]] == [102]  # rb1 out
    assert swap["delta"] == pytest.approx(gain, abs=0.05)
    items = {(i["player_id"], i["from_slot"], i["to_slot"])
             for i in plan["lineup_items"]}
    assert items == {(110, 20, 2), (102, 2, 20)}


def test_zero_gain_preference_swap_is_not_planned(harness):
    # rb3 exactly ties the weakest starting RB: a 0.0 gain is churn,
    # not a recommended move, and stays out of the plan.
    harness["bundles"] = make_bundles({**SCORES, "rb3": 8})
    out = build(harness, make_payload())
    assert out["status"] == "no_moves"
    assert out["plan"]["swaps"] == []
    assert out["plan"]["lineup_items"] == []


def test_small_gain_swap_still_blocked_for_protected_starter(harness):
    harness["settings"]["protected_player_ids"] = [102]  # weak RB starter
    harness["bundles"] = make_bundles({**SCORES, "rb3": 8.8})
    out = build(harness, make_payload())
    plan = out["plan"]
    assert all(i["player_id"] != 102 for i in plan["lineup_items"])
    assert plan["swaps"] == []


def test_small_gain_swap_still_blocked_for_locked_starter(harness):
    harness["bundles"] = make_bundles({**SCORES, "rb3": 8.8})
    out = build(harness, make_payload(locked=(102,)))
    plan = out["plan"]
    assert all(i["player_id"] != 102 for i in plan["lineup_items"])
    assert plan["swaps"] == []


# ── Stale Out cross-check (Dec 30, 2026 Brown benching) ─────────────
# The bundle lags the player: Chase Brown's bundle still said Out a
# day after he cleared with full practices, and the 0.0 that tag
# produced benched him behind a 7.0 starter. The planner now judges
# an Out tag stale when the same bundle shows a full practice, and
# scores him as available. A genuinely out player (no full practice)
# stays benched even when a stale positive projection rides along.

def test_stale_out_starter_with_full_practice_is_not_benched(harness):
    # Brown shape: rb2 starts at 12.7 with a stale Out tag and a full
    # practice in his bundle; rb1 starts weak (7.0), rb3 (10.0) waits.
    harness["bundles"] = make_bundles(
        {**SCORES, "rb1": 7, "rb2": 12.7, "rb3": 10},
        statuses={"rb2": "Out"}, practices={"rb2": "Full"})
    out = build(harness, make_payload())
    plan = out["plan"]
    # rb2 is never moved: the only swap is rb3 in for the weak rb1.
    assert all(i["player_id"] != 103 for i in plan["lineup_items"])
    assert len(plan["swaps"]) == 1
    swap = plan["swaps"][0]
    assert [e["player_id"] for e in swap["in"]] == [110]   # rb3 in
    assert [e["player_id"] for e in swap["out"]] == [102]  # rb1 out
    # And the plan does not report him as an injury problem either.
    assert "rb2" not in {i.get("pid") for i in plan["issues"]}


def test_out_starter_without_full_practice_is_still_benched(harness):
    # Same stale-looking line (12.7 projection) but he did not
    # practice: genuinely out, the projection does not resurrect him.
    harness["bundles"] = make_bundles(
        {**SCORES, "rb1": 7, "rb2": 12.7, "rb3": 10},
        statuses={"rb2": "Out"},
        practices={"rb2": "Did Not Participate"})
    out = build(harness, make_payload())
    plan = out["plan"]
    items = {(i["player_id"], i["from_slot"], i["to_slot"])
             for i in plan["lineup_items"]}
    assert (103, 2, 20) in items  # rb2 benched
    assert "rb2" in {i.get("pid") for i in plan["issues"]}


def _score_one(harness, canon="rb2", *, status=None, practice=None,
               live_status=None, proj=12.7):
    harness["bundles"] = make_bundles(
        {canon: proj}, statuses={canon: status},
        practices={canon: practice})
    return plan_mod._player_score(canon, harness["bundles"], SEASON,
                                  live_status)


def test_score_stale_out_full_practice_scores_as_available(harness):
    scored = _score_one(harness, status="Out", practice="Full")
    assert scored["excluded"] is False
    assert scored["stale_status"] is True
    assert scored["score"] == pytest.approx(12.7)


def test_score_stale_out_from_live_status_also_cross_checked(harness):
    # The Out tag arriving via the live (ESPN) status is cross-checked
    # against the bundle's practice signal the same way.
    scored = _score_one(harness, status=None, practice="Full",
                        live_status="Out")
    assert scored["excluded"] is False
    assert scored["stale_status"] is True


@pytest.mark.parametrize("status,practice", [
    ("Out", "Did Not Participate"),  # genuinely out, stale projection
    ("Out", None),                   # no practice signal at all
    ("Out", "Limited"),              # a limited practice is not cleared
    ("IR", "Full"),                  # roster designations never override
    ("PUP", "Full"),
    ("NFI", "Full"),
])
def test_score_excluded_statuses_stay_excluded(harness, status, practice):
    scored = _score_one(harness, status=status, practice=practice)
    assert scored["excluded"] is True
    assert scored["stale_status"] is False
    assert scored["score"] == 0.0


@pytest.mark.parametrize("practice", ["Limited", "Full", None])
def test_score_questionable_behavior_unchanged(harness, practice):
    scored = _score_one(harness, status="Questionable", practice=practice)
    assert scored["excluded"] is False
    assert scored["stale_status"] is False
    assert scored["score"] == pytest.approx(12.7)
