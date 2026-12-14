"""Missed-run watchdog: closed-window computation against real slate
shapes, miss detection, dedup, mode gating, and fail-quiet paths.

The incident these tests pin: on Sunday 2026-11-29 (Thanksgiving
week) The Gridiron ran at 11:31 AM ET while Josh Allen's Twitter,
also on Auto, never ran at all, and nobody was told.

Served-ness is the scheduler's own definition, exercised here through
the real autopilot_schedule._window_served against a faked
store.plan_exists_since: for Auto leagues only a plan that reached
execution (executed / partial / failed / already_applied) counts.
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("flask")
# The schedule/watchdog import chains pull pandas.
pytest.importorskip("pandas")

from dashboard_services import autopilot_notify as notify
from dashboard_services import autopilot_schedule as sched
from dashboard_services import autopilot_store as store
from dashboard_services import autopilot_watchdog as watchdog

ET = ZoneInfo("America/New_York")

ACCOUNT = 42
OTHER_ACCOUNT = 43
LEAGUE = "887776065"        # Josh Allen's Twitter (the missed league)
OTHER_LEAGUE = "2129982245"  # The Gridiron (ran fine)
SEASON = 2026


def _et(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=ET)


def _utc(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=timezone.utc)


def _row(week, gameday, gametime, away, home):
    return {
        "season": "2026", "game_type": "REG", "week": str(week),
        "gameday": gameday, "gametime": gametime,
        "away_team": away, "home_team": home,
    }


THANKSGIVING = [
    _row(12, "2026-11-25", "20:00", "GB", "LA"),
    _row(12, "2026-11-26", "13:00", "CHI", "DET"),
    _row(12, "2026-11-26", "16:30", "PHI", "DAL"),
    _row(12, "2026-11-26", "20:20", "KC", "BUF"),
    _row(12, "2026-11-27", "15:00", "DEN", "PIT"),
    _row(12, "2026-11-29", "13:00", "NO", "CIN"),
    _row(12, "2026-11-29", "13:00", "LV", "CLE"),
    _row(12, "2026-11-29", "13:00", "BAL", "HOU"),
    _row(12, "2026-11-29", "13:00", "NYG", "IND"),
    _row(12, "2026-11-29", "13:00", "NYJ", "MIA"),
    _row(12, "2026-11-29", "13:00", "ATL", "MIN"),
    _row(12, "2026-11-29", "16:05", "TEN", "JAX"),
    _row(12, "2026-11-29", "16:25", "WAS", "ARI"),
    _row(12, "2026-11-29", "16:25", "SEA", "SF"),
    _row(12, "2026-11-29", "20:20", "NE", "LAC"),
    _row(12, "2026-11-30", "20:15", "CAR", "TB"),
]

NORMAL_WEEK = [
    _row(14, "2026-12-10", "20:15", "MIN", "NE"),
    _row(14, "2026-12-13", "13:00", "TB", "BAL"),
    _row(14, "2026-12-13", "13:00", "NO", "CAR"),
    _row(14, "2026-12-13", "13:00", "ATL", "CLE"),
    _row(14, "2026-12-13", "13:00", "TEN", "DET"),
    _row(14, "2026-12-13", "13:00", "CHI", "MIA"),
    _row(14, "2026-12-13", "13:00", "DEN", "NYJ"),
    _row(14, "2026-12-13", "13:00", "IND", "PHI"),
    _row(14, "2026-12-13", "13:00", "HOU", "WAS"),
    _row(14, "2026-12-13", "16:05", "LAC", "LV"),
    _row(14, "2026-12-13", "16:25", "KC", "CIN"),
    _row(14, "2026-12-13", "16:25", "NYG", "SEA"),
    _row(14, "2026-12-13", "16:25", "LA", "SF"),
    _row(14, "2026-12-13", "20:20", "BUF", "GB"),
    _row(14, "2026-12-14", "20:15", "PIT", "JAX"),
]

# Thanksgiving window starts, in order (from the schedule suite).
TG_STARTS = [
    _et(2026, 11, 25, 19, 0), _et(2026, 11, 26, 12, 0),
    _et(2026, 11, 26, 19, 0), _et(2026, 11, 27, 14, 0),
    _et(2026, 11, 29, 11, 30),
]


# ── Closed-window computation ─────────────────────────────────────────

def test_closed_windows_thanksgiving_progression():
    # Thu 12:30 EST: only the Wednesday window has closed (kickoff
    # 20:00 Wed + grace); the noon window's 13:00 kickoff is ahead.
    wins = watchdog._closed_windows(_utc(2026, 11, 26, 17, 30), THANKSGIVING)
    assert [w["start"] for w in wins] == TG_STARTS[:1]
    # Sun 13:30 EST: every window of the week has closed.
    wins = watchdog._closed_windows(_utc(2026, 11, 29, 18, 30), THANKSGIVING)
    assert [w["start"] for w in wins] == TG_STARTS
    assert all(w["week"] == 12 for w in wins)


def test_closed_windows_respects_grace():
    # Sun 13:10 EST: the 13:00 kickoff passed 10 minutes ago, inside
    # the 20-minute grace; the Sunday window is not yet checkable.
    wins = watchdog._closed_windows(_utc(2026, 11, 29, 18, 10), THANKSGIVING)
    assert [w["start"] for w in wins] == TG_STARTS[:4]
    # Sun 13:21 EST: grace over, the window is closed.
    wins = watchdog._closed_windows(_utc(2026, 11, 29, 18, 21), THANKSGIVING)
    assert [w["start"] for w in wins] == TG_STARTS


def test_closed_windows_normal_week_and_label():
    wins = watchdog._closed_windows(_utc(2026, 12, 11, 1, 45), NORMAL_WEEK)
    assert [w["start"] for w in wins] == [_et(2026, 12, 10, 19, 0)]
    assert watchdog.window_label(wins[0]) == "Thursday 7:00 PM ET"
    sunday = [w for w in watchdog._closed_windows(
        _utc(2026, 11, 29, 18, 30), THANKSGIVING)
        if w["start"] == _et(2026, 11, 29, 11, 30)]
    assert watchdog.window_label(sunday[0]) == "Sunday 11:30 AM ET"


def test_closed_windows_lookback_drops_old_weeks():
    # Mid-January: Thanksgiving week is far outside the lookback.
    assert watchdog._closed_windows(_utc(2027, 1, 20, 0, 0), THANKSGIVING) == []


# ── The watchdog pass ─────────────────────────────────────────────────

@pytest.fixture
def dog(monkeypatch):
    """Watchdog wired to fakes: settings, plans, notices, notify."""
    state = {
        "settings": {},      # (account_id, league_id) -> settings dict
        "kill": {},          # account_id -> bool
        "plans": [],         # {league_id, period, created_at, status}
        "notices": set(),    # (league_id, period, window_start)
        "access": True,
        "candidates": [],
        "notify_calls": [],
        "claim_ok": True,
    }

    def cand(account_id, league_id, season=SEASON):
        state["candidates"].append({
            "account_id": account_id, "platform": "espn",
            "league_id": league_id, "season": season,
        })
        state["settings"][(account_id, league_id)] = {
            "mode": "auto", "paused": False,
            "notify_push": True, "notify_email": True,
        }

    state["add_league"] = cand
    monkeypatch.setattr(watchdog, "_auto_candidates",
                        lambda: list(state["candidates"]))
    monkeypatch.setattr(
        store, "get_settings",
        lambda account_id, platform, league_id, season: dict(
            state["settings"].get(
                (account_id, str(league_id)),
                {"mode": "off", "paused": False})))
    monkeypatch.setattr(
        store, "get_kill_switch",
        lambda account_id: bool(state["kill"].get(account_id)))
    monkeypatch.setattr(watchdog.autopilot_preview, "autopilot_access",
                        lambda *a: state["access"])

    def fake_exists(account_id, platform, league_id, season, period, since,
                    *, statuses=None):
        return any(
            p["league_id"] == str(league_id) and p["period"] == int(period)
            and p["created_at"] >= since
            and (statuses is None or p["status"] in statuses)
            for p in state["plans"])

    monkeypatch.setattr(store, "plan_exists_since", fake_exists)

    def fake_notice_exists(account_id, platform, league_id, season, period,
                           window_start):
        return (str(league_id), int(period), window_start) in state["notices"]

    def fake_claim(account_id, platform, league_id, season, period,
                   window_start):
        key = (str(league_id), int(period), window_start)
        if key in state["notices"] or not state["claim_ok"]:
            return False
        state["notices"].add(key)
        return True

    monkeypatch.setattr(store, "watchdog_notice_exists", fake_notice_exists)
    monkeypatch.setattr(store, "claim_watchdog_notice", fake_claim)
    monkeypatch.setattr(
        notify, "notify_missed_run",
        lambda account_id, platform, league_id, season, label, week=None:
            state["notify_calls"].append({
                "account_id": account_id, "league_id": str(league_id),
                "label": label, "week": week,
            }) or {"push": True, "email": True, "sent": True})
    return state


def _serve(state, league_id, starts, period=12, status="executed"):
    for start in starts:
        state["plans"].append({
            "league_id": league_id, "period": period,
            "created_at": start.replace(minute=start.minute + 1),
            "status": status,
        })


def test_incident_sunday_window_missed_for_one_league_only(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    dog["add_league"](ACCOUNT, OTHER_LEAGUE)
    # Both leagues served Wed-Fri; Sunday, only The Gridiron ran
    # (11:31 AM ET, exactly like the incident).
    _serve(dog, LEAGUE, TG_STARTS[:4])
    _serve(dog, OTHER_LEAGUE, TG_STARTS[:4])
    dog["plans"].append({
        "league_id": OTHER_LEAGUE, "period": 12,
        "created_at": _et(2026, 11, 29, 11, 31), "status": "executed",
    })
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30),
                                    rows=THANKSGIVING)
    assert summary["checked"] == 2
    assert summary["missed"] == 1
    assert summary["notified"] == 1
    assert summary["served"] == 9
    (call,) = dog["notify_calls"]
    assert call["league_id"] == LEAGUE
    assert call["label"] == "Sunday 11:30 AM ET"
    assert call["week"] == 12


def test_failed_run_still_counts_as_a_run(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    # Thursday window, normal week: the pass ran and its execution
    # failed. Failures notify on their own path; not a miss.
    dog["plans"].append({
        "league_id": LEAGUE, "period": 14,
        "created_at": _et(2026, 12, 10, 19, 5), "status": "failed",
    })
    summary = watchdog.run_watchdog(now=_utc(2026, 12, 11, 1, 45),
                                    rows=NORMAL_WEEK)
    assert summary["missed"] == 0 and summary["notified"] == 0
    assert summary["served"] == 1


def test_open_plan_alone_does_not_count_as_served(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    # A plan the owner merely viewed being built on the page (status
    # open) must not suppress the miss, same rule as the scheduler.
    dog["plans"].append({
        "league_id": LEAGUE, "period": 14,
        "created_at": _et(2026, 12, 10, 19, 5), "status": "open",
    })
    summary = watchdog.run_watchdog(now=_utc(2026, 12, 11, 1, 45),
                                    rows=NORMAL_WEEK)
    assert summary["missed"] == 1 and summary["notified"] == 1
    assert dog["notify_calls"][0]["label"] == "Thursday 7:00 PM ET"


def test_served_late_inside_window_is_not_a_miss(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    _serve(dog, LEAGUE, TG_STARTS[:4])
    # Sunday run landed at 12:45 ET: after the 11:30 window opened,
    # before the 13:00 kickoff. Late, but served.
    dog["plans"].append({
        "league_id": LEAGUE, "period": 12,
        "created_at": _et(2026, 11, 29, 12, 45), "status": "executed",
    })
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30),
                                    rows=THANKSGIVING)
    assert summary["missed"] == 0 and summary["notified"] == 0


def test_inside_grace_no_miss_yet(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    # Thu 20:25 EST: 10 minutes after the 20:15 kickoff, still inside
    # the grace period, so the window is not even checkable.
    summary = watchdog.run_watchdog(now=_utc(2026, 12, 11, 1, 25),
                                    rows=NORMAL_WEEK)
    assert summary["missed"] == 0 and summary["notified"] == 0
    assert dog["notify_calls"] == []


def test_approve_league_is_never_a_miss(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    dog["settings"][(ACCOUNT, LEAGUE)]["mode"] = "approve"
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30),
                                    rows=THANKSGIVING)
    assert summary["checked"] == 0
    assert summary["missed"] == 0 and summary["notified"] == 0
    assert summary["details"][0]["outcome"] == "not_auto"


def test_paused_league_is_not_a_miss(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    dog["settings"][(ACCOUNT, LEAGUE)]["paused"] = True
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30),
                                    rows=THANKSGIVING)
    assert summary["notified"] == 0
    assert summary["details"][0]["outcome"] == "paused"


def test_kill_switch_is_not_a_miss(dog):
    dog["add_league"](OTHER_ACCOUNT, OTHER_LEAGUE)
    dog["kill"][OTHER_ACCOUNT] = True
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30),
                                    rows=THANKSGIVING)
    assert summary["notified"] == 0
    assert summary["details"][0]["outcome"] == "kill_switch"


def test_no_access_is_not_a_miss(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    dog["access"] = False
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30),
                                    rows=THANKSGIVING)
    assert summary["notified"] == 0
    assert summary["details"][0]["outcome"] == "no_access"


def test_second_pass_does_not_renotify(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    now = _utc(2026, 12, 11, 1, 45)
    first = watchdog.run_watchdog(now=now, rows=NORMAL_WEEK)
    second = watchdog.run_watchdog(now=now, rows=NORMAL_WEEK)
    assert first["notified"] == 1
    assert second["missed"] == 1          # still missed...
    assert second["notified"] == 0        # ...but already told once
    assert second["already_notified"] == 1
    assert len(dog["notify_calls"]) == 1


def test_lost_claim_race_does_not_notify(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    dog["claim_ok"] = False  # another pass claimed it first
    summary = watchdog.run_watchdog(now=_utc(2026, 12, 11, 1, 45),
                                    rows=NORMAL_WEEK)
    assert summary["notified"] == 0
    assert summary["already_notified"] == 1
    assert dog["notify_calls"] == []


def test_fail_quiet_without_slate(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30), rows=[])
    assert summary["slate_unavailable"] is True
    assert summary["notified"] == 0
    assert dog["notify_calls"] == []


def test_fail_quiet_when_slate_loader_empty(dog, monkeypatch):
    dog["add_league"](ACCOUNT, LEAGUE)
    monkeypatch.setattr(sched, "_schedule_rows", lambda: [])
    summary = watchdog.run_watchdog(now=_utc(2026, 11, 29, 18, 30))
    assert summary["slate_unavailable"] is True
    assert dog["notify_calls"] == []


def test_season_over_no_windows_no_notifications(dog):
    dog["add_league"](ACCOUNT, LEAGUE)
    summary = watchdog.run_watchdog(now=_utc(2027, 1, 20, 0, 0),
                                    rows=THANKSGIVING)
    assert summary["slate_unavailable"] is False
    assert summary["missed"] == 0 and summary["notified"] == 0
    assert dog["notify_calls"] == []


# ── Store: watchdog notice claim / exists ─────────────────────────────

class _Cursor:
    def __init__(self, one=None):
        self._one = one

    def fetchone(self):
        return self._one


class _Ctx:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, *exc):
        return False


def test_watchdog_notice_claim_is_once_only(monkeypatch):
    claimed = set()

    class Conn:
        def execute(self, sql, params=None):
            sql_n = " ".join(str(sql).split())
            key = tuple(params)
            if "INSERT INTO autopilot_watchdog_notices" in sql_n:
                if key in claimed:
                    return _Cursor(one=None)
                claimed.add(key)
                return _Cursor(one=(1,))
            if "SELECT 1 FROM autopilot_watchdog_notices" in sql_n:
                return _Cursor(one=(1,) if key in claimed else None)
            raise AssertionError(f"Unexpected SQL: {sql_n}")

        def commit(self):
            pass

    monkeypatch.setattr(store, "init_autopilot_tables", lambda: None)
    monkeypatch.setattr(store, "_conn", lambda: _Ctx(Conn()))
    start = _et(2026, 11, 29, 11, 30)
    args = (ACCOUNT, "espn", LEAGUE, SEASON, 12, start)
    assert store.watchdog_notice_exists(*args) is False
    assert store.claim_watchdog_notice(*args) is True
    assert store.watchdog_notice_exists(*args) is True
    assert store.claim_watchdog_notice(*args) is False
    # A different window is a different claim.
    other = (ACCOUNT, "espn", LEAGUE, SEASON, 12, _et(2026, 11, 26, 12, 0))
    assert store.claim_watchdog_notice(*other) is True


# ── Notification copy ─────────────────────────────────────────────────

class _EmailResult:
    ok = True


@pytest.fixture
def sent(monkeypatch):
    """Capture push + email payloads out of autopilot_notify."""
    captured = {"push": [], "email": [], "inbox": []}
    monkeypatch.setattr(
        notify.store, "get_settings",
        lambda *a: {"notify_push": True, "notify_email": True})
    monkeypatch.setattr(notify, "_account_email",
                        lambda account_id: "owner@example.com")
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
    monkeypatch.setattr(
        "utils.push_notifications.record_user_notification",
        lambda account_key, notif_type, title, body, url="/",
        league_id="", league_name="": captured["inbox"].append(
            {"account_key": account_key, "notif_type": notif_type,
             "title": title, "body": body, "url": url,
             "league_id": league_id, "league_name": league_name}) or True)
    return captured


def test_missed_run_notification_copy(sent):
    report = notify.notify_missed_run(
        ACCOUNT, "espn", LEAGUE, SEASON, "Sunday 11:30 AM ET", week=12)
    assert report["sent"] and report["push"] and report["email"]
    push = sent["push"][0]
    assert push["title"] == "Autopilot · Josh Allen's Twitter"
    assert push["body"].splitlines()[0] == (
        "The Sunday 11:30 AM ET window run never happened for Week 12, "
        "so your lineup was not set.")
    assert "Run now is available on the league's Autopilot page." in push["body"]
    mail = sent["email"][0]
    assert mail["subject"] == (
        "Autopilot needs your attention · Josh Allen's Twitter")
    assert "Autopilot missed a scheduled run in Josh Allen's Twitter." \
        in mail["text"]
    assert "Run now is available on the league's Autopilot page." \
        in mail["text"]


def test_missed_run_records_one_inbox_entry(sent):
    notify.notify_missed_run(
        ACCOUNT, "espn", LEAGUE, SEASON, "Sunday 11:30 AM ET", week=12)
    assert len(sent["inbox"]) == 1
    entry = sent["inbox"][0]
    assert entry["account_key"] == str(ACCOUNT)
    assert entry["notif_type"] == "autopilot"
    assert entry["title"] == "Autopilot · Josh Allen's Twitter"
    assert entry["body"] == sent["push"][0]["body"]
    assert entry["url"] == f"/espn/{SEASON}/{LEAGUE}/autopilot"
    assert entry["league_id"] == LEAGUE
    assert entry["league_name"] == "Josh Allen's Twitter"


def test_missed_run_notification_respects_channel_prefs(sent, monkeypatch):
    monkeypatch.setattr(
        notify.store, "get_settings",
        lambda *a: {"notify_push": False, "notify_email": True})
    report = notify.notify_missed_run(
        ACCOUNT, "espn", LEAGUE, SEASON, "Sunday 11:30 AM ET", week=12)
    assert report["sent"] and report["push"] is False and report["email"]
    assert sent["push"] == []
    # Email still on means the event dispatched, so the bell records it.
    assert len(sent["inbox"]) == 1


def test_missed_run_no_inbox_entry_when_both_channels_off(sent, monkeypatch):
    monkeypatch.setattr(
        notify.store, "get_settings",
        lambda *a: {"notify_push": False, "notify_email": False})
    report = notify.notify_missed_run(
        ACCOUNT, "espn", LEAGUE, SEASON, "Sunday 11:30 AM ET", week=12)
    assert report["sent"]
    assert sent["push"] == [] and sent["email"] == []
    assert sent["inbox"] == []


# ── No-moves pass marks the plan served (Dec 13 false alarms) ────────
#
# The Gridiron and FantasyPros got "missed a scheduled run" emails at
# 1:31 PM ET on Sunday 2026-12-13 even though their passes ran: the
# pass found no moves, returned "no_moves", and never set the plan's
# status, so the plan stayed 'open' and _window_served (which for Auto
# leagues counts only executed / partial / failed / already_applied)
# reported the window unserved. The fix: run_league_pass marks an
# Auto league's no-moves plan 'already_applied' after the cascade
# step. A plan merely built (page view) stays 'open' and is still a
# miss; an Approve league's plan is never marked by the pass.

@pytest.fixture
def passer(dog, monkeypatch):
    """run_league_pass wired onto the dog fixture's fake store: the
    plan builder persists an 'open' no-moves plan into the same fake
    plan list the watchdog reads, set_plan_status mutates it, and the
    cascade step / execution notice are inert."""
    from dashboard_services import autopilot_cascade as cascade

    state = dog
    state["built"] = []
    state["status_calls"] = []
    state["gaps"] = []

    def fake_build(account_id, platform, league_id, season, transport=None):
        plan = {
            "id": 900 + len(state["built"]),
            "league_id": str(league_id), "period": 14,
            "created_at": _et(2026, 12, 10, 19, 5), "status": "open",
            "swaps": [], "coverage_gaps": list(state["gaps"]),
        }
        state["plans"].append(plan)
        state["built"].append(plan)
        return {"status": "no_moves", "plan": plan}

    def fake_set_status(plan_id, status):
        state["status_calls"].append((plan_id, status))
        for p in state["plans"]:
            if p.get("id") == plan_id:
                p["status"] = status

    monkeypatch.setattr(sched.autopilot_plan, "build_plan", fake_build)
    monkeypatch.setattr(store, "set_plan_status", fake_set_status)
    monkeypatch.setattr(
        cascade, "run_league_cascade",
        lambda *a, **kw: {"seeded": 0, "placed": 0, "filled": 0,
                          "advanced": 0, "stopped": 0})
    monkeypatch.setattr(
        sched.autopilot_notify, "notify_execution", lambda *a, **kw: None)
    return state


def test_no_moves_auto_pass_marks_plan_served(passer):
    passer["add_league"](ACCOUNT, LEAGUE)
    outcome = sched.run_league_pass(ACCOUNT, "espn", LEAGUE, SEASON)
    assert outcome["outcome"] == "no_moves"
    (plan,) = passer["built"]
    assert passer["status_calls"] == [(plan["id"], "already_applied")]
    assert plan["status"] == "already_applied"
    # The window the pass ran in now counts as served: no miss email.
    summary = watchdog.run_watchdog(now=_utc(2026, 12, 11, 1, 45),
                                    rows=NORMAL_WEEK)
    assert summary["missed"] == 0 and summary["notified"] == 0
    assert summary["served"] == 1
    assert passer["notify_calls"] == []


def test_no_moves_auto_pass_with_gaps_marks_plan_served(passer):
    passer["add_league"](ACCOUNT, LEAGUE)
    passer["gaps"] = [{"kind": "coverage_gap", "slot": "TE"}]
    outcome = sched.run_league_pass(ACCOUNT, "espn", LEAGUE, SEASON)
    assert outcome["outcome"] == "no_moves" and outcome["gaps"] == 1
    (plan,) = passer["built"]
    assert plan["status"] == "already_applied"
    summary = watchdog.run_watchdog(now=_utc(2026, 12, 11, 1, 45),
                                    rows=NORMAL_WEEK)
    assert summary["missed"] == 0 and summary["notified"] == 0


def test_plan_built_but_pass_never_ran_is_still_flagged(passer):
    passer["add_league"](ACCOUNT, LEAGUE)
    # Control: a plan built in the window and left 'open' (the owner
    # viewed it on the page; no pass ever ran) must still be a miss.
    passer["plans"].append({
        "id": 901, "league_id": LEAGUE, "period": 14,
        "created_at": _et(2026, 12, 10, 19, 5), "status": "open",
    })
    summary = watchdog.run_watchdog(now=_utc(2026, 12, 11, 1, 45),
                                    rows=NORMAL_WEEK)
    assert summary["missed"] == 1 and summary["notified"] == 1


def test_no_moves_approve_pass_does_not_mark_plan(passer):
    passer["add_league"](ACCOUNT, LEAGUE)
    passer["settings"][(ACCOUNT, LEAGUE)]["mode"] = "approve"
    outcome = sched.run_league_pass(ACCOUNT, "espn", LEAGUE, SEASON)
    assert outcome["outcome"] == "no_moves"
    (plan,) = passer["built"]
    # Only Auto plans are marked served by the pass; an Approve plan
    # the owner has not acted on stays 'open'.
    assert plan["status"] == "open"
    assert passer["status_calls"] == []
