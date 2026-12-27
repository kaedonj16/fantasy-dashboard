"""Autopilot notification copy tests: every message names its league.

The pilot runs two usable ESPN leagues, so a push or email that does
not say which league moved is useless. These tests capture the real
push + email payloads out of autopilot_notify with fakes and pin the
league name into the push title and the email subject and body, for
both event types (execution report, Approve plan waiting), with the
generic copy as the fallback when the stored name cannot be resolved.

The league name source is the stored user_leagues record, reached via
accounts.get_saved_league_name; it is faked here per league.
"""
import html

import pytest

pytest.importorskip("pandas")

from dashboard_services import autopilot_notify as notify

ACCOUNT = 42
LEAGUE = "887776065"
OTHER_LEAGUE = "2129982245"
SEASON = 2026
NAMES = {LEAGUE: "Josh Allen's Twitter", OTHER_LEAGUE: "The Gridiron"}

PLAN = {
    "scoring_period": 13,
    "swaps": [{
        "in": [{"name": "Player rb3"}],
        "out": [{"name": "Player rb1"}],
        "delta": 2.5,
    }],
}
EXECUTED = {
    "status": "executed",
    "groups": [{"index": 0, "outcome": "executed"}],
}


class _EmailResult:
    ok = True


@pytest.fixture
def sent(monkeypatch):
    """Capture push + email payloads; fake settings, email, and names."""
    captured = {"push": [], "email": [], "inbox": []}
    monkeypatch.setattr(
        notify.store, "get_settings",
        lambda *a: {"notify_push": True, "notify_email": True})
    captured["queue"] = []

    def _queue_notification(account_id, platform, league_id, season,
                            kind, payload):
        row = {
            "id": len(captured["queue"]) + 1,
            "account_id": account_id, "platform": platform,
            "league_id": league_id, "season": season, "kind": kind,
            "payload": payload,
        }
        captured["queue"].append(row)
        return row["id"]

    def _delete_queued(ids):
        ids = set(ids or [])
        captured["queue"][:] = [
            r for r in captured["queue"] if r["id"] not in ids]
        return len(ids)

    monkeypatch.setattr(
        notify.store, "queue_notification", _queue_notification)
    monkeypatch.setattr(
        notify.store, "list_queued_notifications",
        lambda: list(captured["queue"]))
    monkeypatch.setattr(
        notify.store, "delete_queued_notifications", _delete_queued)
    captured["cascades"] = []
    monkeypatch.setattr(
        notify.store, "list_cascades",
        lambda *a, **kw: [
            c for c in captured["cascades"]
            if kw.get("scoring_period") is None
            or c.get("scoring_period") == kw.get("scoring_period")])
    monkeypatch.setattr(notify, "_account_email", lambda account_id: "owner@example.com")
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
        lambda account_id, platform, league_id: NAMES.get(str(league_id), ""))
    monkeypatch.setattr(
        "utils.push_notifications.record_user_notification",
        lambda account_key, notif_type, title, body, url="/",
        league_id="", league_name="": captured["inbox"].append(
            {"account_key": account_key, "notif_type": notif_type,
             "title": title, "body": body, "url": url,
             "league_id": league_id, "league_name": league_name}) or True)
    return captured


def test_execution_notification_names_the_league(sent):
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    # A clean execution is a routine report: it queues for the
    # compiled summary instead of emailing instantly.
    assert report["queued"] and not sent["push"] and not sent["email"]
    notify.flush_queued_notifications()
    assert sent["push"] and sent["email"]
    push = sent["push"][0]
    assert push["title"] == "Autopilot · Josh Allen's Twitter"
    assert push["body"].splitlines()[0] == (
        "Lineup set for Week 13: 1 move, +2.5 pts projected. "
        "Verified on ESPN.")
    # The move detail itself is unchanged and follows the lead line.
    assert "Start Player rb3 over Player rb1" in push["body"]
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot set your lineup · Josh Allen's Twitter"
    opener = "Autopilot set your lineup in Josh Allen's Twitter for Week 13."
    assert opener in mail["text"]
    # The HTML body carries the opener HTML-escaped, as _send has always done.
    assert html.escape(opener) in mail["html"]
    assert "Start Player rb3 over Player rb1" in mail["text"]


def test_execution_notification_names_the_other_league(sent):
    notify.notify_execution(ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    assert sent["push"][0]["title"] == "Autopilot · The Gridiron"
    assert sent["email"][0]["subject"] == (
        "Autopilot set your lineup · The Gridiron")
    assert "in The Gridiron for Week 13." in sent["email"][0]["text"]


def test_execution_failure_notification_names_the_league(sent):
    failed = {
        "status": "partial",
        "groups": [{"index": 0, "outcome": "failed", "detail": "ESPN said no."}],
    }
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, failed, PLAN)
    push = sent["push"][0]
    assert push["title"] == "Autopilot · Josh Allen's Twitter"
    assert push["body"].splitlines()[0] == "A move needs your attention."
    assert sent["email"][0]["subject"] == (
        "Autopilot needs your attention · Josh Allen's Twitter")


def test_plan_waiting_notification_names_the_league(sent):
    report = notify.notify_plan_waiting(ACCOUNT, "espn", LEAGUE, SEASON, PLAN)
    assert report["sent"] and report["push"] and report["email"]
    push = sent["push"][0]
    assert push["title"] == "Autopilot · Josh Allen's Twitter"
    assert push["body"].splitlines()[0] == (
        "1 lineup move is ready for your approval.")
    assert "Start Player rb3 over Player rb1" in push["body"]
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot moves waiting · Josh Allen's Twitter"
    opener = "Autopilot has 1 lineup move ready in Josh Allen's Twitter."
    assert opener in mail["text"]
    assert html.escape(opener) in mail["html"]


def test_unresolvable_name_falls_back_to_generic_copy(sent, monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.accounts.get_saved_league_name",
        lambda *a: "")
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    assert sent["push"][0]["title"] == "Autopilot"
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot set your lineup"
    assert "Autopilot set your lineup for Week 13." in mail["text"]
    notify.notify_plan_waiting(ACCOUNT, "espn", LEAGUE, SEASON, PLAN)
    assert sent["push"][1]["title"] == "Autopilot"
    mail = sent["email"][1]
    assert mail["subject"] == "Autopilot moves waiting"
    assert "Autopilot has 1 lineup move ready for your approval." in mail["text"]


def test_name_lookup_failure_never_blocks_the_notification(sent, monkeypatch):
    def _boom(*a):
        raise RuntimeError("db down")

    monkeypatch.setattr(
        "dashboard_services.accounts.get_saved_league_name", _boom)
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    assert report["queued"]
    notify.flush_queued_notifications()
    assert sent["push"] and sent["email"]
    assert sent["push"][0]["title"] == "Autopilot"


def _assert_one_inbox_entry(sent, league=LEAGUE):
    assert len(sent["inbox"]) == 1
    entry = sent["inbox"][0]
    assert entry["account_key"] == str(ACCOUNT)
    assert entry["notif_type"] == "autopilot"
    assert entry["title"] == f"Autopilot · {NAMES[league]}"
    # The inbox body mirrors the push body exactly.
    assert entry["body"] == sent["push"][0]["body"]
    assert entry["url"] == f"/espn/{SEASON}/{league}/autopilot"
    assert entry["league_id"] == league
    assert entry["league_name"] == NAMES[league]
    return entry


def test_execution_records_one_inbox_entry(sent):
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    assert sent["inbox"] == []
    notify.flush_queued_notifications()
    entry = _assert_one_inbox_entry(sent)
    assert "Start Player rb3 over Player rb1" in entry["body"]


def test_execution_records_inbox_for_the_other_league(sent):
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    _assert_one_inbox_entry(sent, league=OTHER_LEAGUE)


def test_failure_records_one_inbox_entry(sent):
    failed = {
        "status": "partial",
        "groups": [{"index": 0, "outcome": "failed", "detail": "ESPN said no."}],
    }
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, failed, PLAN)
    entry = _assert_one_inbox_entry(sent)
    assert entry["body"].splitlines()[0] == "A move needs your attention."


def test_plan_waiting_records_one_inbox_entry(sent):
    notify.notify_plan_waiting(ACCOUNT, "espn", LEAGUE, SEASON, PLAN)
    entry = _assert_one_inbox_entry(sent)
    assert entry["body"].splitlines()[0] == (
        "1 lineup move is ready for your approval.")


def test_coverage_gap_run_records_one_inbox_entry(sent):
    plan = {
        "mode": "auto",
        "scoring_period": 13,
        "swaps": [],
        "coverage_gaps": [{
            "slot": "WR", "reason": "bye", "starter_name": "Player wr1",
            "targets": [{"name": "Player fa1", "score": 12.3}],
        }],
    }
    result = {"status": "executed", "groups": []}
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, result, plan)
    # The gap alarm is held for the pass-end re-check: nothing sends
    # and no inbox entry lands until the flush resolves it.
    assert report["held"] and not report["sent"]
    assert sent["push"] == [] and sent["email"] == []
    assert sent["inbox"] == []
    assert len(sent["queue"]) == 1
    assert sent["queue"][0]["kind"] == "gap_alarm"
    # Still open at pass end (no filled cascade): the alarm
    # dispatches at flush and records the one inbox entry.
    notify.flush_queued_notifications()
    entry = _assert_one_inbox_entry(sent)
    assert "Coverage gap at WR: Player wr1 is on bye" in entry["body"]
    assert "Top pickup targets: Player fa1 (12.3)." in entry["body"]


# ── Held gap alarms: filled mid-pass vs still open at pass end ─────

GAP_PLAN_RB = {
    "mode": "auto",
    "scoring_period": 17,
    "swaps": [],
    "coverage_gaps": [{
        "slot": "RB", "slot_id": 2, "reason": "empty",
        "targets": [{"name": "Brian Robinson Jr.", "score": 11.4}],
    }],
}


def test_gap_filled_during_pass_suppresses_alarm(sent):
    # The Dec 26 incident: the execution reported an empty RB slot,
    # then the same pass's cascade added the top target for it. The
    # alarm must never send; the fill folds into the one digest.
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "no_moves", "groups": []}, GAP_PLAN_RB)
    assert report["held"] and not report["sent"]
    assert sent["push"] == [] and sent["email"] == []
    notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "added", week=17, slot="RB",
        target_name="Brian Robinson Jr.", drop_name="Brian Thomas Jr.",
        attempts=[], targets=[
            {"player_id": 555, "name": "Brian Robinson Jr.",
             "pos": "RB"}])
    sent["cascades"].append({
        "scoring_period": 17, "gap_slot": "RB", "gap_slot_id": 2,
        "status": "filled"})
    notify.flush_queued_notifications()
    # One email, one push, one inbox entry: the digest only.
    assert len(sent["email"]) == 1 and len(sent["push"]) == 1
    assert len(sent["inbox"]) == 1
    mail = sent["email"][0]
    assert "needs your attention" not in mail["subject"]
    assert mail["subject"] == "Autopilot update · Josh Allen's Twitter"
    assert "Autopilot added Brian Robinson Jr." in mail["text"]
    assert "Coverage gap at RB was filled during this pass." \
        in mail["text"]
    assert "the slot is empty" not in mail["text"]
    assert "the slot is empty" not in sent["push"][0]["body"]
    assert sent["queue"] == []


def test_gap_still_open_at_pass_end_sends_the_alarm_unchanged(sent):
    # A placed claim does not fill the slot: the cascade is still
    # active at pass end, so the held alarm dispatches with its
    # original needs-attention frame and content.
    notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "no_moves", "groups": []}, GAP_PLAN_RB)
    sent["cascades"].append({
        "scoring_period": 17, "gap_slot": "RB", "gap_slot_id": 2,
        "status": "awaiting_processing"})
    notify.flush_queued_notifications()
    assert len(sent["email"]) == 1 and len(sent["push"]) == 1
    assert len(sent["inbox"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == (
        "Autopilot needs your attention · Josh Allen's Twitter")
    assert "Coverage gap at RB: the slot is empty" in mail["text"]
    assert "Top pickup targets: Brian Robinson Jr. (11.4)." \
        in mail["text"]
    push = sent["push"][0]
    assert push["body"].splitlines()[0] == "A move needs your attention."
    assert sent["queue"] == []


def test_partially_filled_gaps_split_alarm_and_digest(sent):
    plan = {
        "mode": "auto",
        "scoring_period": 17,
        "swaps": [],
        "coverage_gaps": [
            {"slot": "RB", "slot_id": 2, "reason": "empty",
             "targets": [{"name": "Brian Robinson Jr.", "score": 11.4}]},
            {"slot": "TE", "slot_id": 6, "reason": "bye",
             "starter_name": "Player te1",
             "targets": [{"name": "Player fte2", "score": 9.1}]},
        ],
    }
    notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "no_moves", "groups": []}, plan)
    sent["cascades"].append({
        "scoring_period": 17, "gap_slot": "RB", "gap_slot_id": 2,
        "status": "filled"})
    notify.flush_queued_notifications()
    # Two emails: the alarm (TE only) and the digest (RB resolved).
    assert len(sent["email"]) == 2
    alarm = next(m for m in sent["email"]
                 if "needs your attention" in m["subject"])
    assert "Coverage gap at TE: Player te1 is on bye" in alarm["text"]
    assert "Coverage gap at RB" not in alarm["text"]
    digest = next(m for m in sent["email"]
                  if "needs your attention" not in m["subject"])
    assert "Coverage gap at RB was filled during this pass." \
        in digest["text"]
    assert sent["queue"] == []


def test_filled_gap_folds_into_multi_league_digest(sent):
    # League one fills its gap mid-pass; league two has a clean
    # execution. The account still gets exactly one digest email,
    # the resolved gap rides inside it, and no alarm sends.
    notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "no_moves", "groups": []}, GAP_PLAN_RB)
    notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "added", week=17, slot="RB",
        target_name="Brian Robinson Jr.", attempts=[], targets=[
            {"player_id": 555, "name": "Brian Robinson Jr.",
             "pos": "RB"}])
    sent["cascades"].append({
        "scoring_period": 17, "gap_slot": "RB", "gap_slot_id": 2,
        "status": "filled"})
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    assert len(sent["email"]) == 1 and len(sent["push"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot update · 2 leagues"
    assert "needs your attention" not in mail["subject"]
    assert "Coverage gap at RB was filled during this pass." \
        in mail["text"]
    # The bell still records one entry per league.
    assert len(sent["inbox"]) == 2
    assert sent["queue"] == []


def test_open_gap_alarm_stays_out_of_multi_league_digest(sent):
    # League one's gap is still open at pass end: its alarm sends on
    # its own, and the digest covers only the other league.
    notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "no_moves", "groups": []}, GAP_PLAN_RB)
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    subjects = [m["subject"] for m in sent["email"]]
    assert len(sent["email"]) == 2
    assert (
        "Autopilot needs your attention · Josh Allen's Twitter"
        in subjects)
    digest = next(m for m in sent["email"]
                  if "needs your attention" not in m["subject"])
    assert "Coverage gap at RB" not in digest["text"]
    assert sent["queue"] == []


def test_no_inbox_entry_when_both_channels_off(sent, monkeypatch):
    monkeypatch.setattr(
        notify.store, "get_settings",
        lambda *a: {"notify_push": False, "notify_email": False})
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    assert report == {"push": False, "email": False,
                      "queued": False, "sent": False}
    assert sent["push"] == [] and sent["email"] == []
    assert sent["inbox"] == [] and sent["queue"] == []


def test_inbox_entry_recorded_when_only_one_channel_on(sent, monkeypatch):
    monkeypatch.setattr(
        notify.store, "get_settings",
        lambda *a: {"notify_push": False, "notify_email": True})
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    assert sent["push"] == [] and len(sent["email"]) == 1
    assert len(sent["inbox"]) == 1
    assert sent["inbox"][0]["league_name"] == NAMES[LEAGUE]


def test_master_gate_off_sends_and_records_nothing(sent, monkeypatch):
    # Notification Settings' Autopilot Alerts toggle (prefs["autopilot"])
    # is the account-wide master gate: off means no immediate send, no
    # queued routine report, and no bell entry, even with both
    # per-league channels on.
    monkeypatch.setattr(notify, "_autopilot_alerts_enabled", lambda a: False)
    report = notify.notify_plan_waiting(
        ACCOUNT, "espn", LEAGUE, SEASON, PLAN)
    assert report["push"] is False and report["email"] is False
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    assert report.get("queued") is False
    notify.flush_queued_notifications()
    assert sent["push"] == [] and sent["email"] == []
    assert sent["inbox"] == [] and sent["queue"] == []


def test_master_gate_defaults_on_without_opt_out(sent):
    # No subscription prefs on file (the fixture never fakes the gate):
    # the real lookup must default to enabled, preserving behavior.
    assert notify._autopilot_alerts_enabled(ACCOUNT) is True


def test_silent_run_records_no_inbox_entry(sent):
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON,
        {"status": "executed", "groups": []}, PLAN)
    assert report["sent"] is False
    assert sent["push"] == [] and sent["email"] == []
    assert sent["inbox"] == []


def test_inbox_record_failure_never_breaks_the_send(sent, monkeypatch):
    def _boom(*a, **kw):
        raise RuntimeError("history down")

    monkeypatch.setattr(
        "utils.push_notifications.record_user_notification", _boom)
    report = notify.notify_plan_waiting(
        ACCOUNT, "espn", LEAGUE, SEASON, PLAN)
    assert report["sent"] and report["push"] and report["email"]


def test_channel_failures_stay_isolated(sent, monkeypatch):
    def _boom(*a, **kw):
        raise RuntimeError("push down")

    monkeypatch.setattr("utils.push_notifications._broadcast_account", _boom)
    monkeypatch.setattr("utils.email.send_email", _boom)
    report = notify.notify_plan_waiting(
        ACCOUNT, "espn", LEAGUE, SEASON, PLAN)
    assert report == {"push": False, "email": False, "sent": True}


# ── Cascade policy: no miss emails, one compiled summary ────────────

TARGETS = [
    {"player_id": 201, "name": "Darren Waller"},
    {"player_id": 202, "name": "Cole Kmet"},
    {"player_id": 203, "name": "Pat Freiermuth"},
]


def test_placed_and_failed_next_send_nothing(sent):
    for event in ("placed", "failed_next"):
        report = notify.notify_cascade_event(
            ACCOUNT, "espn", LEAGUE, SEASON, event, week=13, slot="TE",
            target_name="Darren Waller", next_target_name="Cole Kmet")
        assert report == {"push": False, "email": False, "sent": False}
    assert sent["push"] == [] and sent["email"] == []
    assert sent["inbox"] == [] and sent["queue"] == []


def test_cascade_won_queues_a_compiled_summary(sent):
    attempts = [
        {"outcome": "claim_failed", "target_id": 201},
        {"outcome": "placed", "target_id": 202},
        {"outcome": "claim_failed", "target_id": 202},
        {"outcome": "placed", "target_id": 203},
        {"outcome": "won", "target_id": 203},
    ]
    report = notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "won", week=13, slot="TE",
        target_name="Pat Freiermuth", attempts=attempts, targets=TARGETS)
    # A fill is a routine report: queued, not emailed on the spot.
    assert report["queued"] and sent["email"] == []
    notify.flush_queued_notifications()
    assert len(sent["email"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == (
        "Autopilot won Pat Freiermuth · Josh Allen's Twitter")
    assert "Tried Darren Waller: the waiver claim missed" in mail["text"]
    assert "Tried Cole Kmet: the waiver claim missed" in mail["text"]
    # The placed steps never appear as outcomes.
    assert mail["text"].count("Tried ") == 2


def test_cascade_exhausted_sends_immediately_with_every_attempt(sent):
    attempts = [
        {"outcome": "claim_failed", "target_id": 201},
        {"outcome": "unavailable", "target_id": 202},
    ]
    report = notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "exhausted", week=13,
        slot="TE", attempts=attempts, targets=TARGETS)
    assert report["sent"] and len(sent["email"]) == 1
    mail = sent["email"][0]
    assert "needs attention" in mail["subject"]
    assert "Tried Darren Waller: the waiver claim missed" in mail["text"]
    assert "Tried Cole Kmet: no longer available" in mail["text"]
    assert "The slot is still open." in mail["text"]


def test_routine_reports_compile_into_one_email(sent):
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "added", week=13, slot="TE",
        target_name="Pat Freiermuth", attempts=[], targets=TARGETS)
    assert sent["email"] == [] and len(sent["queue"]) == 2
    summary = notify.flush_queued_notifications()
    assert summary == {"groups": 1, "items": 2}
    assert len(sent["email"]) == 1 and len(sent["push"]) == 1
    assert len(sent["inbox"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot update · Josh Allen's Twitter"
    assert "Autopilot made 2 updates in Josh Allen's Twitter." in mail["text"]
    assert "Autopilot set your lineup in Josh Allen's Twitter" in mail["text"]
    assert "Autopilot added Pat Freiermuth" in mail["text"]
    assert sent["queue"] == []


def test_autopilot_email_uses_v3_shell_with_cta(sent, monkeypatch):
    """v3 (2026-12-10): Autopilot email HTML goes through email_shell.

    Pins the shell markers (slim navy wordmark bar, em-* classes, the
    dedicated Autopilot footer) and a real CTA link to the league's
    Autopilot page - the bare <p>/<ul> fragment is gone.
    """
    monkeypatch.setenv(
        "SITE_BASE_URL", "https://brfantasyfootball.com")
    notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    mail = sent["email"][0]
    body = mail["html"]
    # Shell markers: full document, navy bar with the sky-accent wordmark.
    assert body.startswith("<!DOCTYPE html>")
    assert 'class="em-wrap"' in body
    assert 'class="em-card"' in body
    assert 'style="background:#122d4b;"' in body
    assert '<span style="color:#38bdf8;">Fantasy</span>' in body
    # Kicker + headline inside the body, Autopilot footer kind.
    assert "Autopilot · Josh Allen's Twitter" in body
    assert 'class="em-hl"' in body
    assert "Autopilot ran on a league you connected to BR Fantasy." in body
    assert "from weekly digest emails" not in body
    # Real CTA: absolute href to this league's Autopilot page.
    cta = (
        'href="https://brfantasyfootball.com/espn/2026/'
        '887776065/autopilot"'
    )
    assert cta in body
    assert 'class="em-cta-btn"' in body
    assert "Open Autopilot" in body
    # The detail lines render as hairline rows, not a bare <ul>.
    assert "<ul>" not in body
    assert 'class="em-row"' in body
    # No banned/off-palette colors anywhere in the email.
    for banned in ("#2563eb", "#3b82f6", "#0f172a", "#0284c7", "#93c5fd"):
        assert banned not in body
    # Plain-text part stays sensible and carries the page URL.
    assert "Autopilot page: https://brfantasyfootball.com/espn/2026/" \
        "887776065/autopilot" in mail["text"]


# ── Substitution board: the queued digest email renders rows ──────

BOARD_INDEX = {
    "12492": {"name": "Pat Bryant", "team": "DEN", "pos": "WR",
              "espnID": "4600981"},
    "11632": {"name": "Malik Nabers", "team": "NYG", "pos": "WR",
              "espnID": "4595348"},
    "3294": {"name": "Dak Prescott", "team": "DAL", "pos": "QB",
             "espnID": "2577417"},
    "11560": {"name": "Caleb Williams", "team": "CHI", "pos": "QB",
              "espnID": "4431611"},
    "12517": {"name": "Colston Loveland", "team": "CHI", "pos": "TE",
              "espnID": "4723086"},
    "10229": {"name": "Rashee Rice", "team": "KC", "pos": "WR",
              "espnID": "4428331"},
    "555": {"name": "Solo Drop", "team": "MIA", "pos": "RB",
            "espnID": "999555"},
}


@pytest.fixture
def board_index(monkeypatch):
    monkeypatch.setattr(notify, "_players_index", lambda: BOARD_INDEX)
    return BOARD_INDEX


def _entry(name, pid, canon, pos):
    return {"name": name, "player_id": pid, "canon_id": canon, "pos": pos}


BOARD_PLAN = {
    "scoring_period": 16,
    "swaps": [
        {"in": [_entry("Pat Bryant", 4600981, "12492", "WR")],
         "out": [_entry("Malik Nabers", 4595348, "11632", "WR")],
         "delta": 3.1},
        {"in": [_entry("Dak Prescott", 2577417, "3294", "QB")],
         "out": [_entry("Caleb Williams", 4431611, "11560", "QB")],
         "delta": 2.2},
    ],
}
BOARD_EXEC = {
    "status": "executed",
    "groups": [{"index": 0, "outcome": "executed"},
               {"index": 1, "outcome": "executed"}],
}


def test_board_renders_swap_rows_with_headshots(sent, board_index):
    notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, BOARD_EXEC, BOARD_PLAN)
    notify.flush_queued_notifications()
    body = sent["email"][0]["html"]
    # Count headline + league chip from the board structure.
    assert "2 lineup changes" in body
    assert "2 CHANGES" in body
    # One combiner headshot per player, ids from the plan's own ESPN
    # player ids cross-checked against the index by canon id.
    for espn_id in ("4600981", "4595348", "2577417", "4431611"):
        assert (
            f"/i/headshots/nfl/players/full/{espn_id}.png" in body)
    assert body.count("a.espncdn.com/combiner") == 4
    # IN/OUT markers and pos/team meta on the rows.
    assert body.count("&#9650; IN") == 2
    assert body.count("&#9660; OUT") == 2
    assert "WR \u00b7 DEN" in body and "QB \u00b7 CHI" in body
    # The verified line appears exactly once in the HTML, and the
    # per-move verified sentences are gone from the HTML (the plain
    # text part keeps them).
    assert body.count("Executed and verified by re-reading your roster.") == 1
    mail = sent["email"][0]
    assert mail["text"].count(
        "Executed and verified by re-reading your roster.") == 2
    # No banned radius, no em dash in the board copy.
    assert "999px" not in body


def test_board_unresolvable_player_falls_back_to_initials(
        sent, board_index):
    plan = {
        "scoring_period": 16,
        "swaps": [{
            "in": [{"name": "Ghost Player"}],
            "out": [_entry("Pat Bryant", 4600981, "12492", "WR")],
            "delta": 1.0,
        }],
    }
    result = {"status": "executed",
              "groups": [{"index": 0, "outcome": "executed"}]}
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, result, plan)
    notify.flush_queued_notifications()
    body = sent["email"][0]["html"]
    # The resolvable side still gets its photo; the ghost gets the
    # initials monogram and no invented photo.
    assert "/i/headshots/nfl/players/full/4600981.png" in body
    assert body.count("a.espncdn.com/combiner") == 1
    assert ">GP<" in body
    assert "Ghost Player" in body


def test_board_conflicting_ids_never_show_a_photo(sent, board_index):
    # The entry's ESPN id disagrees with the index entry for its
    # canon id: a wrong-player risk, so initials win over any photo.
    plan = {
        "scoring_period": 16,
        "swaps": [{
            "in": [_entry("Pat Bryant", 4431611, "12492", "WR")],
            "out": [{"name": "Ghost Player"}],
            "delta": 1.0,
        }],
    }
    result = {"status": "executed",
              "groups": [{"index": 0, "outcome": "executed"}]}
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, result, plan)
    notify.flush_queued_notifications()
    body = sent["email"][0]["html"]
    assert "a.espncdn.com/combiner" not in body
    assert ">PB<" in body


def test_board_two_league_digest_groups_by_league(sent, board_index):
    other_plan = {
        "scoring_period": 16,
        "swaps": [{
            "in": [_entry("Colston Loveland", 4723086, "12517", "TE")],
            "out": [_entry("Rashee Rice", 4428331, "10229", "WR")],
            "delta": 1.4,
        }],
    }
    one = {"status": "executed",
           "groups": [{"index": 0, "outcome": "executed"}]}
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, BOARD_EXEC, BOARD_PLAN)
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, one, other_plan)
    notify.flush_queued_notifications()
    assert len(sent["email"]) == 1
    body = sent["email"][0]["html"]
    assert "3 lineup changes" in body
    assert "2 CHANGES" in body and "1 CHANGE" in body
    # League sections keep their own players.
    gridiron = body.split("The Gridiron")[1].split("Josh Allen")[0]
    assert "Pat Bryant" in gridiron and "Colston Loveland" not in gridiron
    # Verified once, worded for two leagues.
    assert body.count(
        "Executed and verified by re-reading your roster "
        "in both leagues.") == 1
    assert body.count("a.espncdn.com/combiner") == 6


def test_board_cascade_add_and_drop_rows_render(sent, board_index):
    targets = [
        {"player_id": 4600981, "canon_id": "12492",
         "name": "Pat Bryant", "pos": "WR"},
    ]
    notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "added", week=16, slot="WR",
        target_name="Pat Bryant", drop_name="Solo Drop",
        attempts=[], targets=targets)
    notify.flush_queued_notifications()
    body = sent["email"][0]["html"]
    # The add + drop compile into one swap-style board row: target
    # photo from the cascade target's own ids, drop photo from its
    # unique exact name match in the index.
    assert "/i/headshots/nfl/players/full/4600981.png" in body
    assert "/i/headshots/nfl/players/full/999555.png" in body
    assert "Pat Bryant" in body and "Solo Drop" in body
    assert "1 lineup change" in body
    # The text part keeps the original lines.
    text = sent["email"][0]["text"]
    assert "Autopilot added Pat Bryant" in text
    assert "Dropped Solo Drop to make room." in text


def test_board_cascade_add_without_drop_is_an_add_row(sent, board_index):
    targets = [
        {"player_id": 4600981, "canon_id": "12492",
         "name": "Pat Bryant", "pos": "WR"},
    ]
    notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "added", week=16, slot="WR",
        target_name="Pat Bryant", attempts=[], targets=targets)
    notify.flush_queued_notifications()
    body = sent["email"][0]["html"]
    assert body.count("a.espncdn.com/combiner") == 1
    assert "&#9650; IN" in body and "&#9660; OUT" not in body


def test_immediate_attention_email_keeps_plain_rendering(
        sent, board_index):
    # Action-needed sends never get the board, even with a fully
    # resolvable plan: urgency copy and rendering stay untouched.
    failed = {
        "status": "partial",
        "groups": [{"index": 0, "outcome": "failed",
                    "detail": "ESPN said no."}],
    }
    notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, failed, BOARD_PLAN)
    body = sent["email"][0]["html"]
    assert "a.espncdn.com/combiner" not in body
    assert "lineup changes" not in body
    assert 'class="em-row"' in body


# ── Account digest: one email + one push across leagues ────────────

def test_two_leagues_flush_as_one_account_digest(sent):
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    assert sent["email"] == [] and len(sent["queue"]) == 2
    summary = notify.flush_queued_notifications()
    assert summary == {"groups": 1, "items": 2}
    assert sent["queue"] == []
    # Exactly one email, subject counts leagues, opener counts updates.
    assert len(sent["email"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot update · 2 leagues"
    assert "Autopilot made 2 updates across 2 leagues." in mail["text"]
    # A section per league: name lead, then the league's own lines.
    assert "Josh Allen's Twitter" in mail["text"]
    assert "The Gridiron" in mail["text"]
    assert "Autopilot set your lineup in Josh Allen's Twitter" in mail["text"]
    assert "Autopilot set your lineup in The Gridiron" in mail["text"]
    assert mail["text"].count("Start Player rb3 over Player rb1") == 2
    # Exactly one push, bare title, first league's page as the URL.
    assert len(sent["push"]) == 1
    push = sent["push"][0]
    assert push["title"] == "Autopilot"
    assert push["body"].splitlines()[0] == (
        "Autopilot made 2 updates across 2 leagues: "
        "Josh Allen's Twitter, The Gridiron.")
    assert "Josh Allen's Twitter:" in push["body"]
    assert "The Gridiron:" in push["body"]
    assert push["url"] == f"/espn/{SEASON}/{LEAGUE}/autopilot"
    # Bell keeps one entry per league, each with its own page URL.
    assert len(sent["inbox"]) == 2
    by_league = {e["league_id"]: e for e in sent["inbox"]}
    assert set(by_league) == {LEAGUE, OTHER_LEAGUE}
    for league, entry in by_league.items():
        assert entry["title"] == f"Autopilot · {NAMES[league]}"
        assert entry["url"] == f"/espn/{SEASON}/{league}/autopilot"
        assert entry["league_name"] == NAMES[league]
        assert "Start Player rb3 over Player rb1" in entry["body"]


def test_digest_email_excludes_league_with_email_off(sent, monkeypatch):
    def _settings(account_id, platform, league_id, season):
        if str(league_id) == LEAGUE:
            return {"notify_push": True, "notify_email": False}
        return {"notify_push": True, "notify_email": True}

    monkeypatch.setattr(notify.store, "get_settings", _settings)
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    # Push still digests both leagues into one broadcast.
    assert len(sent["push"]) == 1
    assert sent["push"][0]["title"] == "Autopilot"
    assert "Josh Allen's Twitter" in sent["push"][0]["body"]
    assert "The Gridiron" in sent["push"][0]["body"]
    # Email carries only the email-enabled league, in its own frame.
    assert len(sent["email"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot set your lineup · The Gridiron"
    assert "Josh Allen's Twitter" not in mail["text"]
    # Both leagues still land in the bell inbox.
    assert len(sent["inbox"]) == 2


def test_digest_push_excludes_league_with_push_off(sent, monkeypatch):
    def _settings(account_id, platform, league_id, season):
        if str(league_id) == LEAGUE:
            return {"notify_push": False, "notify_email": True}
        return {"notify_push": True, "notify_email": True}

    monkeypatch.setattr(notify.store, "get_settings", _settings)
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    notify.flush_queued_notifications()
    # Email still digests both leagues into one message.
    assert len(sent["email"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot update · 2 leagues"
    assert "Josh Allen's Twitter" in mail["text"]
    assert "The Gridiron" in mail["text"]
    # Push carries only the push-enabled league, in its own frame.
    assert len(sent["push"]) == 1
    push = sent["push"][0]
    assert push["title"] == "Autopilot · The Gridiron"
    assert push["url"] == f"/espn/{SEASON}/{OTHER_LEAGUE}/autopilot"
    assert len(sent["inbox"]) == 2


def test_two_accounts_flush_as_two_separate_digests(sent):
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.notify_execution(
        ACCOUNT + 1, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    summary = notify.flush_queued_notifications()
    assert summary == {"groups": 2, "items": 2}
    assert len(sent["email"]) == 2 and len(sent["push"]) == 2
    subjects = {mail["subject"] for mail in sent["email"]}
    assert subjects == {
        "Autopilot set your lineup · Josh Allen's Twitter",
        "Autopilot set your lineup · The Gridiron",
    }
    assert len(sent["inbox"]) == 2
    assert sent["queue"] == []


def test_digest_compiles_multiple_items_per_league(sent):
    notify.notify_execution(ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    notify.notify_cascade_event(
        ACCOUNT, "espn", LEAGUE, SEASON, "added", week=13, slot="TE",
        target_name="Pat Freiermuth", attempts=[], targets=TARGETS)
    notify.notify_execution(
        ACCOUNT, "espn", OTHER_LEAGUE, SEASON, EXECUTED, PLAN)
    summary = notify.flush_queued_notifications()
    assert summary == {"groups": 1, "items": 3}
    assert len(sent["email"]) == 1 and len(sent["push"]) == 1
    mail = sent["email"][0]
    assert mail["subject"] == "Autopilot update · 2 leagues"
    assert "Autopilot made 3 updates across 2 leagues." in mail["text"]
    assert "Autopilot set your lineup in Josh Allen's Twitter" in mail["text"]
    assert "Autopilot added Pat Freiermuth" in mail["text"]
    assert "Autopilot set your lineup in The Gridiron" in mail["text"]
    assert len(sent["inbox"]) == 2
    assert sent["queue"] == []
