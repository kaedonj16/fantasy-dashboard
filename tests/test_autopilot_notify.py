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
    captured = {"push": [], "email": []}
    monkeypatch.setattr(
        notify.store, "get_settings",
        lambda *a: {"notify_push": True, "notify_email": True})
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
    return captured


def test_execution_notification_names_the_league(sent):
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    assert report["sent"] and report["push"] and report["email"]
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
    assert report["sent"] and report["push"] and report["email"]
    assert sent["push"][0]["title"] == "Autopilot"


def test_channel_failures_stay_isolated(sent, monkeypatch):
    def _boom(*a, **kw):
        raise RuntimeError("push down")

    monkeypatch.setattr("utils.push_notifications._broadcast_account", _boom)
    monkeypatch.setattr("utils.email.send_email", _boom)
    report = notify.notify_execution(
        ACCOUNT, "espn", LEAGUE, SEASON, EXECUTED, PLAN)
    assert report == {"push": False, "email": False, "sent": True}
