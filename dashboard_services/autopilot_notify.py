"""Autopilot notifications: push + email on executed and failed moves.

Events (Phase 1 plan Step 6):
- A run executed moves: what moved, and that it was verified by re-read.
- A run failed (ESPN rejection, verification mismatch, superseded plan,
  revalidation failures): the reason, verbatim from the execute result.
- A scheduled Approve run queued a plan with moves waiting.
- The missed-run watchdog found an Auto league whose scheduled window
  closed with no run at all (autopilot_watchdog): the needs-attention
  frame, naming the window, with Run now as the remedy.
- Waiver cascade events (Phase 1.5, autopilot_cascade): a claim was
  placed, a free agent was added, a claim was won, a claim missed and
  the cascade moved to its next target, the cascade ran out of
  targets, or the cascade stopped on a rejection or a guardrail.
  Routine progress uses its own subjects; running out of targets and
  stopping use the needs-attention frame.

Channels are gated by the league's stored per-league preferences
(autopilot_store settings notify_push / notify_email; both default on,
Kaedon's 2026-11-24 decision), and by the account-wide Autopilot
Alerts toggle in Notification Settings (push prefs key "autopilot",
default on): when that master toggle is off, _send and _queue both
no-op, so no push, email, queue entry or bell entry is produced. Push goes through the existing account
broadcast in utils.push_notifications; email through utils.email to the
account's own address. Every dispatched event also lands once in the
account's notifications bell inbox (record_user_notification, type
"autopilot", league named), so a user with no push subscription still
has an in-app trace; when both channels are off in settings, no inbox
entry is recorded either.

Every message names its league (the stored user_leagues display name):
an account can run Autopilot on several leagues, and a notification
that does not say which league moved is useless. Copy frames (Kaedon's
2026-11-29 direction): push titles are "Autopilot · <League Name>";
execution emails are "Autopilot set your lineup · <League Name>" and
open "Autopilot set your lineup in <League Name> for Week <n>.";
Approve-waiting emails are "Autopilot moves waiting · <League Name>".
The per-move detail lines are unchanged and follow the lead line.
When the name cannot be resolved the frames drop the league name
rather than blocking the notification.

Batching (Kaedon's 2026-12-04 direction): routine reports are not
sent one action at a time. A clean lineup execution and a filled
coverage gap QUEUE in autopilot_store's notify queue and flush as one
compiled summary at the end of an Autopilot cron pass
(flush_queued_notifications). The flush compiles per account across
all of the account's leagues (Kaedon, 2026-12-25): one email and one
push per account per flush, with a section per league in the body,
while the bell inbox still records one entry per league. A single
league flushes exactly as before (a lone item keeps its original
frame; several items compile under "Autopilot update · <League>").
Only action-needed events dispatch immediately: failed moves,
needs-attention runs, rejections and verification failures, an
exhausted or stopped cascade, a missed scheduled run, and Approve
moves-waiting (a request, not a report). Inside a cascade,
intermediate steps never notify at all: a placed claim and a missed
claim send nothing, and the one summary at resolution compiles every
target tried and the one that landed.

Nothing in here may fail an execution: every send is wrapped, failures
are logged, and the functions return a small report instead of raising.
"""
from __future__ import annotations

import html
import logging
import os
from typing import Any, Dict, List, Optional

from dashboard_services import autopilot_store as store

logger = logging.getLogger(__name__)


def _page_url(platform, season, league_id) -> str:
    return f"/{platform}/{season}/{league_id}/autopilot"


def _absolute_page_url(platform, season, league_id) -> str:
    """Absolute Autopilot-page URL for the email CTA (push keeps the
    relative path). Same base rule as utils.email._base_url."""
    base = (os.environ.get("SITE_BASE_URL")
            or "https://brfantasyfootball.com").rstrip("/")
    return f"{base}{_page_url(platform, season, league_id)}"


def _group_label(plan: Dict[str, Any], index: int) -> str:
    """Human label for one swap group: 'Start A over B'."""
    swaps = (plan or {}).get("swaps") or []
    if index is None or index >= len(swaps):
        return "Lineup move"
    group = swaps[index]
    if group.get("kind") == "ir":
        names = ", ".join(
            str(e.get("name") or "a player") for e in group.get("ir") or [])
        return f"Move {names} to IR" if names else "Move a player to IR"
    ins = ", ".join(str(e.get("name") or "a player") for e in group.get("in") or [])
    outs = ", ".join(str(e.get("name") or "a player") for e in group.get("out") or [])
    if ins and outs:
        return f"Start {ins} over {outs}"
    if ins:
        return f"Start {ins}"
    if outs:
        return f"Bench {outs}"
    return "Lineup move"


def _league_name(account_id, platform, league_id) -> str:
    """The stored display name for this league, or "" when unknown.

    Reads the user_leagues record via accounts.get_saved_league_name
    (no provider fetch). Never raises: a missing name must not block
    or fail a notification.
    """
    try:
        from dashboard_services.accounts import get_saved_league_name

        return str(
            get_saved_league_name(account_id, platform, league_id) or ""
        ).strip()
    except Exception:
        logger.debug("autopilot notify: league name lookup failed", exc_info=True)
        return ""


def _push_title(league_name: str) -> str:
    """Push title: 'Autopilot · <League Name>' (bare 'Autopilot' fallback)."""
    return f"Autopilot · {league_name}" if league_name else "Autopilot"


def _moves_word(count: int) -> str:
    return "move" if count == 1 else "moves"


def _week(plan: Dict[str, Any]) -> Optional[int]:
    """The plan's scoring period, which for ESPN is the NFL week."""
    try:
        week = int((plan or {}).get("scoring_period"))
    except (TypeError, ValueError):
        return None
    return week if week > 0 else None


def _gap_line(gap: Dict[str, Any]) -> str:
    """One coverage-gap notification line with its ranked targets."""
    slot = str(gap.get("slot") or "a slot")
    starter = str(gap.get("starter_name") or "")
    if gap.get("reason") == "bye" and starter:
        what = f"{starter} is on bye"
    elif gap.get("reason") == "no_game" and starter:
        what = f"{starter} has no game this week"
    else:
        what = "the slot is empty"
    line = (
        f"Coverage gap at {slot}: {what}, and no rostered player "
        "can fill the slot."
    )
    targets = gap.get("targets") or []
    if targets:
        names = ", ".join(
            f"{t.get('name') or 'a player'} ({float(t['score']):.1f})"
            if isinstance(t.get("score"), (int, float))
            else str(t.get("name") or "a player")
            for t in targets
        )
        line += f" Top pickup targets: {names}."
    return line


def _swap_delta(plan: Dict[str, Any], index) -> Optional[float]:
    swaps = (plan or {}).get("swaps") or []
    if index is None or index >= len(swaps):
        return None
    delta = swaps[index].get("delta")
    return float(delta) if isinstance(delta, (int, float)) else None


def _account_email(account_id) -> Optional[str]:
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            row = conn.execute(
                "SELECT email FROM accounts WHERE id = %s", (int(account_id),)
            ).fetchone()
        if row:
            return str(row["email"] or "").strip() or None
    except Exception:
        logger.debug("autopilot notify: account email lookup failed", exc_info=True)
    return None


def _autopilot_alerts_enabled(account_id) -> bool:
    """Global master gate from Notification Settings (prefs["autopilot"]).

    The per-league settings (notify_push / notify_email) still own the
    per-channel choice for a league; this is the account-wide switch
    added to Notification Settings, default ON so existing users see
    no change. When it is off, nothing dispatches and nothing is
    recorded in the bell inbox. Never raises: a lookup failure keeps
    today's behavior.
    """
    try:
        from utils.push_notifications import account_notif_enabled

        return account_notif_enabled(str(account_id), "autopilot")
    except Exception:
        logger.debug("autopilot notify: master gate lookup failed",
                     exc_info=True)
        return True


def _dispatch_push(account_id, push_title, push_lines, url,
                   league_id, platform) -> bool:
    """Send one account push broadcast. Never raises."""
    try:
        from utils.push_notifications import _broadcast_account

        sent = _broadcast_account(
            str(account_id), push_title, "\n".join(push_lines), url,
            tag="autopilot", league_id=str(league_id),
            platform=str(platform),
        )
        return bool(sent)
    except Exception:
        logger.warning("autopilot push failed", exc_info=True)
        return False


def _dispatch_email(account_id, platform, league_id, season,
                    email_subject, email_opener, email_lines,
                    league_name="") -> bool:
    """Send one Autopilot email through email_shell. Never raises.

    The CTA and the plain-text page link point at the given league's
    Autopilot page; the digest sender passes its first league. The
    headline drops a trailing " · <League>" from the subject (the
    kicker already names the league); a digest subject naming a
    league count keeps its full headline with league_name "".
    """
    try:
        email = _account_email(account_id)
        if not email:
            return False
        from utils.email import send_email

        from utils.digest import email_shell

        rows = "".join(
            f'<tr><td class="em-row" style="padding:11px 8px 11px 0;'
            f'font-size:14px;color:#122d4b;line-height:1.45;'
            f'text-align:left;border-bottom:1px solid #e6ebf2;'
            f'vertical-align:top;">{html.escape(line)}</td></tr>'
            for line in email_lines
        )
        table = (
            '<table role="presentation" width="100%" cellpadding="0" '
            'cellspacing="0" style="border-collapse:collapse;'
            f'margin-top:10px;">{rows}</table>'
            if rows else ""
        )
        opener_html = (
            f'<p class="em-t" style="margin:14px 0 0;font-size:15px;'
            f'color:#122d4b;line-height:1.6;">'
            f"{html.escape(email_opener)}</p>"
            if email_opener else ""
        )
        inner = (
            f"{opener_html}{table}"
            f'<p class="em-t2" style="margin:14px 0 0;font-size:13px;'
            f'color:#64748b;line-height:1.6;">Details and the full '
            f"audit log are on your Autopilot page.</p>"
        )
        headline = email_subject
        if league_name and headline.endswith(f" \u00b7 {league_name}"):
            headline = headline[: -len(f" \u00b7 {league_name}")]
        body_html = email_shell(
            inner,
            subtitle=email_subject,
            headline=headline,
            kicker=(
                f"Autopilot \u00b7 {league_name}"
                if league_name else "Autopilot"
            ),
            dash_url=_absolute_page_url(platform, season, league_id),
            cta_label="Open Autopilot",
            footer_kind="autopilot",
            preheader=email_opener or email_subject,
        )
        text_parts = [email_subject]
        if email_opener:
            text_parts.append(email_opener)
        text_parts.append("\n".join(email_lines))
        text_parts.append(
            "Autopilot page: "
            + _absolute_page_url(platform, season, league_id))
        result = send_email(
            email,
            email_subject,
            body_html,
            text="\n\n".join(text_parts),
            tags=["autopilot"],
        )
        return bool(getattr(result, "ok", False))
    except Exception:
        logger.warning("autopilot email failed", exc_info=True)
        return False


def _record_bell(account_id, push_title, push_lines, url,
                 league_id, league_name="") -> None:
    """Record one bell inbox entry mirroring the push frame."""
    try:
        from utils.push_notifications import record_user_notification

        record_user_notification(
            str(account_id), "autopilot", push_title,
            "\n".join(push_lines), url,
            league_id=str(league_id), league_name=league_name,
        )
    except Exception:
        logger.warning("autopilot inbox record failed", exc_info=True)


def _send(account_id, platform, league_id, season, settings,
          push_title, push_lines, email_subject, email_opener,
          email_lines, league_name="") -> Dict[str, Any]:
    """Dispatch one notification over the enabled channels. Never raises.

    Push and email carry different frames (see module docstring): the
    push gets its own title and lead line; the email gets its own
    subject and an opening sentence, then the shared detail lines and
    the standing Autopilot-page call to action. When at least one
    channel is enabled in settings the event is also recorded once in
    the account's bell inbox, mirroring the push frame; when both are
    off, nothing is recorded.
    """
    report = {"push": False, "email": False}
    if not _autopilot_alerts_enabled(account_id):
        return report
    url = _page_url(platform, season, league_id)
    if settings.get("notify_push", True):
        report["push"] = _dispatch_push(
            account_id, push_title, push_lines, url, league_id, platform)
    if settings.get("notify_email", True):
        report["email"] = _dispatch_email(
            account_id, platform, league_id, season, email_subject,
            email_opener, email_lines, league_name=league_name)
    if settings.get("notify_push", True) or settings.get("notify_email", True):
        _record_bell(
            account_id, push_title, push_lines, url, league_id,
            league_name=league_name)
    return report


def _queue(account_id, platform, league_id, season, settings, kind,
           push_title, push_lines, email_subject, email_opener,
           email_lines, league_name="") -> Dict[str, Any]:
    """Queue one routine report for the compiled summary. Never raises.

    The stored payload is exactly the frame an immediate send would
    have used, so a lone queued item flushes with its original copy;
    several items compile into the account's summary at flush time
    (per league when the account queued one league, as one digest
    across leagues when it queued several).
    When both channels are off in settings nothing is queued (and, as
    with _send, no inbox entry is recorded either).
    """
    report = {"push": False, "email": False, "queued": False}
    if not _autopilot_alerts_enabled(account_id):
        return report
    if not (settings.get("notify_push", True)
            or settings.get("notify_email", True)):
        return report
    try:
        store.queue_notification(
            account_id, platform, league_id, season, kind, {
                "push_title": push_title,
                "push_lines": list(push_lines),
                "email_subject": email_subject,
                "email_opener": email_opener,
                "email_lines": list(email_lines),
                "league_name": league_name,
            })
        report["queued"] = True
    except Exception:
        logger.warning("autopilot notify queue failed", exc_info=True)
    return report


def _compile_league_frames(payloads, league_name):
    """Compile one league's queued payloads into send frames.

    Returns (push_title, push_lines, email_subject, email_opener,
    email_lines). A lone payload keeps its original frame; several
    compile into one summary (subject "Autopilot update · <League>",
    each item's lead as a section over its detail lines), exactly the
    frames the per-league flush has always produced.
    """
    first = payloads[0]
    if len(payloads) == 1:
        return (
            first.get("push_title") or _push_title(league_name),
            first.get("push_lines") or [],
            first.get("email_subject") or "Autopilot update",
            first.get("email_opener") or "",
            first.get("email_lines") or [],
        )
    push_lines: List[str] = []
    email_lines: List[str] = []
    for payload in payloads:
        lines = payload.get("push_lines") or []
        if lines:
            push_lines.append(lines[0])
            push_lines.extend(f"  {line}" for line in lines[1:])
        elines = payload.get("email_lines") or []
        lead = (payload.get("email_opener")
                or (lines[0] if lines else ""))
        if lead:
            email_lines.append(lead)
        email_lines.extend(elines)
    subject = (
        f"Autopilot update · {league_name}"
        if league_name else "Autopilot update")
    opener = (
        f"Autopilot made {len(payloads)} updates in {league_name}."
        if league_name
        else f"Autopilot made {len(payloads)} updates.")
    return (_push_title(league_name), push_lines, subject, opener,
            email_lines)


def _section_lines(payloads) -> List[str]:
    """One league's digest section body: each item's lead, then its
    detail lines, in queue order."""
    lines: List[str] = []
    for payload in payloads:
        push_lines = payload.get("push_lines") or []
        lead = (payload.get("email_opener")
                or (push_lines[0] if push_lines else ""))
        if lead:
            lines.append(lead)
        lines.extend(payload.get("email_lines") or [])
    return lines


def _flush_account_digest(account_id, league_groups) -> None:
    """Dispatch one account's multi-league queue as a single digest.

    Exactly one push and one email per account, compiled from the
    leagues whose per-league settings enable that channel (a league
    with only one channel on still appears in that channel's digest
    and, when a channel ends up with a single league, that channel
    keeps the league's own compiled frame). The bell inbox still
    records one entry per league, with that league's compiled push
    lines and its own Autopilot page URL, so the per-league trace is
    not lost. Never raises.
    """
    if not _autopilot_alerts_enabled(account_id):
        return
    entries = []
    for (platform, league_id, season), items in league_groups.items():
        settings = store.get_settings(
            account_id, platform, league_id, season)
        payloads = [it.get("payload") or {} for it in items]
        league_name = payloads[0].get("league_name") or ""
        frames = _compile_league_frames(payloads, league_name)
        entries.append({
            "platform": platform, "league_id": league_id,
            "season": season, "settings": settings,
            "payloads": payloads, "league_name": league_name,
            "push_title": frames[0], "push_lines": frames[1],
            "email_subject": frames[2], "email_opener": frames[3],
            "email_lines": frames[4],
            "section_lines": _section_lines(payloads),
            "url": _page_url(platform, season, league_id),
        })
    for entry in entries:
        settings = entry["settings"]
        if settings.get("notify_push", True) \
                or settings.get("notify_email", True):
            _record_bell(
                account_id, _push_title(entry["league_name"]),
                entry["push_lines"], entry["url"], entry["league_id"],
                league_name=entry["league_name"])
    push_entries = [
        e for e in entries if e["settings"].get("notify_push", True)]
    if len(push_entries) == 1:
        entry = push_entries[0]
        _dispatch_push(
            account_id, entry["push_title"], entry["push_lines"],
            entry["url"], entry["league_id"], entry["platform"])
    elif len(push_entries) > 1:
        total = sum(len(e["payloads"]) for e in push_entries)
        names = [e["league_name"] for e in push_entries
                 if e["league_name"]]
        lead = (
            f"Autopilot made {total} updates across "
            f"{len(push_entries)} leagues")
        lead += f": {', '.join(names)}." if names else "."
        body_lines = [lead]
        for entry in push_entries:
            body_lines.append(
                f"{entry['league_name']}:" if entry["league_name"]
                else "League:")
            body_lines.extend(
                f"  {line}" for line in entry["push_lines"])
        first = push_entries[0]
        _dispatch_push(
            account_id, "Autopilot", body_lines, first["url"],
            first["league_id"], first["platform"])
    email_entries = [
        e for e in entries if e["settings"].get("notify_email", True)]
    if len(email_entries) == 1:
        entry = email_entries[0]
        _dispatch_email(
            account_id, entry["platform"], entry["league_id"],
            entry["season"], entry["email_subject"],
            entry["email_opener"], entry["email_lines"],
            league_name=entry["league_name"])
    elif len(email_entries) > 1:
        total = sum(len(e["payloads"]) for e in email_entries)
        subject = f"Autopilot update · {len(email_entries)} leagues"
        opener = (
            f"Autopilot made {total} updates across "
            f"{len(email_entries)} leagues.")
        email_lines: List[str] = []
        for entry in email_entries:
            email_lines.append(
                entry["league_name"] or "Another league")
            email_lines.extend(entry["section_lines"])
        first = email_entries[0]
        _dispatch_email(
            account_id, first["platform"], first["league_id"],
            first["season"], subject, opener, email_lines,
            league_name="")


def flush_queued_notifications() -> Dict[str, Any]:
    """Deliver every queued routine report, compiled per account.

    Called at the end of each Autopilot cron pass. Accounts with a
    single queued league flush exactly as an immediate send would
    have delivered them, just batched (see _compile_league_frames).
    Accounts with several queued leagues get the account digest (see
    _flush_account_digest): one email and one push across all their
    leagues, with the bell inbox still recording one entry per
    league. Queue rows are deleted once their account group has been
    dispatched. Never raises.
    """
    summary = {"groups": 0, "items": 0}
    try:
        rows = store.list_queued_notifications()
    except Exception:
        logger.warning("autopilot notify flush: queue read failed",
                       exc_info=True)
        return summary
    accounts: Dict[Any, List[Dict[str, Any]]] = {}
    for row in rows or []:
        accounts.setdefault(row.get("account_id"), []).append(row)
    for account_id, account_rows in accounts.items():
        try:
            league_groups: Dict[Any, List[Dict[str, Any]]] = {}
            for row in account_rows:
                key = (row.get("platform"), row.get("league_id"),
                       row.get("season"))
                league_groups.setdefault(key, []).append(row)
            if len(league_groups) == 1:
                (platform, league_id, season), items = next(
                    iter(league_groups.items()))
                settings = store.get_settings(
                    account_id, platform, league_id, season)
                payloads = [it.get("payload") or {} for it in items]
                league_name = payloads[0].get("league_name") or ""
                frames = _compile_league_frames(payloads, league_name)
                _send(
                    account_id, platform, league_id, season, settings,
                    frames[0], frames[1], frames[2], frames[3],
                    frames[4], league_name=league_name,
                )
            else:
                _flush_account_digest(account_id, league_groups)
            store.delete_queued_notifications(
                [it.get("id") for it in account_rows])
            summary["groups"] += 1
            summary["items"] += len(account_rows)
        except Exception:
            logger.warning("autopilot notify flush: group failed",
                           exc_info=True)
    return summary



def notify_execution(account_id, platform, league_id, season,
                     result: Dict[str, Any], plan: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    """Notify after an execute_plan run (manual Accept or scheduled Auto).

    Silent when nothing executed, nothing failed, and nothing needs
    attention. Coverage gaps on an Auto-mode plan (a starting slot no
    rostered player can fill) always report too, with their ranked
    pickup targets, even when the run had no moves at all. Informational skips (a move overtaken by a kickoff or a
    status change: outcomes "skipped_locked" / "skipped_status") are
    never failures: on their own they send nothing at all, and when a
    run also executed moves they appear as plain "Not applied" lines
    under the normal title. The one exception is the executor's
    ``needs_attention`` flag (a starter still starting who cannot
    play, with no valid replacement): that always sends, titled as
    needing attention when nothing executed. Never raises.
    """
    try:
        groups = (result or {}).get("groups") or []
        executed = [g for g in groups if g.get("outcome") == "executed"]
        applied = [g for g in groups if g.get("outcome") == "already_applied"]
        failed = [g for g in groups if g.get("outcome") == "failed"]
        info_skips = [
            g for g in groups
            if g.get("outcome") in ("skipped_locked", "skipped_status")
        ]
        needs_attention = bool((result or {}).get("needs_attention"))
        status = (result or {}).get("status")
        # Coverage gaps (Auto runs only): a starting slot no rostered
        # player can fill is reported with its ranked pickup targets
        # instead of the run silently starting a zero. Approve-mode
        # plans carry the same gaps, but there they render in the
        # page queue and never force a notification.
        gap_lines: List[str] = []
        if (plan or {}).get("mode") == "auto":
            for gap in (plan or {}).get("coverage_gaps") or []:
                gap_lines.append(_gap_line(gap))
        if not executed and not failed and not needs_attention \
                and not gap_lines and status not in (
                    "rejected", "verification_failed",
                ):
            return {"push": False, "email": False, "sent": False}
        settings = store.get_settings(account_id, platform, league_id, season)
        plan = plan or {}
        lines: List[str] = []
        for g in executed:
            lines.append(
                f"{_group_label(plan, g.get('index'))}. "
                "Executed and verified by re-reading your roster."
            )
        for g in applied:
            lines.append(
                f"{_group_label(plan, g.get('index'))}. "
                "Already in place; no write was needed."
            )
        for g in info_skips:
            detail = g.get("detail") or "The move no longer applies."
            lines.append(f"{_group_label(plan, g.get('index'))}. Not applied: {detail}")
        for g in failed:
            detail = g.get("detail") or "The move failed."
            lines.append(f"{_group_label(plan, g.get('index'))}. Failed: {detail}")
        lines.extend(gap_lines)
        if status == "rejected" and not failed and result.get("detail"):
            lines.append(f"ESPN rejected the lineup write: {result['detail']}")
        if status == "verification_failed":
            lines.append(
                "The write was accepted but verification failed, so this "
                "league's Autopilot is paused. Check the Autopilot page."
            )
        if needs_attention:
            names = ", ".join(
                str(n) for n in (result.get("stale_starters") or [])
            ) or "A starter"
            lines.append(
                f"{names} is still starting but cannot play, and no "
                "valid replacement was available. Check the Autopilot page."
            )
        league_name = _league_name(account_id, platform, league_id)
        week = _week(plan)
        week_clause = f" for Week {week}" if week else ""
        made = executed + applied
        if made:
            deltas = [
                d for d in (_swap_delta(plan, g.get("index")) for g in made)
                if d is not None
            ]
            delta_clause = f", {sum(deltas):+.1f} pts projected" if deltas else ""
            if failed:
                lead = (
                    f"Lineup updated{week_clause}: "
                    f"{len(made)} {_moves_word(len(made))} made{delta_clause}; "
                    f"{len(failed)} {_moves_word(len(failed))} "
                    f"need{'s' if len(failed) == 1 else ''} your attention."
                )
            else:
                verified = " Verified on ESPN." if executed else ""
                lead = (
                    f"Lineup set{week_clause}: "
                    f"{len(made)} {_moves_word(len(made))}{delta_clause}."
                    f"{verified}"
                )
            push_lines = [lead] + lines
            subject = (
                f"Autopilot set your lineup · {league_name}"
                if league_name else "Autopilot set your lineup"
            )
            in_clause = f" in {league_name}" if league_name else ""
            opener = f"Autopilot set your lineup{in_clause}{week_clause}."
        else:
            push_lines = ["A move needs your attention."] + lines
            subject = (
                f"Autopilot needs your attention · {league_name}"
                if league_name else "Autopilot needs your attention"
            )
            opener = (
                f"Autopilot hit a problem in {league_name}."
                if league_name
                else "Autopilot hit a problem during a lineup run."
            )
        if status == "executed" and made and not failed \
                and not needs_attention and not gap_lines:
            # Routine report: a fully clean lineup set is not worth
            # an instant email per run (Kaedon, 2026-12-04). Queue it
            # for the compiled account summary at the next cron
            # flush. Anything partial (even an informational lock
            # skip) still sends immediately, like every other
            # action-needed frame.
            report = _queue(
                account_id, platform, league_id, season, settings,
                "execution", _push_title(league_name), push_lines,
                subject, opener, lines, league_name=league_name,
            )
            report["sent"] = bool(report.get("queued"))
            return report
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), push_lines, subject, opener, lines,
            league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_execution failed", exc_info=True)
        return {"push": False, "email": False, "sent": False}


def notify_plan_waiting(account_id, platform, league_id, season,
                        plan: Dict[str, Any]) -> Dict[str, Any]:
    """Notify that a scheduled Approve run queued moves. Never raises."""
    try:
        swaps = (plan or {}).get("swaps") or []
        if not swaps:
            return {"push": False, "email": False, "sent": False}
        settings = store.get_settings(account_id, platform, league_id, season)
        lines = [
            f"{_group_label(plan, i)} (+{g.get('delta'):.1f} start score)"
            if isinstance(g.get("delta"), (int, float))
            and g.get("kind") != "ir"
            else _group_label(plan, i)
            for i, g in enumerate(swaps)
        ]
        league_name = _league_name(account_id, platform, league_id)
        count = len(swaps)
        word = _moves_word(count)
        lead = (
            f"{count} lineup {word} "
            f"{'is' if count == 1 else 'are'} ready for your approval."
        )
        subject = (
            f"Autopilot moves waiting · {league_name}"
            if league_name else "Autopilot moves waiting"
        )
        opener = (
            f"Autopilot has {count} lineup {word} ready in {league_name}."
            if league_name
            else f"Autopilot has {count} lineup {word} ready for your approval."
        )
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), [lead] + lines, subject, opener, lines,
            league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_plan_waiting failed", exc_info=True)
        return {"push": False, "email": False, "sent": False}


_ATTEMPT_LABELS = {
    "claim_failed": "the waiver claim missed at processing",
    "unavailable": "no longer available when Autopilot reached him",
    "below_bar": "did not clear the bar against the player he would "
                 "have replaced",
    "rejected": "ESPN rejected the move",
}


def _attempt_lines(attempts, targets, got_name=None) -> List[str]:
    """Compile a cascade's attempt history into summary lines.

    One line per target that was tried and did not land, in the order
    Autopilot tried them. Placed claims are intermediate steps, not
    outcomes, so they never appear; the target that landed is the
    summary's headline, not a line. Names resolve through the
    cascade's target list.
    """
    names = {}
    for target in targets or []:
        try:
            names[int(target.get("player_id"))] = target.get("name")
        except (TypeError, ValueError):
            continue
    lines: List[str] = []
    seen = set()
    for attempt in attempts or []:
        outcome = attempt.get("outcome")
        if outcome not in _ATTEMPT_LABELS:
            continue
        target_id = attempt.get("target_id")
        name = names.get(target_id) if target_id is not None else None
        name = name or attempt.get("target_name") or "A target"
        if got_name and name == got_name:
            continue
        key = (target_id, outcome)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"Tried {name}: {_ATTEMPT_LABELS[outcome]}.")
    return lines


def notify_cascade_event(account_id, platform, league_id, season, event, *,
                         week=None, slot=None, target_name=None,
                         drop_name=None, reason=None, process_label=None,
                         attempts=None, targets=None,
                         next_target_name=None) -> Dict[str, Any]:
    """Tell the owner how a waiver cascade resolved. Never raises.

    Notification policy (Kaedon, 2026-12-04): intermediate steps
    never notify. A placed claim and a missed claim ("failed_next")
    send nothing at all: the cascade advances to the next target on
    its own, and a "we missed Darren Waller" email is pointless.

    - "won" / "added" (the gap is filled): a routine report, queued
      for the compiled account summary. When earlier targets were
      tried first, the summary compiles them: every target tried, in
      order, and the one who landed.
    - "exhausted" / "stopped": the cascade needs the owner, so these
      dispatch immediately, with the full attempt list compiled in.
    """
    report = {"push": False, "email": False, "sent": False}
    if event in ("placed", "failed_next"):
        return report
    try:
        settings = store.get_settings(
            account_id, platform, league_id, season)
        league_name = _league_name(account_id, platform, league_id)
        slot_label = slot or "coverage"
        tried = _attempt_lines(attempts, targets, got_name=target_name)
        if event == "won":
            lead = (
                f"Autopilot's waiver claim won {target_name} for your "
                f"{slot_label} slot in Week {week}."
            )
            lines = tried + (
                [f"Dropped {drop_name} to make room."]
                if drop_name else []
            )
            subject = (
                f"Autopilot won {target_name} · {league_name}"
                if league_name else f"Autopilot won {target_name}"
            )
            return _queue(
                account_id, platform, league_id, season, settings,
                "cascade_filled", _push_title(league_name), [lead] + lines,
                subject, lead, lines, league_name=league_name,
            ) | {"sent": False}
        if event == "added":
            lead = (
                f"Autopilot added {target_name} for your {slot_label} "
                f"slot in Week {week}."
            )
            lines = tried + (
                [f"Dropped {drop_name} to make room."]
                if drop_name else []
            )
            subject = (
                f"Autopilot added {target_name} · {league_name}"
                if league_name else f"Autopilot added {target_name}"
            )
            return _queue(
                account_id, platform, league_id, season, settings,
                "cascade_filled", _push_title(league_name), [lead] + lines,
                subject, lead, lines, league_name=league_name,
            ) | {"sent": False}
        if event == "exhausted":
            lead = (
                f"Autopilot could not fill your {slot_label} slot in "
                f"Week {week}: every target on the list was tried."
            )
            lines = tried + [
                "The slot is still open. Pick a player yourself or "
                "add targets on the Autopilot page."
            ]
            subject = (
                f"Autopilot needs attention · {league_name}"
                if league_name else "Autopilot needs attention"
            )
        elif event == "stopped":
            lead = (
                f"Autopilot stopped working on your {slot_label} "
                f"slot in Week {week}."
            )
            lines = tried + ([reason] if reason else [])
            subject = (
                f"Autopilot needs attention · {league_name}"
                if league_name else "Autopilot needs attention"
            )
        else:
            return report
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), [lead] + lines, subject, lead,
            lines, league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_cascade_event failed", exc_info=True)
        return report


def notify_missed_run(account_id, platform, league_id, season,
                      window_label: str, week: Optional[int] = None
                      ) -> Dict[str, Any]:
    """Notify that a scheduled Auto window closed with no run at all.

    Sent by the missed-run watchdog (autopilot_watchdog), at most once
    per (league, window): the watchdog claims the window in the store
    before calling this. Uses the needs-attention frame: push title
    "Autopilot · <League Name>", subject "Autopilot needs your
    attention · <League Name>". ``window_label`` is the window's start
    in Eastern, e.g. "Sunday 11:30 AM ET". Never raises.
    """
    try:
        settings = store.get_settings(account_id, platform, league_id, season)
        league_name = _league_name(account_id, platform, league_id)
        week_clause = f" for Week {week}" if week else ""
        lead = (
            f"The {window_label} window run never happened{week_clause}, "
            "so your lineup was not set."
        )
        lines = [
            "Run now is available on the league's Autopilot page.",
        ]
        subject = (
            f"Autopilot needs your attention · {league_name}"
            if league_name else "Autopilot needs your attention"
        )
        opener = (
            f"Autopilot missed a scheduled run in {league_name}."
            if league_name
            else "Autopilot missed a scheduled run."
        )
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), [lead] + lines, subject, opener, lines,
            league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_missed_run failed", exc_info=True)
        return {"push": False, "email": False, "sent": False}
