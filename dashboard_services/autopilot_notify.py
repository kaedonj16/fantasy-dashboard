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
Kaedon's 2026-11-24 decision). Push goes through the existing account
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

Nothing in here may fail an execution: every send is wrapped, failures
are logged, and the functions return a small report instead of raising.
"""
from __future__ import annotations

import html
import logging
from typing import Any, Dict, List, Optional

from dashboard_services import autopilot_store as store

logger = logging.getLogger(__name__)


def _page_url(platform, season, league_id) -> str:
    return f"/{platform}/{season}/{league_id}/autopilot"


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
    url = _page_url(platform, season, league_id)
    if settings.get("notify_push", True):
        try:
            from utils.push_notifications import _broadcast_account

            sent = _broadcast_account(
                str(account_id), push_title, "\n".join(push_lines), url,
                tag="autopilot", league_id=str(league_id),
                platform=str(platform),
            )
            report["push"] = bool(sent)
        except Exception:
            logger.warning("autopilot push failed", exc_info=True)
    if settings.get("notify_email", True):
        try:
            email = _account_email(account_id)
            if email:
                from utils.email import send_email

                items = "".join(
                    f"<li>{html.escape(line)}</li>" for line in email_lines
                )
                opener_html = (
                    f"<p>{html.escape(email_opener)}</p>" if email_opener else ""
                )
                text_parts = [email_subject]
                if email_opener:
                    text_parts.append(email_opener)
                text_parts.append("\n".join(email_lines))
                result = send_email(
                    email,
                    email_subject,
                    f"{opener_html}"
                    f"<ul>{items}</ul>"
                    f"<p>Details and the full audit log are on your "
                    f"Autopilot page.</p>",
                    text="\n\n".join(text_parts),
                    tags=["autopilot"],
                )
                report["email"] = bool(getattr(result, "ok", False))
        except Exception:
            logger.warning("autopilot email failed", exc_info=True)
    if settings.get("notify_push", True) or settings.get("notify_email", True):
        try:
            from utils.push_notifications import record_user_notification

            record_user_notification(
                str(account_id), "autopilot", push_title,
                "\n".join(push_lines), url,
                league_id=str(league_id), league_name=league_name,
            )
        except Exception:
            logger.warning("autopilot inbox record failed", exc_info=True)
    return report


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


def notify_cascade_event(account_id, platform, league_id, season, event, *,
                         week: Optional[int] = None, slot: Optional[str] = None,
                         target_name: Optional[str] = None,
                         drop_name: Optional[str] = None,
                         process_label: Optional[str] = None,
                         next_target_name: Optional[str] = None,
                         reason: Optional[str] = None) -> Dict[str, Any]:
    """Notify one waiver-cascade event. Never raises.

    Events: "placed" (a WAIVER claim is in, awaiting processing),
    "added" (a free agent was picked up instantly), "won" (a placed
    claim processed into the roster), "failed_next" (a claim missed
    and the cascade advanced to its next target), "exhausted" (no
    targets left; the gap stays open), "stopped" (a rejection or a
    guardrail halted the cascade). Copy follows the standing frames:
    push title "Autopilot · <League Name>", progress events carry
    their own subjects, and exhausted / stopped use the
    needs-attention frame.
    """
    try:
        settings = store.get_settings(account_id, platform, league_id, season)
        league_name = _league_name(account_id, platform, league_id)
        week_clause = f" for Week {week}" if week else ""
        slot_label = slot or "a starting slot"
        target_label = target_name or "A player"
        drop_line = (
            f"Dropping {drop_name} to make room." if drop_name
            else "No drop was needed: the roster had room."
        )
        attention = event in ("exhausted", "stopped")
        if event == "placed":
            lead = (
                f"Waiver claim placed{week_clause}: {target_label} "
                f"for the {slot_label} gap."
            )
            lines = [drop_line]
            if process_label:
                lines.append(
                    f"The claim processes {process_label}. If it does "
                    "not go through, Autopilot moves to the next "
                    "target tomorrow evening."
                )
            subject = (
                f"Autopilot placed a waiver claim · {league_name}"
                if league_name else "Autopilot placed a waiver claim"
            )
            opener = (
                f"Autopilot placed a waiver claim in {league_name}{week_clause}."
                if league_name
                else f"Autopilot placed a waiver claim{week_clause}."
            )
        elif event == "added":
            lead = (
                f"Pickup added{week_clause}: {target_label} fills "
                f"the {slot_label} gap."
            )
            lines = [
                drop_line,
                "Added as a free agent and verified by re-reading "
                "your roster.",
            ]
            subject = (
                f"Autopilot added a player · {league_name}"
                if league_name else "Autopilot added a player"
            )
            opener = (
                f"Autopilot added a player in {league_name}{week_clause}."
                if league_name
                else f"Autopilot added a player{week_clause}."
            )
        elif event == "won":
            lead = (
                f"Waiver claim won{week_clause}: {target_label} is "
                "on your roster."
            )
            lines = [drop_line]
            subject = (
                f"Autopilot won a waiver claim · {league_name}"
                if league_name else "Autopilot won a waiver claim"
            )
            opener = (
                f"Autopilot won a waiver claim in {league_name}{week_clause}."
                if league_name
                else f"Autopilot won a waiver claim{week_clause}."
            )
        elif event == "failed_next":
            lead = (
                f"The waiver claim for {target_label} did not go "
                f"through{week_clause}."
            )
            lines = []
            if next_target_name:
                lines.append(
                    f"Next target for the {slot_label} gap: "
                    f"{next_target_name}. The cascade keeps working "
                    "the list until the spot is filled or the "
                    "targets run out."
                )
            subject = (
                f"Autopilot waiver claim missed · {league_name}"
                if league_name else "Autopilot waiver claim missed"
            )
            opener = (
                f"Autopilot's waiver claim missed in {league_name}{week_clause}."
                if league_name
                else f"Autopilot's waiver claim missed{week_clause}."
            )
        elif event == "exhausted":
            lead = "A move needs your attention."
            lines = [
                f"Autopilot ran out of pickup targets for the "
                f"{slot_label} gap{week_clause}, and the spot is "
                "still open. The ranked targets are on the league's "
                "Autopilot page if you want to claim one yourself."
            ]
            subject = (
                f"Autopilot needs your attention · {league_name}"
                if league_name else "Autopilot needs your attention"
            )
            opener = (
                f"Autopilot needs your attention in {league_name}."
                if league_name
                else "Autopilot needs your attention."
            )
        elif event == "stopped":
            lead = "A move needs your attention."
            lines = [
                f"Autopilot stopped working the {slot_label} "
                f"coverage gap{week_clause}: {reason or 'a guardrail stopped it.'}"
            ]
            subject = (
                f"Autopilot needs your attention · {league_name}"
                if league_name else "Autopilot needs your attention"
            )
            opener = (
                f"Autopilot needs your attention in {league_name}."
                if league_name
                else "Autopilot needs your attention."
            )
        else:
            return {"push": False, "email": False, "sent": False}
        if attention:
            push_lines = ["A move needs your attention."] + lines
        else:
            push_lines = [lead] + lines
        report = _send(
            account_id, platform, league_id, season, settings,
            _push_title(league_name), push_lines, subject, opener, lines,
            league_name=league_name,
        )
        report["sent"] = True
        return report
    except Exception:
        logger.warning("autopilot notify_cascade_event failed", exc_info=True)
        return {"push": False, "email": False, "sent": False}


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
