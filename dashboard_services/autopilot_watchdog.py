"""Autopilot missed-run watchdog.

The scheduler (autopilot_schedule) due-gates every cron firing
against the week's real slate, but nothing checked the other
direction: that a window which closed actually produced a run for
every Auto league. On 2026-11-29 The Gridiron ran fine while
Josh Allen's Twitter (Auto) never ran at all, and the owner found
out from his lineup, not from Autopilot.

run_watchdog() closes that gap. It is invoked by the
POST /api/cron/autopilot hook right after each scheduled pass (see
routes/autopilot_bp), and can also be invoked standalone:

    python -c "from dashboard_services.autopilot_watchdog import run_watchdog; print(run_watchdog())"

For every league in mode Auto it looks at the slate-derived windows
(autopilot_schedule.due_windows: the single source of truth for
window math, reused here, never forked) whose first kickoff has
passed by at least WATCHDOG_GRACE. A league counts as MISSED for a
window when the scheduler's own served check
(autopilot_schedule._window_served, which for Auto leagues counts
only plans that reached execution, including failed ones) finds no
run recorded since the window opened.

On a miss the owner is notified ONCE per (league, window) through
autopilot_notify.notify_missed_run: the window is first claimed in
autopilot_store (autopilot_watchdog_notices, append-only, unique per
league + window), and only the claimer notifies, so a second pass
over the same window can never re-send.

Deliberately NOT misses:
- Approve leagues: waiting on the owner is the design, not a failure.
- Paused leagues and accounts with the kill switch on.
- Leagues that no longer pass autopilot_access (the scheduler skips
  them silently too).
- Windows still inside their grace period, and any window when the
  slate cannot be loaded: the watchdog fails QUIET (no notification,
  no crash), the mirror of the scheduler's fail-open. A false
  "you missed a run" alarm would be worse than a silent pass here,
  because the owner would go hunting for a failure that never
  happened.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from dashboard_services import (
    autopilot_notify,
    autopilot_preview,
    autopilot_schedule as sched,
    autopilot_store as store,
)

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

#: A window counts as closed this long after its first kickoff. The
#: scheduler serves a window until that kickoff; the grace absorbs a
#: late firing or a slow pass that started inside the window, so the
#: watchdog only calls a window missed once no in-flight run could
#: still land.
WATCHDOG_GRACE = timedelta(minutes=20)

#: Closed windows older than this are history, not news: if the
#: watchdog itself was down for days, a stale miss from a locked
#: week helps nobody. Four days still spans the widest game week:
#: Thanksgiving's Wednesday 20:00 kickoff sits 3 days 17 hours
#: before the Sunday window closes, and each window is in practice
#: checked at the first firing after it closes.
MISSED_LOOKBACK = timedelta(days=4)


def _as_utc(now: Optional[datetime]) -> datetime:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def window_label(window: Dict[str, Any]) -> str:
    """The window's start in Eastern, e.g. "Sunday 11:30 AM ET"."""
    start_et = window["start"].astimezone(ET)
    return f"{start_et.strftime('%A')} {start_et.strftime('%-I:%M %p')} ET"


def _closed_windows(now: datetime,
                    rows: Optional[List[dict]]) -> List[Dict[str, Any]]:
    """Slate-derived windows whose first kickoff closed at least
    WATCHDOG_GRACE ago and no more than MISSED_LOOKBACK ago."""
    games = sched._parse_games(rows)
    horizon_lo = now - MISSED_LOOKBACK - timedelta(days=7)
    keys = {
        (g["season"], g["week"]) for g in games
        if horizon_lo <= g["kickoff"] <= now
    }
    out: List[Dict[str, Any]] = []
    for season, week in sorted(keys):
        for w in sched.due_windows(season, week, rows=rows):
            if now - MISSED_LOOKBACK <= w["kickoff"] <= now - WATCHDOG_GRACE:
                out.append(w)
    out.sort(key=lambda w: w["start"])
    return out


def _auto_candidates() -> List[Dict[str, Any]]:
    """Candidate leagues (mode not Off) from the scheduler's source;
    the per-league settings check below narrows to Auto only."""
    return sched._candidate_leagues()


def run_watchdog(*, now: Optional[datetime] = None,
                 rows: Optional[List[dict]] = None) -> Dict[str, Any]:
    """One watchdog pass over every Auto league. Never raises.

    Returns a summary dict: checked (Auto leagues examined), served,
    missed, notified, already_notified, skipped (not Auto / paused /
    kill-switched / no access / unreadable), slate_unavailable, and
    per-league details.
    """
    summary: Dict[str, Any] = {
        "checked": 0, "served": 0, "missed": 0, "notified": 0,
        "already_notified": 0, "skipped": 0, "slate_unavailable": False,
        "details": [],
    }
    now = _as_utc(now)
    if rows is None:
        rows = sched._schedule_rows()
    if not rows:
        # Fail quiet: without the slate there are no windows to check
        # against, and guessing would invent misses.
        summary["slate_unavailable"] = True
        return summary
    try:
        windows = _closed_windows(now, rows)
    except Exception:
        logger.warning("autopilot watchdog: window computation failed",
                       exc_info=True)
        summary["slate_unavailable"] = True
        return summary
    if not windows:
        return summary
    windows_by_season: Dict[int, List[Dict[str, Any]]] = {}
    for w in windows:
        windows_by_season.setdefault(int(w["season"]), []).append(w)
    try:
        candidates = _auto_candidates()
    except Exception:
        logger.warning("autopilot watchdog: candidate query failed",
                       exc_info=True)
        return summary
    kill_by_account: Dict[Any, bool] = {}
    for cand in candidates:
        account_id = cand["account_id"]
        platform = cand["platform"]
        league_id = cand["league_id"]
        season = cand["season"]
        league_windows = windows_by_season.get(int(season)) or []
        if not league_windows:
            continue
        detail: Dict[str, Any] = {"league_id": league_id}
        try:
            settings = store.get_settings(
                account_id, platform, league_id, season)
        except Exception:
            logger.debug("autopilot watchdog: settings unreadable",
                         exc_info=True)
            summary["skipped"] += 1
            detail["outcome"] = "skipped"
            summary["details"].append(detail)
            continue
        # Only Auto leagues can miss a run. Approve leagues wait on
        # the owner by design; Off leagues never run.
        if str(settings.get("mode") or "off") != "auto":
            summary["skipped"] += 1
            detail["outcome"] = "not_auto"
            summary["details"].append(detail)
            continue
        if settings.get("paused"):
            summary["skipped"] += 1
            detail["outcome"] = "paused"
            summary["details"].append(detail)
            continue
        if account_id not in kill_by_account:
            try:
                kill_by_account[account_id] = bool(
                    store.get_kill_switch(account_id))
            except Exception:
                kill_by_account[account_id] = False
        if kill_by_account[account_id]:
            summary["skipped"] += 1
            detail["outcome"] = "kill_switch"
            summary["details"].append(detail)
            continue
        try:
            has_access = autopilot_preview.autopilot_access(
                account_id, platform, league_id, season)
        except Exception:
            has_access = False
        if not has_access:
            summary["skipped"] += 1
            detail["outcome"] = "no_access"
            summary["details"].append(detail)
            continue
        summary["checked"] += 1
        missed_labels: List[str] = []
        for window in league_windows:
            week = int(window["week"])
            if sched._window_served(
                    account_id, platform, league_id, season, window):
                summary["served"] += 1
                continue
            summary["missed"] += 1
            label = window_label(window)
            missed_labels.append(label)
            try:
                if store.watchdog_notice_exists(
                        account_id, platform, league_id, season, week,
                        window["start"]):
                    summary["already_notified"] += 1
                    continue
                if not store.claim_watchdog_notice(
                        account_id, platform, league_id, season, week,
                        window["start"]):
                    # Lost the claim race: another pass owns it.
                    summary["already_notified"] += 1
                    continue
            except Exception:
                # Without the dedup record a notification could
                # repeat on the next pass; skip this window quietly
                # rather than risk spamming the owner.
                logger.warning(
                    "autopilot watchdog: notice claim failed for %s",
                    league_id, exc_info=True)
                continue
            autopilot_notify.notify_missed_run(
                account_id, platform, league_id, season, label,
                week=week,
            )
            summary["notified"] += 1
        detail["outcome"] = "missed" if missed_labels else "served"
        if missed_labels:
            detail["windows"] = missed_labels
        summary["details"].append(detail)
    return summary
