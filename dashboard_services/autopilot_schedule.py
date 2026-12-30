"""Autopilot scheduled runs (Phase 1 plan Step 7).

One entry point, run_scheduled_runs(), invoked by the
POST /api/cron/autopilot hook on the web service (triggered by the
Render cron services via scripts/trigger_autopilot.py). The web
service is where the ESPN credentials, VAPID keys, and email config
live, so the work runs there, not in the cron container.

Per league with stored Autopilot settings and mode not Off:
- Access is re-checked through autopilot_access (PRO + usable league);
  anything else is skipped silently (it renders no surface either).
- A fresh plan is built from the live roster.
- Auto leagues: the plan executes in full through autopilot_execute
  (the run is the authorization; every guardrail re-checks live).
- Approve leagues: the plan stays queued and the owner is notified
  that moves are waiting.

Off / paused / kill-switched leagues are skipped by the plan builder
and executor themselves; this runner only routes outcomes and fires
notifications. A failure in one league never stops the others.

Schedule awareness
------------------
Run windows are derived from the week's REAL NFL slate (the nflverse
schedule rows the site already loads through
dashboard_services.nfl_game_data), not from two fixed clock times:

- Kickoffs are grouped into clusters: games starting within
  CLUSTER_GAP (2h) of each other share one window.
- A cluster's window opens RUN_LEAD (60 minutes) before its first
  kickoff, so the pass sees final inactives and still lands before
  lock. Two anchors keep their familiar times when they land close
  enough to a cluster's first kickoff (within ANCHOR_SNAP): the
  Thursday-evening pass and the Sunday late-morning pass, which are
  the legacy Render cron anchors in RUN_WINDOWS_UTC.
- A later cluster on the same day needs no own window when an earlier
  window that day is within SAME_DAY_COVERAGE of its first kickoff
  (the Sunday afternoon games ride the late-morning pass, exactly as
  before).
- Sunday-night and Monday clusters never get their own window: the
  Sunday pass sets those players while they are still unlocked.

That is what makes holiday weeks work: Thanksgiving week gets a
Wednesday-evening window (the Wed 20:00 game), a Thursday 12:00 PM ET
window ahead of the 13:00 kickoff (not 19:00, after two kickoffs), the
familiar Thursday-evening window for the night game, and a Friday
14:00 window for the Black Friday game. An international Sunday gets
its own early window ahead of the 9:30 AM ET kickoff while the main
slate keeps the late-morning pass.

Due-gating: run_scheduled_runs() only runs a league when a window is
actually due (window opened, its first kickoff still ahead) and the
window has not already been served for that league (checked against
the stored plans, see _window_served). The Render cron services fire
at every candidate trigger time the windows can need; firings that
find nothing due are cheap no-ops. When the schedule data is
unavailable the gate fails OPEN (the pass runs, as it did before
slate-derived windows): a spurious pass is harmless because the plan
builder pins locked players, while a missed pass strands a lineup.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, time as _dtime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from dashboard_services import (
    autopilot_execute,
    autopilot_notify,
    autopilot_plan,
    autopilot_preview,
    autopilot_store as store,
)

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

#: The two legacy weekly run anchors, kept as the fallback when the
#: real slate cannot be loaded and as the snap targets that keep
#: normal weeks on their familiar times. They mirror the Render cron
#: services in render.yaml (autopilot-thu: "0 0 * * 5",
#: autopilot-sun: "30 16 * * 0"; Render schedules are UTC), so they are
#: anchored in UTC as (weekday, hour, minute) with Monday=0: Friday
#: 00:00 UTC is the Thursday-evening Eastern pass (19:00 EST /
#: 20:00 EDT) and Sunday 16:30 UTC is the Sunday Eastern pass
#: (11:30 EST / 12:30 EDT).
RUN_WINDOWS_UTC = ((4, 0, 0), (6, 16, 30))

#: A slate-derived window opens this long before its cluster's first
#: kickoff: late enough to see the final inactive lists (published
#: ~90 minutes before kickoff is too early to act on for the early
#: games; 60 minutes is the working compromise the schedule has
#: always used), early enough to finish before lock.
RUN_LEAD = timedelta(minutes=60)

#: Kickoffs this close together are one cluster and share a window
#: (the Sunday 13:00 slate; the 16:05/16:25 wave is the next cluster).
CLUSTER_GAP = timedelta(hours=2)

#: A cluster needs no own window when an earlier window the same day
#: opens within this long before its first kickoff (the Sunday
#: afternoon wave rides the late-morning pass; Thanksgiving's 16:30
#: game rides the noon pass).
SAME_DAY_COVERAGE = timedelta(hours=5)

#: A legacy anchor replaces a cluster's derived window when it opens
#: within this long before the cluster's first kickoff, so normal
#: weeks keep the familiar Thursday-evening / Sunday late-morning
#: times instead of drifting to kickoff-minus-60.
ANCHOR_SNAP = timedelta(minutes=120)


# ---------------------------------------------------------------------------
# The real slate (nflverse rows via nfl_game_data)
# ---------------------------------------------------------------------------

def _schedule_rows() -> List[dict]:
    """All nflverse schedule rows, [] when unavailable. Never raises."""
    try:
        from dashboard_services import nfl_game_data

        return nfl_game_data._nflverse_games_rows() or []
    except Exception:
        logger.debug("autopilot schedule rows unavailable", exc_info=True)
        return []


def _parse_games(rows: Optional[List[dict]] = None) -> List[Dict[str, Any]]:
    """Regular-season games from schedule rows as ET kickoffs.

    nflverse ``gameday`` is the local (Eastern) game date and
    ``gametime`` the Eastern wall-clock kickoff, so the pair parses
    directly in ET. Rows without a usable date/time are skipped.
    """
    if rows is None:
        rows = _schedule_rows()
    games: List[Dict[str, Any]] = []
    for row in rows or []:
        if str(row.get("game_type") or "").upper() != "REG":
            continue
        gameday = str(row.get("gameday") or "").strip()
        gametime = str(row.get("gametime") or "").strip()
        if not gameday or not gametime:
            continue
        try:
            kickoff = datetime.strptime(
                f"{gameday} {gametime}", "%Y-%m-%d %H:%M"
            ).replace(tzinfo=ET)
            season = int(float(str(row.get("season") or 0)))
            week = int(float(str(row.get("week") or 0)))
        except (TypeError, ValueError):
            continue
        if not season or not week:
            continue
        games.append({
            "season": season, "week": week, "kickoff": kickoff,
            "home": str(row.get("home_team") or "").strip(),
            "away": str(row.get("away_team") or "").strip(),
        })
    return games


def week_kickoffs(season: int, week: int,
                  rows: Optional[List[dict]] = None) -> List[datetime]:
    """Sorted ET kickoff instants for one regular-season week."""
    return sorted(
        g["kickoff"] for g in _parse_games(rows)
        if g["season"] == int(season) and g["week"] == int(week)
    )


def kickoffs_by_team(season: int, week: int,
                     rows: Optional[List[dict]] = None) -> Dict[str, datetime]:
    """{canonical team code: ET kickoff} for one week.

    Team codes are canonicalized with utils.nfl.norm_sched_team (the
    same normalization the start-score bundles and matchup tables
    use), so nflverse codes (LA, WSH, JAC) and site codes (LAR, WAS,
    JAX) meet in the middle. Empty when the slate is unavailable:
    callers must treat "no kickoff known" as "not schedule-locked",
    never as locked.
    """
    try:
        from utils.nfl import norm_sched_team
    except Exception:
        def norm_sched_team(t):  # type: ignore[misc]
            return str(t or "").upper().strip()

    out: Dict[str, datetime] = {}
    for g in _parse_games(rows):
        if g["season"] != int(season) or g["week"] != int(week):
            continue
        for team in (g["home"], g["away"]):
            code = norm_sched_team(team)
            if code:
                out[code] = g["kickoff"]
    return out


def schedule_locked_teams(season: int, week: int, now: datetime,
                          rows: Optional[List[dict]] = None) -> set:
    """Canonical team codes whose game has kicked off by ``now``."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return {
        team for team, kickoff in kickoffs_by_team(season, week, rows=rows).items()
        if kickoff <= now
    }


#: A week's kickoff map only supports "this team has no game this
#: week" reasoning when it covers at least this many teams. A thinner
#: map means the slate load is partial (or the fixture tiny), and a
#: team's absence must then be read as "unknown", never as a bye: a
#: postponed-out-of-the-week game and a corrupt slate load look
#: identical below this line, and only one of them may zero a player.
MIN_SLATE_TEAMS = 16


def slate_is_complete(kickoffs: Optional[Dict[str, datetime]]) -> bool:
    """True when a kickoff map is full enough to reason about absence."""
    return len(kickoffs or {}) >= MIN_SLATE_TEAMS


# ---------------------------------------------------------------------------
# Due windows derived from the slate
# ---------------------------------------------------------------------------

def _clusters(kickoffs: List[datetime]) -> List[List[datetime]]:
    clusters: List[List[datetime]] = []
    for ko in sorted(kickoffs):
        if clusters and ko - clusters[-1][-1] <= CLUSTER_GAP:
            clusters[-1].append(ko)
        else:
            clusters.append([ko])
    return clusters


def _legacy_anchor_for(kickoff: datetime) -> Optional[datetime]:
    """The legacy anchor instant for a Thursday / Sunday kickoff date.

    Thursday clusters anchor to Friday 00:00 UTC (19:00 EST /
    20:00 EDT Thursday evening); Sunday clusters to Sunday 16:30 UTC
    (11:30 EST / 12:30 EDT). Other weekdays have no anchor.
    """
    day = kickoff.date()
    if kickoff.weekday() == 3:  # Thursday
        return datetime.combine(
            day + timedelta(days=1), _dtime(0, 0), tzinfo=timezone.utc
        ).astimezone(ET)
    if kickoff.weekday() == 6:  # Sunday
        return datetime.combine(
            day, _dtime(16, 30), tzinfo=timezone.utc
        ).astimezone(ET)
    return None


def _due_windows_for_games(games: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Due windows for one (season, week) game's list. See the module
    docstring for the rules; each window is
    {"start", "kickoff", "season", "week"} with ET datetimes, where
    "kickoff" is the first kickoff the window serves."""
    if not games:
        return []
    season = games[0]["season"]
    week = games[0]["week"]
    windows: List[Dict[str, Any]] = []
    for cluster in _clusters([g["kickoff"] for g in games]):
        first = cluster[0]
        # Sunday-night and Monday clusters never get their own window:
        # the Sunday pass sets those players while they are unlocked.
        if first.weekday() == 0:  # Monday
            continue
        if first.weekday() == 6 and first.hour >= 18:  # Sunday night
            continue
        anchor = _legacy_anchor_for(first)
        if anchor is not None and first - ANCHOR_SNAP <= anchor < first:
            if all(w["start"] != anchor for w in windows):
                windows.append({
                    "start": anchor, "kickoff": first,
                    "season": season, "week": week,
                })
            continue
        covered = any(
            w["start"].date() == first.date()
            and w["start"] < first
            and first - w["start"] <= SAME_DAY_COVERAGE
            for w in windows
        )
        if covered:
            continue
        windows.append({
            "start": first - RUN_LEAD, "kickoff": first,
            "season": season, "week": week,
        })
    windows.sort(key=lambda w: w["start"])
    return windows


def due_windows(season: int, week: int,
                rows: Optional[List[dict]] = None) -> List[Dict[str, Any]]:
    """Slate-derived due windows for one regular-season week."""
    games = [
        g for g in _parse_games(rows)
        if g["season"] == int(season) and g["week"] == int(week)
    ]
    return _due_windows_for_games(games)


def _upcoming_windows(now: datetime,
                      rows: Optional[List[dict]] = None) -> List[Dict[str, Any]]:
    """Due windows for every week with a kickoff near ``now``."""
    games = _parse_games(rows)
    horizon_lo = now - timedelta(days=1)
    horizon_hi = now + timedelta(days=14)
    keys = {
        (g["season"], g["week"]) for g in games
        if horizon_lo <= g["kickoff"] <= horizon_hi
    }
    out: List[Dict[str, Any]] = []
    for season, week in sorted(keys):
        out.extend(_due_windows_for_games([
            g for g in games if g["season"] == season and g["week"] == week
        ]))
    out.sort(key=lambda w: w["start"])
    return out


def due_window_for(season: int, now: Optional[datetime] = None,
                   rows: Optional[List[dict]] = None) -> Optional[Dict[str, Any]]:
    """The window due right now for a season, or None.

    A window is due from its start until the first kickoff it serves:
    a late firing inside that span still runs; once the kickoff has
    passed the window's players are locked and the next window owns
    the rest of the week.
    """
    now = _as_utc(now)
    for w in _upcoming_windows(now, rows=rows):
        if w["season"] != int(season):
            continue
        if w["start"] <= now < w["kickoff"]:
            return w
    return None


# ---------------------------------------------------------------------------
# Next run (slate-derived; legacy anchors as the fallback)
# ---------------------------------------------------------------------------

def _as_utc(now: Optional[datetime]) -> datetime:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _legacy_next_run_after(now: datetime) -> datetime:
    best: Optional[datetime] = None
    for weekday, hh, mm in RUN_WINDOWS_UTC:
        cand = datetime.combine(
            now.date(), _dtime(hh, mm), tzinfo=timezone.utc
        ) + timedelta(days=(weekday - now.weekday()) % 7)
        if cand <= now:
            cand += timedelta(days=7)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best.astimezone(ET)


def next_run_after(now: Optional[datetime] = None,
                   rows: Optional[List[dict]] = None) -> datetime:
    """The next scheduled run instant after ``now``, in Eastern time.

    Slate-derived when the week's real schedule is available (a
    currently-due window counts: it is the run about to happen);
    the legacy anchors answer when no slate can be loaded or the
    season is over.
    """
    now = _as_utc(now)
    try:
        future = [
            w for w in _upcoming_windows(now, rows=rows)
            if w["kickoff"] > now
        ]
    except Exception:
        logger.debug("autopilot next-run slate lookup failed", exc_info=True)
        future = []
    if future:
        return min(future, key=lambda w: w["start"])["start"].astimezone(ET)
    return _legacy_next_run_after(now)


def next_run_label(now: Optional[datetime] = None,
                   rows: Optional[List[dict]] = None) -> str:
    """User-facing next-run label, e.g. "Tomorrow, Thu 7:00 PM ET",
    "Today, Thu 12:00 PM ET", or "Sun, Nov 30 · 11:30 AM ET"."""
    nxt = next_run_after(now, rows=rows)
    now_et = _as_utc(now).astimezone(ET)
    time_s = nxt.strftime("%-I:%M %p")
    day_s = nxt.strftime("%a")
    days = (nxt.date() - now_et.date()).days
    if days == 0:
        return f"Today, {day_s} {time_s} ET"
    if days == 1:
        return f"Tomorrow, {day_s} {time_s} ET"
    return f"{day_s}, {nxt.strftime('%b')} {nxt.day} · {time_s} ET"


def next_run_label_short(now: Optional[datetime] = None,
                         rows: Optional[List[dict]] = None) -> str:
    """The My Leagues card's concise next-run label: day + time only
    ("Thu 7:00 PM"). The full label's Today/Tomorrow wording, date
    and ET suffix are dropped -- the card line reads
    "Autopilot · Auto · Thu 7:00 PM" (Kaedon, 2026-12-30). The
    Autopilot page keeps the full label; this is card-only."""
    nxt = next_run_after(now, rows=rows)
    return f"{nxt.strftime('%a')} {nxt.strftime('%-I:%M %p')}"


# ---------------------------------------------------------------------------
# Per-league overlap lock: a scheduled pass and a manual "Run now" for
# the same league never run at once. Non-blocking: the second caller
# gets an "already_running" outcome instead of queueing up behind a
# full plan build.
# ---------------------------------------------------------------------------

_LEAGUE_LOCKS: Dict[tuple, threading.Lock] = {}
_LEAGUE_LOCKS_GUARD = threading.Lock()


def _league_key(account_id, platform, league_id, season) -> tuple:
    return (account_id, str(platform or "").lower(), str(league_id),
            int(season))


def _league_lock(key: tuple) -> threading.Lock:
    with _LEAGUE_LOCKS_GUARD:
        lock = _LEAGUE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LEAGUE_LOCKS[key] = lock
        return lock


def _candidate_leagues() -> List[Dict[str, Any]]:
    """Every stored-settings league whose mode is not Off."""
    store.init_autopilot_tables()
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        rows = conn.execute(
            """SELECT account_id, platform, league_id, season
               FROM autopilot_settings WHERE mode <> 'off'
               ORDER BY account_id, league_id"""
        ).fetchall()
    return [dict(r) for r in rows or []]


def _window_served(account_id, platform, league_id, season,
                   window: Dict[str, Any]) -> bool:
    """Has this due window already been served for this league?

    Answered from the stored plans (no parallel tracking): a plan
    built at or after the window opened, for the window's week. For
    Auto leagues only a plan that reached execution counts (a plan
    the owner merely viewed being built on the page must not suppress
    the scheduled execution); for Approve leagues any plan built in
    the window counts, because the pass's whole job is to build,
    queue, and notify once. Any store failure answers False (fail
    open: run the pass).
    """
    try:
        settings = store.get_settings(account_id, platform, league_id, season)
        mode = str(settings.get("mode") or "off")
        if mode == "auto":
            statuses: Optional[tuple] = (
                "executed", "partial", "failed", "already_applied")
        else:
            statuses = None
        return store.plan_exists_since(
            account_id, platform, league_id, season,
            int(window["week"]), window["start"], statuses=statuses,
        )
    except Exception:
        logger.debug("autopilot served check failed", exc_info=True)
        return False


def run_league_pass(
    account_id, platform, league_id, season,
    *, transport: Optional[Any] = None,
) -> Dict[str, Any]:
    """One Autopilot pass for a single league: the exact code path the
    cron runs, shared with the page's "Run now" action.

    Builds a fresh plan, then follows the league's stored mode: Auto
    executes through autopilot_execute and notifies; Approve stores
    the plan and notifies that moves are waiting. After the lineup
    handling, the league's waiver-cascade step runs off the plan
    built here (seed from its coverage gaps + work live cascades;
    see autopilot_cascade.run_league_cascade), so a manual Run now
    works the waiver wire too, not just the next scheduled evening
    pass. Returns an outcome dict; never raises. Outcomes:
    "executed", "queued", "no_moves", "already_running",
    "no_access", "off", a build_plan status ("paused",
    "kill_switch", ...), or "error".
    """
    lock = _league_lock(_league_key(account_id, platform, league_id, season))
    if not lock.acquire(blocking=False):
        return {"outcome": "already_running", "league_id": str(league_id)}
    try:
        if not autopilot_preview.autopilot_access(
            account_id, platform, league_id, season
        ):
            return {"outcome": "no_access", "league_id": str(league_id)}
        settings = store.get_settings(account_id, platform, league_id, season)
        if str(settings.get("mode") or "off") == "off":
            return {"outcome": "off", "league_id": str(league_id)}
        built = autopilot_plan.build_plan(
            account_id, platform, league_id, season, transport=transport
        )
        status = built.get("status")
        if status not in ("planned", "no_moves"):
            return {"outcome": status, "league_id": str(league_id)}
        plan = built.get("plan") or {}

        def _with_cascade(outcome, cascade_plan=None):
            """Run the league's waiver-cascade step after the lineup
            handling, seeded from the plan this pass built. It runs
            after execution on purpose: a pickup changes the roster,
            and the executor's snapshot guard would supersede the
            plan this pass just executed if the add landed first.
            The step re-checks every gate itself (Off, paused, kill
            switch and waivers-off all no-op), and a cascade failure
            never changes the lineup outcome."""
            try:
                from dashboard_services import autopilot_cascade

                step = autopilot_cascade.run_league_cascade(
                    account_id, platform, league_id, season,
                    transport=transport,
                    plan=cascade_plan if cascade_plan is not None else plan,
                )
                counts = {
                    key: step.get(key, 0)
                    for key in ("seeded", "placed", "filled",
                                "advanced", "stopped")
                }
                if any(counts.values()):
                    outcome["cascade"] = counts
                if step.get("waivers_off"):
                    # An Auto league with waivers off: the cascade
                    # step recorded the needs-attention audit line;
                    # carry the flag on the run outcome so the run is
                    # never reported as a silent clean pass.
                    outcome["waivers_off"] = True
            except Exception:
                logger.warning(
                    "autopilot schedule: cascade step failed for "
                    "league %s", league_id, exc_info=True)
            return outcome

        swaps = plan.get("swaps") or []
        if not swaps:
            # No moves, but an Auto league can still have a hole the
            # run could not fill: report the coverage gaps rather
            # than letting the week start a silent zero.
            gaps = plan.get("coverage_gaps") or []
            outcome = {"outcome": "no_moves", "league_id": str(league_id)}
            if settings["mode"] == "auto" and gaps:
                autopilot_notify.notify_execution(
                    account_id, platform, league_id, season,
                    {"status": "no_moves", "groups": []}, plan,
                )
                outcome["gaps"] = len(gaps)
            outcome = _with_cascade(outcome)
            if settings["mode"] == "auto" and plan.get("id"):
                # The pass ran and the lineup was already optimal:
                # record the plan as served so the scheduler and the
                # watchdog count this window as run. Only the pass
                # marks it, and only after the cascade step; a plan
                # the owner merely viewed being built on the page
                # stays 'open' and never counts as served for an
                # Auto league.
                try:
                    store.set_plan_status(plan["id"], "already_applied")
                except Exception:
                    logger.warning(
                        "autopilot schedule: could not mark no-moves "
                        "plan served for league %s", league_id,
                        exc_info=True)
            return outcome
        if settings["mode"] == "auto":
            result = autopilot_execute.execute_plan(
                account_id, platform, league_id, season, plan["id"],
                transport=transport,
            )
            # A stale plan may have been replanned inside the executor;
            # group labels must come from the plan that actually ran.
            autopilot_notify.notify_execution(
                account_id, platform, league_id, season, result,
                result.get("plan") or plan,
            )
            return _with_cascade({
                "outcome": "executed", "league_id": str(league_id),
                "swaps": len(swaps), "result_status": result.get("status"),
            }, cascade_plan=result.get("plan") or plan)
        # approve: queue + tell the owner moves are waiting
        autopilot_notify.notify_plan_waiting(
            account_id, platform, league_id, season, plan
        )
        return _with_cascade({
            "outcome": "queued", "league_id": str(league_id),
            "swaps": len(swaps),
        })
    except Exception:
        logger.warning(
            "autopilot schedule: league %s failed", league_id, exc_info=True
        )
        return {"outcome": "error", "league_id": str(league_id)}
    finally:
        lock.release()


# ---------------------------------------------------------------------------
# Manual "Run all now" (the My Leagues bar): one pass for every league
# a single account has Autopilot on for.
# ---------------------------------------------------------------------------

def _account_candidates(account_id) -> List[Dict[str, Any]]:
    """One account's stored-settings leagues whose mode is not Off:
    the account-scoped form of _candidate_leagues (same source table,
    same mode filter)."""
    store.init_autopilot_tables()
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        rows = conn.execute(
            """SELECT account_id, platform, league_id, season
               FROM autopilot_settings
               WHERE account_id = %s AND mode <> 'off'
               ORDER BY platform, league_id""",
            (int(account_id),),
        ).fetchall()
    return [dict(r) for r in rows or []]


#: Skip reasons the Run all summary shows, keyed by run_league_pass /
#: build_plan outcome. A league landing here is reported skipped,
#: never forced; anything else that is not a "ran" outcome counts as
#: a failure.
_RUN_ALL_SKIP_REASONS = {
    "already_running": "already running",
    "paused": "paused",
    "kill_switch": "the kill switch is on",
    "lineups_disabled": "lineups are off",
    "off": "off",
}


def run_account_passes(
    account_id, *, transport: Optional[Any] = None,
) -> Dict[str, Any]:
    """One Autopilot pass for every league this account has it on
    for: the batch behind the My Leagues bar's "Run all now".

    Enumeration is the scheduler's own source (the stored settings
    rows with mode not Off) scoped to the acting account, then
    filtered through autopilot_access, so Off, Sleeper, Yahoo, and
    unusable leagues are excluded entirely, exactly as they are from
    every Autopilot surface. Each remaining league runs through
    run_league_pass itself, so the per-league lock, pause, and the
    kill switches keep their usual meaning: a locked, paused, or
    kill-switched league comes back skipped with that reason, never
    forced. Auto leagues execute; Approve leagues queue and notify.
    One league's failure never stops the rest. Returns counts plus a
    per-league result list; never raises.
    """
    summary: Dict[str, Any] = {
        "ran": 0, "skipped": 0, "failed": 0,
        "executed": 0, "queued": 0, "leagues": [],
    }
    try:
        candidates = _account_candidates(account_id)
    except Exception:
        logger.warning(
            "autopilot run-all: candidate query failed", exc_info=True)
        return summary
    for cand in candidates:
        platform = cand["platform"]
        league_id = cand["league_id"]
        season = cand["season"]
        try:
            if not autopilot_preview.autopilot_access(
                account_id, platform, league_id, season
            ):
                continue
        except Exception:
            continue
        entry: Dict[str, Any] = {
            "league_id": str(league_id), "platform": str(platform),
            "season": int(season),
            "name": autopilot_notify._league_name(
                account_id, platform, league_id),
            "status": "failed", "executed": 0, "queued": 0,
            "reason": "the run did not complete",
        }
        try:
            outcome = run_league_pass(
                account_id, platform, league_id, season,
                transport=transport)
        except Exception:
            logger.warning(
                "autopilot run-all: league %s failed",
                league_id, exc_info=True)
            outcome = {"outcome": "error"}
        o = outcome.get("outcome")
        entry["outcome"] = o
        if o == "no_access":
            # Enumeration already gated on access; a league that
            # lost it mid-flight is excluded, not reported.
            continue
        if o == "executed":
            entry["status"] = "ran"
            entry["executed"] = int(outcome.get("swaps") or 0)
            if outcome.get("result_status") is not None:
                entry["result_status"] = outcome["result_status"]
        elif o == "queued":
            entry["status"] = "ran"
            entry["queued"] = int(outcome.get("swaps") or 0)
        elif o == "no_moves":
            entry["status"] = "ran"
            if outcome.get("gaps"):
                entry["gaps"] = int(outcome["gaps"])
        elif o in _RUN_ALL_SKIP_REASONS:
            entry["status"] = "skipped"
            entry["reason"] = _RUN_ALL_SKIP_REASONS[o]
        # Anything else ("error", an unexpected build status) stays
        # a failure with the generic reason.
        if entry["status"] == "ran":
            entry.pop("reason", None)
        if outcome.get("cascade"):
            entry["cascade"] = outcome["cascade"]
        summary["leagues"].append(entry)
        summary[entry["status"]] += 1
        summary["executed"] += entry["executed"]
        summary["queued"] += entry["queued"]
    return summary


def run_scheduled_runs(
    *, now: Optional[datetime] = None,
    transport_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Run one scheduled pass over every enabled league.

    Due-gated against the slate-derived windows: a league runs only
    when a window for its season is due and not already served for
    that league (outcomes "not_due" / "already_served"); with no
    schedule data the gate fails open and every league runs, as
    before. Manual "Run now" never comes through here and is never
    gated.

    ``transport_factory`` (tests) maps (account_id, league_id, season)
    to an ESPN transport; production passes None and espn_writes builds
    the real transport from the acting account's stored credentials.
    Returns a summary dict; never raises.
    """
    summary: Dict[str, Any] = {
        "leagues": 0, "planned": 0, "executed": 0, "queued": 0,
        "skipped": 0, "errors": 0, "not_due": 0, "already_served": 0,
        "details": [],
    }
    now = _as_utc(now)
    try:
        rows = _schedule_rows()
    except Exception:
        rows = []
    try:
        candidates = _candidate_leagues()
    except Exception:
        logger.warning("autopilot schedule: candidate query failed", exc_info=True)
        summary["errors"] += 1
        return summary
    due_by_season: Dict[int, Optional[Dict[str, Any]]] = {}
    for cand in candidates:
        account_id = cand["account_id"]
        platform = cand["platform"]
        league_id = cand["league_id"]
        season = cand["season"]
        summary["leagues"] += 1
        if rows:
            if int(season) not in due_by_season:
                due_by_season[int(season)] = due_window_for(
                    int(season), now, rows=rows)
            window = due_by_season[int(season)]
            if window is None:
                summary["not_due"] += 1
                summary["skipped"] += 1
                summary["details"].append(
                    {"league_id": league_id, "outcome": "not_due"})
                continue
            if _window_served(account_id, platform, league_id, season, window):
                summary["already_served"] += 1
                summary["skipped"] += 1
                summary["details"].append(
                    {"league_id": league_id, "outcome": "already_served"})
                continue
            # Atomic claim before running: the served check above is
            # check-then-act, and two cron firings that land in the
            # same minute (autopilot-sun and autopilot-slate-weekend
            # both fire Sunday 16:30 UTC) run in different gunicorn
            # workers, where the endpoint's process-local lock cannot
            # exclude them. Both read "unserved", both executed and
            # both emailed the owner the identical lineup report on
            # 2026-12-27. The store claim is one atomic insert, so
            # exactly one pass serves the window; the loser counts as
            # already served. A claim failure fails open, like the
            # served check: a broken store must not stop lineups.
            claimed = False
            try:
                claimed = store.claim_window(
                    account_id, platform, league_id, season,
                    int(window["week"]), window["start"])
            except Exception:
                logger.debug(
                    "autopilot schedule: window claim failed",
                    exc_info=True)
                claimed = True
            if not claimed:
                summary["already_served"] += 1
                summary["skipped"] += 1
                summary["details"].append(
                    {"league_id": league_id, "outcome": "already_served"})
                continue
        transport = None
        if transport_factory is not None:
            transport = transport_factory(account_id, league_id, season)
        outcome = run_league_pass(
            account_id, platform, league_id, season, transport=transport
        )
        o = outcome.get("outcome")
        if rows and o not in ("executed", "queued", "no_moves"):
            # The pass did not serve the window (error, a gate refusal
            # such as paused / kill switch / no access, or an
            # in-process already_running whose own run is doing the
            # serving): hand the claim back so the next firing in this
            # window can retry. When rows is empty there is no window
            # and nothing was claimed.
            try:
                store.release_window_claim(
                    account_id, platform, league_id, season,
                    int(window["week"]), window["start"])
            except Exception:
                logger.debug(
                    "autopilot schedule: window claim release failed",
                    exc_info=True)
        detail: Dict[str, Any] = {"league_id": league_id, "outcome": o}
        if outcome.get("result_status") is not None:
            detail["result_status"] = outcome["result_status"]
        summary["details"].append(detail)
        if o == "executed":
            summary["planned"] += 1
            summary["executed"] += 1
        elif o == "queued":
            summary["planned"] += 1
            summary["queued"] += 1
        elif o == "error":
            summary["errors"] += 1
        elif o != "no_moves":
            summary["skipped"] += 1
    return summary
