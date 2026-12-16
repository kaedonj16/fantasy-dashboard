"""Database retention maintenance (2026-12-16 audit follow-through).

The audit found several append-only tables with no pruning anywhere:
``player_value_history`` (daily snapshots forever), ``analytics_events``,
``player_injury_snapshots`` (append per capture), the ``injury_last_seen_*``
keys in ``app_state``, and ``rookie_profiles_snapshots`` (a full daily copy
of every prospect profile, while the only reader uses the latest snapshot
per player). Each function here is one bounded, fail-soft retention pass;
``run_daily_maintenance`` runs them all from the daily cron.

Design rules:
- Fail-soft: a maintenance failure must never fail the pipeline step that
  called it. Every function logs and returns the rows it deleted (0 on
  error).
- Semantics-preserving: value-history thinning keeps one canonical
  snapshot date per ISO week per source, so ``get_values_as_of`` (latest
  snapshot date <= target, then that date's rows) resolves exactly as
  before, with at most 7 days of extra staleness on dates older than the
  thinning horizon.
- The rookie-snapshot prune always keeps the latest snapshot per
  (draft_class_year, player_id) -- the only rows any reader uses -- plus
  every snapshot inside the recent window.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

VALUE_HISTORY_THIN_AFTER_DAYS = 120
ANALYTICS_RETENTION_DAYS = 90
ROOKIE_SNAPSHOT_KEEP_DAYS = 14


# ---------------------------------------------------------------------------
# player_value_history thinning
# ---------------------------------------------------------------------------

def plan_value_history_thinning(
    source_dates: Iterable[tuple[str, date]],
    *,
    today: date,
    thin_after_days: int = VALUE_HISTORY_THIN_AFTER_DAYS,
) -> list[tuple[str, date]]:
    """Decide which (source, as_of_date) snapshots weekly thinning deletes.

    Pure function. For each source, snapshot dates are grouped by ISO
    week; the latest date in each week is that week's canonical date and
    is always kept. Every other date older than the horizon is returned
    for deletion. Dates inside the horizon are never returned, and a
    week's canonical date is never returned even when it is old (an
    as-of lookup for that week must still land on a real snapshot).
    """
    horizon = today - timedelta(days=int(thin_after_days))
    by_source: dict[str, list[date]] = {}
    for source, snap_date in source_dates:
        by_source.setdefault(str(source), []).append(snap_date)

    doomed: list[tuple[str, date]] = []
    for source, dates in by_source.items():
        canonical_by_week: dict[tuple[int, int], date] = {}
        for snap_date in dates:
            iso = snap_date.isocalendar()
            week_key = (iso[0], iso[1])
            if week_key not in canonical_by_week or snap_date > canonical_by_week[week_key]:
                canonical_by_week[week_key] = snap_date
        canonical = set(canonical_by_week.values())
        # The source's earliest snapshot is always kept: without it, an
        # as-of lookup aimed at the first week would resolve to nothing
        # instead of the first snapshot (its week's canonical date falls
        # after the week's earliest days).
        canonical.add(min(dates))
        for snap_date in dates:
            if snap_date < horizon and snap_date not in canonical:
                doomed.append((source, snap_date))
    return sorted(doomed)


def thin_player_value_history(
    *,
    today: Optional[date] = None,
    thin_after_days: int = VALUE_HISTORY_THIN_AFTER_DAYS,
) -> int:
    """Thin player_value_history snapshots older than the horizon to one
    per ISO week per source. Returns rows deleted (0 on any failure)."""
    today = today or date.today()
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT source, as_of_date FROM player_value_history"
            ).fetchall()
            source_dates = [
                (
                    r["source"] if isinstance(r, dict) else r[0],
                    r["as_of_date"] if isinstance(r, dict) else r[1],
                )
                for r in (rows or [])
            ]
            doomed = plan_value_history_thinning(
                source_dates, today=today, thin_after_days=thin_after_days
            )
            deleted = 0
            with conn.cursor() as cur:
                for source, snap_date in doomed:
                    cur.execute(
                        "DELETE FROM player_value_history "
                        "WHERE source = %s AND as_of_date = %s",
                        (source, snap_date),
                    )
                    deleted += cur.rowcount or 0
            conn.commit()
            if deleted:
                logger.info(
                    "[db-maintenance] value history thinning deleted %d rows "
                    "across %d old snapshot dates",
                    deleted, len(doomed),
                )
            return deleted
    except Exception as exc:
        logger.warning("[db-maintenance] value history thinning failed: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# rookie_profiles_snapshots retention
# ---------------------------------------------------------------------------

def prune_rookie_profile_snapshots(
    *,
    keep_days: int = ROOKIE_SNAPSHOT_KEEP_DAYS,
    today: Optional[date] = None,
) -> int:
    """Keep the latest snapshot per (draft_class_year, player_id) plus all
    snapshots from the last ``keep_days`` days; delete the rest.

    The pipeline reader (``pipeline.py``) reads ``DISTINCT ON (player_id)
    ... ORDER BY snapshot_date DESC`` -- only the latest snapshot per
    player is ever used, so the latest is untouchable here.
    Returns rows deleted (0 on any failure).
    """
    today = today or date.today()
    cutoff = today - timedelta(days=int(keep_days))
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM rookie_profiles_snapshots s
                    WHERE s.snapshot_date < %s
                      AND s.snapshot_date < (
                          SELECT MAX(s2.snapshot_date)
                          FROM rookie_profiles_snapshots s2
                          WHERE s2.draft_class_year = s.draft_class_year
                            AND s2.player_id = s.player_id
                      )
                    """,
                    (cutoff,),
                )
                deleted = cur.rowcount or 0
            conn.commit()
            if deleted:
                logger.info(
                    "[db-maintenance] rookie snapshot prune deleted %d rows",
                    deleted,
                )
            return deleted
    except Exception as exc:
        logger.warning("[db-maintenance] rookie snapshot prune failed: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Small retentions
# ---------------------------------------------------------------------------

def prune_analytics_events(
    *,
    retention_days: int = ANALYTICS_RETENTION_DAYS,
) -> int:
    """Delete analytics_events older than the retention window. Every
    reader windows at <= 12 weeks, so 90 days loses nothing served.
    Returns rows deleted (0 on any failure)."""
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM analytics_events "
                    "WHERE created_at < NOW() - (%s || ' days')::interval",
                    (str(int(retention_days)),),
                )
                deleted = cur.rowcount or 0
            conn.commit()
            if deleted:
                logger.info(
                    "[db-maintenance] analytics prune deleted %d rows", deleted
                )
            return deleted
    except Exception as exc:
        logger.warning("[db-maintenance] analytics prune failed: %s", exc)
        return 0


def cleanup_app_state_injury_keys(season: int, week: int) -> int:
    """Delete stale ``injury_last_seen_<season>_<week>`` app_state keys.

    The injury-flip checker writes one ~100 KB JSON value per (season,
    week) and never removes old weeks. Only the current week's key is
    read back, so every other injury_last_seen_* key is dead weight.
    Returns rows deleted (0 on any failure).
    """
    current_key = f"injury_last_seen_{int(season)}_{int(week)}"
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM app_state "
                    "WHERE key LIKE 'injury_last_seen_%' AND key <> %s",
                    (current_key,),
                )
                deleted = cur.rowcount or 0
            conn.commit()
            if deleted:
                logger.info(
                    "[db-maintenance] app_state injury-key cleanup deleted "
                    "%d rows", deleted,
                )
            return deleted
    except Exception as exc:
        logger.warning("[db-maintenance] app_state cleanup failed: %s", exc)
        return 0


def purge_old_season_injury_snapshots(current_season: int) -> int:
    """Delete player_injury_snapshots from seasons before the current one.

    The breakout grader snapshots injury statuses per (season, week) and
    only ever grades the current season's calls, so at season rollover the
    prior season's rows are a pure audit trail in a hot table. Running
    this daily makes it a no-op all season and the purge at rollover.
    Returns rows deleted (0 on any failure).
    """
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM player_injury_snapshots WHERE season < %s",
                    (int(current_season),),
                )
                deleted = cur.rowcount or 0
            conn.commit()
            if deleted:
                logger.info(
                    "[db-maintenance] injury snapshot purge deleted %d rows",
                    deleted,
                )
            return deleted
    except Exception as exc:
        logger.warning("[db-maintenance] injury snapshot purge failed: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Orchestration (daily cron)
# ---------------------------------------------------------------------------

def run_daily_maintenance(season: Optional[int] = None,
                          week: Optional[int] = None) -> dict:
    """Run every retention pass once. Each pass is independently
    fail-soft; the summary maps pass name -> rows deleted."""
    summary = {
        "value_history_thinned": thin_player_value_history(),
        "rookie_snapshots_pruned": prune_rookie_profile_snapshots(),
        "analytics_events_pruned": prune_analytics_events(),
    }
    if season:
        summary["injury_snapshots_purged"] = purge_old_season_injury_snapshots(season)
        if week:
            summary["app_state_injury_keys_cleaned"] = cleanup_app_state_injury_keys(
                season, week
            )
    return summary
