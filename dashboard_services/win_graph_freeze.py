"""Win % graph freeze: persist a finished matchup's built series forever.

Kaedon (2026-12-29): a finished week's Win % Graph should not vanish when
Sleeper's state week rolls over, or when the ScoreZone play store prunes
its 7-day retention. The graph itself is cheap: the endpoint's payload is
a few KB of points plus at most eight key plays. So the first time the
endpoint successfully builds a FINAL series for a matchup, it stores that
exact payload here, keyed by platform / league / season / week / both
roster ids in rendered order.

While the underlying plays still exist, the endpoint rebuilds as before
and overwrites the freeze, so stat corrections land. Once the plays are
pruned (or the league context can no longer be built for that week), the
endpoint serves the frozen payload instead of reporting unavailable.
Live (in-progress) graphs are never frozen: their series is still moving.

Storage follows the sunday_drama pattern: managed Postgres via
``dashboard_services.db.get_conn``, declared in
migrations/093_win_graph_freezes.sql and created idempotently here too.
Every public entry point swallows its own failures: a freeze problem must
never break the win-graph endpoint.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

log = logging.getLogger(__name__)

_TABLE_READY = False


def _get_conn():
    """Lazy DB handle: importing this module (e.g. under the pure test
    suite, which has no psycopg) must not pull in the driver."""
    from dashboard_services.db import get_conn as _gc

    return _gc()


def ensure_table() -> None:
    global _TABLE_READY
    if _TABLE_READY:
        return
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS win_graph_freezes (
                platform TEXT NOT NULL,
                league_id TEXT NOT NULL,
                season INTEGER NOT NULL,
                week INTEGER NOT NULL,
                left_roster_id TEXT NOT NULL,
                right_roster_id TEXT NOT NULL,
                payload JSONB NOT NULL,
                frozen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (platform, league_id, season, week,
                             left_roster_id, right_roster_id)
            )
            """
        )
    _TABLE_READY = True


def _key(platform: Any, league_id: Any, season: Any, week: Any,
         left_rid: Any, right_rid: Any):
    try:
        return (
            str(platform or "").strip().lower(),
            str(league_id or "").strip(),
            int(season),
            int(week),
            str(left_rid or "").strip(),
            str(right_rid or "").strip(),
        )
    except (TypeError, ValueError):
        return None


def get_freeze(platform: Any, league_id: Any, season: Any, week: Any,
               left_rid: Any, right_rid: Any) -> Optional[dict]:
    """The frozen endpoint payload for this matchup, or None."""
    key = _key(platform, league_id, season, week, left_rid, right_rid)
    if key is None or not key[1] or not key[4] or not key[5]:
        return None
    try:
        ensure_table()
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT payload FROM win_graph_freezes"
                " WHERE platform = %s AND league_id = %s AND season = %s"
                " AND week = %s AND left_roster_id = %s"
                " AND right_roster_id = %s",
                key,
            ).fetchone()
    except Exception:
        log.debug("[win-graph-freeze] read failed", exc_info=True)
        return None
    if not row:
        return None
    payload = row[0] if not isinstance(row, dict) else row.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return None
    return payload if isinstance(payload, dict) else None


def put_freeze(platform: Any, league_id: Any, season: Any, week: Any,
               left_rid: Any, right_rid: Any, payload: Any) -> bool:
    """Store (or overwrite) the frozen payload for a FINAL matchup.

    Only a complete, available payload may be frozen: a live or
    unavailable body passed here is refused, so a bad call can never
    pin a moving or empty series as the forever copy.
    """
    key = _key(platform, league_id, season, week, left_rid, right_rid)
    if key is None or not key[1] or not key[4] or not key[5]:
        return False
    if not isinstance(payload, dict) or not payload.get("available"):
        return False
    if payload.get("live"):
        return False
    try:
        ensure_table()
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO win_graph_freezes"
                " (platform, league_id, season, week, left_roster_id,"
                " right_roster_id, payload)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (platform, league_id, season, week,"
                " left_roster_id, right_roster_id)"
                " DO UPDATE SET payload = EXCLUDED.payload, frozen_at = now()",
                key + (json.dumps(payload),),
            )
    except Exception:
        log.debug("[win-graph-freeze] write failed", exc_info=True)
        return False
    return True
