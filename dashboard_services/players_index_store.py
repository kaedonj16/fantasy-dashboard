"""Durable store for the full players index (Sleeper id -> identity record).

The web app resolves every player name / team / position through
``cache/players_index.json`` (``utils.data_cache.load_players_index``). That
file is a snapshot committed to the repo in Sept 2026, and nothing rebuilt
it from scratch: the daily ``refresh_current_nfl_teams`` step only patches
an existing file, and skips silently when the file is absent. On
2026-12-20 the Hetzner container shipped without the file (``.dockerignore``
excluded ``cache/``) and player names degraded to raw Sleeper IDs site-wide
with no other symptom.

This table is the durable bridge, same pattern as ``external_market_store``
(PR #3826): the daily build merges the full index (see
``data_building.updates.update_players.publish_players_index_snapshot``)
and publishes it here; the web app reads here first and only falls back to
the committed file when the snapshot is missing or stale. The payload is
stored whole -- the index is ~1.1 MB of JSON and the web layer already
parses it into memory once per worker.
"""

from __future__ import annotations

import logging
from datetime import date

logger = logging.getLogger(__name__)

_TABLES_READY = False

SNAPSHOT_KEY = "players_index"

# The daily cron publishes once a day; allow a few missed days before the
# web treats a snapshot as stale and falls back to the committed file.
# Same staleness rule as external_market_store (PR #3826).
MAX_SNAPSHOT_AGE_DAYS = 4


def init_players_index_tables() -> None:
    """Create the players_index_snapshot table once per process."""
    global _TABLES_READY
    if _TABLES_READY:
        return
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS players_index_snapshot (
                snapshot_key TEXT PRIMARY KEY,
                as_of DATE NOT NULL,
                payload JSONB NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        conn.commit()
    _TABLES_READY = True


def save_players_index_snapshot(index) -> bool:
    """Publish the merged players index. Never raises.

    Refuses an empty payload: a bad Sleeper fetch must never replace a
    good snapshot with nothing (the file fallback is months stale, so an
    empty publish would be worse than a missed day). Returns True only
    when the row was written.
    """
    if not index:
        logger.warning(
            "[players_index_store] refusing to save an empty players index"
        )
        return False
    try:
        init_players_index_tables()
        from dashboard_services.db import get_conn
        from psycopg.types.json import Json

        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO players_index_snapshot
                    (snapshot_key, as_of, payload, updated_at)
                VALUES (%s, %s, %s, now())
                ON CONFLICT (snapshot_key) DO UPDATE SET
                    as_of = EXCLUDED.as_of,
                    payload = EXCLUDED.payload,
                    updated_at = now()
                """,
                (SNAPSHOT_KEY, date.today(), Json(index)),
            )
            conn.commit()
        return True
    except Exception as exc:
        logger.warning("[players_index_store] save failed: %s", exc)
        return False


def load_players_index_snapshot(max_age_days=MAX_SNAPSHOT_AGE_DAYS):
    """Return the published players index dict, or None. Never raises.

    ``max_age_days=None`` disables the age check (the daily merge uses
    this: yesterday's published merge is the freshest curated base even
    after a few missed days). With an age set, a snapshot older than that
    many days counts as missing so the caller falls back to the file.
    """
    try:
        init_players_index_tables()
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            row = conn.execute(
                "SELECT as_of, payload FROM players_index_snapshot "
                "WHERE snapshot_key = %s",
                (SNAPSHOT_KEY,),
            ).fetchone()
        if not row:
            return None
        as_of, payload = row
        if max_age_days is not None and as_of is not None:
            if (date.today() - as_of).days > max_age_days:
                return None
        return payload or None
    except Exception as exc:
        logger.debug("[players_index_store] load failed: %s", exc)
        return None
