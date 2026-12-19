"""Durable store for the external market values (FantasyCalc + DynastyProcess).

The daily cron scrapes both vendors inside an ephemeral Render container and
writes ``data/fantasycalc_api_values.csv`` / ``data/dynastyprocess_values.csv``
there; those files never reach the web service, which otherwise reads the
copies committed to the repo (DynastyProcess's committed file carries a
scrape_date months old). The web app's market-presence filter
(``app._external_market_sets``) reads those CSVs, so on stale files it zeroes
players both markets actively price -- e.g. Caleb Douglas in Dec 2026: FC 719
and DP 20 in the committed files, just under the 750 / 25 floors, vs FC 1596
and DP 743 live.

This table is the durable bridge, same pattern as oline_store: the daily
build upserts the freshly scraped rows here, the web app reads here and only
falls back to the committed CSVs per source when a snapshot is missing or
stale. Values are stored raw; the presence floors stay in app.py.
"""

from __future__ import annotations

import logging
from datetime import date

logger = logging.getLogger(__name__)

_TABLES_READY = False

SOURCE_FANTASYCALC = "fantasycalc"
SOURCE_DYNASTYPROCESS = "dynastyprocess"

# The daily cron publishes once a day; allow a few missed days before the web
# treats a snapshot as stale and falls back to the committed CSVs.
MAX_SNAPSHOT_AGE_DAYS = 4


def init_external_market_tables() -> None:
    """Create the external_market_values table once per process."""
    global _TABLES_READY
    if _TABLES_READY:
        return
    from dashboard_services.db import get_conn

    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS external_market_values (
                source TEXT PRIMARY KEY,
                as_of DATE NOT NULL,
                rows JSONB NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        conn.commit()
    _TABLES_READY = True


def _slim_fc_rows(fc_rows) -> list:
    out = []
    for r in fc_rows or []:
        sid = str(r.get("sleeper_id") or "").strip()
        if not sid:
            continue
        out.append({"sleeper_id": sid, "value": r.get("value")})
    return out


def _slim_dp_rows(dp_rows) -> list:
    out = []
    for r in dp_rows or []:
        name = str(r.get("player") or r.get("name") or "").strip()
        if not name:
            continue
        out.append({
            "player": name,
            "value_1qb": r.get("value_1qb"),
            "value_2qb": r.get("value_2qb"),
        })
    return out


def _save_source(source: str, rows: list) -> bool:
    if not rows:
        logger.warning("[external_market_store] refusing to save empty "
                       "rows for source %s", source)
        return False
    init_external_market_tables()
    from dashboard_services.db import get_conn
    from psycopg.types.json import Json

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO external_market_values (source, as_of, rows, updated_at)
            VALUES (%s, %s, %s, now())
            ON CONFLICT (source) DO UPDATE SET
                as_of = EXCLUDED.as_of,
                rows = EXCLUDED.rows,
                updated_at = now()
            """,
            (source, date.today(), Json(rows)),
        )
        conn.commit()
    return True


def save_external_market_snapshot(fc_rows, dp_rows) -> dict:
    """Publish one scrape's vendor rows. Returns {source: bool}; never raises,
    so a DB failure degrades to the CSVs the scrape already wrote."""
    result = {}
    for source, rows in (
        (SOURCE_FANTASYCALC, _slim_fc_rows(fc_rows)),
        (SOURCE_DYNASTYPROCESS, _slim_dp_rows(dp_rows)),
    ):
        try:
            result[source] = _save_source(source, rows)
        except Exception as exc:
            logger.warning("[external_market_store] save failed for %s: %s",
                           source, exc)
            result[source] = False
    return result


def load_external_market_snapshot(max_age_days: int = MAX_SNAPSHOT_AGE_DAYS) -> dict:
    """Return {source: rows} for each source whose snapshot is fresh enough.

    A source that is missing or older than ``max_age_days`` is simply absent
    from the dict; the caller falls back to the committed CSV for that source
    only. Never raises.
    """
    try:
        init_external_market_tables()
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            stored = conn.execute(
                "SELECT source, as_of, rows FROM external_market_values"
            ).fetchall()
        today = date.today()
        out = {}
        for source, as_of, rows in stored or []:
            if as_of is None or (today - as_of).days > max_age_days:
                continue
            if rows:
                out[source] = rows
        return out
    except Exception as exc:
        logger.debug("[external_market_store] load failed: %s", exc)
        return {}
