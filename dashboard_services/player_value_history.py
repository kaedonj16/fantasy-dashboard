from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Optional, Iterable

from dashboard_services.db import get_conn

# Consolidated 2026-12-16: the current-values / as-of readers and the
# column helpers live in the canonical data_building.player_value_history
# (the module the player modal's history reader and the daily snapshot
# writer already use). They are re-exported here so the existing
# dashboard_services import paths -- and the tests that patch these names
# on this module -- keep working against the one implementation.
#
# The reader re-exports are LAZY (PEP 562 module __getattr__), not static
# from-imports: a static import binds whatever object
# data_building.player_value_history holds at this module's first import,
# and in a long-lived process (web worker, full test suite) that binding
# can silently diverge from the canonical module's current attribute if
# the canonical module was imported/replaced under different conditions
# first. Delegating at lookup time guarantees this module's reader names
# are always the canonical module's own objects.
#
# The two column helpers are the exception: this module's own functions
# call them as bare globals, and module __getattr__ is NOT consulted for
# bare global lookups inside a module's own functions (PEP 562 covers
# attribute access only). They are pure column-name builders, so a static
# binding is safe.
from data_building.player_value_history import (  # noqa: E402,F401
    _redraft_value_col,
    _value_col,
)

_CANONICAL_EXPORTS = frozenset({
    "clear_current_values_cache",
    "get_values_as_of",
    "load_calibration_overrides",
    "load_current_values_from_db",
    "load_latest_value_snapshot",
})


def __getattr__(name):
    if name in _CANONICAL_EXPORTS:
        from data_building import player_value_history as _canonical
        return getattr(_canonical, name)
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _CANONICAL_EXPORTS)

logger = logging.getLogger(__name__)

# Minimum absolute movement for a riser/faller listing; mirrors
# data_building.player_value_history._MIN_MOVER_DELTA (values sit on a
# ~1000-point scale and display as whole numbers, so sub-5 moves are
# jitter, not movement).
_MIN_MOVER_DELTA = 5.0

# The shared pool sets a 60s statement_timeout per connection
# (dashboard_services.db, tuned so a wedged WEB query fails fast). The
# daily snapshot's previous-value read runs a DISTINCT ON over the full
# player set against the ever-growing player_value_history table, and in
# the 2026-12-01 cron run it was cancelled by that timeout
# (build_daily_model_values exited 1) even though the values themselves
# were saved by other paths. Batch work therefore gets a generous
# timeout, applied with SET LOCAL so it is scoped to the current
# transaction and can never leak onto a pooled connection's next
# borrower -- the same pattern as trade_value_model._wls_conn (#3345).
_SNAPSHOT_STATEMENT_TIMEOUT_MS = int(
    os.getenv("SNAPSHOT_STATEMENT_TIMEOUT_MS", "600000"))
_SNAPSHOT_BATCH = 250


@contextmanager
def _snapshot_conn():
    """get_conn() with a batch-appropriate statement_timeout for this
    transaction (SET LOCAL: applies until commit/rollback, then the
    pooled connection reverts to the shared 60s default on its own)."""
    with get_conn() as conn:
        try:
            conn.execute(
                f"SET LOCAL statement_timeout = {_SNAPSHOT_STATEMENT_TIMEOUT_MS}")
        except Exception:
            logger.debug("could not set snapshot statement_timeout",
                         exc_info=True)
        yield conn


def init_value_history_db() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS player_value_history (
                    as_of_date DATE NOT NULL,
                    player_id TEXT NOT NULL,
                    name TEXT,
                    position TEXT,
                    team TEXT,
                    value NUMERIC NOT NULL,
                    value_sf NUMERIC,
                    value_8 NUMERIC,
                    value_12 NUMERIC,
                    value_14 NUMERIC,
                    sf_value_8 NUMERIC,
                    sf_value_12 NUMERIC,
                    sf_value_14 NUMERIC,
                    source TEXT NOT NULL DEFAULT 'model',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (as_of_date, player_id, source)
                )
                """
            )
            # Add size/type columns to existing tables that predate this schema.
            # Redraft columns mirror the dynasty naming: redraft_value /
            # redraft_sf_value are the 10-team WLS solve; the {size} variants
            # are per-size solves (only 10/12 are solved daily, so 8/14 stay
            # NULL until a run for that size exists - never backfilled).
            for col, typ in [
                ("value_sf",    "NUMERIC"),
                ("value_8",     "NUMERIC"),
                ("value_12",    "NUMERIC"),
                ("value_14",    "NUMERIC"),
                ("sf_value_8",  "NUMERIC"),
                ("sf_value_12", "NUMERIC"),
                ("sf_value_14", "NUMERIC"),
                ("redraft_value",       "NUMERIC"),
                ("redraft_sf_value",    "NUMERIC"),
                ("redraft_value_8",     "NUMERIC"),
                ("redraft_value_12",    "NUMERIC"),
                ("redraft_value_14",    "NUMERIC"),
                ("redraft_sf_value_8",  "NUMERIC"),
                ("redraft_sf_value_12", "NUMERIC"),
                ("redraft_sf_value_14", "NUMERIC"),
            ]:
                cur.execute(
                    f"ALTER TABLE player_value_history ADD COLUMN IF NOT EXISTS {col} {typ}"
                )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_player_value_history_player_date
                ON player_value_history (player_id, as_of_date DESC)
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_player_value_history_date
                ON player_value_history (as_of_date DESC)
                """
            )


def get_latest_snapshot_date(source: str = "model") -> Optional[str]:
    init_value_history_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT MAX(as_of_date) AS latest_date
            FROM player_value_history
            WHERE source = %s
            """,
            (source,),
        ).fetchone()
    return str(row["latest_date"]) if row and row["latest_date"] else None


def get_player_value_history(
        player_id: str,
        *,
        days: int = 30,
        source: str = "model",
        league_type: str = "1qb",
        league_size: int = 10,
        scoring_type: str = "dynasty",
) -> list[dict]:
    init_value_history_db()

    latest_date = get_latest_snapshot_date(source=source)
    if not latest_date:
        return []

    cutoff = (date.fromisoformat(latest_date) - timedelta(days=max(days, 1) - 1)).isoformat()
    _redraft = str(scoring_type or "dynasty").lower() == "redraft"
    if _redraft:
        # Redraft columns hold the WLS solve exactly as served: read them
        # directly, never COALESCE to the dynasty value. Sizes the WLS
        # actually solves (10/12) stay gap-honest. Sizes it never solves
        # (8/14) have no size column on any date, so there the base
        # (10-team) redraft solve, which is the served size-invariant
        # redraft value, is the fallback: COALESCE within redraft only.
        col = _redraft_value_col(league_type, league_size)
        if league_size in (8, 14):
            _base_col = "redraft_sf_value" if str(league_type).lower() == "sf" else "redraft_value"
            _value_expr = f"COALESCE({col}, {_base_col})"
        else:
            _value_expr = col
    else:
        col = _value_col(league_type, league_size)
        _value_expr = f"COALESCE({col}, value)"

    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT
                as_of_date,
                player_id,
                name,
                position,
                team,
                {_value_expr} AS value,
                source
            FROM player_value_history
            WHERE source = %s
              AND player_id = %s
              AND as_of_date >= %s
            ORDER BY as_of_date ASC
            """,
            (source, str(player_id), cutoff),
        ).fetchall()

    out: list[dict] = []
    prev_val: Optional[float] = None
    for r in rows:
        if r["value"] is None:
            continue
        val = float(r["value"])
        if val <= 0:
            continue
        delta = None if prev_val is None else round(val - prev_val, 1)
        out.append(
            {
                "as_of_date": r["as_of_date"],
                "player_id": r["player_id"],
                "name": r["name"],
                "position": r["position"],
                "team": r["team"],
                "value": round(val, 1),
                "delta_from_prev": delta,
                "source": r["source"],
            }
        )
        prev_val = val

    return out


def get_top_movers(
        *,
        days: int = 7,
        limit: int = 15,
        source: str = "model",
        league_type: str = "1qb",
        league_size: int = 10,
        scoring_type: str = "dynasty",
) -> dict:
    """
    Try requested window first (ex: 7 days).
    If no baseline exists, fall back to 6, then 5, ... down to 1.

    ``scoring_type="redraft"`` reads the redraft history columns directly
    (same semantics as get_player_value_history's redraft branch): no
    COALESCE to the dynasty value, so a player whose redraft value is NULL
    simply has no mover row.
    """
    _redraft = str(scoring_type or "dynasty").lower() == "redraft"
    try:
        init_value_history_db()
        return _get_top_movers_from_db(
            days=days, limit=limit, source=source,
            league_type=league_type, league_size=league_size,
            scoring_type="redraft" if _redraft else "dynasty",
        )
    except RuntimeError as e:
        if "DATABASE_URL is not set" in str(e):
            if _redraft:
                # The parquet fallback carries no redraft columns; return
                # the empty movers shape rather than dynasty movement
                # dressed up as redraft.
                return {
                    "latest_date": None,
                    "comparison_date": None,
                    "requested_days": days,
                    "used_days": None,
                    "risers": [],
                    "fallers": [],
                }
            return _get_top_movers_from_parquet(days=days, limit=limit)
        else:
            raise


def _get_top_movers_from_db(
        days: int, limit: int, source: str,
        league_type: str = "1qb", league_size: int = 10,
        scoring_type: str = "dynasty",
) -> dict:
    """Get movers from database table."""
    latest_date = get_latest_snapshot_date(source=source)
    if not latest_date:
        return {
            "latest_date": None,
            "comparison_date": None,
            "requested_days": days,
            "used_days": None,
            "risers": [],
            "fallers": [],
        }

    max_days = max(int(days), 1)

    # get_latest_snapshot_date returns an ISO string; the arithmetic and
    # comparisons below need a real date (as_of_date is a DATE column, so
    # candidate_date comes back as a date object).
    if isinstance(latest_date, str):
        latest_date = date.fromisoformat(latest_date)

    # The value expression for this format must be chosen BEFORE the
    # baseline search: a candidate date only counts as a baseline if it
    # carries values in THIS format's column. Snapshot dates predate
    # redraft tracking (began late October 2026), so an unfiltered
    # search picked a pre-redraft dynasty snapshot as the redraft 90d
    # baseline; every redraft value on it is NULL and the join below
    # dropped every player (mirrors the canonical fix in
    # data_building.player_value_history).
    if str(scoring_type or "dynasty").lower() == "redraft":
        # Redraft columns hold the WLS solve exactly as stored:
        # read directly, never COALESCE to the dynasty value (a
        # size the WLS never solved is a gap, not a dynasty point).
        vcol_expr = _redraft_value_col(league_type, league_size)
    else:
        vcol = _value_col(league_type, league_size)
        # Fall back to base 'value' column for rows that predate multi-size storage
        vcol_expr = f"COALESCE({vcol}, value)"

    with get_conn() as conn:
        with conn.cursor() as cur:
            comparison_date = None
            used_days = None

            for candidate_days in range(max_days, 0, -1):
                target_date = latest_date - timedelta(days=candidate_days)

                cur.execute(
                    f"""
                    SELECT MAX(as_of_date) AS comparison_date
                    FROM player_value_history
                    WHERE source = %s
                      AND as_of_date <= %s
                      AND {vcol_expr} IS NOT NULL
                    """,
                    (source, target_date),
                )
                row = cur.fetchone()
                candidate_date = row["comparison_date"] if row else None

                if candidate_date and candidate_date < latest_date:
                    comparison_date = candidate_date
                    used_days = candidate_days
                    break

            if comparison_date is None:
                return {
                    "latest_date": latest_date.isoformat(),
                    "comparison_date": None,
                    "requested_days": max_days,
                    "used_days": None,
                    "risers": [],
                    "fallers": [],
                }

            cur.execute(
                f"""
                WITH latest_rows AS (
                    SELECT DISTINCT ON (player_id)
                        player_id,
                        name,
                        position,
                        team,
                        {vcol_expr} AS value,
                        as_of_date
                    FROM player_value_history
                    WHERE source = %s
                      AND as_of_date = %s
                    ORDER BY player_id, as_of_date DESC
                ),
                baseline_rows AS (
                    SELECT DISTINCT ON (player_id)
                        player_id,
                        {vcol_expr} AS value,
                        as_of_date
                    FROM player_value_history
                    WHERE source = %s
                      AND as_of_date = %s
                    ORDER BY player_id, as_of_date DESC
                )
                SELECT
                    l.player_id,
                    l.name,
                    l.position,
                    l.team,
                    ROUND(b.value::numeric, 1) AS old_value,
                    ROUND(l.value::numeric, 1) AS new_value,
                    ROUND((l.value - b.value)::numeric, 1) AS delta
                FROM latest_rows l
                JOIN baseline_rows b
                  ON b.player_id = l.player_id
                ORDER BY delta DESC, new_value DESC
                """,
                (source, latest_date, source, comparison_date))

            rows = cur.fetchall()

    # Build a players_index fallback for rows where the DB name column is missing/Unknown
    players_index_map: dict = {}
    try:
        from utils.utils import load_players_index
        for pid, info in (load_players_index() or {}).items():
            nm = (info or {}).get("name") or ""
            if nm:
                players_index_map[str(pid)] = nm
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    import re as _re

    def _format_pick_id(pid):
        """Return human-readable pick label for IDs like '2026_1_01' or '2026_1_early'."""
        if not _re.match(r"^\d{4}_\d+_", pid):
            return None
        parts = pid.split("_")
        if len(parts) < 3:
            return None
        year, rnd_str = parts[0], parts[1]
        third = "_".join(parts[2:])
        try:
            rnd = int(rnd_str)
        except ValueError:
            return None
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(rnd, "th")
        bucket = {"early": "Early", "mid": "Mid", "late": "Late"}.get(third.lower())
        if bucket:
            return f"{year} {rnd}{suffix} ({bucket})"
        try:
            slot = int(third)
            return f"{year} {rnd}.{slot:02d}"
        except ValueError:
            return None

    _pick_re = _re.compile(r"^\d{4}_\d+_")
    movers = []
    for row in rows:
        row_dict = dict(row)
        # A NULL value on either side (e.g. a redraft column the WLS never
        # solved) means no movement can be computed for this player.
        if row_dict.get("delta") is None or row_dict.get("new_value") is None:
            continue
        player_id = str(row_dict["player_id"])
        # Skip picks - they're not players and their value swings are
        # data noise. Mirrors the canonical reader
        # (data_building.player_value_history._is_pick_mover_row):
        # pick-shaped ids AND any row labelled PICK are excluded,
        # before the limit slice below.
        if _pick_re.match(player_id) or \
                str(row_dict.get("position") or "").strip().upper() == "PICK":
            continue
        # Trust the name column from the DB; fall back to players_index then a placeholder
        if not row_dict.get("name") or row_dict["name"] == "Unknown":
            fallback = players_index_map.get(player_id)
            row_dict["name"] = fallback if fallback else f"Player {player_id}"
        movers.append(row_dict)
    
    # Movement floor (mirrors data_building.player_value_history):
    # a riser must actually have risen and a faller actually fallen,
    # so a mostly-down window never pads the risers list with +0/+1
    # players. Lists run short instead of padding.
    risers = [m for m in movers
              if float(m["delta"] or 0) >= _MIN_MOVER_DELTA][:limit]
    fallers = [m for m in sorted(movers, key=lambda x: (x["delta"], x["new_value"]))
               if float(m["delta"] or 0) <= -_MIN_MOVER_DELTA][:limit]

    return {
        "latest_date": latest_date.isoformat(),
        "comparison_date": comparison_date.isoformat(),
        "requested_days": max_days,
        "used_days": used_days,
        "risers": risers,
        "fallers": fallers,
    }


def _get_top_movers_from_parquet(days: int, limit: int) -> dict:
    """Get movers from parquet files when database is not available."""
    from pathlib import Path
    from datetime import datetime
    
    # Load players index for name lookups
    from utils.utils import load_players_index
    players_index = load_players_index() or {}
    
    # Try to load the most recent parquet file
    parquet_file = Path(f"cache/player_history/player_history_{datetime.now().year}.parquet")
    if not parquet_file.exists():
        # Fallback to the combined file
        parquet_file = Path("cache/player_history/player_history_all.parquet")
    
    if not parquet_file.exists():
        return {
            "latest_date": None,
            "comparison_date": None,
            "requested_days": days,
            "used_days": None,
            "risers": [],
            "fallers": [],
        }
    
    # Parquet files contain only a single snapshot - no historical deltas are available,
    # so we cannot compute real risers/fallers. Return empty lists rather than fabricating
    # movement from random data.
    return {
        "latest_date": None,
        "comparison_date": None,
        "requested_days": days,
        "used_days": None,
        "risers": [],
        "fallers": [],
    }
