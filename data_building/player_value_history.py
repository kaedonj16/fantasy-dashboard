from __future__ import annotations

import logging
import os
import re
import time
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Optional, Iterable

from dashboard_services.db import get_conn
from dashboard_services.picks import current_pick_cutoff_year, is_dead_pick

logger = logging.getLogger(__name__)

# The shared pool sets a 60s statement_timeout per connection
# (dashboard_services.db, tuned so a wedged WEB query fails fast). This
# snapshot's previous-value read runs a DISTINCT ON over the full player
# set against the ever-growing player_value_history table, and in the
# 2026-12-01 manual daily run it was cancelled by that timeout
# (record_model_value_snapshot exited 1) even though the values
# themselves were saved by other paths. Batch work therefore gets a
# generous timeout, applied with SET LOCAL so it is scoped to the
# current transaction and can never leak onto a pooled connection's
# next borrower -- the same pattern as
# dashboard_services.player_value_history._snapshot_conn and
# trade_value_model._wls_conn (#3345). Same env knob as the
# dashboard_services copy, so one setting governs both modules.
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

_db_initialized = False
_latest_snapshot_cache: dict = {}  # source -> (date_str, cached_at_ts)
_SNAPSHOT_TTL = 300  # 5 minutes

# Per-player history cache: (player_id, days, source, league_type, league_size) -> (result, cached_at_ts)
_player_history_cache: dict = {}
_PLAYER_HISTORY_TTL = 600  # 10 minutes - history only updates daily
_PLAYER_HISTORY_MAX = 512  # bounded: ~365 rows/entry; evict oldest past this

_PICK_ID_RE = re.compile(r'^(\d{4})_(\d+)(?:_(.+))?$')

# Max day-over-day move a pick's history snapshot may take, per column.
# Mirrors DAILY_MOVE_CAP in trade_value_model (the pick file write cap).
_PICK_DAILY_MOVE_CAP = 0.10

def _live_snapshot_rows(player_list: list[dict], cutoff_year: int) -> list[dict]:
    """Snapshot rows minus dead picks.

    Picks from the current season or earlier belong to a completed draft
    (they are players now), so they are never snapshotted — otherwise
    their frozen rows keep surfacing as movers long after the draft.
    """
    return [r for r in player_list if not is_dead_pick(r["pid"], cutoff_year)]


def _drop_dead_pick_movers(movers: list[dict], cutoff_year: int) -> list[dict]:
    """Movers rows minus dead picks (see _live_snapshot_rows)."""
    return [m for m in movers
            if not is_dead_pick(str(m.get("player_id") or ""), cutoff_year)]


def _is_pick_mover_row(player_id: str, position) -> bool:
    """True for draft-pick rows, which are never movers.

    Picks are assets, not players, and their history series is the one
    that inflated in December 2026 (see restate_pick_value_history):
    keeping them in the movers pool let a handful of pick rows with
    +300..+900 deltas consume every riser slot on the small-limit
    surfaces (/api/value-movers limit=5, /api/top-movers limit=10),
    while the /top-movers page only looked fine because it filters
    picks at render. Movers are players only, on every surface, so
    the exclusion lives here in the shared reader — in the SQL below
    and again in the row loop, both before the limit slice.
    """
    if str(position or "").strip().upper() == "PICK":
        return True
    return _PICK_ID_RE.match(str(player_id or "")) is not None


def _format_pick_id(pid: str) -> str | None:
    """Return a human-readable label for a pick ID, or None if not a pick."""
    m = _PICK_ID_RE.match(pid)
    if not m:
        return None
    year, rd_str, third = m.group(1), m.group(2), m.group(3)
    rd = int(rd_str)
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(rd, "th")
    if not third:
        return f"{year} {rd}{suffix}"
    bucket = {"early": "Early", "mid": "Mid", "late": "Late"}.get(third.lower())
    if bucket:
        return f"{year} {rd}{suffix} ({bucket})"
    try:
        slot = int(third)
        return f"{year} {rd}.{slot:02d}"
    except ValueError:
        return f"{year} {rd}{suffix} {third.title()}"


def init_value_history_db() -> None:
    global _db_initialized
    if _db_initialized:
        return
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
                    sf_value NUMERIC,
                    source TEXT NOT NULL DEFAULT 'model',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (as_of_date, player_id, source)
                )
                """
            )
            # Add sf_value column if it doesn't exist (migration)
            cur.execute(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name = 'player_value_history'
                        AND column_name = 'sf_value'
                    ) THEN
                        ALTER TABLE player_value_history ADD COLUMN sf_value NUMERIC;
                    END IF;
                END $$;
                """
            )
            # Add league size columns (value_8, value_12, value_14, sf_value_8, sf_value_12, sf_value_14)
            for size in [8, 12, 14]:
                cur.execute(
                    f"""
                    DO $$
                    BEGIN
                        IF NOT EXISTS (
                            SELECT 1 FROM information_schema.columns
                            WHERE table_name = 'player_value_history'
                            AND column_name = 'value_{size}'
                        ) THEN
                            ALTER TABLE player_value_history ADD COLUMN value_{size} NUMERIC;
                        END IF;
                    END $$;
                    """
                )
                cur.execute(
                    f"""
                    DO $$
                    BEGIN
                        IF NOT EXISTS (
                            SELECT 1 FROM information_schema.columns
                            WHERE table_name = 'player_value_history'
                            AND column_name = 'sf_value_{size}'
                        ) THEN
                            ALTER TABLE player_value_history ADD COLUMN sf_value_{size} NUMERIC;
                        END IF;
                    END $$;
                    """
                )
            # Add redraft WLS columns (base + league sizes). These mirror the
            # dynasty naming: redraft_value / redraft_sf_value are the 10-team
            # WLS solve stored in player_values.redraft_value_1qb /
            # redraft_value_sf; redraft_value_{size} / redraft_sf_value_{size}
            # are the per-size solves. The daily cron only solves 10 and 12,
            # so 8/14 stay NULL until a run for that size exists - never
            # backfilled from the base columns.
            # Value-component diagnostics (2026-12-01): the pieces behind
            # each day's final value, so a future slide can be attributed
            # (vendor A moved / vendor B moved / WLS calibrated it / the
            # player's trade market went stale) instead of guessed at.
            # fc_value / second_value are the normalized vendor components
            # written by record_model_value_snapshot from the model build;
            # calibrated_value / calibration_backing / newest_trade_age_days
            # are carried by record_calibrated_history_snapshot from
            # player_values after the WLS run. All nullable, additive only.
            for col in [
                "fc_value", "second_value", "calibrated_value",
                "calibration_backing", "newest_trade_age_days",
            ]:
                cur.execute(
                    f"""
                    DO $$
                    BEGIN
                        IF NOT EXISTS (
                            SELECT 1 FROM information_schema.columns
                            WHERE table_name = 'player_value_history'
                            AND column_name = '{col}'
                        ) THEN
                            ALTER TABLE player_value_history ADD COLUMN {col} NUMERIC;
                        END IF;
                    END $$;
                    """
                )
            for col in [
                "redraft_value", "redraft_sf_value",
                "redraft_value_8", "redraft_value_12", "redraft_value_14",
                "redraft_sf_value_8", "redraft_sf_value_12", "redraft_sf_value_14",
            ]:
                cur.execute(
                    f"""
                    DO $$
                    BEGIN
                        IF NOT EXISTS (
                            SELECT 1 FROM information_schema.columns
                            WHERE table_name = 'player_value_history'
                            AND column_name = '{col}'
                        ) THEN
                            ALTER TABLE player_value_history ADD COLUMN {col} NUMERIC;
                        END IF;
                    END $$;
                    """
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
            # Performance indexes for top movers queries
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_player_value_history_date_value
                ON player_value_history (as_of_date, value DESC)
                """
            )
            # NOTE: no (as_of_date, sf_value DESC) index here on purpose.
            # idx_player_value_history_date_sf_value had a cumulative scan
            # count of 0 in production and was dropped in the 2026-12-16 DB
            # cleanup (PR #3707); recreating it from module init silently
            # undid that drop. Do not re-add it without query-plan evidence.
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_player_value_history_player_position
                ON player_value_history (player_id, position)
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_player_value_history_source_date
                ON player_value_history (source, as_of_date DESC)
                """
            )
    _db_initialized = True


def record_model_value_snapshot(
        players: Iterable[dict],
        *,
        as_of: Optional[date] = None,
        source: str = "model",
        ema_alpha: float = 0.35,
        min_change_pct: float = 0.005,
) -> int:
    """
    Write a smoothed daily value snapshot using EMA blending.

    ema_alpha: weight for new value (0.35 = 35% new, 65% previous).
      Softens step-function jumps when the model is retrained.
    min_change_pct: skip writing if ALL value columns changed less than
      this fraction (reduces DB noise from micro-fluctuations).
    Pass ema_alpha=1.0 for an intentional hard reset (no blending).
    """
    init_value_history_db()

    snapshot_date = (as_of or date.today()).isoformat()

    _VALUE_COLS = ["value", "sf_value", "value_8", "value_12", "value_14",
                   "sf_value_8", "sf_value_12", "sf_value_14"]

    player_list = []
    for p in players or []:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or "").strip()
        if not pid:
            continue

        def safe_float(key, default=0.0):
            try:
                return float(p.get(key, default) or default)
            except (TypeError, ValueError):
                return default

        def safe_float_or_none(key):
            v = p.get(key)
            if v is None:
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        player_list.append({
            "pid": pid,
            "name": p.get("name"),
            "position": p.get("position"),
            "team": p.get("team"),
            # Vendor components (diagnostics; written raw, never EMA-blended
            # or change-gated - they describe THIS run's inputs).
            "fc_value": safe_float_or_none("fc_value"),
            "second_value": safe_float_or_none("second_value"),
            "value": safe_float("value"),
            "sf_value": safe_float("sf_value", safe_float("value")),
            "value_8": safe_float("value_8"),
            "value_12": safe_float("value_12"),
            "value_14": safe_float("value_14"),
            "sf_value_8": safe_float("sf_value_8"),
            "sf_value_12": safe_float("sf_value_12"),
            "sf_value_14": safe_float("sf_value_14"),
        })

    # Dead-pick cutoff (shared with the model build via
    # dashboard_services.picks): completed-draft picks are not snapshotted.
    player_list = _live_snapshot_rows(player_list, current_pick_cutoff_year())

    if not player_list:
        return 0

    # Fetch the most recent previous values in bounded player batches:
    # the DISTINCT ON is per-player independent, so batching by
    # player_id returns identical results while keeping each
    # statement's scan proportional to the batch, not the full roster.
    all_pids = [row["pid"] for row in player_list]
    prev_rows: dict[str, dict] = {}
    with _snapshot_conn() as conn:
        for i in range(0, len(all_pids), _SNAPSHOT_BATCH):
            pid_batch = all_pids[i:i + _SNAPSHOT_BATCH]
            rows = conn.execute(
                """
                SELECT DISTINCT ON (player_id)
                    player_id, value, sf_value,
                    value_8, value_12, value_14,
                    sf_value_8, sf_value_12, sf_value_14
                FROM player_value_history
                WHERE source = %s
                  AND player_id = ANY(%s)
                  AND as_of_date < %s
                ORDER BY player_id, as_of_date DESC
                """,
                (source, pid_batch, snapshot_date),
            ).fetchall()
            for r in rows:
                prev_rows[r["player_id"]] = {col: (float(r[col]) if r[col] is not None else 0.0) for col in _VALUE_COLS}

    rows_to_insert: list[tuple] = []
    for p in player_list:
        pid = p["pid"]
        prev = prev_rows.get(pid)

        blended = {}
        changed = False
        for col in _VALUE_COLS:
            new_val = p[col]
            if prev is not None and prev.get(col, 0.0) > 0:
                old_val = prev[col]
                b = ema_alpha * new_val + (1.0 - ema_alpha) * old_val
                if abs(b - old_val) / old_val >= min_change_pct:
                    changed = True
                blended[col] = round(b, 2)
            else:
                blended[col] = round(new_val, 2)
                changed = True

        # Pick guard (2026-12-26): a pick's snapshot value may not move
        # more than _PICK_DAILY_MOVE_CAP vs its own previous snapshot,
        # per column. The WLS pick FILE is banded to its external prior
        # at its write boundary (#3808), but this history writer and
        # record_calibrated_history_snapshot price picks off
        # player_values, which had no equivalent guard — so after the
        # Dec 8-18 history restate, pick history compounded again from
        # Dec 19 (2027 1st Late, `value`: 330.7 flat Dec 1-18, then
        # 396.4 -> 543.7 -> 706.4 -> 985.6 -> 1219.9 by Dec 26). A
        # genuine pick repricing moves a few percent a day; anything
        # bigger in one day is the compounding signature, and capping
        # it here means it can never accumulate in the history series
        # whatever the upstream table does.
        if prev is not None and _is_pick_mover_row(pid, p.get("position")):
            for col in _VALUE_COLS:
                old_val = prev.get(col, 0.0)
                if old_val > 0:
                    lo = old_val * (1.0 - _PICK_DAILY_MOVE_CAP)
                    hi = old_val * (1.0 + _PICK_DAILY_MOVE_CAP)
                    clamped = min(max(blended[col], lo), hi)
                    if clamped != blended[col]:
                        blended[col] = round(clamped, 2)
                        changed = True

        if not changed:
            continue

        rows_to_insert.append((
            snapshot_date, pid, p["name"], p["position"], p["team"],
            blended["value"], blended["sf_value"],
            blended["value_8"], blended["value_12"], blended["value_14"],
            blended["sf_value_8"], blended["sf_value_12"], blended["sf_value_14"],
            source, p["fc_value"], p["second_value"],
        ))

    if not rows_to_insert:
        return 0

    with _snapshot_conn() as conn:
        with conn.cursor() as cur:
            for i in range(0, len(rows_to_insert), _SNAPSHOT_BATCH):
                cur.executemany(
                    """
                    INSERT INTO player_value_history
                        (as_of_date, player_id, name, position, team, value, sf_value,
                         value_8, value_12, value_14, sf_value_8, sf_value_12, sf_value_14,
                         source, fc_value, second_value)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(as_of_date, player_id, source)
                    DO UPDATE SET
                        name = excluded.name,
                        position = excluded.position,
                        team = excluded.team,
                        value = excluded.value,
                        sf_value = excluded.sf_value,
                        value_8 = excluded.value_8,
                        value_12 = excluded.value_12,
                        value_14 = excluded.value_14,
                        sf_value_8 = excluded.sf_value_8,
                        sf_value_12 = excluded.sf_value_12,
                        sf_value_14 = excluded.sf_value_14,
                        fc_value = COALESCE(excluded.fc_value, player_value_history.fc_value),
                        second_value = COALESCE(excluded.second_value, player_value_history.second_value)
                    """,
                    rows_to_insert[i:i + _SNAPSHOT_BATCH],
                )

    return len(rows_to_insert)


def get_latest_snapshot_date(source: str = "model") -> Optional[str]:
    import time
    cached = _latest_snapshot_cache.get(source)
    if cached and time.time() - cached[1] < _SNAPSHOT_TTL:
        return cached[0]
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
    result = row["latest_date"] if row and row["latest_date"] else None
    _latest_snapshot_cache[source] = (result, time.time())
    return result


def get_player_value_history(
        player_id: str,
        *,
        days: int = 30,
        source: str = "model",
        league_type: str = "1qb",
        league_size: int = 10,
        scoring_type: str = "dynasty",
) -> list[dict]:
    import time as _time
    _redraft = str(scoring_type or "dynasty").lower() == "redraft"
    _cache_key = (str(player_id), days, source, league_type, league_size, _redraft)
    _cached = _player_history_cache.get(_cache_key)
    if _cached and _time.time() - _cached[1] < _PLAYER_HISTORY_TTL:
        return _cached[0]

    init_value_history_db()

    latest_date = get_latest_snapshot_date(source=source)
    if not latest_date:
        return []

    # Handle both date objects and strings
    if isinstance(latest_date, date):
        latest_date_obj = latest_date
    else:
        latest_date_obj = date.fromisoformat(str(latest_date))

    cutoff = (latest_date_obj - timedelta(days=max(days, 1) - 1)).isoformat()

    # Size-specific column names for both formats
    if league_size == 8:
        _1qb_col, _sf_col = "value_8", "sf_value_8"
    elif league_size == 12:
        _1qb_col, _sf_col = "value_12", "sf_value_12"
    elif league_size == 14:
        _1qb_col, _sf_col = "value_14", "sf_value_14"
    else:
        _1qb_col, _sf_col = "value", "value_sf"

    if _redraft:
        # Redraft history columns hold the WLS solve exactly as served, so
        # they are read directly and never COALESCE to a dynasty column,
        # and there is no calibrated rescaling below (the stored values
        # already are the current-values scale). Sizes the WLS actually
        # solves (10/12) stay gap-honest: no fallback to the base column.
        # Sizes it never solves (8/14) have no size column at all, on any
        # date, for any player; there the base (10-team) solve IS the
        # served redraft value (the hero values and the trade calculator
        # are size-invariant for redraft), so the history falls back to
        # the base redraft columns only. Falling back to DYNASTY would
        # fabricate points; falling back within redraft does not.
        if league_size == 8:
            _1qb_col, _sf_col = "redraft_value_8", "redraft_sf_value_8"
        elif league_size == 12:
            _1qb_col, _sf_col = "redraft_value_12", "redraft_sf_value_12"
        elif league_size == 14:
            _1qb_col, _sf_col = "redraft_value_14", "redraft_sf_value_14"
        else:
            _1qb_col, _sf_col = "redraft_value", "redraft_sf_value"

    # SF column: prefer the SMOOTHED sf_value. smooth_value_history.py applies its
    # EMA to `value` and `sf_value` only — not to value_sf / the size-specific
    # columns — so reading value_sf first produced a spiky SF line while 1QB (which
    # reads the smoothed `value`) stayed clean. The final point is re-aligned to
    # calibrated_value_sf below, so using the smoothed base keeps the right end
    # value while giving a clean trend.
    # The SF fallback chain stops at SF columns on purpose: a date where the
    # pipeline stored no SF value is a gap (value_sf None), not a point at
    # the 1QB level. Falling back to the 1QB column / base value invented SF
    # points down at the 1QB line, which the chart drew as deep rectangular
    # plunges in the SF series.
    _sf_expr = f"COALESCE(sf_value, {_sf_col})"
    # Same reasoning for 1QB: the smoother only touches `value`, not the
    # size-specific value_8/12/14 columns, so on 8/12/14-team leagues those
    # produced a spiky 1QB line. Prefer the smoothed base `value` (re-scaled to
    # the calibrated endpoint below); fall back to the size column if it's null.
    _1qb_expr = f"COALESCE(value, {_1qb_col})"
    if _redraft:
        if league_size in (8, 14):
            # Unsolved sizes: the size column is NULL on every row, so a
            # direct read returns a full-length all-null series (which the
            # modal then rendered as a flat 0). Serve the base redraft
            # solve for those sizes instead (see the column note above).
            _sf_expr = f"COALESCE({_sf_col}, redraft_sf_value)"
            _1qb_expr = f"COALESCE({_1qb_col}, redraft_value)"
        else:
            _sf_expr = _sf_col
            _1qb_expr = _1qb_col

    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT
                as_of_date,
                player_id,
                name,
                position,
                team,
                {_1qb_expr}                 AS value_1qb,
                {_sf_expr}                  AS value_sf,
                source
            FROM player_value_history
            WHERE source = %s
              AND player_id = %s
              AND as_of_date >= %s
            ORDER BY as_of_date ASC
            """,
            (source, str(player_id), cutoff),
        ).fetchall()
        _cal_row = None
        if not _redraft:
            _cal_row = conn.execute(
                """SELECT calibrated_value_1qb, calibrated_value_sf
                   FROM player_values WHERE player_id = %s""",
                (str(player_id),),
            ).fetchone()

    # Scale historical values to the calibrated scale so the graph matches the
    # current modal value. Use the latest history row's raw value as the
    # denominator so the final graph point scales to exactly the calibrated value.
    _cal_scale_1qb = 1.0
    _cal_scale_sf  = 1.0
    try:
        _last_raw_1qb = float(rows[-1]["value_1qb"]) if rows and rows[-1]["value_1qb"] is not None else 0.0
        # SF scale denominator: the latest row that actually has an SF value
        # (trailing gap dates have none and cannot anchor the scale).
        _last_raw_sf  = 0.0
        for _r in reversed(rows):
            if _r["value_sf"] is not None:
                _last_raw_sf = float(_r["value_sf"])
                break
        if _cal_row:
            if _cal_row["calibrated_value_1qb"] and _last_raw_1qb > 0:
                _cal_scale_1qb = float(_cal_row["calibrated_value_1qb"]) / _last_raw_1qb
            if _cal_row["calibrated_value_sf"] and _last_raw_sf > 0:
                _cal_scale_sf = float(_cal_row["calibrated_value_sf"]) / _last_raw_sf
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

    _use_sf = league_type.lower() == "sf"

    out: list[dict] = []
    prev_val: Optional[float] = None
    for r in rows:
        v1qb = None if r["value_1qb"] is None else float(r["value_1qb"]) * _cal_scale_1qb
        vsf  = None if r["value_sf"] is None else float(r["value_sf"]) * _cal_scale_sf
        # A date with no value in either series is not a point at all:
        # drop it instead of returning a null row. Redraft rows predate
        # tracking (which began in late October 2026) on every dynasty
        # snapshot date, and returning them made an empty/short redraft
        # series look full-length, which defeated the client's honest
        # empty state and rendered as a flat 0. A date where only ONE
        # series is missing stays: that gap is real (see below).
        if v1qb is None and vsf is None:
            continue
        # Primary "value" follows league_type for backwards-compat callers.
        # On a gap date an SF league has no primary value either (None), and
        # the delta chain skips the gap so the next real point is compared
        # against the last real one.
        primary = vsf if _use_sf else v1qb
        delta = None if (prev_val is None or primary is None) else round(primary - prev_val, 1)
        out.append(
            {
                "as_of_date":    str(r["as_of_date"]),
                "player_id":     r["player_id"],
                "name":          r["name"],
                "position":      r["position"],
                "team":          r["team"],
                "value":         None if primary is None else round(primary, 1),
                "value_1qb":     None if v1qb is None else round(v1qb, 1),
                "value_sf":      None if vsf is None else round(vsf, 1),
                "delta_from_prev": delta,
                "source":        r["source"],
            }
        )
        if primary is not None:
            prev_val = primary

    _player_history_cache[_cache_key] = (out, _time.time())
    while len(_player_history_cache) > _PLAYER_HISTORY_MAX:
        _player_history_cache.pop(next(iter(_player_history_cache)), None)
    return out


# Daily-ish cache for top-movers, keyed by the latest snapshot date so it
# auto-invalidates when the cron writes a new value board. The uncached compute
# runs a ~14-query day-search loop + heavy CTE and is hit from several endpoints.
_TOP_MOVERS_CACHE: dict = {}

# Minimum absolute movement for a player to be listed as a riser or a
# faller. Values are stored on a ~1000-point scale and displayed rounded
# to whole numbers, so a move smaller than this is model jitter, not a
# move: without the floor the risers list pads out to the caller's limit
# with +0/+1 players whenever a format's week is mostly down (live
# 2026-12-24: redraft 7d risers tailed +1, +1, +0, +0 while fallers ran
# to -114). Lists run short instead of padding; a side with nobody over
# the floor renders its honest empty state.
_MIN_MOVER_DELTA = 5.0


def get_top_movers(
        *,
        days: int = 7,
        limit: int = 15,
        source: str = "model",
        league_type: str = "1qb",
        league_size: int = 10,
        min_baseline_value: int = 0,
        min_current_value: float = 0.0,
        current_values: dict | None = None,
        scoring_type: str = "dynasty",
) -> dict:
    """Cached wrapper around the (expensive) top-movers computation.

    current_values maps player_id -> the DISPLAYED value (the calibrated +
    FC/DP-zeroed number shown elsewhere); it is intentionally NOT part of the
    cache key because it is stable for a given snapshot date, which the key
    already tracks.

    ``scoring_type="redraft"`` reads the redraft history columns directly
    (same semantics as get_player_value_history's redraft branch): no
    COALESCE to the dynasty value, so a player whose redraft value is NULL
    simply has no mover row.
    """
    _redraft = str(scoring_type or "dynasty").lower() == "redraft"
    init_value_history_db()
    latest = get_latest_snapshot_date(source=source)
    key = (str(latest), days, limit, source, league_type, league_size,
           min_baseline_value, min_current_value,
           "redraft" if _redraft else "dynasty")
    hit = _TOP_MOVERS_CACHE.get(key)
    if hit is not None:
        return hit
    result = _get_top_movers_uncached(
        days=days, limit=limit, source=source, league_type=league_type,
        league_size=league_size, min_baseline_value=min_baseline_value,
        min_current_value=min_current_value, current_values=current_values,
        scoring_type="redraft" if _redraft else "dynasty",
    )
    # Cache only a populated result so a transient empty board doesn't stick.
    if result and (result.get("risers") or result.get("fallers")):
        # Keyed by latest snapshot date — drop entries from older boards.
        for k in [k for k in _TOP_MOVERS_CACHE if k[0] != key[0]]:
            _TOP_MOVERS_CACHE.pop(k, None)
        _TOP_MOVERS_CACHE[key] = result
    return result


def _get_top_movers_uncached(
        *,
        days: int = 7,
        limit: int = 15,
        source: str = "model",
        league_type: str = "1qb",
        league_size: int = 10,
        min_baseline_value: int = 0,
        min_current_value: float = 0.0,
        current_values: dict | None = None,
        scoring_type: str = "dynasty",
) -> dict:
    """
    Try requested window first (ex: 7 days).
    If no baseline exists, fall back to 6, then 5, ... down to 1.

    Args:
        days: Number of days to look back for comparison
        limit: Max number of risers/fallers to return
        source: Source of values ('model', etc.)
        league_type: "1qb" or "sf" (superflex) to determine which value field to use
        league_size: League size (8, 10, 12, 14) to determine which value field to use
        min_baseline_value: Percentage (0-100). old_value must be >= this % of new_value.
            E.g. 10 filters out players who went from ~0 to a real value (just-drafted
            rookies), while keeping established players with genuine movement.
            Scale-independent - works regardless of how history rows were written.
        min_current_value: Drop movers whose CURRENT displayed value is below
            this floor. Only applied when current_values is also provided. The
            raw model-history value can be transiently inflated for washed-up
            players (e.g. while an anchor correction slowly unwinds), but if the
            market has written a player down to ~nothing they don't belong in a
            movers glance. Set to 0 to disable.
        current_values: Map of player_id -> the DISPLAYED value (calibrated and
            FantasyCalc/DynastyProcess-zeroed, i.e. what shows everywhere else on
            the site). Supplied by the caller because that lives at the app layer
            (get_model_value_table_cached). Used together with min_current_value.
            Draft picks aren't in the map, and are excluded from movers
            entirely (see _is_pick_mover_row), so this floor only ever
            applies to players.
    """
    init_value_history_db()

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

    # The value expression for this format must be chosen BEFORE the
    # baseline search: a candidate date only counts as a baseline if it
    # actually carries values in THIS format's column. Snapshot dates
    # predate redraft tracking (which began late October 2026), so an
    # unfiltered search happily picked a September dynasty snapshot as
    # the redraft 90d baseline; every redraft value on it is NULL, the
    # join below dropped every player, and /top-movers?days=90&
    # format=redraft rendered both sides empty while every other combo
    # populated (live 2026-12-24). Counting only rows where the format's
    # own value is present makes the search walk forward to the first
    # date that really has this format's data, and used_days then
    # honestly reports the shorter window.
    if str(scoring_type or "dynasty").lower() == "redraft":
        # Redraft columns hold the WLS solve exactly as stored:
        # read the one column directly, never COALESCE to a
        # dynasty column (a size the WLS never solved is a gap,
        # not a point at the dynasty value). The query's
        # IS NOT NULL filter then drops gap players entirely.
        if league_size == 10:
            value_expr = "redraft_sf_value" if league_type == "sf" else "redraft_value"
        else:
            value_expr = (f"redraft_sf_value_{league_size}" if league_type == "sf"
                          else f"redraft_value_{league_size}")
    else:
        # Fallback chain: size-specific -> 10-team (value_sf=calibrated, sf_value=raw) -> value
        if league_type == "sf" and league_size != 10:
            value_expr = f"COALESCE(sf_value_{league_size}, value_sf, sf_value, value)"
        elif league_type == "sf":
            value_expr = "COALESCE(value_sf, sf_value, value)"
        elif league_size != 10:
            value_expr = f"COALESCE(value_{league_size}, value)"
        else:
            value_expr = "value"

    with get_conn() as conn:
        with conn.cursor() as cur:
            comparison_date = None
            used_days = None

            best_candidate_date = None
            best_candidate_days = None
            best_player_count = 0

            for candidate_days in range(max_days, 0, -1):
                target_date = latest_date - timedelta(days=candidate_days)

                cur.execute(
                    f"""
                    SELECT MAX(as_of_date) AS comparison_date
                    FROM player_value_history
                    WHERE source = %s
                      AND as_of_date <= %s
                      AND {value_expr} IS NOT NULL
                    """,
                    (source, target_date),
                )
                row = cur.fetchone()
                candidate_date = row["comparison_date"] if row else None

                if candidate_date and candidate_date < latest_date:
                    # Check data coverage for this candidate date: only
                    # rows carrying this format's value count.
                    cur.execute(
                        f"""
                        SELECT COUNT(DISTINCT player_id) as player_count
                        FROM player_value_history
                        WHERE source = %s AND as_of_date = %s
                          AND {value_expr} IS NOT NULL
                        """,
                        (source, candidate_date),
                    )
                    coverage_row = cur.fetchone()
                    player_count = coverage_row["player_count"] if coverage_row else 0
                    
                    # Track the best candidate (highest player count)
                    if player_count > best_player_count:
                        best_candidate_date = candidate_date
                        best_candidate_days = candidate_days
                        best_player_count = player_count
                    
                    # Use this date if it has decent coverage (at least 100 players)
                    if player_count >= 100:
                        comparison_date = candidate_date
                        used_days = candidate_days
                        break
            
            # If no date had 100+ players, use the best available date
            if comparison_date is None and best_candidate_date is not None:
                comparison_date = best_candidate_date
                used_days = best_candidate_days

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
                        {value_expr} as value,
                        as_of_date
                    FROM player_value_history
                    WHERE source = %s
                      AND as_of_date = %s
                      AND (position IS NULL OR position <> 'PICK')
                      AND player_id !~ '^[0-9]{{4}}_[0-9]+($|_)'
                    ORDER BY player_id, as_of_date DESC
                ),
                baseline_rows AS (
                    SELECT DISTINCT ON (player_id)
                        player_id,
                        {value_expr} as value,
                        as_of_date
                    FROM player_value_history
                    WHERE source = %s
                      AND as_of_date = %s
                      AND player_id !~ '^[0-9]{{4}}_[0-9]+($|_)'
                    ORDER BY player_id, as_of_date DESC
                )
                SELECT
                    l.player_id,
                    l.name,
                    l.position,
                    l.team,
                    ROUND(b.value, 1) AS old_value,
                    ROUND(l.value, 1) AS new_value,
                    ROUND(l.value - b.value, 1) AS delta
                FROM latest_rows l
                JOIN baseline_rows b
                  ON b.player_id = l.player_id
                WHERE l.value IS NOT NULL 
                  AND b.value IS NOT NULL
                ORDER BY delta DESC, new_value DESC
                """
                , (source, latest_date, source, comparison_date))

            rows = cur.fetchall()

    # Build name map: model table first (covers picks + all players), then players_index
    name_map: dict = {}
    try:
        from utils.utils import load_model_value_table
        for p in (load_model_value_table(apply_calibration=False) or []):
            pid = str(p.get("id") or "")
            nm = p.get("name") or ""
            if pid and nm and nm != "Unknown":
                name_map[pid] = nm
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    try:
        from utils.utils import load_players_index
        for pid, info in (load_players_index() or {}).items():
            if pid not in name_map:
                nm = (info or {}).get("name") or ""
                if nm:
                    name_map[str(pid)] = nm
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

    movers = []
    for row in rows:
        row_dict = dict(row)
        player_id = str(row_dict["player_id"])

        # Picks are never movers (see _is_pick_mover_row): excluded
        # here in the row loop as well as in the SQL above, both before
        # the limit slice, so a pick can never consume a mover slot on
        # any surface, whatever its history delta.
        if _is_pick_mover_row(player_id, row_dict.get("position")):
            continue

        # Suppress players the market values at ~nothing today. Their raw
        # model-history value (new_value/old_value here) can be inflated while an
        # anchor correction unwinds, but the DISPLAYED value - calibrated AND
        # FantasyCalc/DynastyProcess-zeroed, exactly what shows everywhere else -
        # is the truth. current_values is that displayed-value map, supplied by
        # the caller (which has get_model_value_table_cached).
        if min_current_value > 0 and current_values is not None:
            dv = current_values.get(player_id)
            if dv is None or dv < min_current_value:
                continue

        resolved = name_map.get(player_id)
        if resolved:
            row_dict["name"] = resolved
        elif not row_dict.get("name") or row_dict["name"] == "Unknown":
            row_dict["name"] = f"Player {player_id}"

        # Filter out brand-new players (e.g. just-drafted rookies who went from
        # ~0 to a real value).  Require old_value >= new_value * min_baseline_ratio
        # so that scale differences (0-1 vs 0-1000) don't cause false positives.
        if min_baseline_value > 0:
            old_v = float(row_dict.get("old_value") or 0)
            new_v = float(row_dict.get("new_value") or 0)
            # Use ratio: old must be at least min_baseline_value % of new
            ratio = min_baseline_value / 100.0
            if new_v > 0 and old_v < new_v * ratio:
                continue

        # Align the shown numbers to what the modal/rankings display. History
        # stores the RAW model value; users see the calibrated + FC/DP-zeroed
        # value. Rescale new/old/delta by that ratio so the board matches the
        # modal. The percentage (delta/value) is ratio-invariant, so unchanged.
        if current_values is not None:
            disp = current_values.get(player_id)
            raw_new = float(row_dict.get("new_value") or 0)
            if disp is not None and raw_new > 0:
                _r = disp / raw_new
                row_dict["new_value"] = round(disp, 1)
                row_dict["old_value"] = round(float(row_dict.get("old_value") or 0) * _r, 1)
                row_dict["delta"] = round(float(row_dict.get("delta") or 0) * _r, 1)

        movers.append(row_dict)

    # Dead-pick cutoff, kept as a backstop: every pick is already
    # excluded above, so this only guards rows whose pick shape the
    # _is_pick_mover_row check somehow missed.
    movers = _drop_dead_pick_movers(movers, current_pick_cutoff_year())

    # Re-sort by the (possibly rescaled) delta so ordering matches the shown values.
    # The movement floor keeps non-moves off both lists: risers are only
    # genuine risers and fallers only genuine fallers, even when that
    # leaves a side short (or empty) for the window.
    risers = [m for m in sorted(movers, key=lambda x: (x["delta"], x["new_value"]), reverse=True)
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


# ---------------------------------------------------------------------------
# Current-values / as-of readers (moved verbatim from
# dashboard_services.player_value_history, 2026-12-16 consolidation).
# This module is the canonical player_value_history: it is the reader the
# player modal uses (app.py imports get_player_value_history from here)
# and the only snapshot writer. dashboard_services re-exports these names
# so its existing import paths keep working against this one
# implementation.
# ---------------------------------------------------------------------------

# Memoize the (expensive) current-values build: a full player_values scan plus a
# players-index load plus two passes of pick-hierarchy processing. The table is
# refreshed once daily by cron, so a short TTL is safe and removes that work from
# hot request paths (trade eval, trade suggestions, rookie rankings). Callers
# mutate the rows they get back (e.g. FC-zeroing in get_model_value_table_cached
# sets p["value"]=0), so every call is handed an isolated copy of flat scalar
# dicts -- never the cached originals -- preserving the "fresh list per call"
# semantics the direct DB build used to provide.
_CURRENT_VALUES_CACHE: Optional[list] = None
_CURRENT_VALUES_CACHE_TS: float = 0.0
_CURRENT_VALUES_CACHE_TTL: float = 300.0  # seconds


def clear_current_values_cache() -> None:
    """Drop the memoized current-values table so the next call reloads from the
    DB. Call after a cron run alongside the other value-cache flushes so freshly
    rebuilt values are served immediately instead of waiting out the TTL."""
    global _CURRENT_VALUES_CACHE, _CURRENT_VALUES_CACHE_TS
    _CURRENT_VALUES_CACHE = None
    _CURRENT_VALUES_CACHE_TS = 0.0


def get_values_as_of(
        as_of_date: str,
        *,
        source: str = "model",
        league_type: str = "1qb",
        league_size: int = 10,
) -> dict:
    """{player_id: value} from the most recent daily snapshot on or before
    ``as_of_date`` -- i.e. what every player was worth as of that date. Used to
    value a reconstructed past roster with the values that actually applied then.
    Returns {} when no snapshot exists at/*before* the date."""
    try:
        init_value_history_db()
        col = _value_col(league_type, league_size)
        with get_conn() as conn:
            row = conn.execute(
                "SELECT MAX(as_of_date) AS d FROM player_value_history "
                "WHERE source = %s AND as_of_date <= %s",
                (source, as_of_date),
            ).fetchone()
            snap = row and row["d"]
            if not snap:
                return {}
            rows = conn.execute(
                f"SELECT player_id, COALESCE({col}, value) AS value "
                f"FROM player_value_history WHERE source = %s AND as_of_date = %s",
                (source, str(snap)),
            ).fetchall()
        out: dict = {}
        for r in (rows or []):
            try:
                v = float(r["value"])
            except (TypeError, ValueError):
                continue
            if v > 0:
                out[str(r["player_id"])] = v
        return out
    except Exception:
        import logging
        logging.getLogger(__name__).debug(
            "player_value_history: get_values_as_of failed", exc_info=True)
        return {}


def load_latest_value_snapshot(source: str = "model") -> list[dict]:
    """
    Load the most recent value snapshot from the database.
    Returns a list of player dicts in the same format as the JSON file.
    Includes computed fields like search_name and pos_rank.
    """
    from utils.utils import normalize_name

    init_value_history_db()

    latest_date = get_latest_snapshot_date(source=source)
    if not latest_date:
        return []

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                player_id as id,
                name,
                position,
                team,
                value,
                value_sf,
                value_8,
                value_12,
                value_14,
                sf_value_8,
                sf_value_12,
                sf_value_14
            FROM player_value_history
            WHERE source = %s
              AND as_of_date = %s
            ORDER BY value DESC
            LIMIT 600
            """,
            (source, latest_date),
        ).fetchall()

    # Convert to dicts and add computed fields
    players = []
    for row in rows:
        player = dict(row)
        # Add search_name for fuzzy matching
        player["search_name"] = normalize_name(player.get("name", ""))
        players.append(player)

    # Calculate position ranks
    pos_to_indices = {}
    for idx, player in enumerate(players):
        pos = str(player.get("position") or "").upper()
        if not pos or pos == "PICK":
            continue
        pos_to_indices.setdefault(pos, []).append(idx)

    # Standard position ranks (by value)
    for pos, indices in pos_to_indices.items():
        indices.sort(key=lambda i: float(players[i].get("value") or 0.0), reverse=True)
        rank = 1
        for i in indices:
            players[i]["pos_rank"] = rank
            players[i]["pos_rank_label"] = f"{pos}{rank}"
            rank += 1

    # Superflex position ranks (by sf_value)
    sf_pos_to_indices = {}
    for idx, player in enumerate(players):
        pos = str(player.get("position") or "").upper()
        if not pos or pos == "PICK":
            continue
        sf_pos_to_indices.setdefault(pos, []).append(idx)

    for pos, indices in sf_pos_to_indices.items():
        indices.sort(key=lambda i: float(players[i].get("sf_value") or 0.0), reverse=True)
        rank = 1
        for i in indices:
            players[i]["sf_pos_rank"] = rank
            players[i]["sf_pos_rank_label"] = f"{pos}{rank}"
            rank += 1

    # Enrich with age from players_index
    try:
        from utils.utils import load_players_index
        from dashboard_services.service import age_from_bday
        players_index = load_players_index() or {}
        for player in players:
            pid = str(player.get("id") or player.get("player_id") or "")
            if pid and pid != "" and pid in players_index:
                # Use age_from_bday function for consistent 1 decimal place precision
                bday_str = players_index[pid].get("bDay")
                player["age"] = age_from_bday(bday_str)
            else:
                player["age"] = None
    except Exception as e:
        logger.info(f"[load_latest_value_snapshot] Failed to enrich ages: {e}")
        for player in players:
            player["age"] = None

    return players


def load_current_values_from_db() -> list[dict]:
    """
    Load current player and pick values from the player_values table (one row per player/pick,
    updated daily by cron_daily).  Falls back gracefully if the table doesn't
    exist yet or the DB is unavailable.

    Result is memoized for _CURRENT_VALUES_CACHE_TTL; each caller gets an
    isolated copy (rows are mutated downstream), so this is a drop-in speedup
    with the same semantics as the uncached build.

    Size columns: only sizes 10/12 carry a maintained calibrated track —
    cron runs the WLS calibration for league sizes 10 and 12 only, so the
    calibrated_value_8 / calibrated_value_14 columns are frozen leftovers
    from an old run and must NOT shadow the daily-rebuilt raw values
    (they served months-stale numbers, e.g. a player at 717 in 8-team
    while his live value was 379). Sizes 8/14 therefore read raw.
    """
    from utils.utils import normalize_name

    global _CURRENT_VALUES_CACHE, _CURRENT_VALUES_CACHE_TS
    cached = _CURRENT_VALUES_CACHE
    if cached is not None and (time.time() - _CURRENT_VALUES_CACHE_TS) < _CURRENT_VALUES_CACHE_TTL:
        return [dict(p) for p in cached]

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        player_id  AS id,
                        COALESCE(calibrated_value_1qb, value_1qb)           AS value,
                        COALESCE(calibrated_value_sf, value_sf, value_1qb)  AS sf_value,
                        value_1qb  AS model_value,
                        value_sf   AS model_sf_value,
                        value_8                                         AS value_8,
                        COALESCE(calibrated_value_12,     value_12)     AS value_12,
                        value_14                                        AS value_14,
                        sf_value_8                                      AS sf_value_8,
                        COALESCE(calibrated_sf_value_12,  sf_value_12)  AS sf_value_12,
                        sf_value_14                                     AS sf_value_14,
                        calibration_source,
                        calibration_weight,
                        position,
                        pos_rank,
                        pos_rank_label,
                        sf_pos_rank,
                        sf_pos_rank_label,
                        age,
                        team,
                        years_exp,
                        last_updated,
                        rank_change_7d,
                        pos_rank_change_7d,
                        sf_rank_change_7d,
                        sf_pos_rank_change_7d,
                        redraft_value_1qb,
                        redraft_value_sf
                    FROM player_values
                    WHERE value_1qb IS NOT NULL
                      AND value_1qb > 0
                      AND (position IS NULL OR position != 'PICK')
                    ORDER BY value_1qb DESC NULLS LAST
                    """
                )
                rows = cur.fetchall()
    except Exception as e:
        return []

    if not rows:
        return []

    # Load players index for name matching
    from utils.utils import load_players_index
    players_index = load_players_index() or {}

    # Pre-scan picks to build pick-type sets per (year, round).
    # Hierarchy: slot picks (1.01) > bucket picks (Early/Mid/Late) > generic (2027_1)
    _BUCKET_KWORDS = {"early", "mid", "late"}
    _slot_yr_rnd: set = set()    # (yr, rnd) combos that have specific slot picks
    _bucket_yr_rnd: set = set()  # (yr, rnd) combos that have bucket picks
    for row in rows:
        if str(dict(row).get("position") or "").upper() == "PICK":
            _pid = str(dict(row).get("id") or "")
            _pp = _pid.split("_")
            if len(_pp) >= 3:
                _key = (_pp[0], _pp[1])
                if _pp[2].lower() in _BUCKET_KWORDS:
                    _bucket_yr_rnd.add(_key)
                else:
                    try:
                        int(_pp[2])
                        _slot_yr_rnd.add(_key)
                    except ValueError:
                        logger.debug("suppressed exception", exc_info=True)

    assets = []
    for row in rows:
        asset = dict(row)

        # Enforce pick hierarchy: slot > bucket > generic
        if str(asset.get("position") or "").upper() == "PICK":
            _pid = str(asset.get("id") or "")
            _pp = _pid.split("_")
            if len(_pp) >= 2:
                _yr_rnd_key = (_pp[0], _pp[1])
                is_generic = len(_pp) == 2
                is_bucket = len(_pp) >= 3 and _pp[2].lower() in _BUCKET_KWORDS
                if _yr_rnd_key in _slot_yr_rnd:
                    # Slot picks exist → drop bucket and generic
                    if is_generic or is_bucket:
                        continue
                elif _yr_rnd_key in _bucket_yr_rnd:
                    # Bucket picks exist but no slots → drop generic
                    if is_generic:
                        continue

        # Skip players with no value
        value = float(asset.get("value") or 0.0)
        if value <= 0:
            continue
        
                
        # Add name from players index
        player_id = str(asset.get("id"))
        player_data = players_index.get(player_id)
        if player_data:
            asset["name"] = player_data.get("name")
            asset["team"] = asset.get("team") or player_data.get("team")
            
            # Calculate age from birthday if age is not available, using the consistent age_from_bday function
            if not asset.get("age"):
                birthday = player_data.get("bDay")
                if birthday:
                    try:
                        from dashboard_services.service import age_from_bday
                        calculated_age = age_from_bday(birthday)
                        asset["age"] = calculated_age if calculated_age is not None else player_data.get("age")
                    except Exception:
                        asset["age"] = player_data.get("age")
                else:
                    asset["age"] = player_data.get("age")
            else:
                # Ensure existing age is properly rounded to 1 decimal place for consistency
                try:
                    asset["age"] = round(float(asset["age"]), 1)
                except Exception:
                    logger.debug("suppressed exception", exc_info=True)
        
        # Normalise field names expected by the rest of the app
        asset.setdefault("sf_value", asset.get("value") or 0.0)
        
        # Handle search_name differently for picks vs players
        if str(asset.get("position") or "").upper() == "PICK":
            # For picks, use the ID as search name (e.g., "2026_1_01")
            asset["search_name"] = str(asset.get("id") or "")
        else:
            # For players, normalize the actual name
            asset["search_name"] = normalize_name(str(asset.get("name") or asset.get("id") or ""))
        
        # Add league-size variants as the current value (no per-size data in player_values)
        val    = float(asset.get("value")    or 0.0)
        sf_val = float(asset.get("sf_value") or 0.0)
        for sz in (8, 12, 14):
            asset.setdefault(f"value_{sz}",    val)
            asset.setdefault(f"sf_value_{sz}", sf_val)
        
        # Set name for picks if not present
        if str(asset.get("position") or "").upper() == "PICK":
            pick_id = str(asset.get("id") or "")
            # Format pick ID: 2026_1_01 -> 2026 1.01, 2027_1_mid -> 2027 Mid 1st
            if "_" in pick_id:
                parts = pick_id.split("_")
                if len(parts) >= 3:
                    year = parts[0]
                    round_num = parts[1]
                    pick_num = parts[2]

                    # Handle special pick designations
                    _bucket_labels = {"early": "Early", "mid": "Mid", "late": "Late"}
                    _blabel = _bucket_labels.get(pick_num.lower())
                    if _blabel:
                        _rnd_int = int(round_num)
                        _sfx = {1: "st", 2: "nd", 3: "rd"}.get(_rnd_int, "th")
                        asset["name"] = f"{year} {_rnd_int}{_sfx} ({_blabel})"
                    else:
                        # Regular pick number: 01 -> 1.01, 12 -> 1.12
                        try:
                            pick_int = int(pick_num)
                            asset["name"] = f"{year} {round_num}.{pick_num.zfill(2)}"
                        except ValueError:
                            asset["name"] = f"{year} {round_num} {pick_num}"
                else:
                    asset["name"] = pick_id
            else:
                asset["name"] = pick_id
        elif not asset.get("name"):
            asset["name"] = str(asset.get("id") or "")
            
        assets.append(asset)

    # Database already has correct position ranks based on calibrated values
    # No recalculation needed - use the database values directly

    _CURRENT_VALUES_CACHE = assets
    _CURRENT_VALUES_CACHE_TS = time.time()
    return [dict(p) for p in assets]


def load_calibration_overrides() -> dict[str, dict]:
    """
    FC/DP market corrections are now applied directly in get_model_value_table_cached()
    in app.py, where the loaded player values are already available for comparison.
    This function is kept for the load_model_value_table() call path but returns
    empty - the cache path handles corrections without needing an extra DB round-trip.
    """
    return {}


def _value_col(league_type: str = "1qb", league_size: int = 10) -> str:
    """Return the player_value_history column for a given league type/size."""
    sf = league_type.lower() == "sf"
    if sf:
        return {8: "sf_value_8", 12: "sf_value_12", 14: "sf_value_14"}.get(league_size, "value_sf")
    return {8: "value_8", 12: "value_12", 14: "value_14"}.get(league_size, "value")


def _redraft_value_col(league_type: str = "1qb", league_size: int = 10) -> str:
    """Return the player_value_history redraft column for a league type/size."""
    sf = league_type.lower() == "sf"
    if sf:
        return {8: "redraft_sf_value_8", 12: "redraft_sf_value_12", 14: "redraft_sf_value_14"}.get(league_size, "redraft_sf_value")
    return {8: "redraft_value_8", 12: "redraft_value_12", 14: "redraft_value_14"}.get(league_size, "redraft_value")
