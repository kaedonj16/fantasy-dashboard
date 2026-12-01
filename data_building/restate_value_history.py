"""
Restate recent player_value_history snapshots onto a corrected value basis
after a value-formula change (the 2026-11-30 1QB QB/TE + anchor fix).

Why this exists
---------------
player_value_history snapshots are written on the OLD formula's basis. The
consumers that compare across the fix date — rank_change_7d / pos_rank
changes in the board build (which re-rank the snapshot pool from snapshot
VALUES), the top-movers queries, and the player modal history chart — would
read the correction as a market crash: Josh Allen's snapshot value was
~726 on the inflated basis, so the first corrected board (~540) would show
a phantom ~-26% 7-day move and a double-digit rank plunge that no trade or
game caused. The same applied, smaller, to Bowers / McBride / Gibbs.

What it does
------------
For every snapshot in the restatement window (default: the 14 days before
the fix date, covering the 7-day rank window plus the movers windows),
each player's stored dynasty values are rescaled by that player's own
correction ratio:

    ratio = corrected_current_value / pre_fix_snapshot_value

where the pre-fix snapshot is the player's LATEST snapshot before the fix
date and the corrected current value is the player's post-fix value in
player_values (COALESCE(calibrated, raw), the served track). The ratio is
computed per value column (value, sf_value, and the league-size variants)
so each column lands exactly on its corrected current value at the window
edge, while the player's real day-to-day movement INSIDE the window is
preserved proportionally. Redraft columns are untouched: the fix is
dynasty-only.

Run order at deploy time: (1) deploy the formula fix, (2) run one corrected
daily value build with VALUE_MOVE_CAP_OVERRIDE set so player_values holds
the corrected board, (3) run this script (dry-run first), (4) unset the
override. Running it before step 2 would restate history onto the still-
inflated current values and do nothing.

Production timeout / chunking
-----------------------------
dashboard_services.db's pool configure hook runs
``SET statement_timeout = PG_STATEMENT_TIMEOUT_MS`` (default 60s) on every
pooled connection AFTER connect, so PGOPTIONS cannot override it — and a
single statement scanning 14 days of player_value_history exceeds 60s on
the small production Postgres (psycopg.errors.QueryCanceled, hit in the
Render shell 2026-12-01). This script therefore raises its own session
statement_timeout to 900s immediately after each checkout, and chunks the
work so no single statement carries the whole window: the pre-fix anchor
read runs in per-player batches, the window read runs per snapshot date,
and the apply writes run in fixed-size executemany batches.

Dry-run by default; pass --apply to write.

Usage (Render shell, repo root):
    python data_building/restate_value_history.py                 # report only
    python data_building/restate_value_history.py --apply         # write
    python data_building/restate_value_history.py --days 21 --apply
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DAYS = 14
SOURCE = "model"
VALUE_COLS = ["value", "sf_value", "value_8", "value_12", "value_14",
              "sf_value_8", "sf_value_12", "sf_value_14"]
# player_values column that carries the corrected value for each history col.
CURRENT_COLS = {
    "value": "value_1qb",
    "sf_value": "value_sf",
    "value_8": "value_8",
    "value_12": "value_12",
    "value_14": "value_14",
    "sf_value_8": "sf_value_8",
    "sf_value_12": "sf_value_12",
    "sf_value_14": "sf_value_14",
}
# The db pool pins every session to PG_STATEMENT_TIMEOUT_MS (default 60s);
# this one-off repair needs far longer per statement on the small
# production instance, so each checkout raises its own session timeout
# before doing any work (see module docstring).
SESSION_TIMEOUT = "900s"
# Chunk sizes so no single statement scans/writes the whole window.
PLAYER_BATCH_SIZE = 200
WRITE_BATCH_SIZE = 500

_UPDATE_SQL = """
    UPDATE player_value_history
       SET value = %(value)s, sf_value = %(sf_value)s,
           value_8 = %(value_8)s, value_12 = %(value_12)s,
           value_14 = %(value_14)s,
           sf_value_8 = %(sf_value_8)s,
           sf_value_12 = %(sf_value_12)s,
           sf_value_14 = %(sf_value_14)s
     WHERE as_of_date = %(as_of_date)s AND player_id = %(player_id)s
       AND source = %(source)s
    """


def correction_ratio(pre_fix_value, corrected_value) -> float | None:
    """Ratio that maps the pre-fix basis onto the corrected basis.

    Returns None when there is nothing honest to scale by: no pre-fix
    snapshot value (player is new — no history cliff can exist for him),
    or no corrected current value (player left the board — his history
    stays as recorded). A corrected value of 0 with a real pre-fix value
    IS a real ratio (0.0): the player was removed by the correction.
    """
    if pre_fix_value is None or corrected_value is None:
        return None
    pre = float(pre_fix_value)
    if pre <= 0:
        return None
    return float(corrected_value) / pre


def restated_value(snapshot_value, ratio) -> float | None:
    """Apply a correction ratio to one snapshot value (None stays None)."""
    if snapshot_value is None or ratio is None:
        return snapshot_value
    return round(float(snapshot_value) * float(ratio), 2)


def window_start(fix_date: date, days: int = DEFAULT_DAYS) -> date:
    """First snapshot date restated: ``days`` before the fix date."""
    return fix_date - timedelta(days=max(int(days), 1))


def _set_session_timeout(conn) -> None:
    """Raise this session's statement_timeout above the pool default.

    get_conn() hands out pooled connections whose configure hook already
    ran ``SET statement_timeout = 60000`` (or PG_STATEMENT_TIMEOUT_MS);
    a session-level SET here is the only thing that wins over it —
    PGOPTIONS is applied at connect time, before the hook overwrites it.
    Must run before any other statement on the connection.
    """
    conn.execute(f"SET statement_timeout = '{SESSION_TIMEOUT}'")


def _load_corrected(conn) -> dict:
    """Corrected current values (served track: calibrated first)."""
    cur_rows = conn.execute(
        """
        SELECT player_id,
               COALESCE(calibrated_value_1qb, value_1qb) AS value_1qb,
               COALESCE(calibrated_value_sf, value_sf) AS value_sf,
               value_8 AS value_8,
               COALESCE(calibrated_value_12, value_12) AS value_12,
               value_14 AS value_14,
               sf_value_8 AS sf_value_8,
               COALESCE(calibrated_sf_value_12, sf_value_12) AS sf_value_12,
               sf_value_14 AS sf_value_14
        FROM player_values
        """
    ).fetchall()
    return {str(r["player_id"]): dict(r) for r in cur_rows}


def _load_pre_fix(conn, player_ids: list[str], fix_date: date) -> dict:
    """Latest pre-fix snapshot per player = the inflated basis anchor.

    Chunked by player batch: one DISTINCT ON statement over the whole
    history table is exactly the query production cancelled.
    """
    pre_fix: dict[str, dict] = {}
    for i in range(0, len(player_ids), PLAYER_BATCH_SIZE):
        batch = player_ids[i:i + PLAYER_BATCH_SIZE]
        rows = conn.execute(
            """
            SELECT DISTINCT ON (player_id) player_id, value, sf_value,
                   value_8, value_12, value_14,
                   sf_value_8, sf_value_12, sf_value_14
            FROM player_value_history
            WHERE source = %s AND as_of_date < %s AND player_id = ANY(%s)
            ORDER BY player_id, as_of_date DESC
            """,
            (SOURCE, fix_date, batch),
        ).fetchall()
        for r in rows:
            pre_fix[str(r["player_id"])] = dict(r)
    return pre_fix


def _window_dates(conn, start: date, fix_date: date) -> list[date]:
    """Snapshot dates inside the restatement window, ascending."""
    rows = conn.execute(
        """
        SELECT DISTINCT as_of_date
        FROM player_value_history
        WHERE source = %s AND as_of_date >= %s AND as_of_date < %s
        ORDER BY as_of_date
        """,
        (SOURCE, start, fix_date),
    ).fetchall()
    return [r["as_of_date"] for r in rows]


def _load_window_day(conn, day: date) -> list:
    """One snapshot date's rows (one bounded statement per date)."""
    return conn.execute(
        """
        SELECT as_of_date, player_id, value, sf_value,
               value_8, value_12, value_14,
               sf_value_8, sf_value_12, sf_value_14
        FROM player_value_history
        WHERE source = %s AND as_of_date = %s
        ORDER BY player_id
        """,
        (SOURCE, day),
    ).fetchall()


def restate_history(*, fix_date: date | None = None, days: int = DEFAULT_DAYS,
                    apply: bool = False) -> dict:
    from dashboard_services.db import get_conn

    fix_date = fix_date or date.today()
    start = window_start(fix_date, days)
    logger.info("[restate] fix_date=%s window=[%s, %s) apply=%s",
                fix_date, start, fix_date, apply)

    updates: list[tuple] = []
    touched_players: set[str] = set()
    rows_in_window = 0
    with get_conn() as conn:
        _set_session_timeout(conn)
        corrected = _load_corrected(conn)
        pre_fix = _load_pre_fix(conn, sorted(corrected), fix_date)

        ratios: dict[str, dict[str, float | None]] = {}
        for pid, cur in corrected.items():
            pre = pre_fix.get(pid)
            if pre is None:
                continue
            ratios[pid] = {
                col: correction_ratio(pre.get(col), cur.get(CURRENT_COLS[col]))
                for col in VALUE_COLS
            }

        # Window read + restate math, one snapshot date at a time.
        for day in _window_dates(conn, start, fix_date):
            for r in _load_window_day(conn, day):
                rows_in_window += 1
                pid = str(r["player_id"])
                pr = ratios.get(pid)
                if pr is None:
                    continue
                new_vals = {col: restated_value(r[col], pr[col])
                            for col in VALUE_COLS}
                if any(new_vals[col] != r[col] for col in VALUE_COLS):
                    updates.append((new_vals, r["as_of_date"], pid))
                    touched_players.add(pid)

    logger.info("[restate] %d snapshot rows in window, %d to restate "
                "across %d players", rows_in_window, len(updates),
                len(touched_players))
    for pid in sorted(touched_players)[:10]:
        pr = ratios[pid]
        if pr.get("value"):
            logger.info("[restate]   %s 1QB ratio=%.3f", pid, pr["value"])

    if not apply:
        logger.info("[restate] Dry run — no changes written.")
        return {"rows_in_window": rows_in_window, "rows_restated": 0,
                "players_restated": len(touched_players), "dry_run": True,
                "would_restate": len(updates)}

    with get_conn() as conn:
        _set_session_timeout(conn)
        with conn.cursor() as cur:
            for i in range(0, len(updates), WRITE_BATCH_SIZE):
                cur.executemany(
                    _UPDATE_SQL,
                    [
                        {**vals, "as_of_date": d, "player_id": pid,
                         "source": SOURCE}
                        for vals, d, pid in updates[i:i + WRITE_BATCH_SIZE]
                    ],
                )
    logger.info("[restate] Done. %d rows restated.", len(updates))
    return {"rows_in_window": rows_in_window, "rows_restated": len(updates),
            "players_restated": len(touched_players), "dry_run": False}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true",
                    help="Write the restatement (default is dry-run).")
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS,
                    help="Restate snapshots this many days before the fix "
                         "date (default %(default)s).")
    ap.add_argument("--fix-date", default=None,
                    help="Date the corrected board first landed "
                         "(YYYY-MM-DD, default today).")
    args = ap.parse_args()
    fix = date.fromisoformat(args.fix_date) if args.fix_date else None
    result = restate_history(fix_date=fix, days=args.days, apply=args.apply)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
