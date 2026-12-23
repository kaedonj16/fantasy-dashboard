"""Parity: precomputed trade market values == the endpoint's old aggregate.

/api/trade-database value sorts used to compute, per request,
SUM over player assets of the trade-season weighted_market_value_*
(GROUP BY trade_id). Migration 089 + data_building/trade_intel/
market_value_precompute.py move that total onto the trade row. This
test proves, on a fixture corpus in a real Postgres, that

- recompute_trade_values stores exactly the aggregate's value for
  every trade (both 1QB and SF), including the edge cases: pick-only
  trades, players with no stats row, NULL weighted values, stats from
  the wrong season, and the same player on both sides of one trade;
- ORDER BY on the precomputed column produces the identical trade
  sequence as ORDER BY on the live aggregate, both directions, both
  columns (ties included -- both orderings break ties by id);
- refresh_market_values fills everything in batches and a
  missing-only re-run is a no-op (the backfill's resumability).

Gated on TEST_DATABASE_URL/DATABASE_URL like the other Postgres
integration tests; spins its own schema and drops it afterwards.
"""
from __future__ import annotations

import os
import uuid
from decimal import Decimal

import pytest

psycopg = pytest.importorskip("psycopg")


@pytest.fixture()
def pg():
    url = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL/DATABASE_URL is required for PostgreSQL integration")
    from psycopg.rows import dict_row

    schema = "test_tdbv_" + uuid.uuid4().hex
    conn = psycopg.connect(url, row_factory=dict_row)
    conn.autocommit = True
    conn.execute(f'CREATE SCHEMA "{schema}"')
    conn.execute(f'SET search_path TO "{schema}"')
    conn.execute("""
        CREATE TABLE trade_intel_trades (
            id bigint PRIMARY KEY, season integer NOT NULL,
            market_value_1qb numeric(14,2), market_value_sf numeric(14,2))
    """)
    conn.execute("""
        CREATE TABLE trade_intel_assets (
            id bigserial PRIMARY KEY, trade_id bigint NOT NULL,
            side character(1) NOT NULL, asset_type text NOT NULL,
            player_id text)
    """)
    conn.execute("""
        CREATE TABLE trade_intel_player_stats (
            player_id text NOT NULL, season integer NOT NULL,
            weighted_market_value_1qb numeric(10,2),
            weighted_market_value_sf numeric(10,2))
    """)
    # Stats: p3 has NULL weighted values; p1 also has a 2025 row that
    # must never leak into 2026 trades.
    _cur = conn.cursor()
    _cur.executemany(
        "INSERT INTO trade_intel_player_stats VALUES (%s, %s, %s, %s)",
        [
            ("p1", 2026, Decimal("100.50"), Decimal("200.25")),
            ("p2", 2026, Decimal("50.00"), Decimal("75.00")),
            ("p3", 2026, None, None),
            ("p1", 2025, Decimal("999.00"), Decimal("999.00")),
        ],
    )
    # Trades (all season 2026):
    #   1: p1 + p2            -> 150.50 / 275.25
    #   2: p3 only (NULLs)    -> 0 / 0
    #   3: picks only         -> 0 / 0
    #   4: pX (no stats row)  -> 0 / 0
    #   5: p1 on both sides   -> 201.00 / 400.50 (aggregate sums both rows)
    #   6: p2 only            -> 50.00 / 75.00 (ties with nothing; orders mid)
    _cur.executemany(
        "INSERT INTO trade_intel_trades (id, season) VALUES (%s, 2026)",
        [(i,) for i in range(1, 7)],
    )
    _cur.executemany(
        "INSERT INTO trade_intel_assets (trade_id, side, asset_type, player_id)"
        " VALUES (%s, %s, %s, %s)",
        [
            (1, "a", "player", "p1"), (1, "b", "player", "p2"),
            (2, "a", "player", "p3"), (2, "b", "pick", None),
            (3, "a", "pick", None), (3, "b", "pick", None),
            (4, "a", "player", "pX"), (4, "b", "pick", None),
            (5, "a", "player", "p1"), (5, "b", "player", "p1"),
            (6, "a", "player", "p2"), (6, "b", "pick", None),
        ],
    )
    try:
        yield conn
    finally:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
        conn.close()


# The endpoint's original aggregate, verbatim in shape (per column).
_OLD_AGGREGATE = """
    SELECT t.id AS tid,
           COALESCE(tv.v1, 0) AS v1, COALESCE(tv.vsf, 0) AS vsf
    FROM trade_intel_trades t
    LEFT JOIN (
        SELECT a.trade_id AS tid,
               SUM(COALESCE(s.weighted_market_value_1qb, 0)) AS v1,
               SUM(COALESCE(s.weighted_market_value_sf, 0)) AS vsf
        FROM trade_intel_assets a
        JOIN trade_intel_trades tt ON tt.id = a.trade_id AND tt.season = %s
        LEFT JOIN trade_intel_player_stats s
          ON s.player_id = a.player_id AND s.season = tt.season
        WHERE a.asset_type = 'player'
        GROUP BY a.trade_id
    ) tv ON tv.tid = t.id
    WHERE t.season = %s
"""


def test_precomputed_values_equal_live_aggregate(pg):
    from data_building.trade_intel.market_value_precompute import (
        recompute_trade_values,
    )

    expected = {
        r["tid"]: (r["v1"], r["vsf"])
        for r in pg.execute(_OLD_AGGREGATE, (2026, 2026)).fetchall()
    }
    # Sanity: the fixture expectations themselves.
    assert expected[1] == (Decimal("150.50"), Decimal("275.25"))
    assert expected[2] == (Decimal("0"), Decimal("0"))
    assert expected[3] == (Decimal("0"), Decimal("0"))
    assert expected[4] == (Decimal("0"), Decimal("0"))
    assert expected[5] == (Decimal("201.00"), Decimal("400.50"))

    n = recompute_trade_values(pg, [1, 2, 3, 4, 5, 6])
    assert n == 6
    stored = {
        r["id"]: (r["market_value_1qb"], r["market_value_sf"])
        for r in pg.execute(
            "SELECT id, market_value_1qb, market_value_sf FROM trade_intel_trades"
        ).fetchall()
    }
    assert stored == expected


def test_sort_order_parity_both_directions_both_columns(pg):
    from data_building.trade_intel.market_value_precompute import (
        recompute_trade_values,
    )

    recompute_trade_values(pg, [1, 2, 3, 4, 5, 6])
    for col_i, pre in ((0, "market_value_1qb"), (1, "market_value_sf")):
        agg_col = "v1" if col_i == 0 else "vsf"
        for direction, tiebreak in (("DESC", "DESC"), ("ASC", "ASC")):
            old_order = [
                r["tid"]
                for r in pg.execute(
                    f"SELECT tid FROM ({_OLD_AGGREGATE}) agg "
                    f"ORDER BY agg.{agg_col} {direction}, agg.tid {tiebreak}",
                    (2026, 2026),
                ).fetchall()
            ]
            new_order = [
                r["id"]
                for r in pg.execute(
                    f"SELECT id FROM trade_intel_trades "
                    f"ORDER BY {pre} {direction}, id {tiebreak}"
                ).fetchall()
            ]
            assert new_order == old_order, (pre, direction, new_order, old_order)


def test_refresh_fills_in_batches_and_missing_only_resumes(pg):
    from data_building.trade_intel.market_value_precompute import (
        refresh_market_values,
    )

    result = refresh_market_values(pg, batch_size=2)
    assert result["trades"] == 6
    assert result["batches"] == 3
    nulls = pg.execute(
        "SELECT COUNT(*) AS n FROM trade_intel_trades "
        "WHERE market_value_1qb IS NULL OR market_value_sf IS NULL"
    ).fetchone()["n"]
    assert nulls == 0
    # A missing-only re-run after a complete fill walks nothing.
    assert refresh_market_values(pg, batch_size=2, missing_only=True)["trades"] == 0
    # Null one row back out: missing-only picks up exactly that row.
    pg.execute("UPDATE trade_intel_trades SET market_value_1qb = NULL WHERE id = 4")
    assert refresh_market_values(pg, batch_size=2, missing_only=True)["trades"] == 1
    row = pg.execute(
        "SELECT market_value_1qb FROM trade_intel_trades WHERE id = 4"
    ).fetchone()
    assert row["market_value_1qb"] == Decimal("0")
