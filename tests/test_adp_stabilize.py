"""Tests for the ADP stabilization change (December 2026):

1. A next-season segment in its offseason formation period quotes a
   30-day Live window instead of 14 (adp_service.live_adp_window_days),
   and the Draft Database basis line names the window actually used.
2. Live-window ADPs are shrunk toward the same segment's season
   aggregate (adp_service.shrink_adp_value, applied inside
   fetch_crawler_adp_live_segment), so a thin window's one-draft
   swings stop quoting as market prices while a deep window barely
   moves.

The window rule is pinned with explicit dates (never "today"), and
the shrinkage fixture is built from the real December 2026 2027
Superflex startup market (Gibbs ~2.1, JSN ~2.9, Bijan ~3.4,
Chase ~4.8 over ~43 drafts).
"""
from __future__ import annotations

import math
from datetime import date

import pytest

pytest.importorskip("pandas")

from flask import Flask

import dashboard_services.db as dbmod
import routes.draft_db_bp as ddb
from dashboard_services import adp_service


@pytest.fixture(autouse=True)
def _clear_segment_cache():
    adp_service._SEGMENT_CACHE.clear()
    yield
    adp_service._SEGMENT_CACHE.clear()


# ── Window rule ─────────────────────────────────────────────────────────────

def test_window_next_season_formation_period_is_30():
    w = adp_service.live_adp_window_days
    # December 2026: the 2027 segment is next season and forming.
    assert w(2027, date(2026, 12, 1)) == 30
    assert w(2027, date(2026, 12, 23)) == 30
    # January/February 2027 still belong to the 2026 calendar season,
    # so 2027 is still the next season in its formation period.
    assert w(2027, date(2027, 1, 15)) == 30
    assert w(2027, date(2027, 2, 28)) == 30


def test_window_everything_else_stays_14():
    w = adp_service.live_adp_window_days
    # Next season, but before the formation period opens in December.
    assert w(2027, date(2026, 9, 1)) == 14
    assert w(2027, date(2026, 11, 30)) == 14
    # The current season, even in December/January.
    assert w(2026, date(2026, 12, 23)) == 14
    assert w(2026, date(2027, 1, 15)) == 14
    # 2027 once it IS the current season (March 2027 onward).
    assert w(2027, date(2027, 3, 1)) == 14
    assert w(2027, date(2027, 8, 15)) == 14
    # A past season, and a season two years out (not "next").
    assert w(2025, date(2026, 12, 23)) == 14
    assert w(2028, date(2026, 12, 23)) == 14
    # Unresolvable season degrades to the standard window.
    assert w("junk", date(2026, 12, 23)) == 14
    assert adp_service.BRFANTASY_LIVE_DAYS == 14
    assert adp_service.BRFANTASY_LIVE_DAYS_NEXT_SEASON == 30


# ── Shrinkage math ──────────────────────────────────────────────────────────

def test_shrinkage_k_is_10():
    assert adp_service.ADP_SHRINKAGE_K == 10


def test_shrinkage_tiny_sample_moves_materially():
    # n=2 against k=10: the aggregate carries 5/6 of the weight, so a
    # window price 30 picks from the aggregate lands 25 of them back.
    assert adp_service.shrink_adp_value(30.0, 60.0, 2) == 55.0


def test_shrinkage_large_sample_barely_moves():
    # n=200: k is ~5% of the weight; a 30-pick gap closes by ~1.4.
    shrunk = adp_service.shrink_adp_value(30.0, 60.0, 200)
    assert shrunk == pytest.approx((200 * 30.0 + 10 * 60.0) / 210)
    assert 0 < shrunk - 30.0 < 2.0


def test_shrinkage_missing_values_pass_through():
    s = adp_service.shrink_adp_value
    assert s(30.0, None, 5) == 30.0      # no aggregate row: keep window
    assert s(None, 60.0, 5) is None      # no window price: nothing to do
    assert s(30.0, 60.0, 0) == 60.0      # no observations: all aggregate


# ── Fake DB for the segment functions ───────────────────────────────────────

def _percentile_disc(sorted_vals, frac):
    idx = max(1, math.ceil(frac * len(sorted_vals)))
    return sorted_vals[idx - 1]


class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _StabConn:
    """Routes execute() by SQL substring, like test_adp_segment's fake:
    adp_rows serve the season aggregate, live_rows the Live window."""

    def __init__(self, adp_rows=None, live_rows=None, picks=None,
                 season_count=0, recent=0, raw_picks=None):
        self.adp_rows = adp_rows or []
        self.live_rows = live_rows or []
        self.picks = picks or {}
        self.season_count = season_count
        self.recent = recent
        self.raw_picks = raw_picks or {}
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, query, params=()):
        self.queries.append((query, list(params or ())))
        q = " ".join(query.split())
        if "percentile_disc" in q and "ANY(%s)" in q:
            out = []
            for pid in params[-1]:
                vals = sorted(self.picks.get(str(pid)) or [])
                if not vals:
                    continue
                out.append({
                    "player_id": str(pid),
                    "high_pick": _percentile_disc(vals, 0.05),
                    "low_pick": _percentile_disc(vals, 0.95),
                })
            return _Cursor(out)
        if "COUNT(*) AS n FROM draft_adp_drafts" in q:
            if "d.num_teams" in q and "draft_adp_drafts d" not in q:
                raise AssertionError(
                    "count query uses d. alias without aliasing the table")
            n = self.recent if "make_interval" in q else self.season_count
            return _Cursor([{"n": n}])
        if "FROM draft_adp " in q:
            rows = self.adp_rows
            if "sample_size >= %s" in q or "SUM(sample_size) >= %s" in q:
                floor = params[-2] if "LIMIT %s" in q else params[-1]
                rows = [r for r in rows
                        if int(r.get("sample_size") or 0) >= floor]
            return _Cursor(rows)
        if "make_interval" in q and "GROUP BY" in q:
            rows = self.live_rows
            if "HAVING COUNT(*) >= %s" in q:
                floor = params[-2]  # trailing param is the LIMIT
                rows = [r for r in rows
                        if int(r.get("sample_size") or 0) >= floor]
            return _Cursor(rows)
        if "GROUP BY" in q and "draft_adp_picks" in q:
            floor = params[-2]  # raw-picks season fallback, LIMIT last
            out = []
            for pid, vals in self.raw_picks.items():
                if len(vals) < floor:
                    continue
                svals = sorted(vals)
                out.append({
                    "player_id": pid,
                    "avg_pick": round(sum(vals) / len(vals), 2),
                    "std_pick": 1.0,
                    "avg_round": round(sum(vals) / len(vals) / 12, 2),
                    "high_pick": _percentile_disc(svals, 0.05),
                    "low_pick": _percentile_disc(svals, 0.95),
                    "drafts": len(vals),
                    "sample_size": len(vals),
                })
            out.sort(key=lambda r: r["avg_pick"])
            return _Cursor(out)
        return _Cursor([])


def _use(monkeypatch, conn):
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    return conn


# ── Shrinkage inside the Live segment ───────────────────────────────────────

# The December 2026 2027 SF startup market: window ADPs over ~43
# drafts, season aggregates a step behind them (the aggregate still
# holds the segment's earlier, thinner drafts).
_AGG_ROWS = [
    {"player_id": "gibbs", "avg_pick": 2.50, "std_pick": 1.4,
     "avg_round": 1.0, "sample_size": 200},
    {"player_id": "jsn", "avg_pick": 4.00, "std_pick": 2.2,
     "avg_round": 1.0, "sample_size": 190},
    {"player_id": "bijan", "avg_pick": 3.90, "std_pick": 2.0,
     "avg_round": 1.0, "sample_size": 195},
    {"player_id": "chase", "avg_pick": 5.50, "std_pick": 2.6,
     "avg_round": 1.0, "sample_size": 185},
    {"player_id": "thinman", "avg_pick": 45.0, "std_pick": 9.0,
     "avg_round": 4.0, "sample_size": 150},
]
_LIVE_ROWS = [
    {"player_id": "gibbs", "avg_pick": 2.06, "std_pick": 1.1,
     "avg_round": 1.0, "sample_size": 43, "drafts": 43,
     "high_pick": 1, "low_pick": 5},
    {"player_id": "jsn", "avg_pick": 2.94, "std_pick": 1.8,
     "avg_round": 1.0, "sample_size": 43, "drafts": 43,
     "high_pick": 1, "low_pick": 8},
    {"player_id": "bijan", "avg_pick": 3.35, "std_pick": 1.6,
     "avg_round": 1.0, "sample_size": 42, "drafts": 43,
     "high_pick": 1, "low_pick": 7},
    {"player_id": "chase", "avg_pick": 4.82, "std_pick": 2.1,
     "avg_round": 1.0, "sample_size": 43, "drafts": 43,
     "high_pick": 2, "low_pick": 11},
    {"player_id": "thinman", "avg_pick": 15.0, "std_pick": 3.0,
     "avg_round": 2.0, "sample_size": 6, "drafts": 43,
     "high_pick": 9, "low_pick": 22},
    {"player_id": "noagg", "avg_pick": 20.0, "std_pick": 4.0,
     "avg_round": 2.0, "sample_size": 8, "drafts": 43,
     "high_pick": 12, "low_pick": 30},
]


def test_live_segment_shrinks_toward_aggregate(monkeypatch):
    _use(monkeypatch, _StabConn(adp_rows=_AGG_ROWS, live_rows=_LIVE_ROWS))
    out = adp_service.fetch_crawler_adp_live_segment(
        2027, True, "startup", num_teams=12, days=30)
    by_id = {r["player_id"]: r for r in out}
    # Deep samples move a little, exactly by the formula.
    assert by_id["gibbs"]["adp"] == 2.14   # (43*2.06 + 10*2.50) / 53
    assert by_id["jsn"]["adp"] == 3.14     # (43*2.94 + 10*4.00) / 53
    assert by_id["bijan"]["adp"] == 3.46   # (42*3.35 + 10*3.90) / 52
    assert by_id["chase"]["adp"] == 4.95   # (43*4.82 + 10*5.50) / 53
    # A 6-draft sample 30 picks from its aggregate lands most of the
    # way back: (6*15 + 10*45) / 16 = 33.75, and its round follows.
    assert by_id["thinman"]["adp"] == 33.75
    assert by_id["thinman"]["avg_round"] == 4.5
    # No aggregate row: the window price is served untouched.
    assert by_id["noagg"]["adp"] == 20.0
    # The window's own facts (sample, drafts, range, std) never move.
    assert by_id["gibbs"]["sample_size"] == 43
    assert by_id["gibbs"]["drafts"] == 43
    assert by_id["gibbs"]["high_pick"] == 1
    assert by_id["gibbs"]["std_pick"] == 1.1


def test_live_segment_top_order_survives_shrinkage(monkeypatch):
    _use(monkeypatch, _StabConn(adp_rows=_AGG_ROWS, live_rows=_LIVE_ROWS))
    out = adp_service.fetch_crawler_adp_live_segment(
        2027, True, "startup", num_teams=12, days=30)
    assert [r["player_id"] for r in out[:4]] == [
        "gibbs", "jsn", "bijan", "chase"]


def test_season_aggregate_itself_is_not_shrunk(monkeypatch):
    # The aggregate is the anchor: serving it directly returns its
    # stored values, never a shrunk version of themselves.
    _use(monkeypatch, _StabConn(adp_rows=_AGG_ROWS, live_rows=_LIVE_ROWS))
    out = adp_service.fetch_crawler_adp_segment(
        2027, True, "startup", num_teams=12)
    by_id = {r["player_id"]: r for r in out}
    assert by_id["gibbs"]["adp"] == 2.50
    assert by_id["thinman"]["adp"] == 45.0


def test_live_segment_without_aggregate_keeps_window_prices(monkeypatch):
    # A segment the aggregate cannot serve at all (no rows, no raw
    # drafts): the Live rows pass through exactly as computed.
    _use(monkeypatch, _StabConn(adp_rows=[], live_rows=_LIVE_ROWS,
                                season_count=0))
    out = adp_service.fetch_crawler_adp_live_segment(
        2027, True, "startup", num_teams=12, days=30)
    by_id = {r["player_id"]: r for r in out}
    assert by_id["gibbs"]["adp"] == 2.06
    assert by_id["thinman"]["adp"] == 15.0


# ── Route: the basis line names the window actually used ────────────────────

def _app(monkeypatch, conn):
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(ddb.draft_db_bp)
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    monkeypatch.setattr(ddb, "_players_map", lambda: {
        "p2": {"name": "Player Two", "pos": "RB", "team": "SF",
               "espnID": "222"},
    })
    ddb._COUNT_CACHE.clear()
    ddb._BOARD_CACHE.clear()
    return app.test_client()


_LIVE_P2 = [{"player_id": "p2", "avg_pick": 4.0, "std_pick": 1.0,
             "avg_round": 1.0, "sample_size": 18, "drafts": 18,
             "high_pick": 2, "low_pick": 7}]


def _live_query_params(conn):
    return [params for q, params in conn.queries
            if "make_interval" in " ".join(q.split())
            and "GROUP BY" in " ".join(q.split())]


def test_adp_api_next_season_quotes_30_day_window(monkeypatch):
    # The rule fires (formation period): the count, the fetch and the
    # basis line all use 30 days, and the line says so.
    monkeypatch.setattr(adp_service, "live_adp_window_days",
                        lambda season, on_date=None: 30)
    conn = _use(monkeypatch, _StabConn(live_rows=_LIVE_P2, recent=20))
    client = _app(monkeypatch, conn)
    data = client.get(
        "/api/draft-database/adp?season=2027&draft_type=startup"
        "&league_type=sf").get_json()
    assert data["basis"] == "live"
    assert data["basis_line"].startswith(
        "Live ADP: based on 20 drafts from the last 30 days")
    assert data["items"][0]["adp"] == 4.0
    # Both the window count and the Live fetch were asked for 30 days.
    count_params = [params for q, params in conn.queries
                    if "COUNT(*) AS n" in " ".join(q.split())
                    and "make_interval" in " ".join(q.split())]
    assert count_params and all(30 in p for p in count_params)
    assert _live_query_params(conn)
    assert all(30 in p for p in _live_query_params(conn))


def test_adp_api_standard_segment_quotes_14_day_window(monkeypatch):
    monkeypatch.setattr(adp_service, "live_adp_window_days",
                        lambda season, on_date=None: 14)
    conn = _use(monkeypatch, _StabConn(live_rows=_LIVE_P2, recent=20))
    client = _app(monkeypatch, conn)
    data = client.get(
        "/api/draft-database/adp?season=2026&draft_type=startup"
        "&league_type=sf").get_json()
    assert data["basis"] == "live"
    assert data["basis_line"].startswith(
        "Live ADP: based on 20 drafts from the last 14 days")
    assert _live_query_params(conn)
    assert all(14 in p for p in _live_query_params(conn))
