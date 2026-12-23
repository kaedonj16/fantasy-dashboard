"""Focused tests for adp_service's segment-rich crawler ADP functions
(fetch_crawler_adp_segment / fetch_crawler_adp_live_segment /
count_crawler_adp_segment_drafts) -- the single source of truth the
Draft Database ADP view reads, sharing floors and windows with the
rankings page's BR Fantasy / BR Fantasy Live sources.

The fake connection computes percentile_disc for the high/low query
from raw pick lists, so the trimmed-range test is a real proof: one
fluke draft cannot set a player's low pick.
"""
from __future__ import annotations

import math

import pytest

import dashboard_services.db as dbmod
from dashboard_services import adp_service


@pytest.fixture(autouse=True)
def _clear_segment_cache():
    # Segment results are cached for 600s (see _segment_cached); each
    # test installs its own fake connection, so start from a cold cache.
    adp_service._SEGMENT_CACHE.clear()
    yield
    adp_service._SEGMENT_CACHE.clear()


def _percentile_disc(sorted_vals, frac):
    """Postgres percentile_disc: the first value whose cumulative
    fraction reaches frac."""
    idx = max(1, math.ceil(frac * len(sorted_vals)))
    return sorted_vals[idx - 1]


class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _SegConn:
    """Routes execute() by SQL substring to canned/computed rows."""

    def __init__(self, adp_rows=None, picks=None, live_rows=None,
                 season_count=0, live_count=0):
        self.adp_rows = adp_rows or []
        self.picks = picks or {}  # player_id -> [pick_no, ...]
        self.live_rows = live_rows or []
        self.season_count = season_count
        self.live_count = live_count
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
            n = self.live_count if "make_interval" in q else self.season_count
            return _Cursor([{"n": n}])
        if "FROM draft_adp " in q:
            rows = self.adp_rows
            if "sample_size >= %s" in q:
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
        return _Cursor([])


def _use(monkeypatch, conn):
    monkeypatch.setattr(dbmod, "get_conn", lambda: conn)
    return conn


# ── Season segment ──────────────────────────────────────────────────────────

def test_segment_season_floor_20(monkeypatch):
    rows = [
        {"player_id": "p1", "avg_pick": 3.5, "std_pick": 1.2,
         "avg_round": 1.0, "sample_size": 40},
        {"player_id": "p2", "avg_pick": 2.0, "std_pick": 0.5,
         "avg_round": 1.0, "sample_size": 19},
    ]
    _use(monkeypatch, _SegConn(adp_rows=rows,
                               picks={"p1": [3] * 40, "p2": [2] * 19}))
    out = adp_service.fetch_crawler_adp_segment(
        2026, False, "startup", num_teams=12)
    # p2 has the better raw average but only 19 drafts: below the
    # season floor of 20 (fetch_crawler_adp's min_samples), so it is
    # excluded exactly as a one-draft fluke at pick 1 would be.
    assert [r["player_id"] for r in out] == ["p1"]
    r = out[0]
    assert r["adp"] == 3.5 and r["avg_round"] == 1.0
    assert r["std_pick"] == 1.2 and r["sample_size"] == 40


def test_segment_season_hilo_trims_outlier(monkeypatch):
    # 40 picks clustered at 3-8 plus ONE fluke draft at pick 25: the
    # 95th percentile must stay inside the cluster, so the fluke does
    # not become the player's low pick.
    cluster = [3, 4, 5, 6, 7, 8] * 6 + [4, 5, 6, 7]
    picks = cluster + [25]
    assert len(picks) == 41
    rows = [{"player_id": "gibbs", "avg_pick": 5.4, "std_pick": 3.1,
             "avg_round": 1.0, "sample_size": 41}]
    _use(monkeypatch, _SegConn(adp_rows=rows, picks={"gibbs": picks}))
    out = adp_service.fetch_crawler_adp_segment(
        2026, False, "startup", num_teams=12)
    r = out[0]
    assert r["low_pick"] <= 8
    assert r["low_pick"] != 25
    assert 3 <= r["high_pick"] <= 4


# ── Live segment ────────────────────────────────────────────────────────────

def test_segment_live_floor_5_and_hilo(monkeypatch):
    live_rows = [
        {"player_id": "p1", "avg_pick": 1.0, "std_pick": 0.0,
         "avg_round": 1.0, "sample_size": 4, "drafts": 4,
         "high_pick": 1, "low_pick": 1},
        {"player_id": "p2", "avg_pick": 4.84, "std_pick": 1.9,
         "avg_round": 1.0, "sample_size": 18, "drafts": 17,
         "high_pick": 2, "low_pick": 9},
    ]
    conn = _use(monkeypatch, _SegConn(live_rows=live_rows))
    out = adp_service.fetch_crawler_adp_live_segment(
        2026, False, "startup", num_teams=12)
    # p1 (4 picks in the window) is below the Live floor of 5.
    assert [r["player_id"] for r in out] == ["p2"]
    r = out[0]
    assert r["adp"] == 4.84 and r["sample_size"] == 18
    assert r["high_pick"] == 2 and r["low_pick"] == 9
    assert r["drafts"] == 17
    # The live query is the trimmed-percentile one over a 14-day window
    # by default (BRFANTASY_LIVE_DAYS).
    q, params = conn.queries[0]
    assert "percentile_disc" in q
    assert 14 in params


# ── Segment draft counts + validation ───────────────────────────────────────

def test_segment_draft_counts(monkeypatch):
    _use(monkeypatch, _SegConn(season_count=1516, live_count=3))
    assert adp_service.count_crawler_adp_segment_drafts(
        2026, False, "startup", num_teams=12) == 1516
    assert adp_service.count_crawler_adp_segment_drafts(
        2026, False, "startup", num_teams=12, days=7) == 3


def test_segment_rejects_unknown_draft_type(monkeypatch):
    _use(monkeypatch, _SegConn())
    assert adp_service.fetch_crawler_adp_segment(
        2026, False, "bestball", num_teams=12) == []
    assert adp_service.fetch_crawler_adp_live_segment(
        2026, False, "bestball", num_teams=12) == []
    assert adp_service.count_crawler_adp_segment_drafts(
        2026, False, "bestball", num_teams=12) == 0
