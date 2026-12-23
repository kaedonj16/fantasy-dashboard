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
            # Real-SQL guard: a teams clause referencing the d.
            # alias against an unaliased table is invalid SQL (it
            # shipped once in the raw fallback and only the live DB
            # caught it -- the fake must not be blind to it).
            if "d.num_teams" in q and "draft_adp_drafts d" not in q:
                raise AssertionError(
                    "count query uses d. alias without aliasing the table")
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


# ── Raw-picks fallback when the aggregate cannot serve the segment ───────

class _RawSegConn(_SegConn):
    """Adds the raw-picks season aggregation (the fallback's query:
    GROUP BY over draft_adp_picks with percentiles, no Live window),
    computed from per-player pick lists."""

    def __init__(self, *a, raw_picks=None, **kw):
        super().__init__(*a, **kw)
        self.raw_picks = raw_picks or {}  # player_id -> [pick_no, ...]

    def execute(self, query, params=()):
        q = " ".join(query.split())
        if "FROM draft_adp " in q and "SUM(sample_size)" in q:
            # Cross-size aggregate: _SegConn's floor check keys on
            # the exact-size SQL shape, so apply the HAVING floor
            # (second-to-last param, LIMIT last) here.
            self.queries.append((query, list(params or ())))
            floor = params[-2]
            rows = [r for r in self.adp_rows
                    if int(r.get("sample_size") or 0) >= floor]
            return _Cursor(rows)
        if ("GROUP BY" in q and "draft_adp_picks" in q
                and "make_interval" not in q and "ANY(%s)" not in q):
            self.queries.append((query, list(params or ())))
            floor = params[-2]  # trailing param is the LIMIT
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
        return super().execute(query, params)


def test_segment_raw_fallback_serves_thin_aggregate_segment(monkeypatch):
    # The 2027 1QB startup failure: the stored aggregate's rows sit
    # under the display floor (sample_size 1-2, a lagging
    # compute_adp), the segment itself has 28 real drafts, and the
    # old code served an empty ADP list. The fallback computes the
    # segment from raw picks with a floor scaled to the segment
    # (28 drafts -> a player must appear in >= 7).
    junk = [{"player_id": pid, "avg_pick": 99.0, "std_pick": 1.0,
             "avg_round": 9.0, "sample_size": ss}
            for pid, ss in (("gibbs", 2), ("bijan", 1), ("jsn", 2),
                            ("chase", 1))]
    raw = {"gibbs": [2] * 25, "jsn": [3] * 23,
           "bijan": [4] * 22, "chase": [5] * 21,
           "fluke": [1] * 3}  # 3 < 7: scaled floor keeps him out
    _use(monkeypatch, _RawSegConn(adp_rows=junk, raw_picks=raw,
                                  season_count=28))
    out = adp_service.fetch_crawler_adp_segment(
        2027, False, "startup", num_teams=None)
    assert [r["player_id"] for r in out] == ["gibbs", "jsn", "bijan",
                                             "chase"]
    assert out[0]["adp"] == 2.0 and out[0]["sample_size"] == 25
    assert out[0]["drafts"] == 28
    assert out[0]["high_pick"] == 2


def test_segment_raw_fallback_exact_size(monkeypatch):
    # Same failure on an explicitly chosen size: 11 stored drafts,
    # aggregate rows all under the floor -> raw computation on the
    # exact segment (floor scales to >= 3 of 11).
    junk = [{"player_id": "gibbs", "avg_pick": 99.0, "std_pick": 1.0,
             "avg_round": 9.0, "sample_size": 1}]
    raw = {"gibbs": [2] * 10, "jsn": [4] * 9}
    _use(monkeypatch, _RawSegConn(adp_rows=junk, raw_picks=raw,
                                  season_count=11))
    out = adp_service.fetch_crawler_adp_segment(
        2027, False, "startup", num_teams=10)
    assert [r["player_id"] for r in out] == ["gibbs", "jsn"]


def test_segment_genuinely_empty_stays_empty(monkeypatch):
    # No drafts in the segment at all: the fallback must not invent
    # a market.
    _use(monkeypatch, _RawSegConn(adp_rows=[], raw_picks={},
                                  season_count=0))
    assert adp_service.fetch_crawler_adp_segment(
        2027, False, "startup", num_teams=None) == []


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
