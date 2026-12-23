"""Batch 3 (ADP quality): std_pick plumbing, Pick Score uncertainty
shrinkage, unified min-sample floors, leave-one-out segment ADP.

Plan: ~/workspace/goals/draft-logic-learning-loop/files/
draft-grading-fix-plan.md (Batch 3); research report 03 sections 3.2-3.4.
"""
from __future__ import annotations

import inspect
import json
import sys

import pytest

from dashboard_services import adp_service as A
from utils.pick_score import (
    PS_ADP_SHRINK_CAP,
    PS_ADP_UNCERTAINTY_ENABLED,
    compute_pick_score,
    ps_shrunk_adp,
)


# ── 1. std_pick plumbing: fetch_league_adp_from_db pools real variance ─────

class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(self, handler):
        self._handler = handler

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        return _Result(self._handler(sql, params))


def _install_fake_db(monkeypatch, handler):
    import types as _t
    mod = _t.ModuleType("dashboard_services.db")
    mod.get_conn = lambda: _FakeConn(handler)
    monkeypatch.setitem(sys.modules, "dashboard_services.db", mod)


def test_league_adp_returns_real_pooled_std(monkeypatch, tmp_path):
    import utils.paths
    monkeypatch.setattr(utils.paths, "DATA_DIR", tmp_path)

    def handler(sql, params):
        if "player_values" in sql:
            return [{"player_id": "1", "position": "RB"}]
        # norm_round 4.0 (pick 48 at 12 teams), E[x^2] = 16 + 9 = 25 in
        # round units -> var 9 -> std 3 rounds -> 36 picks at 12 teams.
        return [{"player_id": "1", "norm_round": 4.0, "norm_m2": 25.0,
                 "sample_size": 60}]

    _install_fake_db(monkeypatch, handler)
    out = A.fetch_league_adp_from_db(
        is_sf=False, season=2026, draft_type="startup", min_samples=10)
    assert out["1"]["avg_pick"] == 48.0
    assert out["1"]["std_pick"] == 36.0


def test_league_adp_std_degrades_to_zero_without_m2(monkeypatch, tmp_path):
    import utils.paths
    monkeypatch.setattr(utils.paths, "DATA_DIR", tmp_path)

    def handler(sql, params):
        if "player_values" in sql:
            return [{"player_id": "1", "position": "RB"}]
        return [{"player_id": "1", "norm_round": 4.0, "sample_size": 60}]

    _install_fake_db(monkeypatch, handler)
    out = A.fetch_league_adp_from_db(
        is_sf=False, season=2026, draft_type="startup", min_samples=10)
    assert out["1"]["std_pick"] == 0


# ── 2. Pick Score uncertainty shrinkage ─────────────────────────────────────

def test_shrunk_adp_formula_and_cap():
    # std == median -> w = 0.5 (the cap): halfway to the position mean.
    assert ps_shrunk_adp(48.0, 10.0, 88.0, 10.0) == 68.0
    # std at half the median -> w = 1/3 of the way.
    assert ps_shrunk_adp(48.0, 5.0, 88.0, 10.0) == pytest.approx(48.0 + 40.0 / 3)
    # Huge std -> capped at PS_ADP_SHRINK_CAP of the way.
    assert ps_shrunk_adp(48.0, 10000.0, 88.0, 1.0) == \
        48.0 + PS_ADP_SHRINK_CAP * 40.0
    # Missing / non-positive inputs and the off toggle leave ADP untouched.
    assert ps_shrunk_adp(48.0, None, 88.0, 10.0) == 48.0
    assert ps_shrunk_adp(48.0, 0.0, 88.0, 10.0) == 48.0
    assert ps_shrunk_adp(48.0, 10.0, None, 10.0) == 48.0
    assert ps_shrunk_adp(48.0, 10.0, 88.0, 10.0, enabled=False) == 48.0
    assert ps_shrunk_adp(None, 10.0, 88.0, 10.0) is None
    assert PS_ADP_UNCERTAINTY_ENABLED is True


_BASE = dict(pos="RB", value=4000, vor=500, tier=3, age=25,
             rank_change_7d=0, pick_no=60, max_val=8000,
             draft_type="startup", is_sf=False, need_raw=0.5, qb_count=0,
             total_picks=240, num_teams=12)


def test_uncertainty_pulls_noisy_reach_toward_neutral():
    # Taken at 60 vs ADP 48 reads as a steal on the raw mean. If that ADP
    # is very noisy and his position group averages pick 90, the shrunk
    # ADP moves toward 90 and the steal premium shrinks.
    raw = compute_pick_score(avg_pick=48.0, **_BASE)
    noisy = compute_pick_score(
        avg_pick=48.0, adp_std=40.0, adp_pos_mean=90.0,
        adp_median_std=10.0, **_BASE)
    assert noisy < raw
    # A tight-ADP player (std << median) barely moves.
    tight = compute_pick_score(
        avg_pick=48.0, adp_std=1.0, adp_pos_mean=90.0,
        adp_median_std=10.0, **_BASE)
    assert tight <= raw
    # Toggle off reproduces the shipped score exactly (sweep on/off gate).
    off = compute_pick_score(
        avg_pick=48.0, adp_std=40.0, adp_pos_mean=90.0,
        adp_median_std=10.0, adp_uncertainty_enabled=False, **_BASE)
    assert off == raw
    # No uncertainty inputs at all == shipped score.
    assert compute_pick_score(avg_pick=48.0, **_BASE) == raw


# ── 3. Unified floors ────────────────────────────────────────────────────────

def test_floor_constants_and_defaults():
    assert A.ADP_DISPLAY_MIN_SAMPLES == 20
    assert A.ADP_GRADING_MIN_SAMPLES == 40
    assert inspect.signature(
        A.fetch_league_adp_from_db).parameters["min_samples"].default == 40
    assert inspect.signature(
        A.fetch_crawler_adp).parameters["min_samples"].default == 20
    assert inspect.signature(
        A.fetch_crawler_adp_segment).parameters["min_samples"].default == 20
    # Live stays at its own load-bearing floor (14-day window).
    assert A.BRFANTASY_LIVE_MIN_SAMPLES == 5


# ── 4. Leave-one-out segment ADP for thin segments ──────────────────────────

from data_building.trade_intel.draft_adp_crawler import (  # noqa: E402
    LOO_SEGMENT_MAX_DRAFTS,
    compute_and_store_grade_summary,
)

DRAFT_ROW = {
    "draft_id": "d1", "season": 2025, "draft_type": "startup",
    "num_teams": 12, "is_superflex": False,
    "roster_names": {"1": "Team One", "2": "Team Two"},
}
PICKS = [
    {"player_id": "p1", "pick_no": 1, "round": 1, "roster_id": 1},
    {"player_id": "p2", "pick_no": 2, "round": 1, "roster_id": 2},
]
POSITIONS = [
    {"player_id": "p1", "position": "QB"},
    {"player_id": "p2", "position": "RB"},
]
# LOO map: p1's segment average WITHOUT this draft is 21.0 -> diff -20.0.
LOO_ROWS = [
    {"player_id": "p1", "avg_pick": 21.0},
    {"player_id": "p2", "avg_pick": 22.0},
]
AGGREGATE_ROWS = [
    {"player_id": "p1", "avg_pick": 3.0},
    {"player_id": "p2", "avg_pick": 2.0},
]


class LooConn:
    def __init__(self, n_drafts):
        self.n_drafts = n_drafts
        self.queries = []
        self.params = []
        self.updates = []

    def execute(self, sql, params=()):
        self.queries.append(sql)
        self.params.append(tuple(params or ()))
        if sql.startswith("SET LOCAL"):
            return _Result([])
        if sql.startswith("UPDATE"):
            self.updates.append(tuple(params or ()))
            return _Result([])
        if "make_interval" in sql:
            # Grading-ADP window probe: report an empty window so
            # these tests keep exercising the aggregate/LOO sources.
            return _Result([{"n": 0}])
        if "COUNT(*)" in sql and "FROM draft_adp_drafts" in sql:
            return _Result([{"n": self.n_drafts}])
        if "FROM draft_adp_drafts WHERE draft_id" in sql:
            return _Result([DRAFT_ROW])
        if "FROM draft_adp_picks WHERE draft_id" in sql:
            return _Result(PICKS)
        if "AVG(p.pick_no)" in sql and "draft_id <>" in sql:
            return _Result(LOO_ROWS)
        if "AVG(p.pick_no)" in sql:
            return _Result(AGGREGATE_ROWS)
        if "FROM draft_adp " in sql:
            return _Result(AGGREGATE_ROWS)
        if "FROM player_values" in sql:
            return _Result(POSITIONS)
        if "FROM player_weekly_metrics" in sql:
            return _Result([])
        raise AssertionError(f"unexpected query: {sql}")


def test_thin_segment_grades_leave_one_out():
    conn = LooConn(n_drafts=LOO_SEGMENT_MAX_DRAFTS - 1)
    summary = compute_and_store_grade_summary(conn, "d1")
    assert summary is not None
    assert summary["per_pick"]["p1"]["adp_diff"] == -20.0
    loo_sql = [q for q in conn.queries
               if "AVG(p.pick_no)" in q and "draft_id <>" in q]
    assert loo_sql, "LOO query never ran"
    loo_params = conn.params[conn.queries.index(loo_sql[0])]
    assert loo_params[-1] == "d1"  # excludes THIS draft


def test_fat_segment_keeps_aggregate_fast_path():
    conn = LooConn(n_drafts=LOO_SEGMENT_MAX_DRAFTS)
    summary = compute_and_store_grade_summary(conn, "d1")
    assert summary is not None
    assert summary["per_pick"]["p1"]["adp_diff"] == -2.0  # 1 - 3.0 aggregate
    assert not any("AVG(p.pick_no)" in q and "draft_id <>" in q
                   for q in conn.queries)
