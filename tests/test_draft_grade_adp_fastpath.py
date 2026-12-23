"""Grade-summary ADP source: draft_adp fast path + recompute fallback.

compute_and_store_grade_summary used to recompute the draft's segment
aggregate from draft_adp_picks for every draft; over the ~130k-draft
backfill that scan was the QueryCanceled bottleneck. It now reads the
draft_adp aggregate table (maintained by compute_adp) and only falls
back to the raw-picks recompute when the aggregate does not cover the
draft. These tests pin which source a grade used, via the queries a
fake conn records and the adp_diff values in the stored summary.
"""
from __future__ import annotations

import json

from data_building.trade_intel.draft_adp_crawler import (
    compute_and_store_grade_summary,
)

DRAFT_ROW = {
    "draft_id": "d1", "season": "2025", "draft_type": "startup",
    "num_teams": 12, "is_superflex": False,
    "roster_names": {"1": "Team One", "2": "Team Two"},
}

PICKS = [
    {"player_id": "p1", "pick_no": 1, "round": 1, "roster_id": 1},
    {"player_id": "p2", "pick_no": 2, "round": 1, "roster_id": 2},
    {"player_id": "p3", "pick_no": 3, "round": 1, "roster_id": 1},
    {"player_id": "p4", "pick_no": 4, "round": 1, "roster_id": 2},
]

POSITIONS = [
    {"player_id": "p1", "position": "QB"},
    {"player_id": "p2", "position": "RB"},
    {"player_id": "p3", "position": "WR"},
    {"player_id": "p4", "position": "TE"},
]

# Fast-path map: p1 was taken at pick 1 against a 3.0 average -> -2.0.
AGGREGATE_ROWS = [
    {"player_id": "p1", "avg_pick": 3.0},
    {"player_id": "p2", "avg_pick": 2.0},
    {"player_id": "p3", "avg_pick": 3.0},
    {"player_id": "p4", "avg_pick": 4.0},
]

# Recompute map: deliberately different, so the stored adp_diff proves
# which source the grade used (p1 -> 1 - 11.0 = -10.0).
RECOMPUTE_ROWS = [
    {"player_id": "p1", "avg_pick": 11.0},
    {"player_id": "p2", "avg_pick": 12.0},
    {"player_id": "p3", "avg_pick": 13.0},
    {"player_id": "p4", "avg_pick": 14.0},
]


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeConn:
    """Routes execute() by SQL content, mirroring the psycopg surface
    compute_and_store_grade_summary uses."""

    def __init__(self, aggregate_rows):
        self.aggregate_rows = aggregate_rows
        self.queries = []   # sql strings in call order
        self.updates = []   # params of UPDATE statements

    def execute(self, sql, params=()):
        self.queries.append(sql)
        if sql.startswith("SET LOCAL"):
            return _Result([])
        if sql.startswith("UPDATE"):
            self.updates.append(tuple(params or ()))
            return _Result([])
        if "make_interval" in sql:
            # Grading-ADP window probe (90-day windowed basis): report
            # an empty window so these tests keep exercising the
            # season-aggregate sources they were written for.
            return _Result([{"n": 0}])
        if "COUNT(*)" in sql and "FROM draft_adp_drafts" in sql:
            # Batch 3 leave-one-out segment-size probe: report a fat
            # segment (>= 200 drafts) so these fast-path tests keep
            # exercising the aggregate path, not the LOO recompute.
            return _Result([{"n": 500}])
        if "FROM draft_adp_drafts WHERE draft_id" in sql:
            return _Result([DRAFT_ROW])
        if "FROM draft_adp_picks WHERE draft_id" in sql:
            return _Result(PICKS)
        if "AVG(p.pick_no)" in sql:
            return _Result(RECOMPUTE_ROWS)
        if "FROM draft_adp " in sql:
            return _Result(self.aggregate_rows)
        if "FROM player_values" in sql:
            return _Result(POSITIONS)
        if "FROM player_weekly_metrics" in sql:
            return _Result([])
        raise AssertionError(f"unexpected query: {sql}")


def _stored_summary(conn):
    # The grade-summary UPDATE is the one whose first param is the
    # summary JSON (a num_teams correction UPDATE may precede it --
    # this fixture's 4 picks in round 1 derive 4 teams against the
    # stored 12, which is exactly the override path doing its job).
    summaries = [u for u in conn.updates
                 if isinstance(u[0], str) and u[0].startswith("{")]
    assert len(summaries) == 1
    return json.loads(summaries[0][0])


def test_fast_path_reads_draft_adp_without_recompute():
    conn = FakeConn(AGGREGATE_ROWS)
    summary = compute_and_store_grade_summary(conn, "d1")
    assert summary is not None
    assert summary["per_pick"]["p1"]["adp_diff"] == -2.0
    assert _stored_summary(conn)["per_pick"]["p1"]["adp_diff"] == -2.0
    # The heavy segment scan and its timeout raise never ran.
    assert not any("AVG(p.pick_no)" in q for q in conn.queries)
    assert not any(q.startswith("SET LOCAL") for q in conn.queries)


def test_fallback_recomputes_when_segment_missing():
    conn = FakeConn([])
    summary = compute_and_store_grade_summary(conn, "d1")
    assert summary is not None
    assert summary["per_pick"]["p1"]["adp_diff"] == -10.0
    avg_at = next(i for i, q in enumerate(conn.queries)
                  if "AVG(p.pick_no)" in q)
    set_at = next(i for i, q in enumerate(conn.queries)
                  if q.startswith("SET LOCAL statement_timeout"))
    assert set_at < avg_at


def test_fallback_when_aggregate_covers_none_of_the_draft():
    conn = FakeConn([{"player_id": "someone_else", "avg_pick": 1.0}])
    summary = compute_and_store_grade_summary(conn, "d1")
    assert summary is not None
    assert summary["per_pick"]["p1"]["adp_diff"] == -10.0
    assert any("AVG(p.pick_no)" in q for q in conn.queries)
