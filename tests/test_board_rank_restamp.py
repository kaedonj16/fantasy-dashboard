"""Board rank/grade alignment: pipeline rank restamp + history basis.

The defect (diagnosis: prospect-runs/board_rank_grade_misalignment_
2026-12-04.log): score_all_prospects stamps overall_rank /
position_rank on the pre-blend TALENT grade; market_blend.apply_
market then overwrites prospect_score with the blended grade and
restamps nothing, so the board ordered rows by talent while the
GRADE column and the band dividers followed the blended grade
(zigzag boards, repeating tier dividers on the 2027 class).

The fix pinned here:
  * pipeline._score_prospects restamps ranks (prospect_model.
    restamp_ranks, the same loop score_all_prospects uses) as the
    FINAL step, after apply_market. Grades must not change by a
    single digit — ranks only.
  * With the blend off, ranks are exactly the pre-fix ranks.
  * History snapshots written by the pipeline carry rank_basis =
    'final' (migration 072), and rookie_api._get_rank_deltas only
    accepts same-basis baselines, so movement arrows never compare
    across the basis change.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import draft_board_snapshots as DBS
from data_building.rookie_pipeline import market_blend as MB
from data_building.rookie_pipeline import pipeline
from data_building.rookie_pipeline import prospect_model as pm
from dashboard_services import rookie_api


# ── Prospect fixtures ─────────────────────────────────────────────────

def _wr(name, pid, rec, yds, tds):
    """A two-season WR file; production scales with the arguments."""
    return {
        "name": name, "position": "WR", "school": "Ohio State",
        "player_id": pid, "draft_class_year": 2027,
        "age": 21.5,
        "athleticism": {"forty_yard_dash": 4.42, "vertical_jump": 38.5,
                        "broad_jump": 128, "bench_press": 16,
                        "three_cone": 6.85, "shuttle": 4.1,
                        "height_inches": 73, "weight": 205},
        "recruiting": {"composite_rating": 0.97},
        "seasons": [
            {"season": 2025, "team": "Ohio State",
             "conference": "Big Ten", "games_played": 13,
             "receptions": int(rec * 0.8), "receiving_yards": int(yds * 0.78),
             "receiving_tds": max(1, tds - 3), "rush_attempts": 5,
             "rush_yards": 40, "team_pass_yards": 3800,
             "team_total_yards": 6100, "team_receptions": 260,
             "team_receiving_yards": 3800, "team_receiving_tds": 34},
            {"season": 2026, "team": "Ohio State",
             "conference": "Big Ten", "games_played": 13,
             "receptions": rec, "receiving_yards": yds,
             "receiving_tds": tds, "rush_attempts": 6,
             "rush_yards": 52, "team_pass_yards": 3950,
             "team_total_yards": 6300, "team_receptions": 275,
             "team_receiving_yards": 3950, "team_receiving_tds": 38},
        ],
    }


def _rb(name, pid):
    return {
        "name": name, "position": "RB", "school": "Notre Dame",
        "player_id": pid, "draft_class_year": 2027,
        "age": 21.4,
        "athleticism": {"forty_yard_dash": 4.45, "vertical_jump": 36.0,
                        "broad_jump": 124, "bench_press": 18,
                        "three_cone": 6.95, "shuttle": 4.2,
                        "height_inches": 70, "weight": 210},
        "recruiting": {"composite_rating": 0.95},
        "seasons": [
            {"season": 2025, "team": "Notre Dame",
             "conference": "ACC", "games_played": 13,
             "rush_attempts": 150, "rush_yards": 820, "rush_tds": 10,
             "receptions": 22, "receiving_yards": 190, "receiving_tds": 1,
             "team_pass_yards": 2900, "team_total_yards": 5600},
            {"season": 2026, "team": "Notre Dame",
             "conference": "ACC", "games_played": 13,
             "rush_attempts": 185, "rush_yards": 1040, "rush_tds": 12,
             "receptions": 28, "receiving_yards": 245, "receiving_tds": 2,
             "team_pass_yards": 3050, "team_total_yards": 5900},
        ],
    }


def _prospects():
    # Alpha and Bravo are near-identical files (talent within a
    # couple of points); the market below prices Bravo at pick 1 and
    # leaves Alpha off a fresh deep board (pick 262), which must
    # flip their blended order.
    return [
        _wr("Alpha One", "TEST_ALPHA", 88, 1360, 13),
        _wr("Bravo Two", "TEST_BRAVO", 86, 1330, 13),
        _wr("Charlie Three", "TEST_CHARLIE", 64, 940, 8),
        _wr("Delta Four", "TEST_DELTA", 45, 610, 5),
        _rb("Echo Five", "TEST_ECHO"),
    ]


def _market(_year):
    # Bravo alone on the deep board, at rank 1. deep_fresh is true,
    # so every other prospect prices below the board (pick 262).
    return {
        DBS.player_key("Bravo Two"): {
            "sticktothemodel": {"mock_adp": None, "avg_rank": None,
                                "board_rank": 1},
        },
    }


def _run_pipeline(monkeypatch, prospects, market):
    monkeypatch.setenv("PROSPECT_MODEL", "v3")
    monkeypatch.setattr(DBS, "latest_market", lambda year: market)
    return pipeline._score_prospects(
        copy.deepcopy(prospects), {}, draft_year=2027)


def _reference_blended(prospects, market):
    """The pre-fix computation: talent ranks stamped, then blended —
    grades are the contract; only the ranks were wrong."""
    scores = pm.score_all_prospects(copy.deepcopy(prospects), {})
    MB.apply_market(scores, prospects, 2027, load_market=lambda y: market)
    return scores


# ── restamp_ranks unit semantics ──────────────────────────────────────

class TestRestampRanks:
    def test_ties_keep_incoming_order_and_grades_untouched(self):
        scores = [{"player_id": "a", "prospect_score": 90.0},
                  {"player_id": "b", "prospect_score": 90.0},
                  {"player_id": "c", "prospect_score": 80.0}]
        prospects = [{"player_id": "a", "position": "WR"},
                     {"player_id": "b", "position": "WR"},
                     {"player_id": "c", "position": "RB"}]
        out = pm.restamp_ranks(scores, prospects)
        assert [s["player_id"] for s in out] == ["a", "b", "c"]
        assert [(s["overall_rank"], s["position_rank"]) for s in out] == [
            (1, 1), (2, 2), (3, 1)]
        assert [s["prospect_score"] for s in out] == [90.0, 90.0, 80.0]

    def test_matches_score_all_prospects_stamping(self):
        prospects = _prospects()
        direct = pm.score_all_prospects(copy.deepcopy(prospects), {})
        manual = pm.score_all_prospects(copy.deepcopy(prospects), {})
        for s in manual:
            s.pop("overall_rank"), s.pop("position_rank")
        pm.restamp_ranks(manual, prospects)
        assert [(s["player_id"], s["overall_rank"], s["position_rank"])
                for s in manual] == [
            (s["player_id"], s["overall_rank"], s["position_rank"])
            for s in direct]


# ── Pipeline path ─────────────────────────────────────────────────────

class TestPipelineRestamp:
    def test_ranks_monotonic_in_blended_grade_grades_unchanged(
            self, monkeypatch):
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        prospects = _prospects()
        out = _run_pipeline(monkeypatch, prospects, _market(2027))
        ref = _reference_blended(prospects, _market(2027))
        ref_grades = {s["player_id"]: s["prospect_score"] for s in ref}
        ref_talent_ranks = {s["player_id"]: s["overall_rank"] for s in ref}

        # Grades byte-identical to the pre-fix computation.
        assert {s["player_id"]: s["prospect_score"] for s in out} == ref_grades

        # The fixture really does reorder: talent #1 is not blended #1.
        by_rank = sorted(out, key=lambda s: s["overall_rank"])
        assert by_rank[0]["player_id"] == "TEST_BRAVO"
        assert ref_talent_ranks["TEST_ALPHA"] == 1
        assert by_rank[1]["player_id"] == "TEST_ALPHA"

        # Ranks are monotonic in the blended grade, overall and by
        # position, and the returned list itself is in rank order.
        grades = [s["prospect_score"] for s in by_rank]
        assert grades == sorted(grades, reverse=True)
        assert [s["player_id"] for s in out] == [
            s["player_id"] for s in by_rank]
        for pos in ("WR", "RB"):
            rows = [s for s in by_rank
                    if next(p["position"] for p in prospects
                            if p["player_id"] == s["player_id"]) == pos]
            assert [s["position_rank"] for s in rows] == list(
                range(1, len(rows) + 1))

        # Every row carries the history basis stamp.
        assert all(s.get("rank_basis") == pipeline.RANK_BASIS_FINAL
                   for s in out)

    def test_band_sequence_is_single_pass_in_rank_order(self, monkeypatch):
        # The renderer emits a divider whenever the band changes
        # walking rank order; on the restamped board each band must
        # appear in one contiguous run (no GOOD -> AVERAGE -> GOOD).
        monkeypatch.delenv(MB.MARKET_BLEND_ENV, raising=False)
        out = _run_pipeline(monkeypatch, _prospects(), _market(2027))
        order = {"elite": 0, "great": 1, "good": 2, "average": 3,
                 "day3": 4}
        bands = [order[rookie_api.prospect_tag(s["prospect_score"])["band"]]
                 for s in sorted(out, key=lambda s: s["overall_rank"])]
        assert bands == sorted(bands)

    def test_unblended_path_ranks_identical_to_pre_fix(self, monkeypatch):
        monkeypatch.setenv(MB.MARKET_BLEND_ENV, "0")
        prospects = _prospects()
        out = _run_pipeline(monkeypatch, prospects, _market(2027))
        ref = pm.score_all_prospects(copy.deepcopy(prospects), {})
        assert {s["player_id"]: s["prospect_score"] for s in out} == {
            s["player_id"]: s["prospect_score"] for s in ref}
        assert {s["player_id"]: (s["overall_rank"], s["position_rank"])
                for s in out} == {
            s["player_id"]: (s["overall_rank"], s["position_rank"])
            for s in ref}


# ── History basis: write side ─────────────────────────────────────────

class _FakeCursor:
    def __init__(self, basis_column):
        self.basis_column = basis_column
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        self._probe = "information_schema" in sql

    def fetchone(self):
        return (1,) if getattr(self, "_probe", False) and self.basis_column \
            else None


class _FakeConn:
    def __init__(self, basis_column):
        self.cur = _FakeCursor(basis_column)

    def cursor(self):
        return self.cur


def _history_inserts(cur):
    return [(sql, params) for sql, params in cur.calls
            if "INSERT INTO rookie_value_history" in sql]


class TestHistoryWriteBasis:
    def _run(self, monkeypatch, basis_column):
        monkeypatch.setattr(pipeline, "_HISTORY_RANK_BASIS_CACHE", {})
        conn = _FakeConn(basis_column)
        scores = [{"player_id": "TEST_BASIS_1", "draft_class_year": 2027,
                   "prospect_score": 82.5, "overall_rank": 3,
                   "position_rank": 1,
                   "rank_basis": pipeline.RANK_BASIS_FINAL}]
        saved = pipeline.upsert_rankings(
            scores, [{"player_id": "TEST_BASIS_1"}], conn)
        assert saved == 1
        return _history_inserts(conn.cur)

    def test_stamps_rank_basis_when_column_exists(self, monkeypatch):
        inserts = self._run(monkeypatch, basis_column=True)
        assert len(inserts) == 1
        sql, params = inserts[0]
        assert "rank_basis" in sql
        assert pipeline.RANK_BASIS_FINAL in params

    def test_legacy_insert_shape_before_migration(self, monkeypatch):
        inserts = self._run(monkeypatch, basis_column=False)
        assert len(inserts) == 1
        sql, _params = inserts[0]
        assert "rank_basis" not in sql


# ── History basis: read side (rank deltas) ────────────────────────────

class _FakeDeltaConn:
    def __init__(self, rows=None, error=None):
        self.rows = rows or []
        self.error = error
        self.seen = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.seen.append((sql, params))
        if self.error:
            raise self.error
        outer = self

        class _Res:
            def fetchall(self):
                return outer.rows
        return _Res()


class TestRankDeltaBasis:
    def test_query_filters_on_rank_basis(self):
        src = inspect.getsource(rookie_api._get_rank_deltas)
        assert "rank_basis" in src and "_RANK_BASIS" in src
        assert rookie_api._RANK_BASIS == pipeline.RANK_BASIS_FINAL

    def test_oldest_same_basis_snapshot_wins(self, monkeypatch):
        rows = [
            {"player_id": "p1", "overall_rank": 30,
             "snapshot_date": "2026-11-20"},
            {"player_id": "p1", "overall_rank": 12,
             "snapshot_date": "2026-12-01"},
            {"player_id": "p2", "overall_rank": 40,
             "snapshot_date": "2026-11-25"},
        ]
        conn = _FakeDeltaConn(rows=rows)
        monkeypatch.setattr(
            "dashboard_services.db.get_conn", lambda: conn)
        deltas = rookie_api._get_rank_deltas(2027)
        assert deltas == {"p1": 30, "p2": 40}
        sql, params = conn.seen[0]
        assert "rank_basis" in sql
        assert params[1] == rookie_api._RANK_BASIS

    def test_missing_column_degrades_to_no_deltas(self, monkeypatch):
        conn = _FakeDeltaConn(error=RuntimeError("column does not exist"))
        monkeypatch.setattr(
            "dashboard_services.db.get_conn", lambda: conn)
        assert rookie_api._get_rank_deltas(2027) == {}

    def test_no_same_basis_baseline_no_arrow(self, monkeypatch):
        # Pre-fix history only: the (filtered) baseline set is empty,
        # so _attach_rank_deltas must leave every arrow null rather
        # than compare across the basis change.
        monkeypatch.setattr(rookie_api, "_get_rank_deltas",
                            lambda year: {})
        rows = [{"player_id": "p1", "overall_rank": 5}]
        rookie_api._attach_rank_deltas(rows, 2027)
        assert rows[0]["rank_delta"] is None

    def test_same_basis_baseline_produces_arrow(self, monkeypatch):
        monkeypatch.setattr(rookie_api, "_get_rank_deltas",
                            lambda year: {"p1": 11})
        rows = [{"player_id": "p1", "overall_rank": 5}]
        rookie_api._attach_rank_deltas(rows, 2027)
        assert rows[0]["rank_delta"] == 6
