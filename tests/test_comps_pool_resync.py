"""Tests for scripts/resync_comps_pool_grades.py.

The comparables pool (historical_prospect_grades) carries legacy-scale
grades; the archive holds the 3.27 finals. The re-sync overwrites each
matched pool person's grade with the archive's, keyed by the December
dedupe person identity (normalized name + draft class year). Synthetic
fixtures only; no DB needed.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_spec = importlib.util.spec_from_file_location(
    "resync_comps_pool_grades",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "resync_comps_pool_grades.py"))
resync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(resync)


def _pool():
    return [
        # The two-Chase-rows case: one legacy row with a stale grade,
        # one sync row with no grade at all. Same person.
        {"player_id": "HIST_2021_JA_MARR_CHASE", "name": "Ja'Marr Chase",
         "position": "WR", "draft_class_year": 2021,
         "prospect_score": 100.00},
        {"player_id": "HIST_2021_JAMARR_CHASE", "name": "Jamarr Chase",
         "position": "WR", "draft_class_year": 2021,
         "prospect_score": None},
        # Legacy-scale grade far from the archive final.
        {"player_id": "HIST_2021_DEVONTA_SMITH", "name": "DeVonta Smith",
         "position": "WR", "draft_class_year": 2021,
         "prospect_score": 35.13},
        # Already at the archive grade.
        {"player_id": "HIST_2020_JUSTIN_JEFFERSON", "name": "Justin Jefferson",
         "position": "WR", "draft_class_year": 2020,
         "prospect_score": 81.38},
        # No archive row anywhere (pre-archive class / unmatched name).
        {"player_id": "HIST_2015_KEVIN_WHITE", "name": "Kevin White",
         "position": "WR", "draft_class_year": 2015,
         "prospect_score": 88.00},
    ]


def _archive():
    return [
        {"player_name": "Ja'Marr Chase", "position": "WR",
         "draft_class_year": 2021, "prospect_score": 98.71},
        {"player_name": "DeVonta Smith", "position": "WR",
         "draft_class_year": 2021, "prospect_score": 90.82},
        {"player_name": "Justin Jefferson", "position": "WR",
         "draft_class_year": 2020, "prospect_score": 81.38},
    ]


class TestPlanResync:
    def test_matched_person_gets_archive_grade(self):
        plan = resync.plan_resync(_pool(), _archive())
        by_id = {u["player_id"]: u for u in plan["updates"]}
        assert by_id["HIST_2021_DEVONTA_SMITH"]["old_grade"] == 35.13
        assert by_id["HIST_2021_DEVONTA_SMITH"]["new_grade"] == 90.82

    def test_duplicate_person_rows_both_resynced_and_reported(self):
        plan = resync.plan_resync(_pool(), _archive())
        by_id = {u["player_id"]: u for u in plan["updates"]}
        # Both Chase rows converge on the one archive grade; the
        # duplicate person is reported, never merged away.
        assert by_id["HIST_2021_JA_MARR_CHASE"]["new_grade"] == 98.71
        assert by_id["HIST_2021_JAMARR_CHASE"]["new_grade"] == 98.71
        assert by_id["HIST_2021_JAMARR_CHASE"]["old_grade"] is None
        dupes = {(d["name"], d["draft_class_year"])
                 for d in plan["duplicates"]}
        assert ("jamarr chase", 2021) in dupes

    def test_unmatched_person_untouched_and_listed(self):
        plan = resync.plan_resync(_pool(), _archive())
        updated_ids = {u["player_id"] for u in plan["updates"]}
        assert "HIST_2015_KEVIN_WHITE" not in updated_ids
        unmatched = {(u["name"], u["draft_class_year"])
                     for u in plan["unmatched"]}
        assert ("kevin white", 2015) in unmatched

    def test_already_in_sync_is_not_an_update(self):
        plan = resync.plan_resync(_pool(), _archive())
        updated_ids = {u["player_id"] for u in plan["updates"]}
        assert "HIST_2020_JUSTIN_JEFFERSON" not in updated_ids
        assert plan["in_sync"] == 1

    def test_ambiguous_position_mismatch_is_skipped(self):
        pool = [{"player_id": "HIST_2019_SAMENAME", "name": "Sam Ename",
                 "position": "QB", "draft_class_year": 2019,
                 "prospect_score": 50.0}]
        archive = [
            {"player_name": "Sam Ename", "position": "WR",
             "draft_class_year": 2019, "prospect_score": 70.0},
            {"player_name": "Sam Ename", "position": "RB",
             "draft_class_year": 2019, "prospect_score": 60.0},
        ]
        plan = resync.plan_resync(pool, archive)
        assert plan["updates"] == []
        assert len(plan["ambiguous"]) == 1

    def test_position_disambiguates_shared_name(self):
        pool = [{"player_id": "HIST_2019_SAMENAME", "name": "Sam Ename",
                 "position": "RB", "draft_class_year": 2019,
                 "prospect_score": 50.0}]
        archive = [
            {"player_name": "Sam Ename", "position": "WR",
             "draft_class_year": 2019, "prospect_score": 70.0},
            {"player_name": "Sam Ename", "position": "RB",
             "draft_class_year": 2019, "prospect_score": 60.0},
        ]
        plan = resync.plan_resync(pool, archive)
        assert len(plan["updates"]) == 1
        assert plan["updates"][0]["new_grade"] == 60.0


class TestExecuteResync:
    def test_dry_run_writes_nothing(self):
        calls = []
        result = resync.execute_resync(
            _pool(), _archive(), write=False,
            apply_fn=lambda ups: calls.append(ups) or len(ups))
        assert calls == []
        assert result["applied"] == 0
        assert len(result["updates"]) == 3

    def test_write_applies_the_plan(self):
        calls = []
        result = resync.execute_resync(
            _pool(), _archive(), write=True,
            apply_fn=lambda ups: calls.append(ups) or len(ups))
        assert result["applied"] == 3
        assert len(calls) == 1 and len(calls[0]) == 3

    def test_idempotent_second_run_plans_zero_updates(self):
        pool = _pool()
        first = resync.execute_resync(pool, _archive(), write=False)
        new_by_id = {u["player_id"]: u["new_grade"]
                     for u in first["updates"]}
        for row in pool:
            if row["player_id"] in new_by_id:
                row["prospect_score"] = new_by_id[row["player_id"]]
        second = resync.execute_resync(pool, _archive(), write=False)
        assert second["updates"] == []
        assert second["in_sync"] == 4  # both Chase rows + Smith + Jefferson

    def test_distribution_moves_with_the_resync(self):
        result = resync.execute_resync(_pool(), _archive(), write=False)
        assert result["before"]["n"] == 4  # one NULL grade in the pool
        assert result["after"]["n"] == 5
        assert result["after"]["max"] == 98.71
        assert result["before"]["mean"] != result["after"]["mean"]
