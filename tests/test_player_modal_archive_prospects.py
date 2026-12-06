"""Tests for the archive sleeper_id identity + the player modal's
prospect scope.

Two halves. (1) The identity: prospect_class_archive — where every
completed class's record lives — gains a sleeper_id (migration 074,
populated through the nflverse gsis crosswalk ONLY, by the archive
builder and the backfill script), so the graded-class surface can
join its rows to NFL players. (2) The modal scope: Kaedon's ruling
(2026-12-05) is that a current NFL player gets no prospect tab in
the standard player modal — a completed class's prospect record is
viewable only through the graded-class surface. So the modal's
prospect lookup has NO archive hook: _prospect_data_for_player
scans only the live classes (the {active, active-1} window is
production's, unchanged) and a player outside them gets no
prospect_data, exactly as before the archive work. These tests
pin both halves.

Synthetic fixtures only; no DB needed.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
from dashboard_services import rookie_api as ra

_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, str(_ROOT / "scripts" / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


refpop = _load_script("build_reference_population")
backfill = _load_script("backfill_archive_sleeper_ids")


# ── Migration 074 ─────────────────────────────────────────────────

class TestMigration074:
    def test_migration_shape(self):
        files = sorted(Path("migrations").glob("074_*.sql"))
        assert len(files) == 1
        sql = files[0].read_text().lower()
        assert "alter table prospect_class_archive" in sql
        assert "add column if not exists sleeper_id" in sql


# ── Builder population (build_reference_population) ───────────────

class TestBuilderSleeperId:
    def _inputs(self):
        draft_class = [
            {"gsis_id": "00-1", "name": "Tested Wideout",
             "position": "WR", "draft_pick": 15, "college": "State U"},
            {"gsis_id": "00-2", "name": "Untested Back",
             "position": "RB", "draft_pick": 88, "college": "Tech"},
        ]
        prospects = [
            {"player_id": "00-1", "name": "Tested Wideout",
             "position": "WR", "school": "State U"},
            {"player_id": "00-2", "name": "Untested Back",
             "position": "RB"},
        ]
        scores = [
            {"player_id": "00-1", "position": "WR",
             "prospect_score": 87.5, "production_score": 88.0,
             "efficiency_score": 81.0, "breakout_profile_score": 77.0,
             "competition_score": 66.0},
            {"player_id": "00-2", "position": "RB",
             "prospect_score": 70.0, "production_score": 74.0},
        ]
        return draft_class, prospects, scores

    def test_crosswalk_resolves_sleeper_id(self):
        draft_class, prospects, scores = self._inputs()
        rows = refpop.build_archive_rows(
            2024, draft_class, prospects, scores, "3.27",
            gsis_to_sleeper={"00-1": "7564"})
        by_name = {r["player_name"]: r for r in rows}
        assert by_name["Tested Wideout"]["sleeper_id"] == "7564"
        # Not in the crosswalk: stays None, never name-matched.
        assert by_name["Untested Back"]["sleeper_id"] is None

    def test_no_crosswalk_no_sleeper_id(self):
        draft_class, prospects, scores = self._inputs()
        rows = refpop.build_archive_rows(
            2024, draft_class, prospects, scores, "3.27")
        assert all(r["sleeper_id"] is None for r in rows)

    def test_upsert_persists_and_never_erases_sleeper_id(self):
        sql = refpop._ARCHIVE_UPSERT_SQL
        assert "sleeper_id" in sql
        # A rebuild without a crosswalk hit must not NULL a stored id.
        assert "coalesce(excluded.sleeper_id" in sql.lower()


# ── Backfill planner ──────────────────────────────────────────────

def _archive_rows():
    return [
        {"player_name": "Ja'Marr Chase", "position": "WR",
         "draft_class_year": 2021, "sleeper_id": None},
        {"player_name": "Linked Vet", "position": "RB",
         "draft_class_year": 2021, "sleeper_id": "9999"},
        {"player_name": "No Draft Record", "position": "TE",
         "draft_class_year": 2021, "sleeper_id": None},
        {"player_name": "No Crosswalk", "position": "QB",
         "draft_class_year": 2021, "sleeper_id": None},
        {"player_name": "Twin Pick", "position": "WR",
         "draft_class_year": 2021, "sleeper_id": None},
    ]


def _draft_classes():
    return {2021: [
        {"name": "Ja'Marr Chase", "position": "WR", "gsis_id": "00-31"},
        {"name": "No Crosswalk", "position": "QB", "gsis_id": "00-32"},
        # Two different men, one (name, position) key: ambiguous.
        {"name": "Twin Pick", "position": "WR", "gsis_id": "00-33"},
        {"name": "Twin Pick", "position": "WR", "gsis_id": "00-34"},
    ]}


_CROSSWALK = {"00-31": "7564", "00-33": "1111", "00-34": "2222"}


class TestBackfillPlan:
    def test_crosswalk_join_resolves(self):
        plan = backfill.plan_backfill(
            _archive_rows(), _draft_classes(), _CROSSWALK)
        assert len(plan["updates"]) == 1
        u = plan["updates"][0]
        assert u["player_name"] == "Ja'Marr Chase"
        assert u["gsis_id"] == "00-31"
        assert u["sleeper_id"] == "7564"

    def test_already_linked_skipped(self):
        plan = backfill.plan_backfill(
            _archive_rows(), _draft_classes(), _CROSSWALK)
        assert plan["already"] == 1
        assert all(u["player_name"] != "Linked Vet"
                   for u in plan["updates"])

    def test_unresolvable_rows_are_listed_not_joined(self):
        plan = backfill.plan_backfill(
            _archive_rows(), _draft_classes(), _CROSSWALK)
        assert [r["player_name"] for r in plan["no_record"]] == [
            "No Draft Record"]
        assert [r["player_name"] for r in plan["no_crosswalk"]] == [
            "No Crosswalk"]
        assert [r["player_name"] for r in plan["ambiguous"]] == [
            "Twin Pick"]

    def test_conflicting_sleeper_ids_drop_both(self):
        rows = [
            {"player_name": "First Man", "position": "WR",
             "draft_class_year": 2020, "sleeper_id": None},
            {"player_name": "Second Man", "position": "RB",
             "draft_class_year": 2020, "sleeper_id": None},
        ]
        drafts = {2020: [
            {"name": "First Man", "position": "WR", "gsis_id": "00-41"},
            {"name": "Second Man", "position": "RB", "gsis_id": "00-42"},
        ]}
        # A corrupt crosswalk mapping both gsis ids to one sleeper id.
        plan = backfill.plan_backfill(rows, drafts,
                                      {"00-41": "5555", "00-42": "5555"})
        assert plan["updates"] == []
        assert len(plan["conflicts"]) == 2

    def test_dry_run_writes_nothing_and_write_applies(self):
        calls = []
        dry = backfill.execute_backfill(
            _archive_rows(), _draft_classes(), _CROSSWALK, write=False,
            apply_fn=lambda ups: calls.append(ups) or len(ups))
        assert calls == [] and dry["applied"] == 0
        wet = backfill.execute_backfill(
            _archive_rows(), _draft_classes(), _CROSSWALK, write=True,
            apply_fn=lambda ups: calls.append(ups) or len(ups))
        assert wet["applied"] == 1 and len(calls) == 1
# ── Serve: app.py wiring (live window, no archive hook) ───────────

def _live_row():
    return {
        "player_id": "ROOKIE_2026_TEST_WIDEOUT", "name": "Test Wideout",
        "sleeper_id": "9999", "draft_class_year": 2026,
        "school": "State U", "prospect_score": 88.0, "tier": 2,
        "tier_label": "Great Prospect", "overall_rank": 3,
        "position_rank": 1, "production_score": 90.0,
        "efficiency_score": 85.0, "age_score": 70.0,
        "breakout_profile_score": 80.0, "athleticism_score": 75.0,
        "competition_score": 65.0, "projected_draft_capital_score": 72.0,
        "confidence_score": 80.0, "key_reasons": "• Live notes",
        "rookie_value": 500.0, "rookie_sf_value": 480.0,
        "projected_round": 1, "projected_pick": 12, "num_mocks_used": 5,
        "height_inches": 73, "weight_lbs": 205, "forty_yard": 4.45,
        "ras_score": 9.1,
    }


@pytest.fixture
def live_window(monkeypatch):
    """Pin the live window to {2027, 2026} with one linked 2026 row,
    and silence the players_index name fallback."""
    from data_building.rookie_pipeline import pipeline as _pipeline
    monkeypatch.setattr(_pipeline, "get_active_rookie_class",
                        lambda: 2027)
    ra._cache.clear()
    ra._cache[2027] = []
    ra._cache[2026] = [_live_row()]
    monkeypatch.setattr(app, "get_players_index_global", lambda: {})
    yield
    ra._cache.clear()


class TestAppProspectScope:
    def test_live_window_still_wins_for_2026_player(self, live_window):
        # The {active, active-1} live window is production's and is
        # unchanged by the archive work: a linked 2026 player still
        # resolves from the live rankings.
        pd = app._prospect_data_for_player("9999")
        assert pd is not None
        assert pd["player_id"] == "ROOKIE_2026_TEST_WIDEOUT"
        assert pd["prospect_score"] == 88.0

    def test_no_record_player_payload_unchanged(self, live_window):
        # A player outside the live window — a veteran whose record
        # sits in prospect_class_archive, or a player with no record
        # at all — gets prospect_data None: the modal payload is
        # exactly what it was before the archive identity work.
        assert app._prospect_data_for_player("31337") is None


# ── The modal path has no archive hook (Kaedon, 2026-12-05) ──────

class TestNoArchiveHookOnModalPath:
    def test_rookie_api_has_no_modal_archive_resolver(self):
        # The resolver that fed the standard modal from
        # prospect_class_archive is removed. The archive's sleeper_id
        # serves the graded-class surface and future by-sleeper
        # joins — never this modal.
        assert not hasattr(ra, "archive_prospect_payload_for_sleeper")
        assert not hasattr(ra, "_archive_prospect_data")

    def test_prospect_lookup_source_has_no_archive_reference(self):
        import inspect
        src = inspect.getsource(app._prospect_data_for_player)
        assert "archive_prospect_payload_for_sleeper" not in src
        assert "prospect_class_archive" not in src



# ── Frontend gates (player_modal.js source) ───────────────────────

class TestPlayerModalJsGates:
    @pytest.fixture(scope="class")
    def js(self):
        return (_ROOT / "static" / "player_modal.js").read_text(
            encoding="utf-8")

    def test_comparables_gate_is_rookie_only(self, js):
        # No archive carve-out: comparables load only for a true
        # rookie, exactly as production had it before the archive
        # work (Kaedon, 2026-12-05).
        assert "pdObj.archive === true" not in js
        assert "data.is_rookie === true && pdObj && pdObj.player_id" in js
        assert ("/api/prospects/comparables/"
                "${encodeURIComponent(pdObj.player_id)}") in js

    def test_tab_visibility_is_rookie_only(self, js):
        # A scored prospect_data payload alone must never reveal the
        # Rookie tab for a veteran: visibility is is_rookie alone,
        # in both the initial render and the deferred patch.
        assert "_showProspectTab" not in js
        assert "_hasProspect" not in js
        assert "_dfdShow" not in js
        assert "_dfdProspect" not in js
