"""Tests for the past-class prospect archive (migration 058).

Past classes the live pipeline never stored get boards from
prospect_class_archive: one graded row per drafted QB/RB/WR/TE,
written by scripts/build_reference_population.py from the same
scores it grades for the percentile pools. These tests cover the
archive row shaping + rank computation, the combined (?year=all)
merge, the archive detail branch, the build script's archive row
assembly, and the migration. Synthetic data only; no DB needed.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_services import rookie_api as ra

_spec = importlib.util.spec_from_file_location(
    "build_reference_population",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "build_reference_population.py"))
refpop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refpop)


# ── Fixtures ────────────────────────────────────────────────────────

def _store_rows(year=2020):
    return [
        {"player_name": "Alpha Wideout", "position": "WR",
         "draft_class_year": year, "school": "State U",
         "actual_pick": 12, "prospect_score": 88.0,
         "production_score": 90.0, "efficiency_score": 85.0,
         "breakout_profile_score": 80.0, "competition_score": 70.0,
         "model_version": "3.7"},
        {"player_name": "Beta Back", "position": "RB",
         "draft_class_year": year, "school": "Tech",
         "actual_pick": 40, "prospect_score": 91.5,
         "production_score": 92.0, "efficiency_score": 88.0,
         "breakout_profile_score": 84.0, "competition_score": 60.0,
         "model_version": "3.7"},
        {"player_name": "Gamma Wideout", "position": "WR",
         "draft_class_year": year, "school": "State U",
         "actual_pick": 90, "prospect_score": 75.0,
         "production_score": 70.0, "efficiency_score": 66.0,
         "breakout_profile_score": 61.0, "competition_score": 50.0,
         "model_version": "3.7"},
        {"player_name": "Delta Tight", "position": "TE",
         "draft_class_year": year, "school": "A&M",
         "actual_pick": 65, "prospect_score": 82.0,
         "production_score": 78.0, "efficiency_score": 74.0,
         "breakout_profile_score": 71.0, "competition_score": 55.0,
         "model_version": "3.7"},
    ]


def _fake_population(pos):
    # 40 values per distribution: component_percentile needs >= 30.
    return {
        "values": {
            "production": [float(i) for i in range(40)],
            "efficiency": [float(i) for i in range(40)],
            "breakout": [float(i) for i in range(40)],
            "competition": [float(i * 2) for i in range(40)],  # 0..78
            "athleticism": [],
        },
        "drivers": {
            "production": [float(i * 10) for i in range(40)],  # 0..390
            "efficiency": [float(i) for i in range(40)],
            "breakout": [i / 100.0 for i in range(40)],        # 0..0.39
        },
        "classes": [2016, 2024],
        "n": 40,
    }


def _fake_ref_rows(pos):
    if pos != "WR":
        return []
    return [{
        "player_name": "Alpha Wideout", "draft_class_year": 2020,
        "season_rates": [50.0, 90.0],
        "advanced_marks": {"Yds/Rec": 15.0, "Dominator": 0.35},
        "testing_marks": {"forty_yard": 4.40, "vertical_inches": 38.0},
    }]


def _patch_archive(monkeypatch, rows_by_year):
    monkeypatch.setattr(
        ra, "_archive_store_rows",
        lambda year=None: list(rows_by_year.get(
            year, rows_by_year.get(None, []))) if year is not None
        else [r for rows in rows_by_year.values() for r in rows])
    monkeypatch.setattr(ra, "reference_population",
                        lambda pos, ref_rows=None: _fake_population(pos))
    monkeypatch.setattr(ra, "_reference_rows", _fake_ref_rows)
    ra._archive_cache.clear()


# ── Board shaping ───────────────────────────────────────────────────

class TestArchiveBoardShaping:
    def test_ranks_from_grade_order(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        board = ra._archive_board_rows(2020)
        assert [d["name"] for d in board] == [
            "Beta Back", "Alpha Wideout", "Delta Tight", "Gamma Wideout"]
        assert [d["overall_rank"] for d in board] == [1, 2, 3, 4]
        by_name = {d["name"]: d for d in board}
        assert by_name["Alpha Wideout"]["position_rank"] == 1
        assert by_name["Gamma Wideout"]["position_rank"] == 2
        assert by_name["Beta Back"]["position_rank"] == 1
        alpha = by_name["Alpha Wideout"]
        assert alpha["archive"] is True
        assert alpha["prospect_score"] == 88.0
        assert alpha["school"] == "State U"
        assert alpha["actual_pick"] == 12
        assert alpha["draft_class_year"] == 2020
        assert alpha["player_id"].startswith("ARCHIVE_2020_WR_")
        assert alpha["tag"]["band"] == "good"  # 80 <= 88 < 90

    def test_driver_percentiles_from_reference_marks(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        board = ra._archive_board_rows(2020)
        alpha = next(d for d in board if d["name"] == "Alpha Wideout")
        pct = alpha["percentiles"]
        # Production driver = best season rate 90.0; 10 of the 40
        # driver values (0..90 step 10) are at or below -> 25.
        assert pct["production"] == 25
        # Efficiency driver 15.0 vs 0..39 -> 16 at or below -> 40.
        assert pct["efficiency"] == 40
        # Breakout driver 0.35 vs 0..0.39 -> 36 at or below -> 90.
        assert pct["breakout"] == 90
        # Competition is score-based: 70.0 vs 0..78 step 2 -> 36 of
        # 40 at or below -> 90.
        assert pct["competition"] == 90

    def test_percentiles_hide_without_driver_marks(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        board = ra._archive_board_rows(2020)
        beta = next(d for d in board if d["name"] == "Beta Back")
        # No reference marks stored for Beta: the driver percentiles
        # hide (None) instead of falling back to the clipped scores.
        assert beta["percentiles"]["production"] is None
        assert beta["percentiles"]["efficiency"] is None
        assert beta["percentiles"]["breakout"] is None
        # Competition is score-based and still prints.
        assert beta["percentiles"]["competition"] is not None

    def test_unscored_and_non_skill_rows_never_surface(self, monkeypatch):
        rows = _store_rows() + [
            {"player_name": "No Grade", "position": "WR",
             "draft_class_year": 2020, "prospect_score": None},
            {"player_name": "A Corner", "position": "CB",
             "draft_class_year": 2020, "prospect_score": 99.0},
        ]
        _patch_archive(monkeypatch, {2020: rows})
        board = ra._archive_board_rows(2020)
        names = [d["name"] for d in board]
        assert "No Grade" not in names
        assert "A Corner" not in names


# ── Combined board ──────────────────────────────────────────────────

class TestCombinedBoard:
    def test_merge_dedupe_and_rerank(self, monkeypatch):
        archive = {2020: _store_rows(),
                   2025: [{"player_name": "Stored Star",
                           "position": "WR", "draft_class_year": 2025,
                           "school": "Big U", "actual_pick": 3,
                           "prospect_score": 70.0,
                           "production_score": 60.0,
                           "efficiency_score": 60.0,
                           "breakout_profile_score": 60.0,
                           "competition_score": 60.0,
                           "model_version": "3.7"}]}
        _patch_archive(monkeypatch, archive)
        stored_2025 = [{
            "player_id": "ROOKIE_2025_stored_star", "name": "Stored Star",
            "position": "WR", "draft_class_year": 2025,
            "prospect_score": 93.0, "overall_rank": 1, "position_rank": 1,
            "rank_delta": 4, "percentiles": {}, "tag": None,
        }]
        stored_2027 = [{
            "player_id": "ROOKIE_2027_top", "name": "Future Top",
            "position": "QB", "draft_class_year": 2027,
            "prospect_score": 95.0, "overall_rank": 1, "position_rank": 1,
            "rank_delta": 2, "percentiles": {}, "tag": None,
        }]
        monkeypatch.setattr(
            ra, "get_board_rows",
            lambda yr: stored_2025 if yr == 2025 else (
                stored_2027 if yr == 2027 else []))
        from data_building.rookie_pipeline import pipeline
        monkeypatch.setattr(pipeline, "get_active_rookie_class",
                            lambda: 2027)
        combined = ra._combined_board_rows()
        names = [d["name"] for d in combined]
        # Stored 2025 wins over its archive twin: one Stored Star,
        # carrying the stored grade, not the archive one.
        assert names.count("Stored Star") == 1
        star = next(d for d in combined if d["name"] == "Stored Star")
        assert star["prospect_score"] == 93.0
        # Ranked together by grade across classes.
        assert names[0] == "Future Top"      # 95.0
        assert names[1] == "Stored Star"     # 93.0
        assert names[2] == "Beta Back"       # 91.5 (archive, 2020)
        assert [d["overall_rank"] for d in combined] == list(
            range(1, len(combined) + 1))
        # Per-class deltas are meaningless on the combined board.
        assert all(d["rank_delta"] is None for d in combined)
        assert star["draft_class_year"] == 2025


# ── Detail branch ───────────────────────────────────────────────────

class TestArchiveDetail:
    def test_detail_carries_stored_sections_only(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        ra._testing_dist_cache.clear()
        pid = ra.archive_player_id(2020, "WR", "Alpha Wideout")
        detail = ra._archive_detail(pid)
        assert detail is not None
        assert detail["name"] == "Alpha Wideout"
        assert detail["prospect_score"] == 88.0
        assert detail["archive"] is True
        assert detail["class_size"] == 4
        assert detail["position_class_size"] == 2
        # Grade Breakdown: the stored leg scores ride the board row
        # and the detail's component_scores, keyed like the live
        # detail bundle.
        assert detail["production_score"] == 90.0
        assert detail["competition_score"] == 70.0
        assert detail["component_scores"] == {
            "production": 90.0, "efficiency": 85.0,
            "breakout": 80.0, "competition": 70.0}
        # Testing: the reference row's stored testing marks become
        # the athleticism block and the Testing rows.
        assert detail["athleticism"] == {
            "forty_yard": 4.40, "vertical_inches": 38.0}
        assert [t["label"] for t in detail["testing"]] == [
            "40-Yard Dash", "Vertical Jump"]
        assert detail["testing"][0]["result"] == "4.40"
        # Nothing the archive does not store is attached.
        for absent in ("seasons", "season_lines", "advanced",
                       "archetype", "key_reasons", "value",
                       "display_value"):
            assert absent not in detail

    def test_detail_without_testing_marks_has_no_testing(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        pid = ra.archive_player_id(2020, "RB", "Beta Back")
        detail = ra._archive_detail(pid)
        assert detail is not None
        # His leg scores still land; with no reference row at his
        # position there are no testing marks to attach.
        assert detail["component_scores"]["production"] == 92.0
        assert "athleticism" not in detail
        assert "testing" not in detail

    def test_unknown_archive_player_is_none(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        assert ra._archive_detail("ARCHIVE_2020_WR_nobody-real") is None
        assert ra._archive_detail("ROOKIE_2027_x") is None

    def test_id_round_trip(self):
        pid = ra.archive_player_id(2019, "TE", "T.J. Hockenson")
        assert ra._parse_archive_player_id(pid) == (
            2019, "TE", "t-j-hockenson")


# ── Archive detail: season lines + advanced from source data ────

def _src_season(**kw):
    base = {k: None for k in (
        "season", "games_played", "team", "conference", "pass_yards",
        "pass_tds", "pass_attempts", "completions", "interceptions",
        "rush_attempts", "rush_yards", "rush_tds", "receptions",
        "targets", "receiving_yards", "receiving_tds",
        "dominator_rating", "market_share_yards", "market_share_tds",
        "yds_per_carry", "yds_per_reception", "yds_per_attempt",
        "completion_pct", "td_int_ratio", "source")}
    base.update(kw)
    return base


_BETA_BACK_SEASONS = [
    _src_season(season=2018, team="Tech", games_played=13,
                rush_attempts=180, rush_yards=950, rush_tds=9,
                receptions=25, targets=34, receiving_yards=210,
                receiving_tds=2, dominator_rating=0.32,
                market_share_yards=0.30, market_share_tds=0.35,
                yds_per_carry=5.3, yds_per_reception=8.4,
                source="cfbd"),
    _src_season(season=2019, team="Tech", games_played=14,
                rush_attempts=220, rush_yards=1350, rush_tds=14,
                receptions=36, targets=48, receiving_yards=340,
                receiving_tds=3, dominator_rating=0.40,
                market_share_yards=0.36, market_share_tds=0.42,
                yds_per_carry=6.1, yds_per_reception=9.4,
                source="cfbd"),
]


class _SrcResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _SrcConn:
    """Serves rookie_prospect_source_data rows keyed by the pid the
    query asks for; every other table raises, which the detail
    builders fail-soft around by design."""

    def __init__(self, rows_by_pid):
        self._rows_by_pid = rows_by_pid
        self.requested_pids = []

    def execute(self, sql, params=None):
        if "rookie_prospect_source_data" in sql:
            pid = (params or (None,))[0]
            self.requested_pids.append(pid)
            return _SrcResult(
                [dict(r) for r in self._rows_by_pid.get(pid, [])])
        raise Exception("table not faked")

    def rollback(self):
        pass


def _patch_source_conn(monkeypatch, rows_by_pid):
    import contextlib

    import dashboard_services.db as db

    conn = _SrcConn(rows_by_pid)

    @contextlib.contextmanager
    def fake_get_conn(*a, **kw):
        yield conn

    monkeypatch.setattr(db, "get_conn", fake_get_conn)
    return conn


class TestArchiveDetailSeasonLines:
    def test_source_player_id_rule(self):
        # The id the historical backfill persisted under: regex
        # slug, apostrophes and periods become separators.
        assert ra._archive_source_player_id(
            2021, "Ja'Marr Chase") == "ROOKIE_2021_JA_MARR_CHASE"
        assert ra._archive_source_player_id(
            2019, "T.J. Hockenson") == "ROOKIE_2019_T_J_HOCKENSON"

    def test_detail_with_source_rows_carries_both_sections(
            self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        ra._advanced_dist_cache.clear()
        conn = _patch_source_conn(
            monkeypatch, {"ROOKIE_2020_BETA_BACK": _BETA_BACK_SEASONS})
        pid = ra.archive_player_id(2020, "RB", "Beta Back")
        detail = ra._archive_detail(pid)
        assert detail is not None
        # The source store was read under the pipeline player id.
        assert "ROOKIE_2020_BETA_BACK" in conn.requested_pids
        # Season Lines, in the live payload shape.
        lines = detail["season_lines"]
        assert [l["season"] for l in lines] == [2018, 2019]
        assert lines[1]["gp"] == 14
        assert lines[1]["rate"] == round((1350 + 340) / 14, 1)
        assert lines[1]["cells"]
        assert detail["season_line_columns"]
        assert all("priced" in l and "prod_price" in l for l in lines)
        assert "production_basis" in detail
        # Metric Breakdown: advanced rows plus the per-season and
        # marks blocks, every row carrying its percentile slot.
        advanced = detail["advanced"]
        assert len(advanced) >= 5
        assert all("label" in a and "percentile" in a for a in advanced)
        assert len(detail["advanced_seasons"]) == 2
        assert isinstance(detail["advanced_marks"], dict)

    def test_detail_without_source_rows_keeps_sections_absent(
            self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        _patch_source_conn(monkeypatch, {})
        pid = ra.archive_player_id(2020, "RB", "Beta Back")
        detail = ra._archive_detail(pid)
        assert detail is not None
        for absent in ("season_lines", "season_line_columns",
                       "production_basis", "advanced",
                       "advanced_seasons", "advanced_marks"):
            assert absent not in detail

    def test_detail_classifies_archetype_at_serve_time(
            self, monkeypatch):
        # R3 (2026-12-10 audit F3): the archive stores no archetype
        # at any layer, so the detail classifies from the loaded
        # season lines - the same pure function the live fallback
        # runs. Beta Back has source seasons; Gamma Wideout has
        # none and keeps the section absent.
        _patch_archive(monkeypatch, {2020: _store_rows()})
        ra._advanced_dist_cache.clear()
        _patch_source_conn(
            monkeypatch, {"ROOKIE_2020_BETA_BACK": _BETA_BACK_SEASONS})
        pid = ra.archive_player_id(2020, "RB", "Beta Back")
        detail = ra._archive_detail(pid)
        assert detail is not None
        assert detail["archetype"]
        assert detail["archetype_confidence"] in (
            "High", "Medium", "Low")
        # R6 disclosure rides along: the first disclosed fit is
        # the label's primary.
        assert detail["archetype_fits"]
        assert detail["archetype_fits"][0]["label"] == (
            detail["archetype"].split(" · ")[0])
        pid = ra.archive_player_id(2020, "WR", "Gamma Wideout")
        detail = ra._archive_detail(pid)
        assert detail is not None
        assert not detail.get("archetype")

    def test_archive_sections_match_live_builders(self, monkeypatch):
        # Same stored seasons in: the archive detail's two sections
        # equal the live detail path's, key for key.
        _patch_archive(monkeypatch, {2020: _store_rows()})
        ra._advanced_dist_cache.clear()
        _patch_source_conn(
            monkeypatch, {"ROOKIE_2020_BETA_BACK": _BETA_BACK_SEASONS})
        live_row = {"player_id": "ROOKIE_2020_BETA_BACK",
                    "name": "Beta Back", "position": "RB",
                    "school": "Tech", "production_score": 92.0,
                    "efficiency_score": 88.0}
        live = ra._get_prospect_detail("ROOKIE_2020_BETA_BACK", live_row)
        pid = ra.archive_player_id(2020, "RB", "Beta Back")
        detail = ra._archive_detail(pid)
        for key in ("season_lines", "season_line_columns",
                    "production_basis", "advanced",
                    "advanced_seasons", "advanced_marks"):
            assert detail[key] == live[key], key


# ── Endpoints ───────────────────────────────────────────────────────

def _client():
    from flask import Flask
    app = Flask(__name__)
    app.register_blueprint(ra.rookie_bp)
    return app.test_client()


class TestArchiveEndpoints:
    def test_rankings_falls_back_to_archive(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        monkeypatch.setattr(ra, "_get_rankings", lambda yr: [])
        resp = _client().get("/api/prospects/rankings?year=2020")
        assert resp.status_code == 200
        payload = resp.get_json()
        assert payload["archive"] is True
        assert payload["draft_class_year"] == 2020
        assert payload["total_players"] == 4
        assert payload["rankings"][0]["name"] == "Beta Back"
        # No dynasty values are fabricated for archive rows.
        assert "display_value" not in payload["rankings"][0]

    def test_rankings_all_combines(self, monkeypatch):
        row = {"player_id": "ARCHIVE_2020_RB_beta-back",
               "name": "Beta Back", "position": "RB",
               "draft_class_year": 2020, "prospect_score": 91.5,
               "overall_rank": 1, "position_rank": 1, "archive": True}
        monkeypatch.setattr(ra, "_combined_board_rows", lambda: [row])
        resp = _client().get("/api/prospects/rankings?year=all")
        assert resp.status_code == 200
        payload = resp.get_json()
        assert payload["draft_class_year"] == "all"
        assert payload["rankings"][0]["draft_class_year"] == 2020

    def test_player_detail_archive_branch(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        pid = ra.archive_player_id(2020, "WR", "Alpha Wideout")
        resp = _client().get(f"/api/prospects/player/{pid}")
        assert resp.status_code == 200
        assert resp.get_json()["name"] == "Alpha Wideout"
        resp404 = _client().get(
            "/api/prospects/player/ARCHIVE_2020_WR_ghost-player")
        assert resp404.status_code == 404

    def test_comparables_resolves_archive_prospect(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        cand = {"player_id": "HIST_2019_PRIOR_WIDEOUT",
                "name": "Prior Wideout", "position": "WR",
                "draft_class_year": 2019, "school": "Old U",
                "prospect_score": 86.0, "tier": 2,
                "tier_label": "Great Prospect", "overall_rank": 20,
                "position_rank": 5, "production_score": 88.0,
                "efficiency_score": 83.0, "breakout_profile_score": 78.0,
                "competition_score": 68.0, "athleticism_score": 70.0,
                "age_score": 60.0, "draft_capital_score": 55.0,
                "actual_pick": 45, "actual_round": 2,
                "actual_nfl_team": "BUF", "headshot_url": None,
                "sleeper_id": "1234"}

        class _Res:
            def fetchall(self):
                return [cand]

        class _Conn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, sql, params=()):
                return _Res()

        monkeypatch.setattr(
            "dashboard_services.db.get_conn", lambda: _Conn())
        pid = ra.archive_player_id(2020, "WR", "Alpha Wideout")
        resp = _client().get(f"/api/prospects/comparables/{pid}")
        assert resp.status_code == 200
        comps = resp.get_json()["comparables"]
        assert len(comps) == 1
        assert comps[0]["name"] == "Prior Wideout"
        # 77, not the pre-fix 87: the capital pair now counts for
        # archive prospects too, priced from picks on the one curve
        # (Alpha pick 12 -> 85.0 vs Prior pick 45 -> 53.77, a
        # 31-point gap the old code never saw — the archive row
        # carries no projected column, so the pair used to skip).
        assert comps[0]["similarity"] == 77
        assert comps[0]["components"]["production"] == 88
        # An unknown archive id resolves to no comps, not an error.
        resp = _client().get(
            "/api/prospects/comparables/ARCHIVE_2020_WR_ghost-player")
        assert resp.status_code == 200
        assert resp.get_json()["comparables"] == []


# ── Scouting Notes (migration 071) ──────────────────────────────────

class TestArchiveScoutingNotes:
    NOTES = ("• The offense ran through him: 42% of State U's "
             "receiving production\n"
             "• Volume and explosiveness at the same time: 121 "
             "receiving yards a game on 13.9 yards per catch")

    def _rows_with_notes(self):
        rows = _store_rows()
        rows[0]["key_reasons"] = self.NOTES  # Alpha Wideout
        return rows

    def test_board_row_carries_stored_notes(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: self._rows_with_notes()})
        board = ra._archive_board_rows(2020)
        alpha = next(d for d in board if d["name"] == "Alpha Wideout")
        assert alpha["key_reasons"] == self.NOTES
        # A row with nothing stored carries no key at all, so the
        # modal's fallback chain sees the same absence as a live row
        # without notes.
        beta = next(d for d in board if d["name"] == "Beta Back")
        assert "key_reasons" not in beta

    def test_detail_carries_stored_notes(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: self._rows_with_notes()})
        pid = ra.archive_player_id(2020, "WR", "Alpha Wideout")
        detail = ra._archive_detail(pid)
        assert detail is not None
        # Verbatim: the renderer splits the stored bullet string
        # itself; the payload must not reformat it.
        assert detail["key_reasons"] == self.NOTES

    def test_detail_omits_notes_section_when_unstored(self, monkeypatch):
        _patch_archive(monkeypatch, {2020: _store_rows()})
        pid = ra.archive_player_id(2020, "WR", "Alpha Wideout")
        detail = ra._archive_detail(pid)
        assert detail is not None
        assert "key_reasons" not in detail

    def test_detail_omits_notes_when_column_null(self, monkeypatch):
        rows = _store_rows()
        rows[0]["key_reasons"] = None
        _patch_archive(monkeypatch, {2020: rows})
        pid = ra.archive_player_id(2020, "WR", "Alpha Wideout")
        detail = ra._archive_detail(pid)
        assert detail is not None
        assert "key_reasons" not in detail


# ── Build script + migration ────────────────────────────────────────

class TestBuildArchiveRows:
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
             "production_score": 74.0},  # no grade: no archive row
        ]
        return draft_class, prospects, scores

    def test_archive_row_shape(self):
        draft_class, prospects, scores = self._inputs()
        rows = refpop.build_archive_rows(
            2024, draft_class, prospects, scores, "3.7")
        assert len(rows) == 1
        row = rows[0]
        assert row["player_name"] == "Tested Wideout"
        assert row["prospect_score"] == 87.5
        assert row["competition_score"] == 66.0
        assert row["school"] == "State U"
        assert row["actual_pick"] == 15
        assert row["model_version"] == "3.7"

    def test_school_falls_back_to_draft_class_college(self):
        draft_class, prospects, scores = self._inputs()
        prospects[0].pop("school")
        scores[1]["prospect_score"] = 70.0
        rows = refpop.build_archive_rows(
            2024, draft_class, prospects, scores, "3.7")
        by_name = {r["player_name"]: r for r in rows}
        assert by_name["Tested Wideout"]["school"] == "State U"
        assert by_name["Untested Back"]["school"] == "Tech"

    def test_archive_upsert_targets_archive_table(self):
        assert "prospect_class_archive" in refpop._ARCHIVE_UPSERT_SQL
        assert ("ON CONFLICT (position, draft_class_year, player_name)"
                in refpop._ARCHIVE_UPSERT_SQL)

    def test_archive_row_carries_key_reasons(self):
        draft_class, prospects, scores = self._inputs()
        scores[0]["key_reasons"] = "• Elite production volume"
        rows = refpop.build_archive_rows(
            2024, draft_class, prospects, scores, "3.7")
        assert rows[0]["key_reasons"] == "• Elite production volume"
        # The upsert persists them (migration 071's column), on both
        # the insert and the conflict-refresh side.
        assert "key_reasons" in refpop._ARCHIVE_UPSERT_SQL

    def test_archive_years_span_stored_classes(self):
        assert refpop.ARCHIVE_YEARS[0] == 2016
        assert 2025 in refpop.ARCHIVE_YEARS
        assert 2026 in refpop.ARCHIVE_YEARS


class TestMigration058:
    def test_migration_shape(self):
        files = sorted(Path("migrations/_archive").glob("058_*.sql"))
        assert len(files) == 1
        sql = files[0].read_text().lower()
        assert "create table if not exists prospect_class_archive" in sql
        assert "unique (position, draft_class_year, player_name)" in sql
        for col in ("player_name", "position", "draft_class_year",
                    "school", "actual_pick", "prospect_score",
                    "production_score", "efficiency_score",
                    "breakout_profile_score", "competition_score",
                    "model_version"):
            assert col in sql, col


class TestMigration071:
    def test_migration_shape(self):
        files = sorted(Path("migrations/_archive").glob("071_*.sql"))
        assert len(files) == 1
        sql = files[0].read_text().lower()
        assert "alter table prospect_class_archive" in sql
        assert "add column if not exists key_reasons" in sql


# ── Page ────────────────────────────────────────────────────────────

class TestProspectsPageClassSelector:
    def test_selector_markup_and_views(self):
        from dashboard_services.pages.rookies_page import (
            build_prospects_body)
        body = build_prospects_body(False) + "\n" + (Path(__file__).resolve().parent.parent / "static" / "prospects.js").read_text(encoding="utf-8")
        assert 'id="rkClass"' in body
        assert 'for="rkClass"' in body
        assert '<option value="all">All</option>' in body
        assert 'id="rkArchiveNote"' in body
        assert "Past classes graded with the current model" in body
        assert "rkSetClass" in body
        # The viewed class drives the CSV filename.
        assert "rkViewSel || rkDraftYear" in body
