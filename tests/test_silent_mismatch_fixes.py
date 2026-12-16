"""Regression tests for the 2026-12-16 silent-mismatch sweep fixes.

Three serve-time defects of the same family - a value quietly
wrong or silently absent, with no error anywhere:

(a) The prospect detail's utilization recompute read RAW season
    rows while score_prospect grades from targets-guarded rows
    (_season_targets_guarded). For every player with a fragment
    targets season (targets below receptions, or a >90% catch
    rate on 20+), the modal's utilization disagreed with the
    grade's - 162 of 368 ranked players in production, worst
    +57 points. The detail must compute from guarded seasons.

(b) The rookie-ADP name fallback built its name map by dict
    comprehension, so a normalized name claimed by two sleeper
    ids (two Justin Jeffersons, two Antonio Williamses in the
    2026 files) silently kept one player's ADP and could hand
    it to an unlinked namesake prospect. Ambiguous names now
    drop out of the fallback (fail-closed).

(c) The live detail payload never carried class_size /
    position_class_size / actual_pick, which the archive detail
    does carry and the modal's Class Standing renders only when
    present - so those lines silently never rendered for live
    players, including drafted players with a stored pick.
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import contextlib
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_services import rookie_api as ra


def _client():
    from flask import Flask
    app = Flask(__name__)
    app.register_blueprint(ra.rookie_bp)
    return app.test_client()


# ── (a) serve-time utilization reads guarded seasons ─────────

class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeDetailConn:
    """Serves the source-data queries; every other table raises,
    which the detail builder fail-softs around by design."""

    def __init__(self, season_rows):
        self._season_rows = season_rows

    def execute(self, sql, params=None):
        if "rookie_prospect_source_data" in sql:
            if "pbp_rush_att" in sql:
                return _Result([])
            return _Result(self._season_rows)
        raise Exception("table not faked")

    def rollback(self):
        pass


def _season(**kw):
    base = {k: None for k in ra._SEASON_COLS}
    base.update(kw)
    return base


def _detail_with(monkeypatch, season_rows, row):
    import dashboard_services.db as db

    conn = _FakeDetailConn(season_rows)

    @contextlib.contextmanager
    def fake_get_conn(*a, **kw):
        yield conn

    monkeypatch.setattr(db, "get_conn", fake_get_conn)
    return ra._get_prospect_detail(row["player_id"], row)


class TestServeUtilizationGuard:
    # One completed WR season whose stored targets (50) sit BELOW
    # its receptions (80): a pipeline fragment the grade reads as
    # missing, falling back to the receptions proxy (8.0 rec/g).
    # Raw, the same row prices 5.0 targets/g on the targets scale.
    SEASON = _season(
        season=2025, games_played=10, team="State U", conference="SEC",
        receptions=80, targets=50, receiving_yards=1000, receiving_tds=8,
        dominator_rating=0.35, market_share_yards=0.30,
        market_share_tds=0.30)
    ROW = {"player_id": "T_GUARD", "name": "Guard Case",
           "position": "WR", "school": "State U", "age": 21.0,
           "prospect_score": 70.0}

    def test_detail_utilization_matches_grade_input(self, monkeypatch):
        from data_building.rookie_pipeline.prospect_model import (
            calc_utilization_score, _role_gated_seasons,
            _season_targets_guarded)

        detail = _detail_with(monkeypatch, [dict(self.SEASON)], dict(self.ROW))
        guarded = [_season_targets_guarded(dict(self.SEASON))]
        expected = calc_utilization_score(
            _role_gated_seasons(guarded, "WR"), "WR")
        assert expected is not None
        assert detail["utilization_score"] == round(float(expected), 1)

    def test_fixture_actually_exercises_the_guard(self):
        # Sanity: raw and guarded reads of this fixture disagree,
        # so the test above can actually fail if the guard is
        # dropped from the detail path again.
        from data_building.rookie_pipeline.prospect_model import (
            calc_utilization_score, _role_gated_seasons,
            _season_targets_guarded)

        raw = calc_utilization_score(
            _role_gated_seasons([dict(self.SEASON)], "WR"), "WR")
        guarded = calc_utilization_score(
            _role_gated_seasons(
                [_season_targets_guarded(dict(self.SEASON))], "WR"), "WR")
        assert raw is not None and guarded is not None
        assert abs(float(raw) - float(guarded)) > 5.0


# ── (b) ADP name fallback drops ambiguous names ──────────────

class TestAdpNameFallbackAmbiguity:
    def _patch_files(self, monkeypatch, tmp_path):
        import utils.paths as up

        data_dir = tmp_path / "data"
        cache_dir = tmp_path / "cache"
        data_dir.mkdir()
        cache_dir.mkdir()
        (data_dir / "league_adp_rookie_sf_2027.json").write_text(json.dumps({
            "111": {"avg_pick": 10.0},
            "222": {"avg_pick": 20.0},
            "333": {"avg_pick": 30.0},
        }))
        (cache_dir / "players_index.json").write_text(json.dumps({
            "111": {"name": "Unique Player"},
            "222": {"name": "Twin Player"},
            "333": {"name": "Twin Player"},
        }))
        monkeypatch.setattr(up, "DATA_DIR", data_dir)
        monkeypatch.setattr(up, "CACHE_DIR", cache_dir)

    def test_ambiguous_name_gets_no_adp(self, monkeypatch, tmp_path):
        self._patch_files(monkeypatch, tmp_path)
        rows = [{"name": "Twin Player", "sleeper_id": None}]
        ra._attach_rookie_adp(rows, 2027)
        assert rows[0].get("sf_avg_pick") is None

    def test_unique_name_still_attaches(self, monkeypatch, tmp_path):
        self._patch_files(monkeypatch, tmp_path)
        rows = [{"name": "Unique Player", "sleeper_id": None}]
        ra._attach_rookie_adp(rows, 2027)
        assert rows[0].get("sf_avg_pick") == 10.0

    def test_direct_id_attach_unaffected(self, monkeypatch, tmp_path):
        self._patch_files(monkeypatch, tmp_path)
        rows = [{"name": "Twin Player", "sleeper_id": "222"}]
        ra._attach_rookie_adp(rows, 2027)
        assert rows[0].get("sf_avg_pick") == 20.0


# ── (c) live detail carries the Class Standing fields ────────

class TestDetailClassStandingFields:
    def _patch_detail(self, monkeypatch, actual_pick):
        rows = [
            {"player_id": "T1", "name": "Target", "position": "WR",
             "school": "State U", "overall_rank": 1, "position_rank": 1,
             "prospect_score": 90.0},
            {"player_id": "T2", "name": "Other WR", "position": "WR",
             "school": "State U", "overall_rank": 2, "position_rank": 2,
             "prospect_score": 80.0},
            {"player_id": "T3", "name": "Back", "position": "RB",
             "school": "State U", "overall_rank": 3, "position_rank": 1,
             "prospect_score": 70.0},
        ]
        monkeypatch.setattr(ra, "_get_rankings",
                            lambda yr: copy.deepcopy(rows))
        monkeypatch.setattr(ra, "_get_prospect_detail",
                            lambda pid, r: {})
        monkeypatch.setattr(ra, "_live_draft_confirmed", lambda pid: True)
        monkeypatch.setattr(ra, "_live_actual_pick",
                            lambda pid: actual_pick)
        monkeypatch.setattr(ra, "_attach_profile_bridge",
                            lambda payload, draft_confirmed: None)
        monkeypatch.setattr(ra, "_with_capital_note", lambda d: None)
        monkeypatch.setattr(ra, "_with_film_notes", lambda d, pid: None)
        monkeypatch.setattr(ra, "_stamp_headshot", lambda d: None)
        monkeypatch.setattr(ra, "_cs_mv_map", lambda: {})

    def test_counts_and_pick_present(self, monkeypatch):
        self._patch_detail(monkeypatch, 7)
        resp = _client().get("/api/prospects/player/T1?year=2026")
        assert resp.status_code == 200
        d = resp.get_json()
        assert d["class_size"] == 3
        assert d["position_class_size"] == 2
        assert d["actual_pick"] == 7

    def test_no_pick_omits_field_but_keeps_counts(self, monkeypatch):
        self._patch_detail(monkeypatch, None)
        resp = _client().get("/api/prospects/player/T1?year=2026")
        assert resp.status_code == 200
        d = resp.get_json()
        assert d["class_size"] == 3
        assert d["position_class_size"] == 2
        assert d.get("actual_pick") is None
