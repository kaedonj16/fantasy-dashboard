"""Tests for the /api/prospects/rankings LIST payload diet (Batch 1).

The board renders identity, the band tag, the featured flag and three
component percentiles per row; everything else is modal material the
per-player detail endpoint supplies in full. The list response drops
the detail-only fields, slims percentiles to the board's three keys,
drops value size variants that merely duplicate the canonical value
(differing variants are real data and stay), hoists per-response
constants to the envelope, and carries an ETag + Cache-Control so
repeat visits revalidate instead of re-downloading.

The fixture is a trimmed REAL sample: three full rows captured from
the live guest endpoint on 2026-12-05 (tests/fixtures/
prospects_rankings_2026_sample.json) — one ordinary row, one whose
rookie-value size variants genuinely differ (Omar Cooper Jr.), and
one whose calibrated `value` is absent so display_value falls back
to rookie_value (Max Bredeson).
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)
pytest.importorskip("flask")

import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_services import rookie_api as ra

_FIXTURE = (Path(__file__).parent / "fixtures"
            / "prospects_rankings_2026_sample.json")


def _real_rows():
    return json.loads(_FIXTURE.read_text())


def _client():
    from flask import Flask
    app = Flask(__name__)
    app.register_blueprint(ra.rookie_bp)
    return app.test_client()


_DROPPED = ("key_reasons", "trajectory", "archetype_receipt",
            "tier_label")


class TestSlimListRows:
    def test_real_sample_diet(self):
        rows = _real_rows()
        assert len(rows) == 3
        slimmed, hoisted = ra._slim_list_rows(copy.deepcopy(rows))
        for d in slimmed:
            for f in _DROPPED:
                assert f not in d, f"{f} survived on {d.get('name')}"
            # Board fields survive untouched.
            for f in ("player_id", "name", "position", "school",
                      "overall_rank", "position_rank", "prospect_score",
                      "tag", "featured", "display_value"):
                assert f in d
            # Percentiles slim to exactly the board's three keys.
            assert set(d["percentiles"]) == {
                "production", "efficiency", "breakout"}
        # Constants hoist: one class, one model version, one stamp.
        assert hoisted["model_version"] == "3.27"
        assert hoisted["draft_class_year"] == 2026
        assert "calculated_at" in hoisted
        for d in slimmed:
            assert "model_version" not in d
            assert "draft_class_year" not in d

    def test_differing_value_variants_survive(self):
        slimmed, _ = ra._slim_list_rows(copy.deepcopy(_real_rows()))
        by_name = {d["name"]: d for d in slimmed}
        cooper = by_name["Omar Cooper Jr."]
        # His size variants genuinely differ from the canonical value:
        # every one of them is real data and must stay.
        assert cooper["rookie_value_8"] != cooper["rookie_value"]
        for k in ("rookie_value_8", "rookie_value_12", "rookie_value_14",
                  "rookie_sf_value_8", "rookie_sf_value_12",
                  "rookie_sf_value_14"):
            assert k in cooper
        # Rows whose variants are identical keep only the canonical.
        love = by_name["Jeremiyah Love"]
        assert "rookie_value" in love
        for k in ("rookie_value_8", "rookie_value_12", "rookie_value_14",
                  "rookie_sf_value_8", "rookie_sf_value_12",
                  "rookie_sf_value_14"):
            assert k not in love

    def test_value_field_survives_slimming(self):
        # The gated market value is board content now (the Value
        # column renders from it), so the slim pass keeps the field;
        # gating itself happens in the endpoint (see
        # TestRankingsEndpointDiet.test_ungated_rows_carry_null_value).
        slimmed, _ = ra._slim_list_rows(copy.deepcopy(_real_rows()))
        love = next(d for d in slimmed if d["name"] == "Jeremiyah Love")
        assert "value" in love

    def test_input_rows_not_mutated(self):
        rows = _real_rows()
        snapshot = copy.deepcopy(rows)
        ra._slim_list_rows(rows)
        assert rows == snapshot

    def test_no_hoist_when_values_differ(self):
        rows = [{"name": "A", "model_version": "3.27",
                 "draft_class_year": 2020},
                {"name": "B", "model_version": "3.27",
                 "draft_class_year": 2021}]
        slimmed, hoisted = ra._slim_list_rows(rows)
        assert "draft_class_year" not in hoisted
        assert slimmed[0]["draft_class_year"] == 2020
        assert hoisted["model_version"] == "3.27"


class TestRankingsEndpointDiet:
    def _patch_live(self, monkeypatch):
        rows = _real_rows()
        # The captured JSON carries the value family as strings; the
        # DB rows the endpoint actually sorts carry Decimals. Coerce
        # so the fixture feeds the endpoint DB-shaped rows.
        for r in rows:
            for k, v in list(r.items()):
                if isinstance(v, str) and ("value" in k or k == "tier"):
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
        monkeypatch.setattr(ra, "_get_rankings",
                            lambda yr: copy.deepcopy(rows))
        # Board enrichment / deltas / featured are fail-soft without a
        # DB, but pin them off so the test is hermetic.
        monkeypatch.setattr(ra, "_attach_rank_deltas",
                            lambda result, year: None)
        monkeypatch.setattr(ra, "_attach_board_enrichment",
                            lambda result: None)
        monkeypatch.setattr(ra, "_attach_featured",
                            lambda result, year=None: None)

    def test_list_response_is_slim_with_etag(self, monkeypatch):
        self._patch_live(monkeypatch)
        resp = _client().get("/api/prospects/rankings?year=2026")
        assert resp.status_code == 200
        assert resp.headers.get("ETag", "").startswith('"rk-')
        assert resp.headers.get("Cache-Control") == "public, max-age=1800"
        payload = resp.get_json()
        assert payload["model_version"] == "3.27"
        assert payload["draft_class_year"] == 2026
        row = payload["rankings"][0]
        for f in _DROPPED:
            assert f not in row
        assert set(row["percentiles"]) == {
            "production", "efficiency", "breakout"}

    def test_ungated_rows_carry_null_value(self, monkeypatch):
        # The fixture rows carry no draft_confirmed flag, so none of
        # them passes the has-value test: the endpoint must null the
        # market values (never the grade translation) while
        # display_value keeps its legacy fallback for internal use.
        self._patch_live(monkeypatch)
        resp = _client().get("/api/prospects/rankings?year=2026")
        assert resp.status_code == 200
        rows = resp.get_json()["rankings"]
        assert rows
        for row in rows:
            assert row["has_value"] is False
            assert row["value"] is None
            assert row["sf_value"] is None
        bredeson = next(d for d in rows if d["name"] == "Max Bredeson")
        assert bredeson["display_value"] is not None

    def test_if_none_match_returns_304(self, monkeypatch):
        self._patch_live(monkeypatch)
        client = _client()
        first = client.get("/api/prospects/rankings?year=2026")
        etag = first.headers["ETag"]
        second = client.get("/api/prospects/rankings?year=2026",
                            headers={"If-None-Match": etag})
        assert second.status_code == 304
        assert second.get_data() == b""
        assert second.headers.get("ETag") == etag

    def test_detail_endpoint_stays_full(self, monkeypatch):
        self._patch_live(monkeypatch)
        monkeypatch.setattr(
            ra, "_get_prospect_detail",
            lambda pid, row: {
                "percentiles": {"production": 1, "efficiency": 2,
                                "breakout": 3, "competition": 4,
                                "athleticism": 5},
                "archetype_receipt": "receipt",
            })
        rows = _real_rows()
        pid = rows[0]["player_id"]
        resp = _client().get(f"/api/prospects/player/{pid}?year=2026")
        assert resp.status_code == 200
        detail = resp.get_json()
        # The modal's fields are all still here: the list diet must
        # not starve the detail endpoint that replaces it.
        assert detail["key_reasons"]
        assert detail["archetype_receipt"] == "receipt"
        assert set(detail["percentiles"]) == {
            "production", "efficiency", "breakout", "competition",
            "athleticism"}


class TestArchivePathDiet:
    def test_archive_rows_are_slimmed_too(self, monkeypatch):
        arch = [{
            "player_id": "ARCHIVE_2020_WR_alpha-wideout",
            "name": "Alpha Wideout", "position": "WR",
            "draft_class_year": 2020, "prospect_score": 88.0,
            "overall_rank": 1, "position_rank": 1, "archive": True,
            "key_reasons": "• note", "model_version": "3.27",
            "percentiles": {"production": 90, "efficiency": 80,
                            "breakout": 70, "competition": 60,
                            "athleticism": 50},
            "tag": {"band": "good", "label": "Good Prospect"},
        }]
        monkeypatch.setattr(ra, "_get_rankings", lambda yr: [])
        monkeypatch.setattr(ra, "_archive_board_rows", lambda yr: arch)
        resp = _client().get("/api/prospects/rankings?year=2020")
        assert resp.status_code == 200
        assert resp.headers.get("ETag", "").startswith('"rk-')
        payload = resp.get_json()
        assert payload["archive"] is True
        row = payload["rankings"][0]
        assert "key_reasons" not in row
        assert set(row["percentiles"]) == {
            "production", "efficiency", "breakout"}
        assert payload["model_version"] == "3.27"
