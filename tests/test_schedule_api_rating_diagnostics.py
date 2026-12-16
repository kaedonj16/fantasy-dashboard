from __future__ import annotations

import pytest
from flask import Flask

import routes.schedule_api_bp as schedule_routes


pytestmark = pytest.mark.integration


def _client(monkeypatch):
    application = Flask(__name__)
    application.register_blueprint(schedule_routes.schedule_api_bp)
    metadata = {"rating_source": "default-profile-fallback",
                "requested_scoring_profile": "requested-hash",
                "loaded_scoring_profile": "standard-ppr"}
    monkeypatch.setattr(schedule_routes, "_matchup_ratings_metadata", lambda *_a, **_k: metadata)
    monkeypatch.setattr(schedule_routes, "get_league_ctx_light", lambda *_a, **_k: {
        "raw_scoring_settings": {"rec": .5}, "users": [], "rosters": []})
    return application.test_client()


def test_schedule_diagnostics_expose_fallback_source(monkeypatch):
    client = _client(monkeypatch)
    player = {"pid": "1", "pos": "RB", "cells": [], "sos_rank": 1}
    monkeypatch.setattr(schedule_routes, "_compute_schedule_grid", lambda *_a, **_k: [player])
    monkeypatch.setattr(schedule_routes, "_matchup_rank_table", lambda *_a, **_k: (
        {"BUF": 1}, 1, {"BUF": {"completed_through_week": 4}}, True))
    payload = client.get("/api/schedule?season=2026&pids=1&league_id=L").get_json()
    assert payload["diagnostics"]["rating_source"] == "default-profile-fallback"
    assert payload["diagnostics"]["requested_scoring_profile"] == "requested-hash"


def test_schedule_rankings_uses_same_values_and_reports_source(monkeypatch):
    client = _client(monkeypatch)
    monkeypatch.setattr(schedule_routes, "get_players_index_global", lambda: {
        "1": {"name": "Runner", "pos": "RB", "team": "NE"}})
    monkeypatch.setattr(schedule_routes, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(schedule_routes, "_matchup_rank_table", lambda *_a, **_k: (
        {"BUF": 1}, 1,
        {"BUF": {"rank_value": 90.0, "multiplier": None, "fpts": 25}}, True))
    monkeypatch.setattr("utils.utils.load_week_schedule", lambda *_a: [
        {"home": "NE", "away": "BUF"}])

    payload = client.get(
        "/api/schedule-rankings?season=2026&week_start=1&week_end=1&position=RB&league_id=L"
    ).get_json()
    assert payload["diagnostics"]["rating_source"] == "default-profile-fallback"
    assert payload["rankings"][0]["cells"][0]["rank"] == 1
    assert payload["rankings"][0]["sos_rank"] == 1
    assert payload["rankings"][0]["ease_score"] == 50.0
    assert payload["rankings"][0]["adjusted_avg_percent"] is None


def _pit_qb_client(monkeypatch, values, projections):
    """PIT QB room shaped like production 2026-12-16: the starter fronts
    the team only if the endpoint looks at who is playing."""
    client = _client(monkeypatch)
    monkeypatch.setattr(schedule_routes, "get_players_index_global", lambda: {
        "12511": {"name": "Will Howard", "pos": "QB", "team": "PIT"},
        "9999": {"name": "Valued Backup", "pos": "QB", "team": "PIT"},
        "4972": {"name": "Mason Rudolph", "pos": "QB", "team": "PIT"},
    })
    monkeypatch.setattr(schedule_routes, "get_model_value_table_cached", lambda: values)
    monkeypatch.setattr(schedule_routes, "_matchup_rank_table", lambda *_a, **_k: (
        {"BUF": 1}, 1,
        {"BUF": {"rank_value": 90.0, "multiplier": None, "fpts": 25}}, True))
    monkeypatch.setattr("utils.utils.load_week_schedule", lambda *_a: [
        {"home": "PIT", "away": "BUF"}])
    monkeypatch.setattr("utils.utils.load_week_projection", lambda *_a: projections)
    monkeypatch.setattr(
        "utils.fantasy_scoring.weekly_projection_points",
        lambda proj, pid, *_a: float((proj.get(str(pid)) or {}).get("pts") or 0))
    return client


def test_schedule_rankings_starter_kept_and_fronts_team(monkeypatch):
    # Production shape: Rudolph and Howard both value 0, a third QB holds
    # all the model value, and only Rudolph (the actual starter since
    # Week 12) has a projection. Value-only ordering capped Rudolph out
    # entirely; starter-first keeps him and puts him first.
    client = _pit_qb_client(
        monkeypatch,
        values=[{"id": "9999", "value": 500.0}],
        projections={"4972": {"pts": 18.0}},
    )
    payload = client.get(
        "/api/schedule-rankings?season=2099&week_start=16&week_end=16&position=QB"
    ).get_json()
    names = [r["name"] for r in payload["rankings"]]
    assert names == ["Mason Rudolph", "Valued Backup"]


def test_schedule_rankings_starter_before_higher_value_backup(monkeypatch):
    # No cap pressure (QB cap is 2, room is 2 after the valued third QB is
    # left out of this room): the starter still fronts the team even when
    # the backup carries far more model value.
    client = _client(monkeypatch)
    monkeypatch.setattr(schedule_routes, "get_players_index_global", lambda: {
        "12511": {"name": "Will Howard", "pos": "QB", "team": "PIT"},
        "4972": {"name": "Mason Rudolph", "pos": "QB", "team": "PIT"},
    })
    monkeypatch.setattr(schedule_routes, "get_model_value_table_cached",
                        lambda: [{"id": "12511", "value": 900.0}])
    monkeypatch.setattr(schedule_routes, "_matchup_rank_table", lambda *_a, **_k: (
        {"BUF": 1}, 1,
        {"BUF": {"rank_value": 90.0, "multiplier": None, "fpts": 25}}, True))
    monkeypatch.setattr("utils.utils.load_week_schedule", lambda *_a: [
        {"home": "PIT", "away": "BUF"}])
    monkeypatch.setattr("utils.utils.load_week_projection",
                        lambda *_a: {"4972": {"pts": 18.0}})
    monkeypatch.setattr(
        "utils.fantasy_scoring.weekly_projection_points",
        lambda proj, pid, *_a: float((proj.get(str(pid)) or {}).get("pts") or 0))
    payload = client.get(
        "/api/schedule-rankings?season=2099&week_start=16&week_end=16&position=QB"
    ).get_json()
    names = [r["name"] for r in payload["rankings"]]
    assert names == ["Mason Rudolph", "Will Howard"]
