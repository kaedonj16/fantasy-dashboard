"""Tests for daily NFL team refresh + DB overlay on players_index."""
from __future__ import annotations

import json

import pytest

# The lightweight CI lint job installs only pytest, but update_players imports
# ``requests`` at module load. Skip this module there instead of erroring during
# collection; the full-stack job has requests installed (see
# test_sleeper_projection_fetch.py for the same guard).
pytest.importorskip("requests")

from data_building.external_data import player_current_team as pct
from data_building.updates import update_players as up


@pytest.fixture(autouse=True)
def _clear_overlay_cache():
    pct.clear_overlay_cache()
    yield
    pct.clear_overlay_cache()


def test_normalize_nfl_team_aliases():
    assert pct.normalize_nfl_team("wsh") == "WAS"
    assert pct.normalize_nfl_team("JAC") == "JAX"
    assert pct.normalize_nfl_team("LA") == "LAR"
    assert pct.normalize_nfl_team("SEA") == "SEA"
    assert pct.normalize_nfl_team("FA") == ""
    assert pct.normalize_nfl_team(None) == ""


def test_apply_team_overlay_updates_team_and_bye(tmp_path, monkeypatch):
    index = {
        "1": {"name": "A", "team": "TB", "byeWeek": 11, "pos": "WR"},
        "2": {"name": "B", "team": "SEA", "byeWeek": 8, "pos": "RB"},
    }
    overlay = {"1": "SF"}
    bye = {"SF": 9, "SEA": 8}

    merged = pct.apply_team_overlay(index, overlay, bye_by_team=bye)

    # Original untouched
    assert index["1"]["team"] == "TB"
    assert merged is not index
    assert merged["1"]["team"] == "SF"
    assert merged["1"]["byeWeek"] == 9
    # Unchanged player shares the same object when no edit needed
    assert merged["2"]["team"] == "SEA"


def test_apply_team_overlay_noop_returns_same_object():
    index = {"1": {"name": "A", "team": "SEA", "pos": "WR"}}
    merged = pct.apply_team_overlay(index, {"1": "SEA"})
    assert merged is index


def test_update_player_teams_from_sleeper_writes_changes(tmp_path, monkeypatch):
    index_path = tmp_path / "players_index.json"
    index_path.write_text(json.dumps({
        "100": {"name": "Trader Joe", "team": "IND", "byeWeek": 11, "pos": "WR"},
        "101": {"name": "Stays Put", "team": "BUF", "byeWeek": 7, "pos": "RB"},
        "102": {"name": "Missing On Sleeper", "team": "KC", "byeWeek": 6, "pos": "TE"},
    }), encoding="utf-8")

    sleeper = {
        "100": {"full_name": "Trader Joe", "team": "PIT"},
        "101": {"full_name": "Stays Put", "team": "BUF"},
        # 102 absent from feed
        "103": {"full_name": "Not In Index", "team": "DAL"},
    }

    monkeypatch.setattr(up, "_bye_by_team", lambda: {"PIT": 5, "BUF": 7})

    result = up.update_player_teams_from_sleeper(
        index_path,
        write=True,
        keep_missing_team=True,
        sleeper_players=sleeper,
    )

    assert result["changed_count"] == 1
    assert result["changed_players"][0]["sleeper_id"] == "100"
    assert result["changed_players"][0]["old_team"] == "IND"
    assert result["changed_players"][0]["new_team"] == "PIT"

    written = json.loads(index_path.read_text(encoding="utf-8"))
    assert written["100"]["team"] == "PIT"
    assert written["100"]["byeWeek"] == 5
    assert written["101"]["team"] == "BUF"
    assert written["102"]["team"] == "KC"  # kept — missing on Sleeper


def test_update_player_teams_stamps_injury_status(tmp_path, monkeypatch):
    """Regression (2026-11-19): the index carried no injury_status at
    all, so the start-score bundle builder read "" for everyone and the
    start/sit pool's IR/Out exclusion never fired. The daily refresh
    must stamp the live Sleeper designation onto every indexed player
    ("" when healthy), including players whose team did not change,
    and clear a stale designation once Sleeper drops it."""
    index_path = tmp_path / "players_index.json"
    index_path.write_text(json.dumps({
        "100": {"name": "Hurt", "team": "LV", "pos": "TE"},
        "101": {"name": "Healthy", "team": "BUF", "pos": "RB"},
        "102": {"name": "Recovered", "team": "KC", "pos": "WR",
                "injury_status": "IR"},
    }), encoding="utf-8")
    monkeypatch.setattr(up, "_bye_by_team", lambda: {})

    result = up.update_player_teams_from_sleeper(
        index_path,
        write=True,
        keep_missing_team=True,
        sleeper_players={
            "100": {"full_name": "Hurt", "team": "LV",
                    "injury_status": "Questionable"},
            "101": {"full_name": "Healthy", "team": "BUF"},
            "102": {"full_name": "Recovered", "team": "KC",
                    "injury_status": None},
        },
    )

    assert result["changed_count"] == 0  # no team moved
    written = json.loads(index_path.read_text(encoding="utf-8"))
    assert written["100"]["injury_status"] == "Questionable"
    assert written["101"]["injury_status"] == ""
    assert written["102"]["injury_status"] == ""  # stale IR cleared


def test_update_keeps_team_when_sleeper_blank(tmp_path, monkeypatch):
    index_path = tmp_path / "players_index.json"
    index_path.write_text(json.dumps({
        "100": {"name": "Maybe FA", "team": "DAL", "pos": "WR"},
    }), encoding="utf-8")
    monkeypatch.setattr(up, "_bye_by_team", lambda: {})

    result = up.update_player_teams_from_sleeper(
        index_path,
        write=True,
        keep_missing_team=True,
        sleeper_players={"100": {"full_name": "Maybe FA", "team": None}},
    )
    assert result["changed_count"] == 0
    written = json.loads(index_path.read_text(encoding="utf-8"))
    assert written["100"]["team"] == "DAL"


def test_update_clears_team_when_sleeper_lists_no_team(tmp_path, monkeypatch):
    """A player present in the Sleeper feed with team=None is a free agent.

    Real shape captured from the live Sleeper feed 2026-12-16: Aaron
    Rodgers (id 96), released by Pittsburgh on 2026-11-25, comes back as
    team=None / status Active while the index still carried PIT, so he
    kept rendering as Pittsburgh's QB on Schedule Rankings.
    """
    index_path = tmp_path / "players_index.json"
    index_path.write_text(json.dumps({
        "96": {"name": "Aaron Rodgers", "team": "PIT", "byeWeek": 5, "pos": "QB"},
        "4972": {"name": "Mason Rudolph", "team": "PIT", "byeWeek": 5, "pos": "QB"},
    }), encoding="utf-8")
    monkeypatch.setattr(up, "_bye_by_team", lambda: {"PIT": 5})

    result = up.update_player_teams_from_sleeper(
        index_path,
        write=True,
        sleeper_players={
            "96": {"full_name": "Aaron Rodgers", "first_name": "Aaron",
                   "last_name": "Rodgers", "team": None, "status": "Active",
                   "position": "QB"},
            "4972": {"full_name": "Mason Rudolph", "team": "PIT"},
        },
    )
    assert result["changed_count"] == 1
    assert result["changed_players"][0]["sleeper_id"] == "96"
    assert result["changed_players"][0]["old_team"] == "PIT"
    assert result["changed_players"][0]["new_team"] == ""

    written = json.loads(index_path.read_text(encoding="utf-8"))
    assert written["96"]["team"] == ""  # FA — schedule rankings skip him
    assert written["4972"]["team"] == "PIT"


def test_update_keeps_team_when_blank_record_has_no_identity(tmp_path, monkeypatch):
    """A malformed Sleeper record (no name at all) is not trusted as a release."""
    index_path = tmp_path / "players_index.json"
    index_path.write_text(json.dumps({
        "100": {"name": "Real Player", "team": "DAL", "pos": "WR"},
    }), encoding="utf-8")
    monkeypatch.setattr(up, "_bye_by_team", lambda: {})

    result = up.update_player_teams_from_sleeper(
        index_path,
        write=True,
        sleeper_players={"100": {"team": None}},
    )
    assert result["changed_count"] == 0
    written = json.loads(index_path.read_text(encoding="utf-8"))
    assert written["100"]["team"] == "DAL"


def test_refresh_current_nfl_teams_upserts_fa_to_db(tmp_path, monkeypatch):
    """The daily refresh (defaults) writes the FA clearing into the shared
    player_current_team overlay, which is what the web service reads."""
    players = tmp_path / "players_index.json"
    relevant = tmp_path / "players_index_relevant.json"
    payload = {
        "96": {"name": "Aaron Rodgers", "team": "PIT", "pos": "QB", "byeWeek": 5},
    }
    players.write_text(json.dumps(payload), encoding="utf-8")
    relevant.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(up, "path_players_index", lambda: str(players))
    monkeypatch.setattr(up, "path_relevant_index", lambda: str(relevant))
    monkeypatch.setattr(up, "_bye_by_team", lambda: {"PIT": 5})
    monkeypatch.setattr(
        up,
        "fetch_sleeper_players",
        lambda: {"96": {"full_name": "Aaron Rodgers", "team": None,
                        "status": "Active"}},
    )

    upserts = {}
    values = {}
    monkeypatch.setattr(up, "upsert_current_teams",
                        lambda teams: (upserts.update(teams), len(teams))[1])
    monkeypatch.setattr(up, "update_player_values_teams",
                        lambda teams: (values.update(teams), len(teams))[1])

    summary = up.refresh_current_nfl_teams(write_files=True, write_db=True)

    assert summary["changed_count"] == 1
    assert upserts["96"] == ""
    assert values == {"96": ""}
    assert json.loads(players.read_text())["96"]["team"] == ""


def test_refresh_current_nfl_teams_upserts_db(tmp_path, monkeypatch):
    players = tmp_path / "players_index.json"
    relevant = tmp_path / "players_index_relevant.json"
    payload = {
        "200": {"name": "Move Me", "team": "CHI", "pos": "WR", "byeWeek": 7},
        "201": {"name": "Stay", "team": "GB", "pos": "RB", "byeWeek": 5},
    }
    players.write_text(json.dumps(payload), encoding="utf-8")
    relevant.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(up, "path_players_index", lambda: str(players))
    monkeypatch.setattr(up, "path_relevant_index", lambda: str(relevant))
    monkeypatch.setattr(up, "_bye_by_team", lambda: {"MIN": 6, "GB": 5})
    monkeypatch.setattr(
        up,
        "fetch_sleeper_players",
        lambda: {
            "200": {"full_name": "Move Me", "team": "MIN"},
            "201": {"full_name": "Stay", "team": "GB"},
        },
    )

    upserts = {}
    values = {}

    def fake_upsert(teams):
        upserts.update(teams)
        return len(teams)

    def fake_values(teams):
        values.update(teams)
        return len(teams)

    monkeypatch.setattr(up, "upsert_current_teams", fake_upsert)
    monkeypatch.setattr(up, "update_player_values_teams", fake_values)

    summary = up.refresh_current_nfl_teams(write_files=True, write_db=True)

    assert summary["changed_count"] == 1
    assert upserts["200"] == "MIN"
    assert upserts["201"] == "GB"
    assert values == {"200": "MIN"}
    assert json.loads(players.read_text())["200"]["team"] == "MIN"


def test_load_players_index_wires_team_overlay():
    """Guard that load_players_index overlays DB teams without importing utils
    (utils pulls requests/Flask — not in the slim unit-CI image)."""
    from pathlib import Path

    source = Path("utils/data_cache.py").read_text(encoding="utf-8")
    assert "def load_players_index()" in source
    assert "def _overlay_players_index(" in source
    assert "apply_team_overlay" in source
    assert "load_current_team_overlay" in source
    assert "player_current_team" in source
