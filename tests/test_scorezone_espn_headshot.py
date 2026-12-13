"""_rz_espn_headshot: canonical ESPN photo for ScoreZone player_info.

The field-board pin used to fall back to Sleeper's 350x254 paletted
thumb because the ScoreZone payload never carried an ESPN photo. The
resolver mirrors _stamp_espn_headshot: stored espnHeadshot wins, else
the full ESPN URL is built from the players index's espnID.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import app as app_mod


def test_stored_headshot_wins():
    idx = {"8112": {"espnID": "4426502",
                    "espnHeadshot": "https://a.espncdn.com/i/headshots/nfl/players/full/4426502.png"}}
    assert app_mod._rz_espn_headshot("8112", idx) == idx["8112"]["espnHeadshot"]


def test_espn_id_only_builds_full_url():
    idx = {"8112": {"espnID": "4426502"}}
    assert app_mod._rz_espn_headshot("8112", idx) == \
        "https://a.espncdn.com/i/headshots/nfl/players/full/4426502.png"


def test_missing_player_or_id_returns_empty():
    assert app_mod._rz_espn_headshot("9999", {"8112": {"espnID": "4426502"}}) == ""
    assert app_mod._rz_espn_headshot("8112", {"8112": {"name": "No IDs"}}) == ""
    assert app_mod._rz_espn_headshot("", {"8112": {"espnID": "4426502"}}) == ""
    assert app_mod._rz_espn_headshot(None, {}) == ""
