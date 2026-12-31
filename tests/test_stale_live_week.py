"""A finished week must not render LIVE anywhere (2026-12-31).

Kaedon, viewing Blackedraw Week 16 on Dec 31 (Week 16 ended Dec 22):
the Weekly Hub header said LIVE, the League Scores rail said
"Week 16 · 5 live", and every game carried a LIVE pill.

Two roots, both covered here:

1. Per-game status: the on-disk week schedule is fetched once and never
   refreshed, so its rows can carry a Tank01 live verdict
   (gameStatusCode "1") captured mid-game forever. The shared status
   builder (build_status_for_week -> normalize_game_status_from_
   scoreboard) now expires a live verdict whose kickoff / game date is
   long past, so a stale-live schedule yields FINAL statuses -- and the
   League Scores payload built from them reads "final", never "in".

2. Header badge / poll: the hub baked its live flag from the CURRENT
   week (_games_scheduled_today(season, current_week)); it now bakes
   from the DISPLAYED week and /api/weekly-week re-stamps it per week
   via the payload's week_live flag.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import utils.game_status as gs
from dashboard_services.matchups import build_league_scores_list

_ROOT = Path(__file__).resolve().parents[1]

NOW = datetime(2026, 12, 31, 17, 37, tzinfo=timezone.utc)


def _stale_live_games():
    """Real-shaped Tank01 schedule rows captured while Week 16 was live:
    every row still claims In Progress nine days later."""
    old = int((NOW - timedelta(days=9)).timestamp())
    return [
        {"gameID": "20261222_KC@DEN", "home": "DEN", "away": "KC",
         "gameStatusCode": "1", "gameStatus": "In Progress",
         "gameTime_epoch": old, "gameDate": "20261222"},
        {"gameID": "20261222_BUF@NYJ", "home": "NYJ", "away": "BUF",
         "gameStatusCode": "1", "gameStatus": "In Progress",
         "gameTime_epoch": old, "gameDate": "20261222"},
    ]


def test_status_for_week_expires_stale_live_rows(monkeypatch):
    monkeypatch.setattr(gs, "get_nfl_games_for_week",
                        lambda week, season, **kw: _stale_live_games())
    players_index = {
        "p_kc": {"team": "KC"}, "p_den": {"team": "DEN"},
        "p_buf": {"team": "BUF"}, "p_nyj": {"team": "NYJ"},
    }
    statuses = gs.build_status_for_week(2026, 16, players_index, {})
    assert statuses
    assert set(statuses.values()) == {"final"}


def test_status_for_week_live_current_week_stays_in_progress(monkeypatch):
    # Pin the module clock to NOW: build_status_for_week reads the real
    # clock, so an unpinned "1h ago" kickoff silently aged past the 3h
    # window and this test went red on wall-clock time alone (it failed
    # on pristine main at 19:45 UTC, hours after it passed CI).
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW if tz is None else NOW.astimezone(tz)
    monkeypatch.setattr(gs, "datetime", _FixedDatetime)
    recent = int((NOW - timedelta(hours=1)).timestamp())
    games = [
        {"gameID": "20261231_KC@DEN", "home": "DEN", "away": "KC",
         "gameStatusCode": "1", "gameStatus": "In Progress",
         "gameTime_epoch": recent, "gameDate": "20261231"},
    ]
    monkeypatch.setattr(gs, "get_nfl_games_for_week",
                        lambda week, season, **kw: games)
    statuses = gs.build_status_for_week(
        2026, 17, {"p_kc": {"team": "KC"}, "p_den": {"team": "DEN"}}, {})
    assert set(statuses.values()) == {"in_progress"}


def _team(rid, name, pid):
    return {"name": name, "roster_id": str(rid), "avatar": "",
            "starters": [{"pid": pid, "pts": None}],
            "record": "10-4", "rank": 3}


def _payload(status_by_pid):
    matchups = [{"matchup_id": 1,
                 "left": _team(1, "Nunky Figgas", "p_buf"),
                 "right": _team(2, "reg season warriors", "p_kc")}]
    proj = {"p_buf": 120.0, "p_kc": 110.0}
    return build_league_scores_list(
        matchups, viewer_rid="2", status_by_pid=status_by_pid,
        proj_map=proj, league_id="L1", season=2026, week=16)


def test_league_scores_all_final_week_is_final_not_live():
    out = _payload({"p_buf": "final", "p_kc": "final"})
    assert out[0]["status"] == "final"


def test_league_scores_live_week_stays_live():
    out = _payload({"p_buf": "in_progress", "p_kc": "final"})
    assert out[0]["status"] == "in"


def test_league_scores_future_week_is_pre():
    out = _payload({"p_buf": "not_started", "p_kc": "not_started"})
    assert out[0]["status"] == "pre"


# ── Header badge source: displayed week, not current week ──────────────────

def test_hub_live_bake_uses_displayed_week():
    src = (_ROOT / "dashboard_services" / "pages" / "weekly_hub_page.py").read_text(
        encoding="utf-8")
    bake = src[src.index("games_today = "):src.index("games_today_js =")]
    assert "_games_scheduled_today(season, default_week)" in bake
    assert "current_week" not in bake
    assert "STATUS_IN_PROGRESS" in bake


def test_weekly_week_payload_carries_week_live():
    src = (_ROOT / "app.py").read_text(encoding="utf-8")
    assert '"week_live": _api_week_live' in src
    assert "_games_scheduled_today(season, week)" in src


def test_hub_client_restamps_live_on_week_change():
    src = (_ROOT / "dashboard_services" / "pages" / "weekly_hub_page.py").read_text(
        encoding="utf-8")
    assert "__hubSetDisplayedLive" in src
    assert "data.week_live" in src
