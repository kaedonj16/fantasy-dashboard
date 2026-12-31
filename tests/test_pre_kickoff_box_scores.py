"""Week 1 preview must not paint last season's box scores before kickoff.

The 2026 draft-week hub showed Jayden Daniels as 233 yds / 1 td / 11 car /
68 yds — his 2025 Week 1 line — because:

1. Footballguys still publishes last year's Wk 1 under the new season, and
2. Sleeper stores Washington as WAS while feed schedules use WSH, so
   build_status_by_pid marked Commanders as FINAL and the old
   "hide stats if not_started" gate never fired.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

# utils.utils pulls requests + bs4 + dashboard_services.api (Flask). Gate the
# file so the slim lint job skips instead of erroring at collection.
pytest.importorskip("requests")
pytest.importorskip("bs4")
pytest.importorskip("flask")

from utils.utils import (
    STATUS_NOT_STARTED,
    build_games_by_team,
    build_status_by_pid,
    game_has_started,
    lookup_team_map,
    team_abbr_keys,
)


def _scheduled_wsh_game(**extra):
    # Default kickoff a week out from *now* so the game normalizes to "pre"
    # regardless of the wall clock when the suite runs. A fixed past date (the
    # old 2026-09-13 / epoch) flipped to "in" once real time crossed kickoff,
    # because normalize_game_status_from_scoreboard lets the epoch window win over
    # the scheduled code. Tests that need a live/final game override
    # gameStatusCode; date-logic tests override gameTime_epoch or pass `now`.
    future = datetime.now(timezone.utc) + timedelta(days=7)
    game = {
        "home": "NYG",
        "away": "WSH",
        "gameDate": future.strftime("%Y%m%d"),
        "gameTime": "1:00p",
        "gameStatus": "Scheduled",
        "gameStatusCode": "0",
        "gameTime_epoch": str(future.timestamp()),
    }
    game.update(extra)
    return game


def test_team_abbr_keys_was_wsh_and_jac():
    assert team_abbr_keys("WAS") == ("WAS", "WSH")
    assert team_abbr_keys("wsh") == ("WSH", "WAS")
    assert team_abbr_keys("JAC") == ("JAC", "JAX")
    assert team_abbr_keys("LAC") == ("LAC",)
    assert team_abbr_keys("") == ()


def test_lookup_team_map_resolves_alias():
    assert lookup_team_map({"WSH": {"ok": 1}}, "WAS") == {"ok": 1}
    assert lookup_team_map({"WAS": {"ok": 1}}, "WSH") == {"ok": 1}
    assert lookup_team_map({"LAC": {"ok": 1}}, "LAC") == {"ok": 1}
    assert lookup_team_map({"LAC": {"ok": 1}}, "WAS") is None
    assert lookup_team_map({}, "WAS") is None


def test_game_has_started_respects_scheduled_code_over_stale_epoch():
    # Status says scheduled; a year-old epoch must not count as "already played".
    stale = _scheduled_wsh_game(gameTime_epoch="1726189200.0")  # 2025-09-13
    assert game_has_started(stale) is False
    assert game_has_started(_scheduled_wsh_game()) is False
    assert game_has_started(None) is False
    assert game_has_started({"gameStatusCode": "1"}) is True
    assert game_has_started({"gameStatusCode": "2"}) is True


def test_game_has_started_past_game_date_despite_scheduled_code():
    """TNF finished yesterday but the scoreboard still says Scheduled / code 0."""
    now = datetime(2026, 9, 10, 16, 0, tzinfo=timezone.utc)
    finished = {
        "home": "SEA",
        "away": "NE",
        "gameDate": "20260909",
        "gameTime": "8:20p",
        "gameStatus": "Scheduled",
        "gameStatusCode": "0",
        "gameTime_epoch": "1788999600.0",
    }
    assert game_has_started(finished, now=now) is True
    # Still scheduled later this week — code 0 must win over a stale epoch.
    upcoming = _scheduled_wsh_game(gameTime_epoch="1726189200.0")
    assert game_has_started(upcoming, now=now) is False


def test_normalize_fallback_when_code_missing():
    now = datetime(2026, 9, 3, 12, 0, tzinfo=timezone.utc)
    future = {"gameTime_epoch": str(now.timestamp() + 7 * 86400)}
    past = {"gameTime_epoch": str(now.timestamp() - 7 * 86400)}
    assert game_has_started(future, now=now) is False
    assert game_has_started(past, now=now) is True


def test_build_games_by_team_indexes_was_and_wsh():
    by_team = build_games_by_team([_scheduled_wsh_game()])
    assert "WSH" in by_team and "WAS" in by_team
    assert by_team["WAS"]["status"] == "pre"
    assert by_team["WSH"]["game"]["away"] == "WSH"


def test_build_status_by_pid_was_player_on_wsh_schedule():
    games = build_games_by_team([_scheduled_wsh_game()])
    statuses = build_status_by_pid(
        {"11566": {"team": "WAS", "name": "Jayden Daniels"}},
        games,
        {"WAS": {"byeWeek": 9}},
        current_week=1,
    )
    assert statuses["11566"] == STATUS_NOT_STARTED


def test_build_status_looks_up_alias_when_map_not_preindexed():
    # Raw map keyed only as the feed sent it (WSH), no build_games_by_team.
    games = {"WSH": {"status": "pre", "game": _scheduled_wsh_game()}}
    statuses = build_status_by_pid(
        {"11566": {"team": "WAS"}},
        games,
        {},
        current_week=1,
    )
    assert statuses["11566"] == STATUS_NOT_STARTED


def _matchups():
    pytest.importorskip("flask")
    pytest.importorskip("requests")
    from dashboard_services import matchups as mmod
    return mmod


@pytest.fixture(autouse=True)
def _offline_sleeper_skill_gap_fill(monkeypatch):
    """Keep the board's Sleeper skill gap-fill offline.

    These tests stub load_week_stats (the league snapshot) to stage
    stale-leftover scenarios, but render_matchup_slide also gap-fills QB/RB/WR/TE
    lines from the on-disk Sleeper per-player file via load_sleeper_week_stats.
    A real file left on disk by an earlier test's runtime backfill would leak
    real lines into these scenarios (pre-kickoff, no such file could exist).
    """
    mmod = _matchups()
    monkeypatch.setattr(mmod, "load_sleeper_week_stats", lambda *_a, **_k: {})


DANIELS_STATS = {
    "WAS": {
        "QB": {
            "jayden daniels": {
                "pass_yds": 233,
                "pass_td": 1,
                "int": 0,
                "rush_att": 11,
                "rush_yds": 68,
                "rush_td": 0,
            }
        }
    }
}


def _daniels_matchup():
    return {
        "left": {
            "name": "JiggyJay30", "roster_id": "1", "record": "0-0",
            "username": "a", "avatar": "", "pts_total": 0.0,
            "starters": [{
                "pid": "4984", "name": "Justin Herbert", "pos": "QB",
                "nfl": "LAC", "pts": 0.0,
            }],
        },
        "right": {
            "name": "JJettas 2 Holiday", "roster_id": "2", "record": "0-0",
            "username": "b", "avatar": "", "pts_total": 0.0,
            "starters": [{
                "pid": "11566", "name": "Jayden Daniels", "pos": "QB",
                "nfl": "WAS", "pts": 0.0,
            }],
        },
    }


def test_matchup_hides_stale_was_box_score_before_kickoff(monkeypatch):
    mmod = _matchups()
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: DANIELS_STATS)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: False)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup(), w=1, proj_week=1,
        # Reproduce the production bug: WAS miss-keyed as FINAL.
        status_by_pid={"11566": mmod.STATUS_FINAL, "4984": mmod.STATUS_NOT_STARTED},
        projections={},
        players={},
        teams={},
        team_game_lookup={"WSH": _scheduled_wsh_game(), "LAC": {
            "home": "LAC", "away": "ARI",
            # Future date, same clock-proofing as _scheduled_wsh_game:
            # a fixed past date reads "post" under the stale-scheduled
            # expiry (a >1-day-old Scheduled row is a played game), so
            # this pre-kickoff fixture must not carry one.
            "gameDate": (datetime.now(timezone.utc) + timedelta(days=7)).strftime("%Y%m%d"),
            "gameTime": "4:25p", "gameStatusCode": "0",
        }},
    )
    assert "233" not in html
    assert "yds" not in html
    assert "Jayden Daniels" in html
    assert "m-cell-stats" not in html


def test_matchup_shows_box_score_once_game_is_live(monkeypatch):
    mmod = _matchups()
    live = _scheduled_wsh_game(gameStatusCode="1", gameStatus="In Progress")
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: DANIELS_STATS)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup(), w=1, proj_week=1,
        status_by_pid={"11566": mmod.STATUS_IN_PROGRESS},
        projections={},
        players={},
        teams={},
        team_game_lookup={"WSH": live},
    )
    assert "233 yds" in html
    assert "233 yds, 1 TD" in html
    assert "11 car, 68 yds" in html
    # int 0 / rush td 0 are dropped, not shown as "0 INT" / "0 TD".
    assert "0 INT" not in html and "0 TD" not in html
    assert "m-cell-stats" in html


def test_matchup_hides_footballguys_leftovers_when_tank_code_still_zero(monkeypatch):
    """Past gameDate + Final game line must not paint last year's FG box score."""
    mmod = _matchups()
    finished = {
        "home": "NYG",
        "away": "WSH",
        "gameDate": "20260909",
        "gameTime": "8:20p",
        "gameStatus": "Scheduled",
        "gameStatusCode": "0",
        "gameTime_epoch": "1788999600.0",
        "gameID": "20260909_WSH@NYG",
    }
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: DANIELS_STATS)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup(), w=1, proj_week=1,
        status_by_pid={"11566": mmod.STATUS_FINAL},
        projections={},
        players={},
        teams={},
        team_game_lookup={"WSH": finished, "WAS": finished},
    )
    assert "Final" in html
    assert "233 yds" not in html
    assert "Stats unavailable" in html


def test_matchup_rescues_completed_line_when_points_match_despite_lagging_code(monkeypatch):
    """A truly completed game (calendar-past) whose schedule cache still
    reports code 0 must not hide a real, current-week line -- only genuine
    leftovers (implied points far from Sleeper's live/final total) get hidden."""
    mmod = _matchups()
    finished = {
        "home": "NYG",
        "away": "WSH",
        "gameDate": "20260909",
        "gameTime": "8:20p",
        "gameStatus": "Scheduled",
        "gameStatusCode": "0",
        "gameTime_epoch": "1788999600.0",
        "gameID": "20260909_WSH@NYG",
    }
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: DANIELS_STATS)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup_pts(20.1), w=1, proj_week=1,
        # Herbert has no stats fixture at all -- leave him not_started so his
        # (unrelated, legitimate) "Stats unavailable" doesn't muddy this test.
        status_by_pid={"11566": mmod.STATUS_FINAL, "4984": mmod.STATUS_NOT_STARTED},
        projections={},
        players={},
        teams={},
        team_game_lookup={"WSH": finished, "WAS": finished},
        scoring_settings=_PPR_SCORING,
    )
    assert "233 yds" in html
    assert "m-cell-stats" in html
    assert "m-cell-stats--unavailable" not in html


def test_matchup_shows_tank_overlaid_box_score_when_code_still_zero(monkeypatch):
    """Tank-backed lines (_src) are trusted even if schedule code lags at 0."""
    mmod = _matchups()
    finished = {
        "home": "NYG",
        "away": "WSH",
        "gameDate": "20260909",
        "gameTime": "8:20p",
        "gameStatus": "Scheduled",
        "gameStatusCode": "0",
        "gameTime_epoch": "1788999600.0",
        "gameID": "20260909_WSH@NYG",
    }
    tank_stats = {
        "WAS": {
            "QB": {
                "jayden daniels": {
                    "pass_yds": 188,
                    "pass_td": 2,
                    "int": 0,
                    "rush_att": 6,
                    "rush_yds": 22,
                    "rush_td": 0,
                    "_src": "tank",
                }
            }
        }
    }
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: tank_stats)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup(), w=1, proj_week=1,
        status_by_pid={"11566": mmod.STATUS_FINAL},
        projections={},
        players={},
        teams={},
        team_game_lookup={"WSH": finished, "WAS": finished},
    )
    assert "188 yds" in html
    assert "188 yds, 2 TD" in html
    assert "m-cell-stats" in html
    assert "233 yds" not in html


_PPR_SCORING = {
    "rec": 1.0, "pass_yd": 0.04, "pass_td": 4.0, "pass_int": -2.0,
    "rush_yd": 0.1, "rush_td": 6.0, "rec_yd": 0.1, "rec_td": 6.0,
    "fum_lost": -2.0,
}


def _daniels_matchup_pts(daniels_pts):
    m = _daniels_matchup()
    m["right"]["starters"][0]["pts"] = daniels_pts
    return m


def test_matchup_hides_stale_line_when_points_contradict_it(monkeypatch):
    """Footballguys leftovers can survive into a live game with no _src=tank tag.
    The 233/1/11/68 line scores ~20 PPR, so 0.0 live points means it is stale --
    hide it instead of showing stats that don't match the (correct) points."""
    mmod = _matchups()
    live = _scheduled_wsh_game(gameStatusCode="1", gameStatus="In Progress")
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: DANIELS_STATS)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup_pts(0.0), w=1, proj_week=1,
        status_by_pid={"11566": mmod.STATUS_IN_PROGRESS},
        projections={}, players={}, teams={},
        team_game_lookup={"WSH": live},
        scoring_settings=_PPR_SCORING,
    )
    assert "233" not in html
    # Live game with hidden stale line: no "Stats unavailable" (that's for
    # final games only); the row just shows no stat line yet.
    assert "Stats unavailable" not in html
    assert "Jayden Daniels" in html


def test_matchup_keeps_line_that_matches_points(monkeypatch):
    """A live line consistent with the points shown stays visible."""
    mmod = _matchups()
    live = _scheduled_wsh_game(gameStatusCode="1", gameStatus="In Progress")
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: DANIELS_STATS)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    # 233*0.04 + 1*4 + 68*0.1 = 20.12, so points that agree keep the line.
    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup_pts(20.1), w=1, proj_week=1,
        status_by_pid={"11566": mmod.STATUS_IN_PROGRESS},
        projections={}, players={}, teams={},
        team_game_lookup={"WSH": live},
        scoring_settings=_PPR_SCORING,
    )
    assert "233 yds" in html
    assert "m-cell-stats" in html


def test_matchup_trusts_tank_line_even_when_points_lag(monkeypatch):
    """Tank-overlaid lines are the current game by construction, so the stale
    guard leaves them alone even if Sleeper points have not caught up yet."""
    mmod = _matchups()
    live = _scheduled_wsh_game(gameStatusCode="1", gameStatus="In Progress")
    tank_stats = {
        "WAS": {"QB": {"jayden daniels": {
            "pass_yds": 233, "pass_td": 1, "int": 0,
            "rush_att": 11, "rush_yds": 68, "rush_td": 0, "_src": "tank",
        }}}
    }
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: tank_stats)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup_pts(0.0), w=1, proj_week=1,
        status_by_pid={"11566": mmod.STATUS_IN_PROGRESS},
        projections={}, players={}, teams={},
        team_game_lookup={"WSH": live},
        scoring_settings=_PPR_SCORING,
    )
    assert "233 yds" in html
    assert "m-cell-stats" in html


def _def_matchup():
    return {
        "left": {
            "name": "JiggyJay30", "roster_id": "1", "record": "0-0",
            "username": "a", "avatar": "", "pts_total": 0.0,
            "starters": [{
                "pid": "4984", "name": "Justin Herbert", "pos": "QB",
                "nfl": "LAC", "pts": 0.0,
            }],
        },
        "right": {
            "name": "JJettas 2 Holiday", "roster_id": "2", "record": "0-0",
            "username": "b", "avatar": "", "pts_total": 0.0,
            "starters": [{
                "pid": None, "name": "49ers", "pos": "DEF",
                "nfl": "SF", "pts": 12.0,
            }],
        },
    }


def test_matchup_shows_def_box_score_instead_of_unavailable(monkeypatch):
    """DEF/DST lines never resolve a per-player raw_stat_entry (that lookup
    always returns None for team defenses), so the FINAL "Stats unavailable"
    guard must not clobber a real, already-formatted DST line."""
    mmod = _matchups()
    finished = {
        "home": "SF", "away": "SEA",
        "gameDate": "20260909", "gameTime": "8:20p",
        "gameStatus": "Final", "gameStatusCode": "2",
        "gameTime_epoch": "1788999600.0",
        "gameID": "20260909_SF@SEA",
    }
    def_stats = {
        "SF": {
            "IDP": {
                "team defense": {
                    "sack": 3, "int": 1, "fum_rec": 1, "def_td": 0,
                    "pts_allow": 17,
                }
            }
        }
    }
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: def_stats)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    html = mmod.render_matchup_slide(
        "2026", _def_matchup(), w=1, proj_week=1,
        # Herbert has no stats fixture at all -- leave him not_started so his
        # (unrelated, legitimate) "Stats unavailable" doesn't muddy this test.
        status_by_pid={"4984": mmod.STATUS_NOT_STARTED},
        projections={},
        players={},
        teams={},
        team_game_lookup={"SF": finished},
    )
    assert "17 PA" in html
    assert "3 Sacks" in html
    assert "Stats unavailable" not in html
    assert "m-cell-stats--unavailable" not in html


def test_matchup_trusts_past_week_line_despite_lagging_code(monkeypatch):
    """A strictly-past week (w < proj_week) is finalized: its own week snapshot
    is authoritative, so a real box-score line shows even when the schedule
    cache still lags at code 0 and there is no live-points 'rescue' available."""
    mmod = _matchups()
    finished = {
        "home": "NYG",
        "away": "WSH",
        "gameDate": "20260909",
        "gameTime": "8:20p",
        "gameStatus": "Scheduled",
        "gameStatusCode": "0",
        "gameTime_epoch": "1788999600.0",
        "gameID": "20260909_WSH@NYG",
    }
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: DANIELS_STATS)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)
    # w < proj_week arms the past-week Sleeper backfill; keep it offline --
    # the file must not be downloaded (or left on disk for later tests).
    monkeypatch.setattr(
        "data_building.external_data.sleeper_bulk_stats.fetch_week_stats",
        lambda *_a, **_k: {},
    )

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup(), w=1, proj_week=3,
        # No scoring_settings: the current-week rescue can't fire, so this proves
        # the past-week path itself trusts the line.
        status_by_pid={"11566": mmod.STATUS_FINAL, "4984": mmod.STATUS_NOT_STARTED},
        projections={},
        players={},
        teams={},
        team_game_lookup={"WSH": finished, "WAS": finished},
    )
    assert "233 yds" in html
    assert "m-cell-stats" in html
    assert "m-cell-stats--unavailable" not in html


def test_matchup_overlays_missing_k_and_def_for_completed_week(monkeypatch):
    """Legacy weekly snapshots cached only QB/RB/WR/TE, so kickers and defenses
    rendered as 'Stats unavailable'. When those buckets are missing the slide
    lazily overlays K/IDP/DEF from the week's Sleeper snapshot and renders them."""
    mmod = _matchups()
    finished_bal = {
        "home": "BAL", "away": "BUF",
        "gameDate": "20260909", "gameTime": "8:20p",
        "gameStatus": "Final", "gameStatusCode": "2",
        "gameTime_epoch": "1788999600.0", "gameID": "20260909_BUF@BAL",
    }
    finished_kc = {
        "home": "KC", "away": "LAC",
        "gameDate": "20260909", "gameTime": "8:20p",
        "gameStatus": "Final", "gameStatusCode": "2",
        "gameTime_epoch": "1788999600.0", "gameID": "20260909_LAC@KC",
    }
    # Snapshot with only offensive buckets -- the pre-fix on-disk shape.
    base_stats = {"KC": {"QB": {"patrick mahomes": {"pass_yds": 250, "pass_td": 2, "int": 0}}}}

    def fake_overlay(*, league_week_stats, season, week, teams_index):
        league_week_stats.setdefault("KC", {}).setdefault("K", {})["harrison butker"] = {
            "fgm": 3, "fga": 3, "xpm": 2, "xpa": 2, "pos": "PK",
        }
        league_week_stats.setdefault("BAL", {}).setdefault("IDP", {})["team defense"] = {
            "sack": 3, "int": 1, "fum_rec": 1, "def_td": 0, "pts_allow": 17, "pos": "LB",
        }

    monkeypatch.setattr(mmod, "load_teams_index", lambda: {"KC": {}, "BAL": {}})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: dict(base_stats))
    monkeypatch.setattr(mmod, "overlay_idp_and_k_stats_from_sleeper", fake_overlay)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)

    m = {
        "left": {
            "name": "A", "roster_id": "1", "record": "0-0",
            "username": "a", "avatar": "", "pts_total": 0.0,
            "starters": [{"pid": None, "name": "Ravens", "pos": "DEF", "nfl": "BAL", "pts": 10.0}],
        },
        "right": {
            "name": "B", "roster_id": "2", "record": "0-0",
            "username": "b", "avatar": "", "pts_total": 0.0,
            "starters": [{"pid": "3068", "name": "Harrison Butker", "pos": "K", "nfl": "KC", "pts": 11.0}],
        },
    }

    html = mmod.render_matchup_slide(
        "2025", m, w=1, proj_week=3,
        status_by_pid={"3068": mmod.STATUS_FINAL},
        projections={},
        players={},
        teams={},
        team_game_lookup={"BAL": finished_bal, "KC": finished_kc},
    )
    assert "Stats unavailable" not in html
    assert "3/3 fg" in html
    assert "3 Sacks" in html


def test_matchup_fills_skill_gap_from_sleeper_feed(monkeypatch):
    """A skill starter missing from the Footballguys scrape still gets a box
    score from the Sleeper per-player feed, keyed by their pid -- the same
    source the player-modal game log reads."""
    mmod = _matchups()
    finished = {
        "home": "NYG", "away": "WSH",
        "gameDate": "20260909", "gameTime": "8:20p",
        "gameStatus": "Final", "gameStatusCode": "2",
        "gameTime_epoch": "1788999600.0", "gameID": "20260909_WSH@NYG",
    }
    # Footballguys scrape has nothing for WAS -> the old path showed nothing.
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)
    # Sleeper feed, keyed by Sleeper pid, has the real line (note Sleeper keys).
    monkeypatch.setattr(
        mmod, "load_sleeper_week_stats",
        lambda *_a, **_k: {"11566": {
            "pass_yd": 233, "pass_td": 1, "pass_int": 0,
            "rush_att": 11, "rush_yd": 68, "rush_td": 0,
        }},
    )

    html = mmod.render_matchup_slide(
        "2026", _daniels_matchup(), w=1, proj_week=1,
        status_by_pid={"11566": mmod.STATUS_FINAL, "4984": mmod.STATUS_NOT_STARTED},
        projections={},
        players={},
        teams={},
        team_game_lookup={"WSH": finished, "WAS": finished},
    )
    assert "233 yds" in html
    assert "11 car, 68 yds" in html
    assert "0 INT" not in html
    assert "Stats unavailable" not in html


# Sleeper's team-defense line for MIN @ NE (Final, W 10-9): the feed keys
# defenses by team abbreviation and uses these keys directly.
MIN_DEF_SLEEPER_ROW = {
    "sack": 5, "int": 1, "fum_rec": 1, "def_td": 0, "ff": 0,
    "pts_allow": 9, "yds_allow": 261,
}


def test_sleeper_gap_fill_builds_def_line(monkeypatch):
    """The Sleeper gap-fill must produce a DEF line: the formatter's DEF
    branch sums the IDP "team defense" slot, so handing it a synthetic
    per-player DEF bucket always read back as no stats and the fill was
    dead code for defenses."""
    mmod = _matchups()
    monkeypatch.setattr(
        mmod, "load_sleeper_week_stats",
        lambda *_a, **_k: {"MIN": dict(MIN_DEF_SLEEPER_ROW)},
    )
    line = mmod._sleeper_skill_stat_line(
        "2026", 14, "MIN", "DEF", "Minnesota Vikings", "MIN",
    )
    assert line is not None
    assert "9 PA" in line
    assert "5 Sacks" in line
    assert "1 INT" in line


def test_sleeper_gap_fill_def_falls_back_to_team_code_key(monkeypatch):
    """Non-Sleeper platforms carry a numeric DEF pid; the Sleeper payload
    still keys the defense by team abbreviation, so the fill must look
    there when the pid lookup misses."""
    mmod = _matchups()
    monkeypatch.setattr(
        mmod, "load_sleeper_week_stats",
        lambda *_a, **_k: {"MIN": dict(MIN_DEF_SLEEPER_ROW)},
    )
    line = mmod._sleeper_skill_stat_line(
        "2026", 14, "999999", "DEF", "Minnesota Vikings", "MIN",
    )
    assert line is not None
    assert "9 PA" in line


def test_sleeper_gap_fill_def_points_allowed_only_line(monkeypatch):
    """A pa-only defense line is real: points allowed shows even when no
    sack/turnover tally backs it up."""
    mmod = _matchups()
    monkeypatch.setattr(
        mmod, "load_sleeper_week_stats",
        lambda *_a, **_k: {"MIN": {"pts_allow": 9}},
    )
    line = mmod._sleeper_skill_stat_line(
        "2026", 14, "MIN", "DEF", "Minnesota Vikings", "MIN",
    )
    assert line == "9 PA"


def test_matchup_fills_def_gap_from_sleeper_feed(monkeypatch):
    """Kaedon's screenshot (2026-12-13): the Vikings D/ST showed 13.0 pts
    and FINAL W 10-9 @ NE but "Stats unavailable" -- the league snapshot
    had no MIN line and the Sleeper gap-fill could not build a DEF line.
    The slide must render the feed's line instead of the marker."""
    mmod = _matchups()
    finished = {
        "home": "NE", "away": "MIN",
        "gameDate": "20261206", "gameTime": "1:00p",
        "gameStatus": "Final", "gameStatusCode": "2",
        "gameTime_epoch": "1796595600.0", "gameID": "20261206_MIN@NE",
    }
    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_a, **_k: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda *_a, **_k: {})
    monkeypatch.setattr(mmod, "_allow_live_game_indicators", lambda *_a, **_k: True)
    monkeypatch.setattr(mmod, "get_nfl_scores_for_date", lambda *_a, **_k: None)
    monkeypatch.setattr(
        mmod, "load_sleeper_week_stats",
        lambda *_a, **_k: {"MIN": dict(MIN_DEF_SLEEPER_ROW)},
    )

    m = {
        "left": {
            "name": "A", "roster_id": "1", "record": "0-0",
            "username": "a", "avatar": "", "pts_total": 0.0,
            "starters": [{
                "pid": "4984", "name": "Justin Herbert", "pos": "QB",
                "nfl": "LAC", "pts": 0.0,
            }],
        },
        "right": {
            "name": "B", "roster_id": "2", "record": "0-0",
            "username": "b", "avatar": "", "pts_total": 13.0,
            "starters": [{
                "pid": "MIN", "name": "Minnesota Vikings", "pos": "DEF",
                "nfl": "MIN", "pts": 13.0,
            }],
        },
    }

    html = mmod.render_matchup_slide(
        "2026", m, w=14, proj_week=14,
        status_by_pid={
            "MIN": mmod.STATUS_FINAL,
            "4984": mmod.STATUS_NOT_STARTED,
        },
        projections={},
        players={},
        teams={},
        team_game_lookup={"MIN": finished, "NE": finished},
    )
    assert "9 PA" in html
    assert "5 Sacks" in html
    assert "261 YA" in html
    assert "Stats unavailable" not in html
    assert "m-cell-stats--unavailable" not in html


def test_week_stats_builder_writes_empty_before_kickoff(monkeypatch, tmp_path):
    import utils.utils as umod

    out = tmp_path / "week_stats.json"
    monkeypatch.setattr(umod, "path_week_stats", lambda *_a, **_k: str(out))
    monkeypatch.setattr(umod, "load_week_schedule", lambda *_a, **_k: [_scheduled_wsh_game()])

    def _boom(*_a, **_k):
        raise AssertionError("Footballguys scrape must not run before kickoff")

    monkeypatch.setattr(umod, "fetch_team_game_logs_html", _boom)

    path = umod.build_and_save_week_stats_for_league({"WAS": {}}, 2026, 1, live_game_ids=None)
    assert str(path) == str(out)
    assert out.read_text(encoding="utf-8").strip() == "{}"


def test_week_stats_builder_skips_fg_scrape_for_calendar_past_code_zero(monkeypatch, tmp_path):
    """TNF finished yesterday with Tank still on code 0 must not scrape FG leftovers."""
    import utils.utils as umod

    out = tmp_path / "week_stats.json"
    finished = {
        "home": "SEA",
        "away": "NE",
        "gameDate": "20260909",
        "gameTime": "8:20p",
        "gameStatus": "Scheduled",
        "gameStatusCode": "0",
        "gameTime_epoch": "1788999600.0",
        "gameID": "20260909_NE@SEA",
    }
    monkeypatch.setattr(umod, "path_week_stats", lambda *_a, **_k: str(out))
    monkeypatch.setattr(umod, "load_week_schedule", lambda *_a, **_k: [finished])
    monkeypatch.setattr(umod, "load_week_stats", lambda *_a, **_k: {})
    monkeypatch.setattr(umod, "load_players_index", lambda: {})
    monkeypatch.setattr(
        umod, "overlay_idp_and_k_stats_from_sleeper", lambda **_k: None,
    )

    def _boom(*_a, **_k):
        raise AssertionError("Footballguys scrape must not run on code-0 finals alone")

    monkeypatch.setattr(umod, "fetch_team_game_logs_html", _boom)
    monkeypatch.setattr(umod, "fetch_espn_boxscore", lambda *_a, **_k: {})

    path = umod.build_and_save_week_stats_for_league({"NE": {}, "SEA": {}}, 2026, 1)
    assert str(path) == str(out)
    body = out.read_text(encoding="utf-8").strip()
    assert body == "{}" or body == ""


def test_week_stats_builder_skips_when_schedule_missing(monkeypatch, tmp_path):
    import utils.utils as umod

    out = tmp_path / "week_stats.json"
    out.write_text('{"keep": true}', encoding="utf-8")
    monkeypatch.setattr(umod, "path_week_stats", lambda *_a, **_k: str(out))
    monkeypatch.setattr(umod, "load_week_schedule", lambda *_a, **_k: [])

    def _boom(*_a, **_k):
        raise AssertionError("must not scrape when schedule is missing")

    monkeypatch.setattr(umod, "fetch_team_game_logs_html", _boom)

    umod.build_and_save_week_stats_for_league({"WAS": {}}, 2026, 1)
    assert out.read_text(encoding="utf-8") == '{"keep": true}'
