"""Unit tests for utils.player_team_schedule helpers.

Kept free of ``utils.utils`` / ``requests`` so the slim "Python lint & syntax"
CI job can run them. Schedule loading is injected via ``load_week_fn``.
"""
from __future__ import annotations

from utils.player_team_schedule import (
    _TEAM_SCHEDULE_CACHE,
    build_team_schedule,
    shape_boxscore_payload,
    boxscore_game_id,
)


def _week_games(season: int, week: int):
    """Minimal schedule fixture: KC @ LAC in week 1; empty other weeks → bye."""
    if week == 1:
        return [{
            "gameID": "2025_01_KC_LAC",
            "seasonType": "Regular Season",
            "away": "KC",
            "home": "LAC",
            "gameDate": "20250905",
            "gameWeek": "Week 1",
            "season": str(season),
        }]
    if week == 10:
        # Full slate without KC → bye for KC.
        return [{
            "gameID": f"{season}_10_BUF_MIA",
            "away": "BUF",
            "home": "MIA",
            "gameDate": f"{season}1109",
            "season": str(season),
        }]
    # Other weeks: KC home vs a rotating opponent so we get 17 games + bye.
    if week == 2:
        return [{
            "gameID": f"{season}_02_PHI_KC",
            "away": "PHI",
            "home": "KC",
            "gameDate": f"{season}0912",
            "season": str(season),
        }]
    # Enough non-empty weeks so bye-week insertion logic is exercised; leave
    # remaining weeks empty (no invented byes) except week 10 above.
    return []


def setup_function():
    _TEAM_SCHEDULE_CACHE.clear()


def test_boxscore_game_id_prefers_at_format():
    assert boxscore_game_id({
        "gameID": "20250905_KC@LAC",
        "gameDate": "20250905",
        "away": "KC",
        "home": "LAC",
    }) == "20250905_KC@LAC"


def test_boxscore_game_id_synthesizes_from_date():
    assert boxscore_game_id({
        "gameID": "2025_01_KC_LAC",
        "gameDate": "20250905",
        "away": "KC",
        "home": "LAC",
    }) == "20250905_KC@LAC"


def test_build_team_schedule_bye_and_order():
    rows = build_team_schedule(
        "KC", 2025, bye_week=10, enrich_scores=False, include_postseason=False,
        load_week_fn=_week_games,
    )
    assert rows[0]["week"] == 1
    assert rows[0]["opponent"] == "LAC"
    assert rows[0]["ha"] == "@"
    assert rows[0]["game_id"].endswith("KC@LAC")
    bye = next(r for r in rows if r.get("bye"))
    assert bye["week"] == 10
    assert bye["expandable"] is False
    weeks = [r["week"] for r in rows]
    assert weeks == sorted(weeks)
    assert any(r["week"] == 2 and r["opponent"] == "PHI" and r["ha"] == "vs" for r in rows)


def test_shape_boxscore_missing_vs_zero():
    box = {
        "home": "KC",
        "away": "BAL",
        "homePts": "10",
        "awayPts": "7",
        "gameStatusCode": "2",
        "playerStats": {
            "1": {
                "longName": "Only Pass",
                "teamAbv": "KC",
                "Passing": {
                    "passCompletions": "0",
                    "passAttempts": "0",
                    "passYds": "0",
                    "passTD": "0",
                    "int": "0",
                },
                # No Rushing block → rush cells unavailable (–), not 0.
            },
        },
    }
    payload = shape_boxscore_payload(
        box,
        game_id="20240101_BAL@KC",
        view_team="KC",
        players_index={"9": {"name": "Only Pass", "team": "KC", "pos": "QB", "tankId": "1"}},
    )
    qb = payload["teams"]["KC"]["groups"][0]["players"][0]
    assert qb["cells"]["pass_yds"] == 0
    assert qb["cells"]["cmp_att"] == "0/0"
    assert qb["cells"]["rush_yds"] is None


def test_shape_boxscore_kicker_and_defense_groups():
    """K and DEF groups shape from the parser's real block shapes
    (summary_to_legacy emits fgMade/fgAttempts/xpMade/xpAttempts/fgLong and
    a Defense block keyed totalTackles/sacks/defensiveInterceptions/...).
    The kicker's FG/XP cells must carry attempts, not a faked 0.

    DEF is ONE team-unit row (Kaedon 2026-12-31): the individual defenders
    are summed at shaping, so two defenders with 2 and 1 sacks, 1 INT and
    1 FF between them render as a single "DET Defense" row with 3 Sacks,
    1 INT, 1 FF. PA is the opponent's score and YA the opponent's total
    yards from the same payload's teamStats."""
    box = {
        "home": "GB",
        "away": "DET",
        "homePts": "17",
        "awayPts": "24",
        "gameStatusCode": "2",
        "teamStats": {
            "GB": {"totalYards": {"display": "328", "value": 328}},
            "DET": {"totalYards": {"display": "498", "value": 498}},
        },
        "playerStats": {
            "10": {
                "longName": "Jake Bates",
                "teamAbv": "DET",
                "pos": "PK",
                "Kicking": {"fgMade": 2, "fgAttempts": 3,
                            "xpMade": 4, "xpAttempts": 4, "fgLong": 52},
            },
            "11": {
                "longName": "Aidan Hutchinson",
                "teamAbv": "DET",
                "pos": "DE",
                "Defense": {"totalTackles": 7, "sacks": 2,
                            "defensiveInterceptions": 0, "passesDefended": 2,
                            "forcedFumbles": 1, "fumblesRecovered": 0,
                            "defTD": 0},
            },
            "12": {
                "longName": "Brian Branch",
                "teamAbv": "DET",
                "pos": "S",
                "Defense": {"totalTackles": 5, "sacks": 1,
                            "defensiveInterceptions": 1, "passesDefended": 1,
                            "forcedFumbles": 0, "fumblesRecovered": 1,
                            "defTD": 0},
            },
        },
    }
    payload = shape_boxscore_payload(
        box, game_id="20240905_DET@GB", view_team="DET", players_index={},
    )
    groups = payload["teams"]["DET"]["groups"]
    assert [g["pos"] for g in groups] == ["K", "DEF"]
    kicker = groups[0]["players"][0]
    assert kicker["name"] == "Jake Bates"
    assert kicker["cells"]["fg"] == "2/3"
    assert kicker["cells"]["xp"] == "4/4"
    assert kicker["cells"]["fg_long"] == 52
    def_rows = groups[1]["players"]
    assert len(def_rows) == 1, "DEF group must be exactly one team row per team"
    unit = def_rows[0]
    assert unit["name"] == "DET Defense"
    assert unit["cells"]["sacks"] == 3
    assert unit["cells"]["def_int"] == 1
    assert unit["cells"]["ff"] == 1
    assert unit["cells"]["fr"] == 1
    assert unit["cells"]["def_td"] == 0
    assert unit["cells"]["tackles"] == 12
    assert unit["cells"]["pd"] == 3
    assert unit["cells"]["pts_allow"] == 17
    assert unit["cells"]["yds_allow"] == 328
    assert [c["key"] for c in groups[1]["columns"]] == [
        "sacks", "def_int", "ff", "fr", "def_td",
        "pts_allow", "yds_allow", "tackles", "pd",
    ]


def test_shape_boxscore_defense_pa_ya_none_when_payload_lacks_them():
    """No teamStats and no scores in the payload: PA/YA stay None on the
    team defense row rather than becoming faked zeros, while the summed
    counting stats still render."""
    box = {
        "home": "GB",
        "away": "DET",
        "gameStatusCode": "2",
        "playerStats": {
            "11": {
                "longName": "Aidan Hutchinson",
                "teamAbv": "DET",
                "pos": "DE",
                "Defense": {"totalTackles": 7, "sacks": 2,
                            "defensiveInterceptions": 0, "passesDefended": 0,
                            "forcedFumbles": 0, "fumblesRecovered": 0,
                            "defTD": 0},
            },
        },
    }
    payload = shape_boxscore_payload(
        box, game_id="20240905_DET@GB", view_team="DET", players_index={},
    )
    groups = payload["teams"]["DET"]["groups"]
    assert [g["pos"] for g in groups] == ["DEF"]
    unit = groups[0]["players"][0]
    assert unit["name"] == "DET Defense"
    assert unit["cells"]["sacks"] == 2
    assert unit["cells"]["pts_allow"] is None
    assert unit["cells"]["yds_allow"] is None


def test_shape_boxscore_team_stats_rows_pass_through():
    """Parsed teamStats become ordered comparison rows: display strings kept
    verbatim, numerics derived per stat shape, missing stats absent."""
    box = {
        "home": "GB",
        "away": "ATL",
        "homePts": "14",
        "awayPts": "35",
        "gameStatusCode": "2",
        "playerStats": {
            "1": {
                "longName": "Only Pass",
                "teamAbv": "ATL",
                "Passing": {"passCompletions": "1", "passAttempts": "2",
                            "passYds": "10", "passTD": "0", "int": "0"},
            },
        },
        "teamStats": {
            "ATL": {
                "totalYards": {"display": "498", "value": 498},
                "thirdDownEff": {"display": "6-10", "value": 0.6},
                "possessionTime": {"display": "37:05", "value": 2225},
                "sacksYardsLost": {"display": "0-0", "value": 0},
                "punts": {"display": "2", "value": 2},
            },
            "GB": {
                "totalYards": {"display": "328", "value": 328},
                "thirdDownEff": {"display": "6-15", "value": 0.4},
                "possessionTime": {"display": "22:55", "value": 1375},
                "sacksYardsLost": {"display": "1-1", "value": 1},
                "punts": {"display": "5", "value": 5},
            },
        },
    }
    payload = shape_boxscore_payload(
        box,
        game_id="20250907_ATL@GB",
        view_team="ATL",
        players_index={"9": {"name": "Only Pass", "team": "ATL", "pos": "QB", "tankId": "1"}},
    )
    rows = payload["team_stats"]
    assert [r["key"] for r in rows] == [
        "totalYards", "thirdDownEff", "possessionTime", "sacksYardsLost", "punts",
    ]
    total = rows[0]
    assert total["label"] == "Total yards" and total["kind"] == "counting"
    assert (total["away"], total["home"]) == ("498", "328")
    assert (total["away_num"], total["home_num"]) == (498.0, 328.0)
    poss = rows[2]
    assert poss["label"] == "Time of possession"
    assert (poss["away_num"], poss["home_num"]) == (2225.0, 1375.0)
    sacks = rows[3]
    assert sacks["label"] == "Sacks allowed" and sacks["kind"] == "lower"
    assert (sacks["away"], sacks["home"]) == ("0-0", "1-1")
    # A stat neither side recorded produces no row, never a zero row.
    assert all(r["key"] != "rushingYards" for r in rows)


def test_enrich_from_scores_skips_matchup_mismatch():
    """Regression: a scoreboard that ignored its date parameter once pasted
    one week's final (LAC @ BUF) over every other week of BUF's schedule.
    Enrichment must never rewrite the matchup."""
    from utils.player_team_schedule import _enrich_from_scores
    game = {"home": "HOU", "away": "BUF", "gameDate": "20260913"}
    wrong_week = {"home": "BUF", "away": "LAC", "homePts": "24", "awayPts": "16",
                  "gameStatus": "Final", "gameStatusCode": "2"}
    score_by_date = {"20260913": {"BUF": wrong_week, "LAC": wrong_week}}
    out = _enrich_from_scores(dict(game), "BUF", score_by_date)
    assert out["home"] == "HOU" and out["away"] == "BUF"
    assert "homePts" not in out and "awayPts" not in out


def test_enrich_from_scores_merges_matching_matchup():
    """The guard above must not block legitimate same-matchup enrichment."""
    from utils.player_team_schedule import _enrich_from_scores
    game = {"home": "HOU", "away": "BUF", "gameDate": "20260913"}
    scored = {"home": "HOU", "away": "BUF", "homePts": "31", "awayPts": "36",
              "gameStatus": "Final", "gameStatusCode": "2"}
    score_by_date = {"20260913": {"BUF": scored}}
    out = _enrich_from_scores(dict(game), "BUF", score_by_date)
    assert (out["homePts"], out["awayPts"]) == ("31", "36")
    assert out["gameStatus"] == "Final"
