import threading
import time

import requests

from dashboard_services import nfl_game_data as nfl


def _event(state="in", completed=False):
    return {
        "id": "401000001", "date": "2026-09-11T00:20Z",
        "season": {"year": 2026, "type": 2}, "week": {"number": 1},
        "status": {"period": 4, "displayClock": "0:00", "type": {
            "state": state, "completed": completed, "shortDetail": "Final" if completed else "4th",
        }},
        "competitions": [{"competitors": [
            {"homeAway": "home", "score": "21", "team": {"abbreviation": "WSH"}},
            {"homeAway": "away", "score": "20", "team": {"abbreviation": "DAL"}},
        ]}],
    }


def test_nflverse_games_url_is_the_plain_csv_asset():
    # Upstream dropped games.csv.gz from the schedules release (the .gz
    # URL 404s); games.csv is the only schedules asset left. Downloading
    # the dead URL silently emptied _nflverse_games_rows, which flipped
    # team-offense data_mode to "projection" everywhere.
    assert nfl._NFLVERSE_GAMES_URL.endswith("/schedules/games.csv")


def test_nflverse_games_rows_downloads_plain_csv(monkeypatch, tmp_path):
    import gzip

    csv_text = (
        "game_id,season,week,home_team,away_team,home_score,away_score\n"
        "2025_01_KC_LAC,2025,1,KC,LAC,27,21\n"
    )

    class Resp:
        content = csv_text.encode()

        def raise_for_status(self):
            pass

    monkeypatch.setattr("utils.utils.CACHE_DIR", tmp_path)
    monkeypatch.setattr(nfl._session, "get", lambda *a, **k: Resp())
    rows = nfl._nflverse_games_rows()
    assert rows and rows[0]["home_team"] == "KC"
    assert rows[0]["home_score"] == "27"

    # A gzipped body (the old asset shape) still parses.
    class GzResp:
        content = gzip.compress(csv_text.encode())

        def raise_for_status(self):
            pass

    (tmp_path / "nflverse_games.csv").unlink()
    monkeypatch.setattr(nfl._session, "get", lambda *a, **k: GzResp())
    rows = nfl._nflverse_games_rows()
    assert rows and rows[0]["away_team"] == "LAC"


def test_scoreboard_contract_alias_status_and_identity():
    game = nfl.normalize_scoreboard({"events": [_event("post", True)]})[0]
    assert game["gameID"] == "20260911_DAL@WAS"
    assert game["espn_event_id"] == "401000001"
    assert game["normalized_status"] == "final"
    assert game["gameStatusCode"] == "2"
    assert game["source"] == "espn_nfl"
    assert game["availability"]["player_stats"] is False


def test_summary_parser_uses_labels_preserves_zero_negative_and_missing():
    summary = {"boxscore": {"players": [{
        "team": {"abbreviation": "JAC"}, "statistics": [
            {"name": "passing", "labels": ["C/ATT", "YDS", "TD", "INT"], "athletes": [{
                "athlete": {"id": "7", "displayName": "Test QB", "position": {"abbreviation": "QB"}},
                "stats": ["0/2", "-4", "0", "1"],
            }]},
            {"name": "rushing", "labels": ["CAR", "YDS"], "athletes": [{
                "athlete": {"id": "7", "displayName": "Test QB"}, "stats": ["2", "-1"],
            }]},
        ],
    }]}}
    result = nfl.summary_to_legacy(summary, {"home": "JAX", "away": "TEN"})
    row = result["playerStats"]["7"]
    assert row["Passing"] == {"passCompletions": 0.0, "passAttempts": 2.0,
                              "passYds": -4, "passTD": 0, "int": 1}
    assert row["Rushing"] == {"carries": 2, "rushYds": -1}
    assert "Receiving" not in row
    assert result["breakdown_complete"] is False


def test_event_cache_single_flight_and_stale_fallback(monkeypatch):
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear()
    calls = []
    def fetch():
        calls.append(1); time.sleep(.03); return {"ok": True}
    results = []
    threads = [threading.Thread(target=lambda: results.append(nfl._single_flight("x", fetch, 30))) for _ in range(5)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    assert len(calls) == 1
    assert all(value == ({"ok": True}, False) for value in results)
    nfl._cache.clear()
    value, stale = nfl._single_flight("x", lambda: (_ for _ in ()).throw(TimeoutError()), 0)
    assert value == {"ok": True} and stale is True


def test_paid_hostname_absent_from_production_reachable_files():
    from pathlib import Path
    hostname = "tank01-nfl-live-in-game-real-time-statistics-nfl.p.rapidapi.com"
    roots = [Path("app.py"), Path("startup.py"), Path("cron_daily.py"), Path("dashboard_services"),
             Path("utils"), Path("routes"), Path("scripts"), Path("data_building"), Path("render.yaml")]
    offenders = []
    for root in roots:
        files = [root] if root.is_file() else root.rglob("*")
        for path in files:
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".sh"}:
                if hostname in path.read_text(errors="ignore"):
                    offenders.append(str(path))
    assert offenders == []


def test_forbidden_enters_cooldown_without_retry_or_false_last_good(monkeypatch):
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    calls = []
    class Response:
        status_code = 403
        headers = {}
        def raise_for_status(self):
            error = __import__('requests').HTTPError('forbidden'); error.response = self; raise error
    monkeypatch.setattr(nfl._session, "get", lambda *a, **k: calls.append(1) or Response())
    # Isolate the ESPN-layer behavior under test from the nflverse fallback,
    # which has its own dedicated tests below.
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: [])
    first = nfl.scoreboard_for_date("20260922")
    second = nfl.scoreboard_for_date("20260922")
    assert len(calls) == 1
    assert first == second == {}
    assert first.availability == second.availability == "unavailable"
    assert first.stale is False


def test_empty_scoreboard_is_success_not_unavailable(monkeypatch):
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    monkeypatch.setattr(nfl, "_request_json", lambda *a, **k: {"events": []})
    result = nfl.scoreboard_for_date("20260923")
    assert result == {}
    assert result.availability == "available"
    assert result.stale is False


def test_last_good_is_exact_scope_aged_and_labeled(monkeypatch):
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    now = time.time()
    monkeypatch.setattr(nfl, "_request_json", lambda *a, **k: {"events": [_event("post", True)]})
    good = nfl.scoreboard_for_date("20260911")
    assert good.availability == "available"
    nfl._cache.clear()
    monkeypatch.setattr(nfl, "_request_json", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    stale = nfl.scoreboard_for_date("20260911")
    other = nfl.scoreboard_for_date("20260912")
    assert stale.availability == "stale" and stale.stale and stale.fetched_at
    assert other.availability == "unavailable" and not other.stale
    nfl._failures.clear(); nfl._last_good["scoreboard:dates=20260911"] = (now - nfl._LAST_GOOD_MAX_AGE - 1, {"events": [_event()]})
    expired = nfl.scoreboard_for_date("20260911")
    assert expired.availability == "unavailable"


def _nflverse_row(**overrides):
    row = {
        "game_id": "2026_02_CAR_ATL", "season": "2026", "game_type": "REG",
        "week": "2", "gameday": "2026-09-20", "away_team": "CAR",
        "away_score": "34", "home_team": "ATL", "home_score": "3", "espn": "401872900",
    }
    row.update(overrides)
    return row


def test_nflverse_fallback_normalizes_final_scores(monkeypatch):
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: [_nflverse_row()])
    games = nfl._nflverse_scoreboard_for_date("20260920")
    assert len(games) == 1
    game = games[0]
    assert game["gameID"] == "20260920_CAR@ATL"
    assert game["home"] == "ATL" and game["away"] == "CAR"
    assert game["homePts"] == "3" and game["awayPts"] == "34"
    assert game["gameStatusCode"] == "2"
    assert game["normalized_status"] == "final"
    assert game["source"] == "nflverse"
    assert game["availability"]["score"] is True


def test_nflverse_fallback_skips_unscored_and_other_dates(monkeypatch):
    rows = [
        _nflverse_row(),  # 2026-09-20 final
        _nflverse_row(game_id="2026_03_X_Y", gameday="2026-09-24",
                      away_team="NYG", away_score="", home_team="PHI", home_score=""),
        _nflverse_row(game_id="2026_02_A_B", gameday="2026-09-21",
                      away_team="DAL", away_score="21", home_team="WAS", home_score="20"),
    ]
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: rows)
    games = nfl._nflverse_scoreboard_for_date("20260920")
    assert [g["gameID"] for g in games] == ["20260920_CAR@ATL"]


def test_scoreboard_for_date_falls_back_to_nflverse_when_espn_unavailable(monkeypatch):
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    monkeypatch.setattr(nfl, "fetch_scoreboard", lambda **k: ({}, True))
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: [_nflverse_row()])
    result = nfl.scoreboard_for_date("20260920")
    assert result.availability == "available"
    assert result.source == "nflverse"
    assert result["20260920_CAR@ATL"]["awayPts"] == "34"


def test_scoreboard_for_date_stays_unavailable_when_no_fallback_games(monkeypatch):
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    monkeypatch.setattr(nfl, "fetch_scoreboard", lambda **k: ({}, True))
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: [])
    result = nfl.scoreboard_for_date("20260920")
    assert result == {}
    assert result.availability == "unavailable"
    assert result.source == "espn_nfl"


def test_summary_parser_maps_real_espn_keys_not_just_labels():
    """Regression: real ESPN payloads pair machine keys (passingYards) with
    display labels (YDS). The old code preferred keys whenever the arrays had
    equal length, so every offensive field missed the label-keyed map and the
    box score rendered dashes (only sacks survived)."""
    summary = {"boxscore": {"players": [{
        "team": {"abbreviation": "GB"}, "statistics": [
            {"name": "passing",
             "keys": ["completions/passingAttempts", "passingYards",
                      "yardsPerPassAttempt", "passingTouchdowns",
                      "interceptions", "longestPass"],
             "labels": ["C/ATT", "YDS", "AVG", "TD", "INT", "LNG"],
             "athletes": [{
                 "athlete": {"id": "123", "displayName": "Jordan Love",
                             "position": {"abbreviation": "QB"}},
                 "stats": ["28/53", "312", "5.9", "2", "1", "45"],
             }]},
            {"name": "receiving",
             "keys": ["receptions", "receivingTargets", "receivingYards",
                      "yardsPerReception", "longestReception",
                      "receivingTouchdowns"],
             "labels": ["REC", "TGTS", "YDS", "AVG", "TD", "LNG"],
             "athletes": [{
                 "athlete": {"id": "4701936", "displayName": "Matthew Golden",
                             "position": {"abbreviation": "WR"}},
                 "stats": ["5", "12", "100", "20.0", "45", "1"],
             }]},
            {"name": "defensive",
             "keys": ["totalTackles", "soloTackles", "sacks", "tacklesForLoss",
                      "passesDefended", "qbHits", "defensiveTouchdowns"],
             "labels": ["TOT", "SOLO", "SACKS", "TFL", "PD", "QB HITS", "TD"],
             "athletes": [{
                 "athlete": {"id": "999", "displayName": "Some Defender",
                             "position": {"abbreviation": "LB"}},
                 "stats": ["3", "2", "0", "1", "0", "0", "0"],
             }]},
        ],
    }]}}
    result = nfl.summary_to_legacy(summary, {})
    qb = result["playerStats"]["123"]
    assert qb["Passing"]["passCompletions"] == 28
    assert qb["Passing"]["passAttempts"] == 53
    assert qb["Passing"]["passYds"] == 312
    assert qb["Passing"]["passTD"] == 2
    assert qb["Passing"]["int"] == 1
    wr = result["playerStats"]["4701936"]
    assert wr["Receiving"] == {"receptions": 5, "targets": 12,
                              "recYds": 100, "recTD": 1}
    lb = result["playerStats"]["999"]
    assert lb["Defense"]["totalTackles"] == 3
    assert lb["Defense"]["sacks"] == 0
    assert "receiving.tgts" in result["field_availability"]


def test_summary_parser_maps_kicking_and_defensive_turnovers():
    """Real ESPN kicking keys pair made/attempted into one column, and the
    defensive category carries INT / FF / FR columns the box score's
    Defense section reads. Both must survive the parser."""
    summary = {"boxscore": {"players": [{
        "team": {"abbreviation": "DET"}, "statistics": [
            {"name": "kicking",
             "keys": ["fieldGoalsMade-fieldGoalsAttempted",
                      "extraPointsMade-extraPointsAttempted",
                      "totalKickingPoints", "longestFieldGoalMade"],
             "labels": ["FG", "XP", "PTS", "LNG"],
             "athletes": [{
                 "athlete": {"id": "55", "displayName": "Jake Bates",
                             "position": {"abbreviation": "PK"}},
                 "stats": ["2/3", "4/4", "10", "52"],
             }]},
            {"name": "defensive",
             "keys": ["totalTackles", "sacks", "interceptions",
                      "forcedFumbles", "fumblesRecovered"],
             "labels": ["TOT", "SACKS", "INT", "FF", "FR"],
             "athletes": [{
                 "athlete": {"id": "56", "displayName": "Aidan Hutchinson",
                             "position": {"abbreviation": "DE"}},
                 "stats": ["7", "1.5", "1", "1", "1"],
             }]},
        ],
    }]}}
    result = nfl.summary_to_legacy(summary, {})
    kicker = result["playerStats"]["55"]
    assert kicker["Kicking"] == {"fgMade": 2, "fgAttempts": 3,
                                  "xpMade": 4, "xpAttempts": 4, "fgLong": 52}
    defender = result["playerStats"]["56"]
    assert defender["Defense"]["totalTackles"] == 7
    assert defender["Defense"]["sacks"] == 1.5
    assert defender["Defense"]["defensiveInterceptions"] == 1
    assert defender["Defense"]["forcedFumbles"] == 1
    assert defender["Defense"]["fumblesRecovered"] == 1


def test_summary_parser_still_works_with_labels_only():
    """Payloads without keys keep resolving through labels alone."""
    summary = {"boxscore": {"players": [{
        "team": {"abbreviation": "GB"}, "statistics": [
            {"name": "receiving", "labels": ["REC", "TGTS", "YDS", "TD"],
             "athletes": [{
                 "athlete": {"id": "4701936", "displayName": "Matthew Golden",
                             "position": {"abbreviation": "WR"}},
                 "stats": ["5", "12", "100", "1"],
             }]},
        ],
    }]}}
    result = nfl.summary_to_legacy(summary, {})
    wr = result["playerStats"]["4701936"]
    assert wr["Receiving"] == {"receptions": 5, "targets": 12,
                              "recYds": 100, "recTD": 1}


def test_summary_parser_populates_team_stats_from_real_shape():
    """Real-shaped ESPN summary (event 401872948, ATL @ GB): team totals live
    under boxscore.teams[].statistics as {name, displayValue, value}; several
    ship value "-" so the numeric must come from the display string. Punts
    are not a team statistic at all: they are summed from the player
    punting category's NO column."""
    def team_stats(**kw):
        return [{"name": k, "displayValue": v, "value": w} for k, (v, w) in kw.items()]

    summary = {"boxscore": {
        "teams": [
            {"team": {"abbreviation": "ATL"}, "statistics": team_stats(
                totalYards=("498", "-"), netPassingYards=("256", 256.0),
                rushingYards=("242", 242.0), firstDowns=("25", 25.0),
                totalOffensivePlays=("66", 66.0), yardsPerPlay=("7.5", 7.5454545455),
                thirdDownEff=("6-10", 0.6), fourthDownEff=("0-0", "-"),
                redZoneAttempts=("4-5", 0.8), turnovers=("1", "-"),
                totalPenaltiesYards=("6-83", "-"), sacksYardsLost=("0-0", "-"),
                possessionTime=("37:05", "-"))},
            {"team": {"abbreviation": "GB"}, "statistics": team_stats(
                totalYards=("328", "-"), netPassingYards=("311", 311.0),
                rushingYards=("17", 17.0), firstDowns=("18", 18.0),
                totalOffensivePlays=("63", 63.0), yardsPerPlay=("5.2", 5.2063492063),
                thirdDownEff=("6-15", 0.4), fourthDownEff=("2-3", 0.6666666667),
                redZoneAttempts=("2-4", 0.5), turnovers=("1", "-"),
                totalPenaltiesYards=("6-45", "-"), sacksYardsLost=("1-1", "-"),
                possessionTime=("22:55", "-"))},
        ],
        "players": [
            {"team": {"abbreviation": "ATL"}, "statistics": [
                {"name": "punting", "keys": ["punts", "puntYards"],
                 "labels": ["NO", "YDS"],
                 "athletes": [{"athlete": {"id": "11", "displayName": "Punter A",
                                           "position": {"abbreviation": "P"}},
                               "stats": ["2", "91"]}]}]},
            {"team": {"abbreviation": "GB"}, "statistics": [
                {"name": "punting", "keys": ["punts", "puntYards"],
                 "labels": ["NO", "YDS"],
                 "athletes": [{"athlete": {"id": "12", "displayName": "Punter B",
                                           "position": {"abbreviation": "P"}},
                               "stats": ["5", "230"]}]}]},
        ],
    }}
    result = nfl.summary_to_legacy(summary, {})
    atl = result["teamStats"]["ATL"]
    assert atl["totalYards"] == {"display": "498", "value": 498}
    assert atl["netPassingYards"] == {"display": "256", "value": 256}
    assert atl["thirdDownEff"] == {"display": "6-10", "value": 0.6}
    # No numeric derivable for a 0-0 efficiency line: display only, no fake 0.
    assert atl["fourthDownEff"] == {"display": "0-0"}
    assert atl["sacksYardsLost"] == {"display": "0-0", "value": 0}
    assert atl["totalPenaltiesYards"] == {"display": "6-83", "value": 6}
    assert atl["possessionTime"] == {"display": "37:05", "value": 2225}
    assert atl["punts"] == {"display": "2", "value": 2}
    gb = result["teamStats"]["GB"]
    assert gb["totalYards"] == {"display": "328", "value": 328}
    assert gb["sacksYardsLost"] == {"display": "1-1", "value": 1}
    assert gb["possessionTime"] == {"display": "22:55", "value": 1375}
    assert gb["punts"] == {"display": "5", "value": 5}


def test_scoreboard_uses_cdn_endpoint(monkeypatch):
    """The scoreboard fetches from the CDN (site.api.espn.com 403s servers)."""
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    calls = []
    def fake_request_json(url, *, params, timeout):
        calls.append((url, params))
        return {"events": []}
    monkeypatch.setattr(nfl, "_request_json", fake_request_json)
    nfl.fetch_scoreboard(dates="20260927")
    assert len(calls) == 1
    url, params = calls[0]
    assert "cdn.espn.com" in url
    assert params.get("xhr") == "1"
    assert params.get("dates") == "20260927"


def test_scoreboard_cdn_403_does_not_retry_api(monkeypatch):
    """A CDN 403 means the API is blocked too; do not double the calls."""
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    calls = []
    def fake_request_json(url, *, params, timeout):
        calls.append(url)
        err = requests.HTTPError("forbidden")
        err.response = type("R", (), {"status_code": 403, "headers": {}})()
        raise err
    monkeypatch.setattr(nfl, "_request_json", fake_request_json)
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: [])
    nfl.fetch_scoreboard(dates="20260927")
    assert len(calls) == 1
    assert "cdn.espn.com" in calls[0]


def test_scoreboard_cdn_transport_error_falls_back_to_api(monkeypatch):
    """Transient CDN errors (timeout/5xx) fall back to the API endpoint."""
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()
    calls = []
    def fake_request_json(url, *, params, timeout):
        calls.append(url)
        if "cdn.espn.com" in url:
            raise requests.Timeout("boom")
        return {"events": []}
    monkeypatch.setattr(nfl, "_request_json", fake_request_json)
    nfl.fetch_scoreboard(dates="20260927")
    assert len(calls) == 2
    assert "cdn.espn.com" in calls[0]
    assert "site.api.espn.com" in calls[1]


def _event_on(iso_date, home="BUF", away="LAC", home_score="24", away_score="16"):
    ev = _event("post", True)
    ev["date"] = iso_date
    for comp in ev["competitions"][0]["competitors"]:
        if comp["homeAway"] == "home":
            comp["team"]["abbreviation"] = home
            comp["score"] = home_score
        else:
            comp["team"]["abbreviation"] = away
            comp["score"] = away_score
    return ev


def _clear_scoreboard_caches():
    nfl._cache.clear(); nfl._last_good.clear(); nfl._locks.clear(); nfl._failures.clear()


def test_scoreboard_for_date_discards_slate_outside_requested_date(monkeypatch):
    """Regression: the CDN scoreboard ignores the dates parameter and returns
    the current week's slate, which once pasted one week's final over every
    other week (BUF showed "vs LAC W 24-16" for weeks 1-3)."""
    _clear_scoreboard_caches()
    monkeypatch.setattr(nfl, "_request_json",
                        lambda *a, **k: {"events": [_event_on("2026-09-27T17:00Z")]})
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: [])
    result = nfl.scoreboard_for_date("20260913")
    assert result == {}
    assert result.availability == "available"
    assert result.stale is False


def test_scoreboard_for_date_wrong_date_slate_falls_back_to_nflverse(monkeypatch):
    """A discarded wrong-date slate still falls back to the date-filtered
    nflverse finals instead of returning nothing."""
    _clear_scoreboard_caches()
    monkeypatch.setattr(nfl, "_request_json",
                        lambda *a, **k: {"events": [_event_on("2026-09-27T17:00Z")]})
    monkeypatch.setattr(nfl, "_nflverse_games_rows", lambda: [_nflverse_row(
        week="1", gameday="2026-09-13", away_team="BUF", away_score="36",
        home_team="HOU", home_score="31", game_id="2026_01_BUF_HOU")])
    result = nfl.scoreboard_for_date("20260913")
    games = list(result.values())
    assert len(games) == 1
    assert (games[0]["away"], games[0]["home"]) == ("BUF", "HOU")
    assert games[0]["source"] == "nflverse"


def test_scoreboard_for_date_keeps_slate_covering_requested_date(monkeypatch):
    """A slate that actually covers the requested date is used as-is."""
    _clear_scoreboard_caches()
    monkeypatch.setattr(nfl, "_request_json",
                        lambda *a, **k: {"events": [_event_on("2026-09-13T17:00Z")]})
    result = nfl.scoreboard_for_date("20260913")
    games = list(result.values())
    assert len(games) == 1
    assert result.availability == "available"


def test_scoreboard_covers_date_allows_utc_night_game_slop():
    # SNF/MNF played Sep 13 local lands on Sep 14 in UTC; still a match.
    assert nfl._scoreboard_covers_date([{"gameTime": "2026-09-14T00:20Z"}], "20260913") is True
    assert nfl._scoreboard_covers_date([{"gameTime": "2026-09-13T17:00Z"}], "20260913") is True
    assert nfl._scoreboard_covers_date([{"gameTime": "2026-09-27T17:00Z"}], "20260913") is False
    assert nfl._scoreboard_covers_date([], "20260913") is False
    assert nfl._scoreboard_covers_date([{"gameTime": ""}], "20260913") is False
