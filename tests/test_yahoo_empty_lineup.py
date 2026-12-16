"""A genuinely empty Yahoo starting lineup must stay empty.

Regression (Kaedon, Yahoo league 1307110, Week 15, 2026-12-16): Free win
(team 10, 0-14) set NO starters in Yahoo -- every player on his week roster
carries selected_position BN. The Matchups page showed him with a full
lineup anyway, and the dashboard card credited him 75.3 points with
proj 0.0. Root mechanism: ``_split_yahoo_lineup_detailed`` collected every
BN player into ``fallback_starters`` and, when no explicit starter rows
existed, promoted the first nine bench players to starters.

Fixtures mirror the real Yahoo shapes used in test_yahoo_matchups.py:
scoreboard teams as positional ``team`` arrays with team_points /
team_projected_points blocks, and per-team week rosters as
``[[meta...], [{selected_position: [{position}]}]]`` player entries.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("bs4")
yahoo_api = pytest.importorskip("dashboard_services.providers.yahoo_api")


def _row(yid, name, pos, team, slot):
    return [[
        {"player_id": str(yid)}, {"name": {"full": name}},
        {"display_position": pos}, {"editorial_team_abbr": team},
    ], [{"selected_position": [{"position": slot}]}]]


def _team_roster_payload(team_id, rows):
    players = {"count": len(rows)}
    for i, row in enumerate(rows):
        players[str(i)] = {"player": row}
    return {
        "fantasy_content": {
            "team": [
                [{"team_key": f"461.l.1307110.t.{team_id}"},
                 {"team_id": str(team_id)}],
                {"roster": {"players": players}},
            ]
        }
    }


def _team_entry(team_id, points, projected):
    return {"team": [
        [
            {"team_key": f"461.l.1307110.t.{team_id}"},
            {"team_id": str(team_id)},
            {"name": f"Team {team_id}"},
        ],
        {"team_points": {"coverage_type": "week", "week": "15",
                         "total": str(points)}},
        {"team_projected_points": {"coverage_type": "week", "week": "15",
                                   "total": str(projected)}},
    ]}


def _scoreboard_payload():
    matchups = {
        "count": 1,
        "0": {"matchup": {
            "week": "15",
            "teams": {
                "count": 2,
                # Kaedon's real Yahoo totals shape for an empty team is
                # 0.00 / 0.00; his own team carries its real totals.
                "0": _team_entry(4, "101.70", "113.70"),
                "1": _team_entry(10, "0.00", "0.00"),
            },
        }},
    }
    scoreboard = {"week": "15", "0": {"matchups": matchups}}
    league = [{"league_key": "461.l.1307110", "current_week": "15"},
              {"scoreboard": scoreboard}]
    return {"fantasy_content": {"league": league}}


def _player_points_payload(entries):
    players = {"count": len(entries)}
    for i, (yid, pts) in enumerate(entries):
        players[str(i)] = {"player": [
            [{"player_key": f"461.p.{yid}"}, {"player_id": str(yid)}],
            {"player_points": {"coverage_type": "week", "week": "15",
                               "total": pts}},
        ]}
    league = [{"league_key": "461.l.1307110"}, {"players": players}]
    return {"fantasy_content": {"league": league}}


# Free win's roster: eleven real players, every one explicitly BN in
# Yahoo for week 15 (no lineup set). Positions mirror a real roster so a
# position-based fill would also have material to invent from.
FREE_WIN = [
    ("2001", "Bench QB", "QB", "BUF"),
    ("2002", "Bench RB One", "RB", "KC"),
    ("2003", "Bench RB Two", "RB", "DET"),
    ("2004", "Bench WR One", "WR", "CIN"),
    ("2005", "Bench WR Two", "WR", "MIA"),
    ("2006", "Bench WR Three", "WR", "NYJ"),
    ("2007", "Bench TE", "TE", "ARI"),
    ("2008", "Bench Kicker", "K", "LAR"),
    ("2009", "Bench Back", "RB", "SF"),
    ("2010", "Bench Wideout", "WR", "CAR"),
    ("2011", "Bench Tight End", "TE", "KC"),
]

KAEDON = [
    ("1001", "Real QB", "QB", "BUF", "QB"),
    ("1002", "Real RB", "RB", "IND", "RB"),
    ("1003", "Real WR", "WR", "KC", "WR"),
    ("1004", "Real Bench", "WR", "CAR", "BN"),
]


@pytest.fixture
def crosswalk(monkeypatch):
    import dashboard_services.api as api
    ids = {}
    for yid, _name, _pos, _team, *_rest in KAEDON:
        ids[f"4{yid}"] = {"yahoo_id": yid}
    for yid, _name, _pos, _team in FREE_WIN:
        ids[f"10{yid}"] = {"yahoo_id": yid}
    monkeypatch.setattr(api, "get_nfl_players", lambda: ids)
    yahoo_api._yahoo_id_to_canonical.cache_clear()
    yield
    yahoo_api._yahoo_id_to_canonical.cache_clear()


def test_split_all_bn_roster_has_no_starters(crosswalk):
    raw = [_row(yid, name, pos, team, "BN") for yid, name, pos, team in FREE_WIN]
    players, starters, slots, reserve = yahoo_api._split_yahoo_lineup_detailed(raw)
    assert len(players) == len(FREE_WIN)   # bench players stay on the roster
    assert starters == []                  # ...but none are promoted
    assert slots == []
    assert reserve == []


def test_get_matchups_empty_lineup_team_stays_empty(crosswalk, monkeypatch):
    scoreboard = _scoreboard_payload()
    kaedon_rows = [_row(yid, name, pos, team, slot)
                   for yid, name, pos, team, slot in KAEDON]
    free_win_rows = [_row(yid, name, pos, team, "BN")
                     for yid, name, pos, team in FREE_WIN]
    points = [(yid, "10.0") for yid, *_ in KAEDON]
    # Free win's bench really did score (75.3 in the report); those points
    # belong to bench players, never to invented starters.
    points += [(yid, "7.5") for yid, *_ in FREE_WIN]

    def fake_get(token, path, params=None, **kwargs):
        if path.startswith("team/"):
            tid = path.split(".t.")[-1].split("/")[0]
            if tid == "10":
                return _team_roster_payload(10, free_win_rows)
            return _team_roster_payload(4, kaedon_rows)
        if "/players;player_keys=" in path:
            return _player_points_payload(points)
        return scoreboard

    monkeypatch.setattr(yahoo_api, "_yahoo_get", fake_get)
    monkeypatch.setattr(yahoo_api, "_league_key_for_season",
                        lambda *a, **k: "461.l.1307110")
    rows = yahoo_api.get_matchups(2026, "1307110", 15, "tok")
    by_rid = {r["roster_id"]: r for r in rows}

    empty = by_rid[10]
    assert empty["starters"] == []
    assert empty["starters_points"] == []
    assert len(empty["players"]) == len(FREE_WIN)
    assert empty["points"] == 0.0
    assert empty["projected_points"] == 0.0
    # Bench points remain available as bench points.
    assert sum(empty["players_points"].values()) == pytest.approx(7.5 * len(FREE_WIN))

    mine = by_rid[4]
    assert len(mine["starters"]) == 3
    assert mine["points"] == pytest.approx(101.70)


def test_dashboard_totals_for_empty_lineup_are_zero(crosswalk):
    """team_live_totals is the dashboard card's total: no starters, no points."""
    from dashboard_services.matchups import team_live_totals

    team = {"starters": [], "pts_total": 0.0, "proj_total": 0.0}
    actual, live_proj = team_live_totals(team, {}, {})
    assert actual == 0.0
    assert live_proj == 0.0
