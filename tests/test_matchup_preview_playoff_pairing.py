"""Playoff-week matchup previews must pair by the bracket, not by the
provider's raw matchup_id.

Regression for the dashboard "This Week's Matchup" card showing a
3 seed against a bye team in Week 15: build_matchup_preview read
playoff_week_start only from the ambient league context (Flask g /
thread-local), and build_matchups_by_week fans out over a
ThreadPoolExecutor whose workers have neither -- so the playoff
branch never fired in production and playoff weeks fell back to
regular-season grouping by Sleeper matchup_id.

Second layer (why threading the ambient capture through the pool was
not enough): the dashboard's own build path, ensure_weekly_bits, runs
in a request thread where nothing synced the ambient globals either
(cache hit / Redis hydrate), so the capture itself read {}. The
preview now derives the field from the league object (via
platform_api.get_league) when no settings source provides it, and the
ctx paths pass ctx league_settings into build_matchups_by_week
explicitly.
"""
from unittest import mock

import pytest

pytest.importorskip("flask")
pytest.importorskip("requests")
pytest.importorskip("pandas")

from dashboard_services.matchups import build_matchup_preview

SETTINGS = {"playoff_week_start": 15}

# Blackedraw-shaped field: roster 1 = 3 seed, 5 = 6 seed, 10 = 4 seed,
# 8 = 5 seed, 2 = 1 seed (bye), 7 = 2 seed (bye); 3, 4, 6, 9 missed.
ROSTER_MAP = {str(i): f"Team {i}" for i in range(1, 11)}
PLAYERS = {f"p{i}": {"name": f"P{i}", "pos": "RB", "team": "KC"}
           for i in range(1, 11)}


def _rosters():
    return [
        {"roster_id": i, "owner_id": f"o{i}", "players": [f"p{i}"],
         "starters": [f"p{i}"], "reserve": [],
         "settings": {"wins": 10, "losses": 4}}
        for i in range(1, 11)
    ]


def _users():
    return [{"user_id": f"o{i}", "roster_id": i, "display_name": f"U{i}"}
            for i in range(1, 11)]


def _rows(pairs):
    """Raw provider rows grouped by matchup_id (the regular-season shape)."""
    rows = []
    for mid, (a, b) in enumerate(pairs, start=1):
        for rid in (a, b):
            rows.append({"matchup_id": mid, "roster_id": rid, "points": 0.0,
                         "starters": [f"p{rid}"], "players": [f"p{rid}"],
                         "players_points": {}})
    return rows


# Sleeper's raw Week 15 rows pair the 3 seed with the bye team (mid 5
# in the real feed) and the 6 seed with an eliminated team.
RAW_W15 = [(6, 9), (8, 10), (2, 4), (3, 5), (1, 7)]

WINNERS_R1 = [
    {"m": 1, "r": 1, "t1": 10, "t2": 8, "w": None, "l": None},
    {"m": 2, "r": 1, "t1": 5, "t2": 1, "w": None, "l": None},
    {"m": 3, "r": 2, "t1": 2, "t2": None, "t2_from": {"w": 1}},
    {"m": 4, "r": 2, "t1": 7, "t2": None, "t2_from": {"w": 2}},
    {"m": 6, "r": 3, "t1": None, "t2": None,
     "t1_from": {"w": 3}, "t2_from": {"w": 4}},
]
LOSERS_R1 = [
    {"m": 1, "r": 1, "t1": 6, "t2": 9, "w": None, "l": None},
    {"m": 2, "r": 1, "t1": 4, "t2": 3, "w": None, "l": None},
    {"m": 3, "r": 2, "t1": None, "t2": None,
     "t1_from": {"w": 1}, "t2_from": {"w": 2}},
    {"m": 4, "r": 2, "t1": None, "t2": None,
     "t1_from": {"l": 1}, "t2_from": {"l": 2}},
]


SLEEPER_LEAGUE = {"league_id": "L1", "settings": {"playoff_week_start": 15}}


def _preview(week, rows, winners, losers, ambient, league=None, **kwargs):
    brackets = {"winners": winners, "losers": losers}
    with mock.patch("dashboard_services.matchups.get_matchups", return_value=rows), \
            mock.patch("dashboard_services.matchups.get_rosters", return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users", return_value=_users()), \
            mock.patch("dashboard_services.matchups.get_league_settings", return_value=ambient), \
            mock.patch("dashboard_services.matchups.get_league",
                       return_value={} if league is None else league), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar", return_value=""):
        return build_matchup_preview(
            league_id="L1", week=week, roster_map=ROSTER_MAP,
            players_map=PLAYERS, season="2026", platform="sleeper", **kwargs)


def _pairs(preview):
    return {
        tuple(sorted(
            (m["left"]["roster_id"], m["right"]["roster_id"]), key=int))
        for m in preview
    }


def test_playoff_week_pairs_by_bracket_with_explicit_settings():
    """Ambient settings unset (the worker-thread state) + settings passed
    explicitly must still pair by the winners/losers brackets."""
    preview = _preview(15, _rows(RAW_W15), WINNERS_R1, LOSERS_R1,
                       ambient={}, league_settings=SETTINGS)
    pairs = _pairs(preview)
    # Winners round 1: 3v6 and 4v5; losers round 1 from its own bracket.
    assert pairs == {("1", "5"), ("8", "10"), ("6", "9"), ("3", "4")}
    # Bye teams (1 and 2 seeds) are not paired in round 1.
    paired = {rid for pair in pairs for rid in pair}
    assert "2" not in paired and "7" not in paired


def test_playoff_week_without_any_settings_falls_back_to_raw_pairing():
    """Pins the old failure shape: no settings from any source -- no
    explicit settings, empty ambient, and a league object that carries
    no playoff_week_start (the default _preview league mock) -- leaves
    the raw grouping in place, exactly as before."""
    preview = _preview(15, _rows(RAW_W15), WINNERS_R1, LOSERS_R1, ambient={})
    assert ("1", "7") in _pairs(preview)


def test_playoff_week_derives_start_from_the_league_object():
    """No explicit settings and empty ambient, but the league object
    itself carries settings.playoff_week_start (the Sleeper shape):
    the preview must still pair by the bracket. This is the layer that
    makes pairing independent of ambient thread state."""
    preview = _preview(15, _rows(RAW_W15), WINNERS_R1, LOSERS_R1,
                       ambient={}, league=SLEEPER_LEAGUE)
    assert _pairs(preview) == {("1", "5"), ("8", "10"), ("6", "9"), ("3", "4")}


def test_league_fetch_failure_leaves_raw_pairing():
    """A league fetch that raises must fail soft to the old behavior,
    never crash the preview."""
    brackets = {"winners": WINNERS_R1, "losers": LOSERS_R1}
    with mock.patch("dashboard_services.matchups.get_matchups",
                    return_value=_rows(RAW_W15)), \
            mock.patch("dashboard_services.matchups.get_rosters", return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users", return_value=_users()), \
            mock.patch("dashboard_services.matchups.get_league_settings", return_value={}), \
            mock.patch("dashboard_services.matchups.get_league",
                       side_effect=RuntimeError("provider down")), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar", return_value=""):
        preview = build_matchup_preview(
            league_id="L1", week=15, roster_map=ROSTER_MAP,
            players_map=PLAYERS, season="2026", platform="sleeper")
    assert ("1", "7") in _pairs(preview)


def test_build_matchups_by_week_threads_settings_into_the_pool():
    """The production fan-out: settings exist only in the calling thread
    (api ambient), the preview's own ambient read is empty (worker
    state), and pairing must still come from the bracket -- on both the
    plain and the raw_by_week paths."""
    from dashboard_services import service

    rows = _rows(RAW_W15)
    brackets = {"winners": WINNERS_R1, "losers": LOSERS_R1}
    with mock.patch("dashboard_services.matchups.get_matchups", return_value=rows), \
            mock.patch("dashboard_services.matchups.get_rosters", return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users", return_value=_users()), \
            mock.patch("dashboard_services.matchups.get_league_settings", return_value={}), \
            mock.patch("dashboard_services.api.get_league_settings", return_value=SETTINGS), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar", return_value=""):
        by_week = service.build_matchups_by_week(
            "L1", [15], ROSTER_MAP, PLAYERS, "2026", "sleeper")
        by_week_raw = service.build_matchups_by_week(
            "L1", [15], ROSTER_MAP, PLAYERS, "2026", "sleeper",
            raw_by_week={15: rows})
    expected = {("1", "5"), ("8", "10"), ("6", "9"), ("3", "4")}
    assert _pairs(by_week[15]) == expected
    assert _pairs(by_week_raw[15]) == expected


def _service_by_week(league, api_ambient, **call_kwargs):
    """build_matchups_by_week under a given ambient/league-fetch state."""
    from dashboard_services import service

    rows = _rows(RAW_W15)
    brackets = {"winners": WINNERS_R1, "losers": LOSERS_R1}
    with mock.patch("dashboard_services.matchups.get_matchups", return_value=rows), \
            mock.patch("dashboard_services.matchups.get_rosters", return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users", return_value=_users()), \
            mock.patch("dashboard_services.matchups.get_league_settings", return_value={}), \
            mock.patch("dashboard_services.api.get_league_settings", return_value=api_ambient), \
            mock.patch("dashboard_services.matchups.get_league", return_value=league), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar", return_value=""):
        return service.build_matchups_by_week(
            "L1", [15], ROSTER_MAP, PLAYERS, "2026", "sleeper", **call_kwargs)


def test_dashboard_path_pairs_by_bracket_from_league_object():
    """The dashboard build path (ensure_weekly_bits): ambient settings
    are empty in BOTH the calling thread and the pool workers, no
    explicit settings are passed anywhere, and the league object is
    the only source of playoff_week_start. Pairing must still come
    from the bracket -- before the league-derivation fix this exact
    simulation produced Caleb(1) vs Riley(7)."""
    by_week = _service_by_week(league=SLEEPER_LEAGUE, api_ambient={})
    assert _pairs(by_week[15]) == {("1", "5"), ("8", "10"), ("6", "9"), ("3", "4")}


def test_build_matchups_by_week_explicit_ctx_settings_win():
    """The ensure_weekly_bits-style call: ctx league_settings passed
    explicitly pair by bracket even with ambient empty everywhere and
    a league object that carries nothing."""
    by_week = _service_by_week(league={}, api_ambient={},
                               league_settings=SETTINGS)
    assert _pairs(by_week[15]) == {("1", "5"), ("8", "10"), ("6", "9"), ("3", "4")}


def test_round_two_feeders_do_not_cross_brackets():
    """Winners and losers brackets both number matches from 1: decided
    round-1 results must resolve within their own bracket in round 2."""
    winners = [dict(b) for b in WINNERS_R1]
    winners[0].update({"w": 10, "l": 8})
    winners[1].update({"w": 1, "l": 5})
    losers = [dict(b) for b in LOSERS_R1]
    losers[0].update({"w": 9, "l": 6})
    losers[1].update({"w": 3, "l": 4})
    rows = _rows([(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)])
    preview = _preview(16, rows, winners, losers,
                       ambient={}, league_settings=SETTINGS)
    assert _pairs(preview) == {
        ("2", "10"),   # winners semi: 1 seed vs winner of winners m1
        ("1", "7"),    # winners semi: 2 seed vs winner of winners m2
        ("3", "9"),    # losers: winners of losers m1/m2
        ("4", "6"),    # losers placement: losers of losers m1/m2
    }


def test_regular_season_week_pairing_unchanged():
    preview = _preview(14, _rows(RAW_W15), WINNERS_R1, LOSERS_R1,
                       ambient={}, league_settings=SETTINGS)
    assert _pairs(preview) == {
        ("6", "9"), ("8", "10"), ("2", "4"), ("3", "5"), ("1", "7"),
    }


def test_dashboard_next_line_is_a_card_footer():
    """Source contract: the win-and-advance line renders through the
    shared card-footer class, not the plain section subtitle."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    dash = (root / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
        encoding="utf-8")
    css = (root / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert 'class="os-matchup-next"' in dash
    assert ".os-matchup-next" in css
    assert "border-top: 1px solid var(--border)" in css
    # Text content is unchanged.
    assert '"Winner faces {_label_dash}"' in dash
