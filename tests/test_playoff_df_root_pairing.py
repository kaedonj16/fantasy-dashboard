"""Root fix: df_weekly pairs playoff weeks by the bracket, not raw ids.

Regression for the fake-opponent class of bugs that #3671/#3677 fixed
only on the dashboard preview surface: build_tables derived
points_against (and, through the (week, matchup_id) grouping, team
records, weekly results and owner pairs) from the provider's raw
matchup_id grouping. In playoff weeks that grouping pairs a 3 seed
with a bye team, so Caleb's Casting Couch carried I love Riley's
points as points_against, the bye teams collected fake W/L results,
and every downstream consumer of the frame inherited the fiction.

The frame now re-pairs playoff weeks from the matchup previews'
bracket pairings at build time: paired rosters share a synthetic pair
key, unpaired rosters (byes, eliminated teams) get a unique negative
id so they form singleton groups -- no points_against, no result.
playoff_week_start resolves from explicit settings or the league
object, never ambient thread state alone (the #3677 trap: this
fixture keeps the ambient settings EMPTY everywhere).
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("requests")
pytest.importorskip("openai")

import pandas as pd  # noqa: E402

import dashboard_services.api as api_mod  # noqa: E402
import dashboard_services.matchups as matchups_mod  # noqa: E402
import dashboard_services.platform_api as platform_api_mod  # noqa: E402
import dashboard_services.service as service  # noqa: E402
from dashboard_services.ai.weekly_recap import _build_team_storylines  # noqa: E402

NAMES = {1: "Caleb's Casting Couch", 2: "Pittsburgh Pilots", 3: "Team Three",
         4: "Team Four", 5: "Make Kamaraca Great Again", 6: "Team Six",
         7: "I love Riley", 8: "Trustfund QBs", 9: "Team Nine",
         10: "Nunky Figgas"}
W15_POINTS = {1: 153.2, 2: 88.0, 3: 110.3, 4: 99.0, 5: 118.4,
              6: 130.5, 7: 126.9, 8: 115.5, 9: 126.1, 10: 122.0}
# Sleeper's raw Week 15 grouping: the 3 seed with the bye team (as in
# the real feed), the 6 seed with an eliminated team, byes paired off.
RAW_W15 = [(6, 9), (8, 10), (2, 4), (3, 5), (1, 7)]
REG_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]

WINNERS = [
    {"m": 1, "r": 1, "t1": 10, "t2": 8, "w": None, "l": None},
    {"m": 2, "r": 1, "t1": 5, "t2": 1, "w": None, "l": None},
    {"m": 3, "r": 2, "t1": 2, "t2": None, "t2_from": {"w": 1}},
    {"m": 4, "r": 2, "t1": 7, "t2": None, "t2_from": {"w": 2}},
    {"m": 6, "r": 3, "t1": None, "t2": None,
     "t1_from": {"w": 3}, "t2_from": {"w": 4}},
]
LOSERS = [
    {"m": 1, "r": 1, "t1": 6, "t2": 9, "w": None, "l": None},
    {"m": 2, "r": 1, "t1": 4, "t2": 3, "w": None, "l": None},
    {"m": 3, "r": 2, "t1": None, "t2": None,
     "t1_from": {"w": 1}, "t2_from": {"w": 2}},
]
SLEEPER_LEAGUE = {"league_id": "L1", "settings": {"playoff_week_start": 15}}


def _users_rosters():
    users = [{"user_id": f"o{i}", "display_name": f"U{i}", "username": f"u{i}",
              "metadata": {"team_name": NAMES[i]}} for i in range(1, 11)]
    rosters = [{"roster_id": i, "owner_id": f"o{i}",
                "metadata": {"team_name": NAMES[i]},
                "settings": {"wins": 0, "losses": 0, "fpts": 0,
                             "fpts_decimal": 0},
                "players": [f"p{i}"], "starters": [f"p{i}"]}
               for i in range(1, 11)]
    return users, rosters


def _reg_points(rid, week):
    return float(90 + rid * 3 + week)


def _raw_matchups(platform, league_id, week, season, **k):
    pairs = RAW_W15 if week >= 15 else REG_PAIRS
    rows = []
    for mid, (a, b) in enumerate(pairs, start=1):
        for rid in (a, b):
            pts = W15_POINTS[rid] if week >= 15 else _reg_points(rid, week)
            rows.append({"roster_id": rid, "matchup_id": mid, "points": pts,
                         "starters": [f"p{rid}"], "players": [f"p{rid}"],
                         "players_points": {f"p{rid}": 5.0}})
    return rows


def _build(monkeypatch, *, winners=WINNERS, losers=(),
           league_obj=SLEEPER_LEAGUE, league_settings=None):
    users, rosters = _users_rosters()
    players = {f"p{i}": {"name": f"P{i}", "pos": "RB", "team": "KC",
                         "full_name": f"P{i}", "position": "RB"}
               for i in range(1, 11)}
    brackets = {"winners": list(winners), "losers": list(losers)}
    monkeypatch.setattr(service, "get_matchups", _raw_matchups)
    monkeypatch.setattr(
        service, "get_nfl_state",
        lambda: {"season": 2026, "season_type": "regular",
                 "week": 16, "leg": 16})
    monkeypatch.setattr(service, "team_avatar", lambda *a, **k: None)
    monkeypatch.setattr(matchups_mod, "get_matchups", _raw_matchups)
    monkeypatch.setattr(matchups_mod, "get_users", lambda *a, **k: users)
    monkeypatch.setattr(matchups_mod, "get_rosters", lambda *a, **k: rosters)
    # Ambient settings EMPTY in every namespace: the production trap.
    monkeypatch.setattr(matchups_mod, "get_league_settings", lambda: {})
    monkeypatch.setattr(api_mod, "get_league_settings", lambda: {})
    monkeypatch.setattr(matchups_mod, "get_league",
                        lambda *a, **k: league_obj)
    monkeypatch.setattr(platform_api_mod, "get_league",
                        lambda *a, **k: league_obj)
    monkeypatch.setattr(matchups_mod, "get_bracket",
                        lambda p, l, k, s: brackets[k])
    monkeypatch.setattr(matchups_mod, "team_avatar", lambda *a, **k: "")
    return service.build_tables(
        league_id="L1", max_week=15, players=players, users=users,
        rosters=rosters, season=2026, platform="sleeper",
        league_settings=league_settings)


def _w15(df):
    out = df[df["week"] == 15]
    return {int(r["roster_id"]): r for _, r in out.iterrows()}


def test_playoff_week_pairs_by_bracket_byes_unpaired(monkeypatch):
    df, _stats, _rm = _build(monkeypatch)
    w15 = _w15(df)
    # Bracket games carry the real opponent's points.
    assert w15[1]["points_against"] == W15_POINTS[5]   # Caleb vs Make
    assert w15[5]["points_against"] == W15_POINTS[1]
    assert w15[10]["points_against"] == W15_POINTS[8]  # Nunky vs Trustfund
    assert w15[8]["points_against"] == W15_POINTS[10]
    # Partners share one pair key; the two games have different keys.
    assert w15[1]["matchup_id"] == w15[5]["matchup_id"]
    assert w15[10]["matchup_id"] == w15[8]["matchup_id"]
    assert w15[1]["matchup_id"] != w15[10]["matchup_id"]
    # Byes (2, 7) and eliminated teams (3, 4, 6, 9 -- no losers bracket
    # in this fixture) have NO pairing: null PA, unique singleton ids.
    unpaired = [2, 3, 4, 6, 7, 9]
    for rid in unpaired:
        assert pd.isna(w15[rid]["points_against"])
    singleton_ids = [w15[rid]["matchup_id"] for rid in unpaired]
    assert len(set(singleton_ids)) == len(unpaired)
    assert not set(singleton_ids) & {w15[1]["matchup_id"],
                                     w15[10]["matchup_id"]}


def test_no_results_or_owner_pairs_for_unpaired_rosters(monkeypatch):
    df, _stats, _rm = _build(monkeypatch)
    res = service._weekly_results_from_df(df)
    w15_res = {r["owner"]: r["result"]
               for _, r in res[res["week"] == 15].iterrows()}
    assert w15_res == {
        NAMES[1]: "W", NAMES[5]: "L", NAMES[10]: "W", NAMES[8]: "L",
    }
    pairs15 = {tuple(sorted((a, b))) for wk, a, b
               in service.owner_pairs_from_weekly(df) if wk == 15}
    assert pairs15 == {
        tuple(sorted((NAMES[1], NAMES[5]))),
        tuple(sorted((NAMES[10], NAMES[8]))),
    }
    records = service._compute_team_records(df.copy())
    by_owner = records.set_index("owner")
    # 14 regular-season games for everyone; only the four teams with a
    # real bracket game add a 15th.
    assert by_owner.loc[NAMES[1], "G"] == 15
    assert by_owner.loc[NAMES[7], "G"] == 14
    assert by_owner.loc[NAMES[2], "G"] == 14


def test_regular_season_weeks_unchanged(monkeypatch):
    df, _stats, _rm = _build(monkeypatch)
    partner = {}
    for a, b in REG_PAIRS:
        partner[a] = b
        partner[b] = a
    raw_mid = {}
    for mid, (a, b) in enumerate(REG_PAIRS, start=1):
        raw_mid[a] = mid
        raw_mid[b] = mid
    reg = df[df["week"] < 15]
    assert not reg.empty
    for _, r in reg.iterrows():
        rid = int(r["roster_id"])
        wk = int(r["week"])
        assert r["matchup_id"] == raw_mid[rid]
        assert r["points_against"] == _reg_points(partner[rid], wk)


def test_team_stats_reads_fixed_df(monkeypatch):
    _df, stats, _rm = _build(monkeypatch)
    by_owner = stats.set_index("owner")
    # Riley (rid 7, partner 8 in regular weeks) accrues PA for the 14
    # regular weeks only -- the fake 153.2 from Caleb is gone.
    expected_riley_pa = sum(_reg_points(8, w) for w in range(1, 15))
    assert by_owner.loc[NAMES[7], "PA"] == pytest.approx(expected_riley_pa)
    assert by_owner.loc[NAMES[7], "G"] == 14
    # team_stats are REGULAR-SEASON numbers (Dec 24 batch, league
    # 92916): the frame build_tables feeds finalize_team_stats stops
    # at the playoff boundary, so Caleb's Week 15 bracket win lives in
    # df_weekly / the results layer (pinned above) but never moves his
    # standings record or PA. Before the cap, his line read 1 win in
    # 15 games with Make's Week 15 points in his PA, while the
    # provider's own standings said 0-14 -- the dashboard disagreement
    # the batch fixed.
    expected_caleb_pa = sum(_reg_points(2, w) for w in range(1, 15))
    assert by_owner.loc[NAMES[1], "PA"] == pytest.approx(expected_caleb_pa)
    assert by_owner.loc[NAMES[1], "Wins"] == 0
    assert by_owner.loc[NAMES[1], "G"] == 14


def test_losers_bracket_games_pair(monkeypatch):
    df, _stats, _rm = _build(monkeypatch, losers=LOSERS)
    w15 = _w15(df)
    assert w15[6]["points_against"] == W15_POINTS[9]
    assert w15[9]["points_against"] == W15_POINTS[6]
    assert w15[4]["points_against"] == W15_POINTS[3]
    assert w15[3]["points_against"] == W15_POINTS[4]
    # Byes still unpaired even with a losers bracket present.
    assert pd.isna(w15[2]["points_against"])
    assert pd.isna(w15[7]["points_against"])


def test_fallback_keeps_raw_pairing_without_bracket(monkeypatch):
    df, _stats, _rm = _build(monkeypatch, winners=(), losers=())
    w15 = _w15(df)
    # No bracket anywhere -> previews fall back to raw grouping and the
    # frame keeps the raw pairing rather than dropping the week.
    assert w15[1]["points_against"] == W15_POINTS[7]
    assert w15[1]["matchup_id"] == w15[7]["matchup_id"]


def test_explicit_league_settings_win_over_missing_league_obj(monkeypatch):
    df, _stats, _rm = _build(
        monkeypatch, league_obj={},
        league_settings={"playoff_week_start": 15})
    w15 = _w15(df)
    assert w15[1]["points_against"] == W15_POINTS[5]
    assert pd.isna(w15[7]["points_against"])


def test_storylines_skip_unpaired_playoff_week(monkeypatch):
    df, _stats, _rm = _build(monkeypatch)
    team_by_rid = {str(i): NAMES[i] for i in range(1, 11)}
    storylines = _build_team_storylines(df, 15, team_by_rid)
    by_rid = {s["rid"]: s for s in storylines}
    riley = by_rid["7"]
    # Riley's Week 15 bye fabricates nothing: no week-15 entry, and the
    # record after equals the 14 regular-season results (0-14 on this
    # fixture) with no phantom tie.
    assert all(w["week"] != 15 for w in riley["season_weeks"])
    assert riley["record_after"] == "0-14"
    assert riley["won_this_week"] is None
    caleb = by_rid["1"]
    w15_entry = [w for w in caleb["season_weeks"] if w["week"] == 15]
    assert len(w15_entry) == 1 and w15_entry[0]["result"] == "W"
    assert caleb["won_this_week"] is True
