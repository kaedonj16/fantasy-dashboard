"""Playoff pairing for the Week Leaders card and recap/history awards.

Regression for 2026-12-15: the Week 15 Leaders card on the Weekly Hub
showed Caleb's Casting Couch "Projected to beat I love Riley 0.0" and
Pittsburgh Pilots as Lowest Score. Riley and Pilots were on byes;
Sleeper's raw matchup_id groups pair bye teams with playing teams in
playoff weeks. Caleb actually played Make Kamaraca Great Again.

Every surface that names an opponent or a margin for a playoff week
must pair by the bracket (the build_matchup_preview output), and bye
teams must appear nowhere in the awards.
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import pandas as pd  # noqa: E402

from app import _render_weekly_highlights  # noqa: E402
from dashboard_services.matchups import preview_roster_pairs  # noqa: E402

# Blackedraw-shaped Week 15 (Sleeper league 1312067280816832512).
# Raw matchup_id groups: Caleb(1) with Riley(7, BYE), Make(5) with
# eliminated Hit the (Sa)Quon(3), Pilots(2, BYE) with Jeremiah(9),
# Never(4) with Veiny(6), Team Eleven(11) with Team Twelve(12).
# Winners bracket R1: Nunky(10) vs Trustfund(8), Make(5) vs Caleb(1).
_ROWS = [
    ("Caleb's Casting Couch", "1", 5, 153.2),
    ("I love Riley", "7", 5, 0.0),
    ("Make Kamaraca Great Again", "5", 3, 118.4),
    ("Hit the (Sa)Quon", "3", 3, 101.2),
    ("Nunky Figgas", "10", 1, 122.0),
    ("Trustfund QBs", "8", 1, 115.5),
    ("Pittsburgh Pilots", "2", 2, 0.0),
    ("Jeremiah pls save us", "9", 2, 110.3),
    ("Never (Jamar) Chase a Ho!", "4", 4, 130.5),
    ("Veiny Oilers", "6", 4, 126.1),
    ("Team Eleven", "11", 6, 90.0),
    ("Team Twelve", "12", 6, 88.0),
]

_PREVIEWS = {15: [
    {"matchup_id": 1,
     "left": {"name": "Nunky Figgas", "roster_id": "10"},
     "right": {"name": "Trustfund QBs", "roster_id": "8"}},
    {"matchup_id": 2,
     "left": {"name": "Make Kamaraca Great Again", "roster_id": "5"},
     "right": {"name": "Caleb's Casting Couch", "roster_id": "1"}},
]}


def _proj_df():
    return pd.DataFrame([
        {"week": 15, "owner": o, "roster_id": r, "matchup_id": m,
         "points": 0.0, "proj": p, "finalized": False}
        for (o, r, m, p) in _ROWS
    ])


def test_preview_roster_pairs_skips_unresolved_slots():
    previews = [
        {"left": {"roster_id": "10"}, "right": {"roster_id": "8"}},
        {"left": {"roster_id": "5"}, "right": {"roster_id": None}},
        {"left": {"roster_id": ""}, "right": {"roster_id": "3"}},
        {"left": {"roster_id": "4"}, "right": {"roster_id": "4"}},
        "junk",
    ]
    assert preview_roster_pairs(previews) == [("10", "8")]
    assert preview_roster_pairs(None) == []
    assert preview_roster_pairs([]) == []


def test_leaders_playoff_week_pairs_by_bracket():
    html = _render_weekly_highlights(
        _proj_df(), 15, matchups_by_week=_PREVIEWS, playoff_week_start=15)
    # Highest Score names the real opponent with his real projection.
    assert "Projected to beat Make Kamaraca Great Again 118.4" in html
    # Blowout is the real game, not the 153.2-0.0 phantom vs the bye team.
    assert "34.8<small>pt margin · proj</small>" in html
    # Closest game is the other real bracket game.
    assert "6.5<small>pt margin · proj</small>" in html
    # Lowest Score is a team actually playing (Trustfund, 115.5).
    assert "115.5<small>proj</small>" in html


def test_leaders_playoff_week_bye_teams_appear_nowhere():
    html = _render_weekly_highlights(
        _proj_df(), 15, matchups_by_week=_PREVIEWS, playoff_week_start=15)
    for bye_or_eliminated in ("I love Riley", "Pittsburgh Pilots",
                              "Hit the (Sa)Quon", "Jeremiah pls save us",
                              "Never (Jamar) Chase a Ho!", "Veiny Oilers",
                              "Team Eleven", "Team Twelve"):
        assert bye_or_eliminated not in html


def test_leaders_playoff_week_without_flag_keeps_raw_pairing():
    # The gate is the explicit ctx-derived playoff_week_start: without it
    # the renderer behaves exactly as before (callers always pass it).
    html = _render_weekly_highlights(_proj_df(), 15, matchups_by_week=_PREVIEWS)
    assert "Projected to beat I love Riley 0.0" in html


def test_leaders_regular_week_unchanged_with_flag():
    rows = [
        {"week": 9, "owner": "Triple B II", "roster_id": "1", "matchup_id": 1,
         "points": 121.3, "finalized": True},
        {"week": 9, "owner": "Fearless And Ready To Rumble", "roster_id": "2",
         "matchup_id": 1, "points": 74.2, "finalized": True},
        {"week": 9, "owner": "Spartyhater", "roster_id": "3", "matchup_id": 2,
         "points": 100.0, "finalized": True},
        {"week": 9, "owner": "Tua in the Pink", "roster_id": "4", "matchup_id": 2,
         "points": 95.9, "finalized": True},
    ]
    df = pd.DataFrame(rows)
    previews = {9: [
        {"matchup_id": 1, "left": {"roster_id": "1"}, "right": {"roster_id": "2"}},
        {"matchup_id": 2, "left": {"roster_id": "3"}, "right": {"roster_id": "4"}},
    ]}
    plain = _render_weekly_highlights(df, 9)
    flagged = _render_weekly_highlights(
        df, 9, matchups_by_week=previews, playoff_week_start=15)
    assert flagged == plain
    assert "Beat Fearless And Ready To Rumble 74.2" in flagged


def test_history_summary_blowout_uses_bracket_pairing(monkeypatch):
    hp = pytest.importorskip("dashboard_services.pages.history_page")
    monkeypatch.setattr(hp, "get_bracket", lambda *a, **k: [])

    rows = [
        # Week 14 (regular): Caleb 100 vs Riley 90, a real game.
        {"week": 14, "owner": "Caleb's Casting Couch", "roster_id": "1",
         "matchup_id": 1, "points": 100.0, "points_against": 90.0, "finalized": True},
        {"week": 14, "owner": "I love Riley", "roster_id": "7",
         "matchup_id": 1, "points": 90.0, "points_against": 100.0, "finalized": True},
        # Week 15 raw groups: Caleb with bye Riley (0.0), Make with SaQuon.
        {"week": 15, "owner": "Caleb's Casting Couch", "roster_id": "1",
         "matchup_id": 5, "points": 153.2, "points_against": 0.0, "finalized": True},
        {"week": 15, "owner": "I love Riley", "roster_id": "7",
         "matchup_id": 5, "points": 0.0, "points_against": 153.2, "finalized": True},
        {"week": 15, "owner": "Make Kamaraca Great Again", "roster_id": "5",
         "matchup_id": 3, "points": 118.4, "points_against": 101.2, "finalized": True},
        {"week": 15, "owner": "Hit the (Sa)Quon", "roster_id": "3",
         "matchup_id": 3, "points": 101.2, "points_against": 118.4, "finalized": True},
        {"week": 15, "owner": "Nunky Figgas", "roster_id": "10",
         "matchup_id": 1, "points": 122.0, "points_against": 115.5, "finalized": True},
        {"week": 15, "owner": "Trustfund QBs", "roster_id": "8",
         "matchup_id": 1, "points": 115.5, "points_against": 122.0, "finalized": True},
    ]
    ctx = {
        "platform": "sleeper", "season": 2026,
        "league_id": "1312067280816832512",
        "league": {"settings": {"playoff_week_start": 15, "playoff_teams": 6}},
        "df_weekly": pd.DataFrame(rows),
        "matchups_by_week": _PREVIEWS,
        "roster_map": {},
    }
    summary = hp._build_summary(ctx)
    # Not the phantom 153.2-0.0 vs the bye team: the real bracket game.
    assert summary["biggest_blowout_margin"] == pytest.approx(34.8)
    assert "Make Kamaraca Great Again" in summary["biggest_blowout"]
    assert "I love Riley" not in summary["biggest_blowout"]
    # Closest is the other real bracket game (6.5), not a raw phantom.
    assert summary["closest_margin"] == pytest.approx(6.5)
    assert "Nunky Figgas" in summary["closest_matchup"]


def test_history_recap_record_uses_bracket_pairing():
    from dashboard_services.ai.history_recap import _get_actual_record

    rows = [
        {"week": 1, "owner": "Caleb's Casting Couch", "roster_id": "1",
         "matchup_id": 1, "points": 100.0, "finalized": True},
        {"week": 1, "owner": "Make Kamaraca Great Again", "roster_id": "5",
         "matchup_id": 1, "points": 90.0, "finalized": True},
        # Week 15 raw: Caleb grouped with Riley, whose raw 160 would hand
        # Caleb a loss; in the bracket Caleb beat Make 150-100.
        {"week": 15, "owner": "Caleb's Casting Couch", "roster_id": "1",
         "matchup_id": 5, "points": 150.0, "finalized": True},
        {"week": 15, "owner": "I love Riley", "roster_id": "7",
         "matchup_id": 5, "points": 160.0, "finalized": True},
        {"week": 15, "owner": "Make Kamaraca Great Again", "roster_id": "5",
         "matchup_id": 3, "points": 100.0, "finalized": True},
        {"week": 15, "owner": "Hit the (Sa)Quon", "roster_id": "3",
         "matchup_id": 3, "points": 95.0, "finalized": True},
    ]
    df = pd.DataFrame(rows)
    ctx = {
        "league": {"settings": {"playoff_week_start": 15}},
        "df_weekly": df,
        "matchups_by_week": {15: [
            {"matchup_id": 2,
             "left": {"roster_id": "5"}, "right": {"roster_id": "1"}},
        ]},
    }
    assert _get_actual_record(df, ctx, "1") == "2-0"
    # Riley never played in Week 15: only his Week 1 absence... he has no
    # Week 1 game in this fixture, so his record is just the raw Week 15
    # group removed -> 0-0.
    assert _get_actual_record(df, ctx, "7") == "0-0"


def test_weekly_recap_matchup_context_uses_bracket_pairs():
    from dashboard_services.ai.weekly_recap import _build_matchup_context

    rows = [
        {"week": 15, "owner": "Caleb's Casting Couch", "roster_id": "1",
         "matchup_id": 5, "points": 150.0, "finalized": True},
        {"week": 15, "owner": "I love Riley", "roster_id": "7",
         "matchup_id": 5, "points": 0.0, "finalized": True},
        {"week": 15, "owner": "Make Kamaraca Great Again", "roster_id": "5",
         "matchup_id": 3, "points": 100.0, "finalized": True},
        {"week": 15, "owner": "Hit the (Sa)Quon", "roster_id": "3",
         "matchup_id": 3, "points": 95.0, "finalized": True},
        {"week": 15, "owner": "Nunky Figgas", "roster_id": "10",
         "matchup_id": 1, "points": 122.0, "finalized": True},
        {"week": 15, "owner": "Trustfund QBs", "roster_id": "8",
         "matchup_id": 1, "points": 115.5, "finalized": True},
    ]
    df = pd.DataFrame(rows)
    team_by_rid = {r: o for (o, r, _m, _p) in [
        ("Caleb's Casting Couch", "1", 0, 0), ("I love Riley", "7", 0, 0),
        ("Make Kamaraca Great Again", "5", 0, 0), ("Hit the (Sa)Quon", "3", 0, 0),
        ("Nunky Figgas", "10", 0, 0), ("Trustfund QBs", "8", 0, 0),
    ]}
    pairs = preview_roster_pairs(_PREVIEWS[15])
    out = _build_matchup_context(df, 15, team_by_rid, week_pairs=pairs)
    games = {frozenset((e["team_a"], e["team_b"])) for e in out}
    assert games == {
        frozenset(("Make Kamaraca Great Again", "Caleb's Casting Couch")),
        frozenset(("Nunky Figgas", "Trustfund QBs")),
    }
    # Without week_pairs the raw groups come back (regular-week path).
    out_raw = _build_matchup_context(df, 15, team_by_rid)
    raw_games = {frozenset((e["team_a"], e["team_b"])) for e in out_raw}
    assert frozenset(("Caleb's Casting Couch", "I love Riley")) in raw_games
