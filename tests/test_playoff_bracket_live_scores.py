"""Standings Playoff Picture: the bracket caller wires scores in.

render_power_and_playoffs used to call playoff_bracket without
match_scores, so the Playoff Picture bracket could never show points
even while a playoff round was live. With the caller's weekly points
supplied (bracket_df_weekly / bracket_league), the same
_build_match_scores the History and Recap surfaces use feeds the
renderer: live rounds show current points with leader/trailer marks
and the live dot; without the weekly frame the bracket stays
scoreless, exactly as before.
"""
import pytest

pytest.importorskip("flask")
pd = pytest.importorskip("pandas")

import app as appmod  # noqa: E402
from utils.standings import build_full_bracket  # noqa: E402

NAMES = {
    1: "Pittsburgh Pilots", 2: "I love Riley", 3: "Caleb's Casting Couch",
    4: "Nunky Figgas", 5: "Trustfund QBs", 6: "Make Kamaraca Great Again",
}
ROSTER_MAP = {str(rid): name for rid, name in NAMES.items()}
SEED_MAP = {str(rid): rid for rid in NAMES}


def _team_stats():
    return pd.DataFrame([
        {"owner": name, "avatar": "", "Wins": 9, "Losses": 5,
         "G": 14, "Ties": 0, "PF": 2000.0, "PA": 1900.0,
         "PowerScore": 0.5}
        for name in NAMES.values()
    ])


def _df_weekly():
    # Week 15 is Round 1: #4 Nunky Figgas 84.62 vs #5 Trustfund QBs
    # 91.34, #3 Caleb's Casting Couch 70.00 vs #6 Make Kamaraca 66.50.
    # The owner column mirrors the real df_weekly shape: an all-numeric
    # frame makes iterrows upcast roster_id to float ("4.0"), which the
    # score builder's str(rid) keys would never match.
    pts = {4: 84.62, 5: 91.34, 3: 70.00, 6: 66.50}
    return pd.DataFrame([
        {"roster_id": rid, "week": 15, "points": p,
         "owner": NAMES[rid]}
        for rid, p in pts.items()
    ])


def _render(**kw):
    kw.setdefault("bracket_override", build_full_bracket(
        [str(r) for r in NAMES]))
    kw.setdefault("seed_map_override", SEED_MAP)
    kw.setdefault("playoff_week_start", 15)
    return appmod.render_power_and_playoffs(
        _team_stats(), ROSTER_MAP, "blackedraw", "sleeper", 2026, **kw)


def test_standings_bracket_shows_live_scores():
    html = _render(
        bracket_df_weekly=_df_weekly(),
        bracket_league={"settings": {"playoff_week_start": 15}},
    )
    assert "91.34" in html and "84.62" in html
    assert "70.00" in html and "66.50" in html
    # Undecided matches are live: leader/trailer marks + the live dot.
    assert "pb-trow--lead" in html
    assert "pb-trow--trail" in html
    assert "pb-live-dot" in html


def test_standings_bracket_scoreless_without_weekly_points():
    html = _render()
    assert "91.34" not in html
    assert "pb-live-dot" not in html
    assert "pb-trow--lead" not in html


# --- Toilet Bowl scores: each bracket reads its own games --------------
# Sleeper numbers match ids per bracket, so the losers m=1/m=2 are not
# the winners m=1/m=2. The caller must build a separate losers score
# map from the losers bracket's own t1/t2 pairs; the shared winners map
# stamped 144.16/165.04 and 122.44/74.48 onto the Toilet Bowl semis.

_TB_NAMES = {
    1: "Pittsburgh Pilots", 2: "I love Riley", 3: "Caleb's Casting Couch",
    4: "Nunky Figgas", 5: "Trustfund QBs", 6: "Make Kamaraca Great Again",
    7: "Never (Jamar) Chase a Ho!", 8: "Veiny Oilers",
    9: "Hit the (Sa)Quon", 10: "Jeremiah pls save us",
}
_TB_WINNERS = [
    {"r": 1, "m": 1, "t1": 3, "t2": 6, "t1_from": None, "t2_from": None,
     "w": None, "l": None},
    {"r": 1, "m": 2, "t1": 4, "t2": 5, "t1_from": None, "t2_from": None,
     "w": None, "l": None},
    {"r": 2, "m": 3, "t1": 1, "t2": None, "t1_from": None,
     "t2_from": {"w": 2}, "w": None, "l": None},
    {"r": 2, "m": 4, "t1": 2, "t2": None, "t1_from": None,
     "t2_from": {"w": 1}, "w": None, "l": None},
    {"r": 3, "m": 5, "t1": None, "t2": None, "t1_from": {"w": 3},
     "t2_from": {"w": 4}, "w": None, "l": None, "p": 1},
]
_TB_LOSERS = [
    {"r": 1, "m": 1, "t1": 7, "t2": 10, "t1_from": None, "t2_from": None,
     "w": None, "l": None},
    {"r": 1, "m": 2, "t1": 8, "t2": 9, "t1_from": None, "t2_from": None,
     "w": None, "l": None},
    {"r": 2, "m": 3, "t1": None, "t2": None, "t1_from": {"w": 1},
     "t2_from": {"w": 2}, "w": None, "l": None, "p": 1},
]
# Week 15 points: winners games score 74.48/122.44 (m=1) and
# 144.16/165.04 (m=2); the toilet semis score 101.10/88.20 and
# 77.70/66.60 for entirely different teams.
_TB_POINTS = {3: 74.48, 6: 122.44, 4: 144.16, 5: 165.04,
              7: 101.10, 10: 88.20, 8: 77.70, 9: 66.60}


def test_standings_toilet_bowl_shows_its_own_scores(monkeypatch):
    monkeypatch.setattr(
        appmod, "get_bracket",
        lambda platform, league_id, kind, season:
            _TB_WINNERS if kind == "winners" else _TB_LOSERS)
    team_stats = pd.DataFrame([
        {"owner": name, "avatar": "", "Wins": 9, "Losses": 5,
         "G": 14, "Ties": 0, "PF": 2000.0, "PA": 1900.0,
         "PowerScore": 0.5}
        for name in _TB_NAMES.values()
    ])
    df_weekly = pd.DataFrame([
        {"roster_id": rid, "week": 15, "points": p,
         "owner": _TB_NAMES[rid]}
        for rid, p in _TB_POINTS.items()
    ])
    html = appmod.render_power_and_playoffs(
        team_stats,
        {str(rid): name for rid, name in _TB_NAMES.items()},
        "blackedraw", "sleeper", 2026,
        seed_map_override={str(rid): rid for rid in _TB_NAMES},
        playoff_week_start=15,
        bracket_df_weekly=df_weekly,
        bracket_league={"settings": {"playoff_week_start": 15}},
    )
    toilet = html.split("Toilet Bowl", 1)[1]
    for v in ("101.10", "88.20", "77.70", "66.60"):
        assert v in toilet
    for v in ("144.16", "165.04", "122.44", "74.48"):
        assert v not in toilet
    assert "144.16" in html.split("Toilet Bowl", 1)[0]
