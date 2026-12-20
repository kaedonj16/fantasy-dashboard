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
