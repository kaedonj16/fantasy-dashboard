"""Streak week-range spans for the League Awards card.

_awards_core now reports, beside each longest streak's length, the
week span the run covered (start week, end week, season|None), and
render_awards_section prints it in the row's detail slot ("Weeks
3-9 - 2026" style, matching the Week X - season detail on the
neighbouring rows). Runs never cross a season boundary, skipped
weeks (bye / no game) do not break a run, and the legacy
([teams], length) shape still renders with no detail.
"""
from __future__ import annotations

import pytest

pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

from dashboard_services.awards import _awards_core, render_awards_section  # noqa: E402


def _df(rows):
    return pd.DataFrame(rows)


def _game(owner, week, won, season=None):
    row = {
        "owner": owner,
        "week": week,
        "points": 120.0 if won else 90.0,
        "points_against": 90.0 if won else 120.0,
    }
    if season is not None:
        row["season"] = season
    return row


def test_win_streak_span_is_first_to_last_week_of_run():
    rows = []
    # A: L W W W L over weeks 1-5 -> longest run is weeks 2-4.
    for wk, won in [(1, False), (2, True), (3, True), (4, True), (5, False)]:
        rows.append(_game("A", wk, won))
        rows.append(_game("B", wk, not won))
    d = _awards_core(_df(rows))
    teams, length, spans = d["longest_win_streak"]
    assert teams == ["A"]
    assert length == 3
    assert spans["A"] == (2, 4, None)
    teams, length, spans = d["longest_loss_streak"]
    assert teams == ["B"]
    assert spans["B"] == (2, 4, None)


def test_span_carries_season_when_frame_has_one():
    rows = []
    for wk in (7, 8, 9):
        rows.append(_game("A", wk, True, season=2026))
        rows.append(_game("B", wk, False, season=2026))
    d = _awards_core(_df(rows))
    assert d["longest_win_streak"][2]["A"] == (7, 9, 2026)


def test_streak_never_crosses_season_boundary():
    rows = []
    # A wins the last two weeks of 2025 and the first two of 2026:
    # that is two 2-game runs, never one 4-game run.
    for season, weeks in [(2025, (13, 14)), (2026, (1, 2))]:
        for wk in weeks:
            rows.append(_game("A", wk, True, season=season))
            rows.append(_game("B", wk, False, season=season))
    d = _awards_core(_df(rows))
    teams, length, spans = d["longest_win_streak"]
    assert length == 2
    # Earliest run stands on a tie.
    assert spans["A"] == (13, 14, 2025)


def test_no_game_week_does_not_break_or_end_span():
    rows = [
        _game("A", 1, True),
        {"owner": "A", "week": 2, "points": 0.0, "points_against": float("nan")},
        _game("A", 3, True),
        _game("B", 1, False),
        _game("B", 3, False),
    ]
    d = _awards_core(_df(rows))
    teams, length, spans = d["longest_win_streak"]
    assert length == 2
    assert spans["A"] == (1, 3, None)


def test_render_shows_week_range_detail():
    awards = {
        "longest_win_streak": (["Team Alpha"], 7, {"Team Alpha": (7, 13, 2026)}),
        "longest_loss_streak": (["Team Delta"], 9, {"Team Delta": (5, 13, 2026)}),
    }
    out = render_awards_section(awards)
    assert '<div class="cc-award-detail">Weeks 7\u201313 \u00b7 2026</div>' in out
    assert '<div class="cc-award-detail">Weeks 5\u201313 \u00b7 2026</div>' in out


def test_render_single_week_streak_and_tied_spans():
    awards = {
        "longest_win_streak": (
            ["Team Alpha", "Team Gamma"],
            1,
            {"Team Alpha": (3, 3, None), "Team Gamma": (8, 8, None)},
        ),
    }
    out = render_awards_section(awards)
    assert '<div class="cc-award-detail">Week 3<br>Week 8</div>' in out


def test_render_legacy_shape_has_no_detail():
    out = render_awards_section({"longest_loss_streak": (["Team Delta"], 6)})
    assert "Longest losing streak" in out
    assert "cc-award-detail" not in out
