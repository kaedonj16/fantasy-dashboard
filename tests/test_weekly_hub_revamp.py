"""Weekly Hub revamp structure: highlights band removed + scorers grid.

The Week Leaders highlights band was removed from the hub page entirely
(Kaedon, 2026-12-30; the League Scores rail carries the week now), and
render_top_three must emit the position-card grid markup the hub CSS
stretches to fill the panel.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("flask")

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _hub_source():
    with open(os.path.join(_ROOT, "dashboard_services", "pages",
                           "weekly_hub_page.py"), encoding="utf-8") as fh:
        return fh.read()


def test_highlights_band_removed_from_the_hub_page():
    # Kaedon, 2026-12-30: not a fan of the highlights bar at the top;
    # the approved mock dropped it (the left rail carries the league
    # scores now). The band markup, its server render and its
    # week-change re-render hooks are all gone from the hub page.
    src = _hub_source()
    assert "week-leaders-band" not in src
    assert "wk-leaders-strip" not in src
    assert "week-side-panels" not in src
    assert "_render_weekly_highlights" not in src
    assert "wkSetLeadersTitle" not in src


def test_scorers_panel_no_longer_holds_the_leaders_band():
    src = _hub_source()
    scorers = src.index('data-tab="scorers"')
    main_panels = src.index('class="week-main-panels"', scorers)
    segment = src[scorers:main_panels]
    assert "week-leaders-band" not in segment
    assert "week-main-panels" in src[scorers:scorers + 900]


def test_desktop_reflow_builds_carousel_left_columns():
    src = _hub_source()
    # Centered-matchup rework (2026-12-29): three columns, with the
    # League Scores rail as a left aside.
    assert "wk-hub-three wk-desktop-three" in src
    assert "wk-hub-col wk-hub-col-match" in src
    assert "wk-hub-col wk-hub-col-tabs" in src
    assert "hub-rail hub-rail-left card" in src
    # The highlights band is gone entirely (2026-12-30), so the reflow
    # never moves it into or above the columns.
    assert "main.insertBefore(band, three)" not in src
    # The Lineup This Week / History seg toggle ships with the hub page.
    assert "data-opt-seg" in src
    assert "__wkOptSegBound" in src


def test_render_top_three_emits_scorers_grid():
    pytest.importorskip("pandas")
    from dashboard_services.service import render_top_three

    top_by_pos = {
        "QB": [{"pid": "1", "name": "Josh Allen", "nfl": "BUF", "pts": 28.4}],
        "RB": [{"pid": "2", "name": "Bijan Robinson", "nfl": "ATL", "pts": 21.0},
               {"pid": "3", "name": "Saquon Barkley", "nfl": "PHI", "pts": 20.0}],
    }
    rosters = [{"roster_id": 1, "players": ["1", "2", "3"]}]
    roster_map = {"1": "My Team"}
    html = render_top_three(top_by_pos, rosters, roster_map,
                            positions=["QB", "RB", "TE"])
    assert "wk-scorers-grid" in html
    # Direction B: one unified panel of sections, not per-position cards.
    assert "wk-scorers-panel" in html
    assert "wk-pos-section" in html
    assert "wk-pos-card" not in html
    assert "pos-badge QB" in html
    assert "Quarterbacks" in html and "Running backs" in html
    assert "wk-srow" in html and "wk-rk" in html
    assert "Josh Allen" in html and "28.4" in html
    assert "BUF · " in html and "My Team" in html
    # Positions with no scorers still render a card.
    assert "Tight ends" in html and "wk-nodata" in html
