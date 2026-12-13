"""Weekly Hub Week Leaders: live-week score source + desktop compact header.

Regression for 2026-12-13: during live Week 14 games the leaders strip
showed I love Riley 103.5 "Beat Caleb's Casting Couch 73.7" while the
matchup preview directly below showed 20.5 / 15.1 live and proj
149.2 / 135.6. The 103.5 was df_weekly["proj"]: projected totals built
without the live-game fraction, so in-progress starters counted only
banked points and unstarted starters counted full projections -- a
hybrid that is neither the live score nor the projected final, rendered
with final-result wording.

The strip now uses actual scores whenever any points are on the board
(live wording: Leading/Trailing), projected totals only before kickoff
(labelled proj, Projected to beat/lose wording), and actuals with
Beat/Lost wording once the week is finalized.

Also pins the desktop compact preview header: the Sleeper-density hub
header was phone-scoped (max-768), so desktop hubs fell back to the big
ESPN header whose 1fr/1fr score row pinned the scores to the column
edges. A min-769 .weekly-hub block now carries the compact density and
while avatars, scores and team names stay pinned to the edges.
"""
import os
import re

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import pandas as pd  # noqa: E402

from app import _render_weekly_highlights  # noqa: E402

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _cards(html):
    parts = re.split(r'(?=<div class="whl-card whl-seg )', html)
    return [p for p in parts if p.startswith('<div class="whl-card whl-seg ')]


def _card(html, seg):
    for part in _cards(html):
        if f"whl-seg-{seg}" in part.split(">", 1)[0]:
            return part
    raise AssertionError(f"segment {seg} not found in: {html[:400]}")


def _live_df():
    # Week 14 in progress (not finalized): live points on the board, and
    # a proj column carrying the no-fraction hybrid values from the bug
    # report (103.5 / 73.7 for the first matchup).
    rows = [
        {"week": 14, "owner": "I love Riley", "roster_id": "1",
         "matchup_id": 1, "points": 20.5, "proj": 103.5, "finalized": False},
        {"week": 14, "owner": "Caleb's Casting Couch", "roster_id": "2",
         "matchup_id": 1, "points": 15.1, "proj": 73.7, "finalized": False},
        {"week": 14, "owner": "Nunky Figgas", "roster_id": "3",
         "matchup_id": 2, "points": 18.0, "proj": 90.0, "finalized": False},
        {"week": 14, "owner": "Make Kamaraca Great Again", "roster_id": "4",
         "matchup_id": 2, "points": 13.3, "proj": 85.0, "finalized": False},
    ]
    return pd.DataFrame(rows)


def test_live_week_uses_actual_scores_not_proj_hybrid():
    html = _render_weekly_highlights(_live_df(), 14)
    assert "103.5" not in html
    assert "73.7" not in html
    assert "90.0" not in html
    high = _card(html, "high")
    assert "20.5" in high
    assert "Leading Caleb's Casting Couch 15.1" in high
    low = _card(html, "low")
    assert "13.3" in low
    assert "Trailing Nunky Figgas 18.0" in low
    # No final-result wording while the week is still being played.
    assert "Beat " not in html
    assert "Lost to" not in html
    # Margins come from the live scores too: 20.5-15.1 and 18.0-13.3.
    assert "5.4<small>pt margin</small>" in _card(html, "blow")
    assert "4.7<small>pt margin</small>" in _card(html, "close")


def test_pregame_week_uses_projections_and_labels_them():
    df = _live_df()
    df["points"] = 0.0
    html = _render_weekly_highlights(df, 14)
    high = _card(html, "high")
    assert "103.5<small>proj</small>" in high
    assert "Projected to beat Caleb's Casting Couch 73.7" in high
    low = _card(html, "low")
    assert "Projected to lose to I love Riley 103.5" in low
    assert "pt margin · proj" in _card(html, "blow")
    assert "Lost to" not in html


def test_finalized_week_keeps_final_wording():
    df = _live_df()
    df["finalized"] = True
    html = _render_weekly_highlights(df, 14)
    assert "Beat Caleb's Casting Couch 15.1" in _card(html, "high")
    assert "Lost to Nunky Figgas 18.0" in _card(html, "low")
    assert "<small>proj</small>" not in html


def _desktop_hub_block():
    with open(os.path.join(_ROOT, "static", "dashboard.css"),
              encoding="utf-8") as fh:
        css = fh.read()
    start = css.index("Desktop/tablet hub preview header")
    end = css.index("@media (max-width: 1100px)", start)
    return css[start:end]


def test_desktop_hub_preview_header_is_compact():
    block = _desktop_hub_block()
    assert ".weekly-hub .m-espn-score-row" in block
    assert "grid-template-columns: 28px 1fr auto 1fr 28px" in block
    # Avatars, scores and team names stay pinned to the edges at full
    # column width: no cap/centring on the score or team rows.
    assert "max-width: 600px" not in block
    assert ".weekly-hub .m-espn-av" in block
    assert ".weekly-hub .m-espn-num { font-size: 24px; }" in block
    assert ".weekly-hub .m-head" in block
    # The desktop block must not hide the score row's centre H2H stack.
    assert ".m-espn-h2h { display: none; }" not in block
