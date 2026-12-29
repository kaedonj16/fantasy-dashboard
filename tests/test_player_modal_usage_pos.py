"""Position-dependent usage/role sections (2026-10-14).

Kaedon, looking at Jahmyr Gibbs' Team tab: "for all usage/role sections,
it should be pos dependent, like why is a rb showing target info in the
usage." The Usage by Week card charted targets for every position. Now
the metric follows the position (RB touches, QB pass attempts, WR/TE
targets) with a fallback through the other series when the position's
own metric is missing, and the Overview Role card gains a per-game usage
line for RBs (touches) and QBs (pass attempts). The weekly series
therefore carries carries/touches/pass_att alongside targets.

The Team tab summary strip (pm-team-strip) was removed entirely
(2026-12-28): the Team tab now starts with the team header block.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def test_usage_card_metric_follows_position():
    assert "pos === 'RB' ? 'touches' : pos === 'QB' ? 'pass_att' : 'targets'" in JS
    assert "{ key: 'touches', noun: 'Touches', low: 'touches', sing: 'touch' }" in JS
    assert "{ key: 'pass_att', noun: 'Pass attempts', low: 'pass attempts', sing: 'pass attempt' }" in JS
    # The title stands alone ("Usage by Week"); the summary cells render
    # the picked metric's noun, never a fixed "targets".
    assert "Usage by Week" in JS
    assert "${_metric.noun}, last ${_last3.length}" in JS
    assert "${_metric.sing}${_hi.v === 1 ? '' : 's'}" in JS


def test_usage_card_falls_back_when_position_metric_missing():
    # An RB series with no touches still renders (on targets/carries)
    # instead of an empty card.
    assert "if (!_mvals.some(v => v != null))" in JS
    assert "for (const m of _metricDefs)" in JS


def test_focus_weekly_mapping_carries_all_metrics():
    assert ("touches: p.touches, pass_att: p.pass_att" in JS
            or "touches: p.touches" in JS)
    assert "carries: p.carries" in JS


def test_role_card_usage_line_by_position():
    assert "<span>Touches / game</span>" in JS
    assert "<span>Pass att / game</span>" in JS
    # RB touches = carries + targets from the game logs themselves.
    assert "(_nv(s.rush_att) || 0) + (_nv(s.rec_tgt) || 0)" in JS


def test_team_summary_strip_is_gone():
    # Removed 2026-12-28: no strip markup, builder, or CSS in the Team
    # tab; the Stats tab strip (pm-stats-strip / pm-strip-cell) stays.
    assert "pm-team-strip" not in JS
    assert "pm-team-strip" not in CSS
    assert "teamStrip" not in JS
    assert "_tsCells" not in JS
    assert "pm-stats-strip" in CSS
    assert "pm-strip-cell" in CSS


def test_paired_rows_stretch_to_equal_height():
    # Rework (Kaedon, 2026-12-18): every paired row stretches to equal
    # height and each card's content distributes to fill it, instead of
    # the old right-side stack that left the heights to chance. The
    # second row pairs Week by Week with the position card.
    assert "pm-team-pair2" in JS and ".pm-team-pair2 {" in CSS
    pair_rule = CSS[CSS.find(".pm-team-pair { display: grid;"):]
    pair_rule = pair_rule[:pair_rule.find("}")]
    assert "align-items: stretch" in pair_rule
    assert ".pm-pair-room .pm-troom-row { flex: 1; }" in CSS
    assert ".pm-pair-usage .pm-recent-track { flex: 1; height: auto; min-height: 104px; }" in CSS
    assert ".pm-wbw-rows { display: flex; flex-direction: column; flex: 1; }" in CSS


def test_situational_card_lives_in_second_row_and_stays_hidden_without_data():
    assert 'pm-team-pair-card pm-pair-situational" hidden' in JS
    assert 'class="pm-usage-bars-wrap"' in JS
    # The room card no longer carries the situational wrap.
    room_card = JS[JS.find('pm-team-pair-card pm-pair-room'):]
    room_card = room_card[:room_card.find('pm-team-note')]
    assert "pm-usage-bars-wrap" not in room_card
    # The loader unhides the card only when bars actually render; with
    # no data the Week by Week card takes the full second row.
    assert "container.closest('.pm-pair-situational')" in JS
    assert "card.hidden = false" in JS
    assert "row.classList.add('pm-team-pair-solo')" in JS


def test_week_by_week_card_shows_last_three_weeks():
    # Week by Week is its own card in the second paired row: last 3
    # played weeks only, one compact line per week, position-shaped:
    # RB car/tgt/touch, QB att/rush, WR/TE tgt (plus carries when a week
    # actually has one), snap % last.
    assert "Week by Week" in JS
    assert "pm-pair-wbw" in JS and ".pm-wbw-rows {" in CSS
    assert "_fw.slice(-3).reverse()" in JS
    assert "pm-wk-grid" not in JS and ".pm-wk-grid {" not in CSS
    assert "parts.push(`${p.carries} car`)" in JS
    assert "parts.push(`${p.targets} tgt`)" in JS
    assert "parts.push(`${p.touches} touch`)" in JS
    assert "parts.push(`${p.pass_att} att`)" in JS
    assert "parts.push(`${p.carries} rush`)" in JS
    assert "Number(p.carries) > 0" in JS
    # The dotted snap summary row stays gone; the breakout tab's own
    # snap chart is untouched.
    assert "<span>Snap share by week</span>" not in JS
    assert "'Snap share by week'" in JS


def test_weekly_series_payload_includes_pos_metrics(monkeypatch):
    from dashboard_services import breakout_api

    rows = [
        {"week": 1, "snap_pct": 74.0, "snaps": 55, "team_snaps": 74,
         "targets": 5, "carries": 22, "touches": 27, "pass_att": 0},
        {"week": 2, "snap_pct": 83.1, "snaps": 61, "team_snaps": 73,
         "targets": 8, "carries": 18, "touches": 26, "pass_att": 0},
    ]
    monkeypatch.setattr(
        "data_building.weekly_metrics.get_player_weekly_series",
        lambda pid, season: rows,
    )
    out = breakout_api._weekly_series_for_payload("9221", 2026)
    assert out[0]["touches"] == 27 and out[0]["carries"] == 22
    assert out[1]["touches"] == 26 and out[1]["pass_att"] == 0
    assert out[0]["targets"] == 5  # targets still present for WR/TE cards
