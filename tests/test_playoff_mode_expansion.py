"""Playoff-mode expansion: bracket path, bye feeding matchup, deadline
suppression, waiver framing, assistant title path, start/sit tiebreak.

Behavioral tests run the real pure helpers (utils.standings bracket
math, utils.start_sit tiebreak, the Front Office deadline gate exec'd
out of its module); the surface wiring is pinned with source contracts
in the same style as the other playoff-odds suites.
"""

import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
DASH_PY = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(
    encoding="utf-8"
)
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
FO_PY = (ROOT / "dashboard_services" / "ai" / "front_office_report.py").read_text(
    encoding="utf-8"
)
RENDERER_PY = (ROOT / "dashboard_services" / "ai" / "renderer.py").read_text(
    encoding="utf-8"
)
EVIDENCE_PY = (ROOT / "dashboard_services" / "assistant" / "evidence.py").read_text(
    encoding="utf-8"
)
COMPOSE_PY = (ROOT / "dashboard_services" / "assistant" / "compose.py").read_text(
    encoding="utf-8"
)
WAIVER_BP_PY = (ROOT / "routes" / "waiver_bp.py").read_text(encoding="utf-8")

from utils.standings import (  # noqa: E402
    bracket_next_step,
    bracket_round_name,
    build_full_bracket,
)
from utils.start_sit import playoff_tiebreak_flip  # noqa: E402

BRACKET = build_full_bracket([1, 2, 3, 4, 5, 6])


# ---------------------------------------------------------------------------
# Bracket next step: win-and-advance and the bye feeding game
# ---------------------------------------------------------------------------

def test_non_bye_team_win_and_advance():
    step = bracket_next_step(BRACKET, 3)
    assert step["is_bye"] is False
    assert step["current_round"] == 1
    assert step["next_round"] == 2
    # Seed 3 wins round 1 and meets seed 2, a direct slot in round 2.
    assert step["next_opponent_rid"] == "2"
    assert step["feeding_match"] is None


def test_bye_team_gets_feeding_match():
    step = bracket_next_step(BRACKET, 1)
    assert step["is_bye"] is True
    assert step["current_round"] == 2
    feed = step["feeding_match"]
    assert feed is not None
    assert {feed["t1"], feed["t2"]} == {4, 5}


def test_bracket_cannot_determine_returns_none():
    assert bracket_next_step(BRACKET, 99) is None
    assert bracket_next_step([], 1) is None
    assert bracket_next_step(None, 1) is None
    assert bracket_next_step(BRACKET, None) is None


def test_round_names_come_from_bracket_shape():
    assert bracket_round_name(3, 3) == "Final"
    assert bracket_round_name(2, 3) == "Semifinal"
    assert bracket_round_name(1, 3) == "Quarterfinal"
    assert bracket_round_name(9, 3) == ""


def test_dashboard_bye_and_advance_wiring():
    assert "bracket_next_step as _bns_dash" in DASH_PY
    assert "_dash_bye_feeding" in DASH_PY
    assert '"Your next opponent: winner faces you"' in DASH_PY
    assert '"Winner faces {_label_dash}"' in DASH_PY
    # The feeding game renders through the same slide call as the
    # viewer's own matchup (the direct render_matchup_slide preview
    # assignment the one-win-sim pins require, with the shared helper
    # wrapping that identical call), never a one-off card.
    assert "_render_dash_slide(_feed_mu)" in DASH_PY
    assert "_dash_preview_slide = render_matchup_slide" in DASH_PY
    assert "def _render_dash_slide(_m):" in DASH_PY


# ---------------------------------------------------------------------------
# Playoff Path in playoffs: bracket path replaces clinch math
# ---------------------------------------------------------------------------

def test_playoff_path_bracket_mode_wiring():
    assert '"bracket_path": _bracket_path' in APP_PY
    assert "scen.bracket_path" in APP_JS
    assert "function _renderBracketPath(bp)" in APP_JS
    # The regular path still removes itself when there is no bracket
    # path to show (fallback unchanged).
    assert "oddsData.is_complete || !scen || !scen.show" in APP_JS


# ---------------------------------------------------------------------------
# Trade deadline suppression beyond Front Office (shared helper)
# ---------------------------------------------------------------------------

def _load_deadline_gate():
    start = FO_PY.index("def _trade_deadline_passed")
    end = FO_PY.index("\n\ndef ", start)
    ns = {}
    exec(FO_PY[start:end], ns)
    return ns["_trade_deadline_passed"]


DEADLINE = _load_deadline_gate()


def test_deadline_gate_semantics():
    passed = {"current_week": 15,
              "league_settings": {"trade_deadline": 11}, "league": {}}
    assert DEADLINE(passed) is True
    before = {"current_week": 10,
              "league_settings": {"trade_deadline": 11}, "league": {}}
    assert DEADLINE(before) is False
    # No deadline on file is never a passed deadline.
    unset = {"current_week": 15, "league_settings": {}, "league": {}}
    assert DEADLINE(unset) is False
    ts = {"current_week": 3,
          "league_settings": {"trade_deadline_ts": int(time.time()) - 60},
          "league": {}}
    assert DEADLINE(ts) is True


def test_deadline_gate_reused_not_duplicated():
    # Next Steps trade actions and the losing-streak trade card gate on
    # the Front Office helper; the AI trade suggestions renderer too.
    assert "_trade_deadline_passed as _ns_deadline_passed" in APP_PY
    assert "_trade_deadline_passed as _ls_deadline_passed" in APP_PY
    assert "_trade_deadline_passed as _ts_deadline_passed" in RENDERER_PY
    # No second implementation of the deadline read anywhere in app.py.
    assert APP_PY.count("def _trade_deadline_passed") == 0


# ---------------------------------------------------------------------------
# Assistant: title path leads in playoffs
# ---------------------------------------------------------------------------

def test_assistant_title_path_wiring():
    assert 'me["title_pct"]' in EVIDENCE_PY
    assert 'pack["playoffs_started"]' in EVIDENCE_PY
    assert '"Your title odds (%)"' in COMPOSE_PY
    assert '"Odds to reach the final (%)"' in COMPOSE_PY
    assert "_title_mode" in COMPOSE_PY


# ---------------------------------------------------------------------------
# Waiver framing in playoffs
# ---------------------------------------------------------------------------

def test_waiver_playoff_framing_wiring():
    # Candidates API: unchosen horizon defaults to this_week in
    # playoff mode; an explicit choice is respected.
    assert "_playoff_mode" in WAIVER_BP_PY
    assert 'horizon = "this_week"' in WAIVER_BP_PY
    assert "_horizon_explicit" in WAIVER_BP_PY
    # Next Steps + Waiver Targets card: playoff-run wording, and the
    # redraft-only stash filter (dynasty keeps its stashes).
    assert '_wv_horizon = "the playoff run" if _wv_playoffs else "the next 4 weeks"' in APP_PY
    assert APP_PY.count('r.get("outcome") != "stash"') == 2
    assert "_wv_playoffs and _league_is_redraft(ctx)" in APP_PY


# ---------------------------------------------------------------------------
# Start/sit playoff tiebreak
# ---------------------------------------------------------------------------

def _row(lo, hi):
    return {"likely_range": (lo, hi), "proj_pts": 12.0}


def test_tiebreak_favourite_leans_floor():
    a, b = _row(10.0, 20.0), _row(12.0, 18.0)
    # Close call, favourite: b's floor (12) beats a's (10) -> flip.
    assert playoff_tiebreak_flip(a, b, favourite=True, win_prob=0.50) is True
    # Same pair as an underdog leans ceiling: b's 18 < a's 20 -> hold.
    assert playoff_tiebreak_flip(a, b, favourite=False, win_prob=0.50) is False


def test_tiebreak_underdog_leans_ceiling():
    a, b = _row(12.0, 18.0), _row(10.0, 21.0)
    assert playoff_tiebreak_flip(a, b, favourite=False, win_prob=0.45) is True
    assert playoff_tiebreak_flip(a, b, favourite=True, win_prob=0.45) is False


def test_tiebreak_never_overrides_a_clear_gap():
    a, b = _row(5.0, 25.0), _row(15.0, 30.0)
    assert playoff_tiebreak_flip(a, b, favourite=True, win_prob=0.85) is False
    assert playoff_tiebreak_flip(a, b, favourite=False, win_prob=0.15) is False
    # Band edges are inclusive, just outside is not a close call.
    assert playoff_tiebreak_flip(a, b, favourite=True, win_prob=0.60) is True
    assert playoff_tiebreak_flip(a, b, favourite=True, win_prob=0.61) is False
    assert playoff_tiebreak_flip(a, b, favourite=True, win_prob=0.39) is False


def test_tiebreak_missing_signal_means_no_flip():
    assert playoff_tiebreak_flip({}, {"likely_range": (1, 2)},
                                 favourite=True, win_prob=0.5) is False
    assert playoff_tiebreak_flip(_row(1, 2), _row(3, 4),
                                 favourite=True, win_prob=None) is False


def test_tiebreak_wired_before_start_flags():
    assert "playoff_tiebreak_flip as _tb_flip" in APP_PY
    assert '"playoff_tiebreak"' in APP_PY
    # The swap happens in the sort loop, ahead of flex seating and the
    # optimal-lineup build, so every surface reads the same order.
    tb_at = APP_PY.index("playoff_tiebreak_flip as _tb_flip")
    flex_at = APP_PY.index("_apply_q_flex_safeguard", tb_at)
    assert tb_at < flex_at
