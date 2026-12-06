"""Retrigger buttons for failed My Leagues loads (Kaedon, 2026-12-06).

Two dead ends are fixed:

- The Front Office board's incomplete-scan notices ("Could not check
  N of M leagues yet...") told the viewer to wait / check back with no
  way to act. Both variants (all-missed pfIncompleteHtml and the
  under-the-list notice in renderBoard) now carry a Retrigger button
  that re-runs the scan through __pfRefreshBoard's fresh fetch.
- A per-league Retry press could silently no-op: the click handler hid
  the button before schedule() confirmed anything, and schedule()
  dropped the press when the card was already queued/inflight. A
  manual press now forces a fresh fetch behind an inflight request
  (owner.forceAfter) and the button hides only on a confirmed queue.
  Server-rendered error leagues were not even summary cards (a bare
  "couldn't load" bar with no data-summary-retry element at all); they
  now render as hydratable cards with a visible Retry button.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text()

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _board_js():
    return APP_JS[APP_JS.index("Portfolio Front Office board + insights"):]


def _owner_js():
    return APP_JS.split("/* Portfolio cards: one generation owns requests")[1]


# ── Page-level: the Front Office board notices ─────────────────────


def test_both_incomplete_notice_variants_render_a_retrigger_button():
    board = _board_js()
    # All-missed variant (pfIncompleteHtml) and the under-the-list
    # variant (renderBoard, groups present) both embed the button.
    incomplete_fn = board.split("function pfIncompleteHtml")[1].split("\n  }")[0]
    assert "pfRetryBtnHtml()" in incomplete_fn
    assert "data-pf-board-retry" in board
    assert "Those leagues are still loading. ' + pfRetryBtnHtml()" in board
    # The button is a real button wired to the retrigger entry point.
    btn_fn = board.split("function pfRetryBtnHtml")[1].split("\n  }")[0]
    assert "<button type=\"button\"" in btn_fn
    assert "window.__pfRetryBoard" in btn_fn
    assert ">Retrigger</button>" in btn_fn


def test_retrigger_reruns_the_scan_fresh_not_a_reload():
    board = _board_js()
    retry_fn = board.split("window.__pfRetryBoard = function")[1].split("};")[0]
    # Checking state on the pressed button, then the same fresh-fetch
    # re-run the whole-page refresh uses (__pfMovesGo fetches
    # /api/portfolio-actions with cache:'no-store').
    assert "btn.disabled = true" in retry_fn
    assert "Checking" in retry_fn
    assert "window.__pfRefreshBoard()" in retry_fn
    assert "location.reload" not in retry_fn
    go_fn = board.split("function __pfMovesGo(attempt)")[1].split(
        "window.__pfBoardInit")[0]
    assert "cache: 'no-store'" in go_fn
    assert "/api/portfolio-actions" in go_fn


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_incomplete_html_button_is_clickable_and_retriggers_node(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node not available")
    board = _board_js()
    btn_fn = board[board.index("function pfRetryBtnHtml"):]
    btn_fn = btn_fn[:btn_fn.index("\n  }") + 4]
    inc_fn = board[board.index("function pfIncompleteHtml"):]
    inc_fn = inc_fn[:inc_fn.index("\n  }") + 4]
    retry_fn = board[board.index("window.__pfRetryBoard = function"):]
    retry_fn = retry_fn[:retry_fn.index("};") + 2]
    script = (
        "var calls = 0;\n"
        "var window = { __pfRefreshBoard: function () { calls++; } };\n"
        + btn_fn + "\n" + inc_fn + "\n" + retry_fn + "\n"
        "var html = pfIncompleteHtml({ scanned: 5, total: 11 });\n"
        "if (!html.includes('Could not check 6 of 11 leagues yet.')) process.exit(3);\n"
        "if (!html.includes('data-pf-board-retry')) process.exit(4);\n"
        "if (!html.includes('>Retrigger</button>')) process.exit(5);\n"
        "var btn = { disabled: false, textContent: 'Retrigger' };\n"
        "window.__pfRetryBoard(btn);\n"
        "if (calls !== 1) process.exit(6);\n"
        "if (!btn.disabled || btn.textContent !== 'Checking…') process.exit(7);\n"
        "process.exit(0);\n"
    )
    fp = tmp_path / "retrigger_harness.js"
    fp.write_text(script)
    res = subprocess.run(["node", str(fp)], capture_output=True, text=True,
                         timeout=8)
    assert res.returncode == 0, res.stderr


# ── Per-league: portfolio card Retry ───────────────────────────────


def test_manual_retry_forces_fresh_fetch_behind_inflight():
    owner = _owner_js()
    schedule = owner.split(
        "function schedule(owner, card, delay, reset, tracker)")[1]
    schedule = schedule.split("function applyCard")[0]
    # The manual flag is consumed and, behind an inflight request,
    # marks a forced re-queue instead of being dropped.
    assert "card._pfForceRetry" in schedule
    assert "owner.forceAfter[key] = true" in schedule
    # schedule() now reports whether a fetch is actually covered.
    assert "return true" in schedule and "return false" in schedule
    # requestCard's settle path performs the forced re-queue.
    request = owner.split("function requestCard(owner, item)")[1]
    request = request.split("function pump(owner)")[0]
    assert "delete owner.forceAfter[key]" in request
    assert "owner.queue.push({ card: card })" in request
    # Trackers of the forced press do not fire on the stale settle.
    fire = owner.split("function fireTrackers(owner, key, result)")[1]
    fire = fire.split("function schedule")[0]
    assert "owner.forceAfter" in fire


def test_retry_click_hides_button_only_after_confirmed_schedule():
    owner = _owner_js()
    start = owner.index("[data-summary-retry],[data-matchup-retry]")
    handler = owner[start:start + 2600]
    assert "card._pfForceRetry = true;" in handler
    assert ("if (schedule(owner, card, 0, true, settleCardModal)) "
            "button.hidden = true;") in handler
    # The old unconditional hide-before-schedule is gone from the handler.
    assert handler.index("button.hidden = true") > handler.index(
        "schedule(owner, card, 0, true, settleCardModal)")


def test_error_league_renders_hydratable_card_with_visible_retry():
    from app import app, build_portfolio_body

    lg = {
        "league_id": "E1", "name": "Broken League", "platform": "sleeper",
        "season": 2026, "wins": 0, "losses": 0, "ties": 0, "record": "0-0",
        "rank": "?", "total_teams": 10, "pf": 0.0, "total_value": 0.0,
        "all_players": {}, "streak": [], "urgency": 0, "pos_user_vals": {},
        "pos_league_avgs": {}, "pos_user_pctile": {}, "pos_user_rank": {},
        "offseason": False, "team_name": "", "is_favorite": False,
        "error": True,
    }
    with app.test_request_context("/"):
        html = build_portfolio_body(
            "kaedon", [lg], [lg], 2026, num_leagues=1, holdings=[],
            nfl_exposure=[], cross_pos={}, total_wins=0, total_losses=0,
            total_ties=0, current_week=9,
        )
    card = html.split("data-lg-key='sleeper:E1'", 1)[1][:2000]
    # A real summary card the scheduler can pick up, with the stats slot
    # renderSummary writes into and a Retry button that starts visible
    # (this league is already in the failed state).
    assert "data-summary-card" in html.split("data-lg-key='sleeper:E1'")[0][-200:]
    assert "data-summary-stats" in card
    assert "data-summary-retry>Retry</button>" in card
    assert "data-summary-retry hidden" not in card
    assert "couldn’t load" in card
