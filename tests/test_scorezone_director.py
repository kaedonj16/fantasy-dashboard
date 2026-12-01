"""ScoreZone Director: auto-selection of the shown NFL game by lineup relevance.

The decision logic (priority order, situation multipliers, fantasy-clutch
boost, drive keys, scoring-play detection, league counts) is exercised against
the REAL shipped functions in static/scorezone.js via
tests/scorezone_director_harness.mjs. Source-level checks pin the wiring
contract: the control card mounts in _render, evaluation runs after applied
payloads, the board foot sits between the board and the Box score button, and
Director UI copy carries no em dashes.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RZ = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def test_director_harness_passes():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS director harness")
    harness = ROOT / "tests" / "scorezone_director_harness.mjs"
    result = subprocess.run(
        [node, str(harness)], capture_output=True, text=True, cwd=str(ROOT)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "scorezone_director_harness: PASS" in result.stdout


def test_director_control_card_mounts_and_modes_labelled():
    assert "_dirControlHtml()" in RZ
    # The only visible text on the control card is the title and mode labels.
    assert "['mine', 'My Team'], ['follow', 'Follow'], ['clutch', 'Clutch Time']" in RZ
    assert 'id="rz-dir-toggle"' in RZ
    assert 'id="rz-dir-pin"' in RZ and 'id="rz-dir-pause"' in RZ
    assert 'id="rz-dir-alerts"' in RZ


def _css_rule(selector):
    """Body of the first top-level rule for ``selector`` in dashboard.css."""
    start = CSS.index(selector + " {")
    end = CSS.index("}", start)
    return CSS[start:end]


def test_director_bar_has_title_row_and_two_row_structure():
    fn = RZ[RZ.index("function _dirControlHtml()"):]
    fn = fn[: fn.index("function _dirWireControls")]
    # Title row first: DIRECTOR label, then the actions cluster (icon-only
    # Pin / Pause / Alerts plus the toggle) inside the head row.
    assert '<span class="rz-dir-title">Director</span>' in fn
    head = fn[fn.index('class="rz-dir-head"'): fn.index('class="rz-dir-modes"')]
    for frag in ('id="rz-dir-pin"', 'id="rz-dir-pause"',
                 'id="rz-dir-alerts"', 'id="rz-dir-toggle"'):
        assert frag in head, frag
    # The segmented control is its own row: nothing but mode buttons in it,
    # so no icon button can sit inside or over the pill.
    modes = fn[fn.index('class="rz-dir-modes"'):]
    assert "rz-dir-iconbtn" not in modes and "rz-dir-switch" not in modes
    # Mode buttons are generated from the 3-entry modes array, one per mode.
    assert "data-dir-mode=" in modes
    assert "'mine', 'My Team'" in fn and "'follow', 'Follow'" in fn
    assert "'clutch', 'Clutch Time'" in fn
    # Title uses the page's small section-label grammar (Moments label).
    title = _css_rule(".rz-dir-title")
    for frag in ("font-size: 11px", "font-weight: 800",
                 "letter-spacing: .07em", "text-transform: uppercase"):
        assert frag in title, frag


def test_director_bar_matches_sibling_card_gutter():
    # The scope toggle is the reference card: 14px side insets. The Director
    # bar must share that gutter instead of running edge-to-edge inside the
    # unpadded .rz-content container.
    assert "margin: 14px 14px 0" in _css_rule(".rz-scope-toggle")
    card = _css_rule(".rz-dir-card")
    assert "margin: 10px 14px 0" in card
    assert "box-sizing: border-box" in card
    assert "border-radius: var(--radius)" in card
    # Segmented control spans the card's full inner width in equal thirds.
    modes = _css_rule(".rz-dir-modes")
    assert "width: 100%" in modes and "box-sizing: border-box" in modes
    mode = _css_rule(".rz-dir-mode")
    assert "flex: 1 1 0" in mode and "min-width: 0" in mode
    # Flex children in the head row cannot be squeezed into the pill's space.
    actions = _css_rule(".rz-dir-actions")
    assert "flex: 0 0 auto" in actions
    iconbtn = _css_rule(".rz-dir-iconbtn")
    assert "flex: 0 0 auto" in iconbtn


def test_director_settle_gate_counts_bench_players():
    # Bug: settling was gated on _playersLeft, which counts starters only
    # (_sideCounts iterates matchup.starters), so Director settled and
    # parked on an ended game while a bench player was still live.
    assert "var allFinal = _dirRelevantFinal(ctxs);" in RZ
    gate = RZ[RZ.index("function _dirRelevantFinal"):]
    gate = gate[: gate.index("\n  }", gate.index("return any;")) + 4]
    assert "myStarters.concat(ctxs[i].myBench)" in gate
    assert "_playerGameState(pids[j]).type" in gate


def test_director_settle_target_never_prefers_final_over_live():
    # The settle picker used to score finals and live games in one pool
    # (diff*10 + 1 for finals), so a tight final beat a live game.
    fn = RZ[RZ.index("function _dirClosestFinish"):]
    fn = fn[: fn.index("function _dirTick")]
    assert "['live', 'final'].forEach(function(pass)" in fn
    assert "diff * 10" not in fn


def test_director_controls_use_single_delegated_click_handler():
    # Bug: _dirSyncBanner/_dirSyncLog re-ran per-node wiring on every sync,
    # stacking click listeners on the toggle so a tap flipped state once
    # per listener (an even count read as "nothing happens"). Controls are
    # now delegated once on the persistent root.
    assert "root.addEventListener('click', _dirOnClick)" in RZ
    assert "if (_dirDelegated) return;" in RZ
    wire = RZ[RZ.index("function _dirWireControls"):]
    wire = wire[: wire.index("function _dirOnClick")]
    assert "addEventListener('click', function" not in wire
    assert "querySelector('#rz-dir-toggle')" not in wire


def test_director_bench_tier_gate():
    # Kaedon's rule: bench games are eligible only when no starter game is
    # live. Selection, the scoring-play interrupt, and On deck all read the
    # tiered view; a bench scoring play can never interrupt a starter game.
    assert "function _dirActiveView(meta)" in RZ
    assert "tier: role === 'bench' ? 'bench' : 'starter'" in RZ
    ev = RZ[RZ.index("function _dirEvaluate"):]
    ev = ev[: ev.index("function _dirClosestFinish")]
    assert "var view = _dirActiveView(meta);" in ev
    assert "var best = _dirBest(view);" in ev
    assert "view[gid]" in ev  # interrupt is tier-gated too
    assert "meta[cur] && !view[cur]" in ev  # bench game on screen hands off


def test_director_toggle_has_44px_tap_target():
    # The visible switch is 40x22; a pseudo-element band grows the tap
    # target to 44px tall without changing the visual.
    after = _css_rule(".rz-dir-switch::after")
    assert "inset: -11px -2px" in after


def test_director_evaluates_on_applied_payloads_and_ticks():
    # League refresh path and My Leagues stream completion both evaluate.
    assert RZ.count("_dirEvaluate();") >= 2
    # The 1s page tick drives the countdown / freeze state.
    assert "_dirTick();" in RZ


def test_director_board_foot_sits_before_boxscore_button():
    # Shared-renderer path: board, then Director foot, then Box score button.
    assert "+ _dirBoardFootHtml(g) + _boxScoreButtonHtml() + _stickyBarHtml(g)" in RZ
    # CSS keeps the button's board inset when the foot is its sibling.
    assert ".rz-nfl-board + .rz-dir-foot + .rz-boxscore-btn" in CSS


def test_director_banner_is_overlay_with_eased_transition():
    assert 'class="rz-dir-banner" id="rz-dir-banner"' in RZ
    assert ".rz-dir-banner-anchor { position: relative; height: 0; z-index: 10; }" in CSS
    assert "pointer-events: none;" in CSS  # click-through anchor container
    assert "@media (prefers-reduced-motion: reduce)" in CSS


def test_director_ui_copy_has_no_em_dash():
    start = RZ.index("// ── ScoreZone Director")
    end = RZ.index("function _dirBoardFootHtml", start)
    block = RZ[start:end]
    # Strip comment lines: copy rules bind UI strings, not code comments.
    ui = "\n".join(
        line for line in block.splitlines()
        if not line.strip().startswith("//")
    )
    assert "—" not in ui


# ── Residual fixes: real drive ids, watchlist Follow coverage, league counts ──

def test_espn_extractor_stamps_real_drive_id():
    """Drive objects in a real ESPN summary payload carry an ``id`` (shape
    captured live from event 401873087, 2026-11-29: drive id "4018730871",
    plays with id/sequenceNumber/text/clock/period/start/end). Every emitted
    row from that drive must carry it; a drive without an id stamps nothing.
    """
    pytest.importorskip("flask")
    from utils.scorezone import extract_espn_pbp_plays

    payload = {
        "drives": {
            "previous": [
                {
                    "id": "4018730871",
                    "team": {"id": "4", "abbreviation": "CIN"},
                    "plays": [
                        {
                            "id": "40187308763",
                            "sequenceNumber": "6300",
                            "text": "PENALTY on CIN-D.Fairchild, False Start, "
                                    "5 yards, enforced at CIN 28 - No Play.",
                            "type": {"id": "8", "text": "Penalty"},
                            "scoringPlay": False,
                            "clock": {"displayValue": "14:54"},
                            "period": {"number": 1},
                            "start": {"down": 1, "distance": 10,
                                      "possessionText": "CIN 28"},
                            "end": {"possessionText": "CIN 23"},
                        },
                    ],
                },
                {
                    "team": {"id": "4", "abbreviation": "CIN"},
                    "plays": [
                        {
                            "id": "40187308799",
                            "sequenceNumber": "9900",
                            "text": "PENALTY on CIN, Illegal Formation, "
                                    "5 yards, enforced at CIN 23 - No Play.",
                            "type": {"id": "8", "text": "Penalty"},
                            "scoringPlay": False,
                            "clock": {"displayValue": "14:40"},
                            "period": {"number": 1},
                            "start": {"down": 1, "distance": 15,
                                      "possessionText": "CIN 23"},
                            "end": {"possessionText": "CIN 18"},
                        },
                    ],
                },
            ],
        },
    }
    plays = extract_espn_pbp_plays(payload, "20261129_CIN@NO")
    by_seq = {str(p["seq"]): p for p in plays}
    assert by_seq["6300"]["drive_id"] == "4018730871"
    assert "drive_id" not in by_seq["9900"]


@pytest.fixture()
def app_mod():
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    import app

    return app


def _watchlist_env(monkeypatch, app_mod, rows, players, espn_lookup=None):
    import dashboard_services.api as api
    import routes.watchlist_bp as wl

    monkeypatch.setattr(wl, "_user_key", lambda: "acct:42")
    monkeypatch.setattr(wl, "_rows_for", lambda uk: rows)
    monkeypatch.setattr(api, "get_nfl_players", lambda: players)
    monkeypatch.setattr(api, "get_nfl_scores_for_date", lambda *a, **k: {})
    monkeypatch.setattr(api, "build_team_game_lookup", lambda body: {})
    monkeypatch.setattr(
        app_mod, "_rz_espn_team_game",
        lambda season, week: (espn_lookup or {}, "fresh"),
    )


_BUF_GAME = {
    "name": "Josh Allen", "pos": "QB", "team": "BUF",
    "game_id": "20261129_BUF@MIA", "game_status": "Live", "game_code": "1",
    "game_clock": "7:42", "game_quarter": "3", "home": "MIA", "away": "BUF",
    "home_pts": "17", "away_pts": "24", "game_time_epoch": 1796000000,
    "injury_status": "",
}


def test_watchlist_delta_maps_team_to_payload_game(app_mod, monkeypatch):
    _watchlist_env(
        monkeypatch, app_mod,
        rows=[{"player_id": "w1", "name": "", "position": "", "team": ""}],
        players={"w1": {"full_name": "Watch Guy", "position": "WR",
                        "team": "BUF"}},
    )
    buf_row = {
        "game_id": "20261129_BUF@MIA", "away": "BUF", "home": "MIA",
        "away_pts": "24", "home_pts": "17", "game_status": "Live",
        "game_code": "1", "game_clock": "7:42", "game_quarter": "3",
        "game_time_epoch": 1796000000,
    }
    entries, game_rows, fp = app_mod._rz_director_watchlist_delta(
        {"p1": dict(_BUF_GAME)}, {"20261129_BUF@MIA": buf_row}, 2026, 12
    )
    assert entries["w1"]["game_id"] == "20261129_BUF@MIA"
    assert entries["w1"]["team"] == "BUF"
    assert entries["w1"]["watchlist"] is True
    assert fp  # fingerprint present so etags fold the stamp in
    # The game is already in the payload via p1, so no new games row is owed.
    assert game_rows == {}


def test_watchlist_delta_uses_scoreboard_for_uncovered_team(app_mod, monkeypatch):
    espn_game = {
        "gameID": "20261129_KC@DEN", "gameStatus": "Live",
        "gameStatusCode": "1", "gameClock": "3:05",
        "lineScore": {"period": "4"}, "home": "DEN", "away": "KC",
        "homePts": "20", "awayPts": "23", "gameTime_epoch": 1796000000,
    }
    _watchlist_env(
        monkeypatch, app_mod,
        rows=[{"player_id": "w2", "name": "", "position": "", "team": ""}],
        players={"w2": {"full_name": "Chief Guy", "position": "RB",
                        "team": "KC"}},
        espn_lookup={"KC": espn_game},
    )
    entries, game_rows, _fp = app_mod._rz_director_watchlist_delta(
        {"p1": dict(_BUF_GAME)}, {}, 2026, 12
    )
    assert entries["w2"]["game_id"] == "20261129_KC@DEN"
    # A game the payload never carried gets a games row built for it.
    assert game_rows["20261129_KC@DEN"]["home"] == "DEN"


def test_watchlist_delta_excludes_bye_and_unresolvable(app_mod, monkeypatch):
    _watchlist_env(
        monkeypatch, app_mod,
        rows=[
            {"player_id": "w3", "name": "", "position": "", "team": ""},
            {"player_id": "ghost", "name": "", "position": "", "team": ""},
        ],
        players={"w3": {"full_name": "Bye Guy", "position": "WR",
                        "team": "NYJ"}},
    )
    entries, game_rows, fp = app_mod._rz_director_watchlist_delta(
        {"p1": dict(_BUF_GAME)}, {}, 2026, 12
    )
    assert entries == {} and game_rows == {} and fp == ""


def test_watchlist_delta_signed_out_is_empty(app_mod, monkeypatch):
    import routes.watchlist_bp as wl

    monkeypatch.setattr(wl, "_user_key", lambda: None)
    entries, game_rows, fp = app_mod._rz_director_watchlist_delta(
        {"p1": dict(_BUF_GAME)}, {}, 2026, 12
    )
    assert entries == {} and game_rows == {} and fp == ""


def test_peek_league_counts_reads_fresh_aggregate_only(app_mod, monkeypatch):
    import time as _time

    payload = {
        "viewer_roster_ids": ["0:r1", "1:r9"],
        "rosters": [
            {"roster_id": "0:r1", "starters": ["pA", "pB"]},
            {"roster_id": "1:r9", "starters": ["pA"]},
            {"roster_id": "0:rX", "starters": ["pA", "pZ"]},
        ],
    }
    key = ("acct:42", "sleeper", 2026, "lg", 12)
    monkeypatch.setattr(
        app_mod, "_RZ_USER_CACHE", {key: (_time.time() + 60, '"e"', payload)}
    )
    with app_mod.app.test_request_context("/scorezone"):
        from flask import session

        session["account_id"] = 42
        counts = app_mod._rz_peek_league_counts(2026, 12)
    assert counts == {"pA": 2, "pB": 1}

    # A stale aggregate is not a source: peek returns None rather than
    # serving old counts (and never builds a fresh one).
    monkeypatch.setattr(
        app_mod, "_RZ_USER_CACHE", {key: (_time.time() - 1, '"e"', payload)}
    )
    with app_mod.app.test_request_context("/scorezone"):
        from flask import session

        session["account_id"] = 42
        assert app_mod._rz_peek_league_counts(2026, 12) is None
