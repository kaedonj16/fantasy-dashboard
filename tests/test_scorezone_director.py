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


def test_director_possession_reasons_name_team_not_player():
    # Possession is a team situation: the reason must read "BUF has the
    # ball" / "BUF in the red zone" (sit.poss as subject), never claim
    # the player himself has the ball. Both scorers carry the fix; the
    # DEF branch (the defense unit itself) is unchanged.
    assert RZ.count("sit.poss + ' has the ball'") == 2
    assert RZ.count("sit.poss + ' in the red zone'") == 2
    assert "nm + ' has the ball'" not in RZ
    assert "nm + ' in the red zone'" not in RZ
    assert RZ.count("nm + ' on defense'") == 2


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
    # Compact header: the Director card is gone. _dirControlHtml renders a
    # slim control row (DIRECTOR label + toggle, Settings button) and, when
    # open, the Settings popover holding the Director section.
    fn = RZ[RZ.index("function _dirControlHtml()"):]
    fn = fn[: fn.index("function _dirWireControls")]
    assert '<span class="rz-dir-title">Director</span>' in fn
    row = fn[fn.index('class="rz-ctrl-row"'): fn.index("_settingsPopoverHtml()")]
    assert 'id="rz-dir-toggle"' in row
    assert 'id="rz-settings-btn"' in row
    # No Alerts bell and no Director settings on the row itself.
    for frag in ('id="rz-dir-pin"', 'id="rz-dir-pause"',
                 'id="rz-dir-alerts"', "data-dir-mode="):
        assert frag not in row, frag
    # The popover's Director section carries modes + Pin / Pause / Alerts.
    pop = fn[fn.index("function _settingsPopoverHtml()"):]
    for frag in ('id="rz-dir-pin"', 'id="rz-dir-pause"', 'id="rz-dir-alerts"'):
        assert frag in pop, frag
    modes = pop[pop.index('class="rz-dir-modes"'):]
    assert "rz-dir-switch" not in modes
    assert "data-dir-mode=" in modes
    assert "'mine', 'My Team'" in pop and "'follow', 'Follow'" in pop
    assert "'clutch', 'Clutch Time'" in pop
    # Director section is inert while the outside toggle is off.
    assert "' disabled'" in pop
    # Title uses the page's small section-label grammar (Moments label).
    title = _css_rule(".rz-dir-title")
    for frag in ("font-size: 11px", "font-weight: 800",
                 "letter-spacing: .07em", "text-transform: uppercase"):
        assert frag in title, frag


def test_quick_toggles_live_beside_settings_not_in_popover():
    # My Team / Big Plays moved out of the Settings popover into the
    # control row, beside the Settings button, for one-tap toggling.
    helper = RZ[RZ.index("function _quickToggleBtnsHtml()"):]
    helper = helper[: helper.index("function _dirControlHtml()")]
    assert 'id="rz-myteam-btn"' in helper
    assert 'id="rz-bigplays-btn"' in helper
    fn = RZ[RZ.index("function _dirControlHtml()"):]
    fn = fn[: fn.index("function _dirWireControls")]
    row = fn[fn.index('class="rz-ctrl-row"'): fn.index("_settingsPopoverHtml()")]
    assert "rz-ctrl-actions" in row
    assert "_quickToggleBtnsHtml()" in row
    assert 'id="rz-settings-btn"' in row
    # The popover's filter chip bar no longer carries the toggles.
    chips = RZ[RZ.index("function _renderFilterChips()"):]
    chips = chips[: chips.index("function _posHtml")]
    assert "rz-myteam-btn" not in chips
    assert "rz-bigplays-btn" not in chips
    assert 'id="rz-filter-btn"' in chips
    # The sync path must not re-bind the control-row toggles (double toggle).
    assert "myTeamToggle2" not in RZ
    assert "bigToggle2" not in RZ
    actions = _css_rule(".rz-ctrl-actions")
    assert "display: flex" in actions


def test_control_row_fits_on_one_line():
    # Director + My Team + Big Plays + Settings stay on ONE line at phone
    # width: the row never wraps and the pills run compact.
    row = _css_rule(".rz-ctrl-row")
    assert "flex-wrap: nowrap" in row
    toggles = _css_rule(".rz-ctrl-actions .rz-bigplays-btn")
    assert "min-height: 32px" in toggles
    assert "font-size: 11px" in toggles
    settings = _css_rule(".rz-ctrl-actions .rz-settings-btn")
    assert "min-height: 32px" in settings


def test_director_bar_matches_sibling_card_gutter():
    # The control row shares the page's 14px side gutter with the scope
    # toggle and matchup strip instead of running edge-to-edge.
    assert "margin: 14px 14px 0" in _css_rule(".rz-scope-toggle")
    wrap = _css_rule(".rz-ctrl-wrap")
    # Tightened 2026-12-24 (No Bar compact): the gap above the Director
    # row shrank again with the rest of the ScoreZone header stack
    # (was 4px; with the hero row's 6px bottom padding the row now
    # sits ~8px under the matchup strips).
    assert "margin: 2px 14px 0" in wrap
    assert "position: relative" in wrap
    row = _css_rule(".rz-ctrl-row")
    assert "min-height: 44px" in row
    # Segmented control spans the popover section's full inner width in
    # equal thirds.
    modes = _css_rule(".rz-dir-modes")
    assert "width: 100%" in modes and "box-sizing: border-box" in modes
    mode = _css_rule(".rz-dir-mode")
    assert "flex: 1 1 0" in mode and "min-width: 0" in mode
    iconbtn = _css_rule(".rz-set-dir-actions .rz-dir-iconbtn")
    assert "height: 36px" in iconbtn and "width: auto" in iconbtn
    # Popover grammar: card surface, hairline border, page radius.
    pop_css = _css_rule(".rz-set-pop")
    assert "border-radius: var(--radius)" in pop_css
    assert "position: absolute" in pop_css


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
    # An ineligible game on screen preempts immediately to the best
    # eligible game: no drive hold, no switch countdown.
    assert "!view[cur] && (anyMineLive || meta[cur])" in ev
    assert "_dirDoSwitch(best.gid, best.reason)" in ev


def test_director_my_starter_hard_gate():
    # Reported live 2026-12-06 (Blackedraw): Director sat on CIN at CLE,
    # a game with none of Kaedon's starters (opponent Chase + Higgins,
    # "Chase plays against you"), while his London / Collins / Fairbairn
    # were live elsewhere, and DET at ATL was labeled with the opponent's
    # Pitts instead of his London. Three pins:
    # 1. The scorer flags which games hold my starters and presents a
    #    shared game by my player.
    fn = RZ[RZ.index("function _dirScoreLineup"):]
    fn = fn[: fn.index("function _dirScoreFollow")]
    assert "best.hasMine = !!bestMine" in fn
    assert "best = bestMine || bestOpp || bestBench" in fn
    # 2. The eligibility view is a hard gate: while any game holds my
    #    starter, only those games are eligible, whatever the raw scores.
    view = RZ[RZ.index("function _dirActiveView"):]
    view = view[: view.index("function _dirDriveKey")]
    assert "if (meta[gid].hasMine) anyMine = true;" in view
    assert "if (meta[gid].hasMine) mineView[gid] = meta[gid];" in view
    # 3. The scoring-play interrupt reads the gated view, so a scoring
    #    play in an opponent-only game can never pull Director onto it.
    ev = RZ[RZ.index("function _dirEvaluate"):]
    ev = ev[: ev.index("function _dirClosestFinish")]
    assert "view[gid]" in ev


def test_settings_popover_cannot_be_dismissed_by_its_opening_tap():
    # Mock lesson: the first popover shipped dead because the opening tap
    # bubbled into a document-level outside-tap closer. The real wiring
    # binds the toggle directly on the button, keeps open state in
    # _settingsOpen (render-driven), and gives dismissal to the popover's
    # own backdrop element only -- no document click closer exists.
    assert "var _settingsOpen = false;" in RZ
    assert "root.querySelector('#rz-settings-btn')" in RZ
    assert "_settingsOpen = !_settingsOpen;" in RZ
    assert "root.querySelector('#rz-set-backdrop')" in RZ
    assert "_settingsOpen = false;" in RZ
    assert "setBackdrop.addEventListener('click'" in RZ
    wiring = RZ[RZ.index("var setBtn = root.querySelector('#rz-settings-btn');"):]
    wiring = wiring[: wiring.index("root.querySelectorAll('[data-appearance]')")]
    assert "document.addEventListener" not in wiring
    # Popover renders only from state, anchored inside the control wrap.
    assert "(_settingsOpen ? _settingsPopoverHtml() : '')" in RZ
    assert 'class="rz-set-backdrop" id="rz-set-backdrop"' in RZ


def test_settings_popover_holds_view_filters_scope_appearance():
    pop = RZ[RZ.index("function _settingsPopoverHtml()"):]
    pop = pop[: pop.index("function _dirWireControls")]
    assert ">View<" in pop and ">Filters<" in pop and ">Scope<" in pop
    assert ">Appearance<" in pop
    assert 'data-appearance="dark"' in pop and 'data-appearance="light"' in pop
    # Appearance writes the same rzLiveDark preference the old header
    # Dark pill wrote.
    assert "localStorage.setItem('rzLiveDark'" in RZ


def test_no_header_bar_week_and_live_live_in_scope_row():
    render = RZ[RZ.index("var scopeRow ="):]
    render = render[: render.index("_syncFeed();")]
    assert 'id="rz-live-dark-btn"' not in render
    assert 'id="rz-timer"' not in render
    # No Bar (2026-12-24): no .rz-header / brand title in the render;
    # the week chip and live chip ride the scope row's meta group.
    assert "rz-header" not in render and "rz-brand-name" not in render
    assert "rz-scope-row" in render and "rz-scope-meta" in render
    assert "rz-brand-week" in render and "liveChip" in render


def test_director_toggle_has_44px_tap_target():
    # The visible switch is 40x22; a pseudo-element band grows the tap
    # target to 44px tall without changing the visual.
    after = _css_rule(".rz-dir-switch::after")
    assert "inset: -11px -2px" in after


def test_scope_row_restored_above_matchup_strip_compact():
    # Follow-up fix: This League / My Leagues is selectable again as its
    # own slim row above the matchup strip (like the pre-compact layout,
    # but compact), in addition to the popover's Scope section. Both
    # render from the same _renderScopeToggle/_scope state and clicks
    # are wired via querySelectorAll, so the two stay in sync.
    assert "function _renderScopeToggle(row)" in RZ
    assert "rz-scope-toggle-row" in RZ
    render = RZ[RZ.index("var scopeRow ="):]
    render = render[: render.index("_syncFeed();")]
    assert "_renderScopeToggle(true)" in render
    # The row sits above the hero (matchup strip) in the content stack.
    assert render.index("+ scopeRow") < render.index("+ summary")
    # Popover keeps its own (non-row) copy.
    pop = RZ[RZ.index("function _settingsPopoverHtml()"):]
    assert "var scopeHtml = _renderScopeToggle();" in pop
    # Compact sizing: slimmer padding than the base toggle (~36px tall).
    row_css = _css_rule(".rz-scope-toggle-row")
    assert "padding: 3px" in row_css
    btn_css = _css_rule(".rz-scope-toggle-row .rz-scope-btn")
    assert "padding: 5px 6px" in btn_css
    # One delegated per-render wiring covers every scope button instance.
    assert "root.querySelectorAll('.rz-scope-btn')" in RZ


def test_dir_iconbtn_active_state_is_visible():
    # Follow-up fix: the selected Alerts button rendered as an empty
    # teal-outlined box on the dark popover. Its active rule set navy
    # text (#122d4b) on a translucent sky tint, so the bell icon (stroke:
    # currentColor) and the label were navy-on-near-dark = invisible.
    # The active state now matches the popover's other selected
    # segments (Director modes, Appearance): navy fill, white content,
    # readable in dark and light.
    active = _css_rule(".rz-dir-iconbtn.active")
    assert "background: #122d4b" in active
    assert "color: #fff" in active
    assert "rgba(56, 189, 248, .16)" not in active
    # Sibling selected states use the same navy/white pairing.
    for selector in (".rz-dir-mode.active", ".rz-appear-btn.active"):
        rule = _css_rule(selector)
        assert "background: #122d4b" in rule and "color: #fff" in rule, selector
    # The Alerts button still carries its icon + label in markup.
    pop = RZ[RZ.index("function _settingsPopoverHtml()"):]
    assert "_DIR_ICONS.bell + '<span>Alerts</span>" in pop


def test_director_evaluates_on_applied_payloads_and_ticks():
    # League refresh path and My Leagues stream completion both evaluate.
    assert RZ.count("_dirEvaluate();") >= 2
    # The 1s page tick drives the countdown / freeze state.
    assert "_dirTick();" in RZ


def test_director_board_foot_sits_before_boxscore_button():
    # Shared-renderer path: board (the Box score button rides inside its
    # drive wrap since the 2026-12-17 tightening), then Director foot,
    # then the sticky bar. The sibling button append survives only for
    # boards with no drive wrap to carry it.
    assert "return boardHtml + _dirBoardFootHtml(g)" in RZ
    assert "(boardHtml.indexOf('rz-fb-drive-wrap') >= 0 ? '' : _boxScoreButtonHtml())" in RZ
    assert "+ _stickyBarHtml(g);" in RZ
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
