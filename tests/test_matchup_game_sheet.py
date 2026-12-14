"""Matchups game sheet: the drive bar opens the game in place.

Tapping a live drive bar on the Weekly Hub carousel opens a bottom sheet
(the rz-bs pattern) over the hub instead of navigating to ScoreZone:

- Top: the real ScoreZone game board via window._rzRenderGameBoard with
  the same options the player modal's Live tab uses.
- Tabs: Stats (default) / Plays, in the Weekly Hub tab grammar.
- Stats: the ScoreZone box score (ported builder, /api/player-team-boxscore
  for both teams). Kaedon's ruling: its section line reads just
  "Player stats" here -- no "fantasy points (PPR)" suffix -- while
  ScoreZone's own box-score sheet keeps its label. The deviation rides on
  the options parameter of scorezone.js's _boxSheetBodyHtml, which
  defaults to current behavior.
- Plays: the tapped game's plays only, derived from the FULL
  scorezone-data payload (pbp_by_game) fetched through the shared
  __brSzLiveCache 'full' variant; derivation behavior is exercised by
  tests/game_sheet_events_harness.mjs against the real helper.
- Footer: a quiet "Open in ScoreZone" text link to scorezoneGameUrl.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _js() -> str:
    return (ROOT / "static" / "app.js").read_text(encoding="utf-8")


def _sheet_segment() -> str:
    js = _js()
    start = js.index("// ── Game sheet")
    end = js.index("function paint(slide, state)", start)
    return js[start:end]


def test_sheet_structure_board_tabs_footer():
    seg = _sheet_segment()
    # rz-bs sheet pattern: backdrop, sheet, handle, close button, body.
    assert "'rz-bs-backdrop'" in seg
    assert "'rz-bs-sheet gs-sheet'" in seg
    assert 'class="rz-bs-handle"' in seg
    assert 'data-gs-close="1"' in seg
    # Tabs: Stats default, Plays second.
    assert 'data-gtab="stats"' in seg
    assert 'data-gtab="plays"' in seg
    assert 'data-gpanel="stats"' in seg
    assert 'data-gpanel="plays"' in seg
    # Footer: quiet text link carrying the ScoreZone URL.
    assert 'class="gs-foot"' in seg
    assert "Open in ScoreZone \\u2192" in seg
    assert "var url = scorezoneGameUrl(game);" in seg
    assert '<div class="gs-foot"><a href="' in seg
    assert "esc(url)" in seg
    # Close on Escape and backdrop; body scroll locked while open.
    assert "e.key === 'Escape'" in seg
    assert "backdrop.addEventListener('click', gsCloseSheet)" in seg
    assert "document.body.style.overflow = 'hidden'" in seg


def test_sheet_board_uses_real_game_board_unrestyled():
    seg = _sheet_segment()
    assert (
        "window._rzRenderGameBoard(g, { modal: true, fieldBoard: true, pbpPlays: plays })"
        in seg
    )


def test_sheet_data_paths():
    seg = _sheet_segment()
    # Plays + drive trail: one FULL payload through the shared cache, the
    # player modal's mechanism -- not a hand-rolled endpoint or game id.
    assert "__brSzLiveCache.get('full', 30000, applyFull)" in seg
    assert "data.pbp_by_game[gsSheet.gid]" in seg
    # Stats: the box-score endpoint, keyed by the tapped game's id.
    assert "fetch('/api/player-team-boxscore?game_id=' + encodeURIComponent(gid))" in seg
    # Snapshot on open: no polling loop for the sheet.
    assert "setInterval" not in seg


def test_sheet_failure_states_are_quiet():
    seg = _sheet_segment()
    # Full payload failed -> Plays shows one quiet line, board + Stats stay.
    assert "Plays are unavailable for this game." in seg
    assert "fullStatus === 'loading'" in seg  # cache waiters drop silently; timer fails the tab
    # Box-score failure renders its retry state inside the Stats tab.
    assert "Could not load the box score." in seg


def test_player_stats_label_ruling():
    seg = _sheet_segment()
    # The game sheet's Stats section line is exactly "Player stats".
    assert "'<div class=\"rz-bs-sec\">Player stats</div>'" in seg
    assert "fantasy points (PPR)" not in seg
    assert "rz-bs-note" not in seg
    # ScoreZone's own sheet keeps its label, via the shared builder's
    # default (its render call passes no options).
    sz = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
    assert "function _boxSheetBodyHtml(options)" in sz
    assert "options.showPlayerStatsNote !== false" in sz
    assert "(showNote ? ' <span class=\"rz-bs-note\">\\u00b7 fantasy points (PPR)</span>' : '')" in sz
    assert "_boxSheetEls.body.innerHTML = _boxSheetBodyHtml();" in sz


# ── TEAM toggle state + team-stats comparison ────────────────────────────
def _gs_teamcmp_block(seg: str) -> str:
    start = seg.index("function gsBoxTeamStatsHtml(")
    end = seg.index("function gsBoxFantasyPts(", start)
    return seg[start:end]


def _gs_box_body(seg: str) -> str:
    start = seg.index("function gsBoxBodyHtml()")
    end = seg.index("function gsRenderBoard()", start)
    return seg[start:end]


def test_gs_toggle_has_a_team_button_between_the_teams():
    body = _gs_box_body(_sheet_segment())
    assert "[away.team, 'TEAM', home.team]" in body
    # TEAM is a persistent toggle state: the default-team guard must not
    # reset it back to a real team key on the next render.
    assert "box.team === 'TEAM'" in body
    # The shared toggle click delegation carries the state through as-is.
    assert "gsSheet.box.team = teamBtn.getAttribute('data-box-team');" in _sheet_segment()


def test_gs_teamcmp_renders_payload_rows_on_the_shared_grid():
    seg = _sheet_segment()
    block = _gs_teamcmp_block(seg)
    # Same shared class set as the ScoreZone sheet's comparison table.
    assert "rz-bs-teamcmp" in block
    assert "rz-bs-col-val" in block and "rz-bs-col-lab" in block
    assert "r.away_num" in block and "r.home_num" in block
    # Lower-is-better rows flip the leader.
    assert "r.kind === 'lower'" in block
    # Bars only on counting rows, share-based against the combined total.
    assert "r.kind === 'counting'" in block
    assert "aNum / (aNum + hNum)" in block
    assert "hNum / (aNum + hNum)" in block
    # The TEAM state consumes the payload's shaped team_stats rows and
    # swaps the player tables out; the section line stays plain here.
    body = _gs_box_body(seg)
    assert "team === 'TEAM'" in body
    assert "gsBoxTeamStatsHtml(d.team_stats || [], away, home)" in body
    assert "'<div class=\"rz-bs-sec\">Player stats</div>' + toggle" in body


def test_sheet_plays_pull_to_refresh():
    seg = _sheet_segment()
    # The gesture helper is a self-contained, harness-extractable block.
    assert "/* gs-ptr:start */" in seg
    assert "/* gs-ptr:end */" in seg
    assert "window.__brGsAttachPtr = function (cfg)" in seg
    # Same arm point as the page-level br-ptr controller.
    block = seg[seg.index("/* gs-ptr:start */"):seg.index("/* gs-ptr:end */")]
    assert "var THRESHOLD = 60;" in block
    # Plays panel chrome: indicator chip, failure note, and a render host
    # the re-render cannot wipe (the chrome lives outside the host).
    assert 'class="gs-ptr"' in seg
    assert 'class="gs-ptr-chip"' in seg
    assert 'class="gs-ptr-note"' in seg
    assert 'class="gs-plays-host"' in seg
    # Wiring: bound to the plays panel, scrolled by the sheet body,
    # detached when the sheet closes.
    assert "window.__brGsAttachPtr({" in seg
    assert "panel: gsSheet.els.playsPanel" in seg
    assert "scroller: gsSheet.els.body" in seg
    assert "gsSheet.ptrDetach()" in seg
    # Gate: Plays tab only, and only once the payload is ready.
    assert "gsSheet.tab === 'plays' && gsSheet.fullStatus === 'ready'" in seg


def test_sheet_swipe_down_to_dismiss():
    seg = _sheet_segment()
    # The gesture helper is a self-contained, harness-extractable block
    # carrying the assistant sheet's grab-bar thresholds.
    assert "/* gs-drag:start */" in seg
    assert "/* gs-drag:end */" in seg
    assert "window.__brGsAttachDrag = function (cfg)" in seg
    block = seg[seg.index("/* gs-drag:start */"):seg.index("/* gs-drag:end */")]
    assert "var DISMISS_DY = 120;" in block
    assert "var FLICK_DY = 40;" in block
    assert "var FLICK_VEL = 0.5;" in block
    assert "cubic-bezier(0.22, 1, 0.36, 1)" in block  # the glide spring-back
    # Wiring: handle + head always own the drag, the board only at
    # scroll top; the plays panel (pull-to-refresh) is in no zone.
    assert "window.__brGsAttachDrag({" in seg
    assert "{ el: sheet.querySelector('.rz-bs-handle') }" in seg
    assert "{ el: sheet.querySelector('.rz-bs-head') }" in seg
    assert "{ el: gsSheet.els.board, needsTop: true }" in seg
    assert "playsPanel, needsTop" not in seg
    # Sheet widths only: at >=760px the centred modal keeps the drag
    # inert; reduced motion closes at once via the plain close path.
    assert "'(max-width: 759px)'" in seg
    assert "prefers-reduced-motion: reduce" in seg
    assert "if (gsDragReducedMotion()) { gsCloseSheet(); return; }" in seg
    # The exit slides out, then closes; close detaches the drag and
    # clears its timer alongside the pull-to-refresh detach.
    assert "sheetEl.style.transform = 'translateY(105%)';" in seg
    assert "gsSheet.dragDetach()" in seg
    assert "if (gsSheet.dragTimer) clearTimeout(gsSheet.dragTimer);" in seg
    # CSS: the drag zones own their touches at sheet widths only.
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    start = css.index("Matchups game sheet (drive-bar sheet")
    end = css.index("MERGED: icons.css", start)
    cblock = css[start:end]
    assert "@media (max-width: 768px)" in cblock
    handle = re.search(r"\.gs-sheet \.rz-bs-handle \{(.*?)\}", cblock, flags=re.S)
    assert handle and "touch-action: none" in handle.group(1)
    assert handle and "cursor: grab" in handle.group(1)
    head = re.search(r"\.gs-sheet \.rz-bs-head \{(.*?)\}", cblock, flags=re.S)
    assert head and "touch-action: none" in head.group(1)


def test_sheet_plays_refresh_fetch_path():
    seg = _sheet_segment()
    start = seg.index("function gsPlaysRefresh(done)")
    end = seg.index("function gsSheetKey", start)
    body = seg[start:end]
    # The fresh fetch goes through the shared cache's own bypass, in
    # order: invalidate zeroes the freshness stamp, then get refetches.
    assert body.index("__brSzLiveCache.invalidate('full')") < body.index(
        "__brSzLiveCache.get('full', 30000,"
    )
    # Only a changed payload re-renders, and only the plays list: the
    # refresh never touches the board or the Stats tab.
    assert "data !== before" in body
    assert "gsRenderPlays();" in body
    assert "gsRenderBoard" not in body
    assert "gsRenderStats" not in body
    # invalidate lives only on the refresh path: the initial load in
    # openGameSheet still serves through the cache window untouched.
    assert seg.count("__brSzLiveCache.invalidate") == 1


def test_page_ptr_suppressed_under_the_sheet():
    # The page-level pull-to-refresh must not fire under the open sheet:
    # its modalOpen() gate names the rz-bs sheet (the class both this
    # sheet and ScoreZone's box-score sheet mount with). Before this,
    # a pull at the top of the hub could refresh the page behind the
    # sheet and double-fire against the Plays pull.
    js = _js()
    block = js[js.index("/* br-ptr:start */"):js.index("/* br-ptr:end */")]
    assert ".rz-bs-sheet.open" in block


def test_game_sheet_events_harness_passes():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the game sheet events harness")
    harness = ROOT / "tests" / "game_sheet_events_harness.mjs"
    result = subprocess.run(
        [node, str(harness)], capture_output=True, text=True, cwd=str(ROOT)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALL GAME SHEET EVENT HARNESS CHECKS PASSED" in result.stdout


def test_game_sheet_boxscore_harness_passes():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the game sheet boxscore harness")
    harness = ROOT / "tests" / "game_sheet_boxscore_harness.mjs"
    result = subprocess.run(
        [node, str(harness)], capture_output=True, text=True, cwd=str(ROOT)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALL GAME SHEET BOXSCORE HARNESS CHECKS PASSED" in result.stdout


def test_sheet_name_cell_is_a_flex_row():
    seg = _sheet_segment()
    # The name cell wraps headshot + name in a flex row with the name in
    # its own block: as bare inline content the second word wrapped to
    # the cell's left edge, under the headshot (Kaedon's GB @ NE shot:
    # "Drake" beside the photo, "Maye" below it).
    assert '<span class="gs-prow">' in seg
    assert '<span class="gs-pname">' in seg
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    start = css.index("Matchups game sheet (drive-bar sheet")
    end = css.index("MERGED: icons.css", start)
    block = css[start:end]
    prow = re.search(r"\.gs-sheet \.gs-prow \{(.*?)\}", block, flags=re.S)
    assert prow and "display: flex" in prow.group(1)
    assert prow and "align-items: center" in prow.group(1)
    hs = re.search(r"\.gs-sheet \.gs-prow \.gs-hs \{(.*?)\}", block, flags=re.S)
    assert hs and "flex: none" in hs.group(1)
    # ScoreZone's own box-score sheet stays name-only: none of the game
    # sheet's headshot / name-row markup or classes leak into it.
    sz = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
    assert "gs-hs" not in sz
    assert "gs-prow" not in sz
    assert "gs-pname" not in sz


def test_stat_row_tap_wiring():
    js = _js()
    # One shared resolver: the drive bar and the stat line open the sheet
    # through the same team -> game -> openGameSheet flow (no duplicate
    # handler logic), claimed in the capture phase like the bar's tap.
    assert "function openSheetForTeam(team)" in js
    assert (
        "e.target.closest('.mb-fld-link, .mb-stat-row[data-gs-team]')" in js
    )
    assert "openSheetForTeam(link.getAttribute('data-gs-team'))" in js
    # Keyboard parity: stat rows are focusable buttons server-side, and
    # Enter / Space on one opens the sheet through the same resolver.
    kb = js[js.index("Keyboard parity for the stat rows"):]
    kb = kb[: kb.index("}, true);")]
    assert "document.addEventListener('keydown'" in kb
    assert "e.key !== 'Enter' && e.key !== ' '" in kb
    assert "e.target.closest('.mb-stat-row[data-gs-team]')" in kb
    assert "openSheetForTeam(row.getAttribute('data-gs-team'))" in kb
    # Server render: the attribute + button semantics are emitted only by
    # _stat_row, gated on real stats and a non-empty team.
    py = (ROOT / "dashboard_services" / "matchups.py").read_text(encoding="utf-8")
    assert "data-gs-team='{html.escape(str(team))}'" in py
    assert "\" role='button' tabindex='0'\"" in py
    assert 'team=left_nfl' in py and 'team=right_nfl' in py
    # CSS affordance: pointer + quiet press fade on tagged rows only.
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".mb-stat-row[data-gs-team] { cursor: pointer;" in css
    assert ".mb-stat-row[data-gs-team]:active { opacity: .65; }" in css


def _render_slide(monkeypatch, weekly, matchup, schedule_rows=None):
    from dashboard_services import matchups as mmod

    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_: {})
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_: weekly)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_: schedule_rows or [])
    monkeypatch.setattr(
        mmod,
        "build_team_schedule_lookup",
        lambda rows: {r["teamAbv"]: r for r in rows},
    )
    monkeypatch.setattr(mmod, "_sleeper_skill_stat_line", lambda *a, **k: None)
    return mmod.render_matchup_slide("2025", matchup, 2, 2, {}, {}, {}, {}, {})


def test_stat_rows_with_real_stats_carry_gs_team_both_sides(monkeypatch):
    weekly = {
        "BUF": {"QB": {"starter qb": {"pass_yds": 200}}},
        "MIA": {"RB": {"right rb": {"rush_att": 12, "rush_yds": 80}}},
    }
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "pts_total": 12.0,
                 "starters": [{"pid": "1", "name": "Starter QB", "pos": "QB",
                               "nfl": "BUF", "pts": 12.0}], "bench": []},
        "right": {"name": "Right", "roster_id": "2", "pts_total": 9.0,
                  "starters": [{"pid": "9", "name": "Right RB", "pos": "RB",
                                "nfl": "MIA", "pts": 9.0}], "bench": []},
    }
    html = _render_slide(monkeypatch, weekly, matchup)
    assert "PASS 200 yds" in html and "RUSH 12 80 yds" in html
    # Both sides' real stat rows are game-sheet entry points.
    assert html.count("data-gs-team=") == 2
    assert "data-gs-team='BUF'" in html
    assert "data-gs-team='MIA'" in html
    assert html.count("role='button' tabindex='0'") == 2


def test_unavailable_stat_row_stays_inert(monkeypatch):
    # Final game, no usable stat line anywhere: the "Stats unavailable"
    # marker renders, but it is NOT a game-sheet entry point.
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "pts_total": 12.0,
                 "starters": [{"pid": "1", "name": "Starter QB", "pos": "QB",
                               "nfl": "BUF", "pts": 12.0}], "bench": []},
        "right": {"name": "Right", "roster_id": "2", "pts_total": 0.0,
                  "starters": [], "bench": []},
    }
    html = _render_slide(
        monkeypatch,
        {},
        matchup,
        schedule_rows=[{
            "teamAbv": "BUF", "opponent": "MIA", "gameStatusCode": "2",
            "gameDate": "20250907",
        }],
    )
    assert "Stats unavailable" in html
    assert "data-gs-team" not in html
    assert "tabindex='0'" not in html


def test_teamless_player_renders_no_gs_stat_row(monkeypatch):
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "pts_total": 0.0,
                 "starters": [{"pid": "5", "name": "Free Agent", "pos": "WR",
                               "nfl": "", "pts": 0.0}], "bench": []},
        "right": {"name": "Right", "roster_id": "2", "pts_total": 0.0,
                  "starters": [], "bench": []},
    }
    html = _render_slide(monkeypatch, {}, matchup)
    assert "data-gs-team" not in html
    assert "mb-stat-row" not in html


def test_game_sheet_css_block():
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    start = css.index("Matchups game sheet (drive-bar sheet")
    end = css.index("MERGED: icons.css", start)
    block = css[start:end]
    # The new CSS lives before the icons merge marker, per repo convention.
    for sel in (".gs-sheet", ".gs-tabs .tab-bar", ".gs-tabs .tab-btn.active",
                ".gs-plays", ".gs-foot", ".gs-foot a", ".gs-hs",
                ".gs-ptr", ".gs-ptr-chip", ".gs-ptr-spinner", ".gs-ptr-note"):
        assert sel in block, sel
    # The Plays pull chip mirrors the page indicator's spinner treatment:
    # armed and refreshing states reuse the br-ptr spin keyframes.
    assert ".gs-ptr-chip.is-armed .gs-ptr-spinner" in block
    assert ".gs-ptr-chip.is-refreshing .gs-ptr-spinner" in block
    assert "animation: br-ptr-spin" in block
    # Footer link is the quiet link blue, not a filled button.
    foot = re.search(r"\.gs-foot a \{(.*?)\}", block, flags=re.S)
    assert foot and "color: var(--brand-blue)" in foot.group(1)
    assert "border-radius: 999px" not in block


def test_desktop_sheet_clips_children_to_its_radius():
    # At >=760px the game sheet is a centred modal with a full radius,
    # but the base sheet is a bottom sheet: square bottom corners and
    # no clip. The opaque square .gs-foot therefore painted over the
    # modal's rounded bottom corners (Kaedon's 2026-12-13 screenshot:
    # top corners round, bottom corners square with a stepped fringe).
    # The desktop rule must clip the sheet's children to its radius.
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    start = css.index("Matchups game sheet (drive-bar sheet")
    end = css.index("MERGED: icons.css", start)
    block = css[start:end]
    desktop = re.search(
        r"@media \(min-width: 760px\) \{\s*\.rz-bs-sheet\.gs-sheet \{(.*?)\}",
        block, flags=re.S,
    )
    assert desktop, "desktop centred-modal rule for the game sheet missing"
    assert "border-radius: var(--radius)" in desktop.group(1)
    assert "overflow: hidden" in desktop.group(1)
    # The clip is desktop-only: the phone bottom sheet stays attached
    # to the screen bottom with square bottom corners, so the base
    # sheet rule must not gain the clip either.
    base = re.search(r"\.rz-bs-sheet \{(.*?)\}", css, flags=re.S)
    assert base and "overflow: hidden" not in base.group(1)


def test_game_sheet_backdrop_matches_player_modal_overlay():
    # Kaedon (2026-12-13): the game sheet's flat pure-black rz-bs scrim
    # crushed the empty page area past the end of the hub to solid
    # black -- a block no other modal on the site produces. The sheet's
    # backdrop takes the player modal's overlay treatment instead
    # (slate tint + blur, same dark-theme counterpart), scoped to this
    # sheet so ScoreZone's own box-score sheet keeps the rz-bs scrim.
    seg = _sheet_segment()
    assert "backdrop.classList.add('gs-backdrop')" in seg
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    start = css.index("Matchups game sheet (drive-bar sheet")
    end = css.index("MERGED: icons.css", start)
    block = css[start:end]
    bd = re.search(r"\.gs-backdrop \{(.*?)\}", block, flags=re.S)
    assert bd and "background: rgba(15, 23, 42, .7)" in bd.group(1)
    assert bd and "backdrop-filter: blur(4px)" in bd.group(1)
    dark = re.search(
        r"\[data-theme=\"dark\"\] \.gs-backdrop \{(.*?)\}", block, flags=re.S
    )
    assert dark and "background: rgba(2, 6, 23, .88)" in dark.group(1)
    # Parity with the player modal overlay itself: same values, so the
    # two modals can never drift apart silently.
    pm = re.search(r"\.player-modal-overlay \{(.*?)\}", css, flags=re.S)
    assert pm and "background: rgba(15, 23, 42, 0.7)" in pm.group(1)
    assert pm and "backdrop-filter: blur(4px)" in pm.group(1)
    pmd = re.search(
        r"\[data-theme=\"dark\"\] \.player-modal-overlay \{(.*?)\}",
        css, flags=re.S,
    )
    assert pmd and "background: rgba(2, 6, 23, 0.88)" in pmd.group(1)
    # The shared rz-bs scrim itself is untouched.
    rz = re.search(r"\.rz-bs-backdrop \{(.*?)\}", css, flags=re.S)
    assert rz and "background: rgba(0, 0, 0, .6)" in rz.group(1)
