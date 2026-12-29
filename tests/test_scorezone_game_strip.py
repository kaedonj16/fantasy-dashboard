"""Source contracts + behavioral harness for the ScoreZone NFL game strip,
selected-game scoreboard, and fantasy matchup "To Play" carousel.

The frontend logic (scorezone.js) is a DOM-guarded IIFE; the repo's convention is
to assert on its source. The heavier status/matchup matrix (task §22 G-M) runs
in tests/scorezone_status_harness.mjs, executed here via Node when available.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
DASHBOARD_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


# ── One canonical selected-NFL-game filter (§5, §8, §9, §23) ─────────────────
def test_game_pills_bind_to_the_single_nfl_filter():
    assert "function _renderGameStrip()" in SCOREZONE_JS
    assert "function _wireGameStrip(" in SCOREZONE_JS
    # The pill click mutates the SAME _filters.nfl the Filter panel uses -- no
    # second selection state.
    strip = SCOREZONE_JS.split("function _wireGameStrip(", 1)[1].split(
        "function _wireHeroCards", 1
    )[0]
    assert "_filters.nfl = next" in strip
    assert "data-nfl-gid" in strip
    # There must be exactly one place that assigns _filters.nfl from a game pill.
    assert SCOREZONE_JS.count("_filters.nfl = next") == 1


def test_game_strip_sits_below_chip_bar_and_above_feed_header():
    render = SCOREZONE_JS.split("root.innerHTML =", 1)[1]
    # Compact header: the filter chips live in the Settings popover (rendered
    # by _dirControlHtml before the main card); inside the main card the
    # order is game strip -> board -> panels.
    i_strip = render.index("_renderGameStrip()")
    i_board = render.index("_renderNflBoard()")
    i_panels = render.index("+ panels")
    assert i_strip < i_board < i_panels
    pop = SCOREZONE_JS.split("function _settingsPopoverHtml()", 1)[1].split(
        "function _dirWireControls", 1
    )[0]
    assert "_renderFilterChips()" in pop
    # #rz-feed-hdr lives inside panels, so the strip is above it by construction.
    assert 'id="rz-feed-hdr"' in SCOREZONE_JS


def test_filter_panel_uses_rostered_players_not_matchup_options():
    # Game selection lives exclusively in the game strip; the Filter panel
    # provides the rostered-player control instead.
    chips = SCOREZONE_JS.split("function _renderFilterChips()", 1)[1].split(
        "function _posHtml", 1
    )[0]
    assert "fpRow('Players', 'rostered', rOpts)" in chips
    assert "['rostered', 'Rostered']" in chips
    assert "fpRow('Matchup', 'nfl'" not in chips


def test_rostered_player_filter_excludes_unrostered_primary_actors():
    matches = SCOREZONE_JS.split("function _eventMatches(ev)", 1)[1].split(
        "function _topMatches", 1
    )[0]
    assert "_filters.rostered === 'rostered' && !ev.rosterId" in matches

    chips = SCOREZONE_JS.split("function _renderFilterChips()", 1)[1].split(
        "function _posHtml", 1
    )[0]
    assert 'data-clear="rostered"' in chips


def test_all_pill_present_and_selected_state_reflects_filter():
    strip = SCOREZONE_JS.split("function _renderGameStrip()", 1)[1].split(
        "function _renderFilterChips", 1
    )[0]
    assert 'data-nfl-gid="all"' in strip
    assert "rz-game-pill" in strip
    assert "is-selected" in strip
    assert "_filters.nfl === o.id" in strip


def test_game_pills_are_real_buttons_with_aria():
    strip = SCOREZONE_JS.split("function _renderGameStrip()", 1)[1].split(
        "function _renderFilterChips", 1
    )[0]
    assert 'type="button"' in strip
    assert "aria-pressed=" in strip
    assert "aria-label=" in strip


def test_selected_pill_scrolls_into_view():
    wire = SCOREZONE_JS.split("function _wireGameStrip(", 1)[1].split(
        "function _wireHeroCards", 1
    )[0]
    assert "scrollIntoView" in wire
    assert "inline: 'nearest'" in wire


# ── Deterministic slate ordering (§7) ────────────────────────────────────────
def test_pill_order_is_stable_by_kickoff_not_score():
    opts = SCOREZONE_JS.split("function _nflMatchupOptions()", 1)[1].split(
        "function _nflGameInfo", 1
    )[0]
    # Ranked live -> upcoming -> final, then kickoff epoch, then label.
    assert "rank(a.code) - rank(b.code)" in opts
    assert "a.epoch - b.epoch" in opts


# ── No down-and-distance / possession on a FINAL game (§2) ───────────────────
def test_no_down_and_distance_when_final():
    board = SCOREZONE_JS.split("function _nflBoardSitLine(", 1)[1].split(
        "function _renderNflBoard", 1
    )[0]
    # The situation (D&D + yard line) line only renders for a live game.
    assert "norm !== 'live'" in board

    render = SCOREZONE_JS.split("function _renderNflBoard()", 1)[1].split(
        "function _gamePillStatus", 1
    )[0]
    # Possession is gated on a live game only (live === norm === 'live').
    assert "var live = norm === 'live'" in render
    assert "live && poss" in render


def test_scoreboard_uses_normalized_status_not_raw_final_text():
    render = SCOREZONE_JS.split("function _renderNflBoard()", 1)[1].split(
        "function _gamePillStatus", 1
    )[0]
    assert "_normGameStatus(g)" in render
    # The old fragile `code === '2' || ...includes('final')` player-text check
    # must be gone from the board clock line.
    clock = SCOREZONE_JS.split("function _nflBoardClockLine(", 1)[1].split(
        "function _renderNflBoard", 1
    )[0]
    assert "norm === 'final'" in clock
    assert "includes('final')" not in clock


# ── Matchup state is not decided by a single player's game (§10, §15) ────────
def test_matchup_state_resolver_exists_and_cards_use_it():
    assert "function _matchupState(" in SCOREZONE_JS
    assert "function _sideCounts(" in SCOREZONE_JS
    assert "function _matchupCenterHtml(" in SCOREZONE_JS
    # The carousel cards no longer label FINAL from anyFinal && !anyLive.
    hero = SCOREZONE_JS.split("function _renderHeroCards()", 1)[1].split(
        "function _renderLeaguesSummary", 1
    )[0]
    assert "_matchupCenterHtml(" in hero
    assert "anyFinal" not in hero


def test_to_play_counts_do_not_depend_on_fantasy_points():
    side = SCOREZONE_JS.split("function _sideCounts(", 1)[1].split(
        "function _matchupState", 1
    )[0]
    # Counts come from _playerGameState only -- never from points / scores.
    assert "_playerGameState(pid)" in side
    for banned in ("points", "_playerPts", "players_points"):
        assert banned not in side


def test_players_to_play_excludes_live_players():
    fn = SCOREZONE_JS.split("function _playersToPlay(", 1)[1].split("}", 1)[0]
    assert ".upcoming" in fn  # to-play == upcoming, not live


# ── CSS surface (§3, §6, §13, §16, §17, §19) ─────────────────────────────────
@pytest.mark.parametrize(
    "selector",
    [
        ".rz-game-strip",
        ".rz-game-strip-scroll",
        ".rz-game-pill",
        ".rz-game-pill.is-selected",
        ".rz-game-pill.is-live",
        ".rz-game-pill.is-final",
        ".rz-gp-status",
        ".rz-mc-center",
        # v3 look: the center status stack (.rz-mc-state / counts / substate)
        # was replaced by one muted line with a live dot.
        ".rz-mc-line",
        ".rz-mc-dot",
        ".rz-nfl-live-dot",
    ],
)
def test_css_classes_exist(selector):
    # Present either as its own rule or as part of a compound/descendant rule.
    assert selector in DASHBOARD_CSS


def test_matchup_card_is_three_column_grid():
    block = DASHBOARD_CSS.split(".rz-mch-matchup {", 1)[1].split("}", 1)[0]
    assert "grid-template-columns" in block
    assert "minmax(0, 1fr)" in block


def test_strip_is_single_row_horizontal_scroll_on_mobile():
    block = DASHBOARD_CSS.split(".rz-game-strip-scroll {", 1)[1].split("}", 1)[0]
    assert "overflow-x: auto" in block
    assert "scroll-snap-type: x proximity" in block
    assert "overscroll-behavior-inline: contain" in block
    assert "-webkit-overflow-scrolling: touch" in block
    # No wrap: it's a flex row with fixed-basis pills, never wrapping.
    assert "flex-wrap" not in block


def test_strip_uses_shared_real_gutters_at_both_scroll_edges():
    page = DASHBOARD_CSS.split(".rz-page {", 1)[1].split("}", 1)[0]
    strip = DASHBOARD_CSS.split(".rz-game-strip-scroll {", 1)[1].split("}", 1)[0]
    assert "--rz-content-gutter: 14px" in page
    # Desktop edges use the same asymmetric treatment as the hero strip:
    # the content gutter on the left (no empty gap before the first
    # pill) and the 40px arrow gutter only on the right, so the next
    # arrow never sits over the last pill; the phone block uses the
    # content gutter on both sides (pinned in
    # test_scorezone_strip_live_arrows.py).
    assert "padding: 3px 40px 7px var(--rz-content-gutter)" in strip
    assert "scroll-padding-inline: var(--rz-content-gutter) 40px" in strip
    assert "transform" not in strip and "margin-left" not in strip
    # The chip bar's base rule is the line-start one (scoped variants --
    # the main-card rule and the Settings popover's zero-padding override
    # -- intentionally differ); the others are pinned by last occurrence.
    block = DASHBOARD_CSS.split("\n.rz-chip-bar {", 1)[1].split("}", 1)[0]
    assert "var(--rz-content-gutter)" in block
    for selector in (".rz-mt-list {", ".rz-feed-hdr {"):
        block = DASHBOARD_CSS.rsplit(selector, 1)[1].split("}", 1)[0]
        assert "var(--rz-content-gutter)" in block


def test_pregame_hides_scores_by_status_but_live_zero_scores_remain():
    strip = SCOREZONE_JS.split("function _renderGameStrip()", 1)[1].split(
        "function _renderFilterChips", 1
    )[0]
    assert "showScore = norm !== 'pregame'" in strip
    assert "showScore ?" in strip
    assert "aPts === 0" not in strip and "hPts === 0" not in strip
    assert "_gamePillTeamRow" in strip
    schedule = SCOREZONE_JS.split("function _pregameScheduleHtml()", 1)[1].split(
        "function _syncFeed", 1
    )[0]
    assert "rz-game-pill rz-pregame-pill" in schedule
    assert "_gamePillTeamRow" in schedule


def test_hero_arrows_use_scroll_tolerance_hidden_and_resize_recalculation():
    # The tolerance/hidden logic now lives in the shared strip helper both
    # strips use; the hero wrapper still re-queries on resize.
    arrows = SCOREZONE_JS.split("function _updateStripArrows(", 1)[1].split(
        "function _stripTargetFor", 1
    )[0]
    assert "x <= 3" in arrows
    assert "x >= maxScroll - 3" in arrows
    assert "leftBtn.hidden = leftOff" in arrows
    assert "rightBtn.hidden = rightOff" in arrows
    assert "window.addEventListener('resize', _updateHeroArrows)" in SCOREZONE_JS
    assert "window.addEventListener('resize', _updateGameArrows)" in SCOREZONE_JS
    # The off rule is the one shared arrow rule (hero + game grouped).
    off = DASHBOARD_CSS.split(".rz-game-arrow.rz-arrow-off {", 1)[1].split("}", 1)[0]
    assert "display: none" in off


def test_selected_matchup_style_is_not_loud_green(selector=".rz-mc-hero.selected"):
    block = DASHBOARD_CSS.split(selector + " {", 1)[1].split("}", 1)[0]
    # Selection uses the neutral accent, not a green (win-state) color.
    assert "--rz-accent" in block
    assert "var(--rz-green)" not in block


def test_strip_pill_layout_status_above_score_centered():
    # Compact header contract: pill lines are (1) quarter/FINAL status,
    # centered, (2) teams + score, (3) the Director relevance line,
    # centered. Status markup precedes the versus line in the pill.
    strip = SCOREZONE_JS.split("function _renderGameStrip()", 1)[1].split(
        "function _renderFilterChips", 1
    )[0]
    assert strip.index("rz-gp-status") < strip.index("rz-gp-versus") < strip.index("rz-gp-dirtag")
    status = DASHBOARD_CSS.split(".rz-gp-status {", 1)[1].split("}", 1)[0]
    assert "text-align: center" in status
    tag = DASHBOARD_CSS.split(".rz-gp-dirtag {", 1)[1].split("}", 1)[0]
    assert "text-align: center" in tag
    pill = DASHBOARD_CSS.split(".rz-game-pill {", 1)[1].split("}", 1)[0]
    assert "padding: 3px 8px" in pill  # thinner than the old 7px 10px


def test_matchup_hero_defaults_to_two_row_strip():
    hero = SCOREZONE_JS.split("function _renderHeroCards()", 1)[1].split(
        "function _renderLeaguesSummary", 1
    )[0]
    # The strip rendering is unconditional: the expansion state is gone
    # entirely (no _heroExpanded anywhere), and the strip markup carries
    # no expand chevron.
    assert "_heroExpanded" not in SCOREZONE_JS
    assert "rz-mc-strip" in hero and "data-heromid=" in hero
    assert "data-score-rid=" in hero  # live score sync keeps strips fresh
    assert "rz-mcs-chev" not in hero
    assert ".rz-mcs-chev" not in DASHBOARD_CSS
    wire = SCOREZONE_JS.split("function _wireHeroCards()", 1)[1].split(
        "function _updateHeroArrows", 1
    )[0]
    # Strip taps are a pure toggle: select, or clear when already selected.
    assert "rz-mc-strip" in wire and "_heroMid = mid;" in wire
    strip_css = DASHBOARD_CSS.split(".rz-mc-strip {", 1)[1].split("}", 1)[0]
    assert "min-height: 52px" in strip_css


def test_matchup_strip_two_rows_keep_names_readable():
    # Follow-up fix: the one-line strip ellipsized team names to a
    # character or two ("hoodiekj1" -> "h..."). The strip is two rows
    # per team: names in the left column, scores in the right column.
    # Status used to ride the second row after team B's score, where
    # it read as part of that team's line; it rode a corner pill on
    # the card's top-right border for a while, then inline at the end
    # of team A's row (No Bar compact stack, 2026-12-24), and since
    # 2026-12-28 live is a single dot in a fixed gutter left of the
    # score column while Final / To play keep the pill (see
    # test_scorezone_strip_live_arrows.py for the pins).
    hero = SCOREZONE_JS.split("function _renderHeroCards()", 1)[1].split(
        "function _renderLeaguesSummary", 1
    )[0]
    item = hero[hero.index("var stripItem"):]
    item = item[: item.index("if (_scope === 'user')")]
    # Two name rows in .rz-mcs-main + two score rows in .rz-mcs-scores.
    assert item.count('class="rz-mcs-row"') == 4
    assert 'class="rz-mcs-main"' in item
    assert 'class="rz-mcs-scores"' in item
    # Team A row precedes team B row; the live dot gutter sits between
    # the names column and the scores column.
    assert item.index("_esc(nameA)") < item.index("_esc(nameB)")
    assert item.index("rz-mcs-main") < item.index("rz-mcs-gutter") < item.index("rz-mcs-scores")
    assert "rz-mcs-status" not in item
    assert "rz-mcs-pill" in item
    assert "rz-live-dot-sm" in item
    main_css = DASHBOARD_CSS.split(".rz-mcs-main {", 1)[1].split("}", 1)[0]
    assert "flex-direction: column" in main_css
    row_css = DASHBOARD_CSS.split(".rz-mcs-row {", 1)[1].split("}", 1)[0]
    assert "display: flex" in row_css
    name_css = DASHBOARD_CSS.split(".rz-mcs-name {", 1)[1].split("}", 1)[0]
    assert "flex: 1 1 auto" in name_css and "white-space: nowrap" in name_css
    score_css = DASHBOARD_CSS.split(".rz-mcs-score {", 1)[1].split("}", 1)[0]
    assert "flex: 0 0 auto" in score_css  # scores never shrink or wrap
    # The old in-row status class is gone entirely (no dead CSS).
    assert ".rz-mcs-status" not in DASHBOARD_CSS


# ── Behavioral matrix via Node (task §22 G-M) ────────────────────────────────
def test_frontend_status_harness_passes():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for the JS status harness")
    harness = ROOT / "tests" / "scorezone_status_harness.mjs"
    result = subprocess.run(
        [node, str(harness)], capture_output=True, text=True, cwd=str(ROOT)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALL SCOREZONE STATUS HARNESS CHECKS PASSED" in result.stdout
