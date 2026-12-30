"""Scroll-intent tap guard + matchup mobile tap targets (Kaedon, 2026-11-30).

Kaedon: some pages, namely the matchups page on mobile, are too easy to
tap on something while scrolling. Two-part fix:

1. A global scroll-intent guard in the core bundle (before the
   @public-js:core-end marker, so every page/bundle carries it): a touch
   that travels past a 10px slop arms a short suppression window at
   touchend, and the capture-phase click handler swallows the one click
   that gesture produces before any page handler can open a modal or
   sheet. Genuine taps, mouse clicks and keyboard clicks are untouched.

2. Matchup board tap targets shrink on phones (<=640px): the stat row
   that opens the game sheet stops being a full-width tap target (only
   its explicit .mb-gs-btn button opens the sheet; the client handler
   gates stat-row clicks to it), and the drive bar loses the invisible
   ::after strip that grew its hit area. Desktop keeps both full taps.
   The player name was already the only player-modal target on the
   board and stays that way.
"""
import pathlib
import re

import pytest

pytest.importorskip("flask")

ROOT = pathlib.Path(__file__).resolve().parents[1]
JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
MATCHUPS = (ROOT / "dashboard_services" / "matchups.py").read_text(encoding="utf-8")


def _mobile_mb_block():
    """The @media (max-width: 640px) block that holds the .mb-cell rules."""
    idx = CSS.index(".mb-cell { padding: 7px 8px; }")
    start = CSS.rindex("@media (max-width: 640px)", 0, idx)
    return CSS[start:CSS.index("\n}\n", idx)]


def test_guard_lives_in_core_bundle_before_marker():
    marker = JS.index("// @public-js:core-end")
    guard = JS.index("installScrollTapGuard")
    assert guard < marker
    assert "window.__brScrollTapGuardInstalled" in JS
    # The installed flag is checked before any listener is registered, so
    # a double include of the bundle never registers the guard twice.
    assert "if (window.__brScrollTapGuardInstalled) return;" in JS


def test_guard_tracks_touch_travel_past_slop():
    assert "var SLOP_PX = 10;" in JS
    assert "Math.abs(t.clientX - startX) > SLOP_PX" in JS
    assert "Math.abs(t.clientY - startY) > SLOP_PX" in JS
    # Only a single-touch gesture is tracked; pinch etc. never arms it.
    assert "e.touches.length !== 1" in JS


def test_guard_suppresses_only_the_click_a_scroll_produces():
    assert "var SUPPRESS_MS = 500;" in JS
    assert "suppressUntil = Date.now() + SUPPRESS_MS" in JS
    # Capture phase, so it runs before the player-modal / game-sheet
    # delegated handlers, and it consumes the window after one click.
    click = JS.index("document.addEventListener('click', function (e) {\n    if (!suppressUntil")
    assert "suppressUntil = 0;" in JS[click:click + 400]
    assert "e.stopImmediatePropagation" in JS[click:click + 400]
    assert 0 < JS.index("}, true);", click) - click < 400


def test_guard_never_arms_without_touch():
    # No mousedown / pointerdown arming: desktop clicks are never eaten.
    guard = JS[JS.index("installScrollTapGuard"):JS.index("recordGuestLeagueView")]
    assert "mousedown" not in guard
    assert "pointerdown" not in guard
    assert "keydown" not in guard


def test_stat_row_renders_explicit_game_sheet_button():
    assert "class='mb-gs-btn'" in MATCHUPS
    assert "aria-label='Open game sheet'" in MATCHUPS
    # The button carries no team of its own: the row keeps the single
    # data-gs-team the existing game-sheet tests and handler rely on.
    btn_start = MATCHUPS.index("gs_btn = (")
    btn = MATCHUPS[btn_start:MATCHUPS.index(")", btn_start)]
    assert "data-gs-team" not in btn


def test_gs_button_chevrons_point_inward():
    # Minimal chevron (Kaedon, 2026-12-06): the left player's glyph is
    # › (points right, toward the centre rail) and the right player's
    # is ‹ (points left, toward the centre rail); the right stat row is
    # rendered with side="right" so it picks the flipped glyph.
    assert "'&#8249;' if side == 'right' else '&#8250;'" in MATCHUPS
    assert 'side="right"' in MATCHUPS


def test_game_sheet_handler_gates_stat_rows_to_the_button_on_mobile():
    handler = JS.index("e.target.closest('.mb-fld-link, .mb-stat-row[data-gs-team]')")
    gate = JS[handler:handler + 1400]
    assert "window.matchMedia('(max-width: 640px)').matches" in gate
    assert "e.target.closest('.mb-gs-btn')" in gate
    # The gate returns before the sheet opens, and before stopPropagation,
    # so a tap on the inert row does not disturb anything else.
    assert gate.index("mb-gs-btn") < gate.index("openSheetForTeam")


def test_gs_button_hidden_on_desktop_shown_on_phones():
    assert ".mb-gs-btn { display: none; }" in CSS
    block = _mobile_mb_block()
    assert ".mb-gs-btn { display: inline-flex;" in block
    # A real tap target, per the recommendation: 44px wide and ~40px
    # tall even though the visible glyph is only ~16px.
    assert "min-width: 44px" in block
    assert "min-height: 40px" in block
    # Bare chevron (Kaedon, 2026-12-06): no box, border or background,
    # and the glyph in muted slate rather than the accent navy box.
    btn_rule = block[block.index(".mb-gs-btn { display: inline-flex;"):]
    btn_rule = btn_rule[:btn_rule.index("}")]
    assert "border: none" in btn_rule
    assert "background: transparent" in btn_rule
    assert "color: var(--text-muted)" in btn_rule
    assert "font-size: 16px" in btn_rule
    assert "border: 1px solid" not in btn_rule
    assert "var(--card-soft)" not in btn_rule
    # The banned pill radius never appears (forbidden in dashboard.css
    # by the scorers / standings / teams contract tests).
    assert "border-radius: 999px" not in CSS


def test_stat_row_is_inert_scroll_surface_on_phones():
    block = _mobile_mb_block()
    assert ".mb-stat-row[data-gs-team] { display: flex;" in block
    assert "cursor: default; }" in block
    # Right side mirrors: its button sits at the centre-rail edge.
    assert ".mb-stat-row.mb-cell-r[data-gs-team] { flex-direction: row-reverse; }" in block


def test_drive_bar_hit_area_shrinks_on_phones_only():
    block = _mobile_mb_block()
    assert ".mb-fld-link::after { inset: 0; }" in block
    # Desktop keeps the grown hit area the slim track needs.
    assert '.mb-fld-link::after { content: ""; position: absolute; inset: -6px 0; }' in CSS


def test_rendered_slide_has_button_inside_tappable_stat_rows(monkeypatch):
    pytest.importorskip("pandas")
    import tests.test_matchup_game_sheet as gs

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
    html = gs._render_slide(monkeypatch, weekly, matchup)
    # One button per tappable stat row, and the row count is unchanged.
    assert html.count("mb-gs-btn") == html.count("data-gs-team=") == 2
    assert re.search(r"data-gs-team='BUF'[^>]*>.{0,400}mb-gs-btn", html, re.S)
    # The chevrons point inward: the left (BUF) row's button carries
    # › and the right (MIA) row's button carries ‹.
    assert re.search(r"data-gs-team='BUF'.{0,600}?&#8250;", html, re.S)
    assert re.search(r"data-gs-team='MIA'.{0,600}?&#8249;", html, re.S)
    assert "&#8249;" not in html.split("data-gs-team='MIA'")[0]
    # Inert slides (no stats) render no button.
    html2 = gs._render_slide(monkeypatch, {}, matchup)
    assert "mb-gs-btn" not in html2


def test_solo_stat_row_extends_across_centre_column(monkeypatch):
    # Kaedon (2026-12-19): a lone stat line (Purdy's, with the other
    # QB not started) wrapped to three lines in its half while the
    # centre column beside its game-sheet chevron sat vacant. A solo
    # row spans that column too; paired rows keep their halves.
    pytest.importorskip("pandas")
    import tests.test_matchup_game_sheet as gs

    matchup = {
        "left": {"name": "Left", "roster_id": "1", "pts_total": 12.0,
                 "starters": [{"pid": "1", "name": "Starter QB", "pos": "QB",
                               "nfl": "BUF", "pts": 12.0}], "bench": []},
        "right": {"name": "Right", "roster_id": "2", "pts_total": 9.0,
                  "starters": [{"pid": "9", "name": "Right RB", "pos": "RB",
                                "nfl": "MIA", "pts": 9.0}], "bench": []},
    }
    only_right = {"MIA": {"RB": {"right rb": {"rush_att": 12, "rush_yds": 80}}}}
    html = gs._render_slide(monkeypatch, only_right, matchup)
    assert "mb-stat-span-r-solo" in html
    assert "mb-stat-span-l-solo" not in html

    both = {
        "BUF": {"QB": {"starter qb": {"pass_yds": 200}}},
        "MIA": {"RB": {"right rb": {"rush_att": 12, "rush_yds": 80}}},
    }
    html2 = gs._render_slide(monkeypatch, both, matchup)
    assert "mb-stat-span-r-solo" not in html2
    assert "mb-stat-span-l-solo" not in html2

    assert ".mb-stat-span-l-solo { grid-column: 1 / 4; }" in CSS
    assert ".mb-stat-span-r-solo { grid-column: 3 / 6; }" in CSS
    # The chevron anchors to the inner edge of the player's segment,
    # pointing in at the position pill (Kaedon, 2026-12-19, stated as
    # a layout rule after two text-relative attempts): the glyph
    # aligns to the tap target's segment-side edge. Solo rows span
    # the pill column; their button box sits IN that column and the
    # glyph flips to the box's other edge, landing on the same
    # boundary without shrinking the text box (an offset margin
    # pushed full stat lines to three rows, 2026-12-20).
    assert ".mb-stat-row.mb-cell-r[data-gs-team] .mb-gs-btn { justify-content: flex-start; }" in CSS
    assert ".mb-stat-row:not(.mb-cell-r)[data-gs-team] .mb-gs-btn { justify-content: flex-end; }" in CSS
    assert ".mb-stat-row.mb-stat-span-r-solo[data-gs-team] .mb-gs-btn { justify-content: flex-end; }" in CSS
    assert ".mb-stat-row.mb-stat-span-l-solo[data-gs-team] .mb-gs-btn { justify-content: flex-start; }" in CSS
    assert ".mb-gs-btn { margin-left: 44px; }" not in CSS
    assert ".mb-gs-btn { margin-right: 44px; }" not in CSS


def test_scorezone_moments_titles_flip_in_dark_mode():
    # Kaedon (2026-12-19): "ScoreZone Moments" read navy-on-dark in
    # dark mode. Every navy Moments title gets a dark override.
    for cls in (".rzm-row-title", ".rzm-modal-title", ".rzm-tl-who", ".rzm-foot-num"):
        assert f':root[data-theme="dark"] {cls}' in CSS


def test_live_points_grow_beyond_projection_size(monkeypatch):
    # Kaedon (2026-12-19): once the points are real (game in progress,
    # live projection still under them), the number grows a bit --
    # bigger than the projection-only figure, short of the final size.
    pytest.importorskip("pandas")
    from dashboard_services import matchups as mmod

    monkeypatch.setattr(mmod, "load_teams_index", lambda: {})
    monkeypatch.setattr(mmod, "build_offense_rankings", lambda *_: {})
    weekly = {"SF": {"QB": {"b. purdy": {"pass_yds": 200}}}}
    monkeypatch.setattr(mmod, "load_week_stats", lambda *_: weekly)
    monkeypatch.setattr(mmod, "load_week_schedule", lambda *_: [])
    monkeypatch.setattr(mmod, "build_team_schedule_lookup", lambda rows: {})
    monkeypatch.setattr(mmod, "_sleeper_skill_stat_line", lambda *a, **k: None)
    matchup = {
        "left": {"name": "Left", "roster_id": "1", "pts_total": 0.0,
                 "starters": [{"pid": "2", "name": "G. Smith", "pos": "QB",
                               "nfl": "NYJ", "pts": 0}], "bench": []},
        "right": {"name": "Right", "roster_id": "2", "pts_total": 22.6,
                  "starters": [{"pid": "1", "name": "B. Purdy", "pos": "QB",
                                "nfl": "SF", "pts": 22.6}], "bench": []},
    }
    html = mmod.render_matchup_slide(
        "2026", matchup, 15, 15, {"1": "in_progress"}, {"1": 25.0}, {}, {}, {})
    # Purdy: real points with a live projection under them -> grown.
    assert "mb-a mb-live-pts" in html
    assert "<span class='mb-pj'>" in html
    # The growth is scoped to the live state only: the projection-only
    # and final sizes are untouched (their own rules, asserted in
    # test_live_badge_and_mb_final.py).
    assert CSS.count(".mb-a.mb-live-pts { font-size: 19px; }") == 1
    assert ".mb-a.mb-live-pts { font-size: 24px; }" in CSS
    # The Weekly Hub density block must not flatten the ladder back
    # to its 18px base (it had final pinned at 18px, which is why
    # points never grew on the hub). The hub ladder now runs the
    # other way from the old one: finished (21px) sits just under
    # live (22px), calmer than live per Kaedon's ruling.
    assert ".weekly-hub .mb-a.mb-live-pts { font-size: 22px; }" in CSS
    assert ".weekly-hub .mb-a.mb-final { font-size: 21px; }" in CSS
    assert ".weekly-hub .mb-a.mb-final { font-size: 18px; }" not in CSS


def test_carousel_view_preserved_across_repaints():
    # Kaedon (2026-12-19): the page repaints and changes the matchup
    # he is looking at. The carousel helpers capture the visible
    # slide's pairing and restore it by identity after a repaint.
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "window.brCaptureCarouselView = function" in js
    assert "window.brRestoreCarouselView = function" in js
    capture = js[js.index("window.brCaptureCarouselView"):]
    assert 'getAttribute("data-mb-left-rid")' in capture[:900]
    restore = js[js.index("window.brRestoreCarouselView"):]
    restore = restore[:2600]
    # The restore jump is INSTANT (Kaedon 2026-12-21): the track's CSS
    # scroll-behavior: smooth would otherwise animate a plain
    # scrollLeft assignment from slide 0 through every intermediate
    # slide on each repaint, and the Win % Graph's close-on-scroll
    # listener would read an early slide as nearest mid-animation and
    # close a graph that had just been transplanted onto a later
    # slide. The restore suppresses smooth for the one jump, stamps
    # the track so the listener ignores the scroll it fires, and puts
    # the CSS behavior back.
    assert "track.style.scrollBehavior = 'auto'" in restore
    assert "track.scrollLeft = slides[target].offsetLeft" in restore
    assert "track.__brCarouselRestoredAt = Date.now();" in restore
    assert "track.style.scrollBehavior = prevBehavior" in restore
    # Both hub repaint paths (week-change handler incl. pull-to-refresh,
    # and the 20 s live auto-refresh) capture before and restore after.
    page = (ROOT / "dashboard_services" / "pages" / "weekly_hub_page.py").read_text(
        encoding="utf-8"
    )
    assert page.count("brCaptureCarouselView(matchupsContainer)") == 2
    assert page.count("brRestoreCarouselView(matchupsContainer,") == 2
    # An open Win % Graph survives both repaints too (Kaedon,
    # 2026-12-19: the poll wiped his open graph): the live panel is
    # stashed before the swap and transplanted after, the same
    # helpers the page-root swap uses, so only numbers change.
    assert page.count("brWinGraphStash(matchupsContainer)") == 2
    assert page.count("brWinGraphRestore(matchupsContainer,") == 2
