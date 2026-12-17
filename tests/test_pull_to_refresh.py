"""Pull-to-refresh (PWA, v1) contracts.

The gesture controller lives in static/app.js before the
@public-js:core-end marker (so it ships in the core/public bundles),
delimited by /* br-ptr:start */ .. /* br-ptr:end */ so the Node harness
can extract and drive the REAL controller with fake DOM/touch events.

Pages opt in by registering window.brPageRefresh() returning a promise:
ScoreZone (its proven _manualRefresh path) and the Weekly Hub (which
re-invokes its existing #hubWeek week-change handler). Pages without a
hook get no gesture and no reload fallback.

The pull itself delegates to window.brRefreshLeague (doRefresh), the
single refresh pipeline: it expires the league, then runs the hook (or
the section tier), and settles the shared modal. The controller only
owns the gesture and its chip; it calls the hook directly only on a
fallback path where doRefresh never installed.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
DASHBOARD_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
WEEKLY_HUB_PY = (
    ROOT / "dashboard_services" / "pages" / "weekly_hub_page.py"
).read_text(encoding="utf-8")


# ── Controller placement + shape ─────────────────────────────────────────────
def test_controller_is_in_the_core_bundle_before_the_marker():
    start = APP_JS.index("/* br-ptr:start */")
    end = APP_JS.index("/* br-ptr:end */")
    core_end = APP_JS.index("// @public-js:core-end")
    assert start < end < core_end


def test_controller_is_touch_only_and_hook_gated():
    start = APP_JS.index("/* br-ptr:start */")
    end = APP_JS.index("/* br-ptr:end */")
    block = APP_JS[start:end]
    assert "addEventListener('touchstart'" in block
    # Hook-gated through ptrHook(): the page's own brPageRefresh when it
    # registered one, else the shared targeted section refresh when it
    # is eligible on this page. Neither means no gesture.
    assert "function ptrHook()" in block
    assert "typeof window.brPageRefresh === 'function'" in block
    assert "window.brSectionRefreshEligible()" in block
    assert "if (!ptrHook()) { veto('no-hook'); return; } // no hook, no gesture" in block
    # No reload fallback for pages without a hook.
    assert "location.reload" not in block


def test_h_scroller_is_a_deferred_direction_check_not_a_touchstart_block():
    # Regression (2026-11-08): blockedTarget() used to reject at touchstart
    # any touch with a horizontal-scroller ancestor. Every touch inside the
    # Weekly Hub matchup board has .m-track (overflow-x:auto) in its
    # ancestry, so PTR from the board never started. The h-scroller
    # predicate now lives in hScrollerTarget() and only makes the touch a
    # provisional (deferredH) candidate; touchmove decides by direction.
    start = APP_JS.index("/* br-ptr:start */")
    end = APP_JS.index("/* br-ptr:end */")
    block = APP_JS[start:end]
    assert "function hScrollerTarget(node)" in block
    assert "deferredH" in block
    assert "deferredH = hScrollerTarget(e.target);" in block
    # The horizontal-scroller predicate (wide content + overflowX auto /
    # scroll) must NOT come back inside blockedTarget(): everything between
    # blockedTarget's start and hScrollerTarget's start is the hard-block
    # path, and the overflowX probe belongs to the deferred one.
    hard = block[block.index("function blockedTarget"):block.index(
        "function hScrollerTarget")]
    assert "scrollWidth > node.clientWidth" not in hard
    deferred = block[block.index("function hScrollerTarget"):]
    assert "scrollWidth > node.clientWidth" in deferred
    # The harness drives both directions on an h-scroller target.
    harness = (ROOT / "tests" / "pull_to_refresh_harness.mjs").read_text(
        encoding="utf-8")
    assert "horizontal-scroller target + vertical pull = refresh" in harness
    assert ("horizontal-scroller target + horizontal drag = scroller keeps "
            "gesture") in harness


def test_overscroll_contain_stays_so_android_cannot_double_fire():
    assert "overscroll-behavior-y: contain;" in DASHBOARD_CSS


def test_indicator_css_lives_before_the_merged_icons_marker():
    ptr = DASHBOARD_CSS.index(".br-ptr {")
    merged = DASHBOARD_CSS.index("MERGED: icons.css")
    assert ptr < merged
    assert ".br-ptr-spinner" in DASHBOARD_CSS
    assert "@keyframes br-ptr-spin" in DASHBOARD_CSS
    # Spinner is a CSS border ring; the indicator block has no icon font/emoji hook.
    block = DASHBOARD_CSS[ptr:merged]
    assert "border-top-color" in block
    assert "font-awesome" not in block.lower()


def test_modal_gate_counts_only_visible_overlays():
    # Regression (2026-12-03): modalOpen() was a presence-only
    # querySelector. #brRefreshOverlay is created lazily by
    # showRefreshOverlay() and hidden with display:none only, so it
    # stays in the DOM forever; after ANY refresh modal in the session
    # (app-open auto-revalidate, Refresh Data, a first pull), every
    # later touchstart on ScoreZone read a modal as open and PTR never
    # started. The gate must test visibility, like the scroll-lock
    # module's isShown(), while a visible overlay still blocks.
    start = APP_JS.index("/* br-ptr:start */")
    end = APP_JS.index("/* br-ptr:end */")
    block = APP_JS[start:end]
    assert "function modalShown(el)" in block
    assert "el.style.display === 'none'" in block
    assert "cs.display === 'none'" in block
    assert "cs.visibility === 'hidden'" in block
    assert "getClientRects" in block
    assert "querySelectorAll" in block
    assert "if (modalShown(els[i])) return true;" in block
    # The refresh overlay really is display-toggled, never removed:
    # its hide path sets display:none and its show path display:flex.
    assert "el.style.display = 'none';" in APP_JS
    assert "el.style.display = 'flex';" in APP_JS
    # The harness drives both states of the persisted overlay.
    harness = (ROOT / "tests" / "pull_to_refresh_harness.mjs").read_text(
        encoding="utf-8")
    assert "hidden #brRefreshOverlay in DOM = pull still refreshes" in harness
    assert "visible #brRefreshOverlay = no gesture" in harness


def test_armed_touchcancel_fires_and_vetoes_are_recorded():
    # Regression (2026-12-14): pull-to-refresh was dead on ScoreZone on
    # iOS while Matchup worked. iOS fires touchcancel when a live
    # re-render replaces the element under the finger (ScoreZone churns
    # its DOM on every play/poll during games), and the cancel handler
    # silently retracted even an armed pull: no chip, no refresh, no
    # trace. An armed cancel now fires exactly like a release, an
    # unarmed one records itself, and every touchstart veto names
    # itself in window.__brPtrDiag so a dead pull on a real phone is
    # diagnosable after the fact.
    start = APP_JS.index("/* br-ptr:start */")
    end = APP_JS.index("/* br-ptr:end */")
    block = APP_JS[start:end]
    assert "window.__brPtrDiag = diag;" in block
    assert "veto('modal')" in block
    assert "veto('scrolled')" in block
    assert "veto('blocked-target')" in block
    cancel = block[block.index("addEventListener('touchcancel'"):]
    assert "diag.armedCancels++;" in cancel
    assert "if (wasPull >= THRESHOLD && ptrHook())" in cancel
    assert "veto('cancelled');" in cancel
    # The harness drives the armed/unarmed/foreign cancel paths.
    harness = (ROOT / "tests" / "pull_to_refresh_harness.mjs").read_text(
        encoding="utf-8")
    assert "armed pull + touchcancel = refresh fires" in harness
    assert "unarmed pull + touchcancel = no refresh, veto recorded" in harness
    assert "diagnostics name each touchstart veto" in harness


def test_more_sheet_is_named_and_touchstarts_inside_sheets_are_vetoed():
    # Regression (2026-12-16): pull-to-refresh fired from inside the
    # mobile More sheet (pulling in it, swiping down to dismiss it).
    # Root cause: modalOpen()'s selector named '.br-more-sheet.open',
    # a class the sheet never carries — the sheet is #brMoreSheet with
    # classes 'br-sheet open' (app.py renders it, sheetOpen() checks
    # the 'open' class, and the scroll-lock module's overlay list has
    # used '#brMoreSheet.open' all along). The gate therefore never
    # saw the More sheet. Two independent guards now cover it: the
    # selector names the sheet by id, and a touch that STARTS inside
    # any sheet/modal is vetoed by ancestry (sheetTarget), which
    # needs no selector at all.
    start = APP_JS.index("/* br-ptr:start */")
    end = APP_JS.index("/* br-ptr:end */")
    block = APP_JS[start:end]
    assert "#brMoreSheet.open" in block
    assert "#brSearchScreen.open" in block
    assert "function sheetTarget(node)" in block
    assert "if (sheetTarget(e.target)) { veto('sheet-target'); return; }" in block
    assert "'br-sheet'" in block
    # The sheet veto sits with the other touchstart gates, before the
    # candidate is created.
    assert block.index("veto('sheet-target')") < block.index("candidate = true;")
    # The harness drives the sheet cases (its querySelectorAll is
    # selector-blind, so the ancestry veto is what it exercises).
    harness = (ROOT / "tests" / "pull_to_refresh_harness.mjs").read_text(
        encoding="utf-8")
    assert "pull starting inside open More sheet = no gesture" in harness
    assert "swipe-down-to-dismiss inside More sheet = no refresh" in harness
    assert "closed More sheet in DOM = pull still refreshes" in harness


def test_eligibility_is_captured_at_touchstart_never_reearned():
    # Regression (2026-12-16): a scroll that reaches the top in the
    # same motion could arm a refresh. Two holes: blockedTarget()'s
    # ancestor walk stopped 14 levels up, so a scroller above deep
    # card DOM was never seen at touchstart; and nothing watched the
    # touch's own scroller DURING the gesture, so a gesture that
    # scrolled an inner list down and back to its top accumulated
    # pull distance on the way back down. Now: the walk is unbounded,
    # the nearest scrollable ancestor is captured at touchstart, and
    # touchmove kills the gesture if that scroller has scrolled.
    start = APP_JS.index("/* br-ptr:start */")
    end = APP_JS.index("/* br-ptr:end */")
    block = APP_JS[start:end]
    hard = block[block.index("function blockedTarget"):block.index(
        "function hScrollerTarget")]
    assert "depth < 14" not in hard
    assert "depth++" not in hard
    assert "function innerScrollerOf(node)" in block
    assert "innerScroller = innerScrollerOf(e.target);" in block
    assert "if (innerScroller && innerScroller.scrollTop > 0)" in block
    assert "veto('scrolled-mid')" in block
    # Threshold and direction proof are eligibility-neutral and stay.
    assert "var THRESHOLD = 60;" in block
    assert "var SLOP = 10;" in block
    harness = (ROOT / "tests" / "pull_to_refresh_harness.mjs").read_text(
        encoding="utf-8")
    assert "one-motion scroll-up-to-top (deep inner scroller) = no refresh" in harness
    assert "inner scroller scrolls mid-gesture = gesture dead, no refresh" in harness
    assert "scroll-up-to-top = no refresh, fresh pull at top = refresh" in harness


def test_more_sheet_overscroll_is_contained():
    # A pull inside the More sheet must not chain through to the page
    # behind it: the sheet and its scrolling panels contain their
    # overscroll (the same contain the body already carries).
    sheet = DASHBOARD_CSS.index(".br-sheet {", DASHBOARD_CSS.index(
        "@media (max-width: 768px)"))
    block = DASHBOARD_CSS[sheet:sheet + 1400]
    assert "overscroll-behavior-y: contain;" in block
    panel = DASHBOARD_CSS.index(".br-sheet-panel {")
    assert "overscroll-behavior-y: contain;" in DASHBOARD_CSS[panel:panel + 400]


def test_game_sheet_ptr_latches_its_touchstart_top_capture():
    # The game-sheet controller applies the same rule inside the
    # sheet: at-top is captured and latched at touchstart, so a
    # gesture that begins with the sheet body scrolled can never
    # become a pull when the body reaches the top mid-gesture.
    start = APP_JS.index("/* gs-ptr:start */")
    end = APP_JS.index("/* gs-ptr:end */")
    block = APP_JS[start:end]
    assert "var startAtTop = false;" in block
    assert "startAtTop = true;" in block
    assert "if (!startAtTop)" in block
    assert "var THRESHOLD = 60;" in block
    harness = (ROOT / "tests" / "game_sheet_events_harness.mjs").read_text(
        encoding="utf-8")
    assert "gs scroll-up-to-top in one motion = no fetch, fresh pull fires" in harness
    assert "gs scroller scrolls mid-gesture = no fetch" in harness


# ── ScoreZone hook ────────────────────────────────────────────────────────────
def test_scorezone_manual_refresh_returns_its_promise():
    assert "return _refreshUserStream({ manual: true })" in SCOREZONE_JS
    assert "return _refresh({ manual: true })" in SCOREZONE_JS


def test_scorezone_registers_br_page_refresh_with_detach_guard():
    assert "window.brPageRefresh = _ptrPageRefresh;" in SCOREZONE_JS
    block = SCOREZONE_JS[
        SCOREZONE_JS.index("function _ptrPageRefresh()"):SCOREZONE_JS.index(
            "window.brPageRefresh = _ptrPageRefresh;"
        )
    ]
    assert "root.isConnected === false" in block
    assert "delete window.brPageRefresh" in block
    assert "return _manualRefresh();" in block


# ── Weekly Hub hook ───────────────────────────────────────────────────────────
def test_weekly_hub_registers_br_page_refresh():
    assert "window.brPageRefresh = function()" in WEEKLY_HUB_PY


def test_weekly_hub_hook_reinvokes_the_existing_week_change_handler():
    _h = WEEKLY_HUB_PY.index("window.brPageRefresh = function()")
    hook = WEEKLY_HUB_PY[_h:WEEKLY_HUB_PY.index("}})();", _h)]
    # Same handler, same week: dispatch the change event on #hubWeek
    # instead of fetching /api/weekly-week from a parallel loader.
    assert "sel.dispatchEvent(new Event('change'))" in hook
    assert "fetch(" not in hook
    # Settle signal is the handler's own loading state (sel.disabled),
    # and the scroll position is restored on completion.
    assert "sel.disabled" in hook
    assert "window.scrollTo(0, y)" in hook
    assert "sel.isConnected === false" in hook


# ── Behavioral harness (Node) ─────────────────────────────────────────────────
def test_ptr_controller_behavioral_harness():
    """Covers: no hook = no trigger; below threshold = no trigger; above
    threshold at the top = hook called once and no re-entry while the
    promise is pending; not at top / modal open / inner-scroller target /
    form field / horizontal gesture = no trigger."""
    node = shutil.which("node")
    if not node:
        import pytest

        pytest.skip("node not available for the JS behavioral harness")
    result = subprocess.run(
        [node, str(ROOT / "tests" / "pull_to_refresh_harness.mjs")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ALL PULL-TO-REFRESH HARNESS CHECKS PASSED" in result.stdout
