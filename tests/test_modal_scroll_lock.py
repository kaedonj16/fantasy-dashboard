"""Background scroll lock for every overlay (Kaedon, 2026-11-26).

When any modal, popover, dropdown or sheet is open, scrolling must
move only that overlay, never the page behind it. The lock is central:
one br-scroll-lock module in app.js core watches the whole overlay
family with a MutationObserver and pins the body (position:fixed at
the saved scroll offset, the iOS-proven technique, since body
overflow:hidden alone does not stop touch scrolling in iOS Safari),
plus a touchmove guard so a drag only proceeds when a scrollable
element inside the overlay can still consume it. dashboard.css stops
scroll chaining at each overlay's boundary with overscroll-behavior.

These guards pin the wiring so a future overlay refactor cannot
silently drop a family member from the lock, and so the lock module
stays in app.js CORE (before the @public-js:core-end marker): the
More sheet, changelog and assistant live in core and on lite pages
that never load the feature bundle.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CSS = (ROOT / "static" / "dashboard.css").read_text()
APP_JS = (ROOT / "static" / "app.js").read_text()
TI_PAGE = (ROOT / "dashboard_services" / "pages" / "trade_intel_page.py").read_text()

LOCK_START = APP_JS.index("/* br-scroll-lock:start */")
LOCK_END = APP_JS.index("/* br-scroll-lock:end */")
LOCK_JS = APP_JS[LOCK_START:LOCK_END]
CORE_END = APP_JS.index("// @public-js:core-end")


def _block(css, selector, start=0):
    """Return the declaration block body for the first `selector { ... }`."""
    i = css.index(selector, start)
    j = css.index("{", i)
    k = css.index("}", j)
    return css[j + 1:k]


def test_lock_module_lives_in_app_js_core():
    # The More sheet / changelog / assistant are core UI; a lock that
    # only ships in the lazy feature bundle would miss them.
    assert LOCK_START < CORE_END


def test_lock_module_is_refcounted_and_restores_scroll_position():
    assert "window.brScrollLock" in LOCK_JS
    assert "acquire" in LOCK_JS and "release" in LOCK_JS
    assert "manualCount" in LOCK_JS
    # iOS technique: pin the body at the saved offset, restore exactly.
    # Renders where body itself is the scroller skip the pin (it would
    # collapse the body's scroll box) and freeze via the CSS class.
    assert "position = 'fixed'" in LOCK_JS
    assert "bodyIsScroller()" in LOCK_JS
    assert "pageScrollY()" in LOCK_JS
    assert "window.scrollTo(0, y)" in LOCK_JS
    assert "'br-scroll-locked'" in LOCK_JS


def test_lock_module_watches_the_whole_overlay_family():
    for selector in (
        ".player-modal-overlay",   # player modal + breakout modal
        ".team-modal-overlay",     # team modal / drawer
        ".for-modal-overlay",      # Front Office modal
        ".rzm-modal-overlay",      # ScoreZone / redzone modal
        "#brRefreshOverlay",       # refresh-data loading modal
        ".modal-overlay",          # generic page modals
        ".signin-modal-overlay",   # sign-in / claim modal
        ".scm-overlay",            # share-card modals
        ".sub-welcome-overlay",    # subscription welcome dialog
        "#tiTradesOverlay",        # Trade Intel trades modal
        "#rkModal",                # rookie / prospect modal
        "#brMoreSheet.open",       # mobile More bottom sheet (.br-sheet)
        "#brSearchScreen.open",    # full-screen mobile search
        ".rz-bs-sheet",            # ScoreZone box-score sheet
        ".nt-sheet",               # NFL Teams box-score sheet
        ".br-asst-popup",          # assistant panel
        ".changelog-dropdown",     # scrollable popover
        ".settings-dropdown",      # popover
        '[data-br-modal-open="true"]',
    ):
        assert selector in LOCK_JS, selector
    # DOM state is the trigger (every close path shares it), observed
    # for the class/style/hidden flips the family uses to show + hide.
    assert "MutationObserver" in LOCK_JS
    assert "attributeFilter: ['class', 'style', 'hidden']" in LOCK_JS


def test_touch_guard_only_lets_overlay_scrollers_consume_drags():
    assert "addEventListener('touchmove'" in LOCK_JS
    assert "{ passive: false }" in LOCK_JS
    assert "preventDefault()" in LOCK_JS
    # The guard honours whichever axis the gesture moves on, so
    # intentional inner horizontal scrollers keep working (PR #3113).
    assert "overflowX" in LOCK_JS and "overflowY" in LOCK_JS
    # Pinch and form controls are not page scroll; never blocked.
    assert "e.touches.length !== 1" in LOCK_JS
    assert "'INPUT'" in LOCK_JS and "'CANVAS'" in LOCK_JS


def _rule(css, selector):
    """Selector prelude + declaration block for the first matching rule."""
    i = css.index(selector)
    k = css.index("}", i)
    return css[i:k]


def test_css_stops_scroll_chaining_at_overlay_boundaries():
    # The containment section must live BEFORE the first MERGED marker:
    # scripts/merge_icon_css.py rebuilds everything from that marker
    # onward, so a section inside the merged region is deleted by the
    # re-merge and test_merge_script_is_idempotent fails (PR #3285 CI).
    assert CSS.index("SCROLL CONTAINMENT") < CSS.index("MERGED: icons.css")
    # Scope to the containment section: these selector names also
    # appear in earlier rules elsewhere in the sheet.
    section = CSS[CSS.index("SCROLL CONTAINMENT"):]
    bodies = _rule(section, ".player-modal-body,")
    assert "overscroll-behavior: contain" in bodies
    for selector in (
        ".team-modal-body",
        ".for-modal-body",
        ".rzm-modal-body",
        ".td-body",
        ".br-asst-body",
        ".br-sheet-panel",
        ".changelog-dropdown",
        ".rz-bs-body",
        ".nt-sheet-body",
        "#rkModalContent",
    ):
        assert selector in bodies, selector
    shells = _rule(section, ".player-modal-overlay,")
    assert "overscroll-behavior: none" in shells
    for selector in (".team-modal-overlay", ".for-modal-overlay",
                     ".rzm-modal-overlay", ".br-refresh-modal-overlay",
                     ".modal-overlay",
                     "#tiTradesOverlay", ".br-sheet-scrim",
                     ".rz-bs-backdrop", ".nt-sheet-backdrop",
                     ".br-asst-scrim"):
        assert selector in shells, selector
    locked = _block(CSS, "html.br-scroll-locked body {")
    assert "overflow: hidden" in locked
    assert "overscroll-behavior: none" in locked


def test_trade_intel_trades_body_contains_overscroll():
    body = _block(TI_PAGE, ".ti-trades-body {{")
    assert "overscroll-behavior: contain" in body


def test_root_scrollbar_is_auto_with_a_stable_gutter():
    # Kaedon, 2026-12-07: the page scrollbar sat visible while idle and
    # the top nav changed width when a popover opened. overflow-y:
    # scroll forced the bar to draw permanently; the scroll lock's
    # overflow: hidden then removed it, handing its width to the
    # layout. The bar must draw only on scroll (auto) while the gutter
    # stays reserved in both states, so the width never moves.
    html = _block(CSS, "\nhtml {")
    assert "overflow-y: auto" in html
    assert "overflow-y: scroll" not in html
    assert "scrollbar-gutter: stable" in html
    locked = _block(CSS, "\nhtml.br-scroll-locked {")
    assert "scrollbar-gutter: stable" in locked
    # ...and never on the locked body rule: a gutter inside body would
    # shrink the layout by the bar's width instead of preserving it.
    locked_body = _block(CSS, "html.br-scroll-locked body {")
    assert "scrollbar-gutter" not in locked_body


def test_body_scroller_detection_survives_overlay_inline_overflow():
    # Kaedon, 2026-12-13: the player modal (and the team / Front Office
    # modals) set body overflow:hidden synchronously in their open path,
    # a frame before the lock samples the page. bodyIsScroller must not
    # take that masked 'hidden' at face value: in a body-scroller render
    # the pin it triggered double-shifted the page by its scroll offset
    # and dragged the document end into view behind the overlay (the
    # solid slate band behind the player modal). The fallback reads the
    # body's own scroll offset, which an overlay cannot fake.
    assert "oy === 'hidden' && body.scrollTop > 0" in LOCK_JS
    assert "window.scrollY || window.pageYOffset" in LOCK_JS


def test_browser_player_modal_open_does_not_shift_body_scrolled_page():
    # Behavioural companion to the guard above, in a real browser with
    # the real dashboard.css and the real lock module: open an overlay
    # exactly the way openPlayerModal does (append, then inline
    # overflow:hidden, then focus) at a mid-page body scroll and at the
    # bottom. The page behind must not move, the lock must engage, and
    # closing must restore the scroll position exactly. A window-
    # scroller render must still take the pin path.
    playwright = pytest.importorskip("playwright.sync_api")
    pw = playwright.sync_playwright().start()
    try:
        browser = pw.chromium.launch(headless=True)
    except Exception:
        pw.stop()
        pytest.skip("Chromium is not installed")
    try:
        lock_js = APP_JS[LOCK_START:LOCK_END]
        rows = "".join(
            f'<div style="height:90px;border-bottom:1px solid #ddd">row {i}</div>'
            for i in range(40)
        )
        shell = (
            "<!DOCTYPE html><html><head><meta charset=utf-8>"
            f"<style>{CSS}</style></head><body>"
            f'<div id="app-scale"><main id="page-root">{rows}</main></div>'
            '<footer class="site-footer"><div class="site-footer-inner">footer</div></footer>'
            f"<script>{lock_js}</script></body></html>"
        )
        open_js = """() => {
          const o = document.createElement('div');
          o.className = 'player-modal-overlay';
          const m = document.createElement('div');
          m.className = 'player-modal'; m.id = 'playerModal';
          m.innerHTML = '<button class="player-modal-close">x</button>'
            + '<div class="player-modal-body" style="height:300px;overflow-y:auto">b</div>';
          o.appendChild(m); document.body.appendChild(o);
          document.body.style.overflow = 'hidden';
          m.querySelector('.player-modal-close').focus();
        }"""
        state_js = """() => {
          const bd = document.body;
          const fr = document.querySelector('.site-footer').getBoundingClientRect();
          return {bodyST: bd.scrollTop, footerTop: Math.round(fr.top),
                  bodyPos: getComputedStyle(bd).position,
                  locked: document.documentElement.classList.contains('br-scroll-locked')};
        }"""
        page = browser.new_page(viewport={"width": 1920, "height": 959})
        page.set_content(shell)
        page.wait_for_timeout(300)
        for target in (1400, 100000):
            page.evaluate(f"() => {{ document.body.scrollTop = {target}; }}")
            page.wait_for_timeout(200)
            before = page.evaluate(state_js)
            assert before["bodyST"] > 0 and not before["locked"]
            page.evaluate(open_js)
            page.wait_for_timeout(900)
            opened = page.evaluate(state_js)
            assert opened["locked"], opened
            # No pin, no shift: the regression pinned the body and moved
            # the footer up by the full scroll offset.
            assert opened["bodyPos"] != "fixed", opened
            assert opened["footerTop"] == before["footerTop"], (before, opened)
            assert opened["bodyST"] == before["bodyST"], (before, opened)
            page.evaluate("""() => {
              document.querySelector('.player-modal-overlay').remove();
              document.body.style.overflow = '';
            }""")
            page.wait_for_timeout(900)
            closed = page.evaluate(state_js)
            assert not closed["locked"], closed
            assert closed["bodyST"] == before["bodyST"], (before, closed)
            assert closed["footerTop"] == before["footerTop"], (before, closed)
        # Window-scroller render: the pin path must still engage.
        page2 = browser.new_page(viewport={"width": 1920, "height": 959})
        page2.set_content(shell.replace(
            "</style>", "html, body { height: auto; } body { overflow-y: visible; }</style>"))
        page2.wait_for_timeout(300)
        page2.evaluate("() => window.scrollTo(0, 1200)")
        page2.wait_for_timeout(200)
        y_before = page2.evaluate("() => window.scrollY")
        if y_before > 0:  # only meaningful if this render really window-scrolls
            page2.evaluate(open_js)
            page2.wait_for_timeout(900)
            opened2 = page2.evaluate(state_js)
            assert opened2["locked"], opened2
            assert opened2["bodyPos"] == "fixed", opened2
    finally:
        browser.close()
        pw.stop()
