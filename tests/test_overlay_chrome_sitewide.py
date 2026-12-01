"""Site-wide top-bar chrome for popovers / modals (Kaedon, 2026-12-01).

"any where there is a popover, the top white bar should get blurred
too" — confirmed site-wide for all popovers/modals, with one explicit
exclusion (Kaedon, 2026-12-01): "only place I don't want it is on the
settings like scorezone and other places". Settings popovers/menus
keep their current behavior exactly.

The top white bar is two layers: the iOS status strip (OS chrome
painted from the theme-color meta; it cannot be literally blurred, so
it is matched to the scrim, the PR #3290 approach) and the sticky
.top-nav (z-index 100). Every full-screen overlay in dashboard.css is
position:fixed inset:0 at z >= 9998, so it already covers the nav;
what was missing outside the refresh modal was the theme-color
switch. That switch is now a shared, owner-refcounted helper
(window.brOverlayChrome) in the core of app.js, held by the refresh
modal under its own owner token and by the central br-scroll-lock
observer under the 'scroll-lock' token for the whole overlay family.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

CORE_END = APP_JS.index("// @public-js:core-end")


def _freshness_iife() -> str:
    start = APP_JS.index("// ── Discord + data-freshness")
    end = APP_JS.index("window.addEventListener('beforeunload'", start)
    return APP_JS[start:end]


def _scroll_lock() -> str:
    return APP_JS[APP_JS.index("/* br-scroll-lock:start */"):APP_JS.index("/* br-scroll-lock:end */")]


# ── Shared helper: static contract ──────────────────────────────────────────
def test_shared_overlay_chrome_helper_lives_in_the_core():
    # Above the core-end marker, so the generated guest bundle carries
    # it too (same placement rule as the refresh modal itself).
    assert APP_JS.index("window.brOverlayChrome = {") < CORE_END
    assert APP_JS.index("/* br-scroll-lock:start */") < CORE_END
    helper = APP_JS[APP_JS.index("function acquireOverlayChrome"):APP_JS.index("window.brOverlayChrome = {")]
    assert "overlayChromeOwners" in APP_JS
    assert "function releaseOverlayChrome" in APP_JS
    # First owner applies, last release restores.
    assert "overlayChromeOwnerCount() === 1" in helper
    assert "overlayChromeOwnerCount() === 0" in APP_JS


def test_refresh_modal_delegates_to_the_shared_helper():
    src = _freshness_iife()
    apply = src[src.index("function applyRefreshModalChrome"):src.index("function restoreRefreshModalChrome")]
    restore = src[src.index("function restoreRefreshModalChrome"):src.index("function clearRefreshModalTimer")]
    assert "acquireOverlayChrome('refresh-modal')" in apply
    assert "releaseOverlayChrome('refresh-modal')" in restore
    # The historical saved slot stays: syncThemeColor's deferral and
    # the refresh tests pin window.__brRefreshChrome.
    assert "window.__brRefreshChrome" in src


def test_settings_exclusion_is_explicit_in_code():
    # The helper itself refuses a settings acquire (opt-out at the
    # funnel, not an accident of wiring).
    helper = APP_JS[APP_JS.index("function acquireOverlayChrome"):APP_JS.index("function releaseOverlayChrome")]
    assert "opts.settings" in helper
    # And the scroll-lock chrome check names the settings surfaces.
    lock = _scroll_lock()
    excluded = lock[lock.index("CHROME_EXCLUDED_SELECTOR"):lock.index("function isChromeExcluded")]
    for sel in (".settings-dropdown", ".rz-set-pop", ".rz-set-backdrop",
                ".otc-settings-dropdown", 'data-br-chrome="off"'):
        assert sel in excluded
    assert "isChromeExcluded" in lock


def test_scroll_lock_reconcile_drives_the_chrome():
    lock = _scroll_lock()
    assert "function reconcileChrome()" in lock
    assert "chrome.acquire('scroll-lock')" in lock
    assert "chrome.release('scroll-lock')" in lock
    rec = lock[lock.index("function reconcile()"):lock.index("function queueReconcile")]
    assert "reconcileChrome();" in rec
    # Chrome family = lock family plus the dimmed surfaces that are
    # not themselves scroll-locked.
    assert "'.pp-signin-overlay'" in lock
    assert "'.tour-overlay-piece'" in lock


def test_fullscreen_overlays_already_cover_the_top_nav():
    # .top-nav is sticky at z-index 100; the blurred/dimmed overlays
    # are fixed inset:0 well above it, so their backdrop covers (and,
    # where they carry backdrop-filter, blurs) the nav itself. The
    # missing layer was the OS status strip, handled by the helper.
    nav = CSS[CSS.index(".top-nav {"):CSS.index(".nav-left {")]
    assert "z-index: 100" in nav
    for sel in (".player-modal-overlay {", ".signin-modal-overlay {",
                ".scm-overlay {", ".pp-signin-overlay {",
                ".br-refresh-modal-overlay {"):
        block = CSS[CSS.index(sel):CSS.index(sel) + 320]
        assert "position: fixed" in block, sel
        assert "var(--z-" in block, sel


# ── Shared helper: behavior (Node) ──────────────────────────────────────────
def _harness() -> str:
    lock_src = _scroll_lock()
    src = _freshness_iife()
    return r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
window.addEventListener = function(){};
window.scrollY = 0;
window.pageYOffset = 0;
window.scrollTo = function(){};
window.requestAnimationFrame = function(fn){ fn(); return 1; };
var moCallback = null;
var MutationObserver = function(cb){ moCallback = cb; };
MutationObserver.prototype.observe = function(){};
MutationObserver.prototype.disconnect = function(){};
window.MutationObserver = MutationObserver;
function makeClassList(){
  var set = {};
  return {
    add: function(c){ set[c] = true; },
    remove: function(c){ delete set[c]; },
    contains: function(c){ return !!set[c]; },
    toggle: function(){}
  };
}
function makeEl(){
  var listeners = {};
  return {
    id: '', className: '', style: {}, dataset: {},
    classList: makeClassList(),
    setAttribute: function(k, v){ this['_attr_' + k] = v; },
    getAttribute: function(k){ return this['_attr_' + k] || null; },
    addEventListener: function(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    removeEventListener: function(){},
    querySelector: function(){ return null; },
    querySelectorAll: function(){ return []; },
    getClientRects: function(){ return this.style.display === 'none' ? [] : [{ width: 100, height: 100 }]; },
    matches: function(){ return !!this._excluded; },
    closest: function(){ return this._excluded ? {} : null; }
  };
}
function meta(content){
  return { _c: content,
    getAttribute: function(){ return this._c; },
    setAttribute: function(n, v){ this._c = v; } };
}
var themeMeta = meta('#f8fafc');
var statusMeta = meta('default');
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var docEl = makeEl();
var body = makeEl();
body.scrollTop = 0; body.scrollHeight = 2000; body.clientHeight = 800;
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button,
  'br-theme-color': themeMeta, 'br-status-bar-style': statusMeta };
body.appendChild = function(el){ elements[el.id] = el; };
var openEls = [];
var document = {
  visibilityState: 'visible',
  documentElement: docEl,
  body: body,
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  querySelectorAll: function(){ return openEls; },
  addEventListener: function(){},
  createElement: function(){ return makeEl(); }
};
window.getComputedStyle = function(el){
  if (el === body) return { overflowY: '', overflowX: '' };
  return { display: (el.style && el.style.display) || '', visibility: 'visible', overflowY: '', overflowX: '' };
};
window.matchMedia = function(){ return { matches: true, addEventListener: function(){}, addListener: function(){} }; };
var setInterval = function(){ return 0; };
function fireMutation(){ if (moCallback) moCallback(); }
""" + lock_src + "\n" + src + r"""
(function(){
  var C = window.brOverlayChrome;
  if (!C) process.exit(2);
  // 1. Single acquire applies the scrim chrome; release restores.
  C.acquire('one');
  if (themeMeta._c !== '#0a192a' || statusMeta._c !== 'black') process.exit(3);
  if (!C.isActive() || C.ownerCount() !== 1) process.exit(4);
  C.release('one');
  if (themeMeta._c !== '#f8fafc' || statusMeta._c !== 'default') process.exit(5);
  // 2. Nested owners: releasing one keeps the chrome; the last
  // release restores the true originals.
  C.acquire('a'); C.acquire('b');
  if (C.ownerCount() !== 2) process.exit(6);
  C.release('a');
  if (themeMeta._c !== '#0a192a' || !C.isActive()) process.exit(7);
  C.release('b');
  if (themeMeta._c !== '#f8fafc' || statusMeta._c !== 'default') process.exit(8);
  // 3. Settings opt-out: an acquire flagged settings never takes it.
  if (C.acquire('settings-menu', { settings: true })) process.exit(9);
  if (C.isActive() || themeMeta._c !== '#f8fafc') process.exit(10);
  // 4. Theme toggle mid-overlay: syncThemeColor writes the new theme
  // into the saved slot; the last release restores the NEW theme.
  C.acquire('x');
  window.__brRefreshChrome.theme = '#020617';
  window.__brRefreshChrome.status = 'black';
  C.release('x');
  if (themeMeta._c !== '#020617' || statusMeta._c !== 'black') process.exit(11);
  themeMeta._c = '#f8fafc'; statusMeta._c = 'default';
  // 5. Refresh modal via the shared path: a repeat show is the same
  // owner (no double count), and one hide restores.
  var M = window.brRefreshModal;
  M.show(); M.show();
  if (themeMeta._c !== '#0a192a') process.exit(12);
  if (C.ownerCount() !== 1) process.exit(13);
  M.hide();
  if (themeMeta._c !== '#f8fafc' || C.isActive()) process.exit(14);
  // 6. Scroll-lock funnel: a visible non-settings overlay takes the
  // chrome (and the lock); swapping it for a settings popover keeps
  // the lock but releases the chrome (the explicit exclusion).
  var player = makeEl(); player.style.display = 'flex';
  openEls = [player];
  fireMutation();
  if (themeMeta._c !== '#0a192a' || !C.isActive()) process.exit(15);
  if (!window.brScrollLock.isLocked()) process.exit(16);
  var settings = makeEl(); settings.style.display = 'block'; settings._excluded = true;
  openEls = [settings];
  fireMutation();
  if (!window.brScrollLock.isLocked()) process.exit(17);
  if (C.isActive() || themeMeta._c !== '#f8fafc') process.exit(18);
  // 7. Last overlay gone: lock and chrome both release.
  openEls = [];
  fireMutation();
  if (window.brScrollLock.isLocked()) process.exit(19);
  if (C.isActive() || themeMeta._c !== '#f8fafc') process.exit(20);
  process.exit(0);
})()
"""


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_overlay_chrome_shared_helper_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "overlay_chrome.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_harness())
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout
