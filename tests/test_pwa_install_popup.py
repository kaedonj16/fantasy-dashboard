"""PWA install prompt: launch-popup-style stepped popup (2026-12-20).

The old bottom banner ("Tap Share then Add to Home Screen" + a clipped
"Got it") is replaced by a center-screen popup that reuses the launch
popup template (.launch-popup-*): navy hero with a "Get the app" label,
the title "Add BR Fantasy to your Home Screen", three numbered step
rows, one navy CTA, and "Maybe later". Dismissing collapses to the slim
#pwa-install-banner for the rest of the page view, with a "Show me"
button that reopens the popup.

Timing is intent-based and scoped to this popup (the push banners keep
the shared window._brPromoEligible gate): eligible at a value moment in
any session -- a league loaded (window.__brctx.leagueId, the
server-injected league context) or the session's second page view
(sessionStorage count) -- then shown ~4s later. A bare single-page cold
visit never sees it. Dismissal writes a snooze
('pwa-install-snoozed-v1', {count, last}): 21-day block, never auto-show
after the 3rd dismiss. An accepted install sets the permanent
'pwa-install-dismissed-v1'; legacy values of that key (the old banner
made any dismiss permanent) migrate once to {count: 1, last: 0}.
Standalone suppresses everything. The popup never stacks over a launch
popup, and a launch-suppressed impression records no dismissal.

Source pins on static/app.js + static/dashboard.css, plus node-run
behavior tests over the extracted PWA block with a stub DOM (same
pattern as tests/test_launch_popup.py). static/public.js and the .min
bundles are boot-generated from app.js, so app.js is the source pinned
here.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (_ROOT / rel).read_text(encoding="utf-8")


def _pwa_block() -> str:
    js = _read("static/app.js")
    start = js.index("// ── PWA install prompt")
    end = js.index("// ── Push notification opt-in", start)
    return js[start:end]


# ── Source pins ───────────────────────────────────────────────────────

def test_popup_reuses_launch_popup_template():
    block = _pwa_block()
    assert "launch-popup-scrim pwa-install-scrim" in block
    assert "id = 'pwa-install-popup'" in block
    assert "launch-popup-hero" in block
    assert "Get the app" in block
    assert "Add BR Fantasy to your Home Screen" in block
    assert "launch-popup-cta pwa-install-cta" in block
    assert "launch-popup-later pwa-install-later" in block
    assert "Maybe later" in block


def test_ios_steps_copy():
    block = _pwa_block()
    for text in (
        "Tap Share",
        "Tap the Share icon in Safari's toolbar below.",
        "fa-arrow-up-from-bracket",
        "Add to Home Screen",
        "Scroll down in the share sheet and tap Add to Home Screen.",
        "fa-square-plus",
        "Tap Add",
        "Tap Add in the top right to finish. BR Fantasy lands on your Home Screen.",
        "Got it",
    ):
        assert text in block, text


def test_android_steps_copy():
    block = _pwa_block()
    for text in (
        "Tap the menu",
        "fa-ellipsis-vertical",
        "Install app",
        "Tap Install app (or Add to Home Screen) in the menu.",
        "Tap Install",
        "'Install'",
    ):
        assert text in block, text


def test_old_banner_markup_gone():
    block = _pwa_block()
    assert "Install BR Fantasy for quick access" not in block
    assert "Tap <strong>Share</strong> then" not in block
    assert "showIOSBanner" not in _read("static/app.js")
    assert "showInstallBanner" not in _read("static/app.js")


def test_timing_scoped_to_install_popup():
    block = _pwa_block()
    js = _read("static/app.js")
    # New keys + constants.
    assert "var DISMISS_KEY = 'pwa-install-dismissed-v1';" in block
    assert "var SNOOZE_KEY = 'pwa-install-snoozed-v1';" in block
    assert "var SNOOZE_MS = 21 * 24 * 60 * 60 * 1000;" in block
    assert "var MAX_DISMISSES = 3;" in block
    assert "var PV_KEY = 'pwa-install-pv-v1';" in block
    # Intent signals: server-injected league context + page-view count.
    assert "window.__brctx" in block
    assert "ctx.leagueId" in block
    assert "sessionStorage" in block
    # ~4s post-eligibility delay; the old fixed 8s delay is gone.
    assert "4000" in block
    assert "8000" not in block
    # The install popup no longer uses the shared promo gate. Push's first
    # ask later dropped the same gate for its moment-based arming (PR
    # #3844), so no _brPromoEligible() call sites remain; the shared gate
    # itself is still defined.
    assert "_brPromoEligible()" not in block
    assert js.count("_brPromoEligible()") == 0
    assert "window._brPromoEligible = function" in js


def test_never_stacks_over_launch_popup():
    block = _pwa_block()
    assert "document.querySelector('.launch-popup-scrim')" in block


def test_slim_banner_reuses_banner_shell():
    block = _pwa_block()
    assert "banner.id = 'pwa-install-banner'" in block
    assert "Add BR to your Home Screen" in block
    assert "Show me" in block
    assert "pwa-showme-btn" in block


def test_push_banners_defer_to_install_popup():
    js = _read("static/app.js")
    # The install popup's own guard still checks for itself by id.
    assert "document.getElementById('pwa-install-popup')" in js
    # Push asks and the toast defer through the shared promo queue (PR
    # #3844): the busy helper's surface list covers the install popup,
    # and all three show paths consult it before rendering.
    assert "window._brPromoBusy = function" in js
    assert "', #pwa-install-popup'" in js
    assert js.count("window._brPromoBusy()") >= 3


def test_step_template_css():
    css = _read("static/dashboard.css")
    assert ".pwa-install-step" in css
    assert ".pwa-step-num" in css
    assert ".pwa-step-main" in css
    # Slim banner shell + dock offset survive for the collapsed state.
    assert "#pwa-install-banner {" in css
    assert "bottom: calc(var(--dock-safe-bottom) + 14px);" in css
    # No banned pill radius in the new step template block.
    start = css.index("PWA install popup steps")
    end = css.index("/* ── Session-expired restore banner", start)
    new_css = css[start:end]
    assert "999px" not in new_css
    assert "border-radius: var(--radius-sm);" in new_css


# ── Behavior (node, extracted PWA block + stub DOM) ───────────────────

_PRELUDE = """
var NOW = __NOW__;
Date.now = function () { return NOW; };
var store = __SEED__;
var localStorage = {
  getItem: function (k) { return k in store ? store[k] : null; },
  setItem: function (k, v) { store[k] = String(v); },
  removeItem: function (k) { delete store[k]; }
};
var sessionStore = __PVSEED__;
var sessionStorage = {
  getItem: function (k) { return k in sessionStore ? sessionStore[k] : null; },
  setItem: function (k, v) { sessionStore[k] = String(v); },
  removeItem: function (k) { delete sessionStore[k]; }
};
var timers = [];
function setTimeout(fn) { timers.push(fn); return timers.length; }
function fireTimers() { var t = timers; timers = []; t.forEach(function (f) { f(); }); }
var intervals = [];
function setInterval(fn) { intervals.push(fn); return intervals.length; }
function clearInterval() {}
function fireIntervals() { intervals.slice().forEach(function (f) { f(); }); }
function requestAnimationFrame(fn) { fn(); }
function El(tag) {
  this.tagName = tag || 'div';
  this.children = [];
  this.innerHTML = '';
  this.id = '';
  this.parentNode = null;
  this._handlers = {};
  this._qs = {};
  var classes = {};
  this.classList = {
    add: function (c) { classes[c] = true; },
    remove: function (c) { delete classes[c]; },
    contains: function (c) { return !!classes[c]; }
  };
}
El.prototype.addEventListener = function (type, fn) {
  (this._handlers[type] = this._handlers[type] || []).push(fn);
};
El.prototype.removeEventListener = function () {};
El.prototype.querySelector = function (sel) {
  if (!this._qs[sel]) this._qs[sel] = new El('button');
  return this._qs[sel];
};
El.prototype.querySelectorAll = function () { return []; };
El.prototype.remove = function () {
  if (this.parentNode) {
    var i = this.parentNode.children.indexOf(this);
    if (i >= 0) this.parentNode.children.splice(i, 1);
    this.parentNode = null;
  }
  if (this.id) delete registry[this.id];
};
El.prototype.fireClick = function (sel) {
  var el = sel ? this.querySelector(sel) : this;
  var target = sel ? el : this;
  (el._handlers.click || []).slice().forEach(function (f) { f({ target: target }); });
};
var registry = {};
var body = new El('body');
body.appendChild = function (el) {
  el.parentNode = body;
  body.children.push(el);
  if (el.id) registry[el.id] = el;
};
var docHandlers = {};
var document = {
  body: body,
  createElement: function (tag) { return new El(tag); },
  getElementById: function (id) { return registry[id] || null; },
  querySelector: function (sel) {
    if (sel === '.launch-popup-scrim') return __LAUNCH__ ? new El('div') : null;
    return null;
  },
  addEventListener: function (type, fn) {
    (docHandlers[type] = docHandlers[type] || []).push(fn);
  },
  removeEventListener: function (type, fn) {
    var arr = docHandlers[type] || [];
    var i = arr.indexOf(fn);
    if (i >= 0) arr.splice(i, 1);
  }
};
var bipHandler = null;
var window = {
  matchMedia: function (q) {
    return { matches: __STANDALONE__ && q.indexOf('standalone') !== -1 };
  },
  addEventListener: function (type, fn) { if (type === 'beforeinstallprompt') bipHandler = fn; },
  __brctx: __CTX__
};
// Node >= 21 ships its own global `navigator` (userAgent "Node.js/..")
// that a plain `var` cannot shadow, so install the stub by descriptor.
Object.defineProperty(globalThis, 'navigator', {
  value: { userAgent: __UA__ }, configurable: true, writable: true
});
function ok(v, m) { if (!v) throw new Error(m); }
function snooze() {
  var raw = store['pwa-install-snoozed-v1'];
  return raw ? JSON.parse(raw) : null;
}
"""

_IOS_UA = ("'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
           "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
           "Mobile/15E148 Safari/604.1'")
_ANDROID_UA = ("'Mozilla/5.0 (Linux; Android 14; Pixel 8) "
               "AppleWebKit/537.36 (KHTML, like Gecko) "
               "Chrome/120.0.0.0 Mobile Safari/537.36'")
_LEAGUE_CTX = "{ leagueId: '12345', platform: 'sleeper', season: 2026 }"
_DAY = "24 * 60 * 60 * 1000"


def _run_node(ua, scenario, seed="{}", pvseed="{}", ctx="{}",
              now="1766200000000", standalone="false", launch="false"):
    harness = (_PRELUDE
               .replace("__NOW__", now)
               .replace("__SEED__", seed)
               .replace("__PVSEED__", pvseed)
               .replace("__LAUNCH__", launch)
               .replace("__STANDALONE__", standalone)
               .replace("__CTX__", ctx)
               .replace("__UA__", ua)
               + "\n" + _pwa_block() + "\n" + scenario)
    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    return result.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_ios_popup_steps_dismiss_and_reopen():
    out = _run_node(_IOS_UA, """
fireTimers();
var popup = document.getElementById('pwa-install-popup');
ok(popup, 'ios popup shown after delay');
ok(popup.classList.contains('launch-popup-visible'), 'popup visible class');
var html = popup.innerHTML;
ok(html.indexOf('Get the app') !== -1, 'hero label');
ok(html.indexOf('Add BR Fantasy to your Home Screen') !== -1, 'hero title');
ok((html.match(/pwa-install-step/g) || []).length === 3, 'three step rows');
ok(html.indexOf('Tap Share') !== -1, 'step 1');
ok(html.indexOf('Add to Home Screen') !== -1, 'step 2');
ok(html.indexOf('Tap Add') !== -1, 'step 3');
ok(html.indexOf('Got it') !== -1, 'ios CTA');
ok(html.indexOf('Maybe later') !== -1, 'later button');

// Got it: snooze recorded (count 1, stamped now), permanent key NOT set,
// popup gone, slim banner for this page view.
popup.fireClick('.pwa-install-cta');
fireTimers();
var s = snooze();
ok(s && s.count === 1 && s.last === NOW, 'snooze recorded on Got it');
ok(!store['pwa-install-dismissed-v1'], 'permanent key not set by dismiss');
ok(!document.getElementById('pwa-install-popup'), 'popup removed');
var slim = document.getElementById('pwa-install-banner');
ok(slim, 'slim banner after dismiss');
ok(slim.innerHTML.indexOf('Add BR to your Home Screen') !== -1, 'slim title');
ok(slim.innerHTML.indexOf('Show me') !== -1, 'slim Show me button');

// Show me reopens the popup (manual reopen beats the snooze for this
// view); Maybe later collapses it again and bumps the count.
slim.fireClick('.pwa-showme-btn');
ok(!document.getElementById('pwa-install-banner'), 'slim removed on reopen');
var popup2 = document.getElementById('pwa-install-popup');
ok(popup2, 'popup reopened');
popup2.fireClick('.pwa-install-later');
fireTimers();
ok(snooze().count === 2, 'second dismiss counted');
ok(!document.getElementById('pwa-install-popup'), 'popup removed by Maybe later');
ok(document.getElementById('pwa-install-banner'), 'slim back after Maybe later');

// Escape also dismisses to the slim banner.
document.getElementById('pwa-install-banner').fireClick('.pwa-showme-btn');
var popup3 = document.getElementById('pwa-install-popup');
ok(popup3, 'popup reopened again');
(docHandlers.keydown || []).forEach(function (f) { f({ key: 'Escape' }); });
fireTimers();
ok(snooze().count === 3, 'third dismiss counted');
ok(!document.getElementById('pwa-install-popup'), 'popup removed by Escape');
ok(document.getElementById('pwa-install-banner'), 'slim back after Escape');

// Scrim tap dismisses too (launch popup behavior).
document.getElementById('pwa-install-banner').fireClick('.pwa-showme-btn');
var popup4 = document.getElementById('pwa-install-popup');
ok(popup4, 'popup reopened for scrim tap');
popup4.fireClick();
fireTimers();
ok(snooze().count === 4, 'scrim-tap dismiss counted');
ok(!document.getElementById('pwa-install-popup'), 'popup removed by scrim tap');
ok(document.getElementById('pwa-install-banner'), 'slim back after scrim tap');
console.log('ios flow ok');
""", ctx=_LEAGUE_CTX)
    assert "ios flow ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_first_session_league_load_is_eligible():
    # Fresh session (this load is page view 1): the league context alone
    # makes the popup eligible, no return visit needed.
    out = _run_node(_IOS_UA, """
ok(sessionStore['pwa-install-pv-v1'] === '1', 'first page view of the session');
fireTimers();
ok(document.getElementById('pwa-install-popup'), 'popup shown in first session with a league loaded');
console.log('first session league ok');
""", ctx=_LEAGUE_CTX)
    assert "first session league ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_cold_single_page_view_not_eligible():
    out = _run_node(_IOS_UA, """
fireTimers();
fireIntervals(); fireIntervals(); fireIntervals();
ok(!document.getElementById('pwa-install-popup'), 'no popup on a bare cold visit');
ok(!document.getElementById('pwa-install-banner'), 'no slim banner either');
console.log('cold visit ok');
""")
    assert "cold visit ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_second_page_view_is_eligible():
    out = _run_node(_IOS_UA, """
ok(sessionStore['pwa-install-pv-v1'] === '2', 'second page view counted');
fireTimers();
ok(document.getElementById('pwa-install-popup'), 'popup shown on second page view');
console.log('second view ok');
""", pvseed="{'pwa-install-pv-v1': '1'}")
    assert "second view ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_league_loading_mid_session_is_eligible():
    out = _run_node(_IOS_UA, """
fireTimers(); fireIntervals();
ok(!document.getElementById('pwa-install-popup'), 'not eligible before the league loads');
window.__brctx = { leagueId: '999', platform: 'sleeper', season: 2026 };
fireIntervals();
fireTimers();
ok(document.getElementById('pwa-install-popup'), 'popup after the league loads mid-session');
console.log('mid session league ok');
""")
    assert "mid session league ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_snooze_blocks_within_21_days_and_allows_after():
    seed = ("{'pwa-install-snoozed-v1': JSON.stringify({ count: 1, last: NOW - 10 * (%s) })}"
            % _DAY)
    out = _run_node(_IOS_UA, """
fireTimers(); fireIntervals();
ok(!document.getElementById('pwa-install-popup'), 'snoozed popup stays hidden');
console.log('snooze blocks ok');
""", seed=seed, ctx=_LEAGUE_CTX)
    assert "snooze blocks ok" in out

    seed = ("{'pwa-install-snoozed-v1': JSON.stringify({ count: 2, last: NOW - 22 * (%s) })}"
            % _DAY)
    out = _run_node(_IOS_UA, """
fireTimers();
var popup = document.getElementById('pwa-install-popup');
ok(popup, 'popup returns after the 21-day snooze');
popup.fireClick('.pwa-install-later');
ok(snooze().count === 3, 'post-snooze dismiss bumps the count');
console.log('snooze expires ok');
""", seed=seed, ctx=_LEAGUE_CTX)
    assert "snooze expires ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_three_dismiss_cap_is_permanent():
    seed = ("{'pwa-install-snoozed-v1': JSON.stringify({ count: 3, last: NOW - 90 * (%s) })}"
            % _DAY)
    out = _run_node(_IOS_UA, """
fireTimers(); fireIntervals();
ok(!document.getElementById('pwa-install-popup'), 'no auto-show after the 3rd dismiss, ever');
console.log('cap ok');
""", seed=seed, ctx=_LEAGUE_CTX)
    assert "cap ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_standalone_suppresses():
    out = _run_node(_IOS_UA, """
fireTimers(); fireIntervals();
ok(!document.getElementById('pwa-install-popup'), 'no popup in standalone mode');
console.log('standalone ok');
""", ctx=_LEAGUE_CTX, standalone="true")
    assert "standalone ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_permanent_key_blocks_and_legacy_key_migrates():
    # Accepted-install state (permanent key alongside a snooze record):
    # never shows again.
    seed = ("{'pwa-install-dismissed-v1': '1', "
            "'pwa-install-snoozed-v1': JSON.stringify({ count: 1, last: 0 })}")
    out = _run_node(_IOS_UA, """
fireTimers(); fireIntervals();
ok(store['pwa-install-dismissed-v1'] === '1', 'permanent key untouched');
ok(!document.getElementById('pwa-install-popup'), 'no popup after accepted install');
console.log('permanent ok');
""", seed=seed, ctx=_LEAGUE_CTX)
    assert "permanent ok" in out

    # Legacy state (old banner set the permanent key for ANY dismiss):
    # migrates once to a count-1 snooze with last 0, so the popup can
    # show again at the next value moment under the new terms.
    out = _run_node(_IOS_UA, """
ok(!store['pwa-install-dismissed-v1'], 'legacy permanent key migrated away');
var s = snooze();
ok(s && s.count === 1 && s.last === 0, 'legacy dismiss became snooze count 1');
fireTimers();
ok(document.getElementById('pwa-install-popup'), 'popup eligible again after migration');
console.log('migration ok');
""", seed="{'pwa-install-dismissed-v1': '1'}", ctx=_LEAGUE_CTX)
    assert "migration ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_android_install_cta_fires_prompt():
    out = _run_node(_ANDROID_UA, """
ok(typeof bipHandler === 'function', 'beforeinstallprompt handler registered');
var promptCalls = 0;
bipHandler({
  preventDefault: function () {},
  prompt: function () { promptCalls++; },
  userChoice: Promise.resolve({ outcome: 'accepted' })
});
fireTimers();
var popup = document.getElementById('pwa-install-popup');
ok(popup, 'android popup shown');
var html = popup.innerHTML;
ok(html.indexOf('Tap the menu') !== -1, 'android step 1');
ok(html.indexOf('Install app') !== -1, 'android step 2');
ok(html.indexOf('Tap Install') !== -1, 'android step 3');
ok(html.indexOf('>Install<') !== -1, 'android CTA is Install');
popup.fireClick('.pwa-install-cta');
ok(promptCalls === 1, 'CTA fired deferredPrompt.prompt()');
fireTimers();
ok(!document.getElementById('pwa-install-popup'), 'popup removed after Install');
ok(!document.getElementById('pwa-install-banner'), 'no slim banner after Install');
Promise.resolve().then(function () {
  ok(store['pwa-install-dismissed-v1'] === '1', 'permanent key set on accepted install');
  ok(!snooze(), 'accepted install records no snooze');
  console.log('android install ok');
});
""", ctx=_LEAGUE_CTX)
    assert "android install ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_android_maybe_later_then_reopen_install():
    out = _run_node(_ANDROID_UA, """
var promptCalls = 0;
bipHandler({
  preventDefault: function () {},
  prompt: function () { promptCalls++; },
  userChoice: Promise.resolve({ outcome: 'dismissed' })
});
fireTimers();
var popup = document.getElementById('pwa-install-popup');
ok(popup, 'android popup shown');
popup.fireClick('.pwa-install-later');
fireTimers();
var s = snooze();
ok(s && s.count === 1, 'snooze recorded on Maybe later');
ok(!store['pwa-install-dismissed-v1'], 'permanent key not set by Maybe later');
ok(promptCalls === 0, 'prompt not fired by Maybe later');
var slim = document.getElementById('pwa-install-banner');
ok(slim, 'slim banner after Maybe later');
slim.fireClick('.pwa-showme-btn');
var popup2 = document.getElementById('pwa-install-popup');
ok(popup2, 'popup reopened from slim banner');
popup2.fireClick('.pwa-install-cta');
ok(promptCalls === 1, 'prompt still fires from reopened popup');
console.log('android reopen ok');
""", ctx=_LEAGUE_CTX)
    assert "android reopen ok" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_no_popup_over_launch_popup():
    out = _run_node(_IOS_UA, """
fireTimers();
ok(!document.getElementById('pwa-install-popup'), 'install popup skipped over launch popup');
ok(!document.getElementById('pwa-install-banner'), 'no slim banner either');
ok(!snooze(), 'launch-suppressed impression records no dismissal');
console.log('launch guard ok');
""", ctx=_LEAGUE_CTX, launch="true")
    assert "launch guard ok" in out
