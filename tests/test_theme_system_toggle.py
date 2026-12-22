"""Tri-state theme preference: System / Light / Dark.

The preference lives in localStorage 'theme' ('system' | 'light' |
'dark'; missing/invalid defaults to 'system'). System resolves live
from prefers-color-scheme and follows OS changes; explicit Light/Dark
ignore the OS. Three places must agree on the resolution:

- the no-flash boot script in app.py's BASE_HTML (runs before paint,
  and picks the splash logo from the RESOLVED theme),
- initDarkMode in static/app.js (runtime apply / cycle / picker),
- the settings-menu picker markup built in app.py's build_nav.

ScoreZone's brBorrowTheme borrow must keep working and must hand back
the user's resolved theme, never a persisted write.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")


# ── Boot script (app.py) ─────────────────────────────────────────────────────

def _boot_script() -> str:
    start = APP_PY.index("var t=localStorage.getItem('theme')")
    seg_start = APP_PY.rindex("(function()", 0, start)
    seg_end = APP_PY.index(")();</script>", start) + len(")();")
    # BASE_HTML is a .format template: braces are doubled in the source.
    return APP_PY[seg_start:seg_end].replace("{{", "{").replace("}}", "}")


def test_boot_script_resolves_system_not_just_dark():
    script = _boot_script()
    assert "prefers-color-scheme: dark" in script
    assert "matchMedia" in script
    # Explicit light must win over a dark OS (the t!=='light' guard).
    assert "t!=='light'" in script
    assert "t==='dark'" in script


@needs_node
def test_boot_script_behavior():
    harness = """
function run(stored, osDark) {
  var attrs = {};
  var document = { documentElement: {
    setAttribute: function (k, v) { attrs[k] = v; },
    getAttribute: function (k) { return attrs[k] || null; },
  } };
  var localStorage = { getItem: function () { return stored; } };
  var window = { matchMedia: function (q) {
    return { matches: q.indexOf('dark') !== -1 ? osDark : false };
  } };
  %s;
  return attrs['data-theme'] || null;
}
function ok(v, m) { if (!v) throw new Error(m); }
ok(run('dark', false) === 'dark', 'explicit dark wins over light OS');
ok(run('light', true) === null, 'explicit light wins over dark OS');
ok(run('system', true) === 'dark', 'system + dark OS -> dark');
ok(run('system', false) === null, 'system + light OS -> light');
ok(run(null, true) === 'dark', 'no save defaults to system (dark OS)');
ok(run(null, false) === null, 'no save defaults to system (light OS)');
ok(run('bogus', true) === 'dark', 'invalid save defaults to system');
console.log('boot script ok');
""" % (_boot_script(),)
    result = subprocess.run([NODE, "-e", harness], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "boot script ok" in result.stdout


def test_boot_script_still_feeds_logo_preload():
    # The preload right after the boot script reads the resolved
    # data-theme, so a System-dark user preloads the dark logo.
    boot = APP_PY.index("var t=localStorage.getItem('theme')")
    preload = APP_PY.index("BR_Logo_dark.webp", boot)
    assert preload > boot
    assert "getAttribute('data-theme')==='dark'" in APP_PY[boot:preload + 40]


# ── Runtime (static/app.js) ──────────────────────────────────────────────────

def test_app_js_tri_state_core():
    assert "const THEME_PREFS = ['system', 'light', 'dark']" in APP_JS
    # Missing/invalid save defaults to system.
    assert "THEME_PREFS.indexOf(saved) !== -1 ? saved : 'system'" in APP_JS
    assert "window.matchMedia('(prefers-color-scheme: dark)')" in APP_JS
    # Public helpers: the cycle keeps the old name, pick/read are new.
    assert "window.toggleDarkMode = toggleDarkMode" in APP_JS
    assert "window.setThemePreference = setThemePreference" in APP_JS
    assert "window.getThemePreference = getThemePreference" in APP_JS
    # Top-nav cycle order: Light -> Dark -> System -> Light.
    assert "const order = ['light', 'dark', 'system']" in APP_JS


def test_app_js_live_os_listener_only_for_system():
    fn = APP_JS[APP_JS.index("function onSystemSchemeMaybeChanged()"):]
    fn = fn[:fn.index("\n  }") + 4]
    assert "getThemePreference() !== 'system'" in fn
    assert "applyThemeChange()" in fn
    assert "borrowedDark !== null" in fn
    # The matchMedia listener and every foreground trigger share the
    # one re-resolution function.
    assert "addEventListener('change', onSystemSchemeMaybeChanged)" in APP_JS
    assert "window.addEventListener('pageshow', onSystemSchemeMaybeChanged)" in APP_JS
    assert "window.addEventListener('focus', onSystemSchemeMaybeChanged)" in APP_JS


def test_app_js_foreground_reresolution_wiring():
    # iOS drops the matchMedia change event for backgrounded PWAs, so
    # visibilitychange -> visible must re-resolve through the same path.
    seg = APP_JS[APP_JS.index("(function initDarkMode()"):]
    seg = seg[:seg.index("})();") + 5]
    assert "document.addEventListener('visibilitychange'" in seg
    vis = seg[seg.index("document.addEventListener('visibilitychange'"):]
    vis = vis[:vis.index("});") + 3]
    assert "visibilityState !== 'visible'" in vis
    assert "onSystemSchemeMaybeChanged()" in vis
    # No polling timers were introduced to paper over the missed event.
    assert "setInterval" not in seg


def test_app_js_delegated_picker_binding():
    # Exactly one guarded document-level delegated click listener.
    assert "document.__brThemePrefDelegated" in APP_JS
    assert APP_JS.count("__brThemePrefDelegated") >= 2  # guard check + set
    assert "target.closest('[data-theme-pref]')" in APP_JS
    # The per-element handler marks + stops the event, and the delegated
    # handler honours the mark, so a handled tap never applies twice.
    assert "e.__brThemePrefHandled = true" in APP_JS
    assert "if (e && e.__brThemePrefHandled) return" in APP_JS


def test_app_js_picker_binding_and_labels():
    assert "[data-theme-pref]" in APP_JS
    assert "setThemePreference(opt.getAttribute('data-theme-pref'))" in APP_JS
    assert "'Theme: ' + THEME_LABELS[pref]" in APP_JS
    # The cycle button names the current mode for assistive tech.
    assert "toggleBtn.setAttribute('aria-label', label)" in APP_JS
    assert "toggleBtn.setAttribute('title', label)" in APP_JS


def test_borrow_theme_restores_resolved_and_never_persists():
    borrow = APP_JS.split("window.brBorrowTheme")[1].split("};")[0]
    assert "setAttribute('data-theme', 'dark')" in borrow
    assert "resolvedDark()" in borrow  # hand-back = the resolved preference
    assert "localStorage.setItem('theme'" not in borrow
    # An OS change must not fight a borrowed surface theme.
    assert "if (borrowedDark !== null) return;" in APP_JS


def _init_dark_mode_src() -> str:
    start = APP_JS.index("(function initDarkMode()")
    end = APP_JS.index("})();", start) + len("})();")
    return APP_JS[start:end]


@needs_node
def test_theme_runtime_behavior():
    harness = r"""
function ClassList() { this.set = new Set(); }
ClassList.prototype.add = function (c) { this.set.add(c); };
ClassList.prototype.remove = function (c) { this.set.delete(c); };
ClassList.prototype.toggle = function (c, on) {
  if (on === undefined) on = !this.set.has(c);
  if (on) this.set.add(c); else this.set.delete(c);
};
function El() {
  this.attrs = {}; this.style = {}; this.classList = new ClassList();
}
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) {
  return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
};
El.prototype.removeAttribute = function (k) { delete this.attrs[k]; };
El.prototype.addEventListener = function () {};

var rootEl = new El();
var store = {};
var localStorage = {
  getItem: function (k) {
    return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null;
  },
  setItem: function (k, v) { store[k] = String(v); },
};
var schemeListeners = [];
var schemeMq = { matches: true, addEventListener: function (t, fn) {
  if (t === 'change') schemeListeners.push(fn);
} };
var window = {
  matchMedia: function (q) {
    if (q.indexOf('prefers-color-scheme') !== -1) return schemeMq;
    return { matches: true, addEventListener: function () {} };
  },
};
var document = {
  documentElement: rootEl,
  readyState: 'complete',
  body: null,
  getElementById: function () { return null; },
  querySelectorAll: function () { return []; },
  addEventListener: function () {},
};
function MutationObserver() {}
MutationObserver.prototype.observe = function () {};
function ok(v, m) { if (!v) throw new Error(m); }

%s;

// No save + dark OS: System is the default and resolves dark.
ok(window.getThemePreference() === 'system', 'default preference is system');
ok(rootEl.getAttribute('data-theme') === 'dark', 'system + dark OS paints dark');

// Explicit picks persist and resolve immediately.
window.setThemePreference('light');
ok(store.theme === 'light', 'light pick persists');
ok(rootEl.getAttribute('data-theme') === null, 'explicit light beats dark OS');
window.setThemePreference('dark');
ok(rootEl.getAttribute('data-theme') === 'dark', 'explicit dark paints dark');
window.setThemePreference('bogus');
ok(window.getThemePreference() === 'dark', 'invalid pick is ignored');

// Cycle: Light -> Dark -> System -> Light.
window.setThemePreference('light');
window.toggleDarkMode();
ok(window.getThemePreference() === 'dark', 'cycle light -> dark');
window.toggleDarkMode();
ok(window.getThemePreference() === 'system', 'cycle dark -> system');
ok(rootEl.getAttribute('data-theme') === 'dark', 'system still resolves dark OS');
window.toggleDarkMode();
ok(window.getThemePreference() === 'light', 'cycle system -> light');

// Live OS flip: followed under System, ignored under an explicit pick.
schemeMq.matches = false;
schemeListeners.forEach(function (fn) { fn(); });
ok(rootEl.getAttribute('data-theme') === null, 'explicit light ignores OS flip');
window.setThemePreference('system');
ok(rootEl.getAttribute('data-theme') === null, 'system follows light OS');
schemeMq.matches = true;
schemeListeners.forEach(function (fn) { fn(); });
ok(rootEl.getAttribute('data-theme') === 'dark', 'system follows OS back to dark');
console.log('theme runtime ok');
""" % (_init_dark_mode_src(),)
    result = subprocess.run([NODE, "-e", harness], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "theme runtime ok" in result.stdout


@needs_node
def test_theme_foreground_reresolution_and_delegation():
    """iOS hardening: foreground re-resolution + delegated picker taps.

    (a) OS flip with NO matchMedia change event, then
        visibilitychange->visible re-resolves;
    (b) pageshow (bfcache or plain) re-resolves;
    (c) foreground triggers under an explicit preference do nothing;
    (d) a delegated click on a fresh, never-bound [data-theme-pref]
        node sets the preference, exactly once;
    (e) a borrowed (ScoreZone) theme blocks foreground re-resolution
        and is never persisted.
    """
    prelude = r"""
function ClassList() { this.set = new Set(); }
ClassList.prototype.add = function (c) { this.set.add(c); };
ClassList.prototype.remove = function (c) { this.set.delete(c); };
ClassList.prototype.toggle = function (c, on) {
  if (on === undefined) on = !this.set.has(c);
  if (on) this.set.add(c); else this.set.delete(c);
};
function El(prefValue) {
  this.attrs = {}; this.style = {}; this.classList = new ClassList();
  this.listeners = {};
  if (prefValue) this.attrs['data-theme-pref'] = prefValue;
}
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.getAttribute = function (k) {
  return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
};
El.prototype.removeAttribute = function (k) { delete this.attrs[k]; };
El.prototype.addEventListener = function (t, fn) {
  (this.listeners[t] = this.listeners[t] || []).push(fn);
};
El.prototype.closest = function (sel) {
  return this.getAttribute('data-theme-pref') ? this : null;
};
El.prototype.fire = function (t, ev) {
  (this.listeners[t] || []).slice().forEach(function (fn) { fn(ev); });
};

var rootEl = new El();
var store = {};
var writeCount = 0;
var localStorage = {
  getItem: function (k) {
    return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null;
  },
  setItem: function (k, v) { writeCount++; store[k] = String(v); },
};
var schemeListeners = [];
var schemeMq = { matches: false, addEventListener: function (t, fn) {
  if (t === 'change') schemeListeners.push(fn);
} };
var docListeners = {};
var winListeners = {};
var boundOpt = new El('dark');
var document = {
  documentElement: rootEl,
  readyState: 'complete',
  body: null,
  visibilityState: 'visible',
  hidden: false,
  getElementById: function () { return null; },
  querySelectorAll: function (sel) {
    return sel === '[data-theme-pref]' ? [boundOpt] : [];
  },
  addEventListener: function (t, fn) {
    (docListeners[t] = docListeners[t] || []).push(fn);
  },
};
var window = {
  matchMedia: function (q) {
    if (q.indexOf('prefers-color-scheme') !== -1) return schemeMq;
    return { matches: true, addEventListener: function () {} };
  },
  addEventListener: function (t, fn) {
    (winListeners[t] = winListeners[t] || []).push(fn);
  },
};
function MutationObserver() {}
MutationObserver.prototype.observe = function () {};
function ok(v, m) { if (!v) throw new Error(m); }
function fireDoc(t, ev) {
  (docListeners[t] || []).slice().forEach(function (fn) { fn(ev || {}); });
}
function fireWin(t, ev) {
  (winListeners[t] || []).slice().forEach(function (fn) { fn(ev || {}); });
}
function isDark() { return rootEl.getAttribute('data-theme') === 'dark'; }
"""
    asserts = r"""
;
// Default System + light OS paints light, and all triggers are wired.
ok(window.getThemePreference() === 'system', 'default preference is system');
ok(!isDark(), 'system + light OS paints light');
ok((docListeners['visibilitychange'] || []).length === 1, 'visibilitychange bound');
ok((winListeners['pageshow'] || []).length === 1, 'pageshow bound');
ok((winListeners['focus'] || []).length === 1, 'focus bound');
ok((docListeners['click'] || []).length === 1, 'exactly one delegated click listener');

// (a) OS flip with NO scheme change event: nothing moves until the
// page returns to the foreground, then visibilitychange re-resolves.
schemeMq.matches = true;
ok(!isDark(), 'no scheme event yet: still light');
document.visibilityState = 'visible';
fireDoc('visibilitychange');
ok(isDark(), '(a) visibilitychange->visible re-resolves to dark');
schemeMq.matches = false;
document.visibilityState = 'hidden';
fireDoc('visibilitychange');
ok(isDark(), 'visibilitychange while hidden does not re-resolve');
document.visibilityState = 'visible';
fireDoc('visibilitychange');
ok(!isDark(), '(a) visible again re-resolves to light');

// (b) pageshow re-resolves, persisted (bfcache) and plain alike.
schemeMq.matches = true;
fireWin('pageshow', { persisted: true });
ok(isDark(), '(b) pageshow persisted re-resolves to dark');
schemeMq.matches = false;
fireWin('pageshow', { persisted: false });
ok(!isDark(), '(b) plain pageshow re-resolves to light');
schemeMq.matches = true;
fireWin('focus');
ok(isDark(), 'focus re-resolves to dark');

// (c) Explicit preferences ignore every foreground trigger.
window.setThemePreference('dark');
schemeMq.matches = false;
fireDoc('visibilitychange'); fireWin('pageshow', { persisted: true }); fireWin('focus');
ok(isDark(), '(c) explicit dark ignores foreground triggers');
window.setThemePreference('light');
schemeMq.matches = true;
fireDoc('visibilitychange'); fireWin('pageshow', { persisted: true }); fireWin('focus');
ok(!isDark(), '(c) explicit light ignores foreground triggers');

// (e) A borrowed theme blocks foreground re-resolution and persists
// nothing: System resolving light, ScoreZone borrowing dark.
schemeMq.matches = false;
window.setThemePreference('system');
ok(!isDark(), 'system back to light before borrow');
window.brBorrowTheme(true);
ok(isDark(), 'borrow paints dark');
var writesAtBorrow = writeCount;
fireDoc('visibilitychange'); fireWin('pageshow', { persisted: true }); fireWin('focus');
schemeListeners.forEach(function (fn) { fn(); });
ok(isDark(), '(e) borrowed theme blocks foreground + scheme re-resolution');
ok(store.theme === 'system', '(e) borrow never writes the preference');
ok(writeCount === writesAtBorrow, '(e) no persistence writes while borrowed');
window.brBorrowTheme(false);
ok(!isDark(), 'hand-back restores resolved light');

// (d) Delegated click: a fresh node that was never per-element bound
// (querySelectorAll never returned it) still sets the preference.
var freshOpt = new El('light');
ok(!freshOpt.__themePrefInitialized, 'fresh node was never bound');
window.setThemePreference('dark');
var writesBefore = writeCount;
fireDoc('click', { target: freshOpt });
ok(window.getThemePreference() === 'light', '(d) delegated click sets preference');
ok(writeCount === writesBefore + 1, '(d) delegated click applied exactly once');

// Double-handling: the per-element bound option marks + stops its
// event; even if that event still reached the document listener, the
// mark makes the delegated handler a no-op.
window.setThemePreference('system');
writesBefore = writeCount;
var ev = { target: boundOpt, stopped: false,
           stopPropagation: function () { this.stopped = true; } };
boundOpt.fire('click', ev);
ok(ev.stopped === true, 'per-element handler stopPropagation()s');
ok(ev.__brThemePrefHandled === true, 'per-element handler marks the event');
ok(window.getThemePreference() === 'dark', 'per-element handler sets dark');
ok(writeCount === writesBefore + 1, 'per-element handler applied once');
fireDoc('click', ev);
ok(writeCount === writesBefore + 1, 'delegated handler does not double-apply');
console.log('theme foreground ok');
"""
    harness = prelude + _init_dark_mode_src() + asserts
    result = subprocess.run([NODE, "-e", harness], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "theme foreground ok" in result.stdout


# ── Settings picker markup ───────────────────────────────────────────────────

def test_settings_picker_markup_in_app_py():
    assert "id='settingsDarkModeBtn' role='radiogroup' aria-label='Theme'" in APP_PY
    for pref, label in (("system", "System"), ("light", "Light"), ("dark", "Dark")):
        assert f"data-theme-pref='{pref}'" in APP_PY
        assert f">{label}</button>" in APP_PY
    assert "class='settings-menu-label theme-text'>Theme: System</span>" in APP_PY
    # One icon per preference, monitor included in the nav icon set.
    assert '"monitor":' in APP_PY
    assert 'theme-icon system-icon' in APP_PY
    assert 'theme-icon light-icon' in APP_PY
    assert 'theme-icon dark-icon' in APP_PY
    # The old binary switch row is gone.
    assert "settings-theme-switch" not in APP_PY
    assert "role='switch'" not in APP_PY.split("dark_mode_toggle_html = (")[1].split(")")[0]


def test_settings_picker_css_uses_tokens():
    # Joined segmented control (the .ls-tabs pattern): one filled shell,
    # borderless options, the active option raised on --card.
    shell = CSS.split("\n.settings-theme-options {")[1].split("}")[0]
    assert "background: var(--card-soft)" in shell
    assert "border-radius: var(--radius-sm)" in shell
    assert "999px" not in shell
    block = CSS.split(".settings-theme-option {")[1].split("}")[0]
    assert "border: 0" in block
    assert "border-radius: calc(var(--radius-sm) - 2px)" in block
    assert "999px" not in block
    active = CSS.split(".settings-theme-option.is-active {")[1].split("}")[0]
    assert "background: var(--card)" in active
    assert "color: var(--text)" in active
    # The retired switch styles left with the switch markup.
    assert ".settings-switch" not in CSS


def test_settings_picker_renders_in_nav(monkeypatch):
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    import app
    monkeypatch.setattr(app, "get_nfl_state",
                        lambda: {"season": "2026", "season_type": "off"})
    monkeypatch.setattr(app, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: False)
    monkeypatch.setattr(app, "has_premium_for_viewer", lambda *a, **k: False)
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        app.session["account_id"] = 42
        html = app.build_nav("L", "dashboard", "sleeper", 2026)
    menu = html.split("id='settingsDropdown'", 1)[1]
    assert "id='settingsDarkModeBtn'" in menu
    for pref in ("system", "light", "dark"):
        assert f"data-theme-pref='{pref}'" in menu
    assert "Theme: System" in menu
