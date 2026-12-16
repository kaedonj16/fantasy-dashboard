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
    preload = APP_PY.index("BR_Logo_dark.png", boot)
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
    fn = APP_JS[APP_JS.index("const onSchemeChange"):]
    fn = fn[:fn.index("};") + 2]
    assert "getThemePreference() !== 'system'" in fn
    assert "applyThemeChange()" in fn
    assert "addEventListener('change', onSchemeChange)" in APP_JS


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
    block = CSS.split(".settings-theme-option {")[1].split("}")[0]
    assert "border-radius: var(--radius-sm)" in block
    assert "999px" not in block
    active = CSS.split(".settings-theme-option.is-active {")[1].split("}")[0]
    assert "var(--accent)" in active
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
