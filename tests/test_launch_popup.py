"""Launch announcement system: launch-tier push gating + center popup.

Kaedon, 2026-12-16: a legit big launch (a new feature, the Impact
Tracker / War Room class) gets a center-screen popup once per user and
ONE push; a notable update (nav reorg, playoff mode) is bell-only, no
push, no popup; small changes get no entry at all.

Push side: _notify_changelog_on_startup only broadcasts for entries
with "tier": "launch". A non-launch top entry must return before any
DB state is touched, so it can never burn the settled marker
(changelog_last_pushed) or the claim (changelog_push_claim) that a
launch entry shipping after it still needs. The store and broadcast
are faked exactly like tests/test_changelog_push_dedupe.py.

Popup side: source pins on static/app.js + static/dashboard.css, plus
node-extracted behavior tests for the seen key, the headline split,
link resolution, and the popup's CTA structure (single launch: one
primary button, no feature-row link; bundle: per-feature links, no
shared button).
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (_ROOT / rel).read_text(encoding="utf-8")


LAUNCH_ENTRY = {
    "date": "2026-12-20",
    "tag": "feature",
    "tier": "launch",
    "title": "Impact Tracker is live",
    "text": "Impact Tracker: every offseason move graded by what it "
            "does to your players.",
    "link": "/impact-tracker",
}
UPDATE_ENTRY = {
    "date": "2026-12-20",
    "tag": "update",
    "text": "Navigation is reorganized: Stats is now Research.",
    "link": "/nfl-teams",
}
FEATURE_NO_TIER_ENTRY = {
    "date": "2026-12-20",
    "tag": "feature",  # a feature TAG is not a launch TIER
    "text": "A new thing: shipped without a launch flag.",
    "link": "/",
}


# ── Faked app_state store + broadcast (mirrors the dedupe tests) ─────

class _FakeResult:
    def __init__(self, row, rowcount=0):
        self._row = row
        self.rowcount = rowcount

    def fetchone(self):
        return self._row


_KEY_EQ_RE = re.compile(r"key\s*=\s*'([^']+)'")
_VALUES_KEY_RE = re.compile(r"VALUES\s*\(\s*'([^']+)'")


class _FakeConn:
    def __init__(self, store):
        self.store = store

    def execute(self, sql, params=None):
        params = params or ()
        if "SELECT value FROM app_state" in sql:
            m = _KEY_EQ_RE.search(sql)
            key = m.group(1) if m else "changelog_last_pushed"
            value = self.store.get(key)
            return _FakeResult({"value": value} if value is not None else None)
        if "INSERT INTO app_state" in sql:
            m = _VALUES_KEY_RE.search(sql)
            key = m.group(1) if m else "changelog_last_pushed"
            if "DO NOTHING" in sql and key in self.store:
                return _FakeResult(None, rowcount=0)
            self.store[key] = params[0]
            return _FakeResult(None, rowcount=1)
        if "DELETE FROM app_state" in sql:
            m = _KEY_EQ_RE.search(sql)
            key = m.group(1) if m else None
            if key is not None and params and self.store.get(key) == params[0]:
                del self.store[key]
                return _FakeResult(None, rowcount=1)
            return _FakeResult(None, rowcount=0)
        return _FakeResult(None)

    def commit(self):
        pass


class _ConnCtx:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, *exc):
        return False


@pytest.fixture()
def notify(monkeypatch):
    import dashboard_services.changelog as changelog_mod
    import dashboard_services.db as db_mod
    import routes.push_bp as push_bp

    store: dict = {}
    conn = _FakeConn(store)
    monkeypatch.setattr(db_mod, "get_conn", lambda: _ConnCtx(conn))

    calls: list = []

    def fake_broadcast(**kwargs):
        calls.append(kwargs)
        return ({"ok": True, "sent": 3, "failed": 0}, 200)

    monkeypatch.setattr(push_bp, "_push_broadcast", fake_broadcast)
    monkeypatch.setattr(changelog_mod, "CHANGELOG", [dict(LAUNCH_ENTRY)])

    import app

    # The import-time run fired once into the fakes; reset so each test
    # starts from the marker state it sets up itself.
    calls.clear()
    store.clear()

    return {
        "app": app,
        "store": store,
        "calls": calls,
        "changelog_mod": changelog_mod,
        "monkeypatch": monkeypatch,
    }


def _set_changelog(env, entries):
    env["monkeypatch"].setattr(env["changelog_mod"], "CHANGELOG", entries)


# ── Push gating ───────────────────────────────────────────────────────

def test_launch_entry_pushes_and_marks(notify):
    app = notify["app"]
    app._notify_changelog_on_startup()
    assert len(notify["calls"]) == 1
    assert notify["store"]["changelog_last_pushed"] == \
        app._changelog_entry_key(LAUNCH_ENTRY)
    assert "changelog_push_claim" not in notify["store"]


def test_launch_entry_pushes_only_once(notify):
    app = notify["app"]
    app._notify_changelog_on_startup()
    app._notify_changelog_on_startup()
    assert len(notify["calls"]) == 1


def test_update_entry_no_push_no_marker_no_claim(notify, caplog):
    _set_changelog(notify, [dict(UPDATE_ENTRY)])
    with caplog.at_level(logging.INFO):
        notify["app"]._notify_changelog_on_startup()
    assert notify["calls"] == []
    # Nothing was written: no settled marker, no claim. The next launch
    # entry to ship still gets its one push.
    assert notify["store"] == {}
    assert any("[changelog-push] latest entry is not a launch; no push"
               in r.message for r in caplog.records)


def test_feature_tag_without_tier_no_push(notify):
    _set_changelog(notify, [dict(FEATURE_NO_TIER_ENTRY)])
    notify["app"]._notify_changelog_on_startup()
    assert notify["calls"] == []
    assert notify["store"] == {}


def test_non_launch_top_entry_does_not_block_a_later_launch(notify):
    app = notify["app"]
    _set_changelog(notify, [dict(UPDATE_ENTRY)])
    app._notify_changelog_on_startup()  # bell-only: silent
    _set_changelog(notify, [dict(LAUNCH_ENTRY)])
    app._notify_changelog_on_startup()  # the launch still pushes, once
    app._notify_changelog_on_startup()
    assert len(notify["calls"]) == 1
    assert notify["store"]["changelog_last_pushed"] == \
        app._changelog_entry_key(LAUNCH_ENTRY)


def test_system_ships_dormant_no_launch_entries():
    # No existing entry is flagged launch, so deploying this system
    # fires no push and no popup until a real launch entry is added.
    import dashboard_services.changelog as changelog_mod
    assert all(e.get("tier") != "launch" for e in changelog_mod.CHANGELOG)
    src = _read("dashboard_services/changelog.py")
    assert '"tier": "launch"' in src  # tier rules documented for authors


# ── Popup source pins ─────────────────────────────────────────────────

def test_popup_wiring_pins():
    js = _read("static/app.js")
    assert "function _showLaunchPopup(entry)" in js
    assert "function _launchPopupKey(entry)" in js
    assert '"launch_popup_seen"' in js
    # Launch entries take the popup; everything else keeps the toast.
    assert 'latestEntry.tier === "launch"' in js
    assert "_showNotifToast(changelogData[0])" in js  # toast path unchanged
    # The picker deferral gate wraps the whole block, popup included:
    # the launch branch sits inside the !pickerOpen condition.
    gate = js.index("!pickerOpen")
    launch = js.index('latestEntry.tier === "launch"')
    assert gate < launch
    # Dismiss paths: X, Maybe later, scrim.
    assert "launch-popup-close" in js
    assert "Maybe later" in js
    assert "e.target === scrim" in js


def test_popup_css_pins():
    css = _read("static/dashboard.css")
    assert ".launch-popup-scrim" in css
    assert ".launch-popup-hero" in css
    assert "background: #122d4b" in css  # navy hero, site color
    assert ".launch-popup-cta" in css
    # The pill radius is banned site-wide and contract-tested.
    assert "border-radius: 999px" not in css
    assert "border-radius:999px" not in css


# ── Popup behavior (node, extracted functions) ────────────────────────

def _function_source(source: str, name: str) -> str:
    start = source.index("function %s(" % name)
    brace = source.index("{", start)
    depth = 0
    for pos in range(brace, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[start:pos + 1]
    raise AssertionError("unterminated %s" % name)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_launch_popup_js_behavior():
    js = _read("static/app.js")
    fns = "\n".join(_function_source(js, name) for name in (
        "_launchPopupKey", "_launchEsc", "_launchResolveLink",
        "_launchHeadline", "_showLaunchPopup",
    ))
    harness = """
var store = {};
var localStorage = {
  getItem: function (k) { return k in store ? store[k] : null; },
  setItem: function (k, v) { store[k] = String(v); }
};
var window = {
  __brctx: { is_logged_in: true },
  location: { pathname: '/sleeper/2026/123/home' }
};
function El() {
  this.children = [];
  this.innerHTML = '';
  this.className = '';
  var self = this;
  this.classList = { add: function () {}, remove: function () {} };
  this.addEventListener = function () {};
  this.querySelector = function () {
    return { addEventListener: function () {} };
  };
  this.querySelectorAll = function () { return []; };
}
var lastEl = null;
var document = {
  querySelector: function () { return null; },
  createElement: function () { lastEl = new El(); return lastEl; },
  body: { appendChild: function () {} },
  addEventListener: function () {},
  removeEventListener: function () {}
};
function requestAnimationFrame(fn) { fn(); }
function ok(v, m) { if (!v) throw new Error(m); }
%s

// Seen key: stable per entry, changes when the headline/copy changes.
var e1 = { date: '2026-12-20', title: 'Impact Tracker is live', text: 'x' };
ok(_launchPopupKey(e1) === _launchPopupKey({ date: '2026-12-20', title: 'Impact Tracker is live', text: 'y' }), 'key stable on title');
ok(_launchPopupKey(e1) !== _launchPopupKey({ date: '2026-12-20', title: 'War Room is live', text: 'x' }), 'key changes with headline');
ok(_launchPopupKey(e1) !== _launchPopupKey({ date: '2026-12-21', title: 'Impact Tracker is live', text: 'x' }), 'key changes with date');

// Headline split: short colon head is the title, rest is the desc line.
var hb = _launchHeadline({ text: 'Impact Tracker: every move graded.' });
ok(hb.title === 'Impact Tracker' && hb.desc === 'Every move graded.', 'headline split');
var hb2 = _launchHeadline({ text: 'No colon in this entry text at all.' });
ok(hb2.title === '' && hb2.desc === 'No colon in this entry text at all.', 'no-headline fallback keeps full text as desc');

// Link resolution: league-prefixed, global paths untouched.
ok(_launchResolveLink('/impact-tracker') === '/sleeper/2026/123/impact-tracker', 'league prefix');
ok(_launchResolveLink('/') === '/', 'root stays global');
ok(_launchResolveLink('/portfolio') === '/portfolio', 'portfolio stays global');
ok(_launchResolveLink('/top-movers') === '/top-movers', 'top-movers stays global');

// Single launch popup: exactly ONE CTA (the primary button), the
// feature row is not a link, and there is no subtitle element.
_showLaunchPopup({ date: '2026-12-20', tier: 'launch', tag: 'feature',
  title: 'Impact Tracker is live',
  text: 'Impact Tracker: every offseason move graded by what it does to your players.',
  link: '/impact-tracker' });
var html = lastEl.innerHTML;
ok(html.indexOf('Just launched') !== -1, 'launch label present');
ok(html.indexOf('Impact Tracker is live') !== -1, 'title present');
ok((html.match(/launch-popup-cta/g) || []).length === 1, 'exactly one CTA');
ok(html.indexOf('launch-popup-feature-link') === -1, 'single launch row is not a link');
ok(html.indexOf('Open Impact Tracker') !== -1, 'CTA names the feature');
ok(html.indexOf('Maybe later') !== -1, 'dismiss present');

// Bundled launch popup: per-feature links, NO shared CTA button.
_showLaunchPopup({ date: '2026-12-20', tier: 'launch', tag: 'feature',
  title: 'Impact Tracker and War Room are live', text: 'Two new tools.',
  link: '/',
  features: [
    { name: 'Impact Tracker', desc: 'Stock calls on every offseason move.', link: '/impact-tracker' },
    { name: 'War Room', desc: 'Plan your offseason in one place.', link: '/war-room' }
  ] });
html = lastEl.innerHTML;
ok(html.indexOf('launch-popup-cta') === -1, 'bundle has no shared CTA');
ok((html.match(/launch-popup-feature-link/g) || []).length === 2, 'bundle has two feature links');
ok(html.indexOf('Open Impact Tracker') !== -1 && html.indexOf('Open War Room') !== -1, 'bundle links named');
ok(html.indexOf('/sleeper/2026/123/impact-tracker') !== -1, 'bundle link league-prefixed');
console.log('launch popup logic ok');
""" % fns
    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "launch popup logic ok" in result.stdout
