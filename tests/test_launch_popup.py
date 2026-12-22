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

Timed launches (2026-12-17): a launch entry may carry "live_at".
Until it passes, the entry is invisible everywhere (no push, no
popup, no folded bell entry) and no dedupe/seen state is consumed on
either side; the hourly scheduler re-runs the notifier so the push
lands within an hour of live_at. The Win % Graph entry (top of the
changelog, live Sun 2026-12-20 11:30 AM ET) is the first one.
?launch_preview=1 forces its popup for signed-in testing, and preview
dismissals never write launch_popup_seen.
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


def test_win_pct_graph_is_the_only_launch_entry_and_it_is_timed():
    # The Win % Graph launch (2026-12-17) is the one live launch entry:
    # launch tier, and gated by a live_at on Sunday Dec 20, 2026 at
    # 11:30 AM ET, before the 1 PM slate (the graph only exists once
    # games start). Any future launch entry must be added deliberately,
    # not by accident. (Newer non-launch entries may sit above it: the
    # list is newest-first, and only the launch tier drives the popup.)
    import dashboard_services.changelog as changelog_mod
    launches = [e for e in changelog_mod.CHANGELOG
                if e.get("tier") == "launch"]
    assert len(launches) == 1
    entry = launches[0]
    assert entry["date"] == "2026-12-20"
    assert entry["title"] == "Win % Graph is live"
    assert entry["live_at"] == "2026-12-20T11:30:00-05:00"
    assert entry["link"] == "/weekly"  # the Matchups view, where the graph lives
    assert entry["cta"] == "View in Matchups"  # the graph lives in Matchups
    src = _read("dashboard_services/changelog.py")
    assert '"tier": "launch"' in src  # tier rules documented for authors
    assert "launch_preview" in src  # ...including the preview test hook


def test_launch_image_is_opt_in_and_points_at_a_real_asset():
    # The popup visual renders only for entries that opt in with an
    # "image" field. Exactly one entry carries one (the Win % Graph):
    # an animated WebP of the real graph, kept under the size budget,
    # plus a still poster frame for reduced-motion users. Both must
    # point at real shipped static assets, not paths that 404.
    import dashboard_services.changelog as changelog_mod
    with_image = [e for e in changelog_mod.CHANGELOG if e.get("image")]
    assert len(with_image) == 1
    entry = with_image[0]
    assert entry["title"] == "Win % Graph is live"
    assert entry["image"] == "/static/images/win-graph-launch.webp"
    assert entry["image_still"] == "/static/images/win-graph-launch-poster.png"
    webp = _ROOT / "static" / "images" / "win-graph-launch.webp"
    assert webp.is_file() and 0 < webp.stat().st_size < 900 * 1024
    # The demo loops for as long as the popup is open: the ANIM
    # chunk's loop count must be 0 (infinite), never a finite play
    # count. ANIM payload: 4 bytes background color + uint16 loop.
    import struct
    raw = webp.read_bytes()
    anim_at = raw.index(b"ANIM")
    anim_size = struct.unpack("<I", raw[anim_at + 4:anim_at + 8])[0]
    assert anim_size == 6
    loop_count = struct.unpack("<H", raw[anim_at + 12:anim_at + 14])[0]
    assert loop_count == 0
    poster = _ROOT / "static" / "images" / "win-graph-launch-poster.png"
    assert poster.is_file() and poster.stat().st_size > 0


# ── Timed launches (live_at) ─────────────────────────────────────────

def _timed_launch_entry(moment):
    entry = dict(LAUNCH_ENTRY)
    entry["live_at"] = moment.isoformat()
    return entry


def test_live_at_in_future_no_push_no_marker_no_claim(notify, caplog):
    from datetime import datetime, timedelta, timezone
    future = datetime.now(timezone.utc) + timedelta(days=2)
    _set_changelog(notify, [_timed_launch_entry(future)])
    with caplog.at_level(logging.INFO):
        notify["app"]._notify_changelog_on_startup()
    assert notify["calls"] == []
    # Skipped before any DB state: no settled marker, no claim, so the
    # push still fires once live_at passes.
    assert notify["store"] == {}
    assert any("[changelog-push] launch entry not live until"
               in r.message for r in caplog.records)


def test_live_at_in_past_pushes_exactly_once(notify):
    from datetime import datetime, timedelta, timezone
    past = datetime.now(timezone.utc) - timedelta(days=2)
    entry = _timed_launch_entry(past)
    _set_changelog(notify, [entry])
    app = notify["app"]
    # Boot run + repeated scheduler-style runs: still one push.
    app._notify_changelog_on_startup()
    app._notify_changelog_on_startup()
    app._notify_changelog_on_startup()
    assert len(notify["calls"]) == 1
    assert notify["store"]["changelog_last_pushed"] == \
        app._changelog_entry_key(entry)
    assert "changelog_push_claim" not in notify["store"]


def test_live_at_unparseable_does_not_gate_the_launch(notify):
    entry = dict(LAUNCH_ENTRY)
    entry["live_at"] = "not-a-timestamp"
    _set_changelog(notify, [entry])
    notify["app"]._notify_changelog_on_startup()
    assert len(notify["calls"]) == 1


def test_scheduler_reruns_changelog_notifier():
    # The hourly scheduler pass is what makes a timed launch push
    # within an hour of live_at instead of waiting for an app boot.
    # Dedupe is the notifier's own marker + claim (proven by
    # test_live_at_in_past_pushes_exactly_once calling it repeatedly).
    src = _read("app.py")
    sched = src[src.index("def _start_notification_scheduler"):]
    assert "_notify_changelog_on_startup()" in sched


# ── Popup source pins ─────────────────────────────────────────────────

def test_popup_wiring_pins():
    js = _read("static/app.js")
    assert "function _showLaunchPopup(entry, opts)" in js
    assert "function _launchPopupKey(entry)" in js
    assert '"launch_popup_seen"' in js
    # Launch entries take the popup; everything else keeps the toast.
    assert 'latestEntry.tier === "launch"' in js
    assert "_showNotifToast(changelogData[0])" in js  # toast path unchanged
    # The picker deferral gate wraps the whole AUTO-show block, popup
    # included: the gated launch branch sits inside the !pickerOpen
    # condition. (The ?launch_preview=1 branch is the one deliberate
    # exception -- it sits before the gate, needs no picker check, and
    # is pinned in test_live_at_and_preview_pins.)
    gate = js.index("changelogUnseen() && isLoggedIn && !pickerOpen")
    launch = js.index('latestEntry.tier === "launch"', gate)
    assert gate < launch
    # Dismiss paths: X, Maybe later, scrim.
    assert "launch-popup-close" in js
    assert "Maybe later" in js
    assert "e.target === scrim" in js


def test_popup_css_pins():
    css = _read("static/dashboard.css")
    assert ".launch-popup-scrim" in css
    assert ".launch-popup-hero" in css
    # Hero uses the shared site hero gradient (--hero-surface:
    # linear-gradient(135deg, #0a1c30, #122d4b)), not a flat navy.
    hero = re.search(r"\.launch-popup-hero \{([^}]*)\}", css)
    assert hero, "launch-popup-hero rule missing"
    assert "background: var(--hero-surface)" in hero.group(1)
    assert ".launch-popup-cta" in css
    # The pill radius is banned site-wide and contract-tested.
    assert "border-radius: 999px" not in css
    assert "border-radius:999px" not in css
    # Kaedon, 2026-12-17: no border frame around the popup card; it
    # sits on the scrim with only its shadow for separation. (The
    # feature-row divider border-top is internal and stays.)
    card = re.search(r"\.launch-popup \{([^}]*)\}", css)
    assert card, "launch-popup card rule missing"
    assert "border:" not in card.group(1)
    assert "box-shadow:" in card.group(1)
    # The opt-in screenshot: shared radius, no border frame either.
    img = re.search(r"\.launch-popup-image \{([^}]*)\}", css)
    assert img, "launch-popup-image rule missing"
    assert "border-radius: var(--radius)" in img.group(1)
    assert "border:" not in img.group(1)


def test_live_at_and_preview_pins():
    js = _read("static/app.js")
    # Gate helpers exist and the trigger uses them.
    assert "function _entryNotLiveYet(entry)" in js
    assert "function _launchPreviewRequested()" in js
    assert '"launch_preview"' in js
    assert "_showLaunchPopup(latestEntry, { preview: true })" in js
    # The preview branch is hoisted OUT of the unseen gate: it is
    # decided before (and independently of) the gated auto-show block,
    # so a caught-up user (changelog_last_seen already current) still
    # gets the preview. The auto-show gate itself is unchanged.
    assert "if (previewPendingLaunch && isLoggedIn) {" in js
    assert js.index("if (previewPendingLaunch && isLoggedIn) {") < js.index(
        "changelogUnseen() && isLoggedIn && !pickerOpen")
    assert "changelogData.length > 0 && changelogUnseen() && isLoggedIn && !pickerOpen" in js
    # The folded bell entry is gated on the same helper.
    assert "if (_entryNotLiveYet(entry)) return;" in js
    # Preview never consumes the seen key: the only write of
    # launch_popup_seen in the popup sits behind the !preview guard.
    assert "if (!preview) {" in js
    # Server side: the notifier gates on live_at before any DB access
    # (the gate text precedes the first get_conn use in the function).
    app_src = _read("app.py")
    fn = app_src[app_src.index("def _notify_changelog_on_startup"):]
    assert "launch entry not live until" in fn
    assert fn.index("launch entry not live until") < fn.index("get_conn")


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
ok(_launchResolveLink('/weekly') === '/sleeper/2026/123/weekly', 'weekly resolves to the league Matchups view');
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
ok(html.indexOf('fa-rocket') === -1, 'no rocket glyph in the hero kicker');
ok(html.indexOf('Impact Tracker is live') !== -1, 'title present');
ok((html.match(/launch-popup-cta/g) || []).length === 1, 'exactly one CTA');
ok(html.indexOf('launch-popup-feature-link') === -1, 'single launch row is not a link');
ok(html.indexOf('Open Impact Tracker') !== -1, 'CTA names the feature');
ok(html.indexOf('launch-popup-feature-name') === -1, 'single launch body has no feature-name line (hero title carries the name)');
ok(html.indexOf('Every offseason move graded by what it does to your players.') !== -1, 'single launch body is the description');
ok(html.indexOf('Maybe later') !== -1, 'dismiss present');
ok(html.indexOf('launch-popup-image') === -1, 'no screenshot without the image opt-in');

// Single launch WITH the image opt-in: the screenshot renders with
// its static path verbatim (never league-prefixed like a link).
// (Doubled percent signs here are escapes for the Python string
// formatting that assembles this harness.)
_showLaunchPopup({ date: '2026-12-20', tier: 'launch', tag: 'feature',
  title: 'Win %% Graph is live',
  text: 'Tap the win bar on any live matchup to open the graph.',
  link: '/weekly', cta: 'View in Matchups',
  image: '/static/images/win-graph-launch.webp',
  image_still: '/static/images/win-graph-launch-poster.png' });
html = lastEl.innerHTML;
ok(html.indexOf('launch-popup-image') !== -1, 'screenshot renders when opted in');
ok(html.indexOf('src="/static/images/win-graph-launch.webp"') !== -1, 'webp src verbatim, not league-prefixed');
ok((html.match(/launch-popup-cta/g) || []).length === 1, 'still exactly one CTA with a screenshot');
ok(html.indexOf('View in Matchups') !== -1, 'entry cta overrides the button label');
ok(html.indexOf('launch-popup-feature-name') === -1, 'win graph single launch body has no feature-name line');
ok(html.indexOf('>Win %% Graph<') === -1, 'feature name never stands alone as its own line');
ok(html.indexOf('href="/sleeper/2026/123/weekly"') !== -1, 'CTA href lands on the league Matchups view');
ok(html.indexOf('Open Win %% Graph') === -1, 'default Open label not used when cta is set');

// Reduced motion: the still poster replaces the WebP when the entry
// carries image_still.
window.matchMedia = function (q) { return { matches: true, media: q }; };
_showLaunchPopup({ date: '2026-12-20', tier: 'launch', tag: 'feature',
  title: 'Win %% Graph is live',
  text: 'Tap the win bar on any live matchup to open the graph.',
  link: '/weekly', image: '/static/images/win-graph-launch.webp',
  image_still: '/static/images/win-graph-launch-poster.png' });
html = lastEl.innerHTML;
ok(html.indexOf('src="/static/images/win-graph-launch-poster.png"') !== -1, 'reduced motion swaps in the still poster');
window.matchMedia = function (q) { return { matches: false, media: q }; };
_showLaunchPopup({ date: '2026-12-20', tier: 'launch', tag: 'feature',
  title: 'Win %% Graph is live',
  text: 'Tap the win bar on any live matchup to open the graph.',
  link: '/weekly', image: '/static/images/win-graph-launch.webp',
  image_still: '/static/images/win-graph-launch-poster.png' });
html = lastEl.innerHTML;
ok(html.indexOf('src="/static/images/win-graph-launch.webp"') !== -1, 'motion allowed keeps the webp');
delete window.matchMedia;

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
ok((html.match(/launch-popup-feature-name/g) || []).length === 2, 'bundle keeps both feature-name lines (shared hero headline)');
ok((html.match(/launch-popup-feature-link/g) || []).length === 2, 'bundle has two feature links');
ok(html.indexOf('Open Impact Tracker') !== -1 && html.indexOf('Open War Room') !== -1, 'bundle links named');
ok(html.indexOf('/sleeper/2026/123/impact-tracker') !== -1, 'bundle link league-prefixed');
console.log('launch popup logic ok');
""" % fns
    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "launch popup logic ok" in result.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_launch_live_at_and_preview_js_behavior():
    js = _read("static/app.js")
    fns = "\n".join(_function_source(js, name) for name in (
        "_launchPopupKey", "_launchLiveAtMs", "_entryNotLiveYet",
        "_launchPreviewRequested", "_launchEsc", "_launchResolveLink",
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
  location: { pathname: '/sleeper/2026/123/dashboard', search: '' }
};
function El() {
  this.innerHTML = '';
  this.className = '';
  this.parentNode = null;
  this._q = {};
  this._lastAnchors = [];
  var self = this;
  this.classList = { add: function () {}, remove: function () {} };
  this.addEventListener = function () {};
  this.querySelector = function (sel) {
    if (!self._q[sel]) {
      self._q[sel] = { _fn: null,
        addEventListener: function (t, fn) { this._fn = fn; } };
    }
    return self._q[sel];
  };
  this.querySelectorAll = function () {
    var a = { _fn: null, addEventListener: function (t, fn) { this._fn = fn; } };
    self._lastAnchors = [a];
    return self._lastAnchors;
  };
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

// live_at gate: future gates, past / absent / unparseable do not.
var HOUR = 3600 * 1000;
ok(_entryNotLiveYet({ live_at: new Date(Date.now() + HOUR).toISOString() }) === true, 'future live_at gates');
ok(_entryNotLiveYet({ live_at: new Date(Date.now() - HOUR).toISOString() }) === false, 'past live_at is live');
ok(_entryNotLiveYet({}) === false, 'no live_at is live');
ok(_entryNotLiveYet({ live_at: 'not a date' }) === false, 'bad live_at is live');

// The preview param is exactly launch_preview=1.
ok(_launchPreviewRequested() === false, 'no param, no preview');
window.location.search = '?launch_preview=1';
ok(_launchPreviewRequested() === true, 'launch_preview=1 previews');
window.location.search = '?launch_preview=0';
ok(_launchPreviewRequested() === false, 'launch_preview=0 does not preview');
window.location.search = '';

var entry = { date: '2026-12-20', tier: 'launch', tag: 'feature',
  title: 'Win %% Graph is live',
  text: 'Tap the win bar on any live matchup to open a graph of your win odds, moving play by play all game.',
  link: '/weekly', cta: 'View in Matchups',
  live_at: '2026-12-20T11:30:00-05:00' };

// Preview: renders the real popup, but Maybe later does NOT consume
// the seen key...
_showLaunchPopup(entry, { preview: true });
ok(lastEl.innerHTML.indexOf('Win %% Graph is live') !== -1, 'preview shows the title');
ok(lastEl.innerHTML.indexOf('View in Matchups') !== -1, 'preview shows the entry cta');
lastEl._q['.launch-popup-later']._fn();
ok(!('launch_popup_seen' in store), 'preview dismissal writes no seen key');
// ...and neither does following its CTA, so it can be re-tested and
// the real Sunday showing still fires.
_showLaunchPopup(entry, { preview: true });
lastEl._lastAnchors[0]._fn();
ok(!('launch_popup_seen' in store), 'preview CTA writes no seen key');

// The real showing: Maybe later consumes the seen key, once.
_showLaunchPopup(entry);
lastEl._q['.launch-popup-later']._fn();
ok(store.launch_popup_seen === _launchPopupKey(entry), 'real dismissal marks seen');
console.log('launch live_at/preview logic ok');
""" % fns
    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "launch live_at/preview logic ok" in result.stdout


# ── Trigger restructure: preview outside the unseen gate ─────────────
#
# Regression (2026-12-17): the ?launch_preview=1 branch used to sit
# INSIDE `if (... changelogUnseen() && isLoggedIn && !pickerOpen)`.
# changelogUnseen() compares the newest VISIBLE entry against
# changelog_last_seen, so an active user who had already seen the
# current entries never entered the block and the preview silently
# never fired. The trigger segment is extracted verbatim from
# initChangelog and run in node with stubbed popup/toast recorders.

def _trigger_segment(js: str) -> str:
    start = js.index("const latestEntry = changelogData.length")
    end = js.index("refreshNotifDot();", start)
    return js[start:end].rstrip()


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_launch_preview_trigger_js_behavior():
    js = _read("static/app.js")
    fns = "\n".join(_function_source(js, name) for name in (
        "_launchPopupKey", "_launchLiveAtMs", "_entryNotLiveYet",
        "_launchPreviewRequested", "changelogUnseen",
    ))
    segment = _trigger_segment(js)
    harness = """
var store = {};
var localStorage = {
  getItem: function (k) { return k in store ? store[k] : null; },
  setItem: function (k, v) { store[k] = String(v); }
};
var window = { location: { pathname: '/sleeper/2026/123/dashboard', search: '' } };
var pickerEl = null;
var document = {
  getElementById: function (id) { return id === 'lpBackdrop' ? pickerEl : null; }
};
var changelogData = [];
var isLoggedIn = true;
var popupCalls = [];
var toastCalls = [];
function _showLaunchPopup(entry, opts) { popupCalls.push({ entry: entry, opts: opts || null }); }
function _showNotifToast(entry) { toastCalls.push(entry); }
function ok(v, m) { if (!v) throw new Error(m); }
__FNS__
function runTrigger() {
__SEGMENT__
}
function reset() {
  popupCalls = []; toastCalls = [];
  for (var k in store) delete store[k];
  window.location.search = '';
  pickerEl = null;
  isLoggedIn = true;
}

var HOUR = 3600 * 1000;
var futureISO = new Date(Date.now() + HOUR).toISOString();
var pastISO = new Date(Date.now() - HOUR).toISOString();
var pendingLaunch = { date: '2026-12-20', tier: 'launch', tag: 'feature',
  title: 'Win % Graph is live', text: 'Graph: win odds, play by play.',
  link: '/weekly', live_at: futureISO };
var visibleUpdate = { date: '2026-12-16', tag: 'feature',
  title: 'Playoff mode', text: 'Playoff mode is on.' };

// (a) REGRESSION: last_seen already AT the newest visible entry's
// date, so changelogUnseen() is false -- the preview must STILL fire
// for a signed-in user who typed ?launch_preview=1.
reset();
changelogData = [pendingLaunch, visibleUpdate];
store.changelog_last_seen = '2026-12-16';
window.location.search = '?launch_preview=1';
ok(changelogUnseen() === false, 'setup: unseen gate is closed for a caught-up user');
runTrigger();
ok(popupCalls.length === 1, 'preview fires despite the closed unseen gate');
ok(popupCalls[0].entry === pendingLaunch, 'preview shows the pending launch entry');
ok(popupCalls[0].opts && popupCalls[0].opts.preview === true, 'preview mode is passed through');
ok(toastCalls.length === 0, 'no toast on the preview path');
ok(!('launch_popup_seen' in store), 'preview consumes no seen key');
ok(!('changelog_toast_last' in store), 'preview consumes no toast marker');

// (a2) The picker sheet does not block the explicit preview URL
// either: that gate only stops AUTO-opening over the picker.
reset();
changelogData = [pendingLaunch, visibleUpdate];
store.changelog_last_seen = '2026-12-16';
window.location.search = '?launch_preview=1';
pickerEl = {};
runTrigger();
ok(popupCalls.length === 1, 'preview fires even with the picker open');

// (b) Preview still requires signed-in.
reset();
changelogData = [pendingLaunch, visibleUpdate];
store.changelog_last_seen = '2026-12-16';
window.location.search = '?launch_preview=1';
isLoggedIn = false;
runTrigger();
ok(popupCalls.length === 0, 'no preview for a signed-out user');
ok(toastCalls.length === 0, 'no toast for a signed-out user');

// (c) No param: a pending launch shows nothing and consumes nothing,
// whether the user is caught up or has an unseen visible entry.
reset();
changelogData = [pendingLaunch, visibleUpdate];
store.changelog_last_seen = '2026-12-16';
runTrigger();
ok(popupCalls.length === 0 && toastCalls.length === 0, 'pending launch invisible without the param');
ok(!('launch_popup_seen' in store) && !('changelog_toast_last' in store), 'nothing consumed without the param');
reset();
changelogData = [pendingLaunch, visibleUpdate];
store.changelog_last_seen = '2026-12-01';
runTrigger();
ok(popupCalls.length === 0 && toastCalls.length === 0, 'pending launch stays invisible even when the gate is open');

// (d1) Normal live launch path unchanged: live_at passed + unseen
// shows the real popup (no preview flag), and the seen key suppresses
// it afterwards.
reset();
var liveLaunch = { date: '2026-12-16', tier: 'launch', tag: 'feature',
  title: 'Impact Tracker is live', text: 'Impact Tracker: moves graded.',
  link: '/impact-tracker', live_at: pastISO };
changelogData = [liveLaunch];
store.changelog_last_seen = '2026-12-01';
runTrigger();
ok(popupCalls.length === 1, 'live launch shows the real popup');
ok(popupCalls[0].opts === null, 'real showing is not preview mode');
reset();
changelogData = [liveLaunch];
store.changelog_last_seen = '2026-12-01';
store.launch_popup_seen = _launchPopupKey(liveLaunch);
runTrigger();
ok(popupCalls.length === 0, 'seen key suppresses the real showing');

// (d2) Toast path unchanged: a fresh non-launch entry toasts once and
// stamps changelog_toast_last; a second run does not re-toast.
reset();
changelogData = [visibleUpdate];
store.changelog_last_seen = '2026-12-01';
runTrigger();
ok(toastCalls.length === 1 && popupCalls.length === 0, 'fresh update entry toasts');
ok(store.changelog_toast_last === '2026-12-16', 'toast stamps the entry date');
runTrigger();
ok(toastCalls.length === 1, 'toast does not re-fire for the same entry');
console.log('launch preview trigger logic ok');
"""
    harness = harness.replace("__FNS__", fns).replace("__SEGMENT__", segment)
    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr or result.stdout
    assert "launch preview trigger logic ok" in result.stdout
