"""Live bypass for the 15-minute app-open refresh gate (2026-12-20).

The flat AWAY_REFRESH_MS gate kept a user who reopened the app during
live games (or a live / imminent draft) on up-to-15-minute-old data.
Now the gate probes first: GET /api/league-freshness?live=1 also
answers ``live_context`` (games live / kicking off within the hour, or
a draft for that league drafting / starting within the hour), computed
server-side from cached sources only, and a live answer lifts the
snapshot-age gate on load, on visibility resume, and on bfcache
restore. Not-live and every probe failure keep the old behaviour
exactly. Home has no league, so its resume gate uses the games-only
``live_only=1`` variant of the same probe.

Live floor (added later on 2026-12-20): the bypass lowers the gate to
LIVE_REFRESH_MS (3 minutes), never to zero -- a snapshot younger than
that stands down on load, and a measured absence shorter than that
stands down on resume, so quick desktop tab hops never refresh even
while games are live all day.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

import app as appmod  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
ADMIN = (ROOT / "routes" / "internal_bp.py").read_text(encoding="utf-8")


def _freshness_iife() -> str:
    start = APP_JS.index("// ── Discord + data-freshness")
    end = APP_JS.index("window.addEventListener('beforeunload'", start)
    return APP_JS[start:end]


@pytest.fixture(autouse=True)
def _clear_live_cache():
    appmod._LIVE_CONTEXT_CACHE.clear()
    yield
    appmod._LIVE_CONTEXT_CACHE.clear()


# ── Server: draft signal ────────────────────────────────────────────────────

def _drafts(monkeypatch, drafts):
    monkeypatch.setattr(appmod, "get_drafts", lambda *a, **k: drafts)


def test_draft_live_or_soon_statuses(monkeypatch):
    now_ms = 1_700_000_000_000
    _drafts(monkeypatch, [{"status": "drafting", "start_time": now_ms - 60000}])
    assert appmod._draft_live_or_soon("sleeper", 2026, "L1", now_ms=now_ms) is True
    _drafts(monkeypatch, [{"status": "paused", "start_time": now_ms - 60000}])
    assert appmod._draft_live_or_soon("sleeper", 2026, "L1", now_ms=now_ms) is True


def test_draft_live_or_soon_start_window(monkeypatch):
    now_ms = 1_700_000_000_000
    # Starting in 30 minutes: soon.
    _drafts(monkeypatch, [{"status": "pre_draft", "start_time": now_ms + 30 * 60000}])
    assert appmod._draft_live_or_soon("sleeper", 2026, "L1", now_ms=now_ms) is True
    # Starting in 2 hours: not yet.
    _drafts(monkeypatch, [{"status": "pre_draft", "start_time": now_ms + 120 * 60000}])
    assert appmod._draft_live_or_soon("sleeper", 2026, "L1", now_ms=now_ms) is False
    # A stale past start (postponed draft) does not pin the gate open.
    _drafts(monkeypatch, [{"status": "pre_draft", "start_time": now_ms - 30 * 60000}])
    assert appmod._draft_live_or_soon("sleeper", 2026, "L1", now_ms=now_ms) is False


def test_draft_live_or_soon_completed_never_counts(monkeypatch):
    now_ms = 1_700_000_000_000
    _drafts(monkeypatch, [{"status": "complete", "start_time": now_ms + 10 * 60000}])
    assert appmod._draft_live_or_soon("sleeper", 2026, "L1", now_ms=now_ms) is False


def test_draft_live_or_soon_provider_failure_is_false(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("provider down")

    monkeypatch.setattr(appmod, "get_drafts", _boom)
    assert appmod._draft_live_or_soon("sleeper", 2026, "L1") is False


# ── Server: combined live context ───────────────────────────────────────────

def test_live_context_games_short_circuit(monkeypatch):
    monkeypatch.setattr(appmod, "_games_live_or_imminent_now", lambda: True)
    monkeypatch.setattr(appmod, "_draft_live_or_soon", lambda *a, **k: False)
    assert appmod._live_context("sleeper", 2026, "L1") is True


def test_live_context_draft_when_no_games(monkeypatch):
    monkeypatch.setattr(appmod, "_games_live_or_imminent_now", lambda: False)
    monkeypatch.setattr(appmod, "_draft_live_or_soon", lambda *a, **k: True)
    assert appmod._live_context("sleeper", 2026, "L1") is True
    # Games-only (home) never consults the draft leg.
    appmod._LIVE_CONTEXT_CACHE.clear()
    assert appmod._live_context(include_draft=False) is False


def test_live_context_fail_closed_and_memoized(monkeypatch):
    calls = []

    def _boom():
        calls.append(1)
        raise RuntimeError("no state")

    monkeypatch.setattr(appmod, "_games_live_or_imminent_now", _boom)
    assert appmod._live_context("sleeper", 2026, "L1") is False
    # Second call inside the TTL serves the memoized answer, no re-check.
    assert appmod._live_context("sleeper", 2026, "L1") is False
    assert len(calls) == 1


# ── Server: probe endpoint wiring ───────────────────────────────────────────

@pytest.fixture()
def seeded_league():
    league_id = "Llive1"
    key = appmod._cache_key("sleeper", 2026, league_id)
    appmod.DASHBOARD_CACHE[key] = {
        "ctx": {"platform": "sleeper", "league_id": league_id, "season": 2026},
        "ts": time.time() - 100,
        "page_html": {},
    }
    yield league_id, key
    appmod.DASHBOARD_CACHE.pop(key, None)


def _client_as_viewer(league_id):
    client = appmod.app.test_client()
    with client.session_transaction() as sess:
        sess["last_league_id"] = league_id
    return client


def test_freshness_probe_live_opt_in(seeded_league, monkeypatch):
    league_id, _key = seeded_league
    monkeypatch.setattr(appmod, "_live_context", lambda *a, **k: True)
    client = _client_as_viewer(league_id)
    res = client.get(
        "/api/league-freshness",
        query_string={"platform": "sleeper", "season": 2026, "league_id": league_id, "live": "1"},
    )
    assert res.status_code == 200
    assert res.get_json()["live_context"] is True


def test_freshness_probe_without_live_param_never_computes(seeded_league, monkeypatch):
    league_id, _key = seeded_league

    def _boom(*a, **k):
        raise AssertionError("live context must not be computed for plain probes")

    monkeypatch.setattr(appmod, "_live_context", _boom)
    client = _client_as_viewer(league_id)
    res = client.get(
        "/api/league-freshness",
        query_string={"platform": "sleeper", "season": 2026, "league_id": league_id},
    )
    assert res.status_code == 200
    assert res.get_json()["live_context"] is False


def test_freshness_probe_live_only_games_signal(monkeypatch):
    seen = {}

    def _fake(*a, **k):
        seen["include_draft"] = k.get("include_draft", True)
        return True

    monkeypatch.setattr(appmod, "_live_context", _fake)
    client = appmod.app.test_client()  # no session at all: games are public
    res = client.get("/api/league-freshness", query_string={"live_only": "1"})
    assert res.status_code == 200
    assert res.get_json()["live_context"] is True
    assert seen["include_draft"] is False


# ── Client: static pins ─────────────────────────────────────────────────────

def test_client_live_probe_pins():
    src = _freshness_iife()
    assert "function probeLiveContext(parts)" in src
    assert "function probeHomeLiveContext()" in src
    assert "'/api/league-freshness?live=1&platform='" in src
    assert "'/api/league-freshness?live_only=1'" in src
    assert "var LIVE_PROBE_CACHE_MS = 60 * 1000;" in src
    assert "brLiveCtx:" in src
    # The bypass only lowers the snapshot-age gate, via the allowLive arm:
    # to the LIVE_REFRESH_MS floor, never to zero (2026-12-20 tab-return fix).
    assert "function autoRevalidateEligible(allowLive)" in src
    assert "var LIVE_REFRESH_MS = 3 * 60 * 1000;" in src
    assert "if (Date.now() - ts < (allowLive ? LIVE_REFRESH_MS : AWAY_REFRESH_MS)) return false;" in src
    assert "if (awayMs !== null && awayMs < LIVE_REFRESH_MS) return;" in src
    assert "opts.livePassed" in src
    # Server: cached sources only, opt-in on the probe.
    assert "def _live_context(" in APP_PY
    assert "def _draft_live_or_soon(" in APP_PY
    assert "_games_live_or_imminent(season, week)" in APP_PY
    assert 'request.args.get("live")' in ADMIN
    assert 'request.args.get("live_only")' in ADMIN


# ── Client: behavioural (node) ──────────────────────────────────────────────

_NODE_HEAD = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, swapCount = 0, liveFlag = false;
var fakeNow = 1700000000000;
Date.now = function() { return fakeNow; };
var root = { dataset: { cacheTs: String(fakeNow - 10 * 60000), season: '2026' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var docListeners = {};
var winListeners = {};
var document = {
  visibilityState: 'visible',
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  addEventListener: function(t, fn){ docListeners[t] = fn; },
  createElement: function(){ return { style: {}, setAttribute: function(){}, innerHTML: '' }; },
  body: { appendChild: function(el){ elements[el.id] = el; } }
};
window.addEventListener = function(t, fn){ winListeners[t] = fn; };
window.matchMedia = function(){ return { matches: true }; };
var setInterval = function(){ return 0; };
var realSetTimeout = globalThis.setTimeout;
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(html){
  var m = /data-cache-ts=["'](\d+)/.exec(html);
  return { getElementById: function(id){ return id === 'page-root' && m ? { dataset: { cacheTs: m[1] } } : null; } };
};
window.brSwapPageRoot = function(html){
  swapCount++;
  var m = /data-cache-ts=["'](\d+)/.exec(html);
  if (!m) return false;
  root.dataset.cacheTs = m[1];
  return true;
};
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: 0, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) {
    var live = url.indexOf('live=1') >= 0 || url.indexOf('live_only=1') >= 0 ? liveFlag : null;
    var body = { ok: true, cache_ts: fakeNow, building: false };
    if (live !== null) body.live_context = live;
    return Promise.resolve(response(true, JSON.stringify(body)));
  }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + fakeNow + '"></main>'));
};
"""


def _run_node(harness: str):
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "live_gate_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_load_live_bypass_behavior_node():
    """Snapshot 10 minutes old (inside the gate): not-live stands down,
    live runs the full pass, a failed probe stands down."""
    import shutil

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = _NODE_HEAD + src + r"""
(async function(){
  // Not live: the 15-minute gate stands, exactly as before.
  await window.brMaybeAutoRevalidate();
  if (postCount !== 0 || getCount !== 0) process.exit(2);
  // Live: the gate is bypassed and the pass runs on a 10-min snapshot.
  liveFlag = true;
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1 || getCount !== 1 || swapCount !== 1) process.exit(3);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(4); });
"""
    _run_node(harness)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_load_live_snapshot_under_floor_stands_down_node():
    """Live bypass, load path: a snapshot only 1 minute old is under the
    LIVE_REFRESH_MS floor, so even a live answer runs no pass."""
    import shutil

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = _NODE_HEAD + src + r"""
(async function(){
  liveFlag = true;
  root.dataset.cacheTs = String(fakeNow - 60000);
  await window.brMaybeAutoRevalidate();
  if (postCount !== 0 || getCount !== 0) process.exit(2);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(3); });
"""
    _run_node(harness)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_resume_quick_tab_hop_live_no_refresh_node():
    """Live bypass, resume path: a 1-minute absence is a quick tab hop,
    under the LIVE_REFRESH_MS away floor, so a live answer still
    refreshes nothing even on a 10-minute-old snapshot."""
    import shutil

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = _NODE_HEAD + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
function vis(state){
  document.visibilityState = state;
  if (docListeners['visibilitychange']) docListeners['visibilitychange']();
}
(async function(){
  if (typeof docListeners['visibilitychange'] !== 'function') process.exit(2);
  liveFlag = true;
  vis('hidden'); fakeNow += 60000; vis('visible');
  await wait(40);
  if (postCount !== 0 || getCount !== 0 || swapCount !== 0) process.exit(3);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(4); });
"""
    _run_node(harness)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_resume_live_bypass_behavior_node():
    """A 5-minute absence (inside the gate) with a 10-minute-old
    snapshot: not-live resumes as-is, live revalidates."""
    import shutil

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = _NODE_HEAD + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
function vis(state){
  document.visibilityState = state;
  if (docListeners['visibilitychange']) docListeners['visibilitychange']();
}
(async function(){
  if (typeof docListeners['visibilitychange'] !== 'function') process.exit(2);
  vis('hidden'); fakeNow += 300000; vis('visible');
  await wait(40);
  if (postCount !== 0) process.exit(3);
  liveFlag = true;
  vis('hidden'); fakeNow += 300000; vis('visible');
  await wait(60);
  if (postCount !== 1 || swapCount !== 1) process.exit(4);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(5); });
"""
    _run_node(harness)
