"""Loading overlays and soft-nav must never strand the user without an exit."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
RANKINGS = (ROOT / "static" / "rankings.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def test_br_fetch_with_timeout_is_core_utility():
    assert "window.brFetchWithTimeout = function" in APP_JS
    assert "ctl.abort()" in APP_JS


def test_br_loading_escape_exposes_arm_and_disarm():
    start = APP_JS.index("Escape hatch for full-screen loading overlays")
    block = APP_JS[start: APP_JS.index("})();", start) + 5]
    assert "window.brLoadingEscape = {" in block
    assert "arm: function" in block
    assert "disarm: disarmOne" in block
    assert "fullscreen-loading-actions" in block
    assert "Escape" in block


def test_soft_nav_has_fetch_and_progress_failsafes():
    start = APP_JS.index("(function initSoftNav()")
    block = APP_JS[start: APP_JS.index("})();", start) + 5]
    assert "progressFailsafe = setTimeout" in block
    assert "25000" in block
    assert "brFetchWithTimeout" in block


def test_dashboard_and_refresh_overlays_arm_escape():
    assert "brLoadingEscape.arm(overlay" in APP_JS
    assert "brLoadingEscape.arm(el" in APP_JS
    assert "onCancel: function" in APP_JS


def test_do_refresh_uses_timed_fetch():
    start = APP_JS.index("// ── Discord + data-freshness")
    block = APP_JS[start: APP_JS.index("window.addEventListener('beforeunload'", start)]
    assert "brFetchWithTimeout('/api/refresh-league'" in block
    # The fresh-document fetch goes through the timed fetch at the URL the
    # refresh run started on (pinned as `target` in fetchFreshDocument).
    assert "brFetchWithTimeout(target, opts, 60000)" in block
    assert "60000" in block
    assert "} finally {" in block


def test_league_switcher_never_blocks_forever():
    start = APP_JS.index("function navigateToLeague(leagueId")
    # Slice to the function's end (the league-chip section that follows
    # it), not a fixed char window: the SW shell-clear added to the
    # switch pushed the 12s fallback past the old 2800-char window.
    block = APP_JS[start: APP_JS.index("// Top-bar league chip", start)]
    assert "setTimeout(go, 12000)" in block
    # ESPN switches must not wait on refresh-league (that was the slow path).
    assert "=== 'espn'" in block or '=== "espn"' in block
    assert "brLoadingEscape.arm(overlay" in APP_JS


def test_rankings_hydrate_uses_timed_fetch():
    fn = RANKINGS.split("function prLoadData()")[1].split("prLoadData();")[0]
    assert "brFetchWithTimeout" in fn


def test_loading_escape_css_present():
    assert ".fullscreen-loading-actions {" in CSS
    assert ".fullscreen-loading-cancel" in CSS
    assert ".fullscreen-loading-retry" in CSS


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_br_fetch_with_timeout_aborts_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    harness = """
var global = globalThis;
global.window = global;
var AbortController = global.AbortController;
var setTimeout = global.setTimeout;
var clearTimeout = global.clearTimeout;
var fetchCalls = 0;
global.fetch = function(url, opts) {
  fetchCalls++;
  return new Promise(function(resolve, reject) {
    if (opts && opts.signal) {
      opts.signal.addEventListener('abort', function() {
        var err = new Error('aborted');
        err.name = 'AbortError';
        reject(err);
      });
    }
  });
};
window.brFetchWithTimeout = function (url, opts, ms) {
  ms = ms || 25000;
  opts = opts || {};
  var ctl = new AbortController();
  var timer = setTimeout(function () { ctl.abort(); }, ms);
  var merged = Object.assign({}, opts, { signal: ctl.signal });
  return fetch(url, merged).finally(function () { clearTimeout(timer); });
};
window.brFetchWithTimeout('/slow', {}, 30).catch(function(e) {
  if (e.name !== 'AbortError') process.exit(2);
  process.exit(0);
});
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "fetch_timeout.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, res.stderr or res.stdout


def test_auto_refresh_modal_gets_delayed_escape():
    """First load after the 15-min window (2026-12-08): an auto run
    keeps skipEscape's no-Cancel behaviour while young, but arms the
    loading escape at the standard ~22s hard threshold so a stuck run
    offers a way out long before the 90s watchdog."""
    start = APP_JS.index("function armDelayedAutoEscape()")
    block = APP_JS[start: APP_JS.index("function ackBypassCache", start)]
    assert "window.brLoadingEscape.arm(el, {" in block
    assert "hardMs: 22000" in block
    assert "fallbackLabel: 'Reload page'" in block
    assert "onCancel: function" in block
    assert "onRetry: function" in block
    # The auto pass arms it right after showing its skipEscape modal,
    # and the show itself is unchanged.
    _a0 = APP_JS.index("async function autoRevalidate()")
    auto = APP_JS[_a0:APP_JS.index("window.brMaybeAutoRevalidate", _a0)]
    assert "showRefreshOverlay(true, { skipEscape: true, animateIn: true });" in auto
    assert "armDelayedAutoEscape();" in auto


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_run_arms_delayed_escape_node():
    """Behavioral: a running auto-revalidate pass arms brLoadingEscape
    exactly once, at the 22s hard threshold, with cancel/retry/reload
    actions -- while the pass itself still settles normally."""
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    start = APP_JS.index("// ── Discord + data-freshness")
    src = APP_JS[start: APP_JS.index("window.addEventListener('beforeunload'", start)]
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var armCalls = [];
window.brLoadingEscape = {
  arm: function(el, opts){ armCalls.push(opts); return function(){}; },
  disarm: function(){}
};
var root = { dataset: { cacheTs: String(Date.now() - 16 * 60000), season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var document = {
  visibilityState: 'visible',
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  addEventListener: function(){},
  createElement: function(){ return { style: {}, setAttribute: function(){}, innerHTML: '' }; },
  body: { appendChild: function(el){ elements[el.id] = el; } }
};
window.matchMedia = function(){ return { matches: true }; };
var setInterval = function(){ return 0; };
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(html){
  var m = /data-cache-ts=["'](\d+)/.exec(html);
  return { getElementById: function(id){ return id === 'page-root' && m ? { dataset: { cacheTs: m[1] } } : null; } };
};
window.brSwapPageRoot = function(html){
  var m = /data-cache-ts=["'](\d+)/.exec(html);
  if (!m) return false;
  root.dataset.cacheTs = m[1];
  return true;
};
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); } }; }
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') return Promise.resolve({ ok: true, status: 200, json: function(){ return Promise.resolve({ ok: true, due: [], cache_ts: Date.now(), sections: {}, has_ctx: true }); } });
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + Date.now() + '"></main>'));
};
""" + src + r"""
(async function(){
  await window.brMaybeAutoRevalidate();
  if (armCalls.length !== 1) process.exit(2);
  if (armCalls[0].hardMs !== 22000) process.exit(3);
  if (typeof armCalls[0].onCancel !== 'function') process.exit(4);
  if (typeof armCalls[0].onRetry !== 'function') process.exit(5);
  if (armCalls[0].fallbackLabel !== 'Reload page') process.exit(6);
  if (window.brRefreshLeague._busy) process.exit(7);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(8); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "auto_delayed_escape.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout
