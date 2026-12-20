"""nav-fresh addressing: the swap nudge must reach the painted window.

The service worker paints the cached shell when the origin loses the
3.5s navigation race, then posts ``nav-fresh`` when the fresh document
lands so the client can swap it in. Delivery used to require
``wc.url === request.url`` exactly. Two real navigations break that:

* A signed-in PWA launch requests ``/``, which the server redirects to
  the league dashboard. The window's URL is the dashboard's, so the
  nudge addressed to ``/`` reached no window at all -- the morning's
  shell stayed painted for the whole visit even though the fresh
  document (and its newer data-cache-ts) had landed in the cache.
* The page rewrites its own URL after load (the weekly hub's ?tab=
  replaceState -- whose comment expects nav-fresh swaps to land on
  it), so the window's current URL can carry query state the request
  never had.

The SW now records where the fetch actually landed
(``noteNavFinalUrl``, fed by response.url before unredirect() drops
it) and delivers to windows matching that document (origin +
pathname); app.js applies the same same-document check on receipt.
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
SW = (ROOT / "static" / "sw.js").read_text(encoding="utf-8")


def test_sw_records_final_url_and_matches_by_document():
    assert "function noteNavFinalUrl" in SW
    assert "function sameNavDocument" in SW
    # handleNavigate feeds the helper from the raw fetch response,
    # before unredirect() rebuilds it and drops response.url.
    nav = SW[SW.index("async function handleNavigate"):]
    assert "noteNavFinalUrl(request.url, response && response.url)" in nav
    assert nav.index("noteNavFinalUrl(request.url") < nav.index(
        "const clean = await unredirect(response)")
    # Delivery targets the recorded final URL, matched by document.
    assert "navFinalUrls.get(request.url) || request.url" in SW
    assert "sameNavDocument(wc.url, targetUrl)" in SW
    assert "url: targetUrl" in SW
    # The old exact-match-only delivery is gone.
    assert "wc.url === request.url" not in SW


def test_client_applies_same_document_check():
    start = APP_JS.index("// ── Service-worker nav-fresh")
    end = APP_JS.index("// ──", start + 10)
    block = APP_JS[start:end]
    assert "function brSameNavDocument" in block
    assert "!brSameNavDocument(d.url, location.href)" in block
    assert "d.url !== location.href" not in block


def _sw_notify_block() -> str:
    start = SW.index("function viewerStateOf")
    end = SW.index("async function navigationFallback")
    return SW[start:end]


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_sw_nav_fresh_delivery_addressing_node():
    """Behavioral: notifyNavFresh delivers to the window that painted
    the shell -- the redirect's final URL, a query-drifted URL on the
    same document -- and to no other document."""
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _sw_notify_block()
    harness = r"""
var posted = [];
var windowClients = [];
var clients = {
  matchAll: function() { return Promise.resolve(windowClients); }
};
function fakeResponse(html) {
  return {
    clone: function() { return fakeResponse(html); },
    text: function() { return Promise.resolve(html); }
  };
}
function page(ts) {
  return '<html><head><meta name="br-viewer-state" content="v1:1:1:1:1">'
    + '</head><body><main id="page-root" data-cache-ts="' + ts + '">x</main></body></html>';
}
function client(url) {
  return { url: url, postMessage: function(m) { posted.push({ to: url, msg: m }); } };
}
async function run(reqUrl, clientUrls, cachedTs, freshTs) {
  posted = [];
  windowClients = clientUrls.map(client);
  var request = { url: reqUrl };
  var networkFetch = Promise.resolve(fakeResponse(page(freshTs)));
  notifyNavFresh(request, networkFetch, fakeResponse(page(cachedTs)));
  await new Promise(function(r) { setTimeout(r, 20); });
  return posted;
}
(async function() {
  // Redirected launch: request "/", fetch landed on the dashboard.
  noteNavFinalUrl('http://x/', 'http://x/sleeper/2026/L/dashboard');
  var p = await run('http://x/', ['http://x/sleeper/2026/L/dashboard'], 100, 200);
  if (p.length !== 1) process.exit(3);
  if (p[0].to !== 'http://x/sleeper/2026/L/dashboard') process.exit(4);
  if (p[0].msg.url !== 'http://x/sleeper/2026/L/dashboard') process.exit(5);
  if (p[0].msg.dataChanged !== true) process.exit(6);
  // Query drift on the same document (weekly hub ?tab= replaceState).
  p = await run('http://x/sleeper/2026/L/weekly',
                ['http://x/sleeper/2026/L/weekly?tab=matchup'], 100, 200);
  if (p.length !== 1) process.exit(7);
  // A different document never gets the nudge.
  p = await run('http://x/sleeper/2026/L/weekly',
                ['http://x/sleeper/2026/L/dashboard'], 100, 200);
  if (p.length !== 0) process.exit(8);
  // Plain same-URL navigation: unchanged behavior.
  p = await run('http://x/dash', ['http://x/dash'], 100, 200);
  if (p.length !== 1 || p[0].msg.dataChanged !== true) process.exit(9);
  // Older fresh copy (stale-serve): addressed, but never a backward swap.
  p = await run('http://x/dash', ['http://x/dash'], 200, 100);
  if (p.length !== 1 || p[0].msg.dataChanged !== false) process.exit(10);
  process.exit(0);
})().catch(function(e) { console.error(e); process.exit(1); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "nav_fresh_addressing.js")
        # The extracted SW source (helpers + notifyNavFresh) comes
        # first; the driver below it calls it.
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(src + "\n" + harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, (res.stderr or res.stdout)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_client_nav_fresh_url_drift_node():
    """Behavioral: app.js accepts a nav-fresh addressed to its document
    even after the page rewrote its own URL (query drift), and still
    ignores nudges for a different document."""
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    start = APP_JS.index("// ── Service-worker nav-fresh")
    end = APP_JS.index("// ──", start + 10)
    src = APP_JS[start:end]
    harness = r"""
var window = globalThis;
var reloads = 0;
var store = {};
var sessionStorage = {
  getItem: function(k) { return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; },
  setItem: function(k, v) { store[k] = String(v); },
  removeItem: function(k) { delete store[k]; }
};
var document = { visibilityState: 'visible' };
var swListeners = {};
var winListeners = {};
var addEventListener = function(t, fn) { winListeners[t] = fn; };
var navigator = { serviceWorker: { addEventListener: function(n, fn) { swListeners[n] = fn; } } };
var location = { href: 'http://x/sleeper/2026/L/weekly?tab=matchup', reload: function() { reloads++; } };
""" + src + r"""
function navFresh(url, extra) {
  var data = { type: 'nav-fresh', url: url };
  if (extra) { for (var k in extra) data[k] = extra[k]; }
  swListeners['message']({ data: data });
}
if (typeof swListeners['message'] !== 'function') process.exit(2);
// The SW addresses the document by its request URL (no ?tab=); the
// page's own replaceState added the query. Same document: swap.
navFresh('http://x/sleeper/2026/L/weekly', { dataChanged: true });
if (reloads !== 1) process.exit(3);
// A nudge for a different document is still ignored.
navFresh('http://x/sleeper/2026/L/dashboard', { dataChanged: true });
if (reloads !== 1) process.exit(4);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "nav_fresh_client_drift.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, (res.stderr or res.stdout)
