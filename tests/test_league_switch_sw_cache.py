"""League switch must not paint the service worker's stale page shell.

The SW stores every league page in a stable page bucket with no expiry
(``br-fantasy-pages-v1`` in static/sw.js) and paints that copy once the
network misses the 3.5s navigation timeout. A league switch expires the
destination league server-side first, so its cold rebuild always loses
that race and the user landed on the snapshot from their last visit to
that league -- days old -- and stayed there when the fresh copy
stale-served with the same build stamp (no nav-fresh swap).

These tests lock the client fix in ``navigateToLeague``:

  * before navigating, the destination URL is deleted from every Cache
    Storage bucket and the SW ``bypass-cache`` message is armed for it,
    so the switch can only paint fresh network HTML;
  * the clear is bounded (~900ms) and runs on the ESPN path too (ESPN
    still skips the /api/refresh-league POST, per the 401 reasoning);
  * navigation happens exactly once, to the destination's own route.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
SW = (ROOT / "static" / "sw.js").read_text(encoding="utf-8")

_NAV_RE = re.compile(
    r"function navigateToLeague\(leagueId, platform, season\) \{.*?"
    r"\}\n\n    // Top-bar league chip",
    re.DOTALL,
)


def _navigate_block() -> str:
    m = _NAV_RE.search(APP_JS)
    assert m, "could not locate navigateToLeague() in static/app.js"
    return m.group(0).rsplit("\n\n    // Top-bar league chip", 1)[0]


def test_switch_clears_destination_shell_and_arms_bypass():
    src = _navigate_block()
    # Cache Storage delete of the destination URL, across all buckets.
    assert "clearDestShell" in src
    assert "caches.keys()" in src
    assert "c.delete(destUrl)" in src
    # SW bypass arm for the same URL (the ackBypassCache message shape).
    assert "'bypass-cache'" in src or '"bypass-cache"' in src
    assert "navigator.serviceWorker.controller.postMessage" in src
    # Bounded so a hung Cache Storage / SW can never block the switch.
    assert "900" in src
    # Navigation is guarded so the refresh .then and the 12s fallback
    # cannot navigate twice.
    assert "went" in src
    # The clear runs before the navigation assignment.
    assert src.index("clearDestShell()") < src.index("window.location.href = dest")


def test_switch_still_expires_non_espn_and_skips_espn_post():
    src = _navigate_block()
    assert "/api/refresh-league" in src
    espn = src.index("=== 'espn'")
    # The ESPN early-return still exists and still goes through go()
    # (which clears the shell first) rather than navigating directly.
    assert "go();" in src[espn:espn + 200]


def test_sw_contract_the_fix_relies_on_still_exists():
    # Stable, separately-named page bucket + bypass-cache handling.
    assert "PAGE_CACHE_NAME" in SW
    assert "bypass-cache" in SW
    assert "bypassNavUrls" in SW


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_navigate_to_league_behavior_node():
    """Behavioral: a switch deletes the destination from every cache
    bucket, arms bypass-cache for its absolute URL, and only then
    navigates -- on both the Sleeper (POST first) and ESPN (no POST)
    paths."""
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _navigate_block()
    harness = r"""
var deleted = [];
var bypassMsgs = [];
var fetchCalls = [];
var lastMC = null;
function FakeMessageChannel() {
  this.port1 = {};
  this.port2 = {};
  lastMC = this;
}
var MessageChannel = FakeMessageChannel;
var caches = {
  keys: function () { return Promise.resolve(['br-fantasy-pages-v1', 'br-fantasy-habc']); },
  open: function (k) {
    return Promise.resolve({ delete: function (url) { deleted.push(k + '|' + url); return Promise.resolve(true); } });
  },
};
var controller = {
  postMessage: function (msg, ports) {
    bypassMsgs.push(msg);
    setTimeout(function () { if (lastMC && lastMC.port1.onmessage) lastMC.port1.onmessage({}); }, 0);
  },
};
var navigator = { serviceWorker: { controller: controller } };
var loc = { pathname: '/sleeper/2026/AAA/dashboard', href: 'http://x/sleeper/2026/AAA/dashboard' };
var window = {
  location: loc,
  caches: caches,
  brCancelPrewarm: null,
  brCancelRefresh: null,
};
window.window = window;
var document = {};
function showFullscreenLoading() {}
var fetch = function (url, opts) { fetchCalls.push(url); return Promise.resolve({ ok: true }); };
var currentLeagueId = 'AAA';
var currentPlatform = 'sleeper';
var currentSeason = '2026';
""" + src + r"""
function waitFor(cond, ms) {
  return new Promise(function (resolve, reject) {
    var t0 = Date.now();
    (function poll() {
      if (cond()) return resolve();
      if (Date.now() - t0 > ms) return reject(new Error('timeout'));
      setTimeout(poll, 10);
    })();
  });
}
(async function () {
  // Sleeper switch: POSTs refresh-league, clears shell, then navigates.
  navigateToLeague('BBB', 'sleeper', '2026');
  await waitFor(function () { return loc.href === '/sleeper/2026/BBB/dashboard'; }, 3000);
  if (fetchCalls.length !== 1 || fetchCalls[0] !== '/api/refresh-league') process.exit(3);
  var destAbs = 'http://x/sleeper/2026/BBB/dashboard';
  if (deleted.length !== 2) process.exit(4);
  if (!deleted.every(function (d) { return d.endsWith('|' + destAbs); })) process.exit(5);
  if (bypassMsgs.length !== 1 || bypassMsgs[0].type !== 'bypass-cache' || bypassMsgs[0].url !== destAbs) process.exit(6);

  // ESPN switch: no POST, but the shell is still cleared first.
  deleted = []; bypassMsgs = []; fetchCalls = [];
  loc.href = 'http://x/sleeper/2026/AAA/dashboard';
  navigateToLeague('CCC', 'espn', '2026');
  await waitFor(function () { return loc.href === '/espn/2026/CCC/dashboard'; }, 3000);
  if (fetchCalls.length !== 0) process.exit(7);
  if (deleted.length !== 2) process.exit(8);
  if (bypassMsgs.length !== 1 || bypassMsgs[0].url !== 'http://x/espn/2026/CCC/dashboard') process.exit(9);
  process.exit(0);
})().catch(function (e) { console.error(e); process.exit(2); });
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "harness.js"
        p.write_text(harness, encoding="utf-8")
        r = subprocess.run(["node", str(p)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, f"node harness failed: {r.returncode}\n{r.stdout}\n{r.stderr}"
