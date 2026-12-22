"""Weekly Recap must not auto-reload itself after it renders.

Regression (Kaedon, 2026-12-22): the recap page rendered, then reloaded
seconds later. The recap has no reload code of its own; the reload came
from the global freshness machinery:

  * The recap render is slow enough to lose the service worker's 3.5s
    navigation race, so the cached shell paints first.
  * The fresh copy then lands with a newer league build stamp and the
    SW posts ``nav-fresh`` with ``dataChanged=true``; the app.js
    handler hard-reloaded for that case even after the user started
    reading (only editing stood it down).
  * The silent auto-revalidate pass could also swap the recap's page
    root in place: its only scripts are inline, so canSwapInPlace()
    cannot see it as swap-unsafe, and the swap re-runs its bootstrap.

A completed week's recap is a static reading page -- nothing on it
changes mid-read -- so, like guide articles for version updates, it
stands down every automatic swap. The SW still updates the page cache
(next open is fresh), auto-revalidate still warms the league cache,
the per-viewer sections still load through their own APIs, and an
explicit user Refresh still swaps.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")


def _nav_fresh_block() -> str:
    start = APP_JS.index("// ── Service-worker nav-fresh")
    end = APP_JS.index("// ──", start + 10)
    return APP_JS[start:end]


def _freshness_iife() -> str:
    start = APP_JS.index("// ── Discord + data-freshness")
    end = APP_JS.index("window.addEventListener('beforeunload'", start)
    return APP_JS[start:end]


def test_nav_fresh_stands_down_on_recap_unless_user_refresh():
    block = _nav_fresh_block()
    assert "function brIsRecapNav()" in block
    assert '.page-shell[data-page="recap"]' in block
    assert "/\\/recap\\/?$/" in block
    # The stand-down sits before every automatic swap branch (viewer,
    # data, load) and is gated on the explicit-refresh flag, so a user
    # Refresh on the recap still swaps in the fresh copy.
    guard = block.index("if (!userRefresh && brIsRecapNav()) return;")
    assert guard < block.index("d.viewerChanged === true")
    assert guard < block.index("d.dataChanged === true")
    assert guard < block.index("brLoadSwapAt")


def test_auto_revalidate_never_swaps_recap_root():
    src = _freshness_iife()
    blocked = src[src.index("function autoSwapBlocked()"):]
    blocked = blocked[: blocked.index("}")]
    assert '.page-shell[data-page="recap"]' in blocked
    # Existing blocked pages stay blocked.
    assert "document.getElementById('amCmdBar')" in blocked
    assert "document.getElementById('tdbList')" in blocked


def test_version_update_never_auto_applies_on_recap():
    fn = APP_JS[APP_JS.index("function onVersionMismatch"):]
    fn = fn[: fn.index("showPrompt(serverVersion);")]
    assert '.page-shell[data-page="recap"]' in fn
    assert '.page-shell[data-page="guides"]' in fn


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_nav_fresh_recap_no_auto_reload_but_user_refresh_swaps_node():
    """Behavioral: on a recap URL, nav-fresh never reloads on its own --
    not for a load-window landing, not for viewerChanged, not for
    dataChanged -- while an explicit user refresh still reloads once.
    A non-recap page keeps the dataChanged swap."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _nav_fresh_block()
    harness = r"""
var window = globalThis;
var reloads = 0;
var store = {};
var sessionStorage = {
  getItem: function(k) { return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; },
  setItem: function(k, v) { store[k] = String(v); },
  removeItem: function(k) { delete store[k]; }
};
var onRecap = true;
var document = {
  visibilityState: 'visible',
  activeElement: null,
  querySelector: function(sel) { return (onRecap && sel.indexOf('recap') !== -1) ? {} : null; },
  querySelectorAll: function() { return []; }
};
var swListeners = {};
var winListeners = {};
var addEventListener = function(t, fn) { winListeners[t] = fn; };
var navigator = { serviceWorker: { addEventListener: function(n, fn) { swListeners[n] = fn; } } };
var location = { href: 'http://x/sleeper/2026/abc/recap?week=15', reload: function() { reloads++; } };
""" + src + r"""
function navFresh(url, extra) {
  var data = { type: 'nav-fresh', url: url };
  if (extra) { for (var k in extra) data[k] = extra[k]; }
  swListeners['message']({ data: data });
}
if (typeof swListeners['message'] !== 'function') process.exit(2);
var RECAP = 'http://x/sleeper/2026/abc/recap?week=15';
// Plain load-window landing: no reload on recap.
navFresh(RECAP);
if (reloads !== 0) process.exit(3);
// Data changed (the reported case): still no reload.
navFresh(RECAP, { dataChanged: true });
if (reloads !== 0) process.exit(4);
// Viewer changed: still no reload.
navFresh(RECAP, { viewerChanged: true });
if (reloads !== 0) process.exit(5);
// Explicit user refresh: exactly one reload, flag consumed.
store['brUserRefresh'] = '1';
navFresh(RECAP);
if (reloads !== 1) process.exit(6);
if (store['brUserRefresh'] !== undefined) process.exit(7);
// Control: off the recap, a dataChanged swap still reloads.
onRecap = false;
location.href = 'http://x/sleeper/2026/abc/dashboard';
navFresh('http://x/sleeper/2026/abc/dashboard', { dataChanged: true });
if (reloads !== 2) process.exit(8);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "nav_fresh_recap_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
        assert res.returncode == 0, (res.stderr or res.stdout)
