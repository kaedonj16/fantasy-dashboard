"""Refresh data must actually update the mobile freshness timestamp.

The More-sheet Refresh row used to expire the league cache then
``location.reload()``. On a PWA the service worker paints the 3.5s cached shell
when the rebuild is slow, so the page looks like it reloaded but ``data-cache-ts``
(and the "2h" label) stay put. These contracts lock the fix:

  * SW skips the cached-shell timeout for reload / bypass-cache navigations.
  * The client waits for fresh HTML (in-place swap) or flags a user refresh
    so a late ``nav-fresh`` still replaces the stale paint.
  * Soft-nav copies ``data-cache-ts`` so the sheet time tracks the new document.
  * ``data-cache-ts`` is the league-context build time, not HTML render time.
  * A Refresh POST busts sibling gunicorn workers, not only the one that
    handled the request.
"""
from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
SW = (ROOT / "static" / "sw.js").read_text(encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
ADMIN = (ROOT / "routes" / "internal_bp.py").read_text(encoding="utf-8")


def _freshness_iife() -> str:
    start = APP_JS.index("// ── Discord + data-freshness")
    end = APP_JS.index("window.addEventListener('beforeunload'", start)
    return APP_JS[start:end]


def test_sw_skips_stale_shell_on_explicit_refresh():
    assert "bypass-cache" in SW
    assert "forceNetworkNav" in SW
    assert "request.cache === 'reload'" in SW
    assert "skipStaleShell" in SW
    # Explicit refresh waits longer for the network, but still races a timeout
    # so a hung fetch cannot blank the PWA forever. ScoreZone gets its own
    # longer head start (its cached shell holds stale plays).
    assert "NAV_REFRESH_TIMEOUT_MS" in SW
    assert "skipStaleShell ? (homeNav ? NAV_HOME_REFRESH_TIMEOUT_MS : NAV_REFRESH_TIMEOUT_MS)" in SW
    assert "rzNav ? NAV_RZ_TIMEOUT_MS : NAV_TIMEOUT_MS" in SW
    # Home ("/", the PWA start_url) has no league context to rebuild, so its
    # explicit refresh paints the cached home after a short wait instead of
    # sitting on the 45s league-scale timeout; the fresh copy swaps in via
    # nav-fresh when it lands.
    assert "NAV_HOME_REFRESH_TIMEOUT_MS = 8000" in SW
    assert "homeNav = new URL(request.url).pathname === '/'" in SW
    # Message handler acks so the page can reload after the SW is armed.
    assert "event.ports[0].postMessage" in SW


def test_client_refresh_swaps_in_place_or_bypasses_sw():
    src = _freshness_iife()
    assert "function doRefresh()" in src
    assert "doRefresh._busy" in src
    assert "brRefreshOverlay" in src
    assert "Refreshing data" in src
    assert "canSwapInPlace" in src
    assert "brSwapPageRoot" in src
    assert "brUserRefresh" in src
    assert "bypass-cache" in src
    assert "cache: 'reload'" in src
    assert "/api/refresh-league" in src
    assert "credentials: 'same-origin'" in src
    # Must not blindly reload without first expiring / fetching fresh HTML.
    assert "function hardReload()" in src


def test_soft_nav_copies_cache_timestamp():
    assert "window.brSwapPageRoot" in APP_JS
    assert "newRoot.dataset.cacheTs" in APP_JS
    assert "curRoot.dataset.cacheTs = newRoot.dataset.cacheTs" in APP_JS
    assert "window.brUpdateFreshness" in APP_JS


def _nav_fresh_block() -> str:
    start = APP_JS.index("// ── Service-worker nav-fresh")
    end = APP_JS.index("// ──", start + 10)
    return APP_JS[start:end]


def test_nav_fresh_reload_rules():
    """nav-fresh swaps in the fresh copy in exactly three cases: after an
    EXPLICIT user refresh (iOS paints the cached shell first), when the SW
    flags viewerChanged (the painted shell's identity marker differs from
    the fresh copy's, e.g. a guest paint served to a signed-in manager), and
    on load, when the fresh copy lands within LOAD_SWAP_WINDOW_MS of the
    page loading and the user has not interacted yet (opening the PWA must
    not need a manual refresh). The viewer and load swaps are rate-limited
    per URL (brViewerSwapAt / brLoadSwapAt); once the user is interacting,
    a stale paint never auto-reloads."""
    block = _nav_fresh_block()
    assert "d.type !== 'nav-fresh'" in block
    assert "brUserRefresh" in block
    assert "if (!userRefresh) return;" in block
    assert "location.reload();" in block
    assert "d.viewerChanged === true" in block
    assert "brViewerSwapAt" in block
    assert "LOAD_SWAP_WINDOW_MS" in block
    assert "brLoadSwapAt" in block
    assert "brInteracted" in block
    # Home exception: on "/" the load swap survives a first scroll/tap (it
    # is the page the app opens on and carries no view state), runs for the
    # longer home window, and stands down only when the league form has
    # typed input a reload would erase.
    assert "HOME_LOAD_SWAP_WINDOW_MS" in block
    assert "brIsHomeNav" in block
    assert "brHomeFormTouched" in block
    # None of the removed auto-reload machinery may come back.
    for dead in ("STALE_MS", "reloadOnce", "maybeResumeReload", "hiddenSince",
                 "brAutoRefreshTs", "liveSurface", "visibilitychange",
                 "pageshow", "__brWarmLaunch"):
        assert dead not in block, dead


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_nav_fresh_explicit_refresh_swap_behavior_node():
    """Behavioral: with the user already interacting, nav-fresh reloads only
    when the explicit-refresh flag is set, or when the SW flags a viewer-state
    change (rate-limited per URL). No flag and no viewer change, no reload;
    another URL is ignored. The load-time auto swap for a not-yet-touched
    page is pinned by the two tests below."""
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
var document = { visibilityState: 'visible' };
var swListeners = {};
var winListeners = {};
var addEventListener = function(t, fn) { winListeners[t] = fn; };
var navigator = { serviceWorker: { addEventListener: function(n, fn) { swListeners[n] = fn; } } };
var location = { href: 'http://x/advanced-metrics', reload: function() { reloads++; } };
""" + src + r"""
function navFresh(url, extra) {
  var data = { type: 'nav-fresh', url: url };
  if (extra) { for (var k in extra) data[k] = extra[k]; }
  swListeners['message']({ data: data });
}
if (typeof swListeners['message'] !== 'function') process.exit(2);
// The user is already interacting with the painted shell, so the load-time
// auto swap stands down for every case exercised below.
if (winListeners['pointerdown']) winListeners['pointerdown']();
else process.exit(11);
// No explicit-refresh flag: nav-fresh must not reload.
navFresh('http://x/advanced-metrics');
if (reloads !== 0) process.exit(3);
// nav-fresh for a different URL: ignored.
store['brUserRefresh'] = '1';
navFresh('http://x/other-page');
if (reloads !== 0) process.exit(4);
// Explicit refresh + matching URL: exactly one reload, flag consumed.
navFresh('http://x/advanced-metrics');
if (reloads !== 1) process.exit(5);
if (store['brUserRefresh'] !== undefined) process.exit(6);
// A late duplicate nav-fresh after the flag was consumed: no second reload.
navFresh('http://x/advanced-metrics');
if (reloads !== 1) process.exit(7);
// Viewer-state change for a different URL: ignored.
navFresh('http://x/other-page', { viewerChanged: true });
if (reloads !== 1) process.exit(8);
// Viewer-state change + matching URL, no refresh flag: one swap reload.
navFresh('http://x/advanced-metrics', { viewerChanged: true });
if (reloads !== 2) process.exit(9);
// An immediate second viewer-change flag is rate-limited: no reload loop.
navFresh('http://x/advanced-metrics', { viewerChanged: true });
if (reloads !== 2) process.exit(10);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "nav_fresh_swap_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
        assert res.returncode == 0, (res.stderr or res.stdout)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_nav_fresh_load_window_auto_swap_node():
    """Behavioral: on a fresh load the user has not touched yet, nav-fresh
    swaps the stale shell for the fresh copy on its own (opening the PWA
    needs no manual refresh). The swap is rate-limited per URL, and the
    first interaction stands it down."""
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
var document = { visibilityState: 'visible' };
var swListeners = {};
var winListeners = {};
var addEventListener = function(t, fn) { winListeners[t] = fn; };
var navigator = { serviceWorker: { addEventListener: function(n, fn) { swListeners[n] = fn; } } };
var location = { href: 'http://x/advanced-metrics', reload: function() { reloads++; } };
var fakeNow = 5000000;
Date.now = function() { return fakeNow; };
""" + src + r"""
function navFresh(url, extra) {
  var data = { type: 'nav-fresh', url: url };
  if (extra) { for (var k in extra) data[k] = extra[k]; }
  swListeners['message']({ data: data });
}
if (typeof swListeners['message'] !== 'function') process.exit(2);
// Fresh load, untouched, fresh copy lands inside the window: one swap.
navFresh('http://x/advanced-metrics');
if (reloads !== 1) process.exit(3);
// An immediate duplicate is rate-limited: no reload loop.
navFresh('http://x/advanced-metrics');
if (reloads !== 1) process.exit(4);
// The user starts interacting; once the rate limit lapses (31s on, still
// inside the 90s load window) a further nav-fresh still must not swap,
// because interaction stands the load swap down.
if (winListeners['pointerdown']) winListeners['pointerdown']();
else process.exit(5);
fakeNow += 31000;
navFresh('http://x/advanced-metrics');
if (reloads !== 1) process.exit(6);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "nav_fresh_load_swap_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
        assert res.returncode == 0, (res.stderr or res.stdout)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_nav_fresh_after_load_window_no_swap_node():
    """Behavioral: nav-fresh arriving after the load window (the user has
    been reading the painted shell for a while, even without a recorded
    interaction) must not reload the page out from under them."""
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
var document = { visibilityState: 'visible' };
var swListeners = {};
var winListeners = {};
var addEventListener = function(t, fn) { winListeners[t] = fn; };
var navigator = { serviceWorker: { addEventListener: function(n, fn) { swListeners[n] = fn; } } };
var location = { href: 'http://x/advanced-metrics', reload: function() { reloads++; } };
var fakeNow = 5000000;
Date.now = function() { return fakeNow; };
""" + src + r"""
function navFresh(url, extra) {
  var data = { type: 'nav-fresh', url: url };
  if (extra) { for (var k in extra) data[k] = extra[k]; }
  swListeners['message']({ data: data });
}
if (typeof swListeners['message'] !== 'function') process.exit(2);
// Two minutes after load, no interaction recorded: outside the window.
fakeNow += 120000;
navFresh('http://x/advanced-metrics');
if (reloads !== 0) process.exit(3);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "nav_fresh_late_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
        assert res.returncode == 0, (res.stderr or res.stdout)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_nav_fresh_home_swap_survives_interaction_node():
    """Behavioral: on the home page ("/"), nav-fresh still swaps the stale
    cached paint after the user has started scrolling/tapping -- home is
    the page the app opens on and has no view state to protect -- for the
    longer home window. It stands down once a text field holds typed
    input (the league form), which a reload would erase."""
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
var typedEls = [];
var document = {
  visibilityState: 'visible',
  querySelectorAll: function() { return typedEls; }
};
var swListeners = {};
var winListeners = {};
var addEventListener = function(t, fn) { winListeners[t] = fn; };
var navigator = { serviceWorker: { addEventListener: function(n, fn) { swListeners[n] = fn; } } };
var location = { href: 'http://x/', reload: function() { reloads++; } };
var fakeNow = 5000000;
Date.now = function() { return fakeNow; };
""" + src + r"""
function navFresh(url, extra) {
  var data = { type: 'nav-fresh', url: url };
  if (extra) { for (var k in extra) data[k] = extra[k]; }
  swListeners['message']({ data: data });
}
if (typeof swListeners['message'] !== 'function') process.exit(2);
// The user is already scrolling/tapping the painted home shell.
if (winListeners['pointerdown']) winListeners['pointerdown']();
else process.exit(11);
// Fresh copy lands two minutes in (past the league-page 90s window,
// inside the home window): home still swaps, interaction or not.
fakeNow += 120000;
navFresh('http://x/');
if (reloads !== 1) process.exit(3);
// An immediate duplicate is rate-limited: no reload loop.
navFresh('http://x/');
if (reloads !== 1) process.exit(4);
// Once the rate limit lapses, typed form input stands the swap down.
fakeNow += 31000;
typedEls = [{ type: 'text', value: 'someuser' }];
navFresh('http://x/');
if (reloads !== 1) process.exit(5);
// Clearing the field re-arms it.
typedEls = [{ type: 'text', value: '' }];
fakeNow += 31000;
navFresh('http://x/');
if (reloads !== 2) process.exit(6);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "nav_fresh_home_swap_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
        assert res.returncode == 0, (res.stderr or res.stdout)


def test_home_resume_refresh_wired():
    """Opening the PWA usually resumes the kept-alive home page instead of
    loading it, and home has no league for the league auto-revalidate to
    expire. The resume triggers must therefore also run the home-only
    in-place refresh (saved leagues + ticker, forced past their caches),
    which is gated to "/" and never reloads the document."""
    src = _freshness_iife()
    assert "function homeResumeRefresh()" in src
    assert "location.pathname !== '/'" in src
    assert "window.refreshHomeLeagues({ force: true })" in src
    # In-place ticker refresh: forced refetch swaps the new marquee in one
    # step; the painted ticker is never blanked first (no cache/track wipe).
    assert "window.populateHomeTicker({ force: true })" in src
    assert "window.__homeTickerHtml = ''" not in src
    assert "track.innerHTML = ''" not in src
    assert "window.brHomeResumeRefresh = homeResumeRefresh" in src
    assert "resumeGateCheck(awayMs, awayMs >= AWAY_REFRESH_MS);" in src
    assert "resumeGateCheck(awayMs, awayMs === null || awayMs >= AWAY_REFRESH_MS);" in src


def test_sw_late_network_notifies_after_explicit_refresh_fallback():
    block = SW[SW.index("async function handleNavigate") : SW.index("// ── Push notifications")]
    assert "notifyNavFresh(request, networkFetch, cached)" in block
    # Every page paints its cached shell on timeout (ScoreZone included: its
    # shell live-polls the API on boot), with the late-network nudge after it.
    assert "if (cached) {" in block
    assert "if (cached && !rzNav)" not in block
    assert block.index("notifyNavFresh(request, networkFetch, cached)") > block.index("if (cached) {")


def test_splash_stays_up_until_css_applies():
    # Regression: a hard refresh painted the page unstyled for seconds because
    # the splash hid at DOMContentLoaded while the async 1.2 MB dashboard.css
    # was still downloading. The splash now lifts only after the DOM is parsed
    # AND the main stylesheet has applied (or the safety timeout fires), which
    # also covers the explicit-refresh case the old brUserRefresh gate handled.
    assert 'id="brMainCss"' in APP_PY
    assert "window.__brCssReady" in APP_PY
    assert "document.styleSheets" in APP_PY
    # No synchronous removal path may bypass the CSS gate (the old warm-session
    # removal did -- and sessionStorage survives a browser hard refresh, which
    # is exactly how the unstyled flash reproduced).
    assert "_warm && !_userRefresh" not in APP_PY
    assert "maybeHide()" in APP_PY
    assert re.search(r"setTimeout\(hide,\d+\)", APP_PY)
    # __brWarmLaunch is gone: app.js no longer auto-reloads on warm
    # navigations, so the splash script no longer needs to broadcast it.
    assert "__brWarmLaunch" not in APP_PY


def test_legacy_refresh_button_uses_global_transaction_without_fake_timestamp():
    handler = APP_JS[APP_JS.index("// Refresh Button Handler"):]
    handler = handler[: handler.index("// ── ESPN email OTP")]
    assert "window.brRefreshLeague()" in handler
    assert "dataset.cacheTs = String(Date.now())" not in handler
    assert 'fetch("/api/refresh-page"' not in handler


def test_refresh_requires_new_authoritative_document_timestamp():
    src = _freshness_iife()
    assert "function extractFreshDocument(html, beforeTs)" in src
    assert "nextTs <= beforeTs" in src
    assert "stale refreshed document" in src
    assert "attempts = 3" not in src
    assert "function fetchFreshDocument(beforeTs, signal, url)" in src
    assert "cache: 'reload'" in src
    assert "cacheTs() !== acceptedTs" in src


def test_refresh_failure_keeps_old_timestamp_and_clears_busy_in_finally():
    src = _freshness_iife()
    assert "setRefreshFailure()" in src
    assert "} finally {" in src
    assert "doRefresh._busy = false" in src
    failure = src[src.index("function setRefreshFailure") : src.index("function setRefreshingLabel")]
    assert "dataset.cacheTs" not in failure


def test_hard_reload_records_expected_authoritative_timestamp():
    src = _freshness_iife()
    assert "brRefreshExpectedTs" in src
    assert "hardReload.expectedTs = acceptedTs" in src
    assert "ts >= expected" in src


def test_render_uses_league_cache_timestamp():
    # Pages stamp from the cross-worker freshness snapshot (the same
    # source /api/league-freshness serves), not the serving worker's
    # local entry ts -- a lagging worker's stamp read as stale to the
    # auto-revalidate gate forever and re-fired the refresh modal on
    # ordinary navigation.
    assert "cache_ts=_league_page_stamp_ms(platform, season, league_id)" in APP_PY
    assert "def _league_page_stamp_ms" in APP_PY
    assert "def _league_cache_ts_ms" in APP_PY
    assert "def _league_ctx_cache_valid" in APP_PY
    assert "def _touch_league_bust" in APP_PY


def test_refresh_league_touches_cross_worker_bust():
    fn = ADMIN[ADMIN.index("def api_refresh_league"):]
    fn = fn[: fn.index("def api_flush_value_cache")]
    assert "_touch_league_bust" in fn
    # Refresh marks the entry for a forced rebuild via force_refresh instead of
    # zeroing ts, so the stale-fallback keeps the old ts if the rebuild fails.
    # (internal_bp uses the lazy _dashboard_cache() accessor to avoid the
    # app circular import, so the cache var may be _dc rather than
    # DASHBOARD_CACHE.)
    assert '["force_refresh"] = True' in fn
    assert '["ts"] = 0' not in fn
    assert "clear_league_provider_cache_for_league" in fn


def test_context_rebuild_clears_platform_specific_provider_cache():
    fn = APP_PY[APP_PY.index("def get_league_ctx_from_cache") : APP_PY.index("# /api/trade-count")]
    assert 'platform == "sleeper"' in fn
    # Phase 1: matchup payloads are evicted only for the weeks the rebuild
    # will re-fetch (finalized weeks are reused from the previous ctx).
    assert "clear_league_provider_cache_for_league(" in fn
    assert "matchup_weeks=_refetch_weeks" in fn
    assert 'platform == "espn"' in fn
    assert "clear_espn_league_caches(league_id, season, weeks=_refetch_weeks)" in fn


def test_league_ctx_cache_valid_respects_bust_and_ttl(tmp_path, monkeypatch):
    pytest.importorskip("flask")
    import app

    platform, season, league_id = "sleeper", 2026, "busttest"
    monkeypatch.setattr(app, "_league_bust_path",
                        lambda *a: str(tmp_path / "bust"))
    now = time.time()
    fresh = {"ts": now, "ctx": {}}
    assert app._league_ctx_cache_valid(fresh, platform, season, league_id) is True
    assert app._league_ctx_cache_valid({"ts": 0}, platform, season, league_id) is False
    assert app._league_ctx_cache_valid(None, platform, season, league_id) is False
    stale = {"ts": now - app.CACHE_TTL - 10}
    assert app._league_ctx_cache_valid(stale, platform, season, league_id) is False

    app._touch_league_bust(platform, season, league_id)
    # Bust file is newer than the cached ts (written after ``now``).
    older = {"ts": now - 5}
    assert app._league_ctx_cache_valid(older, platform, season, league_id) is False


def test_league_cache_ts_ms_uses_entry_ts(monkeypatch):
    pytest.importorskip("flask")
    import app

    key = app._cache_key("sleeper", 2026, "tsleague")
    built = 1_700_000_000.0
    monkeypatch.setitem(app.DASHBOARD_CACHE, key, {"ts": built, "ctx": {}})
    assert app._league_cache_ts_ms("sleeper", 2026, "tsleague") == int(built * 1000)
    # Missing freshness is not a successful refresh and must stay unknown.
    assert app._league_cache_ts_ms("sleeper", 2026, "missing-league") == 0


def test_freshness_labels_handle_unknown_seconds_future_and_days():
    src = _freshness_iife()
    assert "value < 100000000000" in src
    assert "value > Date.now() + 5 * 60000" in src
    # Two label sites (updateSheetTime + updateChip) plus the auto-revalidate
    # freshness gate, which reuses the same seconds/future-tolerant normalization.
    # Since 2026-10-27 the label sites normalize an override-aware value:
    # a portfolio refresh supplies its own refreshedAt stamp (the page's
    # cache-ts is the nav league's, not the portfolio cards'), while every
    # other caller still falls back to cacheTs().
    assert src.count("normalizeTimestamp(tsOverride != null ? tsOverride : cacheTs())") == 2
    assert src.count("normalizeTimestamp(cacheTs())") == 1
    assert "t.textContent = ts ? 'Updated ' + fmtAge(ts) : ''" in src
    assert "el.textContent = t ? fmtAge(t, true) : 'Unknown'" in src
    assert "'d ago'" in src


def test_root_swap_rejects_an_older_same_league_snapshot():
    assert "sameSnapshot" in APP_JS
    assert "incomingTs < currentTs" in APP_JS
    assert "stale league snapshot" in APP_JS
    assert "['platform', 'season', 'leagueId']" in APP_JS


def test_invalidated_context_rebuild_advances_authoritative_timestamp(tmp_path, monkeypatch):
    pytest.importorskip("flask")
    import app

    platform, season, league_id = "sleeper", 2026, "rebuildtest"
    key = app._cache_key(platform, season, league_id)
    old_ts = time.time() - 10
    monkeypatch.setattr(app, "_league_bust_path", lambda *a: str(tmp_path / "bust"))
    monkeypatch.setitem(app.DASHBOARD_CACHE, key, {"ts": old_ts, "ctx": {"users": [], "rosters": []}})
    monkeypatch.setattr(app, "build_league_context", lambda *a: {"users": [], "rosters": []})
    monkeypatch.setattr(app, "get_viewer_session_for_league", lambda *a: {})

    app._touch_league_bust(platform, season, league_id)
    app.get_league_ctx_from_cache(platform, league_id, season)
    assert app.DASHBOARD_CACHE[key]["ts"] > old_ts
    assert app._league_cache_ts_ms(platform, season, league_id) == int(app.DASHBOARD_CACHE[key]["ts"] * 1000)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_do_refresh_busy_guard_and_overlay_node():
    """Smoke-check the Refresh IIFE still parses and exposes the overlay id."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    assert "brRefreshOverlay" in src
    assert "doRefresh._busy" in src
    # Syntax-check just the IIFE by wrapping it; it references window/document.
    harness = (
        "var window = global; var document = { addEventListener: function(){}, "
        "getElementById: function(){ return null; }, "
        "createElement: function(){ return { style: {}, setAttribute: function(){}, "
        "innerHTML: '', querySelector: function(){ return null; } }; }, "
        "body: { appendChild: function(){} } };\n"
        "var navigator = { serviceWorker: null };\n"
        "var location = { href: 'http://x/sleeper/2026/abc/dashboard', "
        "pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };\n"
        "window.matchMedia = function(){ return { matches: true }; };\n"
        "var setInterval = function(){ return 0; };\n"
        + src + "\n"
        "if (typeof window.brUpdateFreshness !== 'function') process.exit(2);\n"
        "process.exit(0);\n"
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "freshness_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", "--check", fp], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        res = subprocess.run(["node", fp], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout

@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_refresh_transaction_success_stale_failure_and_double_click_node():
    """Exercise the shared transaction rather than only matching source strings."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){ reloads++; } };
window.location = location;
var navigator = { serviceWorker: null };
var reloads = 0, postCount = 0, getCount = 0, mode = 'success';
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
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
var realSetTimeout = globalThis.setTimeout;
// Compress ONLY the stale-wait backoff delays (they total ~21.75s of
// real time) so the stale phase below runs in milliseconds. Every
// other app timer keeps its real delay -- in particular the 90s
// stuck-run watchdog must NOT fire mid-test.
var setTimeout = function(fn, ms){
  if (ms === 1250 || ms === 2500 || ms === 4000 || ms === 6000 || ms === 8000) return realSetTimeout(fn, 25);
  return realSetTimeout(fn, ms);
};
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
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve(response(true)); }
  getCount++;
  if (mode === 'failure') return Promise.reject(new Error('network'));
  var ts = mode === 'stale' ? '1000' : '2000';
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + ts + '"></main>'));
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  var a = window.brRefreshLeague();
  var b = window.brRefreshLeague();
  await Promise.all([a, b]);
  if (postCount !== 1 || getCount !== 1 || root.dataset.cacheTs !== '2000' || window.brRefreshLeague._busy) process.exit(2);

  mode = 'stale'; root.dataset.cacheTs = '1000'; postCount = 0; getCount = 0;
  await window.brRefreshLeague();
  // A stale document is waited out on the bounded backoff (the server
  // rebuild can lag the fetch): 1 initial attempt + 5 retries = 6
  // fetches before the run fails honestly.
  if (postCount !== 1 || getCount !== 6 || root.dataset.cacheTs !== '1000' || window.brRefreshLeague._busy || sheetTime.textContent.indexOf('Failed') !== 0) process.exit(3);

  mode = 'failure'; postCount = 0; getCount = 0;
  await window.brRefreshLeague();
  if (postCount !== 1 || getCount !== 1 || root.dataset.cacheTs !== '1000' || window.brRefreshLeague._busy || button.disabled) process.exit(4);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(5); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_transaction.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


def test_auto_revalidate_never_swaps_advanced_metrics_page():
    """The silent stale-while-revalidate pass must not swap Advanced Metrics.

    The page's whole UI (selected metric, compare columns, filters, open
    pickers) lives in in-memory page state, and its script is inline, so
    canSwapInPlace() cannot tell it is swap-unsafe. A root swap landing
    mid-interaction re-runs the bootstrap and resets the page, which reads
    as a random repaint. The pass may still warm the league cache.
    """
    src = _freshness_iife()
    assert "function autoSwapBlocked()" in src
    assert "document.getElementById('amCmdBar')" in src
    # Trade Database is blocked for the same reason: its list renders from
    # an API fetch into in-memory filter/page state, so a silent swap
    # re-runs the bootstrap, drops the painted trades back to skeletons
    # and refetches -- the page reads as if it refreshed itself.
    assert "document.getElementById('tdbList')" in src
    # The silent pass gates its swap on the blocklist...
    assert (
        "if (!autoSwapBlocked() && canSwapInPlace() && "
        "window.brSwapPageRoot(fresh.html))"
    ) in src
    # ...while the explicit, user-initiated Refresh keeps its own swap path.
    assert "if (canSwapInPlace() && window.brSwapPageRoot(fresh.html))" in src


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_revalidate_warms_but_does_not_swap_metrics_node():
    """Behavioral: on an Advanced Metrics page the silent pass still expires
    and refetches (warming the cache) but never calls brSwapPageRoot."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/metrics', pathname: '/sleeper/2026/abc/metrics', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, swapCount = 0;
var staleTs = String(Date.now() - 20 * 60000);
var root = { dataset: { cacheTs: staleTs, season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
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
  var m = /data-cache-ts=[\"'](\d+)/.exec(html);
  return { getElementById: function(id){ return id === 'page-root' && m ? { dataset: { cacheTs: m[1] } } : null; } };
};
window.brSwapPageRoot = function(html){
  swapCount++;
  var m = /data-cache-ts=[\"'](\d+)/.exec(html);
  if (!m) return false;
  root.dataset.cacheTs = m[1];
  return true;
};
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: 0, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: Date.now(), building: false }))); }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + Date.now() + '"></main>'));
};
""" + src + r"""
(async function(){
  // Control page (no Advanced Metrics marker): a stale snapshot swaps in place.
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1 || getCount !== 1 || swapCount !== 1) process.exit(2);
  if (root.dataset.cacheTs === staleTs) process.exit(3);
  // Advanced Metrics page: stale again, marker present. The pass must still
  // expire + refetch (cache warmed for the next load) but never swap.
  root.dataset.cacheTs = staleTs;
  elements['amCmdBar'] = {};
  postCount = 0; getCount = 0;
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1 || getCount !== 1) process.exit(4);
  if (swapCount !== 1) process.exit(5);
  if (root.dataset.cacheTs !== staleTs) process.exit(6);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(7); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "auto_revalidate_metrics.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_revalidate_warms_but_does_not_swap_trade_database_node():
    """Behavioral: on a Trade Database page the silent pass still expires
    and refetches (warming the cache) but never calls brSwapPageRoot, so
    trades that already painted are not thrown back to skeletons by a
    bootstrap re-run."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/trade-database', pathname: '/sleeper/2026/abc/trade-database', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, swapCount = 0;
var staleTs = String(Date.now() - 20 * 60000);
var root = { dataset: { cacheTs: staleTs, season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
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
  var m = /data-cache-ts=[\"'](\d+)/.exec(html);
  return { getElementById: function(id){ return id === 'page-root' && m ? { dataset: { cacheTs: m[1] } } : null; } };
};
window.brSwapPageRoot = function(html){
  swapCount++;
  var m = /data-cache-ts=[\"'](\d+)/.exec(html);
  if (!m) return false;
  root.dataset.cacheTs = m[1];
  return true;
};
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: 0, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: Date.now(), building: false }))); }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + Date.now() + '"></main>'));
};
""" + src + r"""
(async function(){
  // Control page (no Trade Database marker): a stale snapshot swaps in place.
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1 || getCount !== 1 || swapCount !== 1) process.exit(2);
  if (root.dataset.cacheTs === staleTs) process.exit(3);
  // Trade Database page: stale again, marker present. Warm but never swap.
  root.dataset.cacheTs = staleTs;
  elements['tdbList'] = {};
  postCount = 0; getCount = 0;
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1 || getCount !== 1) process.exit(4);
  if (swapCount !== 1) process.exit(5);
  if (root.dataset.cacheTs !== staleTs) process.exit(6);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(7); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "auto_revalidate_tdb.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


def test_refresh_runs_are_bound_to_the_page_they_started_on():
    """A refresh run must never write into a page the user navigated to.

    Regression for the bounce back to the dashboard on first launch: the
    silent auto-revalidate fires on the landing page (its snapshot is
    stale), the user taps into another page while the fetch is in flight,
    and the landing page's document used to swap into the new page's root.
    """
    src = _freshness_iife()
    # All three refresh paths pin the URL they started on (manual
    # doRefresh, the silent auto-revalidate, and the shared targeted
    # section refresh used by pull-to-refresh)...
    assert src.count("var startHref = location.href;") == 3
    assert "fetchFreshDocument(beforeTs, controller ? controller.signal : undefined, startHref)" in src
    # ...fetch that pinned URL instead of the live location...
    assert "function fetchFreshDocument(beforeTs, signal, url)" in src
    assert "var target = url || location.href;" in src
    # ...and refuse to swap when the location moved mid-run.
    assert src.count("if (location.href !== startHref)") >= 3
    # Soft navigation cancels a running refresh outright (the same call the
    # league switcher and beforeunload already make).
    softnav = APP_JS.index("function softNav(url, isPop)")
    softnav_body = APP_JS[softnav:softnav + 3000]
    assert "if (window.brCancelRefresh) window.brCancelRefresh();" in softnav_body


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_revalidate_does_not_swap_after_navigation_away_node():
    """Behavioral: start the silent pass on the dashboard, navigate to
    Standings while its page fetch is in flight, and the dashboard document
    must not be swapped in when the fetch lands. Staying put still swaps."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var DASH = 'http://x/sleeper/2026/abc/dashboard';
var STAND = 'http://x/sleeper/2026/abc/standings';
var location = { href: DASH, pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getUrls = [], swapCount = 0;
var root = { dataset: { cacheTs: String(Date.now() - 20 * 60000), season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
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
var realSetTimeout = globalThis.setTimeout;
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(html){
  var m = /data-cache-ts=["'](\d+)/.exec(html);
  return { getElementById: function(id){ return id === 'page-root' && m ? { dataset: { cacheTs: m[1] } } : null; } };
};
window.brSwapPageRoot = function(html){ swapCount++; return true; };
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
var resolveGet = null;
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: 0, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: Date.now(), building: false }))); }
  getUrls.push(url);
  return new Promise(function(res){ resolveGet = function(){ res(response(true, '<main id="page-root" data-cache-ts="' + Date.now() + '"></main>')); }; });
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  var p = window.brMaybeAutoRevalidate();
  await wait(50);
  if (!resolveGet) process.exit(9);
  // The fetch went out for the page the pass started on.
  if (getUrls.length !== 1 || getUrls[0] !== DASH) process.exit(8);
  // User taps into Standings while the dashboard fetch is in flight.
  location.href = STAND;
  location.pathname = '/sleeper/2026/abc/standings';
  resolveGet();
  await p;
  if (postCount !== 1) process.exit(2);
  if (swapCount !== 0) process.exit(3);
  if (window.brRefreshLeague._busy) process.exit(4);
  // Control: same stale snapshot, no navigation -- the swap still happens.
  location.href = DASH;
  location.pathname = '/sleeper/2026/abc/dashboard';
  root.dataset.cacheTs = String(Date.now() - 20 * 60000);
  var p2 = window.brMaybeAutoRevalidate();
  await wait(50);
  if (!resolveGet) process.exit(7);
  resolveGet();
  await p2;
  if (swapCount !== 1) process.exit(5);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(6); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "auto_revalidate_nav_race.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


def test_refresh_busy_tap_feedback_and_watchdog_pins():
    """A manual tap while a run holds _busy must not vanish silently, and a
    run that never settles must not hold _busy (and the button) forever."""
    src = _freshness_iife()
    # The watchdog is a named 90s constant, armed once per run on BOTH the
    # manual and the silent path, and recovers through failStuckRefresh()
    # (failure-card settle), NOT the silent cancelRefresh() hide.
    assert "REFRESH_WATCHDOG_MS = 90 * 1000" in src
    assert "function armRefreshWatchdog(runId, watchdogMs)" in src
    assert "function clearRefreshWatchdog(runId)" in src
    assert src.count("armRefreshWatchdog(runId);") == 1
    # Auto-revalidate runs arm the longer watchdog: their budget stack
    # (expire + 75s probe + a documented 30-60s live build) cannot fit
    # the manual run's 90s.
    assert "AUTO_REFRESH_WATCHDOG_MS = 150 * 1000" in src
    assert "armRefreshWatchdog(runId, AUTO_REFRESH_WATCHDOG_MS);" in src
    arm = src[src.index("function armRefreshWatchdog") : src.index("function cancelRefresh")]
    assert "if (doRefresh._watchdogRun !== runId) return;" in arm
    assert "if (doRefresh._run !== runId) return;" in arm
    assert "failStuckRefresh();" in arm
    assert "cancelRefresh();" not in arm
    # The watchdog recovery mirrors cancelRefresh()'s cleanup (run bumped,
    # controller aborted, busy/manual/tap flags cleared, chip settled) and
    # ends on the failure card whose retry starts a fresh run directly.
    fail = src[src.index("function failStuckRefresh") : src.index("function armRefreshWatchdog")]
    assert "doRefresh._run = (doRefresh._run || 0) + 1;" in fail
    assert "doRefresh._controller.abort();" in fail
    assert "doRefresh._busy = false;" in fail
    assert "doRefresh._manual = false;" in fail
    assert "doRefresh._tapFeedback = false;" in fail
    assert "window.brPtrSettle" in fail
    assert "showRefreshFailure(false, function () { doRefresh(); })" in fail
    # Runs are tagged manual vs silent so the busy-tap branch can tell them
    # apart; every settle/cancel path clears the tag and the timer.
    assert "doRefresh._manual = true;" in src
    assert src.count("clearRefreshWatchdog(runId);") >= 2
    cancel = src[src.index("function cancelRefresh") : src.index("async function doRefresh")]
    assert "clearRefreshWatchdog();" in cancel
    assert "doRefresh._manual = false;" in cancel
    # The busy branch itself: no second run, no cancel of the in-flight
    # run -- a silent run just gets its in-progress state surfaced.
    _dr = src.index("async function doRefresh()")
    busy = src[_dr : src.index("if (doRefresh._controller) doRefresh._controller.abort();", _dr)]
    assert "if (doRefresh._busy) {" in busy
    assert "if (!doRefresh._manual) {" in busy
    assert "doRefresh._tapFeedback = true;" in busy
    assert "setRefreshingLabel();" in busy
    assert "expireLeague" not in busy
    assert "cancelRefresh" not in busy


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_manual_tap_during_silent_revalidate_shows_refreshing_node():
    """Behavioral: start the silent auto-revalidate with its page fetch
    held open, tap Refresh Data, and the tap must surface the refreshing
    label WITHOUT starting a second expire/fetch; when the silent run
    lands, the real freshness label is restored and _busy is clear."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0;
var timers = {}, nextTimerId = 1;
var realSetTimeout = globalThis.setTimeout;
var setTimeout = function(fn, ms){ var id = nextTimerId++; timers[id] = { fn: fn, ms: ms, cleared: false }; return id; };
var clearTimeout = function(id){ if (timers[id]) timers[id].cleared = true; };
var root = { dataset: { cacheTs: String(Date.now() - 20 * 60000), season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var btnLabel = { textContent: 'Refresh Data' };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){}, querySelector: function(){ return btnLabel; } };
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
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
var resolveGet = null;
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: 0, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: Date.now(), building: false }))); }
  getCount++;
  return new Promise(function(res){ resolveGet = function(){ res(response(true, '<main id="page-root" data-cache-ts="' + Date.now() + '"></main>')); }; });
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
function watchdogTimers(){ return Object.keys(timers).map(function(k){ return timers[k]; }).filter(function(t){ return t.ms === 150000; }); }
(async function(){
  var p = window.brMaybeAutoRevalidate();
  await wait(30);
  if (!window.brRefreshLeague._busy) process.exit(2);
  if (window.brRefreshLeague._manual) process.exit(3);
  if (postCount !== 1 || getCount !== 1) process.exit(4);
  // The manual tap: registers on the label, starts nothing new.
  await window.brRefreshLeague();
  if (sheetTime.textContent !== '…') process.exit(5);
  if (btnLabel.textContent !== 'Refreshing…') process.exit(6);
  if (postCount !== 1 || getCount !== 1) process.exit(7);
  if (!window.brRefreshLeague._busy) process.exit(8);
  // The silent run lands: labels restored, busy cleared, watchdog disarmed.
  resolveGet();
  await p;
  if (window.brRefreshLeague._busy) process.exit(9);
  if (sheetTime.textContent === '…' || sheetTime.textContent === '') process.exit(10);
  var wd = watchdogTimers();
  if (wd.length !== 1 || !wd[0].cleared) process.exit(11);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(12); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "busy_tap_feedback.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_refresh_watchdog_recovers_stuck_run_and_spares_newer_run_node():
    """Behavioral: a manual run whose fetch never settles is recovered by
    the watchdog at REFRESH_WATCHDOG_MS (busy cleared, button re-enabled,
    overlay settled on the FAILURE card, not silently hidden); a stale
    watchdog firing late must not touch a newer run that replaced the
    cancelled one."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0;
var timers = {}, nextTimerId = 1;
var realSetTimeout = globalThis.setTimeout;
var setTimeout = function(fn, ms){ var id = nextTimerId++; timers[id] = { fn: fn, ms: ms, cleared: false }; return id; };
var clearTimeout = function(id){ if (timers[id]) timers[id].cleared = true; };
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var btnLabel = { textContent: 'Refresh Data' };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){}, querySelector: function(){ return btnLabel; } };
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
var resolveGet = null;
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve(response(true)); }
  getCount++;
  return new Promise(function(res){ resolveGet = function(){ res(response(true, '<main id="page-root" data-cache-ts="2000"></main>')); }; });
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
function lastWatchdog(){ var ks = Object.keys(timers).filter(function(k){ return timers[k].ms === 90000; }); return ks.length ? timers[ks[ks.length - 1]] : null; }
function fireWatchdog(){ Object.keys(timers).forEach(function(k){ var t = timers[k]; if (t.ms === 90000 && !t.cleared) { t.cleared = true; t.fn(); } }); }
(async function(){
  // Run A never settles (its page fetch is held open forever).
  var a = window.brRefreshLeague();
  a.catch(function(){});
  await wait(30);
  if (!window.brRefreshLeague._busy || !button.disabled) process.exit(2);
  if (postCount !== 1 || getCount !== 1) process.exit(3);
  // The watchdog fires: the stuck run is failed (not silently cancelled),
  // the button revives, and the modal stays up on its failure card.
  fireWatchdog();
  if (window.brRefreshLeague._busy) process.exit(4);
  if (button.disabled) process.exit(5);
  if (!elements['brRefreshOverlay'] || elements['brRefreshOverlay'].style.display !== 'flex') process.exit(6);
  if (btnLabel.textContent !== 'Refresh Data') process.exit(7);
  // Run B starts, is cancelled, and run C replaces it. Firing run B's
  // (already cleared) watchdog late must not touch run C.
  var b = window.brRefreshLeague();
  b.catch(function(){});
  await wait(30);
  if (!window.brRefreshLeague._busy) process.exit(8);
  var staleWatchdog = lastWatchdog();
  window.brCancelRefresh();
  var c = window.brRefreshLeague();
  await wait(30);
  if (!window.brRefreshLeague._busy) process.exit(9);
  staleWatchdog.fn();
  if (!window.brRefreshLeague._busy) process.exit(10);
  // Run C settles normally; its watchdog is disarmed, busy clears.
  resolveGet();
  await c;
  if (window.brRefreshLeague._busy) process.exit(11);
  if (!lastWatchdog().cleared) process.exit(12);
  if (root.dataset.cacheTs !== '2000') process.exit(13);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(14); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_watchdog.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_refresh_watchdog_failure_card_try_again_starts_a_new_run_node():
    """Behavioral: a run that hits the watchdog ends with _busy false and
    the overlay in its failure state, and the failure card's Try again
    starts a NEW run (a second expire + fetch) that can succeed."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0;
var timers = {}, nextTimerId = 1;
var realSetTimeout = globalThis.setTimeout;
var setTimeout = function(fn, ms){ var id = nextTimerId++; timers[id] = { fn: fn, ms: ms, cleared: false }; return id; };
var clearTimeout = function(id){ if (timers[id]) timers[id].cleared = true; };
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var btnLabel = { textContent: 'Refresh Data' };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){}, querySelector: function(){ return btnLabel; } };
var retryBtn = { _click: null, addEventListener: function(ev, fn){ this._click = fn; } };
var dismissBtn = { addEventListener: function(){} };
function makeOverlay(){
  return {
    style: {}, innerHTML: '', _state: '',
    classList: { add: function(){}, remove: function(){} },
    setAttribute: function(k, v){ if (k === 'data-state') this._state = v; },
    getAttribute: function(){ return null; },
    addEventListener: function(){}, removeEventListener: function(){},
    querySelector: function(sel){
      if (sel === '.br-refresh-modal-retry') return retryBtn;
      if (sel === '.br-refresh-modal-dismiss') return dismissBtn;
      return { style: {}, textContent: '' };
    }
  };
}
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var document = {
  visibilityState: 'visible',
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  addEventListener: function(){},
  createElement: function(){ return makeOverlay(); },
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
var resolveGet = null;
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve(response(true)); }
  getCount++;
  return new Promise(function(res){ resolveGet = function(){ res(response(true, '<main id="page-root" data-cache-ts="2000"></main>')); }; });
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
function fireWatchdog(){ Object.keys(timers).forEach(function(k){ var t = timers[k]; if (t.ms === 90000 && !t.cleared) { t.cleared = true; t.fn(); } }); }
(async function(){
  // Run A never settles (its page fetch is held open forever).
  var a = window.brRefreshLeague();
  a.catch(function(){});
  await wait(30);
  if (!window.brRefreshLeague._busy) process.exit(2);
  if (postCount !== 1 || getCount !== 1) process.exit(3);
  // The watchdog ends it as a failure: busy cleared, failure card up.
  fireWatchdog();
  if (window.brRefreshLeague._busy) process.exit(4);
  if (button.disabled) process.exit(5);
  var overlay = elements['brRefreshOverlay'];
  if (!overlay || overlay.style.display !== 'flex') process.exit(6);
  if (overlay._state !== 'failure') process.exit(7);
  if (typeof retryBtn._click !== 'function') process.exit(8);
  // Try again starts a NEW run: a second expire + fetch, busy again.
  retryBtn._click();
  await wait(30);
  if (!window.brRefreshLeague._busy) process.exit(9);
  if (postCount !== 2 || getCount !== 2) process.exit(10);
  // The new run lands fresh and settles normally.
  resolveGet();
  await wait(50);
  if (window.brRefreshLeague._busy) process.exit(11);
  if (root.dataset.cacheTs !== '2000') process.exit(12);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(13); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_watchdog_retry.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


def test_resume_revalidate_hooks_present():
    """Opening the PWA usually RESUMES the page iOS kept alive instead of
    loading it, so the load-time auto-revalidate never runs and the data
    (and its Updated label) stay as old as the last visit. The freshness
    IIFE must therefore re-run the same pass on a real resume: returning
    visible after AWAY_REFRESH_MS hidden, or a bfcache pageshow. The away
    gate is 15 minutes (Kaedon, 2026-12-01): only refresh on app open
    when the user has been gone over 15 minutes, so the old 60s resume
    constant is gone and both the resume hooks and the load-time
    snapshot-age gate share the one named gate."""
    src = _freshness_iife()
    assert "AWAY_REFRESH_MS = 15 * 60 * 1000" in src
    assert "RESUME_REVALIDATE_MS" not in src
    assert "if (gatePassed) { autoRevalidate(); homeResumeRefresh(); return; }" in src
    assert "function resumeGateCheck(awayMs, gatePassed)" in src
    assert "AUTO_REVALIDATE_MS" not in src
    assert "document.addEventListener('visibilitychange'" in src
    assert "resumeGateCheck(awayMs, awayMs >= AWAY_REFRESH_MS);" in src
    assert "window.addEventListener('pageshow'" in src
    assert "resumeGateCheck(awayMs, awayMs === null || awayMs >= AWAY_REFRESH_MS);" in src
    # The load-time pass uses the snapshot's age as its away proxy.
    # The live-bypass arm lowers that proxy gate to the LIVE_REFRESH_MS
    # floor (2026-12-20 tab-return fix), never to zero.
    assert "Date.now() - ts < (allowLive ? LIVE_REFRESH_MS : AWAY_REFRESH_MS)" in src


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_open_snapshot_age_gate_behavior_node():
    """Behavioral: the load-time pass uses the snapshot's age as the
    away proxy (Kaedon, 2026-12-01: refresh on open only after 15+
    minutes gone). A landing whose snapshot is 10 minutes old stands
    down entirely (no expire, no fetch, no swap, no modal); one whose
    snapshot is 16 minutes old runs the full pass."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, swapCount = 0;
var root = { dataset: { cacheTs: String(Date.now() - 10 * 60000), season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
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
  swapCount++;
  var m = /data-cache-ts=["'](\d+)/.exec(html);
  if (!m) return false;
  root.dataset.cacheTs = m[1];
  return true;
};
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: 0, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: Date.now(), building: false }))); }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + Date.now() + '"></main>'));
};
""" + src + r"""
(async function(){
  // Snapshot 10 minutes old: under the away gate, the pass stands down.
  await window.brMaybeAutoRevalidate();
  if (postCount !== 0 || getCount !== 0 || swapCount !== 0) process.exit(2);
  if (window.brRefreshLeague._busy) process.exit(3);
  // Snapshot 16 minutes old: over the gate, the full pass runs.
  root.dataset.cacheTs = String(Date.now() - 16 * 60000);
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1 || getCount !== 1 || swapCount !== 1) process.exit(4);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(5); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "open_snapshot_age_gate.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_resume_revalidate_behavior_node():
    """Behavioral: quick and medium absences (30s, 5 min, 14 min away) do
    not revalidate; a return after 15+ min away runs the silent pass
    (expire + refetch + swap); a bfcache pageshow is gated by the same
    15-minute away stamp when one exists and revalidates without one,
    while a plain pageshow does not."""
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, swapCount = 0;
var fakeNow = 1700000000000;
Date.now = function() { return fakeNow; };
var root = { dataset: { cacheTs: String(fakeNow - 9 * 3600000), season: '2026' }, querySelectorAll: function(){ return []; } };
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
  var m = /data-cache-ts=[\"'](\d+)/.exec(html);
  return { getElementById: function(id){ return id === 'page-root' && m ? { dataset: { cacheTs: m[1] } } : null; } };
};
window.brSwapPageRoot = function(html){
  swapCount++;
  var m = /data-cache-ts=[\"'](\d+)/.exec(html);
  if (!m) return false;
  root.dataset.cacheTs = m[1];
  return true;
};
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: 0, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: fakeNow, building: false }))); }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + fakeNow + '"></main>'));
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
function vis(state){
  document.visibilityState = state;
  if (docListeners['visibilitychange']) docListeners['visibilitychange']();
}
(async function(){
  if (typeof docListeners['visibilitychange'] !== 'function') process.exit(2);
  if (typeof winListeners['pageshow'] !== 'function') process.exit(3);
  // Quick app-switch: 30s away is not a reopen, no revalidate.
  vis('hidden'); fakeNow += 30000; vis('visible');
  await wait(30);
  if (postCount !== 0 || getCount !== 0) process.exit(4);
  // A real break that is still under the 15-minute away gate (5 min,
  // then 14 min): no revalidate, no modal, resume as-is.
  vis('hidden'); fakeNow += 300000; vis('visible');
  await wait(30);
  if (postCount !== 0 || getCount !== 0) process.exit(12);
  vis('hidden'); fakeNow += 840000; vis('visible');
  await wait(30);
  if (postCount !== 0 || getCount !== 0) process.exit(13);
  // Away over an hour (the 9h-old label case): returning runs the pass.
  vis('hidden'); fakeNow += 3600000; vis('visible');
  await wait(50);
  if (postCount !== 1 || getCount !== 1 || swapCount !== 1) process.exit(5);
  if (root.dataset.cacheTs !== String(fakeNow)) process.exit(6);
  // Plain pageshow (not a bfcache restore): no pass.
  root.dataset.cacheTs = String(fakeNow - 3600000);
  winListeners['pageshow']({ persisted: false });
  await wait(30);
  if (postCount !== 1) process.exit(7);
  // bfcache restore after a short stamped absence (5 min): gated out.
  vis('hidden'); fakeNow += 300000;
  document.visibilityState = 'visible';
  winListeners['pageshow']({ persisted: true });
  await wait(30);
  if (postCount !== 1 || getCount !== 1) process.exit(10);
  // bfcache restore after a long stamped absence (16 min): the pass runs.
  vis('hidden'); fakeNow += 960000;
  document.visibilityState = 'visible';
  winListeners['pageshow']({ persisted: true });
  await wait(50);
  if (postCount !== 2 || getCount !== 2 || swapCount !== 2) process.exit(8);
  // bfcache restore with no hidden stamp: the fallback still runs the
  // pass for the repainted old page.
  root.dataset.cacheTs = String(fakeNow - 3600000);
  winListeners['pageshow']({ persisted: true });
  await wait(50);
  if (postCount !== 3 || getCount !== 3 || swapCount !== 3) process.exit(11);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(9); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "resume_revalidate_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


# ── First load after the 15-min window (2026-12-08) ─────────────────────
# The auto-revalidate pass used to expire (which builds nothing) and then
# re-fetch the whole document on the ~22s stale-retry loop, while the
# cold rebuild it was waiting on takes 7-28s (30-60s live) plus lock
# waits that serve stale -- so the first load after the away window
# failed or hung, and closing the app worked because attempt 1's server
# build had warmed the cache by then. The 2026-12-08 fix: expire kicks
# the warm, the auto path waits on a cheap cache-only freshness probe
# and fetches the document once, the auto modal gets a delayed escape,
# and auto routes through the brPageRefresh / section-swap tiers like
# doRefresh.
#
# Superseded for the auto pass (2026-12-18): even with the warm kick,
# expire forced a FULL rebuild on every open, and Phase 2's per-section
# fast path never ran because expire invalidated the cache first. The
# auto pass now calls /api/revalidate-league (section-only: due
# sections refresh in the background, the cached ctx keeps serving),
# waits on the section probe (2s / 30s / 15 polls) only when sections
# are due, and settles success with the cached paint on a timed-out
# wait. Manual Refresh Data still expires + fully rebuilds, and the
# full-build probe machinery above remains for the manual/document
# paths. See tests/test_auto_revalidate_sections.py.

def _auto_block() -> str:
    src = _freshness_iife()
    return src[src.index("async function autoRevalidate()"):src.index("window.brMaybeAutoRevalidate")]


def test_first_load_probe_and_tier_pins():
    src = _freshness_iife()
    auto = _auto_block()
    # The full-build probe variant still exists (bounded polls, ~3s
    # interval, 75s budget) as a fetch utility...
    assert "function fetchFreshDocumentWithProbe(beforeTs, signal, url)" in src
    assert "var FRESHNESS_PROBE_INTERVAL_MS = 3000;" in src
    assert "var FRESHNESS_PROBE_BUDGET_MS = 75000;" in src
    assert "var FRESHNESS_PROBE_MAX_POLLS = 25;" in src
    assert "'/api/league-freshness?platform='" in src
    # The manual path keeps the plain 3-arg document fetch, unchanged.
    assert "function fetchFreshDocument(beforeTs, signal, url)" in src
    assert "fetchFreshDocument(beforeTs, controller ? controller.signal : undefined, startHref)" in src
    # ...but the AUTO pass no longer waits on a full build: it
    # section-revalidates, waits on the section probe (2s / 30s / 15
    # polls) only when sections are due, and fetches the document
    # exactly once via the plain fetch when the section ts advances.
    assert "fetchFreshDocumentWithProbe" not in auto
    assert "await revalidateLeague(controller ? controller.signal : undefined)" in auto
    assert "waitForSectionFreshTs(beforeTs, controller ? controller.signal : undefined)" in auto
    assert "var SECTION_PROBE_INTERVAL_MS = 2000;" in src
    assert "var SECTION_PROBE_BUDGET_MS = 30000;" in src
    assert "var SECTION_PROBE_MAX_POLLS = 15;" in src
    # Auto routes through the cheap tiers first, like doRefresh.
    assert "var autoPageHook = window.brPageRefresh;" in auto
    assert "window.brSwapChangedSections(fresh.html)" in auto
    # Auto modal gets the delayed escape (armed right after the show).
    assert "armDelayedAutoEscape();" in auto
    # Hard bounds Kaedon set: the 15-min gate and the manual run's 90s
    # watchdog stay. (Auto runs arm AUTO_REFRESH_WATCHDOG_MS instead --
    # the Batch B budget reconciliation approved 2026-12-10.)
    assert "var AWAY_REFRESH_MS = 15 * 60 * 1000;" in src
    assert "var REFRESH_WATCHDOG_MS = 90 * 1000;" in src


def test_expire_kicks_warm_and_freshness_endpoint_is_cache_only():
    # Expire kicks the existing deduplicated warm with revalidate=True
    # and reports the building status.
    assert "_warm_league_ctx_async(platform, league_id, season, revalidate=True)" in ADMIN
    assert 'jsonify({"ok": True, "building": building})' in ADMIN
    # The probe endpoint exists, is served from the cache timestamp
    # helper, and shares refresh-league's authorization.
    assert '"/api/league-freshness"' in ADMIN
    probe = ADMIN[ADMIN.index("def api_league_freshness"):]
    probe = probe[: probe.index("@internal_bp.route", 10)] if "@internal_bp.route" in probe[10:] else probe
    # Cross-worker truth (Batch B): the probe answers from the shared
    # freshness snapshot (local ts vs the single-flight generation
    # marker), not this worker's cache entry alone.
    assert "_league_freshness_snapshot(platform, season, league_id)" in probe
    assert "_refresh_league_authorized(" in probe
    assert "get_league_ctx_from_cache(" not in probe


_AUTO_HARNESS_HEAD = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, probeCount = 0, swapCount = 0, hookCount = 0;
var staleTs = Date.now() - 16 * 60000;
var freshTs = Date.now();
var root = { dataset: { cacheTs: String(staleTs), season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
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
  swapCount++;
  var m = /data-cache-ts=["'](\d+)/.exec(html);
  if (!m) return false;
  root.dataset.cacheTs = m[1];
  return true;
};
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
"""


def _run_node(harness: str, timeout: int = 25):
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "first_load_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=timeout)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_probe_waits_for_fresh_then_fetches_document_once_node():
    """Behavioral: the section revalidate reports due sections; the
    auto pass polls the freshness probe (the section refresh bumps the
    cache ts when it lands) instead of re-fetching the document, and
    fetches the document exactly once when the probe reports the new
    ts, then swaps it in."""
    src = _freshness_iife()
    harness = _AUTO_HARNESS_HEAD + r"""
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: staleTs, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) {
    probeCount++;
    var ts = probeCount >= 2 ? freshTs : staleTs;
    return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: ts, building: false })));
  }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + freshTs + '"></main>'));
};
""" + src + r"""
(async function(){
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1) process.exit(2);
  if (probeCount !== 2) process.exit(3);
  if (getCount !== 1) process.exit(4);
  if (swapCount !== 1) process.exit(5);
  if (window.brRefreshLeague._busy) process.exit(6);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(7); });
"""
    _run_node(harness)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_probe_error_settles_success_with_cached_paint_node():
    """Behavioral: when the section freshness probe itself errors, the
    auto pass settles SUCCESS with the cached paint (no document fetch,
    no failure card): the background section refresh keeps running and
    the next load is fresh. (Pre-section behaviour fell back to the
    document stale-retry loop, which only made sense when a full build
    was in flight.)"""
    src = _freshness_iife()
    harness = _AUTO_HARNESS_HEAD + r"""
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: ['scores'], cache_ts: staleTs, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { probeCount++; return Promise.resolve(response(false)); }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + freshTs + '"></main>'));
};
""" + src + r"""
(async function(){
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1) process.exit(2);
  if (probeCount !== 1) process.exit(3);
  if (getCount !== 0) process.exit(4);
  if (swapCount !== 0) process.exit(5);
  if (root.dataset.cacheTs !== String(staleTs)) process.exit(6);
  if (window.brRefreshLeague._busy) process.exit(7);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(8); });
"""
    _run_node(harness)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_uses_page_hook_tier_without_document_fetch_node():
    """Behavioral: when the page registers a brPageRefresh loader, the
    auto pass revalidates the league's sections and runs only that loader -- no
    document fetch. The hook swaps nothing, so the pass then polls the
    cheap freshness probe ONCE (the build already landed) and stamps
    the new ts onto #page-root; without that stamp the freshness pill
    would keep showing the pre-refresh age forever."""
    src = _freshness_iife()
    harness = _AUTO_HARNESS_HEAD + r"""
window.brPageRefresh = function(){ hookCount++; return Promise.resolve(); };
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: [], cache_ts: staleTs, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) {
    probeCount++;
    return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: freshTs, building: false })));
  }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + freshTs + '"></main>'));
};
""" + src + r"""
(async function(){
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1) process.exit(2);
  if (hookCount !== 1) process.exit(3);
  if (getCount !== 0) process.exit(4);
  if (probeCount !== 1) process.exit(5);
  if (root.dataset.cacheTs !== String(freshTs)) process.exit(6);
  if (window.brRefreshLeague._busy) process.exit(7);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(8); });
"""
    _run_node(harness)


# ── Hook-path freshness stamp (2026-12-13) ─────────────────────────────────
# The targeted (brPageRefresh) paths in doRefresh / autoRevalidate used
# to settle success WITHOUT any page-root swap, and #page-root's
# data-cache-ts is the freshness pill's ONLY source -- so the pill kept
# showing the pre-refresh age ("18h") forever on every hook page.

_HOOK_HARNESS_HEAD = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/standings', pathname: '/sleeper/2026/abc/standings', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, probeCount = 0, hookCount = 0;
var staleTs = Date.now() - 18 * 3600000;
var freshTs = Date.now();
var root = { dataset: { cacheTs: String(staleTs) }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var timeEl = { textContent: '' };
var chip = { querySelector: function(){ return timeEl; }, classList: { toggle: function(){} }, style: {} };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button, 'cache-freshness': chip };
var document = {
  visibilityState: 'visible',
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  addEventListener: function(){},
  createElement: function(){ return { style: {}, setAttribute: function(){}, addEventListener: function(){}, appendChild: function(){}, classList: { toggle: function(){} }, querySelector: function(){ return null; } }; },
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
window.brPageRefresh = function(){ hookCount++; return Promise.resolve(); };
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
"""


def test_hook_path_stamp_helpers_and_call_sites_pinned():
    src = _freshness_iife()
    assert "function stampFreshTs(ts)" in src
    assert "function waitForHookFreshTs(beforeTs, signal)" in src
    assert "function probeLeagueFreshness(signal, target)" in src
    # The document fetch's probe now delegates to the shared helper
    # instead of carrying a divergent copy.
    assert "return probeLeagueFreshness(signal, target);" in src
    # Bounded hook wait: 3s interval, ~30s budget, <=10 polls (fits the
    # manual 90s watchdog with room to spare).
    assert "var HOOK_PROBE_INTERVAL_MS = 3000;" in src
    assert "var HOOK_PROBE_BUDGET_MS = 30000;" in src
    assert "var HOOK_PROBE_MAX_POLLS = 10;" in src
    # Both hook paths wait + stamp; the manual one throws into the
    # document fall-through when no newer ts arrives.
    body = src[src.index("async function doRefresh()"):src.index("window.brRefreshLeague = doRefresh;")]
    assert "await waitForHookFreshTs(beforeTs" in body
    assert "stampFreshTs(hookFreshTs)" in body
    assert "targeted refresh did not advance the freshness timestamp" in body
    auto = _auto_block()
    assert "await waitForHookFreshTs(beforeTs" in auto
    assert "stampFreshTs(autoHookFreshTs)" in auto


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_manual_hook_refresh_stamps_fresh_ts_and_pill_advances_node():
    """(a) Manual hook-path refresh: the probe reports the new build,
    the run stamps #page-root and the pill label moves 18h -> now,
    with NO document fetch."""
    src = _freshness_iife()
    harness = _HOOK_HARNESS_HEAD + r"""
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve(response(true)); }
  if (url.indexOf('/api/league-freshness') === 0) {
    probeCount++;
    return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: freshTs, building: true })));
  }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + freshTs + '"></main>'));
};
""" + src + r"""
(async function(){
  window.brUpdateFreshness();
  if (timeEl.textContent !== '18h') process.exit(2);
  await window.brRefreshLeague();
  if (postCount !== 1 || hookCount !== 1) process.exit(3);
  if (probeCount !== 1) process.exit(4);
  if (getCount !== 0) process.exit(5);
  if (root.dataset.cacheTs !== String(freshTs)) process.exit(6);
  if (timeEl.textContent !== 'now') process.exit(7);
  if (window.brRefreshLeague._busy) process.exit(8);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(9); });
"""
    _run_node(harness)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_manual_hook_refresh_without_ts_movement_falls_through_node():
    """(b) Manual hook-path refresh where the probe's ts never moves
    (building:false -- no build is coming): the run must NOT settle as
    a hook success; it falls through to the document path (expire NOT
    repeated) and the fresh document is what advances the ts."""
    src = _freshness_iife()
    harness = _HOOK_HARNESS_HEAD + r"""
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve(response(true)); }
  if (url.indexOf('/api/league-freshness') === 0) {
    probeCount++;
    return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: staleTs, building: false })));
  }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + freshTs + '"></main>'));
};
""" + src + r"""
(async function(){
  await window.brRefreshLeague();
  if (postCount !== 1) process.exit(2);
  if (hookCount !== 1) process.exit(3);
  if (probeCount !== 1) process.exit(4);
  if (getCount !== 1) process.exit(5);
  if (root.dataset.cacheTs !== String(freshTs)) process.exit(6);
  if (timeEl.textContent !== 'now') process.exit(7);
  if (window.brRefreshLeague._busy) process.exit(8);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(9); });
"""
    _run_node(harness)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_hook_refresh_stamps_fresh_ts_node():
    """(c) autoRevalidate hook path stamps the ts the same way: the
    probe reports the old build on the first poll (still building) and
    the new build on the second; the pass stamps it and the sheet
    label advances, with NO document fetch."""
    src = _freshness_iife()
    harness = _AUTO_HARNESS_HEAD + r"""
window.brPageRefresh = function(){ hookCount++; return Promise.resolve(); };
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: [], cache_ts: staleTs, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) {
    probeCount++;
    var ts = probeCount >= 2 ? freshTs : staleTs;
    return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: ts, building: probeCount < 2 })));
  }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + freshTs + '"></main>'));
};
""" + src + r"""
(async function(){
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1 || hookCount !== 1) process.exit(2);
  if (probeCount !== 2) process.exit(3);
  if (getCount !== 0) process.exit(4);
  if (root.dataset.cacheTs !== String(freshTs)) process.exit(5);
  if (sheetTime.textContent !== 'Updated now') process.exit(6);
  if (window.brRefreshLeague._busy) process.exit(7);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(8); });
"""
    _run_node(harness)
