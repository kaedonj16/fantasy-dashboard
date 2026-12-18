"""Refresh pathways A-E regression tests (2026-12-10 audit follow-up).

Batch A: the section swap preserved any ANCESTOR of a skip-list mount,
so the dashboard's whole main column (hero, matchup preview, action
queue, tools, movers) could never update via the section tier, while
the tier stamped the new freshness timestamp and doRefresh reported
success. The node harness below drives the REAL brSwapChangedSections
against the real dashboard DOM shape (skip mounts and
#dash-sec-matchup sharing the .os-main-col ancestor).

Batch B: /api/league-freshness must answer cross-worker truth (shared
generation marker), and /api/refresh-league must report building
honestly from the warm kick's return value.

Batch C: a force_refresh marker survives failed builds (bounded
retries) instead of being popped after one failure.

Batch D: the service worker never caches a navigation response older
than the shell it already holds, and nav-fresh carries dataChanged.

Batch E: Weekly Hub / Waivers hooks settle on verified outcome
records and reject on failure (waivers behaviour is covered by
tests/pull_to_refresh_tier1_harness.mjs; pins for both live here).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
SW_JS = (ROOT / "static" / "sw.js").read_text(encoding="utf-8")

import app as appmod  # noqa: E402


# ── Batch A: real swap walk against the real dashboard shape ────────────────

def _swap_block() -> str:
    start = APP_JS.index("var SECTION_SKIP_IDS")
    end = APP_JS.index("// Pages that can be swapped in place", start)
    return APP_JS[start:end]


_SWAP_HARNESS = r"""
var window = globalThis;
// Stubs for the swap block's free references.
var scriptReRunnable = function () { return true; };
var reexecScripts = function () {};
function T(v) { this.nodeType = 3; this.nodeValue = v; }
function El(tag, attrs, children) {
  this.nodeType = 1; this.tagName = tag.toUpperCase();
  this._attrs = []; this._dataset = {}; this.childNodes = []; this.parentNode = null;
  var self = this;
  Object.keys(attrs || {}).forEach(function (k) { self.setAttribute(k, attrs[k]); });
  (children || []).forEach(function (c) { self.appendChild(typeof c === 'string' ? new T(c) : c); });
}
El.prototype.appendChild = function (n) { n.parentNode = this; this.childNodes.push(n); return n; };
El.prototype.setAttribute = function (name, value) {
  value = String(value);
  for (var i = 0; i < this._attrs.length; i++) if (this._attrs[i].name === name) { this._attrs[i].value = value; this._syncData(name, value); return; }
  this._attrs.push({ name: name, value: value }); this._syncData(name, value);
};
El.prototype._syncData = function (name, value) {
  if (name.indexOf('data-') !== 0) return;
  var key = name.slice(5).replace(/-([a-z])/g, function (m, c) { return c.toUpperCase(); });
  this._dataset[key] = value;
};
El.prototype.getAttribute = function (name) {
  for (var i = 0; i < this._attrs.length; i++) if (this._attrs[i].name === name) return this._attrs[i].value;
  return null;
};
El.prototype.hasAttribute = function (name) { return this.getAttribute(name) !== null; };
Object.defineProperty(El.prototype, 'id', { get: function () { return this.getAttribute('id') || ''; } });
Object.defineProperty(El.prototype, 'className', { get: function () { return this.getAttribute('class') || ''; } });
Object.defineProperty(El.prototype, 'attributes', { get: function () { return this._attrs; } });
Object.defineProperty(El.prototype, 'dataset', { get: function () { return this._dataset; } });
Object.defineProperty(El.prototype, 'textContent', { get: function () {
  var t = '';
  (function walk(n) { n.childNodes.forEach(function (c) { if (c.nodeType === 3) t += c.nodeValue; else walk(c); }); })(this);
  return t;
} });
Object.defineProperty(El.prototype, 'outerHTML', { get: function () {
  var s = '<' + this.tagName.toLowerCase();
  this._attrs.forEach(function (a) { s += ' ' + a.name + '="' + a.value + '"'; });
  s += '>';
  this.childNodes.forEach(function (c) { s += c.nodeType === 3 ? c.nodeValue : c.outerHTML; });
  return s + '</' + this.tagName.toLowerCase() + '>';
} });
function matchesSimple(el, sel) {
  sel = sel.trim();
  if (!sel) return false;
  if (sel[0] === '#') return el.id === sel.slice(1);
  if (sel[0] === '[') return el.hasAttribute(sel.slice(1, -1));
  var m = /^([a-zA-Z0-9]+)(\[(.+)\])?$/.exec(sel);
  if (!m) return false;
  if (el.tagName !== m[1].toUpperCase()) return false;
  return !m[3] || el.hasAttribute(m[3]);
}
El.prototype.querySelectorAll = function (sel) {
  var parts = sel.split(','), out = [];
  (function walk(n) { n.childNodes.forEach(function (c) {
    if (c.nodeType !== 1) return;
    if (parts.some(function (p) { return matchesSimple(c, p); })) out.push(c);
    walk(c);
  }); })(this);
  return out;
};
El.prototype.querySelector = function (sel) { var r = this.querySelectorAll(sel); return r.length ? r[0] : null; };
El.prototype.contains = function (node) {
  var n = node; while (n) { if (n === this) return true; n = n.parentNode; } return false;
};
El.prototype.replaceWith = function (node) {
  var p = this.parentNode; if (!p) return;
  var i = p.childNodes.indexOf(this); p.childNodes[i] = node; node.parentNode = p; this.parentNode = null;
};
function cloneNode(n) {
  if (n.nodeType === 3) return new T(n.nodeValue);
  var attrs = {}; n._attrs.forEach(function (a) { attrs[a.name] = a.value; });
  return new El(n.tagName.toLowerCase(), attrs, n.childNodes.map(cloneNode));
}
function findById(root, id) {
  if (root.nodeType === 1 && root.id === id) return root;
  var found = null;
  (function walk(n) { n.childNodes.forEach(function (c) {
    if (found || c.nodeType !== 1) return;
    if (c.id === id) { found = c; return; } walk(c);
  }); })(root);
  return found;
}
var liveRoot = null, freshRoot = null;
var document = {
  activeElement: null, title: '',
  getElementById: function (id) { return liveRoot ? findById(liveRoot, id) : null; },
  importNode: function (node) { return cloneNode(node); },
};
var DOMParser = function () {};
DOMParser.prototype.parseFromString = function () {
  return { getElementById: function (id) { return freshRoot ? findById(freshRoot, id) : null; }, title: 'Fresh' };
};
window.document = document;
globalThis.document = document;
globalThis.DOMParser = DOMParser;
"""

_SWAP_HARNESS_TAIL = r"""
function dashRoot(ts, matchupText, standingsText, toolsText, extra) {
  var mainKids = [
    new El('div', { id: 'os-jump-actions', 'class': 'os-jump' }, ['Jump']),
    new El('div', { id: 'sinceLastVisitCard', 'data-slv-init': '1' }, ts === '1000' ? ['SLV FILLED'] : []),
    new El('section', { id: 'dash-sec-matchup', 'class': 'os-card os-matchup-preview' }, [matchupText]),
    new El('section', { id: 'dash-sec-tools', 'class': 'os-card' }, [toolsText]),
  ];
  var kids = [
    new El('div', { 'class': 'rail-left' }, [new El('section', { id: 'dash-sec-standings', 'class': 'os-card' }, [standingsText])]),
    new El('main', { 'class': 'os-main-col' }, mainKids),
    new El('div', { 'class': 'rail-right' }, [new El('section', { id: 'dash-sec-awards', 'class': 'os-card' }, ['Awards'])]),
  ];
  if (extra) kids.push(extra);
  return new El('main', {
    id: 'page-root', 'data-cache-ts': ts, 'data-platform': 'sleeper',
    'data-season': '2026', 'data-league-id': 'abc', 'data-ad-eligible': 'false',
  }, kids);
}
function fail(code, msg) { console.error(msg); process.exit(code); }

// Scenario 1: the reported bug. Skip mounts share .os-main-col with
// #dash-sec-matchup; the fresh mount for sinceLastVisitCard is empty.
liveRoot = dashRoot('1000', 'Matchup OLD 10-20', 'Standings OLD', 'Tools OLD');
freshRoot = dashRoot('2000', 'Matchup NEW 24-17', 'Standings NEW', 'Tools NEW');
var stats = window.brSwapChangedSections('<html></html>');
if (!stats) fail(2, 'swap returned null');
if (findById(liveRoot, 'dash-sec-matchup').textContent !== 'Matchup NEW 24-17')
  fail(3, 'matchup preview did not update: ' + findById(liveRoot, 'dash-sec-matchup').textContent);
if (findById(liveRoot, 'dash-sec-standings').textContent !== 'Standings NEW') fail(4, 'standings did not update');
if (findById(liveRoot, 'dash-sec-tools').textContent !== 'Tools NEW') fail(5, 'tools did not update');
if (findById(liveRoot, 'sinceLastVisitCard').textContent !== 'SLV FILLED')
  fail(6, 'load-once mount was wiped');
if (stats.skippedChanged !== 0) fail(7, 'empty-mount preserve counted as skippedChanged: ' + JSON.stringify(stats));
if (liveRoot.dataset.cacheTs !== '2000') fail(8, 'cacheTs not stamped after a complete swap');

// Scenario 2: a skip mount whose FRESH side carries real content is a
// withheld change: no timestamp stamp, skippedChanged counts it.
liveRoot = dashRoot('1000', 'Matchup OLD', 'Standings', 'Tools',
  new El('section', { id: 'btmPanel', 'class': 'os-card' }, ['Panel OLD']));
freshRoot = dashRoot('3000', 'Matchup OLD', 'Standings', 'Tools',
  new El('section', { id: 'btmPanel', 'class': 'os-card' }, ['Panel NEW']));
var stats2 = window.brSwapChangedSections('<html></html>');
if (!stats2) fail(9, 'scenario 2 swap returned null');
if (stats2.skippedChanged !== 1) fail(10, 'withheld change not counted: ' + JSON.stringify(stats2));
if (liveRoot.dataset.cacheTs !== '1000') fail(11, 'cacheTs stamped over a withheld change');
if (findById(liveRoot, 'btmPanel').textContent !== 'Panel OLD') fail(12, 'preserved mount was swapped');
process.exit(0);
"""


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_section_swap_updates_dashboard_main_column_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    harness = _SWAP_HARNESS + _swap_block() + _SWAP_HARNESS_TAIL
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "section_swap_dashboard.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr or res.stdout


def test_section_tier_callers_fall_through_on_skipped_changed():
    # doRefresh: a skipped-changed section result is demoted to the
    # full-root / hard-reload path, never a success.
    body = APP_JS[APP_JS.index("async function doRefresh()"):APP_JS.index("window.brRefreshLeague = doRefresh;")]
    assert "if (sectionRes && sectionRes.skippedChanged) sectionRes = null;" in body
    # brSectionRefresh rejects so the pull settles on its fallback.
    assert "if (res.skippedChanged) throw new Error('section swap skipped changed regions');" in APP_JS
    # autoRevalidate tries the full-root tier on a skipped-changed result.
    auto = APP_JS[APP_JS.index("async function autoRevalidate()"):]
    auto = auto[: auto.index("window.brMaybeAutoRevalidate")]
    assert "autoSectionRes && !autoSectionRes.skippedChanged" in auto


# ── Batch B: cross-worker freshness + honest building ───────────────────────

def test_freshness_snapshot_uses_shared_generation_marker():
    """A build that landed on ANY worker (generation marker) moves the
    probe's ts past this worker's stale local entry, and a shared bust
    newer than the last completed build reads as building."""
    league_id = "LprobeX1"
    key = appmod._cache_key("sleeper", 2026, league_id)
    old_ts = time.time() - 5000
    appmod.DASHBOARD_CACHE[key] = {"ctx": {}, "ts": old_ts, "page_html": {}}
    try:
        from dashboard_services.league_singleflight import mark_success

        gen = mark_success("sleeper", 2026, league_id)
        snap = appmod._league_freshness_snapshot("sleeper", 2026, league_id)
        assert snap["generation"] == gen["generation"]
        # Cross-worker ts wins over the stale local entry.
        assert snap["ts_ms"] >= int(gen["completed_at"] * 1000) - 5
        assert snap["ts_ms"] > int(old_ts * 1000)
        # Last build is newer than any bust: not building.
        assert snap["building"] is False
        # A Refresh bust after the last build: building again, even
        # though THIS worker never saw a force_refresh marker.
        appmod._touch_league_bust("sleeper", 2026, league_id)
        snap2 = appmod._league_freshness_snapshot("sleeper", 2026, league_id)
        assert snap2["building"] is True
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


def test_warm_kick_return_values(monkeypatch):
    """Kicked / already-in-flight -> True; dropped kick -> False."""
    key = appmod._cache_key("sleeper", 2026, "LwarmRet")
    appmod._LEAGUE_WARM_INFLIGHT.add(key)
    try:
        assert appmod._warm_league_ctx_async("sleeper", "LwarmRet", 2026, revalidate=True) is True
    finally:
        appmod._LEAGUE_WARM_INFLIGHT.discard(key)
    # Aggregate heavy slots full: the kick is dropped and says so.
    monkeypatch.setattr(appmod, "_heavy_kick_acquire", lambda: None)
    assert appmod._warm_league_ctx_async("sleeper", "LwarmRet", 2026, revalidate=True) is False
    assert key not in appmod._LEAGUE_WARM_INFLIGHT


def test_probe_client_falls_back_when_no_build_in_flight():
    src = APP_JS
    assert "probe.building === false" in src
    assert "_probeDropped = true" in src
    # The auto path no longer expires at all (2026-12-18 section
    # revalidate), so the dropped-kick routing is gone from it: it
    # section-revalidates and waits on the bounded section probe,
    # settling success with the cached paint when the wait times out.
    auto = src[src.index("async function autoRevalidate()"):]
    auto = auto[: auto.index("window.brMaybeAutoRevalidate")]
    assert "expireRes" not in auto
    assert "await revalidateLeague(" in auto
    assert "waitForSectionFreshTs(beforeTs" in auto
    assert "var SECTION_PROBE_MAX_POLLS = 15;" in src
    assert "AUTO_REFRESH_WATCHDOG_MS = 150 * 1000" in src


# ── Batch C: force_refresh survives failed builds (bounded) ─────────────────

def test_force_refresh_marker_survives_failed_builds_then_drops(monkeypatch):
    league_id = "LforceRetry"
    key = appmod._cache_key("sleeper", 2026, league_id)
    stale_ctx = {
        "platform": "sleeper", "league_id": league_id, "season": 2026,
        "users": [], "rosters": [],
    }
    appmod.DASHBOARD_CACHE[key] = {
        "ctx": dict(stale_ctx), "ts": time.time() - 60,
        "page_html": {}, "force_refresh": True,
    }

    def _boom(*a, **k):
        raise RuntimeError("provider down")

    monkeypatch.setattr(appmod, "build_league_context", _boom)
    monkeypatch.setattr(appmod, "_kick_player_modal_warm", lambda: None)
    import utils.utils as _uu

    monkeypatch.setattr(_uu, "clear_league_provider_cache_for_league", lambda *a, **k: None)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    try:
        for expected_fails in (1, 2):
            out = appmod.get_league_ctx_from_cache("sleeper", league_id, 2026)
            assert out  # stale ctx served, not an exception
            entry = appmod.DASHBOARD_CACHE[key]
            assert entry.get("force_refresh") is True
            assert entry.get("force_refresh_fails") == expected_fails
        # Third consecutive failure drops the marker (bounded retry).
        appmod.get_league_ctx_from_cache("sleeper", league_id, 2026)
        entry = appmod.DASHBOARD_CACHE[key]
        assert "force_refresh" not in entry
        assert "force_refresh_fails" not in entry
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


def test_forced_builds_get_longer_semaphore_wait():
    assert "timeout=45 if _forced_build else 10" in (ROOT / "app.py").read_text(encoding="utf-8")


# ── Batch D: service-worker honesty ──────────────────────────────────────────

def test_sw_never_caches_older_navigation_response():
    assert "function pageCacheTsOf(text)" in SW_JS
    assert "skipPut" in SW_JS
    assert "pair[1] < pair[0]" in SW_JS
    # The CACHE_NAME fallback literal is untouched (auto-derived name
    # rule; the literal itself is never written in tests -- pin guard).
    import re

    assert re.search(r"const CACHE_NAME = 'br-fantasy-v\d+';", SW_JS)


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_sw_page_cache_ts_parser_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    start = SW_JS.index("function pageCacheTsOf(text)")
    end = SW_JS.index("async function responseCacheTs", start)
    harness = SW_JS[start:end] + r"""
var html = '<main id="page-root" role="main" data-cache-ts="1765000000000" data-platform="sleeper">';
if (pageCacheTsOf(html) !== 1765000000000) process.exit(2);
if (pageCacheTsOf('<main id="page-root">') !== 0) process.exit(3);
if (pageCacheTsOf('') !== 0) process.exit(4);
if (pageCacheTsOf(null) !== 0) process.exit(5);
process.exit(0);
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "sw_ts.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=10)
    assert res.returncode == 0, res.stderr or res.stdout


def test_nav_fresh_data_changed_swap_is_edit_guarded():
    assert "dataChanged: dataChanged" in SW_JS
    # Only a strictly newer build counts: a late stale-serve must
    # never swap the painted shell backward.
    assert "afterTs > beforeTs" in SW_JS
    handler = APP_JS[APP_JS.index("if (d.type !== 'nav-fresh') return;"):]
    handler = handler[: handler.index("// ── Auto-restore expired session")]
    assert "d.dataChanged === true" in handler
    assert "brDataSwapAt" in handler
    assert "brHomeFormTouched()" in handler


# ── Batch E: verified settle records ────────────────────────────────────────

def test_weekly_hub_hook_settles_on_verified_record():
    src = (ROOT / "dashboard_services/pages/weekly_hub_page.py").read_text(encoding="utf-8")
    assert "window.__hubWeekLoad = {{ seq: mySeq, ok: true, at: Date.now() }};" in src
    assert "window.__hubWeekLoad = {{ seq: mySeq, ok: false, at: Date.now() }};" in src
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "reject(new Error('weekly hub load failed'))" in hook
    assert "reject(new Error('weekly hub load timed out'))" in hook


def test_waivers_hook_settles_on_verified_record():
    src = (ROOT / "dashboard_services/pages/waivers_page.py").read_text(encoding="utf-8")
    assert "var wvCandidateLoad = {{ seq: 0, ok: false, at: 0 }};" in src
    assert "wvCandidateLoad = {{ seq: requestSeq, ok: true, at: Date.now() }};" in src
    assert "wvCandidateLoad = {{ seq: requestSeq, ok: false, at: Date.now() }};" in src
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "reject(new Error('waiver candidates load failed'))" in hook
