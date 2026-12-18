"""Refresh modal + targeted refresh contracts.

The Refresh Data popup: a centered modal card (site styles) shown at the
START of a user-initiated refresh, with a brief success state and a
failure state that stays up with Try again / Dismiss instead of
vanishing silently.

Targeted refresh: pages that already register a verified in-place load
as window.brPageRefresh (Standings, Waivers, Weekly Hub, Rankings,
ScoreZone) are refreshed through that load after the league expire,
instead of fetching the whole page document / hard-reloading. Pages
without a hook keep the global document path. Pull-to-refresh runs
through doRefresh itself, and the auto-revalidate pass shows the
modal too whenever it actually runs on a stale snapshot.

Second pass (everywhere applicable): every page was audited the same
way. Pages with a real loader register it as brPageRefresh (Schedule,
Advanced Metrics, NFL Teams, Breakouts, Prospects, Top Movers, Trade
Intel, Trade Database, Draft Database, Cheat Sheet, Draft History,
History, Autopilot, Trade Calculator/Hub, Compare, Home). Weekly Hub's
hook also refills its Scout/Lineup tabs. Server-rendered pages without
a loader (Dashboard, Teams, Activity, League Health, Scout, Recap,
Awards, Graphs, Draft Recap, offseason dashboard) take the targeted
section tier: brSwapChangedSections swaps only the sections whose
markup changed from the fresh document. Pages whose content is live
user/draft state (Draft Room, Keeper Assistant) stay excluded with
named reasons in the code.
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
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _freshness_iife() -> str:
    start = APP_JS.index("// ── Discord + data-freshness")
    end = APP_JS.index("window.addEventListener('beforeunload'", start)
    return APP_JS[start:end]


def _do_refresh() -> str:
    start = APP_JS.index("async function doRefresh()")
    end = APP_JS.index("window.brRefreshLeague = doRefresh;", start)
    return APP_JS[start:end]


# ── Modal markup / states ────────────────────────────────────────────────────
def test_refresh_modal_card_markup_and_states():
    src = _freshness_iife()
    assert "br-refresh-modal-overlay" in src
    assert "br-refresh-modal-card" in src
    assert "Refreshing data..." in src
    assert "You're up to date" in src
    assert "Couldn't refresh" in src
    assert "br-refresh-modal-retry" in src
    assert "br-refresh-modal-dismiss" in src
    # No em dashes in the modal's UI copy.
    modal = src[src.index("function setRefreshModalState"):src.index("function ackBypassCache")]
    assert "—" not in modal


def test_refresh_modal_settles_visibly_in_do_refresh():
    body = _do_refresh()
    assert "outcome = 'success'" in body
    assert "outcome = 'fail'" in body
    assert "showRefreshSuccess(false)" in body
    assert "showRefreshFailure(failRateLimit)" in body


def test_refresh_modal_shared_surface_for_pull_to_refresh():
    src = _freshness_iife()
    assert "window.brRefreshModal = {" in src
    # Pull-to-refresh runs through doRefresh itself (which owns the
    # modal); the shared surface remains for the PTR controller's
    # fallback direct-hook path, which shows the modal at the start of
    # a pull and settles it with the hook's promise.
    ptr = APP_JS[APP_JS.index("/* br-ptr:start */"):APP_JS.index("/* br-ptr:end */")]
    assert "window.brRefreshModal.show()" in ptr
    assert "window.brRefreshModal.succeed()" in ptr
    assert "window.brRefreshModal.fail(" in ptr


def test_ptr_delegates_to_do_refresh_single_pipeline():
    ptr = APP_JS[APP_JS.index("/* br-ptr:start */"):APP_JS.index("/* br-ptr:end */")]
    trig = ptr[ptr.index("function triggerRefresh()"):ptr.index("window.brPtrSettle")]
    # The pull hands off to doRefresh (window.brRefreshLeague): the one
    # pipeline that expires the league first, arms the watchdog and the
    # modal escape, and settles the modal exactly once.
    assert "typeof window.brRefreshLeague === 'function'" in trig
    assert "rp = window.brRefreshLeague();" in trig
    # On that path the controller never owns the modal and arms no 15s
    # hide timer: its only timer is the 120s chip-only safety net.
    pipeline = trig[:trig.index("// Fallback")]
    assert "modalOwned = false;" in pipeline
    assert "CHIP_SAFETY_MS" in pipeline
    assert "setTimeout(finishRefresh, MAX_WAIT_MS)" not in pipeline
    assert "window.brRefreshModal" not in pipeline
    # The direct-hook invocation survives only in the fallback, below
    # the pipeline branch's return.
    assert trig.index("window.brRefreshLeague();") < trig.index("ptrHook()()")
    assert "var CHIP_SAFETY_MS = 120000;" in ptr


def test_refresh_modal_css_uses_site_tokens():
    assert ".br-refresh-modal-overlay {" in CSS
    assert "rgba(10, 25, 42, 0.56)" in CSS
    assert ".br-refresh-modal-card {" in CSS
    assert "border-radius: 16px" in CSS
    card = CSS[CSS.index(".br-refresh-modal-spinner {"):CSS.index(".br-refresh-modal-actions {")]
    assert "var(--spinner)" in card


def test_auto_revalidate_shows_and_settles_the_modal():
    src = _freshness_iife()
    auto = src[src.index("async function autoRevalidate()"):src.index("window.brMaybeAutoRevalidate")]
    # A pass that actually runs (stale snapshot) shows the modal at its
    # start, without the loading escape (its Cancel would abort a run
    # the user did not start), through the overlay directly rather than
    # the brRefreshModal surface.
    assert "showRefreshOverlay(true, { skipEscape: true, animateIn: true })" in auto
    assert "brRefreshModal" not in auto
    # The show happens before the revalidate/fetch work begins.
    assert auto.index("showRefreshOverlay(true") < auto.index("await revalidateLeague")
    # And EVERY run settles the modal it showed (success card, failure
    # card, or a plain hide for a navigated-away run), not only runs a
    # user press landed on; the _tapFeedback label restoration stays.
    assert "settleTapRefreshModal(tapOutcome)" in auto
    assert "doRefresh._tapFeedback" in auto


# ── Entrance animation (on-open auto-revalidate show only) ──────────────────
def test_only_the_auto_revalidate_show_opts_into_the_entrance():
    src = _freshness_iife()
    auto = src[src.index("async function autoRevalidate()"):src.index("window.brMaybeAutoRevalidate")]
    assert "animateIn: true" in auto
    # The Refresh Data button's own show (and its busy-press upgrade of a
    # background run) stays instant: no animateIn anywhere in doRefresh.
    assert "animateIn" not in _do_refresh()
    # The pull-to-refresh shared surface stays instant too.
    assert "show: function () { showRefreshOverlay(true, { skipEscape: true }); }" in src


def test_show_refresh_overlay_honors_animate_in_and_cleans_up_on_hide():
    src = _freshness_iife()
    show = src[src.index("function showRefreshOverlay"):src.index("function ackBypassCache")]
    assert "opts.animateIn" in show
    assert "br-refresh-entering" in show
    # Reduced motion suppresses the entrance entirely (instant show).
    assert "refreshModalReducedMotion()" in show
    assert "'(prefers-reduced-motion: reduce)'" in src
    # The hide funnel removes the class and its animationend listener,
    # so no show can inherit a stuck entrance.
    hide = show[:show.index("if (!el) {")]
    assert "classList.remove('br-refresh-entering')" in hide
    assert "removeEventListener('animationend'" in hide


def test_refresh_modal_entrance_animation_css():
    assert ".br-refresh-modal-overlay.br-refresh-entering {" in CSS
    assert "@keyframes br-refresh-overlay-in" in CSS
    assert "@keyframes br-refresh-card-in" in CSS
    enter = CSS[CSS.index(".br-refresh-modal-overlay.br-refresh-entering {"):CSS.index(".br-refresh-modal-spinner {")]
    # Subtle and short: a fade plus a slight rise/scale, ease-out.
    assert "280ms ease-out" in enter
    assert "scale(0.97)" in enter
    assert "translateY(6px)" in enter
    # Reduced motion kills the animation in CSS as well as in JS.
    assert "@media (prefers-reduced-motion: reduce)" in enter
    assert "animation: none" in enter


def _enter_animation_harness() -> str:
    src = _freshness_iife()
    return r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var staleTs = String(Date.now() - 20 * 60000);
var root = { dataset: { cacheTs: staleTs, season: '2026' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
function makeClassList(){
  var set = {};
  return {
    add: function(c){ set[c] = true; },
    remove: function(c){ delete set[c]; },
    contains: function(c){ return !!set[c]; },
    toggle: function(){}
  };
}
function makeEl(){
  var listeners = {};
  var el = {
    id: '', className: '', style: {}, dataset: {}, children: {},
    classList: makeClassList(),
    setAttribute: function(k, v){ this['_attr_' + k] = v; },
    getAttribute: function(k){ return this['_attr_' + k] || null; },
    addEventListener: function(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    removeEventListener: function(type, fn){ var l = listeners[type] || []; var i = l.indexOf(fn); if (i >= 0) l.splice(i, 1); },
    fire: function(type, ev){ (listeners[type] || []).slice().forEach(function(fn){ fn(ev || {}); }); },
    querySelector: function(){ return null; }
  };
  return el;
}
var overlayEl = makeEl();
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button, 'brRefreshOverlay': overlayEl };
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(){
  return { getElementById: function(){ return { dataset: { cacheTs: String(Date.now()) } }; } };
};
var document = {
  visibilityState: 'visible',
  documentElement: makeEl(),
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  addEventListener: function(){},
  createElement: function(){ return makeEl(); },
  body: { appendChild: function(el){ elements[el.id] = el; } }
};
var reduced = false;
window.matchMedia = function(q){
  return { matches: q.indexOf('prefers-reduced-motion') !== -1 ? reduced : false,
           addEventListener: function(){}, addListener: function(){} };
};
var setInterval = function(){ return 0; };
var realSetTimeout = globalThis.setTimeout;
var expireMode = 'ok';
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') {
    if (expireMode === 'fail') return Promise.reject(new Error('network'));
    return Promise.resolve({ ok: true, status: 200, json: function(){ return Promise.resolve({ ok: true, due: [], cache_ts: Date.now(), sections: {}, has_ctx: true }); } });
  }
  if (url.indexOf('/api/league-freshness') === 0) {
    // The hook path stamps the freshness ts from the probe; report the
    // build the expire kicked as already landed.
    return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve(JSON.stringify({ ok: true, cache_ts: Date.now(), building: false })); } });
  }
  return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve('<html>fresh</html>'); } });
};
window.brSwapPageRoot = function(){ return false; };
window.brPageRefresh = function(){ return Promise.resolve(); };
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  var overlay = elements['brRefreshOverlay'];
  // Phase 1: an on-open auto-revalidate shows the modal WITH the
  // entrance class, synchronously, before its work settles.
  var p = window.brMaybeAutoRevalidate();
  if (!overlay || overlay.style.display !== 'flex') process.exit(2);
  if (!overlay.classList.contains('br-refresh-entering')) process.exit(3);
  if (overlay.getAttribute('data-state') !== 'refreshing') process.exit(4);
  await p;
  // The run settles mid-entrance into the success state without
  // re-triggering or dropping the entrance early.
  if (overlay.getAttribute('data-state') !== 'success') process.exit(5);
  if (!overlay.classList.contains('br-refresh-entering')) process.exit(6);
  // The entrance ending removes its own class...
  overlay.fire('animationend', { animationName: 'br-refresh-overlay-in' });
  if (overlay.classList.contains('br-refresh-entering')) process.exit(7);
  // ...and the success card still auto-dismisses through the hide funnel.
  await wait(1100);
  if (overlay.style.display !== 'none') process.exit(8);
  // Phase 2: the Refresh Data button's show stays instant.
  await window.brRefreshLeague();
  if (overlay.style.display !== 'flex') process.exit(9);
  if (overlay.classList.contains('br-refresh-entering')) process.exit(10);
  await wait(1100);
  if (overlay.style.display !== 'none') process.exit(11);
  // Phase 3: a failing on-open run lands the failure card while the
  // entrance is still on it; hiding removes the class. (Phase 2's
  // refresh stamped a fresh ts, so re-stale the snapshot first --
  // a fresh snapshot is correctly not auto-revalidate eligible.)
  expireMode = 'fail';
  root.dataset.cacheTs = String(Date.now() - 20 * 60000);
  await window.brMaybeAutoRevalidate();
  if (overlay.getAttribute('data-state') !== 'failure') process.exit(12);
  if (overlay.style.display !== 'flex') process.exit(13);
  if (!overlay.classList.contains('br-refresh-entering')) process.exit(14);
  window.brRefreshModal.hide();
  if (overlay.style.display !== 'none') process.exit(15);
  if (overlay.classList.contains('br-refresh-entering')) process.exit(16);
  // Phase 4: reduced motion gets the instant show, no entrance class.
  expireMode = 'ok';
  reduced = true;
  root.dataset.cacheTs = String(Date.now() - 20 * 60000);
  var p2 = window.brMaybeAutoRevalidate();
  if (overlay.style.display !== 'flex') process.exit(17);
  if (overlay.classList.contains('br-refresh-entering')) process.exit(18);
  await p2;
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(19); });
"""


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_on_open_show_animates_in_and_settles_cleanly_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_enter_animation.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_enter_animation_harness())
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Targeted refresh ─────────────────────────────────────────────────────────
def test_do_refresh_prefers_the_pages_own_targeted_load():
    body = _do_refresh()
    # Portfolio's handler keeps first precedence.
    assert body.index("brRefreshCurrentPage") < body.index("window.brPageRefresh")
    # The targeted path expires the league, then runs only the page hook,
    # and only falls back to the full document fetch when it fails.
    assert body.index("window.brPageRefresh") < body.index("fetchFreshDocument")
    assert "await pageHook();" in body
    assert "leagueExpired" in body


# ── Everywhere applicable: section tier ─────────────────────────────────────
def test_section_swap_exists_with_exclusions_and_skip_list():
    assert "window.brSwapChangedSections = function (html)" in APP_JS
    assert "window.brSectionSwapBlockedRoot = sectionSwapBlockedRoot" in APP_JS
    blocked = APP_JS[APP_JS.index("function sectionSwapBlockedRoot"):APP_JS.index("window.brSectionSwapBlockedRoot")]
    # Loader-owned live surfaces and the Draft Room never section-swap:
    # their server shell would wipe painted data back to skeletons.
    for marker in ("#drSideTabs", "#rz-root", "#breakoutsContainer", "#amCmdBar", "#tdbList"):
        assert marker in blocked
    # Recap bodies still carrying async fill slots are excluded too.
    assert "data-recap-activity-slot" in blocked
    skip = APP_JS[APP_JS.index("var SECTION_SKIP_IDS"):APP_JS.index("function sectionSwapBlockedRoot")]
    # Load-once JS mounts inside swappable pages are preserved, not wiped.
    for mount in ("sinceLastVisitCard", "os-jump-actions", "btmPanel", "sosPanel",
                  "nflNewsCard", "historyAwardsContent", "historyChartContent"):
        assert mount in skip


def test_do_refresh_prefers_section_tier_over_full_root_swap():
    body = _do_refresh()
    assert body.index("brSwapChangedSections(fresh.html)") < body.index("canSwapInPlace() && window.brSwapPageRoot(fresh.html)")
    assert "sectionRes" in body


def test_section_refresh_surface_and_home_hook():
    src = _freshness_iife()
    assert "window.brSectionRefreshEligible = sectionRefreshEligible" in src
    assert "window.brSectionRefresh = async function ()" in src
    # Home registers its own loaders (league list + ticker) as the hook.
    home = src[src.index("if (location.pathname === '/') {"):]
    assert "window.brPageRefresh = function ()" in home
    assert "refreshHomeLeagues({ force: true })" in home
    assert "populateHomeTicker" in home


def test_ptr_falls_back_to_section_refresh():
    ptr = APP_JS[APP_JS.index("/* br-ptr:start */"):APP_JS.index("/* br-ptr:end */")]
    assert "function ptrHook()" in ptr
    assert "window.brSectionRefreshEligible()" in ptr
    # The section refresh is the gesture's eligibility fallback (and the
    # direct-hook fallback's target); on the normal path doRefresh's
    # ladder runs it after the league expire.
    assert "ptrHook()()" in ptr


# ── Everywhere applicable: per-page loader registrations ────────────────────
def test_schedule_rankings_registers_its_render_loader():
    src = _read("dashboard_services/pages/schedule_page.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "mainCache = {};" in hook
    assert "render();" in hook


def test_advanced_metrics_registers_forced_fetch_data():
    src = _read("dashboard_services/pages/advanced_metrics_page.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    # The board-signature guard must be cleared or the "refresh" is a no-op.
    assert "state._boardSig = null;" in hook
    assert "fetchData();" in hook
    assert "_loadMovers();" in hook


def test_nfl_teams_registers_load_rankings():
    src = _read("dashboard_services/pages/nfl_teams_page.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "DATA = null;" in hook
    assert "loadRankings();" in hook


def test_breakouts_registers_current_week_loader():
    hook = APP_PY[APP_PY.index("window.brPageRefresh = function()"):]
    assert "loadBreakouts(sel ? sel.value : currentWeek)" in hook


def test_prospects_registers_class_reload():
    # The rk* JS ships as the externalized bundle now (Batch 1 shell
    # diet); the refresh hook lives there, not in the page builder.
    src = (_read("dashboard_services/pages/rookies_page.py")
           + "\n" + _read("static/prospects.js"))
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "rkSetClass(rkViewSel)" in hook


def test_top_movers_registers_its_swap_without_navigation():
    src = _read("dashboard_services/pages/dynasty_pages.py")
    assert "return swap(window.location.href, false, { noNav: true });" in src
    assert "function swap(url, push, opts)" in src


def test_trade_intel_registers_current_page_loader():
    src = _read("dashboard_services/pages/trade_intel_page.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "loadTIPage(currentPage)" in hook


def test_trade_database_registers_current_page_loader():
    src = _read("routes/trade_bp.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "loadTDBPage(currentPage)" in hook


def test_draft_database_registers_current_view_loader():
    src = _read("routes/draft_db_bp.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "loadAdp()" in hook
    assert "openBoard(boardDraftId)" in hook
    assert "loadPage(currentPage)" in hook


def test_cheat_sheet_registers_load_players():
    src = _read("static/cheat_sheet.js")
    hook = src[src.index("window.brPageRefresh = function ()"):]
    # The page refresh is the one explicit-refresh caller: it passes
    # forceFresh so the pool reload goes no-store (bandwidth PR A).
    assert "var req = loadPlayers(true);" in hook
    assert "if (loadError) throw new Error(loadError);" in hook


def test_draft_history_registers_load_list():
    src = _read("dashboard_services/pages/draft_room_page.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "loadList()" in hook


def test_history_registers_sections_loader():
    hook = APP_JS[APP_JS.index("window.brPageRefresh = () => loadHistorySections()") - 200:]
    assert "histSectionsFailed" in APP_JS
    assert "loadHistorySections" in hook


def test_autopilot_registers_soft_refresh():
    src = _read("dashboard_services/pages/autopilot_page.py")
    hook = src[src.index("window.brPageRefresh = function()"):]
    assert "softRefresh(function(ok)" in hook


def test_trade_pages_register_pool_revalidation():
    hook = APP_JS[APP_JS.index("window.brPageRefresh = function () {\n    var startedAt = Date.now();"):]
    assert "brGetLeaguePlayersData(_lpFeedKey" in hook
    assert "recomputeTrade()" in hook


def test_compare_registers_chosen_refetch():
    idx = APP_JS.index("window.brPageRefresh = function () {\n    if (!chosen[1] || !chosen[2] || !resultEl)")
    hook = APP_JS[idx:idx + 400]
    assert "_maybeCompare();" in hook


def test_weekly_hub_hook_refills_scout_and_lineup_tabs():
    src = _read("dashboard_services/pages/weekly_hub_page.py")
    assert "window.__hubRefillLazyTabs" in src
    assert "fillTab(t, true)" in src
    assert "window.__hubRefillBakedTabs" in src
    assert "__hubRefillLazyTabs()" in src


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_section_tier_swaps_sections_not_whole_root_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){ this.reloaded = true; } };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, docFetches = 0;
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(){
  return { getElementById: function(){ return { dataset: { cacheTs: '2000' } }; } };
};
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
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve({ ok: true, status: 200 }); }
  docFetches++;
  return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve('<html>fresh</html>'); } });
};
var sectionCalls = 0, rootSwapCalls = 0;
window.brSwapChangedSections = function(html){
  sectionCalls++;
  root.dataset.cacheTs = '2000';
  return { swapped: 3, skipped: 1 };
};
window.brSwapPageRoot = function(){ rootSwapCalls++; return true; };
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  await window.brRefreshLeague();
  // League expired once, ONE document fetched, sections swapped, and
  // the whole-root swap (and any hard reload) never ran.
  if (postCount !== 1 || docFetches !== 1) process.exit(2);
  if (sectionCalls !== 1 || rootSwapCalls !== 0) process.exit(3);
  if (location.reloaded) process.exit(4);
  if (window.brRefreshLeague._busy) process.exit(5);
  var overlay = elements['brRefreshOverlay'];
  if (!overlay || overlay.style.display !== 'flex') process.exit(6);
  await wait(1100);
  if (overlay.style.display !== 'none') process.exit(7);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(8); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_section_tier.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_targeted_refresh_skips_document_fetch_and_modal_succeeds_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/standings', pathname: '/sleeper/2026/abc/standings', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0, probeCount = 0;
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
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve({ ok: true, status: 200 }); }
  if (url.indexOf('/api/league-freshness') === 0) {
    probeCount++;
    return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve(JSON.stringify({ ok: true, cache_ts: 2000, building: false })); } });
  }
  getCount++;
  return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve(''); } });
};
var hookCalls = 0;
window.brPageRefresh = function(){ hookCalls++; return Promise.resolve(); };
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  await window.brRefreshLeague();
  // League expired once, the page hook ran, and NO document was fetched.
  if (postCount !== 1 || hookCalls !== 1 || getCount !== 0) process.exit(2);
  // The hook swaps nothing, so the run polls the freshness probe and
  // stamps the new build ts onto #page-root -- the pill's only source.
  if (probeCount !== 1 || root.dataset.cacheTs !== '2000') process.exit(7);
  if (window.brRefreshLeague._busy) process.exit(3);
  var overlay = elements['brRefreshOverlay'];
  if (!overlay || overlay.style.display !== 'flex') process.exit(4);
  // The success card auto-dismisses.
  await wait(1100);
  if (overlay.style.display !== 'none') process.exit(5);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(6); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_targeted.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_failed_refresh_keeps_the_modal_up_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/standings', pathname: '/sleeper/2026/abc/standings', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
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
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') return Promise.resolve({ ok: true, status: 200 });
  return Promise.reject(new Error('network'));
};
// The targeted hook fails too, so the run falls back and fails globally.
window.brPageRefresh = function(){ return Promise.reject(new Error('hook failed')); };
""" + src + r"""
(async function(){
  await window.brRefreshLeague();
  if (window.brRefreshLeague._busy) process.exit(2);
  if (button.disabled) process.exit(3);
  var overlay = elements['brRefreshOverlay'];
  // Failure state: the modal stays up (Try again / Dismiss) instead of
  // vanishing silently.
  if (!overlay || overlay.style.display !== 'flex') process.exit(4);
  if (sheetTime.textContent.indexOf('Failed') !== 0) process.exit(5);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(6); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_modal_fail.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Status bar chrome while the modal is open ────────────────────────────────
def test_refresh_modal_owns_status_bar_chrome_while_open():
    src = _freshness_iife()
    # Scrim navy: the solid rgb of the overlay's rgba(10, 25, 42, 0.56).
    assert "REFRESH_MODAL_CHROME_COLOR = '#0a192a'" in src
    assert "function applyRefreshModalChrome()" in src
    assert "function restoreRefreshModalChrome()" in src
    assert "window.__brRefreshChrome" in src
    show = src[src.index("function showRefreshOverlay"):src.index("function ackBypassCache")]
    # Shown: chrome applied. Hidden (the funnel for success auto-dismiss,
    # Dismiss, cancel and hide()): chrome restored.
    assert "applyRefreshModalChrome();" in show
    assert "restoreRefreshModalChrome();" in show
    # The failure state keeps the modal up, so it re-applies the chrome.
    fail = src[src.index("function showRefreshFailure"):src.index("function showRefreshOverlay")]
    assert "applyRefreshModalChrome();" in fail


def test_sync_theme_color_defers_to_refresh_modal_chrome():
    start = APP_JS.index("function syncThemeColor()")
    sync = APP_JS[start:APP_JS.index("\n  syncThemeColor();", start)]
    # A theme toggle while the modal is open updates the saved restore
    # values instead of repainting the status strip mid-modal.
    assert "window.__brRefreshChrome" in sync
    assert "__brRefreshChrome.theme = themeColor" in sync
    assert "__brRefreshChrome.status = statusStyle" in sync


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_refresh_modal_status_bar_chrome_show_and_restore_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
function meta(content){ return { _c: content, getAttribute: function(){ return this._c; }, setAttribute: function(n, v){ this._c = v; } }; }
var themeMeta = meta('#f8fafc');
var statusMeta = meta('default');
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button,
  'br-theme-color': themeMeta, 'br-status-bar-style': statusMeta };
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
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  var M = window.brRefreshModal;
  // Show: the OS chrome switches to the scrim navy with light icons.
  M.show();
  if (themeMeta._c !== '#0a192a' || statusMeta._c !== 'black') process.exit(2);
  // A repeat show must not overwrite the saved originals with the scrim.
  M.show();
  M.hide();
  if (themeMeta._c !== '#f8fafc' || statusMeta._c !== 'default') process.exit(3);
  // Theme toggle mid-modal: syncThemeColor writes the new theme into
  // the saved slot, and dismiss restores the NEW theme, not the old.
  M.show();
  window.__brRefreshChrome.theme = '#020617';
  window.__brRefreshChrome.status = 'black';
  M.hide();
  if (themeMeta._c !== '#020617' || statusMeta._c !== 'black') process.exit(4);
  themeMeta._c = '#f8fafc'; statusMeta._c = 'default';
  // Failure keeps the modal (and its chrome) up until Dismiss/hide.
  M.show();
  M.fail(function(){});
  if (themeMeta._c !== '#0a192a' || statusMeta._c !== 'black') process.exit(5);
  M.hide();
  if (themeMeta._c !== '#f8fafc' || statusMeta._c !== 'default') process.exit(6);
  // Success auto-dismiss restores the chrome too.
  M.show();
  M.succeed();
  if (themeMeta._c !== '#0a192a') process.exit(7);
  await wait(1100);
  if (themeMeta._c !== '#f8fafc' || statusMeta._c !== 'default') process.exit(8);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(9); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_modal_chrome.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Refresh Data button audit (third pass) ──────────────────────────────────
# Every control that is or functions as Refresh Data was traced: the
# More-sheet row, the desktop freshness chip, the settings-menu action,
# the legacy #refreshBtn, the Portfolio page handler and its per-card
# Retry buttons, and ScoreZone's timer refresh button. Each press must
# show the loading modal as its first visible effect, including a press
# that lands while a background auto-revalidate is already running.

def test_busy_press_during_silent_run_shows_the_modal():
    body = _do_refresh()
    busy = body[body.index("if (doRefresh._busy)"):body.index("if (doRefresh._controller)")]
    # The busy branch must open the modal for the in-flight silent run,
    # not just tweak the label.
    assert "showRefreshOverlay(true, { skipEscape: true })" in busy
    assert "doRefresh._tapFeedback = true" in busy
    src = _freshness_iife()
    helper = src[src.index("function settleTapRefreshModal"):src.index("function ackBypassCache")]
    assert "showRefreshSuccess(false)" in helper
    assert "showRefreshFailure(false" in helper


def test_portfolio_per_card_retry_shows_and_settles_the_modal():
    start = APP_JS.index("[data-summary-retry],[data-matchup-retry]")
    handler = APP_JS[start:start + 2200]
    assert "window.brRefreshModal.show()" in handler
    assert "window.brRefreshModal.succeed()" in handler
    assert "window.brRefreshModal.fail(runCardRefresh)" in handler
    # The settle comes from schedule()'s terminal tracker argument.
    assert "schedule(owner, card, 0, true, settleCardModal)" in handler


def test_scorezone_timer_button_shows_and_settles_the_modal():
    sz = _read("static/scorezone.js")
    start = sz.index("e.target.id === 'rz-timer'")
    handler = sz[start:start + 2600]
    assert "window.brRefreshModal.show()" in handler
    assert "_manualRefresh()" in handler
    assert "window.brRefreshModal.succeed()" in handler
    assert "window.brRefreshModal.fail(runManual)" in handler
    # The background resume path still calls _manualRefresh directly
    # (no modal): only the click handler wraps it.
    assert "_resumeIfStale" in sz


def test_legacy_refresh_btn_never_fails_silently():
    start = APP_JS.index('bindOnce(refreshBtn, "refreshBtnClick"')
    handler = APP_JS[start:start + 900]
    assert "window.brRefreshModal.fail()" in handler
    assert "window.brRefreshLeague()" in handler


def _busy_press_harness(fail: bool) -> str:
    src = _freshness_iife()
    settle = (
        "rejectExpire(new Error('revalidate failed'));"
        if fail else
        "resolveExpire({ ok: true, status: 200, json: function(){ return Promise.resolve({ ok: true, due: [], cache_ts: 1000, sections: {}, has_ctx: true }); } });"
    )
    after = (
        # Failure: the failure card stays up after the silent run ends.
        """
  await autoP;
  if (!overlay || overlay.style.display !== 'flex') process.exit(6);
  process.exit(0);
"""
        if fail else
        # Success: brief success card, then auto-dismiss.
        """
  await autoP;
  if (!overlay || overlay.style.display !== 'flex') process.exit(6);
  await wait(1100);
  if (overlay.style.display !== 'none') process.exit(7);
  process.exit(0);
"""
    )
    return r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0;
var resolveExpire = null, rejectExpire = null;
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(){
  return { getElementById: function(){ return { dataset: { cacheTs: '2000' } }; } };
};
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
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') {
    postCount++;
    return new Promise(function(res, rej){ resolveExpire = res; rejectExpire = rej; });
  }
  return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve('<html>fresh</html>'); } });
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  // Start the auto-revalidate (stale snapshot): a pass that actually
  // runs shows the modal on its own, from the start.
  var autoP = window.brMaybeAutoRevalidate();
  if (!window.brRefreshLeague._busy) process.exit(2);
  var shownByRun = elements['brRefreshOverlay'];
  if (!shownByRun || shownByRun.style.display !== 'flex') process.exit(3);
  // Simulate the Refresh Data press: every Refresh Data control (More
  // sheet row, freshness chip, settings action, #refreshBtn) invokes
  // exactly this function. The modal stays visible, and no second run
  // may start.
  window.brRefreshLeague();
  var overlay = elements['brRefreshOverlay'];
  if (!overlay || overlay.style.display !== 'flex') process.exit(4);
  if (postCount !== 1) process.exit(5);
  """ + settle + after + r"""
})().catch(function(e){ console.error(e); process.exit(8); });
"""


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_busy_press_shows_modal_and_success_settles_it_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_busy_press.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_busy_press_harness(fail=False))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_busy_press_shows_modal_and_failure_keeps_it_up_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_busy_press_fail.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_busy_press_harness(fail=True))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Scroll lock while the modal is up ───────────────────────────────────────
# The page behind the refresh modal must not scroll in any modal state.
# The modal does not grow its own lock: its overlay (#brRefreshOverlay,
# display flex/none) joins the central br-scroll-lock overlay family
# (PR #3285), whose MutationObserver watches style flips and whose
# refcount composes with every other overlay's lock.

def test_refresh_modal_overlay_is_in_the_central_scroll_lock_family():
    lock = APP_JS[APP_JS.index("/* br-scroll-lock:start */"):APP_JS.index("/* br-scroll-lock:end */")]
    assert "'#brRefreshOverlay'" in lock
    # The modal shows/hides purely by inline display, which is one of
    # the attribute flips the central observer watches.
    assert "attributeFilter: ['class', 'style', 'hidden']" in lock
    assert "MutationObserver" in lock
    # The CSS half: the overlay shell stops scroll chaining at its edge.
    assert ".br-refresh-modal-overlay" in CSS


def _scroll_lock_harness() -> str:
    lock_src = APP_JS[APP_JS.index("/* br-scroll-lock:start */"):APP_JS.index("/* br-scroll-lock:end */")]
    src = _freshness_iife()
    return r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
window.addEventListener = function(){};
window.scrollY = 120;
window.pageYOffset = 120;
var scrollToCalls = [];
window.scrollTo = function(x, y){ scrollToCalls.push([x, y]); };
window.requestAnimationFrame = function(fn){ fn(); return 1; };
var moCallback = null;
var MutationObserver = function(cb){ moCallback = cb; };
MutationObserver.prototype.observe = function(){};
MutationObserver.prototype.disconnect = function(){};
window.MutationObserver = MutationObserver;
var htmlClasses = {};
var documentElement = {
  scrollTop: 0,
  classList: {
    add: function(c){ htmlClasses[c] = true; },
    remove: function(c){ delete htmlClasses[c]; },
    contains: function(c){ return !!htmlClasses[c]; }
  }
};
function makeEl(){
  return {
    style: {}, id: '', className: '', innerHTML: '', textContent: '',
    setAttribute: function(){}, removeAttribute: function(){},
    addEventListener: function(){},
    appendChild: function(){},
    querySelector: function(){ return { style: {}, textContent: '', addEventListener: function(){} }; },
    querySelectorAll: function(){ return []; },
    getClientRects: function(){ return this.style.display === 'none' ? [] : [{ width: 100, height: 100 }]; }
  };
}
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var body = makeEl();
body.scrollTop = 0; body.scrollHeight = 2000; body.clientHeight = 800;
body.appendChild = function(el){ elements[el.id] = el; };
var document = {
  visibilityState: 'visible',
  documentElement: documentElement,
  body: body,
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  querySelectorAll: function(){
    var ov = elements['brRefreshOverlay'];
    return ov ? [ov] : [];
  },
  addEventListener: function(){},
  createElement: function(){ return makeEl(); }
};
window.getComputedStyle = function(el){
  if (el === body) return { overflowY: '', overflowX: '' };
  return { display: (el.style && el.style.display) || '', visibility: 'visible', overflowY: '', overflowX: '' };
};
window.matchMedia = function(){ return { matches: true }; };
var setInterval = function(){ return 0; };
var realSetTimeout = globalThis.setTimeout;
function fireMutation(){ if (moCallback) moCallback(); }
""" + lock_src + "\n" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  var lock = window.brScrollLock;
  if (!lock) process.exit(2);
  if (lock.isLocked()) process.exit(3);
  // Show the modal (refreshing state): the lock must engage, pin the
  // body at the current offset and mark <html> locked.
  window.brRefreshModal.show();
  var overlay = elements['brRefreshOverlay'];
  if (!overlay || overlay.style.display !== 'flex') process.exit(4);
  fireMutation();
  if (!lock.isLocked()) process.exit(5);
  if (body.style.position !== 'fixed' || body.style.top !== '-120px') process.exit(6);
  if (!documentElement.classList.contains('br-scroll-locked')) process.exit(7);
  // Refcount composition: another overlay's manual lock must survive
  // the modal dismissing underneath it.
  lock.acquire();
  window.brRefreshModal.hide();
  fireMutation();
  if (!lock.isLocked()) process.exit(8);
  if (body.style.position !== 'fixed') process.exit(9);
  // Releasing that lock restores scroll exactly, exactly once.
  lock.release();
  if (lock.isLocked()) process.exit(10);
  if (body.style.position !== '' || body.style.top !== '') process.exit(11);
  if (!scrollToCalls.some(function(c){ return c[0] === 0 && c[1] === 120; })) process.exit(12);
  // Failure state: the modal stays up, so the lock stays on; Dismiss
  // (hide) releases it.
  window.brRefreshModal.fail();
  if (overlay.style.display !== 'flex') process.exit(13);
  fireMutation();
  if (!lock.isLocked()) process.exit(14);
  window.brRefreshModal.hide();
  fireMutation();
  if (lock.isLocked()) process.exit(15);
  // Success state: locked through the brief success card, released on
  // its auto-dismiss.
  window.brRefreshModal.show();
  window.brRefreshModal.succeed();
  fireMutation();
  if (!lock.isLocked()) process.exit(16);
  await wait(1100);
  if (overlay.style.display !== 'none') process.exit(17);
  fireMutation();
  if (lock.isLocked()) process.exit(18);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(19); });
"""


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_refresh_modal_locks_page_scroll_until_dismissed_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_modal_scroll_lock.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_scroll_lock_harness())
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Second pass: white status strip + stranded PTR chip (2026-11-29) ──────
def test_refresh_chrome_replaces_metas_and_tints_html_background():
    src = _freshness_iife()
    # PR #3290 mutated the metas' content and the strip stayed white on a
    # real phone: the metas are now replaced as elements, and the html
    # background (what browsers paint chrome/overscroll areas from) is
    # tinted to the same navy and restored on hide.
    assert "function setMetaContent(meta, value)" in src
    assert "parent.replaceChild(fresh, meta)" in src
    # Site-wide pass (2026-12-01): the implementation now lives in the
    # shared overlay-chrome helper the refresh modal delegates to
    # (applyRefreshModalChrome -> acquireOverlayChrome('refresh-modal')),
    # under the same color constant.
    assert "REFRESH_MODAL_CHROME_COLOR = '#0a192a'" in src
    apply = src[src.index("function applyOverlayChromeNow"):src.index("function restoreOverlayChromeNow")]
    assert "setMetaContent(themeMeta, OVERLAY_CHROME_COLOR)" in apply
    assert "setMetaContent(statusMeta, 'black')" in apply
    assert "rootEl.style.backgroundColor = OVERLAY_CHROME_COLOR" in apply
    assert "htmlBg" in apply
    restore = src[src.index("function restoreOverlayChromeNow"):src.index("function acquireOverlayChrome")]
    assert "setMetaContent(themeMeta, saved.theme)" in restore
    assert "rootEl.style.backgroundColor = saved.htmlBg" in restore


def test_modal_hide_settles_the_ptr_chip():
    src = _freshness_iife()
    show = src[src.index("function showRefreshOverlay"):src.index("function ackBypassCache")]
    # Every modal exit funnels through showRefreshOverlay(false); the
    # PTR chip pinned by the other refresh controller must come down
    # with the modal instead of spinning on alone after it closes.
    assert "if (window.brPtrSettle) window.brPtrSettle();" in show


def test_ptr_controller_exposes_settle_and_guards_multi_touch():
    ptr = APP_JS[APP_JS.index("/* br-ptr:start */"):APP_JS.index("/* br-ptr:end */")]
    assert "window.brPtrSettle = function ()" in ptr
    # One tracked touch per gesture: a second finger cannot reset the
    # pull mid-gesture and strand the shown chip.
    assert "var activeId = null;" in ptr
    assert "if (activeId !== null) return;" in ptr
    assert "function foreignEnd(e)" in ptr
    # The refresh modal itself counts as a modal: no pull starts on it.
    assert ".br-refresh-modal-overlay, #brRefreshOverlay" in ptr
    # A pull run only settles the modal while it still owns it.
    assert "modalOwned" in ptr


# ── Stale-document retry in fetchFreshDocument ──────────────────────────────
def test_fetch_fresh_document_waits_out_a_stale_document():
    src = _freshness_iife()
    fetch = src[src.index("function fetchFreshDocument"):src.index("// Stuck-run watchdog")]
    # Only the stale-document error retries, on a bounded backoff
    # (up to 6 attempts total), and every wait respects the run's
    # abort signal.
    assert "err.message !== 'stale refreshed document'" in fetch
    assert "signal.aborted" in fetch
    assert "STALE_RETRY_DELAYS_MS = [1250, 2500, 4000, 6000, 8000]" in fetch
    assert "attemptWithStaleWait" in fetch
    assert fetch.count("attempt()") >= 2


def _stale_retry_harness(fresh_on_fetch) -> str:
    """fresh_on_fetch: the fetch count at which the document turns fresh
    (1-based), or None when every document stays stale."""
    src = _freshness_iife()
    return r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, docFetches = 0;
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(html){
  var ts = html.indexOf('ts2000') !== -1 ? '2000' : '1000';
  return { getElementById: function(){ return { dataset: { cacheTs: ts } }; } };
};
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
// real time) and the 900ms success hide, so the bounded attempts run
// in milliseconds. Every other app timer keeps its real delay -- in
// particular the 90s stuck-run watchdog must NOT fire mid-test.
// wait() below keeps real time for the assertions.
var setTimeout = function(fn, ms){
  if (ms === 1250 || ms === 2500 || ms === 4000 || ms === 6000 || ms === 8000 || ms === 900) return realSetTimeout(fn, 25);
  return realSetTimeout(fn, ms);
};
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/refresh-league') { postCount++; return Promise.resolve({ ok: true, status: 200 }); }
  docFetches++;
  var fresh = FRESH_ON > 0 && docFetches >= FRESH_ON;
  return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve(fresh ? '<html>ts2000</html>' : '<html>ts1000</html>'); } });
};
var sectionCalls = 0;
window.brSwapChangedSections = function(html){
  sectionCalls++;
  root.dataset.cacheTs = '2000';
  return { swapped: 1, skipped: 0 };
};
window.brSwapPageRoot = function(){ return true; };
""".replace("FRESH_ON", str(int(fresh_on_fetch)) if fresh_on_fetch else "0") + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  await window.brRefreshLeague();
  if (postCount !== 1) process.exit(2);
  if (window.brRefreshLeague._busy) process.exit(3);
  var overlay = elements['brRefreshOverlay'];
  if (!overlay) process.exit(4);
  if (EXPECTED_FETCHES > 0) {
    // Stale documents came back first (the server rebuild lagged the
    // fetch); the stale-wait loop kept refetching and the fresh one
    // landed, so the run succeeded instead of landing on the failure
    // card. EXPECTED_FETCHES is exactly when the document turned fresh.
    if (docFetches !== EXPECTED_FETCHES) process.exit(5);
    if (sectionCalls !== 1) process.exit(6);
    if (overlay.style.display !== 'flex') process.exit(7);
    await wait(200);
    if (overlay.style.display !== 'none') process.exit(8);
  } else {
    // Every document stale: the loop is BOUNDED (1 initial attempt +
    // 5 backoff retries = 6 fetches), then the run fails honestly
    // (failure card stays up, busy cleared) instead of waiting forever.
    if (docFetches !== 6) process.exit(5);
    if (sectionCalls !== 0) process.exit(6);
    if (overlay.style.display !== 'flex') process.exit(7);
  }
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(9); });
""".replace("EXPECTED_FETCHES", str(int(fresh_on_fetch)) if fresh_on_fetch else "0")


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_stale_document_is_retried_once_then_succeeds_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_stale_retry.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_stale_retry_harness(fresh_on_fetch=2))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_stale_stale_then_fresh_succeeds_after_three_fetches_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_stale_retry3.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_stale_retry_harness(fresh_on_fetch=3))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_stale_document_retry_gives_up_after_bounded_attempts_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_stale_giveup.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_stale_retry_harness(fresh_on_fetch=None))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_stale_retry_wait_respects_the_abort_signal_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    fetch = src[src.index("function extractFreshDocument"):src.index("// Stuck-run watchdog")]
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard' };
window.location = location;
var docFetches = 0;
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(){
  return { getElementById: function(){ return { dataset: { cacheTs: '1000' } }; } };
};
window.brFetchWithTimeout = function(url, opts){
  docFetches++;
  return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve('<html>stale</html>'); } });
};
""" + fetch + r"""
(async function(){
  var ctl = new AbortController();
  var settled = null;
  var p = fetchFreshDocument(1000, ctl.signal, location.href).then(
    function(){ settled = 'resolved'; },
    function(e){ settled = e && e.name; });
  // Abort during the retry wait: the run must reject as an abort and
  // must NOT fire the retry fetch.
  setTimeout(function(){ ctl.abort(); }, 50);
  await p;
  if (settled !== 'AbortError') process.exit(2);
  if (docFetches !== 1) process.exit(3);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(4); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_stale_abort.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


# ── Auto-revalidate modal (2026-11-29: background refresh is visible) ───────
def _auto_modal_harness(mode: str) -> str:
    src = _freshness_iife()
    act = {
        "success": "resolveExpire({ ok: true, status: 200, json: function(){ return Promise.resolve({ ok: true, due: [], cache_ts: 1000, sections: {}, has_ctx: true }); } });",
        "fail": "rejectExpire(new Error('revalidate failed'));",
        "nav": (
            "location.href = 'http://x/sleeper/2026/abc/standings';\n"
            "  resolveExpire({ ok: true, status: 200, json: function(){ return Promise.resolve({ ok: true, due: [], cache_ts: 1000, sections: {}, has_ctx: true }); } });"
        ),
    }[mode]
    after = {
        # Success: brief success card, then auto-dismiss.
        "success": """
  if (!overlay || overlay.style.display !== 'flex') process.exit(6);
  await wait(1100);
  if (overlay.style.display !== 'none') process.exit(7);
""",
        # Failure: the failure card stays up (Try again / Dismiss).
        "fail": """
  if (!overlay || overlay.style.display !== 'flex') process.exit(6);
""",
        # Navigated away mid-run: no outcome, the modal just closes.
        "nav": """
  if (!overlay || overlay.style.display !== 'none') process.exit(6);
""",
    }[mode]
    return r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0;
var resolveExpire = null, rejectExpire = null;
var root = { dataset: { cacheTs: '1000' }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var DOMParser = function(){};
DOMParser.prototype.parseFromString = function(){
  return { getElementById: function(){ return { dataset: { cacheTs: '2000' } }; } };
};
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
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') {
    postCount++;
    return new Promise(function(res, rej){ resolveExpire = res; rejectExpire = rej; });
  }
  return Promise.resolve({ ok: true, status: 200, text: function(){ return Promise.resolve('<html>fresh</html>'); } });
};
""" + src + r"""
function wait(ms){ return new Promise(function(resolve){ realSetTimeout(resolve, ms); }); }
(async function(){
  // Eligible stale landing, NO user press: the pass itself shows the
  // modal at its start and keeps it up while the revalidate is in flight.
  var autoP = window.brMaybeAutoRevalidate();
  if (!window.brRefreshLeague._busy) process.exit(2);
  var overlay = elements['brRefreshOverlay'];
  if (!overlay || overlay.style.display !== 'flex') process.exit(3);
  if (postCount !== 1) process.exit(4);
  """ + act + r"""
  await autoP;
  if (window.brRefreshLeague._busy) process.exit(5);
  """ + after + r"""
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(8); });
"""


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_revalidate_modal_success_settles_with_success_card_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "auto_modal_success.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_auto_modal_harness("success"))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_revalidate_modal_failure_keeps_failure_card_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "auto_modal_fail.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_auto_modal_harness("fail"))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_auto_revalidate_modal_navigated_away_just_hides_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "auto_modal_nav.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(_auto_modal_harness("nav"))
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=8)
    assert res.returncode == 0, res.stderr or res.stdout
