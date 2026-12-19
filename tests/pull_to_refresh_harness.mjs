// Behavioral harness for the pull-to-refresh controller in static/app.js.
// Extracts the REAL controller block (delimited by /* br-ptr:start */ and
// /* br-ptr:end */) and drives it with fake DOM/touch events: no hook = no
// gesture, below threshold = no refresh, above threshold at the top = the
// refresh fires exactly once, scrolled down / modal open / inner-scroller
// target = no gesture, and no re-entry while a refresh is in flight.
// The refresh itself is delegated to window.brRefreshLeague (doRefresh);
// the harness stub for it runs the page hook / section fallback with the
// same precedence doRefresh uses, and dedicated cases prove the pull
// never calls the hook directly, never touches the modal on that path,
// and arms no 15s hide timer there.
//
// Run: node tests/pull_to_refresh_harness.mjs   (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'app.js'), 'utf8');

const start = SRC.indexOf('/* br-ptr:start */');
const end = SRC.indexOf('/* br-ptr:end */');
assert.ok(start >= 0 && end > start, 'br-ptr delimiters present in app.js');
const BLOCK = SRC.slice(start, end);

class El {
  constructor(tag) {
    this.tagName = String(tag || 'div').toUpperCase();
    this.children = [];
    this.className = '';
    this.style = {};
    this.parentElement = null;
    this.parentNode = null;
    this.scrollTop = 0;
    this.scrollLeft = 0;
    this.scrollHeight = 0;
    this.scrollWidth = 0;
    this.clientHeight = 0;
    this.clientWidth = 0;
    this.isContentEditable = false;
    const set = new Set();
    this.classList = {
      add: (...cs) => cs.forEach((c) => set.add(c)),
      remove: (...cs) => cs.forEach((c) => set.delete(c)),
      toggle: (c, force) => {
        const on = force === undefined ? !set.has(c) : !!force;
        if (on) set.add(c); else set.delete(c);
        return on;
      },
      contains: (c) => set.has(c),
    };
  }
  setAttribute() {}
  getClientRects() {
    // A display:none element has no layout boxes; anything else does.
    if (this.style && this.style.display === 'none') return [];
    if (this._noRects) return [];
    return [{}];
  }
  appendChild(child) {
    child.parentElement = this;
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
}

function makeWorld(opts) {
  opts = opts || {};
  const listeners = {};
  const doc = {
    body: new El('body'),
    _modal: null,
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
    createElement(tag) { return new El(tag); },
    querySelector() { return doc._modal; },
    querySelectorAll() { return doc._modal ? [doc._modal] : []; },
  };
  doc.body.parentElement = null;
  const win = {
    scrollY: 0,
    pageYOffset: 0,
    brPageRefresh: undefined,
    getComputedStyle: (node) => ({
      overflowX: node._overflowX || '',
      display: (node.style && node.style.display) || node._display || '',
      visibility: node._visibility || '',
    }),
  };
  // The pull now delegates to doRefresh (window.brRefreshLeague), the
  // single refresh pipeline. The harness stub stands in for it with the
  // same internal precedence doRefresh uses (the page's own hook first,
  // else the eligible section refresh) and returns its promise, so the
  // cases below still observe the page hook firing exactly once. Worlds
  // that need the raw controller (opts.noPipeline) or a custom pipeline
  // (opts.pipeline) opt out of the stub.
  if (!opts.noPipeline) {
    win.brRefreshLeague = opts.pipeline || function () {
      if (typeof win.brPageRefresh === 'function') return win.brPageRefresh();
      if (typeof win.brSectionRefresh === 'function'
          && typeof win.brSectionRefreshEligible === 'function'
          && win.brSectionRefreshEligible()) return win.brSectionRefresh();
      return Promise.resolve();
    };
  }
  // Fake timers everywhere: the controller's only timers are its
  // finish/chip-safety timers, and a real 120s chip-safety timer would
  // keep this process alive long after the checks finish.
  let timerSeq = 0;
  const timers = new Map();
  const fakeSetTimeout = (fn, ms) => { const id = ++timerSeq; timers.set(id, { fn, ms }); return id; };
  const fakeClearTimeout = (id) => { timers.delete(id); };
  const run = new Function('window', 'document', 'setTimeout', 'clearTimeout', BLOCK);
  run(win, doc, fakeSetTimeout, fakeClearTimeout);
  const fire = (type, ev) => (listeners[type] || []).forEach((fn) => fn(ev));
  const touch = (target, x, y, id) => ({
    target,
    touches: [{ clientX: x, clientY: y, identifier: id || 0 }],
    changedTouches: [{ clientX: x, clientY: y, identifier: id || 0 }],
    cancelable: true,
    preventDefault() { this.defaultPrevented = true; },
  });
  // One full pull gesture: start at (100, 10), move down dy, release.
  const pull = (target, dy) => {
    fire('touchstart', touch(target, 100, 10));
    fire('touchmove', touch(target, 100, 10 + dy));
    fire('touchend', touch(target, 100, 10 + dy));
  };
  const indicator = () => doc.body.children[0] || null;
  const fireTimers = () => { [...timers.values()].forEach((t) => t.fn()); };
  return { doc, win, fire, touch, pull, indicator, timers, fireTimers };
}

const plainTarget = () => new El('div');
const flush = () => new Promise((r) => setImmediate(r));

async function run() {
  // 1. No hook registered: no gesture, no indicator, nothing fires.
  {
    const w = makeWorld();
    w.pull(plainTarget(), 140);
    assert.equal(w.indicator(), null, 'no hook: indicator never created');
    console.log('ok - no hook = no gesture, no indicator');
  }

  // 2. Below threshold: indicator shows mid-pull but release does not refresh.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 100, 60)); // dy = 50 < 60
    const ind = w.indicator();
    assert.ok(ind, 'below threshold: indicator created mid-pull');
    assert.ok(ind.classList.contains('br-ptr-visible'), 'below threshold: indicator visible mid-pull');
    assert.ok(!ind.classList.contains('br-ptr-armed'), 'below threshold: not armed');
    w.fire('touchend', w.touch(t, 100, 60));
    await flush();
    assert.equal(calls, 0, 'below threshold: hook not called');
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'below threshold: indicator retracted');
    console.log('ok - below threshold = indicator only, no refresh');
  }

  // 3. Above threshold at the top: hook fires exactly once, indicator pins
  //    while the promise is pending, then retracts when it settles.
  {
    const w = makeWorld();
    let calls = 0;
    let release = null;
    w.win.brPageRefresh = () => { calls++; return new Promise((r) => { release = r; }); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 100, 150)); // dy = 140 >= 60
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-armed'), 'above threshold: armed mid-pull');
    w.fire('touchend', w.touch(t, 100, 150));
    assert.equal(calls, 1, 'above threshold: hook called once');
    assert.ok(ind.classList.contains('br-ptr-refreshing'), 'refreshing: indicator pinned');
    w.pull(t, 140); // a second full pull while refreshing must not re-enter
    assert.equal(calls, 1, 'refreshing: no re-entry');
    release();
    await flush();
    assert.ok(!ind.classList.contains('br-ptr-refreshing'), 'settled: refreshing class cleared');
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'settled: indicator retracted');
    console.log('ok - above threshold = one refresh, pins until settle, retracts');
  }

  // 4. Not at the top: no gesture at all.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    w.win.scrollY = 240;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 0, 'scrolled down: hook not called');
    assert.equal(w.indicator(), null, 'scrolled down: no indicator');
    console.log('ok - not at top = no gesture');
  }

  // 4b. Scrolled in the <body> scroller (window.scrollY stays 0 in that
  //     render): still not the top, no gesture.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    w.doc.body.scrollTop = 500;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 0, 'body-scrolled: hook not called');
    assert.equal(w.indicator(), null, 'body-scrolled: no indicator');
    console.log('ok - body is the scroller and scrolled = no gesture');
  }

  // 5. Modal open: no gesture.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    w.doc._modal = new El('div');
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 0, 'modal open: hook not called');
    assert.equal(w.indicator(), null, 'modal open: no indicator');
    console.log('ok - modal open = no gesture');
  }

  // 6. Target inside an inner scroller that can still scroll up: no gesture.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const scroller = new El('div');
    scroller.scrollTop = 60;
    scroller.scrollHeight = 600;
    scroller.clientHeight = 120;
    const child = new El('span');
    scroller.appendChild(child);
    w.pull(child, 140);
    await flush();
    assert.equal(calls, 0, 'inner scroller: hook not called');
    assert.equal(w.indicator(), null, 'inner scroller: no indicator');
    console.log('ok - inner-scroller target = no gesture');
  }

  // 7. Form field target: no gesture.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    w.pull(new El('input'), 140);
    await flush();
    assert.equal(calls, 0, 'form field: hook not called');
    console.log('ok - form-field target = no gesture');
  }

  // 8. Horizontally dominant gesture: aborts, no refresh.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 190, 40)); // dx 90 > dy 30
    w.fire('touchend', w.touch(t, 190, 40));
    await flush();
    assert.equal(calls, 0, 'horizontal gesture: hook not called');
    console.log('ok - horizontal gesture = aborted');
  }

  // 9. Target inside a horizontal scroller, VERTICAL pull: direction is
  //    proven on move, so the pull belongs to the page and refreshes.
  //    (Regression: the Weekly Hub matchup board's .m-track is a horizontal
  //    scroller filling most of the first screen; a touchstart-time block
  //    on any h-scroller ancestry made hub PTR dead from the board.)
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const scroller = new El('div');
    scroller.scrollWidth = 1100;
    scroller.clientWidth = 360;
    scroller._overflowX = 'auto';
    const child = new El('span');
    scroller.appendChild(child);
    w.pull(child, 140);
    await flush();
    assert.equal(calls, 1, 'h-scroller vertical pull: hook called once');
    console.log('ok - horizontal-scroller target + vertical pull = refresh');
  }

  // 10. Target inside a horizontal scroller, HORIZONTAL drag: the
  //     scroller keeps its gesture; no refresh, no indicator.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const scroller = new El('div');
    scroller.scrollWidth = 1100;
    scroller.clientWidth = 360;
    scroller._overflowX = 'auto';
    const child = new El('span');
    scroller.appendChild(child);
    w.fire('touchstart', w.touch(child, 100, 10));
    w.fire('touchmove', w.touch(child, 190, 40)); // dx 90 > dy 30
    w.fire('touchend', w.touch(child, 190, 40));
    await flush();
    assert.equal(calls, 0, 'h-scroller horizontal drag: hook not called');
    assert.equal(w.indicator(), null, 'h-scroller horizontal drag: no indicator');
    console.log('ok - horizontal-scroller target + horizontal drag = scroller keeps gesture');
  }

  // 9. Diagonal jitter at the start of a real pull: the first moves lean
  //    horizontal, then the pull goes strongly vertical. Direction is
  //    judged only once the gesture has travelled far enough to prove
  //    itself, so the pull still refreshes. (Regression: the plain path
  //    judged from the first pixel, an early |dx| > |dy| jitter move
  //    cancelled the candidate, and the pull did nothing at all.)
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 104, 12));  // dx 4, dy 2: jitter
    w.fire('touchmove', w.touch(t, 107, 17));  // dx 7, dy 7: still unproven
    w.fire('touchmove', w.touch(t, 108, 35));  // dy 25: vertical, claimed
    w.fire('touchmove', w.touch(t, 106, 130)); // dy 120: past threshold
    w.fire('touchend', w.touch(t, 106, 130));
    await flush();
    assert.equal(calls, 1, 'jittery pull: hook called once');
    console.log('ok - diagonal jitter start = pull still refreshes');
  }

  // 10. A natural phone pull: 68px of travel. The old 76px threshold
  //     released pulls like this unarmed (the circle showed, nothing
  //     happened); 60px arms it.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    w.pull(plainTarget(), 68);
    await flush();
    assert.equal(calls, 1, 'natural pull: hook called once');
    console.log('ok - natural 68px pull = refresh');
  }

  // 11. Release drift: the pull arms at 100px, the finger eases up to
  //     50px (still at least half the threshold) before release. The arm
  //     latches, so the refresh still fires.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 100, 110)); // dy 100: armed
    w.fire('touchmove', w.touch(t, 100, 60));  // dy 50: drift up
    w.fire('touchend', w.touch(t, 100, 60));
    await flush();
    assert.equal(calls, 1, 'armed drift: hook called once');
    console.log('ok - armed pull + release drift = refresh');
  }

  // 12. Deliberate push-back: armed at 100px, then the finger retreats
  //     to 20px (below half the threshold) before release. Disarmed.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 100, 110)); // dy 100: armed
    w.fire('touchmove', w.touch(t, 100, 30));  // dy 20: pushed back
    w.fire('touchend', w.touch(t, 100, 30));
    await flush();
    assert.equal(calls, 0, 'armed retreat: hook not called');
    console.log('ok - armed pull + push-back below half = no refresh');
  }

  // 13. No page hook, but the shared targeted section refresh is
  //     eligible (server-rendered page): the pull runs IT instead.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brSectionRefresh = () => { calls++; return Promise.resolve(); };
    w.win.brSectionRefreshEligible = () => true;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 1, 'section fallback: section refresh called once');
    console.log('ok - no page hook + eligible section refresh = pull refreshes sections');
  }

  // 14. Section refresh present but NOT eligible on this page (e.g.
  //     Draft Room): no gesture at all, same as having no hook.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brSectionRefresh = () => { calls++; return Promise.resolve(); };
    w.win.brSectionRefreshEligible = () => false;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 0, 'section ineligible: refresh not called');
    assert.equal(w.indicator(), null, 'section ineligible: indicator never created');
    console.log('ok - section refresh ineligible = no gesture');
  }

  // 15. A page hook, when registered, wins over the section fallback.
  {
    const w = makeWorld();
    let hookCalls = 0, sectionCalls = 0;
    w.win.brPageRefresh = () => { hookCalls++; return Promise.resolve(); };
    w.win.brSectionRefresh = () => { sectionCalls++; return Promise.resolve(); };
    w.win.brSectionRefreshEligible = () => true;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(hookCalls, 1, 'page hook precedence: hook called once');
    assert.equal(sectionCalls, 0, 'page hook precedence: section refresh not called');
    console.log('ok - page hook wins over section fallback');
  }

  // 16. Multi-touch: a second finger landing and lifting mid-pull must
  //     not reset the tracked gesture. The old touchstart reset
  //     candidate/pull unconditionally, so the first finger's lift then
  //     no-oped and the shown chip stranded on screen forever (no
  //     finish timer is armed for a pull that never triggered).
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10, 1));
    w.fire('touchmove', w.touch(t, 100, 60, 1)); // dy 50: chip visible
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-visible'), 'multi-touch: chip visible mid-pull');
    w.fire('touchstart', w.touch(t, 200, 200, 2)); // second finger lands
    w.fire('touchend', w.touch(t, 200, 200, 2));   // second finger lifts
    assert.ok(ind.classList.contains('br-ptr-visible'), 'multi-touch: chip survives second finger lift');
    w.fire('touchmove', w.touch(t, 100, 55, 1));   // tracked finger still pulling
    assert.ok(ind.classList.contains('br-ptr-visible'), 'multi-touch: tracked gesture still live');
    w.fire('touchend', w.touch(t, 100, 55, 1));    // tracked finger lifts below threshold
    await flush();
    assert.equal(calls, 0, 'multi-touch: hook not called');
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'multi-touch: chip retracted on tracked lift');
    console.log('ok - multi-touch = second finger cannot strand the chip');
  }

  // 17. brPtrSettle: when the shared refresh modal closes (doRefresh's
  //     hide path calls it) while a pull refresh is still in flight,
  //     settling drops the pinned chip, and the pull's late promise
  //     settle does not touch anything afterwards.
  {
    const w = makeWorld();
    let calls = 0, succeeds = 0, release = null;
    w.win.brRefreshModal = {
      show() {}, hide() {},
      succeed() { succeeds++; },
      fail() {},
    };
    w.win.brPageRefresh = () => { calls++; return new Promise((r) => { release = r; }); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10, 1));
    w.fire('touchmove', w.touch(t, 100, 150, 1));
    w.fire('touchend', w.touch(t, 100, 150, 1));
    assert.equal(calls, 1, 'settle: hook called once (via the pipeline)');
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-refreshing'), 'settle: chip pinned while pending');
    assert.equal(typeof w.win.brPtrSettle, 'function', 'settle: brPtrSettle exposed');
    w.win.brPtrSettle();
    assert.ok(!ind.classList.contains('br-ptr-refreshing'), 'settle: refreshing class cleared');
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'settle: chip retracted');
    release();
    await flush();
    assert.equal(succeeds, 0, 'settle: the pull never settles the modal itself');
    // The controller is usable again: a fresh pull refreshes.
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 2, 'settle: next pull refreshes again');
    w.win.brPtrSettle(); // clear the second run's chip-safety timer
    console.log('ok - brPtrSettle = modal close drops the chip, late settle is a no-op');
  }

  // 18. Single pipeline: a pull delegates to window.brRefreshLeague and
  //     does NOT call the page hook (or the section refresh) directly;
  //     the chip stays pinned while doRefresh's promise is pending and
  //     retracts when it settles, and the pull never shows or settles
  //     the shared modal itself (doRefresh owns it).
  {
    let pipelineCalls = 0, hookCalls = 0, sectionCalls = 0, release = null;
    let shows = 0, succeeds = 0, fails = 0, hides = 0;
    const w = makeWorld({
      pipeline: () => { pipelineCalls++; return new Promise((r) => { release = r; }); },
    });
    w.win.brRefreshModal = {
      show() { shows++; }, hide() { hides++; },
      succeed() { succeeds++; }, fail() { fails++; },
    };
    w.win.brPageRefresh = () => { hookCalls++; return Promise.resolve(); };
    w.win.brSectionRefresh = () => { sectionCalls++; return Promise.resolve(); };
    w.win.brSectionRefreshEligible = () => true;
    w.pull(plainTarget(), 140);
    assert.equal(pipelineCalls, 1, 'pipeline: brRefreshLeague called once');
    assert.equal(hookCalls, 0, 'pipeline: page hook NOT called directly');
    assert.equal(sectionCalls, 0, 'pipeline: section refresh NOT called directly');
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-refreshing'), 'pipeline: chip pinned while pending');
    assert.equal(shows + succeeds + fails + hides, 0, 'pipeline: pull does not touch the modal');
    release();
    await flush();
    assert.ok(!ind.classList.contains('br-ptr-refreshing'), 'pipeline: chip retracts on settle');
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'pipeline: chip hidden on settle');
    assert.equal(shows + succeeds + fails + hides, 0, 'pipeline: modal still untouched after settle');
    console.log('ok - single pipeline = pull delegates to brRefreshLeague, chip follows its promise');
  }

  // 19. No 15s silent hide on the pipeline path: the only timer a pull
  //     arms is the 120s chip-only safety net (far above doRefresh's
  //     90s watchdog), and firing timers never hides a modal the pull
  //     does not own. A hook that polls for 20-30s is no longer cut off
  //     at 15s.
  {
    let release = null;
    const w = makeWorld({
      pipeline: () => new Promise((r) => { release = r; }),
    });
    let hides = 0;
    w.win.brRefreshModal = { show() {}, hide() { hides++; }, succeed() {}, fail() {} };
    w.win.brPageRefresh = () => Promise.resolve();
    w.pull(plainTarget(), 140);
    const spans = [...w.timers.values()].map((t) => t.ms);
    assert.deepEqual(spans, [120000], 'no-hide: only the 120s chip safety timer is armed');
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-refreshing'), 'no-hide: chip pinned while pending');
    release();
    await flush();
    assert.equal(w.timers.size, 0, 'no-hide: safety timer cleared on settle');
    assert.equal(hides, 0, 'no-hide: modal hide never called by the pull');
    console.log('ok - no 15s timer hides the modal on the pipeline path');
  }

  // 20. Fallback: with no doRefresh on the page (brRefreshLeague
  //     missing), the pull runs the hook directly as before, shows the
  //     modal itself and settles it from the hook's promise, capped by
  //     the 15s wait timer.
  {
    const w = makeWorld({ noPipeline: true });
    let calls = 0, shows = 0, succeeds = 0;
    w.win.brRefreshModal = {
      show() { shows++; }, hide() {},
      succeed() { succeeds++; }, fail() {},
    };
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 1, 'fallback: hook called directly once');
    assert.equal(shows, 1, 'fallback: pull shows the modal itself');
    assert.equal(succeeds, 1, 'fallback: pull settles the modal on success');
    const spans = [...w.timers.values()].map((t) => t.ms);
    assert.deepEqual(spans, [], 'fallback: wait timer cleared on settle');
    console.log('ok - fallback = no pipeline, direct hook with its own modal settle');
  }

  // 21. Hidden refresh overlay still in the DOM: NO block. Regression
  //     (2026-12-03, ScoreZone on iPhone): showRefreshOverlay() creates
  //     #brRefreshOverlay lazily and hiding it only sets display:none —
  //     the element stays in the DOM for the rest of the session. The
  //     old modalOpen() was a presence-only querySelector, so after ANY
  //     refresh modal had been shown once (app-open auto-revalidate,
  //     Refresh Data, a first successful pull, a soft-nav from a page
  //     that showed it), every later touchstart read modalOpen()==true
  //     and pull-to-refresh never started again.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const overlay = new El('div');
    overlay.style.display = 'none'; // hidden, but present in the DOM
    w.doc._modal = overlay;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 1, 'hidden refresh overlay: hook called once');
    console.log('ok - hidden #brRefreshOverlay in DOM = pull still refreshes');
  }

  // 22. VISIBLE refresh overlay: still a true modal block.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const overlay = new El('div');
    overlay.style.display = 'flex'; // showRefreshOverlay(true) state
    w.doc._modal = overlay;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 0, 'visible refresh overlay: hook not called');
    assert.equal(w.indicator(), null, 'visible refresh overlay: no indicator');
    console.log('ok - visible #brRefreshOverlay = no gesture');
  }

  // 23. Overlay present but visibility:hidden (closed transition state,
  //     no .open class): no block, same visibility rule the scroll-lock
  //     module uses.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const overlay = new El('div');
    overlay._visibility = 'hidden';
    w.doc._modal = overlay;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 1, 'visibility-hidden overlay: hook called once');
    console.log('ok - visibility:hidden overlay in DOM = pull still refreshes');
  }

  // 24. Armed pull, then the browser CANCELS the touch (iOS fires
  //     touchcancel when a live re-render replaces the element under
  //     the finger — ScoreZone during games). The pull distance already
  //     proved intent, so the cancel fires the refresh exactly as a
  //     release would, and the diagnostics count it as an armed cancel.
  {
    const w = makeWorld();
    let calls = 0;
    let release = null;
    w.win.brPageRefresh = () => { calls++; return new Promise((r) => { release = r; }); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 100, 150)); // dy 140: armed
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-armed'), 'armed cancel: armed mid-pull');
    w.fire('touchcancel', w.touch(t, 100, 150));
    assert.equal(calls, 1, 'armed cancel: hook called once');
    assert.ok(ind.classList.contains('br-ptr-refreshing'), 'armed cancel: chip pinned');
    const d = w.win.__brPtrDiag;
    assert.ok(d, 'armed cancel: diagnostics exposed');
    assert.equal(d.triggers, 1, 'armed cancel: trigger counted');
    assert.equal(d.cancels, 1, 'armed cancel: cancel counted');
    assert.equal(d.armedCancels, 1, 'armed cancel: armed cancel counted');
    release();
    await flush();
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'armed cancel: chip retracted on settle');
    console.log('ok - armed pull + touchcancel = refresh fires');
  }

  // 25. Unarmed pull + touchcancel: no refresh, chip retracts, and the
  //     diagnostics record the gesture's fate as a cancel so a dead
  //     pull on a real phone names itself.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    w.fire('touchmove', w.touch(t, 100, 60)); // dy 50 < 60
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-visible'), 'unarmed cancel: chip visible mid-pull');
    w.fire('touchcancel', w.touch(t, 100, 60));
    await flush();
    assert.equal(calls, 0, 'unarmed cancel: hook not called');
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'unarmed cancel: chip retracted');
    const d = w.win.__brPtrDiag;
    assert.equal(d.cancels, 1, 'unarmed cancel: cancel counted');
    assert.equal(d.armedCancels, 0, 'unarmed cancel: not an armed cancel');
    assert.equal(d.lastVeto, 'cancelled', 'unarmed cancel: veto recorded');
    console.log('ok - unarmed pull + touchcancel = no refresh, veto recorded');
  }

  // 26. Diagnostics name each touchstart veto: no hook, scrolled,
  //     modal open, blocked target.
  {
    const w1 = makeWorld();
    w1.pull(plainTarget(), 140);
    assert.equal(w1.win.__brPtrDiag.lastVeto, 'no-hook', 'diag: no-hook veto named');

    const w2 = makeWorld();
    w2.win.brPageRefresh = () => Promise.resolve();
    w2.win.scrollY = 240;
    w2.pull(plainTarget(), 140);
    assert.equal(w2.win.__brPtrDiag.lastVeto, 'scrolled', 'diag: scrolled veto named');

    const w3 = makeWorld();
    w3.win.brPageRefresh = () => Promise.resolve();
    w3.doc._modal = new El('div');
    w3.pull(plainTarget(), 140);
    assert.equal(w3.win.__brPtrDiag.lastVeto, 'modal', 'diag: modal veto named');

    const w4 = makeWorld();
    w4.win.brPageRefresh = () => Promise.resolve();
    w4.pull(new El('input'), 140);
    assert.equal(w4.win.__brPtrDiag.lastVeto, 'blocked-target', 'diag: blocked-target veto named');
    console.log('ok - diagnostics name each touchstart veto');
  }

  // 27. Armed cancel while a refresh is already in flight: no
  //     re-entry, same as an armed release in that state.
  {
    const w = makeWorld();
    let calls = 0;
    let release = null;
    w.win.brPageRefresh = () => { calls++; return new Promise((r) => { release = r; }); };
    w.pull(plainTarget(), 140); // first pull: refresh in flight
    assert.equal(calls, 1, 'cancel re-entry: first refresh fired');
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10));
    // touchstart during a refresh is a veto, not a candidate, so the
    // cancel that follows has no gesture to end and fires nothing.
    assert.equal(w.win.__brPtrDiag.lastVeto, 'refreshing', 'cancel re-entry: refreshing veto named');
    w.fire('touchcancel', w.touch(t, 100, 150));
    await flush();
    assert.equal(calls, 1, 'cancel re-entry: still one refresh');
    release();
    await flush();
    console.log('ok - touchcancel during a refresh = no re-entry');
  }

  // 28. A FOREIGN finger's touchcancel mid-pull (multi-touch) must not
  //     end the tracked gesture: the armed tracked pull still fires on
  //     its own release.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.fire('touchstart', w.touch(t, 100, 10, 1));
    w.fire('touchmove', w.touch(t, 100, 150, 1)); // armed
    w.fire('touchcancel', w.touch(t, 200, 200, 2)); // other finger cancelled
    w.fire('touchend', w.touch(t, 100, 150, 1));
    await flush();
    assert.equal(calls, 1, 'foreign cancel: tracked pull still fires');
    assert.equal(w.win.__brPtrDiag.cancels, 0, 'foreign cancel: not counted');
    console.log('ok - foreign-finger touchcancel = tracked gesture survives');
  }

  // 29. Pull starting INSIDE the open More sheet: no refresh, no chip.
  //     Regression (2026-12-16): modalOpen()'s selector named
  //     '.br-more-sheet.open', a class the sheet never carries — the
  //     sheet is #brMoreSheet with classes 'br-sheet open' (the
  //     scroll-lock module's list has '#brMoreSheet.open'; this
  //     controller's list never matched it), so the modal gate never
  //     saw the More sheet at all, and a touch inside it was judged
  //     purely as a page touch: at the sheet panel's top nothing
  //     blocked it, the pull armed, and releasing refreshed the page
  //     behind the sheet. The harness's querySelectorAll is
  //     selector-blind (it returns doc._modal or nothing), so this
  //     case models the real browser faithfully by leaving _modal
  //     unset — the controller's selector genuinely matches nothing
  //     for the sheet — and the fix's target-ancestry veto
  //     (sheetTarget) is what must stop the gesture. The selector fix
  //     itself is pinned by the Python contract tests.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const sheet = new El('nav');
    sheet.id = 'brMoreSheet';
    sheet.className = 'br-sheet open';
    const panel = new El('div');
    panel.className = 'br-sheet-panel';
    const child = new El('span');
    sheet.appendChild(panel);
    panel.appendChild(child);
    w.pull(child, 140);
    await flush();
    assert.equal(calls, 0, 'more sheet pull: hook not called');
    assert.equal(w.indicator(), null, 'more sheet pull: no indicator');
    assert.equal(w.win.__brPtrDiag.lastVeto, 'sheet-target', 'more sheet pull: veto named');
    console.log('ok - pull starting inside open More sheet = no gesture');
  }

  // 30. Swipe-down-to-dismiss inside the More sheet: the drag that
  //     closes the sheet (down past the panel's top, in stages) must
  //     not arm or fire a refresh at any point.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const sheet = new El('nav');
    sheet.id = 'brMoreSheet';
    sheet.className = 'br-sheet open';
    const grip = new El('div');
    grip.className = 'br-sheet-grip';
    sheet.appendChild(grip);
    w.fire('touchstart', w.touch(grip, 100, 10));
    w.fire('touchmove', w.touch(grip, 100, 40));
    w.fire('touchmove', w.touch(grip, 100, 90));
    assert.equal(w.indicator(), null, 'sheet dismiss drag: no indicator mid-drag');
    w.fire('touchmove', w.touch(grip, 100, 160));
    w.fire('touchend', w.touch(grip, 100, 160));
    await flush();
    assert.equal(calls, 0, 'sheet dismiss drag: hook not called');
    assert.equal(w.indicator(), null, 'sheet dismiss drag: no indicator');
    console.log('ok - swipe-down-to-dismiss inside More sheet = no refresh');
  }

  // 31. One-motion scroll-up-to-top inside a DEEP inner scroller: the
  //     scroller sits more than 14 ancestors above the touch target
  //     (deep card DOM), beyond blockedTarget()'s old walk, so the
  //     touch became a candidate while the scroller was still
  //     scrolled; the drag then scrolled it back to its top and kept
  //     travelling, and the release fired a refresh for what was a
  //     scroll. Eligibility is captured at touchstart (full ancestor
  //     walk): a gesture that starts scrolled is dead for its whole
  //     life, however it ends.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const scroller = new El('div');
    scroller.scrollTop = 300;
    scroller.scrollHeight = 2000;
    scroller.clientHeight = 400;
    let node = scroller;
    for (let i = 0; i < 16; i++) { const d = new El('div'); node.appendChild(d); node = d; }
    const target = new El('span');
    node.appendChild(target);
    w.fire('touchstart', w.touch(target, 100, 10));
    scroller.scrollTop = 120; // scrolling back up mid-gesture
    w.fire('touchmove', w.touch(target, 100, 90));
    scroller.scrollTop = 0; // reaches its top mid-gesture
    w.fire('touchmove', w.touch(target, 100, 170));
    w.fire('touchend', w.touch(target, 100, 170));
    await flush();
    assert.equal(calls, 0, 'deep scroller scroll-up: hook not called');
    assert.equal(w.indicator(), null, 'deep scroller scroll-up: no indicator');
    assert.equal(w.win.__brPtrDiag.lastVeto, 'blocked-target', 'deep scroller scroll-up: veto named');
    console.log('ok - one-motion scroll-up-to-top (deep inner scroller) = no refresh');
  }

  // 32. One-motion scroll-up-to-top where the inner scroller only
  //     scrolls MID-gesture: it was at its top at touchstart, the
  //     gesture scrolls it down (finger up), back up to its top, and
  //     continues into what would arm a pull. The scroller having
  //     scrolled at all during the gesture kills it — at-top is a
  //     touchstart capture, never re-earned mid-gesture.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const scroller = new El('div');
    scroller.scrollTop = 0;
    scroller.scrollHeight = 2000;
    scroller.clientHeight = 400;
    const child = new El('span');
    scroller.appendChild(child);
    w.fire('touchstart', w.touch(child, 100, 100));
    w.fire('touchmove', w.touch(child, 100, 40)); // finger up: scroller scrolls down
    scroller.scrollTop = 200;
    w.fire('touchmove', w.touch(child, 100, 120)); // finger back down, scroller still scrolled
    scroller.scrollTop = 0; // scroller reaches its top mid-gesture
    w.fire('touchmove', w.touch(child, 100, 240)); // dy 140 from start: would arm
    w.fire('touchend', w.touch(child, 100, 240));
    await flush();
    assert.equal(calls, 0, 'mid-gesture scroll: hook not called');
    assert.equal(w.win.__brPtrDiag.lastVeto, 'scrolled-mid', 'mid-gesture scroll: veto named');
    console.log('ok - inner scroller scrolls mid-gesture = gesture dead, no refresh');
  }

  // 33. One-motion scroll-up-to-top on the PAGE scroller, then a
  //     FRESH pull: the scrolled gesture is ineligible (it began
  //     scrolled), and the next gesture that genuinely starts at the
  //     top still refreshes — the capture is per-gesture, not a latch
  //     that over-blocks the controller afterwards.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const t = plainTarget();
    w.win.scrollY = 300;
    w.fire('touchstart', w.touch(t, 100, 10));
    w.win.scrollY = 0; // page reaches the top mid-gesture
    w.fire('touchmove', w.touch(t, 100, 150));
    w.fire('touchend', w.touch(t, 100, 150));
    await flush();
    assert.equal(calls, 0, 'page scroll-up-to-top: hook not called');
    w.pull(t, 140); // fresh pull, starts at the top
    await flush();
    assert.equal(calls, 1, 'fresh pull after scrolled gesture: hook called once');
    console.log('ok - scroll-up-to-top = no refresh, fresh pull at top = refresh');
  }

  // 34. Closed More sheet in the DOM (visibility:hidden, no .open):
  //     no block — the visibility rule from #3407 cuts both ways, and
  //     a page pull outside the sheet still refreshes.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const sheet = new El('nav');
    sheet.id = 'brMoreSheet';
    sheet.className = 'br-sheet';
    sheet._visibility = 'hidden';
    w.doc._modal = sheet;
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 1, 'closed more sheet: hook called once');
    console.log('ok - closed More sheet in DOM = pull still refreshes');
  }

  // 35. Scrubbing the Win % graph: the touch starts on the graph's
  //     hit rect, deep inside .m-wpg-chart inside .m-wpg-stage, and
  //     drags mostly sideways with a long downward drift (dy 140) at
  //     the very top of the Weekly Hub. That drift used to read as a
  //     vertical-dominant pull on the deferred carousel path, armed,
  //     and fired a refresh on release mid-scrub (Kaedon, 2026-12-19).
  //     A scrub surface is a hard touchstart block: no candidate, no
  //     chip, no refresh, veto named.
  {
    const w = makeWorld();
    let calls = 0;
    w.win.brPageRefresh = () => { calls++; return Promise.resolve(); };
    const stage = new El('div');
    stage.className = 'm-wpg-stage';
    const chart = new El('div');
    chart.className = 'm-wpg-chart';
    const hit = new El('rect');
    stage.appendChild(chart);
    chart.appendChild(hit);
    w.fire('touchstart', w.touch(hit, 100, 10));
    w.fire('touchmove', w.touch(hit, 190, 60)); // sideways scrub, drifting down
    w.fire('touchmove', w.touch(hit, 240, 150)); // dy 140: would arm a pull
    w.fire('touchend', w.touch(hit, 240, 150));
    await flush();
    assert.equal(calls, 0, 'wpg scrub: hook not called');
    assert.equal(w.indicator(), null, 'wpg scrub: no indicator');
    assert.equal(w.win.__brPtrDiag.lastVeto, 'blocked-target', 'wpg scrub: veto named');
    console.log('ok - Win % graph scrub (downward drift) = no refresh');
  }

  console.log('\nALL PULL-TO-REFRESH HARNESS CHECKS PASSED');
}

run().then(() => { process.exitCode = 0; }).catch((e) => { console.error(e); process.exitCode = 1; });
