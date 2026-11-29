// Behavioral harness for the pull-to-refresh controller in static/app.js.
// Extracts the REAL controller block (delimited by /* br-ptr:start */ and
// /* br-ptr:end */) and drives it with fake DOM/touch events: no hook = no
// gesture, below threshold = no refresh, above threshold at the top = the
// hook fires exactly once, scrolled down / modal open / inner-scroller
// target = no gesture, and no re-entry while a refresh is in flight.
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
  appendChild(child) {
    child.parentElement = this;
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
}

function makeWorld() {
  const listeners = {};
  const doc = {
    body: new El('body'),
    _modal: null,
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
    createElement(tag) { return new El(tag); },
    querySelector() { return doc._modal; },
  };
  doc.body.parentElement = null;
  const win = {
    scrollY: 0,
    pageYOffset: 0,
    brPageRefresh: undefined,
    getComputedStyle: (node) => ({ overflowX: node._overflowX || '' }),
  };
  const run = new Function('window', 'document', 'setTimeout', 'clearTimeout', BLOCK);
  run(win, doc, setTimeout, clearTimeout);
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
  return { doc, win, fire, touch, pull, indicator };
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

  // 17. brPtrSettle: when the shared refresh modal closes through the
  //     OTHER refresh path (Refresh Data button) while a pull refresh
  //     is still in flight, settling drops the pinned chip, and the
  //     pull's late promise settle does not re-settle the modal.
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
    assert.equal(calls, 1, 'settle: hook called once');
    const ind = w.indicator();
    assert.ok(ind.classList.contains('br-ptr-refreshing'), 'settle: chip pinned while pending');
    assert.equal(typeof w.win.brPtrSettle, 'function', 'settle: brPtrSettle exposed');
    w.win.brPtrSettle();
    assert.ok(!ind.classList.contains('br-ptr-refreshing'), 'settle: refreshing class cleared');
    assert.ok(!ind.classList.contains('br-ptr-visible'), 'settle: chip retracted');
    release();
    await flush();
    assert.equal(succeeds, 0, 'settle: late settle does not re-settle the modal');
    // The controller is usable again: a fresh pull refreshes.
    w.pull(plainTarget(), 140);
    await flush();
    assert.equal(calls, 2, 'settle: next pull refreshes again');
    w.win.brPtrSettle(); // clear the second run's wait-cap timer
    console.log('ok - brPtrSettle = modal close drops the chip, late settle is a no-op');
  }

  console.log('\nALL PULL-TO-REFRESH HARNESS CHECKS PASSED');
}

run().then(() => { process.exitCode = 0; }).catch((e) => { console.error(e); process.exitCode = 1; });
