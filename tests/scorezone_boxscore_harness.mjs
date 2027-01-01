// Behavioral harness for the ScoreZone game box score sheet.
//
// Exercises the REAL shipped sheet block (extracted by source, not
// reimplemented): open -> fetch -> render, team toggle, pregame + error states,
// and the position groups (skill positions plus Kickers and Defense).
//
// Run: node tests/scorezone_boxscore_harness.mjs   (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'scorezone.js'), 'utf8');

const start = SRC.indexOf('// ── Game box score sheet ──');
const end = SRC.indexOf('// ── End game box score sheet ──');
if (start < 0 || end < 0 || end <= start) {
  throw new Error('could not locate box score sheet block in scorezone.js');
}
const block = SRC.slice(start, end);

// ── DOM stubs ────────────────────────────────────────────────────────────
const _esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[c]));

function makeEl(tag) {
  const listeners = {};
  const el = {
    tagName: tag, className: '', innerHTML: '', textContent: '',
    style: {}, dataset: {},
    classList: { add() {}, remove() {}, toggle() {} },
    parentNode: null,
    setAttribute() {}, getAttribute() { return ''; },
    addEventListener(type, fn) { listeners[type] = fn; },
    removeEventListener() {},
    querySelector(sel) {
      el._qs = el._qs || {};
      if (!el._qs[sel]) el._qs[sel] = makeEl('div');
      return el._qs[sel];
    },
    _fire(type, e) { if (listeners[type]) listeners[type](e); },
  };
  return el;
}

const appended = [];
const document = {
  body: {
    style: {},
    appendChild(el) { el.parentNode = document.body; appended.push(el); },
    removeChild(el) {
      el.parentNode = null;
      const i = appended.indexOf(el);
      if (i >= 0) appended.splice(i, 1);
    },
  },
  createElement: (tag) => makeEl(tag),
  addEventListener() {},
  removeEventListener() {},
};
const window = {};
let fetchImpl = () => Promise.reject(new Error('no fetch stub'));
const fetch = (...args) => fetchImpl(...args);
const requestAnimationFrame = (fn) => { fn(); return 0; };

// Patch stubs: _closeBoxScore flushes paints that _render/_partialUpdate
// deferred while the sheet was open. In production those are the real
// functions from the same IIFE; here they are counters so the flush
// contract is observable.
let renderCalls = 0;
let patchCalls = 0;
const _renderStub = () => { renderCalls++; };
const _patchStub = () => { patchCalls++; };

// new Function body is sloppy mode: the block's `var`s stay function-scoped,
// and the trailing return exposes the real functions.
const factory = new Function(
  '_esc', 'document', 'window', 'fetch', 'requestAnimationFrame',
  '_render', '_partialUpdate',
  block + '\nreturn { _openBoxScore, _closeBoxScore, _boxStatusLine, _getSheet: function() { return _boxSheet; }, _getEls: function() { return _boxSheetEls; }, _getDeferred: function() { return { patch: _boxDeferredPatch, render: _boxDeferredRender }; }, _setDeferred: function(p, r) { _boxDeferredPatch = p; _boxDeferredRender = r; } };',
);
const api = factory(_esc, document, window, fetch, requestAnimationFrame, _renderStub, _patchStub);

// ── Fixture: shaped /api/player-team-boxscore payload ────────────────────
function group(pos, cols, players) {
  return { pos, columns: cols, players };
}
const QB_COLS = [
  { key: 'cmp_att', label: 'C/A' }, { key: 'pass_yds', label: 'Pass Yds' },
  { key: 'pass_td', label: 'Pass TD' }, { key: 'pass_int', label: 'INT' },
];
const RB_COLS = [
  { key: 'rush_att', label: 'Att' }, { key: 'rush_yds', label: 'Ru Yds' },
  { key: 'rush_td', label: 'Ru TD' }, { key: 'rec', label: 'Rec' },
  { key: 'fum_lost', label: 'Fum' }, // all-null in fixture: must be dropped
];
// Montgomery (3.0 FP) must sort below Gibbs (16.2); Knight has no data at all.
const DET_RB = [
  { id: '2', name: 'J. Gibbs', cells: { rush_att: 14, rush_yds: 72, rush_td: 1, rec: 3 } },
  { id: '6', name: 'D. Montgomery', cells: { rush_att: 8, rush_yds: 20, rush_td: 0, rec: 1 } },
  { id: '7', name: 'Z. Knight', cells: {} },
];
const LIVE = {
  available: true, started: true, status: 'live',
  quarter: '3', clock: '4:32', view_team: 'DET',
  home: { team: 'GB', pts: 17 }, away: { team: 'DET', pts: 24 },
  teams: {
    DET: { team: 'DET', groups: [
      group('QB', QB_COLS, [{ id: '1', name: 'J. Goff', cells: { cmp_att: '18/26', pass_yds: 214, pass_td: 2, pass_int: 0 } }]),
      group('RB', RB_COLS, DET_RB),
      group('K', [{ key: 'fg', label: 'FG' }], [{ id: '3', name: 'J. Bates', cells: { fg: '1/1' } }]),
      group('DEF', [
        { key: 'sacks', label: 'Sacks' }, { key: 'def_int', label: 'INT' },
        { key: 'pts_allow', label: 'PA' }, { key: 'yds_allow', label: 'YA' },
      ], [{ id: '', name: 'DET Defense', cells: { sacks: 3, def_int: 1, pts_allow: 17, yds_allow: 328 } }]),
    ] },
    GB: { team: 'GB', groups: [
      group('QB', QB_COLS, [{ id: '4', name: 'J. Love', cells: { cmp_att: '16/24', pass_yds: 198, pass_td: 1, pass_int: 1 } }]),
      group('WR', [{ key: 'rec', label: 'Rec' }, { key: 'rec_yds', label: 'Yds' }, { key: 'rec_td', label: 'TD' }],
        [{ id: '5', name: 'C. Watson', cells: { rec: 5, rec_yds: 76, rec_td: 1 } }]),
    ] },
  },
  team_stats: [
    { key: 'totalYards', label: 'Total yards', kind: 'counting', away: '498', home: '328', away_num: 498, home_num: 328 },
    { key: 'yardsPerPlay', label: 'Yards per play', kind: 'rate', away: '7.5', home: '5.2', away_num: 7.5, home_num: 5.2 },
    { key: 'turnovers', label: 'Turnovers', kind: 'lower', away: '1', home: '2', away_num: 1, home_num: 2 },
    { key: 'possessionTime', label: 'Time of possession', kind: 'counting', away: '37:05', home: '22:55', away_num: 2225, home_num: 1375 },
  ],
};

const ok = (data) => Promise.resolve({ ok: true, json: () => Promise.resolve(data) });
const tick = () => new Promise((r) => setTimeout(r, 10));

// ── 1. Live game: renders, defaults to view_team, all position groups ────
fetchImpl = () => ok(LIVE);
api._openBoxScore('20240905_DET@GB');
await tick(); await tick();

let sheet = api._getSheet();
assert.ok(sheet && sheet.data, 'sheet should hold fetched data');
assert.equal(sheet.team, 'DET', 'defaults to payload view_team');
let els = api._getEls();
assert.equal(els.title.textContent, 'DET @ GB');
assert.match(els.sub.textContent, /Q3/, 'status line shows quarter');
let html = els.body.innerHTML;
assert.match(html, /J\. Goff/, 'QB row rendered');
assert.match(html, /J\. Gibbs/, 'RB row rendered');
assert.ok(html.includes('J. Bates'), 'K group rendered');
assert.ok(html.includes('Kickers'), 'K group title rendered');
assert.ok(html.includes('DET Defense'), 'DEF group rendered');
assert.ok(html.includes('Defense'), 'DEF group title rendered');
// K FP: 1 made FG at 3 pts = 3.0, shown as the row FP and the group total.
assert.ok(html.includes('3.0 FP'), 'K group header shows 3.0 FP (1 FG made)');
// DEF FP: ONE team-unit row, 3 sacks at 1 pt + 1 INT at 2 pts = 5.0
// group total; PA (17) and YA (328) render as cells but stay unscored.
assert.ok(html.includes('5.0 FP'), 'DEF group header shows 5.0 FP (3 sacks + 1 INT)');
assert.equal((html.match(/data-pname="DET Defense"/g) || []).length, 1, 'exactly one team defense row');
assert.ok(html.includes('>328</td>'), 'DEF team row shows yards allowed');
assert.ok(html.includes('data-box-team="DET"'), 'team toggle has DET');
assert.ok(html.includes('data-box-team="GB"'), 'team toggle has GB');
assert.match(html, /is-on[^>]*data-box-team="DET"|data-box-team="DET"[^>]*is-on/, 'DET toggle active');

// ── 1b. Fantasy points column: values, sorting, empty-row drop ──────────
assert.ok(html.includes('<th scope="col" class="rz-bs-fp"'), 'FP header column rendered');
assert.ok(html.includes('>16.6</td>'), 'Goff FP = 16.6 PPR (214/25 + 2*4)');
assert.ok(html.includes('>16.2</td>'), 'Gibbs FP = 16.2 PPR (7.2 + 6 + 3)');
assert.ok(html.indexOf('J. Gibbs') < html.indexOf('D. Montgomery'),
  'rows sort by FP descending within the group');
assert.ok(!html.includes('Z. Knight'), 'all-dash rows are dropped');
assert.ok(html.includes('16.6 FP'), 'QB group header shows combined FP');
assert.ok(html.includes('19.2 FP'), 'RB group header shows combined FP (16.2 + 3.0)');
assert.ok(html.includes('rz-bs-fp is-lead'), 'group FP leader gets the lead class');
assert.ok(!html.includes('>Fum</th>'), 'all-dash columns are dropped');

// ── 1c. Shared stat-slot grid: widest groups set the 4-slot grid ────────
// QB/RB and the 4-column DEF team row fill all 4 slots; the 1-column K
// group pads 3 slots (3 header pads + 3 body pads = 6 pad markers).
assert.equal((html.match(/rz-bs-pad/g) || []).length, 6,
  'narrow K group pads to the shared 4-slot grid');
assert.ok(html.includes('min-width:384px'), 'table min-width uses the shared slot count (176 + 52*4)');

// ── 2. Team toggle swaps tables ──────────────────────────────────────────
const sheetEl = appended.find((el) => el.className.includes('rz-bs-sheet'));
assert.ok(sheetEl, 'sheet element mounted on body');
sheetEl._fire('click', {
  target: { closest: (sel) => (sel === '[data-box-team]'
    ? { getAttribute: () => 'GB' } : null) },
});
els = api._getEls();
html = els.body.innerHTML;
assert.equal(api._getSheet().team, 'GB', 'toggle switches selected team');
assert.match(html, /J\. Love/, 'GB players render after toggle');
assert.ok(!html.includes('J. Goff'), 'DET players gone after toggle');
// GB's WR group has only 3 stat columns: it pads one empty slot (header
// + the single body row) so its FP column lands at the QB group's x.
assert.equal((html.match(/rz-bs-pad/g) || []).length, 2,
  'narrower WR group pads to the shared 4-slot grid');
assert.ok(html.includes('min-width:384px'), 'padded table keeps the shared min-width');

// ── 2b. TEAM toggle state swaps in the team-stats comparison ────────────
sheetEl._fire('click', {
  target: { closest: (sel) => (sel === '[data-box-team]'
    ? { getAttribute: () => 'TEAM' } : null) },
});
els = api._getEls();
html = els.body.innerHTML;
assert.equal(api._getSheet().team, 'TEAM', 'TEAM toggle state persists (not reset to a team)');
assert.ok(html.includes('data-box-team="TEAM"'), 'toggle carries the TEAM button');
assert.match(html, /is-on[^>]*data-box-team="TEAM"|data-box-team="TEAM"[^>]*is-on/, 'TEAM toggle active');
assert.ok(html.includes('rz-bs-teamcmp'), 'comparison table rendered');
assert.ok(html.includes('Total yards'), 'comparison stat label centered row');
assert.ok(html.includes('>498</td>'), 'away value rendered');
assert.ok(html.includes('>328</td>'), 'home value rendered');
assert.ok(!html.includes('J. Love'), 'player tables swapped out in TEAM state');
// Bars: counting rows only (total yards + possession), share-based widths.
assert.equal((html.match(/rz-bs-teamcmp-bar/g) || []).length, 2, 'bars only on counting rows');
assert.ok(html.includes('width:60.3%'), 'away total-yards bar = 498/(498+328) share');
assert.ok(html.includes('width:39.7%'), 'home total-yards bar = 328/(498+328) share');
assert.ok(html.includes('rz-bs-teamcmp-fill-a is-lead'), 'leader bar gets the lead class');
// Lower-is-better: DET's 1 turnover beats GB's 2, so the away value leads.
const toRow = html.split('Turnovers')[0].split('<tr>').pop();
assert.ok(toRow.includes('is-lead'), 'turnovers leader flips to the lower value');
// Toggle back to a team restores the player tables.
sheetEl._fire('click', {
  target: { closest: (sel) => (sel === '[data-box-team]'
    ? { getAttribute: () => 'GB' } : null) },
});
html = api._getEls().body.innerHTML;
assert.match(html, /J\. Love/, 'player tables return after toggling back');
assert.ok(!html.includes('rz-bs-teamcmp'), 'comparison table gone after toggling back');

// ── 3. Player rows tap through to the player modal ───────────────────────
let modalArgs = null;
window.openPlayerModal = (pid, name, opts) => { modalArgs = { pid, name, opts }; };
sheetEl._fire('click', {
  target: { closest: (sel) => (sel === '[data-pid]'
    ? { getAttribute: (k) => (k === 'data-pid' ? '4' : 'J. Love') } : null) },
});
assert.deepEqual(modalArgs, { pid: '4', name: 'J. Love', opts: { tab: 'live' } });

// ── 4. Pregame: message, no tables ───────────────────────────────────────
fetchImpl = () => ok({
  available: true, started: false, status: 'scheduled',
  message: 'Box score available once the game begins.',
  home: { team: 'KC', pts: null }, away: { team: 'BUF', pts: null }, teams: {},
});
api._openBoxScore('20240906_BUF@KC');
await tick(); await tick();
els = api._getEls();
assert.match(els.body.innerHTML, /once the game begins/, 'pregame message shown');
assert.match(els.sub.textContent, /Not started/, 'pregame status line');

// ── 5. Error + retry ─────────────────────────────────────────────────────
fetchImpl = () => Promise.reject(new Error('boom'));
api._openBoxScore('20240905_DET@GB');
await tick(); await tick();
els = api._getEls();
assert.match(els.body.innerHTML, /Try again/, 'error state offers retry');
fetchImpl = () => ok(LIVE);
api._getEls().sheet._fire('click', {
  target: { closest: (sel) => (sel === '[data-box-retry]' ? {} : null) },
});
await tick(); await tick();
assert.ok(api._getSheet().data, 'retry refetches and renders');

// ── 6. Close removes the sheet ───────────────────────────────────────────
api._closeBoxScore();
assert.equal(api._getSheet(), null, 'sheet state cleared');
assert.equal(api._getEls(), null, 'sheet elements cleared');

// ── 7. Pull down to close ────────────────────────────────────────────────
fetchImpl = () => ok(LIVE);
api._openBoxScore('20240905_DET@GB');
await tick(); await tick();
els = api._getEls();
const dragSheet = els.sheet;
const bodyTarget = { closest: () => null };
const headTarget = { closest: (sel) => (sel === '.rz-bs-head' ? {} : null) };
const touch = (y, target) => ({
  touches: [{ clientY: y }], target, cancelable: true, preventDefault() {},
});
// 7a. Body scrolled down: a downward drag scrolls the tables, never drags
// the sheet.
els.body.scrollTop = 50;
dragSheet._fire('touchstart', touch(100, bodyTarget));
dragSheet._fire('touchmove', touch(280, bodyTarget));
dragSheet._fire('touchend', {});
assert.ok(api._getSheet(), 'sheet stays open when dragging a scrolled body');
assert.ok(!dragSheet.style.transform, 'sheet does not move when body is scrolled');
// 7b. Body at top, short pull: sheet follows the finger, then snaps back.
els.body.scrollTop = 0;
dragSheet._fire('touchstart', touch(100, bodyTarget));
dragSheet._fire('touchmove', touch(150, bodyTarget));
assert.equal(dragSheet.style.transform, 'translateY(50px)', 'sheet follows a top-of-body pull');
dragSheet._fire('touchend', {});
assert.ok(api._getSheet(), 'short pull does not close the sheet');
assert.equal(dragSheet.style.transform, '', 'short pull snaps back');
// 7c. Long pull from the head: closes.
dragSheet._fire('touchstart', touch(100, headTarget));
dragSheet._fire('touchmove', touch(240, headTarget));
assert.equal(dragSheet.style.transform, 'translateY(140px)', 'sheet follows a head pull');
dragSheet._fire('touchend', {});
assert.equal(api._getSheet(), null, 'pull past the threshold closes the sheet');
assert.equal(api._getEls(), null, 'pull-down clears sheet elements');

// ── 8. Scroll preservation: the sheet never touches body overflow ───────
// The background scroll lock belongs to the central br-scroll-lock in
// app.js, which engages off the sheet's DOM presence. The sheet's own
// open path used to set body overflow:hidden synchronously, which made
// the lock misread a body-scrolled page as a window-scrolled one and
// pin it -- shifting the background up by exactly the scroll offset
// for as long as the sheet was open (Playwright-measured: board top
// moved -600px at scroll 600, -1200px at scroll 1200). Open and close
// must now leave body.style.overflow exactly as they found it.
fetchImpl = () => ok(LIVE);
api._openBoxScore('20240905_DET@GB');
await tick(); await tick();
assert.equal(document.body.style.overflow, undefined,
  'open must not set body overflow (the central lock owns it)');
api._closeBoxScore();
assert.equal(document.body.style.overflow, undefined,
  'close must not rewrite body overflow either');

// ── 9. Deferred poll paints flush exactly once on close ─────────────────
api._openBoxScore('20240905_DET@GB');
await tick(); await tick();
// A poll landed while the sheet was open and deferred a partial patch.
api._setDeferred(true, false);
api._closeBoxScore();
assert.equal(patchCalls, 1, 'deferred partial patch flushes once on close');
assert.equal(renderCalls, 0, 'partial deferral does not escalate to a render');
assert.deepEqual(api._getDeferred(), { patch: false, render: false },
  'deferral flags clear after the flush');
// A deferred full render wins over a partial patch.
api._openBoxScore('20240905_DET@GB');
await tick(); await tick();
api._setDeferred(true, true);
api._closeBoxScore();
assert.equal(renderCalls, 1, 'deferred render flushes once on close');
assert.equal(patchCalls, 1, 'render flush does not also run a partial patch');
// A close with nothing deferred flushes nothing.
api._openBoxScore('20240905_DET@GB');
await tick(); await tick();
api._closeBoxScore();
assert.equal(renderCalls, 1, 'clean close runs no render');
assert.equal(patchCalls, 1, 'clean close runs no patch');

console.log('box score harness: all assertions passed');
