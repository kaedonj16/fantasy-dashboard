// Behavioral harness for the ScoreZone Moments rail eligibility gate.
//
// Exercises the REAL shipped rail block (extracted by source from
// static/scorezone.js, not reimplemented): _momentMediaHtml +
// _momentsRailHtml, run against fixture feed events.
//
// The rule under test (Kaedon, 2026-11-30): any play with a video is a
// Moment. The rail used to also require a TD, 4+ points, or a turnover;
// that play-size gate is gone. Scope filtering (_eventMatches) and the
// clip-fields requirement stay.
//
// Run: node tests/scorezone_moments_any_clip_harness.mjs (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'scorezone.js'), 'utf8');

const start = SRC.indexOf('function _momentMediaHtml');
const end = SRC.indexOf('function _dynAfterRender');
if (start < 0 || end < 0 || end <= start) {
  throw new Error('could not locate the moments rail block in scorezone.js');
}
const block = SRC.slice(start, end);

// Run the real rail builder against a fixture feed. Dependencies are
// stubbed at the same seams the shipped code uses; _eventMatches is
// stubbed with the My Team branch of the real predicate (the contract
// test in test_scorezone_moments_any_clip.py pins that the rail calls
// the real _eventMatches).
function runRail(feed, opts) {
  opts = opts || {};
  let _activeTab = 'plays';
  let _feed = feed;
  let _openClipSurface = null;
  let _openClipKey = null;
  let _momentsCollapsed = !!opts.collapsed;
  const _esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
  const _n = (x) => parseFloat(x || 0) || 0;
  const _fmtFantasyDelta = (n) => (n > 0 ? '+' : '') + Number(n).toFixed(1);
  const _eid = (ev) => String(ev.playId || '');
  const _clipFrameHtml = () => '';
  const _eventMatches = (ev) => (!opts.myTeamOnly || !!ev.mine);
  // Direct eval: the extracted block declares the real rail functions in
  // this scope and the trailing call runs the real builder.
  return eval(block + '\n_momentsRailHtml();');
}

const CLIP = {
  clipTweetId: 'tw1',
  clipUrl: 'https://x.com/NFL/status/tw1',
  clipVideoUrl: 'https://video.twimg.com/amplify_video/1/vid/avc1/1280x720/v.mp4',
  clipPosterUrl: 'https://pbs.twimg.com/amplify_video_thumb/p.jpg',
};

// An ordinary play: a 10-yard run, 1.0 fantasy point, no TD, no
// turnover language in the description.
function ordinary(over) {
  return Object.assign({
    playId: 'p1', name: 'Bijan Robinson', pid: 'bijan', pos: 'RB',
    nflTeam: 'ATL', kind: 'gain', pts: 1.0,
    desc: 'Robinson runs up the middle for 10 yards',
    mine: false,
  }, over || {});
}

function cardCount(html) {
  return (String(html).match(/data-rail-card=/g) || []).length;
}

// (a) Ordinary play WITH a clip: in the rail now.
let html = runRail([ordinary(CLIP)]);
assert.equal(cardCount(html), 1, 'clipped ordinary play reaches the rail');
assert.ok(html.includes('data-rail-card="p1"'), 'rail card keyed by play id');
assert.ok(html.includes('Bijan Robinson'), 'rail card names the player');

// (a2) Clip still processing (tweet matched, no video/poster yet): the
// tweet id alone qualifies, exactly like the feed's clip contract.
html = runRail([ordinary({
  clipTweetId: 'tw2', clipUrl: 'https://x.com/NFL/status/tw2',
  clipVideoUrl: '', clipPosterUrl: '',
})]);
assert.equal(cardCount(html), 1, 'tweet-only clip (still processing) reaches the rail');

// (b) The same ordinary play WITHOUT a clip: still out.
html = runRail([ordinary({})]);
assert.equal(html, '', 'clipless ordinary play stays out of the rail');

// (b2) Play size alone never qualified a play and still does not: a
// clipless TD is out, just as a clipless ordinary play is.
html = runRail([ordinary({ kind: 'td', pts: 6.0, desc: 'Robinson rushes for a touchdown' })]);
assert.equal(html, '', 'clipless TD stays out of the rail');

// (c) Scope still applies: under My Team, a clipped play that is not
// mine stays out; the same play as mine comes in.
html = runRail([ordinary(Object.assign({}, CLIP, { mine: false }))], { myTeamOnly: true });
assert.equal(html, '', 'clipped play outside My Team scope stays out');
html = runRail([ordinary(Object.assign({}, CLIP, { mine: true }))], { myTeamOnly: true });
assert.equal(cardCount(html), 1, 'clipped play inside My Team scope is in');

// Dedupe by play id and the 10-card cap are unchanged.
const many = [];
for (let i = 0; i < 12; i++) {
  many.push(ordinary(Object.assign({}, CLIP, { playId: 'p' + i, name: 'Player ' + i })));
}
many.push(ordinary(Object.assign({}, CLIP, { playId: 'p0', name: 'Player 0' })));
html = runRail(many);
assert.equal(cardCount(html), 10, 'rail still caps at 10 cards, deduped by play id');

// A negative-points clipped play (a fumble the offense kept, -0.x after
// yardage) renders with its real delta: it is here for its video.
html = runRail([ordinary(Object.assign({}, CLIP, { pts: -1.0, desc: 'Robinson runs for 5 yards' }))]);
assert.equal(cardCount(html), 1, 'negative-point clipped play reaches the rail');
assert.ok(html.includes('-1.0'), 'rail card shows the real (negative) delta');

// Collapsible section (Kaedon, 2026-12-24): expanded by default the
// header is a toggle with aria-expanded=true and the rail renders;
// collapsed the header stays (aria-expanded=false, count shown) and
// no rail cards render at all.
html = runRail([ordinary(CLIP)]);
assert.ok(html.includes('data-moments-toggle'), 'expanded rail header is the toggle');
assert.ok(html.includes('aria-expanded="true"'), 'expanded header reports aria-expanded=true');
assert.ok(html.includes('rz-moments-rail-count">1<'), 'expanded header shows the moment count');
html = runRail([ordinary(CLIP)], { collapsed: true });
assert.ok(html.includes('data-moments-toggle'), 'collapsed rail still renders the header toggle');
assert.ok(html.includes('aria-expanded="false"'), 'collapsed header reports aria-expanded=false');
assert.ok(html.includes('is-collapsed'), 'collapsed wrap carries is-collapsed');
assert.ok(html.includes('rz-moments-rail-count">1<'), 'collapsed header shows the moment count');
assert.equal(cardCount(html), 0, 'collapsed rail renders no cards');
assert.ok(!html.includes('rz-moments-rail has-grown') && !html.includes('<div class="rz-moments-rail">'), 'collapsed rail renders no rail row');

console.log('moments any-clip harness: all assertions passed');
