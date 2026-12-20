// Behavioral harness for ScoreZone safety modeling + special-teams text.
//
// A safety was not modeled anywhere: the DST got nothing, the ball
// carrier's card hid it behind a bare "Run", and the as-of score walk
// explicitly distrusted any game containing one. Special-teams cards
// meanwhile printed the raw booth line verbatim. This exercises the REAL
// shipped _lineToPts, _improvePlayDesc and _playNflPoints (extracted by
// source, not reimplemented); the special-teams desc synthesis is
// covered by source contracts in the pytest file.
//
// Run: node tests/scorezone_safety_harness.mjs   (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'scorezone.js'), 'utf8');

// ── _lineToPts: def_safety at the league's safety rate ──────────────────
{
  const start = SRC.indexOf('function _n(x)');
  const end = SRC.indexOf('function _scoringForPid');
  if (start < 0 || end < 0 || end <= start) throw new Error('scoring helpers not found');
  const block = SRC.slice(start, end);
  function _fgRate() { throw new Error('_fgRate should not be called here'); }
  // eslint-disable-next-line no-eval
  eval(block + '\n;globalThis.__lineToPts = _lineToPts;');
  const _lineToPts = globalThis.__lineToPts;

  assert.equal(_lineToPts({ def_safety: 1 }, { safety: 2 }), 2);   // Sleeper key
  assert.equal(_lineToPts({ def_safety: 1 }, { safe: 2 }), 2);     // modal-default key
  assert.equal(_lineToPts({ def_safety: 1 }, {}), 0);              // unrated league
  assert.equal(_lineToPts({ def_safety: 1, sacks: 2 }, { safety: 2, sack: 1 }), 4);
}

// ── _improvePlayDesc: safety wording on every affected card ─────────────
{
  const start = SRC.indexOf('function _selectPrimaryActor');
  const end = SRC.indexOf('function _rebuildCumulativeStats');
  if (start < 0 || end < 0 || end <= start) throw new Error('desc helpers not found');
  const block = SRC.slice(start, end);
  function _describe() { throw new Error('_describe should not be called here'); }
  globalThis._describe = _describe;
  // eslint-disable-next-line no-eval
  eval(block + '\n;globalThis.__desc = _improvePlayDesc;');
  const desc = globalThis.__desc;

  const dst = { pid: 'def1', name: 'Buffalo DEF', pos: 'DEF', line: { def_safety: 1 } };
  assert.equal(desc(dst, [dst], ''), 'Safety');
  const rb = { pid: 'rb1', name: 'DAndre Swift', pos: 'RB', line: { carries: 1, rush_yds: -2 } };
  assert.equal(
    desc(rb, [rb], 'D.Swift up the middle tackled in End Zone for -2 yards, SAFETY.'),
    'Tackled in the end zone · Safety');
  const qb = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { sack_yds: -10 } };
  assert.equal(
    desc(qb, [qb], 'C.Williams sacked in End Zone for -10 yards, SAFETY.'),
    'Sacked in the end zone · Safety');
  // A plain stuffed run still reads as a stuff, not a safety.
  assert.equal(desc(rb, [rb], 'D.Swift up the middle for -2 yards (T.Parker).'),
    'Is stuffed for a loss of 2 yards');
}

// ── _playNflPoints: the as-of walk credits the defense 2 ────────────────
{
  const start = SRC.indexOf('function _playNflPoints');
  const end = SRC.indexOf('function _asOfScoreMap');
  if (start < 0 || end < 0 || end <= start) throw new Error('_playNflPoints not found');
  const block = SRC.slice(start, end);
  function _n(x) { var n = parseFloat(x); return isNaN(n) ? 0 : n; }
  globalThis._n = _n;
  // eslint-disable-next-line no-eval
  eval(block + '\n;globalThis.__nflPts = _playNflPoints;');
  const nflPts = globalThis.__nflPts;

  const rows = [
    { team: 'CHI', stat_line: { rush_yds: -2, carries: 1 }, play_state: 'VALID' },
    { team: 'BUF', stat_line: { def_safety: 1 }, play_state: 'VALID' },
    { team: 'CHI', stat_line: { pass_td: 1 }, is_td: true, play_state: 'VALID' },
    { team: 'CHI', stat_line: { xpm: 1 }, play_state: 'VALID' },
  ];
  assert.deepEqual(nflPts(rows), { BUF: 2, CHI: 7 });
}

console.log('scorezone safety harness: CHECKS PASSED');
