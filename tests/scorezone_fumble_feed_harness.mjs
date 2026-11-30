// Behavioral harness for ScoreZone feed fumble handling.
//
// A lost fumble used to kind as 'gain'/'target', describe as the run or
// catch that preceded it, and headline whoever the generic hierarchy
// picked. This exercises the REAL shipped _selectPrimaryActor and
// _improvePlayDesc (extracted by source, not reimplemented).
//
// Run: node tests/scorezone_fumble_feed_harness.mjs   (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'scorezone.js'), 'utf8');

const start = SRC.indexOf('function _selectPrimaryActor');
const end = SRC.indexOf('function _rebuildCumulativeStats');
if (start < 0 || end < 0 || end <= start) {
  throw new Error('could not locate actor/desc helpers in scorezone.js');
}
const block = SRC.slice(start, end);
// _improvePlayDesc's fallback calls _describe; the fumble branches return
// before it, so stub it loudly in case a case ever reaches it.
// eslint-disable-next-line no-eval
eval(block + '\n;globalThis.__pick = _selectPrimaryActor; globalThis.__desc = _improvePlayDesc;');
const pick = globalThis.__pick;
const desc = globalThis.__desc;
function _describe() { throw new Error('_describe should not be called here'); }
globalThis._describe = _describe;

// The fumbler headlines a lost fumble, ahead of the receiver hierarchy.
const contribs = [
  { pid: 'wr1', name: 'Receiver', pos: 'WR', line: { rec: 1, rec_yds: 14 } },
  { pid: 'rb1', name: 'Runner', pos: 'RB', line: { carries: 1, rush_yds: 9, fum_lost: 1 } },
];
assert.equal(pick(contribs).pid, 'rb1');

// Descriptions name the fumble, not just the gain that preceded it.
assert.equal(
  desc({ pid: 'rb1', pos: 'RB', line: { carries: 1, rush_yds: 9, fum_lost: 1 } }, contribs, ''),
  '9-yard run · fumble lost'
);
assert.equal(
  desc({ pid: 'wr1', pos: 'WR', line: { rec: 1, rec_yds: 14, fum_lost: 1 } }, contribs, ''),
  'Fumble lost on reception'
);
// A sack-fumble QB has no yardage line at all: still "Fumble lost".
assert.equal(
  desc({ pid: 'qb1', pos: 'QB', line: { fum_lost: 1 } }, contribs, ''),
  'Fumble lost'
);

// Non-fumble plays keep their existing descriptions.
assert.equal(
  desc({ pid: 'rb1', pos: 'RB', line: { carries: 1, rush_yds: 9 } }, contribs, ''),
  '9-yard run'
);

console.log('scorezone fumble feed harness: all assertions passed');
