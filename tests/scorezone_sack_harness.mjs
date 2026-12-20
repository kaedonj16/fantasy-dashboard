// Behavioral harness for ScoreZone QB sack cleanup + scoring.
//
// A Caleb Williams sack rendered the raw booth line ("(Shotgun)
// C.Williams sacked at BUF 25 for -8 yards (sack split by D.Walker and
// T.Parker).") and scored 0. Kaedon 2026-12-20: clean text (no formation,
// no sacker credit) and negative points -- he lost yards. This exercises
// the REAL shipped _lineToPts, _sackYdsFromText and _improvePlayDesc
// (extracted by source, not reimplemented).
//
// Run: node tests/scorezone_sack_harness.mjs   (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'scorezone.js'), 'utf8');

// ── _lineToPts ──────────────────────────────────────────────────────────
{
  const start = SRC.indexOf('function _n(x)');
  const end = SRC.indexOf('function _scoringForPid');
  if (start < 0 || end < 0 || end <= start) throw new Error('scoring helpers not found');
  const block = SRC.slice(start, end);
  function _fgRate() { throw new Error('_fgRate should not be called here'); }
  // eslint-disable-next-line no-eval
  eval(block + '\n;globalThis.__lineToPts = _lineToPts;');
  const _lineToPts = globalThis.__lineToPts;
  const SCORING = { rush_yd: 0.1, pass_yd: 0.04, fum_lost: -2 };

  // -8 sack yards at the rush_yd rate = -0.8.
  assert.equal(_lineToPts({ sack_yds: -8 }, SCORING), -0.8);
  // Stacks with a lost fumble on the same sack: -0.7 + -2 = -2.7.
  assert.ok(Math.abs(_lineToPts({ sack_yds: -7, fum_lost: 1 }, SCORING) - -2.7) < 1e-9);
  // Sack yards never touch passing/rushing totals.
  assert.ok(Math.abs(_lineToPts({ sack_yds: -8, pass_yds: 361, rush_yds: 48 }, SCORING)
    - (361 * 0.04 + 48 * 0.1 - 0.8)) < 1e-9);
  // A league with no rush_yd rate scores the sack at 0.
  assert.equal(_lineToPts({ sack_yds: -8 }, { pass_yd: 0.04 }), 0);
  // No-gain sack scores 0.
  assert.equal(_lineToPts({ sack_yds: 0 }, SCORING), 0);
}

// ── _sackYdsFromText + _improvePlayDesc ─────────────────────────────────
{
  const start = SRC.indexOf('function _selectPrimaryActor');
  const end = SRC.indexOf('function _rebuildCumulativeStats');
  if (start < 0 || end < 0 || end <= start) throw new Error('desc helpers not found');
  const block = SRC.slice(start, end);
  function _describe() { throw new Error('_describe should not be called here'); }
  globalThis._describe = _describe;
  // eslint-disable-next-line no-eval
  eval(block + '\n;globalThis.__desc = _improvePlayDesc; globalThis.__sackYds = _sackYdsFromText;');
  const desc = globalThis.__desc;
  const sackYds = globalThis.__sackYds;

  const RAW = '(Shotgun) C.Williams sacked at BUF 25 for -8 yards (sack split by D.Walker and T.Parker).';
  assert.equal(sackYds(RAW), -8);
  assert.equal(sackYds('J.Allen sacked at NYJ 30 for a loss of 9 yards (Q.Williams).'), -9);
  assert.equal(sackYds('J.Allen sacked at NYJ 30 for no gain (Q.Williams).'), 0);
  assert.equal(sackYds('C.Williams pass incomplete deep left.'), 0);

  const qb = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { sack_yds: -8 } };
  // Clean text from the structured line: no formation, no spot, no sacker.
  assert.equal(desc(qb, [qb], RAW), 'Sacked for a loss of 8 yards');
  // Stored plays with an empty line still clean up from the booth text.
  const stored = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: {} };
  assert.equal(desc(stored, [stored], RAW), 'Sacked for a loss of 8 yards');
  // No-gain sack.
  const noGain = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { sack_yds: 0 } };
  assert.equal(desc(noGain, [noGain], 'C.Williams sacked at BUF 25 for no gain.'), 'Sacked for no gain');
  // A sack-fumble names both halves of the play (its points carry both).
  const fum = { pid: 'qb1', name: 'Drake Maye', pos: 'QB', line: { sack_yds: -7, fum_lost: 1 } };
  assert.equal(desc(fum, [fum], ''), 'Sacked · fumble lost');
  const fumOnly = { pid: 'qb1', name: 'Drake Maye', pos: 'QB', line: { fum_lost: 1 } };
  assert.equal(desc(fumOnly, [fumOnly], ''), 'Fumble lost');
  // The DEF sack description is untouched.
  const dst = { pid: 'def1', name: 'Buffalo DEF', pos: 'DEF', line: { sacks: 1 } };
  assert.equal(desc(dst, [dst, qb], RAW), 'Sack of Caleb Williams');
  // Non-sack QB plays keep their existing descriptions.
  const scramble = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { carries: 1, rush_yds: 12 } };
  assert.equal(desc(scramble, [scramble], ''), '12-yard scramble');

  // ── Same-class fixes from the follow-up sweep ──────────────────────────
  // Losses on ordinary plays name the loss instead of a bare "Run".
  const stuffed = { pid: 'rb1', name: 'DAndre Swift', pos: 'RB', line: { carries: 1, rush_yds: -3 } };
  assert.equal(desc(stuffed, [stuffed], ''), 'Is stuffed for a loss of 3 yards');
  const scrLoss = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { carries: 1, rush_yds: -2 } };
  assert.equal(desc(scrLoss, [scrLoss], ''), 'Scramble for a loss of 2 yards');
  const kneel = { pid: 'qb1', name: 'Jalen Hurts', pos: 'QB', line: { carries: 1, rush_yds: -1 } };
  assert.equal(desc(kneel, [kneel], 'J.Hurts kneels to PHI 40 for -1 yard.'), 'Kneels for a loss of 1 yard');
  const noGainRun = { pid: 'rb1', name: 'DAndre Swift', pos: 'RB', line: { carries: 1, rush_yds: 0 } };
  assert.equal(desc(noGainRun, [noGainRun], ''), 'Run for no gain');

  // Incompletion with no resolved target: "Pass incomplete", never raw.
  const incomp = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { pass_att: 1 } };
  assert.equal(desc(incomp, [incomp], '(Shotgun) C.Williams pass incomplete deep left.'), 'Pass incomplete');
  // Negative completion with the receiver unresolved.
  const negComp = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { pass_yds: -3, pass_att: 1, pass_cmp: 1 } };
  assert.equal(desc(negComp, [negComp], ''), 'Completed pass for a loss of 3 yards');
  // Positive completion with the receiver unresolved.
  const comp = { pid: 'qb1', name: 'Caleb Williams', pos: 'QB', line: { pass_yds: 12, pass_att: 1, pass_cmp: 1 } };
  assert.equal(desc(comp, [comp], ''), 'Completes a pass for 12 yards');
  // Spike.
  const spike = { pid: 'qb1', name: 'Jalen Hurts', pos: 'QB', line: {} };
  assert.equal(desc(spike, [spike], 'J.Hurts spiked the ball to stop the clock.'), 'Spiked to stop the clock');

  // Blocked kicks read "blocked", from the line or from stored raw text.
  const blk = { pid: 'k1', name: 'Cairo Santos', pos: 'K', line: { fgmiss: 1, fgmiss_yds: 47, fg_blocked: 1 } };
  assert.equal(desc(blk, [blk], ''), '47-yard field goal blocked');
  const blkStored = { pid: 'k1', name: 'Cairo Santos', pos: 'K', line: {} };
  assert.equal(desc(blkStored, [blkStored], 'C.Santos 47 yard field goal is BLOCKED (D.Walker).'), '47-yard field goal blocked');
  const xpBlk = { pid: 'k1', name: 'Cairo Santos', pos: 'K', line: {} };
  assert.equal(desc(xpBlk, [xpBlk], 'C.Santos extra point is BLOCKED (D.Walker).'), 'Extra point blocked');
  // An ordinary miss still reads as a miss.
  const miss = { pid: 'k1', name: 'Cairo Santos', pos: 'K', line: { fgmiss: 1, fgmiss_yds: 47 } };
  assert.equal(desc(miss, [miss], 'C.Santos 47 yard field goal is NO GOOD.'), 'Misses a 47-yard field goal');
}

console.log('scorezone sack harness: CHECKS PASSED');
