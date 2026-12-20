// Behavioral harness for the Director scoring-play detection change:
// a safety now counts as a scoring play for the interrupt, because the
// defending DST's def_safety row marks a real score (2 NFL points).
// Exercises the REAL shipped _dirScoringSeqs (extracted by source).
//
// Run: node tests/scorezone_director_hysteresis_harness.mjs   (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'scorezone.js'), 'utf8');

function extract(name) {
  const marker = `function ${name}(`;
  const at = SRC.indexOf(marker);
  if (at < 0) throw new Error(`function ${name} not found in scorezone.js`);
  let depth = 0;
  for (let j = SRC.indexOf('{', at); j < SRC.length; j++) {
    if (SRC[j] === '{') depth++;
    else if (SRC[j] === '}' && --depth === 0) return SRC.slice(at, j + 1);
  }
  throw new Error(`unbalanced braces extracting ${name}`);
}

const factory = new Function(`
  var _state = {};
  ${extract('_dirScoringSeqs')}
  return { _dirScoringSeqs, setState(s) { _state = s; } };
`);
const D = factory();

D.setState({
  pbp_by_game: {
    g1: [
      { seq: 10, stat_line: { rush_yds: 4, carries: 1 } },
      { seq: 22, stat_line: { def_safety: 1 } },
      { seq: 30, stat_line: { rush_yds: -1, carries: 1 } },
    ],
    g2: [
      { seq: 5, stat_line: { pass_yds: 12 } },
      { seq: 9, stat_line: { fg_made: 1 } },
    ],
    g3: [{ seq: 7, stat_line: { rec_yds: 8, rec: 1 } }],
  },
});
const seqs = D._dirScoringSeqs();
assert.equal(seqs.g1, 22, 'the safety seq is the game\'s latest scoring seq');
assert.equal(seqs.g2, 9, 'made FG still detected');
assert.equal(seqs.g3, -1, 'no scoring play, no seq');

console.log('scorezone director hysteresis harness: CHECKS PASSED');
