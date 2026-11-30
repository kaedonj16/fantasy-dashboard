// Behavioral harness for ScoreZone Director's relevance/drive logic.
//
// Extracts the shipped Director functions from static/scorezone.js by source
// and evaluates them against stubbed module state (the same pattern as
// scorezone_clock_harness.mjs). Exercises _dirScoreLineup priority order,
// situation multipliers, fantasy-clutch boost, Follow scoring, drive keys,
// scoring-play detection, and cross-league starter counts. No values are
// reimplemented here: the assertions run the real functions.
//
// Run: node tests/scorezone_director_harness.mjs   (exit 0 = pass)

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

const fnNames = [
  '_dirMarginLabel', '_dirLeagueCounts', '_dirScoreLineup',
  '_dirScoreFollow', '_dirDriveKey', '_dirScoringSeqs',
];
const fnSrc = fnNames.map(extract).join('\n');
const consts = ['_DIR_CLOSE_MARGIN', '_DIR_CLUTCH_MARGIN'].map((n) => {
  const m = SRC.match(new RegExp(`var ${n} = [^;]+;`));
  if (!m) throw new Error(`const ${n} not found`);
  return m[0];
}).join('\n');

const factory = new Function(`
  var _state = {};
  var _dir = { watchlist: null };
  var _myRids = new Set();
  function _isMyRid(rid) { return _myRids.has(String(rid)); }
  function _canonTeam(t) {
    t = String(t || '').trim().toUpperCase();
    if (t === 'WSH') return 'WAS';
    if (t === 'JAC') return 'JAX';
    if (t === 'LA') return 'LAR';
    return t;
  }
  function _shortName(full) {
    var parts = String(full || '').trim().split(/\\s+/);
    return parts.length > 1 ? parts[0][0] + '. ' + parts.slice(1).join(' ') : String(full || '');
  }
  var _gamesById = {};
  function _nflGameInfo(gid) { return _gamesById[gid] || null; }
  function _dirLoadWatchlist() {}
  ${consts}
  ${fnSrc}
  return {
    _dirMarginLabel, _dirLeagueCounts, _dirScoreLineup, _dirScoreFollow,
    _dirDriveKey, _dirScoringSeqs,
    setState(s) { _state = s; },
    setMyRids(ids) { _myRids = new Set(ids.map(String)); },
    setGames(g) { _gamesById = g; },
    setWatchlist(pids) { _dir.watchlist = pids === null ? null : new Set(pids); },
  };
`);
const D = factory();

// ── Margin labels ──────────────────────────────────────────────────────────
assert.equal(D._dirMarginLabel(0), 'tied matchup');
assert.equal(D._dirMarginLabel(3.26), 'up 3.3');
assert.equal(D._dirMarginLabel(-12), 'down 12.0');

// ── League counts: only my rosters, starters only ─────────────────────────
D.setMyRids(['r1', 'r2']);
D.setState({
  rosters: [
    { roster_id: 'r1', starters: ['pA', 'pB'], players: ['pA', 'pB', 'pC'] },
    { roster_id: 'r2', starters: ['pA'], players: ['pA', 'pD'] },
    { roster_id: 'rX', starters: ['pA', 'pZ'], players: ['pA', 'pZ'] },
  ],
});
const counts = D._dirLeagueCounts();
assert.equal(counts.pA, 2, 'pA starts for me in two leagues');
assert.equal(counts.pB, 1);
assert.equal(counts.pZ, undefined, 'opponent roster never counts');

// ── Lineup priority with no situation (nobody on the field) ───────────────
// One game g1 (BUF home). Players all belong to g1.
function lineupState() {
  D.setState({
    player_info: {
      myClose:  { name: 'Josh Allen',    pos: 'QB', team: 'BUF', game_id: 'g1' },
      oppP:     { name: 'Tyreek Hill',   pos: 'WR', team: 'MIA', game_id: 'g1' },
      myBlow:   { name: 'Saquon Barkley', pos: 'RB', team: 'PHI', game_id: 'g1' },
      myBench:  { name: 'Bench Guy',     pos: 'WR', team: 'BUF', game_id: 'g1' },
    },
    rosters: [], pbp_by_game: {},
  });
}
const noSit = { poss: '', rz: false, diff: 3, quarter: 2, clockSecs: 500 };
const ctxClose = [{ margin: 2.0, myStarters: ['myClose'], oppStarters: [], myBench: [], myLeft: 5, oppLeft: 5 }];
const ctxOpp   = [{ margin: 2.0, myStarters: [], oppStarters: ['oppP'], myBench: [], myLeft: 5, oppLeft: 5 }];
const ctxBlow  = [{ margin: 45.0, myStarters: ['myBlow'], oppStarters: [], myBench: [], myLeft: 5, oppLeft: 5 }];
const ctxBench = [{ margin: 2.0, myStarters: [], oppStarters: [], myBench: ['myBench'], myLeft: 5, oppLeft: 5 }];
lineupState();
const sClose = D._dirScoreLineup('g1', noSit, ctxClose, {}, false).score;
const sOpp   = D._dirScoreLineup('g1', noSit, ctxOpp, {}, false).score;
const sBlow  = D._dirScoreLineup('g1', noSit, ctxBlow, {}, false).score;
const sBench = D._dirScoreLineup('g1', noSit, ctxBench, {}, false).score;
assert.ok(sClose > sOpp && sOpp > sBlow && sBlow > sBench,
  `priority order close(${sClose}) > opp(${sOpp}) > blowout(${sBlow}) > bench(${sBench})`);

// Cross-league count weighs more: same starter on 3 rosters beats 1.
lineupState();
const sX1 = D._dirScoreLineup('g1', noSit, ctxClose, { myClose: 1 }, false).score;
const sX3 = D._dirScoreLineup('g1', noSit, ctxClose, { myClose: 3 }, false).score;
assert.ok(sX3 > sX1, 'league count multiplier applies');

// Situation: has the ball beats idle; red zone beats merely on the field.
lineupState();
const sitBall = { poss: 'BUF', rz: false, diff: 3, quarter: 2, clockSecs: 500 };
const sitRz   = { poss: 'BUF', rz: true,  diff: 3, quarter: 2, clockSecs: 500 };
const sBall = D._dirScoreLineup('g1', sitBall, ctxClose, {}, false).score;
const sRz   = D._dirScoreLineup('g1', sitRz, ctxClose, {}, false).score;
assert.ok(sBall > sClose && sRz > sBall, 'possession and red zone multiply');
assert.match(D._dirScoreLineup('g1', sitRz, ctxClose, {}, false).reason, /red zone/);

// ── Clutch Time: fantasy clutch outranks a close NFL finish ────────────────
lineupState();
D.setGames({ g1: { away: 'MIA', home: 'BUF', away_pts: 20, home_pts: 27 } });
const ctxLast = [{ margin: -6.4, myStarters: ['myClose'], oppStarters: [], myBench: [], myLeft: 1, oppLeft: 4 }];
const sitQ4 = { poss: '', rz: false, diff: 7, quarter: 4, clockSecs: 240 };
const clutchFantasy = D._dirScoreLineup('g1', sitQ4, ctxLast, {}, true);
assert.ok(clutchFantasy.score >= 900, 'last player left boosts to fantasy-clutch tier');
assert.match(clutchFantasy.reason, /last player left/);
const clutchNflOnly = D._dirScoreLineup('g1', sitQ4,
  [{ margin: 2.0, myStarters: [], oppStarters: [], myBench: [], myLeft: 5, oppLeft: 5 }], {}, true);
assert.ok(clutchNflOnly && clutchNflOnly.score >= 500 && clutchNflOnly.score < 900,
  'close NFL finish qualifies below fantasy clutch');
assert.match(clutchNflOnly.reason, /Close finish/);
// Same Q4 spot in My Team mode (not clutch) yields nobody.
assert.equal(D._dirScoreLineup('g1', sitQ4,
  [{ margin: 2.0, myStarters: [], oppStarters: [], myBench: [], myLeft: 5, oppLeft: 5 }], {}, false), null);

// ── Follow mode ────────────────────────────────────────────────────────────
lineupState();
D.setWatchlist(['myBench']);
const fol = D._dirScoreFollow('g1', sitBall);
assert.ok(fol && /Bench Guy|B\. Guy/.test(fol.reason), 'watchlist player scores his game');
D.setWatchlist(['nobody']);
assert.equal(D._dirScoreFollow('g1', sitBall), null, 'unwatched game scores null');
D.setWatchlist(null);
assert.equal(D._dirScoreFollow('g1', sitBall), null, 'unloaded watchlist scores null');

// ── Drive keys: stable within a drive, change on possession flip ──────────
D.setState({
  player_info: { a: { team: 'BUF' }, b: { team: 'MIA' } },
  pbp_by_game: {
    g1: [
      { seq: 1, pid: 'a', team: 'BUF', down: '1', yard_line: 'BUF 25' },
      { seq: 2, pid: 'a', team: 'BUF', down: '2', yard_line: 'BUF 40' },
      { seq: 3, pid: 'a', team: 'BUF', down: '1', yard_line: 'MIA 30' },
    ],
  },
});
const k1 = D._dirDriveKey('g1');
D.setState({
  player_info: { a: { team: 'BUF' }, b: { team: 'MIA' } },
  pbp_by_game: {
    g1: [
      { seq: 1, pid: 'a', team: 'BUF', down: '1', yard_line: 'BUF 25' },
      { seq: 2, pid: 'a', team: 'BUF', down: '2', yard_line: 'BUF 40' },
      { seq: 3, pid: 'a', team: 'BUF', down: '1', yard_line: 'MIA 30' },
      { seq: 4, pid: 'b', team: 'MIA', down: '1', yard_line: 'MIA 20' },
    ],
  },
});
const k2 = D._dirDriveKey('g1');
assert.notEqual(k1, k2, 'possession flip changes the drive key');
assert.equal(D._dirDriveKey('nope'), '0:');

// ── Server-stamped league counts merge (This League scope) ────────────────
// Payload rosters alone count pA once (one league in scope); the server
// stamp says 3, and the stamp wins where it is larger.
D.setMyRids(['r1']);
D.setState({
  league_counts: { pA: 3 },
  rosters: [{ roster_id: 'r1', starters: ['pA', 'pB'], players: ['pA', 'pB'] }],
});
const stamped = D._dirLeagueCounts();
assert.equal(stamped.pA, 3, 'server cross-league count wins over scope count');
assert.equal(stamped.pB, 1, 'payload count still applies without a stamp');

// ── Drive keys prefer the real ESPN drive id when plays carry one ─────────
D.setState({
  player_info: { a: { team: 'BUF' }, b: { team: 'MIA' } },
  pbp_by_game: {
    g1: [
      { seq: 1, pid: 'a', team: 'BUF', down: '1', yard_line: 'BUF 25', drive_id: '4018730871' },
      { seq: 2, pid: 'a', team: 'BUF', down: '2', yard_line: 'BUF 40', drive_id: '4018730871' },
    ],
  },
});
assert.equal(D._dirDriveKey('g1'), 'd:4018730871', 'drive id is the key');
D.setState({
  player_info: { a: { team: 'BUF' }, b: { team: 'MIA' } },
  pbp_by_game: {
    g1: [
      { seq: 1, pid: 'a', team: 'BUF', down: '1', yard_line: 'BUF 25', drive_id: '4018730871' },
      { seq: 2, pid: 'a', team: 'BUF', down: '2', yard_line: 'BUF 40', drive_id: '4018730871' },
      { seq: 3, pid: 'b', team: 'MIA', down: '1', yard_line: 'MIA 20', drive_id: '4018730872' },
    ],
  },
});
assert.equal(D._dirDriveKey('g1'), 'd:4018730872', 'key advances with the new drive id');

// ── Scoring seq detection ──────────────────────────────────────────────────
D.setState({
  pbp_by_game: {
    g1: [
      { seq: 1, stat_line: { rec: 1 } },
      { seq: 5, stat_line: { td: 1 } },
      { seq: 7, is_td: false, stat_line: {} },
    ],
    g2: [{ seq: 3, stat_line: { fg_made: 1 } }],
    g3: [{ seq: 2, stat_line: { rush_yds: 4 } }],
  },
});
const seqs = D._dirScoringSeqs();
assert.equal(seqs.g1, 5);
assert.equal(seqs.g2, 3);
assert.equal(seqs.g3, -1);

console.log('scorezone_director_harness: PASS');
