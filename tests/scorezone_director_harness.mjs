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
  '_dirSit', '_dirRelevantFinal', '_dirClosestFinish',
  '_dirBest', '_dirActiveView',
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
  var _pgs = {};
  function _playerGameState(pid) { return { type: _pgs[pid] || 'unknown' }; }
  var _options = [];
  function _nflMatchupOptions() { return _options; }
  function _normGameStatus(g) { return g._norm || 'unknown'; }
  function _isInRedZone() { return false; }
  function _quarterRank(q) { return parseInt(q, 10) || 0; }
  function _clockSecs() { return 0; }
  ${consts}
  ${fnSrc}
  return {
    _dirMarginLabel, _dirLeagueCounts, _dirScoreLineup, _dirScoreFollow,
    _dirDriveKey, _dirScoringSeqs, _dirRelevantFinal, _dirClosestFinish,
    _dirBest, _dirActiveView,
    setState(s) { _state = s; },
    setMyRids(ids) { _myRids = new Set(ids.map(String)); },
    setGames(g) { _gamesById = g; },
    setWatchlist(pids) { _dir.watchlist = pids === null ? null : new Set(pids); },
    setPgs(m) { _pgs = m; },
    setOptions(o) { _options = o; },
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
// Possession reasons name the TEAM, not the player: the data only says
// his team has the ball (or is in the red zone), not that he does.
const ballReason = D._dirScoreLineup('g1', sitBall, ctxClose, {}, false).reason;
assert.equal(ballReason, 'BUF has the ball', 'has-ball reason names the possession team');
assert.ok(!/Allen has the ball/.test(ballReason), 'has-ball reason never names the player');
const rzReason = D._dirScoreLineup('g1', sitRz, ctxClose, {}, false).reason;
assert.equal(rzReason, 'BUF in the red zone', 'red-zone reason names the possession team');
assert.ok(!/Allen in the red zone/.test(rzReason), 'red-zone reason never names the player');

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
assert.ok(fol && fol.tag === 'B. Guy', 'watchlist player scores his game');
// Follow reasons follow the same rule: the team has the ball, not the player.
assert.equal(fol.reason, 'BUF has the ball', 'follow has-ball reason names the team');
assert.ok(!/Guy has the ball/.test(fol.reason), 'follow has-ball reason never names the player');
const folRz = D._dirScoreFollow('g1', sitRz);
assert.equal(folRz.reason, 'BUF in the red zone', 'follow red-zone reason names the team');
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

// ── Bug 1: settle gate counts the bench; settle target is live-first ──────
// Reported scenario: my starters are all in a high-scoring FINAL game, my
// bench player is still playing. _playersLeft (starters only) said 0 left,
// the old gate settled, and the settle picker took the tight final.
D.setPgs({ s1: 'final', s2: 'final', b1: 'live' });
assert.equal(
  D._dirRelevantFinal([{ myStarters: ['s1', 's2'], myBench: ['b1'] }]),
  false, 'a live bench player blocks settling');
D.setPgs({ s1: 'final', b1: 'upcoming' });
assert.equal(
  D._dirRelevantFinal([{ myStarters: ['s1'], myBench: ['b1'] }]),
  false, 'a bench player still to play blocks settling');
D.setPgs({ s1: 'final', s2: 'final', b1: 'final' });
assert.equal(
  D._dirRelevantFinal([{ myStarters: ['s1', 's2'], myBench: ['b1'] }]),
  true, 'starters and bench all final: settle allowed');
D.setPgs({ s1: 'final', b1: 'bye' });
assert.equal(
  D._dirRelevantFinal([{ myStarters: ['s1'], myBench: ['b1'] }]),
  true, 'a bye bench player has no game and does not block');
assert.equal(
  D._dirRelevantFinal([{ myStarters: [], myBench: [] }]),
  false, 'no relevant players at all: never settle');

const gFinalTight = { away: 'BUF', home: 'MIA', away_pts: 31, home_pts: 31,
  _norm: 'final', possession: '', yard_line: '', game_quarter: '4', game_clock: '0:00' };
const gLiveWide = { away: 'KC', home: 'DEN', away_pts: 10, home_pts: 24,
  _norm: 'live', possession: 'KC', yard_line: 'DEN 40', game_quarter: '3', game_clock: '5:00' };
D.setOptions([{ id: 'gFin', label: 'BUF at MIA' }, { id: 'gLive', label: 'KC at DEN' }]);
D.setGames({ gFin: gFinalTight, gLive: gLiveWide });
assert.equal(D._dirClosestFinish(), 'gLive',
  'settle target: a live game outranks a tighter final');
D.setGames({ gFin: gFinalTight, gLive: { ...gLiveWide, _norm: 'final' } });
assert.equal(D._dirClosestFinish(), 'gFin',
  'settle target: with nothing live, the closest final is used');

// ── Bench tier rule: bench only when no starter game is live ─────────────
// The scorer tags each game with its best tier.
lineupState();
assert.equal(D._dirScoreLineup('g1', sitRz, ctxBench, {}, false).tier, 'bench',
  'bench-only game is bench tier');
assert.equal(D._dirScoreLineup('g1', noSit, ctxClose, {}, false).tier, 'starter',
  'starter game is starter tier');
// A game holding both: the bench player in the red zone outscores the idle
// blowout starter (240 vs 200) but the game is still a starter game.
const ctxBoth = [{ margin: 45.0, myStarters: ['myBlow'], oppStarters: [], myBench: ['myBench'], myLeft: 5, oppLeft: 5 }];
assert.equal(D._dirScoreLineup('g1', sitRz, ctxBoth, {}, false).tier, 'starter',
  'any starter in a game makes it a starter game');
// (b) Live starter game + live bench game: the bench game's raw score is
// higher, but the tiered view excludes it, so the starter game is picked.
const metaTier = {
  gStart: { gid: 'gStart', score: 200, tier: 'starter', reason: 'starter' },
  gBench: { gid: 'gBench', score: 240, tier: 'bench', reason: 'bench in the red zone' },
};
const viewTier = D._dirActiveView(metaTier);
assert.deepEqual(Object.keys(viewTier), ['gStart'],
  'bench game is ineligible while a starter game is live');
assert.equal(D._dirBest(viewTier).gid, 'gStart',
  'starter game wins despite the lower raw score');
// (a) No starter game live: the bench tier activates and the bench game
// is the pick (the reported scenario: starters final, bench still playing).
const viewBenchOnly = D._dirActiveView({ gBench: metaTier.gBench });
assert.equal(D._dirBest(viewBenchOnly).gid, 'gBench',
  'bench game is selected when no starter game is live');
// Follow mode entries are chosen players: starter tier, never gated out.
lineupState();
D.setWatchlist(['myBench']);
assert.equal(D._dirScoreFollow('g1', sitBall).tier, 'starter',
  'followed players count as chosen players, above bench tier');

// ── Hard gate: my starters or nothing (reported live 2026-12-06) ───────
// Blackedraw shape: CIN at CLE holds only the opponent's Chase + Higgins
// and a scoring drive there lifted it over Kaedon's live starters. The
// opponent game is in a non-close matchup with the ball in the red zone
// (300 x 1.5 x 1.6 = 720); my starter's game is also non-close and he is
// idle (200). Raw scores favor the opponent game: the gate, not the
// score, must decide.
D.setState({
  player_info: {
    chase:   { name: "Ja'Marr Chase", pos: 'WR', team: 'CIN', game_id: 'gOpp' },
    higgins: { name: 'Tee Higgins',   pos: 'WR', team: 'CIN', game_id: 'gOpp' },
    london:  { name: 'Drake London',  pos: 'WR', team: 'ATL', game_id: 'gMine' },
    londonS: { name: 'Drake London',  pos: 'WR', team: 'ATL', game_id: 'gShared' },
    pitts:   { name: 'Kyle Pitts',    pos: 'TE', team: 'ATL', game_id: 'gShared' },
  },
  rosters: [], pbp_by_game: {},
});
const sitOppRz = { poss: 'CIN', rz: true, diff: 7, quarter: 1, clockSecs: 780 };
const sitMineIdle = { poss: 'DET', rz: false, diff: 3, quarter: 1, clockSecs: 800 };
const ctxOppOnly = [{ margin: 45.0, myStarters: [], oppStarters: ['chase', 'higgins'], myBench: [], myLeft: 5, oppLeft: 5 }];
const ctxMineOnly = [{ margin: 45.0, myStarters: ['london'], oppStarters: [], myBench: [], myLeft: 5, oppLeft: 5 }];
const oppEntry = D._dirScoreLineup('gOpp', sitOppRz, ctxOppOnly, {}, false);
oppEntry.gid = 'gOpp';
const mineEntry = D._dirScoreLineup('gMine', sitMineIdle, ctxMineOnly, {}, false);
mineEntry.gid = 'gMine';
assert.ok(oppEntry.score > mineEntry.score,
  `bug shape holds: opponent red-zone score ${oppEntry.score} > my idle starter ${mineEntry.score}`);
assert.equal(oppEntry.hasMine, false, 'opponent-only game carries no my starter');
assert.equal(mineEntry.hasMine, true, 'my-starter game is flagged');
const gateView = D._dirActiveView({ gOpp: oppEntry, gMine: mineEntry });
assert.deepEqual(Object.keys(gateView), ['gMine'],
  'hard gate: opponent-only game is ineligible while my starter is live');
assert.equal(D._dirBest(gateView).gid, 'gMine',
  'Director picks the my-starter game despite the lower raw score');
// Shared game (DET at ATL: my London, their Pitts, ATL has the ball):
// the opponent's raw score is higher (450 vs 300), but the game must be
// scored and labeled by MY player.
const ctxShared = [{ margin: 45.0, myStarters: ['londonS'], oppStarters: ['pitts'], myBench: [], myLeft: 5, oppLeft: 5 }];
const sitAtlBall = { poss: 'ATL', rz: false, diff: 0, quarter: 1, clockSecs: 810 };
const sharedEntry = D._dirScoreLineup('gShared', sitAtlBall, ctxShared, {}, false);
assert.equal(sharedEntry.hasMine, true);
assert.equal(sharedEntry.hasOpp, true);
assert.equal(sharedEntry.tag, 'D. London',
  'shared game pill is labeled with my player, not the opponent\'s');
assert.equal(sharedEntry.reason, 'ATL has the ball',
  'shared game reason names the possession team, not the player');
assert.equal(sharedEntry.score, 300,
  'shared game is scored by my player (200 x 1.5), not the opponent\'s 450');
// Fallback order with no my-starter game live: opponent starters next,
// bench last (bench stays ineligible while any starter game is live).
const fbView = D._dirActiveView({
  gOpp: { gid: 'gOpp', score: 720, tier: 'starter', hasMine: false, hasOpp: true },
  gBench: { gid: 'gBench', score: 240, tier: 'bench', hasMine: false, hasOpp: false },
});
assert.deepEqual(Object.keys(fbView), ['gOpp'],
  'no my-starter game live: opponent game eligible, bench game is not');

// ── Bug 2: control clicks are delegated once, taps flip exactly once ──────
const clickFnSrc = ['_dirWireControls', '_dirOnClick'].map(extract).join('\n');
const delegatedVar = SRC.match(/var _dirDelegated = [^;]+;/)[0];
const clickFactory = new Function(`
  var _dir = { on: false, mode: 'mine', pinned: false, paused: false,
    logOpen: false, pending: null, stayDriveKey: null, settled: false,
    metaStamp: 'x' };
  var _filters = { nfl: 'g1' };
  var _pushState = 'default';
  var calls = { render: 0, evaluate: 0 };
  var root = {
    listeners: [],
    addEventListener(type, fn) { this.listeners.push(fn); },
    querySelector() { return null; },
  };
  function _render() { calls.render++; }
  function _dirEvaluate() { calls.evaluate++; }
  function _dirSavePrefs() {}
  function _dirLoadWatchlist() {}
  function _dirLog() {}
  function _dirSyncBanner() {}
  function _dirSyncLog() {}
  function _dirDoSwitch() { _dir.pending = null; }
  function _dirDriveKey() { return 'dk1'; }
  ${delegatedVar}
  ${clickFnSrc}
  return {
    wire: _dirWireControls,
    state() { return _dir; },
    calls() { return calls; },
    listenerCount() { return root.listeners.length; },
    click(map) {
      const ev = { target: { closest(sel) { return map[sel] || null; } } };
      root.listeners.slice().forEach((fn) => fn(ev));
    },
  };
`);
const C = clickFactory();
const btn = {};
// Wiring runs after every render AND every banner/log sync; the old code
// stacked one listener set per call on the same node.
C.wire(); C.wire(); C.wire();
assert.equal(C.listenerCount(), 1, 'delegation binds exactly one root listener');
// Tap on the knob: flips on, exactly once.
C.click({ '#rz-dir-toggle': btn });
assert.equal(C.state().on, true, 'knob tap turns Director on');
assert.equal(C.calls().render, 1, 'one tap, one render');
// Simulated re-render between taps (fresh nodes, wiring re-runs), then a
// tap on the track (target is the switch itself): flips off, exactly once.
C.wire();
C.click({ '#rz-dir-toggle': btn });
assert.equal(C.state().on, false, 'track tap after re-render turns Director off');
assert.equal(C.calls().render, 2, 'second tap, second render only');
// No silent no-op states: settled + paused still toggles.
C.state().settled = true; C.state().paused = true;
C.click({ '#rz-dir-toggle': btn });
assert.equal(C.state().on, true, 'toggle flips while settled and paused');
// Pin flips exactly once no matter how often wiring re-ran.
C.wire(); C.wire();
C.click({ '#rz-dir-pin': btn });
assert.equal(C.state().pinned, true, 'pin flips exactly once');
// Mode tap reads the mode off the tapped button.
C.click({ '[data-dir-mode]': { getAttribute: (n) => (n === 'data-dir-mode' ? 'clutch' : null) } });
assert.equal(C.state().mode, 'clutch', 'mode tap applies the tapped mode');

console.log('scorezone_director_harness: PASS');
