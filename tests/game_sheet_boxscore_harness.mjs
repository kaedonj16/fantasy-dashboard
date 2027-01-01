// Behavioral harness for the Matchups game sheet's box score (Stats tab).
//
// Exercises the REAL shipped builder block from app.js (extracted by
// source, not reimplemented): team toggle, the TEAM team-stats comparison
// state, and switching back to a team's player tables.
//
// Run: node tests/game_sheet_boxscore_harness.mjs   (exit 0 = pass)

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = readFileSync(join(here, '..', 'static', 'app.js'), 'utf8');

const start = SRC.indexOf('var GS_BOX_POS');
const end = SRC.indexOf('function gsRenderBoard()', start);
if (start < 0 || end < 0 || end <= start) {
  throw new Error('could not locate game sheet box score block in app.js');
}
const block = SRC.slice(start, end);

// Same escape the shipped esc() applies (& < > ").
const esc = (s) => String(s == null ? '' : s)
  .replace(/&/g, '&amp;').replace(/</g, '&lt;')
  .replace(/>/g, '&gt;').replace(/"/g, '&quot;');

const gsSheet = { box: { team: 'BUF', data: null, error: false } };

// new Function body is sloppy mode: the block's declarations stay
// function-scoped, and the trailing return exposes the real builder.
const factory = new Function(
  'esc', 'gsSheet',
  block + '\nreturn { gsBoxBodyHtml };',
);
const { gsBoxBodyHtml } = factory(esc, gsSheet);

// ── Fixture: shaped /api/player-team-boxscore payload ────────────────────
gsSheet.box.data = {
  available: true, started: true, status: 'final', view_team: 'BUF',
  away: { team: 'BUF', pts: 31 }, home: { team: 'KC', pts: 28 },
  teams: {
    BUF: { groups: [
      { pos: 'QB', columns: [
        { key: 'pass_yds', label: 'Yds' }, { key: 'pass_td', label: 'TD' },
      ], players: [
        { id: '1', name: 'J. Allen', cells: { pass_yds: 300, pass_td: 2 } },
      ] },
      { pos: 'K', columns: [
        { key: 'fg', label: 'FG' }, { key: 'xp', label: 'XP' }, { key: 'fg_long', label: 'Long' },
      ], players: [
        { id: '2', name: 'T. Bass', cells: { fg: '2/2', xp: '3/3', fg_long: 47 } },
      ] },
      { pos: 'DEF', columns: [
        { key: 'sacks', label: 'Sacks' }, { key: 'def_int', label: 'INT' },
        { key: 'fr', label: 'FR' }, { key: 'pts_allow', label: 'PA' },
        { key: 'yds_allow', label: 'YA' },
      ], players: [
        { id: '', name: 'BUF Defense', cells: { sacks: 3, def_int: 1, fr: 1, pts_allow: 28, yds_allow: 356 } },
      ] },
    ] },
    KC: { groups: [] },
  },
  team_stats: [
    { key: 'totalYards', label: 'Total yards', kind: 'counting', away: '389', home: '356', away_num: 389, home_num: 356 },
    { key: 'yardsPerPlay', label: 'Yards per play', kind: 'rate', away: '6.1', home: '6.0', away_num: 6.1, home_num: 6.0 },
    { key: 'turnovers', label: 'Turnovers', kind: 'lower', away: '1', home: '2', away_num: 1, home_num: 2 },
  ],
};

// ── 1. A team state renders its player tables ────────────────────────────
gsSheet.box.team = 'BUF';
let html = gsBoxBodyHtml();
assert.ok(html.includes('J. Allen'), 'player tables render for a team state');
assert.ok(!html.includes('rz-bs-teamcmp'), 'no comparison in a team state');
assert.ok(html.includes('T. Bass'), 'K group renders in the game sheet');
assert.ok(html.includes('Kickers'), 'K group title renders');
assert.ok(html.includes('9.0 FP'), 'K group total = 2 FG * 3 + 3 XP * 1 = 9.0 FP');
assert.ok(html.includes('BUF Defense'), 'DEF team-unit row renders in the game sheet');
assert.ok(!html.includes('M. Milano'), 'no individual defender rows in the DEF group');
assert.ok(html.includes('Defense'), 'DEF group title renders');
assert.ok(html.includes('7.0 FP'), 'DEF team FP = 3 sacks + 1 INT * 2 + 1 FR * 2 = 7.0 FP (PA/YA unscored)');

// ── 2. TEAM state persists and swaps in the comparison ───────────────────
gsSheet.box.team = 'TEAM';
html = gsBoxBodyHtml();
assert.equal(gsSheet.box.team, 'TEAM', 'TEAM toggle state persists (not reset to a team)');
assert.ok(html.includes('data-box-team="TEAM"'), 'toggle carries the TEAM button');
assert.match(html, /is-on[^>]*data-box-team="TEAM"|data-box-team="TEAM"[^>]*is-on/, 'TEAM toggle active');
assert.ok(html.includes('rz-bs-teamcmp'), 'comparison table rendered');
assert.ok(!html.includes('J. Allen'), 'player tables swapped out in TEAM state');
// Bars only on counting rows: the fixture has exactly one.
assert.equal((html.match(/rz-bs-teamcmp-bar/g) || []).length, 1, 'bars only on counting rows');
// Share-based widths against the combined total: 389 / 745, 356 / 745.
assert.ok(html.includes('width:52.2%'), 'away share bar width');
assert.ok(html.includes('width:47.8%'), 'home share bar width');
assert.ok(html.includes('rz-bs-teamcmp-fill-a is-lead'), 'leader bar gets the lead class');
// Lower-is-better flips the leader: BUF's 1 turnover beats KC's 2.
assert.ok(html.includes('rz-bs-teamcmp-val is-lead">1</td>'), 'turnovers leader is the away value');

// ── 3. Toggling back restores the player tables ──────────────────────────
gsSheet.box.team = 'BUF';
html = gsBoxBodyHtml();
assert.ok(!html.includes('rz-bs-teamcmp'), 'comparison table gone after toggling back');
assert.ok(html.includes('J. Allen'), 'player tables restored after toggling back');

console.log('ALL GAME SHEET BOXSCORE HARNESS CHECKS PASSED');
