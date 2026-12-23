#!/usr/bin/env node
'use strict';

// CPU reach-distribution probe (Batch 7B realism pass).
//
// scripts/benchmark_cpu_drafts.js reports roster construction and waiting
// calibration but not the pick-vs-ADP distribution of CPU picks. Research
// report 03 (section 5.1) predicts the CPU is structurally more
// ADP-disciplined than humans — human drafters in the corpus reach a full
// round early on ~20% of picks — and asks for the CPU reach distribution to
// be measured before any chaos/reach sampler is considered. This probe is
// that measurement: it mirrors the benchmark's pool loading, candidate
// construction and selectDecisionCandidate choice exactly, and records
// (pick - adp) for every CPU pick.
//
// A "full-round reach" is a pick made at least `teams` picks before the
// player's ADP (adp - pick >= teams), the same definition the research
// reports use for the human ~20% figure.
//
// Usage:
//   node scripts/measure_cpu_reach.js [--drafts N] [--type redraft|startup]
//       [--sf] [--teams N] [--rounds N] [--seed N] [--json PATH]

const fs = require('fs');
const path = require('path');
const Core = require('../static/draft_board_core.js');

function parseArgs(argv) {
  const out = { drafts: 300, type: 'redraft', teams: 12, rounds: 15, sf: false,
    qb: 1, rb: 2, wr: 2, te: 1, flex: 2, k: 0, def: 0, tep: 0,
    seed: 20260821, json: null };
  for (let i = 2; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, '').replace(/-/g, '_');
    if (key === 'sf' || key === 'superflex') { out.sf = true; continue; }
    if (!(key in out) || i + 1 >= argv.length) throw new Error(`Unknown/incomplete option --${key}`);
    const raw = argv[++i];
    out[key] = (key === 'type' || key === 'json') ? raw : Number(raw);
  }
  return out;
}

function rng(seed) {
  let x = (seed >>> 0) || 1;
  return function () { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; return (x >>> 0) / 4294967296; };
}

// Pool loading identical to scripts/benchmark_cpu_drafts.js.
function loadPool(cfg) {
  const root = path.resolve(__dirname, '..');
  const players = JSON.parse(fs.readFileSync(path.join(root, 'cache/players_index.json')));
  const adp = JSON.parse(fs.readFileSync(path.join(root, 'data/sleeper_adp_2026_2026-07-12.json')));
  const weeklyProjections = [];
  for (let week = 1; week <= 18; week++) {
    const file = path.join(root, 'cache/projections', `projections_s2026_w${week}.json`);
    if (fs.existsSync(file)) weeklyProjections.push(JSON.parse(fs.readFileSync(file)));
  }
  const projectedPpg = id => {
    const values = weeklyProjections.map(rows => Number(rows[id] && rows[id].ppr)).filter(v => v > 0).sort((a, b) => a - b);
    if (!values.length) return 0;
    const mid = Math.floor(values.length / 2);
    return values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
  };
  const adpKey = cfg.type === 'startup'
    ? (cfg.sf ? 'adp_dynasty_2qb' : 'adp_dynasty_ppr')
    : (cfg.sf ? 'adp_2qb' : 'adp_ppr');
  const pool = [];
  Object.keys(adp).forEach(id => {
    const meta = players[id] || {}, pos0 = String(meta.pos || '').toUpperCase();
    const pos = pos0 === 'PK' ? 'K' : pos0;
    const pick = Number(adp[id] && adp[id][adpKey]);
    if (!['QB', 'RB', 'WR', 'TE', 'K'].includes(pos) || !Number.isFinite(pick) || pick >= 900) return;
    pool.push({ id, position: pos, adp: pick, ppg: projectedPpg(id) });
  });
  return pool.sort((a, b) => a.adp - b.adp);
}

// One CPU draft; candidate construction mirrors benchmark_cpu_drafts.js.
function runOne(cfg, source, random, diffs) {
  const available = source.slice();
  const rosters = Array.from({ length: cfg.teams }, () => []);
  const last = Array.from({ length: cfg.teams }, () => ({}));
  const rc = { QB: cfg.qb, RB: cfg.rb, WR: cfg.wr, TE: cfg.te, FLEX: cfg.flex,
    SF: cfg.sf ? 1 : 0, K: cfg.k, DEF: cfg.def,
    BN: Math.max(0, cfg.rounds - cfg.qb - cfg.rb - cfg.wr - cfg.te - cfg.flex - (cfg.sf ? 1 : 0) - cfg.k - cfg.def) };
  const total = cfg.teams * cfg.rounds;
  for (let pick = 1; pick <= total && available.length; pick++) {
    const round = Math.ceil(pick / cfg.teams), within = (pick - 1) % cfg.teams;
    const slot = round % 2 ? within : cfg.teams - within - 1;
    const roster = rosters[slot], counts = { QB: 0, RB: 0, WR: 0, TE: 0, K: 0, DEF: 0 };
    roster.forEach(p => { counts[p.position] = (counts[p.position] || 0) + 1; });
    const obligations = Core.remainingObligations(counts, rc, cfg.rounds - round + 1, cfg.sf, { tep: cfg.tep, draftType: cfg.type });
    const candidates = available.slice(0, Math.min(100, available.length)).filter(p => {
      const limit = Core.positionRosterLimit(p.position, rc, { draftType: cfg.type, tep: cfg.tep });
      return counts[p.position] < limit;
    }).map(p => {
      const role = Core.rosterRole(p.position, counts, rc, cfg.sf);
      const utility = Core.rosterSlotUtility(p.position, counts, rc, { role, sf: cfg.sf, draftType: cfg.type, tep: cfg.tep });
      const base = Math.max(20, Math.min(98, 86 - Math.abs(pick - p.adp) * 0.48 + Math.max(0, pick - p.adp) * 0.22));
      const bench = role === 'bench1' || role === 'bench2';
      const since = last[slot][p.position] == null ? 99 : round - last[slot][p.position];
      const recentPenalty = bench && ['QB', 'TE'].includes(p.position) ? Math.max(0, 10 * (1 - since / 6)) : 0;
      const exceptional = Math.max(0, Math.min(1, (pick - p.adp) / Math.max(12, p.adp * 0.65)));
      const ds = Core.decisionScore({ base, utility, bench, deepBench: role === 'bench2',
        quality: Math.min(1, p.ppg / 25), required: obligations.required,
        freePicks: obligations.freePicks, recentPenalty, exceptional, waitLoss: 0,
        draftType: cfg.type, lineupHoles: obligations.lineupHoles || 0 });
      const sigma = Math.max(1, Math.min(10, 0.35 + 0.055 * p.adp));
      const distance = pick - p.adp;
      const adpWeight = distance <= 0 ? Math.exp(-0.5 * Math.pow(distance / sigma, 2))
        : (distance >= sigma * 2 ? 5 : 1 / (1 + 0.12 * distance));
      return { p, ds, weight: adpWeight * Math.pow(Math.max(0.12, ds / 100), 2.2) };
    });
    if (!candidates.length) break;
    const chosen = Core.selectDecisionCandidate(candidates, round, 0.8, random);
    if (!chosen) break;
    diffs.push(pick - chosen.p.adp);
    roster.push(chosen.p);
    last[slot][chosen.p.position] = round;
    available.splice(available.findIndex(p => p.id === chosen.p.id), 1);
  }
}

function main() {
  const cfg = parseArgs(process.argv);
  const pool = loadPool(cfg);
  const random = rng(cfg.seed);
  const diffs = [];
  for (let d = 0; d < cfg.drafts; d++) runOne(cfg, pool, random, diffs);
  const n = diffs.length;
  const reach = diffs.filter(x => x <= -cfg.teams).length;
  const halfRound = diffs.filter(x => x <= -Math.ceil(cfg.teams / 2)).length;
  const sorted = diffs.slice().sort((a, b) => a - b);
  const q = f => Math.round(sorted[Math.min(n - 1, Math.max(0, Math.floor(f * n)))] * 10) / 10;
  const result = {
    configuration: cfg, playerPool: pool.length, picks: n,
    definition: 'full-round reach = adp - pick >= teams (pick made >= 1 full round before ADP)',
    human_baseline: 'corpus humans reach a full round early on ~20% of picks (research reports 01/03)',
    full_round_reach_pct: Math.round(1000 * reach / n) / 10,
    half_round_reach_pct: Math.round(1000 * halfRound / n) / 10,
    mean_pick_minus_adp: Math.round(100 * diffs.reduce((s, x) => s + x, 0) / n) / 100,
    pick_minus_adp_quantiles: { p10: q(0.10), p25: q(0.25), p50: q(0.50), p75: q(0.75), p90: q(0.90) },
  };
  console.log(JSON.stringify(result, null, 2));
  if (cfg.json) fs.writeFileSync(cfg.json, JSON.stringify(result, null, 2) + '\n');
}

try { main(); } catch (err) { console.error(err.message); process.exitCode = 1; }
