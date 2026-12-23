#!/usr/bin/env node
'use strict';

// Student B — historical Decision Score replay (Batch 7B, spec sections 5/8).
//
// Runs the REAL DraftBoardCore (static/draft_board_core.js) and the REAL
// Pick Score kernel (static/pick_score.js) over reconstructed pick contexts
// and reports the opportunity cost of the SHIPPED logic: at every pick, the
// taken player's Decision Score vs the best available alternative's, banded
// per the evaluation plan (<4 none, 4-9 modest, 9-15 material, >=15 severe).
//
// Contexts obey the takenBeforePick rule: the taken set, the picking roster's
// counts/qualities and the remaining pool are built strictly from picks
// BEFORE the pick being scored — no future information. The scoreRow below
// mirrors the Draft Room's own historical path (ddHistoricalAlternatives in
// static/draft_room.js) term for term, minus the two terms that need live
// room state (waitPenalty from observed-draft survival, bye severity); both
// are reported as excluded in the output manifest. NO constant is tuned by
// this harness — it reports shipped logic only.
//
// Input: a contexts JSON file:
//   { "drafts": [ {
//       "draft_id": "...", "draft_type": "startup|redraft|rookie",
//       "sf": false, "teams": 12, "rounds": 20, "viewer_slot": 1,
//       "roster": {"QB":1,"RB":2,"WR":3,"TE":1,"FLEX":1,"SF":0,"K":0,"DEF":0,"BN":10},
//       "scoring": {"ppr":1,"tep":0,"passTd":4},
//       "pool": [ {"id":"9509","position":"RB","team":"DET","age":23,
//                  "value":950,"sf_value":970,"redraft_value_1qb":900,
//                  "redraft_value_sf":940,"avg_pick":4.6,"sf_avg_pick":3.9,
//                  "redraft_avg_pick":5.1,"sf_redraft_avg_pick":4.2,
//                  "proj_ppg":21.4,"bye":8}, ... ],
//       "picks": [ {"pick_no":1,"player_id":"9509","roster_slot":3}, ... ]
//   } ] }
//
// "picks" must be the draft's real (or fixture) pick sequence in order;
// roster_slot is the snake slot (1..teams) that made the pick. Only the
// viewer_slot's picks are scored (Decision Score is roster-relative), but
// every pick advances the taken set.
//
// Usage:
//   node scripts/replay_decision_scores.js --contexts contexts.json \
//       [--out report.json] [--md report.md]

const fs = require('fs');
const path = require('path');

const Core = require('../static/draft_board_core.js');
global.self = global;
const PS = require('../static/pick_score.js');

function parseArgs(argv) {
  const out = { contexts: null, out: null, md: null };
  for (let i = 2; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, '');
    if (!(key in out) || i + 1 >= argv.length) throw new Error(`Unknown/incomplete option --${key}`);
    out[key] = argv[++i];
  }
  if (!out.contexts) throw new Error('--contexts is required');
  return out;
}

function clamp01(x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

function bandOf(cost) {
  if (cost < 4) return 'none';
  if (cost < 9) return 'modest';
  if (cost < 15) return 'material';
  return 'severe';
}

// Snake ownership: slot s owns pick n when the round's direction lands on s.
function isViewerPick(pickNo, teams, viewerSlot) {
  const round = Math.floor((pickNo - 1) / teams) + 1;
  const within = (pickNo - 1) % teams;
  const slot = round % 2 === 1 ? within + 1 : teams - within;
  return slot === viewerSlot;
}

function replayDraft(draft) {
  const teams = draft.teams || 12;
  const rounds = draft.rounds || 16;
  const sf = !!draft.sf;
  const draftType = draft.draft_type || 'startup';
  const mode = draftType === 'redraft' ? 'redraft' : 'dynasty';
  const scoring = draft.scoring || { ppr: 1, tep: 0, passTd: 4 };
  const rc = draft.roster || { QB: 1, RB: 2, WR: 3, TE: 1, FLEX: 1, SF: sf ? 1 : 0, K: 0, DEF: 0, BN: 10 };
  const pool = draft.pool || [];
  const playersById = {};
  pool.forEach(p => { playersById[String(p.id)] = p; });

  const valOf = p => Core.valOf(p, mode, sf, teams) || 0;
  const adpOf = p => Core.adpOf(p, mode, sf);
  const starters = PS.starterCounts(rc);
  const replacement = Core.computeReplacement(pool, valOf, starters, teams);
  const vorOf = p => {
    const v = valOf(p);
    const repl = replacement[String(p.position || '').toUpperCase()];
    return repl == null ? null : v - repl;
  };
  const ppgScale = Core.computePpgScale(pool, p => Core.ppgOf(p), starters, teams);
  const ppgNormOf = p => Core.ppgNorm(p, ppgScale, x => Core.ppgOf(x));
  const targets = Core.posTargets(rc, scoring.tep || 0);

  // Pick map in the shape takenBeforePick/historicalDecisionContext expect.
  const picksMap = {};
  (draft.picks || []).forEach(pk => {
    const p = playersById[String(pk.player_id)];
    if (p) picksMap[pk.pick_no] = { id: p.id, position: p.position, team: p.team };
  });
  const viewerPicks = (draft.picks || [])
    .filter(pk => isViewerPick(pk.pick_no, teams, draft.viewer_slot || 1))
    .map(pk => pk.pick_no)
    .sort((a, b) => a - b);

  const results = [];
  for (const pn of viewerPicks) {
    const takenRow = (draft.picks || []).find(pk => pk.pick_no === pn);
    const selected = playersById[String(takenRow.player_id)];
    if (!selected) continue;
    const ctx = Core.historicalDecisionContext({
      pickNo: pn, picks: picksMap,
      isMyPick: n => isViewerPick(n, teams, draft.viewer_slot || 1),
      playersById, pool, selected, teams, rounds, keepers: [],
      qualityOf: f => { const q = ppgNormOf(f); return q == null ? 0.35 : q; },
      vorPositive: f => vorOf(f) == null || vorOf(f) > 0,
    });
    const counts = ctx.counts, qualities = ctx.qualities, qualByPos = ctx.qualByPos;
    const remaining = ctx.remaining || [];
    let maxV = 0;
    remaining.forEach(p => { maxV = Math.max(maxV, valOf(p)); });

    const pickScore = p => {
      const pos = String(p.position || '').toUpperCase();
      if (!p.team || String(p.team).toUpperCase() === 'FA') return 2;
      if (pos === 'K' || pos === 'DEF') return null;
      const t = targets[pos];
      let needRaw = t ? clamp01(Math.max(0, t - (counts[pos] || 0)) / t) : 0;
      const qualNeed = t ? clamp01(Math.max(0, t - (qualByPos[pos] || 0)) / t) : 0;
      needRaw = Math.max(needRaw, qualNeed);
      const starterSlots = pos === 'QB' ? (rc.QB || 0) + (rc.SF || 0) : (rc[pos] || 0);
      return PS.computePickScore({
        pos, value: valOf(p), vor: vorOf(p), tier: Core.tierOf(p, mode, sf, teams, null),
        age: p.age != null ? Number(p.age) : null, rankChange7d: p.rank_change_7d,
        avgPick: adpOf(p), pickNo: pn, maxVal: maxV,
        draftType, isSf: sf, needRaw, qbCount: counts.QB || 0,
        totalPicks: teams * rounds, numTeams: teams, ppgNorm: ppgNormOf(p),
        ppr: scoring.ppr, tep: scoring.tep, passTd: scoring.passTd,
        isTierCliff: false, starterSlots,
      });
    };

    // Expected next-best at each position (the page's waitLoss shelf proxy).
    const expectedByPos = {};
    remaining.forEach(p => {
      const pos = String(p.position || '').toUpperCase();
      const abs = pickScore(p);
      if (abs == null) return;
      (expectedByPos[pos] = expectedByPos[pos] || []).push(abs);
    });
    Object.keys(expectedByPos).forEach(pos => expectedByPos[pos].sort((a, b) => b - a));

    const obligations = Core.remainingObligations(counts, rc, ctx.remainingMyPicks, sf,
      { tep: scoring.tep || 0, draftType });
    const rd = ctx.round;
    const opts = { sf, tep: scoring.tep || 0, draftType };

    const summary = Core.rankHistoricalAlternatives({
      selectedId: selected.id, context: ctx,
      scoreRow: p => {
        const pos = String(p.position || '').toUpperCase();
        const abs = pickScore(p);
        if (abs == null) return null;
        const role = Core.candidateRosterRole(pos, ppgNormOf(p) || 0, qualities, rc, sf);
        const util = Core.positionNeedUtility(pos, counts, rc, Object.assign({}, opts, { role }));
        const pathE = Core.lateRoundPathEvidence({
          breakoutScore: p.breakout_score, projectedRole: p.projected_role,
          handcuff: !!(draftType === 'redraft' && pos === 'RB' && p.team && ctx.myRbTeams[p.team]),
        });
        const age = p.age != null ? Number(p.age) : null;
        const upside = draftType === 'redraft' ? Core.lateRoundUpsideBonus({
          round: rd, totalRounds: rounds, path: pathE,
          aboveReplacement: vorOf(p) > 0 ? clamp01(vorOf(p) / Math.max(1, valOf(p))) : 0,
          tierQuality: 0, ppgQuality: ppgNormOf(p) || 0, functionalUtility: util,
          rosterNeedPath: (role === 'starter' || role === 'flex' || role === 'bench1') ? 1 : 0.35,
          youngWithPath: pathE > 0 && age != null && (pos === 'RB' || pos === 'WR') && age <= (pos === 'RB' ? 24 : 25),
        }) : 0;
        const shelf = expectedByPos[pos] || [];
        const expected = shelf.length > 1 ? shelf[1] : 0;
        const waitLoss = Math.max(0, abs - expected);
        const bench = role === 'bench1' || role === 'bench2';
        const streamable = bench && draftType === 'redraft' &&
          Core.isStreamableSingleSlot(pos, rc, { sf, tep: scoring.tep || 0 });
        const ds = Core.decisionScore({
          base: abs, utility: util, bench, deepBench: role === 'bench2',
          quality: ppgNormOf(p) || 0, waitLoss, upsideBonus: upside,
          required: obligations.required, freePicks: obligations.freePicks,
          draftType, lineupHoles: obligations.lineupHoles || 0,
          streamableBackup: streamable, round: rd, totalRounds: rounds,
        });
        return { absolutePickScore: abs, decisionScore: ds };
      },
    });
    if (!summary) continue;
    const cost = Math.max(0, (summary.bestAlternativeScore || 0) - (summary.selectedScore || 0));
    results.push({
      pick_no: pn, round: rd,
      taken_id: String(selected.id), taken_name: selected.name || String(selected.id),
      taken_pos: selected.position,
      taken_decision_score: summary.selectedScore,
      best_alt_id: summary.bestAlternative ? String(summary.bestAlternative.id) : null,
      best_alt_name: summary.bestAlternative && summary.bestAlternative.player
        ? (summary.bestAlternative.player.name || String(summary.bestAlternative.id)) : null,
      best_alt_decision_score: summary.bestAlternativeScore,
      opportunity_cost: cost, band: bandOf(cost),
    });
  }
  return results;
}

function summarize(allRows, perDraft) {
  const bands = { none: 0, modest: 0, material: 0, severe: 0 };
  let total = 0;
  allRows.forEach(r => { bands[r.band]++; total += r.opportunity_cost; });
  const n = allRows.length;
  const pct = x => (n ? Math.round(1000 * x / n) / 10 : null);
  return {
    picks_scored: n,
    mean_opportunity_cost: n ? Math.round(100 * total / n) / 100 : null,
    bands: Object.fromEntries(Object.entries(bands).map(([k, v]) => [k, { n: v, pct: pct(v) }])),
    material_or_severe_pct: pct(bands.material + bands.severe),
    drafts: perDraft,
  };
}

function main() {
  const args = parseArgs(process.argv);
  const data = JSON.parse(fs.readFileSync(path.resolve(args.contexts), 'utf8'));
  const allRows = [];
  const perDraft = [];
  for (const draft of data.drafts || []) {
    const rows = replayDraft(draft);
    rows.forEach(r => allRows.push(Object.assign({ draft_id: draft.draft_id }, r)));
    perDraft.push({
      draft_id: draft.draft_id, draft_type: draft.draft_type, sf: !!draft.sf,
      viewer_slot: draft.viewer_slot || 1, picks_scored: rows.length,
      mean_opportunity_cost: rows.length
        ? Math.round(100 * rows.reduce((s, r) => s + r.opportunity_cost, 0) / rows.length) / 100 : null,
    });
  }
  const report = {
    manifest: {
      contexts_file: args.contexts,
      fixture_based: !!data.fixture_based,
      data_note: data.data_note || null,
      logic: 'shipped static/draft_board_core.js decisionScore + static/pick_score.js, unmodified',
      excluded_terms: 'waitPenalty (needs live observed-draft survival state), byeSeverityPenalty (needs live bye-cover state) and the Pick Score tier-cliff flag are 0/false in replay; the Decision Score terms are bounded (<=10 and <=4 points) and every exclusion applies identically to taken and alternative rows',
      bands: { none: '<4', modest: '4-9', material: '9-15', severe: '>=15' },
    },
    summary: summarize(allRows, perDraft),
    rows: allRows,
  };
  const text = JSON.stringify(report, null, 1);
  if (args.out) fs.writeFileSync(path.resolve(args.out), text + '\n');
  if (args.md) {
    const s = report.summary;
    const lines = ['# Student B — Decision Score replay (shipped logic)', '',
      `Contexts: ${args.contexts}${report.manifest.fixture_based ? ' (FIXTURE-BASED)' : ''}`,
      `Picks scored: ${s.picks_scored} · mean opportunity cost: ${s.mean_opportunity_cost}`,
      '', '| band | n | % |', '|---|---|---|'];
    for (const [k, v] of Object.entries(s.bands)) lines.push(`| ${k} | ${v.n} | ${v.pct} |`);
    lines.push('', `Material+severe share: ${s.material_or_severe_pct}%`);
    fs.writeFileSync(path.resolve(args.md), lines.join('\n') + '\n');
  }
  console.log(text);
}

try { main(); } catch (err) { console.error(err.message); process.exitCode = 1; }
