// Single source of truth for the startup/redraft team-grade composite.
//
// Mirrors utils/draft_grade.py::dr_team_grade_score (and its dr_optimal_lineup /
// dr_slot_eligible / dr_lineup_score / dr_avg_top_n helpers). The draft room
// (browser) and the Teams-page /api/draft-grades (Python) both compute the team
// letter from this same math; tests/test_team_grade_parity.py runs this via Node
// against the Python copy and fails CI on any drift.
//
// Caps: startup 35/25/40 (value/starters/construction), redraft 20/50/30.
// picks items: { id, pos, ps, pn, val, ppg }. Returns the raw 0-100 composite
// breakdown { total, value, starter, balance, starterIds } or null.
(function (root, factory) {
  var api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.BRTeamGrade = api;
})(typeof self !== 'undefined' ? self : this, function () {
  function clamp01(x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
  function rnd(x) { return Math.floor(x + 0.5); }  // half-up, matching Python floor(x+0.5)

  function slotEligible(slot, pos) {
    pos = (pos || '').toUpperCase();
    if (pos === 'PK') pos = 'K';
    if (pos === 'D/ST' || pos === 'DST' || pos === 'D-ST') pos = 'DEF';
    if (slot === 'FLEX') return pos === 'RB' || pos === 'WR' || pos === 'TE';
    if (slot === 'RB_WR') return pos === 'RB' || pos === 'WR';
    if (slot === 'WR_TE') return pos === 'WR' || pos === 'TE';
    if (slot === 'RB_TE') return pos === 'RB' || pos === 'TE';
    if (slot === 'SF') return pos === 'QB' || pos === 'RB' || pos === 'WR' || pos === 'TE';
    return slot === pos;
  }

  function lineupScore(p) {
    if (!p) return -Infinity;
    if (p.ppg != null) return +p.ppg;
    return (p.val != null ? +p.val : 0) / 1000;
  }

  // Fill the most restrictive slots first with the highest-lineupScore eligible
  // player. Returns a set (object) of starter player-id strings.
  function optimalLineupIds(picks, slots) {
    var flex = { SF: 3, FLEX: 2, RB_WR: 1.5, WR_TE: 1.5, RB_TE: 1.5 };
    var order = slots.map(function (s, i) { return { slot: s, i: i }; });
    order.sort(function (a, b) { return (flex[a.slot] || 1) - (flex[b.slot] || 1) || a.i - b.i; });
    var used = {}, ids = {};
    order.forEach(function (o) {
      var best = -1, bestScore = -Infinity;
      for (var j = 0; j < picks.length; j++) {
        if (used[j] || !slotEligible(o.slot, String(picks[j].pos || ''))) continue;
        var sc = lineupScore(picks[j]);
        if (sc > bestScore) { bestScore = sc; best = j; }
      }
      if (best >= 0) { used[best] = true; ids[String(picks[best].id)] = true; }
    });
    return ids;
  }

  function avgTopN(arr, n) {
    if (!arr.length || n <= 0) return 0;
    var s = arr.slice().sort(function (a, b) { return b - a; }).slice(0, n);
    return s.length ? s.reduce(function (a, b) { return a + b; }, 0) / s.length : 0;
  }

  // Build a roster-valid league-wide starting field. A global top-N baseline is
  // position-blind and, for PPG, becomes an imaginary lineup dominated by QBs.
  // Live grades prefer peerStarterAvg (this draft's actual lineups). This
  // remains the fallback when the caller has a player pool but no per-team lists.
  function leagueLineupAvg(players, slots, numTeams, metric) {
    var eligible = [];
    (players || []).forEach(function (p, i) {
      if (p == null || p[metric] == null) return;
      eligible.push({ id: 'league-' + i, pos: p.pos, ppg: +p[metric] });
    });
    if (!eligible.length || !slots.length) return null;
    var leagueSlots = [];
    for (var n = 0; n < Math.max(+numTeams || 1, 1); n++) leagueSlots = leagueSlots.concat(slots);
    var selected = optimalLineupIds(eligible, leagueSlots);
    var vals = eligible.filter(function (p) { return selected[String(p.id)]; })
      .map(function (p) { return p.ppg; });
    return vals.length ? vals.reduce(function (a, b) { return a + b; }, 0) / vals.length : null;
  }

  function starterMetricAvg(picks, slots, metric) {
    if (!picks || !picks.length || !slots || !slots.length) return null;
    var ids = optimalLineupIds(picks, slots);
    var vals = [];
    picks.forEach(function (p) {
      if (!ids[String(p.id)] || p[metric] == null) return;
      vals.push(+p[metric]);
    });
    return vals.length ? vals.reduce(function (a, b) { return a + b; }, 0) / vals.length : null;
  }

  function weightedPickScore(picks, slots, numTeams, sf, tep) {
    if (!picks || !picks.length) return null;
    var starterIds = optimalLineupIds(picks, slots || []);
    var isSf = (slots || []).indexOf('SF') >= 0 || !!sf;
    var benchByPos = { QB: [], RB: [], WR: [], TE: [] };
    picks.forEach(function (p) {
      var pos = String(p.pos || '').toUpperCase();
      if (benchByPos[pos] && !starterIds[String(p.id)]) benchByPos[pos].push(p);
    });
    Object.keys(benchByPos).forEach(function (pos) {
      benchByPos[pos].sort(function (a, b) { return lineupScore(b) - lineupScore(a); });
    });
    function benchUtility(p) {
      var pos = String(p.pos || '').toUpperCase();
      var idx = benchByPos[pos] ? benchByPos[pos].indexOf(p) : -1;
      if (pos === 'QB') return idx === 0 ? (isSf ? 0.78 : 0.32) : (isSf ? 0.55 : 0.12);
      if (pos === 'TE') return idx === 0 ? (tep > 0 ? 0.72 : 0.32) : (tep > 0 ? 0.48 : 0.16);
      if (pos === 'RB') return idx === 0 ? 0.82 : 0.68;
      if (pos === 'WR') return idx === 0 ? 0.78 : 0.64;
      return 0;
    }
    var flexCovers = { RB: {FLEX:1, RB_WR:1, RB_TE:1}, WR: {FLEX:1, RB_WR:1, WR_TE:1} };
    function hasFlexFor(pos) {
      var wanted = flexCovers[pos] || {FLEX:1};
      return (slots || []).some(function (s) { return wanted[s]; });
    }
    function roleOf(p) {
      if (starterIds[String(p.id)]) return 'starter';
      var pos = String(p.pos || '').toUpperCase();
      var arr = benchByPos[pos] || [];
      var idx = arr.indexOf(p);
      if (pos === 'RB' || pos === 'WR') {
        if (idx === 0) return 'primary';
        if (idx === 1 && hasFlexFor(pos)) return 'primary';
        return 'fringe';
      }
      return idx === 0 ? 'primary' : 'fringe';
    }
    var wSum = 0, wTot = 0;
    picks.forEach(function (x) {
      if (x.ps == null || ['K', 'DEF', 'DST', 'D/ST'].indexOf(String(x.pos || '').toUpperCase()) >= 0) return;
      var r = Math.max(1, Math.ceil((x.pn || 1) / Math.max(numTeams, 1)));
      // Forward pick asset (pos PICK): counts toward the VALUE component
      // ONLY, on its own explicit branch -- primary role weight with full
      // utility, because a future 1st's whole market value is realizable
      // (draft the rookie or trade the pick), unlike a bench body. It is
      // never a starter (optimalLineupIds cannot select PICK), never enters
      // benchByPos, and adds nothing to Construction's position counts.
      var isAsset = String(x.pos || '').toUpperCase() === 'PICK';
      var role = isAsset ? 'primary' : roleOf(x), rw = role === 'starter' ? 1 : role === 'primary' ? 0.55 : 0.18;
      var util = isAsset ? 1 : (role === 'starter' ? 1 : benchUtility(x));
      var wt = (1 / Math.pow(1 + (r - 1) / 5, 0.85)) * rw * (0.55 + 0.45 * util);
      wSum += (+x.ps) * wt; wTot += wt;
    });
    if (wTot > 0) return wSum / wTot;
    var avgPsVals = picks.filter(function (p) { return p.ps != null; }).map(function (p) { return +p.ps; });
    return avgPsVals.length ? avgPsVals.reduce(function (a, b) { return a + b; }, 0) / avgPsVals.length : null;
  }

  function peerValuePs(teams, slots, numTeams, sf, tep) {
    var avgs = [];
    (teams || []).forEach(function (picks) {
      var avg = weightedPickScore(picks, slots, numTeams, sf, tep);
      if (avg != null) avgs.push(avg);
    });
    return avgs.length ? avgs.reduce(function (a, b) { return a + b; }, 0) / avgs.length : null;
  }

  function peerStarterAvg(teams, slots, metric) {
    var avgs = [];
    (teams || []).forEach(function (picks) {
      var avg = starterMetricAvg(picks, slots, metric);
      if (avg != null) avgs.push(avg);
    });
    return avgs.length ? avgs.reduce(function (a, b) { return a + b; }, 0) / avgs.length : null;
  }

  // Prefer this draft's actual lineups, then a roster-valid pool field, then
  // a position-blind top-N list.
  function resolveStrengthBaseline(slots, numTeams, metric, options) {
    options = options || {};
    if (options.peerAvg != null && options.peerAvg > 0) return +options.peerAvg;
    if (options.leagueTeams) {
      var peer = peerStarterAvg(options.leagueTeams, slots, metric);
      if (peer != null && peer > 0) return peer;
    }
    var field = leagueLineupAvg(options.leaguePlayers, slots, numTeams, metric);
    if (field != null && field > 0) return field;
    var nStart = Math.max(+numTeams || 1, 1) * (slots || []).length;
    var top = avgTopN(options.leagueList || [], nStart);
    return top > 0 ? top : null;
  }

  // Value / Starters / Construction caps. Must match utils/draft_grade.py
  // DR_SPLIT_* / DR_CONSTRUCTION_* (pinned by tests/test_team_grade_parity.py).
  var SPLIT_STARTUP = [35, 25, 40];
  var SPLIT_REDRAFT = [20, 50, 30];
  var CONSTRUCTION_STARTUP = [0.45, 0.30, 0.25];
  var CONSTRUCTION_REDRAFT = [0.70, 0.20, 0.10];

  function teamGradeComposite(picks, slots, targets, numTeams, draftType, leaguePpg, leagueVal, leaguePlayers, options) {
    if (!picks || !picks.length) return null;
    options = options || {};
    var redraft = draftType === 'redraft';
    var split = options.splitOverride || (redraft ? SPLIT_REDRAFT : SPLIT_STARTUP);
    var valueWeight = split[0], starterWeight = split[1], balanceWeight = split[2];
    var starterIds = optimalLineupIds(picks, slots);
    var nStartFilled = 0;
    for (var _k in starterIds) if (starterIds.hasOwnProperty(_k)) nStartFilled++;
    var coverage = slots.length ? nStartFilled / slots.length : 0;
    options = options || {};
    var sf = slots.indexOf('SF') >= 0 || !!options.sf, tep = +options.tep || 0;
    var benchByPos = { QB: [], RB: [], WR: [], TE: [] };
    picks.forEach(function(p){
      var pos = String(p.pos || '').toUpperCase();
      if (benchByPos[pos] && !starterIds[String(p.id)]) benchByPos[pos].push(p);
    });
    Object.keys(benchByPos).forEach(function(pos){ benchByPos[pos].sort(function(a,b){ return lineupScore(b)-lineupScore(a); }); });
    function benchUtility(p) {
      var pos = String(p.pos || '').toUpperCase(), idx = benchByPos[pos] ? benchByPos[pos].indexOf(p) : -1;
      if (pos === 'QB') return idx === 0 ? (sf ? 0.78 : 0.32) : (sf ? 0.55 : 0.12);
      if (pos === 'TE') return idx === 0 ? (tep > 0 ? 0.72 : 0.32) : (tep > 0 ? 0.48 : 0.16);
      if (pos === 'RB') return idx === 0 ? 0.82 : 0.68;
      if (pos === 'WR') return idx === 0 ? 0.78 : 0.64;
      return 0;
    }
    var flexCovers = { RB: {FLEX:1, RB_WR:1, RB_TE:1}, WR: {FLEX:1, RB_WR:1, WR_TE:1} };
    function hasFlexFor(pos) {
      var wanted = flexCovers[pos] || {FLEX:1};
      return (slots || []).some(function (s) { return wanted[s]; });
    }
    function roleOf(p) {
      if (starterIds[String(p.id)]) return 'starter';
      var pos = String(p.pos || '').toUpperCase();
      var arr = benchByPos[pos] || [];
      var idx = arr.indexOf(p);
      // RB3/WR4 (first bench) are primary cover. A second RB/WR is still
      // primary when a flex that can start them exists -- injury/bye path.
      if (pos === 'RB' || pos === 'WR') {
        if (idx === 0) return 'primary';
        if (idx === 1 && hasFlexFor(pos)) return 'primary';
        return 'fringe';
      }
      return idx === 0 ? 'primary' : 'fringe';
    }

    // 1) Pick-score value vs this league's average (same 80–120% band as Starters).
    var starterAvgPs = weightedPickScore(picks, slots, numTeams, sf, tep);
    var leaguePsAvg = options.peerValuePs;
    if ((leaguePsAvg == null || leaguePsAvg <= 0) && options.leagueTeams) {
      leaguePsAvg = peerValuePs(options.leagueTeams, slots, numTeams, sf, tep);
    }
    var valuePts;
    if (starterAvgPs == null) valuePts = Math.floor(valueWeight / 2);
    else if (leaguePsAvg != null && leaguePsAvg > 0) {
      valuePts = rnd(clamp01((starterAvgPs / leaguePsAvg - 0.80) / 0.40) * valueWeight);
    } else {
      valuePts = rnd(clamp01(starterAvgPs / 100) * valueWeight);
    }
    var avgPsVals = picks.filter(function (p) { return p.ps != null; }).map(function (p) { return +p.ps; });
    var avgPs = avgPsVals.length ? avgPsVals.reduce(function (a, b) { return a + b; }, 0) / avgPsVals.length : null;

    // 2) Starting-lineup strength vs this league's average starting lineup.
    var starterArr = picks.filter(function (p) { return starterIds[String(p.id)]; });
    var myPpgs = starterArr.filter(function (p) { return p.ppg != null; }).map(function (p) { return +p.ppg; });
    var ppgRatio = null;
    if (myPpgs.length >= Math.max(2, Math.floor(starterArr.length * 0.5))) {
      var myPpgAvg = myPpgs.reduce(function (a, b) { return a + b; }, 0) / myPpgs.length;
      var leaguePpgAvg = resolveStrengthBaseline(slots, numTeams, 'ppg', {
        peerAvg: options.peerStarterPpg, leagueTeams: options.leagueTeams,
        leaguePlayers: leaguePlayers, leagueList: leaguePpg
      });
      if (leaguePpgAvg != null && leaguePpgAvg > 0) {
        ppgRatio = myPpgAvg / leaguePpgAvg;
        // Redraft playoff odds sum every starting slot (empty = 0). Scale the
        // filled-starter average by coverage so a finished stars-and-scrubs
        // roster with holes doesn't outrank a complete one on mean PPG alone.
        // Only apply once the team has had enough picks to fill those slots --
        // mid-draft every roster has holes, and raw coverage (2/8 at the start
        // of round 3) zeros the 50-pt starter term and prints F for the whole
        // league.
        if (redraft && slots.length && picks.length >= slots.length) {
          ppgRatio *= coverage;
        }
      }
    }
    var myValAvg = starterArr.length
      ? starterArr.reduce(function (a, p) { return a + (+p.val || 0); }, 0) / starterArr.length : 0;
    var leagueValAvg = resolveStrengthBaseline(slots, numTeams, 'val', {
      peerAvg: options.peerStarterVal, leagueTeams: options.leagueTeams,
      leaguePlayers: leaguePlayers, leagueList: leagueVal
    });
    var valueRatio = leagueValAvg != null && leagueValAvg > 0 ? myValAvg / leagueValAvg : null;
    var strengthRatio;
    if (redraft) {
      strengthRatio = ppgRatio != null ? ppgRatio : (valueRatio != null ? valueRatio : 0.80);
    } else if (ppgRatio != null && valueRatio != null) {
      strengthRatio = 0.6 * ppgRatio + 0.4 * valueRatio;
    } else {
      strengthRatio = ppgRatio != null ? ppgRatio : (valueRatio != null ? valueRatio : 0.80);
    }
    var starterPts = rnd(clamp01((strengthRatio - 0.80) / 0.40) * starterWeight);

    // 3) Construction: coverage + functional cover + efficient bench use.
    // Forward pick assets (pos PICK) are excluded here BY DESIGN, not by
    // accident of the position keys: they hold no lineup slot, cover no
    // position, and are not bench bodies -- their score and value already
    // counted toward the Value component above via weightedPickScore.
    var counts = { QB: 0, RB: 0, WR: 0, TE: 0 };
    picks.forEach(function (p) {
      var pos = String(p.pos || '').toUpperCase();
      if (counts[pos] != null) counts[pos]++;
    });
    var bench = picks.filter(function(p){ return !starterIds[String(p.id)] && ['QB','RB','WR','TE'].indexOf(String(p.pos || '').toUpperCase()) >= 0; });
    var utilVals = bench.map(benchUtility), efficiency = utilVals.length ? utilVals.reduce(function(a,b){return a+b;},0)/utilVals.length : 1;
    var primary = bench.filter(function(p){ return roleOf(p) === 'primary'; });
    var functionalDepth = primary.length ? primary.map(benchUtility).reduce(function(a,b){return a+b;},0)/primary.length : 0;
    var constructionRaw = redraft
      ? clamp01(0.45 * coverage + 0.35 * functionalDepth + 0.20 * efficiency)
      : (function(){
          var bsum=0,useful=0,graded=0; ['QB','RB','WR','TE'].forEach(function(pos){var t=targets[pos]||0;bsum+=t?Math.min(counts[pos],t)/t:0;useful+=Math.min(counts[pos],t+1);graded+=counts[pos];});
          var mix=CONSTRUCTION_STARTUP; var raw=mix[0]*coverage+mix[1]*(bsum/4)+mix[2]*(graded?useful/graded:1);
          // Learning loop (2026-12-02), startup only: credit early RB depth
          // (RBs through rounds 6/10 — the loop's strongest validated startup
          // construction signal, held-out confirmed). Must match
          // dr_team_grade_score in utils/draft.py exactly (parity-pinned).
          if (draftType === 'startup') {
            var rbW = sf ? 0.20 : 0.10, rb6 = 0, rb10 = 0, seenRbPn = false;
            picks.forEach(function(p){
              if (String(p.pos || '').toUpperCase() !== 'RB' || p.pn == null) return;
              seenRbPn = true;
              var rd = Math.ceil((+p.pn) / Math.max(1, numTeams || 12));
              if (rd <= 6) rb6++;
              if (rd <= 10) rb10++;
            });
            if (seenRbPn) {
              var rbDepth = clamp01(0.5 * (Math.min(rb6, 3) / 3) + 0.5 * (Math.min(rb10, 4) / 4));
              raw = clamp01((1 - rbW) * raw + rbW * rbDepth);
            }
          }
          return clamp01(raw);
        })();
    // Learning loop Batch 6 (2026-12-23), redraft only: K/DEF timing
    // deduction — 1 composite point per K/DEF pick taken before the
    // final two rounds, capped at 2 points, out of Construction.
    // Must match dr_team_grade_score in utils/draft.py exactly
    // (parity-pinned). Startup/rookie never see this term.
    if (redraft && balanceWeight) {
      var kdPns = [];
      picks.forEach(function(p){ if (p.pn != null) kdPns.push(+p.pn); });
      if (options.leagueTeams) {
        options.leagueTeams.forEach(function(t){ (t || []).forEach(function(p){ if (p.pn != null) kdPns.push(+p.pn); }); });
      }
      if (kdPns.length) {
        var kdNt = Math.max(1, numTeams || 12);
        var kdRounds = Math.ceil(Math.max.apply(null, kdPns) / kdNt);
        var kdEarly = 0;
        picks.forEach(function(p){
          var pos = String(p.pos || '').toUpperCase();
          if (['K','DEF','DST','D/ST'].indexOf(pos) < 0 || p.pn == null) return;
          if (Math.ceil((+p.pn) / kdNt) <= kdRounds - 2) kdEarly++;
        });
        if (kdEarly) {
          constructionRaw = clamp01(constructionRaw - Math.min(2, kdEarly) / balanceWeight);
        }
      }
    }
    var ramp = Math.min(1, picks.length / 8);
    var balancePts = rnd(((1 - ramp) * 0.85 + ramp * constructionRaw) * balanceWeight);

    return {
      total: valuePts + starterPts + balancePts,
      value: valuePts, starter: starterPts, balance: balancePts,
      strengthRatio: strengthRatio, avgPs: avgPs, starterIds: starterIds,
      functionalDepth: functionalDepth, benchEfficiency: efficiency,
    };
  }

  // Batch 5B horizon split: Outlook re-scores the same picks with
  // Value + Construction renormalized (35/40 -> 47/53), Starters
  // excluded. Startup only. Mirrors OUTLOOK_SPLIT in
  // utils/draft_db_grades.py (pinned by tests/test_team_grade_parity.py).
  var SPLIT_OUTLOOK = [47, 0, 53];
  function teamGradeOutlook(picks, slots, targets, numTeams, draftType, leaguePpg, leagueVal, leaguePlayers, options) {
    var o = {};
    options = options || {};
    for (var k in options) if (Object.prototype.hasOwnProperty.call(options, k)) o[k] = options[k];
    o.splitOverride = SPLIT_OUTLOOK;
    return teamGradeComposite(picks, slots, targets, numTeams, draftType, leaguePpg, leagueVal, leaguePlayers, o);
  }

  return {
    teamGradeComposite: teamGradeComposite,
    teamGradeOutlook: teamGradeOutlook,
    optimalLineupIds: optimalLineupIds,
    leagueLineupAvg: leagueLineupAvg,
    starterMetricAvg: starterMetricAvg,
    peerStarterAvg: peerStarterAvg,
    weightedPickScore: weightedPickScore,
    peerValuePs: peerValuePs,
    SPLIT_STARTUP: SPLIT_STARTUP,
    SPLIT_REDRAFT: SPLIT_REDRAFT,
    SPLIT_OUTLOOK: SPLIT_OUTLOOK,
  };
});
