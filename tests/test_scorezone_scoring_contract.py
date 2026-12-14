"""Regression coverage for ScoreZone's canonical PBP scoring and contributors."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RZ = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
APP = (ROOT / "static" / "app.js").read_text(encoding="utf-8")


def _js_between(start: str, end: str) -> str:
    return RZ[RZ.index(start):RZ.index(end, RZ.index(start))]


def _app_js_between(start: str, end: str) -> str:
    return APP[APP.index(start):APP.index(end, APP.index(start))]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_scorezone_scores_receptions_kicks_and_cumulative_lines_from_league_contract():
    scoring = _js_between("function _n(x)", "function _scoringForPid")
    script = f"""
{scoring}
var ppr = {{rec: 1, rec_yd: .1, rec_td: 6, bonus_rec_te: .5}};
var half = {{rec: .5, rec_yd: .1}};
var standard = {{rec: 0, rec_yd: .1}};
var kicking = {{fgm: 3, fgm_50p: 5, xpm: 1}};
// Split-bucket league (Blackedraw's live Sleeper shape): every kicking key is
// published, unused categories at an explicit 0 -- fgm_50p and fgm stay 0 while
// the split buckets carry the real rates. The 0s must not shadow them.
var split = {{fgm: 0, fgm_0_19: 3, fgm_20_29: 3, fgm_30_39: 3, fgm_40_49: 4,
  fgm_50_59: 5, fgm_50p: 0, fgm_60p: 6, fgm_yds: 0, xpm: 1}};
// Aggregate league, inverse shape: only fgm_50p is real, fgm_60p sits at 0.
var agg = {{fgm_50p: 5, fgm_60p: 0, xpm: 1}};
// Per-yard FG league: no flat fgm, no distance bucket -- points per made-FG yard.
var perYd = {{fgm_yds: 0.1, xpm: 1}};
// Missed-FG leagues: flat -1; distance-bucket (fgmiss_50p carries the rate,
// flat fgmiss published at 0); split-bucket (unused fgmiss keys at explicit
// 0 must not shadow the split buckets); and a league that scores misses at 0.
var missFlat = {{fgm: 3, fgmiss: -1, xpm: 1}};
var missBucket = {{fgm_50p: 5, fgmiss_50p: -1, fgmiss: 0, xpm: 1}};
var missSplit = {{fgm: 0, fgmiss: 0, fgmiss_50p: 0, fgmiss_50_59: -1,
  fgmiss_40_49: -1, xpm: 1}};
var missZero = {{fgm: 3, fgmiss: 0, xpm: 1}};
var missCumeScoring = {{fgm_40_49: 4, fgmiss: -1, xpm: 1}};
// The real Sleeper shape (see test_start_score_noncanonical_scoring): flat
// fgmiss -1 with EVERY bucket published at an explicit 0. A bucketed miss
// must fall through the 0 bucket to the flat -1, not score 0.
var missRealShape = {{fgmiss: -1, fgmiss_0_19: 0, fgmiss_20_29: 0,
  fgmiss_30_39: 0, fgmiss_40_49: 0, fgmiss_50_59: 0, fgmiss_50p: 0,
  fgmiss_60p: 0, xpm: 1}};
console.log(JSON.stringify({{
  ppr: _lineToPts({{rec: 1, rec_yds: 5}}, ppr, 'WR'),
  half: _lineToPts({{rec: 1, rec_yds: 5}}, half, 'WR'),
  standard: _lineToPts({{rec: 1, rec_yds: 5}}, standard, 'WR'),
  te: _lineToPts({{rec: 1, rec_yds: 5}}, ppr, 'TE'),
  wr: _lineToPts({{rec: 1, rec_yds: 5}}, ppr, 'WR'),
  made56: _lineToPts({{fgm: 1, fg_yds: 56, fgm_50_59: 1}}, kicking, 'K'),
  missed52: _lineToPts({{}}, kicking, 'K'),
  xp: _lineToPts({{xpm: 1}}, kicking, 'K'),
  recIncrement: _lineToPts({{rec: 5, rec_yds: 25}}, ppr, 'WR') - _lineToPts({{rec: 4, rec_yds: 20}}, ppr, 'WR'),
  fgIncrement: _lineToPts({{fgm: 2, fgm_50_59: 1, fgm_40_49: 1}}, kicking, 'K') - _lineToPts({{fgm: 1, fgm_40_49: 1}}, kicking, 'K'),
  noDouble: _lineToPts({{fgm: 1, fgm_50_59: 1}}, kicking, 'K'),
  // Per-yard league scores a 58-yd FG off its distance (the reported bug: this
  // used to be 0 because no fgm/bucket key matched). Box lines carry only
  // fg_long for a single kick, so that path must score too.
  perYdWithTotal: parseFloat(_lineToPts({{fgm: 1, fg_yds: 58}}, perYd, 'K').toFixed(2)),
  perYdFromLong: parseFloat(_lineToPts({{fgm: 1, fg_long: 58}}, perYd, 'K').toFixed(2)),
  perYdXp: _lineToPts({{xpm: 1}}, perYd, 'K'),
  // The reported live bug: a 55-yard FG in the split-bucket league scored 0
  // because the present-but-zero fgm_50p key shadowed fgm_50_59.
  split55: _lineToPts({{fgm: 1, fg_yds: 55, fgm_50_59: 1}}, split, 'K'),
  split62: _lineToPts({{fgm: 1, fg_yds: 62, fgm_60p: 1}}, split, 'K'),
  split45: _lineToPts({{fgm: 1, fg_yds: 45, fgm_40_49: 1}}, split, 'K'),
  splitXp: _lineToPts({{xpm: 1}}, split, 'K'),
  aggLong: _lineToPts({{fgm: 1, fg_yds: 62}}, agg, 'K'),
  zeroK: _lineToPts({{fgm: 1, fg_yds: 55, fgm_50_59: 1}},
                     {{fgm: 0, fgm_50p: 0, fgm_50_59: 0, xpm: 1}}, 'K'),
  // Missed FGs: PBP-shaped lines (fgmiss + bucket) score at the league's
  // miss rate for that distance; a miss is never scored as a make.
  missFlat47: _lineToPts({{fgmiss: 1, fgmiss_40_49: 1, fga: 1, fgmiss_yds: 47}}, missFlat, 'K'),
  missBucket52: _lineToPts({{fgmiss: 1, fgmiss_50_59: 1, fga: 1}}, missBucket, 'K'),
  missSplit52: _lineToPts({{fgmiss: 1, fgmiss_50_59: 1, fga: 1}}, missSplit, 'K'),
  // Line bucketed at the aggregate key: the explicit fgmiss_50p: 0 in the
  // split league must not shadow its real fgmiss_50_59 rate.
  missSplitShadow: _lineToPts({{fgmiss: 1, fgmiss_50p: 1, fga: 1}}, missSplit, 'K'),
  missRealShape47: _lineToPts({{fgmiss: 1, fgmiss_40_49: 1, fga: 1, fgmiss_yds: 47}}, missRealShape, 'K'),
  // A league that scores misses at 0: the miss changes nothing.
  missZeroRate: _lineToPts({{fgmiss: 1, fgmiss_40_49: 1, fga: 1}}, missZero, 'K'),
  // Box-score cumulative lines carry no fgmiss keys: misses are fga - fgm
  // at the flat rate, netted against the makes on the same line.
  missBoxFallback: _lineToPts({{fgm: 2, fga: 3}}, missFlat, 'K'),
  missBoxFallbackZero: _lineToPts({{fgm: 2, fga: 3}}, missZero, 'K'),
  // Cumulative PBP line: bucketed miss at its bucket rate plus the
  // unbucketed remainder at the flat rate, netted against the make.
  missCume: _lineToPts({{fgm: 1, fgm_40_49: 1, fgmiss: 2, fgmiss_40_49: 1, fga: 2}},
                       missCumeScoring, 'K')
}}));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert out == {
        "ppr": 1.5, "half": 1.0, "standard": 0.5, "te": 2.0, "wr": 1.5,
        "made56": 5, "missed52": 0, "xp": 1, "recIncrement": 1.5,
        "fgIncrement": 5, "noDouble": 5,
        "perYdWithTotal": 5.8, "perYdFromLong": 5.8, "perYdXp": 1,
        "split55": 5, "split62": 6, "split45": 4, "splitXp": 1,
        "aggLong": 5, "zeroK": 0,
        "missFlat47": -1, "missBucket52": -1, "missSplit52": -1,
        "missSplitShadow": -1, "missRealShape47": -1, "missZeroRate": 0,
        "missBoxFallback": 5, "missBoxFallbackZero": 6, "missCume": 2,
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_player_modal_summary_scores_fgs_by_distance_and_per_yard():
    """The player-modal ScoreZone summary must score field goals the same way the
    feed does -- by distance bucket or per yard -- not at a flat `fgm` rate that
    Sleeper distance/per-yard leagues never define (the reported bug: a made FG
    showed 0 pts and no FGM row in the summary)."""
    fg = _app_js_between("function _rzFgRate(yds, s)", "// ── ScoreZone live player HTML")
    script = f"""
{fg}
var bucket = {{fgm_50p: 5, xpm: 1}};       // distance-bucket league
var perYd = {{fgm_yds: 0.1, xpm: 1}};      // per-yard league (no flat fgm)
var flat = {{fgm: 3, xpm: 1}};             // flat per-make league
// Split-bucket league (Blackedraw's live Sleeper shape): fgm_50p / fgm are
// published at 0 and must not shadow the split buckets that carry the rates.
var split = {{fgm: 0, fgm_40_49: 4, fgm_50_59: 5, fgm_50p: 0, fgm_60p: 6, xpm: 1}};
var agg = {{fgm_50p: 5, fgm_60p: 0, xpm: 1}};  // aggregate-only, inverse shape
var missFlat = {{fgm: 3, fgmiss: -1, xpm: 1}};
var missBucket = {{fgmiss_50p: -1, fgmiss: 0, xpm: 1}};
console.log(JSON.stringify({{
  bucket58: _rzFgPts({{fgm: 1, fg_long: 58}}, bucket),
  perYd58: parseFloat(_rzFgPts({{fgm: 1, fg_long: 58}}, perYd).toFixed(2)),
  flat: _rzFgPts({{fgm: 1, fg_long: 58}}, flat),
  noKickerScoring: _rzFgPts({{fgm: 1, fg_long: 58}}, {{xpm: 1}}),
  split55: _rzFgPts({{fgm: 1, fg_long: 55}}, split),
  split62: _rzFgPts({{fgm: 1, fg_long: 62}}, split),
  aggLong: _rzFgPts({{fgm: 1, fg_long: 62}}, agg),
  // Misses subtract in the modal mirror too: box lines via fga - fgm at the
  // flat rate, bucketed PBP lines at their bucket rate, nothing at a 0 rate.
  modalBoxMiss: _rzFgPts({{fgm: 2, fga: 3, fg_long: 44}}, missFlat),
  modalBucketMiss: _rzFgPts({{fgmiss: 1, fgmiss_50_59: 1, fga: 1}}, missBucket),
  modalZeroMiss: _rzFgPts({{fgm: 1, fga: 2, fg_long: 30}}, {{fgm: 3, fgmiss: 0, xpm: 1}})
}}));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert out == {"bucket58": 5, "perYd58": 5.8, "flat": 3, "noKickerScoring": 0,
                   "split55": 5, "split62": 6, "aggLong": 5,
                   "modalBoxMiss": 5, "modalBucketMiss": -1, "modalZeroMiss": 3}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_secondary_contributors_are_canonical_deduped_and_never_replace_primary():
    helper = _js_between("function _secondaryContributors", "function _eventHtml")
    script = f"""
function _n(x) {{ return parseFloat(x || 0) || 0; }}
{helper}
var ev = {{pid: 'wr', contributions: [
  {{pid: 'wr', pts: 9.3, line: {{rec_td: 1}}}},
  {{pid: 'qb', name: 'Quarterback', pts: 4.9, line: {{pass_td: 1}}}},
  {{pid: 'qb', name: 'Quarterback duplicate', pts: 4.9, line: {{pass_td: 1}}}},
  {{pid: 'k', name: 'Zero', pts: 0}}
]}};
console.log(JSON.stringify(_secondaryContributors(ev)));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert [row["pid"] for row in out] == ["qb"]
    assert out[0]["pts"] == 4.9


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_boxscore_delta_miss_only_fires_only_when_league_penalizes():
    """Feed seam: _playsFromDiff's kicker branch. A miss-only box-score delta
    produces one negative-points card under a league that penalizes misses
    and NO event under a league that scores them at 0; a make and a miss in
    the same polling window keep one card with the net points."""
    scoring = _js_between("function _n(x)", "function _scoringForPid")
    describe = _js_between("function _describe(d, pos)", "function _bigPlayFx")
    diff = _js_between("function _playsFromDiff", "function _pidFromPlayName")
    script = f"""
var _state = {{ player_info: {{}}, matchups: [], rosters: [] }};
function _pos(pid) {{ return 'K'; }}
function _name(pid) {{ return 'Test Kicker'; }}
function _team(pid) {{ return 'BUF'; }}
function _gameLine(pid) {{ return {{}}; }}
function _ownerName(rid) {{ return ''; }}
function _leagueOfRid(rid) {{ return ''; }}
function _totalPtsForPid(pid, scoring) {{ return 10; }}
{scoring}
{describe}
{diff}
var tags = {{ pidToRoster: {{}}, my: new Set(), opp: new Set() }};
var flat = {{fgm: 3, fgmiss: -1, xpm: 1}};
var zero = {{fgm: 3, fgmiss: 0, xpm: 1}};
function shape(evs) {{
  return evs.map(function(e) {{ return {{desc: e.desc, kind: e.kind, pts: e.pts}}; }});
}}
console.log(JSON.stringify({{
  // Box-shaped miss only (fga up, fgm flat): one -1 card.
  missOnlyFlat: shape(_playsFromDiff('k1',
    {{fgm: 1, fga: 1, xpm: 1}}, {{fgm: 1, fga: 2, xpm: 1}}, tags, flat)),
  // Same delta, league scores misses at 0: no card at all.
  missOnlyZero: shape(_playsFromDiff('k1',
    {{fgm: 1, fga: 1, xpm: 1}}, {{fgm: 1, fga: 2, xpm: 1}}, tags, zero)),
  // PBP-shaped miss only (fgmiss + bucket + its yardage): named distance.
  missOnlyPbp: shape(_playsFromDiff('k1',
    {{fgm: 0, fga: 0}}, {{fgmiss: 1, fgmiss_40_49: 1, fga: 1, fgmiss_yds: 47}},
    tags, flat)),
  missOnlyPbpZero: shape(_playsFromDiff('k1',
    {{fgm: 0, fga: 0}}, {{fgmiss: 1, fgmiss_40_49: 1, fga: 1, fgmiss_yds: 47}},
    tags, zero)),
  // Make + miss inside one window: the normal make card, net points (+3 -1).
  makeAndMiss: shape(_playsFromDiff('k1',
    {{fgm: 1, fga: 1}}, {{fgm: 2, fga: 3}}, tags, flat))
}}));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    assert out == {
        "missOnlyFlat": [
            {"desc": "Misses a field goal", "kind": "neg", "pts": -1}],
        "missOnlyZero": [],
        "missOnlyPbp": [
            {"desc": "Misses a 47-yard field goal", "kind": "neg", "pts": -1}],
        "missOnlyPbpZero": [],
        "makeAndMiss": [
            {"desc": "Drills a field goal", "kind": "gain", "pts": 2}],
    }


def test_scorezone_boundary_restamps_normalized_league_scoring_and_renders_context():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "normalize_league_scoring(" in app[app.index("def _scorezone_collect"):app.index("def _scorezone_fetch")]
    assert "function _secondaryContributors(ev)" in RZ
    # v3 look: contributors fold into the meta block as .rz-event-cume2.
    assert "rz-event-cume2" in RZ
    # Canonical groups continue to own the single top-level event identity.
    grouped = _js_between("function _eventsFromPbp", "function _detectChanges")
    assert "contributionsByKey" in grouped
    assert "playId: playKey" in grouped
