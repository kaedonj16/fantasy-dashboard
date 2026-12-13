"""Frontend behavior for punt / kickoff retention (Node harnesses).

Runs the REAL shipped functions extracted from static/scorezone.js
(brace-matched, not reimplemented) and static/app.js (the field-board
helper slice, same as test_field_board_pin.py):

- a routine kick payload produces a transition event (never a card),
  hidden by player filters;
- a special kick with no player rows produces a special-teams card
  headlined by the returner;
- a kick row arriving after its play's card stamps that card;
- repeat polls do not re-emit kick events;
- the field board reads a kickoff group as kind 'kickoff' and draws
  the kick flight arc for a live kickoff and for a drive-ending punt.
"""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")

FEED_PRELUDE = r"""
import { readFileSync } from 'node:fs';
const SRC = readFileSync(new URL('../static/scorezone.js', import.meta.url), 'utf8');
function extract(name) {
  const marker = 'function ' + name + '(';
  const start = SRC.indexOf(marker);
  if (start < 0) throw new Error('function ' + name + ' not found');
  let depth = 0;
  for (let j = SRC.indexOf('{', start); j < SRC.length; j++) {
    const c = SRC[j];
    if (c === '{') depth++;
    else if (c === '}') { depth--; if (depth === 0) return SRC.slice(start, j + 1); }
  }
  throw new Error('unbalanced braces extracting ' + name);
}
const FN_NAMES = ['_esc', '_n', '_quarterNumber', '_clockSecs', '_kickoffEpoch',
  '_playWallTime', '_stableString', '_contributionCompare', '_name', '_pos',
  '_team', '_rosterOf', '_ownerName', '_leagueOfRid', '_pidFromPlayName', '_nflPlayKey',
  '_contributionKey', '_kickSyntheticEvent', '_eventsFromPbp', '_isBigPlay',
  '_eventMatches', '_eventHtml', '_fmtQuarter', '_downDist'];
eval(FN_NAMES.map(extract).join('\n') + '\n'
  + FN_NAMES.map(function(n) { return 'globalThis.' + n + ' = ' + n + ';'; }).join('\n'));
const { _esc, _n, _quarterNumber, _clockSecs, _kickoffEpoch, _playWallTime,
  _stableString, _contributionCompare, _name, _pos, _team, _rosterOf, _ownerName,
  _leagueOfRid, _pidFromPlayName, _nflPlayKey, _contributionKey,
  _kickSyntheticEvent, _eventsFromPbp, _isBigPlay, _eventMatches,
  _eventHtml, _fmtQuarter, _downDist } = globalThis;

// Stubbed module scope.
var _state = { player_info: {}, matchups: [], games: {} };
var _scope = 'league';
var _filters = { nfl: 'all', rostered: 'all', pos: 'all', stat: 'all' };
var _myTeamOnly = false, _bigPlaysOnly = false, _heroMid = null;
var _openClipKey = null, _openClipSurface = null;
var _pbpGames = {}, _contributionsByKey = {}, _pbpHistory = [];
var _seenContributions = new Set(), _seenPlayIds = new Set();
var _playGroupsByKey = {}, _kickEventsByKey = {};
function _totalPtsForPid(pid, scoring, data) { return 12.5; }
function _heroMatchupPids() { return new Set(['gipson1']); }
function _isInRedZone() { return false; }
function _scoreStrForEvent() { return ''; }
function _cumeLine() { return ''; }
function _secondaryContributors() { return []; }
function _fmtFantasyTotal(v) { return String(v); }
function _fmtFantasyDelta(v) { return String(v); }
var window = {};
"""


def _run_feed(body: str) -> dict:
    script = FEED_PRELUDE + body
    path = ROOT / "tests" / "_pk_feed_harness_tmp.mjs"
    path.write_text(script, encoding="utf-8")
    try:
        out = subprocess.check_output(
            ["node", str(path)], text=True, cwd=str(ROOT / "tests")
        )
    finally:
        path.unlink(missing_ok=True)
    return json.loads(out.strip().splitlines()[-1])


@needs_node
def test_routine_punt_becomes_a_transition_not_a_card():
    out = _run_feed(r"""
const GID = '20261129_NO@CIN';
const data = {
  pbp_by_game: { [GID]: [{
    play_id: 'p1', seq: 10, team: 'CIN', quarter: 'Q2', clock: '7:41',
    down: '4', distance: '14', yard_line: 'CIN 5', end_yard_line: 'NO 32',
    play_text: 'R.Rehkow punts 79 yards to NO 16. B.Brown pushed ob at NO 32 for 16 yards.',
    stat_line: {}, is_td: false, play_kind: 'punt',
    kick: { kind: 'punt', special: null, return_yards: 16,
      returner_pid: 'brown1', returner_name: 'Brandon Brown',
      kick_team: 'CIN', recv_team: 'NO', headline_team: '',
      touchback: false, fair_catch: false, downed: false,
      out_of_bounds: false, from_label: 'CIN 5' }
  }]},
  player_info: { brown1: { name: 'Brandon Brown', team: 'NO', pos: 'WR', game_id: GID } },
  games: { [GID]: { game_time_epoch: 1760000000 } },
  scoring: {}
};
const tags = { pidToRoster: {}, my: new Set(), opp: new Set() };
const scFor = function() { return {}; };
const evs = _eventsFromPbp(data, tags, scFor);
const ev = evs[0] || {};
const again = _eventsFromPbp(data, tags, scFor);
const html = _eventHtml(ev, false);
const matchesPlain = _eventMatches(ev);
_myTeamOnly = true;
const matchesMine = _eventMatches(ev);
_myTeamOnly = false;
_filters.nfl = 'other-game';
const matchesOtherGame = _eventMatches(ev);
_filters.nfl = GID;
const matchesOwnGame = _eventMatches(ev);
_filters.nfl = 'all';
console.log(JSON.stringify({
  count: evs.length, kind: ev.kind, transition: !!ev.transition,
  desc: ev.desc, pid: ev.pid, again: again.length,
  htmlStarts: html.slice(0, 30), htmlHasCard: html.indexOf('rz-event ') >= 0,
  matchesPlain, matchesMine, matchesOtherGame, matchesOwnGame
}));
""")
    assert out["count"] == 1
    assert out["kind"] == "transition" and out["transition"] is True
    assert out["desc"] == "Punt · NO ball at its 32"
    assert out["pid"] == ""
    assert out["again"] == 0  # repeat poll: no duplicate transition
    assert out["htmlStarts"].startswith('<div class="rz-transition">')
    assert out["htmlHasCard"] is False
    assert out["matchesPlain"] is True
    assert out["matchesMine"] is False       # not a My Team player card
    assert out["matchesOtherGame"] is False  # NFL filter still applies
    assert out["matchesOwnGame"] is True


@needs_node
def test_special_kick_without_rows_becomes_special_teams_card():
    out = _run_feed(r"""
const GID = '20261129_NYG@IND';
const data = {
  pbp_by_game: { [GID]: [{
    play_id: 'k1', seq: 20, team: 'NYG', quarter: 'Q3', clock: '2:00',
    down: '', distance: '', yard_line: '', end_yard_line: 'NYG 44',
    play_text: 'S.Shrader kicks 57 yards from IND 35 to NYG 8. X.Gipson to NYG 44 for 36 yards.',
    stat_line: {}, is_td: false, play_kind: 'kickoff',
    kick: { kind: 'kickoff', special: 'big_return', return_yards: 36,
      returner_pid: 'gipson1', returner_name: 'Xavier Gipson',
      kick_team: 'IND', recv_team: 'NYG', headline_team: 'NYG',
      touchback: false, fair_catch: false, downed: false,
      out_of_bounds: false, from_label: 'IND 35' }
  }]},
  player_info: { gipson1: { name: 'Xavier Gipson', team: 'NYG', pos: 'WR', game_id: GID } },
  games: { [GID]: { game_time_epoch: 1760000000 } },
  scoring: {}
};
const tags = { pidToRoster: { gipson1: 'r1' }, my: new Set(['r1']), opp: new Set() };
_state.player_info = data.player_info;  // production: _state IS the polled payload
const scFor = function() { return {}; };
const evs = _eventsFromPbp(data, tags, scFor);
const ev = evs[0] || {};
const html = _eventHtml(ev, false);
_myTeamOnly = true;
const matchesMine = _eventMatches(ev);
console.log(JSON.stringify({
  count: evs.length, kind: ev.kind, special: ev.specialTeams,
  pid: ev.pid, mine: !!ev.mine, matchesMine,
  htmlHasChip: html.indexOf('SPECIAL TEAMS') >= 0,
  htmlHasStClass: html.indexOf('rz-event-st') >= 0,
  htmlNamesReturner: html.indexOf('Xavier Gipson') >= 0
}));
""")
    assert out["count"] == 1
    assert out["kind"] == "special" and out["special"] == "big_return"
    assert out["pid"] == "gipson1" and out["mine"] is True
    assert out["matchesMine"] is True  # a real player card: filters apply normally
    assert out["htmlHasChip"] is True and out["htmlHasStClass"] is True
    assert out["htmlNamesReturner"] is True


@needs_node
def test_kick_row_arriving_late_stamps_the_existing_card():
    out = _run_feed(r"""
const GID = '20261129_NYG@IND';
const KEY = GID + ':td1';
_playGroupsByKey[KEY] = {
  contributionsByKey: {}, needsUpdate: false, gameId: GID,
  primaryEvent: { pid: 'nygdst', playId: KEY, kind: 'td', isNullified: false }
};
const data = {
  pbp_by_game: { [GID]: [{
    play_id: 'td1', seq: 30, team: 'IND', quarter: 'Q4', clock: '1:00',
    down: '4', distance: '9', yard_line: 'IND 31', end_yard_line: '',
    play_text: 'R.Sanchez punts 36 yards to NYG 33. X.Gipson for 67 yards, TOUCHDOWN.',
    stat_line: {}, is_td: true, play_kind: 'punt',
    kick: { kind: 'punt', special: 'return_td', return_yards: 67,
      returner_pid: 'gipson1', returner_name: 'Xavier Gipson',
      kick_team: 'IND', recv_team: 'NYG', headline_team: 'NYG',
      touchback: false, fair_catch: false, downed: false,
      out_of_bounds: false, from_label: 'IND 31' }
  }]},
  player_info: {}, games: { [GID]: { game_time_epoch: 1760000000 } }, scoring: {}
};
const tags = { pidToRoster: {}, my: new Set(), opp: new Set() };
const evs = _eventsFromPbp(data, tags, function() { return {}; });
const upd = evs[0] || {};
console.log(JSON.stringify({
  count: evs.length, isUpdate: !!upd.isUpdate,
  stamped: _playGroupsByKey[KEY].primaryEvent.specialTeams || '',
  updSpecial: upd.specialTeams || ''
}));
""")
    assert out["count"] == 1 and out["isUpdate"] is True
    assert out["stamped"] == "return_td" and out["updSpecial"] == "return_td"


# ── Field board (app.js helper slice, the test_field_board_pin pattern) ──

HELPERS = APP_JS[APP_JS.index("window._rzNormalizeTeam"): APP_JS.index("// Build a player's modal log")]

BOARD_PRELUDE = """
var window={};
var document={createElement:function(){var o={_t:''};
  Object.defineProperty(o,'textContent',{set:function(v){this._t=String(v);}});
  Object.defineProperty(o,'innerHTML',{get:function(){return this._t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}});
  return o;}};
""" + HELPERS + """
function R(id, seq, team, yl, eyl, pid, name, sl, text, extra) {
  return Object.assign({play_id: id, seq: seq, team: team, yard_line: yl, end_yard_line: eyl,
    pid: pid, name: name, stat_line: sl || {}, play_text: text || '', play_state: 'VALID'}, extra || {});
}
function G(poss, yl, down, dist) {
  return {game_id: 'g1', away: 'NE', home: 'LAC', status: 'live', possession: poss, yard_line: yl,
    down: down, distance: dist, field_position_reliable: true, game_quarter: 'Q2', game_clock: '8:14'};
}
var colors = {NE: '#002244', LAC: '#0080C6'};
function board(game, plays) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  return window._rzFieldBoardHtml(game, fp, d, colors, null,
    {latest: window._rzLatestPlay(game, plays), meta: null, groups: window._rzPlayGroups(plays),
     ended: d ? null : window._rzLastDriveEnd(game, fp, plays), key: 'k'});
}
"""


def _run_board(body: str) -> dict:
    return json.loads(subprocess.check_output(
        ["node", "-e", BOARD_PRELUDE + body], text=True))


@needs_node
def test_board_reads_kickoff_kind_and_draws_kickoff_flight():
    out = _run_board("""
var kickRow = R('k1', 5, 'LAC', '', 'LAC 28', '', '', {},
  'B.Kicker kicks 63 yards from NE 35 to LAC 2. R.Returner to LAC 28 for 26 yards.',
  {play_kind: 'kickoff', kick: {kind: 'kickoff', special: 'big_return', from_label: 'NE 35'}});
var o = {};
o.kind = window._rzReadPlay(window._rzPlayGroups([kickRow])[0], 'NE', 'LAC').kind;
o.html = board(G('LAC', 'LAC 28', 1, '10'), [kickRow]);
console.log(JSON.stringify({kind: o.kind, hasKickoffArc: o.html.indexOf('rz-fb2-kick is-kickoff') >= 0}));
""")
    assert out["kind"] == "kickoff"
    assert out["hasKickoffArc"] is True


@needs_node
def test_board_draws_punt_flight_for_drive_ending_punt():
    out = _run_board("""
var plays = [
  R(1, 1, 'NE', 'NE 23', 'NE 27', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 4},
    'R.Stevenson up the middle for 4 yards.'),
  R(2, 2, 'NE', 'NE 27', 'NE 40', '11564', 'Drake Maye', {pass_att: 1, pass_yds: 13},
    'D.Maye pass short left to S.Diggs for 13 yards.'),
  R(2, 2, 'NE', 'NE 27', 'NE 40', '2449', 'Stefon Diggs', {rec: 1, rec_yds: 13, targets: 1},
    'D.Maye pass short left to S.Diggs for 13 yards.'),
  R(3, 3, 'NE', 'NE 40', 'LAC 20', '', '', {},
    'P.Punter punts 40 yards to LAC 20, fair catch by R.Returner.',
    {play_kind: 'punt', kick: {kind: 'punt', special: null, from_label: 'NE 40'}})
];
var html = board(G('LAC', 'LAC 20', 1, '10'), plays);
console.log(JSON.stringify({hasPuntArc: html.indexOf('rz-fb2-kick is-punt') >= 0}));
""")
    assert out["hasPuntArc"] is True


@needs_node
def test_special_kick_unresolved_returner_never_headlines_numeric_id():
    # The WAS @ HOU screenshot (Q2 5:02): a big-return kickoff card
    # headlined "11320" -- Nikko Remigio's Sleeper ID -- with "0th & 0"
    # above it. The returner resolved server-side (returner_name is the
    # full name) but is absent from the client's player_info, so _name()
    # fell back to the pid itself and the kick's down "0" / distance "0"
    # rendered literally.
    out = _run_feed(r"""
const GID = '20261213_HOU@WAS';
const data = {
  pbp_by_game: { [GID]: [{
    play_id: 'k9', seq: 52, team: 'WAS', quarter: 'Q2', clock: '5:02',
    down: '0', distance: '0', yard_line: 'WAS 35', end_yard_line: 'HOU 35',
    play_text: 'D.Stevens kicks 66 yards from WAS 35 to HST -1. N.Remigio to HST 35 for 36 yards (V.Jefferson).',
    stat_line: {}, is_td: false, play_kind: 'kickoff',
    kick: { kind: 'kickoff', special: 'big_return', return_yards: 36,
      returner_pid: '11320', returner_name: 'Nikko Remigio',
      kick_team: 'WAS', recv_team: 'HOU', headline_team: 'HOU',
      touchback: false, fair_catch: false, downed: false,
      out_of_bounds: false, from_label: 'WAS 35' }
  }]},
  player_info: {},
  games: { [GID]: { game_time_epoch: 1760000000 } },
  scoring: {}
};
_state.player_info = {};  // the returner is in NO viewable player_info
const tags = { pidToRoster: {}, my: new Set(), opp: new Set() };
const scFor = function() { return {}; };
const evs = _eventsFromPbp(data, tags, scFor);
const ev = evs[0] || {};
const html = _eventHtml(ev, false);
// Fallback variants, direct synthetic-event calls with the same pid:
// only the booth abbreviation known, and nothing known at all.
const play = { seq: 53, quarter: 'Q2', clock: '5:02', down: '0', distance: '0',
  yard_line: 'WAS 35', end_yard_line: 'HOU 35', play_text: 'kick' };
const abbrevEv = _kickSyntheticEvent('kx1', play,
  { kind: 'kickoff', special: 'big_return', returner_pid: '11320',
    returner_name: 'N.Remigio', recv_team: 'HOU', headline_team: 'HOU' },
  GID, data, tags, scFor);
const bareEv = _kickSyntheticEvent('kx2', play,
  { kind: 'kickoff', special: 'big_return', returner_pid: '11320',
    returner_name: '', recv_team: 'HOU', headline_team: 'HOU' },
  GID, data, tags, scFor);
// Render-layer guard: even an event whose name IS the raw pid must not
// render it (return-TD headline path included).
const guardHtml = _eventHtml({
  pid: '11320', name: '11320', pos: '', nflTeam: 'HOU', kind: 'special',
  specialTeams: 'return_td',
  kick: { returner_pid: '11320', returner_name: 'N.Remigio' },
  pts: 0, totalPts: 0, desc: 'kick', statLine: {}, cume: null,
  gameQuarter: 'Q2', gameClock: '5:02', down: '0', distance: '0',
  yardLine: '', penalty: null, contributions: [], clipTweetId: ''
}, false);
console.log(JSON.stringify({
  name: ev.name, htmlNamesReturner: html.indexOf('Nikko Remigio') >= 0,
  htmlHasNumericHeadline: html.indexOf('>11320<') >= 0,
  htmlHas0th: html.indexOf('0th') >= 0,
  abbrevName: abbrevEv.name, bareName: bareEv.name,
  guardNamesAbbrev: guardHtml.indexOf('N.Remigio') >= 0,
  guardHasNumericHeadline: guardHtml.indexOf('>11320<') >= 0,
  ddZero: _downDist({ down: '0', distance: '0' }),
  ddAbsent: _downDist({ down: '', distance: '' }),
  ddControl: _downDist({ down: '3', distance: '7' }),
  ddPunt: _downDist({ down: '4', distance: '14' })
}));
""")
    assert out["name"] == "Nikko Remigio"
    assert out["htmlNamesReturner"] is True
    assert out["htmlHasNumericHeadline"] is False
    assert out["htmlHas0th"] is False
    assert out["abbrevName"] == "N.Remigio"
    assert out["bareName"] == "HOU DEF"
    assert out["guardNamesAbbrev"] is True
    assert out["guardHasNumericHeadline"] is False
    assert out["ddZero"] == "" and out["ddAbsent"] == ""
    assert out["ddControl"] == "3rd & 7"
    assert out["ddPunt"] == "4th & 14"


@needs_node
def test_game_sheet_down_dist_suppresses_zero_down():
    # app.js gsDownDist is the game sheet's copy of the same formatter:
    # the same kickoff down "0" must suppress there too, with a normal
    # down & distance as the control.
    script = r"""
import { readFileSync } from 'node:fs';
const SRC = readFileSync(new URL('../static/app.js', import.meta.url), 'utf8');
function extract(name) {
  const marker = 'function ' + name + '(';
  const start = SRC.indexOf(marker);
  if (start < 0) throw new Error('function ' + name + ' not found');
  let depth = 0;
  for (let j = SRC.indexOf('{', start); j < SRC.length; j++) {
    const c = SRC[j];
    if (c === '{') depth++;
    else if (c === '}') { depth--; if (depth === 0) return SRC.slice(start, j + 1); }
  }
  throw new Error('unbalanced braces extracting ' + name);
}
eval(extract('gsDownDist') + '\nglobalThis.gsDownDist = gsDownDist;');
const { gsDownDist } = globalThis;
console.log(JSON.stringify({
  zero: gsDownDist({ down: '0', distance: '0' }),
  absent: gsDownDist({ down: '', distance: '' }),
  control: gsDownDist({ down: '3', distance: '7' })
}));
"""
    path = ROOT / "tests" / "_pk_gs_harness_tmp.mjs"
    path.write_text(script, encoding="utf-8")
    try:
        out = subprocess.check_output(
            ["node", str(path)], text=True, cwd=str(ROOT / "tests")
        )
    finally:
        path.unlink(missing_ok=True)
    res = json.loads(out.strip().splitlines()[-1])
    assert res["zero"] == "" and res["absent"] == ""
    assert res["control"] == "3rd & 7"
    # The game-sheet card renderer guards its headline the same way.
    assert "esc(headName)" in APP_JS


def test_board_dispatch_and_css_wiring():
    # The arrival dispatch animates kickoffs like punts, and the CSS
    # draws / animates the kickoff arc (with a reduced-motion override).
    assert re.search(
        r"/\^\(penalty\|int\|fumble\|sack\|inc\|punt\|kickoff\|fg\)\$/", APP_JS)
    assert ".rz-fb2-kick.is-kickoff" in CSS
    assert ".rz-fb-ev-kickoff .rz-fb2-kick" in CSS
    assert ".rz-transition" in CSS and ".rz-event-stchip" in CSS
