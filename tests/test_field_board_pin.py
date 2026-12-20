"""Field board pin, markers and motion (2026-11-29).

The ScoreZone field board's pin shows WHO the latest play was about, as a
headshot with initials / team-pin fallbacks; rostered starters get an
ownership ring and a points badge; penalties, turnovers and incompletions
get their own markers; and arrivals animate once (pass flight, run hop,
new-drive first snap, event drops) and never on first or repeat renders.
"""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")

HELPERS = APP_JS[APP_JS.index("window._rzNormalizeTeam"): APP_JS.index("// Build a player's modal log")]

PRELUDE = """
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
var ne = [R(1, 1, 'NE', 'NE 23', 'NE 27', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 4}),
  R(2, 2, 'NE', 'NE 27', 'LAC 29', '11564', 'Drake Maye', {pass_att: 1, pass_yds: 44}, 'D.Maye pass deep right to S.Diggs'),
  R(2, 2, 'NE', 'NE 27', 'LAC 29', '2449', 'Stefon Diggs', {rec: 1, rec_yds: 44, targets: 1}, 'D.Maye pass deep right to S.Diggs')];
function read(rows) {
  return window._rzReadPlay(window._rzPlayGroups(rows)[0], 'NE', 'LAC');
}
function board(game, plays, meta) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  return window._rzFieldBoardHtml(game, fp, d, colors, null,
    {latest: window._rzLatestPlay(game, plays), meta: meta, groups: window._rzPlayGroups(plays),
     ended: d ? null : window._rzLastDriveEnd(game, fp, plays), key: 'k'});
}
"""

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")


def _run(body):
    return json.loads(subprocess.check_output(["node", "-e", PRELUDE + body], text=True))


@needs_node
def test_read_play_kinds_and_pin_subjects():
    out = _run("""
var o = {};
o.run = read([ne[0]]);
o.pass = read(ne.slice(1));
o.inc = read([R(3, 3, 'NE', 'LAC 29', '', '11564', 'Drake Maye', {pass_att: 1}, 'D.Maye pass incomplete deep left to S.Diggs')]);
o.sack = read([R(4, 4, 'NE', 'LAC 29', 'LAC 36', '11564', 'Drake Maye', {}, 'D.Maye sacked at LAC 36 for -7 yards (K.Mack).'),
  R(4, 4, 'LAC', 'LAC 29', 'LAC 36', '99', 'Khalil Mack', {sacks: 1}, 'D.Maye sacked at LAC 36 for -7 yards (K.Mack).')]);
o.int = read([R(5, 5, 'NE', 'LAC 29', '', '11564', 'Drake Maye', {pass_att: 1, int: 1}, 'D.Maye pass short middle INTERCEPTED by D.James.')]);
o.fum = read([R(6, 6, 'NE', 'NE 40', '', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 3}, 'R.Stevenson up the middle, FUMBLES, recovered by LAC-D.James.')]);
o.fumKept = read([R(7, 7, 'NE', 'NE 40', '', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 3}, 'R.Stevenson FUMBLES, recovered by NE-D.Maye.')]);
o.pen = read([R(8, 8, '', 'LAC 29', '', '', '', {}, 'PENALTY on LAC-D.James, Defensive Holding, 5 yards, enforced at LAC 29 - No Play.', {play_state: 'NO_PLAY'})]);
o.declined = read([R(9, 9, 'NE', 'NE 27', 'LAC 29', '2449', 'Stefon Diggs', {rec: 1, rec_yds: 44}, 'pass to S.Diggs. PENALTY on LAC-T.Tampa, Defensive Pass Interference, declined.')]);
o.timeout = read([R(10, 10, '', '', '', '', '', {}, 'Timeout #1 by LAC at 08:14.')]);
o.latestSkipsTimeout = window._rzLatestPlay(G('NE', 'LAC 29', 1, '10'),
  ne.concat([R(10, 10, '', '', '', '', '', {}, 'Timeout #1 by LAC at 08:14.')])).kind;
console.log(JSON.stringify(o));
""")
    assert out["run"]["kind"] == "run" and out["run"]["actor"]["pid"] == "7611"
    # Completion: the receiver is the subject, not the QB.
    assert out["pass"]["kind"] == "pass" and out["pass"]["actor"]["pid"] == "2449"
    assert out["pass"]["yards"] == 44
    # Incompletion and sack: the QB.
    assert out["inc"]["kind"] == "inc" and out["inc"]["actor"]["pid"] == "11564"
    assert out["inc"]["incDepth"] == 20  # "deep"
    assert out["sack"]["kind"] == "sack" and out["sack"]["actor"]["pid"] == "11564"
    # Turnovers have no actor (possession flipped).
    assert out["int"]["kind"] == "int" and out["int"]["turnover"] and out["int"]["actor"] is None
    assert out["fum"]["kind"] == "fumble" and out["fum"]["turnover"]
    # A fumble the offence recovers is just the run.
    assert out["fumKept"]["kind"] == "run" and not out["fumKept"]["turnover"]
    assert out["pen"]["kind"] == "penalty" and out["pen"]["penalty"] == {"foul": "Defensive Holding", "yards": 5}
    assert out["pen"]["actor"] is None
    # A declined penalty changes nothing: the play is the completion.
    assert out["declined"]["kind"] == "pass" and out["declined"]["penalty"] is None
    assert out["timeout"]["narrative"] is True
    assert out["latestSkipsTimeout"] == "pass"


@needs_node
def test_player_pin_headshot_fallbacks_and_ownership_chip():
    out = _run("""
var o = {};
var meta = function(row) { return {pid: row.pid, name: row.name, own: row.pid === '2449' ? 'mine' : '', pts: 5.4}; };
var g = G('NE', 'LAC 29', 1, '10');
o.noThumb = board(g, ne, meta);
window.brPlayerThumbUrl = function(p) { return '/h/' + p.id + '.png'; };
o.mine = board(g, ne, meta);
o.opp = board(g, ne, function(row) { return {pid: row.pid, name: row.name, own: 'opp', pts: -1}; });
o.unowned = board(g, ne, function(row) { return {pid: row.pid, name: row.name, own: 'league', pts: 9}; });
o.noMeta = board(g, ne);
o.noPbp = board(g, []);
console.log(JSON.stringify(o));
""")
    mine = out["mine"]
    # Headshot over initials; the initials hide once it loads (transparent
    # PNGs) and come back if it fails.
    assert '<img class="rz-fb-pin-img" src="/h/2449.png"' in mine
    assert "classList.add('is-img')" in mine and "classList.add('is-noimg')" in mine
    assert '<span class="rz-fb-pin-init">SD</span>' in mine
    # v2: plain white ring; ownership is a chip in the label (site win / loss).
    assert "rz-fb-pin is-player" in mine and "--rz-fb-ring" not in mine
    assert '<span class="rz-fb-who">S.Diggs</span>' in mine and ">+44 pass<" in mine
    assert '<span class="rz-fb-own is-mine">+5.4 YOU</span>' in mine
    assert "rz-fb-pin-head is-player is-noimg" in out["noThumb"] and "rz-fb-pin-img" not in out["noThumb"]
    assert '<span class="rz-fb-own is-opp">−1.0 OPP</span>' in out["opp"]
    for key in ("unowned", "noMeta"):
        assert "rz-fb-own" not in out[key] and "rz-fb-pin-img" in out[key]
    assert re.search(r'class="rz-fb-pin-head"[^>]*>NE</span>', out["noPbp"])


@needs_node
def test_player_pin_prefers_espn_headshot_from_meta():
    out = _run("""
var o = {};
var seen = [];
window.brPlayerThumbUrl = function(p) {
  seen.push(p.espnHeadshot || '');
  return p.espnHeadshot ? 'https://a.espncdn.com/combiner/i?img=/i/headshots/nfl/players/full/123.png&w=160&scale=crop&cquality=100' : '/h/' + p.id + '.png';
};
var meta = function(row) { return {pid: row.pid, name: row.name,
  espnHeadshot: row.pid === '2449' ? 'https://a.espncdn.com/i/headshots/nfl/players/full/123.png' : ''}; };
var g = G('NE', 'LAC 29', 1, '10');
o.withEspn = board(g, ne, meta);
o.seen = seen;
console.log(JSON.stringify(o));
""")
    # The pin img is the hi-res combiner URL (its & is HTML-escaped in
    # the src attribute), and the thumb helper was actually handed the
    # ESPN photo (not left to its Sleeper fallback).
    assert "https://a.espncdn.com/combiner/i?img=/i/headshots/nfl/players/full/123.png&amp;w=160&amp;scale=crop&amp;cquality=100" in out["withEspn"]
    assert "https://a.espncdn.com/i/headshots/nfl/players/full/123.png" in out["seen"]


def test_espn_headshot_plumbed_through_payload_and_pin_meta():
    app_py = (ROOT / "app.py").read_text(encoding="utf-8")
    # Server: canonical resolver + both player_info builds in the collect.
    assert "def _rz_espn_headshot(pid, index=None):" in app_py
    collect = app_py[app_py.index("def _scorezone_collect("):app_py.index("def _scorezone_fetch(")]
    assert collect.count('"espnHeadshot": _rz_espn_headshot(pid, _rz_pidx)') == 2
    # Client: _fbPinMeta hands the payload's photo to the shared renderer.
    meta_block = SCOREZONE_JS[SCOREZONE_JS.index("function _fbPinMeta"):SCOREZONE_JS.index("function _boxScoreButtonHtml")]
    assert "espnHeadshot" in meta_block and "player_info" in meta_block


@needs_node
def test_markers_penalty_turnover_incompletion():
    out = _run("""
var o = {};
o.pen = board(G('NE', 'LAC 24', 1, '5'), ne.concat([R(3, 3, '', 'LAC 29', '', '', '',
  {}, 'PENALTY on LAC-D.James, Defensive Holding, 5 yards, enforced at LAC 29 - No Play.', {play_state: 'NO_PLAY'})]));
o.int = board(G('LAC', 'LAC 12', 1, '10'), ne.concat([R(3, 3, 'NE', 'LAC 29', 'LAC 12', '11564', 'Drake Maye',
  {pass_att: 1, int: 1}, 'D.Maye pass short middle INTERCEPTED by D.James.')]));
o.inc = board(G('NE', 'LAC 29', 2, '10'), ne.concat([R(3, 3, 'NE', 'LAC 29', 'LAC 29', '11564', 'Drake Maye',
  {pass_att: 1}, 'D.Maye pass incomplete short right.')]));
o.after = board(G('NE', 'LAC 20', 1, '10'), ne.concat([R(3, 3, 'NE', 'LAC 29', 'LAC 29', '11564', 'Drake Maye',
  {pass_att: 1}, 'D.Maye pass incomplete.'), R(4, 4, 'NE', 'LAC 29', 'LAC 20', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 9})]));
o.lifts = [window._rzBumpLift(0), window._rzBumpLift(9), window._rzBumpLift(44), window._rzBumpLift(99)];
o.clean = window._rzCleanPlayText('(Shotgun) D.Samuel left end to SEA 20 for 8 yards (J.Love).');
console.log(JSON.stringify(o));
""")
    pen = out["pen"]
    assert '<span class="rz-fb-pen">Defensive Holding, 5 yds</span>' in pen
    assert "rz-fb-penflag" in pen and re.search(r'class="rz-fb-pin-head"[^>]*>NE</span>', pen)
    # Turnover: callout, the new offence's team pin, and the finished
    # drive faded behind it without a duplicate INTERCEPTION chip.
    i = out["int"]
    assert '<span class="rz-fb-to">INTERCEPTED</span>' in i
    assert re.search(r'class="rz-fb-pin-head"[^>]*>LAC</span>', i) and "is-player" not in i
    assert "rz-fb2-line is-done" in i and "rz-fb-outcome" not in i
    # The pick is not offensive yardage: the finished drive is the 2 plays.
    assert "LAST DRIVE" in i and "2 plays, 48 yds" in i and "Interception." in i
    inc = out["inc"]
    assert ">INC<" in inc and 'class="rz-fb2-inc"' in inc and ">incomplete<" in inc
    after = out["after"]
    assert ">INC<" not in after and "rz-fb2-inc" not in after
    # Pass bumps: square-root growth, low, capped.
    assert out["lifts"] == [6, 15, 25.9, 34]
    assert out["clean"] == "D.Samuel left end to SEA 20 for 8 yards"


@needs_node
def test_drive_end_states_punt_and_field_goal():
    out = _run("""
var o = {};
var d2 = ne.concat([R(3, 3, 'NE', 'LAC 29', 'LAC 29', '11564', 'Drake Maye', {pass_att: 1}, 'D.Maye pass incomplete.', {down: 3, distance: 4})]);
var punt = d2.concat([R(4, 4, 'NE', 'LAC 29', 'LAC 10', '', '', {}, 'B.Baringer punts 19 yards to LAC 10, fair catch.', {down: 4, distance: 4})]);
o.punt = window._rzLastDriveEnd(G('LAC', 'LAC 10', 1, '10'), window._rzFieldPosition(G('LAC', 'LAC 10', 1, '10')), punt);
o.puntBoard = board(G('LAC', 'LAC 10', 1, '10'), punt);
var fgGood = d2.concat([R(4, 4, 'NE', 'LAC 29', '', '', '', {}, 'J.Slye 47 yard field goal is GOOD, Center-J.Cardona.', {down: 4, distance: 4})]);
var fgMiss = d2.concat([R(4, 4, 'NE', 'LAC 29', '', '', '', {}, 'J.Slye 47 yard field goal is No Good, Wide Right.', {down: 4, distance: 4})]);
o.fg = window._rzLastDriveEnd(G('LAC', 'LAC 30', 1, '10'), window._rzFieldPosition(G('LAC', 'LAC 30', 1, '10')), fgGood);
o.fgBoard = board(G('LAC', 'LAC 30', 1, '10'), fgGood);
o.missBoard = board(G('LAC', 'LAC 37', 1, '10'), fgMiss);
o.kinds = [window._rzReadPlay(window._rzPlayGroups([punt[4]])[0], 'NE', 'LAC').kind,
  window._rzReadPlay(window._rzPlayGroups([fgGood[4]])[0], 'NE', 'LAC').kind];
console.log(JSON.stringify(o));
""")
    p = out["punt"]
    assert p["team"] == "NE" and p["count"] == 3 and p["outcome"]["type"] == "punt"
    assert p["outcome"]["fromAbs"] == 71 and p["outcome"]["toAbs"] == 90
    pb = out["puntBoard"]
    assert "rz-fb2-line is-done" in pb and "rz-fb2-kick is-punt" in pb
    assert '>PUNT</span>' in pb and "LAST DRIVE" in pb and "Punt." in pb
    assert re.search(r'class="rz-fb-pin-head"[^>]*>LAC</span>', pb) and "LAC ball" in pb
    f = out["fg"]
    assert f["outcome"]["type"] == "fg" and f["outcome"]["good"] is True and f["outcome"]["dist"] == 47
    # Hold spot: 7 yards behind the line of scrimmage (NE attacks up-field).
    assert f["outcome"]["holdAbs"] == 64
    assert f["outcome"]["losAbs"] == 71
    fb = out["fgBoard"]
    assert "rz-fb2-kick is-fg is-good" in fb and ">GOOD · 47 YDS<" in fb
    assert "Field goal, 3 pts." in fb and "rz-fb-outcome" not in fb
    assert ">NO GOOD · 47 YDS<" in out["missBoard"] and "is-miss" in out["missBoard"]
    assert out["kinds"] == ["punt", "fg"]


@needs_node
def test_non_offensive_td_safety_and_downs_inc_fixes():
    """Audit siblings of the FG-state bug (2026-12-13), all verified
    missing on the pre-fix board: return TDs and pick-sixes got their
    arc / callout but no TD celebration (the celebration only existed
    for offensive drives); a drive ending in a safety got no outcome
    at all; and the INC throw never drew on a 4th-down incompletion
    because it required a current drive."""
    out = _run("""
var o = {};
function html(game, plays, anim, extra) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  var ex = {latest: window._rzLatestPlay(game, plays), groups: window._rzPlayGroups(plays),
    ended: d ? null : window._rzLastDriveEnd(game, fp, plays), key: 'k'};
  Object.assign(ex, extra || {});
  return window._rzFieldBoardHtml(game, fp, d, colors, anim, ex);
}
// Kickoff return TD: NE returns a LAC kickoff the length of the field.
var kickTd = [R(1, 1, 'LAC', 'LAC 35', 'LAC 0', '', '', {}, 'K.Kicker kicks 65 yards from LAC 35 to NE 0. R.Returner for 100 yards, TOUCHDOWN.', {play_kind: 'kickoff', is_td: true, kick: {from_label: 'LAC 35', is_td: true}}),
  R(1, 1, 'NE', 'LAC 35', 'LAC 0', '555', 'R.Returner', {}, 'K.Kicker kicks 65 yards from LAC 35 to NE 0. R.Returner for 100 yards, TOUCHDOWN.', {play_kind: 'kickoff', is_td: true, kick: {from_label: 'LAC 35', is_td: true}})];
o.kickTdArrival = html(G('LAC', 'LAC 35', 1, '10'), kickTd, {type: 'event'});
o.kickTdBackload = html(G('LAC', 'LAC 35', 1, '10'), kickTd, null, {spTdBackload: true});
o.kickTdSettled = html(G('LAC', 'LAC 35', 1, '10'), kickTd, null);
// Pick-six: Maye intercepted, James returns it to the NE goal line.
var pickSix = [R(1, 1, 'NE', 'NE 40', 'NE 45', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 5}, 'R.Stevenson run.'),
  R(2, 2, 'NE', 'NE 45', 'NE 0', '11564', 'Drake Maye', {pass_att: 1, int: 1}, 'D.Maye pass INTERCEPTED by D.James at LAC 40. D.James for 60 yards, TOUCHDOWN.', {is_td: true}),
  R(2, 2, 'LAC', 'NE 45', 'NE 0', '99', 'Derwin James', {int: 1, def_td: 1}, 'D.Maye pass INTERCEPTED by D.James at LAC 40. D.James for 60 yards, TOUCHDOWN.', {is_td: true})];
o.pickSixArrival = html(G('LAC', 'NE 35', 1, '10'), pickSix, {type: 'event'});
// Safety: Maye sacked in his own end zone, then the free kick.
var safety = [R(1, 1, 'NE', 'NE 30', 'NE 8', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 2}, 'R.Stevenson run.'),
  R(2, 2, 'NE', 'NE 8', 'NE 0', '11564', 'Drake Maye', {}, 'D.Maye sacked at NE 0 for -8 yards, SAFETY.'),
  R(2, 2, 'LAC', 'NE 8', 'NE 0', '98', 'K.Mack', {sacks: 1}, 'D.Maye sacked at NE 0 for -8 yards, SAFETY.'),
  R(3, 3, 'NE', 'NE 20', 'LAC 40', '', '', {}, 'P.Punter kicks 60 yards from NE 20 to LAC 40.', {play_kind: 'kickoff'})];
var fpS = window._rzFieldPosition(G('LAC', 'LAC 40', 1, '10'));
o.safetyEnd = window._rzLastDriveEnd(G('LAC', 'LAC 40', 1, '10'), fpS, safety);
o.safetyBoard = html(G('LAC', 'LAC 40', 1, '10'), safety, null);
// 4th-down incompletion: the throw that ends the drive.
var inc4 = [R(1, 1, 'NE', 'LAC 40', 'LAC 33', '2449', 'Stefon Diggs', {rec: 1, rec_yds: 7, targets: 1}, 'D.Maye pass to S.Diggs for 7 yards.'),
  R(2, 2, 'NE', 'LAC 33', '', '11564', 'Drake Maye', {pass_att: 1}, 'D.Maye pass incomplete deep left to S.Diggs.', {down: 4, distance: 3})];
o.incDowns = html(G('LAC', 'LAC 33', 1, '10'), inc4, null);
console.log(JSON.stringify(o));
""")
    for key in ("kickTdArrival", "kickTdBackload"):
        assert "rz-fb-tdflash" in out[key] and ">TOUCHDOWN<" in out[key], key
    # Settled renders stay static, same as an offensive TD.
    assert ">TOUCHDOWN<" not in out["kickTdSettled"]
    assert "rz-fb-tdflash" in out["pickSixArrival"] and ">TOUCHDOWN<" in out["pickSixArrival"]
    assert "INTERCEPTED" in out["pickSixArrival"]  # callout stays, the pill joins it
    assert out["safetyEnd"]["outcome"]["type"] == "safety"
    assert ">SAFETY</span>" in out["safetyBoard"] and "Safety." in out["safetyBoard"]
    assert "rz-fb2-inc" in out["incDowns"] and 'class="rz-fb-inc"' in out["incDowns"]


@needs_node
def test_fg_arc_renders_while_drive_still_current():
    """The finished-drive branch draws the FG arc + GOOD tag only after
    possession flips. Right after the kick the scoreboard still shows
    the kicking team in possession at the spot, the board is in its
    current-drive state, and no .rz-fb2-kick.is-fg existed for the
    rz-fb-ev-fg arrival animation to draw (HOU@WAS 2026-12-13: Stevens'
    made 24-yarder rendered as the sack before it). The live board now
    draws the same arc + tag while the drive is still current."""
    out = _run("""
var o = {};
var base = ne.concat([R(3, 3, 'NE', 'LAC 29', 'LAC 29', '11564', 'Drake Maye', {pass_att: 1}, 'D.Maye pass incomplete.', {down: 3, distance: 4})]);
var fgGood = base.concat([R(4, 4, 'NE', 'LAC 29', '', '777', 'J.Slye', {fgm: 1}, 'J.Slye 47 yard field goal is GOOD, Center-J.Cardona.', {down: 4, distance: 4})]);
var fgMiss = base.concat([R(4, 4, 'NE', 'LAC 29', '', '777', 'J.Slye', {fgm: 0}, 'J.Slye 47 yard field goal is No Good, Wide Right.', {down: 4, distance: 4})]);
o.good = board(G('NE', 'LAC 29', 4, '4'), fgGood);
o.miss = board(G('NE', 'LAC 29', 4, '4'), fgMiss);
console.log(JSON.stringify(o));
""")
    assert "rz-fb2-kick is-fg is-good" in out["good"] and ">GOOD · 47 YDS<" in out["good"]
    assert "LIVE DRIVE" in out["good"]  # still the current-drive state
    assert "rz-fb2-kick is-fg is-miss" in out["miss"] and ">NO GOOD · 47 YDS<" in out["miss"]
    # A field goal is the drive's own last play: the drive line, pin
    # and tag STAY, and the arc starts at the line of scrimmage --
    # exactly on the trail's last dot -- not from the hold spot 7
    # yards back and not placed by the kick's listed distance
    # (Kaedon, 2026-12-13).
    assert "rz-fb2-line" in out["good"] and "rz-fb-pin" in out["good"]
    dots = re.findall(r'class="rz-fb-dot[^"]*" cx="([\d.]+)"', out["good"])
    arc = re.search(r'rz-fb2-kick is-fg is-good" pathLength="1" d="M([\d.]+) ', out["good"])
    assert dots and arc and arc.group(1) == dots[-1]
    # The pin updates to the FG too: it is the kicker's player pin,
    # and the tag chip calls the kick, not the drive's last play.
    assert 'rz-fb-pin is-player' in out["good"] and "Slye" in out["good"]
    # The chip names the play type only; GOOD / NO GOOD reads once,
    # on the tag at the post.
    assert 'rz-fb-chip">FG<' in out["good"] and 'rz-fb-chip">FG<' in out["miss"]


@needs_node
def test_kickoff_clears_drive_line_but_punt_keeps_it():
    """Kickoff (Kaedon, 2026-12-13: "same with a kickoff"): while a
    kickoff is the latest play on a still-current drive, only the
    kick arc shows -- no trail, pin or tag from the drive before it.
    A punt is the drive's own last play, like a field goal, so its
    drive line STAYS and the punt arc aligns with it ("a punt should
    have the drive line too", NYG@SEA 2026-12-13)."""
    out = _run("""
var o = {};
var base = ne.concat([R(3, 3, 'NE', 'LAC 29', 'LAC 29', '11564', 'Drake Maye', {pass_att: 1}, 'D.Maye pass incomplete.', {down: 3, distance: 4})]);
var ko = base.concat([R(4, 4, 'NE', 'NE 35', 'LAC 6', '', '', {}, 'M.Gay kicks 59 yards from NE 35 to LAC 6, out of bounds.', {play_kind: 'kickoff', kick: {from_label: 'NE 35'}})]);
var punt = base.concat([R(4, 4, 'NE', 'LAC 29', 'LAC 10', '', '', {}, 'B.Baringer punts 19 yards to LAC 10, fair catch.', {play_kind: 'punt', kick: {from_label: 'LAC 29'}})]);
o.ko = board(G('NE', 'LAC 29', 4, '10'), ko);
o.punt = board(G('NE', 'LAC 29', 4, '4'), punt);
console.log(JSON.stringify(o));
""")
    assert "rz-fb2-kick is-kickoff" in out["ko"]
    assert "rz-fb2-kick is-punt" in out["punt"]
    for stale in ("rz-fb2-line", "rz-fb-dot", "rz-fb-pin", "rz-fb-ball",
                  "rz-fb-tag", "rz-fb-hit"):
        assert stale not in out["ko"], stale
    # Punt: drive line, dots and pin stay, with the arc over them.
    for kept in ("rz-fb2-line", "rz-fb-dot", "rz-fb-pin", "rz-fb-tag"):
        assert kept in out["punt"], kept


@needs_node
def test_tap_a_play_popovers():
    out = _run("""
var o = {};
var meta = function(row) { return {pid: row.pid, name: row.name, own: row.pid === '2449' ? 'mine' : '', pts: 6.4}; };
var plays = ne.map(function(r) { return Object.assign({}, r, {down: 1, distance: 10}); });
o.closed = board(G('NE', 'LAC 29', 1, '10'), plays, meta);
window._rzFbOpen = {k: 2};
o.open = board(G('NE', 'LAC 29', 1, '10'), plays, meta);
console.log(JSON.stringify(o));
""")
    c = out["closed"]
    assert c.count('<button type="button" class="rz-fb-hit"') == 2 and c.count('class="rz-fb-pop"') == 2
    assert 'aria-label="Play 2: D.Maye pass deep right to S.Diggs"' in c and "has-pop" not in c
    o = out["open"]
    assert 'data-fb-key="k"' in o and "has-pop" in o
    assert 'class="rz-fb-pop is-open" data-fb-seq="2"' in o and 'class="rz-fb2-hl is-open" data-fb-seq="2"' in o
    assert "Play 2 of 2 · 1st &amp; 10 · NE 27" in o
    assert '<span class="rz-fb-own is-mine">+6.4 YOU</span>' in o
    # One delegated, capture-phase handler keeps the open play per board.
    assert "window._rzFbTapBound = true;" in APP_JS and "window._rzFbOpen" in APP_JS


@needs_node
def test_arrivals_animate_once_with_the_right_motion():
    out = _run("""
function rb(game, plays, live) {
  return window._rzRenderGameBoard(game, {fieldBoard: true, fbLive: live, pbpPlays: plays});
}
var o = {};
o.base = rb(G('NE', 'NE 27', 2, '6'), ne.slice(0, 1), false);
o.pass = rb(G('NE', 'LAC 29', 1, '10'), ne, true);
o.passRepeat = rb(G('NE', 'LAC 29', 1, '10'), ne, true);
var pen = ne.concat([R(3, 3, '', 'LAC 29', '', '', '', {}, 'PENALTY on LAC-D.James, Defensive Holding, 5 yards - No Play.', {play_state: 'NO_PLAY'})]);
o.pen = rb(G('NE', 'LAC 24', 1, '5'), pen, true);
o.penRepeat = rb(G('NE', 'LAC 24', 1, '5'), pen, true);
var intc = pen.concat([R(4, 4, 'NE', 'LAC 24', 'LAC 12', '11564', 'Drake Maye', {pass_att: 1, int: 1}, 'INTERCEPTED by D.James.')]);
o.int = rb(G('LAC', 'LAC 12', 1, '10'), intc, true);
o.lacFirst = rb(G('LAC', 'LAC 18', 2, '4'), intc.concat([R(5, 5, 'LAC', 'LAC 12', 'LAC 18', '50', 'Omarion Hampton', {carries: 1, rush_yds: 6})]), true);
var punt = ne.concat([R(3, 3, 'NE', 'LAC 29', 'LAC 10', '', '', {}, 'B.Baringer punts 19 yards to LAC 10.')]);
o.punt = rb(G('LAC', 'LAC 10', 1, '10'), punt, true);
o.modal = window._rzRenderGameBoard(G('NE', 'LAC 29', 1, '10'), {fieldBoard: true, pbpPlays: ne});
console.log(JSON.stringify(o));
""")
    assert "rz-fb-anim" not in out["base"]
    p = out["pass"]
    # Completed pass: the pin flies (class + lift in cqw), the new stretch of
    # line draws in on the same 1s timing.
    assert "rz-fb-anim-play" in p and "rz-fb-fly" in p and "rz-fb-pin is-fly" in p
    assert re.search(r"--rz-fb-lift:-[0-9.]+cqw", p) and "--rz-fb-pin-from:" in p
    assert 'class="rz-fb2-line is-new is-fly" pathLength="1"' in p
    assert "rz-fb-anim" not in out["passRepeat"]
    # Penalty arrival: event animation only -- the trail is not replayed.
    assert "rz-fb-anim-event rz-fb-ev-penalty" in out["pen"] and "is-new" not in out["pen"]
    assert "rz-fb-anim" not in out["penRepeat"]
    assert "rz-fb-ev-int" in out["int"] and ">INTERCEPTED<" in out["int"]
    lf = out["lacFirst"]
    assert "rz-fb-anim-play" in lf and "rz-fb-pin is-run" in lf and "rz-fb-ev-" not in lf
    # A punt arrival animates the kick on the finished drive.
    assert "rz-fb-ev-punt" in out["punt"] and "rz-fb2-kick is-punt" in out["punt"]
    assert "rz-fb-anim" not in out["modal"]


def test_scorezone_passes_ownership_meta_and_css_motion_is_guarded():
    assert "pbpPlays: (_state.pbp_by_game || {})[_filters.nfl] || [], fbMeta: _fbPinMeta, fbBoxScore: _boxScoreButtonHtml() });" in SCOREZONE_JS
    meta = SCOREZONE_JS.split("function _fbPinMeta(row) {", 1)[1].split("\n  }\n", 1)[0]
    assert "(m.starters || [])" in meta and "_isMyRid(rid)" in meta and "tags.opp.has(rid)" in meta
    assert "_lineToPts(" in meta and "_scoringForPid(pid, mm)" in meta
    # The renderer forwards latest play, meta, play groups, the finished
    # drive and the board key.
    assert "field=window._rzFieldBoardHtml(game,fp,fbDrive,colors,fbAnim,{latest:fbLatest,meta:options.fbMeta," in APP_JS
    assert "ended:fbEnded,key:String(game.game_id||game.id||(away+'@'+home))});" in APP_JS
    rm = CSS.split("/* Reduced motion: no arrival or celebration motion at all;", 1)[1].split("}\n}", 1)[0]
    for sel in (".rz-fb-pin .rz-fb-pin-fly", ".rz-fb-pin .rz-fb-pin-head", ".rz-fb-anim .rz-fb-own",
                ".rz-fb-ev-penalty .rz-fb-penflag", ".rz-fb-ev-int .rz-fb-to", ".rz-fb-ev-inc .rz-fb-inc",
                ".rz-fb-anim .rz-fb-tag", ".rz-fb2-line.is-new", ".rz-fb-ev-fg .rz-fb2-kick",
                ".rz-fb-ev-punt .rz-fb2-kick", ".rz-fb-pop.is-open"):
        assert sel in rm, sel
    for kf in ("rz-fb-pin-arc", "rz-fb-pin-hop", "rz-fb-pin-land", "rz-fb-draw",
               "rz-fb-pts-pop", "rz-fb-flag-drop", "rz-fb-to-in", "rz-fb-post-glow"):
        assert "@keyframes " + kf in CSS, kf


@needs_node
def test_feed_lag_never_credits_newer_movement_to_the_last_play():
    """The scoreboard spot often moves before play-by-play catches up. The
    drive's last play keeps its own end (snap + yards), the drive is
    flagged pending, and the board shows the team pin, an "Updating play"
    label and a dashed stretch to the ball instead of naming a player."""
    out = _run("""
var o = {};
function drv(game, plays) { var fp = window._rzFieldPosition(game); return window._rzDeriveDrive(game, fp, plays); }
var meta = function(row) { return {pid: row.pid, name: row.name}; };
// Last play has no end spot; snap LAC 33 + 4 yds = LAC 29, but the
// scoreboard already shows LAC 20 (a newer play not in PBP yet).
var runNoEnd = [R(1, 1, 'NE', 'LAC 33', '', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 4})];
o.inferred = drv(G('NE', 'LAC 20', 1, '10'), runNoEnd);
o.inferredBoard = board(G('NE', 'LAC 20', 1, '10'), runNoEnd, meta);
// Explicit end spot disagrees with the scoreboard.
o.explicit = drv(G('NE', 'LAC 20', 1, '10'), ne).pending;
// In sync: no lag.
o.synced = drv(G('NE', 'LAC 29', 1, '10'), ne).pending;
o.syncedBoard = board(G('NE', 'LAC 29', 1, '10'), ne, meta);
// A later penalty explains the move: not lag.
o.penBoard = board(G('NE', 'LAC 24', 1, '5'), ne.concat([R(3, 3, '', 'LAC 29', '', '', '', {},
  'PENALTY on LAC-D.James, Defensive Holding, 5 yards - No Play.', {play_state: 'NO_PLAY'})]), meta);
// Touchdown: the scoreboard spot is the try spot, never lag.
o.td = drv(G('NE', 'LAC 2', 1, 'Goal'), [R(1, 1, 'NE', 'LAC 4', 'LAC 0', '7611', 'Rhamondre Stevenson',
  {carries: 1, rush_yds: 4, rush_td: 1}, 'R.Stevenson up the middle, TOUCHDOWN.')]).pending;
console.log(JSON.stringify(o));
""")
    d = out["inferred"]
    assert d["pending"] is True
    # The play keeps its own end (LAC 29 = 71), not the scoreboard's LAC 20.
    assert d["points"] == [71]
    lag = out["inferredBoard"]
    assert '<span class="rz-fb-sync">Updating play</span>' in lag and "rz-fb-pend" in lag
    assert "rz-fb-who" not in lag and "is-player" not in lag
    assert out["explicit"] is True
    assert out["synced"] is False and "rz-fb-sync" not in out["syncedBoard"]
    assert '<span class="rz-fb-who">S.Diggs</span>' in out["syncedBoard"]
    assert "rz-fb-sync" not in out["penBoard"] and "rz-fb-pen" in out["penBoard"]
    assert out["td"] is False


@needs_node
def test_td_pass_with_blank_end_spot_reaches_the_goal_line():
    """ESPN omits the end spot on scoring plays, so a TD row's stored
    end_yard_line is blank (HOU@WAS 2026-12-13: Stroud -> Hutchinson from
    the WAS 6). The drive builder used to chain that blank to the lagging
    scoreboard spot -- the snap spot itself -- so the TD segment drew
    from the 6 to the 6, the pin never moved and the drive net read 81
    instead of 87. A real TD stat now ends the play on the goal line it
    attacked, live and in the finished-drive read."""
    out = _run("""
function drv(game, plays) { var fp = window._rzFieldPosition(game); return window._rzDeriveDrive(game, fp, plays); }
var o = {};
var tdDrive = [R(1, 1, 'NE', 'LAC 12', 'LAC 6', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 6}),
  R(2, 2, 'NE', 'LAC 6', '', '11564', 'Drake Maye', {pass_att: 1, pass_yds: 6, pass_td: 1},
    'D.Maye pass short right to S.Diggs for 6 yards, TOUCHDOWN.'),
  R(2, 2, 'NE', 'LAC 6', '', '2449', 'Stefon Diggs', {rec: 1, rec_yds: 6, targets: 1, rec_td: 1},
    'D.Maye pass short right to S.Diggs for 6 yards, TOUCHDOWN.')];
// Scoreboard still on the pre-play spot (LAC 6, 0-0) as the TD lands.
o.live = drv(G('NE', 'LAC 6', 3, '5'), tdDrive);
// After the score the possession flips; the finished drive must still
// read as a TD drive ending in the end zone.
var fpAfter = window._rzFieldPosition(G('LAC', 'NE 35', 1, '10'));
o.ended = window._rzLastDriveEnd(G('LAC', 'NE 35', 1, '10'), fpAfter, tdDrive);
console.log(JSON.stringify(o));
""")
    live = out["live"]
    assert live["td"] is True
    assert live["points"] == [94, 100]
    assert live["net"] == 12
    assert live["pending"] is False
    ended = out["ended"]
    assert ended["td"] is True
    assert ended["points"][-1] == 100
    assert ended["outcome"]["type"] == "td"


@needs_node
def test_td_drive_pin_and_ball_anchor_in_the_end_zone():
    """The trail reaching the goal line is not enough: the ball, the
    player pin and the flag label anchored on the scoreboard spot, which
    on a TD is still the play's own snap spot (DEN@NYJ 2026-12-13: the
    trail crossed into the end zone but Bryant's pin and the NYJ 20 flag
    stayed at the line of scrimmage). On a TD drive all three anchor on
    the drive's goal-line end; a non-TD board keeps the scoreboard spot."""
    out = _run("""
var o = {};
var meta = function(row) { return {pid: row.pid, name: row.name}; };
var tdDrive = [R(1, 1, 'NE', 'LAC 12', 'LAC 6', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 6}),
  R(2, 2, 'NE', 'LAC 6', '', '11564', 'Drake Maye', {pass_att: 1, pass_yds: 6, pass_td: 1},
    'D.Maye pass short right to S.Diggs for 6 yards, TOUCHDOWN.'),
  R(2, 2, 'NE', 'LAC 6', '', '2449', 'Stefon Diggs', {rec: 1, rec_yds: 6, targets: 1, rec_td: 1},
    'D.Maye pass short right to S.Diggs for 6 yards, TOUCHDOWN.')];
function anchors(html) {
  var ball = /rz-fb-ball" style="left:([0-9.]+)%/.exec(html);
  var pin = /rz-fb-pin[^"]*" style="left:([0-9.]+)%/.exec(html);
  var flag = /rz-fb-flag">([^<]+)</.exec(html);
  var dots = [...html.matchAll(/rz-fb-dot[^"]*" cx="([0-9.]+)"/g)].map(function(m) { return parseFloat(m[1]); });
  return {ball: ball && ball[1], pin: pin && pin[1], flag: flag && flag[1],
    goalPct: String(Math.round(dots[dots.length - 1] / window._rzFbGeom.W * 10000) / 100)};
}
o.td = anchors(board(G('NE', 'LAC 6', 3, '5'), tdDrive, meta));
o.normal = anchors(board(G('NE', 'LAC 29', 1, '10'), ne, meta));
console.log(JSON.stringify(o));
""")
    assert out["td"]["flag"] == "LAC 0"
    assert out["td"]["ball"] == out["td"]["goalPct"]
    assert out["td"]["pin"] == out["td"]["goalPct"]
    assert out["normal"]["flag"] == "LAC 29"
    assert float(out["normal"]["ball"]) < float(out["td"]["ball"])


@needs_node
def test_td_landing_is_inside_the_end_zone_not_on_the_goal_line():
    """Kaedon, 2026-12-19 (video, SEA@PHI Kupp TD): the pointer stopped
    AT the goal line. The ball, pin and last trail dot now land 5 yards
    past it, in the middle of the end zone attacked (both directions),
    while the drive's points stay goal-line truth and the flag still
    reads the goal line ("LAC 0" / "NE 0")."""
    out = _run("""
var o = {};
var meta = function(row) { return {pid: row.pid, name: row.name}; };
var tdRight = [R(1, 1, 'NE', 'LAC 6', '', '11564', 'Drake Maye', {pass_att: 1, pass_yds: 6, pass_td: 1},
    'D.Maye pass short middle to S.Diggs for 6 yards, TOUCHDOWN.'),
  R(1, 1, 'NE', 'LAC 6', '', '2449', 'Stefon Diggs', {rec: 1, rec_yds: 6, targets: 1, rec_td: 1},
    'D.Maye pass short middle to S.Diggs for 6 yards, TOUCHDOWN.')];
var tdLeft = [R(1, 1, 'LAC', 'NE 6', '', '99', 'Justin Herbert', {pass_att: 1, pass_yds: 6, pass_td: 1},
    'J.Herbert pass short middle to L.McConkey for 6 yards, TOUCHDOWN.'),
  R(1, 1, 'LAC', 'NE 6', '', '98', 'Ladd McConkey', {rec: 1, rec_yds: 6, targets: 1, rec_td: 1},
    'J.Herbert pass short middle to L.McConkey for 6 yards, TOUCHDOWN.')];
function anchors(html) {
  var ball = /rz-fb-ball" style="left:([0-9.]+)%/.exec(html);
  var pin = /rz-fb-pin[^"]*" style="left:([0-9.]+)%/.exec(html);
  var flag = /rz-fb-flag">([^<]+)</.exec(html);
  var dots = [...html.matchAll(/rz-fb-dot[^"]*" cx="([0-9.]+)"/g)].map(function(m) { return parseFloat(m[1]); });
  return {ball: parseFloat(ball[1]), pin: parseFloat(pin[1]), flag: flag[1],
    dotPct: Math.round(dots[dots.length - 1] / window._rzFbGeom.W * 10000) / 100};
}
o.right = anchors(board(G('NE', 'LAC 6', 3, '5'), tdRight, meta));
o.left = anchors(board(G('LAC', 'NE 6', 3, '5'), tdLeft, meta));
// With the TD box up (live arrival), the scorer tag stacks centred
// under the box; without it, the tag stays at the ball.
function boardAnim(game, plays) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  return window._rzFieldBoardHtml(game, fp, d, colors, {type: 'td', fromAbs: 94, fd: false},
    {latest: window._rzLatestPlay(game, plays), meta: meta, groups: window._rzPlayGroups(plays),
     ended: null, key: 'k'});
}
o.animTag = boardAnim(G('NE', 'LAC 6', 3, '5'), tdRight);
o.settledTag = board(G('NE', 'LAC 6', 3, '5'), tdRight, meta);
o.rightGoalPct = Math.round(314.8 / window._rzFbGeom.W * 10000) / 100;
o.leftGoalPct = Math.round(43.2 / window._rzFbGeom.W * 10000) / 100;
console.log(JSON.stringify(o));
""")
    # Right attack: past the goal line, ball == pin == last dot.
    assert out["right"]["flag"] == "LAC 0"
    assert out["right"]["ball"] == out["right"]["pin"] == out["right"]["dotPct"]
    assert out["right"]["ball"] > out["rightGoalPct"]
    # Left attack: mirrored, short of the left goal line.
    assert out["left"]["flag"] == "NE 0"
    assert out["left"]["ball"] == out["left"]["pin"] == out["left"]["dotPct"]
    assert out["left"]["ball"] < out["leftGoalPct"]
    # Stacked tag under the TD box on the arrival board only, with
    # the ball tag rendered alongside for the crossfade handoff.
    assert 'class="rz-fb-tag rz-fb-tag-td" style="left:50%;' in out["animTag"]
    assert 'class="rz-fb-tag rz-fb-tag-ball"' in out["animTag"]
    assert "rz-fb-tag-td" not in out["settledTag"]
    assert "rz-fb-tag-ball" not in out["settledTag"]
    # Both boards keep the TD marks: chip in the tag, ring on the pin.
    assert "rz-fb-tdmark" in out["animTag"] and "rz-fb-tdmark" in out["settledTag"]
    assert "is-td" in out["animTag"] and "--rz-td-ring:" in out["settledTag"]


def test_td_pill_sits_over_the_field_and_holds_longer():
    # Over the field, centred just above the midline (48%, clearing
    # the scorer tag stacked under it), not the strip above the
    # field; the turnover callout keeps the top spot.
    assert ".rz-fb-td { top: 48%; transform: translate(-50%, -50%); padding: 8px 18px; border-radius: var(--radius-sm); font-size: 14px; }" in CSS
    assert ".rz-fb-to { top: 2%; transform: translateX(-50%); }" in CSS
    pill = CSS.split("@keyframes rz-fb-td-pill", 1)[1].split("@keyframes rz-fb-score-pop", 1)[0]
    assert "88% { opacity: 1;" in pill
    # The box's glow must not wash over the stacked tag: the tag
    # stacks above the box and the shadow itself is tightened.
    assert ".rz-fb-tag-td { z-index: 7; }" in CSS
    assert "box-shadow:0 3px 12px " in APP_JS
    assert "box-shadow:0 6px 22px" not in APP_JS
    # The stack is one flow: the tag pops with the box's own motion
    # staggered 0.25s behind it, holds, dissolves out with the box,
    # and the ball tag crossfades in at the pin over the same beat
    # (5.3s -> 5.6s). No glide: nothing travels across the field.
    assert ".rz-fb-anim-td .rz-fb-tag-td { animation: rz-fb-td-tag 4.55s cubic-bezier(.34, 1.45, .64, 1) 1.05s both; }" in CSS
    assert "@keyframes rz-fb-td-tag" in CSS
    assert ".rz-fb-anim-td .rz-fb-tag-ball { animation: rz-fb-settle .5s ease-out 4.95s backwards; }" in CSS
    # The outro is a designed sink, not a pop: both elements fade,
    # shrink to .94 and drop 5px over the last 12%.
    assert "100% { opacity: 0; visibility: hidden; transform: translate(-50%, calc(-50% + 5px)) scale(.94); }" in CSS
    assert "100% { opacity: 0; visibility: hidden; transform: translate(-50%, 5px) scale(.94); }" in CSS
    assert "--rz-tag-x" not in CSS and "--rz-tag-x" not in APP_JS
    pill_kf = CSS.split("@keyframes rz-fb-td-pill", 1)[1].split("@keyframes rz-fb-td-tag", 1)[0]
    assert "calc(-50% - 3px)" not in pill_kf
    # The TD marks that stay on the settled board.
    assert ".rz-fb-pin.is-td .rz-fb-pin-head { box-shadow: 0 0 0 2px var(--rz-td-ring, #122d4b)" in CSS
    assert ".rz-fb-tdmark {" in CSS


@needs_node
def test_credited_pin_anchors_on_the_trail_end_when_feeds_disagree():
    """The trail's dots sit on each play's own reported end spot while the
    ball and pin anchored on the scoreboard spot, so when the feeds
    disagree the credited player's headshot landed yards away from his
    own play's end dot (HOU@WAS 2026-12-13: Stroud's scramble recorded
    WAS 43 -> WAS 40 in play-by-play while the scoreboard still sat at
    the 43; his pin and the WAS 43 flag stayed at the snap). Once the
    board renders the play normally (here: after the pending expiry) the
    ball, pin, line of scrimmage and flag all anchor on the drive's last
    play end, so the cluster sits on the trail's end dot. While the lag
    phase is active nothing changes, and a following penalty (no player
    credited) keeps the cluster on the scoreboard spot."""
    out = _run("""
function boardK(game, plays, meta, key) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  return window._rzFieldBoardHtml(game, fp, d, colors, null,
    {latest: window._rzLatestPlay(game, plays), meta: meta, groups: window._rzPlayGroups(plays),
     ended: d ? null : window._rzLastDriveEnd(game, fp, plays), key: key});
}
function anchors(html) {
  var ball = /rz-fb-ball" style="left:([0-9.]+)%/.exec(html);
  var pin = /rz-fb-pin[^"]*" style="left:([0-9.]+)%/.exec(html);
  var flag = /rz-fb-flag">([^<]+)</.exec(html);
  var dots = [...html.matchAll(/rz-fb-dot[^"]*" cx="([0-9.]+)"/g)].map(function(m) { return parseFloat(m[1]); });
  var los = /rz-fb-los" x1="([0-9.]+)"/.exec(html);
  return {ball: ball && ball[1], pin: pin && pin[1], flag: flag && flag[1],
    endPct: String(Math.round(dots[dots.length - 1] / window._rzFbGeom.W * 10000) / 100),
    losX: los && los[1], sync: html.indexOf('Updating play') >= 0,
    player: html.indexOf('is-player') >= 0};
}
var o = {};
var meta = function(row) { return {pid: row.pid, name: row.name}; };
var fakeNow = 0;
window._rzFbNow = function() { return fakeNow; };
// Jordan-style run LAC 47 -> 43, then the QB scramble LAC 43 -> 40. The
// scoreboard still shows the scramble's snap spot, LAC 43.
var plays = [R(1, 1, 'NE', 'LAC 47', 'LAC 43', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 4}),
  R(2, 2, 'NE', 'LAC 43', 'LAC 40', '11564', 'Drake Maye', {carries: 1, rush_yds: 3},
    'D.Maye scrambles up the middle to LAC 40 for 3 yards.')];
var gStale = G('NE', 'LAC 43', 2, '6');
o.first = anchors(boardK(gStale, plays, meta, 'ka'));
fakeNow = 46000;
o.expired = anchors(boardK(gStale, plays, meta, 'ka'));
// Synced control: the scoreboard at the scramble's true end.
o.synced = anchors(boardK(G('NE', 'LAC 40', 3, '3'), plays, meta, 'kb'));
// A false start after the scramble moves the real spot back to the 45;
// the latest play credits nobody, so the cluster stays on the
// scoreboard spot even though the trail still ends at the 40.
var penPlays = plays.concat([R(3, 3, '', 'LAC 40', 'LAC 45', '', '', {},
  'PENALTY on NE-E.Brown, False Start, 5 yards, enforced at LAC 40 - No Play.',
  {play_state: 'NO_PLAY'})]);
o.pen = anchors(boardK(G('NE', 'LAC 45', 2, '11'), penPlays, meta, 'kc'));
console.log(JSON.stringify(o));
""")
    # First sight of the mismatch: the lag treatment is unchanged.
    assert out["first"]["sync"] is True and out["first"]["player"] is False
    # After expiry the credited cluster sits on the trail's end dot, at
    # exactly the spot a synced board at LAC 40 renders, LOS included.
    e, s = out["expired"], out["synced"]
    assert e["sync"] is False and e["player"] is True
    assert e["flag"] == "LAC 40"
    assert e["ball"] == e["pin"] == e["endPct"] == s["ball"]
    assert e["losX"] == s["losX"]
    # Penalty after the play: no player credited, no trail anchor.
    p = out["pen"]
    assert p["player"] is False and p["flag"] == "LAC 45"
    assert p["ball"] != p["endPct"]


@needs_node
def test_feed_lag_pending_expires_and_never_sticks():
    """Pending used to clear only when play-by-play caught up, so a play
    the feed never delivers (an omitted punt/kickoff, a stalled feed) left
    the board on "Updating play" for the rest of the drive. The same
    mismatch now expires (45s of wall clock or 3 board renders, tracked
    per game + drive in window._rzFbPend): the board then trusts the
    scoreboard spot and renders normally. A possession flip starts the
    new offence already expired, and a play that resolves the mismatch
    clears the entry so a later episode starts fresh."""
    out = _run("""
function boardK(game, plays, meta, key) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  return window._rzFieldBoardHtml(game, fp, d, colors, null,
    {latest: window._rzLatestPlay(game, plays), meta: meta, groups: window._rzPlayGroups(plays),
     ended: d ? null : window._rzLastDriveEnd(game, fp, plays), key: key});
}
var o = {};
var meta = function(row) { return {pid: row.pid, name: row.name}; };
var fakeNow = 0;
window._rzFbNow = function() { return fakeNow; };
var runNoEnd = [R(1, 1, 'NE', 'LAC 33', '', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 4})];
var gPend = G('NE', 'LAC 20', 1, '10');
// (a) First sight of the mismatch: the lag treatment, as designed.
// (b) The same mismatch past the wall-clock bound: normal board.
o.first = boardK(gPend, runNoEnd, meta, 'kc');
fakeNow = 20000;
o.stillLag = boardK(gPend, runNoEnd, meta, 'kc');
fakeNow = 46000;
o.expired = boardK(gPend, runNoEnd, meta, 'kc');
o.expiredAgain = boardK(gPend, runNoEnd, meta, 'kc');
// (b) The render-count bound alone, clock frozen.
fakeNow = 0;
o.poll1 = boardK(gPend, runNoEnd, meta, 'kp');
o.poll2 = boardK(gPend, runNoEnd, meta, 'kp');
o.poll3 = boardK(gPend, runNoEnd, meta, 'kp');
// (d) A genuinely new play lands and resolves the mismatch: pending is
// gone at once, and a later mismatch starts fresh (not pre-expired).
o.pendD = boardK(gPend, runNoEnd, meta, 'kd');
var resolved = runNoEnd.concat([R(2, 2, 'NE', 'LAC 29', 'LAC 20', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 9})]);
o.resolved = boardK(gPend, resolved, meta, 'kd');
o.pendAgain = boardK(gPend, runNoEnd, meta, 'kd');
// (c) Possession flip while pending: NE punts, LAC's first play is in
// PBP but the scoreboard is already ahead of it. The new offence must
// not wear the old drive's "Updating play" phase at all.
o.beforeFlip = boardK(gPend, runNoEnd, meta, 'kf');
var flipPlays = runNoEnd.concat([
  R(2, 2, 'NE', 'LAC 33', 'LAC 12', '', '', {}, 'B.Baringer punts 55 yards to LAC 12, fair catch.'),
  R(3, 3, 'LAC', 'LAC 12', '', '50', 'Omarion Hampton', {carries: 1, rush_yds: 6})]);
o.afterFlip = boardK(G('LAC', 'LAC 25', 1, '10'), flipPlays, meta, 'kf');
console.log(JSON.stringify(o));
""")
    sync = '<span class="rz-fb-sync">Updating play</span>'
    # (a) Brief lag is unchanged: sync label, dashed stretch, team pin,
    # no player credited, aria calls it out.
    for key in ("first", "stillLag", "poll1", "poll2", "pendD", "beforeFlip"):
        assert sync in out[key], key
        assert "is-player" not in out[key], key
    assert "rz-fb-pend" in out["first"] and "Latest play updating" in out["first"]
    assert ">+4 run<" not in out["first"]  # last-play chip held while lagging
    # (b) Expired by clock and by render count alike: normal tag with the
    # ball carrier and his chip, player pin back, no sync text anywhere.
    for key in ("expired", "expiredAgain", "poll3"):
        b = out[key]
        assert "Updating play" not in b and "Latest play updating" not in b, key
        assert "rz-fb-pend" not in b, key
        assert '<span class="rz-fb-who">R.Stevenson</span>' in b, key
        assert ">+4 run<" in b and "is-player" in b, key
    # (d) The new play clears pending immediately; the next mismatch is a
    # fresh first sight, not a pre-expired one.
    r = out["resolved"]
    assert "Updating play" not in r and '<span class="rz-fb-who">R.Stevenson</span>' in r
    assert ">+9 run<" in r and "is-player" in r
    assert sync in out["pendAgain"]
    # (c) Flip: the new offence renders from the scoreboard spot at once,
    # its ball carrier named, no lag phase.
    f = out["afterFlip"]
    assert "Updating play" not in f and "rz-fb-pend" not in f
    assert '<span class="rz-fb-who">O.Hampton</span>' in f and "is-player" in f
    # The expiry registry and its bounds ship in the source.
    assert "window._rzFbPend" in APP_JS and "45000" in APP_JS


@needs_node
def test_feed_lag_expiry_survives_partial_pbp_advance():
    """Re-reported 2026-12-06: the pill "does eventually update but takes
    forever". The expiry signature used to include the drive's last play,
    so when a chronically lagging feed caught up ONE play while the
    scoreboard had already moved on the next, the 45s / 3-render clock
    restarted -- during an active drive it never fired. The signature is
    now the drive (first play) + offence, so partial advances share one
    clock and the expiry lands on schedule."""
    out = _run("""
function boardK(game, plays, meta, key) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  return window._rzFieldBoardHtml(game, fp, d, colors, null,
    {latest: window._rzLatestPlay(game, plays), meta: meta, groups: window._rzPlayGroups(plays),
     ended: d ? null : window._rzLastDriveEnd(game, fp, plays), key: key});
}
var o = {};
var meta = function(row) { return {pid: row.pid, name: row.name}; };
var fakeNow = 0;
window._rzFbNow = function() { return fakeNow; };
var p1 = [R(1, 1, 'NE', 'LAC 33', '', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 4})];
// PBP catches up one play (seq 2, +9 to LAC 20) but the scoreboard has
// already moved again (LAC 11): the same drive is still lagging.
var p2 = p1.concat([R(2, 2, 'NE', 'LAC 29', '', '7611', 'Rhamondre Stevenson', {carries: 1, rush_yds: 9})]);
o.first = boardK(G('NE', 'LAC 20', 1, '10'), p1, meta, 'kpa');
fakeNow = 20000;
o.advanced = boardK(G('NE', 'LAC 11', 1, '10'), p2, meta, 'kpa');
fakeNow = 46000;
o.expired = boardK(G('NE', 'LAC 11', 1, '10'), p2, meta, 'kpa');
// Render-count bound across a partial advance, clock frozen.
fakeNow = 0;
o.c1 = boardK(G('NE', 'LAC 20', 1, '10'), p1, meta, 'kpc');
o.c2 = boardK(G('NE', 'LAC 11', 1, '10'), p2, meta, 'kpc');
o.c3 = boardK(G('NE', 'LAC 11', 1, '10'), p2, meta, 'kpc');
console.log(JSON.stringify(o));
""")
    sync = '<span class="rz-fb-sync">Updating play</span>'
    assert sync in out["first"] and sync in out["advanced"]
    # 46s after the FIRST sight of this drive's lag -- not 46s after the
    # partial advance -- the board trusts the scoreboard spot.
    assert "Updating play" not in out["expired"]
    assert '<span class="rz-fb-who">R.Stevenson</span>' in out["expired"]
    assert sync in out["c1"] and sync in out["c2"]
    assert "Updating play" not in out["c3"]


def test_last_play_text_wraps_instead_of_truncating():
    """Re-reported 2026-12-06: the LAST PLAY line was always cut off
    mid-name. .rz-fb-last-t must wrap (no nowrap / ellipsis); the label
    stays a fixed flex item so a two-line play keeps its baseline."""
    rule = CSS.split(".rz-fb-last-t {", 1)[1].split("}", 1)[0]
    assert "white-space: nowrap" not in rule
    assert "text-overflow: ellipsis" not in rule
    assert "overflow: hidden" not in rule
    assert ".rz-fb-last { display: flex; align-items: baseline;" in CSS
    assert ".rz-fb-last-k { flex: 0 0 auto;" in CSS
    # .rz-fb-lastk is only the LAST DRIVE label in the drive summary (the
    # summary text itself, .rz-fb-drive-t, never truncated): no board
    # variant renders the last-play line through it.
    assert "rz-fb-lastk" not in APP_JS.split("var lastLine")[1].split("var sumD")[0]


def test_304_polls_reevaluate_pending_expiry():
    """The expiry is evaluated on board renders, and a 304 poll renders
    nothing -- so the ScoreZone 304 path must re-run the partial update
    while a pending entry is unexpired, or a stalled collect freezes the
    pill past its bound."""
    block = SCOREZONE_JS.split("if (resp.status === 304) {", 1)[1].split("_rzLog('refresh-304'", 1)[0]
    assert "window._rzFbPend" in block and "!e.expired" in block
    assert "_partialUpdate();" in block
