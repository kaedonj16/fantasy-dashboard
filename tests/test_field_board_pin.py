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
  return window._rzFieldBoardHtml(game, fp, window._rzDeriveDrive(game, fp, plays), colors, null,
    {latest: window._rzLatestPlay(game, plays), meta: meta});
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
def test_player_pin_headshot_fallbacks_and_ownership():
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
    # Headshot over initials, with an onerror fallback to the initials.
    assert '<img class="rz-fb-pin-img" src="/h/2449.png"' in mine
    assert "classList.add('is-noimg')" in mine
    assert '<span class="rz-fb-pin-init">SD</span>' in mine
    assert "rz-fb-pin is-player is-own-mine" in mine and "--rz-fb-ring:var(--win)" in mine
    assert '<span class="rz-fb-pin-pts is-mine">+5.4</span>' in mine
    assert '<span class="rz-fb-who">S.Diggs</span>' in mine and ">+44 pass<" in mine
    # No headshot source at all: initials-only pin.
    assert "rz-fb-pin-head is-player is-noimg" in out["noThumb"] and "<img" not in out["noThumb"]
    # Opponent's starter: red ring, signed negative badge.
    assert "is-own-opp" in out["opp"] and "--rz-fb-ring:var(--loss)" in out["opp"]
    assert '<span class="rz-fb-pin-pts is-opp">−1.0</span>' in out["opp"]
    # Rostered elsewhere / unknown: no ring colour change, no badge.
    for key in ("unowned", "noMeta"):
        assert "rz-fb-pin-pts" not in out[key] and "is-own-" not in out[key]
        assert "rz-fb-pin-img" in out[key]
    # No PBP: the team pin.
    assert re.search(r'class="rz-fb-pin-head"[^>]*>NE</span>', out["noPbp"])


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
o.lifts = [window._rzArcLift(0), window._rzArcLift(15), window._rzArcLift(44), window._rzArcLift(99)];
console.log(JSON.stringify(o));
""")
    pen = out["pen"]
    assert '<span class="rz-fb-pen">Defensive Holding, 5 yds</span>' in pen
    assert "rz-fb-penflag" in pen and re.search(r'class="rz-fb-pin-head"[^>]*>NE</span>', pen)
    # Turnover: callout, and the new offence's team pin (no player pin).
    assert '<span class="rz-fb-to">INTERCEPTED</span>' in out["int"]
    assert re.search(r'class="rz-fb-pin-head"[^>]*>LAC</span>', out["int"]) and "is-player" not in out["int"]
    inc = out["inc"]
    assert ">INC<" in inc and "rz-fb-arcdot is-inc" in inc and ">incomplete<" in inc
    # Markers belong to the latest play only.
    after = out["after"]
    assert ">INC<" not in after and "is-inc" not in after
    # Arc height: square-root growth, capped.
    assert out["lifts"] == [8, 35.1, 54.4, 62]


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
// New drive after a turnover: LAC's first snap slides from its snap spot.
var intc = pen.concat([R(4, 4, 'NE', 'LAC 24', 'LAC 12', '11564', 'Drake Maye', {pass_att: 1, int: 1}, 'INTERCEPTED by D.James.')]);
o.int = rb(G('LAC', 'LAC 12', 1, '10'), intc, true);
o.lacFirst = rb(G('LAC', 'LAC 18', 2, '4'), intc.concat([R(5, 5, 'LAC', 'LAC 12', 'LAC 18', '50', 'Omarion Hampton', {carries: 1, rush_yds: 6})]), true);
// Modal-style render (no fbLive): never animated.
o.modal = window._rzRenderGameBoard(G('NE', 'LAC 29', 1, '10'), {fieldBoard: true, pbpPlays: ne});
console.log(JSON.stringify(o));
""")
    assert "rz-fb-anim" not in out["base"]
    p = out["pass"]
    # Completed pass: pin flies (class + lift var), dots draw in sequence.
    assert "rz-fb-anim-play" in p and "rz-fb-fly" in p and "rz-fb-pin is-fly" in p
    assert "--rz-fb-lift:-54.4px" in p and "--rz-fb-pin-from:" in p
    assert "rz-fb-arcdot is-new" in p and "animation-delay:" in p
    assert "rz-fb-anim" not in out["passRepeat"]
    # Penalty arrival: event animation only -- the trail is not replayed.
    assert "rz-fb-anim-event rz-fb-ev-penalty" in out["pen"]
    assert "rz-fb-arcdot is-new" not in out["pen"] and "rz-fb-seg-new" not in out["pen"]
    assert "rz-fb-anim" not in out["penRepeat"]
    assert "rz-fb-ev-int" in out["int"] and ">INTERCEPTED<" in out["int"]
    # The new drive's first snap animates (run hop from the snap spot).
    lf = out["lacFirst"]
    assert "rz-fb-anim-play" in lf and "rz-fb-pin is-run" in lf and "rz-fb-ev-" not in lf
    assert "rz-fb-anim" not in out["modal"]


def test_scorezone_passes_ownership_meta_and_css_motion_is_guarded():
    # ScoreZone hands the renderer its roster / scoring resolver.
    assert "pbpPlays: (_state.pbp_by_game || {})[_filters.nfl] || [], fbMeta: _fbPinMeta })" in SCOREZONE_JS
    meta = SCOREZONE_JS.split("function _fbPinMeta(row) {", 1)[1].split("\n  }\n", 1)[0]
    # Starters only, viewer first; points under the player's league scoring.
    assert "(m.starters || [])" in meta and "_isMyRid(rid)" in meta and "tags.opp.has(rid)" in meta
    assert "_lineToPts(" in meta and "_scoringForPid(pid, mm)" in meta
    # The renderer forwards latest play + meta.
    assert "field=window._rzFieldBoardHtml(game,fp,fbDrive,colors,fbAnim,{latest:fbLatest,meta:options.fbMeta});" in APP_JS
    # Every new motion is switched off under reduced motion.
    rm = CSS.split("/* Reduced motion: no arrival or celebration motion at all;", 1)[1].split("}\n}", 1)[0]
    for sel in (".rz-fb-pin .rz-fb-pin-fly", ".rz-fb-pin .rz-fb-pin-head", ".rz-fb-anim .rz-fb-pin-pts",
                ".rz-fb-ev-penalty .rz-fb-penflag", ".rz-fb-ev-int .rz-fb-to", ".rz-fb-ev-inc .rz-fb-inc",
                ".rz-fb-anim .rz-fb-tag"):
        assert sel in rm, sel
    for kf in ("rz-fb-pin-arc", "rz-fb-pin-hop", "rz-fb-pin-land", "rz-fb-ring-pulse",
               "rz-fb-pts-pop", "rz-fb-flag-drop", "rz-fb-to-in"):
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
