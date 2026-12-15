"""Field board drive trail: ONE continuous path (2026-12-14).

Kaedon's screenshots (PIT FG drive, JAX drive vs ESPN's board of the
same drive): the ScoreZone trail rendered as separate disconnected
humps with flat lines running under the pass arcs, on a drive that is
by definition continuous -- every play starts where the previous one
ended. Root cause: each play was emitted as its own 'M' subpath, and
each segment started at the PREVIOUS play's end spot instead of that
play's own snap spot, so when a snap differed from the previous end
(penalty enforcement between plays, a feed spot correction) the next
arc spanned ground a flat segment already covered.

The fix chains one path through start -> (ground walk to the play's
snap, when it differs) -> the play's own snap-to-end segment, and
_rzDeriveDrive now returns each play's snapAbs alongside its endAbs.
These tests pin the geometry: exactly one 'M' in the settled trail,
each pass arc starting at its own snap, and no ground segment spanning
a pass arc's range.
"""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

HELPERS = APP_JS[APP_JS.index("window._rzNormalizeTeam"): APP_JS.index("// Build a player's modal log")]

PRELUDE = """
var window={};
var document={createElement:function(){var o={_t:''};
  Object.defineProperty(o,'textContent',{set:function(v){this._t=String(v);}});
  Object.defineProperty(o,'innerHTML',{get:function(){return this._t.replace(/&/g,'&amp;').replace(/</g,'&gt;').replace(/"/g,'&quot;');}});
  return o;}};
""" + HELPERS + """
function R(id, seq, team, yl, eyl, pid, name, sl, text, extra) {
  return Object.assign({play_id: id, seq: seq, team: team, yard_line: yl, end_yard_line: eyl,
    pid: pid, name: name, stat_line: sl || {}, play_text: text || '', play_state: 'VALID'}, extra || {});
}
function G(away, home, poss, yl) {
  return {game_id: 'g1', away: away, home: home, status: 'live', possession: poss, yard_line: yl,
    down: 1, distance: 10, field_position_reliable: true, game_quarter: 'Q3', game_clock: '10:57'};
}
var colors = {NE: '#002244', LAC: '#0080C6', PIT: '#FFB612', JAX: '#006778'};
function board(game, plays) {
  var fp = window._rzFieldPosition(game);
  var d = window._rzDeriveDrive(game, fp, plays);
  return {drive: d, html: window._rzFieldBoardHtml(game, fp, d, colors, null,
    {latest: window._rzLatestPlay(game, plays), meta: undefined, groups: window._rzPlayGroups(plays),
     ended: d ? null : window._rzLastDriveEnd(game, fp, plays), key: 'k'})};
}
function Xp(a) {
  var Gg = window._rzFbGeom;
  var u = Math.min(Math.max(a, -10), 110) + 10;
  var fx = Gg.FX0 + u / 120 * (Gg.FX1 - Gg.FX0), nx = Gg.NX0 + u / 120 * (Gg.NX1 - Gg.NX0);
  return Math.round((fx + (nx - fx) * 0.5) * 10) / 10;
}
function trail(html) {
  var m = html.match(/<path class="rz-fb2-line" d="([^"]*)"/);
  var g = html.match(/<path class="rz-fb2-glow" d="([^"]*)"/);
  var e = html.match(/<path class="rz-fb2-line is-done" d="([^"]*)"/);
  return {line: m ? m[1] : null, glow: g ? g[1] : null, done: e ? e[1] : null};
}
"""

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")


def _run(body):
    return json.loads(subprocess.check_output(["node", "-e", PRELUDE + body], text=True))


def _commands(d):
    """Parse an SVG path into [(cmd, [endpoint_x, endpoint_y]), ...]."""
    out = []
    for cmd, nums in re.findall(r"([MLQ])((?:\s*-?\d+(?:\.\d+)?)+)", d):
        vals = [float(v) for v in nums.split()]
        out.append((cmd, vals[-2], vals[-1]))
    return out


def _assert_chain(d, xs, types, my=97):
    """The path is one 'M', then exactly the expected commands, each
    ending on the expected spot at ground level."""
    assert d is not None
    assert d.count("M") == 1, d
    cmds = _commands(d)
    assert [c for c, _, _ in cmds] == ["M"] + types, d
    assert [x for _, x, _ in cmds[1:]] == pytest.approx(xs), d
    assert all(y == my for _, _, y in cmds), d
    return cmds


@needs_node
def test_snap_gap_walk_and_pass_starts_at_its_own_snap():
    out = _run("""
var plays = [
  R(1, 1, 'NE', 'NE 30', 'NE 40', '11', 'QB One', {pass_att: 1, pass_yds: 10}, 'pass'),
  R(1, 1, 'NE', 'NE 30', 'NE 40', '12', 'WR One', {rec: 1, rec_yds: 10, targets: 1}, 'pass'),
  // Penalty enforcement between plays: the next snap is the NE 35,
  // five yards back from where the pass ended (NE 40).
  R(2, 2, 'NE', 'NE 35', 'NE 38', '13', 'RB One', {carries: 1, rush_yds: 3}, 'run'),
  R(3, 3, 'NE', 'NE 38', 'LAC 47', '11', 'QB One', {pass_att: 1, pass_yds: 15}, 'pass'),
  R(3, 3, 'NE', 'NE 38', 'LAC 47', '14', 'WR Two', {rec: 1, rec_yds: 15, targets: 1}, 'pass')
];
var b = board(G('NE', 'LAC', 'NE', 'LAC 47'), plays);
var o = {snaps: b.drive.snaps, points: b.drive.points, kinds: b.drive.kinds,
  t: trail(b.html), x: {30: Xp(30), 35: Xp(35), 38: Xp(38), 40: Xp(40), 53: Xp(53)}};
console.log(JSON.stringify(o));
""")
    # The derivation now carries each play's own snap spot.
    assert out["snaps"] == [30, 35, 38]
    assert out["points"] == [40, 38, 53]
    # One continuous path: pass 30->40, ground walk back 40->35 (the
    # penalty), run 35->38, pass 38->53 starting at its OWN snap (38),
    # not at the previous play's end (40).
    cmds = _assert_chain(out["t"]["line"],
                         [out["x"][k] for k in ("40", "35", "38", "53")],
                         ["Q", "L", "L", "Q"])
    assert out["t"]["glow"] == out["t"]["line"]
    # No ground (L) segment spans the same x-range as a pass (Q) arc:
    # ranges are tracked through the chain, each command starting where
    # the previous one ended.
    pos = out["x"]["30"]
    ranges = []
    for cmd, x, _ in cmds[1:]:
        ranges.append((cmd, min(pos, x), max(pos, x)))
        pos = x
    q_ranges = [(lo, hi) for c, lo, hi in ranges if c == "Q"]
    for c, lo, hi in ranges:
        if c == "L":
            assert (lo, hi) not in q_ranges


@needs_node
def test_ended_drive_trail_is_also_one_continuous_path():
    out = _run("""
var plays = [
  R(1, 1, 'NE', 'NE 30', 'NE 40', '11', 'QB One', {pass_att: 1, pass_yds: 10}, 'pass'),
  R(1, 1, 'NE', 'NE 30', 'NE 40', '12', 'WR One', {rec: 1, rec_yds: 10, targets: 1}, 'pass'),
  R(2, 2, 'NE', 'NE 35', 'NE 38', '13', 'RB One', {carries: 1, rush_yds: 3}, 'run')
];
// Possession has flipped to LAC: no current NE drive, the board falls
// back to the finished drive's faded trail.
var b = board(G('NE', 'LAC', 'LAC', 'NE 38'), plays);
var o = {t: trail(b.html), x: {35: Xp(35), 38: Xp(38), 40: Xp(40)}};
console.log(JSON.stringify(o));
""")
    _assert_chain(out["t"]["done"],
                  [out["x"][k] for k in ("40", "35", "38")],
                  ["Q", "L", "L"])


@needs_node
def test_pit_drive_from_screenshots_traces_continuously():
    # Fabricated to the PIT drive in Kaedon's screenshot: 12 plays,
    # own 28 to the JAX 36 (the Boswell 54-yd FG spot), with an
    # incompletion, a sack, and a penalty walk-back between plays.
    out = _run("""
function lab(a) { return a < 50 ? 'PIT ' + a : (a === 50 ? '50' : 'JAX ' + (100 - a)); }
var spec = [
  ['pass', 28, 42], ['run', 42, 45], ['run', 45, 47], ['inc', 47, 47],
  ['pass', 47, 58], ['run', 58, 60], ['run', 50, 54], ['sack', 54, 46],
  ['run', 46, 49], ['pass', 49, 52], ['run', 52, 55], ['pass', 55, 64]
];
var plays = [], id = 0;
spec.forEach(function(s, i) {
  id += 1;
  var kind = s[0], yl = lab(s[1]), eyl = lab(s[2]), gain = s[2] - s[1];
  if (kind === 'pass') {
    plays.push(R(id, id, 'PIT', yl, eyl, '11', 'QB', {pass_att: 1, pass_yds: gain}, 'pass complete'));
    plays.push(R(id, id, 'PIT', yl, eyl, '12', 'WR', {rec: 1, rec_yds: gain, targets: 1}, 'pass complete'));
  } else if (kind === 'inc') {
    plays.push(R(id, id, 'PIT', yl, '', '11', 'QB', {pass_att: 1}, 'pass incomplete'));
  } else if (kind === 'sack') {
    plays.push(R(id, id, 'PIT', yl, eyl, '11', 'QB', {}, 'QB sacked at ' + eyl + ' for -8 yards.'));
    plays.push(R(id, id, 'JAX', yl, eyl, '99', 'DE', {sacks: 1}, 'QB sacked at ' + eyl + ' for -8 yards.'));
  } else {
    plays.push(R(id, id, 'PIT', yl, eyl, '13', 'RB', {carries: 1, rush_yds: gain}, 'run'));
  }
});
var b = board(G('PIT', 'JAX', 'PIT', 'JAX 36'), plays);
var o = {count: b.drive.count, start: b.drive.startAbs, snaps: b.drive.snaps, points: b.drive.points,
  t: trail(b.html),
  x: {28: Xp(28), 42: Xp(42), 45: Xp(45), 46: Xp(46), 47: Xp(47), 49: Xp(49), 50: Xp(50),
      52: Xp(52), 54: Xp(54), 55: Xp(55), 58: Xp(58), 60: Xp(60), 64: Xp(64)}};
console.log(JSON.stringify(o));
""")
    assert out["count"] == 12 and out["start"] == 28
    assert out["points"][-1] == 64  # the JAX 36
    assert out["snaps"][6] == 50  # walked back from the 60 (play 6's end)
    ends = ("42", "45", "47", "58", "60", "50", "54", "46", "49", "52", "55", "64")
    _assert_chain(out["t"]["line"], [out["x"][k] for k in ends],
                  ["Q", "L", "L", "Q", "L", "L", "L", "Q", "L", "Q", "L", "Q"])


@needs_node
def test_jax_drive_from_screenshots_traces_continuously():
    # Fabricated to the JAX drive in Kaedon's screenshots: 6 plays,
    # own 34 to the PIT 33, last play a Lawrence incompletion (which
    # contributes no segment and must not break the chain).
    out = _run("""
function lab(a) { return a < 50 ? 'PIT ' + a : (a === 50 ? '50' : 'JAX ' + (100 - a)); }
var spec = [
  ['pass', 66, 57], ['run', 57, 53], ['pass', 53, 45],
  ['run', 45, 40], ['pass', 40, 33], ['inc', 33, 33]
];
var plays = [], id = 0;
spec.forEach(function(s, i) {
  id += 1;
  var kind = s[0], yl = lab(s[1]), eyl = lab(s[2]), gain = s[1] - s[2];
  if (kind === 'pass') {
    plays.push(R(id, id, 'JAX', yl, eyl, '11', 'T.Lawrence', {pass_att: 1, pass_yds: gain}, 'pass complete'));
    plays.push(R(id, id, 'JAX', yl, eyl, '12', 'WR', {rec: 1, rec_yds: gain, targets: 1}, 'pass complete'));
  } else if (kind === 'inc') {
    plays.push(R(id, id, 'JAX', yl, '', '11', 'T.Lawrence', {pass_att: 1}, 'T.Lawrence pass incomplete short left to N.Boerkircher'));
  } else {
    plays.push(R(id, id, 'JAX', yl, eyl, '13', 'RB', {carries: 1, rush_yds: gain}, 'run'));
  }
});
var b = board(G('PIT', 'JAX', 'JAX', 'PIT 33'), plays);
var o = {count: b.drive.count, start: b.drive.startAbs, points: b.drive.points,
  t: trail(b.html),
  x: {33: Xp(33), 40: Xp(40), 45: Xp(45), 53: Xp(53), 57: Xp(57), 66: Xp(66)}};
console.log(JSON.stringify(o));
""")
    assert out["count"] == 6 and out["start"] == 66
    assert out["points"][-1] == 33  # the PIT 33
    ends = ("57", "53", "45", "40", "33")
    _assert_chain(out["t"]["line"], [out["x"][k] for k in ends],
                  ["Q", "L", "Q", "L", "Q"])
