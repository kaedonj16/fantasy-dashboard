"""ScoreZone drive-end replay (Kaedon, 2026-12-13).

On a board mount where the current drive is only a play or three old,
the viewer never saw how the previous drive ended. The board now runs
a sequence: Step A replays the previous drive's ending play as a ghost
(punt / FG arc, TD segment + flash, turnover return) at the normal
animation speed, holds the finished play on screen, then Step B
replays the current drive play by play to catch up, and settles live.

Gates pinned here:
- Same mount gate as the backload (fbBackload + no baseline + live /
  halftime), plus the current drive must be at play 1-3 and the
  previous drive must have a readable ending (an outcome, or a TD).
  A drive at play 4+, a first drive of the game, and a previous drive
  that merely expired all keep the plain backload.
- The ghost gets NO outcome chip / label / pill of its own; it gets
  the standard play pointer (pin + tag) naming who the ending play
  was about, resolved from the ending play's own rows: the TD scorer,
  the FG kicker (fgm row), the interceptor (defensive int row), the
  fumble recoverer. A routine punt names nobody -- the payload
  deliberately carries no punter row -- so its pointer is the
  punting team's pin.
- Timing lives in CSS (.rz-fb-seq): Step A draws at 1.15s, the hold
  runs to the 2.2s fade, Step B starts at 2.6s at 0.7s per play
  (compressed 2026-12-14; the shape is unchanged).
  Reduced motion renders the settled board with no ghost at all.
"""

import json
import shutil
import subprocess

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _between(src, start_marker, end_marker):
    return src.split(start_marker, 1)[1].split(end_marker, 1)[0]


def _board_renderer():
    return _between(APP_JS, "window._rzRenderGameBoard = function",
                    "// Build a player's modal log")


def _field_board():
    return _between(APP_JS, "window._rzFieldBoardHtml = function",
                    "// Tap a play dot")


# ── app.js: derivation + gate ─────────────────────────────────────────────
def test_prev_drive_end_helper_and_end_seq():
    assert "window._rzPrevDriveEnd = function" in APP_JS
    # The ending play's group is stamped on the derived drive so the
    # board can resolve its actor for the pointer.
    assert "d.endSeq = endSeq;" in APP_JS
    # Only a readable ending replays: an outcome, or a TD.
    assert "if (!prev || (!prev.outcome && !prev.td)) return null;" in APP_JS


def test_renderer_seq_gate_and_handoff():
    renderer = _board_renderer()
    assert "fbPrevEnded=window._rzPrevDriveEnd(game,fp,options.pbpPlays,fbDrive);" in renderer
    assert "fbDrive.count<=3" in renderer
    assert "fbAnim={type:'seq',fromAbs:fbDrive.startAbs,fd:false};" in renderer
    assert "prevEnded:fbPrevEnded" in renderer
    # The header score pop is suppressed for the sequence.
    assert "if(fbAnim&&fbAnim.type==='seq') fbTdPop=false;" in renderer
    # The pre-existing backload gate string keeps its exact shape (the
    # backload suite pins its count at three).
    assert renderer.count(
        "options.fbBackload&&!fbHadBase&&(live||status==='halftime')"
    ) == 3


def test_field_board_seq_hooks():
    fb = _field_board()
    assert "fbAnim.type === 'seq'" in fb
    assert "rz-fb2-ghost" in fb and "rz-fb-ghost-pin" in fb and "rz-fb-ghost-tag" in fb
    # The ghost never renders an outcome chip for itself.
    ghost = _between(fb, "// ── Drive-end replay Step A", "// ── Live kick flight")
    assert "rz-fb-outcome" not in ghost
    assert "Last drive" not in ghost


# ── CSS: the sequence timeline ────────────────────────────────────────────
def test_css_sequence_rules():
    assert "@keyframes rz-fb-seq-ghostfade" in CSS
    for name in ("rz-fb-seq-move1", "rz-fb-seq-move2", "rz-fb-seq-move3"):
        assert f"@keyframes {name}" in CSS
    # Step A draws at the normal speed; the fade starts at 2.2s;
    # Step B joins at 2.6s (compressed 2026-12-14).
    assert (".rz-fb-seq .rz-fb2-ghost-draw, .rz-fb-seq .rz-fb2-ghost .rz-fb2-kick "
            "{ stroke-dasharray: 1; animation: rz-fb-draw 1.15s") in CSS
    assert "animation: rz-fb-seq-ghostfade .4s ease-out 2.2s both" in CSS
    assert "--rz-fb-seq-bdelay, 2.6s" in CSS
    # Reduced motion: no ghost at all, settled board only.
    assert ".rz-fb2-ghost, .rz-fb-ghost-pin, .rz-fb-ghost-tag { display: none; }" in CSS
    # The sequence adds no new pill styling and no banned radius.
    seq_css = _between(CSS, "/* ── Drive-end replay sequence",
                       "@media (prefers-reduced-motion: reduce)")
    assert "border-radius" not in seq_css and "999px" not in seq_css


# ── Behaviour (node harness, same pattern as the backload suite) ─────────
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_drive_end_replay_behaviour():
    helpers = APP_JS[APP_JS.index("window._rzNormalizeTeam") : APP_JS.index("// Build a player's modal log")]
    script = f"""
var window={{}};
var document={{createElement:function(){{var o={{_t:''}};
  Object.defineProperty(o,'textContent',{{set:function(v){{this._t=String(v);}}}});
  Object.defineProperty(o,'innerHTML',{{get:function(){{return this._t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}}});
  return o;}}}};
{helpers}
function R(id, seq, team, yl, eyl, pid, name, sl, text, extra) {{
  return Object.assign({{play_id: id, seq: seq, team: team, yard_line: yl, end_yard_line: eyl,
    pid: pid, name: name, stat_line: sl || {{}}, play_text: text || '', play_state: 'VALID'}}, extra || {{}});
}}
function gameAt(gid, yl, poss) {{
  return {{game_id: gid, away: 'CAR', home: 'GB', away_pts: 13, home_pts: 27, status: 'live',
    possession: poss, yard_line: yl, field_position_reliable: true,
    down: 1, distance: 10, game_quarter: 'Q3', game_clock: '9:41'}};
}}
var meta = function(row) {{ return {{ pid: String((row && row.pid) || ''), name: String((row && row.name) || ''), pos: '', espnHeadshot: '' }}; }};
function board(gid, yl, poss, plays, opts) {{
  return window._rzRenderGameBoard(gameAt(gid, yl, poss),
    Object.assign({{fieldBoard: true, fbLive: false, fbMeta: meta, pbpPlays: plays}}, opts || {{}}));
}}
var out = {{}};
// ── Previous drive ended in a punt; current drive is 2 plays old. ──
var puntPlays = [
  R('p1', 1, 'CAR', 'CAR 20', 'CAR 27', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 7}}, 'C.Hubbard up the middle for 7 yards.'),
  R('p2', 2, 'CAR', 'CAR 27', 'CAR 40', '102', 'Bryce Young', {{pass_att: 1, pass_yds: 13}}, 'B.Young pass to A.Thielen for 13 yards.'),
  R('p2', 2, 'CAR', 'CAR 27', 'CAR 40', '103', 'Adam Thielen', {{targets: 1, rec: 1, rec_yds: 13}}, 'B.Young pass to A.Thielen for 13 yards.'),
  R('p3', 3, 'CAR', 'CAR 40', 'CAR 45', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 5}}, 'C.Hubbard for 5 yards.'),
  R('p4', 4, 'CAR', 'CAR 45', 'GB 18', '', '', {{}}, 'J.Hekker punts 37 yards to GB 18, fair catch.',
    {{play_kind: 'punt', kick: {{kind: 'punt', special: null, from_label: 'CAR 45', kick_team: 'CAR', recv_team: 'GB', returner_pid: '', returner_name: ''}}}}),
  R('c1', 6, 'GB', 'GB 18', 'GB 26', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 8}}, 'J.Jacobs for 8 yards.'),
  R('c2', 7, 'GB', 'GB 26', 'GB 38', '202', 'Jordan Love', {{pass_att: 1, pass_yds: 12}}, 'J.Love pass to R.Doubs for 12 yards.'),
  R('c2', 7, 'GB', 'GB 26', 'GB 38', '203', 'Romeo Doubs', {{targets: 1, rec: 1, rec_yds: 12}}, 'J.Love pass to R.Doubs for 12 yards.')
];
out.punt = board('gP', 'GB 38', 'GB', puntPlays, {{fbBackload: true}});
out.puntRepeat = board('gP', 'GB 38', 'GB', puntPlays, {{fbBackload: true}});
out.puntNoFlag = board('gP2', 'GB 38', 'GB', puntPlays, {{}});
// ── Previous drive ended in a rushing TD; current drive 2 plays. ──
var tdPlays = [
  R('t1', 1, 'CAR', 'GB 20', 'GB 6', '102', 'Bryce Young', {{pass_att: 1, pass_yds: 14}}, 'B.Young pass to A.Thielen for 14 yards.'),
  R('t1', 1, 'CAR', 'GB 20', 'GB 6', '103', 'Adam Thielen', {{targets: 1, rec: 1, rec_yds: 14}}, 'B.Young pass to A.Thielen for 14 yards.'),
  R('t2', 2, 'CAR', 'GB 6', 'GB 0', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 6, rush_td: 1}}, 'C.Hubbard for 6 yards, TOUCHDOWN.'),
  R('t3', 3, 'CAR', 'GB 15', 'GB 15', '104', 'Eddy Pineiro', {{xpm: 1, xpa: 1}}, 'E.Pineiro extra point is GOOD.'),
  R('t4', 4, 'CAR', 'CAR 35', 'GB 22', '', '', {{}}, 'E.Pineiro kicks off 65 yards from CAR 35.', {{play_kind: 'kickoff'}}),
  R('c1', 5, 'GB', 'GB 22', 'GB 30', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 8}}, 'J.Jacobs for 8 yards.'),
  R('c2', 6, 'GB', 'GB 30', 'GB 41', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 11}}, 'J.Jacobs for 11 yards.')
];
out.td = board('gT', 'GB 41', 'GB', tdPlays, {{fbBackload: true}});
// ── Previous drive ended in a field goal; current drive 1 play. ──
var fgPlays = [
  R('f1', 1, 'CAR', 'GB 40', 'GB 25', '102', 'Bryce Young', {{pass_att: 1, pass_yds: 15}}, 'B.Young pass to A.Thielen for 15 yards.'),
  R('f1', 1, 'CAR', 'GB 40', 'GB 25', '103', 'Adam Thielen', {{targets: 1, rec: 1, rec_yds: 15}}, 'B.Young pass to A.Thielen for 15 yards.'),
  R('f2', 2, 'CAR', 'GB 25', 'GB 18', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 7}}, 'C.Hubbard for 7 yards.'),
  R('f3', 3, 'CAR', 'GB 18', 'GB 18', '104', 'Eddy Pineiro', {{fgm: 1, fga: 1}}, 'E.Pineiro 36 yard field goal is GOOD.'),
  R('c1', 4, 'GB', 'GB 25', 'GB 33', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 8}}, 'J.Jacobs for 8 yards.')
];
out.fg = board('gF', 'GB 33', 'GB', fgPlays, {{fbBackload: true}});
// ── Previous drive ended in an interception; current drive 3 plays. ──
var intPlays = [
  R('i1', 1, 'CAR', 'CAR 30', 'CAR 40', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 10}}, 'C.Hubbard for 10 yards.'),
  R('i2', 2, 'CAR', 'CAR 40', 'CAR 45', '102', 'Bryce Young', {{pass_att: 1, int: 1}}, 'B.Young pass INTERCEPTED by J.Alexander at CAR 40.'),
  R('i2', 2, 'GB', 'CAR 40', 'CAR 45', '301', 'Jaire Alexander', {{def_int: 1}}, 'B.Young pass INTERCEPTED by J.Alexander at CAR 40.'),
  R('c1', 3, 'GB', 'CAR 45', 'CAR 38', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 7}}, 'J.Jacobs for 7 yards.'),
  R('c2', 4, 'GB', 'CAR 38', 'CAR 30', '202', 'Jordan Love', {{pass_att: 1, pass_yds: 8}}, 'J.Love pass to R.Doubs for 8 yards.'),
  R('c2', 4, 'GB', 'CAR 38', 'CAR 30', '203', 'Romeo Doubs', {{targets: 1, rec: 1, rec_yds: 8}}, 'J.Love pass to R.Doubs for 8 yards.'),
  R('c3', 5, 'GB', 'CAR 30', 'CAR 24', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 6}}, 'J.Jacobs for 6 yards.')
];
out.int = board('gI', 'CAR 24', 'GB', intPlays, {{fbBackload: true}});
// ── Current drive at play 4: no sequence, plain backload. ──
var fourPlays = puntPlays.concat([
  R('c3', 8, 'GB', 'GB 38', 'GB 44', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 6}}, 'J.Jacobs for 6 yards.'),
  R('c4', 9, 'GB', 'GB 44', 'CAR 48', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 8}}, 'J.Jacobs for 8 yards.')
]);
out.four = board('g4', 'CAR 48', 'GB', fourPlays, {{fbBackload: true}});
// ── First drive of the game: nothing before it, plain backload. ──
out.first = board('g1st', 'GB 38', 'GB', puntPlays.slice(5), {{fbBackload: true}});
// ── Previous drive simply expired (half): no readable ending. ──
var halfPlays = [
  R('h1', 1, 'CAR', 'CAR 20', 'CAR 27', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 7}}, 'C.Hubbard for 7 yards.', {{down: 1}}),
  R('h2', 2, 'CAR', 'CAR 27', 'CAR 33', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 6}}, 'C.Hubbard for 6 yards.', {{down: 2}}),
  R('h3', 3, 'CAR', 'CAR 35', 'GB 25', '', '', {{}}, 'E.Pineiro kicks off 65 yards from CAR 35.', {{play_kind: 'kickoff'}}),
  R('c1', 4, 'GB', 'GB 25', 'GB 33', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 8}}, 'J.Jacobs for 8 yards.'),
  R('c2', 5, 'GB', 'GB 33', 'GB 41', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 8}}, 'J.Jacobs for 8 yards.')
];
out.half = board('gH', 'GB 41', 'GB', halfPlays, {{fbBackload: true}});
console.log(JSON.stringify(out));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))

    punt = out["punt"]
    assert "rz-fb-seq" in punt and "rz-fb-seq-n2" in punt
    assert "rz-fb2-ghost" in punt and "rz-fb2-kick is-punt" in punt
    # Step B: both segments present with staggered delays from 2.6s.
    assert "animation-delay:2.60s" in punt and "animation-delay:3.30s" in punt
    assert "--rz-fb-seq-p2" in punt
    # The punt pointer is the punting team's pin (the payload names no
    # punter), its tag carries only the spot -- no player, no chip.
    assert "rz-fb-ghost-pin" in punt and "rz-fb-ghost-pin is-player" not in punt
    assert '<span class="rz-fb-flag">CAR 45</span>' in punt
    assert "Hekker" not in punt
    assert "rz-fb-outcome" not in punt and "Last drive" not in punt
    # Mount-once: a repeat render and a flagless render stay static.
    assert "rz-fb-seq" not in out["puntRepeat"] and "rz-fb2-ghost" not in out["puntRepeat"]
    assert "rz-fb-seq" not in out["puntNoFlag"]

    td = out["td"]
    assert "rz-fb-seq-n2" in td and "rz-fb-tdflash" in td
    # The pointer names the scorer, in the standard who slot.
    assert '<span class="rz-fb-who">C.Hubbard</span>' in td
    assert "rz-fb-ghost-pin is-player" in td
    # No TOUCHDOWN pill for the ghost replay.
    assert ">TOUCHDOWN<" not in td and 'class="rz-fb-td"' not in td

    fg = out["fg"]
    assert "rz-fb-seq-n1" in fg and "rz-fb2-kick is-fg is-good" in fg
    # The pointer names the kicker from his fgm row; no GOOD tag.
    assert '<span class="rz-fb-who">E.Pineiro</span>' in fg
    assert "rz-fb-fg" not in fg

    intx = out["int"]
    assert "rz-fb-seq-n3" in intx and "--rz-fb-seq-p3" in intx
    # The pointer names the interceptor; the return stretch draws too
    # (trail + return = two ghost-draw paths).
    assert '<span class="rz-fb-who">J.Alexander</span>' in intx
    assert intx.count("rz-fb2-ghost-draw") == 2

    # Play 4+: the sequence never fires; the plain backload remains.
    assert "rz-fb-seq" not in out["four"] and "rz-fb2-ghost" not in out["four"]
    assert "rz-fb-anim-play" in out["four"]
    # First drive / expired previous drive: same, no ghost.
    assert "rz-fb-seq" not in out["first"] and "rz-fb-anim-play" in out["first"]
    assert "rz-fb-seq" not in out["half"] and "rz-fb2-ghost" not in out["half"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_drive_end_replay_reduced_motion_settles():
    helpers = APP_JS[APP_JS.index("window._rzNormalizeTeam") : APP_JS.index("// Build a player's modal log")]
    script = f"""
var window={{ matchMedia: function() {{ return {{ matches: true }}; }} }};
var document={{createElement:function(){{var o={{_t:''}};
  Object.defineProperty(o,'textContent',{{set:function(v){{this._t=String(v);}}}});
  Object.defineProperty(o,'innerHTML',{{get:function(){{return this._t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}}});
  return o;}}}};
{helpers}
function R(id, seq, team, yl, eyl, pid, name, sl, text, extra) {{
  return Object.assign({{play_id: id, seq: seq, team: team, yard_line: yl, end_yard_line: eyl,
    pid: pid, name: name, stat_line: sl || {{}}, play_text: text || '', play_state: 'VALID'}}, extra || {{}});
}}
var plays = [
  R('p1', 1, 'CAR', 'CAR 20', 'CAR 27', '101', 'Chuba Hubbard', {{carries: 1, rush_yds: 7}}, 'C.Hubbard for 7 yards.'),
  R('p4', 4, 'CAR', 'CAR 45', 'GB 18', '', '', {{}}, 'J.Hekker punts 37 yards to GB 18, fair catch.',
    {{play_kind: 'punt', kick: {{kind: 'punt', special: null, from_label: 'CAR 45', kick_team: 'CAR', recv_team: 'GB', returner_pid: '', returner_name: ''}}}}),
  R('c1', 6, 'GB', 'GB 18', 'GB 26', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 8}}, 'J.Jacobs for 8 yards.'),
  R('c2', 7, 'GB', 'GB 26', 'GB 38', '201', 'Josh Jacobs', {{carries: 1, rush_yds: 6}}, 'J.Jacobs for 6 yards.')
];
var game = {{game_id: 'gRM', away: 'CAR', home: 'GB', away_pts: 13, home_pts: 27, status: 'live',
  possession: 'GB', yard_line: 'GB 38', field_position_reliable: true,
  down: 1, distance: 10, game_quarter: 'Q3', game_clock: '9:41'}};
var html = window._rzRenderGameBoard(game,
  {{fieldBoard: true, fbLive: false, fbBackload: true, pbpPlays: plays}});
console.log(JSON.stringify({{html: html}}));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    html = out["html"]
    # No sequence, no ghost: the settled current drive only.
    assert "rz-fb-seq" not in html and "rz-fb2-ghost" not in html
    assert "rz-fb2-line" in html
