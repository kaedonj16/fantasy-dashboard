"""ScoreZone field-board backload animation (Kaedon, 2026-12-10).

The play / TD animation used to fire only when the viewer was already
watching and a poll delivered exactly one new play: a TD that backloaded
in (initial page load, a bundled poll, or selecting the game after the
play) rendered as a static finished drive. Now the board's FIRST mount
for a game replays its latest play once -- last drive segment draws in,
and a current or just-ended TD drive gets the flash + TOUCHDOWN pill.

Gates pinned here:
- scorezone.js flags a render as a mount only when the selected game
  changed (fbBackload), and app.js synthesizes an animation only when
  the drive-signature registry holds NO baseline for that game yet, so
  a mid-session bulk refresh can never synthesize one.
- The game must be live / halftime; TD type only for a TD current drive
  or the just-ended TD drive (fbEnded is the last drive by construction,
  so stale TDs never replay).
- After the backload render the baseline is seeded normally, so the
  next single live arrival animates through the pre-existing path.
"""

import json
import shutil
import subprocess

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")


def _between(src, start_marker, end_marker):
    return src.split(start_marker, 1)[1].split(end_marker, 1)[0]


def _board_renderer():
    return _between(APP_JS, "window._rzRenderGameBoard = function",
                    "// Build a player's modal log")


def _field_board():
    return _between(APP_JS, "window._rzFieldBoardHtml = function",
                    "// Tap a play dot")


# ── scorezone.js: the mount flag ──────────────────────────────────────────
def test_scorezone_passes_fbbackload_on_mount_renders():
    assert "var _fbMountGid = null;" in SCOREZONE_JS
    board = _between(SCOREZONE_JS, "function _renderNflBoard()",
                     "var norm = _normGameStatus(g);")
    # A render is a mount exactly when the selected game changed since
    # the last board render; the flag rides the shared renderer call.
    assert "var fbMount = _fbMountGid !== _filters.nfl;" in board
    assert "if (fbMount) _fbMountGid = _filters.nfl;" in board
    assert "fbBackload: fbMount" in board
    # fbLive is the plain live mode OR a TD-carrying bundled poll for
    # this game (2026-12-14: a TD in a multi-play poll still
    # celebrates; everything else in that poll bulk-renders).
    assert (
        "fieldBoard: true, fbLive: _animationMode === 'live' "
        "|| (!!_fbTdBulkGame && _fbTdBulkGame === String(_filters.nfl)), "
        "pbpPlays: (_state.pbp_by_game || {})[_filters.nfl] || []"
    ) in board


def test_scope_switch_remounts_the_board():
    # After the touched-flag reset, the mount tracker clears too, so the
    # new scope's first board render counts as a mount.
    assert (
        "_nflTouched = false; // new scope gets a fresh single-live default decision\n"
        "        _fbMountGid = null;"
    ) in SCOREZONE_JS


# ── app.js: the synthesis gate ────────────────────────────────────────────
def test_backload_requires_no_prior_baseline_and_a_live_game():
    renderer = _board_renderer()
    # Baseline presence is captured BEFORE this render seeds it.
    assert "var fbHadBase=fbKey in fbReg;" in renderer
    # All three syntheses (current drive, just-ended drive, and the
    # non-offensive TD mount flag) share the gate: backload flag + no
    # baseline + live/halftime.
    assert renderer.count(
        "options.fbBackload&&!fbHadBase&&(live||status==='halftime')"
    ) == 3


def test_backload_replays_last_segment_from_previous_spot():
    renderer = _board_renderer()
    assert (
        "fromAbs:fbPts.length>1?fbPts[fbPts.length-2]:fbDrive.startAbs"
    ) in renderer
    assert "fbAnim={type:fbSig.td?'td':'play'," in renderer


def test_backload_seeds_baseline_and_keeps_live_arrival_path():
    renderer = _board_renderer()
    # The synthesis sits before the normal baseline seeding, so it can
    # only fire on the baseline-less render.
    synth = renderer.index("options.fbBackload&&!fbHadBase")
    assert synth < renderer.index("fbReg[fbKey]=fbSig;")
    # The live single-arrival rule is unchanged.
    assert "fbSig.count===fbPrev.count+1" in renderer
    assert (
        "fbPrev.points.every(function(p,i){return p===fbSig.points[i];})"
    ) in renderer


def test_just_ended_td_drive_is_flagged_through_to_the_field_board():
    renderer = _board_renderer()
    assert "fbEnded&&fbEnded.td" in renderer
    assert "fbEnded.outcome.type==='td'" in renderer
    assert "fbTdEnded=true;" in renderer
    assert "tdBackload:fbTdEnded" in renderer


def test_field_board_td_block_honours_the_ended_mount_flag():
    fb = _field_board()
    assert "extra.tdBackload" in fb
    assert "tdEndedMount" in fb
    # The flash/pill use the scoring team's colour and attacked end zone,
    # not the new possessing team's.
    assert "teamEff(ended.team)" in fb
    assert "ezPoly(tdSide !== 'away')" in fb


# ── Behaviour (node harness, same pattern as the live-arrival test) ──────
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_backload_animation_behaviour():
    helpers = APP_JS[APP_JS.index("window._rzNormalizeTeam") : APP_JS.index("// Build a player's modal log")]
    script = f"""
var window={{}};
var document={{createElement:function(){{var o={{_t:''}};
  Object.defineProperty(o,'textContent',{{set:function(v){{this._t=String(v);}}}});
  Object.defineProperty(o,'innerHTML',{{get:function(){{return this._t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}}});
  return o;}}}};
{helpers}
function row(playId, seq, team, yl, sl, extra) {{
  return Object.assign({{play_id: playId, seq: seq, team: team, pid: 'x', name: 'P',
    yard_line: yl, end_yard_line: '', play_text: '', play_state: 'VALID', stat_line: sl}}, extra || {{}});
}}
function gameAt(gid, yl, status, poss) {{
  return {{game_id: gid, away: 'CAR', home: 'GB', away_pts: 13, home_pts: 27, status: status,
    possession: poss, yard_line: yl, field_position_reliable: true,
    down: 1, distance: 10, game_quarter: 'Q4', game_clock: '14:28'}};
}}
var a1 = row('a1', 1, 'CAR', 'CAR 12', {{carries: 1, rush_yds: 8}});
var a2q = row('a2', 2, 'CAR', 'CAR 20', {{pass_att: 1, pass_yds: 12}});
var a2w = row('a2', 2, 'CAR', 'CAR 20', {{targets: 1, rec: 1, rec_yds: 12}});
var a3 = row('a3', 3, 'CAR', 'CAR 32', {{carries: 1, rush_yds: 4}});
var v1 = [a1, a2q, a2w], v2 = [a1, a2q, a2w, a3];
function board(gid, yl, plays, opts) {{
  return window._rzRenderGameBoard(gameAt(gid, yl, 'live', 'CAR'),
    Object.assign({{fieldBoard: true, pbpPlays: plays}}, opts || {{}}));
}}
var out = {{}};
// Mount with a backloaded drive: the latest play replays once.
out.mount = board('gA', 'CAR 32', v1, {{fbLive: false, fbBackload: true}});
out.mountRepeat = board('gA', 'CAR 32', v1, {{fbLive: false, fbBackload: true}});
// The baseline the mount seeded serves the normal live-arrival path.
out.afterMountArrival = board('gA', 'CAR 36', v2, {{fbLive: true}});
// A baseline seeded WITHOUT the flag (ordinary first render) blocks a
// later backload attempt: mid-session bulk refresh never synthesizes.
out.plainBase = board('gB', 'CAR 32', v1, {{fbLive: false}});
out.bulkRefresh = board('gB', 'CAR 32', v1, {{fbLive: false, fbBackload: true}});
// TD drive that backloaded whole: celebration on the mount render only.
var t1q = row('t1', 1, 'CAR', 'GB 20', {{pass_att: 1, pass_yds: 14}});
var t1w = row('t1', 1, 'CAR', 'GB 20', {{targets: 1, rec: 1, rec_yds: 14}});
var t2 = row('t2', 2, 'CAR', 'GB 6', {{carries: 1, rush_yds: 6, rush_td: 1}});
function tdBoard(plays, opts) {{
  return window._rzRenderGameBoard(gameAt('gC', 'GB 6', 'live', 'CAR'),
    Object.assign({{fieldBoard: true, pbpPlays: plays}}, opts || {{}}));
}}
out.tdMount = tdBoard([t1q, t1w, t2], {{fbLive: false, fbBackload: true}});
out.tdMountRepeat = tdBoard([t1q, t1w, t2], {{fbLive: false, fbBackload: true}});
// A final game never backload-animates.
out.finalMount = window._rzRenderGameBoard(gameAt('gD', 'CAR 32', 'final', 'CAR'),
  {{fieldBoard: true, fbLive: false, fbBackload: true, pbpPlays: v1}});
// Just-ended TD drive: possession has flipped, no current drive, but
// the last drive ended in a TD -- flash + pill on the mount only.
var e1q = row('e1', 1, 'CAR', 'GB 20', {{pass_att: 1, pass_yds: 14}}, {{end_yard_line: 'GB 6'}});
var e1w = row('e1', 1, 'CAR', 'GB 20', {{targets: 1, rec: 1, rec_yds: 14}}, {{end_yard_line: 'GB 6'}});
var e2 = row('e2', 2, 'CAR', 'GB 6', {{carries: 1, rush_yds: 6, rush_td: 1}});
var ko = row('k1', 3, 'CAR', 'CAR 35', {{}}, {{play_text: 'K kicks off 65 yards from CAR 35.'}});
function endedBoard(plays, opts) {{
  return window._rzRenderGameBoard(gameAt('gE', 'GB 25', 'live', 'GB'),
    Object.assign({{fieldBoard: true, pbpPlays: plays}}, opts || {{}}));
}}
out.endedMount = endedBoard([e1q, e1w, e2, ko], {{fbLive: false, fbBackload: true}});
out.endedRepeat = endedBoard([e1q, e1w, e2, ko], {{fbLive: false, fbBackload: true}});
console.log(JSON.stringify(out));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))
    # Mount replay: last segment draws in, once.
    mount = out["mount"]
    assert "rz-fb-anim-play" in mount and "is-new" in mount
    assert "--rz-fb-ball-from:" in mount
    assert "rz-fb-anim" not in out["mountRepeat"]
    # Baseline seeded by the mount: the next single live arrival animates
    # through the pre-existing path.
    assert "rz-fb-anim-play" in out["afterMountArrival"]
    # Mid-session bulk refresh (baseline present) never synthesizes.
    assert "rz-fb-anim" not in out["plainBase"]
    assert "rz-fb-anim" not in out["bulkRefresh"]
    # Backloaded TD drive: full celebration on mount, never on repeat.
    td = out["tdMount"]
    assert "rz-fb-anim-td" in td and "rz-fb-tdflash" in td
    assert ">TOUCHDOWN<" in td and "rz-fb-score-pop" in td
    assert "rz-fb-anim" not in out["tdMountRepeat"]
    assert "rz-fb-tdflash" not in out["tdMountRepeat"]
    # Final games stay static.
    assert "rz-fb-anim" not in out["finalMount"]
    assert "rz-fb-tdflash" not in out["finalMount"]
    # Just-ended TD drive: flash + pill on the mount render only.
    ended = out["endedMount"]
    assert "rz-fb-tdflash" in ended and 'class="rz-fb-td"' in ended
    assert "rz-fb-tdflash" not in out["endedRepeat"]
    assert 'class="rz-fb-td"' not in out["endedRepeat"]
