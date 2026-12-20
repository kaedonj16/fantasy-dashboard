"""ScoreZone TD + kick animation fixes (Kaedon, 2026-12-14).

The live TD celebration fired at t=0 (flash + pill + score pop all
before the ball arrived), had no landing moment, and never fired at
all when a poll bundled the TD with other plays. Return / defensive
TDs needed an exact goal-line end spot to celebrate. Pass plays
moved on a flat linear ease. The drive-end replay ran to ~9.5s.
Kick arcs (kickoff especially, on the cleared kickLive board) had
no marker at either end.

Pins here:
- CSS: the celebration is the BOLD style Kaedon picked from the TD
  animation mock (2026-12-14): 800ms hard-ease travel, then at the
  landing one big single-peak end-zone flash (.65s), a quick scale
  pulse on the whole board, the pill popping in oversized and
  settling (4.8s hold since 2026-12-19, was 1.7s then 3.2s), and the score pop synced to the landing (.8s).
  The rejected landing package (ripple rings, light sweep, trail
  wave, ball spring pop) is gone from CSS and app.js. The fly path
  is eased (not linear), kick start/end markers fade on arrivals,
  and reduced motion kills the bold pulse.
- app.js: a TD bundled into a multi-play poll celebrates (drive grew
  by >1, TD newly true, earlier spots unchanged); a special TD is
  keyed off latest.td alone (scorer from the TD row's team), with the
  turnover callout and the rz-fb-ev-int flare suppressed when the
  return scored; kick arcs carry a start ring + landing dot; the
  settled punt end dot sits at the landing spot; live FG gets its
  hold circle.
- scorezone.js: a live-intent bulk poll carrying a TD records the
  game in _fbTdBulkGame, and the board render passes fbLive for that
  game only.
"""

import json
import shutil
import subprocess

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
SCOREZONE_JS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _between(src, start_marker, end_marker):
    return src.split(start_marker, 1)[1].split(end_marker, 1)[0]


def _field_board():
    return _between(APP_JS, "window._rzFieldBoardHtml = function",
                    "// Tap a play dot")


def _board_renderer():
    return _between(APP_JS, "window._rzRenderGameBoard = function",
                    "// Build a player's modal log")


# ── CSS: BOLD celebration timing ────────────────────────────────────────
def test_bold_td_celebration_timing():
    # Travel snaps in over 800ms on the hard ease (easeOutQuart).
    assert "animation-duration: .8s; animation-timing-function: cubic-bezier(.25, 1, .5, 1); }" in CSS
    # One big single-peak flash at the landing, not the old 3s
    # decaying multi-peak flash.
    assert ".rz-fb-anim-td .rz-fb-tdflash { animation: rz-fb-tdflash .65s ease-out .8s backwards; }" in CSS
    flash = _between(CSS, "@keyframes rz-fb-tdflash", "@keyframes rz-fb-board-pulse")
    assert "18% { opacity: .95; }" in flash
    assert "24%" not in flash and "40%" not in flash and "58%" not in flash
    # Quick scale pulse on the whole board, no shake.
    assert ".rz-fb-anim-td .rz-fb-stage { animation: rz-fb-board-pulse .45s ease-out .8s backwards; }" in CSS
    assert "scale(1.022)" in CSS
    # The pill pops in oversized and settles, then fades inside the
    # bold window; it does not drop in by translate any more.
    assert ".rz-fb-anim-td .rz-fb-td { animation: rz-fb-td-pill 4.8s cubic-bezier(.34, 1.45, .64, 1) .8s both; }" in CSS
    pill = _between(CSS, "@keyframes rz-fb-td-pill", "@keyframes rz-fb-score-pop")
    assert "scale(1.6)" in pill and "scale(1.42)" in pill and "scale(1)" in pill
    assert "translate(-50%, -12px)" not in pill
    # Score pops once, synced to the landing.
    assert "rz-fb-score-pop .9s ease-out .8s both" in CSS


def test_rejected_landing_package_is_gone():
    for marker in ("rz-fb-ripple", "rz-fb-sweep", "rz-fb-ball-pop", "rz-fb-wave", "is-wave"):
        assert marker not in CSS
        assert marker not in APP_JS
    # The bold board pulse is static under reduced motion.
    reduced = CSS.split("@media (prefers-reduced-motion: reduce)", 1)[1].split(".rz-nfl-board--modal", 1)[0]
    assert ".rz-fb-anim-td .rz-fb-stage" in reduced


def test_pass_fly_is_eased_not_linear():
    assert ".rz-fb-fly .rz-fb-ball { animation-duration: 1s; animation-timing-function: cubic-bezier(.25, .6, .3, 1); }" in CSS
    assert ".rz-fb-anim .rz-fb-pin.is-fly { animation: rz-fb-pin-slide 1s cubic-bezier(.25, .6, .3, 1); }" in CSS
    assert "animation-timing-function: linear; }" not in _between(
        CSS, "/* The new stretch of line draws in", "/* Pin: glides")


def test_kick_marker_fades():
    assert ".rz-fb-ev-kickoff .rz-fb-kick-start { animation: rz-fb-fade-in .3s ease-out backwards; }" in CSS
    assert ".rz-fb-ev-kickoff .rz-fb-kick-end { animation: rz-fb-fade-in .35s ease-out 1s backwards; }" in CSS


# ── app.js / scorezone.js: gates and markers (string pins) ──────────────
def test_multi_play_poll_td_branch():
    renderer = _board_renderer()
    assert "fbSig.count>fbPrev.count+1&&fbSig.td&&!fbPrev.td" in renderer
    # The plain single-arrival rule is unchanged.
    assert "fbSig.count===fbPrev.count+1" in renderer


def test_scorezone_records_td_bulk_game():
    assert "var _fbTdBulkGame = null;" in SCOREZONE_JS
    assert "_fbTdBulkGame = String(tdEv.gameId);" in SCOREZONE_JS
    assert "_fbTdBulkGame === String(_filters.nfl)" in SCOREZONE_JS


def test_special_td_keyed_off_latest_td_alone():
    fb = _field_board()
    assert "sr.is_td || Number(sl2.def_td || 0) > 0 || (sr.kick && sr.kick.is_td)" in fb
    # No end-spot goal-line parse remains in the spTd gate.
    sp = _between(fb, "var spTd = null;", "if ((drive && drive.td) || tdEndedMount || spTd)")
    assert "_rzSpotAbs" not in sp
    # The turnover callout and the int flare step aside when it scored.
    assert "latest.turnover && !spTd" in fb
    assert "!(spTd && fbAnim.event === 'int')" in fb


def test_kick_markers_in_all_kick_states():
    fb = _field_board()
    # Live punt / kickoff arc: start ring + landing dot.
    assert "rz-fb2-start rz-fb-kick-start" in fb and "rz-fb2-enddot rz-fb-kick-end" in fb
    # Settled punt: the end dot reads the landing spot.
    assert "var endDotX = (o && o.type === 'punt' && o.toAbs != null) ? X(o.toAbs) : endX;" in fb
    # Live FG gains the hold circle the settled FG already had.
    assert "fgSvg = '<circle class=\"rz-fb2-hold\"" in fb


# ── Behaviour (node harness, same pattern as the backload suite) ──────
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_td_kick_animation_behaviour():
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
function gameAt(gid, yl, poss) {{
  return {{game_id: gid, away: 'CAR', home: 'GB', away_pts: 13, home_pts: 27, status: 'live',
    possession: poss, yard_line: yl, field_position_reliable: true,
    down: 1, distance: 10, game_quarter: 'Q4', game_clock: '14:28'}};
}}
function board(gid, yl, poss, plays, opts) {{
  return window._rzRenderGameBoard(gameAt(gid, yl, poss),
    Object.assign({{fieldBoard: true, pbpPlays: plays}}, opts || {{}}));
}}
var out = {{}};
// Multi-play poll: baseline is a 1-play drive; the next render carries
// TWO new plays, the second of them the TD.
var m1q = row('m1', 1, 'CAR', 'GB 20', {{pass_att: 1, pass_yds: 14}});
var m1w = row('m1', 1, 'CAR', 'GB 20', {{targets: 1, rec: 1, rec_yds: 14}});
var m2 = row('m2', 2, 'CAR', 'GB 6', {{carries: 1, rush_yds: 3}});
var m3 = row('m3', 3, 'CAR', 'GB 3', {{carries: 1, rush_yds: 3, rush_td: 1}});
out.mpBase = board('gM', 'GB 6', 'CAR', [m1q, m1w], {{fbLive: false}});
out.mpTd = board('gM', 'GB 3', 'CAR', [m1q, m1w, m2, m3], {{fbLive: true}});
out.mpRepeat = board('gM', 'GB 3', 'CAR', [m1q, m1w, m2, m3], {{fbLive: true}});
// Same bundled jump without the live flag: nothing celebrates.
out.bulkBase = board('gN', 'GB 6', 'CAR', [m1q, m1w], {{fbLive: false}});
out.bulkTd = board('gN', 'GB 3', 'CAR', [m1q, m1w, m2, m3], {{fbLive: false}});
// Kickoff on the cleared kickLive board: arc + start ring + landing dot.
var k1 = row('k1', 1, 'GB', 'GB 20', {{carries: 1, rush_yds: 7}});
var k2 = row('k2', 2, 'GB', 'GB 27', {{carries: 1, rush_yds: 6}});
var ko = row('k3', 3, 'GB', 'GB 35', {{}}, {{play_kind: 'kickoff', end_yard_line: 'CAR 20',
  play_text: 'E.Pineiro kicks off 65 yards from GB 35.'}});
out.kickoff = board('gK', 'GB 35', 'GB', [k1, k2, ko], {{fbLive: true}});
// Live punt: arc with both markers, drive presentation stays.
var p1 = row('p1', 1, 'GB', 'GB 20', {{carries: 1, rush_yds: 5}});
var p2 = row('p2', 2, 'GB', 'GB 25', {{carries: 1, rush_yds: 3}});
var pu = row('p3', 3, 'GB', 'GB 28', {{}}, {{play_kind: 'punt', end_yard_line: 'CAR 30',
  play_text: 'J.Hekker punts 42 yards to CAR 30.',
  kick: {{kind: 'punt', from_label: 'GB 28', to_label: 'CAR 30'}}}});
out.punt = board('gP', 'GB 28', 'GB', [p1, p2, pu], {{fbLive: true}});
console.log(JSON.stringify(out));
"""
    out = json.loads(subprocess.check_output(["node", "-e", script], text=True))

    # The bundled TD celebrates, once, with no landing-package markup.
    td = out["mpTd"]
    assert "rz-fb-anim-td" in td and "rz-fb-tdflash" in td and ">TOUCHDOWN<" in td
    assert "rz-fb-ripple" not in td and "rz-fb-sweep" not in td and "is-wave" not in td
    assert "rz-fb-anim" not in out["mpRepeat"]
    # Without the live flag the same jump stays a calm bulk render.
    assert "rz-fb-anim" not in out["bulkTd"]

    # KickLive kickoff: the arc is the board, and now it has its marks.
    ko = out["kickoff"]
    assert "rz-fb2-kick is-kickoff" in ko
    assert "rz-fb-kick-start" in ko and "rz-fb-kick-end" in ko
    assert 'class="rz-fb-pin' not in ko

    # Live punt: markers on the arc, pin/tag retained (drive's own play).
    pu = out["punt"]
    assert "rz-fb2-kick is-punt" in pu
    assert "rz-fb-kick-start" in pu and "rz-fb-kick-end" in pu
    assert 'class="rz-fb-pin' in pu
