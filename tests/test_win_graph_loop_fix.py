"""Win % Graph loop fix (Kaedon, 2026-12-20).

Screenshot: the graph line looped backwards at the top right and the
legend corners (70/30) disagreed with the slide header (60/40). Three
defects, three fixes:

1. An injury-out step whose observed time fell outside its game's
   captured play span was plotted at its own window's clamped edge
   while its prob came from the late sweep state -- an early-x /
   late-prob point appended mid-list, and the client drew the line
   backwards to reach it. Steps now plot at their sweep position
   (clamped between the previous point and the next play), and
   build_series guarantees an x-monotonic series (stable sort by x).
   (Swing semantics changed 2026-12-20 with the key-play attribution
   fix: a play's swing is its play-points-only delta recorded during
   the sweep, NOT the displayed jump into it -- see
   tests/test_win_prob_graph.py.)
2. The client never draws a backtracking path: renderChart drops
   out-of-order pixel points and smoothPath filters them before
   smoothing.
3. refreshNumbers was numbers-only even when the fetched series had
   moved, so corners, painted line and header showed three different
   states. When the fetched last point differs from the painted one,
   the line is redrawn from that same fetch; corners and line always
   come from one series.

Play payloads are shaped exactly like utils.scorezone_store rows (as
in tests/test_win_prob_graph.py / test_winprob_injury_out.py).
"""
from __future__ import annotations

import datetime

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("numpy")

from zoneinfo import ZoneInfo

_ET = ZoneInfo("America/New_York")

SCORING = {
    "pass_yd": 0.04, "pass_td": 4, "pass_int": -2,
    "rush_yd": 0.1, "rush_td": 6,
    "rec": 1, "rec_yd": 0.1, "rec_td": 6,
}


def _ts(day, hour, minute):
    return datetime.datetime(2026, 9, day, hour, minute, tzinfo=_ET).timestamp()


def _starter(pid, name, pos, nfl):
    return {"pid": pid, "name": name, "pos": pos, "nfl": nfl}


LEFT = [
    _starter("LQB", "Left QB", "QB", "KC"),
    _starter("LRB", "Left RB", "RB", "KC"),
    _starter("LWR", "Left WR", "WR", "KC"),
    _starter("LTE", "Left TE", "TE", "KC"),
]
RIGHT = [
    _starter("RQB", "Right QB", "QB", "BUF"),
    _starter("RRB", "Right RB", "RB", "BUF"),
    _starter("RWR", "Right WR", "WR", "BUF"),
    _starter("RTE", "Right TE", "TE", "BUF"),
]
PROJ = {p["pid"]: v for p, v in zip(LEFT + RIGHT,
                                    [20, 15, 14, 10, 20, 15, 14, 10])}
SUN1 = "20260927_KC@BUF"   # Sunday 1 PM game
SUN4 = "20260927_DEN@LV"   # Sunday 4:25 game (first play -> Sun 4 window)


def _play(game, play_id, seq, ts, quarter, clock, pid, name, team,
          stat_line, is_td=False):
    return {
        "play_id": play_id, "seq": seq, "game_id": game,
        "quarter": quarter, "clock": clock, "down": "1", "distance": "10",
        "yard_line": "BUF 25", "play_text": "play", "pid": pid,
        "name": name, "team": team, "stat_line": stat_line,
        "is_td": is_td, "_observed_ts": ts,
    }


def _sun1_plays():
    return [
        _play(SUN1, "a", 1, _ts(27, 13, 5), "1", "12:00", "LQB", "Left QB", "KC",
              {"pass_yds": 40, "pass_cmp": 3, "pass_att": 4}),
        _play(SUN1, "b", 2, _ts(27, 13, 20), "1", "8:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 30, "pass_cmp": 2, "pass_att": 3}),
        _play(SUN1, "c", 3, _ts(27, 13, 45), "2", "10:00", "LRB", "Left RB", "KC",
              {"carries": 4, "rush_yds": 18}),
        _play(SUN1, "d", 4, _ts(27, 14, 10), "2", "4:00", "RRB", "Right RB", "BUF",
              {"carries": 3, "rush_yds": 12}),
        _play(SUN1, "e", 5, _ts(27, 14, 40), "3", "9:00", "LQB", "Left QB", "KC",
              {"pass_yds": 25, "pass_cmp": 2, "pass_att": 2}),
        _play(SUN1, "f", 6, _ts(27, 15, 5), "3", "3:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 20, "pass_cmp": 1, "pass_att": 2}),
        _play(SUN1, "g", 7, _ts(27, 15, 50), "4", "0:30", "RRB", "Right RB", "BUF",
              {"carries": 1, "rush_yds": 3}),
    ]


def _series(plays, **kw):
    from dashboard_services import win_prob_graph as wpg
    return wpg.build_series(
        left_starters=LEFT, right_starters=RIGHT, proj_map=PROJ,
        scoring_settings=SCORING, plays=plays, **kw)


def _xs(out):
    return [p["x"] for p in out["points"]]


# ── (a) out-of-span injury mark: no backtrack, honest swing ────────────────

def test_injury_mark_emitted_after_later_window_point_never_backtracks():
    # The screenshot geometry: LWR (Sun 1 PM game) is first observed
    # Out at 16:28 -- after a Sun 4 PM window play (16:26, x ~3.5) has
    # already been swept, before his own game's next play (16:30).
    # The old code plotted the step at his window's fraction (~2.99),
    # AFTER the 3.5 point: the line ran backwards to reach it.
    plays = _sun1_plays() + [
        _play(SUN4, "x1", 1, _ts(27, 16, 26), "1", "14:00", "RTE",
              "Right TE", "DEN", {"rec": 1, "rec_yds": 9}),
        _play(SUN1, "h", 8, _ts(27, 16, 30), "4", "1:30", "LQB",
              "Left QB", "KC", {"pass_yds": 15, "pass_cmp": 1, "pass_att": 1}),
    ]
    out = _series(plays, injury_events=[{"pid": "LWR", "ts": _ts(27, 16, 28)}])
    assert out is not None
    xs = _xs(out)
    assert xs == sorted(xs), f"series backtracks: {xs}"
    # The step still lands as a key moment (its swing clears 5%), and
    # its recorded swing is exactly the jump the displayed line makes
    # into it -- recomputed against the displayed neighbour, not the
    # sweep neighbour it was emitted next to.
    keys = [p for p in out["points"]
            if p.get("key") and p["key"].get("kind") == "injury_out"]
    assert len(keys) == 1
    pt = keys[0]
    idx = out["points"].index(pt)
    assert pt["swing"] == pytest.approx(
        pt["left_prob"] - out["points"][idx - 1]["left_prob"], abs=0.0011)
    assert abs(pt["swing"]) >= 0.05
    # The terminal flat point still holds the SWEEP-final prob (the
    # official final -- here the 16:30 play's prob), not the max-x
    # point's prob (the injury step's).
    sweep_final = [p for p in out["points"]
                   if p["ts"] == _ts(27, 16, 30) and p["x"] < 6.0]
    assert len(sweep_final) == 1
    assert out["points"][-1]["left_prob"] == pytest.approx(
        sweep_final[0]["left_prob"])


def test_injury_mark_after_games_last_captured_play_stays_monotonic():
    # Mark observed Sunday evening for a Sun 1 PM player, after his
    # game's captured plays end, while a later window's game is still
    # sweeping: wherever the step lands, the series never backtracks.
    plays = _sun1_plays() + [
        _play(SUN4, "x1", 1, _ts(27, 16, 26), "1", "14:00", "RTE",
              "Right TE", "DEN", {"rec": 1, "rec_yds": 9}),
        _play(SUN4, "x2", 2, _ts(27, 17, 40), "2", "6:00", "RTE",
              "Right TE", "DEN", {"rec": 1, "rec_yds": 12}),
    ]
    out = _series(plays, injury_events=[{"pid": "LWR", "ts": _ts(27, 17, 0)}])
    assert out is not None
    xs = _xs(out)
    assert xs == sorted(xs), f"series backtracks: {xs}"


# ── (b) in-span injury mark still produces its key moment ──────────────────

def test_in_span_injury_mark_still_keyed_after_loop_fix():
    out = _series(_sun1_plays(), injury_events=[
        {"pid": "LWR", "ts": _ts(27, 13, 55)}])
    assert out is not None
    keys = [p for p in out["points"]
            if p.get("key") and p["key"].get("kind") == "injury_out"]
    assert len(keys) == 1
    assert keys[0]["key"]["text"] == "Ruled Out"
    assert keys[0]["key"]["side"] == "right"
    xs = _xs(out)
    assert xs == sorted(xs)


# ── (c) mixed Thu/Sat/Sun fixture: series sorted by x ──────────────────────

def test_mixed_thu_sat_sun_series_is_x_sorted():
    thu = "20260924_KC@BUF"
    sat = "20260926_KC@BUF"
    plays = [
        _play(thu, "t1", 1, _ts(24, 20, 5), "1", "12:00", "LQB", "Left QB", "KC",
              {"pass_yds": 35, "pass_cmp": 2, "pass_att": 3}),
        _play(thu, "t2", 2, _ts(24, 20, 20), "1", "8:00", "RQB", "Right QB", "BUF",
              {"pass_yds": 22, "pass_cmp": 1, "pass_att": 2}),
        _play(sat, "s1", 1, _ts(26, 19, 5), "1", "12:00", "LRB", "Left RB", "KC",
              {"carries": 3, "rush_yds": 14}),
        _play(sat, "s2", 2, _ts(26, 19, 20), "1", "8:00", "RRB", "Right RB", "BUF",
              {"carries": 2, "rush_yds": 9}),
    ] + _sun1_plays()
    # A Saturday player's mark observed Sunday (outside his game's
    # captured span) must not break the ordering either.
    out = _series(plays, injury_events=[{"pid": "LRB", "ts": _ts(27, 12, 0)}])
    assert out is not None
    assert "Saturday" in out["windows"]
    xs = _xs(out)
    assert xs == sorted(xs), f"series backtracks: {xs}"
    # Swing is deliberately NOT asserted against the displayed jump
    # into each point: since the 2026-12-20 key-play attribution fix a
    # play's swing is its play-points-only delta (state changes bundled
    # into the displayed jump are not credited to the play). The x
    # ordering above is this test's invariant now.


# ── client: smoothPath never backtracks ────────────────────────────────────

def _wpg_js() -> str:
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "static" / "app.js").read_text(
        encoding="utf-8")
    wpg = js[js.index("window.brWinGraph = (function"):]
    return wpg[:wpg.index("window.brRzm")]


def test_smooth_path_never_draws_backwards_node_behavior():
    """Behavioral (node): the real smoothPath, fed a series with an
    out-of-order point (the loop), emits a path whose x coordinates
    never decrease."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    smooth = wpg[wpg.index("function smoothPath(pts, h)"):]
    smooth = smooth[:smooth.index("\n  }\n") + len("\n  }\n")]
    harness = (
        "var PADT = 12, H = 190, PADB = 8;\n" + smooth + r"""
function xs(d){ var n = (d.match(/-?\d+(?:\.\d+)?/g) || []).map(Number);
  var out = []; for (var i = 0; i < n.length; i += 2) out.push(n[i]); return out; }
var loop = smoothPath([{x:6,y:150},{x:200,y:60},{x:60,y:90},{x:300,y:40}]);
if (!loop) process.exit(2);
var lx = xs(loop);
for (var i = 1; i < lx.length; i++) { if (lx[i] < lx[i-1] - 1e-9) process.exit(3); }
// Monotonic input is untouched: still starts at the first point and
// ends at the last.
var ok = smoothPath([{x:6,y:150},{x:110,y:60},{x:300,y:150}]);
if (ok.indexOf('M6,150') !== 0) process.exit(4);
if (ok.lastIndexOf('300,150') === -1) process.exit(5);
process.exit(0);
"""
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "smooth_loop_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout


def test_render_chart_drops_out_of_order_points():
    wpg = _wpg_js()
    render = wpg[wpg.index("function renderChart(el, st)"):]
    render = render[:render.index("function updateLegend")]
    assert "px.x < pts[pts.length - 1].x - 0.01" in render


# ── (d) refresh path: corners and line from the same fetched series ────────

def test_refresh_redraws_line_when_series_moved():
    wpg = _wpg_js()
    refresh = wpg[wpg.index("function refreshNumbers(el, st)"):]
    refresh = refresh[:refresh.index("// ── Refresh-swap transplant")]
    # The painted-vs-fetched comparison exists and the moved branch
    # redraws from the fetched body (renderChart re-derives pix AND
    # the legend from st.data, which was just replaced by the fetch).
    assert "seriesMoved" in refresh
    assert "paintedLast.left_prob !== freshLast.left_prob" in refresh
    assert "renderChart(el, st);" in refresh
    # The unchanged-series path stays numbers-only, corners fed the
    # fetched last point exactly as before.
    assert "updateLegend(el, st, body.points[body.points.length - 1]);" in refresh


def test_refresh_numbers_node_behavior_same_series_for_corners_and_line():
    """Behavioral (node): the real refreshNumbers with stubbed fetch /
    render / legend. A fetch whose last point differs from the
    painted series redraws the line from that fetch (and does not
    ALSO write corners from a different state); a fetch that ends
    where the painted series ends stays numbers-only."""
    import os
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    if os.environ.get("SKIP_NODE") == "1":
        pytest.skip("node skipped")
    wpg = _wpg_js()
    refresh = wpg[wpg.index("function refreshNumbers(el, st)"):]
    refresh = refresh[:refresh.index("// ── Refresh-swap transplant")]
    harness = r"""
var _fetchCache = {};
var H = 400;
var _body = null;
function compKey(el) { return 'k'; }
function fetchGraph(el) { return Promise.resolve(_body); }
function xPix(x, units) { return x * 100; }
function yPix(prob, h) { return (1 - prob) * 100; }
var calls = { render: 0, legend: [] };
function renderChart(el, st) { calls.render += 1; calls.renderData = st.data; }
function updateLegend(el, st, point) { calls.legend.push(point); }
function requestAnimationFrame(fn) { return 0; }
""" + refresh + r"""
function mkEl(st) {
  return { _wpg: st, classList: { contains: function (c) { return c === 'is-open'; },
    add: function () {}, remove: function () {} } };
}
var painted = { axis_units: 6, points: [
  { x: 0, ts: null, left_prob: 0.5 }, { x: 3.0, ts: 100, left_prob: 0.60 } ] };
var st = { data: painted, units: 6, dispUnits: 6, H: 400, pix: null };
var el = mkEl(st); st.el = el;
// Case 1: fetched series ends somewhere new -> redraw from THAT body.
_body = { available: true, axis_units: 6, points: [
  { x: 0, ts: null, left_prob: 0.5 }, { x: 3.5, ts: 200, left_prob: 0.70 } ] };
refreshNumbers(el, st);
Promise.resolve().then(function () {
  if (calls.render !== 1) process.exit(2);
  if (calls.renderData !== _body) process.exit(3);
  if (st.data !== _body) process.exit(4);
  // No separate legend write from a different state in the redraw path.
  if (calls.legend.length !== 0) process.exit(5);
  // Case 2: fetched series ends exactly where the painted one does
  // -> numbers-only: no redraw, corners take the fetched last point.
  var same = { available: true, axis_units: 6, points: [
    { x: 0, ts: null, left_prob: 0.5 }, { x: 3.5, ts: 200, left_prob: 0.70 } ] };
  _body = same;
  refreshNumbers(el, st);
  return Promise.resolve();
}).then(function () {
  if (calls.render !== 1) process.exit(6);
  if (calls.legend.length !== 1) process.exit(7);
  if (calls.legend[0] !== _body.points[_body.points.length - 1]) process.exit(8);
  process.exit(0);
}).catch(function (e) { console.error(e); process.exit(9); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=25)
    assert res.returncode == 0, res.stderr or res.stdout
