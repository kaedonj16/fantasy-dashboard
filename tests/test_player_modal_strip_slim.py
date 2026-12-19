"""Player modal Start/Sit strip: two quiet rows (cleanup, 2026-12-19).

The old strip was one wrapping sentence of the reason's facts divided by
hairlines; it read clunky and tall. The approved cleanup replaces it with
two rows of plain text on the modal surface: row 1 is the verdict word in
its tone color + the slot as plain text, with the Compare deep-link at
the right in sky; row 2 is short fragments (Score / Proj / matchup rank)
built from the endpoint's structured fields. The reason's lineup-context
sentences (top score in lineup, bench gap) are not rendered at all. No
fill, no border box, no pills, no grade chip -- a single bottom hairline
separates the strip from the scoring toggles.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


def _strip_fn() -> str:
    start = JS.index("function _pmLoadStartSitStrip(")
    end = JS.index("\nfunction _pmLoadInLeague", start)
    return JS[start:end]


def _css_rule(selector: str) -> str:
    start = CSS.index(selector + " {")
    return CSS[start:CSS.index("}", start)]


# ---------------------------------------------------------------------------
# Static structure
# ---------------------------------------------------------------------------

def test_strip_builder_has_no_pills_or_grade():
    fn = _strip_fn()
    # The grade chip is gone from the strip entirely.
    assert "pm-ss-grade" not in fn
    assert "d.grade" not in fn
    # Two rows: verdict row + fragments row, from structured fields.
    assert "pm-ss-row1" in fn
    assert "pm-ss-frags" in fn
    assert "d.score != null" in fn and "d.proj != null" in fn
    assert "d.def_rank && d.opp" in fn
    # The old hairline-segment rendering is gone from the primary path.
    assert "pm-ss-sep" not in fn
    # Verdict + plain-text slot + the Compare deep-link survive.
    assert "pm-ss-verdict" in fn
    assert "pm-ss-slot" in fn
    assert "Compare in Start/Sit ›" in fn


def test_strip_css_is_a_line_not_a_box():
    rule = _css_rule(".pm-ss-strip")
    # No fill, no radius, no border box -- a single bottom hairline only.
    assert "background" not in rule
    assert "border-radius" not in rule
    assert "border-bottom: 1px solid var(--border)" in rule
    # The slot is plain text now: no pill padding/border of its own.
    slot = _css_rule(".pm-ss-slot")
    assert "padding" not in slot and "border" not in slot
    # Dead pill/divider styles are gone; the two-row styles exist.
    assert ".pm-ss-grade" not in CSS
    assert ".pm-ss-sep {" not in CSS
    assert ".pm-ss-row1 {" in CSS
    assert ".pm-ss-frags {" in CSS
    # The link is sky and semibold.
    assert ".pm-ss-link { margin-left: auto; color: var(--info);" in CSS
    # Verdict tone colors are unchanged.
    assert ".pm-ss-start .pm-ss-verdict { color: var(--win); }" in CSS
    assert ".pm-ss-bench .pm-ss-verdict" in CSS


# ---------------------------------------------------------------------------
# Behavioral (node): the real loader against stub payloads
# ---------------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1", reason="node skipped")
def test_strip_renders_two_rows_node():
    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    harness = (
        "var el = { className: '', innerHTML: '', hidden: true };\n"
        "var document = { getElementById: function () { return el; },\n"
        "  body: { contains: function () { return true; } } };\n"
        "var CURRENT = null;\n"
        "function _pmTakeEarlyJson(url) { return Promise.resolve(CURRENT); }\n"
        + _strip_fn() + "\n"
        "var cases = [\n"
        "  { name: 'start', payload: { state: 'ok', tone: 'start', verdict: 'Start',\n"
        "      slot: 'WR1', compare: true, score: 22.96, proj: 17.7,\n"
        "      opp: 'WAS', def_rank: 9, pos: 'WR',\n"
        "      reason: 'Projects 17.7 · top WR score in your lineup · bench WR projects 10.4 lower · WAS allows the 9th most points to WRs' } },\n"
        "  { name: 'would-start', payload: { state: 'ok', tone: 'start', verdict: 'Would start for you',\n"
        "      slot: 'WR2', compare: true, proj: 18.1, opp: 'KC', def_rank: 3, pos: 'WR',\n"
        "      reason: \"Projects 18.1 vs your WR2's 11.4 · KC allows the 3rd most points to WRs\" } },\n"
        "  { name: 'bench', payload: { state: 'ok', tone: 'bench', verdict: 'Bench',\n"
        "      slot: 'WR3', compare: true, reason: 'Projects 12.3 · your starters project more' } },\n"
        "  { name: 'unavailable', payload: { state: 'unavailable', text: 'On bye in Week 9', compare: true } }\n"
        "];\n"
        "var results = {};\n"
        "function run(i) {\n"
        "  if (i >= cases.length) { finish(); return; }\n"
        "  CURRENT = cases[i].payload;\n"
        "  el.className = ''; el.innerHTML = ''; el.hidden = true;\n"
        "  _pmLoadStartSitStrip('4242', { position: 'WR' }, 'lg9', 'sleeper', '2026');\n"
        "  setTimeout(function () {\n"
        "    results[cases[i].name] = { cls: el.className, html: el.innerHTML, hidden: el.hidden };\n"
        "    run(i + 1);\n"
        "  }, 30);\n"
        "}\n"
        "function finish() {\n"
        "  var fails = [];\n"
        "  function chk(c, m) { if (!c) fails.push(m); }\n"
        "  var s = results['start'];\n"
        "  chk(s && s.hidden === false, 'start: strip shows');\n"
        "  chk(s.cls === 'pm-ss-strip pm-ss-start', 'start: tone class');\n"
        "  chk(s.html.indexOf('pm-ss-row1') >= 0, 'start: verdict row');\n"
        "  chk(s.html.indexOf('>Start<') >= 0, 'start: verdict');\n"
        "  chk(s.html.indexOf('>WR1<') >= 0, 'start: slot');\n"
        "  chk(s.html.indexOf('Score 22.96') >= 0, 'start: score fragment');\n"
        "  chk(s.html.indexOf('Proj 17.7') >= 0, 'start: proj fragment');\n"
        "  chk(s.html.indexOf('WAS #9 vs WRs') >= 0, 'start: matchup fragment');\n"
        "  chk(s.html.indexOf('top WR score in your lineup') < 0, 'start: lineup-context fact dropped');\n"
        "  chk(s.html.indexOf('bench WR projects') < 0, 'start: bench-gap fact dropped');\n"
        "  chk(s.html.indexOf('pm-ss-sep') < 0, 'start: no hairline separators');\n"
        "  chk(s.html.indexOf('Compare in Start/Sit ›') >= 0, 'start: compare link');\n"
        "  chk(s.html.indexOf('tab=startsit&guest=4242') >= 0, 'start: deep link');\n"
        "  chk(s.html.indexOf('pm-ss-grade') < 0, 'start: no grade pill');\n"
        "  var w = results['would-start'];\n"
        "  chk(w.html.indexOf('Would start for you') >= 0, 'guest: verdict');\n"
        "  chk(w.html.indexOf('Proj 18.1') >= 0, 'guest: proj fragment');\n"
        "  chk(w.html.indexOf('KC #3 vs WRs') >= 0, 'guest: matchup fragment');\n"
        "  var b = results['bench'];\n"
        "  chk(b.cls === 'pm-ss-strip pm-ss-bench', 'bench: tone class');\n"
        "  chk(b.html.indexOf('>Bench<') >= 0 && b.html.indexOf('>WR3<') >= 0, 'bench: verdict + slot');\n"
        "  chk(b.html.indexOf('Projects <b>12.3</b>') >= 0, 'bench: fragment-less payload falls back to reason');\n"
        "  var u = results['unavailable'];\n"
        "  chk(u.cls === 'pm-ss-strip pm-ss-na', 'unavailable: class');\n"
        "  chk(u.html.indexOf('On bye in Week 9') >= 0, 'unavailable: text kept');\n"
        "  chk(u.html.indexOf('Compare in Start/Sit') >= 0, 'unavailable: link kept');\n"
        "  if (fails.length) { console.error(fails.join('; ')); process.exit(3); }\n"
        "  process.exit(0);\n"
        "}\n"
        "run(0);\n"
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "strip_two_row_check.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, (res.stderr or res.stdout)
