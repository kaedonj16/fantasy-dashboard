"""High Craft Transitions: the six approved micro-transitions, one shared
template each (ring-to-check, odometer, icon morph, knob squash,
icon-to-search glide, edge glow).

Static contract tests pin the shared CSS/JS templates and their wiring
into the real surfaces; a Node harness drives window.brOdometer with a
small DOM shim to prove digits roll in place and the plain value is
restored when the roll lands.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

import pytest

pytest.importorskip("flask")

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _read(*parts):
    with open(os.path.join(_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def css():
    return _read("static", "dashboard.css")


@pytest.fixture(scope="module")
def appjs():
    return _read("static", "app.js")


@pytest.fixture(scope="module")
def rzjs():
    return _read("static", "scorezone.js")


# ── 1. Ring to checkbox ──────────────────────────────────────────────────

def test_ring_check_shared_template(css, appjs):
    assert ".br-ring-check .br-rc-prog" in css
    assert ".br-ring-check.is-running .br-rc-prog" in css
    assert ".br-ring-check.is-done .br-rc-check" in css
    assert "@keyframes brRcFill" in css and "@keyframes brRcDraw" in css
    assert "window.brRingCheckSVG = function" in appjs


def test_ring_check_wired_into_autopilot(appjs):
    ap = _read("dashboard_services", "pages", "autopilot_page.py")
    # Ring sweeps in the outcome slot while a move executes, resolves on
    # completion, and the run-all summary head carries the done ring.
    assert "_RING_RUNNING_SVG" in ap and "_RING_DONE_SVG" in ap
    assert "__AP_RING_RUN__" in ap and "__AP_RING_DONE__" in ap
    assert "br-ring-check is-running" in ap and "br-ring-check is-done" in ap
    assert "window.brRingCheckSVG('done')" in _read("app.py")
    # The generic completion surface: success toasts carry the done ring.
    assert "type === 'success' && window.brRingCheckSVG" in appjs


# ── 2. Odometer ──────────────────────────────────────────────────────────

def test_odometer_shared_helper_and_surfaces(appjs, rzjs):
    assert "window.brOdometer = function" in appjs
    # Matchup refresh scores roll instead of counting.
    assert "window.brOdometer(numNode(liveScores[m])" in appjs
    # Win % on that surface is the bar tween only (no standalone rolling
    # Win % number exists there); the tween is untouched.
    assert "brOdometer(pcts" not in appjs
    # ScoreZone NFL scores and hero fantasy scores roll in place.
    assert "window.brOdometer(el, { from: from, to: to, dp: 0, dur: 450 })" in rzjs
    assert "data-score-rid" in rzjs and "heroScores" in rzjs
    # Mid-roll readers get the final value, not the column strip.
    assert "data-br-odo-to" in appjs


# ── 3. Icon swap morphs ──────────────────────────────────────────────────

def test_hamburger_morphs_instead_of_swapping(css, appjs):
    assert '#navToggle[aria-expanded="true"] .nav-svg-icon path:nth-child(1)' in css
    assert "transform-box: view-box" in css
    # The old innerHTML icon swap is gone from the nav toggle wiring.
    assert "xmark-solid.png" not in appjs
    assert "bars-solid.png" not in appjs


# ── 4. Squash and stretch toggles ────────────────────────────────────────

def test_squash_template(css, appjs):
    assert "@keyframes brKnobSquash" in css
    assert "50% { scale: 1.22 1; }" in css
    # One shared treatment across the real knob families.
    assert ".st-detail-switch.br-squashing::after" in css
    assert ".rz-dir-switch.br-squashing .rz-dir-knob" in css
    assert ".otc-pill-switch.br-squashing .otc-pill-track::before" in css
    assert ".br-squashing .np-thumb" in css
    # One delegated listener drives it.
    assert "br-squashing" in appjs and "addEventListener('change'" in appjs
    # Knob slides unified at 220ms.
    assert "transition: transform 0.22s var(--ease-out);" in css
    assert "transition:left .22s cubic-bezier(.2,.8,.3,1)" in appjs


# ── 5. Icon to search ────────────────────────────────────────────────────

def test_search_icon_glides_and_bar_is_anchored(css, appjs):
    # Icon is in flow with collapsing auto margins (glide), not the old
    # absolutely-centred snap.
    assert "margin-left: auto;" in css
    assert ".nav-search-wrapper:focus-within .nav-search-icon" in css
    assert "transition: margin 0.22s var(--ease-glide);" in css
    # Fixed slot + right-anchored absolute bar: neighbours never shift.
    assert "width: 36px;\n    height: 36px;\n    flex: 0 0 auto;" in css
    # Suggestion groups stagger in; typed results do not.
    assert ".nav-search-dropdown.br-sugg-in > *" in css
    assert "dropdown.classList.add('br-sugg-in')" in appjs
    assert "dropdown.classList.remove('br-sugg-in')" in appjs


# ── 6. Edge glow ─────────────────────────────────────────────────────────

def test_edge_glow_only_on_real_work(css, appjs):
    assert "@property --br-glow-a" in css
    assert ".br-edge-glow::before" in css
    assert "@keyframes brGlowSpin" in css
    # Front Office scan state glows via the loading markup itself, and the
    # deep-dive build toggles the class for exactly the build's duration.
    assert ".pf-moves-card:has(.pf-moves-loading)::before" in css
    assert "pfCard.classList.add('br-edge-glow')" in appjs
    assert "pfCard.classList.remove('br-edge-glow')" in appjs
    # GM memo / Front Office Report generate: glow on the card while its
    # real loading state is visible, removed in the finally that hides it.
    assert "gmCard.classList.add('br-edge-glow')" in appjs
    assert "gmCard.classList.remove('br-edge-glow')" in appjs
    assert "loadingState.closest('.cc-fo-card')" in appjs


def test_all_effects_respect_reduced_motion(css):
    assert ".br-ring-check.is-done .br-rc-prog { stroke-dashoffset: 0; }" in css
    assert ".br-odo-strip { transition: none !important; }" in css
    assert "#navToggle .nav-svg-icon path { transition: none; }" in css
    assert ".nav-search-dropdown.br-sugg-in > * { animation: none !important; }" in css


def test_no_banned_pill_radius_in_new_css(css):
    # The shared transition block must not introduce the banned radius.
    start = css.index("High Craft Transitions")
    end = css.index("@media (prefers-reduced-motion: reduce)", start)
    assert "999px" not in css[start:end]


# ── Odometer behaviour (Node harness) ────────────────────────────────────

_MOTION_START = "// ── Motion layer ──"

_NODE_HARNESS = r"""
const fs = require('fs');
const iifeSrc = fs.readFileSync(process.argv[2], 'utf8');
const scenario = JSON.parse(process.argv[3]);

class El {
  constructor(tag) {
    this.tagName = tag; this.children = []; this.style = {};
    this._attrs = {}; this._text = ''; this.className = '';
    this.offsetWidth = 100;
  }
  setAttribute(n, v) { this._attrs[n] = String(v); }
  getAttribute(n) { return n in this._attrs ? this._attrs[n] : null; }
  removeAttribute(n) { delete this._attrs[n]; }
  appendChild(c) { this.children.push(c); return c; }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() {
    return this._text + this.children.map(c => c.textContent).join('');
  }
  querySelector() { return null; }
  querySelectorAll() { return []; }
}

const window = { matchMedia: () => ({ matches: !!scenario.reduce }) };
global.window = window;
global.performance = { now: () => 0 };
global.requestAnimationFrame = (cb) => { cb(0); return 1; };
global.document = {
  readyState: 'complete',
  addEventListener() {},
  querySelector() { return null; },
  querySelectorAll() { return []; },
  getElementById() { return null; },
  createElement(tag) { return new El(tag); },
};
global.sessionStorage = { getItem: () => null, setItem() {} };

eval(iifeSrc);

const out = {};
const el = new El('span');
el.textContent = '108.2';
window.brOdometer(el, { from: 108.2, to: 114.6, dp: 1, dur: 60 });
out.midAttr = el.getAttribute('data-br-odo-to');
out.midHasOdo = el.children.length === 1 && el.children[0].className === 'br-odo';
out.ringDone = window.brRingCheckSVG('done').includes('is-done');
out.ringRun = window.brRingCheckSVG('running').includes('is-running');
setTimeout(() => {
  out.finalText = el.textContent;
  out.finalAttr = el.getAttribute('data-br-odo-to');
  console.log(JSON.stringify(out));
}, 300);
"""


def _run_harness(scenario):
    lines = _read("static", "app.js").splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if _MOTION_START in l)
    end = next(i for i in range(start + 1, len(lines)) if lines[i].rstrip() == "})();")
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "iife.js")
        harness = os.path.join(td, "harness.js")
        with open(src, "w", encoding="utf-8") as f:
            f.write("".join(lines[start : end + 1]))
        with open(harness, "w", encoding="utf-8") as f:
            f.write(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", harness, src, json.dumps(scenario)],
            capture_output=True, text=True, timeout=30,
        )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_odometer_rolls_and_restores_plain_text():
    out = _run_harness({"reduce": False})
    assert out["midAttr"] == "114.6"
    assert out["midHasOdo"] is True
    assert out["finalText"] == "114.6"
    assert out["finalAttr"] is None
    assert out["ringDone"] is True and out["ringRun"] is True


def test_odometer_reduced_motion_just_sets():
    out = _run_harness({"reduce": True})
    assert out["midHasOdo"] is False
    assert out["finalText"] == "114.6"
