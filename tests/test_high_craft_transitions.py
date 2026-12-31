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


def test_collapsed_search_input_is_truly_zero_width(css):
    # Regression (2026-12-30): the collapsed input must take no space
    # next to the in-flow icon. The site-wide input[type="text"] base
    # rule (specificity 0,1,1) outranks a lone .nav-search-input class
    # (0,1,0), so the rule is scoped under the wrapper (0,2,0) and
    # resets padding as well as border: with the global 10px side
    # padding + 1px border surviving, width: 0 still rendered 22px
    # wide and pinned the icon to the left edge of the 36px box.
    import re

    rule = re.search(r"\.nav-search-wrapper \.nav-search-input\s*\{([^}]*)\}", css)
    assert rule, "wrapper-scoped .nav-search-input rule missing"
    body = rule.group(1)
    assert "width: 0;" in body
    assert "padding: 0;" in body
    assert "border: none;" in body
    # The coarse-pointer 16px anti-zoom override is scoped the same
    # way, so it still wins over the base rule on touch devices.
    assert ".nav-search-wrapper .nav-search-input,\n    .pm-wl-note-input," in css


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


# ── Follow-up batch (stacked on the six above) ───────────────────────────

@pytest.fixture(scope="module")
def drcss():
    return _read("static", "draft_room.css")


@pytest.fixture(scope="module")
def rkjs():
    return _read("static", "rankings.js")


@pytest.fixture(scope="module")
def prjs():
    return _read("static", "prospects.js")


def test_edge_glow_playoff_impact_sim(css, appjs):
    # The loading markup carries the state; the section glows via :has for
    # exactly the markup's life, so every settle path stops it.
    assert "pi-message pi-sim-loading" in appjs
    assert "#playoffImpactSection:has(.pi-sim-loading)::before" in css
    assert "#playoffImpactSection:has(.pi-sim-loading)" in css


def test_edge_glow_strategy_sim(appjs):
    # One helper toggles the deals panel; it is switched on at load start
    # and off on the cache hit, the slate failure paths, and finalize.
    assert "function _strategyGlow(on)" in appjs
    assert '_strategyGlow(true);' in appjs
    assert appjs.count("_strategyGlow(false)") >= 4
    fin = appjs.index("function _strategySimFinalize(job)")
    assert "_strategyGlow(false);" in appjs[fin:fin + 400]
    # The in-place _keepPaint guard is untouched.
    assert "const _keepPaint = _strategyShownKey === _sCacheKey" in appjs


def test_edge_glow_draft_room_first_load(drcss):
    # Mirrored template (the draft room does not load dashboard.css): the
    # pool panel glows only while the loading note showMain() paints is in
    # the list; in-draft refreshes never paint that note.
    assert ".dr-pool-panel:has(.dr-loading-msg)::before" in drcss
    assert "@keyframes drGlowSpin" in drcss
    assert ".dr-pool-panel:has(.dr-loading-msg)::before { animation: none !important; display: none; }" in drcss


def test_edge_glow_rankings_cold_load(css, rkjs):
    assert "#prLoading.br-edge-glow" in css
    assert "loading.classList.add('br-edge-glow')" in rkjs
    # Success hide and error swap both remove it.
    assert rkjs.count("classList.remove('br-edge-glow')") >= 3


def test_edge_glow_trade_intel_and_targets(appjs):
    # Trade Intel: first-load only, spent by the first real render.
    assert "_tradeIntelGlowSpent" in appjs
    assert 'intelPanel.classList.add("br-edge-glow")' in appjs
    assert 'intelPanel.classList.remove("br-edge-glow")' in appjs
    # Targets: glow for exactly the loader's life, removed in its finally.
    assert '_tgtGlowPanel.classList.add("br-edge-glow")' in appjs
    assert '_tgtGlowPanel.classList.remove("br-edge-glow")' in appjs


def test_star_morph_shared_treatment(css, appjs, prjs):
    assert "@keyframes brStarMorph" in css
    assert ".wl-star-glyph.br-star-morph" in css
    assert "window.brStarMorph = function" in appjs
    # The modal button morphs the existing glyph instead of rebuilding it.
    assert "glyph.textContent !== ch" in appjs
    assert "window.brStarMorph(glyph)" in appjs
    # Rookie-card sync in both bundles morphs only on a real flip.
    assert "was !== on" in appjs and "was !== on" in prjs
    assert "br-star-morph" in prjs


def test_save_button_check_morph(css, appjs):
    assert ".th-save-btn .th-save-check path" in css
    assert "@keyframes brSaveCheckDraw" in css
    assert "_hubSaveCheckSVG" in appjs
    assert "th-save-icon" in appjs
    # Reduced motion: the check renders drawn, no animation.
    assert ".th-save-btn .th-save-check path { animation: none !important; stroke-dashoffset: 0; }" in css


def test_trade_totals_odometer(appjs):
    assert "window.brOdometer(sideATotalEl" in appjs
    assert "window.brOdometer(sideBTotalEl" in appjs
    assert "window.brOdometer(tradeDiffEl" in appjs
    # Mid-roll previous values come from the in-flight target, not strips.
    assert "var _odoPrev = function" in appjs
    assert "el.getAttribute('data-br-odo-to')" in appjs
    # The direction flash is kept.
    assert "window.brFlash(sideATotalEl" in appjs


# ── Odometer rapid-interruption behaviour (Node harness) ─────────────────

_NODE_HARNESS_RAPID = r"""
const fs = require('fs');
const iifeSrc = fs.readFileSync(process.argv[2], 'utf8');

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

const window = { matchMedia: () => ({ matches: false }) };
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
// First roll starts; a rapid second edit supersedes it mid-roll, reading
// its previous value from data-br-odo-to exactly like the trade totals do.
window.brOdometer(el, { from: 108.2, to: 114.6, dp: 1, dur: 600 });
out.midAttr = el.getAttribute('data-br-odo-to');
const prev = parseFloat(el.getAttribute('data-br-odo-to'));
window.brOdometer(el, { from: prev, to: 121.0, dp: 1, dur: 600 });
out.secondAttr = el.getAttribute('data-br-odo-to');
setTimeout(() => {
  out.finalText = el.textContent;
  out.finalAttr = el.getAttribute('data-br-odo-to');
  out.finalChildren = el.children.length;
  console.log(JSON.stringify(out));
}, 1000);
"""


def _run_rapid_harness():
    lines = _read("static", "app.js").splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if _MOTION_START in l)
    end = next(i for i in range(start + 1, len(lines)) if lines[i].rstrip() == "})();")
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "iife.js")
        harness = os.path.join(td, "harness2.js")
        with open(src, "w", encoding="utf-8") as f:
            f.write("".join(lines[start : end + 1]))
        with open(harness, "w", encoding="utf-8") as f:
            f.write(_NODE_HARNESS_RAPID)
        proc = subprocess.run(
            ["node", harness, src],
            capture_output=True, text=True, timeout=30,
        )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_odometer_rapid_edits_land_on_final_value():
    out = _run_rapid_harness()
    assert out["midAttr"] == "114.6"
    assert out["secondAttr"] == "121"
    assert out["finalText"] == "121.0"
    assert out["finalAttr"] is None
    assert out["finalChildren"] == 0
