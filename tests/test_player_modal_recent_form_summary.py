"""Player modal Overview: Recent Form header stats cluster.

- The card header keeps "Recent form" on the left and replaces the old
  right-side caption with one stats cluster: L<n> AVG, HIGH and LOW,
  computed by _pmRecentSummary from exactly the games the bars render.
- The whole cluster is one hover / tap / focus target carrying the
  shared tooltip positioner's summary card payload: title, Total,
  Median, a separator, then High and Low with week and opponent.
- Fewer than 5 games relabel honestly (L3 AVG, LAST 3 GAMES), and no
  new string anywhere in the feature contains an em dash.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
CHANGELOG_PY = (ROOT / "dashboard_services" / "changelog.py").read_text(encoding="utf-8")

EM_DASH = "—"


def _loader_body() -> str:
    start = JS.index("function _pmLoadRecentForm")
    end = JS.index("function pmInjectContextActions")
    return JS[start:end]


def _helpers_src() -> str:
    start = JS.index("function _pmRecentGameTip")
    end = JS.index("function _pmLoadRecentForm")
    return JS[start:end]


def _positioner_src() -> str:
    start = APP_JS.index("// [tooltip-positioner:start]")
    end = APP_JS.index("// [tooltip-positioner:end]")
    return APP_JS[start:end]


# ── Header markup ────────────────────────────────────────────────────────────

def test_header_caption_replaced_by_stats_cluster():
    body = _loader_body()
    assert "Fantasy points" not in body
    assert "pm-recent-cap" not in body
    assert '<span class="pm-section-label">Recent form</span>' in body
    # One cluster target with the shared tooltip contract.
    assert 'class="pm-recent-stats" tabindex="0" data-tooltip="' in body
    assert 'data-tooltip-card="' in body
    assert "aria-label=\"' + _sumTip + '\"" in body
    # Cluster is built from the same `shown` slice the bars render.
    assert body.index("const shown = real.slice(-5);") < body.index("const _summary = _pmRecentSummary(shown);")
    assert body.index("const shown = real.slice(-5);") < body.index("const cols = shown.map")
    assert body.index("const _summary = _pmRecentSummary(shown);") < body.index("+ _statsHtml + '</div>'")
    # Stats render: adaptive L<n> label, high carries the best class.
    assert "<span>L' + _summary.count + ' avg</span><b>' + _summary.avg.toFixed(1)" in body
    assert "pm-recent-stat-best" in body
    assert "_summary.high.pts.toFixed(1)" in body
    assert "_summary.low.pts.toFixed(1)" in body
    # Bars keep their own per-game tooltip attributes, unchanged.
    assert 'class="pm-recent-col" tabindex="0" data-tooltip="' in body
    assert "_pmRecentGameCard(g, _opp, _recentAvg)" in body


def test_no_em_dash_in_new_strings():
    assert EM_DASH not in _helpers_src()
    body = _loader_body()
    cluster = body[body.index("const _summary = _pmRecentSummary(shown);"):]
    assert EM_DASH not in cluster
    start = CSS.index(".pm-recent-stats")
    assert EM_DASH not in CSS[start:CSS.index(".pm-recent-bars", start)]
    start = CSS.index(".br-tip--summary")
    assert EM_DASH not in CSS[start:CSS.index(".br-tip-card-sep", start) + 200]
    entry = CHANGELOG_PY.index("Recent Form in player modals now puts")
    assert EM_DASH not in CHANGELOG_PY[CHANGELOG_PY.rindex("{", 0, entry):CHANGELOG_PY.index("}", entry)]


def test_cluster_and_panel_css():
    start = CSS.index(".pm-recent-stats")
    block = CSS[start:CSS.index(".pm-recent-bars", start)]
    assert "cursor: help" in block
    assert "border-bottom: 1px dotted" in block
    assert "font-size: 10px" in block  # desktop label
    assert "font-size: 14px" in block  # desktop value
    assert "@media (max-width: 768px)" in block
    assert "font-size: 9px" in block   # phone label
    assert "font-size: 12px" in block  # phone value
    start = CSS.index(".br-tip--summary")
    panel = CSS[start:CSS.index("html.br-tips-js", start)]
    assert "width: 244px" in panel
    assert "background: #122d4b" in panel
    assert ".br-tip-card-sep" in panel
    assert "999px" not in block and "999px" not in panel


def test_changelog_entry_prepended_without_em_dash():
    from tests.pin_helpers import changelog_entry

    entry = changelog_entry("Recent Form in player modals now puts the last 5 average")
    assert EM_DASH not in entry["text"]
    assert "high and low" in entry["text"]


# ── Summary computation, executed in Node ────────────────────────────────────

pytestmark_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not available")

MOCK_GAMES = [
    {"week": 8, "fantasy_pts": 12.7, "opponent": "@SEA"},
    {"week": 9, "fantasy_pts": 16.0, "opponent": "TB"},
    {"week": 11, "fantasy_pts": 8.5, "opponent": "NO"},
    {"week": 12, "fantasy_pts": 26.7, "opponent": "@DET"},
    {"week": 13, "fantasy_pts": 29.9, "opponent": "JAX"},
]


def _run_summary(games):
    driver = (
        _helpers_src()
        + "\nconst games = " + json.dumps(games) + ";\n"
        + "const s = _pmRecentSummary(games);\n"
        + "process.stdout.write(JSON.stringify({summary: s, tip: _pmRecentSummaryTip(s), card: _pmRecentSummaryCard(s)}));\n"
    )
    res = subprocess.run(["node", "-e", driver], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


@pytestmark_node
def test_summary_matches_the_approved_mock_numbers():
    out = _run_summary(MOCK_GAMES)
    s = out["summary"]
    assert s["count"] == 5
    assert s["avg"] == pytest.approx(18.76)
    assert s["total"] == pytest.approx(93.8)
    assert s["median"] == pytest.approx(16.0)
    assert s["high"] == {"pts": 29.9, "week": 13, "opp": "vs JAX"}
    assert s["low"] == {"pts": 8.5, "week": 11, "opp": "vs NO"}
    assert out["tip"] == (
        "Last 5 games: Total 93.8 pts, Median 16.0 pts, "
        "High, W13 vs JAX: 29.9 pts, Low, W11 vs NO: 8.5 pts"
    )
    assert out["card"] == {
        "header": "LAST 5 GAMES",
        "summary": True,
        "rows": [
            ["Total", "93.8 pts"],
            ["Median", "16.0 pts"],
            ["__sep__"],
            ["High, W13 vs JAX", "29.9 pts"],
            ["Low, W11 vs NO", "8.5 pts"],
        ],
    }
    assert EM_DASH not in out["tip"]
    assert EM_DASH not in json.dumps(out["card"])


@pytestmark_node
def test_summary_adapts_to_fewer_games_and_even_median():
    out = _run_summary(MOCK_GAMES[:3])
    assert out["summary"]["count"] == 3
    assert out["card"]["header"] == "LAST 3 GAMES"
    assert out["tip"].startswith("Last 3 games: Total 37.2 pts, Median 12.7 pts")
    out4 = _run_summary(MOCK_GAMES[:4])
    # Sorted 8.5, 12.7, 16.0, 26.7: median is the middle pair's mean.
    assert out4["summary"]["median"] == pytest.approx(14.35)
    assert _run_summary([])["summary"] is None


@pytestmark_node
def test_positioner_renders_summary_card_with_separator():
    card = _run_summary(MOCK_GAMES)["card"]
    driver = r"""
class El {
  constructor(tag) {
    this.tagName = String(tag || 'div').toUpperCase();
    this.children = [];
    this.style = {};
    this.attrs = {};
    this.className = '';
    this._text = '';
    this.isConnected = true;
    this.offsetWidth = 244;
    this.offsetHeight = 170;
    this.classList = {
      contains: (name) => this.className.split(/\s+/).includes(name),
      add: (name) => { if (!this.classList.contains(name)) this.className = (this.className + ' ' + name).trim(); }
    };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
  appendChild(child) { this.children.push(child); return child; }
  set textContent(v) { this._text = String(v == null ? '' : v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
  closest(sel) { return sel.indexOf('[data-tooltip]') >= 0 && this.getAttribute('data-tooltip') ? this : null; }
  getBoundingClientRect() { return {left: 100, right: 340, top: 320, bottom: 348, width: 240, height: 28}; }
}
const handlers = {};
global.window = global;
global.innerWidth = 400;
global.innerHeight = 800;
global.__coarse = false;
global.matchMedia = (q) => ({matches: q === '(pointer: coarse)' ? global.__coarse : false});
global.requestAnimationFrame = (fn) => { fn(); return 1; };
global.addEventListener = () => {};
global.getComputedStyle = () => ({position: 'static'});
global.document = {
  body: new El('body'),
  documentElement: new El('html'),
  createElement: (tag) => new El(tag),
  querySelector: () => null,
  addEventListener: (type, fn) => { handlers[type] = fn; }
};
""" + _positioner_src() + r"""
const anchor = new El('div');
anchor.setAttribute('data-tooltip', 'Last 5 games: Total 93.8 pts');
anchor.setAttribute('data-tooltip-card', CARD_JSON);
handlers.focusin({target: anchor});
const tip = global.document.body.children[0];
if (!tip || tip.className !== 'br-tip br-tip--card br-tip--summary') throw new Error('summary class not applied: ' + (tip && tip.className));
if (tip.style.display !== 'block') throw new Error('summary not shown');
for (const needle of ['LAST 5 GAMES', 'Total', '93.8 pts', 'Median', '16.0 pts', 'High, W13 vs JAX', '29.9 pts', 'Low, W11 vs NO', '8.5 pts']) {
  if (!tip.textContent.includes(needle)) throw new Error('missing summary text: ' + needle + ' in ' + tip.textContent);
}
const rows = tip.children[1];
if (!rows || !rows.children.some(c => c.className === 'br-tip-card-sep')) throw new Error('separator row not rendered');
handlers.focusout({target: anchor, relatedTarget: null});
if (tip.style.display !== 'none') throw new Error('summary not hidden on focusout');
global.__coarse = true;
handlers.click({target: anchor});
if (tip.style.display !== 'block') throw new Error('tap did not show summary');
handlers.click({target: anchor});
if (tip.style.display !== 'none') throw new Error('second tap did not hide summary');
process.stdout.write(JSON.stringify({ok: true}));
"""
    driver = driver.replace("CARD_JSON", json.dumps(json.dumps(card)))
    res = subprocess.run(["node", "-e", driver], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["ok"] is True
