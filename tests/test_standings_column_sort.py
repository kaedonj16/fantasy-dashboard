"""Standings page table column sorting (within divisions only).

The sorter (initStandingsSort in static/app.js) already sorted rows within
each division block on load, but its header-click handler read a data-col
attribute that render_standings never emitted, so clicks did nothing, and
its numeric column set stopped at Exp. Seed (col 9), leaving the Detailed
columns (10-19) to sort as raw text. These tests pin: data-col 0..19 on
the thead, data-sort-value keys on the Seed / Team / Trend / Form cells,
the widened JS numeric set + data-sort-value preference, and (under node)
that a PA header click reorders rows only within their division.
"""
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")


@pytest.fixture
def _third_party_stubs(monkeypatch):
    """Scope third-party stubs to this module (see test_standings_status_column)."""
    try:
        import openai  # noqa: F401
        return
    except ImportError:
        pass

    class _SmartStub(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            cls = type(name, (), {})
            setattr(self, name, cls)
            return cls

    def _install(dotted):
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in sys.modules:
                mod = _SmartStub(sub)
                mod.__path__ = []
                monkeypatch.setitem(sys.modules, sub, mod)
                if i > 1:
                    setattr(sys.modules[".".join(parts[:i - 1])],
                            parts[i - 1], mod)

    for _pkg in ("openai", "espn_api", "espn_api.football",
                 "espn_api.football.box_score", "stripe"):
        _install(_pkg)


def _team_stats():
    return pd.DataFrame([
        {"owner": "Alpha", "Rank": 1, "Wins": 2, "Losses": 0, "Ties": 0,
         "PF": 1000.0, "PA": 500.0, "Streak": "W2", "avatar": "",
         "Win%": 1.0, "AVG": 115.0, "STD": 15.0,
         "past_sos": 100.0, "ros_sos": 100.0},
        {"owner": "Bravo", "Rank": 2, "Wins": 1, "Losses": 1, "Ties": 0,
         "PF": 900.0, "PA": 600.0, "Streak": "L1", "avatar": "",
         "Win%": 0.5, "AVG": 120.0, "STD": 0.0,
         "past_sos": 100.0, "ros_sos": 100.0},
        {"owner": "Charlie", "Rank": 3, "Wins": 1, "Losses": 1, "Ties": 0,
         "PF": 800.0, "PA": 650.0, "Streak": "W1", "avatar": "",
         "Win%": 0.5, "AVG": 100.0, "STD": 10.0,
         "past_sos": 100.0, "ros_sos": 100.0},
        {"owner": "Delta", "Rank": 4, "Wins": 0, "Losses": 2, "Ties": 0,
         "PF": 700.0, "PA": 900.0, "Streak": "L2", "avatar": "",
         "Win%": 0.0, "AVG": 75.0, "STD": 5.0,
         "past_sos": 100.0, "ros_sos": 100.0},
    ])


def _detailed_df():
    # Two weeks of head-to-heads. Form (oldest -> newest):
    # Alpha W,W | Bravo W,L | Charlie L,W | Delta L,L.
    # Latest-week points: Alpha 130, Bravo 120, Charlie 110, Delta 80.
    rows = [
        # week, matchup_id, roster_id, owner, points
        (1, 1, 1, "Alpha", 100.0), (1, 1, 3, "Charlie", 90.0),
        (1, 2, 2, "Bravo", 120.0), (1, 2, 4, "Delta", 70.0),
        (2, 1, 1, "Alpha", 130.0), (2, 1, 2, "Bravo", 120.0),
        (2, 2, 3, "Charlie", 110.0), (2, 2, 4, "Delta", 80.0),
    ]
    return pd.DataFrame(rows, columns=["week", "matchup_id", "roster_id",
                                       "owner", "points"])


_O2R = {"Alpha": "1", "Bravo": "2", "Charlie": "3", "Delta": "4"}


def _render(_third_party_stubs, **kw):
    pytest.importorskip("flask")
    import app as appmod
    return appmod.render_standings(
        _team_stats(), length=4, owner_to_rid=_O2R, **kw)


def _row_sort_values(html, owner):
    seg = html.split(f'data-rk-key="{owner}"')[1].split("</tr>")[0]
    return re.findall(r'data-sort-value="([^"]*)"', seg)


def test_thead_carries_data_col_0_to_19_in_order(_third_party_stubs):
    html = _render(_third_party_stubs, detailed_df=_detailed_df())
    thead = html.split("<thead>")[1].split("</thead>")[0]
    cols = re.findall(r'data-col="(\d+)"', thead)
    assert cols == [str(i) for i in range(20)]


def test_seed_and_team_cells_carry_sort_values(_third_party_stubs):
    html = _render(_third_party_stubs, detailed_df=_detailed_df())
    for owner, rank in (("Alpha", "1"), ("Bravo", "2"),
                        ("Charlie", "3"), ("Delta", "4")):
        vals = _row_sort_values(html, owner)
        assert vals[0] == rank
        assert vals[1] == owner


def test_trend_and_form_cells_carry_sort_values(_third_party_stubs):
    html = _render(_third_party_stubs, detailed_df=_detailed_df())
    # Order in the row: seed, team, trend (latest-week points), form
    # (recency-weighted: weights 1..n over oldest -> newest, W=1/T=.5/L=0).
    expected = {
        "Alpha": (130.0, 1.0),      # W,W -> (1 + 2) / 3
        "Bravo": (120.0, 1 / 3),    # W,L -> (1 + 0) / 3
        "Charlie": (110.0, 2 / 3),  # L,W -> (0 + 2) / 3
        "Delta": (80.0, 0.0),       # L,L
    }
    for owner, (trend, form) in expected.items():
        vals = _row_sort_values(html, owner)
        assert len(vals) == 4, (owner, vals)
        assert float(vals[2]) == pytest.approx(trend)
        assert float(vals[3]) == pytest.approx(form, abs=1e-3)


def test_trend_and_form_omit_sort_value_without_data(_third_party_stubs):
    html = _render(_third_party_stubs)  # no detailed_df: no series, no form
    for owner in ("Alpha", "Bravo", "Charlie", "Delta"):
        vals = _row_sort_values(html, owner)
        assert len(vals) == 2, (owner, vals)  # seed + team only
    assert 'class="st-trend-cell" data-sort-value' not in html
    assert "<td data-sort-value" not in html


def _sorter_js():
    start = APP_JS.index("function initStandingsSort(")
    end = APP_JS.index("// Generic table sorter", start)
    return APP_JS[start:end]


def test_js_numeric_cols_cover_detail_columns_and_seed():
    js = _sorter_js()
    m = re.search(r"NUMERIC_COLS = new Set\(\[([^\]]*)\]\)", js)
    assert m, "NUMERIC_COLS set not found in initStandingsSort"
    cols = {int(x) for x in m.group(1).split(",")}
    assert cols == {0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19}


def test_js_getval_prefers_data_sort_value_and_keeps_record_composite():
    js = _sorter_js()
    assert 'getAttribute?.("data-sort-value")' in js
    # The preference must be checked before the textContent fallback.
    assert js.index('getAttribute?.("data-sort-value")') < js.index("textContent")
    # Record composite (overall win value * 1000 + division win%) untouched.
    assert "winVal * 1000 + divPct" in js


def test_js_still_sorts_within_division_blocks():
    js = _sorter_js()
    assert 'tr.classList.contains("st-div-row")' in js
    assert "Sort within each contiguous block of data rows" in js
    # Default load sort stays Record desc, then PF desc.
    assert "sortSpec = [{ col: 3, dir: -1 }, { col: 4, dir: -1 }]" in js


def test_css_sortable_headers_look_clickable():
    assert ('.standings-table[data-page="standings"] thead th[data-col]' in CSS)
    m = re.search(
        r'\.standings-table\[data-page="standings"\] thead th\[data-col\]\s*'
        r"\{([^}]*)\}", CSS)
    assert m and "cursor: pointer" in m.group(1)
    # Arrows come from the pre-existing global rules, not new CSS.
    assert ".sorted-asc::after" in CSS
    assert ".sorted-desc::after" in CSS


def _extract_fn(src, name):
    start = src.index(f"function {name}(")
    depth = 0
    for i in range(src.index("{", start), len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
    raise AssertionError(f"unterminated function {name}")


def test_header_click_sorts_within_divisions_only():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    fns = "\n".join([
        _extract_fn(APP_JS, "bindOnce"),
        _extract_fn(APP_JS, "initStandingsSharesSort"),
        _extract_fn(APP_JS, "initStandingsSort"),
    ])
    driver = fns + r"""
function matches(el, sel) {
  if (sel === "tr") return el.tagName === "TR";
  if (sel === "th") return el.tagName === "TH";
  if (sel === ".standings-shares-table") return el.classList.contains("standings-shares-table");
  if (sel === '[data-page="standings"]') return el.getAttribute("data-page") === "standings";
  if (sel === "#stats") return el.getAttribute("id") === "stats";
  return false;
}
class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    this.children = [];
    this.parent = null;
    this.textContent = "";
    this.isFragment = false;
    this._listeners = {};
    const classes = new Set();
    this.classList = {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      contains: c => classes.has(c),
    };
  }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  hasAttribute(k) { return k in this.attrs; }
  addEventListener(type, handler) { this._listeners[type] = handler; }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  replaceChildren(...cs) {
    this.children = [];
    cs.forEach(c => {
      if (c.isFragment) c.children.slice().forEach(k => this.appendChild(k));
      else this.appendChild(c);
    });
  }
  closest(sel) {
    let n = this;
    while (n) { if (matches(n, sel)) return n; n = n.parent; }
    return null;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const out = [];
    const walk = n => n.children.forEach(c => {
      if (matches(c, sel)) out.push(c);
      walk(c);
    });
    walk(this);
    return out;
  }
}
const document = {
  createDocumentFragment() { const f = new El("#fragment"); f.isFragment = true; return f; },
};
function cell(text, sortVal) {
  const td = new El("td");
  td.textContent = text;
  if (sortVal !== undefined) td.setAttribute("data-sort-value", sortVal);
  return td;
}
function teamRow(name, rank, record, pf, pa) {
  const tr = new El("tr");
  const texts = Array(20).fill("");
  texts[3] = record; texts[4] = String(pf); texts[5] = String(pa);
  texts.forEach((t, i) => {
    const sortVal = i === 0 ? String(rank) : (i === 1 ? name : undefined);
    tr.appendChild(cell(i === 1 ? name : t, sortVal));
  });
  tr.teamName = name;
  return tr;
}
function divRow(label) {
  const tr = new El("tr");
  tr.classList.add("st-div-row");
  const td = new El("td");
  td.setAttribute("colspan", "20");
  td.textContent = label;
  tr.appendChild(td);
  tr.teamName = "DIV:" + label;
  return tr;
}
const root = new El("div");
const tbl = new El("table");
tbl.classList.add("standings-table");
tbl.setAttribute("data-page", "standings");
tbl.setAttribute("id", "stats");
const thead = new El("thead");
const headRow = new El("tr");
const ths = [];
for (let i = 0; i < 20; i++) {
  const th = new El("th");
  th.setAttribute("data-col", String(i));
  headRow.appendChild(th);
  ths.push(th);
}
thead.appendChild(headRow);
thead.rows = [headRow];
const tbody = new El("tbody");
tbody.appendChild(divRow("East"));
tbody.appendChild(teamRow("Alpha", 1, "2-0", 700, 600));
tbody.appendChild(teamRow("Bravo", 2, "1-1", 900, 800));
tbody.appendChild(divRow("West"));
tbody.appendChild(teamRow("Charlie", 3, "2-0", 500, 400));
tbody.appendChild(teamRow("Delta", 4, "0-2", 950, 900));
tbl.appendChild(thead);
tbl.appendChild(tbody);
tbl.tHead = thead;
tbl.tBodies = [tbody];
root.appendChild(tbl);

initStandingsSort(root);
const order = () => tbody.children.map(r => r.teamName);
const initial = order();
// PA (col 5), not PF: PF is pre-seeded in the default sortSpec, so its
// first click flips direction instead of starting a fresh desc sort.
thead._listeners.click({ target: ths[5] });  // PA: numeric, first click desc
const afterPaDesc = order();
const paDesc = ths[5].classList.contains("sorted-desc");
thead._listeners.click({ target: ths[5] });  // PA again: asc
const afterPaAsc = order();
const paAsc = ths[5].classList.contains("sorted-asc");
console.log(JSON.stringify({ initial, afterPaDesc, afterPaAsc, paDesc, paAsc }));
"""
    res = subprocess.run([node, "-e", driver], capture_output=True, text=True,
                         timeout=30)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])

    # Load sort (Record desc, PF desc) is already division-local here.
    assert out["initial"] == ["DIV:East", "Alpha", "Bravo",
                              "DIV:West", "Charlie", "Delta"]
    # PA desc: Bravo passes Alpha inside East, Delta passes Charlie inside
    # West; nobody crosses a division header and headers stay in place.
    assert out["afterPaDesc"] == ["DIV:East", "Bravo", "Alpha",
                                  "DIV:West", "Delta", "Charlie"]
    assert out["paDesc"] is True
    # PA asc reverses within each division only.
    assert out["afterPaAsc"] == ["DIV:East", "Alpha", "Bravo",
                                 "DIV:West", "Charlie", "Delta"]
    assert out["paAsc"] is True
