"""Prospect modal: Roles target map parity + compact metric rows.

The approved design (Kaedon, 2026-12-02): when the profile payload
carries the migration-069 parity ``target_map``, the prospect modal
renders the Roles tab's target map itself (same shell, tile grid
and summary strip); legacy or mixed compositions keep the flat grid.
The Metric Breakdown compacts to one line per metric: no stacked
detail line, no empty bar for percentile-less rows, a share's
fraction as muted same-line text, and the provenance stated once
over the section.  In the flattened phone layout the target map
orders above the Metric Breakdown.
"""

import os
import re
import shutil
import subprocess

import pytest

pytest.importorskip("flask")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(_REPO, rel), encoding="utf-8") as fh:
        return fh.read()


def _region(src, start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


def _function_source(source, name):
    start = source.index("function %s(" % name)
    brace = source.index("{", start)
    depth = 0
    for pos in range(brace, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[start:pos + 1]
    raise AssertionError("unterminated %s" % name)


def _both_regions(start, end):
    """The (app.js, prospects.js) copies of one renderer. The page
    copy used to be embedded in rookies_page.py; it now ships as the
    externalized bundle static/prospects.js (Batch 1 shell diet)."""
    app = _read("static/app.js")
    page = _read("static/prospects.js")
    return (_region(app, start.replace("rk", "rcf"), end.replace("rk", "rcf")),
            _region(page, start, end))


def _normalize_pair(app_src, page_src):
    """Collapse the known copy difference (function prefixes) so
    the two copies must match exactly. The page copy's old doubled
    regex backslashes were an artifact of embedding JS in a Python
    string in rookies_page.py; the externalized prospects.js bundle
    is plain JS and needs no unescaping."""
    a = app_src.replace("rcf", "rk")
    b = page_src
    return a, b


class TestTargetMapParity:
    def _regions(self):
        return _both_regions("function rkRcRenderTargetMap",
                             "function rkRcRenderMetrics")

    def test_parity_branch_renders_the_roles_shell(self):
        for region in self._regions():
            # The parity payload is read and handed to the Roles
            # shell verbatim; the tiles render inside the shell
            # from state, no separate painter runs.
            assert "z.target_map" in region
            assert "_cmpRoleMapHTML(view, false)" in region
            assert "typeof _zmapTargetHTML === 'function'" in region
            # Registered where the shell's mode toggle and zone
            # popover look payloads up.
            assert "window._roleDataByPid" in region
            # The coverage line stays under the map.
            assert "season &middot; from" in region
            assert "rc-zmap-cap" in region

    def test_legacy_grid_remains_the_fallback(self):
        for region in self._regions():
            assert "rc-zmap" in region
            assert "Targets by depth and direction" in region

    def test_both_copies_stay_byte_consistent(self):
        app = _read("static/app.js")
        page = _read("static/prospects.js")
        a, b = _normalize_pair(
            _function_source(app, "rcfRcRenderTargetMap"),
            _function_source(page, "rkRcRenderTargetMap"))
        assert a == b


class TestCompactMetricRows:
    def _row_regions(self):
        return _both_regions("function rkRcMetricRow",
                             "function rkRcConference")

    def test_row_markup_is_one_line(self):
        for region in self._row_regions():
            # The fraction rides the value; no stacked detail line
            # and no empty-bar / dash placeholders survive.
            assert "rc-m-frac" in region
            assert "rc-row-nopct" in region
            assert "rc-d-detail" not in region
            assert "rc-mbar empty" not in region
            assert "rc-mpct none" not in region

    def test_both_row_copies_stay_byte_consistent(self):
        app = _read("static/app.js")
        page = _read("static/prospects.js")
        a, b = _normalize_pair(
            _function_source(app, "rcfRcMetricRow"),
            _function_source(page, "rkRcMetricRow"))
        assert a == b

    def test_provenance_lives_in_the_section_header(self):
        app = _read("static/app.js")
        page = _read("static/prospects.js")
        assert 'id="rcfRcMetricsProv"' in app
        assert 'id="rkRcMetricsProv"' in page
        for region in _both_regions("function rkRcRenderMetrics",
                                    "function rkRcRenderNotes"):
            assert "MetricsProv" in region
            assert "Play-by-play rows from the" in region

    def test_compact_styles_in_dashboard_css(self):
        css = _read("static/dashboard.css")
        assert ".rc-m-frac" in css
        # Dead styles from the stacked layout are gone.
        assert ".rc-d-detail" not in css
        assert ".rc-mbar.empty" not in css
        assert ".rc-mpct.none" not in css


class TestPhoneLayout:
    def _orders(self):
        css = _read("static/dashboard.css")
        orders = {}
        for m in re.finditer(r"\.(rc-sec-[a-z]+) \{ order: (\d+); \}", css):
            orders[m.group(1)] = int(m.group(2))
        m = re.search(r"#rkRcComps \{ order: (\d+); \}", css)
        orders["comps"] = int(m.group(1))
        return orders

    def test_target_map_orders_above_metric_breakdown(self):
        orders = self._orders()
        # Everything else keeps its place around the inserted map;
        # the Game Log section (2026-12-03) sits at 6, directly
        # under Season Lines, shifting the map and everything below
        # it down one.
        assert orders["rc-sec-grade"] == 2
        assert orders["rc-sec-notes"] == 3
        assert orders["rc-sec-prod"] == 4
        assert orders["rc-sec-season"] == 5
        assert orders["rc-sec-gamelog"] == 6
        assert orders["rc-sec-zones"] == 7
        assert orders["rc-sec-metrics"] == 8
        assert orders["comps"] == 9
        assert orders["rc-sec-zones"] < orders["rc-sec-metrics"]

    def test_one_line_row_grid(self):
        css = _read("static/dashboard.css")
        assert 'grid-template-areas: "name val bar pct"' in css
        assert 'grid-template-areas: "name val" "bar pct"' not in css
        assert ".rc-metric-row.rc-row-nopct" in css
        assert ".rc-mbar { grid-area: bar; height: 5px; }" in css

    def test_section_rhythm_is_26px(self):
        css = _read("static/dashboard.css")
        assert ".rc-section { margin-top: 26px; margin-bottom: 0; }" in css


_ESCAPES = """
function rcfEsc(s) {
  return String(s == null ? '' : s).replace(/&/g, '&amp;')
    .replace(/</g, '&lt;').replace(/>/g, '&gt;');
}
var rkEsc = rcfEsc;
function rcfOrdinal(n) {
  var s = ['th', 'st', 'nd', 'rd'], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}
var rkOrdinal = rcfOrdinal;
"""


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="Node.js not available")
class TestMetricRowBehaviour:
    def _run(self, fn_src, rows):
        harness = _ESCAPES + fn_src + """
var rows = %s;
var out = rows.map(function (r) { return FN(r); });
console.log(JSON.stringify(out));
""" % (rows,)
        harness = harness.replace("FN", fn_src.split("(")[0].split(" ")[-1])
        proc = subprocess.run(["node", "-e", harness],
                              capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
        import json
        return json.loads(proc.stdout)

    def _both_row_outputs(self, rows):
        app = _read("static/app.js")
        page = _read("static/prospects.js")
        # The bundle is plain JS: the extracted function is the
        # served JS as-is (no Python-string unescaping anymore).
        page_fn = _function_source(page, "rkRcMetricRow")
        return (self._run(_function_source(app, "rcfRcMetricRow"), rows),
                self._run(page_fn, rows))

    def test_percentile_row_keeps_bar_and_label(self):
        rows = ("[{label: 'Best Dominator', raw: '48.9%', percentile: 87}]")
        for out in self._both_row_outputs(rows):
            html = out[0]
            assert "rc-mbar" in html and 'style="width:87%"' in html
            assert "87th" in html and "percentile" in html
            assert "rc-row-nopct" not in html

    def test_share_row_carries_its_fraction_and_no_bar(self):
        rows = ("[{label: 'Red-zone target share', raw: '37.5%', "
                "percentile: null, detail: '9 of 24 team targets "
                "inside the 20 \\u00b7 2026'}]")
        for out in self._both_row_outputs(rows):
            html = out[0]
            assert "rc-m-frac" in html and "9 of 24" in html
            assert "rc-mbar" not in html
            assert "rc-row-nopct" in html
            # The rest of the detail (the explainer) is not rendered.
            assert "inside the 20" not in html

    def test_provenance_detail_renders_nothing_extra(self):
        rows = ("[{label: 'Team pass rate', raw: '57.1%', "
                "percentile: null, detail: '2026 season \\u00b7 share of "
                "team attempts that were passes'}]")
        for out in self._both_row_outputs(rows):
            html = out[0]
            assert "rc-m-frac" not in html
            assert "rc-mbar" not in html
            assert "share of team attempts" not in html


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="Node.js not available")
class TestTargetMapBehaviour:
    def _run(self, fn_src, detail, roles_present=True):
        harness = self._roles_stubs(roles_present) + fn_src + """
var shellArg = null;
var headEl = { style: {} };
var hostEl = { _html: '',
  set innerHTML(v) { this._html = v; },
  get innerHTML() { return this._html; },
  querySelector: function (sel) { return null; } };
var sectionEl = { style: {},
  querySelector: function (sel) { return headEl; } };
var document = { getElementById: function (id) {
  return id.indexOf('TargetMapSection') >= 0 ? sectionEl : hostEl; } };
var window = {};
var r = { player_id: 'ROOKIE_2027_TEST_PLAYER', position: 'WR' };
FN(r, { target_zones: DETAIL });
console.log(JSON.stringify({
  html: hostEl._html, sectionDisplay: sectionEl.style.display,
  headDisplay: headEl.style.display || '',
  registered: Object.keys(window._roleDataByPid || {}) }));
"""
        harness = harness.replace("FN", fn_src.split("(")[0].split(" ")[-1])
        harness = harness.replace("DETAIL", detail)
        proc = subprocess.run(["node", "-e", harness],
                              capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
        import json
        return json.loads(proc.stdout)

    @staticmethod
    def _roles_stubs(present):
        if not present:
            return ""
        return """
function _cmpRoleMapHTML(d, small) {
  shellArg = d;
  return '<div class="compare-roles-mapwrap">SHELL</div>';
}
function _zmapTargetHTML(d) { return ''; }
function _cmpRoleState() { return { mapMode: {}, selZone: {} }; }
"""

    _ZONES = ("{ season: 2026, games_covered: 8, games_played: 11, "
              "cells: [{depth: 'short', direction: 'left', "
              "targets: 9, yards: 84}], target_map: TM }")

    def _both_outputs(self, tm, roles_present=True):
        app = _read("static/app.js")
        page = _read("static/prospects.js")
        detail = self._ZONES.replace("TM", tm)
        page_fn = _function_source(page, "rkRcRenderTargetMap")
        return (self._run(_function_source(app, "rcfRcRenderTargetMap"),
                          detail, roles_present),
                self._run(page_fn, detail, roles_present))

    def test_parity_payload_renders_roles_shell(self):
        tm = "{ kind: 'receiving', zones: [{row: 'Short', col: 'left'}], summary: {} }"
        for out in self._both_outputs(tm):
            assert "SHELL" in out["html"]
            assert "2026 season &middot; from 8 of 11 games" in out["html"]
            assert out["registered"] == ["ROOKIE_2027_TEST_PLAYER"]
            assert out["headDisplay"] == "none"
            assert '<div class="rc-zmap">' not in out["html"]

    def test_null_target_map_falls_back_to_legacy_grid(self):
        for out in self._both_outputs("null"):
            assert "rc-zmap" in out["html"]
            assert ("Targets by depth and direction, 2026 - from 8 of "
                    "11 games") in out["html"]
            assert out["registered"] == []
            assert out["headDisplay"] == ""

    def test_missing_roles_code_falls_back_to_legacy_grid(self):
        tm = "{ kind: 'receiving', zones: [{row: 'Short', col: 'left'}], summary: {} }"
        for out in self._both_outputs(tm, roles_present=False):
            assert "rc-zmap" in out["html"]
            assert out["registered"] == []

    def test_low_coverage_hides_the_section(self):
        app = _read("static/app.js")
        detail = ("{ season: 2026, games_covered: 3, games_played: 11, "
                  "cells: [{depth: 'short', direction: 'left', "
                  "targets: 9, yards: 84}], target_map: null }")
        out = self._run(_function_source(app, "rcfRcRenderTargetMap"),
                        detail)
        assert out["sectionDisplay"] == "none"
        assert out["html"] == ""


class TestCompAvatarAndMapToggle:
    """Kaedon, 2026-12-16: no initials behind the comparables
    headshots (a transparent PNG let the letters show through,
    e.g. "ME" behind Mike Evans), and the Targets/Receptions
    toggle sits top right on the Target Map header row."""

    def test_comp_avatar_renders_initials_only_without_a_headshot(self):
        for region in _both_regions("function rkRcRenderComps",
                                    "function rkRcOpenCompCompare"):
            assert 'rc-comp-av"><i>' not in region
            assert "(hs ? '<img src=\"" in region
            assert ": '<i>' +" in region

    def test_both_comp_copies_stay_byte_consistent(self):
        app = _read("static/app.js")
        page = _read("static/prospects.js")
        a, b = _normalize_pair(
            _function_source(app, "rcfRcRenderComps"),
            _function_source(page, "rkRcRenderComps"))
        assert a == b

    def test_map_toggle_rides_the_header_row(self):
        src = _read("static/app.js")
        fn = _function_source(src, "_cmpRoleMapHTML")
        # The toggle markup is built once (modeToggle) and placed
        # inside the header row, before the sub line renders.
        assert "compare-roles-mapmode" in fn
        head = fn.index("compare-roles-maphead")
        placed = fn.index("modeToggle + '</div>'", head)
        sub = fn.index("compare-roles-mapsub")
        assert head < placed < sub
