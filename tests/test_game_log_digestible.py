"""Digestible game log: verdict block, weekly finish Rank, pool-derived
washes, and the Detailed toggle.

Covers the server-side finish-rank helper (app._weekly_finish_ranks),
the renderer's column order / wash-step assignment / Detailed behavior
(driven through Node against the real _buildStatsHTML), and the source
contracts tying the JS wash constants to scripts/derive_game_log_tiers.py.
"""
from __future__ import annotations

import glob
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PM_SRC = (ROOT / "static" / "player_modal.js").read_text()
CSS_SRC = (ROOT / "static" / "dashboard.css").read_text()


# ── Source contracts ────────────────────────────────────────────────────

def test_verdict_block_column_order_in_spec():
    fant = PM_SRC[PM_SRC.index("const _FANT = ["):PM_SRC.index("const _PASS = [")]
    order = [fant.index(f"'{k}'") for k in ("pts", "rank", "snppct", "xfp")]
    assert order == sorted(order), "verdict block must lead Pts, Rank, SNP%, xFP"
    passing = PM_SRC[PM_SRC.index("const _PASS = ["):PM_SRC.index("const _RUSH = [")]
    assert passing.index("'patt'") < passing.index("'pcmp'") < passing.index("'pyd'")


def test_wash_constants_match_derivation():
    # Spot pins from scripts/derive_game_log_tiers.py output (Sleeper
    # weekly pool, 2025 + 2026 wks 1-6). If the tables are re-derived,
    # update these pins from the script's --js output in the same change.
    for pin in (
        "car: [21, 17, 9, 7]",              # RB carries
        "rypa: [6.43, 5.11, 3.12, 2.42]",   # RB yards per carry
        "snppct: [81.2, 70.9, 42.4, 31.9]",  # RB snap share
        "patt: [42, 37, 25, 20]",           # QB attempts
        "tar: [9, 6, 3, 2]",                # TE targets
        "rtd: [2, 1, null, null]",          # RB rushing TDs (top-tail only)
    ):
        assert pin in PM_SRC, pin
    # Rank finish bands and Kaedon's fixed xFP calibration bands.
    assert "v <= 5 ? 1 : v <= 12 ? 2 : v <= 24 ? 3 : 4" in PM_SRC
    assert "v >= 18 ? 1 : v >= 14 ? 2 : v < 5.5 ? 4 : v < 9 ? 3 : 0" in PM_SRC


def test_detailed_toggle_markup_and_css():
    start = PM_SRC.index('<span class="pm-section-label">Game Logs</span>')
    header = PM_SRC[start:start + 2000]
    # Detailed sits immediately before the Averages/Totals pill.
    assert header.index("st-detail-toggle") < header.index("gl-toggle")
    assert 'onchange="glSetDetailed(this)"' in PM_SRC
    assert "br-gamelog-detailed" in PM_SRC
    assert "data-cs-all" in PM_SRC and "data-cs-core" in PM_SRC
    assert ".game-log-table:not(.gl-show-detail) .gl-deep" in CSS_SRC
    assert ".gl-head-controls" in CSS_SRC
    # Group headers are the plain pre-digestible labels (Kaedon's revert):
    # no pill markup in the renderer, no pill class in the CSS, and the
    # grp-h rule carries no tint-band background in either theme.
    assert "grp-pill" not in PM_SRC and "grp-pill" not in CSS_SRC
    grp_h = re.search(r"\.gl-adv thead th\.grp-h \{([^}]+)\}", CSS_SRC)
    assert grp_h and "background" not in grp_h.group(1)


def test_wash_css_uses_schedule_rankings_palette():
    for step, hexv in ((1, "#22c55e"), (2, "#84cc16"), (3, "#f59e0b"), (4, "#ef4444")):
        rule = re.search(rf"\.gl-adv td\.gl-w{step} \{{([^}}]+)\}}", CSS_SRC)
        assert rule, f"gl-w{step} rule missing"
        assert f"color: {hexv}" in rule.group(1)
        # The tint must be a background-IMAGE layer, never a translucent
        # background-color: the frozen Pts cell's opaque row paint has to
        # survive underneath the wash, or scrolled columns ghost through
        # the sticky pane (Kaedon's 2026-11-14 phone screenshots).
        assert f"background-image: linear-gradient({hexv}18, {hexv}18)" in rule.group(1)
        assert "background-color" not in rule.group(1)


def test_derivation_script_documents_pool():
    src = (ROOT / "scripts" / "derive_game_log_tiers.py").read_text()
    assert "sleeper_stats" in src and "mid-percentile" in src
    assert "RENDERED" in src


@pytest.mark.skipif(
    not glob.glob(str(ROOT / "cache" / "sleeper_stats" / "sleeper_stats_s2025_w*.json"))
    or not (ROOT / "cache" / "players_index.json").exists(),
    reason="weekly stats cache not present in this checkout",
)
def test_derivation_script_runs_on_checkout_cache():
    # Smoke test only: the exact cutoffs depend on the cache's fetch
    # vintage (week files land over a season), so value-for-value
    # reproduction is pinned in test_wash_constants_match_derivation
    # against the derivation the constants were taken from. Here the
    # script just has to run and emit a full four-position table set.
    out = subprocess.run(
        ["python3", str(ROOT / "scripts" / "derive_game_log_tiers.py"), "--js"],
        capture_output=True, text=True, timeout=120, check=True,
    ).stdout
    assert out.startswith("const _GL_WASH = {")
    for pos in ("QB:", "RB:", "WR:", "TE:"):
        assert pos in out


# ── Finish-rank helper ──────────────────────────────────────────────────

SCORING = {
    "pass_yd": 0.04, "pass_td": 4.0, "pass_int": -2.0,
    "rush_yd": 0.1, "rush_td": 6.0, "rec": 1.0,
    "rec_yd": 0.1, "rec_td": 6.0, "fum_lost": -2.0,
}


@pytest.fixture()
def rank_env(monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("flask")
    pytest.importorskip("openai")
    import app as appmod

    rows = {
        "a1": {"rush_yd": 100, "rush_td": 1},   # 16.0
        "a2": {"rush_yd": 160},                  # 16.0 (tie)
        "a3": {"rush_yd": 50},                   # 5.0
        "a4": None,                              # played, zero line -> 0.0
        "q1": {"pass_yd": 300, "pass_td": 2},    # 20.0
        "q2": {"pass_yd": 100},                  # 4.0
        "k1": {"rush_yd": 500},                  # K: ranked in the K pool
    }
    calls = {"n": 0}

    def fake_rows(season, week):
        calls["n"] += 1
        return rows

    monkeypatch.setattr(appmod, "_week_stat_index_rows", fake_rows)
    appmod._WEEK_FINISH_RANK_CACHE.clear()
    positions = {"a1": "RB", "a2": "RB", "a3": "RB", "a4": "RB",
                 "q1": "QB", "q2": "QB", "k1": "K"}
    return appmod, positions, calls


def test_finish_ranks_order_ties_and_pools(rank_env):
    appmod, positions, _ = rank_env
    ranks = appmod._weekly_finish_ranks(2026, 5, SCORING, positions)
    # Independent expectation, hand-scored from the fixture stats with
    # SCORING's rates (0.1/rush yd, 6/rush TD, 0.04/pass yd, 4/pass TD):
    # RB pool 16.0 / 16.0 / 5.0 / 0.0 -> competition ranks 1, 1, 3, 4.
    # The lone kicker is rank 1 of the K pool (K/PK finishes are ranked
    # alongside the skill positions since the kicker modal shipped).
    assert ranks == {"a1": 1, "a2": 1, "a3": 3, "a4": 4, "q1": 1, "q2": 2, "k1": 1}


def test_finish_ranks_cached_per_scoring(rank_env):
    appmod, positions, calls = rank_env
    appmod._weekly_finish_ranks(2026, 5, SCORING, positions)
    appmod._weekly_finish_ranks(2026, 5, SCORING, positions)
    assert calls["n"] == 1
    other = dict(SCORING, rec=0.5)
    appmod._weekly_finish_ranks(2026, 5, other, positions)
    assert calls["n"] == 2


def test_finish_ranks_missing_week_is_empty(rank_env, monkeypatch):
    appmod, positions, _ = rank_env
    monkeypatch.setattr(appmod, "_week_stat_index_rows", lambda s, w: {})
    appmod._WEEK_FINISH_RANK_CACHE.clear()
    assert appmod._weekly_finish_ranks(2026, 6, SCORING, positions) == {}


# ── Renderer behavior (Node) ────────────────────────────────────────────

pytestmark_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="node not available")


def _gamelog_slice():
    start = PM_SRC.index("window._glAvgTot = window._glAvgTot || 'avg';")
    end_marker = "window.glSetAvgTot = function (mode, el) {"
    end = PM_SRC.index(end_marker)
    depth, i = 0, end
    while True:
        if PM_SRC[i] == "{":
            depth += 1
        elif PM_SRC[i] == "}":
            depth -= 1
            if depth == 0:
                i += 1
                break
        i += 1
    return PM_SRC[start:i]


def _zero_stats(**over):
    stats = {"pass_yd": 0, "pass_td": 0, "pass_int": 0, "pass_att": 0,
             "pass_cmp": 0, "rush_att": 0, "rush_yd": 0, "rush_td": 0,
             "rec": 0, "rec_tgt": 0, "rec_yd": 0, "rec_td": 0, "fum_lost": 0}
    stats.update(over)
    return stats


RB_GAMES = [
    {"week": 2, "date": "20250913", "opponent": "NO", "fantasy_pts": 33.6,
     "rank": 3,
     "stats": _zero_stats(rush_att=29, rush_yd=156, rush_td=1,
                          rec=4, rec_tgt=5, rec_yd=40),
     "adv": {"snap_pct": 74, "target_share": 14.3, "carry_share": 100,
             "rz_targets": 1, "rz_carries": 6, "adot": 3.1, "ybc": 2.4,
             "xfp": 29.1, "btk": 3, "wopr": 0.52}},
    {"week": 10, "date": "20251108", "opponent": "@MIA", "fantasy_pts": 13.4,
     "rank": 27,
     "stats": _zero_stats(rush_att=15, rush_yd=46, rec_tgt=1),
     "adv": {"snap_pct": 69, "target_share": 3.0, "carry_share": 59,
             "rz_targets": 0, "rz_carries": 0, "adot": -1.0, "ybc": 1.1,
             "xfp": 15.8, "btk": 0, "wopr": 0.2}},
    {"week": 8, "date": "20251026", "opponent": "BYE", "fantasy_pts": None,
     "stats": None, "is_bye": True},
    {"week": 11, "date": "20251115", "opponent": "NE", "fantasy_pts": 24.3,
     "stats": None, "is_projection": True},
]

QB_GAMES = [
    {"week": 9, "date": "20251101", "opponent": "MIN", "fantasy_pts": 24.8,
     "rank": 8,
     "stats": _zero_stats(pass_att=38, pass_cmp=27, pass_yd=290, pass_td=2,
                          pass_int=1, rush_att=3, rush_yd=12),
     "adv": {"snap_pct": 100, "xfp": 22.7, "carry_share": 33,
             "rz_carries": 1, "btk": 1, "ybc": 4.0,
             "pass_epa": 12.4, "cpoe": 5.2, "sack_rate": 6.3, "iay": 8.1}},
]


def _render():
    driver = """
global.window = global;
global.localStorage = { _s: {}, getItem: function (k) { return k in this._s ? this._s[k] : null; },
  setItem: function (k, v) { this._s[k] = String(v); } };
global.document = { addEventListener: function () {}, querySelectorAll: function () { return []; } };
global.requestAnimationFrame = function () { return 0; };
global.fmtPts = function (v) { return (Math.round(v * 10) / 10).toFixed(1); };
""" + _gamelog_slice() + """
const RB = { "2026": %s };
const QB = { "2026": %s };
const out = {};
out.rbOff = _buildStatsHTML(RB, false, 'RB', {}, {});
window._glDetailed = true;
out.rbOn = _buildStatsHTML(RB, false, 'RB', {}, {});
window._glDetailed = false;
out.qb = _buildStatsHTML(QB, false, 'QB', {}, {});
out.qbOff = out.qb;
window._glDetailed = true;
out.qbOn = _buildStatsHTML(QB, false, 'QB', {}, {});
window._glDetailed = false;
global.brTeamBadge = function (team, size) {
  return '<span class="team-badge team-badge-' + size + '">' + team + '</span>';
};
out.qbBadge = _buildStatsHTML(QB, false, 'QB', { "2026": "SF" }, {});
global.brTeamBadge = undefined;
out.qbBadgeFallback = _buildStatsHTML(QB, false, 'QB', { "2026": "SF" }, {});
process.stdout.write(JSON.stringify(out));
""" % (json.dumps(RB_GAMES), json.dumps(QB_GAMES))
    res = subprocess.run(["node", "-e", driver], capture_output=True,
                         text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _grp_headers(html):
    m = re.search(r'<tr class="grp">(.*?)</tr>', html, re.S)
    ths = re.findall(r'<th colspan="(\d+)"(?: class="([^"]*)")?([^>]*)>', m.group(1))
    return [(int(cs), cls, attrs) for cs, cls, attrs in ths]


def _col_headers(html):
    m = re.search(r'<tr class="cols">(.*?)</tr>', html, re.S)
    return [re.sub(r"<[^>]+>", "", t).strip()
            for t in re.findall(r"<th[^>]*>(.*?)</th>", m.group(1), re.S)]


def _body_rows(html):
    tbody = re.search(r"<tbody>(.*?)</tbody>", html, re.S).group(1)
    rows = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", tbody, re.S):
        cells = [(cls, re.sub(r"<[^>]+>", "", txt).strip())
                 for cls, txt in re.findall(
                     r'<td[^>]*class="([^"]*)"[^>]*>(.*?)</td>', row, re.S)]
        rows.append(cells)
    return rows


def _wash(cls):
    m = re.search(r"gl-w(\d)", cls)
    return int(m.group(1)) if m else 0


@pytestmark_node
def test_rb_verdict_order_and_washes():
    html = _render()["rbOff"]
    assert _col_headers(html) == [
        "Date", "Opp", "Pts *", "Rank", "SNP%", "xFP",
        "Car", "Yd", "Yd/A", "Car%", "TD", "BTK", "RZ Car", "YBC",
        "Tar", "Rec", "Yd", "TD", "YPT", "TS%", "ADOT", "RZ Tar", "WOPR",
    ]
    rows = _body_rows(html)
    great, bad, bye, proj = rows[0], rows[1], rows[2], rows[3]
    # Verdict block: Pts / Rank / SNP% / xFP steps.
    assert _wash(great[2][0]) == 1 and great[2][1] == "33.6"     # Pts
    assert _wash(great[3][0]) == 1 and great[3][1] == "3"        # Rank 3
    assert _wash(great[4][0]) == 2 and great[4][1] == "74"       # SNP% 74
    assert _wash(great[5][0]) == 1 and great[5][1] == "29.1"     # xFP
    assert _wash(great[6][0]) == 1 and great[6][1] == "29"       # Car 29
    assert _wash(great[8][0]) == 2 and great[8][1] == "5.38"     # Yd/A
    assert _wash(great[10][0]) == 2 and great[10][1] == "1"      # Rush TD 1
    assert _wash(great[17][0]) == 0 and great[17][1] == "0"      # Rec TD 0: top-tail only
    assert _wash(bad[2][0]) == 3                                 # Pts 13.4
    assert _wash(bad[3][0]) == 4 and bad[3][1] == "27"           # Rank 27
    assert _wash(bad[4][0]) == 0 and bad[4][1] == "69"           # SNP% mid: plain
    assert _wash(bad[6][0]) == 0 and bad[6][1] == "15"           # Car mid: plain
    assert _wash(bad[8][0]) == 3 and bad[8][1] == "3.07"         # Yd/A bad tail
    assert _wash(bad[14][0]) == 3 and bad[14][1] == "1"          # Tar 1
    assert _wash(bad[15][0]) == 4 and bad[15][1] == "0"          # Rec 0
    assert _wash(bad[16][0]) == 3 and bad[16][1] == "0"          # Rec Yd 0
    assert all(_wash(c) == 0 for c, _ in bye), "bye row must be unwashed"
    assert all(_wash(c) == 0 for c, _ in proj), "projected row must be unwashed"
    assert proj[3][1] == "-", "projected row has no finish rank"


@pytestmark_node
def test_rb_detailed_toggle_states():
    out = _render()
    off, on = out["rbOff"], out["rbOn"]
    # The table tag also carries the render-stamped phone min-width
    # sums (--glmin-on/off) for the fixed-layout colgroup design.
    assert '<table class="game-log-table gl-adv" style="--glmin-on:' in off
    assert '<table class="game-log-table gl-adv gl-show-detail" ' \
           'style="--glmin-on:' in on
    grp_off = _grp_headers(off)
    grp_on = _grp_headers(on)
    # Group labels render as bare header text, no pill wrapper.
    assert '<th colspan="4" class="grp-h">Fantasy</th>' in off
    assert '<th colspan="4" class="grp-h">Fantasy</th>' in on
    assert "grp-pill" not in off and "grp-pill" not in on
    # Group headers span ALL of their columns in both states: the deep
    # columns collapse to 0 width while Detailed is off (they are not
    # removed), so a core-only span misaligned every group whose deep
    # columns interleave with core ones (RB Rushing: Car% sits between
    # Yd/A and TD; the old [2, 4, 4, 4, 1] off-state spans pushed
    # Receiving onto the rushing TD and overflowed Usage over it).
    assert [g[0] for g in grp_off] == [2, 4, 8, 8, 1]
    assert [g[0] for g in grp_on] == [2, 4, 8, 8, 1]
    # Rushing header carries the (now state-identical) swap values; the
    # all-deep Usage header hides with its columns while Detailed is off.
    assert 'data-cs-all="8"' in grp_off[2][2] and 'data-cs-core="8"' in grp_off[2][2]
    assert "gl-deep" in grp_off[4][1]
    assert "gl-deep" not in grp_on[4][1]
    # A deep body cell (Car%) is stamped gl-deep in both states.
    assert "gl-deep" in _body_rows(off)[0][9][0]


@pytestmark_node
def test_qb_verdict_and_passing_columns():
    html = _render()["qb"]
    assert _col_headers(html) == [
        "Date", "Opp", "Pts", "Rank", "SNP%", "xFP",
        "Att", "Cmp", "Cmp%", "Yd", "Y/A", "TD", "INT",
        "EPA", "CPOE", "IAY", "Sack%",
        "Car", "Yd", "Yd/A", "TD",
    ]
    row = _body_rows(html)[0]
    assert _wash(row[3][0]) == 2 and row[3][1] == "8"      # Rank 8 -> step 2
    assert _wash(row[4][0]) == 0 and row[4][1] == "100"    # QB SNP%: no table, plain
    assert _wash(row[5][0]) == 1 and row[5][1] == "22.7"   # xFP
    assert _wash(row[6][0]) == 2 and row[6][1] == "38"     # Att
    assert _wash(row[7][0]) == 2 and row[7][1] == "27"     # Cmp
    assert _wash(row[8][0]) == 0 and row[8][1] == "71"     # Cmp% 27/38: deep, unwash
    assert _wash(row[9][0]) == 2 and row[9][1] == "290"    # Pass Yd
    assert _wash(row[10][0]) == 0                          # Y/A mid: plain
    assert _wash(row[12][0]) == 0 and row[12][1] == "1"    # INT 1: plain
    assert row[13][1] == "12.4"                            # Passing EPA
    assert row[14][1] == "+5.2"                            # CPOE, signed
    assert row[15][1] == "8.1"                             # IAY
    assert row[16][1] == "6.3"                             # Sack%
    # Rank has no season total.
    tfoot = re.search(r"<tfoot>(.*?)</tfoot>", html, re.S).group(1)
    tcells = [re.sub(r"<[^>]+>", "", t).strip()
              for t in re.findall(r"<td[^>]*>(.*?)</td>", tfoot, re.S)]
    assert tcells[3] == "-"
    assert tcells[8] == "71"    # Cmp% total recomputes from season Cmp/Att
    assert tcells[13] == "12.4"  # EPA total sums the weekly EPA


@pytestmark_node
def test_qb_detailed_toggle_states():
    # Regression (Kaedon 2026-12-18): a QB's groups held no deep columns
    # at all, so Detailed flipped nothing - and the depth he wants is
    # PASSING depth, not rushing. The Passing deep set (Cmp%, EPA, CPOE,
    # IAY, Sack%) must carry gl-deep and respond to the toggle, while
    # QB rushing stays on the compact cut (no Car%/BTK/RZ Car/YBC even
    # though the fixture carries adv rushing data).
    out = _render()
    off, on = out["qbOff"], out["qbOn"]
    assert '<table class="game-log-table gl-adv" style="--glmin-on:' in off
    assert '<table class="game-log-table gl-adv gl-show-detail" ' \
           'style="--glmin-on:' in on
    assert [g[0] for g in _grp_headers(off)] == [2, 4, 11, 4]
    assert [g[0] for g in _grp_headers(on)] == [2, 4, 11, 4]
    row = _body_rows(off)[0]
    assert "gl-deep" in row[8][0]    # Cmp%
    assert "gl-deep" in row[13][0]   # EPA
    assert "gl-deep" in row[16][0]   # Sack%
    assert "Car%" not in _col_headers(off)


@pytestmark_node
def test_season_header_team_badge():
    # Kaedon 2026-12-18: the season header showed the team as plain
    # text ("SF"); it must render the two-tone brTeamBadge instead,
    # with the text chip only as fallback when the helper is absent.
    out = _render()
    badge = out["qbBadge"]
    assert '<span class="team-badge team-badge-xs">SF</span>' in badge
    assert "season-team" not in badge
    fallback = out["qbBadgeFallback"]
    assert '<span class="season-team">SF</span>' in fallback
    assert "brTeamBadge(team, 'xs')" in PM_SRC


# ── Column-width hardening (Kaedon's 2026-11-14 phone report) ──────────
# On iOS the auto-layout table collapsed most stat columns and stretched
# Tar to 161px with boosted text; the renderer now stamps a glc-<key>
# class on every cell so the CSS can pin each column's width explicitly.

def test_column_width_css_contracts():
    base = re.search(r"\.game-log-table \{([^}]+)\}", CSS_SRC)
    assert base and "text-size-adjust: 100%" in base.group(1), \
        "iOS font boosting must be off for the game-log table"
    # Every stat column key the renderer can emit has an explicit width.
    for key in ("pts", "rank", "snppct", "xfp", "patt", "pcmp", "pcmpct",
                "pepa", "cpoe", "iay", "sackpct", "pyd",
                "pypa", "ptd", "pint", "car", "ryd", "rypa", "carpct",
                "rtd", "btk", "rzcar", "ybc", "tar", "rec", "recyd",
                "rectd", "ypt", "tspct", "adot", "rztar", "wopr"):
        rule = re.search(rf"\.gl-adv td\.glc-{key}, \.gl-adv th\.glc-{key} "
                         rf"\{{([^}}]+)\}}", CSS_SRC)
        assert rule and "width:" in rule.group(1), f"glc-{key} width missing"
    # Backstop cap: no glc column may stretch past stat-column size.
    assert '.gl-adv td[class*="glc-"]' in CSS_SRC
    assert "max-width: 88px" in CSS_SRC
    # The width:1% Date/Opp hint must not reach thead tr.grp, whose second
    # cell spans the whole Fantasy group.
    hint = re.search(r"Date \+ Opp are fixed labels.*?\*/\s*(.*?)\{",
                     CSS_SRC, re.S)
    assert hint and "tr.grp" not in hint.group(1)
    assert ".game-log-table thead tr.cols th:nth-child(1)" in hint.group(1)


def test_layout_and_font_unification_css_contracts():
    # Kaedon's 2026-12-16 report (both views look "off", font included),
    # fixed per the approved game-logs-layout-font-fix mock in its final
    # form: proportional fill in both views + a Detailed-toggle FLIP
    # animation (the earlier exact-width / max-content version of this
    # PR was superseded by the mock's final approval).
    adv = re.search(r"\.gl-adv \{([^}]+)\}", CSS_SRC)
    assert adv and "table-layout: fixed;" in adv.group(1)
    assert adv and "width: 100%;" in adv.group(1)
    assert adv and "max-content" not in adv.group(1)
    # Colgroup: the renderer emits one, frozen cols are pixels in CSS,
    # stat cols carry per-state percentage widths (data-pct-on/off).
    assert "<colgroup>" in PM_SRC and "glcol-date" in PM_SRC
    assert "data-pct-on" in PM_SRC and "data-pct-off" in PM_SRC
    assert "_GL_COL_W" in PM_SRC and "wopr: 58" in PM_SRC
    date_col = re.search(r"\.gl-adv col\.glcol-date \{([^}]+)\}", CSS_SRC)
    assert date_col and "width: 44px;" in date_col.group(1)
    opp_col = re.search(r"\.gl-adv col\.glcol-opp \{([^}]+)\}", CSS_SRC)
    assert opp_col and "width: 86px;" in opp_col.group(1)
    # Deep columns hide at the column level on gl-adv tables (a
    # display:none cell breaks fixed-layout column assignment in
    # Chromium): the cells are restored and the deep cols collapse.
    assert ".game-log-table.gl-adv:not(.gl-show-detail) .gl-deep" in CSS_SRC
    deep_col = re.search(
        r"\.gl-adv:not\(\.gl-show-detail\) col\.glcol-deep \{([^}]+)\}",
        CSS_SRC)
    assert deep_col and "visibility: collapse;" in deep_col.group(1)
    # Phone min-width sums are render-stamped custom properties.
    assert "--glmin-on" in PM_SRC and "--glmin-off" in PM_SRC
    assert "min-width: var(--glmin-on, 0);" in CSS_SRC
    assert "min-width: var(--glmin-off, 0);" in CSS_SRC
    # The toggle animates through _glApplyDetailed (FLIP), with the
    # percentage swap for the instant path and a reduced-motion guard.
    assert "_glApplyDetailed" in PM_SRC and "_glSetColPcts" in PM_SRC
    assert "prefers-reduced-motion: reduce" in PM_SRC
    assert "requestAnimationFrame(step)" in PM_SRC
    assert "Math.pow(1 - raw, 3)" in PM_SRC  # easeOutCubic
    # WOPR keeps its widened weight so USAGE fits on one line.
    wopr = re.search(r"\.gl-adv td\.glc-wopr, \.gl-adv th\.glc-wopr "
                     r"\{([^}]+)\}", CSS_SRC)
    assert wopr and "width: 58px;" in wopr.group(1)
    # Washes carry color + tint only, never a font weight.
    for step in (1, 2, 3, 4):
        rule = re.search(rf"\.gl-adv td\.gl-w{step} \{{([^}}]+)\}}", CSS_SRC)
        assert rule and "font-weight" not in rule.group(1)
    # One weight + tabular figures for every body cell, tier classes too.
    td = re.search(r"\.gl-adv td \{([^}]+)\}", CSS_SRC)
    assert td and "font-weight: 600;" in td.group(1)
    assert td and "font-variant-numeric: tabular-nums;" in td.group(1)
    assert ".gl-adv td.t-g, .gl-adv td.t-o, .gl-adv td.t-r " \
           "{ font-weight: 600; }" in CSS_SRC
    # DNP renders at full cell size.
    dnp = re.search(r"\.gl-dnp \{([^}]+)\}", CSS_SRC)
    assert dnp and "font-size: 13px;" in dnp.group(1)
    # Group and column headers share letter-spacing; the grp corner
    # paints card + the group underline so the line runs unbroken.
    grp_h = re.search(r"\.gl-adv thead th\.grp-h \{([^}]+)\}", CSS_SRC)
    assert grp_h and "letter-spacing: 0.05em;" in grp_h.group(1)
    cols = re.search(r"\.gl-adv thead tr\.cols th \{([^}]+)\}", CSS_SRC)
    assert cols and "letter-spacing: 0.05em;" in cols.group(1)
    corner = re.search(
        r"\.game-log-table thead tr\.grp th:first-child \{\n"
        r"    background: ([^;]+);\n"
        r"    border-bottom: ([^;]+);", CSS_SRC)
    assert corner and corner.group(1) == "var(--card)"
    assert corner and corner.group(2) == "1px solid var(--border)"


@pytestmark_node
def test_renderer_stamps_glc_column_classes():
    html = _render()["rbOff"]
    cols = re.search(r'<tr class="cols">(.*?)</tr>', html, re.S).group(1)
    th_classes = re.findall(r'<th[^>]*class="([^"]*)"', cols)
    assert "glc-date" in th_classes[0] and "glc-opp" in th_classes[1]
    assert "glc-pts" in th_classes[2] and "glc-rank" in th_classes[3]
    assert "glc-tar" in th_classes[14]
    row = _body_rows(html)[0]
    assert "glc-date" in row[0][0] and "glc-opp" in row[1][0]
    assert "glc-pts" in row[2][0] and "glc-tar" in row[14][0]
    tfoot = re.search(r"<tfoot>(.*?)</tfoot>", html, re.S).group(1)
    td_classes = re.findall(r'<td[^>]*class="([^"]*)"', tfoot)
    assert "glc-date" in td_classes[0] and "glc-pts" in td_classes[2]


# ── Closed-season strip + per-season Finish ─────────────────────────────

WR_GAMES_2026 = [
    {"week": 1, "date": "20260910", "opponent": "BUF", "fantasy_pts": 25.0,
     "stats": _zero_stats(rec=8, rec_tgt=10, rec_yd=120, rec_td=1),
     "adv": {"snap_pct": 90}},
]

WR_GAMES_2025 = [
    {"week": 1, "date": "20250907", "opponent": "SF", "fantasy_pts": 20.0,
     "stats": _zero_stats(rec=7, rec_tgt=9, rec_yd=100, rec_td=1),
     "adv": {"snap_pct": 80}},
    {"week": 2, "date": "20250914", "opponent": "@PIT", "fantasy_pts": 10.0,
     "stats": _zero_stats(rec=5, rec_tgt=6, rec_yd=60),
     "adv": {"snap_pct": 75}},
]


def _render_finish():
    driver = """
global.window = global;
global.localStorage = { _s: {}, getItem: function (k) { return k in this._s ? this._s[k] : null; },
  setItem: function (k, v) { this._s[k] = String(v); } };
global.document = { addEventListener: function () {}, querySelectorAll: function () { return []; } };
global.requestAnimationFrame = function () { return 0; };
global.fmtPts = function (v) { return (Math.round(v * 10) / 10).toFixed(1); };
global._pmEsc = function (s) { return String(s == null ? '' : s); };
""" + _gamelog_slice() + """
const LOGS = { "2026": %s, "2025": %s };
const out = {};
out.withFinish = _buildStatsHTML(LOGS, false, 'WR', {},
  { seasonFinishes: { "2026": 1, "2025": 2 } });
out.noFinish = _buildStatsHTML(LOGS, false, 'WR', {}, {});
process.stdout.write(JSON.stringify(out));
""" % (json.dumps(WR_GAMES_2026), json.dumps(WR_GAMES_2025))
    res = subprocess.run(["node", "-e", driver], capture_output=True,
                         text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _header_strips(html):
    # Plain header strips only; the expanded summary card's averages row
    # carries the extra gl-sum-avgs class and is not a header strip.
    return re.findall(r'<div class="mini-stats">(.*?)</div>\s*</div>', html, re.S)


@pytestmark_node
def test_closed_season_header_strip_with_finish():
    html = _render_finish()["withFinish"]
    strips = _header_strips(html)
    assert len(strips) == 2  # one per season header, newest first
    closed = strips[1]  # 2025 renders closed (not the first year)
    # Finish is the first cell, total-points finish for THAT season, and
    # its avg/tot pair is identical so the toggle never flips it.
    assert '<i>Finish</i><b data-avg="WR2" data-tot="WR2">WR2</b>' in closed
    # Strip cells carry both modes for the Averages/Totals toggle:
    # 2025 Pts is 15.0 per game, 30.0 total.
    assert 'data-avg="15.0" data-tot="30.0"' in closed
    # The expanded first season's header carries its own finish too
    # (hidden by CSS while open; see the CSS contract test below).
    assert '<i>Finish</i><b data-avg="WR1" data-tot="WR1">WR1</b>' in strips[0]


@pytestmark_node
def test_summary_card_finish_per_season():
    html = _render_finish()["withFinish"]
    cards = re.findall(r'<div class="gl-sum-card">(.*?)</div>\s*<div class="table-wrap">',
                       html, re.S)
    assert len(cards) == 2
    assert '<span class="gl-sum-label">Finish</span>' in cards[0]
    assert "WR1" in cards[0]  # 2026's own finish, expanded first season
    assert "WR2" in cards[1]  # 2025's own finish, not the latest season's
    assert '<span class="gl-sum-label">Rank</span>' not in html


@pytestmark_node
def test_finish_dash_when_no_finish_known():
    html = _render_finish()["noFinish"]
    strips = _header_strips(html)
    assert '<i>Finish</i><b data-avg="-" data-tot="-">-</b>' in strips[1]
    assert '<span class="gl-sum-label">Finish</span><span class="gl-sum-val">-</span>' in html


def test_strip_hidden_while_expanded_css():
    rule = re.search(
        r"\.game-log-year-header:has\(\+ \.game-log-year-content\.expanded\)"
        r" \.mini-stats \{([^}]+)\}", CSS_SRC)
    assert rule and "display: none" in rule.group(1)


def test_callers_pass_season_finishes():
    assert "seasonFinishes: data.season_finishes || {}" in PM_SRC
    appjs = (ROOT / "static" / "app.js").read_text()
    assert "seasonFinishes: data.season_finishes || {}" in appjs


@pytestmark_node
def test_renderer_stamps_colgroup_percentages():
    # The colgroup leads the table: two frozen cols, then one col per
    # stat column whose on/off percentages renormalize over the table's
    # own weights (sum ~100 in each state), deep cols at 0 while off.
    for state in ("rbOff", "rbOn"):
        html = _render()[state]
        cg = re.search(r"<colgroup>(.*?)</colgroup>", html, re.S).group(1)
        cols = re.findall(r"<col [^>]*>", cg)
        assert 'class="glcol-date"' in cols[0]
        assert 'class="glcol-opp"' in cols[1]
        stat = cols[2:]
        assert len(stat) == 21  # RB: 4 fantasy + 8 rush + 8 rec + wopr
        on_sum = sum(float(re.search(r'data-pct-on="([\d.]+)"', c).group(1))
                     for c in stat)
        off_sum = sum(float(re.search(r'data-pct-off="([\d.]+)"', c).group(1))
                      for c in stat)
        assert abs(on_sum - 100) < 0.1
        assert abs(off_sum - 100) < 0.1
        wopr = [c for c in stat if "glcol-wopr" in c][0]
        assert "glcol-deep" in wopr
        inline = re.search(r'style="width:([\d.]+)%"', wopr).group(1)
        if state == "rbOff":
            assert float(inline) == 0
        else:
            assert float(inline) > 0
        # Phone min-width sums ride on the table tag (130 frozen + sums).
        tag = re.search(r'<table class="game-log-table[^"]*" '
                        r'style="([^"]*)"', html).group(1)
        assert "--glmin-on:1080px" in tag  # 130 + 950 RB weights
        assert "--glmin-off:636px" in tag  # 130 + 506 core weights
