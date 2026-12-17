"""Regression tests for the compact Start/Sit + waiver sections + verdict-first Compare rework."""

import json
import shutil
import subprocess

import pytest

from dashboard_services.pages.waivers_page import build_waivers_body


@pytest.fixture(scope="module")
def body():
    return build_waivers_body("sleeper", 2026, "league", {})


def test_compact_start_sit_markup(body):
    # verdict badge, bench line separator, semantic button expansion
    assert "wv-cx-verdict" in body
    assert "BENCH LINE" in body
    assert "wv-cx-benchline" in body
    assert "wvToggleSsRow" in body
    assert "aria-expanded" in body
    # native button rows: no redundant keydown double-toggle handler
    assert "wvSsRowKey" not in body
    assert "wvSsGroupVerdict" in body


def test_big_games_compact_markup(body):
    assert "wv-cx-priority" in body
    assert "WHAT CHANGED" in body
    assert "WK PTS" in body
    assert "wvRenderBigGames" in body


def test_best_moves_compact_markup(body):
    assert "wvBmGroupVerdict" in body
    assert "wv-cx-adddrop" in body
    assert "LINEUP" in body
    # cross-feature link to the full compare page survived the rewrite
    assert "Compare to roster" in body


def test_verdict_first_compare_markup(body):
    assert "wv-cmp2-verdict" in body
    assert "wvCmpBar" in body
    assert "Full comparison" in body
    # collapsed by default: the full table sits behind a toggle
    assert "wvToggleCmpFull" in body


def test_unified_score_wiring_intact(body):
    # winner still comes from the unified start_score; reasons from score_factors
    assert "function wvVerdict(a, b) {" in body
    assert "const sa = a.start_score, sb = b.start_score;" in body
    assert "function wvVerdictReasons(a, b, wi)" in body
    assert "score_factors" in body
    # no tally/projection-averaging fallback
    assert "edges.push" not in body
    assert "an easier matchup" not in body
    # signed gains never render "+-5.0"
    assert "(g > 0 ? '+' : '') + g.toFixed(1)" in body


def test_pos_pills_stay_on_one_row_on_mobile(body):
    # Kaedon 2026-12-11: D/ST wrapped onto its own row under K on phones.
    # The mobile block pins the pill row to nowrap with equal flex shares,
    # and a hidden pill (league without K/D/ST) takes no share.
    assert ".wv-filter-row .wv-pos-pills { flex-wrap: nowrap; width: 100%; }" in body
    assert ".wv-pos-pills .wv-pos-btn { flex: 1 1 0; min-width: 0;" in body
    assert ".wv-pos-pills .wv-pos-btn[hidden] { display: none; }" in body


def _lineup_advice_outputs(body):
    """Run the rendered wvLineupAdvice() in Node against three payloads."""
    start = body.index("function wvLineupAdvice()")
    end = body.index("Start/Sit tracking", start)
    func = body[start:end]
    func = func[: func.rfind("}") + 1]
    driver = (
        "var wvStartSitData = {};\n"
        + func
        + "\nfunction run(advice) { wvStartSitData = {lineup_advice: advice};"
          " return wvLineupAdvice(); }\n"
          "const swap = {start: {name: 'RJ Harvey', position: 'RB'},"
          " sit: {name: 'Jaylen Warren', position: 'RB'}, gain: 0.4, slot: 'RB'};\n"
          "const close = run({has_current: true, swaps: [swap], delta: 0.4,"
          " optimal_pts: 100.4, current_pts: 100.0});\n"
          "const none = run({has_current: true, swaps: [], delta: 0,"
          " optimal_pts: 100.0, current_pts: 100.0});\n"
          "const big = run({has_current: true, swaps: [swap], delta: 2.5,"
          " optimal_pts: 102.5, current_pts: 100.0});\n"
          "process.stdout.write(JSON.stringify({close, none, big}));\n"
    )
    res = subprocess.run(["node", "-e", driver], capture_output=True,
                         text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_lineup_advice_close_call_shows_swap_not_optimal(body):
    out = _lineup_advice_outputs(body)
    # Swaps exist but the gain is under a point: a close call, never
    # "optimal", and the swap itself must render.
    assert "Your lineup is optimal" not in out["close"]
    assert "Nearly optimal" in out["close"]
    assert "RJ Harvey" in out["close"]
    assert "Jaylen Warren" in out["close"]
    # No swaps at all: the lineup really is optimal.
    assert "Your lineup is optimal" in out["none"]
    # A full-point-plus gain keeps the plain leaving-points head.
    assert "Nearly optimal" not in out["big"]
    assert "You're leaving" in out["big"]


def test_guest_search_input_padding_outranks_global_input_rule(body):
    # dashboard.css's global input[type="text"] padding (specificity 0,1,1)
    # beat the lone .wv-guest-input class, so the magnifier icon rendered
    # on top of the "Compare a player" placeholder. The page rule now uses
    # a higher-specificity selector that keeps the 38px icon gutter.
    assert ".wv-guest-search input.wv-guest-input" in body
    assert "height: 36px; padding: 8px 12px 8px 38px" in body
    assert "\n.wv-guest-input {" not in body


def test_no_all_pos_pill_and_compact_residuals(body):
    # Uniform compact controls: no ALL position pill (no pill selected
    # means every position shows; tapping the active pill clears it),
    # horizon pills use the site radius token, never 999px.
    assert 'data-pos="ALL"' not in body
    assert "if (pos === wvCurrentPos) pos = 'ALL';" in body
    horizon = body[body.index(".wv-horizon-btn {"):body.index(".wv-horizon-btn.active")]
    assert "border-radius: var(--radius-pill);" in horizon
    assert "999px" not in horizon
