"""PR1 display honesty: range low is not floored at prior PPG, UPSIDE_CAP
1.45, widened halfSpread, implied growth shown above 1.30x.

The range formula exists in exactly two copies (app.py _boPpgRange and
static/player_modal.js renderBreakoutHero); static/app.js has no copy.
A shared JS helper is not feasible without changing load order (the app.py
copy is inline page JS, the modal copy loads lazily), so this test is the
guard that keeps both copies identical in every formula constant.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text()
MODAL = (ROOT / "static" / "player_modal.js").read_text()
APP_JS = (ROOT / "static" / "app.js").read_text() if (ROOT / "static" / "app.js").exists() else ""

FORMULA = "0.10 + (100 - conf) / 100 * 0.15"


def _range_block(text, marker):
    i = text.index(marker)
    return text[i:i + 2500]


def test_no_prior_ppg_low_floor_anywhere():
    for src in (APP, MODAL, APP_JS):
        assert "lowFloor" not in src
        assert "rawLow < prevPpg" not in src


def test_upside_cap_is_145_in_both_copies():
    assert APP.count("UPSIDE_CAP = 1.45") == 1
    assert MODAL.count("UPSIDE_CAP = 1.45") == 1
    assert "1.85" not in _range_block(APP, "BREAKOUT_RANGE_V2")
    assert "1.85" not in _range_block(MODAL, "BREAKOUT_RANGE_V2")


def test_half_spread_formula_identical_in_both_copies():
    assert FORMULA in APP and FORMULA in MODAL


def test_low_is_unconditional_model_minus_spread():
    assert "modelPpg * (1 - halfSpread)" in APP
    assert "modelPpg * (1 - halfSpread)" in MODAL


def test_range_math_low_can_fall_below_prior():
    # Python mirror of BREAKOUT_RANGE_V2.
    def rng(model_ppg, prev_ppg, conf):
        hs = 0.10 + (100 - conf) / 100 * 0.15
        high = min(model_ppg * (1 + hs), prev_ppg * 1.45) if prev_ppg > 0 else model_ppg * (1 + hs)
        low = min(model_ppg * (1 - hs), high)
        return low, high, (low + high) / 2

    low, high, mid = rng(9.0, 11.0, 70)
    assert low < 11.0  # decline is displayable; old floor forced low == 11.0
    low, high, mid = rng(20.0, 10.0, 100)
    assert high == 14.5  # cap binds at 1.45x prior
    assert mid / 10.0 > 1.30  # growth flag condition


def test_implied_growth_shown_only_above_130():
    for src in (APP, MODAL):
        assert "growth > 1.30" in src
        assert "Implied growth" in src
        assert "growthStr" in src
