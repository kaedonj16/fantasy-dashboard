"""SF tail-collapse fix (2026-12-16): the SF over-market guardrail judged
SF values against FC SF alone (second-source argument hardcoded 0.0),
and the final sanity pass ran AFTER sf_nonqb_floor without re-applying
it — so a non-QB FC SF didn't cover (or covered thinly) could be capped
to 2.5x FC SF or zeroed despite a healthy 1QB value (Christian Kirk:
~102 in 1QB, ~35 served in SF). The WLS calibrated track had no
non-QB floor at all.

Fix: the SF cap now takes the second-source read that backs the SF
value (since Option A the SF prior derives from the 1QB blend, that is
the 1QB leg's second-source value), the sanity pass passes it too, the
non-QB floor is re-applied after the sanity pass, and the calibrated
track floors non-QB SF at the same shared ratio.
"""
import os

import pytest

pytest.importorskip("numpy")  # both value modules import numpy at load
pytest.importorskip("pandas")  # value_model_training imports pandas at load
pytest.importorskip("flask")  # utils.utils (via value_model_training) needs flask
pytest.importorskip("bs4")  # utils.utils also imports BeautifulSoup

import numpy as np

from data_building.value_guardrails import (
    SF_NONQB_FLOOR_RATIO,
    overmarket_capped,
    sf_nonqb_floor,
)
from data_building.trade_intel import trade_value_model as tvm

_SRC = os.path.join(os.path.dirname(__file__), "..",
                    "data_building", "value_model_training.py")


def _board_source():
    with open(_SRC, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------
# (a) SF cap with second-source support: the Kirk case
# ---------------------------------------------------------------

def test_sf_cap_second_source_support_leaves_value_alone():
    # FC SF has no read (0), the second source rates him 120, the SF
    # value is 110: with the second ref passed, the cap leaves him be.
    assert overmarket_capped(110.0, 0.0, 120.0) == 110.0
    # The old hardcoded 0.0 second ref zeroed exactly this player.
    assert overmarket_capped(110.0, 0.0, 0.0) == 0.0


# ---------------------------------------------------------------
# (b) Both sources ~0: a real phantom is still capped / zeroed
# ---------------------------------------------------------------

def test_sf_cap_both_sources_missing_still_zeroes_phantom():
    assert overmarket_capped(110.0, 0.0, 0.0) == 0.0


def test_sf_cap_both_sources_low_still_caps():
    # Consensus is max(10, 20) = 20; 200 >= 2.5 x 20 and the gap is
    # >= the 100-point min gap -> capped to 2.5 x 20 = 50.
    assert overmarket_capped(200.0, 10.0, 20.0) == 50.0


# ---------------------------------------------------------------
# (c) Sanity pass + floor re-apply: non-QB ends >= 0.85 x 1QB
# ---------------------------------------------------------------

def test_floor_reapply_restores_what_the_cap_cut():
    # The composition the board now runs: cap first, floor last.
    capped = overmarket_capped(300.0, 30.0, 25.0)  # -> 2.5 x 30 = 75
    assert capped == 75.0
    assert sf_nonqb_floor(capped, 300.0) == SF_NONQB_FLOOR_RATIO * 300.0


def test_board_wiring_sanity_pass_uses_sf_second_source():
    src = _board_source()
    # Sanity pass passes the SF second-source ref, not a hardcoded 0.0.
    assert '("sf_value", _sf_keys, _fcsf_r, _sfsec_r, _sf_scale)' in src
    assert "_fcsf_r, 0.0" not in src
    # Build-loop SF cap passes sf_sec_val too.
    assert "sf_value, fc_sf_by_sid.get(pid, 0.0), sf_sec_val" in src


def test_board_wiring_floor_reapplied_after_sanity_pass():
    src = _board_source()
    sanity = src.index("Final market-sanity pass")
    floor = src.index("Re-apply the non-QB SF floor")
    assert floor > sanity


# ---------------------------------------------------------------
# (d) Calibrated-track floor for a collapsed non-QB SF value
# ---------------------------------------------------------------

def test_calibrated_floor_catches_collapsed_nonqb():
    cal_1qb = np.array([110.0, 500.0, 200.0])
    cal_sf = np.array([30.0, 900.0, 190.0])
    positions = ["WR", "QB", "RB"]
    out = tvm._apply_sf_nonqb_floor(cal_1qb, cal_sf, positions)
    # WR collapsed to 30 -> floored to 0.85 x 110.
    assert out[0] == SF_NONQB_FLOOR_RATIO * 110.0
    # QB exempt even though 900 > 0.85 x 500 would not bind anyway;
    # use a QB below the floor to prove exemption:
    out_qb = tvm._apply_sf_nonqb_floor(
        np.array([500.0]), np.array([100.0]), ["QB"])
    assert out_qb[0] == 100.0
    # RB above the floor is untouched.
    assert out[2] == 190.0


def test_calibrated_floor_uses_shared_ratio_constant():
    assert tvm.SF_NONQB_FLOOR_RATIO == SF_NONQB_FLOOR_RATIO == 0.85
