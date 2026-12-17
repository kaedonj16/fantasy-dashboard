"""Cross-format WLS flip guard (2026-12-16).

The per-format top flip guard runs inside each solve separately, so it
can never see the two boards disagree: a back who is RB6 in 1QB could
sit at RB7 in Superflex purely because the SF solve nudged two near-tied
players in opposite directions. _apply_cross_format_flip_guard runs
after both solves in run_trade_value_model (shared by every league size
the cron runs, 10 and 12, and by dynasty and redraft alike) and reverts
an SF inversion of the 1QB order for RB/WR/TE unless the inversion is
wide (>=2% in BOTH formats) and earned (native SF backing >= 10 plus a
native SF trade <= 14 days old). QBs are exempt: they may reorder
freely in SF.
"""
import pytest

pytest.importorskip("numpy")  # trade_value_model imports numpy at load
pytest.importorskip("pandas")  # value_model_training imports pandas at load
pytest.importorskip("flask")  # utils.utils (via value_model_training) needs flask
pytest.importorskip("bs4")  # utils.utils also imports BeautifulSoup

import numpy as np

from data_building.trade_intel import trade_value_model as tvm


def _guard(cal_1qb, cal_sf, positions, backing, ages):
    return tvm._apply_cross_format_flip_guard(
        np.array(cal_1qb, dtype=float), np.array(cal_sf, dtype=float),
        positions, np.array(backing, dtype=float), ages)


def test_small_gap_unearned_flip_is_reverted():
    # 1QB gap is 1% (1000 vs 990); SF flips the pair on thin backing.
    out = _guard([1000.0, 990.0], [900.0, 910.0], ["RB", "RB"],
                 [5.0, 2.0], [10.0, 30.0])
    # The passer is pulled back to a tie with the player he passed;
    # nothing else moves.
    assert out[0] == pytest.approx(900.0)
    assert out[1] == pytest.approx(900.0)


def test_wide_earned_flip_survives():
    # Gaps >= 2% in both formats, passer has backing 12 and a 5d-old trade.
    out = _guard([1000.0, 950.0], [900.0, 945.0], ["RB", "RB"],
                 [5.0, 12.0], [10.0, 5.0])
    assert out[0] == pytest.approx(900.0)
    assert out[1] == pytest.approx(945.0)


def test_wide_unearned_flip_is_reverted():
    # Same wide gaps as the earned case, but the passer's backing is thin.
    out = _guard([1000.0, 950.0], [900.0, 945.0], ["WR", "WR"],
                 [5.0, 3.0], [10.0, 5.0])
    assert out[1] == pytest.approx(900.0)
    # Stale newest trade also makes a wide flip unearned.
    out = _guard([1000.0, 950.0], [900.0, 945.0], ["WR", "WR"],
                 [5.0, 12.0], [10.0, 40.0])
    assert out[1] == pytest.approx(900.0)


def test_small_sf_gap_reverts_even_when_earned():
    # 1QB gap is wide (6%) but the SF gap is only ~0.6%: either-format
    # clause reverts it despite the passer's strong backing.
    out = _guard([1000.0, 940.0], [900.0, 905.0], ["TE", "TE"],
                 [5.0, 12.0], [10.0, 3.0])
    assert out[1] == pytest.approx(900.0)


def test_qb_flip_is_never_touched():
    out = _guard([1000.0, 990.0], [900.0, 1200.0], ["QB", "QB"],
                 [0.0, 0.0], [None, None])
    assert out[0] == pytest.approx(900.0)
    assert out[1] == pytest.approx(1200.0)


def test_non_flipping_pairs_are_unchanged():
    out = _guard([1000.0, 900.0, 800.0], [950.0, 860.0, 700.0],
                 ["RB", "RB", "RB"], [0.0, 0.0, 0.0], [None, None, None])
    assert list(out) == pytest.approx([950.0, 860.0, 700.0])


def test_flips_across_positions_are_not_compared():
    # An RB and a WR are never a pair, even with reversed values.
    out = _guard([1000.0, 990.0], [900.0, 910.0], ["RB", "WR"],
                 [0.0, 0.0], [None, None])
    assert list(out) == pytest.approx([900.0, 910.0])


def test_chain_of_small_flips_all_revert():
    # SF orders the trio C > B > A against the 1QB order A > B > C on
    # thin backing: each adjacent link reverts to a tie at the top value.
    out = _guard([1000.0, 995.0, 990.0], [900.0, 905.0, 910.0],
                 ["RB", "RB", "RB"], [0.0, 0.0, 0.0], [None, None, None])
    assert list(out) == pytest.approx([900.0, 900.0, 900.0])
