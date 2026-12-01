"""Unit tests for the value-history restatement helpers (pure parts).

After the 2026-11-30 1QB QB/TE + anchor formula fix, recent
player_value_history snapshots sit on the inflated basis; restating them
by each player's correction ratio keeps rank_change_7d / top movers from
showing a phantom cliff. Only the pure ratio math is tested here — the
DB pass follows the repair_value_history pattern.
"""
from datetime import date

import pytest

pytest.importorskip("pandas")  # data_building package import chain

from data_building.restate_value_history import (
    correction_ratio,
    restated_value,
    window_start,
)


def test_ratio_allen_case():
    # Inflated snapshot basis 726.2, corrected current ~540.
    r = correction_ratio(726.2, 540.0)
    assert r == pytest.approx(540.0 / 726.2)
    # The last pre-fix snapshot lands exactly on the corrected value.
    assert restated_value(726.2, r) == pytest.approx(540.0)
    # An earlier, lower snapshot keeps its proportional movement.
    assert restated_value(700.0, r) == pytest.approx(700.0 * 540.0 / 726.2, abs=0.01)


def test_ratio_none_when_no_basis_or_no_current():
    assert correction_ratio(None, 540.0) is None
    assert correction_ratio(726.2, None) is None
    assert correction_ratio(0.0, 540.0) is None
    assert correction_ratio(-5.0, 540.0) is None


def test_ratio_zero_corrected_is_real():
    # Player removed by the correction: history scales to 0, not skipped.
    assert correction_ratio(300.0, 0.0) == 0.0
    assert restated_value(300.0, 0.0) == 0.0


def test_restated_value_none_passthrough():
    assert restated_value(None, 0.75) is None
    assert restated_value(500.0, None) == 500.0


def test_window_start():
    assert window_start(date(2026, 12, 1), 14) == date(2026, 11, 17)
    assert window_start(date(2026, 12, 1), 0) == date(2026, 11, 30)
