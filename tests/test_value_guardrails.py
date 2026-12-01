"""Unit tests for the over-market value guardrail (pure, no DB/deps)."""
import pytest

from data_building.value_guardrails import (
    basket_mean,
    blend_wls_value,
    headroom_capped,
    overmarket_capped,
    qb_te_fc_capped,
    quantile_map_to_reference,
    scarcity_curve_correct,
)


def test_chubb_case_pulled_down():
    # Model rates him RB28 (266) but FC absent (0) and DP ~bottom (~0.5).
    out = overmarket_capped(266.2, fc_val=0.0, dp_val=0.5)
    assert out < 10  # pulled down toward the dead market
    assert out == max(0.5 * 2.5, 0.5)


def test_absent_from_one_source_other_rates_high_is_left_alone():
    # FC absent but DP rates him decently → consensus high → no pull-down,
    # preserving the model's above-market call.
    assert overmarket_capped(800.0, fc_val=0.0, dp_val=400.0) == 800.0


def test_one_source_high_keeps_value_even_if_other_low():
    # max() consensus: FC high, DP low → not both-low → untouched.
    assert overmarket_capped(900.0, fc_val=850.0, dp_val=0.0) == 900.0


def test_no_external_coverage_phantom_is_zeroed():
    # Neither source covers the player and the value is at/above the
    # min-gap stake: a phantom with no market behind it cannot stand
    # (the Phil Mafah case — board served 330, markets priced ~nothing).
    assert overmarket_capped(500.0, fc_val=0.0, dp_val=0.0) == 0.0
    assert overmarket_capped(100.0, fc_val=0.0, dp_val=0.0) == 0.0


def test_no_external_coverage_small_value_left_alone():
    # Low-stakes data gap: a small uncovered value is harmless, keep it.
    assert overmarket_capped(50.0, fc_val=0.0, dp_val=0.0) == 50.0


def test_mafah_case_capped_to_trigger_multiple():
    # Board 330 vs FC ~8.6 normalized / DP ~0.2: capped to 2.5 x consensus.
    assert overmarket_capped(329.6, fc_val=8.6, dp_val=0.2) == 21.5


def test_wls_never_adopted_outright_without_market():
    # No market price → WLS cannot create one, whatever its backing.
    assert blend_wls_value(0.0, 900.0, backing=100.0) == 0.0
    assert blend_wls_value(0.0, 900.0, backing=0.0) == 0.0


def test_wls_blend_confidence_weighting():
    # No WLS row → market unchanged; zero backing → market unchanged;
    # backing == k → 50/50 blend.
    assert blend_wls_value(100.0, None, backing=50.0) == 100.0
    assert blend_wls_value(100.0, 900.0, backing=0.0) == 100.0
    assert blend_wls_value(100.0, 300.0, backing=6.0) == 200.0


def test_within_band_not_touched():
    # 600 vs consensus 300 = exactly 2x (< 2.5x trigger) → left alone.
    assert overmarket_capped(600.0, fc_val=300.0, dp_val=200.0) == 600.0


def test_extreme_over_market_capped_to_trigger_multiple():
    # 800 vs consensus 300 = 2.67x (>= 2.5x) and gap 500 (>= 100) → cap to 750.
    assert overmarket_capped(800.0, fc_val=300.0, dp_val=100.0) == 750.0


def test_min_gap_skips_low_stakes():
    # Big ratio but tiny absolute values → don't fuss (gap < 100).
    assert overmarket_capped(20.0, fc_val=2.0, dp_val=0.0) == 20.0


def test_zero_or_negative_value_noop():
    assert overmarket_capped(0.0, fc_val=100.0, dp_val=100.0) == 0.0


# ── Quantile normalization (second-source scale fix, 2026-11-03) ────────────

def test_quantile_map_same_order_returns_reference_values():
    # A flat source (KTC-shaped) covering the same players in the same
    # order as a skewed reference (FC-shaped) maps rank-for-rank onto
    # the reference — NOT onto its own linear min-max stretch.
    reference = [999.9, 900.0, 700.0, 500.0, 350.0, 250.0, 180.0, 148.0, 126.0, 90.0]
    flat_source = [9943.0, 9500.0, 8900.0, 8200.0, 7400.0, 6500.0, 5600.0, 4600.0, 3652.0, 252.0]
    assert quantile_map_to_reference(flat_source, reference) == reference


def test_quantile_map_fixes_the_ferguson_distortion():
    # The 2026-11-03 case in miniature: the source's rank-9 player
    # (raw 3652, Ferguson's live KTC blend) linear-min-maxes to ~351 on
    # the reference's 0-999.9 scale while the reference prices its own
    # rank-9 player at 126. Quantile mapping must give 126.
    reference = [999.9, 900.0, 700.0, 500.0, 350.0, 250.0, 180.0, 148.0, 126.0, 90.0]
    flat_source = [9943.0, 9500.0, 8900.0, 8200.0, 7400.0, 6500.0, 5600.0, 4600.0, 3652.0, 252.0]
    linear = (3652.0 - 252.0) / (9943.0 - 252.0) * 999.9
    assert linear == pytest.approx(350.8, abs=0.5)  # the old stretch, Ferguson's live KTC read
    mapped = quantile_map_to_reference(flat_source, reference)
    assert mapped[8] == 126.0


def test_quantile_map_aligns_with_input_order():
    # Output stays aligned with the input list, not the sorted order.
    reference = [900.0, 600.0, 300.0]
    assert quantile_map_to_reference([10.0, 99.0, 50.0], reference) == [300.0, 900.0, 600.0]


def test_quantile_map_ties_share_the_span_mean():
    reference = [900.0, 600.0, 300.0]
    assert quantile_map_to_reference([100.0, 100.0, 50.0], reference) == [750.0, 750.0, 300.0]


def test_quantile_map_source_deeper_than_reference_clamps_to_tail():
    reference = [900.0, 600.0]
    assert quantile_map_to_reference([5.0, 4.0, 3.0, 2.0], reference) == [900.0, 600.0, 600.0, 600.0]


def test_quantile_map_empty_inputs():
    assert quantile_map_to_reference([], [1.0]) == []
    assert quantile_map_to_reference([3.0, 2.0], []) == [0.0, 0.0]
    assert quantile_map_to_reference(None, None) == []


# ── 1QB QB/TE structural caps (2026-11-30 fix) ──────────────────────────────

def test_basket_mean_top_n():
    assert basket_mean([100.0, 90.0, 80.0, 70.0, 60.0, 50.0]) == pytest.approx(80.0)
    assert basket_mean([100.0, 50.0], n=5) == pytest.approx(75.0)
    assert basket_mean([]) == 0.0
    assert basket_mean([0.0, -5.0]) == 0.0


def test_headroom_cap_bounds_the_float():
    # Gibbs case: 1313.9 over a 999.9 basket mean caps to 1.22x the basket.
    assert headroom_capped(1313.9, 999.9) == pytest.approx(1.22 * 999.9)
    # Values under the cap are untouched (model's own spread preserved).
    assert headroom_capped(1100.0, 999.9) == 1100.0
    assert headroom_capped(500.0, 999.9) == 500.0


def test_headroom_cap_no_basket_is_noop():
    assert headroom_capped(1313.9, 0.0) == 1313.9
    assert headroom_capped(1313.9, None) == 1313.9


def test_qb_te_fc_cap_binds_above_trigger():
    # Allen case: WLS-blended 726 vs FC read ~538 -> capped at 1.25x FC.
    assert qb_te_fc_capped(726.2, 538.0) == pytest.approx(1.25 * 538.0)
    # Inside the band the model's own view stands.
    assert qb_te_fc_capped(600.0, 538.0) == 600.0
    assert qb_te_fc_capped(538.0, 538.0) == 538.0


def test_qb_te_fc_cap_no_fc_read_is_noop():
    assert qb_te_fc_capped(726.2, 0.0) == 726.2
    assert qb_te_fc_capped(0.0, 538.0) == 0.0


# ── scarcity curve correction (second-source QB/TE reads) ───────────────────

def test_scarcity_curve_top_nearly_intact_midtier_pulled_down():
    # The very top of the scale barely moves...
    assert scarcity_curve_correct(999.9) == pytest.approx(999.9)
    assert scarcity_curve_correct(950.0) > 930.0
    # ...while the flat mid-tier drops toward the 1QB scarcity shape:
    # DP's QB1 sat at ~0.69 of scale; corrected it prices ~0.63.
    assert scarcity_curve_correct(690.0) == pytest.approx(
        999.9 * (690.0 / 999.9) ** 1.25)
    assert scarcity_curve_correct(690.0) < 690.0
    assert scarcity_curve_correct(400.0) < 400.0


def test_scarcity_curve_monotonic_and_zero_safe():
    vals = [scarcity_curve_correct(v) for v in (0.0, 100.0, 300.0, 700.0, 999.9)]
    assert vals[0] == 0.0
    assert vals == sorted(vals)
    assert scarcity_curve_correct(None) == 0.0
