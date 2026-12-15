"""Follow-up Item 1: score-scale re-derivation after PR6.

PR6's aggregate rebalance compressed the breakout score scale (historical
rebuild season max ~95-100 -> ~68-87; rows >= 60 collapsed 29/33/15/21 ->
5/8/1/3 across the 2022-2025 rebuilds). Every consumer calibrated to the
old scale was re-derived by count-matching those rebuilds so each cutoff
admits the same cohort size on the new scale:

  consumer                                   old -> new   evidence (rows/season)
  live storage floor (builder min_score)     60  -> 38    29/33/15/21 -> 36/37/13/15
  classification anchors _ABS_TIERS elite    55  -> 36    34/37/17/25 -> 40/40/16/18
  classification anchors _ABS_TIERS strong   45  -> 33    43/44/24/29 -> 45/44/24/22
  classification anchors _ABS_TIERS moderate 35  -> 25    59/59/42/50 -> 60/63/45/41
  historical comps pool (breakout_api SQL)   45  -> 33    same count match as strong
  card/modal blend tiers (Elite/High/Mod)    60/45/30 -> 50/38/25
      surfaced-board (top-15 by blend) tier counts, old vs new:
      Elite 1/3/1/2 -> 5/7/1/3, High 12/12/9/13 -> 10/8/2/2,
      Moderate 2/0/5/0 -> 0/0/12/10, Low 0 everywhere on both scales.

The weekly engine's thresholds (e.g. BREAKOUT_SURFACED_MIN_SCORE, the
weekly modal tab tiers) are a different scale and are NOT touched.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text()
MODAL = (ROOT / "static" / "player_modal.js").read_text()
API = (ROOT / "dashboard_services" / "breakout_api.py").read_text()
CALC = (ROOT / "data_building" / "breakout_engine" /
        "calculate_breakouts_with_real_data.py").read_text()


def test_live_storage_floor_is_38():
    assert "min_score=38.0" in CALC
    assert "min_score=60.0" not in CALC


def test_abs_tiers_on_new_scale():
    import pytest
    pytest.importorskip("flask")
    from dashboard_services.breakout_api import _ABS_TIERS
    assert _ABS_TIERS == {"elite": 36.0, "strong": 33.0, "moderate": 25.0}


def test_comps_pool_threshold_is_33():
    assert "breakout_opportunity_score >= 33" in API
    assert "breakout_opportunity_score >= 45" not in API


def test_card_blend_tiers_identical_in_both_copies():
    # app.py inline card renderer
    assert "score >= 50" in APP and "tier = 'Elite'" in APP
    assert "score >= 38" in APP and "tier = 'High'" in APP
    assert "score >= 25" in APP and "tier = 'Moderate'" in APP
    assert "const isElite = score >= 50;" in APP
    # player_modal.js preseason hero (same cutoffs)
    assert "score >= 50" in MODAL and "tier = 'Elite'" in MODAL
    assert "score >= 38" in MODAL and "tier = 'High'" in MODAL
    assert "score >= 25" in MODAL and "tier = 'Moderate'" in MODAL
    # Old preseason tier lines must not survive in either copy.
    assert "score >= 60) {{ scoreColor = '#10b981'; tier = 'Elite'; }}" not in APP
    assert "score >= 60)      { tier = 'Elite';    probColor = '#10b981'; }" not in MODAL


def test_weekly_thresholds_untouched():
    # Weekly surfaced floor is a different (weekly) scale - not re-derived.
    assert "BREAKOUT_SURFACED_MIN_SCORE = 30.0" in API
    # Weekly modal tab tier (breakout_score, weekly scale) unchanged.
    assert "if (score >= 60)      { tier = 'Strong'; }" in MODAL
