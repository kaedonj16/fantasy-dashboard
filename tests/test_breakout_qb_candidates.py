"""Item 2 (follow-up batch): QB candidate-row grading harness + QB snap scale.

QBs never reach the surfaced board in historical rebuilds, so board-based
backtests grade zero QB projections. The harness grades ALL QB candidate
rows; the QB snap-scale recalibration (252 -> 335) is pinned so a future
"fit" cannot silently restore the chronic QB under-projection.
"""
import pytest

pytest.importorskip("pandas")

from data_building.breakout_engine import backtest_qb_candidates as qb_bt
from data_building.breakout_engine.multitask_predictions import (
    _SNAP_PPR_SCALE,
    _estimate_season_ppr,
)


def test_qb_snap_scale_recalibrated():
    # Measured PPR per 1.0 snap share (usage_rows, >=10 games, >=70% snaps):
    # ~300 in 2022, ~335 in 2025. 252 priced a full-snap QB at ~16 PPG
    # before discounts and under-projected every QB cohort.
    assert _SNAP_PPR_SCALE["QB"] == 335.0


def test_qb_full_snap_projection_is_starting_qb_scale():
    # A full-time starter (98% snaps) should project at starting-QB scale,
    # not the ~13-14 PPG the 252 scale produced after uplift.
    ppr = _estimate_season_ppr("QB", {"snap_share": 0.98}, None, None)
    assert ppr / 17 >= 19.0  # 0.98 * 335 * 1.08 = 354.6 PPR


def test_qb_pass_attempt_fallback_still_works():
    # No snap data: estimate snaps from prior pass attempts (~580 = full-time).
    ppr = _estimate_season_ppr("QB", {}, None, {"pass_attempts": 580})
    assert ppr / 17 >= 19.0


def test_grade_qb_candidates_summarizes_all_rows(tmp_path):
    import json

    scores = [
        {"player_id": "1", "player_name": "Starter", "position": "QB",
         "season": 2025, "season1_ppr": 340.0, "prev_ppr_ppg": 15.0,
         "hit_probability": 0.30},
        {"player_id": "2", "player_name": "Backup", "position": "QB",
         "season": 2025, "season1_ppr": 17.0, "prev_ppr_ppg": 2.0,
         "hit_probability": 0.05},
        {"player_id": "3", "player_name": "Wideout", "position": "WR",
         "season": 2025, "season1_ppr": 200.0, "prev_ppr_ppg": 10.0,
         "hit_probability": 0.20},
    ]
    (tmp_path / "breakout_scores_2024.json").write_text(json.dumps(scores))
    usage_dir = tmp_path / "usage"
    usage_dir.mkdir()
    usage = [
        {"player_id": "1", "usage": {"games": 17, "ppr_ppg": 18.0}},
        {"player_id": "2", "usage": {"games": 3, "ppr_ppg": 1.0}},
        {"player_id": "3", "usage": {"games": 17, "ppr_ppg": 12.0}},
    ]
    (usage_dir / "usage_rows_2025.json").write_text(json.dumps(usage))

    res = qb_bt.grade_qb_candidates(str(tmp_path), [2024], str(usage_dir))
    pooled = res["pooled"]
    # Only the two QB rows are graded; the WR row is ignored.
    assert pooled["all"]["n"] == 2
    # bias = mean((20-18), (1-1)) = +1.0
    assert pooled["all"]["bias"] == 1.0
    # Starter subset: only the starter (prior >= 7, pred >= 5).
    assert pooled["starter"]["n"] == 1
    # Hit definition: starter outcome 18.0 >= 15.0*1.15 = 17.25, >= 10 games.
    assert pooled["calibration"]["actual_hit_rate"] == 0.5
