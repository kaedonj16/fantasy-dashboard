"""Round 3: the projected-usage competition reduction double-charged
baseline-dominant ARRIVALS. An arrival's vacated-work credit is a
CONTESTED share whose competitor claims are the new room's occupants -
and the reduction then scaled his whole projection, imported prior
baseline included, by the tier those same occupants earned. On Kenneth
Walker III's 2025 build, incumbent threat 1.17 (Hunt/Smith/CEH) triggered
the 35% RB tier against (221 imported carries + 101.9 contested credit)
and projected 217.8 carries - fewer than the season he had just played.
Fix: an arrival's projected usage is floored at his (H2-blended) prior
baseline. The tier can still eat the entire contested credit; it cannot
project an arrival below the role he already held. Credit-dominant
arrivals and all non-arrivals keep the legacy result exactly."""
import pytest

bhs = pytest.importorskip("data_building.breakout_engine.build_historical_scores")
_compute_projected_usage = bhs._compute_projected_usage


def _threat(name, score, change_type):
    return {"name": name, "threat_score": score, "change_type": change_type}


INCUMBENTS = [
    _threat("Kareem Hunt", 0.658, "incumbent"),
    _threat("Brashard Smith", 0.297, "incumbent"),
    _threat("Clyde Edwards-Helaire", 0.219, "incumbent"),
]


def _walker_like(threats, is_arrival=True):
    prev = {"targets": 36, "carries": 221, "snap_share": 0.45}
    details = {
        "opportunity_opened": {
            "vacated_targets": 40, "vacated_carries": 233,
            "share_targets": 17.5, "share_carries": 101.9,
            "vacated_snap_share": 0.491,
        },
        "competition_added_penalty": {"threats_added": threats},
    }
    return _compute_projected_usage(
        "RB", prev, details, team="KC", is_arrival=is_arrival)


def test_arrival_floored_at_proven_baseline():
    out = _walker_like(INCUMBENTS)
    # Legacy: (221 + 101.9) * 0.65 = 209.9 carries, (36 + 17.5) * 0.65 =
    # 34.8 targets - both below the prior baseline. Floored at baseline.
    assert out["carries"] == pytest.approx(221)
    assert out["targets"] == pytest.approx(36)
    assert out["snap_share"] == pytest.approx(0.45)


def test_credit_dominant_arrival_legacy_result_preserved():
    # Gibson shape: modest baseline, credit nearly as large. Where the
    # scaled projection stays above the baseline (carries), the result is
    # the legacy one; the floor binds only field-by-field where the cut
    # would push him below what he already proved (targets).
    prev = {"targets": 67, "carries": 82, "snap_share": 0.30}
    details = {
        "opportunity_opened": {
            "vacated_targets": 70, "vacated_carries": 208,
            "share_targets": 24.3, "share_carries": 72.2,
            "vacated_snap_share": 0.20,
        },
        "competition_added_penalty": {"threats_added": [
            _threat("Rhamondre Stevenson", 0.799, "incumbent"),
            _threat("Kevin Harris", 0.108, "incumbent"),
        ]},
    }
    out = _compute_projected_usage("RB", prev, details, team="NE",
                                   is_arrival=True)
    assert out["carries"] == pytest.approx((82 + 72.2) * 0.65)
    # The floor is per-field: his scaled targets (91.3 * 0.65 = 59.3) fall
    # below his 67-target baseline, so targets floor at 67 while carries
    # (100.2, above the 82 baseline) keep the legacy scaled value.
    assert out["targets"] == pytest.approx(67)


def test_stayer_gets_no_floor():
    out = _walker_like([_threat("Challenger", 0.60, "free_agency")],
                       is_arrival=False)
    # Identical numbers as a stayer: legacy whole-projection cut, even
    # though it lands below his prior baseline - his baseline is this
    # room's role and the new threat genuinely splits it.
    assert out["carries"] == pytest.approx((221 + 101.9) * 0.65)


def test_qb_arrival_above_floor_unchanged():
    # Lock shape: arriving QB behind an incumbent. His scaled snap share
    # (0.246) stays above his prior snap (0.10), so the floor is a no-op
    # and the backup-tier cut applies in full, as before.
    prev = {"targets": 0, "carries": 10, "snap_share": 0.10}
    details = {
        "opportunity_opened": {"share_targets": 0, "share_carries": 0,
                               "vacated_snap_share": 0.80},
        "competition_added_penalty": {"threats_added": [
            _threat("Incumbent QB", 0.459, "incumbent"),
            _threat("Traded QB", 0.274, "trade"),
        ]},
    }
    out = _compute_projected_usage("QB", prev, details, team="NYG",
                                   is_arrival=True)
    assert out["snap_share"] == pytest.approx((0.10 + 0.80 * 0.90) * 0.30)
