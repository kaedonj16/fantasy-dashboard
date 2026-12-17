"""Superflex prior, Option A (2026-12-16): same board as 1QB.

The SF prior is the player's own 1QB market blend multiplied by a
per-position factor measured each run from FantasyCalc's SF/1QB
boards. The old SF prior blended the KTC-Superflex / DP-2QB boards,
whose independent non-QB order imported positional flips between the
two formats that were never intended (the SF boards were adopted
only for the QB premium; FC's own SF board turned out to be its 1QB
board times a per-position scalar).
"""
import csv
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")
pytest.importorskip("requests")
pytest.importorskip("bs4")
pytest.importorskip("flask")

from data_building import value_model_training as vmt


def _raw(entries):
    """entries: list of (pid, position, value) -> the raw-map shape."""
    return {pid: (pos, float(val)) for pid, pos, val in entries}


def _synthetic_fc_boards():
    """FC-like boards: SF = 1QB x a per-position scalar, plus noise."""
    base = [
        ("q1", "QB", 6000), ("q2", "QB", 5000), ("q3", "QB", 4000),
        ("q4", "QB", 3000),
        ("r1", "RB", 9000), ("r2", "RB", 8000), ("r3", "RB", 7000),
        ("r4", "RB", 6000),
        ("w1", "WR", 9500), ("w2", "WR", 8500), ("w3", "WR", 7500),
        ("w4", "WR", 6500),
        ("t1", "TE", 7000), ("t2", "TE", 6000), ("t3", "TE", 5000),
        ("t4", "TE", 4000),
    ]
    scalars = {"QB": 2.0, "RB": 0.9, "WR": 1.0, "TE": 1.1}
    sf = [(pid, pos, val * scalars[pos]) for pid, pos, val in base]
    # One wild outlier pair: the median must shrug it off.
    sf.append(("rX", "RB", 100))
    base.append(("rX", "RB", 9000))
    return _raw(base), _raw(sf), scalars


# ---------------------------------------------------------------
# 1. Non-QB within-position order is the 1QB order, by construction
# ---------------------------------------------------------------

def test_sf_prior_preserves_within_position_order():
    factors = {"QB": 1.85, "RB": 0.91, "WR": 0.99, "TE": 1.08}
    blends = {
        "RB": [1000.0, 850.0, 851.0, 400.0, 399.0, 12.0],
        "WR": [990.0, 800.0, 799.0, 500.0, 250.0, 249.0],
        "TE": [700.0, 650.0, 300.0, 299.0, 100.0, 50.0],
        "QB": [600.0, 590.0, 300.0, 200.0, 100.0, 90.0],
    }
    for pos, values in blends.items():
        sf_values = [vmt.sf_prior_value(v, pos, factors) for v in values]
        order_1qb = sorted(range(len(values)), key=lambda i: -values[i])
        order_sf = sorted(range(len(values)), key=lambda i: -sf_values[i])
        assert order_sf == order_1qb


# ---------------------------------------------------------------
# 2. Factors are measured from that run's FC inputs
# ---------------------------------------------------------------

def test_factors_come_from_fc_inputs():
    fc_1qb, fc_sf, scalars = _synthetic_fc_boards()
    factors = vmt.fc_sf_position_factors(fc_1qb, fc_sf)
    for pos, expected in scalars.items():
        assert factors[pos] == pytest.approx(expected, abs=0.02)


def test_factors_on_stored_snapshot_match_investigation():
    data = Path(__file__).resolve().parent.parent / "data"
    p1, p2 = data / "fantasycalc_api_values.csv", data / "fantasycalc_sf_api_values.csv"
    if not (p1.exists() and p2.exists()):
        pytest.skip("stored FC snapshots not present")

    def _load(path):
        out = {}
        for row in csv.DictReader(path.open()):
            try:
                val = float(row.get("value") or 0)
            except ValueError:
                continue
            if row.get("sleeper_id") and val > 0:
                out[row["sleeper_id"]] = (row.get("position"), val)
        return out

    factors = vmt.fc_sf_position_factors(_load(p1), _load(p2))
    assert factors["QB"] == pytest.approx(1.85, abs=0.05)
    assert factors["RB"] == pytest.approx(0.91, abs=0.05)
    assert factors["WR"] == pytest.approx(0.99, abs=0.05)
    assert factors["TE"] == pytest.approx(1.08, abs=0.05)


# ---------------------------------------------------------------
# 3. QBs still carry roughly the FC premium
# ---------------------------------------------------------------

def test_qb_sf_value_carries_fc_premium():
    fc_1qb, fc_sf, _ = _synthetic_fc_boards()
    factors = vmt.fc_sf_position_factors(fc_1qb, fc_sf)
    blend, _sec = vmt.market_blend_value(800.0, 600.0, 0.0,
                                         dp_weight=0.20, position="QB")
    sf = vmt.sf_prior_value(blend, "QB", factors)
    assert sf == pytest.approx(blend * 2.0, rel=0.05)
    assert sf > blend  # the premium survives


# ---------------------------------------------------------------
# 4. Missing FC SF data falls back safely
# ---------------------------------------------------------------

def test_missing_sf_data_falls_back_to_factor_one():
    # No SF board at all: no factors, no crash, values pass through.
    assert vmt.fc_sf_position_factors(_raw([("a", "RB", 100)]), {}) == {}
    assert vmt.sf_prior_value(500.0, "RB", {}) == pytest.approx(500.0)
    # A position with too few paired players gets no factor either.
    fc_1qb = _raw([("a", "TE", 100), ("b", "TE", 90)])
    fc_sf = _raw([("a", "TE", 110), ("b", "TE", 99)])
    factors = vmt.fc_sf_position_factors(fc_1qb, fc_sf)
    assert "TE" not in factors
    assert vmt.sf_prior_value(500.0, "TE", factors) == pytest.approx(500.0)
    # Zero / missing blends stay zero, never invented.
    assert vmt.sf_prior_value(0.0, "QB", {"QB": 1.85}) == 0.0


# ---------------------------------------------------------------
# 5. The 1QB blend itself is untouched
# ---------------------------------------------------------------

def test_1qb_blend_unchanged():
    # FC 0.40 + second source 0.20, renormalized (legacy formula).
    blended, sec = vmt.market_blend_value(800.0, 300.0, 0.0, dp_weight=0.20)
    assert sec == 300.0
    assert blended == pytest.approx((0.40 * 800.0 + 0.20 * 300.0) / 0.60)
    blended_dp, _ = vmt.market_blend_value(800.0, 0.0, 300.0, dp_weight=0.20)
    assert blended_dp == pytest.approx((0.40 * 800.0 + 0.20 * 300.0) / 0.60)
    assert vmt.market_blend_value(0.0, 0.0, 0.0, dp_weight=0.20) == (0.0, 0.0)
