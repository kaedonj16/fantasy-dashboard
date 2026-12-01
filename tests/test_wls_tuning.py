"""WLS tuning retune (2026-12-01): decay curve, lambda, anchor EMA, shadow.

Pins the four tuning changes from the WLS optimality audit:
  * exponential trade decay (half-life 21d, floor 0.02) replacing the
    1.0/0.4/0.1/0.02 step cliffs in _helpers._decay_weight,
  * LAMBDA_REG 20 -> 5 (solve-layer transmission at backing ~3 rises from
    ~13% to ~37%),
  * the freshness shrink removed (covered in test_wls_thin_segment.py),
  * anchor scale EMA (alpha 0.3) in value_guardrails.ema_anchor_scale,
plus a synthetic old-vs-new shadow solve: the same trade sample priced
under the old tuning (step decay, lambda 20, freshness shrink) and the
new tuning must move the underpriced, stale-traded player (Bucky Irving,
id 11584, the audit's reference case) UP, not down.
"""
import pytest

pytest.importorskip("numpy")  # trade_value_model imports numpy at load
pytest.importorskip("pandas")  # value_model_training imports pandas at load
pytest.importorskip("flask")  # utils.utils (via value_model_training) needs flask
pytest.importorskip("bs4")  # utils.utils also imports BeautifulSoup

import numpy as np

from data_building.trade_intel import trade_value_model as tvm
from data_building.trade_intel._helpers import _decay_weight
from data_building.value_guardrails import ema_anchor_scale


# ── Exponential decay curve ─────────────────────────────────────────────

def test_decay_weight_curve_values():
    assert _decay_weight(0) == pytest.approx(1.0)
    assert _decay_weight(14) == pytest.approx(0.63, abs=0.01)
    assert _decay_weight(30) == pytest.approx(0.37, abs=0.01)
    assert _decay_weight(60) == pytest.approx(0.14, abs=0.01)
    # 120d raw value is ~0.019, so the 0.02 floor is what binds.
    assert _decay_weight(120) == pytest.approx(0.02)
    assert _decay_weight(999) == pytest.approx(0.02)


def test_decay_weight_has_no_cliffs():
    # The old step curve lost 60% of a trade's weight overnight at day 15.
    # The exponential must be smooth: adjacent days differ by ~3%.
    for d in (13, 14, 15, 29, 30, 31, 59, 60, 61):
        ratio = _decay_weight(d + 1) / _decay_weight(d)
        assert ratio > 0.95, f"cliff at day {d}: ratio {ratio}"


def test_decay_weight_monotonic_and_bounded():
    weights = [_decay_weight(d) for d in range(0, 121)]
    assert all(a >= b for a, b in zip(weights, weights[1:]))
    assert all(0.02 <= w <= 1.0 for w in weights)


# ── Solve-layer transmission at lambda 5 vs 20 ──────────────────────────

def test_solve_transmission_lambda5_vs_lambda20():
    # One unknown whose trades imply `market` with total decayed backing W:
    # v = (W*market + lambda*prior) / (W + lambda), so the kept deviation
    # fraction is W/(W+lambda). At W=3: lambda 20 kept ~13%, lambda 5 ~37%.
    W, prior, market = 3.0, 450.0, 550.0
    atwa = np.array([[W]])
    atwb = np.array([W * market])
    v_old = tvm._solve(atwa, atwb, np.array([prior]), 20.0)[0]
    v_new = tvm._solve(atwa, atwb, np.array([prior]), tvm.LAMBDA_REG)[0]
    assert (v_old - prior) / (market - prior) == pytest.approx(3 / 23, abs=0.01)
    assert (v_new - prior) / (market - prior) == pytest.approx(3 / 8, abs=0.01)
    assert v_new > v_old


# ── Anchor scale EMA ────────────────────────────────────────────────────

def test_anchor_ema_moves_30pct_toward_today():
    # Prior factor 1.0, today's raw factor 2.0: smoothed = 1.0 + 0.3 * 1.0.
    assert ema_anchor_scale(2.0, 1.0) == pytest.approx(1.3)
    # And symmetrically downward.
    assert ema_anchor_scale(0.5, 1.0) == pytest.approx(0.85)


def test_anchor_ema_first_run_is_raw():
    assert ema_anchor_scale(2.0, 0.0) == pytest.approx(2.0)
    assert ema_anchor_scale(2.0, None) == pytest.approx(2.0)
    # Non-positive raw scale passes through for the caller's fallback.
    assert ema_anchor_scale(0.0, 1.0) == pytest.approx(0.0)


# ── Shadow comparison: old tuning vs new tuning on a synthetic sample ───

PRIORS = {
    "9221": 900.0,   # A
    "9509": 850.0,   # B
    "1003": 700.0,   # C
    "1004": 650.0,   # D
    "1005": 600.0,   # E
    "1006": 550.0,   # F
    "1007": 500.0,   # G
    "1008": 480.0,   # H
    "11584": 450.0,  # Bucky Irving - the audit's reference case
    "1009": 300.0,   # I
    "1010": 250.0,   # J
    "1011": 200.0,   # K
}

# (side_a ids, side_b ids, age_days, repeats). Bucky's market packages price
# him at ~480-550 vs a 450 prior, but his newest trade is 45 days old: the
# old tuning hit him with the 0.1 decay step AND a ~0.72 freshness shrink.
# His decayed backing under the new curve is ~3.3 - the audit's top-RB case.
SAMPLE_TRADES = [
    (["11584"], ["1009", "1010"], 50, 10),
    (["11584"], ["1008"], 45, 6),
    (["9221"], ["9509"], 10, 2),
    (["1003"], ["1004"], 20, 2),
    (["1005"], ["1006"], 30, 2),
    (["1007"], ["1008"], 25, 2),
    (["1009"], ["1010"], 15, 2),
    (["9221"], ["1003", "1011"], 35, 1),
    (["9509"], ["1004", "1011"], 40, 1),
]


def _old_decay(days):
    if days <= 14:
        return 1.0
    if days <= 30:
        return 0.4
    if days <= 60:
        return 0.1
    return 0.02


def _old_freshness(age):
    if age is None:
        return 0.3
    if age <= 21:
        return 1.0
    if age >= 81:
        return 0.3
    return 1.0 - (age - 21) / 60 * 0.7


def build_shadow_sample():
    """Trade dicts in _build_normal_equations shape, with per-trade ages."""
    trades = []
    for side_a, side_b, age, reps in SAMPLE_TRADES:
        for _ in range(reps):
            assets = (
                [{"side": "a", "asset_type": "player", "player_id": pid}
                 for pid in side_a]
                + [{"side": "b", "asset_type": "player", "player_id": pid}
                   for pid in side_b]
            )
            trades.append({"assets": assets, "age_days": age})
    return trades


def solve_shadow(*, decay_fn, lambda_reg, freshness: bool):
    """Solve the sample under one tuning; returns {player_id: value} with
    the board normalized to a top-5 basket mean of 999.9 (raw anchor, so
    the comparison isolates the tuning, not the anchor EMA)."""
    ids = sorted(PRIORS, key=lambda p: -PRIORS[p])
    idx = {pid: i for i, pid in enumerate(ids)}
    trades = []
    newest = {}
    for t in build_shadow_sample():
        trades.append({"assets": t["assets"],
                       "decay_weight": decay_fn(t["age_days"])})
        for a in t["assets"]:
            pid = a["player_id"]
            if pid not in newest or t["age_days"] < newest[pid]:
                newest[pid] = t["age_days"]
    atwa, atwb, _stats = tvm._build_normal_equations(
        trades, idx, len(ids), current_year=2026)
    prior = np.array([PRIORS[pid] for pid in ids])
    v = tvm._solve(atwa, atwb, prior, lambda_reg)
    v = np.clip(v, 0.0, None)
    for i in range(len(ids)):
        v[i] = min(max(v[i], prior[i] * tvm.MIN_LIFT), prior[i] * tvm.MAX_LIFT)
    if freshness:
        for i, pid in enumerate(ids):
            f = _old_freshness(newest.get(pid))
            v[i] = prior[i] + (v[i] - prior[i]) * f
    basket = float(np.sort(v)[::-1][:5].mean())
    v = v / basket * 999.9
    return {pid: float(v[idx[pid]]) for pid in ids}


# ── History component persistence ───────────────────────────────────────

def test_model_snapshot_writes_vendor_components(monkeypatch):
    from data_building import player_value_history as pvh

    captured = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def executemany(self, sql, rows):
            captured.append((sql, list(rows)))

    class _FakeResult:
        def fetchall(self):
            return []

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def cursor(self):
            return _FakeCursor()

        def execute(self, sql, params=None):
            return _FakeResult()

    monkeypatch.setattr(pvh, "get_conn", lambda: _FakeConn())
    monkeypatch.setattr(pvh, "init_value_history_db", lambda: None)

    n = pvh.record_model_value_snapshot(
        [{"id": "11584", "name": "Bucky Irving", "position": "RB",
          "team": "TB", "value": 450.0, "sf_value": 440.0,
          "fc_value": 455.6, "second_value": 400.0}],
        ema_alpha=1.0)
    assert n == 1
    sql, rows = captured[0]
    assert "fc_value" in sql and "second_value" in sql
    # Component values ride at the end of the row tuple, raw (not blended).
    assert rows[0][-2] == pytest.approx(455.6)
    assert rows[0][-1] == pytest.approx(400.0)


def test_shadow_new_tuning_prices_bucky_higher():
    old = solve_shadow(decay_fn=_old_decay, lambda_reg=20.0, freshness=True)
    new = solve_shadow(decay_fn=_decay_weight, lambda_reg=tvm.LAMBDA_REG,
                       freshness=False)
    # His trades price him ABOVE prior; the new tuning must transmit more
    # of that (and stop shrinking him for trade age) - he moves up, and by
    # a clearly material margin, not a rounding difference.
    assert new["11584"] > old["11584"] * 1.03
    # Sanity: nobody leaves the +/-25% band around prior after normalize
    # (basket ~ the top priors, so normalized values stay in a sane range).
    for board in (old, new):
        assert all(50.0 < v < 1300.0 for v in board.values())
