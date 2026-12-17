"""Move-cap event breaker + joint-format clamp (2026-12-16, WLS audit).

Three changes under test:
  1. Event breaker (value_guardrails.breaker_cap): the 10%/day cap rises
     to 50% on a hard signal — IR / season-ending designation or an NFL
     team change (resolved by the caller), or native trade backing >= 10
     with a fresh native trade and direction agreement across the vendor
     blend and both format solves.
  2. Joint-format clamp (value_guardrails.joint_clamp_pair, used by the
     model board and by the WLS pick writer): when either format's move
     exceeds the cap, BOTH formats scale by the same factor, so the clamp
     cannot manufacture a 1QB-vs-SF flip.
  3. Single clamp: the WLS player writers no longer clamp at all — the
     model board clamp is the only one, so a move is never capped twice.
"""
import json
from contextlib import contextmanager

import pytest

from data_building.value_guardrails import (
    BREAKER_MOVE_CAP,
    breaker_cap,
    joint_clamp_pair,
    move_directions_agree,
)

BASE = 0.10


# ── 1. Breaker: hard signals ─────────────────────────────────────────────

def test_breaker_fires_on_hard_signal():
    assert breaker_cap(BASE, hard_signal=True) == pytest.approx(BREAKER_MOVE_CAP)


def test_breaker_fires_on_trade_evidence_signal():
    assert breaker_cap(
        BASE, native_backing=10.0, newest_trade_age_days=14,
        directions_agree=True) == pytest.approx(BREAKER_MOVE_CAP)
    assert breaker_cap(
        BASE, native_backing=25.0, newest_trade_age_days=0,
        directions_agree=True) == pytest.approx(BREAKER_MOVE_CAP)


def test_breaker_does_not_fire_on_ordinary_moves():
    # No signal at all.
    assert breaker_cap(BASE) == pytest.approx(BASE)
    # Backing too thin.
    assert breaker_cap(
        BASE, native_backing=9.9, newest_trade_age_days=3,
        directions_agree=True) == pytest.approx(BASE)
    # Newest native trade too old.
    assert breaker_cap(
        BASE, native_backing=12.0, newest_trade_age_days=15,
        directions_agree=True) == pytest.approx(BASE)
    # No dated native trade.
    assert breaker_cap(
        BASE, native_backing=12.0, newest_trade_age_days=None,
        directions_agree=True) == pytest.approx(BASE)
    # Vendor blend and solves disagree on direction.
    assert breaker_cap(
        BASE, native_backing=12.0, newest_trade_age_days=3,
        directions_agree=False) == pytest.approx(BASE)


def test_breaker_never_lowers_a_reset_cap():
    # VALUE_MOVE_CAP_OVERRIDE=50 (hard reset) must stay unclamped.
    assert breaker_cap(50.0, hard_signal=True) == pytest.approx(50.0)
    assert breaker_cap(50.0, native_backing=20.0, newest_trade_age_days=1,
                       directions_agree=True) == pytest.approx(50.0)


def test_move_directions_agree():
    assert move_directions_agree(5.0, 1.0, 9.0, 2.0)
    assert move_directions_agree(-5.0, -1.0, -9.0)
    assert not move_directions_agree(5.0, -1.0, 9.0)
    assert not move_directions_agree(5.0, 0.0, 9.0)
    assert not move_directions_agree()
    # None deltas are ignored (a missing source abstains, it does not veto).
    assert move_directions_agree(None, 5.0)


def test_ir_loader_picks_only_ir_and_season_ending(monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("flask")
    pytest.importorskip("bs4")
    from data_building import value_model_training as vmt
    import dashboard_services.injury_return as injury_return

    monkeypatch.setattr(injury_return, "_load_disk", lambda allow_stale=False: {
        "1": {"status": "Injured Reserve"},
        "2": {"status": "Out"},
        "3": {"status": "Questionable"},
        "4": {"status": "Season-ending injury"},
    })
    assert vmt._load_ir_pids() == {"1", "4"}


# ── 2. Joint-format clamp ────────────────────────────────────────────────

def test_joint_clamp_scales_both_formats_by_same_factor():
    # 1QB wants +30%, SF only +2%: the 1QB move binds, so BOTH moves are
    # scaled by 1/3 — 1QB lands at +10%, SF at +0.67%, identical fractions
    # of their uncapped moves.
    n1, nsf = joint_clamp_pair(130.0, 100.0, 102.0, 100.0, BASE)
    assert n1 == pytest.approx(110.0)
    assert nsf == pytest.approx(100.0 + 2.0 / 3.0)
    assert (n1 / 100.0 - 1) / 0.30 == pytest.approx((nsf / 100.0 - 1) / 0.02)


def test_joint_clamp_leaves_in_band_moves_alone():
    assert joint_clamp_pair(105.0, 100.0, 95.0, 100.0, BASE) == (105.0, 95.0)


def test_joint_clamp_cannot_flip_a_pair_between_formats():
    # A and B start at the same cross-format ratio (SF = 2x 1QB for both)
    # and their uncapped moves differ per format for B (+20% 1QB, +12%
    # SF) — the setup where an independent per-format clamp treats the
    # two formats differently and can leave a pair ordered one way in
    # 1QB and the other way in SF. The joint clamp applies ONE applied
    # fraction per player across formats, so whatever order (or tie) it
    # produces is the same in both formats.
    a1, asf = joint_clamp_pair(130.0, 100.0, 260.0, 200.0, BASE)
    b1, bsf = joint_clamp_pair(120.0, 100.0, 224.0, 200.0, BASE)
    # A's uncapped moves are equal (+30% both), so its applied move is
    # +10% in both. B's uncapped moves are +20% / +12%: one factor (0.5)
    # scales both, landing at +10% / +6% — the SF/1QB move ratio B's own
    # solve produced is preserved instead of being clamped independently.
    assert a1 == pytest.approx(110.0) and asf == pytest.approx(220.0)
    assert b1 == pytest.approx(110.0) and bsf == pytest.approx(212.0)
    # No reversal: uncapped, A was ahead of B in both formats; after the
    # joint clamp A is ahead or tied in both — never behind in one.
    assert not ((a1 > b1) and (asf < bsf))
    assert not ((a1 < b1) and (asf > bsf))


def test_joint_clamp_missing_history_is_noop():
    assert joint_clamp_pair(500.0, None, 500.0, 100.0, BASE) == (500.0, 500.0)
    assert joint_clamp_pair(500.0, 0.0, 500.0, 100.0, BASE) == (500.0, 500.0)


# ── 3. Single clamp: WLS player writes pass through unclamped ───────────

class _FakeConn:
    def __init__(self):
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return self

    def fetchall(self):
        return []


def test_write_calibrated_no_longer_clamps(monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("flask")
    pytest.importorskip("bs4")
    from data_building.trade_intel import trade_value_model as tvm

    fake = _FakeConn()

    @contextmanager
    def fake_wls_conn():
        yield fake

    monkeypatch.setattr(tvm, "_wls_conn", fake_wls_conn)
    rows = [{
        "player_id": "p1",
        "calibrated_value_1qb": 130.0,   # +30% vs any plausible yesterday
        "calibrated_value_sf": 60.0,     # -40%
        "calibration_weight": 0.5,
        "calibration_source": "trade_wls",
        "calibration_backing": 3.0,
        "calibration_backing_sf": 2.0,
        "calibration_backing_native": 12.0,
        "calibration_backing_native_sf": 11.0,
        "newest_trade_age_days": 3.0,
    }]
    assert tvm._write_calibrated(rows, league_size=10) == 1
    updates = [p for s, p in fake.calls if "UPDATE player_values" in s]
    assert len(updates) == 1
    # Raw solve values written verbatim: the board clamp is now the only
    # clamp, so this +30% move will be capped exactly once, downstream.
    assert updates[0]["v1"] == 130.0
    assert updates[0]["vsf"] == 60.0
    # Native backing persisted for the board's event breaker.
    assert updates[0]["calibration_backing_native"] == 12.0
    assert updates[0]["calibration_backing_native_sf"] == 11.0


def test_single_clamp_end_to_end_ten_percent_move_passes_once():
    # A +30% uncapped move through the (now single) board clamp lands at
    # exactly +10% in both formats — under the old stack the WLS clamp
    # first cut it to +10% against the calibrated baseline and the board
    # clamp could cut it again against the board baseline.
    n1, nsf = joint_clamp_pair(130.0, 100.0, 130.0, 100.0, BASE)
    assert n1 == pytest.approx(110.0)
    assert nsf == pytest.approx(110.0)


# ── Pick clamp: joint across formats + scale-change exemption ──────────

def _write_picks(monkeypatch, tmp_path, prev, new_1qb, new_sf):
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("flask")
    pytest.importorskip("bs4")
    from data_building.trade_intel import trade_value_model as tvm

    if prev is not None:
        (tmp_path / "pick_values_wls_latest.json").write_text(
            json.dumps(prev), encoding="utf-8")
    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", BASE)
    tvm._write_pick_values(new_1qb, new_sf)
    return json.loads(
        (tmp_path / "pick_values_wls_latest.json").read_text(encoding="utf-8"))


def test_pick_clamp_is_joint_across_formats(monkeypatch, tmp_path):
    prev = {"date": "2026-12-15",
            "1qb": {"2027_1_mid": 100.0}, "sf": {"2027_1_mid": 100.0}}
    out = _write_picks(monkeypatch, tmp_path, prev,
                       {"2027_1_mid": 130.0}, {"2027_1_mid": 102.0})
    # Same joint math as players: 1QB binds, both scale by 1/3.
    assert out["1qb"]["2027_1_mid"] == pytest.approx(110.0)
    assert out["sf"]["2027_1_mid"] == pytest.approx(100.67)


def test_pick_scale_change_is_exempt_from_clamp(monkeypatch, tmp_path):
    keys = ["2027_1_early", "2027_1_mid", "2027_1_late",
            "2027_2_early", "2027_2_mid"]
    prev = {"date": "2026-12-15",
            "1qb": {k: 100.0 for k in keys}, "sf": {k: 100.0 for k in keys}}
    new = {k: 130.0 for k in keys}  # uniform +30% table rescale
    out = _write_picks(monkeypatch, tmp_path, prev, new, dict(new))
    assert all(out["1qb"][k] == 130.0 for k in keys)
    assert all(out["sf"][k] == 130.0 for k in keys)


def test_pick_mixed_moves_are_not_exempt(monkeypatch, tmp_path):
    keys = ["2027_1_early", "2027_1_mid", "2027_1_late",
            "2027_2_early", "2027_2_mid"]
    prev = {"date": "2026-12-15",
            "1qb": {k: 100.0 for k in keys}, "sf": {k: 100.0 for k in keys}}
    new_1qb = {"2027_1_early": 130.0, "2027_1_mid": 130.0,
               "2027_1_late": 70.0, "2027_2_early": 100.0,
               "2027_2_mid": 130.0}
    out = _write_picks(monkeypatch, tmp_path, prev, new_1qb, dict(new_1qb))
    # Not a uniform scale change: every key stays within ±10% of prev.
    assert all(90.0 <= out["1qb"][k] <= 110.0 for k in keys)
    assert out["1qb"]["2027_1_late"] == pytest.approx(90.0)
