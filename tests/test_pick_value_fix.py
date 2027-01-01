"""Focused tests for the December 2026 pick-value fix.

Three defects, one per section:

(a) Dead picks: picks from the current NFL season or earlier belong to
    a completed draft (FantasyCalc lists zero 2026 picks), yet the
    history snapshot, the movers board and the model build all kept
    carrying them. The shared cutoff lives in dashboard_services.picks
    (is_dead_pick / pick_id_year) and is applied by
    player_value_history's snapshot + movers filters.

(b) Unbanded, unclamped pick writes: the WLS solve banded player
    outputs to ±25% of prior and clamped calibrated player writes, but
    picks were "let trade data determine the value freely" and
    _write_pick_values wrote the pick file raw — and that file feeds
    back as the next run's prior, so 1QB bucket picks compounded
    ~+19%/day for a week (2027 1st Mid 311.6 -> 1126.5). Picks with a
    real external prior are now banded the same way, and pick writes
    are clamped to ±DAILY_MOVE_CAP vs the previous file.

(c) Self-prior: trade_value_model asks load_pick_value_table for
    use_wls_overlay=False ("must bypass WLS overlay to avoid using our
    own previous output as prior"), but picks.py swallowed the kwarg
    and returned the WLS file anyway. It is now honored.

(d) Unmonotone bucket values: the WLS solve, the (b) re-band and the
model_values override each police only their own slice, so the served
table carried bucket inversions none of them could see (early 1sts
inverted by year, early 2nds flat by year, a 2029 early 4th above
every early 3rd, 5ths priced like 3rds). The built table now passes
through _enforce_bucket_monotonicity: cross-year caps per
(round, bucket) and cross-round caps per (year, bucket), bucket
entries only. The cross-year pass steps STRICTLY down (Kaedon
ruling, 2026-12-21): within a (round, bucket) a later year is never
the same price as the year before -- 2% off the adjusted earlier
year, floored at 0.1 so deep-round dust still separates.

Plus the companion restate script (restate_pick_value_history.py),
tested against a fake connection mirroring the real psycopg3 API
(Connection.execute / cursor().executemany — Connection has no
executemany in psycopg3), same pattern as test_restate_value_history.py.

DB-free seams only: the pure helpers, and DATA_DIR pointed at tmp_path
(the pattern from test_am_players_dedup_fixes.py).
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import date

import pytest

pytest.importorskip("pandas")  # trade_value_model -> value_model_training chain
pytest.importorskip("numpy")

import dashboard_services.picks as picks
from dashboard_services.picks import is_dead_pick, pick_id_year


# ── (a) Dead-pick cutoff ────────────────────────────────────────────────────

def test_pick_id_year_parses_pick_ids_only():
    assert pick_id_year("2027_1_mid") == 2027
    assert pick_id_year("2026_1_01") == 2026
    assert pick_id_year("2028_2") == 2028
    # Real player ids (Sleeper numerics) are not picks.
    assert pick_id_year("9221") is None
    assert pick_id_year("") is None
    assert pick_id_year(None) is None


def test_is_dead_pick_uses_season_cutoff():
    # 2026 season underway: the 2026 draft already happened.
    assert is_dead_pick("2026_1_01", cutoff_year=2026) is True
    assert is_dead_pick("2025_2_mid", cutoff_year=2026) is True
    assert is_dead_pick("2026_3_late", cutoff_year=2026) is True
    # Future drafts are live assets.
    assert is_dead_pick("2027_1_mid", cutoff_year=2026) is False
    assert is_dead_pick("2028_1_early", cutoff_year=2026) is False
    # Players are never dead picks.
    assert is_dead_pick("9221", cutoff_year=2026) is False


def test_snapshot_rows_drop_dead_picks_keep_future_and_players():
    from data_building.player_value_history import _live_snapshot_rows

    rows = [{"pid": "2026_1_01"}, {"pid": "2026_2_mid"},
            {"pid": "2027_1_mid"}, {"pid": "9221"}]
    kept = _live_snapshot_rows(rows, cutoff_year=2026)
    assert [r["pid"] for r in kept] == ["2027_1_mid", "9221"]


def test_movers_drop_dead_picks_keep_future_and_players():
    from data_building.player_value_history import _drop_dead_pick_movers

    movers = [{"player_id": "2026_1_06", "delta": 656.1},
              {"player_id": "2027_1_mid", "delta": 814.9},
              {"player_id": "9221", "delta": -161.8}]
    kept = _drop_dead_pick_movers(movers, cutoff_year=2026)
    assert [m["player_id"] for m in kept] == ["2027_1_mid", "9221"]


# ── (b) Band + clamp in the trade WLS ───────────────────────────────────────

def test_band_pick_values_bands_real_prior_picks():
    import numpy as np

    from data_building.trade_intel.trade_value_model import _band_pick_values

    out = _band_pick_values(
        values=[1000.0, 10.0, 300.0],
        priors=[300.0, 300.0, 300.0],
        has_real_prior=[True, True, True],
        min_lift=0.75, max_lift=1.25,
    )
    # Above the band -> capped at +25%; below -> floored at -25%;
    # inside -> untouched. Exactly the player banding behavior.
    assert list(out) == [375.0, 225.0, 300.0]


def test_band_pick_values_leaves_floor_only_picks_free():
    from data_building.trade_intel.trade_value_model import _band_pick_values

    out = _band_pick_values(
        values=[500.0, -5.0],
        priors=[50.0, 50.0],  # the no-external-value floor
        has_real_prior=[False, False],
        min_lift=0.75, max_lift=1.25,
    )
    # Not banded to the floor: 500 stays 500 (not 62.5); negatives still
    # floor at 0.
    assert list(out) == [500.0, 0.0]


def test_write_pick_values_clamps_vs_previous_file(monkeypatch, tmp_path):
    import data_building.trade_intel.trade_value_model as tvm

    (tmp_path / "pick_values_wls_latest.json").write_text(json.dumps({
        "date": "2026-12-06",
        "1qb": {"2027_1_mid": 300.0},
        "sf": {"2027_1_mid": 300.0},
    }), encoding="utf-8")
    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", 0.10)

    tvm._write_pick_values(
        {"2027_1_mid": 1000.0, "2027_1_early": 500.0},
        {"2027_1_mid": 100.0, "2027_1_early": 500.0},
    )

    written = json.loads(
        (tmp_path / "pick_values_wls_latest.json").read_text(encoding="utf-8"))
    # Existing keys are clamped JOINTLY across formats (2026-12-16): the
    # 1QB move (+233%) binds, so both formats scale by the same factor —
    # 1QB lands at exactly +10% (330) and SF's -66.7% move is scaled to
    # -2.86% (291.43), not clamped independently to -10% (270).
    assert written["1qb"]["2027_1_mid"] == 330.0
    assert written["sf"]["2027_1_mid"] == 291.43
    # New keys pass through unclamped.
    assert written["1qb"]["2027_1_early"] == 500.0
    assert written["sf"]["2027_1_early"] == 500.0


def test_write_pick_values_first_run_unclamped(monkeypatch, tmp_path):
    import data_building.trade_intel.trade_value_model as tvm

    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", 0.10)

    tvm._write_pick_values({"2027_1_mid": 1000.0}, {"2027_1_mid": 1000.0})

    written = json.loads(
        (tmp_path / "pick_values_wls_latest.json").read_text(encoding="utf-8"))
    assert written["1qb"]["2027_1_mid"] == 1000.0
    assert written["sf"]["2027_1_mid"] == 1000.0


# ── (d) Write-layer band vs external prior (2026-12-18 recurrence) ─────────
#
# The Dec 8-18 recurrence: the daily cron ran the pre-fix build until
# Dec 17, and even on current code the uniform-scale exemption let the
# pick file ratchet ~+19%/day (2028 1st Mid 230.8 -> 940.5) because the
# solve's band runs BEFORE the anchor normalization / SF re-anchor,
# whose uniform factors multiply the pick slice past the band. The
# write layer is the last boundary before values persist and feed back
# as the next run's file, so _write_pick_values now re-bands every
# real-prior pick to [MIN_LIFT, MAX_LIFT] x its external prior after
# the clamp/exemption math.

_KEYS5 = ["2027_1_early", "2027_1_mid", "2027_1_late",
          "2027_2_early", "2027_2_mid"]


def _seed_prev_file(tmp_path, value=100.0, keys=_KEYS5):
    (tmp_path / "pick_values_wls_latest.json").write_text(json.dumps({
        "date": "2026-12-17",
        "1qb": {k: value for k in keys},
        "sf": {k: value for k in keys},
    }), encoding="utf-8")


def _read_written(tmp_path):
    return json.loads(
        (tmp_path / "pick_values_wls_latest.json").read_text(encoding="utf-8"))


def _priors_at(value, keys=_KEYS5):
    return {k: {"1qb": value, "sf": value} for k in keys}


def test_band_to_external_prior_helper():
    from data_building.trade_intel.trade_value_model import (
        _band_to_external_prior,
    )

    assert _band_to_external_prior(1000.0, 300.0) == 375.0   # capped +25%
    assert _band_to_external_prior(10.0, 300.0) == 225.0     # floored -25%
    assert _band_to_external_prior(300.0, 300.0) == 300.0    # inside: free
    assert _band_to_external_prior(1000.0, None) == 1000.0   # no prior: free
    assert _band_to_external_prior(1000.0, 0.0) == 1000.0    # unusable: free


def test_exempt_uniform_rescale_is_still_banded_to_prior(monkeypatch, tmp_path):
    import data_building.trade_intel.trade_value_model as tvm

    _seed_prev_file(tmp_path, 100.0)
    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", 0.10)

    new = {k: 130.0 for k in _KEYS5}  # uniform +30%: exempt from the clamp
    tvm._write_pick_values(new, dict(new), pick_priors=_priors_at(100.0))

    written = _read_written(tmp_path)
    # Not 130 (the exemption no longer escapes the band) and not 110
    # (the ±10% ladder): the band ceiling 1.25 x prior lands in one write.
    assert all(written["1qb"][k] == 125.0 for k in _KEYS5)
    assert all(written["sf"][k] == 125.0 for k in _KEYS5)


def test_uniform_drift_compounding_stops_at_the_band(monkeypatch, tmp_path):
    """The Dec 8-18 signature, replayed: every day the solve emits the
    previous file x 1.19 uniformly (the anchor-scale feedback), priors
    anchored externally at 230. Without the write band the file reaches
    ~940 in 11 days; with it, writes pin at 1.25 x prior and stay."""
    import data_building.trade_intel.trade_value_model as tvm

    _seed_prev_file(tmp_path, 230.0)
    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", 0.10)
    priors = _priors_at(230.0)

    written = None
    for _day in range(11):
        prev = _read_written(tmp_path)
        inflated = {k: round(prev["1qb"][k] * 1.19, 2) for k in _KEYS5}
        tvm._write_pick_values(inflated, dict(inflated), pick_priors=priors)
        written = _read_written(tmp_path)
        assert all(written["1qb"][k] <= 287.5 for k in _KEYS5)
        assert all(written["sf"][k] <= 287.5 for k in _KEYS5)
    # Pinned exactly at the band ceiling, not still climbing.
    assert all(written["1qb"][k] == 287.5 for k in _KEYS5)


def test_legit_rescale_moves_with_prior_and_lands_in_one_write(
        monkeypatch, tmp_path):
    """#3738's case, preserved: an anchor/scale correction moves the
    external priors WITH the board (here 100 -> 300). The uniform +200%
    write is exempt from the ladder AND inside the moved band, so it
    lands whole in a single write."""
    import data_building.trade_intel.trade_value_model as tvm

    _seed_prev_file(tmp_path, 100.0)
    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", 0.10)

    new = {k: 300.0 for k in _KEYS5}
    tvm._write_pick_values(new, dict(new), pick_priors=_priors_at(300.0))

    written = _read_written(tmp_path)
    assert all(written["1qb"][k] == 300.0 for k in _KEYS5)
    assert all(written["sf"][k] == 300.0 for k in _KEYS5)


def test_keys_without_a_prior_keep_the_old_exemption(monkeypatch, tmp_path):
    import data_building.trade_intel.trade_value_model as tvm

    _seed_prev_file(tmp_path, 100.0)
    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", 0.10)

    new = {k: 130.0 for k in _KEYS5}
    # Priors supplied for an unrelated key only: the five real keys are
    # floor-only, so the scale-change exemption behaves exactly as before.
    tvm._write_pick_values(new, dict(new),
                           pick_priors={"2029_3_mid": {"1qb": 50.0,
                                                       "sf": 50.0}})
    written = _read_written(tmp_path)
    assert all(written["1qb"][k] == 130.0 for k in _KEYS5)


def test_uniform_crash_is_floored_at_the_band(monkeypatch, tmp_path):
    import data_building.trade_intel.trade_value_model as tvm

    _seed_prev_file(tmp_path, 100.0)
    monkeypatch.setattr(tvm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(tvm, "DAILY_MOVE_CAP", 0.10)

    new = {k: 40.0 for k in _KEYS5}  # uniform -60%: exempt, but banded
    tvm._write_pick_values(new, dict(new), pick_priors=_priors_at(100.0))

    written = _read_written(tmp_path)
    assert all(written["1qb"][k] == 75.0 for k in _KEYS5)


# ── (c) use_wls_overlay=False is honored ────────────────────────────────────

def _wls_only_dir(tmp_path):
    (tmp_path / "pick_values_wls_latest.json").write_text(json.dumps({
        "date": "2026-12-07",
        "1qb": {"2027_1_mid": 999.0},
        "sf": {"2027_1_mid": 888.0},
    }), encoding="utf-8")


def test_pick_table_default_reads_wls_file(monkeypatch, tmp_path):
    _wls_only_dir(tmp_path)
    monkeypatch.setattr(picks, "DATA_DIR", tmp_path)
    picks._PICK_TABLE_CACHE.clear()

    table = picks.load_pick_value_table()
    assert table.get("2027_1_mid") == 999.0


def test_pick_table_no_overlay_never_returns_wls_values(monkeypatch, tmp_path):
    _wls_only_dir(tmp_path)
    monkeypatch.setattr(picks, "DATA_DIR", tmp_path)
    picks._PICK_TABLE_CACHE.clear()

    # The only remaining source is the DB fallback; make it unavailable
    # so the no-overlay table is empty rather than WLS-fed.
    def _no_db(*args, **kwargs):
        raise RuntimeError("no db in test")

    monkeypatch.setattr("dashboard_services.db.get_conn", _no_db)

    table = picks.load_pick_value_table(use_wls_overlay=False)
    assert "2027_1_mid" not in table
    assert 999.0 not in table.values()
    assert 888.0 not in table.values()


# ── (d) Bucket monotonicity in the built table ─────────────────────────────
# The WLS solve, the re-band/clamp and the model_values override each
# police only their own slice, so the merged table carried inversions
# none of them could see: early 1sts inverted by year (2029 above
# 2028), early 2nds flat by year, a 2029 early 4th above every early
# 3rd, 5ths priced like 3rds. _enforce_bucket_monotonicity caps bucket
# entries cross-year per (round, bucket) -- STRICTLY below the year
# before, per the Dec-21 step-down ruling -- and cross-round per
# (year, bucket); numeric slot picks are untouched.

def test_bucket_monotonicity_caps_cross_year_and_cross_round():
    table = {
        "2027_1_early": 320.8, "2028_1_early": 263.0,
        "2029_1_early": 279.2,
        "2027_2_early": 137.7, "2028_2_early": 123.6,
        "2029_2_early": 137.4,
        "2027_3_early": 54.5, "2028_3_early": 49.1,
        "2029_3_early": 49.1,
        "2029_4_early": 56.2,
        "2028_3_late": 27.8, "2028_4_late": 6.9, "2028_5_late": 51.5,
        # Numeric slot picks are not bucket entries: untouched, even
        # where they invert (the slot pass owns slot ordering).
        "2027_1_01": 649.9, "2027_1_02": 700.0,
    }
    out = picks._enforce_bucket_monotonicity(table)
    # Cross-year: a later year that would tie or invert is stepped
    # strictly below the adjusted earlier year (2% off it).
    assert out["2029_1_early"] == 257.7   # 263.0 - 5.3
    assert out["2029_2_early"] == 121.1   # 123.6 - 2.5
    # Cross-round: the early 4th falls to its own year's early 3rd
    # (itself stepped down off the 2028 tie: 49.1 -> 48.1).
    assert out["2029_4_early"] == 48.1
    # The 5th priced like a 3rd falls down its round chain.
    assert out["2028_5_late"] == 6.9
    assert out["2027_1_02"] == 700.0
    # The whole table is monotone in both directions afterwards:
    # STRICTLY decreasing across years, non-increasing across rounds.
    def _parse(k):
        y, r, b = k.split("_")
        return int(y), int(r), b

    buckets = [k for k in out if not k.rsplit("_", 1)[1].isdigit()]
    for k1 in buckets:
        for k2 in buckets:
            y1, r1, b1 = _parse(k1)
            y2, r2, b2 = _parse(k2)
            if r1 == r2 and b1 == b2 and y1 < y2:
                assert out[k1] > out[k2]
            if y1 == y2 and b1 == b2 and r1 < r2:
                assert out[k1] >= out[k2]


def test_bucket_year_step_down_is_strict_and_cascades():
    # Kaedon's Dec-21 ruling, on his own examples: same-round picks
    # in different years are never the same price.
    table = {
        "2027_4_mid": 12.3, "2028_4_mid": 12.3, "2029_4_mid": 12.3,
        "2027_3_late": 27.8, "2028_3_late": 27.8,
        "2027_5_mid": 1.19, "2028_5_mid": 1.19,
        "2027_1_early": 263.0, "2028_1_early": 263.0,
        # Already discounted by the data: untouched, even where the
        # real discount dwarfs the forced step.
        "2027_3_early": 54.5, "2028_3_early": 49.1,
        "2029_3_early": 8.2,
    }
    out = picks._enforce_bucket_monotonicity(table)
    # The step cascades off each ADJUSTED year: 12.3 -> 12.1 -> 11.9
    # (stepping 2029 off the raw 12.3 would land it at 12.1, tied
    # with the adjusted 2028).
    assert out["2027_4_mid"] == 12.3
    assert out["2028_4_mid"] == 12.1
    assert out["2029_4_mid"] == 11.9
    assert out["2028_3_late"] == 27.2
    assert out["2028_1_early"] == 257.7
    # Dust values still separate, via the 0.1 minimum step.
    assert out["2028_5_mid"] == 1.1
    assert out["2029_3_early"] == 8.2
    # Ties ACROSS rounds within a year are not the ruling's target:
    # the cross-round pass still only caps, never steps.
    tied = picks._enforce_bucket_monotonicity(
        {"2027_4_early": 17.8, "2027_5_early": 17.8})
    assert tied["2027_5_early"] == 17.8


def test_bucket_monotonicity_caps_cross_bucket():
    # The WLS raw buckets invert early/mid in places (SF mid 1sts
    # above early 1sts, a mid 4th above the early 4th). While the
    # model_values override covered the forward year the served
    # table hid it; once that year became the current year (Jan 1)
    # the Draft Room forward bundle came out non-monotone across
    # slots. The cross-bucket pass caps mid at early and late at
    # mid within each (year, round), and the fixed-point loop keeps
    # the cross-year step-down intact afterwards.
    table = {
        "2027_1_early": 256.4, "2027_1_mid": 271.0, "2027_1_late": 252.5,
        "2027_4_early": 12.2, "2027_4_mid": 23.2, "2027_4_late": 0.9,
        "2028_1_early": 263.0, "2028_1_mid": 260.0, "2028_1_late": 240.0,
    }
    out = picks._enforce_bucket_monotonicity(table)
    assert out["2027_1_mid"] == 256.4
    assert out["2027_1_late"] == 252.5
    assert out["2027_4_mid"] == 12.2
    # Cross-year still strictly steps down off the ADJUSTED 2027
    # values: 2028's early 1st was above 2027's, and its mid 1st
    # must now also sit below 2027's capped mid.
    assert out["2028_1_early"] < out["2027_1_early"]
    assert out["2028_1_mid"] < out["2027_1_mid"]
    assert out["2028_1_early"] >= out["2028_1_mid"] >= out["2028_1_late"]


def test_finalize_wls_axis_applies_bucket_monotonicity(monkeypatch,
                                                       tmp_path):
    # DATA_DIR on tmp_path: no FantasyCalc dump and no model_values
    # file, so the FC override and the model override are inert and
    # the axis under test is the only input.
    monkeypatch.setattr(picks, "DATA_DIR", tmp_path)
    axis = {"2028_1_early": 263.0, "2029_1_early": 279.2,
            "2029_3_early": 49.1, "2029_4_early": 56.2}
    out = picks._finalize_wls_axis(axis, current_year=2026,
                                   is_sf=False)
    assert out["2029_1_early"] == 257.7
    assert out["2029_4_early"] == 49.1


# ── Restate script ──────────────────────────────────────────────────────────

import data_building.restate_pick_value_history as pick_restate
from data_building.restate_pick_value_history import (
    load_values_json,
    restate_pick_history,
)

_D1 = date(2026, 12, 1)
_D7 = date(2026, 12, 7)


def test_load_values_json_keeps_known_columns_only(tmp_path):
    p = tmp_path / "vals.json"
    p.write_text(json.dumps({
        "2027_1_mid": {"value": 292.0, "sf_value": 392.3, "bogus": 1},
        "2027_1_early": {"value": 444.0},
    }), encoding="utf-8")
    out = load_values_json(p)
    assert out == {"2027_1_mid": {"value": 292.0, "sf_value": 392.3},
                   "2027_1_early": {"value": 444.0}}


def _hist_row(pid, value, as_of):
    return {"player_id": pid, "as_of_date": as_of, "value": value,
            "sf_value": None, "value_8": None, "value_12": None,
            "value_14": None, "sf_value_8": None, "sf_value_12": None,
            "sf_value_14": None}


def _pick_dataset():
    """2027 Mid: inflated 393.3 / 1126.5 in the window (the compounding
    artifact). 2029 Mid is in the window with no corrected value supplied;
    2028 Mid gets a corrected value but has no window rows."""
    return {
        "window_ids": ["2027_1_mid", "2029_1_mid"],
        "window": {
            _D1: [_hist_row("2027_1_mid", 393.3, _D1)],
            _D7: [_hist_row("2027_1_mid", 1126.5, _D7)],
        },
    }


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)


class _FakeCursor:
    """Cursor carries executemany — Connection must not (psycopg3)."""

    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, params_seq):
        self._conn.executemany_calls.append((sql, list(params_seq)))


class _FakeConn:
    def __init__(self, dataset):
        self._ds = dataset
        self.execute_calls = []
        self.executemany_calls = []

    def execute(self, sql, params=None):
        self.execute_calls.append((sql, params))
        if "statement_timeout" in sql:
            return _FakeResult([])
        if "DISTINCT as_of_date" in sql:
            return _FakeResult([{"as_of_date": d}
                                for d in sorted(self._ds["window"])])
        if "DISTINCT player_id" in sql:
            return _FakeResult([{"player_id": pid}
                                for pid in self._ds["window_ids"]])
        if "as_of_date = %s" in sql:
            ids = params[2]
            return _FakeResult([r for r in self._ds["window"].get(params[1], [])
                                if r["player_id"] in ids])
        raise AssertionError(f"unexpected SQL: {sql!r}")

    def cursor(self):
        return _FakeCursor(self)


@pytest.fixture
def fake_conn(monkeypatch):
    conn = _FakeConn(_pick_dataset())

    @contextmanager
    def _get_conn(*args, **kwargs):
        yield conn

    monkeypatch.setattr("dashboard_services.db.get_conn", _get_conn)
    return conn


_VALUES = {"2027_1_mid": {"value": 292.0}, "2028_1_mid": {"value": 199.0}}


def test_pick_restate_dry_run_reports_and_writes_nothing(fake_conn):
    result = restate_pick_history(values=_VALUES,
                                  window_start=_D1, apply=False)
    assert result["dry_run"] is True
    assert result["rows_in_window"] == 2
    assert result["would_restate"] == 2
    # 2029 Mid: in the window but no corrected value supplied -> skip.
    assert result["skipped_no_value"] == ["2029_1_mid"]
    assert fake_conn.executemany_calls == []
    # Session timeout raised before any real statement.
    assert "SET statement_timeout" in fake_conn.execute_calls[0][0]


def test_pick_restate_apply_lands_every_window_row_flat_on_corrected(fake_conn):
    result = restate_pick_history(values=_VALUES,
                                  window_start=_D1, apply=True)
    assert result["rows_restated"] == 2
    written = [p for _, params in fake_conn.executemany_calls for p in params]
    by_date = {p["as_of_date"]: p for p in written}
    # Both inflated days (393.3 and 1126.5) land exactly on the corrected
    # value: the window's daily shape was generated by the bug, so the
    # restate is flat, not a ratio rescale.
    assert by_date[_D1]["value"] == 292.0
    assert by_date[_D7]["value"] == 292.0
    assert all(p["player_id"] == "2027_1_mid" for p in written)
