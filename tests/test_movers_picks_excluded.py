"""Movers are players only, and the Dec 19+ pick-history residue restates.

Regression (live, Dec 26 2026): the canonical get_top_movers kept
future picks in its pool (only dead-year picks were dropped), so when
pick history values compounded again from Dec 19 (2027 1st Late:
396.4 -> 1219.9 in the 7 days to Dec 26 in the `value` column), the
small-limit movers surfaces were all picks: /api/value-movers
(limit=5, trade calculator panel) returned five picks, and the 1QB
top-20 risers held 19 picks with the first real player (Matthew
Golden, +46.6) at #20. The /top-movers page only looked fine because
it filters picks at render.

Contracts pinned here:
- get_top_movers (canonical data_building reader) never returns a
  pick in risers/fallers — by position OR by pick-shaped player_id —
  and the exclusion happens BEFORE the limit slice, so players fill
  every slot even when pick deltas dwarf theirs;
- the dashboard_services reader keeps the same exclusion (position
  PICK included, not just pick-shaped ids);
- the snapshot writers clamp pick values to ±10%/day vs the pick's
  own previous snapshot, so history cannot compound again;
- restate_pick_value_history baseline mode plans a flat restate of
  the Dec 19+ window at the Dec 18 (last clean) values, and its
  dry-run writes nothing.
"""
from __future__ import annotations

from datetime import date

import pytest

pytest.importorskip("pandas")

import data_building.player_value_history as pvh


# ── Canonical movers: fake history store ────────────────────────────────
# Same fake shape as tests/test_top_movers_window_and_floor.py: the
# WITH query handler ignores SQL-side filters, so any pick that
# reaches the board proves the Python-side exclusion is missing; the
# SQL-side exclusion is pinned separately below.

def _row(pid, name, *, value=None, position="RB"):
    return {
        "player_id": pid, "name": name, "position": position,
        "team": "DET", "value": value, "value_sf": value,
        "value_8": None, "value_12": None, "value_14": None,
        "sf_value_8": None, "sf_value_12": None, "sf_value_14": None,
        "redraft_value": None, "redraft_sf_value": None,
        "redraft_value_8": None, "redraft_value_12": None,
        "redraft_value_14": None, "redraft_sf_value_8": None,
        "redraft_sf_value_12": None, "redraft_sf_value_14": None,
    }


class _FakeCursor:
    def __init__(self, dataset):
        self._dataset = dataset
        self._result = None
        self.sql_seen = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.sql_seen.append(sql)
        if "MAX(as_of_date) AS comparison_date" in sql:
            target = params[1]
            dates = [d for d in self._dataset if d <= target]
            self._result = {
                "comparison_date": max(dates) if dates else None}
        elif "COUNT(DISTINCT player_id)" in sql:
            on = params[1]
            self._result = {
                "player_count": len(self._dataset.get(on, []))}
        elif "WITH latest_rows" in sql:
            latest_date, comp_date = params[1], params[3]
            latest = {r["player_id"]: r
                      for r in self._dataset[latest_date]}
            base = {r["player_id"]: r for r in self._dataset[comp_date]}
            out = []
            for pid, lrow in latest.items():
                brow = base.get(pid)
                if brow is None:
                    continue
                lv, bv = lrow["value"], brow["value"]
                if lv is None or bv is None:
                    continue
                out.append({
                    "player_id": pid, "name": lrow["name"],
                    "position": lrow["position"], "team": lrow["team"],
                    "old_value": round(float(bv), 1),
                    "new_value": round(float(lv), 1),
                    "delta": round(float(lv) - float(bv), 1),
                })
            out.sort(key=lambda r: (-r["delta"], -r["new_value"]))
            self._result = out
        else:  # pragma: no cover
            raise AssertionError(f"unexpected SQL: {sql[:80]}")

    def fetchone(self):
        return self._result

    def fetchall(self):
        return self._result


class _FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self._cursor


def _run_canonical(monkeypatch, dataset, **kwargs):
    cursor = _FakeCursor(dataset)
    monkeypatch.setattr(pvh, "init_value_history_db", lambda: None)
    monkeypatch.setattr(
        pvh, "get_latest_snapshot_date",
        lambda source="model": max(dataset))
    monkeypatch.setattr(pvh, "get_conn", lambda: _FakeConn(cursor))
    monkeypatch.setattr(
        "utils.utils.load_model_value_table", lambda **k: [])
    monkeypatch.setattr(
        "utils.utils.load_players_index", lambda *a, **k: {})
    kwargs.setdefault("limit", 5)
    return pvh._get_top_movers_uncached(**kwargs), cursor


def _pick_dataset():
    base = [
        _row("2027_1_late", "2027 1st (Late)", value=396.4,
             position="PICK"),
        _row("2027_2_early", "2027 2nd (Early)", value=219.4,
             position="PICK"),
        # Pick-shaped id whose stored position is not PICK.
        _row("2028_1_01", "2028 1.01", value=300.0, position=""),
        # Player-shaped id labelled PICK.
        _row("999001", "Mystery Pick", value=200.0, position="PICK"),
    ]
    latest = [
        _row("2027_1_late", "2027 1st (Late)", value=1219.9,
             position="PICK"),
        _row("2027_2_early", "2027 2nd (Early)", value=792.5,
             position="PICK"),
        _row("2028_1_01", "2028 1.01", value=900.0, position=""),
        _row("999001", "Mystery Pick", value=700.0, position="PICK"),
    ]
    for i in range(6):
        base.append(_row(f"p{i}", f"Player Riser {i}", value=500.0))
        latest.append(_row(f"p{i}", f"Player Riser {i}",
                           value=500.0 + 60.0 - i * 5))
    base.append(_row("f0", "Player Faller", value=500.0))
    latest.append(_row("f0", "Player Faller", value=420.0))
    # A pick that fell hard must not take a faller slot either.
    base.append(_row("2029_3_mid", "2029 3rd (Mid)", value=800.0,
                     position="PICK"))
    latest.append(_row("2029_3_mid", "2029 3rd (Mid)", value=100.0,
                       position="PICK"))
    return {date(2026, 12, 19): base, date(2026, 12, 26): latest}


def test_is_pick_mover_row_shapes():
    assert pvh._is_pick_mover_row("2027_1_late", "PICK")
    assert pvh._is_pick_mover_row("2027_1_late", "")
    assert pvh._is_pick_mover_row("2028_1_01", "RB")
    assert pvh._is_pick_mover_row("4046", "PICK")
    assert not pvh._is_pick_mover_row("4046", "QB")
    assert not pvh._is_pick_mover_row("12501", "WR")


def test_picks_never_in_canonical_movers_and_players_fill_limit(monkeypatch):
    out, _ = _run_canonical(monkeypatch, _pick_dataset(), days=7)
    riser_names = [r["name"] for r in out["risers"]]
    assert riser_names == [f"Player Riser {i}" for i in range(5)]
    assert [r["name"] for r in out["fallers"]] == ["Player Faller"]
    for m in out["risers"] + out["fallers"]:
        assert m["position"] != "PICK"
        assert not pvh._PICK_ID_RE.match(str(m["player_id"]))


def test_canonical_movers_sql_excludes_picks_before_slice(monkeypatch):
    _, cursor = _run_canonical(monkeypatch, _pick_dataset(), days=7)
    with_sql = [s for s in cursor.sql_seen if "WITH latest_rows" in s]
    assert with_sql, "movers query not seen"
    assert "position <> 'PICK'" in with_sql[0]
    assert "player_id !~" in with_sql[0]


# ── dashboard_services movers: position-PICK rows excluded ─────────────

def test_dashboard_services_movers_skip_position_pick(monkeypatch):
    import dashboard_services.player_value_history as ds

    dataset = _pick_dataset()

    class _DsCursor:
        def __init__(self):
            self._result = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=None):
            if "MAX(as_of_date) AS comparison_date" in sql:
                target = params[1]
                dates = [d for d in dataset if d <= target]
                self._result = {
                    "comparison_date": max(dates) if dates else None}
            elif "WITH latest_rows" in sql:
                latest = {r["player_id"]: r
                          for r in dataset[date(2026, 12, 26)]}
                base = {r["player_id"]: r
                        for r in dataset[date(2026, 12, 19)]}
                out = []
                for pid, lrow in latest.items():
                    brow = base.get(pid)
                    if brow is None:
                        continue
                    out.append({
                        "player_id": pid, "name": lrow["name"],
                        "position": lrow["position"],
                        "team": lrow["team"],
                        "old_value": round(float(brow["value"]), 1),
                        "new_value": round(float(lrow["value"]), 1),
                        "delta": round(
                            float(lrow["value"]) - float(brow["value"]), 1),
                    })
                out.sort(key=lambda r: (-r["delta"], -r["new_value"]))
                self._result = out
            else:  # pragma: no cover
                raise AssertionError(f"unexpected SQL: {sql[:80]}")

        def fetchone(self):
            return self._result

        def fetchall(self):
            return self._result

    class _DsConn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def cursor(self):
            return _DsCursor()

    monkeypatch.setattr(ds, "init_value_history_db", lambda: None)
    monkeypatch.setattr(ds, "get_latest_snapshot_date",
                        lambda source="model": date(2026, 12, 26))
    monkeypatch.setattr(ds, "get_conn", lambda: _DsConn())
    monkeypatch.setattr(
        "utils.utils.load_players_index", lambda *a, **k: {})
    out = ds._get_top_movers_from_db(days=7, limit=5, source="model")
    assert [r["name"] for r in out["risers"]] == \
        [f"Player Riser {i}" for i in range(5)]
    assert [r["name"] for r in out["fallers"]] == ["Player Faller"]


# ── Snapshot pick clamp (write path) ────────────────────────────────────

def test_calibrated_snapshot_pick_clamp():
    from data_building.build_daily_value_table import (
        _clamp_pick_snapshot_rows,
    )

    prev = {"2027_1_late": {"value": 330.7, "value_sf": 248.8,
                            "value_12": 331.16, "value_14": None,
                            "sf_value_8": None, "sf_value_12": 329.26,
                            "value_8": None, "sf_value": 248.8}}
    rows = [
        {"player_id": "2027_1_late", "position": "PICK",
         "value": 1219.9, "value_sf": 260.0, "value_8": 900.0,
         "value_12": 1044.3, "value_14": 800.0,
         "sf_value_8": 700.0, "sf_value_12": 768.9, "sf_value_14": 600.0},
        {"player_id": "4046", "position": "QB",
         "value": 900.0, "value_sf": 900.0, "value_8": None,
         "value_12": None, "value_14": None, "sf_value_8": None,
         "sf_value_12": None, "sf_value_14": None},
    ]
    out = _clamp_pick_snapshot_rows(rows, prev)
    pick = out[0]
    # +269% in a day clamps to +10% of the previous snapshot.
    assert pick["value"] == round(330.7 * 1.1, 2)
    assert pick["value_12"] == round(331.16 * 1.1, 2)
    assert pick["sf_value_12"] == round(329.26 * 1.1, 2)
    # Within-cap moves pass; columns with no previous value are
    # left alone (nothing fabricated, nothing clamped against air).
    assert pick["value_sf"] == 260.0
    assert pick["value_8"] == 900.0
    # Players are never clamped by the pick guard.
    assert out[1]["value"] == 900.0
    # Input rows are not mutated.
    assert rows[0]["value"] == 1219.9


# ── Restate baseline mode: plan + dry-run ───────────────────────────────

def _hist(pid, as_of, **cols):
    row = {"player_id": pid, "as_of_date": as_of, "value": None,
           "sf_value": None, "value_8": None, "value_12": None,
           "value_14": None, "sf_value_8": None, "sf_value_12": None,
           "sf_value_14": None}
    row.update(cols)
    return row


def test_baseline_plan_restates_flat_and_reports_columns():
    from data_building.restate_pick_value_history import (
        plan_baseline_restatement,
    )

    baseline = [
        _hist("2027_1_late", date(2026, 12, 18),
              value=330.7, sf_value=248.8, value_12=331.16),
        _hist("4046", date(2026, 12, 18), value=500.0),  # not a pick
    ]
    window = [
        _hist("2027_1_late", date(2026, 12, 19),
              value=396.4, sf_value=248.8, value_12=397.3),
        _hist("2027_1_late", date(2026, 12, 26),
              value=1219.9, sf_value=274.5, value_12=1044.3),
        _hist("2027_9_mid", date(2026, 12, 26), value=10.0),
        _hist("4046", date(2026, 12, 26), value=900.0),
    ]
    plan = plan_baseline_restatement(baseline, window)
    assert len(plan["updates"]) == 2
    assert plan["dates"] == [date(2026, 12, 19), date(2026, 12, 26)]
    assert plan["column_changes"] == {
        "value": 2, "sf_value": 1, "value_12": 2}
    assert plan["skipped_no_baseline"] == ["2027_9_mid"]
    for u in plan["updates"]:
        assert u["values"]["value"] == 330.7
        assert u["values"]["value_12"] == 331.16
    # sf_value only changed on the day it actually drifted.
    assert plan["updates"][0]["changed_columns"] == ["value", "value_12"]
    assert plan["updates"][1]["changed_columns"] == \
        ["value", "sf_value", "value_12"]


def test_baseline_restate_dry_run_writes_nothing(monkeypatch):
    from contextlib import contextmanager

    import data_building.restate_pick_value_history as rst

    baseline_day = date(2026, 12, 18)
    d19, d26 = date(2026, 12, 19), date(2026, 12, 26)
    dataset = {
        "baseline": [_hist("2027_1_late", baseline_day,
                           value=330.7, value_12=331.16)],
        "window_ids": ["2027_1_late"],
        "window": {
            d19: [_hist("2027_1_late", d19, value=396.4,
                        value_12=397.3)],
            d26: [_hist("2027_1_late", d26, value=1219.9,
                        value_12=1044.3)],
        },
    }
    executemany_calls = []

    class _Res:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return list(self._rows)

    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def executemany(self, sql, params):
            executemany_calls.append((sql, list(params)))

    class _Conn:
        def execute(self, sql, params=None):
            if "statement_timeout" in sql:
                return _Res([])
            if "DISTINCT as_of_date" in sql:
                return _Res([{"as_of_date": d}
                             for d in sorted(dataset["window"])])
            if "DISTINCT player_id" in sql:
                return _Res([{"player_id": pid}
                             for pid in dataset["window_ids"]])
            if "as_of_date = %s" in sql and params and \
                    params[1] == baseline_day:
                return _Res(dataset["baseline"])
            if "as_of_date = %s" in sql:
                ids = params[2]
                return _Res([r for r in dataset["window"].get(params[1], [])
                             if r["player_id"] in ids])
            raise AssertionError(f"unexpected SQL: {sql!r}")

        def cursor(self):
            return _Cur()

    conn = _Conn()

    @contextmanager
    def _get_conn(*args, **kwargs):
        yield conn

    monkeypatch.setattr("dashboard_services.db.get_conn", _get_conn)
    result = rst.restate_pick_history_from_baseline(
        baseline_date=baseline_day, apply=False)
    assert result["dry_run"] is True
    assert result["rows_restated"] == 0
    assert result["would_restate"] == 2
    assert result["picks_restated"] == 1
    assert result["dates"] == ["2026-12-19", "2026-12-26"]
    assert result["column_changes"] == {"value": 2, "value_12": 2}
    assert executemany_calls == []

    applied = rst.restate_pick_history_from_baseline(
        baseline_date=baseline_day, apply=True)
    assert applied["rows_restated"] == 2
    written = [p for _, params in executemany_calls for p in params]
    assert {p["as_of_date"] for p in written} == {d19, d26}
    assert all(p["value"] == 330.7 for p in written)
    assert all(p["value_12"] == 331.16 for p in written)
