"""Regression: production numeric columns arrive as decimal.Decimal.

psycopg returns Decimal for Postgres numeric columns, so every value
the daily build reads from player_advanced_metrics (trend series),
player_value_history, and the weekly-metrics tables is a Decimal, not
the float the prototype and the fixture-based tests used. On
2026-12-13 the production build crashed twice with

    File "dashboard_services/value_profiles.py", line 1739, in classify_trait
    TypeError: unsupported operand type(s) for *: 'decimal.Decimal' and 'float'

because build_features stored trend-metric values into the feature
dict raw (every other input family is coerced with fnum at
consumption). These tests feed a small pool through run_pool — the
per-format compute entry production uses — once with plain floats and
once with Decimal instances in exactly the places psycopg produces
them, and require identical labels. The pool's top player is built to
reach the TD-Propped share arithmetic that crashed.
"""
from datetime import date, timedelta
from decimal import Decimal

from dashboard_services import value_profiles as vp

PRI, CUR = 2025, 2026
N_PLAYERS = 12


def _num(x, decimal):
    return Decimal(str(x)) if decimal else float(x)


def _weeks(decimal, *, ppr, xfp, fpoe, targets, eff):
    rows = []
    for wk in range(1, 13):
        rows.append({
            "week": wk,
            "ppr_pts": _num(ppr, decimal),
            "snap_pct": _num(82.0, decimal),
            "expected_ppr": _num(xfp, decimal),
            "ppr_over_expected": _num(fpoe, decimal),
            "targets": _num(targets, decimal),
            "carries": _num(1.0, decimal),
            "receptions": _num(targets * 0.7, decimal),
            "wopr": _num(0.55, decimal),
            "first_read_share": _num(0.30, decimal),
            # weekly efficiency family (WR) + weights
            "receiving_epa_per_target": _num(eff, decimal),
            "receiving_success_rate": _num(0.50 + eff, decimal),
            "rec_first_down_rate": _num(0.40 + eff, decimal),
            "yards_after_catch_per_reception": _num(4.0 + eff * 4, decimal),
            "racr": _num(0.90 + eff, decimal),
        })
    return {"weeks": rows}


def _history(decimal, base):
    end = date(2026, 12, 12)
    rows = []
    for i in range(30):
        d = end - timedelta(days=7 * (29 - i))
        v = base * (1.0 + 0.002 * i)
        rows.append({"as_of_date": d.isoformat(),
                     "value": _num(round(v, 2), decimal),
                     "value_1qb": _num(round(v, 2), decimal),
                     "value_sf": _num(round(v * 1.05, 2), decimal)})
    return {"history": rows}


def _trend(decimal, *, td_oe, eff):
    series, ranks, counts = {}, {}, {}
    metrics = {
        "td_over_expected": td_oe,
        "snap_share": 0.82,
        "opportunity_share": 0.28,
        "weighted_target_share": 0.55,
        "first_read_share": 0.30,
        "target_share": 0.26,
        "end_zone_target_rate": 0.20,
        "deep_target_rate": 0.18,
        "receiving_epa_per_target": eff,
        "receiving_success_rate": 0.50 + eff,
        "rec_first_down_rate": 0.40 + eff,
        "yards_per_target": 8.0 + eff * 6,
        "catch_rate": 0.68 + eff / 2,
        "yards_after_catch_per_reception": 4.0 + eff * 4,
        "racr": 0.90 + eff,
        "boom_rate": 0.20,
        "bust_rate": 0.25,
    }
    for season in (PRI, CUR):
        for metric, val in metrics.items():
            series[(metric, season)] = _num(val, decimal)
            ranks[(metric, season)] = 6
            counts[(metric, season)] = 60
    return {"series": series, "ranks": ranks, "counts": counts}


def _pool_and_raw(decimal):
    pool, payload, raw = [], {}, {}
    for i in range(N_PLAYERS):
        pid = f"p{i}"
        star = i == 0
        value = 9000.0 - 400.0 * i
        ppg = 18.0 - 0.7 * i
        pool.append({
            "id": pid, "name": f"Player {i}", "position": "WR",
            "team": "KC", "age": _num(26.0 + 0.3 * i, decimal),
            "value": _num(value, decimal),
            "ppg": _num(ppg, decimal), "ppg_games": 12,
        })
        payload[pid] = {"id": pid, "position": "WR",
                        "ppg": _num(ppg, decimal), "ppg_games": 12}
        # The star: huge TD surplus, banked well above expectation,
        # ordinary underlying efficiency — the TD-Propped shape whose
        # share arithmetic (td_oe * 6.0) crashed in production.
        raw[pid] = {
            "vh": _history(decimal, value),
            "tr": _trend(decimal, td_oe=5.0 if star else 0.4,
                         eff=0.02 if star else 0.10),
            "wk": _weeks(decimal, ppr=ppg, xfp=ppg - 1.2,
                         fpoe=1.2 if star else 0.1, targets=9.0,
                         eff=0.02 if star else 0.10),
            "wk25": _weeks(decimal, ppr=ppg - 1.0, xfp=ppg - 1.1,
                           fpoe=0.1, targets=8.0, eff=0.08),
        }
    inj = vp.load_injury_data([], [], [], {}, (PRI, CUR))
    return pool, payload, raw, inj


def _labels(decimal):
    pool, payload, raw, inj = _pool_and_raw(decimal)
    results, _coverage, _latest = vp.run_pool(pool, payload, raw, inj,
                                              value_key="value_1qb")
    return {r["id"]: (r["primary"], r["trait"], tuple(r["prod_traits"]))
            for r in results}


def test_decimal_inputs_complete_and_match_float_labels():
    float_labels = _labels(decimal=False)
    # The crash path really executed: the star earns TD-Propped, whose
    # share computation multiplies td_over_expected by a float.
    assert "TD-Propped" in float_labels["p0"][2]
    decimal_labels = _labels(decimal=True)
    assert decimal_labels == float_labels
