#!/usr/bin/env python3
"""Two-parameter Platt recalibration for the breakout hit probability.

Why: the claims audit Phase 1 grade (2026-12-28) found the shipped
logistic's probabilities mis-shaped at the edges on the held-out 2025
rebuild -- the low band over-predicted (0.083 called vs 0.012 realised
in the lowest decile band) and the mid band under-predicted (0.235 vs
0.700). That is a slope error, not an intercept error, so the
intercept-only Platt used for QB cannot fix both ends.

Method: p_cal = sigmoid(a * logit(p) + b), one global (a, b) fitted
by Newton-Raphson on the pooled training seasons' stored
hit_probability values, labels assembled exactly as the Phase 1 grade
assembled them (season_grading.ppg_bar_cleared, outcome games >= 10,
Sleeper weekly caches). No coefficient refit: the held-out season is
too thin to refit six coefficients, and ranking (AUC) is untouched by
a monotone recalibration -- only the stated probabilities move.

Gate (same-fold, Brier-first): the recalibrated Brier must beat the
incumbent on the held-out season and on every leave-one-season-out
fold of the training seasons. Run without --write to see the gate;
--write stores the ``calibration`` block in hit_probability_model.json
(served by multitask_predictions._hit_prob_from_model).
"""
import gzip
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from data_building.breakout_engine.season_grading import ppg_bar_cleared  # noqa: E402

MODEL_PATH = REPO / "data_building/breakout_engine/hit_probability_model.json"
HOLDOUT_SEASON = 2025


def load_season(season):
    agg = {}
    for w in range(1, 18):
        p = REPO / f"cache/sleeper_stats/sleeper_stats_s{season}_w{w}.json.gz"
        d = json.load(gzip.open(p))
        for pid, row in d.items():
            if not row.get("gp"):
                continue
            a = agg.setdefault(pid, {"pts": 0.0, "games": 0})
            a["pts"] += float(row.get("pts_ppr") or 0)
            a["games"] += int(row["gp"])
    return {pid: {"games": a["games"],
                  "ppr_ppg": (a["pts"] / a["games"]) if a["games"] else None}
            for pid, a in agg.items()}


def season_rows(season):
    rows = json.load(
        open(REPO / f"cache/backtest/breakout_scores_{season}.json"))
    prior = load_season(season - 1)
    outcome = load_season(season)
    out = []
    for r in rows:
        pid = str(r["player_id"])
        p = prior.get(pid, {"games": 0, "ppr_ppg": None})
        o = outcome.get(pid, {"games": 0, "ppr_ppg": None})
        if o["games"] < 10:
            continue
        cleared, _ = ppg_bar_cleared(p, o["ppr_ppg"])
        prob = float(r["hit_probability"])
        out.append({"season": season, "pos": r["position"],
                    "p": min(max(prob, 1e-6), 1 - 1e-6),
                    "y": int(cleared)})
    return out


def _logit(p):
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def fit_platt(rows, iters=100):
    a, b = 1.0, 0.0
    xs = [_logit(r["p"]) for r in rows]
    ys = [r["y"] for r in rows]
    for _ in range(iters):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, y in zip(xs, ys):
            q = _sigmoid(a * x + b)
            d = q - y
            g0 += d * x
            g1 += d
            w = q * (1 - q)
            h00 += w * x * x
            h01 += w * x
            h11 += w
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (g0 * h11 - g1 * h01) / det
        db = (h00 * g1 - h01 * g0) / det
        a -= da
        b -= db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    return a, b


def brier(rows, a=None, b=None):
    tot = 0.0
    for r in rows:
        p = r["p"] if a is None else _sigmoid(a * _logit(r["p"]) + b)
        tot += (p - r["y"]) ** 2
    return tot / len(rows)


def main():
    write = "--write" in sys.argv
    model = json.load(open(MODEL_PATH))
    train_seasons = [int(s) for s in model.get("seasons") or [2022, 2023, 2024]]
    data = {s: season_rows(s) for s in train_seasons + [HOLDOUT_SEASON]}
    train = [r for s in train_seasons for r in data[s]]
    hold = data[HOLDOUT_SEASON]

    a, b = fit_platt(train)
    results = {
        "train_brier_raw": round(brier(train), 4),
        "train_brier_cal": round(brier(train, a, b), 4),
        "holdout_brier_raw": round(brier(hold), 4),
        "holdout_brier_cal": round(brier(hold, a, b), 4),
    }
    loso_ok = True
    for s in train_seasons:
        tr = [r for r in train if r["season"] != s]
        aa, bb = fit_platt(tr)
        raw, cal = brier(data[s]), brier(data[s], aa, bb)
        results[f"loso_{s}"] = [round(raw, 4), round(cal, 4)]
        loso_ok = loso_ok and cal < raw
    gate = (results["holdout_brier_cal"] < results["holdout_brier_raw"]
            and results["train_brier_cal"] < results["train_brier_raw"]
            and loso_ok)
    print(f"Platt fit on {train_seasons} pooled (n={len(train)}): "
          f"a={a:.4f} b={b:.4f}")
    for k, v in results.items():
        print(f"  {k}: {v}")
    print(f"GATE: {'PASS' if gate else 'FAIL'}")
    if write and gate:
        model["calibration"] = {
            "method": "platt_logit_2param",
            "a": round(a, 4),
            "b": round(b, 4),
            "fitted_on": train_seasons,
            "train_n": len(train),
            "holdout_season": HOLDOUT_SEASON,
            "holdout_n": len(hold),
            **results,
        }
        json.dump(model, open(MODEL_PATH, "w"), indent=1)
        print(f"wrote calibration block to {MODEL_PATH}")
    elif write:
        print("gate failed; model JSON untouched")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
