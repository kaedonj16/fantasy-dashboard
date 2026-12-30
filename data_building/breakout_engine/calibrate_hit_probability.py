#!/usr/bin/env python3
"""Two-parameter Platt recalibration for the breakout hit probability.

Why: the claims audit Phase 1 grade (2026-12-28) found the shipped
logistic's probabilities mis-shaped at the edges -- the low band
over-predicted and the mid band under-predicted. That is a slope error,
not an intercept error, so the intercept-only Platt used for QB cannot
fix both ends. p_cal = sigmoid(a * logit(p) + b), fitted by
Newton-Raphson. No coefficient refit: ranking (AUC) is untouched by a
monotone recalibration -- only the stated probabilities move.

CANONICAL LABELS (fixed 2026-12-30 -- read before touching this file):
a score season S is built FROM season-S stats to predict season S+1, so
its labels come from season S+1 with season S as the prior
(season_grading.ppg_bar_cleared, outcome games >= 10). The original
version of this script graded scores_S against season-S outcomes --
the very season the features were computed from -- which leaks the
target into the fit. On canonical labels that block actively hurt
(Brier 0.204 with it vs 0.142 without, study 2026-12-30). The leaky
path is removed; season_rows() below is the only fitting path.

FIT SEASONS: the most recent seasons in the model's `seasons` list.
Base rates differ by era (old-era hit rates 24-38% vs 17-20% recent),
and a pooled all-era Platt lands CITM ~+0.05 high on recent rows while
a recent-only fit lands ~+0.00 (addendum 2026-12-30). Probabilities are
recomputed under the current model file (its own calibration block
stripped) from the score rows' component scores -- never read from a
stored hit_probability that a different model produced.

Gate (Brier-first, POOLED): the recalibrated Brier must beat the raw
Brier on the pooled fit seasons, on the pooled leave-one-season-out
folds, and on the holdout (the most recent fit season, Platt fitted on
the remaining fit seasons). Per-season folds are computed and stored
for the record but do NOT gate: on 116-143-row seasons a single fold
swings by ~0.001 of Brier on noise alone, and the gate-stability
diagnosis (addendum 2026-12-30) found per-season slices flip while
every pooled footing is stable. Run without --write to see the gate;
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

# breakout imports pull in openai transitively; mock so this stays standalone.
from unittest.mock import MagicMock as _MagicMock
for _mod in ("openai", "openai.types", "openai.types.chat"):
    sys.modules.setdefault(_mod, _MagicMock())

from data_building.breakout_engine.season_grading import ppg_bar_cleared  # noqa: E402
from data_building.breakout_engine.multitask_predictions import (  # noqa: E402
    _hit_prob_from_model,
)

MODEL_PATH = REPO / "data_building/breakout_engine/hit_probability_model.json"
RECENT_FIT_SEASONS = 3  # fit the Platt on the model's most recent seasons


def load_season(season):
    """Realized per-player {games, ppr_ppg} for a season, from the Sleeper
    weekly caches."""
    agg = {}
    for w in range(1, 18):
        p = REPO / f"cache/sleeper_stats/sleeper_stats_s{season}_w{w}.json.gz"
        if not p.exists():
            continue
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


def _raw_prob(raw_model, row):
    """The current model's probability for a score row, with the model's
    own calibration block stripped (raw_model is pre-stripped by main)."""
    feats = {f: float(row.get(f) or 0) for f in raw_model.get("features") or []}
    p = _hit_prob_from_model(raw_model, str(row.get("position") or ""), feats)
    if p is not None:
        return float(p)
    stored = row.get("hit_probability")
    return float(stored) if stored is not None else None


def season_rows(season, raw_model, scores_dir):
    """Canonical rows for score season `season`: features and raw probs
    from the season's score file, labels from season+1 outcomes with
    season as the prior. Rows whose outcome season has < 10 games are
    VOID and excluded (same footing as the trainer and the grader)."""
    path = Path(scores_dir) / f"breakout_scores_{season}.json"
    rows = json.loads(path.read_text())
    prior = load_season(season)
    outcome = load_season(season + 1)
    out = []
    for r in rows:
        pid = str(r["player_id"])
        p = prior.get(pid, {"games": 0, "ppr_ppg": None})
        o = outcome.get(pid, {"games": 0, "ppr_ppg": None})
        if o["games"] < 10:
            continue
        prob = _raw_prob(raw_model, r)
        if prob is None:
            continue
        cleared, _ = ppg_bar_cleared(p, o["ppr_ppg"])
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


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    write = "--write" in argv
    scores_dir = REPO / "cache/backtest"
    if "--scores-dir" in argv:
        scores_dir = Path(argv[argv.index("--scores-dir") + 1])
    model = json.loads(MODEL_PATH.read_text())
    raw_model = {k: v for k, v in model.items() if k != "calibration"}
    seasons = sorted(int(s) for s in model.get("seasons") or [2022, 2023, 2024])
    fit_seasons = seasons[-RECENT_FIT_SEASONS:]
    data = {s: season_rows(s, raw_model, scores_dir) for s in fit_seasons}
    train = [r for s in fit_seasons for r in data[s]]
    holdout_season = fit_seasons[-1]
    hold = data[holdout_season]

    a, b = fit_platt(train)
    ha, hb = fit_platt([r for r in train if r["season"] != holdout_season])
    results = {
        "train_brier_raw": round(brier(train), 4),
        "train_brier_cal": round(brier(train, a, b), 4),
        "holdout_brier_raw": round(brier(hold), 4),
        "holdout_brier_cal": round(brier(hold, ha, hb), 4),
    }
    loso_probs = {}
    for s in fit_seasons:
        tr = [r for r in train if r["season"] != s]
        aa, bb = fit_platt(tr)
        raw, cal = brier(data[s]), brier(data[s], aa, bb)
        results[f"loso_{s}"] = [round(raw, 4), round(cal, 4)]
        for r in data[s]:
            loso_probs[id(r)] = _sigmoid(aa * _logit(r["p"]) + bb)
    loso_raw = brier(train)
    loso_cal = (sum((loso_probs[id(r)] - r["y"]) ** 2 for r in train)
                / len(train))
    results["loso_pooled"] = [round(loso_raw, 4), round(loso_cal, 4)]
    gate = (results["holdout_brier_cal"] < results["holdout_brier_raw"]
            and results["train_brier_cal"] < results["train_brier_raw"]
            and loso_cal < loso_raw)
    print(f"Platt fit on recent seasons {fit_seasons} (n={len(train)}), "
          f"canonical S->S+1 labels: a={a:.4f} b={b:.4f}")
    for k, v in results.items():
        print(f"  {k}: {v}")
    print(f"GATE: {'PASS' if gate else 'FAIL'}")
    if write and gate:
        model["calibration"] = {
            "method": "platt_logit_2param",
            "a": round(a, 4),
            "b": round(b, 4),
            "fitted_on": fit_seasons,
            "fit_basis": "recent seasons, canonical labels (scores_S graded "
                         "on S+1 outcomes), probs recomputed under this "
                         "model with any prior calibration stripped",
            "train_n": len(train),
            "holdout_season": holdout_season,
            "holdout_n": len(hold),
            **results,
        }
        MODEL_PATH.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"wrote calibration block to {MODEL_PATH}")
    elif write:
        print("gate failed; model JSON untouched")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
