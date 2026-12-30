"""Champion/challenger retrain: only adopt a newly trained hit-probability model
if it actually beats the incumbent on a held-out backtest.

Why: train_hit_probability writes hit_probability_model.json unconditionally, so
a retrain on thin/noisy data can silently ship a WORSE model (this has bitten the
project before). This wraps the retrain in an adoption gate:

  1. Train a CHALLENGER model to a temp file (never touches the live model).
  2. Evaluate the incumbent (CHAMPION) and the challenger on the expanded
     graded pool (score seasons 2016-2024 by default, canonical breakout
     labels), using model_health's ranking metrics (breakout AUC +
     Precision@10). Per-season slices are printed as diagnostics only.
  3. Adopt the challenger ONLY if its gate metric beats the champion's by >=
     --margin with a paired-bootstrap interval that excludes zero, AND its
     Brier is not materially worse. If the interval covers zero the verdict
     is HOLD (too close to call): the champion stays, the challenger is not
     rejected, and the answer is more outcome data — the pre-2026-12-30 gate
     coin-flipped KEEP/ADOPT between rebuilds on the thin 2022-2024 footing
     (n=114), which is why the footing and the interval exist.

With no incumbent yet, the challenger is adopted unconditionally (bootstrap).

Adoption is a dry-run by default; pass --apply to actually overwrite the live
model. Intended to run once per offseason (after new outcome data lands) so the
model improves automatically as seasons accumulate — safely.

Usage
-----
    # offline, from pre-built score JSONs:
    python -m data_building.breakout_engine.retrain_guarded \
        --seasons 2022 2023 --eval-seasons 2022 2023 2024 \
        --scores-json cache/breakout_scores --target breakout --apply

    # against the DB (Render): omit --scores-json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_building.breakout_engine import model_health as mh
from data_building.breakout_engine.train_hit_probability import MODEL_PATH


def _train_challenger(seasons, scores_json, out_path, passthrough) -> bool:
    """Run the trainer to `out_path`. Returns True on success."""
    cmd = [sys.executable, "-m", "data_building.breakout_engine.train_hit_probability",
           "--seasons", *[str(s) for s in seasons], "--out", str(out_path), "--write"]
    if scores_json:
        cmd += ["--scores-json", scores_json]
    cmd += passthrough
    print(f"[gate] training challenger: {' '.join(cmd)}\n")
    res = subprocess.run(cmd)
    return res.returncode == 0 and Path(out_path).exists()


def _load_model(path) -> dict | None:
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        return m if isinstance(m, dict) and m.get("positions") else None
    except (OSError, ValueError):
        return None


def _evaluate(rows_by_season, model, label):
    m = mh.pooled_metrics(rows_by_season, lambda r: mh.prob_under_model(r, model))
    g = mh.gate_metric(m)
    auc = m["auc"]
    print(f"  {label:<12} gate={g:.3f}  AUC={('n/a' if auc is None else f'{auc:.3f}')}  "
          f"meanP@10={m['mean_p_at_10']*100:.1f}%  Brier={m['brier']:.3f}")
    return g, m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seasons", type=int, nargs="+", required=True,
                    help="training seasons S (labels from S+1)")
    ap.add_argument("--eval-seasons", type=int, nargs="+", default=None,
                    help="seasons to judge champion vs challenger on (default: the "
                         "expanded graded pool, score seasons 2016-2024)")
    ap.add_argument("--scores-json", default=None,
                    help="dir of breakout_scores_{S}.json (else read the DB)")
    ap.add_argument("--min-score", type=float, default=45.0,
                    help="min breakout score for the eval pool (default 45 ~ board-quality; "
                         "champion vs challenger is judged on the pool users see)")
    ap.add_argument("--margin", type=float, default=0.005,
                    help="challenger must beat the champion's gate metric by at least "
                         "this much to be adopted (default 0.005, avoids churn on noise)")
    ap.add_argument("--brier-tolerance", type=float, default=0.01,
                    help="reject a challenger whose Brier is worse than the champion's "
                         "by more than this, even if its gate metric wins (default 0.01)")
    ap.add_argument("--apply", action="store_true",
                    help="actually overwrite the live model on adoption (default: dry-run)")
    # trainer passthrough
    ap.add_argument("--target", choices=("top_n", "breakout"), default="breakout")
    # Canonical label defaults (same hit definition the gate grades against
    # and season_grading uses): >= 1.15x prior PPG, no absolute-delta leg.
    # The old defaults (1.40 / +3.5) trained challengers on a different
    # target than they were graded on (study, 2026-12-30).
    ap.add_argument("--growth", type=float, default=1.15)
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--allow-negative", action="store_true")
    # hardened-gate knobs
    ap.add_argument("--bootstrap-resamples", type=int, default=mh.GATE_BOOTSTRAP_RESAMPLES,
                    help="paired-bootstrap resamples for the gate interval (default 2000)")
    ap.add_argument("--bootstrap-seed", type=int, default=mh.GATE_BOOTSTRAP_SEED,
                    help="bootstrap RNG seed (fixed by default so verdicts are reproducible)")
    args = ap.parse_args()

    eval_seasons = args.eval_seasons or list(mh.GATE_EVAL_SEASONS)
    passthrough = ["--target", args.target, "--growth", str(args.growth),
                   "--min-delta", str(args.min_delta), "--C", str(args.C)]
    if args.allow_negative:
        passthrough.append("--allow-negative")

    # Load eval data once.
    rows_by_season = {}
    for s in eval_seasons:
        try:
            rows_by_season[s] = mh.load_eval_rows(s, args.scores_json, args.min_score)
        except FileNotFoundError as e:
            print(f"[gate] eval season {s}: {e} — skipping")
    if not any(rows_by_season.values()):
        print("[gate] no evaluable seasons — aborting")
        return 1

    # Train the challenger to a temp file.
    with tempfile.TemporaryDirectory() as td:
        challenger_path = Path(td) / "challenger.json"
        if not _train_challenger(args.seasons, args.scores_json, challenger_path, passthrough):
            print("[gate] challenger training failed — keeping champion")
            return 1
        challenger = _load_model(challenger_path)
        if challenger is None:
            print("[gate] challenger model unusable — keeping champion")
            return 1

        champion = _load_model(MODEL_PATH)

        print("\n[gate] evaluation on seasons "
              f"{sorted(rows_by_season)} (pooled expanded pool is the verdict; "
              "per-season slices below are diagnostics only):")
        hold = False
        if champion is None:
            print("  (no incumbent model — challenger adopted by default)")
            _evaluate(rows_by_season, challenger, "challenger")
            decision, reason = True, "bootstrap (no champion)"
        else:
            _, champ_m = _evaluate(rows_by_season, champion, "champion")
            _, chal_m = _evaluate(rows_by_season, challenger, "challenger")
            boot = mh.gate_bootstrap(
                rows_by_season,
                lambda r: mh.prob_under_model(r, champion),
                lambda r: mh.prob_under_model(r, challenger),
                resamples=args.bootstrap_resamples, seed=args.bootstrap_seed)
            print("\n  per-season gate (diagnostic only — cannot veto):")
            for s in boot["seasons"]:
                print(f"    {s}: champion {boot['per_season']['champion'][s]:.3f}  "
                      f"challenger {boot['per_season']['challenger'][s]:.3f}")
            if boot["ci_low"] is not None:
                print(f"\n  bootstrap: delta {boot['delta']:+.3f}, "
                      f"95% CI [{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}] "
                      f"({boot['valid_resamples']}/{boot['resamples']} resamples, "
                      f"n={boot['n']} over {len(boot['seasons'])} seasons)")
            else:
                print(f"\n  bootstrap: interval unavailable "
                      f"({boot['valid_resamples']}/{boot['resamples']} valid resamples)")
            verdict, reason = mh.gate_decision(champ_m, chal_m, boot,
                                               margin=args.margin,
                                               brier_tolerance=args.brier_tolerance)
            decision = verdict == "ADOPT"
            hold = verdict == "HOLD"

        print()
        if decision:
            print(f"[gate] ADOPT challenger — {reason}")
            if args.apply:
                MODEL_PATH.write_text(challenger_path.read_text(encoding="utf-8"),
                                      encoding="utf-8")
                print(f"[gate] wrote new model -> {MODEL_PATH}")
            else:
                print("[gate] dry-run: pass --apply to overwrite the live model")
        elif hold:
            print(f"[gate] HOLD — {reason}")
            print("[gate] too close to call: champion kept, challenger NOT rejected; "
                  "re-run when more outcome data lands")
        else:
            print(f"[gate] KEEP champion — {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
