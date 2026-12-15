#!/usr/bin/env python3
"""Grade QB breakout projections on ALL QB candidate rows, not just board rows.

Why this exists: QBs never reach the surfaced board in historical rebuilds
(best QB aggregate score ~38 vs the >=60 board logic), so the standard
board-based backtest grades zero QB projections and QB bias/calibration has
never been measurable. This harness grades every QB row a builder run emits
(min_score=0 output), matched to next-season actuals in
cache/player_history/usage_rows_{season}.json.

Definitions mirror the season backtest (audit section 8):
  projected PPG = season1_ppr / 17
  hit           = outcome PPG >= prior PPG x 1.15 and >= 7.0 PPG, >= 10 games

Usage:
    python -m data_building.breakout_engine.backtest_qb_candidates \
        --from-json /tmp/bt_new [--seasons 2022 2023 2024] [--usage-dir cache/player_history]

Prints per-season and pooled PPG bias / MAE for all QB candidates and for
the starter subset (prior PPG >= 7 and projected PPG >= 5), plus hit%
calibration (mean predicted vs actual hit rate) on rows with a prior PPG.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Optional


def _load_usage(usage_dir: str, season: int) -> dict:
    path = os.path.join(usage_dir, f"usage_rows_{season}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = json.load(f)
    out = {}
    for r in rows:
        pid = r.get("player_id") or r.get("id")
        if pid is not None and isinstance(r.get("usage"), dict):
            out[str(pid)] = r["usage"]
    return out


def grade_qb_candidates(from_json: str, seasons: list[int],
                        usage_dir: str) -> dict:
    """Return per-season + pooled QB grading stats (see module docstring)."""
    per_season: dict[int, dict] = {}
    pooled_rows: list[dict] = []

    for stats_season in seasons:
        path = os.path.join(from_json, f"breakout_scores_{stats_season}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows = json.load(f)
        if not rows:
            continue
        target_season = int(rows[0].get("season") or stats_season + 1)
        usage = _load_usage(usage_dir, target_season)
        graded = []
        for r in rows:
            if (r.get("position") or "").upper() != "QB":
                continue
            actual = usage.get(str(r.get("player_id")))
            if not actual or float(actual.get("games") or 0) < 1:
                continue
            graded.append({
                "player_name": r.get("player_name"),
                "pred_ppg": float(r.get("season1_ppr") or 0) / 17.0,
                "actual_ppg": float(actual.get("ppr_ppg") or 0),
                "games": float(actual.get("games") or 0),
                "prior_ppg": float(r.get("prev_ppr_ppg") or 0),
                "hit_prob": float(r.get("hit_probability") or 0),
            })
        per_season[stats_season] = _summarize(graded)
        per_season[stats_season]["target_season"] = target_season
        pooled_rows.extend(graded)

    return {"per_season": per_season, "pooled": _summarize(pooled_rows)}


def _summarize(rows: list[dict]) -> dict:
    def stats(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0, "bias": None, "mae": None}
        return {
            "n": len(sub),
            "bias": round(sum(r["pred_ppg"] - r["actual_ppg"] for r in sub) / len(sub), 2),
            "mae": round(sum(abs(r["pred_ppg"] - r["actual_ppg"]) for r in sub) / len(sub), 2),
        }

    out = {"all": stats(rows)}
    starter = [r for r in rows if r["prior_ppg"] >= 7 and r["pred_ppg"] >= 5]
    out["starter"] = stats(starter)
    hits = [r for r in rows if r["prior_ppg"] > 0]
    if hits:
        actual_hit = sum(
            1 for r in hits
            if r["games"] >= 10 and r["actual_ppg"] >= r["prior_ppg"] * 1.15
            and r["actual_ppg"] >= 7.0
        ) / len(hits)
        out["calibration"] = {
            "n": len(hits),
            "mean_pred_hit": round(sum(r["hit_prob"] for r in hits) / len(hits), 3),
            "actual_hit_rate": round(actual_hit, 3),
        }
    else:
        out["calibration"] = {"n": 0, "mean_pred_hit": None, "actual_hit_rate": None}
    return out


def _fmt(s: dict) -> str:
    if s.get("bias") is None:
        return "n=0"
    return f"n={s['n']} bias={s['bias']:+.2f} MAE={s['mae']:.2f}"


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-json", required=True,
                    help="Directory of breakout_scores_{season}.json builder output")
    ap.add_argument("--seasons", nargs="+", type=int, default=[2022, 2023, 2024],
                    help="Stats seasons to grade (target season = stats season + 1)")
    ap.add_argument("--usage-dir", default="cache/player_history",
                    help="Directory holding usage_rows_{season}.json actuals")
    args = ap.parse_args(argv)

    res = grade_qb_candidates(args.from_json, args.seasons, args.usage_dir)
    for stats_season, s in sorted(res["per_season"].items()):
        print(f"stats {stats_season} -> target {s['target_season']}: "
              f"all [{_fmt(s['all'])}]  starter [{_fmt(s['starter'])}]  "
              f"calib {s['calibration']}")
    p = res["pooled"]
    print(f"POOLED: all [{_fmt(p['all'])}]  starter [{_fmt(p['starter'])}]  "
          f"calib {p['calibration']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
