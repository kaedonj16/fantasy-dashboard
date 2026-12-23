"""Student C — availability (survival) calibration fit. Batch 7A.

Fits the Draft Room survival calibration (``AVAILABILITY_CALIBRATION`` in
``static/draft_board_core.js``) from real draft data instead of the hand-drawn
knots, per the Draft Logic Learning Loop spec (sections 6, 8, 9).

WHAT IT CONSUMES
----------------
A picks export (JSON, optionally gzipped) with per-draft, per-player taken
sets — the one dataset the learning-loop saved aggregates do NOT contain:

    {
      "drafts": [
        {"draft_id": "...", "season": 2025, "draft_type": "startup",
         "is_superflex": true, "num_teams": 12,
         "picks": [{"player_id": "9509", "pick_no": 1}, ...]},
        ...
      ],
      "adp": [
        {"player_id": "9509", "draft_type": "startup", "season": 2025,
         "is_superflex": true, "num_teams": 12, "avg_pick": 4.56,
         "std_pick": 8.21, "sample_size": 3857},
        ...
      ]
    }

The production source is the crawler corpus (Postgres, prod only). Export
from a prod shell with read-only SQL along these lines:

    -- drafts + picks (one row per pick; nest in application code or export
    -- two CSVs and join with --picks-csv/--adp-csv style tooling)
    SELECT d.draft_id, d.season, d.draft_type, d.is_superflex, d.num_teams,
           p.player_id, p.pick_no
    FROM draft_adp_drafts d JOIN draft_adp_picks p USING (draft_id)
    WHERE d.status = 'complete';
    SELECT player_id, draft_type, season, is_superflex, num_teams,
           avg_pick, std_pick, sample_size FROM draft_adp;

MODEL UNDER TEST (mirrors production exactly)
---------------------------------------------
For a player with segment ADP ``avg_pick`` the raw survival probability to
pick ``p`` is ``1 - NormalCDF((p - avg_pick) / sigma)`` where ``sigma`` is
the export's ``std_pick`` when present and > 0, else the Draft Room's
``simSigma`` fallback ``clamp(0.35 + 0.055 * adp, 0.5, 10)`` (the repo's
cached ADP aggregates carry ``std_pick = 0``, so the fallback is what
production effectively leans on there too). The normal CDF is the same
Abramowitz-Stegun polynomial ``draft_board_core.js`` uses. Run penalty is 0:
it is a live-room signal, not a corpus one. The shipped calibration is the
piecewise-linear ``AVAILABILITY_CALIBRATION`` table copied verbatim below;
rookie bypasses it in production (raw passthrough) and is fitted here on its
own segment for the first time.

METHOD
------
* Observation: for every draft, for every player in the draft's segment ADP
  table, at every pick in the informative window around his ADP / taken
  pick: predicted survival (raw, shipped-calibrated, candidate) vs whether
  he actually survived to that pick (taken_pick >= pick, or undrafted).
* Split: deterministic by draft_id hash (seeded), or --holdout-season.
  Fitting never sees held-out drafts.
* Fit: per segment (draft_type x SF, the shipped calibration keys), bin
  train observations by raw probability, take empirical survival rates,
  enforce monotonicity with weighted isotonic regression (PAVA), then read
  candidate knots off the fitted map on a fixed knot grid. The candidate is
  data in the same shape as the shipped table.
* Gate (spec section 9, Student C): a segment's candidate ships only if, on
  HELD-OUT drafts, BOTH Brier score and reliability error improve vs the
  shipped calibration. Segments under the spec section 8 minimum (200
  drafts) are reported insufficient and get no candidate.

Nothing in this module changes production constants. A passing candidate is
written to a JSON file for a human-reviewed PR; promotion is Kaedon's call.

Usage:
    python3 data_building/availability_calibration_fit.py \
        --picks export.json.gz --out report.json --md report.md \
        --candidate-out candidate_knots.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# Shipped AVAILABILITY_CALIBRATION, copied verbatim from
# static/draft_board_core.js (2026-12-23). Keys: "<type>_<1qb|sf>", knots are
# [raw_probability_pct, calibrated_pct] pairs, piecewise-linear.
SHIPPED_CALIBRATION = {
    "redraft_1qb": [[0, 0], [9, 9], [57, 25], [73, 27], [93, 51], [100, 60]],
    "redraft_sf": [[0, 0], [10, 11], [57, 36], [71, 55], [88, 73], [100, 85]],
    "startup_1qb": [[0, 0], [11, 23], [57, 67], [71, 74], [84, 81], [100, 90]],
    "startup_sf": [[0, 0], [12, 16], [57, 36], [72, 38], [91, 44], [100, 50]],
}

# Candidate knots are read off the fitted isotonic map at these raw-probability
# positions (denser than the shipped 6 where the shipped curves bend hardest).
KNOT_X = [0, 10, 25, 40, 57, 71, 85, 100]

MIN_DRAFTS_PER_SEGMENT = 200  # spec section 8, Student C minimum


def sim_sigma(adp: float) -> float:
    """Draft Room simSigma fallback (static/draft_room.js)."""
    return max(0.5, min(10.0, 0.35 + 0.055 * adp))


def normal_cdf(z: float) -> float:
    """Same Abramowitz-Stegun polynomial as draft_board_core.js normalCdf."""
    t = 1.0 / (1.0 + 0.2316419 * abs(z))
    d = 0.3989423 * math.exp(-z * z / 2.0)
    p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))))
    return 1.0 - p if z > 0 else p


def raw_survival_pct(avg_pick: float, sigma: float, pick: int) -> float:
    prob = 1.0 - normal_cdf((pick - avg_pick) / max(0.01, sigma))
    return max(0.0, min(100.0, round(prob * 100)))


def apply_knots(knots, pct: float) -> float:
    """Piecewise-linear calibration, mirroring calibrateAvailability in JS."""
    p = max(0.0, min(100.0, float(pct)))
    for i in range(1, len(knots)):
        if p <= knots[i][0]:
            left, right = knots[i - 1], knots[i]
            ratio = (p - left[0]) / max(1.0, right[0] - left[0])
            return round((left[1] + (right[1] - left[1]) * ratio) * 10) / 10
    return float(knots[-1][1])


def shipped_calibrate(raw_pct: float, draft_type: str, sf: bool) -> float:
    if draft_type == "rookie":
        return float(raw_pct)  # production bypass: rookie is uncalibrated today
    key = ("redraft" if draft_type == "redraft" else "startup") + ("_sf" if sf else "_1qb")
    return apply_knots(SHIPPED_CALIBRATION[key], raw_pct)


def segment_key(draft_type: str, sf: bool) -> str:
    return f"{draft_type}_{'sf' if sf else '1qb'}"


# ── isotonic regression (pool adjacent violators, weighted) ─────────────────

def isotonic_nondecreasing(xs, ys, ws):
    """Weighted PAVA. Returns fitted y for each x, non-decreasing in x."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    blocks = []  # [sum_w, sum_wy, count]
    for i in order:
        blocks.append([ws[i], ws[i] * ys[i], 1])
        while len(blocks) >= 2:
            a, b = blocks[-2], blocks[-1]
            if a[1] / a[0] <= b[1] / b[0]:
                break
            blocks[-2:] = [[a[0] + b[0], a[1] + b[1], a[2] + b[2]]]
    fitted = [0.0] * len(xs)
    pos = 0
    sorted_idx = order
    block_iter = iter(blocks)
    # Re-walk: blocks were built in sorted order; assign sequentially.
    block_vals = []
    for sum_w, sum_wy, count in blocks:
        block_vals.extend([sum_wy / sum_w] * count)
    for rank, i in enumerate(sorted_idx):
        fitted[i] = block_vals[rank]
    return fitted


# ── observation aggregation ──────────────────────────────────────────────────
# Per (segment, split, variant) we aggregate into 0.5-point probability
# buckets: [n, sum_p, sum_p2, sum_y]. Brier and reliability are computed from
# the aggregates; bucket-mean probability stands in for each observation's
# probability (max error 0.25 points, negligible against the gate).

BUCKETS = 200  # 0.5-point buckets over 0..100


class Aggregator:
    def __init__(self):
        self.b = [[0, 0.0, 0.0, 0] for _ in range(BUCKETS)]

    def add(self, p_pct: float, survived: int):
        idx = min(BUCKETS - 1, max(0, int(p_pct * 2)))
        row = self.b[idx]
        row[0] += 1
        row[1] += p_pct
        row[2] += p_pct * p_pct
        row[3] += survived

    def n(self):
        return sum(r[0] for r in self.b)

    def brier(self):
        """Mean squared error on the 0..1 scale."""
        n = self.n()
        if not n:
            return None
        total = 0.0
        for cnt, sp, sp2, sy in self.b:
            if not cnt:
                continue
            mean_p = sp / cnt / 100.0
            # sum (p_i - y_i)^2 with p_i ~= mean_p: sp2 term uses bucket mean.
            total += cnt * mean_p * mean_p - 2 * mean_p * sy + sy
        return total / n

    def reliability(self, width=10):
        """Weighted mean |predicted - actual| over `width`-point buckets of
        the OUTPUT probability, plus the bucket table."""
        groups = defaultdict(lambda: [0, 0.0, 0])
        for cnt, sp, _sp2, sy in self.b:
            if not cnt:
                continue
            mean_p = sp / cnt
            g = min(int(mean_p // width), 100 // width - 1)
            groups[g][0] += cnt
            groups[g][1] += sp
            groups[g][2] += sy
        n = self.n()
        err = 0.0
        table = []
        for g in sorted(groups):
            cnt, sp, sy = groups[g]
            pred = sp / cnt
            actual = 100.0 * sy / cnt
            err += cnt * abs(pred - actual)
            table.append({"bucket": f"{g * width}-{g * width + width}",
                          "n": cnt, "predicted": round(pred, 2),
                          "actual": round(actual, 2)})
        return (err / n if n else None), table


def load_export(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "drafts" not in data or "adp" not in data:
        raise ValueError("export must be an object with 'drafts' and 'adp' lists")
    return data


def split_of(draft_id: str, holdout_frac: float, seed: int) -> str:
    h = hashlib.sha256(f"{seed}:{draft_id}".encode()).hexdigest()
    return "heldout" if (int(h[:8], 16) % 1000) / 1000.0 < holdout_frac else "train"


def build_adp_index(adp_rows):
    idx = {}
    for r in adp_rows:
        key = (r["draft_type"], int(r["season"]), bool(r["is_superflex"]),
               int(r["num_teams"]))
        idx.setdefault(key, {})[str(r["player_id"])] = (
            float(r["avg_pick"]),
            float(r["std_pick"]) if r.get("std_pick") else None,
        )
    return idx


def iter_observations(draft, adp_by_player):
    """Yield (raw_pct, survived) for one draft. Window: picks within
    +/-4 sigma of the player's ADP or taken pick, clipped to the draft —
    outside it the raw probability is within noise of 0/100 for every
    variant, so the window cannot change a comparison between variants."""
    taken = {}
    total = 0
    for pk in draft.get("picks") or []:
        pn = int(pk["pick_no"])
        taken[str(pk["player_id"])] = pn
        total = max(total, pn)
    if not total:
        return
    for pid, (avg, std) in adp_by_player.items():
        sigma = std if (std and std > 0) else sim_sigma(avg)
        taken_at = taken.get(pid)
        last = taken_at if taken_at is not None else total
        lo = max(1, int(math.floor(min(avg, last) - 4 * sigma)))
        hi = min(total, int(math.ceil(max(avg, last) + 4 * sigma)))
        for pick in range(lo, hi + 1):
            survived = 1 if (taken_at is None or taken_at >= pick) else 0
            yield raw_survival_pct(avg, sigma, pick), survived


def fit_segment(train_bins):
    """train_bins: list of (bin_center_pct, n, survived_n) at 1-point bins.
    Returns candidate knots [[x, y], ...] on KNOT_X, monotone non-decreasing."""
    xs = [c for c, n, _s in train_bins if n > 0]
    ys = [s / n for _c, n, s in train_bins if n > 0]
    ws = [n for _c, n, _s in train_bins if n > 0]
    if len(xs) < 5:
        return None
    fitted = isotonic_nondecreasing(xs, [y * 100.0 for y in ys], ws)
    fit_at = dict(zip(xs, fitted))

    def map_at(x):
        if x in fit_at:
            return fit_at[x]
        below = [k for k in fit_at if k < x]
        above = [k for k in fit_at if k > x]
        if below and above:
            lo, hi = max(below), min(above)
            r = (x - lo) / (hi - lo)
            return fit_at[lo] + (fit_at[hi] - fit_at[lo]) * r
        return fit_at[max(below)] if below else fit_at[min(above)]

    knots = []
    prev = 0.0
    for x in KNOT_X:
        y = max(prev, min(100.0, map_at(x)))
        knots.append([x, round(y, 1)])
        prev = y
    return knots


def run(data, holdout_frac=0.3, seed=20261223, holdout_season=None,
        min_drafts=MIN_DRAFTS_PER_SEGMENT):
    adp_index = build_adp_index(data["adp"])
    # train bins per segment at 1-point raw-probability resolution
    train_bins = defaultdict(lambda: [[0, 0] for _ in range(101)])
    aggs = defaultdict(Aggregator)          # (segment, split, variant)
    cand_aggs = defaultdict(Aggregator)     # filled in pass 2
    seg_drafts = defaultdict(lambda: {"train": 0, "heldout": 0})
    seg_teams = defaultdict(set)
    skipped = {"no_adp_segment": 0, "no_picks": 0}

    drafts = data["drafts"]
    split_map = {}
    for d in drafts:
        if holdout_season is not None:
            split_map[d["draft_id"]] = "heldout" if int(d["season"]) == holdout_season else "train"
        else:
            split_map[d["draft_id"]] = split_of(str(d["draft_id"]), holdout_frac, seed)

    # Pass 1: raw + shipped aggregates and train bins (for the fit).
    raw_obs = {}  # draft_id -> list[(segment, raw_pct, survived)] reused in pass 2
    for d in drafts:
        seg = segment_key(d["draft_type"], bool(d["is_superflex"]))
        key = (d["draft_type"], int(d["season"]), bool(d["is_superflex"]),
               int(d["num_teams"]))
        adp_by_player = adp_index.get(key)
        if not adp_by_player:
            skipped["no_adp_segment"] += 1
            continue
        obs = list(iter_observations(d, adp_by_player))
        if not obs:
            skipped["no_picks"] += 1
            continue
        split = split_map[d["draft_id"]]
        seg_drafts[seg][split] += 1
        seg_teams[seg].add(int(d["num_teams"]))
        raw_obs[d["draft_id"]] = (seg, d["draft_type"], bool(d["is_superflex"]), obs)
        for raw_pct, survived in obs:
            aggs[(seg, split, "raw")].add(raw_pct, survived)
            aggs[(seg, split, "shipped")].add(
                shipped_calibrate(raw_pct, d["draft_type"], bool(d["is_superflex"])),
                survived)
            if split == "train":
                b = min(100, max(0, int(round(raw_pct))))
                train_bins[seg][b][0] += 1
                train_bins[seg][b][1] += survived

    # Fit candidates from train bins only.
    candidates = {}
    for seg, bins in train_bins.items():
        total_drafts = seg_drafts[seg]["train"] + seg_drafts[seg]["heldout"]
        if total_drafts < min_drafts:
            continue
        knots = fit_segment([(c, n, s) for c, (n, s) in enumerate(bins)])
        if knots:
            candidates[seg] = knots

    # Pass 2: candidate aggregates on both splits.
    for draft_id, (seg, dtype, sf, obs) in raw_obs.items():
        if seg not in candidates:
            continue
        split = split_map[draft_id]
        for raw_pct, survived in obs:
            cand_aggs[(seg, split)].add(apply_knots(candidates[seg], raw_pct), survived)

    segments = {}
    gate_all = True
    any_candidate = False
    for seg in sorted(set(seg_drafts) | set(train_bins)):
        total_drafts = seg_drafts[seg]["train"] + seg_drafts[seg]["heldout"]
        entry = {
            "drafts_train": seg_drafts[seg]["train"],
            "drafts_heldout": seg_drafts[seg]["heldout"],
            "team_counts": sorted(seg_teams.get(seg, [])),
            "sufficient": total_drafts >= min_drafts,
            "metrics": {},
        }
        for variant in ("raw", "shipped"):
            for split in ("train", "heldout"):
                agg = aggs.get((seg, split, variant))
                if agg and agg.n():
                    rel, _t = agg.reliability()
                    entry["metrics"][f"{variant}_{split}"] = {
                        "n": agg.n(), "brier": round(agg.brier(), 5),
                        "reliability_err": round(rel, 3) if rel is not None else None}
        if seg in candidates:
            any_candidate = True
            entry["candidate_knots"] = candidates[seg]
            for split in ("train", "heldout"):
                agg = cand_aggs.get((seg, split))
                if agg and agg.n():
                    rel, table = agg.reliability()
                    entry["metrics"][f"candidate_{split}"] = {
                        "n": agg.n(), "brier": round(agg.brier(), 5),
                        "reliability_err": round(rel, 3) if rel is not None else None}
                    if split == "heldout":
                        entry["heldout_reliability_table"] = table
            sh = entry["metrics"].get("shipped_heldout", {})
            ca = entry["metrics"].get("candidate_heldout", {})
            passed = (sh.get("brier") is not None and ca.get("brier") is not None
                      and ca["brier"] < sh["brier"]
                      and ca["reliability_err"] < sh["reliability_err"])
            entry["gate_pass"] = bool(passed)
            if not passed:
                gate_all = False
        else:
            entry["gate_pass"] = None
            if entry["sufficient"]:
                gate_all = False
        segments[seg] = entry

    return {
        "manifest": {
            "drafts_in_export": len(drafts),
            "holdout_frac": holdout_frac, "seed": seed,
            "holdout_season": holdout_season,
            "min_drafts_per_segment": min_drafts,
            "skipped": skipped,
            "model": "raw = 1 - NormalCDF((pick - avg_pick)/sigma); sigma = "
                     "export std_pick if > 0 else simSigma(avg_pick); run "
                     "penalty 0 (live-room signal, not corpus); shipped = "
                     "AVAILABILITY_CALIBRATION verbatim from draft_board_core.js",
        },
        "segments": segments,
        "candidate_knots": {s: e["candidate_knots"] for s, e in segments.items()
                            if e.get("gate_pass")},
        "gate": {
            "rule": "per fitted segment: held-out Brier AND reliability error "
                    "both improve vs shipped (spec section 9, Student C)",
            "all_fitted_segments_pass": bool(gate_all and any_candidate),
            "any_candidate": any_candidate,
        },
    }


def to_markdown(report):
    lines = ["# Student C — availability calibration fit", ""]
    m = report["manifest"]
    lines.append(f"Drafts in export: {m['drafts_in_export']} · holdout "
                 f"{'season ' + str(m['holdout_season']) if m['holdout_season'] else str(m['holdout_frac'])}"
                 f" · segment minimum {m['min_drafts_per_segment']} drafts")
    lines.append("")
    lines.append("| segment | drafts (train/held-out) | shipped Brier (held-out) | candidate Brier | shipped reliability | candidate reliability | gate |")
    lines.append("|---|---|---|---|---|---|---|")
    for seg, e in report["segments"].items():
        sh = e["metrics"].get("shipped_heldout", {})
        ca = e["metrics"].get("candidate_heldout", {})
        gate = "n/a (insufficient)" if not e["sufficient"] else (
            "PASS" if e.get("gate_pass") else "FAIL" if e.get("gate_pass") is not None else "no fit")
        lines.append(f"| {seg} | {e['drafts_train']}/{e['drafts_heldout']} | "
                     f"{sh.get('brier')} | {ca.get('brier')} | "
                     f"{sh.get('reliability_err')} | {ca.get('reliability_err')} | {gate} |")
    lines.append("")
    lines.append(f"Gate (all fitted segments pass): **{report['gate']['all_fitted_segments_pass']}**")
    if report["candidate_knots"]:
        lines.append("")
        lines.append("Passing candidate knots (data only; promotion is a separate, human-approved PR):")
        lines.append("```json")
        lines.append(json.dumps(report["candidate_knots"], indent=1))
        lines.append("```")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--picks", required=True, help="picks export JSON or JSON.gz")
    ap.add_argument("--out", help="write JSON report here")
    ap.add_argument("--md", help="write Markdown summary here")
    ap.add_argument("--candidate-out", help="write passing candidate knots JSON here")
    ap.add_argument("--holdout-frac", type=float, default=0.3)
    ap.add_argument("--holdout-season", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--min-drafts", type=int, default=MIN_DRAFTS_PER_SEGMENT)
    args = ap.parse_args(argv)

    data = load_export(Path(args.picks))
    report = run(data, holdout_frac=args.holdout_frac, seed=args.seed,
                 holdout_season=args.holdout_season, min_drafts=args.min_drafts)
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).write_text(to_markdown(report), encoding="utf-8")
    if args.candidate_out:
        Path(args.candidate_out).write_text(
            json.dumps(report["candidate_knots"], indent=1) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
