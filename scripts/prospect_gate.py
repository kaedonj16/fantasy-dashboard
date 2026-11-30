#!/usr/bin/env python3
"""Prospect-model release gate (the committed harness).

Grades a frozen gate frame (rows with "_prospect", "name",
"draft_year", "position" and NFL outcome fields, e.g. gate_rows_v8)
through prospect_model.score_prospect, then reports per position:

  - Pearson / Spearman of grade vs PPR per completed NFL season
  - bust_ge70: share of bust-tier players graded >= 70
  - vs draft slot: Spearman of -log(pick) alone, and the partial
    Spearman of grade controlling for pick (does the grade know
    anything the draft did not?)
  - with --base-ref: the paired-bootstrap 90% interval on the
    Spearman delta, base -> candidate, and a SHIP / NOISE verdict

The statistics live in data_building/rookie_pipeline/gate.py.

Splits
------
--split tune (default) reads every class EXCEPT gate.HOLDOUT_CLASSES.
Iterate here. --split holdout reads only the frozen classes; it needs
--label and appends the look to docs/prospect-gate-holdout-looks.jsonl,
which is committed, so the number of times the holdout was read is on
the record. Read it once per release candidate, not per idea.

Usage
-----
    # tuning read of the working tree
    python scripts/prospect_gate.py --frame ~/workspace/prospect-runs/gate_rows_v8.json

    # is the change since 3.16 real? (grades base from a git worktree)
    python scripts/prospect_gate.py --base-ref <3.16 commit>

    # release sign-off on the holdout, then record it
    python scripts/prospect_gate.py --split holdout --base-ref <base> \\
        --label "3.18 candidate" --record 3.18

Frame path: --frame, else $PROSPECT_GATE_FRAME, else
~/workspace/prospect-runs/gate_rows_v8.json.

Picks: taken from the row (pick / draft_pick / draft_number /
overall_pick, row or _prospect) else joined from --picks-csv, else
from the nflverse draft_picks release (network). Undrafted rows stay
in the grade metrics and drop out of the draft-slot metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

import numpy as np  # noqa: E402

from data_building.rookie_pipeline import gate as G  # noqa: E402

LOOKS_LOG = os.path.join(_REPO, "docs", "prospect-gate-holdout-looks.jsonl")
RELEASE_LOG = os.path.join(_REPO, "docs", "prospect-model-releases.md")
DEFAULT_FRAME = os.path.expanduser(
    "~/workspace/prospect-runs/gate_rows_v8.json")
_PICK_KEYS = ("pick", "draft_pick", "draft_number", "overall_pick")


# ─────────────────────────────────────────────────────────────────────
# Frame
# ─────────────────────────────────────────────────────────────────────

def frame_path(arg: Optional[str]) -> str:
    p = arg or os.environ.get("PROSPECT_GATE_FRAME") or DEFAULT_FRAME
    p = os.path.expanduser(p)
    if not os.path.exists(p):
        sys.exit(f"prospect_gate: frame not found at {p} "
                 "(pass --frame or set PROSPECT_GATE_FRAME)")
    return p


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_key(r: Dict[str, Any]) -> str:
    return f"{r.get('name')}|{r.get('draft_year')}"


# ─────────────────────────────────────────────────────────────────────
# Grading (in a subprocess so a git ref grades with its own code)
# ─────────────────────────────────────────────────────────────────────

_GRADE_SNIPPET = r"""
import copy, json, sys
sys.path.insert(0, sys.argv[1])
from data_building.rookie_pipeline import prospect_model as pm
rows = json.load(open(sys.argv[2]))
out = {"model_version": getattr(pm, "MODEL_VERSION", "?"), "grades": {}}
for r in rows:
    p = r.get("_prospect")
    if not p:
        continue
    sc = pm.score_prospect(copy.deepcopy(p), None, skip_sagarin=True)
    pos = (pm._college_position_for(p) if hasattr(pm, "_college_position_for")
           else None) or r.get("position")
    out["grades"][f"{r.get('name')}|{r.get('draft_year')}"] = [
        sc.get("prospect_score"), pos]
json.dump(out, sys.stdout)
"""


def grade_frame(frame: str, repo_dir: str) -> Dict[str, Any]:
    env = dict(os.environ, PYTHONPATH=repo_dir, PROSPECT_MODEL="v3")
    res = subprocess.run(
        [sys.executable, "-c", _GRADE_SNIPPET, repo_dir, frame],
        cwd=repo_dir, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"prospect_gate: grading failed in {repo_dir}:\n"
                 f"{res.stderr[-4000:]}")
    # The model prints progress lines; the JSON is the last line.
    last = res.stdout.strip().splitlines()[-1]
    return json.loads(last)


def grade_at_ref(frame: str, ref: str) -> Dict[str, Any]:
    tmp = tempfile.mkdtemp(prefix="prospect-gate-")
    wt = os.path.join(tmp, "wt")
    subprocess.run(["git", "-C", _REPO, "worktree", "add", "--detach",
                    wt, ref], check=True, capture_output=True)
    try:
        return grade_frame(frame, wt)
    finally:
        subprocess.run(["git", "-C", _REPO, "worktree", "remove",
                        "--force", wt], capture_output=True)


# ─────────────────────────────────────────────────────────────────────
# Picks
# ─────────────────────────────────────────────────────────────────────

def _norm(name: str) -> str:
    n = (name or "").lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", n)
    return re.sub(r"[^a-z]", "", n)


def _row_pick(r: Dict[str, Any]) -> Optional[float]:
    for src in (r, r.get("_prospect") or {}):
        for k in _PICK_KEYS:
            v = src.get(k)
            try:
                if v not in (None, "") and float(v) > 0:
                    return float(v)
            except (TypeError, ValueError):
                pass
    return None


def load_pick_map(csv_path: Optional[str]) -> Dict[str, float]:
    if csv_path:
        import csv
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        from data_building.rookie_pipeline.historical_calibration import (
            _fetch_csv, _NFLVERSE_DRAFT_PICKS)
        rows = _fetch_csv(_NFLVERSE_DRAFT_PICKS)
    out: Dict[str, float] = {}
    for d in rows:
        try:
            season, pick = int(d.get("season")), float(d.get("pick"))
        except (TypeError, ValueError):
            continue
        name = d.get("pfr_player_name") or d.get("cfb_player_name") or ""
        out[f"{_norm(name)}|{season}"] = pick
    return out


def attach_picks(rows: List[Dict[str, Any]], csv_path: Optional[str],
                 allow_fetch: bool) -> int:
    missing = [r for r in rows if _row_pick(r) is None]
    pmap: Dict[str, float] = {}
    if missing and (csv_path or allow_fetch):
        try:
            pmap = load_pick_map(csv_path)
        except Exception as e:  # network or file trouble: degrade
            print(f"[gate] draft-pick join unavailable ({e}); "
                  "draft-slot metrics use row picks only")
    n = 0
    for r in rows:
        p = _row_pick(r)
        if p is None:
            p = pmap.get(f"{_norm(r.get('name', ''))}|{r.get('draft_year')}")
        r["_pick"] = p
        n += p is not None
    return n


# ─────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────

def evaluate(rows: List[Dict[str, Any]], cand: Dict[str, Any],
             base: Optional[Dict[str, Any]], last_completed: int,
             cum_is_completed: bool,
             outcome_key: Optional[str] = None) -> Dict[str, Any]:
    by_pos: Dict[str, Dict[str, list]] = {}
    dropped = 0
    for r in rows:
        if cum_is_completed:
            r["_cum_is_completed"] = True
        if outcome_key:
            v = r.get(outcome_key)
            y = float(v) if v is not None else None
        else:
            y = G.outcome_per_season(r, last_completed)
        k = row_key(r)
        cg = cand["grades"].get(k)
        if y is None or cg is None or cg[0] is None:
            dropped += 1
            continue
        if G.completed_seasons(int(r["draft_year"]), last_completed) \
                < G.MIN_COMPLETED_SEASONS:
            dropped += 1
            continue
        pos = cg[1] or r.get("position")
        if base is not None:
            bg = base["grades"].get(k)
            if bg is None or bg[0] is None:
                dropped += 1
                continue
        d = by_pos.setdefault(pos, {"g": [], "y": [], "t": [], "p": [],
                                    "b": []})
        d["g"].append(float(cg[0]))
        d["y"].append(float(y))
        d["t"].append(r.get("outcome_tier") or r.get("tier"))
        d["p"].append(r.get("_pick"))
        if base is not None:
            d["b"].append(float(base["grades"][k][0]))

    report: Dict[str, Any] = {"dropped": dropped, "positions": {}}
    for pos in G.POSITIONS:
        d = by_pos.get(pos)
        if not d or len(d["g"]) < 10:
            continue
        m = G.position_metrics(d["g"], d["y"], d["t"], d["p"])
        idx = [i for i, p in enumerate(d["p"]) if p]
        if len(idx) >= 10:
            m["partial_ci"] = G.bootstrap_partial_vs_pick(
                [d["g"][i] for i in idx], [d["y"][i] for i in idx],
                [d["p"][i] for i in idx])
        if base is not None:
            m["base"] = G.position_metrics(d["b"], d["y"], d["t"])
            m["delta_spearman"] = G.paired_bootstrap_delta(
                d["b"], d["g"], d["y"], "spearman")
            m["delta_pearson"] = G.paired_bootstrap_delta(
                d["b"], d["g"], d["y"], "pearson")
        report["positions"][pos] = m
    return report


def _f(v, fmt="{:+.3f}"):
    return "  n/a" if v is None or v != v else fmt.format(v)


def print_report(rep: Dict[str, Any], cand_v: str, base_v: Optional[str],
                 split: str, frame_sha: str, last_completed: int) -> None:
    print(f"\nProspect gate: {cand_v}"
          + (f" vs base {base_v}" if base_v else "")
          + f" | split={split} | last completed NFL season {last_completed}"
          + f" | frame sha256 {frame_sha[:12]}")
    print(f"Outcome: PPR per completed season, first <= {G.NFL_LOOKBACK}; "
          f"classes with < {G.MIN_COMPLETED_SEASONS} completed seasons "
          f"dropped. Rows dropped: {rep['dropped']}")
    print(f"\n{'Pos':<4} {'n':>4} {'Pearson':>8} {'Spearman':>9} "
          f"{'Bust>=70':>9}  {'Pick-only':>9} {'Grade|pick':>11} "
          f"{'90% CI':>17}")
    for pos, m in rep["positions"].items():
        ci = m.get("partial_ci")
        ci_s = (f"[{ci['lo']:+.3f}, {ci['hi']:+.3f}]" if ci else "")
        print(f"{pos:<4} {m['n']:>4} {_f(m['pearson']):>8} "
              f"{_f(m['spearman']):>9} {_f(m['bust_ge_band'], '{:.1f}'):>9}  "
              f"{_f(m.get('pick_spearman')):>9} "
              f"{_f(m.get('partial_vs_pick')):>11} {ci_s:>17}")
    print("  Grade|pick = partial Spearman of grade and outcome holding "
          "draft slot fixed. CI above 0 = the grade knows something the "
          "draft did not.")
    if base_v:
        print(f"\nChange {base_v} -> {cand_v} (paired bootstrap, "
              f"{G.BOOT_ITERS} iters, {int(G.CI_LEVEL * 100)}% CI)")
        print(f"{'Pos':<4} {'dSpearman':>10} {'90% CI':>19} {'verdict':>8}"
              f"   {'dPearson':>9} {'90% CI':>19}")
        for pos, m in rep["positions"].items():
            ds, dp = m["delta_spearman"], m["delta_pearson"]
            print(f"{pos:<4} {ds['delta']:>+10.4f} "
                  f"[{ds['lo']:+.4f}, {ds['hi']:+.4f}] "
                  f"{G.verdict(ds['lo'], ds['hi']):>8}   {dp['delta']:>+9.4f} "
                  f"[{dp['lo']:+.4f}, {dp['hi']:+.4f}]")


def log_look(label: str, cand_v: str, base_v: Optional[str],
             frame_sha: str, rep: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(LOOKS_LOG), exist_ok=True)
    entry = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label, "candidate": cand_v, "base": base_v,
        "holdout_classes": list(G.HOLDOUT_CLASSES),
        "frame_sha256": frame_sha,
        "spearman": {p: round(m["spearman"], 4)
                     for p, m in rep["positions"].items()},
    }
    if rep.get("market"):
        entry["market"] = rep["market"]
    with open(LOOKS_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    with open(LOOKS_LOG) as f:
        n = sum(1 for _ in f)
    print(f"\n[gate] holdout look #{n} logged to "
          f"{os.path.relpath(LOOKS_LOG, _REPO)} (commit it)")


def record_release(version: str, split: str, frame_sha: str,
                   rep: Dict[str, Any], base_v: Optional[str]) -> None:
    cells = []
    for pos in G.POSITIONS:
        m = rep["positions"].get(pos)
        if not m:
            cells.append("n/a")
            continue
        s = f"{m['pearson']:.3f}/{m['spearman']:.3f}"
        if "delta_spearman" in m:
            s += f" ({G.verdict(m['delta_spearman']['lo'], m['delta_spearman']['hi'])})"
        cells.append(s)
    line = (f"| {version} | {date.today().isoformat()} | {split} | "
            f"{base_v or '-'} | " + " | ".join(cells)
            + f" | `{frame_sha[:12]}` |\n")
    with open(RELEASE_LOG, "a") as f:
        f.write(line)
    print(f"[gate] recorded {version} in "
          f"{os.path.relpath(RELEASE_LOG, _REPO)}")


# ─────────────────────────────────────────────────────────────────────
# --market: does blending a pre-draft market read beat the grade?
# ─────────────────────────────────────────────────────────────────────

def _collect(rows, cand, last, cum_is_completed, outcome_key):
    """{pos: {"g","y","p"}} for usable rows; undrafted -> UNDRAFTED_PICK."""
    out: Dict[str, Dict[str, list]] = {}
    for r in rows:
        if cum_is_completed:
            r["_cum_is_completed"] = True
        if outcome_key:
            v = r.get(outcome_key)
            y = float(v) if v is not None else None
        else:
            y = G.outcome_per_season(r, last)
        cg = cand["grades"].get(row_key(r))
        if y is None or cg is None or cg[0] is None:
            continue
        if G.completed_seasons(int(r["draft_year"]), last) \
                < G.MIN_COMPLETED_SEASONS:
            continue
        pos = cg[1] or r.get("position")
        d = out.setdefault(pos, {"g": [], "y": [], "p": []})
        d["g"].append(float(cg[0]))
        d["y"].append(float(y))
        d["p"].append(float(r.get("_pick") or G.UNDRAFTED_PICK))
    return out


def market_report(tune_rows, eval_rows, cand, last, cum_is_completed,
                  outcome_key, eval_name: str) -> Dict[str, Any]:
    from data_building.rookie_pipeline.market_blend import (
        capital_score, MARKET_MAX_SHIFT, MARKET_WEIGHTS)
    cap = MARKET_MAX_SHIFT
    tune = _collect(tune_rows, cand, last, cum_is_completed, outcome_key)
    ev = _collect(eval_rows, cand, last, cum_is_completed, outcome_key)
    in_sample = eval_name == "tune"
    print(f"\nMarket blend test | weights fit on tune, scored on "
          f"{eval_name}{' (IN-SAMPLE: optimistic)' if in_sample else ''}"
          f" | shift cap {cap} | 'ship' rows = shipped weights")
    print("Board = actual pick x exp(sigma*N(0,1)); 'board~pick' is how "
          "well that simulated board matches the real draft.")
    print(f"{'Pos':<4} {'cfg':<4} {'sigma':>5} {'board~pick':>10} {'w':>5} "
          f"{'Grade':>7} {'Board':>7} {'Blend':>7} {'dBlend':>8} "
          f"{'90% CI':>19} {'verdict':>7}")
    res: Dict[str, Any] = {}
    for pos in G.POSITIONS:
        t, e = tune.get(pos), ev.get(pos)
        if not t or not e or len(t["g"]) < 20 or len(e["g"]) < 10:
            continue
        for sigma in G.MARKET_SIGMAS:
            fitted, _ = G.fit_market_weight(t["g"], t["p"], t["y"], pos,
                                            sigma, capital_score,
                                            max_shift=cap)
            for tag, w in (("fit", fitted),
                           ("ship", MARKET_WEIGHTS.get(pos, 0.0))):
                draws = 1 if sigma <= 0 else G.MARKET_DRAWS
                gs = G.spearman(e["g"], e["y"])
                bs, ls, fit = [], [], []
                for d in range(draws):
                    npk = G.noisy_picks(e["p"], sigma, d)
                    fit.append(G.spearman(npk, e["p"]))
                    bs.append(G.spearman(-np.log(npk), e["y"]))
                    ls.append(G.spearman(G.blend_scores(
                        e["g"], npk, pos, w, capital_score, cap), e["y"]))
                npk0 = G.noisy_picks(e["p"], sigma, 0)
                delta = G.paired_bootstrap_delta(
                    e["g"],
                    G.blend_scores(e["g"], npk0, pos, w, capital_score, cap),
                    e["y"], "spearman")
                row = {"weight": w, "board_fit": float(np.mean(fit)),
                       "grade": gs, "board": float(np.mean(bs)),
                       "blend": float(np.mean(ls)), "delta": delta}
                res.setdefault(pos, {})[(sigma, tag)] = row
                print(f"{pos:<4} {tag:<4} {sigma:>5.2f} {row['board_fit']:>10.3f} "
                      f"{w:>5.2f} {gs:>7.3f} {row['board']:>7.3f} "
                      f"{row['blend']:>7.3f} {row['blend'] - gs:>+8.3f} "
                      f"[{delta['lo']:+.4f}, {delta['hi']:+.4f}] "
                      f"{G.verdict(delta['lo'], delta['hi']):>7}")
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frame")
    ap.add_argument("--split", choices=("tune", "holdout", "all"),
                    default="tune")
    ap.add_argument("--base-ref", help="git ref to grade as the base")
    ap.add_argument("--cand-ref", help="git ref to grade as the candidate "
                    "(default: the working tree)")
    ap.add_argument("--label", help="required with --split holdout")
    ap.add_argument("--record", metavar="VERSION",
                    help="append a row to docs/prospect-model-releases.md")
    ap.add_argument("--picks-csv")
    ap.add_argument("--no-fetch", action="store_true",
                    help="never fetch nflverse draft picks")
    ap.add_argument("--last-season", type=int,
                    help="last completed NFL season (default: from today)")
    ap.add_argument("--cum-is-completed", action="store_true",
                    help="the frame's ppr_cum already excludes seasons "
                    "in progress (only used when ppr_y1..y4 are absent)")
    ap.add_argument("--outcome-key",
                    help="read this row field as the outcome as-is "
                    "(must already be per completed season)")
    ap.add_argument("--market", action="store_true",
                    help="test blending a (simulated) pre-draft board "
                    "into the grade; fits weights on tune")
    a = ap.parse_args(argv)

    if a.split == "holdout" and not a.label:
        ap.error("--split holdout needs --label (every look is logged)")
    if a.split == "all" and a.record:
        ap.error("--record needs a tune or holdout split, not all")

    frame = frame_path(a.frame)
    fsha = sha256(frame)
    with open(frame) as f:
        rows = [r for r in json.load(f) if r.get("_prospect")]
    tune, held = G.split_rows(rows)
    use = {"tune": tune, "holdout": held, "all": rows}[a.split]
    attach_picks(use, a.picks_csv, allow_fetch=not a.no_fetch)
    if a.market and use is not tune:
        attach_picks(tune, a.picks_csv, allow_fetch=not a.no_fetch)

    cand = (grade_at_ref(frame, a.cand_ref) if a.cand_ref
            else grade_frame(frame, _REPO))
    base = grade_at_ref(frame, a.base_ref) if a.base_ref else None
    last = a.last_season or G.last_completed_nfl_season()

    rep = evaluate(use, cand, base, last, a.cum_is_completed,
                   a.outcome_key)
    if not rep["positions"]:
        keys = sorted(k for k in (use[0] if use else {})
                      if not k.startswith("_"))
        print("prospect_gate: no position had 10+ usable rows. The frame "
              "needs ppr_y1..ppr_y4, or ppr_cum with --cum-is-completed, "
              f"or --outcome-key. Row keys seen: {keys}")
        return 2
    cand_v = cand["model_version"]
    base_v = base["model_version"] if base else None
    print_report(rep, cand_v, base_v, a.split, fsha, last)
    if a.market:
        mrep = market_report(tune, use, cand, last, a.cum_is_completed,
                             a.outcome_key, a.split)
        rep["market"] = {p: {f"{k[1]}@{k[0]}": {"w": v["weight"],
                                      "dBlend": round(v["blend"] - v["grade"], 4),
                                      "lo": round(v["delta"]["lo"], 4)}
                             for k, v in d.items()}
                         for p, d in mrep.items()}
    if a.split == "holdout":
        log_look(a.label, cand_v, base_v, fsha, rep)
    if a.record:
        record_release(a.record, a.split, fsha, rep, base_v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
