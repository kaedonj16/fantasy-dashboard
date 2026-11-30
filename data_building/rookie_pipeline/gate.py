"""Prospect-model release gate: the statistics, kept in the repo.

Why this exists
---------------
Through 3.7 -> 3.17 every change was judged on the same 2016-2025
frame that the F12 weights were fitted on, and most accepted gains
(+.005 to +.014 Pearson) are smaller than the sampling noise on
~500 players per position (SE of r is roughly .03-.04). This module
puts three guards in front of a release:

1. A frozen HOLDOUT of whole draft classes (HOLDOUT_CLASSES). Tuning
   reads only the other classes. The holdout is read once per release
   candidate, and every read is logged (scripts/prospect_gate.py).
2. A PAIRED BOOTSTRAP on the per-position correlation delta between
   a base and a candidate grade set. A change ships only when the
   lower bound of the interval clears zero.
3. A BEAT-DRAFT-SLOT check. A capital-free grade still gets credit
   for predicting who got drafted high (and so got opportunity). The
   honest question for a personal board is whether the grade carries
   signal the draft slot does not: the partial rank correlation of
   grade and outcome controlling for log(pick).

Outcome horizon
---------------
Outcomes are PPR points per COMPLETED NFL season over the first
min(4, completed) seasons. Cumulative points pool a 2025 rookie's one
season with a 2021 rookie's four, so recent classes read as busts.
Classes with fewer than MIN_COMPLETED_SEASONS completed seasons are
dropped from every metric.

Pure functions only (numpy). No network, no database, no model import:
scripts/prospect_gate.py does the loading and grading.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Frozen holdout. Two whole classes, both with four completed NFL
# seasons as of the 2025 season, one from each half of the frame.
# Changing this set burns the holdout: every look so far has been
# against these classes, so a new set starts a new log and should be
# named in the release log.
HOLDOUT_CLASSES: Tuple[int, ...] = (2019, 2022)

POSITIONS: Tuple[str, ...] = ("QB", "RB", "WR", "TE")
NFL_LOOKBACK = 4
MIN_COMPLETED_SEASONS = 2

# Grade threshold the frame's "Poor >=70" metric reads.
GRADE_BAND = 70.0
# Without a recorded outcome tier, "bust" is the bottom quartile of
# per-season outcome within position (over the rows being evaluated).
BUST_QUANTILE = 0.25

BOOT_ITERS = 2000
BOOT_SEED = 20261129
CI_LEVEL = 0.90


# ─────────────────────────────────────────────────────────────────────
# Horizon
# ─────────────────────────────────────────────────────────────────────

def last_completed_nfl_season(today: Optional[date] = None) -> int:
    """The most recent NFL regular season that has finished.

    Season Y's regular season ends in early January of Y+1. Before
    February of year Y the latest finished season is Y-2 (Y-1 may still
    be in its last week or the playoffs); from February on it is Y-1.
    """
    today = today or date.today()
    return today.year - 1 if today.month >= 2 else today.year - 2


def completed_seasons(draft_year: int, last_completed: int,
                      lookback: int = NFL_LOOKBACK) -> int:
    """Completed NFL seasons available for a class, capped at lookback."""
    return max(0, min(lookback, last_completed - int(draft_year) + 1))


def outcome_per_season(row: Dict[str, Any], last_completed: int,
                       lookback: int = NFL_LOOKBACK) -> Optional[float]:
    """PPR per completed season over the first min(lookback, completed)
    seasons, or None when the row carries no usable outcome.

    Prefers per-season fields (ppr_y1..ppr_y4) so an in-progress season
    never leaks in; falls back to ppr_cum divided by completed seasons
    (only correct when ppr_cum itself excludes in-progress seasons, which
    the caller states with --cum-is-completed).
    """
    dy = row.get("draft_year")
    if dy is None:
        return None
    n = completed_seasons(int(dy), last_completed, lookback)
    if n <= 0:
        return None
    ys = [row.get(f"ppr_y{i}") for i in range(1, n + 1)]
    if all(v is not None for v in ys):
        return float(sum(float(v) for v in ys)) / n
    cum = row.get("ppr_cum")
    if cum is not None and row.get("_cum_is_completed"):
        return float(cum) / n
    return None


# ─────────────────────────────────────────────────────────────────────
# Splits
# ─────────────────────────────────────────────────────────────────────

def split_rows(rows: Iterable[Dict[str, Any]],
               holdout: Sequence[int] = HOLDOUT_CLASSES
               ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(tuning, holdout) by draft class. Rows without a class go to
    tuning (they cannot be in a frozen class)."""
    hold = set(int(y) for y in holdout)
    tune, held = [], []
    for r in rows:
        dy = r.get("draft_year")
        (held if dy is not None and int(dy) in hold else tune).append(r)
    return tune, held


# ─────────────────────────────────────────────────────────────────────
# Correlations
# ─────────────────────────────────────────────────────────────────────

def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 0-based."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    xs, ys = x - x.mean(), y - y.mean()
    den = math.sqrt(float((xs * xs).sum()) * float((ys * ys).sum()))
    return float((xs * ys).sum()) / den if den > 0 else float("nan")


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return pearson(_rank(x), _rank(y))


def partial_spearman(x: Sequence[float], y: Sequence[float],
                     z: Sequence[float]) -> float:
    """Rank correlation of x and y with z partialled out (all ranked)."""
    rx, ry, rz = (_rank(np.asarray(v, dtype=float)) for v in (x, y, z))
    r_xy, r_xz, r_yz = pearson(rx, ry), pearson(rx, rz), pearson(ry, rz)
    den = math.sqrt(max(0.0, (1 - r_xz ** 2) * (1 - r_yz ** 2)))
    return (r_xy - r_xz * r_yz) / den if den > 0 else float("nan")


# ─────────────────────────────────────────────────────────────────────
# Per-position report
# ─────────────────────────────────────────────────────────────────────

def _bust_flags(outcomes: np.ndarray, tiers: List[Optional[str]]
                ) -> np.ndarray:
    if any(t is not None for t in tiers):
        return np.array([str(t).lower() == "poor" for t in tiers])
    if len(outcomes) == 0:
        return np.zeros(0, dtype=bool)
    cut = float(np.quantile(outcomes, BUST_QUANTILE))
    return outcomes <= cut


def position_metrics(grades: Sequence[float], outcomes: Sequence[float],
                     tiers: Optional[List[Optional[str]]] = None,
                     picks: Optional[Sequence[Optional[float]]] = None
                     ) -> Dict[str, Any]:
    g = np.asarray(grades, dtype=float)
    o = np.asarray(outcomes, dtype=float)
    tiers = tiers if tiers is not None else [None] * len(g)
    bust = _bust_flags(o, tiers)
    out: Dict[str, Any] = {
        "n": int(len(g)),
        "pearson": pearson(g, o),
        "spearman": spearman(g, o),
        # Share of bust-tier players the model graded at or above the band.
        "bust_ge_band": (100.0 * float((g[bust] >= GRADE_BAND).mean())
                         if bust.any() else float("nan")),
        "bust_source": ("tier" if any(t is not None for t in tiers)
                        else f"bottom {int(BUST_QUANTILE * 100)}%"),
    }
    if picks is not None:
        idx = [i for i, p in enumerate(picks) if p is not None and p > 0]
        if len(idx) >= 10:
            gi, oi = g[idx], o[idx]
            lp = np.log(np.asarray([picks[i] for i in idx], dtype=float))
            out["n_picked"] = len(idx)
            # Earlier pick = smaller number, so negate for "higher is better".
            out["pick_spearman"] = spearman(-lp, oi)
            out["grade_spearman_picked"] = spearman(gi, oi)
            out["partial_vs_pick"] = partial_spearman(gi, oi, -lp)
    return out


# ─────────────────────────────────────────────────────────────────────
# Bootstrap
# ─────────────────────────────────────────────────────────────────────

def _ci(samples: np.ndarray, level: float = CI_LEVEL) -> Tuple[float, float]:
    s = samples[~np.isnan(samples)]
    if len(s) == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def paired_bootstrap_delta(base: Sequence[float], cand: Sequence[float],
                           outcomes: Sequence[float], metric: str = "spearman",
                           iters: int = BOOT_ITERS, seed: int = BOOT_SEED,
                           level: float = CI_LEVEL) -> Dict[str, float]:
    """Paired bootstrap of metric(cand, y) - metric(base, y).

    The same resampled players feed both grade sets, so the shared
    noise cancels and the interval measures the change itself.
    """
    fn = spearman if metric == "spearman" else pearson
    b = np.asarray(base, dtype=float)
    c = np.asarray(cand, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    n = len(y)
    point = fn(c, y) - fn(b, y)
    rng = np.random.default_rng(seed)
    deltas = np.empty(iters)
    for k in range(iters):
        i = rng.integers(0, n, n)
        deltas[k] = fn(c[i], y[i]) - fn(b[i], y[i])
    lo, hi = _ci(deltas, level)
    return {"delta": float(point), "lo": lo, "hi": hi, "n": int(n)}


def bootstrap_partial_vs_pick(grades: Sequence[float],
                              outcomes: Sequence[float],
                              picks: Sequence[float],
                              iters: int = BOOT_ITERS, seed: int = BOOT_SEED,
                              level: float = CI_LEVEL) -> Dict[str, float]:
    g = np.asarray(grades, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    lp = -np.log(np.asarray(picks, dtype=float))
    n = len(y)
    point = partial_spearman(g, y, lp)
    rng = np.random.default_rng(seed)
    vals = np.empty(iters)
    for k in range(iters):
        i = rng.integers(0, n, n)
        vals[k] = partial_spearman(g[i], y[i], lp[i])
    lo, hi = _ci(vals, level)
    return {"partial": float(point), "lo": lo, "hi": hi, "n": int(n)}


def verdict(lo: float, hi: Optional[float] = None) -> str:
    """SHIP when the interval's lower bound clears zero, WORSE when its
    upper bound sits below zero, NOISE otherwise."""
    if math.isnan(lo):
        return "n/a"
    if lo > 0:
        return "SHIP"
    if hi is not None and not math.isnan(hi) and hi < 0:
        return "WORSE"
    return "NOISE"


# ─────────────────────────────────────────────────────────────────────
# Market blend test
# ─────────────────────────────────────────────────────────────────────
#
# Question: does blending a pre-draft market read into the grade
# predict NFL output better than the grade alone?
#
# The frame carries only the ACTUAL pick. No archive of past pre-draft
# boards was reachable, so a pre-draft board is simulated as the
# actual pick with multiplicative noise: pick * exp(sigma * N(0,1)).
# sigma = 0 is the post-draft ceiling (the real pick). Larger sigma is
# a weaker board; the report prints the Spearman between the noisy and
# the real pick so each sigma reads as "a board this good". Once the
# weekly snapshots (draft_board_snapshots.py) have lived through a
# draft, sigma for November / February / April boards can be measured
# instead of assumed (board_sigma below).

MARKET_SIGMAS: Tuple[float, ...] = (0.0, 0.35, 0.7, 1.0)
MARKET_WEIGHT_GRID: Tuple[float, ...] = tuple(round(0.05 * i, 2)
                                              for i in range(0, 17))
MARKET_DRAWS = 20
UNDRAFTED_PICK = 262.0


def noisy_picks(picks: Sequence[float], sigma: float, draw: int,
                seed: int = BOOT_SEED) -> np.ndarray:
    p = np.asarray(picks, dtype=float)
    if sigma <= 0:
        return p
    rng = np.random.default_rng(seed + 7919 * draw + int(sigma * 1000))
    return np.clip(p * np.exp(sigma * rng.normal(size=len(p))), 1.0, 300.0)


def _cap(g: np.ndarray, b: np.ndarray, max_shift: Optional[float]):
    return b if max_shift is None else np.clip(b, g - max_shift,
                                               g + max_shift)


def blend_scores(grades: Sequence[float], picks: Sequence[float],
                 pos: str, w: float,
                 capital: Callable[[float, str], float],
                 max_shift: Optional[float] = None) -> np.ndarray:
    g = np.asarray(grades, dtype=float)
    c = np.asarray([capital(p, pos) for p in picks], dtype=float)
    return _cap(g, (1 - w) * g + w * c, max_shift)


def fit_market_weight(grades, picks, outcomes, pos: str, sigma: float,
                      capital, grid=MARKET_WEIGHT_GRID,
                      draws: int = MARKET_DRAWS,
                      max_shift: Optional[float] = None
                      ) -> Tuple[float, float]:
    """The weight with the best mean Spearman over noise draws.
    Returns (weight, mean Spearman at that weight)."""
    n_draws = 1 if sigma <= 0 else draws
    best = (0.0, -2.0)
    caps = [np.asarray([capital(p, pos) for p in noisy_picks(picks, sigma, d)])
            for d in range(n_draws)]
    g = np.asarray(grades, dtype=float)
    for w in grid:
        s = float(np.mean([spearman(_cap(g, (1 - w) * g + w * c,
                                         max_shift), outcomes)
                           for c in caps]))
        if s > best[1] + 1e-9:
            best = (float(w), s)
    return best


def board_sigma(board_picks: Sequence[float],
                actual_picks: Sequence[float]) -> float:
    """Measured sigma of a real board against the real draft: the SD
    of log(board / actual). For calibrating MARKET_SIGMAS later."""
    b = np.log(np.asarray(board_picks, dtype=float))
    a = np.log(np.asarray(actual_picks, dtype=float))
    return float(np.std(b - a, ddof=1))
