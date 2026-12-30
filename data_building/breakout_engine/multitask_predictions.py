"""
Multitask prediction outputs for the breakout engine.

Derives three additional predictions from existing component scores:
  hit_probability  - P(breakout event: outcome PPG >= prior x1.15 and >= 7.0
                     (scratch >= 10.0), >= 10 games - the season_grading definition)
  cumulative_ppr   - expected total PPR points over the next 2 seasons
  peak_ppr         - expected peak single-season PPR

All three are heuristic models calibrated per position, designed to be
interpretable and consistent with the existing rule-based scoring engine.
"""
from __future__ import annotations

import functools
import json
import math
import os
from typing import Optional

# Base breakout hit rates calibrated specifically for the NON-ESTABLISHED
# candidate pool (players who haven't yet had a big season — the "emerging"
# tier the engine targets).  These are lower than NFL-wide base rates because
# established stars are excluded from scoring:  backtest 2022+2023 shows
# actual breakout rate ≈ 17% overall, with the 10-20% predicted bucket
# landing at only 2-8% actual.
_BASE_HIT_RATE: dict[str, float] = {
    "QB": 0.25,   # was 0.38 — QB candidates are mostly backups / 2nd-year starters
    "RB": 0.12,   # was 0.22
    "WR": 0.09,   # was 0.15 — largest positional pool, hardest to break through
    "TE": 0.12,   # was 0.20
}

# Positional PPR floor used when usage data is missing entirely.
# Set near the top-12 floor for each position (2024 actuals):
# WR top-12 floor ~241, TE ~145, RB ~245, QB ~288.
_BASE_SEASON_PPR: dict[str, float] = {
    "QB":  290.0,
    "RB":  245.0,
    "WR":  240.0,
    "TE":  145.0,
}

# Believability ceiling on a single-season projection (~an elite, top-1-3 season
# per position). A breakout projection can be aggressive, but it should never read
# as an all-time outlier — this hard-caps the season total so the PPG range stays
# plausible even with efficiency-aware inputs and lighter prior-anchoring.
_MAX_SEASON_PPR: dict[str, float] = {
    "QB":  430.0,   # ~25 PPG
    "RB":  360.0,   # ~21 PPG
    "WR":  340.0,   # ~20 PPG
    "TE":  245.0,   # ~14.4 PPG - observed TE1-3 line; a projection may touch it, not sit above it
}

# PPR points per target/carry — fitted from 2024 season actuals
# (players with ≥8 games; rushing pts isolated from receiving for RBs).
# WR: 1.73 | TE: 1.76 | RB targets: 1.56 | RB carries: 0.61
_TARGET_PPR_RATE: dict[str, float] = {
    "WR": 1.75,
    "TE": 1.75,
    "RB": 1.60,
    "QB": 0.0,   # QBs scored via pass yards/TDs, not receiver targets
}
_CARRY_PPR_RATE: dict[str, float] = {
    "RB": 0.62,   # rush yards + rush TDs per carry (2024 avg: 0.61)
    "WR": 0.15,   # end-arounds / gadget plays
    "TE": 0.05,
    "QB": 0.0,
}
# Snap-share → season PPR fallback scale (fitted from 2024 actuals).
# Used only when no target/carry projection is available.
# QB recalibrated 2026-12-14 (follow-up Item 2): 252 priced a full-snap QB
# season at ~272 PPR after uplift (~16 PPG before the readiness discount),
# while measured PPR per 1.0 snap share for QBs with >=10 games and >=70%
# snaps is ~300 (2022) to ~335 (2025) in usage_rows. At 252 the QB path
# under-projected every candidate cohort (pooled bias -2.09 PPG on all QB
# candidate rows, 2023-2025 targets); at 335 pooled bias is -1.05 and the
# starter subset lands at -0.14. See backtest_qb_candidates.py.
_SNAP_PPR_SCALE: dict[str, float] = {
    "QB":  335.0,
    "RB":  313.0,
    "WR":  186.0,
    "TE":  127.0,
}

# Per-position uplift applied to the raw season-PPR estimate before returning.
# Calibrated from 2022-2023 backtests after fixing the source-stats format bug
# (pre-existing usage_rows files stored avg_targets per game, not season totals,
# causing all WR/RB/TE to hit the PPR floor and appear ~20% under-predicted).
# Once source stats are correctly populated, the base estimate is well-calibrated:
# 2023→2024 bias is +0.2 ppg without uplift. QB retains a small uplift because
# snap-share data is unavailable in the pre-existing format (avg_off_snap_pct=0).
# PR7 (2026-12-14): after PR2/PR3 de-stacking, the surfaced board UNDER-projected
# WR (-2.56 PPG pooled bias, targets 2023-2025) and TE (-1.75) while RB sat at
# -0.10. Ablation attributed the shortfall to the compounding discount stack
# (contested-share credit, readiness discount, expected-games, H2 blend), not to
# shrinkage/TD regression. WR 1.22 / TE 1.15 are the fitted corrections on
# targets 2023+2024, confirmed on 2025 (pooled board bias WR -0.29 / TE +0.38 on
# 2023+2024, WR -0.41 / TE -0.54 on 2023-2025, RB unchanged inside +/-0.75).
# WR refit (2026-12-30): the PR7 fit was measured on the surfaced-board
# reconstruction population (DB rows, usage re-derived by backtest_multitask,
# >=8-game outcomes). On the canonical graded candidate pools (builder rows,
# >=10-game outcomes, the model_health / season_grading footing) the 1.22
# multiplier overshoots: WR PPG bias +1.52 on score seasons 2022-2024 and
# +0.52 pooled 2018-2024, positive in every score/experience/share slice,
# while projected volume itself is NOT over-projected (projected targets/game
# runs -0.36 BELOW actual) and the growth cap binds on ~1% of rows. At 1.00
# the same pools grade WR bias +0.65 (2022-2024) / -0.37 (2018-2024) with MAE
# improved on both (2.92->2.67 / 2.76->2.67); RB/TE/QB are untouched. The
# live board path is unaffected either way: core.py passes projected_season_ppr
# from project_player_stats, so this estimator only prices builder/backtest
# rows and live fallbacks. TE keeps the PR7 1.15 (its graded-pool bias sits
# inside +/-0.75: +0.66 recent / -0.12 pooled).
_SEASON_PPR_UPLIFT: dict[str, float] = {
    "QB": 1.08,
    "RB": 1.00,
    "WR": 1.00,
    "TE": 1.15,
}

# Minimum absolute headroom in the growth cap (PR7, Kaedon-approved
# 2026-12-14): the cap is max(prior x mult + 1.0, prior + HEADROOM). A pure
# percentage cap structurally bans low-prior breakouts — a 5.0 PPG prior
# capped at 7.75 PPG no matter the evidence (the Matthew Golden case: cap
# 7.75 vs an actual 17.8 PPG season). HEADROOM is the smallest absolute leap
# the model is always allowed to project; the percentage term still governs
# established priors (above ~14.3 PPG the x1.35 term is the larger one), and
# the position ceilings in _MAX_SEASON_PPR still bound every projection.
# Fitted on the canonical backtest grid (+5/+6/+7/+8): +6 unbinds the pool
# (rows sitting at the cap 350 -> 6 of 1,176) while pooled board bias stays
# inside +/-0.75 in both poolings; +8 breaches the gate (RB +0.82). See the
# PR7 record in the build log.
_GROWTH_CAP_MIN_HEADROOM_PPG: float = 6.0


# League-average efficiency used as fallbacks when a player's own metric is
# missing, with clamp ranges so a small-sample outlier can't inflate a projection.
_LEAGUE_YPT = {"WR": 8.2, "TE": 7.6, "RB": 6.5}          # yards per target
_LEAGUE_CR = {"WR": 0.63, "TE": 0.66, "RB": 0.74}        # catch rate
_REC_TD_PER_TGT = {"WR": 0.050, "TE": 0.055, "RB": 0.030}
_RUSH_TD_PER_CARRY = {"RB": 0.028, "WR": 0.020, "TE": 0.0}


def _eff(value, default: float, lo: float, hi: float) -> float:
    """A player's efficiency metric, clamped to a sane band; default when missing."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if v <= 0:
        return default
    return min(max(v, lo), hi)


_LEAGUE_YPC = 4.3  # league-average yards/carry, shrinkage target for rush efficiency


def _shrunk_efficiency(own: float, pos_mean: float, n: float, k: float) -> float:
    """Shrink a player's own efficiency toward the position mean: k prior
    observations worth of league average mixed with n actual observations."""
    n = max(float(n or 0), 0.0)
    return (n * own + k * pos_mean) / (n + k) if (n + k) > 0 else pos_mean


def _expected_games(prior_games) -> float:
    """Expected games for the projection season from prior-season availability.
    17 * (0.5 + 0.5 * clamp(prior_games/17, 0.85, 1.0)): a 17-game prior -> 17,
    a 10-game prior -> ~15.7. Unknown prior -> 17. (PR7: clamp floor 0.70 ->
    0.85 — a shortened prior season only partially predicts availability.)"""
    try:
        g = float(prior_games or 0)
    except (TypeError, ValueError):
        g = 0.0
    if g <= 0:
        return 17.0
    frac = min(max(g / 17.0, 0.85), 1.0)
    return 17.0 * (0.5 + 0.5 * frac)


def _own_rec_td_rate(efficiency_metrics, prev_usage, prior_targets):
    """Player's own receiving TDs per target, or None when not derivable."""
    em = efficiency_metrics or {}
    for key in ("rec_td_per_target", "td_per_target"):
        v = em.get(key)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    pu = prev_usage or {}
    rec_tds = pu.get("rec_tds")
    if rec_tds is None and pu.get("avg_rec_tds") is not None and pu.get("games"):
        try:
            rec_tds = float(pu["avg_rec_tds"]) * float(pu["games"])
        except (TypeError, ValueError):
            rec_tds = None
    if rec_tds is not None and prior_targets and float(prior_targets) > 0:
        try:
            return float(rec_tds) / float(prior_targets)
        except (TypeError, ValueError):
            return None
    return None


def _estimate_season_ppr(
    position: str,
    projected_usage: dict,
    efficiency_metrics: Optional[dict],
    prev_usage: Optional[dict],
) -> float:
    """
    Estimate single-season PPR from projected usage + efficiency.
    Falls back to snap-share scaling when target/carry data is thin.
    A per-position uplift (_SEASON_PPR_UPLIFT) corrects the systematic
    downward bias observed in 2022-2023 backtests.
    """
    pos = (position or "WR").upper()
    base = _BASE_SEASON_PPR.get(pos, 150.0)
    uplift = _SEASON_PPR_UPLIFT.get(pos, 1.15)

    proj_targets = float(projected_usage.get("targets") or projected_usage.get("projected_targets") or 0)
    proj_carries = float(projected_usage.get("carries") or projected_usage.get("projected_carries") or 0)
    proj_snaps   = float(projected_usage.get("snap_share") or projected_usage.get("projected_snap_share") or 0)

    # Use previous season as floor when projections are thin
    if proj_targets == 0 and proj_carries == 0 and prev_usage:
        proj_targets = float(prev_usage.get("targets") or 0)
        proj_carries = float(prev_usage.get("carries") or 0)
        proj_snaps   = float(prev_usage.get("snap_share") or 0)

    # QBs score via passing stats, not targets/carries — bypass that branch entirely
    if pos == "QB":
        if proj_snaps > 0:
            return proj_snaps * _SNAP_PPR_SCALE["QB"] * uplift
        if prev_usage:
            prev_pass_att = float(prev_usage.get("pass_attempts") or 0)
            if prev_pass_att > 0:
                # Estimate snap share: a full-time starter throws ~580 attempts/season
                est_snaps = min(prev_pass_att / 580.0, 1.0)
                return est_snaps * _SNAP_PPR_SCALE["QB"] * uplift
        return base * 0.5 * uplift

    if proj_targets > 0 or proj_carries > 0:
        # Efficiency-aware PPR: build points from the player's own yards/target,
        # catch rate, and yards/carry (falling back to league averages, clamped
        # so a small-sample outlier can't inflate a projection). PPR scoring:
        # 1 pt/reception + 0.1 pt/yard + 6 pts/TD.
        em = efficiency_metrics or {}
        # Position-mean regression (PR2): shrink own efficiency toward the
        # position mean - k=60 targets for receiving, k=80 carries for rushing,
        # weighted by the PRIOR season's volume (not the projected volume).
        prior_targets = float((prev_usage or {}).get("targets") or 0)
        prior_carries = float((prev_usage or {}).get("carries") or 0)
        ypt_own = _eff(em.get("yards_per_target"), _LEAGUE_YPT.get(pos, 8.0), 4.0, 13.0)
        cr_own = _eff(em.get("catch_rate") or em.get("catch_pct"),
                      _LEAGUE_CR.get(pos, 0.64), 0.45, 0.80)
        ypc_own = _eff(em.get("yards_per_carry"), _LEAGUE_YPC, 3.0, 6.0)
        ypt = _shrunk_efficiency(ypt_own, _LEAGUE_YPT.get(pos, 8.0), prior_targets, 60.0)
        cr = _shrunk_efficiency(cr_own, _LEAGUE_CR.get(pos, 0.64), prior_targets, 60.0)
        ypc = _shrunk_efficiency(ypc_own, _LEAGUE_YPC, prior_carries, 80.0)
        # Volume/efficiency tradeoff: efficiency decays as volume grows,
        # capped at a 12% decay (0.15 of the growth fraction; PR7 softened
        # from 20%/0.25 — a small leg of the board undershoot).
        if prior_targets > 0 and proj_targets > prior_targets:
            growth_frac = (proj_targets - prior_targets) / max(prior_targets, 1.0)
            ypt *= 1.0 - min(0.12, 0.15 * growth_frac)
        # TD rate: half the player's own rate, half the position rate.
        pos_td = _REC_TD_PER_TGT.get(pos, 0.045)
        own_td = _own_rec_td_rate(em, prev_usage, prior_targets)
        rec_td = 0.5 * own_td + 0.5 * pos_td if own_td is not None else pos_td
        rush_td = _RUSH_TD_PER_CARRY.get(pos, 0.020)

        rec_ppr = proj_targets * (ypt * 0.1 + cr * 1.0 + rec_td * 6.0)
        rush_ppr = proj_carries * (ypc * 0.1 + rush_td * 6.0)
        ppr = rec_ppr + rush_ppr
        return max(ppr, base * 0.4) * uplift

    if proj_snaps > 0:
        return proj_snaps * _SNAP_PPR_SCALE.get(pos, 350.0) * uplift

    return base * 0.5 * uplift  # thin data → conservative estimate


# Fitted hit-probability model (per-position logistic on z-scored component
# scores), produced by train_hit_probability.py. Absent until trained + committed,
# in which case calculate_hit_probability falls back to the empirical curve below.
_HIT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hit_probability_model.json")
# The model is fit on the six RAW component scores (not the aggregate breakout_score),
# so each feature maps 1:1 to a component-breakdown bar and there's no collinearity
# between the aggregate and its own parts. Order must match the trainer + model JSON.
_HIT_MODEL_FEATURES = ("opportunity_opened_score", "competition_removed_score",
                       "team_environment_score", "player_readiness_score",
                       "role_trajectory_score", "confidence_score")

# QB recalibration (2026-12-30). QB has no fitted block of its own in
# hit_probability_model.json — it borrows the _global block (plus the
# position_intercepts delta) — and on the canonical graded pool that output
# is badly wrong: score seasons 2016-2024 rebuilt per build_historical_scores,
# n=49 graded QBs, 30 hits (61.2% realized), the shipped probabilities give
# CITM -0.198, Brier 0.561 (the base-rate forecaster scores 0.237) and AUC
# 0.240. These constants are a two-parameter Platt recalibration fitted on
# that pool (logistic regression on logit(shipped prob), L2 C=1; the
# unpenalized fit, -0.3276 / +0.1802, is nearly identical). Leave-one-season-
# out validation: CITM +0.009, Brier 0.207 — inside ±0.10 and better than
# the base-rate forecaster. The fitted slope is NEGATIVE because the global
# block's QB ranking is inverted on the graded pool; the layer compresses
# the logit ~3x and partially inverts it rather than let an anti-informative
# ranking print extreme percentages.
#
# The constants are fit to the CURRENT model file's QB outputs. Refit them
# if hit_probability_model.json changes; the layer applies only while QB
# borrows the _global block, so it switches itself off if a retrain ever
# gives QB a fitted block of its own. Revisit when the 2025 QB class grades
# (the position had zero validated tests in the named-test library).
_QB_RECAL_SLOPE = -0.3226
_QB_RECAL_INTERCEPT = 0.1823


def _qb_recalibrated(prob: float) -> float:
    """Platt-recalibrate a shipped-model QB probability (see constants above)."""
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    z = _QB_RECAL_SLOPE * math.log(p / (1.0 - p)) + _QB_RECAL_INTERCEPT
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


# Human labels for the component bars, in feature order — used by the contribution
# view so the UI and the model speak the same language.
_HIT_FEATURE_LABELS = {
    "opportunity_opened_score": "Opportunity",
    "competition_removed_score": "Competition",
    "team_environment_score": "Team Env.",
    "player_readiness_score": "Readiness",
    "role_trajectory_score": "Role Trajectory",
    "confidence_score": "Confidence",
}


@functools.lru_cache(maxsize=1)
def _load_hit_model():
    """Load the fitted model, or None if it hasn't been trained/committed yet."""
    try:
        with open(_HIT_MODEL_PATH, encoding="utf-8") as f:
            m = json.load(f)
        return m if isinstance(m, dict) and m.get("positions") else None
    except (OSError, ValueError):
        return None


def _hit_prob_from_model(model, pos: str, feats: dict) -> Optional[float]:
    """P(hit) from the fitted logistic for `pos` (falls back to the _global block).
    Returns None when no usable block/params, so the caller uses the curve."""
    blk = model.get("positions", {}).get(pos) or model.get("positions", {}).get("_global")
    if not blk:
        return None
    order = model.get("features") or list(_HIT_MODEL_FEATURES)
    mean, std, coef, intercept = blk.get("mean"), blk.get("std"), blk.get("coef"), blk.get("intercept")
    if not (mean and std and coef) or intercept is None:
        return None
    try:
        logit = float(intercept)
        for i, name in enumerate(order):
            denom = float(std[i]) or 1.0
            logit += float(coef[i]) * ((float(feats.get(name, 0.0)) - float(mean[i])) / denom)
        # PR4: a position borrowing the _global block gets its fitted Platt
        # intercept correction (position_intercepts), never the hand curve.
        if pos not in (model.get("positions") or {}):
            delta = (model.get("position_intercepts") or {}).get(pos)
            if delta is not None:
                logit += float(delta)
        prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
        # Claims audit recalibration (2026-12-28): the shipped
        # probabilities were mis-shaped at the edges on held-out 2025
        # (low band over-predicted, mid band under-predicted -- a
        # slope error). A two-parameter Platt block fitted on the
        # training seasons (calibrate_hit_probability.py, Brier gate
        # passed on the 2025 holdout and every LOSO fold) stretches
        # the logit back into shape. Monotone: rankings/AUC unchanged,
        # only the stated probabilities move.
        cal = model.get("calibration") or {}
        if cal.get("a") is not None and cal.get("b") is not None:
            p = min(max(prob, 1e-6), 1.0 - 1e-6)
            cal_logit = (float(cal["a"]) * math.log(p / (1.0 - p))
                         + float(cal["b"]))
            prob = 1.0 / (1.0 + math.exp(
                -max(-60.0, min(60.0, cal_logit))))
        return prob
    except (IndexError, TypeError, ValueError):
        return None


def _model_feats(opportunity_score, competition_removed_score, team_environment_score,
                 readiness_score, role_trajectory_score, confidence_score) -> dict:
    """Assemble the six raw component scores into the model's feature dict."""
    return {
        "opportunity_opened_score": opportunity_score,
        "competition_removed_score": competition_removed_score,
        "team_environment_score": team_environment_score,
        "player_readiness_score": readiness_score,
        "role_trajectory_score": role_trajectory_score,
        "confidence_score": confidence_score,
    }


def hit_probability_contributions(pos: str, feats: dict) -> Optional[dict]:
    """Per-component contribution to the fitted logit (coef * z-score) for `pos`,
    so the UI can show WHAT drove the probability: positive pushes it up, negative
    down, ~0 = league-average on that component. Returns an ordered list of
    {feature, label, value, contribution} or None (no model / curve position)."""
    model = _load_hit_model()
    if model is None:
        return None
    pos = (pos or "WR").upper()
    if pos in (model.get("curve_positions") or []):
        return None
    blk = model.get("positions", {}).get(pos) or model.get("positions", {}).get("_global")
    if not blk:
        return None
    order = model.get("features") or list(_HIT_MODEL_FEATURES)
    mean, std, coef = blk.get("mean"), blk.get("std"), blk.get("coef")
    if not (mean and std and coef):
        return None
    out = []
    try:
        for i, name in enumerate(order):
            denom = float(std[i]) or 1.0
            contrib = float(coef[i]) * ((float(feats.get(name, 0.0)) - float(mean[i])) / denom)
            out.append({
                "feature": name,
                "label": _HIT_FEATURE_LABELS.get(name, name),
                "value": round(float(feats.get(name, 0.0)), 1),
                "contribution": round(contrib, 4),
            })
    except (IndexError, TypeError, ValueError):
        return None
    return out


def calculate_hit_probability(
    breakout_score: float,
    readiness_score: float,
    confidence_score: float,
    position: str,
    opportunity_score: float = 0.0,
    role_trajectory_score: float = 0.0,
    competition_removed_score: float = 0.0,
    team_environment_score: float = 0.0,
) -> float:
    """
    P(player breaks out at position next season).

    Prefers the fitted per-position logistic (hit_probability_model.json) — now fit
    on the six RAW component scores — when it's been trained + committed; otherwise
    falls back to the piecewise-linear empirical curve below (2022-2024 backtest)
    plus its opportunity/trajectory modifiers. The curve still keys off the aggregate
    breakout_score, so that argument stays required for the fallback path.
    """
    pos = (position or "WR").upper()

    # ── Fitted model (preferred) ──────────────────────────────────────────────
    # Positions the trainer flagged as too thin to fit reliably (e.g. QB) fall
    # through to the empirical curve rather than borrow the skill-heavy _global block.
    _model = _load_hit_model()
    if _model is not None and pos not in (_model.get("curve_positions") or []):
        _p = _hit_prob_from_model(_model, pos, _model_feats(
            opportunity_score, competition_removed_score, team_environment_score,
            readiness_score, role_trajectory_score, confidence_score))
        if _p is not None:
            # QB borrows the _global block and its raw output is miscalibrated
            # by ~20-47 points (see _QB_RECAL_* above); recalibrate it here,
            # at the application layer, so the model file is untouched. Only
            # while QB has no fitted block of its own.
            if pos == "QB" and "QB" not in (_model.get("positions") or {}):
                _p = _qb_recalibrated(_p)
            return round(min(max(_p, 0.01), 0.95), 3)

    # ── Fallback: empirical curve + modifiers ─────────────────────────────────
    # Empirical hit rates by score bucket (from 2022-2024 backtest):
    # breakout_score → P(breakout event, canonical 1.15x definition)
    # Smoothed to enforce monotonicity; small-sample high buckets capped conservatively.
    _SCORE_CURVE: dict[str, list[tuple[float, float]]] = {
        "WR": [(0, 0.00), (40, 0.02), (55, 0.03), (65, 0.07), (72, 0.25), (80, 0.33), (100, 0.40)],
        "RB": [(0, 0.01), (40, 0.04), (55, 0.05), (65, 0.15), (72, 0.40), (80, 0.50), (100, 0.58)],
        "TE": [(0, 0.00), (40, 0.05), (50, 0.18), (60, 0.30), (70, 0.38), (80, 0.48), (100, 0.55)],
        "QB": [(0, 0.05), (45, 0.10), (55, 0.12), (65, 0.22), (72, 0.38), (80, 0.48), (100, 0.55)],
    }

    pos = (position or "WR").upper()
    score = max(0.0, min(100.0, float(breakout_score)))
    curve = _SCORE_CURVE.get(pos, _SCORE_CURVE["WR"])

    # Piecewise linear interpolation
    base_prob = curve[0][1]
    for i in range(len(curve) - 1):
        s0, p0 = curve[i]
        s1, p1 = curve[i + 1]
        if s0 <= score <= s1:
            t = (score - s0) / (s1 - s0) if s1 > s0 else 0.0
            base_prob = p0 + t * (p1 - p0)
            break
    else:
        base_prob = curve[-1][1]

    # PR4: the additive opportunity/trajectory boosts are REMOVED - both
    # signals are already fitted-model features, so boosting them again on the
    # curve path double-counted them. Interim guard for any remaining curve
    # position: cap the hand curve at 2.5x the position base hit rate.
    cap = 2.5 * _BASE_HIT_RATE.get(pos, 0.10)
    base_prob = min(base_prob, cap)

    return round(min(max(base_prob, 0.01), 0.95), 3)


def calculate_cumulative_ppr(
    position: str,
    projected_usage: dict,
    efficiency_metrics: Optional[dict],
    prev_usage: Optional[dict],
    readiness_score: float,
    age: Optional[float],
    projected_season_ppr: Optional[float] = None,
) -> float:
    """
    Expected PPR fantasy points over the next 2 seasons.

    Season 1 is the primary projection; Season 2 is discounted by an
    age-based factor (young players develop, veterans decline).
    A readiness discount is applied to players with low readiness scores
    to account for the risk of not capturing projected opportunity.

    projected_season_ppr: efficiency-aware season PPR from project_player_stats
    (targets/carries × the player's OWN yards-per-target, catch rate and TD rates).
    Preferred when available; the flat-rate _estimate_season_ppr is the fallback.
    """
    pos = (position or "WR").upper()
    if projected_season_ppr and projected_season_ppr > 0:
        season1 = float(projected_season_ppr)
    else:
        season1 = _estimate_season_ppr(position, projected_usage, efficiency_metrics, prev_usage)

    # Readiness discount: low readiness means the player may not capitalise.
    # Floor raised to 0.75 — even low-readiness candidates have plausible usage
    # and the 0.60 floor caused systematic PPG underprediction in backtests.
    # PR7: halved again (floor 0.875, slope 0.125) — readiness is already a
    # breakout-score and hit-model input, so charging it at up to -25% on the
    # points projection double-counted it; ablation put its share of the
    # PR2/PR3-era board undershoot at ~+0.5 PPG across positions.
    readiness_factor = 0.875 + (readiness_score / 100.0) * 0.125  # range [0.875, 1.00]
    season1 *= readiness_factor

    # Believability ceiling: never project an all-time-outlier season.
    season1 = min(season1, _MAX_SEASON_PPR.get(pos, 400.0))

    age_f = float(age or 24)
    if age_f < 23:
        year2_factor = 1.15   # rookie / sophomore — development upside
    elif age_f < 26:
        year2_factor = 1.05   # prime entry — slight improvement expected
    elif age_f < 29:
        year2_factor = 0.95   # peak years — mild decline
    else:
        year2_factor = 0.78   # late career — meaningful decay

    season2 = season1 * year2_factor
    return round(season1 + season2, 1)


def calculate_peak_ppr(
    cumulative_ppr: float,
    role_trajectory_score: float,
    readiness_score: float,
) -> float:
    """
    Expected peak single-season PPR in the 2-season window.

    Peak ≥ average season, with an upside multiplier driven by role
    trajectory (how much opportunity could grow) and readiness (how
    well the player can convert that opportunity).
    """
    avg_season = cumulative_ppr / 2.0

    # Upside multiplier: high-trajectory + high-readiness players can
    # significantly outperform their average projection in a best-case year.
    trajectory_factor = role_trajectory_score / 100.0
    readiness_factor  = readiness_score / 100.0
    upside = 1.0 + trajectory_factor * readiness_factor * 0.45

    return round(avg_season * upside, 1)


def compute_multitask_predictions(
    position: str,
    breakout_score: float,
    readiness_score: float,
    confidence_score: float,
    role_trajectory_score: float,
    projected_usage: dict,
    efficiency_metrics: Optional[dict],
    prev_usage: Optional[dict],
    age: Optional[float],
    competition_threat: float = 0.0,
    contested_share_targets: Optional[float] = None,
    opportunity_score: float = 0.0,
    competition_removed_score: float = 0.0,
    team_environment_score: float = 0.0,
    projected_season_ppr: Optional[float] = None,
) -> dict:
    """
    Compute all three multitask predictions in one call.

    Returns dict with keys: hit_probability, cumulative_ppr, peak_ppr.
    """
    hit_prob = calculate_hit_probability(
        breakout_score, readiness_score, confidence_score, position,
        opportunity_score=opportunity_score,
        role_trajectory_score=role_trajectory_score,
        competition_removed_score=competition_removed_score,
        team_environment_score=team_environment_score,
    )
    cum_ppr = calculate_cumulative_ppr(
        position, projected_usage, efficiency_metrics, prev_usage, readiness_score, age,
        projected_season_ppr=projected_season_ppr,
    )
    peak = calculate_peak_ppr(cum_ppr, role_trajectory_score, readiness_score)

    # Recover season-1 PPR from cumulative: cumulative = s1 * (1 + year2_factor)
    age_f = float(age or 24)
    if age_f < 23:
        _y2 = 1.15
    elif age_f < 26:
        _y2 = 1.05
    elif age_f < 29:
        _y2 = 0.95
    else:
        _y2 = 0.78
    season1_ppr = round(cum_ppr / (1.0 + _y2), 1)

    # Expected games (PR2): price the season over games_exp, not a flat 17.
    # The display divisor stays 17, so this reads as an availability discount
    # in PPG for players whose prior season was shortened.
    prior_ppg   = float((prev_usage or {}).get("ppr_ppg") or 0)
    prior_games = int((prev_usage or {}).get("games") or 0)
    games_exp = _expected_games(prior_games)
    if games_exp < 17.0 and season1_ppr > 0:
        ratio       = games_exp / 17.0
        cum_ppr     = round(cum_ppr * ratio, 1)
        peak        = round(calculate_peak_ppr(cum_ppr, role_trajectory_score, readiness_score), 1)
        season1_ppr = round(season1_ppr * ratio, 1)

    # Soft floor (PR2, replaces the hard prior-PPG floor): a projection may
    # say "slightly worse" - it is floored only at 0.90x prior, priced over
    # games_exp, and only when competition_threat < 0.25. Requires >=10 games
    # of prior data for a reliable sample.
    if prev_usage and competition_threat < 0.25:
        if prior_ppg > 0 and prior_games >= 10:
            floor_season_ppr = 0.90 * prior_ppg * games_exp
            if season1_ppr < floor_season_ppr:
                ratio       = floor_season_ppr / max(season1_ppr, 1.0)
                cum_ppr     = round(cum_ppr * ratio, 1)
                peak        = round(calculate_peak_ppr(cum_ppr, role_trajectory_score, readiness_score), 1)
                season1_ppr = round(floor_season_ppr, 1)

    # Growth cap (PR2): season1 PPG (season total / 17, the display divisor)
    # may not exceed prior_ppg * 1.35 + 1.0, or prior_ppg * 1.50 + 1.0 when
    # the player's contested share of vacated targets is >= 40 (evidence
    # exception; share_targets comes from the opportunity component via
    # build_historical_scores - PR3 reuses the same field for usage credit).
    # PR7: floored at prior + _GROWTH_CAP_MIN_HEADROOM_PPG so a low-prior
    # candidate's ceiling is a real breakout leap, not a percentage of a
    # small number (prior 5.0: old cap 7.75 PPG; floored cap 11.0 PPG).
    if prior_ppg > 0 and season1_ppr > 0:
        mult = 1.50 if (contested_share_targets is not None and float(contested_share_targets) >= 40) else 1.35
        cap_ppg = max(prior_ppg * mult + 1.0, prior_ppg + _GROWTH_CAP_MIN_HEADROOM_PPG)
        cap_season_ppr = cap_ppg * 17.0
        cap_season_ppr = min(cap_season_ppr, _MAX_SEASON_PPR.get((position or "WR").upper(), 400.0))
        if season1_ppr > cap_season_ppr:
            ratio       = cap_season_ppr / max(season1_ppr, 1.0)
            cum_ppr     = round(cum_ppr * ratio, 1)
            peak        = round(calculate_peak_ppr(cum_ppr, role_trajectory_score, readiness_score), 1)
            season1_ppr = round(cap_season_ppr, 1)

    # Coherence guard (PR7): a player this same stack projects FLAT OR DOWN
    # (final season1 PPG below prior x1.05) cannot carry an elite breakout
    # probability - the hit definition requires outcome >= prior x1.15, so a
    # flat/decline point projection with P(hit) > 0.50 contradicts itself on
    # the same card (the Loveland case: 9.28 PPG projection vs 10.32 prior,
    # 0.653 hit; flat cases like 11.5 projected vs 11.5 prior are the same
    # contradiction). Cap at 0.50; the fitted probability is untouched for
    # projections with real growth (>= prior x1.05).
    if prior_ppg > 0 and season1_ppr > 0 and (season1_ppr / 17.0) < prior_ppg * 1.05:
        hit_prob = min(hit_prob, 0.50)

    return {
        "hit_probability": hit_prob,
        "cumulative_ppr":  cum_ppr,
        "season1_ppr":     season1_ppr,
        "peak_ppr":        peak,
    }
