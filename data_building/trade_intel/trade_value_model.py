"""
Trade-Derived Value Model.

Solves jointly for player values AND pick values that best explain observed
trade behavior via weighted least squares (WLS) with regularization toward
the model prior.

Formulation
-----------
    min_v  Σ_t w_t · (Σ_{i∈A_t} v_i  −  Σ_{j∈B_t} v_j)²
           +  λ · Σ_i (v_i − prior_i)²

    A[t, i] = +1  if asset i is on side A of trade t
              −1  if asset i is on side B of trade t
    w_t      = time-decay weight (exponential, half-life 21d, floor 0.02;
               see data_building/trade_intel/_helpers.py::_decay_weight)
    λ        = regularization strength  (LAMBDA_REG)
    prior_i  = model value for player i  /  FantasyCalc value for pick bucket i

    Unknowns: every player with trade data  +  every pick bucket with trade data
    (e.g. "pick_2026_1_early", "pick_2026_2_mid", …)

Closed-form normal equations:
    (AᵀWA + λI) v = λ·prior        (b_t = 0: nothing left on RHS)

Properties
----------
• Picks are first-class unknowns - their values are derived from the same
  trade market that prices players, not from external tables.
• External pick table (FantasyCalc / DynastyProcess blend) serves as the
  regularization prior for picks, anchoring the solution when data is thin.
• Players with no trade data stay at their model prior (λ term dominates).
• LAMBDA_REG=5 → a player with decayed backing W keeps ~W/(W+5) of the
  trade-implied deviation at the solve layer (backing 3 ≈ 37%, backing
  ~12 ≈ 70%). The board-level confidence blend
  (value_guardrails.blend_wls_value, conf = backing/(backing+6)) is the
  single explicit confidence mechanism downstream; trade age is priced
  ONCE, in the decay weights - there is no separate freshness multiplier.
"""
from __future__ import annotations

import csv
import gc
import json
import logging
import os
import re
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from dashboard_services.db import get_conn
from dashboard_services.picks import load_pick_value_table
from data_building.trade_intel._helpers import _decay_weight
from data_building.trade_intel.league_types import LeagueType, calibration_mode
from data_building.value_guardrails import HEADROOM_CAP_RATIO, SF_NONQB_FLOOR_RATIO, ema_anchor_scale, joint_clamp_pair
from data_building.value_model_training import _load_state, _save_state

logger = logging.getLogger(__name__)

# The shared pool sets a 60s statement_timeout per connection
# (dashboard_services.db, tuned so a wedged WEB query fails fast). The
# calibration batch job runs heavy trade-history joins and ~2k-row write
# loops against the small production Postgres; in the 2026-11-30 cron run
# the dynasty WLS step was cancelled by that timeout (exit 1) and the
# calibrated tracks never landed, leaving served values == raw model
# values on both the 1QB and SF boards. Batch work therefore gets a
# generous timeout, applied with SET LOCAL so it is scoped to the current
# transaction and can never leak onto a pooled connection's next borrower.
_WLS_STATEMENT_TIMEOUT_MS = int(os.getenv("WLS_STATEMENT_TIMEOUT_MS", "600000"))
_WRITE_BATCH = 250


@contextmanager
def _wls_conn():
    """get_conn() with a batch-appropriate statement_timeout for this
    transaction (SET LOCAL: applies until commit/rollback, then the pooled
    connection reverts to the shared 60s default on its own)."""
    with get_conn() as conn:
        try:
            conn.execute(
                f"SET LOCAL statement_timeout = {_WLS_STATEMENT_TIMEOUT_MS}")
        except Exception:
            logger.debug("could not set WLS statement_timeout",
                         exc_info=True)
        yield conn

LAMBDA_REG         = 5.0   # regularization strength (higher = stronger pull toward model prior
                           # when trade data is thin). Cut 20 -> 5 on 2026-12-01: at λ=20 a
                           # top RB with decayed backing ~3 kept only ~13% of his trade
                           # market's deviation at the solve layer, and the freshness
                           # shrink + board conf blend then discounted the same thinness
                           # twice more (~4-5% end-to-end). λ=5 keeps ~37% at backing 3;
                           # the board conf blend is now the sole explicit confidence.
MAX_VALUE          = 999.9
MAX_LIFT           = 1.25  # trade market may lift a player up to +25% vs the prior
MIN_LIFT           = 0.75  # ...and cut down to -25%. Symmetric ±25% band around the
                           # consensus-anchored model prior: keeps the shown value within
                           # a sane distance of the external market (FantasyCalc/DP feed the
                           # prior) AND lets a sold-off player actually drop (the old
                           # floor-at-prior meant the market could only ever add value).
                           # Applied to both 1QB and SF: SF is derived by the same guarded
                           # solve as 1QB (no ratio override).
ANCHOR_BASKET_N    = 5     # anchor the top-N basket MEAN (not a single #1) to MAX_VALUE so
                           # one player's day-to-day WLS solve can't drag the whole board
TRADES_LOOKBACK_DAYS = 120 # only load trades from the last N days; decay is
                           # exponential (half-life 21d, floor 0.02 at the window edge)
MIN_REDRAFT_NATIVE_TRADES = int(os.environ.get("MIN_REDRAFT_NATIVE_TRADES", "500"))
# Max fractional day-over-day change for the PICK values written by this
# module (see _write_pick_values). 0.10 = ±10%/day. PLAYER values are no
# longer clamped here: since 2026-12-16 the model board's clamp in
# value_model_training is the single player clamp (breaker-aware and
# applied jointly across 1QB/SF), and a second clamp in this write layer
# capped every served move twice. Picks keep a clamp in this module
# because the pick file feeds back as the model build's pick table, where
# an unclamped step compounds day over day. Reads the same env override as
# the board clamp: VALUE_MOVE_CAP_OVERRIDE bypasses it for a one-off reset
# (set e.g. "50" ≈ unclamped for one run, then unset).
DAILY_MOVE_CAP     = float(os.environ.get("VALUE_MOVE_CAP_OVERRIDE", "0.10"))

# ---------------------------------------------------------------------------
# Thin-segment robustness (2026-10-29, retuned 2026-12-01)
#
# At the top of the board the native segment (one SF flag x one size bucket)
# can be extremely thin: on 2026-10-29 Bijan Robinson and Jahmyr Gibbs each
# had decayed native backing of ~2.9 in the default dynasty/1QB/10-team
# segment and no native trade newer than 23 days, yet a +0.58% vs +0.19%
# calibration difference flipped #1 overall on a tied prior. Two guards
# keep a thin segment from steering the board:
#   1. Segment borrowing - thin players (native backing below
#      THIN_BACKING_THRESHOLD) also draw on adjacent-segment trades at a
#      discounted decay weight, so a trade that happened in the "wrong"
#      bucket still counts for something. Doubly-adjacent trades (opposite
#      SF flag AND another size bucket - e.g. 12-team SF trades feeding the
#      1QB 10-team board) count too, at the steepest discount; that segment
#      is the most common dynasty format and excluding it entirely starved
#      the solve.
#   2. Top flip guard - calibration may not invert two top-50 players whose
#      priors are within FLIP_GUARD_MAX_GAP unless the flip is earned with
#      real, fresh native backing.
#   3. Cross-format flip guard (2026-12-16) - after both solves, an
#      RB/WR/TE pair may not sit in reverse order in SF vs 1QB unless the
#      SF inversion is wide (>= CROSS_FLIP_GUARD_MAX_GAP in both formats)
#      and earned in the SF segment. The per-format guards each run inside
#      one solve and can never see the two boards disagree.
# The third 2026-10-29 guard, the freshness shrink, was REMOVED on
# 2026-12-01: it multiplied the solved deviation by trade age even though
# age is already priced into the decay weights (and into backing itself),
# so staleness was counted three times end-to-end. Newest-trade age is
# still tracked - the flip guard's "earned flip" test and the persisted
# newest_trade_age_days diagnostic both use it - it just no longer scales
# values.
# ---------------------------------------------------------------------------
THIN_BACKING_THRESHOLD = 5.0   # native decayed backing below which a player is "thin"
BORROW_DISCOUNT_SIZE   = 0.5   # tier A: same SF flag, sizes outside the native bucket
BORROW_DISCOUNT_SF     = 0.35  # tier B: opposite SF flag, native size bucket
BORROW_DISCOUNT_DOUBLE = 0.20  # tier C: opposite SF flag AND another size bucket
FLIP_GUARD_TOP_N       = 50    # only the top-N players by prior are flip-guarded
FLIP_GUARD_MAX_GAP     = 0.01  # prior gap (relative to the higher prior) under 1%
FLIP_GUARD_MIN_BACKING = 10.0  # native backing that can earn a flip
FLIP_GUARD_MAX_TRADE_AGE_DAYS = 14  # ...with a native trade at most this old
# Cross-format guard (2026-12-16): a same-position pair may not sit in one
# order in 1QB and the reverse order in SF unless the SF flip is real -
# a >=2% gap in BOTH formats, earned with fresh native SF backing. SF
# should reprice QBs, not silently reshuffle RB/WR/TE.
CROSS_FLIP_GUARD_MAX_GAP = 0.02  # gap (relative to the higher value) under 2%
CROSS_FLIP_GUARD_POSITIONS = ("RB", "WR", "TE")  # QBs are exempt by design


def _borrow_discount(*, same_sf: bool, same_size: bool) -> float | None:
    """Decay-weight discount for a borrowed (adjacent-segment) trade.

    Tier A (same SF flag, different size bucket) keeps BORROW_DISCOUNT_SIZE;
    tier B (opposite SF flag, same size bucket) keeps BORROW_DISCOUNT_SF;
    tier C (doubly-adjacent: opposite SF flag AND different size bucket)
    keeps BORROW_DISCOUNT_DOUBLE. Only native trades (same/same) are not
    borrowed: returns None for that combination.
    """
    if same_sf and same_size:
        return None
    if same_sf:
        return BORROW_DISCOUNT_SIZE
    if same_size:
        return BORROW_DISCOUNT_SF
    return BORROW_DISCOUNT_DOUBLE


def _terms_touch_thin(terms: list[tuple[int, float]], thin_idx: set[int]) -> bool:
    """True when any term (unknown index) of a trade belongs to a thin player."""
    return any(idx in thin_idx for idx, _sign in terms)


def _apply_flip_guard(
    cal_players: np.ndarray,
    prior_players: np.ndarray,
    native_backing: np.ndarray,
    newest_age_days: list,
    *,
    top_n: int = FLIP_GUARD_TOP_N,
) -> np.ndarray:
    """Revert sub-1% prior-gap inversions among the top-`top_n` players.

    Walks players in prior-descending order (ties broken by index, so the
    result is deterministic). When a lower-prior player's calibrated value
    ranks above a higher-prior player whose prior gap is < FLIP_GUARD_MAX_GAP,
    BOTH revert to their priors - unless the lower-prior player earned the
    flip: native backing >= FLIP_GUARD_MIN_BACKING and a native trade at most
    FLIP_GUARD_MAX_TRADE_AGE_DAYS old. Player slice only.
    """
    out = np.array(cal_players, dtype=float)
    prior = np.asarray(prior_players, dtype=float)
    backing = np.asarray(native_backing, dtype=float)
    n = min(top_n, len(out))
    if n < 2:
        return out
    order = sorted(range(len(out)), key=lambda i: (-prior[i], i))[:n]
    for a in range(n):
        i = order[a]
        if prior[i] <= 0:
            continue
        for b in range(a + 1, n):
            j = order[b]
            if prior[j] <= 0 or prior[j] > prior[i]:
                continue
            if (prior[i] - prior[j]) / prior[i] >= FLIP_GUARD_MAX_GAP:
                continue
            if out[j] <= out[i]:
                continue
            age_j = newest_age_days[j] if j < len(newest_age_days) else None
            earned = (
                backing[j] >= FLIP_GUARD_MIN_BACKING
                and age_j is not None
                and age_j <= FLIP_GUARD_MAX_TRADE_AGE_DAYS
            )
            if earned:
                continue
            out[i] = prior[i]
            out[j] = prior[j]
    return out


def _apply_cross_format_flip_guard(
    cal_1qb: np.ndarray,
    cal_sf: np.ndarray,
    positions: list,
    native_backing_sf: np.ndarray,
    newest_age_days_sf: list,
    *,
    max_gap: float = CROSS_FLIP_GUARD_MAX_GAP,
) -> np.ndarray:
    """Revert unearned cross-format inversions in the SF player values.

    The per-format guard above runs inside each solve separately, so it
    can never see that the two boards disagree: a back can be RB6 in 1QB
    and RB7 in SF for no football reason. This guard runs AFTER both
    solves, per position (RB/WR/TE only - QBs may reorder freely in SF),
    walking each position in its 1QB order. When a player's SF value
    passes the player directly ahead of him in 1QB order, the inversion
    is reverted UNLESS it is both wide and earned:

      * wide: the pair's gap is >= `max_gap` in BOTH formats, and
      * earned: the passing player has native SF backing >=
        FLIP_GUARD_MIN_BACKING and a native SF trade at most
        FLIP_GUARD_MAX_TRADE_AGE_DAYS old.

    Reversion is the minimal adjustment that restores the 1QB order:
    the passing player's SF value is set equal to the value of the
    player he passed (a tie, never a push past him). No other value
    moves, and the 1QB values are never touched. Checking only the
    adjacent predecessor is enough: any non-adjacent inversion is a
    chain of adjacent ones, and each link is judged on its own gap and
    the passing player's own backing. An earned wide inversion stays
    and becomes the reference the next player is judged against.
    Player slice only; returns the adjusted SF array.
    """
    out = np.array(cal_sf, dtype=float)
    ref = np.asarray(cal_1qb, dtype=float)
    backing = np.asarray(native_backing_sf, dtype=float)
    n = min(len(out), len(ref))
    if n < 2:
        return out
    reverted = 0
    for pos in CROSS_FLIP_GUARD_POSITIONS:
        idxs = [i for i in range(n)
                if str(positions[i] or "").upper() == pos
                and ref[i] > 0 and out[i] > 0]
        idxs.sort(key=lambda i: (-ref[i], i))
        ref_idx: int | None = None
        for idx in idxs:
            if ref_idx is None:
                ref_idx = idx
                continue
            if out[idx] <= out[ref_idx]:
                ref_idx = idx
                continue
            # idx passes ref_idx in SF while trailing him in 1QB.
            gap_1qb = (ref[ref_idx] - ref[idx]) / ref[ref_idx]
            gap_sf = (out[idx] - out[ref_idx]) / out[idx]
            age = (newest_age_days_sf[idx]
                   if idx < len(newest_age_days_sf) else None)
            earned = (
                backing[idx] >= FLIP_GUARD_MIN_BACKING
                and age is not None
                and age <= FLIP_GUARD_MAX_TRADE_AGE_DAYS
            )
            if gap_1qb < max_gap or gap_sf < max_gap or not earned:
                out[idx] = out[ref_idx]
                reverted += 1
            # Whether the inversion was reverted (tie at the reference
            # value) or earned (idx keeps his higher value), idx is the
            # adjacent predecessor the next player is judged against;
            # out[ref_idx] already holds the right reference either way.
            ref_idx = idx
    if reverted:
        logger.info(
            "[trade_value_model] Cross-format flip guard reverted %d "
            "SF inversion(s) vs the 1QB order", reverted)
    return out


def _apply_sf_nonqb_floor(
    cal_1qb: np.ndarray,
    cal_sf: np.ndarray,
    positions: list,
    *,
    ratio: float = SF_NONQB_FLOOR_RATIO,
) -> np.ndarray:
    """Floor each non-QB's calibrated SF value at ``ratio`` x its 1QB value.

    The model board applies this floor (value_guardrails.sf_nonqb_floor)
    but the WLS calibrated track never did, so a thin SF solve could
    crater a non-QB's calibrated SF value far below his 1QB value (the
    tail collapse: ~110 in 1QB, ~30 in SF). Same shared ratio constant
    as the board. QBs are exempt (their SF premium is the point of the
    format), picks are not in this slice, and a 0 1QB value floors at 0.
    The floor is monotone in the 1QB value, so it cannot create a
    cross-format inversion the flip guard just removed. Player slice
    only; returns the adjusted SF array.
    """
    out = np.array(cal_sf, dtype=float)
    ref = np.asarray(cal_1qb, dtype=float)
    n = min(len(out), len(ref), len(positions))
    for i in range(n):
        if str(positions[i] or "").upper() in ("QB", "PICK"):
            continue
        floor = ratio * ref[i]
        if out[i] < floor:
            out[i] = floor
    return out


def _newest_age_days(newest_map: dict, idx: int, now: datetime) -> float | None:
    """Age in days of the newest tracked trade for unknown `idx`, or None."""
    ts = newest_map.get(idx)
    if ts is None:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return max(0.0, (now - ts).total_seconds() / 86400.0)


DATA_DIR = Path(__file__).resolve().parents[2] / "data"


# ---------------------------------------------------------------------------
# Pick bucket helpers
# ---------------------------------------------------------------------------

def _slot_to_bucket(slot: int, num_teams: int = 12) -> str:
    third = num_teams / 3
    if slot <= third:
        return "early"
    if slot <= third * 2:
        return "mid"
    return "late"


def _pick_key(asset: dict, current_year: int | None = None) -> str:
    """
    Map a pick asset to its WLS key.
    Current-year picks with a known slot keep exact slot: 'pick_2026_1_03'.
    Future picks (or current-year without slot) use buckets: 'pick_2027_1_early'.
    """
    if current_year is None:
        current_year = datetime.now().year
    try:
        rd = int(asset.get("pick_round") or 4)
    except (ValueError, TypeError):
        rd = 4
    try:
        year = int(asset.get("pick_season") or current_year)
    except (ValueError, TypeError):
        year = current_year

    slot = asset.get("pick_slot")

    # For current-year picks, use exact slot number when available
    if year == current_year and slot:
        try:
            slot_int = int(slot)
            return f"pick_{year}_{rd}_{slot_int:02d}"
        except (ValueError, TypeError):
            logger.debug("suppressed exception", exc_info=True)

    # Future picks (or current-year without slot): use bucket
    bucket: str | None = None
    if slot:
        try:
            bucket = _slot_to_bucket(int(slot))
        except (ValueError, TypeError):
            logger.debug("suppressed exception", exc_info=True)

    if bucket is None:
        order = asset.get("pick_order")
        if order in ("early", "mid", "late"):
            bucket = order

    return f"pick_{year}_{rd}_{bucket}" if bucket else f"pick_{year}_{rd}"


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------

def _col_names(league_type: int, league_size: int) -> tuple[str, str]:
    """Return (col_1qb, col_sf) column names in player_values for this combination."""
    mode = calibration_mode(league_type)
    if mode == "dynasty":
        if league_size == 10:
            return "calibrated_value_1qb", "calibrated_value_sf"
        return f"calibrated_value_{league_size}", f"calibrated_sf_value_{league_size}"
    else:
        if league_size == 10:
            return "redraft_value_1qb", "redraft_value_sf"
        return f"redraft_value_{league_size}", f"redraft_sf_value_{league_size}"


def _teams_filter(league_size: int) -> str:
    """SQL fragment to filter trade_intel_leagues by num_teams."""
    if league_size == 8:
        return "AND l.num_teams BETWEEN 6 AND 9"
    if league_size == 10:
        return "AND l.num_teams BETWEEN 9 AND 11"
    if league_size == 12:
        return "AND l.num_teams BETWEEN 11 AND 13"
    if league_size == 14:
        return "AND l.num_teams >= 14"
    return ""


def _borrowed_teams_filter(league_size: int) -> str | None:
    """SQL fragment for tier-A borrowed trades: sizes OUTSIDE the native bucket.

    Exactly complements _teams_filter for the canonical sizes, so a borrowed
    trade can never double-count a native one within the same matrix. Returns
    None when the native filter is unbounded (unknown size): no safe
    complement exists, so tier-A borrowing is skipped for that run.
    """
    if league_size == 8:
        return "AND (l.num_teams < 6 OR l.num_teams > 9)"
    if league_size == 10:
        return "AND (l.num_teams < 9 OR l.num_teams > 11)"
    if league_size == 12:
        return "AND (l.num_teams < 11 OR l.num_teams > 13)"
    if league_size == 14:
        return "AND l.num_teams < 14"
    return None


def _ensure_player_values_columns() -> None:
    """Idempotently add size-specific calibrated/redraft columns to player_values."""
    new_cols = [
        "calibrated_value_8", "calibrated_value_12", "calibrated_value_14",
        "calibrated_sf_value_8", "calibrated_sf_value_12", "calibrated_sf_value_14",
        "redraft_value_8", "redraft_value_12", "redraft_value_14",
        "redraft_sf_value_8", "redraft_sf_value_12", "redraft_sf_value_14",
    ]
    try:
        with _wls_conn() as conn:
            with conn.cursor() as cur:
                for col in new_cols:
                    cur.execute(
                        f"""
                        DO $$ BEGIN
                            IF NOT EXISTS (
                                SELECT 1 FROM information_schema.columns
                                WHERE table_name = 'player_values' AND column_name = '{col}'
                            ) THEN
                                ALTER TABLE player_values ADD COLUMN {col} NUMERIC;
                            END IF;
                        END $$;
                        """
                    )
    except Exception as e:
        logger.warning("[trade_value_model] Column migration failed (non-fatal): %s", e)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_prior(league_type: int = 2, league_size: int = 10) -> dict[str, dict]:
    """
    Load WLS regularization prior for players.
    Dynasty (2): raw model values (size-specific when available).
    Redraft (0): FC redraft values stored in player_values (size-specific fallback chain).
    """
    if calibration_mode(league_type) == "redraft":
        # Redraft prior: use FC redraft values; fall back through size chain
        if league_size == 10:
            c1  = "COALESCE(redraft_value_1qb, 0)"
            csf = "COALESCE(redraft_value_sf, redraft_value_1qb, 0)"
        else:
            c1  = f"COALESCE(redraft_value_{league_size}, redraft_value_1qb, 0)"
            csf = f"COALESCE(redraft_sf_value_{league_size}, redraft_value_sf, redraft_value_1qb, 0)"
        try:
            with _wls_conn() as conn:
                rows = conn.execute(
                    f"""
                    SELECT player_id, position, {c1} AS v1, {csf} AS vsf
                    FROM player_values
                    WHERE redraft_value_1qb IS NOT NULL AND redraft_value_1qb > 0
                    """
                ).fetchall()
            return {
                str(r["player_id"]): {
                    "value_1qb": float(r["v1"]),
                    "value_sf":  float(r["vsf"]),
                    "position":  str(r["position"] or "").upper(),
                }
                for r in rows
            }
        except Exception as e:
            logger.warning("[trade_value_model] Could not load redraft prior from DB: %s", e)
            return {}

    # Dynasty: use size-specific model values with fallback to base values
    from utils.utils import load_model_value_table
    value_table = load_model_value_table(apply_calibration=False) or []
    val_col = "value" if league_size == 10 else f"value_{league_size}"
    sf_col  = "sf_value" if league_size == 10 else f"sf_value_{league_size}"
    return {
        str(p["id"]): {
            "value_1qb": float(p.get(val_col) or p.get("value") or 0),
            "value_sf":  float(p.get(sf_col)  or p.get("sf_value") or p.get("value") or 0),
            "position":  str(p.get("position") or "").upper(),
        }
        for p in value_table
        if p.get("id") and (p.get(val_col) or p.get("value") or 0) > 0
    }


def _load_trades(season: int, is_sf: bool = False, league_type: int = 2, league_size: int = 10) -> list[dict]:
    teams_clause = _teams_filter(league_size)
    with _wls_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT t.id, t.created_at,
                   a.side, a.asset_type, a.player_id,
                   a.pick_season, a.pick_round, a.pick_order, a.pick_slot
            FROM trade_intel_trades t
            JOIN trade_intel_leagues l ON l.league_id = t.league_id
            LEFT JOIN trade_intel_assets a ON a.trade_id = t.id
            WHERE t.season = %s
              AND t.status = 'complete'
              AND COALESCE(l.is_superflex, FALSE) = %s
              AND l.league_type = %s
              AND (t.created_at IS NULL
                   OR t.created_at >= NOW() - make_interval(days => %s))
              {teams_clause}
            ORDER BY t.id
            """,
            (season, is_sf, league_type, TRADES_LOOKBACK_DAYS),
        ).fetchall()

    if not rows:
        return []

    assets_by_trade: dict[int, list] = defaultdict(list)
    created_by_trade: dict = {}
    for r in rows:
        tid = r["id"]
        if tid not in created_by_trade:
            created_by_trade[tid] = r["created_at"]
        if r["side"] is not None:
            assets_by_trade[tid].append({
                "side":        r["side"],
                "asset_type":  r["asset_type"],
                "player_id":   r["player_id"],
                "pick_season": r["pick_season"],
                "pick_round":  r["pick_round"],
                "pick_order":  r["pick_order"],
                "pick_slot":   r["pick_slot"],
            })
    del rows  # release raw DB result before building the final trades list

    now = datetime.now(tz=timezone.utc)
    trades = []
    for tid, created in created_by_trade.items():
        if created and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        days_ago = (now - created).total_seconds() / 86400 if created else 999
        trades.append({
            "assets":       assets_by_trade.get(tid, []),
            "decay_weight": _decay_weight(days_ago),
        })
    return trades


def _count_trades(season: int, is_sf: bool = False, league_type: int = 2, league_size: int = 10) -> int:
    """Cheap existence check for a market segment without materialising trades."""
    teams_clause = _teams_filter(league_size)
    with _wls_conn() as conn:
        row = conn.execute(
            f"""
            SELECT count(*) AS c
            FROM trade_intel_trades t
            JOIN trade_intel_leagues l ON l.league_id = t.league_id
            WHERE t.season = %s
              AND t.status = 'complete'
              AND COALESCE(l.is_superflex, FALSE) = %s
              AND l.league_type = %s
              AND (t.created_at IS NULL
                   OR t.created_at >= NOW() - make_interval(days => %s))
              {teams_clause}
            """,
            (season, is_sf, league_type, TRADES_LOOKBACK_DAYS),
        ).fetchone()
    return int(row["c"]) if row else 0


def _load_pick_keys(season: int, league_type: int = 2, league_size: int = 10) -> set[str]:
    """
    Union of pick-bucket keys across BOTH market segments (1QB + SF), via a
    lightweight DISTINCT query. Lets run_trade_value_model size the unknown
    vector without holding both full trade lists in memory at once (512Mi cap).
    """
    # Draft picks are dynasty assets. Ignoring them in true-redraft prevents
    # provider quirks/custom rules from manufacturing redraft pick values.
    if calibration_mode(league_type) == "redraft":
        return set()
    teams_clause = _teams_filter(league_size)
    with _wls_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT DISTINCT a.pick_season, a.pick_round, a.pick_order, a.pick_slot
            FROM trade_intel_trades t
            JOIN trade_intel_leagues l ON l.league_id = t.league_id
            JOIN trade_intel_assets a ON a.trade_id = t.id
            WHERE t.season = %s
              AND t.status = 'complete'
              AND l.league_type = %s
              AND a.asset_type = 'pick'
              AND (t.created_at IS NULL
                   OR t.created_at >= NOW() - make_interval(days => %s))
              {teams_clause}
            """,
            (season, league_type, TRADES_LOOKBACK_DAYS),
        ).fetchall()
    keys: set[str] = set()
    for r in rows:
        keys.add(_pick_key({
            "pick_season": r["pick_season"],
            "pick_round":  r["pick_round"],
            "pick_order":  r["pick_order"],
            "pick_slot":   r["pick_slot"],
        }, season))
    return keys


# ---------------------------------------------------------------------------
# Normal equations - picks and players as joint unknowns
# ---------------------------------------------------------------------------

def _build_normal_equations(
    trades: list[dict],
    all_idx: dict[str, int],
    N: int,
    current_year: int | None = None,
    league_type: int = LeagueType.DYNASTY,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """
    Accumulate AᵀWA (N×N) and AᵀWb (N,) without materialising the full matrix.
    Both players and pick unknowns are included - b_t = 0 for every trade.

    Returns (AtWA, AtWb, eligibility counts).
    """
    AtWA = np.zeros((N, N))
    AtWb = np.zeros(N)
    stats = {"accepted": 0, "rejected_pick": 0,
             "rejected_empty": 0, "rejected_one_sided": 0}

    for trade in trades:
        assets = trade["assets"]
        w      = trade["decay_weight"]

        # A redraft package containing a pick cannot be valued by simply deleting
        # the pick: doing so turns player+pick-for-player into player-for-player.
        if (calibration_mode(league_type) == "redraft"
                and any(a.get("asset_type") == "pick" for a in assets)):
            stats["rejected_pick"] += 1
            continue

        terms: list[tuple[int, float]] = []
        for a in assets:
            if a["asset_type"] == "player" and a["player_id"]:
                key = a["player_id"]
            elif a["asset_type"] == "pick":
                key = _pick_key(a, current_year)
            else:
                continue
            if key not in all_idx:
                continue
            sign = 1.0 if a["side"] == "a" else -1.0
            terms.append((all_idx[key], sign))

        if not terms:
            stats["rejected_empty"] += 1
            continue

        # Drop one-sided trades (multi-team fragments stored as separate records)
        has_a = any(s > 0 for _, s in terms)
        has_b = any(s < 0 for _, s in terms)
        if not has_a or not has_b:
            stats["rejected_one_sided"] += 1
            continue

        # b_t = 0: picks are in the matrix, nothing left on the RHS
        for idx_i, sign_i in terms:
            for idx_j, sign_j in terms:
                AtWA[idx_i, idx_j] += w * sign_i * sign_j
            # AtWb stays 0 for this trade

        stats["accepted"] += 1

    return AtWA, AtWb, stats


def _stream_normal_equations(
    season: int,
    is_sf: bool,
    league_type: int,
    league_size: int,
    all_idx: dict[str, int],
    N: int,
    current_year: int | None = None,
    *,
    teams_clause: str | None = None,
    weight_scale: float = 1.0,
    thin_idx: set[int] | None = None,
    newest_out: dict[int, datetime] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """
    Streaming equivalent of _load_trades + _build_normal_equations for the cron
    path. Iterates trade rows with a server-side cursor (batched fetch) and folds
    each trade into AᵀWA as it is read, so the full trade list is never resident.
    Trade memory is O(batch) rather than O(all trades) — the cron box is capped at
    512Mi and the popular league sizes carry very large trade volumes.

    Produces the exact same AᵀWA / AᵀWb / constraint count as the list-based path.

    Borrowed-pass knobs (defaults reproduce the native pass exactly):
      teams_clause  - replaces the native _teams_filter fragment.
      weight_scale  - multiplies each trade's decay weight (borrow discount).
      thin_idx      - when set, only trades touching one of these unknown
                      indices are folded in (thin-player gating).
      newest_out    - when given, updated in place with the newest accepted
                      trade's created_at per unknown index (newest-trade age).
    """
    clause = _teams_filter(league_size) if teams_clause is None else teams_clause
    AtWA = np.zeros((N, N))
    AtWb = np.zeros(N)
    stats = {"accepted": 0, "rejected_pick": 0,
             "rejected_empty": 0, "rejected_one_sided": 0}
    now  = datetime.now(tz=timezone.utc)

    def _flush(assets: list[dict], created) -> None:
        if (calibration_mode(league_type) == "redraft"
                and any(a.get("asset_type") == "pick" for a in assets)):
            stats["rejected_pick"] += 1
            return
        if not assets:
            stats["rejected_empty"] += 1
            return
        if created and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        days_ago = (now - created).total_seconds() / 86400 if created else 999
        w = _decay_weight(days_ago) * weight_scale

        terms: list[tuple[int, float]] = []
        for a in assets:
            if a["asset_type"] == "player" and a["player_id"]:
                key = a["player_id"]
            elif a["asset_type"] == "pick":
                key = _pick_key(a, current_year)
            else:
                continue
            if key not in all_idx:
                continue
            sign = 1.0 if a["side"] == "a" else -1.0
            terms.append((all_idx[key], sign))

        if not terms:
            stats["rejected_empty"] += 1
            return
        # Drop one-sided trades (multi-team fragments stored as separate records)
        if not any(s > 0 for _, s in terms) or not any(s < 0 for _, s in terms):
            stats["rejected_one_sided"] += 1
            return
        # Borrowed pass: a trade only counts if a thin player is in it.
        if thin_idx is not None and not _terms_touch_thin(terms, thin_idx):
            stats["rejected_no_thin"] = stats.get("rejected_no_thin", 0) + 1
            return
        for idx_i, sign_i in terms:
            for idx_j, sign_j in terms:
                AtWA[idx_i, idx_j] += w * sign_i * sign_j
        stats["accepted"] += 1
        if newest_out is not None and created is not None:
            for idx, _sign in terms:
                prev = newest_out.get(idx)
                if prev is None or created > prev:
                    newest_out[idx] = created

    cur_tid = None
    cur_assets: list[dict] = []
    cur_created = None
    with _wls_conn() as conn:
        # Server-side cursor: rows stream from the DB in itersize batches instead
        # of a single fetchall(), so memory stays flat regardless of row count.
        with conn.cursor(name="wls_trades_stream") as cur:
            cur.itersize = 5000
            cur.execute(
                f"""
                SELECT t.id, t.created_at,
                       a.side, a.asset_type, a.player_id,
                       a.pick_season, a.pick_round, a.pick_order, a.pick_slot
                FROM trade_intel_trades t
                JOIN trade_intel_leagues l ON l.league_id = t.league_id
                LEFT JOIN trade_intel_assets a ON a.trade_id = t.id
                WHERE t.season = %s
                  AND t.status = 'complete'
                  AND COALESCE(l.is_superflex, FALSE) = %s
                  AND l.league_type = %s
                  AND (t.created_at IS NULL
                       OR t.created_at >= NOW() - make_interval(days => %s))
                  {clause}
                ORDER BY t.id
                """,
                (season, is_sf, league_type, TRADES_LOOKBACK_DAYS),
            )
            for r in cur:
                tid = r["id"]
                if tid != cur_tid:
                    _flush(cur_assets, cur_created)
                    cur_tid = tid
                    cur_assets = []
                    cur_created = r["created_at"]
                if r["side"] is not None:
                    cur_assets.append({
                        "side":        r["side"],
                        "asset_type":  r["asset_type"],
                        "player_id":   r["player_id"],
                        "pick_season": r["pick_season"],
                        "pick_round":  r["pick_round"],
                        "pick_order":  r["pick_order"],
                        "pick_slot":   r["pick_slot"],
                    })
            _flush(cur_assets, cur_created)
    return AtWA, AtWb, stats


def _stream_borrowed_into(
    AtWA: np.ndarray,
    *,
    season: int,
    target_is_sf: bool,
    league_type: int,
    league_size: int,
    all_idx: dict[str, int],
    N: int,
    thin_idx: set[int],
) -> dict[str, int]:
    """Fold adjacent-segment trades for thin players into an existing AᵀWA.

    Tier A: same SF flag as the target segment, league sizes OUTSIDE the
    native bucket, at BORROW_DISCOUNT_SIZE of the decay weight.
    Tier B: opposite SF flag, native size bucket, at BORROW_DISCOUNT_SF.
    Tier C: opposite SF flag AND sizes outside the native bucket (the
    doubly-adjacent segment, e.g. 12-team SF for a 1QB 10-team target), at
    BORROW_DISCOUNT_DOUBLE.
    All three tiers are disjoint from each other and from the native
    segment by construction (the borrowed teams clause is the exact
    complement of the native one, and the SF flag splits each side), so no
    trade is double-counted within a matrix. A borrowed trade is folded in
    only when it touches a thin player (thin_idx). Streams like the native
    pass; returns accepted counts per tier.
    """
    counts = {"size": 0, "cross_sf": 0, "double": 0}
    if not thin_idx:
        return counts

    size_scale = _borrow_discount(same_sf=True, same_size=False)
    clause = _borrowed_teams_filter(league_size)
    if size_scale is not None and clause is not None:
        tmp, _atwb, stats_a = _stream_normal_equations(
            season, target_is_sf, league_type, league_size, all_idx, N, season,
            teams_clause=clause, weight_scale=size_scale, thin_idx=thin_idx)
        AtWA += tmp
        counts["size"] = int(stats_a.get("accepted", 0))
        del tmp

    sf_scale = _borrow_discount(same_sf=False, same_size=True)
    if sf_scale is not None:
        tmp, _atwb, stats_b = _stream_normal_equations(
            season, not target_is_sf, league_type, league_size, all_idx, N, season,
            weight_scale=sf_scale, thin_idx=thin_idx)
        AtWA += tmp
        counts["cross_sf"] = int(stats_b.get("accepted", 0))
        del tmp

    double_scale = _borrow_discount(same_sf=False, same_size=False)
    if double_scale is not None and clause is not None:
        tmp, _atwb, stats_c = _stream_normal_equations(
            season, not target_is_sf, league_type, league_size, all_idx, N,
            season, teams_clause=clause, weight_scale=double_scale,
            thin_idx=thin_idx)
        AtWA += tmp
        counts["double"] = int(stats_c.get("accepted", 0))
        del tmp

    return counts


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------

def _solve(
    AtWA: np.ndarray,
    AtWb: np.ndarray,
    prior: np.ndarray,
    lambda_reg: float,
) -> np.ndarray:
    """Solve the regularised normal equations (AᵀWA + λI)v = AᵀWb + λ·prior."""
    N   = len(prior)
    lhs = AtWA + lambda_reg * np.eye(N)
    rhs = AtWb + lambda_reg * prior
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


# ---------------------------------------------------------------------------
# DB / file writes
# ---------------------------------------------------------------------------

def _band_pick_values(values, priors, has_real_prior, min_lift, max_lift):
    """Band pick solve outputs to [min_lift, max_lift] x prior, like players.

    Only picks with a REAL external prior are banded: a pick whose prior
    is the no-external-value floor has nothing honest to band against, so
    trade data prices it freely (floored at 0, as before). Pure function
    over the pick slice (indices n_pl: of the solve vectors) so it is
    testable without the DB or the solver.
    """
    out = np.clip(np.asarray(values, dtype=float), 0.0, None)
    for j in range(len(out)):
        if not has_real_prior[j]:
            continue
        prior = float(priors[j])
        if prior > 0:
            out[j] = min(max(out[j], prior * min_lift), prior * max_lift)
    return out


def _clamp_to_prev(new_val, prev_val):
    """Bound a new PICK value to ±DAILY_MOVE_CAP of its previous value.

    Player values are NOT clamped in this module anymore (the model board
    clamp is the single player clamp); this remains only as the fallback
    for pick keys that exist in just one format in _write_pick_values.

    Returns new_val unchanged when there is no usable history (first run / new
    player), so values can still establish freely but can't swing day to day.
    """
    if new_val is None:
        return new_val
    if prev_val is None or prev_val <= 0:
        return new_val
    lo = prev_val * (1.0 - DAILY_MOVE_CAP)
    hi = prev_val * (1.0 + DAILY_MOVE_CAP)
    return round(min(max(float(new_val), lo), hi), 2)


def _prev_values(conn, col_1qb: str, col_sf: str, pids: list[str]) -> dict:
    """Map player_id -> (prev_1qb, prev_sf) for the target calibrated columns."""
    if not pids:
        return {}
    rows = conn.execute(
        f"SELECT player_id, {col_1qb} AS v1, {col_sf} AS vsf "
        "FROM player_values WHERE player_id = ANY(%s)",
        (list(pids),),
    ).fetchall()
    out: dict = {}
    for r in rows:
        out[str(r["player_id"])] = (
            float(r["v1"]) if r["v1"] is not None else None,
            float(r["vsf"]) if r["vsf"] is not None else None,
        )
    return out


def _write_calibrated(rows: list[dict], league_size: int = 10) -> int:
    """Write WLS dynasty results to size-specific calibrated columns.

    Writes are chunked into _WRITE_BATCH-row transactions: one transaction
    spanning the whole ~2k-row player set holds locks (and one failure
    rolls back everything) on the small production Postgres. Values are
    written unclamped: the model board's day-over-day clamp is the single
    player clamp (see the clamp section in value_model_training).
    """
    if not rows:
        return 0
    col_1qb, col_sf = _col_names(LeagueType.DYNASTY, league_size)
    written = 0
    for start in range(0, len(rows), _WRITE_BATCH):
        batch = rows[start:start + _WRITE_BATCH]
        with _wls_conn() as conn:
            # Per-player trade backing columns (confidence signal for the value model's
            # WLS blend). Idempotent migration so older DBs gain the columns.
            conn.execute(
                "ALTER TABLE player_values "
                "ADD COLUMN IF NOT EXISTS calibration_backing NUMERIC, "
                "ADD COLUMN IF NOT EXISTS calibration_backing_sf NUMERIC"
            )
            conn.execute(
                "ALTER TABLE player_values "
                "ADD COLUMN IF NOT EXISTS calibration_newest_trade_age_days NUMERIC"
            )
            conn.execute(
                "ALTER TABLE player_values "
                "ADD COLUMN IF NOT EXISTS calibration_backing_native NUMERIC, "
                "ADD COLUMN IF NOT EXISTS calibration_backing_native_sf NUMERIC"
            )
            for r in batch:
                # No day-over-day clamp here anymore (2026-12-16): the
                # model board clamp is the single player clamp, applied
                # jointly across formats with the event breaker. Writing
                # unclamped calibrated values also stops the two stacked
                # clamps from capping a served move twice.
                params: dict = {
                    "player_id": r["player_id"],
                    "v1":  r["calibrated_value_1qb"],
                    "vsf": r["calibrated_value_sf"],
                }
                extra = ""
                if league_size == 10:
                    extra = (", calibration_weight = %(calibration_weight)s"
                             ", calibration_source = %(calibration_source)s"
                             ", calibration_backing = %(calibration_backing)s"
                             ", calibration_backing_sf = %(calibration_backing_sf)s"
                             ", calibration_backing_native = %(calibration_backing_native)s"
                             ", calibration_backing_native_sf = %(calibration_backing_native_sf)s"
                             ", calibration_newest_trade_age_days = %(newest_trade_age_days)s")
                    params["calibration_weight"] = r["calibration_weight"]
                    params["calibration_source"] = r["calibration_source"]
                    params["calibration_backing"] = r.get("calibration_backing", 0.0)
                    params["calibration_backing_sf"] = r.get("calibration_backing_sf", 0.0)
                    # Native-segment backing (no borrowed tiers), persisted
                    # for the board clamp's event breaker: the blended
                    # backing above includes discounted borrowed trades
                    # and would overstate a player's own-segment evidence.
                    params["calibration_backing_native"] = r.get("calibration_backing_native", 0.0)
                    params["calibration_backing_native_sf"] = r.get("calibration_backing_native_sf", 0.0)
                    params["newest_trade_age_days"] = r.get("newest_trade_age_days")
                conn.execute(
                    f"""
                    UPDATE player_values SET
                        {col_1qb} = %(v1)s,
                        {col_sf}  = %(vsf)s
                        {extra}
                    WHERE player_id = %(player_id)s
                    """,
                    params,
                )
        written += len(batch)
    return written


def _write_redraft_values(
    rows: list[dict], league_size: int = 10, *,
    write_1qb: bool = True, write_sf: bool = True,
) -> int:
    """Write WLS redraft results to size-specific redraft columns."""
    if not rows:
        return 0
    col_1qb, col_sf = _col_names(LeagueType.REDRAFT, league_size)
    if not write_1qb and not write_sf:
        return 0
    written = 0
    for start in range(0, len(rows), _WRITE_BATCH):
        batch = rows[start:start + _WRITE_BATCH]
        with _wls_conn() as conn:
            for r in batch:
                assignments = []
                if write_1qb:
                    assignments.append(f"{col_1qb} = %(v1)s")
                if write_sf:
                    assignments.append(f"{col_sf} = %(vsf)s")
                conn.execute(
                    f"UPDATE player_values SET {', '.join(assignments)} "
                    "WHERE player_id = %(player_id)s",
                    {
                        "player_id": r["player_id"],
                        # Unclamped, same as the dynasty writer: the model
                        # board clamp is the single player clamp.
                        "v1":  r["redraft_value_1qb"],
                        "vsf": r["redraft_value_sf"],
                    },
                )
        written += len(batch)
    return written


def _read_prev_pick_values() -> tuple[dict, dict]:
    """Previous (1qb, sf) pick dicts from the WLS pick file, or ({}, {})
    when the file is missing/unreadable (first run: nothing to clamp
    against, so values establish freely)."""
    try:
        path = DATA_DIR / "pick_values_wls_latest.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return (data.get("1qb") or {}, data.get("sf") or {})
    except Exception:
        logger.debug("[trade_value_model] could not read previous pick values",
                     exc_info=True)
    return {}, {}


def _pick_scale_change(values: dict, prev: dict) -> bool:
    """True when a pick dict's move vs its previous file is a uniform
    scale change rather than per-pick repricing: at least 4 shared keys,
    the median ratio moves by more than DAILY_MOVE_CAP, and at least 80%
    of shared keys sit within ±3% of that median ratio. A table-wide
    rescale (anchor/scale correction) is not noise to damp — clamping it
    at 10%/day left half the buckets laddering at exactly -10.00% while
    sibling buckets jumped free (2026-12-16 audit) — so scale changes are
    exempt from the pick clamp. Genuinely mixed moves are not exempt.
    """
    ratios = []
    for k, v in values.items():
        p = prev.get(k)
        if p and float(p) > 0 and v is not None and float(v) > 0:
            ratios.append(float(v) / float(p))
    if len(ratios) < 4:
        return False
    ratios.sort()
    median = ratios[len(ratios) // 2]
    if abs(median - 1.0) <= DAILY_MOVE_CAP:
        return False
    near = sum(1 for r in ratios if abs(r / median - 1.0) <= 0.03)
    return near / len(ratios) >= 0.8


def _band_to_external_prior(value: float, prior) -> float:
    """Bound a written pick value to [MIN_LIFT, MAX_LIFT] x its real
    external prior — the same ±25% band the solve applies via
    _band_pick_values. Returns the value unchanged when there is no
    usable prior (floor-only keys keep the existing clamp behavior)."""
    if prior is None:
        return value
    prior = float(prior)
    if prior <= 0:
        return value
    return min(max(float(value), prior * MIN_LIFT), prior * MAX_LIFT)


def _write_pick_values(pick_values_1qb: dict[str, float], pick_values_sf: dict[str, float],
                       pick_priors: dict | None = None) -> None:
    """
    Write WLS-derived pick values to a JSON file consumed by load_pick_value_table().
    Keys are in load_pick_value_table() format: '{year}_{rd}_{bucket}'.

    Each value is clamped to ±DAILY_MOVE_CAP vs the value in the file
    being overwritten. This file feeds back as the model build's pick
    table, so an unclamped step here compounds day over day; player
    writes were clamped all along and pick writes were not, which is how
    1QB bucket picks ran ~+19%/day for a week in December 2026. Keys with
    no previous value pass through unclamped.

    Two refinements (2026-12-16): the clamp is applied JOINTLY across
    formats (joint_clamp_pair: when either format's move exceeds the cap,
    both are scaled by the same factor, so the clamp cannot flip a pick
    between 1QB and SF), and a uniform table-wide scale change is exempt
    (see _pick_scale_change) instead of laddering at the cap for days.

    Final guard (2026-12-18): whatever the clamp/exemption decided, a
    value with a REAL external prior is re-banded to
    [MIN_LIFT, MAX_LIFT] x that prior before it is written. The solve's
    own band (_band_pick_values) runs BEFORE the anchor normalization
    and the SF re-anchor, and those uniform factors multiply the pick
    slice too — so banded solve outputs could still land ~1.2x over the
    band, and with the scale-change exemption waiving the ±10% clamp the
    file ratcheted ~+19%/day from Dec 8-18 (2028 1st Mid: 230.8 ->
    940.5) while every served surface priced the same pick at 218.5.
    The exemption's legitimate case survives: a genuine rescale moves
    the external priors with the board (DP priors are normalized off
    the board tops; pick-stats are trade-derived), so the corrected
    level sits inside the band and lands in one write, unladdered. What
    the band refuses is a uniform drift AWAY from the external anchor —
    which is exactly the compounding signature, and it is refused every
    day, so the drift cannot accumulate. Keys with no real prior
    (floor-only) are untouched by this pass. pick_priors maps
    '{year}_{rd}_{bucket}' -> {"1qb": float|None, "sf": float|None},
    resolved exactly as the solve resolves them (_pick_prior_lookup).
    """
    prev_1qb, prev_sf = _read_prev_pick_values()
    exempt_1qb = _pick_scale_change(pick_values_1qb, prev_1qb)
    exempt_sf = _pick_scale_change(pick_values_sf, prev_sf)
    clamped_1qb: dict = {}
    clamped_sf: dict = {}
    for k in set(pick_values_1qb) | set(pick_values_sf):
        v1 = pick_values_1qb.get(k)
        vsf = pick_values_sf.get(k)
        if v1 is not None and vsf is not None \
                and prev_1qb.get(k) and prev_sf.get(k):
            n1, nsf = joint_clamp_pair(
                v1, prev_1qb[k], vsf, prev_sf[k], DAILY_MOVE_CAP)
            clamped_1qb[k] = round(float(n1), 2) if not exempt_1qb else v1
            clamped_sf[k] = round(float(nsf), 2) if not exempt_sf else vsf
        else:
            if v1 is not None:
                clamped_1qb[k] = v1 if exempt_1qb else _clamp_to_prev(v1, prev_1qb.get(k))
            if vsf is not None:
                clamped_sf[k] = vsf if exempt_sf else _clamp_to_prev(vsf, prev_sf.get(k))

    if pick_priors:
        for key, priors in pick_priors.items():
            if not isinstance(priors, dict):
                continue
            if key in clamped_1qb:
                clamped_1qb[key] = round(_band_to_external_prior(
                    clamped_1qb[key], priors.get("1qb")), 2)
            if key in clamped_sf:
                clamped_sf[key] = round(_band_to_external_prior(
                    clamped_sf[key], priors.get("sf")), 2)

    today = date.today().isoformat()
    payload = {"date": today, "1qb": clamped_1qb, "sf": clamped_sf}

    (DATA_DIR / "pick_values_wls_latest.json").write_text(json.dumps(payload, indent=2))

    logger.info("[trade_value_model] Wrote %d WLS pick values", len(clamped_1qb))


# ---------------------------------------------------------------------------
# DynastyProcess pick priors (2026-12-16)
# ---------------------------------------------------------------------------
# The pick-stats prior (load_pick_value_table(use_wls_overlay=False)) is
# trade-derived but circular — analytics splits package value using the
# pick table itself — and it cannot exist at all for round-5 buckets
# (pick stats cap at round 4) or for thin buckets under the trade-count
# gate. DynastyProcess publishes independent bucket values for BOTH
# formats in the same CSV the player boards already read, so those are
# the external prior for every bucket key DP publishes: the solve pulls
# toward them and the [0.75, 1.25]x band binds against them. Keys DP
# does not publish keep the existing pick-stats / floor behavior.

_DP_PICK_NAME_RE = re.compile(
    r"^(\d{4})\s+(Early|Mid|Late)\s+(\d+)(?:st|nd|rd|th)$", re.IGNORECASE)

DYNASTYPROCESS_VALUES_PATH = DATA_DIR / "dynastyprocess_values.csv"


def _load_dp_pick_priors(board_top_1qb: float, board_top_sf: float,
                         path: Path | None = None) -> dict[str, dict[str, float]]:
    """DP bucket values normalized onto the pick-table scale, per format.

    Returns {"2027_1_early": {"1qb": v, "sf": v}, ...}. Normalization is
    the codebase's external-pick pattern (see
    dashboard_services.picks._load_fc_slot_pick_values): raw value x
    (our board's top player value / DP's top player value), per format,
    so a DP bucket lands on the same 0-999.9 scale as the rest of the
    pick table. Keys DP does not publish are absent — never fabricated.
    Returns {} when the CSV or either board top is unusable.
    """
    path = path or DYNASTYPROCESS_VALUES_PATH
    if board_top_1qb <= 0 or board_top_sf <= 0 or not path.exists():
        return {}
    picks: dict[str, tuple[float, float]] = {}
    top_1qb = top_sf = 0.0
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("player") or "").strip()
                try:
                    v1 = float(row.get("value_1qb") or 0)
                    v2 = float(row.get("value_2qb") or 0)
                except (TypeError, ValueError):
                    continue
                m = _DP_PICK_NAME_RE.match(name)
                if m:
                    key = f"{m.group(1)}_{int(m.group(3))}_{m.group(2).lower()}"
                    picks[key] = (v1, v2)
                else:
                    top_1qb = max(top_1qb, v1)
                    top_sf = max(top_sf, v2)
    except Exception:
        logger.warning("[trade_value_model] Failed to load DP pick priors",
                       exc_info=True)
        return {}
    if top_1qb <= 0 or top_sf <= 0:
        return {}
    scale_1qb = board_top_1qb / top_1qb
    scale_sf = board_top_sf / top_sf
    out: dict[str, dict[str, float]] = {}
    for key, (v1, v2) in picks.items():
        entry: dict[str, float] = {}
        if v1 > 0:
            entry["1qb"] = round(v1 * scale_1qb, 2)
        if v2 > 0:
            entry["sf"] = round(v2 * scale_sf, 2)
        if entry:
            out[key] = entry
    return out


def _resolve_pick_prior(key: str, fmt: str, dp_pick_priors: dict,
                        ext_pick_values: dict) -> float | None:
    """Real external prior for one pick key/format, or None (floor-only).

    DP bucket values win where DP publishes the key — an independent
    market source, with actual 2QB values for SF instead of the old flat
    x1.5. Everything else falls back to the pick-stats table exactly as
    before, its SF axis at x1.5 of the format-agnostic table value.
    """
    # key format: "pick_{year}_{rd}_{bucket}" - strip prefix for lookup
    lookup = key[len("pick_"):]  # e.g. "2026_1_early"
    dp = dp_pick_priors.get(lookup)
    if dp is not None and dp.get(fmt):
        return float(dp[fmt])
    val = ext_pick_values.get(lookup) or ext_pick_values.get(lookup.rsplit("_", 1)[0])
    if not val:
        return None
    val = float(val)
    return val * 1.5 if fmt == "sf" else val


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _detect_season() -> int:
    with _wls_conn() as conn:
        row = conn.execute(
            "SELECT MAX(season) AS s FROM trade_intel_trades WHERE status = 'complete'"
        ).fetchone()
    return int(row["s"]) if row and row["s"] else 2025


def run_trade_value_model(
    season: int | None = None,
    lambda_reg: float  = LAMBDA_REG,
    league_type: int   = 2,
    league_size: int   = 10,
    *,
    min_lift: float = MIN_LIFT,
    max_lift: float = MAX_LIFT,
    dry_run: bool = False,
    min_native_trades: int | None = None,
    write_formats: tuple[str, ...] = ("1qb", "sf"),
) -> dict:
    """
    Derive player (and pick) values from trade patterns via WLS.

    league_type=2 (dynasty): writes calibrated_value_{size} / calibrated_sf_value_{size}
                              + pick values to JSON (size=10 only).
    league_type=0 (redraft):  writes redraft_value_{size} / redraft_sf_value_{size}.
    league_size: 8, 10 (default), 12, or 14 - filters trades by league num_teams.

    lambda_reg: regularization strength (default LAMBDA_REG=5; a player with
        decayed backing W keeps ~W/(W+λ) of the trade-implied deviation).

    SF is derived by the SAME guarded WLS solve as 1QB — banded to
        [min_lift, max_lift] × the external SF prior — with no ratio override.
    min_lift / max_lift: the symmetric band the trade solve is clamped to, as a
        fraction of the external prior (defaults ±25%). Lower max_lift to tighten
        how far the market may lift a player above the prior.
    dry_run: compute and return the rows WITHOUT writing to player_values / picks.
        The result then carries ``rows`` (the computed player rows) and ``priors``
        (per-player external prior + position) so a caller can preview the board.
    """
    _ensure_player_values_columns()

    if season is None:
        season = _detect_season()

    mode = calibration_mode(league_type)
    invalid_formats = set(write_formats) - {"1qb", "sf"}
    if invalid_formats:
        raise ValueError(f"Unsupported write formats: {sorted(invalid_formats)}")
    logger.info(
        "[trade_value_model] Season %d | mode=%s | size=%d | λ=%.1f",
        season, mode, league_size, lambda_reg,
    )

    player_prior  = _load_prior(league_type, league_size)

    # External pick table is the regularization prior for pick buckets.
    # Must bypass WLS overlay to avoid using our own previous output as prior.
    try:
        ext_pick_values = load_pick_value_table(use_wls_overlay=False)
        logger.info("[trade_value_model] Loaded %d external pick values (prior)", len(ext_pick_values))
    except Exception as e:
        logger.warning("[trade_value_model] Failed to load pick value prior: %s", e)
        ext_pick_values = {}

    # Segment existence is checked cheaply (COUNT) so we never hold both full
    # trade lists resident at once — each trade carries a list of per-asset dicts
    # and that is the dominant memory cost, with the cron box capped at 512Mi.
    # Each segment's trades are loaded only while its matrix is built, then freed.
    has_1qb = _count_trades(season, is_sf=False, league_type=league_type, league_size=league_size) > 0
    has_sf  = _count_trades(season, is_sf=True,  league_type=league_type, league_size=league_size) > 0

    if not has_1qb and not has_sf:
        logger.warning("[trade_value_model] No trade data - nothing to solve.")
        return {"written": 0, "trades_used": 0, "players": 0}

    if not player_prior:
        logger.warning("[trade_value_model] No prior data - nothing to solve.")
        return {"written": 0, "trades_used": 0, "players": 0}

    # Fallback: an empty segment borrows the other's trades (preserves prior
    # behaviour where trades_1qb/trades_sf aliased each other when one was empty).
    src_1qb_is_sf = not has_1qb   # 1QB matrix uses SF trades when the 1QB segment is empty
    src_sf_is_sf  = has_sf        # SF matrix uses 1QB trades when the SF segment is empty

    # Pick-bucket keys (exact slots for current year, buckets for future) across
    # both segments — fetched directly so neither trade list need be resident yet.
    pick_keys_seen = _load_pick_keys(season, league_type, league_size)

    player_ids = sorted(player_prior.keys())
    pick_keys  = sorted(pick_keys_seen)

    # Unified index: players first, then pick buckets
    all_ids = player_ids + pick_keys
    all_idx = {aid: i for i, aid in enumerate(all_ids)}
    N       = len(all_ids)
    n_pl    = len(player_ids)

    logger.info(
        "[trade_value_model] %d players + %d pick buckets = %d unknowns "
        "(1QB segment=%s, SF segment=%s)",
        n_pl, len(pick_keys), N, has_1qb, has_sf,
    )

    # DynastyProcess bucket priors: an independent external anchor for
    # every bucket key DP publishes (both formats, every round it
    # publishes — round 5 included, which pick stats can never price).
    # Normalized against this run's own player-prior board tops.
    try:
        _board_top_1qb = max(float(p["value_1qb"]) for p in player_prior.values())
        _board_top_sf = max(float(p["value_sf"]) for p in player_prior.values())
        dp_pick_priors = _load_dp_pick_priors(_board_top_1qb, _board_top_sf)
        if dp_pick_priors:
            logger.info("[trade_value_model] Loaded %d DP pick bucket priors",
                        len(dp_pick_priors))
    except Exception as e:
        logger.warning("[trade_value_model] Failed to load DP pick priors: %s", e)
        dp_pick_priors = {}

    # Build prior vectors: player priors then pick priors
    def _pick_prior_lookup(key: str, fmt: str) -> float | None:
        return _resolve_pick_prior(key, fmt, dp_pick_priors, ext_pick_values)

    def _pick_prior(key: str, fmt: str) -> float:
        val = _pick_prior_lookup(key, fmt)
        return val if val is not None else 50.0  # 50-point floor if no external prior

    # Which picks carry a REAL external prior (vs the 50-point floor),
    # per format: a DP-published bucket is real-prior on both axes,
    # while the pick-stats fallback's SF axis derives from the same
    # table value. Only real-prior picks are banded to their prior
    # after the solve.
    pick_has_real_prior_1qb = [_pick_prior_lookup(k, "1qb") is not None
                               for k in pick_keys]
    pick_has_real_prior_sf = [_pick_prior_lookup(k, "sf") is not None
                              for k in pick_keys]

    prior_1qb = np.array(
        [player_prior[pid]["value_1qb"] for pid in player_ids] +
        [_pick_prior(k, "1qb") for k in pick_keys]
    )
    prior_sf = np.array(
        [player_prior[pid]["value_sf"] for pid in player_ids] +
        [_pick_prior(k, "sf") for k in pick_keys]
    )

    # Log top 5 player priors
    top_prior_idx = np.argsort(prior_1qb[:n_pl])[::-1][:5]
    logger.info("[trade_value_model] Top 5 player priors (1QB):")
    for i in top_prior_idx:
        logger.info("  pid=%-12s  prior=%.2f", player_ids[i], prior_1qb[i])

    logger.info("[trade_value_model] Building normal equations (N=%d)...", N)
    # Stream each segment's trades straight into its matrix (server-side cursor,
    # no full list resident). The empty-segment fallback just streams the other
    # segment via the src_* flags chosen above. Both matrices are N×N (small);
    # only the streaming batch and the current trade add to peak memory.
    # newest_*_map tracks each unknown's newest trade in the stream that fed
    # its matrix (the native segment, or the whole-segment fallback source
    # when the native segment was empty) for the flip guard + age diagnostics below.
    newest_1qb_map: dict[int, datetime] = {}
    AtWA_1qb, AtWb_1qb, stats_1qb = _stream_normal_equations(
        season, src_1qb_is_sf, league_type, league_size, all_idx, N, season,
        newest_out=newest_1qb_map)
    # Native backing BEFORE any borrowing: it decides who is thin, and it is
    # what the flip guard treats as "earned" backing.
    backing_1qb_native = np.diag(AtWA_1qb)[:n_pl].copy()
    borrowed_1qb = {"size": 0, "cross_sf": 0, "double": 0}
    if has_1qb:
        thin_1qb = {i for i in range(n_pl)
                    if backing_1qb_native[i] < THIN_BACKING_THRESHOLD}
        if thin_1qb:
            borrowed_1qb = _stream_borrowed_into(
                AtWA_1qb, season=season, target_is_sf=False,
                league_type=league_type, league_size=league_size,
                all_idx=all_idx, N=N, thin_idx=thin_1qb)
            logger.info(
                "[trade_value_model] 1QB borrowing: %d size-tier + %d SF-tier "
                "+ %d doubly-adjacent trades folded in for %d thin players",
                borrowed_1qb["size"], borrowed_1qb["cross_sf"],
                borrowed_1qb["double"], len(thin_1qb))
    gc.collect()
    newest_sf_map: dict[int, datetime] = {}
    AtWA_sf,  AtWb_sf,  stats_sf  = _stream_normal_equations(
        season, src_sf_is_sf, league_type, league_size, all_idx, N, season,
        newest_out=newest_sf_map)
    backing_sf_native = np.diag(AtWA_sf)[:n_pl].copy()
    borrowed_sf = {"size": 0, "cross_sf": 0, "double": 0}
    if has_sf:
        thin_sf = {i for i in range(n_pl)
                   if backing_sf_native[i] < THIN_BACKING_THRESHOLD}
        if thin_sf:
            borrowed_sf = _stream_borrowed_into(
                AtWA_sf, season=season, target_is_sf=True,
                league_type=league_type, league_size=league_size,
                all_idx=all_idx, N=N, thin_idx=thin_sf)
            logger.info(
                "[trade_value_model] SF borrowing: %d size-tier + %d 1QB-tier "
                "+ %d doubly-adjacent trades folded in for %d thin players",
                borrowed_sf["size"], borrowed_sf["cross_sf"],
                borrowed_sf["double"], len(thin_sf))
    gc.collect()
    M_1qb = stats_1qb["accepted"]
    M_sf = stats_sf["accepted"]
    M = M_1qb + M_sf

    source_1qb = "borrowed_sf" if src_1qb_is_sf else "native_1qb"
    source_sf = "native_sf" if src_sf_is_sf else "borrowed_1qb"
    summary = {
        # Keep the historical field as the 1QB count for API compatibility;
        # callers that need the complete picture should use the explicit fields.
        "trades_used": M_1qb,
        "trades_used_total": M,
        "trades_used_1qb": M_1qb,
        "trades_used_sf": M_sf,
        "source_1qb": source_1qb,
        "source_sf": source_sf,
        "borrowed_into_1qb_size": borrowed_1qb["size"],
        "borrowed_into_1qb_cross_sf": borrowed_1qb["cross_sf"],
        "borrowed_into_1qb_double": borrowed_1qb["double"],
        "borrowed_into_sf_size": borrowed_sf["size"],
        "borrowed_into_sf_cross_1qb": borrowed_sf["cross_sf"],
        "borrowed_into_sf_double": borrowed_sf["double"],
        **{f"{key}_1qb": value for key, value in stats_1qb.items() if key != "accepted"},
        **{f"{key}_sf": value for key, value in stats_sf.items() if key != "accepted"},
    }

    logger.info("[trade_value_model] %d trade constraints - solving...", M)
    v_1qb = _solve(AtWA_1qb, AtWb_1qb, prior_1qb, lambda_reg)
    # Per-player 1QB "backing" = diagonal of AᵀWA (total decayed weight of trades
    # the player appears in). Persisted so the value model can confidence-weight
    # the WLS blend (rich trade history → trust WLS; thin → lean on vendors).
    # Captured before the matrix is freed.
    backing_1qb = np.diag(AtWA_1qb)[:n_pl].copy()
    del AtWA_1qb, AtWb_1qb
    gc.collect()
    v_sf  = _solve(AtWA_sf,  AtWb_sf,  prior_sf,  lambda_reg)
    # Per-player SF "backing" = diagonal of AᵀWA (total decayed weight of SF
    # trades the player appears in). Used to blend the SF solve vs the derived SF
    # value for skill players. Captured before the matrix is freed.
    sf_backing = np.diag(AtWA_sf)[:n_pl].copy()
    del AtWA_sf, AtWb_sf
    gc.collect()

    # Players: band the trade solve to ±25% of the prior (MIN_LIFT..MAX_LIFT),
    # symmetric so the market can mark a player down as well as up.
    v_1qb_pos = np.clip(v_1qb, 0.0, None)
    v_sf_pos  = np.clip(v_sf,  0.0, None)
    for i in range(n_pl):
        if prior_1qb[i] > 0:
            v_1qb_pos[i] = max(v_1qb_pos[i], prior_1qb[i] * min_lift)
            v_1qb_pos[i] = min(v_1qb_pos[i], prior_1qb[i] * max_lift)
        if prior_sf[i] > 0:
            v_sf_pos[i]  = max(v_sf_pos[i],  prior_sf[i]  * min_lift)
            v_sf_pos[i]  = min(v_sf_pos[i],  prior_sf[i]  * max_lift)
    # Picks: band to ±25% of the prior like players, but ONLY where the
    # prior is a real external value — floor-only picks have nothing
    # honest to band against and stay free (floored at 0). Picks used to
    # be left entirely free here while players were banded AND their
    # writes clamped; after the 2026-12-01 solve retune (λ 20 -> 5) that
    # asymmetry let 1QB bucket picks compound ~+19%/day for a week,
    # because the written pick file feeds back as the next run's prior.
    v_1qb_pos[n_pl:] = _band_pick_values(
        v_1qb[n_pl:], prior_1qb[n_pl:], pick_has_real_prior_1qb,
        min_lift, max_lift)
    v_sf_pos[n_pl:] = _band_pick_values(
        v_sf[n_pl:], prior_sf[n_pl:], pick_has_real_prior_sf,
        min_lift, max_lift)

    # Normalize by anchoring the top-N basket MEAN to MAX_VALUE (not a single #1
    # player). The scale factor (MAX_VALUE / basket mean) is smoothed across
    # runs with an EMA (alpha 0.3, value_guardrails.ema_anchor_scale),
    # persisted per (mode, league_size, segment): a single unsmoothed anchor
    # means one player's day-to-day WLS solve (e.g. a fresh hot trade)
    # divides through every other player's calibrated value, including
    # players with zero trade data of their own - the board-wide seesaw the
    # audit found dragging mid-board players when the top basket rose. The
    # historical objection to smoothing the anchor (a stale factor after a
    # board reset over-scales the next clean rebuild) is bounded here by
    # the per-player daily move clamp in _write_calibrated, and a reset of
    # the persisted factor (state value 0) restores raw first-run behavior.
    # Top players float above MAX_VALUE proportionally, bounded by the
    # headroom cap (HEADROOM_CAP_RATIO x the basket mean), same as the raw
    # model's basket-anchored scale.
    def _normalize(vec: np.ndarray, state_key: str,
                   basket_positions: set | None = None) -> np.ndarray:
        player_vec  = vec[:n_pl]
        # 1QB solve anchors to a non-QB basket, like the model board: with
        # QBs inside the basket, the 1QB WLS scale was set by the very QB
        # values it was supposed to discipline, and the two scales disagreed.
        if basket_positions:
            basket_pool = np.array([
                player_vec[i] for i in range(n_pl)
                if str(player_prior[player_ids[i]].get("position") or "").upper()
                in basket_positions
            ]) if n_pl else player_vec
            if len(basket_pool) == 0:
                basket_pool = player_vec
        else:
            basket_pool = player_vec
        sorted_desc = np.sort(basket_pool)[::-1]
        k = min(ANCHOR_BASKET_N, len(sorted_desc))
        if k == 0:
            return np.clip(vec, 0.0, None)
        basket = sorted_desc[:k]
        raw_basket = float(basket.mean()) if basket.mean() > 0 else (float(player_vec.max()) or MAX_VALUE)
        _save_state(state_key, raw_basket)  # keep state current for inspection/tooling
        # EMA on the scale FACTOR (not the basket level): the persisted
        # factor moves 30% toward today's raw factor each run. No persisted
        # factor (first run / reset) = today's raw factor, exactly the
        # pre-EMA behavior.
        raw_scale = MAX_VALUE / raw_basket if raw_basket > 0 else 1.0
        scale_key = f"{state_key}_scale_ema"
        smoothed_scale = ema_anchor_scale(raw_scale, _load_state(scale_key))
        _save_state(scale_key, smoothed_scale)
        out = np.clip(vec * smoothed_scale, 0.0, None)
        # Headroom cap: the basket mean is MAX_VALUE after scaling, so no
        # player may float above HEADROOM_CAP_RATIO x MAX_VALUE (the model
        # board's cap, value_guardrails.HEADROOM_CAP_RATIO). Picks are not
        # capped — only the player segment.
        out[:n_pl] = np.minimum(out[:n_pl], HEADROOM_CAP_RATIO * MAX_VALUE)
        return out

    v_1qb_norm = _normalize(v_1qb_pos, f"wls_basket_{mode}_{league_size}_1qb",
                            basket_positions={"RB", "WR"})
    v_sf_norm  = _normalize(v_sf_pos,  f"wls_basket_{mode}_{league_size}_sf")

    # SF is derived by the SAME guarded WLS solve as 1QB: the joint trade solve
    # produces v_sf, banded to [min_lift, max_lift] × the external SF prior above,
    # then normalized. There is NO per-position override — QBs and non-QBs are
    # treated identically. (The former non-QB "market-faithful ratio" override was
    # removed: it derived a non-QB's SF value from the SF/1QB value of the packages
    # it was traded FOR, which for RBs commonly swapped with QBs picked up the QB
    # premium and floated a lone RB above the field — the Superflex #1-RB spike.)

    # Final SF re-anchor: keep the SF top-5 MEAN pinned to MAX_VALUE so the SF board
    # sits on the same scale as 1QB. This is a single uniform factor across every
    # player and pick, so it preserves board ordering (an elite QB can top the SF
    # board); only the overall level is corrected.
    _sf_players = v_sf_norm[:n_pl]
    if n_pl > 0:
        _sf_sorted = np.sort(_sf_players)[::-1]
        _sf_k = min(ANCHOR_BASKET_N, len(_sf_sorted))
        if _sf_k > 0:
            _sf_basket_mean = float(_sf_sorted[:_sf_k].mean())
            if _sf_basket_mean > 0:
                v_sf_norm = np.clip(v_sf_norm / _sf_basket_mean * MAX_VALUE, 0.0, None)
                # Re-anchor must not undo the headroom cap from _normalize.
                v_sf_norm[:n_pl] = np.minimum(
                    v_sf_norm[:n_pl], HEADROOM_CAP_RATIO * MAX_VALUE)

    # --- Thin-segment guard: the top flip guard ---
    # Ages are each segment's OWN newest native trade age (the newest_*_map
    # built while that segment's matrix streamed). They feed ONLY the flip
    # guard's earned-flip test and the persisted newest_trade_age_days
    # diagnostic - since 2026-12-01 they no longer scale values (the old
    # freshness shrink double-counted age already priced into the decay
    # weights). Rows are written unclamped; the model board's clamp is the
    # single day-over-day bound on the served value.
    ages_1qb: list = []
    ages_sf: list = []
    if n_pl > 0:
        _now_run = datetime.now(tz=timezone.utc)
        ages_1qb = [_newest_age_days(newest_1qb_map, i, _now_run)
                    for i in range(n_pl)]
        ages_sf = [_newest_age_days(newest_sf_map, i, _now_run)
                   for i in range(n_pl)]
        v_1qb_norm[:n_pl] = _apply_flip_guard(
            v_1qb_norm[:n_pl], prior_1qb[:n_pl], backing_1qb_native, ages_1qb)
        v_sf_norm[:n_pl] = _apply_flip_guard(
            v_sf_norm[:n_pl], prior_sf[:n_pl], backing_sf_native, ages_sf)
        # Cross-format guard: with both solves final, stop SF from
        # silently reordering RB/WR/TE against the 1QB board (see
        # _apply_cross_format_flip_guard). Runs before rows are built,
        # so the daily move clamp in the writers still bounds the step.
        _positions = [player_prior[pid].get("position") for pid in player_ids]
        v_sf_norm[:n_pl] = _apply_cross_format_flip_guard(
            v_1qb_norm[:n_pl], v_sf_norm[:n_pl], _positions,
            backing_sf_native, ages_sf)
        # Non-QB SF floor on the calibrated track (the board layer has
        # always had one; this track did not): no non-QB's calibrated SF
        # value ships below SF_NONQB_FLOOR_RATIO x his calibrated 1QB
        # value. Runs after both guards, before rows are built.
        v_sf_norm[:n_pl] = _apply_sf_nonqb_floor(
            v_1qb_norm[:n_pl], v_sf_norm[:n_pl], _positions)

    # --- Player output ---
    out_rows = []
    for i, pid in enumerate(player_ids):
        cal_1qb = float(v_1qb_norm[i])
        cal_sf  = float(v_sf_norm[i])
        prior_v = player_prior[pid]["value_1qb"]
        weight  = round(abs(cal_1qb - prior_v) / max(prior_v, 1.0), 4) if prior_v else 0.0
        if mode == "redraft":
            out_rows.append({
                "player_id":        pid,
                "redraft_value_1qb": round(cal_1qb, 2),
                "redraft_value_sf":  round(cal_sf,  2),
            })
        else:
            out_rows.append({
                "player_id":             pid,
                "calibrated_value_1qb":  round(cal_1qb, 2),
                "calibrated_value_sf":   round(cal_sf,  2),
                "calibration_weight":    min(weight, 1.0),
                "calibration_source":    "trade_wls",
                "calibration_backing":    round(float(backing_1qb[i]), 4) if i < len(backing_1qb) else 0.0,
                "calibration_backing_sf": round(float(sf_backing[i]), 4) if i < len(sf_backing) else 0.0,
                "calibration_backing_native":    round(float(backing_1qb_native[i]), 4) if i < len(backing_1qb_native) else 0.0,
                "calibration_backing_native_sf": round(float(backing_sf_native[i]), 4) if i < len(backing_sf_native) else 0.0,
                # Diagnostic for the history snapshot: age of this player's
                # newest native 1QB-segment trade (None = no dated trade).
                "newest_trade_age_days":  (round(float(ages_1qb[i]), 1)
                                           if i < len(ages_1qb) and ages_1qb[i] is not None
                                           else None),
            })

    val_key = "redraft_value_1qb" if mode == "redraft" else "calibrated_value_1qb"
    top10 = sorted(out_rows, key=lambda r: r[val_key], reverse=True)[:10]
    logger.info("[trade_value_model] Top 10 %s player values (1QB):", mode)
    for r in top10:
        logger.info("  pid=%-10s  val=%.2f  prior=%.2f",
                    r["player_id"], r[val_key],
                    player_prior[r["player_id"]]["value_1qb"])

    # Preview mode: return the computed board without touching the DB, plus the
    # per-player external priors + position so a caller can render a comparison.
    if dry_run:
        priors = {pid: {"value_1qb": player_prior[pid].get("value_1qb"),
                        "value_sf":  player_prior[pid].get("value_sf"),
                        "position":  player_prior[pid].get("position")}
                  for pid in player_ids}
        return {"written": 0, "dry_run": True, **summary, "players": n_pl,
                "season": season, "mode": mode, "league_size": league_size,
                "min_lift": min_lift, "max_lift": max_lift,
                "rows": out_rows, "priors": priors}

    if mode == "redraft":
        threshold = (MIN_REDRAFT_NATIVE_TRADES if min_native_trades is None
                     else max(0, int(min_native_trades)))
        qualify_1qb = ("1qb" in write_formats and source_1qb == "native_1qb"
                       and M_1qb >= threshold)
        qualify_sf = ("sf" in write_formats and source_sf == "native_sf"
                      and M_sf >= threshold)
        n = _write_redraft_values(
            out_rows, league_size, write_1qb=qualify_1qb, write_sf=qualify_sf,
        )
        logger.info("[trade_value_model] Done - %d redraft player values updated (%d-team).", n, league_size)
        return {"written": n, **summary, "players": n_pl, "season": season,
                "mode": mode, "league_size": league_size,
                "minimum_native_trades": threshold,
                "written_1qb": qualify_1qb, "written_sf": qualify_sf,
                "status_1qb": ("not_requested" if "1qb" not in write_formats else
                                "written" if qualify_1qb else "insufficient_trade_data"),
                "status_sf": ("not_requested" if "sf" not in write_formats else
                               "written" if qualify_sf else "insufficient_trade_data")}

    # --- Pick output (dynasty 10-team only - picks are size-invariant) ---
    n = _write_calibrated(out_rows, league_size)

    if league_size == 10:
        pick_vals_1qb: dict[str, float] = {}
        pick_vals_sf:  dict[str, float] = {}
        for i, key in enumerate(pick_keys):
            lookup = key[len("pick_"):]
            pick_vals_1qb[lookup] = round(float(v_1qb_norm[n_pl + i]), 2)
            pick_vals_sf[lookup]  = round(float(v_sf_norm[n_pl + i]),  2)

        logger.info("[trade_value_model] Sample WLS pick values (1QB):")
        for k in sorted(pick_vals_1qb)[:8]:
            logger.info("  %-25s  %.2f  (prior: %.2f)", k,
                        pick_vals_1qb[k], ext_pick_values.get(k, 0))

        # The write layer re-bands every real-prior pick to its external
        # prior (see _write_pick_values): pass the same prior resolution
        # the solve banded against, keyed by the file's lookup format.
        write_priors = {}
        for key in pick_keys:
            p1 = _pick_prior_lookup(key, "1qb")
            psf = _pick_prior_lookup(key, "sf")
            if p1 is not None or psf is not None:
                write_priors[key[len("pick_"):]] = {"1qb": p1, "sf": psf}
        _write_pick_values(pick_vals_1qb, pick_vals_sf,
                           pick_priors=write_priors)
        logger.info("[trade_value_model] Done - %d players + %d pick buckets updated.", n, len(pick_keys))
        return {
            "written":      n,
            **summary,
            "players":      n_pl,
            "pick_buckets": len(pick_keys),
            "season":       season,
            "mode":         mode,
            "league_size":  league_size,
        }

    logger.info("[trade_value_model] Done - %d dynasty player values updated (%d-team).", n, league_size)
    return {"written": n, **summary, "players": n_pl, "season": season,
            "mode": mode, "league_size": league_size}


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    lam  = float(sys.argv[1]) if len(sys.argv) > 1 else LAMBDA_REG
    lt   = int(sys.argv[2])   if len(sys.argv) > 2 else 2
    sz   = int(sys.argv[3])   if len(sys.argv) > 3 else 10
    print(run_trade_value_model(lambda_reg=lam, league_type=lt, league_size=sz))
