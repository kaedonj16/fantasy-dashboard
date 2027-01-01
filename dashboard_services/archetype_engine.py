"""
Archetype-based trade suggestion engine.

Computes Contending / Rebuilding / Consolidate / Distribute suggestions
based on roster composition, value trends, and win probability modeling.

No imports from app.py - safe for use from any blueprint or endpoint.
"""
from __future__ import annotations

import copy
import logging
import math
import threading
import time as _time
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

from dashboard_services.ai.context_builders import ctx_scoring_type
from utils.core import ordinal as _ordinal
from utils.lineup_slots import (
    RESTRICTED_FLEX_SLOTS,
    SLOT_ELIGIBILITY,
    canonicalize_slot,
    canonicalize_slots,
    count_lineup_slots,
    slot_eligible_positions,
)
from utils.roster_strength import (
    STARTER_THRESHOLD,
    derive_league_thresholds,
    weighted_pos_strength,
)
from utils.tier_stack import asset_tier
from utils.tier_thresholds import FALLBACK_THRESHOLDS, compute_tier_thresholds

log = logging.getLogger(__name__)

# ── Sim-state cache (keyed by platform:league_id:season, 5-min TTL) ──────────
_SIM_CACHE: Dict[str, Any] = {}
_SIM_CACHE_TTL = 300  # seconds
# Keys are platform:league_id:season -- finite per league but unbounded
# across every league a visitor opens, and each value holds a full sim
# state (the largest values in this module), only TTL-checked when its
# exact key is re-requested. 32 bounds the worst case well past the
# handful of leagues a worker actively serves.
_SIM_CACHE_MAX = 32
# Per-league lock so two concurrent cold requests (e.g. clicking between strategy
# chips) don't each run the base simulation - the second waits and reuses it.
_SIM_LOCKS: Dict[str, threading.Lock] = {}
_SIM_LOCKS_GUARD = threading.Lock()


def _prune_sim_cache() -> None:
    """Evict oldest-by-ts entries until _SIM_CACHE is within _SIM_CACHE_MAX.

    Same eviction shape as the _TARGET_SIM_CACHE cap below.
    """
    while len(_SIM_CACHE) > _SIM_CACHE_MAX:
        oldest = min(_SIM_CACHE, key=lambda k: _SIM_CACHE[k].get("ts", 0))
        _SIM_CACHE.pop(oldest, None)

# ── Full-result cache ────────────────────────────────────────────────────────
# The whole pipeline (base sim + per-target/per-package Monte Carlo swaps) is
# expensive, and the UI re-requests the same inputs constantly: switching
# archetype chips and back, re-selecting a strategy, reopening the tab. Cache the
# finished result per exact input so those are instant. TTL sits under the sim
# cache's so a result never outlives the sim state it was built from.
_RESULT_CACHE: Dict[tuple, Any] = {}
_RESULT_CACHE_TTL = 300  # seconds (matches the sim-state cache window)
_RESULT_CACHE_MAX = 256

# Analytical slate cache: the phase=slate request stores its candidate rows
# here keyed by the same _key. Phase=sim requests reuse the slate instead of
# re-running the entire analytical candidate-selection pipeline.
_SLATE_CACHE: Dict[tuple, Any] = {}
_SLATE_CACHE_MAX = 256

# Suggestion ranking uses the same 2k count as the trade-calculator Playoff
# Impact card. Antithetic variates + frozen-opponent common random numbers
# keep deltas tight; bumping this to 10k made every strategy chip wait on
# dozens of full-league replays.
_SUGGESTION_N_SIMS = 2000


def _sim_lock_for(cache_key: str) -> threading.Lock:
    with _SIM_LOCKS_GUARD:
        lk = _SIM_LOCKS.get(cache_key)
        if lk is None:
            lk = _SIM_LOCKS[cache_key] = threading.Lock()
        return lk


def _tradable_picks_by_roster(
    ctx: Optional[Dict[str, Any]],
    platform: str = "",
) -> Dict[str, List[Dict]]:
    """Draft picks are dynasty-only. ESPN and Sleeper type 0/1 cannot trade them."""
    ctx = ctx or {}
    score_ctx = ctx if ctx.get("platform") else {**ctx, "platform": platform}
    if ctx_scoring_type(score_ctx) == "redraft":
        return {}
    return ctx.get("picks_by_roster") or {}


def _roster_fingerprint(ctx: Optional[Dict[str, Any]]) -> str:
    """Cheap signature so a completed trade cannot reuse a 120s suggestion cache."""
    if not ctx:
        return ""
    try:
        parts = []
        for r in ctx.get("rosters") or []:
            pids = tuple(sorted(str(p) for p in (r.get("players") or []) if p))
            parts.append((str(r.get("roster_id")), pids))
        return str(hash(tuple(sorted(parts))))
    except Exception:
        return ""


def invalidate_league_caches(platform: str, league_id: str, season) -> None:
    """Drop the memoized sim state and finished results for one league so the
    next request rebuilds from source. Called when a league is force-refreshed
    (e.g. after a roster move) - otherwise the suggestions could stay stale for
    the length of the cache TTLs."""
    _SIM_CACHE.pop(f"{platform}:{league_id}:{season}", None)
    try:
        _season = int(season)
    except (TypeError, ValueError):
        _season = season
    stale = [k for k in _RESULT_CACHE
             if len(k) >= 3 and k[0] == platform and k[1] == str(league_id) and k[2] == _season]
    for k in stale:
        _RESULT_CACHE.pop(k, None)
    stale_slate = [k for k in _SLATE_CACHE
                   if len(k) >= 3 and k[0] == platform and k[1] == str(league_id) and k[2] == _season]
    for k in stale_slate:
        _SLATE_CACHE.pop(k, None)

# ── Constants ────────────────────────────────────────────────────────────────

PEAK_AGE: Dict[str, int] = {"QB": 29, "RB": 26, "WR": 27, "TE": 27}
SKILL_POS = {"QB", "RB", "WR", "TE"}
FLEX_POS  = {"RB", "WR", "TE"}

# Required starters per format (FLEX filled after dedicated slots)
SLOTS_1QB: Dict[str, int] = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 2}
SLOTS_SF:  Dict[str, int] = {"QB": 2, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}

# Position weight for target scoring (higher = better consolidation target)
SCARCITY_1QB = {"QB": 0.80, "RB": 1.00, "WR": 1.00, "TE": 0.85}
SCARCITY_SF  = {"QB": 1.00, "RB": 1.00, "WR": 1.00, "TE": 0.85}

# Consolidate is trading *up* comparable assets, not dumping scrubs: the
# headliner of a send package must sit within this many tiers of the target.
# Two mid-first WRs (T3) for a stud RB (T1) is a real consolidation; a wall of
# T5 depth for that same stud is not, no matter how the raw values add up.
_CONSOLIDATE_MAX_TIER_DROP = 2

# ── Tunable suggestion parameters (kept together so the knobs are visible) ─────
_DISTRIBUTE_STUD_FLOOR = 600         # min value for a player to be worth distributing
_DISTRIBUTE_BAND = (0.96, 1.18)      # return-package value as a fraction of the stud
_CONSOLIDATE_TARGET_FLOOR = 350      # min value to be a worthwhile consolidation target
# Ranking multiplier applied per archetype-pattern miss (roster shape, value
# floor, affordability). Off-pattern targets are demoted rather than dropped so
# every rival player stays reachable - a manager can always see what it would
# take to get a given player - while natural fits still lead the slate.
_STRETCH_PENALTY = 0.45
# Extra tier drop allowed when building a package for a stretch target. The
# value band and piece floors still apply, so the offer stays fair value - this
# only lets a roster without a tier-comparable headliner reach the player with
# more, lesser pieces instead of getting no suggestion at all.
_STRETCH_TIER_SLACK = 2
# Consolidation spends surplus depth to buy ONE better player, so the acquired
# player must clearly out-value the best piece you send (else you're just
# swapping your best player for a marginally better one - the opposite of
# consolidating). The target must beat the send headliner by at least this much.
_CONSOLIDATE_MIN_UPGRADE = 1.18
# Every piece in a consolidation package must be a real asset, not a rock: no one
# sells a stud for a pile of junk. Each non-pick piece has to clear this fraction
# of the target's value. Kept low so a legitimate throw-in alongside a
# tier-comparable headliner still qualifies, while genuine junk is filtered.
_CONSOLIDATE_PIECE_FRACTION = 0.10
# A "lone stud" is the viewer's single best asset when it stands clearly clear of
# the rest (>= this multiple of their next-best). Consolidation must not spend it:
# a one-stud team consolidates the depth AROUND the stud, it doesn't ship the
# stud. Teams with several comparable studs have no lone stud and keep the option
# to bundle two of them into an elite.
_CONSOLIDATE_LONE_STUD_GAP = 1.5

# Roster-aware consolidation tiers live in utils.player_tiers as the single
# source of truth, so the archetype engine and the proactive Suggestions tab
# apply the same elite/starter/flex rules. Aliased to the private names used
# throughout this module (and by tests/test_consolidate_tiers.py).
from utils.player_tiers import (  # noqa: E402
    consolidate_target_allowed as _consolidate_target_allowed,
    pos_category as _pos_category,
    positional_ranks as _positional_ranks,
)


COMPLEMENT = {
    "contending":  "rebuilding",
    "rebuilding":  "contending",
    "consolidate": "distribute_candidate",
    "distribute":  "distribute_candidate",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _asset_values(row: Any, *, is_sf: bool, is_redraft: bool) -> Tuple[float, float]:
    """Return ``(match_value, redraft_value)`` for suggestion math.

    Dynasty leagues match on long-term ``value`` / ``sf_value``. Redraft leagues
    must match on ``redraft_value_*`` -- otherwise a high-dynasty rookie (Makai
    Lemon) looks like a fair 1-for-1 for a win-now veteran (Javonte Williams)
    even though the trade calculator, using redraft columns, shows a 400+ gap.
    """
    val_key = "sf_value" if is_sf else "value"
    rdft_key = "redraft_value_sf" if is_sf else "redraft_value_1qb"
    dyn = _f((row or {}).get(val_key) or (row or {}).get("value"))
    rdft = _f((row or {}).get(rdft_key) or (row or {}).get("redraft_value"))
    return (rdft if is_redraft else dyn), rdft


def _seed(standings_map: Dict, roster_id: Any, fallback: int = 99) -> int:
    """Look up standings seed tolerating int/str key mismatch."""
    rid_int = int(roster_id) if str(roster_id).isdigit() else None
    rid_str = str(roster_id)
    return (
        standings_map.get(rid_int)
        or standings_map.get(rid_str)
        or fallback
    )


def _roster_name(roster_map: Dict, roster_id: Any) -> str:
    rid_int = int(roster_id) if str(roster_id).isdigit() else None
    rid_str = str(roster_id)
    return (
        roster_map.get(rid_int)
        or roster_map.get(rid_str)
        or f"Team {roster_id}"
    )


# ── Lineup optimizer ─────────────────────────────────────────────────────────

def _optimal_lineup_value(
    player_ids: List[str],
    values_by_id: Dict[str, Any],
    league_type: str = "1qb",
    use_redraft: bool = False,
) -> float:
    """
    Greedy lineup optimizer. Fill dedicated slots first (QB/RB/WR/TE),
    then fill FLEX with best remaining eligible players.

    use_redraft=True → score by redraft_value (current-season production),
    falling back to dynasty value if redraft is unavailable. Use this for
    win-probability calculations. Trade-window matching uses ``value``, which
    is already rewritten to redraft columns in redraft leagues.
    """
    slots = SLOTS_SF if league_type == "sf" else SLOTS_1QB

    by_pos: Dict[str, List[float]] = {}
    for pid in player_ids:
        info = values_by_id.get(pid)
        if not info:
            continue
        pos = str(info.get("position") or "").upper()
        if use_redraft:
            val = _f(info.get("redraft_value")) or _f(info.get("value"))
        else:
            val = _f(info.get("value"))
        if pos in SKILL_POS and val > 0:
            by_pos.setdefault(pos, []).append(val)

    for pos in by_pos:
        by_pos[pos].sort(reverse=True)

    total = 0.0
    used: Dict[str, int] = {}

    for pos, count in slots.items():
        if pos == "FLEX":
            continue
        vals = by_pos.get(pos, [])
        n = min(count, len(vals))
        total += sum(vals[:n])
        used[pos] = n

    # Collect remaining values eligible for FLEX
    flex_pool: List[float] = []
    for pos in (SKILL_POS if league_type == "sf" else FLEX_POS):
        already = used.get(pos, 0)
        flex_pool.extend(by_pos.get(pos, [])[already:])

    flex_pool.sort(reverse=True)
    flex_count = slots.get("FLEX", 0)
    total += sum(flex_pool[:flex_count])
    return total


_ROOKIE_PPG: Dict[str, float] = {"QB": 14.0, "RB": 7.5, "WR": 6.5, "TE": 4.5}
_ROOKIE_PPG_DEFAULT = 6.0
_FLEX_ELIGIBLE = {"RB", "WR", "TE"}
_BENCH_SLOTS   = {"BN", "IR", "TAXI"}


def _ppg_lineup(
    pids: List[str],
    ppg_map: Dict[str, Any],
    pos_map: Dict[str, str],
    roster_positions: List[str],
) -> float:
    """
    Compute projected weekly lineup score using actual PPG data - the same
    logic used by simulate_playoff_odds._position_aware_lineup.

    Falls back to _optimal_lineup_value (dynasty value) when ppg_map is empty.
    """
    if not ppg_map:
        return 0.0

    fixed_slots: Dict[str, int] = {}
    flex_slots = sflex_slots = 0
    restricted = {name: 0 for name in RESTRICTED_FLEX_SLOTS}
    for slot in roster_positions:
        s = canonicalize_slot(slot)
        if s in _BENCH_SLOTS:
            continue
        if s == "SUPER_FLEX":
            sflex_slots += 1
        elif s == "FLEX":
            flex_slots += 1
        elif s in restricted:
            restricted[s] += 1
        elif s in SKILL_POS:
            fixed_slots[s] = fixed_slots.get(s, 0) + 1

    # Position-average fallback (mirrors simulate_playoff_odds._position_aware_lineup)
    _pos_totals: Dict[str, List] = {}
    for _info in ppg_map.values():
        _p, _g = str(_info.get("pos") or "").upper(), float(_info.get("ppg") or 0)
        if _p and _g > 0:
            _pos_totals.setdefault(_p, [0.0, 0])
            _pos_totals[_p][0] += _g
            _pos_totals[_p][1] += 1
    pos_fallback = {p: v[0] / v[1] for p, v in _pos_totals.items() if v[1] > 0}

    by_pos: Dict[str, List[float]] = {}
    for pid in pids:
        info = ppg_map.get(str(pid))
        if info:
            pos = str(info.get("pos") or "").upper()
            ppg = float(info.get("ppg") or 0) or pos_fallback.get(pos) or _ROOKIE_PPG.get(pos, _ROOKIE_PPG_DEFAULT)
        else:
            pos = pos_map.get(str(pid), "")
            ppg = pos_fallback.get(pos) or _ROOKIE_PPG.get(pos, _ROOKIE_PPG_DEFAULT)
        if pos in SKILL_POS:
            by_pos.setdefault(pos, []).append(ppg)

    for pos in by_pos:
        by_pos[pos].sort(reverse=True)

    used: Dict[str, int] = {}
    total = 0.0

    for slot_pos, count in fixed_slots.items():
        pool = by_pos.get(slot_pos, [])
        for _ in range(count):
            i = used.get(slot_pos, 0)
            total += pool[i] if i < len(pool) else 0.0
            used[slot_pos] = i + 1

    leftover = sorted(
        [(pos, ppg) for pos in _FLEX_ELIGIBLE for ppg in by_pos.get(pos, [])[used.get(pos, 0):]],
        key=lambda x: x[1], reverse=True,
    )
    for name in RESTRICTED_FLEX_SLOTS:
        n = restricted.get(name, 0)
        eligible = slot_eligible_positions(name)
        taken, rest = [], []
        for pos, ppg in leftover:
            if len(taken) < n and pos in eligible:
                taken.append((pos, ppg))
            else:
                rest.append((pos, ppg))
        leftover = rest
        total += sum(ppg for _, ppg in taken)
    flex_taken, leftover = leftover[:flex_slots], leftover[flex_slots:]
    total += sum(ppg for _, ppg in flex_taken)

    sflex_pool = sorted(
        [("QB", ppg) for ppg in by_pos.get("QB", [])[used.get("QB", 0):]] + leftover,
        key=lambda x: x[1], reverse=True,
    )
    for i in range(sflex_slots):
        if i < len(sflex_pool):
            total += sflex_pool[i][1]

    return total


# ── Win-probability model ─────────────────────────────────────────────────────

def _win_prob(team_val: float, league_avg: float) -> float:
    """Logistic win probability from relative lineup value.

    k=2 keeps most realistic dynasty rosters in the 0.25–0.75 range so
    that small lineup changes still produce meaningful playoff-odds deltas.
    (k=4 saturated too quickly - a roster 20 % above average hit ~70 % WP,
    pushing playoff-odds deltas to near zero for any further acquisition.)
    """
    ratio = team_val / max(1.0, league_avg)
    return 1.0 / (1.0 + math.exp(-2.0 * (ratio - 1.0)))


def _viewer_remaining_week_avg(sim_state: Dict[str, Any], vid: int) -> Optional[float]:
    """Viewer's current remaining-week PPG, in the same units as ``simulate_with_swap``.

    ``simulate_with_swap`` returns the mean of the post-trade week profiles.
    Impact ``wk`` must subtract the *same* remaining-week mean from before the
    trade. Using ``_ppg_lineup`` (season-map optimal lineup) as the before-side
    mixed scales: remaining-week PPG is typically a few points below the season
    lineup, so every acquisition showed a ~4–5 point weekly-win *loss* even
    when the Monte Carlo playoff-odds (apples-to-apples) went up.

    Mirrors ``simulate_playoff_odds._viewer_week_mean`` (average of per-week
    means, rounded to 1 decimal) so the before and after stay in lockstep
    without importing the simulator at module load.
    """
    means: List[float] = []
    for wp in (sim_state.get("week_profiles") or {}).values():
        if not isinstance(wp, dict) or vid not in wp:
            continue
        try:
            means.append(float(wp[vid]["mean"]))
        except (TypeError, ValueError, KeyError):
            continue
    if means:
        return round(sum(means) / len(means), 1)
    for t in sim_state.get("teams") or []:
        try:
            if int(t.get("roster_id")) == int(vid):
                val = float(t.get("avg") or 0)
                return val if val else None
        except (TypeError, ValueError):
            continue
    return None


def _wp_delta(
    viewer_val: float,
    target_val: float,
    replace_val: float,
    league_avg: float,
) -> float:
    new_val = viewer_val - replace_val + target_val
    return _win_prob(new_val, league_avg) - _win_prob(viewer_val, league_avg)


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation, ~1e-9)."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    # Coefficients for the rational approximations.
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)

    def _poly(coefs, x):
        acc = 0.0
        for cf in coefs:
            acc = acc * x + cf
        return acc

    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return _poly(c, q) / (_poly(d, q) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(_poly(c, q) / (_poly(d, q) * q + 1.0))
    q = p - 0.5
    r = q * q
    return _poly(a, r) * q / (_poly(b, r) * r + 1.0)


def _playoff_odds(
    weekly_wp: float,
    num_weeks: int = 14,
    num_teams: int = 10,
    playoff_spots: int = 4,
) -> float:
    """Approximate seasonal playoff probability from weekly win rate.

    Normal approximation of the binomial win-count distribution. The bubble
    is the expected playoff-spots-th-highest win total in a *uniform* league
    (every team a true 0.500 team — the league mean is exactly 0.500 since
    each game produces one win and one loss), via Blom's approximation of
    normal order statistics. E.g. 10 teams / 4 spots / 14 weeks gives a
    bubble of ~7.7 wins, so an exactly-average team gets ~35% (true uniform
    answer: 40%); the old heuristic cutoff of 8.4 gave a pessimistic ~23%.

    This is a rough fallback: it ignores team-strength spread, schedule
    imbalance, and points-for tiebreakers. Callers prefer the real Monte
    Carlo (``simulate_playoff_odds``) whenever sim state is available; this
    is used only for trade-suggestion deltas, where the *difference* between
    two calls matters more than the absolute level.
    """
    n = max(int(num_teams or 10), 2)
    k = int(playoff_spots or 0)
    if k >= n:
        return 1.0
    if k <= 0:
        return 0.0
    p = min(max(float(weekly_wp or 0.0), 0.0), 1.0)
    w = max(int(num_weeks or 14), 1)
    # Bubble = (n-k+1)-th smallest of n ~ N(0.5*w, w/4) win totals.
    blom_p = ((n - k + 1) - 0.375) / (n + 0.25)
    bubble = 0.5 * w + _norm_ppf(blom_p) * math.sqrt(w * 0.25)
    exp_wins = p * w
    std_wins = math.sqrt(max(w * p * (1.0 - p), 0.01))
    z = (exp_wins - bubble) / std_wins
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2)))


def _estimate_acceptance(send_val: float, receive_val: float, is_preferred: bool,
                         fit: int = 0) -> int:
    """Estimate acceptance likelihood (5–90) from the partner team's perspective.

    Partner receives send_val (viewer's assets) and gives up receive_val (their
    player). A higher send/receive ratio means the partner is getting the better
    end. Both values should already be depth-adjusted (effective) so the ratio
    reflects the balance the trade card shows.

    The curve is continuous (a logistic centered at parity) rather than four
    hard buckets, so near-identical deals no longer collapse to the same flat
    number: ratio 1.00 → ~50, 1.10 → ~67, 0.90 → ~33, 1.20 → ~80.

    ``fit`` nudges the estimate for non-value factors the ratio can't see -
    chiefly whether the package addresses a position the partner is thin at
    (positive) or piles onto one they are already deep at (negative).
    """
    ratio = send_val / max(receive_val, 1.0)
    base = 100.0 / (1.0 + math.exp(-7.0 * (ratio - 1.0)))
    score = base + (8 if is_preferred else 0) + fit
    return int(min(90, max(5, round(score))))


def _acceptance_fit(pkg: List[Dict], need: Optional[set], stacked: Optional[set]) -> int:
    """Acceptance nudge for how well a send package fits the partner's roster:
    positive when it sends a position they're thin at, negative when it piles
    onto one they're already deep at. Clamped so it tilts, never dominates, the
    value-based estimate."""
    if not pkg or not (need or stacked):
        return 0
    bonus = 0
    for a in pkg:
        if a.get("is_pick") or a.get("position") == "PICK":
            continue
        pos = a.get("position")
        if need and pos in need:
            bonus += 6
        elif stacked and pos in stacked:
            bonus -= 8
    return max(-12, min(12, bonus))


def _partner_lineup_drop_cap(
    pkg: List[Dict], target_pids: List[Any], target_max_val: float,
    partner_pids: List[str], values_by_id: Dict[str, Any],
    league_type: str, partner_arch: str = "", season: int = 0,
    eff_ratio: Optional[float] = None,
) -> Optional[int]:
    """Cap on acceptance when a deal guts the partner's starting lineup.

    The value-ratio logistic alone calls any package that sums to the target
    "fair" - including two bench pieces for a producing starter. A manager
    whose starting lineup gets materially worse does not accept that at par,
    so when the partner's optimal lineup (same value-based optimizer the
    viewer-side math uses) drops by 3%+ of its total, acceptance is capped:
    a real hit reads as a long shot no matter how the raw values sum.

    ``target_pids`` is every player the partner surrenders (one in the
    suggestions shape, N in an arbitrary calculator trade) and
    ``target_max_val`` the value of the best piece surrendered, both on
    the same value basis as ``values_by_id``: the headliner exemption
    compares the best incoming piece against the best surrendered piece,
    not against the surrendered sum, so a multi-piece return cannot
    exempt itself merely by adding up.

    Exempt, because the lineup hit is compensated or is the point:
    - rebuilding partners (selling production for future value is the deal),
    - packages carrying a 1st-rounder within two drafts (liquid, near-term
      capital a manager can actually spend),
    - packages returning a near-equal headliner (>= 80% of the target),
    - a genuine overpay: at >= 1.15x effective value the value makes the
      partner whole (a championship-push overpay is logical for both
      sides); at >= 1.10x the cap softens one tier instead of reading as a
      hard long shot.
    """
    if not pkg or not partner_pids or target_max_val <= 0:
        return None
    if str(partner_arch or "").strip().lower() == "rebuilding":
        return None
    for a in pkg:
        if a.get("is_pick") or a.get("position") == "PICK":
            try:
                yr = int(a.get("pick_season") or 0)
                rnd = int(a.get("pick_round") or 0)
            except (TypeError, ValueError):
                continue
            if rnd == 1 and season and 1 <= yr - season <= 2:
                return None
        elif _f(a.get("value")) >= 0.80 * target_max_val:
            return None
    before = _optimal_lineup_value(partner_pids, values_by_id, league_type)
    if before <= 0:
        return None
    incoming = [str(a.get("player_id")) for a in pkg
                if not (a.get("is_pick") or a.get("position") == "PICK")
                and a.get("player_id")]
    target_set = {str(t) for t in (target_pids or [])}
    after_pids = [p for p in partner_pids if str(p) not in target_set] + incoming
    after = _optimal_lineup_value(after_pids, values_by_id, league_type)
    drop = (before - after) / before
    if drop >= 0.06:
        cap = 20
    elif drop >= 0.03:
        cap = 35
    else:
        return None
    if eff_ratio is not None:
        if eff_ratio >= 1.15:
            return None
        if eff_ratio >= 1.10:
            return 35 if cap == 20 else 50
    return cap


def _partner_acceptance_cap(
    pkg: List[Dict], target_pid: Any, target_val: float,
    partner_pids: List[str], values_by_id: Dict[str, Any],
    league_type: str, partner_arch: str = "", season: int = 0,
    eff_ratio: Optional[float] = None,
) -> Optional[int]:
    """Single-target form of _partner_lineup_drop_cap (the suggestions
    shape: the partner surrenders exactly one player). Kept as the
    original signature so existing call sites and tests are untouched;
    the trade calculator uses the generalised form directly."""
    return _partner_lineup_drop_cap(
        pkg, [target_pid], target_val, partner_pids, values_by_id,
        league_type, partner_arch=partner_arch, season=season,
        eff_ratio=eff_ratio,
    )


def _fit_note(pkg: List[Dict], need: Optional[set], target_pos: str,
              partner_counts: Optional[Dict[str, int]]) -> str:
    """Short, human explanation of why a package suits the partner's roster:
    which of their needs the send fills, and whether the target comes from a
    position they're deep at. Empty when there's nothing worth saying."""
    notes: List[str] = []
    send_pos = {a.get("position") for a in (pkg or [])
                if not a.get("is_pick") and a.get("position") != "PICK"}
    matched = [p for p in ("QB", "RB", "WR", "TE")
               if need and p in need and p in send_pos]
    if matched:
        notes.append("fills their " + "/".join(matched) + " need")
    if partner_counts and target_pos and partner_counts.get(target_pos, 0) >= 4:
        notes.append(f"from their {target_pos} surplus")
    text = ", ".join(notes[:2])
    return (text[:1].upper() + text[1:]) if text else ""


def _availability(depth_rank: int, pos_count: int) -> float:
    """How likely a rival is to part with a player, as a ranking multiplier.

    Teams keep their best at a position and move the depth behind it, so a
    surplus frees up a rival's RB3/RB4 - not their RB1. Key off the player's
    depth rank on their OWN roster (1 = their best at that position), so a stud
    stays a keeper even on a stacked team.
    """
    if depth_rank <= 1:
        return 0.75          # their best at the spot - a keeper regardless of depth
    if pos_count >= 4:
        return 1.25          # buried depth on a stacked roster - very movable
    if pos_count >= 3:
        return 1.10
    if pos_count <= 1:
        return 0.85          # their only body there
    return 1.0


def _suggestion_rank(r: Dict[str, Any]) -> float:
    """Composite ordering key for a finished suggestion: weight roster impact
    (net playoff-odds delta) most, then how likely the partner is to accept, so
    the list leads with deals that are both worthwhile and realistic. A small
    "heating up" term nudges suggestions involving players who are trending
    in real trades this week. Negative impact is preserved (not floored) so
    ceiling-trimming deals sink."""
    impact = min(1.0, (r.get("net_playoff_odds_delta") or 0.0) / 0.15)
    accept = (r.get("acceptance_pct") or 0) / 100.0
    heat = min(1.0, (r.get("trade_heat") or 0) / 10.0)
    return 0.55 * impact + 0.35 * accept + 0.10 * heat


# ── Trade-intel "heating up" signal ───────────────────────────────────────────
# Real-trade volume from the trade-intel crawler (trade_intel_player_stats).
# Attached to suggestion rows before ranking so _suggestion_rank can nudge
# deals involving players everyone is actually trading this week.
_trade_heat_cache: Dict[int, Dict[str, int]] = {}


def _get_trade_heat(player_ids: List[str], season: int) -> Dict[str, int]:
    """trade_count_7d by player_id for one season. Fail-open: {} on any error."""
    if not player_ids or not season:
        return {}
    season = int(season)
    if season in _trade_heat_cache:
        cached = _trade_heat_cache[season]
        return {pid: cached.get(str(pid), 0) for pid in player_ids}
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT player_id, COALESCE(trade_count_7d, 0)
                    FROM trade_intel_player_stats
                    WHERE season = %s AND player_id = ANY(%s)
                    """,
                    (season, [str(p) for p in player_ids]),
                )
                rows = cur.fetchall()
        heat = {str(r[0]): int(r[1] or 0) for r in (rows or [])}
        _trade_heat_cache[season] = heat
        return {pid: heat.get(str(pid), 0) for pid in player_ids}
    except Exception as exc:
        log.warning("[archetype] trade heat lookup failed: %s", exc)
        return {}


def _attach_trade_heat(results: List[Dict[str, Any]], season: int) -> None:
    """Set r["trade_heat"] = max 7d real-trade count across the players in a
    suggestion (target + send + receive). Mutates rows in place."""
    if not results or not season:
        return
    pids: List[str] = []
    for r in results:
        for key in ("player_id",):
            pid = r.get(key)
            if pid and str(pid) not in pids:
                pids.append(str(pid))
        for pkg_key in ("suggested_send", "suggested_receive"):
            for p in (r.get(pkg_key) or []):
                pid = (p or {}).get("player_id")
                if pid and str(pid) not in pids:
                    pids.append(str(pid))
    heat = _get_trade_heat(pids, season)
    for r in results:
        best = heat.get(str(r.get("player_id")), 0)
        for pkg_key in ("suggested_send", "suggested_receive"):
            for p in (r.get(pkg_key) or []):
                best = max(best, heat.get(str((p or {}).get("player_id")), 0))
        r["trade_heat"] = best


# ── Viewer positional need (Teams-page ranks → a mild hole nudge) ─────────────
# Contending follows the *rise*: a WR-factory can still get its best weekly
# win% from another stud WR/RB who starts in FLEX. Scarcity used to bury QB/TE
# even when replacing a 14-point QB room would move the needle; the opposite
# overcorrection (reserved hole slots + a 0.80 strength penalty) buried those
# high-rise adds. Need is now a small bottom-half boost only -- never a penalty
# on a strength, never a reserved seat that jumps a low-rise TE over Chase Brown.

_NEED_POS_ORDER = ("QB", "RB", "WR", "TE")
_NEED_MULT_WORST = 1.12           # last-place tiebreaker; top half stays 1.0
_MAX_TARGETS = 8
_MAX_PER_POS = 3


def _default_slot_counts(league_type: str) -> Dict[str, int]:
    if (league_type or "").lower() == "sf":
        return {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "SUPER_FLEX": 1}
    return {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 2}


def _slot_counts_for(roster_positions: List[str], league_type: str) -> Dict[str, int]:
    counts = count_lineup_slots(roster_positions or [])
    if not any(counts.get(p) for p in ("QB", "RB", "WR", "TE", "FLEX", "SUPER_FLEX")):
        return _default_slot_counts(league_type)
    return counts


def _viewer_pos_league_ranks(
    rosters: List[Dict[str, Any]],
    values_by_id: Dict[str, Any],
    viewer_roster_id: str,
    roster_positions: List[str],
    league_type: str = "1qb",
) -> Dict[str, int]:
    """League rank (1 = strongest) of the viewer at each skill position.

    Matches Teams / trade-targets: starter-slot-weighted strength, not a raw
    value sum that over-credits flex depth.
    """
    slots = _slot_counts_for(roster_positions, league_type)
    strengths: Dict[str, Dict[str, float]] = {}
    for r in rosters or []:
        rid = str(r.get("roster_id"))
        vals: Dict[str, List[float]] = {p: [] for p in _NEED_POS_ORDER}
        for pid in r.get("players") or []:
            info = values_by_id.get(str(pid)) or {}
            pos = str(info.get("position") or "").upper()
            if pos in vals:
                vals[pos].append(_f(info.get("value")))
        strengths[rid] = {
            pos: weighted_pos_strength(v, pos, slots) for pos, v in vals.items()
        }
    field = list(strengths.keys())
    vid = str(viewer_roster_id)
    ranks: Dict[str, int] = {}
    for pos in _NEED_POS_ORDER:
        ordered = sorted(
            field, key=lambda rid: strengths.get(rid, {}).get(pos, 0.0), reverse=True)
        try:
            ranks[pos] = ordered.index(vid) + 1
        except ValueError:
            ranks[pos] = max(1, len(field))
    return ranks


def _need_multiplier(rank: Optional[int], n_field: int) -> float:
    """Mild hole boost from league rank (1 = best). Top half stays 1.0.

    Last place gets ``_NEED_MULT_WORST``. A stacked room is never penalized --
    Contending can still get its best rise from a position the team is heavy at.
    """
    if not rank or n_field <= 1:
        return 1.0
    clamped = min(max(int(rank), 1), n_field)
    hole = (clamped - 1) / (n_field - 1)  # 0 at first, 1 at last
    if hole <= 0.5:
        return 1.0
    return 1.0 + (_NEED_MULT_WORST - 1.0) * ((hole - 0.5) / 0.5)


def _acquire_rank_score(
    score: float,
    wpd: float,
    avail: float,
    need_mult: float,
    archetype: str,
) -> float:
    """Blend production score with the actual win-prob rise.

    Contending is rise-first: a +6% weekly add at a WR/RB strength beats a
    +0.5% hole-fill even after the last-place nudge. Consolidate still
    balances value with fit so a real upgrade at a weak spot can compete
    with a raw-value stud.
    """
    fit = min(1.0, max(0.0, wpd) / 0.06)
    if archetype == "consolidate":
        return (0.55 * score + 0.45 * fit) * avail * need_mult
    return (0.35 * score + 0.65 * fit) * avail * need_mult


_LIFT_SEATS_TOP = 5
_LIFT_SEATS_OTHER = 5


def _select_varied_slate(
    scored: List[Tuple[float, Dict]],
    max_targets: int = _MAX_TARGETS,
    max_per_pos: int = _MAX_PER_POS,
    lift_first: bool = False,
) -> List[Dict]:
    """Pick a varied slate in score order.

    One player per (owner, position), at most ``max_per_pos`` per position.
    With ``lift_first`` (the consolidate "others" bucket), slot-upgrade
    targets sort first and bypass the per-position cap (the owner/position
    dedup still applies), so FLEX/spot upgrades stay visible next to the
    studs even when a position's seats are full of higher-scoring elites.
    Falls back to filling remaining slots if the caps leave it thin.
    """
    if lift_first:
        scored = sorted(
            scored,
            key=lambda x: (not bool(x[1].get("slot_upgrade")), -x[0]),
        )
    else:
        scored = sorted(scored, key=lambda x: x[0], reverse=True)
    seen_owner_pos: set = set()
    seen_players: set = set()
    pos_in_top: Dict[str, int] = {}
    top: List[Dict] = []

    def _try_add(t: Dict) -> bool:
        if t["player_id"] in seen_players:
            return False
        key = (t["owner_roster_id"], t["position"])
        if key in seen_owner_pos:
            return False
        _lifted = lift_first and bool(t.get("slot_upgrade"))
        if not _lifted and pos_in_top.get(t["position"], 0) >= max_per_pos:
            return False
        seen_owner_pos.add(key)
        seen_players.add(t["player_id"])
        pos_in_top[t["position"]] = pos_in_top.get(t["position"], 0) + 1
        top.append(t)
        return True

    for _, t in scored:
        if len(top) >= max_targets:
            break
        _try_add(t)

    if len(top) < 4:
        for _, t in scored:
            if t["player_id"] not in seen_players and len(top) < max_targets:
                seen_players.add(t["player_id"])
                top.append(t)
    return top


def _weakest_starters(
    viewer_players: List[str],
    values_by_id: Dict[str, Any],
    roster_positions: Optional[List[str]],
) -> Dict[str, Tuple[str, float, str]]:
    """Per-position weakest STARTER for the viewer, resolved slot-aware.

    Assigns the viewer's top-valued players at each of RB/WR/TE to that
    position's positional slots (in canonicalized ``roster_positions``), then
    fills FLEX-type slots (FLEX, RB_WR, WR_TE, RB_TE) with the best remaining
    flex-eligible players. Returns, for each of RB/WR/TE that lands at least
    one starter, the single weakest starter as
    ``(player_id, value, slot_label)``, where slot_label is the positional slot
    ("RB2", "WR3", ...) or "FLEX" when the weakest man holds a flex slot.

    Drives the consolidate slot-upgrade boost: a target is a genuine lineup
    upgrade only relative to the weakest starter it would displace, not by its
    raw value alone.
    """
    slots = canonicalize_slots(roster_positions or [])

    def _pval(pid: str) -> float:
        return _f((values_by_id.get(pid) or {}).get("value"))

    def _ppos(pid: str) -> str:
        return str((values_by_id.get(pid) or {}).get("position") or "").upper()

    pos_slots: Dict[str, int] = {"RB": 0, "WR": 0, "TE": 0}
    flex_slots: List[str] = []
    flex_elig: Dict[str, frozenset] = {}

    def _elig(s: str) -> frozenset:
        elig = SLOT_ELIGIBILITY.get(s)
        if elig is None and s == "WRRB":
            # Bare Sleeper-style name (the _FLEX suffixed form canonicalizes to
            # RB_WR on its own).
            elig = frozenset({"RB", "WR"})
        return elig or frozenset()

    for s in slots:
        if s in pos_slots:
            pos_slots[s] += 1
            continue
        elig = _elig(s)
        # Flex-type slots for RB/WR/TE only; SUPER_FLEX (QB-eligible) and
        # K/DEF/bench slots never feed the RB/WR/TE upgrade map.
        if elig and "QB" not in elig and elig <= {"RB", "WR", "TE"}:
            flex_slots.append(s)
            flex_elig[s] = elig

    assigned: set = set()
    starters: Dict[str, Tuple[float, str]] = {}

    for pos in ("RB", "WR", "TE"):
        n = pos_slots[pos]
        if n <= 0:
            continue
        cands = sorted(
            (pid for pid in viewer_players
             if _ppos(pid) == pos and _pval(pid) > 0 and pid not in assigned),
            key=lambda pid: -_pval(pid),
        )
        for i, pid in enumerate(cands[:n]):
            assigned.add(pid)
            starters[pid] = (_pval(pid), f"{pos}{i + 1}")

    for s in flex_slots:
        elig = flex_elig[s]
        best_pid: Optional[str] = None
        best_val = 0.0
        for pid in viewer_players:
            if pid in assigned or _ppos(pid) not in elig:
                continue
            v = _pval(pid)
            if v > best_val:
                best_pid, best_val = pid, v
        if best_pid is not None:
            assigned.add(best_pid)
            starters[best_pid] = (best_val, "FLEX")

    weakest: Dict[str, Tuple[str, float, str]] = {}
    for pos in ("RB", "WR", "TE"):
        cands = [(pid, v, lab) for pid, (v, lab) in starters.items()
                 if _ppos(pid) == pos]
        if not cands:
            continue
        pid, v, lab = min(cands, key=lambda c: c[1])
        weakest[pos] = (pid, v, lab)
    return weakest


def _slot_upgrade_multiplier(
    tgt_cat: str,
    val: float,
    weakest: Optional[Tuple[str, float, str]],
) -> float:
    """Ranking multiplier for a consolidate target that upgrades a weak slot.

    Returns 1.30 when the target is a "starter"-category player worth at least
    1.15x the viewer's weakest starter at its position (a genuine slot upgrade,
    e.g. a FLEX WR30 -> WR14 move); 1.0 otherwise. Elites are excluded by
    construction: they already receive the affordable-stud availability boost
    and this must not double-count.
    """
    if tgt_cat != "starter" or weakest is None:
        return 1.0
    _, ws_val, _ = weakest
    if ws_val > 0 and val >= 1.15 * ws_val:
        return 1.30
    return 1.0


def _depth_penalty(delta: int, sorted_vals: Optional[List[float]], league_size: int = 10) -> float:
    """Roster-depth penalty the side sending MORE assets absorbs in an unequal
    trade. Mirrors utils.tier_stack.apply_tier_stack_adjustment so the value we
    reason about here matches the *effective* value the trade card displays.

    When a package of N assets is acquired for a single target, the acquiring
    side sends ``delta = N - 1`` extra bodies; each extra body is only worth a
    deep-bench replacement, so its contribution to the deal is discounted.
    """
    if delta <= 0:
        return 0.0
    base_rank = int(league_size) * 38
    _PENALTY_FRAC = 0.5
    n = len(sorted_vals) if sorted_vals else 0
    total = 0.0
    for i in range(delta):
        if n:
            rank = min(n, base_rank + i * 10)
            idx = min(rank - 1, n - 1)
            total += sorted_vals[idx] * _PENALTY_FRAC
        else:
            total += max(20.0, (80.0 + i * -5.0) * _PENALTY_FRAC)
    return total


def _acquire_band(target_val: float, archetype: str) -> Tuple[float, float]:
    """Effective-value multiplier band a send package must land in to acquire a
    target. Bands are expressed against the target's value and applied to the
    package's *depth-adjusted* value, so a package that clears the band reads as
    fair (or a slight, deliberate overpay) on the trade card - the balance both
    sides actually see.

    Higher-value targets carry a small "star premium": elite players rarely move
    at par, so the acquiring side is expected to pay a touch over to pry one
    loose. That keeps suggestions realistic (feasible for both sides) instead of
    surfacing lopsided steals the holder would never accept.
    """
    if archetype == "consolidate":
        # Trading up for a star: pay a touch over on effective value. The
        # premium scales with the target so elites cost more to pry loose.
        if target_val >= 900:
            star = 0.05
        elif target_val >= 650:
            star = 0.03
        else:
            star = 0.0
        return (1.00 + star, 1.14 + star)
    # Win-now / lateral swaps: fair effective value, no premium. The depth
    # penalty baked into effective value already keeps multi-asset offers
    # honest. The 1.12 top leaves deliberate headroom for a championship-push
    # overpay - priced and visible on the card, a conscious push rather than
    # a robbery - while _dist still prefers par-value packages, so overpays
    # surface only when they are the structure that gets the player.
    return (0.96, 1.12)


# ── Team archetype inference ──────────────────────────────────────────────────

def _infer_archetype(
    player_ids: List[str],
    values_by_id: Dict[str, Any],
    seed: int,
    num_teams: int,
    playoff_spots: int,
) -> str:
    skill = [p for p in player_ids if values_by_id.get(p, {}).get("position") in SKILL_POS]
    if not skill:
        return "balanced"

    dyn_vals  = [_f(values_by_id[p].get("value")) for p in skill]
    rdft_vals = [_f(values_by_id[p].get("redraft_value")) for p in skill]
    ages      = [_f(values_by_id[p].get("age"), PEAK_AGE.get(values_by_id[p].get("position", "WR"), 27))
                 for p in skill]

    total_dyn  = sum(dyn_vals)
    total_rdft = sum(rdft_vals)
    avg_age    = sum(ages) / len(ages) if ages else 26.0
    rdft_ratio = total_rdft / total_dyn if total_dyn > 0 else 0.5
    is_above   = seed <= playoff_spots

    # Distribute candidate: top-2 players hold > 55 % of total dynasty value
    sorted_dyn = sorted(dyn_vals, reverse=True)
    top2_share = sum(sorted_dyn[:2]) / max(1, total_dyn) if len(sorted_dyn) >= 4 else 0
    if top2_share > 0.55:
        return "distribute_candidate"

    if is_above and rdft_ratio > 0.80:
        return "contending"
    if not is_above and avg_age < 26.5:
        return "rebuilding"
    return "balanced"


# ── 30-day value trend ────────────────────────────────────────────────────────

def _get_30d_values(player_ids: List[str]) -> Dict[str, float]:
    """
    Batch-fetch the earliest value snapshot within the past 30 days per player.
    Returns {player_id: old_value}. Falls back to {} if DB unavailable.
    """
    if not player_ids:
        return {}
    try:
        from datetime import date, timedelta
        from dashboard_services.db import get_conn
        cutoff = (date.today() - timedelta(days=30)).isoformat()
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT ON (player_id) player_id, value
                    FROM player_value_history
                    WHERE player_id = ANY(%s)
                      AND as_of_date <= %s
                    ORDER BY player_id, as_of_date DESC
                    """,
                    (player_ids, cutoff),
                )
                rows = cur.fetchall()
        return {r["player_id"]: _f(r["value"]) for r in (rows or [])}
    except Exception as exc:
        log.debug("[archetype] 30d trend fetch skipped: %s", exc)
        return {}


def _trend_pct(pid: str, current: float, old_vals: Dict[str, float],
               values_by_id: Dict[str, Any]) -> float:
    old = old_vals.get(pid, 0)
    if old > 0:
        return (current - old) / old
    # Proxy: rank_change_7d (positive = rank improved = value rising)
    rc = _f(values_by_id.get(pid, {}).get("rank_change_7d"), 0)
    return rc * -0.003  # rank improves by 1 → ~0.3 % value rise


# ── "Why" explanation generator ───────────────────────────────────────────────

def _build_why(
    t: Dict[str, Any],
    archetype: str,
    tp: float,
    wp_d: float,
) -> str:
    name     = t.get("name", "")
    pos      = t.get("position", "")
    age      = _f(t.get("age"))
    val      = _f(t.get("value"))
    rdft     = _f(t.get("redraft_value"))
    partner  = t.get("partner_name", "")
    peak     = PEAK_AGE.get(pos, 27)

    age_tag = ""
    if age:
        diff = age - peak
        if diff < -2:
            age_tag = f"age {age:.0f}, well below peak"
        elif diff <= 0:
            age_tag = f"age {age:.0f}, prime window"
        elif diff <= 2:
            age_tag = f"age {age:.0f}, near peak"
        else:
            age_tag = f"age {age:.0f}, post-peak"

    trend_tag = ""
    if tp > 0.04:
        trend_tag = "rising value"
    elif tp < -0.05:
        trend_tag = "declining trend"

    if archetype == "contending":
        parts = []
        if rdft > val * 1.08:
            parts.append("redraft value tops dynasty, productive now")
        if age_tag:
            parts.append(age_tag)
        if trend_tag:
            parts.append(trend_tag)
        parts.append(t.get("partner_phrase") or f"{partner} may be a seller")
        body = ", ".join(parts[:3])
        return f"{name} offers immediate impact. {body[:1].upper()}{body[1:]}."

    if archetype == "rebuilding":
        parts = []
        if val > rdft * 1.08:
            parts.append("dynasty value exceeds current production")
        if age_tag:
            parts.append(age_tag)
        if trend_tag:
            parts.append(trend_tag)
        parts.append(t.get("partner_phrase") or f"{partner} may move youth for win-now pieces")
        body = ", ".join(parts[:3])
        return f"{name} is a long-term asset. {body[:1].upper()}{body[1:]}."

    if archetype == "consolidate":
        parts = []
        if rdft > val * 1.05:
            parts.append("proven current production")
        if age_tag:
            parts.append(age_tag)
        tail = t.get("partner_phrase") or f"{partner} has concentrated value and can absorb depth pieces"
        text = f"Consolidating around {name} ({', '.join(parts[:2])}). {tail}."
        su = t.get("slot_upgrade") or {}
        if su.get("from_name"):
            text += f" Upgrades your {su.get('slot')}: {su['from_name']} -> {name}."
        return text

    if archetype == "distribute":
        return (
            f"Distribute {name}'s value into multiple starters and future picks. "
            f"{partner} needs depth and can offer a multi-asset return."
        )

    return f"{name} improves your win probability by {wp_d:+.1%}."


# ── Send candidate scoring ────────────────────────────────────────────────────

def _score_sends(
    player_ids: List[str],
    values_by_id: Dict[str, Any],
    archetype: str,
    untouchable_ids=None,
) -> List[Dict[str, Any]]:
    """Score viewer's players as send candidates; returns sorted list."""
    out = []
    for pid in player_ids:
        if untouchable_ids and pid in untouchable_ids:
            continue
        info = values_by_id.get(pid)
        if not info:
            continue
        pos  = str(info.get("position") or "").upper()
        val  = _f(info.get("value"))
        rdft = _f(info.get("redraft_value"))
        age  = _f(info.get("age"), 0)
        if pos not in SKILL_POS or val <= 0:
            continue
        peak = PEAK_AGE.get(pos, 27)

        sc = 0.0
        if archetype == "contending":
            if age > 0 and age < 24 and rdft < val * 0.85:
                sc = 0.6 + min(val / 1000, 0.4)       # young upside
            elif age >= peak and rdft < val * 0.92:
                sc = 0.65 + min(val / 1000, 0.35)     # post-peak, sell
            else:
                sc = 0.15
        elif archetype == "consolidate":
            # Consolidate = trade several lesser pieces up into one better
            # player, so the send pool wants mid- AND low-tier assets. Studs
            # make poor consolidation chips (you'd be shipping the very
            # concentration you're trying to build), so they score near zero;
            # everyone else scores higher the cheaper they are, keeping the
            # combinatorial search stocked with usable filler.
            if val >= 950:
                sc = 0.05
            else:
                sc = max(0.1, 0.9 - val / 3000.0)
        elif archetype == "distribute":
            if val >= 800:
                sc = 1.0
            elif val >= 600:
                sc = 0.7
            else:
                sc = 0.05

        out.append({
            "player_id": pid,
            "name":      info.get("name", ""),
            "position":  pos,
            "value":     round(val, 1),
            "_sc":       sc,
        })

    out.sort(key=lambda x: x["_sc"], reverse=True)
    for c in out:
        c.pop("_sc", None)
    return out


def _select_packages(
    sends: List[Dict], target_val: float, archetype: str, max_pkgs: int = 2,
    sorted_vals: Optional[List[float]] = None, league_size: int = 10,
    need_positions: Optional[set] = None, stacked_positions: Optional[set] = None,
    tier_thresholds: Optional[List[float]] = None, stretch: bool = False,
    current_season: int = 0,
    target_pos: str = "",
) -> List[List[Dict]]:
    """Return up to max_pkgs distinct send packages whose *depth-adjusted* value
    lands in the acquire band for this target (see _acquire_band).

    Packages are scored on effective (depth-adjusted) value, not raw sum,
    because effective value is what the trade card shows once the side sending
    more bodies absorbs the bench penalty. Matching on effective value is what
    stops a multi-piece offer from reading as a lopsided underpay for a star:
    to clear the band, several lesser pieces must out-total the target in RAW
    value by enough to survive the depth penalty.

    Every candidate structure - consolidate, contending, player+pick, and the
    closest-match fallbacks - is also held to a tier guard: the package's
    headliner must sit within _CONSOLIDATE_MAX_TIER_DROP tiers of the target, so
    no path can quietly assemble a wall of low-tier depth to reach a stud.
    Two more shape guards ride along: a multi-player package with no piece
    near the target pays a best-player premium (see _premium_mult), and a
    pick 3+ drafts out cannot carry a package (see _far_pick_blocked).

    Selection also respects the *partner's* roster: within the value band, a
    package is preferred when it sends a position the partner is thin at
    (need_positions) and de-prioritised when it piles onto one they are already
    deep at (stacked_positions). A fair-value package the partner has no roster
    use for is not actually a likely trade.

    Surfaces different trade structures per target:
      1. Best player-only combo (1-3 players, no picks)
      2. Best player + draft-pick combo (if the viewer has picks)
    Falls back to the closest-effective combo when nothing lands in the window.
    """
    if not sends:
        return []

    lo_mult, hi_mult = _acquire_band(target_val, archetype)
    lo, hi = target_val * lo_mult, target_val * hi_mult

    # Hard floor on effective value: even the fallback paths (which otherwise
    # pick the closest combo with no bounds) must not surface a package the card
    # would show as a meaningful underpay. Showing nothing is better than a
    # lopsided offer the holder would never accept.
    eff_floor = target_val * max(0.90, lo_mult - 0.04)

    _FIT_UNIT = 45.0  # value-points of "closeness" credit per positional-fit signal

    def _eff(*assets) -> float:
        raw = sum(a.get("value", 0) for a in assets)
        return raw - _depth_penalty(max(0, len(assets) - 1), sorted_vals, league_size)

    def _fit_adj(assets) -> float:
        # Reward sending what the partner needs, discourage what they're stacked
        # at. Applied to the closeness metric only (never to the value band), so
        # it breaks ties between otherwise comparable packages rather than
        # overriding value matching.
        if not (need_positions or stacked_positions):
            return 0.0
        adj = 0.0
        for a in assets:
            if a.get("is_pick") or a.get("position") == "PICK":
                continue
            pos = a.get("position")
            if need_positions and pos in need_positions:
                adj -= _FIT_UNIT
            elif stacked_positions and pos in stacked_positions:
                adj += _FIT_UNIT * 1.2
        return adj

    def _dist(*assets) -> float:
        """Closeness metric (lower is better): effective-value gap, nudged by fit."""
        return abs(_eff(*assets) - target_val) + _fit_adj(assets)

    def _premium_mult(*assets) -> float:
        """Best-player premium for multi-player packages (0 = none).

        When the partner gives up the deal's clear best player and the send
        side is 2+ players whose best piece is under 75% of the target, raw
        value parity is not a real offer - the receiving side consolidates
        quality and the sending side takes on roster spots. Such packages
        must clear 1.06x effective value instead of the plain fair band.
        Pick packages are exempt (picks are liquid capital and price at par),
        and the consolidate archetype already pays its own star premium in
        _acquire_band, so it is exempt here to avoid double-charging.
        """
        if archetype == "consolidate":
            return 0.0
        players = [a for a in assets
                   if not (a.get("is_pick") or a.get("position") == "PICK")]
        if len(players) < 2:
            return 0.0
        headliner = max(a.get("value", 0) for a in players)
        if headliner >= 0.75 * target_val:
            return 0.0
        return 1.06

    def _in_band(*assets) -> bool:
        e = _eff(*assets)
        lo_p = max(lo, target_val * _premium_mult(*assets))
        return lo_p <= e <= hi

    # Tier guard, applied to every package: a fair offer trades comparable-quality
    # assets, not a pile of low-tier depth summed up to a stud's price. Require the
    # package's headliner (its best piece) to sit within a bounded number of tiers
    # of the target - "don't go down too many tiers" to reach it. Picks carry no
    # tier and are ignored by the check.
    _thr = tier_thresholds or FALLBACK_THRESHOLDS
    _target_tier = asset_tier(target_val, _thr)

    # A stretch target is one the archetype wouldn't normally steer this roster
    # to. The tier guard is about package *shape*, not fairness, and enforcing it
    # there means a manager with no comparable headliner sees nothing at all for
    # that player. So allow a deeper tier drop for stretch targets: the value
    # band, effective-value floor and piece floor still apply, so the offer stays
    # fair value rather than a lowball - it just costs more, lesser pieces.
    _tier_drop = _CONSOLIDATE_MAX_TIER_DROP + (_STRETCH_TIER_SLACK if stretch else 0)

    def _far_pick_blocked(*assets) -> bool:
        """A pick 3+ drafts out cannot carry a package for a real target.

        Far-future picks price off the same generic bucket table as near
        picks, so without this guard a 2029 1st co-headlines deals for
        producing starters at full freight - capital no manager selling a
        starter actually accepts as the centerpiece. Blocked when the far
        pick is at least 35% of the package's raw value and no player piece
        reaches 65% of the target (a genuine headliner can still use a far
        pick as a sweetener). Disabled when the season is unknown.
        """
        if not current_season:
            return False
        raw = sum(a.get("value", 0) for a in assets)
        if raw <= 0:
            return False
        headliner = max((a.get("value", 0) for a in assets
                         if not (a.get("is_pick") or a.get("position") == "PICK")),
                        default=0)
        if headliner >= 0.65 * target_val:
            return False
        for a in assets:
            if not (a.get("is_pick") or a.get("position") == "PICK"):
                continue
            try:
                yr = int(a.get("pick_season") or 0)
            except (TypeError, ValueError):
                continue
            if yr - current_season >= 3 and a.get("value", 0) >= 0.35 * raw:
                return True
        return False

    def _tier_ok(*assets) -> bool:
        if _far_pick_blocked(*assets):
            return False
        tiers = [asset_tier(a.get("value", 0), _thr) for a in assets
                 if not (a.get("is_pick") or a.get("position") == "PICK")]
        if not tiers:
            return True
        return (min(tiers) - _target_tier) <= _tier_drop

    def _upgrade_ok(*assets) -> bool:
        """Consolidation must be a real upgrade: the acquired player has to clearly
        out-value the best single piece being sent. Otherwise you're spending your
        best asset (plus extras) to move up a sliver - not consolidating."""
        headliner = max((a.get("value", 0) for a in assets
                         if not (a.get("is_pick") or a.get("position") == "PICK")), default=0)
        return headliner <= 0 or target_val >= headliner * _CONSOLIDATE_MIN_UPGRADE

    _piece_floor = target_val * _CONSOLIDATE_PIECE_FRACTION

    def _pieces_respectable(*assets) -> bool:
        """No package of rocks: every player piece must be a real asset relative to
        the target (picks are capital and exempt). Stops a stud-priced target from
        being 'reached' by bundling a good headliner with worthless junk."""
        return all(a.get("value", 0) >= _piece_floor for a in assets
                   if not (a.get("is_pick") or a.get("position") == "PICK"))

    def _drop_underpays(pkgs: List[List[Dict]]) -> List[List[Dict]]:
        # Premium packages face a higher fallback floor (par value, not the
        # 0.90x hard floor): the closest-match fallback must not resurrect a
        # quantity-for-quality offer the band just rejected for lacking the
        # best-player premium.
        out = []
        for p in pkgs:
            pm = _premium_mult(*p)
            floor = max(eff_floor, target_val * (pm - 0.06)) if pm else eff_floor
            if _eff(*p) >= floor:
                out.append(p)
        return out

    def _dedup(pkgs: List[List[Dict]]) -> List[List[Dict]]:
        # Drop structurally identical packages (same asset set) so the surfaced
        # options are genuinely different offers, not the same one twice.
        out, seen = [], set()
        for p in pkgs:
            key = frozenset(a.get("player_id") or a.get("name") for a in p)
            if key and key not in seen:
                seen.add(key)
                out.append(p)
        return out

    def _qb_back_packages(existing: List[List[Dict]]) -> List[List[Dict]]:
        """QB-back construction (iteration 5): for a QB target, the
        legal shape is often a QB going back (Watson + McCarthy for
        Caleb Williams). Value-band construction never builds it: the
        QB-back piece is a positional necessity whose price pushes the
        package past the acquire band, and the shared gate's repair
        can only spend a SPARE QB, which a two-QB Superflex starter
        set does not have. So the shape is built deliberately here:
        the viewer's QB2-or-lower paired with the best-fitting non-QB
        piece (or the QB alone when he prices the target himself),
        bounded by the gate's own caliber band (0.80 to 1.40 of the
        target) instead of the acquire band, and left for the gate to
        judge. At most one such shape per target, appended after the
        value-band packages so it never displaces them.
        """
        if str(target_pos or "").upper() != "QB" or target_val <= 0:
            return []
        qbs = sorted(
            (p for p in player_pool if p.get("position") == "QB"),
            key=lambda a: -float(a.get("value") or 0),
        )
        if len(qbs) < 2:
            return []
        seen = {frozenset(a.get("player_id") or a.get("name") for a in p)
                for p in existing}
        for qb in qbs[1:]:  # the viewer's QB1 never goes back in this shape
            shapes: List[List[Dict]] = []
            raw_qb = float(qb.get("value") or 0)
            if 0.80 * target_val <= raw_qb <= 1.40 * target_val \
                    and _tier_ok(qb) and _pieces_respectable(qb):
                shapes.append([qb])
            best_pair, best_pair_d = None, float("inf")
            for c in player_pool:
                if c is qb or c.get("position") == "QB":
                    continue
                raw = raw_qb + float(c.get("value") or 0)
                if not (0.80 * target_val <= raw <= 1.40 * target_val):
                    continue
                if not _tier_ok(qb, c) or not _pieces_respectable(qb, c):
                    continue
                if archetype == "consolidate" and not _upgrade_ok(qb, c):
                    continue
                d = abs(raw - target_val)
                if d < best_pair_d:
                    best_pair_d, best_pair = d, [qb, c]
            if best_pair:
                shapes.append(best_pair)
            for shape in shapes:
                key = frozenset(
                    a.get("player_id") or a.get("name") for a in shape)
                if key and key not in seen:
                    return [shape]
        return []

    _players = [s for s in sends
                if not s.get("is_pick") and s.get("position") != "PICK"]
    # Keep the combinatorial search stocked with the best-scored fillers, but
    # always fold in the highest-VALUE assets too. Consolidate deliberately
    # scores a team's own studs as poor everyday chips, which on a deep roster
    # would truncate them out of the pool entirely - yet those are exactly the
    # pieces a loaded team must package to trade up into a bigger stud. Without
    # this, an affordable stud target surfaces but no send package can be built.
    player_pool = _players[:12]
    _seen_pp = {id(s) for s in player_pool}
    for s in sorted(_players, key=lambda x: -x.get("value", 0))[:6]:
        if id(s) not in _seen_pp:
            _seen_pp.add(id(s))
            player_pool.append(s)
    pick_pool   = [s for s in sends
                   if s.get("is_pick") or s.get("position") == "PICK"]

    if archetype == "distribute":
        return [player_pool[:1]] if player_pool else []

    if archetype == "consolidate":
        # Consolidate = trade up: always send 2+ assets, never 1-for-1. Every
        # package is measured on effective value, so bundling three bodies for
        # one star still has to clear the star's price after the depth penalty.
        # Priority: 2 players → 3 players → 2 players + pick
        results_c: List[List[Dict]] = []

        # 1. Best 2-player package
        best2, best2_d = None, float("inf")
        for a, b in combinations(player_pool, 2):
            if a["position"] == "QB" and b["position"] == "QB":
                continue
            if _in_band(a, b) and _tier_ok(a, b) and _upgrade_ok(a, b) and _pieces_respectable(a, b) and _dist(a, b) < best2_d:
                best2_d, best2 = _dist(a, b), [a, b]
        if best2:
            results_c.append(best2)

        # 2. Best 3-player package (must differ from pkg 1)
        if len(results_c) < max_pkgs:
            best3, best3_d = None, float("inf")
            used_pids = {p["player_id"] for pkg in results_c for p in pkg}
            for a, b, c in combinations(player_pool[:8], 3):
                if sum(1 for x in (a, b, c) if x["position"] == "QB") > 1:
                    continue
                pkg_pids = {a["player_id"], b["player_id"], c["player_id"]}
                if (_in_band(a, b, c) and _tier_ok(a, b, c) and _upgrade_ok(a, b, c)
                        and _pieces_respectable(a, b, c)
                        and _dist(a, b, c) < best3_d and not pkg_pids.issubset(used_pids)):
                    best3_d, best3 = _dist(a, b, c), [a, b, c]
            if best3:
                results_c.append(best3)

        # 3. Best 2-player + 1 pick
        if len(results_c) < max_pkgs and pick_pool:
            best_pp, best_pp_d = None, float("inf")
            for pk in pick_pool:
                for a, b in combinations(player_pool[:8], 2):
                    if a["position"] == "QB" and b["position"] == "QB":
                        continue
                    if _in_band(a, b, pk) and _tier_ok(a, b, pk) and _upgrade_ok(a, b, pk) and _pieces_respectable(a, b, pk) and _dist(a, b, pk) < best_pp_d:
                        best_pp_d, best_pp = _dist(a, b, pk), [a, b, pk]
            if best_pp:
                results_c.append(best_pp)

        # Fallback: widen window, still require 2+ assets, a tier-comparable
        # headliner, and a real upgrade; closest on effective value.
        if not results_c:
            fallback2, fallback2_d = None, float("inf")
            for a, b in combinations(player_pool, 2):
                if a["position"] == "QB" and b["position"] == "QB":
                    continue
                if _tier_ok(a, b) and _upgrade_ok(a, b) and _pieces_respectable(a, b) and _dist(a, b) < fallback2_d:
                    fallback2_d, fallback2 = _dist(a, b), [a, b]
            if fallback2:
                results_c.append(fallback2)

        _base_c = _dedup(_drop_underpays(results_c))[:max_pkgs]
        return _base_c + _qb_back_packages(_base_c)

    results: List[List[Dict]] = []

    # ── 1. Player-only: exhaustive 1 / 2 / 3-player search (effective) ───────
    best, best_d = None, float("inf")
    for c in player_pool:
        if _in_band(c) and _tier_ok(c) and _dist(c) < best_d:
            best_d, best = _dist(c), [c]
    for a, b in combinations(player_pool, 2):
        if a["position"] == "QB" and b["position"] == "QB":
            continue
        if _in_band(a, b) and _tier_ok(a, b) and _dist(a, b) < best_d:
            best_d, best = _dist(a, b), [a, b]
    for a, b, c in combinations(player_pool[:7], 3):
        if sum(1 for x in (a, b, c) if x["position"] == "QB") > 1:
            continue
        if _in_band(a, b, c) and _tier_ok(a, b, c) and _dist(a, b, c) < best_d:
            best_d, best = _dist(a, b, c), [a, b, c]
    if best:
        results.append(best)

    # ── 2. Player(s) + 1 pick ────────────────────────────────────────────────
    if pick_pool and len(results) < max_pkgs:
        mp = player_pool[:8]
        best_pp, best_pp_d = None, float("inf")
        for pk in pick_pool:
            # Just the pick alone
            if _in_band(pk) and _tier_ok(pk) and _dist(pk) < best_pp_d:
                best_pp_d, best_pp = _dist(pk), [pk]
            for c in mp:
                if _in_band(c, pk) and _tier_ok(c, pk) and _dist(c, pk) < best_pp_d:
                    best_pp_d, best_pp = _dist(c, pk), [c, pk]
            for a, b in combinations(mp, 2):
                if a["position"] == "QB" and b["position"] == "QB":
                    continue
                if _in_band(a, b, pk) and _tier_ok(a, b, pk) and _dist(a, b, pk) < best_pp_d:
                    best_pp_d, best_pp = _dist(a, b, pk), [a, b, pk]
        if best_pp:
            results.append(best_pp)

    # ── 3. Player(s) + 2 picks ───────────────────────────────────────────────
    if len(pick_pool) >= 2 and len(results) < max_pkgs:
        mp = player_pool[:6]
        best_2p, best_2p_d = None, float("inf")
        for pk1, pk2 in combinations(pick_pool, 2):
            # Two picks alone
            if _in_band(pk1, pk2) and _dist(pk1, pk2) < best_2p_d:
                best_2p_d, best_2p = _dist(pk1, pk2), [pk1, pk2]
            # One player + two picks
            for c in mp:
                if _in_band(c, pk1, pk2) and _tier_ok(c, pk1, pk2) and _dist(c, pk1, pk2) < best_2p_d:
                    best_2p_d, best_2p = _dist(c, pk1, pk2), [c, pk1, pk2]
        if best_2p:
            results.append(best_2p)

    # ── Fallback: closest-effective across all assets if window missed ────────
    if not results:
        all_pool = (player_pool + pick_pool)[:15]
        fallback, fallback_d = None, float("inf")
        for c in all_pool:
            if _tier_ok(c) and _dist(c) < fallback_d:
                fallback_d, fallback = _dist(c), [c]
        for a, b in combinations(all_pool, 2):
            if a.get("position") == "QB" and b.get("position") == "QB":
                continue
            if _tier_ok(a, b) and _dist(a, b) < fallback_d:
                fallback_d, fallback = _dist(a, b), [a, b]
        for a, b, c in combinations(all_pool[:7], 3):
            if sum(1 for x in (a, b, c) if x["position"] == "QB") > 1:
                continue
            if _tier_ok(a, b, c) and _dist(a, b, c) < fallback_d:
                fallback_d, fallback = _dist(a, b, c), [a, b, c]
        if fallback:
            results.append(fallback)

    _base = _dedup(_drop_underpays(results))[:max_pkgs]
    return _base + _qb_back_packages(_base)


# ── Pick send candidates ──────────────────────────────────────────────────────

# _ordinal imported from utils.core (cleanup Batch 1 dedup). The local
# copy rendered 21th/22th/23th for n > 3 (live bug); core.ordinal is right.


def _pick_send_candidates(
    picks: List[Dict],
    num_teams: int,
    slot_map: Optional[Dict[int, int]] = None,
    current_season: int = 0,
) -> List[Dict[str, Any]]:
    """Convert future picks to send-candidate dicts.

    Uses the pre-computed slot_map (roster_id → draft slot) built by the
    existing build_historical_pick_slot_map() so picks display as '2026 1.04'
    when an exact slot is known.
    """
    if not picks:
        return []
    pick_tbl: Dict[str, float] = {}
    try:
        from dashboard_services.picks import load_pick_value_table
        # Price the table as of the LEAGUE's season, not the wall-clock
        # year: the table builder treats current_year as the upcoming
        # draft, so a January run for a 2026 league priced its 2026
        # picks off the 2027 round average (271.4 vs the 2026 season's
        # own 327.0) and distribute packages silently missed the band.
        pick_tbl = load_pick_value_table(
            league_teams=num_teams,
            current_year=current_season or None,
        ) or {}
    except Exception:
        pick_tbl = {}

    third = max(1, num_teams // 3)

    out = []
    for pk in picks:
        if not isinstance(pk, dict):
            continue
        season = str(pk.get("season") or pk.get("year") or "")
        rnd    = int(pk.get("round") or 0)
        if not season or rnd <= 0:
            continue

        # Resolve exact slot from pre-computed map - only valid for the current draft year
        slot   = 0
        bucket = "mid"
        pick_yr = int(season) if season else 0
        if slot_map and current_season and pick_yr == current_season:
            try:
                orig_rid = int(
                    pk.get("original_roster_id")
                    or pk.get("original_owner")   # field name used by service.py
                    or pk.get("roster_id")
                    or 0
                )
                slot = slot_map.get(orig_rid, 0)
            except (ValueError, TypeError):
                slot = 0
        if slot > 0:
            if slot <= third:
                bucket = "early"
            elif slot <= 2 * third:
                bucket = "mid"
            else:
                bucket = "late"

        # Calibrated hierarchy only (exact slot -> bucket -> round
        # average -> nearest season; this is an estimate surface). A
        # pick no calibrated step can price is excluded from send
        # candidates, never assigned a flat per-round constant.
        from dashboard_services.trade_hub import (
            calibrated_pick_value as _cpv_send,
        )
        val = _cpv_send(
            pick_tbl, pick_yr, rnd, slot=slot or None, bucket=bucket,
            num_teams=num_teams, nearest_season=True,
        )
        if val <= 0:
            continue

        name = f"{season} {rnd}.{slot:02d}" if slot else f"{season} {_ordinal(rnd)} (Mid)"
        uid  = f"pick_{season}_{rnd}_{slot:02d}" if slot else f"pick_{season}_{rnd}"

        out.append({
            "player_id":   uid,
            "name":        name,
            "position":    "PICK",
            "value":       round(val, 1),
            "is_pick":     True,
            "pick_season": season,
            "pick_round":  rnd,
            "pick_slot":   slot,
            "pick_bucket": bucket,
        })
    return out


# ── Partner phrasing (signal-driven, varied) ──────────────────────────────────

def _partner_phrase(
    arch: str, name: str, seed: int, playoff_spots: int,
    avg_age: Optional[float], rdft_ratio: Optional[float],
    partner_weak: Optional[List[str]] = None,
) -> str:
    need_sfx = ""
    if partner_weak:
        need_sfx = f", needs {'/'.join(partner_weak[:2])} depth"
    if arch == "rebuilding":
        if avg_age and avg_age < 25:
            return f"{name} skews young and may sell win-now vets{need_sfx}"
        if seed > playoff_spots + 1:
            return f"{name} sits outside playoff position, likely selling{need_sfx}"
        return f"{name} looks like a rebuild partner{need_sfx}"
    if arch == "contending":
        if rdft_ratio and rdft_ratio > 0.95:
            return f"{name} is built to win now and may pay up{need_sfx}"
        if seed <= max(2, playoff_spots // 2):
            return f"{name} is a title contender chasing pieces{need_sfx}"
        return f"{name} is in win-now mode{need_sfx}"
    if arch == "distribute_candidate":
        return f"{name} is top-heavy and needs depth{need_sfx}"
    return f"{name} could be a match{need_sfx}"


# ── Distribute suggestion builder (viewer sends one stud for depth) ───────────

def _compute_lineup_score(
    pids: List[str],
    use_ppg: bool,
    ppg_map,
    pos_map,
    roster_positions,
    values_by_id,
    league_type,
) -> float:
    """Score a lineup either by projected PPG or by optimal trade value.

    Shared dispatch extracted from the identical ``_lineup_score`` closures in
    ``_build_distribute`` and ``_build_rebuilding``; each caller still binds its
    own request-scoped context, so behavior is unchanged.
    """
    if use_ppg:
        return _ppg_lineup(pids, ppg_map, pos_map or {}, roster_positions)  # type: ignore[arg-type]
    return _optimal_lineup_value(pids, values_by_id, league_type, use_redraft=True)


_FLEX_SLOT_TOKENS = frozenset({"FLEX", "WRRB", "WRRB_TE", "WR_TE", "RB_WR"})


def _viewer_slot_need_weights(
    viewer_players: List[str],
    values_by_id: Dict[str, Any],
    roster_positions: Optional[List[str]],
) -> Dict[str, float]:
    """Per-position need weights for RB/WR/TE from the viewer's weakest starters.

    A distribute return should plug the viewer's thinnest starting slots, not
    just land near the stud's value. For each of RB/WR/TE this finds the weakest
    player currently filling a starting slot (positional slots first, then
    FLEX-type slots assigned to the best remaining flex-eligible players) and
    normalizes across the three positions: the weakest position scores ~1.0,
    the strongest 0.0, and a balanced roster scores 0.0 everywhere. QB/K/DEF
    are excluded (distribute already saturates QB in 1QB leagues).
    """
    pos_slots: Dict[str, int] = {"RB": 0, "WR": 0, "TE": 0}
    flex_slots = 0
    for slot in roster_positions or []:
        s = str(slot or "").upper()
        if s in pos_slots:
            pos_slots[s] += 1
        elif s in _FLEX_SLOT_TOKENS:
            flex_slots += 1

    by_pos: Dict[str, List[Tuple[str, float]]] = {}
    for pid in viewer_players:
        v = values_by_id.get(pid, {})
        p = str(v.get("position") or "").upper()
        if p in pos_slots:
            by_pos.setdefault(p, []).append((pid, _f(v.get("value"))))
    for lst in by_pos.values():
        lst.sort(key=lambda x: -x[1])

    # Weakest starter per position: value at index (slots - 1), or the weakest
    # overall when she can't fill the slots. Flex-assigned players count toward
    # their own position (min of positional and flex weakest).
    weakest: Dict[str, float] = {}
    remaining: List[Tuple[str, float, str]] = []
    for p in ("RB", "WR", "TE"):
        lst = by_pos.get(p, [])
        n = pos_slots[p]
        starters = lst[:n] if n else []
        if starters:
            weakest[p] = starters[-1][1]
        elif lst:
            weakest[p] = lst[-1][1]
        else:
            weakest[p] = 0.0
        remaining.extend((pid, val, p) for pid, val in lst[len(starters):])
    remaining.sort(key=lambda x: -x[1])
    for pid, val, p in remaining[:flex_slots] if flex_slots else []:
        if val < weakest[p]:
            weakest[p] = val

    mx = max(weakest.values())
    mn = min(weakest.values())
    if mx <= mn:
        return {p: 0.0 for p in weakest}
    return {p: (mx - v) / (mx - mn + 1.0) for p, v in weakest.items()}


def _build_distribute(
    viewer_players: List[str],
    values_by_id: Dict[str, Any],
    targets_by_owner: Dict[str, List[Dict]],
    owner_meta: Dict[str, Dict],
    roster_map: Dict,
    league_type: str,
    viewer_lineup_val: float,
    league_avg: float,
    untouchable_ids=None,
    current_wp: float = 0.5,
    num_weeks: int = 14,
    num_teams: int = 10,
    playoff_spots: int = 4,
    viewer_pos_counts: Optional[Dict[str, int]] = None,
    ppg_map: Optional[Dict[str, Any]] = None,
    pos_map: Optional[Dict[str, str]] = None,
    roster_positions: Optional[List[str]] = None,
    sim_state: Optional[Dict] = None,
    current_playoff_pct: float = 0.0,
    viewer_roster_id: Any = None,
    picks_by_owner: Optional[Dict[str, List[Dict]]] = None,
    group_key: Optional[str] = None,
    season: int = 0,
) -> List[Dict[str, Any]]:
    """
    Viewer sends one concentrated stud and receives a package of several usable
    pieces plus, where it balances the deal, future draft capital - the whole
    point of distributing a star (Bijan -> James Cook + Emeka Egbuka + a 1st).
    Each card = one stud → one partner's multi-asset return.
    """
    # League-wide value ladder for effective-value (depth-penalty) math. Here the
    # partner is the side sending more bodies (the depth package), so their
    # return is what absorbs the bench penalty.
    _sv = sorted((v for v in (_f(x.get("value")) for x in values_by_id.values()) if v > 0),
                 reverse=True)

    # Per-position value rank across the league, so the return package can be held
    # to pure starters ("distribute a stud INTO multiple starters", not depth).
    _pos_rank_d = _positional_ranks(values_by_id)
    _starter_thr_d, _floor_d = derive_league_thresholds(roster_positions or [], num_teams)

    def _is_starter_tier(tgt: Dict) -> bool:
        return _pos_category(
            str(tgt.get("position") or "").upper(),
            _pos_rank_d.get(tgt.get("player_id")),
            tgt.get("value"),
            _starter_thr_d,
        ) in ("starter", "elite")

    studs = sorted(
        [p for p in viewer_players
         if values_by_id.get(p, {}).get("position") in SKILL_POS
         and _f(values_by_id[p].get("value")) >= _DISTRIBUTE_STUD_FLOOR
         and (not untouchable_ids or p not in untouchable_ids)],
        key=lambda p: _f(values_by_id[p].get("value")),
        reverse=True,
    )[:5]

    results: List[Dict[str, Any]] = []
    used_owners: set = set()

    # Positional need weights from the viewer's weakest starters (RB/WR/TE).
    # Used to steer each owner's return combo toward her thinnest slots instead
    # of picking purely on value closeness.
    need_w = _viewer_slot_need_weights(viewer_players, values_by_id, roster_positions)

    for stud in studs:
        sval  = _f(values_by_id[stud].get("value"))
        sname = values_by_id[stud].get("name", "")
        spos  = values_by_id[stud].get("position", "")
        # Viewer SENDS the stud and RECEIVES this depth package, so the low end
        # is an underpay against the viewer - keep it tight (≥96%). Receiving a
        # modest depth premium is fine, so the high end stays a touch generous.
        lo, hi = sval * _DISTRIBUTE_BAND[0], sval * _DISTRIBUTE_BAND[1]

        # In 1QB leagues a second QB has no FLEX slot and contributes nothing to
        # the lineup if the viewer already has a QB. RB/WR/TE all remain eligible
        # because they can fill FLEX spots.
        saturated: set = set()
        if league_type != "sf" and (viewer_pos_counts or {}).get("QB", 0) >= 1:
            saturated.add("QB")

        # Collect best combo per owner. Prefer a return made of pure starters
        # (that's the point of distributing a stud), but fall back to any combo
        # in the value band when no owner can offer a startable package - a
        # shallow league shouldn't leave the stud with no distribution at all.
        def _collect_owner_bests(starters_only: bool) -> List[Tuple[str, List[Dict], float, float]]:
            obs: List[Tuple[str, List[Dict], float, float]] = []
            for owner, pool in targets_by_owner.items():
                if owner in used_owners:
                    continue
                players = sorted(
                    [p for p in pool if p["position"] not in saturated
                     and (not starters_only or _is_starter_tier(p))],
                    key=lambda x: x["value"], reverse=True
                )[:8]
                # The partner's best 1-2 picks are receivable future capital and
                # can round out a package (Cook + Egbuka + a 1st). They never
                # stand alone here: a distribution has to return usable players.
                owner_picks = sorted(
                    (picks_by_owner or {}).get(str(owner)) or [],
                    key=lambda x: -x.get("value", 0),
                )[:2]
                cand = players + owner_picks
                local_best: Optional[Tuple[str, List[Dict], float, float]] = None
                for n in (2, 3):
                    for combo in combinations(cand, n):
                        if not any(not c.get("is_pick") for c in combo):
                            continue  # must include at least one usable player
                        s = sum(c["value"] for c in combo)
                        if lo <= s <= hi:
                            diff = abs(s - sval)
                            # Need-aware pick: a combo at her weakest slots gets
                            # up to a 30% discount against a combo at her
                            # strengths, so need wins ties and near-ties without
                            # overturning a clearly fairer deal. Picks carry no
                            # positional need.
                            _need_sum = sum(
                                need_w.get(str(c.get("position") or "").upper(), 0.0)
                                for c in combo if not c.get("is_pick")
                            )
                            adj = diff * (1 - 0.30 * min(1.0, _need_sum / 2.0))
                            if local_best is None or adj < local_best[3]:
                                local_best = (owner, list(combo), diff, adj)
                if local_best:
                    obs.append(local_best)
            return obs

        owner_bests = _collect_owner_bests(starters_only=True) or _collect_owner_bests(starters_only=False)

        use_ppg = bool(ppg_map and roster_positions)

        def _lineup_score(pids: List[str]) -> float:
            return _compute_lineup_score(
                pids, use_ppg, ppg_map, pos_map, roster_positions, values_by_id, league_type
            )

        # Departure cost: what happens to win% if you just lose this stud
        dep_players = [p for p in viewer_players if p != stud]
        dep_lineup  = _lineup_score(dep_players)
        dep_wpd     = _win_prob(dep_lineup, league_avg) - _win_prob(viewer_lineup_val, league_avg)
        dep_pod     = (_playoff_odds(current_wp + dep_wpd, num_weeks, num_teams, playoff_spots)
                       - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots))

        # Positions the viewer is short of starter-caliber players at AFTER
        # sending the stud, so the return can be steered to fill real needs.
        _dep_starter_ct: Dict[str, int] = {}
        for _dp in dep_players:
            _dv = values_by_id.get(_dp, {})
            _dpos = str(_dv.get("position") or "").upper()
            if _dpos in SKILL_POS and _f(_dv.get("value")) >= _starter_thr_d.get(_dpos, STARTER_THRESHOLD.get(_dpos, 350)):
                _dep_starter_ct[_dpos] = _dep_starter_ct.get(_dpos, 0) + 1
        _deficit_pos = {p for p in ("QB", "RB", "WR", "TE")
                        if _dep_starter_ct.get(p, 0) < _floor_d.get(p, 1)}

        # Re-score each owner's best combo by lineup improvement, then by how many
        # of its starters plug a position the viewer is actually short at.
        scored_bests: List[Tuple[str, List[Dict], float, float, float, int]] = []
        for owner, combo, diff, adj in owner_bests:
            recv_ids_trial = [c["player_id"] for c in combo]
            lineup_gain = _lineup_score(dep_players + recv_ids_trial) - dep_lineup
            need_fill = sum(1 for c in combo
                            if str(c.get("position") or "").upper() in _deficit_pos and _is_starter_tier(c))
            scored_bests.append((owner, combo, diff, adj, lineup_gain, need_fill))
        # Sort: lineup improvement, then needs filled, then value closeness.
        scored_bests.sort(key=lambda x: (-x[4], -x[5], x[2]))
        owner_bests = [(o, c, d, a) for o, c, d, a, _, _ in scored_bests]

        for owner, combo, _diff, _adj in owner_bests[:3]:
            used_owners.add(owner)

            recv_ids    = [c["player_id"] for c in combo]
            new_players = dep_players + recv_ids
            new_lineup  = _lineup_score(new_players)
            net_wpd     = _win_prob(new_lineup, league_avg) - _win_prob(viewer_lineup_val, league_avg)

            # Playoff odds: re-run Monte Carlo with swapped roster when sim state available.
            # Progressive sim phase: only the requested stud's group is simmed;
            # other studs take the analytical branch (their rows are discarded).
            if sim_state and viewer_roster_id is not None and (
                group_key is None or str(stud) == str(group_key)
            ):
                try:
                    from data_building.simulate_playoff_odds import simulate_with_swap as _sim_swap
                    new_po_pct, _ = _sim_swap(
                        sim_state, int(viewer_roster_id), new_players, n_sims=_SUGGESTION_N_SIMS
                    )
                    net_pod = (new_po_pct - current_playoff_pct) / 100.0
                except Exception:
                    net_pod = _playoff_odds(current_wp + net_wpd, num_weeks, num_teams, playoff_spots) \
                              - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)
            else:
                net_pod = _playoff_odds(current_wp + net_wpd, num_weeks, num_teams, playoff_spots) \
                          - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)

            recv_val = sum(c["value"] for c in combo)
            # Partner ships the multi-player package, so their outgoing value is
            # discounted by the depth penalty - the same effective view the trade
            # card shows. This makes the depth return look (correctly) more
            # attractive for them to give up.
            recv_eff = recv_val - _depth_penalty(max(0, len(combo) - 1), _sv, num_teams)
            acpt    = _estimate_acceptance(sval, recv_eff, is_preferred=True)

            pname  = _roster_name(roster_map, owner)
            p_arch = owner_meta.get(owner, {}).get("arch", "")
            ceiling_note = "lineup ceiling rises" if net_wpd >= 0 else "adds depth but trims your ceiling"

            _n_pk = sum(1 for c in combo if c.get("is_pick"))
            _n_pl = len(combo) - _n_pk
            _piece_desc = f"{_n_pl} starter{'s' if _n_pl != 1 else ''}"
            if _n_pk:
                _piece_desc += f" and {_n_pk} pick{'s' if _n_pk != 1 else ''}"

            # Name the filled need when the need discount materially tipped the
            # combo choice toward her thinnest slots.
            _need_clause = ""
            if _adj < _diff * 0.97:
                _need_pos, _need_best = "", 0.0
                for c in combo:
                    if c.get("is_pick"):
                        continue
                    _cp = str(c.get("position") or "").upper()
                    _w = need_w.get(_cp, 0.0)
                    if _w > _need_best:
                        _need_pos, _need_best = _cp, _w
                if _need_pos:
                    _need_clause = f" Fills your thinnest spot: {_need_pos}."

            results.append({
                "player_id":      stud,
                "name":           sname,
                "position":       spos,
                "nfl_team":       values_by_id[stud].get("team", ""),
                "age":            _f(values_by_id[stud].get("age")),
                "value":          round(sval, 1),
                "redraft_value":  round(_f(values_by_id[stud].get("redraft_value")), 1),
                "pos_rank_label": values_by_id[stud].get("pos_rank_label", ""),
                "why":            (f"Spread {sname}'s value into {_piece_desc} from {pname}. "
                                   f"{ceiling_note.capitalize()}, filling multiple holes at once.{_need_clause}"),
                "fit_note":       _fit_note([{"position": spos}],
                                            owner_meta.get(owner, {}).get("need"), None, None),
                "partner_team":   pname,
                "partner_arch":   p_arch,
                # departure cost: impact table (cost of losing this stud alone)
                "win_prob_delta":      round(dep_wpd, 4),
                "playoff_odds_delta":  round(dep_pod, 4),
                # net trade impact: shown on the card (lose stud + gain depth package)
                "net_win_prob_delta":      round(net_wpd, 4),
                "net_playoff_odds_delta":  round(net_pod, 4),
                "acceptance_pct":     acpt,
                "direction":      "distribute",
                "suggested_send": [{
                    "player_id": stud, "name": sname,
                    "position": spos, "value": round(sval, 1),
                }],
                "suggested_receive": [{
                    "player_id": c["player_id"], "name": c["name"],
                    "position": c["position"], "value": round(c["value"], 1),
                } for c in combo],
            })
            if len(results) >= 15:
                break
        if len(results) >= 15:
            break

    _attach_trade_heat(results, season)
    results.sort(key=_suggestion_rank, reverse=True)
    return results


# ── Rebuilding suggestion builder (sell a vet, acquire youth) ─────────────────

def _build_rebuilding(
    viewer_players: List[str],
    values_by_id: Dict[str, Any],
    all_targets: List[Dict[str, Any]],
    league_type: str,
    viewer_lineup_val: float,
    league_avg: float,
    untouchable_ids=None,
    current_wp: float = 0.5,
    num_weeks: int = 14,
    num_teams: int = 10,
    playoff_spots: int = 4,
    picks_by_owner: Optional[Dict[str, List[Dict]]] = None,
    ppg_map: Optional[Dict[str, Any]] = None,
    pos_map: Optional[Dict[str, str]] = None,
    roster_positions: Optional[List[str]] = None,
    sim_state: Optional[Dict] = None,
    current_playoff_pct: float = 0.0,
    viewer_roster_id: Any = None,
    owner_meta: Optional[Dict[str, Dict]] = None,
    group_key: Optional[str] = None,
    season: int = 0,
) -> List[Dict[str, Any]]:
    """
    Rebuild = sell win-now vets for younger assets of similar dynasty value.

    Considers three return types for each vet:
      1. Young player-for-vet swap
      2. Pure draft pick(s) (sell high while the pick cost is real)
      3. Young player + draft pick combo
    Whichever best matches the vet's value wins.
    """
    # League-wide value ladder for effective-value (depth-penalty) math. The
    # partner ships the youth/pick return, so they are the multi-asset side that
    # absorbs the depth penalty.
    _sv = sorted((v for v in (_f(x.get("value")) for x in values_by_id.values()) if v > 0),
                 reverse=True)
    # Sellable vets: at/past positional peak age with real remaining value.
    vets = sorted(
        [p for p in viewer_players
         if values_by_id.get(p, {}).get("position") in SKILL_POS
         and _f(values_by_id[p].get("age")) >= PEAK_AGE.get(
             values_by_id[p].get("position", "WR"), 27) - 1
         and _f(values_by_id[p].get("value")) >= 250
         and (not untouchable_ids or p not in untouchable_ids)],
        key=lambda p: (
            max(0.0, _f(values_by_id[p].get("age"))
                - PEAK_AGE.get(values_by_id[p].get("position", "WR"), 27))
            * _f(values_by_id[p].get("value"))
        ),
        reverse=True,
    )
    if not vets:
        return []

    # Young, ascending rival targets (below positional peak, real value).
    young = sorted(
        [t for t in all_targets
         if t["age"] and t["age"] < PEAK_AGE.get(t["position"], 27)
         and t["value"] >= 150],
        key=lambda t: -t["value"],
    )

    # Flatten rival picks: {owner_rid: [pick_dict, ...]}
    pbo = picks_by_owner or {}

    old_pids = [t["player_id"] for t in young]
    old_vals = _get_30d_values(old_pids) if old_pids else {}

    results: List[Dict[str, Any]] = []
    used_targets: set = set()

    for vet in vets:
        vval  = _f(values_by_id[vet].get("value"))
        vname = values_by_id[vet].get("name", "")
        vpos  = values_by_id[vet].get("position", "")
        # Viewer SENDS the vet and RECEIVES youth/picks. The low end is an
        # underpay against the viewer - keep it tight (≥92%); a small discount
        # is acceptable when selling a declining vet for upside. The high end
        # stays generous since receiving more (youth/pick premium) helps the viewer.
        lo, hi = vval * 0.92, vval * 1.22

        # ── Build candidate receive options ──────────────────────────────
        options: List[Dict] = []  # each: {diff, recv_assets, partner_rid, recv_player_ids}

        # Option A: single young player
        for t in young:
            if t["player_id"] in used_targets or not (lo <= t["value"] <= hi):
                continue
            options.append({
                "diff":          abs(t["value"] - vval),
                "recv_assets":   [t],
                "partner_rid":   t["owner_roster_id"],
                "partner_name":  t["partner_name"],
                "partner_arch":  t["partner_arch"],
                "recv_pids":     [t["player_id"]],
                "primary":       t,  # used for impact-table display and why-text
            })

        # Option B: single pick (any rival)
        for owner_rid, owner_picks in pbo.items():
            for pk in owner_picks:
                if not (lo <= pk["value"] <= hi):
                    continue
                p_meta = {}
                # Look up partner meta from all_targets or owner_meta if available
                for t in all_targets:
                    if t.get("owner_roster_id") == owner_rid:
                        p_meta = {"partner_name": t["partner_name"],
                                  "partner_arch": t["partner_arch"]}
                        break
                options.append({
                    "diff":         abs(pk["value"] - vval),
                    "recv_assets":  [pk],
                    "partner_rid":  owner_rid,
                    "partner_name": p_meta.get("partner_name", f"Team {owner_rid}"),
                    "partner_arch": p_meta.get("partner_arch", ""),
                    "recv_pids":    [],
                    "primary":      None,  # pick-only - no young player to display
                })

        # Option C: young player + pick from same owner
        for t in young:
            if t["player_id"] in used_targets:
                continue
            owner_rid = t["owner_roster_id"]
            for pk in pbo.get(owner_rid, []):
                combo_val = t["value"] + pk["value"]
                if not (lo <= combo_val <= hi):
                    continue
                options.append({
                    "diff":         abs(combo_val - vval),
                    "recv_assets":  [t, pk],
                    "partner_rid":  owner_rid,
                    "partner_name": t["partner_name"],
                    "partner_arch": t["partner_arch"],
                    "recv_pids":    [t["player_id"]],
                    "primary":      t,
                })

        if not options:
            continue

        options.sort(key=lambda x: x["diff"])

        use_ppg = bool(ppg_map and roster_positions)

        def _reb_lineup_score(pids: List[str]) -> float:
            return _compute_lineup_score(
                pids, use_ppg, ppg_map, pos_map, roster_positions, values_by_id, league_type
            )

        # ── Departure stats - computed once per vet, shared by all options ─
        dep_players   = [p for p in viewer_players if p != vet]
        dep_lineup    = _reb_lineup_score(dep_players)
        departure_wpd = _win_prob(dep_lineup, league_avg) - _win_prob(viewer_lineup_val, league_avg)
        dep_wp        = current_wp + departure_wpd
        departure_pod = _playoff_odds(dep_wp, num_weeks, num_teams, playoff_spots) \
                      - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)

        # ── Emit up to 3 suggestions per vet (best options by value diff) ─
        for opt in options[:10]:
            if any(pid in used_targets for pid in opt["recv_pids"]):
                continue

            for pid in opt["recv_pids"]:
                used_targets.add(pid)

            # ── Win-prob for this specific receive package ─────────────────
            if opt["recv_pids"]:
                net_players = dep_players + opt["recv_pids"]
                net_lineup  = _reb_lineup_score(net_players)
                wpd = _win_prob(net_lineup, league_avg) - _win_prob(viewer_lineup_val, league_avg)
            else:
                wpd = departure_wpd  # pick-only: no immediate lineup improvement

            # Playoff odds: re-run Monte Carlo with swapped roster when sim state available.
            # Progressive sim phase: only the requested vet's group is simmed.
            if sim_state and viewer_roster_id is not None and opt["recv_pids"] and (
                group_key is None or str(vet) == str(group_key)
            ):
                try:
                    from data_building.simulate_playoff_odds import simulate_with_swap as _sim_swap
                    new_po_pct, _ = _sim_swap(
                        sim_state, int(viewer_roster_id), net_players, n_sims=_SUGGESTION_N_SIMS
                    )
                    net_pod = (new_po_pct - current_playoff_pct) / 100.0
                except Exception:
                    net_pod = _playoff_odds(current_wp + wpd, num_weeks, num_teams, playoff_spots) \
                              - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)
            else:
                net_pod = _playoff_odds(current_wp + wpd, num_weeks, num_teams, playoff_spots) \
                          - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)

            recv_total = sum(a.get("value", 0) for a in opt["recv_assets"])
            is_pref    = opt["partner_arch"] == COMPLEMENT.get("rebuilding", "")
            # Partner sends the multi-asset youth/pick return, so discount it by
            # the depth penalty (effective value) for the acceptance estimate.
            recv_eff   = recv_total - _depth_penalty(
                max(0, len(opt["recv_assets"]) - 1), _sv, num_teams)
            acpt       = _estimate_acceptance(vval, recv_eff, is_preferred=is_pref)

            # ── Display / why text ─────────────────────────────────────────
            primary = opt["primary"]
            if primary:
                tp  = _trend_pct(primary["player_id"], primary["value"], old_vals, values_by_id)
                primary["win_prob_delta"] = departure_wpd
                why = _build_why(primary, "rebuilding", tp, wpd)
                display_pid  = primary["player_id"]
                display_name = primary["name"]
                display_pos  = primary["position"]
                display_age  = primary.get("age", 0)
                display_val  = round(primary["value"], 1)
                display_rdft = round(primary.get("redraft_value", 0), 1)
                display_rank = primary.get("pos_rank_label", "")
            else:
                pk = opt["recv_assets"][0]
                why = (f"Sell {vname} while value is high - receive {pk['name']} "
                       f"from {opt['partner_name']}.")
                display_pid  = pk["player_id"]
                display_name = pk["name"]
                display_pos  = "PICK"
                display_age  = 0
                display_val  = round(pk["value"], 1)
                display_rdft = 0.0
                display_rank = ""

            # ── Build suggested_receive ────────────────────────────────────
            suggested_receive = []
            for a in opt["recv_assets"]:
                if a.get("is_pick"):
                    parts = a["player_id"].split("_")  # pick_YYYY_R
                    suggested_receive.append({
                        "player_id":   a["player_id"],
                        "name":        a["name"],
                        "position":    "PICK",
                        "value":       round(a["value"], 1),
                        "is_pick":     True,
                        "pick_season": parts[1] if len(parts) > 1 else "",
                        "pick_round":  int(parts[2]) if len(parts) > 2 else 1,
                    })
                else:
                    suggested_receive.append({
                        "player_id": a["player_id"],
                        "name":      a["name"],
                        "position":  a["position"],
                        "value":     round(a["value"], 1),
                    })

            results.append({
                "player_id":      display_pid,
                "name":           display_name,
                "position":       display_pos,
                "nfl_team":       primary["team"] if primary else "",
                "age":            display_age,
                "value":          display_val,
                "redraft_value":  display_rdft,
                "pos_rank_label": display_rank,
                "why":            why,
                "fit_note":       _fit_note(
                    [{"position": vpos}],
                    (owner_meta or {}).get(str(opt.get("partner_rid")), {}).get("need"),
                    None, None),
                "partner_team":   opt["partner_name"],
                "partner_arch":   opt["partner_arch"],
                "win_prob_delta":         round(departure_wpd, 4),
                "net_win_prob_delta":     round(wpd, 4),
                "playoff_odds_delta":     round(departure_pod, 4),
                "net_playoff_odds_delta": round(net_pod, 4),
                "acceptance_pct":         acpt,
                "direction":              "acquire",
                "suggested_send": [{
                    "player_id": vet, "name": vname,
                    "position": vpos, "value": round(vval, 1),
                }],
                "suggested_receive": suggested_receive,
            })
            if len(results) >= 15:
                break

        if len(results) >= 15:
            break

    _attach_trade_heat(results, season)
    results.sort(key=_suggestion_rank, reverse=True)
    return results


# ── Main entry point ──────────────────────────────────────────────────────────

# ── Progressive loading (slate / per-group sim phases) ─────────────────────
# The Strategy view loads progressively so trade cards render immediately:
#   phase="slate": the analytical pipeline only (no Monte Carlo). Rows whose
#     headline numbers depend on the sim are marked sim_pending with the
#     sim-derived fields set to None - never an analytical estimate dressed
#     up as a sim result.
#   phase="sim":   the requested group's sim numbers filled off the cached
#     slate (see _sim_rows_from_slate): the analytical walk already ran in
#     the slate phase, so only the group's overlay sims remain. Any input
#     the fill cannot reproduce exactly falls back to the historical gated
#     pipeline re-run, so the numbers are the same either way.
_TARGET_SIM_CACHE: Dict[tuple, Any] = {}
_TARGET_SIM_CACHE_MAX = 256


def _acquire_sim_state(
    ctx: Optional[Dict[str, Any]],
    platform: str,
    league_id: str,
    season: int,
    viewer_roster_id: Any,
) -> Tuple[Any, Dict, Dict, Dict, List, float]:
    """Sim-state acquisition shared by the pipeline and the slate fill.

    Returns (sim_state, base_odds, ppg_map, pos_map, roster_positions,
    current_playoff_pct). This is the pipeline's historical acquisition
    logic verbatim: per-league cache guarded by a published-schedule
    freshness check, cold builds serialized per league, and an analytical
    build_ppg_map fallback whenever the sim build is unavailable.
    """
    sim_state: Optional[Dict] = None
    base_odds: Dict = {}
    current_playoff_pct: float = 0.0
    ppg_map: Dict[str, Any] = {}
    pos_map: Dict[str, str] = {}
    roster_positions: List[str] = (ctx or {}).get("roster_positions") or []
    _cache_key = f"{platform}:{league_id}:{season}"
    try:
        from data_building.simulate_playoff_odds import (
            build_sim_state as _build_sim_state,
            run_base_simulation as _run_base_sim,
            build_ppg_map as _build_ppg_map,
            playoff_schedule_sig as _playoff_schedule_sig,
        )
        # Compare published-schedule fingerprint on hit so trade-suggestion
        # odds switch off the round-robin fallback the moment the real slate
        # is posted (same key shape as before for invalidate / tests).
        try:
            _sched_sig = _playoff_schedule_sig(ctx, platform)
        except Exception:
            _sched_sig = "fallback"
        _cached = _SIM_CACHE.get(_cache_key)
        if (
            _cached
            and (_time.time() - _cached["ts"]) < _SIM_CACHE_TTL
            and _cached.get("sched_sig", "fallback") == _sched_sig
        ):
            sim_state = _cached["sim_state"]
            base_odds = _cached["base_odds"]
            log.debug("[archetype] sim cache hit for %s", _cache_key)
        else:
            # Serialize the cold build so overlapping requests (rapid chip
            # switching) don't each run the base sim. Re-check the cache
            # inside the lock - the request we waited on may have just
            # filled it.
            with _sim_lock_for(_cache_key):
                _cached = _SIM_CACHE.get(_cache_key)
                if (
                    _cached
                    and (_time.time() - _cached["ts"]) < _SIM_CACHE_TTL
                    and _cached.get("sched_sig", "fallback") == _sched_sig
                ):
                    sim_state = _cached["sim_state"]
                    base_odds = _cached["base_odds"]
                    log.debug("[archetype] sim cache hit (post-lock) for %s", _cache_key)
                else:
                    sim_state = _build_sim_state(ctx, platform=platform)
                    base_odds = _run_base_sim(sim_state, n_sims=_SUGGESTION_N_SIMS) if sim_state else {}
                    _SIM_CACHE[_cache_key] = {
                        "sim_state": sim_state,
                        "base_odds": base_odds,
                        "ts": _time.time(),
                        "sched_sig": _sched_sig,
                    }
                    _prune_sim_cache()
                    log.debug("[archetype] sim cache miss, built fresh for %s", _cache_key)
        if sim_state:
            ppg_map = sim_state["ppg_map"]
            pos_map = sim_state["pos_map"]
            roster_positions = sim_state["roster_positions"]
            vid = int(viewer_roster_id) if str(viewer_roster_id).isdigit() else viewer_roster_id
            current_playoff_pct = base_odds.get(vid, 0.0)
            log.debug("[archetype] viewer playoff_pct=%.1f", current_playoff_pct)
        else:
            ppg_map, pos_map = _build_ppg_map(ctx)
    except Exception as exc:
        log.debug("[archetype] sim state unavailable, using analytical model: %s", exc)
        try:
            from data_building.simulate_playoff_odds import build_ppg_map as _build_ppg_map
            ppg_map, pos_map = _build_ppg_map(ctx)
        except Exception:
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    # Playoff weeks: make-odds are settled, not simulated. Once the
    # current week reaches playoff_week_start there are no regular-
    # season games left for the base sim to run, and its output for a
    # team that IS in the field came back 0.0 (Dec 24, league 92916:
    # the Trade page header read "PO 0.0%" during a semifinal). A
    # playoff seed inside the field made the playoffs: 100.0. Outside
    # the field: 0.0. Only the settled read overrides the sim; an
    # unresolvable seed leaves the sim value untouched.
    try:
        _po_settings = {}
        for _src in ((ctx or {}).get("league_settings"),
                     (ctx or {}).get("settings"),
                     (ctx or {}).get("_league_rules")):
            if isinstance(_src, dict):
                _po_settings.update(_src)
        _po_pws = int(_po_settings.get("playoff_week_start") or 0)
        _po_cur = int((ctx or {}).get("current_week")
                      or (ctx or {}).get("week") or 0)
        if _po_pws and _po_cur >= _po_pws:
            _po_teams = int(_po_settings.get("playoff_teams") or 6)
            _po_seed = _seed(
                (ctx or {}).get("standings_map") or {},
                viewer_roster_id, 0)
            if _po_seed:
                current_playoff_pct = (
                    100.0 if _po_seed <= _po_teams else 0.0)
    except Exception:
        pass
    return sim_state, base_odds, ppg_map, pos_map, roster_positions, current_playoff_pct


def _fill_stash(
    values_by_id: Dict[str, Any],
    viewer_players: List[str],
    rows: Optional[List[Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Trimmed value/position projection the slate fill needs.

    The sim phase used to re-derive lineup values from a full pipeline
    re-run; the fill only ever scores rosters drawn from the viewer's own
    players plus the slate rows' targets and package pieces, so exactly
    those players' (value, redraft_value, position) triples are stashed on
    the slate entry. _optimal_lineup_value reads only these three fields.
    """
    pids = {str(p) for p in viewer_players}
    for r in rows or []:
        if r.get("player_id"):
            pids.add(str(r["player_id"]))
        for a in (r.get("suggested_send") or []) + (r.get("suggested_receive") or []):
            if a.get("player_id") and not a.get("is_pick"):
                pids.add(str(a["player_id"]))
    out: Dict[str, Dict[str, Any]] = {}
    for pid in pids:
        info = values_by_id.get(pid) or {}
        out[pid] = {
            "value": _f(info.get("value")),
            "redraft_value": _f(info.get("redraft_value")),
            "position": str(info.get("position") or ""),
        }
    return out


def _row_group_key(row: Dict[str, Any], archetype: str) -> str:
    """The progressive-loading group a suggestion row belongs to.

    Acquire/distribute rows group by their headline player; rebuilding rows
    group by the vet being sold (several display players share one vet).
    """
    if (archetype or "").lower() == "rebuilding":
        send = row.get("suggested_send") or []
        if send and send[0].get("player_id"):
            return str(send[0]["player_id"])
    return str(row.get("player_id") or "")


def _row_needs_sim(row: Dict[str, Any], archetype: str) -> bool:
    """Whether the full pipeline runs a Monte Carlo swap for this row."""
    if (archetype or "").lower() == "rebuilding":
        # Pick-only returns are never simmed (no lineup change to simulate).
        return any(
            not a.get("is_pick") and str(a.get("position") or "") != "PICK"
            for a in (row.get("suggested_receive") or [])
        )
    return True


def _sim_delta_fields(archetype: str) -> Tuple[str, ...]:
    """Row fields whose final values only exist once the sim phase has run.

    Acquire rows sim all four deltas directly. The sell builders compute
    their win deltas analytically, but against a league average whose basis
    changes once sim state exists, and their playoff deltas are sim-derived;
    all four are provisional until the group's sim lands.
    """
    return (
        "win_prob_delta", "playoff_odds_delta",
        "net_win_prob_delta", "net_playoff_odds_delta",
    )


def get_archetype_suggestions(
    archetype: str,
    platform: str,
    league_id: str,
    season: int,
    viewer_roster_id: str,
    league_type: str = "1qb",
    league_size: int = 10,
    ctx: Optional[Dict[str, Any]] = None,
    untouchable_ids: Optional[set] = None,
    phase: str = "full",
    group_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Cached wrapper around the archetype pipeline.

    The result is memoized per exact request so the common interactions -
    switching archetype chips and back, re-selecting a strategy, reopening the
    tab - skip the whole (expensive) Monte Carlo pipeline and return instantly.

    phase="full" (default) is the original one-shot behavior. phase="slate"
    and phase="sim" power the Strategy view's progressive loading; see the
    section comment above.
    """
    _score_ctx = ctx if (ctx or {}).get("platform") else {**(ctx or {}), "platform": platform}
    _key = (
        platform, str(league_id), int(season), str(viewer_roster_id),
        (archetype or "").lower().strip(), (league_type or "").lower(), int(league_size),
        ctx_scoring_type(_score_ctx),
        tuple(sorted(str(x) for x in untouchable_ids)) if untouchable_ids else (),
        _roster_fingerprint(ctx),
    )
    phase = (phase or "full").lower()

    if phase == "slate":
        result = _get_archetype_suggestions_impl(
            archetype=archetype, platform=platform, league_id=league_id, season=season,
            viewer_roster_id=viewer_roster_id, league_type=league_type,
            league_size=league_size, ctx=ctx, untouchable_ids=untouchable_ids,
            defer_sims=True,
        )
        result.pop("_sim_available", None)
        result.pop("_all_group_keys", None)
        _impact_rosters = result.pop("_impact_rosters", None) or {}
        _fill_values = result.pop("_fill_values", None) or {}
        rows = result.get("suggestions") or []
        # Deep-copy BEFORE the pending pass below nulls the sim-derived
        # fields on the live rows: the slate cache keeps the analytical
        # values so the sim phase can fill from them (see _sim_rows_from_slate).
        _cached_rows = copy.deepcopy(rows)
        groups: List[str] = []
        for r in rows:
            gk = _row_group_key(r, archetype)
            r["group_key"] = gk
            if gk and gk not in groups:
                groups.append(gk)
            if _row_needs_sim(r, archetype):
                r["sim_pending"] = True
                r["rank"] = None
                for f in _sim_delta_fields(archetype):
                    r[f] = None
            else:
                r["sim_pending"] = False
                r["rank"] = _suggestion_rank(r)
        # Store the analytical slate for phase=sim reuse (see below).
        if len(_SLATE_CACHE) >= _SLATE_CACHE_MAX:
            _oldest = min(_SLATE_CACHE, key=lambda k: _SLATE_CACHE[k]["ts"])
            _SLATE_CACHE.pop(_oldest, None)
        _SLATE_CACHE[_key] = {
            "rows": _cached_rows, "groups": groups, "ts": _time.time(),
            "impact_rosters": _impact_rosters, "fill_values": _fill_values,
        }
        return {
            "suggestions": rows,
            "current_playoff_pct": None,
            "phase": "slate",
            "groups": groups,
        }

    if phase == "sim":
        gk = str(group_key or "")
        ckey = (_key, gk)
        _hit = _TARGET_SIM_CACHE.get(ckey)
        if _hit is not None and (_time.time() - _hit["ts"]) < _RESULT_CACHE_TTL:
            return _hit["result"]
        # Fast path: fill the group's sim numbers off the cached slate
        # instead of re-running the whole pipeline. The slate entry is
        # keyed by the exact request fingerprint (rosters included) and is
        # only honored inside the result-cache TTL; the fill is
        # all-or-nothing and returns None whenever an input it needs is
        # unavailable, in which case the historical gated re-run below
        # produces the numbers exactly as before.
        _slate = _SLATE_CACHE.get(_key)
        if _slate is not None and (_time.time() - _slate["ts"]) < _RESULT_CACHE_TTL:
            _filled = _sim_rows_from_slate(
                _slate, archetype=archetype, platform=platform,
                league_id=league_id, season=season,
                viewer_roster_id=viewer_roster_id, league_type=league_type,
                league_size=league_size, ctx=ctx, group_key=gk,
            )
            if _filled is not None:
                out, sim_ok = _filled
                if sim_ok:
                    if len(_TARGET_SIM_CACHE) >= _TARGET_SIM_CACHE_MAX:
                        _oldest = min(_TARGET_SIM_CACHE, key=lambda k: _TARGET_SIM_CACHE[k]["ts"])
                        _TARGET_SIM_CACHE.pop(_oldest, None)
                    _TARGET_SIM_CACHE[ckey] = {"result": out, "ts": _time.time()}
                return out
        result = _get_archetype_suggestions_impl(
            archetype=archetype, platform=platform, league_id=league_id, season=season,
            viewer_roster_id=viewer_roster_id, league_type=league_type,
            league_size=league_size, ctx=ctx, untouchable_ids=untouchable_ids,
            group_key=gk, force_analytical_slate=True,
        )
        sim_ok = bool(result.pop("_sim_available", False))
        slate_groups = result.pop("_all_group_keys", None) or []
        result.pop("_impact_rosters", None)
        result.pop("_fill_values", None)
        rows = []
        for r in (result.get("suggestions") or []):
            if _row_group_key(r, archetype) == gk:
                r["group_key"] = gk
                r["rank"] = _suggestion_rank(r)
                rows.append(r)
        out = {
            "suggestions": rows,
            "current_playoff_pct": result.get("current_playoff_pct"),
            "phase": "sim",
            "group_key": gk,
            "slate_groups": slate_groups,
        }
        # Only cache walks that actually had sim state: an analytical-only
        # walk (sim build failed) must not freeze degraded numbers as final.
        if sim_ok:
            if len(_TARGET_SIM_CACHE) >= _TARGET_SIM_CACHE_MAX:
                _oldest = min(_TARGET_SIM_CACHE, key=lambda k: _TARGET_SIM_CACHE[k]["ts"])
                _TARGET_SIM_CACHE.pop(_oldest, None)
            _TARGET_SIM_CACHE[ckey] = {"result": out, "ts": _time.time()}
        return out

    _hit = _RESULT_CACHE.get(_key)
    if _hit is not None and (_time.time() - _hit["ts"]) < _RESULT_CACHE_TTL:
        return _hit["result"]

    result = _get_archetype_suggestions_impl(
        archetype=archetype, platform=platform, league_id=league_id, season=season,
        viewer_roster_id=viewer_roster_id, league_type=league_type,
        league_size=league_size, ctx=ctx, untouchable_ids=untouchable_ids,
    )
    result.pop("_sim_available", None)
    result.pop("_all_group_keys", None)
    result.pop("_impact_rosters", None)
    result.pop("_fill_values", None)

    # Only cache real, non-empty results - never lock in a transient empty
    # (e.g. a cold ctx or a failed sim build) for the full TTL.
    if isinstance(result, dict) and result.get("suggestions"):
        if len(_RESULT_CACHE) >= _RESULT_CACHE_MAX:
            _oldest = min(_RESULT_CACHE, key=lambda k: _RESULT_CACHE[k]["ts"])
            _RESULT_CACHE.pop(_oldest, None)
        _RESULT_CACHE[_key] = {"result": result, "ts": _time.time()}
    return result


def _sim_rows_from_slate(
    slate_entry: Dict[str, Any],
    *,
    archetype: str,
    platform: str,
    league_id: str,
    season: int,
    viewer_roster_id: Any,
    league_type: str,
    league_size: int,
    ctx: Optional[Dict[str, Any]],
    group_key: str,
) -> Optional[Tuple[Dict[str, Any], bool]]:
    """Fill one group's sim numbers off the cached analytical slate.

    Returns (out, sim_ok) in the phase="sim" response shape, or None when
    any input the pipeline re-run would use is unavailable — the caller
    then runs the pipeline exactly as before. All-or-nothing: a partially
    filled group is never served.

    Parity contract (pinned by tests/test_archetype_progressive.py): the
    filled rows equal the gated pipeline re-run's rows field for field.
    The slate rows were produced by that same walk on the analytical
    basis; what remains is exactly the work the builders gate on sim
    state — recompute the delta fields against the sim-basis league
    average and run the group's overlay swaps, whose rosters are pure
    functions of the cached rows (acquire impact rosters are stashed at
    slate time because their drop choice reads the full value table).
    """
    try:
        arch = (archetype or "").lower().strip()
        if arch not in ("contending", "consolidate", "distribute", "rebuilding"):
            return None
        groups = list(slate_entry.get("groups") or [])
        if group_key not in groups:
            return None
        rows = [
            r for r in copy.deepcopy(slate_entry.get("rows") or [])
            if _row_group_key(r, arch) == group_key
        ]
        if not rows:
            return None
        ctx = ctx or {}
        rosters = ctx.get("rosters") or []
        viewer_players: List[str] = []
        for r in rosters:
            if str(r.get("roster_id")) == str(viewer_roster_id):
                viewer_players = [str(p) for p in (r.get("players") or [])]
                break
        if not viewer_players:
            return None
        fill_values = slate_entry.get("fill_values") or {}

        (sim_state, _base_odds, ppg_map, pos_map, roster_positions,
         current_playoff_pct) = _acquire_sim_state(
            ctx, platform, league_id, season, viewer_roster_id)

        if sim_state is None:
            # No sim state: a pipeline re-run would return these same
            # analytical rows (same basis, same fingerprint) with a 0.0
            # current pct, so serve the cached group directly.
            for r in rows:
                r["group_key"] = group_key
                r["rank"] = _suggestion_rank(r)
            return ({
                "suggestions": rows,
                "current_playoff_pct": 0.0,
                "phase": "sim",
                "group_key": group_key,
                "slate_groups": groups,
            }, False)

        # The builders call int(viewer_roster_id) inside their sim gates;
        # for a non-numeric id they degrade to analytical-on-sim-basis
        # numbers the cached slate does not carry. Fall back instead.
        if not str(viewer_roster_id).isdigit():
            return None
        _vid_int = int(viewer_roster_id)

        def _lval(pids: List[str]) -> float:
            if ppg_map and roster_positions:
                return _ppg_lineup(pids, ppg_map, pos_map, roster_positions)
            return _optimal_lineup_value(pids, fill_values, league_type, use_redraft=True)

        def _lineup(pids: List[str]) -> float:
            return _compute_lineup_score(
                pids, bool(ppg_map and roster_positions), ppg_map, pos_map,
                roster_positions, fill_values, league_type)

        league_avg = sum(t["avg"] for t in sim_state["teams"]) / max(1, len(sim_state["teams"]))
        viewer_lineup_val = _lval(viewer_players)
        current_wp = _win_prob(viewer_lineup_val, league_avg)
        settings = ctx.get("settings") or {}
        num_weeks = max(10, int(settings.get("playoff_week_start", 15)) - 1)
        num_teams = max(len(rosters), league_size, 8)
        playoff_spots = max(4, round(num_teams * 0.4))
        _sim_wp_base = current_wp
        _cur_week_avg = _viewer_remaining_week_avg(sim_state, _vid_int)
        if _cur_week_avg:
            _sim_wp_base = _win_prob(_cur_week_avg, league_avg)

        from data_building.simulate_playoff_odds import simulate_with_swap as _sim_swap
        _swap_memo: Dict[frozenset, Tuple[float, float]] = {}

        def _swap(pids: List[str]) -> Tuple[float, float]:
            _k = frozenset(pids)
            if _k not in _swap_memo:
                _swap_memo[_k] = _sim_swap(
                    sim_state, _vid_int, list(pids), n_sims=_SUGGESTION_N_SIMS)
            return _swap_memo[_k]

        out_rows: List[Dict[str, Any]] = []
        if arch in ("contending", "consolidate"):
            impact_rosters = slate_entry.get("impact_rosters") or {}
            for r in rows:
                pid = str(r.get("player_id"))
                new_pids = impact_rosters.get(pid)
                if new_pids is None:
                    return None
                new_po_pct, new_avg = _swap(new_pids)
                pod = (new_po_pct - current_playoff_pct) / 100.0
                wpd = _win_prob(new_avg, league_avg) - _sim_wp_base
                pkg_pids = {
                    str(a.get("player_id"))
                    for a in (r.get("suggested_send") or []) if not a.get("is_pick")
                }
                net_roster = [p for p in viewer_players if p not in pkg_pids] + [pid]
                net_po_pct, net_avg = _swap(net_roster)
                net_pod = (net_po_pct - current_playoff_pct) / 100.0
                net_wpd = _win_prob(net_avg, league_avg) - _sim_wp_base
                # Mirror the pipeline's consolidate sim filter exactly.
                if arch == "consolidate" and net_wpd < -0.005 and net_pod < 0:
                    continue
                r["win_prob_delta"] = round(wpd, 4)
                r["playoff_odds_delta"] = round(pod, 4)
                r["net_win_prob_delta"] = round(net_wpd, 4)
                r["net_playoff_odds_delta"] = round(net_pod, 4)
                out_rows.append(r)
        elif arch == "distribute":
            for r in rows:
                stud = str((r.get("suggested_send") or [{}])[0].get("player_id"))
                dep_players = [p for p in viewer_players if p != stud]
                dep_wpd = (
                    _win_prob(_lineup(dep_players), league_avg)
                    - _win_prob(viewer_lineup_val, league_avg)
                )
                dep_pod = (
                    _playoff_odds(current_wp + dep_wpd, num_weeks, num_teams, playoff_spots)
                    - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)
                )
                recv_ids = [
                    str(a.get("player_id")) for a in (r.get("suggested_receive") or [])
                ]
                new_players = dep_players + recv_ids
                net_wpd = (
                    _win_prob(_lineup(new_players), league_avg)
                    - _win_prob(viewer_lineup_val, league_avg)
                )
                new_po_pct, _new_avg = _swap(new_players)
                net_pod = (new_po_pct - current_playoff_pct) / 100.0
                # The builder bakes the ceiling clause into `why` from the
                # sign of its sim-basis net_wpd; the cached row's clause
                # came from the analytical sign. Re-derive it when the
                # sign flips so the sentence matches a full re-run.
                if r.get("why") and (net_wpd >= 0) != ((r.get("net_win_prob_delta") or 0) >= 0):
                    if net_wpd >= 0:
                        r["why"] = r["why"].replace(
                            "Adds depth but trims your ceiling", "Lineup ceiling rises")
                    else:
                        r["why"] = r["why"].replace(
                            "Lineup ceiling rises", "Adds depth but trims your ceiling")
                r["win_prob_delta"] = round(dep_wpd, 4)
                r["playoff_odds_delta"] = round(dep_pod, 4)
                r["net_win_prob_delta"] = round(net_wpd, 4)
                r["net_playoff_odds_delta"] = round(net_pod, 4)
                out_rows.append(r)
        else:  # rebuilding
            for r in rows:
                vet = str((r.get("suggested_send") or [{}])[0].get("player_id"))
                dep_players = [p for p in viewer_players if p != vet]
                dep_wpd = (
                    _win_prob(_lineup(dep_players), league_avg)
                    - _win_prob(viewer_lineup_val, league_avg)
                )
                dep_pod = (
                    _playoff_odds(current_wp + dep_wpd, num_weeks, num_teams, playoff_spots)
                    - _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)
                )
                recv_pids = [
                    str(a.get("player_id"))
                    for a in (r.get("suggested_receive") or []) if not a.get("is_pick")
                ]
                if recv_pids:
                    net_players = dep_players + recv_pids
                    net_wpd = (
                        _win_prob(_lineup(net_players), league_avg)
                        - _win_prob(viewer_lineup_val, league_avg)
                    )
                    new_po_pct, _new_avg = _swap(net_players)
                    net_pod = (new_po_pct - current_playoff_pct) / 100.0
                    r["net_win_prob_delta"] = round(net_wpd, 4)
                    r["net_playoff_odds_delta"] = round(net_pod, 4)
                else:
                    # Pick-only return: the builder reports the bare
                    # departure deltas as the net deltas.
                    r["net_win_prob_delta"] = round(dep_wpd, 4)
                    r["net_playoff_odds_delta"] = round(dep_pod, 4)
                r["win_prob_delta"] = round(dep_wpd, 4)
                r["playoff_odds_delta"] = round(dep_pod, 4)
                out_rows.append(r)

        # The builders finish with a global sort by _suggestion_rank over
        # the sim-filled fields, and the wrapper's group filter preserves
        # that order — so re-sort the filled group the same way (stable:
        # exact rank ties keep slate order).
        out_rows.sort(key=_suggestion_rank, reverse=True)
        for r in out_rows:
            r["group_key"] = group_key
            r["rank"] = _suggestion_rank(r)
        return ({
            "suggestions": out_rows,
            "current_playoff_pct": round(current_playoff_pct, 1),
            "phase": "sim",
            "group_key": group_key,
            "slate_groups": groups,
        }, True)
    except Exception:
        log.debug("[archetype] slate fill failed; falling back to pipeline", exc_info=True)
        return None


def _get_archetype_suggestions_impl(
    archetype: str,
    platform: str,
    league_id: str,
    season: int,
    viewer_roster_id: str,
    league_type: str = "1qb",
    league_size: int = 10,
    ctx: Optional[Dict[str, Any]] = None,
    untouchable_ids: Optional[set] = None,
    defer_sims: bool = False,
    group_key: Optional[str] = None,
    force_analytical_slate: bool = False,
) -> Dict[str, Any]:
    """
    Returns up to 5 archetype-targeted trade suggestions.
    Gracefully degrades when DB or league context is unavailable.

    The caller (API endpoint) should pass `ctx` from get_league_ctx_from_cache.
    A lazy fallback import is used only if ctx is not supplied.
    """
    archetype = archetype.lower().strip()

    # ── League context ────────────────────────────────────────────────────────
    if ctx is None:
        try:
            # Lazy, runtime-only import: this engine is itself imported lazily
            # from the request handler, so app.py is fully initialized by now.
            from app import get_league_ctx_from_cache
            ctx = get_league_ctx_from_cache(platform=platform, league_id=league_id, season=season) or {}
        except Exception as exc:
            log.warning("[archetype] ctx load failed: %s", exc)
            ctx = {}
    ctx = ctx or {}

    rosters         = ctx.get("rosters") or []
    roster_map      = ctx.get("roster_map") or {}
    standings_map   = ctx.get("standings_map") or {}
    model_tbl       = ctx.get("model_value_table") or []
    # Redraft/keeper leagues cannot trade draft picks. Sleeper still synthesizes
    # future-pick rows for every league, so drop them here the same way Teams
    # and the trade-eval analyst already do.
    picks_by_roster = _tradable_picks_by_roster(ctx, platform)

    num_teams     = max(len(rosters), league_size, 8)

    # Build pick-slot map using the existing app.py logic (roster_id → draft slot)
    slot_map: Dict[int, int] = {}
    try:
        from app import build_historical_pick_slot_map
        slot_map = build_historical_pick_slot_map(
            platform=platform,
            root_league_id=league_id,
            current_season=season,
            source_season=season - 1,
        ) or {}
    except Exception as exc:
        log.debug("[archetype] pick slot map skipped: %s", exc)
    playoff_spots = max(4, round(num_teams * 0.4))

    # Format truth comes from the league itself, never only from the
    # caller's toggle (iteration 5). The Trade Hub's league_type is a
    # client-side switch defaulting to "1qb"; served that way for a
    # Superflex league, every layer downstream mispriced the format:
    # QB values deflated to 1QB, the shared gate's requirements
    # carried a one-QB floor, and the Superflex QB2 protections never
    # engaged, so Kyren Williams headlined five of seven suggestions
    # and no Caleb Williams package could form. When the ctx's own
    # roster positions say Superflex, the format IS Superflex
    # regardless of the requested spelling.
    try:
        from utils.lineup_slots import is_superflex_lineup as _is_sf_lineup
        if _is_sf_lineup(ctx.get("roster_positions") or []):
            league_type = "sf"
    except Exception:
        pass

    # ── Build values_by_id ────────────────────────────────────────────────────
    # ``value`` is the column packages are matched on. In redraft it must be
    # current-season production, not dynasty -- otherwise a high-dynasty rookie
    # is offered as "fair" for a win-now veteran the calculator prices 5× higher.
    is_sf = league_type == "sf"
    score_ctx = ctx if ctx.get("platform") else {**ctx, "platform": platform}
    is_redraft = ctx_scoring_type(score_ctx) == "redraft"

    values_by_id: Dict[str, Any] = {}
    for p in model_tbl:
        pid = str(p.get("id") or "")
        if not pid:
            continue
        pos = str(p.get("position") or "").upper()
        match_val, rdft_val = _asset_values(p, is_sf=is_sf, is_redraft=is_redraft)
        values_by_id[pid] = {
            "name":           p.get("name", ""),
            "position":       pos,
            "team":           p.get("team", ""),
            "age":            p.get("age"),
            "value":          match_val,
            "redraft_value":  rdft_val,
            "pos_rank_label": p.get("pos_rank_label") or "",
            "rank_change_7d": p.get("rank_change_7d"),
        }

    # Augment with calibrated values + redraft from DB
    try:
        from dashboard_services.player_value_history import load_current_values_from_db
        for p in (load_current_values_from_db() or []):
            pid = str(p.get("id") or "")
            if not pid:
                continue
            match_val, rdft_val = _asset_values(p, is_sf=is_sf, is_redraft=is_redraft)
            if pid in values_by_id:
                values_by_id[pid]["value"]          = match_val
                values_by_id[pid]["redraft_value"]  = rdft_val
                values_by_id[pid]["rank_change_7d"] = p.get("rank_change_7d")
            else:
                pos = str(p.get("position") or "").upper()
                values_by_id[pid] = {
                    "name":           p.get("name", ""),
                    "position":       pos,
                    "team":           p.get("team", ""),
                    "age":            p.get("age"),
                    "value":          match_val,
                    "redraft_value":  rdft_val,
                    "pos_rank_label": p.get("pos_rank_label") or "",
                    "rank_change_7d": p.get("rank_change_7d"),
                }
    except Exception as exc:
        log.debug("[archetype] DB value augment skipped: %s", exc)

    # ── Viewer roster ──────────────────────────────────────────────────────────
    viewer_players: List[str] = []
    for r in rosters:
        if str(r.get("roster_id")) == str(viewer_roster_id):
            viewer_players = [str(p) for p in (r.get("players") or [])]
            break

    # ── Build simulation state (same logic as playoff odds simulator) ─────────
    # Handles preseason (pure FP projections) and in-season (blended) automatically.
    # Sim state + base odds are cached per league for 5 minutes so switching
    # between archetype chips feels instant.
    sim_state: Optional[Dict] = None
    current_playoff_pct: float = 0.0  # viewer's current playoff % (0–100)
    ppg_map:  Dict[str, Any] = {}
    pos_map:  Dict[str, str] = {}
    roster_positions: List[str] = ctx.get("roster_positions") or []
    if defer_sims:
        # Slate phase (progressive loading): skip the Monte Carlo build
        # entirely. The ppg fallback feeds the analytical slate below; the
        # per-group sim phase fills sims off the cached slate.
        try:
            from data_building.simulate_playoff_odds import build_ppg_map as _build_ppg_map
            ppg_map, pos_map = _build_ppg_map(ctx)
        except Exception:
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    else:
        (sim_state, _base_odds, ppg_map, pos_map, roster_positions,
         current_playoff_pct) = _acquire_sim_state(
            ctx, platform, league_id, season, viewer_roster_id)

    def _lval(pids: List[str]) -> float:
        if ppg_map and roster_positions:
            return _ppg_lineup(pids, ppg_map, pos_map, roster_positions)
        return _optimal_lineup_value(pids, values_by_id, league_type, use_redraft=True)

    viewer_lineup_val = _lval(viewer_players)

    def _impact_roster(pid: str, pos: str) -> List[str]:
        """The hypothetical roster if the viewer acquires this target: add it and
        drop the weakest same-position player (by PPG when available, else value)."""
        same = [p for p in viewer_players
                if str(values_by_id.get(p, {}).get("position") or "").upper() == pos]
        if not same:
            return viewer_players + [pid]
        if ppg_map and roster_positions:
            drop = min(same, key=lambda p: (ppg_map.get(str(p)) or {}).get("ppg", 0))
        else:
            drop = min(same, key=lambda p: _f(values_by_id.get(p, {}).get("value")))
        return [p for p in viewer_players if p != drop] + [pid]

    # Count viewer's skill-position players per position (used by distribute)
    viewer_pos_counts: Dict[str, int] = {}
    for pid in viewer_players:
        pos = str(values_by_id.get(pid, {}).get("position") or "").upper()
        if pos in SKILL_POS:
            viewer_pos_counts[pos] = viewer_pos_counts.get(pos, 0) + 1

    # League-average lineup value (PPG-based, matching playoff odds simulator)
    if sim_state:
        # Use the simulator's own team avgs so league_avg matches the simulation baseline
        league_avg = sum(t["avg"] for t in sim_state["teams"]) / max(1, len(sim_state["teams"]))
    else:
        lineup_vals = [_lval([str(p) for p in (r.get("players") or [])]) for r in rosters]
        league_avg = sum(lineup_vals) / max(1, len(lineup_vals)) if lineup_vals else viewer_lineup_val

    settings  = ctx.get("settings") or {}
    num_weeks = max(10, int(settings.get("playoff_week_start", 15)) - 1)

    current_wp = _win_prob(viewer_lineup_val, league_avg)
    current_po = current_playoff_pct / 100.0  # use sim-based odds when available

    # Slate selection basis. Candidate scoring ranks targets with the
    # analytical (lineup-value) league average; when sim state exists the
    # headline league_avg above switches to the simulator's team averages,
    # which silently re-ranks the slate. The progressive sim phase must
    # select exactly the slate the analytical slate phase selected, so it
    # scores candidates on the analytical basis even though sims provide
    # the numbers. The one-shot full phase keeps its historical basis.
    sel_league_avg = league_avg
    sel_current_wp = current_wp
    if force_analytical_slate and sim_state:
        _lineup_vals = [_lval([str(p) for p in (r.get("players") or [])]) for r in rosters]
        if _lineup_vals:
            sel_league_avg = sum(_lineup_vals) / max(1, len(_lineup_vals))
            sel_current_wp = _win_prob(viewer_lineup_val, sel_league_avg)

    # ── Keeper legality + the shared partner gate ─────────────────────
    # This engine historically generated suggestions with no keeper
    # legality and no partner starter-minimum check at all: in keeper
    # league 92916, 7 of 8 Trade Hub suggestions sent out a designated
    # keeper, and Caleb Williams was pitched for Kyren alone / Watson
    # alone, leaving Goodfellas without a startable QB2. Every package
    # below now runs the same keeper-legality rule and the same
    # trade_partner_checks gate (checks 1-3 + check-2 repair) the trade
    # engines and the Front Office Report use, and acceptance is
    # stamped from the checked evaluation (conditioned_acceptance),
    # never from a pre-check estimate.
    _locked_ids: set = set()
    _keeper_fail_closed = False
    try:
        from utils.league_rules import keeper_locked_by_roster as _klbr
        from dashboard_services.keeper_core import keeper_limit as _klimit
        _locked_map = _klbr(ctx) or {}
        _locked_ids = {
            str(p) for p in (_locked_map.get(str(viewer_roster_id)) or ())}
        # Iteration 3: the same map, keyed by partner roster, drives
        # GET-side keeper legality (a partner's designated keeper,
        # e.g. Mahomes at FLASHOVERS, can never be a target).
        _partner_locked_map = {
            str(rid): {str(p) for p in (ids or ())}
            for rid, ids in _locked_map.items()}
        # Fail closed: a limited-keeper format whose designations
        # cannot be resolved gets NO player suggestions from this
        # engine — an unresolvable designation set must never read as
        # "nobody is locked" (utils.league_rules' enforcement-off
        # default is for readers, not for a surface that spends
        # players). Dynasty (no limit) is never triggered.
        if _klimit(ctx, is_redraft=is_redraft) is not None and not _locked_map:
            _keeper_fail_closed = True
    except Exception:
        _locked_ids, _keeper_fail_closed = set(), False
        _partner_locked_map = {}
    if _locked_ids:
        # The builders already honor untouchable_ids for every send
        # pool; folding the locked set in means no builder can assemble
        # a keeper-illegal package in the first place. The gate below
        # is the guarantee; this is the steering.
        untouchable_ids = set(untouchable_ids or ()) | _locked_ids

    _tp = None
    try:
        from dashboard_services import trade_partner_checks as _tpc_mod
        _reqs = _tpc_mod.slot_requirements(
            roster_positions or [], is_sf=is_sf, num_teams=num_teams)
        _bars = dict(_tpc_mod.DEFAULT_VALUE_BARS)
        try:
            from utils.trade import derive_league_thresholds as _dlt
            _thr, _floors = _dlt(
                roster_positions or [], num_teams, is_sf=is_sf)
            if any(_floors.get(p) for p in _tpc_mod.POSITIONS):
                _reqs = {p: int(_floors.get(p) or 0)
                         for p in _tpc_mod.POSITIONS}
            _bars = {p: float(_thr.get(p, 350))
                     for p in _tpc_mod.POSITIONS}
        except Exception:
            pass
        # The derived floors count a SUPER_FLEX slot toward QB only
        # when the slot list carries one; with an unusable slot list
        # they collapse to 1 and the Superflex QB2 minimum silently
        # vanishes (the Caleb case: Watson + Kincaid judged the
        # partner's QB room against a 1-QB line, so no shortfall ever
        # registered). The format floor stands regardless of the slot
        # list: in a two-QB format the partner must keep two startable
        # QBs. The engine's own is_sf reads only the "sf" league_type;
        # callers also pass the format as "superflex"/"2qb", and the
        # gate must honor the format it was actually given.
        _sf_format = is_sf or (league_type or "").lower() in (
            "superflex", "2qb")
        if _sf_format and int(_reqs.get("QB") or 0) < 2:
            _reqs = dict(_reqs, QB=2)
        _rs_states = None
        _wk_proj = None
        try:
            from utils.role_state import _week_projections as _rsp
            from utils.role_state import get_role_states as _rsget
            _wk = int(ctx.get("current_week") or ctx.get("week") or 0)
            _rs_states = _rsget(ctx, _wk) or None
            _wk_proj = _rsp(ctx, _wk) or None
        except Exception:
            _rs_states, _wk_proj = None, None
        _tp = {
            "mod": _tpc_mod, "requirements": _reqs, "value_bars": _bars,
            "role_states": _rs_states, "projections": _wk_proj,
        }
    except Exception:
        _tp = None

    _tp_players_meta = (ctx or {}).get("players") or {}

    def _tp_infos(pids) -> List[Dict[str, Any]]:
        out = []
        for _pid in pids or []:
            _info = values_by_id.get(str(_pid)) or {}
            _pos = str(_info.get("position") or "").upper()
            if _pos not in ("QB", "RB", "WR", "TE"):
                continue
            _meta = _tp_players_meta.get(str(_pid)) or {}
            out.append({
                "id": str(_pid), "player_id": str(_pid),
                "name": _info.get("name", ""), "position": _pos,
                "value": _f(_info.get("value")), "age": _info.get("age"),
                "team": _info.get("team", ""),
                # Injury designation rides along so the shared
                # startable definition can rule an OUT/IR player out
                # of the partner's starter minimum (the Maye leg in
                # trade_partner_checks.player_startable).
                "injury_status": _info.get("injury_status")
                or _meta.get("injury_status") or "",
                "injury_severity": _info.get("injury_severity")
                or _meta.get("injury_severity") or "",
                "injury_type": _info.get("injury_type")
                or _meta.get("injury_type") or "",
            })
        return out

    _tp_viewer_infos = _tp_infos(viewer_players)
    _tp_partner_infos: Dict[str, List[Dict[str, Any]]] = {
        str(r.get("roster_id")): _tp_infos(
            [str(p) for p in (r.get("players") or [])])
        for r in rosters
    }
    _pid_owner: Dict[str, str] = {}
    for r in rosters:
        for _p in (r.get("players") or []):
            _pid_owner.setdefault(str(_p), str(r.get("roster_id")))
    # League value ladder for depth-penalty math in the sell-row gate
    # (the contending path builds its own `sorted_vals` further down).
    _gate_sorted_vals = sorted(
        (v for v in (_f(x.get("value")) for x in values_by_id.values())
         if v > 0),
        reverse=True,
    )

    def _gate(pkg, receive_assets, partner_rid):
        """(ok, pkg, evaluation) for one assembled package.

        The keeper ban runs first and never fails open. With no gate
        state (values layer broken) viability fails open exactly like
        the engines' shipped gate; acceptance then keeps the legacy
        estimate and the row is stamped partner_checked=False.
        """
        if _keeper_fail_closed:
            return False, pkg, None
        if _locked_ids:
            for _a in pkg or []:
                if isinstance(_a, dict) and not _a.get("is_pick") \
                        and str(_a.get("player_id") or "") in _locked_ids:
                    return False, pkg, None
        # GET-side keeper legality holds even with no gate state: a
        # partner's designated keeper is untradeable, full stop.
        _recv_locked = _partner_locked_map.get(str(partner_rid), ())
        if _recv_locked:
            for _a in receive_assets or []:
                if isinstance(_a, dict) and not _a.get("is_pick") \
                        and str(_a.get("player_id") or "") in _recv_locked:
                    return False, pkg, None
        if _tp is None:
            return True, pkg, None
        return _tp["mod"].gate_package(
            partner_players=_tp_partner_infos.get(str(partner_rid), []),
            viewer_players=_tp_viewer_infos,
            receive=[dict(a) for a in (receive_assets or [])
                     if isinstance(a, dict)],
            package=[dict(a) for a in (pkg or []) if isinstance(a, dict)],
            requirements=_tp["requirements"],
            role_states=_tp["role_states"],
            projections=_tp["projections"],
            value_bars=_tp["value_bars"],
            ctx=ctx, is_dynasty_or_keeper=not is_redraft,
            locked_ids=_locked_ids,
            receive_locked_ids=_partner_locked_map.get(
                str(partner_rid), ()),
        )

    def _gate_acquire(pkg, receive_assets, partner_rid):
        """The gate for acquire rows: strict where a legal fix exists,
        flagged where the shortfall is structural.

        Keeper legality and the fail-closed state stay absolute: the
        strict gate returns no evaluation there, and that verdict is
        final. A checked package that passes, or comes back repaired,
        surfaces as-is. A checked package that fails is classified by
        its evaluation:

        * No shortfall at all (check 3, headline caliber only): the
          partner stays whole, so the headline weakness is a price
          signal, not a legality one. Surface flagged, with acceptance
          stamped from the checked evaluation.
        * A shortfall at the target's own position with NO startable
          spare on the viewer's roster outside the package: no legal
          package shape fixes it (a one-player partner roster, or a
          viewer whose only player at the position is a scrub). The
          target stays reachable, flagged with the viability notes.
          This engine historically surfaced these, priced by its
          acceptance model, and the stretch slate pins that reach.
        * Anything else drops: a startable spare exists that the
          package did not send (the orphan pitch: Kyren alone for
          Caleb, when a startable QB could have gone back), or the
          deal strands the partner at a second position. The honest
          repaired shape failed the full gate, so no pitch is better
          than a broken one.
        """
        _ok, _pkg2, _ev = _gate(pkg, receive_assets, partner_rid)
        if _ok or _ev is None or _tp is None:
            return _ok, _pkg2, _ev
        _shortfalls = set((_ev.get("shortfalls") or {}).keys())
        _tpos = ""
        for _a in receive_assets or []:
            if isinstance(_a, dict) and not _a.get("is_pick"):
                _tpos = str(_a.get("position") or "").upper()
                break
        # Give-side caliber (check 3b) never takes the flagged branch:
        # that branch exists for a send headline too WEAK to start for
        # the partner (a price signal), not for a headline give that
        # dwarfs the target (Kyren Williams pitched for Parker
        # Washington). A mispriced pitch drops, flagged or not.
        if not _ev.get("give_caliber_ok", True):
            return False, pkg, _ev
        if not _shortfalls:
            return True, pkg, _ev
        # Iteration 3: in a Superflex format (QB requirement >= 2) a
        # QB shortfall is never a "structural, surface it flagged"
        # case. The live Caleb pitches (Kyren alone, Kyren+Kincaid,
        # Watson alone, Kyren+Moore) all reached this branch because
        # the viewer's only spare QB was not spare under her own
        # two-QB requirement that week, and resurfaced as flagged
        # suggestions that leave Goodfellas without a startable QB2.
        # The strict gate already ran its repair; if the package is
        # still short at QB in Superflex, it drops. (The 1QB flagged
        # reach the stretch slate pins is untouched: its requirement
        # is 1.)
        if "QB" in _shortfalls \
                and int(_tp["requirements"].get("QB") or 0) >= 2:
            return False, pkg, _ev
        if _tpos and _shortfalls == {_tpos}:
            try:
                _spare = _tp["mod"].find_repair_player(
                    viewer_players=[
                        p for p in _tp_viewer_infos
                        if str(p.get("player_id") or "")
                        not in _locked_ids],
                    send=[a for a in (pkg or []) if isinstance(a, dict)],
                    position=_tpos,
                    viewer_requirements=_tp["requirements"],
                    role_states=_tp["role_states"],
                    projections=_tp["projections"],
                    value_bars=_tp["value_bars"], ctx=ctx,
                )
            except Exception:
                _spare = None
            if _spare is None:
                return True, pkg, _ev
        return False, pkg, _ev

    def _gate_sell_rows(rows):
        """The same gate for distribute / rebuilding rows, whose
        receive side is a package itself. The partner is the owner of
        the first received player; a picks-only return strands no
        partner roster, so only the keeper ban applies there."""
        if _keeper_fail_closed:
            return []
        out = []
        for row in rows or []:
            send = row.get("suggested_send") or []
            if _locked_ids and any(
                    isinstance(a, dict) and not a.get("is_pick")
                    and str(a.get("player_id") or "") in _locked_ids
                    for a in send):
                continue
            recv_players = [
                a for a in (row.get("suggested_receive") or [])
                if isinstance(a, dict) and not a.get("is_pick")]
            # GET-side keeper legality for sell rows too: a return
            # carrying the partner's designated keeper is illegal
            # even when the shared gate is unavailable.
            if any(
                    str(a.get("player_id") or "") in _partner_locked_map.get(
                        _pid_owner.get(str(a.get("player_id") or "")), ())
                    for a in recv_players):
                continue
            if _tp is None or not recv_players:
                out.append(row)
                continue
            _owner = _pid_owner.get(
                str(recv_players[0].get("player_id") or ""))
            if not _owner or _owner == str(viewer_roster_id):
                out.append(row)
                continue
            _ok, _new_send, _ev = _gate(send, recv_players, _owner)
            if not _ok:
                continue
            if _ev is not None:
                row = dict(row)
                row["suggested_send"] = _new_send
                row["partner_checked"] = True
                if _ev.get("notes"):
                    row["viability_notes"] = list(_ev["notes"])
                _eff_send = sum(
                    _f(a.get("value")) for a in _new_send
                    if isinstance(a, dict))
                _eff_send -= _depth_penalty(
                    max(0, len(_new_send) - 1), _gate_sorted_vals, num_teams)
                _recv_val = sum(
                    _f(a.get("value")) for a in recv_players)
                _acc, _basis = _tp["mod"].conditioned_acceptance(
                    _eff_send, _recv_val, fit=0, evaluation=_ev,
                    contention=None,
                    is_preferred=bool(row.get("is_pref")))
                # Same [5, 90] surface ceiling as the acquire path.
                row["acceptance_pct"] = min(_acc, 90)
                row["acceptance_basis"] = _basis
            out.append(row)
        return out

    viewer_seed      = _seed(standings_map, viewer_roster_id, num_teams)
    viewer_above     = viewer_seed <= playoff_spots
    preferred_arch   = COMPLEMENT.get(archetype, "balanced")
    scarcity         = SCARCITY_SF if league_type == "sf" else SCARCITY_1QB

    # ── Infer each rival's archetype & collect tradeable players ──────────────
    all_targets: List[Dict[str, Any]] = []
    targets_by_owner: Dict[str, List[Dict]] = {}
    owner_meta: Dict[str, Dict] = {}
    for r in rosters:
        rid = str(r.get("roster_id"))
        if rid == str(viewer_roster_id):
            continue
        pids    = [str(p) for p in (r.get("players") or [])]
        seed    = _seed(standings_map, rid, num_teams)
        p_arch  = _infer_archetype(pids, values_by_id, seed, num_teams, playoff_spots)
        p_name  = _roster_name(roster_map, rid)
        is_pref = p_arch == preferred_arch

        # Partner stats for phrasing
        p_skill = [p for p in pids if values_by_id.get(p, {}).get("position") in SKILL_POS]
        p_ages  = [_f(values_by_id[p].get("age"),
                      PEAK_AGE.get(values_by_id[p].get("position", "WR"), 27)) for p in p_skill]
        p_dyn   = sum(_f(values_by_id[p].get("value")) for p in p_skill)
        p_rdft  = sum(_f(values_by_id[p].get("redraft_value")) for p in p_skill)
        p_avg_age   = (sum(p_ages) / len(p_ages)) if p_ages else None
        p_rdft_ratio = (p_rdft / p_dyn) if p_dyn > 0 else None
        p_pos_counts: Dict[str, int] = {}
        for p in p_skill:
            pos = values_by_id.get(p, {}).get("position", "")
            if pos:
                p_pos_counts[pos] = p_pos_counts.get(pos, 0) + 1
        p_weak = [pos for pos in ("RB", "WR", "TE", "QB")
                  if p_pos_counts.get(pos, 0) < 3][:2]
        p_phrase = _partner_phrase(p_arch, p_name, seed, playoff_spots, p_avg_age, p_rdft_ratio, p_weak)
        # Positions the partner is thin at (would welcome) vs deep at (won't want
        # more of). Used to bias which of our players we send and to nudge the
        # acceptance estimate - a fair-value deal a partner has no roster use for
        # is not actually a likely deal.
        p_need   = {pos for pos in SKILL_POS if p_pos_counts.get(pos, 0) < 3}
        p_stacked = {pos for pos in SKILL_POS if p_pos_counts.get(pos, 0) >= 4}
        owner_meta[rid] = {
            "arch": p_arch, "name": p_name, "phrase": p_phrase,
            "pos_counts": p_pos_counts, "need": p_need, "stacked": p_stacked,
        }

        for pid in pids:
            if pid in viewer_players:
                continue  # never suggest the viewer's own players as targets
            if pid in _partner_locked_map.get(rid, ()):
                continue  # designated keeper: untradeable (iteration 3)
            info = values_by_id.get(pid)
            if not info:
                continue
            pos  = info.get("position", "")
            val  = _f(info.get("value"))
            rdft = _f(info.get("redraft_value"))
            age  = _f(info.get("age"), 0)
            if pos not in SKILL_POS or val <= 0:
                continue

            tgt = {
                "player_id":      pid,
                "name":           info.get("name", ""),
                "position":       pos,
                "team":           info.get("team", ""),
                "age":            age,
                "value":          val,
                "redraft_value":  rdft,
                "pos_rank_label": info.get("pos_rank_label", ""),
                "rank_change_7d": info.get("rank_change_7d"),
                "owner_roster_id": rid,
                "partner_name":   p_name,
                "partner_arch":   p_arch,
                "partner_phrase": p_phrase,
                "is_pref":        is_pref,
            }
            all_targets.append(tgt)
            targets_by_owner.setdefault(rid, []).append({
                "player_id": pid, "name": info.get("name", ""),
                "position": pos, "value": val,
            })

    # ── Distribute: viewer sends a stud for a depth package ───────────────────
    if archetype == "distribute":
        # Distribute = break up a concentrated stud into several usable pieces AND
        # future capital, so partner draft picks are receivable assets too (e.g.
        # Bijan -> James Cook + Emeka Egbuka + a 1st). Convert each rival's picks
        # the same way the rebuilding path does.
        picks_by_owner: Dict[str, List[Dict]] = {}
        for rid, pick_list in picks_by_roster.items():
            if str(rid) == str(viewer_roster_id):
                continue
            converted = _pick_send_candidates(pick_list, num_teams, slot_map, current_season=season)
            if converted:
                picks_by_owner[str(rid)] = converted
        _sugg = [] if _keeper_fail_closed else _gate_sell_rows(_build_distribute(
            viewer_players, values_by_id, targets_by_owner, owner_meta,
            roster_map, league_type, viewer_lineup_val, league_avg,
            untouchable_ids=untouchable_ids,
            current_wp=current_wp, num_weeks=num_weeks,
            num_teams=num_teams, playoff_spots=playoff_spots,
            viewer_pos_counts=viewer_pos_counts,
            ppg_map=ppg_map, pos_map=pos_map, roster_positions=roster_positions,
            sim_state=sim_state,
            current_playoff_pct=current_playoff_pct,
            viewer_roster_id=viewer_roster_id,
            picks_by_owner=picks_by_owner,
            group_key=group_key,
            season=season,
        ))
        return {
            "suggestions": _sugg,
            "current_playoff_pct": round(current_playoff_pct, 1),
            "_sim_available": bool(sim_state),
            "_all_group_keys": list(dict.fromkeys(
                _row_group_key(r, archetype) for r in _sugg
            )),
            "_fill_values": _fill_stash(values_by_id, viewer_players, _sugg),
        }

    # ── Rebuilding: viewer sells a win-now vet for youth / picks ─────────────
    if archetype == "rebuilding":
        # Build rival picks pool for player+pick and pick-only receive options
        picks_by_owner: Dict[str, List[Dict]] = {}
        for rid, pick_list in picks_by_roster.items():
            if str(rid) == str(viewer_roster_id):
                continue
            converted = _pick_send_candidates(pick_list, num_teams, slot_map, current_season=season)
            if converted:
                picks_by_owner[str(rid)] = converted
        _sugg = [] if _keeper_fail_closed else _gate_sell_rows(_build_rebuilding(
            viewer_players, values_by_id, all_targets,
            league_type, viewer_lineup_val, league_avg,
            untouchable_ids=untouchable_ids,
            current_wp=current_wp, num_weeks=num_weeks,
            num_teams=num_teams, playoff_spots=playoff_spots,
            picks_by_owner=picks_by_owner,
            ppg_map=ppg_map, pos_map=pos_map, roster_positions=roster_positions,
            sim_state=sim_state,
            current_playoff_pct=current_playoff_pct,
            viewer_roster_id=viewer_roster_id,
            owner_meta=owner_meta,
            group_key=group_key,
            season=season,
        ))
        return {
            "suggestions": _sugg,
            "current_playoff_pct": round(current_playoff_pct, 1),
            "_sim_available": bool(sim_state),
            "_all_group_keys": list(dict.fromkeys(
                _row_group_key(r, archetype) for r in _sugg
            )),
            "_fill_values": _fill_stash(values_by_id, viewer_players, _sugg),
        }

    # ── 30-day trend ──────────────────────────────────────────────────────────
    all_pids = list({t["player_id"] for t in all_targets} | set(viewer_players))
    old_vals = _get_30d_values(all_pids)

    # ── Score & filter targets per archetype ──────────────────────────────────
    scored: List[Tuple[float, Dict]] = []
    peak_pos = PEAK_AGE

    # Owner positional depth rank: 1 = the owner's BEST player at that position.
    # Teams keep their stud at a spot and move the depth behind it, so a surplus
    # makes a rival's RB3/RB4 available - not their RB1.
    owner_depth_rank: Dict[str, int] = {}
    _by_owner_pos: Dict[tuple, list] = {}
    for _t in all_targets:
        _by_owner_pos.setdefault((_t["owner_roster_id"], _t["position"]), []).append(_t)
    for _lst in _by_owner_pos.values():
        for _i, _tt in enumerate(sorted(_lst, key=lambda x: -_f(x.get("value"))), start=1):
            owner_depth_rank[_tt["player_id"]] = _i

    # League value ladder (drives the depth penalty) + the viewer's best sendable
    # assets, used to decide whether they can actually afford a rival's stud.
    sorted_vals = sorted(
        (v for v in (_f(x.get("value")) for x in values_by_id.values()) if v > 0),
        reverse=True,
    )
    _send_ranked = sorted(
        ((p, _f(values_by_id.get(p, {}).get("value"))) for p in viewer_players
         if str(values_by_id.get(p, {}).get("position") or "").upper() in SKILL_POS
         and not (untouchable_ids and p in untouchable_ids)),
        key=lambda x: -x[1],
    )
    _send_vals = [v for _p, v in _send_ranked]

    # A "lone stud": the viewer's single best asset when it stands clearly clear
    # of the rest. Consolidation spends the depth AROUND it, never the stud
    # itself -- packaging your one irreplaceable player to move up a tier is a
    # lateral swap, not a consolidation. Affordability and the send pool below
    # therefore exclude it, which steers a one-stud team to targets it can reach
    # by bundling surplus (the young mid WRs) instead of shipping its cornerstone.
    _lone_stud_pid: Optional[str] = None
    if archetype == "consolidate" and _send_ranked:
        _ls_pid, _ls_val = _send_ranked[0]
        _next_val = _send_ranked[1][1] if len(_send_ranked) > 1 else 0.0
        if _ls_val > 0 and (_next_val <= 0 or _ls_val >= _next_val * _CONSOLIDATE_LONE_STUD_GAP):
            _lone_stud_pid = _ls_pid
    # Values the viewer can actually spend on a consolidation (surplus): every
    # sendable asset except a protected lone stud.
    _afford_vals = [v for _p, v in _send_ranked if _p != _lone_stud_pid]

    # Value-drop tier boundaries for this league, so consolidate can reason in
    # tiers ("don't trade down too many tiers to reach a stud") rather than raw
    # value alone. values_by_id["value"] is already league-type-adjusted, so let
    # the thresholder key off "value" (its default). Falls back to the static
    # thresholds on a thin value table.
    try:
        tier_thresholds = compute_tier_thresholds(
            list(values_by_id.values())) or FALLBACK_THRESHOLDS
    except Exception:
        tier_thresholds = FALLBACK_THRESHOLDS

    def _can_afford_stud(target_val: float) -> bool:
        """True when the viewer holds enough top-tier value to assemble a package
        whose depth-adjusted total clears the consolidate band for this target -
        i.e. a loaded team really can consolidate into a #1 like Bijan/Gibbs. The
        viewer's headliner must also be tier-comparable to the stud, so a team
        can't reach a #1 by stacking depth that sits too many tiers below it."""
        lo = target_val * _acquire_band(target_val, "consolidate")[0]
        # Judge affordability on surplus (the lone stud is not for sale here), so
        # a one-stud team can't "afford" a rival's stud only by shipping its own.
        sv = _afford_vals
        if not sv:
            return False
        # Headliner has to be within the consolidate tier band of the target.
        if asset_tier(sv[0], tier_thresholds) - asset_tier(target_val, tier_thresholds) > _CONSOLIDATE_MAX_TIER_DROP:
            return False
        if len(sv) >= 2 and (sv[0] + sv[1] - _depth_penalty(1, sorted_vals, num_teams)) >= lo:
            return True
        if len(sv) >= 3 and (sv[0] + sv[1] + sv[2] - _depth_penalty(2, sorted_vals, num_teams)) >= lo:
            return True
        return False

    # ── Roster-aware consolidation ceiling (data) ──────────────────────────────
    # Per-position value rank across the league's player universe (1 = best),
    # plus the viewer's best (lowest-rank) player at each position. The tiering
    # itself lives in module-level _pos_category / _consolidate_target_allowed so
    # it can be unit-tested; see their docstrings for the league-specific rules.
    _pos_rank = _positional_ranks(values_by_id)

    _viewer_best_rank: Dict[str, int] = {}
    _viewer_best_val: Dict[str, float] = {}
    for _p in viewer_players:
        _vv = values_by_id.get(_p, {})
        _pp = str(_vv.get("position") or "").upper()
        _rr = _pos_rank.get(_p)
        if _pp in SKILL_POS and _rr and (_pp not in _viewer_best_rank or _rr < _viewer_best_rank[_pp]):
            _viewer_best_rank[_pp] = _rr
            _viewer_best_val[_pp] = _f(_vv.get("value"))

    # League rank of the viewer's positional rooms (1 = best) -- same numbers
    # the Teams page shows. Used as a mild last-place tiebreaker only.
    _n_field = max(1, len(rosters))
    _viewer_league_ranks = _viewer_pos_league_ranks(
        rosters, values_by_id, str(viewer_roster_id),
        roster_positions or ctx.get("roster_positions") or [],
        league_type,
    )

    # Starter-caliber value thresholds for this league (matches the depth-warning
    # definition), used by the consolidation ceiling below.
    _starter_thr, _ = derive_league_thresholds(ctx.get("roster_positions") or [], num_teams)

    # Weakest starters (slot-aware) power the consolidate slot-upgrade boost:
    # a mid-tier target that lifts a weak FLEX/RB2/WR3 slot deserves a real
    # chance against raw-value studs instead of being buried by them.
    _weakest_starter_by_pos: Dict[str, Tuple[str, float, str]] = {}
    if archetype == "consolidate":
        _weakest_starter_by_pos = _weakest_starters(
            viewer_players, values_by_id,
            roster_positions or ctx.get("roster_positions") or [],
        )

    for t in all_targets:
        pid  = t["player_id"]
        val  = t["value"]
        rdft = t["redraft_value"]
        age  = t["age"]
        pos  = t["position"]
        peak = peak_pos.get(pos, 27)
        tp   = _trend_pct(pid, val, old_vals, values_by_id)
        sc   = scarcity.get(pos, 0.9)
        pref_bonus = 1.15 if t["is_pref"] else 1.0

        score: Optional[float] = None
        # Off-pattern targets are ranked DOWN, never dropped. A manager should
        # always be able to see what it would take to get a given player, even
        # when his roster doesn't match the shape the archetype usually trades
        # for; silently excluding them made those players look unobtainable.
        # Each miss compounds, so a natural fit still outranks a stretch.
        stretch = 1.0

        if archetype == "contending":
            if val < 200:
                stretch *= _STRETCH_PENALTY
            rdft_ratio = rdft / max(1, val) if rdft > 0 else 0.5
            age_sc     = max(0.0, 1.0 - abs(age - peak) / 6.0) if age else 0.5
            score = (
                0.45 * rdft_ratio +
                0.30 * age_sc +
                0.15 * min(1.0, val / 1000) +
                0.10 * (1.0 if tp >= 0 else 0.5)
            ) * sc * pref_bonus

        elif archetype == "consolidate":
            # Roster-aware ceiling: aiming a position's consolidation at an ELITE
            # (top-3) target fits best when the viewer already owns a pure starter
            # there. A team with only flex-worthy pieces is steered toward a pure
            # starter first, but the elite target stays reachable as a stretch.
            _tgt_cat = _pos_category(pos, _pos_rank.get(pid), val, _starter_thr)
            _best_cat = _pos_category(pos, _viewer_best_rank.get(pos), _viewer_best_val.get(pos), _starter_thr)
            if not _consolidate_target_allowed(_tgt_cat, _best_cat):
                stretch *= _STRETCH_PENALTY
            # Consolidating doesn't only mean chasing the very top tier: taking a
            # few lesser pieces up to a solid mid-tier starter is a real upgrade.
            # Allow mid-tier targets in (floor well below the old 600) and soften
            # the raw-value term so a productive ~450-650 player competes with a
            # pure-value stud instead of always being buried behind it.
            if val < _CONSOLIDATE_TARGET_FLOOR:
                stretch *= _STRETCH_PENALTY
            rdft_ratio = rdft / max(1, val) if rdft > 0 else 0.6
            score = (
                0.42 * min(1.0, val / 900) +
                0.30 * rdft_ratio +
                0.13 * min(1.0, val / 1400) +
                0.15 * (1.0 if tp >= 0 else 0.7)
            ) * sc * pref_bonus

        if score is None:
            continue

        # Win-prob delta of acquiring this target (add it, drop weakest same-pos).
        # Score the *new lineup* with the same _lval basis as the current lineup
        # so both sides are in the same units. The old _wp_delta added the
        # target's raw dynasty value onto a lineup/PPG-scale total, which mixed
        # scales and saturated the win-prob curve to an absurd ~+50% for every
        # strong target. This is also the fallback the Impact table shows when no
        # sim state is available.
        wpd = _win_prob(_lval(_impact_roster(pid, pos)), sel_league_avg) - sel_current_wp
        t["win_prob_delta"] = wpd

        # Availability: teams keep their best at a position and move the depth
        # behind it, so what a surplus frees up is a rival's RB3/RB4, not their
        # RB1. Key off the player's depth rank on their OWN roster, not just the
        # position count - a stud stays a keeper even on a stacked team.
        _pcounts = owner_meta.get(str(t["owner_roster_id"]), {}).get("pos_counts") or {}
        _drank = owner_depth_rank.get(pid, 1)
        if archetype == "consolidate" and _drank <= 1:
            # A rival's stud (their best at the spot) fits the consolidate
            # pattern when the viewer is loaded enough to package top-tier
            # assets for it. If they can't afford a fair offer it's a stretch,
            # not an impossibility - rank it down but keep it reachable.
            if _can_afford_stud(val):
                # Prefer the stud over the owner's own depth (which the
                # (owner, pos) dedup would otherwise pick): a loaded team wants
                # Bijan, not the RB4.
                avail = 1.30
            else:
                stretch *= _STRETCH_PENALTY
                avail = _availability(_drank, _pcounts.get(pos, 0))
        else:
            avail = _availability(_drank, _pcounts.get(pos, 0))

        need_mult = _need_multiplier(_viewer_league_ranks.get(pos), _n_field)
        final = _acquire_rank_score(score, wpd, avail, need_mult, archetype)

        # Off-pattern targets sort below natural fits but stay in the slate.
        final *= stretch
        t["is_stretch"] = stretch < 1.0

        if archetype == "consolidate" and _tgt_cat == "starter":
            # Flex/spot-upgrade consolidation: a "starter"-category target that
            # is clearly better than the viewer's weakest starter at its
            # position is a genuine lineup upgrade, not just a raw-value add.
            # Boost it like the engine boosts affordable rival studs (1.30) so
            # a mid-tier slot upgrade can make the slate.
            _ws = _weakest_starter_by_pos.get(pos)
            _mult = _slot_upgrade_multiplier(_tgt_cat, val, _ws)
            if _mult != 1.0 and _ws is not None:
                final *= _mult
                _ws_pid, _ws_slot = _ws[0], _ws[2]
                t["slot_upgrade"] = {
                    "slot": _ws_slot,
                    "from_pid": _ws_pid,
                    "from_name": (values_by_id.get(_ws_pid) or {}).get("name", ""),
                }

        scored.append((final, t))

    scored.sort(key=lambda x: x[0], reverse=True)
    if archetype == "consolidate":
        # Split slate: 5 top targets by score (the studs) plus 5 "others"
        # with slot-upgrade targets first, so a FLEX/spot upgrade is always
        # visible next to the top-top players. Contending keeps the pure
        # score-order slate.
        top = _select_varied_slate(scored, max_targets=_LIFT_SEATS_TOP)
        _seated = {t["player_id"] for t in top}
        _rest = [(f, t) for f, t in scored if t["player_id"] not in _seated]
        top = top + _select_varied_slate(
            _rest, max_targets=_LIFT_SEATS_OTHER, lift_first=True)
    else:
        top = _select_varied_slate(scored)

    # ── Build send packages & assemble response ───────────────────────────────
    send_candidates = _score_sends(viewer_players, values_by_id, archetype, untouchable_ids=untouchable_ids)
    # Add viewer's draft picks to the send pool so packages can use them as
    # value-fillers (e.g. two players + a pick for consolidate).
    viewer_picks = picks_by_roster.get(str(viewer_roster_id)) or \
                   picks_by_roster.get(viewer_roster_id) or []
    send_candidates += _pick_send_candidates(viewer_picks, num_teams, slot_map, current_season=season)

    # Protect a lone stud: consolidation packages are built from surplus only, so
    # the engine can never propose shipping the viewer's one cornerstone to trade
    # up a sliver. Targets only reachable by spending it simply won't produce a
    # package and drop out of the suggestions.
    if _lone_stud_pid is not None:
        send_candidates = [s for s in send_candidates if s.get("player_id") != _lone_stud_pid]

    results = []
    _all_group_keys: List[str] = []
    new_wp_base = current_wp  # alias for clarity inside loop
    _vid_int: Optional[int] = None
    try:
        _vid_int = int(viewer_roster_id)
    except (TypeError, ValueError):
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

    # Weekly-win baseline in the same units as simulate_with_swap's new_avg
    # (remaining-week mean). Fall back to the analytical current_wp when the
    # sim has no week profiles / team avg for the viewer.
    _sim_wp_base = current_wp
    if sim_state is not None and _vid_int is not None:
        _cur_week_avg = _viewer_remaining_week_avg(sim_state, _vid_int)
        if _cur_week_avg:
            _sim_wp_base = _win_prob(_cur_week_avg, league_avg)

    # Per-request memo for the Monte Carlo swap. simulate_with_swap is
    # deterministic (common-random-numbers seed), so identical post-trade rosters
    # return identical odds - different packages that collapse to the same lineup
    # (or the same target reached two ways) then reuse one overlay instead of
    # re-running it. Keyed by the viewer's resulting player set.
    _swap_cache: Dict[frozenset, Tuple[float, float]] = {}

    def _cached_swap(pids_after):
        key = frozenset(str(p) for p in pids_after)
        hit = _swap_cache.get(key)
        if hit is not None:
            return hit
        from data_building.simulate_playoff_odds import simulate_with_swap as _sim_swap
        res = _sim_swap(sim_state, _vid_int, pids_after, n_sims=_SUGGESTION_N_SIMS)
        _swap_cache[key] = res
        return res

    # Packages are built once per target so the assembly loop doesn't re-select
    # them. Overlay sims are cheap (frozen opponents + 1–2 re-scored teams), so
    # they run on demand in `_cached_swap` rather than a parallel warm of the
    # old full-league 10k replays.
    pkgs_by_target: Dict[str, List[List[Dict]]] = {}
    for t in top:
        _pm = owner_meta.get(str(t["owner_roster_id"]), {})
        pkgs_by_target[t["player_id"]] = _select_packages(
            send_candidates, t["value"], archetype, max_pkgs=3,
            sorted_vals=sorted_vals, league_size=num_teams,
            need_positions=_pm.get("need"), stacked_positions=_pm.get("stacked"),
            tier_thresholds=tier_thresholds, stretch=bool(t.get("is_stretch")),
            current_season=season,
            target_pos=str(t.get("position") or ""),
        )

    # Partner rosters for the acceptance lineup gate (see
    # _partner_acceptance_cap): acceptance must price what the deal does to
    # the partner's starting lineup, not just the value sum.
    partner_pids_by_roster: Dict[str, List[str]] = {
        str(r.get("roster_id")): [str(p) for p in (r.get("players") or [])]
        for r in rosters
    }

    # Per-target impact rosters, stashed on the result so the progressive
    # sim phase can fill off the cached slate without rebuilding them (the
    # drop choice reads the full value table, which the fill does not hold).
    _impact_rosters: Dict[str, List[str]] = {}
    for t in top:
        pid = t["player_id"]
        pos = t["position"]
        tp  = _trend_pct(pid, t["value"], old_vals, values_by_id)

        # Per-target "impact" (win % / playoff odds if acquired) shown in the
        # Impact table: build the hypothetical roster (add target, drop the
        # weakest same-position player) and simulate it. This is the accurate
        # number; the analytical value stored on the target is the fallback when
        # no sim state exists. Routed through _cached_swap so identical rosters
        # reuse a single overlay run.
        new_pids = _impact_roster(pid, pos)
        _impact_rosters[str(pid)] = list(new_pids)

        # Analytical fallback, clamped to a plausible single-acquisition swing so
        # a thin value model can never surface an absurd number (a real trade
        # moves weekly win prob by at most ~20 points). The sim below overrides
        # this with the accurate value whenever sim state is available.
        wpd = max(-0.20, min(0.20, t.get("win_prob_delta", 0.0)))
        pod = _playoff_odds(new_wp_base + wpd, num_weeks, num_teams, playoff_spots) - current_po
        if sim_state is not None and _vid_int is not None and (
            group_key is None or str(pid) == str(group_key)
        ):
            try:
                new_po_pct, new_avg = _cached_swap(new_pids)
                pod = (new_po_pct - current_playoff_pct) / 100.0
                wpd = _win_prob(new_avg, league_avg) - _sim_wp_base
            except Exception:
                logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

        why = _build_why(t, archetype, tp, wpd)

        # Bias the package toward positions this partner is thin at (and away
        # from ones they're stacked at) so the offer is one they'd actually use.
        _pmeta    = owner_meta.get(str(t["owner_roster_id"]), {})
        _p_need   = _pmeta.get("need")
        _p_stacked = _pmeta.get("stacked")
        pkgs = pkgs_by_target.get(pid) or []  # built (once) in the parallel-warm pass above
        # An acquire suggestion with nothing to offer is not a suggestion. If no
        # value/tier-valid send package can be assembled for this target, drop it
        # rather than render a card with an empty "you give" side.
        if not pkgs or not any(pkg for pkg in pkgs):
            continue

        for pkg in pkgs:
            # Shared partner gate (checks 1-3 + keeper legality) BEFORE
            # anything is scored. Keeper-illegal packages and orphan
            # pitches with a legal repair unsent (no QB2 in Superflex,
            # the Caleb/Kyren case) drop here; a shortfall at the
            # target's position comes back repaired with a QB back
            # (the Watson + McCarthy shape) when a spare exists, and a
            # structural shortfall with no legal repair surfaces
            # flagged instead of deleting the target. Acceptance below
            # is stamped from the checked evaluation in every case
            # that carries one, not from a pre-check estimate.
            _ok, pkg, _ev = _gate_acquire(pkg, [{
                "player_id": pid, "id": pid, "name": t["name"],
                "position": pos, "value": _f(t["value"]),
            }], t["owner_roster_id"])
            if not _ok:
                continue
            send_val = sum(p.get("value", 0) for p in pkg) if pkg else 0
            # Judge acceptance on the depth-adjusted (effective) value the trade
            # card shows, not the raw sum - a multi-piece package looks generous
            # in raw value but reads as fair once the bench penalty applies.
            eff_send = send_val - _depth_penalty(
                max(0, len(pkg) - 1), sorted_vals, num_teams) if pkg else 0
            recv_val = t["value"]
            if _ev is not None and _tp is not None:
                acpt, _acc_basis = _tp["mod"].conditioned_acceptance(
                    eff_send, recv_val,
                    fit=_tp["mod"].acceptance_fit_restricted(
                        pkg, _p_need, _p_stacked,
                        _ev.get("starting_pieces")),
                    evaluation=_ev, contention=None,
                    is_preferred=t["is_pref"])
                # The shared model clamps to 93; this surface's
                # acceptance band is the legacy estimator's [5, 90]
                # (the quality guardrail pins it), so the restamp
                # keeps the surface ceiling.
                acpt = min(acpt, 90)
            else:
                acpt = _estimate_acceptance(
                    eff_send, recv_val, is_preferred=t["is_pref"],
                    fit=_acceptance_fit(pkg, _p_need, _p_stacked))
                _acc_basis = "pre_check"
            # Partner-side lineup gate: a package that sums to fair value but
            # leaves the partner's starting lineup materially worse is not a
            # ~50% accept, whatever the ratio says. Cap it so the card and
            # the ranking stop floating those deals.
            _cap = _partner_acceptance_cap(
                pkg, pid, recv_val,
                partner_pids_by_roster.get(str(t["owner_roster_id"]), []),
                values_by_id, league_type,
                partner_arch=_pmeta.get("arch", ""), season=season,
                eff_ratio=eff_send / max(recv_val, 1.0))
            if _cap is not None:
                acpt = min(acpt, _cap)

            # Per-package net odds: build the exact post-trade roster (drop the
            # sent players, add the target) and re-run the SAME Monte Carlo
            # playoff simulation - same schedule, same opponents, same seed –
            # with only the viewer's lineup changed. This is the accurate path
            # and is consistent with the playoff-odds page. The analytical
            # formula is used only if the simulation is unavailable.
            pkg_player_pids = {str(a.get("player_id", "")) for a in pkg if a.get("player_id") and not a.get("is_pick")}
            net_roster = [p for p in viewer_players if str(p) not in pkg_player_pids] + [pid]

            net_pod_pkg = None
            net_wpd_pkg = None
            if sim_state is not None and _vid_int is not None and (
                group_key is None or str(pid) == str(group_key)
            ):
                try:
                    _net_po_pct, _net_avg = _cached_swap(net_roster)
                    net_pod_pkg = (_net_po_pct - current_playoff_pct) / 100.0
                    net_wpd_pkg = _win_prob(_net_avg, league_avg) - _sim_wp_base
                except Exception:
                    net_pod_pkg = None

            # Whether the net numbers came from the accurate Monte Carlo swap
            # (sim) or the crude analytical fallback. Only the sim path is precise
            # enough to filter on.
            _net_from_sim = net_pod_pkg is not None

            if net_pod_pkg is None:
                # Analytical fallback (no sim state) - still per-package
                net_lval   = _lval(net_roster)
                net_wp_pkg = _win_prob(net_lval, league_avg)
                current_po_formula = _playoff_odds(current_wp, num_weeks, num_teams, playoff_spots)
                net_pod_pkg = _playoff_odds(net_wp_pkg, num_weeks, num_teams, playoff_spots) - current_po_formula
                net_wpd_pkg = net_wp_pkg - current_wp

            # A consolidation that leaves the roster clearly worse isn't a
            # consolidation - it's a downgrade dressed up as one. On the accurate
            # sim path, drop packages whose net effect on both win prob and
            # playoff odds is negative (small tolerance for sim noise). The
            # analytical fallback is too crude to filter on - on a thin bench it
            # scores any depth-for-concentration swap as a loss.
            if (archetype == "consolidate" and _net_from_sim
                    and net_wpd_pkg < -0.005 and net_pod_pkg < 0):
                continue

            if pid not in _all_group_keys:
                _all_group_keys.append(pid)
            if group_key is None or str(pid) == str(group_key):
                results.append({
                    "player_id":      pid,
                    "name":           t["name"],
                    "position":       pos,
                    "nfl_team":       t["team"],
                    "age":            t["age"],
                    "value":          round(t["value"], 1),
                    "redraft_value":  round(t.get("redraft_value", 0), 1),
                    "pos_rank_label": t["pos_rank_label"],
                    "why":            why,
                    "partner_team":   t["partner_name"],
                    "partner_arch":   t["partner_arch"],
                    "win_prob_delta":          round(wpd, 4),
                    "playoff_odds_delta":      round(pod, 4),
                    "net_win_prob_delta":      round(net_wpd_pkg, 4),
                    "net_playoff_odds_delta":  round(net_pod_pkg, 4),
                    "acceptance_pct":          acpt,
                    # The shared-gate stamp: acceptance came from the
                    # checked evaluation (basis recorded). The package
                    # passed the gate, was repaired by it, or surfaced
                    # flagged with its viability notes attached; keeper
                    # legality held in every case.
                    "partner_checked":         _ev is not None,
                    "acceptance_basis":        _acc_basis,
                    "viability_notes":         list(_ev.get("notes") or []) if _ev else [],
                    "fit_note":                _fit_note(pkg, _p_need, pos,
                                                         _pmeta.get("pos_counts")),
                    "direction":               "acquire",
                    # True when the target sits outside the archetype's usual shape
                    # (roster fit / value floor / affordability). Still a real,
                    # value-matched offer - just flagged so the UI can say so.
                    "is_stretch":              bool(t.get("is_stretch")),
                    "suggested_send":          pkg,
                })
            if len(results) >= 15:
                break
        if len(results) >= 15:
            break

    # Surface the most compelling deals first: ones that both move the needle
    # (net playoff-odds impact) AND the partner would plausibly accept. Value
    # matching already happened per package; this orders across targets so a
    # fair-but-flat deal doesn't sit above a high-impact, high-acceptance one.
    _attach_trade_heat(results, season)
    results.sort(key=_suggestion_rank, reverse=True)

    return {
        "suggestions": results,
        "current_playoff_pct": round(current_playoff_pct, 1),
        "_sim_available": bool(sim_state),
        "_all_group_keys": _all_group_keys,
        "_fill_values": _fill_stash(values_by_id, viewer_players, results),
        "_impact_rosters": _impact_rosters,
    }
