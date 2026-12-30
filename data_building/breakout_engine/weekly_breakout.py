"""
Weekly (in-season) breakout detection.

The offseason engine (build_historical_scores + core/components) scores role
*opportunity* from roster churn and prior-season production. That path is wrong
during the season: it reads last season's stats and labels everything
``phase="offseason"`` even in October, so a rookie who just took over a backfield
never surfaces until the following spring.

This module is the dedicated in-season path. Its primary evidence is *current
season weekly usage* - the per-game snap share, target share, targets, carries
and passing volume already persisted in ``player_weekly_metrics`` by
``data_building.weekly_metrics``. It compares a player's latest 1-2 completed
games against the immediately preceding 3-4 (non-overlapping windows, so momentum
is real and not diluted by including the same games on both sides), rewards
usage growth *before* it turns into fantasy points, and separates three things
the old board conflated:

    classification  - what kind of situation this is (emerging / temporary /
                      early_watch / watchlist / monitored). "monitored" is the
                      honest residual label: the player was evaluated but scored
                      below the watchlist floor, so they are not a candidate at
                      all.
    breakout_score  - how large the role change is (0-100, sample-independent)
    confidence      - how much to trust it (0-100, from sample size, coverage,
                      freshness, persistence, and signal agreement)

Since v6, confidence also carries a bounded production-quality modifier: a
player who is producing above expectation with the growing role is more
trustworthy than one whose new work is going nowhere. The modifier reads the
per-week ``ppr_over_expected`` values the runner merges onto each row from
``player_weekly_advanced_metrics``; it never touches breakout_score, and
missing production data is exactly neutral.

Since v7 (see the SCORING_VERSION note below), the scorer also runs a
fast track: a dual jump window (last 2 games vs everything before) that
can promote a clean first usage jump to the main board without waiting
for the held 3-game trend, a divergence component that rewards usage
rising ahead of points, a Recap Risk Index, staleness decay/expiry for
evidence that stopped moving, and a two-tier label (Breaking Out /
Confirming) assigned by the caller from the stored starter-tier and
recap-risk fields. The injury-event trigger from the design is NOT
shipped in v7; injury context is handled exactly as in v6.

Everything in this module is pure and DB-free: ``score_player`` takes plain lists
of weekly-row dicts so it can be unit-tested without Postgres. The thin DB layer
(loading rows, refreshing data, persisting results) lives in
``weekly_store`` and ``weekly_runner``.

Share units: ``snap_pct`` and ``target_share`` are stored as percentages on a
0-100 scale (see weekly_metrics.build_weekly_metrics). A missing share is
``None`` and MUST stay ``None`` (unknown) - never coerced to 0, which would read
as "played but had no role".
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from utils.core import clamp as _clamp

# Bump when the scoring math changes so persisted rows are self-identifying and a
# stale row can be told apart from a current-version one.
SCORING_VERSION = "weekly-v8"
# weekly-v8 (named-test library integration, brief Steps 3 + 4):
# - The routes leg is REMOVED. Its inputs (routes, team dropbacks) came
#   from the PFF feed the site dropped on 2026-10-05; player_weekly_metrics
#   has never carried them since, so route_participation (the largest
#   current-role weight for WR .40 / TE .45 and a tied-largest .35 of the
#   role-change budget) and routes_pg sat on a permanently missing input:
#   the signals read as unavailable, contributed exactly 0 points, and -
#   on the standard path - their weight was never redistributed, silently
#   compressing every WR/TE score and docking confidence coverage. The
#   fast-track path renormalized around the hole, so the two paths did
#   not even treat the same player the same way. No proxy is substituted:
#   the site has no routes data, and a renamed snap/target number would
#   be a fabricated routes leg. The dead weight is redistributed over
#   the surviving signals (rescaled to sum to 1.0): the isolated v8
#   backtest showed redistribution beating zeroing on precision(useful)
#   - see the CURRENT_ROLE_WEIGHTS note for the numbers.
# - Step 3: profile match. Season-to-date adjusted legs on played games
#   only (the played_weeks_share_map aggregation) are tested against the
#   library's incumbent tests (WR 22/25, RB 60/10; TE 15/15 is a
#   watchlist flag only, Step 6). Per the brief's Addendum 2 narrowing,
#   a match tiers growth calls on NOT-YET-PRODUCING players only
#   (baseline-window PPG < 15 WR / < 14 RB, the rolling backtest's
#   pre-production slice): matched pre-production calls stay full calls;
#   unmatched pre-production growth calls are demoted to the monitor
#   tier. A match on an established producer is incumbency and earns
#   nothing; profile match is a tiering gate, never a growth signal.
# - Step 4: first-down quality legs in _production_quality - FD/target
#   (WR/TE) and rush FD rate (RB) from the rec_fd / rush_fd fields
#   Sleeper carries on every weekly row (player_weekly_metrics stores
#   them since the v8 migration).
# weekly-v7 (shipped 2026-11-24, fix-design.md in the breakout audit):
# v7.2 composition = the v7 fast track (dual jump window, FAST_TRACK_CAP,
# divergence component, production-quality confidence bonus zeroed for
# fast-track calls), the two-tier board (Breaking Out / Confirming, tier
# decoupled from call path), the v7 Recap Risk Index, staleness decay +
# expiry, and the v7.1 fixes (fast-track weight renormalization over
# available signals; rush-first RB role floor). The strengthened v7.1
# Recap Risk Index (Fix 3) is NOT included: it discriminated no better
# than chance across the backtest cohort.
# Accepted exceptions Kaedon signed off on: Makai Lemon-type calls can
# land 0.3 below the emerging line (divergence is 0 when production has
# already arrived, which pulls the fast-track blend under 42), and the
# lead-time target is unmet because jump-week scores of 0-18 sit below
# the 30 surfacing floor (sub-floor detection is a separate design).
# NOT SHIPPED: the section 1a injury-event trigger from the design. It
# was never validated (no injury context exists in any backtest cache),
# so injury_context handling below is exactly the v6 behavior; it ships
# only after a live-feed validation.

_POSITIONS = ("QB", "RB", "WR", "TE")

# Trend window shape. "recent" is the latest 1-2 completed games; "baseline" the
# 3-4 immediately before it. The two never overlap.
RECENT_MAX = 3
BASELINE_MAX = 17

# Per-position "full workload" anchors used to turn raw per-game counts into a
# 0-100 growth signal. These are typical every-down-starter per-game volumes, not
# ceilings - they only set the scale on which a delta is judged "large".
_FULL_TARGETS_PG = {"WR": 8.5, "TE": 6.5}
_FULL_OPPORTUNITY_PG = {"RB": 18.0}   # carries + targets
_FULL_PASS_ATT_PG = {"QB": 33.0}
_FULL_RUSH_PG = {"QB": 6.0, "RB": 15.0}

# Classification / candidacy thresholds. Kept here (not inline) so tuning is
# auditable and tests can import the exact cutoffs.
WATCHLIST_MIN_SCORE = 18.0     # below this a player is not a breakout candidate
EMERGING_MIN_SCORE = 42.0      # sustained role change large enough to headline
EMERGING_MIN_BASELINE_GAMES = 2

# Initial-role and quality gates. These are product semantics, not hidden magic
# numbers: one game can only be a watchlist; two held games can be provisional.
INITIAL_ONE_GAME_CAP = 35.0
INITIAL_PERSISTENT_CAP = 45.0
INITIAL_PERSISTENT_CAP_STEP = 5.0   # extra headroom per independent supporting signal
INITIAL_PERSISTENT_CAP_MAX = 60.0   # evidence-scaled ceiling for multi-game initial roles
INITIAL_ROLE_DISCOVERY_MIN = 35.0
MIN_SUPPORTING_SIGNALS = 2
ROLE_QUALITY_FLOORS = {
    "WR": {"target_share": 15.0, "targets_pg": 5.0},
    "TE": {"target_share": 15.0, "targets_pg": 5.0},
    "RB": {"carry_opportunity_pg": 10.0, "targets_pg": 3.0},
    "QB": {"dropback_share": 75.0, "pass_att_pg": 24.0, "rush_pg": 4.0},
}

# Absolute-role anchors. The weighted averages are naturally bounded 0..100;
# unavailable inputs are omitted and reduce confidence rather than becoming 0.
# weekly-v8: the routes entries are gone (see the version note) and the
# surviving weights are rescaled to sum to 1.0 - the isolated v8 routes
# backtest (2022-2025 cache replays) showed redistribution beating zeroing
# on precision(useful), the harness's product-value read (+.050 overall,
# +.047 in the pre-production slice, up at every position), at a small
# precision(usage) cost (-.010); zeroing changed no breakout score at all,
# because the dead leg was already contributing 0 points.
CURRENT_ROLE_WEIGHTS = {
    "WR": {"target_share": .58, "targets_pg": .42},
    "TE": {"target_share": .64, "targets_pg": .36},
    "RB": {"carry_opportunity_pg": .71, "targets_pg": .29},
    "QB": {"dropback_share": .45, "pass_att_pg": .40, "rush_pg": .15},
}

# Role-change (growth) budget per position, consumed by _position_signals.
# weekly-v8: route_participation (.35 WR/TE) and routes_pg (.08 RB) are
# removed with the routes leg; surviving weights are rescaled to sum to
# 1.0 per the isolated-backtest decision recorded above.
ROLE_CHANGE_WEIGHTS = {
    "WR": {"target_share": .54, "targets_pg": .34,
           "high_value_opportunities_pg": .12},
    "TE": {"target_share": .54, "targets_pg": .34,
           "high_value_opportunities_pg": .12},
    "RB": {"carry_opportunity_pg": .65, "targets_pg": .24,
           "high_value_opportunities_pg": .11},
    "QB": {"dropback_share": .35, "pass_att_pg": .45, "rush_pg": .20},
}

# Brief Step 3 (named-test library): season-to-date profile tests for
# weekly growth calls. Legs are adjusted shares aggregated over PLAYED
# games only - the played_weeks_share_map convention: summed player stat
# over games played divided by the team's summed stat over the same
# games. Team totals are reconstructed from the player's own stored
# weekly shares (team = player / share), the only team totals the
# weekly rows carry. WR 22/25 and RB 60/10 are the library's validated
# incumbent tests; TE 15/15 validated at watchlist grade only (exactly
# one validation-era hit), so it can flag a watchlist note and can never
# hold or earn a tier. QB has no validated test and gets no legs.
PROFILE_TESTS = {
    "WR": (("adj_target_share", 22.0), ("adj_air_share", 25.0)),
    "RB": (("snap_share", 60.0), ("adj_target_share", 10.0)),
}
PROFILE_WATCHLIST_TESTS = {
    "TE": (("adj_target_share", 15.0), ("adj_air_share", 15.0)),
}
# The rolling backtest's pre-production slice (Addendum 2): a call is
# pre-production when the baseline-window PPG sits below these lines.
# Only pre-production calls are tiered by profile match - on already-
# producing players a match is incumbency and earns nothing.
PRE_PRODUCTION_PPG = {"WR": 15.0, "RB": 14.0}

# A single game's fantasy output this many times the baseline, with no matching
# usage growth, is flagged as efficiency/TD-driven rather than a role change.
FANTASY_SPIKE_RATIO = 1.8

# weekly-v7: fast-track cap, staleness decay/expiry (fix-design.md S1/S3).
FAST_TRACK_CAP = 55.0
STALE_DECAY_PER_WEEK = 0.85
STALE_EXPIRY_WEEKS = 3

# weekly-v7.1 (Fix 2): rush-first RB floor. The RB emerging floor anchor for
# carry opportunity is 10.0 opp/g (ROLE_QUALITY_FLOORS); _absolute_role_score
# treats 2x a floor as a full role. A back at >= 1.5x the carry anchor with
# at least half his team's snaps has a starter-level rushing role even when
# his receiving work is below the 3.0 targets/g second-hit requirement.
RUSH_FIRST_CARRY_OPP_PG = 15.0    # 1.5 x ROLE_QUALITY_FLOORS["RB"]["carry_opportunity_pg"]
RUSH_FIRST_MIN_SNAP_PCT = 50.0

# Two-tier board (Option A): a surfaced call is Confirming when the player
# had already posted a starter-tier week at/before the call or the Recap
# Risk Index reaches the flag line; otherwise it is Breaking Out. Tier is
# computed from these call-time fields for every call, whatever path
# surfaced it (tier is decoupled from call path).
STARTER_TIER_CUTOFFS = {"QB": 12, "RB": 24, "WR": 24, "TE": 12}
RECAP_RISK_CONFIRMING_MIN = 40.0
TIER_BREAKING_OUT = "breaking_out"
TIER_CONFIRMING = "confirming"
TIER_LABELS = {TIER_BREAKING_OUT: "Breaking Out", TIER_CONFIRMING: "Confirming"}


# Production-quality confidence modifier (v6). The breakout score stays purely
# role-based; confidence additionally asks whether the player is PRODUCING
# with the role. The signal is the recent window's per-game PPR points over
# expected (``ppr_over_expected``, merged onto weekly rows by the runner from
# player_weekly_advanced_metrics). Each +1.0 of over-expectation per game is
# worth this many confidence points, bounded so production can corroborate or
# warn but never dominate the trust read. Missing data adjusts by exactly 0.
QUALITY_POINTS_PER_OVER_EXPECTED = 2.0
QUALITY_MAX_ADJUSTMENT = 10.0


# =============================================================================
# small numeric helpers - all preserve "unknown" (None) rather than inventing 0
# =============================================================================

def _num(v: Any) -> Optional[float]:
    """Coerce to float, but keep None/'' as None (unknown). Never turns a missing
    value into 0.0."""
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f


def _mean_present(rows: Sequence[Dict], key: str) -> Tuple[Optional[float], int]:
    """Mean of the present (non-None) values of ``key`` across rows.

    Returns (mean_or_None, count_present). Missing values are excluded from both
    the sum and the divisor, so a share that is unknown in some weeks does not
    drag the average toward zero.
    """
    vals = [_num(r.get(key)) for r in rows]
    present = [v for v in vals if v is not None]
    if not present:
        return None, 0
    return sum(present) / len(present), len(present)


# _clamp imported from utils.core (cleanup Batch 1 dedup).


def _initial_persistent_cap(supporting_signals: int) -> float:
    """Evidence-scaled ceiling for multi-game initial-role scores.

    A fixed 45 pinned every rookie at exactly the same number; stronger
    independent evidence now earns headroom instead of all provisional
    breakouts tying at the cap."""
    steps = max(0, int(supporting_signals or 0))
    return min(INITIAL_PERSISTENT_CAP_MAX,
               INITIAL_PERSISTENT_CAP + INITIAL_PERSISTENT_CAP_STEP * steps)


def _round(v: Optional[float], n: int = 1) -> Optional[float]:
    return None if v is None else round(v, n)


# =============================================================================
# game-status classification
# =============================================================================
# player_weekly_metrics only stores weeks a player was active with usage, so an
# absent week is either a bye, an inactive game, or missing data. We disambiguate
# with the team's played-week set when it is available.

STATUS_ACTIVE = "active"
STATUS_ACTIVE_NO_USAGE = "active_no_usage"
STATUS_BYE = "bye"
STATUS_INACTIVE = "inactive"
STATUS_MISSING = "missing"


def classify_week_status(
    row: Optional[Dict],
    week: int,
    team_weeks_played: Optional[set] = None,
) -> str:
    """Label one week for one player.

    ``row`` is the player's ``player_weekly_metrics`` row for that week, or None.
    ``team_weeks_played`` is the set of weeks the player's team actually played
    (from the schedule); when provided it separates byes from inactives.
    """
    if row is not None:
        snaps = _num(row.get("snaps")) or 0.0
        targets = _num(row.get("targets")) or 0.0
        carries = _num(row.get("carries")) or 0.0
        pass_att = _num(row.get("pass_att")) or 0.0
        if snaps <= 0 and targets <= 0 and carries <= 0 and pass_att <= 0:
            return STATUS_ACTIVE_NO_USAGE
        return STATUS_ACTIVE
    if team_weeks_played is not None:
        if week not in team_weeks_played:
            return STATUS_BYE
        return STATUS_INACTIVE
    return STATUS_MISSING


# =============================================================================
# trend windows
# =============================================================================

def split_windows(
    active_rows: Sequence[Dict],
    recent_max: int = RECENT_MAX,
    baseline_max: int = BASELINE_MAX,
) -> Tuple[List[Dict], List[Dict]]:
    """Split a player's active weekly rows (oldest first) into non-overlapping
    recent and baseline windows.

    The baseline is the full season to date (season-long culmination); the
    recent window is the past few weeks so emerging role changes surface
    quickly without single-game noise dominating:

        1 game  -> recent=1, baseline=0   (provisional; caller supplies a prior baseline)
        2-4     -> recent=2, baseline=rest (season to date before recent)
        5+      -> recent=3, baseline=rest of season before recent
    """
    rows = list(active_rows)
    n = len(rows)
    if n == 0:
        return [], []
    if n == 1:
        return rows[-1:], []
    if n <= 4:
        return rows[-2:], rows[:-2]
    r = min(recent_max, 3)
    recent = rows[n - r:]
    baseline = rows[: n - r]
    return recent, baseline


# =============================================================================
# per-signal growth scoring
# =============================================================================

def _share_growth(baseline: Optional[float], recent: Optional[float], *, allow_initial: bool = True) -> Dict[str, Any]:
    """Score growth in a 0-100 team-share metric (snap share, target share).

    Rewards BOTH the change and the resulting workload level, so a 45%->65% move
    (bigger role, bigger jump) outranks 5%->15%. The resulting-level term only
    applies when there was actual growth, so an already-established starter who
    holds steady scores 0 - this board is about role *change*, not role size.
    """
    out = {
        "baseline": _round(baseline), "recent": _round(recent),
        "delta": None, "points": 0.0, "available": recent is not None,
    }
    if recent is None:
        return out
    if baseline is None:
        # This is an initial-role observation, not growth from zero.  Give a
        # useful but deliberately conservative workload-level signal; the final
        # provisional score is capped too.  Most importantly, baseline/delta
        # remain null in stored evidence and in the UI.
        out["points"] = (round(_clamp(recent / 75.0 * 45.0, 0.0, 45.0), 1)
                         if allow_initial else 0.0)
        out["initial_role"] = True
        return out
    delta = recent - baseline
    out["delta"] = _round(delta)
    if delta <= 0:
        return out
    delta_pts = _clamp(delta / 25.0 * 60.0, 0.0, 60.0)     # +25pp -> 60
    # The resulting-level bonus scales with how *meaningful* the growth is, so a
    # trivial +1pp wiggle on an established 55%-snap starter does not unlock the
    # full "grew into a big role" credit. Full level bonus needs ~15pp of growth.
    level_frac = _clamp(delta / 15.0, 0.0, 1.0)
    level_pts = _clamp(recent / 100.0 * 40.0, 0.0, 40.0) * level_frac
    out["points"] = round(delta_pts + level_pts, 1)
    return out


def _count_growth(baseline: Optional[float], recent: Optional[float], full: float,
                  *, allow_initial: bool = True) -> Dict[str, Any]:
    """Score growth in a per-game *count* metric (targets, carry+target
    opportunity, pass attempts) against a position "full workload" anchor.

    Counts are secondary to shares because a team that simply runs more plays
    inflates everyone's counts; the share signals carry the team-normalized role
    read, and this adds workload magnitude on top.
    """
    out = {
        "baseline": _round(baseline), "recent": _round(recent),
        "delta": None, "points": 0.0, "available": recent is not None,
    }
    if recent is None:
        return out
    if baseline is None:
        out["points"] = (round(_clamp(recent / full * 35.0, 0.0, 35.0), 1)
                         if allow_initial else 0.0)
        out["initial_role"] = True
        return out
    delta = recent - baseline
    out["delta"] = _round(delta)
    if delta <= 0:
        return out
    delta_pts = _clamp(delta / (full * 0.5) * 60.0, 0.0, 60.0)   # +half a full load -> 60
    # Level bonus scaled by growth significance (full at ~35% of a full workload
    # gained), so a negligible count bump on an already-busy player scores small.
    level_frac = _clamp(delta / (full * 0.35), 0.0, 1.0)
    level_pts = _clamp(recent / full * 40.0, 0.0, 40.0) * level_frac
    out["points"] = round(delta_pts + level_pts, 1)
    return out


def _weighted_score(signals: Dict[str, Dict[str, Any]], weights: Dict[str, float]) -> float:
    """Fixed, explicit 0-100 contribution budget.

    Missing optional evidence contributes nothing rather than re-scaling the
    remaining signals to a larger maximum (the renormalize path in
    _position_signals is the one explicit exception, used by the jump
    window). Thus red-zone detail can support a result but can never
    create a 100.
    """
    return sum(weights[key] * float((signals.get(key) or {}).get("points") or 0.0)
               for key in weights)


def _blend(parts: Sequence[Tuple[float, Optional[float]]]) -> float:
    """Weighted blend that skips unknown (None) components and renormalizes the
    remaining weights to 1.0, so missing evidence is simply absent rather than
    a constant middle-drag on every score."""
    known = [(w, v) for w, v in parts if v is not None]
    total = sum(w for w, _ in known)
    if not known or total <= 0:
        return 0.0
    return sum(w / total * float(v) for w, v in known)


def _absolute_role_score(position: str, signals: Dict[str, Dict[str, Any]]) -> float:
    """Fantasy relevance of the resulting role, independent of role change."""
    floors = ROLE_QUALITY_FLOORS.get(position, {})
    weights = CURRENT_ROLE_WEIGHTS.get(position, {})
    parts = []
    for key, weight in weights.items():
        recent = (signals.get(key) or {}).get("recent")
        floor = floors.get(key)
        if recent is None or not floor:
            continue
        # Twice the emerging floor represents a full 100-level role.
        parts.append((weight, _clamp(float(recent) / (2.0 * floor) * 100.0, 0.0, 100.0)))
    if not parts:
        return 0.0
    # Fixed weights: missing optional inputs cannot inflate the inputs that remain.
    return round(sum(weight * value for weight, value in parts), 1)


def _signal_diagnostics(position: str, signals: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Independent support/conflict accounting, not a count of every raw field."""
    groups = {
        "WR": (("target_share",), ("targets_pg",)),
        "TE": (("target_share",), ("targets_pg",)),
        "RB": (("carry_opportunity_pg",), ("targets_pg",), ("high_value_opportunities_pg",)),
        "QB": (("dropback_share",), ("pass_att_pg",), ("rush_pg",)),
    }.get(position, ())
    supporting = []
    conflicts = []
    for group in groups:
        positive = [key for key in group
                    if (((signals.get(key) or {}).get("delta") is not None and
                         float(signals[key]["delta"]) > 0) or
                        (signals.get(key) or {}).get("initial_role"))
                    and float(signals[key].get("points") or 0) >= 10.0]
        if positive:
            supporting.append(positive[0])
    # weekly-v8: the two route-based conflicts (snaps_up_routes_down,
    # targets_up_without_route_growth) are removed with the routes leg -
    # their delta input has not existed in production since 2026-10-05,
    # so they could never fire; no snap/target proxy replaces them.
    available_groups = sum(1 for group in groups if any((signals.get(k) or {}).get("available") for k in group))
    agreement = 100.0 * len(supporting) / max(1, available_groups)
    agreement -= 20.0 * len(conflicts)
    return {"supporting_signal_count": len(supporting), "supporting_signals": supporting,
            "conflicting_signals": conflicts,
            "signal_agreement_score": round(_clamp(agreement, 0.0, 100.0), 1)}


def _trend_profile(recent: List[Dict], position: str) -> Dict[str, Any]:
    key = "target_share" if position in ("WR", "TE") else "snap_pct"
    vals = [v for v in (_num(row.get(key)) for row in recent) if v is not None]
    if len(vals) < 2:
        return {"state": "one_game", "persistent": False, "score": 35.0}
    delta = vals[-1] - vals[-2]
    spread = max(vals) - min(vals)
    if delta < -max(5.0, vals[-2] * .20):
        return {"state": "reversal", "persistent": False, "score": 20.0}
    if spread <= max(8.0, sum(vals) / len(vals) * .20):
        return {"state": "elevated_and_held", "persistent": True, "score": 80.0}
    if delta > 0:
        return {"state": "consecutive_growth", "persistent": True, "score": 70.0}
    return {"state": "volatile", "persistent": False, "score": 40.0}


# =============================================================================
# per-position role signal assembly
# =============================================================================

def _pg(total: Optional[float], games: int) -> Optional[float]:
    if total is None or games <= 0:
        return None
    return total / games


def _rz_opportunities_pg(rows: List[Dict]) -> Optional[float]:
    """Red-zone opportunities per game.

    The weekly-metrics tables carry ``rz_targets``/``rz_carries`` rather than a
    precomputed ``red_zone_opportunities`` column, so sum the parts per game.
    A row that already carries ``red_zone_opportunities`` (e.g. backtest rows)
    keeps its own value. Missing in every row means unknown, not zero.
    """
    per_game = []
    for r in rows:
        direct = _num(r.get("red_zone_opportunities"))
        if direct is not None:
            per_game.append(direct)
            continue
        t = _num(r.get("rz_targets"))
        c = _num(r.get("rz_carries"))
        if t is None and c is None:
            continue
        per_game.append((t or 0.0) + (c or 0.0))
    if not per_game:
        return None
    return sum(per_game) / len(per_game)


def _position_signals(
    position: str,
    recent: List[Dict],
    baseline: List[Dict],
    *,
    initial_role: bool = False,
    renormalize: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """Compute per-signal growth detail and the combined role-change score for a
    position. Returns (signals, role_score) where role_score is 0-100.
    """
    rn = max(1, len(recent))
    bn = max(1, len(baseline))

    # Shares are already per-game (each row is one game); average the present ones.
    snap_r, _ = _mean_present(recent, "snap_pct")
    snap_b, _ = _mean_present(baseline, "snap_pct")
    tgtshare_r, _ = _mean_present(recent, "target_share")
    tgtshare_b, _ = _mean_present(baseline, "target_share")

    # Per-game counts: sum present values then divide by games in the window.
    def _count_pg(rows: List[Dict], key: str) -> Optional[float]:
        total, present = _mean_present(rows, key)
        return total  # _mean_present already returns per-present-row mean == per-game

    tgt_r = _count_pg(recent, "targets")
    tgt_b = _count_pg(baseline, "targets")
    car_r = _count_pg(recent, "carries")
    car_b = _count_pg(baseline, "carries")
    pass_r = _count_pg(recent, "pass_att")
    pass_b = _count_pg(baseline, "pass_att")
    dropbacks_r = _count_pg(recent, "team_dropbacks")
    dropbacks_b = _count_pg(baseline, "team_dropbacks")
    player_dropbacks_r = _count_pg(recent, "dropbacks")
    player_dropbacks_b = _count_pg(baseline, "dropbacks")
    dropback_share_r = (player_dropbacks_r / dropbacks_r * 100.0
                        if player_dropbacks_r is not None and dropbacks_r else None)
    dropback_share_b = (player_dropbacks_b / dropbacks_b * 100.0
                        if player_dropbacks_b is not None and dropbacks_b else None)
    rz_r = _rz_opportunities_pg(recent)
    rz_b = _rz_opportunities_pg(baseline)

    signals: Dict[str, Dict[str, Any]] = {}
    _role_weights: Optional[Dict[str, float]] = None
    snap = _share_growth(snap_b, snap_r, allow_initial=initial_role)
    signals["snap_share"] = snap

    if position in ("WR", "TE"):
        tshare = _share_growth(tgtshare_b, tgtshare_r, allow_initial=initial_role)
        tcount = _count_growth(tgt_b, tgt_r, _FULL_TARGETS_PG.get(position, 8.0),
                               allow_initial=initial_role)
        signals["target_share"] = tshare
        signals["targets_pg"] = tcount
        high_value = _count_growth(rz_b, rz_r, 3.0, allow_initial=initial_role)
        signals["high_value_opportunities_pg"] = high_value
        _role_weights = ROLE_CHANGE_WEIGHTS[position]
        role_score = _weighted_score(signals, _role_weights)

    elif position == "RB":
        # Opportunity = carries + targets per game (NOT touches: receptions depend
        # on completion outcomes, so touches understates a back's earned work).
        # Composite opportunity is only comparable when both constituents were
        # observed; a missing receiving/carry feed is not an observed zero.
        opp_r = None if (car_r is None or tgt_r is None) else car_r + tgt_r
        opp_b = None if (car_b is None or tgt_b is None) else car_b + tgt_b
        opp = _count_growth(opp_b, opp_r, _FULL_OPPORTUNITY_PG["RB"], allow_initial=initial_role)
        tcount = _count_growth(tgt_b, tgt_r, 4.0, allow_initial=initial_role)
        signals["carry_opportunity_pg"] = opp
        signals["targets_pg"] = tcount
        high_value = _count_growth(rz_b, rz_r, 3.0, allow_initial=initial_role)
        signals["high_value_opportunities_pg"] = high_value
        _role_weights = ROLE_CHANGE_WEIGHTS[position]
        role_score = _weighted_score(signals, _role_weights)

    elif position == "QB":
        signals["dropback_share"] = _share_growth(
            dropback_share_b, dropback_share_r, allow_initial=initial_role)
        pass_g = _count_growth(pass_b, pass_r, _FULL_PASS_ATT_PG["QB"], allow_initial=initial_role)
        rush_g = _count_growth(car_b, car_r, _FULL_RUSH_PG["QB"], allow_initial=initial_role)
        signals["pass_att_pg"] = pass_g
        signals["rush_pg"] = rush_g
        _role_weights = ROLE_CHANGE_WEIGHTS[position]
        role_score = _weighted_score(signals, _role_weights)

    else:
        role_score = _clamp(snap["points"], 0.0, 100.0)

    if renormalize and _role_weights:
        # weekly-v7.1 (Fix 1): a signal missing for DATA reasons (e.g. no
        # RZ feed) is unknown, not a zero. Renormalize the fixed weights
        # over the signals that are actually available - the same convention
        # _blend and _absolute_role_score already use for missing components.
        avail_w = sum(w for k, w in _role_weights.items()
                      if (signals.get(k) or {}).get("available"))
        if 0.0 < avail_w < 1.0:
            role_score = role_score / avail_w

    return signals, round(role_score, 1)


# =============================================================================
# confidence
# =============================================================================

def _sample_factor(recent_games: int, baseline_games: int) -> float:
    """0-1 from total games observed. Provisional 1-game samples land low; the
    table keeps gaining through a dozen games instead of saturating at 5 so
    confidence differentiates veterans from thin samples."""
    total = recent_games + baseline_games
    table = {0: 0.0, 1: 0.30, 2: 0.45, 3: 0.60, 4: 0.72, 5: 0.82,
             6: 0.86, 7: 0.89, 8: 0.91, 9: 0.93, 10: 0.94, 11: 0.95}
    return table.get(total, 0.96)


def _persistence_factor(recent: List[Dict], baseline: List[Dict], key: str) -> Optional[float]:
    """0-1: did the recent window hold up rather than being one spike? Every
    recent game at or above the baseline mean scores high; a lone spike scores
    low. None when the signal is unavailable."""
    b_mean, _ = _mean_present(baseline, key)
    r_vals = [v for v in (_num(r.get(key)) for r in recent) if v is not None]
    if not r_vals:
        return None
    if b_mean is None:
        return 0.5  # provisional: no baseline to persist against
    above = sum(1 for v in r_vals if v >= b_mean - 1e-9)
    return above / len(r_vals)


_FD_MIN_BASE = 8  # window attempts before a first-down rate is evidence


def _fd_rate(rows: Sequence[Dict[str, Any]], num_key: str, den_key: str):
    """Summed first-down rate over a window, plus the attempt base.
    Returns (None, base) when the FD feed is unobserved in the window -
    a missing feed is unknown, never a zero rate."""
    num = 0.0
    den = 0.0
    seen = False
    for row in rows:
        n = row.get(num_key)
        d = row.get(den_key)
        if n is None or d is None:
            continue
        seen = True
        num += float(n)
        den += float(d)
    if not seen or den <= 0:
        return None, den
    return num / den, den


def _first_down_quality(
    recent: List[Dict],
    baseline: List[Dict],
    position: Optional[str],
) -> Dict[str, Any]:
    """Brief Step 4: first-down legs for the production-quality read.

    WR/TE: first downs per target (the library's FD/target efficiency
    buckets - >= 0.30 strong, <= 0.20 a drag). RB: rushing first-down
    rate (the 60/10 test's companion leg). Sleeper carries rec_fd /
    rush_fd on every weekly row, so these legs run on data the feed
    actually has - unlike the routes leg removed in v8. The leg is a
    recent-vs-baseline delta bounded to +/-5 of the +/-10 quality
    budget, so first downs shade the over-expectation read instead of
    replacing it; a window needs >= _FD_MIN_BASE attempts before its
    rate counts as evidence.
    """
    empty = {"available": False, "adjustment": 0.0, "baseline_rate": None,
             "recent_rate": None, "basis": None}
    if position in ("WR", "TE"):
        num_key, den_key = "rec_first_downs", "targets"
        scale, basis = 50.0, "fd_per_target"
    elif position == "RB":
        num_key, den_key = "rush_first_downs", "carries"
        scale, basis = 100.0, "rush_fd_rate"
    else:
        return empty
    base_rate, base_den = _fd_rate(baseline, num_key, den_key)
    recent_rate, recent_den = _fd_rate(recent, num_key, den_key)
    if (base_rate is None or recent_rate is None
            or base_den < _FD_MIN_BASE or recent_den < _FD_MIN_BASE):
        return empty
    adjustment = _clamp((recent_rate - base_rate) * scale, -5.0, 5.0)
    return {"available": True, "adjustment": round(adjustment, 2),
            "baseline_rate": round(base_rate, 3),
            "recent_rate": round(recent_rate, 3), "basis": basis}


def _production_quality(
    recent: List[Dict],
    baseline: List[Dict],
    position: Optional[str] = None,
) -> Dict[str, Any]:
    """Recent-window production vs expectation, as a confidence modifier.

    Averages the per-week ``ppr_over_expected`` values (actual PPR minus
    opportunity-based expected PPR) over the same recent/baseline windows
    the role signals use. The adjustment keys on the RECENT mean: the
    expectation baseline is already 0 by construction, and the baseline
    mean is reported as context (was the player already producing?).

    No production data in the recent window -> ``available`` False and an
    adjustment of exactly 0.0: unknown production is neutral, never a
    penalty. Weeks missing the value are skipped, never read as 0.

    weekly-v8 adds the Step 4 first-down legs (see _first_down_quality):
    when the over-expectation feed is missing but FD data is present,
    the FD read alone makes the quality available; otherwise the two
    combine inside the same +/-QUALITY_MAX_ADJUSTMENT budget.
    """
    recent_q, _ = _mean_present(recent, "ppr_over_expected")
    baseline_q, _ = _mean_present(baseline, "ppr_over_expected")
    first_downs = _first_down_quality(recent, baseline, position)
    if recent_q is None:
        if first_downs["available"]:
            return {"baseline": _round(baseline_q), "recent": None,
                    "first_downs": first_downs,
                    "adjustment": first_downs["adjustment"],
                    "available": True}
        return {"baseline": _round(baseline_q), "recent": None,
                "first_downs": first_downs,
                "adjustment": 0.0, "available": False}
    adjustment = round(_clamp(
        recent_q * QUALITY_POINTS_PER_OVER_EXPECTED
        + first_downs["adjustment"],
        -QUALITY_MAX_ADJUSTMENT, QUALITY_MAX_ADJUSTMENT), 1)
    return {"baseline": _round(baseline_q), "recent": _round(recent_q),
            "first_downs": first_downs,
            "adjustment": adjustment, "available": True}


def _profile_legs(active_rows: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Season-to-date adjusted legs over played games only.

    adj_target_share / adj_air_share: summed player stat divided by the
    summed team stat over the same games, the team total reconstructed
    per week from the player's stored share (player / share). A week
    where the player produced (stat != 0) but the share is missing or
    zero makes the leg unavailable - the denominator cannot be known.
    A zero-stat / zero-share week contributes nothing to either sum.
    snap_share: summed snaps / summed team snaps from the stored
    columns. Any leg whose inputs are incomplete stays None: legs are
    never fabricated from a partial feed.
    """
    legs: Dict[str, Optional[float]] = {
        "adj_target_share": None, "adj_air_share": None, "snap_share": None}
    if not active_rows:
        return legs
    tgt = team_tgt = 0.0
    tgt_ok = True
    air = team_air = 0.0
    air_ok = True
    snaps = team_snaps = 0.0
    snaps_ok = True
    for row in active_rows:
        t = row.get("targets")
        ts = row.get("target_share")
        if t is None:
            tgt_ok = False
        else:
            t = float(t)
            if ts is not None and float(ts) > 0:
                tgt += t
                team_tgt += t / (float(ts) / 100.0)
            elif t != 0:
                tgt_ok = False
        a = row.get("rec_air_yards")
        ays = row.get("air_yards_share")
        if a is None:
            air_ok = False
        else:
            a = float(a)
            if ays is not None and float(ays) != 0:
                air += a
                team_air += a / (float(ays) / 100.0)
            elif a != 0:
                air_ok = False
        s = row.get("snaps")
        tsm = row.get("team_snaps")
        if s is None or tsm is None or float(tsm) <= 0:
            snaps_ok = False
        else:
            snaps += float(s)
            team_snaps += float(tsm)
    if tgt_ok and team_tgt > 0:
        legs["adj_target_share"] = tgt / team_tgt * 100.0
    if air_ok and team_air > 0:
        legs["adj_air_share"] = air / team_air * 100.0
    if snaps_ok and team_snaps > 0:
        legs["snap_share"] = snaps / team_snaps * 100.0
    return legs


def _profile_assessment(
    position: str,
    active_rows: Sequence[Dict[str, Any]],
    baseline_ppg: Optional[float],
) -> Dict[str, Any]:
    """Profile-match verdict for one scored player (brief Step 3).

    profile_match is True only when every leg of the position's test is
    observed and at/above its bar. profile_distance is the worst leg's
    deficit in percentage points (0.0 on a match, None when a leg is
    unobserved). pre_production is None for positions with no validated
    pre-production line (TE, QB) - those calls are never tiered.
    """
    legs = _profile_legs(active_rows)

    def evaluate(spec):
        if not spec:
            return False, None, {}
        detail: Dict[str, Dict[str, Any]] = {}
        worst = 0.0
        for key, bar in spec:
            value = legs.get(key)
            detail[key] = {
                "value": (round(value, 2) if value is not None else None),
                "threshold": bar,
            }
            if value is None:
                return False, None, detail
            worst = max(worst, bar - value)
        return worst <= 0.0, round(max(worst, 0.0), 2), detail

    match, distance, detail = evaluate(PROFILE_TESTS.get(position))
    watch, _wd, watch_detail = evaluate(PROFILE_WATCHLIST_TESTS.get(position))
    threshold = PRE_PRODUCTION_PPG.get(position)
    if threshold is None:
        pre_production = None
    elif baseline_ppg is None:
        pre_production = True  # no baseline window: nothing produced yet
    else:
        pre_production = baseline_ppg < threshold
    return {
        "profile_match": match,
        "profile_watchlist": watch,
        "profile_distance": distance,
        "profile_legs": detail or watch_detail,
        "pre_production": pre_production,
    }


def _compute_confidence(
    signals: Dict[str, Dict[str, Any]],
    recent: List[Dict],
    baseline: List[Dict],
    position: str,
    weeks_stale: int,
    provisional: bool,
) -> Tuple[float, Dict[str, Any]]:
    """Blend sample size, source coverage, freshness, persistence and signal
    agreement into a 0-100 confidence. This is deliberately NOT the breakout
    score and NOT presented as a calibrated probability - it is how much to trust
    the score given the evidence behind it."""
    recent_games = len(recent)
    baseline_games = len(baseline)

    sample = _sample_factor(recent_games, baseline_games)

    expected = [k for k in signals]
    available = [k for k, v in signals.items() if v.get("available")]
    coverage = (len(available) / len(expected)) if expected else 0.0

    freshness = _clamp(1.0 - 0.25 * max(0, weeks_stale), 0.0, 1.0)

    key = "snap_pct" if position == "QB" else (
        "target_share" if position in ("WR", "TE") else "snap_pct")
    persistence = _persistence_factor(recent, baseline, key)
    if persistence is None:
        persistence = 0.5

    # Agreement: how many scored signals point the same (positive) way.
    pos_signals = [v for v in signals.values() if v.get("available") and (v.get("points") or 0) > 0]
    scored = [v for v in signals.values() if v.get("available")]
    agreement = (len(pos_signals) / len(scored)) if scored else 0.0

    conf = 100.0 * (
        0.34 * sample +
        0.16 * coverage +
        0.16 * freshness +
        0.20 * persistence +
        0.14 * agreement
    )
    if provisional:
        # Smooth discount instead of a hard 35.0 cliff: provisional confidence
        # still varies with the underlying evidence instead of pinning every
        # thin-sample player at exactly the same number.
        conf *= 0.6
    conf = round(_clamp(conf, 0.0, 100.0), 1)
    detail = {
        "sample": round(sample, 3),
        "coverage": round(coverage, 3),
        "freshness": round(freshness, 3),
        "persistence": round(persistence, 3),
        "agreement": round(agreement, 3),
        "recent_games": recent_games,
        "baseline_games": baseline_games,
        "weeks_stale": weeks_stale,
    }
    return conf, detail


# =============================================================================
# deterministic explanations
# =============================================================================

_SIGNAL_LABELS = {
    "snap_share": ("Snap share", "%"),
    "target_share": ("Target share", "%"),
    "targets_pg": ("Targets/game", ""),
    "carry_opportunity_pg": ("Carries+targets/game", ""),
    "pass_att_pg": ("Pass attempts/game", ""),
    "rush_pg": ("Rush attempts/game", ""),
    # Display labels only: the engine no longer produces routes signals
    # (weekly-v8), but pre-v8 stored weekly rows carry them and the
    # board still renders those historical snapshots through this map.
    "routes_pg": ("Routes/game", ""),
    "route_participation": ("Route participation", "%"),
    "dropback_share": ("Dropback share", "%"),
    "high_value_opportunities_pg": ("Red-zone opportunities/game", ""),
}


def _fmt(v: Optional[float], unit: str) -> str:
    if v is None:
        return "n/a"
    if unit == "%":
        return f"{v:.0f}%"
    return f"{v:.1f}"


def _build_reasons(
    signals: Dict[str, Dict[str, Any]],
    recent_games: int,
    baseline_games: int,
) -> List[str]:
    """Deterministic, input-grounded reason strings. No adjectives that aren't
    derived from the numbers - e.g.
    'Snap share increased from 42% to 68% over the last 2 games.'"""
    window_phrase = (
        f"over the last {recent_games} game{'s' if recent_games != 1 else ''}"
    )
    # Rank scored signals by contribution.
    ranked = sorted(
        ((k, v) for k, v in signals.items() if k != "snap_share" and
         v.get("available") and (v.get("points") or 0) > 0),
        key=lambda kv: kv[1].get("points") or 0,
        reverse=True,
    )
    reasons: List[str] = []
    for key, sig in ranked[:3]:
        label, unit = _SIGNAL_LABELS.get(key, (key, ""))
        base = sig.get("baseline")
        rec = sig.get("recent")
        if base is None:
            reasons.append(
                f"{label} at {_fmt(rec, unit)} {window_phrase} "
                f"(no prior-window baseline yet)."
            )
        else:
            verb = "increased" if (rec or 0) >= (base or 0) else "changed"
            reasons.append(
                f"{label} {verb} from {_fmt(base, unit)} to {_fmt(rec, unit)} "
                f"{window_phrase}."
            )
    if not reasons:
        reasons.append("No meaningful usage growth versus the prior window.")
    return reasons


def _meaningful_role_for(position: str, signals: Dict[str, Dict[str, Any]]) -> bool:
    """Position role-floor check (same logic score_player applies to the
    standard window) evaluated on an arbitrary signal set - used for the
    v7 jump window."""
    floors = ROLE_QUALITY_FLOORS.get(position, {})
    hits = [k for k, f in floors.items()
            if (signals.get(k) or {}).get("recent") is not None
            and float(signals[k]["recent"]) >= f]
    if position in ("WR", "TE"):
        # weekly-v8: with the routes leg removed, the target-based floor
        # that production has effectively used since the routes feed died
        # (2026-10-05) is the rule, not the fallback.
        targets = float((signals.get("targets_pg") or {}).get("recent") or 0)
        tshare = float((signals.get("target_share") or {}).get("recent") or 0)
        return targets >= 5 and tshare >= 15
    if position == "QB":
        return ("dropback_share" in hits and
                ("pass_att_pg" in hits or "rush_pg" in hits))
    if "carry_opportunity_pg" in hits and len(hits) >= 2:
        return True
    # weekly-v7.1 rush-first path (see RUSH_FIRST_* constants)
    carry_recent = (signals.get("carry_opportunity_pg") or {}).get("recent")
    snap_recent = (signals.get("snap_share") or {}).get("recent")
    return (carry_recent is not None and float(carry_recent) >= RUSH_FIRST_CARRY_OPP_PG
            and snap_recent is not None and float(snap_recent) >= RUSH_FIRST_MIN_SNAP_PCT)


def _adequate_coverage_for(position: str, signals: Dict[str, Dict[str, Any]],
                           coverage: float) -> bool:
    if position in ("WR", "TE"):
        return bool((signals.get("target_share") or {}).get("available") and
                    (signals.get("targets_pg") or {}).get("available"))
    return coverage >= .5


def _recap_risk(*, trend_state, persistence, recent_ppg, baseline_ppg,
                   key_recent, key_baseline, recent_pts,
                   starter_before_window, injury_vacated, multi_week):
    """Recap Risk Index (fix-design.md S2). All inputs are at-call-time
    fields. Injury-vacated openings are exempt per Kaedon's ruling."""
    score = 0.0
    flags = []
    if trend_state in ("reversal", "volatile"):
        score += 25; flags.append("trend_reversal_or_volatile")
    if persistence is not None and persistence < 0.5:
        score += 20; flags.append("usage_persistence_below_0.5")
    if recent_ppg is not None and baseline_ppg not in (None, 0):
        ratio = recent_ppg / baseline_ppg
        usage_ratio = (key_recent / key_baseline
                       if key_recent is not None and key_baseline not in (None, 0) else None)
        if ratio >= 2.5 and usage_ratio is not None and ratio > 1.5 * usage_ratio:
            score += 25; flags.append("production_outrunning_opportunity")
    pts = [float(x) for x in recent_pts if x is not None]
    if pts and sum(pts) > 0 and max(pts) >= 0.65 * sum(pts):
        score += 15; flags.append("single_game_point_concentration")
    if starter_before_window:
        score += 15; flags.append("starter_tier_week_before_recent_window")
    if injury_vacated:
        score -= 30; flags.append("injury_vacated_exemption")
        if multi_week:
            score -= 10; flags.append("multi_week_absence_exemption")
    return max(0.0, score), flags


def positional_finishes(
    series_by_player: Dict[str, Sequence[Dict[str, Any]]],
) -> Dict[Tuple[str, int], int]:
    """{(player_id, week): positional finish} ranking each week's PPR
    points within the position across every player with a row that week.
    Pure helper for the runner/API tier computation; the rows are the
    same weekly-metrics rows the scorer consumes (each carries its own
    position and ppr_pts)."""
    by_week_pos: Dict[Tuple[int, str], List[Tuple[str, float]]] = {}
    for pid, rows in series_by_player.items():
        for r in rows:
            pos = str(r.get("position") or "").upper()
            pts = _num(r.get("ppr_pts"))
            wk = _num(r.get("week"))
            if pos not in STARTER_TIER_CUTOFFS or pts is None or wk is None:
                continue
            by_week_pos.setdefault((int(wk), pos), []).append((str(pid), pts))
    finishes: Dict[Tuple[str, int], int] = {}
    for (wk, pos), entries in by_week_pos.items():
        entries.sort(key=lambda e: -e[1])
        for i, (pid, _pts) in enumerate(entries, start=1):
            finishes[(pid, wk)] = i
    return finishes


def starter_tier_weeks(
    series_by_player: Dict[str, Sequence[Dict[str, Any]]],
    finishes: Optional[Dict[Tuple[str, int], int]] = None,
) -> Dict[str, List[int]]:
    """{player_id: [weeks]} the player posted a starter-tier weekly
    finish (QB top 12, RB/WR top 24, TE top 12 by PPR points)."""
    if finishes is None:
        finishes = positional_finishes(series_by_player)
    out: Dict[str, List[int]] = {}
    for pid, rows in series_by_player.items():
        weeks = []
        for r in rows:
            pos = str(r.get("position") or "").upper()
            wk = _num(r.get("week"))
            if pos not in STARTER_TIER_CUTOFFS or wk is None:
                continue
            if finishes.get((str(pid), int(wk)), 999) <= STARTER_TIER_CUTOFFS[pos]:
                weeks.append(int(wk))
        out[str(pid)] = sorted(weeks)
    return out


def assign_tier(starter_tier_before_call: bool,
                recap_risk_score: Optional[float]) -> str:
    """Two-tier label (Option A), decoupled from call path: Confirming
    iff the player had already posted a starter-tier week at/before the
    call OR the Recap Risk Index reaches the flag line; Breaking Out
    otherwise. Applied identically to standard and fast-track calls."""
    if starter_tier_before_call:
        return TIER_CONFIRMING
    if recap_risk_score is not None and float(recap_risk_score) >= RECAP_RISK_CONFIRMING_MIN:
        return TIER_CONFIRMING
    return TIER_BREAKING_OUT


# =============================================================================
# top-level pure scorer
# =============================================================================

def score_player(
    player: Dict[str, Any],
    weekly_rows: Sequence[Dict[str, Any]],
    *,
    prior_baseline: Optional[Dict[str, Any]] = None,
    injury_context: Optional[Dict[str, Any]] = None,
    team_weeks_played: Optional[set] = None,
    cutoff_week: Optional[int] = None,
) -> Dict[str, Any]:
    """Score one player from current-season weekly usage. Pure and DB-free.

    Args:
        player: {player_id, player_name, team, position, ...}
        weekly_rows: that player's player_weekly_metrics rows for the season,
            any order; each is a dict with week/snap_pct/snaps/targets/carries/
            pass_att/target_share/ppr_pts. Only active weeks appear (the builder
            drops inactive ones), which is why absent weeks are classified via
            team_weeks_played.
        prior_baseline: optional prior-season per-game usage
            {snap_pct, target_share, targets_pg, carries_pg, pass_att_pg} used as
            the baseline window ONLY when the player has too few current-season
            games. Rookies pass None and are handled provisionally.
        injury_context: optional {vacated: bool, source: str} indicating a
            teammate ahead is out - drives the "temporary opportunity" class.
        team_weeks_played: weeks the team played (for bye vs inactive labeling).
        cutoff_week: as-of week; rows after it are ignored (strict cutoff so
            historical scoring can never read future weeks).

    Returns a structured result dict (see module docstring).
    """
    position = (player.get("position") or "").upper()

    # Strict as-of cutoff: never read a week beyond the cutoff.
    rows = [dict(r) for r in weekly_rows if _num(r.get("week")) is not None]
    if cutoff_week is not None:
        rows = [r for r in rows if int(r["week"]) <= int(cutoff_week)]
    rows.sort(key=lambda r: int(r["week"]))

    # Active weeks only carry usage; that is what the windows compare.
    active = [r for r in rows if classify_week_status(r, int(r["week"]), team_weeks_played) in
              (STATUS_ACTIVE, STATUS_ACTIVE_NO_USAGE)]

    evaluated_weeks = [int(r["week"]) for r in active]
    recent, baseline = split_windows(active)

    baseline_source = "current_season"
    provisional = False

    # Too little current-season baseline: fall back to a prior-season baseline row
    # if one was supplied. Rookies (no prior) run provisionally on current data.
    prior_usable = bool(prior_baseline and any(
        prior_baseline.get(key) is not None for key in
        ("snap_pct", "target_share", "targets_pg", "carries_pg", "pass_att_pg")
    ))
    if len(baseline) == 0:
        provisional = True
        if prior_usable:
            baseline_source = "prior_season"
        else:
            baseline_source = "none"
    if not prior_usable and len(active) <= 2:
        # Two initial games can prove persistence, but are not yet a normal
        # baseline-to-recent comparison. Week 3 creates the first real window.
        provisional = True
        baseline_source = "none"
        recent, baseline = list(active), []

    # Build the baseline window. When falling back to prior season, synthesize a
    # single pseudo-game row from the per-game prior values so the same signal
    # math applies.
    baseline_rows = list(baseline)
    if baseline_source == "prior_season" and prior_baseline:
        baseline_rows = [{
            "week": 0,
            "snap_pct": prior_baseline.get("snap_pct"),
            "target_share": prior_baseline.get("target_share"),
            "targets": prior_baseline.get("targets_pg"),
            "carries": prior_baseline.get("carries_pg"),
            "pass_att": prior_baseline.get("pass_att_pg"),
        }]

    score_basis = "initial_role" if baseline_source == "none" else "role_change"
    signals, raw_role_change = _position_signals(
        position, recent, baseline_rows, initial_role=(score_basis == "initial_role"))
    role_change_score = None if score_basis == "initial_role" else raw_role_change
    current_role_score = _absolute_role_score(position, signals)
    diagnostics = _signal_diagnostics(position, signals)
    trend = _trend_profile(active[-3:], position)

    # A cache miss alone never means rookie.
    years_exp = _num(player.get("years_exp"))
    rookie_year = _num(player.get("rookie_year"))
    draft_year = _num(player.get("draft_year") or player.get("draft_yr"))
    season = _num(player.get("season"))
    is_rookie = bool(years_exp == 0 or (season is not None and
                     (rookie_year == season or draft_year == season)))

    draft_round = _num(player.get("draft_round"))
    depth_order = _num(player.get("depth_chart_order"))
    expected_role = None
    expectation_inputs = []
    if depth_order is not None:
        expected_role = _clamp(85.0 - 20.0 * (depth_order - 1.0), 15.0, 85.0)
        expectation_inputs.append("preseason_depth_chart")
    if is_rookie and draft_round is not None:
        draft_expectation = _clamp(85.0 - 10.0 * (draft_round - 1.0), 20.0, 85.0)
        expected_role = (draft_expectation if expected_role is None else
                         (expected_role + draft_expectation) / 2.0)
        expectation_inputs.append("draft_capital")
    # No expectation data means unknown, not neutral: a missing depth chart or
    # draft slot is not a 50. The final blends drop the unknown component and
    # renormalize instead of injecting a constant middle-drag.
    expectation_delta_score = (None if expected_role is None else
                               _clamp(50.0 + current_role_score - expected_role, 0.0, 100.0))

    prior_level = None
    if prior_usable:
        prior_values = [prior_baseline.get(k) for k in ("snap_pct", "target_share")
                        if prior_baseline.get(k) is not None]
        prior_level = max(prior_values, default=None)
    established_evidence = False
    if prior_usable:
        if position in ("WR", "TE"):
            established_evidence = any((prior_baseline.get(key) or 0) >= floor for key, floor in
                                       (("snap_pct", 60), ("target_share", 15), ("targets_pg", 5)))
        elif position == "RB":
            established_evidence = ((prior_baseline.get("snap_pct") or 0) >= 55 or
                                    (prior_baseline.get("carries_pg") or 0) +
                                    (prior_baseline.get("targets_pg") or 0) >= 12)
        elif position == "QB":
            established_evidence = ((prior_baseline.get("snap_pct") or 0) >= 75 or
                                    (prior_baseline.get("pass_att_pg") or 0) >= 24)
    # A missing prior-season cache must not turn a known veteran into a career
    # breakout.  Use independent career/age evidence as well as usage history.
    career_games = _num(player.get("career_games")) or 0
    career_starts = _num(player.get("career_starts")) or 0
    career_seasons = _num(player.get("career_seasons")) or 0
    age = _num(player.get("age"))
    veteran_by_career = bool(
        (years_exp is not None and years_exp >= 4) or career_seasons >= 4 or
        career_games >= 48 or career_starts >= 32 or
        (age is not None and age >= (29 if position == "QB" else 27)) or
        (_num(player.get("prior_fantasy_ppg")) or 0) >= 10
    )
    established_evidence = established_evidence or veteran_by_career
    established_role_penalty = 35.0 if established_evidence else (
        min(35.0, (prior_level - 55.0) * 1.4)
        if prior_level is not None and prior_level >= 60.0 else 0.0)
    novelty_basis = (role_change_score if role_change_score is not None
                     else expectation_delta_score)
    # Novelty measures surprise against an established role. With no established
    # baseline (penalty 0) it identically echoes the change score, so including
    # it would double-count change in the final blend. Leave it unknown there;
    # _blend already drops unknown components and renormalizes.
    novelty = (None if novelty_basis is None or established_role_penalty <= 0 else
               _clamp(novelty_basis - established_role_penalty, 0.0, 100.0))
    established_role_score = _clamp(
        (70.0 if established_evidence else 0.0) + min(30.0, float(prior_baseline.get("games") or 0) * 2.0)
        if prior_baseline else 0.0, 0.0, 100.0)

    # ── weekly-v7: dual (jump) window + fast-track gate ─────────────
    # Jump window: recent = last 2 active games, baseline = everything before
    # them (falling back to the standard baseline rows - e.g. the prior-season
    # pseudo-row - when the player has only the 2 jump games).
    if len(active) >= 2:
        jump_recent = list(active[-2:])
        jump_baseline_active = list(active[:-2])
    else:
        jump_recent, jump_baseline_active = list(active), []
    jump_baseline_rows = jump_baseline_active if jump_baseline_active else list(baseline_rows)
    jump_signals, jump_role_raw = _position_signals(
        position, jump_recent, jump_baseline_rows,
        initial_role=(score_basis == "initial_role"), renormalize=True)
    jump_change_score = None if score_basis == "initial_role" else jump_role_raw
    jump_diag = _signal_diagnostics(position, jump_signals)
    jump_current_role = _absolute_role_score(position, jump_signals)
    _pkey = "snap_pct" if position == "QB" else (
        "target_share" if position in ("WR", "TE") else "snap_pct")
    jump_persistence = _persistence_factor(jump_recent, jump_baseline_rows, _pkey)
    meaningful_jump = _meaningful_role_for(position, jump_signals)
    adequate_jump = _adequate_coverage_for(
        position, jump_signals,
        (sum(1 for v in jump_signals.values() if v.get("available")) /
         max(1, len(jump_signals))))
    garbage_jump = bool(jump_recent and any(bool(r.get("garbage_time")) for r in jump_recent))
    novelty_jump = (None if jump_change_score is None or established_role_penalty <= 0
                    else _clamp(jump_change_score - established_role_penalty, 0.0, 100.0))
    expectation_jump = (None if expected_role is None else
                        _clamp(50.0 + jump_current_role - expected_role, 0.0, 100.0))
    # Novelty/expectation gate element: passes on novelty >= 15 or expectation
    # >= 50. When BOTH inputs are unknown (no depth-chart / draft-capital data
    # reaches the scorer - true of the offline reconstruction caches), the
    # element is not evaluable and, per the engine's missing-evidence
    # philosophy (unknown components drop out rather than fail), does not
    # block. Recorded as novelty_expectation_evaluable in the evidence.
    novelty_expectation_evaluable = not (novelty_jump is None and expectation_jump is None)
    novelty_elem_ok = bool(
        (novelty_jump is not None and novelty_jump >= 15) or
        (expectation_jump is not None and expectation_jump >= 50) or
        not novelty_expectation_evaluable)
    fast_track_gate = bool(
        score_basis == "role_change" and len(jump_recent) >= 2 and jump_baseline_rows
        and meaningful_jump and jump_diag["supporting_signal_count"] >= 2
        and not jump_diag["conflicting_signals"]
        and jump_persistence is not None and jump_persistence >= 0.5
        and not established_evidence and not garbage_jump and adequate_jump
        and novelty_elem_ok)
    jump_recent_ppg, _ = _mean_present(jump_recent, "ppr_pts")
    jump_baseline_ppg, _ = _mean_present(jump_baseline_rows, "ppr_pts")
    if (jump_recent_ppg is not None and jump_baseline_ppg not in (None, 0)
            and jump_change_score is not None):
        _prod_idx = _clamp((jump_recent_ppg / jump_baseline_ppg - 1.0) * 50.0, 0.0, 100.0)
        divergence_score = _clamp(jump_change_score - _prod_idx, 0.0, 100.0)
    else:
        divergence_score = None

    # ── fantasy context: opportunity BEFORE production ────────────────────────
    # ppr is never part of the score. We only use it to (a) report and (b) flag a
    # points spike unmatched by role growth as a risk, so a TD/long-play game
    # doesn't masquerade as a breakout.
    recent_ppg, _ = _mean_present(recent, "ppr_pts")
    baseline_ppg, _ = _mean_present(baseline_rows, "ppr_pts")
    spike_without_role = False
    if (recent_ppg is not None and baseline_ppg not in (None, 0)
            and recent_ppg >= baseline_ppg * FANTASY_SPIKE_RATIO
            and (role_change_score or 0) < WATCHLIST_MIN_SCORE):
        spike_without_role = True

    weeks_stale = 0
    if cutoff_week is not None and evaluated_weeks:
        weeks_stale = max(0, int(cutoff_week) - evaluated_weeks[-1])

    confidence, conf_detail = _compute_confidence(
        signals, recent, baseline_rows, position, weeks_stale, provisional
    )
    # Production quality (v6): producing above expectation with the new role
    # corroborates it; producing well below warns the role may not hold. This
    # moves confidence only - the breakout score above stays role-based.
    production_quality = _production_quality(recent, baseline_rows, position)
    conf_detail["production_quality"] = production_quality
    if fast_track_gate:
        # weekly-v7: producing already is not evidence a *prediction* is
        # right; the v6 production-quality bonus is zeroed for fast-track
        # (predictive) calls. Held-trend calls keep it unchanged, because
        # for a confirmation production genuinely is the evidence.
        production_quality = dict(production_quality, adjustment=0.0,
                                  zeroed_for_predictive_tier=True)
        conf_detail["production_quality"] = production_quality
    confidence = round(_clamp(
        confidence - 7.5 * len(diagnostics["conflicting_signals"])
        + production_quality["adjustment"], 0.0, 100.0), 1)

    # Explainable component view. These are evidence summaries, not calibrated
    # probabilities. Missing optional RZ data remains unavailable rather
    # than being represented as a zero observation.
    available_points = [float(v.get("points") or 0) for v in signals.values() if v.get("available")]
    opportunity_jump = max(available_points, default=0.0)
    expected_recent = []
    for sig in signals.values():
        if sig.get("available") and sig.get("recent") is not None and sig.get("baseline") is not None:
            expected_recent.append(max(0.0, float(sig["recent"]) - float(sig["baseline"])))
    unexpected_usage = _clamp((sum(expected_recent) / max(1, len(expected_recent))) * 8.0, 0.0, 100.0)
    hv = signals.get("high_value_opportunities_pg", {})
    high_value_score = float(hv.get("points") or 0.0) if hv.get("available") else None

    # ── classification: separate from score & confidence ─────────────────────
    injury_vacated = bool(injury_context and injury_context.get("vacated"))
    starter_returning = bool(injury_context and injury_context.get("starter_returning"))
    garbage_time = bool(recent and any(bool(r.get("garbage_time")) for r in recent))
    sustainability = .55 * trend["score"] + .45 * (100.0 * conf_detail["persistence"])
    if injury_vacated:
        sustainability += 15.0 if (injury_context or {}).get("multi_week") else -10.0
    if (injury_context or {}).get("starter_returned") and trend["persistent"]:
        sustainability += 15.0
    if starter_returning:
        sustainability -= 30.0
    if garbage_time:
        sustainability -= 35.0
    sustainability = round(_clamp(sustainability, 0.0, 100.0), 1)

    call_path = "standard"
    if score_basis == "initial_role":
        # Initial-role formula: current relevance dominates; novelty can reward
        # an unexpected late-round/depth-chart rise, but cannot fabricate change.
        # Unknown components (e.g. no expectation data) are dropped and the
        # remaining weights renormalize rather than injecting a flat 50.
        final_score = _blend([
            (0.55, current_role_score),
            (0.20, sustainability),
            (0.15, expectation_delta_score),
            (0.10, diagnostics["signal_agreement_score"]),
        ])
        cap = (INITIAL_ONE_GAME_CAP if len(active) <= 1
               else _initial_persistent_cap(diagnostics["supporting_signal_count"]))
        if not is_rookie and not expectation_inputs:
            # A missing cache match is not rookie evidence. Unknown-history
            # veterans remain visible at the low watchlist edge without being
            # rewarded as surprising debuts.
            cap = min(cap, WATCHLIST_MIN_SCORE - 0.1)
        final_score = min(final_score, cap)
    else:
        change_score = float(role_change_score or 0)
        # A lone unheld game (or volatile usage) is weaker breakout evidence
        # than a held multi-week role change. Discount the change component
        # modestly so one-game spikes rank below sustained breakouts without
        # being disqualified outright.
        if trend["state"] in ("one_game", "volatile") and len(recent) <= 2:
            change_score *= 0.80
        final_score = _blend([
            (0.50, change_score),
            (0.20, current_role_score),
            (0.10, sustainability),
            (0.10, novelty),
            (0.10, expectation_delta_score),
        ])
        final_score = max(0.0, final_score - 5.0 * len(diagnostics["conflicting_signals"]))
        # Supporting context can rank a real change; it cannot manufacture one.
        final_score *= min(1.0, change_score / WATCHLIST_MIN_SCORE)
        # weekly-v7 fast track: re-blend on the jump window with the
        # divergence component, no 0.80-style discount, capped at
        # FAST_TRACK_CAP. Only replaces the standard score when it is
        # higher (a call that also confirms via the held trend keeps its
        # score), and only takes over the score / call_path when the
        # standard score is below the emerging line - a call the standard
        # path already confirms at >= EMERGING stays a standard call even
        # if the fast blend is a rounding-level amount higher.
        if fast_track_gate and jump_change_score is not None:
            _ft = _blend([
                (0.45, float(jump_change_score)),
                (0.10, jump_current_role),
                (0.15, divergence_score),
                (0.10, sustainability),
                (0.10, novelty_jump),
                (0.10, expectation_jump),
            ])
            _ft *= min(1.0, float(jump_change_score) / WATCHLIST_MIN_SCORE)
            _ft = min(_ft, FAST_TRACK_CAP)
            if _ft > final_score and final_score < EMERGING_MIN_SCORE:
                final_score = _ft
                call_path = "fast_track"
    final_score = round(final_score, 1)
    pre_provisional_adjustment_score = final_score
    if len(active) == 1:
        # Continuous shrinkage preserves ranking separation; the ceiling is a
        # last-resort guard rather than the normal destination for every debut.
        final_score *= .68
        final_score = min(final_score, 39.5 if not established_evidence else 17.9)
    if garbage_time:
        final_score = round(final_score * .25, 1)
    # weekly-v7 staleness: evidence that stopped moving decays, then expires.
    stale_expired = weeks_stale >= STALE_EXPIRY_WEEKS
    if weeks_stale > 0:
        final_score = round(final_score * (STALE_DECAY_PER_WEEK ** weeks_stale), 1)
    # Provisionals are already penalized for thin samples twice over (capped or
    # shrunk score, discounted confidence); soften the confidence multiplier so
    # the ranking does not double-count the same uncertainty.
    conf_weight = .15 if provisional else .25
    ranking_score = round(final_score * ((1.0 - conf_weight) + conf_weight * confidence / 100.0), 1)

    floors = ROLE_QUALITY_FLOORS.get(position, {})
    quality_hits = [key for key, floor in floors.items()
                    if (signals.get(key) or {}).get("recent") is not None
                    and float(signals[key]["recent"]) >= floor]
    targets = float((signals.get("targets_pg") or {}).get("recent") or 0)
    target_share = float((signals.get("target_share") or {}).get("recent") or 0)
    if position in ("WR", "TE"):
        # weekly-v8: the routes leg is removed (its feed died 2026-10-05),
        # so the target-based receiving floor - the fallback production has
        # actually run on since then - is the rule.
        meaningful_role = (targets >= 5 and target_share >= 15)
    elif position == "QB":
        meaningful_role = ("dropback_share" in quality_hits and
                           ("pass_att_pg" in quality_hits or "rush_pg" in quality_hits))
    else:
        # weekly-v7.1: standard two-hit floor OR the rush-first path
        _carry_recent = (signals.get("carry_opportunity_pg") or {}).get("recent")
        _snap_recent = (signals.get("snap_share") or {}).get("recent")
        meaningful_role = (
            ("carry_opportunity_pg" in quality_hits and len(quality_hits) >= 2)
            or (_carry_recent is not None and float(_carry_recent) >= RUSH_FIRST_CARRY_OPP_PG
                and _snap_recent is not None and float(_snap_recent) >= RUSH_FIRST_MIN_SNAP_PCT))

    non_snap_support = diagnostics["supporting_signal_count"]
    adequate_coverage = ((signals.get("target_share") or {}).get("available") and
                         (signals.get("targets_pg") or {}).get("available")) \
        if position in ("WR", "TE") else conf_detail["coverage"] >= .5
    exceptional_one_game = bool(
        len(active) == 1 and meaningful_role and non_snap_support >= 2 and
        novelty is not None and novelty >= 25 and
        expectation_delta_score is not None and expectation_delta_score >= 60 and
        not established_evidence and not garbage_time and adequate_coverage)
    rejection_reasons = []
    if not meaningful_role:
        rejection_reasons.append("position_specific_role_floor_not_met")
    if non_snap_support < MIN_SUPPORTING_SIGNALS:
        rejection_reasons.append("fewer_than_two_independent_non_snap_signals")
    if established_evidence:
        rejection_reasons.append("established_player_without_material_role_transformation")
    if garbage_time:
        rejection_reasons.append("garbage_time_usage")
    if not adequate_coverage:
        rejection_reasons.append("insufficient_opportunity_data_coverage")
    if len(active) == 1 and not exceptional_one_game:
        rejection_reasons.append("one_game_evidence_not_exceptional")
    if stale_expired:
        rejection_reasons.append("stale_evidence_expired")
    main_board_eligible = not rejection_reasons and (
        (len(active) >= 2 and trend["persistent"] and final_score >= EMERGING_MIN_SCORE)
        or (fast_track_gate and final_score >= EMERGING_MIN_SCORE))
    classification = _classify_final_evidence(
        final_score=final_score,
        recent_games=len(active),
        persistent=bool(trend["persistent"]),
        meaningful_role=meaningful_role,
        supporting_signals=diagnostics["supporting_signal_count"],
        established=established_evidence,
        injury_vacated=injury_vacated,
        garbage_time=garbage_time,
        provisional=provisional,
    )

    if (call_path == "fast_track" and final_score >= EMERGING_MIN_SCORE
            and meaningful_role and diagnostics["supporting_signal_count"] >= MIN_SUPPORTING_SIGNALS
            and not stale_expired):
        classification = "emerging_breakout"
    if stale_expired and classification in (
            "emerging_breakout", "early_watch", "temporary_opportunity"):
        classification = "watchlist"

    # weekly-v8 Step 3: profile-match tiering, applied LAST so it sees
    # the final classification. Per the brief's Addendum 2 narrowing it
    # tiers ONLY pre-production growth calls (the rolling backtest's
    # validated slice: profile-matched pre-production calls stepped up
    # at 30% WR / 35% RB vs 18% / 22% unmatched): a matched call stays
    # a full call; an unmatched one is demoted to the monitor tier
    # (watchlist, off the main board) instead of being presented as a
    # full call. Calls on already-producing players are untouched
    # either way - for them a match is incumbency, not evidence.
    profile = _profile_assessment(position, active, baseline_ppg)
    call_tier = "full"
    profile_demotion = False
    # Tiering scopes to emerging_breakout only: a temporary_opportunity
    # call is a vacancy call, not a growth call, and the library never
    # validated profile tiers on vacancy windows - its value is the
    # short window itself, profile or not. (The cache backtest cannot
    # measure this either way: it supplies no injury context, so no
    # temporary calls arise on that footing.)
    if (classification == "emerging_breakout"
            and profile["pre_production"] is True
            and not profile["profile_match"]):
        classification = "watchlist"
        call_tier = "monitor"
        profile_demotion = True
        main_board_eligible = False
        rejection_reasons.append("profile_match_monitor_tier")

    # weekly-v7 Recap Risk Index. The starter-tier-before-window flag is
    # supplied by the caller via player["_starter_tier_before_recent_window"]
    # (positional finishes need the full position field, which the pure
    # scorer does not hold; the runner computes it from the same weekly
    # rows it already loads). Baseline PPG falls back to the player's
    # prior-season PPG (player["prior_fantasy_ppg"], the same fallback
    # the audit used) when the in-season baseline window carries no points.
    _rri_key = "target_share" if position in ("WR", "TE") else "snap_share"
    _rri_base_ppg = baseline_ppg if baseline_ppg is not None else _num(player.get("prior_fantasy_ppg"))
    recap_risk_score, recap_risk_flags = _recap_risk(
        trend_state=trend["state"],
        persistence=conf_detail["persistence"],
        recent_ppg=recent_ppg,
        baseline_ppg=_rri_base_ppg,
        key_recent=(signals.get(_rri_key) or {}).get("recent"),
        key_baseline=(signals.get(_rri_key) or {}).get("baseline"),
        recent_pts=[_num(r.get("ppr_pts")) for r in recent],
        starter_before_window=bool(player.get("_starter_tier_before_recent_window")),
        injury_vacated=injury_vacated,
        multi_week=bool((injury_context or {}).get("multi_week")))

    if garbage_time:
        opportunity_source = "garbage_time"
        source_confidence = 90.0
        source_reason = "Usage was concentrated in garbage-time appearances."
    elif injury_vacated:
        source_text = str((injury_context or {}).get("source") or "").lower()
        opportunity_source = ("multi_week_injury_opening" if
                              (injury_context or {}).get("multi_week") else "injury_replacement")
        source_confidence = 90.0
        source_reason = f"Opening linked to {(injury_context or {}).get('source') or 'a teammate absence'}."
    elif depth_order is not None and depth_order > 1 and trend["persistent"]:
        opportunity_source = "depth_chart_promotion"
        source_confidence = 65.0
        source_reason = "Usage held above the preseason depth-chart expectation."
    elif trend["state"] == "volatile":
        opportunity_source = "committee_rotation"
        source_confidence = 55.0
        source_reason = "Recent usage is volatile and consistent with a rotating role."
    elif recent and any(bool(row.get("game_script")) for row in recent):
        opportunity_source = "game_script"
        source_confidence = 60.0
        source_reason = "Usage was tagged as game-script dependent."
    else:
        opportunity_source = "unknown"
        source_confidence = 25.0
        source_reason = "No verified structural opportunity event is available."

    reasons = _build_reasons(signals, len(recent), len(baseline_rows))
    risks = _build_risks(
        provisional=provisional,
        baseline_source=baseline_source,
        spike_without_role=spike_without_role,
        injury_vacated=injury_vacated,
        weeks_stale=weeks_stale,
        confidence=confidence,
        recent_games=len(recent),
    )
    if injury_vacated and classification == "temporary_opportunity":
        src = (injury_context or {}).get("source") or "a teammate's absence"
        reasons.insert(0, f"Opening created by {src}.")
    if profile_demotion:
        _test_name = "/".join(
            str(int(bar)) for _key, bar in PROFILE_TESTS.get(position, ()))
        if profile["profile_distance"] is None:
            reasons.append(
                f"Profile legs incomplete for the {_test_name} test - "
                "pre-production call held at the monitor tier.")
        else:
            reasons.append(
                f"Profile legs fall {profile['profile_distance']} pts short "
                f"of the {_test_name} test - pre-production call held at "
                "the monitor tier.")
    elif (profile["pre_production"] is True and profile["profile_match"]
            and classification == "emerging_breakout"):
        _leg_bits = ", ".join(
            f"{key.replace('_', ' ')} {detail['value']}% vs {detail['threshold']}%"
            for key, detail in profile["profile_legs"].items())
        reasons.append(f"Profile match holds this pre-production call at "
                       f"the full tier ({_leg_bits}).")
    if profile["profile_watchlist"]:
        reasons.append("TE profile legs clear the 15/15 watchlist test "
                       "(watchlist-grade evidence only; no tier effect).")

    return {
        "player_id": str(player.get("player_id") or ""),
        "player_name": player.get("player_name") or player.get("name"),
        "team": player.get("team"),
        "position": position,
        "scoring_version": SCORING_VERSION,
        "classification": classification,
        "breakout_score": final_score,
        "final_breakout_score": final_score,
        "pre_provisional_adjustment_score": pre_provisional_adjustment_score,
        "provisional_adjustment_applied": final_score < pre_provisional_adjustment_score,
        "ranking_score": ranking_score,
        "confidence": confidence,
        "provisional": provisional,
        "baseline_source": baseline_source,
        "score_basis": score_basis,
        "role_change_score": _round(role_change_score),
        "current_role_score": current_role_score,
        "sustainability_score": sustainability,
        "breakout_novelty_score": _round(novelty),
        "expectation_delta_score": _round(expectation_delta_score),
        "established_role_penalty": round(established_role_penalty, 1),
        "established_player": established_evidence,
        "established_role_score": round(established_role_score, 1),
        "role_novelty_score": _round(novelty),
        "previous_breakout_status": None,
        "role_novelty_reason": ("No prior NFL usage baseline; novelty uses available expectations."
                                if score_basis == "initial_role" else
                                "Measured against observed prior/current usage."),
        "is_rookie": is_rookie,
        "expected_role": _round(expected_role),
        "expectation_inputs": expectation_inputs,
        "opportunity_source": opportunity_source,
        "opportunity_source_confidence": source_confidence,
        "opportunity_source_reason": source_reason,
        "early_watch": classification == "early_watch",
        "profile_match": profile["profile_match"],
        "profile_watchlist": profile["profile_watchlist"],
        "profile_legs": profile["profile_legs"],
        "profile_distance": profile["profile_distance"],
        "pre_production": profile["pre_production"],
        "call_tier": call_tier,
        "main_board_eligible": main_board_eligible,
        "main_board_rejection_reasons": rejection_reasons,
        "call_path": call_path,
        "fast_track_eligible": bool(fast_track_gate),
        "change_score_jump": _round(jump_change_score),
        "divergence_score": _round(divergence_score),
        "novelty_expectation_evaluable": bool(novelty_expectation_evaluable),
        "recap_risk_score": recap_risk_score,
        "recap_risk_flags": recap_risk_flags,
        "starter_tier_before_recent_window": bool(
            player.get("_starter_tier_before_recent_window")),
        "weeks_since_active": weeks_stale,
        "stale_expired": bool(stale_expired),
        "baseline_method": ("healthy_prior_role" if baseline_source == "prior_season" else
                            "current_season_non_overlapping_windows" if baseline_source == "current_season"
                            else "initial_role_no_baseline"),
        "baseline_games_used": len(baseline_rows),
        "partial_games_excluded": int((prior_baseline or {}).get("partial_games_excluded") or 0),
        "baseline_quality": ("good" if len(baseline_rows) >= 2 else
                             "limited" if baseline_rows else "unavailable"),
        **diagnostics,
        "trend": trend,
        "evaluated_weeks": evaluated_weeks,
        "recent_weeks": [int(r["week"]) for r in recent],
        "baseline_weeks": [int(r["week"]) for r in baseline],
        "signals": signals,
        "components": {
            "role_change": _round(role_change_score),
            "current_role": current_role_score,
            "novelty": _round(novelty),
            "expectation_delta": _round(expectation_delta_score),
            "opportunity_jump": round(opportunity_jump, 1),
            "unexpected_usage": round(unexpected_usage, 1),
            "high_value_touches": _round(high_value_score),
            "sustainability": sustainability,
            "production_confirmation": None if recent_ppg is None else round(_clamp(recent_ppg * 4, 0, 100), 1),
        },
        "sample": {
            "recent_games": len(recent),
            "baseline_games": len(baseline),
            "total_games": len(active),
            "quality_signals": quality_hits,
        },
        "coverage": {
            "available": [k for k, v in signals.items() if v.get("available")],
            "expected": list(signals.keys()),
            "fraction": conf_detail["coverage"],
        },
        "confidence_detail": conf_detail,
        "fantasy": {
            "recent_ppg": _round(recent_ppg),
            "baseline_ppg": _round(baseline_ppg),
            "spike_without_role": spike_without_role,
        },
        "reasons": reasons,
        "risks": risks,
    }


def display_classification(classification: Any, breakout_score: Any) -> str:
    """Aggregate/display label for a stored weekly classification.

    A call stored as "watchlist" whose final breakout_score is below
    WATCHLIST_MIN_SCORE was never a candidate - it aggregates and displays
    as "monitored" so by-classification summaries are not flooded with
    no-signal rows. Every other classification passes through unchanged
    (temporary_opportunity, early_watch, and emerging_breakout stay as
    stored even when they occur below 18), and a missing score passes the
    stored label through unchanged rather than guessing. Stored rows are
    never rewritten; apply this at read/aggregate time only.
    """
    label = str(classification or "unknown")
    if label == "watchlist":
        try:
            score = (None if breakout_score is None
                     else float(breakout_score))
        except (TypeError, ValueError):
            score = None
        if score is not None and score < WATCHLIST_MIN_SCORE:
            return "monitored"
    return label


def _classify(
    *,
    breakout_score: float,
    baseline_games: int,
    persistence: float,
    provisional: bool,
    injury_vacated: bool,
) -> str:
    """Emerging vs temporary vs watchlist. Score gates candidacy; the *kind* of
    situation is decided by persistence, sample, and whether a short-term absence
    is the identifiable cause.

    (Currently unused - the live path goes through _classify_final_evidence -
    kept vocabulary-consistent so a revival does not reintroduce the old
    residual label.)"""
    if breakout_score < WATCHLIST_MIN_SCORE:
        return "monitored"
    # A verified teammate absence driving the work is a temporary opportunity even
    # when the number is large - it may not persist once the starter returns.
    if injury_vacated and (provisional or baseline_games < EMERGING_MIN_BASELINE_GAMES):
        return "temporary_opportunity"
    if (not provisional
            and breakout_score >= EMERGING_MIN_SCORE
            and baseline_games >= EMERGING_MIN_BASELINE_GAMES
            and persistence >= 0.6):
        return "emerging_breakout"
    return "watchlist"


def _classify_final_evidence(
    *, final_score: float, recent_games: int, persistent: bool,
    meaningful_role: bool, supporting_signals: int, established: bool,
    injury_vacated: bool, garbage_time: bool, provisional: bool,
) -> str:
    """Single classification gate over the final, capped served score.

    Keeping this after every penalty/cap prevents an intermediate 60 from
    retaining an emerging label after becoming a final 36.

    The residual outcome is stored under the honest residual label: below
    WATCHLIST_MIN_SCORE a call nothing flagged is "monitored", not
    "watchlist". Only the residual "watchlist" outcome is gated this way;
    temporary_opportunity / early_watch / emerging_breakout pass through
    untouched wherever they legitimately occur, including below 18.
    """
    if garbage_time:
        classification = "watchlist"
    elif established:
        classification = ("temporary_opportunity"
                          if injury_vacated and meaningful_role else "watchlist")
    elif injury_vacated:
        classification = ("temporary_opportunity"
                          if meaningful_role else "watchlist")
    elif final_score < WATCHLIST_MIN_SCORE:
        classification = "watchlist"
    elif (final_score >= EMERGING_MIN_SCORE and recent_games >= 2 and persistent
            and meaningful_role and supporting_signals >= MIN_SUPPORTING_SIGNALS
            and (not provisional or recent_games >= 2)):
        classification = "emerging_breakout"
    else:
        classification = ("early_watch"
                          if meaningful_role and supporting_signals >= 1
                          else "watchlist")
    return display_classification(classification, final_score)


def _build_risks(
    *,
    provisional: bool,
    baseline_source: str,
    spike_without_role: bool,
    injury_vacated: bool,
    weeks_stale: int,
    confidence: float,
    recent_games: int,
) -> List[str]:
    risks: List[str] = []
    if provisional:
        risks.append(
            f"Provisional: only {recent_games} qualifying game"
            f"{'s' if recent_games != 1 else ''} of current-season evidence."
        )
    if baseline_source == "prior_season":
        risks.append("Baseline is last season's per-game usage, not this season's.")
    if baseline_source == "none":
        risks.append("No baseline available; change is measured against zero.")
    if injury_vacated:
        risks.append("Role may contract when the injured player ahead returns.")
    if spike_without_role:
        risks.append(
            "Recent fantasy points spiked without matching usage growth "
            "(efficiency/TD-driven, not a role change)."
        )
    if weeks_stale >= 1:
        risks.append(
            f"Latest usable game is {weeks_stale} week"
            f"{'s' if weeks_stale != 1 else ''} behind the cutoff."
        )
    if confidence < 40 and not provisional:
        risks.append("Low confidence: limited sample, coverage, or agreement among signals.")
    return risks
