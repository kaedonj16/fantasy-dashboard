"""
Monte Carlo playoff odds simulator.

Three modes:
  preseason / offseason  - no game data yet; project team strength from
                           each team's current roster player values, then
                           simulate the full regular season.
  in-season              - fetch remaining schedule from the API and simulate
                           from the current standings using each team's
                           historical scoring distribution (avg ± std).
  complete               - season is over; return 100 / 0 based on actual
                           final standings (no simulation needed).

All simulation paths are vectorised across n_sims with NumPy so 10 000 runs
finish in under a second. Trade-suggestion ranking freezes one baseline
season and re-scores only the teams a package actually moves, so a slate of
packages costs one full sim plus cheap overlays instead of a full replay
each time.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from collections import defaultdict
from typing import Optional

import numpy as np

from utils.lineup_slots import RESTRICTED_FLEX_SLOTS, canonicalize_slot, slot_eligible_positions

logger = logging.getLogger(__name__)

_MIN_STD      = 8.0    # floor on std dev
_N_SIMS       = 10_000
_BENCH_SLOTS  = {"BN", "IR", "TAXI"}

# Sample-size-aware preseason-prior decay. Rather than a fixed weekly blend
# (the old `_WEEKLY_BLEND = 0.30`, which let one played game overwrite ~70%
# of a team's estimated future strength), the projection prior loses
# influence gradually as real games accumulate:
#
#   actual_weight     = games_played / (games_played + _PRESEASON_PRIOR_GAMES)
#   projection_weight = 1.0 - actual_weight
#
# With _PRESEASON_PRIOR_GAMES = 5.0: 0 games -> 100% projection / 0% actual,
# 1 game -> 83.3% / 16.7%, 5 games -> 50% / 50%, 10 games -> 33.3% / 66.7%.
_PRESEASON_PRIOR_GAMES = 5.0

# Fail-closed cap on the week-specific availability adjustment in
# _team_week_profile: if the implied swing vs the normal-week optimal
# total exceeds this share, the week's projection map is treated as
# untrustworthy for that team (a partial slate that still passed the
# >=50-entry real-slate check, or a player-id mismatch) and the legacy
# blend is used instead. A real bye week is far below this: even four
# starters out on bye, net of their bench replacements, swings a typical
# optimal total by ~20%.
_MAX_WEEK_SPECIFIC_SWING = 0.40

# Lineup-execution uncertainty. The sim's mean assumes every team fields
# its optimal lineup every week; real managers leave a bye starter
# slotted, miss a late swap, or lose a start/sit coin flip. But that
# execution risk is NOT uniform across a lineup: a locked-in star
# (CeeDee Lamb when available — a huge projection gap over his
# replacement) is started every week by everyone, so his slot carries
# almost no execution variance, while a rotated fringe player (an
# Ollie Gordon flex spot, where the bench option projects within a
# point or two) is exactly where lineups get set wrong. So the
# execution variance is built per slot: each starter contributes
# _LINEUP_EXEC_SLOT_STD^2 weighted by exp(-gap / _LINEUP_EXEC_GAP_SCALE),
# where gap is his projection minus his replacement's. Locked slots
# (gap >> scale) contribute ~0; coin-flip slots (gap ~ 0) contribute
# fully. The total widens the distribution (pulling extreme odds
# toward 50%) without moving the mean, which stays the
# optimal-lineup estimate. Calibration check (2026-12-09): measured
# hindsight lineup regret in Kaedon's Blackedraw league, Weeks 1-13
# (130 team-weeks), had std 14.7 points — an upper bound, since
# hindsight-optimal is unattainable and part of that noise already
# lives in the historical-variance share of the blend; a typical
# lineup under this model (2-3 genuinely contested slots) lands at
# ~4 points of execution std.
_LINEUP_EXEC_SLOT_STD = 3.0
_LINEUP_EXEC_GAP_SCALE = 5.0
_LINEUP_EXEC_MAX_STD = 10.0


def _lineup_execution_variance(starters: list, repls: list) -> float:
    """Per-slot lineup-execution variance (see the constants above)."""
    var = 0.0
    for (_, s_ppg, _), r_ppg in zip(starters, repls):
        gap = max(float(s_ppg) - float(r_ppg), 0.0)
        var += math.exp(-gap / _LINEUP_EXEC_GAP_SCALE) * _LINEUP_EXEC_SLOT_STD ** 2
    return min(var, _LINEUP_EXEC_MAX_STD ** 2)

# Weekly fantasy team totals are right-skewed (boom weeks, thin left tail),
# not Gaussian. We model each team's weekly score as a skew-normal with a
# fixed positive shape, rescaled to preserve the team's (mean, std). alpha=2
# gives a realistic skewness of ~0.45 while keeping the inputs the rest of the
# model already computes.
_SKEW_ALPHA   = 2.0
_SKEW_DELTA   = _SKEW_ALPHA / math.sqrt(1.0 + _SKEW_ALPHA * _SKEW_ALPHA)
# Mean/std of the raw skew-normal latent z (used to standardize before scaling)
_SKEW_Z_MEAN  = _SKEW_DELTA * math.sqrt(2.0 / math.pi)
_SKEW_Z_STD   = math.sqrt(1.0 - 2.0 * _SKEW_DELTA * _SKEW_DELTA / math.pi)

# Conservative defaults for players with no prior-season stats (rookies, etc.)
_ROOKIE_PPG: dict[str, float] = {
    "QB": 14.0,
    "RB": 7.5,
    "WR": 6.5,
    "TE": 4.5,
}
_ROOKIE_PPG_DEFAULT = 6.0

# Per-position weekly std dev model: std = multiplier * ppg + base
# Derived from empirical PPR weekly score distributions.
_POS_STD: dict[str, tuple[float, float]] = {
    "QB":  (0.28, 3.0),
    "RB":  (0.45, 2.0),
    "WR":  (0.50, 2.0),
    "TE":  (0.42, 1.5),
    "K":   (0.00, 4.0),
    "DEF": (0.00, 5.5),
}
_POS_STD_DEFAULT = (0.42, 2.0)

_FLEX_ELIGIBLE  = {"RB", "WR", "TE"}

# Used when a provider leaves roster_positions empty (ESPN/Yahoo/MFL adapter
# bugs). Prefer a standard redraft lineup over silent 0.0% Proj% / flat odds.
_DEFAULT_STARTING_SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DEF"]


def _tally_starting_slots(roster_positions):
    """Count dedicated / restricted-flex / FLEX / Superflex slots."""
    fixed_slots: dict[str, int] = {}
    flex_slots = sflex_slots = 0
    restricted = {name: 0 for name in RESTRICTED_FLEX_SLOTS}
    for slot in roster_positions or []:
        s = canonicalize_slot(slot)
        if s in _BENCH_SLOTS:
            continue
        if s == "SUPER_FLEX":
            sflex_slots += 1
        elif s == "FLEX":
            flex_slots += 1
        elif s in restricted:
            restricted[s] += 1
        elif s:
            fixed_slots[s] = fixed_slots.get(s, 0) + 1
    return fixed_slots, flex_slots, sflex_slots, restricted


def _tally_starting_slots_or_default(roster_positions):
    """Like ``_tally_starting_slots``, but never returns an empty lineup."""
    fixed_slots, flex_slots, sflex_slots, restricted = _tally_starting_slots(
        roster_positions
    )
    if fixed_slots or flex_slots or sflex_slots or any(restricted.values()):
        return fixed_slots, flex_slots, sflex_slots, restricted, False
    logger.warning(
        "[playoff_odds] empty roster_positions; using default %s lineup",
        "/".join(_DEFAULT_STARTING_SLOTS),
    )
    fixed_slots, flex_slots, sflex_slots, restricted = _tally_starting_slots(
        _DEFAULT_STARTING_SLOTS
    )
    return fixed_slots, flex_slots, sflex_slots, restricted, True


def _consume_eligible(pool, n, eligible):
    """Take up to ``n`` rows whose pos is in ``eligible``.

    Shape-agnostic: rows may be (pos, ppg) or (pos, ppg, pid); the whole row
    is passed through untouched.
    """
    taken, rest = [], []
    for row in pool:
        if len(taken) < n and row[0] in eligible:
            taken.append(row)
        else:
            rest.append(row)
    return taken, rest

# Random future-injury rates live in data_building/injury_rates.py (single
# source of truth shared with the Lineup Lab). Always read them through the
# module (not copied imports) so override_injury_rates() takes effect.
from data_building import injury_rates as _inj

# Re-exported for backward compatibility; prefer _inj.<name> in new code.
_INJURY_HAZARD = _inj._INJURY_HAZARD
_INJURY_HAZARD_DEFAULT = _inj._INJURY_HAZARD_DEFAULT
_INJURY_REPLACEMENT = _inj._INJURY_REPLACEMENT
_INJURY_DURATION_CHOICES = _inj._INJURY_DURATION_CHOICES
_INJURY_DURATION_PROBS = _inj._INJURY_DURATION_PROBS
_INJURY_MEAN_DURATION = _inj._INJURY_MEAN_DURATION
injury_onset_rate = _inj.injury_onset_rate
override_injury_rates = _inj.override_injury_rates

# Fantasy matchups occasionally tie (identical rounded scores). Treat scores
# within this margin as a tie worth half a win to each side.
_TIE_MARGIN = 0.05


def _median_match_enabled(ctx: dict) -> bool:
    """True when the league plays a weekly game vs the league median.

    Sleeper stores this as ``settings.league_average_match`` (1/0); the
    shared ``median_match_enabled`` helper reads the same source the
    standings/recap paths use. Fails closed for other platforms.
    """
    try:
        from utils.standings import median_match_enabled
        return bool(median_match_enabled((ctx or {}).get("league_settings") or {}))
    except Exception:
        return False


def _safe_float(value, default: float) -> float:
    """float(value), guarding against None/NaN/non-numeric (e.g. pandas'
    ddof=1 std of a single-game sample, which is NaN, not 0)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(v) else v


def _n_byes(playoff_teams: int) -> int:
    """Number of first-round byes implied by the bracket size.

    One shared implementation with the standings Playoff Picture
    (``utils.standings.bye_count``): a standard single-elimination bracket
    pads the field up to the next power of two, and those empty slots are
    the byes — ``next_pow2(field) - field``. 4 → 0, 6 → 2, 8 → 0,
    10 → 6, 14 → 2. The sim previously used the inverse formula for even
    fields (10 → 2, 14 → 6), so the sim and the Playoff Picture quoted
    different bye counts for the same league.
    """
    try:
        playoff_teams = int(playoff_teams)
    except (TypeError, ValueError):
        return 0
    try:
        from utils.standings import bye_count
        return bye_count(playoff_teams)
    except Exception:
        if playoff_teams < 2:
            return 0
        nxt = 1 << (playoff_teams - 1).bit_length()  # smallest power of 2 ≥ field
        return nxt - playoff_teams


def _initial_standings_value(team: dict) -> float:
    """Standings value of games already played: wins + 0.5 per tie.

    Ties already on the books must count from the first simulated week on;
    seeding the Monte Carlo from raw wins alone silently taxed every tied
    team half a win in every simulated future.
    """
    try:
        wins = float(team.get("wins") or 0)
    except (TypeError, ValueError):
        wins = 0.0
    try:
        ties = float(team.get("ties") or 0)
    except (TypeError, ValueError):
        ties = 0.0
    return wins + 0.5 * ties


# Far above any achievable rank key (wins * 1e6 + PF ≲ 1.7e7), so adding it
# to a division winner's key moves every winner ahead of every wild card
# while preserving wins→PF order inside each group.
_DIVISION_SEED_BONUS = 1e12


def _division_adjusted_seed_key(rank_key, teams, division_map):
    """Seed key that mirrors ``utils.standings.playoff_seed_order``.

    With 2+ divisions (and a division for every team), each division's best
    team by the seed key (wins, then division win%, then PF) is seeded
    ahead of all wild cards — division winners first, sorted among
    themselves by that key, then wild cards by that key. Vectorised over sims: exactly one winner per division
    per sim row gets the bonus (argmax takes the first maximum, matching
    the standings helper's stable tie-break). Non-division leagues and
    partially-mapped leagues return the plain key unchanged.
    """
    if not division_map or rank_key.shape[1] != len(teams):
        return rank_key
    div_of: list = []
    for t in teams:
        rid = t.get("roster_id")
        d = division_map.get(rid)
        if d is None and rid is not None:
            d = division_map.get(str(rid))
        if d is None:
            d = t.get("division")
        div_of.append(d)
    distinct = {d for d in div_of if d}
    if len(distinct) < 2 or any(not d for d in div_of):
        return rank_key
    is_winner = np.zeros(rank_key.shape, dtype=bool)
    rows = np.arange(rank_key.shape[0])
    for d in distinct:
        members = [i for i, dd in enumerate(div_of) if dd == d]
        best = np.argmax(rank_key[:, members], axis=1)
        is_winner[rows, [members[int(b)] for b in best]] = True
    return rank_key + is_winner.astype(np.float64) * _DIVISION_SEED_BONUS


def _div_record_value(team: dict) -> float:
    """Standings value (wins + 0.5 per tie) of a team's CURRENT division
    record, from the optional ``div_record`` (w, l, t) the ctx entry
    points attach. Absent means no division games on the books: 0."""
    rec = team.get("div_record") or (0, 0, 0)
    try:
        w, _l, t = (float(rec[0]), float(rec[1]), float(rec[2]))
    except (TypeError, ValueError, IndexError):
        return 0.0
    return w + 0.5 * t


def _div_record_games(team: dict) -> float:
    """Games in a team's current division record (0 when unattached)."""
    rec = team.get("div_record") or (0, 0, 0)
    try:
        return float(rec[0]) + float(rec[1]) + float(rec[2])
    except (TypeError, ValueError, IndexError):
        return 0.0


def _attach_division_records(teams: list, ctx: dict, division_map) -> None:
    """Attach each team's current division record (``div_record``) from
    the league's finalized weekly rows, using the same
    ``utils.standings.division_records`` the standings surfaces use, so
    the sim's tiebreak starts from the real on-the-books record. Fail
    soft: any problem leaves teams unattached and the sim falls back to
    counting only the division games it simulates itself."""
    if not teams or not division_map:
        return
    try:
        from utils.standings import division_records
        records = division_records(ctx.get("df_weekly"), division_map)
    except Exception:
        return
    for t in teams:
        rec = records.get(t.get("roster_id"))
        if rec is None and t.get("roster_id") is not None:
            rec = records.get(str(t.get("roster_id")))
        if rec is not None:
            t["div_record"] = rec


# ---------------------------------------------------------------------------
# Public helper — PPG map for use by other modules (e.g. archetype engine)
# ---------------------------------------------------------------------------

# In-process cache of built sim states. The Playoff Impact endpoint rebuilds
# this on every trade edit, but the heavy parts (league context, ~14 weeks of
# projections, per-team week profiles) only change when the rosters, week, or
# settings change — so we key on exactly that and reuse otherwise.
_SIM_STATE_CACHE: dict = {}
_SIM_STATE_TTL   = 600        # seconds
_SIM_STATE_MAX   = 12         # cap entries to bound memory

# Frozen Monte Carlo baselines (see _ensure_freeze) live in their own tiny
# store, keyed by the same ctx signature as the state cache — never inside
# the cached states themselves. A freeze pins the NumPy score tensor from a
# full sim run (several MB), so letting one ride inside every cached state
# multiplied the sim stack's footprint by the state cap. The only
# cross-request freeze consumer (trade Playoff Impact) needs the handful of
# leagues being actively traded in, so this store is capped far below the
# state cache; everyone else regenerates a freeze on demand via
# _ensure_freeze (same seed, identical draw — slower, never different).
_SIM_FREEZE_CACHE: dict = {}
_SIM_FREEZE_MAX   = 4          # entries; oldest evicted when exceeded


def _team_stats_signature(team_stats) -> str:
    """Deterministic fingerprint of the completed-game inputs that drive the
    strength model (wins/losses/ties/PF/AVG/STD per roster).

    Team strength now depends on more than just ``current_week`` — a
    mid-week score correction, a delayed matchup finalizing, or Monday
    Night Football posting can all change wins/losses/PF/AVG/STD while
    ``current_week`` stays put. Without this, ``build_sim_state`` could keep
    serving a stale cached strength estimate for up to ``_SIM_STATE_TTL``
    seconds after the underlying team_stats changed.
    """
    if team_stats is None:
        return ""
    try:
        if getattr(team_stats, "empty", True):
            return ""
    except Exception:
        return ""
    cols = [c for c in ("owner", "Wins", "Losses", "Ties", "PF", "AVG", "STD")
            if c in getattr(team_stats, "columns", [])]
    if not cols:
        return ""
    h = hashlib.md5()
    try:
        for idx in team_stats.index:
            row = team_stats.loc[idx]
            parts = [str(idx)] + [f"{row.get(c)}" for c in cols]
            h.update("|".join(parts).encode())
    except Exception:
        return ""
    return h.hexdigest()


def _ctx_signature(ctx: dict, platform: str) -> str:
    league_id = str(ctx.get("league_id") or "")
    season    = int(ctx.get("season") or 0)
    cw        = int(ctx.get("current_week") or 0)
    settings  = ctx.get("league_settings") or {}
    h = hashlib.md5()
    h.update(f"{settings.get('playoff_week_start')}:{settings.get('playoff_teams')};".encode())
    for r in sorted(ctx.get("rosters") or [], key=lambda x: x.get("roster_id") or 0):
        pids = ",".join(sorted(str(p) for p in (r.get("players") or [])))
        h.update(f"{r.get('roster_id')}:{pids};".encode())
    # Include the published H2H slate so the moment the platform posts the
    # real schedule we drop the round-robin fallback and rebuild sim state.
    sched = playoff_schedule_sig(ctx, platform)
    # Include completed-game strength inputs so score/record corrections
    # invalidate the cache even when current_week hasn't advanced yet.
    team_stats_sig = _team_stats_signature(ctx.get("team_stats"))
    # Include the player-distribution inputs (injury statuses, usage behind
    # the shared profile model): a mid-week injury report changes team stds
    # without changing any of the above.
    try:
        from data_building.player_distributions import profile_inputs_signature
        prof_sig = profile_inputs_signature(season, cw)
    except Exception:
        prof_sig = "no-profiles"
    return f"{platform}:{league_id}:{season}:{cw}:{h.hexdigest()}:{sched}:{team_stats_sig}:{prof_sig}"


def _evict_sim_cache() -> None:
    if len(_SIM_STATE_CACHE) <= _SIM_STATE_MAX:
        return
    # Drop the oldest entries down to the cap.
    for key in sorted(_SIM_STATE_CACHE, key=lambda k: _SIM_STATE_CACHE[k][0])[
        : len(_SIM_STATE_CACHE) - _SIM_STATE_MAX
    ]:
        _SIM_STATE_CACHE.pop(key, None)


def _evict_freeze_cache() -> None:
    if len(_SIM_FREEZE_CACHE) <= _SIM_FREEZE_MAX:
        return
    # Drop the oldest entries down to the cap.
    for key in sorted(_SIM_FREEZE_CACHE, key=lambda k: _SIM_FREEZE_CACHE[k][0])[
        : len(_SIM_FREEZE_CACHE) - _SIM_FREEZE_MAX
    ]:
        _SIM_FREEZE_CACHE.pop(key, None)


def _sweep_expired_sim_caches(now: float) -> None:
    """Drop TTL-expired sim states and freezes.

    Eviction alone only runs on overflow, so in a long-lived worker expired
    entries stayed resident until unrelated inserts pushed them out.
    Sweeping on every store keeps the resident set close to the live set.
    """
    for key in [k for k, (ts, _s) in list(_SIM_STATE_CACHE.items())
                if now - ts >= _SIM_STATE_TTL]:
        _SIM_STATE_CACHE.pop(key, None)
    for key in [k for k, (ts, _f) in list(_SIM_FREEZE_CACHE.items())
                if now - ts >= _SIM_STATE_TTL]:
        _SIM_FREEZE_CACHE.pop(key, None)


def _state_for_caller(sig: str, stored: dict) -> dict:
    """Shallow copy of a cached state for one caller, with the league's
    frozen baseline attached when one is registered for ``sig``.

    Callers never receive the cached dict itself: ``_ensure_freeze``
    mutates the state it is given (``sim_state["_mc_freeze"] = ...``), so
    handing out the stored dict would pin a several-MB freeze inside the
    cache entry for its whole TTL. The copy shares the state's nested
    structures (the swap functions never mutate those) and only rebinds
    the top-level freeze slot.
    """
    out = dict(stored)
    hit = _SIM_FREEZE_CACHE.get(sig)
    if hit and (time.time() - hit[0]) < _SIM_STATE_TTL:
        out["_mc_freeze"] = hit[1]
    return out


def store_sim_freeze(ctx: dict, platform: str, freeze: Optional[dict]) -> None:
    """Register a drawn baseline freeze for this ctx in the freeze store.

    The regeneration path for cross-request freeze consumers: a background
    builder draws the freeze on its own state copy via ``_ensure_freeze`` /
    ``run_base_simulation``, then registers it here so later build/peek
    calls for the same ctx hand it out attached to their state copies.
    """
    if not freeze:
        return
    sig = _ctx_signature(ctx, platform)
    now = time.time()
    _sweep_expired_sim_caches(now)
    _SIM_FREEZE_CACHE[sig] = (now, freeze)
    _evict_freeze_cache()


def _log_sim_state_store(sig: str) -> None:
    """One INFO line per sim-state store, mirroring ``league_context_build``
    so the sim caches' memory weight shows up in the same log stream."""
    rss_after = None
    try:
        import psutil

        rss_after = psutil.Process().memory_info().rss
    except Exception:
        pass
    logger.info("sim_state_store %s", json.dumps({
        "sig": sig[:12],
        "state_entries": len(_SIM_STATE_CACHE),
        "freeze_entries": len(_SIM_FREEZE_CACHE),
        "rss_after": rss_after,
    }, separators=(",", ":")))


def build_sim_state(ctx: dict, platform: str = "sleeper", use_cache: bool = True) -> Optional[dict]:
    """Cached wrapper around the sim-state build (see _build_sim_state_impl).

    Reuses a recently built state when the league, week, settings, and every
    roster are unchanged; the swap functions never mutate the state's nested
    structures, so sharing those across requests is safe. The cached entry
    itself is never handed out and never carries a ``_mc_freeze``: callers
    receive a shallow copy (see _state_for_caller), because _ensure_freeze
    would otherwise pin a several-MB freeze inside the cache entry.

    A None verdict is cached under the same signature and TTL: it is a pure
    function of the signed inputs (rosters, settings, completed-game
    strength, schedule, profile inputs), so a cached None is exactly as
    fresh as a cached state.
    """
    if not use_cache:
        return _build_sim_state_impl(ctx, platform)
    sig = _ctx_signature(ctx, platform)
    now = time.time()
    hit = _SIM_STATE_CACHE.get(sig)
    if hit and (now - hit[0]) < _SIM_STATE_TTL:
        # A cached None is a real verdict (season complete / no teams):
        # it is a pure function of the same signed inputs, so it is
        # exactly as fresh as a cached state. Before negative entries
        # were stored, a playoff-run league — whose state is None for
        # weeks — re-ran the full build on every call.
        if hit[1] is None:
            return None
        return _state_for_caller(sig, hit[1])
    state = _build_sim_state_impl(ctx, platform)
    if state is not None:
        _sweep_expired_sim_caches(now)
        stored = {k: v for k, v in state.items() if k != "_mc_freeze"}
        _SIM_STATE_CACHE[sig] = (now, stored)
        _evict_sim_cache()
        _log_sim_state_store(sig)
        return _state_for_caller(sig, stored)
    _sweep_expired_sim_caches(now)
    _SIM_STATE_CACHE[sig] = (now, None)
    _evict_sim_cache()
    return state


def peek_sim_state(ctx: dict, platform: str = "sleeper") -> Optional[dict]:
    """Return the cached sim state for this ctx, or None — never builds.

    Read-only counterpart to build_sim_state for request paths that must not
    block on a cold build (trade Playoff Impact): on a miss the caller kicks
    a background build and answers with a deferred state instead of paying
    the projection fetches inline. The returned dict is a caller copy with
    the league's registered freeze attached when one exists (see
    _state_for_caller); the impact handler's freeze check reads it there.
    """
    sig = _ctx_signature(ctx, platform)
    hit = _SIM_STATE_CACHE.get(sig)
    if hit and (time.time() - hit[0]) < _SIM_STATE_TTL:
        if hit[1] is None:
            return None
        return _state_for_caller(sig, hit[1])
    return None


def _build_sim_state_impl(ctx: dict, platform: str = "sleeper") -> Optional[dict]:
    """
    Build everything needed for trade-swap simulations without running them.

    Mirrors the branching logic of simulate_playoff_odds:
      - Preseason / offseason: project team strength from Sleeper projections
      - In-season: historical team avg blended with next-week projections
      - Season complete: returns None (no simulation needed)

    Returns a state dict with keys:
        teams             — list of team dicts (roster_id, avg, std, wins, …)
        matchups          — {week: [(rid_a, rid_b), …]}
        playoff_teams     — int
        median_match      — bool (Sleeper league_average_match: weekly median game)
        seed              — int | None
        ppg_map           — {player_id: {ppg, pos}}
        pos_map           — {player_id: position}
        roster_positions  — list of slot strings from league settings
        roster_pid_map    — {roster_id: [player_id, …]}
    """
    settings           = ctx.get("league_settings") or {}
    playoff_week_start = int(settings.get("playoff_week_start") or 15)
    playoff_teams      = int(settings.get("playoff_teams") or 6)
    current_week       = int(ctx.get("current_week") or 0)
    season             = int(ctx.get("season") or 0)
    league_id          = str(ctx.get("league_id") or "")
    median_match       = _median_match_enabled(ctx)

    # Deterministic seed per league+season so odds don't drift on each reload.
    # Caller-supplied seed overrides (useful for testing).

    seed: Optional[int] = None
    if league_id:
        seed = int(hashlib.md5(f"{league_id}:{season}".encode()).hexdigest(), 16) % (2 ** 32)

    n_divisions  = int((ctx.get("league_settings") or {}).get("divisions") or 0)
    division_map: dict[int, int] = {}
    if n_divisions >= 2:
        for r in (ctx.get("rosters") or []):
            rid = r.get("roster_id")
            div = int((r.get("settings") or {}).get("division") or 1)
            if rid is not None:
                division_map[int(rid)] = div

    team_stats = ctx.get("team_stats")
    has_games = team_stats_have_played_games(team_stats)
    roster_map = ctx.get("roster_map") or {}

    teams = None
    completed_weeks = remaining_weeks = None
    hist_avg_by_rid: dict = {}
    hist_std_by_rid: dict = {}
    if has_games:
        teams = _build_teams(team_stats, roster_map)
        if not teams:
            return None
        completed_weeks, remaining_weeks = _regular_season_progress(
            teams, playoff_week_start, current_week=current_week,
        )
        if not remaining_weeks and completed_weeks:
            # Season complete — no simulation. Decided BEFORE
            # build_ppg_map: this verdict used to be reached only
            # after that call's live Sleeper projection fetch and
            # player_values sweep, and because build_sim_state cached
            # only non-None states, every caller re-paid the full
            # build on every dashboard render for the whole playoff
            # run (2026-12-20 production: ~1–2.5s per call, two
            # sim-state callers per render, dashboard body_ms ~10.5s).
            return None  # season complete — no simulation
        # In-season: per-week mean blends that week's projection with the
        # team's season-to-date average (captured here BEFORE any mutation)
        # and realized weekly std. Each roster's own games-played count
        # drives how much weight its actual scoring gets vs. the projection
        # prior (see _strength_weights_for_teams) — the per-week profiles
        # apply the blend themselves.
        hist_avg_by_rid = {t["roster_id"]: float(t["avg"]) for t in teams}
        hist_std_by_rid = {t["roster_id"]: float(t["std"]) for t in teams}

    season_ppg_map, pos_map = build_ppg_map(ctx)
    roster_positions = ctx.get("roster_positions") or []
    raw_ss           = ctx.get("raw_scoring_settings") or {}

    if not has_games:
        # Preseason / offseason / Week-1 seed: project from rosters. Every
        # team has 0 completed games, so _strength_weights_for_teams gives
        # projection_weight = 1.0 uniformly — per-week mean is the pure
        # weekly Sleeper projection, exactly as before this refactor.
        teams = _estimate_from_rosters(ctx, ppg_map=season_ppg_map, pos_map=pos_map)
        if not teams:
            return None
        remaining_weeks = list(range(1, playoff_week_start))
        hist_avg_by_rid = {t["roster_id"]: 0.0 for t in teams}
        hist_std_by_rid = {t["roster_id"]: 0.0 for t in teams}

    strength_weights_by_rid = _strength_weights_for_teams(teams)
    if not has_games:
        completed_weeks = []
    _attach_division_records(teams, ctx, division_map)
    _log_schedule_progress(teams, playoff_week_start, completed_weeks, remaining_weeks)

    matchups = _resolve_schedule(
        platform, league_id, season, remaining_weeks, teams, division_map
    )

    roster_pid_map: dict[int, list[str]] = {}
    for r in (ctx.get("rosters") or []):
        rid = r.get("roster_id")
        if rid is not None:
            roster_pid_map[int(rid)] = [str(p) for p in (r.get("players") or [])]

    # Per-week Sleeper projection maps and the resulting per-team week profiles.
    week_ppg_maps = _build_week_ppg_maps(
        season, remaining_weeks, raw_ss, pos_map, season_ppg_map
    )
    reference_ppg_map = _build_reference_ppg_map(
        season, remaining_weeks, raw_ss, pos_map, season_ppg_map
    )
    player_team_map = _player_team_map()
    bye_teams_by_week = _bye_teams_by_week(season, remaining_weeks)
    injury_status_map = _injury_status_map()
    week_profiles = _compute_week_profiles(
        roster_pid_map, week_ppg_maps, pos_map, roster_positions,
        hist_avg_by_rid, hist_std_by_rid, strength_weights_by_rid,
        season=season,
        reference_ppg_map=reference_ppg_map,
        season_ppg_map=season_ppg_map,
        player_team_map=player_team_map,
        bye_teams_by_week=bye_teams_by_week,
        injury_status_map=injury_status_map,
    )

    return {
        "teams":            teams,
        "matchups":         matchups,
        "playoff_teams":    playoff_teams,
        "division_map":     division_map,
        "median_match":     median_match,
        "seed":             seed,
        "ppg_map":          season_ppg_map,
        "pos_map":          pos_map,
        "roster_positions": roster_positions,
        "roster_pid_map":   roster_pid_map,
        "strength_weights_by_rid": strength_weights_by_rid,
        "week_ppg_maps":    week_ppg_maps,
        "reference_ppg_map": reference_ppg_map,
        "season_ppg_map":   season_ppg_map,
        "player_team_map":  player_team_map,
        "bye_teams_by_week": bye_teams_by_week,
        "injury_status_map": injury_status_map,
        "week_profiles":    week_profiles,
        "hist_avg_by_rid":  hist_avg_by_rid,
        "hist_std_by_rid":  hist_std_by_rid,
        "completed_weeks":  completed_weeks,
        "remaining_weeks":  remaining_weeks,
    }


def _viewer_week_mean(week_profiles: dict, viewer_roster_id: int) -> float:
    """Average of the viewer's per-week means — their effective projected PPG."""
    means = [
        wp[viewer_roster_id]["mean"]
        for wp in week_profiles.values()
        if viewer_roster_id in wp
    ]
    return round(sum(means) / len(means), 1) if means else 0.0


def run_base_simulation(sim_state: dict, n_sims: int = 2000) -> dict[int, float]:
    """
    Run the Monte Carlo simulation for the pre-built state.
    Returns {roster_id: playoff_pct (0–100)}.

    Caches the weekly score tensor on ``sim_state`` so subsequent
    ``simulate_with_swap`` calls reuse every unchanged team's season instead of
    replaying the whole league.
    """
    freeze = _ensure_freeze(sim_state, n_sims)
    return {r["roster_id"]: r["playoff_pct"] for r in freeze["result"]}


def simulate_with_swap(
    sim_state: dict,
    viewer_roster_id: int,
    viewer_pids_after: list[str],
    n_sims: int = 10_000,
) -> tuple[float, float]:
    """
    Re-run the simulation with viewer's roster replaced by viewer_pids_after.

    Only the teams whose lineups actually change (the viewer, and the
    counterparty when we can infer one) are re-scored. Every other team's
    weekly scores are reused from a frozen baseline drawn with the same seed,
    so the playoff-odds delta is a common-random-numbers before/after — and
    ranking a slate of suggestion packages costs one full league sim plus a
    cheap overlay per package, not a full 10k-season replay each time.

    Returns (playoff_pct 0–100, new_avg_ppg).

    Both sides of the deal are reflected: the give/get are derived from the
    diff between the viewer's current roster and viewer_pids_after, and the
    counterparty (the team that currently owns the incoming players) is
    re-rostered with the players the viewer sends out. This matches
    simulate_swap_impact, so a partner that sits on the viewer's schedule or in
    their seeding race is correctly strengthened — otherwise the displayed
    suggestion delta is systematically too favorable (the sent players would
    simply vanish from the league).

    The viewer's new avg is computed as a *marginal* adjustment:

        new_avg = current_avg
                  + projection_weight * (proj_lineup(after) - proj_lineup(before))

    Both projection lineups use the same PPG map, so the map cancels in the
    difference and a no-op swap (after == before) leaves the avg untouched —
    yielding a zero delta. Offseason uses projection_weight = 1.0 (avg is
    100% projection, so new_avg collapses to proj_lineup(after)); in-season
    uses the viewer roster's own games-played-derived projection weight
    applied to the team's blended baseline, so only the trade's true effect
    moves the odds.
    """
    overrides = {viewer_roster_id: viewer_pids_after}
    # Reflect the counterparty: derive give/get from the roster diff and hand the
    # sent players to whoever currently owns the incoming ones.
    roster_pid_map = sim_state.get("roster_pid_map") or {}
    before_set = set(roster_pid_map.get(viewer_roster_id, []))
    after_set  = set(viewer_pids_after)
    give_pids  = before_set - after_set
    get_pids   = list(after_set - before_set)
    counterparty = _infer_counterparty(roster_pid_map, viewer_roster_id, get_pids)
    if counterparty is not None:
        cp_pids = roster_pid_map.get(counterparty, [])
        overrides[counterparty] = list((set(cp_pids) - set(get_pids)) | give_pids)

    after_profiles = _override_profiles(sim_state, overrides)
    new_avg = _viewer_week_mean(after_profiles, viewer_roster_id)
    result = _standings_with_overrides(sim_state, after_profiles, overrides, n_sims)
    for r in result:
        if r["roster_id"] == viewer_roster_id:
            return r["playoff_pct"], new_avg

    return 0.0, new_avg


def _viewer_profiles_for_roster(sim_state: dict, viewer_roster_id: int, pids: list) -> dict:
    """Per-week profile for the viewer's hypothetical roster (one entry per week).

    The roster's games-played sample size doesn't change with a hypothetical
    swap, so its projection/actual weight is looked up from the same
    per-roster ``strength_weights_by_rid`` the base sim used. Falls back to
    the legacy scalar ``blend`` key for hand-built sim states (e.g. tests)
    that predate the per-roster weighting.
    """
    hist_avg = float((sim_state.get("hist_avg_by_rid") or {}).get(viewer_roster_id, 0.0))
    hist_std = float((sim_state.get("hist_std_by_rid") or {}).get(viewer_roster_id, 0.0))
    weights  = (sim_state.get("strength_weights_by_rid") or {}).get(viewer_roster_id)
    if weights is not None:
        projection_weight = float(weights.get("projection_weight", 1.0))
        games_played = weights.get("games_played")
    else:
        projection_weight = float(sim_state.get("blend", 1.0))
        games_played = None
    pos_map  = sim_state["pos_map"]
    rpos     = sim_state["roster_positions"]
    reference_ppg_map = sim_state.get("reference_ppg_map")
    season_ppg_map = sim_state.get("season_ppg_map")
    player_team_map = sim_state.get("player_team_map")
    bye_teams_by_week = sim_state.get("bye_teams_by_week")
    status_map = sim_state.get("injury_status_map") or {}
    known_out = {
        str(p) for p in pids
        if status_map.get(str(p)) in _KNOWN_OUT_STATUSES
    } or None
    out: dict[int, dict] = {}
    for week_index, (week, ppg_map) in enumerate(
            (sim_state.get("week_ppg_maps") or {}).items()):
        week_is_real = (
            reference_ppg_map is not None
            and len(ppg_map) >= 50
            and ppg_map is not season_ppg_map
        )
        sched = _schedule_unavailable_pids(
            pids, week, player_team_map, bye_teams_by_week,
        )
        if week_index == 0:
            sched |= {str(p) for p in pids if status_map.get(str(p)) == "OUT"}
        haz_mult = {
            str(p): _status_hazard_mult(status_map.get(str(p), ""), week_index)
            for p in pids
            if _status_hazard_mult(status_map.get(str(p), ""), week_index) != 1.0
        }
        out[week] = _team_week_profile(
            pids, ppg_map, pos_map, rpos, hist_avg, hist_std, projection_weight,
            rid=viewer_roster_id, games_played=games_played,
            reference_ppg_map=reference_ppg_map,
            week_is_real=week_is_real,
            normal_ppg_map=(
                {**reference_ppg_map, **ppg_map}
                if reference_ppg_map is not None and (week_is_real or sched)
                else None
            ),
            schedule_unavailable_pids=sched or None,
            known_out_pids=known_out,
            hazard_mult_by_pid=haz_mult or None,
        )
    return out


def _override_profiles(sim_state: dict, overrides: dict) -> dict:
    """Clone the base week profiles, replacing each {roster_id: pids} override.

    Every non-overridden team is untouched, so before/after sims differ by
    exactly the trade (common random numbers).
    """
    base = sim_state.get("week_profiles") or {}
    per_rid_wk = {
        rid: _viewer_profiles_for_roster(sim_state, rid, pids)
        for rid, pids in overrides.items()
    }
    merged: dict[int, dict] = {}
    for week, wp in base.items():
        nwp = dict(wp)
        for rid, wkprof in per_rid_wk.items():
            if week in wkprof:
                nwp[rid] = wkprof[week]
        merged[week] = nwp
    return merged



def _infer_counterparty(roster_pid_map: dict, viewer_roster_id: int, get_pids: list) -> Optional[int]:
    """The roster that currently owns the most of the incoming players, if any."""
    gset = set(get_pids)
    counts: dict[int, int] = {}
    for rid, pids in (roster_pid_map or {}).items():
        if rid == viewer_roster_id:
            continue
        c = len(gset & set(pids))
        if c:
            counts[rid] = c
    return max(counts, key=counts.get) if counts else None


def simulate_swap_impact(
    sim_state: dict,
    viewer_roster_id: int,
    give_pids: list[str],
    get_pids: list[str],
    n_sims: int = 2000,
    _shared: Optional[dict] = None,
) -> dict:
    """
    Compute before/after playoff metrics for a trade.

    Returns a dict:
        before: {playoff_pct, avg_final_wins, avg_ppg}
        after:  {playoff_pct, avg_final_wins, avg_ppg}
        delta:  {playoff_pct, avg_final_wins, avg_ppg}
        league_avg_ppg: float  (median projected PPG across all teams)
        available: bool        (False when season is complete / no sim possible)
    """
    if not sim_state:
        return {"available": False}

    base_profiles    = sim_state.get("week_profiles") or {}

    viewer_team = next(
        (t for t in sim_state["teams"] if t["roster_id"] == viewer_roster_id), None
    )
    if viewer_team is None:
        return {"available": False}

    # Before simulation (base profiles already reflect the viewer's current roster)
    freeze = _ensure_freeze(sim_state, n_sims)
    before_results = freeze["result"]
    before_row = next((r for r in before_results if r["roster_id"] == viewer_roster_id), {})

    # Compute after roster
    current_pids = sim_state.get("roster_pid_map", {}).get(viewer_roster_id, [])
    current_pids_set = set(current_pids)
    # Detect give IDs that aren't actually on the viewer's roster — the removal
    # will be a no-op for those players, which the caller should surface to the user.
    missing_give_ids = [p for p in give_pids if p not in current_pids_set]
    after_set = (current_pids_set - set(give_pids)) | set(get_pids)
    after_pids = list(after_set)

    # Reflect both sides of the deal: the players you send away strengthen the
    # team you receive from (and vice versa), which matters when they're on your
    # schedule or in your seeding race.
    overrides = {viewer_roster_id: after_pids}
    counterparty = _infer_counterparty(
        sim_state.get("roster_pid_map", {}), viewer_roster_id, get_pids
    )
    if counterparty is not None:
        cp_pids = sim_state.get("roster_pid_map", {}).get(counterparty, [])
        overrides[counterparty] = list((set(cp_pids) - set(get_pids)) | set(give_pids))

    # A caller simulating both sides of the same trade (viewer, then the
    # partner with give/get flipped) passes one _shared dict: the flipped
    # call's override set is the same two rosters, so its week profiles and
    # overlay standings are literally the same computation. Reuse them
    # instead of rebuilding the profiles and replaying the overlay twice.
    after_profiles = after_results = None
    _shared_key = None
    if _shared is not None:
        _shared_key = (n_sims, frozenset(
            (rid, frozenset(str(p) for p in pids)) for rid, pids in overrides.items()
        ))
        _cached_pair = _shared.get(_shared_key)
        if _cached_pair is not None:
            after_profiles, after_results = _cached_pair
    if after_results is None:
        after_profiles = _override_profiles(sim_state, overrides)
        after_results = _standings_with_overrides(sim_state, after_profiles, overrides, n_sims)
        if _shared is not None:
            _shared[_shared_key] = (after_profiles, after_results)
    after_row = next((r for r in after_results if r["roster_id"] == viewer_roster_id), {})

    import statistics
    league_avgs = [
        _viewer_week_mean(base_profiles, t["roster_id"]) for t in sim_state["teams"]
    ]
    league_avgs = [a for a in league_avgs if a > 0]
    league_avg_ppg = round(statistics.median(league_avgs), 1) if league_avgs else 0.0

    new_avg      = _viewer_week_mean(after_profiles, viewer_roster_id)
    before_po    = round(float(before_row.get("playoff_pct",    0)), 1)
    before_wins  = round(float(before_row.get("avg_final_wins", 0)), 1)
    before_ppg   = _viewer_week_mean(base_profiles, viewer_roster_id)
    before_top3  = round(float(before_row.get("top3_pick_pct",  0)), 1)
    after_po     = round(float(after_row.get("playoff_pct",     0)), 1)
    after_wins   = round(float(after_row.get("avg_final_wins",  0)), 1)
    after_ppg    = round(new_avg, 1)
    after_top3   = round(float(after_row.get("top3_pick_pct",   0)), 1)

    return {
        "available": True,
        "before": {"playoff_pct": before_po, "avg_final_wins": before_wins,
                   "avg_ppg": before_ppg, "top3_pick_pct": before_top3},
        "after":  {"playoff_pct": after_po,  "avg_final_wins": after_wins,
                   "avg_ppg": after_ppg, "top3_pick_pct": after_top3},
        "delta":  {
            "playoff_pct":    round(after_po    - before_po,    1),
            "avg_final_wins": round(after_wins  - before_wins,  1),
            "avg_ppg":        round(after_ppg   - before_ppg,   1),
            "top3_pick_pct":  round(after_top3  - before_top3,  1),
        },
        "league_avg_ppg":   league_avg_ppg,
        "missing_give_ids": missing_give_ids,
    }


def shape_playoff_impact_for_league(result: dict, is_redraft: bool) -> dict:
    """Redraft has no future draft capital or multi-year age window.

    Drop top-3 pick odds and leave ``outlook`` unset so the Playoff Impact
    card only shows this-season odds, wins, and PPG.
    """
    out = dict(result or {})
    out["scoring_type"] = "redraft" if is_redraft else "dynasty"
    if not is_redraft:
        return out
    for bucket in ("before", "after", "delta"):
        row = dict(out.get(bucket) or {})
        row.pop("top3_pick_pct", None)
        out[bucket] = row
    out["outlook"] = None
    return out


def build_ppg_map(ctx: dict) -> tuple[dict, dict]:
    """
    Build (ppg_map, pos_map).

    Point projections come from Sleeper weekly lines only (upcoming week, or
    week 1 in preseason). Players Sleeper does not project are omitted.

    Returns:
        ppg_map  — {str(player_id): {"ppg": float, "pos": str}}
        pos_map  — {str(player_id): str(position)}   (position fallback)
    """
    season       = int(ctx.get("season") or 0)
    _rss   = ctx.get("raw_scoring_settings") or {}

    # pos_map built first — needed as position fallback for all PPG sources
    pos_map: dict = {}
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT player_id, position FROM player_values WHERE position IS NOT NULL"
            ).fetchall()
        pos_map = {str(r["player_id"]): str(r["position"]).upper() for r in rows}
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    ppg_map: dict = {}

    # Priority 1: Sleeper projections — the primary source at ALL points.
    # In-season we use the next uncompleted week; offseason/preseason uses week 1
    # as a representative weekly baseline. This keeps
    # the simulation on Sleeper's numbers year-round, with the usage cache only
    # filling players Sleeper doesn't cover.
    if season > 0:
        projection_base = 0
        if team_stats_have_played_games(ctx.get("team_stats")):
            projection_base = _last_completed_week(_build_teams(
                ctx.get("team_stats"), ctx.get("roster_map") or {},
            ))
        proj_week = projection_base + 1
        try:
            from utils.utils import fetch_week_projections
            multi_map = fetch_week_projections(season, proj_week, _rss)
            from utils.fantasy_scoring import projection_points
            for pid, variants in (multi_map or {}).items():
                if not isinstance(variants, dict):
                    continue
                pts = projection_points(variants, _rss, pos_map.get(str(pid), ""))
                if pts > 0:
                    ppg_map[str(pid)] = {
                        "ppg": float(pts),
                        "pos": pos_map.get(str(pid), ""),
                    }
        except Exception:
            logger.debug("suppressed exception", exc_info=True)

    return ppg_map, pos_map


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _format_confirmed(ctx: dict, platform: str = "") -> bool:
    """Whether the ctx's playoff format is provider-confirmed.

    Delegates to utils.league_rules.playoff_format_confirmed (the
    record-source trust line: feed / derived / user-confirmed count,
    an adapter's silent default does not). Fails open to True only on
    an unexpected error in the check itself -- an unconfirmed format
    is a data state the helper reads off the ctx, never an exception.
    """
    try:
        from utils.league_rules import playoff_format_confirmed
        if platform and not (ctx or {}).get("platform"):
            ctx = {**(ctx or {}), "platform": platform}
        return playoff_format_confirmed(ctx)
    except Exception:
        return True


def _mark_format_unconfirmed(result: list) -> list:
    """Strip the format-derived claims from odds rows whose playoff
    field was never provider-confirmed.

    The rows were computed against an adapter default (e.g.
    Fleaflicker's silent 6-team field), so the bye and 1-seed claims
    describe a bracket that may not exist: they are nulled, not
    zeroed (0% would itself be a claim). Playoff % stays as a
    provisional number and every row carries the
    ``format_unconfirmed`` marker, which the snapshot writers in
    dashboard_services.playoff_odds_history / claims_history refuse
    to freeze -- odds computed on a default format are never stored
    as if they were real.
    """
    for r in result or []:
        if not isinstance(r, dict):
            continue
        r["format_unconfirmed"] = True
        for key in ("bye_pct", "first_seed_pct",
                    "bye_if_win", "bye_if_lose",
                    "first_seed_if_win", "first_seed_if_lose"):
            if key in r:
                r[key] = None
    return result


def simulate_playoff_odds(
    ctx: dict,
    platform: str = "sleeper",
    n_sims: int = _N_SIMS,
    seed: Optional[int] = None,
) -> list[dict]:
    """
    Return playoff odds for every team in the league.

    Each result dict:
        roster_id, team_name, wins, losses, ties,
        playoff_pct, bye_pct, first_seed_pct, miss_pct,
        avg_final_wins, avg_final_losses, n_sims, is_complete, is_projected
    """
    settings           = ctx.get("league_settings") or {}
    playoff_week_start = int(settings.get("playoff_week_start") or 15)
    playoff_teams      = int(settings.get("playoff_teams") or 6)
    current_week       = int(ctx.get("current_week") or 0)
    season             = int(ctx.get("season") or 0)
    league_id          = str(ctx.get("league_id") or "")
    median_match       = _median_match_enabled(ctx)

    # Deterministic seed per league+season so odds don't drift on each reload.
    # Caller-supplied seed overrides (useful for testing).
    if seed is None and league_id:
        seed = int(hashlib.md5(f"{league_id}:{season}".encode()).hexdigest(), 16) % (2 ** 32)

    # Build division map from roster settings (Sleeper: roster.settings.division, 1-indexed)
    # Only used if the league has divisions configured.
    n_divisions = int((ctx.get("league_settings") or {}).get("divisions") or 0)
    division_map: dict[int, int] = {}
    if n_divisions >= 2:
        for r in (ctx.get("rosters") or []):
            rid = r.get("roster_id")
            div = int((r.get("settings") or {}).get("division") or 1)
            if rid is not None:
                division_map[int(rid)] = div

    team_stats = ctx.get("team_stats")
    has_games = team_stats_have_played_games(team_stats)
    roster_map = ctx.get("roster_map") or {}

    roster_positions = ctx.get("roster_positions") or []

    # ── Case 1: no game data yet (preseason / offseason / Week-1 seed) ───────
    if not has_games:
        # Fail closed when the ctx contradicts itself: team_stats says no
        # games, but the weekly data / season state in the same ctx proves
        # the season already started. That is a broken (stale or partially
        # built) ctx, not a preseason league -- running the projection here
        # would fabricate a 0-0 season and cache it as the league's odds.
        if season_started_evidence(ctx):
            logger.warning(
                "[playoff_odds] gameless team_stats but season already "
                "started (league=%s season=%s current_week=%s); refusing "
                "the preseason projection path",
                league_id, season, current_week,
            )
            return []
        # Build the PPG map Sleeper-first (same source as in-season / swap sims)
        # so projections come from Sleeper at all points.
        season_ppg_map, pos_map = build_ppg_map(ctx)
        teams = _estimate_from_rosters(ctx, ppg_map=season_ppg_map, pos_map=pos_map)
        if not teams:
            return []
        remaining_weeks = list(range(1, playoff_week_start))
        matchups_by_week = _resolve_schedule(
            platform, league_id, season, remaining_weeks, teams, division_map
        )
        hist_avg = {t["roster_id"]: 0.0 for t in teams}
        hist_std = {t["roster_id"]: 0.0 for t in teams}
        strength_weights = _strength_weights_for_teams(teams)
        week_profiles = _build_ctx_week_profiles(
            ctx, platform, league_id, season, remaining_weeks, strength_weights,
            hist_avg, hist_std, pos_map, season_ppg_map, roster_positions,
        )
        result = _run_mc(teams, matchups_by_week, week_profiles, playoff_teams, n_sims, seed,
                        median_match=median_match, division_map=division_map)
        for r in result:
            r["is_projected"] = True
        if not _format_confirmed(ctx, platform):
            return _mark_format_unconfirmed(result)
        return result

    # ── Case 2: season complete ───────────────────────────────────────────────
    teams = _build_teams(team_stats, roster_map)
    if not teams:
        return []
    _attach_division_records(teams, ctx, division_map)

    # ── Case 3: in-season projection ─────────────────────────────────────────
    completed_weeks, remaining_weeks = _regular_season_progress(
        teams, playoff_week_start, current_week=current_week,
    )
    if not remaining_weeks and completed_weeks:
        result = _actual_results(teams, playoff_teams, division_map=division_map)
        if not _format_confirmed(ctx, platform):
            return _mark_format_unconfirmed(result)
        return result
    _log_schedule_progress(teams, playoff_week_start, completed_weeks, remaining_weeks)
    matchups_by_week = _resolve_schedule(
        platform, league_id, season, remaining_weeks, teams, division_map
    )

    # Each remaining week uses that week's Sleeper projection blended with the
    # team's season-to-date average (captured before any mutation), so byes and
    # week-specific matchups flow through while keeping realized-scoring signal.
    season_ppg_map, pos_map = build_ppg_map(ctx)
    hist_avg = {t["roster_id"]: float(t["avg"]) for t in teams}
    hist_std = {t["roster_id"]: float(t["std"]) for t in teams}
    strength_weights = _strength_weights_for_teams(teams)
    week_profiles = _build_ctx_week_profiles(
        ctx, platform, league_id, season, remaining_weeks, strength_weights,
        hist_avg, hist_std, pos_map, season_ppg_map, roster_positions,
    )

    result = _run_mc(teams, matchups_by_week, week_profiles, playoff_teams, n_sims, seed,
                        median_match=median_match, division_map=division_map)
    for r in result:
        r["is_projected"] = False
        logger.debug(
            "[playoff_odds] rid=%s record=%s-%s-%s avg_final_record=%.1f-%.1f-%.1f",
            r["roster_id"], r["wins"], r["losses"], r["ties"],
            r["avg_final_wins"], r["avg_final_losses"], r.get("avg_final_ties", 0.0),
        )
    if not _format_confirmed(ctx, platform):
        return _mark_format_unconfirmed(result)
    return result


def _build_ctx_week_profiles(
    ctx, platform, league_id, season, remaining_weeks, strength_weights_by_rid,
    hist_avg_by_rid, hist_std_by_rid, pos_map, season_ppg_map, roster_positions,
) -> dict:
    """Shared per-week profile builder for the standalone playoff-odds page."""
    raw_ss = ctx.get("raw_scoring_settings") or {}
    roster_pid_map = {
        int(r["roster_id"]): [str(p) for p in (r.get("players") or [])]
        for r in (ctx.get("rosters") or []) if r.get("roster_id") is not None
    }
    week_ppg_maps = _build_week_ppg_maps(
        season, remaining_weeks, raw_ss, pos_map, season_ppg_map
    )
    reference_ppg_map = _build_reference_ppg_map(
        season, remaining_weeks, raw_ss, pos_map, season_ppg_map
    )
    return _compute_week_profiles(
        roster_pid_map, week_ppg_maps, pos_map, roster_positions,
        hist_avg_by_rid, hist_std_by_rid, strength_weights_by_rid,
        season=season,
        reference_ppg_map=reference_ppg_map,
        season_ppg_map=season_ppg_map,
        player_team_map=_player_team_map(),
        bye_teams_by_week=_bye_teams_by_week(season, remaining_weeks),
        injury_status_map=_injury_status_map(),
    )


# ---------------------------------------------------------------------------
# Roster-value projection (preseason / offseason)
# ---------------------------------------------------------------------------

def _player_std(pos: str, ppg: float) -> float:
    m, b = _POS_STD.get(pos, _POS_STD_DEFAULT)
    return m * ppg + b


def _team_std_from_starters(
    starters: list,
    profile_std_by_pid: Optional[dict] = None,
) -> float:
    """Estimate team weekly std dev from player-level variance.

    When the shared player distribution model has a profile for a starter
    (``profile_std_by_pid[pid]``), its std replaces the generic position
    formula for that player — so a boom/bust WR widens his team's spread and
    a steady floor RB narrows it. Starters may be (pos, ppg) or
    (pos, ppg, pid); without a pid the position formula applies.
    """
    variance = 0.0
    for row in starters:
        pos = row[0]
        ppg = row[1]
        pid = row[2] if len(row) > 2 else ""
        prof_std = (profile_std_by_pid or {}).get(str(pid)) if pid else None
        std = prof_std if prof_std else _player_std(pos, ppg)
        variance += std ** 2
    return max(math.sqrt(variance), _MIN_STD)


def _profile_std_map(
    pids: list,
    ppg_map: dict,
    pos_map: dict,
    season: int,
    week: int,
) -> Optional[dict]:
    """Build {pid: profile std} via the shared distribution model.

    Never raises: any failure returns None and callers fall back to the
    position formula. Uses the week's own PPG as each profile's mean.
    """
    try:
        from data_building.player_distributions import build_profiles
    except Exception:
        return None
    requests = []
    for pid in pids:
        pid = str(pid)
        info = (ppg_map or {}).get(pid) or {}
        pos = str(info.get("pos") or (pos_map or {}).get(pid) or "")
        mean = float(info.get("ppg") or 0.0)
        if pos and mean > 0:
            requests.append({"player_id": pid, "pos": pos, "mean": mean})
    if not requests:
        return None
    try:
        profiles = build_profiles(requests, int(season), int(week))
    except Exception:
        logger.debug("playoff_odds: player profiles unavailable", exc_info=True)
        return None
    return {pid: p["std"] for pid, p in profiles.items() if p.get("std")}


def _position_aware_lineup(
    pids: list,
    ppg_map: dict,
    pos_map: dict,
    roster_positions: list,
) -> tuple[float, list[tuple[str, float]]]:
    """
    Project weekly scoring using position-constrained optimal lineup.

    Fills fixed position slots (QB, RB, WR, TE, K, DEF) first, then fills
    FLEX/SuperFlex with the best remaining eligible player.

    Returns (projected_avg, starters) where starters is a list of (pos, ppg)
    for each starting slot — used to estimate per-team std dev.
    """
    # Tally starting slots by type. Empty provider slots used to return 0 PPG
    # for every team (Value Rankings Proj% stuck at 0.0%); fall back to a
    # standard lineup so projections still differentiate rosters.
    fixed_slots, flex_slots, sflex_slots, restricted, _ = _tally_starting_slots_or_default(
        roster_positions
    )

    # Per-position averages from real projections — used as fallback for
    # players with no FP data (rookies, injured, newly signed).
    _pos_totals: dict[str, list] = {}
    for _info in ppg_map.values():
        _p, _g = _info.get("pos", ""), _info.get("ppg", 0)
        if _p and _g > 0:
            if _p not in _pos_totals:
                _pos_totals[_p] = [_g, 1]
            else:
                _pos_totals[_p][0] += _g
                _pos_totals[_p][1] += 1
    pos_fallback = {p: v[0] / v[1] for p, v in _pos_totals.items()}

    # Resolve each player to (pos, ppg)
    by_pos: dict[str, list[float]] = {}
    for pid in pids:
        info = ppg_map.get(str(pid))
        if info:
            pos = info["pos"]
            ppg = info["ppg"] if info["ppg"] > 0 else (
                pos_fallback.get(pos) or _ROOKIE_PPG.get(pos, _ROOKIE_PPG_DEFAULT)
            )
        else:
            pos = pos_map.get(str(pid), "")
            ppg = pos_fallback.get(pos) or _ROOKIE_PPG.get(pos, _ROOKIE_PPG_DEFAULT)
        if pos:
            by_pos.setdefault(pos, []).append(ppg)
    for pos in by_pos:
        by_pos[pos].sort(reverse=True)

    used: dict[str, int] = {}
    starters: list[tuple[str, float]] = []

    # Fill fixed slots
    for slot_pos, count in fixed_slots.items():
        pool = by_pos.get(slot_pos, [])
        for _ in range(count):
            i = used.get(slot_pos, 0)
            ppg = pool[i] if i < len(pool) else 0.0
            starters.append((slot_pos, ppg))
            used[slot_pos] = i + 1

    leftover = sorted(
        [(pos, ppg) for pos in _FLEX_ELIGIBLE
         for ppg in by_pos.get(pos, [])[used.get(pos, 0):]],
        key=lambda x: x[1], reverse=True,
    )
    for name in RESTRICTED_FLEX_SLOTS:
        taken, leftover = _consume_eligible(
            leftover, restricted.get(name, 0), slot_eligible_positions(name),
        )
        starters.extend(taken)
    taken, leftover = _consume_eligible(leftover, flex_slots, _FLEX_ELIGIBLE)
    starters.extend(taken)

    sflex_pool = sorted(
        [("QB", ppg) for ppg in by_pos.get("QB", [])[used.get("QB", 0):]]
        + leftover,
        key=lambda x: x[1], reverse=True,
    )
    for i in range(sflex_slots):
        if i < len(sflex_pool):
            starters.append(sflex_pool[i])

    total = sum(ppg for _, ppg in starters)
    return total, starters


def _lineup_with_replacements(
    pids: list,
    ppg_map: dict,
    pos_map: dict,
    roster_positions: list,
    unavailable_pids: Optional[set] = None,
) -> tuple[float, list[tuple[str, float, str]], list[float]]:
    """Optimal lineup plus, for each starter, the best benched replacement.

    Returns (total, starters, replacements) where:
      - starters       — [(pos, ppg, pid), …] for each starting slot
      - replacements   — [replacement_ppg, …] aligned to starters: the projected
                         points of the best healthy rostered player eligible for
                         that slot if the starter is unavailable that week.

    Used by the injury model so an injured starter is replaced by the next best
    available player on the roster (the realistic loss = starter − replacement),
    not a flat fraction. Replacements are computed independently per starter
    (single-injury assumption), which slightly understates rare multi-injury
    weeks at one position — an acceptable approximation.
    """
    # Tally starting slots by type (mirrors _position_aware_lineup, including
    # the empty-slots default so injury modeling stays aligned with Proj%).
    fixed_slots, flex_slots, sflex_slots, restricted, _ = _tally_starting_slots_or_default(
        roster_positions
    )

    # Per-position fallback averages for players lacking a projection
    _pos_totals: dict[str, list] = {}
    for _info in ppg_map.values():
        _p, _g = _info.get("pos", ""), _info.get("ppg", 0)
        if _p and _g > 0:
            if _p not in _pos_totals:
                _pos_totals[_p] = [_g, 1]
            else:
                _pos_totals[_p][0] += _g
                _pos_totals[_p][1] += 1
    pos_fallback = {p: v[0] / v[1] for p, v in _pos_totals.items()}

    # Resolve each player to (pos, ppg, pid); pools carry the pid so the
    # shared player distribution model can supply per-player stds.
    # Players in ``unavailable_pids`` are known to be out for this specific
    # week (bye / no projection on a real slate): they are excluded from the
    # pools entirely instead of receiving the positional fallback average,
    # which would phantom-credit a missing starter with league-average
    # points at his position.
    by_pos: dict[str, list[tuple[float, str]]] = {}
    for pid in pids:
        if unavailable_pids and str(pid) in unavailable_pids:
            continue
        info = ppg_map.get(str(pid))
        if info:
            pos = info["pos"]
            ppg = info["ppg"] if info["ppg"] > 0 else (
                pos_fallback.get(pos) or _ROOKIE_PPG.get(pos, _ROOKIE_PPG_DEFAULT)
            )
        else:
            pos = pos_map.get(str(pid), "")
            ppg = pos_fallback.get(pos) or _ROOKIE_PPG.get(pos, _ROOKIE_PPG_DEFAULT)
        if pos:
            by_pos.setdefault(pos, []).append((ppg, str(pid)))
    for pos in by_pos:
        by_pos[pos].sort(key=lambda t: (-t[0], t[1]))

    used: dict[str, int] = {}
    # Each starter recorded as (pos, ppg, slot_type, pid) so we can find its
    # replacement and its distribution profile.
    starters_full: list[tuple[str, float, str, str]] = []

    for slot_pos, count in fixed_slots.items():
        pool = by_pos.get(slot_pos, [])
        for _ in range(count):
            i = used.get(slot_pos, 0)
            ppg, pid = pool[i] if i < len(pool) else (0.0, "")
            starters_full.append((slot_pos, ppg, slot_pos, pid))
            used[slot_pos] = i + 1

    leftover = sorted(
        [(pos, ppg, pid) for pos in _FLEX_ELIGIBLE
         for ppg, pid in by_pos.get(pos, [])[used.get(pos, 0):]],
        key=lambda x: -x[1],
    )
    for name in RESTRICTED_FLEX_SLOTS:
        taken, leftover = _consume_eligible(
            leftover, restricted.get(name, 0), slot_eligible_positions(name),
        )
        for pos, ppg, pid in taken:
            starters_full.append((pos, ppg, name, pid))
            used[pos] = used.get(pos, 0) + 1
    taken, leftover = _consume_eligible(leftover, flex_slots, _FLEX_ELIGIBLE)
    for pos, ppg, pid in taken:
        starters_full.append((pos, ppg, "FLEX", pid))
        used[pos] = used.get(pos, 0) + 1

    sflex_pool = sorted(
        [("QB", ppg, pid) for ppg, pid in by_pos.get("QB", [])[used.get("QB", 0):]]
        + leftover,
        key=lambda x: -x[1],
    )
    for i in range(sflex_slots):
        if i < len(sflex_pool):
            pos, ppg, pid = sflex_pool[i]
            starters_full.append((pos, ppg, "SFLEX", pid))
            used[pos] = used.get(pos, 0) + 1

    # Best benched player per position (first beyond the starters already used)
    def _best_bench(positions: set) -> float:
        best = 0.0
        for p in positions:
            pool = by_pos.get(p, [])
            i = used.get(p, 0)
            if i < len(pool):
                best = max(best, pool[i][0])
        return best

    starters: list[tuple[str, float, str]] = []
    replacements: list[float] = []
    for pos, ppg, slot_type, pid in starters_full:
        if slot_type == "FLEX":
            repl = _best_bench(_FLEX_ELIGIBLE)
        elif slot_type == "SFLEX":
            repl = _best_bench({"QB"} | _FLEX_ELIGIBLE)
        elif slot_type in RESTRICTED_FLEX_SLOTS:
            repl = _best_bench(set(slot_eligible_positions(slot_type)))
        else:
            repl = _best_bench({slot_type})
        if repl <= 0:
            # No eligible bench player on the roster: the team would sign a
            # waiver-wire replacement, not take a zero (see _INJURY_REPLACEMENT).
            repl = _inj._INJURY_REPLACEMENT * ppg
        starters.append((pos, ppg, pid))
        replacements.append(repl)

    total = sum(ppg for _, ppg, _ in starters)
    return total, starters, replacements


def _team_week_profile(
    pids: list,
    ppg_map: dict,
    pos_map: dict,
    roster_positions: list,
    hist_avg: float,
    hist_std: float,
    projection_weight: float,
    rid: Optional[int] = None,
    games_played: Optional[int] = None,
    profile_std_map: Optional[dict] = None,
    reference_ppg_map: Optional[dict] = None,
    week_is_real: bool = False,
    normal_ppg_map: Optional[dict] = None,
    schedule_unavailable_pids: Optional[set] = None,
    known_out_pids: Optional[set] = None,
    hazard_mult_by_pid: Optional[dict] = None,
) -> dict:
    """Build a single team's (mean, std, injury params) for one week.

    mean = projection_weight * week_projection + actual_weight * season_avg

    Week-specific availability (bye weeks, a starter ruled out that week)
    is applied at FULL weight, not at the projection weight. The blended
    season average was earned with those starters playing, so diluting a
    known one-week absence by the projection weight (27.8% at 13 games
    played) systematically overstates a short-handed team in exactly the
    week it is short-handed — e.g. a Week 14 team missing its ARI and DAL
    starters on bye read as a ~54% bye-week winner while its own matchup
    projection, which prices the absences in full, said ~42%. When a
    reference map (what each player projects in a normal week) and a real
    weekly slate are supplied, the mean is instead:

        mean = week_projection + actual_weight * (season_avg - normal_proj)

    where normal_proj is the optimal-lineup total under the merged
    reference+week map. In a normal week week_projection == normal_proj
    and this collapses to the blend above; in a bye week the shortfall
    (normal_proj - week_projection, net of the bench replacement the
    optimal lineup actually fields) comes off the mean in full. Players
    absent from BOTH maps (a multi-week absence, a player Sleeper never
    projects) stay out of normal_proj too, so only week-specific
    absences move the mean this way. Fail-closed: a swing larger than
    ``_MAX_WEEK_SPECIFIC_SWING`` of normal_proj is not a real bye week —
    it means the maps disagree about the roster (partial slate, id
    mismatch) — and the legacy blend is used for that team-week instead.

    Preseason has projection_weight = 1.0 (pure projection — the optimal-
    lineup total from Sleeper's weekly projections, unchanged by this
    refactor). In-season, projection_weight comes from the roster's own
    games-played sample-size-aware prior decay (see
    ``_projection_actual_weights``), so a single completed game only nudges
    the estimate instead of replacing most of it.

    Variance is blended the same way, in variance space (not std space):
    blended_variance = projection_weight * projected_variance
                      + actual_weight * historical_variance
    so 1-2 games of noisy realized scoring can't collapse the team's future
    volatility to whatever that small sample happened to produce.

    Injury loss per starter = (starter − best replacement) at FULL weight:
    ``_apply_injuries`` subtracts it from that week's realised drawn
    score, and a starter lost in a realised week costs the whole gap —
    scaling it by projection_weight (27.8% at 13 games played) understated
    simulated injuries exactly the way the old blend understated byes.

    ``schedule_unavailable_pids`` are players the NFL schedule itself
    puts out this week (their team has no game — a bye), derived from
    the week's schedule and each player's team, not inferred from
    projection absence. They are unavailable even if a projection map
    erroneously carries a number for them, and even in a week whose
    projection map fell back to the season baseline: the schedule is
    independent evidence, so it does not need the ``week_is_real`` gate
    that projection-absence inference does.

    ``known_out_pids`` (a current IR / PUP / NFI designation) are
    removed from the roster entirely for this profile: out of the
    lineup and out of the normal-week baseline, in every remaining
    week — a multi-week absence, not a week-specific shortfall.
    ``hazard_mult_by_pid`` scales a starter's in-sim injury hazard
    (a current Questionable / Doubtful tag whose risk persists,
    decaying, into the next weeks).
    """
    if known_out_pids:
        pids = [p for p in pids if str(p) not in known_out_pids]
    actual_weight = 1.0 - projection_weight
    unavailable: set = set()
    if reference_ppg_map and week_is_real:
        unavailable = {
            str(pid) for pid in pids
            if str(pid) not in ppg_map and str(pid) in reference_ppg_map
        }
    if schedule_unavailable_pids:
        unavailable |= {str(pid) for pid in schedule_unavailable_pids}
    proj, starters, repls = _lineup_with_replacements(
        pids, ppg_map, pos_map, roster_positions,
        unavailable_pids=unavailable or None,
    )
    mean = None
    if unavailable:
        if normal_ppg_map:
            merged_map = normal_ppg_map
        elif reference_ppg_map:
            merged_map = {**reference_ppg_map, **ppg_map}
        else:
            # Schedule-confirmed absences with no reference map (legacy
            # callers): the week map itself carries the normal values.
            merged_map = ppg_map
        normal_proj, _, _ = _lineup_with_replacements(
            pids, merged_map, pos_map, roster_positions
        )
        swing = normal_proj - proj
        if normal_proj > 0 and abs(swing) <= _MAX_WEEK_SPECIFIC_SWING * normal_proj:
            mean = proj + actual_weight * (hist_avg - normal_proj)
        else:
            # Implausible swing: the week map and the reference map
            # disagree about this roster far beyond any real bye week
            # (partial slate, id mismatch). Fail closed: rebuild the
            # profile exactly as the legacy path would (positional
            # fallbacks included) rather than charging a fabricated
            # shortfall.
            logger.warning(
                "[playoff_odds] rid=%s week-specific swing %.1f on "
                "normal %.1f exceeds cap; using legacy blend",
                rid, swing, normal_proj,
            )
            proj, starters, repls = _lineup_with_replacements(
                pids, ppg_map, pos_map, roster_positions
            )
    if mean is None:
        mean = projection_weight * proj + actual_weight * hist_avg

    projected_std = _team_std_from_starters(starters, profile_std_map)
    projected_variance = projected_std ** 2
    historical_variance = (hist_std ** 2) if hist_std and hist_std > 0 else 0.0
    blended_variance = (
        projection_weight * projected_variance + actual_weight * historical_variance
    )
    if pids:
        # The mean assumes the optimal lineup; the fielded lineup varies
        # around it, slot by slot (see _lineup_execution_variance).
        blended_variance += _lineup_execution_variance(starters, repls)
    std = max(math.sqrt(max(blended_variance, 0.0)), _MIN_STD)

    lost = np.array(
        [max(s_ppg - r_ppg, 0.0) for (_, s_ppg, _), r_ppg in zip(starters, repls)],
        dtype=np.float32,
    )
    haz = np.array(
        [
            _inj._INJURY_HAZARD.get(str(pos).upper(), _inj._INJURY_HAZARD_DEFAULT)
            * float((hazard_mult_by_pid or {}).get(str(pid), 1.0))
            for pos, _, pid in starters
        ],
        dtype=np.float32,
    )
    if rid is not None and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "[playoff_odds] rid=%s games=%s proj_w=%.3f actual_w=%.3f "
            "projected_mean=%.1f historical_mean=%.1f blended_mean=%.1f "
            "projected_std=%.1f historical_std=%.1f blended_std=%.1f",
            rid, games_played, projection_weight, actual_weight,
            proj, hist_avg, mean, projected_std, hist_std, std,
        )
    return {"mean": round(mean, 2), "std": round(std, 2), "lost": lost, "haz": haz}


def _build_week_ppg_maps(
    season: int,
    weeks: list[int],
    raw_scoring_settings: dict,
    pos_map: dict,
    season_ppg_map: dict,
) -> dict[int, dict]:
    """Fetch each week's Sleeper projections so the sim uses week-specific PPG.

    Weekly maps are disk-cached (get_week_projections_cached) so repeated sims
    are cheap. A player's bye week naturally yields no weekly entry (PPG 0), so
    the optimal lineup routes around it. If a week's Sleeper map is too sparse
    (future weeks not yet published preseason), that week falls back to the
    robust season baseline map so team strength never collapses to zero.
    """
    out: dict[int, dict] = {}
    try:
        from utils.utils import (
            fetch_week_projections, get_week_projections_cached,
        )
    except Exception:
        return {w: season_ppg_map for w in weeks}

    from utils.fantasy_scoring import projection_points
    for w in weeks:
        wk_map: dict = {}
        try:
            multi = get_week_projections_cached(
                season, w,
                lambda s, wk: fetch_week_projections(s, wk, raw_scoring_settings),
            ) or {}
            for pid, variants in multi.items():
                if not isinstance(variants, dict):
                    continue
                pts = projection_points(variants, raw_scoring_settings, pos_map.get(str(pid), ""))
                if pts > 0:
                    wk_map[str(pid)] = {"ppg": float(pts), "pos": pos_map.get(str(pid), "")}
        except Exception:
            wk_map = {}
        # Too sparse to be a real weekly slate → use the season baseline instead.
        out[w] = wk_map if len(wk_map) >= 50 else season_ppg_map
    return out


def _build_reference_ppg_map(
    season: int,
    weeks: list[int],
    raw_scoring_settings: dict,
    pos_map: dict,
    season_ppg_map: dict,
) -> dict:
    """A "normal week" projection map: what each player projects when he
    is not out for the week in question.

    Built from the most recent completed week's projections overlaid
    with the season baseline map (the upcoming week's projections), the
    baseline winning wherever both have the player: his current role is
    the better "normal" value, and last week's map should only fill the
    gaps the baseline can't — above all a player on bye in the upcoming
    week, who is missing from the baseline but present last week. A
    player whose bye is a later week is in the baseline at full value,
    and that later week's own map (where he is absent) is what marks
    him unavailable then. Falls back to the baseline alone when last
    week's slate can't be fetched or is too sparse to be real.
    """
    reference: dict = {}
    if not weeks:
        return dict(season_ppg_map or {})
    prev_week = min(weeks) - 1
    if prev_week < 1 or not season:
        return dict(season_ppg_map or {})
    try:
        from utils.utils import (
            fetch_week_projections, get_week_projections_cached,
        )
        from utils.fantasy_scoring import projection_points
        multi = get_week_projections_cached(
            season, prev_week,
            lambda s, wk: fetch_week_projections(s, wk, raw_scoring_settings),
        ) or {}
        prev_map: dict = {}
        for pid, variants in multi.items():
            if not isinstance(variants, dict):
                continue
            pts = projection_points(
                variants, raw_scoring_settings, pos_map.get(str(pid), ""))
            if pts > 0:
                prev_map[str(pid)] = {
                    "ppg": float(pts), "pos": pos_map.get(str(pid), ""),
                }
        if len(prev_map) >= 50:
            reference.update(prev_map)
    except Exception:
        logger.debug("playoff_odds: reference projection map unavailable",
                     exc_info=True)
    # The baseline (upcoming week) wins wherever it has the player; the
    # prev-week values underneath only fill its gaps.
    reference.update(season_ppg_map or {})
    return reference


# Sleeper injury designations that mean "out for the foreseeable
# future" (IR / PUP / NFI): the player is excluded from every remaining
# week's lineup AND from the normal-week baseline — the multi-week
# absence semantics — until a later sim rebuild sees him activated.
_KNOWN_OUT_STATUSES = {"IR", "PUP", "NFI"}

# Near-term hazard multipliers for a starter carrying a current injury
# designation. Current-week designations are already priced into
# Sleeper's projections (see data_building/injury_rates.py), but a
# Questionable starter's elevated absence risk persists into the next
# weeks too, decaying as he either recovers or goes out: multiplier =
# 1 + (base - 1) * 0.5 ** weeks_out.
_STATUS_HAZARD_BASE = {"QUESTIONABLE": 2.0, "DOUBTFUL": 3.0}
_STATUS_HAZARD_DECAY = 0.5

_INJURY_STATUS_CACHE: dict = {"ts": 0.0, "map": {}}
_INJURY_STATUS_TTL = 1800.0


# The players feed is ~38MB. A sim build (often a background thread
# behind the dashboard's playoff-odds tile) must never sit blocked on
# that download: the feed fetch runs on a side thread and the build
# waits at most this long for it. On a cold process the first build
# simply runs without statuses (position-average hazards) while the
# fetch warms the provider cache for the next build.
_INJURY_FEED_WAIT_SEC = 3.0


def _injury_status_map() -> dict:
    """Best-effort {pid: INJURY_STATUS} from the live Sleeper players
    feed (the raw feed carries injury_status; the slim players index
    never has). Cached for 30 minutes in-process; {} on any failure, in
    which case the sim simply runs with position-average hazards."""
    now = time.time()
    if now - _INJURY_STATUS_CACHE["ts"] < _INJURY_STATUS_TTL and _INJURY_STATUS_CACHE["map"]:
        return _INJURY_STATUS_CACHE["map"]
    holder: dict = {}

    def _load() -> None:
        out: dict = {}
        try:
            from dashboard_services.api import get_nfl_players
            players = get_nfl_players() or {}
            for pid, meta in players.items():
                if isinstance(meta, dict):
                    status = str(meta.get("injury_status") or "").strip().upper()
                    if status:
                        out[str(pid)] = status
        except Exception:
            out = {}
        holder["map"] = out

    worker = threading.Thread(target=_load, daemon=True)
    worker.start()
    worker.join(timeout=_INJURY_FEED_WAIT_SEC)
    if worker.is_alive():
        # Feed still loading (cold cache / slow provider): proceed
        # without statuses rather than blocking the sim on it. The
        # side thread keeps running and warms the provider cache.
        return {}
    out = holder.get("map") or {}
    if out:
        _INJURY_STATUS_CACHE["ts"] = now
        _INJURY_STATUS_CACHE["map"] = out
    return out


def _status_hazard_mult(status: str, weeks_out: int) -> float:
    """Hazard multiplier for a designated starter ``weeks_out`` weeks
    from now (0 = the first remaining week)."""
    base = _STATUS_HAZARD_BASE.get(str(status or "").upper())
    if not base:
        return 1.0
    return 1.0 + (base - 1.0) * (_STATUS_HAZARD_DECAY ** max(weeks_out, 0))


def _player_team_map() -> dict:
    """Best-effort Sleeper pid -> current NFL team (canonical abbr).

    From the site's players index (which carries a daily-refreshed team
    overlay). Empty when the index is unavailable — schedule-based bye
    detection then simply doesn't fire and projection-absence inference
    still applies.
    """
    try:
        from utils.utils import load_players_index
        index = load_players_index() or {}
    except Exception:
        return {}
    out: dict = {}
    for pid, meta in index.items():
        if isinstance(meta, dict):
            team = str(meta.get("team") or "").strip().upper()
            if team:
                out[str(pid)] = team
    return out


# The 32 NFL team abbreviations, used only when the teams index is
# unavailable for deriving a week's bye teams from its schedule.
_ALL_NFL_TEAMS = {
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN",
    "DET", "GB", "HOU", "IND", "JAX", "KC", "LV", "LAC", "LAR", "MIA",
    "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB",
    "TEN", "WAS",
}


def _bye_teams_by_week(season: int, weeks: list) -> dict:
    """Week -> set of NFL teams with NO game that week (their bye).

    Derived from the actual schedule files: the teams appearing in a
    week's games are playing; every other NFL team is on bye. Fail
    closed per week: a week whose schedule can't be read, or that lists
    implausibly few teams (partial file), yields no bye set rather than
    a fabricated one.
    """
    if not season:
        return {}
    try:
        from utils.utils import load_week_schedule
    except Exception:
        return {}
    all_teams = set(_ALL_NFL_TEAMS)
    try:
        from utils.utils import load_teams_index
        teams_index = load_teams_index() or {}
        keys = {str(k).strip().upper() for k in teams_index.keys()}
        if len(keys) >= 28:
            all_teams = keys
    except Exception:
        pass
    out: dict = {}
    for week in weeks:
        try:
            games = load_week_schedule(season, int(week)) or []
        except Exception:
            continue
        playing: set = set()
        for game in games:
            if not isinstance(game, dict):
                continue
            for key in ("home", "away"):
                team = str(game.get(key) or "").strip().upper()
                if team:
                    playing.add(team)
        if len(playing) >= 20:
            out[int(week)] = all_teams - playing
    return out


def _schedule_unavailable_pids(
    pids: list,
    week: int,
    player_team_map: Optional[dict],
    bye_teams_by_week: Optional[dict],
) -> set:
    """Rostered players whose NFL team has no game in ``week``.

    A DST's pid IS its team abbreviation, so it is checked directly as
    well as through the team map.
    """
    bye_teams = (bye_teams_by_week or {}).get(week) or set()
    if not bye_teams:
        return set()
    team_map = player_team_map or {}
    return {
        str(pid) for pid in pids
        if str(pid) in bye_teams or team_map.get(str(pid)) in bye_teams
    }


def _compute_week_profiles(
    roster_pid_map: dict[int, list],
    week_ppg_maps: dict[int, dict],
    pos_map: dict,
    roster_positions: list,
    hist_avg_by_rid: dict[int, float],
    hist_std_by_rid: dict[int, float],
    strength_weights_by_rid: dict[int, dict],
    season: int = 0,
    reference_ppg_map: Optional[dict] = None,
    season_ppg_map: Optional[dict] = None,
    player_team_map: Optional[dict] = None,
    bye_teams_by_week: Optional[dict] = None,
    injury_status_map: Optional[dict] = None,
) -> dict[int, dict]:
    """Per-week (mean, std, injury params) for every team.

    ``strength_weights_by_rid`` carries each roster's own games-played-aware
    projection/actual weighting (see ``_strength_weights_for_teams``) so a
    team with 4 completed games and one with 1 completed game are blended
    independently instead of sharing one league-wide scalar.

    ``reference_ppg_map`` / ``season_ppg_map`` drive the full-weight
    week-specific availability adjustment in ``_team_week_profile``: a
    week only counts as a real slate (where an absent projection means
    the player is out that week) when its map is a real fetched slate,
    not the season-baseline fallback object.
    """
    profiles: dict[int, dict] = {}
    # Per-week player-profile std maps, built once per (season, week) and
    # cached — every roster's _team_week_profile in the same week shares it.
    profile_maps: dict[int, Optional[dict]] = {}
    all_pids = sorted({str(p) for pids in roster_pid_map.values() for p in pids})
    status_map = injury_status_map or {}
    known_out = {
        pid for pid in all_pids
        if status_map.get(pid) in _KNOWN_OUT_STATUSES
    } or None
    out_this_week = {
        pid for pid in all_pids if status_map.get(pid) == "OUT"
    }
    for week_index, (week, ppg_map) in enumerate(week_ppg_maps.items()):
        if week not in profile_maps:
            profile_maps[week] = _profile_std_map(
                all_pids, ppg_map, pos_map, season, week)
        pmap = profile_maps[week]
        week_is_real = (
            reference_ppg_map is not None
            and len(ppg_map) >= 50
            and ppg_map is not season_ppg_map
        )
        week_bye_teams = (bye_teams_by_week or {}).get(week) or set()
        # The merged normal-week map is the same for every roster this
        # week; build it once instead of once per team profile. A week
        # with schedule-confirmed byes also needs it even when its
        # projection map fell back to the season baseline.
        normal_map = (
            {**reference_ppg_map, **ppg_map}
            if reference_ppg_map is not None and (
                week_is_real or week_bye_teams
                or (week_index == 0 and out_this_week)
            )
            else None
        )
        wp: dict[int, dict] = {}
        for rid, pids in roster_pid_map.items():
            w = strength_weights_by_rid.get(rid) or {}
            sched = _schedule_unavailable_pids(
                pids, week, player_team_map, bye_teams_by_week,
            )
            if week_index == 0:
                # A current "Out" designation is this week's absence:
                # week-specific, like a bye, for the first week only.
                sched |= {str(p) for p in pids if str(p) in out_this_week}
            haz_mult = {
                str(p): _status_hazard_mult(status_map.get(str(p), ""), week_index)
                for p in pids
                if _status_hazard_mult(status_map.get(str(p), ""), week_index) != 1.0
            }
            wp[rid] = _team_week_profile(
                pids, ppg_map, pos_map, roster_positions,
                hist_avg_by_rid.get(rid, 0.0), hist_std_by_rid.get(rid, 0.0),
                float(w.get("projection_weight", 1.0)),
                rid=rid, games_played=w.get("games_played"),
                profile_std_map=pmap,
                reference_ppg_map=reference_ppg_map,
                week_is_real=week_is_real,
                normal_ppg_map=normal_map,
                schedule_unavailable_pids=sched or None,
                known_out_pids=known_out,
                hazard_mult_by_pid=haz_mult or None,
            )
        profiles[week] = wp
    return profiles


def _estimate_from_rosters(
    ctx: dict,
    ppg_map: Optional[dict] = None,
    pos_map: Optional[dict] = None,
) -> list[dict]:
    """
    Build synthetic team scoring profiles for preseason simulation.

    PPG source: Sleeper weekly projections aggregated into an active-week PPG.
    Players Sleeper does not project contribute 0.

    Uses position-aware lineup selection and per-team std dev estimated from
    the position composition of the projected starting lineup.

    When ppg_map/pos_map are supplied (by build_sim_state) they are used
    verbatim instead of being rebuilt, so the baseline team averages and the
    per-trade swap simulations share one identical PPG source — a no-op swap
    then produces a zero delta and real trades show only their true effect.
    """
    rosters          = ctx.get("rosters") or []
    roster_map       = ctx.get("roster_map") or {}
    roster_positions = ctx.get("roster_positions") or []
    season           = int(ctx.get("season") or 0)

    if not rosters:
        return []

    # If a prebuilt PPG map is supplied, skip the internal build entirely.
    if ppg_map is not None:
        if pos_map is None:
            pos_map = {}
        if not ppg_map and not pos_map:
            return []
        teams: list[dict] = []
        for roster in rosters:
            rid  = roster.get("roster_id")
            pids = roster.get("players") or []
            projected_avg, starters = _position_aware_lineup(
                pids, ppg_map, pos_map, roster_positions
            )
            projected_std = _team_std_from_starters(starters)
            name = (
                roster_map.get(str(rid))
                or roster_map.get(int(rid) if rid is not None else -1)
                or f"Team {rid}"
            )
            teams.append({
                "roster_id": int(rid),
                "name":      name,
                "wins":      0, "losses": 0, "ties": 0, "pf": 0.0,
                "avg":       round(projected_avg, 1),
                "std":       round(projected_std, 1),
                "starters":  starters,
            })
        return teams

    # ── Source 1: canonical Sleeper season projection ────────────────────────
    ppg_map: dict[str, dict] = {}
    try:
        from utils.projection_resolver import resolve_projected_ppg_many
        from utils.utils import load_players_index
        _players_idx = load_players_index() or {}
        _roster_ids = {str(pid) for roster in (ctx.get("rosters") or [])
                       for pid in (roster.get("players") or [])}
        _positions = {pid: str((_players_idx.get(pid) or {}).get("pos") or "")
                      for pid in _roster_ids}
        sleeper_data = resolve_projected_ppg_many(
            _roster_ids, ctx.get("raw_scoring_settings") or ctx.get("scoring_settings") or {},
            season, positions=_positions)
        for pid, info in sleeper_data.items():
            if (info.get("ppg") or 0) > 0:
                ppg_map[str(pid)] = {"ppg": info["ppg"], "pos": _positions.get(str(pid), "")}
        if ppg_map:
            logger.info("[playoff_odds] Using Sleeper projections: %d players", len(ppg_map))
    except Exception as exc:
        logger.warning("[playoff_odds] Sleeper projections unavailable: %s", exc)

    # Load player positions from DB as fallback for rookies not in usage cache
    pos_map: dict[str, str] = {}
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT player_id, position FROM player_values WHERE position IS NOT NULL"
            ).fetchall()
        pos_map = {str(r["player_id"]): str(r["position"]).upper() for r in rows}
    except Exception:
        logger.debug("suppressed exception", exc_info=True)

    if not ppg_map and not pos_map:
        return []

    teams: list[dict] = []
    for roster in rosters:
        rid  = roster.get("roster_id")
        pids = roster.get("players") or []

        projected_avg, starters = _position_aware_lineup(
            pids, ppg_map, pos_map, roster_positions
        )
        projected_std = _team_std_from_starters(starters)

        name = (
            roster_map.get(str(rid))
            or roster_map.get(int(rid) if rid is not None else -1)
            or f"Team {rid}"
        )
        teams.append({
            "roster_id": int(rid),
            "name":      name,
            "wins":      0,
            "losses":    0,
            "ties":      0,
            "pf":        0.0,
            "avg":       round(projected_avg, 1),
            "std":       round(projected_std, 1),
            "starters":  starters,
        })
    return teams


# ---------------------------------------------------------------------------
# In-season team data from team_stats DataFrame
# ---------------------------------------------------------------------------

def team_stats_have_played_games(team_stats) -> bool:
    """True only when at least one team has a real game on the board.

    Week 1 seeds a 0-0 ``team_stats`` frame so Standings is not blank before
    any leg finalizes. That frame must NOT flip the sim into the in-season
    path — otherwise ``_build_teams`` would run on a RangeIndex and mint
    fake roster_ids (0..N-1), which then mis-attribute playoff odds to the
    Front Office Report / trade-window card while the odds *table* (keyed by
    team name) still looks coherent.
    """
    if team_stats is None:
        return False
    try:
        if getattr(team_stats, "empty", True):
            return False
    except Exception:
        return False
    for col in ("G", "Wins", "Losses", "Ties"):
        if col not in getattr(team_stats, "columns", []):
            continue
        try:
            if float(team_stats[col].fillna(0).sum()) > 0:
                return True
        except Exception:
            continue
    if "PF" in getattr(team_stats, "columns", []):
        try:
            if float(team_stats["PF"].fillna(0).sum()) > 0:
                return True
        except Exception:
            pass
    return False


def season_started_evidence(ctx: dict) -> bool:
    """Hard evidence the season has already started, from the ctx itself.

    The preseason projection path (Case 1 in ``simulate_playoff_odds``) is
    keyed on ``team_stats`` alone, but a worker can hold a league ctx whose
    ``team_stats`` was seeded 0-0 (e.g. built while the provider's weekly
    fetch came back empty) long after real games were played. Serving the
    projection then fabricates a full 0-0 season in Week 9. This checks
    the independent signals the same ctx carries, strongest first:

    1. ``df_weekly`` rows flagged finalized that carry scored points.
    2. ``df_weekly`` scored rows in weeks before the current week (covers
       a missing/stale finalized flag).
    3. The ctx marks the season complete.
    4. ``current_week`` >= 2 for a season that is not in the future (the
       gameless-ctx shape seen live: weekly data empty at build time, but
       the NFL-state week had long since advanced).

    A genuine preseason ctx has none of these: no weekly rows, week 0/1,
    season not complete.
    """
    if not isinstance(ctx, dict):
        return False
    df_weekly = ctx.get("df_weekly")
    try:
        if df_weekly is not None and not getattr(df_weekly, "empty", True):
            cols = set(df_weekly.columns)
            if "points" in cols:
                pts = df_weekly["points"].fillna(0)
                if "finalized" in cols:
                    fin = df_weekly["finalized"] == True  # noqa: E712
                    if bool((pts[fin] > 0).any()):
                        return True
                current_week = int(ctx.get("current_week") or 0)
                if current_week > 1 and "week" in cols:
                    prior = df_weekly["week"] < current_week
                    if bool((pts[prior] > 0).any()):
                        return True
    except Exception:
        pass
    if ctx.get("season_complete"):
        return True
    try:
        current_week = int(ctx.get("current_week") or 0)
        season = int(ctx.get("season") or 0)
        current_season = int(ctx.get("current_season") or 0)
        if current_week >= 2 and season and current_season and season <= current_season:
            return True
    except (TypeError, ValueError):
        pass
    return False


# ---------------------------------------------------------------------------
# Preseason-prior decay: per-roster projection/actual strength weighting
# ---------------------------------------------------------------------------

def _games_played(team: dict) -> int:
    """Completed-game count for one roster, from its own wins/losses/ties.

    Computed per roster (not from a single global current_week) so platform
    quirks -- a delayed matchup, a provider adapter that lags the real NFL
    week, missing data for one team -- don't force every team in the league
    onto the same sample-size assumption.
    """
    try:
        return max(0, int(team.get("wins", 0) or 0)
                   + int(team.get("losses", 0) or 0)
                   + int(team.get("ties", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _last_completed_week(teams: list[dict]) -> int:
    """Last week finalized for every roster, based on authoritative records."""
    samples = [_games_played(team) for team in teams]
    return min(samples) if samples else 0


def _regular_season_progress(
    teams: list[dict], playoff_week_start: int, *, current_week: int = 0,
) -> tuple[list[int], list[int]]:
    """Return explicit completed and remaining regular-season week numbers.

    Provider ``current_week`` is frequently the active scoring/NFL period.  It
    is diagnostic only here; finalized W/L/T records decide which matchups are
    complete.  The exclusive stop is the playoff start, so Week 14 is included
    for a Week 15 playoff start.
    """
    expected = max(0, int(playoff_week_start) - 1)
    completed_count = min(_last_completed_week(teams), expected)
    completed = list(range(1, completed_count + 1))
    remaining = list(range(completed_count + 1, int(playoff_week_start)))
    if current_week and current_week != completed_count:
        logger.debug(
            "[playoff_odds] provider current_week=%s differs from last_completed_week=%s",
            current_week, completed_count,
        )
    return completed, remaining


def remaining_regular_season_weeks(
    teams: list[dict], playoff_week_start: int, *, current_week: int = 0,
) -> int:
    """Count of regular-season weeks still to play, from finalized records.

    Same source as the sim itself: ``_regular_season_progress`` derives the
    completed count from each team's wins/losses/ties, NOT the provider's
    in-progress ``current_week`` (Sleeper's week is the week being played, so
    ``playoff_week_start - current_week - 1`` undercounts by one). The API
    serves this so the header matches what the Monte Carlo run simulated.
    """
    _, remaining = _regular_season_progress(
        teams, playoff_week_start, current_week=current_week
    )
    return len(remaining)


def _log_schedule_progress(
    teams: list[dict], playoff_week_start: int,
    completed_weeks: list[int], remaining_weeks: list[int],
) -> None:
    expected = max(0, int(playoff_week_start) - 1)
    logger.debug(
        "[playoff_odds] playoff_week_start=%s regular_season_weeks=1..%s "
        "completed_weeks=%s remaining_weeks=%s completed_count=%s remaining_count=%s",
        playoff_week_start, expected, completed_weeks, remaining_weeks,
        len(completed_weeks), len(remaining_weeks),
    )
    for team in teams:
        completed = _games_played(team)
        if completed + len(remaining_weeks) != expected:
            logger.warning(
                "[playoff_odds] schedule length mismatch rid=%s completed=%s "
                "remaining=%s expected=%s",
                team.get("roster_id"), completed, len(remaining_weeks), expected,
            )


def _projection_actual_weights(games_played: int) -> tuple[float, float]:
    """(projection_weight, actual_weight) for a roster with ``games_played``
    completed games, via sample-size-aware preseason-prior decay.

    actual_weight     = games_played / (games_played + _PRESEASON_PRIOR_GAMES)
    projection_weight = 1.0 - actual_weight

    At games_played == 0 this is exactly (1.0, 0.0) -- preseason behavior is
    unchanged by construction. The prior never fully vanishes (it merely
    shrinks), so noisy/stale season-to-date scoring never has 100% control.
    """
    gp = max(0, games_played)
    actual_weight = gp / (gp + _PRESEASON_PRIOR_GAMES)
    projection_weight = 1.0 - actual_weight
    return projection_weight, actual_weight


def _strength_weights_for_teams(teams: list[dict]) -> dict[int, dict]:
    """{roster_id: {games_played, projection_weight, actual_weight}} for every
    team, replacing the old single league-wide blend scalar so each roster's
    sample size drives its own prior decay independently.
    """
    out: dict[int, dict] = {}
    for t in teams:
        gp = _games_played(t)
        proj_w, act_w = _projection_actual_weights(gp)
        out[t["roster_id"]] = {
            "games_played":     gp,
            "projection_weight": proj_w,
            "actual_weight":     act_w,
        }
    return out


def _roster_id_for_owner(owner: str, roster_map: Optional[dict], index_val) -> Optional[int]:
    """Map a standings owner name (or index) onto a real league roster_id."""
    name = str(owner or "").strip()
    if roster_map and name:
        for rid, mapped in roster_map.items():
            if str(mapped or "").strip() == name:
                try:
                    return int(rid)
                except (TypeError, ValueError):
                    continue
    try:
        rid = int(index_val)
    except (TypeError, ValueError):
        return None
    if not roster_map:
        return rid
    # Only accept the index when it is a real roster key — never a RangeIndex
    # slot that merely collides with a team id (the Week-1 seed bug).
    if str(rid) in roster_map:
        return rid
    try:
        if rid in roster_map:
            return rid
    except Exception:
        pass
    return None


def _build_teams(team_stats, roster_map: Optional[dict] = None) -> list[dict]:
    """Build sim team rows from standings, keyed by real roster_id.

    ``team_stats`` is owner-oriented with a default RangeIndex. Never treat
    that index as roster_id when a roster_map is available — resolve through
    the owner name instead.
    """
    teams = []
    seen: set[int] = set()
    for idx in team_stats.index:
        row = team_stats.loc[idx]
        owner = str(row.get("owner", "") or "")
        rid = _roster_id_for_owner(owner, roster_map, idx)
        if rid is None or rid in seen:
            continue
        seen.add(rid)
        wins = int(row.get("Wins", 0) or 0)
        losses = int(row.get("Losses", 0) or 0)
        ties = int(row.get("Ties", 0) or 0)
        pf = float(row.get("PF", 0) or 0)
        avg = _safe_float(row.get("AVG", 80), 80.0)
        # pandas' groupby(...).std() returns NaN for a 1-game sample (ddof=1
        # needs >=2 points), which would otherwise silently poison the whole
        # Monte Carlo run once fed through downstream variance math. Treat a
        # NaN/invalid STD as "no reliable historical std yet" (0.0) so the
        # preseason-prior variance blend in _team_week_profile carries it,
        # rather than flooring straight to _MIN_STD and hiding the fact that
        # this is a single-game sample.
        std_raw = _safe_float(row.get("STD", 0.0), 0.0)
        std = std_raw if std_raw > 0 else 0.0
        teams.append({
            "roster_id": rid,
            "name": owner or f"Team {rid}",
            "wins": wins, "losses": losses, "ties": ties,
            "pf": pf, "avg": avg, "std": std,
        })
    return teams


# ---------------------------------------------------------------------------
# Completed-season result (100 % / 0 %)
# ---------------------------------------------------------------------------

def _actual_results(teams: list[dict], playoff_teams: int,
                    division_map: Optional[dict] = None) -> list[dict]:
    n_byes   = _n_byes(playoff_teams)
    # Final seeding is the standings surface's own order: wins with ties at
    # 0.5, division winners ahead of wild cards, then PF. Sorting on raw
    # wins here dropped ties (and ignored divisions) on the completed path.
    seed_rows = [{
        "wins": t["wins"], "ties": t.get("ties", 0), "pf": t["pf"],
        "div_record": t.get("div_record"),
        "division": (division_map or {}).get(t.get("roster_id"), t.get("division") or 0),
    } for t in teams]
    try:
        from utils.standings import playoff_seed_order
        ranked = [teams[i] for i in playoff_seed_order(seed_rows)]
    except Exception:
        ranked = sorted(
            teams,
            key=lambda t: (-_initial_standings_value(t), -t["pf"]),
        )
    made     = {t["roster_id"] for t in ranked[:playoff_teams]}
    bye_set  = {t["roster_id"] for t in ranked[:n_byes]}
    top_seed = ranked[0]["roster_id"] if ranked else None

    return [{
        "roster_id":        t["roster_id"],
        "team_name":        t["name"],
        "wins":             t["wins"],
        "losses":           t["losses"],
        "ties":             t["ties"],
        "playoff_pct":      100.0 if t["roster_id"] in made    else 0.0,
        "bye_pct":          100.0 if t["roster_id"] in bye_set else 0.0,
        "first_seed_pct":   100.0 if t["roster_id"] == top_seed else 0.0,
        "miss_pct":         0.0   if t["roster_id"] in made    else 100.0,
        "avg_final_wins":   float(t["wins"]),
        "avg_final_losses": float(t["losses"]),
        "n_sims":           0,
        "is_complete":      True,
        "is_projected":     False,
        # No remaining week to partition on once the season is final; the
        # weekly-impact fields stay present but null (see _pack_mc_results).
        "impact_week":      None,
        "playoff_if_win":   None,
        "playoff_if_lose":  None,
        "bye_if_win":       None,
        "bye_if_lose":      None,
        "first_seed_if_win":  None,
        "first_seed_if_lose": None,
        "swing":            None,
        "root_for":         [],
    } for t in teams]


# ---------------------------------------------------------------------------
# Schedule helpers
# ---------------------------------------------------------------------------

def _fetch_remaining_schedule(
    platform: str,
    league_id: str,
    season: int,
    weeks: list[int],
) -> dict[int, list[tuple[int, int]]]:
    """Return only weeks the platform has actually paired (real schedule).

    Weeks with empty / null ``matchup_id`` rows are omitted so callers fall
    back to the deterministic round-robin until the commissioner publishes.
    """
    if not league_id or not weeks:
        return {}
    try:
        from dashboard_services.platform_api import get_matchups
    except ImportError:
        return {}

    result: dict[int, list[tuple[int, int]]] = {}
    for week in weeks:
        try:
            raw = get_matchups(platform, league_id, week, season) or []
        except Exception:
            continue
        by_mid: dict = defaultdict(list)
        for m in raw:
            mid = m.get("matchup_id")
            rid = m.get("roster_id")
            # Null / 0 matchup_id means "not scheduled yet" on Sleeper (and
            # ESPN never emits 0). Require a real mid before treating the
            # week as published.
            if mid is None or mid == "" or mid == 0:
                continue
            if rid is None:
                continue
            try:
                by_mid[int(mid)].append(int(rid))
            except (TypeError, ValueError):
                continue
        pairs = [(v[0], v[1]) for v in by_mid.values() if len(v) == 2]
        if pairs:
            result[week] = pairs
    return result


def _schedule_fingerprint(
    platform: str,
    league_id: str,
    season: int,
    weeks: list[int],
) -> str:
    """Stable hash of the published H2H slate (or ``fallback`` if none yet).

    Used by sim-state / playoff-odds caches so odds rebuild the moment the
    platform posts real pairings instead of serving a round-robin sim until
    an unrelated roster change or TTL expiry.
    """
    if not league_id or not weeks:
        return "fallback"
    real = _fetch_remaining_schedule(platform, league_id, season, weeks)
    if not real:
        return "fallback"
    parts: list[str] = []
    for week in sorted(real):
        pairs = tuple(
            sorted(tuple(sorted(pair)) for pair in real[week])
        )
        parts.append(f"{week}:{pairs}")
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()


def playoff_schedule_sig(ctx: dict, platform: str = "sleeper") -> str:
    """Fingerprint of the league's published regular-season schedule.

    Scans weeks 1 .. playoff_week_start-1 so a mid-preseason publish
    invalidates caches even when ``current_week`` is still 0.
    """
    settings = ctx.get("league_settings") or {}
    playoff_week_start = int(settings.get("playoff_week_start") or 15)
    season = int(ctx.get("season") or 0)
    league_id = str(ctx.get("league_id") or "")
    weeks = list(range(1, max(2, playoff_week_start)))
    return _schedule_fingerprint(platform, league_id, season, weeks)


def _fallback_schedule(
    teams: list[dict],
    weeks: list[int],
    division_map: dict[int, int],
) -> dict[int, list[tuple[int, int]]]:
    """Route to divisional or plain round-robin based on whether divisions exist."""
    if division_map:
        return _divisional_schedule(teams, weeks, division_map)
    return _round_robin_schedule(teams, weeks)


def _resolve_schedule(
    platform: str,
    league_id: str,
    season: int,
    weeks: list[int],
    teams: list[dict],
    division_map: dict[int, int],
) -> dict[int, list[tuple[int, int]]]:
    """Single schedule source shared by every simulation path.

    Prefers the real published schedule and switches to it the moment it is
    decided — per week. Any week the platform hasn't published yet is filled
    from the deterministic fallback so coverage is complete and identical
    across all callers. Once the real schedule is fully published, every
    simulation uses it verbatim.
    """
    real = _fetch_remaining_schedule(platform, league_id, season, weeks)
    missing = [w for w in weeks if w not in real]
    if not missing:
        return real
    fallback = _fallback_schedule(teams, missing, division_map)
    # Real takes precedence per week; fallback only fills undecided weeks.
    return {**fallback, **real}


def _round_robin_schedule(
    teams: list[dict],
    weeks: list[int],
) -> dict[int, list[tuple[int, int]]]:
    """
    Balanced round-robin (circle method): fix one team, rotate the rest.
    Produces N-1 unique rounds then cycles — matches Sleeper's default.

    Teams are sorted by roster_id so the generated schedule is identical
    regardless of the order teams are passed in. This keeps the fallback
    schedule universal across every caller (playoff-odds page, archetype
    swap sims, etc.) so all simulations share one schedule.
    """
    ids = sorted(t["roster_id"] for t in teams)
    n   = len(ids)
    if n < 2:
        return {}

    if n % 2 == 1:
        ids = ids + [None]
        n += 1

    fixed    = ids[0]
    rotating = ids[1:]
    n_rounds = n - 1

    schedule: dict[int, list[tuple[int, int]]] = {}
    for week_idx, week in enumerate(weeks):
        r   = week_idx % n_rounds
        rot = rotating[-r:] + rotating[:-r] if r else rotating[:]
        pairs: list[tuple[int, int]] = []
        if fixed is not None and rot[0] is not None:
            pairs.append((fixed, rot[0]))
        for j in range(1, n // 2):
            a, b = rot[j], rot[n - 1 - j]
            if a is not None and b is not None and a != b:
                pairs.append((a, b))
        if pairs:
            schedule[week] = pairs
    return schedule


def _divisional_schedule(
    teams: list[dict],
    weeks: list[int],
    division_map: dict[int, int],
) -> dict[int, list[tuple[int, int]]]:
    """
    Divisional schedule: intra-division pairs appear twice, inter-division once.

    Builds a pool of all desired matchups for the season, then greedily
    packs them into weekly slots (each team plays once per week).
    Mirrors the frequency weighting of Sleeper's divisional scheduling.
    """
    from collections import defaultdict as _dd
    by_div: dict[int, list[int]] = _dd(list)
    for t in sorted(teams, key=lambda x: x["roster_id"]):
        div = division_map.get(t["roster_id"], 1)
        by_div[div].append(t["roster_id"])

    if len(by_div) < 2:
        return _round_robin_schedule(teams, weeks)

    # Iterate divisions in sorted key order so the schedule is deterministic
    # and identical across all callers (one universal schedule).
    divisions = [sorted(by_div[d]) for d in sorted(by_div)]
    n_teams   = len(teams)
    n_weeks   = len(weeks)
    n_per_week = n_teams // 2

    # Intra-division pairs (each appears twice in pool)
    intra_pairs: list[tuple[int, int]] = []
    for div_ids in divisions:
        for i in range(len(div_ids)):
            for j in range(i + 1, len(div_ids)):
                intra_pairs.append((div_ids[i], div_ids[j]))

    # Inter-division pairs (each appears once; cycle to fill remaining weeks)
    inter_pairs: list[tuple[int, int]] = []
    for d1 in range(len(divisions)):
        for d2 in range(d1 + 1, len(divisions)):
            for a in divisions[d1]:
                for b in divisions[d2]:
                    inter_pairs.append((a, b))

    # Pool: intra × 2 first so intra games are scheduled early,
    # then inter cycling to fill all weeks
    pool = list(intra_pairs) * 2 + list(inter_pairs)
    target = n_per_week * n_weeks
    while len(pool) < target:
        pool.extend(inter_pairs)
    pool = pool[:target]  # trim excess (cycles already guaranteed coverage)

    # Greedy weekly matching: each team appears at most once per round
    schedule: dict[int, list[tuple[int, int]]] = {}
    remaining = pool
    for week in weeks:
        round_pairs: list[tuple[int, int]] = []
        used: set[int] = set()
        leftover: list[tuple[int, int]] = []
        for a, b in remaining:
            if a not in used and b not in used:
                round_pairs.append((a, b))
                used.add(a)
                used.add(b)
            else:
                leftover.append((a, b))
        if round_pairs:
            schedule[week] = round_pairs
        remaining = leftover
        if not remaining:
            break
    return schedule


# ---------------------------------------------------------------------------
# Monte Carlo engine (vectorised)
# ---------------------------------------------------------------------------

def _sample_scores(
    rng: "np.random.Generator",
    mean: float,
    std: float,
    n_sims: int,
) -> "np.ndarray":
    """Draw n_sims weekly scores from a right-skewed distribution.

    Two improvements over a plain Normal draw:

    1. Skew-normal shape — weekly fantasy totals are right-skewed (occasional
       boom weeks, a thin floor), so a Gaussian understates upside ceilings.
       The latent skew-normal z = delta*|u0| + sqrt(1-delta^2)*u1 is
       standardised and rescaled to the requested (mean, std), so the mean and
       variance are preserved exactly while injecting realistic positive skew.

    2. Antithetic variates — the symmetric component u1 is mirrored between the
       first and second half of the sims (z uses +u1 / -u1 over the same |u0|).
       Sim i and sim i+half are therefore mirror seasons, which cancels much of
       the sampling noise in win counts and points-for, tightening playoff-odds
       estimates (and trade deltas) without raising n_sims.
    """
    half = (n_sims + 1) // 2
    u0 = rng.standard_normal(half).astype(np.float32)
    u1 = rng.standard_normal(half).astype(np.float32)
    c  = np.float32(math.sqrt(1.0 - _SKEW_DELTA * _SKEW_DELTA))
    d  = np.float32(_SKEW_DELTA)
    half_normal = np.abs(u0)
    z_pos = d * half_normal + c * u1
    z_neg = d * half_normal - c * u1          # antithetic on the symmetric part
    z = np.concatenate([z_pos, z_neg])[:n_sims]
    z_std = (z - np.float32(_SKEW_Z_MEAN)) / np.float32(_SKEW_Z_STD)
    scores = np.float32(mean) + np.float32(std) * z_std
    return np.maximum(scores, 0).astype(np.float32)


def _sample_injury_duration(rng: "np.random.Generator", shape) -> "np.ndarray":
    """Draw injury durations (weeks) from the empirical distribution.

    Always draws a full `shape` array (even where unused) so the rng stream is
    consumed identically every week — preserving common random numbers between
    before/after trade sims.
    """
    u = rng.random(shape, dtype=np.float32)
    dur = np.ones(shape, dtype=np.int16)
    thresh = 0.0
    for choice, prob in zip(_inj._INJURY_DURATION_CHOICES, _inj._INJURY_DURATION_PROBS):
        dur[u >= thresh] = choice
        thresh += prob
    return dur


def _apply_injuries(
    rng: "np.random.Generator",
    scores: "np.ndarray",
    lost: Optional["np.ndarray"],
    onset_haz: Optional["np.ndarray"],
    state: Optional["np.ndarray"],
    n_sims: int,
) -> tuple["np.ndarray", Optional["np.ndarray"]]:
    """Subtract multi-week injury losses and advance per-starter injury state.

    `state` is an (n_sims, k) int array of weeks-remaining-out per starter slot,
    carried across the schedule. Each week a healthy starter newly goes down with
    its position ONSET rate and is then out for a sampled duration; while out, the
    substitution loss (starter − best bench replacement) applies. Returns the
    adjusted scores and the updated state. The rng is shared so before/after sims
    stay paired.
    """
    if lost is None or state is None or lost.shape[0] == 0:
        return scores, state
    k = lost.shape[0]
    cur = state[:, :k]
    currently_out = cur > 0
    onset = (~currently_out) & (rng.random((n_sims, k), dtype=np.float32) < onset_haz)
    dur = _sample_injury_duration(rng, (n_sims, k))
    cur = np.where(onset, dur, cur)
    is_out = cur > 0
    lost_pts = (is_out * lost).sum(axis=1)
    state[:, :k] = np.maximum(cur - 1, 0)   # decrement for next week
    return np.maximum(scores - lost_pts, 0).astype(np.float32), state


# Module-level lock so overlapping suggestion requests (rapid strategy-chip
# clicks) share one freeze build instead of each replaying the full season.
_FREEZE_LOCK = threading.Lock()


def _rng_for_team(seed: Optional[int], roster_id: int) -> "np.random.Generator":
    """Independent deterministic RNG stream per roster.

    Splitting the seed by roster_id lets a trade swap re-simulate only the
    teams whose lineups changed while every other team's weekly scores stay
    bit-identical (common random numbers) — without replaying the whole league.
    """
    if seed is None:
        return np.random.default_rng()
    mix = (int(seed) ^ ((int(roster_id) + 1) * 0x9E3779B9)) & 0xFFFFFFFF
    return np.random.default_rng(mix)


def _playing_weeks_by_rid(
    matchups_by_week: dict[int, list[tuple[int, int]]],
) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for week in sorted(matchups_by_week.keys()):
        seen: set[int] = set()
        for a, b in matchups_by_week[week]:
            if a not in seen:
                out[a].append(week)
                seen.add(a)
            if b not in seen:
                out[b].append(week)
                seen.add(b)
    return out


def _team_kmax(week_profiles: dict, roster_id: int) -> int:
    k = 0
    for wp in week_profiles.values():
        p = wp.get(roster_id)
        if p is not None:
            k = max(k, int(p["lost"].shape[0]))
    return k


# Opponent correlation: two teams in the same game share pace and
# game environment, so their fantasy totals co-move (shootouts lift
# both, rock fights sink both). Independent draws miss that entirely.
# Each matchup-week gets a shared standard-normal game factor, seeded
# deterministically from (seed, week, the pair) so both teams — and a
# trade re-sim of just one of them — draw the SAME factor. A team's
# score keeps its own mean/std; the shared factor induces correlation
# _GAME_ENV_CORR between opponents' totals.
_GAME_ENV_CORR = 0.15
_GAME_ENV_COEF = math.sqrt(_GAME_ENV_CORR)
_GAME_ENV_SHRINK = math.sqrt(1.0 - _GAME_ENV_CORR)


def _game_factor(
    seed: Optional[int], week: int, rid_a: int, rid_b: int, n_sims: int,
) -> "np.ndarray":
    lo, hi = (rid_a, rid_b) if rid_a <= rid_b else (rid_b, rid_a)
    mix = (
        (int(seed) if seed is not None else 0)
        ^ (int(week) * 0x85EBCA6B)
        ^ (int(lo) * 0x27D4EB2F)
        ^ (int(hi) * 0x165667B1)
    ) & 0xFFFFFFFF
    return np.random.default_rng(mix).standard_normal(n_sims).astype(np.float32)


def _opponents_by_rid_week(matchups_by_week: dict) -> dict:
    """{roster_id: {week: opponent_roster_id}} from the matchup pairs."""
    out: dict[int, dict[int, int]] = defaultdict(dict)
    for week, pairs in (matchups_by_week or {}).items():
        for a, b in pairs:
            out[a][week] = b
            out[b][week] = a
    return out


def _score_one_team(
    roster_id: int,
    playing_weeks: list[int],
    week_profiles: dict,
    fb_avg: float,
    fb_std: float,
    n_sims: int,
    seed: Optional[int],
    kmax: int,
    opponents_by_week: Optional[dict] = None,
) -> dict[int, "np.ndarray"]:
    """Draw this team's weekly scores from its own RNG stream.

    Injury state carries across the weeks this team actually plays (bye weeks
    are skipped, matching the historical matchup-loop behaviour).

    When ``opponents_by_week`` names this week's opponent, the drawn
    score is blended with that matchup's shared game factor (see
    _GAME_ENV_CORR) so opponents' totals co-move; the team's own mean
    and std are preserved.
    """
    rng = _rng_for_team(seed, roster_id)
    state = np.zeros((n_sims, kmax), dtype=np.int16) if kmax else None
    out: dict[int, np.ndarray] = {}
    for week in playing_weeks:
        p = (week_profiles.get(week) or {}).get(roster_id)
        if p is not None:
            mean, std = float(p["mean"]), float(p["std"])
            lost = p["lost"]
            haz = p["haz"]
            onset = haz / np.float32(_inj._INJURY_MEAN_DURATION) if haz.shape[0] else haz
        else:
            mean, std, lost, onset = fb_avg, fb_std, None, None
        sa = _sample_scores(rng, mean, std, n_sims)
        sa, state = _apply_injuries(rng, sa, lost, onset, state, n_sims)
        opp = (opponents_by_week or {}).get(week)
        if opp is not None and std > 0:
            g = _game_factor(seed, week, roster_id, int(opp), n_sims)
            sa = np.maximum(
                mean + (sa - mean) * np.float32(_GAME_ENV_SHRINK)
                + np.float32(_GAME_ENV_COEF * std) * g,
                0,
            ).astype(np.float32)
        out[week] = sa
    return out


def _simulate_week_scores(
    teams: list[dict],
    matchups_by_week: dict[int, list[tuple[int, int]]],
    week_profiles: dict[int, dict],
    n_sims: int,
    seed: Optional[int],
    playing_weeks: Optional[dict[int, list[int]]] = None,
    median_match: bool = False,
) -> tuple[dict[int, dict[int, "np.ndarray"]], "np.ndarray", dict[int, list[int]]]:
    """Draw weekly scores for every team.

    Returns ``(score_map, games_per_team, playing_weeks)`` where
    ``score_map[week][roster_id]`` is an ``(n_sims,)`` array.
    ``games_per_team`` counts the remaining games each team still has to play
    (two per week — head-to-head plus the median game — in median leagues).
    """
    n = len(teams)
    idx = {t["roster_id"]: i for i, t in enumerate(teams)}
    if playing_weeks is None:
        playing_weeks = _playing_weeks_by_rid(matchups_by_week)
    games_per_week = 2.0 if median_match else 1.0
    games_per_team = np.zeros(n, dtype=np.float32)
    for rid, weeks in playing_weeks.items():
        i = idx.get(rid)
        if i is not None:
            games_per_team[i] = games_per_week * float(len(weeks))
    fb_avg = {t["roster_id"]: float(t.get("avg", 0.0)) for t in teams}
    fb_std = {
        t["roster_id"]: max(float(t.get("std", _MIN_STD)), _MIN_STD) for t in teams
    }
    opp_map = _opponents_by_rid_week(matchups_by_week)
    score_map: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    for t in teams:
        rid = t["roster_id"]
        sm = _score_one_team(
            rid,
            playing_weeks.get(rid, []),
            week_profiles,
            fb_avg[rid],
            fb_std[rid],
            n_sims,
            seed,
            _team_kmax(week_profiles, rid),
            opponents_by_week=opp_map.get(rid),
        )
        for week, arr in sm.items():
            score_map[week][rid] = arr
    return score_map, games_per_team, playing_weeks


def mathematical_clinch_elimination(init_value, games_remaining, playoff_teams):
    """Conservative mathematical clinch / elimination from win-value bounds.

    ``init_value`` is each team's current standings value (wins + 0.5 per
    tie) and ``games_remaining`` the games each team has left. A team has
    CLINCHED a berth if, even losing out while everyone who could pass
    them wins out, fewer than ``playoff_teams`` teams can finish ahead.
    It is ELIMINATED if at least ``playoff_teams`` teams are guaranteed
    ahead even if it wins out. The bounds ignore the joint schedule and
    tiebreakers, so they never falsely declare certainty. This is the one
    shared definition: the regular-season Monte Carlo (``_pack_mc_results``)
    and the separate playoff-bracket sim both use it, directly or through
    the exact 100.0 / 0.0 playoff percentages it produces there.

    Returns ``(clinched, eliminated)`` boolean numpy arrays.
    """
    init_value = np.asarray(init_value, dtype=np.float64)
    rem = np.asarray(games_remaining, dtype=np.float64)
    n = len(init_value)
    t_min = init_value                    # worst case: lose out
    t_max = init_value + rem              # best case: win out
    opp_max = init_value + rem
    clinched = np.zeros(n, dtype=bool)
    eliminated = np.zeros(n, dtype=bool)
    for i in range(n):
        can_be_ahead = int(np.sum(opp_max >= t_min[i])) - 1   # exclude self
        guaranteed_ahead = int(np.sum(init_value > t_max[i]))
        clinched[i] = can_be_ahead < playoff_teams
        eliminated[i] = guaranteed_ahead >= playoff_teams
    return clinched, eliminated


def _pack_mc_results(
    teams: list[dict],
    wins: "np.ndarray",
    pf: "np.ndarray",
    ties_gained: "np.ndarray",
    games_per_team: "np.ndarray",
    playoff_teams: int,
    n_sims: int,
    division_map: Optional[dict] = None,
    div_pct: "Optional[np.ndarray]" = None,
    first_week: Optional[int] = None,
    first_games: Optional[list] = None,
    first_won: "Optional[np.ndarray]" = None,
    first_lost: "Optional[np.ndarray]" = None,
) -> list[dict]:
    n = len(teams)
    n_byes = _n_byes(playoff_teams)
    # Rank the way real standings do: overall win value first, division
    # win% breaks overall ties, then PF — the same chain as
    # utils.standings.playoff_seed_order. Compute in float64: wins*1e6
    # reaches ~1.3e7 in a full season, past float32's exact-integer range
    # (2^24 ≈ 1.68e7, ULP ≥ 1.0 above ~8.4e6), which silently collapses the PF
    # tiebreaker for teams within ~1 pt — flipping seeding in tight bubble races.
    # ``wins`` here is the standings value (initial ties already credited at
    # 0.5 by _standings_from_score_map). In division leagues the seed key
    # additionally lifts each division winner ahead of the wild cards, the
    # way the standings surface seeds (utils.standings.playoff_seed_order).
    if div_pct is not None:
        # Bands: a half-win step is 5e5, division win% spans 1e3, and PF
        # scaled by 1e-3 tops out around 3, so neither lower band can ever
        # leak into the one above it.
        rank_key = (wins.astype(np.float64) * 1e6
                    + np.asarray(div_pct, dtype=np.float64) * 1e3
                    + pf.astype(np.float64) * 1e-3)
    else:
        rank_key  = wins.astype(np.float64) * 1e6 + pf.astype(np.float64)
    seed_key  = _division_adjusted_seed_key(rank_key, teams, division_map)
    team_rank = np.argsort(np.argsort(-seed_key, axis=1), axis=1)  # 0 = best

    in_playoffs = (team_rank < playoff_teams).mean(axis=0) * 100
    got_bye     = (team_rank < n_byes).mean(axis=0) * 100 if n_byes else np.zeros(n)
    is_first    = (team_rank == 0).mean(axis=0) * 100

    # ── Playoff Path weekly impact: the same sims, partitioned on the
    # first remaining week's head-to-head results. No extra sim runs: the
    # in/bye/first-seed masks above are re-averaged over the sims where a
    # team (or a game winner) won or lost that week. A tied game sets neither the won
    # nor the lost partition, and a team with no H2H game that week (a bye
    # week) gets nulls rather than a fabricated split. Conditionals are
    # clamped like the headline odds (a projection never reads 0 / 100).
    in_mask  = team_rank < playoff_teams
    bye_mask = (team_rank < n_byes) if n_byes else np.zeros_like(in_mask)
    first_mask = team_rank == 0

    def _clamp_cond(v) -> Optional[float]:
        if v is None:
            return None
        return round(min(99.9, max(0.1, float(v))), 1)

    def _cond(mask2d, sel, i) -> Optional[float]:
        if sel is None or not bool(np.any(sel)):
            return None
        return _clamp_cond(mask2d[sel, i].mean() * 100)

    cond: list[dict] = []
    for i in range(n):
        entry: dict = {
            "playoff_if_win": None, "playoff_if_lose": None,
            "bye_if_win": None, "bye_if_lose": None,
            "first_seed_if_win": None, "first_seed_if_lose": None,
            "swing": None, "root_for": [],
        }
        if first_won is not None and first_lost is not None:
            won_i, lost_i = first_won[:, i], first_lost[:, i]
            entry["playoff_if_win"]  = _cond(in_mask, won_i, i)
            entry["playoff_if_lose"] = _cond(in_mask, lost_i, i)
            if n_byes:
                entry["bye_if_win"]  = _cond(bye_mask, won_i, i)
                entry["bye_if_lose"] = _cond(bye_mask, lost_i, i)
            # First seed exists in every format (unlike byes), so its
            # splits are not gated on n_byes: rank 0 in the same sims.
            entry["first_seed_if_win"]  = _cond(first_mask, won_i, i)
            entry["first_seed_if_lose"] = _cond(first_mask, lost_i, i)
            if (entry["playoff_if_win"] is not None
                    and entry["playoff_if_lose"] is not None):
                entry["swing"] = round(
                    entry["playoff_if_win"] - entry["playoff_if_lose"], 1)
            for ga, gb in (first_games or []):
                if i == ga or i == gb:
                    continue
                a_won, b_won = first_won[:, ga], first_won[:, gb]
                entry["root_for"].append({
                    "a": teams[ga]["roster_id"],
                    "b": teams[gb]["roster_id"],
                    "playoff_if_a": _cond(in_mask, a_won, i),
                    "playoff_if_b": _cond(in_mask, b_won, i),
                    "bye_if_a":     _cond(bye_mask, a_won, i) if n_byes else None,
                    "bye_if_b":     _cond(bye_mask, b_won, i) if n_byes else None,
                    # First seed, like the team's own first_seed_if_win /
                    # if_lose, is not gated on n_byes: rank 0 exists in
                    # every format, so the partition is always honest.
                    "first_seed_if_a": _cond(first_mask, a_won, i),
                    "first_seed_if_b": _cond(first_mask, b_won, i),
                })
        cond.append(entry)

    # Draft-pick outlook — the inverse of playoff success. Dynasty/rookie draft
    # order is reverse standings, so the worst finishers hold the best picks.
    # rank n-1 (dead last)  → pick 1.01;  rank >= n-3 → a top-3 pick.
    pick_one    = (team_rank == n - 1).mean(axis=0) * 100
    top3_pick   = (team_rank >= max(0, n - 3)).mean(axis=0) * 100
    # Projected draft slot: best record (rank 0) drafts last (slot n),
    # worst record (rank n-1) drafts first (slot 1).
    avg_slot    = (n - team_rank).mean(axis=0)

    init_wins   = np.array([t["wins"]   for t in teams], dtype=np.float32)
    init_losses = np.array([t["losses"] for t in teams], dtype=np.float32)
    init_ties   = np.array([t["ties"]   for t in teams], dtype=np.float32)
    # Standings value of the games already played (ties at 0.5). The wins
    # matrix is seeded with this, so clinch bounds and record outputs must
    # be expressed against it — not raw wins — or every existing tie is
    # dropped a second time here.
    init_value  = init_wins + 0.5 * init_ties
    avg_wins    = wins.mean(axis=0)
    avg_ties_gained = ties_gained.mean(axis=0)
    avg_final_ties  = init_ties + avg_ties_gained
    # ``wins`` is the standings value and credits half a win per tie — both
    # the ties already played and the ones gained in the sim. Projected
    # record output is conventional W-L-T, so remove both half-credits there.
    avg_record_wins = avg_wins - 0.5 * init_ties - 0.5 * avg_ties_gained
    # Use per-team games scheduled so bye weeks don't inflate projected losses.
    # `wins` already credits 0.5 per tie, so subtract that half back out — a tie is
    # a tie, not half a loss.
    avg_losses  = (init_losses + games_per_team
                   - (avg_wins - init_value) - 0.5 * avg_ties_gained)

    # Mathematical clinch / elimination (consistent with the sim's top-N-by-record
    # seeding). A team has CLINCHED a berth if, even losing out while everyone who
    # could pass them wins out, fewer than `playoff_teams` teams can finish ahead.
    # It's ELIMINATED if at least `playoff_teams` teams are guaranteed ahead even
    # if it wins out. Bounds are conservative (ignore the joint schedule and
    # tiebreakers) so they never falsely declare certainty.
    rem      = games_per_team               # remaining games per team
    t_min    = init_value                   # worst case: lose out
    t_max    = init_value + rem             # best case: win out
    opp_max  = init_value + rem
    clinched   = np.zeros(n, dtype=bool)
    eliminated = np.zeros(n, dtype=bool)
    # No games left and a deterministic table (every sim row identical):
    # the seed order IS the final result, so berths are exact, not clamped
    # 99.9 / 0.1 — e.g. a 5-1-1 team ahead of a 5-2-0 team on equal PF is
    # in at 100%, not 99.9%.
    _deterministic = (
        float(np.sum(rem)) == 0.0 and n_sims > 0
        and bool(np.all(wins == wins[0])) and bool(np.all(pf == pf[0]))
    )
    if _deterministic:
        clinched   = in_playoffs >= 100.0
        eliminated = in_playoffs <= 0.0
    elif division_map and len({d for d in division_map.values() if d}) >= 2:
        # Division-winner seeding makes the value-only bounds unsound (a
        # lower-value division winner still seeds ahead of a wild card), so
        # in division leagues with games left we declare no mathematical
        # certainty rather than risk a false clinch/elimination.
        pass
    else:
        clinched, eliminated = mathematical_clinch_elimination(
            init_value, rem, playoff_teams,
        )

    # A projection should never read a literal 100% or 0% unless the spot is
    # mathematically settled: with finite sims a saturated outcome just means the
    # sample never hit the rare collapse/surge. Clamp the undecided ones.
    def _playoff_pct(i: int) -> float:
        if clinched[i]:
            return 100.0
        if eliminated[i]:
            return 0.0
        return round(min(99.9, max(0.1, float(in_playoffs[i]))), 1)

    return [{
        "roster_id":        t["roster_id"],
        "team_name":        t["name"],
        "wins":             t["wins"],
        "losses":           t["losses"],
        "ties":             t["ties"],
        "playoff_pct":      _playoff_pct(i),
        "bye_pct":          round(min(99.9, float(got_bye[i])), 1),
        "first_seed_pct":   round(min(99.9, float(is_first[i])), 1),
        "pick_one_pct":     round(min(99.9, float(pick_one[i])), 1),
        "top3_pick_pct":    round(min(99.9, float(top3_pick[i])), 1),
        "avg_draft_slot":   round(float(avg_slot[i]),     1),
        "miss_pct":         round(100 - _playoff_pct(i), 1),
        "avg_final_wins":   round(float(avg_record_wins[i]), 1),
        "avg_final_losses": round(float(avg_losses[i]),   1),
        "avg_final_ties":   round(float(avg_final_ties[i]), 1),
        "n_sims":           n_sims,
        "is_complete":      False,
        # Weekly impact (Playoff Path): conditionals from this same run,
        # partitioned on the first remaining week's H2H result. Null when
        # the team had no game that week or the partition never occurred.
        "impact_week":      first_week,
        "playoff_if_win":   cond[i]["playoff_if_win"],
        "playoff_if_lose":  cond[i]["playoff_if_lose"],
        "bye_if_win":       cond[i]["bye_if_win"],
        "bye_if_lose":      cond[i]["bye_if_lose"],
        "first_seed_if_win":  cond[i]["first_seed_if_win"],
        "first_seed_if_lose": cond[i]["first_seed_if_lose"],
        "swing":            cond[i]["swing"],
        "root_for":         cond[i]["root_for"],
    } for i, t in enumerate(teams)]


def _standings_from_score_map(
    teams: list[dict],
    matchups_by_week: dict[int, list[tuple[int, int]]],
    score_map: dict[int, dict[int, "np.ndarray"]],
    playoff_teams: int,
    n_sims: int,
    games_per_team: "np.ndarray",
    overlays: Optional[dict[int, dict[int, "np.ndarray"]]] = None,
    median_match: bool = False,
    division_map: Optional[dict] = None,
) -> list[dict]:
    """Resolve the remaining schedule from frozen (optionally overlaid) scores.

    In median leagues (Sleeper ``league_average_match``) every team that
    posts a score in a week also plays the weekly median as a second game.
    """
    n = len(teams)
    idx = {t["roster_id"]: i for i, t in enumerate(teams)}
    # Seed with the standings value (wins + 0.5 per tie already played);
    # seeding raw wins dropped every existing tie for the whole sim.
    wins = np.tile(
        [_initial_standings_value(t) for t in teams], (n_sims, 1),
    ).astype(np.float32)
    pf   = np.tile([t["pf"]   for t in teams], (n_sims, 1)).astype(np.float32)
    ties_gained = np.zeros((n_sims, n), dtype=np.float32)
    # Division record per sim, for the real-standings tiebreak: seeded
    # with each team's on-the-books division record (attached div_record,
    # when the caller supplied one), then every simulated game against a
    # same-division opponent adds to it. div_games never varies per sim:
    # it is the current count plus the remaining division games scheduled.
    div_value = np.tile(
        [_div_record_value(t) for t in teams], (n_sims, 1),
    ).astype(np.float32)
    div_games = np.array(
        [_div_record_games(t) for t in teams], dtype=np.float32,
    )

    # Playoff Path weekly impact: the first remaining week with a game is
    # the "this week" the Path partitions on. Its H2H winners are captured
    # inside the scoring loop below (through _score, so swap overlays are
    # honoured) and threaded into _pack_mc_results. In median leagues the
    # partition is on the head-to-head game only: the league-median game
    # has no single winner to condition on.
    _impact_week: Optional[int] = None
    for _wk in sorted(matchups_by_week.keys()):
        if matchups_by_week[_wk]:
            _impact_week = _wk
            break
    _first_won  = np.zeros((n_sims, n), dtype=bool)  # won its first-week H2H game
    _first_lost = np.zeros((n_sims, n), dtype=bool)  # lost it (a tie sets neither)
    _first_games: list[tuple[int, int]] = []         # (idx_a, idx_b), first week

    def _div_of(rid):
        if not division_map:
            return None
        d = division_map.get(rid)
        if d is None and rid is not None:
            d = division_map.get(str(rid))
        return d or None

    def _score(week: int, rid: int) -> "np.ndarray":
        if overlays:
            ov = overlays.get(rid)
            if ov is not None and week in ov:
                return ov[week]
        return score_map[week][rid]

    for week in sorted(matchups_by_week.keys()):
        for rid_a, rid_b in matchups_by_week[week]:
            ia = idx.get(rid_a)
            ib = idx.get(rid_b)
            if ia is None or ib is None:
                continue
            sa = _score(week, rid_a)
            sb = _score(week, rid_b)
            tie    = np.abs(sa - sb) < _TIE_MARGIN
            a_wins = (sa > sb) & ~tie
            b_wins = (sb > sa) & ~tie
            tie_f = tie.astype(np.float32)
            wins[:, ia] += a_wins.astype(np.float32) + 0.5 * tie_f
            wins[:, ib] += b_wins.astype(np.float32) + 0.5 * tie_f
            ties_gained[:, ia] += tie_f
            ties_gained[:, ib] += tie_f
            if week == _impact_week:
                _first_games.append((ia, ib))
                _first_won[:, ia]  |= a_wins
                _first_lost[:, ia] |= b_wins
                _first_won[:, ib]  |= b_wins
                _first_lost[:, ib] |= a_wins
            pf[:, ia] += sa
            pf[:, ib] += sb
            da, db = _div_of(rid_a), _div_of(rid_b)
            if da is not None and da == db:
                # Same-division game: it also moves both division
                # records. (The median game below never does — it is
                # not a division game.)
                div_value[:, ia] += a_wins.astype(np.float32) + 0.5 * tie_f
                div_value[:, ib] += b_wins.astype(np.float32) + 0.5 * tie_f
                div_games[ia] += 1.0
                div_games[ib] += 1.0

    if median_match:
        # League-median game: vectorised per week across sims. The median is
        # taken over the teams that actually posted a score that week (bye
        # teams sit out, matching the completed-weeks record logic). PF is
        # untouched — the median game adds a result, not extra points.
        for week in sorted(matchups_by_week.keys()):
            cols: list[tuple[int, "np.ndarray"]] = []
            for rid, i in idx.items():
                try:
                    cols.append((i, _score(week, rid)))
                except KeyError:
                    continue
            if len(cols) < 2:
                continue
            med = np.median(np.stack([s for _, s in cols], axis=1), axis=1)
            for i, s in cols:
                diff = s - med
                tie = np.abs(diff) < _TIE_MARGIN
                won = (diff > 0) & ~tie
                tie_f = tie.astype(np.float32)
                wins[:, i] += won.astype(np.float32) + 0.5 * tie_f
                ties_gained[:, i] += tie_f

    div_pct = None
    if division_map:
        # A team with no division games yet reads 0.0, matching
        # utils.standings.division_win_pct.
        div_pct = np.where(
            div_games > 0, div_value / np.maximum(div_games, 1.0), 0.0,
        )
    return _pack_mc_results(
        teams, wins, pf, ties_gained, games_per_team, playoff_teams, n_sims,
        division_map=division_map, div_pct=div_pct,
        first_week=_impact_week, first_games=_first_games,
        first_won=_first_won, first_lost=_first_lost,
    )


def _ensure_freeze(sim_state: dict, n_sims: int) -> dict:
    """Draw one baseline season and cache weekly scores on ``sim_state``.

    Trade-suggestion ranking calls this once, then overlays 1–2 re-scored
    teams per package. The cache is keyed by ``n_sims`` so a 2k suggestion
    freeze is never reused for a 10k standings-page run (or vice versa).
    """
    freeze = sim_state.get("_mc_freeze")
    if freeze is not None and freeze.get("n_sims") == n_sims:
        return freeze
    with _FREEZE_LOCK:
        freeze = sim_state.get("_mc_freeze")
        if freeze is not None and freeze.get("n_sims") == n_sims:
            return freeze
        median = bool(sim_state.get("median_match", False))
        score_map, games, playing = _simulate_week_scores(
            sim_state["teams"],
            sim_state["matchups"],
            sim_state.get("week_profiles") or {},
            n_sims,
            sim_state.get("seed"),
            median_match=median,
        )
        result = _standings_from_score_map(
            sim_state["teams"],
            sim_state["matchups"],
            score_map,
            sim_state["playoff_teams"],
            n_sims,
            games,
            median_match=median,
            division_map=sim_state.get("division_map"),
        )
        freeze = {
            "n_sims": n_sims,
            "score_map": score_map,
            "result": result,
            "games_per_team": games,
            "playing_weeks": playing,
        }
        sim_state["_mc_freeze"] = freeze
        return freeze


def _standings_with_overrides(
    sim_state: dict,
    after_profiles: dict,
    overrides: dict,
    n_sims: int,
) -> list[dict]:
    """Replay standings after re-scoring only the teams in ``overrides``."""
    freeze = _ensure_freeze(sim_state, n_sims)
    if not overrides:
        return freeze["result"]
    teams = sim_state["teams"]
    fb_avg = {t["roster_id"]: float(t.get("avg", 0.0)) for t in teams}
    fb_std = {
        t["roster_id"]: max(float(t.get("std", _MIN_STD)), _MIN_STD) for t in teams
    }
    playing = freeze["playing_weeks"]
    seed = sim_state.get("seed")
    opp_map = _opponents_by_rid_week(sim_state.get("matchups") or {})
    overlays: dict[int, dict[int, np.ndarray]] = {}
    for rid in overrides:
        overlays[rid] = _score_one_team(
            rid,
            playing.get(rid, []),
            after_profiles,
            fb_avg.get(rid, 0.0),
            fb_std.get(rid, _MIN_STD),
            n_sims,
            seed,
            _team_kmax(after_profiles, rid),
            opponents_by_week=opp_map.get(rid),
        )
    return _standings_from_score_map(
        teams,
        sim_state["matchups"],
        freeze["score_map"],
        sim_state["playoff_teams"],
        n_sims,
        freeze["games_per_team"],
        overlays=overlays,
        median_match=bool(sim_state.get("median_match", False)),
        division_map=sim_state.get("division_map"),
    )


def _run_mc(
    teams: list[dict],
    matchups_by_week: dict[int, list[tuple[int, int]]],
    week_profiles: dict[int, dict],
    playoff_teams: int,
    n_sims: int,
    seed: Optional[int],
    median_match: bool = False,
    division_map: Optional[dict] = None,
) -> list[dict]:
    """Monte Carlo over the remaining schedule.

    Each team is scored from its own RNG stream (so a later swap can redo just
    that team). Each week pulls that team's week-specific (mean, std, injury
    params) from week_profiles[week][roster_id], so the sim uses Sleeper's
    projection for that exact week (handling byes and matchup-specific
    strength) and the per-week injury substitution loss. Falls back to a team's
    stored avg/std if a week profile is missing.
    """
    score_map, games, _ = _simulate_week_scores(
        teams, matchups_by_week, week_profiles, n_sims, seed,
        median_match=median_match,
    )
    return _standings_from_score_map(
        teams, matchups_by_week, score_map, playoff_teams, n_sims, games,
        median_match=median_match, division_map=division_map,
    )
