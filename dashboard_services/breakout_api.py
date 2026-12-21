"""
Breakout Detection API Endpoints

Provides REST API endpoints for querying breakout candidates and scores.
Includes detailed breakout type classification (readiness vs opportunity driven).
"""

import copy
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

from flask import Blueprint, jsonify, request

from dashboard_services.db import get_conn
from dashboard_services.subscriptions import premium_required
from data_building.breakout_opportunity_guard import UNAVAILABLE_BREAKOUT_REASON
from data_building.breakout_engine.db_helpers import opportunity_data_ready

logger = logging.getLogger(__name__)


def _espn_headshot_from_meta(meta) -> str:
    """Canonical ESPN headshot URL for a players_index entry, or "".

    Stored espnHeadshot wins; otherwise build the full URL from the
    entry's espnID (most index entries carry an espnID but no stored
    URL string), the same derivation the rest of the site uses."""
    meta = meta or {}
    url = str(meta.get("espnHeadshot") or "").strip()
    if url:
        return url
    espn_id = str(meta.get("espnID") or meta.get("espn_id") or "").strip()
    if espn_id:
        return f"https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"
    return ""


# Board ranking blend. The fitted model can't weight opportunity for WRs (too few
# labeled breakouts in existence -- the coef clamps to 0), so opportunity-rich WRs
# rank low despite obvious situations (a vacated WR1 role). Rank instead by a blend
# of the opportunity-weighted aggregate breakout_score and the model's hit
# probability, so opportunity counts while the model's readiness signal still
# matters. Weight = share on the aggregate score (0..1); tune via env without a deploy.
BREAKOUT_RANK_BLEND_WEIGHT = min(1.0, max(0.0, float(
    os.environ.get("BREAKOUT_RANK_BLEND_WEIGHT", "0.5"))))

# Round 3 (2026-12-15): the board blend gains a third term, the model's OWN
# projected growth. The hit definition is a growth event (>=1.15x prior PPG),
# yet the ranking ignored the projection the same stack publishes: movers the
# component model priced low (low opportunity/trajectory legs) but the
# projection saw stepping up were buried under hit-probability favorites.
# Decomposition of the 2023-2026 rebuilds: projected PPG delta is the
# strongest conditional separator of hits among board-eligible candidates
# (fitted weight +0.65 z, ahead of every component leg), and a 0.20 growth
# term lifts the weak-season boards into the 6-8/15 band (2024: 3 -> 6)
# without moving the strong ones. The projected delta is shrunk by
# BREAKOUT_RANK_GROWTH_DAMPING before scoring: the largest projected jumps
# are systematically the most over-projected (winner's curse), so the rank
# signal uses the regressed delta, not the raw one. Growth score =
# (0.85 * (proj_ppg - prior_ppg) + 1) / 6 clamped 0..1. Mirrored in
# season_grading._board_blend. Evidence: breakout-audit-2026/
# scoring-round3-diagnosis.md.
BREAKOUT_RANK_GROWTH_WEIGHT = min(1.0, max(0.0, float(
    os.environ.get("BREAKOUT_RANK_GROWTH_WEIGHT", "0.2"))))
BREAKOUT_RANK_GROWTH_DAMPING = 0.85


def _projected_growth_score(candidate: dict):
    """0..1 normalized projected PPG growth for the board blend, or None
    when the projection fields are unavailable (fail-soft: the blend then
    falls back to the score/hit-probability two-term form)."""
    s1 = candidate.get("season1_ppr")
    prev = candidate.get("prev_ppr_ppg")
    if s1 is None or prev is None:
        return None
    try:
        proj_ppg = float(s1) / 17.0
        prev_ppg = float(prev)
    except (TypeError, ValueError):
        return None
    delta = BREAKOUT_RANK_GROWTH_DAMPING * (proj_ppg - prev_ppg)
    return max(0.0, min(1.0, (delta + 1.0) / 6.0))


def _breakout_blend(candidate: dict) -> float:
    """0..1 ranking value: BREAKOUT_RANK_BLEND_WEIGHT on the aggregate breakout
    score (0-100, opportunity-weighted), BREAKOUT_RANK_GROWTH_WEIGHT on the
    normalized projected growth, and the remainder on the model hit
    probability. Without projection fields, the growth term drops out and
    the remainder reverts to the full hit-probability weight."""
    score = float(candidate.get("breakout_opportunity_score") or 0) / 100.0
    prob = float(candidate.get("hit_probability") or 0)
    w = BREAKOUT_RANK_BLEND_WEIGHT
    growth = _projected_growth_score(candidate)
    if growth is None:
        return round(w * score + (1.0 - w) * prob, 4)
    gw = BREAKOUT_RANK_GROWTH_WEIGHT
    return round(w * score + (1.0 - w - gw) * prob + gw * growth, 4)


# =============================================================================
# BOARD ELIGIBILITY GATES (follow-up Item 1b, 2026-12-14)
# =============================================================================
# The blend alone surfaces weak calls: hit probability can carry a player
# whose aggregate score is in the 20s-30s onto the board, and the stack can
# surface a player it projects to DECLINE as a "breakout". These gates are
# eligibility rules for the preseason board (mirrored in
# season_grading.select_surfaced_preseason_calls so the board and the
# track record never disagree):
#
#   1. Aggregate score floor (PR6 scale): a breakout call needs a real
#      aggregate case, not hit% alone. 38 = the re-derived storage floor.
#   2. Projection floor: the projected PPG must clear 7.0, the hit
#      definition's own floor - a projection below it can never grade as
#      a hit, so surfacing it is incoherent.
#   3. Decline surcharge: a player the stack projects BELOW his prior PPG
#      (the PR5 projected_decline definition) may still surface - real
#      2026 grading proved a hard decline exclusion would have removed
#      the board's only two strict hits (Parker Washington, Kenneth
#      Walker III, both projected flat/down, both broke out) - but only
#      with a strong aggregate case (score >= 45). A weak-score decline
#      (Gadsden, score 29, projected down, collapsed in 2026) is out.
#
# Fail-soft: when a row carries no projection (season1_ppr / prev_ppr_ppg
# missing), gates 2-3 cannot be evaluated and the row is judged on the
# score floor alone, matching the board's other fail-soft predicates.
BOARD_GATE_MIN_SCORE = 38.0
BOARD_GATE_MIN_PROJ_PPG = 7.0
BOARD_GATE_DECLINE_MIN_SCORE = 45.0


def board_eligible(candidate: dict) -> bool:
    """Whether a preseason candidate may surface on the board (see above)."""
    try:
        score = float(candidate.get("breakout_opportunity_score") or 0)
    except (TypeError, ValueError):
        return False
    if score < BOARD_GATE_MIN_SCORE:
        return False
    s1 = candidate.get("season1_ppr")
    prev = candidate.get("prev_ppr_ppg")
    if s1 is None or prev is None:
        return True
    try:
        proj_ppg = float(s1) / 17.0
        prev_ppg = float(prev)
    except (TypeError, ValueError):
        return True
    if proj_ppg < BOARD_GATE_MIN_PROJ_PPG:
        return False
    if prev_ppg > 5.0 and proj_ppg < prev_ppg and score < BOARD_GATE_DECLINE_MIN_SCORE:
        return False
    return True

# Create Blueprint for breakout routes
breakout_bp = Blueprint('breakout', __name__, url_prefix='/api/breakout')

# The Breakout Engine board is a product surface, not every player for whom the
# engine has produced a score.  Keep its selection defaults here so every
# consumer (the page, modal eligibility, badges, etc.) asks the same question.
BREAKOUT_BOARD_MIN_SCORE = 0.0
BREAKOUT_BOARD_LIMIT = 15

# Surfaced board floor: every player at or above this score is surfaced as a
# breakout candidate. No cap; the board shows all qualifiers. Once surfaced,
# a player sits out a 6-week re-surfacing cooldown (weekly-v7; was 3) and
# can return inside it only with materially new evidence - a score jump of
# 5+ or a starter-tier week posted since the last call (see
# _recently_surfaced_player_ids and _resurfacing_unblocked_ids). The
# canonical surfaced definition in weekly_grading applies the same rules,
# so the board and the track record can never disagree.
BREAKOUT_SURFACED_MIN_SCORE = 30.0
BREAKOUT_GRADING_WINDOW_WEEKS = 6


# =============================================================================
# BREAKOUT TYPE CLASSIFICATION
# =============================================================================

# Absolute tier anchors used when a cohort is too small for percentiles.
# Re-derived on the PR6 aggregate scale (follow-up Item 1, 2026-12-14) by
# count-matching historical rebuilds: old anchors 55/45/35 admitted
# 34-37 / 43-44 / 42-59 rows per season; new anchors 36/33/25 admit
# 40 / 45-44-24-22 / 41-63 - the same cohort sizes on the compressed scale.
_ABS_TIERS = {"elite": 36.0, "strong": 33.0, "moderate": 25.0}


def compute_tier_thresholds(scores: List[float]) -> Optional[Dict[str, float]]:
    """Cohort-relative tier cutoffs for breakout classification.

    Fixed absolute cutoffs (36/33/25 on the PR6 scale) drift year to year as the underlying score
    distribution shifts, so a strong season crowns too many "elite" breakouts and
    a weak one too few. This blends each anchor 50/50 with a cohort percentile so
    the tiers stay calibrated to the field while staying tethered to the absolute
    meaning (a weak cohort can't manufacture an "elite" out of a mediocre score).

    Returns None when the cohort is too small to trust percentiles (caller then
    falls back to the absolute anchors).
    """
    vals = sorted(float(s) for s in scores if s is not None)
    n = len(vals)
    if n < 8:
        return None

    def pct(p: float) -> float:
        if n == 1:
            return vals[0]
        idx = (p / 100.0) * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return vals[lo] * (1 - frac) + vals[hi] * frac

    elite = 0.5 * _ABS_TIERS["elite"] + 0.5 * pct(80)
    strong = 0.5 * _ABS_TIERS["strong"] + 0.5 * pct(55)
    moderate = 0.5 * _ABS_TIERS["moderate"] + 0.5 * pct(30)
    # Preserve strict ordering with a small gap so no two tiers collapse.
    strong = min(strong, elite - 2)
    moderate = min(moderate, strong - 2)
    return {"elite": round(elite, 1), "strong": round(strong, 1), "moderate": round(moderate, 1)}


def classify_breakout_type(
    opportunity_score: float,
    readiness_score: float,
    overall_score: float,
    tier_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, str]:
    """
    Classify a breakout candidate by primary driver and profile.

    tier_thresholds: optional {'elite','strong','moderate'} cutoffs (see
    compute_tier_thresholds) to tier a candidate relative to its cohort. When
    omitted, the fixed absolute anchors are used.

    Returns:
        {
            'primary_driver': 'opportunity' | 'readiness' | 'balanced',
            'profile': 'elite_opportunity' | 'elite_readiness' | 'balanced_elite' | 'moderate',
            'profile_label': human-readable label,
            'emoji': visual indicator
        }
    """
    tiers = tier_thresholds or _ABS_TIERS
    # Normalize to 0-100 scale for comparison
    opp_pct = (opportunity_score / 100) * overall_score if overall_score > 0 else 0
    ready_pct = (readiness_score / 100) * overall_score if overall_score > 0 else 0

    # Determine primary driver
    if opp_pct > ready_pct * 1.3:
        primary_driver = 'opportunity'
    elif ready_pct > opp_pct * 1.3:
        primary_driver = 'readiness'
    else:
        primary_driver = 'balanced'

    # Determine profile
    if overall_score >= tiers["elite"]:
        if primary_driver == 'opportunity':
            profile = 'elite_opportunity'
            profile_label = 'Elite Opportunity Breakout'
            icon_class = 'fa-rocket'
        elif primary_driver == 'readiness':
            profile = 'elite_readiness'
            profile_label = 'Elite Talent Breakout'
            icon_class = 'fa-star'
        else:
            profile = 'balanced_elite'
            profile_label = 'Elite Balanced Breakout'
            icon_class = 'fa-gem'
    elif overall_score >= tiers["strong"]:
        if primary_driver == 'opportunity':
            profile = 'strong_opportunity'
            profile_label = 'Strong Opportunity Situation'
            icon_class = 'fa-arrow-trend-up'
        elif primary_driver == 'readiness':
            profile = 'strong_readiness'
            profile_label = 'High-Talent Prospect'
            icon_class = 'fa-bolt'
        else:
            profile = 'balanced_strong'
            profile_label = 'Strong Balanced Profile'
            icon_class = 'fa-bullseye'
    elif overall_score >= tiers["moderate"]:
        profile = 'moderate'
        profile_label = 'Moderate Breakout Potential'
        icon_class = 'fa-chart-bar'
    else:
        profile = 'longshot'
        profile_label = 'Longshot Candidate'
        icon_class = 'fa-dice'

    return {
        'primary_driver': primary_driver,
        'profile': profile,
        'profile_label': profile_label,
        'icon_class': icon_class,
    }


def enrich_candidate_with_type(candidate: dict, tier_thresholds: Optional[Dict[str, float]] = None) -> dict:
    """Add breakout type classification to candidate dict. Pass tier_thresholds
    (from compute_tier_thresholds over the cohort) for cohort-relative tiering."""
    classification = classify_breakout_type(
        float(candidate.get('opportunity_opened_score') or 0),
        float(candidate.get('player_readiness_score') or 0),
        float(candidate.get('breakout_opportunity_score') or 0),
        tier_thresholds=tier_thresholds,
    )

    return {
        **candidate,
        'breakout_type': classification
    }


def engine_breakout_excluded(position, age, readiness_usage_baseline) -> bool:
    """The Breakout Engine's own 'this is not a breakout' rule, factored out so
    any other surface (e.g. the waiver 'Breakout' signal) can gate on exactly the
    same condition and never tag a player the engine itself would drop.

    Currently: an established veteran QB (26+ already carrying a real usage
    baseline) is not a breakout candidate. Keep this in lockstep with the filter
    in get_breakout_candidates()."""
    try:
        return (position == 'QB'
                and float(age or 0) >= 26
                and float(readiness_usage_baseline or 0) >= 20)
    except (TypeError, ValueError):
        return False


def _generate_key_reasons_from_details(row: dict) -> str:
    """Derive key_reasons from stored component_details when the DB column is empty."""
    cd = row.get('component_details') or {}
    position = row.get('position', '')
    team = row.get('team', '')

    opp_score  = float(row.get('opportunity_opened_score')  or 0)
    comp_score = float(row.get('competition_removed_score') or 0)
    traj_score = float(row.get('role_trajectory_score')     or 0)
    read_score = float(row.get('player_readiness_score')    or 0)

    opp_d  = cd.get('opportunity_opened')  or {}
    cr_d   = cd.get('competition_removed') or {}
    traj_d = cd.get('role_trajectory')     or {}
    read_d = cd.get('player_readiness')    or {}
    proj_d = cd.get('projections')         or {}

    age      = float(read_d.get('age') or row.get('age') or 24)
    yrs_exp  = int(read_d.get('years_exp') or max(0, round(age - 22)))
    prev_ppg = float(proj_d.get('prev_ppr_ppg') or 0)
    prev_snap = float(traj_d.get('prev_snap_share') or 0)

    reasons = []

    if opp_score >= 25:
        vac_tgt  = float(opp_d.get('vacated_targets', 0))
        vac_car  = float(opp_d.get('vacated_carries', 0))
        departed = opp_d.get('departed_players') or []
        # Sort by most impactful: targets for WR/TE, carries for RB
        if position in ('WR', 'TE'):
            departed_sorted = sorted(departed, key=lambda d: float(d.get('targets') or 0), reverse=True)
        else:
            departed_sorted = sorted(departed, key=lambda d: float(d.get('carries') or 0), reverse=True)
        named_deps = [d for d in departed_sorted[:2] if d.get('name')]
        dep_names = ', '.join(d.get('name', '') for d in named_deps)
        extra_deps = len([d for d in departed_sorted[2:] if d.get('name')])
        if extra_deps > 0:
            dep_names = dep_names + f' +{extra_deps} more'
        if position in ('WR', 'TE') and vac_tgt >= 30:
            suffix = f' ({dep_names} departed)' if dep_names else f' at {team}'
            reasons.append(f'{int(vac_tgt)} targets vacated{suffix}')
        elif position == 'RB' and vac_car >= 30:
            suffix = f' ({dep_names} departed)' if dep_names else f' at {team}'
            reasons.append(f'{int(vac_car)} carries vacated{suffix}')
        elif float(opp_d.get('vacated_snap_share') or 0) >= 0.15:
            reasons.append(f'{int(float(opp_d.get("vacated_snap_share", 0)) * 100)}% snap share opened at {team}')
        elif opp_score >= 50:
            reasons.append(f'Significant opportunity opened at {team}')

    if comp_score >= 25:
        key_deps = cr_d.get('key_departures') or []
        if key_deps:
            name = key_deps[0].get('name', '')
            reasons.append(f'{name} departure reduces competition' if name else 'Key competition reduced')

    if traj_score >= 55:
        if yrs_exp <= 2 and prev_snap >= 0.45:
            reasons.append(
                f'Year {yrs_exp + 1} player ascending in established starter role ({int(prev_snap * 100)}% snaps)'
            )
        elif prev_snap >= 0.70 and traj_score >= 65:
            reasons.append(f'High-volume starter ({int(prev_snap * 100)}% snaps) with strong upward trajectory')
        elif traj_score >= 70:
            reasons.append('Strong upward role trajectory')

    if read_score >= 75 and yrs_exp <= 3:
        dr = read_d.get('draft_round')
        if dr and int(dr) <= 2 and not any('Year' in r for r in reasons):
            reasons.append(f'Round {int(dr)} draft capital - high-ceiling profile')

    snap_already_mentioned = any('snap' in r.lower() or 'starter' in r.lower() for r in reasons)
    if len(reasons) < 2 and not snap_already_mentioned and prev_snap >= 0.55 and prev_ppg >= 8:
        reasons.append(f'Proven starter ({int(prev_snap * 100)}% snaps, {prev_ppg:.1f} PPG last season)')

    # QB situation signal for WR/TE (improvement #2)
    if position in ('WR', 'TE') and len(reasons) < 4:
        qb_note = _get_qb_situation_note(team, row.get('season'))
        if qb_note:
            reasons.append(qb_note)

    return '\n'.join(reasons[:4])


def _get_qb_situation_note(team: str, season) -> str:
    """Return a QB-situation key reason for WR/TE if there's a meaningful QB change."""
    if not team or not season:
        return ''
    try:
        from dashboard_services.db import get_conn
        from utils.utils import load_teams_index
        with get_conn() as conn:
            with conn.cursor() as cur:
                # Find new QB arrivals at this team for this season
                cur.execute("""
                    SELECT rc.player_name, rc.old_team,
                           rc.last_season_pass_attempts,
                           pi.position
                    FROM roster_changes rc
                    LEFT JOIN players_index pi ON pi.player_id = rc.player_id::text
                    WHERE rc.new_team = %s
                      AND rc.season = %s
                      AND rc.change_type IN ('free_agent','trade','draft')
                      AND (pi.position = 'QB'
                           OR rc.player_name ILIKE ANY(ARRAY[
                               SELECT player_name FROM roster_changes rc2
                               WHERE rc2.new_team = %s AND rc2.season = %s
                                 AND rc2.last_season_pass_attempts > 100
                           ]))
                    ORDER BY rc.last_season_pass_attempts DESC NULLS LAST
                    LIMIT 1
                """, [team, season, team, season])
                row = cur.fetchone()

        if not row:
            return ''

        name = row.get('player_name') or ''
        old_team = row.get('old_team') or ''
        prior_att = int(row.get('last_season_pass_attempts') or 0)

        if prior_att < 100:
            return ''

        # Compare volume: new QB's prior team vs this team
        teams = load_teams_index() or {}
        new_qb_team_stats = teams.get(old_team, {})
        this_team_stats   = teams.get(team, {})
        new_pass_att = float(new_qb_team_stats.get('pass_att_pg') or 33.5)
        old_pass_att = float(this_team_stats.get('pass_att_pg') or 33.5)

        if new_pass_att >= old_pass_att + 3.0:
            return f'{name} arrival upgrades passing volume ({new_pass_att:.0f} att/g vs {old_pass_att:.0f})'
        elif new_pass_att <= old_pass_att - 3.0:
            return f'{name} arrival may reduce passing volume ({new_pass_att:.0f} att/g prior team)'
        return ''
    except Exception:
        return ''


# ── Historical comp database ──────────────────────────────────────────────────
# Built lazily from breakout_opportunity_scores + usage_rows JSON files.
# Structure: (position, opp_tier, ppg_tier) → [comp dicts sorted by next_ppg desc]
# Up to 7 comps per bucket; rebuilt every 6 hours.

import json as _json
import time as _time
from pathlib import Path as _Path

_COMP_DB_CACHE:     dict  = {}
_COMP_DB_CACHED_AT: float = 0.0
_COMP_DB_TTL:       float = 3600 * 6

# Opportunity tier thresholds (opportunity_opened_score)
_OPP_HIGH = 60
_OPP_MED  = 30

# Prior-PPG tiers by position (previous-season PPG)
_PPG_TIERS: dict[str, list] = {
    "WR": [(0, 6.0, "low"), (6.0, 11.0, "mid"), (11.0, 999, "high")],
    "RB": [(0, 7.0, "low"), (7.0, 13.0, "mid"), (13.0, 999, "high")],
    "TE": [(0, 5.0, "low"), (5.0, 10.0, "mid"), (10.0, 999, "high")],
    "QB": [(0, 18.0, "low"), (18.0, 25.0, "mid"), (25.0, 999, "high")],
}


def _opp_tier(opp_score: float) -> str:
    if opp_score >= _OPP_HIGH:
        return "high"
    if opp_score >= _OPP_MED:
        return "medium"
    return "low"


def _ppg_tier(pos: str, ppg: float) -> str:
    for lo, hi, tier in _PPG_TIERS.get(pos, _PPG_TIERS["WR"]):
        if lo <= ppg < hi:
            return tier
    return "high"


def _load_usage_ppg(season: int, min_games: int = 8) -> dict[str, float]:
    """Return {player_id: ppr_ppg} from usage_rows_{season}.json, min_games filter."""
    try:
        path = _Path("cache/player_history") / f"usage_rows_{season}.json"
        if not path.exists():
            return {}
        rows = _json.loads(path.read_text())
        out: dict[str, float] = {}
        for r in rows:
            pid  = str(r.get("id") or "")
            u    = r.get("usage") or {}
            ppg  = u.get("ppr_ppg")
            games = int(u.get("games") or 0)
            if pid and ppg and games >= min_games:
                out[pid] = float(ppg)
        return out
    except Exception:
        return {}


def _build_comp_database() -> dict:
    """
    Build comp database from historical breakout predictions + actual next-season PPG.

    For each player in breakout_opportunity_scores (seasons 2023-2025), look up
    their actual PPG in usage_rows_{season}.json.  Bucket by
    (position, opp_tier, ppg_tier), sort by next_ppg desc, keep top 7.
    """
    try:
        from dashboard_services.db import get_conn

        with get_conn() as conn:
            # Find the current prediction season (highest season in DB)
            cur_row = conn.execute(
                "SELECT MAX(season) AS cur FROM breakout_opportunity_scores"
            ).fetchone()
            current_season = int(cur_row["cur"] or 2026)

            # Historical range: all completed seasons before the current cycle
            hist_max = current_season - 1

            # Grab player_ids that are active candidates this cycle - exclude
            # them from the comp pool so active candidates don't appear as comps
            active_ids: set[str] = {
                str(r["player_id"])
                for r in conn.execute(
                    "SELECT DISTINCT player_id FROM breakout_opportunity_scores "
                    "WHERE season = %s",
                    (current_season,),
                ).fetchall()
            }

            rows = conn.execute(
                """
                SELECT DISTINCT ON (player_id, season)
                    player_id,
                    player_name,
                    position,
                    team,
                    season,
                    opportunity_opened_score,
                    breakout_opportunity_score,
                    (component_details->'projections'->>'prev_ppr_ppg')::numeric AS prior_ppg
                FROM breakout_opportunity_scores
                WHERE season BETWEEN 2023 AND %(hist_max)s
                  AND breakout_opportunity_score >= 33
                  AND position IN ('WR', 'RB', 'TE', 'QB')
                ORDER BY player_id, season, as_of_date DESC, calculated_at DESC
                """,
                {"hist_max": hist_max},
            ).fetchall()

        # Load actual PPG for each historical prediction season
        hist_seasons = list(range(2023, hist_max + 1))
        usage: dict[int, dict[str, float]] = {
            s: _load_usage_ppg(s) for s in hist_seasons
        }

        db: dict = {}
        for row in rows:
            pid      = str(row["player_id"] or "")
            name     = (row["player_name"] or "").strip()
            pos      = (row["position"] or "WR").upper()
            season   = int(row["season"])
            opp_s    = float(row["opportunity_opened_score"] or 0)
            prior    = float(row["prior_ppg"] or 0)

            if not name or prior <= 0:
                continue
            # Skip players who are active candidates in the current cycle
            if pid in active_ids:
                continue
            next_ppg = usage.get(season, {}).get(pid)
            if not next_ppg or next_ppg <= 0:
                continue

            # Require a meaningful improvement - flat/declining seasons
            # add noise and confuse the comparison
            if next_ppg < prior * 1.10 or next_ppg < prior + 1.0:
                continue

            # Require a meaningful absolute PPG floor - weak producers (e.g. a RB
            # at 9.8 PPG) are not useful comps even if they technically "improved"
            _MIN_COMP_PPG = {"WR": 10.0, "RB": 10.0, "TE": 8.0, "QB": 20.0}
            if next_ppg < _MIN_COMP_PPG.get(pos, 10.0):
                continue

            key = (_ppg_tier(pos, prior), _opp_tier(opp_s), pos)
            db.setdefault(key, []).append({
                "name":       name,
                "player_id":  pid,
                "season":     season,       # prediction season = breakout year
                "prior_year": season - 1,   # stats year
                "prior_ppg":  round(prior, 1),
                "next_ppg":   round(next_ppg, 1),
                "team":       row["team"] or "",
                "opp_score": round(opp_s, 0),
            })

        # Sort each bucket by next_ppg desc, cap at 7
        for key in db:
            db[key].sort(key=lambda c: c["next_ppg"], reverse=True)
            db[key] = db[key][:7]

        logger.info(
            "breakout_api: comp database built - %d buckets, %d total comps",
            len(db), sum(len(v) for v in db.values()),
        )
        return db

    except Exception:
        logger.warning("breakout_api: comp database build failed", exc_info=True)
        return {}


def _get_comp_database() -> dict:
    """Return cached comp database, rebuilding when stale."""
    global _COMP_DB_CACHE, _COMP_DB_CACHED_AT
    if not _COMP_DB_CACHE or (_time.time() - _COMP_DB_CACHED_AT) > _COMP_DB_TTL:
        _COMP_DB_CACHE     = _build_comp_database()
        _COMP_DB_CACHED_AT = _time.time()
    return _COMP_DB_CACHE


def _abbrev_name(full: str) -> str:
    parts = full.split()
    if len(parts) < 2:
        return full
    # Handle suffixes (Jr., III, etc.)
    suffix_re = {"jr", "sr", "ii", "iii", "iv", "v"}
    if parts[-1].rstrip(".").lower() in suffix_re:
        return f"{parts[0][0]}. {' '.join(parts[1:])}"
    return f"{parts[0][0]}. {parts[-1]}"


def _get_peer_comparison(
    position: str,
    opp_score: float,
    prior_ppg: float = 0.0,
    player_id: Optional[str] = None,
) -> Optional[str]:
    """
    Return a combined peer comparison using named historical comps + cohort stat.

    Matches on position + opportunity tier + prior-PPG tier.  Shows up to 3 named
    comps (highest actual next-season PPG) and a cohort average from all bucket
    members.  Falls back to the adjacent prior-PPG tier when the exact bucket is
    thin.  Excludes the current player so they never appear as their own comp.
    """
    pos = (position or "WR").upper()
    db  = _get_comp_database()

    ot = _opp_tier(opp_score)
    pt = _ppg_tier(pos, prior_ppg)
    key = (pt, ot, pos)
    comps = db.get(key, [])

    # Exclude the current player from their own comp list
    if player_id:
        comps = [c for c in comps if c.get("player_id") != str(player_id)]

    # Fall back to adjacent prior-PPG tier if bucket is empty
    if not comps:
        for fallback in ["mid", "low", "high"]:
            if fallback != pt:
                candidates = db.get((fallback, ot, pos), [])
                if player_id:
                    candidates = [c for c in candidates if c.get("player_id") != str(player_id)]
                if candidates:
                    comps = candidates
                    break

    # Further fall back to any opp tier if still empty
    if not comps:
        for fallback_ot in ["high", "medium", "low"]:
            if fallback_ot != ot:
                candidates = db.get((pt, fallback_ot, pos), [])
                if player_id:
                    candidates = [c for c in candidates if c.get("player_id") != str(player_id)]
                if candidates:
                    comps = candidates
                    break

    if not comps:
        return None

    n        = len(comps)
    avg_next = round(sum(c["next_ppg"] for c in comps) / n, 1)
    displayed = comps[:min(3, n)]

    comp_strs = [
        f"{_abbrev_name(c['name'])} "
        f"('{str(c['prior_year'])[-2:]}→'{str(c['season'])[-2:]}: "
        f"{c['prior_ppg']:.1f}→{c['next_ppg']:.1f} PPG)"
        for c in displayed
    ]

    opp_label = {
        "high":   "high-opportunity",
        "medium": "moderate-opportunity",
        "low":    "similar",
    }.get(ot, "similar")
    pos_label = {"WR": "WRs", "RB": "RBs", "TE": "TEs", "QB": "QBs"}.get(pos, f"{pos}s")

    if len(comp_strs) > 1:
        names_part = ", ".join(comp_strs[:-1]) + f" and {comp_strs[-1]}"
    else:
        names_part = comp_strs[0]

    return (
        f"Like {names_part} - "
        f"{pos_label} in {opp_label} situations averaged {avg_next:.1f} PPG"
    )


def _unavailable_breakout_payload(season: Optional[int]) -> Dict:
    """Honest empty payload when opportunity inputs are missing."""
    return {
        "season": season,
        "candidates": [],
        "count": 0,
        "as_of_date": None,
        "data_available": False,
        "data_status": "unavailable",
        "reason": UNAVAILABLE_BREAKOUT_REASON,
    }


# =============================================================================
# WEEKLY (IN-SEASON) BREAKOUT SERVING
# =============================================================================
# During the season the board is served from the weekly usage engine
# (weekly_breakout / weekly_store), not the offseason opportunity table. The
# Weekly payloads intentionally use their own contract. They do not manufacture
# offseason projections/components; every consumer must branch on mode/weekly.

# Signal labels/units for the usage_comparison payload. Derived from the
# engine's canonical _SIGNAL_LABELS so the board can never drift from the
# deterministic reason strings again — previously keys added to the engine
# (high_value_opportunities_pg, routes_pg, route_participation,
# dropback_share) fell back to raw keys, rendering e.g.
# "Initial role: 3.0 high_value_opportunities_pg".
from data_building.breakout_engine.weekly_breakout import _SIGNAL_LABELS as _ENGINE_SIGNAL_LABELS

_WEEKLY_SIGNAL_LABELS = {
    key: label for key, (label, _unit) in _ENGINE_SIGNAL_LABELS.items()
}
_WEEKLY_SIGNAL_UNITS = {
    key: unit for key, (_label, unit) in _ENGINE_SIGNAL_LABELS.items()
}
from data_building.breakout_engine.weekly_breakout import (
    TIER_LABELS as _WEEKLY_TIER_LABELS,
)

_WEEKLY_CLASS_LABELS = {
    "emerging_breakout": "Emerging Breakout",
    "provisional_emerging": "Provisional Emerging",
    "temporary_opportunity": "Temporary Opportunity",
    "early_watch": "Early Watch",
    "watchlist": "Watchlist",
}


def _weekly_breakout_available(season: int) -> bool:
    """True when a weekly snapshot exists for the season (in-season serving)."""
    try:
        from data_building.breakout_engine.weekly_store import latest_scored_week
        return latest_scored_week(season) is not None
    except Exception:
        logger.debug("weekly breakout availability check failed", exc_info=True)
        return False


def _weekly_history_exists(season: int) -> bool:
    try:
        from data_building.breakout_engine.weekly_store import has_any_weekly_snapshot
        return has_any_weekly_snapshot(season)
    except Exception:
        logger.debug("weekly breakout history check failed", exc_info=True)
        return False


# Sentinel returned by _parse_breakout_week for an unrecognized week value.
_BREAKOUT_WEEK_INVALID = object()


def _parse_breakout_week(week: Optional[object]):
    """Normalize the week selector's value.

    Returns "preseason", an int week, None when no week was requested, or
    _BREAKOUT_WEEK_INVALID for an unrecognized value (callers must report
    data_available=False rather than silently serving a different week).
    """
    if week is None:
        return None
    raw = str(week).strip().lower()
    if not raw or raw == "latest":
        return None
    if raw in ("preseason", "pre", "0"):
        return "preseason"
    try:
        week_int = int(raw)
    except (TypeError, ValueError):
        return _BREAKOUT_WEEK_INVALID
    return week_int if week_int > 0 else _BREAKOUT_WEEK_INVALID


def _weekly_usage_comparison(evidence: Dict) -> List[Dict]:
    """Compact baseline->recent usage rows for the UI, only for signals that had
    data. Preserves None (unknown) rather than showing a fake 0."""
    signals = (evidence or {}).get("signals") or {}
    out = []
    for key, sig in signals.items():
        if not sig or not sig.get("available"):
            continue
        out.append({
            "key": key,
            "label": _WEEKLY_SIGNAL_LABELS.get(key, key),
            "unit": _WEEKLY_SIGNAL_UNITS.get(key, ""),
            "baseline": sig.get("baseline"),
            "recent": sig.get("recent"),
            "delta": sig.get("delta"),
            "points": sig.get("points"),
        })
    out.sort(key=lambda s: (s.get("points") or 0), reverse=True)
    return out


def _weekly_row_to_candidate(row: Dict) -> Dict:
    """Transform a weekly_breakout_scores row into a UI candidate dict."""
    evidence = row.get("evidence") or {}
    if isinstance(evidence, str):
        try:
            import json as _json
            evidence = _json.loads(evidence)
        except Exception:
            evidence = {}
    score = float(row.get("breakout_score") or 0)
    conf = float(row.get("confidence") or 0)
    classification = row.get("classification") or "watchlist"
    raw_reasons = row.get("reasons") or evidence.get("reasons") or []
    reasons_text = ("\n".join(raw_reasons) if isinstance(raw_reasons, list)
                    else str(raw_reasons))
    raw_risks = row.get("risks") or evidence.get("risks") or []
    risks_list = raw_risks if isinstance(raw_risks, list) else str(raw_risks).split("\n")
    risks_list = [r for r in risks_list if r]
    subscores = evidence.get("subscores") or {}
    diagnostics = evidence.get("signal_diagnostics") or {}
    opportunity = evidence.get("opportunity") or {}
    lifecycle = evidence.get("lifecycle") or {}
    return {
        "player_id": str(row.get("player_id") or ""),
        "player_name": row.get("player_name"),
        "team": row.get("team"),
        "position": row.get("position"),
        "key_reasons": reasons_text,
        # Existing generic breakout consumers use these score aliases. They map
        # to real weekly values (not fabricated offseason components/projections).
        "breakout_opportunity_score": round(score, 1),
        "confidence_score": round(conf, 1),
        "breakout_blend": round(score / 100.0, 4),
        "breakout_type": {
            "type": classification,
            "label": _WEEKLY_CLASS_LABELS.get(classification, classification.title()),
        },
        # weekly-specific
        "weekly": True,
        "mode": "weekly",
        "scoring_version": row.get("scoring_version") or evidence.get("scoring_version"),
        "classification": classification,
        "classification_label": _WEEKLY_CLASS_LABELS.get(classification, classification.title()),
        "breakout_score": round(score, 1),
        "final_breakout_score": round(score, 1),
        "ranking_score": subscores.get("ranking_score", evidence.get("ranking_score")),
        "confidence": round(conf, 1),
        "provisional": bool(row.get("provisional")),
        "baseline_source": row.get("baseline_source"),
        "score_basis": evidence.get("score_basis"),
        "previous_breakout_status": evidence.get("previous_breakout_status"),
        "established_role_penalty": evidence.get("established_role_penalty"),
        "established_player": bool(evidence.get("established_player")),
        "established_role_score": evidence.get("established_role_score"),
        "role_novelty_score": evidence.get("role_novelty_score"),
        "role_novelty_reason": evidence.get("role_novelty_reason"),
        "early_watch": bool(evidence.get("early_watch")),
        "call_path": evidence.get("call_path"),
        "recap_risk_score": evidence.get("recap_risk_score"),
        "recap_risk_flags": evidence.get("recap_risk_flags") or [],
        "starter_tier_before_call": bool(evidence.get("starter_tier_before_call")),
        # Two-tier board (weekly-v7, Option A): stored at run time from
        # the decoupled rule; None on pre-v7 rows, which the board
        # renders in the Breaking Out section.
        "tier": evidence.get("tier"),
        "tier_label": _WEEKLY_TIER_LABELS.get(evidence.get("tier") or ""),
        "main_board_eligible": bool(evidence.get("main_board_eligible")),
        "main_board_rejection_reasons": evidence.get("main_board_rejection_reasons") or [],
        "baseline_method": evidence.get("baseline_method"),
        "baseline_games_used": evidence.get("baseline_games_used"),
        "partial_games_excluded": evidence.get("partial_games_excluded"),
        "baseline_quality": evidence.get("baseline_quality"),
        "role_change_score": subscores.get("role_change_score", evidence.get("role_change_score")),
        "current_role_score": subscores.get("current_role_score", evidence.get("current_role_score")),
        "sustainability_score": subscores.get("sustainability_score", evidence.get("sustainability_score")),
        "breakout_novelty_score": subscores.get("breakout_novelty_score", evidence.get("breakout_novelty_score")),
        "expectation_delta_score": subscores.get("expectation_delta_score", evidence.get("expectation_delta_score")),
        "supporting_signal_count": diagnostics.get("supporting_signal_count", evidence.get("supporting_signal_count")),
        "supporting_signals": diagnostics.get("supporting_signals", evidence.get("supporting_signals")) or [],
        "conflicting_signals": diagnostics.get("conflicting_signals", evidence.get("conflicting_signals")) or [],
        "signal_agreement_score": diagnostics.get("signal_agreement_score", evidence.get("signal_agreement_score")),
        "opportunity_source": opportunity.get("opportunity_source", evidence.get("opportunity_source")),
        "opportunity_source_confidence": opportunity.get("opportunity_source_confidence", evidence.get("opportunity_source_confidence")),
        "opportunity_source_reason": opportunity.get("opportunity_source_reason", evidence.get("opportunity_source_reason")),
        "as_of_week": row.get("as_of_week"),
        "evaluated_weeks": list(row.get("evaluated_weeks") or []),
        "recent_weeks": list(row.get("recent_weeks") or []),
        "baseline_weeks": list(row.get("baseline_weeks") or []),
        "reasons": [r for r in (evidence.get("reasons") or reasons_text.split("\n")) if r],
        "risks": risks_list,
        "usage_comparison": _weekly_usage_comparison(evidence),
        "sample": evidence.get("sample"),
        "lifecycle": lifecycle,
        "previous_score": lifecycle.get("previous_score"),
        "score_change": lifecycle.get("score_change"),
        "first_detected_week": lifecycle.get("first_detected_week"),
        "consecutive_flagged_weeks": lifecycle.get("consecutive_flagged_weeks"),
        "lifecycle_state": lifecycle.get("lifecycle_state"),
        "fantasy": evidence.get("fantasy"),
        "coverage_fraction": (float(row["coverage_fraction"])
                              if row.get("coverage_fraction") is not None else None),
    }


def _recently_surfaced_player_ids(season: int, current_week: int,
                                  window_weeks: int = BREAKOUT_GRADING_WINDOW_WEEKS) -> set:
    """Player IDs surfaced on the board inside the re-surfacing cooldown.

    A player surfaced in week W is in cooldown for weeks W+1 through
    W+6 (weekly-v7; the window was 3 before). This prevents the same
    player appearing back-to-back while their earlier call is still
    being graded. "Surfaced" is the canonical definition in
    weekly_grading.surfaced_player_ids_by_week: only players who were
    actually on a served board count, so a high raw score in a run or
    classification the board never showed cannot block anyone. Being in
    this set is necessary but not sufficient to be blocked from the
    board: _resurfacing_unblocked_ids releases players whose current
    call carries materially new evidence. Fails soft to an empty set.
    """
    try:
        from data_building.breakout_engine.weekly_grading import (
            surfaced_player_ids_by_week)
        by_week = surfaced_player_ids_by_week(int(season))
        blocked: set = set()
        for week in range(int(current_week) - int(window_weeks),
                          int(current_week)):
            blocked |= by_week.get(week, set())
        return blocked
    except Exception:
        logger.warning("breakout: recently-surfaced lookup failed", exc_info=True)
        return set()


def _resurfacing_unblocked_ids(season: int, current_week: int,
                               candidates: List[Dict]) -> set:
    """Subset of the cooldown set that may re-surface at ``current_week``
    because the new call carries materially new evidence since the
    player's last surfaced call: a breakout-score jump of at least 5, or
    a starter-tier week posted in (last_call_week, current_week]. The
    same test the canonical surfaced walk in weekly_grading applies, so
    board and track record agree. Fails soft to an empty set (nobody is
    unblocked on an error - the safe direction)."""
    try:
        from data_building.breakout_engine.weekly_grading import (
            RESURFACING_SCORE_JUMP, starter_tier_weeks_by_player,
            surfaced_call_history)
        history = surfaced_call_history(int(season))
        if not history:
            return set()
        tier_map = starter_tier_weeks_by_player(int(season), int(current_week))
        unblocked: set = set()
        for c in candidates or []:
            pid = str(c.get("player_id") or "")
            prior = [h for h in history.get(pid, [])
                     if int(h[0]) < int(current_week)]
            if not prior:
                continue
            last_week, last_score = prior[-1]
            if int(current_week) - int(last_week) > BREAKOUT_GRADING_WINDOW_WEEKS:
                unblocked.add(pid)
                continue
            score = c.get("breakout_score")
            if (score is not None and last_score is not None
                    and float(score) - float(last_score) >= RESURFACING_SCORE_JUMP):
                unblocked.add(pid)
                continue
            if any(int(last_week) < int(w) <= int(current_week)
                   for w in tier_map.get(pid, [])):
                unblocked.add(pid)
        return unblocked
    except Exception:
        logger.warning("breakout: resurfacing unblock lookup failed", exc_info=True)
        return set()


def _weekly_grades_for_week(season: int, as_of_week: int) -> Dict[str, Dict]:
    """Finished grades for one week's calls: {player_id: {grade, grade_detail}}.

    Only hit / partial / miss verdicts are returned; injured and ungraded
    calls are never stamped. grade_detail carries the grader's evidence
    (ppg / snap / touches deltas, outcome games, reason) for the receipt.
    Fails soft to {}.
    """
    try:
        import json as _json
        from data_building.breakout_engine import forecasts as _bo_forecasts
        from data_building.breakout_engine import weekly_grading as _wg
        grades: Dict[str, Dict] = {}
        for _gr in _bo_forecasts.load_weekly_grade_rows(season) or []:
            try:
                if int(_gr.get("as_of_week") or 0) != int(as_of_week):
                    continue
                _g = str(_gr.get("grade") or "")
                if _g not in (_wg.GRADE_HIT, _wg.GRADE_PARTIAL, _wg.GRADE_MISS):
                    continue
                _detail = _gr.get("detail")
                if isinstance(_detail, str):
                    try:
                        _detail = _json.loads(_detail)
                    except (TypeError, ValueError):
                        _detail = None
                _games = _gr.get("outcome_games")
                grades[str(_gr.get("player_id"))] = {
                    "grade": _g,
                    "grade_detail": {
                        "ppg_delta": _wg._num(_gr.get("ppg_delta")),
                        "snap_delta": _wg._num(_gr.get("snap_delta")),
                        "opp_delta": _wg._num(_gr.get("opp_delta")),
                        "outcome_games": (
                            int(_games) if _games is not None else None),
                        "reason": (
                            _detail.get("reason")
                            if isinstance(_detail, dict) else None),
                        # The engine's verdict words, verbatim: print
                        # surfaces use role_word exactly as the engine
                        # recorded it (never a paraphrase like GREW
                        # for a role that only HELD).
                        "role_state": (
                            _detail.get("role_state")
                            if isinstance(_detail, dict) else None),
                        "role_word": _wg.role_verdict_word(
                            _detail.get("role_state")
                            if isinstance(_detail, dict) else None),
                    },
                }
            except (TypeError, ValueError):
                continue
        return grades
    except Exception:
        logger.warning("weekly breakout: grade lookup failed", exc_info=True)
        return {}


def get_weekly_breakout_candidates(season: int, min_score: float = 0.0,
                                   limit: Optional[int] = None,
                                   as_of_week: Optional[int] = None) -> Dict:
    """In-season board served from the weekly engine.

    When as_of_week is given, serves that exact snapshot (historical view).
    A missing snapshot is reported honestly via data_available=False instead
    of silently falling back to the latest week (which would mislabel history).
    """
    from data_building.breakout_engine.weekly_store import load_weekly_candidates
    from data_building.breakout_engine.weekly_breakout import (
        WATCHLIST_MIN_SCORE, INITIAL_ROLE_DISCOVERY_MIN,
    )

    payload = load_weekly_candidates(
        season, as_of_week=as_of_week,
        min_score=max(min_score, WATCHLIST_MIN_SCORE), limit=None
    )
    # Explicit False only: the real store always sets data_available, and
    # callers that build partial payloads should not be treated as unavailable.
    if payload.get("data_available") is False:
        week_note = (f" No completed breakout snapshot for Week {as_of_week}."
                     if as_of_week is not None
                     else " No completed weekly breakout snapshot.")
        return {
            "season": season,
            "candidates": [],
            "count": 0,
            "as_of_week": as_of_week,
            "as_of_date": None,
            "mode": "weekly",
            "weekly": True,
            "data_available": False,
            "data_status": payload.get("data_status", "unavailable"),
            "reason": ("The breakout engine has not published a snapshot"
                       " for this week." + week_note),
        }
    rows = payload.get("candidates", [])
    candidates = [_weekly_row_to_candidate(r) for r in rows]
    candidates = [candidate for candidate in candidates
                  if candidate.get("score_basis") != "initial_role"
                  or float(candidate.get("current_role_score") or 0) >= INITIAL_ROLE_DISCOVERY_MIN]
    candidates.sort(key=lambda c: (c.get("ranking_score") if c.get("ranking_score") is not None
                                   else c.get("breakout_score") or 0,
                                   c.get("breakout_score") or 0),
                    reverse=True)
    groups = {
        "breakouts": [c for c in candidates if c.get("main_board_eligible")],
        "early_watch": [c for c in candidates if c.get("classification") == "early_watch"],
        "temporary_opportunities": [c for c in candidates if c.get("classification") == "temporary_opportunity"],
        "cooling": [c for c in candidates if c.get("lifecycle_state") == "cooling"],
    }
    # Week-one discovery is necessarily provisional.  Strong early-watch rows
    # belong on the served board with an explicit label; hiding this cohort made
    # a single misclassified veteran appear to be the entire candidate set.
    candidates = groups["breakouts"] + groups["early_watch"]
    # The two groups overlap: a main-board-eligible row can also carry
    # the early_watch classification (Jonah Coleman, Week 12 2026:
    # eligible with no rejection reasons, classified early_watch after
    # dropping from emerging). Dedupe by player_id, first copy wins, so
    # an overlapping player is never served twice on the board.
    _seen_pids = set()
    _deduped = []
    for _candidate in candidates:
        _pid = str(_candidate.get("player_id") or "")
        if _pid and _pid in _seen_pids:
            continue
        if _pid:
            _seen_pids.add(_pid)
        _deduped.append(_candidate)
    candidates = _deduped
    # Surfaced board: every player at or above the surfaced floor (30), no
    # cap. The floor applies to historical snapshots too, so the Week N view
    # shows exactly the calls the track record counts for that week.
    candidates = [c for c in candidates
                  if float(c.get("breakout_score") or 0) >= BREAKOUT_SURFACED_MIN_SCORE]
    # No repeats: exclude players surfaced in the last grading window.
    # Their earlier call is still being graded; surfacing them again
    # would double-count one call in the track record. Applies to both
    # the current board and historical week views, so a player surfaced
    # in Week 1 cannot reappear in the Week 2 or Week 3 views.
    served_week = payload.get("as_of_week")
    if served_week is not None:
        _excluded = _recently_surfaced_player_ids(season, int(served_week))
        if _excluded:
            _unblocked = _resurfacing_unblocked_ids(
                season, int(served_week), candidates)
            _blocked = _excluded - _unblocked
            if _blocked:
                candidates = [c for c in candidates
                              if str(c.get("player_id") or "") not in _blocked]
    candidates.sort(key=lambda c: (c.get("ranking_score") if c.get("ranking_score") is not None
                                   else c.get("breakout_score") or 0,
                                   c.get("breakout_score") or 0), reverse=True)
    # No cap on the surfaced board: every qualifier shows. The limit param
    # is retained for other consumers (previews, outlook) but never
    # truncates the board itself.

    pipeline_telemetry = dict(payload.get("pipeline_telemetry") or {})
    player_trace = dict(pipeline_telemetry.get("player_trace") or {})
    served_ids = {str(candidate.get("player_id")) for candidate in candidates}
    for trace in player_trace.values():
        trace["served"] = str(trace.get("player_id")) in served_ids
        if not trace["served"] and not trace.get("first_nonqualifying_stage"):
            trace["first_nonqualifying_stage"] = "api_board_filter_or_top_15"
    pipeline_telemetry["player_trace"] = player_trace
    pipeline_telemetry["served_rows"] = len(candidates)

    # Enrich name / headshot / precise age from players_index (same as offseason).
    try:
        from utils.utils import load_players_index
        from dashboard_services.service import age_from_bday
        players_index = load_players_index() or {}
        for c in candidates:
            pmeta = players_index.get(str(c.get('player_id') or ''), {})
            if not c.get('player_name'):
                c['player_name'] = pmeta.get('full_name') or pmeta.get('name')
            c['espnHeadshot'] = _espn_headshot_from_meta(pmeta) or None
            precise = age_from_bday(pmeta.get('bDay'))
            if precise is not None:
                c['age'] = precise
    except Exception:
        logger.warning("weekly breakout: player index enrich failed", exc_info=True)

    # Live forecasts attach on the current board and on explicit week
    # views for open calls. Computed at read time from the raw snapshot
    # rows, never stored, and never part of any hit rate.
    # weekly_forecasts_for_calls itself skips mature calls, so finished
    # historical weeks get no chips without any extra gate here.
    if candidates:
        try:
            from data_building.breakout_engine import forecasts as _bo_forecasts
            _served = {str(c.get("player_id")): c for c in candidates}
            _raw_rows = [r for r in rows if str(r.get("player_id")) in _served]
            for _pid, _forecast in _bo_forecasts.weekly_forecasts_for_calls(
                    season, _raw_rows).items():
                if _pid in _served:
                    _served[_pid]["forecast"] = _forecast
        except Exception:
            logger.warning("weekly breakout: forecast attach failed", exc_info=True)

    # Attach grades for historical weeks so the UI can stamp HIT /
    # PARTIAL / MISS on graded cards, with the grade evidence attached
    # for the card's receipt (deltas, outcome games, reason). Only for
    # explicit week views; the current board has no finished grades.
    # Injured and ungraded calls are never stamped.
    if candidates and as_of_week is not None:
        _grades = _weekly_grades_for_week(season, as_of_week)
        for _c in candidates:
            _entry = _grades.get(str(_c.get("player_id")))
            if _entry:
                _c["grade"] = _entry["grade"]
                _c["grade_detail"] = _entry["grade_detail"]

    # Two-tier split (weekly-v7, Option A) of the final surfaced board:
    # Breaking Out (predictive calls) and Confirming (calls on players
    # who had already posted a starter-tier week, or whose Recap Risk
    # Index flagged). Both tiers are surfaced and graded; the split is a
    # label, never a filter. Pre-v7 rows carry no tier and render under
    # Breaking Out.
    tier_groups = {
        "breaking_out": [c for c in candidates
                         if c.get("tier") != "confirming"],
        "confirming": [c for c in candidates
                       if c.get("tier") == "confirming"],
    }
    return {
        "season": season,
        "candidates": candidates,
        **groups,
        **tier_groups,
        "count": len(candidates),
        "as_of_date": payload.get("as_of_date"),
        "as_of_week": payload.get("as_of_week"),
        "weeks_stale": payload.get("weeks_stale", 0),
        "scoring_version": payload.get("scoring_version"),
        "mode": "weekly",
        "data_available": True,
        "data_status": payload.get("data_status", "ok"),
        "pipeline_telemetry": pipeline_telemetry,
    }


def _weekly_series_for_payload(player_id: str, season: int) -> List[Dict]:
    """Per-week snap share + targets for the modal's weekly charts.

    Played weeks only: bye weeks have no row in player_weekly_metrics, and
    the engine never stores a no-usage week (build_weekly_metrics skips a
    week whose snaps / targets / carries / pass attempts are all zero);
    the same predicate is re-applied here so a stale row can never leak a
    DNP week into the charts. snap_pct stays None when the source has no
    snap data for the week (unknown, never a fabricated 0).
    """
    try:
        from data_building.weekly_metrics import get_player_weekly_series
        rows = get_player_weekly_series(str(player_id), int(season)) or []
    except Exception:
        logger.debug("weekly series load failed", exc_info=True)
        return []

    def _num(row: Dict, key: str) -> float:
        try:
            value = row.get(key)
            return float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    def _int_or_none(row: Dict, key: str):
        value = row.get(key)
        try:
            return int(float(value)) if value is not None else None
        except (TypeError, ValueError):
            return None

    out: List[Dict] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("week") is None:
            continue
        if (_num(row, "snaps") <= 0 and _num(row, "targets") <= 0
                and _num(row, "carries") <= 0 and _num(row, "pass_att") <= 0):
            continue  # inactive / no usage, same rule as the engine
        snap = row.get("snap_pct")
        tgt = row.get("targets")
        try:
            week = int(row.get("week"))
        except (TypeError, ValueError):
            continue
        out.append({
            "week": week,
            "snap_share": round(float(snap), 1) if snap is not None else None,
            "targets": int(float(tgt)) if tgt is not None else None,
            # Carries/touches/pass attempts ride along so the Team tab's
            # usage-by-week card can pick its metric by position (RB touches,
            # QB pass attempts, WR/TE targets) from the same series.
            "carries": _int_or_none(row, "carries"),
            "touches": _int_or_none(row, "touches"),
            "pass_att": _int_or_none(row, "pass_att"),
        })
    out.sort(key=lambda p: p["week"])
    return out


def _call_for_week_label(week) -> str:
    """User-facing label for a breakout call's week.

    Calls are stored by their data week (``as_of_week`` / call_week: the
    last completed week the board was generated from), but users read
    the week the breakout is FOR -- the first week of the outcome
    window, one later (a call from Week 2 data is the Week 3 call).
    Display only: stored values and API week fields never change.
    """
    return f"Week {int(week) + 1}"


def get_weekly_breakout_detail(player_id: str, season: int,
                               as_of_week: Optional[int] = None) -> Dict:
    """In-season player detail served from the weekly engine.

    With ``as_of_week``, serves that week's stored call instead of the
    latest snapshot, and attaches the call's finished grade (verdict +
    grade evidence) when one exists, so a historical breakout card can
    carry its stamp and receipt exactly like the board's week view.
    """
    from data_building.breakout_engine.weekly_store import get_weekly_candidate
    if as_of_week is not None:
        row = get_weekly_candidate(str(player_id), season, int(as_of_week))
    else:
        row = get_weekly_candidate(str(player_id), season)
    if not row:
        return {"player_id": player_id, "season": season, "available": False,
                "mode": "weekly", "data_available": False}
    cand = _weekly_row_to_candidate(row)
    if as_of_week is not None:
        cand["historical_call"] = True
        cand["breakout_call"] = {
            "kind": "weekly",
            "season": int(season),
            "as_of_week": int(as_of_week),
            "label": _call_for_week_label(as_of_week),
        }
        _entry = _weekly_grades_for_week(season, int(as_of_week)).get(
            str(player_id))
        if _entry:
            cand["grade"] = _entry["grade"]
            cand["grade_detail"] = _entry["grade_detail"]
    cand["weekly_series"] = _weekly_series_for_payload(player_id, season)
    cand["season"] = season
    cand["available"] = True
    cand["as_of_date"] = (row.get("as_of_date").isoformat()
                          if hasattr(row.get("as_of_date"), "isoformat") else row.get("as_of_date"))
    try:
        from utils.utils import load_players_index
        from dashboard_services.service import age_from_bday
        pmeta = (load_players_index() or {}).get(str(player_id), {})
        if not cand.get('player_name'):
            cand['player_name'] = pmeta.get('full_name') or pmeta.get('name')
        cand['espnHeadshot'] = _espn_headshot_from_meta(pmeta) or None
        precise = age_from_bday(pmeta.get('bDay'))
        if precise is not None:
            cand['age'] = precise
    except Exception:
        logger.debug("weekly detail enrich failed", exc_info=True)
    rank = _breakout_ranks(season).get(str(player_id))
    if rank:
        cand['breakout_rank'] = rank
    return cand


def _surfaced_weeks_for(player_id: object, season: int) -> List[int]:
    """Weeks this season in which the player was actually surfaced.

    "Surfaced" is the canonical definition the track record counts
    (``weekly_grading.surfaced_player_ids_by_week``: pool-eligible,
    score >= the surfaced floor, no-repeat window applied), so anything
    built on this list covers exactly the players the board actually
    called, in the weeks it called them -- not just this week's board.
    Fails soft to []: history is an enhancement, never an error.
    """
    pid = str(player_id or "").strip()
    if not pid or not season:
        return []
    try:
        from data_building.breakout_engine.weekly_grading import (
            surfaced_player_ids_by_week)
        by_week = surfaced_player_ids_by_week(int(season)) or {}
    except Exception:
        logger.warning(
            "breakout_api: surfaced-weeks lookup failed for %s (season=%s)",
            player_id, season, exc_info=True)
        return []
    return [int(week) for week in sorted(by_week, key=lambda w: int(w))
            if pid in {str(p) for p in (by_week.get(week) or set())}]


def breakout_call_history(player_id: object,
                          requested_season: Optional[int] = None) -> Optional[Dict]:
    """A player's earliest surfaced weekly breakout call this season,
    as ``{"kind": "weekly", "season", "as_of_week", "label"}``, or None
    when the board never surfaced them this season."""
    season = _resolve_bo_season(requested_season)
    if not season:
        return None
    weeks = _surfaced_weeks_for(player_id, int(season))
    if not weeks:
        return None
    week = weeks[0]
    return {
        "kind": "weekly",
        "season": int(season),
        "as_of_week": week,
        "label": _call_for_week_label(week),
    }


def get_historical_weekly_breakout_detail(player_id: str, season: int,
                                          as_of_week: int) -> Dict:
    """The stored breakout card for one past week's call.

    Built from that week's own snapshot (never the latest week's data
    relabeled), with the week's rank and live forecast taken from that
    week's served board when the player is on it, and the finished
    grade attached by :func:`get_weekly_breakout_detail`.
    """
    week = int(as_of_week)
    detail = get_weekly_breakout_detail(player_id, season, as_of_week=week)
    if not detail.get("available"):
        return detail
    detail["breakout_rank"] = None
    try:
        board = get_weekly_breakout_candidates(season, as_of_week=week)
        cands = board.get("candidates") or []
        ids = [str(c.get("player_id")) for c in cands]
        if str(player_id) in ids:
            idx = ids.index(str(player_id))
            served = cands[idx]
            pos = str(served.get("position") or "").upper()
            pos_ids = [str(c.get("player_id")) for c in cands
                       if str(c.get("position") or "").upper() == pos]
            detail["breakout_rank"] = {
                "overall": idx + 1,
                "overall_total": len(cands),
                "pos": (pos_ids.index(str(player_id)) + 1) if pos else None,
                "pos_total": len(pos_ids) if pos else None,
                "position": pos or None,
            }
            if served.get("forecast") and not detail.get("forecast"):
                detail["forecast"] = served["forecast"]
            if served.get("grade") and not detail.get("grade"):
                detail["grade"] = served["grade"]
                detail["grade_detail"] = served.get("grade_detail")
    except Exception:
        logger.debug("historical breakout: board rank/forecast skipped",
                     exc_info=True)
    if detail.get("breakout_rank") is None:
        detail.pop("breakout_rank", None)
    return detail


def get_breakout_candidates(season: Optional[int] = None, min_score: float = 0.0,
                            limit: Optional[int] = None,
                            week: Optional[object] = None) -> Dict:
    """
    Get all breakout candidates for a season.

    Args:
        season: Season year (default: current season from NFL state)
        min_score: Minimum breakout score threshold (default: 0)
        limit: If set, return only the top-N candidates by score. Keeps the
            displayed list to a tight set of genuine breakouts (~8-15) even when
            many players clear the score floor, and is robust to score-scale
            shifts between runs (a fixed floor is not).
        week: Optional week selector override. "preseason" (or "0") forces the
            offseason opportunity board; an int forces the weekly snapshot for
            that exact week (missing snapshots report data_available=False
            rather than silently falling back to the latest). None keeps the
            current default behavior.

    Returns:
        {
            'season': int,
            'candidates': List[dict],
            'count': int,
            'as_of_date': str,
            'data_available': bool,
        }
    """
    if season is None:
        from dashboard_services.api import get_nfl_state
        nfl_state = get_nfl_state() or {}
        season = int(nfl_state.get('season', 2026))

    week_mode = _parse_breakout_week(week)
    if week_mode is _BREAKOUT_WEEK_INVALID:
        return {
            "season": season, "candidates": [], "count": 0,
            "mode": "weekly", "weekly": True,
            "data_available": False, "data_status": "invalid_week",
            "reason": f"Unknown breakout week '{week}'. Choose a listed week.",
        }
    if isinstance(week_mode, int):
        # Explicit historical snapshot: never fall back to latest (that would
        # mislabel a different week's predictions as this week's).
        return get_weekly_breakout_candidates(
            season, min_score=min_score, limit=limit, as_of_week=week_mode)
    force_preseason = week_mode == "preseason"

    # In-season: serve the weekly usage engine's board when it has a snapshot.
    # Skipped when the caller explicitly asked for the preseason (offseason)
    # board; "preseason" means the offseason predictions, not the current week.
    if not force_preseason and _weekly_breakout_available(season):
        return get_weekly_breakout_candidates(season, min_score=min_score, limit=limit)

    # Weekly history exists but no row is compatible with the current scorer.
    # Never disguise that deployment state as an offseason board.
    if not force_preseason and _weekly_history_exists(season):
        from data_building.breakout_engine.weekly_breakout import SCORING_VERSION
        return {"season": season, "candidates": [], "count": 0,
                "mode": "weekly", "weekly": True, "data_available": False,
                "data_status": "incompatible_snapshot",
                "required_scoring_version": SCORING_VERSION,
                "reason": "Weekly snapshot requires recalculation."}

    if not opportunity_data_ready(season):
        return _unavailable_breakout_payload(season)

    query = """
        SELECT DISTINCT ON (player_id)
            player_id,
            player_name,
            team,
            position,
            breakout_opportunity_score,
            opportunity_opened_score,
            competition_removed_score,
            competition_added_penalty,
            team_environment_score,
            player_readiness_score,
            role_trajectory_score,
            confidence_score,
            phase,
            directional_trend,
            key_reasons,
            projected_role_tag,
            as_of_date,
            calculated_at,
            hit_probability,
            cumulative_ppr,
            peak_ppr,
            (component_details->'player_readiness'->>'age')::numeric as age,
            (component_details->'player_readiness'->>'usage_baseline_score')::numeric as readiness_usage_baseline,
            (component_details->'projections'->>'season1_ppr')::numeric as cd_season1_ppr,
            (component_details->'projections'->>'prev_ppr_ppg')::numeric as cd_prev_ppr_ppg
        FROM breakout_opportunity_scores
        WHERE season = %s
          AND as_of_date = (
              SELECT MAX(as_of_date)
              FROM breakout_opportunity_scores
              WHERE season = %s
          )
          AND breakout_opportunity_score >= %s
        ORDER BY player_id, as_of_date DESC, calculated_at DESC
    """

    with get_conn() as conn:
        with conn.cursor() as cursor:
            cursor.execute(query, [season, season, min_score])
            rows = cursor.fetchall()

    # Tier candidates relative to this season's cohort (falls back to absolute
    # anchors when the field is too small to trust percentiles).
    _row_dicts = [dict(row) for row in rows]
    _tier_thresholds = compute_tier_thresholds(
        [float(r.get('breakout_opportunity_score') or 0) for r in _row_dicts]
    )
    candidates = [enrich_candidate_with_type(r, tier_thresholds=_tier_thresholds) for r in _row_dicts]

    # Enrich with PPG projection fields, falling back to cumulative_ppr + age derivation
    for c in candidates:
        age_f = float(c.get('age') or 24)
        cum_ppr = float(c.get('cumulative_ppr') or 0)
        cd_s1 = c.pop('cd_season1_ppr', None)
        cd_prev = c.pop('cd_prev_ppr_ppg', None)
        if cd_s1 is not None:
            c['season1_ppr'] = float(cd_s1)
        elif cum_ppr:
            y2 = 1.15 if age_f < 23 else 1.05 if age_f < 26 else 0.95 if age_f < 29 else 0.78
            c['season1_ppr'] = round(cum_ppr / (1.0 + y2), 1)
        else:
            c['season1_ppr'] = None
        c['prev_ppr_ppg'] = float(cd_prev) if cd_prev is not None else None

    filtered = []
    for c in candidates:
        # An established veteran starter is not a breakout (shared predicate so
        # the waiver 'Breakout' signal gates on the exact same rule).
        if engine_breakout_excluded(c.get('position'), c.get('age'), c.get('readiness_usage_baseline')):
            continue
        # Board eligibility gates (Item 1b): no hit%-only surfaces, no
        # sub-hit-floor projections, no weak-score projected declines.
        if not board_eligible(c):
            continue
        filtered.append(c)
    candidates = filtered

    # Rank by the opportunity+probability blend so the board's order matches the
    # headline, and opportunity-rich candidates aren't buried by the model's
    # readiness-only WR view. hit_probability is the tie-break.
    for c in candidates:
        c['breakout_blend'] = _breakout_blend(c)
    candidates.sort(
        key=lambda x: (x.get('breakout_blend') or 0,
                       float(x.get('hit_probability') or 0)),
        reverse=True,
    )

    # Top-N cap: show only the strongest breakouts, not everyone above the floor.
    if limit and limit > 0:
        candidates = candidates[:limit]

    # Fill in missing names, headshots, and precise age from players_index.
    # The age stored in component_details comes from nfl_data_py (integer);
    # recomputing from bDay gives the correct decimal (e.g. 23.4 not 23.0).
    try:
        from utils.utils import load_players_index
        from dashboard_services.service import age_from_bday
        players_index = load_players_index() or {}
        for c in candidates:
            pmeta = players_index.get(str(c.get('player_id') or ''), {})
            if not c.get('player_name'):
                c['player_name'] = pmeta.get('full_name') or pmeta.get('name')
            c['espnHeadshot'] = _espn_headshot_from_meta(pmeta) or None
            precise = age_from_bday(pmeta.get('bDay'))
            if precise is not None:
                c['age'] = precise
    except Exception:
        logger.warning("breakout_api: failed to enrich candidates with player index", exc_info=True)

    # Live forecasts for the preseason calls on this board, keyed by player:
    # each forecast describes the player's final pre-season snapshot call,
    # computed at read time and never stored or counted in any hit rate.
    if candidates:
        try:
            from data_building.breakout_engine import forecasts as _bo_forecasts
            _fc_map = _bo_forecasts.preseason_forecasts_for_season(
                season, player_ids=[c.get('player_id') for c in candidates])
            for c in candidates:
                _fc = _fc_map.get(str(c.get('player_id')))
                if _fc is not None:
                    c['forecast'] = _fc
        except Exception:
            logger.warning("breakout_api: preseason forecast attach failed", exc_info=True)

    return {
        'season': season,
        'candidates': candidates,
        'count': len(candidates),
        'as_of_date': candidates[0]['as_of_date'].isoformat() if candidates else None,
        'data_available': True,
        'data_status': 'ok',
    }


# =============================================================================
# BREAKOUT READ CACHE (board + track record payloads)
# =============================================================================
#
# The board pipeline and the track record aggregate take seconds to build
# (the track record loads every completed week's board on top of the grade
# and forecast reads), yet the underlying data only changes on a weekly
# cadence: a new breakout run completes, grades are written, a new weekly
# metrics week lands, or the offseason opportunity scores are recalculated.
# Both payloads are viewer-independent (no session, league, or request state
# reaches the compute functions; the route applies the non-premium preview
# slice to the returned board), so they are cached in-process keyed by the
# request inputs and guarded by a cheap data watermark. A cached entry is
# served only while the watermark is unchanged and a TTL backstop bounds how
# long anything can be served even if a watermark source is ever missed.
# Gunicorn workers are separate processes, so the cache is per worker; that
# still turns every repeat view in a worker into one light watermark query.
# A shared cross-worker layer sits under it (see _breakout_shared_lookup):
# on an in-process miss the shared store is consulted under the same
# watermark key before any compute, and fresh computes are written through,
# so a cold worker no longer repays the full build a sibling already paid.
#
# The watermark check is fail-soft: if it cannot be read, nothing is served
# from or written to the cache and the caller computes fresh, exactly the
# pre-cache behavior.

def _breakout_cache_ttl_seconds() -> float:
    try:
        return max(30.0, float(
            os.environ.get("BREAKOUT_CACHE_TTL_SECONDS", "300")))
    except (TypeError, ValueError):
        return 300.0


_BREAKOUT_CACHE_MAX_ENTRIES = 256
_breakout_cache_lock = threading.Lock()
_breakout_board_cache: Dict[Any, Dict[str, Any]] = {}
_breakout_track_record_cache: Dict[Any, Dict[str, Any]] = {}

_WATERMARK_SQL = """
    SELECT
      (SELECT MAX(completed_at) FROM weekly_breakout_runs
        WHERE season = %s AND status = 'completed') AS run_completed_at,
      (SELECT MAX(graded_at) FROM weekly_breakout_grades
        WHERE season = %s) AS grades_written_at,
      (SELECT MAX(week) FROM player_weekly_metrics
        WHERE season = %s) AS metrics_max_week,
      (SELECT MAX(calculated_at) FROM breakout_opportunity_scores
        WHERE season = %s) AS opportunity_calculated_at
"""


def _breakout_data_watermark(season: int) -> Optional[tuple]:
    """One light query describing everything the breakout reads depend on.

    Returns a tuple of the newest completed weekly run, the newest grade
    write, the newest stored metrics week, and the newest offseason
    opportunity calculation for the season. Any data change that can alter
    a board or track record payload moves at least one component. Returns
    None when the watermark cannot be read; callers then bypass the cache
    and compute fresh.
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(_WATERMARK_SQL, (season, season, season, season))
                row = cur.fetchone() or {}
        return (
            row.get("run_completed_at"),
            row.get("grades_written_at"),
            row.get("metrics_max_week"),
            row.get("opportunity_calculated_at"),
        )
    except Exception:
        logger.debug(
            "breakout_api: data watermark read failed for season %s",
            season, exc_info=True)
        return None


def _breakout_cache_lookup(store: Dict, key: Any,
                           watermark: tuple) -> Optional[Dict]:
    """Deep-copied cached payload for ``key`` when the watermark still
    matches and the TTL backstop has not expired, else None. The copy
    keeps callers free to treat the payload as their own."""
    now = time.monotonic()
    with _breakout_cache_lock:
        entry = store.get(key)
        if (entry is None or entry["watermark"] != watermark
                or now >= entry["expires"]):
            return None
        return copy.deepcopy(entry["payload"])


def _breakout_cache_store(store: Dict, key: Any, watermark: tuple,
                          payload: Dict) -> None:
    with _breakout_cache_lock:
        if key not in store and len(store) >= _BREAKOUT_CACHE_MAX_ENTRIES:
            store.clear()
        store[key] = {
            "watermark": watermark,
            "expires": time.monotonic() + _breakout_cache_ttl_seconds(),
            "payload": copy.deepcopy(payload),
        }


def _clear_breakout_payload_caches() -> None:
    """Drop every cached breakout payload (tests and manual resets)."""
    with _breakout_cache_lock:
        _breakout_board_cache.clear()
        _breakout_track_record_cache.clear()


# ── Shared (cross-worker) layer over the in-process payload caches ───────────
#
# The in-process caches above are per gunicorn worker, so a cold worker, a
# worker recycle, or a deploy repaid the full multi-second build even though
# a sibling worker had just computed the identical payload. The shared layer
# stores the same payloads in the already-provisioned Redis store behind
# dashboard_services.player_details_store (the store the player modal's
# breakout flags already use), keyed by the same request inputs PLUS the
# data watermark, so the watermark remains the one invalidation contract:
# a shared entry is only ever served for the exact watermark it was built
# under, and the store's own TTL check uses the same TTL backstop as the
# in-process cache. Every shared operation is fail-soft: Redis down, slow,
# unconfigured, disabled, or an unserializable payload degrades to exactly
# the pre-existing in-process behavior.
#
# Payloads are JSON-normalized on write with the app's canonical DB JSON
# conversion (Decimal -> int/float, dates -> ISO strings, sets -> lists),
# so a shared-served payload renders identically to a freshly computed one.

_BREAKOUT_SHARED_NAMESPACES = {"board": "bob", "track": "botr"}


def _breakout_payload_jsonable(payload: Dict) -> Optional[Dict]:
    """JSON round-trip of a payload using the DB layer's canonical default
    conversion, or None when the payload cannot be represented."""
    try:
        from dashboard_services.db import _json_default
        return json.loads(json.dumps(payload, default=_json_default))
    except Exception:
        logger.debug("breakout_api: payload JSON normalization failed",
                     exc_info=True)
        return None


def _breakout_shared_lookup(kind: str, key: Any,
                            watermark: tuple) -> Optional[Dict]:
    """Shared-store payload for (kind, key, watermark), or None on any miss.

    The watermark is part of the store key, so a hit is by construction a
    payload built under the caller's current watermark.
    """
    try:
        from dashboard_services import player_details_store as _pd_store
        shared = _pd_store.get_json(
            _BREAKOUT_SHARED_NAMESPACES[kind], (key, watermark),
            _breakout_cache_ttl_seconds())
    except Exception:
        logger.debug("breakout_api: shared payload read failed",
                     exc_info=True)
        return None
    if shared is None:
        return None
    payload = shared.get("payload")
    return payload if isinstance(payload, dict) else None


def _breakout_shared_store(kind: str, key: Any, watermark: tuple,
                           payload: Dict) -> None:
    """Best-effort shared-store write of a freshly computed payload."""
    jsonable = _breakout_payload_jsonable(payload)
    if jsonable is None:
        return
    try:
        from dashboard_services import player_details_store as _pd_store
        _pd_store.set_json(
            _BREAKOUT_SHARED_NAMESPACES[kind], (key, watermark), jsonable,
            time.time(), int(_breakout_cache_ttl_seconds()))
    except Exception:
        logger.debug("breakout_api: shared payload write failed",
                     exc_info=True)


def warm_breakout_payload_caches(season: Optional[int] = None) -> None:
    """Compute the default board + track record so their payloads land in
    the in-process and shared caches before the first page view.

    Called by the weekly runner right after a snapshot is published (the
    one moment the data is known to have moved). Fail-soft: warming must
    never fail the run that published the snapshot.
    """
    try:
        get_breakout_board_candidates(season)
    except Exception:
        logger.warning("breakout_api: board warm failed", exc_info=True)
    try:
        get_breakout_track_record(season)
    except Exception:
        logger.warning("breakout_api: track record warm failed",
                       exc_info=True)


def _compute_breakout_board_candidates(
    requested_season: Optional[int] = None,
    min_score: float = BREAKOUT_BOARD_MIN_SCORE,
    limit: Optional[int] = BREAKOUT_BOARD_LIMIT,
    week: Optional[object] = None,
) -> Dict:
    season = _resolve_bo_season(requested_season)
    # Only forward week when set, so the default call shape stays identical to
    # the old pipeline (existing mocks and callers keep working untouched).
    extra = {"week": week} if week is not None else {}
    return get_breakout_candidates(season, min_score=min_score, limit=limit, **extra)


def get_breakout_board_candidates(
    requested_season: Optional[int] = None,
    min_score: float = BREAKOUT_BOARD_MIN_SCORE,
    limit: Optional[int] = BREAKOUT_BOARD_LIMIT,
    week: Optional[object] = None,
) -> Dict:
    """Return the authoritative candidate set rendered by the main board.

    Position is intentionally not accepted: it is a client-side view filter and
    does not change board membership.  Season resolution, weekly/offseason
    selection, classifications, exclusions, ranking, and the top-N cap all flow
    through the same candidate pipeline used by the page endpoint.

    ``week`` forwards the week selector value ("preseason", an int week, or
    None) into the candidate pipeline.

    Results are served from the in-process read cache (see the cache section
    above) while the season's data watermark is unchanged.
    """
    season = _resolve_bo_season(requested_season)
    week_key = _parse_breakout_week(week)
    if season is None or week_key is _BREAKOUT_WEEK_INVALID:
        # Nothing stable to key on: compute fresh, exactly as before.
        return _compute_breakout_board_candidates(
            requested_season, min_score, limit, week)
    watermark = _breakout_data_watermark(season)
    if watermark is None:
        return _compute_breakout_board_candidates(
            requested_season, min_score, limit, week)
    key = (season, week_key, float(min_score or 0.0),
           int(limit) if limit else None)
    cached = _breakout_cache_lookup(_breakout_board_cache, key, watermark)
    if cached is not None:
        return cached
    shared = _breakout_shared_lookup("board", key, watermark)
    if shared is not None:
        _breakout_cache_store(_breakout_board_cache, key, watermark, shared)
        return shared
    payload = _compute_breakout_board_candidates(
        requested_season, min_score, limit, week)
    _breakout_cache_store(_breakout_board_cache, key, watermark, payload)
    _breakout_shared_store("board", key, watermark, payload)
    return payload


def list_breakout_weeks(requested_season: Optional[int] = None) -> Dict:
    """Ordered week options for the breakout week selector.

    Always includes "Preseason" (the offseason opportunity board), followed by
    one entry per completed weekly snapshot for the season, oldest first.
    """
    season = _resolve_bo_season(requested_season)
    completed = []
    if season:
        try:
            from data_building.breakout_engine.weekly_store import list_completed_weeks
            completed = list_completed_weeks(season)
        except Exception:
            logger.debug("list_breakout_weeks: weekly lookup failed", exc_info=True)
    weeks = [{"value": "preseason", "label": "Preseason"}]
    for row in completed:
        entry = {
            "value": row["as_of_week"],
            "label": _call_for_week_label(row["as_of_week"]),
            "as_of_date": row.get("as_of_date"),
        }
        if row.get("scoring_version"):
            entry["scoring_version"] = row["scoring_version"]
        weeks.append(entry)
    # The board opens on the latest CURRENT-version snapshot. Older-version
    # weeks remain selectable (they serve their stored snapshot verbatim),
    # but the default view stays gated on the current scoring version.
    try:
        from data_building.breakout_engine.weekly_breakout import (
            SCORING_VERSION as _current_version)
    except Exception:
        _current_version = None
    _current_weeks = [row for row in completed
                      if row.get("scoring_version") in (None, _current_version)]
    latest_week = _current_weeks[-1]["as_of_week"] if _current_weeks else "preseason"
    try:
        preseason_available = bool(opportunity_data_ready(season)) if season else False
    except Exception:
        preseason_available = False
    return {
        "season": season,
        "weeks": weeks,
        "latest_week": latest_week,
        "preseason_available": preseason_available,
    }


def breakout_board_membership(
    player_id: object,
    requested_season: Optional[int] = None,
    min_score: float = BREAKOUT_BOARD_MIN_SCORE,
    limit: Optional[int] = BREAKOUT_BOARD_LIMIT,
) -> tuple[bool, Dict]:
    """Return normalized player membership and the authoritative board payload.

    Membership is a non-critical enhancement to the player modal, so a failure to
    build the board must never surface as an error to the client. Any exception in
    the candidate pipeline (e.g. a transient DB error or an incompatible weekly
    snapshot mid-deploy) degrades to a graceful "unavailable" payload -- the modal
    then hides the Breakout tab instead of showing a scary retry chip on every
    player. Mirrors the resilience of ``aligned_breakout_scores``.
    """
    try:
        board = get_breakout_board_candidates(requested_season, min_score, limit)
    except Exception:
        logger.warning(
            "breakout_api: board membership lookup failed for %s (season=%s)",
            player_id, requested_season, exc_info=True,
        )
        return False, {
            "season": requested_season,
            "candidates": [],
            "count": 0,
            "data_available": False,
            "data_status": "unavailable",
        }
    normalized_id = str(player_id).strip()
    eligible = any(
        str(candidate.get("player_id", "")).strip() == normalized_id
        for candidate in (board.get("candidates") or [])
    )
    return eligible, board


def get_breakout_candidates_by_position(
    position: str,
    season: Optional[int] = None,
    min_score: float = 0.0,
    limit: int = 50
) -> Dict:
    """
    Get breakout candidates filtered by position.

    Args:
        position: Position code (QB, RB, WR, TE)
        season: Season year (default: current)
        min_score: Minimum score threshold
        limit: Maximum candidates to return

    Returns:
        {
            'season': int,
            'position': str,
            'candidates': List[dict],
            'count': int
        }
    """
    result = get_breakout_candidates(season, min_score)
    candidates = [
        c for c in result['candidates']
        if c['position'] == position.upper()
    ][:limit]

    return {
        'season': result['season'],
        'position': position.upper(),
        'candidates': candidates,
        'count': len(candidates),
        'data_available': result.get('data_available', True),
        'data_status': result.get('data_status', 'ok'),
        'reason': result.get('reason'),
    }


def _breakout_ranks(season: int) -> Dict[str, Dict]:
    """Rank the candidates the modal shows 'TE #2 · #14 overall' against.

    Ranks off the EXACT set the board renders -- get_breakout_candidates already
    pins a single as_of_date, applies the same exclusions, and sorts by
    (hit_probability, breakout_opportunity_score) desc -- so the modal rank and the
    on-page order can never diverge. (The old version ranked each player's latest
    row independently, which could pick rows from different dates and reorder two
    players relative to the board.)"""
    try:
        result = get_breakout_candidates(season, min_score=0.0, limit=None) or {}
        cands = result.get("candidates") or []
    except Exception:
        logger.warning("breakout_api: rank build failed for season %s", season, exc_info=True)
        return {}

    ranks: Dict[str, Dict] = {}
    n_overall = len(cands)
    for i, c in enumerate(cands, 1):  # already in board order
        ranks[str(c.get("player_id"))] = {"overall": i, "overall_total": n_overall}
    by_pos: Dict[str, List] = {}
    for c in cands:
        by_pos.setdefault((c.get("position") or "").upper(), []).append(c)
    for pos, prows in by_pos.items():
        for i, c in enumerate(prows, 1):  # board order preserved within position
            ranks.setdefault(str(c.get("player_id")), {}).update(
                {"pos": i, "pos_total": len(prows), "position": pos})
    return ranks


def get_breakout_candidate_detail(player_id: str, season: Optional[int] = None) -> Dict:
    """
    Get detailed breakout information for a specific player.

    Args:
        player_id: Player ID
        season: Season year (default: current)

    Returns:
        Detailed candidate dict with component details
    """
    if season is None:
        from dashboard_services.api import get_nfl_state
        nfl_state = get_nfl_state() or {}
        season = int(nfl_state.get('season', 2026))

    # In-season: serve weekly detail when a snapshot exists.
    if _weekly_breakout_available(season):
        detail = get_weekly_breakout_detail(player_id, season)
        surfaced_weeks = _surfaced_weeks_for(player_id, season)
        if not surfaced_weeks:
            return detail
        # A player surfaced in the latest completed week is a current
        # call: their latest row IS their breakout card.
        try:
            from data_building.breakout_engine.weekly_store import (
                list_completed_weeks)
            completed = [int(r["as_of_week"]) for r in
                         (list_completed_weeks(int(season)) or [])
                         if isinstance(r, dict) and r.get("as_of_week") is not None]
        except Exception:
            completed = []
        if completed and surfaced_weeks[-1] == max(completed):
            return detail
        # Otherwise the call that counts is the earliest one: serve
        # that week's stored card (with its grade), not a later
        # non-call row relabeled as a breakout.
        historical = get_historical_weekly_breakout_detail(
            player_id, season, surfaced_weeks[0])
        return historical if historical.get("available") else detail

    if not opportunity_data_ready(season):
        return {
            'error': UNAVAILABLE_BREAKOUT_REASON,
            'player_id': player_id,
            'season': season,
            'data_available': False,
            'data_status': 'unavailable',
        }

    query = """
        SELECT
            player_id,
            player_name,
            team,
            position,
            breakout_opportunity_score,
            opportunity_opened_score,
            competition_removed_score,
            competition_added_penalty,
            team_environment_score,
            player_readiness_score,
            role_trajectory_score,
            confidence_score,
            phase,
            directional_trend,
            key_reasons,
            recent_transactions_affecting_player,
            vacated_usage_summary,
            added_competition_summary,
            projected_role_tag,
            component_details,
            as_of_date,
            calculated_at,
            hit_probability,
            cumulative_ppr,
            peak_ppr,
            (component_details->'player_readiness'->>'age')::numeric as age,
            (component_details->'projections'->>'season1_ppr')::numeric as cd_season1_ppr,
            (component_details->'projections'->>'prev_ppr_ppg')::numeric as cd_prev_ppr_ppg
        FROM breakout_opportunity_scores
        WHERE player_id = %s
          AND season = %s
        ORDER BY as_of_date DESC, calculated_at DESC
        LIMIT 1
    """

    with get_conn() as conn:
        with conn.cursor() as cursor:
            cursor.execute(query, [player_id, season])
            row = cursor.fetchone()

    if not row:
        return {'error': 'Player not found', 'player_id': player_id, 'season': season}

    candidate = enrich_candidate_with_type(dict(row))

    # Enrich with PPG projection fields
    age_f = float(candidate.get('age') or 24)
    cum_ppr = float(candidate.get('cumulative_ppr') or 0)
    cd_s1 = candidate.pop('cd_season1_ppr', None)
    cd_prev = candidate.pop('cd_prev_ppr_ppg', None)
    if cd_s1 is not None:
        candidate['season1_ppr'] = float(cd_s1)
    elif cum_ppr:
        y2 = 1.15 if age_f < 23 else 1.05 if age_f < 26 else 0.95 if age_f < 29 else 0.78
        candidate['season1_ppr'] = round(cum_ppr / (1.0 + y2), 1)
    else:
        candidate['season1_ppr'] = None
    candidate['prev_ppr_ppg'] = float(cd_prev) if cd_prev is not None else None

    # Generate key_reasons on-the-fly if the DB column is empty (pre-pipeline records)
    if not candidate.get('key_reasons'):
        candidate['key_reasons'] = _generate_key_reasons_from_details(candidate)

    # Fill missing name / headshot from players_index
    try:
        from utils.utils import load_players_index
        players_index = load_players_index() or {}
        player_meta = players_index.get(str(player_id), {})
        if not candidate.get('player_name'):
            candidate['player_name'] = player_meta.get('full_name') or player_meta.get('name')
        candidate['espnHeadshot'] = _espn_headshot_from_meta(player_meta) or None
    except Exception:
        logger.warning("breakout_api: failed to enrich candidate %s with player index", player_id, exc_info=True)

    # Named + cohort peer comparison
    opp_score = float(candidate.get('opportunity_opened_score') or 0)
    prior_ppg = float(candidate.get('prev_ppr_ppg') or 0)
    candidate['peer_comparison'] = _get_peer_comparison(
        candidate.get('position', 'WR'), opp_score, prior_ppg,
        player_id=str(player_id),
    )

    # ── Model-driven fields for the reworked modal ────────────────────────────
    # Per-component contribution to the fitted hit-probability (what drove the %),
    # and this player's breakout rank among the season's candidates. Both degrade
    # gracefully: contributions is None when no model is committed (modal shows the
    # raw component bars instead), and rank is omitted if the query fails.
    try:
        from data_building.breakout_engine.multitask_predictions import (
            hit_probability_contributions,
        )
        feats = {
            "opportunity_opened_score":  float(candidate.get('opportunity_opened_score') or 0),
            "competition_removed_score": float(candidate.get('competition_removed_score') or 0),
            "team_environment_score":    float(candidate.get('team_environment_score') or 0),
            "player_readiness_score":    float(candidate.get('player_readiness_score') or 0),
            "role_trajectory_score":     float(candidate.get('role_trajectory_score') or 0),
            "confidence_score":          float(candidate.get('confidence_score') or 0),
        }
        candidate['hit_contributions'] = hit_probability_contributions(
            candidate.get('position', 'WR'), feats)
    except Exception:
        logger.warning("breakout_api: contributions failed for %s", player_id, exc_info=True)
        candidate['hit_contributions'] = None

    rank = _breakout_ranks(season).get(str(player_id))
    if rank:
        candidate['breakout_rank'] = rank

    candidate['breakout_blend'] = _breakout_blend(candidate)

    return candidate


def get_breakout_statistics(season: Optional[int] = None) -> Dict:
    """
    Get aggregate statistics for breakout candidates.

    Returns:
        {
            'season': int,
            'by_position': {...},
            'score_distribution': {...},
            'top_opportunity_situations': [...],
            'top_readiness_prospects': [...]
        }
    """
    if season is None:
        from dashboard_services.api import get_nfl_state
        nfl_state = get_nfl_state() or {}
        season = int(nfl_state.get('season', 2026))

    if not opportunity_data_ready(season):
        return {
            'season': season,
            'by_position': {},
            'score_distribution': {},
            'top_opportunity_situations': [],
            'top_readiness_prospects': [],
            'data_available': False,
            'data_status': 'unavailable',
            'reason': UNAVAILABLE_BREAKOUT_REASON,
        }

    # Get all candidates
    query = """
        SELECT DISTINCT ON (player_id)
            player_id,
            player_name,
            team,
            position,
            breakout_opportunity_score,
            opportunity_opened_score,
            player_readiness_score,
            confidence_score
        FROM breakout_opportunity_scores
        WHERE season = %s
        ORDER BY player_id, as_of_date DESC
    """

    with get_conn() as conn:
        with conn.cursor() as cursor:
            cursor.execute(query, [season])
            rows = cursor.fetchall()

    candidates = [dict(row) for row in rows]

    # Aggregate by position
    by_position = {}
    for pos in ['QB', 'RB', 'WR', 'TE']:
        pos_candidates = [c for c in candidates if c['position'] == pos]
        if not pos_candidates:
            continue

        scores = [float(c['breakout_opportunity_score']) for c in pos_candidates]
        by_position[pos] = {
            'count': len(pos_candidates),
            'avg_score': round(sum(scores) / len(scores), 2),
            'max_score': round(max(scores), 2),
            'min_score': round(min(scores), 2),
            'top_5': [
                {
                    'player_name': c['player_name'],
                    'team': c['team'],
                    'score': float(c['breakout_opportunity_score'])
                }
                for c in sorted(pos_candidates, key=lambda x: float(x['breakout_opportunity_score']), reverse=True)[:5]
            ]
        }

    # Top opportunity situations (high opportunity_opened_score)
    top_opp = sorted(
        [c for c in candidates if float(c.get('opportunity_opened_score', 0)) > 0],
        key=lambda x: float(x['opportunity_opened_score']),
        reverse=True
    )[:10]

    # Top readiness prospects (high readiness_score)
    top_ready = sorted(
        candidates,
        key=lambda x: float(x['player_readiness_score']),
        reverse=True
    )[:10]

    return {
        'season': season,
        'total_candidates': len(candidates),
        'by_position': by_position,
        'top_opportunity_situations': [
            {
                'player_name': c['player_name'],
                'position': c['position'],
                'team': c['team'],
                'opportunity_score': float(c['opportunity_opened_score']),
                'overall_score': float(c['breakout_opportunity_score'])
            }
            for c in top_opp
        ],
        'top_readiness_prospects': [
            {
                'player_name': c['player_name'],
                'position': c['position'],
                'team': c['team'],
                'readiness_score': float(c['player_readiness_score']),
                'overall_score': float(c['breakout_opportunity_score'])
            }
            for c in top_ready
        ]
    }


def get_roster_situation(team: str, season: Optional[int] = None) -> Dict:
    """
    Get roster changes and breakout candidates for a specific team.

    Args:
        team: Team abbreviation (e.g., 'CHI', 'KC')
        season: Season year

    Returns:
        {
            'team': str,
            'season': int,
            'departures': [...],
            'arrivals': [...],
            'breakout_candidates': [...],
            'vacated_opportunity': {...}
        }
    """
    if season is None:
        from dashboard_services.api import get_nfl_state
        nfl_state = get_nfl_state() or {}
        season = int(nfl_state.get('season', 2026))

    if not opportunity_data_ready(season):
        return {
            'team': team,
            'season': season,
            'departures': [],
            'arrivals': [],
            'vacated_opportunity_by_position': {},
            'breakout_candidates': [],
            'data_available': False,
            'data_status': 'unavailable',
            'reason': UNAVAILABLE_BREAKOUT_REASON,
        }

    # Get departures
    dep_query = """
        SELECT
            player_name,
            position,
            change_type,
            last_season_targets,
            last_season_carries,
            last_season_snap_share
        FROM roster_changes
        WHERE old_team = %s
          AND season = %s
          AND change_type IN ('free_agent', 'trade', 'cut', 'retirement')
        ORDER BY
            COALESCE(last_season_targets, 0) + COALESCE(last_season_carries, 0) DESC
    """

    # Get arrivals
    arr_query = """
        SELECT
            player_name,
            position,
            change_type,
            draft_metadata,
            last_season_targets,
            last_season_carries
        FROM roster_changes
        WHERE new_team = %s
          AND season = %s
          AND change_type IN ('free_agent', 'trade', 'draft')
        ORDER BY
            CASE
                WHEN change_type = 'draft' THEN COALESCE((draft_metadata->>'round')::int, 999)
                ELSE 999
            END,
            COALESCE(last_season_targets, 0) DESC
    """

    # Get vacated opportunity
    vac_query = """
        SELECT
            position,
            total_targets_vacated,
            total_carries_vacated,
            total_snap_share_vacated,
            departed_players
        FROM vacated_opportunity
        WHERE team = %s
          AND season = %s
    """

    # Get team breakout candidates
    cand_query = """
        SELECT DISTINCT ON (player_id)
            player_name,
            position,
            breakout_opportunity_score,
            opportunity_opened_score,
            player_readiness_score,
            key_reasons
        FROM breakout_opportunity_scores
        WHERE team = %s
          AND season = %s
        ORDER BY player_id, as_of_date DESC
    """

    with get_conn() as conn:
        with conn.cursor() as cursor:
            cursor.execute(dep_query, [team, season])
            departures = [dict(row) for row in cursor.fetchall()]

            cursor.execute(arr_query, [team, season])
            arrivals = [dict(row) for row in cursor.fetchall()]

            cursor.execute(vac_query, [team, season])
            vacated = [dict(row) for row in cursor.fetchall()]

            cursor.execute(cand_query, [team, season])
            candidates = [enrich_candidate_with_type(dict(row)) for row in cursor.fetchall()]

    return {
        'team': team,
        'season': season,
        'departures': departures,
        'arrivals': arrivals,
        'vacated_opportunity_by_position': {v['position']: v for v in vacated},
        'breakout_candidates': sorted(
            candidates,
            key=lambda x: float(x['breakout_opportunity_score']),
            reverse=True
        )
    }


# =============================================================================
# FLASK BLUEPRINT ROUTES
# =============================================================================

def _resolve_bo_season(requested: Optional[int]) -> Optional[int]:
    """Return the latest season for which breakout data exists, unless the
    caller explicitly requests a season that is >= that value (e.g. querying
    future projections during an active season).  This prevents the stale-data
    bug where a 2025 Sleeper league passes season=2025 but all fresh breakout
    rows live under season=2026."""
    try:
        with get_conn() as _c:
            with _c.cursor() as _cur:
                _cur.execute("SELECT MAX(season) FROM breakout_opportunity_scores")
                _row = _cur.fetchone()
                # dict_row: MAX(season) is {"max": ...}; the old _row[0] fallback
                # would KeyError when the table is empty.
                latest = int((_row or {}).get("max") or 0)
    except Exception:
        latest = 0
    if not latest:
        return requested  # can't determine - pass through as-is
    if requested is None or requested < latest:
        return latest
    return requested


def aligned_breakout_scores(player_ids, requested_season: Optional[int] = None) -> Dict[str, float]:
    """Breakout scores for the given players that MATCH the Breakout Engine page.

    A waiver 'Breakout' tag should mean the player is actually shown on the
    Breakout page. So this reproduces the page's *displayed set* exactly rather
    than just any lingering score: current snapshot only (latest as_of_date),
    the same score floor, the same exclusion rule (engine_breakout_excluded),
    and the same top-N cap. A player ranked below the cap (or whose only score
    is from an older snapshot) is therefore no longer tagged. Returns the score
    for each requested player that lands in that set; {} on any error.
    """
    out: Dict[str, float] = {}
    pids = {str(p) for p in (player_ids or []) if p}
    if not pids:
        return out
    try:
        board = get_breakout_board_candidates(requested_season)
        for candidate in board.get("candidates", []):
            pid = str(candidate.get("player_id"))
            if pid in pids:
                score = (candidate.get("breakout_score") if candidate.get("weekly")
                         else candidate.get("breakout_opportunity_score"))
                out[pid] = float(score or 0)
    except Exception:
        logger.debug("aligned_breakout_scores failed", exc_info=True)
    return out


# =============================================================================
# TRACK RECORD + FORECAST OUTLOOK (breakout page sidebar)
# =============================================================================

WEEKLY_HIT_DEFINITION = (
    "A weekly hit means the player kept the bigger role and gained at "
    "least 2 PPR points per game over the 3 weeks after the call."
)
SEASON_HIT_DEFINITION = (
    "A season hit means the player beat his own prior season per game "
    "scoring by at least 15 percent. With no real prior season to beat, "
    "the bar is 10 PPR points per game."
)
TRACK_RECORD_PENDING_TEXT = "Still grading, not enough finished calls yet"


def _phase_label(phase: object) -> str:
    return str(phase or "unknown").replace("_", " ").title()


def _forecast_outlook(board: Dict) -> Dict:
    """Aggregate the board's per-call forecasts into band counts plus the
    top Tracking to hit calls. Forecasts only: nothing here reads grades,
    and nothing here is ever merged into a hit rate."""
    from data_building.breakout_engine import forecasts as _forecasts

    outlook: Dict[str, Dict] = {}
    for kind in ("weekly", "preseason"):
        outlook[kind] = {
            "counts": {
                _forecasts.BAND_TRACKING_HIT: 0,
                _forecasts.BAND_BORDERLINE: 0,
                _forecasts.BAND_TRACKING_MISS: 0,
            },
            "open_calls": 0,
            "pending_calls": 0,
            "pending_no_games": 0,
            "pending_no_baseline": 0,
            "top_tracking_hit": [],
        }
    top: Dict[str, List] = {"weekly": [], "preseason": []}
    for candidate in (board or {}).get("candidates", []):
        forecast = candidate.get("forecast")
        if not isinstance(forecast, dict):
            continue
        kind = forecast.get("kind")
        if kind not in outlook:
            continue
        bucket = outlook[kind]
        band = forecast.get("band")
        if band in bucket["counts"]:
            bucket["counts"][band] += 1
            bucket["open_calls"] += 1
        else:
            bucket["pending_calls"] += 1
            # Bandless calls split by why: no outcome games yet vs no
            # baseline to measure against. The rail prints a separate,
            # honest line for each instead of calling both "no games".
            if forecast.get("state") == "no_baseline":
                bucket["pending_no_baseline"] += 1
            elif forecast.get("state") == "no_games":
                bucket["pending_no_games"] += 1
        # Top list is live-board-only by design: reconstructed (backtest)
        # calls still count toward the band counts above, but the named
        # top entries show only calls on the current live boards.
        if (band == _forecasts.BAND_TRACKING_HIT
                and not candidate.get("reconstructed")):
            score = candidate.get("breakout_score")
            if score is None:
                score = candidate.get("breakout_opportunity_score")
            entry = {
                "player_id": str(candidate.get("player_id") or ""),
                "player_name": candidate.get("player_name"),
                "band": band,
                "band_label": forecast.get("band_label"),
                "basis": forecast.get("basis"),
                "group_label": (
                    candidate.get("classification_label") if kind == "weekly"
                    # The board is called the preseason board everywhere in
                    # the rail; the raw phase name ("Offseason") reads like
                    # the player's current status, so label it Preseason.
                    else "Preseason"),
            }
            top[kind].append((float(score or 0), entry))
    for kind in ("weekly", "preseason"):
        ranked = sorted(top[kind], key=lambda item: item[0], reverse=True)
        outlook[kind]["top_tracking_hit"] = [
            entry for _score, entry in ranked[:_forecasts.TOP_FORECAST_LIMIT]
        ]
    return outlook


def _still_tracking_by_week(board: Dict) -> List[Dict]:
    """Open (ungraded) calls grouped by call week, newest first.

    Only actual breakout calls appear here: watchlist/monitored
    classifications are excluded, matching the hits/misses filter. Each
    week carries its call count and the share of its calls currently
    tracking to hit (None when no call in the week has a band yet).
    """
    from data_building.breakout_engine import forecasts as _forecasts

    by_week: Dict[int, List[Dict]] = {}
    for candidate in (board or {}).get("candidates", []):
        classification = str(candidate.get("classification") or "")
        if classification in ("watchlist", "monitored"):
            continue
        forecast = candidate.get("forecast")
        if not isinstance(forecast, dict):
            continue
        try:
            wk = int(forecast.get("call_week") or candidate.get("call_week") or 0)
        except (TypeError, ValueError):
            continue
        if wk <= 0:
            continue
        by_week.setdefault(wk, []).append(forecast)

    out = []
    for wk in sorted(by_week, reverse=True):
        forecasts = by_week[wk]
        banded = [f for f in forecasts if f.get("band")]
        tracking_hit = sum(
            1 for f in banded if f.get("band") == _forecasts.BAND_TRACKING_HIT)
        out.append({
            "week": wk,
            "calls": len(forecasts),
            "banded_calls": len(banded),
            "tracking_to_hit": tracking_hit,
            "tracking_to_hit_rate": (
                round(tracking_hit / len(banded), 4) if banded else None),
        })
    return out


def _mature_ungraded_tracking_rows(season, completed_weeks, by_week,
                                   still_tracking):
    """Still-tracking rows for mature weeks whose grades have not landed.

    A weekly call's forecast is read-time and stops the moment the call
    matures: once the metrics carry its full 3-week outcome window,
    ``weekly_forecast`` returns None, so the week's board candidates
    arrive forecast-less and :func:`_still_tracking_by_week` skips them.
    The grade rows that would move the week into ``by_week`` are only
    written by the grader on the next snapshot/engine run. Between the
    window closing in the metrics and that run, the week is in neither
    list and vanishes from the rail. Weeks in that gap stay visible here
    with their canonical surfaced-call count and no rate (None renders
    as 'n/a', the same as a week with no banded forecasts).

    Only completed weeks that are mature, have at least one surfaced
    call (``weekly_grading.surfaced_player_ids_by_week``, the canonical
    definition), and appear in neither ``by_week`` nor ``still_tracking``
    qualify; a week already in ``by_week`` renders from its grade rows
    even when every row is ungraded/injured. Fails soft to []: any
    lookup error leaves the payload exactly as computed without it.
    """
    try:
        def _week_set(entries):
            weeks = set()
            for entry in entries or []:
                try:
                    weeks.add(int(entry.get("week")))
                except (TypeError, ValueError, AttributeError):
                    continue
            return weeks

        seen = _week_set(by_week) | _week_set(still_tracking)
        gap_weeks = []
        for row in completed_weeks or []:
            try:
                wk = int(row.get("as_of_week"))
            except (TypeError, ValueError, AttributeError):
                continue
            if wk <= 0 or wk in seen or wk in gap_weeks:
                continue
            gap_weeks.append(wk)
        if not gap_weeks:
            return []
        from data_building.breakout_engine import weekly_grading as _wg

        through = _wg.default_through_week(season)
        if through is None:
            return []
        surfaced_by_week = _wg.surfaced_player_ids_by_week(int(season)) or {}
        out = []
        for wk in gap_weeks:
            if not _wg.is_mature(wk, through):
                continue
            calls = len(surfaced_by_week.get(wk) or set())
            if calls < 1:
                continue
            out.append({
                "week": wk,
                "calls": calls,
                "banded_calls": 0,
                "tracking_to_hit": 0,
                "tracking_to_hit_rate": None,
            })
        return sorted(out, key=lambda entry: entry["week"], reverse=True)
    except Exception:
        logger.warning(
            "breakout track record: mature-ungraded week lookup failed",
            exc_info=True)
        return []


def _merged_board_candidates(*boards: Dict) -> Dict:
    """One candidate list across boards, deduped per (player, forecast
    kind); the first board to carry a key wins it. The default board IS
    the preseason board out of season, so the same call can arrive
    twice; forecast kinds are disjoint per board, so a call is never
    double counted. The live board is merged ahead of the reconstructed
    candidates for the same reason: a live call always outranks a
    reconstruction of the same player."""
    merged: List[Dict] = []
    seen = set()
    for board in boards:
        for candidate in (board or {}).get("candidates", []):
            forecast = candidate.get("forecast")
            kind = forecast.get("kind") if isinstance(forecast, dict) else None
            key = (str(candidate.get("player_id") or ""), kind)
            if key in seen:
                continue
            seen.add(key)
            merged.append(candidate)
    return {"candidates": merged}


def _reconstructed_outlook_candidates(season: int) -> List[Dict]:
    """Synthetic forecast candidates from the reconstructed weeks' open
    calls, shaped like board candidates so the outlook merge pools them
    with the live board's calls into the one weekly outlook.

    Each reconstructed week's stored calls are capped at the board limit
    inside weekly_backtest_forecasts. The merge in
    get_breakout_track_record places these candidates AFTER the boards,
    so under its first-wins dedupe a live board call for the same player
    always beats the reconstruction; top list entries that survive from a
    reconstruction keep their reconstructed flag and call week, so the
    rail can tag them. Fails soft to an empty list.
    """
    from data_building.breakout_engine import forecasts as _forecasts

    try:
        _weeks, views = _forecasts.weekly_backtest_forecasts(
            season, limit=BREAKOUT_BOARD_LIMIT)
    except Exception:
        logger.warning(
            "breakout track record: reconstructed outlook failed",
            exc_info=True)
        return []
    candidates = []
    for view in views.values():
        classification = str(view.get("classification") or "")
        candidates.append({
            "player_id": view.get("player_id"),
            "player_name": view.get("player_name"),
            "classification": classification,
            "classification_label": _WEEKLY_CLASS_LABELS.get(
                classification, classification.title() or "Unknown"),
            "breakout_score": view.get("breakout_score"),
            "reconstructed": True,
            "call_week": view.get("call_week"),
            "forecast": view.get("forecast"),
        })
    return candidates


def _compute_breakout_track_record(requested_season: Optional[int] = None) -> Dict:
    """Sidebar payload for the breakout page.

    Track record (finished grades only): weekly hit rates per
    classification for the current scoring version, season to date, plus
    hit rates by breakout-score band and confidence band over the same
    pooled weekly calls, plus the season engine's hit rates by phase
    once its grades table exists.
    Weekly grades pool live and reconstructed calls into one record.
    Forecast outlook: band counts over the open calls, with the
    reconstructed weeks' open calls pooled into the weekly counts (a
    live board call wins per player), kept strictly separate from the
    grade-based rates. Plus the biggest graded hits and misses so far.
    """
    from data_building.breakout_engine import forecasts as _forecasts
    from data_building.breakout_engine.weekly_grading import MIN_SUMMARY_SAMPLE

    season = _resolve_bo_season(requested_season)
    payload: Dict[str, Any] = {
        "season": season,
        "pending_text": TRACK_RECORD_PENDING_TEXT,
        "weekly": {
            "available": False,
            "scoring_version": None,
            "min_sample": MIN_SUMMARY_SAMPLE,
            "overall": None,
            "groups": [],
            "score_bands": [],
            "confidence_bands": [],
            "definition": WEEKLY_HIT_DEFINITION,
        },
        "season_engine": {
            "available": False,
            "overall": None,
            "groups": [],
            "definition": SEASON_HIT_DEFINITION,
        },
        "outlook": _forecast_outlook({}),
        "hits": [],
        "misses": [],
        "by_week": [],
        "still_tracking": [],
    }
    if not season:
        return payload

    weekly_tr = _forecasts.weekly_track_record(season)

    def _with_class_label(entry: Dict) -> Dict:
        out = dict(entry)
        key = str(out.get("classification") or "")
        out["label"] = _WEEKLY_CLASS_LABELS.get(key, key.title() or "Unknown")
        return out

    payload["weekly"] = {
        "available": True,
        "scoring_version": weekly_tr["scoring_version"],
        "min_sample": weekly_tr["min_sample"],
        "overall": weekly_tr["overall"],
        "groups": [_with_class_label(g) for g in weekly_tr["groups"]],
        "score_bands": weekly_tr.get("score_bands") or [],
        "confidence_bands": weekly_tr.get("confidence_bands") or [],
        "definition": WEEKLY_HIT_DEFINITION,
    }
    payload["hits"] = [_with_class_label(h) for h in weekly_tr["hits"]]
    payload["misses"] = [_with_class_label(m) for m in weekly_tr["misses"]]
    payload["by_week"] = weekly_tr.get("by_week") or []

    season_tr = _forecasts.season_track_record(season)
    payload["season_engine"] = {
        "available": season_tr["available"],
        "overall": season_tr["overall"],
        "groups": [
            {**g, "label": _phase_label(g.get("phase"))}
            for g in season_tr["groups"]
        ],
        "definition": SEASON_HIT_DEFINITION,
    }

    try:
        board = get_breakout_board_candidates(
            season, BREAKOUT_BOARD_MIN_SCORE, BREAKOUT_BOARD_LIMIT)
    except Exception:
        logger.warning("breakout track record: board load failed", exc_info=True)
        board = {}
    # Preseason forecasts attach only when the loaded board IS the
    # preseason board, but in season the default board is the weekly one,
    # so the outlook would never see the preseason calls. Load that board
    # explicitly too and aggregate over both; each load fails soft on its
    # own, and the merge dedupes the out-of-season overlap. Both loads use
    # the same top-N cap the boards surface, so the outlook counts exactly
    # the candidates the page displays, not every stored call.
    try:
        preseason_board = get_breakout_board_candidates(
            season, BREAKOUT_BOARD_MIN_SCORE, BREAKOUT_BOARD_LIMIT,
            week="preseason")
    except Exception:
        logger.warning(
            "breakout track record: preseason board load failed", exc_info=True)
        preseason_board = {}
    # Open calls from earlier completed weeks pool in too, each loaded
    # through the same board pipeline. Without this, a live week whose
    # grading window has not finished yet (too old to be the current
    # board, too young to have grades) vanished from Still Tracking
    # entirely. The current board's own week is skipped: it is already
    # in the merge, and the first-wins dedupe would drop the duplicate
    # anyway. Each week fails soft on its own.
    historical_boards = []
    try:
        from data_building.breakout_engine.weekly_store import (
            list_completed_weeks)
        _completed_weeks = list_completed_weeks(season) or []
    except Exception:
        logger.warning(
            "breakout track record: completed-weeks lookup failed",
            exc_info=True)
        _completed_weeks = []
    _current_week = board.get("as_of_week") if isinstance(board, dict) else None
    # Maturity trim: only unmatured weeks' boards can contribute to the
    # merged pool. Both consumers of the merge (_forecast_outlook and
    # _still_tracking_by_week) count only candidates carrying a forecast,
    # and forecasts exist only for unmatured calls: the forecast builder
    # skips calls where weekly_grading.is_mature(call_week, through) is
    # true, and a mature call's own forecast is None. A fully matured
    # week's board therefore contributes zero, so loading it is pure
    # cost (this loop was the track record's cold-build bottleneck).
    # Mature-but-ungraded weeks stay visible via
    # _mature_ungraded_tracking_rows below, which reads the completed
    # weeks list, not the boards, so skipping them here changes nothing.
    # Fail-safe: when the through week cannot be determined (None or the
    # lookup raises), fall back to loading every week, exactly the old
    # behavior, rather than risk altering the payload.
    _wg_trim = None
    _through_week = None
    try:
        from data_building.breakout_engine import weekly_grading as _wg_trim
        _through_week = _wg_trim.default_through_week(season)
    except Exception:
        logger.warning(
            "breakout track record: through-week lookup failed; "
            "loading every completed week's board", exc_info=True)
        _wg_trim = None
        _through_week = None
    for _week_row in _completed_weeks:
        try:
            _week_int = int(_week_row.get("as_of_week"))
        except (TypeError, ValueError, AttributeError):
            continue
        if _current_week is not None:
            try:
                if _week_int == int(_current_week):
                    continue
            except (TypeError, ValueError):
                pass
        if _through_week is not None and _wg_trim is not None:
            try:
                if _wg_trim.is_mature(_week_int, int(_through_week)):
                    continue
            except (TypeError, ValueError):
                pass
        try:
            historical_boards.append(get_breakout_board_candidates(
                season, BREAKOUT_BOARD_MIN_SCORE, BREAKOUT_BOARD_LIMIT,
                week=_week_int))
        except Exception:
            logger.warning(
                "breakout track record: week %s board load failed",
                _week_int, exc_info=True)
    # The reconstructed weeks' open calls pool into the weekly outlook:
    # their synthetic candidates merge AFTER the boards, so under the
    # first-wins dedupe the live board's call for the same player always
    # beats the reconstruction. The pooled set is the live board's top 15
    # plus each reconstructed week's top 15; it is not re-capped whole.
    _merged = _merged_board_candidates(
        board, preseason_board, *historical_boards,
        {"candidates": _reconstructed_outlook_candidates(season)})
    payload["outlook"] = _forecast_outlook(_merged)
    # Still tracking: open calls by week, watchlist/monitored excluded,
    # matching the hits/misses filter. Only actual breakout calls appear.
    payload["still_tracking"] = _still_tracking_by_week(_merged)
    # A week whose outcome window has closed in the metrics data but
    # whose grades the grader has not written yet has no forecast (so it
    # is missing above) and no grade rows (so it is missing from
    # by_week): keep it visible in Still Tracking with no rate until its
    # grades land and by_week takes over. The payload watermark covers
    # grade writes, so the cached entry cannot outlive the grades.
    _gap_rows = _mature_ungraded_tracking_rows(
        season, _completed_weeks, payload["by_week"],
        payload["still_tracking"])
    if _gap_rows:
        payload["still_tracking"] = sorted(
            payload["still_tracking"] + _gap_rows,
            key=lambda entry: int(entry.get("week") or 0), reverse=True)
    return payload


def get_breakout_track_record(requested_season: Optional[int] = None) -> Dict:
    """Sidebar payload for the breakout page (see
    :func:`_compute_breakout_track_record` for the payload contract).

    Served from the in-process read cache while the season's data
    watermark is unchanged: a repeat view costs one light watermark query
    instead of the full board-per-week plus grades plus forecasts build.
    """
    season = _resolve_bo_season(requested_season)
    if season is None:
        return _compute_breakout_track_record(requested_season)
    watermark = _breakout_data_watermark(season)
    if watermark is None:
        return _compute_breakout_track_record(requested_season)
    cached = _breakout_cache_lookup(
        _breakout_track_record_cache, season, watermark)
    if cached is not None:
        return cached
    shared = _breakout_shared_lookup("track", season, watermark)
    if shared is not None:
        _breakout_cache_store(
            _breakout_track_record_cache, season, watermark, shared)
        return shared
    payload = _compute_breakout_track_record(requested_season)
    _breakout_cache_store(
        _breakout_track_record_cache, season, watermark, payload)
    _breakout_shared_store("track", season, watermark, payload)
    return payload


@breakout_bp.route('/candidates')
def candidates():
    """Get breakout candidates. Non-premium users receive a 3-candidate preview."""
    from flask import session
    from dashboard_services.subscriptions import has_premium_for_viewer
    requested_season = request.args.get('season', type=int)
    min_score = request.args.get('min_score', default=BREAKOUT_BOARD_MIN_SCORE, type=float)
    limit = request.args.get('limit', default=BREAKOUT_BOARD_LIMIT, type=int)
    league_id = request.args.get('league_id')
    platform = request.args.get('platform', 'sleeper')
    week = request.args.get('week')
    # Product analytics: breakout board viewed.
    from dashboard_services import analytics as _analytics
    _analytics.track_event(
        _analytics.EVENT_BREAKOUT_VIEWED,
        account_id=_analytics.account_id_from_session(),
        session_id=_analytics.ensure_anon_session_id(),
        path="/api/breakout/candidates",
        props={"platform": platform, "season": requested_season, "week": week},
    )
    has_premium = has_premium_for_viewer(
        session.get('viewer_username'), session.get('viewer_user_id'),
        league_id, platform, requested_season,
    )
    if not has_premium:
        all_result = get_breakout_board_candidates(requested_season, min_score, limit, week=week)
        all_cands = all_result.get('candidates', [])
        preview = dict(all_result)
        preview['candidates'] = all_cands[:3]
        preview['locked_count'] = max(0, len(all_cands) - 3)
        return jsonify(preview)
    return jsonify(get_breakout_board_candidates(requested_season, min_score, limit or None, week=week))


@breakout_bp.route('/weeks')
def weeks():
    """Week options for the breakout week selector.

    Always includes "preseason" (the offseason opportunity board), plus one
    entry per completed weekly snapshot for the season.
    """
    requested_season = request.args.get('season', type=int)
    return jsonify(list_breakout_weeks(requested_season))


@breakout_bp.route('/track-record')
def track_record():
    """Sidebar aggregate for the breakout page: the grade-based track
    record, the live forecast outlook over open calls, and the biggest
    graded hits and misses."""
    requested_season = request.args.get('season', type=int)
    return jsonify(get_breakout_track_record(requested_season))


@breakout_bp.route('/candidates/<position>')
@premium_required
def candidates_by_position(position):
    """Get breakout candidates by position."""
    season = _resolve_bo_season(request.args.get('season', type=int))
    min_score = request.args.get('min_score', default=0.0, type=float)
    limit = request.args.get('limit', default=50, type=int)
    return jsonify(get_breakout_candidates_by_position(position, season, min_score, limit))


@breakout_bp.route('/player/<player_id>')
def player_detail(player_id):
    """Get player detail plus authoritative main-board membership.

    Membership is safe to expose to every signed-in page so the modal can gate
    its tab without waiting for the global indicator list.  The premium detail
    remains protected and is omitted for viewers without access.
    """
    from flask import session
    from dashboard_services.subscriptions import has_premium_for_viewer
    requested_season = request.args.get('season', type=int)
    league_id = request.args.get('league_id')
    platform = request.args.get('platform', 'sleeper')
    eligible, board = breakout_board_membership(player_id, requested_season)
    # Any-week call history: a player surfaced in an earlier week keeps
    # their Breakout tab (and their card from that week) after they roll
    # off the current board. Only checked when not currently eligible,
    # so current-board players pay nothing extra.
    history = None
    if not eligible:
        history = breakout_call_history(player_id, board.get('season'))
    membership = {
        'player_id': str(player_id),
        'season': board.get('season'),
        'board_eligible': eligible,
        'has_breakout_call': bool(eligible or history),
        'breakout_call': history,
        'data_available': board.get('data_available', True),
    }
    try:
        is_premium = has_premium_for_viewer(
            session.get('viewer_username'), session.get('viewer_user_id'),
            league_id, platform, requested_season,
        )
    except Exception:
        logger.warning("breakout_api: premium check failed for %s", player_id, exc_info=True)
        is_premium = False
    if not is_premium:
        return jsonify(membership)
    # Premium detail is best-effort: if it fails, still return the authoritative
    # membership so the modal gates its tab correctly rather than erroring out.
    try:
        detail = get_breakout_candidate_detail(player_id, board.get('season'))
        detail.update(membership)
        return jsonify(detail)
    except Exception:
        logger.warning("breakout_api: candidate detail failed for %s", player_id, exc_info=True)
        return jsonify(membership)



@breakout_bp.route('/team/<team>')
@premium_required
def team_roster_situation(team):
    """Get team roster situation and breakout candidates."""
    season = request.args.get('season', type=int)
    return jsonify(get_roster_situation(team.upper(), season))


# =============================================================================
# REGISTRATION FUNCTION
# =============================================================================

def register_breakout_routes(app):
    """Register breakout API Blueprint with Flask app."""
    app.register_blueprint(breakout_bp)
    return app
