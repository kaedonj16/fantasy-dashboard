"""Consolidated utils module: start_sit.

start/sit inputs, scoring, game conditions, QB situation

Merged from: utils/start_sit_context.py, utils/start_sit_score.py, utils/game_conditions.py, utils/qb_situation.py.
Old import paths keep working via compatibility shims.
"""
from __future__ import annotations
from __future__ import annotations
from __future__ import annotations
from __future__ import annotations


# ======================================================================
# From utils/start_sit_context.py
# ======================================================================

"""Pure adapters from existing weekly/team caches into Start/Sit inputs."""

from statistics import mean, pstdev

from utils.nfl import normalize_nfl_team

# Display-only absence notes (teammate / opponent injuries). These never feed
# the start/sit score: Sleeper's projections already redistribute opportunity
# when a teammate is out, so scoring them again would double-count.
_ABSENCE_SKILL_POS = ("QB", "RB", "WR", "TE")
_ABSENCE_DEF_POS = ("DL", "DE", "DT", "NT", "EDGE", "LB", "OLB", "ILB", "MLB",
                    "DB", "CB", "S", "FS", "SS")
# Sleeper gives offensive linemen no depth data at all (depth_chart_order is
# None for starters and practice-squadders alike), so "starting" linemen are
# identified by snap share instead (see starting_lineman_pids).
_OL_POSITIONS = frozenset({"OL", "T", "G", "C", "OT", "OG"})
_ABSENCE_STATUSES = frozenset({"IR", "PUP", "NFI", "SUSP", "SUS", "OUT",
                               "DOUBTFUL", "NA"})
_ABSENCE_STATUS_LABEL = {
    "OUT": "Out", "DOUBTFUL": "Doubtful", "IR": "IR", "PUP": "PUP",
    "NFI": "NFI", "SUSP": "Suspended", "SUS": "Suspended", "NA": "Out",
}


def _absence_entry(pid: str, p: dict, *, productive: bool = False,
                   starting_lineman: bool = False) -> dict | None:
    """One display note for a seriously-hurt player, or None when not notable."""
    if not isinstance(p, dict):
        return None
    status = str(p.get("injury_status") or p.get("status") or "").strip().upper()
    if status not in _ABSENCE_STATUSES:
        return None
    pos = str(p.get("position") or p.get("pos") or "").strip().upper()
    name = str(p.get("full_name") or p.get("name") or "").strip()
    if not name:
        return None
    body = str(p.get("injury_body_part") or "").strip()
    label = _ABSENCE_STATUS_LABEL.get(status, status.title())
    if pos in _OL_POSITIONS:
        # The "OL · " tag rides inside the parenthetical so the existing
        # renderers (which split the text at " (") show it in the muted
        # status part: "Tyler Smith (OL · IR, Thumb)".
        text = f"{name} (OL · {label}{', ' + body if body else ''})"
    else:
        text = f"{name} ({label}{', ' + body if body else ''})"
    try:
        order = p.get("depth_chart_order")
        order = float(order) if order is not None else None
    except (TypeError, ValueError):
        order = None
    # Importance gate: only absences a viewer would actually care about.
    # Skill positions: a proven producer (pooled weekly points) always counts;
    # otherwise depth order must say starter/immediate backup. Depth order for
    # skill spots is polluted by the injury itself (a hurt starter slides
    # down), which is why the production signal exists. QBs are stricter:
    # only the starter matters. Defense depth order is per-slot and clean
    # (deep/IR players are None), so starter-or-backup is the whole test and
    # production never applies.
    if pos in _ABSENCE_SKILL_POS:
        if not productive:
            if pos == "QB":
                if order != 1:
                    return None
            elif order is None or order > 2:
                return None
    elif pos in _ABSENCE_DEF_POS:
        if order is None or order > 2:
            return None
    elif pos in _OL_POSITIONS:
        # No depth signal exists for linemen; only a snap-share-identified
        # starter counts (callers pass the set via build_absence_index).
        if not starting_lineman:
            return None
    return {"pid": str(pid), "name": name, "pos": pos, "status": status,
            "text": text, "depth_order": order}


def productive_pids_from_weekly_points(*weekly_maps, min_games: int = 4,
                                       min_ppg: float = 6.0) -> set:
    """Player ids with a real production track record, pooled across seasons.

    Each map is ``{pid: [weekly fantasy points]}`` (one entry per game with a
    stat line). A player qualifies with at least ``min_games`` pooled games
    averaging at least ``min_ppg``. Pure and defensive: junk input is skipped,
    never raised on.
    """
    pooled: dict = {}
    for weekly in weekly_maps:
        if not isinstance(weekly, dict):
            continue
        for pid, pts in weekly.items():
            if not isinstance(pts, (list, tuple)):
                continue
            try:
                vals = [float(v) for v in pts]
            except (TypeError, ValueError):
                continue
            if vals:
                pooled.setdefault(str(pid), []).extend(vals)
    out = set()
    for pid, vals in pooled.items():
        if len(vals) >= min_games and sum(vals) / len(vals) >= min_ppg:
            out.add(pid)
    return out


def starting_lineman_pids(snap_totals, positions_by_pid, *,
                          min_games: int = 2, min_share: float = 0.5) -> set:
    """Ids of starting offensive linemen, identified by snap share.

    ``snap_totals`` is a list of per-season maps
    ``{pid: (off_snaps, team_snaps, games)}`` pooled across seasons;
    ``positions_by_pid`` maps pid -> Sleeper position. A lineman qualifies
    with at least ``min_games`` pooled games and a pooled offensive snap
    share of at least ``min_share`` (healthy starters sit near 100%, and
    hurt/backup linemen have no snap line at all). Sleeper carries no depth
    data for linemen, so this is the only "starting" signal. Pure and
    defensive: junk input is skipped, never raised on.
    """
    pooled: dict = {}
    if isinstance(snap_totals, (list, tuple)):
        for season_map in snap_totals:
            if not isinstance(season_map, dict):
                continue
            for pid, totals in season_map.items():
                if not isinstance(totals, (list, tuple)) or len(totals) < 3:
                    continue
                try:
                    off, team_snaps, games = (float(totals[0]),
                                              float(totals[1]),
                                              float(totals[2]))
                except (TypeError, ValueError):
                    continue
                acc = pooled.setdefault(str(pid), [0.0, 0.0, 0.0])
                acc[0] += off
                acc[1] += team_snaps
                acc[2] += games
    positions = positions_by_pid if isinstance(positions_by_pid, dict) else {}
    out = set()
    for pid, (off, team_snaps, games) in pooled.items():
        if games < min_games or team_snaps <= 0:
            continue
        if off / team_snaps < min_share:
            continue
        pos = str(positions.get(pid) or "").strip().upper()
        if pos in _OL_POSITIONS:
            out.add(pid)
    return out


def build_absence_index(full_players: dict, *, productive_pids=None,
                        starting_linemen=None) -> dict:
    """Precompute per-team serious-injury lists from a Sleeper players map.

    Returns ``{TEAM: {"skill": [...], "defense": [...], "line": [...]}}``
    where each entry is the ``_absence_entry`` dict above. One pass over the
    map so per-row lookups stay cheap. ``productive_pids`` (ids from
    ``productive_pids_from_weekly_points``) lets a proven producer count as
    notable even when his depth-chart order slid because of the injury.
    ``starting_linemen`` (ids from ``starting_lineman_pids``) is the only
    way an offensive lineman counts: Sleeper gives linemen no depth data.
    """
    productive_ids = {str(pid) for pid in productive_pids} if productive_pids else set()
    lineman_ids = {str(pid) for pid in starting_linemen} if starting_linemen else set()
    index: dict = {}
    for pid, p in (full_players or {}).items():
        if not isinstance(p, dict):
            continue
        team = str(p.get("team") or "").strip().upper()
        if not team:
            continue
        entry = _absence_entry(pid, p, productive=str(pid) in productive_ids,
                               starting_lineman=str(pid) in lineman_ids)
        if entry is None:
            continue
        bucket = index.setdefault(team, {"skill": [], "defense": [], "line": []})
        if entry["pos"] in _ABSENCE_SKILL_POS:
            bucket["skill"].append(entry)
        elif entry["pos"] in _ABSENCE_DEF_POS:
            bucket["defense"].append(entry)
        elif entry["pos"] in _OL_POSITIONS:
            bucket["line"].append(entry)
    return index


def absence_notes(index: dict, team: str, opponent: str, *,
                  exclude_pid: str | None = None, max_defense: int = 3,
                  max_teammates: int = 4, max_linemen: int = 2) -> dict:
    """Display-only absence notes for one player's game.

    ``teammates``: seriously-hurt skill-position teammates (QB/RB/WR/TE),
    excluding the player themselves, capped at ``max_teammates``; then
    seriously-hurt starting offensive linemen (snap-share identified),
    sorted by name under their own ``max_linemen`` cap so they never
    consume skill slots. ``opponents``: seriously-hurt defenders on the
    opposing team, capped at ``max_defense`` so the note never gets noisy.
    Empty lists when nothing is notable.
    """
    team = str(team or "").strip().upper()
    opponent = str(opponent or "").strip().upper()
    exclude = str(exclude_pid) if exclude_pid is not None else None

    def _sort_key(e: dict):
        order = e.get("depth_order")
        return (order is None, order if order is not None else 0.0,
                e.get("name") or "")

    teammates = []
    if team:
        for e in sorted((index or {}).get(team, {}).get("skill", []),
                        key=_sort_key):
            if exclude is not None and e.get("pid") == exclude:
                continue
            teammates.append(e)
        teammates = teammates[:max(0, int(max_teammates))]
        linemen = []
        for e in sorted((index or {}).get(team, {}).get("line", []) or [],
                        key=lambda e: e.get("name") or ""):
            if exclude is not None and e.get("pid") == exclude:
                continue
            linemen.append(e)
        teammates = teammates + linemen[:max(0, int(max_linemen))]
    opponents = []
    if opponent:
        for e in sorted((index or {}).get(opponent, {}).get("defense", []),
                        key=_sort_key)[:max(0, int(max_defense))]:
            opponents.append(e)
    return {"teammates": teammates, "opponents": opponents}


def expected_plays_context(team_rows: dict, team: str, opponent: str, nfl_avg) -> dict:
    """Blend actual offense plays with opponent plays faced; no invented pace."""
    team = normalize_nfl_team(team)
    opponent = normalize_nfl_team(opponent)
    try:
        avg = float(nfl_avg)
    except (TypeError, ValueError):
        return {}
    own = (team_rows or {}).get(team) or {}
    opp = (team_rows or {}).get(opponent) or {}
    try:
        offense = float(own["off_plays_pg"])
        allowed = float(opp.get("plays_faced_l4_pg") or opp["plays_faced_pg"])
    except (KeyError, TypeError, ValueError):
        return {}
    # Shrink both observations toward league average, then blend evenly. This
    # guards against one anomalous recent game while retaining real possession.
    expected = mean((0.7 * offense + 0.3 * avg, 0.7 * allowed + 0.3 * avg))
    return {"expected_team_plays": round(expected, 1), "league_average_plays": round(avg, 1),
            "source": "team_play_volume"}


def role_confidence_from_trend(trend: dict) -> float | None:
    """0..1 recent role stability, preserving confirmed promotions."""
    series = trend.get("series") if isinstance(trend, dict) else None
    if not isinstance(series, list) or len(series) < 2:
        return None
    try:
        values = [float(v) for v in series[-3:]]
    except (TypeError, ValueError):
        return None
    level = max(1.0, mean(values))
    stability = max(0.0, 1.0 - pstdev(values) / level)
    # A promoted player with two consecutive elevated readings is not punished
    # for the old low baseline that made them interesting in the first place.
    if len(values) >= 2 and values[-1] >= values[-2] >= mean(series[:-2] or values):
        stability = max(stability, 0.75)
    return round(min(1.0, stability), 3)


# ======================================================================
# From utils/start_sit_score.py
# ======================================================================

"""Single start/sit ranking formula: a blended expectation times capped
multipliers.

The START badges, optimal-lineup banner, and Compare card all rank on this
score so they cannot contradict each other. Kept as a pure function so the
math is unit-tested without Flask.

The expectation being scaled is not the raw projection: when the caller
supplies the player's last-4-played PPG, the base blends it in at 20%
(80% projection), shrunk toward the projection on thin samples, so a hot
player the projection is sleeping on climbs and a cold one it still
loves sinks, instead of the board merely re-sorting the projection
list. Without that input the base is the projection itself.

Weekly projections already bake in the opponent, so defensive matchup rank is
*not* re-multiplied into the score (that used to double-count). Matchup stays on
the row as a chip only. Weather and Vegas *are* applied here because those
signals are usually missing from raw projection feeds.

Offensive-line quality is only *partly* reflected in projection feeds, so it is
applied as a deliberately small residual (±4%), not a full multiplier — the same
double-count caution as matchup. Callers pass the position-relevant 0-100 index
(run block for RB, pass block for QB/WR/TE); 50 is league-average and neutral.
"""

from typing import Optional

# Notable weather → position multipliers (only hurts; never boosts).
# Wind hurts pass game / kickers most; RBs are mostly insulated.
_WEATHER_MULT = {
    "wind": {"QB": 0.92, "WR": 0.94, "TE": 0.94, "K": 0.90, "RB": 0.99, "DEF": 0.97},
    "precip": {"QB": 0.95, "WR": 0.95, "TE": 0.96, "K": 0.93, "RB": 0.98, "DEF": 0.96},
    "cold": {"QB": 0.97, "WR": 0.97, "TE": 0.97, "K": 0.94, "RB": 0.98, "DEF": 0.97},
}
_WEATHER_DEFAULT = {"QB": 0.96, "WR": 0.96, "TE": 0.96, "K": 0.94, "RB": 0.98, "DEF": 0.97}


def _neutral_factors(proj: float) -> dict:
    return {
        "proj": proj,
        "base": proj,
        "form": 1.0,
        "form_usage": 1.0,
        "matchup": 1.0,
        "usage": 1.0,
        "avail": 1.0,
        "vegas": 1.0,
        "floor": 1.0,
        "weather": 1.0,
        "oline": 1.0,
        "expected_plays": 1.0,
        "role": 1.0,
        "def_injuries": 1.0,
        "role_trend": 1.0,
    }


def _weather_mult(weather_kind: Optional[str], position: Optional[str]) -> float:
    if not weather_kind:
        return 1.0
    kind = str(weather_kind).lower().strip()
    # Open-Meteo tag uses kind "weather" as a generic fallback; treat like light cold.
    if kind == "weather":
        kind = "cold"
    pos = (position or "").upper().strip()
    table = _WEATHER_MULT.get(kind) or _WEATHER_DEFAULT
    return float(table.get(pos) or table.get("WR") or 0.96)


def _lerp_clamped(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """Linear interpolation of x in [x0, x1] → [y0, y1], clamped at the ends."""
    if x <= x0:
        return y0
    if x >= x1:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _vegas_mult(implied_total: float, position: Optional[str],
                opp_implied_total: Optional[float] = None) -> float:
    """Position-aware Vegas nudge from implied team total.

    Piecewise-linear: ramps from the low-total haircut up to neutral over
    17→20 and from neutral up to the high-total boost over 24→27. The old
    step function jumped ~8% between 17.0 and 17.1 implied total, so a
    0.1-point Vegas line move could flip a start/sit call; now the nudge is
    continuous in the total.

    DEF is the exception: a defense is helped by a LOW *opponent* implied
    total, not by its own team's total. For DEF the nudge is computed from
    ``opp_implied_total`` and inverted (low opponent total -> boost up to
    1.04, high opponent total -> haircut down to 0.94, same ramp points).
    When no opponent total is supplied for a DEF, the factor is neutral:
    the defense's own total must never be used as a stand-in, because a
    high-scoring own team says nothing about the offense it faces.
    Kickers are unchanged: a high own-team total is good for a K.
    """
    pos = (position or "").upper().strip()
    if pos in ("DEF", "DST", "D/ST"):
        if opp_implied_total is None:
            return 1.0
        try:
            opp = float(opp_implied_total)
        except (TypeError, ValueError):
            return 1.0
        if opp < 20.0:
            return _lerp_clamped(opp, 17.0, 20.0, 1.04, 1.0)
        if opp > 24.0:
            return _lerp_clamped(opp, 24.0, 27.0, 1.0, 0.94)
        return 1.0
    pass_catcher = pos in ("QB", "WR", "TE")
    if pass_catcher:
        low, high = 0.92, 1.05
    elif pos == "RB":
        low, high = 0.96, 1.02
    elif pos == "K":
        low, high = 0.94, 1.03
    else:
        low, high = 0.94, 1.04
    if implied_total < 20.0:
        return _lerp_clamped(implied_total, 17.0, 20.0, low, 1.0)
    if implied_total > 24.0:
        return _lerp_clamped(implied_total, 24.0, 27.0, 1.0, high)
    return 1.0


def bottom_teams_by_implied_total(game_conditions: dict, n: int = 8) -> set:
    """Team abbreviations of the ``n`` teams with the lowest implied totals.

    Pure rank-based rule behind the "Low team total" demotion chip. Teams with
    no game (bye weeks have no ``game_conditions`` entry) or a missing/None
    implied total are excluded from the ranking. Ties are broken by team
    abbreviation so the result is deterministic. When fewer than ``n`` teams
    have totals, every ranked team is returned.
    """
    ranked = []
    for team, cond in (game_conditions or {}).items():
        try:
            total = float((cond or {}).get("implied_total"))
        except (TypeError, ValueError):
            continue
        ranked.append((total, str(team)))
    ranked.sort(key=lambda t: (t[0], t[1]))
    return {team for _, team in ranked[:max(n, 0)]}


# ---------------------------------------------------------------------------
# Start/sit rating inputs (2026-10 rework: backtested Weeks 2-5, approved)
#
# A week counts as PLAYED when the player actually participated (``gp``
# >= 1 or an offensive snap count present). A participated week with no
# production (Sleeper emits no points line for it) is a real 0.0 game and
# enters every average as 0.0; rows with neither marker are did-not-play
# rows and never enter any average. Recent form is the last 3 PLAYED weeks; the season baseline is
# all played weeks. Form is an ABSOLUTE per-game PPG delta (recent - season)
# scaled per position, and usage is an ABSOLUTE per-game delta of the
# position's volume metric (opportunities for RB, targets for WR/TE; QB
# usage is dropped, neutral 1.0). Both deviations from 1.0 are shrunk by
# played / (played + 4) so small samples regress toward the projection
# instead of swinging the score.
# ---------------------------------------------------------------------------

#: Position scale for the absolute form delta (PPG points per game).
FORM_SCALES = {"QB": 5.5, "RB": 4.0, "WR": 4.0, "TE": 4.0}
#: Base blend (2026-11-07; weight cut 0.35 -> 0.20 on 2026-11-13): the
#: score's base expectation is
#: (1 - FORM_BLEND_WEIGHT) * projection + FORM_BLEND_WEIGHT * last-4-played
#: PPG, with the weight scaled by the games actually in the 4-game window.
#: The 0.35 weight was the one stack component measurably stretching the
#: score spread (the gap analysis), and backtests held up at 0.20, so the
#: blend keeps its direction on a shorter leash.
FORM_BLEND_WEIGHT = 0.20
#: Games in a full recent-form window for the base blend.
FORM_BLEND_WINDOW = 4
#: Matchup tiebreaker amplitude: the matchup factor spans
#: 1 +/- amplitude / 2 across the defense-rank range. Shipped at ±2%
#: for every position on 2026-11-07. The QB band widened to ±5% on
#: 2026-12-03: below the locked tier a QB start is a streaming
#: decision, and the matchup is the part of that decision the score
#: most under-weights. Evidence (variant backtests over the Thursday
#: boards / reconstructed cores): 2026 W6-W12 points Spearman
#: .210 -> .217, and the gain repeated across 2022-2025 at the same
#: size (pooled .311 -> .319, up in 3 of 4 seasons) — the only one of
#: the three 2026 winners that generalized. Honest caveat: the tier
#: hit rate did not follow it across years (pooled .636 -> .630), so
#: the widening is a points-correlation call, not a tier-ordering one.
#: Widening graded as noise at WR and negative at TE, so the wider
#: band is QB-only.
MATCHUP_TIEBREAK_AMPLITUDE = 0.04
QB_MATCHUP_TIEBREAK_AMPLITUDE = 0.10
#: Elite-form floor lines (last-4-played PPG), 2026-11-13: a player
#: producing at or above his position's line in absolute terms may not
#: be form-discounted for running below his own season baseline (the
#: Gibbs case: an 18.5-PPG last-3 against a 26.2 season line saturated
#: the -8% clamp even though the stretch itself was elite). The lines
#: are exact — the sensitivity run showed lower lines start rescuing
#: merely-good players whose discounts carried real signal.
ELITE_FORM_FLOOR_PPG = {"QB": 22.0, "RB": 20.0, "WR": 20.0, "TE": 14.0}
#: Position scale for the absolute usage delta (metric units per game).
USAGE_SCALES = {"RB": 3.0, "WR": 2.0, "TE": 2.0}
#: Sleeper stat keys summed into the usage metric, by position. QB is
#: intentionally absent: QB usage is neutral in the rating.
USAGE_STAT_KEYS = {
    "RB": ("rush_att", "rec_tgt"),
    "WR": ("rec_tgt",),
    "TE": ("rec_tgt",),
}
#: Per-position adjustment stacks (2026-12-28, Phase 3 ablation on the
#: graded live snapshots, 2026 Weeks 7-15: 64 graded roster-weeks, 1,855
#: within-position pairs, features rebuilt with the Dec 3 harness builders
#: and legs ablated by the ratio method -- shipped score x variant core /
#: full core, so the non-core factors below stay in every variant).
#: The one global recipe's sign flipped by position, so each position now
#: keeps only the core legs that beat the raw projection order at that
#: position out-of-sample (stacks picked on Weeks 7-11, validated on
#: Weeks 12-15):
#:
#: * QB keeps blend + form + matchup (pairwise 71.4% vs 68.5% projection
#:   order; removing blend or form drops QB to/below the projection
#:   order). Usage and role trend never applied at QB.
#: * RB keeps blend + form (81.5% vs 80.9% shipped stack, 81.0%
#:   projection order). Usage, matchup and role trend each graded
#:   neutral-to-negative at RB on this sample and are off.
#: * WR keeps role trend only (75.3% vs 73.6% shipped, 75.0% projection
#:   order): blend, form, usage and matchup all leaked at WR.
#: * TE keeps no core leg (shipped stack 70.4% vs 73.2% projection
#:   order; the core legs net negative at TE and no subset beat the
#:   projection order beyond the +/-5.4pt noise band at n=71 pairs).
#:
#: Pooled over the four positions the per-position stacks grade 76.8%
#: vs the shipped global stack's 75.6% and the projection order's
#: ~75.7% on the same pairs, and no position regresses vs the
#: projection order by more than its noise band (QB +/-4.3, RB +/-1.6,
#: WR +/-1.3, TE +/-5.4 points). The non-core factors (Vegas, bust
#: floor, weather, O-line, pace, role confidence, defensive injuries)
#: are NOT part of the stacks: they apply at every position exactly as
#: before, as do the pre-scoring projection adjustments (cap, return
#: discount, lead rules, fill-in floor). Positions absent from the map
#: (K, DEF, anything else) keep the full legacy stack; K/DEF call sites
#: still trim to their one position leg on top of this.
POSITION_STACKS = {
    "QB": frozenset({"blend", "form", "matchup"}),
    "RB": frozenset({"blend", "form"}),
    "WR": frozenset({"roletrend"}),
    "TE": frozenset(),
}
#: Every core leg, for positions with no per-position stack.
_FULL_STACK = frozenset({"blend", "form", "usage", "matchup", "roletrend"})

#: Injury statuses removed from ranked start/sit pools before ranking (the
#: board backfills). Questionable and Doubtful stay, with their tags.
START_SIT_POOL_EXCLUDED_STATUSES = ("IR", "OUT", "PUP", "NFI")


def start_sit_pool_excluded(injury_status) -> bool:
    """True when a player must be removed from a ranked start/sit pool
    (IR / Out / PUP / NFI). Questionable and Doubtful are NOT excluded."""
    status = str(injury_status or "").upper()
    return any(k in status for k in START_SIT_POOL_EXCLUDED_STATUSES)


def usage_value_from_stats(stats, position) -> Optional[float]:
    """The position's usage metric from one week's raw stat row (RB: rush
    attempts + targets; WR/TE: targets). None for positions with no usage
    metric in the rating (QB/K/DEF) or a missing row."""
    keys = USAGE_STAT_KEYS.get(str(position or "").upper().strip())
    if not keys or not isinstance(stats, dict):
        return None
    total = 0.0
    for key in keys:
        try:
            total += float(stats.get(key) or 0)
        except (TypeError, ValueError):
            return None
    return total


def form_usage_inputs(played_points, played_usage=None, *,
                      window_points=None, window_usage=None) -> dict:
    """Derive the rating's form/usage inputs from PLAYED weeks only.

    ``played_points`` is the player's fantasy points for each played week,
    chronological (callers include a week when the player actually
    participated in his unit -- an offensive snap or a counting stat
    of his unit, never a special-teams-only week; a no-production
    week enters as 0.0). ``played_usage`` is the aligned per-week usage metric (see
    :func:`usage_value_from_stats`); entries may be None.

    ``window_points`` / ``window_usage`` are the aligned sublists the
    RECENT windows read (recent PPG, last-4 PPG, the usage delta's
    recent side); the season averages and the played-game count
    always read the full lists. Callers pass them to keep a class of
    played week out of the form windows while it stays in the season
    line -- the derivation passes the played lists minus first-game-
    back (ramp-up) weeks, the same exclusion the projection cap's
    evidence window applies (see
    ``data_building.start_score_bundle.derive_start_sit_inputs``):
    a snap-limited return game is not form evidence either, and the
    windows extend back over earlier played weeks to stay full-size.
    Omitted (or an empty window list), the windows read the full
    lists, exactly as before.

    Returns season PPG (all played weeks), recent PPG (last 3 played
    weeks, the form input the rating scores on), last-4 PPG (last 4
    played weeks: the base blend's form input — see
    :func:`compute_start_score` — and the number the compare surfaces
    label a row "L4 PPG", so they must show this number, never the
    last-3 form input), the absolute usage delta (recent - season, per
    game), the season usage average, and the played-game count the
    shrinkage uses.
    """
    pts = [float(p) for p in (played_points or [])]
    n = len(pts)
    out = {"season_ppg": 0.0, "recent_ppg": 0.0, "last4_ppg": 0.0,
           "usage_delta": None, "usage_season_avg": None, "played_games": n}
    if not n:
        return out
    win_pts = ([float(p) for p in window_points]
               if window_points else pts)
    recent_pts = win_pts[-3:]
    out["season_ppg"] = sum(pts) / n
    out["recent_ppg"] = sum(recent_pts) / len(recent_pts)
    last4_pts = win_pts[-4:]
    out["last4_ppg"] = sum(last4_pts) / len(last4_pts)
    usage = [u for u in (played_usage or []) if u is not None]
    if usage:
        season_avg = sum(usage) / len(usage)
        win_usage = ([u for u in window_usage if u is not None]
                     if window_usage else usage)
        recent_usage = (win_usage or usage)[-3:]
        out["usage_season_avg"] = season_avg
        out["usage_delta"] = sum(recent_usage) / len(recent_usage) - season_avg
    return out


def lead_filtered_last4_ppg(played_points, played_weeks, lead_played_weeks,
                            window: int = 4, exclude_weeks=None) -> float:
    """Last-``window`` played PPG counting only games the room's lead
    also played.

    ``played_points`` / ``played_weeks`` are the player's chronological
    played-week points and their week numbers (aligned lists);
    ``lead_played_weeks`` is the collection of week numbers the lead at
    his position on his team played. Shared games keep their chronology
    and the window takes the most recent ``window`` of them.

    ``exclude_weeks`` is the ramp-up exemption's window rule applied to
    the shared games (Kaedon, 2026-12-24 follow-up): the player's own
    first games back from a real layoff (the derivation's
    ``FORM_RAMP_MIN_ABSENCE``+ set) drop out of the shared window,
    which extends back over earlier shared games to stay full-size --
    the same exclusion the raw form windows take through
    :func:`form_usage_inputs`' window lists, so a player scored on his
    lead-filtered inputs is cleansed identically to one scored raw.
    The no-shared-games fallback below stands unexcluded: with no
    shared game there is no shared window to cleanse, and the raw
    last-``window`` the fallback reads is itself ramp-cleansed where
    the rating consumes it.

    Fallbacks (the filter never zeroes a player out over bookkeeping):
    at least one shared game -> average what remains, even a single
    game; an exclusion that would empty the shared list is not
    applied; zero shared games (the two were never on the field
    together in the sample -- a mid-season arrival, or the lead
    missed exactly the weeks the player produced) -> the unfiltered
    last-``window`` average. No played games at all -> 0.0.
    """
    pts = [float(p) for p in (played_points or [])]
    if not pts:
        return 0.0
    lead_weeks = set(lead_played_weeks or ())
    weeks = list(played_weeks or [])
    shared = [p for p, w in zip(pts, weeks) if w in lead_weeks]
    if not shared:
        shared = pts
    elif exclude_weeks:
        excluded = set(exclude_weeks)
        kept = [p for p, w in zip(pts, weeks)
                if w in lead_weeks and w not in excluded]
        if kept:
            shared = kept
    tail = shared[-window:] if window and window > 0 else shared
    return sum(tail) / len(tail)


def lead_adjusted_last4_ppg(last4_ppg, last4_ppg_lead, lead_pid,
                            lead_status=None, lead_on_bye=False,
                            lead_released=False):
    """The last-4 PPG a ranked pool should feed the rating for a player.

    Kaedon's handcuff rule (2026-11-19): when the lead at a player's
    position on his team is ACTIVE for the current week, the player's
    form counts only the games that lead also played
    (``last4_ppg_lead``, derived alongside the raw window) -- a
    backup's rank must not be built on the starter's absence (Emmett
    Johnson's 35.1 came in his only start, with Kenneth Walker III
    out, yet his raw last-4 of 18.4 parked him at RB17 in the world
    where Walker plays). When the lead is out / excluded (IR / Out /
    PUP / NFI) or on bye, the injury-replacement world is the real one
    and the raw ``last4_ppg`` stands. No identified lead, or no
    filtered value derived, also leaves the raw value untouched.

    ``lead_released`` (the feed-priced replacement world, see
    :func:`feed_priced_replacement`) stands the filter down the same
    way: the feed has already priced the lead out of the week and
    handed the role over, so the replacement world is the priced-in
    one even though the lead's injury tag never reached Out.
    """
    if not lead_pid or last4_ppg_lead is None:
        return last4_ppg
    if lead_released or lead_on_bye or start_sit_pool_excluded(lead_status):
        return last4_ppg
    return last4_ppg_lead


#: How far the lead rule pulls a non-lead's projection toward what he
#: actually scores in games his room lead also played. Halfway: the
#: projection still prices the matchup and the chance the lead sits,
#: the shared-games average is what the player has demonstrated in
#: the world where the starter plays.
LEAD_PROJ_BLEND = 0.5


def lead_adjusted_score_inputs(proj_pts, recent_ppg, season_ppg,
                               usage_delta, snap_trend, *,
                               season_ppg_lead=None, recent_ppg_lead=None,
                               usage_delta_lead=None, snap_trend_lead=None,
                               lead_pid=None, lead_status=None,
                               lead_on_bye=False, lead_released=False):
    """The rating inputs a ranked pool should feed the scorer for a
    non-lead player, extending :func:`lead_adjusted_last4_ppg`'s rule
    to the rest of the inputs (Kaedon, 2026-11-19).

    Filtering the last-4 alone left a handcuff startable on paper:
    Emmett Johnson's filtered form still scored RB20 because his
    projection (the base's dominant term) priced a starter's role,
    and his usage delta and snap trend still counted the week his
    lead missed at full weight. When the lead is ACTIVE for the
    current week, then:

    * the projection blends halfway toward ``season_ppg_lead`` --
      the player's per-game scoring over only the games the lead
      also played -- but only downward: a projection already below
      what he scores alongside the lead is left alone;
    * recent PPG, season PPG, the usage delta and the snap trend
      swap to their shared-games derivations (``*_lead``) wherever
      one was derived; a missing derivation keeps the raw input.

    When the lead is out / excluded (IR / Out / PUP / NFI) or on
    bye, the injury-replacement world is the real one and every raw
    input stands. No identified lead, or no shared-games derivation
    at all, also leaves the inputs untouched. ``lead_released`` (the
    feed-priced replacement world, see
    :func:`feed_priced_replacement`) stands the rule down the same
    way as an excluded lead. Returns the tuple
    ``(proj_pts, recent_ppg, season_ppg, usage_delta, snap_trend)``.
    """
    raw = (proj_pts, recent_ppg, season_ppg, usage_delta, snap_trend)
    if not lead_pid:
        return raw
    if (season_ppg_lead is None and recent_ppg_lead is None
            and usage_delta_lead is None and snap_trend_lead is None):
        return raw
    if lead_released or lead_on_bye or start_sit_pool_excluded(lead_status):
        return raw
    proj = proj_pts
    if season_ppg_lead is not None:
        try:
            _proj = float(proj_pts or 0)
            _lead_ppg = float(season_ppg_lead)
        except (TypeError, ValueError):
            _proj, _lead_ppg = 0.0, None
        if _lead_ppg is not None and _proj > 0 and _lead_ppg < _proj:
            proj = (1.0 - LEAD_PROJ_BLEND) * _proj + LEAD_PROJ_BLEND * _lead_ppg
    return (
        proj,
        recent_ppg_lead if recent_ppg_lead is not None else recent_ppg,
        season_ppg_lead if season_ppg_lead is not None else season_ppg,
        usage_delta_lead if usage_delta_lead is not None else usage_delta,
        snap_trend_lead if snap_trend_lead is not None else snap_trend,
    )


def feed_priced_replacement(proj_pts, lead_proj_pts, lead_season_ppg):
    """True when the projection feed has already priced the room's
    lead out of this week and handed his role to this player
    (Kaedon, 2026-12-17).

    The lead rule and the projection cap both judge a non-lead
    player against the world where his room lead plays: the rule
    blends his projection toward what he scores alongside the lead
    and swaps his form to the shared games, and the cap cuts a
    projection his demonstrated workload cannot support. Both are
    right while the lead is merely Questionable -- a tag is not news
    the feed has acted on. But when the feed publishes NO line at
    all for the lead this week while pricing the backup at a
    starter's level, the feed has already moved the role: the
    starter's-absence world the two rules discount for is the
    priced-in world, and applying them anyway buries the
    replacement under his old handcuff workload (Week 15, 2026: the
    TB room's lead carried no projection line at all while his
    backup was priced as the starter -- 13.4 projected carries;
    capped against a 5-game handcuff sample and blended toward his
    shared-games average, the backup scored below the pool floor
    and the board shipped with no TB RB at all).

    The test is deliberately narrow, and every leg fails closed:

    * the lead must have NO projection line for the week (``None``
      or non-positive -- the value a bundle carries when the feed
      publishes nothing for him). A lead with any line at all,
      Questionable or not, keeps the current rules exactly: the
      Emmett Johnson case (his lead active WITH a line) is
      untouched;
    * the lead must have a demonstrated per-game level
      (``lead_season_ppg`` > 0): with no level there is nothing to
      measure the handover against;
    * the player's own projection must reach ``PROJ_CAP_RATIO`` of
      the lead's season PPG -- the module's one credibility ratio,
      reused: the share of a projection the cap treats as the line
      between supported and outlier is the share of the lead's
      demonstrated scoring the feed must be pricing the backup at
      before his line counts as the room's starter line. A backup
      priced below that share is a part-share replacement, still a
      handcuff for scoring purposes.

    Callers that score a player against his room compute this once
    per player from the RAW (pre-cap) projection and the lead's
    loaded bundle / projection-map line, and pass the result to
    :func:`cap_projection`, :func:`lead_adjusted_last4_ppg` and
    :func:`lead_adjusted_score_inputs` as ``lead_released``.
    """
    if lead_proj_pts is not None:
        try:
            if float(lead_proj_pts) > 0:
                return False
        except (TypeError, ValueError):
            return False
    try:
        proj = float(proj_pts or 0)
        lead_ppg = float(lead_season_ppg or 0)
    except (TypeError, ValueError):
        return False
    if proj <= 0 or lead_ppg <= 0:
        return False
    return proj >= PROJ_CAP_RATIO * lead_ppg


#: Fill-in floor (Kaedon, 2026-12-21): the minimum touches (carries +
#: targets) over his own prior 3 PLAYED games for a team's RB room to
#: have a touch lead at all. Below it the room has no established
#: lead, so nobody in it is a fill-in.
RB_TOUCH_LEAD_MIN_TOUCHES = 20.0
#: Played games in the touch-lead window. The window is the PLAYER's
#: own last played games, not his team's last games: a lead who has
#: been out for weeks is still the lead on the strength of his last
#: 3 appearances, which is the world his backup steps into when the
#: lead is ruled out. (The team-games reading forgets a multi-week
#: absence after ~2 missed games — the case stops firing — and
#: graded clearly worse in the backtest below.)
RB_TOUCH_LEAD_WINDOW = 3


def rb_touch_lead_pid(usage_by_pid, window: int = RB_TOUCH_LEAD_WINDOW):
    """The touch lead of one team's RB room, or None.

    ``usage_by_pid`` maps each RB in the room to his chronological
    per-played-week usage values (for RBs the rating's usage metric
    is carries + targets — see :func:`usage_value_from_stats`). The
    lead is the back with the most touches summed over his OWN last
    ``window`` played games; ties break on player id so the answer
    is deterministic. No lead exists — and None is returned — when
    the room's best total is under
    :data:`RB_TOUCH_LEAD_MIN_TOUCHES`: a room with no established
    lead has no fill-ins either. Derived alongside the other rating
    inputs in
    ``data_building.start_score_bundle.derive_start_sit_inputs`` and
    carried on each non-lead RB's bundle / derivation entry as
    ``rb_touch_lead_pid``.
    """
    best_pid = None
    best_total = None
    for pid, usage in (usage_by_pid or {}).items():
        vals = []
        for u in (usage or []):
            if u is None:
                continue
            try:
                vals.append(float(u))
            except (TypeError, ValueError):
                continue
        if not vals:
            continue
        total = sum(vals[-window:]) if window and window > 0 else sum(vals)
        if (best_total is None or total > best_total
                or (total == best_total and str(pid) < str(best_pid))):
            best_pid, best_total = str(pid), total
    if best_total is None or best_total < RB_TOUCH_LEAD_MIN_TOUCHES:
        return None
    return best_pid


def rb_fillin_floor(score, proj_pts, *, touch_lead_pid=None,
                    lead_status=None, lead_proj_pts=None):
    """Floor a fill-in RB's start score at his own projection.

    A FILL-IN is a playing RB whose room's touch lead (see
    :func:`rb_touch_lead_pid`) is not playing this week: the lead is
    pool-excluded by status (IR / Out / PUP / NFI — see
    :func:`start_sit_pool_excluded`), or the projection feed carries
    NO line at all for him (``lead_proj_pts`` None or non-positive —
    the feed has already moved the role, the same signal
    :func:`feed_priced_replacement` reads). A lead who is merely
    Questionable WITH a line keeps the handcuff world: no floor.

    The failure this guards against is the rating's own adjustments
    judging a fill-in off his backup history: his form, bust rate,
    usage trend and role confidence are all read off cameo weeks, so
    the stack drags him below the projection the feed set for the
    role he is actually stepping into — undoing information the
    projection already had (Week 15, 2026: Sean Tucker, priced 13.7
    with Bucky Irving out, scored 11.70 and sat RB25 on the Sunday
    board; he finished RB6). The floor is deliberately the weakest
    medicine that fixes it: the score becomes
    ``max(score, proj_pts)`` — downward net adjustments are
    neutralized, any upward adjustment stands, and the rule can
    never move a player down or add information of its own.

    Backtest (2026-12-21, Weeks 6-15, posted-board pools): RB tier
    pairwise 69.5 vs the board's 68.7 and the raw projection sort's
    69.4; on the 17 dragged fill-in cases the floored score's
    projection error equalled the raw projection's exactly (MAE
    4.98, vs the board score's 5.80). Collateral was asserted zero:
    QB / WR / TE rows are numerically identical, because the marker
    is only ever derived for RB rooms.

    Callers pass the player's RAW projection (the bundle's
    ``proj_pts``, before the cap / return / lead adjustments) — the
    line the board displays and the backtest floored at. Missing
    decision inputs fail closed: no touch lead, no floor.
    """
    if not touch_lead_pid:
        return score
    if not start_sit_pool_excluded(lead_status):
        # The lead carries a line this week: he is playing, or at
        # worst a game-time decision the feed still prices — either
        # way this is the handcuff world, not the fill-in one. Only
        # a lead with NO line at all counts as out alongside the
        # pool-excluded statuses above.
        if lead_proj_pts is not None:
            try:
                if float(lead_proj_pts) > 0:
                    return score
            except (TypeError, ValueError):
                return score
    try:
        return max(float(score or 0), float(proj_pts or 0))
    except (TypeError, ValueError):
        return score


#: Projection sanity cap (Kaedon, 2026-11-20): when a player's
#: expected points on his recent workload fall below this ratio of
#: his projection, the projection is capped at exp / PROJ_CAP_RATIO
#: before scoring (see :func:`cap_projection`).
PROJ_CAP_RATIO = 0.70


def cap_projection(proj_pts, exp_last4_ppg, *, lead_released=False):
    """Cap an outlier projection against expected-points evidence.

    ``exp_last4_ppg`` is the player's expected PPG over his last 4
    played games from the site's expected-points model (derived
    alongside the other rating inputs in
    ``data_building.start_score_bundle.derive_start_sit_inputs``).
    When that workload value falls below ``PROJ_CAP_RATIO`` x the
    projection, the projection the rating scores on is capped at
    ``exp_last4_ppg / PROJ_CAP_RATIO`` -- the highest projection the
    workload supports at the trigger ratio. A projection already at
    or above the ratio, a missing expectation (no derived evidence),
    or a non-positive projection is returned untouched.

    The failure this guards against is a projection that never got
    the news: a returning player priced on his pre-injury role while
    his snap-limited workload is worth far less (Rashee Rice, Week
    11: a 15.3 projection against an 8.6 expected PPG on his last-4
    workload caps to about 12.2). Backtest over Weeks 6-10
    (2026-11-20): as a fixed formula the cap scored Spearman 0.3616
    vs the current model's 0.3469, tier hits 0.7292 vs 0.7167, and
    touched 7.5% of player-weeks, the repeat names being exactly
    that class. The adjustment is scoring-internal everywhere it
    applies: displayed projection lines stay raw.

    ``lead_released`` (the feed-priced replacement world, see
    :func:`feed_priced_replacement`) is the mirror failure: the
    projection IS the news -- the feed moved the room's role to
    this player -- so the gap between the line and his old backup
    workload is the role change itself, not a stale line, and there
    is nothing to cap against. The projection stands raw.
    """
    if lead_released:
        return proj_pts
    if exp_last4_ppg is None:
        return proj_pts
    try:
        proj = float(proj_pts or 0)
        exp4 = float(exp_last4_ppg)
    except (TypeError, ValueError):
        return proj_pts
    if proj <= 0:
        return proj_pts
    if exp4 < PROJ_CAP_RATIO * proj:
        return exp4 / PROJ_CAP_RATIO
    return proj_pts


#: First-game-back discount ladder (Kaedon, 2026-11-20): (minimum
#: consecutive non-bye weeks missed immediately before this week,
#: multiplier on the projection the rating scores on). A one-week
#: absence is a 2% shade, two to three weeks 5%, four or more 10% --
#: "slightly unsure of their output early", scaled by how long the
#: layoff was. The absence count is derived alongside the other
#: rating inputs in
#: ``data_building.start_score_bundle.derive_start_sit_inputs``
#: (``absence_weeks``): bye weeks never count (a week his team did
#: not play is excluded), and no count is derived when a bye cannot
#: be ruled out for the gap.
RETURN_DISCOUNT_LADDER = ((4, 0.90), (2, 0.95), (1, 0.98))


def return_discount_multiplier(absence_weeks) -> float:
    """Projection multiplier for a first game back: 1.0 unless
    ``absence_weeks`` (consecutive non-bye weeks missed immediately
    before this week) reaches a ladder rung. Missing / junk counts
    are neutral -- no evidence of a layoff, no discount."""
    try:
        missed = int(absence_weeks)
    except (TypeError, ValueError):
        return 1.0
    for rung, mult in RETURN_DISCOUNT_LADDER:
        if missed >= rung:
            return mult
    return 1.0


def return_adjusted_projection(proj_pts, absence_weeks):
    """Shade a projection for a player's first game back from a
    multi-week absence (see :data:`RETURN_DISCOUNT_LADDER`).

    The failure this guards against is a projection priced on a
    pre-injury role for a player whose output in his first game back
    is genuinely uncertain: Mike Evans was boarded WR11 in Week 11
    on a 13.3 projection and Weeks 3-6 form after missing Weeks
    7-10; at four missed weeks the scoring projection becomes
    13.3 x 0.90 = 11.97 (his score moves 15.68 -> ~14.5, WR11 ->
    ~WR13 on the Week 11 pool). Backtest over Weeks 6-10
    (2026-11-20), applied to the projection ahead of scoring like
    the cap: Spearman 0.3493 vs the current model's 0.3469, tier
    hits 0.7188 vs 0.7167, points captured 0.8363 vs 0.8356,
    touching 13.3% of player-weeks at one-plus missed weeks and
    3.8% at two-plus. A missing count, or a non-positive
    projection, is returned untouched. Scoring-internal everywhere
    it applies: displayed projection lines stay raw. Composition
    with :func:`cap_projection`: the cap runs first on the raw
    projection (its trigger compares the raw line against workload
    evidence, unchanged), then this discount shades what survives.
    """
    mult = return_discount_multiplier(absence_weeks)
    if mult >= 1.0:
        return proj_pts
    try:
        proj = float(proj_pts or 0)
    except (TypeError, ValueError):
        return proj_pts
    if proj <= 0:
        return proj_pts
    return proj * mult


def snap_share_trend(snap_shares) -> Optional[float]:
    """Role-trend input for the rating: the change in a player's snap
    share across his last 4 PLAYED weeks — mean share of the last 2
    weeks minus mean share of the first 2.

    ``snap_shares`` is the chronological list of weekly snap shares
    (offense snaps / team offense snaps) for played weeks only; callers
    count a week as played on the derivation's participation rule
    (offensive participation -- a special-teams-only week is not a
    played week), independent of the points line the form/usage
    derivation keys on, and a played week whose share cannot be
    computed does not enter the window. Returns None
    with fewer than 4 played weeks carrying a share: no trend is
    claimed off a partial window.
    """
    shares = []
    for s in snap_shares or []:
        if s is None:
            continue
        try:
            shares.append(float(s))
        except (TypeError, ValueError):
            continue
    if len(shares) < 4:
        return None
    last4 = shares[-4:]
    return (last4[2] + last4[3]) / 2.0 - (last4[0] + last4[1]) / 2.0


def compute_start_score(
    proj_pts: float,
    *,
    on_bye: bool = False,
    recent_ppg: float = 0.0,
    season_ppg: float = 0.0,
    def_rank: Optional[float] = None,
    def_total: Optional[int] = None,
    usage_delta: Optional[float] = None,
    usage_season_avg: Optional[float] = None,
    injury_status: Optional[str] = None,
    implied_total: Optional[float] = None,
    opp_implied_total: Optional[float] = None,
    bust_rate: Optional[float] = None,
    weather_kind: Optional[str] = None,
    position: Optional[str] = None,
    oline_index: Optional[float] = None,
    apply_matchup: Optional[bool] = None,
    expected_team_plays: Optional[float] = None,
    league_average_plays: Optional[float] = None,
    role_confidence: Optional[float] = None,
    defensive_injury_impact: Optional[float] = None,
    low_total_team: bool = False,
    played_games: Optional[int] = None,
    last4_ppg: Optional[float] = None,
    last4_games: Optional[int] = None,
    snap_trend: Optional[float] = None,
) -> tuple[float, dict, Optional[str]]:
    """Return ``(score, score_factors, demotion)``.

    Factors: proj, base, form, form_usage, matchup, usage, avail, vegas,
    floor, weather, oline. Bye and OUT/IR zero the score. Non-projection
    signals are capped multipliers.

    The core rating is ``base * clamp(form * usage, 0.90, 1.10) * avail``:

    * ``base`` — the expectation the multipliers scale (2026-11-07,
      Kaedon's call: the rating has to be better than sorting by
      projection). Without ``last4_ppg`` the base IS the projection.
      With it, the base blends the projection with recent form:
      ``(1 - w) * proj + w * last4_ppg`` where ``last4_ppg`` is the PPG
      over the player's last 4 PLAYED games (from
      :func:`form_usage_inputs`; bye, DNP and missed weeks never enter
      that window — the derivation only ever hands over played weeks)
      and ``w`` is ``FORM_BLEND_WEIGHT`` (0.20) scaled by the games
      actually in the window: ``last4_games`` when given, else
      ``min(4, played_games)``, else a full window for legacy callers
      that supply no count at all. A 2-game window carries half the
      form weight; a player with no played games — or no recorded
      form at all — scores on projection alone. The blend never
      applies to a zero projection: a 0 line means no game this week
      (bye / doubtful / inactive), and form must not resurrect it
      into the pool.
    * ``form`` — absolute PPG delta (``recent_ppg`` over the last 3 played
      weeks minus ``season_ppg`` over all played weeks), scaled per position
      (``FORM_SCALES``), worth up to ±8%. Elite floor: when ``last4_ppg``
      is at or above the position's ``ELITE_FORM_FLOOR_PPG`` line, form
      is never below 1.0 — elite absolute production is not scored as
      cold form just for running below a huge personal baseline. The
      floor only lifts a discount to neutral; it never creates a bonus
      or trims one, and callers that supply no ``last4_ppg`` get no
      floor.
    * ``usage`` — absolute per-game delta of the position's volume metric
      (``usage_delta``, from :func:`form_usage_inputs`): opportunities for
      RB, targets for WR/TE, worth up to ±5%. A delta under 1.0 per game is
      a dead zone (neutral 1.0), and QB usage is dropped entirely.
    * Both deviations from 1.0 are shrunk by ``played_games / (played_games
      + 4)`` when ``played_games`` is given; omit it to skip shrinkage
      (legacy/ad-hoc callers).
    * ``avail`` — Questionable is display-only (factor 1.0, tag kept as the
      "questionable" demotion). Doubtful and Suspended no longer zero the
      score: ranked pools remove IR / Out / PUP / NFI before ranking (see
      :func:`start_sit_pool_excluded`), and the OUT/IR zeroing kept here is
      only a backstop for surfaces that score a single player directly.

    ``usage_season_avg`` is accepted for caller compatibility and display;
    the usage factor no longer scales by it.

    ``oline_index`` is the player's position-relevant 0-100 O-line rating (run
    block for RB, pass block for QB/WR/TE, composite otherwise); 50 is neutral.
    It is applied as a small ±4% residual because projections already reflect
    line quality in part. Pass None to leave the factor neutral.

    ``apply_matchup`` (2026-11-07, Kaedon's call): weekly projections already
    carry most of the opponent signal, so the matchup enters the score only
    as a capped TIEBREAKER residual (``matchup`` factor): it can
    reorder players within about a point of each other — the flex coin
    flips a manager decides on matchup — but can never override a real
    projection gap or double-count the matchup the projection already
    priced. The band is +/-2% (``MATCHUP_TIEBREAK_AMPLITUDE``) except
    at QB, where it is +/-5% (``QB_MATCHUP_TIEBREAK_AMPLITUDE``,
    2026-12-03): below the locked tier a QB start is a streaming call
    and the matchup is the part of that decision the score most
    under-weights. It applies whenever ``def_rank`` / ``def_total`` are supplied;
    pass ``apply_matchup=False`` to force it off (matchup-neutral scoring),
    or omit the rank inputs to leave the factor neutral. Missing or
    invalid ranks stay neutral: the tiebreaker never invents a matchup.

    ``low_total_team`` marks the player's team as one of the week's bottom-8
    implied-total teams (see ``bottom_teams_by_implied_total``). It only gates
    the "low_total" demotion label; the Vegas score multiplier is unchanged.

    ``snap_trend`` is the role-trend factor (V2 at half strength,
    backtested 2026-11-13 over Weeks 6-9: fully-ordered boards went
    6/16 baseline to 9/16): the change in snap share across the
    player's last 4 played weeks (see :func:`snap_share_trend`),
    supplied by the caller like ``defensive_injury_impact``; absence
    is neutral. RB/WR/TE only — a QB's snap share carries no role
    signal. It enters as its own multiplier,
    ``clamp(1 + 0.25 * trend, 0.96, 1.04)``: half the strength of the
    full variant (0.5 coefficient, +/-8% cap), which backtested worse.

    Per-position stacks (2026-12-28, :data:`POSITION_STACKS`): the
    core legs above — the base form blend, the form factor (with its
    elite floor), the usage factor, the matchup tiebreaker and the
    role-trend factor — apply only where the position's stack keeps
    them; a leg outside the stack is neutral at that position no
    matter what inputs the caller supplies. The remaining factors
    (avail, Vegas, bust floor, weather, O-line, pace, role confidence,
    defensive injuries) are not stack legs and apply at every
    position. Positions with no stack entry run every leg.
    """
    form = mu = usage = avail = vegas = floor = weather = oline = plays = role = def_inj = role_trend = 1.0
    demotion = None
    try:
        proj = float(proj_pts or 0)
    except (TypeError, ValueError):
        proj = 0.0
    if on_bye:
        return 0.0, _neutral_factors(proj), "bye"

    try:
        recent = float(recent_ppg or 0)
    except (TypeError, ValueError):
        recent = 0.0
    try:
        season = float(season_ppg or 0)
    except (TypeError, ValueError):
        season = 0.0

    pos = (position or "").upper().strip()
    # Per-position stack (see POSITION_STACKS): the core legs a position
    # keeps. Positions outside the map run the full legacy stack.
    _stack = POSITION_STACKS.get(pos, _FULL_STACK)
    # Sample-size shrinkage for the form/usage deviations: a 2-game sample
    # moves the score a third as much as the raw delta implies. Callers that
    # cannot supply a played-game count keep the unshrunk factors.
    shrink = 1.0
    played = None
    if played_games is not None:
        try:
            played = max(0, int(played_games))
            shrink = played / (played + 4.0)
        except (TypeError, ValueError):
            played = None
            shrink = 1.0

    # Form-blended base (see docstring): replaces the raw projection as
    # the number the factors scale, only when the caller supplies the
    # last-4-played PPG and the player actually has a projection line.
    base = proj
    if "blend" in _stack and proj > 0 and last4_ppg is not None:
        try:
            form4 = float(last4_ppg)
        except (TypeError, ValueError):
            form4 = None
        # A 0.0 form line is "no recorded form" (the derivations emit
        # 0.0 for a player with no played weeks), never a real 4-game
        # average to blend toward: fall back to the projection alone.
        if form4 is not None and form4 > 0:
            if last4_games is not None:
                try:
                    window = int(last4_games)
                except (TypeError, ValueError):
                    window = FORM_BLEND_WINDOW
            elif played is not None:
                window = min(FORM_BLEND_WINDOW, played)
            else:
                window = FORM_BLEND_WINDOW
            window = max(0, min(FORM_BLEND_WINDOW, window))
            if window:
                weight = FORM_BLEND_WEIGHT * window / FORM_BLEND_WINDOW
                base = (1.0 - weight) * proj + weight * form4

    if "form" in _stack and (recent or season):
        # Absolute PPG delta, position-scaled (the old recent/season ratio
        # saturated its clamps for most of the pool and let one spike week
        # outweigh a projection gap).
        form_scale = FORM_SCALES.get(pos, 4.0)
        form = 1.0 + min(1.0, max(-1.0, (recent - season) / form_scale)) * 0.08 * shrink

    # Elite floor (2026-11-13): applied to the finished, shrunk form
    # factor, keyed on the last-4-played PPG the base blend also uses.
    # A player still producing at an elite absolute level is not
    # discounted for cooling off against his own huge baseline.
    if form < 1.0 and last4_ppg is not None:
        _elite_line = ELITE_FORM_FLOOR_PPG.get(pos)
        if _elite_line is not None:
            try:
                if float(last4_ppg) >= _elite_line:
                    form = 1.0
            except (TypeError, ValueError):
                pass

    if ("matchup" in _stack and apply_matchup is not False
            and def_rank and def_total and def_total > 1):
        ease = (float(def_total) - float(def_rank)) / (float(def_total) - 1)
        # Tiebreaker residual only: at flex-range scores the widest
        # possible swing between two players is about a point, so matchup
        # breaks near-ties and nothing more. QB runs a wider band (±5%
        # since 2026-12-03 — streaming QBs are decided on matchup more
        # than the ±2% band credits).
        _amp = (QB_MATCHUP_TIEBREAK_AMPLITUDE if pos == "QB"
                else MATCHUP_TIEBREAK_AMPLITUDE)
        mu = (1.0 - _amp / 2.0) + ease * _amp

    usage_scale = USAGE_SCALES.get(pos)
    if "usage" in _stack and usage_delta is not None and usage_scale:
        try:
            delta = float(usage_delta)
        except (TypeError, ValueError):
            delta = 0.0
        # Dead zone: sub-1.0 per-game movement is noise, not a role change.
        if abs(delta) >= 1.0:
            usage = 1.0 + min(1.0, max(-1.0, delta / usage_scale)) * 0.05 * shrink

    status = (injury_status or "").upper()
    if any(k in status for k in ("OUT", "IR", "PUP", "NFI", "DNP")):
        avail = 0.0
        demotion = "out"
    elif "QUESTION" in status or status in ("GTD", "Q"):
        # Display-only: no haircut. Projections already price in most
        # questionable risk, and the tag stays visible via the demotion.
        avail = 1.0
        demotion = "questionable"

    if pos in ("DEF", "DST", "D/ST"):
        # DEF Vegas uses the OPPONENT implied total, inverted (see
        # _vegas_mult); the player's own implied_total is never used.
        if opp_implied_total is not None:
            vegas = _vegas_mult(implied_total, position,
                                opp_implied_total=opp_implied_total)
    elif implied_total is not None:
        try:
            imp = float(implied_total)
        except (TypeError, ValueError):
            imp = None
        if imp is not None:
            vegas = _vegas_mult(imp, position)
    # Rank-based label only: the "Low team total" demotion fires for players on
    # the week's bottom-8 implied-total teams, regardless of the absolute
    # total. The vegas score multiplier above is untouched.
    if low_total_team:
        demotion = demotion or "low_total"

    if bust_rate is not None:
        try:
            floor = min(1.10, max(0.90, 1.0 + (0.5 - float(bust_rate)) * 0.4))
        except (TypeError, ValueError):
            floor = 1.0

    weather = _weather_mult(weather_kind, position)
    if weather < 1.0:
        demotion = demotion or "weather"

    if oline_index is not None:
        try:
            e = max(0.0, min(100.0, float(oline_index))) / 100.0
            # 0.96 (worst line) .. 1.04 (best line); ~1.0 at league-average (50).
            oline = 0.96 + e * 0.08
            if oline < 1.0:
                demotion = demotion or "oline"
        except (TypeError, ValueError):
            oline = 1.0

    if expected_team_plays is not None and league_average_plays:
        try:
            # Pace affects opportunity, but feeds and projections are correlated;
            # apply only half the relative delta and cap the residual at ±5%.
            relative = float(expected_team_plays) / float(league_average_plays) - 1.0
            plays = min(1.05, max(0.95, 1.0 + relative * 0.5))
            if plays < 1.0:
                demotion = demotion or "low_play_volume"
        except (TypeError, ValueError, ZeroDivisionError):
            plays = 1.0
    if role_confidence is not None:
        try:
            confidence = min(1.0, max(0.0, float(role_confidence)))
            # Confidence widens/narrows the range more than it moves the mean.
            role = 0.97 + 0.03 * confidence
            if confidence < 0.45:
                demotion = demotion or "volatile_role"
        except (TypeError, ValueError):
            role = 1.0
    if defensive_injury_impact is not None:
        try:
            # Caller supplies a quality-weighted 0..1 impact; absence is neutral.
            def_inj = 1.0 + 0.03 * min(1.0, max(0.0, float(defensive_injury_impact)))
        except (TypeError, ValueError):
            def_inj = 1.0

    if ("roletrend" in _stack and snap_trend is not None
            and pos in ("RB", "WR", "TE")):
        try:
            # Half strength (0.25 coefficient, +/-4% cap) — see docstring.
            role_trend = min(1.04, max(0.96, 1.0 + 0.25 * float(snap_trend)))
        except (TypeError, ValueError):
            role_trend = 1.0

    # The form x usage product is capped as a unit: hot form and a rising
    # role describe much of the same signal, so together they may move the
    # score at most +/-10% no matter how extreme each factor is alone.
    form_usage = min(1.10, max(0.90, form * usage))
    score = base * form_usage * mu * avail * vegas * floor * weather * oline * plays * role * def_inj * role_trend
    return score, {
        "proj": proj,
        "base": round(base, 2),
        "form": round(form, 3),
        "form_usage": round(form_usage, 3),
        "matchup": round(mu, 3),
        "usage": round(usage, 3),
        "avail": round(avail, 3),
        "vegas": round(vegas, 3),
        "floor": round(floor, 3),
        "weather": round(weather, 3),
        "oline": round(oline, 3),
        "expected_plays": round(plays, 3),
        "role": round(role, 3),
        "def_injuries": round(def_inj, 3),
        "role_trend": round(role_trend, 3),
    }, demotion


#: Close-call surfacing band (2026-12-28): a marginal pair (last
#: starter vs first bench player at a position) is surfaced as a
#: close call only when the pair's modelled win probability sits
#: inside this band. The probabilities themselves are calibrated
#: (graded 2026 Weeks 7-15: Brier 0.2115 on 221 graded calls) -- the
#: defect was volume: with no band, every marginal pair carried a
#: close call, ~3.5 per roster-week, most of them never close. Inside
#: 0.35-0.65 the graded volume falls to ~2.2 per roster-week.
CLOSE_CALL_WIN_PROB_BAND = (0.35, 0.65)


def close_call_in_band(win_prob) -> bool:
    """True when a marginal pair's win probability is genuinely
    close (inside :data:`CLOSE_CALL_WIN_PROB_BAND`, inclusive).
    Missing or junk probabilities are never close calls."""
    try:
        wp = float(win_prob)
    except (TypeError, ValueError):
        return False
    lo, hi = CLOSE_CALL_WIN_PROB_BAND
    return lo <= wp <= hi


#: Playoff start/sit tiebreak band: the marginal pair (last starter vs
#: first bench player at a position) counts as a genuine close call
#: only when the pair's modelled win probability (Normal(proj, sigma),
#: the same model as the close_call payload) sits inside this band.
PLAYOFF_TIEBREAK_BAND = (0.40, 0.60)


def playoff_tiebreak_flip(a: dict, b: dict, *, favourite: bool,
                          win_prob) -> bool:
    """Playoff-only tiebreak for a genuinely close marginal pair.

    ``a`` is the player the start score currently starts, ``b`` the
    first player behind him. Returns True when the pair should swap:
    only inside PLAYOFF_TIEBREAK_BAND (a clear gap is never touched),
    and only when the lean metric reverses the pair. A projected
    favourite leans floor: the low end of each player's own
    ``likely_range``. A projected underdog leans ceiling: the high
    end. Missing range data means no flip, never an invented signal.
    """
    try:
        wp = float(win_prob)
    except (TypeError, ValueError):
        return False
    lo, hi = PLAYOFF_TIEBREAK_BAND
    if wp < lo or wp > hi:
        return False

    def _end(p, idx):
        r = (p or {}).get("likely_range") or ()
        try:
            return float(r[idx])
        except (TypeError, ValueError, IndexError):
            return None

    idx = 0 if favourite else 1
    fa, fb = _end(a, idx), _end(b, idx)
    if fa is None or fb is None:
        return False
    return fb > fa


def likely_range(expected: float, role_confidence: Optional[float] = None) -> tuple[float, float]:
    """Conservative display range; confidence changes width, never fake mean precision."""
    try:
        mean = max(0.0, float(expected))
        confidence = 0.5 if role_confidence is None else min(1.0, max(0.0, float(role_confidence)))
    except (TypeError, ValueError):
        return (0.0, 0.0)
    width = mean * (0.22 + (1.0 - confidence) * 0.18)
    return round(max(0.0, mean - width), 1), round(mean + width, 1)


# ======================================================================
# From utils/game_conditions.py
# ======================================================================

"""Live game-condition signals for start/sit: Vegas totals and weather.

Two enrichments layered on top of the static venue tags (utils.nfl_stadiums):

  * **Vegas implied team total** - from the SportsGameOdds betting lines. The
    game total plus a
    team's spread give its *implied team total*, the single best one-number read
    on how much scoring the market expects from that team this week.

  * **Weather** - from Open-Meteo (a keyless public forecast API), looked up by
    stadium coordinates for the game date. Only meaningful for outdoor venues, so
    domes are skipped. We surface a tag only when conditions are actually
    notable (strong wind, hard cold, real precipitation) - a mild, dry day gets
    no chip.

Design rules that mirror the rest of the app:
  * The pure parsing / math / tagging helpers take plain data and are fully unit
    tested; the network fetchers wrap them with a short on-disk + in-memory TTL
    cache and *never raise* - any failure degrades to None so the caller falls
    back to the static dome/cold tags.
  * Forecasts firm up only a few days out, and betting totals move all week, so
    both are cached briefly and re-fetched, not stored long term.
"""

import logging
import time

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pure helpers (no network) - unit tested directly
# ---------------------------------------------------------------------------

def implied_team_total(game_total: float, team_spread: float) -> Optional[float]:
    """Implied points for a team given the game total and that team's spread.

    A favorite laying 6 in a 44.5-point game is implied for
    44.5/2 - (-6)/2 = 22.25 + 3 = 25.25. Returns None on bad inputs.
    """
    try:
        gt = float(game_total)
        sp = float(team_spread)
    except (TypeError, ValueError):
        return None
    if gt <= 0:
        return None
    return round(gt / 2.0 - sp / 2.0, 1)


def total_tag(implied: Optional[float]) -> Optional[dict]:
    """Chip for an implied team total, or None if unremarkable/unknown.

    Thresholds are league-average anchored (~22-23 implied is a normal team
    total): >= 26 is a strong spot, <= 18 is a dud, the wide middle is unmarked.
    """
    if implied is None:
        return None
    label = f"{implied:g} implied"
    if implied >= 26:
        return {"label": label, "kind": "high", "note": "High team total (Vegas)"}
    if implied <= 18:
        return {"label": label, "kind": "low", "note": "Low team total (Vegas)"}
    return {"label": label, "kind": "mid", "note": "Vegas implied team total"}


def weather_tag(
    dome: bool,
    temp_f: Optional[float],
    wind_mph: Optional[float],
    precip_pct: Optional[float],
) -> Optional[dict]:
    """Notable-weather chip for an outdoor game, or None.

    Domes and benign conditions return None. Priority: wind (most impactful on
    passing/kicking) > precipitation > hard cold. Thresholds are the points where
    fantasy production is actually affected.
    """
    if dome:
        return None
    parts = []
    kind = "weather"
    if wind_mph is not None and wind_mph >= 15:
        parts.append(f"{round(wind_mph)} mph wind")
        kind = "wind"
    if precip_pct is not None and precip_pct >= 60:
        parts.append("rain/snow")
        if kind != "wind":
            kind = "precip"
    if temp_f is not None and temp_f <= 25:
        parts.append(f"{round(temp_f)}°")
        if kind == "weather":
            kind = "cold"
    if not parts:
        return None
    return {"label": " · ".join(parts), "kind": kind, "note": "Notable weather"}


def parse_betting_odds(body) -> dict:
    """Parse a betting-odds `body` into per-team totals/spreads.

    The body is keyed by gameID; each game carries team abbreviations and,
    either at the top level or under a sportsbook sub-dict, a total and home/away
    spreads. We read defensively across the field names books have used
    (totalUnder/totalOver/total, homeTeamSpread/awayTeamSpread) and take the first
    sportsbook when a `sportsBookOdds` list/dict is present.

    Returns ``{TEAM: {"total": float, "spread": float, "implied": float}}``.
    """
    out: dict = {}
    if not isinstance(body, dict):
        return out
    for _gid, game in body.items():
        if not isinstance(game, dict):
            continue
        home = _norm(game.get("homeTeam") or game.get("home") or game.get("teamAbvHome"))
        away = _norm(game.get("awayTeam") or game.get("away") or game.get("teamAbvAway"))
        if not home or not away:
            continue
        odds = _first_book(game)
        total = _to_float(
            odds.get("totalOver") or odds.get("total") or odds.get("totalUnder")
        )
        home_sp = _to_float(odds.get("homeTeamSpread") or odds.get("homeSpread"))
        away_sp = _to_float(odds.get("awayTeamSpread") or odds.get("awaySpread"))
        # If only one spread is present, the other is its negation.
        if home_sp is None and away_sp is not None:
            home_sp = -away_sp
        if away_sp is None and home_sp is not None:
            away_sp = -home_sp
        if total is None:
            continue
        for team, sp in ((home, home_sp), (away, away_sp)):
            if sp is None:
                continue
            out[team] = {
                "total": total,
                "spread": sp,
                "implied": implied_team_total(total, sp),
            }
    return out


def parse_open_meteo_daily(payload, index: int = 0) -> Optional[dict]:
    """Extract {temp_f, wind_mph, precip_pct} from an Open-Meteo daily forecast.

    ``index`` selects the day offset in the returned arrays. Returns None if the
    payload is missing the expected fields.
    """
    if not isinstance(payload, dict):
        return None
    daily = payload.get("daily") or {}
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    winds = daily.get("wind_speed_10m_max") or []
    precip = daily.get("precipitation_probability_max") or []
    if index >= len(highs) or index >= len(winds):
        return None
    hi = _to_float(highs[index]) if index < len(highs) else None
    lo = _to_float(lows[index]) if index < len(lows) else None
    # Game-relevant temp: afternoon/evening runs closer to the daily high; use a
    # high-low blend so a frigid low doesn't overstate a mild-afternoon game.
    temp = None
    if hi is not None and lo is not None:
        temp = round(0.65 * hi + 0.35 * lo, 1)
    elif hi is not None:
        temp = hi
    return {
        "temp_f": temp,
        "wind_mph": _to_float(winds[index]) if index < len(winds) else None,
        "precip_pct": _to_float(precip[index]) if index < len(precip) else None,
    }


# ---------------------------------------------------------------------------
# small internal utils
# ---------------------------------------------------------------------------

def _to_float(v) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _norm(team) -> str:
    from utils.nfl import normalize_team
    return normalize_team(team) if team else ""


def _first_book(game: dict) -> dict:
    """Return the odds dict for a game, unwrapping a sportsBookOdds list/dict."""
    sbo = game.get("sportsBookOdds")
    if isinstance(sbo, list) and sbo and isinstance(sbo[0], dict):
        return sbo[0]
    if isinstance(sbo, dict) and sbo:
        first = next(iter(sbo.values()))
        if isinstance(first, dict):
            return first
    return game  # odds live at the top level


# ---------------------------------------------------------------------------
# Network fetchers (cached, never raise)
# ---------------------------------------------------------------------------

_ODDS_CACHE: dict = {}
_ODDS_TTL = 60 * 60          # betting lines move all week; refresh hourly
_WEATHER_CACHE: dict = {}
_WEATHER_TTL = 60 * 60 * 3   # forecasts change slowly; refresh every few hours


def fetch_week_odds(season: int, week: int, game_dates: "list[str]") -> dict:
    """Vegas implied team totals via SportsGameOdds.

    Returns ``{TEAM: {"implied": float}}`` keyed by canonical team abbreviation,
    or ``{}`` when the provider is unconfigured/unreachable. Never raises.
    The SGO client caches API responses on disk for 1h, so repeated page loads
    within the hour do not hit the provider again.
    """
    try:
        from dashboard_services.market_intelligence.client import SportsGameOddsClient
        from dashboard_services.market_intelligence.team import build_team_environments
    except Exception:
        logger.debug("[game_conditions] market_intelligence import failed", exc_info=True)
        return {}
    try:
        client = SportsGameOddsClient()
        if not client.configured:
            return {}
        dates = sorted(d for d in (game_dates or []) if d)
        if not dates:
            return {}
        from datetime import datetime, timedelta, timezone
        start = datetime.strptime(dates[0], "%Y%m%d").replace(tzinfo=timezone.utc) - timedelta(days=1)
        end = datetime.strptime(dates[-1], "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(days=2)
        events = list(client.iter_nfl_events(
            starts_after=start.isoformat(),
            starts_before=end.isoformat(),
        ))
        envs = build_team_environments(events) or {}
        return {
            team: {"implied": float(data["implied_points"])}
            for team, data in envs.items()
            if data.get("implied_points") is not None
        }
    except Exception:
        logger.debug("[game_conditions] SportsGameOdds odds fetch failed", exc_info=True)
        return {}

def fetch_game_weather(lat: float, lon: float, game_date: str, today: "Optional[str]" = None) -> Optional[dict]:
    """Weather for a stadium on a game date via Open-Meteo. Never raises.

    ``game_date`` / ``today`` are YYYYMMDD strings; the day offset picks the right
    entry from the daily forecast. Returns parsed {temp_f, wind_mph, precip_pct}
    or None (past date, out of forecast range, or any failure).
    """
    ck = (round(float(lat), 3), round(float(lon), 3), str(game_date))
    hit = _WEATHER_CACHE.get(ck)
    if hit and time.time() - hit[0] < _WEATHER_TTL:
        return hit[1]
    offset = _day_offset(game_date, today)
    if offset is None or offset < 0 or offset > 15:
        return None  # only within Open-Meteo's ~16-day forecast horizon
    parsed = None
    try:
        import requests
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat, "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_probability_max",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
            "forecast_days": min(offset + 1, 16), "timezone": "America/New_York",
        }
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            parsed = parse_open_meteo_daily(resp.json(), offset)
    except Exception:
        logger.debug("[game_conditions] weather fetch failed", exc_info=True)
        return None
    _WEATHER_CACHE[ck] = (time.time(), parsed)
    return parsed


def build_week_conditions(
    season: int,
    week: int,
    week_games: "list[tuple]",
    *,
    today: "Optional[str]" = None,
    fetch_weather: bool = True,
) -> dict:
    """Per-team Vegas + weather conditions for a week's games. Never raises.

    ``week_games`` is a list of ``(home_team, away_team, game_date)`` tuples
    (game_date = YYYYMMDD). Returns ``{TEAM: {"implied_total": float|None,
    "weather": tag|None}}`` for every team with a game. Weather is looked up once
    per outdoor venue (domes skipped) and shared by both teams in the game;
    lookups run concurrently and are cached, so a warmed request is instant.
    """
    from utils.nfl import game_environment, normalize_team, stadium_coords

    out: dict = {}
    try:
        game_dates = [gd for _h, _a, gd in week_games if gd]
        odds = fetch_week_odds(season, week, game_dates)

        # One weather lookup per distinct outdoor home venue.
        venue_weather: dict = {}
        if fetch_weather:
            jobs = {}
            for home, _away, gd in week_games:
                hn = normalize_team(home)
                if hn in jobs:
                    continue
                env = game_environment(hn)
                coords = stadium_coords(hn)
                if env and not env.get("dome") and coords:
                    jobs[hn] = (coords[0], coords[1], gd)
            if jobs:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as ex:
                    futs = {
                        ex.submit(fetch_game_weather, lat, lon, gd, today): hn
                        for hn, (lat, lon, gd) in jobs.items()
                    }
                    for fut in futs:
                        hn = futs[fut]
                        try:
                            venue_weather[hn] = fut.result()
                        except Exception:
                            venue_weather[hn] = None

        for home, away, _gd in week_games:
            hn, an = normalize_team(home), normalize_team(away)
            wx = venue_weather.get(hn)  # both teams share the host venue's weather
            wx_tag = None
            if wx:
                wx_tag = weather_tag(False, wx.get("temp_f"), wx.get("wind_mph"), wx.get("precip_pct"))
            for team in (hn, an):
                if not team:
                    continue
                out[team] = {
                    "implied_total": (odds.get(team) or {}).get("implied"),
                    "weather": wx_tag,
                }
    except Exception:
        logger.debug("[game_conditions] build_week_conditions failed", exc_info=True)
        return out
    return out


def _day_offset(game_date: "Optional[str]", today: "Optional[str]") -> Optional[int]:
    """Whole-day offset between two YYYYMMDD strings (game_date - today)."""
    from datetime import datetime
    if not game_date:
        return None
    try:
        gd = datetime.strptime(str(game_date), "%Y%m%d").date()
        if today:
            td = datetime.strptime(str(today), "%Y%m%d").date()
        else:
            td = datetime.now().date()
        return (gd - td).days
    except (ValueError, TypeError):
        return None


# ======================================================================
# From utils/qb_situation.py
# ======================================================================

"""Backup/third-string QB signal for start/sit rows.

Reads the live Sleeper QB depth chart for a team and finds the effective
starter: the lowest depth_chart_order QB expected to play (same "will play"
rule the waiver depth-chart logic uses). When that is the QB2 or deeper, the
team's pass-catchers are catching passes from a backup, which is the signal
this chip carries.

Pure stdlib + utils.waiver_score so it stays importable without Flask.
"""


from utils.waivers import _will_play


def qb_situation_chip(team: Optional[str], depth_index: dict,
                      full_players: dict) -> Optional[dict]:
    """Return a ``{"label", "kind", "note"}`` chip dict, or None.

    Returns None when the QB1 is starting, when the chart is missing or
    incomplete, or on any error, so callers degrade to no chip instead of a
    wrong one.
    """
    if not team or not depth_index:
        return None
    try:
        group = (depth_index or {}).get((str(team).upper(), "QB")) or []
        ranked = []
        for g in group:
            try:
                order = int(g.get("depth_order"))
            except (TypeError, ValueError):
                continue
            ranked.append((order, g))
        if not ranked:
            return None
        ranked.sort(key=lambda t: t[0])
        starter = next((g for _, g in ranked if _will_play(g.get("status"))), None)
        if not starter:
            return None
        order = next(o for o, g in ranked if g is starter)
        if order <= 1:
            return None
        pid = str(starter.get("pid") or "")
        pdata = (full_players or {}).get(pid) or {}
        name = (pdata.get("full_name") or "").strip()
        if order == 2:
            return {"label": "Backup QB", "kind": "qb2",
                    "note": f"{name or 'The backup'} (QB2) is starting for "
                            f"{str(team).upper()} with the starter out"}
        return {"label": "3rd-string QB", "kind": "qb3",
                "note": f"{name or 'A third-stringer'} (QB{order}) is starting for "
                        f"{str(team).upper()} with the top QBs out"}
    except Exception:
        return None
