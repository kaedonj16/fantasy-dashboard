"""RB situational usage bars: touch distribution by game situation.

Computes per-team RB touch (rush attempts + targets) splits across six
situations from nflverse play-by-play data:

1. All Plays
2. Early Downs (1st/2nd down)
3. Goalline (inside the 10 yard line)
4. Short Yardage (3rd/4th down, <=2 yards to go)
5. Third Downs
6. Two Minute Drill (last 2 min of either half)

Play-by-play data is cached in-memory per season (it's ~50MB/season,
so we never fetch per-request).
"""

from __future__ import annotations

import colorsys
import logging
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# In-memory cache: season -> (load_time, pbp DataFrame)
_PBP_CACHE: Dict[int, tuple] = {}
_PBP_LOCK = threading.Lock()
_PBP_TTL = 6 * 3600  # 6 hours
# Season cap: each value is a full-season play-by-play DataFrame (tens of
# MB) and the TTL only gates reuse on read -- expired seasons were never
# evicted, so every season ever requested stayed resident for the life of
# the worker. Usage surfaces overwhelmingly ask for the current and prior
# season; older seasons re-import on demand.
_PBP_CACHE_MAX = 2


def _evict_pbp_cache() -> None:
    """Evict the oldest-stored seasons beyond _PBP_CACHE_MAX.

    Caller must hold _PBP_LOCK."""
    while len(_PBP_CACHE) > _PBP_CACHE_MAX:
        oldest = min(_PBP_CACHE, key=lambda s: _PBP_CACHE[s][0])
        _PBP_CACHE.pop(oldest, None)

# NFL team colors: (primary, secondary, tertiary)
TEAM_COLORS: Dict[str, List[str]] = {
    "ARI": ["#97233F", "#000000", "#FFFFFF"],
    "ATL": ["#A7194B", "#000000", "#A5ACAF"],
    "BAL": ["#241773", "#9E7C0C", "#000000"],
    "BUF": ["#00338D", "#C60C30", "#FFFFFF"],
    "CAR": ["#0085CA", "#101820", "#BFC0BF"],
    "CHI": ["#0B1628", "#C83803", "#4F7FA3"],
    "CIN": ["#FB4F14", "#000000", "#FFFFFF"],
    "CLE": ["#311D00", "#FF3C00", "#FFFFFF"],
    "DAL": ["#003594", "#869397", "#FFFFFF"],
    "DEN": ["#FB4F14", "#002244", "#FFFFFF"],
    "DET": ["#0076B6", "#B0B7BC", "#000000"],
    "GB": ["#203731", "#FFB612", "#FFFFFF"],
    "HOU": ["#03202F", "#A7194B", "#FFFFFF"],
    "IND": ["#002C5F", "#A2AAAD", "#FFFFFF"],
    "JAX": ["#006778", "#D7A22B", "#101820"],
    "KC": ["#E31837", "#FFB81C", "#FFFFFF"],
    "LAC": ["#0080C6", "#FFC20E", "#FFFFFF"],
    "LAR": ["#003594", "#FFA300", "#FFFFFF"],
    "LV": ["#000000", "#A5ACAF", "#FFFFFF"],
    "MIA": ["#008E97", "#FC4C02", "#005778"],
    "MIN": ["#4F2683", "#FFC62F", "#FFFFFF"],
    "NE": ["#002244", "#C60C30", "#B0B7BC"],
    "NO": ["#D3BC8D", "#101820", "#FFFFFF"],
    "NYG": ["#0B2265", "#A7194B", "#A5ACAF"],
    "NYJ": ["#125740", "#FFFFFF", "#000000"],
    "PHI": ["#004C54", "#A5ACAF", "#000000"],
    "PIT": ["#FFB612", "#101820", "#FFFFFF"],
    "SEA": ["#002244", "#69BE28", "#A5ACAF"],
    "SF": ["#AA0000", "#B3995D", "#FFFFFF"],
    "TB": ["#D50A0A", "#34302B", "#FF7900"],
    "TEN": ["#0C2340", "#4B92DB", "#C8102E"],
    "WAS": ["#5A1414", "#FFB612", "#FFFFFF"],
}

SITUATIONS = [
    ("all", "All Plays"),
    ("early", "Early Downs"),
    ("goalline", "Goalline"),
    ("short", "Short Yardage"),
    ("third", "Third Downs"),
    ("two_min", "Two Minute Drill"),
]


def _is_light_color(hex_color: str) -> bool:
    """Check if a hex color is too light to use for bar segments.

    White and near-white colors are invisible on light backgrounds.
    """
    try:
        h = hex_color.lstrip("#")
        if len(h) != 6:
            return False
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
        return luminance > 0.82
    except (ValueError, TypeError):
        return False


def _hls_shade(hex_color: str, lightness: float) -> str:
    """Return hex_color re-rendered at a fixed HLS lightness (same hue/sat)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hue, _light, sat = colorsys.rgb_to_hls(r, g, b)
    r2, g2, b2 = colorsys.hls_to_rgb(hue, lightness, max(sat, 0.35))
    return "#%02X%02X%02X" % (round(r2 * 255), round(g2 * 255), round(b2 * 255))


def _build_player_color_map(team: str, player_totals: Dict[str, int]) -> Dict[str, Dict[str, Any]]:
    """Assign a fixed, distinct team color to each player, ranked by usage.

    Every player gets a DISTINCT color: cycling the team's 3-color palette
    (the old behavior) gave two players the same color and left one player
    with white, whose segment and number are invisible on the light card.
    When more players need colors than the palette's usable (non-light)
    colors, too-light palette entries are dropped and the palette is
    extended with deterministic HLS shades of the usable base colors. The
    top player keeps the primary color and the second the secondary, as
    before. Each player keeps the same color in every situation.

    Returns: {gsis_id: {"color": str, "light": bool}}
    """
    colors = TEAM_COLORS.get(team, ["#3B82F6", "#1E40AF", "#93C5F6"])
    if not colors:
        colors = ["#3B82F6"]
    ranked_pids = sorted(
        player_totals.keys(), key=lambda pid: (-player_totals[pid], str(pid))
    )
    usable = [c for c in colors if not _is_light_color(c)] or list(colors)
    assigned = list(usable)
    if len(ranked_pids) > len(assigned):
        def _rgb(hex_color: str):
            h = hex_color.lstrip("#")
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

        def _too_close(cand: str) -> bool:
            # A shade at a lightness near a base color's own lightness can
            # land within a step or two of that base color: a different hex
            # string, but the same color to a reader. Require real distance.
            cr, cg, cb = _rgb(cand)
            for other in assigned:
                orr, og, ob = _rgb(other)
                if (cr - orr) ** 2 + (cg - og) ** 2 + (cb - ob) ** 2 < 40 ** 2:
                    return True
            return False

        for lightness in (0.28, 0.42, 0.18, 0.55, 0.65, 0.36, 0.48):
            for base in usable:
                if len(assigned) >= len(ranked_pids):
                    break
                try:
                    cand = _hls_shade(base, lightness)
                except (ValueError, TypeError):
                    continue
                if _is_light_color(cand) or _too_close(cand):
                    continue
                assigned.append(cand)
            if len(assigned) >= len(ranked_pids):
                break
    color_map: Dict[str, Dict[str, Any]] = {}
    for i, pid in enumerate(ranked_pids):
        color = assigned[i % len(assigned)]
        color_map[pid] = {"color": color, "light": _is_light_color(color)}
    return color_map


# Cache for position GSIS IDs: (team, positions_key) -> set of gsis_id
_POS_GSIS_CACHE: Dict[tuple, set] = {}
_POS_GSIS_LOCK = threading.Lock()


# Cache for roster-based position GSIS IDs: (season, team, positions_key) -> set of gsis_id
_ROSTER_POS_CACHE: Dict[tuple, set] = {}
_ROSTER_POS_LOCK = threading.Lock()


def _get_position_gsis_ids_from_rosters(season: int, team: str, positions: List[str]) -> set:
    """Get GSIS IDs of players at given positions from nflverse roster data.

    Uses nfl_data_py seasonal rosters (weekly as fallback). This is the most
    reliable source: same data provider as the play-by-play, no DB or crosswalk
    needed, keyed directly by GSIS ID. Returns empty set if unavailable.
    """
    team = str(team or "").upper().strip()
    pos_set = {str(p).upper().strip() for p in positions}
    key = (season, team, tuple(sorted(pos_set)))
    with _ROSTER_POS_LOCK:
        if key in _ROSTER_POS_CACHE:
            return _ROSTER_POS_CACHE[key]

    result: set = set()
    try:
        import nfl_data_py as nfl  # optional dependency
        df = None
        for fn in ("import_seasonal_rosters", "import_weekly_rosters", "import_rosters"):
            f = getattr(nfl, fn, None)
            if f is None:
                continue
            try:
                df = f([season])
            except Exception:
                df = None
            if df is not None and not df.empty:
                break
        if df is not None and not df.empty:
            # Weekly rosters carry a week column; keep the latest per player so
            # a mid-season move resolves to the team they finished on.
            if "week" in df.columns:
                df = df.sort_values("week").groupby("player_id", as_index=False).last()
            for _, row in df.iterrows():
                gsis = row.get("player_id")
                if gsis is None:
                    gsis = row.get("gsis_id")
                pos = row.get("position")
                tm = row.get("team")
                if gsis is None or pos is None or tm is None:
                    continue
                if str(tm).upper().strip() == team and str(pos).upper().strip() in pos_set:
                    gsis = str(gsis).strip()
                    if gsis and gsis.lower() != "nan":
                        result.add(gsis)
    except Exception as e:
        logger.warning("[rb_usage] roster position lookup failed for %s %s: %s", team, positions, e)

    with _ROSTER_POS_LOCK:
        _ROSTER_POS_CACHE[key] = result
    return result


def _get_position_gsis_ids_from_db(team: str, positions: List[str]) -> set:
    """Get GSIS IDs of players at given positions via GSIS-to-Sleeper crosswalk + DB.

    Fallback when nflverse roster data is unavailable. Uses lazy imports to
    avoid circular dependencies. Returns empty set if the crosswalk or players
    table is unavailable.
    """
    team = str(team or "").upper().strip()
    key = (team, tuple(sorted(positions)))
    with _POS_GSIS_LOCK:
        if key in _POS_GSIS_CACHE:
            return _POS_GSIS_CACHE[key]

    pos_ids: set = set()
    try:
        from data_building.external_data.nflverse_metrics import _gsis_to_sleeper
        crosswalk = _gsis_to_sleeper()
        if not crosswalk:
            return pos_ids

        try:
            from dashboard_services.db import get_conn
            conn = get_conn()
            if conn:
                try:
                    cur = conn.cursor()
                    placeholders = ",".join(["%s"] * len(positions))
                    cur.execute(
                        f"SELECT sleeper_id, position FROM players WHERE team = %s AND position IN ({placeholders})",
                        (team, *positions),
                    )
                    target_sleeper_ids = {str(row[0]) for row in cur.fetchall()}
                    # Invert crosswalk: sleeper_id -> gsis_id
                    sleeper_to_gsis = {v: k for k, v in crosswalk.items()}
                    for sid in target_sleeper_ids:
                        gsis = sleeper_to_gsis.get(sid)
                        if gsis:
                            pos_ids.add(gsis)
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
        except Exception:
            pass
    except Exception:
        pass

    with _POS_GSIS_LOCK:
        _POS_GSIS_CACHE[key] = pos_ids
    return pos_ids


def _get_position_gsis_ids(team: str, positions: List[str], season: Optional[int] = None) -> set:
    """Get GSIS IDs of players at given positions on a team.

    Tries sources in order of reliability:
    1. nflverse roster data (same provider as play-by-play, no DB needed)
    2. GSIS-to-Sleeper crosswalk + players table (DB fallback)

    Only returns empty (no filtering) if both sources fail; logs a warning
    so silent fail-open is visible in production logs.
    """
    if season:
        ids = _get_position_gsis_ids_from_rosters(season, team, positions)
        if ids:
            return ids
        logger.warning(
            "[rb_usage] roster lookup empty for %s %s season %s; trying DB fallback",
            team, positions, season,
        )
    ids = _get_position_gsis_ids_from_db(team, positions)
    if ids:
        return ids
    logger.warning(
        "[rb_usage] position lookup failed for %s %s (no roster or DB data); "
        "showing unfiltered",
        team, positions,
    )
    return set()


# Cache for league-wide RB GSIS IDs: season -> {team: set of gsis_id}
_RB_BY_TEAM_CACHE: Dict[int, Dict[str, set]] = {}


def _get_rb_gsis_ids_by_team(season: int) -> Dict[str, set]:
    """Map team -> GSIS IDs of roster RBs for a season, with one roster fetch.

    The league-wide situational leaderboard needs RB filtering for all 32
    teams; fetching per team would repeat the same roster download 32 times.
    Returns {} when rosters are unavailable (callers fail open to unfiltered).
    """
    with _ROSTER_POS_LOCK:
        if season in _RB_BY_TEAM_CACHE:
            return _RB_BY_TEAM_CACHE[season]

    by_team: Dict[str, set] = {}
    try:
        import nfl_data_py as nfl  # optional dependency
        df = None
        for fn in ("import_seasonal_rosters", "import_weekly_rosters", "import_rosters"):
            f = getattr(nfl, fn, None)
            if f is None:
                continue
            try:
                df = f([season])
            except Exception:
                df = None
            if df is not None and not df.empty:
                break
        if df is not None and not df.empty:
            # Weekly rosters carry a week column; keep the latest per player so
            # a mid-season move resolves to the team they finished on.
            if "week" in df.columns:
                df = df.sort_values("week").groupby("player_id", as_index=False).last()
            for _, row in df.iterrows():
                gsis = row.get("player_id")
                if gsis is None:
                    gsis = row.get("gsis_id")
                pos = row.get("position")
                tm = row.get("team")
                if gsis is None or pos is None or tm is None:
                    continue
                if str(pos).upper().strip() != "RB":
                    continue
                gsis = str(gsis).strip()
                tm = str(tm).upper().strip()
                if gsis and gsis.lower() != "nan" and tm:
                    by_team.setdefault(tm, set()).add(gsis)
    except Exception as e:
        logger.warning(
            "[rb_usage] league-wide RB roster lookup failed for season %s: %s",
            season, e,
        )

    with _ROSTER_POS_LOCK:
        _RB_BY_TEAM_CACHE[season] = by_team
    return by_team


def _load_pbp(season: int):
    """Load play-by-play DataFrame for a season, cached in memory."""
    now = time.time()
    with _PBP_LOCK:
        cached = _PBP_CACHE.get(season)
        if cached and now - cached[0] < _PBP_TTL:
            return cached[1]

    try:
        import nfl_data_py as nfl
        pbp = nfl.import_pbp_data(
            [season],
            columns=[
                "game_id", "play_id", "week", "season_type",
                "posteam", "defteam",
                "down", "ydstogo", "yardline_100",
                "qtr", "game_half", "game_seconds_remaining",
                "play_type",
                "rusher_player_id", "rusher_player_name",
                "receiver_player_id", "receiver_player_name",
                "rush_attempt", "pass_attempt", "complete_pass",
            ],
            downcast=True,
        )
    except Exception:
        return None

    if pbp is None or pbp.empty:
        return None

    with _PBP_LOCK:
        _PBP_CACHE[season] = (now, pbp)
        _evict_pbp_cache()
    return pbp


def _is_rb_touch(row, rush_only: bool = False) -> Optional[str]:
    """Return the GSIS player id if this play is an RB touch, else None.

    rush_only=True counts rushing attempts only, excluding receptions.
    """
    # Rush attempt by anyone (we filter to RBs by name matching later,
    # but rusher_player_id is the key)
    if row.get("rush_attempt") == 1:
        pid = row.get("rusher_player_id")
        if pid and str(pid) != "nan":
            return str(pid).strip()
    if rush_only:
        return None
    # Completed pass to receiver
    if row.get("pass_attempt") == 1 and row.get("complete_pass") == 1:
        pid = row.get("receiver_player_id")
        if pid and str(pid) != "nan":
            return str(pid).strip()
    return None


def _situation_keys(row) -> List[str]:
    """Return which situation buckets this play belongs to."""
    keys = ["all"]
    down = row.get("down")
    ydstogo = row.get("ydstogo")
    yardline_100 = row.get("yardline_100")
    gsr = row.get("game_seconds_remaining")

    try:
        down = int(down) if down is not None else None
    except (ValueError, TypeError):
        down = None
    try:
        ydstogo = float(ydstogo) if ydstogo is not None else None
    except (ValueError, TypeError):
        ydstogo = None
    try:
        yardline_100 = float(yardline_100) if yardline_100 is not None else None
    except (ValueError, TypeError):
        yardline_100 = None
    try:
        gsr = float(gsr) if gsr is not None else None
    except (ValueError, TypeError):
        gsr = None

    if down in (1, 2):
        keys.append("early")
    if down == 3:
        keys.append("third")
    if yardline_100 is not None and yardline_100 <= 10:
        keys.append("goalline")
    if down in (3, 4) and ydstogo is not None and ydstogo <= 2:
        keys.append("short")
    # Two minute drill: last 2 min of either half (120 seconds)
    if gsr is not None:
        # game_seconds_remaining counts down from 3600 (full game)
        # First half: 1800-3600, second half: 0-1800
        # Last 2 min of 1st half: 1800 <= gsr <= 1920
        # Last 2 min of 2nd half: 0 <= gsr <= 120
        if (1800 <= gsr <= 1920) or (0 <= gsr <= 120):
            keys.append("two_min")

    return keys


def _compute_team_buckets(pbp, team: str, week: Optional[int] = None,
                          week_start: Optional[int] = None,
                          week_end: Optional[int] = None,
                          rush_only: bool = False) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Accumulate touches per situation per player for one team.

    week=None aggregates the full season; a single week filters to it;
    week_start/week_end restrict to that inclusive range. rush_only=True
    counts rushing attempts only, excluding receptions.

    Returns: situation_key -> {gsis_id: {"name": str, "touches": int}}
    """
    # Filter to this team's offensive plays (regular season; full season if
    # week is None)
    mask = (pbp["posteam"] == team) & (pbp["season_type"] == "REG")
    if week_start is not None and week_end is not None:
        mask = mask & (pbp["week"] >= week_start) & (pbp["week"] <= week_end)
    elif week is not None:
        mask = mask & (pbp["week"] == week)
    df = pbp[mask]
    buckets: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k, _ in SITUATIONS}
    if df.empty:
        return buckets

    for _, row in df.iterrows():
        pid = _is_rb_touch(row, rush_only=rush_only)
        if not pid:
            continue
        # Get player name from rusher or receiver name
        name = row.get("rusher_player_name") or row.get("receiver_player_name") or pid
        name = str(name).strip()
        for key in _situation_keys(row):
            b = buckets[key]
            if pid not in b:
                b[pid] = {"name": name, "touches": 0}
            b[pid]["touches"] += 1
    return buckets


def get_all_player_situational_shares(
    season: int,
    week: Optional[int] = None,
    week_start: Optional[int] = None,
    week_end: Optional[int] = None,
    rush_only: bool = False,
    last_n_games: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute per-player situational touch shares for all teams.

    week=None aggregates the full season; a single week filters to it;
    week_start/week_end restrict to that inclusive range. rush_only=True
    counts rushing attempts only, excluding receptions.

    ``last_n_games`` replaces any calendar window with a per-player one:
    each player's shares are computed over his own N most recent game
    weeks (weeks in which he recorded a touch), with the team totals
    taken over those same weeks for that player, and the entry gains a
    "games" count of the weeks included. Bye weeks and missed games
    reach further back instead of shrinking the sample.

    Only roster RBs are counted, so WR/TE/QB touches never enter the
    shares (and no non-RB is ever labeled RB downstream). Fail-open to
    unfiltered when roster data is unavailable.

    Returns: {gsis_id: {"name": str, "team": str,
                        "goalline_share": float, "short_yardage_share": float,
                        "third_down_share": float, "early_down_share": float,
                        "two_minute_share": float}}
    Shares are 0-100 percentages of the player's team RB touches in that
    situation. Used by Advanced Metrics leaderboards.
    """
    pbp = _load_pbp(season)
    if pbp is None:
        return {}

    # Map situation keys to output metric keys (skip "all")
    key_map = {
        "goalline": "goalline_share",
        "short": "short_yardage_share",
        "third": "third_down_share",
        "early": "early_down_share",
        "two_min": "two_minute_share",
    }

    rb_by_team = _get_rb_gsis_ids_by_team(season)

    result: Dict[str, Dict[str, float]] = {}
    teams = pbp["posteam"].dropna().unique()

    def _rb_filtered(buckets, team):
        # RB-only: shares are of team RB touches, so exclude WR/TE/QB touches.
        # Fail-open when roster data is unavailable.
        rb_ids = rb_by_team.get(team)
        if rb_ids:
            for key in buckets:
                buckets[key] = {
                    pid: p for pid, p in buckets[key].items() if pid in rb_ids
                }
        return buckets

    if last_n_games:
        # Per-week buckets first; each player then selects his own N most
        # recent game weeks from the weeks he actually touched the ball.
        n = int(last_n_games)
        season_weeks = set()
        for w in pbp["week"].dropna().unique():
            try:
                season_weeks.add(int(w))
            except (TypeError, ValueError):
                continue
        for team in teams:
            team = str(team).strip()
            if not team:
                continue
            weekly = []
            for w in sorted(season_weeks):
                b = _rb_filtered(
                    _compute_team_buckets(pbp, team, week=w, rush_only=rush_only),
                    team)
                if any(b[k] for k in b):
                    weekly.append((w, b))
            if not weekly:
                continue
            # Player -> [(week, buckets)] in ascending week order, plus the
            # display name from his "all" bucket entries.
            appearances: Dict[str, list] = {}
            names: Dict[str, str] = {}
            for w, b in weekly:
                for pid, entry in b["all"].items():
                    appearances.setdefault(pid, []).append((w, b))
                    names.setdefault(pid, entry["name"])
            for pid, apps in appearances.items():
                picked = apps[-n:]
                picked_weeks = {w for w, _ in picked}
                for sit_key, metric_key in key_map.items():
                    touches = 0
                    total = 0
                    for w, b in weekly:
                        if w not in picked_weeks:
                            continue
                        entry = b[sit_key].get(pid)
                        if entry:
                            touches += entry["touches"]
                        total += sum(p["touches"] for p in b[sit_key].values())
                    if total == 0:
                        continue
                    if pid not in result:
                        result[pid] = {"name": names.get(pid) or pid,
                                       "team": team, "games": len(picked)}
                    result[pid][metric_key] = round(100.0 * touches / total, 1)
        # Fill missing situations with 0.0
        for pid in result:
            for metric_key in key_map.values():
                result[pid].setdefault(metric_key, 0.0)
        return result

    for team in teams:
        team = str(team).strip()
        if not team:
            continue
        buckets = _rb_filtered(
            _compute_team_buckets(
                pbp, team, week, week_start, week_end, rush_only=rush_only),
            team)
        # For each situation, compute each player's share of team touches
        for sit_key, metric_key in key_map.items():
            b = buckets[sit_key]
            total = sum(p["touches"] for p in b.values())
            if total == 0:
                continue
            for pid, p in b.items():
                if pid not in result:
                    result[pid] = {"name": p["name"], "team": team}
                result[pid][metric_key] = round(100.0 * p["touches"] / total, 1)

    # Fill missing situations with 0.0
    for pid in result:
        for metric_key in key_map.values():
            result[pid].setdefault(metric_key, 0.0)
    return result


def get_team_rb_usage(team: str, season: int, week: Optional[int] = None) -> Dict[str, Any]:
    """Compute RB touch distribution by situation for a team.

    week=None aggregates the full season; otherwise filters to that week.

    Returns:
        {
            "team": "CHI",
            "season": 2026,
            "week": 4,
            "situations": [
                {
                    "key": "all",
                    "label": "All Plays",
                    "total": 93,
                    "segments": [
                        {"name": "D'Andre Swift", "touches": 50, "pct": 54, "color": "#0B1628"},
                        ...
                    ]
                },
                ...
            ]
        }
    """
    team = str(team or "").upper().strip()
    if not team:
        return {"team": team, "season": season, "week": week, "situations": []}

    pbp = _load_pbp(season)
    if pbp is None:
        return {"team": team, "season": season, "week": week,
                "situations": [], "error": "play-by-play unavailable"}

    buckets = _compute_team_buckets(pbp, team, week)
    if not any(buckets[k] for k, _ in SITUATIONS):
        return {"team": team, "season": season, "week": week, "situations": []}

    # Filter to RBs only (exclude WRs, TEs, QBs who may have touches).
    # Fail-open: if we can't determine positions, show all.
    rb_ids = _get_position_gsis_ids(team, ["RB"], season=season)
    if rb_ids:
        for key in buckets:
            buckets[key] = {
                pid: p for pid, p in buckets[key].items() if pid in rb_ids
            }
        if not any(buckets[k] for k, _ in SITUATIONS):
            return {"team": team, "season": season, "week": week, "situations": []}

    # Get fixed per-player team colors, ranked by All Plays touches only.
    # Summing every situation bucket would count each play several times
    # (the buckets overlap), which can rank a situational player above the
    # back he trails on total touches. Each player keeps the same color in
    # every situation.
    player_totals: Dict[str, int] = {
        pid: p["touches"] for pid, p in buckets.get("all", {}).items()
    }
    color_map = _build_player_color_map(team, player_totals)

    situations = []
    for key, label in SITUATIONS:
        b = buckets[key]
        total = sum(p["touches"] for p in b.values())
        if total == 0:
            situations.append({
                "key": key, "label": label, "total": 0, "segments": [],
            })
            continue
        # Sort by touches desc, take top 5, rest grouped into unlabeled grey
        ranked = sorted(b.items(), key=lambda x: -x[1]["touches"])
        segments = []
        for pid, p in ranked[:5]:
            pct = round(100 * p["touches"] / total)
            cinfo = color_map.get(pid, {"color": "#9CA3AF", "light": False})
            segments.append({
                "name": p["name"],
                "touches": p["touches"],
                "pct": pct,
                "color": cinfo["color"],
                "light": cinfo["light"],
            })
        rest_touches = sum(p["touches"] for _, p in ranked[5:])
        if rest_touches > 0:
            segments.append({
                "name": "",
                "touches": rest_touches,
                "pct": round(100 * rest_touches / total),
                "color": "#9CA3AF",
                "light": False,
                "unlabeled": True,
            })
        situations.append({
            "key": key, "label": label, "total": total, "segments": segments,
        })

    return {
        "team": team,
        "season": season,
        "week": week,
        "situations": situations,
    }


def _is_receiver_target(row) -> Optional[str]:
    """Return the GSIS player id if this play is a pass target, else None.

    Counts all pass attempts (targets), not just completions, since target
    share is about opportunities.
    """
    if row.get("pass_attempt") == 1:
        pid = row.get("receiver_player_id")
        if pid and str(pid) != "nan":
            return str(pid).strip()
    return None


def _compute_team_receiving_buckets(pbp, team: str, week: Optional[int] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Accumulate targets per situation per player for one team.

    week=None aggregates the full season; otherwise filters to that week.

    Returns: situation_key -> {gsis_id: {"name": str, "targets": int}}
    """
    # Filter to this team's offensive plays (regular season; full season if
    # week is None)
    mask = (pbp["posteam"] == team) & (pbp["season_type"] == "REG")
    if week is not None:
        mask = mask & (pbp["week"] == week)
    df = pbp[mask]
    buckets: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k, _ in SITUATIONS}
    if df.empty:
        return buckets

    for _, row in df.iterrows():
        pid = _is_receiver_target(row)
        if not pid:
            continue
        name = row.get("receiver_player_name") or pid
        name = str(name).strip()
        for key in _situation_keys(row):
            b = buckets[key]
            if pid not in b:
                b[pid] = {"name": name, "targets": 0}
            b[pid]["targets"] += 1
    return buckets


def get_team_receiving_usage(team: str, season: int, week: Optional[int] = None) -> Dict[str, Any]:
    """Compute WR/TE target distribution by situation for a team.

    week=None aggregates the full season; otherwise filters to that week.

    Returns:
        {
            "team": "BUF",
            "season": 2026,
            "week": 4,
            "situations": [
                {
                    "key": "all",
                    "label": "All Plays",
                    "total": 35,
                    "segments": [
                        {"name": "Khalil Shakir", "targets": 12, "pct": 34, "color": "#00338D"},
                        ...
                    ]
                },
                ...
            ]
        }
    """
    team = str(team or "").upper().strip()
    if not team:
        return {"team": team, "season": season, "week": week, "situations": []}

    pbp = _load_pbp(season)
    if pbp is None:
        return {"team": team, "season": season, "week": week,
                "situations": [], "error": "play-by-play unavailable"}

    buckets = _compute_team_receiving_buckets(pbp, team, week)
    if not any(buckets[k] for k, _ in SITUATIONS):
        return {"team": team, "season": season, "week": week, "situations": []}

    # Filter to WR/TE only (exclude RBs, QBs). Fail-open: no filtering if unavailable.
    wr_te_ids = _get_position_gsis_ids(team, ["WR", "TE"], season=season)
    if wr_te_ids:
        for key in buckets:
            buckets[key] = {
                pid: p for pid, p in buckets[key].items() if pid in wr_te_ids
            }
        if not any(buckets[k] for k, _ in SITUATIONS):
            return {"team": team, "season": season, "week": week, "situations": []}

    # Get fixed per-player team colors, ranked by All Plays targets only
    # (the situation buckets overlap, so summing them double-counts plays).
    # Each player keeps the same color in every situation.
    player_totals: Dict[str, int] = {
        pid: p["targets"] for pid, p in buckets.get("all", {}).items()
    }
    color_map = _build_player_color_map(team, player_totals)

    situations = []
    for key, label in SITUATIONS:
        b = buckets[key]
        total = sum(p["targets"] for p in b.values())
        if total == 0:
            situations.append({
                "key": key, "label": label, "total": 0, "segments": [],
            })
            continue
        # Sort by targets desc, take top 5, rest grouped into unlabeled grey
        ranked = sorted(b.items(), key=lambda x: -x[1]["targets"])
        segments = []
        for pid, p in ranked[:5]:
            pct = round(100 * p["targets"] / total)
            cinfo = color_map.get(pid, {"color": "#9CA3AF", "light": False})
            segments.append({
                "name": p["name"],
                "targets": p["targets"],
                "pct": pct,
                "color": cinfo["color"],
                "light": cinfo["light"],
            })
        rest_targets = sum(p["targets"] for _, p in ranked[5:])
        if rest_targets > 0:
            segments.append({
                "name": "",
                "targets": rest_targets,
                "pct": round(100 * rest_targets / total),
                "color": "#9CA3AF",
                "light": False,
                "unlabeled": True,
            })
        situations.append({
            "key": key, "label": label, "total": total, "segments": segments,
        })

    return {
        "team": team,
        "season": season,
        "week": week,
        "situations": situations,
    }
