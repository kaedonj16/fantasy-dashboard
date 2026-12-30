"""
Database query helper functions for the breakout engine.

Provides functions to fetch data needed for component score calculations:
- Vacated opportunity by team/position
- Roster changes (departures and arrivals)
- Player advanced metrics
- Player usage history
- Team statistics
"""

import logging
import json
import os
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

from dashboard_services.db import get_conn
from .config import (
    ROSTER_CHANGES_TABLE,
    VACATED_OPPORTUNITY_TABLE,
    PLAYER_ADVANCED_METRICS_TABLE,
    BREAKOUT_SCORES_TABLE
)
from data_building.breakout_opportunity_guard import roster_changes_cover_season

_ROSTER_CHANGES_COLUMNS_ENSURED = False


def count_roster_changes_for_season(season: int) -> int:
    """How many roster_changes rows exist for `season`. 0 on any DB error."""
    if season is None:
        return 0
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT COUNT(*) AS n FROM {ROSTER_CHANGES_TABLE} WHERE season = %s",
                    [int(season)],
                )
                row = cur.fetchone() or {}
                return int(row.get("n") or 0)
    except Exception:
        logging.getLogger(__name__).debug(
            "roster_changes count failed", exc_info=True)
        return 0


def opportunity_data_ready(season) -> bool:
    """False when this season has no roster-change rows (or the count failed)."""
    if season is None:
        return False
    return roster_changes_cover_season(count_roster_changes_for_season(season))


def _ensure_roster_changes_columns(conn) -> None:
    """Idempotently add newer optional columns to roster_changes so SELECTs that
    reference them don't fail on databases created before those columns existed
    (which, inside the batch loader's try/except, would otherwise zero out every
    competition signal). Runs at most once per process."""
    global _ROSTER_CHANGES_COLUMNS_ENSURED
    if _ROSTER_CHANGES_COLUMNS_ENSURED:
        return
    try:
        conn.execute(
            f"ALTER TABLE {ROSTER_CHANGES_TABLE} "
            f"ADD COLUMN IF NOT EXISTS contract_metadata JSONB"
        )
        conn.commit()
    except Exception:
        logging.getLogger(__name__).debug(
            "ensure roster_changes columns failed", exc_info=True)
    _ROSTER_CHANGES_COLUMNS_ENSURED = True


def get_vacated_opportunity(team: str, position: str, season: int) -> Optional[Dict]:
    """
    Get vacated opportunity for a team/position/season.

    Args:
        team: NFL team abbreviation (e.g., 'TB', 'KC')
        position: Position ('QB', 'RB', 'WR', 'TE')
        season: Season year

    Returns:
        Dictionary with keys:
        - total_targets_vacated
        - total_carries_vacated
        - total_snap_share_vacated
        - departed_players (JSONB list)

        Returns None if no data found
    """
    query = f"""
        SELECT
            total_targets_vacated,
            total_carries_vacated,
            total_snap_share_vacated,
            departed_players
        FROM {VACATED_OPPORTUNITY_TABLE}
        WHERE team = %s
          AND position = %s
          AND season = %s
    """

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (team, position, season))
                row = cur.fetchone()
    except Exception:
        return None

    if not row:
        return None

    return {
        'targets': row['total_targets_vacated'] or 0,
        'carries': row['total_carries_vacated'] or 0,
        'snap_share': row['total_snap_share_vacated'] or 0.0,
        'departed_players': row['departed_players'] or []
    }


def get_departures_by_team_position(
        team: str,
        position: str,
        season: int
) -> List[Dict]:
    """
    Get all player departures for a team/position/season.

    Args:
        team: NFL team abbreviation
        position: Position
        season: Season year

    Returns:
        List of departure dictionaries with keys:
        - player_id
        - player_name
        - change_type ('free_agent', 'trade', 'cut', 'retirement')
        - last_season_targets
        - last_season_carries
        - last_season_snap_share
    """
    query = f"""
        SELECT
            player_id,
            player_name,
            change_type,
            last_season_targets,
            last_season_carries,
            last_season_snap_share,
            last_season_opportunity_share
        FROM {ROSTER_CHANGES_TABLE}
        WHERE old_team = %s
          AND position = %s
          AND season = %s
          AND change_type IN ('free_agent', 'trade', 'cut', 'retirement')
        ORDER BY last_season_targets DESC NULLS LAST, last_season_carries DESC NULLS LAST
    """

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (team, position, season))
                rows = cur.fetchall()
    except Exception:
        return []

    return rows


def get_arrivals_by_team_position(
        team: str,
        position: str,
        season: int
) -> List[Dict]:
    """
    Get all player arrivals for a team/position/season.

    Includes free agent signings, trades, and draft picks.

    Args:
        team: NFL team abbreviation
        position: Position
        season: Season year

    Returns:
        List of arrival dictionaries with keys:
        - player_id
        - player_name
        - change_type ('free_agent', 'trade', 'draft')
        - last_season_targets (if applicable)
        - last_season_carries (if applicable)
        - draft_metadata (if draft pick)
    """
    query = f"""
        SELECT
            player_id,
            player_name,
            change_type,
            last_season_targets,
            last_season_carries,
            last_season_snap_share,
            last_season_opportunity_share,
            draft_metadata,
            contract_metadata
        FROM {ROSTER_CHANGES_TABLE}
        WHERE new_team = %s
          AND position = %s
          AND season = %s
          AND change_type IN ('free_agent', 'trade', 'draft')
        ORDER BY
            CASE
                WHEN change_type = 'draft' THEN (draft_metadata->>'round')::int
                ELSE 999
            END,
            last_season_targets DESC NULLS LAST
    """

    try:
        with get_conn() as conn:
            _ensure_roster_changes_columns(conn)
            with conn.cursor() as cur:
                cur.execute(query, (team, position, season))
                rows = cur.fetchall()
    except Exception:
        return []

    return rows


def get_player_advanced_metrics(
        player_id: str,
        as_of_date: date,
        lookback_days: int = 14
) -> Optional[Dict]:
    """
    Get player's advanced metrics for a specific date or date range.

    The snapshot table's date column is `as_of_date` (there is no `date`
    column). Returns None only when there is genuinely no data: no snapshot
    row on the exact date, or no rows inside the lookback window (an AVG()
    over zero rows yields one all-NULL row, which is translated to None).

    Query ERRORS are not swallowed: they are logged and re-raised. A bad
    column or a broken connection is a programming/ops error and must
    surface, not masquerade as "no data" (that is how the in-season role
    trajectory silently scored neutral for every player). Callers that can
    legitimately run without snapshot data handle the raise at their call
    site.
    """
    try:
        if lookback_days > 0:
            # Get average over lookback window
            start_date = as_of_date - timedelta(days=lookback_days)

            query = f"""
                SELECT
                    AVG(snap_share) as snap_share,
                    AVG(opportunity_share) as opportunity_share,
                    AVG(red_zone_usage) as red_zone_usage,
                    AVG(role_score) as role_score,
                    AVG(yards_per_target) as yards_per_target,
                    AVG(yards_per_carry) as yards_per_carry,
                    AVG(catch_rate) as catch_rate
                FROM {PLAYER_ADVANCED_METRICS_TABLE}
                WHERE player_id = %s
                  AND as_of_date >= %s
                  AND as_of_date <= %s
            """

            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (player_id, start_date, as_of_date))
                    row = cur.fetchone()
        else:
            # Get exact date
            query = f"""
                SELECT
                    snap_share,
                    opportunity_share,
                    red_zone_usage,
                    role_score,
                    yards_per_target,
                    yards_per_carry,
                    catch_rate,
                    yards_per_reception,
                    target_quality_score,
                    yards_per_touch
                FROM {PLAYER_ADVANCED_METRICS_TABLE}
                WHERE player_id = %s
                  AND as_of_date = %s
            """

            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (player_id, as_of_date))
                    row = cur.fetchone()
    except Exception:
        logging.getLogger(__name__).error(
            "get_player_advanced_metrics query failed for player %s "
            "(as_of_date=%s, lookback_days=%s)",
            player_id, as_of_date, lookback_days, exc_info=True)
        raise

    if not row:
        return None

    result = dict(row)
    if lookback_days > 0 and all(v is None for v in result.values()):
        # AVG() over zero matching rows returns one all-NULL row rather
        # than no row: that is genuinely "no data in window", not an error.
        return None
    return result


# =============================================================================
# WEEKLY TRAJECTORY WINDOWS (in-season role trajectory data path)
# =============================================================================

_WEEKLY_SHARE_SERIES_CACHE: Dict[int, Dict[str, List[Dict]]] = {}


def clear_weekly_trajectory_cache() -> None:
    """Drop the per-season weekly share series cache (tests / manual use)."""
    _WEEKLY_SHARE_SERIES_CACHE.clear()


def _weekly_num(value) -> float:
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _weekly_share_series(season: int) -> Dict[str, List[Dict]]:
    """Per-player weekly share series for a season, cached per process.

    Built once per season from player_weekly_metrics (via
    weekly_metrics.get_weekly_series_by_player). Each entry is
    {week, snap_share, opportunity_share, red_zone_share, snaps, targets,
    carries, opportunities} with shares as 0-1 fractions:

    - snap_share: snap_pct / 100 (None when the week has no snap data).
    - opportunity_share: (targets + carries) over the TEAM's weekly
      targets + carries. Team totals sum the team's skill-player rows -
      the same approximation build_weekly_metrics uses for target/carry
      share - attributed with team_for_week so a traded player counts
      toward the team he played for that week.
    - red_zone_share: (rz_targets + rz_carries) over the team's weekly
      red-zone opportunities, same attribution. None when the team had
      no red-zone opportunities that week (share undefined, not zero).
    """
    season = int(season)
    cached = _WEEKLY_SHARE_SERIES_CACHE.get(season)
    if cached is not None:
        return cached

    # Lazy imports: weekly_metrics pulls Sleeper fetch machinery and the
    # team-history maps; db_helpers is imported by paths that must stay
    # light (same pattern as components' get_recent_momentum import).
    from data_building.weekly_metrics import get_weekly_series_by_player
    from data_building.external_data.player_team_history import team_for_week

    by_player = get_weekly_series_by_player(season, 99)

    team_of: Dict[Tuple[str, int], Optional[str]] = {}
    team_opp: Dict[Tuple[str, int], float] = {}
    team_rz: Dict[Tuple[str, int], float] = {}
    for pid, rows in by_player.items():
        for row in rows:
            week = int(row.get("week") or 0)
            team = team_for_week(pid, season, week)
            team_of[(str(pid), week)] = team
            if not team:
                continue
            opp = _weekly_num(row.get("targets")) + _weekly_num(row.get("carries"))
            rz = _weekly_num(row.get("rz_targets")) + _weekly_num(row.get("rz_carries"))
            team_opp[(team, week)] = team_opp.get((team, week), 0.0) + opp
            team_rz[(team, week)] = team_rz.get((team, week), 0.0) + rz

    series: Dict[str, List[Dict]] = {}
    for pid, rows in by_player.items():
        entries: List[Dict] = []
        for row in rows:
            week = int(row.get("week") or 0)
            team = team_of.get((str(pid), week))
            targets = _weekly_num(row.get("targets"))
            carries = _weekly_num(row.get("carries"))
            opps = targets + carries
            rz_opps = _weekly_num(row.get("rz_targets")) + _weekly_num(row.get("rz_carries"))
            snap_pct = row.get("snap_pct")
            opp_total = team_opp.get((team, week), 0.0) if team else 0.0
            rz_total = team_rz.get((team, week), 0.0) if team else 0.0
            entries.append({
                "week": week,
                "snap_share": (float(snap_pct) / 100.0) if snap_pct is not None else None,
                "opportunity_share": (opps / opp_total) if opp_total > 0 else None,
                "red_zone_share": (rz_opps / rz_total) if rz_total > 0 else None,
                "snaps": _weekly_num(row.get("snaps")),
                "targets": targets,
                "carries": carries,
                "opportunities": opps,
            })
        entries.sort(key=lambda e: e["week"])
        series[str(pid)] = entries

    _WEEKLY_SHARE_SERIES_CACHE[season] = series
    return series


def get_player_weekly_windows(
        player_id: str,
        season: int,
        lookback_days: int = 14
) -> Optional[Dict]:
    """
    Recent-vs-prior weekly usage windows for the in-season trajectory.

    The recent window is the player's latest `lookback_days / 7` active
    weeks; the prior window is the same number of active weeks immediately
    before it (mirroring the old calendar windows: recent lookback_days
    vs the lookback_days before those).

    Returns {"current": {...}, "previous": {...}} where each window dict
    carries snap_share / opportunity_share / red_zone_usage as 0-1
    fraction averages (None when that window has no such data) plus
    sample_size / snaps / opportunities / targets / carries totals and a
    weeks count. Returns None when the player has fewer than 2 active
    weeks, i.e. no comparison exists.
    """
    series = _weekly_share_series(season).get(str(player_id)) or []
    if len(series) < 2:
        return None

    n = len(series)
    window_weeks = max(1, min(int(round(lookback_days / 7.0)), n // 2))
    recent = series[n - window_weeks:]
    prior = series[n - 2 * window_weeks:n - window_weeks]

    def _aggregate(entries: List[Dict]) -> Dict:
        def _avg(key: str) -> Optional[float]:
            vals = [e[key] for e in entries if e.get(key) is not None]
            return (sum(vals) / len(vals)) if vals else None

        return {
            "snap_share": _avg("snap_share"),
            "opportunity_share": _avg("opportunity_share"),
            "red_zone_usage": _avg("red_zone_share"),
            "sample_size": sum(e["opportunities"] for e in entries),
            "snaps": sum(e["snaps"] for e in entries),
            "opportunities": sum(e["opportunities"] for e in entries),
            "targets": sum(e["targets"] for e in entries),
            "carries": sum(e["carries"] for e in entries),
            "weeks": len(entries),
        }

    return {"current": _aggregate(recent), "previous": _aggregate(prior)}


def get_player_previous_season_usage(
        player_id: str,
        season: int
) -> Optional[Dict]:
    """
    Get player's usage statistics from previous season.

    Loads from cache/player_history/usage_rows_{season}.json file.

    Args:
        player_id: Player ID
        season: Season to fetch

    Returns:
        Dictionary with usage stats, or None if not found
    """
    import json
    import os

    # Load from cache/player_history/usage_rows_{season}.json
    cache_path = os.path.join("cache", "player_history", f"usage_rows_{season}.json")

    if not os.path.exists(cache_path):
        return None

    try:
        with open(cache_path, 'r') as f:
            usage_data = json.load(f)

        # Find player by ID
        for player in usage_data:
            if str(player.get('id')) == str(player_id):
                usage = player.get('usage', {})
                if not usage:
                    return None

                # Convert to expected format
                total_targets = usage.get('total_targets', 0) or (usage.get('avg_targets', 0) * usage.get('games', 0))

                return {
                    'player_id': player_id,
                    'position': player.get('position'),
                    'targets': int(total_targets),
                    'receptions': int(usage.get('avg_receptions', 0) * usage.get('games', 0)),
                    'carries': int(usage.get('avg_carries', 0) * usage.get('games', 0)),
                    'snap_share': usage.get('avg_off_snap_pct', 0),
                    'opportunity_share': usage.get('target_share', 0),  # Approximation
                    'yards_per_target': usage.get('avg_rec_yards', 0) / max(usage.get('avg_receptions', 1), 1),
                    'yards_per_carry': usage.get('avg_rush_yards', 0) / max(usage.get('avg_carries', 1), 1),
                    'catch_rate': usage.get('avg_receptions', 0) / max(usage.get('avg_targets', 1), 1),
                    'games': usage.get('games', 0)
                }

        return None
    except Exception as e:
        # File doesn't exist or parse failed
        return None


def get_team_stats(team: str, season: int) -> Dict:
    """
    Get team offensive statistics.

    Args:
        team: NFL team abbreviation
        season: Season year

    Returns:
        Dictionary with team stats:
        - pass_att_pg (pass attempts per game)
        - rush_att_pg (rush attempts per game)
        - pass_yds_pg (pass yards per game)
        - rush_yds_pg (rush yards per game)
        - pass_td_pg (pass TDs per game)
        - total_plays_pg (calculated)
        - total_yds_pg (calculated)
    """
    from utils.utils import load_teams_index

    # Load teams_index which contains enriched team stats
    teams_index = load_teams_index() or {}
    team_data = teams_index.get(team, {})

    # Extract stats from teams_index (populated by team_enrichment.py)
    pass_att_pg = team_data.get('pass_att_pg', 33.0)
    rush_att_pg = team_data.get('rush_att_pg', 25.0)
    pass_yds_pg = team_data.get('pass_yds_pg', 240.0)
    rush_yds_pg = team_data.get('rush_yds_pg', 110.0)
    pass_td_pg = team_data.get('pass_td_pg', 1.7)

    # Calculate derived stats
    total_plays_pg = pass_att_pg + rush_att_pg
    total_yds_pg = pass_yds_pg + rush_yds_pg

    return {
        'pass_att_pg': pass_att_pg,
        'rush_att_pg': rush_att_pg,
        'pass_yds_pg': pass_yds_pg,
        'rush_yds_pg': rush_yds_pg,
        'pass_td_pg': pass_td_pg,
        'total_plays_pg': total_plays_pg,
        'total_yds_pg': total_yds_pg
    }


def get_previous_breakout_score(
        player_id: str,
        season: int,
        as_of_date: date
) -> Optional[float]:
    """
    Get player's previous breakout score for trend comparison.

    Args:
        player_id: Player ID
        season: Season
        as_of_date: Get score before this date

    Returns:
        Previous breakout_opportunity_score, or None if not found
    """
    query = f"""
        SELECT breakout_opportunity_score
        FROM {BREAKOUT_SCORES_TABLE}
        WHERE player_id = %s
          AND season = %s
          AND as_of_date < %s
        ORDER BY as_of_date DESC
        LIMIT 1
    """

    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (player_id, season, as_of_date))
                row = cur.fetchone()
    except Exception:
        return None

    if not row:
        return None

    return row['breakout_opportunity_score']


def save_breakout_scores(scores: List[Dict]) -> int:
    """
    Save breakout scores to database.

    Uses UPSERT (INSERT ... ON CONFLICT UPDATE) to handle duplicate keys.

    Args:
        scores: List of score dictionaries with all required fields

    Returns:
        Number of rows inserted/updated
    """
    if not scores:
        return 0


    query = f"""
        INSERT INTO {BREAKOUT_SCORES_TABLE} (
            player_id,
            player_name,
            season,
            as_of_date,
            team,
            position,
            opportunity_opened_score,
            competition_removed_score,
            competition_added_penalty,
            team_environment_score,
            player_readiness_score,
            role_trajectory_score,
            confidence_score,
            breakout_opportunity_score,
            phase,
            directional_trend,
            key_reasons,
            recent_transactions_affecting_player,
            vacated_usage_summary,
            added_competition_summary,
            projected_role_tag,
            component_details,
            hit_probability,
            cumulative_ppr,
            peak_ppr
        )
        VALUES (
            %(player_id)s,
            %(player_name)s,
            %(season)s,
            %(as_of_date)s,
            %(team)s,
            %(position)s,
            %(opportunity_opened_score)s,
            %(competition_removed_score)s,
            %(competition_added_penalty)s,
            %(team_environment_score)s,
            %(player_readiness_score)s,
            %(role_trajectory_score)s,
            %(confidence_score)s,
            %(breakout_opportunity_score)s,
            %(phase)s,
            %(directional_trend)s,
            %(key_reasons)s,
            %(recent_transactions_affecting_player)s,
            %(vacated_usage_summary)s,
            %(added_competition_summary)s,
            %(projected_role_tag)s,
            %(component_details)s,
            %(hit_probability)s,
            %(cumulative_ppr)s,
            %(peak_ppr)s
        )
        ON CONFLICT (player_id, season, as_of_date)
        DO UPDATE SET
            player_name = EXCLUDED.player_name,
            team = EXCLUDED.team,
            position = EXCLUDED.position,
            opportunity_opened_score = EXCLUDED.opportunity_opened_score,
            competition_removed_score = EXCLUDED.competition_removed_score,
            competition_added_penalty = EXCLUDED.competition_added_penalty,
            team_environment_score = EXCLUDED.team_environment_score,
            player_readiness_score = EXCLUDED.player_readiness_score,
            role_trajectory_score = EXCLUDED.role_trajectory_score,
            confidence_score = EXCLUDED.confidence_score,
            breakout_opportunity_score = EXCLUDED.breakout_opportunity_score,
            phase = EXCLUDED.phase,
            directional_trend = EXCLUDED.directional_trend,
            key_reasons = EXCLUDED.key_reasons,
            recent_transactions_affecting_player = EXCLUDED.recent_transactions_affecting_player,
            vacated_usage_summary = EXCLUDED.vacated_usage_summary,
            added_competition_summary = EXCLUDED.added_competition_summary,
            projected_role_tag = EXCLUDED.projected_role_tag,
            component_details = EXCLUDED.component_details,
            hit_probability = EXCLUDED.hit_probability,
            cumulative_ppr  = EXCLUDED.cumulative_ppr,
            peak_ppr        = EXCLUDED.peak_ppr,
            calculated_at = NOW()
    """

    with get_conn() as conn:
        with conn.cursor() as cur:
            # Replace the whole candidate set for each (season, as_of_date) being
            # written: delete first, then insert. Without this, a player who drops
            # off the list between rebuilds (e.g. once his inflated score is fixed)
            # keeps a stale row at the same as_of_date — the upsert only touches
            # players still in the list — and it still surfaces on the board.
            for _season, _as_of in {(s["season"], s["as_of_date"]) for s in scores}:
                cur.execute(
                    f"DELETE FROM {BREAKOUT_SCORES_TABLE} WHERE season = %s AND as_of_date = %s",
                    (_season, _as_of),
                )
            cur.executemany(query, scores)
            return cur.rowcount


def get_all_players_with_opportunity(season: int, min_value_rank: int = 600) -> List[Dict]:
    """
    Get all players who should be considered for breakout scoring.

    Queries player_values for dynasty-relevant players (within the top
    min_value_rank by overall_rank) at skill positions on active rosters.
    Falls back to empty list on any DB error so the caller can use
    the players_index approach instead.

    Args:
        season: Season year (unused currently, reserved for future filtering)
        min_value_rank: Only include players ranked within this threshold

    Returns:
        List of player dicts with keys: player_id, player_name, position,
        team, age, years_exp - compatible with the breakout engine.
    """
    # Load players_index for name resolution
    players_index = {}
    try:
        players_index_path = os.path.join("cache", "players_index.json")
        if os.path.exists(players_index_path):
            with open(players_index_path, 'r') as f:
                players_index = json.load(f)
    except (json.JSONDecodeError, IOError):
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

    query = """
        SELECT
            player_id::text                                         AS player_id,
            NULL::text                                              AS player_name,
            position,
            team,
            COALESCE(age, 0.0)::float                              AS age,
            COALESCE(years_exp, GREATEST(0, ROUND(COALESCE(age, 22.5) - 22.5)::int)) AS years_exp
        FROM player_values
        WHERE position IN ('QB', 'RB', 'WR', 'TE')
          AND value_1qb IS NOT NULL
          AND team IS NOT NULL AND team <> ''
        ORDER BY value_1qb DESC
        LIMIT %(min_rank)s
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, {"min_rank": min_value_rank})
                players = [dict(row) for row in cur.fetchall()]
                
                # Enrich with player names and draft_year-based years_exp from players_index
                for player in players:
                    player_id = str(player.get('player_id', ''))
                    if player_id and players_index:
                        player_data = players_index.get(player_id, {})
                        player['player_name'] = player_data.get('name', 'unknown')
                        draft_year = player_data.get('draft_year')
                        if draft_year:
                            player['years_exp'] = max(0, season - int(draft_year))
                    else:
                        player['player_name'] = 'unknown'
                
                return players
    except Exception:
        return []


# =============================================================================
# BATCH LOADING FUNCTIONS (Performance Optimization)
# =============================================================================


def _compute_age_at_season_start(bday_str: str, season: int) -> Optional[float]:
    """
    Compute a player's age on September 1 of the given season year.

    Args:
        bday_str: Birth date string in M/D/YYYY format (e.g. '9/4/1996')
        season: NFL season year

    Returns:
        Age as float, or None if the date cannot be parsed
    """
    try:
        from datetime import date as _date
        parts = bday_str.strip().split('/')
        month, day, year = int(parts[0]), int(parts[1]), int(parts[2])
        bday = _date(year, month, day)
        season_start = _date(season, 9, 1)
        delta = season_start - bday
        return round(delta.days / 365.25, 1)
    except (ValueError, IndexError, AttributeError):
        return None


def load_all_player_usage(season: int) -> Dict[str, Dict]:
    """
    Load and index all player usage data once for O(1) lookups.

    Transforms each raw player record into a flat dict matching the format
    returned by get_player_previous_season_usage(), so the batch path and
    the per-player path produce identical structures.

    Also enriches each record with `age` (float) and `years_exp` (int)
    by cross-referencing players_index.json when available.

    Performance improvement:
    - Before: 600 × (file load + 2832 comparisons) = ~60 sec
    - After: 1 × (file load + 2832 dict inserts) = ~0.1 sec
    - Speedup: 600x

    Args:
        season: Season year to load usage data for

    Returns:
        Dictionary mapping player_id (str) to flat usage dict.
        Empty dict if cache file doesn't exist.

    Example:
        >>> cache = load_all_player_usage(2024)
        >>> player_usage = cache.get('9509')  # O(1) lookup
        >>> player_usage['targets']            # flat field, not nested
    """
    cache_path = os.path.join("cache", "player_history", f"usage_rows_{season}.json")

    if not os.path.exists(cache_path):
        print(f"[db_helpers] Usage cache not found: {cache_path}")
        return {}

    # Load players_index for bDay-based age enrichment
    players_index: Dict[str, Dict] = {}
    try:
        players_index_path = os.path.join("cache", "players_index.json")
        if os.path.exists(players_index_path):
            with open(players_index_path, 'r') as f:
                players_index = json.load(f)
    except (json.JSONDecodeError, IOError):
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

    try:
        with open(cache_path, 'r') as f:
            usage_data = json.load(f)

        usage_by_id: Dict[str, Dict] = {}
        for player in usage_data:
            player_id = str(player.get('id'))
            if not player_id:
                continue

            usage = player.get('usage') or {}
            games = usage.get('games', 0) or 0
            avg_targets = usage.get('avg_targets', 0) or 0
            avg_receptions = usage.get('avg_receptions', 0) or 0
            avg_carries = usage.get('avg_carries', 0) or 0
            avg_rush_yards = usage.get('avg_rush_yards', 0) or 0
            avg_rec_yards = usage.get('avg_rec_yards', 0) or 0
            avg_rush_tds = usage.get('avg_rush_tds', 0) or 0
            avg_rec_tds = usage.get('avg_rec_tds', 0) or 0
            avg_pass_att = usage.get('avg_pass_att', 0) or 0
            avg_pass_yds = usage.get('avg_pass_yds', 0) or 0
            avg_pass_tds = usage.get('avg_pass_tds', 0) or 0
            avg_pass_int = usage.get('avg_pass_int', 0) or 0
            snap_share = usage.get('avg_off_snap_pct', 0) or 0
            target_share = usage.get('target_share', 0) or 0
            total_targets = usage.get('total_targets', avg_targets * games)

            # Per-season totals
            total_receptions = avg_receptions * games
            total_carries = avg_carries * games
            total_rush_yards = avg_rush_yards * games
            total_rec_yards = avg_rec_yards * games
            total_rush_tds = avg_rush_tds * games
            total_rec_tds = avg_rec_tds * games
            total_pass_att = avg_pass_att * games
            total_pass_yds = avg_pass_yds * games
            total_pass_tds = avg_pass_tds * games

            # Derived efficiency metrics
            ypc = avg_rush_yards / avg_carries if avg_carries > 0 else 0.0
            yards_per_target = avg_rec_yards / avg_targets if avg_targets > 0 else 0.0
            catch_rate = avg_receptions / avg_targets if avg_targets > 0 else 0.0

            # Age: prefer bDay-derived age at season start, fall back to cache age
            idx_entry = players_index.get(player_id, {})
            bday_str = idx_entry.get('bDay')
            age_from_bday = _compute_age_at_season_start(bday_str, season) if bday_str else None
            age = age_from_bday if age_from_bday is not None else player.get('age')

            # Prefer draft_year from players_index for accurate years_exp;
            # fall back to age estimate only when draft_year is unavailable.
            _draft_year = idx_entry.get('draft_year')
            if _draft_year:
                years_exp = max(0, season - int(_draft_year))
            else:
                years_exp = max(0, round(age - 22.5)) if age is not None else 0

            usage_by_id[player_id] = {
                # Identity
                'player_id': player_id,
                'name': player.get('name') or player.get('player_name', ''),
                'team': player.get('team', ''),
                'position': player.get('position', ''),
                # Player metadata
                'age': age,
                'years_exp': years_exp,
                # Usage totals (season)
                'games': games,
                'targets': int(total_targets),
                'receptions': int(total_receptions),
                'carries': int(total_carries),
                'rush_yards': int(total_rush_yards),
                'rec_yards': int(total_rec_yards),
                'rush_tds': round(total_rush_tds, 1),
                'rec_tds': round(total_rec_tds, 1),
                'pass_attempts': int(total_pass_att),
                'pass_yards': int(total_pass_yds),
                'pass_tds': round(total_pass_tds, 1),
                'interceptions': round(avg_pass_int * games, 1),
                # Per-game averages (kept for projections fallback)
                'avg_targets': avg_targets,
                'avg_receptions': avg_receptions,
                'avg_carries': avg_carries,
                'avg_rush_yards': avg_rush_yards,
                'avg_rec_yards': avg_rec_yards,
                'avg_rush_tds': avg_rush_tds,
                'avg_rec_tds': avg_rec_tds,
                # Role/share
                'snap_share': snap_share,
                'avg_off_snap_pct': snap_share,
                'opportunity_share': target_share,
                'target_share': target_share,
                # Adjusted (games-played) shares from the ingestion pipeline
                # (named-test library legs). Each passes through only when
                # present — absent stays absent so readiness and the
                # profile gates see "no signal", never a default.
                **{k: float(usage[k]) for k in (
                    'adj_target_share', 'adj_air_share',
                    'adj_carry_share', 'adj_rec_yd_share')
                   if usage.get(k) is not None},
                # Efficiency
                'yards_per_carry': round(ypc, 2),
                'yards_per_target': round(yards_per_target, 2),
                'catch_rate': round(catch_rate, 3),
                # Fantasy
                'ppr_ppg': usage.get('ppr_ppg', 0) or 0,
                'half_ppr_ppg': usage.get('half_ppr_ppg', 0) or 0,
            }

        # Compute position ranks by PPR points so callers can filter out
        # established starters (top-12 = not a breakout candidate)
        by_pos: Dict[str, list] = {}
        for pid, entry in usage_by_id.items():
            pos = entry.get('position', '')
            if pos not in ('QB', 'RB', 'WR', 'TE'):
                continue
            ppr_total = entry['ppr_ppg'] * max(entry['games'], 1)
            by_pos.setdefault(pos, []).append((pid, ppr_total))

        for pos, players in by_pos.items():
            players.sort(key=lambda x: x[1], reverse=True)
            for rank, (pid, _) in enumerate(players, start=1):
                usage_by_id[pid]['prior_position_rank'] = rank

        print(f"[db_helpers] Loaded {len(usage_by_id)} players from usage cache (season {season})")
        return usage_by_id

    except (json.JSONDecodeError, IOError) as e:
        print(f"[db_helpers] Error loading usage cache: {e}")
        return {}


def load_established_producer_ids(current_season: int, lookback: int = 5) -> set:
    """
    Return the set of player IDs who have already had a 'great' season —
    defined as finishing in the top-N at their position by PPR PPG in any
    historical season (relative to that season's field).

    Args:
        current_season: Season we're evaluating breakouts for.
                        Scans cache files from (current_season - lookback)
                        through (current_season - 1).
        lookback: How many prior seasons to scan (default 5).

    Returns:
        Set of player_id strings considered already-established producers.
    """
    from .config import ESTABLISHED_PRODUCER_TOP_N, ESTABLISHED_PRODUCER_MIN_GAMES

    established: set = set()

    for yr in range(current_season - lookback, current_season):
        cache_path = os.path.join("cache", "player_history", f"usage_rows_{yr}.json")
        if not os.path.exists(cache_path):
            continue
        try:
            with open(cache_path, "r") as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue

        by_pos: Dict[str, list] = {}
        for player in data:
            pid = str(player.get("id") or "")
            if not pid or not pid.isdigit():
                continue
            pos = player.get("position", "")
            if pos not in ESTABLISHED_PRODUCER_TOP_N:
                continue
            usage = player.get("usage") or {}
            games = usage.get("games", 0) or 0
            if games < ESTABLISHED_PRODUCER_MIN_GAMES:
                continue
            ppg = float(usage.get("ppr_ppg", 0) or 0)
            by_pos.setdefault(pos, []).append((pid, ppg))

        for pos, players in by_pos.items():
            top_n = ESTABLISHED_PRODUCER_TOP_N[pos]
            players.sort(key=lambda x: -x[1])
            for pid, _ in players[:top_n]:
                established.add(pid)

    print(f"[db_helpers] Established producers: {len(established)} player IDs across {lookback} seasons")
    return established


def batch_load_all_breakout_data(season: int) -> Dict[str, Dict]:
    """
    Load all breakout-related data in 3 batch queries instead of N+1 queries.

    This optimizes database access by loading all vacated opportunity,
    departures, and arrivals in 3 batch queries and building lookup indices.

    Performance improvement:
    - Before: 600 players × 4 queries = 2,400 queries (~30 sec)
    - After: 3 batch queries (~0.5 sec)
    - Speedup: 60x

    Args:
        season: Season year to load data for

    Returns:
        Dictionary with three keys:
        - 'vacated': {(team, position): vacated_opportunity_row}
        - 'departures': {(team, position): [departure_row, ...]}
        - 'arrivals': {(team, position): [arrival_row, ...]}

    Example:
        >>> cache = batch_load_all_breakout_data(2025)
        >>> vac_opp = cache['vacated'].get(('KC', 'WR'))  # O(1) lookup
        >>> departures = cache['departures'].get(('KC', 'WR'), [])
    """
    _empty = {'vacated': {}, 'departures': {}, 'arrivals': {}}

    try:
        with get_conn() as conn:
            _ensure_roster_changes_columns(conn)
            # Query 1: All vacated opportunity (~128 rows: 32 teams × 4 positions)
            vacated_rows = conn.execute(f"""
                SELECT team, position, total_targets_vacated,
                       total_carries_vacated, total_snap_share_vacated,
                       total_opportunity_share_vacated, departed_players
                FROM {VACATED_OPPORTUNITY_TABLE}
                WHERE season = %s
            """, (season,)).fetchall()

            # Query 2: All departures (~200-300 rows)
            departure_rows = conn.execute(f"""
                SELECT old_team, position, player_id, player_name,
                       change_type, last_season_targets, last_season_carries,
                       last_season_snap_share, last_season_opportunity_share
                FROM {ROSTER_CHANGES_TABLE}
                WHERE season = %s
                  AND change_type IN ('free_agent', 'trade', 'cut', 'retirement')
                  AND old_team IS NOT NULL
                  AND old_team != ''
            """, (season,)).fetchall()

            # Query 3: All arrivals (~200-300 rows)
            arrival_rows = conn.execute(f"""
                SELECT new_team, position, player_id, player_name,
                       change_type, draft_metadata, last_season_targets,
                       last_season_carries, last_season_snap_share,
                       last_season_opportunity_share, contract_metadata
                FROM {ROSTER_CHANGES_TABLE}
                WHERE season = %s
                  AND change_type IN ('free_agent', 'trade', 'draft')
                  AND new_team IS NOT NULL
                  AND new_team != ''
            """, (season,)).fetchall()

    except Exception as e:
        print(f"[db_helpers] DB unavailable - competition signals will be 0 for all players: {e}")
        return _empty

    # Build lookup indices: (team, position) → data
    # Transform keys to match what component functions expect
    vacated_by_team_pos = {
        (row['team'], row['position']): {
            'targets': row['total_targets_vacated'] or 0,
            'carries': row['total_carries_vacated'] or 0,
            'snap_share': row['total_snap_share_vacated'] or 0.0,
            'departed_players': row['departed_players'] or []
        }
        for row in vacated_rows
    }

    departures_by_team_pos = {}
    for row in departure_rows:
        key = (row['old_team'], row['position'])
        departures_by_team_pos.setdefault(key, []).append(dict(row))

    arrivals_by_team_pos = {}
    for row in arrival_rows:
        key = (row['new_team'], row['position'])
        arrivals_by_team_pos.setdefault(key, []).append(dict(row))

    print(f"[db_helpers] Batch loaded: {len(vacated_by_team_pos)} vacated, "
          f"{sum(len(v) for v in departures_by_team_pos.values())} departures, "
          f"{sum(len(v) for v in arrivals_by_team_pos.values())} arrivals")

    return {
        'vacated': vacated_by_team_pos,
        'departures': departures_by_team_pos,
        'arrivals': arrivals_by_team_pos
    }


def load_all_team_stats(season: int) -> Dict[str, Dict]:
    """
    Load all team stats once for O(1) lookups.

    This optimizes team stats loading by loading the teams index once
    and building a dictionary for fast lookups.

    Performance improvement:
    - Before: Loaded repeatedly for each player on same team
    - After: Loaded once, cached lookups
    - Speedup: 5-10x for team environment component

    Args:
        season: Season year (used for future season-specific team stats)

    Returns:
        Dictionary mapping team abbreviation to team stats dict.

    Example:
        >>> cache = load_all_team_stats(2025)
        >>> team_stats = cache.get('KC', {})  # O(1) lookup
    """
    from utils.utils import load_teams_index

    teams_index = load_teams_index() or {}

    # NFL league averages - used as fallback when cached values are zero/missing
    NFL_AVG_PASS_ATT_PG = 33.5
    NFL_AVG_RUSH_ATT_PG = 25.5
    NFL_AVG_PASS_YDS_PG = 228.0
    NFL_AVG_RUSH_YDS_PG = 110.0
    NFL_AVG_PASS_TD_PG = 1.65
    NFL_AVG_RUSH_TD_PG = 0.85
    NFL_AVG_POINTS_PG = 22.5
    NFL_AVG_RED_ZONE_TRIPS_PG = 3.2
    NFL_AVG_SACKS_ALLOWED_PG = 2.4
    # Approximate conversions for deriving missing stats from available data
    YARDS_PER_PASS_ATTEMPT = 7.2   # NFL average ~6.8-7.5
    PASS_YDS_PER_TD = 138.0        # ~1 TD per 138 pass yards
    RUSH_TD_RATE = 0.035           # ~3.5% of carries result in a TD

    team_stats_cache = {}
    for team, data in teams_index.items():
        pass_yds_pg = data.get('pass_yds_pg') or NFL_AVG_PASS_YDS_PG
        rush_yds_pg = data.get('rush_yds_pg') or NFL_AVG_RUSH_YDS_PG
        rush_att_pg = data.get('rush_att_pg') or NFL_AVG_RUSH_ATT_PG

        # Derive pass_att_pg from pass_yds_pg when zeroed/missing
        raw_pass_att = data.get('pass_att_pg') or 0.0
        pass_att_pg = raw_pass_att if raw_pass_att > 1.0 else (pass_yds_pg / YARDS_PER_PASS_ATTEMPT)

        # Derive TD rates when zeroed/missing
        raw_pass_td = data.get('pass_td_pg') or 0.0
        pass_td_pg = raw_pass_td if raw_pass_td > 0.01 else (pass_yds_pg / PASS_YDS_PER_TD)

        raw_rush_td = data.get('rush_td_pg') or 0.0
        rush_td_pg = raw_rush_td if raw_rush_td > 0.01 else (rush_att_pg * RUSH_TD_RATE)

        # Derive points_pg from TDs + field goal estimate when not stored
        raw_points = data.get('points_pg') or 0.0
        if raw_points > 1.0:
            points_pg = raw_points
        else:
            estimated_td_pts = (pass_td_pg + rush_td_pg) * 6.5  # ~6.5 pts/TD incl PAT
            estimated_fg_pts = 1.2 * 3.0  # ~1.2 FGs/game × 3 pts
            points_pg = estimated_td_pts + estimated_fg_pts

        # Non-derivable fields - use stored value or NFL average
        red_zone_trips_pg = data.get('red_zone_trips_pg') or NFL_AVG_RED_ZONE_TRIPS_PG
        sacks_allowed_pg = data.get('sacks_allowed_pg') or NFL_AVG_SACKS_ALLOWED_PG

        off_snaps_pg = data.get('off_snaps_pg') or (pass_att_pg + rush_att_pg + 2.0)
        total_plays_pg = data.get('total_plays_pg') or (pass_att_pg + rush_att_pg)

        team_stats_cache[team] = {
            'pass_att_pg': round(pass_att_pg, 2),
            'rush_att_pg': round(rush_att_pg, 2),
            'off_snaps_pg': round(off_snaps_pg, 2),
            'pass_yds_pg': round(pass_yds_pg, 2),
            'rush_yds_pg': round(rush_yds_pg, 2),
            'pass_td_pg': round(pass_td_pg, 3),
            'rush_td_pg': round(rush_td_pg, 3),
            'points_pg': round(points_pg, 2),
            'red_zone_trips_pg': round(red_zone_trips_pg, 2),
            'sacks_allowed_pg': round(sacks_allowed_pg, 2),
            'total_plays_pg': round(total_plays_pg, 2),
            'games_tracked': data.get('games_tracked', 0),
        }

    print(f"[db_helpers] Loaded stats for {len(team_stats_cache)} teams")
    return team_stats_cache
