"""
Advanced player efficiency metrics for dynasty valuation.

Calculates position-specific efficiency metrics from usage data:
- WR/TE: Yards per target, catch rate, yards per reception, YPRR proxy
- RB: Yards per carry, yards per touch, broken tackle proxy
- QB: Yards per attempt, completion %, TD rate, INT rate

These metrics inform the breakout detection algorithm and can be displayed in the UI.
"""

from __future__ import annotations

import logging
import math
import re
import json as _json
import os
from typing import Dict, Any, Iterable, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime

logger = logging.getLogger(__name__)

from dashboard_services.api import get_nfl_state
from dashboard_services.db import get_conn
from data_building.trend_windows import recent_vs_baseline_ratio as _shared_trend_ratio
from utils.vorp import (
    VALUE_STARTERS as _VALUE_STARTERS,
    stamp_value_metrics,
)

# Columns sourced from PFF (premium, license-restricted). These must not be
# served on the public site. They stay in the DB for private/local use, but the
# public API strips them unless EXPOSE_PREMIUM_METRICS is truthy. Columns we now
# populate from free/redistributable data (drop_rate, contested_catch_rate,
# avg_depth_of_target, breakaway_percentage, explosive_runs_10_plus) are NOT
# listed here — those are public-safe.
PREMIUM_METRICS = frozenset()  # PFF metrics removed 2026-10-05: site does not use PFF or routes-run data.


def premium_metrics_exposed() -> bool:
    """True when premium (PFF) columns may be returned to clients."""
    return os.getenv("EXPOSE_PREMIUM_METRICS", "").strip().lower() in ("1", "true", "yes")


# Derived intelligence metrics gated behind a per-user PRO subscription.
# Raw volume/share/efficiency metrics stay free for everyone, as does
# expected_ppr_per_game (it anchors the free Key Metrics / Start-Sit views).
# boom_rate/bust_rate stay free too: the Start / Sit compare table already
# shows them to everyone. schedule_ease stays free: the Schedule Assistant
# already ranks schedule ease for everyone. Gating any of these here would
# be incoherent.
# PRO is the proprietary "answers" layer: the full FPOE family (season totals
# and per-game), WOPR, usage/xFP trends, consistency/volatility answers
# (fp_cv), proprietary composites (role_score,
# target_quality_score), and proprietary value (vorp, war).
# Enforced server-side in routes/advanced_metrics_bp.py (leaderboard +
# movers 403) and routes/players_bp.py (player modal + compare strip), and
# reflected in the page picker/pills.
PRO_METRICS = frozenset({
    "ppr_over_expected_per_game",
    "half_ppr_over_expected_per_game", "standard_over_expected_per_game",
    "wopr", "opportunity_trend", "xfp_trend", "breakout_trend_score",
    "fp_cv",
    # Season-total FPOE family: the "answers" the per-game rates are built on.
    # expected_ppr_per_game stays free (it anchors the Key Metrics / Start-Sit
    # views), but the season-total expected/over-expected answers are PRO.
    "expected_ppr", "expected_half_ppr", "expected_standard",
    "ppr_over_expected", "half_ppr_over_expected", "standard_over_expected",
    "role_score", "target_quality_score",
    "vorp", "war",
})


def strip_premium_metrics(metrics: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Remove premium (PFF) columns from a metrics dict for public responses.

    No-op when EXPOSE_PREMIUM_METRICS is set (private/local use).
    """
    if not metrics or premium_metrics_exposed():
        return metrics
    return {k: v for k, v in metrics.items() if k not in PREMIUM_METRICS}


def strip_pro_metrics(metrics: Optional[Dict[str, Any]], has_pro: bool = False) -> Optional[Dict[str, Any]]:
    """Remove PRO-gated metrics from a metrics dict for non-PRO responses.

    No-op when has_pro is True. Unlike strip_premium_metrics (which keys off
    a global env flag), PRO is per-user, so the caller passes the result of
    the subscription check.
    """
    if not metrics or has_pro:
        return metrics
    return {k: v for k, v in metrics.items() if k not in PRO_METRICS}


# Map PFF/non-standard position codes to the canonical fantasy set
# (QB / RB / WR / TE).  Anything not in this map is returned as-is.
_POS_NORM: Dict[str, str] = {
    "HB": "RB", "FB": "RB",
    "SE": "WR", "FL": "WR",
}


def _normalize_position(pos: Optional[str]) -> Optional[str]:
    """Return the canonical fantasy position for a raw position string."""
    if not pos:
        return pos
    return _POS_NORM.get(pos.upper(), pos.upper())


def init_advanced_metrics_db():
    """
    Create player_advanced_metrics table if it doesn't exist.

    Stores calculated efficiency metrics per player per date.
    """
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS player_advanced_metrics (
                id SERIAL PRIMARY KEY,
                player_id VARCHAR(50) NOT NULL,
                as_of_date DATE NOT NULL,
                position VARCHAR(5),

                -- Receiving efficiency (WR/TE/RB)
                yards_per_target NUMERIC,
                catch_rate NUMERIC,
                yards_per_reception NUMERIC,
                target_quality_score NUMERIC,

                -- Rushing efficiency (RB)
                yards_per_carry NUMERIC,
                yards_per_touch NUMERIC,
                rush_td_rate NUMERIC,

                -- Passing efficiency (QB)
                yards_per_attempt NUMERIC,
                completion_pct NUMERIC,
                td_rate NUMERIC,
                int_rate NUMERIC,

                -- Usage metrics (all positions)
                snap_share NUMERIC,
                opportunity_share NUMERIC,
                red_zone_usage NUMERIC,

                -- Role indicators
                role_score NUMERIC,
                usage_trend NUMERIC,
                efficiency_trend NUMERIC,

                -- Sample size (games played in the snapshot window)
                games NUMERIC,

                UNIQUE(player_id, as_of_date)
            );

            CREATE INDEX IF NOT EXISTS idx_adv_metrics_player_date
                ON player_advanced_metrics (player_id, as_of_date DESC);
            CREATE INDEX IF NOT EXISTS idx_adv_metrics_date_pos
                ON player_advanced_metrics (as_of_date, position);
            CREATE INDEX IF NOT EXISTS idx_adv_metrics_role_score
                ON player_advanced_metrics (as_of_date, role_score DESC);
        """)

        # Add season column if it doesn't exist yet (migration)
        conn.execute("""
            ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS season INTEGER;
        """)

        # Add games column if it doesn't exist yet (migration). Populated on the
        # next snapshot/backfill; older rows stay NULL and pass the min-games gate.
        conn.execute("""
            ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS games NUMERIC;
        """)

        # Volume totals used for per-stat minimum filters on the leaderboard.
        conn.execute("""
            ALTER TABLE player_advanced_metrics
                ADD COLUMN IF NOT EXISTS total_targets  NUMERIC,
                ADD COLUMN IF NOT EXISTS total_receptions NUMERIC,
                ADD COLUMN IF NOT EXISTS total_carries  NUMERIC,
                ADD COLUMN IF NOT EXISTS total_touches  NUMERIC,
                ADD COLUMN IF NOT EXISTS total_pass_att NUMERIC,
                ADD COLUMN IF NOT EXISTS total_routes   NUMERIC;
        """)

        # Target share, air yards, and WOPR (usage/stats CSV sourced).
        conn.execute("""
            ALTER TABLE player_advanced_metrics
                ADD COLUMN IF NOT EXISTS target_share    NUMERIC,
                ADD COLUMN IF NOT EXISTS air_yards_share NUMERIC,
                ADD COLUMN IF NOT EXISTS air_yards_per_game NUMERIC,
                ADD COLUMN IF NOT EXISTS wopr            NUMERIC;
        """)

        # Red zone breakdown (split from red_zone_usage).
        conn.execute("""
            ALTER TABLE player_advanced_metrics
                ADD COLUMN IF NOT EXISTS rz_targets_pg NUMERIC,
                ADD COLUMN IF NOT EXISTS rz_carries_pg NUMERIC;
        """)

        # Weekly-series derived metrics (boom/bust rates, consistency, trends,
        # RZ shares, snap totals). Populated by finalize_weekly_series_metrics
        # during the snapshot build; older rows stay NULL and are skipped by
        # the leaderboard gates.
        conn.execute("""
            ALTER TABLE player_advanced_metrics
                ADD COLUMN IF NOT EXISTS total_snaps       NUMERIC,
                ADD COLUMN IF NOT EXISTS rz_opp_share      NUMERIC,
                ADD COLUMN IF NOT EXISTS rz_target_share   NUMERIC,
                ADD COLUMN IF NOT EXISTS boom_rate         NUMERIC,
                ADD COLUMN IF NOT EXISTS bust_rate         NUMERIC,
                ADD COLUMN IF NOT EXISTS fp_cv             NUMERIC,
                ADD COLUMN IF NOT EXISTS xfp_stddev       NUMERIC,
                ADD COLUMN IF NOT EXISTS xfp_trend        NUMERIC,
                ADD COLUMN IF NOT EXISTS opportunity_trend NUMERIC;
        """)

        # YPTPA (receiving yards per team pass attempt, games-played
        # basis) and its denominator. Populated by
        # finalize_weekly_series_metrics during the snapshot build; older
        # rows stay NULL and are skipped by the leaderboard gates.
        conn.execute("""
            ALTER TABLE player_advanced_metrics
                ADD COLUMN IF NOT EXISTS yards_per_team_pass_att NUMERIC,
                ADD COLUMN IF NOT EXISTS team_pass_att_gp        NUMERIC;
        """)

        # Weighted Target Share (target share weighted by team passing
        # volume) and its inspectable denominator, the league-average
        # team pass attempts per game over the player's own weeks.
        # Populated by finalize_weekly_series_metrics during the snapshot
        # build; older rows stay NULL and are skipped by the gates.
        conn.execute("""
            ALTER TABLE player_advanced_metrics
                ADD COLUMN IF NOT EXISTS weighted_target_share NUMERIC,
                ADD COLUMN IF NOT EXISTS league_avg_pass_att   NUMERIC;
        """)

        # Backfill season from as_of_date for any rows that are missing it.
        # Regular season runs Sep–Dec of year Y and Jan of year Y+1, so:
        #   Jan–Feb  → season = year - 1  (e.g. 2026-01 → 2025 season)
        #   Sep–Dec  → season = year      (e.g. 2025-10 → 2025 season)
        # Mar–Aug rows won't exist (cron skips offseason), but we handle them
        # conservatively as the prior season.
        conn.execute("""
            UPDATE player_advanced_metrics
            SET season = CASE
                WHEN EXTRACT(MONTH FROM as_of_date) <= 2
                    THEN EXTRACT(YEAR FROM as_of_date)::INTEGER - 1
                ELSE EXTRACT(YEAR FROM as_of_date)::INTEGER
            END
            WHERE season IS NULL;
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_adv_metrics_player_season
                ON player_advanced_metrics (player_id, season, as_of_date DESC);
            CREATE INDEX IF NOT EXISTS idx_adv_metrics_season
                ON player_advanced_metrics (season, as_of_date DESC);
            CREATE INDEX IF NOT EXISTS idx_adv_metrics_player_seasons_notnull
                ON player_advanced_metrics (player_id, season DESC)
                WHERE season IS NOT NULL;
        """)

        # Add rookie evaluation columns (safe migration - all nullable)
        _add_rookie_eval_columns(conn)



def _add_rookie_eval_columns(conn) -> None:
    """
    Add rookie_eval_* columns to player_advanced_metrics if they don't exist.

    All columns are nullable so existing NFL-player rows are unaffected.
    Safe to call repeatedly (ADD COLUMN IF NOT EXISTS).
    """
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS rookie_eval_routes_run         NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_yprr               NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_tprr               NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_yac_per_att        NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_mtf_per_att        NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_explosive_run_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_adjusted_comp_pct  NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_twp_rate           NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_player_level_sos   NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_perf_vs_top_def    NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_true_early_declare BOOLEAN,
            ADD COLUMN IF NOT EXISTS rookie_eval_draft_class_year   INTEGER,
            ADD COLUMN IF NOT EXISTS rookie_eval_completeness       NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_prospect_score     NUMERIC,
            ADD COLUMN IF NOT EXISTS rookie_eval_is_rookie          BOOLEAN;
    """)

    # Route participation proxy (WR/TE offensive snap % = fraction of dropbacks
    # they were on the field to run a route, sourced from nfl_data_py snap counts).
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS route_participation NUMERIC;
    """)
    # Backfill from snap_share for existing WR/TE rows that are missing it.
    conn.execute("""
        UPDATE player_advanced_metrics
        SET route_participation = snap_share
        WHERE position IN ('WR', 'TE')
          AND snap_share IS NOT NULL
          AND route_participation IS NULL;
    """)

    # PFF feed columns (NFL) for player evaluation and modal display
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS yards_after_catch NUMERIC,
            ADD COLUMN IF NOT EXISTS yards_after_catch_per_reception NUMERIC,
            ADD COLUMN IF NOT EXISTS avg_depth_of_target NUMERIC,
            ADD COLUMN IF NOT EXISTS contested_catch_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS avoided_tackles NUMERIC,
            ADD COLUMN IF NOT EXISTS drop_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS uncatchable_tgt_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS slot_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS wide_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS inline_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS pass_block_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS grades_offense NUMERIC,
            ADD COLUMN IF NOT EXISTS grades_pass_block NUMERIC,
            ADD COLUMN IF NOT EXISTS explosive_runs_10_plus NUMERIC,
            ADD COLUMN IF NOT EXISTS breakaway_percentage NUMERIC,
            ADD COLUMN IF NOT EXISTS elusive_rating NUMERIC,
            ADD COLUMN IF NOT EXISTS pff_rushing_grade NUMERIC,
            ADD COLUMN IF NOT EXISTS pff_passing_grade NUMERIC,
            ADD COLUMN IF NOT EXISTS big_time_throw_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS adjusted_completion_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS pressure_to_sack_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS nfl_passer_rating NUMERIC,
            ADD COLUMN IF NOT EXISTS yprr NUMERIC;
    """)

    # Touchdown volume totals.
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS total_rush_tds  NUMERIC,
            ADD COLUMN IF NOT EXISTS total_rec_tds   NUMERIC,
            ADD COLUMN IF NOT EXISTS total_pass_tds  NUMERIC,
            ADD COLUMN IF NOT EXISTS total_tds       NUMERIC;
    """)

    # Expected Fantasy Points (xFP): season-total expected points + points over
    # expected, for each reception format. Derived from open play-by-play in
    # data_building/external_data/expected_points.py and upserted by
    # scripts/sync_nflverse_metrics.py. These are season totals (the sum of the
    # per-week totals in player_weekly_advanced_metrics), mirroring receiving_epa.
    # A negative *_over_expected is fantasy points left on the board (elite
    # opportunity that has not converted).
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS expected_ppr            NUMERIC,
            ADD COLUMN IF NOT EXISTS expected_half_ppr       NUMERIC,
            ADD COLUMN IF NOT EXISTS expected_standard       NUMERIC,
            ADD COLUMN IF NOT EXISTS ppr_over_expected       NUMERIC,
            ADD COLUMN IF NOT EXISTS half_ppr_over_expected  NUMERIC,
            ADD COLUMN IF NOT EXISTS standard_over_expected  NUMERIC,
            ADD COLUMN IF NOT EXISTS expected_tds            NUMERIC,
            ADD COLUMN IF NOT EXISTS td_over_expected        NUMERIC;
    """)

    # Team and schedule ease.
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS nfl_team      VARCHAR(10),
            ADD COLUMN IF NOT EXISTS schedule_ease NUMERIC;
    """)

    # NGS (Next Gen Stats, via nflverse) tracking metrics for receivers.
    # These come from a redistributable open source, unlike the PFF columns.
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS ngs_avg_separation             NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_cushion                NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_intended_air_yards     NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_pct_share_intended_air_yards NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_yac                    NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_expected_yac           NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_yac_above_expectation  NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_catch_pct                  NUMERIC;
    """)

    # EPA-family metrics derived from open nflverse play-by-play (public-safe).
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS epa_per_play   NUMERIC,
            ADD COLUMN IF NOT EXISTS passing_epa    NUMERIC,
            ADD COLUMN IF NOT EXISTS rushing_epa    NUMERIC,
            ADD COLUMN IF NOT EXISTS receiving_epa  NUMERIC,
            ADD COLUMN IF NOT EXISTS cpoe           NUMERIC,
            ADD COLUMN IF NOT EXISTS sack_rate      NUMERIC,
            ADD COLUMN IF NOT EXISTS scramble_rate  NUMERIC,
            ADD COLUMN IF NOT EXISTS success_rate   NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_rush_yards_over_expected         NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_rush_yards_over_expected_per_att NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_rush_efficiency                  NUMERIC,
            ADD COLUMN IF NOT EXISTS ybc_per_carry                         NUMERIC,
            ADD COLUMN IF NOT EXISTS yac_per_carry                         NUMERIC,
            ADD COLUMN IF NOT EXISTS catchable_pass_pct                    NUMERIC,
            ADD COLUMN IF NOT EXISTS catchable_tgt_pct                     NUMERIC;
    """)

    # Additional public nflverse metrics (NGS passing, FTN situation splits,
    # PBP success/EPA rates, PACR/RACR). Safe to display; not PFF.
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS ngs_avg_time_to_throw              NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_aggressiveness                 NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_completed_air_yards        NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_air_yards_differential     NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_air_yards_to_sticks        NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_cpoe                           NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_max_completed_air_distance     NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_avg_time_to_los                NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_percent_attempts_gte_eight_defenders NUMERIC,
            ADD COLUMN IF NOT EXISTS ngs_created_separation             NUMERIC,
            ADD COLUMN IF NOT EXISTS play_action_rate                   NUMERIC,
            ADD COLUMN IF NOT EXISTS play_action_epa                    NUMERIC,
            ADD COLUMN IF NOT EXISTS out_of_pocket_rate                 NUMERIC,
            ADD COLUMN IF NOT EXISTS blitz_rate_faced                   NUMERIC,
            ADD COLUMN IF NOT EXISTS epa_vs_blitz                       NUMERIC,
            ADD COLUMN IF NOT EXISTS epa_vs_stacked_box                 NUMERIC,
            ADD COLUMN IF NOT EXISTS rushing_success_rate               NUMERIC,
            ADD COLUMN IF NOT EXISTS receiving_success_rate             NUMERIC,
            ADD COLUMN IF NOT EXISTS rushing_epa_per_att                NUMERIC,
            ADD COLUMN IF NOT EXISTS receiving_epa_per_target           NUMERIC,
            ADD COLUMN IF NOT EXISTS qb_hit_rate                        NUMERIC,
            ADD COLUMN IF NOT EXISTS explosive_pass_rate                NUMERIC,
            ADD COLUMN IF NOT EXISTS pacr                               NUMERIC,
            ADD COLUMN IF NOT EXISTS racr                               NUMERIC;
    """)

    # First-down metrics from nflverse play-by-play (first_down_pass /
    # first_down_rush flags). total_first_downs is the season count behind
    # first_downs_per_game; the two rates are totals-first ratios.
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS total_first_downs    NUMERIC,
            ADD COLUMN IF NOT EXISTS rec_first_down_rate  NUMERIC,
            ADD COLUMN IF NOT EXISTS rush_first_down_rate NUMERIC;
    """)

    # QB rating when targeted (pbp aggregates on a receiver's targets) and
    # PFR pressure rate faced (times_pressured / (attempts + times_sacked)).
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS qb_rating_when_targeted NUMERIC,
            ADD COLUMN IF NOT EXISTS pressure_rate_faced     NUMERIC;
    """)

    # Situational play-by-play metrics: goal-line opportunity share, end
    # zone / deep target rates, stuffed rate, third-down conversion rate.
    # All totals-first ratios computed in the pbp builders.
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS goal_line_opp_share   NUMERIC,
            ADD COLUMN IF NOT EXISTS end_zone_target_rate  NUMERIC,
            ADD COLUMN IF NOT EXISTS deep_target_rate      NUMERIC,
            ADD COLUMN IF NOT EXISTS stuffed_rate          NUMERIC,
            ADD COLUMN IF NOT EXISTS third_down_conv_rate  NUMERIC;
    """)

    # FTN charting additions: turnover-worthy play rate (passer),
    # contested target rate and screen target rate (receiver). Distinct
    # from contested_catch_rate, which is catches per contested target.
    # first_read_tgt_pct / designed_tgt_pct come from FTN read_thrown
    # (2023+ only; the weekly table gets its columns from
    # WEEKLY_ADV_METRIC_COLS via init_weekly_advanced_metrics_db).
    # first_read_pct (passer) and first_read_share (receiver) come from
    # the same read_thrown coding, with designed throws counted as
    # first-read throws (2023+ only, same reason).
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS turnover_worthy_rate  NUMERIC,
            ADD COLUMN IF NOT EXISTS contested_target_rate NUMERIC,
            ADD COLUMN IF NOT EXISTS screen_target_rate    NUMERIC,
            ADD COLUMN IF NOT EXISTS first_read_tgt_pct    NUMERIC,
            ADD COLUMN IF NOT EXISTS designed_tgt_pct      NUMERIC,
            ADD COLUMN IF NOT EXISTS first_read_pct        NUMERIC,
            ADD COLUMN IF NOT EXISTS first_read_share      NUMERIC;
    """)

    # PFR receiving broken tackles per reception, and TD share of team
    # offensive TDs (weekly-series derived, stored as a fraction).
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS rec_broken_tackles_per_reception NUMERIC,
            ADD COLUMN IF NOT EXISTS td_share                         NUMERIC;
    """)

    # Explosive receiving rate (share of targets gaining 16+ yards, from
    # nflverse play-by-play via build_pbp_metrics_for_season): the explosive
    # leg of the Receiving Efficiency composite scores.
    conn.execute("""
        ALTER TABLE player_advanced_metrics
            ADD COLUMN IF NOT EXISTS explosive_rec_rate NUMERIC;
    """)



def calculate_receiving_metrics(usage: Dict[str, float]) -> Dict[str, Optional[float]]:
    """Calculate receiving efficiency metrics."""
    targets = usage.get("avg_targets", 0) or 0
    receptions = usage.get("avg_receptions", 0) or 0
    rec_yards = usage.get("avg_rec_yards", 0) or 0
    rec_tds = usage.get("avg_rec_tds", 0) or 0

    yards_per_target = rec_yards / targets if targets > 0 else None
    catch_rate = receptions / targets if targets > 0 else None
    yards_per_reception = rec_yards / receptions if receptions > 0 else None

    # Target quality score: combines volume + efficiency
    # High target volume with good efficiency = elite
    target_quality = None
    if targets > 0 and yards_per_target is not None:
        target_quality = (targets * 2) + (yards_per_target * 1.5)
        if rec_tds > 0:
            target_quality += (rec_tds * 15)  # TD boost

    return {
        "yards_per_target": yards_per_target,
        "catch_rate": catch_rate,
        "yards_per_reception": yards_per_reception,
        "target_quality_score": target_quality,
        # Catchable Tgt %: season value is filled by the PFR catchable merge
        # (1 - drops / targets over completed REG weeks, totals divided).
        "catchable_tgt_pct": usage.get("catchable_tgt_pct"),
        # Broken tackles per reception: filled by the PFR rec broken
        # tackles merge (receiving_broken_tackles / total receptions,
        # totals first, 2 decimals, not a percentage).
        "rec_broken_tackles_per_reception": usage.get(
            "rec_broken_tackles_per_reception"),
    }


def calculate_rushing_metrics(usage: Dict[str, float]) -> Dict[str, Optional[float]]:
    """Calculate rushing efficiency metrics."""
    carries = usage.get("avg_carries", 0) or 0
    rush_yards = usage.get("avg_rush_yards", 0) or 0
    rush_tds = usage.get("avg_rush_tds", 0) or 0
    targets = usage.get("avg_targets", 0) or 0
    receptions = usage.get("avg_receptions", 0) or 0

    yards_per_carry = rush_yards / carries if carries > 0 else None

    # Yards per touch: total scrimmage yards / total touches
    total_touches = carries + receptions
    total_yards = rush_yards + usage.get("avg_rec_yards", 0)
    yards_per_touch = total_yards / total_touches if total_touches > 0 else None

    # Rush TD rate
    rush_td_rate = rush_tds / carries if carries > 0 else None

    # PFR contact splits (merged from the nflverse pfr_advstats release):
    # yards before contact = lane the line created; yards after contact =
    # what the runner created himself. Already per-carry from the merge.
    ybc_per_carry = usage.get("ybc_per_carry")
    yac_per_carry = usage.get("yac_per_carry")

    return {
        "yards_per_carry": yards_per_carry,
        "yards_per_touch": yards_per_touch,
        "rush_td_rate": rush_td_rate,
        "ybc_per_carry": ybc_per_carry,
        "yac_per_carry": yac_per_carry,
        # Broken tackles on rush attempts: season total filled by the PFR
        # contact merge (rushing_broken_tackles from the same advstats
        # release). Stored in the avoided_tackles column; the PFF sync can
        # still overwrite it locally when a real PFF export is imported.
        "avoided_tackles": usage.get("avoided_tackles"),
    }


def calculate_passing_metrics(usage: Dict[str, float]) -> Dict[str, Optional[float]]:
    """Calculate passing efficiency metrics."""
    pass_att = usage.get("avg_pass_att", 0) or 0
    pass_cmp = usage.get("avg_pass_cmp", 0) or 0
    pass_yds = usage.get("avg_pass_yds", 0) or 0
    pass_tds = usage.get("avg_pass_tds", 0) or 0
    pass_int = usage.get("avg_pass_int", 0) or 0

    yards_per_attempt = pass_yds / pass_att if pass_att > 0 else None
    completion_pct = (pass_cmp / pass_att * 100) if pass_att > 0 else None
    td_rate = (pass_tds / pass_att * 100) if pass_att > 0 else None
    int_rate = (pass_int / pass_att * 100) if pass_att > 0 else None

    return {
        "yards_per_attempt": yards_per_attempt,
        "completion_pct": completion_pct,
        "td_rate": td_rate,
        "int_rate": int_rate,
        # Catchable %: season value is filled by the PFR catchable merge
        # (1 - bad_throws / attempts over completed REG weeks, totals
        # divided). Bad throws are PFR human charting, not PFF.
        "catchable_pass_pct": usage.get("catchable_pass_pct"),
        # Pressure rate faced: filled by the same PFR merge from the
        # advstats pass file (times_pressured / (attempts + times_sacked),
        # totals first). PFR human charting via nflverse, not PFF.
        "pressure_rate_faced": usage.get("pressure_rate_faced"),
    }


def calculate_usage_metrics(usage: Dict[str, float], position: str) -> Dict[str, Optional[float]]:
    """Calculate usage and opportunity metrics."""
    snap_share = usage.get("avg_off_snap_pct", 0) or 0

    # True team-relative percentage from cumulative season totals.  Missing team
    # context is not interchangeable with opportunities/game, and an observed
    # zero remains a valid value when the team denominator exists.
    team_opportunities = usage.get("team_opportunities")
    player_opportunities = None
    if usage.get("season_targets") is not None or usage.get("season_carries") is not None:
        player_opportunities = ((usage.get("season_targets") or 0) +
                                (usage.get("season_carries") or 0))
    opportunity_share = (
        100.0 * player_opportunities / float(team_opportunities)
        if player_opportunities is not None and team_opportunities is not None
        and float(team_opportunities) > 0 else None
    )

    # Red zone usage
    rz_available = bool(usage.get("red_zone_available"))
    rz_targets = usage.get("rec_rz_tgt_pg", 0) or 0
    rz_carries = usage.get("rush_rz_att_pg", 0) or 0
    red_zone_usage = rz_targets + rz_carries

    return {
        "snap_share": snap_share if snap_share > 0 else None,
        "opportunity_share": opportunity_share,
        "red_zone_usage": red_zone_usage if rz_available else None,
        "rz_targets_pg": rz_targets if rz_available else None,
        "rz_carries_pg": rz_carries if rz_available else None,
    }




def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _safe(v: Optional[float], default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _norm(
    value: float,
    low: float,
    high: float,
    *,
    cap_low: bool = True,
    cap_high: bool = True,
) -> float:
    if high <= low:
        return 0.0

    x = (value - low) / (high - low)

    if cap_low:
        x = max(0.0, x)
    if cap_high:
        x = min(1.0, x)

    return x


def _sample_confidence(games: float) -> float:
    """
    Soft confidence multiplier.
    Keeps small samples from dominating, but does not crush ceilings.
    """
    if games <= 0:
        return 0.0
    return _clip(games / 10.0, 0.35, 1.0)


def calculate_role_score(
    usage: Dict[str, float],
    position: str,
    receiving_metrics: Dict[str, Optional[float]],
    rushing_metrics: Dict[str, Optional[float]],
    passing_metrics: Dict[str, Optional[float]],
) -> Optional[float]:
    """
    Calculate a role/opportunity score from 0-100.

    What it measures:
    - How much the player is actually used in their offense
    - Volume first, efficiency second
    - High-value usage (red zone) matters
    - Position-specific scoring
    - Nonlinear dropoff so middling / low-usage players fall faster
    """
    # avg_off_snap_pct is a 0-1 fraction (from PFR); the _norm bounds below are on a
    # 0-100 percentage scale, so convert once here.
    snap_pct = _safe(usage.get("avg_off_snap_pct")) * 100.0
    games = _safe(usage.get("games"))

    if games <= 0 or snap_pct <= 0:
        return None

    avg_targets = _safe(usage.get("avg_targets"))
    avg_carries = _safe(usage.get("avg_carries"))
    rec_rz_tgt_pg = _safe(usage.get("rec_rz_tgt_pg"))
    rush_rz_att_pg = _safe(usage.get("rush_rz_att_pg"))

    ypt = _safe(receiving_metrics.get("yards_per_target"))
    catch_rate = _safe(receiving_metrics.get("catch_rate"))
    # Receiving TD rate isn't part of the receiving-metrics dict; derive per-target
    # rate directly from usage (matches the 0.02-0.12 _norm bounds used below).
    _avg_tgts = _safe(usage.get("avg_targets"))
    rec_td_rate = (_safe(usage.get("avg_rec_tds")) / _avg_tgts) if _avg_tgts > 0 else 0.0

    ypc = _safe(rushing_metrics.get("yards_per_carry"))
    rush_td_rate = _safe(rushing_metrics.get("rush_td_rate"))

    pass_att = _safe(usage.get("avg_pass_att"))
    qb_rush_att = _safe(usage.get("avg_carries"))
    ypa = _safe(passing_metrics.get("yards_per_attempt"))
    pass_td_rate = _safe(passing_metrics.get("td_rate"))
    int_rate = _safe(passing_metrics.get("int_rate"))

    sample_mult = _sample_confidence(games)

    if position == "QB":
        snap_score = _norm(snap_pct, 55, 100) ** 1.05
        att_score = _norm(pass_att, 18, 40) ** 1.20
        rush_score = _norm(qb_rush_att, 0, 8) ** 1.15
        ypa_score = _norm(ypa, 5.5, 8.8)
        # passing td_rate / int_rate come back as percentages (pass_tds/att * 100),
        # so the bounds are on a 0-100 scale (2-8% TD, 1-5% INT), not fractions.
        td_score = _norm(pass_td_rate, 2.0, 8.0)
        int_penalty = _norm(int_rate, 1.0, 5.0) if int_rate > 0 else 0.0

        base = (
            snap_score * 0.20 +
            att_score * 0.42 +
            rush_score * 0.12 +
            ypa_score * 0.14 +
            td_score * 0.17
        )
        base -= int_penalty * 0.05

    elif position == "RB":
        weighted_opps = avg_carries + (avg_targets * 1.6)
        high_value_usage = rush_rz_att_pg + (rec_rz_tgt_pg * 1.25)

        snap_score = _norm(snap_pct, 20, 85) ** 1.10
        opp_score = _norm(weighted_opps, 5, 24) ** 1.35
        carry_score = _norm(avg_carries, 3, 20) ** 1.20
        target_score = _norm(avg_targets, 1, 7) ** 1.20
        rz_score = _norm(high_value_usage, 0.1, 4.0) ** 1.15

        ypc_score = _norm(ypc, 3.5, 5.5)
        ypt_score = _norm(ypt, 4.5, 9.0)
        rush_td_score = _norm(rush_td_rate, 0.01, 0.06) if rush_td_rate > 0 else 0.0
        rec_td_score = _norm(rec_td_rate, 0.02, 0.12) if rec_td_rate > 0 else 0.0

        base = (
            snap_score * 0.18 +
            opp_score * 0.30 +
            carry_score * 0.16 +
            target_score * 0.14 +
            rz_score * 0.14 +
            ypc_score * 0.04 +
            ypt_score * 0.02 +
            rush_td_score * 0.015 +
            rec_td_score * 0.005
        )

    elif position == "WR":
        snap_score = _norm(snap_pct, 35, 95) ** 1.10
        target_score = _norm(avg_targets, 2.5, 11.5) ** 1.35
        rz_score = _norm(rec_rz_tgt_pg, 0.1, 2.5) ** 1.20
        catch_score = _norm(catch_rate, 0.50, 0.78)
        ypt_score = _norm(ypt, 6.0, 11.0)

        base = (
            snap_score * 0.22 +
            target_score * 0.42 +
            rz_score * 0.16 +
            catch_score * 0.08 +
            ypt_score * 0.12
        )

    elif position == "TE":
        snap_score = _norm(snap_pct, 35, 90) ** 1.10
        target_score = _norm(avg_targets, 2.0, 8.5) ** 1.30
        rz_score = _norm(rec_rz_tgt_pg, 0.05, 1.8) ** 1.20
        catch_score = _norm(catch_rate, 0.55, 0.82)
        ypt_score = _norm(ypt, 5.5, 9.5)

        base = (
            snap_score * 0.24 +
            target_score * 0.38 +
            rz_score * 0.18 +
            catch_score * 0.10 +
            ypt_score * 0.10
        )

    else:
        return None

    base = _clip(base, 0.0, 1.0)

    # keep the dropoff
    base = base ** 1.25

    # rescale more generously so elite/great scores are reachable
    base = base / 0.68

    base = _clip(base, 0.0, 1.0)

    score = base * 100.0

    # very light sample effect
    score *= (0.94 + 0.06 * sample_mult)

    return round(_clip(score, 0.0, 100.0), 1)


# ===========================================================================
# Role score v2 — team-relative shares, opportunity-only, position percentile
# ===========================================================================
#
# Why a rewrite (see calculate_role_score above for v1):
#   * v1 scored raw per-game *volume* against absolute thresholds, so a back on
#     a pass-heavy team looked identical to one on a run-heavy team — it never
#     measured share of the team's opportunities.
#   * v1 baked efficiency (ypt/ypc/catch rate/TD) into "role", conflating "is he
#     featured" with "is he good". Those live in the dedicated efficiency
#     metrics; role should be a near-orthogonal opportunity axis.
#   * v1's snap term was effectively dead: avg_off_snap_pct is a 0-1 fraction but
#     v1 normalised it against 35-95, so _norm(0.85, 35, 95) clipped to 0.
#
# v2 is a two-pass batch computation (needs team aggregates for shares), exposed
# via finalize_role_scores_v2():
#   Pass 1 — a raw 0-1 opportunity index from team-relative shares.
#   Pass 2 — scale that index against a fixed per-position "elite role" anchor so
#            100 means an alpha/bellcow workload. Absolute (not percentile) so a
#            middling role reads as middling regardless of how strong the rest of
#            the cohort is that season, and so scores are comparable across years.
# Toggle with the ROLE_SCORE_V2 env var (default on); v1 stays reachable for A/B.
#
# Snap-free (v2d): snap share is not available in this data source, and an
# estimated snap (derived from absolute touches) reintroduces the exact v1 bias
# v2 set out to kill — an alpha on a run-heavy, low-volume passing team gets
# under-credited despite a huge target *share*. So the index uses NO snap term.
# The weight snap carried is redistributed onto the team-relative signals, and a
# QB's snap (which was ~1.0 for every starter anyway) is replaced by a
# volume-derived "starter base", keeping the QB anchor unchanged.

# Index value that maps to 100 per position. Calibrated against the cohort's
# snap-free opportunity-index distribution so only the genuine top 2-4 roles per
# position reach 100, with a smooth gradient below (elite ~88-100, strong
# starters ~75-88, role players lower).
#
# Calibration history (anchors; players at 100 across all positions):
#   v2c  WR=0.46 TE=0.35 RB=0.74 QB=0.77  (snap-based) -> ~8 at 100
#   v2d  WR=0.315 TE=0.26 RB=0.68 QB=0.77 (snap-free)  -> anchors at ~p98 ✓
#
# Anchors sit near each position's p98 index (a clear elite cluster then a gap;
# the anchor lands just below the cluster's top). QB is unchanged because its
# starter-base replacement mirrors the old ~1.0 snap term.
_ROLE_ELITE_ANCHOR: Dict[str, float] = {"WR": 0.315, "TE": 0.26, "RB": 0.68, "QB": 0.77}
# A player needs this many games to earn full sample confidence (small samples
# shrink toward 0 so a 1-2 game fluke can't post an elite role score).
_ROLE_FULL_SAMPLE_GAMES = 4.0


def use_role_score_v2() -> bool:
    """v2 is the default; set ROLE_SCORE_V2=0 to fall back to the v1 formula."""
    return os.getenv("ROLE_SCORE_V2", "1").strip().lower() not in ("0", "false", "no", "")


def _usage_season_total(usage: Dict[str, Any], total_key: str, avg_key: str) -> float:
    """Season total for a volume key: the explicit total when the usage dict
    carries one, else per-game average × games played."""
    total = usage.get(total_key)
    if total is not None:
        return _safe(total)
    return _safe(usage.get(avg_key)) * _safe(usage.get("games"))


def build_team_opportunity_context(usage_table: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """
    Sum season-total opportunities by team so each player's share can be
    derived totals-first: share = player season total ÷ team season total.
    usage_table entries are {id, team, position, usage:{...}}; only players
    with games > 0 contribute. Returns {team: {targets, carries, rz_tgt,
    rz_rush}} as season totals.

    This used to sum per-game averages, which double-counts rotation
    players: a backup who played only the 5 weeks the starter missed added
    his full per-game average on top of the starter's, inflating the team
    denominator and deflating every share on that team (RZ shares most,
    since they had no totals-first escape).
    """
    ctx: Dict[str, Dict[str, float]] = {}
    for p in usage_table:
        team = p.get("team")
        usage = p.get("usage") or {}
        if not team or (usage.get("games") or 0) <= 0:
            continue
        agg = ctx.setdefault(team, {"targets": 0.0, "carries": 0.0, "rz_tgt": 0.0, "rz_rush": 0.0})
        agg["targets"] += _usage_season_total(usage, "total_targets", "avg_targets")
        agg["carries"] += _usage_season_total(usage, "total_carries", "avg_carries")
        agg["rz_tgt"]  += _usage_season_total(usage, "total_rec_rz_tgt", "rec_rz_tgt_pg")
        agg["rz_rush"] += _usage_season_total(usage, "total_rush_rz_att", "rush_rz_att_pg")
    return ctx


def _share(part: float, whole: float) -> float:
    return _clip(part / whole, 0.0, 1.0) if whole > 0 else 0.0


def role_opportunity_index(
    usage: Dict[str, float],
    position: str,
    team_ctx: Dict[str, float],
    rz_available: bool = True,
) -> Optional[float]:
    """
    Pass 1: a 0-1 opportunity index from team-relative shares (no efficiency).
    team_ctx is the entry from build_team_opportunity_context for this player's
    team. Returns None for non-skill positions or players who never played.

    rz_available=False (no red-zone data in the slate, e.g. offseason / early
    season) drops the RZ components and renormalises the remaining weights, so
    the index is not artificially capped below the elite anchor — otherwise the
    missing 0.22-0.27 RZ weight would undersell TEs/RBs.
    """
    games = _safe(usage.get("games"))
    if games <= 0:
        return None

    # Receiving share: prefer Footballguys target_share (true team share);
    # fall back to deriving it totals-first from the team aggregate
    # (player season total ÷ team season total — team_ctx now holds season
    # totals, so the per-game averages must be scaled by games first).
    tshare = _safe(usage.get("target_share"))
    if tshare <= 0:
        tshare = _share(
            _usage_season_total(usage, "total_targets", "avg_targets"),
            _safe(team_ctx.get("targets")),
        )
    tshare = _clip(tshare, 0.0, 1.0)

    rz_tgt_share  = _share(
        _usage_season_total(usage, "total_rec_rz_tgt", "rec_rz_tgt_pg"),
        _safe(team_ctx.get("rz_tgt")),
    )
    rz_rush_share = _share(
        _usage_season_total(usage, "total_rush_rz_att", "rush_rz_att_pg"),
        _safe(team_ctx.get("rz_rush")),
    )

    # No snap term (see the snap-free note above the anchors): snap share isn't
    # in this data source, and estimating it from touches would re-bias against
    # alphas on low-volume teams. Weight is on team-relative shares only.
    # Each component is (value, weight, is_red_zone).
    if position == "WR":
        # Alpha vs complementary is a target-share story; RZ targets add scoring role.
        comps = [(tshare, 0.68, False), (rz_tgt_share, 0.32, True)]

    elif position == "TE":
        # RZ involvement is a big slice of TE value (they are red-zone weapons).
        comps = [(tshare, 0.67, False), (rz_tgt_share, 0.33, True)]

    elif position == "RB":
        # PPR-weighted dual role: the 1.7x target premium lets pass-catching
        # backs register, while rush + goal-line share reward early-down bellcows.
        rshare = _share(
            _usage_season_total(usage, "total_carries", "avg_carries"),
            _safe(team_ctx.get("carries")),
        )
        core   = _clip(rshare + 1.7 * tshare, 0.0, 1.0)
        comps = [(core, 0.56, False), (rz_rush_share, 0.24, True), (rz_tgt_share, 0.20, True)]

    elif position == "QB":
        # No "share" at QB — workload + dual-threat, ranked. No red-zone term:
        # "RZ role" isn't a meaningful axis for a QB (unlike a goal-line RB or a
        # jump-ball WR/TE), and goal-line rushing is already captured by the
        # designed-rush component. The old snap term (~1.0 for every starter) is
        # replaced by a volume-derived "starter base": full credit at 15+ att/g,
        # ramping down for spot/relief QBs, so a real starter isn't penalised.
        pass_att   = _safe(usage.get("avg_pass_att"))
        pass_vol   = _norm(pass_att, 18, 42)
        rush_vol   = _norm(_safe(usage.get("avg_carries")), 0, 9)
        start_base = _clip((pass_att - 8.0) / 7.0, 0.0, 1.0)
        comps = [(pass_vol, 0.47, False), (start_base, 0.33, False), (rush_vol, 0.20, False)]

    else:
        return None

    if rz_available:
        idx = sum(value * weight for value, weight, _ in comps)
    else:
        kept = [(value, weight) for value, weight, is_rz in comps if not is_rz]
        wsum = sum(weight for _, weight in kept) or 1.0
        idx = sum(value * (weight / wsum) for value, weight in kept)

    return _clip(idx, 0.0, 1.0)


def finalize_role_scores_v2(
    metrics_list: List[Dict[str, Any]],
    usage_table: List[Dict[str, Any]],
) -> None:
    """
    Overwrite each metrics dict's "role_score" with the v2 score: the
    team-relative opportunity index scaled against a fixed per-position elite
    anchor (absolute, not percentile), lightly shrunk for small samples.

    No-op (leaves the v1 values from calculate_player_metrics in place) when
    ROLE_SCORE_V2 is disabled. Mutates metrics_list in place.
    """
    if not use_role_score_v2():
        return

    team_ctx_map = build_team_opportunity_context(usage_table)
    usage_by_id = {str(p.get("id")): p for p in usage_table}

    # Does the slate actually carry red-zone data? If not (offseason / early
    # season / RZ source down), the index renormalises so TEs/RBs aren't
    # undersold by a silently-zero RZ term.
    rz_available = any(
        (_safe(c.get("rz_tgt")) > 0 or _safe(c.get("rz_rush")) > 0)
        for c in team_ctx_map.values()
    )

    for m in metrics_list:
        pid = str(m.get("player_id"))
        position = m.get("position")
        entry = usage_by_id.get(pid)
        if entry is None:
            continue
        usage = entry.get("usage") or {}
        idx = role_opportunity_index(usage, position, team_ctx_map.get(entry.get("team"), {}), rz_available)
        anchor = _ROLE_ELITE_ANCHOR.get(position)
        if idx is None or not anchor:
            continue
        # Absolute scaling: elite role -> ~100; middling role stays middling
        # regardless of cohort strength. Small samples shrink toward 0.
        conf = _clip(_safe(usage.get("games")) / _ROLE_FULL_SAMPLE_GAMES, 0.0, 1.0)
        m["role_score"] = round(_clip(idx / anchor, 0.0, 1.0) * 100.0 * conf, 1)


# Per-position weekly PPR thresholds for boom/bust weeks. Mirrors
# utils.consistency._POS_THRESHOLDS exactly (boom: week at/above is a smash
# week; bust: week below likely lost the matchup).
_BOOM_BUST_THRESHOLDS: Dict[str, Tuple[float, float]] = {
    "QB": (25.0, 15.0),
    "RB": (20.0, 8.0),
    "WR": (20.0, 8.0),
    "TE": (15.0, 5.0),
}
_DEFAULT_BOOM_BUST = (18.0, 7.0)


def _population_stddev(vals: List[float]) -> Optional[float]:
    """Population standard deviation (divide by N, not N-1). None when empty."""
    n = len(vals)
    if n == 0:
        return None
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return var ** 0.5


def _recent_vs_season_ratio(vals: List[float], recent_n: int = 3) -> Optional[float]:
    """Recent-window average ÷ baseline average − 1. None when unusable.

    Positive = trending up. E.g. 0.15 means the recent stretch is 15% above
    the baseline. The window rule (early season: latest week vs the average
    of the weeks before it; otherwise last `recent_n` vs the season average)
    is the canonical one in data_building.trend_windows, shared with the
    weekly usage-trends payload so the surfaces can never disagree again.
    """
    return _shared_trend_ratio(vals, recent_n)


def _week_team_resolver(
        season: Optional[int],
        team_by_pid: Dict[str, str],
):
    """(pid, week) -> the team the player was on THAT week.

    Prefers the per-week team map (player_week_team, via
    player_team_history.load_weekly_team_map) and falls back to the
    current usage_table team when the map has no entry for that
    player-week (or no season was given). Returned teams are in
    usage_table (players-index) form: the weekly map carries the
    nflverse form for the Rams, so LA is converted back to LAR.
    """
    wk_map: Dict[str, Dict[int, str]] = {}
    if season is not None:
        try:
            from data_building.external_data.player_team_history import (
                load_weekly_team_map,
            )
            wk_map = load_weekly_team_map(int(season)) or {}
        except Exception:
            wk_map = {}

    def resolve(pid: Any, week: Any) -> str:
        if wk_map and week is not None:
            try:
                team = (wk_map.get(str(pid)) or {}).get(int(week))
            except (TypeError, ValueError):
                team = None
            if team:
                t = str(team).strip().upper()
                return "LAR" if t == "LA" else t
        return team_by_pid.get(str(pid)) or ""

    return resolve


def _pool_team_week_pass_att(
        series_by_pid: Dict[str, List[Dict[str, Any]]],
        team_by_pid: Dict[str, str],
        season: Optional[int] = None,
) -> Dict[tuple, float]:
    """{(team, week): team pass attempts} pooled from a weekly series.

    Every player's stored pass_att counts — the QB's attempts plus any
    trick-play attempts by WR/RB — which reproduces Sleeper's TEAM_
    aggregate rows exactly (verified on the 2025 caches: player rows sum
    to 17,439 attempts, the TEAM_ rows sum to 17,439). Each week is
    pooled under the team the player was on THAT week (per-week team
    map, current-team fallback), never under his current team for the
    whole season: pooling by current team attributes a traded QB's
    entire season of attempts to his new team — when Brissett's listing
    moved to BAL in 2026, ARI's pooled denominator collapsed to 54
    (real 359) and BAL's inflated to 591 (real 247).
    """
    resolve = _week_team_resolver(season, team_by_pid)
    out: Dict[tuple, float] = {}
    for pid, weeks in series_by_pid.items():
        for w in weeks:
            team = resolve(pid, w.get("week"))
            if not team:
                continue
            key = (team, w.get("week"))
            out[key] = out.get(key, 0.0) + float(w.get("pass_att") or 0)
    return out


def upsert_yptpa_weekly_metrics(
        season: int,
        through_week: int,
        usage_table: List[Dict[str, Any]],
) -> int:
    """Write per-week YPTPA rows into player_weekly_advanced_metrics.

    Single source: the Sleeper weekly series (player_weekly_metrics via
    get_weekly_series_by_player) — never nflverse pbp. Each player-week
    stores yards_per_team_pass_att = that week's rec_yards / that week's
    team pass attempts (None when the team attempted no passes) and the
    weight w_team_pass_att = that week's team attempts, so the adv-weekly
    range aggregation (SUM(value * w) / SUM(w)) is the exact ratio of
    sums over any week range.

    Uses the same present-columns + COALESCE upsert shape as
    scripts/sync_nflverse_metrics.py's weekly writer: only position and
    this writer's two columns are ever set, so the two writers of
    player_weekly_advanced_metrics never clobber each other.

    Returns the number of player-week rows written. Raises on failure;
    the snapshot caller treats it as best-effort, like finalize.
    """
    from data_building.weekly_metrics import get_weekly_series_by_player

    series_by_pid = get_weekly_series_by_player(int(season), int(through_week)) or {}
    if not series_by_pid:
        return 0
    team_by_pid = {str(p.get("id")): (p.get("team") or "") for p in usage_table}
    team_week_att = _pool_team_week_pass_att(series_by_pid, team_by_pid,
                                             season=season)
    resolve = _week_team_resolver(season, team_by_pid)

    init_weekly_advanced_metrics_db()
    count = 0
    with get_conn() as conn:
        for pid, weeks in series_by_pid.items():
            for w in weeks:
                pos = (w.get("position") or "").upper() or None
                if pos not in ("RB", "WR", "TE"):
                    continue
                week = w.get("week")
                if week is None:
                    continue
                team = resolve(pid, week)
                if not team:
                    continue
                att = team_week_att.get((team, week), 0.0)
                rec_yds = float(w.get("rec_yards") or 0)
                value = (rec_yds / att) if att > 0 else None
                conn.execute(
                    """
                    INSERT INTO player_weekly_advanced_metrics
                        (player_id, season, week, position,
                         yards_per_team_pass_att, w_team_pass_att)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (player_id, season, week)
                    DO UPDATE SET
                        position = COALESCE(EXCLUDED.position,
                            player_weekly_advanced_metrics.position),
                        yards_per_team_pass_att = COALESCE(
                            EXCLUDED.yards_per_team_pass_att,
                            player_weekly_advanced_metrics.yards_per_team_pass_att),
                        w_team_pass_att = COALESCE(EXCLUDED.w_team_pass_att,
                            player_weekly_advanced_metrics.w_team_pass_att)
                    """,
                    (str(pid), int(season), int(week), pos, value, att),
                )
                count += 1
    return count


def _league_avg_pass_att_by_week(
        team_week_att: Dict[tuple, float],
) -> Dict[Any, float]:
    """{week: league-average team pass attempts per game} from the pool.

    The pool is keyed (team, week), so a week's league average is its
    total pooled attempts divided by the number of teams present that
    week (teams on bye are absent, exactly like a player's own bye week
    is absent from his series). Weeks whose pooled attempts are zero
    are omitted: they carry no passing volume to weight by.
    """
    totals: Dict[Any, float] = {}
    teams: Dict[Any, set] = {}
    for (team, week), att in team_week_att.items():
        totals[week] = totals.get(week, 0.0) + att
        teams.setdefault(week, set()).add(team)
    return {week: totals[week] / len(teams[week])
            for week in totals
            if teams.get(week) and totals[week] > 0}


def weighted_target_share_value(
        total_targets: float,
        league_att_sum: float,
) -> Optional[float]:
    """Weighted Target Share from ratio-of-sums parts.

    Weighted Target Share = Target Share x (team pass att/game /
    league-average team pass att/game), which is identically
    100 * (targets per game) / (league-average team pass att per game).
    ``league_att_sum`` is the sum of the weekly league averages over
    the player's own games, so targets-per-game / league-average is
    100 * total_targets / league_att_sum with the games count
    cancelling. Zero or missing league volume -> None, never a
    fabricated 0.
    """
    if not league_att_sum or league_att_sum <= 0:
        return None
    return 100.0 * float(total_targets) / float(league_att_sum)


def upsert_weighted_target_share_weekly_metrics(
        season: int,
        through_week: int,
        usage_table: List[Dict[str, Any]],
) -> int:
    """Write per-week Weighted Target Share rows into
    player_weekly_advanced_metrics.

    Single source: the Sleeper weekly series (player_weekly_metrics via
    get_weekly_series_by_player), the same pooled series YPTPA uses —
    never nflverse pbp. Each player-week stores
    weighted_target_share = 100 * that week's targets / that week's
    league-average team pass attempts (None when the league attempted
    no passes that week) and the weight w_league_pass_att = that week's
    league average, so the adv-weekly range aggregation
    (SUM(value * w) / SUM(w)) is the exact ratio of sums
    100 * SUM(targets) / SUM(league averages) over any week range, and
    the full-season range equals the season snapshot value.

    The denominator is league-wide, so a traded player's targets simply
    aggregate across stints: no team denominator ever needs resolving.

    Uses the same present-columns + COALESCE upsert shape as the YPTPA
    weekly writer: only position and this writer's two columns are ever
    set, so the writers of player_weekly_advanced_metrics never clobber
    each other.

    Returns the number of player-week rows written. Raises on failure;
    the snapshot caller treats it as best-effort, like YPTPA.
    """
    from data_building.weekly_metrics import get_weekly_series_by_player

    series_by_pid = get_weekly_series_by_player(int(season), int(through_week)) or {}
    if not series_by_pid:
        return 0
    team_by_pid = {str(p.get("id")): (p.get("team") or "") for p in usage_table}
    team_week_att = _pool_team_week_pass_att(series_by_pid, team_by_pid,
                                             season=season)
    league_by_week = _league_avg_pass_att_by_week(team_week_att)

    init_weekly_advanced_metrics_db()
    count = 0
    with get_conn() as conn:
        for pid, weeks in series_by_pid.items():
            for w in weeks:
                pos = (w.get("position") or "").upper() or None
                if pos not in ("RB", "WR", "TE"):
                    continue
                week = w.get("week")
                if week is None:
                    continue
                league_att = league_by_week.get(week, 0.0)
                targets = float(w.get("targets") or 0)
                value = weighted_target_share_value(targets, league_att)
                conn.execute(
                    """
                    INSERT INTO player_weekly_advanced_metrics
                        (player_id, season, week, position,
                         weighted_target_share, w_league_pass_att)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (player_id, season, week)
                    DO UPDATE SET
                        position = COALESCE(EXCLUDED.position,
                            player_weekly_advanced_metrics.position),
                        weighted_target_share = COALESCE(
                            EXCLUDED.weighted_target_share,
                            player_weekly_advanced_metrics.weighted_target_share),
                        w_league_pass_att = COALESCE(EXCLUDED.w_league_pass_att,
                            player_weekly_advanced_metrics.w_league_pass_att)
                    """,
                    (str(pid), int(season), int(week), pos, value, league_att),
                )
                count += 1
    return count


def finalize_weekly_series_metrics(
        metrics_list: List[Dict[str, Any]],
        usage_table: List[Dict[str, Any]],
        season: int,
        through_week: int,
) -> None:
    """Fill weekly-series derived metrics on each metrics dict, in place.

    Computes from the box-score weekly series (player_weekly_metrics) and the
    weekly expected-points table (player_weekly_advanced_metrics):
      total_snaps, rz_opp_share, rz_target_share, td_share, boom_rate,
      bust_rate, fp_cv, xfp_stddev, xfp_trend, opportunity_trend,
      yards_per_team_pass_att, team_pass_att_gp,
      weighted_target_share, league_avg_pass_att.

    Best-effort: any failure (missing tables, weekly source down) leaves the
    keys unset (None) and never raises — the snapshot write must not be gated
    on weekly data availability. Per-player errors are isolated so one bad
    player cannot poison the rest of the slate.

    RZ shares pool each player's weeks under the team listed in usage_table
    (a mid-season trade misattributes pre-trade weeks to the new team; the
    weekly layer has team_for_week if exactness is ever needed). YPTPA is
    the exception: its denominator pools per-week teams (see
    _pool_team_week_pass_att), because a QB carries a whole team's pass
    attempts and a current-team pool moves all of them on a trade.
    """
    if not metrics_list:
        return
    try:
        from data_building.weekly_metrics import get_weekly_series_by_player
    except Exception:
        logger.debug("weekly series unavailable; skipping weekly-series metrics",
                     exc_info=True)
        return

    try:
        series_by_pid = get_weekly_series_by_player(int(season), int(through_week)) or {}
    except Exception:
        logger.debug("get_weekly_series_by_player failed; skipping weekly-series metrics",
                     exc_info=True)
        return

    # Weekly expected PPR in one bulk query (per-player helper would be N queries).
    xfp_by_pid: Dict[str, List[float]] = {}
    try:
        init_weekly_advanced_metrics_db()
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT player_id, week, expected_ppr FROM player_weekly_advanced_metrics "
                "WHERE season = %s AND week <= %s ORDER BY player_id, week",
                (int(season), int(through_week)),
            ).fetchall()
        for r in rows:
            if r["expected_ppr"] is None:
                continue
            xfp_by_pid.setdefault(str(r["player_id"]), []).append(float(r["expected_ppr"]))
    except Exception:
        logger.debug("weekly xFP unavailable; xfp metrics will stay None",
                     exc_info=True)

    team_by_pid = {str(p.get("id")): (p.get("team") or "") for p in usage_table}
    metrics_by_pid = {str(m.get("player_id")): m for m in metrics_list}

    # Team pass attempts per team-week (YPTPA denominator), pooled from the
    # same series: every player's pass_att counts, QBs plus trick-play
    # attempts by WR/RB, which reproduces Sleeper's TEAM_ aggregate rows
    # exactly (verified on 2025: 17,439 player-summed = 17,439 TEAM_).
    # Pooled under each player's team THAT week, and each receiver's
    # denominator below is summed under his own per-week teams, so a
    # traded QB's attempts stay with the team he threw them for.
    team_week_att = _pool_team_week_pass_att(series_by_pid, team_by_pid,
                                             season=season)
    resolve_week_team = _week_team_resolver(season, team_by_pid)
    # League-average team pass attempts per week (Weighted Target Share
    # denominator), derived from the same pooled attempts: total pooled
    # attempts that week over the teams present that week.
    league_by_week = _league_avg_pass_att_by_week(team_week_att)

    # Team RZ denominators from the same weekly series (pooled per team).
    team_rz_targets: Dict[str, float] = {}
    team_rz_opps: Dict[str, float] = {}
    # Team offensive TD totals for td_share: every offensive TD is exactly
    # one player's rushing or receiving TD (a passing TD is the receiver's
    # receiving TD), so summing rec + rush TDs over the roster counts each
    # team TD once. Pass TDs must NOT be added or every passing TD would
    # double count.
    team_off_tds: Dict[str, float] = {}
    for pid, weeks in series_by_pid.items():
        team = team_by_pid.get(pid) or ""
        if not team:
            continue
        for w in weeks:
            rt = float(w.get("rz_targets") or 0)
            rc = float(w.get("rz_carries") or 0)
            team_rz_targets[team] = team_rz_targets.get(team, 0.0) + rt
            team_rz_opps[team] = team_rz_opps.get(team, 0.0) + rt + rc
            team_off_tds[team] = team_off_tds.get(team, 0.0) \
                + float(w.get("rec_tds") or 0) + float(w.get("rush_tds") or 0)

    for pid, m in metrics_by_pid.items():
        try:
            weeks = series_by_pid.get(pid) or []
            if not weeks:
                continue
            position = (m.get("position") or "").upper()
            boom_t, bust_t = _BOOM_BUST_THRESHOLDS.get(position, _DEFAULT_BOOM_BUST)

            ppr = [float(w["ppr_pts"]) for w in weeks if w.get("ppr_pts") is not None]
            n = len(ppr)
            if n:
                m["boom_rate"] = sum(1 for v in ppr if v >= boom_t) / n
                m["bust_rate"] = sum(1 for v in ppr if v < bust_t) / n
                mean = sum(ppr) / n
                sd = _population_stddev(ppr)
                m["fp_cv"] = (sd / mean) if (sd is not None and mean) else None
            else:
                m["boom_rate"] = None
                m["bust_rate"] = None
                m["fp_cv"] = None

            snaps = [float(w.get("snaps") or 0) for w in weeks]
            m["total_snaps"] = sum(snaps) if any(snaps) else None

            rz_t = sum(float(w.get("rz_targets") or 0) for w in weeks)
            rz_c = sum(float(w.get("rz_carries") or 0) for w in weeks)
            team = team_by_pid.get(pid) or ""
            t_targets = team_rz_targets.get(team, 0.0)
            t_opps = team_rz_opps.get(team, 0.0)
            m["rz_target_share"] = (rz_t / t_targets) if t_targets > 0 else None
            m["rz_opp_share"] = ((rz_t + rz_c) / t_opps) if t_opps > 0 else None

            own_tds = sum(float(w.get("rec_tds") or 0)
                          + float(w.get("rush_tds") or 0) for w in weeks)
            t_tds = team_off_tds.get(team, 0.0)
            m["td_share"] = (own_tds / t_tds) if t_tds > 0 else None

            # YPTPA: receiving yards per team pass attempt over the weeks
            # in the player's own series, so bye / inactive weeks (absent
            # from the series) count in neither the numerator nor the
            # denominator — the games-played basis. Receiving positions
            # only; team_pass_att_gp stores the denominator itself so the
            # basis stays inspectable. Raw float, no rounding.
            if position in ("RB", "WR", "TE"):
                rec_yds = sum(float(w.get("rec_yards") or 0) for w in weeks)
                t_att = sum(team_week_att.get(
                                (resolve_week_team(pid, w.get("week")),
                                 w.get("week")), 0.0)
                            for w in weeks)
                m["team_pass_att_gp"] = t_att if t_att > 0 else None
                m["yards_per_team_pass_att"] = \
                    (rec_yds / t_att) if t_att > 0 else None

                # Weighted Target Share: target share weighted by team
                # passing volume, identically 100 * targets per game /
                # league-average team pass attempts per game over the
                # player's own weeks (games-played basis, same series).
                # Ratio of sums: the weekly league averages over his
                # weeks sum to the denominator, so the season value and
                # any week-range aggregation of the weekly rows agree
                # exactly. The denominator is league-wide, so targets
                # aggregate across teams for a traded player with no
                # team attribution to resolve. league_avg_pass_att
                # stores that denominator as a per-game average so the
                # basis stays inspectable.
                own_targets = sum(float(w.get("targets") or 0) for w in weeks)
                league_weeks = [league_by_week[w.get("week")] for w in weeks
                                if league_by_week.get(w.get("week"))]
                league_sum = sum(league_weeks)
                m["weighted_target_share"] = weighted_target_share_value(
                    own_targets, league_sum)
                m["league_avg_pass_att"] = \
                    (league_sum / len(league_weeks)) if league_weeks else None
            else:
                m["team_pass_att_gp"] = None
                m["yards_per_team_pass_att"] = None
                m["weighted_target_share"] = None
                m["league_avg_pass_att"] = None

            xfp = xfp_by_pid.get(pid) or []
            m["xfp_stddev"] = _population_stddev(xfp)
            m["xfp_trend"] = _recent_vs_season_ratio(xfp)

            # Position key stat for the usage trend: QB snap %, RB touches,
            # WR/TE targets. snap_pct is 0-100 in the weekly table; the ratio
            # is unit-free so no rescaling is needed.
            if position == "QB":
                key_vals = [float(w.get("snap_pct") or 0) for w in weeks]
            elif position == "RB":
                key_vals = [float(w.get("touches") or 0) for w in weeks]
            else:
                key_vals = [float(w.get("targets") or 0) for w in weeks]
            m["opportunity_trend"] = _recent_vs_season_ratio(key_vals)
        except Exception:
            logger.debug("weekly-series finalize failed for player %s", pid,
                         exc_info=True)
            continue


def calculate_player_metrics(
        player_id: str,
        usage: Dict[str, float],
        position: str,
) -> Dict[str, Any]:
    """
    Calculate all advanced metrics for a single player.

    Returns dict with all metrics ready for database insertion.
    """
    receiving = calculate_receiving_metrics(usage)
    rushing = calculate_rushing_metrics(usage)
    passing = calculate_passing_metrics(usage)
    usage_metrics = calculate_usage_metrics(usage, position)
    role_score = calculate_role_score(usage, position, receiving, rushing, passing)

    games = _safe(usage.get("games")) or None

    def _vol(avg_key: str) -> Optional[float]:
        avg = _safe(usage.get(avg_key))
        if avg is None or games is None:
            return None
        return round(avg * games, 1)

    raw_tshare = _safe(usage.get("target_share"))
    target_share = round(raw_tshare * 100.0, 1) if raw_tshare > 0 else None

    return {
        "player_id": player_id,
        "position": position,
        **receiving,
        **rushing,
        **passing,
        **usage_metrics,
        "role_score": role_score,
        "usage_trend": None,
        "efficiency_trend": None,
        "games": games,
        "total_targets":    _vol("avg_targets"),
        "total_receptions": _vol("avg_receptions"),
        "total_carries":    _vol("avg_carries"),
        "total_touches":    (
            None if games is None else
            round(
                ((_safe(usage.get("avg_carries")) or 0) + (_safe(usage.get("avg_receptions")) or 0)) * games,
                1
            )
        ),
        "total_pass_att":   _vol("avg_pass_att"),
        "target_share":     target_share,
        "total_rush_tds":   _vol("avg_rush_tds"),
        "total_rec_tds":    _vol("avg_rec_tds"),
        "total_pass_tds":   _vol("avg_pass_tds"),
        "total_tds": (
            None if all(
                _vol(k) is None for k in ("avg_rush_tds", "avg_rec_tds", "avg_pass_tds")
            ) else round(sum(
                _vol(k) or 0 for k in ("avg_rush_tds", "avg_rec_tds", "avg_pass_tds")
            ), 1)
        ),
    }


def _usage_builder_accepts_force(usage_builder) -> bool:
    """True when ``usage_builder`` accepts a ``force_weeks`` keyword.

    The production builder (build_usage_map_for_season) does; the minimal
    2-arg builders injected by tests do not, and must not be handed the kwarg.
    """
    try:
        import inspect
        sig = inspect.signature(usage_builder)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "force_weeks" in params:
        return True
    return any(p.kind == p.VAR_KEYWORD for p in params.values())


def build_advanced_metrics_snapshot(
        season: int,
        completed_week: int,
        *,
        as_of_date: Optional[str] = None,
        players_index: Optional[Dict[str, Dict[str, Any]]] = None,
        usage_builder=None,
        force_weeks: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    """Build the current season snapshot directly from completed game weeks.

    This is the production entry point for base Advanced Metrics.  It deliberately
    does not read ``usage_table.json``: that file is a value-model artifact and can
    validly lag or belong to the previous season.  Sleeper weekly stats are the
    minimum viable source; PFR snaps/target-share enrichment is best-effort inside
    ``build_usage_map_for_season`` and missing premium providers never gate writes.
    One completed game is a valid sample.

    ``force_weeks`` names weeks whose Sleeper cache must be refetched even when it
    is already populated. The live refresh passes the in-progress week here so a
    game that just finished is reflected immediately; without it the current
    week's box-score cache freezes on its first partial fetch. When a custom
    ``usage_builder`` is injected that does not accept ``force_weeks`` (e.g. the
    tiny builders used in tests), the argument is silently ignored.
    """
    from collections import Counter
    from datetime import date as _date
    from utils.utils import load_players_index

    # Keep the pure calculation path importable in the lightweight CI shard.
    # sleeper_usage pulls in pandas/numpy through player metadata services, while
    # tests and callers with pre-fetched stats can inject a tiny usage builder.
    if usage_builder is None:
        from data_building.external_data.sleeper_usage import build_usage_map_for_season
        usage_builder = build_usage_map_for_season

    season, completed_week = int(season), int(completed_week)
    summary: Dict[str, Any] = {
        "season": season, "week": completed_week, "player_stats_rows": 0,
        "pbp_rows": 0, "pfr_rows": 0, "ngs_rows": 0, "snap_rows": 0,
        "players_calculated": 0, "players_inserted": 0, "players_updated": 0,
        "players_skipped": 0, "skip_reasons": {},
    }
    if completed_week < 1:
        summary["skip_reasons"] = {"no_completed_weeks": 1}
        _log_advanced_build_summary(summary)
        return summary

    index = players_index if players_index is not None else (load_players_index() or {})
    # Pass force_weeks through only when the builder accepts it, so injected
    # 2-arg test builders keep working.
    if force_weeks and _usage_builder_accepts_force(usage_builder):
        usage_map = usage_builder(season, range(1, completed_week + 1),
                                  force_weeks=force_weeks) or {}
    else:
        usage_map = usage_builder(season, range(1, completed_week + 1)) or {}
    summary["player_stats_rows"] = len(usage_map)
    # Snap counts are absent from the Sleeper usage feed; merge them from
    # nflverse so snap_share (and the snap_rows diagnostic) is populated.
    # Best-effort: never gates the snapshot write.
    try:
        _n_snap = _merge_nflverse_snap_share(usage_map, season, completed_week)
        if _n_snap:
            logger.info("merged nflverse snap share for %d players", _n_snap)
    except Exception:
        logger.exception("snap share merge failed; continuing without snap data")
    # PFR catchable-ball % is absent from the Sleeper feed too: merge
    # bad-throw / drop counts from the nflverse pfr_advstats release.
    # Best-effort: never gates the snapshot write.
    try:
        _n_catch = _merge_pfr_catchable(usage_map, season, completed_week)
        summary["pfr_catchable_rows"] = _n_catch
        if _n_catch:
            logger.info("merged PFR catchable pct for %d players", _n_catch)
    except Exception:
        logger.exception("PFR catchable merge failed; continuing without")
    # Receiving broken tackles per reception: same PFR advstats release,
    # rec file only. Best-effort like the catchable merge.
    try:
        _n_rbt = _merge_pfr_rec_broken_tackles(usage_map, season, completed_week)
        summary["pfr_rec_broken_tackles_rows"] = _n_rbt
        if _n_rbt:
            logger.info("merged PFR rec broken tackles for %d players", _n_rbt)
    except Exception:
        logger.exception("PFR rec broken tackles merge failed; continuing without")
    # PFR yards before/after contact and broken tackles are absent from the
    # Sleeper feed too; merge them from the nflverse PFR advstats release.
    # Best-effort: never gates the snapshot write.
    try:
        _n_ybc = _merge_pfr_contact_yards(usage_map, season, completed_week)
        summary["pfr_ybc_rows"] = _n_ybc
        if _n_ybc:
            logger.info("merged PFR contact yards for %d players", _n_ybc)
    except Exception:
        logger.exception("PFR contact-yards merge failed; continuing without")
    skips: Counter = Counter()
    metrics_list: List[Dict[str, Any]] = []
    usage_table: List[Dict[str, Any]] = []
    ease_map = load_matchup_ease(season)
    for pid, usage in usage_map.items():
        if not usage or (_safe(usage.get("games")) or 0) < 1:
            skips["no_games"] += 1
            continue
        meta = index.get(pid) or index.get(str(pid)) or {}
        pos = _normalize_position(meta.get("pos") or meta.get("position"))
        if pos not in ("QB", "RB", "WR", "TE"):
            skips["unsupported_position"] += 1
            continue
        try:
            metric = calculate_player_metrics(str(pid), usage, pos)
            team = meta.get("team") or ""
            metric["nfl_team"] = team or None
            metric["schedule_ease"] = (ease_map.get(team) or {}).get(pos) if team else None
            metrics_list.append(metric)
            usage_table.append({"id": str(pid), "team": team, "position": pos, "usage": usage})
            if _safe(usage.get("avg_off_snap_pct")):
                summary["snap_rows"] += 1
        except Exception:
            logger.exception("Advanced metrics calculation failed for player %s", pid)
            skips["calculation_error"] += 1

    summary["players_calculated"] = len(metrics_list)
    summary["players_skipped"] = sum(skips.values())
    summary["skip_reasons"] = dict(sorted(skips.items()))
    if metrics_list:
        finalize_role_scores_v2(metrics_list, usage_table)
        # Weekly-series derived metrics (boom/bust, consistency, trends, RZ
        # shares, snap totals). Best-effort: never gates the snapshot write.
        try:
            finalize_weekly_series_metrics(metrics_list, usage_table, season, completed_week)
        except Exception:
            logger.exception("finalize_weekly_series_metrics failed; continuing without")
        # Per-week YPTPA rows for week-range leaderboards (weekly-adv
        # table, Sleeper weekly series as the single source). Best-effort:
        # never gates the snapshot write.
        try:
            _n_yptpa = upsert_yptpa_weekly_metrics(season, completed_week, usage_table)
            if _n_yptpa:
                logger.info("wrote YPTPA weekly rows for %d player-weeks", _n_yptpa)
        except Exception:
            logger.exception("YPTPA weekly upsert failed; continuing without")
        # Per-week Weighted Target Share rows, same weekly table and
        # same Sleeper weekly series. Best-effort, like YPTPA.
        try:
            _n_wts = upsert_weighted_target_share_weekly_metrics(
                season, completed_week, usage_table)
            if _n_wts:
                logger.info("wrote Weighted Target Share weekly rows for %d player-weeks", _n_wts)
        except Exception:
            logger.exception("Weighted Target Share weekly upsert failed; continuing without")
        snapshot_date = as_of_date or _date.today().isoformat()
        inserted, updated = save_metrics_snapshot(
            metrics_list, snapshot_date, season=season, return_counts=True)
        summary["players_inserted"] = inserted
        summary["players_updated"] = updated
    _log_advanced_build_summary(summary)
    return summary


def _log_advanced_build_summary(summary: Dict[str, Any]) -> None:
    """Emit one concise, grep-friendly production diagnostic block."""
    keys = ("season", "week", "player_stats_rows", "pbp_rows", "pfr_rows",
            "ngs_rows", "snap_rows", "players_calculated", "players_inserted",
            "players_updated", "players_skipped", "skip_reasons")
    print("ADV METRICS BUILD")
    for key in keys:
        print(f"{key}={summary.get(key)}")


def load_matchup_ease(season: int) -> Dict[str, Dict[str, float]]:
    """Return {team: {pos: ease}} from the matchup_ratings cache for a season.

    ease is 0-100 (100 = easiest matchup). Returns empty dict if cache missing.
    """
    try:
        from data_building.matchup_ratings import out_path
        path = out_path(season)
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            data = _json.load(f)
        ratings = data.get("ratings") or {}
        return {team: {pos: v["ease"] for pos, v in pos_map.items()} for team, pos_map in ratings.items()}
    except Exception:
        return {}


# Season-cumulative counters in player_advanced_metrics. Every snapshot build
# recomputes these from weeks 1..completed_week, so within a season they never
# legitimately shrink; a partial build must not overwrite them with smaller
# values (see save_metrics_snapshot).
_MONOTONIC_SNAPSHOT_COUNTERS = (
    "games", "total_targets", "total_receptions",
    "total_carries", "total_touches", "total_pass_att",
    "avoided_tackles",  # PFR charting via nflverse, not PFF: kept.
)


def _clamp_monotonic_counters(
        metrics: Dict[str, Any],
        prev: Optional[Dict[str, Any]],
) -> None:
    """Clamp season-cumulative counters to the player's latest season values.

    Mutates ``metrics`` in place: for each counter, keeps the larger of this
    build's value and the player's latest stored value for the season. A None
    on either side yields to the other side; None/None stays None. Guards the
    snapshot presets' G / carries / targets / receptions / attempts columns
    against a partial build silently shrinking them.
    """
    if not prev:
        return
    for col in _MONOTONIC_SNAPSHOT_COUNTERS:
        new_v = metrics.get(col)
        old_v = prev.get(col)
        if new_v is None:
            if old_v is not None:
                metrics[col] = old_v
        elif old_v is not None:
            try:
                if old_v > new_v:
                    metrics[col] = old_v
            except TypeError:
                pass


def save_metrics_snapshot(metrics_list: List[Dict[str, Any]], as_of_date: str, season: Optional[int] = None, *, return_counts: bool = False):
    """
    Save calculated metrics to database for a specific date.

    Args:
        metrics_list: List of metric dicts from calculate_player_metrics()
        as_of_date: Date string (YYYY-MM-DD)
        season: NFL season year (e.g. 2025). If None, inferred from as_of_date.
    """
    init_advanced_metrics_db()

    if season is None:
        from datetime import datetime as _dt
        _d = _dt.strptime(as_of_date, "%Y-%m-%d")
        season = _d.year - 1 if _d.month <= 2 else _d.year

    inserted = updated = 0
    with get_conn() as conn:
        # Season-cumulative counters (games, volume totals) are recomputed from
        # scratch on every build from weeks 1..completed_week, and the
        # leaderboard reads each player's LATEST snapshot row. A partial build
        # (e.g. a transient empty week payload from the stats feed) would
        # otherwise overwrite these counters with smaller values and shrink
        # the G / carries / targets columns on every snapshot preset until the
        # next full build. Clamp each counter to the player's latest season
        # value: within a season these never legitimately shrink.
        prev_counters: Dict[str, Dict[str, Any]] = {}
        try:
            for r in conn.execute(
                "SELECT DISTINCT ON (player_id) player_id, games, total_targets,"
                " total_receptions, total_carries, total_touches, total_pass_att,"
                " avoided_tackles"
                " FROM player_advanced_metrics WHERE season = %s"
                " ORDER BY player_id, as_of_date DESC",
                (season,),
            ).fetchall():
                prev_counters[str(r["player_id"])] = {
                    c: r[c] for c in _MONOTONIC_SNAPSHOT_COUNTERS
                }
        except Exception:
            logger.debug("monotonic counter guard unavailable; continuing",
                         exc_info=True)
        for metrics in metrics_list:
            pos = (metrics.get("position") or "").upper()
            route_partic = metrics.get("snap_share") if pos in ("WR", "TE") else None
            _clamp_monotonic_counters(
                metrics, prev_counters.get(str(metrics.get("player_id"))))

            # Count insert/update outcomes for aggregate build diagnostics. The
            # existing UNIQUE(player_id, as_of_date) is safe because every daily
            # snapshot has its own date and the conflict path explicitly refreshes
            # season; provider snapshots use separate deterministic dates.
            existed = conn.execute(
                "SELECT 1 FROM player_advanced_metrics WHERE player_id=%s AND as_of_date=%s",
                (metrics["player_id"], as_of_date),
            ).fetchone()
            conn.execute("""
                INSERT INTO player_advanced_metrics (
                    player_id, as_of_date, season, position,
                    yards_per_target, catch_rate, yards_per_reception, target_quality_score,
                    catchable_tgt_pct, rec_broken_tackles_per_reception,
                    yards_per_carry, yards_per_touch, rush_td_rate,
                    ybc_per_carry, yac_per_carry, avoided_tackles,
                    yards_per_attempt, completion_pct, td_rate, int_rate,
                    catchable_pass_pct, pressure_rate_faced,
                    snap_share, opportunity_share, red_zone_usage,
                    rz_targets_pg, rz_carries_pg,
                    role_score, usage_trend, efficiency_trend, games,
                    total_targets, total_receptions, total_carries, total_touches, total_pass_att,
                    target_share, route_participation,
                    total_rush_tds, total_rec_tds, total_pass_tds, total_tds,
                    total_snaps, rz_opp_share, rz_target_share, td_share,
                    yards_per_team_pass_att, team_pass_att_gp,
                    weighted_target_share, league_avg_pass_att,
                    boom_rate, bust_rate, fp_cv,
                    xfp_stddev, xfp_trend, opportunity_trend,
                    nfl_team, schedule_ease
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s,
                    %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s,
                    %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s,
                    %s, %s,
                    %s, %s, %s,
                    %s, %s, %s,
                    %s, %s
                )
                ON CONFLICT (player_id, as_of_date)
                DO UPDATE SET
                    season = EXCLUDED.season,
                    position = EXCLUDED.position,
                    yards_per_target = COALESCE(EXCLUDED.yards_per_target, player_advanced_metrics.yards_per_target),
                    catch_rate = COALESCE(EXCLUDED.catch_rate, player_advanced_metrics.catch_rate),
                    yards_per_reception = COALESCE(EXCLUDED.yards_per_reception, player_advanced_metrics.yards_per_reception),
                    target_quality_score = EXCLUDED.target_quality_score,
                    catchable_tgt_pct = EXCLUDED.catchable_tgt_pct,
                    rec_broken_tackles_per_reception = EXCLUDED.rec_broken_tackles_per_reception,
                    yards_per_carry = EXCLUDED.yards_per_carry,
                    yards_per_touch = EXCLUDED.yards_per_touch,
                    rush_td_rate = EXCLUDED.rush_td_rate,
                    ybc_per_carry = EXCLUDED.ybc_per_carry,
                    yac_per_carry = EXCLUDED.yac_per_carry,
                    avoided_tackles = COALESCE(EXCLUDED.avoided_tackles, player_advanced_metrics.avoided_tackles),
                    yards_per_attempt = EXCLUDED.yards_per_attempt,
                    completion_pct = EXCLUDED.completion_pct,
                    td_rate = EXCLUDED.td_rate,
                    int_rate = EXCLUDED.int_rate,
                    catchable_pass_pct = EXCLUDED.catchable_pass_pct,
                    pressure_rate_faced = EXCLUDED.pressure_rate_faced,
                    snap_share = COALESCE(EXCLUDED.snap_share, player_advanced_metrics.snap_share),
                    opportunity_share = COALESCE(EXCLUDED.opportunity_share, player_advanced_metrics.opportunity_share),
                    red_zone_usage = EXCLUDED.red_zone_usage,
                    rz_targets_pg = EXCLUDED.rz_targets_pg,
                    rz_carries_pg = EXCLUDED.rz_carries_pg,
                    role_score = EXCLUDED.role_score,
                    usage_trend = EXCLUDED.usage_trend,
                    efficiency_trend = EXCLUDED.efficiency_trend,
                    games = EXCLUDED.games,
                    total_targets = EXCLUDED.total_targets,
                    total_receptions = EXCLUDED.total_receptions,
                    total_carries = EXCLUDED.total_carries,
                    total_touches = EXCLUDED.total_touches,
                    total_pass_att = EXCLUDED.total_pass_att,
                    target_share = COALESCE(EXCLUDED.target_share, player_advanced_metrics.target_share),
                    route_participation = COALESCE(EXCLUDED.route_participation, player_advanced_metrics.route_participation),
                    total_rush_tds = EXCLUDED.total_rush_tds,
                    total_rec_tds = EXCLUDED.total_rec_tds,
                    total_pass_tds = EXCLUDED.total_pass_tds,
                    total_tds = EXCLUDED.total_tds,
                    -- Weekly-series metrics: keep the existing value when the
                    -- weekly source was down and produced NULLs, so a same-day
                    -- outage cannot wipe good data.
                    total_snaps = COALESCE(EXCLUDED.total_snaps, player_advanced_metrics.total_snaps),
                    rz_opp_share = COALESCE(EXCLUDED.rz_opp_share, player_advanced_metrics.rz_opp_share),
                    rz_target_share = COALESCE(EXCLUDED.rz_target_share, player_advanced_metrics.rz_target_share),
                    td_share = COALESCE(EXCLUDED.td_share, player_advanced_metrics.td_share),
                    yards_per_team_pass_att = COALESCE(EXCLUDED.yards_per_team_pass_att, player_advanced_metrics.yards_per_team_pass_att),
                    team_pass_att_gp = COALESCE(EXCLUDED.team_pass_att_gp, player_advanced_metrics.team_pass_att_gp),
                    weighted_target_share = COALESCE(EXCLUDED.weighted_target_share, player_advanced_metrics.weighted_target_share),
                    league_avg_pass_att = COALESCE(EXCLUDED.league_avg_pass_att, player_advanced_metrics.league_avg_pass_att),
                    boom_rate = COALESCE(EXCLUDED.boom_rate, player_advanced_metrics.boom_rate),
                    bust_rate = COALESCE(EXCLUDED.bust_rate, player_advanced_metrics.bust_rate),
                    fp_cv = COALESCE(EXCLUDED.fp_cv, player_advanced_metrics.fp_cv),
                    xfp_stddev = COALESCE(EXCLUDED.xfp_stddev, player_advanced_metrics.xfp_stddev),
                    xfp_trend = COALESCE(EXCLUDED.xfp_trend, player_advanced_metrics.xfp_trend),
                    opportunity_trend = COALESCE(EXCLUDED.opportunity_trend, player_advanced_metrics.opportunity_trend),
                    nfl_team = COALESCE(EXCLUDED.nfl_team, player_advanced_metrics.nfl_team),
                    schedule_ease = COALESCE(EXCLUDED.schedule_ease, player_advanced_metrics.schedule_ease)
            """, (
                metrics["player_id"], as_of_date, season, metrics["position"],
                metrics.get("yards_per_target"), metrics.get("catch_rate"),
                metrics.get("yards_per_reception"), metrics.get("target_quality_score"),
                metrics.get("catchable_tgt_pct"),
                metrics.get("rec_broken_tackles_per_reception"),
                metrics.get("yards_per_carry"), metrics.get("yards_per_touch"),
                metrics.get("rush_td_rate"),
                metrics.get("ybc_per_carry"), metrics.get("yac_per_carry"),
                metrics.get("avoided_tackles"),
                metrics.get("yards_per_attempt"), metrics.get("completion_pct"),
                metrics.get("td_rate"), metrics.get("int_rate"),
                metrics.get("catchable_pass_pct"), metrics.get("pressure_rate_faced"),
                metrics.get("snap_share"), metrics.get("opportunity_share"),
                metrics.get("red_zone_usage"),
                metrics.get("rz_targets_pg"), metrics.get("rz_carries_pg"),
                metrics.get("role_score"), metrics.get("usage_trend"),
                metrics.get("efficiency_trend"), metrics.get("games"),
                metrics.get("total_targets"), metrics.get("total_receptions"),
                metrics.get("total_carries"), metrics.get("total_touches"),
                metrics.get("total_pass_att"),
                metrics.get("target_share"),
                route_partic,
                metrics.get("total_rush_tds"), metrics.get("total_rec_tds"),
                metrics.get("total_pass_tds"), metrics.get("total_tds"),
                metrics.get("total_snaps"), metrics.get("rz_opp_share"),
                metrics.get("rz_target_share"), metrics.get("td_share"),
                metrics.get("yards_per_team_pass_att"),
                metrics.get("team_pass_att_gp"),
                metrics.get("weighted_target_share"),
                metrics.get("league_avg_pass_att"),
                metrics.get("boom_rate"), metrics.get("bust_rate"),
                metrics.get("fp_cv"),
                metrics.get("xfp_stddev"), metrics.get("xfp_trend"),
                metrics.get("opportunity_trend"),
                metrics.get("nfl_team") or None,
                metrics.get("schedule_ease"),
            ))
            if existed:
                updated += 1
            else:
                inserted += 1

    print(f"[advanced_metrics] Saved {len(metrics_list)} player metrics for {as_of_date} (season {season})")
    if return_counts:
        return inserted, updated


def _upsert_air_yards_wopr(season: int, rows_by_player: Dict[str, Dict[str, Any]]) -> int:
    """Upsert pre-shaped {sleeper_id: {air_yards_per_game, air_yards_share, wopr}}
    rows into the latest player_advanced_metrics snapshot row per player/season.
    Returns the number of rows updated."""
    if not rows_by_player:
        return 0
    updated = 0
    with get_conn() as conn:
        for sleeper_id, vals in rows_by_player.items():
            result = conn.execute("""
                UPDATE player_advanced_metrics
                SET air_yards_per_game = %s,
                    air_yards_share    = %s,
                    wopr               = %s
                WHERE player_id = %s
                  AND season = %s
                  AND as_of_date = (
                      SELECT MAX(as_of_date) FROM player_advanced_metrics
                      WHERE player_id = %s AND season = %s
                  )
            """, (
                vals["air_yards_per_game"], vals["air_yards_share"], vals["wopr"],
                sleeper_id, season, sleeper_id, season,
            ))
            if result.rowcount:
                updated += result.rowcount
    return updated


def import_air_yards_from_stats_csv(season: int) -> int:
    """
    Read cache/stats_player_reg_{season}.csv (produced by nfl_data_py) and upsert
    air_yards_per_game and air_yards_share into player_advanced_metrics.

    Matches rows by player_id (sleeper id from players_index) and updates the
    most-recent snapshot row for each player/season.  Safe to call repeatedly.
    Returns the number of rows updated.

    Legacy path: nothing on the server produces this CSV, so prefer
    import_air_yards(), which pulls fresh from nfl_data_py and only falls back
    here.
    """
    import csv
    from pathlib import Path
    from utils.paths import CACHE_DIR

    csv_path = Path(CACHE_DIR) / f"stats_player_reg_{season}.csv"
    if not csv_path.exists():
        return 0

    # Load players index to map player display name → sleeper player_id
    players_idx_path = Path(CACHE_DIR) / "players_index_relevant.json"
    if not players_idx_path.exists():
        return 0

    import json
    with open(players_idx_path) as f:
        players_idx = json.load(f)

    # Build name (lowercase) → sleeper_id map for skill-position players.
    # players_index_relevant.json has no NFL/stats ID fields; name matching
    # achieves ~70% coverage for QB/RB/WR/TE.
    _skill = {"QB", "RB", "WR", "TE"}
    name_to_sleeper: dict = {}
    for sleeper_id, info in players_idx.items():
        pos = (info.get("pos") or "").upper()
        if pos not in _skill:
            continue
        name = (info.get("name") or "").strip().lower()
        if name:
            name_to_sleeper[name] = str(sleeper_id)

    rows_by_player: dict = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            display_name = (row.get("player_display_name") or "").strip().lower()
            sleeper_id = name_to_sleeper.get(display_name)
            if not sleeper_id:
                continue
            try:
                games = float(row.get("games") or 0) or None
                rec_air = float(row.get("receiving_air_yards") or 0) or None
                ayr_share = float(row.get("air_yards_share") or 0) or None
                wopr_raw = float(row.get("wopr") or 0) or None
            except (TypeError, ValueError):
                continue
            air_pg = round(rec_air / games, 1) if rec_air and games else None
            ayr_pct = round(ayr_share * 100.0, 1) if ayr_share else None
            wopr_val = round(wopr_raw, 3) if wopr_raw else None
            rows_by_player[sleeper_id] = {
                "air_yards_per_game": air_pg,
                "air_yards_share": ayr_pct,
                "wopr": wopr_val,
            }

    return _upsert_air_yards_wopr(season, rows_by_player)


def _aggregate_air_yards_weekly(rows) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, float]]]:
    """Aggregate weekly receiving rows into per-player and per-team totals.

    rows: iterable of dicts with player_id (gsis), recent_team, targets,
    receiving_air_yards. Weeks with no receiving involvement are skipped.
    Returns (players, teams):
      players: {gsis_id: {"ay", "targets", "games", "team"}}
      teams:   {team: {"ay", "targets"}}
    """
    players: Dict[str, Dict[str, Any]] = {}
    teams: Dict[str, Dict[str, float]] = {}
    for r in rows or []:
        pid = str(r.get("player_id") or "").strip()
        if not pid:
            continue
        ay = _safe(r.get("receiving_air_yards"))
        tg = _safe(r.get("targets"))
        if ay <= 0 and tg <= 0:
            continue
        team = str(r.get("recent_team") or "").strip().upper()
        p = players.setdefault(pid, {"ay": 0.0, "targets": 0.0, "games": 0, "team": team})
        p["ay"] += ay
        p["targets"] += tg
        p["games"] += 1
        if team:
            p["team"] = team  # most recent team wins; traded players are approximate
        t = teams.setdefault(team or "UNK", {"ay": 0.0, "targets": 0.0})
        t["ay"] += ay
        t["targets"] += tg
    return players, teams


def _air_yards_rows_from_aggregates(
    players: Dict[str, Dict[str, Any]],
    teams: Dict[str, Dict[str, float]],
    gsis_to_sleeper: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Shape per-gsis aggregates into {sleeper_id: {air_yards_per_game,
    air_yards_share, wopr}}, matching the legacy CSV import's output shape.

    WOPR uses the standard Hermsmeyer weighting: 1.5 * target_share +
    0.7 * air_yards_share (shares as 0-1 fractions).
    """
    rows: Dict[str, Dict[str, Any]] = {}
    for gsis_id, p in players.items():
        sleeper_id = (gsis_to_sleeper or {}).get(str(gsis_id))
        if not sleeper_id:
            continue
        team = teams.get(p["team"]) or {}
        team_ay = _safe(team.get("ay"))
        team_tg = _safe(team.get("targets"))
        games = p["games"] or 0
        ay = p["ay"]
        tg = p["targets"]
        ay_share_frac = (ay / team_ay) if team_ay > 0 else 0.0
        tgt_share_frac = (tg / team_tg) if team_tg > 0 else 0.0
        rows[str(sleeper_id)] = {
            "air_yards_per_game": round(ay / games, 1) if games else None,
            "air_yards_share": round(ay_share_frac * 100.0, 1),
            "wopr": round(1.5 * tgt_share_frac + 0.7 * ay_share_frac, 3),
        }
    return rows


_AY_WEEKLY_COLS = [
    "player_id", "player_name", "position", "recent_team", "season",
    "season_type", "week", "targets", "receiving_air_yards",
]


def _fetch_stats_player_week(season: int):
    """Fetch weekly player stats from nflverse's current `stats_player` release.

    Returns a DataFrame with legacy-compatible column names, or None on failure.
    The old `player_stats` release (used by nfl_data_py) was retired 2025-08-01
    and is frozen at 2024; current data lives under the `stats_player` tag.
    """
    import pandas as pd

    url = (
        "https://github.com/nflverse/nflverse-data/releases/download/"
        f"stats_player/stats_player_week_{season}.parquet"
    )
    try:
        df = pd.read_parquet(url)
    except Exception:
        return None
    if df is None or getattr(df, "empty", True):
        return None
    # Rename new-release columns back to the legacy names the pipeline expects.
    rename = {}
    if "team" in df.columns and "recent_team" not in df.columns:
        rename["team"] = "recent_team"
    if rename:
        df = df.rename(columns=rename)
    cols = [c for c in _AY_WEEKLY_COLS if c in df.columns]
    return df[cols] if cols else None


def fetch_nflverse_air_yards(
    season: int, completed_week: Optional[int] = None
) -> Dict[str, Dict[str, Any]]:
    """{sleeper_id: {air_yards_per_game, air_yards_share, wopr}} from a fresh
    nflverse pull, or {} when unavailable.

    Fetches directly from the current `stats_player` release (nflverse retired
    the old `player_stats` release that nfl_data_py uses — it's frozen at 2024).
    Falls back to nfl_data_py, then to the legacy stats CSV.
    """
    df = _fetch_stats_player_week(season)
    if df is None:
        try:
            import nfl_data_py as nfl
            df = nfl.import_weekly_data([season], columns=_AY_WEEKLY_COLS)
        except Exception:
            df = None
    if df is None or getattr(df, "empty", True):
        return {}
    try:
        if df is None or getattr(df, "empty", True):
            return {}
        rows = []
        for r in df.to_dict("records"):
            if str(r.get("season_type", "REG")).upper() != "REG":
                continue
            if completed_week is not None and _safe(r.get("week"), 0) > completed_week:
                continue
            if str(r.get("position") or "").upper() not in ("RB", "WR", "TE"):
                continue
            rows.append(r)
        players, teams = _aggregate_air_yards_weekly(rows)
        if not players:
            return {}
        from data_building.external_data.nflverse_metrics import _gsis_to_sleeper
        return _air_yards_rows_from_aggregates(players, teams, _gsis_to_sleeper())
    except Exception:
        logger.exception("nflverse air yards fetch failed; falling back to stats CSV")
        return {}


def import_air_yards(season: int, completed_week: Optional[int] = None) -> int:
    """Upsert air-yards-per-game / air-yards-share / WOPR for a season.

    Primary source is a fresh nfl_data_py pull (no stale cache-CSV dependency);
    falls back to the legacy stats-CSV import. Safe to call repeatedly.
    Returns the number of rows updated.
    """
    rows = fetch_nflverse_air_yards(season, completed_week)
    if rows:
        return _upsert_air_yards_wopr(season, rows)
    return import_air_yards_from_stats_csv(season)


def _pfr_to_sleeper_map(season: int) -> Dict[str, str]:
    """{pfr_player_id: sleeper_id} from nfl_data_py rosters (fallback: import_ids).

    Returns {} when nfl_data_py is unavailable. Used to join snap-count rows
    (keyed by PFR id) onto the Sleeper-keyed usage map.
    """
    mapping: Dict[str, str] = {}
    try:
        import nfl_data_py as nfl
    except Exception:
        return mapping
    frames = []
    for loader in (lambda: nfl.import_rosters([season]), nfl.import_ids):
        try:
            frames.append(loader())
        except Exception:
            continue
    for df in frames:
        try:
            cols = {str(c).lower(): c for c in df.columns}
            pfr_c = cols.get("pfr_id") or cols.get("pfr_player_id")
            slp_c = cols.get("sleeper_id")
            if not pfr_c or not slp_c:
                continue
            for _, row in df.iterrows():
                pfr = str(row.get(pfr_c) or "").strip()
                if not pfr or pfr.lower() in ("nan", "none"):
                    continue
                try:
                    slp = str(int(float(row.get(slp_c))))
                except (TypeError, ValueError):
                    slp = str(row.get(slp_c) or "").strip()
                if slp and slp.lower() != "nan":
                    mapping[pfr] = slp
            if mapping:
                break
        except Exception:
            continue
    return mapping


def _snap_pct_fraction(value) -> float:
    """Normalize one offense_pct reading to a 0-1 fraction.

    nfl_data_py's import_snap_counts returns offense_pct ALREADY as a 0-1
    fraction (cf. pfr_snap_counts.py formatting it with :.1%, and
    offseason_opportunity.py: "avg_off_snap_pct is already a 0-1 decimal —
    do not divide by 100"). Defensively, a reading > 1 can only be percent
    scale (0-100), so convert that; anything <= 1 passes through as-is.
    """
    v = _safe(value)
    return v / 100.0 if v > 1.0 else v


def _average_snap_pct(rows) -> Dict[str, float]:
    """rows: iterable of dicts with pfr_player_id + offense_pct.
    Returns {pfr_player_id: mean offense_pct} as 0-1 fractions."""
    acc: Dict[str, List[float]] = {}
    for r in rows or []:
        pid = str(r.get("pfr_player_id") or "").strip()
        if not pid:
            continue
        acc.setdefault(pid, []).append(_snap_pct_fraction(r.get("offense_pct")))
    return {pid: sum(v) / len(v) for pid, v in acc.items() if v}


def _merge_nflverse_snap_share(
    usage_map: Dict[str, Dict[str, Any]],
    season: int,
    completed_week: Optional[int] = None,
) -> int:
    """Fill usage['avg_off_snap_pct'] (0-1 fraction) from nfl_data_py snap counts.

    The Sleeper usage feed carries no snap data, so without this merge snap_share
    (and the snap_rows diagnostic) is always empty. Only fills players missing a
    value — never clobbers a real snap source. Best-effort: any failure leaves
    the map untouched and returns 0; never gates the snapshot write.
    """
    if not usage_map:
        return 0
    try:
        import nfl_data_py as nfl
    except Exception:
        return 0
    try:
        snaps = nfl.import_snap_counts([season])
        if snaps is None or getattr(snaps, "empty", True):
            return 0
        rows = []
        for r in snaps.to_dict("records"):
            if str(r.get("season_type", "REG")).upper() != "REG":
                continue
            if completed_week is not None and _safe(r.get("week"), 0) > completed_week:
                continue
            rows.append(r)
        avg_by_pfr = _average_snap_pct(rows)
        if not avg_by_pfr:
            return 0
        pfr_to_sleeper = _pfr_to_sleeper_map(season)
        merged = 0
        for pfr_id, avg_pct in avg_by_pfr.items():
            sleeper_id = pfr_to_sleeper.get(pfr_id)
            if not sleeper_id:
                continue
            usage = usage_map.get(sleeper_id) or usage_map.get(str(sleeper_id))
            if usage is None or usage.get("avg_off_snap_pct"):
                continue
            # avg_pct is already a 0-1 fraction (see _snap_pct_fraction);
            # do NOT divide by 100 again — that stored ~0.01 shares and the
            # leaderboard's 0.20 efficiency gate then hid every real player.
            usage["avg_off_snap_pct"] = round(avg_pct, 4)
            merged += 1
        return merged
    except Exception:
        logger.exception("nflverse snap merge failed; continuing without snap data")
        return 0


def _merge_pfr_catchable(
    usage_map: Dict[str, Dict[str, Any]],
    season: int,
    completed_week: Optional[int] = None,
) -> int:
    """Fill usage['catchable_pass_pct'] / usage['catchable_tgt_pct'] from PFR advstats.

    QB Catchable % = 1 - bad_throws / attempts; WR/TE Catchable Tgt % =
    1 - drops / targets. Bad throws and drops are PFR human charting via the
    nflverse pfr_advstats release, not PFF. The advstats files carry only the
    charted counts, so denominators are the season totals in usage_map over
    the same completed weeks: total_targets when present, otherwise the
    per-game averages (avg_pass_att / avg_targets) times games. The usage
    map never carries pass_att / targets keys; reading those was the bug
    that left both pcts permanently unfilled.

    Only completed REG weeks are aggregated; season numbers are computed as
    totals-then-divided over those weeks, never as an average of weekly pcts.
    Only fills players missing a value — never clobbers. Best-effort: any
    failure leaves the map untouched and returns 0.
    """
    if not usage_map:
        return 0
    from data_building.external_data import nflverse_metrics as _nm

    pass_totals: Dict[str, float] = {}
    drop_totals: Dict[str, float] = {}
    pressured_totals: Dict[str, float] = {}
    sacked_totals: Dict[str, float] = {}

    def _accumulate(path: Optional[str], count_col: str,
                    totals: Dict[str, float]) -> None:
        if not path:
            return
        import csv
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # A renamed upstream column must skip loudly, never total zeros.
            if count_col not in (reader.fieldnames or []):
                logger.warning(
                    "PFR catchable merge: column %s missing; skipped", count_col)
                return
            for row in reader:
                if str(row.get("game_type", "REG")).upper() != "REG":
                    continue
                try:
                    week = int(float(row.get("week") or 0))
                except (ValueError, TypeError):
                    continue
                if week <= 0:
                    continue
                if completed_week is not None and week > completed_week:
                    continue
                pid = str(row.get("pfr_player_id") or "").strip()
                if not pid:
                    continue
                try:
                    count = float(row.get(count_col) or 0)
                except (TypeError, ValueError):
                    continue
                totals[pid] = totals.get(pid, 0.0) + count

    try:
        _pass_csv = _nm.download_pfr_advstats_pass_csv(season)
        _accumulate(_pass_csv, "passing_bad_throws", pass_totals)
        _accumulate(_pass_csv, "times_pressured", pressured_totals)
        _accumulate(_pass_csv, "times_sacked", sacked_totals)
        _accumulate(_nm.download_pfr_advstats_rec_csv(season), "receiving_drop",
                    drop_totals)
    except Exception as e:
        logger.warning("PFR catchable merge: advstats unavailable (%s)", e)
        return 0
    if not pass_totals and not drop_totals and not pressured_totals:
        return 0

    try:
        crosswalk = _nm._pfr_to_sleeper()
    except Exception as e:
        logger.warning("PFR catchable merge: crosswalk unavailable (%s)", e)
        return 0
    if not crosswalk:
        return 0
    # Sleeper -> pfr (the published crosswalk is pfr -> sleeper; first wins).
    sleeper_to_pfr: Dict[str, str] = {}
    for pfr, sleeper in crosswalk.items():
        sleeper_to_pfr.setdefault(sleeper, pfr)

    def _season_total(usage: Dict[str, Any], total_key: str,
                      avg_key: str) -> float:
        """Season total for a volume key: explicit total when the usage map
        carries one, else per-game average * games (same completed weeks
        the usage builder aggregated over)."""
        total = usage.get(total_key)
        if total is not None:
            return _safe(total)
        return _safe(usage.get(avg_key)) * _safe(usage.get("games"))

    merged = 0
    for sleeper_id, usage in usage_map.items():
        pfr = sleeper_to_pfr.get(sleeper_id)
        if not pfr:
            continue
        if usage.get("catchable_pass_pct") is None and pfr in pass_totals:
            att = _season_total(usage, "total_pass_att", "avg_pass_att")
            if att > 0:
                bad = pass_totals[pfr]
                usage["catchable_pass_pct"] = round((att - bad) / att * 100.0, 1)
                merged += 1
        if usage.get("catchable_tgt_pct") is None and pfr in drop_totals:
            tgt = _season_total(usage, "total_targets", "avg_targets")
            if tgt > 0:
                drops = drop_totals[pfr]
                usage["catchable_tgt_pct"] = round((tgt - drops) / tgt * 100.0, 1)
                merged += 1
        if usage.get("pressure_rate_faced") is None and pfr in pressured_totals:
            # PFR pressure rate faced: times_pressured / (attempts + sacks
            # taken). Attempts from the usage totals; sacks from the same
            # PFR pass file (its own times_sacked column).
            att = _season_total(usage, "total_pass_att", "avg_pass_att")
            denom = att + sacked_totals.get(pfr, 0.0)
            if denom > 0:
                usage["pressure_rate_faced"] = round(
                    pressured_totals[pfr] / denom * 100.0, 1)
                merged += 1
    return merged


def _merge_pfr_rec_broken_tackles(
    usage_map: Dict[str, Dict[str, Any]],
    season: int,
    completed_week: Optional[int] = None,
) -> int:
    """Fill usage['rec_broken_tackles_per_reception'] from PFR advstats.

    Totals receiving_broken_tackles from the advstats RECEIVING file over
    completed REG weeks and divides by total receptions (totals first,
    never an average of weekly rates). Kept separate from the combined
    rush+rec broken-tackles merge: this metric is receiving only. Only
    fills players missing a value. Best-effort: any failure returns 0 and
    leaves the map untouched; a file missing the column skips loudly.
    """
    if not usage_map:
        return 0
    try:
        from data_building.external_data import nflverse_metrics as _nm
    except Exception as e:
        logger.warning("PFR rec broken tackles merge: import failed (%s)", e)
        return 0
    cw = _nm._pfr_to_sleeper()
    if not cw:
        return 0
    totals: Dict[str, float] = {}
    try:
        import csv
        path = _nm.download_pfr_advstats_rec_csv(season)
        if not path:
            return 0
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if "receiving_broken_tackles" not in (reader.fieldnames or []):
                logger.warning(
                    "PFR rec broken tackles merge: column missing; skipped")
                return 0
            for row in reader:
                if str(row.get("game_type", "REG")).upper() != "REG":
                    continue
                try:
                    week = int(float(row.get("week") or 0))
                except (ValueError, TypeError):
                    continue
                if week <= 0 or (completed_week is not None
                                 and week > completed_week):
                    continue
                pid = str(row.get("pfr_player_id") or "").strip()
                if not pid:
                    continue
                try:
                    count = float(row.get("receiving_broken_tackles") or 0)
                except (TypeError, ValueError):
                    continue
                totals[pid] = totals.get(pid, 0.0) + count
    except Exception as e:
        logger.warning("PFR rec broken tackles merge: advstats unavailable (%s)", e)
        return 0
    if not totals:
        return 0
    inv = {v: k for k, v in cw.items()}
    merged = 0
    for sleeper_id, usage in usage_map.items():
        pfr = inv.get(str(sleeper_id))
        if pfr is None or pfr not in totals:
            continue
        if usage.get("rec_broken_tackles_per_reception") is not None:
            continue
        # Season receptions: explicit total when present, else avg * games
        # (same convention as _merge_pfr_catchable's _season_total).
        total_recs = usage.get("total_receptions")
        if total_recs is None:
            total_recs = _safe(usage.get("avg_receptions")) * _safe(usage.get("games"))
        recs = _safe(total_recs)
        if recs > 0:
            usage["rec_broken_tackles_per_reception"] = round(
                totals[pfr] / recs, 2)
            merged += 1
    return merged


def _merge_pfr_contact_yards(
    usage_map: Dict[str, Dict[str, Any]],
    season: int,
    completed_week: Optional[int] = None,
) -> int:
    """Fill usage['ybc_per_carry'] / usage['yac_per_carry'] / usage['avoided_tackles'].

    Yards before contact measures the rushing lane the line created; yards
    after contact measures what the runner created himself. Both are
    aggregated as season totals over completed REG weeks then divided by
    total carries (never an average of weekly averages). The same pass also
    totals rushing_broken_tackles into usage['avoided_tackles'] (the public
    Broken Tackles total the per-carry derivative divides by carries):
    PFR's rushing-only broken-tackle count, never the rush+rec combined
    figure. Only fills players missing a value — never clobbers.
    Best-effort: any failure leaves the map untouched and returns 0;
    never gates the snapshot write.
    """
    if not usage_map:
        return 0
    try:
        import csv

        from data_building.external_data.nflverse_metrics import (
            download_pfr_advstats_rush_csv,
            _pfr_to_sleeper,
        )

        csv_path = download_pfr_advstats_rush_csv(season)
        if csv_path is None:
            return 0
        totals: Dict[str, Dict[str, float]] = {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # Older advstats files predate the broken-tackles column; only
            # total it when the file actually carries it, so a missing
            # column never fabricates a season of zeros.
            has_btk = "rushing_broken_tackles" in (reader.fieldnames or [])
            for row in reader:
                if str(row.get("game_type", "REG")).upper() != "REG":
                    continue
                try:
                    week = int(float(row.get("week") or 0))
                except (TypeError, ValueError):
                    continue
                if completed_week is not None and week > completed_week:
                    continue
                pfr_id = str(row.get("pfr_player_id") or "").strip()
                if not pfr_id:
                    continue
                try:
                    carries = float(row.get("carries") or 0)
                    ybc = float(row.get("rushing_yards_before_contact") or 0)
                    yac = float(row.get("rushing_yards_after_contact") or 0)
                    btk = float(row.get("rushing_broken_tackles") or 0) if has_btk else 0.0
                except (TypeError, ValueError):
                    continue
                if carries <= 0:
                    continue
                acc = totals.setdefault(pfr_id, {"carries": 0.0, "ybc": 0.0, "yac": 0.0, "btk": 0.0})
                acc["carries"] += carries
                acc["ybc"] += ybc
                acc["yac"] += yac
                acc["btk"] += btk
        if not totals:
            return 0
        pfr_to_sleeper = _pfr_to_sleeper()
        merged = 0
        for pfr_id, acc in totals.items():
            sleeper_id = pfr_to_sleeper.get(pfr_id)
            if not sleeper_id:
                continue
            usage = usage_map.get(sleeper_id) or usage_map.get(str(sleeper_id))
            if usage is None or acc["carries"] <= 0:
                continue
            filled = False
            if usage.get("ybc_per_carry") is None:
                usage["ybc_per_carry"] = round(acc["ybc"] / acc["carries"], 2)
                filled = True
            if usage.get("yac_per_carry") is None:
                usage["yac_per_carry"] = round(acc["yac"] / acc["carries"], 2)
                filled = True
            if has_btk and usage.get("avoided_tackles") is None:
                usage["avoided_tackles"] = acc["btk"]
                filled = True
            if filled:
                merged += 1
        return merged
    except Exception:
        logger.exception("PFR contact-yards merge failed; continuing without")
        return 0


def get_player_metrics(player_id: str, as_of_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Retrieve advanced metrics for a player.

    Args:
        player_id: Sleeper player ID
        as_of_date: Specific date (YYYY-MM-DD) or None for latest

    Returns:
        Dict with all metrics or None if not found
    """
    with get_conn() as conn:
        if as_of_date:
            row = conn.execute("""
                SELECT * FROM player_advanced_metrics
                WHERE player_id = %s AND as_of_date = %s
            """, (player_id, as_of_date)).fetchone()
        else:
            row = conn.execute("""
                SELECT * FROM player_advanced_metrics
                WHERE player_id = %s
                ORDER BY as_of_date DESC
                LIMIT 1
            """, (player_id,)).fetchone()

        if not row:
            return None
        out = dict(row)
        # Same display swap as get_player_metrics_by_season: Created Sep
        # out, computed Avg Sep Score in (for the row's own season).
        out.pop("ngs_created_separation", None)
        try:
            _sep_score = _avg_sep_scores_for_season(int(out["season"])).get(str(player_id))
        except Exception:
            _sep_score = None
        if _sep_score is not None:
            out["ngs_avg_sep_score"] = _sep_score
        return out


def get_player_metrics_by_season(player_id: str, season: int) -> Optional[Dict[str, Any]]:
    """
    Retrieve advanced metrics for a player in a given season.

    A single season can have multiple snapshot rows with complementary columns
    — e.g. a PFF NFL import (completion %, passer rating, snap share) on one
    date and the computed efficiency snapshot (role_score, yards_per_target,
    target quality) on another. Taking only the most recent row would silently
    drop whichever set landed on the older date, which is why the season view
    showed fewer metrics than Career. Instead, coalesce all rows for the season
    newest-first: the latest non-null value wins for every column.

    Args:
        player_id: Sleeper player ID
        season: NFL season year (e.g. 2025)

    Returns:
        Dict with all metrics or None if not found
    """
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT * FROM player_advanced_metrics
            WHERE player_id = %s AND season = %s
            ORDER BY as_of_date DESC
        """, (player_id, season)).fetchall()

        if not rows:
            return None

        rows = [dict(r) for r in rows]
        # Base = most recent row (carries id, position, as_of_date, season).
        merged = dict(rows[0])
        # Fill any remaining nulls from older rows in the same season.
        for older in rows[1:]:
            for key, value in older.items():
                if merged.get(key) is None and value is not None:
                    merged[key] = value
        # Created Sep is retired as a display metric (it is separation
        # minus cushion, negative for every qualified player, and ranks
        # cushion allowed more than space created). Its replacement,
        # Avg Sep Score, is computed from the season pool, not stored.
        merged.pop("ngs_created_separation", None)
        try:
            _sep_score = _avg_sep_scores_for_season(int(season)).get(str(player_id))
        except Exception:
            _sep_score = None
        if _sep_score is not None:
            merged["ngs_avg_sep_score"] = _sep_score
        _composite_attach(merged, int(season), str(player_id))
        return merged


def get_players_metrics_by_season(player_ids, season: int) -> Dict[str, Dict[str, Any]]:
    """Bulk form of get_player_metrics_by_season: one query for many players.

    Returns {player_id: merged_metrics} using the same newest-first coalescing
    (latest non-null value wins per column). Players with no rows are omitted.
    Lets callers that need a whole cohort (e.g. a positional tier average) avoid
    a query per player.
    """
    ids = [str(p) for p in (player_ids or []) if p]
    if not ids:
        return {}
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT * FROM player_advanced_metrics
            WHERE season = %s AND player_id = ANY(%s)
            ORDER BY player_id, as_of_date DESC
        """, (season, ids)).fetchall()

    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        r = dict(r)
        pid = str(r.get("player_id"))
        merged = out.get(pid)
        if merged is None:
            out[pid] = dict(r)  # first (most recent) row for this player
        else:
            for key, value in r.items():
                if merged.get(key) is None and value is not None:
                    merged[key] = value
    # Composite efficiency scores are computed from the season pool, not
    # stored: attach each requested player's score like the sep score is
    # attached in the single-player path.
    try:
        _comp = _composite_scores_for_season(int(season))
    except Exception:
        _comp = {}
    for _pid, _merged in out.items():
        for _metric, _scores in _comp.items():
            _s = _scores.get(_pid)
            if _s is not None:
                _merged[_metric] = _s
    return out


def parse_season_list(raw) -> List[int]:
    """Parse a season query into unique years, newest first.

    Accepts ``2024``, ``"2024"``, ``"2024,2025,2022"``, or an iterable of
    ints/strings. Non-numeric tokens are ignored. Used by the Adv Metrics
    page and player modal so callers can request any subset of seasons that
    actually have stored data.
    """
    if raw is None or raw == "":
        return []
    if isinstance(raw, int):
        return [int(raw)]
    if isinstance(raw, (list, tuple, set)):
        tokens = list(raw)
    else:
        tokens = str(raw).replace(" ", "").split(",")
    seen = set()
    out: List[int] = []
    for tok in tokens:
        try:
            year = int(tok)
        except (TypeError, ValueError):
            continue
        if year not in seen:
            seen.add(year)
            out.append(year)
    out.sort(reverse=True)
    return out


def get_player_career_metrics(
        player_id: str,
        seasons: Optional[List[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Retrieve career-advanced metrics aggregated across seasons for a player.

    Args:
        player_id: Sleeper player ID
        seasons: Optional subset of years to include (e.g. [2025, 2024, 2022]).
                 Years with no stored row are skipped. None = every season.

    Returns:
        Dict with aggregated career metrics or None if not found
    """
    from collections import defaultdict

    _NUMERIC_METRICS = [
        'yards_per_target', 'catch_rate', 'yards_per_reception', 'target_quality_score',
        'yards_per_carry', 'yards_per_touch', 'rush_td_rate',
        'ybc_per_carry', 'yac_per_carry',
        'catchable_pass_pct',
        'yards_per_attempt', 'completion_pct', 'td_rate', 'int_rate',
        'snap_share', 'opportunity_share', 'role_score',
        'yards_after_catch', 'yards_after_catch_per_reception', 'avg_depth_of_target',
        'contested_catch_rate', 'drop_rate', 'uncatchable_tgt_rate',
        'breakaway_percentage',
        'adjusted_completion_rate',
        'nfl_passer_rating',
        'ngs_avg_separation', 'ngs_avg_cushion', 'ngs_avg_intended_air_yards',
        'ngs_pct_share_intended_air_yards', 'ngs_avg_yac', 'ngs_avg_expected_yac',
        'ngs_avg_yac_above_expectation', 'ngs_catch_pct',
        'epa_per_play', 'passing_epa', 'rushing_epa', 'receiving_epa',
        'cpoe', 'sack_rate', 'scramble_rate', 'success_rate',
        'ngs_rush_yards_over_expected', 'ngs_rush_yards_over_expected_per_att',
        'ngs_rush_efficiency',
        'ngs_avg_time_to_throw', 'ngs_aggressiveness', 'ngs_avg_completed_air_yards',
        'ngs_avg_air_yards_to_sticks',
        'ngs_percent_attempts_gte_eight_defenders', 'ngs_avg_sep_score',
        'play_action_rate', 'play_action_epa', 'out_of_pocket_rate',
        'blitz_rate_faced', 'epa_vs_blitz', 'epa_vs_stacked_box',
        'rushing_success_rate', 'receiving_success_rate',
        'rushing_epa_per_att', 'receiving_epa_per_target',
        'qb_hit_rate', 'explosive_pass_rate',
        'total_snaps', 'rz_opp_share', 'rz_target_share', 'yards_per_team_pass_att',
        'weighted_target_share',
        'boom_rate', 'bust_rate', 'fp_cv',
        'xfp_trend', 'opportunity_trend',
        'expected_tds', 'td_over_expected',
        'total_first_downs', 'rec_first_down_rate', 'rush_first_down_rate',
        'qb_rating_when_targeted', 'pressure_rate_faced',
        'goal_line_opp_share', 'end_zone_target_rate', 'deep_target_rate',
        'stuffed_rate', 'third_down_conv_rate',
        'turnover_worthy_rate', 'contested_target_rate', 'screen_target_rate',
        'first_read_tgt_pct', 'designed_tgt_pct',
        'first_read_pct', 'first_read_share',
        'rec_broken_tackles_per_reception', 'td_share',
    ]

    with get_conn() as conn:
        rows = conn.execute("""
            SELECT * FROM player_advanced_metrics
            WHERE player_id = %s
            ORDER BY as_of_date DESC
        """, (player_id,)).fetchall()

        if not rows:
            return None

        metrics_list = [dict(row) for row in rows]
        latest = metrics_list[0]

        # Prefer the canonical fantasy position (QB/RB/WR/TE); some import
        # paths write PFF codes like "HB".  Search all rows newest-first.
        _canonical = {"QB", "RB", "WR", "TE"}
        position = None
        for r in metrics_list:
            p = _normalize_position(r.get("position"))
            if p in _canonical:
                position = p
                break
        if position is None:
            position = _normalize_position(latest.get("position"))

        # Step 1 — coalesce rows within each season so that a season with
        # two DB rows (one PFF import + one computed snapshot) contributes
        # the full column set, not just the most recent row.
        season_buckets: Dict[Optional[int], List[Dict]] = defaultdict(list)
        for r in metrics_list:
            season_buckets[r.get("season")].append(r)

        seasons_ordered = sorted(
            (s for s in season_buckets if s is not None), reverse=True
        )
        if seasons:
            wanted = set(parse_season_list(seasons))
            seasons_ordered = [s for s in seasons_ordered if s in wanted]
            if not seasons_ordered:
                return None

        if seasons_ordered:
            season_snapshots = []
            for s in seasons_ordered:
                s_rows = season_buckets[s]  # already newest-first from ORDER BY
                merged = dict(s_rows[0])
                for older in s_rows[1:]:
                    for key, value in older.items():
                        if merged.get(key) is None and value is not None:
                            merged[key] = value
                # Avg Sep Score is computed, not stored: attach this
                # season's score so Step 2 averages it like any metric.
                try:
                    _sep_score = _avg_sep_scores_for_season(int(s)).get(str(player_id))
                except Exception:
                    _sep_score = None
                if _sep_score is not None:
                    merged["ngs_avg_sep_score"] = _sep_score
                _composite_attach(merged, int(s), str(player_id))
                season_snapshots.append(merged)
        else:
            season_snapshots = [latest]

        # Step 2 — weighted average across seasons (most recent = weight 1,
        # previous = 0.5, etc.).  Track weight per column separately so a
        # metric that only exists in one season isn't diluted by the total
        # season count (e.g. PFF grades imported for just one year).
        col_sums: Dict[str, float] = {}
        col_weights: Dict[str, float] = {}

        for i, snap in enumerate(season_snapshots):
            w = 1.0 / (i + 1)
            for metric in _NUMERIC_METRICS:
                v = snap.get(metric)
                if v is not None:
                    col_sums[metric] = col_sums.get(metric, 0.0) + float(v) * w
                    col_weights[metric] = col_weights.get(metric, 0.0) + w

        aggregated: Dict[str, Any] = {
            "player_id": player_id,
            "position": position,
            "season": None,
            "as_of_date": latest.get("as_of_date"),
        }
        for metric in _NUMERIC_METRICS:
            if col_weights.get(metric, 0.0) > 0:
                aggregated[metric] = col_sums[metric] / col_weights[metric]

        return aggregated


def get_available_seasons_for_player(player_id: str) -> List[int]:
    """
    Return a list of seasons (descending) for which metrics exist for this player.

    Args:
        player_id: Sleeper player ID

    Returns:
        List of season years, e.g. [2025, 2024]
    """
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT DISTINCT season
            FROM player_advanced_metrics
            WHERE player_id = %s AND season IS NOT NULL
            ORDER BY season DESC
        """, (player_id,)).fetchall()
        return [row["season"] for row in rows]


# Minimum snap share required for a player to appear on an *efficiency* metric
# leaderboard. Rate/grade metrics are noisy for low-snap players (e.g. a backup QB
# who threw twice with 0 INTs shows a perfect INT rate), so they're excluded.
# Players whose snap_share is unknown (NULL) are NOT filtered, to avoid dropping
# PFF-sourced rows that may lack a snap share.
_MIN_SNAP_FOR_EFFICIENCY = 0.20

# Metrics exposed on the standalone Advanced Metrics leaderboard page, each mapped
# to the positions where it is meaningful (drives the page's auto position filter).
# Internal trend deltas (usage_trend, efficiency_trend) are intentionally excluded.
#   lower_better  → a smaller value ranks better (e.g. INT rate, drop rate).
#   efficiency    → rate/grade metric; gated by _MIN_SNAP_FOR_EFFICIENCY so low-snap
#                   players with degenerate values don't crowd the leaderboard.
# Usage/role metrics (role_score, snap_share, opportunity_share, red_zone_usage)
# are NOT gated — a low value simply sorts low.
_V_TARGETS   = {"col": "total_targets",    "label": "Min Targets",    "opts": [20, 40, 60, 80]}
_V_RECS      = {"col": "total_receptions", "label": "Min Receptions", "opts": [15, 25, 40, 60]}
_V_CARRIES   = {"col": "total_carries",    "label": "Min Carries",    "opts": [30, 50, 100, 150]}
_V_TOUCHES   = {"col": "total_touches",    "label": "Min Touches",    "opts": [40, 60, 100, 150]}
_V_PASS_ATT  = {"col": "total_pass_att",   "label": "Min Attempts",   "opts": [100, 200, 300, 400]}
_V_GAMES     = {"col": "games",            "label": "Min Games",      "opts": [4, 8, 12, 16]}
_V_SNAPS     = {"col": "total_snaps",      "label": "Min Snaps",      "opts": [100, 200, 400, 800]}

LEADERBOARD_METRICS: Dict[str, Dict[str, Any]] = {
    # ── Value (fantasy points above/over replacement) ────────────────────────
    # vorp/war are computed in Python (league-aware) by get_value_leaderboard,
    # not from a DB column, so they carry no computed_sql.
    "vorp":                 {"basic": True, "label": "VORP",                "category": "Value", "positions": ["QB", "RB", "WR", "TE"], "value_metric": True, "desc": "Value Over Replacement Points: season PPR points minus a replacement-level starter at the same position (league-size aware, FLEX included). This is a season total, so missed games (injury, bench) can make VORP negative even when per-game production was starter-level."},
    "war":                  {"basic": True, "label": "WAR",                 "category": "Value", "positions": ["QB", "RB", "WR", "TE"], "value_metric": True, "desc": "Wins Above Replacement: season VORP divided by points-per-win (≈ the league's weekly scoring spread). Translates points above replacement into the wins they were worth; elite players are typically 4-6+."},
    # ── General (cross-position production, usage, and grade) ─────────────────
    # Fantasy output first, then combined production, then usage/role, then grade.
    "ppr_pts":              {"label": "PPR Points",          "category": "General", "positions": ["QB", "RB", "WR", "TE"], "desc": "Total fantasy points for the period using full-PPR scoring."},
    "ppr_pts_per_game":     {"basic": True, "label": "Fantasy PPG",         "category": "General", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "PPR fantasy points per game."},
    # Total yards = rushing + receiving + passing, each derived from stored
    # efficiency x volume columns (no dedicated yardage column exists) so this
    # stays exactly Rush Yards + Rec Yards + Pass Yards.
    "total_yards":          {"label": "Total Yards",         "category": "General", "positions": ["QB", "RB", "WR", "TE"], "integer": True, "desc": "Total yards produced in the season: rushing + receiving + passing.", "computed_sql": "ROUND(COALESCE(m.yards_per_carry * m.total_carries, 0) + COALESCE(m.yards_per_reception * m.total_receptions, 0) + COALESCE(m.yards_per_attempt * m.total_pass_att, 0))", "computed_null": "((m.yards_per_carry IS NOT NULL AND m.total_carries IS NOT NULL) OR (m.yards_per_reception IS NOT NULL AND m.total_receptions IS NOT NULL) OR (m.yards_per_attempt IS NOT NULL AND m.total_pass_att IS NOT NULL))"},
    # Scrimmage yards = rushing + receiving (no passing): the combined
    # yardage behind Rush Yards + Rec Yards, so a mixed RB+WR board has a
    # single fair sort. Same derived-from-rates construction as Total Yards.
    "scrimmage_yards":      {"label": "Scrimmage Yards",     "category": "General", "positions": ["QB", "RB", "WR", "TE"], "integer": True, "min_vol": _V_TOUCHES, "desc": "Total scrimmage yards in the season: rushing yards plus receiving yards (no passing).", "computed_sql": "ROUND(COALESCE(m.yards_per_carry * m.total_carries, 0) + COALESCE(m.yards_per_reception * m.total_receptions, 0))", "computed_null": "((m.yards_per_carry IS NOT NULL AND m.total_carries IS NOT NULL) OR (m.yards_per_reception IS NOT NULL AND m.total_receptions IS NOT NULL))"},
    "scrimmage_yards_per_game": {"label": "Scrimmage Yds/G", "category": "General", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Scrimmage yards per game: rushing plus receiving yards, averaged over games played.", "computed_sql": "(COALESCE(m.yards_per_carry * m.total_carries, 0) + COALESCE(m.yards_per_reception * m.total_receptions, 0)) / NULLIF(m.games, 0)", "computed_null": "((m.yards_per_carry IS NOT NULL AND m.total_carries IS NOT NULL) OR (m.yards_per_reception IS NOT NULL AND m.total_receptions IS NOT NULL)) AND m.games IS NOT NULL AND m.games > 0"},
    "total_tds_per_game":   {"label": "Total TDs/G",         "category": "General", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Total touchdowns per game.", "computed_sql": "m.total_tds::float / NULLIF(m.games, 0)", "computed_null": "m.total_tds IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "first_downs_per_game": {"label": "First Downs/G",       "category": "General", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "First downs per game from the player's own plays: as passer plus as rusher plus as receiver, each play counted once (nflverse play-by-play). Chain-moving production, not just scoring.", "computed_sql": "m.total_first_downs::float / NULLIF(m.games, 0)", "computed_null": "m.total_first_downs IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    # Combined chain-moving rate: the numerator is the same total_first_downs
    # count behind First Downs/G (for RB/WR/TE those plays are rushes and
    # receptions, each counted once); the denominator is targets + carries
    # explicitly (total_touches is carries + receptions, a different base).
    "first_down_rate":      {"label": "First Down Rate",     "category": "General", "positions": ["RB", "WR", "TE"], "efficiency": True, "pct": True, "pct_frac": True, "min_vol": _V_TOUCHES, "desc": "Percent of opportunities (targets + carries) that earn a first down (nflverse play-by-play). The combined rate behind Rec 1st Down % and Rush 1st Down %, so RB/WR/TE flex candidates compare on one chain-moving number.", "computed_sql": "m.total_first_downs::float / NULLIF(COALESCE(m.total_targets, 0) + COALESCE(m.total_carries, 0), 0)", "computed_null": "m.total_first_downs IS NOT NULL AND (COALESCE(m.total_targets, 0) + COALESCE(m.total_carries, 0)) > 0"},
    "goal_line_opp_share":  {"label": "Goal-Line Opp Share", "category": "General", "positions": ["RB", "WR", "TE"], "pct": True, "min_vol": _V_GAMES, "desc": "Share of the team's goal-line opportunities that went to this player: carries plus targets on plays snapped at or inside the opponent's 5-yard line (nflverse play-by-play)."},
    "td_share":             {"label": "TD Share", "category": "General", "positions": ["RB", "WR", "TE"], "pct": True, "pct_frac": True, "min_vol": _V_GAMES, "desc": "Share of the team's offensive touchdowns scored by this player: his rushing plus receiving TDs over the team's total (every offensive TD is one player's rush or rec TD, so nothing double counts)."},
    "touches_per_game":     {"basic": True, "label": "Touches/G",           "category": "General", "positions": ["RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Carries plus receptions per game.", "computed_sql": "m.total_touches::float / NULLIF(m.games, 0)", "computed_null": "m.total_touches IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "rz_opps_per_game":     {"label": "RZ Opp/G",            "category": "General", "positions": ["RB", "WR", "TE", "QB"], "min_vol": _V_GAMES, "desc": "Red-zone opportunities per game: carries plus targets inside the opponent's 20 (Sleeper). The per-game rate behind RZ Touches.", "computed_sql": "m.red_zone_usage", "computed_null": "m.red_zone_usage IS NOT NULL"},
    "rz_touches":           {"label": "RZ Touches",          "category": "General", "positions": ["RB", "WR", "TE", "QB"], "integer": True, "min_vol": _V_GAMES, "desc": "Total red-zone opportunities in the season: carries plus targets inside the opponent's 20 (Sleeper). The season total behind RZ Opp/G.", "computed_sql": "ROUND(m.red_zone_usage * m.games)", "computed_null": "m.red_zone_usage IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "yards_per_touch":      {"basic": True, "label": "Yards / Touch",       "category": "General", "positions": ["RB", "WR", "TE"], "efficiency": True, "min_vol": _V_TOUCHES, "desc": "Yards gained per combined carry and reception."},
    "role_score":           {"label": "Role Score",          "category": "General", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "hidden": True, "desc": "Internal opportunity signal (feeds breakout detection); not shown on the front end. Share of team targets/carries, red-zone usage, and (QB) passing + rushing workload."},
    "snap_share":           {"basic": True, "label": "Snap Share",          "category": "General", "positions": ["QB", "RB", "WR", "TE"], "pct": True, "pct_frac": True, "min_vol": _V_GAMES, "desc": "Percent of the team's offensive snaps the player was on the field for."},
    "opportunity_share":    {"basic": True, "label": "Opportunity Share",   "category": "General", "positions": ["RB", "WR", "TE"], "pct": True, "min_vol": _V_GAMES, "desc": "Share of the team's targets plus carries that went to this player."},
    "goalline_share":       {"label": "Goalline Share",      "category": "Rushing", "positions": ["RB"], "pct": True, "min_vol": _V_GAMES, "situational_metric": True, "desc": "Share of the team's RB rush attempts inside the 10-yard line that went to this player. High goalline share means TD opportunity."},
    "short_yardage_share":  {"label": "Short Yardage Share", "category": "Rushing", "positions": ["RB"], "pct": True, "min_vol": _V_GAMES, "situational_metric": True, "desc": "Share of the team's RB rush attempts on 3rd or 4th down with 2 or fewer yards to go that went to this player. Identifies the trusted short-yardage back."},
    "third_down_share":     {"label": "Third Down Share",    "category": "Rushing", "positions": ["RB"], "pct": True, "min_vol": _V_GAMES, "situational_metric": True, "desc": "Share of the team's RB rush attempts on 3rd down that went to this player."},
    "early_down_share":     {"label": "Early Down Share",    "category": "Rushing", "positions": ["RB"], "pct": True, "min_vol": _V_GAMES, "situational_metric": True, "desc": "Share of the team's RB rush attempts on 1st and 2nd down that went to this player. The every-down role indicator."},
    "two_minute_share":     {"label": "Two Minute Share",    "category": "Rushing", "positions": ["RB"], "pct": True, "min_vol": _V_GAMES, "situational_metric": True, "desc": "Share of the team's RB rush attempts in the last 2 minutes of either half that went to this player. Hurry-up and comeback-game work."},
    "td_rate_per_opp":      {"label": "TD Rate / Opp",       "category": "General", "positions": ["RB", "WR", "TE"], "efficiency": True, "pct": True, "pct_frac": True, "min_vol": _V_TOUCHES, "desc": "Percent of opportunities (carries + targets) that result in a touchdown; scoring efficiency on volume.", "computed_sql": "m.total_tds::float / NULLIF(m.total_touches, 0)", "computed_null": "m.total_tds IS NOT NULL AND m.total_touches IS NOT NULL AND m.total_touches > 0"},
    # Per-snap production: the points/yards siblings of Targets / Snap and
    # Touches / Snap, gated on snaps like they are.
    # No computed_sql here on purpose: PPR points have no column on
    # player_advanced_metrics (they live in player_weekly_metrics), so a
    # season-table expression referencing m.ppr_pts 500s in Postgres.
    # Season mode serves this from the weekly table via _SEASON_FROM_WEEKLY
    # (SUM(ppr_pts) / SUM(snaps), the _WEEKLY_METRICS entry below).
    "pts_per_snap":         {"label": "Points / Snap",       "category": "General", "positions": ["RB", "WR", "TE"], "efficiency": True, "min_vol": _V_SNAPS, "desc": "PPR fantasy points per offensive snap; what a player scores with his playing time, independent of snap volume."},
    "yards_per_snap":       {"label": "Yards / Snap",        "category": "General", "positions": ["RB", "WR", "TE"], "efficiency": True, "min_vol": _V_SNAPS, "desc": "Scrimmage yards (rushing + receiving, the Scrimmage Yards construction) per offensive snap; yardage produced per snap played, independent of snap volume.", "computed_sql": "(COALESCE(m.yards_per_carry * m.total_carries, 0) + COALESCE(m.yards_per_reception * m.total_receptions, 0)) / NULLIF(m.total_snaps, 0)", "computed_null": "((m.yards_per_carry IS NOT NULL AND m.total_carries IS NOT NULL) OR (m.yards_per_reception IS NOT NULL AND m.total_receptions IS NOT NULL)) AND m.total_snaps IS NOT NULL AND m.total_snaps > 0"},
    "boom_rate":            {"basic": True, "label": "Boom Rate",           "category": "General", "positions": ["QB", "RB", "WR", "TE"], "pct": True, "pct_frac": True, "min_vol": _V_GAMES, "desc": "Share of games at/above the position boom threshold (QB 25 / RB-WR 20 / TE 15 PPR); how often the player wins you a week."},
    "bust_rate":            {"basic": True, "label": "Bust Rate",           "category": "General", "positions": ["QB", "RB", "WR", "TE"], "pct": True, "pct_frac": True, "lower_better": True, "min_vol": _V_GAMES, "desc": "Share of games below the position bust threshold (QB 15 / RB-WR 8 / TE 5 PPR). Lower is better; high bust rate means frequent lineup-killing weeks."},
    "fp_cv":                {"label": "FP Consistency (CV)", "category": "General", "positions": ["QB", "RB", "WR", "TE"], "lower_better": True, "min_vol": _V_GAMES, "desc": "Coefficient of variation of weekly PPR scores (std dev ÷ mean). Lower means steadier week-to-week scoring; high CV means boom-or-bust."},
    "opportunity_trend":    {"basic": True, "label": "Usage Trend",         "category": "General", "positions": ["QB", "RB", "WR", "TE"], "pct": True, "pct_frac": True, "min_vol": _V_GAMES, "desc": "Last-3-week usage vs season average on the position key stat (QB: snap %, RB: touches, WR/TE: targets), as a fraction. Positive = role is growing."},
    "schedule_ease":        {"label": "Schedule Ease",       "category": "General", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "How easy the player's remaining schedule is vs. their position (0-100, 100 = easiest), based on opponent defensive matchup ratings."},
    # ── Expected Points (xFP): opportunity-based value from play-by-play ──────
    # Every target/carry/dropback is assigned an expected fantasy value from its
    # context (air yards, completion prob, expected YAC, field position), so xFP
    # is what a league-average player would have scored on that exact workload.
    # actual − xFP = points over expected; a NEGATIVE value is fantasy points
    # "left on the board" (elite usage not yet converted). Per-game is the
    # canonical form in every reception format (season totals are just per-game
    # x games and mislead across different games played). A week range shows
    # the range per-game rate. See data_building/external_data/expected_points.py.
    "expected_ppr_per_game": {"basic": True, "label": "Expected FPTS/G", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Opportunity-based expected full-PPR fantasy points per game played. This is an expectation, not guaranteed future scoring or an unrealized-points balance.", "computed_sql": "m.expected_ppr::float / NULLIF(m.games, 0)", "computed_null": "m.expected_ppr IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "ppr_over_expected_per_game": {"basic": True, "label": "FPOE/G", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Actual minus opportunity-based expected full-PPR points per game played. Positive = converted opportunity into more than expected (often TD-driven, prone to regression); NEGATIVE = fantasy points left on the board (elite usage not yet cashed in), historically a positive-regression signal. It is not guaranteed future scoring or an unrealized-points balance.", "computed_sql": "m.ppr_over_expected::float / NULLIF(m.games, 0)", "computed_null": "m.ppr_over_expected IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "expected_half_ppr_per_game": {"label": "Expected FPTS/G (Half)", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Opportunity-based expected half-PPR fantasy points per game played. This is an expectation, not guaranteed future scoring or an unrealized-points balance.", "computed_sql": "m.expected_half_ppr::float / NULLIF(m.games, 0)", "computed_null": "m.expected_half_ppr IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "half_ppr_over_expected_per_game": {"label": "FPOE/G (Half)", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Actual minus opportunity-based expected half-PPR points per game played. NEGATIVE = fantasy points left on the board.", "computed_sql": "m.half_ppr_over_expected::float / NULLIF(m.games, 0)", "computed_null": "m.half_ppr_over_expected IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "expected_standard_per_game": {"label": "Expected FPTS/G (Std)", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Opportunity-based expected standard (non-PPR) fantasy points per game played. This is an expectation, not guaranteed future scoring or an unrealized-points balance.", "computed_sql": "m.expected_standard::float / NULLIF(m.games, 0)", "computed_null": "m.expected_standard IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "standard_over_expected_per_game": {"label": "FPOE/G (Std)", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Actual minus opportunity-based expected standard (non-PPR) points per game played. NEGATIVE = fantasy points left on the board.", "computed_sql": "m.standard_over_expected::float / NULLIF(m.games, 0)", "computed_null": "m.standard_over_expected IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "expected_tds":         {"label": "Expected TDs", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Expected touchdowns from the player's own opportunities: receiving TD equity on targets plus rushing TD equity on carries plus receiving TD equity on throws for passers (nflverse play-by-play, same model as Expected FPTS). A season total."},
    "xtd_per_game":         {"basic": True, "label": "xTD/G", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Expected touchdowns per game: the TD slice of the expected points model, from targets, carries, and throws (nflverse play-by-play).", "computed_sql": "m.expected_tds::float / NULLIF(m.games, 0)", "computed_null": "m.expected_tds IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "td_over_expected":     {"basic": True, "label": "TD vs xTD", "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Actual touchdowns (rushing + receiving + passing) minus expected touchdowns. Positive = outscored the TD expectation (regression risk); negative = TDs left on the board. Two decimals, not a percentage."},
    "xfp_trend":            {"label": "xFP Trend",           "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "pct": True, "pct_frac": True, "min_vol": _V_GAMES, "desc": "Last-3-week expected PPR/G vs season expected PPR/G, as a fraction. Positive = the player's opportunity quality is trending up, before outcomes."},
    "breakout_trend_score": {"basic": True, "label": "Breakout Score",    "category": "Expected Pts", "positions": ["QB", "RB", "WR", "TE"], "min_vol": _V_GAMES, "desc": "Composite breakout signal on a 0-100 scale: xFP Trend, Usage Trend, and FPOE/G, each min-max normalized across the qualified pool and averaged. xFP Trend is required; a missing secondary component is skipped, never invented. High = opportunity quality and role rising together."},
    # ── Passing (volume → efficiency → touchdowns → grade) ───────────────────
    # Passing yards is derived (yards/attempt x attempts) so it needs no new column.
    "total_pass_yards":     {"label": "Pass Yards",          "category": "Passing", "positions": ["QB"], "integer": True, "desc": "Total passing yards in the season.", "computed_sql": "ROUND(m.yards_per_attempt * m.total_pass_att)", "computed_null": "m.yards_per_attempt IS NOT NULL AND m.total_pass_att IS NOT NULL"},
    "yards_per_attempt":    {"basic": True, "label": "Yards / Attempt",    "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Passing yards per attempt; core passing efficiency stat."},
    "completion_pct":       {"basic": True, "label": "Completion %",       "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of pass attempts completed."},
    "adjusted_completion_rate": {"label": "Adj Completion %", "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Completion percent adjusted for drops, throwaways, spikes, and batted passes."},
    "first_read_pct": {"label": "First Read %", "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of targeted throws that went to the quarterback's first read, per FTN charting via nflverse, not PFF. Designed throws (screens, RPOs, schemed plays) count as first reads because the designed target is the first look by construction. High means a quick-strike scheme built on the primary target; low means the quarterback works through his progressions."},
    "catchable_pass_pct": {"label": "Catchable %", "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of pass attempts that were catchable (100% minus the bad-throw rate). Bad throws are charted by Pro Football Reference via nflverse, not PFF. Higher is better."},
    "pressure_rate_faced": {"label": "Pressure Rate Faced", "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "lower_better": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks (attempts plus sacks taken) on which the QB was pressured. Pressures are charted by Pro Football Reference via nflverse, not PFF. Lower is better."},
    "third_down_conv_rate": {"label": "3rd Down Conv %", "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of third-down dropbacks that end in a first down (nflverse play-by-play). The season board requires a minimum number of total attempts; week ranges require a minimum number of actual third-down dropbacks."},
    "turnover_worthy_rate": {"basic": True, "label": "Turnover-Worthy %", "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "lower_better": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks charted as turnover-worthy throws by FTN charting via nflverse, whether or not they were actually intercepted. Lower is better."},
    "cpoe":                 {"basic": True, "label": "CPOE",                "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Completion Percentage Over Expected — accuracy adjusted for throw difficulty (nflverse)."},
    "nfl_passer_rating":    {"basic": True, "label": "Passer Rating",       "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Standard NFL passer rating (0-158.3)."},
    "epa_per_play":         {"basic": True, "label": "Passing EPA / Dropback", "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Passing Expected Points Added per qualifying quarterback dropback (nflverse play-by-play). Week ranges are weighted by covered dropbacks, never by an unweighted mean of weekly rates."},
    "passing_epa":          {"label": "Passing EPA",         "category": "Passing", "positions": ["QB"], "min_vol": _V_PASS_ATT, "desc": "Total Expected Points Added on pass attempts over the season (nflverse)."},
    # Season-only by design: explosive_run_rate,
    # intended_air_yards_per_game, unrealized_air_yards and
    # unrealized_air_yards_per_game are computed here from snapshot columns
    # whose components live on different provider rows; get_metric_leaderboard
    # evaluates them over a per-player coalesced season row. They are not in
    # the weekly registries, so week-range requests return season values with
    # weeklyCapable=false (see routes/advanced_metrics_bp.py).
    "success_rate":         {"label": "Success Rate",        "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of plays with positive EPA (nflverse)."},
    "ngs_avg_time_to_throw": {"label": "Time to Throw",      "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Average seconds from snap to throw (NFL Next Gen Stats). Lower often means a quicker processor; higher can mean holding to push the ball downfield."},
    "ngs_aggressiveness":   {"label": "Aggressiveness",      "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of passing attempts thrown into tight windows (NFL Next Gen Stats). A public analogue to big-time-throw rate."},
    "ngs_avg_completed_air_yards": {"label": "Completed Air Yds", "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Average air yards on completed passes (NFL Next Gen Stats). Higher means more downfield completions, fewer checkdowns."},
    "ngs_avg_air_yards_to_sticks": {"label": "Air Yds to Sticks", "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Average air yards relative to the first-down marker (NFL Next Gen Stats). Positive means throwing past the sticks."},
    "qb_hit_rate":          {"label": "QB Hit Rate",         "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks on which the passer was hit (nflverse). A public pressure-faced proxy."},
    "explosive_pass_rate":  {"label": "Explosive Pass %",    "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of pass attempts that gained 16+ yards (nflverse). Explosive-play rate for passers."},
    "play_action_rate":     {"label": "Play-Action %",       "category": "Passing", "positions": ["QB"], "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks that are play-action (FTN charting)."},
    "play_action_epa":      {"label": "PA EPA / Play",       "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Expected Points Added per play-action dropback (FTN + nflverse)."},
    "out_of_pocket_rate":   {"label": "Out of Pocket Rate",  "category": "Passing", "positions": ["QB"], "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks where the quarterback left the pocket, per FTN charting via nflverse, not PFF."},
    "blitz_rate_faced":     {"label": "Blitz Rate Faced",    "category": "Passing", "positions": ["QB"], "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks against a blitz (FTN charting)."},
    "epa_vs_blitz":         {"label": "EPA vs Blitz",        "category": "Passing", "positions": ["QB"], "efficiency": True, "min_vol": _V_PASS_ATT, "desc": "Expected Points Added per dropback against the blitz (FTN + nflverse). Closest public 'vs pressure' split."},
    "int_rate":             {"basic": True, "label": "INT Rate",            "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "lower_better": True, "min_vol": _V_PASS_ATT, "desc": "Percent of pass attempts intercepted. Lower is better."},
    "sack_rate":            {"label": "Sack Rate",           "category": "Passing", "positions": ["QB"], "efficiency": True, "pct": True, "lower_better": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks ending in a sack. Lower is better (nflverse)."},
    "scramble_rate":        {"label": "Scramble Rate",       "category": "Passing", "positions": ["QB"], "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of dropbacks where the QB scrambled (nflverse)."},
    "passing_efficiency_score": {"label": "Passing Efficiency", "category": "Passing", "positions": ["QB"], "efficiency": True, "integer": True, "min_vol": _V_PASS_ATT, "desc": "0-100 composite of passing efficiency among qualified QBs (100 is average): completion percentage over expected, bad-throw rate (Pro Football Reference, lower is better), explosive pass rate, sack rate (lower is better) and third-down conversion rate. Requires 200 attempts. Small samples are pulled toward 100. Season only: too noisy to sort by week."},
    # Touchdown group: rate, season total, and per-game kept adjacent.
    "td_rate":              {"label": "Pass TD Rate",        "category": "Passing", "subcategory": "Passing",   "positions": ["QB"], "efficiency": True, "pct": True, "min_vol": _V_PASS_ATT, "desc": "Percent of pass attempts that result in a touchdown."},
    "pass_tds_per_game":    {"basic": True, "label": "Pass TDs/G",          "category": "Passing", "subcategory": "Passing",   "positions": ["QB"], "min_vol": _V_GAMES, "desc": "Passing touchdowns per game.", "computed_sql": "m.total_pass_tds::float / NULLIF(m.games, 0)", "computed_null": "m.total_pass_tds IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "pass_yards_per_game":  {"basic": True, "label": "Pass Yds/G",          "category": "Passing", "subcategory": "Passing",   "positions": ["QB"], "min_vol": _V_GAMES, "desc": "Passing yards per game: yards per attempt x attempts, divided by games.", "computed_sql": "m.yards_per_attempt * m.total_pass_att / NULLIF(m.games, 0)", "computed_null": "m.yards_per_attempt IS NOT NULL AND m.total_pass_att IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    # ── Rushing (volume → efficiency → touchdowns → grade) ───────────────────
    "carries_per_game":     {"basic": True, "label": "Carries/G",           "category": "Rushing", "positions": ["RB", "QB"], "min_vol": _V_GAMES, "desc": "Carries per game.", "computed_sql": "m.total_carries::float / NULLIF(m.games, 0)", "computed_null": "m.total_carries IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    # Rush yards is derived (yards/carry x carries) so it needs no stored column.
    "rush_yards_per_game":  {"basic": True, "label": "Rush Yds/G",          "category": "Rushing", "positions": ["RB", "QB"], "min_vol": _V_GAMES, "desc": "Rushing yards per game.", "computed_sql": "m.yards_per_carry * m.total_carries / NULLIF(m.games, 0)", "computed_null": "m.yards_per_carry IS NOT NULL AND m.total_carries IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "yards_per_carry":      {"basic": True, "label": "Yards / Carry",       "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "min_vol": _V_CARRIES, "desc": "Rushing yards gained per carry."},
    "total_rush_yards":     {"label": "Rush Yards",          "category": "Rushing", "positions": ["RB", "QB"], "integer": True, "min_vol": _V_CARRIES, "desc": "Total rushing yards in the season: the season total behind Yards / Carry (yards per carry x carries).", "computed_sql": "ROUND(m.yards_per_carry * m.total_carries)", "computed_null": "m.yards_per_carry IS NOT NULL AND m.total_carries IS NOT NULL"},
    "fpts_per_carry":       {"label": "FPTs/Carry",          "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "min_vol": _V_CARRIES, "desc": "PPR fantasy points per carry (0.1 × rush yards/carry + 6 × rush TD rate). Higher means more value per touch.", "computed_sql": "m.yards_per_carry * 0.1 + m.rush_td_rate * 6", "computed_null": "m.yards_per_carry IS NOT NULL AND m.rush_td_rate IS NOT NULL"},
    "breakaway_percentage": {"label": "Breakaway %",         "category": "Rushing", "positions": ["RB"], "efficiency": True, "pct": True, "min_vol": _V_CARRIES, "desc": "Percent of rushing yards that came on runs of 15+ yards; explosiveness."},
    "explosive_run_rate":   {"label": "Explosive Run %",     "category": "Rushing", "positions": ["RB"], "efficiency": True, "pct": True, "pct_frac": True, "min_vol": _V_CARRIES, "desc": "Percent of carries gaining 10+ yards; big-play rate on the ground (nflverse).", "computed_sql": "m.explosive_runs_10_plus::float / NULLIF(m.total_carries, 0)", "computed_null": "m.explosive_runs_10_plus IS NOT NULL AND m.total_carries IS NOT NULL AND m.total_carries > 0"},
    "explosive_runs_10_plus": {"label": "Explosive Runs",    "category": "Rushing", "positions": ["RB"], "integer": True, "min_vol": _V_CARRIES, "desc": "Total runs of 10+ yards in the season: the season total behind Explosive Run % (nflverse)."},
    "touches_per_snap":     {"label": "Touches / Snap",      "category": "Rushing", "positions": ["RB"], "efficiency": True, "min_vol": _V_SNAPS, "desc": "Share of offensive snaps that turn into a touch (carry or reception); how often the ball finds the player when on the field.", "computed_sql": "m.total_touches::float / NULLIF(m.total_snaps, 0)", "computed_null": "m.total_touches IS NOT NULL AND m.total_snaps IS NOT NULL AND m.total_snaps > 0"},
    "ngs_rush_yards_over_expected_per_att": {"basic": True, "label": "RYOE / Att", "category": "Rushing", "positions": ["RB"], "efficiency": True, "min_vol": _V_CARRIES, "desc": "Rush Yards Over Expected per attempt — yards created beyond what blocking/situation expected (NFL Next Gen Stats). A free creation metric, similar in spirit to elusive rating."},
    "ngs_rush_yards_over_expected": {"label": "RYOE",       "category": "Rushing", "positions": ["RB"], "min_vol": _V_CARRIES, "desc": "Total Rush Yards Over Expected in the season: the season total behind RYOE / Att (NFL Next Gen Stats). Can be negative."},
    "ngs_percent_attempts_gte_eight_defenders": {"label": "8+ Box Rate", "category": "Rushing", "positions": ["RB"], "pct": True, "min_vol": _V_CARRIES, "desc": "Percent of rush attempts against 8 or more defenders in the box (NFL Next Gen Stats). Higher means a tougher rushing diet."},
    "rushing_success_rate": {"basic": True, "label": "Rush Success %",      "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "pct": True, "min_vol": _V_CARRIES, "desc": "Percent of rushes with positive EPA (nflverse)."},
    "rushing_epa_per_att":  {"label": "Rush EPA / Att",      "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "min_vol": _V_CARRIES, "desc": "Expected Points Added per rush attempt (nflverse). Rate companion to total rushing EPA."},
    "ybc_per_carry":        {"label": "YBC / Carry",         "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "min_vol": _V_CARRIES, "desc": "Yards before contact per carry: the rushing lane the offensive line created before first contact (PFR via nflverse). Higher means better blocking. Pairs with YAC / Carry."},
    "yards_before_contact": {"label": "Yards Before Contact", "category": "Rushing", "positions": ["RB", "QB"], "integer": True, "min_vol": _V_CARRIES, "desc": "Total yards before contact in the season: the season total behind YBC / Carry (yards before contact per carry x carries, PFR via nflverse).", "computed_sql": "ROUND(m.ybc_per_carry * m.total_carries)", "computed_null": "m.ybc_per_carry IS NOT NULL AND m.total_carries IS NOT NULL"},
    "yac_per_carry":        {"label": "YAC / Carry",         "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "min_vol": _V_CARRIES, "desc": "Yards after contact per carry: what the runner created himself after first contact (PFR via nflverse). Higher means more tackle-breaking. Pairs with YBC / Carry."},
    "yards_after_contact":  {"label": "Yards After Contact", "category": "Rushing", "positions": ["RB", "QB"], "integer": True, "min_vol": _V_CARRIES, "desc": "Total yards after contact in the season: the season total behind YAC / Carry (yards after contact per carry x carries, PFR via nflverse).", "computed_sql": "ROUND(m.yac_per_carry * m.total_carries)", "computed_null": "m.yac_per_carry IS NOT NULL AND m.total_carries IS NOT NULL"},
    "epa_vs_stacked_box":   {"label": "EPA vs 8+ Box",       "category": "Rushing", "positions": ["RB"], "efficiency": True, "min_vol": _V_CARRIES, "desc": "Expected Points Added per rush against 8 or more defenders in the box (FTN + nflverse)."},
    "avoided_tackles_per_carry":   {"label": "Broken Tackles/Carry", "category": "Rushing", "positions": ["RB"], "min_vol": _V_CARRIES, "desc": "Broken tackles per carry on rush attempts (PFR charting via nflverse).", "computed_sql": "m.avoided_tackles::float / NULLIF(v.vol, 0)", "computed_null": "m.avoided_tackles IS NOT NULL"},
    "avoided_tackles":      {"label": "Broken Tackles",      "category": "Rushing", "positions": ["RB"], "integer": True, "min_vol": _V_CARRIES, "desc": "Total broken tackles on rush attempts in the season: the season total behind Broken Tackles/Carry (PFR charting via nflverse)."},
    "rz_opp_share":         {"basic": True, "label": "RZ Opp Share",        "category": "Rushing", "positions": ["RB"], "pct": True, "pct_frac": True, "min_vol": _V_GAMES, "desc": "Share of the team's red-zone opportunities (carries + targets inside the 20) that went to this player; the goal-line role in one number."},
    # Touchdown group: rate, season total, and per-game kept adjacent.
    "rush_td_rate":         {"label": "Rush TD Rate",        "category": "Rushing", "subcategory": "Rushing",   "positions": ["RB", "QB"], "efficiency": True, "pct": True, "pct_frac": True, "min_vol": _V_CARRIES, "desc": "Percent of carries that result in a touchdown."},
    "rush_first_down_rate": {"label": "Rush 1st Down %",     "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "pct": True, "min_vol": _V_CARRIES, "desc": "Percent of carries that earn a first down (nflverse play-by-play). Chain-moving rate on the ground."},
    "stuffed_rate":         {"label": "Stuffed %",           "category": "Rushing", "positions": ["RB", "QB"], "efficiency": True, "pct": True, "lower_better": True, "min_vol": _V_CARRIES, "desc": "Percent of carries stopped at or behind the line of scrimmage (yards gained <= 0) (nflverse play-by-play). Lower is better."},
    "rush_tds_per_game":    {"basic": True, "label": "Rush TDs/G",          "category": "Rushing", "subcategory": "Rushing",   "positions": ["RB", "QB"], "min_vol": _V_GAMES, "desc": "Rushing touchdowns per game.", "computed_sql": "m.total_rush_tds::float / NULLIF(m.games, 0)", "computed_null": "m.total_rush_tds IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "rushing_epa":          {"label": "Rushing EPA",         "category": "Rushing", "positions": ["RB", "QB"], "min_vol": _V_CARRIES, "desc": "Total Expected Points Added on rushing attempts over the season (nflverse)."},
    "rushing_efficiency_score": {"label": "Rushing Efficiency", "category": "Rushing", "positions": ["RB"], "efficiency": True, "integer": True, "min_vol": _V_CARRIES, "desc": "0-100 composite of rushing efficiency among qualified RBs (100 is average): rushing success rate, explosive run rate (10+ yard runs), rushing EPA per attempt, first-down rate and stuffed rate (lower is better), all from nflverse play-by-play. Requires 100 carries. Small samples are pulled toward 100."},
    "rb_creation_score":    {"label": "RB Creation",         "category": "Rushing", "positions": ["RB"], "efficiency": True, "integer": True, "min_vol": _V_CARRIES, "desc": "0-100 composite of what a runner creates himself among qualified RBs (100 is average): rushing yards over expected per attempt (NFL Next Gen Stats), yards after contact per carry and broken tackles per carry (Pro Football Reference), and breakaway rate (share of rushing yards on 15+ yard runs). Requires 100 carries. Small samples are pulled toward 100. Season only: too noisy to sort by week."},
    "rb_blocking_context":  {"label": "RB Blocking Context", "category": "Rushing", "positions": ["RB"], "efficiency": True, "integer": True, "min_vol": _V_CARRIES, "desc": "0-100 score for the rushing context a back was given, not his own skill (100 is average): yards before contact per carry (Pro Football Reference), stacked-box rate and time to the line of scrimmage (NFL Next Gen Stats, lower is better for both), and his team's rushing EPA per attempt. A high score means the blocking and situation helped him; it is not a grade of the runner. Requires 100 carries."},
    # ── Receiving (volume → opportunity → efficiency → touchdowns → alignment) ─
    "targets_per_game":     {"basic": True, "label": "Targets/G",           "category": "Receiving", "positions": ["WR", "RB", "TE"], "min_vol": _V_GAMES, "desc": "Targets per game.", "computed_sql": "m.total_targets::float / NULLIF(m.games, 0)", "computed_null": "m.total_targets IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "receptions_per_game":  {"label": "Receptions/G",        "category": "Receiving", "positions": ["WR", "RB", "TE"], "min_vol": _V_GAMES, "desc": "Receptions per game.", "computed_sql": "m.total_receptions::float / NULLIF(m.games, 0)", "computed_null": "m.total_receptions IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    # Rec yards is derived (yards/reception x receptions) so it needs no stored column.
    "rec_yards_per_game":   {"basic": True, "label": "Rec Yds/G",           "category": "Receiving", "positions": ["WR", "RB", "TE"], "min_vol": _V_GAMES, "desc": "Receiving yards per game.", "computed_sql": "m.yards_per_reception * m.total_receptions / NULLIF(m.games, 0)", "computed_null": "m.yards_per_reception IS NOT NULL AND m.total_receptions IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "total_rec_yards":      {"label": "Rec Yards",           "category": "Receiving", "positions": ["WR", "RB", "TE"], "integer": True, "min_vol": _V_RECS, "desc": "Total receiving yards in the season: the season total behind Yards / Reception and Yards / Target (yards per reception x receptions).", "computed_sql": "ROUND(m.yards_per_reception * m.total_receptions)", "computed_null": "m.yards_per_reception IS NOT NULL AND m.total_receptions IS NOT NULL"},
    "target_share":         {"basic": True, "label": "Target Share",        "category": "Receiving", "positions": ["WR", "TE", "RB"], "pct": True, "min_vol": _V_GAMES, "desc": "Percent of the team's total targets directed at this player."},
    "weighted_target_share": {"label": "Weighted Tgt Share", "category": "Receiving", "positions": ["WR", "RB", "TE"], "pct": True, "min_vol": _V_GAMES, "desc": "Target share weighted by team passing volume: targets per game as a percent of the league-average team pass attempts per game in games he played. The same target share counts for less on a team that rarely throws, so opportunity is comparable across offenses."},
    "air_yards_per_game":   {"label": "Air Yards / Game",    "category": "Receiving", "positions": ["WR", "TE"], "min_vol": _V_GAMES, "desc": "Receiving air yards (distance thrown in the air to the player) per game; a measure of downfield target volume."},
    "air_yards_share":      {"label": "Air Yards Share",     "category": "Receiving", "positions": ["WR", "TE"], "pct": True, "min_vol": _V_GAMES, "desc": "Share of the team's total passing air yards directed at this player; combines target share with depth of target."},
    # Unrealized air yards: intended minus actually earned (receiving yards).
    # The yardage the QB threw at the player that never turned into production —
    # deep targets dropped, overthrown, or broken up. High unrealized air yards
    # with the target volume to back it up is a spike-week ceiling signal.
    "unrealized_air_yards": {"label": "Unrealized Air Yards", "category": "Receiving", "positions": ["WR", "TE"], "min_vol": _V_TARGETS, "desc": "Season air yards that never became production: NGS intended air yards minus receiving yards. High values flag deep targets that fell incomplete — boom-week ceiling, not banked points.", "computed_sql": "COALESCE(m.ngs_avg_intended_air_yards, 0) * COALESCE(m.total_targets, 0) - COALESCE(m.yards_per_reception, 0) * COALESCE(m.total_receptions, 0)", "computed_null": "m.ngs_avg_intended_air_yards IS NOT NULL AND m.total_targets IS NOT NULL"},
    "unrealized_air_yards_per_game": {"label": "Unrealized AY/G", "category": "Receiving", "positions": ["WR", "TE"], "min_vol": _V_TARGETS, "desc": "Unrealized air yards per game: intended air yards minus receiving yards, averaged over games played. The per-game ceiling signal behind the season total.", "computed_sql": "(COALESCE(m.ngs_avg_intended_air_yards, 0) * COALESCE(m.total_targets, 0) - COALESCE(m.yards_per_reception, 0) * COALESCE(m.total_receptions, 0)) / NULLIF(m.games, 0)", "computed_null": "m.ngs_avg_intended_air_yards IS NOT NULL AND m.total_targets IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "intended_air_yards_per_game": {"label": "Intended AY/G", "category": "Receiving", "positions": ["WR", "TE"], "min_vol": _V_TARGETS, "desc": "NGS intended air yards (distance thrown in the air to the player, completions or not) per game; the raw downfield-target volume before catch rates and YAC.", "computed_sql": "m.ngs_avg_intended_air_yards * m.total_targets / NULLIF(m.games, 0)", "computed_null": "m.ngs_avg_intended_air_yards IS NOT NULL AND m.total_targets IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    "intended_air_yards_share": {"label": "Intended AY Share", "category": "Receiving", "positions": ["WR", "TE"], "pct": True, "min_vol": _V_TARGETS, "desc": "Share of the team's intended passing air yards directed at this player (NFL Next Gen Stats). The pure downfield-funnel read, before any catch happens.", "computed_sql": "m.ngs_pct_share_intended_air_yards", "computed_null": "m.ngs_pct_share_intended_air_yards IS NOT NULL"},
    "wopr":                 {"basic": True, "label": "WOPR",                "category": "Receiving", "positions": ["WR", "TE", "RB"], "min_vol": _V_GAMES, "desc": "Weighted Opportunity Rating: 1.5 × target share + 0.7 × air-yards share. Combines target volume and downfield opportunity."},
    "rz_target_share":      {"label": "RZ Target Share",     "category": "Receiving", "positions": ["WR", "TE"], "pct": True, "pct_frac": True, "min_vol": _V_GAMES, "desc": "Share of the team's red-zone targets directed at this player; the trusted red-zone receiver in one number."},
    "targets_per_snap":     {"label": "Targets / Snap",      "category": "Receiving", "positions": ["WR", "TE"], "efficiency": True, "min_vol": _V_SNAPS, "desc": "Targets per offensive snap; how often the player is looked at when on the field, independent of snap volume.", "computed_sql": "m.total_targets::float / NULLIF(m.total_snaps, 0)", "computed_null": "m.total_targets IS NOT NULL AND m.total_snaps IS NOT NULL AND m.total_snaps > 0"},
    "yards_per_target":     {"basic": True, "label": "Yards / Target",      "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "Receiving yards earned per time targeted; measures efficiency on volume."},
    "yards_per_team_pass_att": {"label": "Yards / Team Pass Att", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "min_vol": _V_GAMES, "desc": "Receiving yards per pass attempt by the player's team in games he played. Combines target share, efficiency, and team passing volume in one production rate; the closest available stand-in for yards per route run, which needs route data the feed does not carry."},
    "yards_per_reception":  {"label": "Yards / Reception",   "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "min_vol": _V_RECS, "desc": "Average yards gained per catch; higher means a more downfield/explosive role."},
    "catch_rate":           {"basic": True, "label": "Catch Rate",          "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "pct_frac": True, "min_vol": _V_TARGETS, "desc": "Percent of targets caught."},
    "fpts_per_target":      {"label": "FPTs/Target",         "category": "Receiving", "positions": ["WR", "TE", "RB"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "PPR receiving fantasy points per target: (receptions + 0.1 × receiving yards + 6 × receiving TDs) ÷ targets.", "computed_sql": "(m.total_receptions + m.yards_per_reception * m.total_receptions * 0.1 + m.total_rec_tds * 6)::float / NULLIF(m.total_targets, 0)", "computed_null": "m.yards_per_reception IS NOT NULL AND m.total_rec_tds IS NOT NULL AND m.total_receptions IS NOT NULL AND m.total_targets IS NOT NULL"},
    "avg_depth_of_target":  {"basic": True, "label": "aDOT",                "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "Average depth of target: how far downfield (in yards) the player is thrown to."},
    "racr":                 {"label": "RACR",                "category": "Receiving", "positions": ["WR", "TE", "RB"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "Receiving yards per air yard (RACR): receiving yards divided by the total air yards on the player's targets, from nflverse play-by-play. Above 1.0 means yards after the catch outran the throw depth. A ratio, not a percentage."},
    "yards_after_catch_per_reception": {"label": "YAC / Reception", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "min_vol": _V_RECS, "desc": "Average yards gained after the catch per reception."},
    "yards_after_catch":    {"label": "YAC",                 "category": "Receiving", "positions": ["WR", "RB", "TE"], "integer": True, "min_vol": _V_RECS, "desc": "Total yards after the catch in the season: the season total behind YAC / Reception."},
    "rec_broken_tackles_per_reception": {"label": "Broken Tackles / Catch", "category": "Receiving", "positions": ["WR", "RB", "TE"], "min_vol": _V_RECS, "desc": "Broken tackles per reception on receiving plays only (Pro Football Reference charting): PFR receiving broken tackles over receptions. Two decimals, not a percentage. Distinct from the combined rush plus rec broken tackle rates."},
    "ngs_avg_yac_above_expectation": {"label": "YAC Over Exp", "category": "Receiving", "positions": ["WR", "TE", "RB"], "efficiency": True, "min_vol": _V_RECS, "desc": "Yards after catch above expectation given the catch situation (NFL Next Gen Stats)."},
    "ngs_avg_separation":   {"label": "Separation",          "category": "Receiving", "positions": ["WR", "TE"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "Average yards of separation from the nearest defender at the catch point (NFL Next Gen Stats)."},
    "ngs_avg_cushion":      {"label": "Cushion",             "category": "Receiving", "positions": ["WR", "TE"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "Average yards of cushion the defender gives at the snap (NFL Next Gen Stats)."},
    "ngs_avg_sep_score":    {"label": "Avg Sep Score",       "category": "Receiving", "positions": ["WR", "TE"], "efficiency": True, "min_vol": _V_TARGETS, "integer": True, "desc": "0-100 score: the percentile of a player's average separation among qualified players at the same position (50 is the middle of the pack), from NFL Next Gen Stats. Separation is charted only on targeted plays, so the score cannot see routes where a receiver was open but not thrown to."},
    "receiving_efficiency_score": {"label": "Receiving Efficiency", "category": "Receiving", "positions": ["WR", "TE"], "efficiency": True, "integer": True, "min_vol": _V_TARGETS, "desc": "0-100 composite of receiving efficiency among qualified players at the same position (100 is average): EPA per target, YAC above expectation and average separation (NFL Next Gen Stats), broken tackles per reception and yards after catch per reception (Pro Football Reference), receiving success rate and explosive reception rate (targets gaining 16+ yards). Requires 50 targets for WRs and 65 for TEs. Small samples are pulled toward 100."},
    "receiving_success_rate": {"label": "Rec Success %",     "category": "Receiving", "positions": ["WR", "TE", "RB"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of targets with positive EPA (nflverse)."},
    "receiving_epa_per_target": {"label": "Rec EPA / Tgt",   "category": "Receiving", "positions": ["WR", "TE", "RB"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "Expected Points Added per target (nflverse). Rate companion to total receiving EPA."},
    "explosive_rec_rate":   {"label": "Explosive Rec %",     "category": "Receiving", "positions": ["WR", "TE", "RB"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of targets that gained 16+ yards (nflverse play-by-play)."},
    "contested_catch_rate": {"label": "Contested Catch %",   "category": "Receiving", "positions": ["WR", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of contested (tightly covered) targets the player came down with."},
    "qb_rating_when_targeted": {"label": "QB Rating vs Tgt", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "min_vol": _V_TARGETS, "desc": "Standard NFL passer rating (0 to 158.3) on throws targeting this player: attempts are his targets, with completions, receiving yards, receiving TDs, and interceptions on those throws, totals first (nflverse play-by-play). One decimal, not a percentage."},
    "end_zone_target_rate": {"label": "End Zone Tgt %", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of targets thrown into the end zone: the throw traveled at least as far in the air as the distance to the goal line (nflverse play-by-play)."},
    "deep_target_rate": {"label": "Deep Tgt %", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of targets thrown 20+ air yards downfield (nflverse play-by-play)."},
    "contested_target_rate": {"label": "Contested Tgt %", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of charted targets that were contested (tightly covered), per FTN charting via nflverse. Not the same as Contested Catch %: this is how often coverage was tight, not whether the catch was made."},
    "screen_target_rate": {"label": "Screen Tgt %", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of charted targets that were screen passes, per FTN charting via nflverse. Designed short-game usage."},
    "first_read_tgt_pct": {"label": "First-Read Tgt %", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of charted targets where the receiver was the quarterback's first read, per FTN charting via nflverse, not PFF. Higher is better: the passing game is designed to go to him first."},
    "designed_tgt_pct": {"label": "Designed Tgt %", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of charted targets on designed plays with no quarterback progression (screens, RPOs and other schemed touches), per FTN charting via nflverse, not PFF. A usage type, not a quality grade: high means the offense schemes him the ball."},
    "first_read_share": {"label": "First-Read Share", "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of his team's first-read plus designed targeted throws that went to this receiver, per FTN charting via nflverse, not PFF. Designed throws count as first-read throws: the designed target is the first look by construction. Higher is better: the offense's first-look passing runs through him."},
    "rec_first_down_rate":  {"label": "Rec 1st Down %",      "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "min_vol": _V_TARGETS, "desc": "Percent of targets that result in a first down (nflverse play-by-play). How often a target moves the chains, not just catches."},
    "drop_rate":            {"label": "Drop Rate",           "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "lower_better": True, "min_vol": _V_TARGETS, "desc": "Percent of catchable targets dropped. Lower is better."},
    "uncatchable_tgt_rate": {"label": "Uncatchable Tgt %",   "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "pct": True, "lower_better": True, "min_vol": _V_TARGETS, "desc": "Percent of targets charted as uncatchable by FTN charting (off-target throws the receiver had no realistic chance to catch), via the nflverse FTN release, not PFF. Lower is better: a high rate means poor QB throw quality, not poor receiving."},
    "target_quality_score": {"label": "Target Quality",      "category": "Receiving", "positions": ["WR", "RB", "TE"], "efficiency": True, "min_vol": _V_TARGETS, "hidden": True, "desc": "Legacy internal composite of targets per game, yards per target, and receiving touchdowns; hidden because it does not adjust for target depth, location, or game situation."},
    "receiving_epa":        {"label": "Receiving EPA",       "category": "Receiving", "positions": ["WR", "TE", "RB"], "min_vol": _V_TARGETS, "desc": "Total Expected Points Added on targets over the season (nflverse)."},
    # Touchdown group: season total and per-game kept adjacent.
    "rec_tds_per_game":     {"basic": True, "label": "Rec TDs/G",           "category": "Receiving", "subcategory": "Receiving", "positions": ["WR", "TE", "RB"], "min_vol": _V_GAMES, "desc": "Receiving touchdowns per game.", "computed_sql": "m.total_rec_tds::float / NULLIF(m.games, 0)", "computed_null": "m.total_rec_tds IS NOT NULL AND m.games IS NOT NULL AND m.games > 0"},
    # Alignment / usage splits.
}

# Metrics that can be filtered to a week range using player_weekly_metrics.
# sql:       aggregation expression; snap_pct / target_share divide by 100 because
#            those columns are stored as 0-100 in weekly_metrics but the LEADERBOARD
#            spec has pct_frac=True expecting a 0-1 fraction.
# min_col:   SQL expression for the volume column used in the optional HAVING filter
#            (None = no per-metric volume filter, just needs ≥1 week of data).
# min_label: label shown in the Min filter control when week range is active.
# min_opts:  options offered in that control; [] means the control is hidden.
_WEEKLY_METRICS: Dict[str, Any] = {
    "snap_share":          {"sql": "AVG(snap_pct) / 100.0",                                                "min_col": None,              "min_label": "Min Weeks", "min_opts": []},
    "target_share":        {"sql": "AVG(target_share)",                                                    "min_col": None,              "min_label": "Min Weeks", "min_opts": []},
    "yards_per_target":    {"sql": "SUM(rec_yards)::float / NULLIF(SUM(targets), 0)",                      "min_col": "SUM(targets)",    "min_label": "Min Targets", "min_opts": [5, 10, 20, 40]},
    "yards_per_reception": {"sql": "SUM(rec_yards)::float / NULLIF(SUM(receptions), 0)",                   "min_col": "SUM(receptions)", "min_label": "Min Recs",    "min_opts": [5, 10, 20]},
    "catch_rate":          {"sql": "SUM(receptions)::float / NULLIF(SUM(targets), 0)",                     "min_col": "SUM(targets)",    "min_label": "Min Targets", "min_opts": [5, 10, 20, 40]},
    "yards_per_carry":     {"sql": "SUM(rush_yards)::float / NULLIF(SUM(carries), 0)",                     "min_col": "SUM(carries)",    "min_label": "Min Carries", "min_opts": [5, 10, 20, 40]},
    "yards_per_touch":     {"sql": "(SUM(rec_yards) + SUM(rush_yards))::float / NULLIF(SUM(touches), 0)",  "min_col": "SUM(touches)",    "min_label": "Min Touches", "min_opts": [5, 10, 20, 40]},
    "targets_per_game":    {"sql": "AVG(targets)",                                                         "min_col": None,              "min_label": "Min Weeks", "min_opts": []},
    "receptions_per_game": {"sql": "AVG(receptions)",                                                      "min_col": None,              "min_label": "Min Weeks", "min_opts": []},
    "rec_yards_per_game":  {"sql": "AVG(rec_yards)",                                                       "min_col": None,              "min_label": "Min Weeks", "min_opts": []},
    "carries_per_game":    {"sql": "AVG(carries)",                                                         "min_col": None,              "min_label": "Min Weeks", "min_opts": []},
    "rush_yards_per_game": {"sql": "AVG(rush_yards)",                                                      "min_col": "SUM(carries)",    "min_label": "Min Carries","min_opts": [5, 10, 20, 40]},
    "scrimmage_yards_per_game": {"sql": "AVG(rush_yards + rec_yards)",                                     "min_col": None,              "min_label": "Min Weeks", "min_opts": []},
    "touches_per_game":    {"sql": "AVG(touches)",                                                                                                           "min_col": None,              "min_label": "Min Weeks",   "min_opts": []},
    "fpts_per_carry":      {"sql": "(SUM(rush_yards) * 0.1 + SUM(rush_tds) * 6)::float / NULLIF(SUM(carries), 0)",                                          "min_col": "SUM(carries)",    "min_label": "Min Carries", "min_opts": [5, 10, 20, 40]},
    "fpts_per_target":     {"sql": "(SUM(receptions) + SUM(rec_yards) * 0.1 + SUM(rec_tds) * 6)::float / NULLIF(SUM(targets), 0)",                          "min_col": "SUM(targets)",    "min_label": "Min Targets", "min_opts": [5, 10, 20, 40]},
    "ppr_pts":          {"sql": "SUM(ppr_pts)",  "min_col": None, "min_label": "Min Weeks", "min_opts": []},
    "ppr_pts_per_game": {"sql": "AVG(ppr_pts)",  "min_col": None, "min_label": "Min Weeks", "min_opts": []},
    # Per-snap and per-opportunity rates over a week range (weekly table has
    # absolute snaps; snap_pct is 0-100 and would need rescaling).
    # The volume gate for per-snap rates must be snaps: the leaderboard
    # handler derives its default min_vol from the season spec, whose
    # min_vol column is total_snaps. Gating on SUM(targets)/SUM(touches)
    # instead demands a season's worth of targets/touches inside the range
    # and empties the board at default settings.
    "targets_per_snap": {"sql": "SUM(targets)::float / NULLIF(SUM(snaps), 0)",  "min_col": "SUM(snaps)", "min_label": "Min Snaps", "min_opts": [50, 100, 200, 400]},
    "touches_per_snap": {"sql": "SUM(touches)::float / NULLIF(SUM(snaps), 0)",  "min_col": "SUM(snaps)", "min_label": "Min Snaps", "min_opts": [50, 100, 200, 400]},
    "td_rate_per_opp":  {"sql": "(SUM(rec_tds) + SUM(rush_tds))::float / NULLIF(SUM(touches), 0)", "min_col": "SUM(touches)", "min_label": "Min Touches", "min_opts": [5, 10, 20, 40]},
    # Points/yards per snap use the same snaps gate as the pair above (their
    # season specs are _V_SNAPS too). Weekly scrimmage yards are the raw
    # rush_yards + rec_yards columns, as in scrimmage_yards_per_game.
    "pts_per_snap":     {"sql": "SUM(ppr_pts)::float / NULLIF(SUM(snaps), 0)",  "min_col": "SUM(snaps)", "min_label": "Min Snaps", "min_opts": [50, 100, 200, 400]},
    "yards_per_snap":   {"sql": "(SUM(rush_yards) + SUM(rec_yards))::float / NULLIF(SUM(snaps), 0)",  "min_col": "SUM(snaps)", "min_label": "Min Snaps", "min_opts": [50, 100, 200, 400]},
    # Combined first-down rate: weekly first_downs counts (nflverse) over
    # targets + carries, gated like td_rate_per_opp.
    "first_down_rate":  {"sql": "SUM(first_downs)::float / NULLIF(SUM(targets) + SUM(carries), 0)", "min_col": "SUM(touches)", "min_label": "Min Touches", "min_opts": [5, 10, 20, 40]},
    # Boom/bust thresholds mirror utils.consistency._POS_THRESHOLDS exactly
    # (QB 25/15, RB-WR 20/8, TE 15/5). position is in the GROUP BY so the CASE
    # can branch per position even when no position filter is applied.
    "boom_rate":        {"sql": "AVG(CASE WHEN position = 'QB' AND ppr_pts >= 25 THEN 1.0 WHEN position IN ('RB', 'WR') AND ppr_pts >= 20 THEN 1.0 WHEN position = 'TE' AND ppr_pts >= 15 THEN 1.0 ELSE 0.0 END)", "min_col": None, "min_label": "Min Weeks", "min_opts": []},
    "bust_rate":        {"sql": "AVG(CASE WHEN position = 'QB' AND ppr_pts < 15 THEN 1.0 WHEN position IN ('RB', 'WR') AND ppr_pts < 8 THEN 1.0 WHEN position = 'TE' AND ppr_pts < 5 THEN 1.0 ELSE 0.0 END)", "min_col": None, "min_label": "Min Weeks", "min_opts": []},
    # Population CV (STDDEV_POP), matching the season finalize and
    # utils.consistency.consistency_profile.
    "fp_cv":            {"sql": "STDDEV_POP(ppr_pts) / NULLIF(AVG(ppr_pts), 0)", "min_col": None, "min_label": "Min Weeks", "min_opts": []},
}


def _last_n_games_clause(
    table: str,
    season: Optional[int],
    last_n_games: Optional[int],
    prefix: str = "",
) -> tuple:
    """(sql_fragment, params) restricting rows to each player's N most
    recent game weeks in ``table`` for the season.

    A game week is a week in which the player has a data row in the table,
    so byes and missed games never shrink the sample: the window reaches
    back as far as needed within the season, and a player with fewer games
    than N simply contributes what he has. ``table``/``prefix`` are internal
    constants (never user input). Returns ("", []) when last-N mode is off
    or no single season is in scope (the mode is season-specific by
    definition, mirroring calendar week ranges).
    """
    try:
        n = int(last_n_games) if last_n_games is not None else 0
    except (TypeError, ValueError):
        n = 0
    if n <= 0 or not season:
        return "", []
    sql = (
        f"({prefix}player_id, {prefix}week) IN ("
        "SELECT player_id, week FROM ("
        "SELECT player_id, week, ROW_NUMBER() OVER "
        "(PARTITION BY player_id ORDER BY week DESC) AS _rn "
        f"FROM {table} WHERE season = %s"
        ") _lastn WHERE _lastn._rn <= %s)"
    )
    return sql, [int(season), n]


def get_weekly_range_leaderboard(
    metric: str,
    position: Optional[str] = None,
    season: Optional[int] = None,
    week_start: Optional[int] = None,
    week_end: Optional[int] = None,
    min_vol: Optional[int] = None,
    limit: int = 500,
    last_n_games: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Players ranked by a weekly-aggregate metric over a week range.

    Queries player_weekly_metrics. Returns [{player_id, name, team, position, value, games, vol}].
    games/vol = weeks played in the range. min_vol filters on min_col (e.g. SUM(targets) >= min_vol).

    ``last_n_games`` replaces the calendar bounds: each player is
    aggregated over his own N most recent game weeks (see
    _last_n_games_clause); games/weeks then count the games included (<= N).
    """
    wspec = _WEEKLY_METRICS.get(metric)
    if not wspec or metric not in LEADERBOARD_METRICS:
        return []

    agg_sql  = wspec["sql"]
    min_col  = wspec.get("min_col")   # SQL aggregate expr, or None

    pos = (position or "").upper().strip() or None
    where_parts: list = []
    params: list = []

    if season:
        where_parts.append("season = %s")
        params.append(season)
    _lastn_sql, _lastn_params = _last_n_games_clause(
        "player_weekly_metrics", season, last_n_games)
    if _lastn_sql:
        where_parts.append(_lastn_sql)
        params.extend(_lastn_params)
    elif week_start:
        where_parts.append("week >= %s")
        params.append(week_start)
    if not _lastn_sql and week_end:
        where_parts.append("week <= %s")
        params.append(week_end)
    if pos:
        where_parts.append("position = %s")
        params.append(pos)

    where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    # Always select the vol column when available so it can be displayed alongside
    # the weeks count; apply the min-vol filter separately.
    has_min = bool(min_col)
    use_vol_filter = has_min and bool(min_vol and int(min_vol) > 0)
    # Context volume sums for the always-visible columns (receiving/rushing only;
    # the weekly table has no passing attempts/completions).
    _ctx_inner = ("SUM(receptions) AS ctx_receptions, SUM(targets) AS ctx_targets, "
                  "SUM(carries) AS ctx_carries, SUM(snaps) AS ctx_snaps, "
                  "SUM(touches) AS ctx_touches")
    inner_select = (
        f"player_id, position, COUNT(*) AS weeks_played, {agg_sql} AS value, {_ctx_inner}, {min_col} AS _wvol"
        if has_min else
        f"player_id, position, COUNT(*) AS weeks_played, {agg_sql} AS value, {_ctx_inner}"
    )
    outer_where = "t.value IS NOT NULL"
    if use_vol_filter:
        outer_where += " AND t._wvol >= %s"
        params.append(int(min_vol))
    params.append(limit)

    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT t.player_id, t.position, t.weeks_played, t.value,
                   t.ctx_receptions, t.ctx_targets, t.ctx_carries,
                   t.ctx_snaps, t.ctx_touches{', t._wvol' if has_min else ''}
            FROM (
                SELECT {inner_select}
                FROM player_weekly_metrics
                {where_clause}
                GROUP BY player_id, position
            ) t
            WHERE {outer_where}
            ORDER BY t.value DESC NULLS LAST
            LIMIT %s
            """,
            tuple(params),
        ).fetchall()

    try:
        from utils.utils import load_players_index
        idx = load_players_index() or {}
    except Exception:
        idx = {}

    out: List[Dict[str, Any]] = []
    for r in rows:
        pid = str(r["player_id"])
        meta = idx.get(pid) or {}
        rd = dict(r)
        weeks = int(rd["weeks_played"]) if rd.get("weeks_played") is not None else None
        vol_val = int(rd["_wvol"]) if has_min and rd.get("_wvol") is not None else None
        def _ci(k):
            v = rd.get(k)
            try:
                return int(v) if v is not None else None
            except (TypeError, ValueError):
                return None
        name = _resolved_leaderboard_name(meta)
        if name is None:
            continue
        out.append({
            "player_id": pid,
            "name": name,
            "team": meta.get("team") or "",
            "position": rd["position"],
            "value": float(rd["value"]) if rd.get("value") is not None else None,
            "games": weeks,
            "vol": vol_val if vol_val is not None else weeks,
            "weeks": weeks,
            # Context volume (receiving/rushing; passing has no weekly data).
            "rec": _ci("ctx_receptions"),
            "tgt": _ci("ctx_targets"),
            "car": _ci("ctx_carries"),
            "snp": _ci("ctx_snaps"),
            "tch": _ci("ctx_touches"),
        })
    return out


# ── Weekly advanced metrics (NGS / FTN / pbp EPA, per game week) ──────────────
# These let the new free metrics be filtered by week the same way yards/touch is,
# by storing each metric's per-week value plus the volume weights needed to
# re-aggregate the rate metrics over any week range.

# Metric value columns stored per (player, season, week). Names match the season
# table so the same UI rendering / LEADERBOARD_METRICS specs apply unchanged.
WEEKLY_ADV_METRIC_COLS: List[str] = [
    "passing_epa", "epa_per_play", "cpoe", "success_rate", "sack_rate",
    "scramble_rate", "nfl_passer_rating", "adjusted_completion_rate",
    "catchable_pass_pct",
    "rushing_epa", "breakaway_percentage", "explosive_runs_10_plus",
    "ngs_rush_yards_over_expected", "ngs_rush_yards_over_expected_per_att",
    "ngs_rush_efficiency",
    "ybc_per_carry", "yac_per_carry",
    "receiving_epa", "yards_after_catch", "yards_after_catch_per_reception",
    "ngs_avg_separation", "ngs_avg_cushion", "ngs_avg_intended_air_yards",
    "avg_depth_of_target", "ngs_avg_yac", "ngs_avg_expected_yac",
    "ngs_avg_yac_above_expectation", "ngs_catch_pct", "drop_rate",
    "uncatchable_tgt_rate",
    "catchable_tgt_pct",
    "contested_catch_rate",
    "ngs_avg_time_to_throw", "ngs_aggressiveness", "ngs_avg_completed_air_yards",
    "ngs_avg_air_yards_differential", "ngs_avg_air_yards_to_sticks", "ngs_cpoe",
    "ngs_max_completed_air_distance", "ngs_avg_time_to_los",
    "ngs_percent_attempts_gte_eight_defenders",
    "play_action_rate", "play_action_epa", "out_of_pocket_rate",
    "blitz_rate_faced", "epa_vs_blitz", "epa_vs_stacked_box",
    "rushing_success_rate", "receiving_success_rate",
    "rushing_epa_per_att", "receiving_epa_per_target",
    "qb_hit_rate", "explosive_pass_rate", "pacr", "racr",
    "rec_first_down_rate", "rush_first_down_rate", "first_downs",
    "qb_rating_when_targeted", "pressure_rate_faced",
    "goal_line_opp_share", "end_zone_target_rate", "deep_target_rate",
    "stuffed_rate", "third_down_conv_rate",
    "turnover_worthy_rate", "contested_target_rate", "screen_target_rate",
    "first_read_tgt_pct", "designed_tgt_pct",
    "first_read_pct", "first_read_share",
    "rec_broken_tackles_per_reception",
    "explosive_rec_rate",
    # Expected Fantasy Points (xFP): that week's expected total + over-expected
    # total, per reception format. Totals (like passing_epa) so a week range
    # sums them. See data_building/external_data/expected_points.py.
    "expected_ppr", "expected_half_ppr", "expected_standard",
    "ppr_over_expected", "half_ppr_over_expected", "standard_over_expected",
    "expected_tds", "td_over_expected",
    # Broken tackles (PFR charting, rushing + receiving combined) and weekly
    # WOPR (1.5 * target share + 0.7 * air-yards share, Hermsmeyer weighting,
    # same formula as the season snapshot). Feed the player game logs.
    "broken_tackles", "wopr",
    # YPTPA: that week's receiving yards / his team's pass attempts that
    # week, from the Sleeper weekly series via upsert_yptpa_weekly_metrics
    # (NOT nflverse). Weighted by w_team_pass_att so a week range is the
    # exact ratio of sums.
    "yards_per_team_pass_att",
    # Weighted Target Share: that week's targets as a percent of that
    # week's league-average team pass attempts, from the Sleeper weekly
    # series via upsert_weighted_target_share_weekly_metrics (NOT
    # nflverse). Weighted by w_league_pass_att so a week range is the
    # exact ratio of sums.
    "weighted_target_share",
]
# Volume weight columns used to weight rate metrics across a week range.
WEEKLY_ADV_WEIGHT_COLS: List[str] = [
    "w_dropbacks", "w_pass_att", "w_carries", "w_targets", "w_receptions",
    "w_pass_air_yards", "w_rec_air_yards", "w_pressure_opps",
    "w_third_down_dropbacks", "w_team_gl_opps", "w_team_pass_att",
    "w_league_pass_att",
]

_weekly_adv_ready = False


def init_weekly_advanced_metrics_db() -> None:
    """Create player_weekly_advanced_metrics (idempotent)."""
    global _weekly_adv_ready
    if _weekly_adv_ready:
        return
    cols_ddl = ",\n                ".join(
        f"{c} NUMERIC" for c in WEEKLY_ADV_METRIC_COLS + WEEKLY_ADV_WEIGHT_COLS
    )
    with get_conn() as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS player_weekly_advanced_metrics (
                player_id TEXT    NOT NULL,
                season    INTEGER NOT NULL,
                week      INTEGER NOT NULL,
                position  TEXT,
                {cols_ddl},
                PRIMARY KEY (player_id, season, week)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_pwam_season_week "
            "ON player_weekly_advanced_metrics (season, week)"
        )
        # Existing tables created before these columns existed need ALTERs.
        for c in WEEKLY_ADV_METRIC_COLS + WEEKLY_ADV_WEIGHT_COLS:
            conn.execute(
                f"ALTER TABLE player_weekly_advanced_metrics "
                f"ADD COLUMN IF NOT EXISTS {c} NUMERIC"
            )
    _weekly_adv_ready = True



def get_player_weekly_adv_series(player_id: str, season: int) -> List[Dict[str, Any]]:
    """Per-week advanced-metric rows (values + volume weights) for one player.

    Used by the Compare tool to aggregate the new metrics over a week range the
    same way it aggregates usage stats. Includes the weight columns so the client
    can volume-weight rate metrics.
    """
    init_weekly_advanced_metrics_db()
    col_list = ", ".join(WEEKLY_ADV_METRIC_COLS + WEEKLY_ADV_WEIGHT_COLS)
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT week, {col_list} FROM player_weekly_advanced_metrics "
            "WHERE player_id = %s AND season = %s ORDER BY week",
            (str(player_id), int(season)),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        out.append({k: (float(v) if v is not None else None) for k, v in d.items()})
    return out


def _normalize_week_set(weeks) -> Optional[List[int]]:
    """Sorted unique valid week numbers from a week-set argument, or None.

    A week set (player-modal chip selector) aggregates over exactly those
    weeks; None keeps the contiguous week_start/week_end behaviour.
    """
    if weeks is None:
        return None
    out = set()
    for w in weeks:
        try:
            w = int(w)
        except (TypeError, ValueError):
            continue
        if 1 <= w <= 18:
            out.add(w)
    return sorted(out) or None


def parse_weeks_arg(raw) -> Optional[List[int]]:
    """Parse a ``weeks=5,9,10,11,12`` query value into a normalized week
    set (sorted, deduped, 1-18). Returns None when absent or unusable."""
    if raw is None:
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip() != ""]
    if not parts or any(not p.lstrip("-").isdigit() for p in parts):
        return None
    return _normalize_week_set([int(p) for p in parts])


def _week_filter_sql(column: str, weeks: Optional[List[int]], lo: int, hi: int):
    """(sql, params) restricting ``column`` to a week set or a range."""
    if weeks:
        return f"{column} = ANY(%s)", [list(weeks)]
    return f"{column} BETWEEN %s AND %s", [int(lo), int(hi)]


def _get_player_weekly_usage_range(
    player_id: str, season: int, week_start: int, week_end: int,
    weeks: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Aggregate one player's usage-derived metrics over a week range.

    Pulls from player_weekly_metrics (snap/targets/receptions/yards/etc.) and
    derives the same usage metrics shown in the season view (snap_share,
    target_share, yards_per_target, catch_rate, volume totals + per-game), so
    the week-filtered modal shows usage alongside the nflverse advanced metrics.
    Returns {} when the player has no usage rows in the range.
    """
    lo, hi = (week_start, week_end) if week_start <= week_end else (week_end, week_start)
    weeks = _normalize_week_set(weeks)
    _wk_sql, _wk_params = _week_filter_sql("week", weeks, lo, hi)
    try:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT position, snap_pct, targets, receptions, rec_yards, "
                "carries, rush_yards, touches, target_share, ppr_pts, "
                "rec_tds, rush_tds, rz_targets, rz_carries "
                "FROM player_weekly_metrics "
                f"WHERE player_id = %s AND season = %s AND {_wk_sql}",
                (str(player_id), int(season), *_wk_params),
            ).fetchall()
    except Exception:
        return {}
    if not rows:
        return {}
    rows = [dict(r) for r in rows]
    n = len(rows)

    def _sum(key):
        return float(sum(float(r[key]) for r in rows if r.get(key) is not None))

    def _avg(key):
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    targets = _sum("targets")
    receptions = _sum("receptions")
    rec_yards = _sum("rec_yards")
    carries = _sum("carries")
    rush_yards = _sum("rush_yards")
    touches = _sum("touches")
    rec_tds = _sum("rec_tds")
    rush_tds = _sum("rush_tds")
    rz_targets = _sum("rz_targets")
    rz_carries = _sum("rz_carries")

    out: Dict[str, Any] = {}

    # Rates (match season-view column names).
    snap = _avg("snap_pct")
    if snap is not None:
        out["snap_share"] = snap / 100.0  # season view expects 0-1 fraction
    tshare = _avg("target_share")
    if tshare is not None:
        out["target_share"] = tshare      # already 0-100 like season view
    if targets > 0:
        out["yards_per_target"] = rec_yards / targets
        out["catch_rate"] = receptions / targets
    if receptions > 0:
        out["yards_per_reception"] = rec_yards / receptions
    if carries > 0:
        out["yards_per_carry"] = rush_yards / carries
    if touches > 0:
        out["yards_per_touch"] = (rec_yards + rush_yards) / touches
    if targets > 0:
        out["fpts_per_target"] = (
            receptions + rec_yards * 0.1 + rec_tds * 6.0
        ) / targets
    if carries > 0:
        out["fpts_per_carry"] = (rush_yards * 0.1 + rush_tds * 6.0) / carries

    # Weekly rows establish observed zeroes, so expose 0.0 rather than N/A.
    out["rz_targets_pg"] = rz_targets / n
    out["rz_carries_pg"] = rz_carries / n
    out["red_zone_usage"] = (rz_targets + rz_carries) / n

    # Volume totals + per-game.
    if targets:
        out["total_targets"] = int(targets)
        out["targets_per_game"] = targets / n
    if receptions:
        out["total_receptions"] = int(receptions)
        out["receptions_per_game"] = receptions / n
    if rec_yards:
        out["total_rec_yards"] = int(rec_yards)
        out["rec_yards_per_game"] = rec_yards / n
    if carries:
        out["total_carries"] = int(carries)
        out["carries_per_game"] = carries / n
    if rush_yards:
        out["total_rush_yards"] = int(rush_yards)
        out["rush_yards_per_game"] = rush_yards / n
    if rush_yards or rec_yards:
        out["scrimmage_yards"] = int(rush_yards + rec_yards)
        out["scrimmage_yards_per_game"] = (rush_yards + rec_yards) / n
    if touches:
        out["total_touches"] = int(touches)
        out["touches_per_game"] = touches / n

    ppr = _sum("ppr_pts")
    if ppr:
        out["ppr_pts"] = ppr
        out["ppr_pts_per_game"] = ppr / n

    pos = next((r.get("position") for r in rows if r.get("position")), None)
    if pos:
        out["position"] = pos
    return out


def get_player_weekly_adv_range(
    player_id: str, season: int, week_start: int, week_end: int,
    weeks: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Aggregate one player's advanced metrics over an inclusive week range.

    Totals sum across the range; rates are volume-weighted (same formulas as the
    week-range leaderboard), so a single-week range (start == end) returns that
    week's values exactly. Merges in usage-derived metrics from
    player_weekly_metrics so the week view shows the same breadth of metrics as
    the season view. Returns {} when the player has no rows in the range.

    ``weeks`` (a non-contiguous week set from the player-modal chip
    selector) wins over the range bounds: the identical aggregation runs
    over exactly those weeks instead of every week in [week_start,
    week_end].
    """
    init_weekly_advanced_metrics_db()
    lo, hi = (week_start, week_end) if week_start <= week_end else (week_end, week_start)
    weeks = _normalize_week_set(weeks)
    if weeks:
        lo, hi = weeks[0], weeks[-1]
    _wk_sql, _wk_params = _week_filter_sql("week", weeks, lo, hi)
    col_list = ", ".join(WEEKLY_ADV_METRIC_COLS + WEEKLY_ADV_WEIGHT_COLS)
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT position, week, {col_list} FROM player_weekly_advanced_metrics "
            f"WHERE player_id = %s AND season = %s AND {_wk_sql} ORDER BY week",
            (str(player_id), int(season), *_wk_params),
        ).fetchall()
    out: Dict[str, Any] = {}
    if rows:
        rows = [dict(r) for r in rows]
        for m in WEEKLY_ADV_METRIC_COLS:
            if m in _ADV_WEEKLY_TOTAL_METRICS:
                vals = [float(r[m]) for r in rows if r.get(m) is not None]
                if vals:
                    out[m] = float(sum(vals))
            else:
                w = _ADV_WEEKLY_WEIGHTED_METRICS.get(m)
                if not w:
                    continue
                num = den = 0.0
                for r in rows:
                    v, wt = r.get(m), r.get(w)
                    if v is not None and wt is not None and float(wt) > 0:
                        num += float(v) * float(wt)
                        den += float(wt)
                if den > 0:
                    out[m] = num / den
        out["position"] = rows[-1].get("position")

    # Merge in usage-derived metrics (snap/target share, volume, efficiency).
    usage = _get_player_weekly_usage_range(player_id, season, lo, hi, weeks=weeks)
    for k, v in usage.items():
        out.setdefault(k, v)
    # Created Sep is retired as a display metric; Avg Sep Score replaces
    # it, computed over the range's qualified same-position pool.
    out.pop("ngs_created_separation", None)
    try:
        _sep_score = _avg_sep_scores_for_range(
            int(season), int(lo), int(hi), weeks=weeks).get(str(player_id))
    except Exception:
        _sep_score = None
    if _sep_score is not None:
        out["ngs_avg_sep_score"] = _sep_score
    return out


def get_available_metric_weeks(player_id: str, season: int) -> List[int]:
    """Weeks (ascending) with any weekly metric data (advanced or usage)."""
    init_weekly_advanced_metrics_db()
    weeks: set = set()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT DISTINCT week FROM player_weekly_advanced_metrics "
            "WHERE player_id = %s AND season = %s",
            (str(player_id), int(season)),
        ).fetchall()
        weeks.update(int(r["week"]) for r in rows)
        try:
            rows2 = conn.execute(
                "SELECT DISTINCT week FROM player_weekly_metrics "
                "WHERE player_id = %s AND season = %s",
                (str(player_id), int(season)),
            ).fetchall()
            weeks.update(int(r["week"]) for r in rows2)
        except Exception:
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
    return sorted(weeks)


# Per-metric aggregation spec for week-range leaderboards over the weekly table.
# Totals sum across the range; rates are volume-weighted averages so a range
# value matches summing the underlying plays (same intent as yards/touch).
_ADV_WEEKLY_TOTAL_METRICS = {
    "passing_epa", "rushing_epa", "receiving_epa", "yards_after_catch",
    "ngs_rush_yards_over_expected",
    # Expected Fantasy Points: per-week totals that sum over a range (and to the
    # season snapshot). Season mode with no week bounds sums the whole season.
    "expected_ppr", "expected_half_ppr", "expected_standard",
    "ppr_over_expected", "half_ppr_over_expected", "standard_over_expected",
    "expected_tds", "td_over_expected",
    "first_downs",
}
_ADV_WEEKLY_WEIGHTED_METRICS = {
    "epa_per_play": "w_dropbacks", "cpoe": "w_dropbacks", "success_rate": "w_dropbacks",
    "turnover_worthy_rate": "w_dropbacks",
    "sack_rate": "w_dropbacks", "scramble_rate": "w_dropbacks", "nfl_passer_rating": "w_dropbacks",
    "adjusted_completion_rate": "w_pass_att",
    "first_read_pct": "w_pass_att",
    "catchable_pass_pct": "w_pass_att",
    "pressure_rate_faced": "w_pressure_opps",
    "third_down_conv_rate": "w_third_down_dropbacks",
    "qb_hit_rate": "w_dropbacks", "explosive_pass_rate": "w_pass_att",
    "play_action_rate": "w_dropbacks", "play_action_epa": "w_dropbacks",
    "out_of_pocket_rate": "w_dropbacks",
    "blitz_rate_faced": "w_dropbacks",
    "epa_vs_blitz": "w_dropbacks",
    "ngs_avg_time_to_throw": "w_pass_att", "ngs_aggressiveness": "w_pass_att",
    "ngs_avg_completed_air_yards": "w_pass_att",
    "ngs_avg_air_yards_to_sticks": "w_pass_att",
    "ngs_rush_yards_over_expected_per_att": "w_carries", "ngs_rush_efficiency": "w_carries",
    "ngs_avg_time_to_los": "w_carries",
    "breakaway_percentage": "w_carries",
    "rushing_success_rate": "w_carries", "rushing_epa_per_att": "w_carries",
    "stuffed_rate": "w_carries",
    "ybc_per_carry": "w_carries", "yac_per_carry": "w_carries",
    "ngs_percent_attempts_gte_eight_defenders": "w_carries",
    "epa_vs_stacked_box": "w_carries",
    "ngs_avg_separation": "w_targets", "ngs_avg_cushion": "w_targets",
    "ngs_avg_intended_air_yards": "w_targets", "avg_depth_of_target": "w_targets",
    "ngs_catch_pct": "w_targets", "drop_rate": "w_targets", "contested_catch_rate": "w_targets",
    "uncatchable_tgt_rate": "w_targets",
    "qb_rating_when_targeted": "w_targets",
    "end_zone_target_rate": "w_targets", "deep_target_rate": "w_targets",
    "contested_target_rate": "w_targets", "screen_target_rate": "w_targets",
    "first_read_tgt_pct": "w_targets", "designed_tgt_pct": "w_targets",
    "first_read_share": "w_targets",
    "goal_line_opp_share": "w_team_gl_opps",
    "rec_first_down_rate": "w_targets",
    "rush_first_down_rate": "w_carries",
    # Avg Sep Score has no stored weekly column: the entry registers its
    # w_targets aggregation basis (week-range support + Min Targets spec).
    # get_adv_weekly_range_leaderboard intercepts the key and computes the
    # range percentile before any SQL aggregation could reference it.
    "ngs_avg_sep_score": "w_targets",
    "receiving_success_rate": "w_targets", "receiving_epa_per_target": "w_targets",
    "explosive_rec_rate": "w_targets",
    "yards_after_catch_per_reception": "w_receptions", "ngs_avg_yac": "w_receptions",
    "rec_broken_tackles_per_reception": "w_receptions",
    "ngs_avg_expected_yac": "w_receptions", "ngs_avg_yac_above_expectation": "w_receptions",
    "yards_per_team_pass_att": "w_team_pass_att",
    "weighted_target_share": "w_league_pass_att",
}

# Per-game Expected-vs-Actual views are derived from the same weekly PBP rows.
# Each entry is (season/range TOTAL numerator SQL, coverage predicate). The
# per-game denominator is applied by get_adv_weekly_range_leaderboard as
# GAMES PLAYED in the range (rows in player_weekly_metrics — the same basis
# PPG uses everywhere else), NOT the count of weekly-advanced rows: an xFP
# row exists only for weeks with a PBP opportunity, so dividing by that
# count (the old behaviour) inflated xFP/G for any player with a
# zero-opportunity game (60 xFP over 6 played games, one of them 0-target,
# read 12.0/G on the board vs 10.0/G in the modal, which divides the same
# total by games). The xFP-row count is still returned, explicitly named
# xfp_covered_weeks, for coverage display only.
_ADV_WEEKLY_DERIVED_METRICS = {
    "expected_ppr_per_game": (
        "(SUM(expected_ppr) FILTER (WHERE expected_ppr IS NOT NULL AND ppr_over_expected IS NOT NULL))::float",
        "expected_ppr IS NOT NULL AND ppr_over_expected IS NOT NULL",
    ),
    "ppr_over_expected_per_game": (
        "(SUM(ppr_over_expected) FILTER (WHERE expected_ppr IS NOT NULL AND ppr_over_expected IS NOT NULL))::float",
        "expected_ppr IS NOT NULL AND ppr_over_expected IS NOT NULL",
    ),
    "expected_half_ppr_per_game": (
        "(SUM(expected_half_ppr) FILTER (WHERE expected_half_ppr IS NOT NULL AND half_ppr_over_expected IS NOT NULL))::float",
        "expected_half_ppr IS NOT NULL AND half_ppr_over_expected IS NOT NULL",
    ),
    "half_ppr_over_expected_per_game": (
        "(SUM(half_ppr_over_expected) FILTER (WHERE expected_half_ppr IS NOT NULL AND half_ppr_over_expected IS NOT NULL))::float",
        "expected_half_ppr IS NOT NULL AND half_ppr_over_expected IS NOT NULL",
    ),
    "expected_standard_per_game": (
        "(SUM(expected_standard) FILTER (WHERE expected_standard IS NOT NULL AND standard_over_expected IS NOT NULL))::float",
        "expected_standard IS NOT NULL AND standard_over_expected IS NOT NULL",
    ),
    "standard_over_expected_per_game": (
        "(SUM(standard_over_expected) FILTER (WHERE expected_standard IS NOT NULL AND standard_over_expected IS NOT NULL))::float",
        "expected_standard IS NOT NULL AND standard_over_expected IS NOT NULL",
    ),
    "xtd_per_game": (
        "(SUM(expected_tds) FILTER (WHERE expected_tds IS NOT NULL))::float",
        "expected_tds IS NOT NULL",
    ),
    "first_downs_per_game": (
        "(SUM(first_downs) FILTER (WHERE first_downs IS NOT NULL))::float",
        "first_downs IS NOT NULL",
    ),
}


def _per_game_value(total: Optional[float], games_played: Optional[float]) -> Optional[float]:
    """Per-game rate on the games-played basis: total ÷ games played.

    This is the single denominator rule for xFP/FPOE per-game values on
    every surface (leaderboard, snapshot computed_sql, assistant/modal):
    games played, never xFP covered weeks. Returns None when the total or
    a positive games count is unavailable.
    """
    if total is None or not games_played:
        return None
    return float(total) / float(games_played)


# All metrics that support week-range filtering via the weekly advanced table.
ADV_WEEKLY_METRIC_KEYS = frozenset(_ADV_WEEKLY_TOTAL_METRICS) | frozenset(
    _ADV_WEEKLY_WEIGHTED_METRICS.keys()) | frozenset(_ADV_WEEKLY_DERIVED_METRICS)

# Volume-filter spec shown when week-range mode is active for an adv-weekly metric.
# Keyed by the weight column the metric aggregates on.
_ADV_WEEKLY_VOL_BY_WEIGHT = {
    "w_dropbacks":  {"label": "Min Dropbacks", "opts": [20, 50, 100, 200]},
    "w_pass_att":   {"label": "Min Pass Att",  "opts": [20, 50, 100, 200]},
    "w_carries":    {"label": "Min Carries",   "opts": [5, 10, 20, 40]},
    "w_targets":    {"label": "Min Targets",   "opts": [5, 10, 20, 40]},
    "w_receptions": {"label": "Min Recs",      "opts": [3, 5, 10, 20]},
    "w_pass_air_yards": {"label": "Min Air Yards", "opts": [100, 250, 500, 1000]},
    "w_rec_air_yards":  {"label": "Min Air Yards", "opts": [50, 100, 200, 400]},
    "w_pressure_opps":  {"label": "Min Pressure Opps", "opts": [20, 50, 100, 200]},
    "w_third_down_dropbacks": {"label": "Min 3rd-Down Dropbacks", "opts": [10, 20, 40, 60]},
    "w_team_gl_opps":   {"label": "Min Team GL Opps", "opts": [5, 10, 20, 40]},
    "w_team_pass_att":  {"label": "Min Team Att", "opts": [50, 100, 200, 400]},
    "w_league_pass_att": {"label": "Min League Att", "opts": [100, 200, 400, 600]},
}


def adv_weekly_vol_spec(metric: str) -> Optional[Dict[str, Any]]:
    """Min-volume filter spec for a week-range adv metric, or None for totals."""
    w = _ADV_WEEKLY_WEIGHTED_METRICS.get(metric)
    return _ADV_WEEKLY_VOL_BY_WEIGHT.get(w) if w else None


def _adv_weekly_agg_sql(metric: str):
    """Return (value_sql, min_col_sql) for aggregating a weekly metric, or None."""
    if metric in _ADV_WEEKLY_TOTAL_METRICS:
        return f"SUM({metric})", None
    if metric in _ADV_WEEKLY_DERIVED_METRICS:
        return _ADV_WEEKLY_DERIVED_METRICS[metric][0], None
    w = _ADV_WEEKLY_WEIGHTED_METRICS.get(metric)
    if not w:
        return None
    value_sql = (
        f"SUM({metric} * {w})::float / "
        f"NULLIF(SUM(CASE WHEN {metric} IS NOT NULL THEN {w} END), 0)"
    )
    return value_sql, f"SUM({w})"


def adv_weekly_metric_supported(metric: str) -> bool:
    return (metric in _ADV_WEEKLY_TOTAL_METRICS or metric in _ADV_WEEKLY_WEIGHTED_METRICS
            or metric in _ADV_WEEKLY_DERIVED_METRICS)


def _get_derived_per_game_leaderboard(
    metric: str,
    position: Optional[str] = None,
    season: Optional[int] = None,
    week_start: Optional[int] = None,
    week_end: Optional[int] = None,
    limit: int = 500,
    last_n_games: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Per-game derived metrics (xFP/G, FPOE/G, xTD/G, first downs/G).

    The numerator is the SUM of the weekly totals over the range; the
    denominator is GAMES PLAYED in the range — rows in
    player_weekly_metrics, the same basis PPG leaderboards use and the
    same basis the season snapshot's computed_sql divides by (m.games).
    The count of weekly-advanced rows with the metric present is returned
    separately as xfp_covered_weeks and is used as the denominator ONLY as
    an explicit fallback for players with no weekly-metrics rows at all
    (their games-played count is unknown, not zero).

    ``last_n_games`` replaces the calendar bounds on BOTH sides with the
    player's N most recent games played (ranked over player_weekly_metrics,
    the denominator's own store): the numerator sums his advanced rows in
    exactly those weeks, so a zero-opportunity game inside the window
    still counts in the denominator, as documented above.
    """
    if metric not in LEADERBOARD_METRICS:
        return []
    # An unscoped call means the latest season (get_metric_leaderboard's
    # contract), never a career sum across every season in the table.
    if season is None and last_n_games is None:
        season = _latest_weekly_advanced_season()
    numerator_sql, coverage_pred = _ADV_WEEKLY_DERIVED_METRICS[metric]
    lower_better = bool(LEADERBOARD_METRICS[metric].get("lower_better"))
    pos = (position or "").upper().strip() or None

    a_parts: list = []
    a_params: list = []
    g_parts: list = []
    g_params: list = []
    if season:
        a_parts.append("a.season = %s"); a_params.append(int(season))
        g_parts.append("season = %s"); g_params.append(int(season))
    _lastn_a, _lastn_a_params = _last_n_games_clause(
        "player_weekly_metrics", season, last_n_games, prefix="a.")
    _lastn_g, _lastn_g_params = _last_n_games_clause(
        "player_weekly_metrics", season, last_n_games)
    if _lastn_a:
        a_parts.append(_lastn_a); a_params.extend(_lastn_a_params)
        g_parts.append(_lastn_g); g_params.extend(_lastn_g_params)
    else:
        if week_start:
            a_parts.append("a.week >= %s"); a_params.append(int(week_start))
            g_parts.append("week >= %s"); g_params.append(int(week_start))
        if week_end:
            a_parts.append("a.week <= %s"); a_params.append(int(week_end))
            g_parts.append("week <= %s"); g_params.append(int(week_end))
    if pos:
        a_parts.append("a.position = %s"); a_params.append(pos)
    a_where = ("WHERE " + " AND ".join(a_parts)) if a_parts else ""
    g_where = ("WHERE " + " AND ".join(g_parts)) if g_parts else ""

    covered = f"COUNT(*) FILTER (WHERE {coverage_pred})"
    denom = f"COALESCE(g.games_played, {covered})"
    coverage_sql = (
        f", SUM(CASE WHEN {coverage_pred} THEN w_dropbacks END) AS ctx_dropbacks"
        f", SUM(CASE WHEN {coverage_pred} THEN w_pass_att END) AS ctx_attempts"
        f", SUM(CASE WHEN {coverage_pred} THEN w_carries END) AS ctx_carries"
        f", SUM(CASE WHEN {coverage_pred} THEN w_targets END) AS ctx_targets"
        f", SUM(CASE WHEN {coverage_pred} THEN w_receptions END) AS ctx_receptions"
    )
    order = "ASC" if lower_better else "DESC"
    params = tuple(g_params + a_params + [int(limit)])

    init_weekly_advanced_metrics_db()
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT t.player_id, t.position, t.games_played, t.xfp_covered_weeks,
                   t.value, t.ctx_dropbacks, t.ctx_attempts, t.ctx_carries,
                   t.ctx_targets, t.ctx_receptions
            FROM (
                SELECT a.player_id, a.position,
                       {covered} AS xfp_covered_weeks,
                       {denom} AS games_played,
                       ({numerator_sql})::float / NULLIF({denom}, 0) AS value
                       {coverage_sql}
                FROM player_weekly_advanced_metrics a
                LEFT JOIN (
                    SELECT player_id, COUNT(*) AS games_played
                    FROM player_weekly_metrics
                    {g_where}
                    GROUP BY player_id
                ) g ON g.player_id = a.player_id
                {a_where}
                GROUP BY a.player_id, a.position, g.games_played
            ) t
            WHERE t.value IS NOT NULL
            ORDER BY t.value {order} NULLS LAST
            LIMIT %s
            """,
            params,
        ).fetchall()

    try:
        from utils.utils import load_players_index
        idx = load_players_index() or {}
    except Exception:
        idx = {}

    out: List[Dict[str, Any]] = []
    for r in rows:
        pid = str(r["player_id"])
        meta = idx.get(pid) or {}
        rd = dict(r)
        games = int(rd["games_played"]) if rd.get("games_played") is not None else None
        covered_weeks = (
            int(rd["xfp_covered_weeks"]) if rd.get("xfp_covered_weeks") is not None else None
        )
        def _ci(k):
            v = rd.get(k)
            try:
                return int(v) if v is not None else None
            except (TypeError, ValueError):
                return None
        name = _resolved_leaderboard_name(meta)
        if name is None:
            continue
        out.append({
            "player_id": pid,
            "name": name,
            "team": meta.get("team") or "",
            "position": rd["position"],
            "value": float(rd["value"]) if rd.get("value") is not None else None,
            # games = games played in range (the per-game denominator used).
            "games": games,
            "vol": games,
            "weeks": games,
            # Weeks with an xFP row (PBP opportunity weeks) — coverage only,
            # never the denominator when games played is known.
            "xfp_covered_weeks": covered_weeks,
            "rec": _ci("ctx_receptions"),
            "tgt": _ci("ctx_targets"),
            "car": _ci("ctx_carries"),
            "att": _ci("ctx_attempts"),
            "db": _ci("ctx_dropbacks"),
        })
    return out


def get_adv_weekly_range_leaderboard(
    metric: str,
    position: Optional[str] = None,
    season: Optional[int] = None,
    week_start: Optional[int] = None,
    week_end: Optional[int] = None,
    min_vol: Optional[int] = None,
    limit: int = 500,
    last_n_games: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Players ranked by a weekly advanced metric over a week range.

    Queries player_weekly_advanced_metrics. Mirrors get_weekly_range_leaderboard
    but for the NGS/FTN/EPA metrics. Returns
    [{player_id, name, team, position, value, games, vol}].

    ``last_n_games`` replaces the calendar bounds with each player's own
    N most recent game weeks, exactly as in get_weekly_range_leaderboard;
    both intercepts (sep score, per-game derived) honor it too.
    """
    if metric == "ngs_avg_sep_score":
        return get_sep_score_range_leaderboard(
            position=position, season=season, week_start=week_start,
            week_end=week_end, min_vol=min_vol, limit=limit,
            last_n_games=last_n_games,
        )
    if metric in _ADV_WEEKLY_DERIVED_METRICS:
        return _get_derived_per_game_leaderboard(
            metric, position=position, season=season, week_start=week_start,
            week_end=week_end, limit=limit, last_n_games=last_n_games,
        )
    agg = _adv_weekly_agg_sql(metric)
    if not agg or metric not in LEADERBOARD_METRICS:
        return []
    # An unscoped call means the latest season, never a career sum
    # across every season in the table (see _get_derived_per_game_leaderboard).
    if season is None and last_n_games is None:
        season = _latest_weekly_advanced_season()
    value_sql, min_col = agg
    lower_better = bool(LEADERBOARD_METRICS[metric].get("lower_better"))

    pos = (position or "").upper().strip() or None
    where_parts: list = []
    params: list = []
    if season:
        where_parts.append("season = %s"); params.append(int(season))
    _lastn_sql, _lastn_params = _last_n_games_clause(
        "player_weekly_advanced_metrics", season, last_n_games)
    if _lastn_sql:
        where_parts.append(_lastn_sql); params.extend(_lastn_params)
    else:
        if week_start:
            where_parts.append("week >= %s"); params.append(int(week_start))
        if week_end:
            where_parts.append("week <= %s"); params.append(int(week_end))
    if pos:
        where_parts.append("position = %s"); params.append(pos)
    where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    has_min = bool(min_col)
    use_vol_filter = has_min and bool(min_vol and int(min_vol) > 0)
    # Coverage counts use only rows where the selected metric exists. This keeps
    # the displayed sample identical to the denominator used by weighted rates.
    coverage_pred = _ADV_WEEKLY_DERIVED_METRICS.get(metric, (None, f"{metric} IS NOT NULL"))[1]
    coverage_sql = (
        f", SUM(CASE WHEN {coverage_pred} THEN w_dropbacks END) AS ctx_dropbacks"
        f", SUM(CASE WHEN {coverage_pred} THEN w_pass_att END) AS ctx_attempts"
        f", SUM(CASE WHEN {coverage_pred} THEN w_carries END) AS ctx_carries"
        f", SUM(CASE WHEN {coverage_pred} THEN w_targets END) AS ctx_targets"
        f", SUM(CASE WHEN {coverage_pred} THEN w_receptions END) AS ctx_receptions"
    )
    inner_select = (
        f"player_id, position, COUNT(*) FILTER (WHERE {coverage_pred}) AS weeks_played, {value_sql} AS value, {min_col} AS _wvol{coverage_sql}"
        if has_min else
        f"player_id, position, COUNT(*) FILTER (WHERE {coverage_pred}) AS weeks_played, {value_sql} AS value{coverage_sql}"
    )
    outer_where = "t.value IS NOT NULL"
    if use_vol_filter:
        outer_where += " AND t._wvol >= %s"
        params.append(int(min_vol))
    order = "ASC" if lower_better else "DESC"
    params.append(int(limit))

    init_weekly_advanced_metrics_db()
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT t.player_id, t.position, t.weeks_played, t.value,
                   t.ctx_dropbacks, t.ctx_attempts, t.ctx_carries, t.ctx_targets,
                   t.ctx_receptions{', t._wvol' if has_min else ''}
            FROM (
                SELECT {inner_select}
                FROM player_weekly_advanced_metrics
                {where_clause}
                GROUP BY player_id, position
            ) t
            WHERE {outer_where}
            ORDER BY t.value {order} NULLS LAST
            LIMIT %s
            """,
            tuple(params),
        ).fetchall()

    try:
        from utils.utils import load_players_index
        idx = load_players_index() or {}
    except Exception:
        idx = {}

    out: List[Dict[str, Any]] = []
    for r in rows:
        pid = str(r["player_id"])
        meta = idx.get(pid) or {}
        rd = dict(r)
        weeks = int(rd["weeks_played"]) if rd.get("weeks_played") is not None else None
        vol_val = int(rd["_wvol"]) if has_min and rd.get("_wvol") is not None else None
        def _ci(k):
            v = rd.get(k)
            try:
                return int(v) if v is not None else None
            except (TypeError, ValueError):
                return None
        name = _resolved_leaderboard_name(meta)
        if name is None:
            continue
        out.append({
            "player_id": pid,
            "name": name,
            "team": meta.get("team") or "",
            "position": rd["position"],
            "value": float(rd["value"]) if rd.get("value") is not None else None,
            "games": weeks,
            "vol": vol_val if vol_val is not None else weeks,
            "weeks": weeks,
            # Provider-covered denominator counts for this exact metric/range.
            "rec": _ci("ctx_receptions"),
            "tgt": _ci("ctx_targets"),
            "car": _ci("ctx_carries"),
            "att": _ci("ctx_attempts"),
            "db": _ci("ctx_dropbacks"),
        })
    return out


def get_all_weekly_metrics_bulk(
    season: Optional[int] = None,
    week_start: Optional[int] = None,
    week_end: Optional[int] = None,
    position: Optional[str] = None,
    limit: int = 5000,
    offset: int = 0,
) -> Dict[str, Any]:
    """All _WEEKLY_METRICS aggregated per player for a week range, in one query.

    ``limit`` is hard-capped at 5000 rows so an unscoped call can never
    serialize the whole multi-season table. ``offset`` pages through results
    in stable ``player_id`` order.

    Returns {
        "byId": { player_id: { metric_key: value | None, ..., "weeks": N,
                               "position": str, "name": str, "team": str } },
        "keys": [ordered list of metric keys],
    }
    """
    try:
        limit = max(1, min(int(limit), 5000))
    except (TypeError, ValueError):
        limit = 5000
    try:
        offset = max(0, int(offset))
    except (TypeError, ValueError):
        offset = 0
    where_parts: list = []
    params: list = []
    if season:
        where_parts.append("season = %s"); params.append(season)
    if week_start:
        where_parts.append("week >= %s"); params.append(week_start)
    if week_end:
        where_parts.append("week <= %s"); params.append(week_end)
    pos = (position or "").upper().strip() or None
    if pos:
        where_parts.append("position = %s"); params.append(pos)
    where_clause = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    valid_keys: list = []
    agg_selects: list = []
    for key, wspec in _WEEKLY_METRICS.items():
        if key not in LEADERBOARD_METRICS:
            continue
        agg_selects.append(f"({wspec['sql']}) AS {key}")
        valid_keys.append(key)

    if not agg_selects:
        return {"byId": {}, "keys": []}

    agg_sql = ", ".join(agg_selects)

    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT player_id, position, COUNT(*) AS weeks_played, {agg_sql}
            FROM player_weekly_metrics
            {where_clause}
            GROUP BY player_id, position
            HAVING COUNT(*) >= 1
            ORDER BY player_id
            LIMIT %s OFFSET %s
            """,
            tuple(params) + (limit, offset),
        ).fetchall()

    try:
        from utils.utils import load_players_index
        idx = load_players_index() or {}
    except Exception:
        idx = {}

    by_id: Dict[str, Any] = {}
    for row in rows:
        pid = str(row["player_id"])
        meta = idx.get(pid) or {}
        d: Dict[str, Any] = {
            "position": row["position"],
            "name": meta.get("name") or "Unknown",
            "team": meta.get("team") or "",
            "weeks": int(row["weeks_played"]) if row["weeks_played"] is not None else 0,
        }
        for key in valid_keys:
            v = row[key]
            d[key] = float(v) if v is not None else None
        by_id[pid] = d

    return {"byId": by_id, "keys": valid_keys}


def _stamp_season(rows: List[Dict[str, Any]], season: Optional[int]) -> List[Dict[str, Any]]:
    """Attach ``season`` to each leaderboard row when the query was for one year."""
    if season is None:
        return rows
    year = int(season)
    for row in rows:
        row.setdefault("season", year)
    return rows


def _resolved_leaderboard_name(meta: dict) -> Optional[str]:
    """The display name for a leaderboard row, or None when unresolved.

    Weekly/advanced rows can exist for player ids the players index does
    not know (provider placeholder or aggregate ids). Those rows used to
    surface with the literal name "Unknown" and, because their totals are
    not one real player's, could top a per-game board with impossible
    values (the /metrics server-rendered snapshot served an "Unknown" at
    211.59 expected FPTS/G on 2026-12-25). Leaderboard reads drop
    unresolved rows instead of naming them.
    """
    name = (meta or {}).get("name")
    if not name or str(name).strip().lower() == "unknown":
        return None
    return name


def _drop_unresolved_rows(rows):
    """Remove leaderboard rows whose player never resolved to a real name."""
    return [r for r in (rows or [])
            if str((r or {}).get("name") or "").strip().lower()
            not in ("", "unknown")]


def _latest_weekly_advanced_season() -> Optional[int]:
    """Newest season present in player_weekly_advanced_metrics.

    The weekly-derived leaderboard paths aggregate every season in the
    table when called without a season, which reads as career totals on
    a board labelled with the current season (Gibbs at 62 games on the
    2026 /metrics snapshot). get_metric_leaderboard's documented
    contract for an unscoped call is the latest snapshot with data, so
    the weekly paths resolve to this season instead of summing careers.
    """
    try:
        init_weekly_advanced_metrics_db()
        with get_conn() as conn:
            row = conn.execute(
                "SELECT MAX(season) AS s FROM player_weekly_advanced_metrics"
            ).fetchone()
        if row is not None and row["s"] is not None:
            return int(row["s"])
    except Exception:
        pass
    return None


# Season totals that should be added across years (not averaged). Integer-flagged
# metrics plus VORP/WAR and a few EPA/points totals that are not marked integer.
_MULTI_SEASON_SUM = frozenset({
    "vorp", "war", "ppr_pts", "rushing_epa", "receiving_epa", "passing_epa",
    "avoided_tackles",
    # xFP totals sum across seasons like the EPA totals.
    "expected_ppr", "expected_half_ppr", "expected_standard",
    "ppr_over_expected", "half_ppr_over_expected", "standard_over_expected",
    "expected_tds", "td_over_expected",
})


def _metric_is_summable(metric: str) -> bool:
    spec = LEADERBOARD_METRICS.get(metric) or {}
    return bool(spec.get("integer")) or metric in _MULTI_SEASON_SUM


def _as_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _combine_season_rows(group: List[Dict[str, Any]], metric: str) -> Dict[str, Any]:
    """Collapse one player's per-year rows into a single combined row.

    Newest row supplies identity (name, team, position). Counts/volume sum.
    Rates are volume-weighted (vol, else games); totals such as TDs and VORP
    add. ``season`` is left unset so the UI treats this as a combined view.
    """
    base = dict(group[0])
    summable = _metric_is_summable(metric)

    weighted_num = 0.0
    weighted_den = 0.0
    value_sum = 0.0
    value_n = 0
    for row in group:
        val = _as_float(row.get("value"))
        if val is None:
            continue
        value_sum += val
        value_n += 1
        weight = _as_float(row.get("vol"))
        if weight is None or weight <= 0:
            weight = _as_float(row.get("games"))
        if weight is None or weight <= 0:
            weight = 1.0
        weighted_num += val * weight
        weighted_den += weight
    if value_n == 0:
        base["value"] = None
    elif summable:
        base["value"] = value_sum
    elif weighted_den > 0:
        base["value"] = weighted_num / weighted_den
    else:
        base["value"] = value_sum / value_n

    for key in ("games", "vol", "weeks", "rec", "tgt", "car", "att", "cmp"):
        total = 0.0
        seen = False
        for row in group:
            num = _as_float(row.get(key))
            if num is None:
                continue
            total += num
            seen = True
        if seen:
            base[key] = int(round(total)) if key != "vol" or float(total).is_integer() else total
            if key in ("games", "weeks", "rec", "tgt", "car", "att", "cmp"):
                base[key] = int(round(total))

    years = []
    for row in group:
        year = row.get("season")
        if year is not None:
            try:
                years.append(int(year))
            except (TypeError, ValueError):
                pass
    base["season"] = None
    base["seasons"] = years
    return base


def _multi_season_sort_key(metric: str):
    """Sort key: missing last, then metric value (lower_better respected)."""
    lower = bool((LEADERBOARD_METRICS.get(metric) or {}).get("lower_better"))

    def _sort_key(row: Dict[str, Any]):
        val = row.get("value")
        missing = val is None
        try:
            num = float(val) if val is not None else 0.0
        except (TypeError, ValueError):
            missing = True
            num = 0.0
        return (missing, num if lower else -num)

    return _sort_key


def _multi_season_leaderboard(
        metric: str,
        position: Optional[str],
        limit: int,
        seasons: List[int],
        min_vol: Optional[int],
        combine: bool = False,
) -> List[Dict[str, Any]]:
    """Rank players across the requested years.

    Default (``combine=False``): one row per player-season. Each year is
    queried with the same min-vol gate as a single-season board, then the
    rows are pooled, sorted, and sliced.

    ``combine=True``: one row per player. Years are loaded without min-vol
    (so a 30-carry year still counts toward a 50-carry combined filter).
    Rates are volume-weighted; counting stats and VORP/WAR are summed.
    Years with no data contribute nothing.
    """
    if not seasons:
        return []
    sort_key = _multi_season_sort_key(metric)
    if not combine:
        rows: List[Dict[str, Any]] = []
        for year in seasons:
            for row in get_metric_leaderboard(
                    metric, position=position, limit=limit,
                    season=int(year), min_vol=min_vol,
            ):
                item = dict(row)
                item["season"] = int(year)
                if item.get("player_id") is None:
                    continue
                rows.append(item)
        rows.sort(key=sort_key)
        return rows[:limit] if limit else rows

    by_pid: Dict[str, List[Dict[str, Any]]] = {}
    for year in seasons:
        for row in get_metric_leaderboard(
                metric, position=position, limit=limit, season=int(year), min_vol=None,
        ):
            item = dict(row)
            item["season"] = int(year)
            pid = str(item.get("player_id") or "")
            if not pid:
                continue
            by_pid.setdefault(pid, []).append(item)

    combined = [_combine_season_rows(group, metric) for group in by_pid.values()]
    if min_vol and min_vol > 0:
        kept = []
        for row in combined:
            sample = row.get("vol")
            if sample is None:
                sample = row.get("games")
            try:
                ok = sample is not None and float(sample) >= float(min_vol)
            except (TypeError, ValueError):
                ok = False
            if ok:
                kept.append(row)
        combined = kept

    combined.sort(key=sort_key)
    return combined[:limit] if limit else combined



# Daily cache for the two availability lookups below. Both queries scan the
# big metrics tables (the seasons query's OR-of-nullable-columns predicate
# defeats index use) and took seconds per call in production, yet their
# answers only change when the daily cron rebuilds those tables. The
# /metrics page builder and the /api/advanced-metrics/seasons endpoint both
# call them on the read path, so memoize per day like the other caches in
# this module; clear_daily_caches() drops them after a rebuild. Only
# non-empty results are cached, so a transient empty state (mid-rebuild)
# is not locked in for the day.
#
# The in-process memo alone left a cold-start hole: the first request to
# hit a fresh worker (new deploy, worker recycle) paid the full
# multi-second scan, and that visitor is disproportionately a new/search
# arrival on /metrics. So a computed result is also persisted to the
# shared app_state table (the store data_building.pipeline_markers uses
# for cross-process state), stamped with the date it was computed for.
# A cold worker reads that primary-key lookup instead of scanning; the
# date stamp means a new day never serves yesterday's availability, and
# clear_daily_caches() deletes the persisted rows so a rebuild is picked
# up on the next cold read. Every persisted-layer failure falls back to
# the scan, so the layer can only ever cost one cheap lookup.
_AVAILABILITY_CACHE: Dict[str, Tuple[str, Any]] = {}

_AVAILABILITY_STATE_PREFIX = "metrics_availability:"


def _availability_cached(key: str):
    from datetime import date as _date
    hit = _AVAILABILITY_CACHE.get(key)
    if hit is not None and hit[0] == _date.today().isoformat():
        return hit[1]
    return None


def _availability_store(key: str, value) -> None:
    from datetime import date as _date
    _AVAILABILITY_CACHE[key] = (_date.today().isoformat(), value)


def _availability_persisted(key: str):
    """Today's persisted availability value from app_state, or None.

    Returns None for a missing row, a row stamped for another day, an
    empty value, or any storage error (the caller then scans)."""
    from datetime import date as _date
    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT value FROM app_state WHERE key = %s",
                (_AVAILABILITY_STATE_PREFIX + key,),
            ).fetchone()
        if not row:
            return None
        payload = _json.loads(row["value"])
        if payload.get("date") != _date.today().isoformat():
            return None
        return payload.get("value") or None
    except Exception:
        logging.getLogger(__name__).debug(
            "persisted availability read failed", exc_info=True)
        return None


def _availability_persist(key: str, value) -> None:
    """Persist a computed availability value for today in app_state so
    the next cold worker skips the scan. Best-effort: a failure here
    only costs the next cold worker the scan the code always did."""
    from datetime import date as _date
    try:
        payload = _json.dumps(
            {"date": _date.today().isoformat(), "value": value})
        insert = (
            "INSERT INTO app_state (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value")
        params = (_AVAILABILITY_STATE_PREFIX + key, payload)
        with get_conn() as conn:
            try:
                conn.execute(insert, params)
            except TypeError:
                # A conn that cannot bind params (test fakes) is not a
                # storage failure worth retrying.
                raise
            except Exception:
                # app_state may not exist yet on a fresh database:
                # create it and retry the insert once.
                conn.rollback()
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS app_state ("
                    " key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                conn.execute(insert, params)
            conn.commit()
    except Exception:
        logging.getLogger(__name__).debug(
            "persisted availability write failed", exc_info=True)


def _availability_forget_persisted() -> None:
    """Drop the persisted availability rows (rebuild invalidation, from
    clear_daily_caches). The next cold read rescans and re-persists."""
    try:
        with get_conn() as conn:
            conn.execute(
                "DELETE FROM app_state WHERE key IN (%s, %s)",
                (_AVAILABILITY_STATE_PREFIX + "seasons",
                 _AVAILABILITY_STATE_PREFIX + "weeks_by_season"),
            )
            conn.commit()
    except Exception:
        logging.getLogger(__name__).debug(
            "persisted availability delete failed", exc_info=True)


def get_available_weeks_by_season() -> Dict[str, List[int]]:
    """Return populated NFL weeks by season across both weekly metric stores."""
    cached = _availability_cached("weeks_by_season")
    if cached is not None:
        return cached
    persisted = _availability_persisted("weeks_by_season")
    if persisted is not None:
        _availability_store("weeks_by_season", persisted)
        return persisted
    try:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT season, week FROM ("
                " SELECT season, week FROM player_weekly_metrics"
                " UNION SELECT season, week FROM player_weekly_advanced_metrics"
                ") weeks WHERE season IS NOT NULL AND week BETWEEN 1 AND 18 "
                "ORDER BY season DESC, week"
            ).fetchall()
        out: Dict[str, List[int]] = {}
        for row in rows:
            out.setdefault(str(int(row["season"])), []).append(int(row["week"]))
        if out:
            _availability_store("weeks_by_season", out)
            _availability_persist("weeks_by_season", out)
        return out
    except Exception:
        logging.getLogger(__name__).debug("available weekly seasons query failed", exc_info=True)
        return {}

def get_available_seasons() -> List[int]:
    """Return distinct seasons that have real player data, newest first.

    Filters to seasons with at least one non-null metric so empty 2026-tagged
    rows (snapshot taken in the offseason but no games played yet) don't appear.
    """
    cached = _availability_cached("seasons")
    if cached is not None:
        return cached
    persisted = _availability_persisted("seasons")
    if persisted is not None:
        _availability_store("seasons", persisted)
        return persisted
    try:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT season FROM player_advanced_metrics "
                "WHERE season IS NOT NULL "
                "AND (role_score IS NOT NULL OR snap_share IS NOT NULL "
                "     OR yards_per_target IS NOT NULL OR yards_per_carry IS NOT NULL) "
                "ORDER BY season DESC"
            ).fetchall()
            seasons = [int(r["season"]) for r in rows]
            if seasons:
                _availability_store("seasons", seasons)
                _availability_persist("seasons", seasons)
            return seasons
    except Exception:
        return []


# ── Value metrics (VORP / WAR) ───────────────────────────────────────────────
# These are computed in Python rather than read from a DB column because the
# replacement baseline depends on league size and starter slots, which differ
# per league. Keyed names match LEADERBOARD_METRICS entries flagged value_metric.
VALUE_METRICS = ("vorp", "war")

# ── Situational usage metrics (RB goalline / short-yardage / etc. shares) ────
# Computed in Python from nflverse play-by-play via utils.rb_usage rather than
# read from a DB column. Keyed names match LEADERBOARD_METRICS entries flagged
# situational_metric.
SITUATIONAL_METRICS = ("goalline_share", "short_yardage_share",
                       "third_down_share", "early_down_share",
                       "two_minute_share")

# Metrics whose data lives only in player_weekly_metrics (no column on
# player_advanced_metrics). In season mode these must be aggregated from the
# weekly table rather than read as a column. pts_per_snap belongs here too:
# its numerator is the same weekly ppr_pts, divided by the weekly snaps sum
# (see its _WEEKLY_METRICS entry); a season-table computed_sql referencing
# m.ppr_pts is an UndefinedColumn 500.
_SEASON_FROM_WEEKLY = frozenset({"ppr_pts", "ppr_pts_per_game", "pts_per_snap"})

# In-process daily cache for _value_table. The full-season VORP/WAR computation is
# identical for every player in a league, but the player modal calls it twice per
# open (metrics + ranks) and the compare modal up to 4× — each previously a full
# weekly-table scan + Python pass over every player. The underlying values only
# change once a day (after cron rebuilds player_weekly_metrics), so the cache is
# keyed by today's date and the inputs that affect the result: entries from a
# prior day are naturally bypassed and recomputed once on the first call of the
# new day.
_VALUE_TABLE_CACHE: Dict[tuple, Tuple[Optional[int], List[Dict[str, Any]]]] = {}

# Position-level daily cache for get_player_metric_ranks.
# Key: (date_str, position, season) → {player_id: {metric: rank_int}}.
# The CTE computes ranks for the whole position at once, so caching at position
# granularity means the expensive query runs at most once per position per day
# instead of once per player visit.
_POSITION_RANKS_CACHE: Dict[tuple, Dict[str, Dict[str, int]]] = {}

# Parallel to _POSITION_RANKS_CACHE: per-metric [min, max] value bounds across
# the qualified players at a position, so bar widths in the player/compare
# modals can scale by the metric's actual value relative to its positional
# range (preserving real magnitude gaps) instead of by even rank steps.
# Key: (date_str, position, season) → {metric: [lo, hi]}.
_POSITION_BOUNDS_CACHE: Dict[tuple, Dict[str, list]] = {}

# Daily cache for get_metric_leaderboard. The Advanced Metrics page fetches one
# leaderboard per visible/extra/filter column, and re-fetches on season/filter
# changes — each a full season scan + players-index enrichment. Underlying data
# only changes once a day (cron), so cache per (date, metric, position, season,
# min_vol, limit). Only non-empty results are cached so a transient empty state
# (mid-rebuild) isn't locked in for the day.
_METRIC_LEADERBOARD_CACHE: Dict[tuple, List[Dict[str, Any]]] = {}


def clear_daily_caches() -> None:
    """Drop all in-process daily caches (value table, position ranks, metric
    leaderboards) and the persisted availability rows. Called after a cron
    rebuild so fresh values are served immediately instead of waiting for
    the date-keyed entries to roll over."""
    _VALUE_TABLE_CACHE.clear()
    _POSITION_RANKS_CACHE.clear()
    _POSITION_BOUNDS_CACHE.clear()
    _METRIC_LEADERBOARD_CACHE.clear()
    _SITUATIONAL_LEADERBOARD_CACHE.clear()
    _AVAILABILITY_CACHE.clear()
    _availability_forget_persisted()


def _value_table(
    season: Optional[int] = None,
    num_teams: int = 12,
    starters: Optional[Dict[str, float]] = None,
    points_per_win: Optional[float] = None,
) -> Tuple[Optional[int], List[Dict[str, Any]]]:
    """Compute VORP and WAR for every skill player in a season.

    Shared core for both the leaderboard and the per-player modal lookups so the
    numbers always match. Returns (season, recs) where each rec has
    {player_id, position, pts, games, vorp, war}. Also stamps position-relative
    ranks (vorp_rank, war_rank) computed across all players at the same position.

    Results are memoized for the current day keyed by the inputs that affect the
    output, so the same league/season is computed once per day instead of once
    per modal fetch.
    """
    from datetime import date as _date
    _starters_key = tuple(sorted((starters or {}).items()))
    _cache_key = (_date.today().isoformat(), season,
                  int(num_teams) if num_teams else 12, _starters_key, points_per_win)
    _hit = _VALUE_TABLE_CACHE.get(_cache_key)
    if _hit is not None:
        return _hit
    teams = int(num_teams) if num_teams and num_teams > 0 else 12
    start_slots = {**_VALUE_STARTERS, **(starters or {})}

    # Season fantasy points live in player_weekly_metrics (Sleeper-sourced), not
    # player_advanced_metrics — there is no ppr_pts column on the latter. Aggregate
    # the weekly rows into season totals so VORP/WAR have real inputs.
    with get_conn() as conn:
        if season is None:
            srow = conn.execute(
                "SELECT season FROM player_weekly_metrics "
                "WHERE ppr_pts IS NOT NULL AND season IS NOT NULL "
                "ORDER BY season DESC LIMIT 1"
            ).fetchone()
            if not srow:
                return None, []
            season = int(srow["season"])
        rows = conn.execute(
            """SELECT player_id, position,
                      SUM(ppr_pts) AS pts, COUNT(*) AS games
               FROM player_weekly_metrics
               WHERE season = %s AND ppr_pts IS NOT NULL AND position IS NOT NULL
               GROUP BY player_id, position""",
            (season,),
        ).fetchall()

    # Fold to one rec per player: total points across all weeks, position taken
    # from the row where they played the most weeks (positions rarely vary).
    by_pid: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        pos = _normalize_position(r["position"])
        if pos not in start_slots:
            continue
        pid = str(r["player_id"])
        pts = float(r["pts"] or 0.0)
        gms = int(r["games"]) if r["games"] is not None else 0
        cur = by_pid.get(pid)
        if cur is None:
            by_pid[pid] = {"player_id": pid, "position": pos, "pts": pts, "games": gms}
        else:
            cur["pts"] += pts
            if gms > cur["games"]:
                cur["position"] = pos
            cur["games"] += gms

    recs: List[Dict[str, Any]] = list(by_pid.values())
    stamp_value_metrics(
        recs,
        num_teams=teams,
        starters=starters,
        points_per_win_value=points_per_win,
    )

    _result = (season, recs)
    # Only cache a real result. An empty recs means there was no data to compute
    # from yet — a transient state in the offseason or while the daily cron is
    # mid-rebuild. Caching that emptiness would serve "no data" for the rest of
    # the day; instead leave the cache unset so the next request retries and
    # populates it once the data is actually there. (The user's rule: if it isn't
    # there for the day, keep trying to create it.)
    if recs:
        _today = _cache_key[0]
        # Keep the cache bounded: drop entries whose date prefix isn't today.
        for _k in [k for k in _VALUE_TABLE_CACHE if k[0] != _today]:
            _VALUE_TABLE_CACHE.pop(_k, None)
        _VALUE_TABLE_CACHE[_cache_key] = _result
    return _result


def get_value_leaderboard(
    kind: str,
    position: Optional[str] = None,
    limit: int = 500,
    season: Optional[int] = None,
    num_teams: int = 12,
    starters: Optional[Dict[str, float]] = None,
    points_per_win: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Players ranked by VORP or WAR for a season.

    VORP = season PPR points − replacement-level points at the same position,
    where the replacement player is the one ranked at (starters×teams + flex
    share) within that position. WAR = VORP ÷ season-scale points-per-win
    (the weekly points-per-win converted by utils.trade.season_points_per_win,
    ≈ 99 at the default — VORP is a season total, so the weekly divisor
    overstated WAR ~3x). Output shape
    matches get_metric_leaderboard: [{player_id, name, team, position, value,
    games, vol, age}].
    """
    kind = (kind or "").lower().strip()
    if kind not in VALUE_METRICS:
        return []
    _season, recs = _value_table(season, num_teams, starters, points_per_win)
    if not recs:
        return []

    pos_filter = (position or "").upper().strip() or None
    out_recs = [r for r in recs if not pos_filter or r["position"] == pos_filter]
    out_recs.sort(key=lambda x: x[kind], reverse=True)
    out_recs = out_recs[:limit]

    try:
        from utils.utils import load_players_index
        idx_meta = load_players_index() or {}
    except Exception:
        idx_meta = {}

    out: List[Dict[str, Any]] = []
    for rec in out_recs:
        meta = idx_meta.get(rec["player_id"]) or {}
        out.append({
            "player_id": rec["player_id"],
            "name": meta.get("name") or "Unknown",
            "team": meta.get("team") or "",
            "position": rec["position"],
            "value": rec[kind],
            "games": rec["games"],
            "vol": rec["games"],
            "age": None,
        })
    return out


def get_player_value_metrics(
    player_id: str,
    season: Optional[int] = None,
    num_teams: int = 12,
) -> Dict[str, Any]:
    """VORP/WAR plus position-relative ranks for a single player.

    Reuses the same replacement-level math as the leaderboard so the numbers
    match exactly. Returns {"metrics": {vorp, war}, "ranks": {vorp, war},
    "bounds": {vorp: [min, max], war: [min, max]}} with values omitted when
    the player has no season points. Bounds are position-relative leader
    ranges for bar scaling. Empty dict on no data.
    """
    pid = str(player_id)
    _season, recs = _value_table(season, num_teams)
    if not recs:
        return {}
    rec = next((r for r in recs if r["player_id"] == pid), None)
    if rec is None:
        return {}
    # Position-leader bounds so the modal can scale VORP/WAR bars by the
    # current season leader instead of a fixed end-of-season ceiling. Uses the
    # same league-aware value table as the metrics themselves (no extra query).
    _vbounds: Dict[str, list] = {}
    _pos = rec.get("position")
    if _pos:
        _pvorp = [r["vorp"] for r in recs
                  if r.get("position") == _pos and r.get("vorp") is not None]
        _pwar = [r["war"] for r in recs
                 if r.get("position") == _pos and r.get("war") is not None]
        if _pvorp:
            _vbounds["vorp"] = [min(_pvorp), max(_pvorp)]
        if _pwar:
            _vbounds["war"] = [min(_pwar), max(_pwar)]
    return {
        "metrics": {"vorp": rec["vorp"], "war": rec["war"]},
        "ranks": {"vorp": rec.get("vorp_rank"), "war": rec.get("war_rank")},
        "bounds": _vbounds,
    }


# ── Situational usage metrics (RB goalline / short-yardage / etc. shares) ────
# Computed in Python from nflverse play-by-play via utils.rb_usage, not from a
# DB column. Aggregates the full season by default; week_start/week_end
# restrict to that inclusive range (drives the page's week filter).

# Daily cache for get_situational_leaderboard. Full-season play-by-play
# aggregation is seconds of Python row iteration; cache per day + inputs so
# the page's repeat fetches don't recompute. Only non-empty results are
# cached so a transient empty state isn't locked in for the day.
_SITUATIONAL_LEADERBOARD_CACHE: Dict[tuple, List[Dict[str, Any]]] = {}


def get_situational_leaderboard(
    metric: str,
    position: Optional[str] = None,
    limit: int = 500,
    season: Optional[int] = None,
    week_start: Optional[int] = None,
    week_end: Optional[int] = None,
    last_n_games: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Players ranked by a situational RB usage share metric.

    Aggregates the full season by default; week_start/week_end restrict to
    that inclusive range. ``last_n_games`` replaces the calendar bounds
    with each player's own N most recent game weeks (weeks in which he
    recorded a touch), with team totals taken over those same weeks.

    Output shape matches get_metric_leaderboard:
    [{player_id, name, team, position, value, games}].
    """
    if metric not in SITUATIONAL_METRICS:
        return []
    try:
        from utils.rb_usage import get_all_player_situational_shares
        from data_building.external_data.nflverse_metrics import _gsis_to_sleeper
        from utils.utils import load_players_index
    except Exception:
        return []

    if season is None:
        from datetime import date as _date
        season = _date.today().year

    from datetime import date as _date
    _cache_key = (_date.today().isoformat(), metric,
                  (position or "").upper().strip() or None,
                  season, week_start, week_end, limit,
                  int(last_n_games) if last_n_games else None)
    _hit = _SITUATIONAL_LEADERBOARD_CACHE.get(_cache_key)
    if _hit is not None:
        return _hit

    # Rush-only: these are Rushing-category metrics, so receptions don't count.
    shares = get_all_player_situational_shares(
        season, week_start=week_start, week_end=week_end, rush_only=True,
        last_n_games=last_n_games)
    if not shares:
        return []

    xwalk = _gsis_to_sleeper()
    try:
        idx_meta = load_players_index() or {}
    except Exception:
        idx_meta = {}

    pos_filter = (position or "").upper().strip() or None
    out: List[Dict[str, Any]] = []
    for gsis_id, data in shares.items():
        value = data.get(metric)
        if value is None:
            continue
        sleeper_id = xwalk.get(str(gsis_id))
        if not sleeper_id:
            continue
        meta = idx_meta.get(str(sleeper_id)) or {}
        pos = str(meta.get("position") or "").upper()
        if pos_filter and pos != pos_filter:
            continue
        # Only RBs have meaningful situational shares; skip others.
        if pos and pos != "RB":
            continue
        # In last-N mode the shares payload carries the games actually
        # included per player; calendar/season modes keep the index count.
        _games = data.get("games") if last_n_games else None
        out.append({
            "player_id": str(sleeper_id),
            "name": meta.get("name") or data.get("name") or "Unknown",
            "team": meta.get("team") or data.get("team") or "",
            "position": pos or "RB",
            "value": float(value),
            "games": _games if _games is not None else meta.get("games"),
            "weeks": _games,
        })

    out.sort(key=lambda x: x["value"], reverse=True)
    out = out[:limit] if limit else out
    if out:
        _SITUATIONAL_LEADERBOARD_CACHE[_cache_key] = out
    return out


# ── Breakout Score (composite of the three PRO breakout signals) ────────────
# Blends xFP Trend (opportunity quality), Usage Trend (role growth), and
# FPOE/G (production vs expectation) behind the "Is This Breakout Real?"
# preset. Each component is min-max normalized across the qualified pool for
# the requested position/season, then averaged and scaled to 0-100. xFP
# Trend is required: a player without it gets no composite at all, never a
# partial invention. A missing secondary component is skipped (the average
# uses the components the player actually has). A component whose pool
# values are all identical carries no signal and normalizes to the neutral
# midpoint 0.5.
# The composite is computed from the component LEADERBOARDS, not raw
# snapshot rows, so the trend gate in get_metric_leaderboard (newest
# snapshot row only; future-dated provider rows never speak for trends)
# applies to the trend components exactly as on their own boards, and the
# component boards' daily caches make the extra fetches cheap.
# Season-only like xfp_trend: the composite is in no weekly registry, so
# week-range requests return season values with weeklyCapable=false.
_BREAKOUT_TREND_COMPONENTS = (
    "xfp_trend", "opportunity_trend", "ppr_over_expected_per_game",
)
_BREAKOUT_TREND_REQUIRED = "xfp_trend"
_BREAKOUT_TREND_FETCH_LIMIT = 500


def _compute_breakout_trend_scores(components_by_pid):
    """Pure composite math: {player_id: {component: value|None}} -> {player_id: score}.

    Only players with a non-null xFP Trend (the required component) are
    scored. Each component is min-max normalized across the pool players
    who have it; the composite is the mean of the player's available
    normalized components, scaled to 0-100 and rounded to 1 decimal.
    """
    pool = {
        pid: comps for pid, comps in (components_by_pid or {}).items()
        if comps.get(_BREAKOUT_TREND_REQUIRED) is not None
    }
    if not pool:
        return {}
    bounds = {}
    for key in _BREAKOUT_TREND_COMPONENTS:
        vals = [float(c[key]) for c in pool.values() if c.get(key) is not None]
        if vals:
            bounds[key] = (min(vals), max(vals))
    scores = {}
    for pid, comps in pool.items():
        parts = []
        for key in _BREAKOUT_TREND_COMPONENTS:
            v = comps.get(key)
            if v is None or key not in bounds:
                continue
            lo, hi = bounds[key]
            parts.append(0.5 if hi <= lo else (float(v) - lo) / (hi - lo))
        if parts:
            scores[pid] = round(100.0 * sum(parts) / len(parts), 1)
    return scores


def get_breakout_trend_leaderboard(position=None, season=None, min_vol=None, limit=500):
    """Leaderboard rows for breakout_trend_score.

    Identity/context fields come from the player's xFP Trend board row;
    the composite replaces ``value``. Sorted by score descending.
    """
    boards = {
        key: get_metric_leaderboard(
            key, position=position, season=season, min_vol=min_vol,
            limit=_BREAKOUT_TREND_FETCH_LIMIT,
        )
        for key in _BREAKOUT_TREND_COMPONENTS
    }
    components_by_pid: Dict[str, Dict[str, Any]] = {}
    base_rows: Dict[str, Dict[str, Any]] = {}
    for key, rows in boards.items():
        for row in rows or []:
            pid = str(row.get("player_id"))
            components_by_pid.setdefault(pid, {})[key] = _as_float(row.get("value"))
            if key == _BREAKOUT_TREND_REQUIRED:
                base_rows[pid] = row
    scores = _compute_breakout_trend_scores(components_by_pid)
    out = []
    for pid, score in scores.items():
        row = dict(base_rows[pid])
        row["value"] = score
        out.append(row)
    out.sort(key=lambda r: r["value"], reverse=True)
    return out[:limit] if limit else out


# ── Avg Sep Score ────────────────────────────────────────────────────────────
# A 0-100 percentile of ngs_avg_separation among qualified players at the
# same position, replacing the retired Created Sep display metric (raw
# separation minus pre-snap cushion: negative for every qualified player,
# and it ranked the cushion a defense allowed more than the space a
# receiver created). The score is computed from the season pool, never
# stored. One pool definition everywhere (leaderboard, player payloads,
# modal ranks): coalesced season snapshot rows for WR/TE whose
# total_targets clears the qualification policy's target minimum.
_SEP_SCORE_POSITIONS = ("WR", "TE")
_SEP_SCORE_CACHE: Dict[tuple, Dict[str, float]] = {}
_SEP_RANGE_SCORE_CACHE: Dict[tuple, Dict[str, float]] = {}


def _sep_player_age(meta: dict) -> Optional[int]:
    """Age from the players-index birth date (same math as the generic
    leaderboard's nested helper)."""
    bday = meta.get("bDay") or meta.get("bday") or ""
    if not bday:
        return None
    try:
        from datetime import date as _date
        parts = str(bday).split("/")
        if len(parts) == 3:
            born = _date(int(parts[2]), int(parts[0]), int(parts[1]))
            today = _date.today()
            return today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    except Exception:
        return None
    return None


def _sep_percentile_map(pairs: List[Tuple[str, float]]) -> Dict[str, float]:
    """{player_id: 0-100 percentile score} for (player_id, value) pairs.

    score = 100 * (players below + 0.5 * players tied) / pool size, so the
    median player scores 50 and the pool leader scores just under 100.
    """
    if not pairs:
        return {}
    from bisect import bisect_left, bisect_right
    vals = sorted(v for _, v in pairs)
    n = len(vals)
    out: Dict[str, float] = {}
    for pid, v in pairs:
        below = bisect_left(vals, v)
        tied = bisect_right(vals, v) - below
        out[pid] = round(100.0 * (below + 0.5 * tied) / n, 1)
    return out


def _sep_season_pool(season: int) -> List[Dict[str, Any]]:
    """Coalesced season rows for WR/TE: one dict per player with
    ngs_avg_separation, total_targets, games (latest non-null wins,
    mirroring the get_player_metric_ranks supplement merge)."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT player_id, position, ngs_avg_separation, total_targets, games "
            "FROM player_advanced_metrics "
            "WHERE season = %s AND position IN ('WR', 'TE') "
            "ORDER BY player_id, as_of_date DESC",
            (int(season),),
        ).fetchall()
    merged: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        d = dict(r)
        pid = str(d.get("player_id"))
        cur = merged.get(pid)
        if cur is None:
            merged[pid] = {
                "player_id": pid,
                "position": d.get("position"),
                "ngs_avg_separation": d.get("ngs_avg_separation"),
                "total_targets": d.get("total_targets"),
                "games": d.get("games"),
            }
            continue
        for key in ("ngs_avg_separation", "total_targets", "games", "position"):
            if cur.get(key) is None and d.get(key) is not None:
                cur[key] = d.get(key)
    return list(merged.values())


def _sep_scores_from_pool(pool: List[Dict[str, Any]], gate: float) -> Dict[str, float]:
    """Position-partitioned percentile scores over pool rows whose
    total_targets clears `gate` (NULL targets never qualify, matching the
    modal rank gates)."""
    by_pos: Dict[str, List[Tuple[str, float]]] = {}
    for row in pool:
        sep = row.get("ngs_avg_separation")
        tgt = row.get("total_targets")
        if sep is None or tgt is None:
            continue
        try:
            if float(tgt) < gate:
                continue
            value = float(sep)
        except (TypeError, ValueError):
            continue
        by_pos.setdefault(str(row.get("position")), []).append(
            (str(row["player_id"]), value))
    scores: Dict[str, float] = {}
    for pairs in by_pos.values():
        scores.update(_sep_percentile_map(pairs))
    return scores


def _avg_sep_scores_for_season(season: int) -> Dict[str, float]:
    """{player_id: Avg Sep Score} for one season (daily-cached)."""
    from datetime import date as _date
    key = (_date.today().isoformat(), int(season))
    hit = _SEP_SCORE_CACHE.get(key)
    if hit is not None:
        return hit
    from utils.season_qualification import qualification_policy
    gate = qualification_policy(int(season)).minimum("total_targets", 15)
    scores = _sep_scores_from_pool(_sep_season_pool(int(season)), gate)
    for _k in [k for k in _SEP_SCORE_CACHE if k[0] != key[0]]:
        _SEP_SCORE_CACHE.pop(_k, None)
    _SEP_SCORE_CACHE[key] = scores
    return scores


def get_sep_score_leaderboard(
    position: Optional[str] = None,
    season: Optional[int] = None,
    min_vol: Optional[int] = None,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    """Players ranked by Avg Sep Score for one season.

    Only pool-qualified players appear (a percentile against a qualified
    pool is the metric; unqualified players have no score). `min_vol`
    further filters displayed rows by total targets, mirroring the
    generic leaderboard's volume filter.
    """
    if season is None:
        with get_conn() as conn:
            srow = conn.execute(
                "SELECT season FROM player_advanced_metrics "
                "WHERE ngs_avg_separation IS NOT NULL AND season IS NOT NULL "
                "ORDER BY season DESC LIMIT 1"
            ).fetchone()
        if not srow:
            return []
        season = int(srow["season"])
    pool = _sep_season_pool(int(season))
    from utils.season_qualification import qualification_policy
    gate = qualification_policy(int(season)).minimum("total_targets", 15)
    scores = _sep_scores_from_pool(pool, gate)
    if not scores:
        return []
    try:
        from utils.utils import load_players_index
        idx = load_players_index() or {}
    except Exception:
        idx = {}
    pos = (position or "").upper().strip() or None
    out: List[Dict[str, Any]] = []
    for row in pool:
        pid = str(row["player_id"])
        score = scores.get(pid)
        if score is None:
            continue
        if pos and row.get("position") != pos:
            continue
        tgt = row.get("total_targets")
        tgt_int = int(tgt) if tgt is not None else None
        if min_vol and tgt_int is not None and tgt_int < int(min_vol):
            continue
        meta = idx.get(pid) or {}
        games = row.get("games")
        out.append({
            "player_id": pid,
            "name": meta.get("name") or "Unknown",
            "team": meta.get("team") or "",
            "position": row.get("position"),
            "headshot": meta.get("espnHeadshot") or "",
            "value": score,
            "games": int(games) if games is not None else None,
            "vol": tgt_int,
            "age": _sep_player_age(meta),
            "rec": None,
            "tgt": tgt_int,
            "car": None,
            "att": None,
            "cmp": None,
            "season": int(season),
        })
    out.sort(key=lambda r: r["value"], reverse=True)
    return out[: int(limit)] if limit else out


def _sep_range_pool(season: int, week_start: int, week_end: int,
                    weeks: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """Per-player week-range aggregates from the weekly advanced table:
    target-weighted ngs_avg_separation, summed w_targets, weeks played."""
    init_weekly_advanced_metrics_db()
    lo, hi = (week_start, week_end) if week_start <= week_end else (week_end, week_start)
    weeks = _normalize_week_set(weeks)
    _wk_sql, _wk_params = _week_filter_sql("week", weeks, lo, hi)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT player_id, position, "
            "SUM(ngs_avg_separation * w_targets)::float / "
            "NULLIF(SUM(CASE WHEN ngs_avg_separation IS NOT NULL THEN w_targets END), 0) "
            "AS ngs_avg_separation, "
            "SUM(w_targets) AS total_targets, "
            "COUNT(*) FILTER (WHERE ngs_avg_separation IS NOT NULL) AS weeks "
            "FROM player_weekly_advanced_metrics "
            f"WHERE season = %s AND {_wk_sql} "
            "AND position IN ('WR', 'TE') "
            "GROUP BY player_id, position",
            (int(season), *_wk_params),
        ).fetchall()
    return [dict(r) for r in rows]


def _sep_last_n_pool(season: int, last_n_games: int) -> List[Dict[str, Any]]:
    """Per-player last-N-games aggregates for the sep score: same shape as
    _sep_range_pool, but each player's rows are restricted to his N most
    recent game weeks (weeks with a row in the weekly advanced table), so
    byes and missed games reach further back instead of shrinking the
    sample."""
    init_weekly_advanced_metrics_db()
    _lastn_sql, _lastn_params = _last_n_games_clause(
        "player_weekly_advanced_metrics", season, last_n_games)
    if not _lastn_sql:
        return []
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT player_id, position, "
            "SUM(ngs_avg_separation * w_targets)::float / "
            "NULLIF(SUM(CASE WHEN ngs_avg_separation IS NOT NULL THEN w_targets END), 0) "
            "AS ngs_avg_separation, "
            "SUM(w_targets) AS total_targets, "
            "COUNT(*) FILTER (WHERE ngs_avg_separation IS NOT NULL) AS weeks "
            "FROM player_weekly_advanced_metrics "
            "WHERE season = %s AND position IN ('WR', 'TE') "
            f"AND {_lastn_sql} "
            "GROUP BY player_id, position",
            (int(season), *_lastn_params),
        ).fetchall()
    return [dict(r) for r in rows]


def _avg_sep_scores_for_range(season: int, week_start: int, week_end: int,
                              weeks: Optional[List[int]] = None) -> Dict[str, float]:
    """{player_id: Avg Sep Score} over a week range (daily-cached). The
    pool gate scales with the range via the qualification policy, exactly
    like the other week-range rank gates."""
    from datetime import date as _date
    lo, hi = (week_start, week_end) if week_start <= week_end else (week_end, week_start)
    weeks = _normalize_week_set(weeks)
    key = (_date.today().isoformat(), int(season), int(lo), int(hi),
           tuple(weeks) if weeks else None)
    hit = _SEP_RANGE_SCORE_CACHE.get(key)
    if hit is not None:
        return hit
    from utils.season_qualification import qualification_policy
    gate = qualification_policy(
        int(season), week_start=int(lo), week_end=int(hi), weeks=weeks,
    ).minimum("total_targets", 15)
    scores = _sep_scores_from_pool(
        _sep_range_pool(int(season), int(lo), int(hi), weeks=weeks), gate)
    for _k in [k for k in _SEP_RANGE_SCORE_CACHE if k[0] != key[0]]:
        _SEP_RANGE_SCORE_CACHE.pop(_k, None)
    _SEP_RANGE_SCORE_CACHE[key] = scores
    return scores


def get_sep_score_range_leaderboard(
    position: Optional[str] = None,
    season: Optional[int] = None,
    week_start: Optional[int] = None,
    week_end: Optional[int] = None,
    min_vol: Optional[int] = None,
    limit: int = 500,
    last_n_games: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Players ranked by Avg Sep Score over a week range. Row shape
    mirrors get_adv_weekly_range_leaderboard.

    ``last_n_games`` swaps the calendar range for each player's own N
    most recent game weeks (see _sep_last_n_pool); the pool gate then
    scales with the N-game sample via the same scaled_minimum the
    calendar-range policy applies over its completed rounds.
    """
    if season is None:
        return []
    if last_n_games:
        pool = _sep_last_n_pool(int(season), int(last_n_games))
        from utils.season_qualification import scaled_minimum
        gate = scaled_minimum(15, int(last_n_games))
        scores = _sep_scores_from_pool(pool, gate)
        return _sep_range_rows(pool, scores, position, min_vol, limit, season)
    if week_start is None or week_end is None:
        return []
    pool = _sep_range_pool(int(season), int(week_start), int(week_end))
    from utils.season_qualification import qualification_policy
    lo, hi = (week_start, week_end) if week_start <= week_end else (week_end, week_start)
    gate = qualification_policy(
        int(season), week_start=int(lo), week_end=int(hi),
    ).minimum("total_targets", 15)
    scores = _sep_scores_from_pool(pool, gate)
    return _sep_range_rows(pool, scores, position, min_vol, limit, season)


def _sep_range_rows(pool, scores, position, min_vol, limit, season):
    """Build ranked rows from a sep-score range pool + computed scores.
    Shared by the calendar-range and last-N-games paths so both emit the
    identical row shape."""
    if not scores:
        return []
    try:
        from utils.utils import load_players_index
        idx = load_players_index() or {}
    except Exception:
        idx = {}
    pos = (position or "").upper().strip() or None
    out: List[Dict[str, Any]] = []
    for row in pool:
        pid = str(row["player_id"])
        score = scores.get(pid)
        if score is None:
            continue
        if pos and row.get("position") != pos:
            continue
        tgt = row.get("total_targets")
        tgt_int = int(tgt) if tgt is not None else None
        if min_vol and tgt_int is not None and tgt_int < int(min_vol):
            continue
        meta = idx.get(pid) or {}
        weeks = int(row["weeks"]) if row.get("weeks") is not None else None
        out.append({
            "player_id": pid,
            "name": meta.get("name") or "Unknown",
            "team": meta.get("team") or "",
            "position": row.get("position"),
            "value": score,
            "games": weeks,
            "vol": tgt_int if tgt_int is not None else weeks,
            "weeks": weeks,
            "rec": None,
            "tgt": tgt_int,
            "car": None,
            "att": None,
            "db": None,
            "season": int(season),
        })
    out.sort(key=lambda r: r["value"], reverse=True)
    return out[: int(limit)] if limit else out


# ---------------------------------------------------------------------------
# Composite efficiency scores: BR Rushing Efficiency, RB Creation, RB
# Blocking Context, BR Passing Efficiency, BR Receiving Efficiency.
#
# Each score z-scores its legs within the qualified same-position pool
# (population SD, z clipped to +/-2.5), averages the leg z-scores, and maps
# to 100 + 12 * mean(z), then shrinks toward 100 by volume:
# score = 100 + (raw - 100) * vol / (vol + K), K = 50 for full seasons
# (K = 100 for Passing Efficiency, whose per-attempt legs are noisier).
# Volume is a gate plus shrinkage, never points. A player missing any leg
# is excluded from the pool, never zero-filled. Legs are read from the
# coalesced season rows (latest non-null value per column across the
# season's snapshot rows), because the daily snapshots carry the volume and
# PFR legs while the nflverse-sync snapshot carries the EPA and NGS legs.
#
# Creation and Passing Efficiency are season-only: their week-range signal
# is noise (adjacent-range correlation near zero in backtests), so they are
# absent from COMPOSITE_RANGE_METRICS and report weeklyCapable=false. The
# other three aggregate their legs over the selected week range with gates
# scaled per 4 weeks (RB 40 carries, WR/TE 20 targets) and stronger
# shrinkage (K = 100). Single-week views of the range-capable scores are
# not blocked server-side (the range machinery has no minimum-span rule),
# the same limitation every weekly-capable metric has.
# ---------------------------------------------------------------------------

_COMPOSITE_SHRINK_K = 50.0
_COMPOSITE_RANGE_SHRINK_K = 100.0

COMPOSITE_SPECS: Dict[str, Dict[str, Any]] = {
    "rushing_efficiency_score": {
        "positions": ("RB",), "gate": 100, "vol_col": "total_carries",
        "range_capable": True, "range_gate_per_4wk": 40,
        "legs": (
            ("rushing_success_rate", False),
            ("explosive_run_rate", False),
            ("rushing_epa_per_att", False),
            ("rush_first_down_rate", False),
            ("stuffed_rate", True),
        ),
        "range_weights": {
            "rushing_success_rate": "w_carries",
            "rushing_epa_per_att": "w_carries",
            "rush_first_down_rate": "w_carries",
            "stuffed_rate": "w_carries",
        },
    },
    "rb_creation_score": {
        "positions": ("RB",), "gate": 100, "vol_col": "total_carries",
        "range_capable": False, "range_gate_per_4wk": 40,
        "legs": (
            ("ngs_rush_yards_over_expected_per_att", False),
            ("yac_per_carry", False),
            ("avoided_tackles_per_carry", False),
            ("breakaway_percentage", False),
        ),
        "range_weights": {},
    },
    "rb_blocking_context": {
        "positions": ("RB",), "gate": 100, "vol_col": "total_carries",
        "range_capable": True, "range_gate_per_4wk": 40,
        "legs": (
            ("ybc_per_carry", False),
            ("ngs_percent_attempts_gte_eight_defenders", True),
            ("ngs_avg_time_to_los", True),
            ("team_rush_epa_per_att", False),
        ),
        "range_weights": {
            "ybc_per_carry": "w_carries",
            "ngs_percent_attempts_gte_eight_defenders": "w_carries",
            "ngs_avg_time_to_los": "w_carries",
        },
    },
    "passing_efficiency_score": {
        "positions": ("QB",), "gate": 200, "vol_col": "total_pass_att",
        "shrink_k": 100.0,
        "range_capable": False, "range_gate_per_4wk": 0,
        "legs": (
            ("cpoe", False),
            ("bad_throw_rate", True),
            ("explosive_pass_rate", False),
            ("sack_rate", True),
            ("third_down_conv_rate", False),
        ),
        "range_weights": {},
    },
    "receiving_efficiency_score": {
        "positions": ("WR", "TE"), "gate": {"WR": 50, "TE": 65},
        "vol_col": "total_targets",
        "range_capable": True, "range_gate_per_4wk": 20,
        "legs": (
            ("receiving_epa_per_target", False),
            ("ngs_avg_yac_above_expectation", False),
            ("rec_broken_tackles_per_reception", False),
            ("receiving_success_rate", False),
            ("explosive_rec_rate", False),
            ("yards_after_catch_per_reception", False),
            ("ngs_avg_sep_score", False),
        ),
        "range_weights": {
            "receiving_epa_per_target": "w_targets",
            "ngs_avg_yac_above_expectation": "w_receptions",
            "rec_broken_tackles_per_reception": "w_receptions",
            "receiving_success_rate": "w_targets",
            "explosive_rec_rate": "w_targets",
            "yards_after_catch_per_reception": "w_receptions",
        },
    },
}

COMPOSITE_METRICS = frozenset(COMPOSITE_SPECS)
COMPOSITE_RANGE_METRICS = frozenset(
    k for k, s in COMPOSITE_SPECS.items() if s["range_capable"])


def _composite_zscores(rows: List[Dict[str, Any]],
                       legs) -> List[Optional[float]]:
    """Mean clipped z-score per row across the legs present in the row."""
    stats: Dict[str, Any] = {}
    for key, _inv in legs:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        if len(vals) >= 2:
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            stats[key] = (mean, math.sqrt(var))
        else:
            stats[key] = (0.0, 0.0)
    out: List[Optional[float]] = []
    for r in rows:
        zs = []
        for key, inv in legs:
            v = r.get(key)
            if v is None:
                continue
            mean, sd = stats[key]
            z = 0.0 if sd <= 0 else (float(v) - mean) / sd
            z = max(-2.5, min(2.5, z))
            zs.append(-z if inv else z)
        out.append(sum(zs) / len(zs) if zs else None)
    return out


def _composite_score(mean_z: Optional[float], vol: float,
                     shrink_k: float = _COMPOSITE_SHRINK_K) -> Optional[float]:
    if mean_z is None:
        return None
    raw = 100.0 + 12.0 * mean_z
    w = float(vol) / (float(vol) + shrink_k) if vol else 0.0
    return round(100.0 + (raw - 100.0) * w, 1)


def _composite_score_pool(rows: List[Dict[str, Any]], spec: Dict[str, Any],
                          gate: float, shrink_k: float) -> Dict[str, float]:
    """{player_id: score} for rows passing the volume gate with every leg."""
    vol_col = spec["vol_col"]
    legs = spec["legs"]
    pool = []
    for r in rows:
        vol = r.get(vol_col)
        if vol is None or float(vol) < gate:
            continue
        if any(r.get(k) is None for k, _inv in legs):
            continue
        pool.append(r)
    if not pool:
        return {}
    mean_zs = _composite_zscores(pool, legs)
    out: Dict[str, float] = {}
    for r, mz in zip(pool, mean_zs):
        s = _composite_score(mz, float(r[vol_col]), shrink_k)
        if s is not None:
            out[r["player_id"]] = s
    return out


def _composite_gate(spec: Dict[str, Any], position: str) -> float:
    gate = spec["gate"]
    if isinstance(gate, dict):
        return float(gate.get(position, 0))
    return float(gate)


def _composite_season_rows(season: int) -> List[Dict[str, Any]]:
    """Every player_advanced_metrics row for the season coalesced per
    player (latest non-null value per column wins), the same merge the
    leaderboard snapshot and the metric-rank supplement apply."""
    with get_conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM player_advanced_metrics WHERE season = %s "
            "ORDER BY player_id, as_of_date DESC NULLS LAST",
            (int(season),)).fetchall()]
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for r in rows:
        pid = r.get("player_id")
        if not pid:
            continue
        if pid not in merged:
            merged[pid] = {}
            order.append(pid)
        m = merged[pid]
        for k, v in r.items():
            if v is not None and m.get(k) is None:
                m[k] = v
    return [merged[pid] for pid in order]


def _attach_composite_derived_legs(rows: List[Dict[str, Any]],
                                   season: int) -> None:
    """Materialize the composite legs that are not stored columns:
    explosive run rate and broken tackles per carry (from stored totals),
    bad-throw rate (the pipeline stores its complement, catchable pass %),
    team rushing EPA per attempt (carries-weighted mean of every rusher on
    the team, the stored-data equivalent of the play-by-play team rate),
    and the Avg Sep Score percentile (the site's own sep-score pool)."""
    team_num: Dict[str, float] = {}
    team_den: Dict[str, float] = {}
    for r in rows:
        car = r.get("total_carries")
        exp = r.get("explosive_runs_10_plus")
        if car and exp is not None:
            r["explosive_run_rate"] = float(exp) / float(car) * 100.0
        atk = r.get("avoided_tackles")
        if car and atk is not None:
            r["avoided_tackles_per_carry"] = float(atk) / float(car)
        if r.get("catchable_pass_pct") is not None:
            r["bad_throw_rate"] = 100.0 - float(r["catchable_pass_pct"])
        epa = r.get("rushing_epa_per_att")
        team = r.get("nfl_team") or r.get("team")
        if team and car and epa is not None:
            team_num[team] = team_num.get(team, 0.0) + float(epa) * float(car)
            team_den[team] = team_den.get(team, 0.0) + float(car)
    team_epa = {t: team_num[t] / team_den[t]
                for t in team_num if team_den.get(t)}
    for r in rows:
        team = r.get("nfl_team") or r.get("team")
        if team in team_epa:
            r["team_rush_epa_per_att"] = team_epa[team]
    try:
        sep = _avg_sep_scores_for_season(int(season))
    except Exception:
        sep = {}
    for r in rows:
        s = sep.get(r.get("player_id"))
        if s is not None:
            r["ngs_avg_sep_score"] = s


def _composite_players_index() -> Dict[str, Dict[str, Any]]:
    try:
        from utils.utils import load_players_index
        return load_players_index() or {}
    except Exception:
        return {}


def _composite_scores_for_season(season: int) -> Dict[str, Dict[str, float]]:
    """{metric: {player_id: score}} for every composite, one season."""
    rows = _composite_season_rows(int(season))
    _attach_composite_derived_legs(rows, int(season))
    out: Dict[str, Dict[str, float]] = {}
    for metric, spec in COMPOSITE_SPECS.items():
        scores: Dict[str, float] = {}
        for pos in spec["positions"]:
            pool = [r for r in rows if r.get("position") == pos]
            scores.update(_composite_score_pool(
                pool, spec, _composite_gate(spec, pos),
                spec.get("shrink_k", _COMPOSITE_SHRINK_K)))
        out[metric] = scores
    return out


def _composite_attach(merged: Dict[str, Any], season: int,
                      player_id: str) -> None:
    try:
        comp = _composite_scores_for_season(int(season))
    except Exception:
        return
    for metric, scores in comp.items():
        s = scores.get(player_id)
        if s is not None:
            merged[metric] = s


def get_composite_leaderboard(
    metric: str,
    season: int,
    position: Optional[str] = None,
    limit: int = 100,
    min_vol: Optional[int] = None,
) -> List[Dict[str, Any]]:
    spec = COMPOSITE_SPECS[metric]
    rows = _composite_season_rows(int(season))
    _attach_composite_derived_legs(rows, int(season))
    idx = _composite_players_index()
    row_by_pid = {r["player_id"]: r for r in rows}
    vol_col = spec["vol_col"]
    out: List[Dict[str, Any]] = []
    for pos in spec["positions"]:
        if position and pos != position:
            continue
        pool = [r for r in rows if r.get("position") == pos]
        scores = _composite_score_pool(
            pool, spec, _composite_gate(spec, pos),
            spec.get("shrink_k", _COMPOSITE_SHRINK_K))
        for pid, score in scores.items():
            r = row_by_pid[pid]
            meta = idx.get(pid) or {}
            vol = int(float(r[vol_col]))
            if min_vol and vol < int(min_vol):
                continue
            games = r.get("games")
            out.append({
                "player_id": pid,
                "name": meta.get("name") or "Unknown",
                "team": meta.get("team") or "",
                "position": pos,
                "value": score,
                "games": int(games) if games is not None else None,
                "vol": vol,
                "weeks": None,
                "rec": int(float(r["total_receptions"]))
                       if vol_col == "total_targets"
                       and r.get("total_receptions") is not None else None,
                "tgt": vol if vol_col == "total_targets" else None,
                "car": vol if vol_col == "total_carries" else None,
                "att": vol if vol_col == "total_pass_att" else None,
                "db": None,
                "season": int(season),
            })
    out.sort(key=lambda r: r["value"], reverse=True)
    return out[: int(limit)] if limit else out


def _composite_range_rows(season: int, week_from: int,
                          week_to: int) -> List[Dict[str, Any]]:
    """Per-player leg aggregates over a week range from the weekly
    advanced-metrics store: rate legs are weighted means over their
    registered weight column, volume legs are sums, and the derived legs
    (explosive run rate, team rushing EPA, Avg Sep Score) are rebuilt from
    the range itself."""
    cols = set()
    for spec in COMPOSITE_SPECS.values():
        for k, _inv in spec["legs"]:
            cols.add(k)
        cols.update(spec["range_weights"].values())
    cols.update(("explosive_runs_10_plus", "w_carries", "w_targets",
                 "w_receptions", "w_rush_yards", "breakaway_percentage",
                 "rushing_epa_per_att"))
    cols = sorted(c for c in cols if c in WEEKLY_ADV_METRIC_COLS
                  or c.startswith("w_"))
    with get_conn() as conn:
        raw = [dict(r) for r in conn.execute(
            f"SELECT player_id, week, {', '.join(cols)} "
            "FROM player_weekly_advanced_metrics "
            "WHERE season = %s AND week BETWEEN %s AND %s",
            (int(season), int(week_from), int(week_to))).fetchall()]
    idx = _composite_players_index()
    by_pid: Dict[str, List[Dict[str, Any]]] = {}
    for r in raw:
        by_pid.setdefault(r["player_id"], []).append(r)
    out: List[Dict[str, Any]] = []
    team_num: Dict[str, float] = {}
    team_den: Dict[str, float] = {}
    for pid, wrows in by_pid.items():
        meta = idx.get(pid) or {}
        agg: Dict[str, Any] = {
            "player_id": pid,
            "position": meta.get("position"),
            "team": meta.get("team") or "",
            "weeks": len(wrows),
        }
        for total_col, wcol in _ADV_WEEKLY_TOTAL_METRICS.items():
            agg[total_col] = sum(float(r[wcol]) for r in wrows
                                 if r.get(wcol) is not None)
        for spec in COMPOSITE_SPECS.values():
            for leg, wcol in spec["range_weights"].items():
                pairs = [(float(r[leg]), float(r[wcol])) for r in wrows
                         if r.get(leg) is not None and r.get(wcol)]
                if pairs:
                    agg[leg] = (sum(v * w for v, w in pairs)
                                / sum(w for _v, w in pairs))
        exp = sum(float(r["explosive_runs_10_plus"]) for r in wrows
                  if r.get("explosive_runs_10_plus") is not None)
        car = agg.get("total_carries") or 0.0
        if car > 0 and any(r.get("explosive_runs_10_plus") is not None
                           for r in wrows):
            agg["explosive_run_rate"] = exp / car * 100.0
        bw = [(float(r["breakaway_percentage"]), float(r["w_rush_yards"]))
              for r in wrows
              if r.get("breakaway_percentage") is not None
              and r.get("w_rush_yards")]
        if bw:
            agg["breakaway_percentage"] = (sum(v * w for v, w in bw)
                                            / sum(w for _v, w in bw))
        epa_pairs = [(float(r["rushing_epa_per_att"]), float(r["w_carries"]))
                     for r in wrows
                     if r.get("rushing_epa_per_att") is not None
                     and r.get("w_carries")]
        if epa_pairs:
            agg["rushing_epa_per_att"] = (sum(v * w for v, w in epa_pairs)
                                           / sum(w for _v, w in epa_pairs))
        team = agg["team"]
        if team and car > 0 and agg.get("rushing_epa_per_att") is not None:
            team_num[team] = (team_num.get(team, 0.0)
                              + agg["rushing_epa_per_att"] * car)
            team_den[team] = team_den.get(team, 0.0) + car
        out.append(agg)
    team_epa = {t: team_num[t] / team_den[t]
                for t in team_num if team_den.get(t)}
    for agg in out:
        if agg.get("team") in team_epa:
            agg["team_rush_epa_per_att"] = team_epa[agg["team"]]
    try:
        sep = _avg_sep_scores_for_range(int(season), int(week_from),
                                        int(week_to))
    except Exception:
        sep = {}
    for agg in out:
        s = sep.get(agg["player_id"])
        if s is not None:
            agg["ngs_avg_sep_score"] = s
    return out


def get_composite_range_leaderboard(
    metric: str,
    season: int,
    week_from: int,
    week_to: int,
    position: Optional[str] = None,
    limit: int = 100,
    min_vol: Optional[int] = None,
) -> List[Dict[str, Any]]:
    spec = COMPOSITE_SPECS[metric]
    rows = _composite_range_rows(int(season), int(week_from), int(week_to))
    idx = _composite_players_index()
    n_weeks = max(1, int(week_to) - int(week_from) + 1)
    gate = spec["range_gate_per_4wk"] * n_weeks / 4.0
    vol_col = spec["vol_col"]
    out: List[Dict[str, Any]] = []
    for pos in spec["positions"]:
        if position and pos != position:
            continue
        pool = [r for r in rows if r.get("position") == pos]
        scores = _composite_score_pool(pool, spec, gate,
                                       _COMPOSITE_RANGE_SHRINK_K)
        row_by_pid = {r["player_id"]: r for r in pool}
        for pid, score in scores.items():
            r = row_by_pid[pid]
            meta = idx.get(pid) or {}
            vol = int(float(r[vol_col]))
            if min_vol and vol < int(min_vol):
                continue
            out.append({
                "player_id": pid,
                "name": meta.get("name") or "Unknown",
                "team": meta.get("team") or "",
                "position": pos,
                "value": score,
                "games": int(r["weeks"]),
                "vol": vol,
                "weeks": int(r["weeks"]),
                "rec": int(float(r["total_receptions"]))
                       if vol_col == "total_targets"
                       and r.get("total_receptions") is not None else None,
                "tgt": vol if vol_col == "total_targets" else None,
                "car": vol if vol_col == "total_carries" else None,
                "att": vol if vol_col == "total_pass_att" else None,
                "db": None,
                "season": int(season),
            })
    out.sort(key=lambda r: r["value"], reverse=True)
    return out[: int(limit)] if limit else out


def get_metric_leaderboard(
    metric: str,
    position: Optional[str] = None,
    limit: int = 500,
    season: Optional[int] = None,
    min_vol: Optional[int] = None,
    combine: bool = False,
) -> List[Dict[str, Any]]:
    """Players ranked by a single advanced metric.

    `metric` must be a key of LEADERBOARD_METRICS. When `season` is given the
    snapshot for that season is used; otherwise the latest snapshot with data for
    this metric is used. `min_vol` filters by the metric's natural volume stat
    (e.g. targets for catch rate, carries for YPC, attempts for completion %) so
    small-sample players with degenerate rates don't crowd the leaderboard. Rows
    with a NULL volume count are kept since older snapshots predate the columns.
    When `season` is several years, default is one row per player-season;
    `combine=True` collapses those years into one row per player.
    Returns [{player_id, name, team, position, value, games}].
    """
    if metric not in LEADERBOARD_METRICS:
        return []
    # Comma-separated or list of years → one row per player-season (or combined).
    if not isinstance(season, int) and season is not None:
        years = parse_season_list(season)
        if len(years) > 1:
            return _drop_unresolved_rows(_multi_season_leaderboard(
                metric, position=position, limit=limit, seasons=years,
                min_vol=min_vol, combine=bool(combine),
            ))
        season = years[0] if years else None
    # Value metrics (VORP/WAR) are computed in Python, not from a DB column.
    if metric in VALUE_METRICS:
        return _drop_unresolved_rows(_stamp_season(
            get_value_leaderboard(metric, position=position, limit=limit, season=season),
            season,
        ))
    # Situational usage metrics (RB goalline / short-yardage / etc. shares)
    # are computed in Python from nflverse play-by-play, not from a DB column.
    if metric in SITUATIONAL_METRICS:
        return _drop_unresolved_rows(_stamp_season(
            get_situational_leaderboard(
                metric, position=position, limit=limit, season=season),
            season,
        ))
    # Breakout Score is a Python composite of three component leaderboards.
    if metric == "breakout_trend_score":
        return _drop_unresolved_rows(_stamp_season(
            get_breakout_trend_leaderboard(
                position=position, season=season, min_vol=min_vol, limit=limit),
            season,
        ))
    # Avg Sep Score is a Python percentile of ngs_avg_separation over the
    # qualified same-position pool, not a DB column.
    if metric == "ngs_avg_sep_score":
        return _drop_unresolved_rows(_stamp_season(
            get_sep_score_leaderboard(
                position=position, season=season, min_vol=min_vol, limit=limit),
            season,
        ))
    # Composite efficiency scores are Python z-score composites over the
    # coalesced season pool, not DB columns.
    if metric in COMPOSITE_SPECS:
        return _drop_unresolved_rows(_stamp_season(
            get_composite_leaderboard(
                metric, season, position=position, min_vol=min_vol,
                limit=limit),
            season,
        ))
    if metric in _ADV_WEEKLY_DERIVED_METRICS:
        _derived_rows = get_adv_weekly_range_leaderboard(
            metric, position=position, season=season, min_vol=min_vol, limit=limit,
        )
        if season is None:
            # The weekly path resolved the unscoped call to the latest
            # season; stamp it so callers (the /metrics SSR snapshot) can
            # label the rows with the season they actually cover.
            season = _latest_weekly_advanced_season()
        return _drop_unresolved_rows(_stamp_season(_derived_rows, season))
    # ppr_pts / ppr_pts_per_game / pts_per_snap have no column in
    # player_advanced_metrics — the fantasy points live in
    # player_weekly_metrics. In season mode (no week range) aggregate the
    # full season from the weekly table instead of querying a non-existent
    # column, which 500s (UndefinedColumn) in Postgres.
    if metric in _SEASON_FROM_WEEKLY:
        return _drop_unresolved_rows(_stamp_season(
            get_weekly_range_leaderboard(
                metric, position=position, season=season, min_vol=min_vol, limit=limit,
            ),
            season,
        ))
    pos = (position or "").upper().strip() or None
    _spec = LEADERBOARD_METRICS[metric]
    _computed_sql = _spec.get("computed_sql")
    _computed_null = _spec.get("computed_null")
    vol_spec = _spec.get("min_vol") or {}
    vol_col = vol_spec.get("col") or "games"

    # Daily cache (keyed on inputs; season=None resolves to "latest", stable per day).
    from datetime import date as _date
    _lb_today = _date.today().isoformat()
    _lb_key = (_lb_today, metric, pos, season, min_vol, limit)
    _lb_hit = _METRIC_LEADERBOARD_CACHE.get(_lb_key)
    if _lb_hit is not None:
        return _lb_hit

    with get_conn() as conn:
        # Pre-check which columns exist to avoid aborting the transaction on
        # a missing column reference. Fetch the table's full column list: the
        # computed-metric coalesce below needs to know about every component
        # column, not just the volume proxies.
        existing_cols = {
            r["column_name"]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name='player_advanced_metrics'",
            ).fetchall()
        }
        has_games = "games" in existing_cols
        has_vol_col = vol_col in existing_cols

        # Resolve season if not provided: use the latest season with metric data.
        # Computed metrics don't have a direct column, so fall back to games.
        if season is None:
            if _computed_sql:
                srow = conn.execute(
                    "SELECT season FROM player_advanced_metrics "
                    "WHERE games IS NOT NULL AND season IS NOT NULL "
                    "ORDER BY season DESC LIMIT 1"
                ).fetchone()
            else:
                srow = conn.execute(
                    f"SELECT season FROM player_advanced_metrics "
                    f"WHERE {metric} IS NOT NULL AND season IS NOT NULL "
                    f"ORDER BY season DESC LIMIT 1"
                ).fetchone()
            if not srow:
                return []
            season = int(srow["season"])

        # Volume join: coalesce the season-max vol count across all snapshot rows
        # so PFF-imported metrics (which land on a different as_of_date from the
        # computed volume totals) still see the correct carry/target/games count.
        season_for_vol = season
        use_vol_join = bool(has_vol_col and season_for_vol is not None)

        # Check whether this season has non-zero vol data for the vol column so
        # we know whether a NULL/0 count means "no data" vs "predates the column".
        season_has_vol = False
        if use_vol_join:
            chk = conn.execute(
                f"SELECT 1 FROM player_advanced_metrics "
                f"WHERE season = %s AND {vol_col} IS NOT NULL AND {vol_col} > 0 LIMIT 1",
                (season_for_vol,),
            ).fetchone()
            season_has_vol = chk is not None

        apply_vol = bool(season_has_vol and min_vol and min_vol > 0)

        gate = ""
        vol_join = ""
        params: list = []
        if use_vol_join:
            if vol_col == "games":
                # When gating by games, fall back to volume totals (carries + targets)
                # to avoid dropping players whose games column is NULL because the
                # snapshot was written before their season data was available.
                vol_join = (
                    " LEFT JOIN (SELECT player_id,"
                    " COALESCE(MAX(games),"
                    "   CASE WHEN COALESCE(MAX(total_carries),0)+COALESCE(MAX(total_targets),0)>0"
                    "   THEN 1 ELSE NULL END) AS vol"
                    " FROM player_advanced_metrics WHERE season = %s GROUP BY player_id) v"
                    " ON v.player_id = m.player_id"
                )
            else:
                vol_join = (
                    f" LEFT JOIN (SELECT player_id, MAX({vol_col}) AS vol "
                    "FROM player_advanced_metrics WHERE season = %s GROUP BY player_id) v "
                    "ON v.player_id = m.player_id"
                )
            params.append(season_for_vol)
        # Coalesced per-player season row (alias c). Snapshot rows are partial
        # by provider: the daily base row carries the volume totals while the
        # nflverse/PFF sync rows carry their own metric families, so a computed
        # metric whose components live on different rows is NULL on every
        # single physical row (e.g. passing_epa sits on the nflverse sync row,
        # total_pass_att on the base row). Resolve each component column — and
        # the efficiency gate's snap_share — as its latest non-null value
        # within the season (the same ARRAY_AGG pattern get_player_metric_ranks
        # uses for its snapshot CTE), then evaluate computed_sql and the snap
        # gate against that coalesced row instead of the physical row.
        _coal_cols: set = set()
        if _computed_sql:
            _coal_cols |= {
                c for c in re.findall(
                    r"\bm\.([A-Za-z_][A-Za-z0-9_]*)",
                    f"{_computed_sql} {_computed_null or ''}",
                )
                if c in existing_cols
            }
        if LEADERBOARD_METRICS[metric].get("efficiency") and "snap_share" in existing_cols:
            _coal_cols.add("snap_share")
        if _coal_cols and has_games:
            _coal_cols.add("games")
        coal_join = ""
        if _coal_cols:
            _coal_exprs = ", ".join(
                f"(ARRAY_AGG(cx.{c} ORDER BY cx.as_of_date DESC) "
                f"FILTER (WHERE cx.{c} IS NOT NULL))[1] AS {c}"
                for c in sorted(_coal_cols)
            )
            coal_join = (
                f" LEFT JOIN (SELECT player_id, {_coal_exprs} "
                "FROM player_advanced_metrics cx WHERE cx.season = %s "
                "GROUP BY cx.player_id) c ON c.player_id = m.player_id"
            )
            params.append(season)
            if _computed_sql:
                def _to_coal(mo):
                    return (
                        f"c.{mo.group(1)}"
                        if mo.group(1) in _coal_cols else mo.group(0)
                    )
                _computed_sql = re.sub(
                    r"\bm\.([A-Za-z_][A-Za-z0-9_]*)", _to_coal, _computed_sql)
                if _computed_null:
                    _computed_null = re.sub(
                        r"\bm\.([A-Za-z_][A-Za-z0-9_]*)", _to_coal, _computed_null)
        # Season filter always applied (required for correct DISTINCT ON results).
        gate += " AND m.season = %s"
        params.append(season)
        if metric in ("xfp_trend", "opportunity_trend"):
            # Trend columns are recomputed on every snapshot build, so only
            # the player's newest snapshot row may speak for them. When that
            # row stores NULL (no signal yet), the DISTINCT ON latest-non-null
            # pick below would resurrect an older row's stale value (rows
            # from the first build weeks stored a forced 0.0). Restrict
            # trend candidates to the player's max as_of_date for the season.
            #
            # The max must be taken over SNAPSHOT rows only, not over every
            # physical row. The provider sync writers store their rows
            # future-dated (sync_nflverse_metrics writes as_of_date =
            # {season+1}-03-01, sync_pff_advanced_metrics {season+1}-02-15)
            # so provider values win the coalesce, and those rows never
            # carry trend columns: a raw MAX(as_of_date) always lands on a
            # sync row, whose NULL trend then filters out every qualified
            # player. Snapshot rows are marked by a non-null games value:
            # the snapshot builder only includes players with games >= 1,
            # while neither sync writer ever sets games. The CURRENT_DATE
            # cap additionally keeps any future-dated row from speaking
            # for a season whose sync row is already in the past.
            _trend_max_where = (
                " WHERE cx.player_id = m.player_id AND cx.season = m.season"
                " AND cx.as_of_date <= CURRENT_DATE"
            )
            if has_games:
                _trend_max_where += " AND cx.games IS NOT NULL"
            gate += (
                " AND m.as_of_date = (SELECT MAX(cx.as_of_date)"
                " FROM player_advanced_metrics cx"
                + _trend_max_where + ")"
            )
        if pos:
            gate += " AND m.position = %s"
            params.append(pos)
        if LEADERBOARD_METRICS[metric].get("efficiency"):
            if "snap_share" in _coal_cols:
                # Gate on the player's coalesced (latest non-null) snap_share.
                # A per-row gate does not drop a player whose current row
                # fails: DISTINCT ON silently falls back to their most recent
                # passing (older) row and shows stale values.
                gate += " AND (c.snap_share IS NULL OR c.snap_share >= %s)"
            else:
                gate += " AND (m.snap_share IS NULL OR m.snap_share >= %s)"
            params.append(_MIN_SNAP_FOR_EFFICIENCY)
        if season_has_vol:
            # Always require vol > 0 when the season has vol data: hides players
            # with no recorded volume (null carries, null targets, etc.) even
            # when "Any" minimum is selected. Keeps "Any" clean of zero-vol rows.
            if apply_vol:
                gate += " AND v.vol IS NOT NULL AND v.vol >= %s"
                params.append(min_vol)
            else:
                gate += " AND v.vol IS NOT NULL AND v.vol > 0"
        params.append(limit)

        if has_games:
            if "games" in _coal_cols:
                games_col = (
                    "COALESCE(m.games, c.games, v.vol) AS games,"
                    if (use_vol_join and vol_col == "games")
                    else "COALESCE(m.games, c.games) AS games,"
                )
            else:
                games_col = (
                    "COALESCE(m.games, v.vol) AS games,"
                    if (use_vol_join and vol_col == "games") else "m.games AS games,"
                )
        else:
            games_col = ""
        has_specific_vol = vol_col != "games" and vol_col in existing_cols
        if has_specific_vol:
            if vol_col in _coal_cols:
                specific_vol_col = (
                    f"COALESCE(m.{vol_col}, c.{vol_col}, v.vol) AS vol,"
                    if use_vol_join else f"COALESCE(m.{vol_col}, c.{vol_col}) AS vol,"
                )
            elif use_vol_join:
                specific_vol_col = f"COALESCE(m.{vol_col}, v.vol) AS vol,"
            else:
                specific_vol_col = f"m.{vol_col} AS vol,"
        else:
            specific_vol_col = ""

        # Context volume columns returned on every row (rendered like the Games
        # column in the UI — a plain number, no bar). The frontend shows the
        # relevant ones for the primary metric's category (receptions/targets for
        # receiving, attempts/completions for passing, carries for rushing).
        _ctx_map = {
            "ctx_receptions": "total_receptions",
            "ctx_targets": "total_targets",
            "ctx_carries": "total_carries",
            "ctx_attempts": "total_pass_att",
            "ctx_snaps": "total_snaps",
            "ctx_touches": "total_touches",
        }
        # Advanced-provider values and basic volume totals may be written on
        # different snapshot dates. Resolve context counts across every snapshot
        # for this player-season; otherwise an EPA row can carry NULL here even
        # though its metric-specific volume join found the real total.
        _ctx_parts = [
            f"COALESCE(m.{col}, (SELECT MAX(cx.{col}) FROM player_advanced_metrics cx "
            f"WHERE cx.player_id=m.player_id AND cx.season=m.season)) AS {alias}"
            for alias, col in _ctx_map.items() if col in existing_cols
        ]
        if "total_pass_att" in existing_cols and "completion_pct" in existing_cols:
            _ctx_parts.append(
                "CASE WHEN COALESCE(m.total_pass_att, (SELECT MAX(cx.total_pass_att) FROM "
                "player_advanced_metrics cx WHERE cx.player_id=m.player_id AND cx.season=m.season)) IS NOT NULL "
                "AND m.completion_pct IS NOT NULL THEN ROUND(COALESCE(m.total_pass_att, "
                "(SELECT MAX(cx.total_pass_att) FROM player_advanced_metrics cx WHERE "
                "cx.player_id=m.player_id AND cx.season=m.season)) * m.completion_pct / 100.0) "
                "END AS ctx_completions")
        ctx_cols = (", ".join(_ctx_parts) + ", ") if _ctx_parts else ""

        # Computed metrics (per-game rates) use SQL expressions instead of columns.
        if _computed_sql:
            metric_value_expr = f"{_computed_sql} AS value"
            metric_where = _computed_null
        else:
            metric_value_expr = f"m.{metric} AS value"
            metric_where = f"m.{metric} IS NOT NULL"
        metric_order = "ASC" if _spec.get("lower_better") else "DESC"

        # DISTINCT ON picks each player's most recent non-null snapshot for this
        # metric within the season. This prevents the old single-max-date approach
        # from dropping players whose computed metric (e.g. yards_per_carry) was
        # written on a different date than the latest PFF sync.
        rows = conn.execute(
            f"""SELECT t.*
                FROM (
                    SELECT DISTINCT ON (m.player_id)
                        m.player_id, m.position, {games_col} {specific_vol_col} {ctx_cols}
                        {metric_value_expr}
                    FROM player_advanced_metrics m{vol_join}{coal_join}
                    WHERE {metric_where}{gate}
                    ORDER BY m.player_id, m.as_of_date DESC
                ) t
                ORDER BY t.value {metric_order} NULLS LAST LIMIT %s""",
            tuple(params),
        ).fetchall()

    try:
        from utils.utils import load_players_index
        idx = load_players_index() or {}
    except Exception:
        idx = {}

    def _player_age(meta: dict) -> Optional[int]:
        bday = meta.get("bDay") or meta.get("bday") or ""
        if not bday:
            return None
        try:
            from datetime import date as _date
            parts = str(bday).split("/")
            if len(parts) == 3:
                m_b, d_b, y_b = int(parts[0]), int(parts[1]), int(parts[2])
                born = _date(y_b, m_b, d_b)
                today = _date.today()
                return today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        except Exception:
            return None
        return None

    def _ctx_int(rd: dict, key: str):
        v = rd.get(key)
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    out: List[Dict[str, Any]] = []
    for r in rows:
        rd = dict(r)
        pid = str(rd["player_id"])
        meta = idx.get(pid) or {}
        games_val = (int(rd["games"]) if rd.get("games") is not None else None) if has_games else None
        # Use the metric-specific volume column when available; fall back to games.
        if has_specific_vol:
            vol_val = int(rd["vol"]) if rd.get("vol") is not None else None
        else:
            vol_val = games_val
        name = _resolved_leaderboard_name(meta)
        if name is None:
            continue
        out.append({
            "player_id": pid,
            "name": name,
            "team": meta.get("team") or "",
            "position": rd["position"],
            "headshot": meta.get("espnHeadshot") or "",
            "value": float(rd["value"]) if rd.get("value") is not None else None,
            "games": games_val,
            "vol": vol_val,
            "age": _player_age(meta),
            # Context volume (plain-number columns in the UI).
            "rec": _ctx_int(rd, "ctx_receptions"),
            "tgt": _ctx_int(rd, "ctx_targets"),
            "car": _ctx_int(rd, "ctx_carries"),
            "att": _ctx_int(rd, "ctx_attempts"),
            "cmp": _ctx_int(rd, "ctx_completions"),
            "snp": _ctx_int(rd, "ctx_snaps"),
            "tch": _ctx_int(rd, "ctx_touches"),
        })
    # Cache non-empty results only; evict stale-date entries to stay bounded.
    if out:
        _stamp_season(out, season)
        for _k in [k for k in _METRIC_LEADERBOARD_CACHE if k[0] != _lb_today]:
            _METRIC_LEADERBOARD_CACHE.pop(_k, None)
        _METRIC_LEADERBOARD_CACHE[_lb_key] = out
    return out


# Per-game metrics derived from season totals (not stored columns), so bar
# bounds for them are computed from total / games.
_PER_GAME_BOUNDS = {
    "carries_per_game": "total_carries",
    "targets_per_game": "total_targets",
    "receptions_per_game": "total_receptions",
    "touches_per_game": "total_touches",
    "rush_tds_per_game": "total_rush_tds",
    "rec_tds_per_game": "total_rec_tds",
    "pass_tds_per_game": "total_pass_tds",
    "total_tds_per_game": "total_tds",
    "rec_yards_per_game": "total_rec_yards",
    "rush_yards_per_game": "total_rush_yards",
    "scrimmage_yards_per_game": "scrimmage_yards",
    "ppr_pts_per_game": "ppr_pts",
}

# Season-total xFP columns that are not leaderboard metrics (no ranks UI) but
# still need position bounds so the player modal can scale their bars by the
# current season leader instead of a fixed end-of-season ceiling.
_BOUNDS_ONLY_METRICS = ("expected_ppr", "ppr_over_expected")


def _compute_position_bounds(srows: List[dict], games_min: int = 4) -> Dict[str, list]:
    """Per-metric bounds across the same games-qualified rank population.

    Used by the player/compare modals to scale each bar by the metric's actual
    value within its positional range — so a large lead at the top of the
    position shows a long bar and a real gap, while bunched values show small
    gaps (rank-based widths would flatten both to even steps).
    """
    bounds: Dict[str, list] = {}

    def _bnd(metric: str, val) -> None:
        if val is None:
            return
        try:
            v = float(val)
        except (TypeError, ValueError):
            return
        b = bounds.get(metric)
        if b is None:
            bounds[metric] = [v, v]
        else:
            if v < b[0]:
                b[0] = v
            if v > b[1]:
                b[1] = v

    for r in srows:
        g = r.get("games")
        # Match the rank snapshot's 4+ games qualification (NULL games = older
        # rows predating the column → treat as passing).
        if g is not None:
            try:
                if float(g) < games_min:
                    continue
            except (TypeError, ValueError):
                logging.getLogger(__name__).debug("suppressed exception", exc_info=True)
        # Stored metric columns that are also rankable/leaderboard metrics,
        # plus season-total xFP columns that only need bounds for bar scaling.
        for col, val in r.items():
            if col in LEADERBOARD_METRICS or col in _BOUNDS_ONLY_METRICS:
                _bnd(col, val)
        # Per-game derived metrics.
        try:
            gf = float(g) if g else 0.0
        except (TypeError, ValueError):
            gf = 0.0
        if gf > 0:
            for metric, total_col in _PER_GAME_BOUNDS.items():
                tv = r.get(total_col)
                if tv is not None:
                    _bnd(metric, float(tv) / gf)
    return bounds


def _rank_counts(all_ranks: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    """Per-metric count of qualified (ranked) players, used as the denominator
    for converting a rank into a positional percentile on the client (so bar
    widths reflect 'how good vs. position' rather than an arbitrary value scale).
    """
    counts: Dict[str, int] = {}
    for pranks in all_ranks.values():
        for metric in pranks:
            counts[metric] = counts.get(metric, 0) + 1
    return counts


def get_player_metric_ranks(player_id: str, season: Optional[int] = None) -> Dict[str, Any]:
    """
    Return position-relative volume ranks for one player in a given season.
    Ranks each volume metric (total carries, targets, TDs, per-game rates, etc.)
    using SQL window functions across all players at the same position.
    Returns {position, season, ranks: {metric_key: rank}}.
    Empty dict when the player has no data or the season has no volume records.

    Results are cached daily at the position level: the first request for any
    player in a given (position, season) computes ranks for the whole position
    and stores them; subsequent requests for any player in that group are instant.
    """
    from datetime import date as _date
    _today = _date.today().isoformat()

    with get_conn() as conn:
        row = conn.execute(
            "SELECT position, season FROM player_advanced_metrics "
            "WHERE player_id = %s AND season IS NOT NULL "
            "ORDER BY as_of_date DESC LIMIT 1",
            (player_id,)
        ).fetchone()
        if not row:
            return {}
        position = row["position"]
        if season is None:
            season = int(row["season"])

        from utils.season_qualification import qualification_policy
        _policy = qualification_policy(int(season))
        _games_min = _policy.games_min
        _pass_min = _policy.minimum("total_pass_att", 50)
        _carry_min = _policy.minimum("total_carries", 20)
        _target_min = _policy.minimum("total_targets", 15)
        _rec_min = _policy.minimum("total_receptions", 10)

        # Cache hit: return this player's slice of the cached position ranks.
        _cache_key = (_today, position, season, tuple(_policy.completed_weeks),
                      _games_min, _pass_min, _carry_min, _target_min, _rec_min)
        _cached_all = _POSITION_RANKS_CACHE.get(_cache_key)
        if _cached_all is None:
            # Shared store (Redis via player_details_store, fail-soft):
            # the position-wide window-function computation is identical
            # for every viewer, but the in-process cache dies with every
            # worker recycle (1 worker, --max-requests 1000-2000), so a
            # sibling worker's computation is reused when present. The
            # key is date-scoped like the in-process one, so a shared
            # entry can never outlive its day; the store TTL below only
            # bounds storage.
            try:
                from dashboard_services import player_details_store as _pd_store
                _shared = _pd_store.get_json("mr", _cache_key, 86400)
                if _shared is not None and isinstance(
                        _shared.get("payload"), dict):
                    _sp = _shared["payload"]
                    if isinstance(_sp.get("ranks"), dict):
                        _cached_all = _sp["ranks"]
                        _POSITION_RANKS_CACHE[_cache_key] = _cached_all
                        if isinstance(_sp.get("bounds"), dict):
                            _POSITION_BOUNDS_CACHE[_cache_key] = _sp["bounds"]
            except Exception:
                logging.getLogger(__name__).debug(
                    "metric-ranks shared cache read failed", exc_info=True)
        if _cached_all is not None:
            from utils.season_qualification import player_qualification_note
            _pnote, _pprov = player_qualification_note(
                str(player_id), int(season),
                fallback_note=_policy.note(),
                fallback_provisional=_policy.provisional)
            return {"position": position, "season": season,
                    "ranks": _cached_all.get(str(player_id), {}),
                    "counts": _rank_counts(_cached_all),
                    "bounds": _POSITION_BOUNDS_CACHE.get(_cache_key, {}),
                    "qualification": {"games_min": _games_min,
                        "completed_rounds": len(_policy.completed_weeks),
                        "provisional": _pprov, "note": _pnote}}

        try:
            result = conn.execute(f"""
                WITH snapshot AS (
                    SELECT player_id,
                        MAX(total_carries) AS total_carries,
                        MAX(total_targets) AS total_targets,
                        MAX(total_receptions) AS total_receptions,
                        MAX(total_touches) AS total_touches,
                        MAX(total_rush_tds) AS total_rush_tds,
                        MAX(total_rec_tds) AS total_rec_tds,
                        MAX(total_pass_tds) AS total_pass_tds,
                        MAX(total_tds) AS total_tds,
                        MAX(total_pass_att) AS total_pass_att,
                        MAX(games) AS games,
                        (ARRAY_AGG(role_score ORDER BY as_of_date DESC) FILTER (WHERE role_score IS NOT NULL))[1] AS role_score,
                        (ARRAY_AGG(snap_share ORDER BY as_of_date DESC) FILTER (WHERE snap_share IS NOT NULL))[1] AS snap_share,
                        (ARRAY_AGG(grades_offense ORDER BY as_of_date DESC) FILTER (WHERE grades_offense IS NOT NULL))[1] AS grades_offense,
                        (ARRAY_AGG(pff_passing_grade ORDER BY as_of_date DESC) FILTER (WHERE pff_passing_grade IS NOT NULL))[1] AS pff_passing_grade,
                        (ARRAY_AGG(big_time_throw_rate ORDER BY as_of_date DESC) FILTER (WHERE big_time_throw_rate IS NOT NULL))[1] AS big_time_throw_rate,
                        (ARRAY_AGG(adjusted_completion_rate ORDER BY as_of_date DESC) FILTER (WHERE adjusted_completion_rate IS NOT NULL))[1] AS adjusted_completion_rate,
                        (ARRAY_AGG(nfl_passer_rating ORDER BY as_of_date DESC) FILTER (WHERE nfl_passer_rating IS NOT NULL))[1] AS nfl_passer_rating,
                        (ARRAY_AGG(yards_per_attempt ORDER BY as_of_date DESC) FILTER (WHERE yards_per_attempt IS NOT NULL))[1] AS yards_per_attempt,
                        (ARRAY_AGG(completion_pct ORDER BY as_of_date DESC) FILTER (WHERE completion_pct IS NOT NULL))[1] AS completion_pct,
                        (ARRAY_AGG(td_rate ORDER BY as_of_date DESC) FILTER (WHERE td_rate IS NOT NULL))[1] AS td_rate,
                        (ARRAY_AGG(int_rate ORDER BY as_of_date DESC) FILTER (WHERE int_rate IS NOT NULL))[1] AS int_rate,
                        (ARRAY_AGG(pressure_to_sack_rate ORDER BY as_of_date DESC) FILTER (WHERE pressure_to_sack_rate IS NOT NULL))[1] AS pressure_to_sack_rate,
                        (ARRAY_AGG(passing_epa ORDER BY as_of_date DESC) FILTER (WHERE passing_epa IS NOT NULL))[1] AS passing_epa,
                        (ARRAY_AGG(epa_per_play ORDER BY as_of_date DESC) FILTER (WHERE epa_per_play IS NOT NULL))[1] AS epa_per_play,
                        (ARRAY_AGG(cpoe ORDER BY as_of_date DESC) FILTER (WHERE cpoe IS NOT NULL))[1] AS cpoe,
                        (ARRAY_AGG(success_rate ORDER BY as_of_date DESC) FILTER (WHERE success_rate IS NOT NULL))[1] AS success_rate,
                        (ARRAY_AGG(sack_rate ORDER BY as_of_date DESC) FILTER (WHERE sack_rate IS NOT NULL))[1] AS sack_rate,
                        (ARRAY_AGG(pff_rushing_grade ORDER BY as_of_date DESC) FILTER (WHERE pff_rushing_grade IS NOT NULL))[1] AS pff_rushing_grade,
                        (ARRAY_AGG(yards_per_carry ORDER BY as_of_date DESC) FILTER (WHERE yards_per_carry IS NOT NULL))[1] AS yards_per_carry,
                        (ARRAY_AGG(yards_per_touch ORDER BY as_of_date DESC) FILTER (WHERE yards_per_touch IS NOT NULL))[1] AS yards_per_touch,
                        (ARRAY_AGG(rush_td_rate ORDER BY as_of_date DESC) FILTER (WHERE rush_td_rate IS NOT NULL))[1] AS rush_td_rate,
                        (ARRAY_AGG(elusive_rating ORDER BY as_of_date DESC) FILTER (WHERE elusive_rating IS NOT NULL))[1] AS elusive_rating,
                        (ARRAY_AGG(breakaway_percentage ORDER BY as_of_date DESC) FILTER (WHERE breakaway_percentage IS NOT NULL))[1] AS breakaway_percentage,
                        MAX(explosive_runs_10_plus) AS explosive_runs_10_plus,
                        (ARRAY_AGG(rushing_epa ORDER BY as_of_date DESC) FILTER (WHERE rushing_epa IS NOT NULL))[1] AS rushing_epa,
                        (ARRAY_AGG(ngs_rush_yards_over_expected_per_att ORDER BY as_of_date DESC) FILTER (WHERE ngs_rush_yards_over_expected_per_att IS NOT NULL))[1] AS ngs_rush_yards_over_expected_per_att,
                        (ARRAY_AGG(opportunity_share ORDER BY as_of_date DESC) FILTER (WHERE opportunity_share IS NOT NULL))[1] AS opportunity_share,
                        (ARRAY_AGG(catch_rate ORDER BY as_of_date DESC) FILTER (WHERE catch_rate IS NOT NULL))[1] AS catch_rate,
                        MAX(avoided_tackles) AS avoided_tackles,
                        (ARRAY_AGG(yprr ORDER BY as_of_date DESC) FILTER (WHERE yprr IS NOT NULL))[1] AS yprr,
                        (ARRAY_AGG(yards_per_target ORDER BY as_of_date DESC) FILTER (WHERE yards_per_target IS NOT NULL))[1] AS yards_per_target,
                        (ARRAY_AGG(yards_per_reception ORDER BY as_of_date DESC) FILTER (WHERE yards_per_reception IS NOT NULL))[1] AS yards_per_reception,
                        (ARRAY_AGG(yards_after_catch_per_reception ORDER BY as_of_date DESC) FILTER (WHERE yards_after_catch_per_reception IS NOT NULL))[1] AS yards_after_catch_per_reception,
                        (ARRAY_AGG(avg_depth_of_target ORDER BY as_of_date DESC) FILTER (WHERE avg_depth_of_target IS NOT NULL))[1] AS avg_depth_of_target,
                        (ARRAY_AGG(target_share ORDER BY as_of_date DESC) FILTER (WHERE target_share IS NOT NULL))[1] AS target_share,
                        (ARRAY_AGG(air_yards_per_game ORDER BY as_of_date DESC) FILTER (WHERE air_yards_per_game IS NOT NULL))[1] AS air_yards_per_game,
                        (ARRAY_AGG(air_yards_share ORDER BY as_of_date DESC) FILTER (WHERE air_yards_share IS NOT NULL))[1] AS air_yards_share,
                        (ARRAY_AGG(target_quality_score ORDER BY as_of_date DESC) FILTER (WHERE target_quality_score IS NOT NULL))[1] AS target_quality_score,
                        (ARRAY_AGG(contested_catch_rate ORDER BY as_of_date DESC) FILTER (WHERE contested_catch_rate IS NOT NULL))[1] AS contested_catch_rate,
                        (ARRAY_AGG(drop_rate ORDER BY as_of_date DESC) FILTER (WHERE drop_rate IS NOT NULL))[1] AS drop_rate,
                        (ARRAY_AGG(uncatchable_tgt_rate ORDER BY as_of_date DESC) FILTER (WHERE uncatchable_tgt_rate IS NOT NULL))[1] AS uncatchable_tgt_rate,
                        (ARRAY_AGG(red_zone_usage ORDER BY as_of_date DESC) FILTER (WHERE red_zone_usage IS NOT NULL))[1] AS red_zone_usage,
                        (ARRAY_AGG(receiving_epa ORDER BY as_of_date DESC) FILTER (WHERE receiving_epa IS NOT NULL))[1] AS receiving_epa,
                        (ARRAY_AGG(ngs_avg_separation ORDER BY as_of_date DESC) FILTER (WHERE ngs_avg_separation IS NOT NULL))[1] AS ngs_avg_separation,
                        (ARRAY_AGG(ngs_avg_cushion ORDER BY as_of_date DESC) FILTER (WHERE ngs_avg_cushion IS NOT NULL))[1] AS ngs_avg_cushion,
                        (ARRAY_AGG(ngs_avg_yac_above_expectation ORDER BY as_of_date DESC) FILTER (WHERE ngs_avg_yac_above_expectation IS NOT NULL))[1] AS ngs_avg_yac_above_expectation,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_carries)::float / MAX(games)    END AS carries_pg,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_targets)::float / MAX(games)    END AS targets_pg,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_receptions)::float / MAX(games) END AS recs_pg,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_touches)::float / MAX(games)    END AS touches_pg,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_rush_tds)::float / MAX(games)   END AS rush_tds_pg,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_rec_tds)::float / MAX(games)    END AS rec_tds_pg,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_pass_tds)::float / MAX(games)   END AS pass_tds_pg,
                        CASE WHEN MAX(games) > 0 THEN MAX(total_tds)::float / MAX(games)        END AS total_tds_pg
                    FROM player_advanced_metrics
                    WHERE season = %s AND position = %s
                    GROUP BY player_id
                    HAVING COALESCE(
                        MAX(games),
                        CASE WHEN COALESCE(MAX(total_carries),0)+COALESCE(MAX(total_targets),0) > 0
                             THEN 1 END
                    ) >= {_games_min}
                ),
                r AS (
                    SELECT player_id,
                        -- Volume totals: no extra minimum beyond 4+ games
                        CASE WHEN total_carries    IS NOT NULL THEN RANK() OVER (PARTITION BY (total_carries    IS NULL) ORDER BY total_carries    DESC) ELSE NULL END AS total_carries,
                        CASE WHEN total_targets    IS NOT NULL THEN RANK() OVER (PARTITION BY (total_targets    IS NULL) ORDER BY total_targets    DESC) ELSE NULL END AS total_targets,
                        CASE WHEN total_receptions IS NOT NULL THEN RANK() OVER (PARTITION BY (total_receptions IS NULL) ORDER BY total_receptions DESC) ELSE NULL END AS total_receptions,
                        CASE WHEN total_touches    IS NOT NULL THEN RANK() OVER (PARTITION BY (total_touches    IS NULL) ORDER BY total_touches    DESC) ELSE NULL END AS total_touches,
                        CASE WHEN total_rush_tds   IS NOT NULL THEN RANK() OVER (PARTITION BY (total_rush_tds   IS NULL) ORDER BY total_rush_tds   DESC) ELSE NULL END AS total_rush_tds,
                        CASE WHEN total_rec_tds    IS NOT NULL THEN RANK() OVER (PARTITION BY (total_rec_tds    IS NULL) ORDER BY total_rec_tds    DESC) ELSE NULL END AS total_rec_tds,
                        CASE WHEN total_pass_tds   IS NOT NULL THEN RANK() OVER (PARTITION BY (total_pass_tds   IS NULL) ORDER BY total_pass_tds   DESC) ELSE NULL END AS total_pass_tds,
                        CASE WHEN total_tds        IS NOT NULL THEN RANK() OVER (PARTITION BY (total_tds        IS NULL) ORDER BY total_tds        DESC) ELSE NULL END AS total_tds,
                        CASE WHEN carries_pg       IS NOT NULL THEN RANK() OVER (PARTITION BY (carries_pg       IS NULL) ORDER BY carries_pg       DESC) ELSE NULL END AS carries_per_game,
                        CASE WHEN targets_pg       IS NOT NULL THEN RANK() OVER (PARTITION BY (targets_pg       IS NULL) ORDER BY targets_pg       DESC) ELSE NULL END AS targets_per_game,
                        CASE WHEN recs_pg          IS NOT NULL THEN RANK() OVER (PARTITION BY (recs_pg          IS NULL) ORDER BY recs_pg          DESC) ELSE NULL END AS receptions_per_game,
                        CASE WHEN touches_pg       IS NOT NULL THEN RANK() OVER (PARTITION BY (touches_pg       IS NULL) ORDER BY touches_pg       DESC) ELSE NULL END AS touches_per_game,
                        CASE WHEN rush_tds_pg      IS NOT NULL THEN RANK() OVER (PARTITION BY (rush_tds_pg      IS NULL) ORDER BY rush_tds_pg      DESC) ELSE NULL END AS rush_tds_per_game,
                        CASE WHEN rec_tds_pg       IS NOT NULL THEN RANK() OVER (PARTITION BY (rec_tds_pg       IS NULL) ORDER BY rec_tds_pg       DESC) ELSE NULL END AS rec_tds_per_game,
                        CASE WHEN pass_tds_pg      IS NOT NULL THEN RANK() OVER (PARTITION BY (pass_tds_pg      IS NULL) ORDER BY pass_tds_pg      DESC) ELSE NULL END AS pass_tds_per_game,
                        CASE WHEN total_tds_pg     IS NOT NULL THEN RANK() OVER (PARTITION BY (total_tds_pg     IS NULL) ORDER BY total_tds_pg     DESC) ELSE NULL END AS total_tds_per_game,
                        CASE WHEN role_score       IS NOT NULL THEN RANK() OVER (PARTITION BY (role_score       IS NULL) ORDER BY role_score       DESC) ELSE NULL END AS role_score,
                        CASE WHEN snap_share       IS NOT NULL THEN RANK() OVER (PARTITION BY (snap_share       IS NULL) ORDER BY snap_share       DESC) ELSE NULL END AS snap_share,
                        CASE WHEN grades_offense   IS NOT NULL THEN RANK() OVER (PARTITION BY (grades_offense   IS NULL) ORDER BY grades_offense   DESC) ELSE NULL END AS grades_offense,
                        CASE WHEN opportunity_share IS NOT NULL THEN RANK() OVER (PARTITION BY (opportunity_share IS NULL) ORDER BY opportunity_share DESC) ELSE NULL END AS opportunity_share,
                        CASE WHEN red_zone_usage   IS NOT NULL THEN RANK() OVER (PARTITION BY (red_zone_usage   IS NULL) ORDER BY red_zone_usage   DESC) ELSE NULL END AS red_zone_usage,
                        -- QB passing metrics: require 50+ pass attempts
                        CASE WHEN pff_passing_grade IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (pff_passing_grade IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY pff_passing_grade DESC)
                             ELSE NULL END AS pff_passing_grade,
                        CASE WHEN big_time_throw_rate IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (big_time_throw_rate IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY big_time_throw_rate DESC)
                             ELSE NULL END AS big_time_throw_rate,
                        CASE WHEN adjusted_completion_rate IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (adjusted_completion_rate IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY adjusted_completion_rate DESC)
                             ELSE NULL END AS adjusted_completion_rate,
                        CASE WHEN nfl_passer_rating IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (nfl_passer_rating IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY nfl_passer_rating DESC)
                             ELSE NULL END AS nfl_passer_rating,
                        CASE WHEN yards_per_attempt IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (yards_per_attempt IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY yards_per_attempt DESC)
                             ELSE NULL END AS yards_per_attempt,
                        CASE WHEN completion_pct IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (completion_pct IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY completion_pct DESC)
                             ELSE NULL END AS completion_pct,
                        CASE WHEN td_rate IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (td_rate IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY td_rate DESC)
                             ELSE NULL END AS td_rate,
                        CASE WHEN int_rate IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (int_rate IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY int_rate ASC)
                             ELSE NULL END AS int_rate,
                        CASE WHEN pressure_to_sack_rate IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (pressure_to_sack_rate IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY pressure_to_sack_rate ASC)
                             ELSE NULL END AS pressure_to_sack_rate,
                        CASE WHEN passing_epa IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (passing_epa IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY passing_epa DESC)
                             ELSE NULL END AS passing_epa,
                        CASE WHEN epa_per_play IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (epa_per_play IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY epa_per_play DESC)
                             ELSE NULL END AS epa_per_play,
                        CASE WHEN cpoe IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (cpoe IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY cpoe DESC)
                             ELSE NULL END AS cpoe,
                        CASE WHEN success_rate IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (success_rate IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY success_rate DESC)
                             ELSE NULL END AS success_rate,
                        CASE WHEN sack_rate IS NOT NULL AND COALESCE(total_pass_att,0) >= {_pass_min}
                             THEN RANK() OVER (PARTITION BY (sack_rate IS NULL OR COALESCE(total_pass_att,0) < {_pass_min}) ORDER BY sack_rate ASC)
                             ELSE NULL END AS sack_rate,
                        -- RB rushing metrics: require 20+ carries
                        CASE WHEN pff_rushing_grade IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (pff_rushing_grade IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY pff_rushing_grade DESC)
                             ELSE NULL END AS pff_rushing_grade,
                        CASE WHEN yards_per_carry IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (yards_per_carry IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY yards_per_carry DESC)
                             ELSE NULL END AS yards_per_carry,
                        CASE WHEN rush_td_rate IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (rush_td_rate IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY rush_td_rate DESC)
                             ELSE NULL END AS rush_td_rate,
                        CASE WHEN elusive_rating IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (elusive_rating IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY elusive_rating DESC)
                             ELSE NULL END AS elusive_rating,
                        CASE WHEN breakaway_percentage IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (breakaway_percentage IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY breakaway_percentage DESC)
                             ELSE NULL END AS breakaway_percentage,
                        CASE WHEN explosive_runs_10_plus IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (explosive_runs_10_plus IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY explosive_runs_10_plus DESC)
                             ELSE NULL END AS explosive_runs_10_plus,
                        CASE WHEN avoided_tackles IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (avoided_tackles IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY avoided_tackles DESC)
                             ELSE NULL END AS avoided_tackles,
                        CASE WHEN rushing_epa IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (rushing_epa IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY rushing_epa DESC)
                             ELSE NULL END AS rushing_epa,
                        CASE WHEN ngs_rush_yards_over_expected_per_att IS NOT NULL AND COALESCE(total_carries,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (ngs_rush_yards_over_expected_per_att IS NULL OR COALESCE(total_carries,0) < {_carry_min}) ORDER BY ngs_rush_yards_over_expected_per_att DESC)
                             ELSE NULL END AS ngs_rush_yards_over_expected_per_att,
                        -- Touch-based metric: require 20+ touches
                        CASE WHEN yards_per_touch IS NOT NULL AND COALESCE(total_touches,0) >= {_carry_min}
                             THEN RANK() OVER (PARTITION BY (yards_per_touch IS NULL OR COALESCE(total_touches,0) < {_carry_min}) ORDER BY yards_per_touch DESC)
                             ELSE NULL END AS yards_per_touch,
                        -- Receiving/route metrics: require 15+ targets
                        CASE WHEN catch_rate IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (catch_rate IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY catch_rate DESC)
                             ELSE NULL END AS catch_rate,
                        CASE WHEN yprr IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (yprr IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY yprr DESC)
                             ELSE NULL END AS yprr,
                        CASE WHEN yards_per_target IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (yards_per_target IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY yards_per_target DESC)
                             ELSE NULL END AS yards_per_target,
                        CASE WHEN yards_per_reception IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (yards_per_reception IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY yards_per_reception DESC)
                             ELSE NULL END AS yards_per_reception,
                        CASE WHEN yards_after_catch_per_reception IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (yards_after_catch_per_reception IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY yards_after_catch_per_reception DESC)
                             ELSE NULL END AS yards_after_catch_per_reception,
                        CASE WHEN avg_depth_of_target IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (avg_depth_of_target IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY avg_depth_of_target DESC)
                             ELSE NULL END AS avg_depth_of_target,
                        CASE WHEN target_share IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (target_share IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY target_share DESC)
                             ELSE NULL END AS target_share,
                        CASE WHEN air_yards_per_game IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (air_yards_per_game IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY air_yards_per_game DESC)
                             ELSE NULL END AS air_yards_per_game,
                        CASE WHEN air_yards_share IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (air_yards_share IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY air_yards_share DESC)
                             ELSE NULL END AS air_yards_share,
                        CASE WHEN target_quality_score IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (target_quality_score IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY target_quality_score DESC)
                             ELSE NULL END AS target_quality_score,
                        CASE WHEN contested_catch_rate IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (contested_catch_rate IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY contested_catch_rate DESC)
                             ELSE NULL END AS contested_catch_rate,
                        CASE WHEN drop_rate IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (drop_rate IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY drop_rate ASC)
                             ELSE NULL END AS drop_rate,
                        CASE WHEN uncatchable_tgt_rate IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (uncatchable_tgt_rate IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY uncatchable_tgt_rate ASC)
                             ELSE NULL END AS uncatchable_tgt_rate,
                        CASE WHEN receiving_epa IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (receiving_epa IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY receiving_epa DESC)
                             ELSE NULL END AS receiving_epa,
                        CASE WHEN ngs_avg_separation IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (ngs_avg_separation IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY ngs_avg_separation DESC)
                             ELSE NULL END AS ngs_avg_separation,
                        CASE WHEN ngs_avg_cushion IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (ngs_avg_cushion IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY ngs_avg_cushion DESC)
                             ELSE NULL END AS ngs_avg_cushion,
                        CASE WHEN ngs_avg_yac_above_expectation IS NOT NULL AND COALESCE(total_targets,0) >= {_target_min}
                             THEN RANK() OVER (PARTITION BY (ngs_avg_yac_above_expectation IS NULL OR COALESCE(total_targets,0) < {_target_min}) ORDER BY ngs_avg_yac_above_expectation DESC)
                             ELSE NULL END AS ngs_avg_yac_above_expectation
                    FROM snapshot
                )
                SELECT * FROM r
            """, (season, position)).fetchall()
        except Exception:
            return {"position": position, "season": season, "ranks": {}}

        # Build all_ranks: {player_id: {metric: rank_int}} for every player in position.
        all_ranks: Dict[str, Dict[str, int]] = {}
        for _row in result:
            _d = dict(_row)
            _pid = str(_d.pop("player_id"))
            all_ranks[_pid] = {k: int(v) for k, v in _d.items() if v is not None}

        # Supplement: rank the secondary season metrics the window query above
        # doesn't cover (alignment rates, scramble rate, route/red-zone volume,
        # fantasy-per-touch). Computes ranks for ALL players so the position cache
        # is fully populated in one pass.
        srows: List[dict] = []
        try:
            _SUPP_GATES = {
                "scramble_rate":      ("total_pass_att", 50),
                "avoided_tackles_per_carry": ("total_carries", 20),
                "fpts_per_carry":     ("total_carries", 20),
                "fpts_per_target":    ("total_targets", 15),
                "ngs_avg_time_to_throw": ("total_pass_att", 50),
                "ngs_aggressiveness": ("total_pass_att", 50),
                "ngs_avg_completed_air_yards": ("total_pass_att", 50),
                "ngs_avg_air_yards_to_sticks": ("total_pass_att", 50),
                "qb_hit_rate": ("total_pass_att", 50),
                "explosive_pass_rate": ("total_pass_att", 50),
                "play_action_rate": ("total_pass_att", 50),
                "play_action_epa": ("total_pass_att", 50),
                "blitz_rate_faced": ("total_pass_att", 50),
                "epa_vs_blitz": ("total_pass_att", 50),
                "ngs_percent_attempts_gte_eight_defenders": ("total_carries", 20),
                "rushing_success_rate": ("total_carries", 20),
                "rushing_epa_per_att": ("total_carries", 20),
                "epa_vs_stacked_box": ("total_carries", 20),
                "ngs_avg_sep_score": ("total_targets", 15),
                "rushing_efficiency_score": ("total_carries", 100),
                "rb_creation_score": ("total_carries", 100),
                "rb_blocking_context": ("total_carries", 100),
                "passing_efficiency_score": ("total_pass_att", 200),
                "receiving_efficiency_score": ("total_targets", 50),
                "receiving_success_rate": ("total_targets", 15),
                "receiving_epa_per_target": ("total_targets", 15),
                "explosive_run_rate": ("total_carries", 20),
                "targets_per_snap": ("total_targets", 15),
                "touches_per_snap": ("total_touches", 40),
                "td_rate_per_opp": ("total_touches", 40),
                "pts_per_snap": ("total_snaps", 100),
                "yards_per_snap": ("total_snaps", 100),
                "first_down_rate": ("total_touches", 40),
                "rz_opp_share": ("games", 4),
                "rz_target_share": ("games", 4),
                # Modal tiles the window query above never ranked: alignment
                # rates, pass-block rate, season YAC total, and WOPR (a stored
                # column, but absent from the SQL rank list). All are physical
                # columns on the merged snapshot rows, so they rank here.
                "slot_rate": ("total_targets", 15),
                "wide_rate": ("total_targets", 15),
                "inline_rate": ("total_targets", 15),
                "pass_block_rate": ("games", 4),
                "yards_after_catch": ("total_receptions", 10),
                "wopr": ("games", 4),
                "yards_per_team_pass_att": ("games", 4),
                "weighted_target_share": ("games", 4),
                "boom_rate": ("games", 4),
                "bust_rate": ("games", 4),
                "fp_cv": ("games", 4),
                "xfp_trend": ("games", 4),
                "opportunity_trend": ("games", 4),
            }
            # A season can have complementary rows written by the base usage,
            # NGS/FTN and optional premium importers. Coalesce newest-first per
            # column instead of selecting only the newest physical row, which
            # silently dropped metrics written by an older provider snapshot.
            _raw_rows = [dict(r) for r in conn.execute(
                "SELECT * FROM player_advanced_metrics "
                "WHERE season = %s AND position = %s "
                "ORDER BY player_id, as_of_date DESC",
                (season, position),
            ).fetchall()]
            _merged_rows: Dict[str, dict] = {}
            # Trend authority date per player: the newest SNAPSHOT row's
            # date. Provider sync rows are future-dated ({season+1}-03-01 /
            # {season+1}-02-15) and never carry trend columns or a games
            # value, so the newest physical row can never speak for trends.
            # Rows arrive ordered as_of_date DESC, so the first row with a
            # non-null games value that is not future-dated is the newest
            # snapshot row (the snapshot builder only writes players with
            # games >= 1; neither sync writer ever sets games).
            _trend_today = _date.today().isoformat()
            _trend_date = {}
            for _row in _raw_rows:
                _pid = str(_row.get("player_id"))
                if _pid not in _trend_date and _row.get("games") is not None:
                    _asof = str(_row.get("as_of_date") or "")[:10]
                    if _asof and _asof <= _trend_today:
                        _trend_date[_pid] = _row.get("as_of_date")
                if _pid not in _merged_rows:
                    _merged_rows[_pid] = dict(_row)
                    continue
                _merged = _merged_rows[_pid]
                for _key, _value in _row.items():
                    if _merged.get(_key) is None and _value is not None:
                        # Trend columns are recomputed on every build: only
                        # the player's trend authority row (newest snapshot
                        # row, see above) may fill them. An older row would
                        # resurrect a stale value (e.g. the forced
                        # early-season 0.0) over the current row's
                        # deliberate NULL.
                        if _key in ("xfp_trend", "opportunity_trend") \
                                and _row.get("as_of_date") != _trend_date.get(_pid):
                            continue
                        _merged[_key] = _value
            srows = list(_merged_rows.values())

            # Materialize computed leaderboard metrics for the rank cache. They
            # are SQL expressions on the main leaderboard and therefore are not
            # physical columns in player_advanced_metrics.
            for _row in srows:
                _games = _safe(_row.get("games"))
                _targets = _safe(_row.get("total_targets"))
                _recs = _safe(_row.get("total_receptions"))
                _rec_tds = _safe(_row.get("total_rec_tds"))
                _ypr = _safe(_row.get("yards_per_reception"))
                _carries = _safe(_row.get("total_carries"))
                if _targets > 0 and _row.get("yards_per_reception") is not None:
                    _row["fpts_per_target"] = (
                        _recs + (_ypr * _recs * 0.1) + (_rec_tds * 6.0)
                    ) / _targets
                if _carries > 0 and _row.get("avoided_tackles") is not None:
                    _row["avoided_tackles_per_carry"] = _safe(_row.get("avoided_tackles")) / _carries
                _touches = _safe(_row.get("total_touches"))
                _snaps = _safe(_row.get("total_snaps"))
                if _carries > 0 and _row.get("explosive_runs_10_plus") is not None:
                    _row["explosive_run_rate"] = _safe(_row.get("explosive_runs_10_plus")) / _carries
                if _snaps > 0 and _targets > 0:
                    _row["targets_per_snap"] = _targets / _snaps
                if _snaps > 0 and _touches > 0:
                    _row["touches_per_snap"] = _touches / _snaps
                if _touches > 0 and _row.get("total_tds") is not None:
                    _row["td_rate_per_opp"] = _safe(_row.get("total_tds")) / _touches
                if _snaps > 0 and _row.get("ppr_pts") is not None:
                    _row["pts_per_snap"] = _safe(_row.get("ppr_pts")) / _snaps
                _has_rush_yards = (_row.get("yards_per_carry") is not None
                                   and _row.get("total_carries") is not None)
                _has_rec_yards = (_row.get("yards_per_reception") is not None
                                  and _row.get("total_receptions") is not None)
                if _snaps > 0 and (_has_rush_yards or _has_rec_yards):
                    _rush_yards = (_safe(_row.get("yards_per_carry")) * _carries
                                   if _has_rush_yards else 0.0)
                    _rec_yards = (_ypr * _recs) if _has_rec_yards else 0.0
                    _row["yards_per_snap"] = (_rush_yards + _rec_yards) / _snaps
                _opps = _targets + _carries
                if _opps > 0 and _row.get("total_first_downs") is not None:
                    _row["first_down_rate"] = (
                        _safe(_row.get("total_first_downs")) / _opps)
            # Avg Sep Score: percentile of ngs_avg_separation within this
            # position's qualified pool (srows are this position only, and
            # the gate matches _sep_scores_from_pool's season definition).
            _sep_gate = _policy.minimum("total_targets", 15)
            _sep_pairs: List[Tuple[str, float]] = []
            for _row in srows:
                _sv = _row.get("ngs_avg_separation")
                _tg = _row.get("total_targets")
                if _sv is None or _tg is None:
                    continue
                try:
                    if float(_tg) < _sep_gate:
                        continue
                    _sep_pairs.append((str(_row["player_id"]), float(_sv)))
                except (TypeError, ValueError):
                    continue
            _sep_scores = _sep_percentile_map(_sep_pairs)
            for _row in srows:
                _sc = _sep_scores.get(str(_row["player_id"]))
                if _sc is not None:
                    _row["ngs_avg_sep_score"] = _sc
            # Composite efficiency scores: materialize this position's
            # scores onto the coalesced rows so they rank like stored
            # metrics. The pool computation applies its own gates, so the
            # _SUPP_GATES entries below are only volume floors.
            try:
                _comp = _composite_scores_for_season(int(season))
            except Exception:
                _comp = {}
            for _metric, _scores in _comp.items():
                for _row in srows:
                    _s = _scores.get(str(_row["player_id"]))
                    if _s is not None:
                        _row[_metric] = _s
            for metric, (gate_col, gate_min) in _SUPP_GATES.items():
                gate_min = _policy.minimum(gate_col, gate_min)
                if not srows or not any(r.get(metric) is not None for r in srows):
                    continue
                lower_better = bool(LEADERBOARD_METRICS.get(metric, {}).get("lower_better"))
                vals: Dict[str, float] = {}
                for r in srows:
                    v = r.get(metric)
                    if v is None:
                        continue
                    g = r.get(gate_col)
                    if gate_col == "games":
                        # games may be NULL on older rows; treat NULL as passing.
                        if g is not None and float(g) < gate_min:
                            continue
                    elif g is None or float(g) < gate_min:
                        continue
                    vals[str(r["player_id"])] = float(v)
                # Compute rank for every qualifying player (RANK semantics: ties share rank).
                for _pid, _val in vals.items():
                    if metric not in all_ranks.get(_pid, {}):
                        _better = (sum(1 for x in vals.values() if x < _val) if lower_better
                                   else sum(1 for x in vals.values() if x > _val))
                        all_ranks.setdefault(_pid, {})[metric] = _better + 1
        except Exception:
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

        # Per-metric value bounds [min, max] across qualified players, so the
        # client can scale bars by the metric's actual value within its
        # positional range (real magnitude gaps preserved). Derived from the
        # same DISTINCT-on-player snapshot used for the supplement ranks.
        bounds = _compute_position_bounds(srows, _games_min)

        # Store in position caches and evict stale dates.
        _POSITION_RANKS_CACHE[_cache_key] = all_ranks
        _POSITION_BOUNDS_CACHE[_cache_key] = bounds
        for _k in [k for k in _POSITION_RANKS_CACHE if k[0] != _today]:
            _POSITION_RANKS_CACHE.pop(_k, None)
        for _k in [k for k in _POSITION_BOUNDS_CACHE if k[0] != _today]:
            _POSITION_BOUNDS_CACHE.pop(_k, None)
        # Mirror to the shared store so a worker recycle does not
        # re-pay the position-wide computation (fail-soft; the store
        # skips payloads over its size cap).
        try:
            from dashboard_services import player_details_store as _pd_store
            import time as _time
            _pd_store.set_json("mr", _cache_key,
                               {"ranks": all_ranks, "bounds": bounds},
                               _time.time(), 86400)
        except Exception:
            logging.getLogger(__name__).debug(
                "metric-ranks shared cache write failed", exc_info=True)

        from utils.season_qualification import player_qualification_note
        _pnote, _pprov = player_qualification_note(
            str(player_id), int(season),
            fallback_note=_policy.note(),
            fallback_provisional=_policy.provisional)
        return {"position": position, "season": season,
                "ranks": all_ranks.get(str(player_id), {}),
                "counts": _rank_counts(all_ranks),
                "bounds": bounds, "qualification": {
                    "games_min": _games_min, "completed_rounds": len(_policy.completed_weeks),
                    "provisional": _pprov, "note": _pnote}}


def get_player_weekly_metric_ranks(
    player_id: str, season: int, week_start: int, week_end: int,
    weeks: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Position-relative ranks for one player over a week range.

    Mirrors get_player_metric_ranks but ranks the *weekly-capable* metrics
    aggregated over [week_start, week_end]: usage metrics from
    player_weekly_metrics and NGS/EPA/FTN metrics from
    player_weekly_advanced_metrics (totals summed, rates volume-weighted — the
    same aggregation the week-range modal/leaderboard use). A player is ranked
    among all players at the same position with a non-null value for the metric
    in the range; ties share a rank. Returns
    {position, season, week_start, week_end, ranks: {metric_key: rank}}.

    ``weeks`` (a non-contiguous week set) wins over the range bounds: the
    identical aggregation and qualification gate run over exactly those
    weeks, and the result carries the set back as ``weeks``.
    """
    lo, hi = (week_start, week_end) if week_start <= week_end else (week_end, week_start)
    weeks = _normalize_week_set(weeks)
    _week_set = weeks  # the usage loop below rebinds the name `weeks`
    if weeks:
        lo, hi = weeks[0], weeks[-1]
    _wk_sql, _wk_params = _week_filter_sql("week", weeks, lo, hi)
    from utils.season_qualification import qualification_policy
    _policy = qualification_policy(
        int(season), week_start=int(lo), week_end=int(hi), weeks=weeks)
    init_weekly_advanced_metrics_db()
    target = str(player_id)

    # Resolve the player's position for this range (usage table, then adv table).
    position = None
    with get_conn() as conn:
        for tbl in ("player_weekly_metrics", "player_weekly_advanced_metrics"):
            prow = conn.execute(
                f"SELECT position FROM {tbl} "
                f"WHERE player_id = %s AND season = %s AND {_wk_sql} "
                "AND position IS NOT NULL ORDER BY week DESC LIMIT 1",
                (target, int(season), *_wk_params),
            ).fetchone()
            if prow and prow["position"]:
                position = prow["position"]
                break
    if not position:
        _empty = {"position": None, "season": season,
                  "week_start": lo, "week_end": hi, "ranks": {}}
        if _week_set:
            _empty["weeks"] = _week_set
        return _empty

    # value_by_metric[metric][player_id] = aggregated value over the range.
    value_by_metric: Dict[str, Dict[str, float]] = {}

    def _record(metric: str, pid: str, val: Optional[float]) -> None:
        if val is None:
            return
        value_by_metric.setdefault(metric, {})[str(pid)] = float(val)

    # ── Usage metrics (player_weekly_metrics) ────────────────────────────────
    with get_conn() as conn:
        usage_rows = conn.execute(
            "SELECT player_id, COUNT(*) AS weeks, "
            "SUM(targets) AS targets, SUM(receptions) AS receptions, "
            "SUM(rec_yards) AS rec_yards, SUM(carries) AS carries, "
            "SUM(rush_yards) AS rush_yards, SUM(touches) AS touches, "
            "SUM(ppr_pts) AS ppr_pts, AVG(snap_pct) AS snap_pct, "
            "AVG(target_share) AS target_share "
            "FROM player_weekly_metrics "
            f"WHERE season = %s AND {_wk_sql} AND position = %s "
            "GROUP BY player_id",
            (int(season), *_wk_params, position),
        ).fetchall()

    for r in usage_rows:
        d = dict(r)
        pid = d["player_id"]
        weeks = float(d["weeks"]) if d["weeks"] else 0.0
        tg = float(d["targets"] or 0); rc = float(d["receptions"] or 0)
        ry = float(d["rec_yards"] or 0); ca = float(d["carries"] or 0)
        rch = float(d["rush_yards"] or 0); to = float(d["touches"] or 0)
        pp = float(d["ppr_pts"] or 0)
        # Rates (match the week-range modal aggregation).
        if d["snap_pct"] is not None:
            _record("snap_share", pid, float(d["snap_pct"]) / 100.0)
        if d["target_share"] is not None:
            _record("target_share", pid, float(d["target_share"]) / 100.0)
        if tg > 0:
            _record("yards_per_target", pid, ry / tg)
            _record("catch_rate", pid, rc / tg)
        if rc > 0:
            _record("yards_per_reception", pid, ry / rc)
        if ca > 0:
            _record("yards_per_carry", pid, rch / ca)
        if to > 0:
            _record("yards_per_touch", pid, (ry + rch) / to)
        # Volume totals + per-game.
        if tg:
            _record("total_targets", pid, tg)
            if weeks: _record("targets_per_game", pid, tg / weeks)
        if rc:
            _record("total_receptions", pid, rc)
            if weeks: _record("receptions_per_game", pid, rc / weeks)
        if ry:
            _record("total_rec_yards", pid, ry)
            if weeks: _record("rec_yards_per_game", pid, ry / weeks)
        if ca:
            _record("total_carries", pid, ca)
            if weeks: _record("carries_per_game", pid, ca / weeks)
        if rch:
            _record("total_rush_yards", pid, rch)
            if weeks: _record("rush_yards_per_game", pid, rch / weeks)
        if to:
            _record("total_touches", pid, to)
            if weeks: _record("touches_per_game", pid, to / weeks)
        if pp:
            _record("ppr_pts", pid, pp)
            if weeks: _record("ppr_pts_per_game", pid, pp / weeks)

    # ── Advanced metrics (player_weekly_advanced_metrics) ────────────────────
    adv_keys: List[str] = []
    select_exprs: List[str] = ["player_id"]
    for m in WEEKLY_ADV_METRIC_COLS:
        agg = _adv_weekly_agg_sql(m)
        if not agg:
            continue
        value_sql, _ = agg
        select_exprs.append(f"{value_sql} AS {m}")
        adv_keys.append(m)
    if adv_keys:
        with get_conn() as conn:
            adv_rows = conn.execute(
                "SELECT " + ", ".join(select_exprs) +
                " FROM player_weekly_advanced_metrics "
                f"WHERE season = %s AND {_wk_sql} AND position = %s "
                "GROUP BY player_id",
                (int(season), *_wk_params, position),
            ).fetchall()
        for r in adv_rows:
            d = dict(r)
            pid = d["player_id"]
            for m in adv_keys:
                if d.get(m) is not None:
                    _record(m, pid, float(d[m]))

    # Created Sep is retired as a display metric: never rank it.
    value_by_metric.pop("ngs_created_separation", None)

    # Avg Sep Score over this range: percentile of the range-aggregated
    # separation among same-position players whose range targets clear
    # the (range-scaled) qualification gate. Recorded as a value so the
    # rank/bounds passes below cover it like any other metric.
    _sep_vals = value_by_metric.get("ngs_avg_separation") or {}
    _tgt_vals = value_by_metric.get("total_targets") or {}
    if _sep_vals:
        _sep_gate = _policy.minimum("total_targets", 15)
        _sep_pairs = [
            (pid, v) for pid, v in _sep_vals.items()
            if _tgt_vals.get(pid) is not None and _tgt_vals[pid] >= _sep_gate
        ]
        for _pid, _score in _sep_percentile_map(_sep_pairs).items():
            _record("ngs_avg_sep_score", _pid, _score)

    # ── Rank the target player within each metric ────────────────────────────
    ranks: Dict[str, int] = {}
    counts: Dict[str, int] = {}
    for metric, vals in value_by_metric.items():
        if target not in vals:
            continue
        my = vals[target]
        lower_better = bool(LEADERBOARD_METRICS.get(metric, {}).get("lower_better"))
        if lower_better:
            better = sum(1 for v in vals.values() if v < my)
        else:
            better = sum(1 for v in vals.values() if v > my)
        ranks[metric] = better + 1
        counts[metric] = len(vals)

    # Per-metric value bounds over the same week-range population, for
    # magnitude-preserving bar scaling on the client.
    bounds: Dict[str, list] = {}
    for metric, vals in value_by_metric.items():
        if vals:
            vs = list(vals.values())
            bounds[metric] = [min(vs), max(vs)]

    from utils.season_qualification import player_qualification_note
    _pnote, _pprov = player_qualification_note(
        str(player_id), int(season),
        fallback_note=_policy.note(),
        fallback_provisional=_policy.provisional)
    _out = {"position": position, "season": season,
            "week_start": lo, "week_end": hi, "ranks": ranks, "counts": counts,
            "bounds": bounds, "qualification": {
                "games_min": _policy.games_min,
                "completed_rounds": len(_policy.completed_weeks),
                "provisional": _pprov, "note": _pnote}}
    if _week_set:
        _out["weeks"] = _week_set
    return _out


def get_top_role_players(position: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Get players with highest role scores (usage + efficiency).

    Args:
        position: Filter by position (QB/RB/WR/TE) or None for all
        limit: Max number of players to return

    Returns:
        List of player metrics sorted by role_score descending
    """
    with get_conn() as conn:
        # Get latest date with metrics
        latest = conn.execute("""
            SELECT MAX(as_of_date) as max_date
            FROM player_advanced_metrics
        """).fetchone()

        if not latest or not latest["max_date"]:
            return []

        latest_date = latest["max_date"]

        if position:
            rows = conn.execute("""
                SELECT * FROM player_advanced_metrics
                WHERE as_of_date = %s AND position = %s
                ORDER BY role_score DESC NULLS LAST
                LIMIT %s
            """, (latest_date, position, limit)).fetchall()
        else:
            rows = conn.execute("""
                SELECT * FROM player_advanced_metrics
                WHERE as_of_date = %s
                ORDER BY role_score DESC NULLS LAST
                LIMIT %s
            """, (latest_date, limit)).fetchall()

        return [dict(row) for row in rows]


def get_year_over_year_metrics(conn, player_id: str, current_dt: "datetime") -> Optional[Dict[str, float]]:
    """
    Get metrics from the same point in the previous season for year-over-year comparison.
    Captures second-year leaps and depth chart changes (WR2 → WR1).

    Args:
        conn: Database connection
        player_id: Sleeper player ID
        current_dt: Current date as datetime object

    Returns:
        Dict with snap_share and opportunity_share from last year, or None
    """
    from datetime import timedelta

    # Look back approximately 1 year (365 days)
    # Use a window of +/- 30 days to handle season timing variations
    last_year_target = current_dt - timedelta(days=365)
    window_start = last_year_target - timedelta(days=30)
    window_end = last_year_target + timedelta(days=30)

    try:
        # Find closest metrics from previous season within window
        row = conn.execute("""
            SELECT
                snap_share,
                opportunity_share,
                as_of_date,
                ABS(EXTRACT(EPOCH FROM (as_of_date::date - %s::date))) as days_diff
            FROM player_advanced_metrics
            WHERE player_id = %s
              AND as_of_date BETWEEN %s AND %s
            ORDER BY days_diff ASC
            LIMIT 1
        """, (
            last_year_target.strftime("%Y-%m-%d"),
            player_id,
            window_start.strftime("%Y-%m-%d"),
            window_end.strftime("%Y-%m-%d")
        )).fetchone()

        if row:
            return {
                "snap_share": row["snap_share"],
                "opportunity_share": row["opportunity_share"],
                "as_of_date": row["as_of_date"]
            }

    except Exception as e:
        # Silently fail - YoY comparison is optional enhancement
        pass

    return None


def detect_breakout_candidates_legacy(
        lookback_days: int = 14,
        min_games: int = 2,
        age_threshold: float = 26.0,
) -> List[Dict[str, Any]]:
    """
    LEGACY: Detect breakout candidates using multi-factor analysis.

    This is the original implementation. New code should use the unified breakout engine
    via detect_breakout_candidates() which wraps the BreakoutEngine.

    Factors considered:
    1. Short-term usage increase (snap %, opportunity share vs 14 days ago)
    2. Efficiency improvements (role score, yards per touch)
    3. Value momentum (from player_value_history)
    4. Age (younger players weighted higher)
    5. Year-over-year opportunity increase (captures depth chart promotions)
    6. Second-year player bonus (sophomore breakouts)

    Scoring breakdown:
    - Snap share increase (14d): 0-25 pts
    - Opportunity share increase (14d): 0-30 pts
    - Role score improvement: 0-25 pts
    - Efficiency gains: 0-20 pts
    - Red zone usage increase: 0-15 pts
    - Youth bonus (<26 yrs): 0-15 pts
    - YoY snap increase: 0-20 pts (NEW - captures WR2→WR1 scenarios)
    - YoY opportunity increase: 0-25 pts (NEW - captures expanded roles)
    - Second-year bonus: 10 pts (NEW - sophomore leap)

    Threshold: 30+ points required to qualify

    Args:
        lookback_days: Days to look back for trend comparison
        min_games: Minimum games played to qualify
        age_threshold: Max age for "young breakout" bonus

    Returns:
        List of breakout candidates with composite scores
    """
    from datetime import datetime, timedelta
    from utils.utils import load_players_index

    players_index = load_players_index() or {}

    with get_conn() as conn:
        # Get latest date
        latest = conn.execute("""
            SELECT MAX(as_of_date) as max_date
            FROM player_advanced_metrics
        """).fetchone()

        if not latest or not latest["max_date"]:
            return []

        latest_date = latest["max_date"]
        latest_dt = datetime.strptime(str(latest_date), "%Y-%m-%d")
        lookback_dt = latest_dt - timedelta(days=lookback_days)
        lookback_date = lookback_dt.strftime("%Y-%m-%d")

        # Get current and historical metrics for all players
        current_metrics = conn.execute("""
            SELECT
                player_id,
                position,
                snap_share,
                opportunity_share,
                role_score,
                yards_per_target,
                yards_per_carry,
                yards_per_touch,
                red_zone_usage
            FROM player_advanced_metrics
            WHERE as_of_date = %s
        """, (latest_date,)).fetchall()

        breakouts = []

        for current in current_metrics:
            player_id = current["player_id"]
            position = current["position"]

            # Get previous metrics for comparison
            previous = conn.execute("""
                SELECT
                    snap_share,
                    opportunity_share,
                    role_score,
                    yards_per_target,
                    yards_per_carry,
                    yards_per_touch,
                    red_zone_usage
                FROM player_advanced_metrics
                WHERE player_id = %s
                  AND as_of_date >= %s
                  AND as_of_date < %s
                ORDER BY as_of_date DESC
                LIMIT 1
            """, (player_id, lookback_date, latest_date)).fetchone()

            if not previous:
                continue

            # Get player metadata
            player_meta = players_index.get(str(player_id), {})
            age = player_meta.get("age")
            name = player_meta.get("name", "Unknown")

            # Calculate breakout score components
            score_components = []

            # 1. Snap share increase (0-25 points)
            curr_snaps = current["snap_share"] or 0
            prev_snaps = previous["snap_share"] or 0
            if prev_snaps > 0:
                snap_increase = ((curr_snaps - prev_snaps) / prev_snaps) * 100
                if snap_increase > 20:  # 20%+ increase
                    score_components.append(("snap_increase", min(snap_increase, 100) * 0.25))

            # 2. Opportunity share increase (0-30 points)
            curr_opp = current["opportunity_share"] or 0
            prev_opp = previous["opportunity_share"] or 0
            if prev_opp > 0 and curr_opp > prev_opp:
                opp_increase = ((curr_opp - prev_opp) / prev_opp) * 100
                if opp_increase > 15:  # 15%+ increase
                    score_components.append(("opportunity_increase", min(opp_increase, 150) * 0.2))

            # 3. Role score improvement (0-25 points)
            curr_role = current["role_score"] or 0
            prev_role = previous["role_score"] or 0
            if prev_role > 0 and curr_role > prev_role:
                role_improvement = ((curr_role - prev_role) / prev_role) * 100
                if role_improvement > 10:  # 10%+ improvement
                    score_components.append(("role_improvement", min(role_improvement, 100) * 0.25))

            # 4. Efficiency gains (0-20 points)
            efficiency_score = 0
            if position in ("WR", "TE", "RB"):
                curr_ypt = current["yards_per_target"] or 0
                prev_ypt = previous["yards_per_target"] or 0
                if prev_ypt > 0 and curr_ypt > prev_ypt:
                    ypt_gain = ((curr_ypt - prev_ypt) / prev_ypt) * 100
                    if ypt_gain > 15:
                        efficiency_score += min(ypt_gain, 50) * 0.2

            if position == "RB":
                curr_ypc = current["yards_per_carry"] or 0
                prev_ypc = previous["yards_per_carry"] or 0
                if prev_ypc > 0 and curr_ypc > prev_ypc:
                    ypc_gain = ((curr_ypc - prev_ypc) / prev_ypc) * 100
                    if ypc_gain > 15:
                        efficiency_score += min(ypc_gain, 50) * 0.2

            if efficiency_score > 0:
                score_components.append(("efficiency_gains", efficiency_score))

            # 5. Red zone usage increase (0-15 points)
            curr_rz = current["red_zone_usage"] or 0
            prev_rz = previous["red_zone_usage"] or 0
            if curr_rz > prev_rz and prev_rz > 0:
                rz_increase = ((curr_rz - prev_rz) / prev_rz) * 100
                if rz_increase > 20:
                    score_components.append(("red_zone_increase", min(rz_increase, 150) * 0.1))

            # 6. Age bonus (0-15 points for players under age threshold)
            age_bonus = 0
            if age and age < age_threshold:
                # Younger = higher bonus (max 15 points for 21 year olds)
                age_bonus = (age_threshold - age) * 3
                score_components.append(("youth_bonus", min(age_bonus, 15)))

            # 7. Year-over-year opportunity increase (0-25 points)
            # Captures second-year leaps and depth chart promotions
            yoy_metrics = get_year_over_year_metrics(conn, player_id, latest_dt)
            if yoy_metrics:
                prev_year_snaps = yoy_metrics.get("snap_share") or 0
                prev_year_opp = yoy_metrics.get("opportunity_share") or 0

                # YoY snap share increase
                if prev_year_snaps > 0 and curr_snaps > prev_year_snaps:
                    yoy_snap_increase = ((curr_snaps - prev_year_snaps) / prev_year_snaps) * 100
                    if yoy_snap_increase > 30:  # 30%+ YoY increase
                        score_components.append(("yoy_snap_increase", min(yoy_snap_increase * 0.15, 20)))

                # YoY opportunity share increase (higher weight)
                if prev_year_opp > 0 and curr_opp > prev_year_opp:
                    yoy_opp_increase = ((curr_opp - prev_year_opp) / prev_year_opp) * 100
                    if yoy_opp_increase > 25:  # 25%+ YoY increase
                        score_components.append(("yoy_opportunity_increase", min(yoy_opp_increase * 0.2, 25)))

            # 8. Second-year player bonus (0-10 points)
            # Players in year 2 are prime breakout candidates
            years_exp = player_meta.get("years_exp")
            if years_exp == 1:
                score_components.append(("second_year_bonus", 10))

            # Calculate total breakout score
            total_score = sum(score for _, score in score_components)

            # Only include players with score > 30 (significant breakout signals)
            if total_score >= 30:
                # Get value change for context
                value_delta = get_value_delta_for_player(player_id, lookback_days)

                breakouts.append({
                    "player_id": player_id,
                    "name": name,
                    "position": position,
                    "age": age,
                    "breakout_score": round(total_score, 1),
                    "score_components": {k: round(v, 1) for k, v in score_components},
                    "current_role_score": current["role_score"],
                    "previous_role_score": previous["role_score"],
                    "snap_share": curr_snaps,
                    "opportunity_share": curr_opp,
                    "value_delta": value_delta,
                })

        # Sort by breakout score descending
        breakouts.sort(key=lambda x: x["breakout_score"], reverse=True)

        return breakouts


def detect_breakout_candidates(
        lookback_days: int = 14,
        min_games: int = 2,
        age_threshold: float = 26.0,
        use_unified_engine: bool = True
) -> List[Dict[str, Any]]:
    """
    Detect in-season breakout candidates.

    This function now uses the unified breakout engine by default, which provides
    year-round scoring with phase-based weighting and explainability.

    Args:
        lookback_days: Days to look back for trend comparison
        min_games: Minimum games played
        age_threshold: Age threshold for youth bonus
        use_unified_engine: Use new unified engine (default True) vs legacy

    Returns:
        List of breakout candidates sorted by score
    """
    if not use_unified_engine:
        # Use legacy implementation
        return detect_breakout_candidates_legacy(lookback_days, min_games, age_threshold)

    # Use unified breakout engine
    try:
        from data_building.breakout_engine import BreakoutEngine
        from utils.utils import load_players_index, load_model_value_table
        from datetime import datetime, date

        # Get current season
        nfl_state = get_nfl_state() or {}
        current_season = int(nfl_state.get("season") or datetime.now().year)

        players_index = load_players_index() or {}
        value_table = load_model_value_table() or []

        # Build values lookup
        values_by_id = {str(p.get("id")): p for p in value_table}

        # Get top 600 players by value
        sorted_values = sorted(value_table, key=lambda x: x.get("value", 0), reverse=True)
        top_player_ids = set(str(p.get("id")) for p in sorted_values[:600])

        # Build player list for engine
        player_list = []
        for player_id in top_player_ids:
            player_meta = players_index.get(player_id, {})
            player_value = values_by_id.get(player_id, {})

            position = player_meta.get("pos") or player_value.get("position")
            if not position:
                continue

            player_list.append({
                'player_id': player_id,
                'player_name': player_meta.get("name") or player_meta.get("full_name"),
                'team': player_meta.get("team"),
                'position': position,
                'age': player_value.get("age"),
                'years_exp': player_meta.get("years_exp", 0)
            })

        # Initialize engine for in-season. Live Sleeper feed lets an injured
        # starter ahead on the depth chart boost a candidate's breakout (same
        # signal as waiver targets); best-effort, unchanged if unavailable.
        try:
            from dashboard_services.api import get_nfl_players
            _full_players = get_nfl_players() or {}
        except Exception:
            _full_players = {}
        engine = BreakoutEngine(season=current_season, as_of_date=date.today(), full_players=_full_players)

        # Calculate scores
        candidates = engine.calculate_breakout_scores(player_list, min_score=30)

        # Convert to legacy format for compatibility
        results = []
        for cand in candidates:
            player_value = values_by_id.get(cand.player_id, {})

            results.append({
                "player_id": cand.player_id,
                "name": cand.player_name,
                "team": cand.team,
                "position": cand.position,
                "age": player_value.get("age"),
                "years_exp": player_value.get("years_exp"),
                "value": player_value.get("value", 0),
                "breakout_score": cand.breakout_opportunity_score,
                "score_components": {
                    "opportunity_opened": cand.opportunity_opened_score,
                    "competition_removed": cand.competition_removed_score,
                    "competition_added": cand.competition_added_penalty,
                    "team_environment": cand.team_environment_score,
                    "player_readiness": cand.player_readiness_score,
                    "role_trajectory": cand.role_trajectory_score,
                    "confidence": cand.confidence_score
                },
                "key_reasons": cand.key_reasons,
                "projected_role": cand.projected_role_tag,
                "directional_trend": cand.directional_trend,
                "phase": cand.phase
            })

        return results

    except Exception as e:
        print(f"[detect_breakout_candidates] Error using unified engine: {e}")
        print("[detect_breakout_candidates] Falling back to legacy implementation")
        import traceback
        traceback.print_exc()
        # Fallback to legacy
        return detect_breakout_candidates_legacy(lookback_days, min_games, age_threshold)


def get_value_delta_for_player(player_id: str, days: int) -> Optional[float]:
    """
    Get value change for a player over the last N days.

    Args:
        player_id: Sleeper player ID
        days: Number of days to look back

    Returns:
        Value change or None if not available
    """
    from datetime import datetime, timedelta

    with get_conn() as conn:
        # Get latest value
        latest = conn.execute("""
            SELECT value, as_of_date
            FROM player_value_history
            WHERE player_id = %s AND source = 'model'
            ORDER BY as_of_date DESC
            LIMIT 1
        """, (player_id,)).fetchone()

        if not latest:
            return None

        latest_date = latest["as_of_date"]
        latest_value = latest["value"] or 0

        # Get value from N days ago
        lookback_dt = datetime.strptime(str(latest_date), "%Y-%m-%d") - timedelta(days=days)
        lookback_date = lookback_dt.strftime("%Y-%m-%d")

        previous = conn.execute("""
            SELECT value
            FROM player_value_history
            WHERE player_id = %s
              AND source = 'model'
              AND as_of_date >= %s
              AND as_of_date < %s
            ORDER BY as_of_date DESC
            LIMIT 1
        """, (player_id, lookback_date, latest_date)).fetchone()

        if not previous:
            return None

        previous_value = previous["value"] or 0

        return latest_value - previous_value
