"""
Configuration constants for the unified breakout scoring engine.

Contains:
- Phase-based weights for component scores
- Scoring thresholds and scaling factors
- Position-specific constants
"""

from typing import Dict

# ==============================================================================
# PHASE-BASED WEIGHTING SYSTEM
# ==============================================================================
# Weights determine how much each component contributes to the aggregate score
# based on the current NFL calendar phase.

PHASE_WEIGHTS: Dict[str, Dict[str, float]] = {
    # Offseason weights derived from backtest Pearson r (2022+2023 avg vs actual ppg):
    #   confidence r≈+0.55, role_trajectory r≈+0.51, readiness r≈+0.32,
    #   competition_added r≈+0.04, opportunity_opened r≈−0.02,
    #   team_environment r≈−0.05, competition_removed r≈−0.07 (consistently negative)
    # competition_removed and team_environment are zeroed out — both show
    # negative empirical r and adding noise hurts ranking quality.
    # Freed weight (0.05 + 0.05 = 0.10) redistributed to confidence and role_trajectory.
    'offseason': {
        # Quality-led: trajectory + confidence + readiness are the strongest
        # breakout predictors (backtest AND scouting intuition agree — a real
        # breakout is a clearly-ascending talent). Opportunity is a booster, not
        # the driver, so a big opening alone can't promote a low-trajectory
        # player over an ascending one (e.g. keeps Egbuka ahead of McMillan).
        # PR6 rebalance: the aggregate must reward CHANGE (opportunity opened,
        # competition added) over incumbency. Confidence (data
        # availability) drops 0.33 -> 0.15 and stops absorbing freed weight;
        # team_environment stays 0.00 per its measured negative correlation.
        # Ablation audit 2026-12-30 (786 graded candidates, score seasons
        # 2018-2024, canonical labels): competition_removed's PR6 weight does
        # NOT earn itself. The weight sweep is monotone in both eras -- every
        # step down improves score AUC (combined 0.679 -> 0.693, recent
        # 0.751 -> 0.763 at weight 0) and both surfaced bands (>=60:
        # 57 calls @ .404 -> 71 @ .437). Players at/above the comp gate
        # (comp_removed >= 40) hit at 19.2% vs 31.9% below it. Zeroed, like
        # team_environment before it. The component is still computed and
        # still feeds the gates / absent-signal detection; only its weight
        # in the aggregate is removed. opportunity_opened was audited in the
        # same pass and KEEPS its 0.20: its sweep is monotone the other way
        # (zeroing costs -0.022/-0.025 AUC and dilutes both bands), and
        # opp >= 35 hits 36.4% vs 20.1% below the gate.
        'opportunity_opened': 0.20,
        'competition_removed': 0.00,   # Ablation 2026-12-30: anti-predictive at weight — zeroed
        'competition_added_penalty': 0.10,
        'team_environment': 0.00,      # Negative empirical r — zeroed out
        'player_readiness': 0.20,
        'role_trajectory': 0.25,
        'confidence': 0.15,
    },
    'post_free_agency': {
        'opportunity_opened': 0.15,
        'competition_removed': 0.08,
        'competition_added_penalty': 0.15,  # Higher - FA signings impact
        'team_environment': 0.10,
        'player_readiness': 0.18,
        'role_trajectory': 0.15,
        'confidence': 0.19
    },
    'post_draft': {
        'opportunity_opened': 0.15,
        'competition_removed': 0.08,
        'competition_added_penalty': 0.20,  # Highest - draft picks compete heavily
        'team_environment': 0.12,
        'player_readiness': 0.20,
        'role_trajectory': 0.12,
        'confidence': 0.13
    },
    'preseason': {
        'opportunity_opened': 0.15,  # Lower - opportunity mostly known
        'competition_removed': 0.12,
        'competition_added_penalty': 0.15,  # Roster cuts happening
        'team_environment': 0.13,
        'player_readiness': 0.18,
        'role_trajectory': 0.20,  # Higher - preseason usage trends
        'confidence': 0.07
    },
    'in_season': {
        'opportunity_opened': 0.10,  # Lowest - past data less relevant
        'competition_removed': 0.08,
        'competition_added_penalty': 0.05,  # Roster mostly set
        'team_environment': 0.12,
        'player_readiness': 0.15,
        'role_trajectory': 0.40,  # Highest - recent performance key
        'confidence': 0.10
    }
}

# ==============================================================================
# SCORING THRESHOLDS
# ==============================================================================

# Minimum breakout opportunity score to be considered a candidate
# Set to 40 to be selective while capturing top RB opportunities
MIN_BREAKOUT_SCORE = 40.0

# ==============================================================================
# SELECTIVITY: QUALIFICATION GATES + SCORE CURVE
# ==============================================================================
# The raw aggregate is a weighted *average*, which clusters most players near
# the middle (~50). To surface only legitimate breakouts (a small handful, not
# a wide net), we (1) require a player to clear qualification gates and (2)
# steepen the score so the mediocre middle collapses below the candidate floor.
#
# A legit breakout needs BOTH a real opening AND the ability to seize it:
#   - Opportunity dimension: a meaningful role opened up (vacated work) OR
#     real same-position competition departed.
#   - Readiness dimension: the player's profile is ready OR their role is
#     already trending up.
# A player elite on only one dimension is not a clean breakout.
#
# Tuning (if you see too many / too few candidates on the page, which uses a
# min_score of 50):
#   - Too MANY candidates  -> raise BREAKOUT_CURVE_PIVOT (e.g. 60 -> 63) and/or
#     raise the gate floors (BREAKOUT_GATE_*_MIN).
#   - Too FEW candidates   -> lower BREAKOUT_CURVE_PIVOT and/or the gate floors.
#   - Want a sharper split -> raise BREAKOUT_CURVE_SLOPE (more separation).

# Opportunity gate: pass if EITHER of these clears (component scores are 0-100).
# Calibrated for the contested-SHARE opportunity scale: a player's diluted share
# of vacated work scores far lower than the old gross-team-total scale, so a
# "real opening" is ~20, not 35.
# A modest real opening qualifies the opportunity path (e.g. a cleared backfield
# at opp≈40). Ascension is an equally-valid path (below) for players with no
# opening, so these floors are NOT the count control — the curve is. Kept off the
# floor so a token opening (backup leaving) doesn't read as a real one.
BREAKOUT_GATE_OPP_MIN = 35.0    # opportunity_opened floor (real vacated share)
BREAKOUT_GATE_COMP_MIN = 40.0   # OR competition_removed floor

# Readiness gate: pass if EITHER of these clears.
BREAKOUT_GATE_READY_MIN = 50.0  # player_readiness floor
BREAKOUT_GATE_TRAJ_MIN = 60.0   # OR role_trajectory floor (clearly rising)

# Ascension path: a player can qualify as a breakout WITHOUT a new opening if
# they are clearly ascending on their own — the classic Year-2 / sophomore leap
# (e.g. a stud young RB who already has the job and is trending up, with no
# vacated role and no competition change). Because there is no opening to lean
# on, this path demands BOTH a high readiness AND a strong upward trajectory.
# A strongly rising trajectory is the primary ascension signal; readiness only
# needs to be moderate (a Year-2 stud like a 1st-round RB can sit at ~60 while
# clearly ascending). Set the readiness floor too high and these get wrongly cut.
BREAKOUT_ASCENSION_READY_MIN = 58.0  # player_readiness floor (talent/profile)
BREAKOUT_ASCENSION_TRAJ_MIN = 60.0   # AND role_trajectory floor (rising usage)

# An ascension-only candidate has no real opening (no meaningful vacated role,
# no departed competition) — its upside is inferred from trajectory alone, which
# is less certain than a quantified opportunity. Cap its final score so a player
# with no new opening sits clearly BELOW the genuine opportunity-driven breakouts
# (which span ~58-90). Applied whenever the player qualifies via ascension but
# NOT via the opportunity path. This is what keeps the top tier to the ~8-15
# Ascension is a FIRST-CLASS breakout path (a clearly-ascending talent with no
# new opening — e.g. Jeanty, Warren — is a real breakout). Cap only mildly, to
# reflect that an inferred opening is a touch less certain than a quantified one,
# so a pure ascender doesn't outrank a top opportunity+ascension breakout. The
# candidate COUNT is controlled by the curve, not by suppressing this path.
BREAKOUT_ASCENSION_SCORE_CAP = 85.0

# If a player fails the gates, cap their final score here so they fall below
# the candidate floor (40) and the page floor (50) and drop off the list.
BREAKOUT_GATE_FAIL_CAP = 38.0

# Blocked-path gate: an ascending player with virtually no vacated opportunity
# AND meaningful competition added has a directly blocked path — even a strong
# profile can't actualize without targets. Both conditions must be true.
BREAKOUT_BLOCKED_OPP_MAX = 15.0   # opportunity_opened must be below this
BREAKOUT_BLOCKED_COMP_MIN = 8.0   # |competition_added_penalty| must exceed this

# Score curve: pivots the raw aggregate and stretches the spread around it.
# curved = PIVOT + (raw - PIVOT) * SLOPE, clamped to 0-100.
#
# NOTE on the raw distribution: the underlying components compress scores into
# a dense ~50-58 band (competition_added_penalty=0 means "no competition added"
# — the best case — yet contributes 0 to the weighted average, pulling even
# strong profiles down). That compression is why a flat 50 threshold catches
# ~80 players. The pivot must sit near the *candidate median*, not at 64.
#
# With PIVOT=52, SLOPE=1.8: raw 50 -> 48.4, raw 52 -> 52, raw 55 -> 57.4,
# raw 58 -> 62.8, raw 45 -> 39.4. Players below ~raw 51 fall under the floor.
#
# These are SAFE STARTING VALUES. To dial in the exact 8-15 count against your
# real data without rebuilding repeatedly, run:
#   python -m data_building.breakout_engine.tune_selectivity
# It reads the stored component scores and prints the count for a grid of
# pivot/slope values so you can pick the pair that lands in range.
BREAKOUT_CURVE_PIVOT = 55.0
# Round 3 (2026-12-15): slope 2.3 -> 1.45. The steep curve crushed the raw
# aggregate's middle (raw ~41-48, where actual breakouts concentrate) to
# scores of 22-38, under the board floor, while the board's top filled with
# high-prior incumbents. Backtest on the canonical rebuilds (targets
# 2023-2025, gated boards): slope 1.45 keeps every season's board in the
# 6-8/15 hit band (6/7/7 vs 6/3/4-of-8 at 2.3) with the score-band
# calibration gaps intact (+0.021/+0.045 pooled 2023+2024); steeper
# candidates (1.5+) pushed the 70-79 band over-confident, flatter ones
# (<=1.4) admitted weaker boards. See
# breakout-audit-2026/scoring-round3-diagnosis.md.
BREAKOUT_CURVE_SLOPE = 1.45

# Component score ranges (most are 0-100)
COMPONENT_SCORE_MIN = 0.0
COMPONENT_SCORE_MAX = 100.0
COMPETITION_PENALTY_MAX = -50.0  # Can go negative

# ==============================================================================
# OPPORTUNITY OPENED SCORE - Thresholds
# ==============================================================================

# Vacated targets that equal max score (100 points)
MAX_VACATED_TARGETS_WR_TE = 150  # 150 targets = max opportunity for WR/TE

# Vacated carries that equal max score for RBs
MAX_VACATED_CARRIES_RB = 250  # 250 carries = 70 points (primary)
MAX_VACATED_TARGETS_RB = 100  # 100 targets = 30 points (secondary)

# Snap share bonus
MAX_SNAP_SHARE_BONUS = 20  # Up to 20 bonus points for high snap share vacated

# --- Contested-share dilution --------------------------------------------------
# Vacated opportunity is a TEAM-level quantity. Crediting it in full to every
# pass-catcher who shares it (e.g. all of a team's WRs + TEs after one WR leaves)
# saturates the score at 100 for ~everyone and makes it meaningless. Instead we
# split the vacated work among the players who share the room, weighted by their
# prior usage PER GAME — whoever was already earning targets/carries inherits the
# larger portion of a departed teammate's work. The caps below are therefore
# PER-COMPETITOR (one player's plausible share), not team totals. Readiness and
# trajectory then decide whether the player capitalizes on that share.
PER_COMPETITOR_TARGETS_WR_TE = 90    # ~90 vacated targets to one player = max
PER_COMPETITOR_CARRIES_RB = 170      # ~170 vacated carries to one RB = max (primary)
PER_COMPETITOR_TARGETS_RB = 55       # secondary receiving work for an RB

# Vacated work concentrates on the biggest incumbents, not evenly across the room:
# when a WR1 leaves, the WR2 inherits far more than the 5th WR. We split the vacancy
# by each competitor's claim raised to this power, so higher-usage players get a
# disproportionately larger share (1.0 = pure proportional; higher = more
# winner-take-most). Fixes 111 vacated targets being diluted ~evenly across a
# 12-man room into a tiny per-player share.
OPPORTUNITY_SHARE_CONCENTRATION = 1.6

# QB thresholds
QB_STARTER_SNAP_THRESHOLD = 0.70   # 70%+ snap share = starter left
QB_STARTER_GAMES_MIN      = 10     # ≥10 games started = incumbent starter
QB_STARTER_ATTEMPTS_MIN   = 250    # ≥250 pass attempts = starter-level volume
# ==============================================================================
# COMPETITION REMOVED SCORE - Thresholds
# ==============================================================================

# How much more usage a departed player needed vs current player to be a threat
HIGH_THREAT_MULTIPLIER = 1.5  # 1.5x current player's usage
MEDIUM_THREAT_MULTIPLIER = 1.0  # 1.0x current player's usage

# Points awarded for threats at each level
HIGH_THREAT_MAX_POINTS = 40
MEDIUM_THREAT_MAX_POINTS = 25
LOW_THREAT_MAX_POINTS = 10

# ==============================================================================
# COMPETITION ADDED PENALTY - Thresholds
# ==============================================================================

# Draft pick penalties by round
DRAFT_PENALTY_ROUND_1 = -30
DRAFT_PENALTY_ROUND_2 = -20
DRAFT_PENALTY_ROUND_3 = -10
DRAFT_PENALTY_ROUND_4_PLUS = -5

# Free agent / trade threat levels (based on previous season usage)
FA_HIGH_THREAT_TARGETS = 80  # 80+ targets last season
FA_MEDIUM_THREAT_TARGETS = 50  # 50+ targets last season
FA_HIGH_THREAT_CARRIES = 150  # 150+ carries last season
FA_MEDIUM_THREAT_CARRIES = 80  # 80+ carries last season

FA_HIGH_THREAT_PENALTY = -25
FA_MEDIUM_THREAT_PENALTY = -15
FA_LOW_THREAT_PENALTY = -5

# ==============================================================================
# TEAM ENVIRONMENT SCORE - Thresholds
# ==============================================================================

# Pace scoring (plays per game)
ELITE_PLAYS_PER_GAME = 95  # 95+ plays = max pace score (30)
PACE_SCORE_MAX = 30
PACE_BASELINE = 50  # Below this = 0 points

# Pass rate thresholds
PASS_RATE_SCORE_MAX = 30
HIGH_PASS_RATE = 0.60  # 60%+ = max for WR/TE
BALANCED_PASS_RATE = 0.50  # 50% = balanced

# Offensive ranking (total yards per game)
ELITE_YARDS_PER_GAME = 380
GOOD_YARDS_PER_GAME = 350
AVERAGE_YARDS_PER_GAME = 320

ELITE_OFFENSE_SCORE = 25
GOOD_OFFENSE_SCORE = 18
AVERAGE_OFFENSE_SCORE = 12
BELOW_AVERAGE_OFFENSE_SCORE = 5

# QB quality (pass TD per game)
ELITE_PASS_TD_PER_GAME = 2.0
GOOD_PASS_TD_PER_GAME = 1.5

QB_ELITE_BONUS = 15
QB_GOOD_BONUS = 10
QB_AVERAGE_BONUS = 5

# ==============================================================================
# PLAYER READINESS SCORE - Thresholds
# ==============================================================================

# Age/Experience scoring
SECOND_YEAR_SCORE = 30  # Year 2 players (prime breakout)
THIRD_YEAR_SCORE = 25  # Year 3 players
YEAR_3_4_SCORE = 20  # Years 3-4
ROOKIE_SCORE = 15  # Year 0 (rookies)
VETERAN_SCORE = 5  # Year 5+

YOUNG_AGE_THRESHOLD = 26
VETERAN_AGE_THRESHOLD = 27

# Efficiency thresholds - WR/TE
WR_ELITE_YARDS_PER_TARGET = 9.0
WR_GOOD_YARDS_PER_TARGET = 7.5
WR_AVERAGE_YARDS_PER_TARGET = 6.0

WR_ELITE_CATCH_RATE = 0.70
WR_GOOD_CATCH_RATE = 0.60
WR_AVERAGE_CATCH_RATE = 0.50

# Efficiency thresholds - RB
RB_ELITE_YARDS_PER_CARRY = 5.0
RB_GOOD_YARDS_PER_CARRY = 4.2
RB_AVERAGE_YARDS_PER_CARRY = 3.8

RB_ELITE_YARDS_PER_TARGET = 7.0
RB_GOOD_YARDS_PER_TARGET = 5.5

# Efficiency score maximums
EFFICIENCY_YPT_MAX = 20
EFFICIENCY_CATCH_RATE_MAX = 15
EFFICIENCY_YPC_MAX = 20
EFFICIENCY_RECEIVING_RB_MAX = 15

# Draft capital boost (for rookies only)
DRAFT_CAPITAL_ROUND_1 = 35
DRAFT_CAPITAL_ROUND_2 = 25
DRAFT_CAPITAL_ROUND_3 = 15
DRAFT_CAPITAL_ROUND_4_5 = 5

# Usage baseline scoring (for non-rookies)
WR_ESTABLISHED_TARGETS = 60
TE_ESTABLISHED_TARGETS = 85  # PR5: split from WR - 85 targets is a top-12 TE workload
WR_BACKUP_TARGETS = 40
WR_ROTATION_TARGETS = 20

RB_ESTABLISHED_CARRIES = 100
RB_BACKUP_CARRIES = 60
RB_ROTATION_CARRIES = 30

ESTABLISHED_USAGE_SCORE = 20
BACKUP_USAGE_SCORE = 15
ROTATION_USAGE_SCORE = 10
MINIMAL_USAGE_SCORE = 5

# ==============================================================================
# NAMED-TEST LIBRARY LEGS (Dec 2026)
# ==============================================================================
# Source: named_tests_library_2026-12-25.md + breakout_engine_test_legs_brief.
# Adjusted shares divide a player's totals by his team's totals IN THE GAMES
# HE PLAYED. The library showed the full-season definition loses to adjusted
# on coverage and failer rate at WR and RB, so readiness and the profile
# gates read ONLY the adjusted fields (adj_target_share, adj_air_share,
# adj_carry_share, adj_rec_yd_share on prev_usage). Missing adjusted data =
# no signal: the leg contributes nothing and never falls back to a
# full-season share or any other plausible default.
#
# Production (PPG / per-game yardage-total) legs are NOT imported into
# readiness scoring anywhere: the library's pooled hit rates describe the
# tests, not the engine, and the engine's own hit model owns its numbers.

# Readiness share sub-score: max points added inside player_readiness.
READINESS_SHARE_MAX = 20.0        # WR / RB full weight
READINESS_SHARE_TE_MAX = 8.0      # TE watchlist weight (library Step 6: TE
                                  # legs are context, never gates — the
                                  # readiness credit is capped accordingly)

# Share bucket tables: (minimum share, fraction of the leg's half-weight).
# Below the lowest rung the fraction ramps linearly to 0.
SHARE_BUCKETS_WR_TARGET = [(0.25, 1.0), (0.22, 0.85), (0.18, 0.65),
                           (0.14, 0.45), (0.10, 0.25)]
SHARE_BUCKETS_WR_AIR = [(0.30, 1.0), (0.25, 0.85), (0.20, 0.65),
                        (0.15, 0.45), (0.10, 0.25)]
SHARE_BUCKETS_RB_SNAP = [(0.65, 1.0), (0.60, 0.85), (0.50, 0.65),
                         (0.40, 0.45), (0.30, 0.25)]
SHARE_BUCKETS_RB_TARGET = [(0.14, 1.0), (0.10, 0.85), (0.08, 0.65),
                           (0.06, 0.45), (0.04, 0.25)]
SHARE_BUCKETS_TE_TARGET = [(0.20, 1.0), (0.15, 0.85), (0.12, 0.65),
                           (0.09, 0.45), (0.06, 0.25)]
SHARE_BUCKETS_TE_AIR = [(0.20, 1.0), (0.15, 0.85), (0.12, 0.65),
                        (0.08, 0.45), (0.05, 0.25)]

# First-down efficiency legs (readiness efficiency buckets, extending the
# YPT/catch-rate pattern; library brief section 3). Max points each.
EFFICIENCY_FD_MAX = 8.0
FD_PER_TARGET_BUCKETS = [(0.45, 1.0), (0.40, 0.80), (0.35, 0.60),
                         (0.30, 0.40), (0.25, 0.20)]   # WR, per target
FD_PER_REC_BUCKETS = [(0.55, 1.0), (0.50, 0.80), (0.45, 0.60),
                      (0.40, 0.40), (0.35, 0.20)]      # TE, per reception
RUSH_FD_RATE_BUCKETS = [(0.28, 1.0), (0.25, 0.80), (0.22, 0.60),
                        (0.19, 0.40), (0.16, 0.20)]    # RB, per carry

# ---------------------------------------------------------------------------
# Library profile gates (brief Steps 2 + 2b). A pass qualifies the player on
# profile beside the opportunity/readiness gates in phases.py. TE passes are
# watchlist flags only and never open the gate (Step 6). QB: no gate exists —
# the library is empty at QB after 109,330 combinations tried.
# ---------------------------------------------------------------------------
PROFILE_GATE_ENABLED = True
PROFILE_GATE_EXP2_ENABLED = True   # Step 2: exp-2 (Year 2 profile) path
PROFILE_GATE_EXP1_ENABLED = False  # Step 2b: exp-1 rookie-profile CANDIDATE
                                   # path — HELD (2026-12-30). Backward eras
                                   # flatter it (47% hits 2017-2021) but the
                                   # recent window graded 1/7 (14%); it stays
                                   # off until the forward era (2025 class on
                                   # the completed 2026 season) validates it.
                                   # The path's logic is unit-tested with the
                                   # flag monkeypatched on.
PROFILE_GATE_RB_557_ENABLED = True  # RB 55/7: second exp-2 RB gate path
                                   # (backlog item 4, 2026-12-30). Default set
                                   # by the expanded-pool backtest in the PR
                                   # that added it; flip to False to hold it.

# Step 2 incumbent tests (profile season = Year 2).
PROFILE_WR_ADJ_TARGET_MIN = 0.22   # "22/25"
PROFILE_WR_ADJ_AIR_MIN = 0.25
PROFILE_RB_SNAP_MIN = 0.60         # "60/10"
PROFILE_RB_ADJ_TARGET_MIN = 0.10
PROFILE_RB_557_SNAP_MIN = 0.55     # "55/7": split-backfield shape the 60%
PROFILE_RB_YPR_MIN = 7.0           # snap bar misses; yards per reception.
PROFILE_RB_557_MIN_GAMES = 10      # Library population floor for RB (the
                                   # 55/7 passers were mined on gp >= 10).
PROFILE_TE_ADJ_TARGET_MIN = 0.15   # "15/15" (watchlist weight)
PROFILE_TE_ADJ_AIR_MIN = 0.15

# Step 2b rookie-profile tests (profile season = Year 1).
PROFILE_EXP1_WR_REC_YDS_PG_MIN = 50.0    # volume+efficiency family
PROFILE_EXP1_WR_YPT_MIN = 8.0
PROFILE_EXP1_RB_ADJ_TARGET_MIN = 0.10    # pure receiving pair
PROFILE_EXP1_RB_ADJ_REC_YD_MIN = 0.06
PROFILE_EXP1_RB_ADJ_CARRY_MIN = 0.40     # carry-share coverage pair
PROFILE_EXP1_RB_RUSH_YDS_PG_MIN = 50.0

# ==============================================================================
# ROLE TRAJECTORY SCORE - Thresholds
# ==============================================================================

# Lookback window for trend calculation
DEFAULT_LOOKBACK_DAYS = 14

# Snap share trend thresholds (% increase)
SNAP_ELITE_INCREASE = 30
SNAP_GOOD_INCREASE = 20
SNAP_MODERATE_INCREASE = 10

SNAP_TREND_MAX = 30

# Opportunity share trend thresholds
OPP_ELITE_INCREASE = 25
OPP_GOOD_INCREASE = 15
OPP_MODERATE_INCREASE = 5

OPP_TREND_MAX = 35

# Red zone usage trend thresholds
RZ_ELITE_INCREASE = 30
RZ_GOOD_INCREASE = 15

RZ_TREND_MAX = 20

# Role score improvement thresholds
ROLE_ELITE_IMPROVEMENT = 15
ROLE_GOOD_IMPROVEMENT = 10
ROLE_MODERATE_IMPROVEMENT = 5

ROLE_IMPROVEMENT_MAX = 15

# Neutral score for offseason (no trend data available)
OFFSEASON_NEUTRAL_SCORE = 50

# ==============================================================================
# CONFIDENCE SCORE - Thresholds
# ==============================================================================

# Sample size thresholds
FULL_SEASON_GAMES = 12
FULL_SEASON_TOUCHES = 100

HALF_SEASON_GAMES = 8
HALF_SEASON_TOUCHES = 60

QUARTER_SEASON_GAMES = 4
QUARTER_SEASON_TOUCHES = 30

SAMPLE_FULL_SCORE = 40
SAMPLE_HALF_SCORE = 30
SAMPLE_QUARTER_SCORE = 20
SAMPLE_MINIMAL_SCORE = 10
SAMPLE_ROOKIE_SCORE = 5

# Data completeness scoring
HAS_EFFICIENCY_DATA_SCORE = 10
HAS_ADVANCED_METRICS_SCORE = 10
HAS_USAGE_HISTORY_SCORE = 5

# Usage consistency (variance thresholds)
VERY_CONSISTENT_VARIANCE = 0.2
CONSISTENT_VARIANCE = 0.4
MODERATE_VARIANCE = 0.6

CONSISTENCY_HIGH_SCORE = 20
CONSISTENCY_GOOD_SCORE = 15
CONSISTENCY_MODERATE_SCORE = 10
CONSISTENCY_LOW_SCORE = 5

# Phase certainty scoring
PHASE_CERTAINTY = {
    'in_season': 15,  # Highest - seeing it in real time
    'preseason': 10,  # Preseason games provide data
    'post_draft': 8,  # Roster locked
    'post_free_agency': 6,  # Still some moves possible
    'offseason': 5  # Most uncertain
}

# ==============================================================================
# INJURY STATUS MODIFIER - Thresholds
# ==============================================================================

# Current injury status penalties applied to player_readiness_score
INJURY_STATUS_PENALTIES = {
    'healthy': 0,
    'probable': -2,
    'questionable': -5,
    'doubtful': -12,
    'out': -18,
    'ir': -22,
    'pup': -22,
    'nfi': -20,
    'dnr': -10,  # Did Not Return (in-game)
}

# Injury history discount: games missed last season
INJURY_HISTORY_GAMES_MISSED_MODERATE = 4   # 4-7 games missed
INJURY_HISTORY_GAMES_MISSED_SEVERE = 8     # 8+ games missed
INJURY_HISTORY_MODERATE_PENALTY = -5
INJURY_HISTORY_SEVERE_PENALTY = -12

# ==============================================================================
# AIR YARDS / TARGET QUALITY - Thresholds
# ==============================================================================

# Average depth of target tiers for WR/TE opportunity quality bonus
AIR_YARDS_ELITE_ADOT = 12.0   # Deep threat (12+ yards per target avg)
AIR_YARDS_GOOD_ADOT = 9.0     # Intermediate
AIR_YARDS_AVERAGE_ADOT = 6.5  # Short / underneath

# Max bonus for elite air yards vacated (added to opportunity_opened_score)
AIR_YARDS_ELITE_BONUS = 15
AIR_YARDS_GOOD_BONUS = 8
AIR_YARDS_AVERAGE_BONUS = 3

# Vacated air yards maximum for normalization (elite WR1 seasons)
MAX_VACATED_AIR_YARDS = 1800  # ~1800 vacated air yards = max bonus

# ==============================================================================
# COACHING / OC CHANGE SIGNAL - Thresholds
# ==============================================================================

# Scheme tendencies for new OC (affects WR/TE vs RB)
OC_PASS_HEAVY_THRESHOLD = 0.58   # Pass rate >= 58% = pass-heavy system
OC_RUN_HEAVY_THRESHOLD = 0.44    # Pass rate <= 44% = run-heavy system

# WR/TE bonuses / penalties from OC change
OC_PASS_HEAVY_WR_BONUS = 8
OC_RUN_HEAVY_WR_PENALTY = -6
OC_UNKNOWN_WR_NEUTRAL = 0

# RB bonuses / penalties from OC change (opposite direction)
OC_RUN_HEAVY_RB_BONUS = 8
OC_PASS_HEAVY_RB_PENALTY = -4

# HC change (smaller effect, adds uncertainty)
HC_CHANGE_UNCERTAINTY_PENALTY = -3  # Uncertainty until scheme is known

# ==============================================================================
# QB DOWNGRADE / UPGRADE SIGNAL - Thresholds
# ==============================================================================

# Applied to WR/TE team_environment_score when QB situation changes
QB_UPGRADE_WR_BONUS = 10    # Elite QB replacing good QB, etc.
QB_DOWNGRADE_WR_PENALTY = -14  # Starting QB lost, replaced by inferior option
QB_LATERAL_CHANGE = 0

# QB tier definitions (passer rating proxies)
QB_TIER_ELITE_RATING = 100    # 100+ passer rating = elite
QB_TIER_GOOD_RATING = 92      # 92+ = good
QB_TIER_AVERAGE_RATING = 84   # 84+ = average
QB_TIER_POOR_RATING = 0       # below 84 = poor

# Passer rating penalty/bonus deltas for WR/TE team environment
QB_TIER_WR_SCORES = {
    'elite': 10,
    'good': 5,
    'average': 0,
    'poor': -8,
    'unknown': 0,
}

# ==============================================================================
# DIRECTIONAL TREND - Thresholds
# ==============================================================================

TREND_RISING_THRESHOLD = 70  # role_trajectory > 70 = rising
TREND_FALLING_THRESHOLD = 40  # role_trajectory < 40 = falling

SCORE_CHANGE_RISING = 10  # Offseason: +10 score change = rising
SCORE_CHANGE_FALLING = -10  # Offseason: -10 score change = falling

# ==============================================================================
# ROLE CLASSIFIER - Thresholds
# ==============================================================================

# WR/TE role tiers (based on projected targets)
WR1_TARGETS = 120
WR1_SNAP_SHARE = 0.75
WR2_TARGETS = 80
WR3_TARGETS = 50

# RB role tiers (based on projected carries)
RB_BELLCOW_CARRIES = 200
RB_BELLCOW_SNAP_SHARE = 0.70
RB1_CARRIES = 150
RB2_CARRIES = 100

# Role modifiers thresholds
RED_ZONE_USAGE_THRESHOLD = 0.20  # 20%+ RZ usage = "Red Zone" modifier
THREE_DOWN_SNAP_THRESHOLD = 0.85  # 85%+ snaps = "3-Down" modifier
PASSING_DOWN_TARGETS = 60  # 60+ targets for RB = "Passing Down" modifier
WORKHORSE_SNAP_THRESHOLD = 0.80  # 80%+ snaps = "Workhorse" for RB

# QB role tiers
QB_LOCKED_STARTER_SNAP = 0.95  # 95%+ snaps = "Locked Starter"
QB_STARTER_SNAP = 0.70  # 70%+ snaps = "QB1"

# ==============================================================================
# EXPLAINABILITY - Configuration
# ==============================================================================

# Maximum number of reasons to show in key_reasons
MAX_KEY_REASONS = 5

# Component score thresholds to include in explanation
# Lowered thresholds to provide more detailed explanations for most candidates
EXPLAIN_OPPORTUNITY_OPENED_THRESHOLD = 30  # Lowered from 40 - captures moderate opportunities
EXPLAIN_COMPETITION_REMOVED_THRESHOLD = 20  # Lowered from 30 - any meaningful departure
EXPLAIN_PLAYER_READINESS_THRESHOLD = 45  # Lowered from 50 - captures most viable candidates
EXPLAIN_TEAM_ENVIRONMENT_THRESHOLD = 55  # Slightly raised from 50 - only noteworthy teams
EXPLAIN_ROLE_TRAJECTORY_THRESHOLD = 55  # Unchanged
EXPLAIN_COMPETITION_PENALTY_THRESHOLD = -10  # Unchanged - any significant addition

# Enhanced readiness explanation thresholds
EXPLAIN_READINESS_EFFICIENCY_ELITE = 30  # Show "Elite efficiency metrics" message
EXPLAIN_READINESS_EFFICIENCY_STRONG = 20  # Show "Strong efficiency metrics" message
EXPLAIN_READINESS_USAGE_BASELINE = 15  # Show "Established backup opportunity" message
EXPLAIN_READINESS_DRAFT_CAPITAL = 25  # Minimum draft score to mention draft capital
EXPLAIN_READINESS_DRAFT_ROUND_MAX = 3  # Only mention draft capital for rounds 1-3

# Depth Chart Filtering
DEPTH_CHART_BLOCKING_PENALTY = 0.3  # Multiplier for candidates blocked by established starter
DEPTH_CHART_AGE_WINDOW = 2  # Years of age difference to consider "similar age"
DEPTH_CHART_EXCEPTION_OPP_THRESHOLD = 75  # Don't penalize if opportunity score this high

# ------------------------------------------------------------------------------
# Depth-chart INJURY VACANCY (live signal)
# ------------------------------------------------------------------------------
# A player injured and sitting AHEAD of a candidate on the same team+position
# (Sleeper depth_chart_order + injury_status) temporarily frees up that role —
# the same "starter in front got hurt" signal that boosts waiver targets. This
# feeds the competition_removed component, so it both nudges the weighted score
# and (once it clears BREAKOUT_GATE_COMP_MIN) flips the opportunity gate, letting
# a ready-but-buried backup qualify as a breakout the moment the starter is out.
#
# Sourced from the live Sleeper players feed, so it is only applied when the
# engine is given a live players map (BreakoutEngine(..., full_players=...)).
# Historical rebuilds / backtests pass no map and are unaffected — current
# injuries never leak into past seasons.
INJURY_VACANCY_SEVERITY = {
    "IR": 1.0, "PUP": 1.0, "NFI": 1.0, "SUSP": 0.9, "OUT": 0.85,
    "DOUBTFUL": 0.5, "QUESTIONABLE": 0.3,
}
# Points (on the 0-100 competition_removed scale) for a season-ending injury to
# the starter DIRECTLY ahead with no healthy blockers left. Sized so a single
# such vacancy clears BREAKOUT_GATE_COMP_MIN (40) on its own.
INJURY_VACANCY_STARTER_POINTS = 55.0
# How much an injury ahead still helps given healthy blockers remain between the
# candidate and the vacancy (0 blockers = candidate is next man up = full credit;
# each remaining healthy body sharply discounts it; 3+ = negligible).
INJURY_VACANCY_PROXIMITY = {0: 1.0, 1: 0.5, 2: 0.2}
# Cap on the total injury-vacancy contribution to competition_removed.
INJURY_VACANCY_MAX = 70.0

# Top-12 positional thresholds (established starter level)
TOP_12_PPG_THRESHOLDS = {
    'QB': 16.0,   # ~QB12 level in PPR
    'RB': 10.0,   # ~RB12 level in PPR
    'WR': 11.0,   # ~WR12 level in PPR
    'TE': 8.0     # ~TE12 level in PPR
}

# Already-established-producer disqualifier: if a player has EVER finished in
# the top N at their position by PPR PPG (relative to that season's field),
# they've already broken out and cannot be a breakout candidate.
ESTABLISHED_PRODUCER_TOP_N = {
    'QB': 12,
    'RB': 12,
    'WR': 15,
    'TE': 10,
}
ESTABLISHED_PRODUCER_MIN_GAMES = 8  # Minimum games to count a season

# Absolute PPG ceiling: a player already producing at this PPR/game rate has
# already broken out and can't be a breakout candidate — regardless of where
# they ranked (top-N can miss a high-rate player in a deep year) or how many
# games they played (the top-N path needs 8+ games, so a hurt-but-elite player
# like a 7-game / 14 PPG WR slips through). This catches them by RATE.
# Only applied to ESTABLISHED players (2+ yrs experience): for a rookie/sophomore
# a high rate IS the ascension we want to surface (e.g. a 14 PPG rookie RB), so
# young players are exempt.
ESTABLISHED_PRODUCER_PPG = {
    'QB': 17.0,
    'RB': 13.0,
    'WR': 13.0,
    'TE': 10.5,
}
ESTABLISHED_PPG_MIN_GAMES = 5   # rate must come from a real sample, not 1-2 games
ESTABLISHED_PPG_MIN_EXP = 1     # PR5: gate from year 2 (exp>=1) - sophomores are no longer exempt

# Sophomore ceilings (exp == 1, PR5): higher than the veteran ceilings, so a
# repeat top season is required to stay eligible - a sophomore who was already
# TE1-3 / a top producer does not get re-sold as a breakout, while a TE8/TE10
# rookie season (Fannin 11.65, Warren 11.09) stays eligible for a real leap.
ESTABLISHED_PRODUCER_PPG_SOPHOMORE = {
    'QB': 19.0,
    'RB': 14.0,
    'WR': 14.0,
    'TE': 12.0,
}


def established_ppg_ceiling(position, years_exp):
    """The already-broken-out PPG ceiling for a player: sophomore ceilings at
    exp == 1, the standard ceilings at exp >= 2, None below exp 1."""
    try:
        exp = int(years_exp or 0)
    except (TypeError, ValueError):
        exp = 0
    if exp < ESTABLISHED_PPG_MIN_EXP:
        return None
    if exp == 1:
        return ESTABLISHED_PRODUCER_PPG_SOPHOMORE.get(position)
    return ESTABLISHED_PRODUCER_PPG.get(position)

# ==============================================================================
# WR FALSE-POSITIVE REDUCTION - Thresholds
# ==============================================================================

# Contested-catch profile penalty: low catch rate + low yards per target
# penalizes highly-drafted WRs who show poor separation proxies
WR_FP_CATCH_RATE_THRESHOLD = 0.52   # Below this is a concern
WR_FP_YPT_THRESHOLD = 7.0           # Below this compounds the concern
WR_FP_MIN_TARGETS = 30              # Only apply to players with meaningful sample

# Penalty applied to readiness score for contested-catch profiles
WR_FP_PENALTY_R1 = -12   # Round 1 draft capital + poor efficiency = overrated
WR_FP_PENALTY_R2 = -7    # Round 2
WR_FP_PENALTY_OTHER = -3  # Other rounds

# Day-2/3 breakout lift: skill-over-draft bonus for efficient players with modest draft capital
WR_SKILL_LIFT_YPT_THRESHOLD = 9.0    # Elite yards per target
WR_SKILL_LIFT_CATCH_THRESHOLD = 0.65  # Elite catch rate
WR_SKILL_LIFT_MIN_TARGETS = 40        # Must have meaningful sample
WR_SKILL_LIFT_R1 = 0                  # Round 1 picks already get full credit
WR_SKILL_LIFT_R2 = 6                  # Round 2 outperforming draft slot
WR_SKILL_LIFT_R3_R4 = 12             # Round 3-4 outperforming draft slot (Kupp archetype)
WR_SKILL_LIFT_UDFA = 8               # UDFAs with elite efficiency

RB_SKILL_LIFT_YPC_THRESHOLD = 4.8   # Elite yards per carry
RB_SKILL_LIFT_MIN_CARRIES = 60       # Must have meaningful sample
RB_SKILL_LIFT_R2 = 5
RB_SKILL_LIFT_R3_R4 = 10

# ==============================================================================
# TE STABILIZATION - Thresholds
# ==============================================================================

# Higher minimum confidence for TE (smaller sample, higher variance position)
TE_SAMPLE_MIN_CONFIDENCE = 0.50   # vs 0.35 default - more shrinkage toward mean
TE_USAGE_MIN_CONFIDENCE = 0.50

# TE-specific efficiency thresholds (routes run weight > raw totals)
TE_ELITE_YPT = 8.5
TE_GOOD_YPT = 7.0
TE_ELITE_CATCH_RATE = 0.68
TE_GOOD_CATCH_RATE = 0.60

# ==============================================================================
# POSITION-SPECIFIC CONFIGURATIONS
# ==============================================================================

POSITIONS = ['QB', 'RB', 'WR', 'TE']

PASS_CATCHING_POSITIONS = ['WR', 'TE', 'QB']
RUSHING_POSITIONS = ['RB']

# Position groupings for team environment scoring
BENEFITS_FROM_HIGH_PASS_RATE = ['WR', 'TE', 'QB']
BENEFITS_FROM_BALANCED_OFFENSE = ['RB']

# ==============================================================================
# DATABASE CONFIGURATION
# ==============================================================================

# Table names
BREAKOUT_SCORES_TABLE = 'breakout_opportunity_scores'
ROSTER_CHANGES_TABLE = 'roster_changes'
VACATED_OPPORTUNITY_TABLE = 'vacated_opportunity'
PLAYER_ADVANCED_METRICS_TABLE = 'player_advanced_metrics'
PLAYER_VALUES_TABLE = 'player_values'

# ==============================================================================
# CHANGE TYPE CATEGORIES
# ==============================================================================

DEPARTURE_TYPES = ['free_agent', 'trade', 'cut', 'retirement']
ARRIVAL_TYPES = ['free_agent', 'trade', 'draft']

# Transaction type that indicates drafted player
DRAFT_CHANGE_TYPE = 'draft'
