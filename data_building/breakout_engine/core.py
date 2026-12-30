"""
Core breakout opportunity scoring engine.

Main entry point for calculating unified breakout scores.
Orchestrates all component calculators and generates final outputs.
"""

import json
from dataclasses import dataclass, asdict
from datetime import date
from typing import List, Optional, Dict

from .components import (
    calculate_opportunity_opened_score,
    calculate_competition_removed_score,
    calculate_competition_added_penalty,
    calculate_team_environment_score,
    calculate_player_readiness_score,
    calculate_role_trajectory_score,
    calculate_confidence_score
)
from .config import MIN_BREAKOUT_SCORE
from .db_helpers import (
    save_breakout_scores,
    load_all_player_usage,
    load_established_producer_ids,
    batch_load_all_breakout_data,
    load_all_team_stats,
    get_all_players_with_opportunity
)
from .explainability import ExplainabilityEngine
from .phases import PhaseDetector
from .profile_gates import evaluate_library_profile
from .projections import project_player_stats
from .role_classifier import RoleClassifier
from .transactions import TransactionImpactAnalyzer
from utils.waiver_score import build_depth_index, depth_analysis_for_player


@dataclass
class BreakoutCandidate:
    """
    Data class representing a breakout candidate with all scores and explanations.
    """
    player_id: str
    player_name: str
    team: str
    position: str
    season: int
    as_of_date: date

    # Aggregate score
    breakout_opportunity_score: float

    # Component scores
    opportunity_opened_score: float
    competition_removed_score: float
    competition_added_penalty: float
    team_environment_score: float
    player_readiness_score: float
    role_trajectory_score: float
    confidence_score: float

    # Metadata
    phase: str
    directional_trend: str

    # Explainability
    key_reasons: str
    recent_transactions_affecting_player: str
    vacated_usage_summary: str
    added_competition_summary: str
    projected_role_tag: str

    # Component details (JSONB)
    component_details: Dict

    # Multitask predictions (None for rookies — no usage history to anchor on)
    hit_probability: Optional[float]
    cumulative_ppr: Optional[float]
    peak_ppr: Optional[float]

    def to_dict(self) -> Dict:
        """Convert to dictionary for database storage or JSON serialization."""
        d = asdict(self)
        # Convert date to string for JSON serialization
        d['as_of_date'] = str(self.as_of_date)
        # Ensure component_details is JSON-serializable
        d['component_details'] = json.dumps(self.component_details) if isinstance(self.component_details,
                                                                                  dict) else self.component_details
        return d


class BreakoutEngine:
    """
    Unified breakout opportunity scoring engine.

    Adapts scoring based on NFL calendar phase and generates explainable outputs.
    """

    def __init__(self, season: int, as_of_date: Optional[date] = None,
                 full_players: Optional[Dict] = None):
        """
        Initialize breakout engine for a specific season and date.

        Args:
            season: Season year
            as_of_date: Date to calculate scores as of (defaults to today)
            full_players: Optional live Sleeper players map (as from
                get_players_global) carrying depth_chart_order + injury_status.
                When supplied, an injured starter sitting AHEAD of a candidate on
                the depth chart boosts their competition_removed score — the same
                "starter in front got hurt" opening that lifts waiver targets.
                Omit for historical rebuilds / backtests so current injuries never
                leak into past seasons.
        """
        self.season = season
        self.as_of_date = as_of_date or date.today()
        self.phase = PhaseDetector.detect_phase(self.as_of_date)

        # Live depth-chart injury index (optional). Built once from the Sleeper
        # players feed; empty when no feed is supplied, leaving scoring unchanged.
        self.full_players = full_players or {}
        try:
            self.depth_index = build_depth_index(self.full_players) if self.full_players else {}
        except Exception:
            self.depth_index = {}

        # Initialize helper modules
        self.transaction_analyzer = TransactionImpactAnalyzer(season)
        self.explainability_engine = ExplainabilityEngine()
        self.role_classifier = RoleClassifier()

        # PERFORMANCE OPTIMIZATION: Batch load all data at initialization
        # This replaces N+1 queries with 3 batch queries (60x speedup)
        print(f"[BreakoutEngine] Loading batched data for season {season}...")
        self.usage_cache = load_all_player_usage(season - 1)
        self.established_producers = load_established_producer_ids(season)
        self.db_cache = batch_load_all_breakout_data(season)
        self.team_stats_cache = load_all_team_stats(season)

        # Warn once if DB data is unavailable (avoids per-player log spam)
        has_db_data = bool(
            self.db_cache['vacated'] or
            self.db_cache['departures'] or
            self.db_cache['arrivals']
        )
        if not has_db_data:
            print(
                f"[BreakoutEngine] WARNING: No DB competition data for season {season}. "
                "opportunity_opened, competition_removed, and competition_added scores will "
                "all be 0. Run the roster-changes pipeline to populate the database."
            )

        print(f"[BreakoutEngine] Data loaded: {len(self.usage_cache)} players, "
              f"{len(self.db_cache['vacated'])} vacated opportunities, "
              f"{len(self.team_stats_cache)} teams")

    def calculate_breakout_scores(
            self,
            player_list: Optional[List[Dict]] = None,
            min_score: float = MIN_BREAKOUT_SCORE
    ) -> List[BreakoutCandidate]:
        """
        Calculate breakout scores for all relevant players.

        Args:
            player_list: Optional list of player dicts to score.
                        If None, will fetch from database.
                        Each dict should have: player_id, player_name, team, position,
                        age, years_exp
            min_score: Minimum breakout score to include in results

        Returns:
            List of BreakoutCandidate objects sorted by score (descending)
        """
        if player_list is None:
            player_list = get_all_players_with_opportunity(self.season)

        candidates = []

        for player in player_list:
            if player.get('age') is None:
                continue
            try:
                candidate = self.calculate_player_breakout_score(player)

                if candidate and candidate.breakout_opportunity_score >= min_score:
                    candidates.append(candidate)

            except Exception as e:
                # Log error but continue processing other players
                print(f"Error calculating score for {player.get('player_name', 'unknown')}: {e}")
                continue

        # Sort by breakout score (descending)
        candidates.sort(key=lambda x: x.breakout_opportunity_score, reverse=True)

        return candidates

    def _depth_injury_for(self, player_id: str) -> Optional[Dict]:
        """Live depth-chart injury analysis for a player, or None.

        Reuses the same helper that powers waiver targets so "who is injured
        ahead of you" is computed one way across the site. Returns
        ``{"vacated": [{status, pid, name}, ...], "healthy_ahead": int}`` when a
        starter ahead is hurt, else None. Empty (and None) whenever no live
        players map was supplied, so historical rebuilds are unaffected.
        """
        if not self.full_players:
            return None
        try:
            da = depth_analysis_for_player(player_id, self.full_players, self.depth_index)
        except Exception:
            return None
        vacated = da.get("vacated") or []
        if not vacated:
            return None
        # Enrich each vacated (injured) starter with a display name for explainability.
        for v in vacated:
            vp = self.full_players.get(v.get("pid")) or self.full_players.get(str(v.get("pid"))) or {}
            v["name"] = (
                vp.get("full_name")
                or (f"{vp.get('first_name', '')} {vp.get('last_name', '')}".strip() or None)
            )
        return {"vacated": vacated, "healthy_ahead": da.get("healthy_ahead") or 0}

    def calculate_player_breakout_score(self, player: Dict) -> Optional[BreakoutCandidate]:
        """
        Calculate breakout score for a single player.

        Args:
            player: Player dictionary with required fields

        Returns:
            BreakoutCandidate object or None if calculation fails
        """
        player_id = player.get('player_id')
        player_name = player.get('player_name') or player.get('name')
        team = player.get('team')
        position = player.get('position')

        if not all([player_id, team, position]):
            return None

        # Disqualify players who have already had a great season — defined as
        # finishing top-N at their position by PPR PPG in any prior season.
        if str(player_id) in self.established_producers:
            return None

        # Get player metadata
        player_metadata = {
            'age': player.get('age'),
            'years_exp': player.get('years_exp', 0)
        }

        # OPTIMIZED: Get previous season usage from cache (O(1) lookup)
        # OLD: prev_usage = get_player_previous_season_usage(player_id, self.season - 1) or {}
        prev_usage = self.usage_cache.get(player_id, {})

        # PPG ceiling: an established (2+ yr) player already producing at an elite
        # PPR/game rate has already broken out — exclude by RATE, so a hurt-but-
        # elite season (e.g. 7 games / 14 PPG) isn't missed by the top-N/ games-
        # floor producer set above. Young risers are exempt (a high rate is the
        # ascension we want to surface). Mirrors build_historical_scores.
        from data_building.breakout_engine.config import (
            ESTABLISHED_PPG_MIN_GAMES, established_ppg_ceiling,
        )
        _ppg_ceiling = established_ppg_ceiling(position, player.get('years_exp', 0))
        if (_ppg_ceiling is not None
                and float(prev_usage.get('games', 0)) >= ESTABLISHED_PPG_MIN_GAMES
                and float(prev_usage.get('ppr_ppg', 0)) >= _ppg_ceiling):
            return None

        # Check if player is a drafted rookie
        is_drafted_rookie = player.get('is_rookie', False) or player.get('draft_year') == self.season
        draft_capital = player.get('draft_capital')

        # Optional enrichment signals (callers may supply these)
        injury_status = player.get('injury_status')          # 'healthy'|'questionable'|'ir'|etc.
        injury_history = player.get('injury_history')        # {'games_missed_last_season': int, 'chronic': bool}
        air_yards_data = player.get('air_yards_data')        # {'vacated_air_yards': int, 'avg_depth_of_target': float}
        coaching_changes = player.get('coaching_changes')    # {'new_oc': bool, 'oc_prior_pass_rate': float, ...}
        qb_change_data = player.get('qb_change_data')        # {'qb_changed': bool, 'change_type': str, ...}

        # Calculate all component scores
        component_scores = {}
        component_details = {}
        # 1. Opportunity Opened (with cache + air yards quality signal)
        score, details = calculate_opportunity_opened_score(
            player_id, team, position, self.season,
            vacated_cache=self.db_cache['vacated'],
            air_yards_data=air_yards_data,
            # Incumbents aren't loaded in the live batch cache; arrivals still
            # provide partial contested-share dilution. The rebuild path (which
            # has full rosters) is authoritative for the displayed list.
            arrivals_cache=self.db_cache.get('arrivals'),
            player_prev_usage=prev_usage,
        )
        component_scores['opportunity_opened'] = score
        component_details['opportunity_opened'] = details

        # 2. Competition Removed (with cache + live depth-chart injury vacancy)
        # A starter injured ahead of this player on the live Sleeper depth chart
        # temporarily frees the role — fold it into competition_removed so it both
        # lifts the score and can flip the opportunity gate. Only available when a
        # live players map was supplied (never during historical rebuilds).
        depth_injury = self._depth_injury_for(player_id)
        score, details = calculate_competition_removed_score(
            player_id, team, position, self.season, prev_usage,
            departures_cache=self.db_cache['departures'],
            depth_injury=depth_injury,
        )
        component_scores['competition_removed'] = score
        component_details['competition_removed'] = details

        # 3. Competition Added Penalty (with cache)
        score, details = calculate_competition_added_penalty(
            player_id, team, position, self.season,
            arrivals_cache=self.db_cache['arrivals'],
            vacated_cache=self.db_cache['vacated']
        )
        component_scores['competition_added_penalty'] = score
        component_details['competition_added_penalty'] = details

        # 4. Team Environment (with cache + coaching/QB change signals)
        score, details = calculate_team_environment_score(
            team, position, self.season,
            team_stats_cache=self.team_stats_cache,
            coaching_changes=coaching_changes,
            qb_change_data=qb_change_data
        )
        component_scores['team_environment'] = score
        component_details['team_environment'] = details

        # 5. Player Readiness (with injury signals)
        score, details = calculate_player_readiness_score(
            player_id, position, self.season, player_metadata, prev_usage,
            is_drafted_rookie, draft_capital,
            injury_status=injury_status,
            injury_history=injury_history
        )
        component_scores['player_readiness'] = score
        component_details['player_readiness'] = details

        # 6. Role Trajectory
        score, details = calculate_role_trajectory_score(
            player_id, self.as_of_date, phase=self.phase,
            prev_usage=prev_usage, current_team=team, position=position
        )
        component_scores['role_trajectory'] = score
        component_details['role_trajectory'] = details

        # 7. Confidence
        # Estimate usage_variance from season-level data: high snap-share players in a
        # consistent role have low variance; rotational/injured players have high variance.
        games       = float(prev_usage.get('games') or 0)
        snap_share  = float(prev_usage.get('snap_share') or 0)
        if games < 4:
            usage_variance = 0.75   # tiny sample → unreliable
        elif snap_share >= 0.80:
            usage_variance = 0.12   # bell-cow / true starter → very consistent
        elif snap_share >= 0.60:
            usage_variance = 0.28   # solid starter
        elif snap_share >= 0.40:
            usage_variance = 0.45   # rotational
        else:
            usage_variance = 0.65   # depth / injured → inconsistent

        data_quality_metrics = {
            'has_efficiency_data': bool(prev_usage.get('yards_per_target') or prev_usage.get('yards_per_carry')),
            'has_advanced_metrics': bool(prev_usage),
            'has_usage_history': games > 0,
            'usage_variance': usage_variance,
        }

        score, details = calculate_confidence_score(
            player_id, prev_usage, self.phase, data_quality_metrics
        )
        component_scores['confidence'] = score
        component_details['confidence'] = details

        # Library profile gate (brief Steps 2/2b): Year 1/2 players who pass
        # their position's named-test profile qualify on profile.
        profile_gate = evaluate_library_profile(
            position, player.get('years_exp', 0), prev_usage
        )
        if profile_gate.get('path'):
            component_details['library_profile'] = profile_gate

        # Calculate aggregate score using phase-based weights
        aggregate_score = PhaseDetector.calculate_aggregate_score(
            component_scores, self.phase, profile_gate=profile_gate
        )

        # Generate explainability
        key_reasons = self.explainability_engine.generate_key_reasons(
            player_name, position, component_scores, component_details, self.phase
        )

        directional_trend = self.explainability_engine.determine_directional_trend(
            player_id, self.season, self.as_of_date,
            aggregate_score, component_scores['role_trajectory'], self.phase
        )

        # Generate transaction summaries
        transaction_summaries = self.transaction_analyzer.generate_transaction_summary(
            player_id, team, position
        )

        # Generate projected stats using LLM-based projection engine
        # Build role change deltas from component details
        opp_details = component_details.get('opportunity_opened', {})
        vacated_targets = opp_details.get('vacated_targets', 0)
        vacated_carries = opp_details.get('vacated_carries', 0)
        vacated_snap_share = opp_details.get('vacated_snap_share', 0)

        # Estimate the fraction of vacated opportunity this player will capture.
        # Logic: higher current snap share → player is already the next man up.
        # Position matters because RBs tend to capture more rushing opportunity than
        # WRs/TEs capture receiving opportunity (pass-game reps spread across the unit).
        prev_snap = float(prev_usage.get('snap_share') or 0) if prev_usage else 0.0
        if position == 'QB':
            opportunity_share = 0.90   # QBs absorb nearly all vacated pass attempts
        elif position == 'RB':
            if prev_snap >= 0.55:
                opportunity_share = 0.48   # featured back, next in line
            elif prev_snap >= 0.30:
                opportunity_share = 0.32   # committee back
            else:
                opportunity_share = 0.18   # depth
        elif position in ('WR', 'TE'):
            if prev_snap >= 0.70:
                opportunity_share = 0.40   # clear alpha / top TE
            elif prev_snap >= 0.45:
                opportunity_share = 0.27   # #2 receiver / flex TE
            else:
                opportunity_share = 0.16   # slot / depth
        else:
            opportunity_share = 0.25

        # PR3 de-stacking mirror: credit the contested share the opportunity
        # score computed (share_targets/share_carries) when present, instead of
        # gross vacated x snap tier; no cross-position spillover is added here.
        share_targets = opp_details.get('share_targets')
        share_carries = opp_details.get('share_carries')
        targets_delta = int(share_targets) if share_targets is not None else int(vacated_targets * opportunity_share)
        carries_delta = int(share_carries) if share_carries is not None else int(vacated_carries * opportunity_share)
        role_change = {
            'carries_delta': carries_delta,
            'targets_delta': targets_delta,
            'snap_share_delta': vacated_snap_share * opportunity_share,
            'routes_delta': int(targets_delta * 1.5)  # Rough estimate
        }

        # Build efficiency metrics from previous usage
        efficiency_metrics = None
        if prev_usage:
            efficiency_metrics = {
                'yards_per_carry': prev_usage.get('yards_per_carry'),
                'yards_per_target': prev_usage.get('yards_per_target'),
                'catch_rate': prev_usage.get('catch_rate')
            }

        # Get projection - uses LLM selectively for top candidates (score >= 70)
        projection = project_player_stats(
            player_info={
                'position': position,
                'team': team,
                'age': player_metadata.get('age')
            },
            previous_usage=prev_usage,
            efficiency_metrics=efficiency_metrics,
            role_change=role_change,
            breakout_score=aggregate_score,
        )

        # Extract projected usage for role classification
        projected_usage = projection.get('projected_usage', {})

        projected_role_tag = self.role_classifier.classify_role(
            position, projected_usage, component_details
        )

        # Multitask predictions require prior-season usage data to be meaningful.
        # Rookies have none, so we skip rather than produce misleading estimates.
        if is_drafted_rookie:
            multitask = {'hit_probability': None, 'cumulative_ppr': None, 'peak_ppr': None, 'season1_ppr': None}
        else:
            from .multitask_predictions import compute_multitask_predictions
            multitask = compute_multitask_predictions(
                position=position,
                breakout_score=aggregate_score,
                readiness_score=component_scores['player_readiness'],
                confidence_score=component_scores['confidence'],
                role_trajectory_score=component_scores['role_trajectory'],
                projected_usage=projected_usage,
                efficiency_metrics=efficiency_metrics,
                prev_usage=prev_usage,
                age=player_metadata.get('age'),
                opportunity_score=component_scores['opportunity_opened'],
                competition_removed_score=component_scores['competition_removed'],
                team_environment_score=component_scores['team_environment'],
                projected_season_ppr=(projection.get('fantasy_points', {}) or {}).get('ppr_total'),
            )

        # Persist projection values so the API and UI can derive PPG ranges
        # without needing extra DB columns.
        component_details['projections'] = {
            'season1_ppr': (
                round(multitask['season1_ppr'], 1)
                if multitask.get('season1_ppr') is not None else None
            ),
            'prev_ppr_ppg': round(float(prev_usage.get('ppr_ppg') or 0), 2),
        }

        # Create BreakoutCandidate object
        candidate = BreakoutCandidate(
            player_id=player_id,
            player_name=player_name,
            team=team,
            position=position,
            season=self.season,
            as_of_date=self.as_of_date,
            breakout_opportunity_score=round(aggregate_score, 1),
            opportunity_opened_score=round(component_scores['opportunity_opened'], 1),
            competition_removed_score=round(component_scores['competition_removed'], 1),
            competition_added_penalty=round(component_scores['competition_added_penalty'], 1),
            team_environment_score=round(component_scores['team_environment'], 1),
            player_readiness_score=round(component_scores['player_readiness'], 1),
            role_trajectory_score=round(component_scores['role_trajectory'], 1),
            confidence_score=round(component_scores['confidence'], 1),
            phase=self.phase,
            directional_trend=directional_trend,
            key_reasons=key_reasons,
            recent_transactions_affecting_player=transaction_summaries['recent_transactions_affecting_player'],
            vacated_usage_summary=transaction_summaries['vacated_usage_summary'],
            added_competition_summary=transaction_summaries['added_competition_summary'],
            projected_role_tag=projected_role_tag,
            component_details=component_details,
            hit_probability=round(multitask['hit_probability'], 3) if multitask['hit_probability'] is not None else None,
            cumulative_ppr=round(multitask['cumulative_ppr'], 1) if multitask['cumulative_ppr'] is not None else None,
            peak_ppr=round(multitask['peak_ppr'], 1) if multitask['peak_ppr'] is not None else None,
        )

        return candidate

    def save_scores(self, candidates: List[BreakoutCandidate]) -> int:
        """
        Save breakout scores to database.

        Args:
            candidates: List of BreakoutCandidate objects

        Returns:
            Number of rows saved
        """
        if not candidates:
            return 0

        # Convert to dictionaries for database storage
        score_dicts = [c.to_dict() for c in candidates]

        return save_breakout_scores(score_dicts)
