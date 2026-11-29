from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from data_building.rookie_pipeline.rookie_metric_derivations import (
    derive_explosive_run_rate,
    derive_nfl_passer_rating,
    derive_performance_vs_top_defenses,
    derive_player_level_sos,
    derive_routes_run_proxy,
    derive_true_early_declare,
)
from data_building.rookie_pipeline.rookie_storage import utc_now_iso


@dataclass
class RookieMetricSpec:
    name: str
    best_source_candidate: Optional[str] = None


def base_metric_payload(
    value: Any,
    season: int,
    source_name: str,
    source_type: str,
    source_url: Optional[str],
    confidence: float,
) -> Dict[str, Any]:
    return {
        "value": value,
        "season": season,
        "source_name": source_name,
        "source_type": source_type,
        "source_url": source_url,
        "confidence": confidence,
        "updated_at": utc_now_iso(),
    }


class RookieSource:
    source_name = "base"
    source_type = "manual"
    source_url: Optional[str] = None

    def fetch_player_season_metrics(
        self,
        player: Dict[str, Any],
        season_record: Dict[str, Any],
        requested_metrics: Iterable[RookieMetricSpec],
    ) -> Dict[str, Dict[str, Any]]:
        raise NotImplementedError


class ProspectSeasonStatsSource(RookieSource):
    """
    Direct source from normalized college season tables (rookie_prospect_source_data).

    DIRECT_MAP entries are tuples of (source_field, confidence) or plain strings
    (source_field only, default confidence 0.70). Entries with a callable value
    receive the season_record and return (computed_value, confidence).
    """

    source_name = "rookie_prospect_source_data"
    source_type = "api"

    # metric_name → source field name (or callable for inline computation)
    # Each entry is (field_or_callable, confidence)
    DIRECT_MAP: Dict[str, Any] = {
        # Use explicit eval snap counts when available; fall back to games_played.
        "snap_counts": (lambda sr: sr.get("eval_snap_counts", sr.get("games_played")), 0.78),
        # Charted-data mappings removed in model 3.17 (2026-11-29
        # ruling: PFF / Reception Perception consumer data is
        # personal/non-commercial only and must not feed the
        # product): alignment_slot_pct / _wide_pct / _inline_pct
        # (slot_rate / wide_rate / inline_rate), contested_catch_rate,
        # yac_per_att (yards_after_catch_per_reception), mtf_per_att
        # (avoided_tackles), explosive_run_rate (breakaway_percentage
        # / explosive_runs_10_plus), pass_block_snaps
        # (pass_block_rate), avg_depth_of_target, yprr,
        # success_rate_vs_press / _man / _zone,
        # contested_catch_rate_rp, tackle_break_rate,
        # route_target_rate. The pff_rushing_grade / pff_passing_grade
        # mappings (CFBD PPA mapped onto the PFF grade scale) are
        # also removed: the fields are PFF-named, their stored
        # history is mixed-vintage, and no grade reads them anymore.
        # PFF-only metrics dropped earlier (no free replacement):
        # pressure_to_sack_rate, adjusted_comp_pct, btt_rate,
        # big_time_throw_rate, drop_rate, grades_offense,
        # grades_pass_block, grades_pass_route, elusive_rating.
        # nfl_passer_rating is computed via derivation (see
        # DerivedRookieMetricsSource) from box-score data.
    }

    # QB-only metrics - skipped automatically for non-QB positions in fetch_player_season_metrics
    # (adjusted_comp_pct and twp_rate were removed when PFF was dropped)
    _QB_ONLY_METRICS = frozenset()

    # Inline calculations where we need more than one field
    # key → callable(season_record) → Optional[float]
    # (adjusted_comp_pct and twp_rate inlines removed: were PFF-only, no free replacement)
    _INLINE: Dict[str, Any] = {}
    _INLINE_CONFIDENCE: Dict[str, float] = {}

    # These vendor metrics are currently populated for the latest season only.
    # Restricting to the player's latest season avoids polluting older-season
    # metric timelines with guaranteed NULL lookups.
    # PFF-only metrics (drop_rate, pressure_to_sack_rate, adjusted_comp_pct,
    # btt_rate, big_time_throw_rate, grades_offense, grades_pass_block,
    # grades_pass_route, elusive_rating) were removed when PFF was dropped.
    _LATEST_SEASON_ONLY_METRICS = frozenset({
        "nfl_passer_rating",
    })

    def fetch_player_season_metrics(
        self,
        player: Dict[str, Any],
        season_record: Dict[str, Any],
        requested_metrics: Iterable[RookieMetricSpec],
    ) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        season = int(season_record.get("season") or player.get("draft_class_year") or 0)
        player_key = player.get("player_id") or player.get("name") or "unknown"
        position = (player.get("position") or "").upper()
        latest_season = max(
            (int(s.get("season") or 0) for s in (player.get("seasons") or []) if s.get("season") is not None),
            default=season,
        )

        for metric in requested_metrics:
            if metric.name in self._LATEST_SEASON_ONLY_METRICS and season != latest_season:
                continue

            # QB-only metrics must not be populated for other positions
            if metric.name in self._QB_ONLY_METRICS and position != "QB":
                continue

            # --- direct field map ---
            if metric.name in self.DIRECT_MAP:
                entry = self.DIRECT_MAP[metric.name]
                field, confidence = entry if isinstance(entry, tuple) else (entry, 0.70)
                raw_value = field(season_record) if callable(field) else season_record.get(field)
                if raw_value is not None:
                    out[metric.name] = base_metric_payload(
                        value=raw_value,
                        season=season,
                        source_name=self.source_name,
                        source_type=self.source_type,
                        source_url=self.source_url,
                        confidence=confidence,
                    )
                else:
                    continue

            # --- inline computation map ---
            if metric.name in self._INLINE and metric.name not in out:
                try:
                    computed = self._INLINE[metric.name](season_record)
                except Exception:
                    computed = None
                if computed is not None:
                    out[metric.name] = base_metric_payload(
                        value=computed,
                        season=season,
                        source_name=self.source_name,
                        source_type=self.source_type,
                        source_url=self.source_url,
                        confidence=self._INLINE_CONFIDENCE.get(metric.name, 0.55),
                    )

        return out


class DerivedRookieMetricsSource(RookieSource):
    """
    Derives rookie evaluation metrics from available college stats using
    deterministic formulas. See rookie_metric_derivations.py for each formula,
    its assumptions, and its stated confidence level.
    """

    source_name = "rookie_metric_derivations"
    source_type = "derived"

    def __init__(self, sportradar_index=None):
        # sportradar_index is a SportradarNCAAIndex or None
        self._sportradar_index = sportradar_index

    def _get_sportradar_season_count_and_derive_early_declare(self, player: Dict[str, Any]) -> Optional[bool]:
        """Set early_declare flag based on season count and determine early declaration."""
        if self._sportradar_index is None:
            # No Sportradar index available, fallback to original behavior
            return derive_true_early_declare(player)
        
        name = player.get("name", "")
        if not name:
            print(f"[DEBUG] No name for player")
            return derive_true_early_declare(player)
        
        # Get season data from Sportradar index
        from data_building.rookie_pipeline.sportradar_ncaa import _normalize_name
        normalized_name = _normalize_name(name)
        seasons_data = self._sportradar_index._data.get(normalized_name, {})
        
        season_count = len(seasons_data.keys())
        class_year = player.get("class_year") or player.get("experience", "")
        
        # Set early_declare flag based on season count
        # Exactly 3 seasons = early declare, anything else = not early declare
        early_declare_flag = (season_count == 3)
        

        # Update player dict with the calculated flag
        player_with_flag = player.copy()
        player_with_flag["early_declare"] = early_declare_flag
        
        result = derive_true_early_declare(player_with_flag, season_count)
        return result

    def fetch_player_season_metrics(
        self,
        player: Dict[str, Any],
        season_record: Dict[str, Any],
        requested_metrics: Iterable[RookieMetricSpec],
    ) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        season = int(season_record.get("season") or player.get("draft_class_year") or 0)
        position = (player.get("position") or "").upper()
        
        # Debug: Show what metrics are being requested
        metric_names = [m.name for m in requested_metrics]

        handlers = {
            # --- existing derivations ---
            "explosive_run_rate": lambda: derive_explosive_run_rate(season_record),
            "player_level_sos": lambda: derive_player_level_sos(season_record),
            "performance_vs_top_defenses": lambda: derive_performance_vs_top_defenses(season_record),
            "true_early_declare": lambda: (self._get_sportradar_season_count_and_derive_early_declare(player)),
            "routes_run": lambda: derive_routes_run_proxy(season_record, position),
            # adjusted_comp_pct and twp_rate DROPPED: were PFF-only, no free replacement.
            # Their derivation proxies are retained in rookie_metric_derivations.py
            # for potential future use but are not wired into the pipeline.
            # The charted-family proxy derivations (yprr, tprr,
            # yac_per_att, mtf_per_att, avg_depth_of_target) were
            # unwired in model 3.17: they manufactured the charted
            # metrics, or modeled estimates of them, and charted data
            # no longer feeds grades (2026-11-29 ruling). The proxy
            # functions remain in rookie_metric_derivations.py,
            # unwired, like the adjusted_comp_pct / twp_rate proxies.
            # Computed from box-score data, no PFF subscription needed
            "nfl_passer_rating": lambda: derive_nfl_passer_rating(season_record) if position == "QB" else None,
        }
        confidences = {
            "explosive_run_rate": 0.45,
            "player_level_sos": 0.55,
            "performance_vs_top_defenses": 0.40,
            "true_early_declare": 0.80,
            # routes_run uses receptions fallback when targets absent (CFBD)
            # → lower confidence than the targets-path to reflect extra indirection
            "routes_run": 0.30,
            "nfl_passer_rating": 0.95,
        }

        player_key = player.get("player_id") or player.get("name") or "unknown"

        for metric in requested_metrics:
            fn = handlers.get(metric.name)
            if not fn:
                continue
            try:
                value = fn()
            except Exception as exc:
                print(f"[derive_error] player={player_key} season={season} metric={metric.name}: {type(exc).__name__}: {exc}")
                value = None
            if value is None:
                # Log which inputs were present/missing for this derivation
                _DERIVE_INPUTS = {
                    "routes_run":  ["targets", "games_played"],
                    "yprr":        ["receiving_yards", "targets", "games_played"],
                    "tprr":        ["targets", "games_played"],
                    "yac_per_att": ["yds_per_carry", "rush_attempts"],
                    "mtf_per_att": ["yds_per_carry", "rush_attempts"],
                    "adjusted_comp_pct": ["completion_pct", "pass_attempts", "td_int_ratio"],
                    "twp_rate":    ["interceptions", "pass_attempts"],
                    "explosive_run_rate": ["yds_per_carry", "rush_attempts"],
                    "player_level_sos":   ["conference"],
                    "performance_vs_top_defenses": ["dominator_rating", "market_share_yards", "conference"],
                    "true_early_declare": [],
                }
                needed = _DERIVE_INPUTS.get(metric.name, [])
                missing_inputs = [f for f in needed if season_record.get(f) is None]
                present_inputs = {f: season_record.get(f) for f in needed if season_record.get(f) is not None}
                # print(
                #     f"[derive_null] player={player_key} season={season} metric={metric.name} "
                #     f"present={present_inputs} missing_inputs={missing_inputs}"
                # )
                continue
            # print(f"[derive_ok]   player={player_key} season={season} metric={metric.name} value={value!r}")
            out[metric.name] = base_metric_payload(
                value=value,
                season=season,
                source_name=self.source_name,
                source_type=self.source_type,
                source_url=self.source_url,
                confidence=confidences.get(metric.name, 0.5),
            )

        return out


class SportradarNCAAFBSource(RookieSource):
    """
    Real college stats from the Sportradar NCAAFB API.

    Provides routes_run, yprr, tprr, and snap_counts computed from real
    target counts - significantly more accurate than the CFBD-based proxies
    that must estimate routes from receptions.

    Requires a SportradarNCAAIndex built by build_sportradar_ncaa_index().
    When no index is provided (API key absent), this source returns {} for
    every player and the derivation sources handle coverage as before.
    """

    source_name = "sportradar_ncaafb"
    source_type = "api"

    # Metric → (confidence_with_targets, confidence_fallback)
    # routes_run: target-path uses real numerator; tprr baseline is still estimated
    # yprr: real yards ÷ estimated routes = good directional signal
    # tprr: targets ÷ estimated routes = close to baseline (less useful), low conf
    _METRIC_CONF: Dict[str, float] = {
        "routes_run": 0.60,
        "yprr":       0.58,
        "tprr":       0.40,
        "snap_counts": 0.85,
        "games_played": 0.90,
        "targets":    0.95,
    }

    def __init__(self, index=None):
        # index is a SportradarNCAAIndex or None
        self._index = index
        self._cache: Dict[Tuple[str, int], Dict[str, Any]] = {}  # (name, season) -> stats
        if index is None:
            print(f"[sportradar_ncaa] No index provided - likely no API key or index build failed")
        else:
            print(f"[sportradar_ncaa] Index provided with {len(index)} players")

    def fetch_player_season_metrics(
        self,
        player: Dict[str, Any],
        season_record: Dict[str, Any],
        requested_metrics: Iterable[RookieMetricSpec],
    ) -> Dict[str, Dict[str, Any]]:
        player_key = player.get("player_id") or player.get("name") or "unknown"
        season = int(season_record.get("season") or player.get("draft_class_year") or 0)

        if self._index is None:
            print(f"[sportradar_ncaa] no index available, returning empty dict")
            return {}

        name = player.get("name", "")
        season = int(season_record.get("season") or player.get("draft_class_year") or 0)
        pos = (player.get("position") or "").upper()
        
        # Check cache first
        cache_key = (name, season)
        cache_hit = cache_key in self._cache
        if cache_hit:
            sr_stats = self._cache[cache_key]
        else:
            sr_stats = self._index.get_season_stats(name, season)
            self._cache[cache_key] = sr_stats  # Cache even if None to avoid repeated calls

        if not sr_stats:
            return {}

        from data_building.rookie_pipeline.rookie_metric_derivations import (
            _TPRR_BASELINE,
            _RPRR_BASELINE,
        )

        out: Dict[str, Dict[str, Any]] = {}
        targets = sr_stats.get("targets")
        rec_yards = sr_stats.get("receiving_yards", 0) or 0
        games = sr_stats.get("games_played")

        baseline = _TPRR_BASELINE.get(pos)
        routes_estimated: Optional[float] = None
        _via_receptions = False
        if baseline and targets is not None and targets > 0:
            routes_estimated = round(targets / baseline, 1)

        if routes_estimated is None:
            receptions = sr_stats.get("receptions") or 0
            rprr_base = _RPRR_BASELINE.get(pos)
            if rprr_base and receptions > 0:
                routes_estimated = round(receptions / rprr_base, 1)
                _via_receptions = True

        player_key = player.get("player_id") or name

        for metric in requested_metrics:
            payload = None

            if metric.name == "routes_run":
                if routes_estimated is not None:
                    payload = base_metric_payload(
                        value=routes_estimated,
                        season=season,
                        source_name=self.source_name,
                        source_type=self.source_type,
                        source_url=None,
                        confidence=0.45 if _via_receptions else self._METRIC_CONF["routes_run"],
                    )

            elif metric.name == "yprr":
                if routes_estimated and routes_estimated > 0:
                    yprr = round(rec_yards / routes_estimated, 3)
                    payload = base_metric_payload(
                        value=yprr,
                        season=season,
                        source_name=self.source_name,
                        source_type=self.source_type,
                        source_url=None,
                        confidence=0.40 if _via_receptions else self._METRIC_CONF["yprr"],
                    )

            elif metric.name == "tprr":
                # tprr = targets / routes; routes derived from targets → result ≈ baseline.
                # Suppress when using receptions fallback: receptions / routes_from_receptions
                # would just recover the catch-rate baseline, not a meaningful target rate.
                if not _via_receptions and routes_estimated and routes_estimated > 0 and targets is not None:
                    tprr = round(targets / routes_estimated, 4)
                    if tprr > 0:
                        payload = base_metric_payload(
                            value=tprr,
                            season=season,
                            source_name=self.source_name,
                            source_type=self.source_type,
                            source_url=None,
                            confidence=self._METRIC_CONF["tprr"],
                        )

            elif metric.name == "snap_counts":
                if games is not None:
                    payload = base_metric_payload(
                        value=games,
                        season=season,
                        source_name=self.source_name,
                        source_type=self.source_type,
                        source_url=None,
                        confidence=self._METRIC_CONF["snap_counts"],
                    )

            elif metric.name == "games_played":
                if games is not None:
                    payload = base_metric_payload(
                        value=games,
                        season=season,
                        source_name=self.source_name,
                        source_type=self.source_type,
                        source_url=None,
                        confidence=self._METRIC_CONF.get("games_played", 0.8),
                    )

            elif metric.name == "targets":
                if targets is not None:
                    payload = base_metric_payload(
                        value=targets,
                        season=season,
                        source_name=self.source_name,
                        source_type=self.source_type,
                        source_url=None,
                        confidence=self._METRIC_CONF["targets"],
                    )

            if payload:
                out[metric.name] = payload

        return out


def rookie_metric_specs() -> List[RookieMetricSpec]:
    specs = [
        RookieMetricSpec("routes_run", "PFF College"),
        RookieMetricSpec("yprr", "PFF College"),
        RookieMetricSpec("tprr", "PFF College"),
        RookieMetricSpec("alignment_slot_pct", "Sports Info Solutions"),
        RookieMetricSpec("alignment_wide_pct", "Sports Info Solutions"),
        RookieMetricSpec("alignment_inline_pct", "Sports Info Solutions"),
        RookieMetricSpec("contested_catch_rate", "PFF College"),
        RookieMetricSpec("avg_depth_of_target", "PFF College"),
        RookieMetricSpec("drop_rate", "PFF College"),
        RookieMetricSpec("yac_per_att", "PFF College"),
        RookieMetricSpec("mtf_per_att", "PFF College"),
        RookieMetricSpec("explosive_run_rate", "TruMedia"),
        RookieMetricSpec("big_time_throw_rate", "PFF College"),
        RookieMetricSpec("pass_block_snaps", "PFF College"),
        RookieMetricSpec("pressures_allowed", "PFF College"),
        RookieMetricSpec("pressure_to_sack_rate", "PFF College"),
        RookieMetricSpec("adjusted_comp_pct", "PFF College"),
        RookieMetricSpec("btt_rate", "PFF College"),
        RookieMetricSpec("grades_offense", "PFF College"),
        RookieMetricSpec("grades_pass_block", "PFF College"),
        RookieMetricSpec("elusive_rating", "PFF College"),
        RookieMetricSpec("pff_rushing_grade", "PFF College"),
        RookieMetricSpec("pff_passing_grade", "PFF College"),
        RookieMetricSpec("nfl_passer_rating", "PFF College"),
        RookieMetricSpec("twp_rate", "PFF College"),
        RookieMetricSpec("epa_clean", "CFBData play-by-play"),
        RookieMetricSpec("epa_pressured", "CFBData play-by-play"),
        RookieMetricSpec("time_to_throw", "PFF College"),
        RookieMetricSpec("player_level_sos", "CFBData advanced team stats"),
        RookieMetricSpec("performance_vs_top_defenses", "CFBData game-level stats"),
        RookieMetricSpec("snap_counts", "PFF College"),
        RookieMetricSpec("games_played", "Sportradar NCAAFB"),
        RookieMetricSpec("targets", "Sportradar NCAAFB"),
        RookieMetricSpec("true_early_declare", "NFL Draft declaration tracker"),
        RookieMetricSpec("injury_flags", "Draft Sharks college injuries"),
    ]
    return specs
