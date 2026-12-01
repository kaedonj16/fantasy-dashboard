"""
Defense-vs-position matchup ratings (recency FPA).

Methodology
-----------
For each defense and position, take the fantasy points the opposing
offense's position unit (all of its players at that position, summed)
scored in each of the defense's games this season. Weight those games
with a 4-game half-life (most recent game weighs most), shrink the
weighted points-allowed average toward the league average with a
constant 4 games of league-average evidence, and express the result as
a multiplier of the league average: 1.10 = allows 10% more than league
average (an easier matchup), .90 = 10% less.

This replaced the old player-baseline opponent-adjusted machinery
(opponent_adjusted_v1) after a walk-forward backtest over 2019-2025
found the per-player baselines added noise rather than signal, while
recency weighting + constant shrinkage was the best adjusted indicator
tested (see ~/workspace/schedule-rankings-backtest/REPORT.md).

Window
------
Current season only, regular season only, excluding the final-week
"rest" game (week 18, the modern analog of the old week-17 exclusion).
No completed games yet means no ratings: consumers fall back gracefully
rather than serving invented prior-season numbers.

Output
------
cache/matchup_ratings_s{season}.json:
    {
      "season": 2025, "through_week": 6, "method": "recency_fpa_v2",
      "generated_at": "...",
      "ratings": { "DEN": { "QB": {"adjusted_multiplier": .91, ...}, ... } }
    }

Run directly:  python -m data_building.matchup_ratings [season] [through_week]
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone

from utils.paths import CACHE_DIR

# Kickers are intentionally excluded: the nflverse weekly stats asset doesn't
# carry kicker fantasy points (fantasy_points_ppr is 0 for K), so a points-
# allowed rating would be meaningless. Consumers fall back to raw
# points-allowed for K.
POSITIONS = ("QB", "RB", "WR", "TE")
EXCLUDE_WEEKS = {18}            # modern analog of the old week-17 "rest" week

# Map historical/alternate abbreviations to the codes used by the schedule files.
_TEAM_ALIAS = {
    "JAC": "JAX", "LA": "LAR", "STL": "LAR", "OAK": "LV", "SD": "LAC",
    "WSH": "WAS", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU",
}


def _norm_team(t) -> str:
    t = (str(t) or "").upper().strip()
    return _TEAM_ALIAS.get(t, t)


def out_path(season: int, scoring_settings: dict | None = None) -> str:
    if scoring_settings is None:
        return os.path.join(str(CACHE_DIR), f"matchup_ratings_s{season}.json")
    from utils.defensive_matchup_ratings import scoring_profile_hash
    return os.path.join(str(CACHE_DIR),
                        f"matchup_ratings_s{season}_{scoring_profile_hash(scoring_settings)}.json")


# A deliberately bounded set.  These are application presets, not a scan of
# every connected league, so HTTP requests never trigger an nflverse build.
COMMON_SCORING_PROFILES = (
    ("standard/non-PPR", {"rec": 0.0}),
    ("half-PPR", {"rec": 0.5}),
    ("full PPR", {"rec": 1.0}),
    ("standard TEP", {"rec": 1.0, "bonus_rec_te": 0.5}),
)


def build_matchup_rating_profiles(season: int, *, builder=None, logger=print) -> list[dict]:
    """Build the mandatory default plus deduplicated common profile snapshots.

    Each optional profile is isolated so a scorer/source failure cannot block
    subsequent profiles (or remove the already-built default availability
    snapshot).  The returned/logged status intentionally contains no paths.
    """
    from utils.defensive_matchup_ratings import scoring_profile_hash
    use_real_builder = builder is None
    builder = builder or build_matchup_ratings
    jobs = [("default PPR", None), *COMMON_SCORING_PROFILES]
    # The unprofiled default is itself full PPR. Count its canonical hash for
    # deduplication, then materialize the profiled filename from the same result
    # instead of downloading and rating the same nflverse data a second time.
    default_hash = scoring_profile_hash({"rec": 1.0})
    seen = set()
    results_by_hash = {}
    statuses = []
    for label, settings in jobs:
        profile_hash = ("standard-ppr" if settings is None
                        else scoring_profile_hash(settings))
        dedupe_key = (default_hash if settings is None
                      else scoring_profile_hash(settings))
        if dedupe_key in seen:
            prior_result = results_by_hash.get(dedupe_key) or {}
            team_count = len(prior_result.get("ratings") or {})
            if use_real_builder and team_count and settings is not None:
                destination = out_path(season, settings)
                tmp = destination + ".tmp"
                with open(tmp, "w") as profile_file:
                    json.dump(prior_result, profile_file)
                os.replace(tmp, destination)
            logger(f"[matchup_ratings] profile hash={profile_hash} label={label} "
                   f"teams={team_count} status=deduplicated")
            statuses.append({"hash": profile_hash, "label": label, "team_count": team_count,
                             "status": "deduplicated",
                             "db_saved": bool(prior_result.get("db_saved"))})
            continue
        seen.add(dedupe_key)
        try:
            result = builder(season, scoring_settings=settings)
            team_count = len((result or {}).get("ratings") or {})
            status = "built" if team_count else "unavailable"
            entry = {"hash": profile_hash, "label": label,
                     "team_count": team_count, "status": status,
                     "db_saved": bool((result or {}).get("db_saved")) if team_count else False}
            if not team_count:
                entry["failure_reason"] = "builder returned no ratings"
            statuses.append(entry)
            if team_count:
                results_by_hash[dedupe_key] = result
            logger(f"[matchup_ratings] profile hash={profile_hash} label={label} "
                   f"teams={team_count} status={status}" +
                   (f" reason={entry['failure_reason']}" if "failure_reason" in entry else ""))
        except Exception as exc:
            entry = {"hash": profile_hash, "label": label, "team_count": 0,
                     "status": "failed", "failure_reason": str(exc),
                     "db_saved": False}
            statuses.append(entry)
            logger(f"[matchup_ratings] profile hash={profile_hash} label={label} "
                   f"teams=0 status=failed reason={exc}")
    return statuses


# Direct nflverse release assets. nfl_data_py (older versions) only reads the
# legacy player_stats/player_stats_{year} asset, which nflverse stopped updating
# after 2024, so recent seasons 404 there. nflverse moved weekly player stats to
# the `stats_player` release as `stats_player_week_{year}.parquet`. Try the
# likely current paths directly so the builder is version-proof.
_NFLVERSE_WEEKLY_URLS = (
    "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{year}.parquet",
    "https://github.com/nflverse/nflverse-data/releases/download/player_stats/stats_player_week_{year}.parquet",
    "https://github.com/nflverse/nflverse-data/releases/download/player_stats/player_stats_{year}.parquet",
)


def _load_weekly_year(year, pd, nfl=None):
    """Return a weekly-stats DataFrame for `year`, or None.

    Tries nfl_data_py first (if importable), then falls back to reading the
    nflverse release parquet directly, logging the specific failure per URL."""
    if nfl is not None:
        try:
            d = nfl.import_weekly_data([year])
            if d is not None and not d.empty:
                return d
        except Exception as e:
            print(f"[matchup_ratings] nfl_data_py {year} failed ({e}); trying nflverse direct")
    for url in _NFLVERSE_WEEKLY_URLS:
        u = url.format(year=year)
        try:
            d = pd.read_parquet(u)
            if d is not None and not d.empty:
                print(f"[matchup_ratings] {year} via {u}")
                return d
        except Exception as e:
            print(f"[matchup_ratings] {year} {u.rsplit('/', 2)[-2]}/{u.rsplit('/', 1)[-1]} -> {e}")
    return None


def _pick_col(df, *names):
    for n in names:
        if n in df.columns:
            return n
    return None


def _normalize_weekly(d, pd, scoring_settings=None):
    """Reduce a weekly-stats frame to a common schema, tolerating the differing
    column names of nfl_data_py vs. the raw nflverse `stats_player_week` asset.
    Returns columns: season, week, season_type, pos, team, opp, pts (or None)."""
    c_seas = _pick_col(d, "season")
    c_week = _pick_col(d, "week")
    c_pos  = _pick_col(d, "position", "pos")
    c_team = _pick_col(d, "recent_team", "team")
    c_opp  = _pick_col(d, "opponent_team", "opponent", "opp")
    c_pts  = _pick_col(d, "fantasy_points_ppr")
    c_styp = _pick_col(d, "season_type")
    if not all((c_seas, c_week, c_pos, c_team, c_opp, c_pts)):
        print(f"[matchup_ratings] unusable columns: {list(d.columns)[:25]}")
        return None
    def col(*names, default=0):
        picked = _pick_col(d, *names)
        return pd.to_numeric(d[picked], errors="coerce").fillna(default) if picked else default
    out = pd.DataFrame({
        "season": pd.to_numeric(d[c_seas], errors="coerce"),
        "week": pd.to_numeric(d[c_week], errors="coerce"),
        "season_type": d[c_styp].astype(str).str.upper() if c_styp else "REG",
        "pos": d[c_pos].astype(str).str.upper(),
        "team": d[c_team].map(_norm_team),
        "opp": d[c_opp].map(_norm_team),
        "pts": pd.to_numeric(d[c_pts], errors="coerce").fillna(0.0),
        "player_id": d[_pick_col(d, "player_id", "sleeper_id", "gsis_id")].astype(str)
                     if _pick_col(d, "player_id", "sleeper_id", "gsis_id") else d.index.astype(str),
        "snaps": col("offense_snaps", "snap_count"),
        "routes": col("routes", "routes_run"),
        "carries": col("carries", "rushing_attempts"),
        "targets": col("targets"),
        "attempts": col("attempts", "passing_attempts"),
    })
    if scoring_settings:
        from utils.fantasy_scoring import week_stat_points
        # nflverse exposes the underlying passing/rushing/receiving categories;
        # use the same scorer as the rest of the app for custom league profiles.
        out["pts"] = [week_stat_points(raw, scoring_settings, pos)
                      for raw, pos in zip(d.to_dict("records"), out["pos"])]
    return out


def build_matchup_ratings(season: int, through_week: int | None = None, save: bool = True,
                          scoring_settings: dict | None = None) -> dict:
    """Compute and atomically cache recency-weighted points-allowed ratings."""
    from utils.defensive_matchup_ratings import (
        recency_fpa_multiplier, scoring_profile_hash,
    )
    import pandas as pd
    try:
        import nfl_data_py as nfl
    except Exception:
        nfl = None

    # Current season only: the recency-FPA formula has no prior-season
    # component, so there is nothing to load from earlier years.
    frames = []
    d = _load_weekly_year(season, pd, nfl)
    if d is not None and not d.empty:
        nd = _normalize_weekly(d, pd, scoring_settings)
        if nd is not None and not nd.empty:
            frames.append(nd)
            print(f"[matchup_ratings] loaded {season}: {len(nd)} rows")
    if not frames:
        print("[matchup_ratings] no weekly data available")
        return {}
    df = pd.concat(frames, ignore_index=True)

    df = df[df["season"] == season]
    df = df[df["season_type"] == "REG"]
    df = df[df["pos"].isin(POSITIONS)]
    df = df[~df["week"].isin(EXCLUDE_WEEKS)]
    if through_week:
        df = df[df["week"] <= through_week]
    df = df.dropna(subset=["season", "week", "team", "opp"])
    if df.empty:
        return {}

    df = df.sort_values(["week"])
    # Position-unit totals: for each (defense, week, position), the total
    # points scored by the opposing offense's players at that position.
    units = df.groupby(["opp", "week", "pos"], as_index=False)["pts"].sum()
    # League average per position: the plain mean unit-game total.
    league_avg = {pos: float(vals.mean())
                  for pos, vals in units.groupby("pos")["pts"]}
    # Each defense's game totals per position, chronological (groupby on
    # week-sorted rows preserves order within each defense/position).
    games = defaultdict(lambda: defaultdict(list))
    for row in units.sort_values(["week"]).to_dict("records"):
        games[row["opp"]][row["pos"]].append(float(row["pts"]))
    completed = int(through_week or units["week"].max())
    ratings = {}
    for defense, positions in games.items():
        ratings[defense] = {}
        for pos, pos_games in positions.items():
            avg = league_avg.get(pos) or 0.
            result = recency_fpa_multiplier(pos_games, avg)
            if not result:
                continue
            mult = result["multiplier"]
            n = result["games"]
            ratings[defense][pos] = {
                "adjusted_multiplier": mult,
                "observed_multiplier": result["weighted_fpa"] / avg,
                "adjusted_percent": (mult - 1.) * 100.,
                "raw_allowed_per_game": result["raw_fpa"],
                "weighted_allowed_per_game": result["weighted_fpa"],
                "shrunk_allowed_per_game": result["shrunk_fpa"],
                "expected_opponent_points": avg,
                "adjusted_points_over_expected": result["shrunk_fpa"] - avg,
                "sample_size": n,
                "reliable_sample_weight": result["weight_sum"],
                "prior_weight": 4.,
                "confidence": "high" if n >= 8 else "medium" if n >= 4 else "low",
                "completed_through_week": completed,
                "prior_season_weight": 0.,
                "current_season_weight": 1.,
                "scoring_profile": scoring_profile_hash(scoring_settings or {"rec": 1}),
                "season": season,
                "fpts": round(result["raw_fpa"], 1),
                "n": n,
            }

    out = {
        "season": season,
        "through_week": completed,
        "scoring_profile": scoring_profile_hash(scoring_settings or {"rec": 1}),
        "method": "recency_fpa_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ratings": ratings,
    }
    if save:
        os.makedirs(str(CACHE_DIR), exist_ok=True)
        destination = out_path(season, scoring_settings) if scoring_settings else out_path(season)
        tmp = destination + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, destination)
        # The cron runs in an ephemeral container: the file above never
        # reaches the web service. Persist to the durable store so the
        # site actually serves this build; the cron checks db_saved and
        # fails the step when the default build was not persisted.
        try:
            from dashboard_services.matchup_ratings_store import (
                save_matchup_ratings as _db_save_matchup,
            )
            out["db_saved"] = bool(_db_save_matchup(season, out))
        except Exception as exc:
            out["db_saved"] = False
            print(f"[matchup_ratings] DB persist skipped: {exc}")
    return out


if __name__ == "__main__":
    import sys
    yr = int(sys.argv[1]) if len(sys.argv) > 1 else datetime.now().year
    tw = int(sys.argv[2]) if len(sys.argv) > 2 else None
    res = build_matchup_ratings(yr, tw)
    print(f"[matchup_ratings] season={yr} teams_rated={len(res.get('ratings', {}))} "
          f"through_week={res.get('through_week')} -> {out_path(yr)}")
