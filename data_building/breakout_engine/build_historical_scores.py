"""
Build historical breakout opportunity scores for backtesting.

Uses nfl_data_py to reconstruct player usage and roster changes for past
seasons (2022, 2023) and runs the same component calculators that power
the live engine, producing scores you can evaluate with backtest_multitask.py.

How it works
------------
For each prediction season N (e.g. N=2023):
  1. Aggregate season N-1 weekly stats (targets, carries, yards, PPR) per player.
  2. Load snap percentages from season N-1 snap counts (available 2022+).
  3. Detect team changes (N-1 → N) from seasonal rosters — players who moved
     teams between seasons, plus rookies entering the league.
  4. Build vacated-opportunity, departures, and arrivals caches from step 3.
  5. Compute team-level offensive stats from N-1 weekly data.
  6. Run all 7 component calculators with pre-built caches (no DB reads needed
     for the competition/opportunity signals).
  7. Save to breakout_opportunity_scores with season=N, as_of_date=N-03-01.

After running, backtest_multitask.py --season N compares these scores against
actual outcomes from cache/player_history/usage_rows_{N+1}.json.

Season labeling convention
--------------------------
The backtest script loads outcomes from usage_rows_{season+1}.json, so
season=N scores must predict the N+1 NFL season.  This script therefore
uses N stats and N→N+1 roster changes to build scores labelled season=N.

  --season 2022 → uses 2022 stats + 2022→2023 roster changes
                   predicts 2023 performance
                   evaluated by: backtest --season 2022 vs usage_rows_2023.json

  --season 2023 → uses 2023 stats + 2023→2024 roster changes
                   predicts 2024 performance
                   evaluated by: backtest --season 2023 vs usage_rows_2024.json

Usage
-----
    python data_building/breakout_engine/build_historical_scores.py
    python data_building/breakout_engine/build_historical_scores.py --seasons 2022 2023
    python data_building/breakout_engine/build_historical_scores.py --season 2023 --dry-run
    python data_building/breakout_engine/build_historical_scores.py --season 2023 --min-score 30
"""
from __future__ import annotations

import logging
import argparse
import json
import math
import os
import sys
from datetime import date
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dotenv import load_dotenv
load_dotenv()

# openai is not installed in this environment but is transitively imported
# by the breakout engine's projections module (LLM projections). Mock it
# so the standalone historical build script can import component calculators
# without the full stack dependency.
from unittest.mock import MagicMock as _MagicMock
for _mod in ("openai", "openai.types", "openai.types.chat"):
    sys.modules.setdefault(_mod, _MagicMock())

POSITIONS = ("QB", "RB", "WR", "TE")

# Only the columns the weekly aggregation actually reads. import_weekly_data
# returns ~50 columns; loading all six seasons of the full frame at once is the
# breakout build's memory peak (it OOM'd the 512Mi cron). Restricting the read
# to these 19 columns roughly halves the raw frame with zero logic change.
_WEEKLY_COLS = [
    "player_id", "player_name", "position", "recent_team", "season",
    "season_type", "week", "targets", "carries", "receptions",
    "receiving_yards", "receiving_tds", "rushing_yards", "rushing_tds",
    "attempts", "passing_yards", "passing_tds", "interceptions",
    "fantasy_points_ppr",
    # Named-test library legs: air yards feed the adjusted air share;
    # first downs feed the readiness FD efficiency buckets.
    "receiving_air_yards", "receiving_first_downs", "rushing_first_downs",
]


def load_archetype_cache(season: int) -> dict[str, dict]:
    """Load PFF-style archetype profiles for a season, keyed by sleeper_id.

    Reads cache/archetype_{season}.json (produced by
    scripts/export_archetype_cache.py). Returns {} when absent so the build runs
    fine without archetype context — role-fit labels are simply omitted.
    """
    path = Path("cache") / f"archetype_{season}.json"
    if not path.exists():
        print(f"  [archetype] no cache at {path} — role-fit labels disabled")
        return {}
    try:
        data = json.loads(path.read_text())
        players = data.get("players", data) if isinstance(data, dict) else {}
        print(f"  [archetype] loaded {len(players)} player profiles for {season}")
        return players
    except Exception as e:
        print(f"  [archetype] failed to load {path}: {e}")
        return {}

# nfl_data_py team abbreviations (2021+ post-relocation era)
VALID_TEAMS = frozenset({
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN",
    "DET", "GB",  "HOU", "IND", "JAX", "KC",  "LA",  "LAC", "LV",  "MIA",
    "MIN", "NE",  "NO",  "NYG", "NYJ", "PHI", "PIT", "SEA", "SF",  "TB",
    "TEN", "WAS",
})

# Seasons where nfl_data_py snap counts are available. Verified by download
# back to 2016 (study addendum, 2026-12-30): the old {2022, 2023, 2024}
# hardcode did not block old-season builds, but it scored them snap-blind
# (snap_share 0, readiness share flag dark, ~5.4 points light per player),
# so every season the data supports is listed.
SNAP_COUNT_SEASONS = set(range(2016, 2026))

# Phase for all historical scores (pre-season offseason prediction)
HIST_PHASE = "offseason"


# ==============================================================================
# DATA LOADING
# ==============================================================================

def _safe(val, default=0):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return val


def _pick_to_round(pick_number) -> int:
    if pick_number is None or (isinstance(pick_number, float) and math.isnan(pick_number)):
        return 7
    return min(7, max(1, (int(pick_number) - 1) // 32 + 1))


def load_rosters(seasons: list[int]) -> tuple[dict[int, dict[str, dict]], dict[str, str], dict[str, str]]:
    """
    Load seasonal rosters from nfl_data_py.

    Returns:
      rosters_by_season: {season → {gsis_id → roster_entry}}
      gsis_to_sleeper:   {gsis_id → sleeper_id}
      pfr_to_gsis:       {pfr_id  → gsis_id}
    """
    import nfl_data_py as nfl

    print(f"  Loading rosters for {seasons}...")
    rosters = nfl.import_seasonal_rosters(seasons)
    skill = rosters[rosters["position"].isin(POSITIONS)].copy()
    # Keep latest week per player per season to get the most recent team
    skill = skill.sort_values("week", ascending=False).drop_duplicates(["player_id", "season"])

    rosters_by_season: dict[int, dict] = {}
    gsis_to_sleeper: dict[str, str] = {}
    pfr_to_gsis: dict[str, str] = {}

    for _, row in skill.iterrows():
        gsis_id = str(row["player_id"])
        season = int(row["season"])
        sleeper_id = str(row["sleeper_id"]) if _safe(row.get("sleeper_id"), None) is not None else None
        pfr_id = str(row["pfr_id"]) if _safe(row.get("pfr_id"), None) is not None else None

        if sleeper_id and sleeper_id not in ("None", "nan"):
            gsis_to_sleeper[gsis_id] = sleeper_id
        if pfr_id and pfr_id not in ("None", "nan"):
            pfr_to_gsis[pfr_id] = gsis_id

        entry = {
            "gsis_id": gsis_id,
            "sleeper_id": sleeper_id,
            "pfr_id": pfr_id,
            "name": str(row["player_name"]),
            "team": str(row["team"]),
            "position": str(row["position"]),
            "age": float(row["age"]) if _safe(row.get("age"), None) is not None else None,
            "years_exp": int(_safe(row.get("years_exp"), 0)),
            "draft_number": _safe(row.get("draft_number"), None),
            "entry_year": _safe(row.get("entry_year"), None),
            "rookie_year": _safe(row.get("rookie_year"), None),
        }
        rosters_by_season.setdefault(season, {})[gsis_id] = entry

    print(f"  Rosters: {sum(len(v) for v in rosters_by_season.values())} records across {len(seasons)} seasons")

    # Apply manual roster overrides (transactions not yet in nfl_data_py).
    # Files: cache/roster_overrides_{season}.json — one JSON array per target season.
    # Each entry may:
    #   - change a team:   {player_id, to_team, player_name, position}
    #   - add a returning player missing from nfl_data_py's current-season data:
    #     {player_id, to_team, player_name, position, carry_forward: true}
    #     The entry is copied from the immediately prior season's roster.
    all_season_rosters = {s: rosters_by_season.get(s, {}) for s in seasons}
    for season in seasons:
        override_path = Path("cache") / f"roster_overrides_{season}.json"
        if not override_path.exists():
            continue
        with open(override_path) as _f:
            overrides = json.load(_f)
        season_rosters = rosters_by_season.setdefault(season, {})
        applied = 0
        for ov in overrides:
            if ov.get("_note"):
                pass  # comment field, skip
            gsis_id  = ov.get("player_id")
            to_team  = ov.get("to_team")
            if not gsis_id or not to_team:
                continue
            if gsis_id in season_rosters:
                old_team = season_rosters[gsis_id]["team"]
                season_rosters[gsis_id]["team"] = to_team
                print(f"  Override: {ov.get('player_name', gsis_id)} {old_team}→{to_team} ({season})")
                applied += 1
            elif ov.get("carry_forward"):
                # Player absent from nfl_data_py's season data — carry forward their
                # entry from the prior season with the specified team.
                prior = rosters_by_season.get(season - 1, {}).get(gsis_id)
                if prior:
                    entry = dict(prior)
                    entry["team"] = to_team
                    season_rosters[gsis_id] = entry
                    # Maintain the sleeper↔gsis map
                    if prior.get("sleeper_id"):
                        gsis_to_sleeper.setdefault(gsis_id, prior["sleeper_id"])
                    print(f"  Override (carry-fwd): {ov.get('player_name', gsis_id)} → {to_team} ({season})")
                    applied += 1
                else:
                    print(f"  Override WARNING: {ov.get('player_name', gsis_id)} not in prior-season rosters, cannot carry forward")
        if applied:
            print(f"  Applied {applied} roster override(s) for {season}")

    return rosters_by_season, gsis_to_sleeper, pfr_to_gsis


def _load_usage_season_from_cache(
    season: int, sleeper_to_gsis: dict[str, str]
) -> dict[str, dict]:
    """
    Load one season's usage from cache/player_history/usage_rows_{season}.json,
    normalised to the same GSIS-keyed season-total format produced by load_usage_stats.
    The cache files (from the live ingestion pipeline) store per-game averages;
    this function converts them to season totals.
    """
    cache_path = Path("cache/player_history") / f"usage_rows_{season}.json"
    if not cache_path.exists():
        return {}
    with open(cache_path) as f:
        rows = json.load(f)

    result: dict[str, dict] = {}
    for r in rows:
        sleeper_id = str(r.get("id") or "")
        gsis_id = sleeper_to_gsis.get(sleeper_id)
        if not gsis_id:
            continue
        u = r.get("usage") or {}
        games = max(int(u.get("games") or 1), 1)

        avg_targets    = float(u.get("avg_targets") or 0)
        avg_carries    = float(u.get("avg_carries") or 0)
        avg_pass_att   = float(u.get("avg_pass_att") or 0)
        avg_rec_yards  = float(u.get("avg_rec_yards") or 0)
        avg_rush_yards = float(u.get("avg_rush_yards") or 0)
        avg_receptions = float(u.get("avg_receptions") or 0)
        avg_rec_tds    = float(u.get("avg_rec_tds") or 0)
        avg_rush_tds   = float(u.get("avg_rush_tds") or 0)
        snap_share     = float(u.get("avg_off_snap_pct") or 0)
        ppr_ppg        = float(u.get("ppr_ppg") or 0)

        # Actual totals only (named-test brief Step 1): partial seasons are
        # NO LONGER projected to a full 17 games. The old projection fed
        # readiness denominators the player never earned; sample-confidence
        # shrinkage keys off actual games played instead. Prefer the
        # explicit season total when the cache carries one.
        targets       = int(float(u.get("total_targets") or 0) or round(avg_targets * games))
        carries       = round(avg_carries  * games)
        pass_attempts = round(avg_pass_att * games)

        ypt = round(avg_rec_yards  / avg_targets    , 2) if avg_targets > 0    else 0.0
        ypc = round(avg_rush_yards / avg_carries    , 2) if avg_carries > 0    else 0.0
        cr  = round(avg_receptions / avg_targets    , 3) if avg_targets > 0    else 0.0

        result[gsis_id] = {
            "gsis_id": gsis_id,
            # `or ""` (not a .get default) because these keys exist with a null
            # value for players missing from players_index — a bare default only
            # fires on absent keys, leaving None to crash the .lower() below.
            "name": r.get("name") or "",
            "team": r.get("team") or "",
            "position": r.get("position") or "",
            "season": season,
            "games": games,
            "targets": targets,
            "carries": carries,
            "receptions": round(avg_receptions * games),
            "receiving_yards": round(avg_rec_yards * games, 1),
            "rushing_yards": round(avg_rush_yards * games, 1),
            "pass_attempts": pass_attempts,
            "snap_share": snap_share,
            "avg_off_snap_pct": snap_share,
            "ppr_ppg": ppr_ppg,
            "ppr_total": round(ppr_ppg * games, 1),
            "yards_per_target": ypt,
            "yards_per_carry": ypc,
            "catch_rate": cr,
            "target_share": float(u.get("target_share") or 0),
            "opportunity_share": float(u.get("target_share") or 0),
            # Adjusted (games-played) shares pass through when the ingestion
            # pipeline emitted them; absent stays absent (no signal), the
            # readiness legs and profile gates never fabricate them.
            **{k: float(u[k]) for k in (
                "adj_target_share", "adj_air_share",
                "adj_carry_share", "adj_rec_yd_share")
               if u.get(k) is not None},
            "avg_targets": avg_targets,
            "avg_carries": avg_carries,
            "avg_receptions": avg_receptions,
            "avg_rec_yards": avg_rec_yards,
            "avg_rush_yards": avg_rush_yards,
            "avg_rec_tds": avg_rec_tds,
            "avg_rush_tds": avg_rush_tds,
        }

    # Enrich with intra-season H1/H2 split for trend detection
    split_by_team_name = _load_weekly_split_stats(season)
    for gsis_id, entry in result.items():
        key = (entry.get("team") or "", (entry.get("name") or "").lower())
        split = split_by_team_name.get(key)
        if split:
            entry.update(split)

    return result


def _load_weekly_split_stats(season: int) -> dict[tuple, dict]:
    """
    Compute H1 (weeks 1-8) / H2 (weeks 9-17) splits from weekly cache files.
    Returns dict keyed by (team, lowercase_player_name).
    Used for trend detection: a player whose H2 PPR is ≥20% above H1 gets their
    H2 per-game rates projected forward as their baseline.
    """
    stats_dir = Path("cache/stats")
    raw: dict[tuple, dict] = {}

    for week in range(1, 18):
        path = stats_dir / f"week_stats_s{season}_w{week}.json"
        if not path.exists():
            continue
        half = "h1" if week <= 8 else "h2"
        with open(path) as f:
            data = json.load(f)
        for team, positions in data.items():
            for _pos, players in positions.items():
                for name, stats in players.items():
                    key = (team, name.lower())
                    e = raw.setdefault(key, {
                        "h1_carries": 0, "h1_rec": 0,
                        "h1_rush_yds": 0.0, "h1_rec_yds": 0.0,
                        "h1_rush_td": 0.0, "h1_rec_td": 0.0, "h1_games": 0,
                        "h2_carries": 0, "h2_rec": 0,
                        "h2_rush_yds": 0.0, "h2_rec_yds": 0.0,
                        "h2_rush_td": 0.0, "h2_rec_td": 0.0, "h2_games": 0,
                    })
                    e[f"{half}_carries"]  += int(stats.get("rush_att") or 0)
                    e[f"{half}_rec"]      += int(stats.get("rec") or 0)
                    e[f"{half}_rush_yds"] += float(stats.get("rush_yds") or 0)
                    e[f"{half}_rec_yds"]  += float(stats.get("rec_yds") or 0)
                    e[f"{half}_rush_td"]  += float(stats.get("rush_td") or 0)
                    e[f"{half}_rec_td"]   += float(stats.get("rec_td") or 0)
                    e[f"{half}_games"]    += 1

    result: dict[tuple, dict] = {}
    for key, e in raw.items():
        h1g = max(e["h1_games"], 1)
        h2g = max(e["h2_games"], 1)

        def _ppr_ppg(half: str, games: int) -> float:
            return (
                e[f"{half}_rec"]
                + e[f"{half}_rec_yds"] * 0.1
                + e[f"{half}_rec_td"]  * 6
                + e[f"{half}_rush_yds"] * 0.1
                + e[f"{half}_rush_td"]  * 6
            ) / games

        h1_ppr = _ppr_ppg("h1", h1g)
        h2_ppr = _ppr_ppg("h2", h2g)
        trend_factor = round(h2_ppr / max(h1_ppr, 1.0), 3) if h1_ppr >= 1.0 else 1.0

        result[key] = {
            "h1_ppr_ppg":    round(h1_ppr, 2),
            "h1_games":      e["h1_games"],
            "h2_ppr_ppg":    round(h2_ppr, 2),
            "h2_carries_pg": round(e["h2_carries"] / h2g, 2),
            "h2_rec_pg":     round(e["h2_rec"] / h2g, 2),
            "h2_games":      e["h2_games"],
            "trend_factor":  trend_factor,
        }
    return result


# ==============================================================================
# INJURY-VACANCY PRIOR ADJUSTMENT
# ==============================================================================
# Opportunity opened by a teammate's absence is not the same as opportunity
# that was earned: when the players ahead of a candidate miss games and then
# return (they are still on the team's roster for the target season), the
# candidate's role reverts. A prior built in those weeks overstates the role
# he actually holds. This adjustment re-bases a player-season's volume
# metrics (targets / carries / receptions / pass attempts / PPR PPG) on the
# weeks where the returning players ahead of him were ACTIVE, blended by his
# vacancy exposure.
#
# Role is measured by usage, never snaps (a player can run routes all game
# and never be thrown to): QB = pass attempts, RB = carries + targets,
# WR/TE = targets. Snap counts are used only to decide whether a player
# appeared in a given week. The discount scales with the returning players'
# own role size: exposure is the share of the ahead-group's baseline usage
# rate that was missing, so a WR4 vaulted to WR1 by two returning stars is
# discounted far more than a WR3 who stepped up one rung in a thin room.
# Absences by players who LEFT (not on the target-season roster) are not
# discounted: that vacancy is durable and is already credited through the
# departures / vacated-opportunity logic.

def _role_usage_value(position: str, targets: float, carries: float,
                      attempts: float) -> float:
    if position == "QB":
        return attempts
    if position == "RB":
        return carries + targets
    return targets


def compute_vacancy_adjustments(player_weeks, appearances, target_roster):
    """Re-based per-game volume metrics for vacancy-inflated player-seasons.

    player_weeks: iterable of dicts with keys pid, season, team, position,
        week, targets, carries, receptions, attempts, ppr (one row per
        player-week; missing weeks count as zero usage).
    appearances: set of (season, pid, week) the player actually appeared in
        (snap-based where available). Players absent from the set fall back
        to the weeks present in player_weeks.
    target_roster: {pid: team} for the FOLLOWING season; only absences by
        ahead players still on this team next season count as vacancy.

    Returns {(pid, season, team): {"exposure": float, "adj_pg": {...}}}
    with per-game adjusted targets/carries/receptions/attempts/ppr.
    Only player-seasons with exposure >= 0.10 are returned.
    """
    from collections import defaultdict

    weeks_by_player: dict[tuple, dict[int, dict]] = defaultdict(dict)
    team_weeks: dict[tuple, set] = defaultdict(set)
    groups: dict[tuple, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in player_weeks:
        key = (r["pid"], int(r["season"]), r["team"])
        weeks_by_player[key][int(r["week"])] = r
        team_weeks[(int(r["season"]), r["team"])].add(int(r["week"]))
        groups[(int(r["season"]), r["team"], r["position"])][r["pid"]] += \
            _role_usage_value(r["position"], float(r.get("targets") or 0),
                              float(r.get("carries") or 0),
                              float(r.get("attempts") or 0))

    apps_index: dict[tuple, set] = defaultdict(set)
    for (s, p, w) in appearances:
        apps_index[(s, p)].add(w)

    def _apps_of(season, team, pid):
        return apps_index.get((season, pid), set()) or set(
            weeks_by_player.get((pid, season, team), {}))

    def _usage_in(pid, season, team, weeks):
        rows = weeks_by_player.get((pid, season, team), {})
        return [
            _role_usage_value(rows[w]["position"],
                              float(rows[w].get("targets") or 0),
                              float(rows[w].get("carries") or 0),
                              float(rows[w].get("attempts") or 0))
            if w in rows else 0.0
            for w in weeks
        ]

    metrics = ("targets", "carries", "receptions", "attempts", "ppr")
    out: dict[tuple, dict] = {}
    for (season, team, position), totals in groups.items():
        for pid in totals:
            key = (pid, season, team)
            rows = weeks_by_player.get(key, {})
            app_weeks = sorted(_apps_of(season, team, pid))
            if len(app_weeks) < 3:
                continue
            # Who is ahead of this player? Decided by the HEALTHY hierarchy:
            # in the weeks both players appeared, the ahead player is the
            # one with the higher usage rate. (Season totals mis-rank a
            # star who missed half the year below his own fill-in, and
            # per-appearance rates mis-rank a fill-in QB who throws more
            # per start than the starter did.) Players who never overlapped
            # (the QB starter/backup shape) fall back to season totals,
            # then to who appeared first.
            ahead = {}
            for other, other_total in totals.items():
                if other == pid:
                    continue
                other_apps = _apps_of(season, team, other)
                overlap = sorted(set(app_weeks) & other_apps)
                if overlap:
                    o_rate = sum(_usage_in(other, season, team, overlap)) / len(overlap)
                    c_rate = sum(_usage_in(pid, season, team, overlap)) / len(overlap)
                    if o_rate > c_rate + 1e-9:
                        ahead[other] = o_rate
                elif other_total > totals[pid] + 1e-9 or (
                        other_apps and min(other_apps) < min(app_weeks)):
                    ahead[other] = other_total / max(len(other_apps), 1)
            ahead_total = sum(ahead.values())
            if ahead_total <= 0:
                continue
            staying = {p: r for p, r in ahead.items()
                       if target_roster.get(p) == team}
            if not staying:
                continue
            vacs = []
            clean_weeks, all_weeks = [], []
            for w in app_weeks:
                missing = sum(
                    r for p, r in staying.items()
                    if w not in apps_index.get((season, p), ())
                    and w not in weeks_by_player.get((p, season, team), {})
                )
                v = missing / ahead_total
                vacs.append(v)
                row = rows.get(w)
                vals = {m: float((row or {}).get(m) or 0) for m in metrics}
                all_weeks.append(vals)
                if v == 0:
                    clean_weeks.append(vals)
            exposure = sum(vacs) / len(vacs) if vacs else 0.0
            if exposure < 0.10:
                continue
            raw_pg = {m: sum(v[m] for v in all_weeks) / len(all_weeks)
                      for m in metrics}
            if len(clean_weeks) >= 2:
                clean_pg = {m: sum(v[m] for v in clean_weeks) / len(clean_weeks)
                            for m in metrics}
                adj_pg = {m: (1 - exposure) * raw_pg[m] + exposure * clean_pg[m]
                          for m in metrics}
            elif exposure >= 0.4:
                # No (or almost no) clean baseline: the whole prior is a
                # fill-in sample (e.g. a backup QB whose only starts came
                # while the starter was out). Shrink toward zero by the
                # exposure share rather than crediting a starter baseline.
                adj_pg = {m: raw_pg[m] * (1 - exposure) for m in metrics}
            else:
                continue
            out[key] = {"exposure": round(exposure, 3), "adj_pg": adj_pg}
    return out


def load_usage_stats(
    seasons: list[int],
    pfr_to_gsis: dict[str, str],
    gsis_to_sleeper: dict[str, str] | None = None,
    target_rosters: dict[int, dict[str, str]] | None = None,
) -> dict[int, dict[str, dict]]:
    """
    Load nfl_data_py weekly + snap count data and aggregate to per-player,
    per-season totals, keyed by GSIS player ID.

    Falls back to cache/player_history/usage_rows_{season}.json for any season
    whose parquet file is not yet available on nfl_data_py (e.g. the current
    season shortly after it ends).  Pass gsis_to_sleeper so the cache fallback
    can reverse-map sleeper IDs → GSIS IDs.

    When target_rosters ({stats_season: {gsis_id: team}} for the FOLLOWING
    season) is provided, per-season volume metrics are re-based for
    injury-vacancy inflation via compute_vacancy_adjustments: usage built
    while returning players ahead of the candidate were out is discounted
    toward his usage in the weeks they were active. Cache-fallback seasons
    have no weekly data and are left unadjusted.
    """
    import nfl_data_py as nfl

    sleeper_to_gsis: dict[str, str] = {v: k for k, v in (gsis_to_sleeper or {}).items()}
    # The roster-derived crosswalk above can miss or mis-map players — notably
    # duplicate surnames (two McMillans), where a cache player's usage gets
    # attributed to the wrong GSIS and a 4-game season reads as a full one. Prefer
    # the authoritative nfl_data_py import_ids crosswalk, which resolves sleeper IDs
    # cleanly; it wins over the roster-derived entries.
    try:
        from data_building.external_data.nflverse_metrics import _gsis_to_sleeper
        _authoritative = {v: k for k, v in (_gsis_to_sleeper() or {}).items()}
        if _authoritative:
            sleeper_to_gsis = {**sleeper_to_gsis, **_authoritative}
    except Exception as _e:
        print(f"  [load_usage_stats] import_ids crosswalk unavailable ({_e}); using roster crosswalk")

    # ── 1. Determine which seasons are available on nfl_data_py ──────────────
    nfl_seasons   = list(sorted(seasons))
    cache_seasons: list[int] = []

    print(f"  Loading weekly data for {nfl_seasons}...")
    try:
        weekly_raw = nfl.import_weekly_data(nfl_seasons, columns=_WEEKLY_COLS)
    except Exception:
        # Find the unavailable season(s) by probing individually
        ok: list[int] = []
        fail: list[int] = []
        for s in nfl_seasons:
            try:
                nfl.import_weekly_data([s], columns=_WEEKLY_COLS)
                ok.append(s)
            except Exception:
                fail.append(s)
        cache_seasons.extend(fail)
        nfl_seasons = ok
        if fail:
            print(f"  nfl_data_py unavailable for seasons {fail}; loading those from local cache")
        weekly_raw = nfl.import_weekly_data(nfl_seasons, columns=_WEEKLY_COLS) if nfl_seasons else None

    # ── 2. Aggregate nfl_data_py weekly data ─────────────────────────────────
    usage_by_season: dict[int, dict] = {}
    _pw_rows: list[dict] = []
    _vacancy_adj: dict[tuple, dict] = {}
    _appearances: set = set()

    if weekly_raw is not None and not weekly_raw.empty:
        weekly = weekly_raw[weekly_raw["season_type"] == "REG"]
        weekly = weekly[weekly["position"].isin(POSITIONS)]

        agg = (
            weekly.groupby(["player_id", "player_name", "position", "recent_team", "season"])
            .agg(
                games=("week", "nunique"),
                targets=("targets", "sum"),
                carries=("carries", "sum"),
                receptions=("receptions", "sum"),
                receiving_yards=("receiving_yards", "sum"),
                receiving_tds=("receiving_tds", "sum"),
                rushing_yards=("rushing_yards", "sum"),
                rushing_tds=("rushing_tds", "sum"),
                attempts=("attempts", "sum"),
                passing_yards=("passing_yards", "sum"),
                passing_tds=("passing_tds", "sum"),
                interceptions=("interceptions", "sum"),
                fantasy_points_ppr=("fantasy_points_ppr", "sum"),
                receiving_air_yards=("receiving_air_yards", "sum"),
                receiving_first_downs=("receiving_first_downs", "sum"),
                rushing_first_downs=("rushing_first_downs", "sum"),
            )
            .reset_index()
        )

        # H1/H2 split for trend detection (weeks 1-8 vs 9-17)
        _h1_agg = (
            weekly[weekly["week"] <= 8]
            .groupby(["player_id", "season"])
            .agg(h1_games=("week", "nunique"), h1_ppr=("fantasy_points_ppr", "sum"))
            .reset_index()
        )
        _h2_agg = (
            weekly[weekly["week"] >= 9]
            .groupby(["player_id", "season"])
            .agg(
                h2_games=("week", "nunique"),
                h2_carries=("carries", "sum"),
                h2_receptions=("receptions", "sum"),
                h2_ppr=("fantasy_points_ppr", "sum"),
            )
            .reset_index()
        )
        _h1_lookup: dict[tuple, dict] = {
            (str(r["player_id"]), int(r["season"])): {
                "h1_games":   int(_safe(r["h1_games"], 0)),
                "h1_ppr_ppg": round(float(_safe(r["h1_ppr"], 0)) / max(int(_safe(r["h1_games"], 1)), 1), 2),
            }
            for _, r in _h1_agg.iterrows()
        }
        _h2_lookup: dict[tuple, dict] = {}
        for _, _r in _h2_agg.iterrows():
            _gid  = str(_r["player_id"])
            _seas = int(_r["season"])
            _h2g  = max(int(_safe(_r["h2_games"], 1)), 1)
            _h2_ppr_ppg = round(float(_safe(_r["h2_ppr"], 0)) / _h2g, 2)
            _h1_info = _h1_lookup.get((_gid, _seas), {})
            _h1_ppr  = _h1_info.get("h1_ppr_ppg", _h2_ppr_ppg)
            _trend   = round(_h2_ppr_ppg / max(_h1_ppr, 1.0), 3) if _h1_ppr >= 1.0 else 1.0
            _h2_lookup[(_gid, _seas)] = {
                "h1_ppr_ppg":    _h1_ppr,
                "h1_games":      _h1_info.get("h1_games", 0),
                "h2_ppr_ppg":    _h2_ppr_ppg,
                "h2_carries_pg": round(int(_safe(_r["h2_carries"], 0)) / _h2g, 2),
                "h2_rec_pg":     round(int(_safe(_r["h2_receptions"], 0)) / _h2g, 2),
                "h2_games":      int(_safe(_r["h2_games"], 0)),
                "trend_factor":  _trend,
            }

        # Compact player-week rows for the injury-vacancy adjustment, kept
        # after the raw weekly frame is freed (a handful of numeric columns,
        # far smaller than the full weekly frame).
        if target_rosters:
            _pw = weekly[["player_id", "season", "recent_team", "position",
                          "week", "targets", "carries", "receptions",
                          "attempts", "fantasy_points_ppr"]]
            for _r in _pw.itertuples(index=False):
                _pw_rows.append({
                    "pid": str(_r.player_id), "season": int(_r.season),
                    "team": str(_r.recent_team), "position": str(_r.position),
                    "week": int(_r.week),
                    "targets": float(_safe(_r.targets, 0)),
                    "carries": float(_safe(_r.carries, 0)),
                    "receptions": float(_safe(_r.receptions, 0)),
                    "attempts": float(_safe(_r.attempts, 0)),
                    "ppr": float(_safe(_r.fantasy_points_ppr, 0)),
                })
            del _pw

        # Team-week totals + each player's played (team, week) set, for the
        # ADJUSTED (games-played) shares the named-test library is built on:
        # a player's share denominator is his team's total over the weeks HE
        # played, not the full season. Team totals come from the unfiltered
        # REG frame (every position); played weeks from his own rows.
        _reg_raw = weekly_raw[weekly_raw["season_type"] == "REG"]
        _tw = (
            _reg_raw.groupby(["recent_team", "season", "week"])
            .agg(tw_targets=("targets", "sum"),
                 tw_air=("receiving_air_yards", "sum"),
                 tw_recyd=("receiving_yards", "sum"),
                 tw_carries=("carries", "sum"))
            .reset_index()
        )
        team_week_totals: dict[tuple, dict] = {
            (str(r["recent_team"]), int(r["season"]), int(r["week"])): {
                "targets": float(_safe(r["tw_targets"], 0)),
                "air": float(_safe(r["tw_air"], 0)),
                "recyd": float(_safe(r["tw_recyd"], 0)),
                "carries": float(_safe(r["tw_carries"], 0)),
            }
            for _, r in _tw.iterrows()
        }
        del _reg_raw, _tw
        played_team_weeks: dict[tuple, set] = {}
        for _pid, _seas, _team, _wk in zip(
                weekly["player_id"], weekly["season"],
                weekly["recent_team"], weekly["week"]):
            played_team_weeks.setdefault((str(_pid), int(_seas)), set()).add(
                (str(_team), int(_seas), int(_wk)))

        # The raw weekly frames and the H1/H2 intermediates are no longer needed
        # once the per-season aggregate (agg) and the lookups are built. Free them
        # before the snap-count fetch and the per-player loop so their memory
        # doesn't stack on top of the snap data — this is the build's peak, which
        # OOM'd the 512Mi cron.
        del weekly_raw, weekly, _h1_agg, _h2_agg, _h1_lookup
        import gc as _gc
        _gc.collect()

        snap_seasons = [s for s in nfl_seasons if s in SNAP_COUNT_SEASONS]
        snap_by_pfr_season: dict[tuple, float] = {}
        if snap_seasons:
            # Snap counts are downloaded from nfl_data_py (GitHub-hosted Parquet
            # files) which intermittently hangs. Cache to disk since these are
            # historical seasons that don't change.
            cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache" / "snap_counts"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"snaps_{'_'.join(str(s) for s in snap_seasons)}.parquet"

            snaps = None
            if cache_path.exists():
                try:
                    import pandas as _pd
                    snaps = _pd.read_parquet(cache_path)
                    print(f"  Loaded snap counts from cache: {cache_path.name}")
                except Exception as _e:
                    print(f"  Snap counts cache read failed ({_e}); refetching")
                    snaps = None

            if snaps is None:
                print(f"  Loading snap counts for {snap_seasons}...")
                try:
                    snaps = nfl.import_snap_counts(snap_seasons)
                    try:
                        snaps.to_parquet(cache_path)
                        print(f"  Cached snap counts to {cache_path.name}")
                    except Exception as _ce:
                        print(f"  Snap counts cache write skipped: {_ce}")
                except Exception as _se:
                    print(f"  Snap counts download failed ({_se}); proceeding without snap data")
                    snaps = None

            if snaps is not None and not snaps.empty:
                snaps = snaps[snaps.get("game_type", "REG") == "REG"] if "game_type" in snaps.columns else snaps
                snaps_agg = (
                    snaps[["pfr_player_id", "season", "offense_pct"]]
                    .groupby(["pfr_player_id", "season"])["offense_pct"]
                    .mean()
                    .reset_index()
                )
                for _, row in snaps_agg.iterrows():
                    snap_by_pfr_season[(str(row["pfr_player_id"]), int(row["season"]))] = float(_safe(row["offense_pct"], 0))
                # Weekly appearances (offense snaps > 0) for the vacancy
                # adjustment — availability only, never a role measure.
                if target_rosters and _pw_rows and "offense_snaps" in snaps.columns:
                    for _sr in snaps.itertuples(index=False):
                        if float(_safe(_sr.offense_snaps, 0)) > 0:
                            _g = pfr_to_gsis.get(str(_sr.pfr_player_id))
                            if _g:
                                _appearances.add((int(_sr.season), _g, int(_sr.week)))
                del snaps, snaps_agg
                _gc.collect()

        if target_rosters and _pw_rows:
            _by_season_rows: dict[int, list] = {}
            for _r in _pw_rows:
                _by_season_rows.setdefault(_r["season"], []).append(_r)
            for _s, _rows in _by_season_rows.items():
                _tr = target_rosters.get(_s)
                if _tr:
                    _vacancy_adj.update(compute_vacancy_adjustments(
                        _rows, _appearances, _tr))
            if _vacancy_adj:
                print(f"  Vacancy adjustment: {len(_vacancy_adj)} player-seasons re-based")

        team_targets_by_season: dict[tuple, float] = {}
        for _, row in agg.iterrows():
            key = (str(row["recent_team"]), int(row["season"]))
            team_targets_by_season[key] = team_targets_by_season.get(key, 0) + float(_safe(row["targets"], 0))

        gsis_to_pfr = {v: k for k, v in pfr_to_gsis.items()}

        for _, row in agg.iterrows():
            gsis_id = str(row["player_id"])
            season  = int(row["season"])
            games   = int(_safe(row["games"], 1))
            targets = int(_safe(row["targets"], 0))
            carries = int(_safe(row["carries"], 0))
            receptions  = int(_safe(row["receptions"], 0))
            rec_yards   = float(_safe(row["receiving_yards"], 0))
            rec_tds     = float(_safe(row["receiving_tds"], 0))
            rush_yards  = float(_safe(row["rushing_yards"], 0))
            rush_tds    = float(_safe(row["rushing_tds"], 0))
            attempts    = int(_safe(row["attempts"], 0))
            pass_yards  = float(_safe(row["passing_yards"], 0))
            pass_tds    = float(_safe(row["passing_tds"], 0))
            ints        = float(_safe(row["interceptions"], 0))
            ppr         = float(_safe(row["fantasy_points_ppr"], 0))
            team        = str(row["recent_team"])

            ypc = rush_yards / carries  if carries > 0  else 0.0
            ypt = rec_yards  / targets  if targets > 0  else 0.0
            catch_rate   = receptions  / targets  if targets > 0  else 0.0
            # Raw (pre-vacancy-adjustment) totals: the adjusted shares and
            # FD rates describe the season as actually played.
            _raw_targets, _raw_carries, _raw_rec_yards = targets, carries, rec_yards
            _air_yards  = float(_safe(row["receiving_air_yards"], 0))
            _rec_fds    = float(_safe(row["receiving_first_downs"], 0))
            _rush_fds   = float(_safe(row["rushing_first_downs"], 0))
            # Injury-vacancy re-base: volume metrics (and PPR) are replaced
            # by the availability-blended per-game rates; per-touch
            # efficiency above intentionally stays on the raw sample.
            _vadj = _vacancy_adj.get((gsis_id, season, team))
            if _vadj:
                _apg = _vadj["adj_pg"]
                targets    = int(round(_apg["targets"] * games))
                carries    = int(round(_apg["carries"] * games))
                receptions = int(round(_apg["receptions"] * games))
                attempts   = int(round(_apg["attempts"] * games))
                ppr        = _apg["ppr"] * games
            ppr_ppg      = ppr / max(games, 1)
            team_total_t = team_targets_by_season.get((team, season), 1)
            target_share = targets / max(team_total_t, 1)

            # Adjusted (games-played) shares: team totals over only the
            # (team, week) pairs this player actually played.
            _den = {"targets": 0.0, "air": 0.0, "recyd": 0.0, "carries": 0.0}
            for _tw_key in played_team_weeks.get((gsis_id, season), set()):
                _tot = team_week_totals.get(_tw_key)
                if _tot:
                    for _k in _den:
                        _den[_k] += _tot[_k]
            adj_target_share = (_raw_targets / _den["targets"]
                                if _den["targets"] > 0 else None)
            adj_air_share = (_air_yards / _den["air"]
                             if _den["air"] > 0 else None)
            adj_carry_share = (_raw_carries / _den["carries"]
                               if _den["carries"] > 0 else None)
            adj_rec_yd_share = (_raw_rec_yards / _den["recyd"]
                                if _den["recyd"] > 0 else None)

            entry = {
                "gsis_id": gsis_id,
                "name": str(row["player_name"]),
                "team": team,
                "position": str(row["position"]),
                "season": season,
                "games": games,
                "targets": targets,
                "carries": carries,
                "receptions": receptions,
                "rec_yards": int(rec_yards),
                "rec_tds": round(rec_tds, 1),
                "rush_yards": int(rush_yards),
                "rush_tds": round(rush_tds, 1),
                "pass_attempts": attempts,
                "pass_yards": int(pass_yards),
                "pass_tds": round(pass_tds, 1),
                "interceptions": round(ints, 1),
                "ppr_ppg": round(ppr_ppg, 2),
                "ppr_total": round(ppr, 1),
                "yards_per_carry": round(ypc, 2),
                "yards_per_target": round(ypt, 2),
                "catch_rate": round(catch_rate, 3),
                "snap_share": 0.0,
                "avg_off_snap_pct": 0.0,
                "opportunity_share": target_share,
                "target_share": round(target_share, 4),
                # Named-test library legs (adjusted shares + FD rates).
                # Shares stay None when the denominator is missing so
                # consumers see "no signal", never a fabricated 0.
                "adj_target_share": (round(adj_target_share, 4)
                                     if adj_target_share is not None else None),
                "adj_air_share": (round(adj_air_share, 4)
                                  if adj_air_share is not None else None),
                "adj_carry_share": (round(adj_carry_share, 4)
                                    if adj_carry_share is not None else None),
                "adj_rec_yd_share": (round(adj_rec_yd_share, 4)
                                     if adj_rec_yd_share is not None else None),
                "air_yards": int(_air_yards),
                "receiving_first_downs": int(_rec_fds),
                "rushing_first_downs": int(_rush_fds),
                "fd_per_target": (round(_rec_fds / _raw_targets, 4)
                                  if _raw_targets > 0 else None),
                "fd_per_rec": (round(_rec_fds / receptions, 4)
                               if receptions > 0 else None),
                "rush_fd_rate": (round(_rush_fds / _raw_carries, 4)
                                 if _raw_carries > 0 else None),
                "avg_targets": round(targets / max(games, 1), 2),
                "avg_carries": round(carries / max(games, 1), 2),
                "avg_receptions": round(receptions / max(games, 1), 2),
                "avg_rush_yards": round(rush_yards / max(games, 1), 2),
                "avg_rec_yards": round(rec_yards / max(games, 1), 2),
                "avg_rush_tds": round(rush_tds / max(games, 1), 3),
                "avg_rec_tds": round(rec_tds / max(games, 1), 3),
            }
            if _vadj:
                entry["vacancy_exposure"] = _vadj["exposure"]
                entry["vacancy_adjusted"] = True
            # Enrich with H2 split stats for trend detection
            h2_info = _h2_lookup.get((gsis_id, season))
            if h2_info:
                entry.update(h2_info)

            usage_by_season.setdefault(season, {})[gsis_id] = entry

        # Backfill snap_share via pfr_id → gsis_id mapping
        for season_data in usage_by_season.values():
            s = next(iter(season_data.values()))["season"]
            for gsis_id, entry in season_data.items():
                pfr_id = gsis_to_pfr.get(gsis_id)
                if pfr_id:
                    snap = snap_by_pfr_season.get((pfr_id, entry["season"]), 0.0)
                    entry["snap_share"] = round(snap, 4)
                    entry["avg_off_snap_pct"] = round(snap, 4)

    # ── 3. Cache fallback for unavailable seasons ─────────────────────────────
    for s in cache_seasons:
        cached = _load_usage_season_from_cache(s, sleeper_to_gsis)
        if cached:
            usage_by_season[s] = cached
            print(f"  Loaded {len(cached)} players for season {s} from local cache")
        else:
            print(f"  WARNING: no data found for season {s} (nfl_data_py unavailable and no local cache)")

    total = sum(len(v) for v in usage_by_season.values())
    print(f"  Usage stats: {total} player-seasons")
    return usage_by_season


# ==============================================================================
# ROSTER CHANGE DETECTION
# ==============================================================================

def detect_changes(
    prev_rosters: dict[str, dict],
    curr_rosters: dict[str, dict],
    prev_usage: dict[str, dict],
    prediction_season: int,
    gsis_to_sleeper: dict[str, str] | None = None,
) -> tuple[dict, dict, dict, dict]:
    """
    Compare rosters season-over-season to build competition caches.

    Returns:
      vacated_cache:     {(team, pos) → {targets, carries, snap_share, departed_players}}
      departures_cache:  {(old_team, pos) → [departure_dict, ...]}
      arrivals_cache:    {(new_team, pos) → [arrival_dict, ...]}
      incumbents_cache:  {(team, pos) → [incumbent_dict, ...]}
        Incumbents are players who STAYED at their team.  Used so that a
        player newly arriving at a team can see their existing teammates as
        competition (the standard arrivals_cache only contains movers, so an
        arriving player would otherwise not see the incumbents as threats).
    """
    vacated: dict = {}
    departures: dict = {}
    arrivals: dict = {}
    incumbents: dict = {}

    def _usage_arrival_dict(gsis_id, name, change_type, u, draft_metadata=None) -> dict:
        ppr_total = float(u.get("ppr_total") or 0) or round(
            float(u.get("ppr_ppg") or 0) * max(int(u.get("games") or 0), 1), 1
        )
        return {
            "player_id": gsis_id,
            "player_name": name,
            "change_type": change_type,
            "last_season_targets": u.get("targets", 0),
            "last_season_carries": u.get("carries", 0),
            "last_season_snap_share": u.get("snap_share", 0.0),
            "last_season_games": u.get("games", 0),
            "last_season_pass_attempts": u.get("pass_attempts", 0),
            "last_season_fantasy_points": ppr_total,
            "draft_metadata": draft_metadata,
        }

    # --- Departures and vacated opportunity ---
    for gsis_id, prev in prev_rosters.items():
        prev_team = prev["team"]
        prev_pos = prev["position"]
        if prev_pos not in POSITIONS or prev_team not in VALID_TEAMS:
            continue

        curr = curr_rosters.get(gsis_id)
        curr_team = curr["team"] if curr else None

        if curr_team != prev_team:
            # If the player is absent from nfl_data_py's current-season data
            # (curr_team is None), validate against the Sleeper players_index
            # before treating them as departed.  Rookies and recent signings are
            # often missing from nfl_data_py for several weeks after the season
            # starts; Sleeper is updated in near-real-time.
            if curr_team is None and gsis_to_sleeper:
                try:
                    from utils.utils import load_players_index
                    _pi = load_players_index() or {}
                    _sid = gsis_to_sleeper.get(gsis_id)
                    if _sid:
                        _pi_team = (_pi.get(str(_sid)) or {}).get("team") or ""
                        if _pi_team.upper() == prev_team.upper():
                            # Sleeper confirms they're still at prev_team — not departed
                            curr_rosters[gsis_id] = {**prev_rosters[gsis_id], "team": prev_team}
                            continue
                except Exception:
                    logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

            u = prev_usage.get(gsis_id, {})
            change_type = "trade" if curr_team in VALID_TEAMS else "free_agent"

            dep = {
                "player_id": gsis_id,
                "player_name": prev["name"],
                "change_type": change_type,
                "last_season_targets": u.get("targets", 0),
                "last_season_carries": u.get("carries", 0),
                "last_season_snap_share": u.get("snap_share", 0.0),
                "last_season_opportunity_share": u.get("target_share", 0.0),
            }
            key = (prev_team, prev_pos)
            departures.setdefault(key, []).append(dep)

            v = vacated.setdefault(key, {
                "targets": 0, "carries": 0, "snap_share": 0.0, "departed_players": []
            })
            v["targets"] += u.get("targets", 0)
            v["carries"] += u.get("carries", 0)
            v["snap_share"] = round(v["snap_share"] + u.get("snap_share", 0.0), 4)
            v["departed_players"].append({
                "player_id": gsis_id,
                "name": prev["name"],
                "targets": u.get("targets", 0),
                "carries": u.get("carries", 0),
            })

            # Arrival at new team
            if curr_team and curr_team in VALID_TEAMS:
                arr = _usage_arrival_dict(gsis_id, prev["name"], change_type, u)
                arrivals.setdefault((curr_team, prev_pos), []).append(arr)

    # --- Rookie arrivals (appear in curr but not prev) ---
    for gsis_id, curr in curr_rosters.items():
        if gsis_id in prev_rosters:
            continue
        curr_team = curr["team"]
        curr_pos = curr["position"]
        if curr_pos not in POSITIONS or curr_team not in VALID_TEAMS:
            continue

        draft_num = curr.get("draft_number")
        is_drafted = draft_num is not None and not (isinstance(draft_num, float) and math.isnan(draft_num))
        draft_round = _pick_to_round(draft_num) if is_drafted else None
        draft_meta = {"round": draft_round, "pick": int(draft_num)} if is_drafted else None

        arr = _usage_arrival_dict(gsis_id, curr["name"],
                                  "draft" if is_drafted else "free_agent",
                                  {}, draft_meta)
        arrivals.setdefault((curr_team, curr_pos), []).append(arr)

    # --- Incumbents: players who STAYED at their team ---
    # Stored separately so arriving players can see existing teammates as
    # competition without double-counting for players who were already there.
    for gsis_id, prev in prev_rosters.items():
        prev_team = prev["team"]
        prev_pos  = prev["position"]
        if prev_pos not in POSITIONS or prev_team not in VALID_TEAMS:
            continue
        curr = curr_rosters.get(gsis_id)
        if not curr or curr["team"] != prev_team:
            continue  # Departed — already handled above
        u = prev_usage.get(gsis_id, {})
        inc = _usage_arrival_dict(gsis_id, prev["name"], "incumbent", u)
        # Age used by the succession signal in _compute_projected_usage
        inc["player_age"] = curr.get("age") or prev.get("age")
        # Draft capital is the fallback claim on vacated work for a player with
        # little/no prior usage (e.g. a Year-2 first-rounder who barely played).
        _inc_dn = curr.get("draft_number")
        if _inc_dn is not None and not (isinstance(_inc_dn, float) and math.isnan(_inc_dn)):
            inc["draft_metadata"] = {"round": _pick_to_round(_inc_dn), "pick": int(_inc_dn)}
        incumbents.setdefault((prev_team, prev_pos), []).append(inc)

    return vacated, departures, arrivals, incumbents


# ==============================================================================
# TEAM STATS CACHE
# ==============================================================================

def build_team_stats_cache(usage_by_gsis: dict[str, dict]) -> dict[str, dict]:
    """Aggregate per-player weekly stats into per-team offensive environment stats."""
    team_raw: dict[str, dict] = {}
    for u in usage_by_gsis.values():
        team = u["team"]
        if team not in VALID_TEAMS:
            continue
        t = team_raw.setdefault(team, {
            "pass_attempts": 0, "pass_yards": 0.0, "pass_tds": 0.0,
            "carries": 0, "rush_yards": 0.0, "rush_tds": 0.0,
        })
        t["pass_attempts"] += u.get("pass_attempts", 0)
        t["pass_yards"] += u.get("pass_yards", 0)
        t["pass_tds"] += u.get("pass_tds", 0)
        t["carries"] += u.get("carries", 0)
        t["rush_yards"] += u.get("rush_yards", 0)
        t["rush_tds"] += u.get("rush_tds", 0)

    games = 17  # 2021+ season length
    cache: dict[str, dict] = {}
    for team, raw in team_raw.items():
        cache[team] = {
            "pass_att_pg": round(raw["pass_attempts"] / games, 2),
            "rush_att_pg": round(raw["carries"] / games, 2),
            "pass_yds_pg": round(raw["pass_yards"] / games, 2),
            "rush_yds_pg": round(raw["rush_yards"] / games, 2),
            "pass_td_pg": round(raw["pass_tds"] / games, 3),
            "rush_td_pg": round(raw["rush_tds"] / games, 3),
            "total_plays_pg": round((raw["pass_attempts"] + raw["carries"]) / games, 2),
            "off_snaps_pg": round((raw["pass_attempts"] + raw["carries"] + 2) / games, 2),
            "points_pg": 0.0,
            "red_zone_trips_pg": 3.2,
            "sacks_allowed_pg": 2.4,
            "games_tracked": games,
        }
    return cache


# ==============================================================================
# ESTABLISHED PRODUCERS
# ==============================================================================

def compute_established_producers(
    usage_by_season: dict[int, dict],
    current_season: int,
    lookback: int = 5,
) -> set[str]:
    """Return GSIS IDs who already had a top-N PPR season — not breakout candidates."""
    from data_building.breakout_engine.config import (
        ESTABLISHED_PRODUCER_TOP_N,
        ESTABLISHED_PRODUCER_MIN_GAMES,
    )

    established: set[str] = set()
    for season in range(current_season - lookback, current_season):
        season_data = usage_by_season.get(season, {})
        by_pos: dict[str, list] = {}
        for gsis_id, u in season_data.items():
            pos = u.get("position", "")
            if pos not in ESTABLISHED_PRODUCER_TOP_N:
                continue
            if u.get("games", 0) < ESTABLISHED_PRODUCER_MIN_GAMES:
                continue
            # Annualize PPR to a full 17-game season so partial-season players
            # (e.g. 8 games at 14.6 ppg) rank correctly and don't slip through.
            annualized = float(u.get("ppr_ppg", 0)) * 17
            by_pos.setdefault(pos, []).append((gsis_id, annualized))

        for pos, players in by_pos.items():
            top_n = ESTABLISHED_PRODUCER_TOP_N[pos]
            players.sort(key=lambda x: -x[1])
            for gsis_id, _ in players[:top_n]:
                established.add(gsis_id)

    return established


# ==============================================================================
# SCORE COMPUTATION
# ==============================================================================

def _compute_projected_usage(
    position: str,
    prev_usage: dict,
    component_details: dict,
    team: str = "",
    vacated_cache: dict | None = None,
    incumbents_cache: dict | None = None,
    is_arrival: bool = False,
    player_gsis_id: str = "",
) -> dict:
    """
    Estimate projected usage by adding the slice of vacated opportunity
    a player is expected to absorb to their prior-season baseline.

    Mirrors the opportunity_share logic in core.py so that PPG predictions
    reflect role expansion, not just historical volume.

    De-stacked projection (PR3): the vacated credit is the CONTESTED share
    (opp_details share_targets/share_carries from the opportunity score), not
    the gross pooled total times a snap tier. No large-vacancy boost, no
    WR<->TE spillover (the pooled total already contains cross-position
    targets), H2 is a 0.45/0.55 blend with the full season (never a pure
    replacement), and succession is halved and gated on snap >= 0.35.
    opp_share below is used ONLY for snap-share projection and as a fallback
    when share_targets/share_carries are absent (older detail dicts).
    """
    opp = component_details.get("opportunity_opened", {})
    vac_targets = float(opp.get("vacated_targets", 0))
    vac_carries = float(opp.get("vacated_carries", 0))
    vac_snaps   = float(opp.get("vacated_snap_share", 0))

    prev_snap = float((prev_usage or {}).get("snap_share", 0))

    if position == "QB":
        opp_share = 0.90
    elif position == "RB":
        if is_arrival and prev_snap < 0.55 and vac_carries >= 50:
            # Escaped a split backfield and moving into a team with a clear vacancy —
            # treat them as the presumptive starter absorbing most available opportunity.
            opp_share = 0.48
        elif prev_snap >= 0.55:
            opp_share = 0.48
        elif prev_snap >= 0.30:
            opp_share = 0.32
        else:
            opp_share = 0.18
    elif position in ("WR", "TE"):
        if prev_snap >= 0.70:
            opp_share = 0.40
        elif prev_snap >= 0.35:
            opp_share = 0.27
        else:
            opp_share = 0.16
    else:
        opp_share = 0.25

    prev_targets    = float((prev_usage or {}).get("targets", 0))
    prev_carries    = float((prev_usage or {}).get("carries", 0))
    prev_snap_share = float((prev_usage or {}).get("snap_share", 0))

    # H2 progression as a BLEND (PR3), never a replacement: when the second
    # half trended up, baseline = 0.45*full-season + 0.55*H2-implied
    # (PR7: H2 weight raised from 0.40 — the 0.6/0.4 blend was one leg of
    # the compounding discount stack behind the WR/TE board undershoot).
    h2_games     = int((prev_usage or {}).get("h2_games") or 0)
    trend_factor = float((prev_usage or {}).get("trend_factor") or 1.0)
    if h2_games >= 4 and trend_factor >= 1.20:
        h2_carries_pg = float((prev_usage or {}).get("h2_carries_pg") or 0)
        h2_rec_pg     = float((prev_usage or {}).get("h2_rec_pg") or 0)
        catch_rate    = float((prev_usage or {}).get("catch_rate") or 0.68)
        h2_impl_tgt   = (h2_rec_pg / max(catch_rate, 0.40)) * 17 if h2_rec_pg > 0 else 0
        h2_impl_car   = h2_carries_pg * 17
        if position in ("WR", "TE", "RB") and h2_impl_tgt > 0:
            prev_targets = 0.45 * prev_targets + 0.55 * h2_impl_tgt
        if position in ("RB", "WR", "TE") and h2_impl_car > 0:
            prev_carries = 0.45 * prev_carries + 0.55 * h2_impl_car

    # Vacated credit = the contested share the opportunity score computed
    # (claim^1.6 dilution), NOT gross pooled vacated x a snap tier.
    share_targets = opp.get("share_targets")
    share_carries = opp.get("share_carries")
    tgt_credit = float(share_targets) if share_targets is not None else vac_targets * opp_share
    car_credit = float(share_carries) if share_carries is not None else vac_carries * opp_share

    proj_targets    = prev_targets    + tgt_credit
    proj_carries    = prev_carries    + car_credit
    proj_snap       = min(prev_snap_share + vac_snaps * opp_share, 0.95)

    # WR<->TE spillover block DELETED (PR3): the pooled vacated total already
    # contains cross-position targets; the spillover credited them twice.

    # Age succession (PR3): rates halved (0.25/0.15/0.075) and gated on the
    # candidate already holding a real role (prior snap share >= 0.35).
    if incumbents_cache and team and position in ("RB", "WR", "TE") and prev_snap >= 0.35:
        for inc in incumbents_cache.get((team, position), []):
            if inc.get("player_id") == player_gsis_id:
                continue  # Don't credit own succession
            inc_age = float(inc.get("player_age") or 0)
            if inc_age < 30:
                continue
            if inc_age >= 34:
                succession_pct = 0.25
            elif inc_age >= 32:
                succession_pct = 0.15
            else:  # 30-31
                succession_pct = 0.075
            proj_targets += float(inc.get("last_season_targets") or 0) * succession_pct
            proj_carries += float(inc.get("last_season_carries") or 0) * succession_pct

    # Competition reduction: shrink projected usage when a significant threat
    # arrives.  QB starters who become backups see the largest cuts; RB
    # committee partners and WR/TE role competitors see smaller reductions.
    comp = component_details.get("competition_added_penalty", {})
    threats = comp.get("threats_added", [])
    if threats:
        total_threat = sum(float(t.get("threat_score", 0)) for t in threats)

        if position == "QB":
            if total_threat >= 0.55:
                reduction = 0.70   # Clearly relegated to backup
            elif total_threat >= 0.38:
                reduction = 0.45   # Genuine QB battle
            elif total_threat >= 0.22:
                reduction = 0.20   # Rotation / depth risk
            else:
                reduction = 0.0
        elif position == "RB":
            if total_threat >= 0.55:
                reduction = 0.35   # True committee — both backs split evenly
            elif total_threat >= 0.38:
                reduction = 0.22   # Real challenger, modest split
            else:
                reduction = 0.0
        else:  # WR / TE
            # Proportional to summed threat (no hard cliff): slope 0.44 reproduces
            # the old steps (0.35 -> 0.15, 0.50 -> 0.22) while letting smaller,
            # cross-position-discounted threats still take a real bite. Capped at
            # 0.22 so a clear starter arriving (e.g. a traded-in TE) is the ceiling.
            # Example: two early WRs vs a TE (~0.23 summed) -> ~10% cut, not zero.
            reduction = min(0.22, total_threat * 0.44)

        if reduction > 0:
            proj_targets = proj_targets * (1 - reduction)
            proj_carries = proj_carries * (1 - reduction)
            proj_snap    = proj_snap    * (1 - reduction)

    if is_arrival:
        # Round 3 (2026-12-15): an arrival's projection is floored at the
        # baseline he already proved. The reduction above scales the WHOLE
        # projection, imported prior baseline included, by the tier the
        # new room's occupants earn - but those occupants already charged
        # him once, inside the contested share credit (their claims are
        # what diluted it; see components._opportunity_share). For a
        # baseline-dominant arrival the double charge is absurd on its
        # face: Kenneth Walker III's 2025 build took 221 imported carries
        # + 101.9 contested credit, applied the 35% tier (incumbent threat
        # 1.17: Hunt/Smith/CEH), and projected 217.8 carries - fewer than
        # the season he had just played. The floor removes exactly that:
        # the tier can still eat the entire contested credit, it just
        # cannot project an arrival below the role he already held.
        # Non-arrivals are untouched (a stayer's baseline IS this room's
        # role, so a new threat genuinely splits it - no double charge).
        proj_targets = max(proj_targets, prev_targets)
        proj_carries = max(proj_carries, prev_carries)
        proj_snap    = max(proj_snap, prev_snap_share)

    return {
        "targets":    proj_targets,
        "carries":    proj_carries,
        "snap_share": min(proj_snap, 0.95),
        # Expose total threat so compute_multitask_predictions can skip the
        # prior-PPG floor when genuine competition is present.
        "_competition_threat": sum(float(t.get("threat_score", 0)) for t in threats) if threats else 0.0,
    }


def _generate_key_reasons(
    component_scores: dict,
    component_details: dict,
    position: str,
    roster_entry: dict,
    prev_usage: dict,
    is_arrival: bool,
) -> str:
    """Build a newline-separated list of human-readable breakout reasons."""
    reasons: list[str] = []
    team = roster_entry.get("team", "")
    years_exp = int(roster_entry.get("years_exp") or 0)

    opp       = component_scores.get("opportunity_opened", 0)
    opp_d     = component_details.get("opportunity_opened", {})
    comp_rem  = component_scores.get("competition_removed", 0)
    cr_d      = component_details.get("competition_removed", {})
    traj      = component_scores.get("role_trajectory", 0)
    traj_d    = component_details.get("role_trajectory", {})
    read      = component_scores.get("player_readiness", 0)
    read_d    = component_details.get("player_readiness", {})

    # Opportunity: be specific about what opened up
    if opp >= 25:
        vac_tgt  = float(opp_d.get("vacated_targets", 0))
        vac_car  = float(opp_d.get("vacated_carries", 0))
        vac_snap = float(opp_d.get("vacated_snap_share", 0))
        departed = opp_d.get("departed_players", [])
        if position in ("WR", "TE"):
            departed_sorted = sorted(departed, key=lambda d: float(d.get("targets") or 0), reverse=True)
        else:
            departed_sorted = sorted(departed, key=lambda d: float(d.get("carries") or 0), reverse=True)
        named_deps = [d for d in departed_sorted[:2] if d.get("name")]
        dep_names = ", ".join(d.get("name", "") for d in named_deps)
        extra_deps = len([d for d in departed_sorted[2:] if d.get("name")])
        if extra_deps > 0:
            dep_names = dep_names + f" +{extra_deps} more"
        if position in ("WR", "TE") and vac_tgt >= 30:
            suffix = f" ({dep_names} departed)" if dep_names else f" at {team}"
            reasons.append(f"{int(vac_tgt)} targets vacated{suffix}")
        elif position == "RB" and vac_car >= 30:
            suffix = f" ({dep_names} departed)" if dep_names else f" at {team}"
            reasons.append(f"{int(vac_car)} carries vacated{suffix}")
        elif vac_snap >= 0.15:
            reasons.append(f"{int(vac_snap * 100)}% snap share opened at {team}")
        elif opp >= 50:
            reasons.append(f"Significant opportunity opened at {team}")

        # Archetype/role fit (context only): flag when the candidate's role
        # matches the type of targets being vacated.
        fit = opp_d.get("archetype_fit")
        if fit and fit.get("label") in ("high", "medium"):
            reasons.append(
                f"{fit['label'].title()} role fit for vacated targets "
                f"({fit['candidate_role']} vs {fit['vacated_role']})"
            )

    # Arrival: new team context
    if is_arrival and not reasons:
        reasons.append(f"New team situation at {team}")

    # Competition removed: name the biggest departure
    if comp_rem >= 25:
        key_deps = cr_d.get("key_departures", [])
        if key_deps:
            name = key_deps[0].get("name", "")
            reasons.append(f"{name} departure reduces competition" if name else "Key competition reduced")

    # Role trajectory: year-2 starter, snap trend, ascending role
    if traj >= 55:
        snap = float(traj_d.get("prev_snap_share") or prev_usage.get("snap_share") or 0)
        if years_exp <= 2 and snap >= 0.45:
            reasons.append(
                f"Year {years_exp + 1} player ascending in established starter role "
                f"({int(snap * 100)}% snaps)"
            )
        elif snap >= 0.70 and traj >= 65:
            reasons.append(
                f"High-volume starter ({int(snap * 100)}% snaps) with strong upward trajectory"
            )
        elif traj >= 70:
            reasons.append("Strong upward role trajectory")

    # Player readiness: draft capital / age upside
    if read >= 75 and years_exp <= 3:
        dr = read_d.get("draft_round")
        if dr and int(dr) <= 2 and not any("Year" in r for r in reasons):
            reasons.append(f"Round {int(dr)} draft capital — high-ceiling profile")

    # Snap share headline if still thin on reasons
    snap_share = float((prev_usage or {}).get("snap_share") or 0)
    ppg = float((prev_usage or {}).get("ppr_ppg") or 0)
    snap_already_mentioned = any("snap" in r.lower() or "starter" in r.lower() for r in reasons)
    if len(reasons) < 2 and not snap_already_mentioned and snap_share >= 0.55 and ppg >= 8:
        reasons.append(
            f"Proven starter ({int(snap_share * 100)}% snaps, {ppg:.1f} PPG last season)"
        )

    return "\n".join(reasons[:4])


# Minimum vacated volume that counts as a "real inherited role" for the age
# exception — a departed WR1/high-WR2 target load or a lead-back carry load.
AGE_EXCEPTION_MIN_VACATED_TARGETS = 70
AGE_EXCEPTION_MIN_VACATED_CARRIES = 120


def _inherited_real_opportunity(team, position, gsis_id, vacated_cache, arrivals_cache) -> bool:
    """True if this player's team/position group just lost a real role (a WR1's
    targets, a lead back's carries, a starting QB job) — a genuine breakout path
    that justifies keeping an otherwise age/experience-capped player. Uses the same
    WR+TE pooling as the opportunity score, so a TE benefits from a departed WR."""
    from data_building.breakout_engine.components import _pooled_vacated
    vac = _pooled_vacated(vacated_cache, team, position, 0) or {}
    if position in ("WR", "TE"):
        return float(vac.get("targets") or 0) >= AGE_EXCEPTION_MIN_VACATED_TARGETS
    if position == "RB":
        return float(vac.get("carries") or 0) >= AGE_EXCEPTION_MIN_VACATED_CARRIES
    if position == "QB":
        return float(vac.get("snap_share") or 0) >= 0.5
    return False


def score_one_player(
    gsis_id: str,
    roster_entry: dict,
    prev_usage: dict,
    prediction_season: int,
    as_of_date: date,
    vacated_cache: dict,
    departures_cache: dict,
    arrivals_cache: dict,
    team_stats_cache: dict,
    incumbents_cache: dict | None = None,
) -> Optional[dict]:
    """
    Compute all 7 component scores and multitask predictions for one player.
    Returns a dict ready for save_breakout_scores(), or None to skip.
    """
    from data_building.breakout_engine.components import (
        calculate_opportunity_opened_score,
        calculate_competition_removed_score,
        calculate_competition_added_penalty,
        calculate_team_environment_score,
        calculate_player_readiness_score,
        calculate_role_trajectory_score,
        calculate_confidence_score,
    )
    from data_building.breakout_engine.phases import PhaseDetector
    from data_building.breakout_engine.multitask_predictions import compute_multitask_predictions

    team = roster_entry["team"]
    position = roster_entry["position"]
    age = roster_entry.get("age")
    years_exp = roster_entry.get("years_exp", 0)
    draft_num = roster_entry.get("draft_number")
    name = roster_entry.get("name", "Unknown")

    if not team or team not in VALID_TEAMS:
        return None
    if position not in POSITIONS:
        return None

    # Rookie detection: no prior season in nfl_data_py OR years_exp == 0
    is_rookie = (not prev_usage) or (years_exp == 0)

    draft_round = _pick_to_round(draft_num) if draft_num is not None else None
    draft_capital = {"round": draft_round} if draft_round is not None else None

    player_metadata = {"age": age, "years_exp": years_exp}

    component_scores: dict[str, float] = {}
    component_details: dict[str, dict] = {}

    # 1. Opportunity opened
    s, d = calculate_opportunity_opened_score(
        gsis_id, team, position, prediction_season,
        vacated_cache=vacated_cache,
        incumbents_cache=incumbents_cache,
        arrivals_cache=arrivals_cache,
        player_prev_usage=prev_usage,
    )
    component_scores["opportunity_opened"] = s
    component_details["opportunity_opened"] = d

    # Archetype/role fit (context only — does not affect the score): how well
    # this candidate's receiving role matches the vacated targets.
    from data_building.breakout_engine.components import compute_archetype_fit
    fit = compute_archetype_fit(roster_entry.get("archetype"), team, position, vacated_cache)
    if fit:
        d["archetype_fit"] = fit

    # 2. Competition removed
    s, d = calculate_competition_removed_score(
        gsis_id, team, position, prediction_season, prev_usage,
        departures_cache=departures_cache,
    )
    component_scores["competition_removed"] = s
    component_details["competition_removed"] = d

    # 3. Competition added penalty
    # If this player is themselves an arrival at this team (they moved here from
    # somewhere else), they also need to see the existing incumbents as competition.
    # Build a merged cache that combines new arrivals + existing teammates.
    # Pool across the pass-catcher group (WR+TE) so an arriving WR/TE also sees
    # cross-position incumbents as competition, matching the pooling done inside
    # calculate_competition_added_penalty.
    from data_building.breakout_engine.components import _opportunity_group_keys
    group_keys = _opportunity_group_keys(team, position)
    is_arrival = any(
        a["player_id"] == gsis_id
        for k in group_keys
        for a in arrivals_cache.get(k, [])
    )
    if is_arrival and incumbents_cache:
        merged_arrivals = dict(arrivals_cache)
        for k in group_keys:
            merged_arrivals[k] = (
                arrivals_cache.get(k, []) + incumbents_cache.get(k, [])
            )
        comp_cache = merged_arrivals
    else:
        comp_cache = arrivals_cache

    s, d = calculate_competition_added_penalty(
        gsis_id, team, position, prediction_season,
        arrivals_cache=comp_cache,
    )
    component_scores["competition_added_penalty"] = s
    component_details["competition_added_penalty"] = d

    # 4. Team environment
    s, d = calculate_team_environment_score(
        team, position, prediction_season,
        team_stats_cache=team_stats_cache,
    )
    component_scores["team_environment"] = s
    component_details["team_environment"] = d

    # 5. Player readiness
    s, d = calculate_player_readiness_score(
        gsis_id, position, prediction_season, player_metadata, prev_usage,
        is_rookie, draft_capital,
    )
    component_scores["player_readiness"] = s
    component_details["player_readiness"] = d

    # 6. Role trajectory (offseason — uses prev_usage, no DB query needed)
    s, d = calculate_role_trajectory_score(
        gsis_id, as_of_date,
        phase=HIST_PHASE,
        prev_usage=prev_usage,
        current_team=team,
        position=position,
    )
    component_scores["role_trajectory"] = s
    component_details["role_trajectory"] = d

    # 7. Confidence
    snap_share = float(prev_usage.get("snap_share", 0) if prev_usage else 0)
    games = float(prev_usage.get("games", 0) if prev_usage else 0)
    if games < 4:
        usage_variance = 0.75
    elif snap_share >= 0.80:
        usage_variance = 0.12
    elif snap_share >= 0.60:
        usage_variance = 0.28
    elif snap_share >= 0.40:
        usage_variance = 0.45
    else:
        usage_variance = 0.65

    dq = {
        "has_efficiency_data": bool(
            (prev_usage or {}).get("yards_per_target") or (prev_usage or {}).get("yards_per_carry")
        ),
        "has_advanced_metrics": bool(prev_usage),
        "has_usage_history": games > 0,
        "usage_variance": usage_variance,
    }
    s, d = calculate_confidence_score(gsis_id, prev_usage, HIST_PHASE, dq)
    component_scores["confidence"] = s
    component_details["confidence"] = d

    # Library profile gate (brief Steps 2/2b)
    from data_building.breakout_engine.profile_gates import evaluate_library_profile
    profile_gate = evaluate_library_profile(position, years_exp, prev_usage)
    if profile_gate.get("path"):
        component_details["library_profile"] = profile_gate

    # Aggregate score
    aggregate = PhaseDetector.calculate_aggregate_score(
        component_scores, HIST_PHASE, profile_gate=profile_gate)

    # Multitask predictions (skip for rookies)
    if is_rookie:
        multitask = {"hit_probability": None, "cumulative_ppr": None, "peak_ppr": None}
    else:
        efficiency_metrics = {
            "yards_per_target": prev_usage.get("yards_per_target"),
            "yards_per_carry": prev_usage.get("yards_per_carry"),
            "catch_rate": prev_usage.get("catch_rate"),
        }
        # Project usage forward: prior stats + expected share of vacated opportunity,
        # minus any reduction from added competition.
        projected_usage = _compute_projected_usage(
            position, prev_usage, component_details,
            team=team, vacated_cache=vacated_cache,
            incumbents_cache=incumbents_cache,
            is_arrival=is_arrival,
            player_gsis_id=gsis_id,
        )
        competition_threat = projected_usage.pop("_competition_threat", 0.0)
        multitask = compute_multitask_predictions(
            position=position,
            breakout_score=aggregate,
            readiness_score=component_scores["player_readiness"],
            confidence_score=component_scores["confidence"],
            role_trajectory_score=component_scores["role_trajectory"],
            projected_usage=projected_usage,
            efficiency_metrics=efficiency_metrics,
            prev_usage=prev_usage,
            age=age,
            competition_threat=competition_threat,
            contested_share_targets=(component_details.get("opportunity_opened") or {}).get("share_targets"),
            opportunity_score=component_scores["opportunity_opened"],
            competition_removed_score=component_scores["competition_removed"],
            team_environment_score=component_scores["team_environment"],
        )

    # Blend model projection 80% / prior-season PPG 20% — anchors lightly to
    # prior performance to tame extreme model outputs, while leaning on the
    # (now efficiency-aware) projection so breakout upside isn't over-damped
    # by a low prior-year baseline.
    prev_ppr_ppg = float(prev_usage.get("ppr_ppg") or 0)
    raw_s1 = multitask.get("season1_ppr")
    if raw_s1 is not None and prev_ppr_ppg > 0:
        blended_s1 = round(0.80 * raw_s1 + 0.20 * prev_ppr_ppg * 17, 1)
        multitask["season1_ppr"] = blended_s1
        # PR7 coherence, post-blend: the blended season1 is the projection
        # the card actually displays, so the flat/decline hit% cap (see
        # compute_multitask_predictions) is re-checked against it — the
        # blend can pull a marginal growth projection back under the
        # prior x1.05 line the raw projection cleared.
        if (multitask.get("hit_probability") is not None
                and blended_s1 / 17.0 < prev_ppr_ppg * 1.05):
            multitask["hit_probability"] = min(multitask["hit_probability"], 0.50)

    component_details["projections"] = {
        "season1_ppr": (
            round(multitask["season1_ppr"], 1) if multitask.get("season1_ppr") is not None else None
        ),
        "prev_ppr_ppg": round(prev_ppr_ppg, 2),
        "prior_targets": round(float(prev_usage.get("targets") or 0), 1),
        "prior_carries": round(float(prev_usage.get("carries") or 0), 1),
        # Projected usage, stored so build_season's team conservation
        # diagnostic (PR3, log-only) can sum board projections per team.
        "projected_targets": round(float(projected_usage.get("targets") or 0), 1) if not is_rookie else None,
        "projected_carries": round(float(projected_usage.get("carries") or 0), 1) if not is_rookie else None,
    }

    _proj_ctx = None
    if not is_rookie:
        _proj_ctx = {
            "projected_usage": dict(projected_usage),
            "efficiency_metrics": efficiency_metrics,
            "prev_usage": prev_usage,
            "age": age,
            "aggregate": aggregate,
            "component_scores": dict(component_scores),
            "competition_threat": competition_threat,
            "contested_share_targets": (component_details.get("opportunity_opened") or {}).get("share_targets"),
        }

    return {
        "_proj_ctx": _proj_ctx,
        "player_id": gsis_id,          # will be replaced by sleeper_id below
        "player_name": name,
        "season": prediction_season + 1,  # the season being predicted
        "as_of_date": str(as_of_date),
        "team": team,
        "position": position,
        "opportunity_opened_score": round(component_scores["opportunity_opened"], 1),
        "competition_removed_score": round(component_scores["competition_removed"], 1),
        "competition_added_penalty": round(component_scores["competition_added_penalty"], 1),
        "team_environment_score": round(component_scores["team_environment"], 1),
        "player_readiness_score": round(component_scores["player_readiness"], 1),
        "role_trajectory_score": round(component_scores["role_trajectory"], 1),
        "confidence_score": round(component_scores["confidence"], 1),
        "breakout_opportunity_score": round(aggregate, 1),
        "phase": HIST_PHASE,
        "directional_trend": "neutral",
        "key_reasons": _generate_key_reasons(
            component_scores, component_details, position,
            roster_entry, prev_usage, is_arrival,
        ),
        "recent_transactions_affecting_player": "",
        "vacated_usage_summary": "",
        "added_competition_summary": "",
        "projected_role_tag": "",
        "component_details": json.dumps(component_details),
        "hit_probability": (
            round(multitask["hit_probability"], 3) if multitask["hit_probability"] is not None else None
        ),
        "cumulative_ppr": (
            round(multitask["cumulative_ppr"], 1) if multitask["cumulative_ppr"] is not None else None
        ),
        "season1_ppr": (
            round(multitask["season1_ppr"], 1) if multitask.get("season1_ppr") is not None else None
        ),
        "peak_ppr": (
            round(multitask["peak_ppr"], 1) if multitask["peak_ppr"] is not None else None
        ),
        "prev_ppr_ppg": round(float(prev_usage.get("ppr_ppg") or 0), 2),
    }


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

TEAM_CONSERVATION_CAP = 1.10  # board projections may not exceed 110% of prior team totals


def _team_usage_totals(scored: list, prior_usage: dict):
    """(prior_totals, proj_totals, proj_rows) per team for targets/carries.

    prior_totals sums EVERY player's prior-season usage on the team;
    proj_totals sums only the scored candidates' projected usage - so a
    candidate sum above the cap means the board alone is projecting more
    work than the whole team had last season."""
    prior_totals: dict[str, dict] = {}
    for u in (prior_usage or {}).values():
        t = str(u.get("team") or "")
        if not t:
            continue
        agg = prior_totals.setdefault(t, {"targets": 0.0, "carries": 0.0})
        agg["targets"] += float(u.get("targets") or 0)
        agg["carries"] += float(u.get("carries") or 0)
    proj_totals: dict[str, dict] = {}
    proj_rows: dict[str, list] = {}
    for r in scored:
        cd = r.get("component_details") or {}
        if isinstance(cd, str):
            try:
                cd = json.loads(cd)
            except ValueError:
                cd = {}
        proj = (cd.get("projections") or {})
        t = str(r.get("team") or "")
        if not t or proj.get("projected_targets") is None:
            continue
        agg = proj_totals.setdefault(t, {"targets": 0.0, "carries": 0.0})
        agg["targets"] += float(proj.get("projected_targets") or 0)
        agg["carries"] += float(proj.get("projected_carries") or 0)
        proj_rows.setdefault(t, []).append(r)
    return prior_totals, proj_totals, proj_rows


def _log_team_conservation(scored: list, prior_usage: dict) -> None:
    """PR3 diagnostic (log-only): sum the board's projected targets/carries
    per team and warn when they exceed 110% of that team's prior-season
    totals. No row is changed or dropped - this exists so stacked credits
    become visible in build logs."""
    prior_totals, proj_totals, _ = _team_usage_totals(scored, prior_usage)
    for team, agg in sorted(proj_totals.items()):
        prior = prior_totals.get(team)
        if not prior or prior["targets"] <= 0:
            continue
        for key in ("targets", "carries"):
            if prior[key] > 0 and agg[key] > TEAM_CONSERVATION_CAP * prior[key]:
                print(f"  [conservation] {team} projected {key} {agg[key]:.0f} "
                      f"exceed 110% of prior team total {prior[key]:.0f} (log-only)")


def _enforce_team_conservation(scored: list, contexts: list, prior_usage: dict) -> int:
    """FU3: turn the PR3 log-only diagnostic into a real constraint.

    For each team + usage key (targets, carries) whose scored candidates'
    projected sum exceeds TEAM_CONSERVATION_CAP x the team's prior-season
    total, scale down ONLY the credit above each candidate's prior usage
    (projected - prior), proportionally across that team's candidates, so
    the team sum lands exactly on the cap. Prior-role baselines are never
    cut - the guard removes stacked credit, not existing roles. Adjusted
    players' multitask projections are then recomputed through the same
    compute_multitask_predictions path with the scaled usage, so
    season1/cumulative/peak stay consistent with the stored usage.

    ``contexts`` is parallel to ``scored`` (score_one_player's private
    _proj_ctx dicts, or None). Returns the number of adjusted players.
    Mutates rows in place; adjusted rows are marked in
    component_details.projections (conservation_adjusted + factors)."""
    from data_building.breakout_engine.multitask_predictions import (
        compute_multitask_predictions,
    )

    prior_totals, proj_totals, proj_rows = _team_usage_totals(scored, prior_usage)
    ctx_by_id = {id(r): c for r, c in zip(scored, contexts)}

    # Per (team, key) credit scale factor in [0, 1]; 1.0 = no adjustment.
    factors: dict[tuple, float] = {}
    for team, agg in proj_totals.items():
        prior = prior_totals.get(team)
        if not prior:
            continue
        for key in ("targets", "carries"):
            if prior[key] <= 0 or agg[key] <= TEAM_CONSERVATION_CAP * prior[key]:
                continue
            cap = TEAM_CONSERVATION_CAP * prior[key]
            base_sum = 0.0
            credit_sum = 0.0
            for r in proj_rows.get(team, []):
                cd = json.loads(r["component_details"]) if isinstance(
                    r.get("component_details"), str) else (r.get("component_details") or {})
                proj = cd.get("projections") or {}
                p = float(proj.get(f"projected_{key}") or 0)
                b = float(proj.get(f"prior_{key}") or 0)
                # An arrival's prior baseline was earned on ANOTHER team: it
                # is not an established base in this team's offense, so the
                # whole projection counts as credit here. (Without this, a
                # team importing a WR1 sees base_sum alone exceed the cap,
                # the factor collapses to 0, and the cap still fails.)
                ctx = ctx_by_id.get(id(r))
                prev_team = str((ctx or {}).get("prev_usage", {}).get("team") or "")
                if prev_team and prev_team != team:
                    b = 0.0
                base_sum += min(p, b)
                credit_sum += max(0.0, p - b)
            if credit_sum <= 0:
                continue
            f = (cap - base_sum) / credit_sum
            factors[(team, key)] = min(1.0, max(0.0, f))

    if not factors:
        return 0

    adjusted = 0
    for team, rows in proj_rows.items():
        f_tgt = factors.get((team, "targets"))
        f_car = factors.get((team, "carries"))
        if f_tgt is None and f_car is None:
            continue
        for r in rows:
            ctx = ctx_by_id.get(id(r))
            if not ctx:
                continue
            cd = json.loads(r["component_details"]) if isinstance(
                r.get("component_details"), str) else dict(r.get("component_details") or {})
            proj = dict(cd.get("projections") or {})
            usage = dict(ctx["projected_usage"])
            changed = False
            prev_team = str(ctx["prev_usage"].get("team") or "")
            for key, f in (("targets", f_tgt), ("carries", f_car)):
                if f is None or f >= 1.0:
                    continue
                prior_v = float(proj.get(f"prior_{key}") or 0)
                if prev_team and prev_team != team:
                    prior_v = 0.0  # arrival: full projection is credit (above)
                cur = float(usage.get(key) or 0)
                if cur > prior_v:
                    usage[key] = prior_v + (cur - prior_v) * f
                    changed = True
            if not changed:
                continue
            cs = ctx["component_scores"]
            mt = compute_multitask_predictions(
                position=r["position"],
                breakout_score=ctx["aggregate"],
                readiness_score=cs["player_readiness"],
                confidence_score=cs["confidence"],
                role_trajectory_score=cs["role_trajectory"],
                projected_usage=usage,
                efficiency_metrics=ctx["efficiency_metrics"],
                prev_usage=ctx["prev_usage"],
                age=ctx["age"],
                competition_threat=ctx["competition_threat"],
                contested_share_targets=ctx["contested_share_targets"],
                opportunity_score=cs["opportunity_opened"],
                competition_removed_score=cs["competition_removed"],
                team_environment_score=cs["team_environment"],
            )
            prev_ppg = float(ctx["prev_usage"].get("ppr_ppg") or 0)
            s1 = mt.get("season1_ppr")
            if s1 is not None and prev_ppg > 0:
                s1 = round(0.80 * s1 + 0.20 * prev_ppg * 17, 1)
                mt["season1_ppr"] = s1
            if s1 is not None:
                r["season1_ppr"] = round(float(s1), 1)
                proj["season1_ppr"] = round(float(s1), 1)
            if mt.get("cumulative_ppr") is not None:
                r["cumulative_ppr"] = round(float(mt["cumulative_ppr"]), 1)
            if mt.get("peak_ppr") is not None:
                r["peak_ppr"] = round(float(mt["peak_ppr"]), 1)
            proj["projected_targets"] = round(float(usage.get("targets") or 0), 1)
            proj["projected_carries"] = round(float(usage.get("carries") or 0), 1)
            proj["conservation_adjusted"] = True
            if f_tgt is not None:
                proj["conservation_factor_targets"] = round(f_tgt, 3)
            if f_car is not None:
                proj["conservation_factor_carries"] = round(f_car, 3)
            cd["projections"] = proj
            r["component_details"] = json.dumps(cd)
            # The decline flag was computed from the pre-guard projection.
            prev_p = float(r.get("prev_ppr_ppg") or 0)
            if prev_p > 5.0 and s1 is not None:
                r["projected_decline"] = bool(float(s1) / 17 < prev_p)
            adjusted += 1
            print(f"  [conservation] {team} {r.get('player_name')}: usage credit "
                  f"scaled (targets x{f_tgt if f_tgt is not None else 1:.2f}, "
                  f"carries x{f_car if f_car is not None else 1:.2f}) -> "
                  f"season1 {r['season1_ppr']}")
    return adjusted


def build_season(
    prediction_season: int,
    rosters_by_season: dict,
    usage_by_season: dict,
    gsis_to_sleeper: dict,
    min_score: float = 30.0,
    dry_run: bool = False,
    output_json_dir: Optional[str] = None,
    as_of_date_override: Optional[date] = None,
) -> int:
    """
    Generate and save historical breakout scores for one prediction season.

    season=N scores predict the N+1 NFL season:
      - uses N stats as the "prior season" baseline
      - detects N → N+1 roster changes for vacated/added competition
      - as_of_date defaults to March 1 of year N+1 (backtesting anchor)
        but can be overridden to date.today() for live/cron use so these
        records outrank any stale live-pipeline rows in the DB query.
    """
    stats_season  = prediction_season          # Source of prior-season usage data
    target_season = prediction_season + 1      # The season being predicted
    as_of_date    = as_of_date_override or date(target_season, 3, 1)

    print(f"\n--- Season {prediction_season} (using {stats_season} stats → predicts {target_season}, as_of {as_of_date}) ---")

    # curr_rosters = who is on what team in the season being predicted
    # prev_rosters = who was on what team in the source stats season
    curr_rosters = rosters_by_season.get(target_season, {})
    prev_rosters = rosters_by_season.get(stats_season, {})
    prior_usage  = usage_by_season.get(stats_season, {})

    if not curr_rosters:
        print(f"  No roster data for {target_season} — skipping")
        return 0

    print(f"  {len(curr_rosters)} players in {target_season} rosters, "
          f"{len(prev_rosters)} in {stats_season} rosters")

    # Build competition/opportunity caches from stats_season → target_season changes
    print("  Detecting roster changes...")
    vacated_cache, departures_cache, arrivals_cache, incumbents_cache = detect_changes(
        prev_rosters, curr_rosters, prior_usage, prediction_season,
        gsis_to_sleeper=gsis_to_sleeper,
    )
    dep_count = sum(len(v) for v in departures_cache.values())
    arr_count = sum(len(v) for v in arrivals_cache.values())
    print(f"  {len(vacated_cache)} vacated slots, {dep_count} departures, {arr_count} arrivals")

    print("  Building team stats cache...")
    team_stats_cache = build_team_stats_cache(prior_usage)

    # Established producer filter: exclude anyone who already had a great season
    # through stats_season (inclusive) — pass stats_season+1 so the lookback window
    # covers up to and including stats_season.
    established_gsis = compute_established_producers(usage_by_season, stats_season + 1)
    print(f"  {len(established_gsis)} established producers excluded")

    # Re-open: RBs who changed teams after playing in a split backfield (snap < 0.55)
    # are legitimate breakout candidates at their new destination even if their annualized
    # PPR placed them in the top-N.  A committee back escaping to a clearer role should
    # be scored, not silently filtered.
    reopened = 0
    for gsis_id in list(established_gsis):
        prev = prev_rosters.get(gsis_id)
        curr = curr_rosters.get(gsis_id)
        if not prev or not curr:
            continue
        if curr.get("position") != "RB":
            continue
        if curr["team"] == prev["team"]:
            continue  # Stayed — still established
        u = prior_usage.get(gsis_id, {})
        if float(u.get("snap_share") or 0) < 0.55:
            established_gsis.discard(gsis_id)
            reopened += 1
            print(f"  Re-opened: {prev['name']} escaped split backfield "
                  f"({prev['team']}→{curr['team']}, snap={float(u.get('snap_share',0)):.0%})")
    if reopened:
        print(f"  {reopened} split-backfield RB(s) re-opened as breakout candidates")

    # Attach archetype profiles (context only) so score_one_player can label how
    # well each candidate's role fits the vacated targets. Profiles are keyed by
    # sleeper_id; map to gsis_id and attach to both the candidate roster entries
    # and the departed players in the vacated cache. No effect on the score.
    archetype_by_sleeper = load_archetype_cache(stats_season)
    if archetype_by_sleeper:
        arch_by_gsis = {
            g: archetype_by_sleeper[s]
            for g, s in gsis_to_sleeper.items()
            if s in archetype_by_sleeper
        }
        for gsis_id, prof in arch_by_gsis.items():
            if gsis_id in curr_rosters:
                curr_rosters[gsis_id]["archetype"] = prof
        for vac in vacated_cache.values():
            for dp in vac.get("departed_players", []):
                prof = arch_by_gsis.get(dp.get("player_id"))
                if prof:
                    dp["archetype"] = prof

    # Score each eligible player
    scored: list[dict] = []
    scored_ctx: list = []
    skipped_established = skipped_no_id = skipped_low = skipped_rookie = skipped_age = skipped_regression = 0

    for gsis_id, roster_entry in curr_rosters.items():
        if roster_entry["position"] not in POSITIONS:
            continue
        if roster_entry["team"] not in VALID_TEAMS:
            continue
        age = roster_entry.get("age")
        if age is None:
            continue
        # Positional age ceiling AND experience cap: a player who hasn't broken
        # out by these ages, or who is already in their 3rd+ NFL season, is usually
        # not a fresh breakout — exclude to keep the list young talent.
        #
        # Opportunity exception: an older / more-experienced player who just
        # inherited a REAL vacated role (a WR1's targets left, a lead back's carries
        # opened) still has a genuine breakout path — keep them, unless they're past
        # a hard ceiling. Already-elite producers are dropped by the established /
        # PPG-ceiling filters below, so this only surfaces ascending, not-yet-broken
        # players (e.g. a 27-yo WR2 stepping into a vacated WR1 role).
        _MAX_AGE = {"RB": 27, "WR": 27, "TE": 28, "QB": 28}
        _HARD_MAX_AGE = {"RB": 29, "WR": 29, "TE": 30, "QB": 31}
        _years_exp = int(roster_entry.get("years_exp") or 0)
        _pos = roster_entry["position"]
        _team = roster_entry["team"]
        if age > _MAX_AGE.get(_pos, 99) or _years_exp >= 3:
            _inherited = _inherited_real_opportunity(
                _team, _pos, gsis_id, vacated_cache, arrivals_cache)
            if age > _HARD_MAX_AGE.get(_pos, 99) or not _inherited:
                skipped_age += 1
                continue
        if gsis_id in established_gsis:
            skipped_established += 1
            continue

        sleeper_id = gsis_to_sleeper.get(gsis_id)
        if not sleeper_id:
            skipped_no_id += 1
            continue

        # prior_usage = player's stats_season performance (the "previous season"
        # relative to the target_season we're predicting)
        player_prev_usage = prior_usage.get(gsis_id, {})

        # Skip rookies — no prior-season data makes predictions unreliable
        years_exp = roster_entry.get("years_exp", 0)
        if not player_prev_usage or years_exp == 0:
            skipped_rookie += 1
            continue

        # PPG ceiling: an established (2+ yr) player already producing at an elite
        # PPR/game rate has already broken out — exclude by RATE, so a hurt-but-
        # elite season (e.g. 7 games / 14 PPG) doesn't slip past the top-N path.
        # Young risers are exempt (a high rate is the ascension we want to keep).
        from data_building.breakout_engine.config import (
            ESTABLISHED_PPG_MIN_GAMES, established_ppg_ceiling,
        )
        _ppg_ceiling = established_ppg_ceiling(roster_entry["position"], years_exp)
        if (_ppg_ceiling is not None
                and float(player_prev_usage.get("games", 0)) >= ESTABLISHED_PPG_MIN_GAMES
                and float(player_prev_usage.get("ppr_ppg", 0)) >= _ppg_ceiling):
            skipped_established += 1
            continue

        result = score_one_player(
            gsis_id=gsis_id,
            roster_entry=roster_entry,
            prev_usage=player_prev_usage,
            prediction_season=prediction_season,
            as_of_date=as_of_date,
            vacated_cache=vacated_cache,
            departures_cache=departures_cache,
            arrivals_cache=arrivals_cache,
            team_stats_cache=team_stats_cache,
            incumbents_cache=incumbents_cache,
        )
        if result is None:
            continue
        _ctx = result.pop("_proj_ctx", None)

        # PR5: the regression disqualifier is DELETED. A projected decline is
        # the model's honest output - it is stored as a flag on the row, not
        # censored, so future backtests are no longer survivorship-filtered.
        prev_ppg  = float(result.get("prev_ppr_ppg") or 0)
        model_ppg = (result.get("season1_ppr") or 0) / 17
        result["projected_decline"] = bool(prev_ppg > 5.0 and model_ppg < prev_ppg)

        # Situational gate: filter out stable incumbents who score well on
        # confidence+trajectory alone with no real path to more opportunity.
        # A player passes if ANY of:
        #   (a) meaningful roster-level change on their team (opp opened or comp removed)
        #   (b) they moved to a new team
        #   (c) strong emerging role — high snap share + strong trajectory score,
        #       i.e. a year-1/2 starter still ascending (Jeanty going into year 2)
        opp_score   = result.get("opportunity_opened_score", 0) or 0
        comp_score  = result.get("competition_removed_score", 0) or 0
        traj_score  = result.get("role_trajectory_score", 0) or 0
        prev_snap   = float(player_prev_usage.get("snap_share") or 0)
        is_arrival  = any(
            a["player_id"] == gsis_id
            for a in arrivals_cache.get((roster_entry["team"], roster_entry["position"]), [])
        )
        situational      = opp_score + comp_score >= 20 or is_arrival
        strong_emerging  = traj_score >= 55 and prev_snap >= 0.45
        if not situational and not strong_emerging:
            skipped_low += 1
            continue

        if result["breakout_opportunity_score"] < min_score:
            skipped_low += 1
            continue

        # Replace GSIS ID with Sleeper ID for DB storage
        result["player_id"] = sleeper_id
        scored.append(result)
        scored_ctx.append(_ctx)

    print(f"  {len(scored)} candidates (score>={min_score:.0f}) | "
          f"skipped: {skipped_established} established, "
          f"{skipped_rookie} rookies, {skipped_age} age-out, "
          f"{sum(1 for r in scored if r.get('projected_decline'))} projected-decline (kept, flagged), "
          f"{skipped_no_id} no sleeper ID, {skipped_low} low score")

    if not scored:
        print("  Nothing to save.")
        return 0

    # FU3: conservation is now a real guard, not just a log line. Over-
    # subscribed teams have their candidates' stacked usage credit scaled
    # back to the cap and their projections recomputed before anything is
    # ranked or saved. (_log_team_conservation remains as the diagnostic.)
    _n_adj = _enforce_team_conservation(scored, scored_ctx, prior_usage)
    if _n_adj:
        print(f"  [conservation] adjusted {_n_adj} player(s) on over-subscribed teams")
    _log_team_conservation(scored, prior_usage)


    # Rank exactly the way the site's board does: by the score/hit-probability/
    # projected-growth blend (dashboard_services.breakout_api._breakout_blend),
    # not by raw score. The env vars mirror that module's defaults.
    blend_w = min(1.0, max(0.0, float(os.environ.get("BREAKOUT_RANK_BLEND_WEIGHT", "0.5"))))
    growth_w = min(1.0, max(0.0, float(os.environ.get("BREAKOUT_RANK_GROWTH_WEIGHT", "0.2"))))

    def _blend(r: dict) -> float:
        score = float(r.get("breakout_opportunity_score") or 0) / 100.0
        prob = float(r.get("hit_probability") or 0)
        s1 = r.get("season1_ppr")
        prev = r.get("prev_ppr_ppg")
        if s1 is None or prev is None:
            return blend_w * score + (1.0 - blend_w) * prob
        growth = max(0.0, min(1.0, (0.85 * (float(s1) / 17.0 - float(prev)) + 1.0) / 6.0))
        return blend_w * score + (1.0 - blend_w - growth_w) * prob + growth_w * growth

    scored.sort(key=lambda x: -_blend(x))

    print(f"  Top candidates (ranked by site blend, weight={blend_w:.2f}):")
    for r in scored[:10]:
        suffix = f"hit_prob={r['hit_probability']:.0%}" if r["hit_probability"] is not None else "no pred"
        print(f"    {r['player_name']:<22} {r['position']} {r['team']:<4} "
              f"score={r['breakout_opportunity_score']:.0f}  {suffix}  "
              f"blend={_blend(r):.2f}")

    if dry_run:
        print(f"  [dry-run] Would save {len(scored)} rows")
        return len(scored)

    if output_json_dir:
        out_dir = Path(output_json_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"breakout_scores_{prediction_season}.json"
        with open(out_path, "w") as f:
            json.dump(scored, f, indent=2, default=str)
        print(f"  Saved {len(scored)} rows → {out_path}")

        # Write a supplemental positions file so the backtest can determine
        # top-12 per position even when usage_rows_{season}.json lacks positions.
        # Maps sleeper_id → {position, name} for all skill players in target_season.
        pos_map: dict[str, dict] = {}
        for gsis_id, entry in curr_rosters.items():
            sid = gsis_to_sleeper.get(gsis_id)
            if sid and entry.get("position") in POSITIONS:
                pos_map[sid] = {"position": entry["position"], "name": entry.get("name", "")}
        pos_path = out_dir / f"player_positions_{target_season}.json"
        with open(pos_path, "w") as f:
            json.dump(pos_map, f, indent=2)
        print(f"  Saved {len(pos_map)} player positions → {pos_path}")
        return len(scored)

    from data_building.breakout_engine.db_helpers import save_breakout_scores
    n_saved = save_breakout_scores(scored)
    print(f"  Saved {n_saved} rows to DB")
    return n_saved


def run(
    seasons: list[int],
    min_score: float = 30.0,
    dry_run: bool = False,
    output_json_dir: Optional[str] = None,
    as_of_date_override: Optional[date] = None,
) -> None:
    # season=N uses N stats and detects N→N+1 roster changes.
    # Rosters needed: source seasons N and target seasons N+1.
    # Usage needed: source seasons N, plus 5 years of history for established-producer detection.
    all_roster_seasons = sorted(set(seasons) | {s + 1 for s in seasons})

    earliest_source  = min(seasons)
    lookback_start   = max(earliest_source - 5, 2016)
    history_seasons  = list(range(lookback_start, earliest_source))
    all_usage_seasons = sorted(set(seasons) | set(history_seasons))

    print("=== Historical Breakout Score Builder ===")
    print(f"Prediction seasons: {seasons}")
    print(f"Fetching roster data for seasons: {all_roster_seasons}")
    if history_seasons:
        print(f"Loading {len(history_seasons)}-year usage history ({history_seasons[0]}-{history_seasons[-1]}) for established-producer filter")
    print()

    rosters_by_season, gsis_to_sleeper, pfr_to_gsis = load_rosters(all_roster_seasons)
    # Target-season rosters (stats season -> following season's {gsis: team})
    # drive the injury-vacancy prior adjustment: only absences by players
    # still on the team next season count as a reverting vacancy.
    _target_rosters = {
        s: {g: (e.get("team") or "")
            for g, e in rosters_by_season.get(s + 1, {}).items()}
        for s in all_usage_seasons
    }
    usage_by_season = load_usage_stats(
        all_usage_seasons, pfr_to_gsis, gsis_to_sleeper,
        target_rosters=_target_rosters)

    # Write usage_rows_{season}.json to cache/player_history/ for each source season
    # that doesn't already have one.  The backtest script reads these files to compute
    # prior-season PPG for the relative breakout definition (player × 1.15).
    _usage_cache_dir = Path("cache/player_history")
    _usage_cache_dir.mkdir(parents=True, exist_ok=True)
    for src_season in sorted(seasons):
        _dest = _usage_cache_dir / f"usage_rows_{src_season}.json"
        if _dest.exists():
            continue
        season_usage = usage_by_season.get(src_season, {})
        if not season_usage:
            continue
        rows_out = []
        for gsis_id, u in season_usage.items():
            sleeper_id = gsis_to_sleeper.get(gsis_id)
            if not sleeper_id:
                continue
            rows_out.append({"id": sleeper_id, "position": u.get("position", ""),
                              "name": u.get("name", ""), "usage": u})
        with open(_dest, "w") as _f:
            json.dump(rows_out, _f, indent=2)
        print(f"  Wrote {len(rows_out)} usage rows → {_dest}")

    total_saved = 0
    for season in sorted(seasons):
        n = build_season(
            prediction_season=season,
            rosters_by_season=rosters_by_season,
            usage_by_season=usage_by_season,
            gsis_to_sleeper=gsis_to_sleeper,
            min_score=min_score,
            dry_run=dry_run,
            output_json_dir=output_json_dir,
            as_of_date_override=as_of_date_override,
        )
        total_saved += n

    dest = output_json_dir or "DB"
    print(f"\n=== Done: {total_saved} total rows {'(dry-run)' if dry_run else f'saved to {dest}'} ===")
    if not dry_run:
        flag = f"--from-json {output_json_dir}" if output_json_dir else ""
        print(
            f"Run backtest_multitask.py {flag}--season <N> to evaluate predictions "
            "against actual outcomes."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build historical breakout scores for backtesting")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--season", type=int, help="Single prediction season (e.g. 2023)")
    group.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023],
                       help="One or more prediction seasons (default: 2022 2023)")
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="Minimum breakout score to save (default: 0 = the full "
                             "candidate pool). This table is a backtest/training source, "
                             "so save every scored candidate; consumers filter at read "
                             "time (e.g. the site uses score>=60). A stray higher cutoff "
                             "on one season's backfill is what truncated the 2024 data.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute scores but do not write")
    parser.add_argument("--output-json", metavar="DIR", default=None,
                        help="Write scores to JSON files in DIR instead of the database "
                             "(e.g. cache/backtest); creates DIR/breakout_scores_{season}.json")
    args = parser.parse_args()

    target_seasons = [args.season] if args.season else args.seasons
    run(target_seasons, min_score=args.min_score, dry_run=args.dry_run,
        output_json_dir=args.output_json)
