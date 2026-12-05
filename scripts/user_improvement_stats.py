#!/usr/bin/env python3
"""User improvement stats for BR Fantasy (one-off, READ-ONLY).

Metric 1 from the user-improvement research: did connected user-teams
improve after connecting, relative to the other teams in their own
league? Measured as a difference-in-differences (DiD) on the weekly
``playoff_odds`` snapshots:

  * user delta  = the user roster's playoff_probability at the league's
    latest weekly snapshot minus at its baseline snapshot,
  * mate delta  = the same change for every OTHER roster in the league,
    excluding ALL site user rosters in that league (mates are untreated
    as far as we know), summarised per league as the MEDIAN mate delta,
  * team DiD    = user delta - median mate delta.

A positive DiD means the user's odds rose more (or fell less) than the
typical league mate over the same window. This is observational: users
may connect because a team is already rising, snapshots are
visit-driven, and there is no holdout. Never publish it as proof the
site caused the improvement.

BASELINE WEEK DEFINITION (the honest part):
``playoff_odds`` rows carry a week number and a ``calculated_at``
timestamp, but the codebase has NO calendar table mapping NFL weeks to
dates (the current week comes from live provider state), so there is no
exact "week containing added_at" lookup. This script therefore uses
each snapshot's ``calculated_at`` as the date proxy:

  * baseline = the FIRST weekly snapshot of the league whose
    ``calculated_at`` is on or after ``user_leagues.added_at``;
  * if ``added_at`` is missing, or it predates every snapshot of the
    league, the league's EARLIEST snapshot is the baseline and the team
    is flagged ``baseline_predates_connect`` (its window may include
    time from before the connect date; the count is reported, never
    hidden);
  * if ``added_at`` is after the league's latest snapshot, there is no
    post-connect baseline at all: the team is excluded and counted as
    ``connected_after_latest_snapshot``.

The window runs from the baseline week to the league's LATEST weekly
snapshot, and mates are measured over the exact same two weeks.

User-team -> roster resolution is imported from
``scripts/sitewide_playoff_stats.py`` (PR #3442) so the two scripts
agree team for team: ``user_leagues.team_id`` when numeric, else the
``account_league_visits.roster_id`` fallback, with the same
``user_league_exclusions`` filter ``list_user_leagues`` applies. Rows
that resolve to no roster are ``unjoinable``: counted, never guessed.

Exclusion reasons (every denominator is in the JSON):
``unjoinable``, ``no_coverage`` (no weekly snapshot for the league, or
the roster never appears in one), ``single_snapshot`` (the roster, or
its window, spans fewer than 2 distinct weeks),
``connected_after_latest_snapshot``, ``no_mate_pair`` (no league mate
has both endpoint snapshots), ``missing_endpoint`` (a probability is
NULL at an endpoint).

Secondary block: the same DiD on win pct ((W + 0.5*T) / (W+L+T) from
``current_wins/losses/ties`` at the two endpoint snapshots), over the
same teams. Raw win totals are never diffed: windows differ in length.

Usage (production, where DATABASE_URL is set -- Render shell on the
web service, or a one-off cron in the cron_daily.py pattern):

    python -u scripts/user_improvement_stats.py [--season 2026]

Output: one human-readable summary line, then a single JSON blob.
The script only SELECTs; it writes nothing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import statistics
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

logger = logging.getLogger("user_improvement_stats")

SEASON_DEFAULT = 2026

BASELINE_DEFINITION = (
    "first weekly snapshot whose calculated_at is on or after "
    "user_leagues.added_at; fallback to the league's earliest snapshot "
    "(flagged baseline_predates_connect) when added_at is missing or "
    "predates every snapshot; teams connected after the latest "
    "snapshot are excluded (connected_after_latest_snapshot). No "
    "calendar week-to-date table exists in the codebase, so snapshot "
    "calculated_at is the date proxy."
)


def _load_sitewide():
    """Import the sibling #3442 script, however this file was loaded."""
    try:
        import sitewide_playoff_stats as module

        return module
    except ImportError:
        path = Path(__file__).resolve().parent / "sitewide_playoff_stats.py"
        spec = importlib.util.spec_from_file_location("sitewide_playoff_stats", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("sitewide_playoff_stats", module)
        spec.loader.exec_module(module)
        return module


S = _load_sitewide()
parse_roster_id = S.parse_roster_id
resolve_roster_id = S.resolve_roster_id


# ── Pure helpers (unit-tested) ──────────────────────────────────────────────


def _num(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None


def build_snapshots(weekly_rows: list[dict]) -> dict:
    """Flat weekly rows -> {league_id: {week: {"rows", "calculated_at"}}}.

    A week's ``calculated_at`` is the LATEST timestamp among its rows:
    the last time that week's sim was recorded.
    """
    snapshots: dict[str, dict[int, dict]] = {}
    for row in weekly_rows or []:
        league_id = str(row.get("league_id"))
        week = row.get("week")
        roster = parse_roster_id(row.get("roster_id"))
        if week is None or roster is None:
            continue
        week = int(week)
        entry = snapshots.setdefault(league_id, {}).setdefault(
            week, {"rows": {}, "calculated_at": None}
        )
        entry["rows"][roster] = row
        stamp = _to_date(row.get("calculated_at"))
        if stamp is not None and (
            entry["calculated_at"] is None or stamp > entry["calculated_at"]
        ):
            entry["calculated_at"] = stamp
    return snapshots


def select_baseline_week(
    weeks: list[int], week_times: dict[int, date | None], added_at
) -> tuple[int | None, bool, str | None]:
    """(baseline_week, baseline_predates_connect, exclusion_reason).

    Exactly one of baseline_week / exclusion_reason is None-able: when
    exclusion_reason is set, baseline_week is None.
    """
    ordered = sorted(weeks)
    if not ordered:
        return None, False, "no_coverage"
    added = _to_date(added_at)
    earliest = ordered[0]
    if added is None:
        return earliest, True, None
    timed = [(w, week_times.get(w)) for w in ordered if week_times.get(w) is not None]
    if not timed:
        return earliest, True, None
    if added > max(stamp for _, stamp in timed):
        return None, False, "connected_after_latest_snapshot"
    if added <= min(stamp for _, stamp in timed):
        # Connect predates every snapshot: earliest is the baseline and
        # is flagged, per the definition in the module docstring.
        return earliest, True, None
    for week, stamp in timed:
        if stamp >= added:
            return week, False, None
    return earliest, True, None  # pragma: no cover - guarded above


def _win_pct(row: dict) -> float | None:
    wins = _num(row.get("current_wins"))
    losses = _num(row.get("current_losses"))
    ties = _num(row.get("current_ties")) or 0.0
    if wins is None or losses is None:
        return None
    games = wins + losses + ties
    if games <= 0:
        return None
    return 100.0 * (wins + 0.5 * ties) / games


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 2) if values else None


def _share_gt0(values: list[float]) -> float | None:
    if not values:
        return None
    return round(100.0 * sum(1 for v in values if v > 0) / len(values), 1)


def _summarize(results: list[dict]) -> dict:
    user_deltas = [r["user_delta"] for r in results]
    mate_deltas = [r["mate_median_delta"] for r in results]
    dids = [r["did"] for r in results]
    windows = [r["window_weeks"] for r in results]
    return {
        "teams": len(results),
        "median_user_delta": _median(user_deltas),
        "mean_user_delta": _mean(user_deltas),
        "median_mate_delta": _median(mate_deltas),
        "mean_mate_delta": _mean(mate_deltas),
        "median_did": _median(dids),
        "mean_did": _mean(dids),
        "pct_did_positive": _share_gt0(dids),
        "pct_user_delta_positive": _share_gt0(user_deltas),
        "median_window_weeks": _median([float(w) for w in windows]),
    }


def _summarize_winpct(results: list[dict]) -> dict:
    wp = [r for r in results if r.get("winpct_did") is not None]
    return {
        "teams": len(wp),
        "median_user_winpct_delta": _median([r["winpct_user_delta"] for r in wp]),
        "mean_user_winpct_delta": _mean([r["winpct_user_delta"] for r in wp]),
        "median_mate_winpct_delta": _median([r["winpct_mate_median_delta"] for r in wp]),
        "mean_mate_winpct_delta": _mean([r["winpct_mate_median_delta"] for r in wp]),
        "median_winpct_did": _median([r["winpct_did"] for r in wp]),
        "mean_winpct_did": _mean([r["winpct_did"] for r in wp]),
        "pct_winpct_did_positive": _share_gt0([r["winpct_did"] for r in wp]),
    }


def compute_improvement(user_teams: list[dict], snapshots: dict) -> dict:
    """DiD aggregation from already-fetched rows (pure).

    ``user_teams`` rows: {account_id, platform, league_id, roster_id,
    added_at} with roster_id already resolved (None = unjoinable).
    ``snapshots`` is build_snapshots() output.
    """
    # Every site user roster per league: mates exclude ALL of them.
    user_rosters_by_league: dict[str, set[int]] = {}
    for team in user_teams:
        if team.get("roster_id") is not None:
            user_rosters_by_league.setdefault(str(team.get("league_id")), set()).add(
                team["roster_id"]
            )

    exclusions = {
        "unjoinable": 0,
        "no_coverage": 0,
        "single_snapshot": 0,
        "connected_after_latest_snapshot": 0,
        "no_mate_pair": 0,
        "missing_endpoint": 0,
    }
    results: list[dict] = []

    for team in user_teams:
        league_id = str(team.get("league_id"))
        roster = team.get("roster_id")
        if roster is None:
            exclusions["unjoinable"] += 1
            continue
        league_snaps = snapshots.get(league_id) or {}
        if not league_snaps:
            exclusions["no_coverage"] += 1
            continue
        roster_weeks = [w for w, e in league_snaps.items() if roster in e["rows"]]
        if not roster_weeks:
            exclusions["no_coverage"] += 1
            continue
        if len(set(roster_weeks)) < 2:
            exclusions["single_snapshot"] += 1
            continue

        weeks = sorted(league_snaps)
        latest_week = weeks[-1]
        week_times = {w: league_snaps[w]["calculated_at"] for w in weeks}
        baseline_week, flagged, reason = select_baseline_week(
            weeks, week_times, team.get("added_at")
        )
        if reason is not None:
            exclusions[reason] += 1
            continue
        if baseline_week >= latest_week:
            exclusions["single_snapshot"] += 1
            continue

        baseline_rows = league_snaps[baseline_week]["rows"]
        latest_rows = league_snaps[latest_week]["rows"]
        user_base = baseline_rows.get(roster)
        user_latest = latest_rows.get(roster)
        if user_base is None or user_latest is None:
            exclusions["single_snapshot"] += 1
            continue
        base_pp = _num(user_base.get("playoff_probability"))
        latest_pp = _num(user_latest.get("playoff_probability"))
        if base_pp is None or latest_pp is None:
            exclusions["missing_endpoint"] += 1
            continue
        user_delta = round(latest_pp - base_pp, 2)

        user_rosters = user_rosters_by_league.get(league_id, set())
        mate_deltas: list[float] = []
        mate_wp_deltas: list[float] = []
        for mate_id, mate_base in baseline_rows.items():
            if mate_id in user_rosters:
                continue
            mate_latest = latest_rows.get(mate_id)
            if mate_latest is None:
                continue
            mate_base_pp = _num(mate_base.get("playoff_probability"))
            mate_latest_pp = _num(mate_latest.get("playoff_probability"))
            if mate_base_pp is None or mate_latest_pp is None:
                continue
            mate_deltas.append(round(mate_latest_pp - mate_base_pp, 2))
            mate_wp_base, mate_wp_latest = _win_pct(mate_base), _win_pct(mate_latest)
            if mate_wp_base is not None and mate_wp_latest is not None:
                mate_wp_deltas.append(round(mate_wp_latest - mate_wp_base, 2))
        if not mate_deltas:
            exclusions["no_mate_pair"] += 1
            continue

        mate_median = round(statistics.median(mate_deltas), 2)
        mate_mean = round(statistics.fmean(mate_deltas), 2)

        wp_base, wp_latest = _win_pct(user_base), _win_pct(user_latest)
        winpct_user_delta = (
            round(wp_latest - wp_base, 2)
            if wp_base is not None and wp_latest is not None
            else None
        )
        winpct_mate_median = (
            round(statistics.median(mate_wp_deltas), 2) if mate_wp_deltas else None
        )
        winpct_did = (
            round(winpct_user_delta - winpct_mate_median, 2)
            if winpct_user_delta is not None and winpct_mate_median is not None
            else None
        )

        results.append(
            {
                "account_id": team.get("account_id"),
                "platform": str(team.get("platform") or "unknown").lower(),
                "league_id": league_id,
                "roster_id": roster,
                "baseline_week": baseline_week,
                "latest_week": latest_week,
                "window_weeks": latest_week - baseline_week,
                "baseline_predates_connect": bool(flagged),
                "user_delta": user_delta,
                "mate_median_delta": mate_median,
                "mate_mean_delta": mate_mean,
                "mate_n": len(mate_deltas),
                "did": round(user_delta - mate_median, 2),
                "winpct_user_delta": winpct_user_delta,
                "winpct_mate_median_delta": winpct_mate_median,
                "winpct_did": winpct_did,
            }
        )

    by_platform: dict[str, dict] = {}
    platforms = sorted({r["platform"] for r in results})
    for platform in platforms:
        subset = [r for r in results if r["platform"] == platform]
        by_platform[platform] = {
            **_summarize(subset),
            "winpct": _summarize_winpct(subset),
        }

    accounts: dict[str, list[dict]] = {}
    for result in results:
        if result["account_id"] is not None:
            accounts.setdefault(str(result["account_id"]), []).append(result)
    per_account = [
        {
            "account_id": account_id,
            "teams_in_did": len(rows),
            "median_did": _median([r["did"] for r in rows]),
            "mean_user_delta": _mean([r["user_delta"] for r in rows]),
        }
        for account_id, rows in accounts.items()
    ]
    per_account.sort(key=lambda r: (-r["teams_in_did"], str(r["account_id"])))

    return {
        "overall": _summarize(results),
        "winpct": _summarize_winpct(results),
        "by_platform": by_platform,
        "per_account": per_account,
        "denominators": {
            "user_teams": len(user_teams),
            "teams_in_did": len(results),
            "exclusions": exclusions,
            "baseline_predates_connect": sum(
                1 for r in results if r["baseline_predates_connect"]
            ),
        },
        "baseline_definition": BASELINE_DEFINITION,
        "teams_detail": results,
    }


# ── DB layer (SELECT-only) ──────────────────────────────────────────────────


def _fetch_all(cur, sql: str, params: tuple = ()) -> list[dict]:
    cur.execute(sql, params)
    return [dict(row) for row in (cur.fetchall() or [])]


def fetch_user_teams(cur, season: int, columns: dict) -> list[dict]:
    """Connected user-teams with added_at.

    Mirrors sitewide_playoff_stats.fetch_user_teams exactly (same
    exclusions filter, same visits join, same roster resolution); the
    only addition is the ``ul.added_at`` column this metric needs.
    """
    has_visits = "account_league_visits" in columns
    has_exclusions = "user_league_exclusions" in columns
    has_added_at = "added_at" in (columns.get("user_leagues") or set())
    exclusion = (
        "AND NOT EXISTS (SELECT 1 FROM user_league_exclusions x "
        "WHERE x.account_id = ul.account_id AND x.platform = ul.platform "
        "AND x.league_id = ul.league_id "
        "AND x.season = COALESCE(ul.season, 0)) "
        if has_exclusions
        else ""
    )
    visits_join = (
        "LEFT JOIN account_league_visits v "
        "ON v.account_id = ul.account_id AND v.platform = ul.platform "
        "AND v.league_id = ul.league_id "
        "AND v.season = COALESCE(ul.season, 0) "
        if has_visits
        else ""
    )
    visit_col = "v.roster_id AS visit_roster_id" if has_visits else "NULL AS visit_roster_id"
    added_col = "ul.added_at AS added_at" if has_added_at else "NULL AS added_at"
    rows = _fetch_all(
        cur,
        "SELECT ul.account_id, LOWER(ul.platform) AS platform, "
        "ul.league_id, ul.team_id, " + visit_col + ", " + added_col + " "
        "FROM user_leagues ul " + visits_join +
        "WHERE ul.season = %s " + exclusion,
        (season,),
    )
    return [
        {
            "account_id": row.get("account_id"),
            "platform": row.get("platform"),
            "league_id": row.get("league_id"),
            "roster_id": resolve_roster_id(row.get("team_id"), row.get("visit_roster_id")),
            "added_at": row.get("added_at"),
        }
        for row in rows
    ]


def fetch_all_weekly(cur, season: int) -> list[dict]:
    """Every weekly playoff_odds row for the season (all weeks)."""
    return _fetch_all(
        cur,
        "SELECT league_id, week, roster_id, playoff_probability, "
        "current_wins, current_losses, current_ties, calculated_at "
        "FROM playoff_odds WHERE season = %s "
        "ORDER BY league_id, week, roster_id",
        (season,),
    )


def collect_stats(conn, season: int) -> dict:
    """Run every SELECT against an already-open connection."""
    with conn.cursor() as cur:
        columns = S.probe_columns(cur)
        if "user_leagues" not in columns:
            raise RuntimeError("user_leagues table not found; nothing to measure.")
        user_teams = fetch_user_teams(cur, season, columns)
        weekly_rows = fetch_all_weekly(cur, season) if "playoff_odds" in columns else []

    result = compute_improvement(user_teams, build_snapshots(weekly_rows))
    result["season"] = season
    result["snapshot_tables_present"] = sorted(
        table for table in ("playoff_odds",) if table in columns
    )
    return result


def summary_line(result: dict) -> str:
    overall = result["overall"]
    den = result["denominators"]
    return (
        f"USER_IMPROVEMENT_STATS season={result['season']}: "
        f"{overall['teams']} user-teams in DiD (of {den['user_teams']} "
        f"connected, exclusions {den['exclusions']}); "
        f"median user delta {overall['median_user_delta']} pts, "
        f"median mate delta {overall['median_mate_delta']} pts, "
        f"median DiD {overall['median_did']} pts; "
        f"{overall['pct_did_positive']}% of user teams improved vs "
        f"their league mates (DiD > 0); "
        f"{den['baseline_predates_connect']} baselines predate connect "
        f"(flagged, see baseline_definition)."
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=SEASON_DEFAULT)
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from dashboard_services.db import get_conn

    with get_conn() as conn:
        result = collect_stats(conn, args.season)

    line = summary_line(result)
    logger.info(line)
    print(line)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
