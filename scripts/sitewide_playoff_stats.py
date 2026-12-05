#!/usr/bin/env python3
"""Site-wide playoff / title stats for BR Fantasy (one-off, READ-ONLY).

Answers, for one season, across EVERY connected user (not one account):

  * how many user-teams are connected (``user_leagues``, with the same
    ``user_league_exclusions`` filter ``list_user_leagues`` applies),
  * how many of those user-teams have a playoff-odds snapshot at all
    (COVERAGE -- snapshots are visit-driven: a league's odds are only
    recorded when someone opens its Playoff Odds page, so covered-only
    percentages must never be quoted as if they covered all users),
  * among the covered user-teams: % with playoff probability >= 50,
    % sitting in an approximate top-6 spot, and average playoff %,
  * Title % IF (and only if) it is persisted: on current main the
    championship sim's ``title_probability`` is snapshotted on
    ``playoff_odds_daily`` (see dashboard_services/playoff_odds_history),
    while the weekly ``playoff_odds`` table has no title column. This
    script probes the live schema first; when no title column exists,
    or it exists but is entirely NULL, it reports
    ``title_status="not_persisted"`` and does NOT invent a number.
    Computing Title % site-wide in that case needs a follow-up that
    runs the championship sim per distinct league (out of scope for v1).

"Top-6 approx" rank: within a league's latest weekly snapshot, teams are
ordered by wins + 0.5 * ties (desc), then avg_final_wins (desc) -- the
ordering from the site-wide research draft. It is an APPROXIMATION: it
ignores division seeding and leagues whose playoff field is not 6.

User-team -> roster resolution mirrors the site: ``user_leagues.team_id``
when it is numeric, else the ``account_league_visits.roster_id`` fallback.
Rows where neither resolves are counted as ``unjoinable`` / uncovered --
never guessed and never silently dropped.

Usage (production, where DATABASE_URL is set -- Render shell on the web
service, or a one-off cron in the cron_daily.py pattern):

    python scripts/sitewide_playoff_stats.py [--season 2026]

Output: one human-readable summary line, then a single JSON blob.
The script only SELECTs; it writes nothing.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("sitewide_playoff_stats")

SEASON_DEFAULT = 2026
_NUMERIC_ID = re.compile(r"^[0-9]+$")

# Candidate persisted Title % columns, in preference order per table.
# playoff_odds_daily is preferred: that is where the championship sim
# snapshots title_probability on current main.
TITLE_COLUMN_CANDIDATES = (
    "title_probability",
    "title_pct",
    "title_percentage",
    "championship_probability",
)
TITLE_TABLE_PREFERENCE = ("playoff_odds_daily", "playoff_odds")


# ── Pure helpers (unit-tested) ──────────────────────────────────────────────


def parse_roster_id(value) -> int | None:
    """int roster id for a numeric stored id, else None.

    Stored team ids are not always roster ids: ESPN rows can still hold
    an owner SWID and Fleaflicker rows a platform owner id until the
    viewer-resolution path rewrites them. Only a plain integer string
    can join to playoff_odds.roster_id.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not _NUMERIC_ID.match(text):
        return None
    return int(text)


def resolve_roster_id(team_id, visit_roster_id) -> int | None:
    """A user-team's roster id: team_id first, visits table as fallback."""
    return parse_roster_id(team_id) or parse_roster_id(visit_roster_id)


def find_title_column(columns_by_table: dict) -> tuple[str, str] | None:
    """(table, column) holding persisted Title %, or None.

    ``columns_by_table`` maps table name -> iterable of column names,
    as probed from information_schema on the live database.
    """
    for table in TITLE_TABLE_PREFERENCE:
        columns = {str(c).lower() for c in (columns_by_table.get(table) or ())}
        for candidate in TITLE_COLUMN_CANDIDATES:
            if candidate in columns:
                return table, candidate
    return None


def _num(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def league_rank_map(weekly_rows: list[dict]) -> dict[int, int]:
    """roster_id -> 1..N approx rank for one league's weekly snapshot.

    Order: wins + 0.5 * ties desc, then avg_final_wins desc, then
    roster_id asc so ties resolve deterministically.
    """

    def key(row):
        wins = _num(row.get("current_wins")) or 0.0
        ties = _num(row.get("current_ties")) or 0.0
        avg_final = _num(row.get("avg_final_wins")) or 0.0
        roster = parse_roster_id(row.get("roster_id"))
        return (-(wins + 0.5 * ties), -avg_final, roster if roster is not None else 0)

    ordered = sorted(weekly_rows, key=key)
    ranks: dict[int, int] = {}
    for idx, row in enumerate(ordered, start=1):
        roster = parse_roster_id(row.get("roster_id"))
        if roster is not None and roster not in ranks:
            ranks[roster] = idx
    return ranks


def _empty_bucket() -> dict:
    return {
        "user_teams": 0,
        "users": set(),
        "leagues": set(),
        "unjoinable": 0,
        "covered": 0,
        "pct_ge_50": 0,
        "_playoff_sum": 0.0,
        "_playoff_n": 0,
        "_top6_denominator": 0,
        "_top6_n": 0,
        "_title_sum": 0.0,
        "_title_n": 0,
        "_title_gt0_n": 0,
    }


def _finalize(bucket: dict, total_user_teams: int) -> dict:
    covered = bucket["covered"]
    title_n = bucket["_title_n"]
    return {
        "user_teams": bucket["user_teams"],
        "users": len(bucket["users"]),
        "leagues": len(bucket["leagues"]),
        "unjoinable": bucket["unjoinable"],
        "covered": covered,
        # Coverage is against ALL connected user-teams in this bucket,
        # never against covered-only.
        "coverage_pct": _pct(covered, bucket["user_teams"]),
        "pct_playoff_ge_50": _pct(bucket["pct_ge_50"], covered),
        "n_playoff_ge_50": bucket["pct_ge_50"],
        "avg_playoff_pct": _avg(bucket["_playoff_sum"], bucket["_playoff_n"]),
        "top6_denominator": bucket["_top6_denominator"],
        "n_top6_approx": bucket["_top6_n"],
        "pct_top6_approx": _pct(bucket["_top6_n"], bucket["_top6_denominator"]),
        "title_covered": title_n,
        "title_coverage_pct": _pct(title_n, covered),
        "avg_title_pct": _avg(bucket["_title_sum"], title_n),
        "pct_title_gt_0": _pct(bucket["_title_gt0_n"], title_n),
        "_total_user_teams": total_user_teams,
    }


def _pct(numerator: int, denominator: int) -> float | None:
    if not denominator:
        return None
    return round(100.0 * numerator / denominator, 1)


def _avg(total: float, n: int) -> float | None:
    if not n:
        return None
    return round(total / n, 1)


def compute_stats(
    user_teams: list[dict],
    weekly_by_league: dict[str, list[dict]],
    daily_by_league: dict[str, list[dict]],
    title_source: tuple[str, str] | None,
) -> dict:
    """Aggregate site-wide stats from already-fetched rows (pure).

    ``user_teams`` rows: {account_id, platform, league_id, roster_id}
    with roster_id already resolved (None = unjoinable).
    ``weekly_by_league`` / ``daily_by_league`` map league_id -> the
    league's LATEST snapshot rows ({roster_id, playoff_probability,
    current_wins, current_ties, avg_final_wins[, title_probability]}).
    ``title_source`` is the probed (table, column) or None; daily rows
    carry the probed value normalised onto ``title_probability``, as do
    weekly rows when the title column lives on the weekly table.
    """
    weekly_lookup: dict[tuple[str, int], dict] = {}
    weekly_ranks: dict[str, dict[int, int]] = {}
    for league_id, rows in (weekly_by_league or {}).items():
        weekly_ranks[str(league_id)] = league_rank_map(rows)
        for row in rows:
            roster = parse_roster_id(row.get("roster_id"))
            if roster is not None:
                weekly_lookup[(str(league_id), roster)] = row

    daily_lookup: dict[tuple[str, int], dict] = {}
    for league_id, rows in (daily_by_league or {}).items():
        for row in rows:
            roster = parse_roster_id(row.get("roster_id"))
            if roster is not None:
                daily_lookup[(str(league_id), roster)] = row

    buckets: dict[str, dict] = {"overall": _empty_bucket()}
    for team in user_teams:
        platform = str(team.get("platform") or "unknown").lower()
        bucket = buckets.setdefault(platform, _empty_bucket())
        for target in (buckets["overall"], bucket):
            target["user_teams"] += 1
            if team.get("account_id") is not None:
                target["users"].add(team["account_id"])
            target["leagues"].add(str(team.get("league_id")))

        roster = team.get("roster_id")
        league_id = str(team.get("league_id"))
        if roster is None:
            for target in (buckets["overall"], bucket):
                target["unjoinable"] += 1
            continue

        weekly_row = weekly_lookup.get((league_id, roster))
        daily_row = daily_lookup.get((league_id, roster))
        if weekly_row is None and daily_row is None:
            continue  # connected, joinable, but no snapshot: uncovered

        # Playoff %: weekly snapshot wins (it is the canonical weekly
        # record); fall back to the fresher daily snapshot.
        playoff_pct = None
        if weekly_row is not None:
            playoff_pct = _num(weekly_row.get("playoff_probability"))
        if playoff_pct is None and daily_row is not None:
            playoff_pct = _num(daily_row.get("playoff_probability"))

        title_pct = None
        if title_source is not None:
            title_table = title_source[0]
            source_row = daily_row if title_table == "playoff_odds_daily" else weekly_row
            if source_row is not None:
                title_pct = _num(source_row.get("title_probability"))

        rank = None
        if weekly_row is not None:
            rank = weekly_ranks.get(league_id, {}).get(roster)

        for target in (buckets["overall"], bucket):
            target["covered"] += 1
            if playoff_pct is not None:
                target["_playoff_sum"] += playoff_pct
                target["_playoff_n"] += 1
                if playoff_pct >= 50:
                    target["pct_ge_50"] += 1
            if rank is not None:
                target["_top6_denominator"] += 1
                if rank <= 6:
                    target["_top6_n"] += 1
            if title_pct is not None:
                target["_title_sum"] += title_pct
                target["_title_n"] += 1
                if title_pct > 0:
                    target["_title_gt0_n"] += 1

    overall = _finalize(buckets["overall"], buckets["overall"]["user_teams"])
    by_platform = {
        name: _finalize(bucket, buckets["overall"]["user_teams"])
        for name, bucket in buckets.items()
        if name != "overall"
    }
    for finalized in (overall, *by_platform.values()):
        finalized.pop("_total_user_teams", None)

    title_found = title_source is not None and overall["title_covered"] > 0
    return {
        "overall": overall,
        "by_platform": by_platform,
        "title_status": "persisted" if title_found else "not_persisted",
        "title_source": (
            {"table": title_source[0], "column": title_source[1]}
            if title_source is not None
            else None
        ),
        "title_note": (
            "Title % read from the persisted snapshot column."
            if title_found
            else "No non-null persisted Title % found. Site-wide Title % "
            "needs a follow-up that runs the championship sim per "
            "distinct league; v1 does not invent it."
        ),
    }


# ── DB layer (SELECT-only) ──────────────────────────────────────────────────


def _fetch_all(cur, sql: str, params: tuple = ()) -> list[dict]:
    cur.execute(sql, params)
    return [dict(row) for row in (cur.fetchall() or [])]


def probe_columns(cur) -> dict[str, set[str]]:
    """table -> column names for the tables this script reads."""
    rows = _fetch_all(
        cur,
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_name IN ('user_leagues', 'account_league_visits', "
        "'user_league_exclusions', 'playoff_odds', 'playoff_odds_daily')",
    )
    columns: dict[str, set[str]] = {}
    for row in rows:
        columns.setdefault(row["table_name"], set()).add(row["column_name"])
    return columns


def fetch_user_teams(cur, season: int, has_visits: bool, has_exclusions: bool) -> list[dict]:
    """Connected user-teams for ``season``, exclusions applied.

    Mirrors list_user_leagues (dashboard_services/accounts.py): a league
    is excluded when a user_league_exclusions row matches on
    (account_id, platform, league_id, COALESCE(season, 0)).
    """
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
    rows = _fetch_all(
        cur,
        "SELECT ul.account_id, LOWER(ul.platform) AS platform, "
        "ul.league_id, ul.team_id, " + visit_col + " "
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
        }
        for row in rows
    ]


def fetch_latest_weekly(cur, season: int, title_column: str | None = None) -> dict[str, list[dict]]:
    title_expr = f", po.{title_column} AS title_probability" if title_column else ""
    rows = _fetch_all(
        cur,
        "SELECT po.league_id, po.roster_id, po.current_wins, "
        "po.current_ties, po.playoff_probability, po.avg_final_wins" + title_expr + " "
        "FROM playoff_odds po "
        "JOIN (SELECT league_id, MAX(week) AS week FROM playoff_odds "
        "WHERE season = %s GROUP BY league_id) latest "
        "ON latest.league_id = po.league_id AND latest.week = po.week "
        "WHERE po.season = %s",
        (season, season),
    )
    return _group_by_league(rows)


def fetch_latest_daily(cur, season: int, title_column: str | None) -> dict[str, list[dict]]:
    title_expr = f"d.{title_column} AS title_probability" if title_column else "NULL AS title_probability"
    rows = _fetch_all(
        cur,
        "SELECT d.league_id, d.roster_id, d.playoff_probability, "
        "d.avg_final_wins, " + title_expr + " "
        "FROM playoff_odds_daily d "
        "JOIN (SELECT league_id, MAX(snap_date) AS snap_date "
        "FROM playoff_odds_daily WHERE season = %s GROUP BY league_id) latest "
        "ON latest.league_id = d.league_id AND latest.snap_date = d.snap_date "
        "WHERE d.season = %s",
        (season, season),
    )
    return _group_by_league(rows)


def _group_by_league(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("league_id")), []).append(row)
    return grouped


def collect_stats(conn, season: int) -> dict:
    """Run every SELECT against an already-open connection."""
    with conn.cursor() as cur:
        columns = probe_columns(cur)
        if "user_leagues" not in columns:
            raise RuntimeError("user_leagues table not found; nothing to measure.")

        title_source = find_title_column(columns)
        daily_title_column = (
            title_source[1]
            if title_source and title_source[0] == "playoff_odds_daily"
            else None
        )
        weekly_title_column = (
            title_source[1]
            if title_source and title_source[0] == "playoff_odds"
            else None
        )

        user_teams = fetch_user_teams(
            cur,
            season,
            has_visits="account_league_visits" in columns,
            has_exclusions="user_league_exclusions" in columns,
        )
        weekly = (
            fetch_latest_weekly(cur, season, weekly_title_column)
            if "playoff_odds" in columns
            else {}
        )
        daily = fetch_latest_daily(cur, season, daily_title_column) if "playoff_odds_daily" in columns else {}

    result = compute_stats(user_teams, weekly, daily, title_source)
    result["season"] = season
    result["snapshot_tables_present"] = sorted(
        table for table in ("playoff_odds", "playoff_odds_daily") if table in columns
    )
    return result


def summary_line(result: dict) -> str:
    overall = result["overall"]
    title_bit = (
        f"avg Title {overall['avg_title_pct']}%"
        if result["title_status"] == "persisted"
        else "Title % not persisted (see title_status)"
    )
    return (
        f"SITEWIDE_PLAYOFF_STATS season={result['season']}: "
        f"{overall['covered']}/{overall['user_teams']} connected user-teams "
        f"have a playoff snapshot ({overall['coverage_pct']}% coverage, "
        f"{overall['unjoinable']} unjoinable); among covered, "
        f"{overall['pct_playoff_ge_50']}% have playoff odds >= 50%, "
        f"{overall['pct_top6_approx']}% sit in a top-6 approx spot, "
        f"avg playoff {overall['avg_playoff_pct']}%; {title_bit}."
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
