"""
Per-player per-week usage metrics (snap share, target share, touches).

Season-level snapshots in player_advanced_metrics tell you what a player IS;
weekly rows tell you where he's HEADING. A player averaging 50% snaps could be
declining from 70% or climbing toward 70% — opposite fantasy conclusions that
the season average hides.

Data source: the same cached Sleeper weekly stat files the game logs use
(cache/sleeper_stats/sleeper_stats_s{season}_w{week}.json via fetch_week_stats).
Team target totals are approximated by grouping player targets by the team in
the players index.

Consumers: waivers usage risers, metrics leaderboard trend column, player modal
weekly sparklines, start/sit usage factor, breakout role trajectory.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import json
import os
import statistics
import threading
import time

from dashboard_services.db import get_conn
from data_building.trend_windows import trend_window as _shared_trend_window
from data_building.external_data.sleeper_bulk_stats import fetch_week_stats
from data_building.external_data.player_current_team import normalize_nfl_team
from data_building.external_data.player_team_history import team_for_week, canon_team
from utils.utils import load_players_index, path_week_schedule, team_abbr_keys

_OPP_MAP_CACHE: Dict[tuple, Dict[str, str]] = {}


def week_opponent_map(season: int, week: int) -> Dict[str, str]:
    """{team_abbr: opponent_abbr} for a season/week from the cached nflverse
    schedule files (see external_data/nflverse_schedules.py). Both directions are
    mapped (home↔away). Empty when the schedule file is missing/unreadable."""
    key = (int(season), int(week))
    cached = _OPP_MAP_CACHE.get(key)
    if cached is not None:
        return cached
    out: Dict[str, str] = {}
    try:
        path = path_week_schedule(int(season), int(week))
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                games = json.load(f)
            for g in games or []:
                home, away = g.get("home"), g.get("away")
                if home and away:
                    # Values in site form (LAR, not the nflverse LA some
                    # schedule files carry), and every alias key registered,
                    # so a lookup in either convention hits - team_for_week()
                    # resolves Rams as LA, the players index as LAR.
                    home_site = normalize_nfl_team(home) or str(home)
                    away_site = normalize_nfl_team(away) or str(away)
                    for key in team_abbr_keys(home_site):
                        out[key] = away_site
                    for key in team_abbr_keys(away_site):
                        out[key] = home_site
    except Exception:
        pass
    _OPP_MAP_CACHE[key] = out
    return out

_POSITIONS = {"QB", "RB", "WR", "TE"}
_TABLE_READY = False


def init_weekly_metrics_db() -> None:
    global _TABLE_READY
    if _TABLE_READY:
        return
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS player_weekly_metrics (
                player_id    TEXT    NOT NULL,
                season       INTEGER NOT NULL,
                week         INTEGER NOT NULL,
                position     TEXT,
                snap_pct     NUMERIC,
                snaps        INTEGER,
                team_snaps   INTEGER,
                targets      INTEGER,
                receptions   INTEGER,
                rec_yards    NUMERIC,
                rec_tds      INTEGER,
                carries      INTEGER,
                rush_yards   NUMERIC,
                rush_tds     INTEGER,
                touches      INTEGER,
                rz_targets   INTEGER,
                rz_carries   INTEGER,
                target_share NUMERIC,
                carry_share  NUMERIC,
                ppr_pts      NUMERIC,
                pass_att     INTEGER,
                pass_tds     INTEGER,
                rec_air_yards   NUMERIC,
                air_yards_share NUMERIC,
                rec_first_downs  INTEGER,
                rush_first_downs INTEGER,
                PRIMARY KEY (player_id, season, week)
            )
            """
        )
        # Migration for databases created before pass_att existed (needed by the
        # weekly breakout engine's QB passing-opportunity signal). Safe no-op when
        # the column is already present.
        conn.execute(
            "ALTER TABLE player_weekly_metrics ADD COLUMN IF NOT EXISTS pass_att INTEGER"
        )
        for column in ("rec_tds", "rush_tds", "pass_tds", "rz_targets", "rz_carries"):
            conn.execute(
                f"ALTER TABLE player_weekly_metrics ADD COLUMN IF NOT EXISTS {column} INTEGER"
            )
        conn.execute(
            "ALTER TABLE player_weekly_metrics ADD COLUMN IF NOT EXISTS carry_share NUMERIC"
        )
        # Migration for the air-yards / first-down columns (weekly breakout
        # v8 profile-match and production-quality legs). Sleeper weekly stats
        # carry rec_air_yd / rec_fd / rush_fd on every player row; before this
        # migration the builder dropped them, so the adjusted air-yards share
        # behind the library's 22/25 test was not computable from this table
        # at all. Existing rows stay NULL (unknown) until their week rebuilds;
        # the weeks-is-None selection treats NULL rec_air_yards as a rebuild
        # trigger so stored weeks backfill on the next build.
        for column, ddl in (
            ("rec_air_yards", "NUMERIC"),
            ("air_yards_share", "NUMERIC"),
            ("rec_first_downs", "INTEGER"),
            ("rush_first_downs", "INTEGER"),
        ):
            conn.execute(
                f"ALTER TABLE player_weekly_metrics ADD COLUMN IF NOT EXISTS {column} {ddl}"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_pwm_season_week "
            "ON player_weekly_metrics (season, week)"
        )
    _TABLE_READY = True


def _f(v: Any) -> float:
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def build_weekly_metrics(season: int, weeks: Optional[List[int]] = None,
                         force_weeks: Optional[List[int]] = None) -> int:
    """Compute and upsert weekly usage rows for the given weeks.

    When `weeks` is None, builds weeks 1-18, skipping weeks already in the DB
    except the two most recent stored weeks (which are rebuilt to pick up
    stat corrections), plus any weeks with missing red-zone columns).

    `force_weeks` names weeks whose Sleeper box-score cache must be refetched even
    when it is already populated. The in-progress week's cache otherwise freezes
    on its first (pre-game / partial) fetch, so the weekly-filter usage rows would
    never reflect a game that finished later the same week. The live refresh
    passes the current week here so a just-final slate lands in the week view now.

    A stored week whose row count is drastically below the season's typical
    week is the same freeze one step removed: its cache was populated
    mid-slate (often only the first game) and, once the week rolled over,
    nothing forced a refetch, so rebuilds re-upserted the partial slice
    forever. The weeks-is-None selection detects such weeks and force-refetches
    them too, so any frozen week self-heals on the next build.
    """
    init_weekly_metrics_db()
    idx = load_players_index() or {}
    force_set = {int(w) for w in (force_weeks or [])}

    if weeks is None:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT week, COUNT(*) AS n_rows, "
                "BOOL_OR(rz_targets IS NULL OR rz_carries IS NULL "
                "OR carry_share IS NULL OR rec_air_yards IS NULL) AS needs_rz "
                "FROM player_weekly_metrics WHERE season = %s GROUP BY week",
                (int(season),),
            ).fetchall()
        have = sorted(int(r["week"]) for r in rows)
        refresh = set(have[-2:])  # rebuild the latest two stored weeks
        refresh.update(int(r["week"]) for r in rows if r["needs_rz"])
        # Frozen-partial detection: a real week (even a heavy bye week, 24+
        # teams) never comes close to half the typical week's row count, but
        # a one-game slice is an order of magnitude smaller. Needs a few
        # stored weeks before "typical" means anything.
        # Rows from the real query always carry n_rows; tolerate a row
        # source that omits it (the count is an anomaly heuristic, never a
        # reason to crash the whole weekly build).
        counts = {}
        for r in rows:
            n = r.get("n_rows") if hasattr(r, "get") else None
            if n is not None:
                counts[int(r["week"])] = int(n)
        if len(counts) >= 3:
            typical = statistics.median(counts.values())
            frozen = {w for w, n in counts.items() if n < 0.5 * typical}
            if frozen:
                print(f"[weekly_metrics] s{season}: force-refetching "
                      f"anomalously small stored weeks {sorted(frozen)} "
                      f"(typical week has {typical:.0f} rows)")
                refresh.update(frozen)
                force_set.update(frozen)
        weeks = [w for w in range(1, 19) if w not in have or w in refresh]

    total = 0
    for week in weeks:
        try:
            # Only pass force when actually forcing, so callers/tests that stub
            # fetch_week_stats with the original 2-arg signature keep working.
            if int(week) in force_set:
                stats = fetch_week_stats(int(season), int(week), force=True) or {}
            else:
                stats = fetch_week_stats(int(season), int(week)) or {}
        except Exception as exc:
            print(f"[weekly_metrics] fetch failed s{season} w{week}: {exc}")
            continue
        if not stats:
            continue

        # Approximate team weekly target totals per team. Use the team the player
        # was on THAT week (team_for_week), not his current team - otherwise a
        # traded player's targets are pooled under his new team, which both
        # mis-computes target share and, when his current team is transiently
        # blank in the index, writes a NULL share that drops him from the
        # target-share leaderboard entirely (raw-stat metrics still show him).
        # Falls back to the current index team when no historical team is known.
        team_targets: Dict[str, float] = {}
        team_carries: Dict[str, float] = {}
        team_air_yards: Dict[str, float] = {}
        player_rows: List[tuple] = []
        for pid, st in stats.items():
            if not isinstance(st, dict):
                continue
            meta = idx.get(str(pid)) or {}
            pos = (meta.get("pos") or "").upper()
            if pos not in _POSITIONS:
                continue
            tgt = _f(st.get("rec_tgt"))
            car = _f(st.get("rush_att"))
            team = team_for_week(str(pid), int(season), int(week)) \
                or canon_team(meta.get("team"))
            if team and tgt:
                team_targets[team] = team_targets.get(team, 0.0) + tgt
            if team and car:
                team_carries[team] = team_carries.get(team, 0.0) + car
            if team:
                # Air yards are signed (a screen behind the line is negative)
                # and every targeted player carries the field, so accumulate
                # unconditionally - zeros do not move the team total.
                team_air_yards[team] = team_air_yards.get(team, 0.0) \
                    + _f(st.get("rec_air_yd"))
            player_rows.append((str(pid), pos, team, st))

        count = 0
        with get_conn() as conn:
            for pid, pos, team, st in player_rows:
                snaps = _f(st.get("off_snp"))
                team_snaps = _f(st.get("tm_off_snp"))
                targets = _f(st.get("rec_tgt"))
                carries = _f(st.get("rush_att"))
                pass_att = _f(st.get("pass_att"))
                if snaps <= 0 and targets <= 0 and carries <= 0 and pass_att <= 0:
                    continue  # inactive / no usage
                receptions = _f(st.get("rec"))
                touches = carries + receptions
                snap_pct = round(snaps / team_snaps * 100, 1) if team_snaps > 0 else None
                tgt_share = (
                    round(targets / team_targets[team] * 100, 1)
                    if team and team_targets.get(team) else None
                )
                carry_share = (
                    round(carries / team_carries[team] * 100, 1)
                    if team and team_carries.get(team) else None
                )
                rec_air_yards = _f(st.get("rec_air_yd"))
                air_share = (
                    round(rec_air_yards / team_air_yards[team] * 100, 1)
                    if team and team_air_yards.get(team) else None
                )
                conn.execute(
                    """
                    INSERT INTO player_weekly_metrics
                        (player_id, season, week, position, snap_pct, snaps, team_snaps,
                         targets, receptions, rec_yards, rec_tds,
                         carries, rush_yards, rush_tds, touches, rz_targets, rz_carries,
                         target_share, carry_share, ppr_pts, pass_att, pass_tds,
                         rec_air_yards, air_yards_share, rec_first_downs, rush_first_downs)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (player_id, season, week) DO UPDATE SET
                        position = EXCLUDED.position,
                        snap_pct = EXCLUDED.snap_pct,
                        snaps = EXCLUDED.snaps,
                        team_snaps = EXCLUDED.team_snaps,
                        targets = EXCLUDED.targets,
                        receptions = EXCLUDED.receptions,
                        rec_yards = EXCLUDED.rec_yards,
                        rec_tds = EXCLUDED.rec_tds,
                        carries = EXCLUDED.carries,
                        rush_yards = EXCLUDED.rush_yards,
                        rush_tds = EXCLUDED.rush_tds,
                        touches = EXCLUDED.touches,
                        rz_targets = EXCLUDED.rz_targets,
                        rz_carries = EXCLUDED.rz_carries,
                        target_share = EXCLUDED.target_share,
                        carry_share = EXCLUDED.carry_share,
                        ppr_pts = EXCLUDED.ppr_pts,
                        pass_att = EXCLUDED.pass_att,
                        pass_tds = EXCLUDED.pass_tds,
                        rec_air_yards = EXCLUDED.rec_air_yards,
                        air_yards_share = EXCLUDED.air_yards_share,
                        rec_first_downs = EXCLUDED.rec_first_downs,
                        rush_first_downs = EXCLUDED.rush_first_downs
                    """,
                    (
                        pid, int(season), int(week), pos, snap_pct, int(snaps),
                        int(team_snaps), int(targets), int(receptions),
                        _f(st.get("rec_yd")), int(_f(st.get("rec_td"))),
                        int(carries), _f(st.get("rush_yd")), int(_f(st.get("rush_td"))),
                        int(touches), int(_f(st.get("rec_rz_tgt"))),
                        int(_f(st.get("rush_rz_att"))), tgt_share, carry_share,
                        _f(st.get("pts_ppr")), int(pass_att), int(_f(st.get("pass_td"))),
                        rec_air_yards, air_share,
                        int(_f(st.get("rec_fd"))), int(_f(st.get("rush_fd"))),
                    ),
                )
                count += 1
        if count:
            print(f"[weekly_metrics] s{season} w{week}: {count} players")
        total += count
    return total


def latest_weekly_metrics_week(season: int) -> Optional[int]:
    """The latest week present in player_weekly_metrics for a season.

    This is the data window's real edge (the last completed week the
    daily build has stored), as opposed to any one player's last
    played week: a player whose team was on bye in the latest week
    has no row for it, but the store is still current through it.
    None when the season has no stored rows.
    """
    init_weekly_metrics_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT MAX(week) AS max_week FROM player_weekly_metrics "
            "WHERE season = %s",
            (int(season),),
        ).fetchone()
    try:
        value = row["max_week"] if row else None
    except (TypeError, KeyError, IndexError):
        value = None
    return int(value) if value is not None else None


def played_weeks_share_map(
        by_player: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """THE room-share computation: aggregate shares over played weeks.

    One definition for every surface that prints a target / carry /
    opportunity share (the player modal Team tab depth chart and the
    player-roles engine both consume this, so the two can never drift
    apart again):

        share = the player's summed stat over the weeks HE PLAYED
                / his team's summed stat over those SAME weeks

    That is the standard targets/team-targets definition, restricted
    to the player's played weeks so missed games dilute neither the
    numerator nor the denominator. It is deliberately NOT the mean of
    the weekly share column: equal-weighting weeks inflates the share
    whenever a player's high-share weeks were low-volume team weeks
    (CeeDee Lamb 2026: mean of weekly shares 34.0% vs the aggregate
    31.5% the Team tab printed from season counts). And it is NOT the
    all-weeks season total either: the Team tab's old denominator ran
    over every team week, so a player who missed a month was diluted
    by team targets he was never on the field for.

    ``by_player`` maps player_id -> weekly rows (the
    player_weekly_metrics shape). Each week's team denominator is
    reconstructed from the player's own stored weekly share
    (team total = his stat / his share), the same denominators
    build_weekly_metrics divided by when it stored the share columns,
    so the helper needs nothing but the player's own series and works
    identically on any subset of players. A week where the player
    recorded zero of a stat stores a 0 share and carries no
    reconstructable denominator, so that week drops out of that
    share's denominator (its numerator is 0 anyway); snap share needs
    no reconstruction because the rows store snaps and team_snaps
    outright.

    Returns {pid: {"games", "targets", "carries", "target_share",
    "carry_share", "opp_share", "snap_share", "team_targets",
    "team_carries", "team_opportunities"}} with shares as percents at
    1 decimal (None when the denominator is empty) and the team_*
    fields as the played-weeks denominators behind the shares, so a
    surface can print "X of Y" counts that describe the same basis as
    the percentage next to them.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for pid, rows in (by_player or {}).items():
        tgt = car = snaps = team_snaps = 0.0
        team_tgt = team_car = 0.0
        opp_num = opp_den = 0.0
        games = 0
        for row in rows or []:
            try:
                week = int(row.get("week") or 0)
            except (TypeError, ValueError):
                continue
            if week <= 0:
                continue
            games += 1
            w_tgt = _f(row.get("targets"))
            w_car = _f(row.get("carries"))
            tgt += w_tgt
            car += w_car
            snaps += _f(row.get("snaps"))
            team_snaps += _f(row.get("team_snaps"))
            ts = row.get("target_share")
            cs = row.get("carry_share")
            w_tt = (w_tgt / (_f(ts) / 100.0)
                    if ts is not None and _f(ts) > 0 else None)
            w_tc = (w_car / (_f(cs) / 100.0)
                    if cs is not None and _f(cs) > 0 else None)
            if w_tt is not None:
                team_tgt += w_tt
            if w_tc is not None:
                team_car += w_tc
            if w_tt is not None or w_tc is not None:
                opp_num += w_tgt + w_car
                opp_den += (w_tt or 0.0) + (w_tc or 0.0)

        def _pct(num: float, den: float):
            return round(num / den * 100.0, 1) if den > 0 else None

        out[str(pid)] = {
            "games": games,
            "targets": tgt,
            "carries": car,
            "target_share": _pct(tgt, team_tgt),
            "carry_share": _pct(car, team_car),
            "opp_share": _pct(opp_num, opp_den),
            "snap_share": _pct(snaps, team_snaps),
            "team_targets": team_tgt,
            "team_carries": team_car,
            "team_opportunities": team_tgt + team_car,
        }
    return out


def get_player_weekly_series(player_id: str, season: int) -> List[Dict[str, Any]]:
    """Weekly usage rows for one player, oldest week first."""
    init_weekly_metrics_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT week, snap_pct, snaps, team_snaps, targets, receptions, carries,
                   touches, target_share, carry_share, ppr_pts, rec_yards, rush_yards, pass_att,
                   rec_tds, rush_tds, pass_tds, rz_targets, rz_carries,
                   rec_air_yards, air_yards_share, rec_first_downs, rush_first_downs
            FROM player_weekly_metrics
            WHERE player_id = %s AND season = %s
            ORDER BY week
            """,
            (str(player_id), int(season)),
        ).fetchall()
    return [dict(r) for r in rows]


def get_weekly_series_by_player(season: int, through_week: int, player_ids=None) -> Dict[str, List[Dict[str, Any]]]:
    """Load the raw scoring universe in one query, including unmatched IDs.

    Iterating the player index first made identity misses invisible and issued a
    query per player.  This raw-first shape is both faster and makes the first
    two pipeline stages auditable.

    ``player_ids`` optionally scopes the load to those players only (same
    rows, same order for the players kept); the default None keeps the
    full-universe load grading and reconstruction rely on.
    """
    init_weekly_metrics_db()
    scope_clause = ""
    params: list = [int(season), int(through_week)]
    if player_ids is not None:
        ids = [str(pid) for pid in player_ids]
        if not ids:
            return {}
        scope_clause = " AND player_id = ANY(%s)"
        params.append(ids)
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT player_id, week, position, snap_pct, snaps, team_snaps,
                   targets, receptions, carries, touches, target_share, ppr_pts,
                   rec_yards, rush_yards, pass_att, rec_tds, rush_tds, pass_tds,
                   rz_targets, rz_carries,
                   rec_air_yards, air_yards_share, rec_first_downs, rush_first_downs
            FROM player_weekly_metrics
            WHERE season=%s AND week <= %s""" + scope_clause + """
            ORDER BY player_id, week
            """,
            tuple(params),
        ).fetchall()
    out: Dict[str, List[Dict[str, Any]]] = {}
    for raw in rows:
        row = dict(raw)
        player_id = str(row.pop("player_id"))
        out.setdefault(player_id, []).append(row)
    return out


def _trend_window(vals, recent_n=3):
    """(recent_avg, baseline_avg) for a trend comparison, or (None, None).

    The canonical window rule lives in data_building.trend_windows and is
    shared with advanced_metrics._recent_vs_season_ratio: with more than
    `recent_n` values the recent window is the last `recent_n` weeks and
    the baseline is the season average; early season (2..recent_n values)
    the latest week is compared against the average of the weeks before
    it, so a young sample yields a real signal instead of a forced 0.0.
    Fewer than 2 values: no signal.
    """
    return _shared_trend_window(vals, recent_n)


def _recent_vs_season_delta(vals: List[float], recent_n: int = 3) -> Optional[float]:
    """Recent-window average minus baseline average, in the stat's own units.

    See _trend_window for the window rule. None when there are fewer than
    2 values (no comparison exists yet).
    """
    recent_avg, baseline_avg = _trend_window(vals, recent_n)
    if recent_avg is None or baseline_avg is None:
        return None
    return round(recent_avg - baseline_avg, 1)


def _compute_usage_trends(season: int) -> Dict[str, Dict[str, Any]]:
    """Per-player usage trend map for the season.

    For each player with 2+ active weeks, returns the last-6-week series for
    the position's key usage stat (QB: snap %, RB: touches, WR/TE: targets),
    plus the delta of the last-3-week average vs the season average, expressed
    in the stat's own units. Positive delta = usage is rising.
    """
    init_weekly_metrics_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT player_id, week, position, snap_pct, targets, touches, target_share
            FROM player_weekly_metrics
            WHERE season = %s
            ORDER BY player_id, week
            """,
            (int(season),),
        ).fetchall()

    by_pid: Dict[str, List[dict]] = {}
    for r in rows:
        by_pid.setdefault(str(r["player_id"]), []).append(dict(r))

    out: Dict[str, Dict[str, Any]] = {}
    for pid, weeks in by_pid.items():
        if len(weeks) < 2:
            continue
        pos = (weeks[-1].get("position") or "").upper()
        stat = "snap_pct" if pos == "QB" else ("touches" if pos == "RB" else "targets")
        vals = [float(w.get(stat) or 0) for w in weeks]
        snap_vals = [float(w.get("snap_pct") or 0) for w in weeks if w.get("snap_pct") is not None]

        season_avg = sum(vals) / len(vals)
        # Early season (<=3 weeks) the recent window is the latest week and
        # the baseline is the prior weeks' average (see _trend_window); with
        # 4+ weeks it is last-3 vs the season average. recent_avg/baseline_avg
        # are only set when a real comparison exists; the raw series is
        # always returned (the sparkline is genuinely useful).
        recent_raw, baseline_raw = _trend_window(vals)
        delta = (round(recent_raw - baseline_raw, 1)
                 if recent_raw is not None and baseline_raw is not None else None)
        recent_avg = round(recent_raw, 1) if delta is not None else None
        baseline_avg = round(baseline_raw, 1) if delta is not None else None
        snap_delta = None
        if len(snap_vals) >= 2:
            s_recent, s_base = _trend_window(snap_vals)
            if s_recent is not None and s_base is not None:
                snap_delta = round(s_recent - s_base, 1)

        out[pid] = {
            "position": pos,
            "stat": stat,
            "series": [round(v, 1) for v in vals[-6:]],
            "series_weeks": [int(w["week"]) for w in weeks[-6:]],
            "season_avg": round(season_avg, 1),
            "recent_avg": recent_avg,
            "baseline_avg": baseline_avg,
            "delta": delta,
            "snap_delta": snap_delta,
            "weeks_played": len(weeks),
        }
    return out


# The waiver page and the /api/weekly-trends endpoint call get_usage_trends()
# on every request; the underlying query is a full table scan of
# player_weekly_metrics (the 28s cold waiver load). Usage data only changes
# when the daily cron rebuilds the table, so:
#   * the daily cron precomputes the map into the shared Redis store
#     (dashboard_services.usage_trends_store) via precompute_usage_trends();
#   * a cold worker reads that store before ever scanning the table;
#   * the per-worker TTL cache keeps repeat requests in-process;
#   * a per-season singleflight lock means one thread rebuilds on expiry
#     while concurrent callers are served the stale map (or, with no map
#     yet, wait for the leader) instead of stampeding the scan together.
# Any store failure degrades to the compute path. Keyed by season; clear
# via clear_usage_trends_cache().
_USAGE_TRENDS_TTL = 600.0
_USAGE_TRENDS_CACHE: Dict[int, tuple] = {}
_USAGE_TRENDS_LOCK = threading.Lock()
_USAGE_TRENDS_KEY_LOCKS: Dict[int, threading.Lock] = {}


def _usage_trends_key_lock(key: int) -> threading.Lock:
    with _USAGE_TRENDS_LOCK:
        lock = _USAGE_TRENDS_KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _USAGE_TRENDS_KEY_LOCKS[key] = lock
        return lock


def _usage_trends_cache_put(key: int, result: Dict[str, Dict[str, Any]]) -> None:
    with _USAGE_TRENDS_LOCK:
        _USAGE_TRENDS_CACHE[key] = (time.monotonic(), result)
        if len(_USAGE_TRENDS_CACHE) > 8:
            oldest = min(_USAGE_TRENDS_CACHE, key=lambda k: _USAGE_TRENDS_CACHE[k][0])
            del _USAGE_TRENDS_CACHE[oldest]


def _load_usage_trends_from_store(key: int):
    """Shared-store read for the cold path; None on any miss/failure."""
    try:
        from dashboard_services import usage_trends_store

        loaded = usage_trends_store.load(key)
    except Exception:
        return None
    if not loaded:
        return None
    _saved_at, data = loaded
    return data if isinstance(data, dict) else None


def _save_usage_trends_to_store(key: int, result) -> None:
    try:
        from dashboard_services import usage_trends_store

        usage_trends_store.save(key, result)
    except Exception:
        pass


def precompute_usage_trends(season: int) -> Dict[str, Dict[str, Any]]:
    """Compute the season map once and publish it to the shared store.

    Called by the daily cron right after build_weekly_metrics rebuilds
    player_weekly_metrics, so every worker's next cold read is a Redis
    hit instead of a full-season scan. Also refreshes this process's
    in-process cache. Returns the computed map.
    """
    key = int(season)
    result = _compute_usage_trends(key)
    _save_usage_trends_to_store(key, result)
    _usage_trends_cache_put(key, result)
    return result


def get_usage_trends(season: int) -> Dict[str, Dict[str, Any]]:
    """Cached wrapper around _compute_usage_trends.

    Fresh in-process hit returns immediately. On a miss/expiry the
    per-season singleflight lock elects one leader: the leader rebuilds
    (shared-store read first on a truly cold cache, table scan as the
    fallback) while concurrent callers with a stale map are served that
    stale map at once, and callers with no map wait for the leader.
    """
    key = int(season)
    now = time.monotonic()
    with _USAGE_TRENDS_LOCK:
        entry = _USAGE_TRENDS_CACHE.get(key)
        if entry is not None and now - entry[0] < _USAGE_TRENDS_TTL:
            return entry[1]
        stale = entry[1] if entry is not None else None
    key_lock = _usage_trends_key_lock(key)
    if stale is not None and not key_lock.acquire(blocking=False):
        # Another thread is already rebuilding; serve stale, never stampede.
        return stale
    if stale is None:
        key_lock.acquire()
    try:
        # Double-check under the singleflight lock: the previous leader
        # may have just refreshed the entry.
        with _USAGE_TRENDS_LOCK:
            entry = _USAGE_TRENDS_CACHE.get(key)
            if entry is not None and time.monotonic() - entry[0] < _USAGE_TRENDS_TTL:
                return entry[1]
            had_stale = entry is not None
        if had_stale:
            result = _compute_usage_trends(key)
            _save_usage_trends_to_store(key, result)
        else:
            result = _load_usage_trends_from_store(key)
            if result is None:
                result = _compute_usage_trends(key)
                _save_usage_trends_to_store(key, result)
        _usage_trends_cache_put(key, result)
        return result
    finally:
        key_lock.release()


def clear_usage_trends_cache() -> None:
    """Drop all cached usage-trend maps (tests / manual invalidation)."""
    with _USAGE_TRENDS_LOCK:
        _USAGE_TRENDS_CACHE.clear()


def get_recent_momentum(player_id: str, season: int) -> Optional[float]:
    """Snap-share momentum for one player, in percentage points: the recent
    window average minus the baseline average (see _trend_window for the
    early-season window rule). None with fewer than 2 weeks of data."""
    series = get_player_weekly_series(player_id, season)
    snaps = [float(w["snap_pct"]) for w in series if w.get("snap_pct") is not None]
    recent_avg, baseline_avg = _trend_window(snaps)
    if recent_avg is None or baseline_avg is None:
        return None
    return round(recent_avg - baseline_avg, 1)
