"""Claims freeze: durable snapshots of as-shown recommendations.

Phase 0/1 of the claims audit (2026-12-28) found that several of the
site's headline claims were never persisted, so a season of them could
not be graded after the fact: ROS boards had no snapshot table at all,
pregame Win % lived only in an in-memory dict, Front Office / Next
Steps / Bye Watch recommendations were rendered and discarded.

This module is the freeze layer for those surfaces. It follows the
start_sit_tracking / playoff_odds_history pattern exactly:

* tables self-create (CREATE TABLE IF NOT EXISTS) on first use,
* every write is best-effort: a failure logs at debug and returns
  False, and must never break or slow the surface that produced the
  claim,
* payloads are stored verbatim (JSONB) so a future grader sees exactly
  what was shown, keyed by the identifiers in scope at generation time.

No formula in any producer changes because of this module; it only
records. Backfill is deliberately out of scope: history starts when
this ships.
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

_TABLES_READY = False


def _get_conn():
    from dashboard_services.db import get_conn

    return get_conn()


def _ensure_tables() -> bool:
    global _TABLES_READY
    if _TABLES_READY:
        return True
    try:
        with _get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ros_board_snapshots (
                    season       INT  NOT NULL,
                    start_week   INT  NOT NULL,
                    board        TEXT NOT NULL,
                    player_id    TEXT NOT NULL,
                    player_name  TEXT,
                    team         TEXT,
                    position     TEXT,
                    overall_rank INT,
                    pos_rank     INT,
                    ros_ppg      DOUBLE PRECISION,
                    fields       JSONB NOT NULL DEFAULT '{}'::jsonb,
                    captured_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (season, start_week, board, player_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pregame_win_prob_snapshots (
                    platform      TEXT NOT NULL,
                    league_id     TEXT NOT NULL,
                    season        INT  NOT NULL,
                    week          INT  NOT NULL,
                    left_roster_id  TEXT NOT NULL,
                    right_roster_id TEXT NOT NULL,
                    matchup_id    TEXT,
                    left_win_prob DOUBLE PRECISION NOT NULL,
                    captured_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (platform, league_id, season, week,
                                 left_roster_id, right_roster_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS front_office_snapshots (
                    platform    TEXT NOT NULL,
                    league_id   TEXT NOT NULL,
                    season      INT  NOT NULL,
                    week        INT  NOT NULL,
                    roster_id   TEXT NOT NULL,
                    surface     TEXT NOT NULL,
                    captured_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    payload     JSONB NOT NULL DEFAULT '{}'::jsonb,
                    PRIMARY KEY (platform, league_id, season, week,
                                 roster_id, surface)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS playoff_outcomes (
                    platform    TEXT NOT NULL,
                    league_id   TEXT NOT NULL,
                    season      INT  NOT NULL,
                    roster_id   TEXT NOT NULL,
                    team_name   TEXT,
                    made_playoffs BOOLEAN NOT NULL,
                    got_bye       BOOLEAN NOT NULL,
                    first_seed    BOOLEAN NOT NULL,
                    source      TEXT NOT NULL DEFAULT 'sim_complete',
                    captured_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (platform, league_id, season, roster_id)
                )
                """
            )
            conn.commit()
        _TABLES_READY = True
        return True
    except Exception:
        logger.debug("claims_history: table init failed", exc_info=True)
        return False


def _dumps(obj) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# ROS boards
# ---------------------------------------------------------------------------

_ROS_PREFIXES = ("ros", "ros_stretch", "ros_playoff")


def build_ros_snapshot_rows(payload: dict, season: int) -> List[dict]:
    """Pure transform: the as-shown ROS boards from a load_ros_map
    payload. Positional boards for every window prefix (ordered by the
    builder's own pos_rank), plus the default overall Top 50 (1QB,
    12-team) for the full window, derived with the same VOR slot-fill
    the public page uses. No ranking math is changed or re-derived
    beyond what build_ros_rankings_body already does."""
    players = (payload or {}).get("players") or {}
    window = (payload or {}).get("window") or {}
    try:
        start_week = int(window.get("start_week") or 0)
    except (TypeError, ValueError):
        start_week = 0
    if not players or not start_week:
        return []
    from utils.ros_rankings import ros_identity_index

    identity = ros_identity_index()
    rows: List[dict] = []

    def _meta(pid):
        meta = identity.get(str(pid)) or {}
        pos = str(meta.get("pos") or meta.get("position") or "").upper()
        return pos, meta.get("name") or "", meta.get("team") or ""

    for prefix in _ROS_PREFIXES:
        by_pos: dict = {}
        for pid, fields in players.items():
            if not isinstance(fields, dict):
                continue
            pos_rank = fields.get(f"{prefix}_pos_rank")
            if pos_rank is None:
                continue
            pos, name, team = _meta(pid)
            if not pos:
                continue
            by_pos.setdefault(pos, []).append((pid, fields, pos_rank, name, team))
        for pos, entries in by_pos.items():
            for pid, fields, pos_rank, name, team in entries:
                rows.append({
                    "season": int(season), "start_week": start_week,
                    "board": f"{prefix}:{pos}", "player_id": str(pid),
                    "player_name": name, "team": team, "position": pos,
                    "overall_rank": None, "pos_rank": int(pos_rank),
                    "ros_ppg": fields.get(f"{prefix}_ppg"),
                    "fields": fields,
                })

    # Overall Top 50, full window only, default shown shape (1QB/12):
    # the same construction build_ros_rankings_body performs.
    try:
        from utils.ros_rankings import order_overall, ros_replacement_map

        overall_rows = []
        for pid, fields in players.items():
            if not isinstance(fields, dict) or fields.get("ros_ppg") is None:
                continue
            pos, name, team = _meta(pid)
            if not pos or pos in ("DEF", "K"):
                continue
            overall_rows.append({
                "id": str(pid), "name": name, "team": team,
                "position": pos, **fields,
            })
        by_pos_ppgs: dict = {}
        for r in overall_rows:
            by_pos_ppgs.setdefault(r["position"], []).append(float(r["ros_ppg"]))
        qb_rows = sorted(
            (r for r in overall_rows if r["position"] == "QB"),
            key=lambda r: -float(r["ros_ppg"]))
        repl = ros_replacement_map(
            by_pos_ppgs, 12, "1qb",
            qb_weekly_series_desc=[r.get("ros_weekly") for r in qb_rows])
        for r in overall_rows:
            base = repl.get(r["position"])
            r["_vor"] = (float(r["ros_ppg"]) - base
                         if base is not None else 0.0)
        ordered = order_overall(overall_rows, league_type="1qb")
        for idx, r in enumerate(ordered[:50], start=1):
            rows.append({
                "season": int(season), "start_week": start_week,
                "board": "ros:overall_top50", "player_id": str(r["id"]),
                "player_name": r.get("name") or "", "team": r.get("team") or "",
                "position": r["position"], "overall_rank": idx,
                "pos_rank": r.get("ros_pos_rank"),
                "ros_ppg": r.get("ros_ppg"),
                "fields": {k: v for k, v in r.items()
                           if not k.startswith("_")},
            })
    except Exception:
        logger.debug("claims_history: ROS overall build failed", exc_info=True)
    return rows


def record_ros_snapshot(payload: dict, season: int) -> bool:
    """Persist one fresh ROS build. First build of a window wins
    (ON CONFLICT DO NOTHING): the frozen board is the first one the
    build produced for that as-of week."""
    try:
        rows = build_ros_snapshot_rows(payload, season)
    except Exception:
        logger.debug("claims_history: ROS rows build failed", exc_info=True)
        return False
    if not rows or not _ensure_tables():
        return False
    try:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO ros_board_snapshots
                        (season, start_week, board, player_id, player_name,
                         team, position, overall_rank, pos_rank, ros_ppg,
                         fields)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (season, start_week, board, player_id)
                    DO NOTHING
                    """,
                    [(
                        r["season"], r["start_week"], r["board"],
                        r["player_id"], r["player_name"], r["team"],
                        r["position"], r["overall_rank"], r["pos_rank"],
                        r["ros_ppg"], _dumps(r["fields"]),
                    ) for r in rows],
                )
            conn.commit()
        return True
    except Exception:
        logger.debug("claims_history: ROS snapshot failed", exc_info=True)
        return False


# ---------------------------------------------------------------------------
# Pregame Win %
# ---------------------------------------------------------------------------


def record_pregame_win_prob(platform, league_id, season, week,
                            left_roster_id, right_roster_id, left_win_prob,
                            matchup_id=None) -> bool:
    """Persist a pregame win %. The caller only invokes this while
    every starter on both sides is still not-started, so upserts track
    the last pre-kickoff price and stop by themselves at kickoff: the
    stored row is frozen at the final pregame number."""
    if left_win_prob is None:
        return False
    if not _ensure_tables():
        return False
    try:
        with _get_conn() as conn:
            conn.execute(
                """
                INSERT INTO pregame_win_prob_snapshots
                    (platform, league_id, season, week, left_roster_id,
                     right_roster_id, matchup_id, left_win_prob, captured_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (platform, league_id, season, week,
                             left_roster_id, right_roster_id)
                DO UPDATE SET left_win_prob = EXCLUDED.left_win_prob,
                              matchup_id = EXCLUDED.matchup_id,
                              captured_at = NOW()
                """,
                (str(platform or ""), str(league_id or ""), int(season),
                 int(week), str(left_roster_id or ""),
                 str(right_roster_id or ""),
                 str(matchup_id) if matchup_id is not None else None,
                 float(left_win_prob)),
            )
            conn.commit()
        return True
    except Exception:
        logger.debug("claims_history: win prob snapshot failed",
                     exc_info=True)
        return False


# ---------------------------------------------------------------------------
# Front Office / Next Steps / Bye Watch recommendations
# ---------------------------------------------------------------------------


def record_recommendations(platform, league_id, season, week, roster_id,
                           surface, payload) -> bool:
    """Persist one generation of a recommendation surface, verbatim.
    Upsert on (platform, league, season, week, roster, surface): a
    surface regenerated in the same week replaces its own row, so
    uncached high-frequency builders (the Next Steps queue) dedupe
    instead of multiplying rows."""
    if not league_id or roster_id is None or not surface:
        return False
    if not _ensure_tables():
        return False
    try:
        with _get_conn() as conn:
            conn.execute(
                """
                INSERT INTO front_office_snapshots
                    (platform, league_id, season, week, roster_id,
                     surface, captured_at, payload)
                VALUES (%s, %s, %s, %s, %s, %s, NOW(), %s::jsonb)
                ON CONFLICT (platform, league_id, season, week,
                             roster_id, surface)
                DO UPDATE SET captured_at = NOW(),
                              payload = EXCLUDED.payload
                """,
                (str(platform or ""), str(league_id), int(season or 0),
                 int(week or 0), str(roster_id), str(surface),
                 _dumps(payload)),
            )
            conn.commit()
        return True
    except Exception:
        logger.debug("claims_history: recommendations snapshot failed",
                     exc_info=True)
        return False


# ---------------------------------------------------------------------------
# Panic Meter boards
# ---------------------------------------------------------------------------

_PANIC_TABLES_READY = False


def _ensure_panic_tables() -> bool:
    global _PANIC_TABLES_READY
    if _PANIC_TABLES_READY:
        return True
    try:
        with _get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS panic_board_snapshots (
                    season         INT  NOT NULL,
                    week           INT  NOT NULL,
                    player_id      TEXT NOT NULL,
                    player_name    TEXT,
                    team           TEXT,
                    position       TEXT,
                    score          INT,
                    band           TEXT,
                    evidence       JSONB NOT NULL DEFAULT '[]'::jsonb,
                    fields         JSONB NOT NULL DEFAULT '{}'::jsonb,
                    excluded_reason TEXT,
                    captured_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (season, week, player_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS panic_board_grades (
                    season         INT  NOT NULL,
                    week           INT  NOT NULL,
                    player_id      TEXT NOT NULL,
                    outcome        TEXT,
                    decline_pct    DOUBLE PRECISION,
                    next3_ppg      DOUBLE PRECISION,
                    next3_games    INT,
                    baseline_ppg   DOUBLE PRECISION,
                    tier_median_decline DOUBLE PRECISION,
                    graded_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (season, week, player_id)
                )
                """
            )
            conn.commit()
        _PANIC_TABLES_READY = True
        return True
    except Exception:
        logger.debug("claims_history: panic table init failed", exc_info=True)
        return False


def record_panic_board(board: dict) -> bool:
    """Persist one generated Panic Meter board. First write wins
    (ON CONFLICT DO NOTHING): the frozen board is the first one
    generated for that week, exactly what the guide served.
    Gate-excluded notable players are stored as rows with a NULL
    score and an excluded_reason, so the audit trail survives."""
    rows = list((board or {}).get("rows") or [])
    excluded = list((board or {}).get("excluded") or [])
    if not rows and not excluded:
        return False
    if not _ensure_panic_tables():
        return False
    season = int(board.get("season") or 0)
    week = int(board.get("week") or 0)
    payload = []
    for r in rows:
        payload.append((
            season, week, str(r.get("player_id")), r.get("name"),
            r.get("team"), r.get("position"), int(r.get("score") or 0),
            r.get("band"), _dumps(r.get("evidence") or []),
            _dumps(r.get("fields") or {}), None,
        ))
    for r in excluded:
        payload.append((
            season, week, str(r.get("player_id")), r.get("name"),
            r.get("team"), r.get("position"), None, None,
            _dumps([]), _dumps({"detail": r.get("detail") or ""}),
            r.get("reason"),
        ))
    try:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO panic_board_snapshots
                        (season, week, player_id, player_name, team,
                         position, score, band, evidence, fields,
                         excluded_reason)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb,
                            %s::jsonb, %s)
                    ON CONFLICT (season, week, player_id) DO NOTHING
                    """,
                    payload,
                )
            conn.commit()
        return True
    except Exception:
        logger.debug("claims_history: panic board snapshot failed",
                     exc_info=True)
        return False


def load_panic_board(season: int, week: int) -> Optional[dict]:
    """The frozen board for a season/week, in compute_panic_board's
    return shape, or None when no board was ever generated."""
    if not _ensure_panic_tables():
        return None
    try:
        with _get_conn() as conn:
            rows = conn.execute(
                """
                SELECT player_id, player_name, team, position, score,
                       band, evidence, fields, excluded_reason
                FROM panic_board_snapshots
                WHERE season = %s AND week = %s
                ORDER BY score DESC NULLS LAST, player_name
                """,
                (int(season), int(week)),
            ).fetchall()
    except Exception:
        logger.debug("claims_history: panic board load failed", exc_info=True)
        return None
    if not rows:
        return None
    board_rows, excluded = [], []
    for r in rows:
        d = dict(r)
        if d.get("excluded_reason"):
            excluded.append({
                "player_id": d["player_id"], "name": d.get("player_name"),
                "team": d.get("team"), "position": d.get("position"),
                "reason": d["excluded_reason"],
                "detail": (d.get("fields") or {}).get("detail", ""),
            })
            continue
        score = int(d.get("score") or 0)
        from dashboard_services.panic_meter import band_for
        _band, css = band_for(score)
        board_rows.append({
            "player_id": d["player_id"], "name": d.get("player_name"),
            "team": d.get("team"), "position": d.get("position"),
            "score": score, "band": d.get("band") or _band,
            "band_class": css, "evidence": d.get("evidence") or [],
            "fields": d.get("fields") or {},
        })
    return {"season": int(season), "week": int(week),
            "rows": board_rows, "excluded": excluded}


def latest_panic_board_week(season: int,
                            max_week: Optional[int] = None) -> Optional[int]:
    """The newest week with a frozen panic board for the season, at or
    below ``max_week`` when given, or None when no board is frozen.

    The guides index needs this, not the metrics store's latest week:
    the store can run a week ahead of the first frozen board (Week 17
    data lands while the Week 16 board is still the current edition),
    and asking only about the store's week made a published board
    vanish from the index the moment the store rolled over.
    """
    if not _ensure_panic_tables():
        return None
    try:
        with _get_conn() as conn:
            if max_week is not None:
                rows = conn.execute(
                    """
                    SELECT MAX(week) AS wk FROM panic_board_snapshots
                    WHERE season = %s AND week <= %s
                    """,
                    (int(season), int(max_week)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT MAX(week) AS wk FROM panic_board_snapshots
                    WHERE season = %s
                    """,
                    (int(season),),
                ).fetchall()
    except Exception:
        logger.debug("claims_history: latest panic board week failed",
                     exc_info=True)
        return None
    if not rows:
        return None
    first = rows[0]
    wk = first.get("wk") if isinstance(first, dict) else first[0]
    return int(wk) if wk is not None else None


def record_panic_grades(season: int, week: int, grades: List[dict]) -> bool:
    """Persist grading rows for one frozen board (upsert: re-grading
    after stat corrections replaces the row)."""
    if not grades or not _ensure_panic_tables():
        return False
    try:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO panic_board_grades
                        (season, week, player_id, outcome, decline_pct,
                         next3_ppg, next3_games, baseline_ppg,
                         tier_median_decline)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (season, week, player_id)
                    DO UPDATE SET outcome = EXCLUDED.outcome,
                        decline_pct = EXCLUDED.decline_pct,
                        next3_ppg = EXCLUDED.next3_ppg,
                        next3_games = EXCLUDED.next3_games,
                        baseline_ppg = EXCLUDED.baseline_ppg,
                        tier_median_decline = EXCLUDED.tier_median_decline,
                        graded_at = NOW()
                    """,
                    [(
                        int(season), int(week), str(g.get("player_id")),
                        g.get("outcome"), g.get("decline_pct"),
                        g.get("next3_ppg"), g.get("next3_games"),
                        g.get("baseline_ppg"), g.get("tier_median_decline"),
                    ) for g in grades],
                )
            conn.commit()
        return True
    except Exception:
        logger.debug("claims_history: panic grades failed", exc_info=True)
        return False

# ---------------------------------------------------------------------------
# Luck index (audit follow-up 2026-12-28)
#
# luck_index shipped years ago with a full schema and no writer: luck and
# lineup efficiency were compute-only on every surface, so no luck claim
# could ever be graded. The live luck model is the all-play read in
# utils/standings.py (expected wins vs actual wins); record_luck_index
# stores exactly those as-computed values, per league-week, from the
# standings render that already computes them. Two stores:
#
# * luck_index itself (its original season-cumulative shape, one row per
#   league/season/roster, refreshed on every compute) gains the live
#   model's columns. The retired model's columns (schedule_luck_score,
#   close-game splits, overall_luck_score) stay NULL: the live model
#   does not produce them and the writer must not fabricate them.
# * luck_index_snapshots keeps the per-week history (one row per
#   league/season/week/roster, payload verbatim) so a luck read can be
#   graded against the week it was made for.
# ---------------------------------------------------------------------------

_LUCK_TABLES_READY = False

_LUCK_INDEX_DDL = """
CREATE TABLE IF NOT EXISTS luck_index (
    league_id TEXT NOT NULL,
    season INTEGER NOT NULL,
    roster_id TEXT NOT NULL,
    team_name TEXT,
    avg_opponent_score NUMERIC(10,2),
    league_avg_opponent_score NUMERIC(10,2),
    schedule_luck_score NUMERIC(6,2),
    close_game_wins INTEGER DEFAULT 0,
    close_game_losses INTEGER DEFAULT 0,
    close_game_luck_score NUMERIC(6,2),
    actual_points NUMERIC(10,2),
    optimal_points NUMERIC(10,2),
    lineup_efficiency NUMERIC(5,4),
    overall_luck_score NUMERIC(5,2),
    luck_tier TEXT,
    weeks_analyzed INTEGER DEFAULT 0,
    calculated_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (league_id, season, roster_id)
)
"""

_LUCK_INDEX_ALTERS = (
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS platform TEXT",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS week INTEGER",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS expected_wins NUMERIC(8,3)",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS actual_wins INTEGER",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS luck_delta NUMERIC(8,3)",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS all_play_pct NUMERIC(6,4)",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS all_play_wins NUMERIC(8,2)",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS all_play_losses NUMERIC(8,2)",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS expected_seed INTEGER",
    "ALTER TABLE luck_index ADD COLUMN IF NOT EXISTS actual_rank INTEGER",
)

_LUCK_SNAPSHOTS_DDL = """
CREATE TABLE IF NOT EXISTS luck_index_snapshots (
    platform     TEXT NOT NULL DEFAULT '',
    league_id    TEXT NOT NULL,
    season       INT  NOT NULL,
    week         INT  NOT NULL,
    roster_id    TEXT NOT NULL,
    payload      JSONB NOT NULL,
    recorded_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (league_id, season, week, roster_id)
)
"""


def _ensure_luck_tables() -> bool:
    global _LUCK_TABLES_READY
    if _LUCK_TABLES_READY:
        return True
    try:
        with _get_conn() as conn:
            conn.execute(_LUCK_INDEX_DDL)
            for stmt in _LUCK_INDEX_ALTERS:
                conn.execute(stmt)
            conn.execute(_LUCK_SNAPSHOTS_DDL)
            conn.commit()
        _LUCK_TABLES_READY = True
        return True
    except Exception:
        logger.debug("claims_history: luck tables unavailable", exc_info=True)
        return False


def _luck_num(value):
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _luck_int(value):
    num = _luck_num(value)
    return int(num) if num is not None else None


def record_luck_index(platform, league_id, season, week, entries) -> bool:
    """Store one league-week of all-play luck reads, as computed.

    ``entries`` is a list of per-team dicts carrying the live model's
    outputs (roster_id, team_name, all_play_wins / losses / pct, games,
    expected_wins, actual_wins, luck_delta, expected_seed, actual_rank,
    luck_tier, and optionally lineup_efficiency / optimal_points /
    actual_points). Values are stored verbatim; nothing is recomputed
    or re-derived here. Best-effort: returns False, never raises.
    """
    try:
        league_id = str(league_id or "")
        season = int(season or 0)
        week = int(week or 0)
        rows = []
        for entry in entries or []:
            if not isinstance(entry, dict):
                continue
            roster_id = str(entry.get("roster_id") or "")
            if not roster_id:
                continue
            rows.append((roster_id, entry))
        if not league_id or not season or not week or not rows:
            return False
        if not _ensure_luck_tables():
            return False
        index_rows = []
        snapshot_rows = []
        for roster_id, entry in rows:
            index_rows.append((
                league_id, season, roster_id,
                str(entry.get("team_name") or "") or None,
                str(platform or "") or None, week,
                _luck_num(entry.get("actual_points")),
                _luck_num(entry.get("optimal_points")),
                _luck_num(entry.get("lineup_efficiency")),
                str(entry.get("luck_tier") or "") or None,
                _luck_int(entry.get("games")) or 0,
                _luck_num(entry.get("expected_wins")),
                _luck_int(entry.get("actual_wins")),
                _luck_num(entry.get("luck_delta")),
                _luck_num(entry.get("all_play_pct")),
                _luck_num(entry.get("all_play_wins")),
                _luck_num(entry.get("all_play_losses")),
                _luck_int(entry.get("expected_seed")),
                _luck_int(entry.get("actual_rank")),
            ))
            snapshot_rows.append((
                str(platform or ""), league_id, season, week, roster_id,
                _dumps(entry),
            ))
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO luck_index
                        (league_id, season, roster_id, team_name, platform,
                         week, actual_points, optimal_points,
                         lineup_efficiency, luck_tier, weeks_analyzed,
                         expected_wins, actual_wins, luck_delta,
                         all_play_pct, all_play_wins, all_play_losses,
                         expected_seed, actual_rank, calculated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (league_id, season, roster_id) DO UPDATE SET
                        team_name = EXCLUDED.team_name,
                        platform = EXCLUDED.platform,
                        week = EXCLUDED.week,
                        actual_points = EXCLUDED.actual_points,
                        optimal_points = EXCLUDED.optimal_points,
                        lineup_efficiency = EXCLUDED.lineup_efficiency,
                        luck_tier = EXCLUDED.luck_tier,
                        weeks_analyzed = EXCLUDED.weeks_analyzed,
                        expected_wins = EXCLUDED.expected_wins,
                        actual_wins = EXCLUDED.actual_wins,
                        luck_delta = EXCLUDED.luck_delta,
                        all_play_pct = EXCLUDED.all_play_pct,
                        all_play_wins = EXCLUDED.all_play_wins,
                        all_play_losses = EXCLUDED.all_play_losses,
                        expected_seed = EXCLUDED.expected_seed,
                        actual_rank = EXCLUDED.actual_rank,
                        calculated_at = NOW()
                    """,
                    index_rows,
                )
                cur.executemany(
                    """
                    INSERT INTO luck_index_snapshots
                        (platform, league_id, season, week, roster_id, payload)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (league_id, season, week, roster_id)
                    DO UPDATE SET platform = EXCLUDED.platform,
                                  payload = EXCLUDED.payload,
                                  recorded_at = NOW()
                    """,
                    snapshot_rows,
                )
            conn.commit()
        return True
    except Exception:
        logger.debug("claims_history: luck index write failed", exc_info=True)
        return False


# ---------------------------------------------------------------------------
# Playoff outcomes (season-end freeze for odds grading)
# ---------------------------------------------------------------------------


def record_playoff_outcomes(platform, league_id, season, odds_rows,
                            source="sim_complete") -> bool:
    """Persist final playoff outcomes from a completed-season odds result.

    The Phase 1 claims audit could grade playoff odds only where final
    outcomes could be re-fetched after the season (Sleeper's public
    bracket). ESPN private leagues without working stored credentials,
    Yahoo leagues with no saved owner token, and leagues whose provider
    data simply ages out left no retrievable outcome, so their odds
    could never be graded. A completed sim's rows ARE the outcomes
    (playoff/bye/first-seed at exactly 100 or 0, ``is_complete`` set by
    ``simulate_playoff_odds._actual_results`` from the final standings),
    and the odds endpoint computes them in-request, with the viewer's
    own provider access, the moment a finished season is viewed. Freezing
    them here means the grader joins outcomes from this table instead of
    re-deriving them from a provider months later.

    Guard: every row must carry ``is_complete`` -- a Monte Carlo result
    (even one that happens to print 100/0) is a prediction, not an
    outcome, and is never stored. Upserts on the primary key, so repeat
    views of a finished season are idempotent. Best-effort like every
    freeze in this module: failure logs at debug and returns False.
    """
    rows = [o for o in (odds_rows or []) if o and o.get("roster_id") is not None]
    if not rows or not league_id:
        return False
    if not all(o.get("is_complete") for o in rows):
        return False
    if any(o.get("format_unconfirmed") for o in rows):
        # A completed sim on an unconfirmed (adapter-default) playoff
        # format derives its "outcomes" from the wrong field; freezing
        # them would store claims that were never real.
        return False
    if not _ensure_tables():
        return False

    def _hit(o, key):
        try:
            return float(o.get(key) or 0) >= 99.95
        except (TypeError, ValueError):
            return False

    try:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO playoff_outcomes
                        (platform, league_id, season, roster_id, team_name,
                         made_playoffs, got_bye, first_seed, source,
                         captured_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (platform, league_id, season, roster_id)
                    DO UPDATE SET team_name = EXCLUDED.team_name,
                                  made_playoffs = EXCLUDED.made_playoffs,
                                  got_bye = EXCLUDED.got_bye,
                                  first_seed = EXCLUDED.first_seed,
                                  source = EXCLUDED.source,
                                  captured_at = NOW()
                    """,
                    [
                        (
                            str(platform or ""),
                            str(league_id),
                            int(season or 0),
                            str(o.get("roster_id")),
                            o.get("team_name"),
                            _hit(o, "playoff_pct"),
                            _hit(o, "bye_pct"),
                            _hit(o, "first_seed_pct"),
                            str(source or "sim_complete"),
                        )
                        for o in rows
                    ],
                )
            conn.commit()
        return True
    except Exception:
        logger.debug("claims_history: playoff outcomes freeze failed",
                     exc_info=True)
        return False


def get_playoff_outcomes(platform, league_id, season) -> dict:
    """Stored final outcomes for one league-season:
    {roster_id (str): {"made_playoffs": bool, "got_bye": bool,
    "first_seed": bool}}. Empty dict when nothing was frozen."""
    if not league_id:
        return {}
    if not _ensure_tables():
        return {}
    try:
        with _get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT roster_id, made_playoffs, got_bye, first_seed
                    FROM playoff_outcomes
                    WHERE platform = %s AND league_id = %s AND season = %s
                    """,
                    (str(platform or ""), str(league_id), int(season or 0)),
                )
                return {
                    str(r[0]): {
                        "made_playoffs": bool(r[1]),
                        "got_bye": bool(r[2]),
                        "first_seed": bool(r[3]),
                    }
                    for r in cur.fetchall()
                }
    except Exception:
        logger.debug("claims_history: playoff outcomes read failed",
                     exc_info=True)
        return {}
