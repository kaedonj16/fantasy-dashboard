"""Sunday drama: live lead-change moments and archived turning points.

While games are live, each poll of the Weekly Hub matchup slide records a
throttled win-probability snapshot for the matchup. Comparing the current
poll's favorite against the last recorded snapshot lets the slide play an
in-page "lead change" moment when the favorite flips sides. The snapshot
trail also keeps the biggest win-probability swings as archived turning
points, viewable on the slide after the week finalizes (the "when did I
actually lose this matchup" view).

Storage is the managed Postgres (Render has no persistent disk), declared in
migrations/038_matchup_moments.sql and created idempotently here too. The
win-probability model itself is untouched; this module only observes its
output. Every public entry point swallows its own failures: drama must never
break a matchup render.
"""

import html
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")

# Breadcrumb cadence: at most one snapshot per matchup per gap unless the
# favorite flips (a flip always records) or the probability moves enough to
# matter. Keeps a Sunday of 60s polls to a few dozen small rows per matchup.
_SNAPSHOT_MIN_GAP_S = 600
_SNAPSHOT_MIN_MOVE = 0.02

# A favorite only "flips" when the leader changes sides AND the swing clears
# this deadband, so 49.9/50.1 rounding flicker does not play a moment.
_FLIP_MIN_DELTA = 0.03

# Consecutive-snapshot swings smaller than this never make the archived
# turning-points list.
_TURNING_POINT_MIN_SWING = 0.05

_TABLE_READY = False


def _get_conn():
    """Lazy DB handle: importing this module (e.g. under the pure test suite,
    which has no psycopg) must not pull in the driver until a query runs."""
    from dashboard_services.db import get_conn as _gc

    return _gc()


def ensure_table() -> None:
    """Create the matchup_moments table if it is missing (mirrors
    migrations/038_matchup_moments.sql; post-deploy applies that file, this
    covers any path that reaches the table first)."""
    global _TABLE_READY
    if _TABLE_READY:
        return
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS matchup_moments (
                id BIGSERIAL PRIMARY KEY,
                league_id TEXT NOT NULL,
                season TEXT NOT NULL,
                week INTEGER NOT NULL,
                matchup_key TEXT NOT NULL,
                left_roster_id TEXT NOT NULL,
                right_roster_id TEXT NOT NULL,
                left_name TEXT,
                right_name TEXT,
                observed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                left_win_prob DOUBLE PRECISION NOT NULL,
                left_pts DOUBLE PRECISION NOT NULL DEFAULT 0,
                right_pts DOUBLE PRECISION NOT NULL DEFAULT 0,
                games_live INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_matchup_moments_lookup
                ON matchup_moments (league_id, season, week, matchup_key, observed_at)
            """
        )
    _TABLE_READY = True


def reset_table_cache() -> None:
    """Test hook: forget the ensure_table memo so a fresh fake conn is used."""
    global _TABLE_READY
    _TABLE_READY = False


def matchup_key_for(m: Optional[dict]) -> str:
    """Stable per-week matchup key. Prefers the provider matchup id; falls
    back to the sorted roster-id pair so leagues without one still key."""
    m = m or {}
    mid = m.get("matchup_id")
    if mid not in (None, ""):
        return f"mid:{mid}"
    rids = sorted([
        str(((m.get("left") or {}).get("roster_id")) or ""),
        str(((m.get("right") or {}).get("roster_id")) or ""),
    ])
    return f"pair:{rids[0]}-{rids[1]}"


def leader_of(left_prob: float) -> str:
    return "left" if float(left_prob) >= 0.5 else "right"


def detect_flip(
    prev_prob: Optional[float],
    cur_prob: Optional[float],
    min_delta: float = _FLIP_MIN_DELTA,
) -> Optional[Dict[str, Any]]:
    """Return {"from", "to", "delta"} when the favorite changed sides between
    two polls with a swing clearing the deadband; otherwise None."""
    if prev_prob is None or cur_prob is None:
        return None
    prev_leader, cur_leader = leader_of(prev_prob), leader_of(cur_prob)
    if prev_leader == cur_leader:
        return None
    if abs(float(cur_prob) - float(prev_prob)) < min_delta:
        return None
    return {"from": prev_leader, "to": cur_leader, "delta": float(cur_prob) - float(prev_prob)}


def _latest_snapshot(conn, league_id: str, season: str, week: int, matchup_key: str) -> Optional[dict]:
    rows = conn.execute(
        """
        SELECT observed_at, left_win_prob, left_name, right_name
          FROM matchup_moments
         WHERE league_id = %s AND season = %s AND week = %s AND matchup_key = %s
         ORDER BY observed_at DESC, id DESC
         LIMIT 1
        """,
        (league_id, season, week, matchup_key),
    ).fetchall()
    return dict(rows[0]) if rows else None


def _observed_age_s(row: dict) -> float:
    ts = row.get("observed_at")
    if not isinstance(ts, datetime):
        return float("inf")
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - ts).total_seconds()


def record_snapshot(
    *,
    league_id: str,
    season: str,
    week: int,
    matchup_key: str,
    left_roster_id: str,
    right_roster_id: str,
    left_name: str,
    right_name: str,
    left_win_prob: float,
    left_pts: float,
    right_pts: float,
    games_live: int = 1,
) -> Optional[Dict[str, Any]]:
    """Record one win-probability snapshot for a live matchup.

    Throttled: the first snapshot always records, a favorite flip always
    records, otherwise at most one row per _SNAPSHOT_MIN_GAP_S unless the
    probability moved by _SNAPSHOT_MIN_MOVE.

    Returns {"flip": {...}|None, "leader": "left"|"right"} on a recorded row,
    None when throttled or on any failure.
    """
    try:
        ensure_table()
    except Exception:
        log.debug("sunday drama ensure_table failed", exc_info=True)
        return None
    try:
        with _get_conn() as conn:
            prev = _latest_snapshot(conn, league_id, season, week, matchup_key)
            flip = None
            if prev is not None:
                flip = detect_flip(prev.get("left_win_prob"), left_win_prob)
                if flip is None:
                    moved = abs(float(left_win_prob) - float(prev.get("left_win_prob") or 0.0))
                    if _observed_age_s(prev) < _SNAPSHOT_MIN_GAP_S and moved < _SNAPSHOT_MIN_MOVE:
                        return None
            conn.execute(
                """
                INSERT INTO matchup_moments
                    (league_id, season, week, matchup_key,
                     left_roster_id, right_roster_id, left_name, right_name,
                     left_win_prob, left_pts, right_pts, games_live)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    league_id, season, int(week), matchup_key,
                    left_roster_id, right_roster_id, left_name, right_name,
                    float(left_win_prob), float(left_pts), float(right_pts), int(games_live),
                ),
            )
            return {"flip": flip, "leader": leader_of(left_win_prob),
                    "observed_at": datetime.now(timezone.utc)}
    except Exception:
        log.debug("sunday drama record_snapshot failed", exc_info=True)
        return None


# --- Injury-out marks (Win % graph key moments) -----------------------------
# A starter ruled out mid-game is a win-probability event with no play
# attached: ScoreZone stores only plays, so nothing in the play stream
# says when he stopped. The slide poll that first observes the Out
# designation in a live game records a mark here, timestamped with
# that observation (never a reconstructed or guessed time), and the
# Win % graph rebuild places its injury step at the mark. First
# observation only: one row per (matchup, player), however many polls
# follow. Declared in migrations/088_matchup_injury_marks.sql and
# created idempotently here too, like matchup_moments above.
_MARKS_TABLE_READY = False


def ensure_injury_marks_table() -> None:
    global _MARKS_TABLE_READY
    if _MARKS_TABLE_READY:
        return
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS matchup_injury_marks (
                id BIGSERIAL PRIMARY KEY,
                league_id TEXT NOT NULL,
                season TEXT NOT NULL,
                week INTEGER NOT NULL,
                matchup_key TEXT NOT NULL,
                pid TEXT NOT NULL,
                side TEXT NOT NULL,
                player_name TEXT,
                observed_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_matchup_injury_marks_unique
                ON matchup_injury_marks (league_id, season, week, matchup_key, pid)
            """
        )
    _MARKS_TABLE_READY = True


def reset_injury_marks_cache() -> None:
    """Test hook: forget the ensure-table memo for the marks table."""
    global _MARKS_TABLE_READY
    _MARKS_TABLE_READY = False


def record_injury_marks(
    *,
    league_id: str,
    season: str,
    week: int,
    matchup_key: str,
    marks: List[Dict[str, Any]],
) -> int:
    """Record first observations of mid-game ruled-out starters.

    ``marks`` are {pid, side, name} dicts for starters the current
    poll sees with a ruled-out designation in a live game. A player
    already marked for this matchup is not re-recorded, so the stored
    observed_at stays the FIRST poll that saw him out. Returns the
    number of new marks written; 0 on any failure (marks must never
    break a matchup render)."""
    try:
        clean = [
            m for m in (marks or [])
            if isinstance(m, dict) and str(m.get("pid") or "")
        ]
        if not clean:
            return 0
        ensure_injury_marks_table()
        written = 0
        with _get_conn() as conn:
            existing = {
                str(r.get("pid"))
                for r in conn.execute(
                    """
                    SELECT pid FROM matchup_injury_marks
                    WHERE league_id = %s AND season = %s AND week = %s
                      AND matchup_key = %s
                    """,
                    (league_id, season, int(week), matchup_key),
                ).fetchall()
            }
            now = datetime.now(timezone.utc)
            for m in clean:
                pid = str(m["pid"])
                if pid in existing:
                    continue
                conn.execute(
                    """
                    INSERT INTO matchup_injury_marks
                        (league_id, season, week, matchup_key,
                         pid, side, player_name, observed_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        league_id, season, int(week), matchup_key,
                        pid, str(m.get("side") or ""),
                        str(m.get("name") or ""), now,
                    ),
                )
                existing.add(pid)
                written += 1
        return written
    except Exception:
        log.debug("sunday drama injury marks failed", exc_info=True)
        return 0


def get_injury_marks(
    *,
    league_id: str,
    season: str,
    week: int,
    matchup_key: str,
) -> List[Dict[str, Any]]:
    """Recorded injury-out marks for one matchup, oldest first, as
    {pid, side, name, ts} with ``ts`` an epoch float. [] on failure."""
    try:
        ensure_injury_marks_table()
        with _get_conn() as conn:
            rows = conn.execute(
                """
                SELECT pid, side, player_name, observed_at
                FROM matchup_injury_marks
                WHERE league_id = %s AND season = %s AND week = %s
                  AND matchup_key = %s
                ORDER BY observed_at ASC, id ASC
                """,
                (league_id, season, int(week), matchup_key),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows or []:
            ts = _as_utc(r.get("observed_at"))
            out.append({
                "pid": str(r.get("pid") or ""),
                "side": str(r.get("side") or ""),
                "name": str(r.get("player_name") or ""),
                "ts": ts.timestamp() if ts is not None else None,
            })
        return out
    except Exception:
        log.debug("sunday drama injury marks read failed", exc_info=True)
        return []


# TD counting-stat keys in a capture row's observed_raw (Sleeper stat
# lines, the same keys live_projection_v2 scores from), with the cause
# wording for each.
_TD_KINDS = (("pass_td", "passing"), ("rush_td", "rushing"), ("rec_td", "receiving"))


def _as_utc(dt: Any) -> Optional[datetime]:
    if not isinstance(dt, datetime):
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_raw(value: Any) -> Dict[str, Any]:
    """observed_raw arrives as a dict (psycopg JSONB) or a JSON string."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            import json

            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            return {}
    return {}


def _load_capture_rows(conn, league_id: str, season: str, week: int,
                       matchup_key: str) -> List[Dict[str, Any]]:
    """Live-projection capture rows for this matchup, oldest first.

    The capture table (live_projection_snapshots, written by
    live_snapshot_capture while games are live) may not exist yet on a
    given deploy; any failure reads as no rows, so causes simply omit.
    """
    try:
        rows = conn.execute(
            """
            SELECT pid, roster_id, name, observed_at, actual_pts, observed_raw
              FROM live_projection_snapshots
             WHERE league_id = %s AND season = %s AND week = %s AND matchup_key = %s
             ORDER BY observed_at ASC, id ASC
            """,
            (league_id, season, week, matchup_key),
        ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        log.debug("sunday drama capture load failed", exc_info=True)
        return []


def _cause_for_point(point: Dict[str, Any], capture_rows: List[Dict[str, Any]],
                     player_names: Optional[Dict[str, str]],
                     player_sides: Optional[Dict[str, str]]) -> Optional[str]:
    """The specific fantasy play behind one turning point, from capture rows.

    Window is (previous snapshot, this snapshot]. For each starter on the
    side the swing moved toward, the gain is actual_pts at the last
    capture in the window minus the last capture at or before the window
    opened (or the first capture in the window when none precedes it).
    Returns None when the data cannot name a play; never invents one.
    """
    start_at = _as_utc(point.get("prev_at"))
    end_at = _as_utc(point.get("at"))
    if start_at is None or end_at is None or not capture_rows:
        return None
    swing = float(point.get("swing") or 0.0)
    dir_side = "left" if swing > 0 else "right"
    by_pid: Dict[str, List[Dict[str, Any]]] = {}
    for row in capture_rows:
        pid = row.get("pid")
        if pid is None:
            continue
        ts = _as_utc(row.get("observed_at"))
        if ts is None or ts > end_at:
            continue
        by_pid.setdefault(str(pid), []).append((ts, row))
    best: Optional[Dict[str, Any]] = None
    for pid, entries in by_pid.items():
        entries.sort(key=lambda e: e[0])
        in_window = [e for e in entries if e[0] > start_at]
        if not in_window:
            continue
        if player_sides is not None:
            side = player_sides.get(pid)
        elif point.get("left_roster_id") is not None and entries[0][1].get("roster_id") is not None:
            rid = str(entries[0][1].get("roster_id"))
            side = ("left" if rid == str(point.get("left_roster_id"))
                    else "right" if rid == str(point.get("right_roster_id")) else None)
        else:
            side = None
        if side is not None and side != dir_side:
            continue
        end_row = in_window[-1][1]
        before = [e for e in entries if e[0] <= start_at]
        start_row = before[-1][1] if before else in_window[0][1]
        try:
            gain = float(end_row.get("actual_pts") or 0.0) - float(start_row.get("actual_pts") or 0.0)
        except (TypeError, ValueError):
            continue
        raw_end = _parse_raw(end_row.get("observed_raw"))
        raw_start = _parse_raw(start_row.get("observed_raw"))
        td_kind, td_diff = None, 0
        for key, kind in _TD_KINDS:
            try:
                diff = int(float(raw_end.get(key) or 0)) - int(float(raw_start.get(key) or 0))
            except (TypeError, ValueError):
                diff = 0
            if diff > td_diff:
                td_kind, td_diff = kind, diff
        cand = {"pid": pid, "gain": gain, "td_kind": td_kind, "td_diff": td_diff,
                "name": (player_names or {}).get(pid) or end_row.get("name")}
        if best is None or (cand["gain"], cand["pid"]) > (best["gain"], best["pid"]):
            best = cand
    if best is None or not best.get("name"):
        return None
    gain = best["gain"]
    if gain >= 6.0 and best["td_diff"] >= 1 and best["td_kind"]:
        return f"{best['name']} {best['td_kind']} TD, +{gain:.1f}"
    if gain >= 3.0:
        return f"{best['name']} +{gain:.1f} in that stretch"
    return None


def get_turning_points(
    league_id: str,
    season: str,
    week: int,
    matchup_key: str,
    limit: int = 4,
    min_swing: float = _TURNING_POINT_MIN_SWING,
    player_names: Optional[Dict[str, str]] = None,
    player_sides: Optional[Dict[str, str]] = None,
    capture_rows: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Archived turning points: the largest win-probability swings between
    consecutive snapshots for a matchup, oldest first. Each entry carries the
    timestamp, swing, which side it favored, the score at that moment, the
    previous snapshot (for cause windows), and, when the live capture data
    can name it, the play that caused the swing. Returns [] on any failure.

    Selection: the top ``limit`` swings by size; when those all move toward
    one side, the other side's biggest step is added too, so a team that
    led for a stretch is never shut out of its own turning points.
    """
    try:
        ensure_table()
    except Exception:
        log.debug("sunday drama ensure_table failed", exc_info=True)
        return []
    cap_rows = capture_rows
    try:
        with _get_conn() as conn:
            rows = conn.execute(
                """
                SELECT observed_at, left_win_prob, left_pts, right_pts,
                       left_name, right_name, left_roster_id, right_roster_id
                  FROM matchup_moments
                 WHERE league_id = %s AND season = %s AND week = %s AND matchup_key = %s
                 ORDER BY observed_at ASC, id ASC
                """,
                (league_id, season, week, matchup_key),
            ).fetchall()
            if cap_rows is None:
                cap_rows = _load_capture_rows(conn, league_id, season, week, matchup_key)
    except Exception:
        log.debug("sunday drama get_turning_points failed", exc_info=True)
        return []
    rows = [dict(r) for r in rows]
    swings: List[Dict[str, Any]] = []
    for prev, cur in zip(rows, rows[1:]):
        try:
            swing = float(cur["left_win_prob"]) - float(prev["left_win_prob"])
        except (TypeError, ValueError, KeyError):
            continue
        if abs(swing) < min_swing:
            continue
        swings.append(
            {
                "at": cur.get("observed_at"),
                "prev_at": prev.get("observed_at"),
                "swing": swing,
                "before": float(prev["left_win_prob"]),
                "after": float(cur["left_win_prob"]),
                "to": leader_of(cur["left_win_prob"]),
                "left_name": cur.get("left_name") or prev.get("left_name") or "Left team",
                "right_name": cur.get("right_name") or prev.get("right_name") or "Right team",
                "left_roster_id": cur.get("left_roster_id"),
                "right_roster_id": cur.get("right_roster_id"),
                "left_pts": cur.get("left_pts") or 0.0,
                "right_pts": cur.get("right_pts") or 0.0,
                "prev_left_pts": prev.get("left_pts") or 0.0,
                "prev_right_pts": prev.get("right_pts") or 0.0,
            }
        )
    ranked = sorted(swings, key=lambda s: abs(s["swing"]), reverse=True)
    selected = ranked[: max(1, int(limit))]
    if selected:
        dirs = {"left" if s["swing"] > 0 else "right" for s in selected}
        if len(dirs) == 1:
            for cand in ranked[len(selected):]:
                if ("left" if cand["swing"] > 0 else "right") not in dirs:
                    selected.append(cand)
                    break
    selected = sorted(selected, key=lambda s: (str(s["at"]),))
    if cap_rows:
        for point in selected:
            try:
                cause = _cause_for_point(point, cap_rows, player_names, player_sides)
            except Exception:
                log.debug("sunday drama cause failed", exc_info=True)
                cause = None
            if cause:
                point["cause"] = cause
    return selected


def format_moment_time(dt: Any) -> str:
    """'Sun 1:24 PM' in America/New_York; '' when unparseable."""
    if not isinstance(dt, datetime):
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    try:
        return dt.astimezone(_ET).strftime("%a %-I:%M %p")
    except Exception:
        return ""


def flip_banner_html(new_leader_name: str, new_leader_pct: int,
                     observed_at: Any = None) -> str:
    """In-page lead-change moment. data-br-moment="leadchange" plays the pop
    through the existing moment machinery when it scrolls into view. The
    timestamp is when the flip was first observed (this poll)."""
    name = html.escape(str(new_leader_name or ""))
    try:
        pct = int(new_leader_pct)
    except (TypeError, ValueError):
        pct = 0
    pct = max(0, min(100, pct))
    when = format_moment_time(observed_at) if observed_at is not None else ""
    when_html = f"<span class=\"m-drama-flip-time\">{html.escape(when)}</span>" if when else ""
    return (
        "<div class=\"m-drama-flip\" data-br-moment=\"leadchange\" role=\"status\">"
        "<span class=\"m-drama-flip-tag\">Lead change</span>"
        f"{when_html}"
        f"<span class=\"m-drama-flip-text\">{name} now favored at {pct}%</span>"
        "</div>"
    )


def _named_odds(point: Dict[str, Any]) -> tuple:
    """(before, after) win odds for the team the headline names.

    Stored before/after are always the LEFT team's probability; when the
    headline names the right team, its odds are the complement. Showing
    the left number next to the right team's name reads backwards (the
    old bug: "Riley pulled away, 34% -> 17%").
    """
    before = round(float(point.get("before") or 0.0) * 100)
    after = round(float(point.get("after") or 0.0) * 100)
    if point.get("to") == "right":
        return 100 - before, 100 - after
    return before, after


def turning_points_html(points: List[Dict[str, Any]]) -> str:
    """Archived turning points for a finalized week.

    A <details> closed by default, with the same edge treatment as the
    ScoreZone Moments launcher row: card surface, 4px red accent strip,
    red chevron. Expanding shows one list, hairline rows, no nested cards.
    """
    if not points:
        return ""
    items = []
    for p in points:
        when = html.escape(format_moment_time(p.get("at")))
        to = p.get("to")
        raw_name = str(p.get("left_name") if to == "left" else p.get("right_name") or "")
        name = html.escape(raw_name)
        before, after = _named_odds(p)
        if before < 50 <= after:
            verb = "took the lead"
        elif after > before:
            verb = "pulled away"
        else:
            verb = "fell back"
        delta = after - before
        chip_cls = "is-right" if to == "right" else "is-left"
        cause = str(p.get("cause") or "").strip()
        cause_html = (
            f"<span class=\"m-drama-tp-cause\">{html.escape(cause)}</span>"
            if cause else ""
        )
        try:
            lp = float(p.get("left_pts") or 0.0)
            rp = float(p.get("right_pts") or 0.0)
            score = f"{lp:.1f} - {rp:.1f}"
        except (TypeError, ValueError):
            score = ""
        score_html = (
            f"<span class=\"m-drama-tp-score\">{html.escape(score)}</span>"
            if score else ""
        )
        line2 = " ".join(x for x in (cause_html, score_html) if x)
        lo = min(before, after)
        hi = max(before, after)
        items.append(
            "<li class=\"m-drama-tp-item\">"
            f"<div class=\"m-drama-tp-head\">"
            f"<span class=\"m-drama-tp-time\">{when}</span>"
            " <span class=\"m-drama-tp-dot\">&middot;</span> "
            f"<b>{name}</b> {verb}"
            f"<span class=\"m-drama-tp-chip {chip_cls}\">{delta:+d}</span>"
            f"</div>"
            f"<div class=\"m-drama-tp-line2\">{line2}</div>"
            f"<div class=\"m-drama-tp-swing\">"
            f"<span class=\"m-drama-tp-odds-label\">{name} odds</span>"
            f"<span class=\"m-drama-tp-wp from\">{before}%</span>"
            f"<span class=\"m-drama-tp-track\">"
            f"<span class=\"m-drama-tp-fill\" style=\"left:{lo}%;width:{max(hi - lo, 2)}%\"></span>"
            f"<span class=\"m-drama-tp-tick\"></span>"
            f"<span class=\"m-drama-tp-tick-label\">50%</span>"
            f"<span class=\"m-drama-tp-pip from\" style=\"left:{before}%\"></span>"
            f"<span class=\"m-drama-tp-pip to\" style=\"left:{after}%\"></span>"
            f"</span>"
            f"<span class=\"m-drama-tp-wp to\">{after}%</span>"
            f"</div>"
            "</li>"
        )
    count = len(points)
    count_label = "1 swing" if count == 1 else f"{count} swings"
    return (
        "<details class=\"m-drama-history\">"
        "<summary class=\"m-drama-summary\">"
        "<span class=\"m-drama-accent\"></span>"
        "<span class=\"m-drama-title\">Turning points</span>"
        f"<span class=\"m-drama-count\">{count_label}</span>"
        "<span class=\"m-drama-chevron\" aria-hidden=\"true\">›</span>"
        "</summary>"
        f"<ul class=\"m-drama-tp-list\">{''.join(items)}</ul>"
        "</details>"
    )
