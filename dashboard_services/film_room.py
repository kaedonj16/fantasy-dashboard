"""Film Room service: prospect film charting storage + grade math.

Data-entry support for routes/film_room_bp.py (Prospect Scouting in the
admin portal). Two graders chart fully independently: every charting
belongs to one grader, and grades are computed here, on read, from that
grader's stored per-play marks — never stored, never merged across
graders. Per trait, across ALL of a grader's games for a player at one
charted position: grade = clamp(5 + 2.5 * mean(mark), 0, 10) over the
non-blank marks; a trait needs >= 25 charted plays before a grade is
shown. The overall Film grade is the mean of the qualifying trait
grades.

A game's complete flag is a state marker, not a save (every entry
autosaves): completed games are locked server-side against edits until
reopened, and they count toward grades exactly like open games.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from dashboard_services.db import get_conn

log = logging.getLogger(__name__)

TRAITS: dict[str, list[str]] = {
    "QB": [
        "Processing and reads",
        "Pocket movement and pressure response",
        "Accuracy and placement",
        "Decision-making",
        "Arm talent",
        "Playmaking and mobility",
    ],
    "RB": [
        "Vision and decisions",
        "Burst and long speed",
        "Contact balance and finish",
        "Elusiveness",
        "Receiving",
        "Pass protection",
    ],
    "WR": [
        "Release",
        "Route craft and separation",
        "Hands and contested catch",
        "Yards after catch",
        "Ball tracking and body control",
        "Blocking",
    ],
    "TE": [
        "Inline blocking",
        "Route running and separation",
        "Hands and contested catch",
        "Yards after catch",
        "Versatility and alignment usage",
    ],
}

MIN_PLAYS_FOR_GRADE = 25

# ── Selectable field vocabularies (the UI offers exactly these) ─────────────

SITUATIONS: list[str] = [
    "Standard", "Play-action", "RPO", "Screen", "Deep shot",
    "Red zone", "Goal line", "Two-minute",
]

RESULTS_BY_POSITION: dict[str, list[str]] = {
    "WR": [
        "Not targeted", "Target: caught", "Target: incomplete",
        "Target: touchdown", "Target: dropped it", "Penalty on the play",
    ],
    "TE": [
        "Not targeted", "Target: caught", "Target: incomplete",
        "Target: touchdown", "Target: dropped it", "Penalty on the play",
    ],
    "RB": [
        "Not involved", "Carry: loss or no gain", "Carry: 1-4 yards",
        "Carry: 5-14 yards", "Carry: 15+ yards", "Carry: touchdown",
        "Target: caught", "Target: incomplete", "Penalty on the play",
    ],
    "QB": [
        "Complete", "Incomplete", "Touchdown", "Interception",
        "Sack taken", "Scramble", "Throwaway", "Penalty on the play",
    ],
}

FILM_SOURCES: list[str] = [
    "Catapult Film Room", "Patreon film library", "Broadcast",
    "Every-play cutup", "Other",
]

DOWNS: list[int] = [1, 2, 3, 4]
DISTANCES: list[str] = [""] + [str(n) for n in range(1, 31)] + ["Goal"]


class GameLockedError(Exception):
    """A mutation was attempted on a completed (locked) game."""


class NotOwnerError(Exception):
    """A grader touched a charting/game/play that is not theirs."""


class PilotGateError(Exception):
    """While the blind pilot is active, only pilot players chart."""


# ── Grade math (pure) ────────────────────────────────────────────────────────

def band_for(grade: float | None) -> str | None:
    if grade is None:
        return None
    if grade >= 8.5:
        return "Elite NFL level"
    if grade >= 7.0:
        return "NFL starter"
    if grade >= 5.5:
        return "Fringe starter"
    if grade >= 4.0:
        return "Backup"
    return "Liability"


def trait_grade(marks: list[int]) -> dict[str, Any]:
    """One trait's summary from its non-blank marks."""
    count = len(marks)
    if count == 0:
        return {"plays_charted": 0, "mean": None, "grade": None,
                "band": None, "qualifying": False,
                "status": "Not enough evidence"}
    mean = sum(marks) / count
    grade = max(0.0, min(10.0, 5.0 + 2.5 * mean))
    qualifying = count >= MIN_PLAYS_FOR_GRADE
    return {
        "plays_charted": count,
        "mean": round(mean, 4),
        "grade": round(grade, 2) if qualifying else None,
        "band": band_for(grade) if qualifying else None,
        "qualifying": qualifying,
        "status": "ok" if qualifying else "Not enough evidence",
    }


def compute_grades(charted_position: str,
                   play_marks: list[dict[str, Any]]) -> dict[str, Any]:
    """Grades for one charting from every play's marks dict."""
    traits = TRAITS.get((charted_position or "").upper(), [])
    by_trait: dict[str, list[int]] = {t: [] for t in traits}
    for marks in play_marks:
        if not isinstance(marks, dict):
            continue
        for trait in traits:
            v = marks.get(trait)
            if v is None or v == "":
                continue
            try:
                iv = int(v)
            except (TypeError, ValueError):
                continue
            if -2 <= iv <= 2:
                by_trait[trait].append(iv)
    trait_rows = []
    qualifying_grades: list[float] = []
    closest_trait: str | None = None
    closest_remaining: int | None = None
    for trait in traits:
        row = trait_grade(by_trait[trait])
        row = {"trait": trait, **row}
        trait_rows.append(row)
        if row["qualifying"] and row["grade"] is not None:
            qualifying_grades.append(row["grade"])
        elif row["plays_charted"] > 0:
            remaining = MIN_PLAYS_FOR_GRADE - row["plays_charted"]
            if closest_remaining is None or remaining < closest_remaining:
                closest_remaining = remaining
                closest_trait = trait
    film_grade = (round(sum(qualifying_grades) / len(qualifying_grades), 2)
                  if qualifying_grades else None)
    return {
        "traits": trait_rows,
        "film_grade": film_grade,
        "film_band": band_for(film_grade),
        "qualifying_count": len(qualifying_grades),
        "trait_count": len(traits),
        "closest_trait": closest_trait,
        "closest_remaining": closest_remaining,
    }


def validate_marks(charted_position: str, marks: Any) -> dict[str, int]:
    """Keep only this position's traits with integer marks in [-2, 2]."""
    traits = TRAITS.get((charted_position or "").upper(), [])
    if not isinstance(marks, dict):
        return {}
    out: dict[str, int] = {}
    for trait in traits:
        if trait not in marks:
            continue
        v = marks.get(trait)
        if v is None or v == "":
            continue
        iv = int(v)  # raises ValueError/TypeError on junk — caller 400s
        if iv < -2 or iv > 2:
            raise ValueError("mark out of range")
        out[trait] = iv
    return out


def validate_play_fields(charted_position: str,
                         fields: dict[str, Any]) -> dict[str, Any]:
    """Validate the selectable play fields against their vocabularies.

    Returns a cleaned dict holding only the fields present in the input.
    Raises ValueError on an out-of-vocabulary value.
    """
    pos = (charted_position or "").upper()
    out: dict[str, Any] = {}
    if "down" in fields:
        v = fields["down"]
        if v is None or v == "":
            out["down"] = None
        else:
            iv = int(v)
            if iv not in DOWNS:
                raise ValueError("down out of range")
            out["down"] = iv
    if "distance" in fields:
        v = str(fields["distance"] or "")
        if v not in DISTANCES:
            raise ValueError("distance out of range")
        out["distance"] = v
    if "situation" in fields:
        v = str(fields["situation"] or "")
        if v and v not in SITUATIONS:
            raise ValueError("unknown situation")
        out["situation"] = v
    if "play_result" in fields:
        v = str(fields["play_result"] or "")
        allowed = RESULTS_BY_POSITION.get(pos, [])
        if v and v not in allowed:
            raise ValueError("result not valid for this position")
        out["play_result"] = v
    if "notes" in fields:
        out["notes"] = str(fields["notes"] or "")
    return out


def _row(d: Any) -> dict[str, Any]:
    return dict(d) if d else {}


def _marks_of(row: dict[str, Any]) -> dict[str, Any]:
    m = row.get("marks")
    if isinstance(m, str):
        try:
            m = json.loads(m)
        except Exception:
            m = {}
    return m if isinstance(m, dict) else {}


# ── Prospect search (real site data: live classes + archive) ────────────────

def display_school(school: Any) -> str | None:
    """The single school a prospect surface shows: his final school.

    The stored school on the prospect records (rookie_prospects and
    prospect_class_archive) can be a semicolon-joined transfer
    history, ordered most-recent-first: Jaxson Dart's archive record
    reads "Mississippi; USC" for his USC to Ole Miss path, and the
    approved pilot list records him by the first entry. Display (and
    schedule matching) therefore take the first segment.
    """
    if not school:
        return None
    first = str(school).split(";")[0].strip()
    return first or None


def search_prospects(q: str, limit: int = 25) -> list[dict[str, Any]]:
    q = (q or "").strip()
    if len(q) < 2:
        return []
    like = f"%{q}%"
    results: list[dict[str, Any]] = []
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT player_id, name, position, school, draft_class_year,
                       sleeper_id
                FROM rookie_prospects
                WHERE name ILIKE %s
                ORDER BY draft_class_year DESC, name ASC
                LIMIT %s
                """, (like, limit))
            for r in cur.fetchall():
                d = _row(r)
                results.append({
                    "player_ref": d.get("player_id"),
                    "prospect_player_id": d.get("player_id"),
                    "archive_id": None,
                    "sleeper_id": d.get("sleeper_id"),
                    "name": d.get("name"),
                    "position": d.get("position"),
                    "school": display_school(d.get("school")),
                    "draft_class_year": d.get("draft_class_year"),
                    "source": "live",
                })
            remaining = limit - len(results)
            if remaining > 0:
                cur.execute(
                    """
                    SELECT id, player_name, position, school,
                           draft_class_year, sleeper_id
                    FROM prospect_class_archive
                    WHERE player_name ILIKE %s
                    ORDER BY draft_class_year DESC, player_name ASC
                    LIMIT %s
                    """, (like, remaining))
                for r in cur.fetchall():
                    d = _row(r)
                    results.append({
                        "player_ref": f"ARCHIVE_{d.get('id')}",
                        "prospect_player_id": None,
                        "archive_id": d.get("id"),
                        "sleeper_id": d.get("sleeper_id"),
                        "name": d.get("player_name"),
                        "position": d.get("position"),
                        "school": display_school(d.get("school")),
                        "draft_class_year": d.get("draft_class_year"),
                        "source": "archive",
                    })
    return results


def get_prospect(player_ref: str) -> dict[str, Any] | None:
    """Resolve one player_ref back to the real prospect record."""
    if not player_ref:
        return None
    with get_conn() as conn:
        with conn.cursor() as cur:
            if str(player_ref).startswith("ARCHIVE_"):
                try:
                    archive_id = int(str(player_ref).split("_", 1)[1])
                except Exception:
                    return None
                cur.execute(
                    """
                    SELECT id, player_name, position, school,
                           draft_class_year, sleeper_id
                    FROM prospect_class_archive WHERE id = %s
                    """, (archive_id,))
                d = _row(cur.fetchone())
                if not d:
                    return None
                return {"player_ref": player_ref, "prospect_player_id": None,
                        "archive_id": d.get("id"),
                        "sleeper_id": d.get("sleeper_id"),
                        "name": d.get("player_name"),
                        "position": d.get("position"),
                        "school": display_school(d.get("school")),
                        "draft_class_year": d.get("draft_class_year"),
                        "source": "archive"}
            cur.execute(
                """
                SELECT player_id, name, position, school, draft_class_year,
                       sleeper_id
                FROM rookie_prospects WHERE player_id = %s
                """, (player_ref,))
            d = _row(cur.fetchone())
            if not d:
                return None
            return {"player_ref": player_ref,
                    "prospect_player_id": d.get("player_id"),
                    "archive_id": None, "sleeper_id": d.get("sleeper_id"),
                    "name": d.get("name"), "position": d.get("position"),
                    "school": display_school(d.get("school")),
                    "draft_class_year": d.get("draft_class_year"),
                    "source": "live"}


# ── Schedule (for the selectable Add Game opponent list) ────────────────────

_SCHOOL_KEY_FN: Any = None


def _school_key(name: Any) -> str:
    """Alias-aware school identity key: the recruiting matcher's
    standard (data_building.rookie_pipeline.recruiting_matcher
    .school_key — the alias table the recruiting attach verifies
    against), applied to BOTH the prospect record's school and the
    CFBD payload's team names, so the record's "Mississippi" and
    CFBD's "Ole Miss" land on the same key, as do "Louisiana State"
    / "LSU", "Southern California" / "USC", and the rest of the
    table. Matching by key (never by raw spelling) is the pattern
    ingestion._scope_teams_by_year uses for the same problem. If the
    pipeline module cannot be imported, degrade to a plain
    normalized key — the old exact-name behavior — rather than
    breaking the schedule.
    """
    global _SCHOOL_KEY_FN
    if _SCHOOL_KEY_FN is None:
        try:
            from data_building.rookie_pipeline.recruiting_matcher import (
                school_key as _fn)
            _SCHOOL_KEY_FN = _fn
        except Exception:
            _SCHOOL_KEY_FN = False
    if _SCHOOL_KEY_FN:
        return _SCHOOL_KEY_FN(name)
    s = re.sub(r"[^a-z0-9]+", " ", str(name or "").lower())
    return re.sub(r"\s+", " ", s).strip()


_SCHOOL_SQUASH_FN: Any = None


def _school_squash(name: Any) -> str:
    """The recruiting matcher's second key (squash_key): every
    non-alphanumeric removed. school_key alone leaves the pilot
    seed's "N.C. State" at "n c state", one space away from CFBD's
    "NC State" — the squash bridges initialisms the spaced key
    splits. Used only as a secondary bridge after the primary key
    misses, never as the identity itself.
    """
    global _SCHOOL_SQUASH_FN
    if _SCHOOL_SQUASH_FN is None:
        try:
            from data_building.rookie_pipeline.recruiting_matcher import (
                squash_key as _fn)
            _SCHOOL_SQUASH_FN = _fn
        except Exception:
            _SCHOOL_SQUASH_FN = False
    if _SCHOOL_SQUASH_FN:
        return _SCHOOL_SQUASH_FN(name)
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _source_player_id(prospect: dict[str, Any]) -> str | None:
    """The rookie_prospect_source_data key for this prospect (the
    pipeline player id his season lines are stored under). Live
    prospects key on their player_ref; archive players on
    ROOKIE_<class>_<NAME SLUG> — the exact rule
    rookie_api._archive_source_player_id mirrors from the historical
    backfill.
    """
    if prospect.get("source") == "archive":
        slug = re.sub(r"[^A-Z0-9]+", "_",
                      (prospect.get("name") or "").upper()).strip("_")
        year = prospect.get("draft_class_year")
        return f"ROOKIE_{year}_{slug}" if slug and year else None
    return prospect.get("player_ref") or None


_COUNTING_COLS = ("pass_yards", "rush_yards", "receiving_yards",
                  "receptions", "rush_attempts", "pass_attempts")


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _season_teams(cur, source_id: str | None) -> dict[int, dict[str, str]]:
    """The player's real (season -> {school key: stored team name})
    map, from his stored season lines in rookie_prospect_source_data
    — the same rows the prospect modal's Season Lines render, read
    with the same placeholder exclusions rookie_api applies
    (source='rookie_eval' rows and rows with no counting stats are
    storage artifacts, not seasons). The stored team is the spelling
    the pipeline persisted from CFBD data. {} when the player has no
    stored season lines, and on any DB error (the caller falls back
    to the record school + final season).
    """
    if not source_id:
        return {}
    cols = ("season, team, " + ", ".join(_COUNTING_COLS))
    rows = None
    for sql in (
            f"SELECT {cols}, source FROM rookie_prospect_source_data "
            "WHERE player_id = %s ORDER BY season",
            f"SELECT {cols} FROM rookie_prospect_source_data "
            "WHERE player_id = %s ORDER BY season"):
        try:
            cur.execute(sql, (source_id,))
            rows = cur.fetchall()
            break
        except Exception:
            conn = getattr(cur, "connection", None)
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
    out: dict[int, dict[str, str]] = {}
    for r in rows or []:
        d = _row(r)
        if d.get("source") == "rookie_eval":
            continue
        if not any(_num(d.get(k)) > 0 for k in _COUNTING_COLS):
            continue
        try:
            season = int(d.get("season"))
        except (TypeError, ValueError):
            continue
        team = str(d.get("team") or "").strip()
        if not team:
            continue
        out.setdefault(season, {})[_school_key(team)] = team
    return out


def _games_payload_rows(cur, probes: list[tuple[int, str]]) -> list:
    """The cached /games payloads that can hold the wanted games.

    The store holds every cached CFBD /games response (every season,
    every week slate), so the unscoped read transfers and parses the
    whole table on every charting open. The (season, team spelling)
    containment probes narrow the read server-side to payloads
    holding a game for one of the spellings in one of the seasons;
    the Python filter in get_schedule then decides identity by
    school key, so probe spellings only need to OVERLAP the payload
    spellings, never to be the canonical form. Any failure of the
    scoped read — or a scoped read that finds nothing — falls back
    to the unscoped read, so the result is never narrower than the
    historical behavior.
    """
    clauses: list[str] = []
    params: list[str] = []
    for season, spelling in probes:
        for field in ("home_team", "away_team"):
            clauses.append("response @> %s::jsonb")
            params.append(json.dumps([{field: spelling, "season": season}]))
    if clauses:
        try:
            cur.execute(
                "SELECT response FROM cfbd_response_cache "
                "WHERE cache_key LIKE '/games|%%' AND ("
                + " OR ".join(clauses) + ")",
                tuple(params))
            rows = cur.fetchall()
            if rows:
                return rows
        except Exception:
            log.warning("[film-room] scoped schedule read failed; "
                        "falling back to the full scan", exc_info=True)
            # A failed statement aborts the Postgres transaction; roll
            # back so the fallback read can run on this connection.
            conn = getattr(cur, "connection", None)
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
    cur.execute(
        "SELECT response FROM cfbd_response_cache "
        "WHERE cache_key LIKE '/games|%%'")
    return cur.fetchall()


def _fallback_teams(cur) -> list[str]:
    teams: set[str] = set()
    for sql in (
            "SELECT DISTINCT school FROM rookie_prospects "
            "WHERE school IS NOT NULL AND school <> ''",
            "SELECT DISTINCT school FROM prospect_class_archive "
            "WHERE school IS NOT NULL AND school <> ''"):
        try:
            cur.execute(sql)
            for r in cur.fetchall():
                d = _row(r)
                school = display_school(d.get("school"))
                if school:
                    teams.add(school)
        except Exception:
            continue
    return sorted(t for t in teams if t)


def get_schedule(player_ref: str) -> dict[str, Any] | None:
    """The player's REAL schedule from the site's cached CFBD games.

    The rookie pipeline persists CFBD /games responses in
    cfbd_response_cache; those payloads carry home/away teams and
    start dates, which is everything the Add Game opponent select
    needs. Which (season, team) pairs are his comes from his stored
    season lines (rookie_prospect_source_data): every college season
    he actually played, at the school he played it for — a scout may
    chart any of them, not just the last. Identity is decided by
    school key (_school_key) on both sides, never by raw spelling:
    the prospect record's "Mississippi" is CFBD's "Ole Miss", and
    exact-name matching silently served the fallback team list (and
    a wrong pre-filled date) for exactly those players. When he has
    no stored season lines, the record school + final season stand
    in. When no cached schedule covers him at all, ``games`` is
    empty and the caller falls back to the full team list in
    ``teams`` plus a date the user sets himself.
    """
    prospect = get_prospect(player_ref)
    if not prospect:
        return None
    school = display_school(prospect.get("school")) or ""
    final_season = (prospect.get("draft_class_year") or 0) - 1
    games: list[dict[str, Any]] = []
    teams: list[str] = []
    season_teams: dict[int, dict[str, str]] = {}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                teams = _fallback_teams(cur)
                try:
                    season_teams = _season_teams(
                        cur, _source_player_id(prospect))
                except Exception:
                    log.warning("[film-room] season-line read failed; "
                                "record school only", exc_info=True)
                    season_teams = {}
                    conn.rollback()
                if not season_teams and school and final_season > 0:
                    season_teams = {
                        final_season: {_school_key(school): school}}
                if season_teams:
                    # Probe spellings only pre-filter the read; the
                    # stored name plus the key's own casings cover
                    # the spellings CFBD payloads actually carry.
                    probes: list[tuple[int, str]] = []
                    seen_probes: set[tuple[int, str]] = set()
                    for s_year, by_key in season_teams.items():
                        for key, stored in by_key.items():
                            for spelling in (stored, key, key.title(),
                                             key.upper()):
                                probe = (s_year, spelling)
                                if spelling and probe not in seen_probes:
                                    seen_probes.add(probe)
                                    probes.append(probe)
                    rows = _games_payload_rows(cur, probes)
                    # Secondary bridge per season: the squashed
                    # stored names, for payload spellings the spaced
                    # key splits ("N.C. State" vs "NC State").
                    squash_maps = {
                        s_year: {_school_squash(stored): stored
                                 for stored in by_key.values()}
                        for s_year, by_key in season_teams.items()}

                    def _is_his(team: str, s_year: int) -> bool:
                        by_key = season_teams[s_year]
                        if _school_key(team) in by_key:
                            return True
                        return _school_squash(team) in squash_maps[s_year]

                    seen: set[tuple[str, str, int]] = set()
                    for r in rows:
                        payload = _row(r).get("response")
                        if isinstance(payload, str):
                            try:
                                payload = json.loads(payload)
                            except Exception:
                                continue
                        if not isinstance(payload, list):
                            continue
                        for g in payload:
                            if not isinstance(g, dict):
                                continue
                            try:
                                g_season = int(g.get("season"))
                            except (TypeError, ValueError):
                                continue
                            if g_season not in season_teams:
                                continue
                            home = str(g.get("home_team") or "").strip()
                            away = str(g.get("away_team") or "").strip()
                            if _is_his(home, g_season):
                                opponent, is_home = away, True
                            elif _is_his(away, g_season):
                                opponent, is_home = home, False
                            else:
                                continue
                            date = str(g.get("start_date") or "")[:10]
                            dedupe = (opponent, date, g_season)
                            if not opponent or dedupe in seen:
                                continue
                            seen.add(dedupe)
                            games.append({"opponent": opponent,
                                          "game_date": date or None,
                                          "home": is_home,
                                          "season": g_season})
                    games.sort(key=lambda g: (g["game_date"] or "",
                                              g["opponent"]))
    except Exception:
        log.exception("[film-room] schedule lookup failed; fallback only")
        games = []
    return {"school": school,
            "season": final_season if final_season > 0 else None,
            "seasons": sorted(season_teams),
            "games": games, "teams": teams}


# ── Charting internals ───────────────────────────────────────────────────────

def _find_charting(cur, film_player_id: int, position: str,
                   grader: str) -> dict[str, Any] | None:
    cur.execute(
        "SELECT id, charted_position FROM film_chartings "
        "WHERE film_player_id = %s AND charted_position = %s AND grader = %s",
        (film_player_id, position, grader))
    row = _row(cur.fetchone())
    return row or None


def _marks_for_charting(cur, charting_id: int) -> list[dict[str, Any]]:
    cur.execute(
        "SELECT pl.marks FROM film_plays pl "
        "JOIN film_games g ON g.id = pl.game_id "
        "WHERE g.charting_id = %s", (charting_id,))
    return [_marks_of(_row(r)) for r in cur.fetchall()]


def _status_for(cur, film_player_id: int, position: str,
                grader: str) -> str:
    """One grader's bare status on a player: no numbers, ever."""
    ch = _find_charting(cur, film_player_id, position, grader)
    if not ch:
        return "Not started"
    cur.execute(
        "SELECT COUNT(*) AS n, "
        "SUM(CASE WHEN is_complete THEN 1 ELSE 0 END) AS done "
        "FROM film_games WHERE charting_id = %s", (ch["id"],))
    d = _row(cur.fetchone())
    n = int(d.get("n") or 0)
    done = int(d.get("done") or 0)
    if n == 0:
        return "Not started"
    if done == n:
        return "Complete"
    return "In progress"


def _summary(cur, head: dict[str, Any]) -> dict[str, Any]:
    marks = _marks_for_charting(cur, int(head["charting_id"]))
    cur.execute(
        "SELECT COUNT(*) AS n FROM film_games WHERE charting_id = %s",
        (head["charting_id"],))
    games_n = int(_row(cur.fetchone()).get("n") or 0)
    grades = compute_grades(head["charted_position"], marks)
    return {"games_charted": games_n, "plays_charted": len(marks),
            "grades": grades}


def _game_counts(cur, charting_ids: list[int]) -> dict[int, tuple[int, int]]:
    """charting_id -> (games, completed games), in one grouped read."""
    if not charting_ids:
        return {}
    cur.execute(
        "SELECT charting_id, COUNT(*) AS n, "
        "SUM(CASE WHEN is_complete THEN 1 ELSE 0 END) AS done "
        "FROM film_games WHERE charting_id = ANY(%s) "
        "GROUP BY charting_id", (list(charting_ids),))
    return {int(d["charting_id"]): (int(d.get("n") or 0),
                                    int(d.get("done") or 0))
            for d in (_row(r) for r in cur.fetchall())}


def _marks_by_charting(cur,
                       charting_ids: list[int]) -> dict[int, list[dict]]:
    """charting_id -> every play's marks, in one joined read."""
    if not charting_ids:
        return {}
    cur.execute(
        "SELECT g.charting_id AS charting_id, pl.marks "
        "FROM film_plays pl "
        "JOIN film_games g ON g.id = pl.game_id "
        "WHERE g.charting_id = ANY(%s)", (list(charting_ids),))
    out: dict[int, list[dict]] = {}
    for r in cur.fetchall():
        d = _row(r)
        out.setdefault(int(d["charting_id"]), []).append(_marks_of(d))
    return out


def _status_from_counts(n: int, done: int) -> str:
    """The _status_for word for a (games, completed games) pair."""
    if n == 0:
        return "Not started"
    if done == n:
        return "Complete"
    return "In progress"


def _other_grader(grader: str, all_graders: list[str]) -> str | None:
    for g in all_graders:
        if g != grader:
            return g
    return None


# ── Charting CRUD (grader-scoped) ────────────────────────────────────────────

def get_or_create_charting(prospect: dict[str, Any], charted_position: str,
                           grader: str) -> dict[str, Any]:
    pos = (charted_position or prospect.get("position") or "").upper()
    if pos not in TRAITS:
        raise ValueError(f"unsupported charted position: {pos}")
    pilot_active, pilot_refs = _pilot_gate()
    if pilot_active and prospect["player_ref"] not in pilot_refs \
            and not _charting_exists(prospect["player_ref"], pos, grader):
        raise PilotGateError(
            "Blind Pilot is active: only pilot players can be charted")
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO film_players
                    (player_ref, prospect_player_id, archive_id, sleeper_id,
                     player_name, record_position, school, draft_class_year)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (player_ref) DO UPDATE
                    SET player_name = EXCLUDED.player_name,
                        record_position = EXCLUDED.record_position,
                        school = EXCLUDED.school,
                        draft_class_year = EXCLUDED.draft_class_year,
                        sleeper_id = EXCLUDED.sleeper_id,
                        updated_at = now()
                RETURNING id
                """,
                (prospect["player_ref"], prospect.get("prospect_player_id"),
                 prospect.get("archive_id"), prospect.get("sleeper_id"),
                 prospect.get("name"), prospect.get("position"),
                 prospect.get("school"), prospect.get("draft_class_year")))
            player_id = _row(cur.fetchone()).get("id")
            cur.execute(
                """
                INSERT INTO film_chartings
                    (film_player_id, charted_position, grader)
                VALUES (%s, %s, %s)
                ON CONFLICT (film_player_id, charted_position, grader)
                DO NOTHING
                RETURNING id
                """, (player_id, pos, grader))
            row = _row(cur.fetchone())
            if not row:
                cur.execute(
                    "SELECT id FROM film_chartings WHERE film_player_id = %s "
                    "AND charted_position = %s AND grader = %s",
                    (player_id, pos, grader))
                row = _row(cur.fetchone())
    return get_charting(int(row["id"]), grader)


def _charting_head(cur, charting_id: int) -> dict[str, Any] | None:
    cur.execute(
        """
        SELECT c.id AS charting_id, c.charted_position, c.grader,
               p.id AS film_player_id, p.player_ref, p.player_name,
               p.record_position, p.school, p.draft_class_year,
               p.sleeper_id
        FROM film_chartings c
        JOIN film_players p ON p.id = c.film_player_id
        WHERE c.id = %s
        """, (charting_id,))
    head = _row(cur.fetchone())
    return head or None


def get_charting(charting_id: int, grader: str,
                 all_graders: list[str] | None = None) -> dict[str, Any] | None:
    """One grader's full charting detail, plus the other grader's bare
    status and (only when both are complete) the Compare payload."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            head = _charting_head(cur, charting_id)
            if not head or head.get("grader") != grader:
                return None
            head = {**head,
                    "school": display_school(head.get("school"))}
            cur.execute(
                "SELECT id, opponent, game_date, film_source, is_complete, "
                "updated_at FROM film_games WHERE charting_id = %s "
                "ORDER BY game_date NULLS LAST, id ASC", (charting_id,))
            game_rows = [_row(g) for g in cur.fetchall()]
            # One read for every play of every game (was one per game),
            # grouped back onto their games in Python.
            plays_by_game: dict[int, list[dict[str, Any]]] = {}
            if game_rows:
                cur.execute(
                    "SELECT id, game_id, play_number, down, distance, "
                    "situation, play_result, marks, notes FROM film_plays "
                    "WHERE game_id = ANY(%s) "
                    "ORDER BY play_number ASC, id ASC",
                    ([int(g["id"]) for g in game_rows],))
                for p in cur.fetchall():
                    pd = _row(p)
                    gid = pd.pop("game_id")
                    pd["marks"] = _marks_of(pd)
                    plays_by_game.setdefault(int(gid), []).append(pd)
            games = []
            all_marks: list[dict[str, Any]] = []
            total_plays = 0
            for gd in game_rows:
                plays = plays_by_game.get(int(gd["id"]), [])
                for pd in plays:
                    all_marks.append(pd["marks"])
                total_plays += len(plays)
                gd["plays"] = plays
                gd["game_date"] = (gd["game_date"].isoformat()
                                   if gd.get("game_date") else None)
                gd["is_complete"] = bool(gd.get("is_complete"))
                gd["last_edited"] = (gd["updated_at"].isoformat()
                                     if gd.get("updated_at") else None)
                gd.pop("updated_at", None)
                games.append(gd)
            grades = compute_grades(head["charted_position"], all_marks)
            other = _other_grader(grader, all_graders or [])
            other_status = None
            compare = None
            if other:
                other_status = _status_for(cur, int(head["film_player_id"]),
                                           head["charted_position"], other)
                my_status = _status_for(cur, int(head["film_player_id"]),
                                        head["charted_position"], grader)
                if my_status == "Complete" and other_status == "Complete":
                    compare = _build_compare(
                        cur, head, grader, grades, other)
    return {**head, "games": games, "games_charted": len(games),
            "plays_charted": total_plays, "grades": grades,
            "traits": TRAITS[head["charted_position"]],
            "other_grader": other, "other_status": other_status,
            "compare": compare}


def get_or_preview_charting(prospect: dict[str, Any],
                            charted_position: str, grader: str,
                            all_graders: list[str] | None = None
                            ) -> dict[str, Any]:
    """The charting view's payload for one prospect, WITHOUT creating
    anything: the grader's real charting when one exists, otherwise a
    transient preview built from the prospect record (charting_id
    None, no games, empty grades).

    Opening a player is not scouting them. The charting record comes
    into existence only at the first real work — get_or_create_
    charting, which the client calls when the first game is added —
    so a previewed player never lands on the Scouted players list and
    never moves a pilot status off "Not started".
    """
    pos = (charted_position or prospect.get("position") or "").upper()
    if pos not in TRAITS:
        raise ValueError(f"unsupported charted position: {pos}")
    other = _other_grader(grader, all_graders or [])
    existing_id: int | None = None
    film_player_id: int | None = None
    other_status: str | None = "Not started" if other else None
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM film_players WHERE player_ref = %s",
                (prospect["player_ref"],))
            fp = _row(cur.fetchone())
            if fp:
                film_player_id = int(fp["id"])
                ch = _find_charting(cur, film_player_id, pos, grader)
                if ch:
                    existing_id = int(ch["id"])
                elif other:
                    other_status = _status_for(
                        cur, film_player_id, pos, other)
    if existing_id is not None:
        full = get_charting(existing_id, grader, all_graders)
        if full is not None:
            return full
    return {
        "charting_id": None,
        "charted_position": pos,
        "grader": grader,
        "film_player_id": film_player_id,
        "player_ref": prospect["player_ref"],
        "player_name": prospect.get("name"),
        "record_position": prospect.get("position"),
        "school": display_school(prospect.get("school")),
        "draft_class_year": prospect.get("draft_class_year"),
        "sleeper_id": prospect.get("sleeper_id"),
        "games": [],
        "games_charted": 0,
        "plays_charted": 0,
        "grades": compute_grades(pos, []),
        "traits": TRAITS[pos],
        "other_grader": other,
        "other_status": other_status,
        "compare": None,
    }


def _build_compare(cur, head: dict[str, Any], grader: str,
                   my_grades: dict[str, Any],
                   other: str) -> dict[str, Any] | None:
    ch = _find_charting(cur, int(head["film_player_id"]),
                        head["charted_position"], other)
    if not ch:
        return None
    their_marks = _marks_for_charting(cur, int(ch["id"]))
    their_grades = compute_grades(head["charted_position"], their_marks)
    mine = {t["trait"]: t for t in my_grades["traits"]}
    theirs = {t["trait"]: t for t in their_grades["traits"]}
    rows = []
    for trait in TRAITS[head["charted_position"]]:
        mg = mine.get(trait, {}).get("grade")
        tg = theirs.get(trait, {}).get("grade")
        delta = (round(mg - tg, 2) if mg is not None and tg is not None
                 else None)
        rows.append({"trait": trait, "mine": mg, "theirs": tg,
                     "delta": delta})
    my_film = my_grades.get("film_grade")
    their_film = their_grades.get("film_grade")
    film_delta = (round(my_film - their_film, 2)
                  if my_film is not None and their_film is not None else None)
    return {"other_grader": other, "traits": rows,
            "my_film_grade": my_film, "their_film_grade": their_film,
            "film_delta": film_delta}


def list_charted(grader: str,
                 all_graders: list[str] | None = None) -> list[dict[str, Any]]:
    """The hub rows for one grader: their own numbers, plus the other
    grader's bare status per player (never their numbers).

    Batched: heads in one join, game counts in one grouped read, all
    marks in one joined read, the other grader's statuses from one
    more pair of reads — a constant number of queries however many
    chartings the grader owns (the per-charting loop this replaces
    ran ~7 queries per charting on every hub load).

    The list is work, not visits: a charting with no game yet is an
    opened player, not a scouted one, and stays off the list until
    its first game lands.
    """
    other = _other_grader(grader, all_graders or [])
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id AS charting_id, c.charted_position, c.grader,
                       p.id AS film_player_id, p.player_ref, p.player_name,
                       p.record_position, p.school, p.draft_class_year,
                       p.sleeper_id
                FROM film_chartings c
                JOIN film_players p ON p.id = c.film_player_id
                WHERE c.grader = %s
                ORDER BY c.updated_at DESC, c.id DESC
                """, (grader,))
            heads = [_row(r) for r in cur.fetchall()]
            if not heads:
                return []
            counts = _game_counts(
                cur, [int(h["charting_id"]) for h in heads])
            heads = [h for h in heads
                     if counts.get(int(h["charting_id"]), (0, 0))[0] > 0]
            if not heads:
                return []
            marks = _marks_by_charting(
                cur, [int(h["charting_id"]) for h in heads])
            other_counts: dict[tuple[int, str], tuple[int, int]] = {}
            if other:
                cur.execute(
                    "SELECT id, film_player_id, charted_position, grader "
                    "FROM film_chartings WHERE film_player_id = ANY(%s)",
                    ([int(h["film_player_id"]) for h in heads],))
                other_ids: dict[tuple[int, str], int] = {}
                for r in cur.fetchall():
                    d = _row(r)
                    if d.get("grader") == other:
                        other_ids[(int(d["film_player_id"]),
                                   d["charted_position"])] = int(d["id"])
                if other_ids:
                    oc = _game_counts(cur, list(other_ids.values()))
                    other_counts = {k: oc.get(v, (0, 0))
                                    for k, v in other_ids.items()}
            out = []
            for head in heads:
                cid = int(head["charting_id"])
                n, done = counts.get(cid, (0, 0))
                grades = compute_grades(head["charted_position"],
                                        marks.get(cid, []))
                on, odone = other_counts.get(
                    (int(head["film_player_id"]),
                     head["charted_position"]), (0, 0))
                out.append({
                    "charting_id": cid,
                    "player_ref": head["player_ref"],
                    "name": head["player_name"],
                    "position": head["record_position"],
                    "charted_position": head["charted_position"],
                    "school": display_school(head["school"]),
                    "draft_class_year": head["draft_class_year"],
                    "games_charted": n,
                    "plays_charted": len(marks.get(cid, [])),
                    "film_grade": grades["film_grade"],
                    "film_band": grades["film_band"],
                    "qualifying_count": grades["qualifying_count"],
                    "trait_count": grades["trait_count"],
                    "my_status": _status_from_counts(n, done),
                    "other_grader": other,
                    "other_status": (_status_from_counts(on, odone)
                                     if other else None),
                })
    return out


# ── Blind Pilot ──────────────────────────────────────────────────────────────
#
# The approved pilot set lives in film_pilot_players (migration 076);
# rows carry candidate identity only, and each row's player_ref is
# resolved at serve time by EXACT name + draft class + position against
# the same live/archive records the picker uses — never fuzzy-matched,
# never invented. An entry that does not resolve to exactly one record
# is served unresolved and cannot be charted.
#
# Pilot state is the single film_pilot_state row (default: active).
# While active, creating a charting or adding a game for a non-pilot
# player is rejected server-side for every grader, owner included.
# Existing chartings are untouched: they stay readable, only new
# charting is blocked. Marking the pilot complete only unlocks
# charting — it touches no prospect model, grade, or gate panel.

def _pilot_state_from(cur) -> dict[str, Any]:
    cur.execute(
        "SELECT is_complete, completed_by, completed_at "
        "FROM film_pilot_state WHERE id = 1")
    d = _row(cur.fetchone())
    if not d:
        return {"is_complete": False, "completed_by": None,
                "completed_at": None}
    return {"is_complete": bool(d.get("is_complete")),
            "completed_by": d.get("completed_by"),
            "completed_at": d.get("completed_at")}


def get_pilot_state() -> dict[str, Any]:
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                state = _pilot_state_from(cur)
    except Exception:
        log.exception("[film-room] pilot state unreadable; assuming active")
        state = {"is_complete": False, "completed_by": None,
                 "completed_at": None}
    completed_at = state.get("completed_at")
    return {"is_complete": state["is_complete"],
            "active": not state["is_complete"],
            "completed_by": state.get("completed_by"),
            "completed_at": (completed_at.isoformat()
                             if completed_at else None)}


def set_pilot_complete(grader: str, complete: bool) -> dict[str, Any]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO film_pilot_state
                    (id, is_complete, completed_by, completed_at, updated_at)
                VALUES (1, %s, %s, CASE WHEN %s THEN now() ELSE NULL END,
                        now())
                ON CONFLICT (id) DO UPDATE
                    SET is_complete = EXCLUDED.is_complete,
                        completed_by = EXCLUDED.completed_by,
                        completed_at = EXCLUDED.completed_at,
                        updated_at = now()
                """,
                (complete, grader if complete else None, complete))
    return get_pilot_state()


def _pilot_entries(cur) -> list[dict[str, Any]]:
    cur.execute(
        "SELECT player_name, draft_class_year, position, school "
        "FROM film_pilot_players ORDER BY sort_order ASC, player_name ASC")
    return [_row(r) for r in cur.fetchall()]


def _live_prospect(d: dict[str, Any]) -> dict[str, Any]:
    return {"player_ref": d.get("player_id"),
            "prospect_player_id": d.get("player_id"),
            "archive_id": None, "sleeper_id": d.get("sleeper_id"),
            "name": d.get("name"), "position": d.get("position"),
            "school": display_school(d.get("school")),
            "draft_class_year": d.get("draft_class_year"),
            "source": "live"}


def _archive_prospect(d: dict[str, Any]) -> dict[str, Any]:
    return {"player_ref": f"ARCHIVE_{d.get('id')}",
            "prospect_player_id": None, "archive_id": d.get("id"),
            "sleeper_id": d.get("sleeper_id"), "name": d.get("player_name"),
            "position": d.get("position"),
            "school": display_school(d.get("school")),
            "draft_class_year": d.get("draft_class_year"),
            "source": "archive"}


def _exact_match_map(cur, table: str, name_col: str,
                     entries: list[dict[str, Any]]) -> dict[tuple, list]:
    """{(name, year, position): [rows]} for the entries, in one read."""
    if not entries:
        return {}
    clauses = []
    params: list[Any] = []
    for e in entries:
        clauses.append(
            f"({name_col} = %s AND draft_class_year = %s "
            f"AND position = %s)")
        params.extend([e.get("player_name"), e.get("draft_class_year"),
                       e.get("position")])
    id_col = "player_id" if table == "rookie_prospects" else "id"
    cur.execute(
        f"SELECT {id_col}, {name_col}, position, school, "
        f"draft_class_year, sleeper_id FROM {table} WHERE "
        + " OR ".join(clauses), tuple(params))
    out: dict[tuple, list] = {}
    for r in cur.fetchall():
        d = _row(r)
        key = (d.get(name_col), d.get("draft_class_year"),
               d.get("position"))
        out.setdefault(key, []).append(d)
    return out


def _resolve_pilot_entries(cur,
                           entries: list[dict[str, Any]]
                           ) -> list[dict[str, Any] | None]:
    """Every entry's prospect record (or None), resolved in two reads:
    one batched exact match against live, then one against the
    archive for whatever live did not settle. Semantics are the
    per-entry ones: exactly one live match wins, more than one is
    unresolved, zero falls through to the archive, which must match
    exactly one."""
    live = _exact_match_map(cur, "rookie_prospects", "name", entries)
    resolved: list[dict[str, Any] | None] = [None] * len(entries)
    pending: list[int] = []
    for i, e in enumerate(entries):
        key = (e.get("player_name"), e.get("draft_class_year"),
               e.get("position"))
        rows = live.get(key, [])
        if len(rows) == 1:
            resolved[i] = _live_prospect(rows[0])
        elif not rows:
            pending.append(i)
    if pending:
        arch = _exact_match_map(cur, "prospect_class_archive",
                                "player_name",
                                [entries[i] for i in pending])
        for i in pending:
            e = entries[i]
            key = (e.get("player_name"), e.get("draft_class_year"),
                   e.get("position"))
            rows = arch.get(key, [])
            if len(rows) == 1:
                resolved[i] = _archive_prospect(rows[0])
    return resolved


def _pilot_resolved_refs(cur) -> set[str]:
    entries = _pilot_entries(cur)
    return {p["player_ref"]
            for p in _resolve_pilot_entries(cur, entries) if p}


#: Resolved pilot refs, cached by the seed rows' own content. The
#: resolution is ~2 queries per entry (live, then archive), and the
#: gate runs on every charting/game creation, so re-resolving the
#: whole set per POST made every Add Game pay it. The pilot state
#: and the seed list are still read on every gate call (two cheap
#: reads), so completing or reopening the pilot binds immediately;
#: only the resolution is cached, and it re-runs only if the seed
#: itself changes.
_pilot_refs_cache: dict[tuple, set[str]] = {}


def _pilot_gate() -> tuple[bool, set[str]]:
    """(pilot active, resolved pilot refs). Unreadable pilot tables
    never block charting (the pre-pilot behavior), but once migration
    076 is applied the gate binds."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                if _pilot_state_from(cur)["is_complete"]:
                    return (False, set())
                entries = _pilot_entries(cur)
                key = tuple(
                    (e.get("player_name"), e.get("draft_class_year"),
                     e.get("position")) for e in entries)
                refs = _pilot_refs_cache.get(key)
                if refs is None:
                    refs = {p["player_ref"] for p in
                            _resolve_pilot_entries(cur, entries) if p}
                    _pilot_refs_cache.clear()
                    _pilot_refs_cache[key] = refs
                return (True, refs)
    except Exception:
        log.exception("[film-room] pilot gate check failed; not blocking")
        return (False, set())


def _charting_exists(player_ref: str, position: str, grader: str) -> bool:
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT c.id FROM film_chartings c "
                    "JOIN film_players p ON p.id = c.film_player_id "
                    "WHERE p.player_ref = %s AND c.charted_position = %s "
                    "AND c.grader = %s", (player_ref, position, grader))
                return cur.fetchone() is not None
    except Exception:
        return False


def list_pilot(grader: str,
               all_graders: list[str] | None = None) -> dict[str, Any]:
    """The Blind Pilot section payload: the seeded set with the
    viewer's own progress, and the other grader's status as a word
    only — the same _status_for definition Compare unlock uses.

    Batched like list_charted: resolution in two reads, film players
    in one, chartings in one, game counts in one grouped read, the
    viewer's marks in one joined read (the per-entry loop this
    replaces ran up to ~9 queries for each of the 51 entries on
    every hub load)."""
    other = _other_grader(grader, all_graders or [])
    with get_conn() as conn:
        with conn.cursor() as cur:
            state = _pilot_state_from(cur)
            entries = _pilot_entries(cur)
            prospects = _resolve_pilot_entries(cur, entries)
            refs = [p["player_ref"] for p in prospects if p]
            player_ids: dict[str, int] = {}
            if refs:
                cur.execute(
                    "SELECT id, player_ref FROM film_players "
                    "WHERE player_ref = ANY(%s)", (refs,))
                for r in cur.fetchall():
                    d = _row(r)
                    player_ids[d["player_ref"]] = int(d["id"])
            chartings: dict[tuple[int, str, str], int] = {}
            if player_ids:
                cur.execute(
                    "SELECT id, film_player_id, charted_position, grader "
                    "FROM film_chartings WHERE film_player_id = ANY(%s)",
                    (list(player_ids.values()),))
                for r in cur.fetchall():
                    d = _row(r)
                    chartings[(int(d["film_player_id"]),
                               d["charted_position"],
                               d["grader"])] = int(d["id"])
            counts = _game_counts(cur, list(chartings.values()))
            marks = _marks_by_charting(
                cur, [cid for (pid, pos, g), cid in chartings.items()
                      if g == grader])
            rows = []
            for entry, prospect in zip(entries, prospects):
                pos = entry.get("position")
                row = {
                    "name": entry.get("player_name"),
                    "position": pos,
                    "school": display_school(entry.get("school")),
                    "draft_class_year": entry.get("draft_class_year"),
                    "resolved": prospect is not None,
                    "player_ref": (prospect["player_ref"]
                                   if prospect else None),
                    "games_charted": 0, "plays_charted": 0,
                    "film_grade": None,
                    "my_status": "Not started",
                    "other_grader": other,
                    "other_status": ("Not started" if other else None),
                }
                if prospect:
                    pid = player_ids.get(prospect["player_ref"])
                    if pid is not None:
                        my_cid = chartings.get((pid, pos, grader))
                        if my_cid is not None:
                            n, done = counts.get(my_cid, (0, 0))
                            row["my_status"] = _status_from_counts(n, done)
                            row["games_charted"] = n
                            row["plays_charted"] = len(
                                marks.get(my_cid, []))
                            row["film_grade"] = compute_grades(
                                pos, marks.get(my_cid, []))["film_grade"]
                        if other:
                            o_cid = chartings.get((pid, pos, other))
                            on, odone = (counts.get(o_cid, (0, 0))
                                         if o_cid is not None else (0, 0))
                            row["other_status"] = _status_from_counts(
                                on, odone)
                rows.append(row)
    completed_at = state.get("completed_at")
    return {"is_complete": state["is_complete"],
            "active": not state["is_complete"],
            "completed_by": state.get("completed_by"),
            "completed_at": (completed_at.isoformat()
                             if completed_at else None),
            "player_count": len(rows),
            "resolved_count": sum(1 for r in rows if r["resolved"]),
            "players": rows}


# ── Game / play mutations (ownership + complete-lock enforced) ───────────────

def _game_state(cur, game_id: int) -> dict[str, Any] | None:
    cur.execute(
        "SELECT g.id, g.charting_id, g.is_complete, c.grader, "
        "c.charted_position FROM film_games g "
        "JOIN film_chartings c ON c.id = g.charting_id WHERE g.id = %s",
        (game_id,))
    row = _row(cur.fetchone())
    return row or None


def _play_state(cur, play_id: int) -> dict[str, Any] | None:
    cur.execute(
        "SELECT pl.id, pl.game_id, g.is_complete, c.grader, "
        "c.charted_position FROM film_plays pl "
        "JOIN film_games g ON g.id = pl.game_id "
        "JOIN film_chartings c ON c.id = g.charting_id WHERE pl.id = %s",
        (play_id,))
    row = _row(cur.fetchone())
    return row or None


def _require_game(cur, game_id: int, grader: str,
                  mutable: bool) -> dict[str, Any]:
    state = _game_state(cur, game_id)
    if not state or state.get("grader") != grader:
        raise NotOwnerError("game not found for this grader")
    if mutable and state.get("is_complete"):
        raise GameLockedError("game is complete; reopen it to edit")
    return state


def create_game(charting_id: int, grader: str, opponent: str,
                game_date: str | None, film_source: str) -> dict[str, Any]:
    if film_source and film_source not in FILM_SOURCES:
        raise ValueError("unknown film source")
    with get_conn() as conn:
        with conn.cursor() as cur:
            head = _charting_head(cur, charting_id)
            if not head or head.get("grader") != grader:
                raise NotOwnerError("charting not found for this grader")
            # The pilot gate reads the ref off the head just fetched
            # (it used to pay a separate connection + lookup for it).
            pilot_active, pilot_refs = _pilot_gate()
            if pilot_active and head.get("player_ref") not in pilot_refs:
                raise PilotGateError(
                    "Blind Pilot is active: only pilot players can be "
                    "charted")
            cur.execute(
                "INSERT INTO film_games (charting_id, opponent, game_date, "
                "film_source) VALUES (%s, %s, %s, %s) RETURNING id",
                (charting_id, (opponent or "").strip(), game_date or None,
                 film_source or ""))
            gid = _row(cur.fetchone()).get("id")
            # A new game starts with one blank play row already in
            # the grid (the same row the Add row control creates), so
            # charting begins immediately — no empty grid, no extra
            # tap to start.
            cur.execute(
                "INSERT INTO film_plays (game_id, play_number, situation) "
                "VALUES (%s, %s, 'Standard') RETURNING id", (gid, 1))
            pid = _row(cur.fetchone()).get("id")
            cur.execute(
                "UPDATE film_chartings SET updated_at = now() WHERE id = %s",
                (charting_id,))
    starter = {"id": pid, "game_id": gid, "play_number": 1, "down": None,
               "distance": "", "situation": "Standard", "play_result": "",
               "marks": {}, "notes": ""}
    return {"id": gid, "charting_id": charting_id,
            "opponent": (opponent or "").strip(), "game_date": game_date,
            "film_source": film_source or "", "is_complete": False,
            "last_edited": None, "plays": [starter]}


def update_game(game_id: int, grader: str,
                fields: dict[str, Any]) -> bool:
    sets, vals = [], []
    for col in ("opponent", "game_date", "film_source"):
        if col in fields:
            if col == "film_source" and fields[col] \
                    and fields[col] not in FILM_SOURCES:
                raise ValueError("unknown film source")
            sets.append(f"{col} = %s")
            vals.append(fields[col] or None if col == "game_date"
                        else (fields[col] or ""))
    if not sets:
        return True
    sets.append("updated_at = now()")
    vals.append(game_id)
    with get_conn() as conn:
        with conn.cursor() as cur:
            _require_game(cur, game_id, grader, mutable=True)
            cur.execute(f"UPDATE film_games SET {', '.join(sets)} WHERE id = %s",
                        tuple(vals))
            return cur.rowcount > 0


def set_game_complete(game_id: int, grader: str, complete: bool) -> dict[str, Any]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            _require_game(cur, game_id, grader, mutable=False)
            cur.execute(
                "UPDATE film_games SET is_complete = %s, updated_at = now() "
                "WHERE id = %s RETURNING updated_at", (complete, game_id))
            row = _row(cur.fetchone())
    return {"id": game_id, "is_complete": complete,
            "last_edited": (row["updated_at"].isoformat()
                            if row and row.get("updated_at") else None)}


def delete_game(game_id: int, grader: str) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            _require_game(cur, game_id, grader, mutable=True)
            cur.execute("DELETE FROM film_games WHERE id = %s", (game_id,))
            return cur.rowcount > 0


def create_play(game_id: int, grader: str) -> dict[str, Any]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            _require_game(cur, game_id, grader, mutable=True)
            cur.execute(
                "SELECT COALESCE(MAX(play_number), 0) + 1 AS n FROM film_plays "
                "WHERE game_id = %s", (game_id,))
            n = _row(cur.fetchone()).get("n") or 1
            cur.execute(
                "INSERT INTO film_plays (game_id, play_number, situation) "
                "VALUES (%s, %s, 'Standard') RETURNING id", (game_id, n))
            pid = _row(cur.fetchone()).get("id")
            cur.execute(
                "UPDATE film_games SET updated_at = now() WHERE id = %s",
                (game_id,))
    return {"id": pid, "game_id": game_id, "play_number": n,
            "down": None, "distance": "", "situation": "Standard",
            "play_result": "", "marks": {}, "notes": ""}


def update_play(play_id: int, grader: str,
                fields: dict[str, Any]) -> dict[str, Any] | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            state = _play_state(cur, play_id)
            if not state or state.get("grader") != grader:
                return None
            if state.get("is_complete"):
                raise GameLockedError("game is complete; reopen it to edit")
            pos = state["charted_position"]
            clean = validate_play_fields(
                pos, {k: fields[k] for k in
                      ("down", "distance", "situation", "play_result",
                       "notes") if k in fields})
            sets, vals = [], []
            for col in ("down", "distance", "situation", "play_result",
                        "notes"):
                if col in clean:
                    sets.append(f"{col} = %s")
                    vals.append(clean[col])
            if "marks" in fields:
                clean_marks = validate_marks(pos, fields["marks"])
                sets.append("marks = %s")
                vals.append(json.dumps(clean_marks))
            sets.append("updated_at = now()")
            vals.append(play_id)
            cur.execute(f"UPDATE film_plays SET {', '.join(sets)} WHERE id = %s",
                        tuple(vals))
            if cur.rowcount == 0:
                return None
            cur.execute(
                "UPDATE film_games SET updated_at = now() WHERE id = %s",
                (state["game_id"],))
            cur.execute(
                "SELECT id, game_id, play_number, down, distance, situation, "
                "play_result, marks, notes FROM film_plays WHERE id = %s",
                (play_id,))
            d = _row(cur.fetchone())
            d["marks"] = _marks_of(d)
            return d


def delete_play(play_id: int, grader: str) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            state = _play_state(cur, play_id)
            if not state or state.get("grader") != grader:
                return False
            if state.get("is_complete"):
                raise GameLockedError("game is complete; reopen it to edit")
            cur.execute("DELETE FROM film_plays WHERE id = %s", (play_id,))
            return cur.rowcount > 0
