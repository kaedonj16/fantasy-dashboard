"""Film Room service: prospect film charting storage + grade math.

Data-entry support for routes/film_room_bp.py (Prospect Scouting in the
admin portal). The structure belongs to the player, the rating belongs
to the scout (migration 080): games and play rows (opponent, date,
down, distance, play type, context, result) are SHARED per
(player, charted position) across all scouts, while trait marks
and notes are stored per (play, grader) in film_play_marks and
never cross over — no scout
ever sees another's marks, notes, or grades, only a bare status word
per scout. Grades are computed here, on read, from the shared plays
plus the requesting grader's own marks — never stored, never merged
across graders. Per trait, across ALL shared games for a player at one
charted position: grade = clamp(5 + 2.5 * mean(mark), 0, 10) over the
non-blank marks; a trait needs >= 25 charted plays before a grade is
shown. The overall Film grade is the mean of the qualifying trait
grades.

Completion is per (game, grader) (film_game_completions): it locks
THAT grader's marks on the game until they reopen it, and it freezes
the game's structure for every scout while any completion stands.
Compare unlocks per scout pair: a grader sees a Compare against each
other scout who has also completed the player.
Completed games count toward grades exactly like open games.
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

# The old single Situation select mixed three axes into one pick
# (play type, field zone, clock); migration 084 split it in two.
# Every play carries one of each, either possibly blank. Fixed
# boundary: Goal line is inside the 5, Red zone is the 6 to the 20.
PLAY_TYPES: list[str] = [
    "Standard", "Play-action", "RPO", "Screen", "Deep shot",
    "Broken play",
]

PLAY_CONTEXTS: list[str] = [
    "Open field", "Red zone", "Goal line", "Two-minute",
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
DISTANCES: list[str] = [""] + ["Goal"] + [str(n) for n in range(1, 31)]


class GameLockedError(Exception):
    """A mutation was attempted against a lock: the editor's own
    completion locks their marks; any completion freezes structure."""


class OtherMarksError(Exception):
    """A delete was blocked because the OTHER grader has marks or
    notes on the play/game — their rating work is never destroyed."""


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
                   play_marks: list[dict[str, Any]],
                   play_axes: list[Any] | None = None
                   ) -> dict[str, Any]:
    """Grades for one charting from every play's marks dict.

    When play_axes is given (a list parallel to play_marks holding
    each play's (play_type, play_context) pair), every trait row
    also carries "play_types" and "play_contexts": the count of
    that trait's charted plays per value on each axis, in
    PLAY_TYPES / PLAY_CONTEXTS order, values with no charted plays
    omitted. It is display context for the grade, counted from the
    identical pool under the identical mark rules; a play whose
    stored value on an axis is blank or off-vocabulary counts
    toward the trait's plays but toward no value on that axis.
    Callers that do not pass it get rows exactly as before.
    """
    traits = TRAITS.get((charted_position or "").upper(), [])
    by_trait: dict[str, list[int]] = {t: [] for t in traits}
    by_trait_type: dict[str, dict[str, int]] = {t: {} for t in traits}
    by_trait_ctx: dict[str, dict[str, int]] = {t: {} for t in traits}
    for idx, marks in enumerate(play_marks):
        if not isinstance(marks, dict):
            continue
        ptype = pctx = None
        if play_axes is not None and idx < len(play_axes):
            pair = play_axes[idx]
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                if pair[0] in PLAY_TYPES:
                    ptype = pair[0]
                if pair[1] in PLAY_CONTEXTS:
                    pctx = pair[1]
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
                if ptype is not None:
                    by_trait_type[trait][ptype] = \
                        by_trait_type[trait].get(ptype, 0) + 1
                if pctx is not None:
                    by_trait_ctx[trait][pctx] = \
                        by_trait_ctx[trait].get(pctx, 0) + 1
    trait_rows = []
    qualifying_grades: list[float] = []
    closest_trait: str | None = None
    closest_remaining: int | None = None
    for trait in traits:
        row = trait_grade(by_trait[trait])
        row = {"trait": trait, **row}
        if play_axes is not None:
            row["play_types"] = [
                {"play_type": t, "count": by_trait_type[trait][t]}
                for t in PLAY_TYPES if by_trait_type[trait].get(t)]
            row["play_contexts"] = [
                {"play_context": c, "count": by_trait_ctx[trait][c]}
                for c in PLAY_CONTEXTS if by_trait_ctx[trait].get(c)]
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
    if "play_type" in fields:
        v = str(fields["play_type"] or "")
        if v and v not in PLAY_TYPES:
            raise ValueError("unknown play type")
        out["play_type"] = v
    if "play_context" in fields:
        v = str(fields["play_context"] or "")
        if v and v not in PLAY_CONTEXTS:
            raise ValueError("unknown play context")
        out["play_context"] = v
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


def _rollback_cursor(cur) -> None:
    """Roll back after a failed statement so a fallback read can run
    on the same connection (a failed statement aborts the Postgres
    transaction)."""
    conn = getattr(cur, "connection", None)
    if conn is not None:
        try:
            conn.rollback()
        except Exception:
            pass


def _games_payload_rows(cur, probes: list[tuple[int, str]]) -> list:
    """The cached /games payloads that can hold the wanted games.

    The store holds the cached CFBD /games responses (one payload
    per season, seeded by ingestion.ensure_cfbd_games_cache — the
    staged pipeline's Stage 0, with scripts/seed_cfbd_games_cache.py
    as the manual path; the persist store only ever holds endpoints
    something actually fetched, and no other pipeline path fetches
    /games).

    Primary read: each season's payload lives under the canonical
    store key ('/games|{"year":YYYY}', ingestion._cfbd_store_key),
    so the distinct seasons named by the probes fetch their
    payloads by exact key in one indexed lookup. That returns a
    superset of what the containment probes below return for those
    seasons, and the Python filter in get_schedule still decides
    identity by school key, so WHICH games serve is unchanged —
    only the cost. The probes cost ~0.8s EACH against the
    production store (measured 2026-12-09: 4 probes 2.1s, 12
    probes 6.6s, 36 probes 29.9s), and a multi-season,
    multi-school player needs 36+ of them, so the probe read had
    become the slow path it was meant to replace.

    Fallbacks, in order, so the result is never narrower than the
    historical behavior: if the exact-key read fails or finds
    nothing (key-format drift), the (season, team spelling)
    containment probes narrow the read server-side to payloads
    holding a game for one of the spellings in one of the seasons;
    probe spellings only need to OVERLAP the payload spellings,
    never to be the canonical form. If the probes also fail or
    find nothing, the unscoped read runs.

    Real CFBD /games payloads name the teams homeTeam / awayTeam
    (camelCase — verified against a captured live response); the
    snake_case spellings are probed too so older fixtures shaped
    like the parser's first assumption still resolve.
    """
    seasons = sorted({season for season, _spelling in probes})
    if seasons:
        keys = ["/games|" + json.dumps({"year": season},
                                       sort_keys=True,
                                       separators=(",", ":"))
                for season in seasons]
        try:
            cur.execute(
                "SELECT response FROM cfbd_response_cache "
                "WHERE cache_key = ANY(%s)",
                (keys,))
            rows = cur.fetchall()
            if rows:
                return rows
        except Exception:
            log.warning("[film-room] exact-key schedule read failed; "
                        "falling back to the containment probes",
                        exc_info=True)
            _rollback_cursor(cur)
    clauses: list[str] = []
    params: list[str] = []
    for season, spelling in probes:
        for field in ("homeTeam", "home_team", "awayTeam", "away_team"):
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
            _rollback_cursor(cur)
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

    CFBD /games responses live in cfbd_response_cache under
    '/games|{...}' keys once something has fetched them through the
    pipeline's persistent store (ingestion.ensure_cfbd_games_cache
    does exactly that, one call per season — the staged pipeline
    runs it as Stage 0 and scripts/seed_cfbd_games_cache.py is the
    manual path; no other pipeline path fetches /games, so an
    unseeded store serves the fallback for every player). The
    payloads are the API's real shape — camelCase
    homeTeam / awayTeam / startDate, verified against a captured
    live response; the snake_case spellings are read too, for the
    fixtures the first build was shaped on. Those fields are
    everything the Add Game opponent select needs.

    Which (season, team) pairs are his comes from his stored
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
                            home = str(g.get("homeTeam")
                                       or g.get("home_team") or "").strip()
                            away = str(g.get("awayTeam")
                                       or g.get("away_team") or "").strip()
                            if _is_his(home, g_season):
                                opponent, is_home = away, True
                            elif _is_his(away, g_season):
                                opponent, is_home = home, False
                            else:
                                continue
                            date = str(g.get("startDate")
                                       or g.get("start_date") or "")[:10]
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


def _shared_games(cur, film_player_ids: list[int]) -> list[dict[str, Any]]:
    """Every shared game for the given players (all positions), in
    one read. Games belong to (player, charted position), not to a
    grader: both scouts see and build the same structure."""
    if not film_player_ids:
        return []
    cur.execute(
        "SELECT id, film_player_id, charted_position, opponent, "
        "game_date, film_source, added_by, updated_at "
        "FROM film_games WHERE film_player_id = ANY(%s) "
        "ORDER BY game_date NULLS LAST, id ASC", (list(film_player_ids),))
    return [_row(g) for g in cur.fetchall()]


def _shared_plays(cur, game_ids: list[int]) -> list[dict[str, Any]]:
    """Every shared play row (structure only) for the given games."""
    if not game_ids:
        return []
    cur.execute(
        "SELECT id, game_id, play_number, game_number, down, distance, "
        "play_type, play_context, play_result, added_by FROM film_plays "
        "WHERE game_id = ANY(%s) ORDER BY play_number ASC, id ASC",
        (list(game_ids),))
    return [_row(p) for p in cur.fetchall()]


def _shared_marks(cur, game_ids: list[int]) -> list[dict[str, Any]]:
    """Every per-scout rating row on plays of the given games:
    {play_id, game_id, grader, marks, notes}. Callers must only ever
    surface the REQUESTING grader's rows; the other grader's rows are
    read solely to compute their status word / Compare grades."""
    if not game_ids:
        return []
    cur.execute(
        "SELECT pm.play_id, pm.grader, pm.marks, pm.notes, pl.game_id "
        "FROM film_play_marks pm "
        "JOIN film_plays pl ON pl.id = pm.play_id "
        "WHERE pl.game_id = ANY(%s)", (list(game_ids),))
    out = []
    for r in cur.fetchall():
        d = _row(r)
        d["marks"] = _marks_of(d)
        out.append(d)
    return out


def _shared_completions(cur, game_ids: list[int]) -> dict[int, set[str]]:
    """game_id -> the graders who marked that game complete."""
    if not game_ids:
        return {}
    cur.execute(
        "SELECT game_id, grader FROM film_game_completions "
        "WHERE game_id = ANY(%s)", (list(game_ids),))
    out: dict[int, set[str]] = {}
    for r in cur.fetchall():
        d = _row(r)
        out.setdefault(int(d["game_id"]), set()).add(d["grader"])
    return out


def _scout_view(games: list[dict[str, Any]],
                plays: list[dict[str, Any]],
                marks: list[dict[str, Any]],
                completions: dict[int, set[str]],
                grader: str) -> dict[str, Any]:
    """One scout's standing over ONE (player, position) shared
    structure: their status word and their own work counts.

    The structure existing is not the scout's work: a player counts
    as scouted BY a scout only from that scout's own work — games
    they added, plays carrying their marks/notes, their completions.
    Complete means the scout has marked every shared game complete.
    """
    game_ids = [int(g["id"]) for g in games]
    done = sum(1 for gid in game_ids
               if grader in completions.get(gid, set()))
    my_play_ids = {int(m["play_id"]) for m in marks
                   if m.get("grader") == grader}
    play_game = {int(p["id"]): int(p["game_id"]) for p in plays}
    worked: set[int] = set()
    for g in games:
        gid = int(g["id"])
        if g.get("added_by") == grader or grader in completions.get(gid, set()):
            worked.add(gid)
    for pid in my_play_ids:
        if pid in play_game:
            worked.add(play_game[pid])
    if game_ids and done == len(game_ids):
        status = "Complete"
    elif worked or my_play_ids or done:
        status = "In progress"
    else:
        status = "Not started"
    return {"status": status, "games_worked": len(worked),
            "plays_worked": len(my_play_ids), "done": done,
            "total_games": len(game_ids)}


def _marks_list(marks: list[dict[str, Any]], grader: str) -> list[dict]:
    """The grader's own marks dicts, for compute_grades."""
    return [m["marks"] for m in marks if m.get("grader") == grader]


def _marks_and_axes(marks: list[dict[str, Any]], grader: str,
                    plays: list[dict[str, Any]]):
    """_marks_list with each play's (play_type, play_context) pair
    alongside, in the same order, for compute_grades' per-axis
    breakdown. The pool is identical: the grader's own rows only,
    so one scout's breakdown can never carry the other scout's
    marks."""
    axes_by_play = {int(p["id"]): (p.get("play_type"),
                                    p.get("play_context"))
                    for p in plays}
    rows = [m for m in marks if m.get("grader") == grader]
    return ([m["marks"] for m in rows],
            [axes_by_play.get(m.get("play_id")) for m in rows])


def _status_for(cur, film_player_id: int, position: str,
                grader: str) -> str:
    """One grader's bare status on a player: no numbers, ever."""
    games = [g for g in _shared_games(cur, [film_player_id])
             if g["charted_position"] == position]
    if not games:
        return "Not started"
    gids = [int(g["id"]) for g in games]
    view = _scout_view(games, _shared_plays(cur, gids),
                       _shared_marks(cur, gids),
                       _shared_completions(cur, gids), grader)
    return view["status"]


def _other_graders(grader: str, all_graders: list[str]) -> list[str]:
    """Every OTHER live identity, in registry order (owner first):
    the scouts whose bare status words and per-pair Compare this
    grader's payloads carry."""
    return [g for g in all_graders if g != grader]


def _others_payload(games, plays, marks, completions,
                    grader: str, others: list[str],
                    my_status: str, position: str,
                    my_grades: dict[str, Any]):
    """(others, compares) for one grader over one shared structure:
    each other scout's bare status word, and a Compare payload per
    other scout who is Complete on the player while this grader is
    too — Compare unlocks per pair, never globally."""
    others_out = []
    compares: dict[str, Any] = {}
    for other in others:
        view = _scout_view(games, plays, marks, completions, other)
        others_out.append({"grader": other, "status": view["status"]})
        if my_status == "Complete" and view["status"] == "Complete":
            compares[other] = _build_compare(
                position, my_grades, _marks_list(marks, other), other)
    return others_out, compares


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


def _assemble_charting(cur, film_player_id: int, position: str,
                       grader: str,
                       others: list[str]) -> dict[str, Any]:
    """The charting view over the SHARED structure for one grader:
    the shared games/plays, the grader's own marks/notes layered on,
    their grades, every other scout's bare status, and a Compare per
    scout pair that is both-Complete. The other scouts' marks are
    read only to compute their status words and, once a pair
    unlocks, that pair's Compare — they are never placed in the
    payload."""
    games = [g for g in _shared_games(cur, [film_player_id])
             if g["charted_position"] == position]
    gids = [int(g["id"]) for g in games]
    plays = _shared_plays(cur, gids)
    marks = _shared_marks(cur, gids)
    completions = _shared_completions(cur, gids)
    plays_by_game: dict[int, list[dict[str, Any]]] = {}
    for p in plays:
        plays_by_game.setdefault(int(p["game_id"]), []).append(p)
    mine_by_play = {int(m["play_id"]): m for m in marks
                    if m.get("grader") == grader}
    out_games = []
    total_plays = 0
    for gd in games:
        gid = int(gd["id"])
        plist = []
        for pd in plays_by_game.get(gid, []):
            mine = mine_by_play.get(int(pd["id"]))
            plist.append({
                "id": pd["id"], "play_number": pd["play_number"],
                "game_number": pd.get("game_number"),
                "down": pd["down"], "distance": pd["distance"],
                "play_type": pd.get("play_type") or "",
                "play_context": pd.get("play_context") or "",
                "play_result": pd["play_result"],
                "added_by": pd.get("added_by"),
                "marks": mine["marks"] if mine else {},
                "notes": mine["notes"] if mine else "",
            })
        total_plays += len(plist)
        out_games.append({
            "id": gid, "opponent": gd["opponent"],
            "game_date": (gd["game_date"].isoformat()
                          if gd.get("game_date") else None),
            "film_source": gd["film_source"],
            "is_complete": grader in completions.get(gid, set()),
            "structure_frozen": bool(completions.get(gid)),
            "added_by": gd.get("added_by"),
            "last_edited": (gd["updated_at"].isoformat()
                            if gd.get("updated_at") else None),
            "plays": plist,
        })
    grades = compute_grades(
        position, *_marks_and_axes(marks, grader, plays))
    my_view = _scout_view(games, plays, marks, completions, grader)
    others_out, compares = _others_payload(
        games, plays, marks, completions, grader, others,
        my_view["status"], position, grades)
    first = others[0] if others else None
    first_status = next((e["status"] for e in others_out
                         if e["grader"] == first), None)
    return {"games": out_games, "games_charted": len(out_games),
            "plays_charted": total_plays, "grades": grades,
            "other_grader": first, "other_status": first_status,
            "compare": compares.get(first) if first else None,
            "others": others_out, "compares": compares}


def get_charting(charting_id: int, grader: str,
                 all_graders: list[str] | None = None) -> dict[str, Any] | None:
    """One grader's full charting detail: the shared structure with
    their own rating layer, plus every other scout's bare status and
    (per pair, only when both are complete) the Compare payloads."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            head = _charting_head(cur, charting_id)
            if not head or head.get("grader") != grader:
                return None
            head = {**head,
                    "school": display_school(head.get("school"))}
            others = _other_graders(grader, all_graders or [])
            body = _assemble_charting(cur, int(head["film_player_id"]),
                                      head["charted_position"], grader,
                                      others)
    return {**head, **body,
            "traits": TRAITS[head["charted_position"]],
            "other_grader": body["other_grader"]}


def get_or_preview_charting(prospect: dict[str, Any],
                            charted_position: str, grader: str,
                            all_graders: list[str] | None = None
                            ) -> dict[str, Any]:
    """The charting view's payload for one prospect, WITHOUT creating
    anything: the grader's real charting when one exists, otherwise a
    transient preview (charting_id None) carrying the shared
    structure — the other scout's games and plays included — with
    the viewer's own (empty) rating layer and grades.

    Opening a player is not scouting them. The charting record comes
    into existence only at the first real work — get_or_create_
    charting, which the client calls when the first game is added —
    so a previewed player never lands on the Scouted players list and
    never moves a pilot status off "Not started".
    """
    pos = (charted_position or prospect.get("position") or "").upper()
    if pos not in TRAITS:
        raise ValueError(f"unsupported charted position: {pos}")
    others = _other_graders(grader, all_graders or [])
    existing_id: int | None = None
    film_player_id: int | None = None
    body: dict[str, Any] | None = None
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
                else:
                    # No charting of mine yet: the preview still
                    # shows the shared structure (the other scouts'
                    # games and plays) with my empty rating layer.
                    body = _assemble_charting(cur, film_player_id, pos,
                                              grader, others)
    if existing_id is not None:
        full = get_charting(existing_id, grader, all_graders)
        if full is not None:
            return full
    if body is None:
        body = {"games": [], "games_charted": 0, "plays_charted": 0,
                "grades": compute_grades(pos, []),
                "other_grader": others[0] if others else None,
                "other_status": ("Not started" if others else None),
                "compare": None,
                "others": [{"grader": o, "status": "Not started"}
                           for o in others],
                "compares": {}}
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
        **body,
        "traits": TRAITS[pos],
        "other_grader": body["other_grader"],
    }


def _build_compare(position: str, my_grades: dict[str, Any],
                   their_marks: list[dict[str, Any]],
                   other: str) -> dict[str, Any]:
    """Side-by-side trait grades over the SAME shared plays: mine
    from my marks, theirs from theirs. Served only when both scouts
    are Complete on the player (the caller enforces that)."""
    their_grades = compute_grades(position, their_marks)
    mine = {t["trait"]: t for t in my_grades["traits"]}
    theirs = {t["trait"]: t for t in their_grades["traits"]}
    rows = []
    for trait in TRAITS[position]:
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


def _shared_by_player(cur, film_player_ids: list[int]):
    """The shared structure for a set of players, grouped for per-
    scout views: {(player_id, position): (games, plays, marks,
    completions)}. Four batched reads however many players."""
    grouped: dict[tuple[int, str], tuple[list, list, list, dict]] = {}
    games = _shared_games(cur, film_player_ids)
    if not games:
        return grouped
    gids = [int(g["id"]) for g in games]
    plays = _shared_plays(cur, gids)
    marks = _shared_marks(cur, gids)
    completions = _shared_completions(cur, gids)
    plays_by_game: dict[int, list] = {}
    for p in plays:
        plays_by_game.setdefault(int(p["game_id"]), []).append(p)
    marks_by_game: dict[int, list] = {}
    for m in marks:
        marks_by_game.setdefault(int(m["game_id"]), []).append(m)
    for g in games:
        key = (int(g["film_player_id"]), g["charted_position"])
        slot = grouped.setdefault(key, ([], [], [], {}))
        slot[0].append(g)
        slot[1].extend(plays_by_game.get(int(g["id"]), []))
        slot[2].extend(marks_by_game.get(int(g["id"]), []))
        if int(g["id"]) in completions:
            slot[3][int(g["id"])] = completions[int(g["id"])]
    return grouped


def pooled_grades_by_scout(player_ref: str
                           ) -> dict[tuple[str, str], dict[str, Any]]:
    """Every scout's pooled trait grades for one player:
    {(charted_position, grader): compute_grades payload}.

    The prospect notes display layer reads this; the math is the
    Film Room's own (compute_grades over the shared structure plus
    that scout's marks, pooled across all the games at the
    position), never a reimplementation, and one scout's grades
    are computed from his marks alone, exactly as his charting
    view computes them. {} when the player has no film row or no
    games. Fail-soft {} on any store error: a public notes
    surface must never break on the film tables.
    """
    if not player_ref:
        return {}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM film_players WHERE player_ref = %s",
                    (player_ref,))
                fp = _row(cur.fetchone())
                if not fp:
                    return {}
                grouped = _shared_by_player(cur, [int(fp["id"])])
    except Exception:
        log.exception("[film-room] pooled grades read failed for %s",
                      player_ref)
        return {}
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (_pid, position), (_games, _plays, marks, _completions) \
            in grouped.items():
        for grader in sorted({m.get("grader") for m in marks
                              if m.get("grader")}):
            out[(position, grader)] = compute_grades(
                position, *_marks_and_axes(marks, grader, _plays))
    return out


def resolve_archive_player_ref(name: Any, draft_class_year: Any,
                               position: Any) -> str | None:
    """The film player_ref (ARCHIVE_<id>) for an archive record,
    resolved by the pilot resolution's exact-match rule: exactly
    one archive row carrying this (name, class, position) wins;
    zero or several resolve to None. The archive display id
    carries no table id, so the record's own stored identity is
    the join — never a fuzzy name search. Fail-soft None on any
    store error.
    """
    entry = {"player_name": name,
             "draft_class_year": draft_class_year,
             "position": position}
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                rows = _exact_match_map(
                    cur, "prospect_class_archive", "player_name",
                    [entry]).get((name, draft_class_year, position), [])
    except Exception:
        log.exception("[film-room] archive ref resolution failed")
        return None
    if len(rows) != 1:
        return None
    return f"ARCHIVE_{rows[0].get('id')}"


def list_charted(grader: str,
                 all_graders: list[str] | None = None) -> list[dict[str, Any]]:
    """The hub rows for one grader: their own numbers, plus every
    other scout's bare status per player (never their numbers).

    Batched: heads in one join, then the shared structure (games,
    plays, marks, completions) in four reads — a constant number of
    queries however many chartings the grader owns.

    The list is work, not visits, and the work is the grader's OWN:
    a player lists only when this grader has added a game, marked
    plays, or completed games on them. The other scouts' structure
    existing never puts a player on this list.
    """
    others = _other_graders(grader, all_graders or [])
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
            shared = _shared_by_player(
                cur, [int(h["film_player_id"]) for h in heads])
            out = []
            for head in heads:
                key = (int(head["film_player_id"]),
                       head["charted_position"])
                games, plays, marks, completions = shared.get(
                    key, ([], [], [], {}))
                view = _scout_view(games, plays, marks, completions,
                                   grader)
                if view["status"] == "Not started":
                    continue
                grades = compute_grades(head["charted_position"],
                                        _marks_list(marks, grader))
                others_out = [
                    {"grader": o,
                     "status": _scout_view(games, plays, marks,
                                           completions, o)["status"]}
                    for o in others]
                out.append({
                    "charting_id": int(head["charting_id"]),
                    "player_ref": head["player_ref"],
                    "name": head["player_name"],
                    "position": head["record_position"],
                    "charted_position": head["charted_position"],
                    "school": display_school(head["school"]),
                    "draft_class_year": head["draft_class_year"],
                    "games_charted": view["games_worked"],
                    "plays_charted": view["plays_worked"],
                    "film_grade": grades["film_grade"],
                    "film_band": grades["film_band"],
                    "qualifying_count": grades["qualifying_count"],
                    "trait_count": grades["trait_count"],
                    "my_status": view["status"],
                    "other_grader": others[0] if others else None,
                    "other_status": (others_out[0]["status"]
                                     if others_out else None),
                    "others": others_out,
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
    viewer's own progress, and every other scout's status as a word
    only — the same _status_for definition Compare unlock uses.

    Batched like list_charted: resolution in two reads, film players
    in one, chartings in one, game counts in one grouped read, the
    viewer's marks in one joined read (the per-entry loop this
    replaces ran up to ~9 queries for each of the 51 entries on
    every hub load)."""
    others = _other_graders(grader, all_graders or [])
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
            shared = _shared_by_player(cur, list(player_ids.values()))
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
                    "other_grader": others[0] if others else None,
                    "other_status": ("Not started" if others else None),
                    "others": [{"grader": o, "status": "Not started"}
                               for o in others],
                }
                if prospect:
                    pid = player_ids.get(prospect["player_ref"])
                    if pid is not None:
                        games, plays, marks, completions = shared.get(
                            (pid, pos), ([], [], [], {}))
                        view = _scout_view(games, plays, marks,
                                           completions, grader)
                        row["my_status"] = view["status"]
                        row["games_charted"] = view["games_worked"]
                        row["plays_charted"] = view["plays_worked"]
                        row["film_grade"] = compute_grades(
                            pos, _marks_list(marks, grader))["film_grade"]
                        if others:
                            row["others"] = [
                                {"grader": o,
                                 "status": _scout_view(
                                     games, plays, marks, completions,
                                     o)["status"]}
                                for o in others]
                            row["other_status"] = row["others"][0][
                                "status"]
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


# ── Game / play mutations (shared structure, per-scout locks) ────────────────
#
# Either scout may add games/plays at any time (the pilot gate still
# binds game creation). Two locks guard the rest:
#   * Structure freeze: while ANY scout's completion stands on a
#     game, its structure (game fields, play down/distance/type/
#     context/result, deletes) is frozen for both; the completing scout's
#     reopen unfreezes it (when no other completion stands).
#   * Marks lock: a scout's own completion locks only THEIR marks
#     and notes on that game; the other scout rates on regardless.
# Deletes are additionally blocked when the OTHER scout has marks or
# notes on the play/game — one scout's rating work is never destroyed
# by the other's delete.

def _game_state(cur, game_id: int) -> dict[str, Any] | None:
    cur.execute(
        "SELECT g.id, g.film_player_id, g.charted_position, g.added_by, "
        "g.opponent, fp.player_ref FROM film_games g "
        "JOIN film_players fp ON fp.id = g.film_player_id "
        "WHERE g.id = %s", (game_id,))
    row = _row(cur.fetchone())
    return row or None


def _play_state(cur, play_id: int) -> dict[str, Any] | None:
    cur.execute(
        "SELECT pl.id, pl.game_id, pl.play_number, pl.game_number, "
        "pl.down, pl.distance, "
        "pl.play_type, pl.play_context, pl.play_result, pl.added_by, "
        "g.film_player_id, g.charted_position FROM film_plays pl "
        "JOIN film_games g ON g.id = pl.game_id WHERE pl.id = %s",
        (play_id,))
    row = _row(cur.fetchone())
    return row or None


# ── The game-number anchor (migration 082) ──────────────────────
#
# Every play carries its GAME NUMBER: the offense's play number in
# the game's real sequence. Scouts chart only the plays the player
# is in, so add order is NOT game order — without the anchor, the
# second scout cannot see which game plays the first scout skipped.
# The grid displays game numbers and renders the holes between them
# as "not charted" lines. play_number stays the dense serving
# order; every mutator below maintains the invariant that the two
# orders agree, so reads keep sorting by play_number.

def _game_plays(cur, game_id: int) -> list[dict[str, Any]]:
    """(id, play_number, game_number) for one game's plays, in
    serving order."""
    cur.execute(
        "SELECT id, play_number, game_number FROM film_plays "
        "WHERE game_id = %s ORDER BY play_number ASC, id ASC",
        (game_id,))
    return [_row(r) for r in cur.fetchall()]


def _eff_number(play: dict[str, Any]) -> int:
    """A play's game number, falling back to its play_number for a
    legacy row the 082 backfill somehow missed."""
    gn = play.get("game_number")
    return int(gn) if gn is not None else int(play.get("play_number") or 0)


def _validate_game_number(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("game number must be a positive whole number")
    return value


def _resequence_play_numbers(cur, game_id: int) -> list[dict[str, Any]]:
    """Rewrite play_number as the dense rank of the game-number
    order, and return the game's plays in that order with their
    fresh play_numbers. Called after any write that can move a play
    within the game-number sequence (insert into a gap, renumber)."""
    rows = _game_plays(cur, game_id)
    rows.sort(key=lambda p: (_eff_number(p), int(p["play_number"]),
                             int(p["id"])))
    out = []
    for rank, p in enumerate(rows, start=1):
        if int(p["play_number"]) != rank:
            cur.execute(
                "UPDATE film_plays SET play_number = %s, "
                "updated_at = now() WHERE id = %s", (rank, p["id"]))
        out.append({**p, "play_number": rank})
    return out


def _game_completions(cur, game_id: int) -> set[str]:
    return _shared_completions(cur, [game_id]).get(game_id, set())


def _require_structure_open(cur, game_id: int) -> None:
    if _game_completions(cur, game_id):
        raise GameLockedError(
            "a completed game locks its structure; reopen it to edit")


def _my_marks_row(cur, play_id: int, grader: str) -> dict[str, Any] | None:
    cur.execute(
        "SELECT marks, notes FROM film_play_marks "
        "WHERE play_id = %s AND grader = %s", (play_id, grader))
    d = _row(cur.fetchone())
    if not d:
        return None
    return {"marks": _marks_of(d), "notes": d.get("notes") or ""}


def _other_has_marks(cur, play_ids: list[int], grader: str) -> bool:
    """True when a grader OTHER than `grader` has marks or notes on
    any of the given plays."""
    if not play_ids:
        return False
    cur.execute(
        "SELECT play_id, grader, marks, notes FROM film_play_marks "
        "WHERE play_id = ANY(%s) AND grader <> %s",
        (list(play_ids), grader))
    for r in cur.fetchall():
        d = _row(r)
        if _marks_of(d) or (d.get("notes") or "").strip():
            return True
    return False


def _ensure_charting(cur, film_player_id: int, position: str,
                     grader: str) -> None:
    """Make the grader's charting (engagement) row exist, so their
    work lists on the hub. A NEW charting is still pilot-gated,
    exactly as get_or_create_charting gates it; an existing one is
    left alone. Called when a grader's own work lands (marks,
    completion) on structure they did not open first."""
    if _find_charting(cur, film_player_id, position, grader):
        return
    cur.execute("SELECT player_ref FROM film_players WHERE id = %s",
                (film_player_id,))
    ref_row = _row(cur.fetchone())
    pilot_active, pilot_refs = _pilot_gate()
    if pilot_active and (not ref_row
                         or ref_row.get("player_ref") not in pilot_refs):
        raise PilotGateError(
            "Blind Pilot is active: only pilot players can be charted")
    cur.execute(
        """
        INSERT INTO film_chartings (film_player_id, charted_position, grader)
        VALUES (%s, %s, %s)
        ON CONFLICT (film_player_id, charted_position, grader) DO NOTHING
        """, (film_player_id, position, grader))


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
                "INSERT INTO film_games (film_player_id, charted_position, "
                "added_by, opponent, game_date, film_source) "
                "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (int(head["film_player_id"]), head["charted_position"],
                 grader, (opponent or "").strip(), game_date or None,
                 film_source or ""))
            gid = _row(cur.fetchone()).get("id")
            # A new game starts with one blank play row already in
            # the grid (the same row the Add play control creates), so
            # charting begins immediately — no empty grid, no extra
            # tap to start. A new game has no preceding play, so the
            # starter's Type and Context start blank (no
            # carry-forward source).
            cur.execute(
                "INSERT INTO film_plays (game_id, play_number, "
                "game_number, play_type, play_context, added_by) "
                "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (gid, 1, 1, "", "", grader))
            pid = _row(cur.fetchone()).get("id")
            cur.execute(
                "UPDATE film_chartings SET updated_at = now() WHERE id = %s",
                (charting_id,))
    starter = {"id": pid, "game_id": gid, "play_number": 1,
               "game_number": 1, "down": None,
               "distance": "", "play_type": "", "play_context": "",
               "play_result": "",
               "added_by": grader, "marks": {}, "notes": ""}
    return {"id": gid, "charting_id": charting_id,
            "opponent": (opponent or "").strip(), "game_date": game_date,
            "film_source": film_source or "", "is_complete": False,
            "structure_frozen": False, "added_by": grader,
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
            if not _game_state(cur, game_id):
                raise NotOwnerError("game not found")
            _require_structure_open(cur, game_id)
            cur.execute(f"UPDATE film_games SET {', '.join(sets)} WHERE id = %s",
                        tuple(vals))
            return cur.rowcount > 0


def set_game_complete(game_id: int, grader: str, complete: bool) -> dict[str, Any]:
    """Mark/unmark the CALLER's completion on a game. It locks the
    caller's marks and freezes the structure while it stands; it
    never touches the other scout's completion."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            state = _game_state(cur, game_id)
            if not state:
                raise NotOwnerError("game not found")
            if complete:
                _ensure_charting(cur, int(state["film_player_id"]),
                                 state["charted_position"], grader)
                cur.execute(
                    "INSERT INTO film_game_completions (game_id, grader) "
                    "VALUES (%s, %s) ON CONFLICT DO NOTHING",
                    (game_id, grader))
            else:
                cur.execute(
                    "DELETE FROM film_game_completions "
                    "WHERE game_id = %s AND grader = %s",
                    (game_id, grader))
            cur.execute(
                "UPDATE film_games SET updated_at = now() WHERE id = %s "
                "RETURNING updated_at", (game_id,))
            row = _row(cur.fetchone())
    return {"id": game_id, "is_complete": complete,
            "last_edited": (row["updated_at"].isoformat()
                            if row and row.get("updated_at") else None)}


def delete_game(game_id: int, grader: str) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            if not _game_state(cur, game_id):
                raise NotOwnerError("game not found")
            _require_structure_open(cur, game_id)
            cur.execute("SELECT id FROM film_plays WHERE game_id = %s",
                        (game_id,))
            play_ids = [int(_row(r)["id"]) for r in cur.fetchall()]
            if _other_has_marks(cur, play_ids, grader):
                raise OtherMarksError(
                    "The other scout has marks on this game")
            cur.execute("DELETE FROM film_games WHERE id = %s", (game_id,))
            return cur.rowcount > 0


def create_play(game_id: int, grader: str,
                game_number: int | None = None) -> dict[str, Any]:
    """Add a shared play row AT a game number. Adds are allowed at
    any time — even on a completed game: a fresh row carries no
    marks, and each scout's own lock still governs their rating
    of it.

    With no game_number given, the play takes the next number after
    the highest charted one (the in-sequence scout just taps
    through). A scout filling a gap passes the real number; a number
    already charted in the game is rejected. The new play's
    play_number is resequenced so serving order stays game-number
    order.

    The new play starts with the Type and Context of the nearest
    preceding charted play in the game (carry-forward: drives share
    context for stretches, so most adds need no touch on either
    select). With no preceding play both start blank. They are only
    starting values — the scout can change them, and autosave works
    as usual."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            if not _game_state(cur, game_id):
                raise NotOwnerError("game not found")
            rows = _game_plays(cur, game_id)
            taken = {_eff_number(p) for p in rows}
            if game_number is None:
                n = (max(taken) + 1) if taken else 1
            else:
                n = _validate_game_number(game_number)
                if n in taken:
                    raise ValueError(
                        f"Play {n} is already charted in this game")
            carry_type = carry_context = ""
            preceding = [p for p in rows if _eff_number(p) < n]
            if preceding:
                prev = max(preceding, key=_eff_number)
                prev_state = _play_state(cur, int(prev["id"])) or {}
                carry_type = prev_state.get("play_type") or ""
                carry_context = prev_state.get("play_context") or ""
            cur.execute(
                "INSERT INTO film_plays (game_id, play_number, "
                "game_number, play_type, play_context, added_by) "
                "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (game_id, len(rows) + 1, n, carry_type, carry_context,
                 grader))
            pid = _row(cur.fetchone()).get("id")
            ordered = _resequence_play_numbers(cur, game_id)
            play_number = next(p["play_number"] for p in ordered
                               if int(p["id"]) == int(pid))
            cur.execute(
                "UPDATE film_games SET updated_at = now() WHERE id = %s",
                (game_id,))
    return {"id": pid, "game_id": game_id, "play_number": play_number,
            "game_number": n,
            "down": None, "distance": "", "play_type": carry_type,
            "play_context": carry_context,
            "play_result": "", "added_by": grader, "marks": {}, "notes": ""}


def reorder_plays(game_id: int, grader: str,
                  play_ids: list[int]) -> dict[str, Any]:
    """Persist a new play order for a game (drag reorder).

    Reordering is in the ADDS class (Kaedon, 2026-12-06): a scout who
    spots a missed play adds it and drags it into place. The move
    changes no play's content and no scout's marks, so — unlike
    content edits and deletes, which stay frozen — it is allowed even
    while a completion stands on the game, for either scout.

    Under the game-number anchor, a drag moves PLAYS between
    numbered slots: the SET of game numbers in the game never
    changes — the sorted numbers stay attached to their slots and
    the plays submitted take them in the dropped order. So displayed
    order always equals game-number order after a drag, and the gaps
    between numbers are untouched. play_number is rewritten as the
    dense rank of the same order. The submitted list must be exactly
    the game's current plays, each once.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            if not _game_state(cur, game_id):
                raise NotOwnerError("game not found")
            rows = _game_plays(cur, game_id)
            current = [int(p["id"]) for p in rows]
            wanted = [int(p) for p in play_ids]
            if len(wanted) != len(set(wanted)) \
                    or set(wanted) != set(current):
                raise ValueError(
                    "play order must list every play in the game once")
            slots = sorted(_eff_number(p) for p in rows)
            # Numbers move between plays, so clear them first: the
            # reassignment can then never collide with itself under
            # the (game_id, game_number) unique index.
            for pid in current:
                cur.execute(
                    "UPDATE film_plays SET game_number = %s, "
                    "updated_at = now() WHERE id = %s", (None, pid))
            out = []
            for i, pid in enumerate(wanted):
                cur.execute(
                    "UPDATE film_plays SET play_number = %s, "
                    "game_number = %s, updated_at = now() WHERE id = %s",
                    (i + 1, slots[i], pid))
                out.append({"id": pid, "play_number": i + 1,
                            "game_number": slots[i]})
            cur.execute(
                "UPDATE film_games SET updated_at = now() WHERE id = %s",
                (game_id,))
    return {"game_id": game_id, "plays": out}


_STRUCTURAL_COLS = ("down", "distance", "play_type", "play_context",
                    "play_result")


def update_play(play_id: int, grader: str,
                fields: dict[str, Any]) -> dict[str, Any] | None:
    """One autosave of a play row. The client sends the whole row;
    only CHANGED fields count as edits, so a marks save on a
    structure-frozen game (payload still carries the row's unchanged
    down/distance/etc.) is not blocked by the freeze, and a structure
    edit is not blocked by the other scout's marks lock. A
    game_number field is a renumber — a structure edit under the
    same rules.

    Structural changes require the structure to be open (no
    completion standing); marks/notes changes require only that the
    EDITOR has not completed the game.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            state = _play_state(cur, play_id)
            if not state:
                return None
            pos = state["charted_position"]
            game_id = int(state["game_id"])
            clean_struct = validate_play_fields(
                pos, {k: fields[k] for k in _STRUCTURAL_COLS
                      if k in fields})
            struct_changed = {
                k: v for k, v in clean_struct.items()
                if v != state.get(k)}
            # A game_number change is a RENUMBER: a structure edit
            # like any other (the freeze gate below), validated as a
            # positive whole number that no other play in the game
            # already carries — a collision is rejected outright,
            # never swapped silently.
            gn_changed = False
            new_gn = None
            if "game_number" in fields:
                new_gn = _validate_game_number(fields["game_number"])
                if new_gn != _eff_number(state):
                    rows = _game_plays(cur, game_id)
                    if any(int(p["id"]) != int(state["id"])
                           and _eff_number(p) == new_gn for p in rows):
                        raise ValueError(
                            f"Play {new_gn} is already charted in "
                            "this game")
                    gn_changed = True
            mine = _my_marks_row(cur, play_id, grader) or {
                "marks": {}, "notes": ""}
            new_marks = mine["marks"]
            marks_changed = False
            if "marks" in fields:
                new_marks = validate_marks(pos, fields["marks"])
                marks_changed = new_marks != mine["marks"]
            new_notes = mine["notes"]
            notes_changed = False
            if "notes" in fields:
                new_notes = str(fields["notes"] or "")
                notes_changed = new_notes != mine["notes"]
            completions = _game_completions(cur, game_id)
            if (struct_changed or gn_changed) and completions:
                raise GameLockedError(
                    "a completed game locks its structure; "
                    "reopen it to edit")
            if (marks_changed or notes_changed) and grader in completions:
                raise GameLockedError(
                    "game is complete; reopen it to edit your marks")
            if struct_changed:
                sets = [f"{k} = %s" for k in struct_changed]
                sets.append("updated_at = now()")
                cur.execute(
                    f"UPDATE film_plays SET {', '.join(sets)} WHERE id = %s",
                    (*struct_changed.values(), play_id))
            if gn_changed:
                cur.execute(
                    "UPDATE film_plays SET game_number = %s, "
                    "updated_at = now() WHERE id = %s",
                    (new_gn, play_id))
                ordered = _resequence_play_numbers(cur, game_id)
                state = {**state, "game_number": new_gn,
                         "play_number": next(
                             p["play_number"] for p in ordered
                             if int(p["id"]) == play_id)}
            if marks_changed or notes_changed:
                _ensure_charting(cur, int(state["film_player_id"]), pos,
                                 grader)
                cur.execute(
                    """
                    INSERT INTO film_play_marks (play_id, grader, marks, notes)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (play_id, grader) DO UPDATE
                        SET marks = EXCLUDED.marks,
                            notes = EXCLUDED.notes,
                            updated_at = now()
                    """,
                    (play_id, grader, json.dumps(new_marks), new_notes))
            if struct_changed or marks_changed or notes_changed \
                    or gn_changed:
                cur.execute(
                    "UPDATE film_games SET updated_at = now() WHERE id = %s",
                    (game_id,))
            out = {"id": state["id"], "game_id": game_id,
                   "play_number": state["play_number"],
                   "game_number": state.get("game_number"),
                   "added_by": state.get("added_by"),
                   "marks": new_marks, "notes": new_notes}
            for k in _STRUCTURAL_COLS:
                out[k] = struct_changed.get(k, state.get(k))
            return out


def delete_play(play_id: int, grader: str) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            state = _play_state(cur, play_id)
            if not state:
                return False
            _require_structure_open(cur, int(state["game_id"]))
            if _other_has_marks(cur, [play_id], grader):
                raise OtherMarksError(
                    "The other scout has marks on this play")
            cur.execute("DELETE FROM film_plays WHERE id = %s", (play_id,))
            return cur.rowcount > 0
