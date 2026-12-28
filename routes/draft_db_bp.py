"""Draft Database: a Sleeper-only draft corpus browser, modeled on the
Trade Database (routes/trade_bp.py page + /api/trade-database in app.py).

Routes:
    /draft-database                                  (guest page)
    /<platform>/<season>/<league_id>/draft-database  (league-context page)
    /api/draft-database                              (paginated list)
    /api/draft-database/count                        (cached corpus count)
    /api/draft-database/<draft_id>/board             (full board)
    /api/draft-database/adp                          (ADP view data)

Data: draft_adp_drafts / draft_adp_picks / draft_adp (migrations 015,
034, 056), filled by data_building/trade_intel/draft_adp_crawler.py.
Corpus = completed Sleeper drafts only. Grade superlatives come from the
persisted grade_summary (utils/draft_db_grades.py) and always name the
family they came from (at_draft vs performance).

YOU rule: a viewer is marked on a board ONLY when one of their Sleeper
user ids owns a roster slot in that draft (persisted roster_owners).
Everyone else gets zero YOU markers and no "your" language.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
from datetime import datetime

from flask import Blueprint, jsonify, request, session

logger = logging.getLogger(__name__)

draft_db_bp = Blueprint("draft_db", __name__)

# Cached COUNT keyed by filter fingerprint (Trade DB policy: counts only
# change when the crawl ingests, so a 1h TTL is safe).
_COUNT_CACHE: dict = {}
_COUNT_TTL = 3600

# Built board payloads, cached per draft for a few minutes: a completed
# draft's board is immutable between regrades, and rebuilding one costs
# two queries plus a few hundred dict builds on every open. The cache
# stores the viewer-independent payload; YOU markers are applied to a
# copy per request (see api_draft_database_board).
_BOARD_CACHE: dict = {}
_BOARD_TTL = 600

# ADP view: the aggregation itself lives in dashboard_services.
# adp_service (fetch_crawler_adp_segment / fetch_crawler_adp_live_
# segment) -- the same module the rankings page's BR Fantasy and
# BR Fantasy Live ADP sources come from, so floors and windows can
# never drift between pages. The Live window's length is also
# adp_service's call (live_adp_window_days: 14 days, or 30 for a
# next-season segment in its offseason formation period, when the
# segment's drafts are still a trickle). This endpoint only adds its
# exact segment filters and one policy of its own: below
# ADP_LIVE_MIN_DRAFTS drafts in the Live window the segment is too
# thin to quote live, so the view falls back to the season aggregate
# and says so on the basis line.
ADP_LIVE_MIN_DRAFTS = 10

TEAM_SIZES = (8, 10, 12, 14, 16)
DRAFT_TYPES = ("startup", "rookie", "redraft")
LEAGUE_FORMATS = ("dynasty", "redraft", "keeper")
SORTS = ("recent", "most_picks", "best_grade")

_GRADE_VAL = {"A+": 5, "A": 4, "B": 3, "C": 2, "D": 1, "F": 0}

POS_COLORS = {"QB": "#3b82f6", "RB": "#22c55e", "WR": "#f59e0b",
              "TE": "#8b5cf6", "K": "#c92c68", "DEF": "#475569"}


# ── Filter parsing / SQL ────────────────────────────────────────────────────

def parse_filters(args) -> dict:
    """Normalize the list/ADP query params. Unknown values degrade to
    'all'/defaults rather than erroring, mirroring /api/trade-database."""
    def _s(key, default="all"):
        return (args.get(key) or default).strip().lower()

    try:
        page = max(0, int(args.get("page") or 0))
    except (TypeError, ValueError):
        page = 0
    try:
        limit = min(max(1, int(args.get("limit") or 20)), 50)
    except (TypeError, ValueError):
        limit = 20
    try:
        season = int(args.get("season") or 0) or None
    except (TypeError, ValueError):
        season = None
    try:
        num_teams = int(args.get("num_teams") or 0) or None
    except (TypeError, ValueError):
        num_teams = None
    if num_teams not in TEAM_SIZES:
        num_teams = num_teams if num_teams else None
    draft_type = _s("draft_type")
    if draft_type not in DRAFT_TYPES:
        draft_type = "all"
    league_format = _s("format")
    if league_format not in LEAGUE_FORMATS:
        league_format = "all"
    league_type = _s("league_type")
    if league_type not in ("1qb", "sf"):
        league_type = "all"
    sort = _s("sort", "recent")
    if sort not in SORTS:
        sort = "recent"
    br_take = _s("br_take")
    if br_take not in ("fade", "buy", "upside"):
        br_take = "all"
    return {
        "q": (args.get("q") or "").strip(),
        "season": season,
        "draft_type": draft_type,
        "format": league_format,
        "league_type": league_type,
        "num_teams": num_teams,
        "sort": sort,
        "br_take": br_take,
        "page": page,
        "limit": limit,
    }


def build_filter_sql(f: dict, match_ids: list | None = None):
    """(where_sql, params) over draft_adp_drafts aliased ``d``.

    q matches a league name substring, or any draft where one of the
    resolved player ids was picked. NULL metadata never matches a
    specific format filter (honest NULLs, migration 056)."""
    clauses = ["d.status = 'complete'"]
    params: list = []
    if f.get("season"):
        clauses.append("d.season = %s")
        params.append(f["season"])
    if f.get("draft_type") not in (None, "all"):
        clauses.append("d.draft_type = %s")
        params.append(f["draft_type"])
    if f.get("format") not in (None, "all"):
        clauses.append("d.league_format = %s")
        params.append(f["format"])
    if f.get("league_type") == "sf":
        clauses.append("d.is_superflex = TRUE")
    elif f.get("league_type") == "1qb":
        clauses.append("d.is_superflex = FALSE")
    if f.get("num_teams"):
        clauses.append("d.num_teams = %s")
        params.append(f["num_teams"])
    if f.get("q"):
        sub = ["d.league_name ILIKE %s"]
        params.append(f"%{f['q']}%")
        if match_ids:
            sub.append(
                "d.draft_id IN (SELECT draft_id FROM draft_adp_picks "
                "WHERE player_id = ANY(%s))")
            params.append(list(match_ids))
        clauses.append("(" + " OR ".join(sub) + ")")
    return " AND ".join(clauses), params


def _fingerprint(f: dict, match_ids: list | None) -> str:
    raw = json.dumps({
        "q": (f.get("q") or "").lower(),
        "season": f.get("season"), "draft_type": f.get("draft_type"),
        "format": f.get("format"), "league_type": f.get("league_type"),
        "num_teams": f.get("num_teams"),
        "match": sorted(match_ids or []),
    }, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()


def _cached_count(conn, f: dict, match_ids: list | None) -> int:
    key = _fingerprint(f, match_ids)
    now = time.time()
    hit = _COUNT_CACHE.get(key)
    if hit and (now - hit[0]) < _COUNT_TTL:
        return hit[1]
    where, params = build_filter_sql(f, match_ids)
    row = conn.execute(
        f"SELECT COUNT(*) AS n FROM draft_adp_drafts d WHERE {where}",
        params,
    ).fetchone()
    total = int(row["n"]) if row else 0
    _COUNT_CACHE[key] = (now, total)
    if len(_COUNT_CACHE) > 200:
        for k in list(_COUNT_CACHE)[:50]:
            del _COUNT_CACHE[k]
    return total


_SCORE_LABELS = {"ppr": "PPR", "half": "Half PPR", "std": "Standard"}


def _meta_line(r: dict) -> str:
    """The one-line card/board metadata, each fact exactly once, in
    canonical order: season · date · teams · format · league type ·
    draft type · scoring · rounds.

    Two data traps are handled here rather than in the client: the
    draft type duplicates the league type for redraft leagues (both
    render "Redraft"), so the draft type is dropped when they match;
    and some stored drafts carry a draft_started_at in a different
    year than their season (e.g. a 2026 draft stamped Sep 2027 -- a
    Sleeper draft scheduled far ahead or a bad source row), so a date
    that contradicts the season is omitted instead of printed."""
    parts: list[str] = []
    season = r.get("season")
    if season:
        parts.append(str(season))
    started = r.get("draft_started_at")
    if started is not None and hasattr(started, "year"):
        if not season or int(started.year) == int(season):
            parts.append(f"{started:%b} {started.day}, {started.year}")
    if r.get("num_teams"):
        parts.append(f"{r['num_teams']}-team")
    parts.append("SF" if r.get("is_superflex") else "1QB")
    league_format = (r.get("league_format") or "").strip()
    draft_type = (r.get("draft_type") or "").strip()
    if league_format:
        parts.append(league_format.capitalize())
    if draft_type and draft_type.lower() != league_format.lower():
        parts.append(draft_type.capitalize())
    score = _SCORE_LABELS.get(str(r.get("scoring_type") or "").lower())
    if score:
        parts.append(score)
    if r.get("rounds"):
        parts.append(f"{r['rounds']} rounds")
    return " · ".join(parts)


# Letter -> verdict tier and back, for the board's coherence guard.
# Summaries persisted before the unified performance model paired an
# at-draft letter with a performance verdict from a different delta, so
# boards showed pairs like "Grade A+ · Bust". The guard rewrites only
# the letter, only when the pair disagrees, to the canonical letter of
# the verdict's tier; freshly graded summaries are coherent by
# construction and pass through untouched.
_TIER_BY_LETTER = {"A+": "Steal", "A": "Steal", "B": "Hit",
                   "C": "As drafted", "D": "Reach", "F": "Bust"}
_CANON_LETTER = {"Steal": "A", "Hit": "B", "As drafted": "C",
                 "Reach": "D", "Bust": "F"}


def _coherent_grade(grade, verdict):
    if (grade in _TIER_BY_LETTER and verdict in _CANON_LETTER
            and _TIER_BY_LETTER[grade] != verdict):
        return _CANON_LETTER[verdict]
    return grade


def _as_json(value):
    if value is None or isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return None
    return value


def _players_map():
    from utils.utils import load_players_index
    return load_players_index() or {}


def _player_out(pid, players_map) -> dict:
    info = players_map.get(str(pid)) or {}
    espn_id = str(info.get("espnID") or info.get("espn_id") or "")
    return {
        "player_id": str(pid),
        "name": info.get("name") or str(pid),
        "position": info.get("pos") or info.get("position") or "",
        "team": info.get("team") or "",
        "espn_id": espn_id or None,
        # The board's photo rail is 64 CSS px wide; the raw /full PNG
        # (600x436) makes the browser do the whole downscale at render
        # time and reads soft at rail size. ESPN's combiner -- the
        # transform app.py's _hires_headshot_url applies on other
        # surfaces for exactly this -- resamples server-side at
        # cquality=100. w=264 is 2x the rail's 2x-display width and
        # returns a 264x192 PNG of the SAME photo (verified live
        # against /full/{id}.png: same asset, 200 image/png).
        "headshot": (
            "https://a.espncdn.com/combiner/i?img=/i/headshots/nfl/players/"
            f"full/{espn_id}.png&w=264&scale=crop&cquality=100"
            if espn_id else None
        ),
    }


def _enrich_pick(pick, players_map):
    if not pick:
        return None
    out = dict(pick)
    out.update({k: v for k, v in _player_out(pick.get("player_id"), players_map).items()
                if k != "player_id"})
    return out


# ── Viewer identity (YOU rule) ──────────────────────────────────────────────

def viewer_sleeper_ids(sess=None) -> set:
    """The viewer's Sleeper user ids: the session's viewer id plus any
    Sleeper ids linked to their account (the same sources the draft
    endpoints use: session viewer_user_id + account platform links)."""
    sess = sess if sess is not None else session
    ids = set()
    vid = str(sess.get("viewer_user_id") or "")
    if vid:
        ids.add(vid)
    account_id = sess.get("account_id")
    if account_id:
        try:
            from dashboard_services.accounts import list_account_platform_ids
            for x in list_account_platform_ids(account_id, "sleeper") or []:
                if x:
                    ids.add(str(x))
        except Exception:
            logger.debug("[draft-db] linked sleeper ids lookup failed",
                         exc_info=True)
    return ids


def viewer_roster_ids(draft_row: dict, sess=None) -> set:
    """Roster ids in this draft owned by the viewer (empty when the
    viewer is not in the draft or ownership is unknown)."""
    owners = _as_json(draft_row.get("roster_owners")) or {}
    if not isinstance(owners, dict) or not owners:
        return set()
    mine = viewer_sleeper_ids(sess)
    if not mine:
        return set()
    return {str(rid) for rid, owner in owners.items() if str(owner) in mine}


def _list_summaries(conn, rows, players_map) -> dict:
    """draft_id -> the summary the list card must serve for that row:
    the persisted summary when it is current, else the board's
    rebuild-on-read result (``_refreshed_summary``, with its
    fallback-if-rebuild-loses-verdicts guard).

    Before this, the list served persisted summaries verbatim, so a
    card could show grades the board one click away had already
    disowned (stale pre-v3 model, or a startup graded on the season in
    progress). The refresh is bounded per page: at most one batched
    picks query for the page's stale rows, plus the per-draft PPG
    query ``_refreshed_summary`` already makes on the board path, and
    only for rows whose summary predates GRADE_SUMMARY_VERSION."""
    from utils.draft_db_grades import GRADE_SUMMARY_VERSION
    summaries: dict = {}
    stale: list = []
    for r in rows:
        summary = _as_json(r.get("grade_summary"))
        summaries[r["draft_id"]] = summary
        if summary and summary.get("version") != GRADE_SUMMARY_VERSION:
            stale.append(r)
    if not stale:
        return summaries
    stale_ids = [r["draft_id"] for r in stale]
    picks_by_draft: dict = {}
    try:
        pick_rows = conn.execute(
            "SELECT draft_id, player_id, pick_no, round, roster_id "
            "FROM draft_adp_picks WHERE draft_id = ANY(%s) "
            "ORDER BY pick_no",
            (stale_ids,),
        ).fetchall()
    except Exception:
        logger.debug("[draft-db] list picks fetch failed", exc_info=True)
        pick_rows = []
    for p in pick_rows or []:
        picks_by_draft.setdefault(str(p.get("draft_id")), []).append(p)
    for r in stale:
        refreshed = _refreshed_summary(
            dict(r), picks_by_draft.get(str(r["draft_id"]), []),
            summaries[r["draft_id"]], players_map)
        if refreshed is not None:
            summaries[r["draft_id"]] = refreshed
    return summaries


# ── List API ────────────────────────────────────────────────────────────────

_SORT_SQL = {
    "recent": "d.draft_started_at DESC NULLS LAST, d.crawled_at DESC",
    "most_picks": "d.total_picks DESC NULLS LAST, d.draft_started_at DESC NULLS LAST",
    # Best grade: order by the persisted best-draft letter value via the
    # grade summary JSON (letters map to the endpoint's grade values).
    # The +/- bands are the startup composite's letters
    # (dr_grade_letter): they share their base letter's value so a
    # composite-graded startup sorts with the letter-average drafts
    # instead of dropping to NULL.
    "best_grade": (
        "(CASE d.grade_summary->'at_draft'->'best_draft'->>'grade' "
        "WHEN 'A+' THEN 5 WHEN 'A' THEN 4 WHEN 'A-' THEN 4 "
        "WHEN 'B+' THEN 3 WHEN 'B' THEN 3 WHEN 'B-' THEN 3 "
        "WHEN 'C+' THEN 2 WHEN 'C' THEN 2 WHEN 'C-' THEN 2 "
        "WHEN 'D' THEN 1 WHEN 'F' THEN 0 END) "
        "DESC NULLS LAST, d.draft_started_at DESC NULLS LAST"
    ),
}


@draft_db_bp.route("/api/draft-database")
def api_draft_database():
    """Paginated draft list. Mirrors /api/trade-database semantics:
    page is 0-based, limit defaults to 20 and caps at 50, and the total
    comes from a COUNT cached by filter fingerprint for 1 hour."""
    try:
        f = parse_filters(request.args)
        players_map = _players_map()
        match_ids: list = []
        if f["q"]:
            from utils.players import name_match_query as _nmq, name_match_score as _nms
            _pq = _nmq(f["q"].lower())
            match_ids = [
                pid for pid, info in players_map.items()
                if _nms(info.get("name") or "", _pq) > 0
            ]
        from dashboard_services.db import get_conn
        where, params = build_filter_sql(f, match_ids)
        with get_conn() as conn:
            total = _cached_count(conn, f, match_ids)
            rows = conn.execute(
                f"""
                SELECT d.draft_id, d.league_id, d.league_name, d.season,
                       d.draft_type, d.league_format, d.scoring_type,
                       d.is_superflex, d.num_teams, d.rounds, d.total_picks,
                       d.draft_started_at, d.grade_summary, d.roster_names
                FROM draft_adp_drafts d
                WHERE {where}
                ORDER BY {_SORT_SQL[f['sort']]}
                LIMIT %s OFFSET %s
                """,
                params + [f["limit"] + 1, f["page"] * f["limit"]],
            ).fetchall()
            has_more = len(rows) > f["limit"]
            rows = rows[: f["limit"]]
            summaries = _list_summaries(conn, rows, players_map)

        from utils.draft_db_grades import headline_superlatives
        out = []
        for r in rows:
            summary = summaries.get(r["draft_id"])
            head = headline_superlatives(summary)
            started = r.get("draft_started_at")
            out.append({
                "draft_id": r["draft_id"],
                "league_id": r["league_id"],
                "league_name": r.get("league_name") or f"League {r['league_id']}",
                "league_name_known": bool(r.get("league_name")),
                "season": r["season"],
                "draft_type": r["draft_type"],
                "league_format": r.get("league_format"),
                "scoring_type": r.get("scoring_type"),
                "is_superflex": bool(r["is_superflex"]),
                "num_teams": r["num_teams"],
                "rounds": r["rounds"],
                "total_picks": r["total_picks"],
                "draft_started_at": started.isoformat()
                    if hasattr(started, "isoformat") else None,
                "meta": _meta_line(r),
                "best_draft": head["best_draft"],
                "best_draft_family": head["best_draft_family"],
                "biggest_steal": _enrich_pick(head["biggest_steal"], players_map),
                "biggest_bust": _enrich_pick(head["biggest_bust"], players_map),
                "superlative_family": head["family"],
                "performance_note": (summary or {}).get("performance_note"),
            })
        total_pages = (total + f["limit"] - 1) // f["limit"] if total else 0
        return jsonify({
            "drafts": out,
            "total": total,
            "has_more": has_more,
            "pagination": {
                "current_page": f["page"] + 1,
                "per_page": f["limit"],
                "total_players": total,
                "total_pages": total_pages,
                "has_next": has_more,
                "has_prev": f["page"] > 0,
            },
        })
    except Exception:
        logger.exception("[draft-database] list error")
        return jsonify({"error": "Internal error"}), 500


@draft_db_bp.route("/api/draft-database/count")
def api_draft_database_count():
    """Corpus count for the page header (cached, filter-aware)."""
    try:
        f = parse_filters(request.args)
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            total = _cached_count(conn, f, None)
        return jsonify({"count": total})
    except Exception:
        logger.exception("[draft-database] count error")
        return jsonify({"count": 0})


# ── Board API ───────────────────────────────────────────────────────────────

def _refreshed_summary(d, picks, summary, players_map):
    """The current-model summary for a stale persisted one, else the
    persisted summary unchanged.

    Summaries graded before GRADE_SUMMARY_VERSION carry the old
    raw-delta verdict bands: on the Any Given Sunday board they read a
    #2 overall scorer taken at pick 7 as "As drafted" and flooded
    rounds 2-5 with Busts the rethought model grades as Reaches or
    better. The board must never serve those verdicts, so a stale
    summary is rebuilt here with the one shared grader
    (utils.draft_db_grades.rebuild_summary_from_persisted, over
    build_grade_summary / performance_grade), fed the same season PPG
    the crawler grades from. Any failure, and any rebuild that would
    lose performance verdicts the persisted summary has (no PPG rows
    reachable), keeps the persisted summary: stale grades beat no
    board. The result is cached with the board payload, so the PPG
    query runs once per board build, not per view."""
    try:
        from utils.draft_db_grades import (
            GRADE_SUMMARY_VERSION, derive_num_teams,
            rebuild_summary_from_persisted)
        if not summary or summary.get("version") == GRADE_SUMMARY_VERSION:
            return summary
        roster_names = _as_json(d.get("roster_names")) or {}
        pick_rows = []
        for p in picks:
            if not p.get("player_id") or not p.get("pick_no"):
                continue
            pick_rows.append({
                "player_id": str(p["player_id"]),
                "pick_no": p["pick_no"],
                "round": p.get("round"),
                "roster_id": p.get("roster_id"),
                "team": roster_names.get(str(p.get("roster_id") or "")) or "",
            })
        if not pick_rows:
            return summary
        # True team count from the draft itself: a draft stored with
        # the league record's wrong count was graded against the wrong
        # segment, and its persisted diffs recover that wrong segment's
        # ADP -- so the rebuild below re-derives the count and, when
        # the corpus is reachable, prices the draft on the current
        # windowed segment map instead of the recovered one.
        slot_map = _as_json(d.get("slot_to_roster_id")) or {}
        true_teams = derive_num_teams(
            pick_rows, slot_map if isinstance(slot_map, dict) else None,
            stored=d.get("num_teams")) or int(d.get("num_teams") or 12)
        positions = {}
        for r in pick_rows:
            info = players_map.get(r["player_id"]) or {}
            pos = info.get("pos") or info.get("position")
            if pos:
                positions[r["player_id"]] = str(pos)
        ppg = {}
        win_map = None
        win_n = None
        win_basis = None
        win_segment_season = None
        win_highs = None
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                rows = conn.execute(
                    "SELECT player_id, AVG(ppr_pts) AS ppg "
                    "FROM player_weekly_metrics "
                    "WHERE season = %s AND player_id = ANY(%s) "
                    "GROUP BY player_id",
                    (d.get("season"),
                     [r["player_id"] for r in pick_rows]),
                ).fetchall()
                try:
                    from dashboard_services.adp_service import (
                        grading_adp_for_draft)
                    _win, _n, _basis, _seg, _highs = grading_adp_for_draft(
                        conn,
                        draft_type=str(d.get("draft_type") or ""),
                        season=int(d.get("season") or 0),
                        is_superflex=bool(d.get("is_superflex")),
                        num_teams=int(true_teams),
                        as_of=(d.get("draft_started_at")
                               or d.get("crawled_at")),
                        exclude_draft_id=str(d.get("draft_id") or ""))
                    if _win:
                        win_map, win_n, win_basis = _win, _n, _basis
                        win_highs = _highs or None
                        if _seg and int(_seg) != int(d.get("season") or 0):
                            win_segment_season = int(_seg)
                except Exception:
                    win_map = None
            for row in rows or []:
                if row.get("ppg") is not None:
                    ppg[str(row["player_id"])] = float(row["ppg"])
        except Exception:
            ppg = {}
            win_map = None
        rebuilt = rebuild_summary_from_persisted(
            summary, pick_rows, positions, ppg or None,
            is_superflex=bool(d.get("is_superflex")),
            num_teams=int(true_teams),
            draft_type=str(d.get("draft_type") or ""),
            adp_map=win_map,
            adp_basis=win_basis if win_map else None,
            adp_window_drafts=win_n if win_map else None,
            adp_segment_season=win_segment_season if win_map else None,
            adp_high_picks=win_highs if win_map else None)
        if rebuilt is None:
            return summary
        old_perf = any((e or {}).get("verdict")
                       for e in (summary.get("per_pick") or {}).values())
        new_perf = any((e or {}).get("verdict")
                       for e in (rebuilt.get("per_pick") or {}).values())
        if old_perf and not new_perf:
            return summary
        return rebuilt
    except Exception:
        return summary


def _build_board(draft_id: str):
    """(core_payload, roster_owners) for one draft, or None when the
    draft does not exist. The core payload carries no viewer state:
    every is_you flag is False and viewer_in_draft is False; the
    endpoint stamps the requesting viewer's markers onto a copy.

    Board shape: teams are columns in slot order, rounds are rows,
    snake rounds reverse. Per-cell grades come from the persisted
    grade summary (rebuilt on the fly when it predates the current
    grading model, see _refreshed_summary); when a performance verdict
    exists the letter is the performance letter from the same score
    (summaries graded before that unification are passed through
    _coherent_grade so an old at-draft letter can never sit next to a
    contradicting verdict)."""
    from dashboard_services.db import get_conn
    tag_at_pick: dict = {}
    with get_conn() as conn:
        d = conn.execute(
            "SELECT * FROM draft_adp_drafts WHERE draft_id = %s",
            (draft_id,),
        ).fetchone()
        if not d:
            return None
        picks = conn.execute(
            "SELECT player_id, pick_no, round, pick_in_round, roster_id "
            "FROM draft_adp_picks WHERE draft_id = %s ORDER BY pick_no",
            (draft_id,),
        ).fetchall()
        # Frozen BR tags for this draft's segment (tag_at_pick). Only
        # drafts held while an edition was live for their season have
        # any; older drafts return {} and render no chips, ever.
        try:
            from utils.draft_snapshot import load_tag_at_pick
            tag_at_pick = load_tag_at_pick(
                conn, season=d["season"], draft_type=d["draft_type"],
                is_superflex=bool(d["is_superflex"]),
                num_teams=int(d["num_teams"] or 12))
        except Exception:
            tag_at_pick = {}
    players_map = _players_map()
    summary = _as_json(d.get("grade_summary")) or {}
    summary = _refreshed_summary(d, picks, summary, players_map)
    # Displayed team count is the draft's own derived count, not the
    # stored league-record value (they can disagree; the board's
    # columns are the truth on screen, so the meta line must match
    # them).
    from utils.draft_db_grades import derive_num_teams as _derive_teams
    _slot_map_pre = _as_json(d.get("slot_to_roster_id")) or {}
    _true_teams = _derive_teams(
        picks, _slot_map_pre if isinstance(_slot_map_pre, dict) else None,
        stored=d.get("num_teams"))
    if _true_teams and int(_true_teams) != int(d.get("num_teams") or 0):
        d = {**d, "num_teams": int(_true_teams)}
    per_pick = summary.get("per_pick") or {}
    roster_names = _as_json(d.get("roster_names")) or {}
    slot_map = _as_json(d.get("slot_to_roster_id")) or {}
    owners = _as_json(d.get("roster_owners")) or {}

    # Column order: persisted slot -> roster map first; any roster
    # that drafted but has no slot entry appends in roster order.
    columns: list[str] = []
    if isinstance(slot_map, dict):
        for slot in sorted(slot_map, key=lambda k: int(k) if str(k).isdigit() else 0):
            rid = str(slot_map[slot])
            if rid not in columns:
                columns.append(rid)
    for p in picks:
        rid = str(p.get("roster_id") or "")
        if rid and rid not in columns:
            columns.append(rid)
    # Batch 5B: per-team grades from the summary ride the board so the
    # column headers can show the headline letter plus the Compete /
    # Outlook sub-score bars. Only the composite basis carries them;
    # letter-average summaries leave the fields None and the board
    # renders no grade block for that team.
    _team_grades = {}
    for _tg in ((summary.get("at_draft") or {}).get("team_grades") or []):
        if isinstance(_tg, dict) and _tg.get("roster_id") is not None:
            _team_grades[str(_tg["roster_id"])] = _tg
    teams = [{
        "slot": i + 1,
        "roster_id": rid,
        "name": (roster_names.get(rid) or f"Team {i + 1}"),
        "grade": (_team_grades.get(rid) or {}).get("grade"),
        "compete": (_team_grades.get(rid) or {}).get("compete"),
        "outlook": (_team_grades.get(rid) or {}).get("outlook"),
        "is_you": False,
    } for i, rid in enumerate(columns)]

    order_type = (d.get("draft_order_type") or "").lower()
    rounds_map: dict[int, dict[str, dict]] = {}
    for p in picks:
        rid = str(p.get("roster_id") or "")
        rnd = int(p.get("round") or 0)
        if not rnd or rid not in columns:
            continue
        info = _player_out(p["player_id"], players_map)
        grades = per_pick.get(str(p["player_id"])) or {}
        cell = {
            "pick_no": p["pick_no"],
            "round": rnd,
            "pick_in_round": p.get("pick_in_round"),
            "roster_id": rid,
            **info,
            "grade": _coherent_grade(grades.get("grade"),
                                      grades.get("verdict")),
            "adp_diff": grades.get("adp_diff"),
            "verdict": grades.get("verdict"),
            "is_you": False,
        }
        frozen_tag = tag_at_pick.get(str(p["player_id"]))
        if frozen_tag:
            cell["tag_at_pick"] = dict(frozen_tag)
            # Evidence for the chip popover comes from the frozen
            # edition record itself (same source the modal reads).
            try:
                from dashboard_services import br_tags as _br_tags
                _rec = _br_tags.tag_for_season(
                    str(p["player_id"]), int(d["season"]))
                if _rec:
                    cell["tag_at_pick"]["evidence"] = _rec.get("evidence") or []
                    cell["tag_at_pick"]["trigger"] = _rec.get("trigger")
            except Exception:
                pass
            # The loop closes on the board: the frozen call graded
            # against this pick's actual cost on the recap's own
            # verdict bands (utils/br_tag_grading). No verdict yet
            # means the call is still pending, never a miss.
            from utils.br_tag_grading import grade_tag_at_pick
            cell["tag_grade"] = grade_tag_at_pick(
                frozen_tag.get("verb"), grades.get("verdict"),
                delta=grades.get("delta_pick"))
        rounds_map.setdefault(rnd, {})[rid] = cell
    rounds = []
    for rnd in sorted(rounds_map):
        row_cells = [rounds_map[rnd].get(rid) for rid in columns]
        if order_type == "snake" and rnd % 2 == 0:
            row_cells = list(reversed(row_cells))
        rounds.append({"round": rnd, "cells": row_cells})

    started = d.get("draft_started_at")
    core = {
        "draft": {
            "draft_id": d["draft_id"],
            "league_id": d["league_id"],
            "league_name": d.get("league_name") or f"League {d['league_id']}",
            "league_name_known": bool(d.get("league_name")),
            "season": d["season"],
            "draft_type": d["draft_type"],
            "league_format": d.get("league_format"),
            "scoring_type": d.get("scoring_type"),
            "is_superflex": bool(d["is_superflex"]),
            "num_teams": d["num_teams"],
            "rounds": d["rounds"],
            "total_picks": d["total_picks"],
            "draft_order_type": d.get("draft_order_type"),
            "draft_started_at": started.isoformat()
                if hasattr(started, "isoformat") else None,
            "meta": _meta_line(d),
            "performance_note": summary.get("performance_note"),
        },
        "teams": teams,
        "rounds": rounds,
        "viewer_in_draft": False,
    }
    return core, owners


@draft_db_bp.route("/api/draft-database/<draft_id>/board")
def api_draft_database_board(draft_id: str):
    """Full board for one draft. The built payload is cached per draft
    (see _BOARD_CACHE); the requesting viewer's YOU markers are stamped
    onto a copy, so a cached board never leaks another viewer's markers
    and a viewer in the draft still gets theirs on a cache hit."""
    try:
        now = time.time()
        hit = _BOARD_CACHE.get(draft_id)
        if hit and (now - hit[0]) < _BOARD_TTL:
            core, owners = hit[1], hit[2]
        else:
            built = _build_board(draft_id)
            if built is None:
                return jsonify({"error": "Draft not found"}), 404
            core, owners = built
            _BOARD_CACHE[draft_id] = (now, core, owners)
            if len(_BOARD_CACHE) > 200:
                for k in list(_BOARD_CACHE)[:50]:
                    del _BOARD_CACHE[k]
        payload = copy.deepcopy(core)
        mine = viewer_roster_ids({"roster_owners": owners})
        if mine:
            for t in payload["teams"]:
                t["is_you"] = t["roster_id"] in mine
            for row in payload["rounds"]:
                for c in row["cells"]:
                    if c:
                        c["is_you"] = c["roster_id"] in mine
            payload["viewer_in_draft"] = True
        return jsonify(payload)
    except Exception:
        logger.exception("[draft-database] board error")
        return jsonify({"error": "Internal error"}), 500


# ── ADP API ─────────────────────────────────────────────────────────────────

def choose_adp_basis(live_draft_count: int) -> str:
    """'live' when the segment's Live window
    (adp_service.live_adp_window_days) has enough segment drafts to
    quote Live ADP, else 'season_aggregate' (the draft_adp table)."""
    return ("live" if live_draft_count >= ADP_LIVE_MIN_DRAFTS
            else "season_aggregate")


def _segment_label(f: dict) -> str:
    parts = []
    if f.get("draft_type") not in (None, "all"):
        parts.append(f["draft_type"])
    if f.get("league_type") == "sf":
        parts.append("Superflex")
    elif f.get("league_type") == "1qb":
        parts.append("1QB")
    if f.get("num_teams"):
        parts.append(f"{f['num_teams']}-team")
    if f.get("season"):
        parts.append(str(f["season"]))
    return ", ".join(parts) if parts else "all drafts"


@draft_db_bp.route("/api/draft-database/adp")
def api_draft_database_adp():
    """ADP for the filtered segment, aggregated by adp_service's
    segment functions (the rankings page's ADP module). Live ADP when
    at least ADP_LIVE_MIN_DRAFTS drafts in the Live window match;
    otherwise the season aggregate. The basis line names the exact
    filters and which basis was used. Every item also carries the
    player's high/low pick range in the basis's draft set: the 5th /
    95th percentile pick, trimmed so one fluke draft cannot set the
    range (see adp_service's segment functions)."""
    try:
        f = parse_filters(request.args)
        season = f.get("season") or datetime.now().year
        draft_type = f["draft_type"]
        if draft_type == "all":
            draft_type = "startup"
        is_sf = True if f["league_type"] == "sf" else False
        # No team size chosen -> the segment spans sizes (adp_service's
        # cross-size aggregate). The old default pinned the segment to
        # exactly 12 teams, which zeroed the Live window in December:
        # the window keys on draft_started_at, and the segment's
        # recent drafts were overwhelmingly 10- and 8-team (7 drafts
        # in the 14 days before Dec 19, none of them 12-team), so the
        # basis line reported "only 0 drafts" while same-segment
        # drafts existed. An explicitly chosen size still matches
        # exactly.
        num_teams = f.get("num_teams") or None
        from dashboard_services import adp_service
        # The window length is the segment's, not a constant: a
        # next-season segment in its formation period quotes 30 days
        # (live_adp_window_days), everything else 14. The count, the
        # fetch and the basis line all use this one value, so the
        # line always names the window that actually priced the view.
        live_days = adp_service.live_adp_window_days(season)
        recent_n = adp_service.count_crawler_adp_segment_drafts(
            season, is_sf, draft_type, num_teams=num_teams, days=live_days)
        basis = choose_adp_basis(recent_n)
        if basis == "live":
            rows = adp_service.fetch_crawler_adp_live_segment(
                season, is_sf, draft_type, num_teams=num_teams,
                days=live_days)
            seg_drafts = recent_n
        else:
            seg_drafts = adp_service.count_crawler_adp_segment_drafts(
                season, is_sf, draft_type, num_teams=num_teams)
            rows = adp_service.fetch_crawler_adp_segment(
                season, is_sf, draft_type, num_teams=num_teams)
        players_map = _players_map()
        # BR tags ride the ADP explorer for redraft segments of the
        # live edition's season only (v1 scope): BR's opinion next to
        # the market's price. Display only; ADP order never changes.
        tag_map = {}
        if draft_type == "redraft":
            try:
                from dashboard_services import br_tags as _br_tags
                _stamp = _br_tags.live_edition_stamp()
                if _stamp and int(_stamp.get("season") or 0) == int(season):
                    tag_map = _br_tags.live_tag_map()
            except Exception:
                tag_map = {}
        items = []
        for r in rows:
            pid = str(r.get("player_id"))
            if pid not in players_map:
                # No real name in the players index: never render a raw
                # player_id as a name on this view.
                continue
            info = _player_out(pid, players_map)
            if tag_map.get(pid):
                info["br_tag"] = tag_map[pid]
            items.append({
                **info,
                "adp": r.get("adp"),
                "avg_round": r.get("avg_round"),
                "std_pick": r.get("std_pick"),
                "high_pick": r.get("high_pick"),
                "low_pick": r.get("low_pick"),
                "drafts": int(r.get("drafts") or seg_drafts),
                "sample_size": int(r.get("sample_size") or 0),
            })
        if f.get("br_take") not in (None, "all"):
            _verb = {"fade": "Fade", "buy": "Buy",
                     "upside": "Upside Shot"}[f["br_take"]]
            items = [it for it in items
                     if (it.get("br_tag") or {}).get("verb") == _verb]
        seg = _segment_label({**f, "draft_type": draft_type,
                              "season": season, "num_teams": num_teams,
                              "league_type": "sf" if is_sf else "1qb"})
        if basis == "live":
            basis_line = (
                f"Live ADP: based on {recent_n} drafts from the last "
                f"{live_days} days matching these filters: {seg}")
        else:
            basis_line = (
                f"Season aggregate: based on {seg_drafts} drafts matching "
                f"these filters: {seg}. The last "
                f"{live_days} days had only {recent_n} drafts "
                f"in this segment (minimum {ADP_LIVE_MIN_DRAFTS} to quote "
                f"Live ADP).")
        return jsonify({
            "basis": basis,
            "basis_line": basis_line,
            "recent_drafts": recent_n,
            "segment_drafts": seg_drafts,
            "items": items,
        })
    except Exception:
        logger.exception("[draft-database] adp error")
        return jsonify({"error": "Internal error"}), 500


# ── Page ────────────────────────────────────────────────────────────────────

_PAGE_CSS = """
      .ddb-page-card { max-width: 960px; }
      @media(min-width: 1100px) { .ddb-page-card { max-width: 1100px; } }
      /* Board view open: the card goes near full width (only the
         page's own padding stays on each side) so a 10-16 team board
         needs far less sideways scrolling. List/ADP views keep the
         capped width above; openBoard adds the class, Back removes
         it. */
      .ddb-page-card.ddb-board-open { max-width: none; }
      .ddb-page-header { border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 0; }
      .ddb-page-header h2 { margin: 0 0 4px; font-size: 22px; }
      .ddb-page-sub { font-size: 13px; color: var(--text-muted); }
      .ddb-page-body { padding-top: 20px; }
      .ddb-tabs { display: flex; gap: 3px; background: var(--bg-alt); border: 1px solid var(--border); border-radius: 10px; padding: 3px; margin-bottom: 12px; width: fit-content; max-width: 100%; }
      .ddb-tab { font: inherit; font-size: 12px; font-weight: 700; color: var(--text-muted); background: transparent; border: none; border-radius: 7px; padding: 6px 12px; cursor: pointer; white-space: nowrap; }
      .ddb-tab:hover { color: var(--text); }
      .ddb-tab.active { background: var(--accent); color: #fff; }
      .ddb-toolbar { display: block; margin-bottom: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 12px; box-shadow: 0 1px 3px rgba(18,45,75,.05); }
      .ddb-toolbar-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
      /* Desktop: the whole toolbar collapses into one tidy row —
         tabs left, Filters and Sort right; chips and the filter
         panel drop to their own full-width rows when they appear. */
      @media(min-width: 900px) {
        .ddb-toolbar { display: flex; flex-wrap: wrap; align-items: center; column-gap: 16px; }
        .ddb-toolbar .ddb-tabs { margin-bottom: 0; }
        .ddb-toolbar-row { flex: 1 1 auto; }
        .ddb-active-chips, .ddb-filter-panel { flex-basis: 100%; }
      }
      .ddb-filters-btn { display: inline-flex; align-items: center; justify-content: center; gap: 7px; height: 38px; padding: 0 14px; font: inherit; font-size: 13.5px; font-weight: 700; line-height: 1; white-space: nowrap; color: var(--text); background: var(--card); border: 1px solid var(--border); border-radius: 8px; cursor: pointer; }
      .ddb-filters-btn svg { flex: none; }
      .ddb-panel-close-x { font-size: 21px; line-height: 1; font-weight: 400; margin-top: -2px; }
      .ddb-filters-btn:hover { border-color: var(--accent); }
      .ddb-filters-btn[aria-expanded="true"] { border-color: var(--accent); color: var(--accent); }
      .ddb-filters-badge { display: inline-flex; align-items: center; justify-content: center; min-width: 19px; height: 19px; padding: 0 5px; border-radius: var(--radius-pill); background: var(--accent); color: #fff; font-size: 11px; font-weight: 800; line-height: 1; }
      .ddb-sort-group { display: flex; align-items: center; margin-left: auto; }
      .ddb-active-chips { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 12px; }
      .ddb-active-chip { display: inline-flex; align-items: center; gap: 4px; height: 28px; padding: 0 4px 0 10px; font-size: 12.5px; font-weight: 700; color: var(--accent); background: color-mix(in srgb, var(--accent) 9%, transparent); border: 1px solid color-mix(in srgb, var(--accent) 35%, transparent); border-radius: var(--radius-pill); }
      .ddb-active-chip button { display: inline-flex; align-items: center; justify-content: center; width: 20px; height: 20px; padding: 0; font: inherit; font-size: 11px; line-height: 1; color: inherit; background: transparent; border: none; border-radius: var(--radius-pill); cursor: pointer; }
      .ddb-filter-panel { margin-top: 13px; padding-top: 13px; border-top: 1px solid color-mix(in srgb, var(--border) 55%, transparent); }
      .ddb-panel-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
      .ddb-panel-title { font-size: 14px; font-weight: 800; }
      .ddb-panel-close { display: inline-flex; align-items: center; justify-content: center; width: 30px; height: 30px; padding: 0; font: inherit; font-size: 14px; color: var(--text-muted); background: transparent; border: 1px solid var(--border); border-radius: 8px; cursor: pointer; }
      .ddb-panel-close:hover { color: var(--text); border-color: var(--accent); }
      .ddb-panel-groups { display: flex; gap: 18px 28px; align-items: flex-start; flex-wrap: wrap; }
      .ddb-panel-foot { display: flex; align-items: center; justify-content: flex-end; gap: 8px; margin-top: 16px; }
      .ddb-panel-clear { display: inline-flex; align-items: center; justify-content: center; height: 36px; padding: 0 14px; font: inherit; font-size: 13px; font-weight: 700; line-height: 1; color: var(--text-muted); background: transparent; border: 1px solid var(--border); border-radius: 8px; cursor: pointer; }
      .ddb-panel-clear:hover { color: var(--text); border-color: var(--accent); }
      .ddb-panel-apply { display: inline-flex; align-items: center; justify-content: center; height: 36px; padding: 0 16px; font: inherit; font-size: 13px; font-weight: 700; line-height: 1; color: #fff; background: var(--accent); border: 1px solid var(--accent); border-radius: 8px; cursor: pointer; }
      .ddb-sheet-backdrop { display: none; }
      .ddb-filters-badge[hidden], .ddb-active-chips[hidden], .ddb-filter-panel[hidden] { display: none; }
      @media(max-width: 700px) {
        /* Modal tier (--z-modal 10000): above the mobile bottom dock
           (.br-tabbar at --z-chrome, 9999) and the assistant launcher
           (9995), so the sheet's Apply footer is never covered by them.
           The panel's bottom padding already carries the safe-area
           inset, and the sticky footer sticks to the panel's padding
           box, so Apply always sits clear of the home-indicator zone. */
        .ddb-filter-panel { position: fixed; left: 0; right: 0; bottom: 0; z-index: calc(var(--z-modal, 10000) + 1); margin: 0; padding: 16px 16px calc(14px + env(safe-area-inset-bottom)); background: var(--card); border-top: 1px solid var(--border); border-radius: 16px 16px 0 0; box-shadow: 0 -12px 32px rgba(10,25,42,.25); max-height: 84vh; overflow-y: auto; }
        .ddb-filter-panel[hidden] { display: none; }
        .ddb-sheet-backdrop { display: block; position: fixed; inset: 0; z-index: var(--z-modal, 10000); background: rgba(10,25,42,.45); }
        .ddb-sheet-backdrop[hidden] { display: none; }
        .ddb-panel-groups { flex-direction: column; gap: 16px; }
        .ddb-panel-foot { position: sticky; bottom: 0; background: var(--card); padding: 10px 0 2px; }
      }
      .ddb-fgroup { display: flex; flex-direction: column; gap: 6px; }
      .ddb-fgroup-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; color: var(--text-muted); }
      .ddb-chip-row { display: flex; gap: 6px; flex-wrap: wrap; }
      .ddb-select { height: 38px; padding: 0 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--card); color: var(--text); font: inherit; font-size: 13px; font-weight: 600; cursor: pointer; }
      .ddb-skel { border: 1px solid var(--border); border-radius: 14px; background: var(--card); padding: 14px; display: flex; flex-direction: column; gap: 10px; box-shadow: 0 1px 3px rgba(18,45,75,.05); }
      .ddb-skel-line { height: 13px; border-radius: 6px; background: linear-gradient(90deg, var(--bg-alt) 25%, color-mix(in srgb, var(--border) 50%, var(--bg-alt)) 50%, var(--bg-alt) 75%); background-size: 200% 100%; animation: ddb-shimmer 1.3s linear infinite; }
      .ddb-skel-line.w40 { width: 40%; }
      .ddb-skel-line.w60 { width: 60%; }
      .ddb-skel-cells { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-top: 2px; }
      @keyframes ddb-shimmer { from { background-position: 200% 0; } to { background-position: -200% 0; } }
      @media (prefers-reduced-motion: reduce) { .ddb-skel-line { animation: none; } }
      .ddb-error { grid-column: 1 / -1; border: 1px solid var(--border); border-radius: 12px; padding: 26px 22px; text-align: center; background: var(--card); }
      .ddb-error h3 { margin: 0 0 6px; font-size: 16px; font-weight: 800; }
      .ddb-error p { margin: 0 0 14px; font-size: 13px; color: var(--text-muted); }
      .ddb-retry-btn { display: inline-flex; align-items: center; justify-content: center; height: 36px; padding: 0 18px; font: inherit; font-size: 13px; font-weight: 700; line-height: 1; color: #fff; background: var(--accent); border: 1px solid var(--accent); border-radius: 8px; cursor: pointer; }
      .ddb-status { font-size: 13px; color: var(--text-muted); margin-bottom: 14px; min-height: 16px; }
      .ddb-summary-line { font-size: 13px; color: var(--text-muted); margin: 0 0 10px; }
      .ddb-list { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
      @media(max-width: 600px) { .ddb-list { grid-template-columns: 1fr; } }
      .ddb-card { border: 1px solid var(--border); border-radius: 14px; background: var(--card); overflow: hidden; display: flex; flex-direction: column; box-shadow: 0 1px 3px rgba(18,45,75,.05); }
      .ddb-card-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 14px 0; }
      .ddb-card-title { font-size: 15.5px; font-weight: 800; line-height: 1.3; overflow-wrap: anywhere; }
      .ddb-plat { font-size: 10.5px; font-weight: 800; color: var(--text-muted); border: 1px solid var(--border); border-radius: var(--radius-pill); padding: 2px 8px; background: var(--bg-alt); white-space: nowrap; }
      .ddb-card-meta { font-size: 12px; color: var(--text-muted); padding: 2px 14px 8px; border-bottom: 1px solid color-mix(in srgb, var(--border) 55%, transparent); line-height: 1.45; overflow-wrap: anywhere; }
      .ddb-summary { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0; padding: 6px 0 8px; }
      .ddb-sum-item { padding: 8px 14px 9px; min-width: 0; }
      .ddb-sum-item + .ddb-sum-item { border-left: 1px solid var(--border); }
      .ddb-sum-k { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; color: var(--text-muted); margin-bottom: 3px; }
      .ddb-sum-v { font-size: 14px; font-weight: 800; line-height: 1.25; overflow-wrap: anywhere; }
      .ddb-sum-sub { display: flex; align-items: center; gap: 6px; margin-top: 4px; min-height: 19px; font-size: 11.5px; color: var(--text-muted); font-weight: 600; line-height: 1; }
      .ddb-grade { display: inline-block; font-weight: 800; color: var(--gc, #64748b); background: color-mix(in srgb, var(--gc, #64748b) 10%, transparent); border: 1px solid color-mix(in srgb, var(--gc, #64748b) 35%, transparent); border-radius: var(--radius-pill); padding: 0 7px; font-size: 12.5px; line-height: 19px; white-space: nowrap; }
      .ddb-hbars { display: flex; flex-direction: column; gap: 3px; margin-top: 6px; }
      .ddb-hbar { display: flex; align-items: center; gap: 5px; font-size: 10px; line-height: 1; }
      .ddb-hbar-l { width: 52px; flex-shrink: 0; color: var(--text-muted); font-weight: 600; }
      .ddb-hbar-t { flex: 1; height: 5px; border-radius: 99px; background: rgba(127,127,127,.18); overflow: hidden; }
      .ddb-hbar-f { display: block; height: 100%; border-radius: 99px; background: var(--accent); }
      .ddb-hbar-v { width: 20px; flex-shrink: 0; text-align: right; font-weight: 800; color: var(--text); }
      .ddb-card-note { margin: 0 14px 10px; font-size: 11.5px; color: var(--text-muted); background: var(--bg-alt); border-radius: 8px; padding: 7px 10px; }
      .ddb-card-foot { margin-top: auto; border-top: 1px solid var(--border); padding: 10px 14px; display: flex; align-items: center; justify-content: flex-end; }
      .ddb-board-btn { display: inline-flex; align-items: center; justify-content: center; gap: 6px; height: 32px; padding: 0 14px; font: inherit; font-size: 13px; font-weight: 700; line-height: 1; white-space: nowrap; color: var(--text); background: var(--card); border: 1px solid var(--border); border-radius: var(--radius-pill); cursor: pointer; }
      .ddb-board-btn:hover { border-color: var(--accent); }
      .ddb-empty { border: 1px dashed var(--border); border-radius: 12px; padding: 22px; text-align: center; color: var(--text-muted); font-size: 13px; grid-column: 1 / -1; }
      .ddb-back { display: inline-flex; align-items: center; gap: 6px; height: 32px; padding: 0 14px; font: inherit; font-size: 13px; font-weight: 700; line-height: 1; color: var(--text-muted); background: transparent; border: 1px solid var(--border); border-radius: var(--radius-pill); cursor: pointer; margin-bottom: 12px; }
      .ddb-back:hover { border-color: var(--accent); color: var(--text); }
      .ddb-board-head { padding: 4px 0 14px; }
      .ddb-board-head h3 { margin: 0 0 4px; font-size: 20px; font-weight: 800; overflow-wrap: anywhere; }
      .ddb-board-note { font-size: 12px; color: var(--text-muted); margin-top: 8px; }
      .ddb-board-meta { font-size: 12.5px; color: var(--text-muted); line-height: 1.45; overflow-wrap: anywhere; }
      /* ── Board: Photo Ledger columns (page-scoped; the shared
         dr-* board styles in dashboard.css belong to the draft room
         and are not touched). Kaedon's approved hybrid look,
         2026-12-11: each team is its own column card under a navy
         header, columns separated top to bottom with tight gaps,
         on the alt-surface scroll box. Every cell runs ONE shared
         template: a headshot rail filling the cell's full height at
         its left edge (clean and blank when no photo loads, never
         any initials), the name block vertically centered beside
         it (bold navy name wrapping by word, position in its site
         color plus team under it, the pick number in its own band
         at the cell's top-right), and the grade as a colored strip
         anchored at the cell's bottom (letter + verdict word), so
         strips line up across a round and no cell carries a pocket
         of dead white space. A sticky round rail rides the left
         edge and the navy team headers stick to the top while the
         board scrolls. The scroll box carries edge shadows that
         show only while more columns sit off that side, plus a
         sideways-scroll hint on narrow screens. Phone columns are
         108px on a 28px rail and the board bleeds toward the card
         edge (below).
         Sticky geometry: the scroll box itself carries NO padding
         (the 10px inset lives on .ddb-cols, which scrolls with the
         content). Padding on the scroll box left a window above the
         stuck headers and left of the stuck rail where scrolled
         cells showed through (R1 tops peeking over the navy bars,
         picks bleeding behind the R labels). The headers stick at
         top: -10px so they pin flush over that inset, fully opaque,
         above every cell; the rail sticks flush at left: 0 with a
         solid background on every rail cell and a higher z-index,
         and its corner cell caps the header row.
         Height: desktop max-height 846px = the 46px header + 8
         rounds of 96px cells (814px) plus the 10px top/bottom
         insets and a sliver of round 9 as a scroll affordance --
         up from 680px, which fit the header + only ~6 rounds. */
      .ddb-board-scroll { overflow: auto; min-width: 0; max-height: min(88vh, 846px); border: 1px solid var(--border); border-radius: 12px; padding: 0; background-color: var(--bg-alt); background-image: linear-gradient(to right, var(--bg-alt) 30%, transparent), linear-gradient(to left, var(--bg-alt) 30%, transparent), linear-gradient(to right, rgba(18,45,75,.18), transparent 16px), linear-gradient(to left, rgba(18,45,75,.18), transparent 16px); background-repeat: no-repeat; background-size: 28px 100%, 28px 100%, 14px 100%, 14px 100%; background-position: left center, right center, left center, right center; background-attachment: local, local, scroll, scroll; box-shadow: 0 1px 3px rgba(18,45,75,.05); overscroll-behavior: contain; scrollbar-width: thin; scrollbar-color: color-mix(in srgb, var(--accent) 45%, var(--border)) transparent; }
      .ddb-board-scroll::-webkit-scrollbar { height: 8px; width: 8px; }
      .ddb-board-scroll::-webkit-scrollbar-thumb { background: color-mix(in srgb, var(--accent) 45%, var(--border)); border-radius: 4px; }
      .ddb-board-scroll::-webkit-scrollbar-track { background: transparent; }
      .ddb-board-hint { display: none; font-size: 11px; font-weight: 600; color: var(--text-muted); text-align: right; margin: 6px 2px 0; }
      @media(max-width: 900px) { .ddb-board-hint { display: block; } }
      .ddb-cols { display: flex; gap: 4px; width: max-content; min-width: 100%; padding: 10px; box-sizing: border-box; }
      .ddb-railcol { flex: none; width: 34px; position: sticky; left: 0; z-index: 11; background: var(--bg-alt); }
      .ddb-railh { height: 46px; position: sticky; top: -10px; z-index: 12; background: var(--bg-alt); }
      .ddb-railcell { height: 96px; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 12px; color: var(--text); background: var(--bg-alt); }
      .ddb-col { flex: none; width: 168px; display: flex; flex-direction: column; background: var(--card); border: 1px solid color-mix(in srgb, var(--text) 18%, var(--card)); border-radius: 10px; box-shadow: 0 1px 3px rgba(18,45,75,.08); }
      .ddb-colh { position: sticky; top: -10px; z-index: 10; height: 46px; box-sizing: border-box; background: #122d4b; color: #fff; font-weight: 800; font-size: 12px; line-height: 1.25; padding: 8px; border-radius: 9px 9px 0 0; display: flex; align-items: flex-start; gap: 6px; }
      .ddb-colh-name { overflow-wrap: anywhere; min-width: 0; }
      .ddb-youpill { flex: none; display: inline-block; font-size: 9px; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; background: var(--info); color: #fff; border-radius: 5px; padding: 2px 7px; line-height: 1.3; }
      .ddb-bcell { position: relative; height: 96px; display: flex; flex-direction: column; border-top: 1px solid var(--border); overflow: hidden; background: var(--card); min-width: 0; }
      .ddb-bcell:last-child { border-radius: 0 0 9px 9px; }
      .ddb-bcell-mine { box-shadow: inset 0 0 0 2px var(--info); }
      .ddb-bcell-top { display: flex; gap: 8px; align-items: stretch; flex: 1; min-height: 0; }
      .ddb-bcell-photo { position: relative; flex: none; width: 64px; align-self: stretch; display: block; overflow: hidden; background: var(--accent-soft-2, #eef4fb); }
      .ddb-bcell-photo img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: center top; }
      .ddb-bcell-id { flex: 1; min-width: 0; align-self: center; padding: 13px 8px 4px 0; }
      .ddb-bcell-pick { position: absolute; top: 5px; right: 8px; font-size: 11px; font-weight: 700; color: var(--text-muted); font-variant-numeric: tabular-nums; letter-spacing: .02em; line-height: 1.2; white-space: nowrap; }
      .ddb-bcell-name { font-size: 13.5px; font-weight: 700; color: var(--text); line-height: 1.2; overflow-wrap: break-word; min-height: 32px; }
      .ddb-bcell-meta { display: flex; align-items: center; gap: 5px; font-size: 11.5px; color: var(--text-muted); font-weight: 600; white-space: nowrap; }
      .ddb-bcell-pos { font-weight: 800; color: var(--pos, #64748b); }
      .ddb-bcell-strip { padding: 4px 8px; font-size: 12px; font-weight: 600; white-space: nowrap; overflow: hidden; color: var(--gc, #64748b); background: color-mix(in srgb, var(--gc, #64748b) 10%, transparent); border-top: 2px solid var(--gc, #64748b); }
      .ddb-bcell-strip b { font-weight: 800; }
      .ddb-bcell-tagrow { display: flex; align-items: center; gap: 6px; padding: 3px 8px 5px; }
      .ddb-bcell-tagrow .br-tag-chip { margin-left: 0; }
      .ddb-bcell-taggrade { font-size: 11px; font-weight: 700; color: var(--text-muted); }
      /* BR tag chip: the shared component, same rules as the cheat
         sheet and draft room. Verb + confidence dot; evidence in a
         data-tip popover on hover / tap-focus. */
      .br-tag-chip { position: relative; display: inline-flex; align-items: center; gap: 5px; font-size: 10.5px; font-weight: 800; letter-spacing: .02em; padding: 1px 7px; border-radius: 6px; margin-left: 7px; white-space: nowrap; vertical-align: middle; cursor: help; flex: 0 0 auto; }
      .br-tag-chip:focus { outline: 2px solid var(--accent, #38bdf8); outline-offset: 1px; }
      .br-tag-fade { color: var(--loss, #b91c1c); background: color-mix(in srgb, var(--loss, #b91c1c) 14%, transparent); }
      .br-tag-buy { color: var(--win, #15803d); background: color-mix(in srgb, var(--win, #15803d) 14%, transparent); }
      .br-tag-upside { color: var(--accent, #38bdf8); background: color-mix(in srgb, var(--accent, #38bdf8) 14%, transparent); }
      .br-tag-dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; flex: 0 0 auto; }
      .br-tag-dot-medium { opacity: .55; }
      .br-tag-dot-speculative { opacity: .3; }
      .br-tag-chip::after { content: attr(data-tip); position: absolute; top: calc(100% + 6px); left: 0; width: max-content; max-width: 230px; background: var(--tooltip-bg, var(--card)); color: var(--tooltip-fg, var(--text)); border: 1px solid var(--tooltip-border, var(--border)); border-radius: var(--tooltip-radius, 10px); padding: var(--tooltip-pad, 8px 12px); font-size: var(--tooltip-fs, 12px); font-weight: 500; line-height: var(--tooltip-lh, 1.45); text-align: left; box-shadow: var(--tooltip-shadow, 0 8px 24px rgba(0,0,0,.28)); opacity: 0; pointer-events: none; transition: opacity .12s; z-index: 600; white-space: normal; }
      .br-tag-chip:hover::after, .br-tag-chip:focus::after { opacity: 1; }
      /* Phone board: 108px columns on a 28px rail, 3px gaps, the
         same shared cell template as desktop with a 36px photo
         rail and taller 108px cells (names wrap by word into the
         narrower column). The board bleeds 18px toward each card
         edge (the card sits 25px inside the viewport: 12px
         page-root padding + 1px border + 12px card padding),
         widening the board viewport so the rail plus three full
         teams fit across a 390px phone. Height: 46px header + 6
         rounds of 108px (694px) inside the 85vh cap, a round more
         than the old shared 680px cap fit at this cell size. */
      @media(max-width: 640px) {
        .ddb-board-scroll { margin-left: -18px; margin-right: -18px; border-left: none; border-right: none; border-radius: 0; padding: 0; max-height: min(85vh, 720px); }
        .ddb-cols { gap: 3px; padding: 6px; }
        .ddb-col { width: 108px; }
        .ddb-railcol { width: 28px; }
        .ddb-railh, .ddb-colh { top: -6px; }
        .ddb-railcell { height: 108px; }
        .ddb-bcell { height: 108px; }
        .ddb-bcell-top { gap: 5px; }
        .ddb-bcell-photo { width: 36px; }
        .ddb-bcell-id { padding: 14px 4px 4px 0; }
        .ddb-bcell-name { font-size: 11px; letter-spacing: -.2px; }
      }
      /* ── Pagination (the ti-* classes are styled only by the Trade
         Database page's own stylesheet, so this page carries its own;
         stacked on phones so the count line never collides with the
         page pills) ── */
      .ti-pagination { display: flex; align-items: center; justify-content: space-between; gap: 10px 16px; flex-wrap: wrap; margin: 18px 0 4px; padding-top: 14px; border-top: 1px solid var(--border); }
      .ti-pagination-info { font-size: 13px; color: var(--text-muted); font-weight: 600; }
      .ti-pagination-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
      .ti-pagination-btn { display: inline-flex; align-items: center; justify-content: center; gap: 5px; height: 36px; padding: 0 14px; font: inherit; font-size: 13px; font-weight: 700; line-height: 1; color: var(--text); background: var(--card); border: 1px solid var(--border); border-radius: 8px; cursor: pointer; }
      .ti-pagination-btn:hover:not(:disabled) { border-color: var(--accent); }
      .ti-pagination-btn:disabled { opacity: .45; cursor: not-allowed; }
      .ti-page-numbers { display: flex; gap: 5px; flex-wrap: wrap; }
      .ti-page-number { display: inline-flex; align-items: center; justify-content: center; min-width: 36px; height: 36px; padding: 0 8px; font: inherit; font-size: 13px; font-weight: 700; line-height: 1; color: var(--text); background: var(--card); border: 1px solid var(--border); border-radius: 8px; cursor: pointer; }
      .ti-page-number:hover { border-color: var(--accent); }
      .ti-page-number.active { background: var(--accent); border-color: var(--accent); color: #fff; }
      @media(max-width: 640px) {
        .ti-pagination { flex-direction: column; align-items: stretch; }
        .ti-pagination-info { text-align: center; }
        .ti-pagination-controls { justify-content: center; }
      }
      .ddb-adp-basis { font-size: 13px; color: var(--text); background: var(--bg-alt); border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px; margin-bottom: 12px; }
      .ddb-sort-group[hidden] { display: none; }
      .ddb-adp-scroll { overflow-x: hidden; }
      .ddb-adp-table { width: 100%; border-collapse: collapse; min-width: 0; }
      .ddb-adp-table th, .ddb-adp-table td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); font-size: 13px; }
      .ddb-adp-table th { font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--text-muted); white-space: nowrap; }
      .ddb-adp-num { white-space: nowrap; }
      .ddb-adp-big { font-weight: 800; color: var(--text); }
      .ddb-adp-tm { color: var(--text-muted); font-size: 12px; font-weight: 600; }
      @media(max-width: 640px) {
        .ddb-adp-table { table-layout: fixed; }
        .ddb-adp-table th, .ddb-adp-table td { padding: 6px 6px; font-size: 12px; white-space: nowrap; }
        .ddb-adp-table th { font-size: 10px; letter-spacing: .03em; }
        .ddb-adp-table th:nth-child(2), .ddb-adp-table td:nth-child(2) { width: 48px; }
        .ddb-adp-table th:nth-child(4), .ddb-adp-table td:nth-child(4) { width: 44px; }
        .ddb-adp-table th:nth-child(5), .ddb-adp-table td:nth-child(5) { width: 44px; }
        .ddb-adp-table td.ddb-adp-player { white-space: normal; overflow: visible; }
        .ddb-adp-player .ddb-adp-big { line-height: 1.3; }
        .ddb-adp-opt { display: none; }
        .ddb-adp-tm { font-size: 11px; }
      }
      /* Hit-area floor (44px rule, 2026-11-14): coarse pointers only.
         Tabs were 26px tall; board/back buttons carry a fixed 32px height. */
      @media (pointer: coarse) {
        .ddb-tab { min-height: 44px; }
        .ddb-board-btn, .ddb-back { min-height: 44px; }
        .ti-pagination-btn, .ti-page-number { min-height: 44px; min-width: 44px; }
        .ddb-filters-btn, .ddb-panel-clear, .ddb-panel-apply, .ddb-retry-btn { min-height: 44px; }
        .ddb-select { min-height: 44px; }
        .ddb-panel-close { min-width: 44px; min-height: 44px; }
        .ddb-active-chip button { min-width: 28px; min-height: 28px; }
      }
"""

_PAGE_JS = """
    (function() {
      let view = 'drafts'; // drafts | adp | board
      let boardDraftId = null;
      let currentPage = 1;
      let paginationData = null;
      let abortCtl = null;
      const state = { season: DDB_SEASON, draft_type: 'all', format: 'all',
                      league_type: 'all', num_teams: '', sort: 'recent', br_take: 'all' };
      const listEl = document.getElementById('ddbList');
      const statusEl = document.getElementById('ddbStatus');

      fetch('/api/draft-database/count')
        .then(r => r.ok ? r.json() : null)
        .then(d => { if (d && d.count) document.querySelectorAll('[data-draft-count]').forEach(el => { el.textContent = Number(d.count).toLocaleString(); }); })
        .catch(() => {});

      function esc(s) { return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
      function gradeColor(g) {
        if (!g) return '#64748b';
        if (g.charAt(0) === 'A') return '#16a34a';
        if (g.charAt(0) === 'B') return '#65a30d';
        if (g.charAt(0) === 'C') return '#d97706';
        return '#dc2626';
      }
      function params(page0) {
        const p = new URLSearchParams({ page: page0, limit: 20, sort: state.sort });
        if (state.season) p.set('season', state.season);
        if (state.draft_type !== 'all') p.set('draft_type', state.draft_type);
        if (state.format !== 'all') p.set('format', state.format);
        if (state.league_type !== 'all') p.set('league_type', state.league_type);
        if (state.num_teams) p.set('num_teams', state.num_teams);
        if (state.br_take && state.br_take !== 'all') p.set('br_take', state.br_take);
        return p;
      }
      // BR tag chip: the shared component (same markup/classes as the
      // cheat sheet and draft room). Verb + confidence dot, evidence
      // in a data-tip popover on hover / tap-focus.
      function brTagChipHtml(tag) {
        if (!tag || !tag.verb) return '';
        const cls = tag.verb === 'Fade' ? 'br-tag-fade' : tag.verb === 'Buy' ? 'br-tag-buy' : 'br-tag-upside';
        const conf = String(tag.confidence || 'Medium');
        // Draft-surface display verb: data "Buy" reads "Target".
        const dverb = tag.verb === 'Buy' ? 'Target' : tag.verb;
        let tip = 'BR ' + dverb + ' (' + conf + ' confidence)';
        const ev = (tag.evidence || []).filter(Boolean);
        if (ev.length) tip += ': ' + ev.join(' ');
        return '<span class="br-tag-chip ' + cls + '" tabindex="0" role="button" aria-label="' + esc(tip) + '" data-tip="' + esc(tip) + '">'
          + esc(dverb) + '<span class="br-tag-dot br-tag-dot-' + conf.toLowerCase() + '" title="' + esc(conf) + ' confidence"></span></span>';
      }
      function scoreLabel(s) { return ({ ppr: 'PPR', half: 'Half PPR', std: 'Standard' })[String(s || '').toLowerCase()] || ''; }
      function cap(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : ''; }

      function renderSkeletons() {
        let html = '';
        for (let i = 0; i < 4; i++) {
          html += '<div class="ddb-skel" aria-hidden="true"><div class="ddb-skel-line w60"></div><div class="ddb-skel-line w40"></div>' +
            '<div class="ddb-skel-cells"><div class="ddb-skel-line"></div><div class="ddb-skel-line"></div><div class="ddb-skel-line"></div></div></div>';
        }
        listEl.innerHTML = html;
      }

      function showListError() {
        listEl.innerHTML = '<div class="ddb-error" id="ddbListError"><h3>Couldn\\'t load drafts</h3>' +
          '<p>The draft list did not come back. Check your connection and try again.</p>' +
          '<button class="ddb-retry-btn" id="ddbRetryBtn">Try again</button></div>';
        document.getElementById('ddbRetryBtn').addEventListener('click', () => loadPage(currentPage));
      }

      function loadPage(page) {
        if (typeof page === 'string') {
          if (page === 'prev' && currentPage > 1) page = currentPage - 1;
          else if (page === 'next' && paginationData && paginationData.has_next) page = currentPage + 1;
          else return;
        }
        currentPage = page;
        if (abortCtl) abortCtl.abort();
        abortCtl = new AbortController();
        statusEl.textContent = '';
        renderSkeletons();
        document.getElementById('ddbPagination').style.display = 'none';
        return fetch('/api/draft-database?' + params(page - 1), { signal: abortCtl.signal })
          .then(r => r.json())
          .then(data => {
            if (data.error) throw new Error(data.error);
            const drafts = data.drafts || [];
            paginationData = data.pagination;
            document.getElementById('ddbSummary').textContent =
              Number(data.total || 0).toLocaleString() + ' Sleeper drafts';
            if (!drafts.length) {
              listEl.innerHTML = '<div class="ddb-empty">No Sleeper drafts match these filters yet. The corpus grows with every crawl; try a wider segment.</div>';
              document.getElementById('ddbPagination').style.display = 'none';
              return;
            }
            renderCards(drafts);
            updatePagination();
          })
          .catch(err => { if (err && err.name !== 'AbortError') showListError(); });
      }

      function superCell(label, pick, fam) {
        if (!pick) return '<div class="ddb-sum-item"><div class="ddb-sum-k">' + label + '</div><div class="ddb-sum-v">-</div><div class="ddb-sum-sub"></div></div>';
        const sub = [];
        if (pick.pick_no) sub.push('Pick ' + pick.pick_no);
        if (fam === 'performance' && pick.verdict) sub.push(esc(pick.verdict));
        else if (fam === 'at_draft' && pick.grade) sub.push('Grade ' + esc(pick.grade));
        return '<div class="ddb-sum-item"><div class="ddb-sum-k">' + label + '</div>' +
          '<div class="ddb-sum-v" title="' + esc(pick.name || '') + '">' + esc(pick.name || '-') + '</div>' +
          '<div class="ddb-sum-sub"><span>' + sub.join(' · ') + '</span></div></div>';
      }

      // Batch 5B horizon split: two thin sub-score bars (Compete =
      // standard composite, Outlook = value + construction only).
      // Shared by the list card's best-draft cell and the board's
      // team column headers; renders nothing without both scores.
      function horizonBars(x) {
        if (!x || x.compete == null || x.outlook == null) return '';
        function bar(lbl, v) {
          const w = Math.max(0, Math.min(100, v));
          return '<div class="ddb-hbar"><span class="ddb-hbar-l">' + lbl + '</span><span class="ddb-hbar-t"><span class="ddb-hbar-f" style="width:' + w + '%"></span></span><span class="ddb-hbar-v">' + Math.round(v) + '</span></div>';
        }
        return '<div class="ddb-hbars">' + bar('Compete', x.compete) + bar('Outlook', x.outlook) + '</div>';
      }

      function renderCards(drafts) {
        listEl.innerHTML = '';
        drafts.forEach(d => {
          // The API sends the canonical meta line (deduped, with the
          // date dropped when it contradicts the season); the local
          // build is only a fallback for older cached responses.
          const meta = d.meta || [
            d.season,
            d.num_teams ? d.num_teams + '-team' : '',
            d.is_superflex ? 'SF' : '1QB',
            d.league_format ? cap(d.league_format) : '',
            (d.draft_type && String(d.draft_type).toLowerCase() !== String(d.league_format || '').toLowerCase()) ? cap(d.draft_type) : '',
            scoreLabel(d.scoring_type),
            d.rounds ? d.rounds + ' rounds' : '',
          ].filter(Boolean).join(' · ');
          const bd = d.best_draft;
          const bestCell = bd
            ? '<div class="ddb-sum-item"><div class="ddb-sum-k">Best draft</div><div class="ddb-sum-v" title="' + esc(bd.team || '') + '">' + esc(bd.team || '-') + '</div><div class="ddb-sum-sub">' + (bd.grade ? '<span class="ddb-grade" style="--gc:' + gradeColor(bd.grade) + '">' + esc(bd.grade) + '</span>' : '') + '</div>' + horizonBars(bd) + '</div>'
            : '<div class="ddb-sum-item"><div class="ddb-sum-k">Best draft</div><div class="ddb-sum-v">-</div><div class="ddb-sum-sub"></div></div>';
          const card = document.createElement('article');
          card.className = 'ddb-card';
          card.innerHTML =
            '<div class="ddb-card-head"><div class="ddb-card-title" title="' + esc(d.league_name) + '">' + esc(d.league_name) + '</div><span class="ddb-plat">Sleeper</span></div>' +
            '<div class="ddb-card-meta">' + esc(meta) + '</div>' +
            '<div class="ddb-summary">' + bestCell +
              superCell('Biggest steal', d.biggest_steal, d.superlative_family) +
              superCell('Biggest bust', d.biggest_bust, d.superlative_family) +
            '</div>' +
            (d.performance_note ? '<div class="ddb-card-note">' + esc(d.performance_note) + '</div>' : '') +
            '<div class="ddb-card-foot"><button class="ddb-board-btn" data-board="' + esc(d.draft_id) + '">View board</button></div>';
          listEl.appendChild(card);
        });
        listEl.querySelectorAll('[data-board]').forEach(btn => {
          const id = btn.getAttribute('data-board');
          btn.addEventListener('click', () => openBoard(id));
          btn.addEventListener('pointerdown', () => prefetchBoard(id));
        });
        // Warm the first few boards during idle time so the common
        // tap (one of the top drafts) renders without a network wait.
        drafts.slice(0, 4).forEach(d => {
          const run = () => prefetchBoard(d.draft_id);
          if ('requestIdleCallback' in window) requestIdleCallback(run, { timeout: 2500 });
          else setTimeout(run, 700);
        });
      }

      function updatePagination() {
        if (!paginationData) return;
        const prev = document.getElementById('ddbPrevBtn');
        const next = document.getElementById('ddbNextBtn');
        prev.disabled = !paginationData.has_prev;
        next.disabled = !paginationData.has_next;
        const start = (paginationData.current_page - 1) * paginationData.per_page + 1;
        const end = Math.min(paginationData.current_page * paginationData.per_page, paginationData.total_players);
        document.getElementById('ddbPaginationText').textContent = 'Showing ' + start + '-' + end + ' of ' + paginationData.total_players + ' drafts';
        const nums = document.getElementById('ddbPageNumbers');
        nums.innerHTML = '';
        const maxPages = 5;
        let sp = Math.max(1, paginationData.current_page - 2);
        let ep = Math.min(paginationData.total_pages, sp + maxPages - 1);
        if (ep - sp < maxPages - 1) sp = Math.max(1, ep - maxPages + 1);
        for (let i = sp; i <= ep; i++) {
          const b = document.createElement('button');
          b.className = 'ti-page-number' + (i === paginationData.current_page ? ' active' : '');
          b.textContent = i;
          b.onclick = () => loadPage(i);
          nums.appendChild(b);
        }
        document.getElementById('ddbPagination').style.display = 'flex';
      }

      // ── Board ──
      // Canonical position colors (utils/draft_recap.py POS_COLORS);
      // K/DEF take the neutral slate. Used for the position word in
      // each cell's meta line; the grade strip takes gradeColor.
      const POS_COLORS = { QB: '#3b82f6', RB: '#22c55e', WR: '#f97316', TE: '#a855f7', K: '#64748b', DEF: '#64748b' };
      const VERDICT_COLORS = { Steal: '#16a34a', Hit: '#22c55e', 'As drafted': '#64748b', Reach: '#f59e0b', Bust: '#dc2626', Injured: '#64748b', 'No stats': '#94a3b8' };
      // Board payloads are prefetched (idle time for the top cards,
      // pointerdown for any card) so opening a draft usually renders
      // from an in-flight or finished fetch instead of a cold one.
      const boardFetches = new Map();
      function prefetchBoard(draftId) {
        if (!draftId || boardFetches.has(draftId)) return;
        const p = fetch('/api/draft-database/' + encodeURIComponent(draftId) + '/board')
          .then(r => r.json());
        p.catch(() => {});
        boardFetches.set(draftId, p);
      }
      function openBoard(draftId) {
        view = 'board';
        boardDraftId = draftId;
        // The board view widens the page card to near full width;
        // showList/setTab remove the class again.
        document.querySelector('.ddb-page-card').classList.add('ddb-board-open');
        // List-only chrome (tabs, filters, sort) leaves with the list.
        document.getElementById('ddbChrome').style.display = 'none';
        document.getElementById('ddbListView').style.display = 'none';
        document.getElementById('ddbAdpView').style.display = 'none';
        const bv = document.getElementById('ddbBoardView');
        bv.style.display = '';
        let skel = '<button class="ddb-back" id="ddbBackBtn">Back to drafts</button><div class="ddb-skel" aria-hidden="true"><div class="ddb-skel-line w40"></div>';
        for (let i = 0; i < 5; i++) skel += '<div class="ddb-skel-line"></div>';
        bv.innerHTML = skel + '</div>';
        document.getElementById('ddbBackBtn').addEventListener('click', showList);
        prefetchBoard(draftId);
        return boardFetches.get(draftId)
          .then(data => { if (data.error) throw new Error(data.error); renderBoard(data); })
          .catch(() => { bv.innerHTML = '<button class="ddb-back" id="ddbBackBtn">Back to drafts</button><div class="ddb-empty">This board could not be loaded.</div>'; document.getElementById('ddbBackBtn').addEventListener('click', showList); });
      }
      function renderBoard(data) {
        const bv = document.getElementById('ddbBoardView');
        const d = data.draft;
        const cols = data.teams.length;
        let html = '<button class="ddb-back" id="ddbBackBtn">Back to drafts</button>' +
          '<div class="ddb-board-head"><h3>' + esc(d.league_name) + '</h3>' +
          '<div class="ddb-board-meta">' + esc(d.meta || '') + '</div></div>';
        html += '<div class="ddb-board-scroll"><div class="ddb-cols">';
        html += '<div class="ddb-railcol"><div class="ddb-railh"></div>';
        data.rounds.forEach(row => {
          html += '<div class="ddb-railcell">R' + row.round + '</div>';
        });
        html += '</div>';
        data.teams.forEach((t, ti) => {
          html += '<div class="ddb-col"><div class="ddb-colh"><span class="ddb-colh-name">' + esc(t.name) + '</span>' + (t.is_you ? '<span class="ddb-youpill">You</span>' : '') + (t.grade ? '<span class="ddb-grade" style="--gc:' + gradeColor(t.grade) + '">' + esc(t.grade) + '</span>' : '') + '</div>' + horizonBars(t);
          data.rounds.forEach(row => {
            const c = row.cells[ti];
            if (!c) { html += '<div class="ddb-bcell ddb-bcell-empty"></div>'; return; }
            const pos = String(c.position || '').toUpperCase();
            const col = POS_COLORS[pos] || '#64748b';
            const pickLabel = c.pick_in_round ? row.round + '.' + String(c.pick_in_round).padStart(2, '0') : (c.pick_no || '');
            const gc = c.grade ? gradeColor(c.grade) : (VERDICT_COLORS[c.verdict] || '#64748b');
            html += '<div class="ddb-bcell' + (c.is_you ? ' ddb-bcell-mine' : '') + '">' +
              '<div class="ddb-bcell-top"><span class="ddb-bcell-photo">' +
              (c.headshot ? '<img src="' + esc(c.headshot) + '" alt="" loading="lazy" onerror="this.remove()">' : '') +
              '</span><div class="ddb-bcell-id"><span class="ddb-bcell-pick">' + esc(pickLabel) + '</span>' +
              '<div class="ddb-bcell-name">' + esc(c.name) + '</div>' +
              '<div class="ddb-bcell-meta"><span class="ddb-bcell-pos" style="--pos:' + col + '">' + esc(pos || '?') + '</span><span>' + esc(c.team || '') + '</span></div>' +
              '</div></div>' +
              ((c.grade || c.verdict) ? '<div class="ddb-bcell-strip" style="--gc:' + gc + '">' +
                (c.grade ? '<b>' + esc(c.grade) + '</b>' : '') +
                (c.grade && c.verdict ? ' ' : '') +
                (c.verdict ? esc(c.verdict) : '') +
                '</div>' : '') +
              // Frozen BR call on this pick (tag_at_pick), beside what
              // happened: the chip, plus its grade once graded.
              (c.tag_at_pick ? '<div class="ddb-bcell-tagrow">' + brTagChipHtml(c.tag_at_pick)
                + (c.tag_grade ? '<span class="ddb-bcell-taggrade">BR: ' + esc(c.tag_grade) + '</span>' : '') + '</div>' : '') +
              '</div>';
          });
          html += '</div>';
        });
        html += '</div></div>';
        if (cols > 4) html += '<div class="ddb-board-hint">Scroll sideways for all ' + cols + ' teams</div>';
        if (d.performance_note) html += '<div class="ddb-board-note">' + esc(d.performance_note) + '</div>';
        if (String(d.draft_type || '').toLowerCase() === 'startup') {
          html += '<div class="ddb-board-note">Startup grades are at-draft grades: each pick rated against startup ADP, the current dynasty market outlook for the seasons ahead. A startup is never graded on the season that was already being played when it ran.</div>';
        } else {
          html += '<div class="ddb-board-note">Grades rate what each pick returned for its cost once the season is played: the letter and the verdict come from the same score, a pick\\'s finish at his position versus where he was drafted at it. Before performance grades exist, the letter is the at-draft grade against market ADP.</div>';
        }
        bv.innerHTML = html;
        document.getElementById('ddbBackBtn').addEventListener('click', showList);
      }
      function showList() {
        view = 'drafts';
        document.querySelector('.ddb-page-card').classList.remove('ddb-board-open');
        document.getElementById('ddbChrome').style.display = '';
        document.getElementById('ddbBoardView').style.display = 'none';
        document.getElementById('ddbAdpView').style.display = 'none';
        document.getElementById('ddbListView').style.display = '';
        setTab('drafts');
      }

      // ── ADP ──
      function loadAdp() {
        const el = document.getElementById('ddbAdpBody');
        el.innerHTML = '<div class="ddb-status">Loading ADP...</div>';
        const p = params(0);
        return fetch('/api/draft-database/adp?' + p)
          .then(r => r.json())
          .then(data => {
            if (data.error) throw new Error(data.error);
            if (!data.items.length) {
              el.innerHTML = '<div class="ddb-adp-basis">' + esc(data.basis_line) + '</div><div class="ddb-empty">No ADP data for this segment yet.</div>';
              return;
            }
            let html = '<div class="ddb-adp-basis">' + esc(data.basis_line) + '</div>' +
              '<div class="ddb-adp-scroll"><table class="ddb-adp-table"><thead><tr><th>Player</th><th>ADP</th><th class="ddb-adp-opt">Avg round</th><th>High</th><th>Low</th><th class="ddb-adp-opt">Drafts</th><th class="ddb-adp-opt">Std dev</th></tr></thead><tbody>';
            data.items.forEach(it => {
              html += '<tr><td class="ddb-adp-player"><span class="ddb-adp-big">' + esc(it.name) + '</span>' + brTagChipHtml(it.br_tag) + ' <span class="ddb-adp-tm">' + esc([it.position, it.team].filter(Boolean).join(' · ')) + '</span></td>' +
                '<td class="ddb-adp-big ddb-adp-num">' + (it.adp != null ? it.adp.toFixed(1) : '-') + '</td>' +
                '<td class="ddb-adp-num ddb-adp-opt">' + (it.avg_round != null ? it.avg_round.toFixed(1) : '-') + '</td>' +
                '<td class="ddb-adp-num">' + (it.high_pick != null ? it.high_pick : '-') + '</td>' +
                '<td class="ddb-adp-num">' + (it.low_pick != null ? it.low_pick : '-') + '</td>' +
                '<td class="ddb-adp-opt">' + it.drafts + '</td>' +
                '<td class="ddb-adp-opt">' + (it.std_pick != null ? it.std_pick.toFixed(1) : '-') + '</td></tr>';
            });
            html += '</tbody></table></div>';
            el.innerHTML = html;
          })
          .catch(() => { el.innerHTML = '<div class="ddb-empty">ADP could not be loaded for this segment.</div>'; });
      }

      function setTab(t) {
        view = t;
        document.querySelector('.ddb-page-card').classList.remove('ddb-board-open');
        // ADP ordering is fixed by ADP itself, so the list Sort control
        // does nothing on that view: hide it there, restore on Drafts.
        document.getElementById('ddbSortGroup').hidden = (t === 'adp');
        document.querySelectorAll('.ddb-tab').forEach(b => b.classList.toggle('active', b.dataset.view === t));
        if (t === 'adp') {
          document.getElementById('ddbListView').style.display = 'none';
          document.getElementById('ddbBoardView').style.display = 'none';
          document.getElementById('ddbAdpView').style.display = '';
          loadAdp();
        } else {
          document.getElementById('ddbAdpView').style.display = 'none';
          document.getElementById('ddbBoardView').style.display = 'none';
          document.getElementById('ddbListView').style.display = '';
        }
      }
      document.querySelectorAll('.ddb-tab').forEach(b => b.addEventListener('click', () => setTab(b.dataset.view)));

      // ── Filter panel ──
      // Sort stays live in the toolbar; every other filter is
      // staged inside the panel and only reaches `state` on Show drafts
      // (or Clear all), so a half-edited sheet never reloads the list.
      const DEFAULT_FILTERS = { season: DDB_SEASON, draft_type: 'all', format: 'all',
                                league_type: 'all', num_teams: '', br_take: 'all' };
      let staged = Object.assign({}, DEFAULT_FILTERS);
      const panelEl = document.getElementById('ddbFilterPanel');
      const backdropEl = document.getElementById('ddbSheetBackdrop');
      const filtersBtn = document.getElementById('ddbFiltersBtn');
      const badgeEl = document.getElementById('ddbFiltersBadge');
      const chipsEl = document.getElementById('ddbActiveChips');
      const seasonSel = document.getElementById('ddbSeason');
      const CHIP_GROUPS = [
        ['ddb-dt', 'draft_type'], ['ddb-fm', 'format'],
        ['ddb-lt', 'league_type'], ['ddb-tm', 'num_teams'],
        ['ddb-bt', 'br_take'],
      ];

      function syncPanelFromStaged() {
        seasonSel.value = String(staged.season);
        CHIP_GROUPS.forEach(([cls, key]) => {
          document.querySelectorAll('.' + cls).forEach(x =>
            x.classList.toggle('active', x.dataset.v === String(staged[key])));
        });
      }
      function panelChipWire(cls, key) {
        document.querySelectorAll('.' + cls).forEach(b => b.addEventListener('click', () => {
          document.querySelectorAll('.' + cls).forEach(x => x.classList.toggle('active', x === b));
          staged[key] = b.dataset.v;
        }));
      }
      CHIP_GROUPS.forEach(([cls, key]) => panelChipWire(cls, key));
      seasonSel.addEventListener('change', function() { staged.season = this.value; });

      function activeFilters() {
        const out = [];
        if (String(state.season) !== String(DEFAULT_FILTERS.season)) out.push(['season', 'Season ' + state.season]);
        if (state.draft_type !== 'all') out.push(['draft_type', cap(state.draft_type)]);
        if (state.format !== 'all') out.push(['format', cap(state.format)]);
        if (state.league_type !== 'all') out.push(['league_type', state.league_type === 'sf' ? 'SF' : '1QB']);
        if (state.num_teams) out.push(['num_teams', state.num_teams + ' teams']);
        if (state.br_take !== 'all') out.push(['br_take', 'BR: ' + ({ fade: 'Fade', buy: 'Target', upside: 'Upside Shot' })[state.br_take]]);
        return out;
      }
      function refreshFilterChrome() {
        const act = activeFilters();
        badgeEl.hidden = !act.length;
        badgeEl.textContent = act.length || '';
        chipsEl.hidden = !act.length;
        chipsEl.innerHTML = '';
        act.forEach(([key, label]) => {
          const chip = document.createElement('span');
          chip.className = 'ddb-active-chip';
          chip.innerHTML = esc(label) + '<button type="button" aria-label="Remove filter"><span aria-hidden="true">&times;</span></button>';
          chip.querySelector('button').addEventListener('click', () => {
            state[key] = DEFAULT_FILTERS[key];
            staged[key] = DEFAULT_FILTERS[key];
            syncPanelFromStaged();
            refreshFilterChrome();
            reloadForFilters();
          });
          chipsEl.appendChild(chip);
        });
      }
      function reloadForFilters() {
        if (view === 'adp') loadAdp(); else if (view !== 'board') loadPage(1);
      }
      function openPanel() {
        staged = { season: state.season, draft_type: state.draft_type, format: state.format,
                   league_type: state.league_type, num_teams: state.num_teams, br_take: state.br_take };
        syncPanelFromStaged();
        panelEl.hidden = false;
        backdropEl.hidden = false;
        filtersBtn.setAttribute('aria-expanded', 'true');
        if (window.matchMedia('(max-width: 700px)').matches) document.body.style.overflow = 'hidden';
      }
      function closePanel() {
        panelEl.hidden = true;
        backdropEl.hidden = true;
        filtersBtn.setAttribute('aria-expanded', 'false');
        document.body.style.overflow = '';
      }
      filtersBtn.addEventListener('click', () => { if (panelEl.hidden) openPanel(); else closePanel(); });
      document.getElementById('ddbPanelClose').addEventListener('click', closePanel);
      backdropEl.addEventListener('click', closePanel);
      document.addEventListener('keydown', e => { if (e.key === 'Escape' && !panelEl.hidden) closePanel(); });
      document.getElementById('ddbApplyFilters').addEventListener('click', () => {
        Object.assign(state, staged);
        closePanel();
        refreshFilterChrome();
        reloadForFilters();
      });
      document.getElementById('ddbClearFilters').addEventListener('click', () => {
        staged = Object.assign({}, DEFAULT_FILTERS);
        Object.assign(state, DEFAULT_FILTERS);
        syncPanelFromStaged();
        refreshFilterChrome();
        reloadForFilters();
      });
      refreshFilterChrome();
      document.getElementById('ddbSort').addEventListener('change', function() {
        state.sort = this.value;
        loadPage(1);
      });
      window.ddbLoadPage = loadPage;

      // Targeted refresh: reload whichever view is on screen through
      // its own loader (list page, ADP, or the open draft board).
      // Filters and page live in the closure the loaders
      // read, so all of them are preserved.
      window.brPageRefresh = function() {
        // The loaders render their own error states and resolve, so
        // the hook checks for those states before claiming success.
        if (view === 'adp') return loadAdp().then(() => {
          const el = document.getElementById('ddbAdpBody');
          if (el && el.textContent.indexOf('could not be loaded') !== -1) throw new Error('adp load failed');
        });
        if (view === 'board' && boardDraftId) return openBoard(boardDraftId).then(() => {
          const bv = document.getElementById('ddbBoardView');
          if (bv && bv.textContent.indexOf('could not be loaded') !== -1) throw new Error('board load failed');
        });
        return loadPage(currentPage).then(() => {
          if (document.getElementById('ddbListError')) throw new Error('draft database load failed');
        });
      };
      loadPage(1);
    })();
"""


def _corpus_count():
    """Total completed drafts for the page header, rendered server-side
    so the header never sits on a placeholder while a fetch is in
    flight. Uses the same fingerprint cache as the list API; returns
    None when the DB is unreachable (the header then keeps its
    placeholder and the client fetch fills it, as before)."""
    try:
        f = parse_filters({})
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            return _cached_count(conn, f, None)
    except Exception:
        logger.debug("[draft-db] corpus count render failed", exc_info=True)
        return None


@draft_db_bp.route("/<platform>/<int:season>/<league_id>/draft-database")
def page_draft_database(platform: str, season: int, league_id: str):
    from app import render_page
    _season_opts = "".join(
        f'<option value="{y}"{" selected" if y == season else ""}>{y}</option>'
        for y in range(season + 1, season - 5, -1)
    )
    _count = _corpus_count()
    _count_label = f"{_count:,}" if _count is not None else "…"
    body_html = f"""
    <div class="card central ddb-page-card">
      <div class="card-header ddb-page-header">
        <h2>Draft Database</h2>
        <div class="ddb-page-sub">
          Explore real Sleeper drafts: full boards, at-draft grades, performance verdicts and ADP.
          <br><span data-draft-count>{_count_label}</span> completed Sleeper drafts indexed
        </div>
      </div>
      <div class="card-body ddb-page-body">
        <div id="ddbChrome">
        <div class="ddb-toolbar">
          <div class="ddb-tabs">
            <button class="ddb-tab active" data-view="drafts">Drafts</button>
            <button class="ddb-tab" data-view="adp">ADP</button>
          </div>
          <div class="ddb-toolbar-row">
            <button id="ddbFiltersBtn" class="ddb-filters-btn" aria-expanded="false" aria-controls="ddbFilterPanel">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" y1="2" y2="6" x2="14"/><line x1="8" y1="10" y2="14" x2="8"/><line x1="16" y1="18" y2="22" x2="16"/></svg> Filters
              <span id="ddbFiltersBadge" class="ddb-filters-badge" hidden></span>
            </button>
            <div class="ddb-sort-group" id="ddbSortGroup">
              <select id="ddbSort" class="ddb-select" aria-label="Sort">
                <option value="recent">Most recent</option>
                <option value="most_picks">Most picks</option>
                <option value="best_grade">Best grade</option>
              </select>
            </div>
          </div>
          <div id="ddbActiveChips" class="ddb-active-chips" hidden></div>
          <div id="ddbFilterPanel" class="ddb-filter-panel" hidden>
            <div class="ddb-panel-head">
              <span class="ddb-panel-title">Filters</span>
              <button id="ddbPanelClose" class="ddb-panel-close" aria-label="Close filters"><span class="ddb-panel-close-x" aria-hidden="true">&times;</span></button>
            </div>
            <div class="ddb-panel-groups">
              <div class="ddb-fgroup">
                <div class="ddb-fgroup-label">Season</div>
                <select id="ddbSeason" class="ddb-select">{_season_opts}</select>
              </div>
              <div class="ddb-fgroup">
                <div class="ddb-fgroup-label">Draft type</div>
                <div class="ddb-chip-row">
                  <button class="otc-day-filter ddb-dt active" data-v="all">All</button>
                  <button class="otc-day-filter ddb-dt" data-v="startup">Startup</button>
                  <button class="otc-day-filter ddb-dt" data-v="rookie">Rookie</button>
                  <button class="otc-day-filter ddb-dt" data-v="redraft">Redraft</button>
                </div>
              </div>
              <div class="ddb-fgroup">
                <div class="ddb-fgroup-label">League type</div>
                <div class="ddb-chip-row">
                  <button class="otc-day-filter ddb-fm active" data-v="all">All</button>
                  <button class="otc-day-filter ddb-fm" data-v="dynasty">Dynasty</button>
                  <button class="otc-day-filter ddb-fm" data-v="redraft">Redraft</button>
                  <button class="otc-day-filter ddb-fm" data-v="keeper">Keeper</button>
                </div>
              </div>
              <div class="ddb-fgroup">
                <div class="ddb-fgroup-label">Format</div>
                <div class="ddb-chip-row">
                  <button class="otc-day-filter ddb-lt active" data-v="all">All</button>
                  <button class="otc-day-filter ddb-lt" data-v="1qb">1QB</button>
                  <button class="otc-day-filter ddb-lt" data-v="sf">SF</button>
                </div>
              </div>
              <div class="ddb-fgroup">
                <div class="ddb-fgroup-label">Teams</div>
                <div class="ddb-chip-row">
                  <button class="otc-day-filter ddb-tm active" data-v="">All</button>
                  <button class="otc-day-filter ddb-tm" data-v="8">8</button>
                  <button class="otc-day-filter ddb-tm" data-v="10">10</button>
                  <button class="otc-day-filter ddb-tm" data-v="12">12</button>
                  <button class="otc-day-filter ddb-tm" data-v="14">14</button>
                  <button class="otc-day-filter ddb-tm" data-v="16">16</button>
                </div>
              </div>
              <div class="ddb-fgroup">
                <div class="ddb-fgroup-label">BR take (ADP view)</div>
                <div class="ddb-chip-row">
                  <button class="otc-day-filter ddb-bt active" data-v="all">All</button>
                  <button class="otc-day-filter ddb-bt" data-v="fade">Fade</button>
                  <button class="otc-day-filter ddb-bt" data-v="buy">Target</button>
                  <button class="otc-day-filter ddb-bt" data-v="upside">Upside Shot</button>
                </div>
              </div>
            </div>
            <div class="ddb-panel-foot">
              <button id="ddbClearFilters" class="ddb-panel-clear">Clear all</button>
              <button id="ddbApplyFilters" class="ddb-panel-apply">Show drafts</button>
            </div>
          </div>
        </div>
        </div>
        <div id="ddbSheetBackdrop" class="ddb-sheet-backdrop" hidden></div>

        <div id="ddbListView">
          <div id="ddbStatus" class="ddb-status"></div>
          <div id="ddbSummary" class="ddb-summary-line"></div>
          <div id="ddbList" class="ddb-list"></div>
          <div id="ddbPagination" class="ti-pagination" style="display:none;">
            <div class="ti-pagination-info"><span id="ddbPaginationText"></span></div>
            <div class="ti-pagination-controls">
              <button id="ddbPrevBtn" class="ti-pagination-btn" onclick="ddbLoadPage('prev')">&#8249; Previous</button>
              <div id="ddbPageNumbers" class="ti-page-numbers"></div>
              <button id="ddbNextBtn" class="ti-pagination-btn" onclick="ddbLoadPage('next')">Next &#8250;</button>
            </div>
          </div>
        </div>
        <div id="ddbBoardView" style="display:none;"></div>
        <div id="ddbAdpView" style="display:none;"><div id="ddbAdpBody"></div></div>
      </div>
    </div>
    <style>{_PAGE_CSS}</style>
    <script>const DDB_SEASON = {season};</script>
    <script>{_PAGE_JS}</script>
    """
    return render_page(
        "Fantasy Football Draft Database - Real Sleeper Draft Boards and ADP | BR Fantasy",
        league_id, "draft-database", body_html, platform, season,
        description=(
            "Browse completed Sleeper drafts with full boards, at-draft grades, "
            "performance verdicts and segment ADP for dynasty, redraft and keeper leagues."
        ),
    )


@draft_db_bp.route("/draft-database")
def page_draft_database_guest():
    from app import get_nfl_state
    nfl_state = get_nfl_state() or {}
    current_season = int(nfl_state.get("season") or datetime.now().year)
    return page_draft_database(platform="sleeper", season=current_season,
                               league_id=None)
