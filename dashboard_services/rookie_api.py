"""
Rookie prospect API blueprint.

Endpoints:
    GET  /api/prospects/rankings?year=2026&pos=WR&league_type=1qb
         (?year=<past class> serves that class's archive board when the
         pipeline never stored it; ?year=all serves every class on one
         board, ranked together by grade)
    GET  /api/prospects/player/<player_id>
         (archive players carry ARCHIVE_<year>_<pos>_<name-slug> ids
         and resolve to the archive detail branch)
    GET  /api/prospects/active-class
    GET  /api/prospects/class-strength
    GET  /api/prospects/class-strength/curves
    POST /api/prospects/prospects        (add/update one or more prospects)
    POST /api/prospects/refresh          (triggers pipeline re-run)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from typing import Any

from flask import Blueprint, Response, current_app, jsonify, request

from dashboard_services.admin_auth import admin_required
from utils.core import ordinal as _ordinal

log = logging.getLogger(__name__)

rookie_bp = Blueprint("prospects", __name__, url_prefix="/api/prospects")

# In-memory cache so we don't re-run the pipeline on every page load.
# Invalidated on refresh or on first hit per process.
_cache: dict[Any, list[dict[str, Any]]] = {}

# FantasyCalc ADP fallback - keyed by ("sf"|"1qb", YYYY-MM-DD), lives for the day.
_FC_ADP_CACHE: dict[tuple, list] = {}


def _nfl_draft_complete(draft_year: int) -> bool:
    from data_building.rookie_pipeline.pipeline import is_draft_complete
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            return is_draft_complete(draft_year, conn)
    except Exception:
        return is_draft_complete(draft_year)


def _get_rankings(draft_year: int) -> list[dict[str, Any]]:
    draft_done = _nfl_draft_complete(draft_year)
    cache_key = (draft_year, draft_done)
    if cache_key not in _cache:
        from data_building.rookie_pipeline.pipeline import get_rookie_rankings_from_db
        rows = get_rookie_rankings_from_db(draft_year, filter_undrafted=draft_done)
        _cache[cache_key] = rows
        # Auto-link unlinked prospects in the background so future requests
        # can use sleeper_id directly without falling back to name matching.
        _auto_link_unlinked(rows)
    return _cache[cache_key]


def _normalize_player_name(n: str) -> str:
    """Name normalization shared by the players_index lookups
    (_auto_link_unlinked, the comp-headshot resolver): lowercase,
    strip ' . and -, drop generational suffixes (jr/sr/ii/iii/iv),
    collapse whitespace."""
    import re as _re
    n = (n or "").lower()
    n = _re.sub(r"['\.\-]", "", n)
    n = _re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", n)
    return _re.sub(r"\s+", " ", n).strip()


def _auto_link_unlinked(rows: list[dict[str, Any]]) -> None:
    """
    For every prospect row missing sleeper_id, attempt a name-based match
    against players_index.json.  Persists successful matches to the DB and
    updates the in-memory row in place so the current request also benefits.
    Runs silently - any failure is a no-op.
    """
    unlinked = [r for r in rows if not r.get("sleeper_id")]
    if not unlinked:
        return

    try:
        import json as _json
        from utils.paths import CACHE_DIR as _CD
        _pi_path = _CD / "players_index.json"
        if not _pi_path.exists():
            return
        _pi = _json.loads(_pi_path.read_text())

        _norm = _normalize_player_name

        # Build norm_name -> sleeper_id map from players_index
        _name_to_sid: dict[str, str] = {}
        for _sid, _pdata in _pi.items():
            _pn = _pdata.get("name", "")
            if _pn:
                _name_to_sid[_norm(_pn)] = _sid

        links: dict[str, str] = {}  # prospect player_id -> sleeper_id
        for row in unlinked:
            prospect_name = row.get("name", "")
            if not prospect_name:
                continue
            sid = _name_to_sid.get(_norm(prospect_name))
            if sid:
                row["sleeper_id"] = sid
                links[row["player_id"]] = sid

        if not links:
            return

        # Persist links to DB (best-effort)
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                for pid, sid in links.items():
                    conn.execute(
                        "UPDATE rookie_prospects SET sleeper_id = %s, updated_at = NOW() "
                        "WHERE player_id = %s AND sleeper_id IS NULL",
                        (sid, pid),
                    )
                conn.commit()
            log.info("[rookie_api] Auto-linked %d unlinked prospects", len(links))
        except Exception as db_exc:
            log.debug("[rookie_api] Auto-link DB persist skipped: %s", db_exc)

    except Exception as exc:
        log.debug("[rookie_api] _auto_link_unlinked error: %s", exc)


def _safe_float(v, default=None):
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _row_to_dict(row: dict) -> dict:
    """Serialise a row dict to JSON-safe types."""
    out = {}
    for k, v in row.items():
        if hasattr(v, "isoformat"):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


# ── Draft capital as DISPLAY context (model 3.7+) ────────────────────────────
# Grades are capital-free talent grades: score_prospect never reads the
# mock-draft consensus, and rows graded under 3.7 store no capital bullet
# in key_reasons and a NULL capital_delta. The projected pick still
# surfaces for the reader, assembled here at the display layer from the
# stored consensus metadata the rankings row already carries
# (rookie_mock_draft_consensus, joined in get_rookie_rankings_from_db).
# Nothing in this section feeds any grade field.

def _capital_display_note(row: dict) -> str | None:
    """The projected-pick line for the modal's scouting notes, built from
    stored mock-draft consensus metadata on the rankings row. Mirrors the
    wording the grading model embedded in key_reasons at grade time
    before 3.7 removed capital from the model entirely."""
    pick = row.get("projected_pick")
    if pick is None:
        return None
    try:
        pick = int(round(float(pick)))
    except (TypeError, ValueError):
        return None
    rnd = row.get("projected_round")
    try:
        rnd = int(rnd) if rnd is not None else None
    except (TypeError, ValueError):
        rnd = None
    if rnd is None:
        rnd = (pick - 1) // 32 + 1
    note = f"Projected pick #{pick} (Round {rnd})"
    n_mocks = row.get("num_mocks_used")
    try:
        n_mocks = int(n_mocks) if n_mocks is not None else 0
    except (TypeError, ValueError):
        n_mocks = 0
    if n_mocks >= 1:
        note += f" across {n_mocks} mock draft" + ("s" if n_mocks != 1 else "")
        conf = _safe_float(row.get("consensus_confidence"))
        if n_mocks >= 3 and conf is not None:
            note += f", {conf:.0f}% consensus"
    return note


def _with_capital_note(d: dict) -> dict:
    """Append the capital display note to a payload row's key_reasons.

    Rows graded before 3.7 already carry the line inside the stored
    key_reasons; never duplicate it. Mutates and returns the given dict —
    callers pass their response copy, never the cached rankings row.
    Only key_reasons changes; every grade field is left untouched.
    """
    note = _capital_display_note(d)
    if not note:
        return d
    existing = d.get("key_reasons") or ""
    # Notes v5: a row whose stored note already carries the
    # scout-fact draft line (the pick as a fact, or board
    # standing in words) states the draft content in the note
    # itself, so the bare display append would double it. The
    # draft-fact bullets use a fixed set of phrasings no base
    # note uses, so their presence is the bridged marker.
    _low = str(existing).lower()
    if any(m in _low for m in (
            "was drafted", "overall pick", "went undrafted",
            "deep board", "big boards", "boards are split",
            "capital")):
        return d
    for line in str(existing).split("\n"):
        text = line.strip().lstrip("•·-* ").strip()
        if text.startswith("Projected pick #") or text.startswith("Drafted: Pick #"):
            return d
    d["key_reasons"] = (
        (str(existing).rstrip("\n") + "\n") if existing else ""
    ) + "• " + note
    return d


# ── Charted film as DISPLAY context (Film Room) ─────────────────────────────
# A scout's charted film is first-hand evidence on a player's file.
# When a trait has been charted on enough plays to qualify in the
# Film Room (25+, the room's own minimum) and the pooled read lands
# in an extreme band, it earns one scouting-note bullet here,
# assembled at serve time from the film tables: the stored
# key_reasons are never rewritten and no grade field is touched.
# Mid-band traits write nothing. When two scouts qualify the same
# trait in opposite directions the trait is contested and writes
# nothing either: silence beats a coin flip.

FILM_NOTE_STRENGTH_MIN = 8.5
FILM_NOTE_WEAKNESS_MAX = 4.0

# (strength bullet, weakness bullet) per charted trait, in the
# scout voice of the stored notes: the trait quality in words with
# the observable behind it. No numbers, no mechanism, no grade
# talk — the notes lint in tests/test_film_notes_pipe.py pins
# every line.
_FILM_TRAIT_NOTES: dict[str, tuple[str, str]] = {
    # QB
    "Processing and reads": (
        "On film he processes the whole field: works through his "
        "progressions quickly and throws with anticipation before "
        "his receivers come open.",
        "On film his processing is a real concern: he locks onto "
        "his first read, comes off it late, and throws after "
        "windows have closed."),
    "Pocket movement and pressure response": (
        "On film he is comfortable in a muddy pocket: slides away "
        "from pressure without dropping his eyes and resets to "
        "throw.",
        "On film pressure unsettles him: he drifts backward or "
        "bails early instead of climbing, and his throws fall "
        "apart as the pocket moves."),
    "Accuracy and placement": (
        "On film his ball placement is a strength: throws arrive "
        "on the correct shoulder and lead receivers into space.",
        "On film his accuracy is erratic: routine throws sail or "
        "arrive behind receivers, and the placement costs yards "
        "after the catch."),
    "Decision-making": (
        "On film he protects the football: takes the profit "
        "underneath and rarely throws into coverage he has "
        "already read.",
        "On film his decision-making needs coaching: he forces "
        "throws into tight coverage and puts the ball in danger "
        "too often."),
    "Arm talent": (
        "On film the arm is a weapon: he drives the ball to the "
        "far sideline and fits throws into closing windows "
        "downfield.",
        "On film his arm limits the offense: deep outs hang in "
        "the air, and downfield throws lose their energy before "
        "they arrive."),
    "Playmaking and mobility": (
        "On film he creates outside structure: extends plays with "
        "his legs and stays a throwing threat on the move.",
        "On film there is little playmaking when the play breaks "
        "down: he is a stationary target in the pocket and offers "
        "nothing as a runner."),
    # RB
    "Vision and decisions": (
        "On film his vision is a genuine asset: he presses the "
        "hole, sets up his blocks, and cuts at the right moment.",
        "On film his vision is a liability: he misses open lanes "
        "and runs into traffic that patience would have avoided."),
    "Burst and long speed": (
        "On film he is explosive: top speed arrives in a hurry, "
        "and he has the long speed to finish runs in the open "
        "field.",
        "On film he lacks a second gear: defenders catch him from "
        "behind in the open field and long runs go unfinished."),
    "Contact balance and finish": (
        "On film he runs through contact: he absorbs hits without "
        "going down and finishes his runs falling forward.",
        "On film he goes down too easily: first contact ends runs "
        "that his frame should power through."),
    "Elusiveness": (
        "On film he is slippery in space: the first defender "
        "misses in tight quarters and he strings moves together.",
        "On film he is a straight-line runner: he rarely makes "
        "anyone miss and needs the run blocked clean to gain "
        "ground."),
    "Receiving": (
        "On film he is a natural receiver out of the backfield: "
        "clean hands, and he turns upfield in one motion.",
        "On film his receiving is a weakness: he fights the ball "
        "and offers little beyond a checkdown."),
    "Pass protection": (
        "On film his pass protection is a real asset: he steps "
        "up, squares rushers, and holds his ground.",
        "On film his pass protection is a liability: rushers run "
        "through or around him, which will keep him off the field "
        "on passing downs."),
    # WR
    "Release": (
        "On film his release is a genuine weapon: he wins off the "
        "line with his footwork and hands, and press coverage "
        "rarely disrupts the route.",
        "On film his release is a problem: press coverage jams "
        "him at the line and too many routes start late and "
        "crowded."),
    "Route craft and separation": (
        "On film separation comes easily: he stems routes with "
        "purpose and snaps out of his breaks with room to work.",
        "On film he struggles to separate: routes round off at "
        "the top and defenders stay attached through the break."),
    "Hands and contested catch": (
        "On film his hands are a strength: he catches through "
        "contact and wins the ball in traffic.",
        "On film his hands are a concern: catchable balls hit "
        "the ground and he loses too many contested situations."),
    "Yards after catch": (
        "On film he is dangerous after the catch: short throws "
        "turn into long gains behind his balance and burst.",
        "On film there is little after the catch: the first "
        "defender ends the play where the ball arrives."),
    "Ball tracking and body control": (
        "On film he tracks the deep ball naturally: adjusts to "
        "throws in flight and controls his body along the "
        "boundary.",
        "On film his ball tracking is shaky: he misjudges throws "
        "over his shoulder and loses speed whenever he has to "
        "adjust."),
    "Blocking": (
        "On film his blocking is a plus: he stalks defenders, "
        "engages with effort, and sustains long enough for runs "
        "to break.",
        "On film his blocking is a liability: he gives ground on "
        "the perimeter and the effort comes and goes."),
    # TE
    "Inline blocking": (
        "On film his inline blocking is a strength: he seals the "
        "edge, moves defenders off the ball, and finishes what "
        "he starts.",
        "On film his inline blocking is a liability: edge "
        "defenders cross his face and collapse the runs aimed "
        "behind him."),
    "Route running and separation": (
        "On film he runs routes like a receiver: separates on "
        "option routes and presents a clean target up the seam.",
        "On film separation is hard work for him: linebackers "
        "run with him and his breaks create no space."),
    "Versatility and alignment usage": (
        "On film his versatility shows up everywhere: he lines "
        "up inline, in the slot, and out wide without changing "
        "the shape of the offense.",
        "On film his alignment tells the defense the plan: he "
        "lines up in one spot and lets coverages key on the "
        "formation."),
}


def _film_note_bullets(player_ref) -> list[str]:
    """The charted-film bullets for one player: at most two, the
    strongest qualifying strength first, then the clearest
    qualifying weakness. A trait qualifies when at least one
    scout's pooled film read on it reaches the Film Room's own
    25-play minimum in an extreme band; a trait qualified in
    opposite directions by different scouts is contested and
    earns no bullet. [] for an uncharted player, a player with
    no qualifying trait, or any film-store failure.
    """
    if not player_ref:
        return []
    try:
        from dashboard_services import film_room
        pooled = film_room.pooled_grades_by_scout(player_ref)
    except Exception:
        return []
    strength: dict[str, float] = {}
    weakness: dict[str, float] = {}
    for grades in (pooled or {}).values():
        for row in grades.get("traits") or []:
            if not row.get("qualifying") or row.get("grade") is None:
                continue
            trait = row.get("trait")
            grade = float(row["grade"])
            if grade >= FILM_NOTE_STRENGTH_MIN:
                strength[trait] = max(grade, strength.get(trait, grade))
            elif grade < FILM_NOTE_WEAKNESS_MAX:
                weakness[trait] = min(grade, weakness.get(trait, grade))
    for trait in set(strength) & set(weakness):
        del strength[trait]
        del weakness[trait]
    out: list[str] = []
    if strength:
        trait = sorted(strength.items(),
                       key=lambda kv: (-kv[1], kv[0]))[0][0]
        text = (_FILM_TRAIT_NOTES.get(trait) or (None, None))[0]
        if text:
            out.append(text)
    if weakness:
        trait = sorted(weakness.items(),
                       key=lambda kv: (kv[1], kv[0]))[0][0]
        text = (_FILM_TRAIT_NOTES.get(trait) or (None, None))[1]
        if text:
            out.append(text)
    return out


def _with_film_notes(d: dict, player_ref) -> dict:
    """Prepend the charted-film bullets to a payload's key_reasons.

    Prepended, not appended like the capital note: the notes
    renderers cap the section at five lines, and charted film is
    the evidence the section exists to surface, so a film bullet
    must never be the line the cap hides. Mutates and returns the
    given dict — callers pass their response copy, never a cached
    rankings row. A player with no qualifying film gets his
    key_reasons back byte-identical.
    """
    bullets = _film_note_bullets(player_ref)
    if not bullets:
        return d
    existing = d.get("key_reasons") or ""
    head = "\n".join("• " + b for b in bullets)
    d["key_reasons"] = head + (("\n" + str(existing)) if existing else "")
    return d


# ── Prospect redesign: detail helpers ─────────────────────────────────────────
# The Advanced metrics section shows ONLY metrics the pipeline actually stores.
# Raw values come straight from the DB tables; grades are simple documented
# 0-100 display scalings for the bars/radar (they are not model scores).

_BREAKOUT_DOM_THRESH = {"WR": 0.25, "RB": 0.275, "TE": 0.12}
_COMPOSITE_COL_CANDIDATES = (
    "composite_stars", "recruit_stars", "stars_247", "recruiting_stars",
)
_composite_col_cache: dict[str, Any] = {}


def _clip100(v):
    # Display grades: one decimal, capped below 100 (no one grades a 100).
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    return round(max(0.0, min(99.9, v)), 1)


def _grade_dominator(d):
    # Average (0.20) -> C (75); 0.35+ elite -> 99.9.
    if d is None:
        return None
    return _clip100(d / 0.267 * 100.0)


_BREAKOUT_AGE_DISPLAY = (
    # (age, grade) anchors for DISPLAY grading. An average breakout age
    # (~20.5-21) reads as C, not F. The model's linear component scale in
    # prospect_model is untouched; this only affects the modal's letter.
    (18.5, 100.0), (19.0, 97.0), (19.5, 90.0), (20.0, 85.0),
    (20.5, 78.0), (21.0, 70.0), (21.5, 60.0), (22.0, 50.0), (22.5, 40.0),
)


def _grade_breakout_age(age, pos):
    if age is None:
        return None
    try:
        a = float(age)
    except (TypeError, ValueError):
        return None
    if (pos or "").upper() == "QB":
        a -= 0.7  # QBs break out later; grade on a shifted scale
    pts = _BREAKOUT_AGE_DISPLAY
    if a <= pts[0][0]:
        return 100.0
    for (a0, g0), (a1, g1) in zip(pts, pts[1:]):
        if a <= a1:
            return _clip100(g0 + (g1 - g0) * (a - a0) / (a1 - a0))
    return _clip100(pts[-1][1])


def _grade_ypr(v):
    return _clip100(v / 18.0 * 100.0) if v is not None else None


def _grade_ypc(v):
    return _clip100(v / 7.0 * 100.0) if v is not None else None


def _grade_market_share(v):
    # Average (0.20) -> C (75); 0.35+ elite -> 99.9.
    return _clip100(v / 0.267 * 100.0) if v is not None else None


def _grade_speed_score(v):
    return _clip100(v / 120.0 * 100.0) if v is not None else None


def _grade_cmp(v):
    return _clip100(v / 70.0 * 100.0) if v is not None else None


def _grade_td_int(v):
    # Average (2.0) -> C (75); 4.0+ elite -> 99.9.
    return _clip100(v / 2.67 * 100.0) if v is not None else None


def _grade_scrim(v):
    # Average (80 yds/gm) -> C (75); 140+ elite -> 99.9.
    return _clip100(v / 106.7 * 100.0) if v is not None else None


def _grade_aya(v):
    # Adjusted yards per attempt; 10.5+ is elite college efficiency.
    return _clip100(v / 10.5 * 100.0) if v is not None else None


def _grade_td_share(v):
    # Average (0.15) -> C (75); 0.30+ elite -> 99.9.
    return _clip100(v / 0.20 * 100.0) if v is not None else None


def _grade_ypa(v):
    return _clip100(v / 9.5 * 100.0) if v is not None else None


def _grade_tpg(v):
    # Average (6.5) -> C (75); 10+ elite -> 99.9.
    return _clip100(v / 8.67 * 100.0) if v is not None else None


def _grade_catch_rate(v):
    # Catch rate; 75%+ is elite hands.
    return _clip100(v / 0.75 * 100.0) if v is not None else None

def _rescale_mid_to_c(v):
    """Rescale a 0-100 model score so average (50) -> C (75).

    Used for Efficiency/Production/WEPA which are raw model outputs
    where 50 is mid-pack, not failing.
    """
    if v is None:
        return None
    try:
        v = float(v)  # psycopg NUMERIC arrives as Decimal; Decimal - float raises
    except (TypeError, ValueError):
        return None
    return _clip100(50.0 + (v - 50.0) * 0.5)


def _compute_breakout(seasons, age, position):
    """(breakout_age, breakout_season) for the first breakout season.

    Mirrors the model's breakout-age logic (prospect_model). QBs use the
    pass-yard share proxy (>= 60% of team yards) since receiving dominator is
    meaningless for them. (None, None) when the player never broke out.
    """
    if not seasons or age is None:
        return None, None
    pos = (position or "").upper()
    try:
        cur_age = float(age)
    except (TypeError, ValueError):
        return None, None
    ordered = sorted(seasons, key=lambda s: s.get("season") or 0)
    if not ordered:
        return None, None
    try:
        current_year = int(ordered[-1].get("season") or 0)
    except (TypeError, ValueError):
        return None, None
    if current_year <= 0:
        return None, None
    for s in ordered:
        try:
            s_year = int(s.get("season") or 0)
        except (TypeError, ValueError):
            continue
        if s_year <= 0:
            continue
        broke_out = False
        if pos == "QB":
            try:
                team_yds = float(s.get("team_total_yards") or 0)
                broke_out = team_yds > 0 and float(s.get("pass_yards") or 0) / team_yds >= 0.60
            except (TypeError, ValueError):
                broke_out = False
        else:
            thresh = _BREAKOUT_DOM_THRESH.get(pos)
            try:
                broke_out = thresh is not None and float(s.get("dominator_rating") or 0) >= thresh
            except (TypeError, ValueError):
                broke_out = False
        if broke_out:
            return round(cur_age - (current_year - s_year), 1), s_year
    return None, None


def _compute_breakout_age(seasons, age, position):
    """Age in the first season the player hit the breakout threshold."""
    return _compute_breakout(seasons, age, position)[0]


def _composite_col(conn) -> Any:
    """Name of the 247-composite stars column if the parallel track added one."""
    if "col" in _composite_col_cache:
        return _composite_col_cache["col"]
    col = None
    try:
        row = conn.execute(
            """SELECT column_name FROM information_schema.columns
               WHERE table_name = 'rookie_prospects'
                 AND column_name = ANY(%s) LIMIT 1""",
            (list(_COMPOSITE_COL_CANDIDATES),),
        ).fetchone()
        if row:
            col = row["column_name"]
    except Exception:
        col = None
    _composite_col_cache["col"] = col
    return col


def _fmt_pct1(v):
    try:
        return "%d%%" % round(float(v) * 100)
    except (TypeError, ValueError):
        return None


def _fmt1(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return ("%g" % round(f, 1))


def _fmt_rate(v):
    """One-decimal format for per-play / per-game rate rows (Yds/Att,
    AY/A, Yds/Rec, ...). _fmt1's %g strips the trailing zero, so the
    same rate printed as "9.0" in a scouting note showed as "10" here
    (2026-12-01 audit); rate rows always carry the decimal."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f"{f:.1f}"


def _season_shares(s):
    """(dominator, yard_share, td_share) for one stored season row.

    Dominator prefers the stored rating; when absent it is derived with
    the pipeline's own definition: 0.65 * yard share + 0.35 * TD share.
    """
    ys = _safe_float(s.get("market_share_yards"))
    ts = _safe_float(s.get("market_share_tds"))
    dom = _safe_float(s.get("dominator_rating"))
    if dom is None and ys is not None and ts is not None:
        dom = 0.65 * ys + 0.35 * ts
    return dom, ys, ts


def _advanced_season_rows(seasons):
    """Per-season advanced rows for the detail payload (v3.2).

    Shares are fractions (0-1); per-game rates use the season's own games
    played so partial seasons stay honest.
    """
    out = []
    for s in sorted(seasons or [], key=lambda x: _safe_float(x.get("season"), 0) or 0):
        dom, ys, ts = _season_shares(s)
        gp = _safe_float(s.get("games_played"))

        def _pg(v, gp=gp):
            return round(v / gp, 2) if (v is not None and gp) else None

        out.append({
            "season": s.get("season"),
            "dominator": round(dom, 4) if dom is not None else None,
            "yard_share": round(ys, 4) if ys is not None else None,
            "td_share": round(ts, 4) if ts is not None else None,
            "yds_per_reception": _safe_float(s.get("yds_per_reception")),
            "receptions_per_game": _pg(_safe_float(s.get("receptions"))),
            "rec_yards_per_game": _pg(_safe_float(s.get("receiving_yards"))),
            "rec_tds_per_game": _pg(_safe_float(s.get("receiving_tds"))),
        })
    return out


def _advanced_marks(seasons):
    """Best/career marks for the detail payload (v3.2).

    Career shares are the mean of the season shares; career dominator is
    recomposed from them (0.65 yard + 0.35 TD). Career Yds/Rec is total
    receiving yards over total receptions. Latest rates come from the
    most recent season. Shares are fractions; the TD-over-yard gap is in
    percentage points.
    """
    marks = {
        "best_dominator": None,
        "best_dominator_season": None,
        "career_dominator": None,
        "career_yds_per_rec": None,
        "latest_rec_yards_per_game": None,
        "latest_rec_tds_per_game": None,
        "latest_season": None,
        "td_share_over_yard_share_pts": None,
    }
    rows = [s for s in (seasons or [])]
    if not rows:
        return marks
    doms, yss, tss = [], [], []
    tot_rec, tot_yds = 0.0, 0.0
    for s in rows:
        dom, ys, ts = _season_shares(s)
        if dom is not None:
            doms.append(dom)
            if (marks["best_dominator"] is None
                    or dom > marks["best_dominator"]):
                marks["best_dominator"] = dom
                try:
                    marks["best_dominator_season"] = int(s.get("season"))
                except (TypeError, ValueError):
                    marks["best_dominator_season"] = None
        if ys is not None:
            yss.append(ys)
        if ts is not None:
            tss.append(ts)
        rec = _safe_float(s.get("receptions"))
        yds = _safe_float(s.get("receiving_yards"))
        if rec is not None and yds is not None:
            tot_rec += rec
            tot_yds += yds
    if marks["best_dominator"] is not None:
        marks["best_dominator"] = round(marks["best_dominator"], 4)
    if yss and tss:
        marks["career_dominator"] = round(
            0.65 * (sum(yss) / len(yss)) + 0.35 * (sum(tss) / len(tss)), 4)
    if tot_rec > 0:
        marks["career_yds_per_rec"] = round(tot_yds / tot_rec, 2)
    latest = max(rows, key=lambda x: _safe_float(x.get("season"), 0) or 0)
    try:
        marks["latest_season"] = int(latest.get("season"))
    except (TypeError, ValueError):
        marks["latest_season"] = None
    gp = _safe_float(latest.get("games_played"))
    if gp:
        ry = _safe_float(latest.get("receiving_yards"))
        rt = _safe_float(latest.get("receiving_tds"))
        if ry is not None:
            marks["latest_rec_yards_per_game"] = round(ry / gp, 2)
        if rt is not None:
            marks["latest_rec_tds_per_game"] = round(rt / gp, 2)
    _, lys, lts = _season_shares(latest)
    if lys is not None and lts is not None:
        marks["td_share_over_yard_share_pts"] = round((lts - lys) * 100.0, 1)
    return marks


def _build_advanced_metrics(position, seasons, athleticism, row, wepa_score=None):
    """Position-correct advanced metric sets: [{label, raw, grade}].

    Efficiency's grade is the component score itself (no mid-to-C rescale),
    so the advanced table and the Grade Breakdown bar show one number for
    the component. Production keeps the rescale.

    Cross-season rows are best-season values: they carry a "Best "
    label prefix and the sample floors in _rate_eligible, so they can
    never be mistaken for the latest-season figures the scouting
    notes cite (2026-12-01 consistency audit).
    """
    pos = (position or "").upper()
    best = {}
    # The season each best was set in, carried onto the row so the
    # Metric Breakdown can say WHICH season a "Best ..." value came
    # from (Kaedon 2026-12-05).  Set at exactly the points `best`
    # is set, under the same eligibility floors.
    best_season = {}
    # Sample floors for the best-season rate rows (2026-12-01 audit):
    # the notes and the model gate their per-touch claims (QB >= 100
    # pass attempts, RB >= 50 rush attempts, WR/TE >= 20 receptions),
    # but these display bests took an ungated per-field maximum, so a
    # 41-attempt cameo season could headline the modal and contradict
    # the note beside it. A floor applies only when the season's
    # denominator is actually stored: an absent denominator cannot
    # prove a small sample, so the season stays eligible.
    def _rate_eligible(s, field):
        if field in ("yds_per_attempt", "completion_pct", "td_int_ratio"):
            denom = _safe_float(s.get("pass_attempts"))
            return denom is None or denom >= 100
        if field == "yds_per_carry":
            denom = _safe_float(s.get("rush_attempts"))
            return denom is None or denom >= 50
        if field == "yds_per_reception":
            denom = _safe_float(s.get("receptions"))
            return denom is None or denom >= 20
        return True

    for s in seasons or []:
        try:
            _s_season = int(s.get("season"))
        except (TypeError, ValueError):
            _s_season = None
        for k in ("dominator_rating", "market_share_yards", "market_share_tds",
                  "yds_per_reception",
                  "yds_per_carry", "completion_pct", "td_int_ratio", "yds_per_attempt",
                  "targets", "receptions", "rush_tds"):
            if not _rate_eligible(s, k):
                continue
            try:
                v = float(s.get(k)) if s.get(k) is not None else None
            except (TypeError, ValueError):
                v = None
            if v is not None and (k not in best or v > best[k]):
                best[k] = v
                best_season[k] = _s_season
        # Derived per-season bests (all from real stored fields).
        try:
            gp = float(s.get("games_played") or 0)
            if gp >= 5:
                scrim = (float(s.get("rush_yards") or 0) +
                         float(s.get("receiving_yards") or 0)) / gp
                if "scrimmage_per_game" not in best or scrim > best["scrimmage_per_game"]:
                    best["scrimmage_per_game"] = scrim
                    best_season["scrimmage_per_game"] = _s_season
                # QB rushing per game (v3.2 advanced rows)
                rpg = float(s.get("rush_yards") or 0) / gp
                if "rush_yards_per_game" not in best or rpg > best["rush_yards_per_game"]:
                    best["rush_yards_per_game"] = rpg
                    best_season["rush_yards_per_game"] = _s_season
                # Targets per game and catch rate (WR/TE opportunity metrics).
                # A stored targets value below receptions is a pipeline
                # failure, not data: skip the season so Tgt/Gm and Catch%
                # stay hidden instead of printing a garbage ratio. The
                # 20-target floor keeps a cameo's catch rate from
                # headlining the same way.
                tgt = float(s.get("targets") or 0)
                rec = float(s.get("receptions") or 0)
                if tgt >= 20 and tgt >= rec:
                    tpg = tgt / gp
                    if "targets_per_game" not in best or tpg > best["targets_per_game"]:
                        best["targets_per_game"] = tpg
                        best_season["targets_per_game"] = _s_season
                    catch_rate = rec / tgt if tgt > 0 else None
                    if catch_rate is not None and ("catch_rate" not in best or catch_rate > best["catch_rate"]):
                        best["catch_rate"] = catch_rate
                        best_season["catch_rate"] = _s_season
            att = float(s.get("pass_attempts") or 0)
            if att >= 100:
                aya = (float(s.get("pass_yards") or 0)
                       + 20.0 * float(s.get("pass_tds") or 0)
                       - 45.0 * float(s.get("interceptions") or 0)) / att
                if "aya" not in best or aya > best["aya"]:
                    best["aya"] = aya
                    best_season["aya"] = _s_season
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    try:
        speed = float(athleticism.get("speed_score")) if athleticism.get("speed_score") is not None else None
    except (TypeError, ValueError):
        speed = None
    if speed is None:
        # Derive from forty + weight when the pipeline stored measurables
        # but no official speed score (common pre-combine).
        try:
            forty = float(athleticism.get("forty_yard")) if athleticism.get("forty_yard") is not None else None
            wt = float(row.get("weight_lbs")) if row.get("weight_lbs") is not None else None
            if forty and wt:
                speed = round(wt * 200.0 / (forty ** 4), 1)
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    eff = _safe_float(row.get("efficiency_score"))
    prod = _safe_float(row.get("production_score"))
    breakout_age, breakout_season = _compute_breakout(
        seasons, row.get("age"), pos)
    # No Recruiting row here (Kaedon's 2026-10-11 ruling): recruiting is a
    # model component shown in the Grade Breakdown, not an advanced metric.
    # WEPA opponent-adjusted efficiency (Patreon-tier CFBD; None when unavailable).
    try:
        wepa = float(wepa_score) if wepa_score is not None else None
    except (TypeError, ValueError):
        wepa = None
    wepa_row = (("WEPA", _fmt1(wepa), _rescale_mid_to_c(wepa))
                if wepa is not None else None)
    marks = _advanced_marks(seasons)
    metrics = []
    if pos == "QB":
        # "Best" rows are best-season values (sample-floored above),
        # labeled as such so they never read as the latest-season
        # figures the scouting notes cite (2026-12-01 audit).
        metrics = [
            ("Best Cmp%", _fmt_pct1(best.get("completion_pct") / 100) if best.get("completion_pct") is not None else None,
             _grade_cmp(best.get("completion_pct"))),
            ("Best TD:INT", _fmt_rate(best.get("td_int_ratio")), _grade_td_int(best.get("td_int_ratio"))),
            ("Best Yds/Att", _fmt_rate(best.get("yds_per_attempt")), _grade_ypa(best.get("yds_per_attempt"))),
            ("Best AY/A", _fmt_rate(best.get("aya")), _grade_aya(best.get("aya"))),
            # v3.2: QB rushing rows. No display-grade helper exists for
            # rush yds/g or rush TDs, so those two are raw-only.
            ("Best Rush Yds/Gm", _fmt_rate(best.get("rush_yards_per_game")), None),
            ("Best Yds/Carry", _fmt_rate(best.get("yds_per_carry")), _grade_ypc(best.get("yds_per_carry"))),
            ("Best Rush TDs", str(int(best["rush_tds"])) if best.get("rush_tds") is not None else None, None),
            ("Breakout Age", _fmt1(breakout_age), _grade_breakout_age(breakout_age, pos)),
            ("Efficiency", _fmt1(eff), _clip100(eff)),
            ("Production", _fmt1(prod), _rescale_mid_to_c(prod)),
        ]
        if wepa_row:
            metrics.append(wepa_row)
    elif pos == "RB":
        metrics = [
            ("Best Dominator", _fmt_pct1(marks.get("best_dominator")), _grade_dominator(marks.get("best_dominator"))),
            ("Breakout Age", _fmt1(breakout_age), _grade_breakout_age(breakout_age, pos)),
            ("Best Yds/Carry", _fmt_rate(best.get("yds_per_carry")), _grade_ypc(best.get("yds_per_carry"))),
            ("Best Scrim Yds/Gm", _fmt_rate(best.get("scrimmage_per_game")), _grade_scrim(best.get("scrimmage_per_game"))),
            ("Best Mkt Share", _fmt_pct1(best.get("market_share_yards")), _grade_market_share(best.get("market_share_yards"))),
            ("Best TD Share", _fmt_pct1(best.get("market_share_tds")), _grade_td_share(best.get("market_share_tds"))),
            ("Speed Score", _fmt1(speed), _grade_speed_score(speed)),
        ]
        if wepa_row:
            metrics.append(wepa_row)
        metrics.extend([
            ("Efficiency", _fmt1(eff), _clip100(eff)),
        ])
    else:  # WR / TE
        metrics = [
            ("Breakout Age", _fmt1(breakout_age), _grade_breakout_age(breakout_age, pos)),
            ("Best Yds/Rec", _fmt_rate(best.get("yds_per_reception")), _grade_ypr(best.get("yds_per_reception"))),
            ("Best Mkt Share", _fmt_pct1(best.get("market_share_yards")), _grade_market_share(best.get("market_share_yards"))),
            ("Best TD Share", _fmt_pct1(best.get("market_share_tds")), _grade_td_share(best.get("market_share_tds"))),
            ("Best Tgt/Gm", _fmt_rate(best.get("targets_per_game")), _grade_tpg(best.get("targets_per_game"))),
            ("Best Catch%", _fmt_pct1(best.get("catch_rate")), _grade_catch_rate(best.get("catch_rate"))),
            ("Speed Score", _fmt1(speed), _grade_speed_score(speed)),
        ]
        # v3.2 fix: the WEPA row was built above but never appended in
        # this branch, so WR/TE prospects could never show it.
        if wepa_row:
            metrics.append(wepa_row)
        metrics.extend([
            ("Efficiency", _fmt1(eff), _clip100(eff)),
            # Best/career marks, graded with the same-stat display formulas
            # already used above: dominator, Yds/Rec, and the yards-per-game
            # grade (the Scrim Yds/Gm formula). No new anchors invented.
            # "Best Dominator" is the ONE dominator row (2026-12-01
            # audit): the old list also carried a plain "Dominator" row
            # built from the same stat, so the modal showed it twice.
            ("Best Dominator", _fmt_pct1(marks.get("best_dominator")),
             _grade_dominator(marks.get("best_dominator"))),
            ("Career Yds/Rec", _fmt_rate(marks.get("career_yds_per_rec")),
             _grade_ypr(marks.get("career_yds_per_rec"))),
            ("Rec Yds/Gm", _fmt_rate(marks.get("latest_rec_yards_per_game")),
             _grade_scrim(marks.get("latest_rec_yards_per_game"))),
        ])
    # Numeric value behind each row, for the population percentiles the
    # modal's Advanced tab renders. The Efficiency/Production rows are
    # component scores, not stored-stat metrics: flagged "component" so
    # percentile-only surfaces exclude them (the percentile design
    # supersedes the old advanced-grade cell for Efficiency).
    _value_of = {
        "Best Cmp%": best.get("completion_pct"),
        "Best TD:INT": best.get("td_int_ratio"),
        "Best Yds/Att": best.get("yds_per_attempt"),
        "Best AY/A": best.get("aya"),
        "Best Rush Yds/Gm": best.get("rush_yards_per_game"),
        "Best Yds/Carry": best.get("yds_per_carry"),
        "Best Rush TDs": best.get("rush_tds"),
        "Breakout Age": breakout_age,
        "Best Scrim Yds/Gm": best.get("scrimmage_per_game"),
        "Best Mkt Share": best.get("market_share_yards"),
        "Best TD Share": best.get("market_share_tds"),
        "Speed Score": speed,
        "WEPA": wepa,
        "Best Yds/Rec": best.get("yds_per_reception"),
        "Best Tgt/Gm": best.get("targets_per_game"),
        "Best Catch%": best.get("catch_rate"),
        "Best Dominator": marks.get("best_dominator"),
        "Career Yds/Rec": marks.get("career_yds_per_rec"),
        "Rec Yds/Gm": marks.get("latest_rec_yards_per_game"),
    }
    # Season attribution per row (Kaedon 2026-12-05): every
    # season-derived row names the season its value came from;
    # the career row is labeled as a career mark; component and
    # testing rows (Efficiency, Production, Speed Score, WEPA)
    # are not season values and carry none.
    _season_of = {
        "Best Cmp%": best_season.get("completion_pct"),
        "Best TD:INT": best_season.get("td_int_ratio"),
        "Best Yds/Att": best_season.get("yds_per_attempt"),
        "Best AY/A": best_season.get("aya"),
        "Best Rush Yds/Gm": best_season.get("rush_yards_per_game"),
        "Best Yds/Carry": best_season.get("yds_per_carry"),
        "Best Rush TDs": best_season.get("rush_tds"),
        "Breakout Age": breakout_season,
        "Best Scrim Yds/Gm": best_season.get("scrimmage_per_game"),
        "Best Mkt Share": best_season.get("market_share_yards"),
        "Best TD Share": best_season.get("market_share_tds"),
        "Best Yds/Rec": best_season.get("yds_per_reception"),
        "Best Tgt/Gm": best_season.get("targets_per_game"),
        "Best Catch%": best_season.get("catch_rate"),
        "Best Dominator": marks.get("best_dominator_season"),
        "Career Yds/Rec": ("Career"
                           if marks.get("career_yds_per_rec") is not None
                           else None),
        "Rec Yds/Gm": marks.get("latest_season"),
    }
    out = []
    for label, raw, grade in metrics:
        out.append({"label": label, "raw": raw,
                    "grade": grade if grade is not None else None,
                    "value": _value_of.get(label),
                    "season": _season_of.get(label),
                    "component": label in ("Efficiency", "Production")})
    return out


# ── Percentile distributions for the modal's Advanced / Production /
# Testing surfaces. All three are computed against the same historical
# drafted reference population as the component percentiles (migration
# 050 rows only, never stored prospects) and reuse the <30 hide rule.
# Cached per position for the life of the process, like
# _population_cache.

_ADV_LOWER_BETTER = {"Breakout Age"}
_advanced_dist_cache: dict[str, dict] = {}
_season_rate_cache: dict[str, list] = {}
_testing_dist_cache: dict[str, dict] = {}


def _season_cols_sql():
    return ", ".join(_SEASON_COLS)


def _percentile_of(value, values, lower_better=False):
    """component_percentile with an inverted direction for lower-is-better
    metrics (breakout age, timed tests): the percentile is the share of
    the pool the player beats."""
    if value is None:
        return None
    if lower_better:
        return component_percentile(
            -float(value), sorted(-float(v) for v in values))
    return component_percentile(value, values)


def _advanced_distributions(position):
    """{metric label: sorted [values]} across the historical reference
    population (migration-050 rows only, never stored prospects).

    The rows' advanced marks were stored at backfill time by
    _build_advanced_metrics itself (component rows excluded there), so
    the labels line up one-to-one with the player's own rows and the
    two can never drift apart."""
    pos = (position or "").upper()
    if pos in _advanced_dist_cache:
        return _advanced_dist_cache[pos]
    dist: dict[str, list] = {}
    for r in _reference_rows(pos):
        marks = _json_obj(r.get("advanced_marks"), {})
        if not isinstance(marks, dict):
            continue
        for label, val in marks.items():
            v = _safe_float(val)
            if v is not None:
                dist.setdefault(label, []).append(v)
    for vals in dist.values():
        vals.sort()
    _advanced_dist_cache[pos] = dist
    return dist


def _fill_advanced_percentiles(detail, position):
    """Attach true population percentiles to a detail payload's Advanced
    rows: each stored-stat row gets the share of the historical drafted
    population at the position at or below its value. Component-score
    rows never get one; a metric whose historical pool is thin
    (< 30 values) leaves the percentile None (the UI prints a dash,
    never a faked number)."""
    try:
        dist = _advanced_distributions(position)
        for a in detail.get("advanced") or []:
            a["percentile"] = None
            if a.get("component") or a.get("value") is None:
                continue
            # Best-season rows are labeled "Best X" on the player side
            # (2026-12-01), while reference marks stored before the
            # rename key the same stat "X": try the exact label first,
            # then the unprefixed one, so either storage era resolves.
            vals = dist.get(a["label"])
            if not vals and str(a["label"]).startswith("Best "):
                vals = dist.get(str(a["label"])[5:])
            a["percentile"] = _percentile_of(
                a["value"], vals or [],
                a["label"] in _ADV_LOWER_BETTER)
    except Exception:
        for a in detail.get("advanced") or []:
            a.setdefault("percentile", None)


def _season_primary_rate(position, s):
    """The position's headline per-game rate for one stored season."""
    gp = _safe_float(s.get("games_played"))
    if not gp:
        return None
    pos = (position or "").upper()
    if pos == "QB":
        v = _safe_float(s.get("pass_yards"))
    elif pos == "RB":
        ry = _safe_float(s.get("rush_yards"))
        cy = _safe_float(s.get("receiving_yards"))
        v = (ry or 0.0) + (cy or 0.0) if (ry is not None or cy is not None) else None
    else:
        v = _safe_float(s.get("receiving_yards"))
    return round(v / gp, 1) if v is not None else None


_RATE_LABEL = {"QB": ("Pass Yds/G", "pass yds/g"),
               "RB": ("Scrim Yds/G", "scrim yds/g")}
_RATE_LABEL_DEFAULT = ("Rec Yds/G", "rec yds/g")
# A season needs a real sample before its rate can anchor a percentile.
_SEASON_MIN_GP = 4


def _season_rate_distributions(position):
    """Sorted primary per-game rates of completed historical reference
    seasons (migration-050 rows only, never stored prospects)."""
    pos = (position or "").upper()
    if pos in _season_rate_cache:
        return _season_rate_cache[pos]
    values: list[float] = []
    # The reference rows' stored completed-season rates (computed at
    # backfill time by _season_primary_rate itself, so the definition
    # cannot drift).
    for r in _reference_rows(pos):
        rates = _json_obj(r.get("season_rates"), [])
        if not isinstance(rates, list):
            continue
        for v in rates:
            fv = _safe_float(v)
            if fv is not None:
                values.append(fv)
    values.sort()
    _season_rate_cache[pos] = values
    return values


def _div_or_none(num, den):
    """num / den rounded for the payload; None when either side is
    unusable (missing field, zero denominator)."""
    if num is None or not den:
        return None
    return round(num / den, 3)


def _cell_tgt_g(s, gp):
    tgt = _safe_float(s.get("targets"))
    rec = _safe_float(s.get("receptions"))
    # A stored targets value at/below zero, or below receptions, is a
    # pipeline failure, not data (the same rule _build_advanced_metrics
    # applies to Tgt/Gm): the cell dashes instead of printing a
    # garbage rate.
    if tgt is None or tgt <= 0 or (rec is not None and tgt < rec):
        return None
    return round(tgt / gp, 3)


def _cell_yds_rec(s, gp):
    v = _safe_float(s.get("yds_per_reception"))
    if v is not None:
        return round(v, 3)
    return _div_or_none(_safe_float(s.get("receiving_yards")),
                        _safe_float(s.get("receptions")))


def _cell_yds_carry(s, gp):
    v = _safe_float(s.get("yds_per_carry"))
    if v is not None:
        return round(v, 3)
    return _div_or_none(_safe_float(s.get("rush_yards")),
                        _safe_float(s.get("rush_attempts")))


def _cell_rb_td_g(s, gp):
    rt = _safe_float(s.get("rush_tds"))
    ct = _safe_float(s.get("receiving_tds"))
    if rt is None and ct is None:
        return None
    return round(((rt or 0.0) + (ct or 0.0)) / gp, 3)


def _cell_cmp_pct(s, gp):
    # completion_pct is stored on a 0-100 scale (see the Cmp% row in
    # _build_advanced_metrics); derive from completions/attempts when
    # the stored rate is absent.
    v = _safe_float(s.get("completion_pct"))
    if v is not None:
        return round(v, 3)
    att = _safe_float(s.get("pass_attempts"))
    comp = _safe_float(s.get("completions"))
    if att and comp is not None:
        return round(comp / att * 100.0, 3)
    return None


def _cell_td_int(s, gp):
    v = _safe_float(s.get("td_int_ratio"))
    if v is not None:
        return round(v, 3)
    td = _safe_float(s.get("pass_tds"))
    inter = _safe_float(s.get("interceptions"))
    if td is not None and inter:
        return round(td / inter, 3)
    # A ratio against zero interceptions is undefined, not infinite:
    # dash rather than invent a number.
    return None


def _per_game(field):
    def _cell(s, gp):
        return _div_or_none(_safe_float(s.get(field)), gp)
    return _cell


# Season-line stat columns per position: (key, label, on_overview,
# decimals, extractor). Every value is a per-game rate (or a stored
# per-play rate) derived from the season's stored fields only; an
# extractor returns None when its source fields are not stored for
# that season, and the modal dashes the cell. The Production tab
# carries the full set; Overview carries the ov=True subset.
_REC_LINE_SPECS = [
    ("tgt_g", "Tgt/G", True, 1, _cell_tgt_g),
    ("rec_g", "Rec/G", True, 1, _per_game("receptions")),
    ("rec_yds_g", "Rec Yds/G", True, 1, _per_game("receiving_yards")),
    ("yds_rec", "Yds/Rec", True, 1, _cell_yds_rec),
    ("rec_td_g", "Rec TD/G", False, 2, _per_game("receiving_tds")),
]
_SEASON_LINE_SPECS = {
    "WR": _REC_LINE_SPECS,
    "TE": _REC_LINE_SPECS,
    "RB": [
        ("rush_att_g", "Rush Att/G", False, 1, _per_game("rush_attempts")),
        ("rush_yds_g", "Rush Yds/G", True, 1, _per_game("rush_yards")),
        ("yds_carry", "Yds/Carry", True, 1, _cell_yds_carry),
        ("rec_g", "Rec/G", True, 1, _per_game("receptions")),
        ("rec_yds_g", "Rec Yds/G", True, 1, _per_game("receiving_yards")),
        ("td_g", "TD/G", False, 2, _cell_rb_td_g),
    ],
    "QB": [
        ("att_g", "Att/G", True, 1, _per_game("pass_attempts")),
        ("cmp_pct", "Cmp%", False, 1, _cell_cmp_pct),
        ("pass_yds_g", "Pass Yds/G", True, 1, _per_game("pass_yards")),
        ("td_int", "TD:INT", True, 1, _cell_td_int),
        ("rush_yds_g", "Rush Yds/G", False, 1, _per_game("rush_yards")),
    ],
}


def _season_line_columns(position):
    """Column descriptors for the modal's season-line tables, shared
    by the Overview and Production renderings of one player's lines."""
    specs = _SEASON_LINE_SPECS.get((position or "").upper(),
                                   _REC_LINE_SPECS)
    return [{"key": key, "label": label, "ov": ov, "dp": dp}
            for key, label, ov, dp, _fn in specs]


def _season_lines(position, seasons):
    """Season-line rows for the modal: per-game rate, in-progress state,
    a percentile for completed seasons only (an in-progress season
    never prints one), and the rich per-season stat cells (see
    _SEASON_LINE_SPECS)."""
    pos = (position or "").upper()
    label, unit = _RATE_LABEL.get(pos, _RATE_LABEL_DEFAULT)
    specs = _SEASON_LINE_SPECS.get(pos, _REC_LINE_SPECS)
    dist = _season_rate_distributions(pos)
    lines = []
    for s in sorted(seasons or [],
                    key=lambda x: _safe_float(x.get("season"), 0) or 0):
        gp = _safe_float(s.get("games_played"))
        rate = _season_primary_rate(pos, s)
        in_prog = is_in_season(s.get("season"), gp)
        pct = None
        if not in_prog and gp and gp >= _SEASON_MIN_GP and rate is not None:
            pct = component_percentile(rate, dist)
        cells = {}
        for key, _label, _ov, _dp, fn in specs:
            cells[key] = fn(s, gp) if gp else None
        lines.append({
            "season": s.get("season"),
            "team": s.get("team"),
            "gp": int(gp) if gp else None,
            "rate": rate,
            "rate_label": label,
            "rate_unit": unit,
            "in_progress": bool(in_prog),
            "percentile": pct,
            "cells": cells,
            # Filled by _get_prospect_detail from the model's own
            # per-season production prices: only the priced season
            # carries a price; every other season stays None (the
            # modal prints a muted dash, never another season's price).
            "prod_price": None,
            "priced": False,
        })
    return lines


def _season_has_counting_stats(s) -> bool:
    """True when a stored season row carries any real counting volume.

    Local mirror of prospect_model.season_has_counting_stats (same six
    keys): the eval pipeline writes placeholder rows for the draft year
    with every stat field NULL, and those rows are storage artifacts,
    not seasons."""
    if not s:
        return False
    return any((_safe_float(s.get(k)) or 0) > 0 for k in (
        "receiving_yards", "rush_yards", "pass_yards",
        "receptions", "rush_attempts", "pass_attempts"))


def _drop_placeholder_seasons(seasons):
    """The detail payload's season filter, mirroring the grading
    assembly (pipeline.load_prospects_from_db): rows sourced from
    'rookie_eval' and placeholder rows with no counting stats never
    reach the modal as season lines."""
    return [s for s in (seasons or [])
            if s and s.get("source") != "rookie_eval"
            and _season_has_counting_stats(s)]


def _production_prices(position, seasons):
    """Per-season production prices from the model's own season
    scorer, plus the priced season.

    The priced season is the highest-priced season among the
    role-gated seasons the production leg reads: the leg blends
    latest + peak toward the higher price, so the peak-priced season
    is the one the leg is priced from. The in-progress season is
    priced as a partial, exactly as the leg prices it. Returns
    ({season: price}, priced_season); ({}, None) when nothing can
    be priced. Display only: nothing here feeds a grade.
    """
    pos = (position or "").upper()
    if not seasons or pos not in ("QB", "RB", "WR", "TE"):
        return {}, None
    try:
        from data_building.rookie_pipeline.prospect_model import (
            _role_gated_seasons, _score_production_season,
        )
    except Exception:
        return {}, None
    gated = _role_gated_seasons(seasons, pos) or seasons
    prices: dict = {}
    for s in gated:
        if not s or s.get("season") is None:
            continue
        gp = _safe_float(s.get("games_played"))
        try:
            price = _score_production_season(
                s, pos, _partial=bool(is_in_season(s.get("season"), gp)))
        except Exception:
            continue
        if price is not None:
            prices[s.get("season")] = round(float(price), 2)
    if not prices:
        return {}, None
    priced = max(prices, key=lambda yr: (prices[yr], yr))
    return prices, priced


def _production_basis(position, seasons, priced_season):
    """One-line basis under the modal's Production score: the priced
    season and the headline stat line it was priced on, e.g.
    "Priced from 2026: 102 yds/g, 42% dominator". None when the
    priced season or its rate cannot be stated honestly."""
    if priced_season is None:
        return None
    s = next((x for x in (seasons or [])
              if x and x.get("season") == priced_season), None)
    if s is None:
        return None
    pos = (position or "").upper()
    rate = _season_primary_rate(pos, s)
    if rate is None:
        return None
    _label, unit = _RATE_LABEL.get(pos, _RATE_LABEL_DEFAULT)
    unit = unit.replace("rec ", "")
    txt = f"Priced from {priced_season}: {rate:.0f} {unit}"
    if pos != "QB":
        dom = _safe_float(s.get("dominator_rating"))
        if dom is not None:
            txt += f", {dom * 100:.0f}% dominator"
    return txt


def _fmt_broad_jump(v):
    total = round(v)
    return f"{total // 12}'{total % 12}\""


_TEST_SPECS = (
    ("forty_yard", "40-Yard Dash", True, lambda v: f"{v:.2f}"),
    ("vertical_inches", "Vertical Jump", False, lambda v: f"{v:.1f}\""),
    ("broad_jump_in", "Broad Jump", False, _fmt_broad_jump),
    ("three_cone", "Three-Cone", True, lambda v: f"{v:.2f}"),
    ("short_shuttle", "Short Shuttle", True, lambda v: f"{v:.2f}"),
    ("bench_reps", "Bench Reps", False, lambda v: f"{int(v)}"),
    ("speed_score", "Speed Score", False, lambda v: f"{v:.1f}"),
    ("ras_score", "RAS", False, lambda v: f"{v:.2f}"),
)


def _testing_distributions(position):
    """{test field: sorted [values]} from tested historical reference
    players only (migration-050 rows, never stored prospects)."""
    pos = (position or "").upper()
    if pos in _testing_dist_cache:
        return _testing_dist_cache[pos]
    dist: dict[str, list] = {}
    # The migration-050 reference rows' recorded testing marks
    # (drafted testers 2016-2024), keyed by the _TEST_SPECS fields.
    for r in _reference_rows(pos):
        marks = _json_obj(r.get("testing_marks"), {})
        if not isinstance(marks, dict):
            continue
        for field, _label, _lower, _fmt in _TEST_SPECS:
            v = _safe_float(marks.get(field))
            if v is not None:
                dist.setdefault(field, []).append(v)
    for vals in dist.values():
        vals.sort()
    _testing_dist_cache[pos] = dist
    return dist


def _testing_rows(athleticism, position):
    """Testing table rows for one player: only tests he actually has a
    stored result for; percentile only where the tested pool supports
    one (>= 30 tested at the position), else None (the UI prints a dash)."""
    if not athleticism:
        return []
    dist = _testing_distributions(position)
    rows = []
    for field, label, lower, fmt in _TEST_SPECS:
        v = _safe_float(athleticism.get(field))
        if v is None:
            continue
        rows.append({
            "label": label,
            "result": fmt(v),
            "percentile": _percentile_of(v, dist.get(field, []), lower),
        })
    return rows


def _breakout_phrase(seasons, breakout_season, breakout_age):
    """Plain-language breakout line from which stored season he broke out
    in ('Broke out as a true freshman' etc.)."""
    if breakout_season is None or breakout_age is None:
        return None
    years = sorted({s.get("season") for s in (seasons or [])
                    if s.get("season")})
    try:
        idx = years.index(breakout_season)
    except ValueError:
        return None
    if idx == 0:
        return ("Broke out as a true freshman" if breakout_age <= 19.0
                else "Broke out in his first season")
    if idx == 1:
        return "Broke out as a sophomore"
    if idx == 2:
        return "Broke out as a junior"
    return "Broke out as a senior"


# Rank basis stamped on rookie_value_history rows by the pipeline
# (migration 072). Must match pipeline.RANK_BASIS_FINAL: rows with
# this stamp carry ranks computed on the final published grade;
# legacy rows (NULL) carry pre-blend talent-grade ranks and must
# never serve as delta baselines for final-basis ranks.
_RANK_BASIS = "final"


def _get_rank_deltas(year) -> dict[str, int]:
    """Rank movement: oldest snapshot in the trailing window vs current rank.

    Positive delta = moved up the board. Returns {} when history is absent.

    Only final-basis snapshots (rank_basis = 'final', written since
    the pipeline rank restamp) count as baselines: legacy rows rank
    players on the pre-blend talent grade, so comparing one against
    a current final-grade rank would print movement that is really
    the basis change. Until a same-basis baseline exists inside the
    window the delta is absent (no arrow). While the rank_basis
    column itself is absent (migration 072 not reached) the query
    fails and this degrades to {} — again, no arrows.
    """
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                """SELECT player_id, overall_rank, snapshot_date
                   FROM rookie_value_history
                   WHERE draft_class_year = %s
                     AND snapshot_date >= CURRENT_DATE - INTERVAL '40 days'
                     AND overall_rank IS NOT NULL
                     AND rank_basis = %s
                   ORDER BY player_id, snapshot_date""",
                (year, _RANK_BASIS),
            ).fetchall()
    except Exception:
        return {}
    oldest: dict[str, int] = {}
    for r in rows:
        pid = r.get("player_id")
        if pid and pid not in oldest:
            try:
                oldest[pid] = int(r["overall_rank"])
            except (TypeError, ValueError):
                continue
    return oldest


def _get_mock_trend(player_id: str) -> Any:
    """Month trend of mock-draft consensus pick. Positive = rising up boards."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            r = conn.execute(
                """SELECT
                     AVG(projected_pick) FILTER (
                       WHERE mock_date >= CURRENT_DATE - INTERVAL '16 days') AS recent,
                     AVG(projected_pick) FILTER (
                       WHERE mock_date >= CURRENT_DATE - INTERVAL '46 days'
                         AND mock_date < CURRENT_DATE - INTERVAL '16 days') AS older
                   FROM rookie_mock_draft_entries
                   WHERE player_id = %s AND projected_pick IS NOT NULL""",
                (player_id,),
            ).fetchone()
        if r and r.get("recent") is not None and r.get("older") is not None:
            return int(round(float(r["older"]) - float(r["recent"])))
    except Exception:
        pass
    return None


# ── Percentile display model (prospect page rework, 2026-10-17) ─────────────
# The board and modal show NO numeric prospect grade. Each player shows his
# rank (still the internal prospect_score order; the score itself stays in
# the payload for downstream consumers like rookie values), a band tag from
# the internal score, and component percentiles. Percentiles are display
# language only: they never feed the grade or the rank.
#
# A component percentile is computed within position against the
# historical drafted population (draft classes 2016-2024, migration
# 050): the player's share of that population at or below his value,
# x100, rounded. Never against the current class or any stored
# pipeline prospects. The population source is reference_population()
# alone, so the v4 anchor table can replace it later without touching
# display code. A percentile is omitted (hidden, never faked) when the
# population at the position is thinner than PCT_MIN_POPULATION or the
# player's value is missing.
#
# Competition and athleticism are priced off the stored component
# scores. Production, efficiency and breakout are NOT (2026-11-20):
# those scores clip at 100 and the historical pool plateaus at the cap
# (22 of 918 drafted WRs store a production score of exactly 100), so
# a score share prints 100 for every maxed player and cannot separate
# them. Those three percentiles instead rank the component's primary
# raw driver over the same population, one value per drafted player,
# using the definitions the reference backfill itself stored:
# production = best completed-season primary per-game rate,
# efficiency = best per-play rate, breakout = best dominator.

PCT_COMPONENTS = ("production", "efficiency", "breakout", "competition",
                  "athleticism")
_PCT_SCORE_FIELD = {
    "production": "production_score",
    "efficiency": "efficiency_score",
    "breakout": "breakout_profile_score",
    "competition": "competition_score",
    "athleticism": "athleticism_score",
}
# Raw-driver mapping for the three non-score percentiles: efficiency
# reads the position's per-play rate (stored season field on the
# player side, the matching Advanced mark on the population side, both
# produced by _build_advanced_metrics' best-season collection);
# breakout reads the stored dominator on both sides. Production has no
# mark: it is priced off season rates (see _component_drivers).
_PCT_EFFICIENCY_DRIVER = {  # position -> (season field, advanced mark)
    "QB": ("yds_per_attempt", "Yds/Att"),
    "RB": ("yds_per_carry", "Yds/Carry"),
    "WR": ("yds_per_reception", "Yds/Rec"),
    "TE": ("yds_per_reception", "Yds/Rec"),
}
_PCT_BREAKOUT_FIELD = "dominator_rating"
_PCT_BREAKOUT_MARK = "Dominator"


def _mark_value(marks, label):
    """Stored advanced-mark lookup tolerant of the 2026-12-01 label
    rename: marks stored before it key best-season stats plainly
    ("Yds/Att", "Dominator"); marks stored after it use the "Best "
    prefix the modal now displays. Either era resolves."""
    if not isinstance(marks, dict):
        return None
    if label in marks:
        return marks.get(label)
    return marks.get("Best " + label)
_PCT_RAW_COMPONENTS = ("production", "efficiency", "breakout")
PCT_MIN_POPULATION = 30
# Model versions whose component scores are on a comparable scale.
# The percentile pools are historical-only and no longer read stored
# rows, so nothing binds this set at runtime today; it stays as the
# registry the v4 population rebuild (and its go-live tests) key off.
# 3.8 added: pools re-graded under the current model stamp 3.8 and
# must be accepted by the registry when the re-grade lands.
# 3.10 added on the same basis.
_PCT_MODEL_VERSIONS = ("3.2", "3.3", "3.4", "3.8", "3.9", "3.10", "3.11", "3.12", "3.13", "3.14", "3.15", "3.16", "3.17", "4.1")


def _row_quarantined(r) -> bool:
    """Model 3.8 quarantine: a reference row the build-time validity
    screen flagged 'truncated' (fragment / no-seasons profile) is
    excluded from every percentile pool, and its own percentiles
    hide. The row stays stored and displayable; only its anchor
    duty ends. Rows predating the flag (no key / NULL) are 'ok'."""
    return (r or {}).get("data_quality") == "truncated"

_population_cache: dict = {}
_reference_cache: dict = {}


def _json_obj(v, default):
    """JSONB cell -> Python object, tolerant of drivers returning text."""
    if isinstance(v, (dict, list)):
        return v
    if isinstance(v, str):
        try:
            import json
            out = json.loads(v)
            return out if isinstance(out, type(default)) else default
        except (ValueError, TypeError):
            return default
    return default


def _reference_rows(position):
    """Graded reference-population rows (migration 050) at one position.

    Written once by scripts/build_reference_population.py from the
    drafted classes 2016-2024, graded by the production model. These
    rows are REFERENCE ONLY: percentile anchors, never prospects, and
    no board/values/rankings query reads them. Fail-soft: [] on any DB
    error (including the table not existing yet), so every percentile
    surface degrades to no pool at all (percentiles hide).
    """
    pos = (position or "").upper()
    if pos in _reference_cache:
        return _reference_cache[pos]
    rows = []
    _cols = """player_name, draft_class_year, actual_pick,
              production_score, efficiency_score,
              breakout_profile_score, competition_score,
              athleticism_score, tested, advanced_marks,
              season_rates, testing_marks"""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            try:
                # Migration 059 adds data_quality; until it runs in an
                # environment, fall back to the pre-3.8 column list so
                # percentiles keep working on the unflagged pool
                # instead of fail-softing to no pool at all.
                rows = conn.execute(
                    f"""SELECT {_cols}, data_quality
                        FROM prospect_reference_population
                        WHERE position = %s""",
                    (pos,),
                ).fetchall() or []
            except Exception:
                # The failed primary leaves the transaction aborted
                # (psycopg3 InFailedSqlTransaction), so the fallback
                # would die on the same poisoned connection and the
                # pool would fail-soft to []. Roll back first to clear
                # the aborted state; if the rollback itself fails the
                # fallback raises and the outer fail-soft still holds.
                try:
                    conn.rollback()
                except Exception:
                    pass
                rows = conn.execute(
                    f"""SELECT {_cols}
                        FROM prospect_reference_population
                        WHERE position = %s""",
                    (pos,),
                ).fetchall() or []
        rows = [dict(r) for r in rows]
    except Exception:
        log.debug("[rookie_api] reference rows failed for %s",
                  pos, exc_info=True)
        rows = []
    # 3.8 quarantine: truncated rows never anchor a pool.
    rows = [r for r in rows if not _row_quarantined(r)]
    if rows:
        _reference_cache[pos] = rows
    return rows


def reference_population(position, ref_rows=None):
    """Reference population for percentile computation at one position.

    Returns {"values": {component: sorted [scores]}, "drivers":
    {component: sorted [raw driver values]}, "classes": [years],
    "n": int}. The population is the migration-050 reference rows ONLY:
    the drafted classes 2016-2024 graded by the production model at
    backfill time. Percentiles are graded against this historical
    drafted population, NEVER against the current class or any stored
    pipeline prospects (Kaedon's spec, 2026-10-17, reaffirmed
    2026-11-02): stored rookie_rankings rows are not read here at all.
    `ref_rows` may be injected (tests), which puts the function in
    injected mode and no DB is read. The athleticism value list only
    includes players with recorded testing (a forty time or RAS on
    file), so untested players, whose stored athleticism score is a
    floor, never anchor the athleticism scale. Fail-soft: an empty
    population on any DB error.
    """
    pos = (position or "").upper()
    injected = ref_rows is not None
    if not injected:
        if pos in _population_cache:
            return _population_cache[pos]
        ref_rows = _reference_rows(pos)
    # 3.8 quarantine applies to injected rows too (tests, rebuilds).
    refs = [r for r in (ref_rows or []) if not _row_quarantined(r)]
    values: dict = {c: [] for c in PCT_COMPONENTS}
    drivers: dict = {c: [] for c in _PCT_RAW_COMPONENTS}
    _eff_mark = _PCT_EFFICIENCY_DRIVER.get(
        pos, _PCT_EFFICIENCY_DRIVER["WR"])[1]
    classes: set = set()
    for r in refs:
        for comp, field in _PCT_SCORE_FIELD.items():
            if comp == "athleticism" and not r.get("tested"):
                continue
            v = _safe_float(r.get(field))
            if v is not None:
                values[comp].append(v)
        # Raw drivers, one value per drafted player: his best stored
        # completed-season primary rate (the backfill's season_rates
        # list) and his best Advanced marks.
        rates = _json_obj(r.get("season_rates"), [])
        if isinstance(rates, list):
            rvals = [x for x in (_safe_float(v) for v in rates)
                     if x is not None]
            if rvals:
                drivers["production"].append(max(rvals))
        marks = _json_obj(r.get("advanced_marks"), {})
        if isinstance(marks, dict):
            v = _safe_float(_mark_value(marks, _eff_mark))
            if v is not None:
                drivers["efficiency"].append(v)
            v = _safe_float(_mark_value(marks, _PCT_BREAKOUT_MARK))
            if v is not None:
                drivers["breakout"].append(v)
        yr = r.get("draft_class_year")
        if yr is not None:
            try:
                classes.add(int(yr))
            except (TypeError, ValueError):
                pass
    pop = {
        "values": {c: sorted(v) for c, v in values.items()},
        "drivers": {c: sorted(v) for c, v in drivers.items()},
        "classes": sorted(classes),
        "n": len(refs),
    }
    if not injected and refs:
        _population_cache[pos] = pop
    return pop


def component_percentile(value, values):
    """Share of the population at or below `value`, x100, rounded half up.

    None when the value is missing or the population is too thin to print
    (fewer than PCT_MIN_POPULATION players): the percentile is hidden
    rather than faked.
    """
    import bisect
    import math
    if value is None or not values or len(values) < PCT_MIN_POPULATION:
        return None
    v = _safe_float(value)
    if v is None:
        return None
    share = bisect.bisect_right(values, v) / len(values) * 100.0
    return int(math.floor(share + 0.5))


def player_has_testing(row) -> bool:
    """True when the player has recorded testing (forty time or RAS).

    The stored athleticism_score alone cannot say this: untested players
    carry a floor score in v3.x, so the gate reads the testing fields.
    """
    return (row.get("forty_yard") is not None
            or row.get("ras_score") is not None)


def _component_drivers(position, seasons) -> dict:
    """The player's raw driver values for the three raw-driver
    percentiles, from his stored seasons only (never derived from the
    component scores). Each definition mirrors the one the reference
    backfill stored for the population, so a value and its
    distribution can never drift apart:

    production: best primary per-game rate over completed seasons
        with a real sample (GP >= _SEASON_MIN_GP, in-progress season
        excluded), the stored season_rates rule.
    efficiency: best stored per-play rate for the position
        (yds_per_attempt / yds_per_carry / yds_per_reception), the
        best-season collection _build_advanced_metrics stores as the
        matching Advanced mark.
    breakout: best stored dominator_rating (the "Dominator" mark).

    A driver with no usable stored season is None: its percentile
    hides and nothing is fabricated.
    """
    pos = (position or "").upper()
    out: dict = {c: None for c in _PCT_RAW_COMPONENTS}
    if not seasons:
        return out
    rates = []
    for s in seasons:
        if not s:
            continue
        gp = _safe_float(s.get("games_played"))
        if not gp or gp < _SEASON_MIN_GP:
            continue
        if is_in_season(s.get("season"), gp):
            continue
        rate = _season_primary_rate(pos, s)
        if rate is not None:
            rates.append(rate)
    if rates:
        out["production"] = max(rates)
    _eff_field = _PCT_EFFICIENCY_DRIVER.get(
        pos, _PCT_EFFICIENCY_DRIVER["WR"])[0]
    for comp, field in (("efficiency", _eff_field),
                        ("breakout", _PCT_BREAKOUT_FIELD)):
        best = None
        for s in seasons:
            if not s:
                continue
            v = _safe_float(s.get(field))
            if v is not None and (best is None or v > best):
                best = v
        out[comp] = best
    return out


def component_percentiles(row, population, seasons=None) -> dict:
    """Full percentile panel for one player against his position population.

    Production, efficiency and breakout are raw-driver percentiles
    (see _component_drivers): they need the player's stored seasons
    and hide when the player has no driver value or the position has
    no driver distribution. Competition and athleticism stay
    score-based. The athleticism percentile is present only when the
    player has testing data; it is omitted entirely otherwise (never
    a placeholder).

    A quarantined ('truncated') row's own percentiles hide: its
    component values describe a fragment, so ranking them against
    the pool would print a precise-looking lie.
    """
    if _row_quarantined(row):
        return {c: None for c in
                _PCT_RAW_COMPONENTS + ("competition", "athleticism")}
    out: dict = {}
    drivers = _component_drivers(row.get("position"), seasons)
    dists = population.get("drivers") or {}
    for comp in _PCT_RAW_COMPONENTS:
        out[comp] = component_percentile(
            drivers.get(comp), dists.get(comp))
    tested = player_has_testing(row)
    for comp in ("competition", "athleticism"):
        if comp == "athleticism" and not tested:
            out[comp] = None
            continue
        out[comp] = component_percentile(
            row.get(_PCT_SCORE_FIELD[comp]), population["values"].get(comp))
    return out


def percentile_pool_line(positions=("QB", "RB", "WR", "TE")):
    """Board header line describing the reference population actually used.

    Exact format: "Percentiles vs drafted players at the position,
    classes 2016-2024" (span computed from the classes really present).
    None when no population exists at all.
    """
    classes: set = set()
    for pos in positions:
        classes.update(reference_population(pos)["classes"])
    if not classes:
        return None
    yrs = sorted(classes)
    span = f"{yrs[0]}-{yrs[-1]}" if len(yrs) > 1 else str(yrs[0])
    return f"Percentiles vs drafted players at the position, classes {span}"


def prospect_tag(score):
    """Band tag from the internal prospect_score (v4 band language).

    94+ Elite Prospect, 90-94 Great Prospect, 80-90 Good Prospect,
    70-80 Average Prospect, below 70 Day 3. The bands describe what
    the internal number means; they are not buckets and nothing is
    forced into one. Returns {"label", "band"} or None when there is
    no score.
    """
    s = _safe_float(score)
    if s is None:
        return None
    if s >= 94:
        return {"label": "Elite Prospect", "band": "elite"}
    if s >= 90:
        return {"label": "Great Prospect", "band": "great"}
    if s >= 80:
        return {"label": "Good Prospect", "band": "good"}
    if s >= 70:
        return {"label": "Average Prospect", "band": "average"}
    return {"label": "Day 3", "band": "day3"}


def current_college_season(today=None):
    """The college season in progress (or most recently played) for a date.

    College seasons are named by their fall year and run August through
    mid-January, so January still belongs to the previous fall's season.
    """
    from datetime import date as _date
    today = today or _date.today()
    return today.year if today.month >= 8 else today.year - 1


def is_in_season(latest_season, games_played, today=None) -> bool:
    """Data-state check for the In-Season chip (fallback only).

    Data state reads in-season when the player's latest stored season
    IS the current college season and it is still partial (1-11 games
    played). A completed season (12+ games) or an older latest season
    never reads as in-season. This is the fallback for rows that carry
    no stored grading-mode flag; see chip_in_season.
    """
    if latest_season is None or games_played is None:
        return False
    try:
        season = int(latest_season)
        gp = int(games_played)
    except (TypeError, ValueError):
        return False
    return season == current_college_season(today) and 1 <= gp <= 11


def chip_in_season(stored_flag, latest_season, games_played, today=None) -> bool:
    """The In-Season chip state for one graded row.

    The v3.4 stored in_season flag is the record of the mode the row
    was actually graded in (migration 049: rows graded before v3.4 read
    FALSE, which is truthful, they were complete-mode grades), so when
    the row carries the flag it WINS over the data-state check. The
    data-state check only serves rows with no flag at all (in-memory
    rows built outside the rankings table, pre-migration payloads).
    """
    if stored_flag is not None:
        return bool(stored_flag)
    return is_in_season(latest_season, games_played, today=today)


def _get_latest_season_map(player_ids) -> dict:
    """{player_id: (season, games_played)} for each player's latest stored
    season. Fail-soft: {} on any error (In-Season chips simply do not
    render)."""
    if not player_ids:
        return {}
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                """SELECT DISTINCT ON (player_id) player_id, season,
                          games_played
                   FROM rookie_prospect_source_data
                   WHERE player_id = ANY(%s)
                   ORDER BY player_id, season DESC""",
                (list(player_ids),),
            ).fetchall() or []
        return {r["player_id"]: (r.get("season"), r.get("games_played"))
                for r in rows if r.get("player_id")}
    except Exception:
        log.debug("[rookie_api] latest-season map failed", exc_info=True)
        return {}


def _get_seasons_map(player_ids) -> dict:
    """{player_id: [stored season dicts]} for the board's raw-driver
    percentiles: one query for the whole board, the same season rows
    the modal loads per player. Fail-soft: {} on any error (the three
    driver percentiles simply hide)."""
    if not player_ids:
        return {}
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT player_id, " + ", ".join(_SEASON_COLS) +
                " FROM rookie_prospect_source_data"
                " WHERE player_id = ANY(%s) ORDER BY player_id, season",
                (list(player_ids),),
            ).fetchall() or []
        out: dict = {}
        for r in rows:
            d = _row_to_dict(r)
            pid = d.get("player_id")
            if pid:
                out.setdefault(pid, []).append(d)
        return out
    except Exception:
        log.debug("[rookie_api] seasons map failed", exc_info=True)
        return {}


# _ordinal imported from utils.core (cleanup Batch 1 dedup).


_PCT_LABEL = {
    "production": "production",
    "efficiency": "efficiency",
    "breakout": "breakout",
    "competition": "competition",
    "athleticism": "athleticism",
}


def strongest_evidence_receipt(position, seasons, athleticism, percentiles,
                               sp_sos=None):
    """Strongest-evidence line for the modal's Prospect Tag card.

    Names the player's best component percentile and the stored stat line
    behind it, e.g. "99th percentile production: 1,315 receiving yards in
    2024." Every number comes from stored season or athleticism rows;
    returns None when no candidate can be stated honestly.
    """
    if not percentiles:
        return None
    pos = (position or "").upper()
    seasons = [s for s in (seasons or []) if s]
    athleticism = athleticism or {}
    # (percentile, tie-break order, component, stat line)
    candidates: list = []

    def _best_season(field, min_gp=1):
        best = None
        for s in seasons:
            v = _safe_float(s.get(field))
            gp = s.get("games_played") or 0
            if v is None or gp < min_gp:
                continue
            if best is None or v > _safe_float(best.get(field)):
                best = s
        return best

    p = percentiles.get("production")
    if p is not None:
        field = {"QB": "pass_yards", "RB": "rush_yards"}.get(
            pos, "receiving_yards")
        label = {"QB": "passing yards", "RB": "rushing yards"}.get(
            pos, "receiving yards")
        s = _best_season(field)
        if s is not None:
            candidates.append((p, 0, "production",
                               f"{int(_safe_float(s.get(field))):,} {label} "
                               f"in {s.get('season')}"))
    p = percentiles.get("efficiency")
    if p is not None:
        field = {"QB": "yds_per_attempt", "RB": "yds_per_carry"}.get(
            pos, "yds_per_reception")
        label = {"QB": "yards per attempt", "RB": "yards per carry"}.get(
            pos, "yards per reception")
        s = _best_season(field, min_gp=5)
        if s is not None:
            candidates.append((p, 1, "efficiency",
                               f"{_safe_float(s.get(field)):.1f} {label} "
                               f"in {s.get('season')}"))
    p = percentiles.get("breakout")
    if p is not None:
        s = _best_season("dominator_rating")
        if s is not None:
            candidates.append((p, 2, "breakout",
                               f"{round(_safe_float(s.get('dominator_rating')) * 100):.0f}% "
                               f"dominator rating in {s.get('season')}"))
    p = percentiles.get("athleticism")
    if p is not None:
        forty = _safe_float(athleticism.get("forty_yard"))
        ras = _safe_float(athleticism.get("ras_score"))
        if forty is not None:
            candidates.append((p, 3, "athleticism",
                               f"{forty:.2f} forty-yard dash"))
        elif ras is not None:
            candidates.append((p, 3, "athleticism", f"{ras:.1f} RAS"))
    p = percentiles.get("competition")
    if p is not None and sp_sos is not None and seasons:
        latest = max(seasons, key=lambda s: s.get("season") or 0)
        candidates.append((p, 4, "competition",
                           f"{_safe_float(sp_sos):.1f} SP+ strength of "
                           f"schedule in {latest.get('season')}"))
    if not candidates:
        return None
    pct, _order, comp, stat = max(candidates, key=lambda c: (c[0], -c[1]))
    return f"{_ordinal(pct)} percentile {_PCT_LABEL[comp]}: {stat}."


_SEASON_COLS = (
    "season", "games_played", "team", "conference",
    "pass_yards", "pass_tds", "pass_attempts", "completions", "interceptions",
    "rush_attempts", "rush_yards", "rush_tds",
    "receptions", "targets", "receiving_yards", "receiving_tds",
    "dominator_rating", "market_share_yards", "market_share_tds",
    "yds_per_carry", "yds_per_reception", "yds_per_attempt",
    "completion_pct", "td_int_ratio",
    # The model's per-season production price reads these (the
    # grading assembly loads them all): team_pass_yards selects the
    # pass-share dominator branch over the stored-dominator fallback,
    # sagarin_team_rating adjusts that share, and the room_*
    # aggregates carry the room multiplier. Without them the modal's
    # priced-season price silently diverged from the grade's own
    # price for the same season (Harris 2025: 67.4 displayed vs
    # 62.97 graded on the same basis, 2026-12-16 audit).
    "team_pass_yards", "sagarin_team_rating",
    "room_games", "room_mate_all_yds", "room_mate_rec_yds",
)


# ── Self-derived metrics surface (2026-11-29) ─────────────────────
# Metrics the pipeline derives itself from free feeds (CFBD
# play-by-play and team totals) and stores on the source rows, but
# which no surface displayed. Only site-derived fields are read
# here: the PBP rushing reads (migration 061, from the
# SportsDataverse ESPN play-by-play build) and team pass rate
# (CFBD team totals). Vendor-loaded charting columns and the
# modeled routes family are never read: the charting data is
# licensed for personal use only, and modeled counting stats are
# not presented as measurements (rulings, 2026-11-29).
_DERIVED_COLS = (
    "season", "pbp_rush_att", "pbp_exp12_rate", "pbp_exp20_rate",
    "pbp_stuff_ctx", "team_pass_rate",
)


def _derived_metrics(position, rows):
    """Plain-language derived-metric entries for the modal.

    rows: source-data season dicts carrying the _DERIVED_COLS
    fields. The latest season with data wins per block; an entry
    appears only when its value is stored. Labels are plain
    language; raw field names never reach the payload.
    """
    entries: list[dict[str, Any]] = []
    rows = [r for r in (rows or []) if r]
    pos = (position or "").upper()

    def _latest_with(keys):
        best = None
        for r in rows:
            if any(r.get(k) is not None for k in keys):
                if best is None or (r.get("season") or 0) > (
                        best.get("season") or 0):
                    best = r
        return best

    if pos == "RB":
        s = _latest_with(("pbp_exp12_rate", "pbp_exp20_rate",
                          "pbp_stuff_ctx", "pbp_rush_att"))
        if s:
            season = s.get("season")
            exp12 = _safe_float(s.get("pbp_exp12_rate"))
            if exp12 is not None:
                entries.append({
                    "label": "Carries of 12+ yards",
                    "value": f"{exp12 * 100:.1f}%",
                    "detail": f"{season} season",
                })
            exp20 = _safe_float(s.get("pbp_exp20_rate"))
            if exp20 is not None:
                entries.append({
                    "label": "Carries of 20+ yards",
                    "value": f"{exp20 * 100:.1f}%",
                    "detail": f"{season} season",
                })
            stuff = _safe_float(s.get("pbp_stuff_ctx"))
            if stuff is not None:
                entries.append({
                    "label": "Stuff rate vs. teammates",
                    "value": f"{stuff * 100:+.1f} pts",
                    "detail": (f"{season} season · carries stopped at "
                               "or behind the line, vs. his "
                               "teammates (lower is better)"),
                })
            att = _safe_float(s.get("pbp_rush_att"))
            if att is not None:
                entries.append({
                    "label": "Charted carries",
                    "value": f"{int(att):,}",
                    "detail": (f"{season} season · rushing attempts "
                               "charted from play-by-play"),
                })
    t = _latest_with(("team_pass_rate",))
    if t:
        rate = _safe_float(t.get("team_pass_rate"))
        if rate is not None:
            entries.append({
                "label": "Team pass rate",
                "value": f"{rate * 100:.1f}%",
                "detail": (f"{t.get('season')} season · share of his "
                           "team's attempts that were passes"),
            })
    return entries
_TARGET_ZONE_DEPTHS = ("deep", "intermediate", "short", "behind")
_TARGET_ZONE_DIRECTIONS = ("left", "middle", "right")


_TARGET_ZONE_ROW_LABELS = {"deep": "Deep", "intermediate": "Inter",
                           "short": "Short", "behind": "Behind"}


def _target_map_payload(by_cell, season, team, conn):
    """The Roles-shaped target map (player_roles._zone_payload's
    field set) built from parity-composed zone cells, or None when
    the stored composition predates the parity fields (migration
    069: receptions / touchdowns / big_catches / air_yards NULL).

    Mirrors the Roles semantics on the classified-target basis the
    prospect composition honestly has: shares, catch rate, yards
    per target and aDOT all divide by classified targets; aDOT is
    summed air yards over those targets (air is derivable for
    nearly every classified target - 53 of 54 in a sampled real
    game).  Fields with no prospect source stay None, exactly as
    the Roles payload emits None for its own missing rates:
    first_downs (not composed per cell), league baselines and
    trend windows (season aggregates only).  The team air-yards
    total (the air-share denominator) comes from the composed
    team totals table; absence reads as None, never a guess.
    """
    # Sound only when EVERY stored cell carries the parity fields:
    # an adopt-merge over a pre-069 composition can leave a mixed
    # player-season (new cells filled, adopted cells NULL), and
    # reading the NULL cells as zeros would understate them.  A
    # full recomposition makes the season uniform and the map
    # appears.
    if not by_cell or any(c[2] is None for c in by_cell.values()):
        return None

    def _cell(depth, direction):
        # A cell absent from storage in a parity composition is a
        # true zero (the composition wrote every targeted cell).
        return by_cell.get((depth, direction), (0, 0, 0, 0, 0, 0))

    total_primary = sum(c[0] for c in by_cell.values())
    total_secondary = sum(c[2] or 0 for c in by_cell.values())
    total_yards = sum(c[1] for c in by_cell.values())
    total_air = sum(c[5] or 0 for c in by_cell.values())

    def _share(part, whole):
        return round(part / whole * 100.0, 1) if whole else 0.0

    zones, td_cells, big_cells = [], [], []
    for depth in _TARGET_ZONE_DEPTHS:
        for direction in _TARGET_ZONE_DIRECTIONS:
            t, y, rec, td, big, air = _cell(depth, direction)
            rec = rec or 0
            td = td or 0
            big = big or 0
            air = air or 0
            row_label = _TARGET_ZONE_ROW_LABELS[depth]
            zones.append({
                "row": row_label, "col": direction,
                "primary": int(t), "secondary": int(rec),
                "share_primary": _share(t, total_primary),
                "share_secondary": _share(rec, total_secondary),
                "yards": int(y),
                "td": int(td), "int": 0,
                "first_downs": None,
                "avg_depth": round(air / t, 1) if t else 0.0,
                "catch_rate": (round(rec / t * 100.0, 1) if t else None),
                "rating": None,
                "league_catch_rate": None, "league_rating": None,
                "trend_last4": None, "trend_base": None,
                "trend_label": None,
            })
            if td > 0:
                td_cells.append({"row": row_label, "col": direction,
                                 "count": int(td)})
            if big > 0:
                big_cells.append({"row": row_label, "col": direction})
    team_air = None
    if team:
        try:
            trow = conn.execute(
                """SELECT air_yards
                   FROM rookie_prospect_target_zone_team_totals
                   WHERE season = %s AND team = %s""",
                (season, team),
            ).fetchone()
            if trow is not None:
                team_air = int(trow["air_yards"])
        except Exception:
            team_air = None
    catch_rate = (round(total_secondary / total_primary * 100.0, 1)
                  if total_primary else 0.0)
    deep_targets = sum(_cell("deep", d)[0]
                       for d in _TARGET_ZONE_DIRECTIONS)
    summary = {
        "adot": (round(total_air / total_primary, 1)
                 if total_primary else 0.0),
        "air_yards_share": (round(total_air / team_air * 100.0, 1)
                            if team_air else None),
        "catch_rate": catch_rate,
        "ypt_or_ypa": (round(total_yards / total_primary, 1)
                       if total_primary else 0.0),
        "deep_rate": _share(deep_targets, total_primary),
        "comp_pct": catch_rate,
    }
    return {
        "kind": "receiving",
        "zones": zones,
        "summary": summary,
        "td_cells": td_cells,
        "big_cells": big_cells,
        "volume": int(total_primary),
        "thin": total_primary < 10,
    }


def _target_zones_payload(player_id: str, seasons: list):
    """Target-map payload for the player's LATEST season with zone
    splits (migration 064), or None when he has none.

    games_covered is the stored count of validated games the splits
    were composed from (written with the splits, never inferred);
    games_played is the season line's own GP.  classified_share is
    the share of derived targets that carried a classifiable zone.
    All 12 depth x direction cells are emitted, zero-filled, so the
    renderer is a plain lookup.  When the stored composition
    carries the migration-069 parity fields, a Roles-shaped
    "target_map" rides alongside (the legacy "cells" shape is
    untouched - the current modal renders from it).  Any DB
    problem degrades to None: the modal simply omits the section.
    """
    team = None
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            try:
                zrows = conn.execute(
                    """SELECT season, depth, direction, targets, yards,
                              receptions, touchdowns, big_catches,
                              air_yards
                       FROM rookie_prospect_target_zones
                       WHERE player_id = %s""",
                    (player_id,),
                ).fetchall()
            except Exception:
                # The parity columns do not exist yet on this DB
                # (migration 069 not reached): read the legacy
                # shape; the parity fields stay absent.
                try:
                    conn.rollback()
                except Exception:
                    pass
                zrows = conn.execute(
                    """SELECT season, depth, direction, targets, yards
                       FROM rookie_prospect_target_zones
                       WHERE player_id = %s""",
                    (player_id,),
                ).fetchall()
            if not zrows:
                return None
            season = max(int(r["season"]) for r in zrows)
            crow = conn.execute(
                """SELECT games_covered, classified_targets, total_targets
                   FROM rookie_prospect_target_zone_coverage
                   WHERE player_id = %s AND season = %s""",
                (player_id, season),
            ).fetchone()
            for s in seasons or []:
                if int(s.get("season") or 0) == season:
                    team = s.get("team")
                    break
            by_cell = {}
            for r in zrows:
                if int(r["season"]) != season:
                    continue
                by_cell[(r["depth"], r["direction"])] = (
                    int(r["targets"]), int(r["yards"]),
                    r.get("receptions"), r.get("touchdowns"),
                    r.get("big_catches"), r.get("air_yards"))
            target_map = _target_map_payload(by_cell, season, team, conn)
    except Exception:
        return None
    cells = []
    for depth in _TARGET_ZONE_DEPTHS:
        for direction in _TARGET_ZONE_DIRECTIONS:
            t, y = by_cell.get((depth, direction), (0, 0))[:2]
            cells.append({"depth": depth, "direction": direction,
                          "targets": t, "yards": y})
    games_played = None
    for s in seasons or []:
        if int(s.get("season") or 0) == season:
            gp = s.get("games_played")
            games_played = int(gp) if gp is not None else None
            break
    games_covered = int(crow["games_covered"]) if crow else 0
    classified = int(crow["classified_targets"]) if crow else 0
    total = int(crow["total_targets"]) if crow else 0
    return {
        "season": season,
        "games_covered": games_covered,
        "games_played": games_played,
        "classified_share": round(classified / total, 4) if total else None,
        "cells": cells,
        "target_map": target_map,
    }


# ── Play-by-play derived metrics (migration 065) ───────────────────
# Display rows for the Metric Breakdown, built from the stored
# aggregates (rookie_prospect_pbp_derived) and game logs
# (rookie_prospect_pbp_game_logs).  Every number is a counted stat
# from validated play-by-play or the box scores - no estimates, and
# nothing here feeds a score.  Coverage discipline mirrors the
# target map: the play-by-play rows render only when the validated
# games cover at least 60% of the games he played, and the game-log
# rows only when the recorded game lines clear the same bar.

def _pbp_pct(part, whole):
    return f"{round(100.0 * part / whole)}%"


def _pbp_coverage_ok(covered, played):
    if not covered:
        return False
    if played is None:
        return True
    return covered >= 0.6 * played


def _pbp_median(vals):
    ordered = sorted(vals)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _pbp_log_rows(games, position, season):
    """Consistency + vs-top-defenses rows from one season's game
    lines.  Boom definition (stated wherever it is shown): skill
    players boom at 100+ scrimmage yards in a game; quarterbacks at
    300+ passing yards or 3+ passing touchdowns."""
    pos = (position or "").upper()
    if pos == "QB":
        vals = [int(g.get("pass_yds") or 0) for g in games]
        boom = sum(1 for g in games
                   if int(g.get("pass_yds") or 0) >= 300
                   or int(g.get("pass_td") or 0) >= 3)
        unit = "passing yards"
        boom_detail = "300+ passing yards or 3+ passing TDs"
    else:
        vals = [int(g.get("rush_yds") or 0) + int(g.get("rec_yds") or 0)
                for g in games]
        boom = sum(1 for v in vals if v >= 100)
        unit = "scrimmage yards"
        boom_detail = "100+ scrimmage yards"
    if not vals:
        return []
    rows = [{
        "label": "Median game",
        "value": f"{_pbp_median(vals):.0f}",
        "detail": f"median {unit} per game · best game {max(vals)} "
                  f"· {season}",
    }, {
        "label": "Boom games",
        "value": _pbp_pct(boom, len(vals)),
        "detail": f"share of games with {boom_detail} · {season}",
    }]
    flagged = [v for g, v in zip(games, vals) if g.get("vs_top10") is True]
    if len(flagged) >= 2:
        rate = sum(flagged) / len(flagged)
        overall = sum(vals) / len(vals)
        rows.append({
            "label": "Vs top-10 defenses",
            "value": f"{rate:.0f}",
            "detail": f"{unit} per game vs top-10 defenses · "
                      f"{overall:.0f} per game overall · {season}",
        })
    return rows


def _pbp_aggregate_rows(agg, position, season):
    """Usage / air-vs-YAC / chunk rows from one season's stored
    play-by-play aggregates.  Shares use the team denominators the
    derivation stored (named roster players only, the same
    discipline as target share)."""
    pos = (position or "").upper()
    rows = []

    def _int(key):
        return int(agg.get(key) or 0)

    if _int("team_tgt_rz") >= 8:
        rows.append({
            "label": "Red-zone target share",
            "value": _pbp_pct(_int("tgt_rz"), _int("team_tgt_rz")),
            "detail": f"{_int('tgt_rz')} of {_int('team_tgt_rz')} team "
                      f"targets inside the 20 · {season}",
        })
    if _int("team_car_rz") >= 8:
        rows.append({
            "label": "Red-zone carry share",
            "value": _pbp_pct(_int("car_rz"), _int("team_car_rz")),
            "detail": f"{_int('car_rz')} of {_int('team_car_rz')} team "
                      f"carries inside the 20 · {season}",
        })
    if _int("plays_carries") >= 10:
        rows.append({
            "label": "Carries inside the 5",
            "value": str(_int("car_inside5")),
            "detail": f"carries from inside the 5 · {_int('car_rz')} "
                      f"red-zone carries · {season}",
        })
    if _int("team_tgt_3rd") >= 8:
        rows.append({
            "label": "Third-down target share",
            "value": _pbp_pct(_int("tgt_3rd"), _int("team_tgt_3rd")),
            "detail": f"{_int('tgt_3rd')} of {_int('team_tgt_3rd')} "
                      f"team targets on third down · {season}",
        })
    if _int("team_car_3rd") >= 8:
        rows.append({
            "label": "Third-down carry share",
            "value": _pbp_pct(_int("car_3rd"), _int("team_car_3rd")),
            "detail": f"{_int('car_3rd')} of {_int('team_car_3rd')} "
                      f"team carries on third down · {season}",
        })
    tgt_script = _int("tgt_lead") + _int("tgt_trail")
    if tgt_script >= 10:
        rows.append({
            "label": "Targets while trailing",
            "value": _pbp_pct(_int("tgt_trail"), tgt_script),
            "detail": f"{_int('tgt_trail')} of {tgt_script} targets "
                      f"with his team trailing · {season}",
        })
    car_script = _int("car_lead") + _int("car_trail")
    if car_script >= 10:
        rows.append({
            "label": "Carries while trailing",
            "value": _pbp_pct(_int("car_trail"), car_script),
            "detail": f"{_int('car_trail')} of {car_script} carries "
                      f"with his team trailing · {season}",
        })
    classified = _int("air_classified")
    if classified >= 10:
        air_yds = _int("air_yards")
        rec_yds = _int("air_rec_yards")
        rows.append({
            "label": "Air yards per catch",
            "value": f"{air_yds / classified:.1f}",
            "detail": f"on {classified} catches with a charted throw "
                      f"point · {season}",
        })
        if rec_yds > 0:
            yac = rec_yds - air_yds
            rows.append({
                "label": "YAC per reception",
                "value": f"{yac / classified:.1f}",
                "detail": f"{_pbp_pct(yac, rec_yds)} of those yards "
                          f"came after the catch · {season}",
            })
    if pos in ("WR", "TE"):
        total, top = _int("rec_yds_total"), agg.get("rec_top3") or []
        kind, plays_word = "receiving", "catches"
    elif pos == "RB":
        total, top = _int("rush_yds_total"), agg.get("rush_top3") or []
        kind, plays_word = "rushing", "runs"
    else:
        total, top = 0, []
        kind, plays_word = "", ""
    if total >= 200 and top:
        rows.append({
            "label": "Top-3 play share",
            "value": _pbp_pct(sum(int(v) for v in top), total),
            "detail": f"share of his {kind} yards on his {len(top)} "
                      f"longest {plays_word} · {season}",
        })
    return rows


def _pbp_derived_payload(player_id: str, seasons: list, position):
    """(block, rows) for the player's stored play-by-play derived
    data (migration 065), or (None, []) when he has none.

    The block reports the latest season with aggregates, its
    validated-games coverage, the raw aggregates, and (under the
    same coverage gate) the per-game lines the Game Log section
    renders.  Rows are the
    Metric Breakdown entries ({label, value, detail}) from the
    latest aggregates season and the latest game-log season, each
    side shown only when its own coverage clears 60% of the games
    he played that season.  Any DB problem degrades to (None, []).
    """
    import json as _json

    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            arows = conn.execute(
                """SELECT * FROM rookie_prospect_pbp_derived
                   WHERE player_id = %s""",
                (player_id,),
            ).fetchall()
            lrows = conn.execute(
                """SELECT season, games FROM rookie_prospect_pbp_game_logs
                   WHERE player_id = %s""",
                (player_id,),
            ).fetchall()
    except Exception:
        return None, []
    if not arows and not lrows:
        return None, []
    played_by_season = {}
    for s in seasons or []:
        gp = s.get("games_played")
        if gp is not None:
            played_by_season[int(s.get("season") or 0)] = int(gp)

    agg = None
    agg_season = None
    if arows:
        agg_season = max(int(r["season"]) for r in arows)
        agg = next(r for r in arows if int(r["season"]) == agg_season)
    logs = None
    logs_season = None
    logs_by_season: dict = {}
    for r in lrows or []:
        raw = r["games"]
        if isinstance(raw, str):
            try:
                raw = _json.loads(raw)
            except Exception:
                raw = []
        if raw:
            logs_by_season[int(r["season"])] = raw
    if logs_by_season:
        logs_season = max(logs_by_season)
        logs = logs_by_season[logs_season]

    def _logs_ok(season, lines):
        return bool(lines) and len(lines) >= 3 and _pbp_coverage_ok(
            len(lines), played_by_season.get(season))

    def _emit_line(g):
        # The six original fields are counted on every stored line;
        # the volume fields (attempts, carries, receptions, targets)
        # exist only where the derivation recorded them - absent
        # stays None so the renderer dashes the cell instead of
        # printing a fabricated zero.
        def _opt(key):
            v = g.get(key)
            if v is None:
                return None
            try:
                return int(v)
            except (TypeError, ValueError):
                return None

        return {
            "opp": g.get("opp") or "",
            "pass_att": _opt("pass_att"),
            "pass_cmp": _opt("pass_cmp"),
            "pass_yds": int(g.get("pass_yds") or 0),
            "pass_td": int(g.get("pass_td") or 0),
            "pass_int": _opt("pass_int"),
            "rush_att": _opt("rush_att"),
            "rush_yds": int(g.get("rush_yds") or 0),
            "rush_td": int(g.get("rush_td") or 0),
            "targets": _opt("targets"),
            "receptions": _opt("receptions"),
            "rec_yds": int(g.get("rec_yds") or 0),
            "rec_td": int(g.get("rec_td") or 0),
            "vs_top10": (g.get("vs_top10")
                         if isinstance(g.get("vs_top10"), bool) else None),
        }

    rows: list = []
    if agg is not None and _pbp_coverage_ok(
            int(agg.get("games_covered") or 0),
            played_by_season.get(agg_season)):
        rows.extend(_pbp_aggregate_rows(agg, position, agg_season))
    logs_ok = _logs_ok(logs_season, logs)
    if logs_ok:
        rows.extend(_pbp_log_rows(logs, position, logs_season))
    # Every season whose stored lines clear the same gate, latest
    # first: the Game Log section renders one table per season (the
    # site game log's stacked-season pattern).  A season that fails
    # the gate simply does not appear.
    games_by_season = [
        {"season": s,
         "games": [_emit_line(g) for g in logs_by_season[s]]}
        for s in sorted(logs_by_season, reverse=True)
        if _logs_ok(s, logs_by_season[s])
    ]

    aggregates = {}
    if agg is not None:
        for key, value in agg.items():
            if key in ("player_id", "season", "updated_at"):
                continue
            if key in ("rec_top3", "rush_top3") and isinstance(value, str):
                try:
                    value = _json.loads(value)
                except Exception:
                    value = []
            aggregates[key] = value
    block = {
        "season": max([s for s in (agg_season, logs_season)
                       if s is not None], default=None),
        "games_covered": (int(agg.get("games_covered") or 0)
                          if agg is not None else 0),
        "games_played": played_by_season.get(agg_season),
        "logs_games": len(logs) if logs else 0,
        "logs_season": logs_season,
        "aggregates": aggregates,
        # The Game Log section's per-game lines, under the same
        # coverage gate as the summary rows above, in stored
        # (chronological) order: "games" stays the latest gated
        # season's lines for existing consumers, and
        # "games_by_season" carries every gated season, latest
        # first, for the section's stacked per-season tables.
        # Empty when no season clears the gate, so the section
        # hides rather than showing a partial log.
        "games": (games_by_season[0]["games"] if games_by_season
                  else []),
        "games_by_season": games_by_season,
    }
    return block, rows


# ── Explanation layer: hit-rate cohorts, class z-score, trajectory ──
# Display only. Nothing in this section feeds a grade: the cohort is
# DEFINED by the grade, so feeding it back would be circular. Every
# figure is computed from stored data at serve time, and every piece
# is absent (never estimated) when its data cannot support it.

# Cohort outcome basis. Classes 2016-2022 are the archive classes
# whose four-year NFL outcome windows are complete. Member outcomes
# come from prospect_nfl_outcomes (migration 086), populated from
# nflverse season stats keyed by gsis — the verified source. The
# store the cohort read before (player_weekly_metrics) is a partial
# Sleeper cache: it never carried most 2016-2018 players at all
# (41% of linked archive players in those classes have zero weekly
# rows in their whole window; where it does carry a player it is
# accurate), which is why the classes used to stop at 2019. The
# outcomes table joins to the archive through
# historical_prospect_grades on (class, position, normalized name)
# — the same bridge the populate script resolved identities with;
# a key shared by two outcome rows with different peaks is
# ambiguous and dropped, and an archive player with no matching
# outcome row carries a peak of 0 (no verified NFL production),
# never the weekly figure. A "top-N season" is a season whose PPR
# total clears the position's top-N cutoff, the cutoff measured on
# the deep-pool 2023-2025 seasons (median of the three yearly
# cutoffs) in the weekly store, whose recent seasons are complete,
# so a player's outcome never depends on how thin his own seasons'
# pool was.
_COHORT_CLASSES = (2016, 2017, 2018, 2019, 2020, 2021, 2022)
_COHORT_TIERS = {"QB": 12, "TE": 12, "RB": 24, "WR": 24}
# Outcome tiers for the stacked distribution bar: each cohort
# member's best season (NFL years 1-4) bucketed by finish,
# position-relative, measured with the same serve-time cutoff
# machinery as the headline tier (the headline tier is the second
# boundary of each list). RB/WR: top-12 / 13-24 / 25-36 / outside
# top-36; QB/TE: top-6 / 7-12 / 13-24 / outside top-24.
_COHORT_TIER_RANKS = {"QB": (6, 12, 24), "TE": (6, 12, 24),
                      "RB": (12, 24, 36), "WR": (12, 24, 36)}
_COHORT_CUTOFF_SEASONS = (2023, 2024, 2025)
# The cohort floor starts five points under the player's own
# grade and snaps UP to a display-band floor (94/90/80/70) when
# one lies in that span, so a 93.5 reads against 90+, not against
# a widened pool around his grade. The block prints only when at
# least _COHORT_MIN_N players clear the floor; below that the
# floor steps down in fives (never under _COHORT_FLOOR_MIN) and
# the cohort is suppressed rather than padded.
_COHORT_MIN_N = 5
_COHORT_BAND_FLOORS = (94, 90, 80, 70)
_COHORT_FLOOR_MIN = 60

_cohort_cache: dict[str, Any] = {}
_class_z_cache: dict[tuple, Any] = {}


def _cohort_name_key(name):
    """Identity bridge key between the archive and the grades /
    outcomes tables: the exact normalization the outcomes populate
    script resolves with (NFKD, combining marks stripped, lowercase
    a-z and spaces only, trailing generational suffixes dropped).
    The two must not drift apart, or the join silently thins."""
    import re
    import unicodedata
    n = unicodedata.normalize("NFKD", name or "")
    n = "".join(c for c in n if not unicodedata.combining(c))
    n = n.lower()
    n = re.sub(r"[^a-z ]", "", n)
    n = re.sub(r"\s+", " ", n).strip()
    for suf in (" jr", " sr", " iii", " ii", " iv", " v"):
        if n.endswith(suf):
            n = n[: -len(suf)]
    return n


def _cohort_floor(grade):
    """The cohort floor for a grade: five points under the grade,
    snapped UP to a display-band floor when one lies inside
    [grade-5, grade] — Mestemaker's 93.54 floors at 90, Marsh's
    82.42 at 80, Green's 74.89 at 70; Baugh's 77.83 has no band
    floor in its span and stays 72.83. When two floors sit in the
    span the higher one wins: the cohort hugs the player's own
    band first."""
    lo = float(grade) - 5.0
    for f in _COHORT_BAND_FLOORS:
        if lo <= f <= grade:
            return float(f)
    return lo


def _cohort_floor_step(floor_now):
    """One five-point step down from a cohort floor, snapping UP
    to a band floor the step crosses (from 94 the next floor is
    90, not 89; from 72.83 it is 70, not 67.83)."""
    nxt = float(floor_now) - 5.0
    for f in _COHORT_BAND_FLOORS:
        if nxt < f < floor_now:
            return float(f)
    return nxt


def _cohort_stats(members, cutoffs, position, grade):
    """Pure cohort math. members: [(grade, peak_ppr)] for one
    position (archive classes, linked players only); cutoffs:
    {position: {rank: points}} — the serve-time top-N season
    cutoffs. Returns the cohort dict, or None when the sample
    cannot support it: the cohort is every member graded at or
    above a floor anchored to this player's own grade — five
    points under it, snapped up to his display-band floor when
    one sits in that span (see _cohort_floor). There is no upper
    bound: everyone graded above the player is in. When fewer
    than _COHORT_MIN_N members clear the floor it steps down in
    fives, snapping to band floors it crosses, never under
    _COHORT_FLOOR_MIN; below _COHORT_MIN_N even there, the
    cohort is suppressed, never padded. The printed floor is the
    exact floor floored to a whole number, so it never reads
    higher than the truth.

    Alongside the headline line, the payload carries the full
    outcome distribution for the stacked bar: every pool member
    bucketed by his best-season finish (peak vs the tier
    cutoffs), shares rounded to a tenth with the residual on the
    largest bucket so they sum to exactly 100."""
    pos = (position or "").upper()
    cuts = (cutoffs or {}).get(pos) or {}
    ranks = _COHORT_TIER_RANKS.get(pos) or ()
    tier = _COHORT_TIERS.get(pos)
    if not ranks or tier is None or tier not in cuts \
            or any(r not in cuts for r in ranks):
        return None
    if grade is None or not members:
        return None
    grade = float(grade)
    floor_l = _cohort_floor(grade)
    pool = [(g, p) for g, p in members if g >= floor_l]
    while len(pool) < _COHORT_MIN_N and floor_l > _COHORT_FLOOR_MIN:
        floor_l = max(float(_COHORT_FLOOR_MIN),
                      _cohort_floor_step(floor_l))
        pool = [(g, p) for g, p in members if g >= floor_l]
    n = len(pool)
    if n < _COHORT_MIN_N:
        return None
    import math
    floor_label = f"{int(math.floor(floor_l))}+"
    thr = cuts[tier]
    hits = sum(1 for _, p in pool if p >= thr)
    pct = int(round(100.0 * hits / n))
    bounds = [cuts[r] for r in ranks]
    counts = [0] * (len(ranks) + 1)
    for _, p in pool:
        for i, bound in enumerate(bounds):
            if p >= bound:
                counts[i] += 1
                break
        else:
            counts[-1] += 1
    shares = [round(100.0 * c / n, 1) for c in counts]
    resid = round(100.0 - sum(shares), 1)
    if resid:
        big = max(range(len(counts)), key=lambda i: counts[i])
        shares[big] = round(shares[big] + resid, 1)
    labels = ([f"Top {ranks[0]}"]
              + [f"{ranks[i - 1] + 1}-{ranks[i]}"
                 for i in range(1, len(ranks))]
              + [f"Outside top {ranks[-1]}"])
    tiers = [{"label": labels[i], "count": counts[i],
              "share": shares[i]} for i in range(len(counts))]
    classes = f"{_COHORT_CLASSES[0]}-{_COHORT_CLASSES[-1]}"
    classes_short = f"{_COHORT_CLASSES[0]}-{str(_COHORT_CLASSES[-1])[-2:]}"
    line = (f"Of {n} {pos}s graded {floor_label} in the {classes} "
            f"classes, {pct}% posted a top-{tier} season in their "
            f"first 4 years.")
    basis = (f"Top-{tier} season: {thr:.0f}+ PPR points in one "
             f"season, the top-{tier} cutoff across "
             f"{_COHORT_CUTOFF_SEASONS[0]}-{_COHORT_CUTOFF_SEASONS[-1]}. "
             f"Cohort: {pos}s graded {floor_label} in the "
             f"{classes} classes — the floor is this prospect's "
             f"grade minus five, snapped up to his grade-band "
             f"floor when one sits in that span, stepping down "
             f"in fives only when fewer than {_COHORT_MIN_N} "
             f"players clear it (complete four-year outcomes, "
             f"verified NFL stats).")
    meta = f"{n} {pos}s graded {floor_label} · {classes_short}"
    return {"n": n, "hits": hits, "pct": pct, "tier": tier,
            "points": int(round(thr)), "line": line, "basis": basis,
            "floor": floor_label, "meta": meta, "tiers": tiers}


def _cohort_data():
    """Assemble {position: [(grade, peak_ppr)]} plus the positional
    per-rank points cutoffs. Member peaks come from
    prospect_nfl_outcomes (best of ppr_y1..ppr_y4), joined to the
    archive through historical_prospect_grades on (class,
    position, normalized name); the cutoffs come from the weekly
    store's deep-pool boards for the cutoff seasons. Cached for
    the process lifetime, like the module's other population
    caches; None when either store is unavailable."""
    if "data" in _cohort_cache:
        return _cohort_cache["data"]
    data = None
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            arows = conn.execute(
                "SELECT player_name, position, prospect_score,"
                " draft_class_year FROM prospect_class_archive"
                " WHERE draft_class_year = ANY(%s)"
                " AND position = ANY(%s) AND sleeper_id IS NOT NULL"
                " AND prospect_score IS NOT NULL",
                (list(_COHORT_CLASSES), list(_COHORT_TIERS)),
            ).fetchall()
            orows = conn.execute(
                "SELECT g.name, g.position, g.draft_class_year,"
                " o.ppr_y1, o.ppr_y2, o.ppr_y3, o.ppr_y4"
                " FROM prospect_nfl_outcomes o"
                " JOIN historical_prospect_grades g"
                "   ON g.player_id = o.player_id"
                " WHERE g.draft_class_year = ANY(%s)"
                " AND g.position = ANY(%s)",
                (list(_COHORT_CLASSES), list(_COHORT_TIERS)),
            ).fetchall()
            srows = conn.execute(
                "SELECT player_id, season, position, SUM(ppr_pts) AS tot"
                " FROM player_weekly_metrics"
                " WHERE season = ANY(%s)"
                " GROUP BY player_id, season, position",
                (list(_COHORT_CUTOFF_SEASONS),),
            ).fetchall()
        peaks: dict[tuple, float] = {}
        ambiguous: set = set()
        for r in orows:
            year = r.get("draft_class_year")
            pos = (r.get("position") or "").upper()
            name = _cohort_name_key(r.get("name"))
            if year is None or pos not in _COHORT_TIERS or not name:
                continue
            key = (int(year), pos, name)
            peak = max((_safe_float(r.get(c)) or 0.0) for c in
                       ("ppr_y1", "ppr_y2", "ppr_y3", "ppr_y4"))
            if key in peaks and peaks[key] != peak:
                ambiguous.add(key)
            peaks.setdefault(key, peak)
        for key in ambiguous:
            peaks.pop(key, None)
        boards: dict[tuple, list] = {}
        for r in srows:
            pid, season = r.get("player_id"), r.get("season")
            tot = _safe_float(r.get("tot"))
            if pid is None or season is None or tot is None:
                continue
            bkey = (int(season), (r.get("position") or "").upper())
            boards.setdefault(bkey, []).append(tot)
        cutoffs: dict[str, dict] = {}
        for pos, ranks in _COHORT_TIER_RANKS.items():
            pos_cuts: dict[int, float] = {}
            for rank in ranks:
                yearly = []
                for season in _COHORT_CUTOFF_SEASONS:
                    vals = sorted(boards.get((season, pos)) or [],
                                  reverse=True)
                    if len(vals) >= rank:
                        yearly.append(vals[rank - 1])
                if len(yearly) == len(_COHORT_CUTOFF_SEASONS):
                    yearly.sort()
                    pos_cuts[rank] = yearly[len(yearly) // 2]
            if len(pos_cuts) == len(ranks):
                cutoffs[pos] = pos_cuts
        members: dict[str, list] = {}
        for r in arows:
            pos = (r.get("position") or "").upper()
            grade = _safe_float(r.get("prospect_score"))
            year = r.get("draft_class_year")
            if pos not in _COHORT_TIERS or grade is None \
                    or year is None:
                continue
            key = (int(year), pos,
                   _cohort_name_key(r.get("player_name")))
            members.setdefault(pos, []).append(
                (grade, peaks.get(key, 0.0)))
        if members and len(cutoffs) == len(_COHORT_TIER_RANKS):
            data = {"members": members, "cutoffs": cutoffs}
    except Exception:
        log.debug("[rookie_api] cohort data failed", exc_info=True)
        data = None
    if data:
        _cohort_cache["data"] = data
    return data


def _prospect_cohort(position, grade):
    data = _cohort_data()
    if not data:
        return None
    pos = (position or "").upper()
    return _cohort_stats(
        data["members"].get(pos) or [], data["cutoffs"], pos, grade)


def _class_z(grade, grades):
    """Z of a grade within a population of grades (population SD).
    None when the population is too small (< 10) or has no spread."""
    import math
    vals = [float(g) for g in grades if g is not None]
    if grade is None or len(vals) < 10:
        return None
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    sd = math.sqrt(var)
    if sd <= 0:
        return None
    return round((float(grade) - mean) / sd, 2)


def _live_class_z(row):
    """Z of a live player's stored grade within his own class at his
    position (the rookie_rankings population for that class)."""
    year = row.get("draft_class_year")
    pos = (row.get("position") or "").upper()
    grade = _safe_float(row.get("prospect_score"))
    if year is None or not pos or grade is None:
        return None
    key = (int(year), pos)
    if key not in _class_z_cache:
        grades: list = []
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                rows = conn.execute(
                    "SELECT rr.prospect_score FROM rookie_rankings rr"
                    " JOIN rookie_prospects rp"
                    " ON rp.player_id = rr.player_id"
                    " WHERE rr.draft_class_year = %s"
                    " AND rp.position = %s"
                    " AND rr.prospect_score IS NOT NULL",
                    (int(year), pos),
                ).fetchall()
            grades = [_safe_float(r.get("prospect_score")) for r in rows]
        except Exception:
            log.debug("[rookie_api] class z population failed",
                      exc_info=True)
            grades = []
        _class_z_cache[key] = grades
    return _class_z(grade, _class_z_cache[key])


def _trajectory_for(snaps, current):
    """Pure trajectory math. snaps: [(date, score)] in any order.
    The anchor is the latest snapshot at least 30 days before the
    newest snapshot, skipping the player's first week of history
    (the intake ramp, when the pipeline is still assembling his
    file and the stored grades swing wildly). None when no anchor
    qualifies or the grade has not moved."""
    from datetime import timedelta
    if current is None:
        return None
    by_date: dict[Any, float] = {}
    for d, s in snaps:
        if d is None or s is None:
            continue
        by_date[d] = float(s)
    if len(by_date) < 2:
        return None
    dates = sorted(by_date)
    first, latest = dates[0], dates[-1]
    cutoff = latest - timedelta(days=30)
    ramp_end = first + timedelta(days=7)
    cands = [d for d in dates if ramp_end <= d <= cutoff]
    if not cands:
        return None
    anchor = cands[-1]
    a_score = by_date[anchor]
    if abs(float(current) - a_score) < 0.05:
        return None
    return {"from_score": round(a_score, 1),
            "from_date": anchor.isoformat(),
            "to_score": round(float(current), 1)}


def _grade_trajectory(player_id, current):
    """Grade trajectory from the dated snapshot history the pipeline
    already stores (rookie_value_history). None when the player has
    no usable history."""
    if not player_id or current is None:
        return None
    try:
        from datetime import datetime
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT snapshot_date, prospect_score"
                " FROM rookie_value_history"
                " WHERE player_id = %s AND prospect_score IS NOT NULL"
                " ORDER BY snapshot_date",
                (player_id,),
            ).fetchall()
        snaps = []
        for r in rows:
            d = r.get("snapshot_date")
            if isinstance(d, datetime):
                d = d.date()
            s = _safe_float(r.get("prospect_score"))
            if d is not None and s is not None:
                snaps.append((d, s))
        return _trajectory_for(snaps, _safe_float(current))
    except Exception:
        log.debug("[rookie_api] trajectory failed", exc_info=True)
        return None


def _archetype_fits_payload(arch: dict) -> list:
    """R6 fits disclosure for one classify_archetype result: the
    top two fits by value, plus any gate-capped fit beyond them
    (a capped fit must be visible even when it is not top-two -
    Mestemaker's Distributor sits third, at exactly its 68 cap).
    Each entry: {"label", "fit", "capped"}; capped marks a fit a
    gate printed at its ceiling rather than measured."""
    fits = (arch or {}).get("fits") or {}
    capped = set((arch or {}).get("fits_capped") or [])
    ranked = sorted(
        ((k, v) for k, v in fits.items() if v is not None),
        key=lambda kv: -kv[1])
    picked = [k for k, _v in ranked[:2]]
    picked += [k for k, _v in ranked[2:] if k in capped]
    by_label = dict(ranked)
    return [{"label": k, "fit": by_label[k], "capped": k in capped}
            for k in picked]


def _get_prospect_detail(player_id: str, row: dict) -> dict:
    """Everything the prospect modal needs beyond the rankings row.

    All null-safe: missing tables/rows/columns degrade to None/[].
    """
    detail: dict[str, Any] = {
        "seasons": [],
        "athleticism": {},
        "utilization_score": None,
        "experience_score": None,
        "breakout_age": None,
        "breakout_season": None,
        "breakout_phrase": None,
        "season_lines": [],
        "season_line_columns": [],
        "testing": [],
        "mock_trend": None,
        "advanced": [],
        "advanced_seasons": [],
        "advanced_marks": {},
        "derived_metrics": [],
        "archetype": None,
        "archetype_receipt": None,
        "archetype_confidence": None,
        "archetype_fits": [],
        "component_scores": {},
        "production_basis": None,
        "target_zones": None,
        "pbp_derived": None,
        "talent_score": None,
        "capital_delta": None,
        "composite_stars": None,
        "in_season": False,
        "cohort": None,
        "class_z": None,
        "trajectory": None,
    }
    seasons: list[dict[str, Any]] = []
    athleticism: dict[str, Any] = {}
    derived_rows: list[dict[str, Any]] = []
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            try:
                # The source column rides along so placeholder /
                # rookie_eval rows can be dropped below (the grading
                # assembly excludes them the same way); environments
                # without the column fall back to the plain query.
                try:
                    srows = conn.execute(
                        "SELECT " + ", ".join(_SEASON_COLS) + ", source" +
                        " FROM rookie_prospect_source_data"
                        " WHERE player_id = %s ORDER BY season",
                        (player_id,),
                    ).fetchall()
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    srows = conn.execute(
                        "SELECT " + ", ".join(_SEASON_COLS) +
                        " FROM rookie_prospect_source_data"
                        " WHERE player_id = %s ORDER BY season",
                        (player_id,),
                    ).fetchall()
                seasons = _drop_placeholder_seasons(
                    [_row_to_dict(s) for s in srows])
                for s in seasons:
                    s.pop("source", None)
            except Exception:
                seasons = []
            # Self-derived columns (PBP rushing reads + team pass
            # rate): separate query so _SEASON_COLS stays untouched.
            # Same placeholder exclusions as the season query.
            try:
                try:
                    drows = conn.execute(
                        "SELECT " + ", ".join(_DERIVED_COLS) + ", source" +
                        " FROM rookie_prospect_source_data"
                        " WHERE player_id = %s ORDER BY season",
                        (player_id,),
                    ).fetchall()
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    drows = conn.execute(
                        "SELECT " + ", ".join(_DERIVED_COLS) +
                        " FROM rookie_prospect_source_data"
                        " WHERE player_id = %s ORDER BY season",
                        (player_id,),
                    ).fetchall()
                derived_rows = [_row_to_dict(r) for r in drows]
                derived_rows = [r for r in derived_rows
                                if r.get("source") != "rookie_eval"]
                if seasons:
                    _kept = {s.get("season") for s in seasons}
                    derived_rows = [r for r in derived_rows
                                    if r.get("season") in _kept]
                for r in derived_rows:
                    r.pop("source", None)
            except Exception:
                derived_rows = []
            try:
                arow = conn.execute(
                    """SELECT forty_yard, vertical_inches, broad_jump_in,
                              three_cone, short_shuttle, bench_reps,
                              speed_score, ras_score
                       FROM rookie_prospect_athleticism
                       WHERE player_id = %s""",
                    (player_id,),
                ).fetchone()
                athleticism = _row_to_dict(arow) if arow else {}
            except Exception:
                athleticism = {}
            comp_col = _composite_col(conn)
            if comp_col:
                try:
                    prow = conn.execute(
                        "SELECT " + comp_col + " AS composite_stars"
                        " FROM rookie_prospects WHERE player_id = %s",
                        (player_id,),
                    ).fetchone()
                    if prow and prow.get("composite_stars") is not None:
                        detail["composite_stars"] = int(prow["composite_stars"])
                except Exception:
                    pass
            # WEPA opponent-adjusted efficiency (best normalized score, any season).
            try:
                wrow = conn.execute(
                    """SELECT adj_efficiency_score FROM rookie_prospect_wepa
                       WHERE player_id = %s AND adj_efficiency_score IS NOT NULL
                       ORDER BY adj_efficiency_score DESC LIMIT 1""",
                    (player_id,),
                ).fetchone()
                if wrow and wrow.get("adj_efficiency_score") is not None:
                    detail["wepa_score"] = float(wrow["adj_efficiency_score"])
            except Exception:
                pass
            # Team context: SP+ rating + SOS for the latest season's school.
            try:
                school = row.get("school")
                latest_season = max(
                    (int(s.get("season") or 0) for s in seasons), default=0)
                if school and latest_season:
                    trow = conn.execute(
                        """SELECT sp_rating, sp_sos, talent_composite
                           FROM rookie_team_context
                           WHERE school = %s AND season = %s""",
                        (school, latest_season),
                    ).fetchone()
                    if trow:
                        detail["sp_rating"] = _safe_float(trow.get("sp_rating"))
                        detail["sp_sos"] = _safe_float(trow.get("sp_sos"))
                        detail["talent_composite"] = _safe_float(
                            trow.get("talent_composite"))
            except Exception:
                pass
    except Exception:
        pass

    detail["seasons"] = seasons
    detail["athleticism"] = athleticism
    try:
        detail["derived_metrics"] = _derived_metrics(
            row.get("position"), derived_rows)
    except Exception:
        detail["derived_metrics"] = []
    detail["target_zones"] = _target_zones_payload(player_id, seasons)
    _pbp_block, _pbp_rows = _pbp_derived_payload(
        player_id, seasons, row.get("position"))
    detail["pbp_derived"] = _pbp_block
    # The play-by-play rows ride the derived_metrics list itself
    # (PR #3312's builder is on this base): one list, one renderer
    # path, rows in the Metric Breakdown section.
    detail["derived_metrics"] = list(detail["derived_metrics"]) + _pbp_rows
    # Component scores the rankings table does not persist: compute on the fly
    # with the model's own functions from the season lines.
    try:
        from data_building.rookie_pipeline.prospect_model import (
            calc_utilization_score, calc_experience_score,
            _role_gated_seasons, _season_targets_guarded,
        )
        if seasons:
            # score_prospect applies the targets-integrity guard to
            # every season at entry, so the legs it publishes are
            # computed from guarded reads. These serve-time
            # recomputes must read the same guarded seasons: on raw
            # rows, a fragment targets value (below receptions, or a
            # >90% catch rate on 20+) silently moved the modal's
            # utilization away from the grade's for 162 of 368
            # ranked players (2026-12-16 sweep; worst +57 points).
            _gseasons = [_season_targets_guarded(s) for s in seasons]
            # 3.8: utilization is Optional now (None when the latest
            # season carries no opportunity stats) - store None, not
            # a crashed float() swallowed by the except below. The
            # read is role-gated exactly as in score_prospect, so the
            # modal shows the same utilization the grade used.
            _util = calc_utilization_score(
                _role_gated_seasons(_gseasons, row.get("position") or ""),
                row.get("position") or "")
            detail["utilization_score"] = (
                round(float(_util), 1) if _util is not None else None)
            detail["experience_score"] = round(
                float(calc_experience_score(_gseasons, row.get("position") or "")), 1)
    except Exception:
        pass
    try:
        detail["breakout_age"], detail["breakout_season"] = _compute_breakout(
            seasons, row.get("age"), row.get("position"))
        detail["breakout_phrase"] = _breakout_phrase(
            seasons, detail["breakout_season"], detail["breakout_age"])
    except Exception:
        detail["breakout_age"] = None
        detail["breakout_season"] = None
        detail["breakout_phrase"] = None
    try:
        detail["mock_trend"] = _get_mock_trend(player_id)
    except Exception:
        detail["mock_trend"] = None
    try:
        detail["advanced"] = _build_advanced_metrics(
            row.get("position"), seasons, athleticism, row,
            wepa_score=detail.get("wepa_score"))
    except Exception:
        detail["advanced"] = []
    # True population percentiles for the Advanced tab (percentile-only
    # presentation), against the historical drafted population.
    _fill_advanced_percentiles(detail, row.get("position"))
    # v3.2: per-season advanced rows + best/career marks from stored rows.
    try:
        detail["advanced_seasons"] = _advanced_season_rows(seasons)
        detail["advanced_marks"] = _advanced_marks(seasons)
    except Exception:
        detail["advanced_seasons"] = []
        detail["advanced_marks"] = {}
    # v3.2 transparent capital: stored with the score at grading time.
    detail["talent_score"] = _safe_float(row.get("talent_score"))
    detail["capital_delta"] = _safe_float(row.get("capital_delta"))
    # v3.4: the row's grading mode, stored with the score at grading time.
    detail["in_season"] = bool(row.get("in_season"))
    # v3.2 archetype: the stored label wins; rows graded before v3.2 are
    # classified live from their season lines so the chip still resolves.
    detail["archetype"] = row.get("archetype")
    detail["archetype_receipt"] = row.get("archetype_receipt")
    detail["archetype_confidence"] = row.get("archetype_confidence")
    if seasons:
        try:
            from data_building.rookie_pipeline.prospect_archetypes import (
                classify_archetype,
            )
            _arch_profile = {
                "weight_lbs": row.get("weight_lbs"),
                "forty_yard": (athleticism or {}).get("forty_yard"),
                # v3.7: no projected_pick - the live fallback labeler
                # reads no draft capital either (the module ignores
                # the key regardless; the row's pick stays display
                # metadata only, e.g. the modal's Mock Pick line).
                "age": row.get("age"),
            }
            _arch = classify_archetype(
                row.get("position") or "", seasons, profile=_arch_profile)
            if not detail["archetype"]:
                detail["archetype"] = _arch.get("archetype")
                detail["archetype_receipt"] = _arch.get("archetype_receipt")
                detail["archetype_confidence"] = _arch.get(
                    "archetype_confidence")
            # R6 (2026-12-10 audit F6): disclose the fits behind the
            # label - the top two, plus any gate-capped fit beyond
            # them (a capped fit is a ceiling, not a measurement, and
            # is marked as such). Attached only when the recompute
            # agrees with the served label, so the numbers can never
            # argue with the title above them.
            if (detail["archetype"]
                    and _arch.get("archetype") == detail["archetype"]):
                detail["archetype_fits"] = _archetype_fits_payload(_arch)
        except Exception:
            pass
    # Percentile display model: full panel, band tag, in-season state and
    # the strongest-evidence receipt for the Tag card. Testing presence is
    # read off the athleticism row itself (forty/RAS), never the stored
    # score, so an untested player gets no athleticism percentile.
    _pct_row = dict(row)
    _pct_row["forty_yard"] = (athleticism or {}).get("forty_yard")
    _pct_row["ras_score"] = (athleticism or {}).get("ras_score")
    _pcts = component_percentiles(
        _pct_row, reference_population(row.get("position")),
        seasons=seasons)
    detail["percentiles"] = _pcts
    detail["tag"] = prospect_tag(row.get("prospect_score"))
    _latest = (max(seasons, key=lambda s: s.get("season") or 0)
               if seasons else None)
    # v3.4: the stored grading-mode flag (set at line above from the
    # rankings row) succeeds the data-state check; the check remains
    # only as the fallback for rows carrying no flag.
    detail["in_season"] = chip_in_season(
        row.get("in_season"),
        _latest.get("season") if _latest else None,
        _latest.get("games_played") if _latest else None)
    detail["evidence_receipt"] = strongest_evidence_receipt(
        row.get("position"), seasons, athleticism, _pcts,
        sp_sos=detail.get("sp_sos"))
    # Component scores for the modal's Grade Breakdown: the stored
    # leg scores themselves (the panel used to print percentiles,
    # which for production ranked a different season than the leg
    # prices; see the Becker display audit, 2026-11-28).
    detail["component_scores"] = {
        comp: _safe_float(row.get(field))
        for comp, field in _PCT_SCORE_FIELD.items()
        if comp in ("production", "efficiency", "breakout", "competition")
    }
    # Scouting notes pass through untouched (2026-12-01 audit): the
    # old prose guard dropped every line containing "target" when any
    # season's stored targets were below its receptions, which also
    # deleted unrelated lines (the "Big target at 6-4, 222" portrait)
    # and could hide the whole notes section. It was also redundant:
    # the notes builder already refuses to build a line from such a
    # season (prospect_model's targets guard in _build_reasons), and
    # the metrics that actually consume targets skip the offending
    # season in _build_advanced_metrics. No prose guard lives here.
    # Season lines (rate + completed-season percentile) and the Testing
    # table rows for the modal's Production / Overview surfaces.
    try:
        detail["season_lines"] = _season_lines(row.get("position"), seasons)
        detail["season_line_columns"] = _season_line_columns(
            row.get("position"))
        # Prod column data: the priced season's production price and
        # the one-line basis under the Production score.
        _prices, _priced_season = _production_prices(
            row.get("position"), seasons)
        for _line in detail["season_lines"]:
            _is_priced = (_priced_season is not None
                          and _line.get("season") == _priced_season)
            _line["priced"] = bool(_is_priced)
            _line["prod_price"] = (round(_prices[_priced_season], 1)
                                   if _is_priced else None)
        detail["production_basis"] = _production_basis(
            row.get("position"), seasons, _priced_season)
    except Exception:
        detail["season_lines"] = []
        detail["season_line_columns"] = []
    try:
        detail["testing"] = _testing_rows(athleticism, row.get("position"))
    except Exception:
        detail["testing"] = []
    # Explanation layer (display only; see the section at the top of
    # this builder's helpers): the hit-rate cohort for his grade
    # floor, his z within his own class at his position, and his
    # grade trajectory. Each stays None when its data cannot
    # support it, and the modal omits what is absent.
    try:
        detail["cohort"] = _prospect_cohort(
            row.get("position"), _safe_float(row.get("prospect_score")))
    except Exception:
        detail["cohort"] = None
    try:
        detail["class_z"] = _live_class_z(row)
    except Exception:
        detail["class_z"] = None
    try:
        detail["trajectory"] = _grade_trajectory(
            player_id, _safe_float(row.get("prospect_score")))
    except Exception:
        detail["trajectory"] = None
    return detail


@rookie_bp.route("/active-class")
def active_class():
    from data_building.rookie_pipeline.pipeline import get_active_rookie_class
    year = get_active_rookie_class()
    return jsonify({"draft_class_year": year})


def _attach_rank_deltas(result: list[dict], year: int) -> None:
    """Rank movement vs the oldest board snapshot in the trailing window.

    Positive delta = moved up. Absent history degrades to null. Shared by
    the /rankings endpoint and the server-rendered board shell so both
    surfaces print the same movement triangles.
    """
    try:
        _deltas = _get_rank_deltas(year)
        for d in result:
            pid = d.get("player_id")
            cur = d.get("overall_rank")
            old = _deltas.get(pid) if pid else None
            if old is not None and cur:
                try:
                    d["rank_delta"] = int(old) - int(cur)
                except (TypeError, ValueError):
                    d["rank_delta"] = None
            else:
                d["rank_delta"] = None
    except Exception:
        for d in result:
            d.setdefault("rank_delta", None)


def _attach_board_enrichment(result: list[dict]) -> None:
    """Percentile display model (board rework): band tag, component
    percentiles within position, and the In-Season chip. The chip reads
    the row's stored v3.4 grading-mode flag when the row carries one
    (chip_in_season); the data-state check is the fallback for flagless
    rows. Shared by the /rankings endpoint and the server-rendered board
    shell so the static rows carry identical percentiles and bands."""
    try:
        _pops: dict = {}
        _season_map = _get_latest_season_map(
            [d.get("player_id") for d in result])
        _seasons_map = _get_seasons_map(
            [d.get("player_id") for d in result])
        for d in result:
            _pos = (d.get("position") or "").upper()
            if _pos not in _pops:
                _pops[_pos] = reference_population(_pos)
            d["percentiles"] = component_percentiles(
                d, _pops[_pos],
                seasons=_seasons_map.get(d.get("player_id")))
            d["tag"] = prospect_tag(d.get("prospect_score"))
            _ls = _season_map.get(d.get("player_id"))
            d["in_season"] = chip_in_season(
                d.get("in_season"),
                _ls[0] if _ls else None, _ls[1] if _ls else None)
    except Exception:
        log.debug("[rookie_api] percentile enrichment skipped",
                  exc_info=True)


# ── Featured board tier ─────────────────────────────────────────────
# The board leads with a featured pool; the full class stays one tap
# away (the client's Featured / All prospects toggle). A row is
# featured when ANY of:
#   (a) a fresh big board carries a real read on him — the same
#       latest_market lookup the market blend prices from, so the
#       flag and the price can never disagree; a below-board 262
#       price is NOT a read and never features anyone by itself;
#   (b) his latest stored season that names a conference was played
#       in a power conference, on the model's own conference pricing
#       (_conf_quality at or above the power floor below);
#   (c) his pre-blend talent grade is 70 or better, so a small-school
#       player the model loves surfaces even with no board read;
#   (d) he was actually drafted — a known actual pick, read from the
#       same stored rookie_prospects picks the realized-capital
#       overlay prices from. Being drafted is the strongest
#       relevance signal there is, so a first-rounder at an
#       independent school (Notre Dame stores "FBS Independents",
#       which clause (b) can never price as power) still leads.
#       Pre-draft classes store no actual picks, so the clause is
#       inert there by construction.
# Display only: grades, ranks and capital math are untouched, and
# ranks stay the stored class ranks in both views (a filtered view
# may skip numbers; it never renumbers). Fail-soft throughout: an
# unflagged row (archive boards, any classifier error) is treated as
# featured by the client, so a broken classifier degrades to today's
# full board, never an empty one.

_FEATURED_TALENT_MIN = 70.0
# The power floor derives from the model's own conference table:
# CONF_QUALITY's power entries bottom out at the Big East's 0.82 and
# the top G5 conference (the American) sits at 0.78, so 0.82 is the
# table's own power line, not a school list.
_POWER_CONF_QUALITY_MIN = 0.82
_FEATURED_MATCH_TTL_SECONDS = 600
_featured_match_cache: dict = {}
_featured_pick_cache: dict = {}


def _board_matched_ids(draft_year, rows):
    """player_ids with a real fresh big-board read for the class.

    Replays apply_market's own lookup (latest_market + _MarketIndex
    + market_pick) over the board rows, so clause (a) features
    exactly the players the blend priced off a real read; players
    the blend priced below-board (no read on any fresh board) are
    absent by construction. Cached per class for the SSR TTL.
    Fail-soft: an empty set on any error (clause (a) never fires).
    """
    import time as _time
    try:
        year = int(draft_year)
    except (TypeError, ValueError):
        return set()
    now = _time.time()
    cached = _featured_match_cache.get(year)
    if cached and now - cached[0] < _FEATURED_MATCH_TTL_SECONDS:
        return cached[1]
    matched: set = set()
    try:
        from data_building.rookie_pipeline.draft_board_snapshots import (
            latest_market)
        from data_building.rookie_pipeline.market_blend import (
            _MarketIndex, market_pick)
        market = latest_market(year) or {}
        if market:
            index = _MarketIndex(market)
            for r in rows:
                if market_pick(index.lookup(r)):
                    pid = r.get("player_id")
                    if pid:
                        matched.add(pid)
    except Exception:
        log.debug("[rookie_api] featured board-match lookup failed",
                  exc_info=True)
        matched = set()
    _featured_match_cache[year] = (now, matched)
    return matched


def _actual_pick_map(draft_year):
    """player_id -> actual draft pick for the class, from the same
    stored picks the realized-capital overlay reads
    (rookie_prospects.actual_pick where draft_confirmed, via
    pipeline.load_actual_picks_from_db). Completed classes only: a
    pre-draft class stores no confirmed picks, so the map is empty
    and clause (d) cannot fire. Cached per class on the match TTL.
    Fail-soft: an empty map on any error (clause (d) never fires).
    """
    import time as _time
    try:
        year = int(draft_year)
    except (TypeError, ValueError):
        return {}
    now = _time.time()
    cached = _featured_pick_cache.get(year)
    if cached and now - cached[0] < _FEATURED_MATCH_TTL_SECONDS:
        return cached[1]
    picks: dict = {}
    try:
        from dashboard_services.db import get_conn
        from data_building.rookie_pipeline.pipeline import (
            load_actual_picks_from_db)
        with get_conn() as conn:
            stored = load_actual_picks_from_db(year, conn) or {}
        picks = {pid: info.get("actual_pick")
                 for pid, info in stored.items()
                 if info.get("actual_pick")}
    except Exception:
        log.debug("[rookie_api] featured actual-pick lookup failed",
                  exc_info=True)
        picks = {}
    _featured_pick_cache[year] = (now, picks)
    return picks


def _latest_season_conference(seasons):
    """The conference of a player's latest stored season that names
    one (the displayed school's season, in the normal case). Seasons
    arrive ordered by season ascending. None when no stored season
    names a conference."""
    conf = None
    for s in seasons or []:
        c = (s or {}).get("conference")
        if c:
            conf = c
    return conf


def _is_power_conference(conf) -> bool:
    if not conf:
        return False
    try:
        from data_building.rookie_pipeline.prospect_model import (
            _conf_quality)
        return _conf_quality(conf) >= _POWER_CONF_QUALITY_MIN
    except Exception:
        return False


def _attach_featured(result, draft_year=None) -> None:
    """Set the featured flag on board rows (see the tier note
    above). Runs after board enrichment on the /rankings endpoint
    and the server-rendered shell alike, so both surfaces agree."""
    if not result:
        return
    try:
        matched = (_board_matched_ids(draft_year, result)
                   if draft_year else set())
        picked = (_actual_pick_map(draft_year)
                  if draft_year else {})
        seasons = _get_seasons_map(
            [d.get("player_id") for d in result])
        for d in result:
            feat = d.get("player_id") in matched
            if not feat:
                feat = d.get("player_id") in picked
            if not feat:
                feat = _is_power_conference(
                    _latest_season_conference(
                        seasons.get(d.get("player_id"))))
            if not feat:
                t = _safe_float(d.get("talent_score"))
                feat = t is not None and t >= _FEATURED_TALENT_MIN
            d["featured"] = bool(feat)
        # A classifier that features nobody is broken, not curated:
        # fall back to the full board rather than an empty default.
        if not any(d.get("featured") for d in result):
            for d in result:
                d["featured"] = True
    except Exception:
        log.debug("[rookie_api] featured attach failed", exc_info=True)
        for d in result:
            d.setdefault("featured", True)


# ── Market facts: real dynasty value + rookie ADP ─────────────────────
# A prospect carries a dynasty VALUE only once the market prices him:
# the has-value test is the Class Strength test verbatim (see
# _cs_live_class_players) — draft_confirmed AND a stored sleeper_id
# AND that id present, with value > 0, in the live main-pool value
# map. The stored rookie_value columns are a grade-only translation
# and are NEVER presented as a value anywhere in this feature; they
# remain an internal ordering key (display_value) only. Rookie ADP
# comes from the adp_service snapshot store (the dated
# league_adp_rookie_{sf,1qb}_{year} cache files), the same source the
# board overlay has always read — not the Trade Intel series.

# Default board order (Kaedon ruling 2026-12-05): players with a real
# value lead the board, ordered by value; everyone else follows in
# grade order (stored overall_rank), grade carried alongside. The
# ordering basis format is SF — flip this one constant to "value"
# for a 1QB basis.
_BOARD_ORDER_VALUE_FIELD = "sf_value"


def _market_facts(d, mv_map, draft_confirmed=None):
    """(has_value, value, sf_value) for one row under the has-value
    test. Each format's value is carried independently (a player can
    hold an SF price without a 1QB one); both are None when the test
    fails. `draft_confirmed` overrides the row's own flag for the
    detail path, which resolves the stored flag directly."""
    v1 = vsf = None
    sid = str(d.get("sleeper_id") or "") or None
    confirmed = (d.get("draft_confirmed") if draft_confirmed is None
                 else draft_confirmed)
    if confirmed and sid:
        mv = mv_map.get(sid) or {}
        cand1 = _safe_float(mv.get("value"))
        candsf = _safe_float(mv.get("sf_value"))
        if cand1 is not None and cand1 > 0:
            v1 = cand1
        if candsf is not None and candsf > 0:
            vsf = candsf
    return (v1 is not None or vsf is not None), v1, vsf


def _attach_market_rows(rows, mv_map=None, draft_confirmed=None):
    """Stamp has_value / value / sf_value on row copies in place:
    the gated market facts above, nulls for everyone else."""
    if mv_map is None:
        mv_map = _cs_mv_map()
    for d in rows:
        has_value, v1, vsf = _market_facts(d, mv_map, draft_confirmed)
        d["has_value"] = has_value
        d["value"] = v1
        d["sf_value"] = vsf


def _board_default_sort_key(d):
    """The default board order: has-value players first, by the
    basis value descending; the rest by stored overall_rank."""
    hv = bool(d.get("has_value"))
    basis = _safe_float(d.get(_BOARD_ORDER_VALUE_FIELD)) or 0.0
    rank = _safe_float(d.get("overall_rank"))
    return (0 if hv else 1,
            -basis if hv else 0.0,
            rank if rank is not None else float("inf"))


def _attach_rookie_adp(result, year) -> None:
    """Overlay dynasty rookie ADP (avg_pick = 1QB, sf_avg_pick = SF)
    from the dated snapshot cache files, matched by sleeper_id with
    a normalized-name fallback for unlinked prospects. Fail-soft:
    any error leaves the rows without ADP fields."""
    try:
        import glob as _glob, json as _adpj
        from utils.paths import DATA_DIR as _DATA_DIR

        def _load_adp_file(is_sf: bool) -> dict:
            suffix = "sf" if is_sf else "1qb"
            plain = _DATA_DIR / f"league_adp_rookie_{suffix}_{year}.json"
            if plain.exists():
                return _adpj.loads(plain.read_text())
            dated = sorted(_glob.glob(str(_DATA_DIR / f"league_adp_rookie_{suffix}_{year}_*.json")))
            if dated:
                return _adpj.loads(open(dated[-1]).read())
            return {}

        def _extract(raw: dict) -> dict[str, float]:
            out: dict[str, float] = {}
            for pid, entry in raw.items():
                if isinstance(entry, dict):
                    v = entry.get("avg_pick")
                else:
                    v = float(entry) if entry else None
                if v:
                    out[str(pid)] = float(v)
            return out

        sf_map  = _extract(_load_adp_file(True))
        qb1_map = _extract(_load_adp_file(False))

        # Name-based fallback using players_index for prospects missing sleeper_id
        _sid_to_norm: dict[str, str] = {}
        try:
            from utils.paths import CACHE_DIR as _CD
            _pi_path = _CD / "players_index.json"
            if _pi_path.exists():
                _pi = _adpj.loads(_pi_path.read_text())
                for _sid, _pdata in _pi.items():
                    _pn = _pdata.get("name", "")
                    if _pn:
                        _sid_to_norm[str(_sid)] = _normalize_player_name(_pn)
        except Exception:
            logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

        def _by_name(m: dict) -> dict[str, float]:
            # A normalized name claimed by two different sleeper ids
            # is ambiguous (the 2026 files carry two Justin
            # Jeffersons and two Antonio Williamses): attaching
            # either player's ADP to an unlinked prospect could hand
            # him a namesake's number, so an ambiguous name drops
            # out of the fallback entirely - fail-closed, the same
            # rule the market blend's namesake guard applies.
            counts: dict[str, int] = {}
            for s in m:
                n = _sid_to_norm.get(s)
                if n:
                    counts[n] = counts.get(n, 0) + 1
            return {_sid_to_norm[s]: v for s, v in m.items()
                    if s in _sid_to_norm and counts[_sid_to_norm[s]] == 1}

        sf_by_name:  dict[str, float] = _by_name(sf_map)
        qb1_by_name: dict[str, float] = _by_name(qb1_map)

        for d in result:
            sid = str(d.get("sleeper_id") or "")
            if sid:
                if sid in sf_map:  d["sf_avg_pick"] = sf_map[sid]
                if sid in qb1_map: d["avg_pick"]    = qb1_map[sid]
            else:
                pname = _normalize_player_name(d.get("name") or "")
                if pname:
                    if pname in sf_by_name:  d["sf_avg_pick"] = sf_by_name[pname]
                    if pname in qb1_by_name: d["avg_pick"]    = qb1_by_name[pname]
    except Exception:
        logging.getLogger(__name__).debug("suppressed exception", exc_info=True)


def get_board_rows(draft_year: int) -> list[dict[str, Any]]:
    """Board rows for the server-rendered /prospects shell.

    The same _get_rankings source rows the /rankings endpoint serves,
    with the same board enrichment attached (rank deltas, component
    percentiles, band tag, in-season flag), so a server-rendered row
    prints the identical grade and percentiles the API returns for that
    player. The market facts (has-value gating + rookie ADP) are
    attached too, so the shell's rows print the same value/ADP pairs
    the client board renders; the trajectory overlay stays endpoint
    material. Enrichment runs on per-row copies, never on the cached
    rankings rows. Fail-soft: [] on error.
    """
    try:
        rows = [_row_to_dict(r) for r in _get_rankings(draft_year)]
    except Exception:
        log.debug("[rookie_api] board rows failed", exc_info=True)
        return []
    _attach_rank_deltas(rows, draft_year)
    _attach_board_enrichment(rows)
    _attach_featured(rows, draft_year)
    _attach_market_rows(rows)
    _attach_rookie_adp(rows, draft_year)
    return rows


# ── Past-class archive boards (migration 058) ─────────────────────────────
# prospect_class_archive holds one graded row per drafted QB/RB/WR/TE
# for the classes the live pipeline never stored, written by
# scripts/build_reference_population.py from the same scores that run
# grades for the percentile pools, under the model current at run
# time. Past-class boards read ONLY this table; the migration-050
# reference rows stay percentile anchors and never surface as board
# rows (their one reader remains _reference_rows, used below purely
# to price percentiles, exactly as the live board uses it).
#
# Archive player ids are ARCHIVE_<year>_<POS>_<name slug>, unique on
# the archive table's own key (position, draft_class_year,
# player_name); the /player branch below resolves them.

ARCHIVE_ID_PREFIX = "ARCHIVE_"
_archive_cache: dict = {}


def _archive_slug(name) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")
    return slug or "player"


def archive_player_id(year, position, name) -> str:
    return (f"{ARCHIVE_ID_PREFIX}{int(year)}_"
            f"{(position or '').upper()}_{_archive_slug(name)}")


def _parse_archive_player_id(player_id):
    """(year, position, slug) for an archive id, else None."""
    if not player_id or not str(player_id).startswith(ARCHIVE_ID_PREFIX):
        return None
    parts = str(player_id)[len(ARCHIVE_ID_PREFIX):].split("_", 2)
    if len(parts) != 3:
        return None
    try:
        year = int(parts[0])
    except (TypeError, ValueError):
        return None
    return year, parts[1].upper(), parts[2]


def _archive_store_rows(year=None):
    """Raw archive rows for one class (or every class when year is
    None). Fail-soft: [] on any DB error, including the table not
    existing yet, so a pre-migration deploy serves empty past-class
    boards instead of erroring."""
    key = year if year is not None else "all"
    if key in _archive_cache:
        return _archive_cache[key]
    rows = []
    try:
        from dashboard_services.db import get_conn
        cols = ("player_name, position, draft_class_year, school,"
                " actual_pick, prospect_score, production_score,"
                " efficiency_score, breakout_profile_score,"
                " competition_score, model_version")
        with get_conn() as conn:
            # key_reasons (the stored scouting notes) arrives with
            # migration 071 and sleeper_id with migration 074; a
            # pre-migration deploy falls back to the legacy column
            # set so the boards keep serving, with the newer fields
            # simply absent (the 069 fallback pattern).
            for select_cols in (cols + ", key_reasons, sleeper_id",
                                cols + ", key_reasons", cols):
                sql = f"SELECT {select_cols} FROM prospect_class_archive"
                try:
                    if year is None:
                        fetched = conn.execute(sql).fetchall() or []
                    else:
                        fetched = conn.execute(
                            sql + " WHERE draft_class_year = %s",
                            (year,)).fetchall() or []
                    rows = [dict(r) for r in fetched]
                    break
                except Exception:
                    rows = []
                    try:
                        conn.rollback()
                    except Exception:
                        pass
    except Exception:
        log.debug("[rookie_api] archive rows failed", exc_info=True)
        rows = []
    if rows:
        _archive_cache[key] = rows
    return rows


def _archive_percentiles(row, population, ref_row):
    """Percentile panel for one archive row, on the live board's own
    definitions. Production / efficiency / breakout rank the player's
    raw drivers against the position's driver distributions: the
    driver values are the marks the backfill stored for him in the
    reference pool (best completed-season primary rate, best per-play
    rate, best dominator), read through the pool's one sanctioned
    reader. Competition ranks his stored component score against the
    pool's score distribution. The three driver components' SCORES
    are never ranked directly: they clip at 100 and plateau, which is
    why the live board abandoned score shares for them (see the PCT
    note at PCT_COMPONENTS). A missing driver or a pool under
    PCT_MIN_POPULATION hides the percentile (None), never fakes it.
    """
    pos = (row.get("position") or "").upper()
    drivers = {c: None for c in _PCT_RAW_COMPONENTS}
    if ref_row:
        rates = _json_obj(ref_row.get("season_rates"), [])
        if isinstance(rates, list):
            rvals = [x for x in (_safe_float(v) for v in rates)
                     if x is not None]
            if rvals:
                drivers["production"] = max(rvals)
        marks = _json_obj(ref_row.get("advanced_marks"), {})
        if isinstance(marks, dict):
            eff_mark = _PCT_EFFICIENCY_DRIVER.get(
                pos, _PCT_EFFICIENCY_DRIVER["WR"])[1]
            drivers["efficiency"] = _safe_float(
                _mark_value(marks, eff_mark))
            drivers["breakout"] = _safe_float(
                _mark_value(marks, _PCT_BREAKOUT_MARK))
    dists = population.get("drivers") or {}
    out = {}
    for comp in _PCT_RAW_COMPONENTS:
        out[comp] = component_percentile(
            drivers.get(comp), dists.get(comp))
    out["competition"] = component_percentile(
        row.get("competition_score"),
        (population.get("values") or {}).get("competition"))
    return out


def _archive_ref_lookup(position):
    """{(name key, class year): reference row} at one position, for
    percentile driver lookup only. The reference rows themselves are
    never copied into a board row."""
    pos = (position or "").upper()
    out = {}
    for r in _reference_rows(pos):
        name = (r.get("player_name") or "").strip().lower()
        yr = r.get("draft_class_year")
        if name and yr is not None:
            try:
                out[(name, int(yr))] = r
            except (TypeError, ValueError):
                continue
    return out


def _archive_headshot(store_row, pos):
    """(sleeper_id, headshot_url) for an archive row: his stored
    sleeper_id's Sleeper CDN thumb, resolving the id from
    players_index by name+position (the comp resolver's rule) when
    the row has none. Archive players are drafted NFL players, so
    the Sleeper thumb is their photo; a row with no resolvable id
    keeps '' and the modal falls back to initials rather than
    showing a wrong face."""
    sid = store_row.get("sleeper_id")
    if not sid:
        sid = _comp_index_sleeper_id(
            {"name": store_row.get("player_name"), "position": pos})
    sid = str(sid) if sid else None
    return sid, _sleeper_thumb(sid)


def _shape_archive_rows(store_rows):
    """Archive store rows -> board rows: ranks from grade order
    (overall across the given set, position rank within position),
    band tag, driver percentiles. The caller decides the set: one
    class for a year board, every class for the combined board, so
    ranks always describe the board actually being shown."""
    rows = []
    pops: dict = {}
    ref_lookups: dict = {}
    for r in store_rows:
        pos = (r.get("position") or "").upper()
        if pos not in ("QB", "RB", "WR", "TE"):
            continue
        score = _safe_float(r.get("prospect_score"))
        if score is None:
            continue
        if pos not in pops:
            pops[pos] = reference_population(pos)
            ref_lookups[pos] = _archive_ref_lookup(pos)
        yr = r.get("draft_class_year")
        _archive_sid, _archive_hs = _archive_headshot(r, pos)
        ref_row = ref_lookups[pos].get(
            ((r.get("player_name") or "").strip().lower(),
             int(yr) if yr is not None else None))
        d = {
            "player_id": archive_player_id(
                yr, pos, r.get("player_name")),
            "name": r.get("player_name"),
            "position": pos,
            "school": r.get("school") or "",
            "draft_class_year": yr,
            "actual_pick": r.get("actual_pick"),
            "prospect_score": score,
            # The stored leg scores ride the board row exactly as the
            # live rankings rows carry them: the modal's Grade
            # Breakdown fallback and the comparables profile both read
            # them off the row.
            "production_score": _safe_float(r.get("production_score")),
            "efficiency_score": _safe_float(r.get("efficiency_score")),
            "breakout_profile_score": _safe_float(
                r.get("breakout_profile_score")),
            "competition_score": _safe_float(r.get("competition_score")),
            "model_version": r.get("model_version"),
            "archive": True,
            "rank_delta": None,
            "in_season": False,
            # Migration 074: the crosswalk-resolved NFL identity,
            # carried on the shaped row for the graded-class surface
            # and any future by-sleeper join. (The standard player
            # modal does not read it — its prospect lookup scans the
            # live classes only.) Absent (None) until the
            # builder/backfill resolves him.
            "sleeper_id": _archive_sid,
            # His NFL photo, from the same sleeper_id: archive
            # profiles (Hyatt, Fournette) rendered initials-only
            # before this, because the shaped row carried no
            # headshot field at all.
            "headshot_url": _archive_hs,
        }
        # Scouting Notes: the stored key_reasons (migration 071)
        # ride the row exactly as the live rankings rows carry them,
        # so the modal renders the same bullet string for an archive
        # player as for a live one. Attached only when stored: a
        # NULL/empty column means no notes were generated for his
        # file, and the section stays absent rather than empty.
        if r.get("key_reasons"):
            d["key_reasons"] = r["key_reasons"]
        d["percentiles"] = _archive_percentiles(d | r, pops[pos], ref_row)
        d["tag"] = prospect_tag(score)
        rows.append(d)
    rows.sort(key=lambda x: -(x["prospect_score"]))
    pos_counts: dict = {}
    for i, d in enumerate(rows, start=1):
        d["overall_rank"] = i
        pos_counts[d["position"]] = pos_counts.get(d["position"], 0) + 1
        d["position_rank"] = pos_counts[d["position"]]
    return rows


def _archive_board_rows(year):
    """Board rows for one archive class year ([] when the class has
    no archive rows)."""
    return _shape_archive_rows(_archive_store_rows(year))


def _archive_source_player_id(year, name):
    """The pipeline player id the source-data store keys on
    (ROOKIE_<year>_<slug>) for an archive player's name: the id the
    historical season-lines backfill persisted his per-season lines
    under. Mirrors the backfill's own id rule exactly (regex slug,
    periods become separators - not ingestion._slug, which strips
    them first). None when the name slugs to nothing."""
    slug = re.sub(r"[^A-Z0-9]+", "_", (name or "").upper()).strip("_")
    return f"ROOKIE_{year}_{slug}" if slug else None


def _source_data_seasons(player_id):
    """Stored per-season lines for one player from
    rookie_prospect_source_data, read and placeholder-filtered
    exactly as the live detail path reads them (the source column
    rides along so placeholder / rookie_eval rows drop the same
    way; environments without the column fall back to the plain
    query). [] when the player has no stored seasons, and on any
    DB error."""
    seasons = []
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            try:
                srows = conn.execute(
                    "SELECT " + ", ".join(_SEASON_COLS) + ", source" +
                    " FROM rookie_prospect_source_data"
                    " WHERE player_id = %s ORDER BY season",
                    (player_id,),
                ).fetchall()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                srows = conn.execute(
                    "SELECT " + ", ".join(_SEASON_COLS) +
                    " FROM rookie_prospect_source_data"
                    " WHERE player_id = %s ORDER BY season",
                    (player_id,),
                ).fetchall()
            seasons = _drop_placeholder_seasons(
                [_row_to_dict(s) for s in srows])
            for s in seasons:
                s.pop("source", None)
    except Exception:
        seasons = []
    return seasons


def _sleeper_in_nfl_pool(sleeper_id) -> bool:
    """True when sleeper_id is in the site's NFL player pool
    (players_index, the same index the standard player modal
    resolves through load_players_index). Fail-soft False: a
    missing or unreadable index hides the bridge rather than
    offering a profile that cannot open."""
    if not sleeper_id:
        return False
    try:
        from utils.utils import load_players_index
        index = load_players_index() or {}
    except Exception:
        return False
    return str(sleeper_id) in index


def _live_draft_confirmed(player_id) -> bool:
    """The stored draft_confirmed flag for a live prospect row.
    Fail-soft False: the bridge gate fails closed, so a prospect
    whose confirmation cannot be read never offers a profile."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            row = conn.execute(
                "SELECT draft_confirmed FROM rookie_prospects"
                " WHERE player_id = %s", (player_id,)).fetchone()
    except Exception:
        return False
    return bool(row and row.get("draft_confirmed"))


def _live_actual_pick(player_id):
    """The stored actual draft pick for a live prospect row, or
    None (pre-draft, undrafted, or unreadable - fail-soft, the
    modal simply omits the Draft pick line)."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            row = conn.execute(
                "SELECT actual_pick FROM rookie_prospects"
                " WHERE player_id = %s", (player_id,)).fetchone()
    except Exception:
        return None
    if not row:
        return None
    pick = _safe_float(row.get("actual_pick"))
    return int(pick) if pick is not None else None


def _attach_profile_bridge(payload, *, draft_confirmed: bool):
    """The prospect modal's bridge to the standard player modal.

    Normalizes the payload's sleeper_id (string or None) and sets
    has_player_profile: True only when the stored sleeper_id
    resolves in the NFL player pool AND the caller vouches the
    player is drafted. Archive rows are drafted by construction;
    live rows pass their stored draft_confirmed, so a name-only
    auto-link to an NFL namesake can never light the bridge for
    an undrafted prospect (the Class Strength has-value gate's
    guard, applied to the modal). The sleeper_id rides the
    payload either way; the modal reads it only when the flag
    is set."""
    sid = payload.get("sleeper_id")
    payload["sleeper_id"] = str(sid) if sid else None
    payload["has_player_profile"] = bool(
        payload["sleeper_id"] and draft_confirmed
        and _sleeper_in_nfl_pool(payload["sleeper_id"]))
    return payload


def _archive_detail(player_id):
    """Detail payload for one archive player, or None.

    Everything the archive's own stores carry, in the same payload
    shape the live detail bundle emits: grade, the stored component
    leg scores (the Grade Breakdown), component percentiles, band,
    pick, school, his standing in his own class, his stored
    scouting notes (key_reasons, migration 071 - carried on the
    board row by _shape_archive_rows, so the detail inherits them
    verbatim), and his stored combine testing (the reference row's
    testing marks, through the live path's own _testing_rows).
    Season Lines and the Metric Breakdown join them when the
    historical season-lines backfill persisted his per-season
    lines in rookie_prospect_source_data, built through the live
    detail path's own builders. The Game Log joins them when the
    historical game-log backfill persisted his per-game lines.
    Sections whose inputs were never persisted for archive
    classes (target zones) stay absent: the modal omits the
    sections that have no data rather than rendering placeholders
    for them.
    """
    parsed = _parse_archive_player_id(player_id)
    if not parsed:
        return None
    year, pos, slug = parsed
    store = _archive_store_rows(year)
    match = next(
        (r for r in store
         if (r.get("position") or "").upper() == pos
         and _archive_slug(r.get("player_name")) == slug),
        None)
    if match is None:
        return None
    board = _shape_archive_rows(store)
    row = next((d for d in board
                if d["player_id"] == player_id), None)
    if row is None:
        return None
    detail = dict(row)
    detail["percentiles"] = row.get("percentiles") or {}
    detail["class_size"] = len(board)
    detail["position_class_size"] = sum(
        1 for d in board if d["position"] == pos)
    # Grade Breakdown: the stored leg scores themselves, keyed the
    # way the live detail bundle keys them.
    detail["component_scores"] = {
        comp: _safe_float(match.get(field))
        for comp, field in _PCT_SCORE_FIELD.items()
        if comp in ("production", "efficiency", "breakout", "competition")
    }
    # Explanation layer (display only, same builders as the live
    # detail): the hit-rate cohort for his grade floor, his z within
    # his own class at his position (the archive store rows are the
    # population), and his grade trajectory when the snapshot
    # history carries his pipeline id. Each stays None when its
    # data cannot support it.
    detail["cohort"] = None
    detail["class_z"] = None
    detail["trajectory"] = None
    try:
        detail["cohort"] = _prospect_cohort(
            pos, _safe_float(match.get("prospect_score")))
    except Exception:
        detail["cohort"] = None
    try:
        detail["class_z"] = _class_z(
            _safe_float(match.get("prospect_score")),
            [_safe_float(r.get("prospect_score")) for r in store
             if (r.get("position") or "").upper() == pos])
    except Exception:
        detail["class_z"] = None
    try:
        _src_id = _archive_source_player_id(
            year, match.get("player_name"))
        if _src_id:
            detail["trajectory"] = _grade_trajectory(
                _src_id, _safe_float(match.get("prospect_score")))
    except Exception:
        detail["trajectory"] = None
    # Testing: the reference row for this player stored his combine
    # marks at backfill time (testing_marks, keyed by the athleticism
    # field names). An untested player stored {} and gets no rows.
    try:
        ref_row = _archive_ref_lookup(pos).get(
            ((match.get("player_name") or "").strip().lower(), int(year)))
        marks = _json_obj(
            (ref_row or {}).get("testing_marks"), {})
        if isinstance(marks, dict) and marks:
            athleticism = {
                k: v for k, v in (
                    (k, _safe_float(v)) for k, v in marks.items())
                if v is not None}
            if athleticism:
                detail["athleticism"] = athleticism
                detail["testing"] = _testing_rows(athleticism, pos)
    except Exception:
        log.debug("[rookie_api] archive testing failed for %s",
                  player_id, exc_info=True)
    # Season Lines + Metric Breakdown: the historical season-lines
    # backfill persisted per-player-season counting lines for the
    # 2016-2025 classes into rookie_prospect_source_data, keyed by
    # the pipeline player id. When his rows exist, both sections
    # are built by the live detail path's own builders, in the
    # live payload shape; when they do not (his file never had a
    # stored season), the sections stay absent rather than
    # rendering empty.
    try:
        src_id = _archive_source_player_id(year, match.get("player_name"))
        seasons = _source_data_seasons(src_id) if src_id else []
    except Exception:
        seasons = []
    if seasons:
        try:
            detail["season_lines"] = _season_lines(pos, seasons)
            detail["season_line_columns"] = _season_line_columns(pos)
            _prices, _priced_season = _production_prices(pos, seasons)
            for _line in detail["season_lines"]:
                _is_priced = (_priced_season is not None
                              and _line.get("season") == _priced_season)
                _line["priced"] = bool(_is_priced)
                _line["prod_price"] = (
                    round(_prices[_priced_season], 1)
                    if _is_priced else None)
            detail["production_basis"] = _production_basis(
                pos, seasons, _priced_season)
        except Exception:
            detail.pop("season_lines", None)
            detail.pop("season_line_columns", None)
            detail.pop("production_basis", None)
            log.debug("[rookie_api] archive season lines failed for %s",
                      player_id, exc_info=True)
        try:
            # WEPA opponent-adjusted efficiency, read exactly as the
            # live path reads it (best stored score for the player).
            wepa_score = None
            try:
                from dashboard_services.db import get_conn
                with get_conn() as conn:
                    wrow = conn.execute(
                        """SELECT adj_efficiency_score FROM rookie_prospect_wepa
                           WHERE player_id = %s AND adj_efficiency_score IS NOT NULL
                           ORDER BY adj_efficiency_score DESC LIMIT 1""",
                        (src_id,),
                    ).fetchone()
                    if wrow and wrow.get("adj_efficiency_score") is not None:
                        wepa_score = float(wrow["adj_efficiency_score"])
            except Exception:
                wepa_score = None
            detail["advanced"] = _build_advanced_metrics(
                pos, seasons, detail.get("athleticism") or {}, row,
                wepa_score=wepa_score)
            _fill_advanced_percentiles(detail, pos)
            detail["advanced_seasons"] = _advanced_season_rows(seasons)
            detail["advanced_marks"] = _advanced_marks(seasons)
        except Exception:
            detail.pop("advanced", None)
            detail.pop("advanced_seasons", None)
            detail.pop("advanced_marks", None)
            log.debug("[rookie_api] archive advanced failed for %s",
                      player_id, exc_info=True)
        # Game Log + PBP rows: the historical backfill persisted
        # per-game lines (and, where the play-by-play composition
        # reached, per-game targets) for archive players under the
        # same pipeline player id the season lines use, so the
        # live payload builder serves them unchanged.  Absent
        # inputs stay absent - the sections hide, as before.
        try:
            _pbp_block, _pbp_rows = _pbp_derived_payload(
                src_id, seasons, pos)
            if _pbp_block is not None:
                detail["pbp_derived"] = _pbp_block
            if _pbp_rows:
                detail["derived_metrics"] = (
                    list(detail.get("derived_metrics") or []) + _pbp_rows)
        except Exception:
            detail.pop("pbp_derived", None)
            log.debug("[rookie_api] archive pbp failed for %s",
                      player_id, exc_info=True)
    # Projected Role (R3, 2026-12-10 audit F3): the archive stores
    # no archetype at any layer, so the label is classified at serve
    # time from the season lines loaded above - the same pure
    # function the live fallback runs, with the profile assembled
    # the same way: the reference row's testing marks (his forty;
    # the marks never carry weight), superseded by the live stores
    # when a rookie_prospects row exists under the source id (the
    # graded classes live in both stores, and the live row carries
    # the weight/age the marks lack). No seasons, no label - the
    # band stays absent, as every other dataless section does.
    if seasons:
        try:
            from data_building.rookie_pipeline.prospect_archetypes import (
                classify_archetype,
            )
            _marks = detail.get("athleticism") or {}
            _arch_profile = {
                "weight_lbs": _marks.get("weight_lbs")
                or _marks.get("weight"),
                "forty_yard": _marks.get("forty_yard"),
                "age": _marks.get("age"),
            }
            _src_id = _archive_source_player_id(
                year, match.get("player_name"))
            if _src_id:
                try:
                    from dashboard_services.db import get_conn
                    with get_conn() as conn:
                        _prow = conn.execute(
                            "SELECT weight_lbs, age FROM rookie_prospects"
                            " WHERE player_id = %s",
                            (_src_id,)).fetchone()
                        _arow = conn.execute(
                            "SELECT forty_yard"
                            " FROM rookie_prospect_athleticism"
                            " WHERE player_id = %s",
                            (_src_id,)).fetchone()
                    if _prow:
                        _arch_profile["weight_lbs"] = _prow.get(
                            "weight_lbs")
                        _arch_profile["age"] = _prow.get("age")
                    if _arow and _arow.get("forty_yard") is not None:
                        _arch_profile["forty_yard"] = _arow.get(
                            "forty_yard")
                except Exception:
                    pass
            _arch = classify_archetype(pos, seasons,
                                       profile=_arch_profile)
            detail["archetype"] = _arch.get("archetype")
            detail["archetype_receipt"] = _arch.get("archetype_receipt")
            detail["archetype_confidence"] = _arch.get(
                "archetype_confidence")
            # R6 disclosure rides the archive path too.
            if detail["archetype"]:
                detail["archetype_fits"] = _archetype_fits_payload(_arch)
        except Exception:
            log.debug("[rookie_api] archive archetype failed for %s",
                      player_id, exc_info=True)
    # Scouting Notes: charted-film bullets join the stored notes
    # at serve time. The archive display id carries no table id,
    # so the film join resolves through the archive record's own
    # stored identity (the exact-match rule the Film Room's pilot
    # resolution uses), never a name search from the display id.
    try:
        from dashboard_services import film_room as _film_room
        _film_ref = _film_room.resolve_archive_player_ref(
            match.get("player_name"), match.get("draft_class_year"),
            match.get("position"))
        if _film_ref:
            _with_film_notes(detail, _film_ref)
    except Exception:
        log.debug("[rookie_api] archive film notes failed for %s",
                  player_id, exc_info=True)
    # Profile bridge: archive rows are drafted by construction and
    # their sleeper_id came through the gsis crosswalk, so the
    # stored id plus a pool hit is the whole gate.
    _attach_profile_bridge(detail, draft_confirmed=True)
    return detail


def _attach_archive_market(rows, year, mv_map):
    """Market facts for archive rows on the combined board: the
    same has-value gating and rookie-ADP overlay the live board
    path applies (see _market_facts / _attach_rookie_adp), so an
    archive player who is priced today shows his real value here
    instead of dashes.

    Has-value adaptation: the live test's draft_confirmed leg is
    satisfied by the archive table itself — prospect_class_archive
    holds one graded row per DRAFTED QB/RB/WR/TE (the premise the
    profile bridge already relies on for these rows), so the gate
    that remains is the substantive one: the row's sleeper_id (the
    migration-074 crosswalk id, or the players_index resolution the
    headshot path already trusts) present, with value > 0, in the
    live value map, independently per format. The stored
    rookie_value translation plays no part: archive rows do not
    carry one, and it is never presented as a value on any path.
    ADP comes from the row's OWN class-year snapshot; a class with
    no snapshot file keeps no ADP fields and renders dashes.
    """
    _attach_market_rows(rows, mv_map=mv_map, draft_confirmed=True)
    _attach_rookie_adp(rows, year)


def _combined_board_rows():
    """Every class on one board, ranked together by grade.

    Stored classes (the ones the pipeline graded into its rankings
    store) come through get_board_rows with their full board
    enrichment; classes that exist only in the archive contribute
    their archive rows. A stored class wins over its archive rows for
    the same year (fuller data), and the merge dedupes on
    (name, draft_class_year). Ranks are then reassigned across the
    combined set by grade, and per-class rank deltas are cleared:
    movement inside one class says nothing about the combined board.
    Archive rows carry the same gated market facts as live rows
    (see _attach_archive_market); the board's default order stays
    grade, exactly as before.
    """
    from data_building.rookie_pipeline.pipeline import (
        get_active_rookie_class)
    active = get_active_rookie_class()
    archive_by_year: dict = {}
    for r in _archive_store_rows(None):
        yr = r.get("draft_class_year")
        if yr is not None:
            try:
                archive_by_year.setdefault(int(yr), []).append(r)
            except (TypeError, ValueError):
                continue
    combined: list = []
    mv_map = None
    for yr in range(2016, int(active) + 1):
        stored = []
        try:
            stored = get_board_rows(yr)
        except Exception:
            stored = []
        if stored:
            combined.extend(stored)
        elif yr in archive_by_year:
            arch = _shape_archive_rows(archive_by_year[yr])
            if mv_map is None:
                mv_map = _cs_mv_map()
            _attach_archive_market(arch, yr, mv_map)
            combined.extend(arch)
    seen: set = set()
    out: list = []
    for d in combined:
        key = ((d.get("name") or "").strip().lower(),
               d.get("draft_class_year"))
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    out.sort(key=lambda x: -(_safe_float(x.get("prospect_score"))
                             or 0.0))
    pos_counts: dict = {}
    for i, d in enumerate(out, start=1):
        d["overall_rank"] = i
        pos = (d.get("position") or "").upper()
        pos_counts[pos] = pos_counts.get(pos, 0) + 1
        d["position_rank"] = pos_counts[pos]
        d["rank_delta"] = None
    return out


# ── Rankings LIST payload diet ──────────────────────────────────────────────
# The board renders, per row: identity (name/position/school/ranks),
# the band tag, the featured flag, and exactly three component
# percentiles (production / efficiency / breakout — the board columns
# and the three percentile sort keys). Everything else the stored row
# carries is modal material, and the modal always fetches the
# per-player detail endpoint (/api/prospects/player/<id>), which
# returns the FULL row plus the detail bundle — so the list drops:
#   key_reasons        scouting-notes prose (detail supplies it)
#   trajectory         no client consumer exists anywhere
#   archetype_receipt  detail supplies it (row + detail bundle)
#   tier_label         a stale stored label the UI never renders
#                      (the band chip prints tag.label)
# The market fields ride the list on purpose: has_value plus the
# gated value / sf_value (null unless the player passes the
# has-value test — see _market_facts) and avg_pick / sf_avg_pick
# are board row content now (the Value and ADP columns), and the
# client renders them only from these fields, never from
# display_value or the rookie_value translation.
# Percentiles slim to the three board keys; the full panel (+
# competition / athleticism) is computed by the detail endpoint.
# Rookie value size variants (_8/_12/_14) drop only where they equal
# the canonical value; a differing variant is real data and stays.
# Per-response constants (model_version, calculated_at,
# draft_class_year) hoist to the envelope when — and only when —
# every row in THIS response carries the same value (the combined
# ?year=all board keeps per-row draft_class_year, which varies).
_LIST_DROP_FIELDS = (
    "key_reasons", "trajectory", "archetype_receipt", "tier_label",
)
_LIST_PCT_KEYS = ("production", "efficiency", "breakout")
_LIST_HOIST_FIELDS = ("model_version", "calculated_at", "draft_class_year")
_LIST_VALUE_FAMILIES = (
    ("rookie_value", ("rookie_value_8", "rookie_value_12", "rookie_value_14")),
    ("rookie_sf_value",
     ("rookie_sf_value_8", "rookie_sf_value_12", "rookie_sf_value_14")),
)


def _slim_list_rows(rows, hoist_fields=_LIST_HOIST_FIELDS):
    """(slimmed row copies, hoisted envelope constants) for a
    /rankings LIST response. Input rows are never mutated: the live
    path's rows back the in-process rankings cache, and the combined
    board's rows are shared with the server-rendered shell."""
    slimmed = []
    for r in rows:
        d = dict(r)
        for f in _LIST_DROP_FIELDS:
            d.pop(f, None)
        pct = d.get("percentiles")
        if isinstance(pct, dict):
            sub = {k: pct[k] for k in _LIST_PCT_KEYS if k in pct}
            if sub:
                d["percentiles"] = sub
            else:
                d.pop("percentiles", None)
        for canon, variants in _LIST_VALUE_FAMILIES:
            if canon in d:
                for v in variants:
                    if v in d and d[v] == d[canon]:
                        d.pop(v, None)
        slimmed.append(d)
    hoisted: dict[str, Any] = {}
    if slimmed:
        for f in hoist_fields:
            vals = set()
            constant = True
            for d in slimmed:
                if f not in d:
                    constant = False
                    break
                try:
                    vals.add(d[f])
                except TypeError:
                    constant = False
                    break
                if len(vals) > 1:
                    constant = False
                    break
            if constant and len(vals) == 1:
                val = vals.pop()
                if val is not None:
                    hoisted[f] = val
                    for d in slimmed:
                        d.pop(f, None)
    return slimmed, hoisted


def _rankings_response(payload):
    """JSON response for /rankings with a content ETag + cache
    headers, following the /api/league-players pattern in app.py:
    the data changes on regrade cadence, not per request, so a
    30-minute public cache plus If-None-Match -> 304 makes repeat
    visits (and the archive board's re-downloads) near-free."""
    resp = jsonify(payload)
    body = resp.get_data()
    etag = '"rk-%s"' % hashlib.sha1(body).hexdigest()[:32]
    if request.headers.get("If-None-Match") == etag:
        nm = current_app.response_class(status=304)
        nm.headers["ETag"] = etag
        nm.headers["Cache-Control"] = "public, max-age=1800"
        return nm
    resp.headers["ETag"] = etag
    resp.headers["Cache-Control"] = "public, max-age=1800"
    return resp


def _archive_payload(year_key, result):
    """Rankings payload for an archive or combined board, in the
    shape the board client already consumes. Combined-board rows
    arrive with their gated market facts already attached (see
    _attach_archive_market); a single-year archive board attaches
    none of its own — nothing is fabricated for players the value
    model never priced."""
    # The combined board never hoists draft_class_year: its envelope
    # value is the string "all", and the board's per-row year meta is
    # read off the rows themselves.
    hoist_fields = tuple(
        f for f in _LIST_HOIST_FIELDS
        if not (year_key == "all" and f == "draft_class_year"))
    result, hoisted = _slim_list_rows(result, hoist_fields=hoist_fields)
    payload = {
        "draft_class_year": year_key,
        "total_players": len(result),
        "rankings": result,
        "paused": False,
        "archive": True,
    }
    payload.update(hoisted)
    try:
        payload["percentile_pool"] = percentile_pool_line()
    except Exception:
        payload["percentile_pool"] = None
    return payload


@rookie_bp.route("/rankings")
def rankings():
    try:
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class
        from data_building.rookie_pipeline.value_translation import format_draft_capital

        pos  = (request.args.get("pos") or "").upper() or None
        league_type = (request.args.get("league_type") or "1qb").lower()
        league_size = request.args.get("league_size", type=int) or 10

        # Combined board: every class ranked together by grade.
        if (request.args.get("year") or "").strip().lower() == "all":
            result = _combined_board_rows()
            if pos:
                result = [d for d in result
                          if (d.get("position") or "").upper() == pos]
            return _rankings_response(_archive_payload("all", result))

        year = request.args.get("year", type=int) or get_active_rookie_class()

        # Build mv_map: JSON model → DB player_values (source of truth).
        # player_values contains calibrated values for all players including
        # rookies that have been linked to a sleeper_id. Keyed by player_id
        # (= sleeper_id), so the lookup below by sleeper_id finds them directly.
        try:
            from utils.utils import load_model_value_table as _lmvt
            _json_list = list(_lmvt() or [])
        except Exception:
            _json_list = []
        try:
            from dashboard_services.player_value_history import load_current_values_from_db as _lcvdb
            _db_list = list(_lcvdb() or [])
        except Exception:
            _db_list = []
        mv_map: dict = {str(p["id"]): p for p in _json_list if p.get("id")}
        for p in _db_list:  # DB values overwrite JSON (DB is calibrated source of truth)
            if p.get("id"):
                mv_map[str(p["id"])] = p

        rows = _get_rankings(year)

        # Past class the pipeline never stored: serve its archive
        # board (migration 058) instead of an empty board.
        if not rows:
            arch = _archive_board_rows(year)
            if arch:
                if pos:
                    arch = [d for d in arch
                            if (d.get("position") or "").upper() == pos]
                return _rankings_response(_archive_payload(year, arch))

        # Optional server-side position filter (client can also filter)
        if pos:
            rows = [r for r in rows if (r.get("position") or "").upper() == pos]

        total_players = len(rows)

        # Build response list with value field chosen by league settings
        result = []
        for r in rows:
            d = _row_to_dict(r)
            # Display-only: projected-pick line in the notes, from stored
            # consensus metadata (3.7 grades carry no capital bullet).
            _with_capital_note(d)

            # Use same model values as player rankings page; fall back to rookie_value.
            # Write calibrated values back into value/sf_value so JS (rkGetValue +
            # the modal) can find them without knowing about display_value.
            mv = mv_map.get(str(d.get("sleeper_id") or "")) or {}
            if mv:
                val_1qb = mv.get(f"value_{league_size}") or mv.get("value")
                val_sf  = mv.get(f"sf_value_{league_size}") or mv.get("sf_value")
                if val_1qb:
                    d["value"] = val_1qb
                    if league_size != 10:
                        d[f"value_{league_size}"] = val_1qb
                if val_sf:
                    d["sf_value"] = val_sf
                    if league_size != 10:
                        d[f"sf_value_{league_size}"] = val_sf

            if league_type == "sf":
                d["display_value"] = (d.get("sf_value" if league_size == 10 else f"sf_value_{league_size}")
                                      or d.get("sf_value")
                                      or d.get("rookie_sf_value" if league_size == 10 else f"rookie_sf_value_{league_size}")
                                      or d.get("rookie_sf_value"))
            else:
                d["display_value"] = (d.get("value" if league_size == 10 else f"value_{league_size}")
                                      or d.get("value")
                                      or d.get("rookie_value" if league_size == 10 else f"rookie_value_{league_size}")
                                      or d.get("rookie_value"))

            # Market gating: the row carries value/sf_value only when
            # the player passes the has-value test (see _market_facts);
            # otherwise both are null. display_value above keeps its
            # legacy computation as an internal ordering key — the
            # grade translation it can fall back to is never a
            # displayed value. When the test passes, the calibrated
            # numbers the overlay selected stand; the test's own
            # base-field reads fill any format it left unset.
            has_value, base_val, base_sf = _market_facts(d, mv_map)
            d["has_value"] = has_value
            if has_value:
                if not d.get("value"):
                    d["value"] = base_val
                if not d.get("sf_value"):
                    d["sf_value"] = base_sf
            else:
                d["value"] = None
                d["sf_value"] = None

            # Draft capital label
            d["draft_capital_label"] = format_draft_capital(
                d.get("projected_round"),
                d.get("projected_pick"),
                d.get("projected_pick_low"),
                d.get("projected_pick_high"),
            )
            
            # Headshot as espnHeadshot for modal compatibility
            _stamp_headshot(d)

            result.append(d)

        # Rank movement vs the oldest board snapshot in the trailing window.
        # Positive delta = moved up. Absent history degrades to null.
        _attach_rank_deltas(result, year)

        # Percentile display model (board rework): band tag, component
        # percentiles within position, and the In-Season chip. The
        # internal prospect_score stays in the payload (it ranks the
        # board and feeds rookie values); it is simply never rendered.
        _attach_board_enrichment(result)

        # Featured board tier: flag the featured pool on the same
        # rows the client filters (display only; see _attach_featured).
        _attach_featured(result, year)

        # Overlay dynasty rookie ADP from the snapshot cache files
        # (see _attach_rookie_adp for the source and matching rules).
        _attach_rookie_adp(result, year)


        # Per-game production trajectory (last 3 seasons) for the dense table trend column.
        # One query for all players; per-game rates avoid comparing partial seasons raw.
        try:
            from dashboard_services.db import get_conn as _get_conn_traj
            _pids = [d.get("player_id") for d in result if d.get("player_id")]
            if _pids:
                with _get_conn_traj() as _tconn:
                    with _tconn.cursor() as _tcur:
                        _tcur.execute(
                            """SELECT player_id, season, games_played,
                                      receiving_yards, rush_yards, pass_yards
                               FROM rookie_prospect_source_data
                               WHERE player_id = ANY(%s)
                               ORDER BY player_id, season""",
                            (_pids,),
                        )
                        _trows = _tcur.fetchall() or []
                _pos_by_pid = {
                    d.get("player_id"): (d.get("position") or "").upper()
                    for d in result
                }
                _traj_map: dict = {}
                for _tr in _trows:
                    _pid = _tr.get("player_id")
                    _gp = _tr.get("games_played") or 0
                    _pos = _pos_by_pid.get(_pid, "")
                    if _pos == "QB":
                        _yds = _tr.get("pass_yards") or 0
                        _lbl = "pass yds/g"
                    elif _pos == "RB":
                        _yds = _tr.get("rush_yards") or 0
                        _lbl = "rush yds/g"
                    else:
                        _yds = _tr.get("receiving_yards") or 0
                        _lbl = "rec yds/g"
                    _pg = round(float(_yds) / _gp, 1) if _gp else 0.0
                    _traj_map.setdefault(_pid, []).append(
                        {"season": _tr.get("season"), "per_game": _pg, "label": _lbl,
                         "gp": _gp, "is_current": _tr.get("season") == 2026})
                for d in result:
                    _t = _traj_map.get(d.get("player_id")) or []
                    # Last 3 seasons only
                    _t = _t[-3:]
                    if _t:
                        d["trajectory"] = {
                            "values": [x["per_game"] for x in _t],
                            "seasons": [x["season"] for x in _t],
                            "label": _t[0]["label"],
                            "is_current_last": _t[-1]["is_current"],
                        }
        except Exception:
            logging.getLogger(__name__).debug("trajectory overlay skipped", exc_info=True)

        # Default board order (Kaedon ruling 2026-12-05): has-value
        # players first by value, everyone else by grade — see
        # _board_default_sort_key.
        result.sort(key=_board_default_sort_key)

        paused = (os.environ.get("ROOKIE_PIPELINE_PAUSED") or "0").strip().lower() in (
            "1", "true", "yes", "on",
        )
        payload = {
            "draft_class_year": year,
            "total_players": total_players,
            "rankings": result,
            "paused": paused,
        }
        # Pool line for the board header, generated from the reference
        # population actually used for the percentiles above.
        try:
            payload["percentile_pool"] = percentile_pool_line()
        except Exception:
            payload["percentile_pool"] = None
        as_of = None
        for row in result:
            lu = row.get("last_updated")
            if lu and (as_of is None or str(lu) > str(as_of)):
                as_of = lu
        if as_of:
            payload["last_updated"] = str(as_of)[:10]
        if paused:
            payload["reason"] = (
                "Rookie prospect rankings are paused until the next draft cycle."
            )
        # List diet: slim the rows and hoist per-response constants
        # to the envelope (see _slim_list_rows). The modal reads the
        # full row from the detail endpoint, never from this payload.
        payload["rankings"], hoisted = _slim_list_rows(result)
        payload.update(hoisted)
        return _rankings_response(payload)

    except Exception as exc:
        log.exception("[rookie_api] /rankings error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/player/<player_id>")
def player_detail(player_id: str):
    try:
        # Archive players (past-class boards) resolve from the
        # archive stores alone: every section that data supports,
        # nothing fabricated (see _archive_detail).
        if _parse_archive_player_id(player_id):
            detail = _archive_detail(player_id)
            if detail is None:
                return jsonify({"error": "Player not found"}), 404
            return jsonify(detail)
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class
        year = request.args.get("year", type=int) or get_active_rookie_class()
        rows = _get_rankings(year)
        row  = next((r for r in rows if r["player_id"] == player_id), None)
        if not row:
            return jsonify({"error": "Player not found"}), 404
        
        player_data = _row_to_dict(row)
        # Display-only: same capital note assembly as /rankings.
        _with_capital_note(player_data)
        # Display-only: charted-film bullets in the scouting
        # notes, assembled at serve time from the film tables
        # (the live player_id IS the film player_ref).
        _with_film_notes(player_data, player_id)

        # Headshot as espnHeadshot for modal compatibility
        _stamp_headshot(player_data)

        # Modal detail bundle: seasons, athleticism, computed extras. Additive
        # and null-safe; the page renders fine when pieces are missing.
        try:
            player_data.update(_get_prospect_detail(player_id, row))
        except Exception as exc:
            log.error("[rookie_api] /player detail failed for %s: %s", player_id, exc, exc_info=True)
            player_data["_detail_error"] = str(exc)

        # Market facts for the modal's Market panel: the same
        # has-value gating and the same ADP snapshot source as the
        # board, resolved against the stored draft_confirmed flag.
        _dc = _live_draft_confirmed(player_id)
        _attach_market_rows([player_data], draft_confirmed=_dc)
        _attach_rookie_adp([player_data], year)

        # Profile bridge: the stored sleeper_id may be a name-only
        # auto-link to an NFL namesake, so a live prospect lights
        # the bridge only once his own draft is confirmed.
        _attach_profile_bridge(
            player_data,
            draft_confirmed=_dc)

        # Class Standing completeness: the archive detail carries
        # class_size / position_class_size / actual_pick and the
        # modal renders those lines only when the fields exist.
        # The live path never set them, so the Position line, the
        # "of N" counts and the Draft pick line silently never
        # rendered for live players - including the 80 drafted
        # 2026 players whose actual_pick is stored (2026-12-16
        # sweep). Same values the archive path serves, from the
        # class rows already in hand.
        player_data["class_size"] = len(rows)
        _pos = (row.get("position") or "").upper()
        player_data["position_class_size"] = sum(
            1 for r in rows
            if (r.get("position") or "").upper() == _pos)
        _ap = _live_actual_pick(player_id)
        if _ap is not None:
            player_data["actual_pick"] = _ap

        return jsonify(player_data)
    except Exception as exc:
        log.exception("[rookie_api] /player error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/prospects", methods=["POST"])
@admin_required
def add_prospects():
    """
    Add or update one or more prospects with their full data.

    Accepts a single prospect object or {"prospects": [...]}.

    Required fields per prospect:  name, position, draft_class_year
    Optional fields:               player_id, school, age, height_inches,
                                   weight_lbs, early_declare, transfer_history,
                                   headshot_url, seasons, athleticism

    seasons[] fields:
        season, games_played,
        pass_yards, pass_tds, pass_attempts, completions, interceptions,
        rush_attempts, rush_yards, rush_tds,
        receptions, targets, receiving_yards, receiving_tds,
        yds_per_carry, yds_per_reception, yds_per_attempt,
        completion_pct, td_int_ratio, dominator_rating,
        market_share_yards, market_share_tds,
        team, conference, team_pass_rate

    athleticism fields:
        forty_yard, vertical_inches, broad_jump_in, three_cone,
        short_shuttle, bench_reps, speed_score, ras_score

    Returns: {"added": N, "prospects": [scored_row, ...]}
    Each scored row includes all component scores, values, tier, and rank.
    """
    try:
        body = request.json or {}

        # Accept single prospect dict or {"prospects": [...]}
        if "prospects" in body:
            incoming = body["prospects"]
        elif "name" in body:
            incoming = [body]
        else:
            return jsonify({"error": 'Expected a prospect object or {"prospects": [...]}'}), 400

        if not incoming:
            return jsonify({"error": "No prospects provided"}), 400

        from data_building.rookie_pipeline.ingestion import normalize_prospect
        from data_building.rookie_pipeline.prospect_model import (
            active_season_year_for_run,
            score_prospect,
        )
        from data_building.rookie_pipeline.mock_draft_consensus import build_mock_draft_consensus
        from data_building.rookie_pipeline.value_translation import translate_score_to_value, format_draft_capital
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class

        def _make_player_id(name: str, draft_year: int) -> str:
            slug = re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")
            return f"ROOKIE_{draft_year}_{slug}"

        scored_rows = []

        for raw in incoming:
            if not raw.get("name"):
                return jsonify({"error": "Each prospect must have a 'name'"}), 400
            if not raw.get("position"):
                return jsonify({"error": f"Prospect '{raw['name']}' is missing 'position'"}), 400

            draft_year = int(raw.get("draft_class_year") or get_active_rookie_class())
            raw["draft_class_year"] = draft_year

            if not raw.get("player_id"):
                raw["player_id"] = _make_player_id(raw["name"], draft_year)

            prospect = normalize_prospect(raw)

            # Fetch any existing mock draft consensus for this player
            consensus_map = build_mock_draft_consensus(draft_year)
            dc = consensus_map.get(prospect["player_id"])

            # Score and translate to dynasty values. v3.4: live regrades
            # use the same run-calendar active season year as the pipeline.
            # v4 go-live: the same model selection switch as the pipeline
            # decides the scorer; under v4 an unusable recorded reference
            # is a 503 with the reason, never a silent incumbent grade.
            from data_building.rookie_pipeline.pipeline import (
                _adapt_v4_scores, _v4_reference_or_raise,
                selected_prospect_model,
            )
            if selected_prospect_model() == "v4":
                from data_building.rookie_pipeline.prospect_model_v4 import (
                    V4ReferenceError, score_prospect_v4,
                )
                try:
                    reference = _v4_reference_or_raise()
                except V4ReferenceError as ref_exc:
                    return jsonify({"error": str(ref_exc)}), 503
                scores = score_prospect_v4(
                    prospect, dc, reference=reference,
                    active_season_year=active_season_year_for_run(),
                )
                scores = _adapt_v4_scores(
                    [prospect], [scores],
                    {prospect["player_id"]: dc} if dc else {},
                    draft_year=draft_year)[0]
            else:
                from datetime import date as _run_date
                scores = score_prospect(
                    prospect, dc,
                    _active_season_year=active_season_year_for_run(),
                    # v3.9: pin the run date so the in-season shrink
                    # prices season progress, same as the pipeline.
                    _today=_run_date.today(),
                )
            values = translate_score_to_value(scores, prospect, dc)

            # Build a flat row matching the shape returned by _merge_inmemory_result
            ath = prospect.get("athleticism") or {}
            row: dict[str, Any] = {
                "player_id":                     prospect["player_id"],
                "draft_class_year":              draft_year,
                "name":                          prospect.get("name"),
                "position":                      prospect.get("position"),
                "school":                        prospect.get("school"),
                "age":                           prospect.get("age"),
                "height_inches":                 prospect.get("height_inches"),
                "weight_lbs":                    prospect.get("weight_lbs"),
                "early_declare":                 prospect.get("early_declare"),
                "transfer_history":              prospect.get("transfer_history"),
                "overall_rank":                  None,   # filled after re-sort below
                "position_rank":                 None,
                "prospect_score":                scores.get("prospect_score"),
                "rookie_value":                  values.get("rookie_value"),
                "rookie_sf_value":               values.get("rookie_sf_value"),
                "rookie_value_8":                values.get("rookie_value_8"),
                "rookie_value_12":               values.get("rookie_value_12"),
                "rookie_value_14":               values.get("rookie_value_14"),
                "rookie_sf_value_8":             values.get("rookie_sf_value_8"),
                "rookie_sf_value_12":            values.get("rookie_sf_value_12"),
                "rookie_sf_value_14":            values.get("rookie_sf_value_14"),
                "tier":                          values.get("tier"),
                "tier_label":                    values.get("tier_label"),
                "key_reasons":                   scores.get("key_reasons"),
                "production_score":              scores.get("production_score"),
                "efficiency_score":              scores.get("efficiency_score"),
                "age_score":                     scores.get("age_score"),
                "breakout_profile_score":        scores.get("breakout_profile_score"),
                "athleticism_score":             scores.get("athleticism_score"),
                "competition_score":             scores.get("competition_score"),
                "environment_adjustment":        scores.get("environment_adjustment"),
                "durability_score":              scores.get("durability_score"),
                "projected_draft_capital_score": scores.get("projected_draft_capital_score"),
                "fantasy_translation_score":     scores.get("fantasy_translation_score"),
                "confidence_score":              scores.get("confidence_score"),
                "in_season":                     bool(scores.get("in_season")),
                "calculated_at":                 None,
                "projected_round":               dc.get("projected_round") if dc else None,
                "projected_pick":                dc.get("projected_pick") if dc else None,
                "projected_pick_low":            dc.get("projected_pick_low") if dc else None,
                "projected_pick_high":           dc.get("projected_pick_high") if dc else None,
                "num_mocks_used":                dc.get("num_mocks_used") if dc else None,
                "consensus_confidence":          dc.get("consensus_confidence") if dc else None,
                "forty_yard":                    ath.get("forty_yard"),
                "ras_score":                     ath.get("ras_score"),
            }
            row["draft_capital_label"] = format_draft_capital(
                row["projected_round"], row["projected_pick"],
                row["projected_pick_low"], row["projected_pick_high"],
            )

            # Merge into the in-memory rankings cache for this year,
            # replacing any existing entry with the same player_id.
            current = _get_rankings(draft_year)
            current = [r for r in current if r.get("player_id") != prospect["player_id"]]
            current.append(row)

            # Re-sort by prospect_score and re-assign overall + position ranks
            current.sort(key=lambda x: x.get("prospect_score") or 0.0, reverse=True)
            pos_counters: dict[str, int] = {}
            for i, r in enumerate(current):
                r["overall_rank"] = i + 1
                pos = (r.get("position") or "UNK").upper()
                pos_counters[pos] = pos_counters.get(pos, 0) + 1
                r["position_rank"] = pos_counters[pos]

            _cache[draft_year] = current

            # Retrieve the newly ranked row for the response
            updated = next((r for r in current if r["player_id"] == prospect["player_id"]), row)
            scored_rows.append(_with_capital_note(_row_to_dict(updated)))

            # Persist to DB (best-effort - non-fatal if DB is unavailable)
            try:
                from data_building.rookie_pipeline.pipeline import upsert_prospects, upsert_rankings
                from dashboard_services.db import get_conn
                with get_conn() as conn:
                    upsert_prospects([prospect], conn)
                    upsert_rankings([scores], [values], conn)
                    conn.commit()
                log.info("[rookie_api] Persisted prospect %s to DB", prospect["player_id"])
            except Exception as db_exc:
                log.warning("[rookie_api] DB upsert skipped (DB unavailable): %s", db_exc)

        return jsonify({"added": len(scored_rows), "prospects": scored_rows})

    except Exception as exc:
        log.exception("[rookie_api] POST /prospects error")
        return jsonify({"error": str(exc)}), 500


COMP_LEG_PAIRS = (
    ("production_score", "production_score"),
    ("efficiency_score", "efficiency_score"),
    ("breakout_profile_score", "breakout_profile_score"),
    ("competition_score", "competition_score"),
    ("athleticism_score", "athleticism_score"),
    ("age_score", "age_score"),
    ("projected_draft_capital_score", "draft_capital_score"),
)

# Display label per leg pair, keyed by the prospect-side field (the
# modal's expanded comp panel uses the same labels).
COMP_LEG_LABELS = {
    "production_score": "Production",
    "efficiency_score": "Efficiency",
    "breakout_profile_score": "Breakout",
    "competition_score": "Competition",
    "athleticism_score": "Athleticism",
    "age_score": "Age",
    "projected_draft_capital_score": "Draft capital",
}

# A comp below this similarity is not a comp; the list runs short
# rather than filling with weak matches.
COMP_MIN_SIMILARITY = 60

# The model's neutral placeholder per leg: the value the leg takes
# when there is no evidence to price (prospect_model prices an
# empty file's production / efficiency / breakout at exactly 52.0
# and a missing birthdate's age at exactly 50.0). Two files
# "agreeing" at the neutral have not shown similarity, they have
# shown the same absence, so a pair sitting at the neutral on
# either side is not evidence and never counts toward a match.
# Competition and athleticism price absence as NULL and are
# skipped by the missing-value rule instead.
COMP_NEUTRAL_LEG_VALUES = {
    "production_score": 52.0,
    "efficiency_score": 52.0,
    "breakout_profile_score": 52.0,
    "age_score": 50.0,
}

# A pair must share at least this many REAL leg pairs (both sides
# carry the leg, neither side at its neutral placeholder) before
# it can be returned as a comp. The pool's real-leg counts are
# bimodal (measured on the stored pool, 2026-12-05):
# evidence-backed files carry 5-7 real legs, placeholder files 3
# or fewer, and almost no file carries exactly 4, so 4 separates
# the two populations while excluding almost no real file.
COMP_MIN_SHARED_REAL_LEGS = 4


def _comp_capital_value(row: dict, *, candidate: bool):
    """Like-for-like draft capital for one side of a comp pair, on
    the current position pick curve (market_blend.capital_score —
    the same curve the grade's capital layers price with).

    The stored columns are NOT comparable across a pair: a live
    prospect's projected_draft_capital_score is stamped by the
    market layer from his implied pick, while a candidate's stored
    draft_capital_score in historical_prospect_grades predates the
    current curve (measured 2026-12-05: only 172 of 823 stored
    values equal curve(actual pick); the rest sit on a legacy scale
    that prices pick 236 at 0.85 where the curve floors at 2.0).
    So both sides are recomputed from picks here:
      - a row carrying an actual pick prices from it;
      - a prospect with no actual pick falls back to his stored
        projected value, which the market layer already stamped
        from his implied pick on this same curve;
      - a row whose draft is complete but who has no actual pick
        went undrafted and prices at the below-board pick 262,
        exactly as the market layer prices a live player with no
        board read. That is every candidate (a historical class's
        draft is complete by definition) and every prospect row
        that carries the actual_pick key at all (archive rows do;
        live pre-draft rankings rows do not);
      - no pick basis at all -> None, and the pair is skipped.
    """
    try:
        from data_building.rookie_pipeline.market_blend import capital_score
    except Exception:
        return None
    pos = (row.get("position") or "").upper()
    pick = row.get("actual_pick")
    if pick is not None:
        try:
            return float(capital_score(float(pick), pos))
        except (TypeError, ValueError):
            return None
    if not candidate:
        stored = row.get("projected_draft_capital_score")
        if stored is not None and stored != "":
            try:
                return float(stored)
            except (TypeError, ValueError):
                return None
    if candidate or "actual_pick" in row:
        try:
            return float(capital_score(262.0, pos))
        except (TypeError, ValueError):
            return None
    return None


def _comp_real_pairs(prospect: dict, cand: dict) -> list:
    """The leg pairs that count as evidence for a comp match:
    [(label, prospect_value, candidate_value)] over the legs both
    players carry for real — neither side missing, neither side at
    the leg's neutral placeholder. The capital pair is priced from
    picks on the one curve (see _comp_capital_value)."""
    pairs = []
    for pkey, ckey in COMP_LEG_PAIRS:
        if pkey == "projected_draft_capital_score":
            pv = _comp_capital_value(prospect, candidate=False)
            cv = _comp_capital_value(cand, candidate=True)
        else:
            pv, cv = prospect.get(pkey), cand.get(ckey)
        if pv is None or cv is None or pv == "" or cv == "":
            continue
        try:
            pv, cv = float(pv), float(cv)
        except (TypeError, ValueError):
            continue
        neutral = COMP_NEUTRAL_LEG_VALUES.get(pkey)
        if neutral is not None and (pv == neutral or cv == neutral):
            continue
        pairs.append((COMP_LEG_LABELS[pkey], pv, cv))
    return pairs


def _comp_similarity(prospect: dict, cand: dict):
    """Similarity (50-99) between a prospect and a historical
    candidate, or (None, grade_gap) when the pair shares too
    little real evidence to be a comp at all.

    Blends grade proximity with profile fit over the REAL leg
    pairs both players carry (see _comp_real_pairs). Grade alone
    made opposite profiles with the same total look identical; the
    profile term separates them. Legs priced at the model's
    neutral placeholder are absence, not agreement, so two
    near-empty files can no longer match each other at 90: a pair
    needs at least COMP_MIN_SHARED_REAL_LEGS real pairs, and below
    that the player honestly gets fewer or no comps. The result
    is also capped by an evidence ceiling — 50 + 7 per shared
    real leg (4 legs -> 78, 5 -> 85, 6 -> 92, 7 -> 99) — so a
    thin-but-eligible pair cannot present as an elite match.
    Returns (similarity, grade_gap).
    """
    try:
        score = float(prospect.get("prospect_score") or 0)
        cscore = float(cand.get("prospect_score") or 0)
    except (TypeError, ValueError):
        return None, None
    grade_gap = abs(score - cscore)
    pairs = _comp_real_pairs(prospect, cand)
    if len(pairs) < COMP_MIN_SHARED_REAL_LEGS:
        return None, grade_gap
    mad = sum(abs(pv - cv) for _label, pv, cv in pairs) / len(pairs)
    dist = 0.45 * (grade_gap / 10.0) + 0.55 * min(mad / 30.0, 1.0)
    sim = max(50, min(99, round(100 * (1 - dist))))
    return min(sim, 50 + 7 * len(pairs)), grade_gap


def _comp_components(row: dict) -> dict:
    """The comp's component legs, keyed for the profile comparison.
    Capital is the serve-time curve value (see
    _comp_capital_value), not the stored legacy-scale column, so
    the bars compare like with like against the prospect's
    curve-stamped value."""
    keys = {
        "production": "production_score",
        "efficiency": "efficiency_score",
        "breakout": "breakout_profile_score",
        "competition": "competition_score",
        "athleticism": "athleticism_score",
        "age": "age_score",
        "capital": "draft_capital_score",
    }
    out = {}
    for label, key in keys.items():
        if label == "capital":
            v = _comp_capital_value(row, candidate=True)
            if v is not None:
                out[label] = round(v)
            continue
        v = row.get(key)
        if v is None or v == "":
            continue
        try:
            out[label] = round(float(v))
        except (TypeError, ValueError):
            continue
    return out


# Normalized name -> [(sleeper_id, pos), ...] from players_index.json,
# built lazily once per process for the comp-headshot resolver. The
# historical table's sleeper_id / headshot_url columns are NULL on
# every row, so without this the comparables rail renders initials
# for every comp.
_COMP_INDEX_CACHE: dict | None = None


def _players_index_by_name() -> dict:
    """The players_index name map for comp resolution. Missing or
    unreadable index -> empty map (no matches, initials stay)."""
    global _COMP_INDEX_CACHE
    if _COMP_INDEX_CACHE is not None:
        return _COMP_INDEX_CACHE
    by_name: dict[str, list] = {}
    try:
        import json as _json
        from utils.paths import CACHE_DIR as _CD
        _pi_path = _CD / "players_index.json"
        if _pi_path.exists():
            _pi = _json.loads(_pi_path.read_text())
            for _sid, _pdata in _pi.items():
                _pn = (_pdata or {}).get("name", "")
                if _pn:
                    by_name.setdefault(
                        _normalize_player_name(_pn), []).append(
                        (str(_sid), (_pdata or {}).get("pos", "")))
    except Exception as exc:
        log.debug("[rookie_api] players_index load for comps failed: %s", exc)
        by_name = {}
    _COMP_INDEX_CACHE = by_name
    return by_name


def _comp_index_sleeper_id(row: dict):
    """Resolve a historical comp's Sleeper ID from players_index by
    normalized name, guarded by position: exactly one candidate at
    the comp's position must remain, else None - a wrong face is
    worse than initials."""
    name = row.get("name") or ""
    pos = (row.get("position") or "").upper()
    if not name or not pos:
        return None
    cands = [sid for sid, ipos in _players_index_by_name().get(
        _normalize_player_name(name), [])
        if (ipos or "").upper() == pos]
    cands = list(dict.fromkeys(cands))
    if len(cands) == 1:
        return cands[0]
    return None


def _sleeper_thumb(sleeper_id) -> str:
    """The Sleeper CDN NFL headshot for a sleeper_id ('' when none)."""
    return (f"https://sleepercdn.com/content/nfl/players/thumb/{sleeper_id}.jpg"
            if sleeper_id else "")


def _stamp_headshot(d: dict) -> dict:
    """espnHeadshot for a live prospect row: the stored headshot_url
    first, then the Sleeper NFL thumb when he has a sleeper_id but no
    stored photo (a drafted player the ESPN college fill missed).
    Every prospect surface should carry a photo when one exists."""
    if d.get("headshot_url"):
        d["espnHeadshot"] = d["headshot_url"]
    elif d.get("sleeper_id"):
        d["espnHeadshot"] = _sleeper_thumb(d["sleeper_id"])
    return d


def _comp_headshot(row: dict) -> str:
    """Stored headshot first, then the Sleeper CDN thumb by sleeper_id,
    resolving the id from players_index by name when the row has none."""
    url = row.get("headshot_url")
    if url:
        return url
    sid = row.get("sleeper_id") or _comp_index_sleeper_id(row)
    if sid:
        return f"https://sleepercdn.com/content/nfl/players/thumb/{sid}.jpg"
    return ""


def _comp_person_key(row: dict):
    """Identity of a historical person for comp dedupe: normalized
    name + draft class. The pool has carried the same player as two
    rows under id/school variants (Ja'Marr Chase as a 'LSU' row and a
    'Louisiana State' row), and with identical legs both passed the
    similarity floor, so the modal rendered him twice."""
    return (_normalize_player_name(row.get("name") or ""),
            row.get("draft_class_year"))


def _dedupe_comp_candidates(scored) -> list:
    """One row per person: keep the highest-similarity entry (ties:
    smallest grade gap, then player_id, so the choice is stable)."""
    best: dict = {}
    for sim, gap, r in scored:
        key = _comp_person_key(r)
        cur = best.get(key)
        cand_order = (-sim, gap, str(r.get("player_id") or ""))
        if cur is None or cand_order < (
                -cur[0], cur[1], str(cur[2].get("player_id") or "")):
            best[key] = (sim, gap, r)
    return list(best.values())


def _rank_comparables(prospect: dict, db_rows) -> list:
    """Score, rank and shape the comparable rows for the payload."""
    scored = []
    for r in db_rows:
        sim, gap = _comp_similarity(prospect, r)
        if sim is None:
            continue
        scored.append((sim, gap, r))
    scored = [s for s in scored if s[0] >= COMP_MIN_SIMILARITY]
    scored = _dedupe_comp_candidates(scored)
    scored.sort(key=lambda x: (-x[0], x[1], -(x[2].get("draft_class_year") or 0)))
    result = []
    for sim, _gap, r in scored[:5]:
        # The collapsed row's similarity evidence: the real leg
        # pairs the two profiles sit closest on, both values, so
        # the reader sees WHY this is a comp without expanding it.
        # Real pairs only — a placeholder pair is never evidence.
        closest = [
            {"label": label, "prospect": round(pv), "comp": round(cv)}
            for label, pv, cv in sorted(
                _comp_real_pairs(prospect, r),
                key=lambda p: abs(p[1] - p[2]))[:3]
        ]
        try:
            arch_id = archive_player_id(
                r["draft_class_year"], r["position"], r["name"])
        except (TypeError, ValueError):
            arch_id = None
        result.append({
            "player_id":        r["player_id"],
            "name":             r["name"],
            "position":         r["position"],
            "draft_class_year": r["draft_class_year"],
            "school":           r["school"],
            "prospect_score":   float(r["prospect_score"] or 0),
            "tag":              prospect_tag(r["prospect_score"]),
            "tier":             r["tier"],
            "tier_label":       r["tier_label"],
            "overall_rank":     r["overall_rank"],
            "position_rank":    r["position_rank"],
            "actual_pick":      r["actual_pick"],
            "actual_round":     r["actual_round"],
            "actual_nfl_team":  r["actual_nfl_team"],
            "headshot_url":     r["headshot_url"],
            "headshot":         _comp_headshot(r),
            "similarity":       sim,
            "components":       _comp_components(r),
            "closest":          closest,
            # The id the player endpoint resolves this comp's
            # archive detail under, so the row's Compare button
            # can load him into the modal's Prospect Compare.
            "archive_id":       arch_id,
        })

    # Persist Sleeper IDs resolved via the players_index name match
    # back to the historical table (best-effort, mirroring
    # _auto_link_unlinked) so the table's NULL sleeper_id coverage
    # grows instead of re-resolving the same names on every request.
    links: dict[str, str] = {}
    for (_sim, _gap, r), out in zip(scored[:5], result):
        if r.get("sleeper_id") or r.get("headshot_url") or not out["headshot"]:
            continue
        sid = _comp_index_sleeper_id(r)
        if sid:
            links[r["player_id"]] = sid
    if links:
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                for pid, sid in links.items():
                    conn.execute(
                        "UPDATE historical_prospect_grades SET sleeper_id = %s "
                        "WHERE player_id = %s AND sleeper_id IS NULL",
                        (sid, pid),
                    )
                conn.commit()
            log.info("[rookie_api] Persisted %d comp sleeper links", len(links))
        except Exception as db_exc:
            log.debug("[rookie_api] Comp sleeper persist skipped: %s", db_exc)

    return result


@rookie_bp.route("/comparables/<player_id>")
def comparables(player_id: str):
    """Return historical prospects at the same position with a similar prospect score."""
    try:
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class
        from dashboard_services.db import get_conn

        if _parse_archive_player_id(player_id):
            # Archive prospect: his stored archive row is the
            # prospect (grade + leg scores), and his own class year
            # bounds the comp pool (classes before his), exactly as
            # the live branch bounds it by the board year.
            prospect = _archive_detail(player_id)
            if not prospect:
                return jsonify({"comparables": []})
            year = prospect.get("draft_class_year")
        else:
            year = request.args.get("year", type=int) or get_active_rookie_class()
            rows = _get_rankings(year)
            prospect = next((r for r in rows if r["player_id"] == player_id), None)

            if not prospect:
                return jsonify({"comparables": []})

        position = (prospect.get("position") or "").upper()
        score = float(prospect.get("prospect_score") or 0)
        band = 10.0  # wide net; _rank_comparables scores profile fit

        try:
            with get_conn() as conn:
                db_rows = conn.execute(
                    """
                    SELECT player_id, name, position, draft_class_year, school,
                           prospect_score, tier, tier_label, overall_rank, position_rank,
                           production_score, efficiency_score, breakout_profile_score,
                           competition_score, athleticism_score, age_score,
                           draft_capital_score,
                           actual_pick, actual_round, actual_nfl_team,
                           headshot_url, sleeper_id
                    FROM historical_prospect_grades
                    WHERE position = %s
                      AND prospect_score BETWEEN %s AND %s
                      AND draft_class_year < %s
                    ORDER BY ABS(prospect_score - %s) ASC, draft_class_year DESC
                    LIMIT 80
                    """,
                    (position, score - band, score + band, year, score),
                ).fetchall()

            result = _rank_comparables(prospect, db_rows)
        except Exception as db_exc:
            log.warning("[rookie_api] comparables DB error: %s", db_exc)
            result = []

        return jsonify({"comparables": result})

    except Exception as exc:
        log.exception("[rookie_api] /comparables error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/by-sleeper/<sleeper_id>")
def by_sleeper(sleeper_id: str):
    """Return prospect data for a player identified by their Sleeper player ID."""
    try:
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class
        from data_building.rookie_pipeline.value_translation import format_draft_capital
        from dashboard_services.db import get_conn

        # Check active class rankings first (in-memory)
        year = get_active_rookie_class()
        for y in [year, year - 1]:
            rows = _get_rankings(y)
            row = next((r for r in rows if str(r.get("sleeper_id") or "") == str(sleeper_id)), None)
            if row:
                d = _row_to_dict(row)
                _with_capital_note(d)
                d["draft_capital_label"] = format_draft_capital(
                    d.get("projected_round"), d.get("projected_pick"),
                    d.get("projected_pick_low"), d.get("projected_pick_high"),
                )
                _stamp_headshot(d)
                return jsonify(d)

        # Fallback: query DB directly
        try:
            with get_conn() as conn:
                row = conn.execute(
                    """
                    SELECT rp.*, rr.prospect_score, rr.tier, rr.tier_label,
                           rr.overall_rank, rr.position_rank,
                           rr.production_score, rr.efficiency_score, rr.age_score,
                           rr.breakout_profile_score, rr.athleticism_score,
                           rr.competition_score, rr.projected_draft_capital_score,
                           rr.confidence_score, rr.key_reasons,
                           rr.rookie_value, rr.rookie_sf_value,
                           rr.rookie_value_8, rr.rookie_value_12, rr.rookie_value_14,
                           rr.rookie_sf_value_8, rr.rookie_sf_value_12, rr.rookie_sf_value_14,
                           rmc.projected_round, rmc.projected_pick,
                           rmc.projected_pick_low, rmc.projected_pick_high,
                           rmc.num_mocks_used,
                           rpa.forty_yard, rpa.ras_score
                    FROM rookie_prospects rp
                    JOIN rookie_rankings rr ON rp.player_id = rr.player_id
                    LEFT JOIN rookie_mock_draft_consensus rmc ON rp.player_id = rmc.player_id
                    LEFT JOIN rookie_prospect_athleticism rpa ON rp.player_id = rpa.player_id
                    WHERE rp.sleeper_id = %s
                    ORDER BY rr.draft_class_year DESC
                    LIMIT 1
                    """,
                    (str(sleeper_id),),
                ).fetchone()

                if row:
                    d = dict(row)
                    _with_capital_note(d)
                    d["draft_capital_label"] = format_draft_capital(
                        d.get("projected_round"), d.get("projected_pick"),
                        d.get("projected_pick_low"), d.get("projected_pick_high"),
                    )
                    _stamp_headshot(d)
                    return jsonify(_row_to_dict(d))
        except Exception as db_exc:
            log.warning("[rookie_api] by-sleeper DB error: %s", db_exc)

        return jsonify({"error": "Prospect not found for sleeper_id"}), 404

    except Exception as exc:
        log.exception("[rookie_api] /by-sleeper error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/link-sleeper", methods=["POST"])
@admin_required
def link_sleeper():
    """Link a prospect's rookie player_id to their Sleeper player ID and optionally promote to player_values."""
    try:
        body = request.json or {}
        player_id = str(body.get("player_id") or "").strip()
        sleeper_id = str(body.get("sleeper_id") or "").strip()

        if not player_id or not sleeper_id:
            return jsonify({"error": "player_id and sleeper_id are required"}), 400

        from dashboard_services.db import get_conn
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class

        # Update DB
        try:
            with get_conn() as conn:
                conn.execute(
                    "UPDATE rookie_prospects SET sleeper_id = %s, updated_at = NOW() WHERE player_id = %s",
                    (sleeper_id, player_id),
                )
                conn.commit()
        except Exception as db_exc:
            log.warning("[rookie_api] link-sleeper DB error: %s", db_exc)
            return jsonify({"error": "Database update failed"}), 500

        # Update in-memory cache
        year = get_active_rookie_class()
        for y in [year, year - 1]:
            rows = _get_rankings(y)
            for r in rows:
                if r.get("player_id") == player_id:
                    r["sleeper_id"] = sleeper_id
                    break

        # Optionally promote: insert into player_values so the player appears in the main system
        promote = body.get("promote", True)
        promoted = False
        if promote:
            try:
                rows = _get_rankings(year)
                row = next((r for r in rows if r["player_id"] == player_id), None)
                if not row:
                    for y in [year - 1]:
                        row = next((r for r in _get_rankings(y) if r["player_id"] == player_id), None)
                        if row:
                            break

                if row:
                    val_1qb = float(row.get("rookie_value") or 0)
                    val_sf = float(row.get("rookie_sf_value") or 0)
                    pos = row.get("position", "")
                    name = row.get("name", "")
                    pos_rank = row.get("position_rank")
                    pos_rank_label = f"{pos}{pos_rank}" if pos and pos_rank else ""

                    with get_conn() as conn:
                        conn.execute(
                            """
                            INSERT INTO player_values
                                (player_id, value_1qb, value_sf, calibrated_value_1qb, calibrated_value_sf,
                                 position, pos_rank, pos_rank_label, last_updated)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, CURRENT_DATE)
                            ON CONFLICT (player_id) DO UPDATE SET
                                value_1qb = EXCLUDED.value_1qb,
                                value_sf = EXCLUDED.value_sf,
                                calibrated_value_1qb = EXCLUDED.calibrated_value_1qb,
                                calibrated_value_sf = EXCLUDED.calibrated_value_sf,
                                position = EXCLUDED.position,
                                pos_rank = EXCLUDED.pos_rank,
                                pos_rank_label = EXCLUDED.pos_rank_label,
                                last_updated = EXCLUDED.last_updated
                            """,
                            (sleeper_id, val_1qb, val_sf, val_1qb, val_sf,
                             pos, pos_rank, pos_rank_label),
                        )
                        # Seed a value history row so the chart has at least one point
                        conn.execute(
                            """
                            INSERT INTO player_value_history
                                (as_of_date, player_id, name, position, value, source)
                            VALUES (CURRENT_DATE, %s, %s, %s, %s, 'model')
                            ON CONFLICT (as_of_date, player_id, source) DO UPDATE SET
                                value = EXCLUDED.value
                            """,
                            (sleeper_id, name, pos, val_1qb),
                        )
                        conn.commit()
                    promoted = True
            except Exception as prom_exc:
                log.warning("[rookie_api] link-sleeper promote error: %s", prom_exc)

        return jsonify({"ok": True, "player_id": player_id, "sleeper_id": sleeper_id, "promoted": promoted})

    except Exception as exc:
        log.exception("[rookie_api] /link-sleeper error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/auto-link/<player_id>")
def auto_link(player_id: str):
    """Auto-match a prospect to their Sleeper ID via players_index.json name lookup, then promote."""
    try:
        from utils.utils import load_players_index
        from data_building.rookie_pipeline.pipeline import get_active_rookie_class
        from dashboard_services.db import get_conn

        year = get_active_rookie_class()
        row = None
        for y in [year, year - 1]:
            row = next((r for r in _get_rankings(y) if r.get("player_id") == player_id), None)
            if row:
                break

        if not row:
            return jsonify({"ok": False, "error": "Prospect not found"}), 404

        if row.get("sleeper_id"):
            return jsonify({"ok": True, "sleeper_id": row["sleeper_id"], "already_linked": True})

        prospect_name = row.get("name", "")
        if not prospect_name:
            return jsonify({"ok": False, "error": "Prospect has no name"}), 400

        players_index = load_players_index() or {}

        def _norm(n: str) -> str:
            n = n.lower()
            n = re.sub(r"['\.\-]", "", n)
            n = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", n)
            return re.sub(r"\s+", " ", n).strip()

        norm_prospect = _norm(prospect_name)
        sleeper_id = None
        for sid, pdata in players_index.items():
            if _norm(pdata.get("name", "")) == norm_prospect:
                sleeper_id = sid
                break

        if not sleeper_id:
            return jsonify({"ok": False, "error": f"No match for '{prospect_name}'"})

        try:
            with get_conn() as conn:
                conn.execute(
                    "UPDATE rookie_prospects SET sleeper_id = %s, updated_at = NOW() WHERE player_id = %s",
                    (sleeper_id, player_id),
                )
                conn.commit()
        except Exception as db_exc:
            log.warning("[rookie_api] auto-link DB error: %s", db_exc)
            return jsonify({"error": "Database update failed"}), 500

        for y in [year, year - 1]:
            for r in _get_rankings(y):
                if r.get("player_id") == player_id:
                    r["sleeper_id"] = sleeper_id
                    break

        promoted = False
        try:
            val_1qb = float(row.get("rookie_value") or 0)
            val_sf = float(row.get("rookie_sf_value") or 0)
            pos = row.get("position", "")
            name = row.get("name", "")
            pos_rank = row.get("position_rank")
            pos_rank_label = f"{pos}{pos_rank}" if pos and pos_rank else ""

            with get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO player_values
                        (player_id, value_1qb, value_sf, calibrated_value_1qb, calibrated_value_sf,
                         position, pos_rank, pos_rank_label, last_updated)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, CURRENT_DATE)
                    ON CONFLICT (player_id) DO UPDATE SET
                        value_1qb = EXCLUDED.value_1qb,
                        value_sf = EXCLUDED.value_sf,
                        calibrated_value_1qb = EXCLUDED.calibrated_value_1qb,
                        calibrated_value_sf = EXCLUDED.calibrated_value_sf,
                        position = EXCLUDED.position,
                        pos_rank = EXCLUDED.pos_rank,
                        pos_rank_label = EXCLUDED.pos_rank_label,
                        last_updated = EXCLUDED.last_updated
                    """,
                    (sleeper_id, val_1qb, val_sf, val_1qb, val_sf, pos, pos_rank, pos_rank_label),
                )
                conn.execute(
                    """
                    INSERT INTO player_value_history
                        (as_of_date, player_id, name, position, value, source)
                    VALUES (CURRENT_DATE, %s, %s, %s, %s, 'model')
                    ON CONFLICT (as_of_date, player_id, source) DO UPDATE SET
                        value = EXCLUDED.value
                    """,
                    (sleeper_id, name, pos, val_1qb),
                )
                conn.commit()
            promoted = True
        except Exception as prom_exc:
            log.warning("[rookie_api] auto-link promote error: %s", prom_exc)

        return jsonify({"ok": True, "sleeper_id": sleeper_id, "already_linked": False, "promoted": promoted})

    except Exception as exc:
        log.exception("[rookie_api] /auto-link error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/draft-status", methods=["GET"])
def draft_status():
    """Check if the draft is complete for a given year."""
    try:
        import datetime as _dt
        year = request.args.get("year", type=int)
        if year is None:
            from data_building.rookie_pipeline.pipeline import get_active_rookie_class
            year = get_active_rookie_class()

        from data_building.rookie_pipeline.pipeline import is_draft_complete
        from dashboard_services.db import get_conn

        draft_date = None
        with get_conn() as conn:
            draft_complete = is_draft_complete(year, conn)
            try:
                row = conn.execute(
                    "SELECT draft_date FROM rookie_active_class WHERE draft_class_year = %s",
                    (year,),
                ).fetchone()
                if row and row["draft_date"]:
                    d = row["draft_date"]
                    if isinstance(d, str):
                        d = _dt.datetime.strptime(d[:10], "%Y-%m-%d").date()
                    draft_date = d
            except Exception:
                logging.getLogger(__name__).debug("suppressed exception", exc_info=True)

        if draft_date is None:
            draft_date = _dt.date(year, 4, 26)  # typical end-of-draft fallback

        today = _dt.date.today()
        days_since = (today - draft_date).days if draft_complete else None

        return jsonify({
            "draft_year":       year,
            "draft_complete":   draft_complete,
            "days_since_draft": days_since,
        })
    except Exception as exc:
        log.exception("[rookie_api] /draft-status error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/refresh", methods=["POST"])
@admin_required
def refresh():
    """Re-run the pipeline and bust the in-memory cache."""
    try:
        from data_building.rookie_pipeline.pipeline import (
            get_active_rookie_class, run_rookie_pipeline,
        )
        year = request.json.get("year") if request.json else None
        if year is None:
            year = get_active_rookie_class()
        year = int(year)

        _cache.pop(year, None)
        run_rookie_pipeline(year)
        _cache.pop(year, None)  # force fresh DB read on next request
        _cs_cache["data"] = None  # class-strength payload rebuilds too
        # Discard any class-strength rebuild already in flight: its
        # inputs predate the pipeline re-run this refresh just did.
        _cs_cache["gen"] = _cs_cache.get("gen", 0) + 1

        return jsonify({"status": "ok", "draft_class_year": year})
    except Exception as exc:
        log.exception("[rookie_api] /refresh error")
        return jsonify({"error": str(exc)}), 500


# ── Class Strength ───────────────────────────────────────────────────
# GET /api/prospects/class-strength serves every class from 2016 to the
# active class, pre-aggregated for the Class Strength view on the
# Rookie Prospects page: per class x view (All x 1QB/SF, QB, RB, WR,
# TE), twelve 4-pick segments covering ranks 1-48 (the four rounds of
# a 12-team rookie draft, each split early/mid/late) whose cells are
# the MEAN GRADE of the segment's members, a top-48 shape curve,
# drill stats, the segment's player list, and an overall class rank
# per view (classes ordered by the mean grade of their top 48 on the
# view's own ordering; see _cs_assign_overall_ranks). Segment
# membership follows the view's ordering basis, decided per class
# x view:
#
#   ADP   - the production rookie ADP series (adp_service
#           .fetch_league_adp_from_db, draft_type='rookie',
#           min_samples=40) covers at least CS_MIN_ADP_COVERAGE graded
#           players of the population: series members order by ADP,
#           the rest follow by the ordering key below.
#   VALUE - any population player HAS a dynasty value (below).
#   GRADE - everyone else; archive classes are grade regime
#           permanently (no rookie-era values exist for them).
#
# Has-value is resolved at serve time, never from the stored
# rookie_value columns (write-time snapshots that go stale within
# weeks, and pre-draft a grade-only translation): a player has a value
# iff he is draft_confirmed AND carries a stored sleeper_id AND that id
# is present, with value > 0, in the live main-pool value map (the
# mv_map overlay the /rankings serve path builds). The draft_confirmed
# gate keeps name-only auto-link false namesakes (a same-name NFL
# player's id attached pre-draft) from flipping a prospect into the
# value regime. The ordering key is the live main value when the
# player has one, else his grade's translation
# (value_translation.translate_score_to_value at full confidence: the
# calibrated grade->value curve plus the per-format position
# adjustment, no confidence haircut) — the same 0-999 scale, so one
# ordering stays coherent across a mixed class. Cells and stats always
# show GRADES; value and ADP decide order only.
#
# Populations: live classes read rookie_rankings x rookie_prospects
# unfiltered (the whole stored class, not the board's drafted-only
# cut); a year with no live rows falls back to the archive store, the
# same live-first pattern as /rankings. Position views ride the
# non-SF ADP series and the 1QB value (the format toggle does not
# apply there). The whole payload is cached in memory; values move
# daily, grades on pipeline runs, ADP on crawler runs, so a TTL plus
# the /refresh bust is plenty.
#
# The payload also carries a positional strength map ("posmap"):
# per class x format, each position's top-12 mean grade, cut from
# the same position populations through the same basis machinery —
# the 1QB cells reuse the position view blocks, the SF cells run
# the block builder on the SF series and SF values, so the format
# toggle re-orders the columns (the QB column most of all).
#
# Serving is split for speed (the internal build above is the one
# source of truth; _cs_served_payload / _cs_curves_payload derive
# the wire shapes from it): the main route omits the drill-in-only
# shape and average curves (served lazily by /class-strength/curves
# on first drill-in open) and the positional map's 1QB player lists
# (they duplicate the position blocks' top 12). Responses are
# serialized once per build, and a stale cache is served while a
# background thread rebuilds (stale-while-revalidate), so only a
# worker's first-ever request waits on a build.

CS_BAND_SLICES = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20),
                  (20, 24), (24, 28), (28, 32), (32, 36), (36, 40),
                  (40, 44), (44, 48))
CS_POSITIONS = ("QB", "RB", "WR", "TE")
CS_POS_TOP_N = 12
CS_MIN_ADP_COVERAGE = 6
CS_FIRST_CLASS = 2016
CS_CACHE_TTL_SECONDS = 1800
_cs_cache: dict = {"ts": 0.0, "data": None, "gen": 0, "building": False,
                   "served": None, "curves": None, "artifacts_for": None}
_cs_build_lock = threading.Lock()

_cs_translation_cache: dict = {}


def _cs_translation_value(grade, position, is_sf):
    """The grade's dynasty-value translation (0-999 scale): the
    calibrated curve + per-format position adjustment at full
    confidence, i.e. the ordering key for grade-regime players.
    A pure function of (grade, position, format) over a static
    calibration, memoized: one payload build re-derives the same
    player's key in up to four view blocks, and at ~50us a call the
    raw re-derivation was the build's dominant CPU cost."""
    key = (grade, (position or "WR").upper(), bool(is_sf))
    v = _cs_translation_cache.get(key)
    if v is not None:
        return v
    from data_building.rookie_pipeline.value_translation import (
        translate_score_to_value)
    out = translate_score_to_value(
        {"prospect_score": float(grade), "confidence_score": 100.0},
        {"player_id": "", "position": key[1]})
    raw = out.get("rookie_sf_value" if is_sf else "rookie_value")
    v = float(raw) if raw is not None else 0.0
    _cs_translation_cache[key] = v
    return v


def _cs_mv_map():
    """The live main-pool value map, built exactly as /rankings builds
    it: model value table first, current DB values over it (the DB is
    the calibrated source of truth), keyed by sleeper id."""
    mv_map: dict = {}
    try:
        from utils.utils import load_model_value_table as _lmvt
        for p in list(_lmvt() or []):
            if p.get("id"):
                mv_map[str(p["id"])] = p
    except Exception:
        log.debug("[rookie_api] class-strength mv table failed",
                  exc_info=True)
    try:
        from dashboard_services.player_value_history import (
            load_current_values_from_db as _lcvdb)
        for p in list(_lcvdb() or []):
            if p.get("id"):
                mv_map[str(p["id"])] = p
    except Exception:
        log.debug("[rookie_api] class-strength mv db failed",
                  exc_info=True)
    return mv_map


_cs_bridge_cache: dict = {"ts": 0.0, "maps": None}


def _cs_bridge_maps():
    """players_index lookups for the sleeper bridge:
    ((draft_year, normalized name) -> [(sid, row)], name -> [...]).
    Memoized on the payload's own TTL: parsing the ~1MB index cost
    ~0.2s of every cold payload build, and the index changes no
    faster than the payload itself is allowed to go stale. Only a
    successful load is memoized, so a transient read failure is
    retried on the next build instead of being pinned."""
    now = time.time()
    if (_cs_bridge_cache["maps"] is not None
            and now - _cs_bridge_cache["ts"] <= CS_CACHE_TTL_SECONDS):
        return _cs_bridge_cache["maps"]
    by_year_name: dict = {}
    by_name: dict = {}
    try:
        import json as _json
        from utils.paths import CACHE_DIR as _CD
        path = _CD / "players_index.json"
        if not path.exists():
            return by_year_name, by_name
        index = _json.loads(path.read_text())
    except Exception:
        log.debug("[rookie_api] class-strength players_index failed",
                  exc_info=True)
        return by_year_name, by_name
    for sid, p in (index or {}).items():
        key = _normalize_player_name(p.get("name") or "")
        if not key:
            continue
        by_name.setdefault(key, []).append((str(sid), p))
        dy = p.get("draft_year")
        if dy:
            try:
                by_year_name.setdefault(
                    (int(dy), key), []).append((str(sid), p))
            except (TypeError, ValueError):
                continue
    _cs_bridge_cache["maps"] = (by_year_name, by_name)
    _cs_bridge_cache["ts"] = now
    return by_year_name, by_name


def _cs_bridge(name, position, year, direct_sid, maps):
    """Sleeper id for ADP membership: the stored id when present, else
    the players_index bridge — (draft_year, name) first, then unique
    name, with a position disambiguation when a level is ambiguous.
    An unresolved ambiguity returns None (no guessed id)."""
    if direct_sid:
        return str(direct_sid)
    by_year_name, by_name = maps
    key = _normalize_player_name(name or "")
    if not key:
        return None
    pos = (position or "").upper()
    for cands in (by_year_name.get((year, key)), by_name.get(key)):
        if not cands:
            continue
        if len(cands) == 1:
            return cands[0][0]
        pm = [c for c in cands
              if (c[1].get("pos") or "").upper() == pos]
        if len(pm) == 1:
            return pm[0][0]
        return None
    return None


def _cs_live_class_players(year, mv_map, bridge_maps):
    """Every stored live row for one class (rookie_rankings x
    rookie_prospects, unfiltered). Each player carries his live main
    values (v1/vsf) only when he passes the has-value test; archive
    players never carry any (grade regime permanently)."""
    players = []
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            fetched = conn.execute(
                """SELECT p.name, p.position, p.sleeper_id,
                          p.draft_confirmed, r.prospect_score
                   FROM rookie_rankings r
                   JOIN rookie_prospects p ON p.player_id = r.player_id
                   WHERE r.draft_class_year = %s
                     AND r.prospect_score IS NOT NULL""",
                (year,)).fetchall() or []
    except Exception:
        log.debug("[rookie_api] class-strength live rows failed",
                  exc_info=True)
        return []
    for r in fetched:
        d = dict(r)
        grade = _safe_float(d.get("prospect_score"))
        pos = (d.get("position") or "").upper()
        if grade is None or pos not in ("QB", "RB", "WR", "TE"):
            continue
        sid = str(d.get("sleeper_id") or "") or None
        v1 = vsf = None
        if d.get("draft_confirmed") and sid:
            mv = mv_map.get(sid) or {}
            cand1 = _safe_float(mv.get("value"))
            candsf = _safe_float(mv.get("sf_value"))
            if cand1 is not None and cand1 > 0:
                v1 = cand1
            if candsf is not None and candsf > 0:
                vsf = candsf
        players.append({
            "name": d.get("name") or "",
            "pos": pos,
            "grade": grade,
            "adp_sid": _cs_bridge(d.get("name"), pos, year, sid,
                                  bridge_maps),
            "v1": v1,
            "vsf": vsf,
        })
    return players


def _cs_archive_class_players(year, bridge_maps):
    """Archive-store rows for one class, shaped like live players but
    with no values: archive classes are grade regime permanently."""
    players = []
    for r in _archive_store_rows(year):
        grade = _safe_float(r.get("prospect_score"))
        pos = (r.get("position") or "").upper()
        if grade is None or pos not in ("QB", "RB", "WR", "TE"):
            continue
        players.append({
            "name": r.get("player_name") or "",
            "pos": pos,
            "grade": grade,
            "adp_sid": _cs_bridge(r.get("player_name"), pos, year,
                                  None, bridge_maps),
            "v1": None,
            "vsf": None,
        })
    return players


def _cs_adp_series(year, is_sf):
    """{sleeper_id: avg_pick} from the production rookie ADP series
    (dynasty rookie drafts, 8-16 teams, size-normalized to a 12-team
    pick, >= 40 samples — adp_service's own definition)."""
    try:
        from dashboard_services.adp_service import (
            fetch_league_adp_from_db)
        raw = fetch_league_adp_from_db(
            is_sf, year, "rookie", min_samples=40) or {}
    except Exception:
        log.debug("[rookie_api] class-strength ADP failed",
                  exc_info=True)
        return {}
    out = {}
    for sid, entry in raw.items():
        if isinstance(entry, dict):
            v = _safe_float(entry.get("avg_pick"))
        else:
            v = _safe_float(entry)
        if v is not None:
            out[str(sid)] = v
    return out


def _cs_median(vals):
    if not vals:
        return None
    s = sorted(vals)
    m = len(s) // 2
    if len(s) % 2:
        return s[m]
    return (s[m - 1] + s[m]) / 2.0


def _cs_view_block(population, is_sf, series):
    """One class x view block: the ordering basis, band aggregates
    over GRADES (never values), the top-48 shape curve, drill stats,
    and the ordered player list (top 48) with ADP / live value riding
    for display in the band popover."""
    keyed = []
    for p in population:
        value = p["vsf"] if is_sf else p["v1"]
        adp = series.get(p["adp_sid"]) if p.get("adp_sid") else None
        key = value if value is not None else _cs_translation_value(
            p["grade"], p["pos"], is_sf)
        keyed.append({**p, "_value": value, "_adp": adp, "_key": key})
    coverage = sum(1 for p in keyed if p["_adp"] is not None)
    if coverage >= CS_MIN_ADP_COVERAGE:
        basis = "adp"
        in_series = sorted(
            (p for p in keyed if p["_adp"] is not None),
            key=lambda p: (p["_adp"], -p["grade"], p["name"]))
        rest = sorted(
            (p for p in keyed if p["_adp"] is None),
            key=lambda p: (-p["_key"], -p["grade"], p["name"]))
        ordered = in_series + rest
    else:
        basis = ("value" if any(p["_value"] is not None for p in keyed)
                 else "grade")
        ordered = sorted(
            keyed, key=lambda p: (-p["_key"], -p["grade"], p["name"]))
    grades = [p["grade"] for p in ordered]
    bands = []
    for lo, hi in CS_BAND_SLICES:
        seg = grades[lo:hi]
        if not seg:
            bands.append({"mean": None, "n": 0,
                          "med": None, "best": None})
        else:
            bands.append({
                "mean": round(sum(seg) / len(seg), 2),
                "n": len(seg),
                "med": round(_cs_median(seg), 2),
                "best": round(max(seg), 2),
            })
    return {
        "bands": bands,
        "n": len(population),
        "n90": sum(1 for p in population if p["grade"] >= 90),
        "n80": sum(1 for p in population if p["grade"] >= 80),
        "n70": sum(1 for p in population if p["grade"] >= 70),
        "med20": (round(_cs_median(grades[:20]), 2)
                  if grades else None),
        "curve48": [round(g, 2) for g in grades[:48]],
        "basis": basis,
        "players": [[
            p["name"], p["pos"], round(p["grade"], 2),
            (p["_adp"] if basis == "adp" else None),
            (int(round(p["_value"])) if p["_value"] is not None
             else None),
        ] for p in ordered[:48]],
    }


def _cs_pos_cell(block):
    """One positional-strength cell, cut from a position view block:
    the mean grade of the block's top CS_POS_TOP_N ordered players
    (all of them when the position grades fewer), the count actually
    averaged, the position's graded population in the class, the
    ordering basis, and the top players' lines (the main map's
    shape: name, pos, grade, adp|None, value|None) for the cell
    popover."""
    top = block["players"][:CS_POS_TOP_N]
    grades = [row[2] for row in top]
    return {
        "mean": (round(sum(grades) / len(grades), 2)
                 if grades else None),
        "n": len(top),
        "total": block["n"],
        "basis": block["basis"],
        "players": top,
    }


def _cs_avg_curve(blocks):
    """The 12-class average shape: per rank, the mean of the classes
    that have a grade at that rank, on the view's own ordering."""
    out = []
    for r in range(48):
        vals = [b["curve48"][r] for b in blocks
                if len(b["curve48"]) > r]
        out.append(round(sum(vals) / len(vals), 2) if vals else None)
    return out


def _cs_top_mean(curve, k):
    seg = curve[:k]
    if not seg:
        return None
    return sum(seg) / len(seg)


def _cs_assign_overall_ranks(blocks):
    """Overall class rank for one view, stamped onto each block as
    overall_rank: classes ordered by the mean grade of their top 48
    on the view's own ordering (the head of the block's ordered
    curve — the full graded span the map shows; a class with fewer
    than 48 graded players in the view is measured on all it has).
    Ties break on the R1-early segment mean (the curve's first
    four), then the newer class first, so the ranking is fully
    deterministic. A class with no graded players in the view gets
    no rank (None)."""
    scored = []
    for year_s, blk in blocks.items():
        curve = blk.get("curve48") or []
        blk["overall_rank"] = None
        t48 = _cs_top_mean(curve, 48)
        if t48 is None:
            continue
        scored.append((year_s, t48, _cs_top_mean(curve, 4)))
    scored.sort(key=lambda t: (-t[1], -t[2], -int(t[0])))
    for i, (year_s, _t48, _tseg) in enumerate(scored):
        blocks[year_s]["overall_rank"] = i + 1


def _build_class_strength_payload():
    from data_building.rookie_pipeline.pipeline import (
        get_active_rookie_class)
    active = int(get_active_rookie_class())
    mv_map = _cs_mv_map()
    bridge_maps = _cs_bridge_maps()
    classes: list[int] = []
    live: list[int] = []
    populations: dict[int, list] = {}
    for year in range(active, CS_FIRST_CLASS - 1, -1):
        players = _cs_live_class_players(year, mv_map, bridge_maps)
        if players:
            live.append(year)
        else:
            players = _cs_archive_class_players(year, bridge_maps)
        if not players:
            continue
        classes.append(year)
        populations[year] = players
    series = {}
    for year in classes:
        series[(year, False)] = _cs_adp_series(year, False)
        series[(year, True)] = _cs_adp_series(year, True)
    views: dict = {"ALL": {"1QB": {}, "SF": {}},
                   "QB": {}, "RB": {}, "WR": {}, "TE": {}}
    avgs: dict = {}
    for fmt, is_sf in (("1QB", False), ("SF", True)):
        blocks = {}
        for year in classes:
            blk = _cs_view_block(populations[year], is_sf,
                                 series[(year, is_sf)])
            blk["qb80"] = sum(
                1 for p in populations[year]
                if p["pos"] == "QB" and p["grade"] >= 80)
            blk["qb70"] = sum(
                1 for p in populations[year]
                if p["pos"] == "QB" and p["grade"] >= 70)
            blocks[str(year)] = blk
        _cs_assign_overall_ranks(blocks)
        views["ALL"][fmt] = blocks
        avgs[f"ALL|{fmt}"] = _cs_avg_curve(
            [blocks[str(y)] for y in classes])
    for pos in CS_POSITIONS:
        blocks = {}
        for year in classes:
            pop = [p for p in populations[year] if p["pos"] == pos]
            blocks[str(year)] = _cs_view_block(
                pop, False, series[(year, False)])
        _cs_assign_overall_ranks(blocks)
        views[pos] = blocks
        avgs[pos] = _cs_avg_curve([blocks[str(y)] for y in classes])
    # Positional strength map: per class x format, each position's
    # top-12 mean grade. The 1QB cells are cut from the position
    # view blocks above (same populations, same basis machinery);
    # the SF cells run the same block builder on the SF series and
    # SF values, so the format toggle re-orders the columns — the
    # QB column most of all.
    posmap: dict = {"1QB": {}, "SF": {}}
    for year in classes:
        ys = str(year)
        posmap["1QB"][ys] = {
            pos: _cs_pos_cell(views[pos][ys]) for pos in CS_POSITIONS}
        sf_cells = {}
        for pos in CS_POSITIONS:
            pop = [p for p in populations[year] if p["pos"] == pos]
            sf_cells[pos] = _cs_pos_cell(_cs_view_block(
                pop, True, series[(year, True)]))
        posmap["SF"][ys] = sf_cells
    return {"classes": classes, "live": live,
            "views": views, "avg": avgs, "posmap": posmap}


def _cs_block_wire(block):
    """A view block as served on the main route: everything except
    the top-48 shape curve, which is drill-in-only data and rides
    the lazy /class-strength/curves payload instead."""
    return {k: v for k, v in block.items() if k != "curve48"}


def _cs_served_payload(data):
    """The main route's wire shape, derived from the internal build:
    no shape curves, no average curves (both lazy, below), and no
    player lists on the positional map's 1QB cells — those duplicate
    the position view blocks' top 12 the payload already carries,
    and the client cuts the cell's list from that block. SF cells
    keep their lists (no SF position blocks are served)."""
    views: dict = {}
    for name, sub in (data.get("views") or {}).items():
        if name == "ALL":
            views[name] = {
                fmt: {y: _cs_block_wire(b) for y, b in blocks.items()}
                for fmt, blocks in (sub or {}).items()}
        else:
            views[name] = {y: _cs_block_wire(b)
                           for y, b in (sub or {}).items()}
    posmap: dict = {}
    for fmt, per_year in (data.get("posmap") or {}).items():
        posmap[fmt] = {}
        for ys, cells in (per_year or {}).items():
            if fmt == "1QB":
                posmap[fmt][ys] = {
                    pos: {k: v for k, v in cell.items()
                          if k != "players"}
                    for pos, cell in cells.items()}
            else:
                posmap[fmt][ys] = cells
    return {"classes": data.get("classes"), "live": data.get("live"),
            "views": views, "posmap": posmap}


def _cs_curves_payload(data):
    """The lazy drill-in payload: every view's per-class shape
    curves plus the average curves, keyed the way the client keys
    views ("ALL|1QB", "ALL|SF", then the position names)."""
    views = data.get("views") or {}
    allv = views.get("ALL") or {}
    curves: dict = {}
    for fmt in ("1QB", "SF"):
        curves[f"ALL|{fmt}"] = {
            y: b.get("curve48") or []
            for y, b in (allv.get(fmt) or {}).items()}
    for pos in CS_POSITIONS:
        curves[pos] = {y: b.get("curve48") or []
                       for y, b in (views.get(pos) or {}).items()}
    return {"curves": curves, "avg": data.get("avg") or {}}


def _cs_artifacts(data):
    """The (served, curves) response bytes for one payload snapshot,
    serialized once per build and cached: re-serializing the ~290KB
    dict on every request cost ~15ms of CPU even on a warm cache
    hit. Bytes are computed for the caller's snapshot; they are only
    stored when the cache still holds that same build, so a request
    that triggered a background rebuild answers from its own
    snapshot, never from a half-swapped cache."""
    if data is None:
        return None, None
    if _cs_cache.get("artifacts_for") is data:
        return _cs_cache.get("served"), _cs_cache.get("curves")
    served = json.dumps(_cs_served_payload(data)).encode("utf-8")
    curves = json.dumps(_cs_curves_payload(data)).encode("utf-8")
    if _cs_cache.get("data") is data:
        _cs_cache["served"] = served
        _cs_cache["curves"] = curves
        _cs_cache["artifacts_for"] = data
    return served, curves


def _cs_rebuild():
    data = _build_class_strength_payload()
    _cs_cache["data"] = data
    _cs_cache["ts"] = time.time()
    return data


def _cs_rebuild_bg(gen):
    try:
        data = _build_class_strength_payload()
        # A /refresh bust during the build bumps the generation;
        # that build's inputs predate the bust, so discard it.
        if _cs_cache.get("gen", 0) == gen:
            _cs_cache["data"] = data
            _cs_cache["ts"] = time.time()
    except Exception:
        log.exception("[rookie_api] class-strength bg rebuild failed")
    finally:
        _cs_cache["building"] = False


def _cs_ensure_data():
    """The cached payload, building inline only when there is
    nothing to serve. A stale payload is served as-is while one
    background thread rebuilds it (stale-while-revalidate): the
    build takes seconds of DB and CPU work, and after the first
    build no request ever waits on it — the TTL still bounds how
    old anything served can be, plus one build's duration."""
    data = _cs_cache.get("data")
    if data is None:
        with _cs_build_lock:
            data = _cs_cache.get("data")
            if data is None:
                data = _cs_rebuild()
        return data
    if time.time() - _cs_cache.get("ts", 0.0) > CS_CACHE_TTL_SECONDS:
        with _cs_build_lock:
            if (not _cs_cache.get("building")
                    and time.time() - _cs_cache.get("ts", 0.0)
                    > CS_CACHE_TTL_SECONDS):
                _cs_cache["building"] = True
                threading.Thread(
                    target=_cs_rebuild_bg,
                    args=(_cs_cache.get("gen", 0),),
                    name="cs-rebuild", daemon=True).start()
    return data


@rookie_bp.route("/class-strength")
def class_strength():
    try:
        served, _curves = _cs_artifacts(_cs_ensure_data())
        return Response(served, content_type="application/json")
    except Exception as exc:
        log.exception("[rookie_api] /class-strength error")
        return jsonify({"error": str(exc)}), 500


@rookie_bp.route("/class-strength/curves")
def class_strength_curves():
    try:
        _served, curves = _cs_artifacts(_cs_ensure_data())
        return Response(curves, content_type="application/json")
    except Exception as exc:
        log.exception("[rookie_api] /class-strength/curves error")
        return jsonify({"error": str(exc)}), 500


def register_rookie_routes(app):
    app.register_blueprint(rookie_bp)
    return app
