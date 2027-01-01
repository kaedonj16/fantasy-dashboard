"""
PFN draft-declarations returner sweep (pipeline Stage 5b).

Why this exists: the upcoming class pool fills with underclassmen
who were never going to enter this draft. When a player announces
he is RETURNING to school he is not draft-eligible this cycle, but
nothing in intake knows that — he sits on the board all winter
(Cole Tabb sat at RB2 for the 2027 class). On 2027-01-01 the sweep
was run by hand: 27 PFN-confirmed returners were moved out of the
2027 pool into the 2028 class. This module is that check, in code,
so the nightly run performs it on its own.

Source: Pro Football Network's draft declarations tracker
(https://www.profootballnetwork.com/nfl-draft-hq/draft-declarations),
one server-rendered table whose Status column reads Declared /
Returning / All-Star Invite. Only RETURNING entries act: a matched
stored prospect's draft_class_year is advanced one class, his
rankings rows for the old class are deleted, and the class board is
renumbered with the model's restamp convention (stored grade order,
ties keep their current rank order). The move survives later runs
because upsert_prospects' ON CONFLICT never rewrites
draft_class_year and Stage 6 loads the pool by class year.

FAIL-CLOSED, by design. This stage moves players between classes on
the word of a scraped page, so every doubt resolves to "change
nothing and log why":

- the fetch fails, the page has no declarations table, the title's
  draft year does not match the class being run, or the parse
  yields zero Returning entries -> no changes;
- a Returning entry whose name + position matches more than one
  stored prospect at a documented school is skipped, never guessed
  (the store carries known duplicate profiles);
- a player the page lists under two different statuses is skipped
  as a conflict;
- if matched returners exceed MAX_RETURNER_POOL_SHARE of the class
  pool, the whole stage aborts: a misparsed page (e.g. the Status
  column read shifted, so every pool player on the page counts as
  returning) must never mass-move the pool.

Declared / All-Star data is parsed only to detect conflicts and to
log coverage; it never feeds capital or grades. Grading math is
untouched, so there is no model version bump. Disable with
PROSPECT_DECLARATIONS_SWEEP=0.
"""
from __future__ import annotations

import logging
import os
import re
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

from .draft_board_snapshots import _upcoming_draft_year, fetch_html
from .ingestion import _prospect_school_keys, _team_key, normalize_name

log = logging.getLogger(__name__)

DECLARATIONS_URL = (
    "https://www.profootballnetwork.com/nfl-draft-hq/draft-declarations")

# Sanity cap on one run's moves, as a share of the class pool. The
# 2027-01-01 manual sweep matched 27 of a 194-man pool (13.9%), so
# 20% leaves ~1.4x headroom for a heavy return year. A page misread
# that counts every pool player appearing on the tracker as
# "returning" would match roughly a quarter of the pool (the
# declared + returning + all-star union), which trips the cap.
MAX_RETURNER_POOL_SHARE = 0.20

_STATUS_MAP = {
    "returning": "returning",
    "declared": "declared",
    "all-star invite": "all_star",
    "all star invite": "all_star",
}


class DeclarationsParseError(Exception):
    """The PFN declarations page did not have the expected shape."""


# ─────────────────────────────────────────────────────────────────────
# Fetch + parse
# ─────────────────────────────────────────────────────────────────────

def _player_name(cell) -> str:
    """The player cell carries the name as a profile link when PFN
    has a page for him, else as the cell's first span (the linked
    variant's first span is a 'Reason:' label, but that branch is
    never reached because the link wins)."""
    link = cell.find("a")
    if link:
        name = link.get_text(" ", strip=True)
        if name:
            return name
    span = cell.find("span")
    if span:
        return span.get_text(" ", strip=True)
    return ""


def parse_declarations(html: str) -> Dict[str, Any]:
    """Parse the PFN declarations tracker page.

    Returns {"draft_year": int, "declared": [...], "returning": [...],
    "all_star": [...], "rows_seen": int, "rows_skipped": int} with
    entries {"name", "position", "school"}. Raises
    DeclarationsParseError when the page does not carry the expected
    table (structure changed) — callers treat that as change-nothing.
    """
    soup = BeautifulSoup(html or "", "html.parser")

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    year_match = re.search(r"(\d{4})\s+NFL Draft", title)
    if not year_match:
        raise DeclarationsParseError(
            f"no draft year in page title: {title!r}")
    draft_year = int(year_match.group(1))

    table = None
    col_idx: Dict[str, int] = {}
    for candidate in soup.find_all("table"):
        header_row = candidate.find("tr")
        if not header_row:
            continue
        headers = [c.get_text(" ", strip=True).lower()
                   for c in header_row.find_all(["th", "td"])]

        def col(*names):
            for i, h in enumerate(headers):
                if any(n in h for n in names):
                    return i
            return None

        i_player = col("player")
        i_status = col("status")
        if i_player is None or i_status is None:
            continue
        table = candidate
        col_idx = {
            "player": i_player,
            "status": i_status,
            "position": col("position", "pos"),
            "school": col("school"),
        }
        break
    if table is None:
        raise DeclarationsParseError(
            "no table with Player/Status columns found")

    out: Dict[str, List[Dict[str, str]]] = {
        "declared": [], "returning": [], "all_star": []}
    rows_seen = 0
    rows_skipped = 0
    need = max(col_idx["player"], col_idx["status"])
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        if len(cells) <= need:
            continue
        rows_seen += 1
        status_raw = cells[col_idx["status"]].get_text(
            " ", strip=True).lower()
        status = _STATUS_MAP.get(status_raw)
        name = _player_name(cells[col_idx["player"]])
        if status is None or not name:
            rows_skipped += 1
            continue

        def cell_text(key):
            i = col_idx.get(key)
            if i is None or i >= len(cells):
                return ""
            return cells[i].get_text(" ", strip=True)

        out[status].append({
            "name": name,
            "position": cell_text("position").upper(),
            "school": cell_text("school"),
        })

    return {
        "draft_year": draft_year,
        "declared": out["declared"],
        "returning": out["returning"],
        "all_star": out["all_star"],
        "rows_seen": rows_seen,
        "rows_skipped": rows_skipped,
    }


# ─────────────────────────────────────────────────────────────────────
# Matching (pure)
# ─────────────────────────────────────────────────────────────────────

def _identity(entry: Dict[str, str]) -> Tuple[str, str, str]:
    """(name key, position, school key) — the join identity both the
    page entries and the stored prospects are reduced to."""
    return (
        normalize_name(entry.get("name") or ""),
        (entry.get("position") or "").strip().upper(),
        _team_key(entry.get("school") or ""),
    )


def match_returners(
    pool: List[Dict[str, Any]],
    parsed: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """Match the page's Returning entries against the stored pool.

    A prospect is a confirmed returner only when exactly one stored
    prospect matches a Returning entry on name + position + one of
    his documented schools (listed school or transfer history, via
    ingestion._prospect_school_keys), and the page does not also
    list that same identity as Declared or All-Star.

    Returns (moves, ambiguous, conflicts): the prospect dicts to
    move, human-readable descriptions of entries skipped as
    ambiguous, and of identities skipped as status conflicts.
    """
    by_name_pos: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for p in pool:
        key = (normalize_name(p.get("name") or ""),
               (p.get("position") or "").strip().upper())
        by_name_pos.setdefault(key, []).append(p)

    other_status_ids = set()
    for status in ("declared", "all_star"):
        for e in parsed.get(status) or []:
            other_status_ids.add(_identity(e))

    moves: List[Dict[str, Any]] = []
    moved_ids = set()
    ambiguous: List[str] = []
    conflicts: List[str] = []
    for entry in parsed.get("returning") or []:
        name_key, pos, school_key = _identity(entry)
        if not name_key or not pos:
            continue
        if (name_key, pos, school_key) in other_status_ids:
            conflicts.append(
                f"{entry.get('name')} ({pos}, {entry.get('school')}): "
                "listed as both Returning and Declared/All-Star")
            continue
        candidates = [
            p for p in by_name_pos.get((name_key, pos), [])
            if school_key and school_key in _prospect_school_keys(p)
        ]
        if len(candidates) > 1:
            ambiguous.append(
                f"{entry.get('name')} ({pos}, {entry.get('school')}): "
                f"{len(candidates)} stored prospects match")
            continue
        if not candidates:
            continue
        prospect = candidates[0]
        if prospect["player_id"] in moved_ids:
            continue
        moved_ids.add(prospect["player_id"])
        moves.append(prospect)
    return moves, ambiguous, conflicts


# ─────────────────────────────────────────────────────────────────────
# Apply (DB)
# ─────────────────────────────────────────────────────────────────────

def _renumber_class_rankings(conn, draft_year: int) -> int:
    """Restamp overall/position ranks on the class's remaining
    rankings rows from their stored grades — the model's restamp
    convention (grade descending, ties keep their current rank
    order), applied to stored rows the way the 2027-01-01 manual
    sweep did. Grades are never modified here — ranks only."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.player_id, p.position, r.prospect_score,
                   r.overall_rank
            FROM rookie_rankings r
            JOIN rookie_prospects p ON p.player_id = r.player_id
            WHERE r.draft_class_year = %s
            """,
            (draft_year,),
        )
        rows = [dict(r) for r in cur.fetchall()]
    rows.sort(key=lambda r: (-float(r["prospect_score"]),
                             r["overall_rank"] or 0))
    pos_counters: Dict[str, int] = {}
    updates = []
    for i, r in enumerate(rows, start=1):
        pos = r["position"]
        pos_counters[pos] = pos_counters.get(pos, 0) + 1
        updates.append((i, pos_counters[pos], draft_year, r["player_id"]))
    with conn.cursor() as cur:
        cur.executemany(
            """
            UPDATE rookie_rankings
            SET overall_rank = %s, position_rank = %s
            WHERE draft_class_year = %s AND player_id = %s
            """,
            updates,
        )
    return len(updates)


def apply_returner_moves(
    conn,
    draft_year: int,
    moves: List[Dict[str, Any]],
) -> int:
    """Advance each confirmed returner one class, delete his
    rankings rows for the old class, and renumber what remains.
    Runs on the caller's connection/transaction. Returns how many
    prospect rows actually moved."""
    if not moves:
        return 0
    ids = [p["player_id"] for p in moves]
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE rookie_prospects
            SET draft_class_year = %s, updated_at = NOW()
            WHERE draft_class_year = %s AND player_id = ANY(%s)
            """,
            (draft_year + 1, draft_year, ids),
        )
        moved = cur.rowcount
        cur.execute(
            """
            DELETE FROM rookie_rankings
            WHERE draft_class_year = %s AND player_id = ANY(%s)
            """,
            (draft_year, ids),
        )
    _renumber_class_rankings(conn, draft_year)
    return moved


# ─────────────────────────────────────────────────────────────────────
# Stage orchestration
# ─────────────────────────────────────────────────────────────────────

def run_declarations_stage(
    draft_year: int,
    conn,
    *,
    draft_complete: bool = False,
    fetch: Optional[Callable[[str], str]] = None,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Stage 5b: move PFN-confirmed returners out of the upcoming
    class before Stage 6 loads and grades the pool.

    Fail-closed: any fetch/parse/guard failure returns a summary
    with status "skipped"/"aborted" and a reason, having changed
    nothing. Never raises for page or network problems.
    """
    summary: Dict[str, Any] = {
        "draft_year": draft_year,
        "status": "skipped",
        "reason": "",
        "fetched": {},
        "pool": 0,
        "matched": 0,
        "moved": 0,
        "ambiguous": [],
        "conflicts": [],
    }

    def _done(status: str, reason: str) -> Dict[str, Any]:
        summary["status"] = status
        summary["reason"] = reason
        print(f"[declarations] {status}: {reason} "
              f"(fetched={summary['fetched']}, pool={summary['pool']}, "
              f"matched={summary['matched']}, moved={summary['moved']}, "
              f"ambiguous={len(summary['ambiguous'])}, "
              f"conflicts={len(summary['conflicts'])})")
        return summary

    if os.getenv("PROSPECT_DECLARATIONS_SWEEP", "1") == "0":
        return _done("skipped", "disabled by PROSPECT_DECLARATIONS_SWEEP=0")
    if draft_complete:
        return _done("skipped", f"draft already complete for {draft_year}")
    upcoming = _upcoming_draft_year(today)
    if draft_year != upcoming:
        return _done(
            "skipped",
            f"class {draft_year} is not the upcoming draft class "
            f"({upcoming}); the tracker only covers the upcoming draft")

    fetch = fetch or fetch_html
    try:
        html = fetch(DECLARATIONS_URL)
    except Exception as exc:
        return _done("skipped",
                     f"fetch failed: {type(exc).__name__}: {exc}")
    if not html:
        return _done("skipped", "fetch returned no content")

    try:
        parsed = parse_declarations(html)
    except DeclarationsParseError as exc:
        return _done("skipped", f"parse failed: {exc}")
    summary["fetched"] = {
        "declared": len(parsed["declared"]),
        "returning": len(parsed["returning"]),
        "all_star": len(parsed["all_star"]),
    }
    if parsed["draft_year"] != draft_year:
        return _done(
            "aborted",
            f"page is the {parsed['draft_year']} tracker, not "
            f"{draft_year}; changing nothing")
    if not parsed["returning"]:
        return _done(
            "aborted",
            "parse yielded zero Returning entries; changing nothing")

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT player_id, name, position, school, transfer_history
            FROM rookie_prospects
            WHERE draft_class_year = %s
            """,
            (draft_year,),
        )
        pool = [dict(r) for r in cur.fetchall()]
    summary["pool"] = len(pool)
    if not pool:
        return _done("skipped", f"no stored prospects for {draft_year}")

    moves, ambiguous, conflicts = match_returners(pool, parsed)
    summary["matched"] = len(moves)
    summary["ambiguous"] = ambiguous
    summary["conflicts"] = conflicts
    for desc in ambiguous:
        print(f"[declarations] ambiguous, skipped: {desc}")
    for desc in conflicts:
        print(f"[declarations] status conflict, skipped: {desc}")

    cap = MAX_RETURNER_POOL_SHARE * len(pool)
    if len(moves) > cap:
        return _done(
            "aborted",
            f"matched returners ({len(moves)}) exceed the sanity cap "
            f"({MAX_RETURNER_POOL_SHARE:.0%} of the {len(pool)}-man "
            "pool); the page was probably misparsed, changing nothing")

    if moves:
        summary["moved"] = apply_returner_moves(conn, draft_year, moves)
        names = ", ".join(
            f"{p['name']} ({p['position']})" for p in moves)
        print(f"[declarations] moved to {draft_year + 1}: {names}")
    return _done(
        "ok",
        f"{summary['moved']} confirmed returner(s) moved out of "
        f"{draft_year}" if moves else "no confirmed returners in the pool")
