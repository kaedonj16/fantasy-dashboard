"""Weekly snapshots of public NFL draft big boards.

Why: the grade is capital-free on purpose, but the gate showed draft
slot predicts NFL output better than the grade at every position. To
learn WHEN a pre-draft market read becomes worth blending in (November
vs February vs April), we need the market as it stood on each date.
Nobody keeps that history for us, so this module records it: one dated
snapshot per source per week, in prospect_board_snapshots.

Since 3.18 the latest snapshots feed the market layer
(market_blend.py) that blends into the published grade.

Sources (both allow crawling in robots.txt; fetched once a week, one
request each, with a pause between them):

- sticktothemodel: 734-deep consensus board. Per row: consensus rank,
  projected round ("Where the consensus has him going"), position,
  school, measurables. Deep enough to reach day-3 skill players.
- pfn_consensus: PFN Industry Consensus Board, top 100. Per row: the
  average of 7 outlets' ranks (PFN, CBS, ESPN, Foster, The Athletic,
  The Ringer, Yahoo), each outlet's rank, mock-draft ADP and spread.

Not included: NFL Mock Draft Database. Its pages sit behind a
Cloudflare bot challenge; it offers a paid API (see its robots.txt,
/api-checkout), which is the right route if it is ever wanted.

A source whose page parses to fewer rows than its floor is treated as
a layout change and raises, so the cron step reports an error instead
of quietly storing an empty or partial week.
"""

from __future__ import annotations

import json
import re
import time
from datetime import date
from typing import Any, Callable, Dict, List, Optional

SOURCES: Dict[str, str] = {
    "sticktothemodel":
        "https://sticktothemodel.com/draft/prospect-overview/big-board",
    "pfn_consensus":
        "https://www.profootballnetwork.com/nfl-draft-hq/"
        "industry-consensus-big-board",
}
MIN_ROWS = {"sticktothemodel": 300, "pfn_consensus": 50}
PAUSE_SECONDS = 15
USER_AGENT = "Mozilla/5.0 (compatible; board-snapshot/1.0)"
SKILL = {"QB", "RB", "WR", "TE"}

# STM "Projection" tier text -> NFL draft round. Generational and Top 10
# are first-round tiers; Undrafted maps to None.
_STM_TIER_ROUND = {
    "generational": 1, "top 10": 1, "first round": 1, "second round": 2,
    "third round": 3, "fourth round": 4, "fifth round": 5,
    "sixth round": 6, "seventh round": 7, "undrafted": None,
}
_POS_ALIASES = {"SAF": "S", "HB": "RB", "FB": "RB"}

DDL = """
CREATE TABLE IF NOT EXISTS prospect_board_snapshots (
    source         TEXT    NOT NULL,
    snapshot_date  DATE    NOT NULL,
    draft_year     INTEGER NOT NULL,
    player_key     TEXT    NOT NULL,
    player_name    TEXT    NOT NULL,
    position       TEXT,
    school         TEXT,
    board_rank     INTEGER NOT NULL,
    proj_round     INTEGER,
    avg_rank       REAL,
    mock_adp       REAL,
    n_sources      INTEGER,
    extra          JSONB,
    fetched_at     TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (source, snapshot_date, player_key)
);
CREATE INDEX IF NOT EXISTS idx_board_snapshots_year_player
    ON prospect_board_snapshots (draft_year, player_key, snapshot_date);
"""


class BoardLayoutError(RuntimeError):
    """A source page no longer parses to a plausible board."""


def player_key(name: str) -> str:
    n = (name or "").lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", n)
    return re.sub(r"[^a-z]", "", n)


def _norm_pos(raw: str) -> str:
    p = re.sub(r"\d+$", "", (raw or "").strip().upper())
    return _POS_ALIASES.get(p, p)


def _num(text: str) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _draft_year(soup) -> Optional[int]:
    t = soup.title.get_text() if soup.title else ""
    m = re.search(r"(20\d\d)\s+NFL Draft", t)
    return int(m.group(1)) if m else None


# ─────────────────────────────────────────────────────────────────────
# Parsers (pure: html text in, rows out)
# ─────────────────────────────────────────────────────────────────────

def parse_sticktothemodel(html: str) -> Dict[str, Any]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    rows: List[Dict[str, Any]] = []
    for tr in soup.select("tbody tr[data-rank]"):
        a = tr.select_one("td.nm a")
        if a is None:
            continue
        tds = tr.find_all("td")
        tier_td = tr.select_one("td.col-tier")
        tier = tier_td.get_text(strip=True) if tier_td else ""
        school = tds[4].get_text(strip=True) if len(tds) > 4 else None
        try:
            rank = int(tr["data-rank"])
        except (KeyError, ValueError):
            continue
        name = a.get_text(strip=True)
        rows.append({
            "player_key": player_key(name),
            "player_name": name,
            "position": _norm_pos(tr.get("data-pos", "")),
            "school": school,
            "board_rank": rank,
            "proj_round": _STM_TIER_ROUND.get(tier.lower()),
            "avg_rank": None,
            "mock_adp": None,
            "n_sources": None,
            "extra": {
                "tier": tier,
                "site_model": _num(tr.get("data-model")),
                "move": _num(tr.get("data-move")),
                "ht_in": _num(tr.get("data-ht")),
                "wt_lb": _num(tr.get("data-wt")),
                "forty": _num(tr.get("data-f40")),
                "starter_odds_pct": _num(tr.get("data-start")),
            },
        })
    return {"draft_year": _draft_year(soup), "rows": rows}


_PFN_OUTLETS = ("PFN", "CBS", "ESPN", "Foster", "Athletic", "The Ringer",
                "Yahoo")


def parse_pfn_consensus(html: str) -> Dict[str, Any]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    table = None
    for t in soup.find_all("table"):
        heads = [th.get_text(" ", strip=True) for th in t.find_all("th")]
        if any(h.startswith("Avg") for h in heads) and \
                any("Mock ADP" in h for h in heads):
            table = t
            break
    if table is None:
        return {"draft_year": _draft_year(soup), "rows": []}
    heads = [th.get_text(" ", strip=True) for th in table.find_all("th")]

    def col(label: str) -> Optional[int]:
        for i, h in enumerate(heads):
            if h == label or h.startswith(label + " "):
                return i
        return None

    i_avg, i_adp, i_pos = col("Avg"), col("Mock ADP"), col("Pos")
    i_spread = col("Spread")
    outlet_cols = {o: col(o) for o in _PFN_OUTLETS}
    rows: List[Dict[str, Any]] = []
    for tr in table.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < len(heads) - 1:
            continue
        rank = _num(tds[0].get_text(strip=True))
        a = tds[1].find("a")
        if rank is None or a is None:
            continue
        name = a.get_text(strip=True)
        school_el = tds[1].select_one("span.max-sm\\:hidden")
        ranks = {}
        for o, i in outlet_cols.items():
            if i is not None and i < len(tds):
                v = _num(tds[i].get_text(strip=True))
                if v is not None:
                    ranks[o] = int(v)
        rows.append({
            "player_key": player_key(name),
            "player_name": name,
            "position": _norm_pos(tds[i_pos].get_text(strip=True)
                                  if i_pos is not None else ""),
            "school": school_el.get_text(strip=True) if school_el else None,
            "board_rank": int(rank),
            "proj_round": None,
            "avg_rank": _num(tds[i_avg].get_text(strip=True))
            if i_avg is not None else None,
            "mock_adp": _num(tds[i_adp].get_text(strip=True))
            if i_adp is not None else None,
            "n_sources": len(ranks),
            "extra": {
                "outlet_ranks": ranks,
                "spread": _num(tds[i_spread].get_text(strip=True))
                if i_spread is not None else None,
            },
        })
    return {"draft_year": _draft_year(soup), "rows": rows}


PARSERS: Dict[str, Callable[[str], Dict[str, Any]]] = {
    "sticktothemodel": parse_sticktothemodel,
    "pfn_consensus": parse_pfn_consensus,
}


# ─────────────────────────────────────────────────────────────────────
# Fetch + store
# ─────────────────────────────────────────────────────────────────────

def fetch_html(url: str, timeout: int = 45) -> str:
    import requests
    r = requests.get(url, timeout=timeout,
                     headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    return r.text


def snapshot_source(source: str, html: Optional[str] = None,
                    fetch: Callable[[str], str] = fetch_html
                    ) -> Dict[str, Any]:
    html = html if html is not None else fetch(SOURCES[source])
    parsed = PARSERS[source](html)
    n = len(parsed["rows"])
    if n < MIN_ROWS[source]:
        raise BoardLayoutError(
            f"{source}: parsed {n} rows (floor {MIN_ROWS[source]}); "
            "the page layout probably changed")
    if not parsed["draft_year"]:
        raise BoardLayoutError(f"{source}: no draft year in the page title")
    # One row per player: a name listed twice keeps the better rank.
    seen: Dict[str, Dict[str, Any]] = {}
    for r in parsed["rows"]:
        k = r["player_key"]
        if k and (k not in seen or r["board_rank"] < seen[k]["board_rank"]):
            seen[k] = r
    parsed["rows"] = sorted(seen.values(), key=lambda r: r["board_rank"])
    return parsed


def save_snapshot(source: str, parsed: Dict[str, Any],
                  snapshot_date: Optional[date] = None) -> int:
    from dashboard_services.db import get_conn
    d = snapshot_date or date.today()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(DDL)
            for r in parsed["rows"]:
                cur.execute(
                    """
                    INSERT INTO prospect_board_snapshots
                      (source, snapshot_date, draft_year, player_key,
                       player_name, position, school, board_rank,
                       proj_round, avg_rank, mock_adp, n_sources, extra)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (source, snapshot_date, player_key) DO UPDATE
                    SET board_rank = EXCLUDED.board_rank,
                        proj_round = EXCLUDED.proj_round,
                        avg_rank = EXCLUDED.avg_rank,
                        mock_adp = EXCLUDED.mock_adp,
                        n_sources = EXCLUDED.n_sources,
                        position = EXCLUDED.position,
                        school = EXCLUDED.school,
                        extra = EXCLUDED.extra,
                        fetched_at = NOW()
                    """,
                    (source, d, parsed["draft_year"], r["player_key"],
                     r["player_name"], r["position"], r["school"],
                     r["board_rank"], r["proj_round"], r["avg_rank"],
                     r["mock_adp"], r["n_sources"],
                     json.dumps(r["extra"])))
        conn.commit()
    return len(parsed["rows"])


def run_board_snapshots(sources: Optional[List[str]] = None,
                        fetch: Callable[[str], str] = fetch_html,
                        save: Callable[..., int] = save_snapshot,
                        pause: float = PAUSE_SECONDS) -> Dict[str, Any]:
    """Snapshot every source. One failing source never blocks the
    others; the summary lists failures and the caller decides whether
    that fails the step (the cron step does)."""
    out: Dict[str, Any] = {"ok": {}, "failed": {}}
    names = sources or list(SOURCES)
    for i, src in enumerate(names):
        if i and pause:
            time.sleep(pause)
        try:
            parsed = snapshot_source(src, fetch=fetch)
            n = save(src, parsed)
            skill = sum(1 for r in parsed["rows"] if r["position"] in SKILL)
            out["ok"][src] = {"rows": n, "skill_rows": skill,
                              "draft_year": parsed["draft_year"]}
        except Exception as e:  # report, keep going
            out["failed"][src] = f"{type(e).__name__}: {e}"
    return out


# ─────────────────────────────────────────────────────────────────────
# Read side: the latest market read per skill player
# ─────────────────────────────────────────────────────────────────────

def implied_pick(row: Dict[str, Any]) -> Optional[float]:
    """Best available pre-draft pick estimate for one snapshot row:
    PFN mock ADP when present, else the board rank (on a consensus
    board, rank tracks pick closely enough to order players; it is not
    a calibrated pick)."""
    if row.get("mock_adp"):
        return float(row["mock_adp"])
    return float(row["board_rank"]) if row.get("board_rank") else None


MAX_SNAPSHOT_AGE_DAYS = 21


def latest_market(draft_year: int, positions=SKILL,
                  max_age_days: int = MAX_SNAPSHOT_AGE_DAYS
                  ) -> Dict[str, Dict]:
    """{player_key: {source: latest row}} for the class, skill positions
    only. A source's rows older than max_age_days are ignored, so a
    scraper that silently stops cannot keep feeding a months-old board
    into the market blend."""
    from dashboard_services.db import get_conn
    sql = """
        SELECT DISTINCT ON (source, player_key)
               source, player_key, player_name, position, school,
               board_rank, proj_round, avg_rank, mock_adp, n_sources,
               snapshot_date
        FROM prospect_board_snapshots
        WHERE draft_year = %s AND position = ANY(%s)
          AND snapshot_date >= CURRENT_DATE - %s::int
        ORDER BY source, player_key, snapshot_date DESC
    """
    out: Dict[str, Dict] = {}
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (draft_year, list(positions), int(max_age_days)))
            for rec in cur.fetchall():
                # get_conn connects with row_factory=dict_row, so each
                # row already arrives as a {column: value} dict. (A
                # dict(zip(cols, rec)) here iterated the dict's KEYS and
                # collapsed every row to {colname: colname} — the market
                # silently reduced to one bogus 'player_key' entry and
                # the 3.22 blend matched nobody. Fixed 2026-12-03.)
                r = dict(rec)
                out.setdefault(r["player_key"], {})[r["source"]] = r
    return out
