"""Weekly snapshots of public NFL draft big boards.

Why: the grade is capital-free on purpose, but the gate showed draft
slot predicts NFL output better than the grade at every position. To
learn WHEN a pre-draft market read becomes worth blending in (November
vs February vs April), we need the market as it stood on each date.
Nobody keeps that history for us, so this module records it: one dated
snapshot per source per week, in prospect_board_snapshots.

Since 3.18 the latest snapshots feed the market layer
(market_blend.py) that blends into the published grade.

Sources (all allow crawling in robots.txt; fetched once a week, with
a pause between sources and a shorter pause between the pages of one
source):

- sticktothemodel: 734-deep consensus board. Per row: consensus rank,
  projected round ("Where the consensus has him going"), position,
  school, measurables. Deep enough to reach day-3 skill players.
- pfn_consensus: PFN Industry Consensus Board, top 100. Per row: the
  average of 7 outlets' ranks (PFN, CBS, ESPN, Foster, The Athletic,
  The Ringer, Yahoo), each outlet's rank, mock-draft ADP and spread.
- pfn_board: PFN's own two-analyst big board (Cummings & Infante),
  384 deep. NOT the consensus page above. The rendered table shows
  only the top 100; the full board ships in the page's embedded
  Next.js data payload, which is what the parser reads (the table is
  the fallback). Per row: board rank, the analysts' average rank,
  fan-mock ADP, PFN score.
- drafttek: single-staff board, ~650 deep over 150-row pages. The
  second DESIGNATED DEEP board for below-board pricing (see
  market_blend.DEEP_BOARD_SOURCES). Its HTTPS listener drops this
  fetcher's connections, so it is fetched over HTTP, which serves
  the identical board. Pages past the end 404, which is the stop
  signal.
- nfldraftbuzz: the All Scouts Average board, ~860 deep over 12-row
  pages sorted by the site's own rating; the AVG OVR RANK column is
  the multi-service average and lands in avg_rank. NOTE: the site
  sits behind a Cloudflare managed challenge that plain HTTP clients
  may not pass; when that happens the fetch raises BoardLayoutError
  naming the challenge and the source simply reports failed for the
  week (fail-soft, like a layout change) until it lets us through.
- cbs: CBS Sports' prospect rankings (Mike Renner's board), top 200
  in one static table. Per row: rank, school, position and position
  rank, measurables. The table interleaves per-player analysis rows;
  the parser keys on the rows carrying a PlayerName span.
- tankathon: Tankathon's big board, ~165 ranked rows in mock-row
  blocks inside the page's #big-board container. The same container's
  tail lists future-class watch rows whose pick cell holds the class
  year instead of a rank; the parser stops at the first row that
  breaks the 1..N rank sequence.
- thebigboard: TheBigBoard.gg's consensus board, ~320 deep in one
  static table. Per row: board rank AND the average pick across the
  mocks the site tracks, with the mock count; the average lands in
  mock_adp, which implied_pick prefers over the raw rank.
- walter: Walter Football's big board, top 100, one line per player
  ("Name, POS, School") under an explicit rank marker. Its URL
  embeds the draft year (YEAR_TEMPLATES below).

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
    "pfn_board":
        "https://www.profootballnetwork.com/nfl-draft-hq/big-board",
    "cbs":
        "https://www.cbssports.com/nfl/draft/prospect-rankings/",
    "tankathon":
        "https://www.tankathon.com/nfl/big-board",
    "thebigboard":
        "https://www.thebigboard.gg/board",
}
# Single-page boards whose URL embeds the draft year: templates
# with {year} (the upcoming draft's year) and no pagination. The
# board's own page title still decides the stored draft_year, so a
# board the site has not published yet 404s (fail-soft for the week)
# rather than snapshotting under the wrong year.
YEAR_TEMPLATES: Dict[str, str] = {
    "walter":
        "https://walterfootball.com/nfldraftbigboard{year}.php",
}
# Paginated boards: URL templates with {year} (the upcoming draft's
# year) and {page} (1-based). A run walks pages until one contributes
# no new players (an empty page, a wrap back to page 1, or DraftTek's
# past-the-end 404), capped at MAX_PAGES.
PAGE_TEMPLATES: Dict[str, str] = {
    "drafttek":
        "http://www.drafttek.com/{year}-NFL-Draft-Big-Board/"
        "Top-NFL-Draft-Prospects-{year}-Page-{page}.asp",
    "nfldraftbuzz":
        "https://www.nfldraftbuzz.com/positions/ALL/{page}/{year}/"
        "RATING/DESC",
}
MAX_PAGES = {"drafttek": 8, "nfldraftbuzz": 75}
MIN_ROWS = {"sticktothemodel": 300, "pfn_consensus": 50,
            "pfn_board": 200, "drafttek": 300, "nfldraftbuzz": 250,
            "cbs": 150, "tankathon": 150, "thebigboard": 250,
            "walter": 80}
PAUSE_SECONDS = 15
PAGE_PAUSE_SECONDS = 2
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


# Boards list some players without a position: Stick to the Model's
# unclassified tail carries the literal label "NA" (and a missing
# data-pos stores ""). Those rows are real board rows for real
# players, but latest_market's skill-position filter dropped them
# before the matcher ever saw them, so the players priced as
# below-board (2026-12-04 census: Beau Brungard, Jordan Cooke,
# Marquis Willis, Pat McQuaide - exact names on the board, priced
# 262). latest_market admits unassigned rows and lets the matcher
# decide identity; for a given (source, player) a classified row
# always beats an unassigned one, whatever the dates.
UNASSIGNED_POSITIONS = ("NA", "")


def match_key(name: str) -> str:
    """The match-time identity key (market_blend's matcher).

    The pipeline's canonical normalize_name, squashed: accents are
    FOLDED to their base letter ("Estime" with or without the accent
    lands on the same key), punctuation is unified, generational
    suffixes drop, spaced initials collapse. player_key above cannot
    serve here: it DELETES accented letters outright, so the same
    player keys differently on the two sides of the join whenever
    one side carries an accent the other lacks. Stored snapshot rows
    keep player_key (the stored key stays stable); the matcher
    re-derives this key from each row's raw player_name at match
    time, so no stored snapshot is rewritten.
    """
    from .ingestion import normalize_name
    return normalize_name(name or "").replace(" ", "")


# School identity, the December recruiting-matcher standard: the
# same alias table the recruiting attach verifies against, plus the
# placeholder labels boards print when they have no school ("NA",
# "Transfer", "Unaffiliated") counting as UNKNOWN - never as a
# different school, so a placeholder can neither corroborate nor
# contradict a match.
_SCHOOL_ALIASES = {
    "louisiana state": "lsu", "southern california": "usc",
    "mississippi": "ole miss", "texas christian": "tcu",
    "alabama birmingham": "uab", "miami fl": "miami",
    "north carolina state": "nc state", "central florida": "ucf",
    "brigham young": "byu", "southern methodist": "smu",
    "nevada las vegas": "unlv", "texas el paso": "utep",
    "texas san antonio": "utsa", "louisiana lafayette": "louisiana",
    "middle tennessee state": "middle tennessee",
    "florida international": "fiu", "massachusetts": "umass",
    "connecticut": "uconn", "pittsburgh": "pitt",
    "southern mississippi": "southern miss",
    "ul monroe": "louisiana monroe",
    "louisiana monroe": "louisiana monroe",
    "miami oh": "miami ohio",
}
_SCHOOL_UNKNOWN = {"", "na", "n/a", "none", "unknown", "transfer",
                   "unaffiliated", "-"}


def school_key(s: Optional[str]) -> str:
    """Alias-aware school key; "" when the school is unknown or a
    board placeholder."""
    import html as _html
    import unicodedata
    if not s:
        return ""
    k = _html.unescape(str(s)).lower()
    k = unicodedata.normalize("NFKD", k)
    k = "".join(c for c in k if not unicodedata.combining(c))
    k = re.sub(r"[^a-z0-9]+", " ", k).strip()
    k = re.sub(r"\s+", " ", k)
    if k in _SCHOOL_UNKNOWN:
        return ""
    return _SCHOOL_ALIASES.get(k, k)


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


def _pfn_board_payload(html: str) -> List[Dict[str, Any]]:
    """PFN's own big board renders only its top 100 as a table; the
    full board (384) ships as player objects in the page's Next.js
    data payload. Returns those objects ([] when absent)."""
    text = ""
    for chunk in re.findall(
            r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', html):
        try:
            text += json.loads(chunk)
        except ValueError:
            continue
    i = text.find('[{"id":"')
    if i < 0:
        return []
    try:
        arr, _ = json.JSONDecoder().raw_decode(text[i:])
    except ValueError:
        return []
    return [o for o in arr if isinstance(o, dict) and o.get("name")
            and isinstance(o.get("rank"), int)]


def _pfn_board_table_rows(soup) -> List[Dict[str, Any]]:
    """Fallback: the rendered top-100 table, used only if the data
    payload disappears."""
    table = None
    for t in soup.find_all("table"):
        heads = [th.get_text(" ", strip=True) for th in t.find_all("th")]
        if any("Score" in h for h in heads) and \
                any("User ADP" in h for h in heads):
            table = t
            break
    if table is None:
        return []
    heads = [th.get_text(" ", strip=True) for th in table.find_all("th")]

    def col(label: str) -> Optional[int]:
        for i, h in enumerate(heads):
            if h.startswith(label):
                return i
        return None

    i_pos, i_score = col("Pos"), col("Score")
    i_adp = col("User ADP")
    analyst_cols = {o: col(o) for o in ("Cummings", "Infante")}
    rows: List[Dict[str, Any]] = []
    for tr in table.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < len(heads) - 1:
            continue
        m = re.match(r"\d+", tds[0].get_text(strip=True))
        a = tds[1].select_one("a.bb-name") or tds[1].find("a")
        if not m or a is None:
            continue
        name = a.get_text(strip=True)
        school_el = tds[1].select_one("span.max-sm\\:hidden")
        ranks = {}
        for o, i in analyst_cols.items():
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
            "board_rank": int(m.group(0)),
            "proj_round": None,
            "avg_rank": (sum(ranks.values()) / len(ranks)) if ranks else None,
            "mock_adp": _num(tds[i_adp].get_text(strip=True))
            if i_adp is not None else None,
            "n_sources": len(ranks) or None,
            "extra": {
                "analyst_ranks": ranks,
                "score": _num(tds[i_score].get_text(strip=True))
                if i_score is not None else None,
            },
        })
    return rows


def parse_pfn_board(html: str) -> Dict[str, Any]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    rows: List[Dict[str, Any]] = []
    for o in _pfn_board_payload(html):
        ranks = {k: v for k, v in (o.get("ranks") or {}).items()
                 if isinstance(v, (int, float))}
        rows.append({
            "player_key": player_key(o["name"]),
            "player_name": o["name"],
            "position": _norm_pos(o.get("position") or ""),
            "school": o.get("school"),
            "board_rank": int(o["rank"]),
            "proj_round": None,
            "avg_rank": _num(o.get("avg")),
            "mock_adp": _num(o.get("adp")),
            "n_sources": len(ranks) or None,
            "extra": {
                "analyst_ranks": ranks,
                "score": _num(o.get("score")),
                "position_rank": o.get("positionRank"),
                "change": o.get("change"),
            },
        })
    if not rows:
        rows = _pfn_board_table_rows(soup)
    return {"draft_year": _draft_year(soup), "rows": rows}


# DraftTek lists slot receivers as their own position; for the board
# contract (and the market's skill filter) they are wide receivers.
_DRAFTTEK_POS_ALIASES = {"WRS": "WR"}


def parse_drafttek(html: str) -> Dict[str, Any]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    table = None
    for t in soup.find_all("table"):
        heads = [th.get_text(" ", strip=True) for th in t.find_all("th")]
        if any(h.startswith("Prospect") for h in heads) and \
                any(h.startswith("Rank") for h in heads):
            table = t
            break
    if table is None:
        return {"draft_year": _draft_year(soup), "rows": []}
    heads = [th.get_text(" ", strip=True) for th in table.find_all("th")]

    def col(label: str) -> Optional[int]:
        for i, h in enumerate(heads):
            if h.startswith(label):
                return i
        return None

    i_rank, i_name, i_school, i_pos = (col("Rank"), col("Prospect"),
                                       col("College"), col("Pos"))
    i_cng, i_ht, i_wt, i_cls = (col("CNG"), col("Ht"), col("Wt"),
                                col("Cls"))
    if None in (i_rank, i_name, i_school, i_pos):
        return {"draft_year": _draft_year(soup), "rows": []}
    rows: List[Dict[str, Any]] = []
    for tr in table.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) <= max(i_rank, i_name, i_school, i_pos):
            continue
        rank = _num(tds[i_rank].get_text(strip=True))
        name = tds[i_name].get_text(" ", strip=True)
        if rank is None or not name:
            continue
        pos = tds[i_pos].get_text(strip=True).upper()
        pos = _DRAFTTEK_POS_ALIASES.get(pos, pos)
        rows.append({
            "player_key": player_key(name),
            "player_name": name,
            "position": _norm_pos(pos),
            "school": tds[i_school].get_text(" ", strip=True) or None,
            "board_rank": int(rank),
            "proj_round": None,
            "avg_rank": None,
            "mock_adp": None,
            "n_sources": None,
            "extra": {
                "change": tds[i_cng].get_text(strip=True)
                if i_cng is not None else None,
                "ht": tds[i_ht].get_text(strip=True)
                if i_ht is not None else None,
                "wt": tds[i_wt].get_text(strip=True)
                if i_wt is not None else None,
                "class": tds[i_cls].get_text(strip=True)
                if i_cls is not None else None,
            },
        })
    return {"draft_year": _draft_year(soup), "rows": rows}


_NDB_POS_TEXT = re.compile(r"^[A-Z]{1,5}(/[A-Z]{1,5})?$")


def parse_nfldraftbuzz(html: str) -> Dict[str, Any]:
    """NFL Draft Buzz board pages: 12 rows per page in the site's own
    rating order. The header row lists Pos before H/W/S but the body
    cells come in the opposite order, so columns are anchored on cell
    content, not header position: the rank is the first cell, the
    player/team cells carry the name spans and the mascot image, the
    position is the only bare position-shaped cell, and the row ends
    AVG POS RANK | AVG OVR RANK | Rating | Summary."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    table = None
    for t in soup.find_all("table"):
        heads = [th.get_text(" ", strip=True).upper()
                 for th in t.find_all("th")]
        if "AVG OVR RANK" in heads:
            table = t
            break
    year = _draft_year(soup)
    if not year and soup.title:
        m = re.search(r"NFL\s+DRAFT\s+(20\d\d)",
                      soup.title.get_text(), re.I)
        year = int(m.group(1)) if m else None
    if table is None:
        return {"draft_year": year, "rows": []}
    rows: List[Dict[str, Any]] = []
    for tr in table.find_all("tr"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) < 8:
            continue
        rank = _num(tds[0].get_text(strip=True))
        if rank is None:
            continue
        cell = next((td for td in tds
                     if td.select_one("span.firstName")), None)
        if cell is None:
            continue
        first = cell.select_one("span.firstName")
        last = cell.select_one("span.lastName")
        name = ((first.get_text(" ", strip=True) if first else "") + " "
                + (last.get_text(" ", strip=True) if last else "")).strip()
        school = None
        pos = ""
        for td in tds:
            img = td.find("img")
            if img is not None and "Mascot" in (img.get("alt") or ""):
                school = re.sub(r"\s+", " ",
                                re.sub(r"\s*Mascot\s*$", "",
                                       img["alt"])).strip() or None
            txt = td.get_text(strip=True)
            if not pos and td is not cell and _NDB_POS_TEXT.match(txt):
                pos = txt
        if not name:
            pimg = cell.find("img")
            if pimg is not None and pimg.get("alt"):
                name = pimg["alt"].split(" Thumbnail")[0]
                if school and name.endswith(" " + school):
                    name = name[: -len(school)].strip()
        if not name:
            continue
        rating_txt = tds[-2].get_text(" ", strip=True)
        rows.append({
            "player_key": player_key(name),
            "player_name": name,
            "position": _norm_pos(pos),
            "school": school,
            "board_rank": int(rank),
            "proj_round": None,
            "avg_rank": _num(tds[-3].get_text(strip=True)),
            "mock_adp": None,
            "n_sources": None,
            "extra": {
                "rating": _num(rating_txt.split()[0]) if rating_txt else None,
                "avg_pos_rank": _num(tds[-4].get_text(strip=True)),
            },
        })
    return {"draft_year": year, "rows": rows}


def parse_cbs(html: str) -> Dict[str, Any]:
    """CBS Sports prospect rankings: one table whose player rows
    carry a span.PlayerName and a td.cell-rank, interleaved with
    per-player analysis rows the parser skips. The td.cell-stats
    cells run Year | Pos | Pos Rk | HT, with the weight in the cell
    after them. The title names the year after "Rankings", not
    before "NFL Draft", so the year has its own pattern."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    year = _draft_year(soup)
    if not year and soup.title:
        m = re.search(r"Rankings\s+(20\d\d)", soup.title.get_text())
        year = int(m.group(1)) if m else None
    rows: List[Dict[str, Any]] = []
    for tr in soup.find_all("tr"):
        name_el = tr.select_one("span.PlayerName")
        rank_el = tr.select_one("td.cell-rank")
        if name_el is None or rank_el is None:
            continue
        rank = _num(rank_el.get_text(strip=True))
        if rank is None:
            continue
        name = name_el.get_text(" ", strip=True)
        school_el = tr.select_one("td.cell-school")
        stats = tr.select("td.cell-stats")
        pos = stats[1].get_text(strip=True) if len(stats) > 1 else ""
        tds = tr.find_all("td")
        rows.append({
            "player_key": player_key(name),
            "player_name": name,
            "position": _norm_pos(pos),
            "school": school_el.get_text(" ", strip=True)
            if school_el else None,
            "board_rank": int(rank),
            "proj_round": None,
            "avg_rank": None,
            "mock_adp": None,
            "n_sources": None,
            "extra": {
                "class": stats[0].get_text(strip=True)
                if stats else None,
                "pos_rank": _num(stats[2].get_text(strip=True))
                if len(stats) > 2 else None,
                "ht": stats[3].get_text(strip=True)
                if len(stats) > 3 else None,
                "wt_lb": _num(tds[7].get_text(strip=True))
                if len(tds) > 7 else None,
            },
        })
    return {"draft_year": year, "rows": rows}


def parse_tankathon(html: str) -> Dict[str, Any]:
    """Tankathon big board: mock-row blocks inside #big-board,
    numbered 1..N by the pick-number cell. The container's tail
    switches to future-class watch lists whose pick cell holds the
    class year (2028, 2029) instead of a rank, so parsing stops at
    the first row that breaks the rank sequence; a board that comes
    back short trips the MIN_ROWS floor like any layout change."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    rows: List[Dict[str, Any]] = []
    board = soup.select_one("#big-board")
    if board is None:
        return {"draft_year": _draft_year(soup), "rows": rows}
    for div in board.select("div.mock-row"):
        pick_el = div.select_one("div.mock-row-pick-number")
        name_el = div.select_one("div.mock-row-name")
        if pick_el is None or name_el is None:
            break
        rank = _num(pick_el.get_text(strip=True))
        if rank is None or int(rank) != len(rows) + 1:
            break
        name = name_el.get_text(" ", strip=True)
        pos, school = "", None
        sp = div.select_one("div.mock-row-school-position")
        if sp is not None:
            parts = [p.strip()
                     for p in sp.get_text(strip=True).split("|")]
            if parts:
                pos = parts[0]
            if len(parts) > 1 and parts[1]:
                school = parts[1]
        if not pos:
            pos = div.get("data-pos", "")
        if not school:
            img = div.select_one("div.mock-row-logo img")
            school = (img.get("alt") or None) if img is not None else None
        ht = wt = None
        hw = div.select_one("div.mock-row-measurements div.height-weight")
        if hw is not None:
            vals = hw.find_all("div", recursive=False)
            if vals:
                ht = vals[0].get_text(" ", strip=True) or None
            if len(vals) > 1:
                tokens = vals[1].get_text(" ", strip=True).split()
                wt = _num(tokens[0]) if tokens else None
        rows.append({
            "player_key": player_key(name),
            "player_name": name,
            "position": _norm_pos(pos),
            "school": school,
            "board_rank": int(rank),
            "proj_round": None,
            "avg_rank": None,
            "mock_adp": None,
            "n_sources": None,
            "extra": {"ht": ht, "wt_lb": wt},
        })
    return {"draft_year": _draft_year(soup), "rows": rows}


def parse_thebigboard(html: str) -> Dict[str, Any]:
    """TheBigBoard.gg consensus board: one static table with Rank |
    Player | Pos | School | Mock avg pick | Mocks columns. The mock
    average is the site's headline number and lands in mock_adp
    (implied_pick prefers it); the mock count rides in n_sources.
    The title leads with the year ("2027 NFL Big Board"), so the
    year pattern differs from _draft_year's."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    year = _draft_year(soup)
    if not year and soup.title:
        m = re.search(r"(20\d\d)\s+NFL", soup.title.get_text())
        year = int(m.group(1)) if m else None
    table = None
    for t in soup.find_all("table"):
        heads = [th.get_text(" ", strip=True) for th in t.find_all("th")]
        if "Mock avg pick" in heads and "Rank" in heads:
            table = t
            break
    if table is None:
        return {"draft_year": year, "rows": []}
    heads = [th.get_text(" ", strip=True) for th in table.find_all("th")]

    def col(label: str) -> Optional[int]:
        return heads.index(label) if label in heads else None

    i_rank, i_name, i_pos = col("Rank"), col("Player"), col("Pos")
    i_school, i_avg, i_mocks = (col("School"), col("Mock avg pick"),
                                col("Mocks"))
    if None in (i_rank, i_name, i_pos, i_avg):
        return {"draft_year": year, "rows": []}
    rows: List[Dict[str, Any]] = []
    for tr in table.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) <= max(i_rank, i_name, i_pos, i_avg):
            continue
        m = re.search(r"\d+", tds[i_rank].get_text(strip=True))
        a = tds[i_name].find("a")
        name = (a.get_text(" ", strip=True) if a is not None
                else tds[i_name].get_text(" ", strip=True))
        if not m or not name:
            continue
        mocks = _num(tds[i_mocks].get_text(strip=True)) \
            if i_mocks is not None and i_mocks < len(tds) else None
        rows.append({
            "player_key": player_key(name),
            "player_name": name,
            "position": _norm_pos(tds[i_pos].get_text(strip=True)),
            "school": tds[i_school].get_text(" ", strip=True) or None
            if i_school is not None and i_school < len(tds) else None,
            "board_rank": int(m.group(0)),
            "proj_round": None,
            "avg_rank": None,
            "mock_adp": _num(tds[i_avg].get_text(strip=True)),
            "n_sources": int(mocks) if mocks else None,
            "extra": {"mocks": int(mocks) if mocks else None},
        })
    return {"draft_year": year, "rows": rows}


def parse_walter(html: str) -> Dict[str, Any]:
    """Walter Football big board: one div.divPlayerRanking per
    player (plus a few section-header divs that carry no rank and
    are skipped). The first cell is the explicit "N." rank marker;
    the second cell's bold line reads "Name, POS, School." """
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    rows: List[Dict[str, Any]] = []
    for div in soup.select("div.divPlayerRanking"):
        cells = div.select("div.cellDiv")
        if len(cells) < 2:
            continue
        m = re.match(r"\s*(\d+)\s*\.", cells[0].get_text())
        b = cells[1].find("b")
        if not m or b is None:
            continue
        text = re.sub(r"\s+", " ", b.get_text()).strip().rstrip(".")
        parts = [p.strip() for p in text.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        rows.append({
            "player_key": player_key(parts[0]),
            "player_name": parts[0],
            "position": _norm_pos(parts[1]),
            "school": ", ".join(parts[2:]) or None,
            "board_rank": int(m.group(1)),
            "proj_round": None,
            "avg_rank": None,
            "mock_adp": None,
            "n_sources": None,
            "extra": {},
        })
    return {"draft_year": _draft_year(soup), "rows": rows}


PARSERS: Dict[str, Callable[[str], Dict[str, Any]]] = {
    "sticktothemodel": parse_sticktothemodel,
    "pfn_consensus": parse_pfn_consensus,
    "pfn_board": parse_pfn_board,
    "drafttek": parse_drafttek,
    "nfldraftbuzz": parse_nfldraftbuzz,
    "cbs": parse_cbs,
    "tankathon": parse_tankathon,
    "thebigboard": parse_thebigboard,
    "walter": parse_walter,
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


def _upcoming_draft_year(today: Optional[date] = None) -> int:
    """The class the boards are ranking: the next April's draft.
    In-season boards for it run from May through the draft itself."""
    t = today or date.today()
    return t.year + 1 if t.month >= 5 else t.year


def _fetch_board_pages(source: str, fetch: Callable[[str], str],
                       pause: float = PAGE_PAUSE_SECONDS
                       ) -> List[Dict[str, Any]]:
    """Fetch and parse every page of a paginated board. Stops at the
    first page that contributes no new players (an empty page, a wrap
    back to page 1) or at a past-the-end 404 (DraftTek); any other
    fetch error aborts the source rather than storing a board that
    was silently truncated mid-way."""
    template = PAGE_TEMPLATES[source]
    year = _upcoming_draft_year()
    pages: List[Dict[str, Any]] = []
    seen = set()
    for page in range(1, MAX_PAGES[source] + 1):
        if page > 1 and pause:
            time.sleep(pause)
        try:
            html = fetch(template.format(year=year, page=page))
        except Exception as e:
            resp = getattr(e, "response", None)
            if page > 1 and getattr(resp, "status_code", None) == 404:
                break
            raise
        if page == 1 and "Just a moment" in html and \
                "challenges.cloudflare" in html:
            raise BoardLayoutError(
                f"{source}: the site answered with a bot-challenge "
                "page (Cloudflare), not the board")
        parsed = PARSERS[source](html)
        fresh = [r for r in parsed["rows"]
                 if r["player_key"] not in seen]
        if not fresh:
            break
        seen.update(r["player_key"] for r in fresh)
        pages.append(parsed)
    return pages


def snapshot_source(source: str, html: Optional[str] = None,
                    fetch: Callable[[str], str] = fetch_html,
                    pause: float = PAGE_PAUSE_SECONDS
                    ) -> Dict[str, Any]:
    if html is not None:
        pages = [PARSERS[source](html)]
    elif source in PAGE_TEMPLATES:
        pages = _fetch_board_pages(source, fetch, pause)
    elif source in YEAR_TEMPLATES:
        url = YEAR_TEMPLATES[source].format(year=_upcoming_draft_year())
        pages = [PARSERS[source](fetch(url))]
    else:
        pages = [PARSERS[source](fetch(SOURCES[source]))]
    rows = [r for p in pages for r in p["rows"]]
    draft_year = next((p["draft_year"] for p in pages
                       if p.get("draft_year")), None)
    n = len(rows)
    if n < MIN_ROWS[source]:
        raise BoardLayoutError(
            f"{source}: parsed {n} rows (floor {MIN_ROWS[source]}); "
            "the page layout probably changed")
    if not draft_year:
        raise BoardLayoutError(f"{source}: no draft year in the page title")
    # One row per player: a name listed twice keeps the better rank.
    seen: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        k = r["player_key"]
        if k and (k not in seen or r["board_rank"] < seen[k]["board_rank"]):
            seen[k] = r
    return {"draft_year": draft_year,
            "rows": sorted(seen.values(), key=lambda r: r["board_rank"])}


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
    names = sources or (list(SOURCES) + list(PAGE_TEMPLATES)
                        + list(YEAR_TEMPLATES))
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
    into the market blend.

    Rows with an unassigned position (UNASSIGNED_POSITIONS - a board
    that lists the player without classifying him) are admitted too:
    the read filter cannot tell an unclassified skill player from an
    unclassified lineman, so identity is the matcher's call, not the
    filter's. For a given (source, player_key) a classified row beats
    an unassigned one regardless of date, so admitting the tail never
    displaces a classified read."""
    from dashboard_services.db import get_conn
    sql = """
        SELECT DISTINCT ON (source, player_key)
               source, player_key, player_name, position, school,
               board_rank, proj_round, avg_rank, mock_adp, n_sources,
               snapshot_date
        FROM prospect_board_snapshots
        WHERE draft_year = %s
          AND (position = ANY(%s) OR position IS NULL
               OR UPPER(position) = ANY(%s))
          AND snapshot_date >= CURRENT_DATE - %s::int
        ORDER BY source, player_key,
                 CASE WHEN position IS NULL
                        OR UPPER(position) = ANY(%s) THEN 1 ELSE 0 END,
                 snapshot_date DESC
    """
    out: Dict[str, Dict] = {}
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (draft_year, list(positions),
                              list(UNASSIGNED_POSITIONS),
                              int(max_age_days),
                              list(UNASSIGNED_POSITIONS)))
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
