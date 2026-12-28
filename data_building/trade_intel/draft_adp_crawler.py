"""
Draft ADP crawler for the Trade Intelligence Engine.

For every dynasty (league_type 2) and true-redraft (league_type 0) league in
trade_intel_leagues, fetches completed drafts from the Sleeper API and stores the
raw pick data.  After each batch the aggregated ADP table (draft_adp) is
recomputed via per-segment SQL upserts so callers always get up-to-date
numbers.

Classification (depends on Sleeper league type - a redraft full draft looks like
a dynasty startup by round count):
  - dynasty (type 2): rounds >= 10 -> 'startup', rounds 1-5 -> 'rookie'
  - redraft (type 0): rounds >= 10 -> 'redraft'
  - keeper (type 1) is NOT crawled: kept rosters skew its draft toward rookies,
    so it does not represent redraft ADP.
  Ambiguous drafts (6-9 rounds, or short drafts in redraft leagues) are skipped.

Idempotent: draft_adp_drafts.draft_id is a PRIMARY KEY, so re-running never
double-counts picks.  Leagues are stamped with last_draft_adp_crawled_at so
the daily run only re-checks leagues whose stamp is older than RECRAWL_DAYS.
Selection ("both" mode) runs three capped lanes -- a short-cycle fresh lane
for current-season leagues with no stored draft yet, never-crawled leagues,
and a stale-stamp lane ordered OLDEST stamp first -- see _leagues_to_crawl.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Optional

def get_conn():
    """Lazy DB handle so importing this module (e.g. for the pure unit tests,
    which have no psycopg) doesn't pull in the driver until a query runs."""
    from dashboard_services.db import get_conn as _get_conn
    return _get_conn()


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

SLEEPER_BASE = "https://api.sleeper.app/v1"

# HTTP session is built lazily (and `requests`/urllib3 imported only then) so
# importing this module for the pure unit tests doesn't require those packages.
#
# One session PER THREAD: requests.Session is not documented thread-safe,
# and _get is already called concurrently - run_draft_adp_crawl fans leagues
# out over a 10-worker pool, and the Draft DB backfill does the same. The
# old single global also raced its own lazy build (two threads could build
# and overwrite it simultaneously). Thread-local storage keeps each
# thread's session private while _get's behavior (retry adapter, 429
# sleep-and-retry-once, None on failure) is unchanged.
_THREAD_SESSION = threading.local()


def _session():
    s = getattr(_THREAD_SESSION, "session", None)
    if s is None:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        s = requests.Session()
        retry = Retry(total=3, backoff_factor=1,
                      status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=retry)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        s.headers.update({"User-Agent": "fantasy-draft-adp/1.0"})
        _THREAD_SESSION.session = s
    return s


_RATE_LIMIT_BACKOFF = 60  # seconds to wait on 429

# How many days before we re-check a league's draft list for new drafts
RECRAWL_DAYS = 30

# Fresh lane ("both" mode): a current-season league that has been crawled
# but has not yielded a stored draft yet is re-checked on this short cycle,
# so a draft completed just after its last crawl is picked up within days
# instead of waiting for the flat RECRAWL_DAYS rotation. Next-season
# leagues (season > current) stay on the short cycle even after a draft
# is stored: that pool is tiny (311 leagues in Dec 2026) and it is where
# offseason startups live -- a December startup for next year must not
# fall back to the 30-day rotation. Lane shares of the "both" batch:
# fresh / new / existing (the remainder).
FRESH_RECRAWL_DAYS = 3
_BOTH_FRESH_SHARE = 0.20
_BOTH_NEW_SHARE = 0.50


def _get(path: str) -> list | dict | None:
    url = f"{SLEEPER_BASE}{path}"
    session = _session()
    try:
        resp = session.get(url, timeout=10)
        if resp.status_code == 429:
            logger.warning("[draft_adp] Rate limited - sleeping %ds", _RATE_LIMIT_BACKOFF)
            time.sleep(_RATE_LIMIT_BACKOFF)
            resp = session.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        logger.debug("[draft_adp] %s failed: %s", path, exc)
        return None


def _classify_draft(draft_meta: dict, league_type: int = 2) -> Optional[str]:
    """Return the draft_type, or None for ambiguous/unknown drafts.

    Classification depends on the Sleeper league type (settings.type: 0=redraft,
    1=keeper, 2=dynasty) because a full draft looks identical by round count
    across formats:
      - dynasty (2): rounds >= 10 -> 'startup', 1-5 -> 'rookie'.
      - redraft (0): a full-roster draft (rounds >= 10) is a 'redraft' board.
      - keeper (1): NOT usable as redraft ADP — most veterans are kept, so the
        draft pool is rookies + replacements and a top rookie goes ~1.01, which
        badly skews "redraft" ADP. Skipped entirely.
    Short drafts on the redraft axis are ambiguous and skipped.
    """
    rounds = (draft_meta.get("settings") or {}).get("rounds") or 0
    try:
        rounds = int(rounds)
    except (TypeError, ValueError):
        return None
    if league_type == 2:          # dynasty
        if rounds >= 10:
            return "startup"
        if 1 <= rounds <= 5:
            return "rookie"
        return None
    if league_type == 0:          # true redraft (no keepers)
        if rounds >= 10:
            return "redraft"
        return None
    # Keeper (1) or unknown: their drafts don't represent redraft ADP.
    return None


def _draft_started_at(draft_meta: dict) -> Optional[datetime]:
    """Parse Sleeper draft timing into a UTC datetime, or None.

    Prefer ``start_time`` (when the draft began), then ``last_picked`` (when it
    finished), then ``created``. Sleeper usually sends epoch milliseconds; values
    that look like seconds are accepted too. Used for Live ADP windows so a
    historical backfill does not stamp old drafts as "today" via crawled_at.
    """
    for key in ("start_time", "last_picked", "created"):
        raw = (draft_meta or {}).get(key)
        if raw is None or raw == "":
            continue
        try:
            ts = float(raw)
        except (TypeError, ValueError):
            continue
        if ts <= 0:
            continue
        # Heuristic: < 1e12 is seconds, else milliseconds.
        if ts < 1e12:
            ts *= 1000.0
        try:
            return datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).replace(tzinfo=None)
        except (OverflowError, OSError, ValueError):
            continue
    return None


_LEAGUE_FORMAT_BY_TYPE = {0: "redraft", 1: "keeper", 2: "dynasty"}

_SCORING_NORMALIZE = {
    "ppr": "ppr", "full_ppr": "ppr", "1ppr": "ppr",
    "half": "half", "half_ppr": "half", "halfppr": "half", "0.5ppr": "half",
    "std": "std", "standard": "std", "non_ppr": "std", "nonppr": "std",
}


def _normalize_scoring(raw) -> Optional[str]:
    if raw is None:
        return None
    return _SCORING_NORMALIZE.get(str(raw).strip().lower().replace(" ", "_"))


def _scoring_from_settings(settings: dict) -> Optional[str]:
    """Classify from Sleeper scoring_settings.rec the way
    league_discovery._classify_scoring does for trade_intel_leagues."""
    scoring_settings = (settings or {}).get("scoring_settings") or {}
    if "rec" not in scoring_settings:
        return None  # no evidence in the payload; never guess a scoring type
    try:
        rec = float(scoring_settings.get("rec") or 0)
    except (TypeError, ValueError):
        return None
    if rec >= 1.0:
        return "ppr"
    if rec >= 0.5:
        return "half"
    return "std"


def _roster_names(users, rosters) -> dict:
    """roster_id (str) -> team/owner display name.

    Same precedence as dashboard_services.players.build_roster_map:
    the ROSTER's own metadata team_name first (that is where Sleeper
    team names live), then the owner's user-metadata team_name, then
    display name, then username. Rosters whose owner cannot be
    resolved are omitted (never guessed).
    """
    by_user: dict[str, str] = {}
    for u in users or []:
        uid = str(u.get("user_id") or "")
        if not uid:
            continue
        meta = u.get("metadata") or {}
        name = (meta.get("team_name") or u.get("display_name")
                or u.get("username") or "")
        if name:
            by_user[uid] = str(name)
    out: dict[str, str] = {}
    for r in rosters or []:
        rid = r.get("roster_id")
        owner = str(r.get("owner_id") or "")
        if rid is None:
            continue
        rmeta = r.get("metadata") or {}
        name = rmeta.get("team_name") or by_user.get(owner) or ""
        if name:
            out[str(rid)] = str(name)
    return out


def extract_draft_metadata(draft: dict, league: Optional[dict] = None,
                           users=None, rosters=None,
                           league_type: Optional[int] = None) -> dict:
    """Draft Database metadata for one Sleeper draft (migration 056).

    Pure function over the payloads the crawler already fetches. Every
    field the payloads do not honestly support comes back None:
      - league_format comes from the league's settings.type (or the
        crawl's league_type argument, which is read from that same
        setting upstream); a keeper league the ADP crawl skips never
        reaches storage, so no format is ever inferred from rounds.
      - scoring_type comes from draft metadata.scoring_type when
        Sleeper sends one, else the league's scoring_settings; the
        draft's own settings carry no scoring_settings on Sleeper.
    """
    draft = draft or {}
    league = league or {}
    meta = draft.get("metadata") or {}
    if league_type is None:
        try:
            league_type = int((league.get("settings") or {}).get("type"))
        except (TypeError, ValueError):
            league_type = None
    scoring = _normalize_scoring(meta.get("scoring_type"))
    if scoring is None:
        scoring = _scoring_from_settings(league.get("settings") or {})
    slot_map = draft.get("slot_to_roster_id") or {}
    return {
        "league_name": (league.get("name") or None),
        "scoring_type": scoring,
        "league_format": _LEAGUE_FORMAT_BY_TYPE.get(league_type),
        "slot_to_roster_id": (
            {str(k): str(v) for k, v in slot_map.items()} if slot_map else None
        ),
        "draft_order_type": (str(draft.get("type")).strip().lower()
                             if draft.get("type") else None),
        "roster_names": _roster_names(users, rosters) or None,
        # roster_id -> Sleeper owner user_id. Powers the Draft Database
        # board's YOU rule (a viewer is marked only on a slot they own).
        "roster_owners": (
            {str(r["roster_id"]): str(r["owner_id"]) for r in (rosters or [])
             if r.get("roster_id") is not None and r.get("owner_id")}
            or None
        ),
    }


# Segments with fewer drafts than this grade leave-one-out (Batch 3,
# 2026-12-23; the Dec 2 phase-0 ruling, finally implemented): below it, the
# graded draft is a large enough share of its own segment that including it
# measurably grades the draft against itself.
LOO_SEGMENT_MAX_DRAFTS = 200


def _segment_adp_map(conn, d, pick_player_ids) -> dict:
    """{player_id: avg_pick} for the draft's segment.

    Fast path: the draft_adp aggregate table, which compute_adp()
    rebuilds from the same picks after every crawl batch, read with one
    indexed lookup. The grading backfill runs this per draft (~130k
    drafts); recomputing the segment aggregate from draft_adp_picks
    every time was its bottleneck, because the scan outgrows the pooled
    60s statement_timeout under load and dies as QueryCanceled.

    Leave-one-out (Batch 3): when the segment holds fewer than
    LOO_SEGMENT_MAX_DRAFTS drafts, the map is recomputed from the raw
    picks EXCLUDING this draft (``dd.draft_id <> this draft``). That is
    exact leave-one-out, not an approximation: it recomputes the mean
    from draft_adp_picks with this draft's picks removed, rather than
    trying to subtract this draft's contribution from the aggregate
    (draft_adp stores no per-player pick SUM, so an aggregate-only
    subtraction could not recover the exact mean anyway). The scan is
    bounded by the <200-draft segment size. If the LOO recompute comes
    back empty (e.g. this draft is the segment's only draft), grading
    falls through to the normal aggregate/fallback path below.

    Fallback: when the aggregate has no rows for the segment, or none
    of the draft's own players appear in it (a draft crawled since the
    last compute_adp run), recompute from the raw picks exactly as
    before, with the raised statement_timeout compute_adp uses for its
    own full-table pass.
    """
    segment = (d["draft_type"], d["season"], bool(d["is_superflex"]),
               int(d["num_teams"] or 12))
    draft_id = d.get("draft_id") if hasattr(d, "get") else None
    if draft_id:
        cnt = conn.execute(
            "SELECT COUNT(*) AS n FROM draft_adp_drafts "
            "WHERE draft_type = %s AND season = %s "
            "  AND COALESCE(is_superflex, FALSE) = %s "
            "  AND COALESCE(num_teams, 12) = %s",
            segment,
        ).fetchone()
        n_drafts = int(cnt["n"]) if cnt and cnt.get("n") is not None else 0
        if 0 < n_drafts < LOO_SEGMENT_MAX_DRAFTS:
            conn.execute("SET LOCAL statement_timeout = '10min'")
            rows = conn.execute(
                "SELECT p.player_id, AVG(p.pick_no) AS avg_pick "
                "FROM draft_adp_picks p "
                "JOIN draft_adp_drafts dd ON dd.draft_id = p.draft_id "
                "WHERE dd.draft_type = %s AND dd.season = %s "
                "  AND COALESCE(dd.is_superflex, FALSE) = %s "
                "  AND COALESCE(dd.num_teams, 12) = %s "
                "  AND dd.draft_id <> %s "
                "GROUP BY p.player_id",
                segment + (str(draft_id),),
            ).fetchall()
            loo_map = {str(r["player_id"]): float(r["avg_pick"]) for r in rows}
            if loo_map:
                return loo_map
    rows = conn.execute(
        "SELECT player_id, avg_pick FROM draft_adp "
        "WHERE draft_type = %s AND season = %s "
        "  AND is_superflex = %s AND num_teams = %s",
        segment,
    ).fetchall()
    adp_map = {str(r["player_id"]): float(r["avg_pick"]) for r in rows}
    if adp_map and any(str(pid) in adp_map for pid in pick_player_ids):
        return adp_map
    conn.execute("SET LOCAL statement_timeout = '10min'")
    rows = conn.execute(
        "SELECT p.player_id, AVG(p.pick_no) AS avg_pick "
        "FROM draft_adp_picks p "
        "JOIN draft_adp_drafts dd ON dd.draft_id = p.draft_id "
        "WHERE dd.draft_type = %s AND dd.season = %s "
        "  AND COALESCE(dd.is_superflex, FALSE) = %s "
        "  AND COALESCE(dd.num_teams, 12) = %s "
        "GROUP BY p.player_id",
        segment,
    ).fetchall()
    return {str(r["player_id"]): float(r["avg_pick"]) for r in rows}


def _segment_adp_stats(conn, d, pick_player_ids) -> dict:
    """{player_id: {"mean", "std", "sample_size"}} for the draft's segment.

    Same two sources as _segment_adp_map (the draft_adp aggregate first,
    a raw-picks recompute as fallback), but carrying the std and sample
    size the aggregate already computes. Used only by the draft-era
    snapshot writer (utils/draft_snapshot); grading itself still reads
    the mean-only map above, unchanged.
    """
    segment = (d["draft_type"], d["season"], bool(d["is_superflex"]),
               int(d["num_teams"] or 12))
    rows = conn.execute(
        "SELECT player_id, avg_pick, std_pick, sample_size FROM draft_adp "
        "WHERE draft_type = %s AND season = %s "
        "  AND is_superflex = %s AND num_teams = %s",
        segment,
    ).fetchall()
    stats = {
        str(r["player_id"]): {
            "mean": float(r["avg_pick"]) if r["avg_pick"] is not None else None,
            "std": float(r["std_pick"]) if r.get("std_pick") is not None else None,
            "sample_size": (int(r["sample_size"])
                            if r.get("sample_size") is not None else None),
        } for r in rows
    }
    if stats and any(str(pid) in stats for pid in pick_player_ids):
        return stats
    conn.execute("SET LOCAL statement_timeout = '10min'")
    rows = conn.execute(
        "SELECT p.player_id, AVG(p.pick_no) AS avg_pick, "
        "STDDEV(p.pick_no) AS std_pick, COUNT(*) AS sample_size "
        "FROM draft_adp_picks p "
        "JOIN draft_adp_drafts dd ON dd.draft_id = p.draft_id "
        "WHERE dd.draft_type = %s AND dd.season = %s "
        "  AND COALESCE(dd.is_superflex, FALSE) = %s "
        "  AND COALESCE(dd.num_teams, 12) = %s "
        "GROUP BY p.player_id",
        segment,
    ).fetchall()
    return {
        str(r["player_id"]): {
            "mean": float(r["avg_pick"]) if r["avg_pick"] is not None else None,
            "std": float(r["std_pick"]) if r.get("std_pick") is not None else None,
            "sample_size": (int(r["sample_size"])
                            if r.get("sample_size") is not None else None),
        } for r in rows
    }


def _store_draft_era_snapshot(conn, d, pick_rows, model_values,
                              positions=None) -> None:
    """Freeze the inputs this grading pass resolved, first-write-wins.

    Writes one draft_era_snapshots row per drafted player for the
    draft's segment (migration 090): segment ADP mean/std/n from the
    same aggregate the grade used, and the model value from the
    player_values rows already read above. Projected PPG and tier are
    NOT resolved on this path (projected PPG comes from
    utils/projections.resolve_projected_ppg, which the crawler does not
    call; the weekly-metrics PPG read here is realised production, not
    a projection) -- they are stored NULL rather than fetched or
    backfilled from a different signal. Never raises: a snapshot
    failure must not fail grading.
    """
    try:
        from utils.draft_snapshot import build_snapshot_rows, write_snapshot_rows

        pids = [r["player_id"] for r in pick_rows]
        adp_stats = _segment_adp_stats(conn, d, pids)
        # BR tag freeze: only for redraft segments of the live
        # edition's own season (v1 scope). The edition is frozen, so
        # the tag captured here is the tag that was live at pick time
        # for any draft held while the edition is live; segments of
        # other seasons or formats capture nothing (NULL, never a
        # retroactive tag).
        br_tags = {}
        if str(d["draft_type"] or "") == "redraft":
            try:
                from dashboard_services import br_tags as _br_tags
                br_tags = _br_tags.edition_tag_map_for_season(
                    int(d["season"]))
            except Exception:
                br_tags = {}
        rows = build_snapshot_rows(
            season=d["season"],
            draft_type=str(d["draft_type"] or ""),
            is_superflex=bool(d["is_superflex"]),
            num_teams=int(d["num_teams"] or 12),
            player_ids=pids,
            adp_stats=adp_stats,
            model_values=model_values,
            positions=positions,
            br_tags=br_tags,
        )
        write_snapshot_rows(conn, rows)
    except Exception:
        logger.warning("[draft_adp] era snapshot failed for %s",
                       d.get("draft_id"), exc_info=True)


def compute_and_store_grade_summary(conn, draft_id: str) -> Optional[dict]:
    """Build + persist the grade summary for a stored draft.

    ADP map: the draft's segment aggregate from the draft_adp table
    (see _segment_adp_map; it falls back to a recompute from
    draft_adp_picks, so a fresh draft grades even before the batch
    aggregate runs). Since GRADE_SUMMARY_VERSION 8 the map is priced
    on the windowed basis first (adp_service.grading_adp_for_draft:
    same-segment drafts held in the 90 days before this draft -- on
    the NEXT season's segment for an offseason startup, which is
    drafting into that market) when that window is thick enough, and
    the team count is the draft's
    own derived count (derive_num_teams), written back to the row
    when the league record's value was wrong.
    Performance PPG: player_weekly_metrics.ppr_pts for the draft season
    (PPR basis; the per-league recap endpoint re-scores with the
    league's own settings, the corpus stores the site's canonical PPR
    weekly line). Positions come from player_values when present.
    Dynasty values also come from player_values (the format's
    calibrated-or-raw value column, the same expression
    dashboard_services/adp_service.py uses) and feed the startup
    composite team grade in build_grade_summary; they are CURRENT
    values, not a draft-era snapshot (that snapshot store is Batch 2's
    work) -- the summary's basis field records when they were used.
    Never raises: grading is an enhancement, not a crawl gate.
    """
    try:
        from utils.draft_db_grades import build_grade_summary, derive_num_teams

        d = conn.execute(
            "SELECT draft_id, season, draft_type, num_teams, is_superflex, "
            "roster_names, slot_to_roster_id, draft_started_at, crawled_at "
            "FROM draft_adp_drafts WHERE draft_id = %s",
            (draft_id,),
        ).fetchone()
        if not d:
            return None
        picks = conn.execute(
            "SELECT player_id, pick_no, round, roster_id "
            "FROM draft_adp_picks WHERE draft_id = %s ORDER BY pick_no",
            (draft_id,),
        ).fetchall()
        if not picks:
            return None
        roster_names = d.get("roster_names") or {}
        if isinstance(roster_names, str):
            import json as _json
            try:
                roster_names = _json.loads(roster_names)
            except Exception:
                roster_names = {}
        pick_rows = [{
            "player_id": str(p["player_id"]),
            "pick_no": p["pick_no"],
            "round": p["round"],
            "roster_id": p["roster_id"],
            "team": (roster_names or {}).get(str(p["roster_id"]) or "") or "",
        } for p in picks]

        # True team count from the draft itself (slot map / picks per
        # round), overriding the league record's value when they
        # disagree: the segment, the reach bands and the stored row
        # all key on it, and a wrong stored count grades the draft
        # against the wrong segment by raw pick number (a 14-team
        # draft stored as 10 produced 94 F's on one board). The
        # corrected count is written back so list filters, segment
        # aggregates and future regrades all see the true segment.
        slot_map = d.get("slot_to_roster_id") or {}
        if isinstance(slot_map, str):
            import json as _json_slot
            try:
                slot_map = _json_slot.loads(slot_map)
            except Exception:
                slot_map = {}
        true_teams = derive_num_teams(
            pick_rows, slot_map, stored=d.get("num_teams"))
        d = dict(d)
        if true_teams:
            if int(d.get("num_teams") or 0) != int(true_teams):
                try:
                    conn.execute(
                        "UPDATE draft_adp_drafts SET num_teams = %s "
                        "WHERE draft_id = %s",
                        (int(true_teams), draft_id),
                    )
                except Exception:
                    logger.debug("[draft_adp] num_teams correction "
                                 "failed for %s", draft_id, exc_info=True)
            d["num_teams"] = int(true_teams)

        # ADP basis: the draft is priced against drafts held near its
        # own date (90-day window, same segment incl. true team count)
        # when that window is thick enough; otherwise the season
        # aggregate. The segment season comes from
        # grading_segment_season (via grading_adp_for_draft): an
        # offseason startup grades on the NEXT season's segment,
        # because that is the market it was drafting into. The ladder
        # runs next-season window, stored-season window, next-season
        # aggregate, stored-season aggregate, and the basis (plus the
        # segment season, when switched) is recorded on the summary.
        adp_map = None
        adp_basis = "season_aggregate"
        adp_window_drafts = None
        adp_high_picks = None
        basis_season = int(d["season"])
        segment_season = int(d["season"])
        try:
            from dashboard_services.adp_service import (
                grading_adp_for_draft)
            win_map, win_n, win_basis, segment_season, win_highs = (
                grading_adp_for_draft(
                    conn,
                    draft_type=str(d["draft_type"] or ""),
                    season=int(d["season"]),
                    is_superflex=bool(d["is_superflex"]),
                    num_teams=int(d["num_teams"] or 12),
                    as_of=d.get("draft_started_at") or d.get("crawled_at"),
                    exclude_draft_id=str(draft_id),
                ))
            if win_map:
                adp_map = win_map
                adp_basis = win_basis
                adp_window_drafts = win_n
                # The window's observed-range map rides along for
                # the grader's observed-range exemption; the season
                # aggregate does not carry one, so aggregate-basis
                # grades run without that leg.
                adp_high_picks = win_highs or None
                # The resolver returns the season whose window
                # actually priced the draft (the switched season only
                # when its own window hit, else the stored season).
                basis_season = int(segment_season)
        except Exception:
            adp_map = None
            segment_season = int(d["season"])
        if adp_map is None and segment_season != int(d["season"]):
            try:
                next_agg = _segment_adp_map(
                    conn, dict(d, season=int(segment_season)),
                    [r["player_id"] for r in pick_rows])
            except Exception:
                next_agg = None
            if next_agg:
                adp_map = next_agg
                basis_season = int(segment_season)
        if adp_map is None:
            adp_map = _segment_adp_map(
                conn, d, [r["player_id"] for r in pick_rows])
            basis_season = int(d["season"])

        # Segment ADP sample sizes, for coverage classification only
        # (thin_segment vs missing_value in utils/draft_db_grades).
        # One indexed lookup on the same aggregate _segment_adp_map
        # reads; when the aggregate has no rows for the segment the
        # sizes stay unknown (None) and ungraded picks classify as
        # missing_value instead of guessing at thinness.
        adp_sample_sizes = None
        try:
            size_rows = conn.execute(
                "SELECT player_id, sample_size FROM draft_adp "
                "WHERE draft_type = %s AND season = %s "
                "  AND is_superflex = %s AND num_teams = %s",
                (d["draft_type"], basis_season, bool(d["is_superflex"]),
                 int(d["num_teams"] or 12)),
            ).fetchall()
            if size_rows:
                adp_sample_sizes = {
                    str(r["player_id"]): int(r["sample_size"] or 0)
                    for r in size_rows
                }
        except Exception:
            adp_sample_sizes = None

        pids = [r["player_id"] for r in pick_rows]
        positions: dict[str, str] = {}
        model_values: dict[str, float] = {}
        values: dict[str, float] = {}
        ppg: dict[str, float] = {}
        try:
            for r in conn.execute(
                    "SELECT player_id, position, value_1qb, value_sf, "
                    "calibrated_value_1qb, calibrated_value_sf "
                    "FROM player_values "
                    "WHERE player_id = ANY(%s)", (pids,)).fetchall():
                if r.get("position"):
                    positions[str(r["player_id"])] = str(r["position"])
                # The segment's format decides which value column is the
                # model value the snapshot freezes (calibrated columns
                # are a display overlay; grading reads the raw model).
                raw_val = r.get("value_sf") if d["is_superflex"] \
                    else r.get("value_1qb")
                if raw_val is None:
                    raw_val = r.get("value_1qb")
                if raw_val is not None:
                    model_values[str(r["player_id"])] = float(raw_val)
                # The startup composite grades against the site's
                # displayed dynasty value: calibrated column first,
                # raw model value as fallback (the _val_expr rule).
                cal_val = r.get("calibrated_value_sf") if d["is_superflex"] \
                    else r.get("calibrated_value_1qb")
                comp_val = cal_val if cal_val is not None else raw_val
                if comp_val is not None:
                    values[str(r["player_id"])] = float(comp_val)
        except Exception:
            positions = {}
            model_values = {}
            values = {}
        try:
            for r in conn.execute(
                    "SELECT player_id, AVG(ppr_pts) AS ppg "
                    "FROM player_weekly_metrics "
                    "WHERE season = %s AND player_id = ANY(%s) "
                    "GROUP BY player_id", (d["season"], pids)).fetchall():
                if r.get("ppg") is not None:
                    ppg[str(r["player_id"])] = float(r["ppg"])
        except Exception:
            ppg = {}

        summary = build_grade_summary(
            pick_rows, adp_map, positions,
            is_superflex=bool(d["is_superflex"]),
            num_teams=int(d["num_teams"] or 12),
            draft_type=str(d["draft_type"] or ""),
            ppg_by_player=ppg or None,
            adp_sample_sizes=adp_sample_sizes,
            values_by_player=values or None,
            adp_basis=adp_basis,
            adp_window_drafts=adp_window_drafts,
            adp_segment_season=(basis_season
                                if basis_season != int(d["season"])
                                else None),
            adp_high_picks=adp_high_picks,
        )
        import json as _json
        conn.execute(
            "UPDATE draft_adp_drafts SET grade_summary = %s::jsonb, "
            "grades_computed_at = NOW() WHERE draft_id = %s",
            (_json.dumps(summary), draft_id),
        )
        # Freeze the inputs this pass resolved alongside the summary
        # (Batch 2A); first-write-wins, so re-grades never move the
        # draft-era capture.
        _store_draft_era_snapshot(conn, d, pick_rows, model_values, positions)
        return summary
    except Exception:
        logger.warning("[draft_adp] grade summary failed for %s",
                       draft_id, exc_info=True)
        return None


def crawl_league_drafts(league_id: str, is_superflex: bool, num_teams: int,
                        league_type: int = 2) -> tuple[int, int]:
    """
    Fetch completed drafts for one league and persist new picks.

    league_type drives draft classification (dynasty startup/rookie vs
    true-redraft). Returns (new_picks, new_drafts).
    """
    drafts = _get(f"/league/{league_id}/drafts")
    if not drafts:
        return 0, 0

    new_picks  = 0
    new_drafts = 0
    # Draft Database metadata payloads (league / users / rosters) are
    # fetched lazily, once per league, only when a new draft is stored.
    _meta_ctx: dict = {}

    def _metadata_for(draft_obj):
        if "league" not in _meta_ctx:
            _meta_ctx["league"] = _get(f"/league/{league_id}") or {}
            _meta_ctx["users"] = _get(f"/league/{league_id}/users") or []
            _meta_ctx["rosters"] = _get(f"/league/{league_id}/rosters") or []
        return extract_draft_metadata(
            draft_obj, _meta_ctx["league"], _meta_ctx["users"],
            _meta_ctx["rosters"], league_type=league_type)

    for draft in drafts:
        draft_id = str(draft.get("draft_id") or "")
        status = draft.get("status", "")
        if not draft_id or status != "complete":
            continue

        draft_type = _classify_draft(draft, league_type)
        if not draft_type:
            continue

        started_at = _draft_started_at(draft)

        # Skip drafts already indexed, but backfill draft_started_at when we
        # learn it on a later pass (Live ADP needs real draft timing).
        with get_conn() as conn:
            existing = conn.execute(
                "SELECT draft_started_at FROM draft_adp_drafts WHERE draft_id = %s",
                (draft_id,),
            ).fetchone()
        if existing:
            if started_at is not None and existing.get("draft_started_at") is None:
                with get_conn() as conn:
                    conn.execute(
                        "UPDATE draft_adp_drafts SET draft_started_at = %s "
                        "WHERE draft_id = %s AND draft_started_at IS NULL",
                        (started_at, draft_id),
                    )
            continue

        season_raw = draft.get("season")
        try:
            season = int(season_raw)
        except (TypeError, ValueError):
            continue

        settings = draft.get("settings") or {}
        rounds = settings.get("rounds")
        try:
            rounds = int(rounds) if rounds is not None else None
        except (TypeError, ValueError):
            rounds = None

        picks = _get(f"/draft/{draft_id}/picks")
        if not picks:
            continue

        # Team count from the draft itself (slot map / picks per
        # round), not the league record: the two can disagree (a
        # league that changed size, a stale tracked-league row), and
        # the stored count keys the draft's grading segment.
        from utils.draft_db_grades import derive_num_teams
        draft_num_teams = derive_num_teams(
            [{"round": p.get("round"), "roster_id": p.get("roster_id")}
             for p in picks if isinstance(p, dict)],
            draft.get("slot_to_roster_id"),
            stored=num_teams,
        ) or num_teams

        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO draft_adp_drafts
                    (draft_id, league_id, season, draft_type, num_teams,
                     is_superflex, rounds, status, total_picks, crawled_at,
                     draft_started_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW(), %s)
                ON CONFLICT (draft_id) DO NOTHING
                """,
                (
                    draft_id, league_id, season, draft_type,
                    draft_num_teams, is_superflex, rounds, status,
                    len(picks),
                    started_at,
                ),
            )

            rows = []
            for pick in picks:
                player_id = pick.get("player_id")
                if not player_id:
                    continue
                pick_no = pick.get("pick_no")
                if pick_no is None:
                    continue
                rows.append((
                    draft_id,
                    str(player_id),
                    int(pick_no),
                    pick.get("round"),
                    pick.get("draft_slot"),
                    str(pick.get("roster_id")) if pick.get("roster_id") is not None else None,
                ))

            if rows:
                conn.execute(
                    "INSERT INTO draft_adp_picks "
                    "    (draft_id, player_id, pick_no, round, pick_in_round, roster_id) "
                    "VALUES " + ",".join(["(%s,%s,%s,%s,%s,%s)"] * len(rows)) +
                    " ON CONFLICT (draft_id, pick_no) DO NOTHING",
                    [v for row in rows for v in row],
                )
                new_picks += len(rows)
                new_drafts += 1

        # Draft Database metadata + persisted grade summary for the new
        # draft (migration 056). Failures never fail the crawl: the row
        # keeps NULLs and the backfill can fill them later.
        if rows:
            try:
                import json as _json
                md = _metadata_for(draft)
                with get_conn() as conn:
                    conn.execute(
                        "UPDATE draft_adp_drafts SET league_name = %s, "
                        "scoring_type = %s, league_format = %s, "
                        "slot_to_roster_id = %s::jsonb, "
                        "draft_order_type = %s, roster_names = %s::jsonb, "
                        "roster_owners = %s::jsonb "
                        "WHERE draft_id = %s",
                        (md["league_name"], md["scoring_type"],
                         md["league_format"],
                         _json.dumps(md["slot_to_roster_id"]) if md["slot_to_roster_id"] else None,
                         md["draft_order_type"],
                         _json.dumps(md["roster_names"]) if md["roster_names"] else None,
                         _json.dumps(md["roster_owners"]) if md["roster_owners"] else None,
                         draft_id),
                    )
                with get_conn() as conn:
                    compute_and_store_grade_summary(conn, draft_id)
            except Exception:
                logger.warning("[draft_adp] metadata/grades failed for %s",
                               draft_id, exc_info=True)

    return new_picks, new_drafts


def _mark_leagues_crawled(league_ids: list[str]) -> None:
    if not league_ids:
        return
    with get_conn() as conn:
        conn.execute(
            "UPDATE trade_intel_leagues "
            "SET last_draft_adp_crawled_at = NOW() "
            "WHERE league_id = ANY(%s)",
            (league_ids,),
        )


# The shared pool sets a 60s statement_timeout per connection
# (dashboard_services.db, tuned so a wedged WEB query fails fast). The
# ADP recompute aggregates the whole draft_adp_picks corpus; the batch
# gets a generous timeout, applied with SET LOCAL so it is scoped to
# this transaction and can never leak onto a pooled connection's next
# borrower -- the same pattern as trade_value_model._wls_conn (#3345).
_DRAFT_ADP_STATEMENT_TIMEOUT_MS = int(
    os.getenv("DRAFT_ADP_STATEMENT_TIMEOUT_MS", "600000"))


def compute_adp() -> int:
    """
    Recompute the draft_adp aggregate table from raw pick data.

    The recompute runs one upsert per segment (draft_type, season,
    is_superflex, num_teams -- exactly the aggregate's GROUP BY key
    dimensions) inside a single transaction, so it is safe to call
    repeatedly and produces rows identical to the old single full-table
    upsert. Segmentation is the real fix for the recurring production
    QueryCanceled: the single-statement version was cancelled by the
    pooled 60s timeout in Oct 2026, and by Dec 2026 the corpus had grown
    enough to cancel it even under the 10-minute SET LOCAL it carried.
    Each per-segment statement scans only that segment's picks.

    Returns the total number of rows in draft_adp after the update.
    """
    with get_conn() as conn:
        conn.execute(
            f"SET LOCAL statement_timeout = {_DRAFT_ADP_STATEMENT_TIMEOUT_MS}")
        segments = conn.execute(
            """
            SELECT DISTINCT
                draft_type,
                season,
                COALESCE(is_superflex, FALSE) AS seg_is_superflex,
                COALESCE(num_teams, 12) AS seg_num_teams
            FROM draft_adp_drafts
            """
        ).fetchall()
        for seg in segments:
            conn.execute(
                """
                INSERT INTO draft_adp
                    (player_id, draft_type, season, is_superflex, num_teams,
                     avg_pick, std_pick, avg_round, sample_size, updated_at)
                SELECT
                    p.player_id,
                    d.draft_type,
                    d.season,
                    COALESCE(d.is_superflex, FALSE),
                    COALESCE(d.num_teams, 12),
                    ROUND(AVG(p.pick_no)::numeric, 2),
                    ROUND(STDDEV(p.pick_no)::numeric, 2),
                    ROUND(AVG(p.round)::numeric, 2),
                    COUNT(*),
                    NOW()
                FROM draft_adp_picks p
                JOIN draft_adp_drafts d ON d.draft_id = p.draft_id
                WHERE d.draft_type IS NOT DISTINCT FROM %s
                  AND d.season IS NOT DISTINCT FROM %s
                  AND COALESCE(d.is_superflex, FALSE) = %s
                  AND COALESCE(d.num_teams, 12) = %s
                GROUP BY p.player_id, d.draft_type, d.season,
                         COALESCE(d.is_superflex, FALSE), COALESCE(d.num_teams, 12)
                ON CONFLICT (player_id, draft_type, season, is_superflex, num_teams)
                DO UPDATE SET
                    avg_pick    = EXCLUDED.avg_pick,
                    std_pick    = EXCLUDED.std_pick,
                    avg_round   = EXCLUDED.avg_round,
                    sample_size = EXCLUDED.sample_size,
                    updated_at  = EXCLUDED.updated_at
                """,
                (seg["draft_type"], seg["season"],
                 seg["seg_is_superflex"], seg["seg_num_teams"]),
            )
        row = conn.execute("SELECT COUNT(*) AS n FROM draft_adp").fetchone()
        return row["n"] if row else 0


def _current_season() -> int:
    """Current NFL season year for the fresh-lane filter.

    Uses the site's calendar rule (Jan/Feb still belong to the season that
    just ended); falls back to the plain calendar year if the helper is
    unavailable.
    """
    try:
        from utils.nfl import calendar_nfl_season
        return int(calendar_nfl_season())
    except Exception:
        return datetime.now(timezone.utc).year


def _leagues_to_crawl(batch_size: int, crawl_mode: str = "both", recrawl_days: int = 2) -> list[dict]:
    """
    Return dynasty leagues based on crawl mode.

    crawl_mode:
      - "new": Only uncrawled leagues
      - "existing": Previously crawled leagues not crawled in recrawl_days,
        OLDEST stamp first. (The pre-fix DESC order kept re-picking the
        most recently crawled of the eligible leagues and starved the
        oldest stamps indefinitely -- the trade crawler orders the same
        stamp ASC for exactly this reason.)
      - "both": Three capped lanes, in priority order:
          1. fresh: crawled more than FRESH_RECRAWL_DAYS ago, current-season
             league, and no draft stored for it yet -- the leagues most
             likely to have completed a draft since their last check.
             Next-season leagues stay in this lane even with a draft
             stored (see FRESH_RECRAWL_DAYS note above).
          2. new: never crawled, newest season first, then newest
             discoveries first. Discovery adds thousands of mostly
             historical-season leagues a day; season-first ordering
             keeps a just-discovered current/next-season league (the
             ones holding this week's startups) from queueing behind
             that backfill flood -- measured Dec 2026: a season-2026
             startup completed Dec 10 waited 9 days for its first
             crawl, the Dec 13 one 6 days.
          3. existing: not crawled in recrawl_days, oldest stamp first.
        A league picked by two lanes is de-duplicated (first lane wins).
    """
    with get_conn() as conn:
        if crawl_mode == "new":
            # Only uncrawled leagues (dynasty startup/rookie + true redraft)
            query = """
                SELECT league_id,
                       COALESCE(num_teams, 12) AS num_teams,
                       COALESCE(is_superflex, FALSE) AS is_superflex,
                       COALESCE(league_type, 2) AS league_type
                FROM trade_intel_leagues
                WHERE crawl_enabled = TRUE
                  AND league_type IN (0, 2)    -- 2=dynasty, 0=true redraft (keeper=1 excluded)
                  AND last_draft_adp_crawled_at IS NULL
                ORDER BY discovered_at DESC
                LIMIT %s
            """
            params = (batch_size,)
        elif crawl_mode == "existing":
            # Only previously crawled leagues, but not recently
            query = """
                SELECT league_id,
                       COALESCE(num_teams, 12) AS num_teams,
                       COALESCE(is_superflex, FALSE) AS is_superflex,
                       COALESCE(league_type, 2) AS league_type
                FROM trade_intel_leagues
                WHERE crawl_enabled = TRUE
                  AND league_type IN (0, 2)    -- 2=dynasty, 0=true redraft (keeper=1 excluded)
                  AND last_draft_adp_crawled_at IS NOT NULL
                  AND last_draft_adp_crawled_at < NOW() - INTERVAL '%s days'
                ORDER BY last_draft_adp_crawled_at ASC
                LIMIT %s
            """
            params = (recrawl_days, batch_size)
        else:  # both
            # Three capped lanes: fresh / new / existing (see docstring).
            fresh_batch = int(batch_size * _BOTH_FRESH_SHARE)
            new_batch = int(batch_size * _BOTH_NEW_SHARE)
            existing_batch = batch_size - fresh_batch - new_batch
            season = _current_season()
            query = """
                (SELECT t.league_id, t.num_teams, t.is_superflex,
                        COALESCE(t.league_type, 2) AS league_type, 0 as priority
                FROM trade_intel_leagues t
                WHERE t.crawl_enabled = TRUE
                  AND t.league_type IN (0, 2)
                  AND t.last_draft_adp_crawled_at IS NOT NULL
                  AND t.last_draft_adp_crawled_at < NOW() - INTERVAL '%s days'
                  AND COALESCE(t.season, %s) >= %s
                  AND (NOT EXISTS (
                      SELECT 1 FROM draft_adp_drafts d
                      WHERE d.league_id = t.league_id)
                       OR COALESCE(t.season, %s) > %s)
                ORDER BY t.last_draft_adp_crawled_at ASC
                LIMIT %s)
                UNION ALL
                (SELECT league_id, num_teams, is_superflex,
                        COALESCE(league_type, 2) AS league_type, 1 as priority
                FROM trade_intel_leagues
                WHERE crawl_enabled = TRUE
                  AND league_type IN (0, 2)
                  AND last_draft_adp_crawled_at IS NULL
                ORDER BY COALESCE(season, 0) DESC, discovered_at DESC
                LIMIT %s)
                UNION ALL
                (SELECT league_id, num_teams, is_superflex,
                        COALESCE(league_type, 2) AS league_type, 2 as priority
                FROM trade_intel_leagues
                WHERE crawl_enabled = TRUE
                  AND league_type IN (0, 2)
                  AND last_draft_adp_crawled_at IS NOT NULL
                  AND last_draft_adp_crawled_at < NOW() - INTERVAL '%s days'
                ORDER BY last_draft_adp_crawled_at ASC
                LIMIT %s)
                ORDER BY priority ASC, league_id
                LIMIT %s
            """
            params = (FRESH_RECRAWL_DAYS, season, season, season, season,
                      fresh_batch, new_batch, recrawl_days, existing_batch,
                      batch_size)
            rows = conn.execute(query, params).fetchall()
            seen: set = set()
            out: list[dict] = []
            for r in rows:
                lid = r["league_id"]
                if lid in seen:
                    continue
                seen.add(lid)
                out.append(r)
            return out

        return conn.execute(query, params).fetchall()


def run_draft_adp_crawl(batch_size: int = 2000, workers: int = 10, crawl_mode: str = "new", recrawl_days: int = 30) -> dict:
    """
    Crawl draft pick data from all eligible dynasty leagues and recompute ADP.

    batch_size : max leagues to process per run
    workers    : concurrent league crawlers

    Returns a summary dict with new_picks and adp_entries.
    """
    leagues = _leagues_to_crawl(batch_size, crawl_mode, recrawl_days)
    if not leagues:
        print("[draft_adp] No leagues need crawling right now.")
        return {"new_picks": 0, "adp_entries": 0}

    print(f"[draft_adp] Crawling drafts for {len(leagues)} leagues with {workers} workers")

    total_new_picks  = 0
    total_new_drafts = 0
    crawled_ids: list[str] = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                crawl_league_drafts,
                row["league_id"],
                bool(row["is_superflex"]),
                int(row["num_teams"]),
                int(row["league_type"]) if row["league_type"] is not None else 2,
            ): row["league_id"]
            for row in leagues
        }
        for fut in as_completed(futures):
            league_id = futures[fut]
            try:
                n_picks, n_drafts = fut.result()
                total_new_picks  += n_picks
                total_new_drafts += n_drafts
            except Exception as exc:
                logger.warning("[draft_adp] League %s failed: %s", league_id, exc)
            crawled_ids.append(league_id)

            if len(crawled_ids) >= 50:
                _mark_leagues_crawled(crawled_ids)
                crawled_ids = []

    if crawled_ids:
        _mark_leagues_crawled(crawled_ids)

    print(f"[draft_adp] {total_new_drafts} new drafts, {total_new_picks} new picks - recomputing ADP...")
    adp_count = compute_adp()
    print(f"[draft_adp] Done. {adp_count} ADP entries across all segments.")

    return {"new_picks": total_new_picks, "new_drafts": total_new_drafts, "adp_entries": adp_count}


def run_draft_adp_crawl_continuous(
    batch_size: int = 2000,
    workers: int = 10,
    interval_minutes: int = 30,
    hours: float = 4.0,
) -> dict:
    """
    Run draft ADP crawl continuously for a given time period.
    
    Parameters:
    - batch_size: max leagues to process per batch
    - workers: concurrent league crawlers
    - interval_minutes: minutes between crawl batches
    - hours: total hours to run
    
    Returns summary dict with cumulative results.
    """
    from datetime import timedelta
    
    deadline = datetime.now() + timedelta(hours=hours)
    logger.info("Starting continuous draft ADP crawl. Deadline: %s", deadline.strftime("%H:%M:%S"))
    
    batch_num         = 0
    total_new_picks   = 0
    total_new_drafts  = 0
    total_adp_entries = 0

    while datetime.now() < deadline:
        batch_num += 1
        remaining_minutes = (deadline - datetime.now()).total_seconds() / 60

        logger.info(
            "Batch %d | batch_size=%d | time remaining=%.1f min",
            batch_num, batch_size, remaining_minutes,
        )

        result = run_draft_adp_crawl(batch_size=batch_size, workers=workers)
        new_picks   = result.get("new_picks", 0)
        new_drafts  = result.get("new_drafts", 0)
        adp_entries = result.get("adp_entries", 0)
        total_new_picks   += new_picks
        total_new_drafts  += new_drafts
        total_adp_entries  = adp_entries  # total count, not cumulative

        logger.info(
            "Batch %d done: %d new drafts, %d new picks, %d ADP entries "
            "(cumulative: %d drafts, %d picks)",
            batch_num, new_drafts, new_picks, adp_entries,
            total_new_drafts, total_new_picks,
        )
        
        if datetime.now() >= deadline:
            break
        
        next_run = datetime.now() + timedelta(minutes=interval_minutes)
        if next_run >= deadline:
            break
        
        sleep_secs = (next_run - datetime.now()).total_seconds()
        logger.info("Sleeping %.0f seconds until next batch...", sleep_secs)
        time.sleep(max(sleep_secs, 0))
    
    logger.info(
        "Continuous crawl complete. %d batches | %d total new drafts | %d total new picks | %d final ADP entries",
        batch_num, total_new_drafts, total_new_picks, total_adp_entries,
    )

    return {
        "batches":           batch_num,
        "total_new_drafts":  total_new_drafts,
        "total_new_picks":   total_new_picks,
        "final_adp_entries": total_adp_entries,
    }


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Draft ADP crawler")
    parser.add_argument("--continuous", action="store_true", help="Run continuously for given time")
    parser.add_argument("--interval", type=int, default=30, help="Minutes between batches (continuous mode)")
    parser.add_argument("--hours", type=float, default=4.0, help="Hours to run (continuous mode)")
    parser.add_argument("--batch-size", type=int, default=2000, help="Leagues per batch")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent workers")
    parser.add_argument("--crawl-mode", choices=["new", "existing", "both"], default="new",
                        help="'new' = only uncrawled leagues (default); 'existing' = re-crawl "
                             "already-crawled ones; 'both' = a mix. Use existing/both to revisit "
                             "leagues that were already stamped (e.g. to pick up new drafts).")
    parser.add_argument("--recrawl-days", type=int, default=30,
                        help="For existing/both: only re-crawl leagues not crawled in this many days")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if args.continuous:
        result = run_draft_adp_crawl_continuous(
            batch_size=args.batch_size,
            workers=args.workers,
            interval_minutes=args.interval,
            hours=args.hours,
        )
    else:
        result = run_draft_adp_crawl(batch_size=args.batch_size, workers=args.workers,
                                     crawl_mode=args.crawl_mode, recrawl_days=args.recrawl_days)
    
    print(result)
