"""Shared ADP fetching logic used by both the draft-grades endpoint and the prospects page."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import threading
import time
from typing import Dict, List, Optional

# Pure-logic format model + capability metadata. Safe to import at module load
# (no I/O, no heavy deps); re-exported below so callers may import either module.
from dashboard_services.adp_formats import (  # noqa: F401
    AdpFormat, SOURCE_CAPABILITIES, source_capability,
    classify_match, rank_sources_by_match, tep_bucket,
    axis_to_draft_type, draft_type_to_axis,
    EXACT, COMPATIBLE, GENERIC, EXCLUDED, MATCH_QUALITY_ORDER,
)

logger = logging.getLogger(__name__)

# Crawler ADP is an expensive GROUP BY over the whole draft_adp table and the
# underlying data only changes once a day (nightly crawl). A player modal can
# ask for it up to ~8x per open (BR Fantasy + Consensus x dynasty/redraft x
# 1QB/SF), so cache each (season, is_sf, scoring_type, min_samples) result in
# process for a short window to keep modals snappy.
#
# The lock makes the query single-flight: without it, several modals opening on
# a cold cache each run the full GROUP BY at once (a stampede) -- that both
# starves the DB pool (unrelated queries, e.g. the modal's own player-details
# lookups, start failing) and makes the crawler calls themselves time out. With
# it, one caller computes while the rest wait and then read the fresh cache.
_CRAWLER_ADP_CACHE: Dict[tuple, tuple] = {}
_CRAWLER_ADP_TTL = 600  # seconds
_CRAWLER_ADP_LOCK = threading.Lock()


def _atomic_json_write(path, data) -> None:
    """Write JSON to a temp file then rename - prevents partial reads on crash."""
    import json as _json
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        _json.dump(data, f)
    os.replace(tmp, str(path))


# ── Global-source snapshot store ──────────────────────────────────────────────
# The tokenless global feeds (Yahoo/ESPN/MFL) are retrieved the same way Sleeper
# and BR Fantasy are: the request path always has a way to get them.
#
#   1. Disk snapshot (fast; written by a previous request, cron, or post-deploy)
#   2. Shared ``adp_snapshots`` table (survives Render deploys; cron already
#      mirrors here) -- same idea as BR Fantasy reading ``draft_adp``
#   3. Live fetch + cache (same idea as ``fetch_sleeper_adp``)
#
# Cron / post-deploy still refresh in the background so the first page load
# after a deploy is usually a disk or DB hit, not a network round-trip.
# Per-provider isolation and stale-data retention (empty fetch never clobbers
# a last-good snapshot) still apply.

def _snapshot_dir():
    from utils.paths import DATA_DIR
    d = DATA_DIR / "adp_snapshots"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:
        logger.debug("adp_service: could not create snapshot dir", exc_info=True)
    return d


def _snapshot_path(source: str, axis: str, season: int):
    return _snapshot_dir() / f"{source}_{axis}_{int(season)}.json"


def load_adp_snapshot(source: str, axis: str, season: int) -> dict:
    """Full persisted snapshot payload for a source/axis/season, or {} if absent.

    Never raises: a missing or corrupt snapshot degrades to {} so the resolver
    simply treats the source as having no data."""
    import json as _json
    path = _snapshot_path(source, axis, season)
    try:
        if path.exists():
            with open(path) as f:
                data = _json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        logger.warning("adp_service: corrupt ADP snapshot at %s", path, exc_info=True)
    return {}


def adp_map_is_degenerate(adp) -> bool:
    """True when a source map carries no ranking information: many players
    all pinned to the exact same ADP value.

    ESPN's public feed does this outside draft season -- verified live
    2026-12-11: ``averageDraftPosition`` returned 170.0 for every one of the
    333 mapped players while its PPR rank stayed real (1, 2, 3, ...). A
    constant map is a placeholder, not ADP: blending it into Consensus
    dragged the No. 1 player to ~35 (170 averaged in) and starved the Draft
    Room CPU sim, whose Gaussian weights around ADP ~35+ at pick 1.01
    collapsed the whole board ("No legal players remain"). Small maps are
    never judged degenerate -- a handful of ties is normal ADP data."""
    vals: List[float] = []
    for v in (adp or {}).values():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv > 0:
            vals.append(fv)
    if len(vals) < 20:
        return False
    return (max(vals) - min(vals)) <= 0.001


def snapshot_adp_map(source: str, axis: str, season: int) -> Dict[str, float]:
    """Just the {canonical_id: overall_adp} map from a persisted snapshot.

    A degenerate snapshot (every player at one constant value -- see
    ``adp_map_is_degenerate``) reads as no data, so the source drops out of
    its own column and out of Consensus until the feed returns real ADP."""
    adp = (load_adp_snapshot(source, axis, season) or {}).get("adp") or {}
    out: Dict[str, float] = {}
    for pid, v in adp.items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv > 0:
            out[str(pid)] = fv
    if adp_map_is_degenerate(out):
        logger.warning("adp_service: %s/%s/%s snapshot is degenerate "
                       "(constant ADP); treating as no data", source, axis, season)
        return {}
    return out


def snapshot_freshness(source: str, axis: str, season: int) -> Optional[float]:
    """Unix timestamp the snapshot was collected, or None."""
    ca = (load_adp_snapshot(source, axis, season) or {}).get("collected_at")
    try:
        return float(ca) if ca is not None else None
    except (TypeError, ValueError):
        return None


def global_adp_snapshot_signature() -> float:
    """Max mtime across all global ADP snapshot files, or 0.0.

    A cheap cache-busting signal (stat only -- no JSON parse, no season needed):
    when a refresh rewrites any Yahoo/ESPN/MFL snapshot this value changes, so a
    cache keyed partly on it rebuilds and picks up the new ADP instead of serving
    stale per-source columns until an unrelated cache (e.g. model values) turns
    over."""
    latest = 0.0
    try:
        d = _snapshot_dir()
        for source in _GLOBAL_SNAPSHOT_SOURCES:
            for p in d.glob(f"{source}_*.json"):
                try:
                    latest = max(latest, p.stat().st_mtime)
                except OSError:
                    continue
    except Exception:
        return 0.0
    return latest


def write_adp_snapshot(
    source: str,
    axis: str,
    season: int,
    payload: dict,
    *,
    frozen: bool = False,
    force: bool = False,
) -> bool:
    """Persist a normalized snapshot, retaining the last good data on empty input.

    Returns True if a new snapshot was written. If ``payload`` carries no ADP rows
    but a non-empty snapshot already exists on disk, the write is *skipped* so an
    upstream outage or empty response never clobbers valid cached data.

    Frozen snapshots (completed / historical preseason boards) are also skipped
    unless ``force=True``. Cron must not refresh a finished season into a new
    market.
    """
    existing = load_adp_snapshot(source, axis, season)
    adp = (payload or {}).get("adp") or {}
    if not force and existing.get("frozen") and (existing.get("adp") or {}):
        logger.info("adp_service: keeping frozen %s/%s/%s snapshot", source, axis, season)
        return False
    if not adp:
        if (existing.get("adp") or {}):
            logger.info("adp_service: keeping last-good %s/%s snapshot (empty fetch)",
                        source, axis)
            return False
        if not force and existing:
            # Empty fetch, and a snapshot file already records an empty
            # state for this source: rewriting it changes nothing but the
            # collected_at/mtime, which busts every league-players cache
            # keyed on the snapshot signature (see the identical-rewrite
            # note below). The first empty record still writes (existing
            # is {} when no file exists yet).
            logger.debug("adp_service: %s/%s snapshot still empty, skipping rewrite",
                         source, axis)
            return False
    if not force and (existing.get("adp") or {}):
        # Identical rewrite: a refresh that fetched the same ADP/extra the
        # disk snapshot already holds must NOT rewrite the file. The write
        # stamps a new collected_at and bumps the file mtime, and that mtime
        # is global_adp_snapshot_signature() -- the freshness input for the
        # /api/league-players payload memo, overlay cache, serialized-body
        # caches, and ETag. Rewriting identical data therefore busted every
        # one of those caches on every refresh (and, when a source's map
        # stays empty so ensure_* re-fetches on each payload build, turned
        # the league-players endpoint into a full rebuild per request).
        if ((existing.get("adp") or {}) == adp
                and (existing.get("extra") or {}) == ((payload or {}).get("extra") or {})
                and existing.get("ppr_rank") == (payload or {}).get("ppr_rank")):
            logger.debug("adp_service: %s/%s snapshot unchanged, skipping rewrite",
                         source, axis)
            return False
    record = {
        "source": source,
        "axis": axis,
        "season": int(season),
        "collected_at": time.time(),
        "adp": adp,
        "extra": (payload or {}).get("extra") or {},
        "meta": (payload or {}).get("meta") or {},
        "raw_count": (payload or {}).get("raw_count"),
        "mapped_count": (payload or {}).get("mapped_count"),
        "frozen": bool(frozen),
    }
    if (payload or {}).get("ppr_rank"):
        record["ppr_rank"] = payload["ppr_rank"]
    try:
        _atomic_json_write(_snapshot_path(source, axis, season), record)
    except Exception:
        logger.warning("adp_service: failed to write %s/%s snapshot", source, axis, exc_info=True)
        return False
    _persist_snapshot_db(record)  # best-effort, never raises
    return True


def freeze_adp_snapshot(source: str, axis: str, season: int) -> bool:
    """Mark an existing non-empty snapshot immutable. No-op if already frozen."""
    snap = load_adp_snapshot(source, axis, season)
    if not (snap.get("adp") or {}):
        return False
    if snap.get("frozen"):
        return True
    snap["frozen"] = True
    try:
        _atomic_json_write(_snapshot_path(source, axis, season), snap)
    except Exception:
        logger.warning("adp_service: failed to freeze %s/%s/%s", source, axis, season, exc_info=True)
        return False
    return True


def freeze_prior_season_global_snapshots(current_season: int) -> dict:
    """Freeze Yahoo/ESPN/MFL redraft snapshots for ``current_season - 1``."""
    prior = int(current_season) - 1
    return {
        source: freeze_adp_snapshot(source, "redraft", prior)
        for source in ("yahoo", "espn", "mfl")
    }


_GLOBAL_ADP_ENSURE_LOCK = threading.Lock()
# Defined early so ensure_global_adp_snapshot can gate on it at call time.
_GLOBAL_SNAPSHOT_SOURCES = frozenset({"espn", "yahoo", "mfl"})

# ── Snapshot-only mode ────────────────────────────────────────────────────────
# Ambient (contextvar) switch for hot request paths -- above all the
# league-players payload build -- that must NEVER block on a live provider
# fetch. While it is active, ensure_global_adp_snapshot resolves disk -> DB
# hydrate only; on a total miss it kicks a single-flight background ensure
# (live fetch allowed there) and returns with no data, so the caller proceeds
# without that source and the NEXT build sees the warmed snapshot (whose new
# mtime also bumps global_adp_snapshot_signature, invalidating the payload
# memo). Cron / admin refresh paths never set this and keep the default
# retrieve-on-miss-with-live-fetch behavior.
_ADP_SNAPSHOT_ONLY = contextvars.ContextVar("br_adp_snapshot_only", default=False)


@contextlib.contextmanager
def snapshot_only_adp():
    """Context manager: ADP snapshot ensures inside the block never live-fetch."""
    token = _ADP_SNAPSHOT_ONLY.set(True)
    try:
        yield
    finally:
        _ADP_SNAPSHOT_ONLY.reset(token)


def _adp_snapshot_only_active() -> bool:
    return bool(_ADP_SNAPSHOT_ONLY.get())


_ADP_BG_ENSURE_SUPPRESSED = contextvars.ContextVar(
    "br_adp_bg_ensure_suppressed", default=False)


@contextlib.contextmanager
def suppress_background_adp_ensure():
    """Context manager: background ADP ensures inside the block never kick.

    Used by the payload build path under tests (app.testing): a kicked
    thread would outlive the test's stubs and live-fetch / hit the DB
    inside the shared test process. Production never sets this."""
    token = _ADP_BG_ENSURE_SUPPRESSED.set(True)
    try:
        yield
    finally:
        _ADP_BG_ENSURE_SUPPRESSED.reset(token)


_GLOBAL_ADP_BG_ENSURE_LOCK = threading.Lock()
_GLOBAL_ADP_BG_ENSURE_INFLIGHT: set = set()


def _kick_background_global_adp_ensure(source: str, season: int, axis: str = "redraft") -> None:
    """Warm one global snapshot on a daemon thread (single-flight per
    source/axis/season). Used by snapshot-only mode on a total miss: the
    foreground caller proceeds without the source instead of paying the
    live fetch inline. Never raises."""
    if _ADP_BG_ENSURE_SUPPRESSED.get():
        return
    key = (source, axis, int(season))
    with _GLOBAL_ADP_BG_ENSURE_LOCK:
        if key in _GLOBAL_ADP_BG_ENSURE_INFLIGHT:
            return
        _GLOBAL_ADP_BG_ENSURE_INFLIGHT.add(key)

    def _run() -> None:
        # A fresh thread starts from the contextvar default (live allowed);
        # set it explicitly so a copied context can never leak snapshot-only
        # mode into the one place the live fetch is supposed to happen.
        _ADP_SNAPSHOT_ONLY.set(False)
        try:
            ensure_global_adp_snapshot(source, int(season), axis)
        except Exception:
            logger.debug("adp_service: background ensure %s failed", source, exc_info=True)
        finally:
            with _GLOBAL_ADP_BG_ENSURE_LOCK:
                _GLOBAL_ADP_BG_ENSURE_INFLIGHT.discard(key)

    try:
        threading.Thread(target=_run, daemon=True,
                         name=f"adp-bg-ensure-{source}-{int(season)}").start()
    except Exception:
        with _GLOBAL_ADP_BG_ENSURE_LOCK:
            _GLOBAL_ADP_BG_ENSURE_INFLIGHT.discard(key)
        logger.debug("adp_service: background ensure thread failed", exc_info=True)


def _hydrate_snapshot_from_db(source: str, axis: str, season: int) -> bool:
    """Copy a non-empty ``adp_snapshots`` table slice onto disk. Returns True if
    the disk snapshot now has rows.

    Render's web and cron disks are separate, but Postgres is shared -- so after a
    web deploy the table is the copy that still has Yahoo/ESPN/MFL from the last
    successful refresh. Best-effort: a missing table, no DSN, or a query error
    degrades to False and the caller tries a live fetch."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT ON (player_id) player_id, adp,
                           min_pick, max_pick, draft_pct
                    FROM adp_snapshots
                    WHERE source = %s AND season = %s AND draft_type = %s
                      AND adp IS NOT NULL AND adp > 0
                    ORDER BY player_id, collected_at DESC
                    """,
                    (source, int(season), axis),
                )
                rows = cur.fetchall()
    except Exception:
        logger.debug("adp_service: DB snapshot hydrate skipped", exc_info=True)
        return False
    adp: Dict[str, float] = {}
    extra: Dict[str, dict] = {}
    for r in rows or []:
        try:
            if isinstance(r, dict):
                pid, val = r["player_id"], r["adp"]
                min_pick, max_pick, draft_pct = r.get("min_pick"), r.get("max_pick"), r.get("draft_pct")
            else:
                pid, val = r[0], r[1]
                min_pick = r[2] if len(r) > 2 else None
                max_pick = r[3] if len(r) > 3 else None
                draft_pct = r[4] if len(r) > 4 else None
            fv = float(val)
        except (TypeError, ValueError, KeyError, IndexError):
            continue
        if fv <= 0:
            continue
        sid = str(pid)
        adp[sid] = fv
        ex = {}
        if min_pick is not None:
            try:
                ex["min_pick"] = float(min_pick)
            except (TypeError, ValueError):
                pass
        if max_pick is not None:
            try:
                ex["max_pick"] = float(max_pick)
            except (TypeError, ValueError):
                pass
        if draft_pct is not None:
            try:
                ex["draft_pct"] = float(draft_pct)
            except (TypeError, ValueError):
                pass
        if ex:
            extra[sid] = ex
    if not adp:
        return False
    return write_adp_snapshot(source, axis, int(season), {
        "adp": adp,
        "extra": extra,
        "meta": {"draft_type": axis, "qb_format": "mixed", "scope": "global",
                 "hydrated_from": "db"},
        "mapped_count": len(adp),
        "raw_count": len(adp),
    })


def _live_fetch_global_sources(sources, season: int) -> dict:
    """Fetch the named tokenless feeds and persist snapshots. Isolated per
    source: one failure never affects the others. Returns a per-source summary
    matching ``refresh_global_adp_sources``."""
    summary: Dict[str, dict] = {}
    from dashboard_services.providers import global_adp as _g
    fetchers = {
        "yahoo": ("redraft", lambda: _g.fetch_yahoo_global_adp(int(season))),
        "espn":  ("redraft", lambda: _g.fetch_espn_global_adp(int(season))),
        "mfl":   ("redraft", lambda: _g.fetch_mfl_adp(int(season))),
    }
    for source in sources:
        spec = fetchers.get(source)
        if not spec:
            continue
        axis, fetch = spec
        try:
            payload = fetch()
            wrote = write_adp_snapshot(source, axis, int(season), payload)
            summary[source] = {"ok": True, "written": wrote,
                               "mapped": (payload or {}).get("mapped_count"),
                               "raw": (payload or {}).get("raw_count")}
        except Exception as exc:  # noqa: BLE001 - isolate each provider
            logger.warning("adp_service: refresh %s failed: %s", source, exc, exc_info=True)
            summary[source] = {"ok": False, "error": type(exc).__name__}
    return summary


def ensure_global_adp_snapshot(source: str, season: int, axis: str = "redraft",
                               *, allow_live: bool = True) -> None:
    """Make one global source's snapshot available on this disk.

    Same retrieve-on-miss pattern as ``fetch_sleeper_adp``: if the cache is
    already warm, this is a no-op. Otherwise hydrate from the shared DB, then
    live-fetch. Single-flight so a thundering herd of modal / rankings requests
    after a deploy share one populate.

    Snapshot-only mode (``allow_live=False``, or the ambient
    ``snapshot_only_adp()`` context used by the league-players payload build):
    disk -> DB hydrate only, NEVER a live fetch. On a total miss a
    single-flight background ensure is kicked so a later caller sees the
    source, and this call returns immediately with the source still empty."""
    if source not in _GLOBAL_SNAPSHOT_SOURCES:
        return
    season_i = int(season)
    if snapshot_adp_map(source, axis, season_i):
        return
    if not allow_live or _adp_snapshot_only_active():
        with _GLOBAL_ADP_ENSURE_LOCK:
            if snapshot_adp_map(source, axis, season_i):
                return
            if _hydrate_snapshot_from_db(source, axis, season_i):
                return
        _kick_background_global_adp_ensure(source, season_i, axis)
        return
    with _GLOBAL_ADP_ENSURE_LOCK:
        if snapshot_adp_map(source, axis, season_i):
            return
        if _hydrate_snapshot_from_db(source, axis, season_i):
            return
        _live_fetch_global_sources((source,), season_i)


def ensure_global_adp_snapshots(season: int, *, allow_live: bool = True) -> None:
    """Warm Yahoo, ESPN, and MFL snapshots for ``season`` (disk → DB → live).

    With ``allow_live=False`` (or inside ``snapshot_only_adp()``) each source
    resolves disk -> DB only and warms in the background on a total miss."""
    for source in ("yahoo", "espn", "mfl"):
        ensure_global_adp_snapshot(source, int(season), allow_live=allow_live)


def _persist_snapshot_db(record: dict) -> None:
    """Best-effort mirror of a snapshot into the adp_snapshots table.

    Disk is the source of truth for the resolver; the table exists for future
    historical ADP-movement queries. Any DB problem is swallowed -- a missing
    table, no DSN in a pure test env, or a transient error must never break the
    refresh or the request path."""
    meta = record.get("meta") or {}
    adp = record.get("adp") or {}
    if not adp:
        return
    try:
        from dashboard_services.db import get_conn
        ppr = meta.get("ppr")
        ppr_num = None
        if isinstance(ppr, (int, float)):
            ppr_num = float(ppr)
        draft_type = meta.get("draft_type") or record.get("axis")
        qb_format = meta.get("qb_format")
        num_teams = meta.get("num_teams")
        scope = meta.get("scope")
        extra = record.get("extra") or {}
        rows = []
        for pid, val in adp.items():
            try:
                a = float(val)
            except (TypeError, ValueError):
                continue
            ex = extra.get(pid) or {}
            rows.append((record["source"], int(record["season"]), str(pid), a,
                         draft_type, qb_format, ppr_num, meta.get("te_premium"),
                         num_teams, scope, ex.get("min_pick"), ex.get("max_pick"),
                         ex.get("draft_pct")))
        if not rows:
            return
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO adp_snapshots
                        (source, season, player_id, adp, draft_type, qb_format,
                         ppr, te_premium, num_teams, source_scope,
                         min_pick, max_pick, draft_pct, collected_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, NOW())
                    ON CONFLICT (source, season, player_id, draft_type, qb_format)
                    DO UPDATE SET adp = EXCLUDED.adp, ppr = EXCLUDED.ppr,
                        te_premium = EXCLUDED.te_premium, num_teams = EXCLUDED.num_teams,
                        source_scope = EXCLUDED.source_scope, min_pick = EXCLUDED.min_pick,
                        max_pick = EXCLUDED.max_pick, draft_pct = EXCLUDED.draft_pct,
                        collected_at = NOW()
                    """,
                    rows,
                )
    except Exception:
        logger.debug("adp_service: adp_snapshots DB mirror skipped", exc_info=True)


# ── Central refresh of the global feeds ───────────────────────────────────────
def refresh_global_adp_sources(season: int) -> dict:
    """Fetch every tokenless global feed and persist its snapshot. For the daily
    cron and post-deploy warmup. Each provider is isolated: one failing never
    affects the others, and an empty fetch keeps the last good snapshot. Returns
    a per-source summary."""
    return _live_fetch_global_sources(("yahoo", "espn", "mfl"), int(season))


# ── Unified min-sample floors for ADP consumers (Batch 3, 2026-12-23) ──────
# One floor per USE, named here so no consumer hardcodes its own number:
#   * DISPLAY floor (20): boards / rankings / Draft Database segment views --
#     a player needs 20 segment picks before his ADP is shown as a market price.
#   * GRADING floor (40): anything that feeds a grade (draft-grades endpoint,
#     prospect class-strength) -- grades need the tighter floor.
# Deliberate exceptions (load-bearing for a different purpose, do NOT unify):
#   * BRFANTASY_LIVE_MIN_SAMPLES = 5 -- the Live ADP window is only 14 days;
#     a 20/40 floor would empty most live segments. Live is display-only and
#     never blended into Consensus or a grade.
#   * app.py's league-players crawl overlay passes 10 (startup) / 5 (rookie):
#     that map is a coverage FALLBACK under Sleeper's primary ADP in the pool
#     payload (thin rookie segments have a median sample of ~30, so a 20
#     floor would drop most of the rookie pool's fallback coverage). It feeds
#     display fields, not grades directly.
ADP_DISPLAY_MIN_SAMPLES = 20
ADP_GRADING_MIN_SAMPLES = 40


def fetch_league_adp_from_db(
    is_sf: bool,
    season: int,
    draft_type: str,
    min_samples: int = ADP_GRADING_MIN_SAMPLES,
) -> dict:
    """
    Pull ADP from real league draft data aggregated across standard league sizes
    (8–16 teams).  Returns sleeper_id -> {adp_rank, avg_pick, std_pick,
    sample_size, position} or empty dict when data is sparse.

    ``std_pick`` is the REAL pooled dispersion of the player's pick across
    sizes (Batch 3): each size's (avg_pick, std_pick) is size-normalized to
    a round position, pooled with the standard within+between variance
    identity, and rescaled to the 12-team reference pick scale. Postgres
    STDDEV is a sample stddev (n-1); the pooling treats it as the size's
    variance directly, which is exact in the large-n limit and a negligible
    approximation at these sample sizes. It was hardcoded 0 before Batch 3.
    """
    try:
        from utils.paths import DATA_DIR
        import json as _json

        prefix = f"league_adp_{draft_type}_{'sf' if is_sf else '1qb'}_{season}"
        cache_path = DATA_DIR / f"{prefix}.json"
        # Also search for dated variants (e.g. league_adp_rookie_sf_2026_2026-05-14.json)
        # and prefer the most recent one if the undated file doesn't exist
        if not cache_path.exists():
            import glob as _glob
            dated = sorted(_glob.glob(str(DATA_DIR / f"{prefix}_*.json")))
            if dated:
                cache_path = type(DATA_DIR)(dated[-1])
        if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 86400:
            try:
                with open(cache_path) as _cf:
                    return _json.load(_cf)
            except Exception:
                logger.warning("adp_service: corrupt cache at %s, rebuilding", cache_path)

        from dashboard_services.db import get_conn
        with get_conn() as conn:
            # Size-normalize before combining across league sizes: a raw pick
            # number is not comparable between a 10- and a 14-team draft (pick 24
            # is round 3 in one, round 2 in the other). Convert each size's row to
            # a round position (avg_pick / num_teams), sample-weight across sizes,
            # then rescale to a reference 12-team pick so avg_pick stays an
            # overall-pick number for callers. Ordering by the round position is
            # equivalent to ordering by the rescaled pick (monotonic).
            rows = conn.execute(
                """
                SELECT
                    da.player_id,
                    SUM((da.avg_pick / da.num_teams::numeric) * da.sample_size)
                        / NULLIF(SUM(da.sample_size), 0) AS norm_round,
                    SUM((POWER(da.std_pick / da.num_teams::numeric, 2)
                         + POWER(da.avg_pick / da.num_teams::numeric, 2))
                        * da.sample_size)
                        / NULLIF(SUM(da.sample_size), 0) AS norm_m2,
                    SUM(da.sample_size) AS sample_size
                FROM draft_adp da
                WHERE da.draft_type   = %s
                  AND da.season       = %s
                  AND da.is_superflex = %s
                  AND da.num_teams BETWEEN 8 AND 16
                GROUP BY da.player_id
                HAVING SUM(da.sample_size) >= %s
                ORDER BY norm_round ASC
                """,
                (draft_type, season, is_sf, min_samples),
            ).fetchall()

        if not rows:
            return {}

        player_ids = [r["player_id"] for r in rows]
        pos_map: Dict[str, str] = {}
        try:
            with get_conn() as conn:
                pv_rows = conn.execute(
                    "SELECT player_id, position FROM player_values WHERE player_id = ANY(%s)",
                    (player_ids,),
                ).fetchall()
                pos_map = {r["player_id"]: (r["position"] or "").upper() for r in pv_rows}
        except Exception:
            logger.warning("adp_service: failed to load position map", exc_info=True)

        result: dict = {}
        pos_counters: Dict[str, int] = {}
        for rank, row in enumerate(rows, start=1):
            pid = str(row["player_id"])
            pos = pos_map.get(pid, "")
            pos_counters[pos] = pos_counters.get(pos, 0) + 1
            try:
                _overall = float(row["norm_round"]) * _CRAWLER_REF_SIZE
            except (TypeError, ValueError):
                _overall = float(rank)
            # Pooled std on the same 12-team scale: Var = E[x^2] - E[x]^2
            # over the size-normalized round positions. Missing m2 (older
            # cached fakes) degrades to 0.0, never an error.
            _std = 0.0
            try:
                _m2 = row.get("norm_m2") if hasattr(row, "get") else None
                if _m2 is not None:
                    _var = float(_m2) - float(row["norm_round"]) ** 2
                    _std = (max(0.0, _var) ** 0.5) * _CRAWLER_REF_SIZE
            except (TypeError, ValueError):
                _std = 0.0
            result[pid] = {
                "adp_rank":    rank,
                "avg_pick":    _overall or float(rank),
                "std_pick":    round(_std, 2),
                "pos_rank":    pos_counters[pos],
                "position":    pos,
                "sample_size": int(row["sample_size"] or 0),
            }

        try:
            _atomic_json_write(cache_path, result)
        except Exception:
            logger.warning("adp_service: failed to write cache to %s", cache_path, exc_info=True)
        return result
    except Exception:
        logger.exception("adp_service: fetch_league_adp_from_db failed (sf=%s, season=%s, type=%s)", is_sf, season, draft_type)
        return {}


def fetch_sleeper_adp(season: int) -> dict:
    """Per-player ADP from Sleeper's own projections API (api.sleeper.com).

    Sleeper's season projection objects carry ADP fields (adp_ppr, adp_2qb,
    adp_dynasty_ppr, adp_dynasty_2qb, adp_dynasty_half_ppr, adp_rookie, ...).
    Returns sleeper_id -> {field: value}. Cached daily; {} on any failure so the
    caller can fall back. Server-reachable (unlike FantasyCalc/DraftSharks).
    """
    import json as _json
    from datetime import date
    from utils.paths import DATA_DIR

    cache_path = DATA_DIR / f"sleeper_adp_{season}_{date.today().isoformat()}.json"
    if cache_path.exists():
        try:
            with open(cache_path) as _f:
                return _json.load(_f)
        except Exception:
            logger.warning("adp_service: corrupt Sleeper ADP cache at %s, rebuilding", cache_path)

    url = (
        f"https://api.sleeper.com/projections/nfl/{season}"
        "?season_type=regular&order_by=adp_ppr"
        "&position[]=QB&position[]=RB&position[]=WR&position[]=TE&position[]=K&position[]=DEF"
    )
    try:
        import requests as _req
        resp = _req.get(url, timeout=20, headers={"User-Agent": "fantasy-dashboard/1.0"})
        resp.raise_for_status()
        data = resp.json()
    except Exception as _exc:
        logger.warning("adp_service: Sleeper ADP fetch failed (season=%s): %s", season, _exc)
        return {}

    _KEYS = (
        "adp_std", "adp_ppr", "adp_half_ppr", "adp_2qb",
        "adp_dynasty_std", "adp_dynasty_ppr", "adp_dynasty_half_ppr", "adp_dynasty_2qb",
        "adp_rookie", "adp_dynasty_rookie",
    )
    out: dict = {}
    for _item in (data or []):
        if not isinstance(_item, dict):
            continue
        _pid = str(_item.get("player_id") or "")
        _st = _item.get("stats") or {}
        if not _pid or not isinstance(_st, dict):
            continue
        _row = {}
        for _k in _KEYS:
            _v = _st.get(_k)
            if _v is not None:
                try:
                    _row[_k] = float(_v)
                except (TypeError, ValueError):
                    logger.debug("suppressed exception", exc_info=True)
        if _row:
            out[_pid] = _row
    try:
        _atomic_json_write(cache_path, out)
    except Exception:
        logger.warning("adp_service: failed to write Sleeper ADP cache to %s", cache_path, exc_info=True)
    return out


def build_model_adp_fallback(is_sf: bool, season: int, filter_undrafted: bool = False) -> dict:
    """
    Build a value-based board from our own model when external ADP is unavailable.
    Returns sleeper_id -> {adp_rank, pos_rank, position}.
    """
    try:
        from dashboard_services.db import get_conn
        value_col = "COALESCE(calibrated_value_sf, value_sf)" if is_sf \
                    else "COALESCE(calibrated_value_1qb, value_1qb)"
        undrafted_clause = "AND rp.draft_confirmed = TRUE" if filter_undrafted else ""
        with get_conn() as _conn:
            rows = _conn.execute(
                f"""
                SELECT rp.sleeper_id, rp.position,
                       {value_col} AS val
                FROM rookie_prospects rp
                LEFT JOIN player_values pv ON pv.player_id = rp.sleeper_id
                WHERE rp.draft_class_year = %s
                  AND rp.sleeper_id IS NOT NULL
                  {undrafted_clause}
                ORDER BY {value_col} DESC NULLS LAST
                """,
                (season,)
            ).fetchall()

        result: dict = {}
        pos_counters: dict = {}
        for rank, row in enumerate(rows, start=1):
            sid = str(row["sleeper_id"])
            pos = str(row["position"] or "").upper()
            pos_counters[pos] = pos_counters.get(pos, 0) + 1
            result[sid] = {
                "adp_rank": rank,
                "pos_rank":  pos_counters[pos],
                "position":  pos,
            }
        return result
    except Exception:
        logger.exception("adp_service: build_model_adp_fallback failed (sf=%s, season=%s)", is_sf, season)
        return {}


# ── Unified market-ADP resolver ──────────────────────────────────────────────
# One entry point every surface (keeper tool, rankings, draft room) uses to ask
# for ADP, so the source and scoring axis are chosen in one place instead of ad
# hoc per consumer. New sources (e.g. a replacement dynasty/rookie feed) slot in
# as another adapter below and get registered in ADP_SOURCES.

# Sleeper projection ADP fields per (scoring_type, is_superflex), most- to
# least-preferred.
_SLEEPER_ADP_FIELDS = {
    ("redraft", False): ("adp_ppr", "adp_half_ppr", "adp_std"),
    ("redraft", True):  ("adp_2qb", "adp_ppr", "adp_half_ppr", "adp_std"),
    ("dynasty", False): ("adp_dynasty_ppr", "adp_dynasty_half_ppr", "adp_dynasty_std"),
    ("dynasty", True):  ("adp_dynasty_2qb", "adp_dynasty_ppr", "adp_dynasty_half_ppr", "adp_dynasty_std"),
    # Most classes have no rookie-specific Sleeper ADP, but Sleeper does price the
    # rookies in its overall dynasty startup ADP. Fall back to that so the rookie
    # board isn't empty; the caller ranks the rookies among themselves (restrict_ids
    # + as_rank) to turn those overall picks into a clean 1..N rookie board.
    ("rookie", False):  ("adp_dynasty_rookie", "adp_rookie",
                         "adp_dynasty_ppr", "adp_dynasty_half_ppr", "adp_dynasty_std"),
    ("rookie", True):   ("adp_dynasty_rookie", "adp_rookie",
                         "adp_dynasty_2qb", "adp_dynasty_ppr", "adp_dynasty_half_ppr", "adp_dynasty_std"),
}

# Which market sources are valid per scoring axis, and which feed Consensus.
# Only sources with verified capability on an axis appear:
#   redraft -- Sleeper, ESPN (global), Yahoo (global), MFL (global PPR), BR Fantasy.
#   dynasty -- Sleeper, BR Fantasy. ESPN/Yahoo/MFL global feeds are redraft-only
#             and are deliberately excluded from dynasty (never mix redraft ADP
#             into a dynasty market). MFL exposes no verified dynasty ADP filter.
#   rookie  -- Sleeper, BR Fantasy. MFL has no verified rookie ADP filter.
# The globals (espn/yahoo/mfl) are retrieved on the request path the same way
# Sleeper is (cache, then fetch) and BR Fantasy is (shared DB), so they stay
# visible after a web deploy whose local disk starts empty.
#
# ``brfantasy_live`` (past-14-days observed drafts) is selector-only -- see
# ADP_SELECTOR_EXTRA. Including it in Consensus would double-count recent
# drafts already present in season-long BR Fantasy. Other platforms (Sleeper /
# ESPN / Yahoo / MFL) publish season/global snapshots with no pick-level
# recency window, so Live ADP is BR Fantasy-native.
ADP_SOURCES = {
    "redraft": ("sleeper", "espn", "yahoo", "mfl", "brfantasy"),
    "dynasty": ("sleeper", "brfantasy"),
    "rookie":  ("sleeper", "brfantasy"),
}

# Extra sources offered in selector UIs but never blended into Consensus.
ADP_SELECTOR_EXTRA = {
    "redraft": ("brfantasy_live",),
    "dynasty": ("brfantasy_live",),
    "rookie":  ("brfantasy_live",),
}

# Human labels for the ADP sources, for source-selector UIs.
ADP_SOURCE_LABELS = {
    "sleeper":         "Sleeper",
    "espn":            "ESPN",
    "yahoo":           "Yahoo",
    "mfl":             "MFL",
    "brfantasy":       "BR Fantasy",
    "brfantasy_live":  "BR Fantasy Live (14d)",
    "consensus":       "Consensus",
}

# Default rolling window for Live ADP (days).
BRFANTASY_LIVE_DAYS = 14
# Lower sample floor than season-long (20): a 14-day window has fewer drafts.
BRFANTASY_LIVE_MIN_SAMPLES = 5

# resolver scoring axis -> draft_adp.draft_type produced by the BR Fantasy crawler.
_CRAWLER_DRAFT_TYPE = {"dynasty": "startup", "redraft": "redraft", "rookie": "rookie"}

# Reference league size the crawler's size-normalized ADP is rescaled onto, so
# the output reads as an overall pick in a standard 12-team draft.
_CRAWLER_REF_SIZE = 12


# Global feeds that only make sense in a selector once they actually have data.
# (_GLOBAL_SNAPSHOT_SOURCES is defined with the snapshot store above.)


def adp_source_options(scoring_type: str, season: Optional[int] = None):
    """[(value, label)] of the sources valid for a scoring axis, plus Consensus.

    Drives the source-selector dropdowns so each surface offers exactly the
    sources that make sense for what is being drafted (Yahoo/ESPN/MFL redraft
    only, BR Fantasy on every axis, BR Fantasy Live on every axis).

    When ``season`` is given, a global snapshot-backed source (ESPN/Yahoo/MFL) is
    hidden unless it actually has a non-empty snapshot for that season -- so a
    selector never offers a source that would return nothing (Priority 4). Always-
    on sources (Sleeper, BR Fantasy, BR Fantasy Live) and Consensus are never
    gated. With ``season=None`` every configured source is listed (legacy
    behavior).

    A season-gated call also warms the global snapshots (DB, then live) so the
    dropdown is not empty just because this container's disk is fresh.

    ``brfantasy_live`` is appended after season-long BR Fantasy and is never
    part of Consensus (see ADP_SELECTOR_EXTRA)."""
    st = scoring_type if scoring_type in ADP_SOURCES else "redraft"
    values = ["consensus", *ADP_SOURCES[st], *ADP_SELECTOR_EXTRA.get(st, ())]
    season_int: Optional[int] = None
    if season is not None:
        try:
            season_int = int(season)
        except (TypeError, ValueError):
            season_int = None
    if season_int is not None:
        if st == "redraft":
            try:
                ensure_global_adp_snapshots(season_int)
            except Exception:
                logger.debug("adp_service: global ADP ensure skipped", exc_info=True)
        values = [v for v in values
                  if v not in _GLOBAL_SNAPSHOT_SOURCES
                  or snapshot_adp_map(v, st, season_int)]
    return [(v, ADP_SOURCE_LABELS.get(v, v.title())) for v in values]


# Sleeper's projection ADP fields report 999 for players it has no draft data
# for (undrafted / no ADP). It is a sentinel, not a real pick, so treat anything
# at or above it as missing - otherwise every rookie without a Sleeper ADP shows
# a literal "ADP 999.0", and consensus blends those identical 999s against
# real sources and produces nonsense.
_SLEEPER_UNDRAFTED_ADP = 999.0


def _adp_overall_from_row(row: dict, fields) -> Optional[float]:
    for f in fields:
        v = (row or {}).get(f)
        try:
            if v is not None and 0 < float(v) < _SLEEPER_UNDRAFTED_ADP:
                return float(v)
        except (TypeError, ValueError):
            continue
    return None


def _sleeper_adp_source(season: int, is_sf: bool, scoring_type: str) -> Dict[str, float]:
    fields = _SLEEPER_ADP_FIELDS.get((scoring_type, is_sf)) or _SLEEPER_ADP_FIELDS[("redraft", is_sf)]
    out: Dict[str, float] = {}
    for pid, row in (fetch_sleeper_adp(int(season)) or {}).items():
        ov = _adp_overall_from_row(row, fields)
        if ov:
            out[str(pid)] = ov
    return out


def fetch_crawler_adp(season: int, is_sf: bool, scoring_type: str,
                      min_samples: int = ADP_DISPLAY_MIN_SAMPLES) -> Dict[str, float]:
    """canonical id -> average draft pick from the draft-crawler aggregate table.

    The crawler stores one ``draft_adp`` row per
    (player, draft_type, season, is_superflex, num_teams). We report the raw
    ``avg_pick`` (overall pick number), sample-size-weighted across the drafts a
    player appears in, so it reads on the same scale as other ADP feeds. Formats
    stay separate: dynasty and rookie are distinct markets (and distinct axes),
    never blended together.

    Dynasty startup, rookie, and keeper/redraft drafts are crawled. Falls back to
    the latest season with data when the requested season is empty (early in a
    season the startups are sparse). Empty on any failure."""
    draft_type = _CRAWLER_DRAFT_TYPE.get(scoring_type)
    if not draft_type:
        return {}

    _ck = (int(season), bool(is_sf), scoring_type, int(min_samples))
    _cached = _CRAWLER_ADP_CACHE.get(_ck)
    if _cached is not None and (time.time() - _cached[0]) < _CRAWLER_ADP_TTL:
        return _cached[1]

    # Single-flight the compute. If another thread is already running it and it
    # takes a while, don't pile up (which would exhaust the worker's threads and
    # make unrelated requests fail) -- serve a stale entry if we have one, else
    # empty so the caller falls back to Sleeper-only.
    if not _CRAWLER_ADP_LOCK.acquire(timeout=3.0):
        return _cached[1] if _cached is not None else {}
    try:
        # Re-check: another thread may have filled the cache while we waited.
        _fresh = _CRAWLER_ADP_CACHE.get(_ck)
        if _fresh is not None and (time.time() - _fresh[0]) < _CRAWLER_ADP_TTL:
            return _fresh[1]

        try:
            from dashboard_services.db import get_conn

            def _query(season_val: int):
                with get_conn() as conn:
                    return conn.execute(
                        """
                        SELECT
                            player_id,
                            SUM(avg_pick * sample_size)
                                / NULLIF(SUM(sample_size), 0) AS avg_pick,
                            SUM(sample_size) AS n
                        FROM draft_adp
                        WHERE draft_type   = %s
                          AND season       = %s
                          AND is_superflex = %s
                          AND num_teams BETWEEN 8 AND 18
                        GROUP BY player_id
                        HAVING SUM(sample_size) >= %s
                        ORDER BY avg_pick ASC
                        """,
                        (draft_type, season_val, is_sf, min_samples),
                    ).fetchall()

            rows = _query(int(season))
            if not rows:
                with get_conn() as conn:
                    latest = conn.execute(
                        "SELECT MAX(season) AS s FROM draft_adp "
                        "WHERE draft_type = %s AND is_superflex = %s",
                        (draft_type, is_sf),
                    ).fetchone()
                latest_season = latest and latest["s"]
                if latest_season and int(latest_season) != int(season):
                    rows = _query(int(latest_season))

            out: Dict[str, float] = {}
            for r in rows or []:
                _ap = r["avg_pick"]
                if _ap is None:
                    continue
                try:
                    out[str(r["player_id"])] = float(_ap)
                except (TypeError, ValueError):
                    continue
            _CRAWLER_ADP_CACHE[_ck] = (time.time(), out)
            return out
        except Exception:
            logger.debug("adp_service: crawler ADP source failed", exc_info=True)
            return {}
    finally:
        _CRAWLER_ADP_LOCK.release()


def fetch_crawler_adp_live(
    season: int,
    is_sf: bool,
    scoring_type: str,
    *,
    days: int = BRFANTASY_LIVE_DAYS,
    min_samples: int = BRFANTASY_LIVE_MIN_SAMPLES,
) -> Dict[str, float]:
    """canonical id -> avg pick from BR Fantasy drafts in the past ``days``.

    Aggregates raw ``draft_adp_picks`` joined to drafts whose
    ``draft_started_at`` (preferred) or ``crawled_at`` (fallback for rows not
    yet backfilled) falls inside the rolling window. Preferring start time
    keeps a historical crawl backfill from flooding Live ADP.

    Unlike season-long ``fetch_crawler_adp``, this does **not** fall back to an
    older season -- an empty recent window means no live signal. Selector-only;
    never blended into Consensus.
    """
    draft_type = _CRAWLER_DRAFT_TYPE.get(scoring_type)
    if not draft_type:
        return {}
    try:
        days_i = max(1, int(days))
    except (TypeError, ValueError):
        days_i = BRFANTASY_LIVE_DAYS
    try:
        min_i = max(1, int(min_samples))
    except (TypeError, ValueError):
        min_i = BRFANTASY_LIVE_MIN_SAMPLES

    _ck = ("live", int(season), bool(is_sf), scoring_type, days_i, min_i)
    _cached = _CRAWLER_ADP_CACHE.get(_ck)
    if _cached is not None and (time.time() - _cached[0]) < _CRAWLER_ADP_TTL:
        return _cached[1]

    if not _CRAWLER_ADP_LOCK.acquire(timeout=3.0):
        return _cached[1] if _cached is not None else {}
    try:
        _fresh = _CRAWLER_ADP_CACHE.get(_ck)
        if _fresh is not None and (time.time() - _fresh[0]) < _CRAWLER_ADP_TTL:
            return _fresh[1]
        try:
            from dashboard_services.db import get_conn
            with get_conn() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        p.player_id,
                        AVG(p.pick_no::numeric) AS avg_pick,
                        COUNT(*) AS n
                    FROM draft_adp_picks p
                    JOIN draft_adp_drafts d ON d.draft_id = p.draft_id
                    WHERE d.draft_type   = %s
                      AND d.season       = %s
                      AND d.is_superflex = %s
                      AND COALESCE(d.num_teams, 12) BETWEEN 8 AND 18
                      AND COALESCE(d.draft_started_at, d.crawled_at)
                            >= NOW() - make_interval(days => %s)
                    GROUP BY p.player_id
                    HAVING COUNT(*) >= %s
                    ORDER BY avg_pick ASC
                    """,
                    (draft_type, int(season), is_sf, days_i, min_i),
                ).fetchall()
            out: Dict[str, float] = {}
            for r in rows or []:
                _ap = r["avg_pick"]
                if _ap is None:
                    continue
                try:
                    out[str(r["player_id"])] = float(_ap)
                except (TypeError, ValueError):
                    continue
            _CRAWLER_ADP_CACHE[_ck] = (time.time(), out)
            return out
        except Exception:
            logger.debug("adp_service: live crawler ADP failed", exc_info=True)
            return {}
    finally:
        _CRAWLER_ADP_LOCK.release()


# ── Segment-rich crawler ADP (Draft Database) ─────────────────────────────
# fetch_crawler_adp / fetch_crawler_adp_live above return id -> avg-pick
# dicts blended across team sizes 8-18 for the rankings surfaces. The
# Draft Database needs the same two bases cut by ONE exact segment, with
# the full row (avg round, std dev, sample size, high/low pick). These
# functions are that cut, and they are the single source of truth for
# both bases' floors and windows: season rows require min_samples = 20
# (the fetch_crawler_adp floor) and live rows use the BRFANTASY_LIVE_*
# window/floor. Unlike the dict functions, they take the crawler's
# stored draft_type ("startup" / "rookie" / "redraft") directly, not
# the resolver scoring axis. num_teams=None blends across sizes 8-18
# (sample-weighted, like fetch_crawler_adp; std_pick is then None --
# a blended stddev would not be honest).
#
# Cached exactly like fetch_crawler_adp above (600s TTL + single-flight
# lock): the Draft Database ADP view re-asks for the same segment on
# every view and filter change, and each uncached ask re-ran the
# segment GROUP BY plus the percentile_disc pick-range scan over the
# whole segment. The underlying crawl data changes at most daily, so a
# 600s window cannot go meaningfully stale.
_SEGMENT_DRAFT_TYPES = ("startup", "rookie", "redraft")
_SEGMENT_LIMIT = 300

# ── Live-window stabilization for thin segments ─────────────────────
# A next-season segment in its offseason formation period prices off
# a trickle: the 2027 startup segments held 13-43 drafts in the last
# 14 days of December 2026, and a 14-day window over that few drafts
# wobbles -- one extra draft can move a mid-round player's "market
# price" by rounds. Two stabilizers, both honest about what they do:
#
# 1. A wider window: a next-season segment in its formation period
#    (December through February, per the season calendar below) gets
#    a 30-day Live window instead of 14. The basis line quotes the
#    window actually used, so nothing is silently widened.
BRFANTASY_LIVE_DAYS_NEXT_SEASON = 30
#
# 2. Shrinkage: a Live row's ADP is pulled toward the same segment's
#    season-aggregate ADP, weighted by the player's window sample
#    (see ADP_SHRINKAGE_K / shrink_adp_value below), so a player the
#    window barely saw prices near his established market and a
#    player with a deep window sample keeps his window price.


def live_adp_window_days(season, on_date=None) -> int:
    """Live ADP window length (days) for one segment's season.

    BRFANTASY_LIVE_DAYS (14) everywhere, EXCEPT a next-season segment
    in its offseason formation period, which gets
    BRFANTASY_LIVE_DAYS_NEXT_SEASON (30). "Next season" and the
    formation period follow the codebase's season calendar
    (utils.nfl.calendar_nfl_season: a season spans September of its
    year through February of the next): the segment's season is the
    one after the calendar season containing ``on_date`` (today by
    default), and the formation period is December through February
    -- the same boundary utils.draft_db_grades.grading_segment_season
    uses to call a December startup a next-season draft. Current-
    and past-season segments, and next-season segments before
    December, keep 14 days exactly. Never raises."""
    try:
        season_i = int(season)
    except (TypeError, ValueError):
        return BRFANTASY_LIVE_DAYS
    try:
        from datetime import datetime, timezone

        from utils.nfl import calendar_nfl_season
        day = on_date or datetime.now(timezone.utc).date()
        if season_i != calendar_nfl_season(day) + 1:
            return BRFANTASY_LIVE_DAYS
        if day.month == 12 or day.month <= 2:
            return BRFANTASY_LIVE_DAYS_NEXT_SEASON
    except Exception:
        logger.debug("adp_service: live window rule failed", exc_info=True)
    return BRFANTASY_LIVE_DAYS


# Shrinkage strength, in pseudo-drafts at the aggregate price. k=10
# means a player's window ADP counts once for every draft the window
# actually saw him in, plus 10 phantom drafts at his season-aggregate
# ADP: at n=5 the aggregate carries 2/3 of the weight (a thin window
# cannot out-shout the established market), at n=40 it carries 1/5,
# and at n=200 ~5% (a deep window is a real market and barely moves).
ADP_SHRINKAGE_K = 10


def shrink_adp_value(window_adp, aggregate_adp, sample_size,
                     k: int = ADP_SHRINKAGE_K):
    """One player's window ADP shrunk toward his season aggregate:
    (n * window + k * aggregate) / (n + k), n = window sample size.

    A missing window or aggregate value returns the window value
    unchanged -- shrinkage stabilizes a price, it never invents or
    drops one."""
    try:
        w = float(window_adp)
    except (TypeError, ValueError):
        return window_adp
    try:
        a = float(aggregate_adp)
    except (TypeError, ValueError):
        return window_adp
    try:
        n = max(0, int(sample_size or 0))
    except (TypeError, ValueError):
        n = 0
    try:
        kk = max(0, int(k))
    except (TypeError, ValueError):
        kk = ADP_SHRINKAGE_K
    if n + kk <= 0:
        return window_adp
    return (n * w + kk * a) / (n + kk)


def _shrink_live_rows(rows, aggregate_rows):
    """Shrink Live segment rows toward the segment's season aggregate
    (in place) and re-sort by the shrunk ADP. avg_round scales by the
    same ratio as the pick so a row never shows a round that disagrees
    with its ADP. Players with no aggregate row keep their window ADP
    untouched. Returns the rows."""
    agg = {}
    for r in aggregate_rows or []:
        if r.get("adp") is not None:
            agg[str(r.get("player_id"))] = r["adp"]
    if not agg:
        return rows
    for r in rows:
        target = agg.get(str(r.get("player_id")))
        if target is None or r.get("adp") is None:
            continue
        raw = r["adp"]
        shrunk = shrink_adp_value(raw, target, r.get("sample_size"))
        if shrunk is None or shrunk == raw:
            continue
        if r.get("avg_round") is not None and raw:
            r["avg_round"] = round(r["avg_round"] * shrunk / raw, 2)
        r["adp"] = round(float(shrunk), 2)
    rows.sort(key=lambda r: (r["adp"] is None,
                             r["adp"] if r["adp"] is not None else 0.0))
    return rows
_SEGMENT_CACHE: Dict[tuple, tuple] = {}
_SEGMENT_CACHE_TTL = _CRAWLER_ADP_TTL  # 600s, same window as fetch_crawler_adp
_SEGMENT_LOCK = threading.Lock()


def _segment_cached(key: tuple, compute, fallback):
    """fetch_crawler_adp's cache + single-flight pattern for segments.

    On a lock timeout, serve a stale entry if one exists, else the
    fallback (the uncached functions already fail soft to [] / 0, so a
    stampede degrades to the pre-cache behavior, never an error)."""
    hit = _SEGMENT_CACHE.get(key)
    if hit is not None and (time.time() - hit[0]) < _SEGMENT_CACHE_TTL:
        return hit[1]
    if not _SEGMENT_LOCK.acquire(timeout=3.0):
        return hit[1] if hit is not None else fallback
    try:
        fresh = _SEGMENT_CACHE.get(key)
        if fresh is not None and (time.time() - fresh[0]) < _SEGMENT_CACHE_TTL:
            return fresh[1]
        out = compute()
        _SEGMENT_CACHE[key] = (time.time(), out)
        return out
    finally:
        _SEGMENT_LOCK.release()


def _segment_row(r, drafts=None) -> dict:
    def _f(key):
        v = r.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def _i(key):
        v = r.get(key)
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "player_id": str(r.get("player_id")),
        "adp": _f("avg_pick"),
        "avg_round": _f("avg_round"),
        "std_pick": _f("std_pick"),
        "sample_size": _i("sample_size") or 0,
        "high_pick": _i("high_pick"),
        "low_pick": _i("low_pick"),
        "drafts": drafts if drafts is not None else _i("drafts"),
    }


def _segment_hilo(conn, season: int, is_sf: bool, draft_type: str,
                  num_teams, player_ids) -> dict:
    """player_id -> pick-range row for the segment's drafts. draft_adp
    stores no pick range, so high/low come from draft_adp_picks,
    restricted to the players a floored query actually returned. The
    range is TRIMMED (5th/95th percentile, percentile_disc so both ends
    are real observed picks): with ~1,400 drafts in a segment, one fluke
    draft where a star fell to pick 25 cannot set his low -- the range
    shows where he realistically goes, the middle 90% of drafts."""
    if not player_ids:
        return {}
    teams_sql = "AND d.num_teams = %s " if num_teams else ""
    params = [draft_type, int(season), bool(is_sf)]
    if num_teams:
        params.append(int(num_teams))
    params.append([str(p) for p in player_ids])
    rows = conn.execute(
        f"""
        SELECT p.player_id,
               percentile_disc(0.05) WITHIN GROUP (ORDER BY p.pick_no)
                   AS high_pick,
               percentile_disc(0.95) WITHIN GROUP (ORDER BY p.pick_no)
                   AS low_pick
        FROM draft_adp_picks p
        JOIN draft_adp_drafts d ON d.draft_id = p.draft_id
        WHERE d.draft_type = %s AND d.season = %s AND d.is_superflex = %s
          {teams_sql}
          AND p.player_id = ANY(%s)
        GROUP BY p.player_id
        """,
        params,
    ).fetchall()
    return {str(r["player_id"]): r for r in rows or []}


def fetch_crawler_adp_segment(season: int, is_sf: bool, draft_type: str,
                              num_teams=None,
                              min_samples: int = ADP_DISPLAY_MIN_SAMPLES) -> list:
    """Rich season ADP rows for one segment (600s cache + single-flight;
    see _segment_cached). Returns a copy so callers can never mutate the
    cached rows list."""
    if draft_type not in _SEGMENT_DRAFT_TYPES:
        return []
    try:
        min_i = max(1, int(min_samples))
    except (TypeError, ValueError):
        min_i = ADP_DISPLAY_MIN_SAMPLES
    key = ("season", int(season), bool(is_sf), draft_type,
           int(num_teams) if num_teams else None, min_i)
    out = _segment_cached(
        key,
        lambda: _fetch_crawler_adp_segment_uncached(
            season, is_sf, draft_type, num_teams=num_teams,
            min_samples=min_i),
        [],
    )
    return list(out)


def _segment_raw_rows(conn, season: int, is_sf: bool, draft_type: str,
                      num_teams=None) -> list:
    """Season ADP rows for one segment computed from raw
    draft_adp_picks, the same construction the Live segment serves
    minus its date window. Fallback for segments the draft_adp
    aggregate cannot serve (see _fetch_crawler_adp_segment_uncached):
    the aggregate is rebuilt by the daily compute_adp pass and lags
    or skips young segments -- the 2027 1QB startup segment's stored
    rows carried sample_size 1-2 per player, so the display floor
    filtered every player out and the ADP view served an empty list
    for a segment with dozens of real drafts.

    The per-player floor scales with the segment instead of the
    flat display floor: a player must appear in at least a quarter
    of the segment's drafts (at least 2, never more than
    ADP_DISPLAY_MIN_SAMPLES), so a thin segment still serves its
    real market while a one-draft fluke cannot set a line. Returns
    [] when the segment holds no drafts at all. Row shape matches
    _segment_row, with the segment draft count on each row."""
    if num_teams:
        teams_sql = "AND d.num_teams = %s "
        seg_params = [draft_type, int(season), bool(is_sf), int(num_teams)]
    else:
        teams_sql = "AND COALESCE(d.num_teams, 12) BETWEEN 8 AND 18 "
        seg_params = [draft_type, int(season), bool(is_sf)]
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM draft_adp_drafts d "
        "WHERE d.draft_type = %s AND d.season = %s AND d.is_superflex = %s "
        f"{teams_sql}",
        seg_params,
    ).fetchone()
    seg_drafts = int(row["n"]) if row and row.get("n") is not None else 0
    if seg_drafts <= 0:
        return []
    floor = max(2, min(ADP_DISPLAY_MIN_SAMPLES, -(-seg_drafts // 4)))
    rows = conn.execute(
        f"""
        SELECT p.player_id,
               ROUND(AVG(p.pick_no)::numeric, 2) AS avg_pick,
               ROUND(STDDEV(p.pick_no)::numeric, 2) AS std_pick,
               ROUND(AVG(p.round)::numeric, 2) AS avg_round,
               percentile_disc(0.05) WITHIN GROUP
                   (ORDER BY p.pick_no) AS high_pick,
               percentile_disc(0.95) WITHIN GROUP
                   (ORDER BY p.pick_no) AS low_pick,
               COUNT(DISTINCT p.draft_id) AS drafts,
               COUNT(*) AS sample_size
        FROM draft_adp_picks p
        JOIN draft_adp_drafts d ON d.draft_id = p.draft_id
        WHERE d.draft_type = %s AND d.season = %s
          AND d.is_superflex = %s
          {teams_sql}
        GROUP BY p.player_id
        HAVING COUNT(*) >= %s
        ORDER BY avg_pick ASC
        LIMIT %s
        """,
        [*seg_params, floor, _SEGMENT_LIMIT],
    ).fetchall()
    return [_segment_row(r, drafts=seg_drafts) for r in rows or []]


def _fetch_crawler_adp_segment_uncached(season: int, is_sf: bool,
                                        draft_type: str, num_teams=None,
                                        min_samples: int = ADP_DISPLAY_MIN_SAMPLES) -> list:
    """Rich season ADP rows for one segment from the draft_adp table.

    Row shape: {player_id, adp, avg_round, std_pick, sample_size,
    high_pick, low_pick, drafts}. Only players with at least
    ``min_samples`` drafts in the segment appear (default 20, the
    fetch_crawler_adp floor), ordered by ADP, capped at 300. Empty on
    any failure.

    When the aggregate yields NO rows but the segment itself holds
    drafts, the rows are computed from raw draft_adp_picks instead
    (_segment_raw_rows): the aggregate table is a cache of exactly
    that computation, and a segment it has not caught up with (a new
    season's early drafts, whose stored rows sit under the display
    floor) must not render as a segment with no market. A segment
    with genuinely no drafts still returns []."""
    if draft_type not in _SEGMENT_DRAFT_TYPES:
        return []
    try:
        min_i = max(1, int(min_samples))
    except (TypeError, ValueError):
        min_i = ADP_DISPLAY_MIN_SAMPLES
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            if num_teams:
                rows = conn.execute(
                    """
                    SELECT player_id, avg_pick, std_pick, avg_round,
                           sample_size
                    FROM draft_adp
                    WHERE draft_type = %s AND season = %s
                      AND is_superflex = %s AND num_teams = %s
                      AND sample_size >= %s
                    ORDER BY avg_pick ASC
                    LIMIT %s
                    """,
                    (draft_type, int(season), bool(is_sf),
                     int(num_teams), min_i, _SEGMENT_LIMIT),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT player_id,
                           SUM(avg_pick * sample_size)
                               / NULLIF(SUM(sample_size), 0) AS avg_pick,
                           SUM(avg_round * sample_size)
                               / NULLIF(SUM(sample_size), 0) AS avg_round,
                           SUM(sample_size) AS sample_size
                    FROM draft_adp
                    WHERE draft_type = %s AND season = %s
                      AND is_superflex = %s
                      AND num_teams BETWEEN 8 AND 18
                    GROUP BY player_id
                    HAVING SUM(sample_size) >= %s
                    ORDER BY avg_pick ASC
                    LIMIT %s
                    """,
                    (draft_type, int(season), bool(is_sf), min_i,
                     _SEGMENT_LIMIT),
                ).fetchall()
            hilo = _segment_hilo(conn, season, is_sf, draft_type, num_teams,
                                 [r["player_id"] for r in rows or []])
        out = []
        for r in rows or []:
            row = _segment_row(r)
            hr = hilo.get(row["player_id"]) or {}
            row["high_pick"] = hr.get("high_pick")
            row["low_pick"] = hr.get("low_pick")
            try:
                row["high_pick"] = (int(row["high_pick"])
                                    if row["high_pick"] is not None else None)
                row["low_pick"] = (int(row["low_pick"])
                                   if row["low_pick"] is not None else None)
            except (TypeError, ValueError):
                row["high_pick"] = row["low_pick"] = None
            out.append(row)
        if not out:
            with get_conn() as conn:
                return _segment_raw_rows(
                    conn, season, is_sf, draft_type, num_teams=num_teams)
        return out
    except Exception:
        logger.debug("adp_service: segment crawler ADP failed", exc_info=True)
        return []


def fetch_crawler_adp_live_segment(season: int, is_sf: bool,
                                   draft_type: str, num_teams=None,
                                   days: int = BRFANTASY_LIVE_DAYS,
                                   min_samples: int = BRFANTASY_LIVE_MIN_SAMPLES) -> list:
    """Rich Live ADP rows for one segment (600s cache + single-flight;
    see _segment_cached). Returns a copy so callers can never mutate the
    cached rows list."""
    if draft_type not in _SEGMENT_DRAFT_TYPES:
        return []
    try:
        days_i = max(1, int(days))
    except (TypeError, ValueError):
        days_i = BRFANTASY_LIVE_DAYS
    try:
        min_i = max(1, int(min_samples))
    except (TypeError, ValueError):
        min_i = BRFANTASY_LIVE_MIN_SAMPLES
    key = ("live", int(season), bool(is_sf), draft_type,
           int(num_teams) if num_teams else None, days_i, min_i)
    out = _segment_cached(
        key,
        lambda: _fetch_crawler_adp_live_segment_uncached(
            season, is_sf, draft_type, num_teams=num_teams,
            days=days_i, min_samples=min_i),
        [],
    )
    return list(out)


def _fetch_crawler_adp_live_segment_uncached(
        season: int, is_sf: bool, draft_type: str, num_teams=None,
        days: int = BRFANTASY_LIVE_DAYS,
        min_samples: int = BRFANTASY_LIVE_MIN_SAMPLES) -> list:
    """Rich Live ADP rows for one segment from raw draft_adp_picks.

    Same window and floor as fetch_crawler_adp_live (COALESCE
    draft_started_at/crawled_at inside the last ``days``, per-player
    COUNT(*) >= ``min_samples``), plus avg round, std dev, high/low pick
    and per-player draft count. Row shape matches
    fetch_crawler_adp_segment. Before returning, each row's ADP is
    shrunk toward the same segment's season aggregate
    (shrink_adp_value) so a thin window cannot quote one-draft swings
    as market prices; std dev and the high/low range stay the window's
    own observed values. Empty on any failure."""
    if draft_type not in _SEGMENT_DRAFT_TYPES:
        return []
    try:
        days_i = max(1, int(days))
    except (TypeError, ValueError):
        days_i = BRFANTASY_LIVE_DAYS
    try:
        min_i = max(1, int(min_samples))
    except (TypeError, ValueError):
        min_i = BRFANTASY_LIVE_MIN_SAMPLES
    if num_teams:
        teams_sql = "AND d.num_teams = %s "
        params = [draft_type, int(season), bool(is_sf), int(num_teams),
                  days_i, min_i, _SEGMENT_LIMIT]
    else:
        teams_sql = "AND COALESCE(d.num_teams, 12) BETWEEN 8 AND 18 "
        params = [draft_type, int(season), bool(is_sf), days_i, min_i,
                  _SEGMENT_LIMIT]
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT p.player_id,
                       ROUND(AVG(p.pick_no)::numeric, 2) AS avg_pick,
                       ROUND(STDDEV(p.pick_no)::numeric, 2) AS std_pick,
                       ROUND(AVG(p.round)::numeric, 2) AS avg_round,
                       percentile_disc(0.05) WITHIN GROUP
                           (ORDER BY p.pick_no) AS high_pick,
                       percentile_disc(0.95) WITHIN GROUP
                           (ORDER BY p.pick_no) AS low_pick,
                       COUNT(DISTINCT p.draft_id) AS drafts,
                       COUNT(*) AS sample_size
                FROM draft_adp_picks p
                JOIN draft_adp_drafts d ON d.draft_id = p.draft_id
                WHERE d.draft_type = %s AND d.season = %s
                  AND d.is_superflex = %s
                  {teams_sql}
                  AND COALESCE(d.draft_started_at, d.crawled_at)
                        >= NOW() - make_interval(days => %s)
                GROUP BY p.player_id
                HAVING COUNT(*) >= %s
                ORDER BY avg_pick ASC
                LIMIT %s
                """,
                params,
            ).fetchall()
        out = [_segment_row(r) for r in rows or []]
        # Stabilize the window against the same segment's season
        # aggregate (shrink_adp_value): a thin Live window -- a
        # next-season startup segment in December -- otherwise quotes
        # one-draft swings as market prices. The aggregate is read
        # through the uncached segment function on purpose: this runs
        # inside _segment_cached's lock, and the cached wrapper would
        # stall on that lock when the aggregate entry is cold. A
        # failed aggregate read leaves the raw window rows untouched
        # -- shrinkage is a stabilizer, never a gate.
        try:
            aggregate_rows = _fetch_crawler_adp_segment_uncached(
                season, is_sf, draft_type, num_teams=num_teams)
            out = _shrink_live_rows(out, aggregate_rows)
        except Exception:
            logger.debug("adp_service: live segment shrinkage skipped",
                         exc_info=True)
        return out
    except Exception:
        logger.debug("adp_service: live segment crawler ADP failed",
                     exc_info=True)
        return []


# ── Grading ADP basis: date-windowed segment map ─────────────────────
# A draft must be graded against the market that existed when it ran,
# not the full season aggregate: the 2026 startup aggregate is
# dominated by pre-season startups, so a December startup (drafting
# for 2027) got graded against a January market -- the best WR in
# fantasy taken at 1.03 read as a reach because his season-aggregate
# ADP still sat at 8. The grading window is the 90 days BEFORE the
# draft's own start (never after it: a draft cannot be priced by a
# market that did not exist yet), over same-segment drafts (draft
# type, season, SF/1QB, team count). 90 days is long enough to hold a
# stable startup market in-season and through the early offseason,
# short enough that a December draft is not priced by August's board.
# Below GRADING_ADP_WINDOW_MIN_DRAFTS window drafts the exact-size
# window is too thin to price a board, so the window widens to the
# cross-size segment (same type/season/format, any size 8-18); below
# that too, callers fall back to the season aggregate, recording
# which basis was used on the summary.
GRADING_ADP_WINDOW_DAYS = 90
GRADING_ADP_WINDOW_MIN_DRAFTS = 20


def grading_adp_window(conn, *, draft_type: str, season: int,
                       is_superflex: bool, num_teams: int, as_of=None,
                       exclude_draft_id=None):
    """({player_id: avg_pick}, window_draft_count, basis) for one
    draft's grading basis, computed on the caller's connection.

    The map averages pick_no over drafts in the same segment whose
    COALESCE(draft_started_at, crawled_at) falls in the
    GRADING_ADP_WINDOW_DAYS before ``as_of`` (the graded draft's own
    start; NOW() when unknown), excluding the graded draft itself.
    Two levels, in order:

    - exact segment (draft type, season, SF/1QB, team count):
      basis ``"window_90d"``;
    - when that window holds fewer than
      GRADING_ADP_WINDOW_MIN_DRAFTS drafts, the cross-size window
      (same type/season/format, any team size 8-18): basis
      ``"window_90d_xsize"``. Rare segments (14-team Superflex saw
      ONE exact-size draft in its 90-day window) would otherwise
      never grade on a current market at all; the cross-size window
      is the same construction Live ADP already serves.

    The fourth return value is the window's observed-range map
    ({player_id: high_pick}): each player's trimmed earliest pick
    in the window (5th percentile, percentile_disc, so the value is
    a real observed pick that one fluke draft cannot set -- the
    same high_pick the ADP items carry). The grader's
    observed-range exemption reads it (utils/draft_db_grades): a
    pick at or after a player's high_pick demonstrably goes there
    and carries no reach. The draft_adp aggregate does not carry a
    usable range, so the aggregate fallback grades without it.

    Returns ({}, n, None, {}) when both levels are too thin -- the
    caller then falls back to the season aggregate and records that
    basis instead. Never raises: any failure returns
    ({}, 0, None, {})."""
    try:
        teams = int(num_teams or 12)
    except (TypeError, ValueError):
        teams = 12

    def _window(teams_clause, teams_params):
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM draft_adp_drafts "
            "WHERE draft_type = %s AND season = %s "
            "  AND COALESCE(is_superflex, FALSE) = %s "
            f"  AND {teams_clause} "
            "  AND (%s::text IS NULL OR draft_id <> %s) "
            "  AND COALESCE(draft_started_at, crawled_at) "
            "      <= COALESCE(%s::timestamptz, NOW()) "
            "  AND COALESCE(draft_started_at, crawled_at) "
            "      > COALESCE(%s::timestamptz, NOW()) "
            "        - make_interval(days => %s)",
            (draft_type, int(season), bool(is_superflex),
             *teams_params,
             exclude_draft_id, exclude_draft_id,
             as_of, as_of, GRADING_ADP_WINDOW_DAYS),
        ).fetchone()
        n = int(row["n"]) if row and row.get("n") is not None else 0
        if n < GRADING_ADP_WINDOW_MIN_DRAFTS:
            return {}, {}, n
        rows = conn.execute(
            "SELECT p.player_id, AVG(p.pick_no) AS avg_pick, "
            "       percentile_disc(0.05) WITHIN GROUP "
            "           (ORDER BY p.pick_no) AS high_pick "
            "FROM draft_adp_picks p "
            "JOIN draft_adp_drafts dd ON dd.draft_id = p.draft_id "
            "WHERE dd.draft_type = %s AND dd.season = %s "
            "  AND COALESCE(dd.is_superflex, FALSE) = %s "
            f"  AND {teams_clause.replace('num_teams', 'dd.num_teams')} "
            "  AND (%s::text IS NULL OR dd.draft_id <> %s) "
            "  AND COALESCE(dd.draft_started_at, dd.crawled_at) "
            "      <= COALESCE(%s::timestamptz, NOW()) "
            "  AND COALESCE(dd.draft_started_at, dd.crawled_at) "
            "      > COALESCE(%s::timestamptz, NOW()) "
            "        - make_interval(days => %s) "
            "GROUP BY p.player_id",
            (draft_type, int(season), bool(is_superflex),
             *teams_params,
             exclude_draft_id, exclude_draft_id,
             as_of, as_of, GRADING_ADP_WINDOW_DAYS),
        ).fetchall()
        highs = {}
        for r in rows:
            hp = r.get("high_pick")
            if hp is not None:
                try:
                    highs[str(r["player_id"])] = int(hp)
                except (TypeError, ValueError):
                    continue
        return ({str(r["player_id"]): float(r["avg_pick"]) for r in rows},
                highs, n)

    try:
        adp_map, highs, n = _window("COALESCE(num_teams, 12) = %s", (teams,))
        if adp_map:
            return adp_map, n, "window_90d", highs
        adp_map, highs, n = _window(
            "COALESCE(num_teams, 12) BETWEEN 8 AND 18", ())
        if adp_map:
            return adp_map, n, "window_90d_xsize", highs
        return {}, n, None, {}
    except Exception:
        logger.debug("adp_service: grading ADP window failed",
                     exc_info=True)
        return {}, 0, None, {}


def grading_adp_for_draft(conn, *, draft_type: str, season: int,
                          is_superflex: bool, num_teams: int,
                          as_of=None, exclude_draft_id=None):
    """(adp_map, window_drafts, basis, segment_season, high_picks):
    the windowed grading basis for one draft, resolved on the
    caller's connection. ``high_picks`` is the winning window's
    observed-range map (see grading_adp_window); it is {} whenever
    no window priced the draft, so aggregate-basis grades simply
    run without the observed-range exemption.

    The segment season comes from
    utils.draft_db_grades.grading_segment_season: an offseason
    startup (one held in December of its stored season or later, per
    the calendar_nfl_season span) is drafting FOR the next season, so
    its window is priced on the NEXT season's startup segment first
    -- the recent window as of the draft date, the same construction
    Live ADP serves. When the switched segment's window is too thin
    this falls through to the stored season's window. When a window
    hits, the fourth value is that window's season; when no window
    is thick enough it is the switched segment season, so the
    caller's aggregate ladder runs in the same order (next-season
    aggregate, then stored-season aggregate) and records the
    segment season on the summary whenever it differs from the
    draft's stored season. Never raises."""
    try:
        stored = int(season)
    except (TypeError, ValueError):
        stored = 0
    segment_season = stored
    try:
        from utils.draft_db_grades import grading_segment_season
        resolved = grading_segment_season(draft_type, stored, as_of)
        if resolved:
            segment_season = int(resolved)
    except Exception:
        segment_season = stored
    n = 0
    if segment_season != stored:
        adp_map, n, basis, highs = grading_adp_window(
            conn, draft_type=draft_type, season=segment_season,
            is_superflex=is_superflex, num_teams=num_teams,
            as_of=as_of, exclude_draft_id=exclude_draft_id)
        if adp_map:
            return adp_map, n, basis, segment_season, highs
    adp_map, n, basis, highs = grading_adp_window(
        conn, draft_type=draft_type, season=stored,
        is_superflex=is_superflex, num_teams=num_teams,
        as_of=as_of, exclude_draft_id=exclude_draft_id)
    if adp_map:
        return adp_map, n, basis, stored, highs
    return {}, n, None, segment_season, {}


def count_crawler_adp_segment_drafts(season: int, is_sf: bool,
                                     draft_type: str, num_teams=None,
                                     days=None) -> int:
    """How many drafts in one segment exist (600s cache + single-flight;
    see _segment_cached)."""
    if draft_type not in _SEGMENT_DRAFT_TYPES:
        return 0
    days_key = None
    if days:
        try:
            days_key = max(1, int(days))
        except (TypeError, ValueError):
            days_key = BRFANTASY_LIVE_DAYS
    key = ("count", int(season), bool(is_sf), draft_type,
           int(num_teams) if num_teams else None, days_key)
    return _segment_cached(
        key,
        lambda: _count_crawler_adp_segment_drafts_uncached(
            season, is_sf, draft_type, num_teams=num_teams, days=days),
        0,
    )


def _count_crawler_adp_segment_drafts_uncached(season: int, is_sf: bool,
                                               draft_type: str,
                                               num_teams=None,
                                               days=None) -> int:
    """How many drafts in one segment exist (the Draft Database's basis
    counts). With ``days``, only drafts inside the Live window
    (COALESCE draft_started_at/crawled_at) count. 0 on any failure."""
    if draft_type not in _SEGMENT_DRAFT_TYPES:
        return 0
    clauses = ["draft_type = %s", "season = %s", "is_superflex = %s"]
    params: list = [draft_type, int(season), bool(is_sf)]
    if num_teams:
        clauses.append("num_teams = %s")
        params.append(int(num_teams))
    if days:
        try:
            days_i = max(1, int(days))
        except (TypeError, ValueError):
            days_i = BRFANTASY_LIVE_DAYS
        clauses.append(
            "COALESCE(draft_started_at, crawled_at) "
            ">= NOW() - make_interval(days => %s)")
        params.append(days_i)
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM draft_adp_drafts WHERE "
                + " AND ".join(clauses),
                params,
            ).fetchone()
        return int(row["n"]) if row and row.get("n") is not None else 0
    except Exception:
        logger.debug("adp_service: segment draft count failed",
                     exc_info=True)
        return 0


def _crawler_adp_source(season: int, is_sf: bool, scoring_type: str) -> Dict[str, float]:
    return fetch_crawler_adp(int(season), is_sf, scoring_type)


def _crawler_live_adp_source(season: int, is_sf: bool, scoring_type: str) -> Dict[str, float]:
    return fetch_crawler_adp_live(int(season), is_sf, scoring_type)


# ── Forward (next-season) startup ADP ────────────────────────────────────────
# A forward-facing startup draft (drafting in December for NEXT season) cannot
# use the current season's ADP snapshot: those drafts already happened and
# their market is stale. What actually prices a forward startup, in order:
#   1. BR Fantasy Live: startup drafts observed in the last BRFANTASY_LIVE_DAYS
#      for the target season, then for the current season (a December startup
#      in a current-season league IS a forward startup in substance; the
#      crawler tags it with the league's season, not the target's).
#   2. Sleeper's dynasty ADP fields, which are a current market (they are not
#      season-locked the way Sleeper's redraft projections ADP is), read via
#      the CURRENT season's Sleeper feed -- the future season's feed does not
#      exist yet.
#   3. Season-long BR Fantasy crawl for the target season (which itself falls
#      back to the latest season with data when the target has none).
# A Live window only leads when it prices enough of the pool to run a board
# (FORWARD_LIVE_MIN_PLAYERS); a thin window is kept as a last resort so the
# caller can still label real data rather than nothing. The returned label is
# the source that ACTUALLY produced the map -- callers must surface it, never
# a generic "Live" claim. Empty map + empty label means no forward data at
# all; callers fall back to value order and say so.
FORWARD_LIVE_MIN_PLAYERS = 120


def forward_startup_adp(season: int, is_sf: bool, current_season: int):
    """(adp_map, source_key, label) pricing a NEXT-season dynasty startup.

    ``season`` is the target (future) season, ``current_season`` the season
    in progress. See the block comment above for the source order and why
    each step is honest. Never raises; degrades to ({}, "", "").
    """
    try:
        season_i = int(season)
        current_i = int(current_season)
    except (TypeError, ValueError):
        return {}, "", ""
    thin_live: Dict[str, float] = {}
    for s in dict.fromkeys((season_i, current_i)):
        try:
            live = fetch_crawler_adp_live(s, bool(is_sf), "dynasty") or {}
        except Exception:
            live = {}
        if len(live) >= FORWARD_LIVE_MIN_PLAYERS:
            return live, "brfantasy_live", "BR Fantasy Live (14d)"
        if len(live) > len(thin_live):
            thin_live = live
    try:
        sleeper = _sleeper_adp_source(current_i, bool(is_sf), "dynasty") or {}
    except Exception:
        sleeper = {}
    if len(sleeper) >= FORWARD_LIVE_MIN_PLAYERS:
        return sleeper, "sleeper", "Sleeper dynasty ADP (current)"
    try:
        crawl = fetch_crawler_adp(season_i, bool(is_sf), "dynasty") or {}
    except Exception:
        crawl = {}
    if crawl:
        return crawl, "brfantasy", "BR Fantasy season ADP (latest crawled startups)"
    if thin_live:
        return thin_live, "brfantasy_live", "BR Fantasy Live (14d)"
    if sleeper:
        return sleeper, "sleeper", "Sleeper dynasty ADP (current)"
    return {}, "", ""


def fetch_yahoo_adp(league_id, token, season: int, is_sf: bool) -> Dict[str, float]:
    """canonical id -> Yahoo average draft pick for a league.

    Thin wrapper over the Yahoo provider so the provider stays the only place
    that talks to Yahoo. Yahoo's draft_analysis is already scored for the
    league's own format, so ``is_sf`` is informational here. Empty on any
    failure (no token, network, mapping) so the resolver falls back."""
    if not (league_id and token):
        return {}
    try:
        from dashboard_services.providers.yahoo_api import get_draft_analysis_adp
        return get_draft_analysis_adp(int(season), str(league_id), str(token)) or {}
    except Exception:
        logger.debug("adp_service: Yahoo ADP fetch failed", exc_info=True)
        return {}


def _yahoo_adp_source(season: int, is_sf: bool, scoring_type: str,
                      league_id, token) -> Dict[str, float]:
    """Yahoo ADP, redraft-only.

    With a league token, use Yahoo's league-format-aware draft_analysis (kept for
    connected Yahoo leagues). Without one, fall back to the public *global* Yahoo
    ADP (no OAuth) so the "Yahoo" source works for everyone -- retrieved like
    Sleeper (cache, then fetch) rather than requiring a pre-warmed disk file."""
    if scoring_type != "redraft":
        return {}
    if league_id and token:
        try:
            got = fetch_yahoo_adp(league_id, token, int(season), is_sf) or {}
            if got:
                return got
        except Exception:
            logger.debug("adp_service: Yahoo league ADP failed, trying global", exc_info=True)
    ensure_global_adp_snapshot("yahoo", int(season))
    return snapshot_adp_map("yahoo", "redraft", int(season))


def _espn_adp_source(season: int, is_sf: bool, scoring_type: str) -> Dict[str, float]:
    """ESPN global redraft ADP (redraft-only).

    Reads only ``averageDraftPosition``; ESPN's separate PPR draft-room rank is
    never surfaced here, so it can never leak into ADP consensus. Populates the
    snapshot on miss (DB, then live) so the source stays visible after deploys."""
    if scoring_type != "redraft":
        return {}
    ensure_global_adp_snapshot("espn", int(season))
    return snapshot_adp_map("espn", "redraft", int(season))


def _mfl_adp_source(season: int, is_sf: bool, scoring_type: str) -> Dict[str, float]:
    """MFL global redraft ADP (redraft-only). Populates on miss like Sleeper.

    Re-filters the snapshot for selected-only ``averagePick`` rows (low
    ``draftSelPct``) so an already-written snapshot cannot keep serving a
    7th-round rookie as ADP 57 just because 10% of MFL mocks took him there.
    """
    if scoring_type != "redraft":
        return {}
    ensure_global_adp_snapshot("mfl", int(season))
    from dashboard_services.providers.global_adp import filter_mfl_snapshot_adp
    return filter_mfl_snapshot_adp(load_adp_snapshot("mfl", "redraft", int(season)))


def espn_ppr_rank(season: int) -> Dict[str, float]:
    """ESPN's PPR draft-room rank (separate from ADP) for platform-room analysis.

    Exposed for future platform-room value features; deliberately NOT part of any
    ADP source map or consensus."""
    return {str(k): float(v) for k, v in
            ((load_adp_snapshot("espn", "redraft", int(season)) or {}).get("ppr_rank") or {}).items()
            if _is_pos_num(v)}


def _is_pos_num(v) -> bool:
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return False


# MFL ``averagePick`` is selected-only (mean among drafts that *took* the player).
# A dart-throw listed only there (Sleeper 999 / ESPN+Yahoo omit) must not become
# Consensus ADP -- that is how Jam Miller showed 57.8 from 10% of MFL mocks.
_SELECTED_ONLY_SOURCES = frozenset({"mfl"})


def _all_selected_only(source_names) -> bool:
    names = [n for n in (source_names or ()) if n]
    return bool(names) and all(n in _SELECTED_ONLY_SOURCES for n in names)


def consensus_adp(source_maps, source_names=None) -> Dict[str, float]:
    """Blend several ``{id: overall_adp}`` maps into one consensus map.

    A player's consensus is the arithmetic mean of its actual ADP from every
    available source that lists it. All source adapters normalize their output
    to overall pick already, so averaging the displayed values is both meaningful
    and transparent to a viewer checking the calculation source by source.

    When ``source_names`` is provided (the resolver always passes them), a
    player that appears *only* in selected-only feeds is omitted. Unnamed
    maps keep the legacy "average whoever is present" contract for tests."""
    maps = list(source_maps or [])
    if source_names is None:
        present = [(None, m) for m in maps if m]
        drop_unconfirmed = False
    else:
        names = list(source_names)
        present = [(n, m) for n, m in zip(names, maps) if m]
        drop_unconfirmed = True
    # A degenerate source (constant ADP for the whole board -- ESPN's
    # off-season 170.0 placeholder) carries no ranking signal; blending it
    # in shifts every player's consensus by a phantom constant.
    present = [(n, m) for n, m in present if not adp_map_is_degenerate(m)]
    if not present:
        return {}
    if len(present) == 1:
        name, only = present[0]
        if drop_unconfirmed and name in _SELECTED_ONLY_SOURCES:
            return {}
        return dict(only)
    agg: Dict[str, list] = {}
    named: Dict[str, list] = {}
    for name, source in present:
        for pid, value in source.items():
            if _is_pos_num(value):
                agg.setdefault(pid, []).append(float(value))
                named.setdefault(pid, []).append(name)
    out: Dict[str, float] = {}
    for pid, values in agg.items():
        if drop_unconfirmed and _all_selected_only(named.get(pid)):
            continue
        # Two decimals matches the detailed resolver and the source cards the
        # board shows, and avoids binary-float noise (10.940000000000001).
        out[pid] = round(sum(values) / len(values), 2)
    return out


def displayed_source_consensus(per_source_values) -> Optional[float]:
    """Mean of the values a UI actually shows for one player on one axis.

    Rankings and the player-modal range plot BR Fantasy as a 1..N ordinal rank
    and other feeds as raw ADP. Consensus next to those numbers must average
    the plotted values (Gibbs Sleeper 1.0 + BR rank 2.0 → 1.5), not the raw-ADP
    blend from ``consensus_adp`` (which sits at the mean-pick floor and reads
    as Cons 3.1). Round half-up to one decimal so 4.05 labels as 4.1, matching
    the board's ``toFixed(1)`` / ``Math.round(v * 10) / 10``.
    """
    named: List[str] = []
    vals: List[float] = []
    for name, v in (per_source_values or {}).items():
        if not name or name == "consensus":
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv > 0:
            named.append(str(name))
            vals.append(fv)
    if not vals or _all_selected_only(named):
        return None
    mean = sum(vals) / len(vals)
    return float(int(mean * 10 + 0.5)) / 10.0


def ordinal_rank_adp(adp_map) -> Dict[str, float]:
    """Replace ADP values with their 1-based draft order (1, 2, 3, ...).

    A mean-of-picks ADP never bottoms out at a clean 1.0 (the consensus No. 1 is
    still taken third in some drafts, so the average floats above the floor).
    For a single-source display that should read like a board, ranking by ADP
    turns those raw averages into contiguous slots. Ties break by id for a
    stable order. This is a presentation transform; keep the raw values for any
    math that needs the gaps between picks."""
    order = sorted(adp_map.items(), key=lambda kv: (kv[1], str(kv[0])))
    return {str(pid): float(i) for i, (pid, _v) in enumerate(order, start=1)}


def resolve_market_adp(season: int, is_sf: bool, scoring_type: str = "redraft",
                       source: str = "consensus", league_id=None, token=None,
                       as_rank: bool = False, fallback: bool = True,
                       restrict_ids=None) -> Dict[str, float]:
    """canonical player_id -> overall market ADP for a scoring axis and source.

    scoring_type: ``redraft`` | ``dynasty`` | ``rookie``.
    source:       ``sleeper`` | ``yahoo`` | ``espn`` | ``mfl`` | ``brfantasy`` |
                  ``brfantasy_live`` | ``consensus``.
                  ``yahoo`` / ``espn`` / ``mfl`` are redraft-only;
                  ``brfantasy`` / ``brfantasy_live`` cover every axis.
                  ``brfantasy_live`` is past-14-days observed drafts and is never
                  part of Consensus. Requesting a source off its axis yields
                  nothing and the resolver falls back. Empty result means no
                  data (the caller can apply its own fallback, e.g. value rank).
    as_rank:      when True the result is re-ranked to contiguous 1..N draft
                  order (see ``ordinal_rank_adp``) for a clean board display.
    restrict_ids: when given, each source is filtered to just these ids BEFORE
                  ranking/blending. For a rookie board pass the rookie pool so a
                  source's overall ADP (e.g. Sleeper's dynasty fallback) is ranked
                  among the rookies alone, and consensus blends rookie-only ranks
                  rather than mixing a rookie's overall rank with its rookie rank."""
    scoring_type = scoring_type if scoring_type in ("redraft", "dynasty", "rookie") else "redraft"
    valid = ADP_SOURCES.get(scoring_type, ("sleeper",))
    selectable = (*valid, *ADP_SELECTOR_EXTRA.get(scoring_type, ()))
    _restrict = set(restrict_ids) if restrict_ids is not None else None

    def _clip(m: Dict[str, float]) -> Dict[str, float]:
        return {k: v for k, v in m.items() if k in _restrict} if _restrict is not None else m

    def _src(name: str) -> Dict[str, float]:
        return _clip(_raw_source_map(name, season, is_sf, scoring_type, league_id, token))

    def _finish(m: Dict[str, float]) -> Dict[str, float]:
        return ordinal_rank_adp(m) if (as_rank and m) else m

    if source == "consensus":
        # Consensus uses ADP_SOURCES only -- never selector-extra (live) sources.
        names = list(valid)
        blended = consensus_adp([_src(n) for n in names], names)
        if blended:
            return _finish(blended)
    elif source in selectable:
        got = _src(source)
        if got:
            return _finish(got)
    # No cross-source fallback when the caller wants THIS source's own data only
    # (e.g. the per-source ADP columns, where "BR Fantasy" must not silently show
    # Sleeper's numbers on an axis BR Fantasy doesn't cover).
    if not fallback:
        return {}
    # Fallback: sleeper, then the BR Fantasy crawler (dynasty/rookie).
    fallback_m = (_clip(_sleeper_adp_source(season, is_sf, scoring_type))
                  or _clip(_crawler_adp_source(season, is_sf, scoring_type)))
    return _finish(fallback_m)


# ── Shared source dispatch (used by both the simple and detailed resolvers) ────
def _raw_source_map(name: str, season: int, is_sf: bool, scoring_type: str,
                    league_id=None, token=None) -> Dict[str, float]:
    """{canonical_id: overall ADP} for one source, unclipped. Empty off-axis or
    on any failure (each source function isolates its own errors)."""
    if name == "sleeper":
        return _sleeper_adp_source(season, is_sf, scoring_type)
    if name == "brfantasy":
        return _crawler_adp_source(season, is_sf, scoring_type)
    if name == "brfantasy_live":
        return _crawler_live_adp_source(season, is_sf, scoring_type)
    if name == "yahoo":
        return _yahoo_adp_source(season, is_sf, scoring_type, league_id, token)
    if name == "espn":
        return _espn_adp_source(season, is_sf, scoring_type)
    if name == "mfl":
        return _mfl_adp_source(season, is_sf, scoring_type)
    return {}


# ── Capability-aware detailed resolver ────────────────────────────────────────
# The richer path new features use. Unlike resolve_market_adp (which preserves the
# simple {id: adp} contract and equal raw-ADP mean), this classifies each source
# against the requested format, prefers exact over compatible over generic, keeps
# ESPN/Yahoo redraft data out of dynasty, and returns per-player provenance.

_TIER_WEIGHT = {EXACT: 3.0, COMPATIBLE: 2.0, GENERIC: 1.0}

# source_count -> confidence label (Priority 2, item 14).
def _confidence(n: int) -> str:
    if n <= 1:
        return "single-source"
    if n == 2:
        return "low"
    return "normal"


def resolve_market_adp_detailed(
    season: int,
    fmt: Optional[AdpFormat] = None,
    *,
    is_sf: Optional[bool] = None,
    scoring_type: str = "redraft",
    ppr=1.0,
    te_premium: float = 0.0,
    num_teams: Optional[int] = None,
    league_id=None,
    token=None,
    restrict_ids=None,
    min_quality: str = GENERIC,
) -> Dict[str, dict]:
    """canonical_id -> rich consensus record, capability-aware.

    Each record::

        {
          "consensus_adp": 24.4,      # tier-weighted mean of the raw source ADPs
          "source_count": 5,
          "exact_source_count": 2,
          "min_adp": 19.6, "max_adp": 31.2, "spread": 11.6,
          "sources": {"sleeper": 22.3, "espn": 26.1, ...},
          "match_quality": "exact",   # best tier among contributing sources
          "confidence": "normal"      # single-source | low | normal
        }

    Sources whose capability is ``excluded`` for the requested format (e.g. ESPN
    redraft ADP against a dynasty request) never contribute. ``min_quality`` drops
    any source below the given tier. All contributing sources are on the overall-
    pick scale, so the raw mean is meaningful; the simple resolver still offers the
    equal arithmetic mean for the plain {id: adp} contract.
    """
    if fmt is None:
        fmt = AdpFormat.from_league(
            is_sf=bool(is_sf), scoring_type=scoring_type,
            ppr=ppr, te_premium=te_premium, num_teams=num_teams,
        )
    axis = fmt.axis
    valid = ADP_SOURCES.get(axis, ("sleeper",))
    ranked = rank_sources_by_match(fmt, valid)  # [(src, quality)], best first, excluded dropped
    min_idx = MATCH_QUALITY_ORDER.index(min_quality)

    _restrict = set(restrict_ids) if restrict_ids is not None else None
    per_source: List[tuple] = []  # (name, quality, {id: adp})
    for name, quality in ranked:
        if MATCH_QUALITY_ORDER.index(quality) > min_idx:
            continue
        m = _raw_source_map(name, int(season), fmt.is_superflex, axis, league_id, token)
        if _restrict is not None:
            m = {k: v for k, v in m.items() if k in _restrict}
        if m:
            per_source.append((name, quality, m))

    out: Dict[str, dict] = {}
    all_ids = set().union(*[m.keys() for _n, _q, m in per_source]) if per_source else set()
    for pid in all_ids:
        contribs = [(n, q, m[pid]) for n, q, m in per_source if pid in m]
        if _all_selected_only(n for n, _q, _v in contribs):
            continue
        vals = [v for _n, _q, v in contribs]
        weights = [_TIER_WEIGHT.get(q, 1.0) for _n, q, _v in contribs]
        wsum = sum(weights) or 1.0
        consensus = sum(v * w for v, w in zip(vals, weights)) / wsum
        best_q = min((q for _n, q, _v in contribs),
                     key=lambda q: MATCH_QUALITY_ORDER.index(q))
        out[str(pid)] = {
            "consensus_adp": round(consensus, 2),
            "source_count": len(contribs),
            "exact_source_count": sum(1 for _n, q, _v in contribs if q == EXACT),
            "min_adp": round(min(vals), 2),
            "max_adp": round(max(vals), 2),
            "spread": round(max(vals) - min(vals), 2),
            "sources": {n: round(v, 2) for n, _q, v in contribs},
            "match_quality": best_q,
            "confidence": _confidence(len(contribs)),
        }
    return out
