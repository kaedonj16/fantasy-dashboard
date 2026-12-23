"""
Trade crawler for Trade Intelligence Engine.

For each known redraft, keeper, or dynasty league, fetches transactions of type
'trade' across every week of the season and stores raw asset data in Postgres.

Idempotent: UNIQUE constraint on transaction_id prevents duplicates.
Tracks last_crawled_week so incremental runs only fetch new weeks.
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from typing import Any, Optional, Tuple

import requests

from dashboard_services.db import get_conn
from data_building.trade_intel.league_types import LeagueType

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

SLEEPER_BASE = "https://api.sleeper.app/v1"
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Configure session with larger connection pool
SESSION = requests.Session()
retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
)
adapter = HTTPAdapter(
    pool_connections=4,
    pool_maxsize=8,
    max_retries=retry_strategy
)
SESSION.mount("http://", adapter)
SESSION.mount("https://", adapter)
SESSION.headers.update({"User-Agent": "fantasy-trade-intel/1.0"})

_WEEKS_PER_SEASON = 18
# No artificial sleep - rely on 429 retry. Aggressive but polite per Sleeper docs.
_RATE_LIMIT_BACKOFF = 60   # seconds to wait on 429


def _get(path: str) -> list | dict | None:
    url = f"{SLEEPER_BASE}{path}"
    try:
        resp = SESSION.get(url, timeout=10)
        try:
            if resp.status_code == 429:
                logger.warning("[crawler] Rate limited - sleeping %ds", _RATE_LIMIT_BACKOFF)
                time.sleep(_RATE_LIMIT_BACKOFF)
                resp.close()
                resp = SESSION.get(url, timeout=10)
            resp.raise_for_status()
            return resp.json()
        finally:
            resp.close()
    except Exception as exc:
        logger.debug("[crawler] %s failed: %s", path, exc)
        return None


def _nfl_state() -> dict:
    state = _get("/state/nfl")
    return state if isinstance(state, dict) else {}


def _current_nfl_week() -> int:
    state = _nfl_state()
    if state and "week" in state:
        week = int(state["week"])
        return week if week > 0 else _WEEKS_PER_SEASON
    return _WEEKS_PER_SEASON


def _current_nfl_season() -> int:
    state = _nfl_state()
    season = state.get("league_season") or state.get("season")
    try:
        return int(season)
    except (TypeError, ValueError):
        return datetime.now(timezone.utc).year


def _season_end_week(season, current_season: int, current_week: int) -> int:
    """Last week to fetch for a league of ``season``.

    A completed season is fetched in full (weeks through _WEEKS_PER_SEASON):
    its trades do not stop existing at whatever week the *current* season
    happens to be in. The current (or a future) season only exists up to
    the current NFL week.
    """
    try:
        s = int(season)
    except (TypeError, ValueError):
        return int(current_week)
    if s < int(current_season):
        return _WEEKS_PER_SEASON
    return int(current_week)


def _pick_order(pick: dict) -> str | None:
    order = pick.get("order")
    if order is None:
        return None
    if order <= 4:
        return "early"
    if order <= 8:
        return "mid"
    return "late"


def _fetch_draft_slot_map(league_id: str) -> dict[tuple, int]:
    """
    Returns {(season_str, roster_id_str): slot} by reading the draft_order
    from every draft in this league.

    Uses slot_to_roster_id (slot → roster_id) from the draft detail, inverted
    to roster_id → slot. draft_order maps user_id → slot (not roster_id).
    The slot is round-agnostic: a team at slot 6 has pick X.06 in every round.

    Only populated once the commissioner has set the draft order for a season.
    """
    drafts = _get(f"/league/{league_id}/drafts")
    if not drafts:
        return {}

    slot_map: dict[tuple, int] = {}
    for d in drafts:
        season   = str(d.get("season", ""))
        draft_id = d.get("draft_id")
        if not draft_id or not season:
            continue
        detail = _get(f"/draft/{draft_id}")
        if not detail:
            continue
        slot_to_roster: dict = detail.get("slot_to_roster_id") or {}
        for slot, roster_id in slot_to_roster.items():
            if slot and roster_id:
                slot_map[(season, str(roster_id))] = int(slot)

    return slot_map


def _side_map_for_txn(txn: dict) -> dict[str, str]:
    """Map roster_id -> 'a'/'b' for the two parties in a trade transaction."""
    adds: dict[str, Any] = txn.get("adds") or {}
    drops: dict[str, Any] = txn.get("drops") or {}
    draft_picks: list[dict] = txn.get("draft_picks") or []

    all_roster_ids = sorted({str(r) for r in list(adds.values()) + list(drops.values()) if r is not None})
    if len(all_roster_ids) < 2:
        pick_rosters = sorted({str(p.get("owner_id", "")) for p in draft_picks if p.get("owner_id")})
        all_roster_ids = pick_rosters or all_roster_ids

    side_map: dict[str, str] = {}
    for i, rid in enumerate(all_roster_ids[:2]):
        side_map[str(rid)] = "a" if i == 0 else "b"
    return side_map


def _trade_context_for_txn(txn: dict, roster_map: dict[str, dict]) -> dict[str, dict]:
    """Per-side records at trade time: {"a": {...}, "b": {...}}.

    Sides whose roster is missing from roster_map are omitted from the dict.
    """
    context: dict[str, dict] = {}
    for roster_id, side in _side_map_for_txn(txn).items():
        record = roster_map.get(roster_id)
        if record:
            context[side] = record
    return context


def _fetch_roster_map(league_id: str) -> dict[str, dict]:
    """Fetch /league/{league_id}/rosters once; map roster_id -> record snapshot.

    Fail-open: returns {} when the roster endpoint errors.
    """
    roster_map: dict[str, dict] = {}
    rosters = _get(f"/league/{league_id}/rosters")
    if not rosters or not isinstance(rosters, list):
        return roster_map
    for r in rosters:
        settings = r.get("settings") or {}
        roster_map[str(r.get("roster_id"))] = {
            "wins":   int(settings.get("wins", 0) or 0),
            "losses": int(settings.get("losses", 0) or 0),
            "ties":   int(settings.get("ties", 0) or 0),
            "fpts":   float(settings.get("fpts", 0) or 0),
        }
    return roster_map


def _extract_assets(txn: dict, slot_map: dict[tuple, int] | None = None) -> list[dict]:
    assets: list[dict] = []
    draft_picks: list[dict] = txn.get("draft_picks") or []

    side_map = _side_map_for_txn(txn)

    for player_id, receiver_roster_id in (txn.get("adds") or {}).items():
        side = side_map.get(str(receiver_roster_id), "a")
        assets.append({
            "side": side,
            "asset_type": "player",
            "player_id": str(player_id),
            "pick_season": None,
            "pick_round": None,
            "pick_order": None,
        })

    for pick in draft_picks:
        receiver  = str(pick.get("owner_id", ""))
        side      = side_map.get(receiver, "a")
        roster_id = pick.get("roster_id")
        p_season  = pick.get("season")
        p_round   = pick.get("round")
        slot: Optional[int] = None
        if slot_map and roster_id is not None and p_season is not None:
            slot = slot_map.get((str(p_season), str(roster_id)))
        assets.append({
            "side":            side,
            "asset_type":      "pick",
            "player_id":       None,
            "pick_season":     p_season,
            "pick_round":      p_round,
            "pick_order":      _pick_order(pick),
            "pick_roster_id":  str(roster_id) if roster_id is not None else None,
            "pick_slot":       slot,
        })

    # Sleeper occasionally lists the same draft pick twice in one transaction;
    # collapse duplicates on the verified-resolution key so the insert below
    # can't violate uq_tia_verified_pick_resolution (migration 037).
    seen_pick_keys = set()
    deduped_assets: list[dict] = []
    for a in assets:
        if a["asset_type"] == "pick" and a.get("pick_roster_id") is not None:
            key = (a.get("pick_season"), a.get("pick_round"), str(a.get("pick_roster_id")))
            if key in seen_pick_keys:
                continue
            seen_pick_keys.add(key)
        deduped_assets.append(a)

    return deduped_assets


def _fetch_week(league_id: str, week: int) -> tuple[int, list[dict]]:
    """Fetch one week of transactions. Returns (week, trades_list).

    Uses the crawler's own ``_get`` rather than ``dashboard_services.api.get_transactions``.
    That helper's process-wide TTL cache never evicts expired keys, so crawling
    N leagues × 18 weeks retained every payload for the life of the 512Mi cron.
    """
    transactions = _get(f"/league/{league_id}/transactions/{week}")
    if not transactions or not isinstance(transactions, list):
        return week, []
    trades = [
        t for t in transactions
        if t.get("type") == "trade" and t.get("status") == "complete"
    ]
    return week, trades


def crawl_league_detailed(
    league_id: str,
    season: int,
    start_week: int = 1,
    end_week: Optional[int] = None,
    week_workers: int = 2,
) -> Tuple[int, Optional[datetime]]:
    """
    Crawl all trades for one league.

    Returns (new_trades, max_created_at): the count of newly inserted
    trades and the newest ``created_at`` among them (None when nothing
    was inserted). Callers use max_created_at to advance the league's
    last_trade_at with the *trade's* time, never the crawl time.

    Fetches up to `week_workers` weeks in parallel, then bulk-inserts into
    a single DB connection.
    """
    if end_week is None:
        end_week = _season_end_week(
            season, _current_nfl_season(), _current_nfl_week())
    elif end_week == 0:
        end_week = 1

    weeks = list(range(start_week, end_week + 1))
    if not weeks:
        return 0, None

    # Fetch all weeks in parallel
    week_trades: dict[int, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=min(week_workers, len(weeks))) as pool:
        futures = {pool.submit(_fetch_week, league_id, w): w for w in weeks}
        for fut in as_completed(futures):
            try:
                w, trades = fut.result()
                if trades:
                    week_trades[w] = trades
            except Exception as exc:
                logger.debug("[crawler] week fetch failed for %s: %s", league_id, exc)

    if not week_trades:
        return 0, None

    # Build slot map once per league so every pick gets its exact draft position
    slot_map = _fetch_draft_slot_map(league_id)
    # One extra API call per league: roster records at crawl time, snapshotted
    # onto each new trade as trade_context (per-side wins/losses/ties/fpts).
    roster_map = _fetch_roster_map(league_id)

    # Write everything in one DB connection. Snapshot player values AFTER the
    # connection is released — trade_time_values opens its own conn and would
    # deadlock a small pool if nested inside this block.
    new_trades = 0
    max_created_at: Optional[datetime] = None
    pending_value_snaps: list[tuple[list[str], Any]] = []
    new_trade_ids: list[int] = []
    with get_conn() as conn:
        for week, trades in sorted(week_trades.items()):
            for txn in trades:
                txn_id = str(txn.get("transaction_id", ""))
                if not txn_id:
                    continue

                created_ms = txn.get("created")
                created_at = (
                    datetime.fromtimestamp(created_ms / 1000, tz=timezone.utc)
                    if created_ms else None
                )

                result = conn.execute(
                    """
                    INSERT INTO trade_intel_trades
                        (league_id, transaction_id, season, week, status, created_at, trade_context)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (transaction_id) DO NOTHING
                    RETURNING id
                    """,
                    (league_id, txn_id, season, week, txn.get("status", "complete"),
                     created_at, json.dumps(_trade_context_for_txn(txn, roster_map)))
                ).fetchone()

                if not result:
                    continue

                if created_at is not None and (
                        max_created_at is None or created_at > max_created_at):
                    max_created_at = created_at

                trade_db_id = result["id"]
                new_trade_ids.append(trade_db_id)
                assets = _extract_assets(txn, slot_map=slot_map)
                if assets:
                    conn.execute(
                        """
                        INSERT INTO trade_intel_assets
                            (trade_id, side, asset_type, player_id,
                             pick_season, pick_round, pick_order,
                            pick_roster_id, pick_slot, provider)
                        VALUES """ + ",".join(["(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"] * len(assets)),
                        [v for a in assets for v in (
                            trade_db_id, a["side"], a["asset_type"], a["player_id"],
                            a["pick_season"], a["pick_round"],
                            a["pick_order"], a.get("pick_roster_id"),
                            a.get("pick_slot"), "sleeper",
                        )]
                    )
                    pids = [
                        str(a["player_id"])
                        for a in assets
                        if a.get("asset_type") == "player" and a.get("player_id")
                    ]
                    if pids:
                        pending_value_snaps.append((pids, created_at))
                new_trades += 1

    # Precompute the Trade Database value-sort totals for the new trades
    # on a fresh connection (same policy as the value snapshots below:
    # never nest inside the crawl transaction). Best-effort: the nightly
    # trade-market-values job fills any row left NULL, and the endpoint
    # falls back to the live aggregate for NULL rows meanwhile.
    if new_trade_ids:
        try:
            from data_building.trade_intel.market_value_precompute import (
                recompute_trade_values,
            )
            with get_conn() as vconn:
                recompute_trade_values(vconn, new_trade_ids)
        except Exception:
            logger.debug(
                "[crawler] market value precompute failed; nightly job will fill",
                exc_info=True)

    week_trades.clear()
    _snapshot_trade_time_values(pending_value_snaps)
    return new_trades, max_created_at


def crawl_league(
    league_id: str,
    season: int,
    start_week: int = 1,
    end_week: Optional[int] = None,
    week_workers: int = 2,
) -> int:
    """Crawl all trades for one league. Returns count of newly inserted trades.

    Thin wrapper over crawl_league_detailed for callers that do not need
    the newest inserted trade's timestamp.
    """
    new_trades, _max_created_at = crawl_league_detailed(
        league_id, season, start_week=start_week, end_week=end_week,
        week_workers=week_workers)
    return new_trades


def _snapshot_trade_time_values(pending: list[tuple[list[str], Any]]) -> None:
    """Persist 1QB/SF values for players on newly crawled trades.

    Today's trades snapshot the live model table. Older trades copy the closest
    daily history row onto trade_time_values so Trade Outcome does not depend
    on later history gaps.
    """
    if not pending:
        return
    try:
        from dashboard_services.trade_time_values import (
            current_model_values,
            persist_from_history,
            snapshot_trade_values,
        )
    except Exception:
        logger.debug("[crawler] trade_time_values import failed", exc_info=True)
        return
    today = datetime.now(timezone.utc).date()
    ones = sfs = None
    for pids, created_at in pending:
        if not pids:
            continue
        try:
            as_of = created_at.date() if created_at is not None else today
            if as_of == today:
                if ones is None:
                    ones, sfs = current_model_values()
                snapshot_trade_values(pids, as_of, values=ones, values_sf=sfs, source="snapshot")
            else:
                for pid in pids:
                    persist_from_history(pid, as_of)
        except Exception:
            logger.debug("[crawler] trade-time value snapshot failed", exc_info=True)


def _reserve_size(batch_size: int) -> int:
    """How many slots of a recrawl batch are reserved for the tail (~20%)."""
    return batch_size // 5


def _new_reserve_size(batch_size: int) -> int:
    """How many slots of a 'both' batch go to never-crawled leagues (~25%).

    Never-crawled leagues have no last_trade_at, so the velocity sort
    (last_trade_at DESC NULLS LAST) ranks every one of them behind every
    league that has ever produced a trade. Without a guaranteed slice,
    newly discovered leagues - including prior-season ancestors walked
    from previous_league_id chains - can starve indefinitely behind
    recrawls of already-known leagues and their trades never land.
    """
    return batch_size // 4


def _merge_crawl_batches(velocity_rows, reserve_rows, batch_size: int,
                         new_rows=None) -> list[dict]:
    """Merge velocity-ordered and oldest-first recrawl picks into one batch.

    Reserve rows (the oldest-crawled eligible leagues) are guaranteed their
    ~20% of the batch so the quiet tail of the pool cannot starve behind
    trade velocity; never-crawled ``new_rows`` are guaranteed their ~25%
    for the same reason (see _new_reserve_size); the remaining slots keep
    velocity order. Dedupes by league_id, and any slot a duplicate frees
    is backfilled from the remaining rows, so the merged batch is exactly
    batch_size whenever the pool has that many eligible leagues.
    """
    seen = set()

    def _take(rows, cap):
        taken = []
        for row in rows or []:
            if len(taken) >= cap:
                break
            lid = row["league_id"]
            if lid in seen:
                continue
            seen.add(lid)
            taken.append(row)
        return taken

    new_slice = _take(new_rows, _new_reserve_size(batch_size))
    reserve = _take(reserve_rows, _reserve_size(batch_size))
    guaranteed = len(new_slice) + len(reserve)

    merged = []
    velocity_target = batch_size - guaranteed
    for row in velocity_rows:
        if len(merged) >= velocity_target:
            break
        lid = row["league_id"]
        if lid in seen:
            continue
        seen.add(lid)
        merged.append(row)
    merged.extend(new_slice)
    merged.extend(reserve)

    if len(merged) < batch_size:
        for rows in (velocity_rows, new_rows, reserve_rows):
            for row in rows or []:
                if len(merged) >= batch_size:
                    break
                lid = row["league_id"]
                if lid in seen:
                    continue
                seen.add(lid)
                merged.append(row)
    return merged[:batch_size]


def _format_guarantee_size(batch_size: int) -> int:
    """Minimum slots of a 'both' batch guaranteed to each league format.

    A third of the batch, rounded up. Since 2026-11-05 the velocity pick
    alone decided the batch: last_trade_at was stamped with the crawl
    time, so whichever format yielded trades one night topped the
    velocity order the next night and kept the whole batch (keeper took
    it; dynasty and redraft inserted zero trades for 13 days while every
    run reported success). A per-format floor breaks that capture the
    same way the new/reserve guarantees broke the earlier starvations.
    """
    return (batch_size + 2) // 3


def _merge_with_format_guarantees(merged, per_format_rows,
                                  batch_size: int) -> list[dict]:
    """Top up a merged 'both' batch so every format gets its floor.

    ``per_format_rows`` maps league_type -> that format's own
    velocity-ordered pick (same eligibility as the global velocity pick).
    For each format below its guaranteed share that still has eligible
    leagues outside the batch, unused rows from its pick are swapped in;
    the eviction victim is a row from the most over-represented format
    (never dropping any format below its own floor, and never evicting
    when the batch still has room to just append). Dedupes by league_id
    and keeps the batch at exactly batch_size when the pool allows.
    """
    if batch_size <= 0 or not per_format_rows:
        return list(merged)[:batch_size]
    guarantee = _format_guarantee_size(batch_size)
    result = list(merged)[:batch_size]
    present = {row["league_id"] for row in result}
    counts: dict = {}
    for row in result:
        counts[row.get("league_type")] = counts.get(row.get("league_type"), 0) + 1

    for fmt in (int(LeagueType.REDRAFT), int(LeagueType.KEEPER),
                int(LeagueType.DYNASTY)):
        # Only rows that actually are this format count toward its
        # floor (the pick queries filter on league_type, but never let
        # a mislabelled row satisfy or evict for another format).
        picks = [row for row in (per_format_rows.get(fmt) or [])
                 if row.get("league_type") is None
                 or int(row["league_type"]) == fmt]
        eligible = {row["league_id"] for row in picks}
        want = min(guarantee, len(eligible))
        for row in picks:
            if counts.get(fmt, 0) >= want:
                break
            lid = row["league_id"]
            if lid in present:
                continue
            if len(result) >= batch_size:
                # Evict the last row of the most over-represented format
                # (one above its own floor), so no format is pushed
                # below its guarantee to feed another's.
                evict_idx = None
                evict_over = 0
                for idx in range(len(result) - 1, -1, -1):
                    over = counts.get(result[idx].get("league_type"), 0) - guarantee
                    if over > evict_over:
                        evict_idx = idx
                        evict_over = over
                if evict_idx is None:
                    break
                evicted = result.pop(evict_idx)
                present.discard(evicted["league_id"])
                counts[evicted.get("league_type")] -= 1
            result.append(row)
            present.add(lid)
            counts[fmt] = counts.get(fmt, 0) + 1
    return result[:batch_size]


# Recrawl floor (2026-12-16 DB audit): league-season rows from before
# 2025 are never selected for RE-crawl. Their trades are already ingested
# and old leagues only occasionally record a late trade, while the
# pre-2025 rows were ~730k crawl-enabled rows inflating every recrawl
# pass and the rate of new trade/asset/user rows. First crawls are NOT
# filtered: the never-crawled ("new") picks still drain prior-season
# ancestors FIFO, exactly as designed. To recrawl an old season on
# purpose, lower this floor deliberately.
RECRAWL_MIN_SEASON = 2025


def _leagues_to_crawl(batch_size: int = 500, crawl_mode: str = "new", recrawl_days: int = 7) -> list[dict]:
    """Return leagues based on crawl mode.

    Recrawl modes ("existing" / "both") merge two picks: a velocity-ordered
    main batch plus a ~20% reserve of the oldest-crawled stale leagues, so
    quiet leagues keep getting revisited even when they never win the
    velocity sort. The reserve pick runs first and the velocity pick second;
    the merge (see _merge_crawl_batches) guarantees the reserve its slots.
    "both" adds a third pick: a guaranteed ~25% slice of never-crawled
    leagues, oldest-discovered first, so discovery backlogs (including
    prior-season ancestors) always drain instead of starving behind
    velocity (see _new_reserve_size).
    """
    with get_conn() as conn:
        # The selection picks below scan and sort trade_intel_leagues
        # (~396k rows and growing with every discovery run) once per pick
        # -- five passes in "both" mode -- and intermittently outgrow the
        # pooled 60s statement_timeout (production QueryCanceled
        # 2026-11-27 and 2026-11-29, at the per-format velocity pick).
        # SET LOCAL dies with this transaction, so every other checkout
        # keeps the fail-fast default. Same pattern as compute_adp in
        # draft_adp_crawler.
        conn.execute("SET LOCAL statement_timeout = '10min'")
        if crawl_mode == "new":
            # Uncrawled redraft, keeper, and dynasty leagues. Keeper is crawled
            # as its own bucket; it stays excluded from value calibration
            # downstream (see league_types.calibration_mode).
            query = """
                SELECT league_id, season, last_crawled_week, league_type
                FROM trade_intel_leagues
                WHERE crawl_enabled = TRUE
                  AND last_crawled_week IS NULL
                  AND league_type IN (0, 1, 2)
                ORDER BY discovered_at DESC
                LIMIT %s
            """
            return conn.execute(query, (batch_size,)).fetchall()

        if crawl_mode == "existing":
            # Reserve: previously crawled leagues past the recrawl window,
            # oldest-crawled first, regardless of trade velocity. Uses the
            # same staleness filter as the velocity pick but not its
            # total_trades / 14-day dead-league rule.
            reserve_query = """
                SELECT league_id, season, last_crawled_week, league_type
                FROM trade_intel_leagues
                WHERE crawl_enabled = TRUE
                  AND last_crawled_week IS NOT NULL
                  AND (last_crawled_at IS NULL OR last_crawled_at < NOW() - INTERVAL '%s days')
                  AND league_type IN (0, 1, 2)
                  AND season >= %s
                ORDER BY last_crawled_at ASC NULLS FIRST
                LIMIT %s
            """
            # Previously crawled redraft, keeper, and dynasty leagues, not recently.
            # Velocity prioritization: most recently active leagues first. Dead
            # leagues (total_trades = 0, fully crawled) re-crawl at most every
            # 14 days instead of every recrawl_days.
            velocity_query = """
                SELECT league_id, season, last_crawled_week, league_type
                FROM trade_intel_leagues
                WHERE crawl_enabled = TRUE
                  AND last_crawled_week IS NOT NULL
                  AND (last_crawled_at IS NULL OR last_crawled_at < NOW() - INTERVAL '%s days')
                  AND (total_trades > 0 OR last_crawled_at IS NULL OR last_crawled_at < NOW() - INTERVAL '14 days')
                  AND league_type IN (0, 1, 2)
                  AND season >= %s
                ORDER BY last_trade_at DESC NULLS LAST,
                         last_crawled_at ASC NULLS FIRST
                LIMIT %s
            """
            reserve_rows = conn.execute(
                reserve_query, (recrawl_days, RECRAWL_MIN_SEASON, _reserve_size(batch_size))
            ).fetchall()
            velocity_rows = conn.execute(
                velocity_query, (recrawl_days, RECRAWL_MIN_SEASON, batch_size)
            ).fetchall()
            return _merge_crawl_batches(velocity_rows, reserve_rows, batch_size)

        # both: mix new and existing leagues across all three markets. The old
        # query selected only type 2 here, silently starving redraft collection.
        # Velocity prioritization: most recently active leagues first.
        # Never-crawled pick runs first: guaranteed ~25% of the batch,
        # oldest-discovered first so the backlog (including prior-season
        # ancestors) drains FIFO instead of starving behind velocity.
        new_query = """
            SELECT league_id, season, last_crawled_week, league_type
            FROM trade_intel_leagues
            WHERE crawl_enabled = TRUE
              AND league_type IN (0, 1, 2)
              AND last_crawled_week IS NULL
            ORDER BY discovered_at ASC, league_id ASC
            LIMIT %s
        """
        reserve_query = """
            SELECT league_id, season, last_crawled_week, league_type
            FROM trade_intel_leagues
            WHERE crawl_enabled = TRUE
              AND league_type IN (0, 1, 2)
              AND last_crawled_week IS NOT NULL
              AND (last_crawled_at IS NULL OR last_crawled_at < NOW() - make_interval(days => %s))
              AND season >= %s
            ORDER BY last_crawled_at ASC NULLS FIRST
            LIMIT %s
        """
        velocity_query = """
            SELECT league_id, season, last_crawled_week, league_type
            FROM trade_intel_leagues
            WHERE crawl_enabled = TRUE
              AND league_type IN (0, 1, 2)
              AND (
                last_crawled_week IS NULL
                OR last_crawled_at IS NULL
                OR last_crawled_at < NOW() - make_interval(days => %s)
              )
              AND (last_crawled_week IS NULL OR season >= %s)
            ORDER BY last_trade_at DESC NULLS LAST,
                     (last_crawled_week IS NULL) DESC,
                     last_crawled_at ASC NULLS FIRST,
                     league_type ASC,
                     discovered_at DESC
            LIMIT %s
        """
        # Per-format velocity picks: same eligibility and ordering as the
        # global velocity pick, one format at a time. They feed the
        # format-guarantee merge below so a format whose leagues fell
        # behind in the global velocity order still gets its floor of
        # the batch (see _format_guarantee_size).
        format_velocity_query = """
            SELECT league_id, season, last_crawled_week, league_type
            FROM trade_intel_leagues
            WHERE crawl_enabled = TRUE
              AND league_type = %s
              AND (
                last_crawled_week IS NULL
                OR last_crawled_at IS NULL
                OR last_crawled_at < NOW() - make_interval(days => %s)
              )
              AND (last_crawled_week IS NULL OR season >= %s)
            ORDER BY last_trade_at DESC NULLS LAST,
                     (last_crawled_week IS NULL) DESC,
                     last_crawled_at ASC NULLS FIRST,
                     discovered_at DESC
            LIMIT %s
        """
        new_rows = conn.execute(
            new_query, (_new_reserve_size(batch_size),)
        ).fetchall()
        reserve_rows = conn.execute(
            reserve_query, (recrawl_days, RECRAWL_MIN_SEASON, _reserve_size(batch_size))
        ).fetchall()
        per_format_rows = {}
        for fmt in (int(LeagueType.REDRAFT), int(LeagueType.KEEPER),
                    int(LeagueType.DYNASTY)):
            per_format_rows[fmt] = conn.execute(
                format_velocity_query,
                (fmt, recrawl_days, RECRAWL_MIN_SEASON, _format_guarantee_size(batch_size)),
            ).fetchall()
        velocity_rows = conn.execute(
            velocity_query, (recrawl_days, RECRAWL_MIN_SEASON, batch_size)
        ).fetchall()
        merged = _merge_crawl_batches(
            velocity_rows, reserve_rows, batch_size, new_rows=new_rows)
        return _merge_with_format_guarantees(
            merged, per_format_rows, batch_size)


def _mark_crawled_batch(updates: list) -> None:
    """Batch-update last_crawled_at/week plus velocity counters for multiple leagues.

    Each update is (week, league_id, new_trades) or
    (week, league_id, new_trades, last_trade_at): total_trades
    accumulates, and last_trade_at advances to the provided timestamp -
    the newest *actually inserted* trade's created_at - when one is
    given, and is left unchanged when it is not.

    last_trade_at must never be stamped with the crawl time (the old
    NOW() behaviour): the velocity pick orders by it, so crawl-time
    stamps made whichever format yielded trades last night top the
    order again tonight, a self-reinforcing capture that starved
    dynasty and redraft of batch slots for 13 days in Nov 2026.
    """
    if not updates:
        return
    normalized = []
    for update in updates:
        week, lid, n = update[0], update[1], update[2]
        last_trade_at = update[3] if len(update) > 3 else None
        normalized.append((week, lid, n, last_trade_at))
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE trade_intel_leagues AS t
            SET last_crawled_at = NOW(),
                last_crawled_week = v.week,
                total_trades = t.total_trades + v.new_trades,
                last_trade_at = CASE
                    WHEN v.last_trade_at IS NULL THEN t.last_trade_at
                    ELSE GREATEST(COALESCE(t.last_trade_at, v.last_trade_at),
                                  v.last_trade_at)
                END
            FROM (VALUES """ + ",".join(["(%s::int, %s::text, %s::int, %s::timestamptz)"] * len(normalized)) + """) AS v(week, league_id, new_trades, last_trade_at)
            WHERE t.league_id = v.league_id
            """,
            [val for week, lid, n, ts in normalized
             for val in (week, lid, n, ts)]
        )


def _crawl_one(row: dict, end_week: int, override_start_week: Optional[int] = None) -> Tuple[str, int, Any, Optional[datetime]]:
    """Crawl a single league. Runs inside a thread pool worker.

    Returns (league_id, new_trades, league_type, max_created_at), where
    max_created_at is the newest inserted trade's timestamp (or None).
    """
    league_id = row["league_id"]
    season = row["season"]
    league_type = row.get("league_type", int(LeagueType.DYNASTY))
    if override_start_week is not None:
        start_week = override_start_week
    elif row.get("last_crawled_week") is None:
        # Never crawled: start at week 0. Sleeper buckets pre-week-1
        # (offseason) trades into week 0, and starting at week 1 dropped
        # them for every league's first crawl.
        start_week = 0
    else:
        # Refetch the last marked week: a league is marked AT the week
        # it was crawled through, but that week's Sleeper transaction
        # bucket keeps filling until the week ends. Starting at
        # last_crawled_week + 1 (the old behaviour) permanently skipped
        # every trade made later in an already-marked week. Inserts are
        # idempotent (ON CONFLICT DO NOTHING), so the refetch is cheap.
        start_week = row["last_crawled_week"] or 0
    if start_week > end_week:
        return league_id, 0, league_type, None
    try:
        n, max_created_at = crawl_league_detailed(
            league_id, season, start_week=start_week, end_week=end_week)
        return league_id, n, league_type, max_created_at
    except Exception as exc:
        logger.warning("[crawler] League %s failed: %s", league_id, exc)
        return league_id, 0, league_type, None


def run_crawl(batch_size: int = 500, workers: int = 10, crawl_mode: str = "new", recrawl_days: int = 7) -> dict:
    """
    Crawl one batch of leagues in parallel.

    workers: concurrent leagues (default 20 - safe for I/O-bound HTTP workload)
    Each league internally fetches its weeks in parallel (up to 8 concurrent week requests).
    
    crawl_mode: 'new' (uncrawled leagues), 'existing' (re-crawl), 'both' (mixed)
    recrawl_days: for 'existing' mode, only re-crawl leagues not crawled in X days
    """
    current_week = _current_nfl_week()
    current_season = _current_nfl_season()
    leagues = _leagues_to_crawl(batch_size, crawl_mode, recrawl_days)
    # Per-league end week: a completed season is crawled in full (week 18),
    # not truncated at the current season's week. Marking below records
    # this same per-league week, so a historical league's
    # last_crawled_week honestly reflects how far it was fetched.
    end_week_by_league = {
        row["league_id"]: _season_end_week(
            row.get("season"), current_season, current_week)
        for row in leagues
    }
    dynasty_trades = 0
    redraft_trades = 0
    keeper_trades = 0
    dynasty_leagues = 0
    redraft_leagues = 0
    keeper_leagues = 0
    mark_batch: list[tuple] = []

    # For existing-mode re-crawls, always start from week 0 so we pick up
    # the full season including offseason trades - and any weeks whose
    # start_week would otherwise exceed the end week (common in the
    # offseason when last_crawled_week == 18).
    start_week_override = 0 if crawl_mode == "existing" else None

    print(f"[crawler] Crawling {len(leagues)} leagues with {workers} workers, week={current_week}")

    completed_count = 0
    # Bound the number of futures alive at once instead of submitting the whole
    # batch up front. With a large batch this keeps only ~in_flight_cap task
    # objects (and their pending HTTP responses) resident, replenishing as each
    # league finishes — the all-at-once submit grew peak memory with batch_size.
    # workers*2 (not *4): each in-flight league also fetches weeks with 2
    # inner workers, so *4 doubled the concurrent JSON peak on the 512Mi cron.
    in_flight_cap = max(workers * 2, workers)
    league_iter = iter(leagues)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for row in league_iter:
            futures[executor.submit(_crawl_one, row, end_week_by_league[row["league_id"]], start_week_override)] = row["league_id"]
            if len(futures) >= in_flight_cap:
                break

        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                futures.pop(future, None)
                completed_count += 1
                league_id, n, league_type, max_created_at = future.result()
                mark_batch.append(
                    (end_week_by_league.get(league_id, current_week),
                     league_id, n, max_created_at))

                if n > 0:
                    if league_type == LeagueType.DYNASTY:
                        dynasty_trades += n
                        dynasty_leagues += 1
                    elif league_type == LeagueType.REDRAFT:
                        redraft_trades += n
                        redraft_leagues += 1
                    elif league_type == LeagueType.KEEPER:
                        keeper_trades += n
                        keeper_leagues += 1

                # Flush mark batch every 50 to avoid holding too many updates
                if len(mark_batch) >= 50:
                    _mark_crawled_batch(mark_batch)
                    mark_batch = []

                # Top up the in-flight set with the next queued league.
                next_row = next(league_iter, None)
                if next_row is not None:
                    futures[executor.submit(_crawl_one, next_row, end_week_by_league[next_row["league_id"]], start_week_override)] = next_row["league_id"]

    if mark_batch:
        _mark_crawled_batch(mark_batch)

    # Print summary by league type
    total_trades  = dynasty_trades + redraft_trades + keeper_trades
    total_leagues = dynasty_leagues + redraft_leagues + keeper_leagues
    print(f"[crawler] Dynasty: {dynasty_trades} trades from {dynasty_leagues} leagues")
    print(f"[crawler] Redraft: {redraft_trades} trades from {redraft_leagues} leagues")
    print(f"[crawler] Keeper: {keeper_trades} trades from {keeper_leagues} leagues")
    print(f"[crawler] Done. {total_trades} new trades across {total_leagues} leagues.")
    return {
        "dynasty_trades":  dynasty_trades,
        "redraft_trades":  redraft_trades,
        "keeper_trades":   keeper_trades,
        "dynasty_leagues": dynasty_leagues,
        "redraft_leagues": redraft_leagues,
        "keeper_leagues":  keeper_leagues,
        # Aliases expected by run_trade_intel_extended.py
        "new_trades":      total_trades,
        "leagues_crawled": total_leagues,
    }


if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    result = run_crawl()
    print(result)
