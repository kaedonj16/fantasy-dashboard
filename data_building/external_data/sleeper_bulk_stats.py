# dashboard_services/sleeper_bulk_stats.py

import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from utils.utils import load_relevant_index, write_json, read_json, resolve_json_path

SLEEPER_BASE = "https://api.sleeper.app"
SLEEPER_STATS_BASE = "https://api.sleeper.com"  # or .com depending on your system
ALLOWED_POS = ["RB", "WR", "TE"]

WEEK_CACHE_TTL = 24 * 60 * 60  # 1 day, adjust as you want
CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def _week_cache_path(season: int, week: int) -> str:
    return os.path.join(CACHE_DIR, f"sleeper_stats/sleeper_stats_s{season}_w{week}.json")


def _is_cache_fresh(path: str) -> bool:
    if not os.path.exists(path):
        return False
    mtime = os.path.getmtime(path)
    return (time.time() - mtime) <= WEEK_CACHE_TTL


def fetch_week_stats(season: int, week: int, force: bool = False) -> Dict[str, Any]:
    """
    Load stats for a single NFL week from the existing cache file.
    If the file does not exist (or is unreadable / wrong shape), fetch from Sleeper and write it.

    A *populated* cache file is authoritative and returned as-is. An **empty**
    cache (``{}``) is treated as a miss once it is older than ``WEEK_CACHE_TTL``:
    an empty file is only ever a pre-kickoff placeholder (including the empty
    files that ship in the repo), so a week that already has games would
    otherwise stay permanently blank — the game log and everything downstream
    would keep showing projections for games that were actually played. Refetch
    is gated by the TTL so genuinely future / bye weeks (which Sleeper keeps
    returning ``{}`` for) are not re-hit on every call.

    ``force=True`` bypasses the cache read entirely and always refetches from
    Sleeper, writing the result. This is required for the *in-progress* week:
    a populated cache normally wins forever, so once that week's file has any
    (partial) data, later-finishing games would never be picked up. The live
    advanced-metrics refresh forces the current week so a game that just went
    final lands in the box scores within minutes rather than at the next daily
    cron. Completed / past weeks never need it (their caches are immutable).
    """
    cache_path = Path(_week_cache_path(season, week))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Shipped historical weeks are stored gzipped (.json.gz); the writer
    # below keeps producing plain .json for runtime-fetched weeks. Read
    # whichever variant exists; writes always target the plain path.
    read_path = Path(resolve_json_path(str(cache_path)))

    # 1) Load: a non-empty cache wins; an empty-but-fresh cache is kept to avoid
    #    hammering Sleeper for weeks with no games yet. Empty + stale falls
    #    through to a refetch so real stats land once the games are played.
    #    force=True skips the read so the in-progress week always refetches.
    if not force and read_path.exists():
        try:
            data = read_json(str(read_path))
            if isinstance(data, dict):
                if data or _is_cache_fresh(str(read_path)):
                    return data
                print(f"[sleeper_bulk_stats] Empty stale cache {read_path.name}; refetching...")
            else:
                print(f"[sleeper_bulk_stats] Existing file is not a dict ({type(data)}): {read_path.name}. Refetching...")
        except json.JSONDecodeError as e:
            print(f"[sleeper_bulk_stats] Corrupt JSON at {read_path.name}: {e}. Refetching...")
        except Exception as e:
            print(f"[sleeper_bulk_stats] Error reading {read_path.name}: {e}. Refetching...")

    # 2) Fetch if missing / bad
    url = f"{SLEEPER_BASE}/v1/stats/nfl/regular/{season}/{week}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    if not isinstance(data, dict):
        print(f"[sleeper_bulk_stats] WARNING: Sleeper returned non-dict ({type(data)}); using empty dict.")
        data = {}

    # 3) Save and return
    write_json(str(cache_path), data)
    return data


def fetch_season_stats(season: int, weeks: List[int]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Fetch stats for multiple weeks in a season.

    Returns: {week: [stats_dict, ...], ...}
    """
    out: Dict[int, List[Dict[str, Any]]] = {}
    for w in weeks:
        out[w] = fetch_week_stats(season, w)
    return out


MAX_WORKERS = 4  # keep low to cap memory from concurrent JSON parsing


def fetch_season_redzone_stats(season: int) -> Dict[str, dict]:
    """
    Fetch Sleeper redzone stats for all relevant players in parallel.

    Uses daily caching to avoid hundreds of API calls on every run.

    Returns:
        {
            "9509": {
                "rec_rz_tgt_pg": 1.8,
                "rush_rz_att_pg": 2.0,
                "rz_touches_pg": 3.8
            },
            ...
        }
    """
    # Check cache first (daily cache)
    cache_path = Path(CACHE_DIR) / "sleeper_stats" / f"redzone_stats_{season}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if _is_cache_fresh(str(cache_path)):
        try:
            print(f"[sleeper_redzone] Loading from cache: {cache_path.name}")
            cached_data = read_json(str(cache_path))
            if isinstance(cached_data, dict):
                print(f"[sleeper_redzone] Loaded {len(cached_data)} players from cache")
                return cached_data
        except Exception as e:
            print(f"[sleeper_redzone] Cache read failed: {e}, fetching fresh data")

    players_index = load_relevant_index()

    # Only query players we actually care about
    pids = [
        pid
        for pid, meta in players_index.items()
        if (meta or {}).get("pos") in ALLOWED_POS
    ]

    print(f"[sleeper_redzone] Fetching stats for {len(pids)} players in parallel...")

    rz_map: Dict[str, dict] = {}

    # one Session reused for all requests
    session = requests.Session()

    def fetch_one(pid: str):
        url = (
            f"{SLEEPER_STATS_BASE}/stats/nfl/player/{pid}"
            f"?season_type=regular&season={season}"
        )
        try:
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                print(f"[sleeper_redzone] {pid} -> HTTP {resp.status_code}, skipping")
                return pid, None

            data = resp.json()
            if not isinstance(data, dict):
                return pid, None

            stats = data.get("stats") or {}
            rec_rz_tgt = float(stats.get("rec_rz_tgt") or 0.0)
            rush_rz_att = float(stats.get("rush_rz_att") or 0.0)

            games = stats.get("gp") or 0
            try:
                games = float(games)
            except Exception:
                games = 0.0

            if games <= 0:
                return pid, None

            rec_rz_pg = rec_rz_tgt / games
            rush_rz_pg = rush_rz_att / games

            return pid, {
                "rec_rz_tgt_pg": rec_rz_pg,
                "rush_rz_att_pg": rush_rz_pg,
                "rz_touches_pg": rec_rz_pg + rush_rz_pg,
            }
        except Exception as e:
            print(f"[sleeper_redzone] Error for {pid}: {e}")
            return pid, None

    # Run in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(fetch_one, pid): pid for pid in pids}
        for fut in concurrent.futures.as_completed(futures):
            pid, result = fut.result()
            if result is not None:
                rz_map[pid] = result

    print(f"[sleeper_redzone] Built redzone stats for {len(rz_map)} players")

    # Save to cache
    write_json(str(cache_path), rz_map)
    print(f"[sleeper_redzone] Cached results to {cache_path.name}")

    return rz_map
