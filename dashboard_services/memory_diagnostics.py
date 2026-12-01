"""Low-overhead, opt-in process memory snapshots for startup logs."""
from __future__ import annotations

import os
import sys


def current_rss_mb() -> float:
    """Read current RSS without adding a psutil dependency."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as handle:
            resident_pages = int(handle.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        try:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
        except (ImportError, OSError):
            return 0.0


# (module, attribute, label) for the large per-worker stores whose growth
# the periodic [memory] snapshots exist to catch. Resolved lazily through
# sys.modules like the checks below, so a module that has not been imported
# yet (or a store that has been renamed) simply contributes no count
# instead of breaking the snapshot.
_EXTRA_STORES = (
    ("app", "DASHBOARD_CACHE", "league_ctx"),
    ("app", "_PLAYOFF_SIM_CACHE", "playoff_sim"),
    ("app", "_WEEK_STAT_INDEX", "week_stat_index"),
    ("app", "_PLAYER_DETAILS_CACHE", "player_details"),
    ("utils.players", "_BOX_PAYLOAD_CACHE", "box_payload"),
    ("dashboard_services.pages.history_page", "_WRAPPED_ROSTER_WEEK_CACHE", "wrapped_roster_week"),
    ("dashboard_services.pages.history_page", "_WRAPPED_PLAYER_CACHE", "wrapped_players"),
    ("dashboard_services.matchups", "_sleeper_live_stats_memo", "live_stats_memo"),
    ("utils.rb_usage", "_PBP_CACHE", "pbp_seasons"),
    ("dashboard_services.market_intelligence.repository", "_TABLE_CACHE", "market_tables"),
    ("data_building.simulate_playoff_odds", "_SIM_STATE_CACHE", "sim_states"),
    ("data_building.simulate_playoff_odds", "_SIM_FREEZE_CACHE", "sim_freezes"),
    # Portfolio-actions scan stores (routes/user_pages_bp): _ACTIONS_LATEST
    # was unbounded and uncounted until the Nov 30 round-2 fix -- full
    # board payloads per (viewer, season, week), freshness-checked on read
    # only. _ACTIONS_CACHE is TTL-pruned on write but counted here too so
    # the snapshot shows the whole scan family.
    ("routes.user_pages_bp", "_ACTIONS_LATEST", "actions_latest"),
    ("routes.user_pages_bp", "_ACTIONS_CACHE", "actions_cache"),
)


def cache_entry_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    api = sys.modules.get("dashboard_services.api")
    if api is not None and hasattr(api, "ttl_cache_entry_counts"):
        counts["dashboard_ttl"] = sum(api.ttl_cache_entry_counts().values())
    utils = sys.modules.get("utils.utils")
    if utils is not None and hasattr(utils, "_JSON_CACHE"):
        lock = getattr(utils, "_JSON_CACHE_LOCK", None)
        if lock:
            with lock:
                counts["parsed_json"] = len(utils._JSON_CACHE)
        else:
            counts["parsed_json"] = len(utils._JSON_CACHE)
    for module_name, attr, label in _EXTRA_STORES:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        store = getattr(module, attr, None)
        if store is None:
            continue
        try:
            counts[label] = len(store)
        except TypeError:
            continue
    return counts


def format_memory_snapshot(label: str) -> str:
    counts = cache_entry_counts()
    cache_text = ",".join(f"{key}={value}" for key, value in sorted(counts.items())) or "none"
    return f"[memory] {label} pid={os.getpid()} rss={current_rss_mb():.1f}MiB caches={cache_text}"
