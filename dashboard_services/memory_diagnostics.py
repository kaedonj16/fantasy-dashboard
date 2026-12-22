"""Low-overhead, opt-in process memory snapshots for startup logs."""
from __future__ import annotations

import os
import sys
import threading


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
    # League-players board family (app): byte-budgeted LRU caches since
    # the Dec 22 guardrail batch. Counted/sized here so a raise that does
    # not plateau under its byte budget is visible in the snapshots
    # instead of inferred from RSS alone.
    ("app", "_LP_OVERLAY_CACHE", "lp_overlay"),
    ("app", "_LP_BOARD_JSON_CACHE", "lp_board_json"),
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


# Byte-size estimation budget for one walk. The Dec 5 OOM snapshots showed
# entry counts cannot explain the ~800 MiB warm-up step (dashboard_ttl went
# 21 -> 76 while RSS jumped ~800 MiB), so the snapshot also estimates the
# bytes inside each store. The walk is deliberately bounded: if a graph
# cannot be walked inside the budget (too many nodes, too deep, mutated
# mid-walk), its size is reported as unknown ("?") rather than guessed.
_SIZE_MAX_NODES = 2_000_000
_SIZE_MAX_DEPTH = 64
_CONTAINER_TYPES = (dict, list, tuple, set, frozenset)
# Scalars are counted per reference and never memoized: they dominate the
# node count of payload graphs (every dict key/value in the ~11k-player
# payload), and a seen-set entry per scalar would cost more memory than
# the walk saves. Shared CONTAINERS and shared non-scalar objects (e.g. a
# DataFrame referenced by two ctx entries) are memoized by id and counted
# once -- those are the referents whose double-counting distorted sizes.
_SCALAR_TYPES = (str, bytes, int, float, bool, type(None))


def estimate_deep_size(
    root: object,
    *,
    max_nodes: int = _SIZE_MAX_NODES,
    max_depth: int = _SIZE_MAX_DEPTH,
    seen: set[int] | None = None,
) -> int | None:
    """Bounded deep-size estimate in bytes, or None when it cannot complete.

    Only plain containers (dict/list/tuple/set/frozenset) are descended
    into; every other object is a sys.getsizeof leaf (which for objects
    like DataFrames includes their backing buffers via __sizeof__).
    Cycles and shared referents are counted once via a seen-id set of
    containers and non-scalar objects; shared scalar leaves are counted
    per reference, which keeps this an estimate, not an audit. A caller
    walking several roots that share referents (the league_ctx entries)
    may pass one ``seen`` set across calls so each shared object is
    counted once for the whole group; the node budget then applies per
    call, and memoized hits are free.
    """
    if seen is None:
        seen = set()
    total = 0
    nodes = 0
    stack: list[tuple[object, int]] = [(root, 0)]
    while stack:
        obj, depth = stack.pop()
        if not isinstance(obj, _SCALAR_TYPES):
            obj_id = id(obj)
            if obj_id in seen:
                continue
            seen.add(obj_id)
        nodes += 1
        if nodes > max_nodes:
            return None
        try:
            total += sys.getsizeof(obj)
        except (TypeError, ValueError):
            return None
        if isinstance(obj, _CONTAINER_TYPES):
            if depth >= max_depth:
                # A truncated walk would under-report; report unknown.
                return None
            if isinstance(obj, dict):
                for key, value in obj.items():
                    stack.append((key, depth + 1))
                    stack.append((value, depth + 1))
            else:
                for item in obj:
                    stack.append((item, depth + 1))
    return total


def _safe_estimate(store: object, *, seen: set[int] | None = None) -> int | None:
    try:
        # max_nodes is read from the module constant at call time (not the
        # def-time default) so every store walk shares one budget knob.
        return estimate_deep_size(store, max_nodes=_SIZE_MAX_NODES, seen=seen)
    except Exception:
        # A store mutated mid-walk (dict changed size) or an exotic
        # __sizeof__ must never break the snapshot; size is unknown.
        return None


# The league-independent globals a built ctx carries as shared references
# (mirrors app._LEAGUE_CTX_REDIS_GLOBAL_KEYS; resolved from the app module
# when available so the two never drift). A single ctx entry's reachable
# graph is dominated by these (~100 MB walked in production, vs a ~1 MB
# league-specific slice), and entries built across a globals reload pin
# DISTINCT generations of them, so one whole-store walk of DASHBOARD_CACHE
# blows the node budget at 3-4 entries and league_ctx reported "?" through
# the Dec 6 OOM -- exactly when the number mattered.
_FALLBACK_CTX_GLOBAL_KEYS = (
    "players", "players_map", "players_index", "teams_index",
    "model_value_table", "rookie_rankings",
)


def _ctx_global_keys() -> frozenset:
    app = sys.modules.get("app")
    keys = getattr(app, "_LEAGUE_CTX_REDIS_GLOBAL_KEYS", None) if app else None
    return frozenset(keys or _FALLBACK_CTX_GLOBAL_KEYS)


def _ctx_entry_slice_view(entry: object, global_keys: frozenset) -> object:
    """The entry with its ctx's shared-global values removed (fallback)."""
    if not isinstance(entry, dict):
        return entry
    ctx = entry.get("ctx")
    if not isinstance(ctx, dict):
        return entry
    view = dict(entry)
    view["ctx"] = {k: v for k, v in ctx.items() if k not in global_keys}
    return view


def _league_ctx_size(store: object) -> int | None:
    """Total unique bytes reachable from DASHBOARD_CACHE, always a number.

    Entries are walked one at a time against a single shared seen-set, so
    the shared globals are counted once for the store no matter how many
    entries reference them, and the node budget applies per entry (one
    entry's graph fits it: production measured a lone entry at 103.3 MB).
    An entry whose full walk still cannot complete falls back to its
    league-specific slice (globals excluded), so league_ctx degrades to a
    documented lower bound instead of "?".
    """
    if not isinstance(store, dict):
        return _safe_estimate(store)
    seen: set[int] = set()
    global_keys = _ctx_global_keys()
    total = 0
    for entry in list(store.values()):
        size = _safe_estimate(entry, seen=seen)
        if size is None:
            size = _safe_estimate(
                _ctx_entry_slice_view(entry, global_keys), seen=seen
            )
        if size is not None:
            total += size
    return total


def _dashboard_ttl_size(api: object) -> int | None:
    caches: list[object] = []
    for registry_name in ("_TTL_CACHES", "_TTL_CACHES_SEGREGATED"):
        registry = getattr(api, registry_name, None)
        if not registry:
            continue
        for item in registry:
            cache = item.get("cache") if isinstance(item, dict) else None
            if cache is not None:
                caches.append(cache)
    if not caches:
        return None
    return _safe_estimate(caches)


def cache_entry_sizes() -> dict[str, int | None]:
    """Estimated bytes per counted store (None = could not estimate safely)."""
    sizes: dict[str, int | None] = {}
    api = sys.modules.get("dashboard_services.api")
    if api is not None and hasattr(api, "ttl_cache_entry_counts"):
        sizes["dashboard_ttl"] = _dashboard_ttl_size(api)
    utils = sys.modules.get("utils.utils")
    if utils is not None and hasattr(utils, "_JSON_CACHE"):
        lock = getattr(utils, "_JSON_CACHE_LOCK", None)
        if lock:
            with lock:
                sizes["parsed_json"] = _safe_estimate(utils._JSON_CACHE)
        else:
            sizes["parsed_json"] = _safe_estimate(utils._JSON_CACHE)
    for module_name, attr, label in _EXTRA_STORES:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        store = getattr(module, attr, None)
        if store is None:
            continue
        try:
            len(store)
        except TypeError:
            continue
        if label == "league_ctx":
            sizes[label] = _league_ctx_size(store)
        else:
            sizes[label] = _safe_estimate(store)
    return sizes


def format_memory_snapshot(label: str) -> str:
    counts = cache_entry_counts()
    cache_text = ",".join(f"{key}={value}" for key, value in sorted(counts.items())) or "none"
    sizes = cache_entry_sizes()
    size_text = (
        ",".join(
            f"{key}:{'?' if value is None else f'{value / (1024 * 1024):.1f}'}"
            for key, value in sorted(sizes.items())
        )
        or "none"
    )
    return (
        f"[memory] {label} pid={os.getpid()} rss={current_rss_mb():.1f}MiB "
        f"caches={cache_text} sizes={size_text} threads={threading.active_count()}"
    )
