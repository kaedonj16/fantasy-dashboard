"""Deploy-time warmup of shared caches and recently-visited league contexts.

Every deploy wipes the per-worker in-memory caches, so the first requests on
each gunicorn worker pay full cold rebuilds (league context builds stall
requests for 7-28s). Gunicorn's ``post_fork`` hook (see ``gunicorn_conf.py``)
runs :func:`warm_shared_caches` in a daemon thread inside each worker AFTER
the port bind, so warmup never blocks the bind and never stalls a request.

Two phases:
- League-INDEPENDENT shared caches (players, projections, usage trends...).
- Recently-VISITED league contexts: the leagues accounts actually opened in
  the last week are warmed in the background too, so the first real visit
  after a deploy finds them cached instead of building synchronously.

Warming is best-effort and fail-soft: each step is isolated, exceptions are
logged and swallowed, and the whole pass never raises.

Disable with ``STARTUP_WARMUP_ENABLED=0``.

League-context warming (the ``recent_leagues`` step) is enabled by
default: each warmed context is large and the per-worker warmup was a
major contributor to OOM crashes on the 2GB Render box, so it shipped
opt-in -- but on the 8GB Hetzner box (2026-12-20) the headroom exists,
and cold league contexts after every deploy / worker recycle are the
site's biggest first-load stall. Disable with ``WARM_LEAGUE_CONTEXTS=0``
if memory pressure ever returns.
"""
from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("STARTUP_WARMUP_ENABLED", "1").lower() not in {
    "0", "false", "no", "off",
}

# League-context warming is ON by default (see module docstring); only an
# explicit opt-out value disables it.
_WARM_LEAGUE_CONTEXTS = os.environ.get(
    "WARM_LEAGUE_CONTEXTS", ""
).strip().lower() not in {"0", "false", "no", "off"}

_warmup_thread: threading.Thread | None = None

# Runtime index files the web process reads from cache/ at request time.
# They are committed in the repo and ship inside the Docker image; if a
# deploy path ever drops them again (the 2026-12-20 Hetzner flip did, via
# .dockerignore), player names silently degrade to raw provider IDs
# site-wide with no other symptom, so the warmup pass checks for them,
# logs loudly, and emails an ops alert. The check never raises and never
# blocks boot.
_RUNTIME_INDEX_FILES = (
    "players_index.json",
    "players_index_relevant.json",
    "idp_players_index.json",
    "teams_index.json",
    "value_scale_1qb.json",
)

# One alert per process boot: warmup runs once per worker, and a missing
# index is a deploy-level fact, not a per-request event.
_INDEX_ALERT_ATTEMPTED = False


def missing_runtime_index_files(cache_dir=None) -> list[str]:
    """Names of required cache/ index files absent from ``cache_dir``.

    Defaults to the app's real cache dir (utils.data_cache.CACHE_DIR).
    Pure filesystem check: never raises; [] means everything is present.
    """
    if cache_dir is None:
        try:
            from utils.data_cache import CACHE_DIR

            cache_dir = CACHE_DIR
        except Exception:  # noqa: BLE001 - the guard must never break warmup
            return []
    missing = []
    for name in _RUNTIME_INDEX_FILES:
        try:
            present = os.path.isfile(os.path.join(cache_dir, name))
        except Exception:  # noqa: BLE001
            present = False
        if not present:
            missing.append(name)
    return missing


def _index_alert_recipient() -> str:
    """Ops alert recipient: OPS_ALERT_EMAIL, else the report/owner chain
    the weekly breakout report already uses."""
    for key in ("OPS_ALERT_EMAIL", "BREAKOUT_REPORT_EMAIL", "EMAIL_USER"):
        value = (os.environ.get(key) or "").strip()
        if value:
            return value
    return ""


def _players_index_covered_by_db() -> bool:
    """True when a fresh players_index_snapshot makes the missing
    players_index.json file harmless (the web reads the DB first)."""
    try:
        from dashboard_services.players_index_store import (
            load_players_index_snapshot,
        )

        return bool(load_players_index_snapshot())
    except Exception:  # noqa: BLE001 - fail-soft: treat as uncovered
        return False


def _send_missing_index_alert(missing: list[str]) -> bool:
    """Email one ops alert about missing runtime index files.

    At most one attempt per process boot. Fail-soft: no recipient or an
    unconfigured mailer just logs. Returns True only when a send was
    accepted by the provider.
    """
    global _INDEX_ALERT_ATTEMPTED
    if _INDEX_ALERT_ATTEMPTED:
        return False
    _INDEX_ALERT_ATTEMPTED = True
    recipient = _index_alert_recipient()
    if not recipient:
        logger.warning(
            "[startup-warmup] no ops alert recipient configured "
            "(OPS_ALERT_EMAIL / BREAKOUT_REPORT_EMAIL / EMAIL_USER); "
            "missing-index alert not sent for: %s",
            ", ".join(missing),
        )
        return False
    try:
        from utils.email import send_email

        names = ", ".join(f"cache/{name}" for name in missing)
        text = (
            "BR Fantasy boot check found runtime index file(s) missing "
            f"from the web container: {names}.\n\n"
            "Player names and values degrade (raw provider IDs) until "
            "the files are restored. They are committed in the repo and "
            "ship in the Docker image; check .dockerignore and the "
            "/app/cache persistent storage. A fresh players_index_snapshot "
            "in the DB covers players_index.json only."
        )
        result = send_email(
            to=recipient,
            subject="[BR Fantasy] Missing runtime index file(s) at boot",
            html="<p>" + text.replace("\n", "<br>") + "</p>",
            text=text,
            tags=["ops-alert", "missing-runtime-index"],
        )
        if result is not None and getattr(result, "ok", False):
            logger.warning(
                "[startup-warmup] missing-index alert emailed to %s",
                recipient,
            )
            return True
        logger.warning(
            "[startup-warmup] missing-index alert send not accepted: %s",
            getattr(result, "error", result),
        )
    except Exception:  # noqa: BLE001 - the alert must never break warmup
        logger.warning(
            "[startup-warmup] missing-index alert failed", exc_info=True
        )
    return False


def check_runtime_index_files() -> list[str]:
    """Warn loudly (and alert once) for each missing runtime index file.

    players_index.json is exempt from the email when a fresh DB snapshot
    covers it -- the web reads the snapshot first, so names do not
    degrade. The log warnings fire regardless. Never raises.
    """
    try:
        missing = missing_runtime_index_files()
    except Exception:  # noqa: BLE001 - the tripwire must never break warmup
        logger.warning(
            "[startup-warmup] runtime index check failed", exc_info=True
        )
        return []
    for name in missing:
        logger.warning(
            "[startup-warmup] MISSING runtime index file: cache/%s -- "
            "player names and values will degrade until it is restored. "
            "It is committed in the repo and ships in the Docker image; "
            "check .dockerignore and the /app/cache persistent storage.",
            name,
        )
    if not missing:
        logger.info(
            "[startup-warmup] runtime index files present (%d checked)",
            len(_RUNTIME_INDEX_FILES),
        )
        return missing
    alertable = [
        name
        for name in missing
        if name != "players_index.json" or not _players_index_covered_by_db()
    ]
    if alertable:
        _send_missing_index_alert(alertable)
    return missing


def _step(name: str, fn) -> None:
    started = time.monotonic()
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - warmup must never raise
        logger.warning("[startup-warmup] %s failed: %s", name, exc)
    else:
        logger.info(
            "[startup-warmup] %s warmed in %.1fs",
            name, time.monotonic() - started,
        )


def _current_season() -> int:
    try:
        from dashboard_services.api import get_nfl_state
        state = get_nfl_state() or {}
        return int(state.get("season") or 0) or _fallback_season()
    except Exception:  # noqa: BLE001 - fall back to calendar year
        return _fallback_season()


def _fallback_season() -> int:
    from datetime import datetime
    return datetime.now().year


def _load_model_value_table() -> None:
    # Deferred import: app.py is fully loaded by the time post_fork fires.
    from app import get_model_value_table_cached
    get_model_value_table_cached()


def _load_ros_map() -> None:
    # The ROS rankings cold path (utils.ros_rankings.load_ros_map) is a
    # pool-wide build behind a broad file-mtime signature: before this
    # step, the first /rankings/rest-of-season hit on every fresh or
    # recycled worker paid it (3.5-4s first hits in the Dec 28 / Jan 1
    # measurements, the homepage's cold family too: the dashboard reads
    # the same shared caches). Warming it here moves the build to the
    # post_fork daemon thread; the build is single-flighted in-process,
    # so a request racing the warm thread shares it instead of paying
    # a second build.
    from utils.ros_rankings import load_ros_map
    load_ros_map(_current_season())


def _load_landing_demo() -> None:
    # The guest homepage's demo payload (app._landing_demo_json) is a
    # per-worker in-process cache whose cold build reads the current
    # values from the DB (~0.4s in production); before this step, the
    # first guest hit on every fresh or recycled worker paid it inline.
    # The build is single-flighted in app.py, so a request racing the
    # warm thread shares it instead of paying a second build.
    # Deferred import: app.py is fully loaded by the time post_fork fires.
    from app import _landing_demo_json
    _landing_demo_json()


def _load_trade_count() -> None:
    # The guest hero's trade-count label reads a 1h in-process cache
    # whose cold entry is a COUNT(*) over the 2.5M-row trades table
    # (~0.2-0.7s in production); the first guest hit of every fresh
    # worker used to pay it inline. Single-flighted at the source
    # (routes.misc_api_bp.get_trade_count_total).
    from routes.misc_api_bp import get_trade_count_total
    get_trade_count_total()


def _trip_memory_snapshot() -> None:
    # The periodic [memory] snapshot (app._maybe_log_memory_snapshot,
    # throttled to one per 600s per worker) deep-sizes every cache --
    # measured ~0.6-0.7s in production -- and its throttle clock starts
    # at boot, so the first real request on every fresh or recycled
    # worker pays it inside _perf_record (it was the largest single
    # piece of the guest homepage's cold first hit once the builders
    # were warmed). Tripping it here, after the shared caches are
    # warm, moves that first walk onto the warmup thread; the snapshot
    # still logs, and the 600s cadence simply runs from boot instead
    # of from the first visitor. Deferred import: app.py is fully
    # loaded by the time post_fork fires.
    from app import _maybe_log_memory_snapshot
    _maybe_log_memory_snapshot()


def _load_role_labels() -> None:
    # get_role_labels is the other pool-wide build the rankings pages
    # (ROS included) read on every hit; its 15-minute TTL cache used to
    # make whichever request landed on the expiry pay the rebuild.
    # Warming it at boot starts the TTL clock at deploy time instead of
    # at the first visitor.
    from dashboard_services.player_roles import get_role_labels
    get_role_labels(_current_season())


def _kick_player_modal_warm() -> None:
    # The player modal's league-independent sub-caches (weekly points and
    # season rank rows under the default scoring signature, the Sleeper
    # players feed, week conditions/projections) are per-worker and
    # process-local: too large and too league-signature-keyed for the
    # shared Redis store (512KB JSON envelopes), so they cannot be shared
    # across workers -- they must be FILLED in each worker. They used to
    # be kicked lazily from the first player-details request of the
    # process, so early opens on a fresh/recycled worker raced the warm
    # thread and paid the builds inline. Kicking the same once-per-
    # process pass from post_fork (via app's guarded entry point, which
    # also suppresses the later lazy kick) moves the race off user
    # requests entirely. Deferred import: app.py is fully loaded by the
    # time post_fork fires.
    from app import _kick_player_modal_warm as _kick
    _kick()


def _recent_league_visits(limit: int = 20, days: int = 7) -> list[tuple[str, str, int]]:
    """Distinct (platform, league_id, season) visited in the last `days` days.

    Returns at most `limit` rows, most-recent first. Empty on any DB error.
    """
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT ON (platform, league_id, season)
                    platform, league_id, season
                FROM account_league_visits
                WHERE last_visit_at > now() - (%s || ' days')::interval
                ORDER BY platform, league_id, season, last_visit_at DESC
                LIMIT %s
                """,
                (str(days), limit),
            ).fetchall()
        out = []
        for r in rows:
            try:
                platform, league_id, season = r[0], r[1], int(r[2])
            except (TypeError, ValueError, IndexError):
                continue
            if not platform or not league_id:
                continue
            out.append((str(platform), str(league_id), season))
        return out
    except Exception:
        logger.debug("[startup-warmup] recent league visits lookup failed", exc_info=True)
        return []


def _warm_recent_leagues() -> None:
    """Background-warm contexts for recently-visited leagues.

    Uses app's _warm_league_ctx_async, which builds each context in a daemon
    thread behind the per-process warm semaphore and the cross-worker
    single-flight lock, so workers never duplicate provider work and never
    exceed the memory budget for concurrent builds.
    """
    # Deferred import: app.py is fully loaded by the time post_fork fires.
    from app import _warm_league_ctx_async
    for platform, league_id, season in _recent_league_visits():
        try:
            _warm_league_ctx_async(platform, league_id, season)
        except Exception:
            logger.debug(
                "[startup-warmup] warm dispatch failed for %s/%s",
                platform, league_id, exc_info=True,
            )


def warm_shared_caches() -> None:
    """Warm league-independent caches in this worker. Never raises."""
    try:
        check_runtime_index_files()
    except Exception:  # noqa: BLE001 - the tripwire must never break warmup
        logger.warning(
            "[startup-warmup] runtime index check raised", exc_info=True
        )
    if not _ENABLED:
        logger.info("[startup-warmup] disabled via STARTUP_WARMUP_ENABLED=0")
        return
    season = _current_season()

    def _nfl_state():
        from dashboard_services.api import get_nfl_state
        get_nfl_state()

    def _players_index():
        from utils.utils import load_players_index
        load_players_index()

    def _nfl_players():
        from dashboard_services.api import get_nfl_players
        get_nfl_players()

    def _season_projections():
        from data_building.fetch_projections import (
            fetch_sleeper_season_ppg_variants,
        )
        fetch_sleeper_season_ppg_variants(season)

    def _usage_trends():
        from data_building.weekly_metrics import get_usage_trends
        get_usage_trends(season)

    steps = [
        ("nfl_state", _nfl_state),
        ("players_index", _players_index),
        ("nfl_players", _nfl_players),
        ("season_projections", _season_projections),
        ("usage_trends", _usage_trends),
        ("model_value_table", _load_model_value_table),
        ("landing_demo", _load_landing_demo),
        ("trade_count", _load_trade_count),
        ("ros_map", _load_ros_map),
        ("role_labels", _load_role_labels),
        ("player_modal", _kick_player_modal_warm),
        ("memory_snapshot", _trip_memory_snapshot),
    ]
    if _WARM_LEAGUE_CONTEXTS:
        steps.append(("recent_leagues", _warm_recent_leagues))
    else:
        logger.info(
            "[startup-warmup] league-context warming disabled via "
            "WARM_LEAGUE_CONTEXTS opt-out"
        )
    for name, fn in steps:
        _step(name, fn)


def warm_shared_caches_async() -> threading.Thread | None:
    """Spawn the warmup in a daemon thread; returns the thread (or None)."""
    global _warmup_thread
    if not _ENABLED:
        return None
    thread = threading.Thread(
        target=warm_shared_caches,
        name="startup-warmup",
        daemon=True,
    )
    thread.start()
    _warmup_thread = thread
    return thread
