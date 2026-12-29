#!/usr/bin/env python3
"""
Production Startup Script
Entry point for Render deployment that handles initialization
before starting the Flask application.
"""

import os
import sys
from datetime import datetime

# This file lives at data_building/updates/startup.py; post_deploy lives at
# scripts/post_deploy.py under the repo root.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def resolve_post_deploy_script(repo_root=None):
    """Return the absolute path to scripts/post_deploy.py."""
    root = repo_root if repo_root is not None else _REPO_ROOT
    return os.path.join(root, "scripts", "post_deploy.py")


def _db_already_initialized() -> bool:
    """True when the production database already has its core tables.

    The previous first-run flag lived in tempfile.gettempdir(), which is
    fresh on every Render deploy, so the heavy first-time init
    (migrations + daily data build + full-app health check) ran before
    gunicorn on EVERY deploy and blocked the port bind -- failed deploys
    with "No open ports detected". Probing the database itself is the
    correct already-initialized signal.
    """
    try:
        from dashboard_services.db import get_conn
    except Exception as exc:  # pragma: no cover - defensive
        print(f"init check: could not import db layer ({exc}); assuming fresh")
        return False
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM player_values LIMIT 1")
                cur.fetchone()
        return True
    except Exception as exc:
        # UndefinedTable on a genuinely fresh database, or a transient
        # connection problem: fall through to init, whose own try/except
        # keeps startup moving toward gunicorn on failure.
        print(f"init check: probe failed ({type(exc).__name__}: {exc}); "
              "assuming fresh database")
        return False


def resolve_gunicorn_config():
    """Return (port, workers, threads) for the gunicorn command.

    Workers default to 3: the 1-worker default was a Render-era setting
    for the 2GB / 1 CPU box, where every worker pays the full post-fork
    warmup footprint (~265MB RSS measured locally for the shared caches
    alone) and a second worker bought almost no CPU parallelism on one
    core -- a My Leagues load OOM-restarted that instance. Production
    now runs on an 8GB / 4 vCPU box (Hetzner, since 2026-12-20), where
    3 workers x ~650MB steady state fits with room to spare and the
    extra processes buy real parallelism for the CPU-bound page builds.
    Threads carry the rest of the concurrency: 6 threads share one
    address space (4 was the Render-era default; raised 2026-12-22 --
    request threads are mostly provider/DB waits, and cheap card
    serves were dying in the backlog behind 7-28s league builds).
    Override with WEB_THREADS / WEB_WORKERS.
    """
    port = int(os.environ.get('PORT', 5000))
    workers = int(os.environ.get('WEB_WORKERS', 3))
    threads = int(os.environ.get('WEB_THREADS', 6))
    return port, workers, threads


def main():
    # Line-buffer stdout/stderr so Render logs show startup progress live.
    # A hang before the port bind is otherwise invisible: block-buffered
    # prints never flush when the process never reaches gunicorn.
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    from dashboard_services.memory_diagnostics import format_memory_snapshot
    print("Production Startup - Fantasy Dashboard")
    print(f"Started: {datetime.now().isoformat()}")
    print(format_memory_snapshot("web startup begin"))

    if _db_already_initialized():
        print("Database already initialized - skipping first-time init")
    else:
        print("Fresh database detected - running initialization...")
        print(format_memory_snapshot("before first-time initialization"))
        try:
            from scripts.initialize_production import main as init_main
            init_main()
            print("First-time initialization completed successfully")
        except Exception as e:
            print(f"First-time initialization failed: {e}")
            print("Continuing with app startup (manual initialization may be needed)")
        finally:
            print(format_memory_snapshot("after first-time initialization"))

    # Spawn post-deploy in the background so it doesn't delay gunicorn startup.
    # That process runs migrations and refreshes tokenless global ADP snapshots
    # (Yahoo/ESPN/MFL) onto THIS web container's disk (cron writes a different
    # disk). The subprocess outlives this process (execvp
    # replaces us with gunicorn) and writes to stdout/stderr for Render logs.
    import subprocess
    post_deploy_script = resolve_post_deploy_script()
    if os.path.exists(post_deploy_script):
        print(
            "Spawning background post-deploy "
            "(migrations + global ADP refresh)..."
        )
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            _REPO_ROOT if not existing_pp
            else _REPO_ROOT + os.pathsep + existing_pp
        )
        subprocess.Popen(
            [sys.executable, post_deploy_script],
            stdout=sys.stdout,
            stderr=sys.stderr,
            cwd=_REPO_ROOT,
            env=env,
        )
    else:
        print(
            f"WARNING: post-deploy script not found at {post_deploy_script}; "
            "skipping deploy-time ADP refresh"
        )

    port, workers, threads = resolve_gunicorn_config()

    print(f"\nStarting gunicorn on port {port} ({workers} workers x {threads} threads)")
    print(format_memory_snapshot("before gunicorn exec"))

    cmd = [
        sys.executable, "-m", "gunicorn",
        "app:app",
        # Lifecycle hooks (post_fork cache warmup). CLI flags still override
        # anything in the config file. Path is absolute: the exec'd gunicorn
        # inherits this process's cwd, but absolute is robust either way.
        "--config", os.path.join(_REPO_ROOT, "gunicorn_conf.py"),
        "--bind", f"0.0.0.0:{port}",
        "--workers", str(workers),
        "--threads", str(threads),
        "--worker-class", "gthread",
        "--timeout", "120",
        "--keep-alive", "5",
        # Recycle workers periodically: caps how long per-request memory
        # accumulation (allocator retention) can grow before the worker
        # is replaced. 10000 + jitter 2000 was tried on the 8GB Hetzner
        # box (2026-12-20) to cut recycle-churn TTFB variance, but the
        # Dec 22 incident proved the ratchet wins: workers crossed the
        # 1.6 GB guardrail within 15-40 min of active use (~1.1 GB of a
        # busy worker's RSS was stranded freed memory in glibc arenas,
        # no cache store accounted for it) and were SIGKILLed. League
        # ctxs now hydrate from the Redis shared slice in seconds, so
        # the recycle re-pay is small. 1500 + jitter 500 (Dec 23, paired
        # with MALLOC_ARENA_MAX=2 in the web env) slowed the ratchet but
        # did not bind in time: the Dec 29 watch showed workers still
        # climbing +55-60 MiB/h with no plateau, and one worker was
        # SIGKILLed at 1,028 MiB after ~11h at only ~680 requests --
        # recycling at 1500 would have taken ~24h at that traffic mix.
        # 750 + jitter 250 caps a worker's lifetime RSS around
        # ~850-900 MiB at the current mix, and the Redis-hydrated ctx
        # rebuild keeps each recycle cheap. Watch worker RSS in the
        # periodic [memory] snapshots after deploy.
        "--max-requests", "750",
        "--max-requests-jitter", "250",
        "--preload",
        "--access-logfile", "-",
        "--error-logfile", "-",
    ]
    os.execvp(sys.executable, cmd)


if __name__ == "__main__":
    main()
