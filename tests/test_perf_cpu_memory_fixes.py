"""Regression tests for the 2026-09-26 CPU/memory perf fixes.

Covers: durable cron backfill markers (P1), gunicorn recycle threshold (P2),
ETag caching on /api/league-players (P3), bounded caches + _PLAYERS_GLOBAL
refresh (P4), missing DB indexes (P5), and scorezone shared-collect + 304 polls
(P8). Source-structure style: importing app.py is intentionally avoided.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
RZJS = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
CRON = (ROOT / "cron_daily.py").read_text(encoding="utf-8")


# ── P1: durable cron backfill markers ─────────────────────────────────────────

def test_pipeline_markers_use_postgres_not_dotfiles():
    src = (ROOT / "data_building" / "pipeline_markers.py").read_text(encoding="utf-8")
    assert "app_state" in src
    assert "backfill_done" in src and "mark_backfill_done" in src
    # No dotfile marker paths (the docstring mentions the old pattern only
    # to explain what it replaces).
    assert 'Path(' not in src and 'os.path.join("cache"' not in src


def test_pipeline_markers_upsert_and_check(monkeypatch):
    mod = types.ModuleType("dashboard_services.db")
    calls = []

    class FakeConn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None):
            calls.append((sql, params))
            return self
        def fetchone(self):
            return None
        def commit(self): pass

    def get_conn():
        class CM:
            def __enter__(self): return FakeConn()
            def __exit__(self, *a): return False
        return CM()

    mod.get_conn = get_conn
    pkg = types.ModuleType("dashboard_services"); pkg.__path__ = []
    # monkeypatch restores the ORIGINAL module objects after the test. A
    # manual sys.modules set/pop leaves a fresh namespace-package object
    # behind, which broke later tests' monkeypatch.setattr on
    # dashboard_services.<submodule> (same failure mode as the 2026-09-25
    # utils-stub incident).
    monkeypatch.setitem(sys.modules, "dashboard_services", pkg)
    monkeypatch.setitem(sys.modules, "dashboard_services.db", mod)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "pipeline_markers", ROOT / "data_building" / "pipeline_markers.py")
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    assert pm.backfill_done("backfill:x") is False
    pm.mark_backfill_done("backfill:x")
    upserts = [c for c in calls if "ON CONFLICT" in c[0]]
    assert len(upserts) == 1 and upserts[0][1] == ("backfill:x", "done")


def test_cron_uses_db_markers_for_both_backfills():
    assert "backfill:weekly_metrics_perweek_team_v4" in CRON
    assert "backfill:redzone_snapshots_v1" in CRON
    assert 'cache/.redzone_snapshots_v1.done' not in CRON
    assert ".weekly_metrics_perweek_team_v4.done" not in CRON
    # ScoreZone repair still only marks done on a successful, available run.
    assert 'if result["updated"] and not result["unavailable"]:' in CRON


# ── P2: gunicorn recycle threshold ────────────────────────────────────────────

def test_gunicorn_max_requests_recycles_before_ratchet_bites():
    # Recycling caps per-request memory accumulation. 10000 + jitter
    # 2000 (the 2026-12-20 Hetzner setting) lost to the allocator
    # ratchet in the Dec 22 incident: workers crossed the 1.6 GB
    # guardrail in 15-40 min of active use and were SIGKILLed, with
    # ~1.1 GB of RSS in no cache store (glibc arena retention).
    # 1500 + jitter 500 (Dec 23) slowed the ratchet but never bound in
    # time: Dec 29 evidence showed +55-60 MiB/h with no plateau and a
    # SIGKILL at 1,028 MiB after ~680 requests. 750 + jitter 250 makes
    # recycling bind first. Pin it so the value never drifts silently.
    src = (ROOT / "data_building" / "updates" / "startup.py").read_text(encoding="utf-8")
    assert '"--max-requests", "750"' in src
    assert '"--max-requests-jitter", "250"' in src
    assert '"--max-requests", "10000"' not in src
    assert '"--max-requests", "1500"' not in src


# ── P3: /api/league-players ETag caching ──────────────────────────────────────

def test_league_players_version_key_covers_all_inputs():
    assert "def _lp_response_version_key" in APP
    assert "def _lp_etag_for" in APP
    assert "def _lp_not_modified_response" in APP
    assert "def _lp_cacheable_response" in APP
    # Overlay key (model_ts + adp_sig) + superflex + view + historical mtimes.
    assert "profile_aggregates_version" in APP
    assert 'Cache-Control"] = "public, max-age=1800"' in APP
    assert "status=304" in APP


def test_league_players_nondefault_paths_stay_no_store():
    # Historical-season and explicit-ADP overlays bypass the version key.
    assert "_finish(payload, board_cacheable=False)" in APP


def test_league_players_caches_are_bounded():
    assert "_lp_board_json_cache_put(cache_key, body)" in APP
    assert "_LP_BOARD_JSON_CACHE_MAX = 96" in APP
    assert "_prune_ttl_cache(_LP_ETAG_CACHE, 128)" in APP


# ── P4: bounded caches + _PLAYERS_GLOBAL refresh ───────────────────────────────

def test_players_global_has_ttl_refresh():
    assert "_PLAYERS_GLOBAL_TTL" in APP
    assert "_PLAYERS_GLOBAL_TS" in APP
    # Refresh path replaces the global instead of pinning the first fetch.
    assert "fresh = get_nfl_players()" in APP


def test_unbounded_caches_pruned_on_write():
    assert "_prune_ttl_cache(_WEEKLY_PTS_CACHE, 32)" in APP
    assert "_prune_ttl_cache(_TEAM_PAYLOAD_CACHE, 64)" in APP
    assert "_prune_ttl_cache(_NFL_TEAM_DETAILS_CACHE, 64)" in APP
    subs = (ROOT / "dashboard_services" / "subscriptions.py").read_text(encoding="utf-8")
    assert "_MEMBER_CACHE" in subs and "2048" in subs


# ── P5: missing DB indexes ────────────────────────────────────────────────────

def test_perf_indexes_exist():
    mig = (ROOT / "migrations" / "_archive" / "040_perf_indexes.sql").read_text(encoding="utf-8")
    assert "idx_pwm_season_player_week" in mig
    assert "player_weekly_metrics (season, player_id, week)" in mig
    wd = (ROOT / "dashboard_services" / "waiver_discoveries.py").read_text(encoding="utf-8")
    assert "idx_wbgd_season_week_cat" in wd
    pbp = (ROOT / "routes" / "push_bp.py").read_text(encoding="utf-8")
    assert "push_subscriptions_league_owner_idx" in pbp


# ── P8: scorezone shared collect + conditional polls ────────────────────────────

def test_scorezone_shared_collect_cache():
    assert "def _rz_cached_collect" in APP
    # TTL must exceed the ~60s collect build time or the cache can never hit.
    assert "_RZ_COLLECT_TTL = 60.0" in APP
    # Single-flight: concurrent polls share one in-flight build.
    assert "_RZ_COLLECT_INFLIGHT" in APP
    assert "_prune_ttl_cache(_RZ_COLLECT_CACHE, _RZ_COLLECT_CACHE_MAX)" in APP
    # Per-viewer fields stamped onto a copy; cached payload never mutated.
    assert "d = dict(_rz_d)" in APP
    # Honest clock: data age is the collect's age.
    assert '"updated_at": _rz_collected_at' in APP


def test_scorezone_api_answers_304():
    assert 'request.headers.get("If-None-Match") == etag' in APP
    assert 'response.headers["ETag"] = etag' in APP


def test_scorezone_client_polls_conditionally():
    assert "_rzEtagByScope" in RZJS
    assert "If-None-Match" in RZJS
    assert "resp.status === 304" in RZJS
    assert "refresh-304" in RZJS


# ── OOM caps (2026-09-26): tightened after 31 memory-limit restarts in 7 days ──

def test_dashboard_cache_max_is_16():
    # Each gunicorn worker holds its own full copy of DASHBOARD_CACHE.
    # 24 entries of full league context was the dominant term in the 2GB
    # OOM estimate and the cap was tightened to 4 there; on the 8GB
    # Hetzner box it rose to 8 (2026-12-20) and then 16 (2026-12-22):
    # at 8 an 11-league portfolio still evicted itself on every worker
    # and the evicted cards paid 7-28s rebuilds. 16 keeps a typical
    # multi-league portfolio warm per worker.
    # Split (cleanup Batch 1): the ctx cap is LEAGUE_CTX_CACHE_MAX,
    # with DASHBOARD_CACHE_MAX kept as the deprecated fallback alias.
    assert '"LEAGUE_CTX_CACHE_MAX"' in APP
    assert '_positive_env_int("DASHBOARD_CACHE_MAX", 16)' in APP


def test_game_logs_cache_max_is_1000():
    # Per-worker copy too; 1500 multi-season game-log entries was the
    # second biggest term on the 2GB plan. 1000 on the 8GB box
    # (2026-12-20) doubles the modal working set the cache can hold.
    assert "_GAME_LOGS_CACHE_MAX = 1000" in APP
