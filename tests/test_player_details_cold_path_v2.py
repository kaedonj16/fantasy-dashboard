"""Second round of player-modal cold-path fixes (2026-12-15).

The Sept 30 contract (test_player_details_cold_path.py) protected the
ownership read, but the modal kept failing in production:

1. The core player-details request had a 12s client timeout and NO retry
   (the deferred request already had 30s + one retry). The loader now
   retries once and, for a foreground open, renders an expired cached
   copy instead of the error card when both attempts fail.
2. Core and deferred ran the full build in parallel per open. A deferred
   request now reuses the cached core payload and builds only its
   deferred-only extras; a deferred full build also populates the core
   cache key.
3. A payload-cache miss with a league made a foreground provider sync
   (Sleeper get_league / sync_league_globals) for scoring settings. The
   handler now reads scoring from the protected league ctx
   (allow_build=False) and degrades to default scoring when cold.
4. The week-stat backfill ran synchronously on the requesting thread and
   the 15-minute process-local rebuilds (weekly points, rank rows, model
   value table) were never pre-warmed. Request paths kick the backfill
   in the background, and _warm_player_modal_caches pre-builds all three
   under the default scoring signature.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
PID = "7564"
LID = "league-x"
CORE_URL = (
    f"/api/player-details/{PID}?league_id={LID}"
    "&platform=sleeper&season=2026&league_type=1qb&league_size=10&slim=1"
)
DEFERRED_URL = CORE_URL + "&deferred=1"


# ── JS loader: retry + stale render (node, following the warmup suite) ──────

def _loader_source():
    modal = (ROOT / "static/player_modal.js").read_text()
    start = modal.index("// Shared, bounded player-details request layer")
    end = modal.index("\n\nfunction openPlayerModal", start)
    return modal[start:end]


def _node(body):
    program = f"""
global.window=global;
global.location={{pathname:'/sleeper/2026/league-a/players',search:''}};
global.navigator={{onLine:true}};
global.brLeagueType=()=> 'sf'; global.brLeagueSize=()=>12;
const storage=new Map(); global.localStorage={{getItem:k=>storage.has(k)?storage.get(k):null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k),key:i=>Array.from(storage.keys())[i]||null,get length(){{return storage.size}}}};
{_loader_source()}
(async()=>{{{body}}})().catch(e=>{{console.error(e);process.exit(1)}});
"""
    return subprocess.run(["node", "-e", program], text=True, capture_output=True)


def test_core_request_retries_once_on_failure():
    result = _node("""
let n=0;
global.fetch=async()=>{n++;if(n===1)throw new Error('network down');
  return {ok:true,status:200,json:async()=>({name:'Player',player_id:'7'})};};
const data=await pmPlayerDetails.load('7',{});
if(n!==2||data.name!=='Player')throw Error('retry did not recover the load');
console.log(JSON.stringify(pmPlayerDetails.stats().counters));
""")
    assert result.returncode == 0, result.stderr
    counters = json.loads(result.stdout)
    assert counters["coreRetries"] == 1


def test_core_request_renders_stale_copy_after_retry_fails():
    result = _node("""
global.fetch=async()=>({ok:true,status:200,json:async()=>({name:'Cached Player',player_id:'7'})});
await pmPlayerDetails.load('7',{});
pmPlayerDetails.invalidate();
// Age the persistent copy past the client TTL so the fresh paths miss.
for(const k of Array.from(storage.keys())){
  const v=JSON.parse(storage.get(k)); v.ts=Date.now()-10*60*1000;
  storage.set(k,JSON.stringify(v));
}
let n=0; global.fetch=async()=>{n++;throw new Error('server stalled');};
const data=await pmPlayerDetails.load('7',{});
if(!data||data.name!=='Cached Player')throw Error('stale copy was not rendered');
if(n!==2)throw Error('expected exactly one retry before the stale render, got '+n);
console.log(JSON.stringify(pmPlayerDetails.stats().counters));
""")
    assert result.returncode == 0, result.stderr
    counters = json.loads(result.stdout)
    assert counters["staleRenders"] == 1


def test_core_request_still_fails_without_any_cached_copy():
    result = _node("""
let n=0; global.fetch=async()=>{n++;throw new Error('server stalled');};
let err=null; try{await pmPlayerDetails.load('7',{});}catch(e){err=e;}
if(!err)throw Error('load should reject when no cached copy exists');
if(n!==2)throw Error('expected one retry, got '+n);
console.log('ok');
""")
    assert result.returncode == 0, result.stderr


# ── Server: shared mocks ────────────────────────────────────────────────────

def _warm_ctx():
    return {
        "rosters": [{"roster_id": 1, "owner_id": "owner-1", "players": [PID]}],
        "users": [{"user_id": "owner-1", "metadata": {"team_name": "Team Alpha"}}],
        "scoring_settings": {"rec": 1.0},
    }


@pytest.fixture(autouse=True)
def _clean_caches():
    import app as appmod
    appmod._PLAYER_DETAILS_CACHE.clear()
    appmod._PD_BUILD_EVENTS.clear()
    yield
    appmod._PLAYER_DETAILS_CACHE.clear()
    appmod._PD_BUILD_EVENTS.clear()


def _mock_handler(monkeypatch, ctx):
    """Stub api_player_details' heavy deps; count full-season builds (the
    weekly-points call every full build makes exactly once)."""
    import app as appmod

    builds = {"n": 0}

    monkeypatch.setattr(
        "utils.data_cache.load_relevant_index",
        lambda: {PID: {"name": "Ja'Marr Chase", "pos": "WR", "team": "CIN"}},
    )
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    monkeypatch.setattr(appmod, "get_model_value_table_cached", list)
    monkeypatch.setattr(appmod, "get_player_value_history", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "_player_nfl_eligibility",
                        lambda *a, **k: (False, False))
    monkeypatch.setattr(appmod, "_oline_for_player", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_players_global", lambda: {})
    monkeypatch.setattr(appmod, "get_league", dict)
    monkeypatch.setattr(appmod, "_breakout_flags_cached",
                        lambda *a, **k: (False, None))
    monkeypatch.setattr(appmod, "_playoff_sos_for", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "_prospect_data_for_player", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "_hero_scoring_correction", lambda *a, **k: None)
    monkeypatch.setattr(
        "dashboard_services.adp_service.fetch_sleeper_adp", lambda season: {})

    def _weekly(*a, **k):
        builds["n"] += 1
        return {}

    monkeypatch.setattr(appmod, "_load_season_weekly_points", _weekly)
    monkeypatch.setattr(appmod, "_player_details_cache_active", lambda: True)
    appmod.app.config.update(TESTING=True)
    return appmod, builds


def test_deferred_reuses_core_build(monkeypatch):
    appmod, builds = _mock_handler(monkeypatch, _warm_ctx())
    client = appmod.app.test_client()

    core = client.get(CORE_URL)
    assert core.status_code == 200
    after_core = builds["n"]
    assert after_core >= 1

    deferred = client.get(DEFERRED_URL)
    assert deferred.status_code == 200
    body = deferred.get_json()
    assert body["deferred"] is True
    assert body["player_id"] == PID
    # The deferred answer came from the cached core payload + extras:
    # no second full build (weekly points is the full build's marker).
    assert builds["n"] == after_core


def test_deferred_build_populates_core_cache_key(monkeypatch):
    appmod, builds = _mock_handler(monkeypatch, _warm_ctx())
    client = appmod.app.test_client()

    deferred = client.get(DEFERRED_URL)
    assert deferred.status_code == 200
    assert deferred.get_json()["deferred"] is True
    after_deferred = builds["n"]
    assert after_deferred >= 1

    core = client.get(CORE_URL)
    assert core.status_code == 200
    assert core.get_json()["name"] == "Ja'Marr Chase"
    # The core open served the deferred build's payload: no second build.
    assert builds["n"] == after_deferred


def test_no_foreground_provider_sync_on_miss_when_ctx_cold(monkeypatch):
    appmod, builds = _mock_handler(monkeypatch, {})
    sync_calls = []
    import dashboard_services.api as svc_api
    import dashboard_services.platform_api as platform_api

    monkeypatch.setattr(
        svc_api, "get_league",
        lambda *a, **k: sync_calls.append("sleeper") or {})
    monkeypatch.setattr(
        platform_api, "sync_league_globals",
        lambda *a, **k: sync_calls.append("sync"))

    client = appmod.app.test_client()
    resp = client.get(CORE_URL)
    assert resp.status_code == 200
    data = resp.get_json()
    # Cold ctx degrades exactly like ownership does: default scoring,
    # ownership_unknown, and NO live provider call on the request path.
    assert data["ownership_unknown"] is True
    assert sync_calls == []


# ── Warm coverage + off-thread backfill ─────────────────────────────────────

def test_warmer_prebuilds_weekly_points_rank_rows_and_value_table(monkeypatch):
    import app as appmod

    calls: list = []
    monkeypatch.setattr(appmod, "get_players_global", lambda: calls.append("players"))
    monkeypatch.setattr(
        appmod, "_ensure_sleeper_week_files",
        lambda season: calls.append(("weeks", season)))
    monkeypatch.setattr(
        "dashboard_services.api.get_nfl_state",
        lambda: {"season": 2026, "week": 4})
    monkeypatch.setattr(
        "dashboard_services.adp_service.fetch_sleeper_adp",
        lambda season: calls.append(("adp", season)))
    monkeypatch.setattr(
        "utils.utils.load_week_projection",
        lambda season, week: calls.append(("proj", season, week)) or {})
    monkeypatch.setattr(
        "utils.utils.load_week_sched",
        lambda season, week: [{"home": "KC", "away": "BUF", "gameDate": "20261004"}])
    monkeypatch.setattr(
        "utils.game_conditions.build_week_conditions",
        lambda season, week, games: calls.append(("cond", season, week)) or {})
    monkeypatch.setattr(
        appmod, "get_model_value_table_cached",
        lambda: calls.append("values") or [])
    monkeypatch.setattr(
        appmod, "_load_season_weekly_points",
        lambda season, scoring: calls.append(("weekly", season, scoring)) or {})
    monkeypatch.setattr(
        appmod, "_season_rank_rows",
        lambda season, scoring: calls.append(("ranks", season, scoring)) or {})

    appmod._warm_player_modal_caches()

    assert "values" in calls
    weekly = [c for c in calls if isinstance(c, tuple) and c[0] == "weekly"]
    ranks = [c for c in calls if isinstance(c, tuple) and c[0] == "ranks"]
    assert len(weekly) == 1 and len(ranks) == 1
    # Both builds use the handler's default scoring signature (floats
    # included: the cache key is a JSON md5, so 4 and 4.0 differ).
    scoring = weekly[0][2]
    assert ranks[0][2] == scoring
    assert scoring["rec"] == 1.0 and scoring["pass_td"] == 4.0
    assert isinstance(scoring["pass_td"], float)


def test_week_file_backfill_not_on_request_thread(monkeypatch, tmp_path):
    import app as appmod

    ensure_threads: list = []
    monkeypatch.setattr(
        appmod, "_ensure_sleeper_week_files",
        lambda season: ensure_threads.append(threading.current_thread().name))
    monkeypatch.setattr(appmod, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(appmod, "load_players_index", lambda: {})
    appmod._WEEKLY_PTS_CACHE.clear()
    appmod._SLEEPER_WEEK_KICK_INFLIGHT.clear()

    out = appmod._load_season_weekly_points(2026, {"rec": 1.0})
    assert out == {}  # served from the files present (none), no stall

    deadline = time.time() + 3
    while time.time() < deadline and not ensure_threads:
        time.sleep(0.02)
    assert ensure_threads, "background backfill was never kicked"
    assert all(name != "MainThread" for name in ensure_threads)
