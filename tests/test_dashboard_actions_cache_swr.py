"""Dashboard actions SWR cache + refresh-stamp fixes (2026-12-23).

FIX 1 -- the Next Steps (actions) section cache. The #3948 memo was
per-process, 120s, and keyed on the ctx build stamp, so real visits
almost always paid the full compute synchronously (30.8s measured on
a prod dashboard load). The cache now follows the player-indicators
SWR shape (#3931): a shared cross-worker last-good (Redis via
player_details_store), stale-while-revalidate on stamp churn, a
single-flight synchronous compute only for a true first miss, and a
bust gate so a league Refresh is never answered with the
pre-refresh queue. The empty-queue Front Office fallback also no
longer runs build_front_office_data inline: it reads the per-league
fragment the portfolio actions scan leaves behind (#3926) and skips
the fallback when no fragment exists.

FIX 2 -- the refresh modal re-firing on ordinary navigation. Pages
now stamp data-cache-ts from the cross-worker freshness snapshot
(the /api/league-freshness source) instead of the serving worker's
local entry ts, and an auto-revalidate run that settles success
credits the server-confirmed ts onto the page root (behavioral node
pin in test_refresh_stamp_credit_node below).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

ROOT = Path(__file__).resolve().parents[1]
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

S1 = "2026-12-22T00:00:00"
S2 = "2026-12-22T01:00:00"


def _ctx(viewer=None, synced=S1, league_id="123"):
    return {
        "league_id": league_id, "current_season": 2026,
        "platform": "sleeper",
        "viewer": viewer if viewer is not None else {"viewer_roster_id": 2},
        "_cache_synced_at": synced,
    }


@pytest.fixture()
def actions_env(monkeypatch):
    """Counting compute + inert shared store + no bust, per test."""
    import app as appmod
    from dashboard_services import player_details_store as pds
    from dashboard_services.pages import dashboard_page as dp

    appmod._DASH_ACTIONS_CACHE.clear()
    appmod._DASH_ACTIONS_LAST_GOOD.clear()
    appmod._DASH_ACTIONS_REBUILD_STATE.clear()
    monkeypatch.setattr(pds, "get_json", lambda *a, **k: None)
    monkeypatch.setattr(pds, "set_json", lambda *a, **k: False)
    monkeypatch.setattr(appmod, "_league_bust_mtime", lambda *a: 0.0)
    calls = []

    def counting(ctx):
        calls.append(1)
        return f"ACTIONS-{len(calls)}"

    monkeypatch.setattr(dp, "dashboard_action_queue_html", counting)
    yield appmod, calls
    appmod._DASH_ACTIONS_CACHE.clear()
    appmod._DASH_ACTIONS_LAST_GOOD.clear()
    appmod._DASH_ACTIONS_REBUILD_STATE.clear()


# ── FIX 1: shared store, single-flight, SWR ─────────────────────────────

def test_actions_shared_store_hit_across_workers(monkeypatch):
    """A queue computed on one worker serves a sibling worker (fresh
    process state) from the shared store -- no second compute."""
    import app as appmod
    from dashboard_services import player_details_store as pds
    from dashboard_services.pages import dashboard_page as dp

    store = {}

    def fake_set(ns, key, payload, ts, ttl):
        store[(ns, repr(key))] = {"ts": ts, "payload": payload}
        return True

    def fake_get(ns, key, ttl):
        return store.get((ns, repr(key)))

    monkeypatch.setattr(pds, "set_json", fake_set)
    monkeypatch.setattr(pds, "get_json", fake_get)
    monkeypatch.setattr(appmod, "_league_bust_mtime", lambda *a: 0.0)
    kicks = []
    monkeypatch.setattr(appmod, "_actions_kick_background_recompute",
                        lambda bk, c: kicks.append(bk) or True)
    calls = []

    def counting(ctx):
        calls.append(1)
        return f"ACTIONS-{len(calls)}"

    monkeypatch.setattr(dp, "dashboard_action_queue_html", counting)
    ctx = _ctx()
    appmod._DASH_ACTIONS_CACHE.clear()
    appmod._DASH_ACTIONS_LAST_GOOD.clear()
    # Worker A: cold compute, published to the shared store.
    assert appmod._dashboard_actions_html_cached(ctx) == "ACTIONS-1"
    assert calls == [1]
    # Worker B: no in-process state at all; the shared entry serves.
    appmod._DASH_ACTIONS_CACHE.clear()
    appmod._DASH_ACTIONS_LAST_GOOD.clear()
    assert appmod._dashboard_actions_html_cached(ctx) == "ACTIONS-1"
    assert calls == [1]  # still one compute across both workers
    assert len(kicks) == 1  # B adopted it as last-good and revalidates


def test_actions_single_flight_collapses_concurrent_fills(
        actions_env, monkeypatch):
    """Two concurrent cold fills for the same key run ONE compute;
    the second waits on the lock and serves the landed entry."""
    appmod, calls = actions_env
    from dashboard_services.pages import dashboard_page as dp

    entered = []
    entered_evt = threading.Event()
    release = threading.Event()

    def slow(ctx):
        entered.append(1)
        entered_evt.set()
        release.wait(timeout=10)
        return "ACTIONS-SLOW"

    monkeypatch.setattr(dp, "dashboard_action_queue_html", slow)
    ctx = _ctx()
    results = {}

    def call(name):
        results[name] = appmod._dashboard_actions_html_cached(ctx)

    t_a = threading.Thread(target=call, args=("a",))
    t_b = threading.Thread(target=call, args=("b",))
    t_a.start()
    assert entered_evt.wait(timeout=10)
    t_b.start()
    time.sleep(0.3)
    # B is parked on the compute lock, not running a second compute.
    assert entered == [1]
    release.set()
    t_a.join(timeout=10)
    t_b.join(timeout=10)
    assert results == {"a": "ACTIONS-SLOW", "b": "ACTIONS-SLOW"}
    assert entered == [1]


def test_actions_swr_serves_stale_and_schedules_one_recompute(
        actions_env, monkeypatch):
    appmod, calls = actions_env
    # Real kick machinery, but the recompute itself is recorded
    # instead of run, so the inflight dedupe is exercised for real.
    recomputes = []
    monkeypatch.setattr(appmod, "_actions_background_recompute",
                        lambda bk, c: recomputes.append(bk))
    assert appmod._dashboard_actions_html_cached(_ctx()) == "ACTIONS-1"
    # Stamp churned (routine rebuild, no Refresh): stale serves
    # immediately and exactly one recompute is scheduled.
    assert appmod._dashboard_actions_html_cached(
        _ctx(synced=S2)) == "ACTIONS-1"
    deadline = time.time() + 5
    while not recomputes and time.time() < deadline:
        time.sleep(0.02)
    assert len(recomputes) == 1
    assert calls == [1]  # the fill never paid a synchronous compute


def test_actions_bust_gate_blocks_stale_after_refresh(
        actions_env, monkeypatch):
    """A Refresh requested after the last-good's vintage forbids the
    stale serve: the fill computes synchronously against the new ctx
    instead of resurrecting the pre-refresh queue."""
    appmod, calls = actions_env
    kicks = []
    monkeypatch.setattr(appmod, "_actions_kick_background_recompute",
                        lambda bk, c: kicks.append(bk) or True)
    assert appmod._dashboard_actions_html_cached(_ctx()) == "ACTIONS-1"
    # Bust lands after S1's build time: a refresh is outstanding.
    from datetime import datetime
    s1_epoch = datetime.fromisoformat(S1).timestamp()
    monkeypatch.setattr(appmod, "_league_bust_mtime",
                        lambda *a: s1_epoch + 3600)
    assert appmod._dashboard_actions_html_cached(
        _ctx(synced=S2)) == "ACTIONS-2"
    assert calls == [1, 1]  # synchronous recompute, not a stale serve
    assert kicks == []  # and no background revalidate was kicked


# ── FIX 1: empty-queue Front Office fallback reads the fragment ────────

@pytest.fixture()
def queue_env(monkeypatch):
    import app as appmod

    for name in ("_next_steps_lineup_actions", "_next_steps_waiver_actions",
                 "_next_steps_trade_actions", "_next_steps_roster_actions",
                 "_next_steps_playoff_checklist_actions",
                 "_next_steps_bench_check_actions",
                 "_next_steps_attention_actions"):
        monkeypatch.setattr(appmod, name, lambda *a, **k: [])
    monkeypatch.setattr(appmod, "_next_steps_bench_check_note",
                        lambda *a, **k: "")
    from dashboard_services import gm_brief
    monkeypatch.setattr(gm_brief, "build_gm_brief", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_nfl_state",
                        lambda: {"season": 2026, "week": 15})
    fo_calls = []
    from dashboard_services.ai import front_office_report as fo
    monkeypatch.setattr(
        fo, "build_front_office_data",
        lambda *a, **k: fo_calls.append(1) or {})
    return appmod, fo_calls


def _queue_ctx():
    return {
        "platform": "sleeper", "season": 2026, "current_season": 2026,
        "league_id": "Lfrag", "current_week": 15,
        "viewer": {"viewer_roster_id": "1", "viewer_user_id": "u1"},
        "matchups_by_week": {}, "roster_map": {}, "rosters": [],
        "players_index": {}, "players_map": {},
    }


def test_empty_queue_without_fragment_skips_fo_build(queue_env):
    appmod, fo_calls = queue_env
    with appmod.app.test_request_context("/sleeper/2026/Lfrag/dashboard"):
        out = appmod._render_next_steps_queue(
            _queue_ctx(), "1", [], season=2026, current_week=15)
    # All-set renders (the discovery row names Front Office, but the
    # FO data build never ran to produce it).
    assert "You are all set" in out
    assert fo_calls == []


def test_empty_queue_with_fragment_uses_fragment_moves(queue_env):
    appmod, fo_calls = queue_env
    import routes.user_pages_bp as bp

    key = (("viewer:u1", 2026, 15), "sleeper", "Lfrag", 2026)
    bp._ACTIONS_FRAGMENTS[key] = (time.time(), {
        "actions": [{
            "kind": "waiver", "title": "Add J. Doe for R. Roe",
            "detail": "Top waiver add at your weakest spot.",
            "href": "/sleeper/2026/Lfrag/waivers", "priority": 39.0,
            "dismiss_key": "waiver:Lfrag:1",
        }],
        "board_meta": None,
    })
    try:
        with appmod.app.test_request_context("/sleeper/2026/Lfrag/dashboard"):
            out = appmod._render_next_steps_queue(
                _queue_ctx(), "1", [], season=2026, current_week=15)
    finally:
        bp._ACTIONS_FRAGMENTS.pop(key, None)
    assert "Add J. Doe for R. Roe" in out
    assert "You are all set" not in out
    assert fo_calls == []  # the fragment replaced the inline FO build


def test_fragment_moves_mapping_and_cap(monkeypatch):
    import app as appmod
    import routes.user_pages_bp as bp

    monkeypatch.setattr(appmod, "get_nfl_state",
                        lambda: {"season": 2026, "week": 15})
    key = (("viewer:u1", 2026, 15), "sleeper", "Lfrag", 2026)
    acts = [
        {"kind": "lineup", "title": f"Fix lineup issue {i}",
         "detail": "d", "priority": float(40 - i), "href": "/x"}
        for i in range(5)
    ]
    bp._ACTIONS_FRAGMENTS[key] = (time.time(),
                                  {"actions": acts, "board_meta": None})
    try:
        moves = appmod._next_steps_fragment_moves(_queue_ctx(), "1")
    finally:
        bp._ACTIONS_FRAGMENTS.pop(key, None)
    assert len(moves) == 3  # capped like the old fallback
    assert moves[0]["action"] == "Fix lineup issue 0"  # priority order
    assert moves[0]["tag"] == "Lineup"
    assert moves[0]["source"] == "front_office"
    assert moves[0]["cta_url"] == "/x"


def test_next_steps_queue_source_has_no_inline_fo_build():
    start = APP_SRC.index("def _render_next_steps_queue(")
    end = APP_SRC.index("\ndef ", start + 10)
    body = APP_SRC[start:end]
    # The full FO build is never imported or called here (a comment
    # may still name it as the thing this block replaced).
    assert "_ns_fo_data" not in body
    assert "front_office_report import" not in body
    assert "_next_steps_fragment_moves" in body


# ── FIX 2: page stamp + revalidate ts come from the shared snapshot ────

def test_page_stamp_prefers_cross_worker_generation(monkeypatch):
    import app as appmod
    from dashboard_services import league_singleflight as sf

    league_id = "Lstamp1"
    key = appmod._cache_key("sleeper", 2026, league_id)
    local_ts = time.time() - 5000
    appmod.DASHBOARD_CACHE[key] = {"ctx": {}, "ts": local_ts}
    try:
        # A sibling worker's build landed 500s after this worker's
        # entry: the page stamp must carry the newer cross-worker ts.
        monkeypatch.setattr(sf, "read_generation", lambda *a: {
            "generation": 7, "completed_at": local_ts + 500})
        assert appmod._league_page_stamp_ms(
            "sleeper", 2026, league_id) == int((local_ts + 500) * 1000)
        # No generation marker: fail-soft to the local entry ts.
        monkeypatch.setattr(sf, "read_generation", lambda *a: {})
        assert appmod._league_page_stamp_ms(
            "sleeper", 2026, league_id) == int(local_ts * 1000)
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)
    assert appmod._league_page_stamp_ms("sleeper", 2026, "") == 0
    assert appmod._league_page_stamp_ms("", 0, "") == 0


def test_revalidate_cache_ts_takes_cross_worker_max(monkeypatch):
    import app as appmod
    from dashboard_services import league_singleflight as sf

    league_id = "Lstamp2"
    key = appmod._cache_key("sleeper", 2026, league_id)
    local_ts = time.time() - 5000
    ctx = {"platform": "sleeper", "league_id": league_id,
           "current_week": 10, "rosters": []}
    appmod.DASHBOARD_CACHE[key] = {
        "ctx": ctx, "ts": local_ts, "section_ts": {}}
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda p, l, s, allow_build=True: ctx)
    monkeypatch.setattr(appmod, "_sections_due", lambda e, c, now=None: [])
    monkeypatch.setattr(sf, "read_generation", lambda *a: {
        "generation": 3, "completed_at": local_ts + 900})
    try:
        out = appmod._revalidate_league_sections("sleeper", league_id, 2026)
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)
    assert out["cache_ts"] == int((local_ts + 900) * 1000)

# ── FIX 2: settled auto pass credits the page stamp (node) ─────────────

def _freshness_iife() -> str:
    start = APP_JS.index("// ── Discord + data-freshness")
    end = APP_JS.index("window.addEventListener('beforeunload'", start)
    return APP_JS[start:end]


@pytest.mark.skipif(os.environ.get("SKIP_NODE") == "1",
                    reason="node skipped")
def test_refresh_stamp_credit_node():
    """Behavioral: a stale page whose auto pass settles with nothing
    due gets its data-cache-ts credited from the revalidate
    response's server-confirmed cache_ts, so the NEXT navigation
    stands down instead of re-firing the pass (and its modal)."""
    import shutil
    import subprocess
    import tempfile

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")
    src = _freshness_iife()
    harness = r"""
var window = globalThis;
var location = { href: 'http://x/sleeper/2026/abc/dashboard', pathname: '/sleeper/2026/abc/dashboard', reload: function(){} };
window.location = location;
var navigator = { serviceWorker: null };
var postCount = 0, getCount = 0;
var staleTs = String(Date.now() - 20 * 60000);
var serverTs = Date.now() - 10 * 60000;
var root = { dataset: { cacheTs: staleTs, season: String(new Date().getFullYear()) }, querySelectorAll: function(){ return []; } };
var sheetTime = { textContent: '', classList: { toggle: function(){} } };
var button = { disabled: false, _brWired: false, setAttribute: function(){}, removeAttribute: function(){}, addEventListener: function(){} };
var elements = { 'page-root': root, 'brSheetRefreshTime': sheetTime, 'brSheetRefresh': button };
var document = {
  visibilityState: 'visible',
  getElementById: function(id){ return elements[id] || null; },
  querySelector: function(){ return null; },
  addEventListener: function(){},
  createElement: function(){ return { style: {}, setAttribute: function(){}, innerHTML: '', querySelector: function(){ return null; } }; },
  body: { appendChild: function(el){ elements[el.id] = el; } }
};
window.matchMedia = function(){ return { matches: true }; };
var setInterval = function(){ return 0; };
function response(ok, body){ return { ok: ok, status: ok ? 200 : 500, text: function(){ return Promise.resolve(body || ''); }, json: function(){ try { return Promise.resolve(JSON.parse(body || 'null')); } catch(e){ return Promise.resolve(null); } } }; }
window.brFetchWithTimeout = function(url, opts){
  if (url === '/api/revalidate-league') { postCount++; return Promise.resolve(response(true, JSON.stringify({ ok: true, due: [], cache_ts: serverTs, sections: {}, has_ctx: true }))); }
  if (url.indexOf('/api/league-freshness') === 0) { return Promise.resolve(response(true, JSON.stringify({ ok: true, cache_ts: serverTs, building: false, live_context: false }))); }
  getCount++;
  return Promise.resolve(response(true, '<main id="page-root" data-cache-ts="' + serverTs + '"></main>'));
};
""" + src + r"""
(async function(){
  // First pass: the snapshot is past the gate, the server confirms
  // nothing is due and reports its cross-worker cache ts (10 min
  // old -- inside the gate). Nothing swaps, no document is fetched.
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1) process.exit(2);
  if (getCount !== 0) process.exit(3);
  // The settled pass credited the confirmed ts onto the page root.
  if (root.dataset.cacheTs !== String(serverTs)) process.exit(4);
  // Second navigation inside the window: the gate stands down (the
  // live probe answers not-live), so no second pass -- and no
  // second modal -- for the same staleness episode.
  await window.brMaybeAutoRevalidate();
  if (postCount !== 1) process.exit(5);
  process.exit(0);
})().catch(function(e){ console.error(e); process.exit(6); });
"""
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "refresh_stamp_credit.js")
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(harness)
        res = subprocess.run(["node", fp], capture_output=True, text=True,
                             timeout=15)
    assert res.returncode == 0, res.stderr or res.stdout


def test_auto_revalidate_source_credits_settled_ts():
    """Source pin: the settle paths stamp the revalidate response's
    cache_ts (stampFreshTs is forward-only, so this can never move a
    page stamp backwards or invent freshness)."""
    assert "var revalidateTs = revalidateRes ? parseInt(" in APP_JS
    assert "else if (revalidateTs) stampFreshTs(revalidateTs);" in APP_JS
    assert "if (sectionFreshTs) stampFreshTs(sectionFreshTs);" in APP_JS
    assert "if (revalidateTs) stampFreshTs(revalidateTs);" in APP_JS

