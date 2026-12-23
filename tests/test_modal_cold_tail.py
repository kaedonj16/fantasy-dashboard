"""Player modal cold-tail batch (Dec 22, 2026 slow-surface audit #8).

Warm modal opens already meet the 2-3s bar; this pins the COLD tail:

1. Precompute bundles cover 8- and 14-team leagues (both scoring
   types): those sizes used to miss every bundle, so a long-tail
   player's deferred payload paid the full inline build (20-30s cold
   builds recorded in production comments in static/player_modal.js).
   And the rankings SSR render kicks a precompute pass prioritised by
   its own top-150, the players a rankings viewer is likeliest to
   click.
2. The modal sub-cache warm (weekly points / rank rows under the
   default scoring signature) is kicked from gunicorn post_fork via
   dashboard_services.startup_warmup, not lazily from the first
   player-details request of a recycled worker.
3. /api/player-indicators: a worker with no in-process last-good
   adopts the shared (cross-worker) last-good for the format and
   serves it stale with ONE background recompute, instead of paying
   the synchronous compute on the request.
4. Players page hydration: the four parallel aux fetches (sparklines,
   indicators, role labels, categories) schedule ONE coalesced
   deferred render instead of each firing a full prRender on landing.
"""
import subprocess
import time
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as appmod
from dashboard_services import player_precompute as pc

ROOT = Path(__file__).resolve().parents[1]
RANKINGS_JS = (ROOT / "static/rankings.js").read_text()
MODAL_JS = (ROOT / "static/player_modal.js").read_text()

BUNDLE = {"player_id": "4046", "deferred": True, "value_history": [1, 2]}
FMT = ("1qb", 10, 2026)


class _FakeStore:
    """In-memory stand-in for player_details_store (same envelope shape)."""

    def __init__(self):
        self.data = {}

    def get_json(self, namespace, key_parts, ttl_seconds):
        hit = self.data.get((namespace, repr(tuple(key_parts))))
        if hit is None:
            return None
        ts, payload = hit
        if time.time() - ts >= float(ttl_seconds):
            return None
        return {"ts": ts, "payload": payload}

    def set_json(self, namespace, key_parts, payload, ts, ttl_seconds):
        self.data[(namespace, repr(tuple(key_parts)))] = (ts, payload)
        return True


@pytest.fixture(autouse=True)
def _clean_local():
    pc._LOCAL.clear()
    yield
    pc._LOCAL.clear()


# ── 1. Precompute combos: 8/14 bundle hits ───────────────────────────

@pytest.mark.parametrize("league_type,league_size", [
    ("1qb", 8), ("sf", 8), ("1qb", 14), ("sf", 14),
])
def test_bundle_hit_for_8_and_14_team_combos(league_type, league_size):
    assert (league_type, league_size) in pc.DEFAULT_COMBOS
    store = _FakeStore()
    assert pc.put_bundle("4046", 2026, league_type, league_size, 111.0,
                         BUNDLE, ts=1000.0, store=store)
    bundle, status = pc.get_bundle(
        "4046", 2026, league_type, league_size, 111.0,
        now=1000.0 + pc.FRESH_TTL_SECONDS - 1, store=store)
    assert status == "fresh"
    assert bundle == BUNDLE


def test_ssr_rankings_render_kicks_precompute_for_top_players(monkeypatch):
    players = [
        {"id": str(1000 + i), "name": f"Player {i}", "position": "WR",
         "team": "KC", "value": 5000 - i, "sf_value": 5000 - i}
        for i in range(5)
    ]
    monkeypatch.setattr(appmod, "_build_league_players_payload",
                        lambda *a, **k: {"players": players})
    kicks = []
    monkeypatch.setattr(appmod, "_kick_player_precompute",
                        lambda priority_ids=(), season=None:
                        kicks.append(priority_ids))
    rows, _jsonld = appmod._rankings_ssr_content(limit=3)
    assert rows  # the render itself is unchanged
    assert kicks == [("1000", "1001", "1002")]


# ── 2. post_fork modal warm ──────────────────────────────────────────

def test_startup_warmup_kicks_modal_warm(monkeypatch):
    import dashboard_services.startup_warmup as sw

    kicked = []
    monkeypatch.setattr(appmod, "_kick_player_modal_warm",
                        lambda: kicked.append(True))
    sw._kick_player_modal_warm()
    assert kicked == [True]
    # And the step is wired into the post_fork pass itself.
    src = Path(sw.__file__).read_text()
    assert '("player_modal", _kick_player_modal_warm)' in src


# ── 3. Indicators: shared last-good adoption ─────────────────────────

@pytest.fixture()
def _reset_indicators():
    appmod._PLAYER_INDICATORS_CACHE.clear()
    appmod._PLAYER_INDICATORS_LAST_GOOD.clear()
    appmod._INDICATORS_REBUILD_STATE.clear()
    yield
    appmod._PLAYER_INDICATORS_CACHE.clear()
    appmod._PLAYER_INDICATORS_LAST_GOOD.clear()
    appmod._INDICATORS_REBUILD_STATE.clear()


def _pin_table(monkeypatch, ts):
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", ts)


def test_indicators_shared_last_good_served_stale_no_sync_compute(
        monkeypatch, _reset_indicators):
    _pin_table(monkeypatch, 222.0)
    payload = {"rookies": ["shared"], "breakouts": [], "elites": [],
               "prospects": []}
    store = _FakeStore()
    # A sibling worker stored its last-good under the OLD table ts.
    import dashboard_services.player_details_store as pds
    monkeypatch.setattr(pds, "get_json", store.get_json)
    monkeypatch.setattr(pds, "set_json", store.set_json)
    store.set_json(appmod._INDICATORS_SHARED_NS, FMT,
                   {"table_ts": 111.0, "payload": payload},
                   time.time(), appmod._INDICATORS_SHARED_TTL)

    def _boom(*a, **k):
        raise AssertionError("synchronous compute on the request path")

    monkeypatch.setattr(appmod, "_compute_player_indicators", _boom)
    kicks = []
    monkeypatch.setattr(appmod, "_indicators_kick_background_recompute",
                        lambda fmt_key: kicks.append(fmt_key) or True)
    got = appmod._get_player_indicators_cached(*FMT)
    assert got == payload
    assert kicks == [FMT]
    # Adopted into the in-process last-good for the next request.
    assert appmod._PLAYER_INDICATORS_LAST_GOOD[FMT][2] == payload


def test_indicators_store_publishes_to_shared_store(
        monkeypatch, _reset_indicators):
    import dashboard_services.player_details_store as pds

    store = _FakeStore()
    monkeypatch.setattr(pds, "get_json", store.get_json)
    monkeypatch.setattr(pds, "set_json", store.set_json)
    payload = {"rookies": [], "breakouts": [], "elites": [],
               "prospects": []}
    appmod._indicators_store(FMT, 333.0, payload)
    shared = appmod._indicators_shared_last_good(FMT)
    assert shared is not None
    assert shared[0] == 333.0 and shared[2] == payload


def test_indicators_shared_down_store_falls_back_to_sync_compute(
        monkeypatch, _reset_indicators):
    _pin_table(monkeypatch, 222.0)
    import dashboard_services.player_details_store as pds

    def _down(*a, **k):
        raise RuntimeError("redis down")

    monkeypatch.setattr(pds, "get_json", _down)
    monkeypatch.setattr(pds, "set_json", _down)
    payload = {"rookies": ["cold"], "breakouts": [], "elites": [],
               "prospects": []}
    monkeypatch.setattr(appmod, "_compute_player_indicators",
                        lambda *a: payload)
    assert appmod._get_player_indicators_cached(*FMT) == payload


# ── 4. Players page: coalesced hydration render ──────────────────────

def test_rankings_aux_completions_use_coalesced_render():
    # The four aux completions no longer call prRender() directly.
    assert "prQueueHydrationRender();" in RANKINGS_JS
    spark = RANKINGS_JS[RANKINGS_JS.index("_prSparkPromise.then"):]
    spark = spark[:spark.index("_prIndPromise.then")]
    assert "prRender()" not in spark
    assert "_prSparkAnimatePending = true" in spark
    labels = RANKINGS_JS[RANKINGS_JS.index("function prFetchRoleLabels"):]
    labels = labels[:labels.index("// ── By Category view")]
    assert "prRender()" not in labels
    cats = RANKINGS_JS[RANKINGS_JS.index("function prFetchCategories"):]
    cats = cats[:cats.index("function prFormatSnapshotDate")]
    assert "prRender()" not in cats


def test_rankings_coalesced_render_node():
    """Extract the coalescing helper and drive it in node: three
    schedules in one frame produce exactly one render; the sparkline
    animation flag is applied to that render only."""
    start = RANKINGS_JS.index("var _prHydrationRenderQueued")
    end = RANKINGS_JS.index("// Load data", start)
    helper = RANKINGS_JS[start:end]
    program = f"""
global.prLoaded = true;
global._prSparkAnimate = false;
let renders = 0, animateSeen = [];
global.prRender = function() {{ renders++; animateSeen.push(global._prSparkAnimate); }};
let frames = [];
global.requestAnimationFrame = function(fn) {{ frames.push(fn); }};
{helper}
prQueueHydrationRender();
_prSparkAnimatePending = true;
prQueueHydrationRender();
prQueueHydrationRender();
if (frames.length !== 1) throw Error('expected one queued frame, got ' + frames.length);
frames.shift()();
if (renders !== 1) throw Error('expected one render, got ' + renders);
if (animateSeen[0] !== true) throw Error('spark animation flag lost');
if (global._prSparkAnimate !== false) throw Error('spark flag not reset');
prQueueHydrationRender();
if (frames.length !== 1) throw Error('second schedule did not queue');
frames.shift()();
if (renders !== 2) throw Error('expected second render, got ' + renders);
if (animateSeen[1] !== false) throw Error('spark flag leaked into second render');
console.log('ok');
"""
    result = subprocess.run(["node", "-e", program], text=True,
                            capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
