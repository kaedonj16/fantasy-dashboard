"""Coverage for the per-player modal precompute (player_precompute).

Module-level tests use a fake shared store (no Redis, no app import):
bundle hit serving, model-ts invalidation, the stale-serve bound,
store-down fail-soft, priority ordering, and resumable progress.
App-level tests cover the click path: a no-league deferred request is
served from a seeded bundle without running the build, and a finished
build stores its bundle.
"""
import time

import pytest

from dashboard_services import player_precompute as pc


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


class _DownStore:
    def get_json(self, *a, **k):
        raise RuntimeError("redis down")

    def set_json(self, *a, **k):
        raise RuntimeError("redis down")


@pytest.fixture(autouse=True)
def _clean_local():
    pc._LOCAL.clear()
    yield
    pc._LOCAL.clear()


BUNDLE = {"player_id": "4046", "deferred": True, "value_history": [1, 2]}


def test_bundle_hit_serving_fresh():
    store = _FakeStore()
    assert pc.put_bundle("4046", 2026, "1qb", 10, 111.0, BUNDLE,
                         ts=1000.0, store=store)
    bundle, status = pc.get_bundle("4046", 2026, "1qb", 10, 111.0,
                                   now=1000.0 + pc.FRESH_TTL_SECONDS - 1,
                                   store=store)
    assert status == "fresh"
    assert bundle == BUNDLE


def test_model_ts_invalidation():
    store = _FakeStore()
    pc.put_bundle("4046", 2026, "1qb", 10, 111.0, BUNDLE, ts=1000.0,
                  store=store)
    # A moved model timestamp has no fresh entry under the new key.
    bundle, status = pc.get_bundle("4046", 2026, "1qb", 10, 222.0,
                                   now=1001.0, allow_stale=False,
                                   store=store)
    assert bundle is None and status is None
    # With stale allowed, the same bundle bridges the recompute window.
    bundle, status = pc.get_bundle("4046", 2026, "1qb", 10, 222.0,
                                   now=1001.0, allow_stale=True,
                                   store=store)
    assert status == "stale" and bundle == BUNDLE


def test_stale_serve_bound():
    store = _FakeStore()
    pc.put_bundle("4046", 2026, "1qb", 10, 111.0, BUNDLE, ts=1000.0,
                  store=store)
    # Past fresh, inside the stale bound: stale.
    _, status = pc.get_bundle(
        "4046", 2026, "1qb", 10, 111.0,
        now=1000.0 + pc.FRESH_TTL_SECONDS + 60, store=store)
    assert status == "stale"
    # Past the stale bound: a miss, so the caller rebuilds on demand.
    bundle, status = pc.get_bundle(
        "4046", 2026, "1qb", 10, 111.0,
        now=1000.0 + pc.STALE_TTL_SECONDS + 60, store=store)
    assert bundle is None and status is None


def test_store_down_failsoft():
    store = _DownStore()
    # Put must not raise; the in-process fallback still serves the bundle
    # inside this process, exactly the degrade the click path relies on.
    pc.put_bundle("4046", 2026, "1qb", 10, 111.0, BUNDLE, store=store)
    bundle, status = pc.get_bundle("4046", 2026, "1qb", 10, 111.0,
                                   store=store)
    assert bundle == BUNDLE and status == "fresh"
    # A player with no bundle anywhere is a clean miss, never an error.
    bundle, status = pc.get_bundle("9999", 2026, "1qb", 10, 111.0,
                                   store=_DownStore())
    assert bundle is None and status is None


def test_priority_ordering():
    rows = [
        {"id": "a", "position": "WR", "value": 100, "sf_value": 90},
        {"id": "b", "position": "RB", "value": 500, "sf_value": 400},
        {"id": "c", "position": "QB", "value": 0, "sf_value": 700},
        {"id": "d", "position": "TE", "value": 0, "sf_value": 0},
        {"id": "e", "position": "PICK", "value": 999, "sf_value": 999},
        {"id": "r", "position": "WR", "value": 0, "sf_value": 0,
         "is_rookie": True},
    ]
    ordered = pc.priority_order(rows, priority_ids=("z", "a"))
    # Priority ids first (in given order, even unvalued), then the valued
    # pool by descending max value; zero-value non-rookies and picks out.
    assert ordered == ["z", "a", "c", "b", "r"]


def test_progress_resume_and_batch():
    store = _FakeStore()
    assert pc.get_progress(2026, 111.0, store=store)["done"] == []
    pc.mark_done(2026, 111.0, "a", store=store)
    pc.mark_done(2026, 111.0, "b", store=store)
    pc.mark_done(2026, 111.0, "a", store=store)  # idempotent
    prog = pc.get_progress(2026, 111.0, store=store)
    assert prog["done"] == ["a", "b"]
    # A "recycled worker" (fresh read from the shared store) resumes.
    assert pc.next_batch(["a", "b", "c", "d"], prog["done"], 1) == ["c"]
    assert pc.next_batch(["a", "b", "c", "d"], prog["done"], 10) == ["c", "d"]


# ── App-level click path ────────────────────────────────────────────────────

pytest.importorskip("pandas")
pytest.importorskip("flask")

import app as appmod  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_caches():
    appmod._PLAYER_DETAILS_CACHE.clear()
    pc._LOCAL.clear()
    yield
    appmod._PLAYER_DETAILS_CACHE.clear()
    pc._LOCAL.clear()


def test_deferred_click_served_from_bundle_without_build(monkeypatch):
    monkeypatch.setattr(appmod, "_player_details_cache_active", lambda: True)
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 4242.0)
    seeded = {
        "player_id": "4046", "deferred": True,
        "value_history": [{"value": 10}], "value_history_redraft": [],
        "value_trend": None, "prospect_data": None,
        "has_prospect_data": False, "on_breakout_board": False,
        "has_breakout_call": False, "breakout_call": None,
        "playoff_sos": None, "has_game_logs": True,
        "has_advanced_metrics": True, "is_rookie": False,
        "stats": {k: None for k in appmod._DEFERRED_STATS_KEYS},
    }
    pc.put_bundle("4046", 2026, "1qb", 10, 4242.0, seeded)

    def _boom(*a, **k):
        raise AssertionError("on-demand build ran despite a bundle hit")

    monkeypatch.setattr(appmod, "get_model_value_table_cached", _boom)
    client = appmod.app.test_client()
    resp = client.get(
        "/api/player-details/4046?slim=1&deferred=1&season=2026"
        "&league_type=1qb&league_size=10")
    assert resp.status_code == 200
    assert resp.get_json() == seeded


def test_finished_build_stores_bundle(monkeypatch):
    # _player_bundle_put extracts exactly the deferred subset.
    response = {
        "player_id": "4046", "name": "Test Player",
        "value_history": [{"value": 5}], "value_history_redraft": [],
        "value_trend": {"direction": "up"}, "prospect_data": None,
        "has_prospect_data": False, "on_breakout_board": True,
        "has_breakout_call": False, "breakout_call": None,
        "playoff_sos": None, "has_game_logs": True,
        "has_advanced_metrics": False, "is_rookie": False,
        "stats": {"ppg": 12.3, "team_only_field": "not-in-subset"},
        "fantasy_team": "League Only",
    }
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 777.0)
    appmod._player_bundle_put("4046", 2026, "1qb", 10, response)
    bundle, status = pc.get_bundle("4046", 2026, "1qb", 10, 777.0)
    assert status == "fresh"
    assert bundle == appmod._player_details_deferred_subset(response)
    assert "fantasy_team" not in bundle  # league overlay never bundled
