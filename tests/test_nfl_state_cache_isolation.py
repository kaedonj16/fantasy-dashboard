"""The get_nfl_state TTL cache must not leak NFL state across tests.

``dashboard_services.api.get_nfl_state`` is wrapped in a process-wide
``@ttl_cache(ttl=900)``. Any test that stubs ``api.fetch_json`` with a
regular-season state and lets real code call ``get_nfl_state()`` (every
page render does, via build_nav) leaves that state cached for the rest
of the process. A later ``offline_client`` test stubs fetch_json with
the offseason state, but the cached regular-season entry is served
instead, so offseason-gated pages redirect (302) instead of serving
(200) — the intermittent impact-tracker failures seen in CI.

The shared ``offline_client`` fixture clears the cache on setup and
teardown; this module pins that isolation deterministically instead of
depending on suite ordering luck.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


@pytest.fixture
def regular_state_cached(monkeypatch):
    """Populate the real get_nfl_state TTL cache with a regular-season
    state, exactly the way an earlier page-render test leaves it, then
    clean up so this module is not itself a polluter."""
    import dashboard_services.api as api

    def _regular_fetch_json(path, timeout=25, retries=3):
        if path == "/state/nfl":
            return {
                "season": "2026", "week": 3, "leg": 3,
                "season_type": "regular", "display_week": 3,
                "season_start_date": "2026-09-10",
            }
        return {}

    monkeypatch.setattr(api, "fetch_json", _regular_fetch_json)
    state = api.get_nfl_state()
    assert (state.get("season_type") or "").lower() not in ("off", "pre")
    yield state
    api.get_nfl_state.clear_cache()


def test_offline_client_ignores_cached_regular_state(
        regular_state_cached, offline_client):
    """With a regular-season state already in the TTL cache, the
    offseason impact-tracker page must still serve: offline_client
    clears the cache before the client is used."""
    r = offline_client.get("/sleeper/2026/123456789/impact-tracker")
    assert r.status_code == 200
    assert "Offseason Impact Tracker" in r.get_data(as_text=True)


def test_offline_client_render_caches_through_stub(offline_client):
    """Sanity: the page render really does populate the get_nfl_state
    cache through the fixture's stub (otherwise the teardown half of
    the isolation contract has nothing to clear)."""
    import dashboard_services.api as api

    r = offline_client.get("/sleeper/2026/123456789/impact-tracker")
    assert r.status_code == 200
    assert api.get_nfl_state._cache, "expected the render to cache a state"


def test_cache_empty_after_offline_client_teardown():
    """Runs right after the test above (module order): the offseason
    state it cached must not stay behind for whatever runs next."""
    import dashboard_services.api as api

    assert dict(api.get_nfl_state._cache) == {}
