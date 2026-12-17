"""Server-side response cache for /api/player-quicklook.

Kaedon, 2026-12-17 (audit follow-up to the rankings SWR work): the
rankings hover card measured 4.4s on a first hover and 1.8s on a second
in production. The route had NO server-side cache -- only a browser
private max-age=300 header -- so every hover on every worker re-ran the
per-player compute (value-history slice + schedule walk + matchup rank
table) over its individually cached inputs.

Fix pinned here: successful responses are cached in-process for 10
minutes (_QUICKLOOK_CACHE), keyed on (player_id, model-value ts, full
sorted query string) and bounded to _QUICKLOOK_CACHE_MAX LRU entries:

(a) a second identical request is served from cache (compute runs once);
(b) a different player or different query params get their own entry --
    no format/size cross-contamination;
(c) a model-value refresh (model ts move) invalidates naturally;
(d) fallback responses (a zone compute raised -> empty/null body) are
    never cached, so a transient failure does not stick for the TTL;
(e) the entry cap evicts LRU entries instead of growing unboundedly.

Deliberately synchronous on a miss: no background threads, no
stale-while-revalidate (the #3756 CI lesson).
"""

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as appmod


@pytest.fixture(autouse=True)
def _reset_quicklook_state(monkeypatch):
    appmod._QUICKLOOK_CACHE.clear()
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 1000.0)
    # Keep the next-matchup zone inert and deterministic: no players in
    # the index -> no team -> next stays None, without touching disk.
    monkeypatch.setattr("utils.utils.load_relevant_index", lambda: {})
    monkeypatch.setattr("utils.utils.load_players_index", lambda: {})
    monkeypatch.setattr(
        appmod, "get_nfl_state",
        lambda: {"season": 2026, "week": 10, "season_type": "regular"})
    yield
    appmod._QUICKLOOK_CACHE.clear()


def _rows(v1qb, vsf):
    return [
        {"as_of_date": "2026-12-01", "value_1qb": v1qb, "value_sf": vsf},
        {"as_of_date": "2026-12-10", "value_1qb": v1qb + 10.0,
         "value_sf": vsf + 20.0},
    ]


def _counting_history(monkeypatch, rows_by_player):
    """Fake _cached_value_history recording every compute call."""
    calls = []

    def fake(player_id, days=31, league_type="1qb", league_size=10,
             scoring_type="dynasty"):
        calls.append((str(player_id), league_type, league_size, scoring_type))
        return rows_by_player[str(player_id)]

    monkeypatch.setattr(appmod, "_cached_value_history", fake)
    return calls


def test_second_identical_request_served_from_cache(monkeypatch):
    calls = _counting_history(monkeypatch, {"p1": _rows(100.0, 200.0)})
    client = appmod.app.test_client()

    r1 = client.get("/api/player-quicklook/p1")
    r2 = client.get("/api/player-quicklook/p1")

    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.get_json() == r2.get_json()
    assert r1.get_json()["history"], "expected a real trend body"
    assert len(calls) == 1, "second request must not recompute"
    # Browser behavior unchanged on both the miss and the hit.
    assert r1.headers["Cache-Control"] == "private, max-age=300"
    assert r2.headers["Cache-Control"] == "private, max-age=300"


def test_different_players_and_formats_get_separate_entries(monkeypatch):
    calls = _counting_history(monkeypatch, {
        "p1": _rows(100.0, 200.0),
        "p2": _rows(300.0, 400.0),
    })
    client = appmod.app.test_client()

    p1_1qb = client.get("/api/player-quicklook/p1").get_json()
    p1_sf = client.get("/api/player-quicklook/p1?league_type=sf").get_json()
    p1_12 = client.get("/api/player-quicklook/p1?league_size=12").get_json()
    p2_1qb = client.get("/api/player-quicklook/p2").get_json()

    # Each variant computed exactly once, with its own inputs.
    assert len(calls) == 4
    assert ("p1", "sf", 10, "dynasty") in calls
    assert ("p1", "1qb", 12, "dynasty") in calls
    # Bodies carry their own format's series -- no cross-contamination.
    assert p1_1qb["history"][-1]["v"] == 110.0
    assert p1_sf["history"][-1]["v"] == 220.0
    assert p2_1qb["history"][-1]["v"] == 310.0
    assert p1_12["history"] == p1_1qb["history"]

    # Repeats of each variant are all cache hits now.
    assert client.get("/api/player-quicklook/p1").get_json() == p1_1qb
    assert client.get(
        "/api/player-quicklook/p1?league_type=sf").get_json() == p1_sf
    assert client.get("/api/player-quicklook/p2").get_json() == p2_1qb
    assert len(calls) == 4


def test_model_ts_move_invalidates(monkeypatch):
    rows = {"p1": _rows(100.0, 200.0)}
    calls = _counting_history(monkeypatch, rows)
    client = appmod.app.test_client()

    first = client.get("/api/player-quicklook/p1").get_json()
    assert len(calls) == 1
    assert client.get("/api/player-quicklook/p1").get_json() == first
    assert len(calls) == 1

    # Values refresh: the model ts moves and the underlying data changes.
    rows["p1"] = _rows(500.0, 600.0)
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 2000.0)
    refreshed = client.get("/api/player-quicklook/p1").get_json()
    assert len(calls) == 2, "a model ts move must recompute"
    assert refreshed["history"][-1]["v"] == 510.0


def test_fallback_response_is_not_cached(monkeypatch):
    calls = []
    state = {"fail": True}

    def flaky(player_id, days=31, league_type="1qb", league_size=10,
              scoring_type="dynasty"):
        calls.append(str(player_id))
        if state["fail"]:
            raise RuntimeError("history store unavailable")
        return _rows(100.0, 200.0)

    monkeypatch.setattr(appmod, "_cached_value_history", flaky)
    client = appmod.app.test_client()

    degraded = client.get("/api/player-quicklook/p1")
    assert degraded.status_code == 200
    assert degraded.get_json()["history"] == []  # the empty fallback

    state["fail"] = False
    recovered = client.get("/api/player-quicklook/p1")
    assert len(calls) == 2, "the fallback must not stick in the cache"
    assert recovered.get_json()["history"], "expected the real trend body"

    # And the recovered (successful) response IS cached.
    assert client.get("/api/player-quicklook/p1").get_json() == \
        recovered.get_json()
    assert len(calls) == 2


def test_cache_cap_evicts_lru(monkeypatch):
    monkeypatch.setattr(appmod, "_QUICKLOOK_CACHE_MAX", 3)
    rows = {f"p{i}": _rows(100.0 * i, 200.0 * i) for i in range(1, 6)}
    calls = _counting_history(monkeypatch, rows)
    client = appmod.app.test_client()

    for i in (1, 2, 3, 4):
        client.get(f"/api/player-quicklook/p{i}")
    assert len(appmod._QUICKLOOK_CACHE) == 3, "cap must bound the cache"

    # p4 (most recent) is still cached; p1 (least recent) was evicted.
    client.get("/api/player-quicklook/p4")
    assert len([c for c in calls if c[0] == "p4"]) == 1
    client.get("/api/player-quicklook/p1")
    assert len([c for c in calls if c[0] == "p1"]) == 2, \
        "evicted entry must recompute on its next request"
    assert len(appmod._QUICKLOOK_CACHE) == 3
