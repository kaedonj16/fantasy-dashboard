"""Expire must start the rebuild, not just mark it (2026-12-08).

The first load after the 15-minute auto-refresh window failed / never
finished because POST /api/refresh-league only set ``force_refresh``:
the rebuild did not start until a document fetch won the build locks,
and the client's stale-retry budget ran out first. The endpoint now
kicks the existing deduplicated ``_warm_league_ctx_async`` warm
(revalidate=True) and reports ``building``; the companion
GET /api/league-freshness probe is a cache-only timestamp read that
never builds.
"""
from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import app as appmod  # noqa: E402


@pytest.fixture()
def seeded_league(monkeypatch):
    league_id = "Lwarm1"
    key = appmod._cache_key("sleeper", 2026, league_id)
    appmod.DASHBOARD_CACHE[key] = {
        "ctx": {"platform": "sleeper", "league_id": league_id, "season": 2026},
        "ts": time.time() - 1000,
        "page_html": {"dashboard": (0.0, "<old/>")},
    }
    yield league_id, key
    appmod.DASHBOARD_CACHE.pop(key, None)


def _client_as_viewer(league_id):
    client = appmod.app.test_client()
    with client.session_transaction() as sess:
        sess["last_league_id"] = league_id
    return client


def test_refresh_league_kicks_one_warm_and_reports_building(seeded_league, monkeypatch):
    league_id, key = seeded_league
    kicks = []

    def _fake_warm(p, l, s, revalidate=False):
        kicks.append((p, l, s, revalidate))
        return True  # a build is in flight

    monkeypatch.setattr(appmod, "_warm_league_ctx_async", _fake_warm)
    client = _client_as_viewer(league_id)
    res = client.post(
        "/api/refresh-league",
        json={"platform": "sleeper", "season": 2026, "league_id": league_id},
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["building"] is True
    # Exactly one warm kick, forced to really rebuild.
    assert kicks == [("sleeper", league_id, 2026, True)]
    # The expire semantics are unchanged: old ts preserved (stale
    # fallback), force_refresh marked.
    entry = appmod.DASHBOARD_CACHE[key]
    assert entry["force_refresh"] is True
    assert entry["ts"] < time.time() - 900


def test_refresh_league_reports_not_building_when_warm_kick_dropped(
    seeded_league, monkeypatch
):
    """Honest building (Batch B): a dropped kick (aggregate heavy slots
    full) must report building=False, so the client skips the freshness
    probe instead of polling a dead timestamp for its whole budget."""
    league_id, _key = seeded_league
    monkeypatch.setattr(
        appmod, "_warm_league_ctx_async",
        lambda p, l, s, revalidate=False: False,
    )
    client = _client_as_viewer(league_id)
    res = client.post(
        "/api/refresh-league",
        json={"platform": "sleeper", "season": 2026, "league_id": league_id},
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["building"] is False


def test_league_freshness_probe_is_cache_only(seeded_league, monkeypatch):
    league_id, key = seeded_league
    appmod.DASHBOARD_CACHE[key]["force_refresh"] = True

    def _no_build(*a, **k):
        raise AssertionError("freshness probe must never build a context")

    monkeypatch.setattr(appmod, "build_league_context", _no_build)
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", _no_build)
    client = _client_as_viewer(league_id)
    res = client.get(
        "/api/league-freshness",
        query_string={"platform": "sleeper", "season": 2026, "league_id": league_id},
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    # The preserved (stale) build ts is reported verbatim, in ms...
    assert body["cache_ts"] == int(appmod.DASHBOARD_CACHE[key]["ts"] * 1000)
    # ...and the pending force_refresh reads as "still building".
    assert body["building"] is True


def test_league_freshness_requires_authorization(seeded_league):
    league_id, _key = seeded_league
    client = appmod.app.test_client()  # no session: not viewing, not a member
    res = client.get(
        "/api/league-freshness",
        query_string={"platform": "sleeper", "season": 2026, "league_id": league_id},
    )
    assert res.status_code in (400, 403)


def test_warm_dedupes_while_a_build_is_in_flight(monkeypatch):
    """The warm itself is single-flight per league: a second kick while
    the first build is still running starts no second build."""
    builds = []
    release = threading.Event()

    def _fake_get_ctx(platform, league_id, season, force_revalidate=False):
        builds.append((platform, league_id, season, force_revalidate))
        release.wait(timeout=10)
        return {}

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", _fake_get_ctx)
    key = appmod._cache_key("sleeper", 2026, "Ldedup")
    try:
        appmod._warm_league_ctx_async("sleeper", "Ldedup", 2026, revalidate=True)
        appmod._warm_league_ctx_async("sleeper", "Ldedup", 2026, revalidate=True)
        assert key in appmod._LEAGUE_WARM_INFLIGHT
    finally:
        release.set()
    deadline = time.time() + 10
    while key in appmod._LEAGUE_WARM_INFLIGHT and time.time() < deadline:
        time.sleep(0.05)
    assert builds == [("sleeper", "Ldedup", 2026, True)]
