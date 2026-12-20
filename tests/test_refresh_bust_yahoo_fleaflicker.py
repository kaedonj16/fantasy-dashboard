"""Refresh Data must bust the Yahoo and Fleaflicker provider caches.

POST /api/refresh-league force-expires the league context and clears the
Sleeper + ESPN provider caches per league, but Yahoo's per-process
``_api_cache`` (300s TTL) had no eviction wired in and Fleaflicker's
``_CACHE`` (standings 1800s, scoreboard 600s, rosters/trades 300s) had
no clearer at all -- so a manual refresh could silently serve
up-to-5-minute-old Yahoo payloads and up-to-30-minute-old Fleaflicker
standings while the context rebuilt around them. These tests pin the
per-league clearers and the refresh-path wiring for both platforms.
"""
from __future__ import annotations

import time

import pytest

pytest.importorskip("flask")
pytest.importorskip("bs4")

yahoo_api = pytest.importorskip("dashboard_services.providers.yahoo_api")
flea_api = pytest.importorskip("dashboard_services.providers.fleaflicker_api")


@pytest.fixture(autouse=True)
def _reset_provider_caches():
    yahoo_api._clear_yahoo_request_state()
    flea_api.clear_fleaflicker_league_caches()
    yield
    yahoo_api._clear_yahoo_request_state()
    flea_api.clear_fleaflicker_league_caches()


# ---------------------------------------------------------------------------
# Yahoo clearer
# ---------------------------------------------------------------------------

def _yahoo_url(path: str) -> str:
    return f"{yahoo_api.YAHOO_API_BASE}/{path}?format=json"


def test_yahoo_clear_evicts_only_the_refreshed_league():
    now = time.time()
    mine_now = _yahoo_url("league/470.l.111111/standings")
    mine_scoreboard = _yahoo_url("league/470.l.111111/scoreboard;week=3")
    mine_prior_season = _yahoo_url("league/461.l.111111/standings")
    other_league = _yahoo_url("league/470.l.222222/standings")
    not_a_league = _yahoo_url("users;use_login=1/games")
    for key in (mine_now, mine_scoreboard, mine_prior_season,
                other_league, not_a_league):
        yahoo_api._api_cache[key] = (now, {"key": key})

    yahoo_api.clear_yahoo_league_caches("111111")

    assert mine_now not in yahoo_api._api_cache
    assert mine_scoreboard not in yahoo_api._api_cache
    # Same room under last season's game key is still this league.
    assert mine_prior_season not in yahoo_api._api_cache
    # Another league's payloads and non-league payloads survive.
    assert other_league in yahoo_api._api_cache
    assert not_a_league in yahoo_api._api_cache


def test_yahoo_clear_accepts_full_league_key():
    now = time.time()
    key = _yahoo_url("league/470.l.222222/standings")
    yahoo_api._api_cache[key] = (now, {})
    yahoo_api.clear_yahoo_league_caches("470.l.222222")
    assert key not in yahoo_api._api_cache


class _FakeYahooResp:
    def __init__(self, payload):
        self.status_code = 200
        self.text = "{}"
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


def test_yahoo_refresh_refetches_after_clear(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(url)
        return _FakeYahooResp({"fantasy_content": {"n": len(calls)}})

    monkeypatch.setattr(yahoo_api.requests, "get", fake_get)
    path = "league/470.l.111111/standings"
    first = yahoo_api._yahoo_get("tok", path)
    again = yahoo_api._yahoo_get("tok", path)
    assert again is first
    assert len(calls) == 1

    yahoo_api.clear_yahoo_league_caches("111111")
    fresh = yahoo_api._yahoo_get("tok", path)
    assert fresh is not first
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# Fleaflicker clearer
# ---------------------------------------------------------------------------

def _flea_key(method, league_id, season, params=()):
    return (method, str(league_id), season, "", True, tuple(params))


def test_fleaflicker_clear_evicts_only_the_refreshed_league():
    now = time.monotonic()
    standings = _flea_key("FetchLeagueStandings", "92916", 2026)
    scoreboard = _flea_key("FetchLeagueScoreboard", "92916", 2026)
    seasonless = ("FetchLeagueRules", "92916", 0, "", False, ())
    prior_season = _flea_key("FetchLeagueStandings", "92916", 2025)
    other_standings = _flea_key("FetchLeagueStandings", "55555", 2026)
    flea_api._CACHE[standings] = (now, {"league": {}})
    flea_api._CACHE[scoreboard] = (now, {})
    flea_api._CACHE[seasonless] = (now, {})
    flea_api._CACHE[prior_season] = (now, {})
    flea_api._CACHE[other_standings] = (now, {})
    flea_api._FAIL_CACHE[scoreboard] = (now, RuntimeError("boom"))
    flea_api._TX_BY_WEEK[("92916", 2026, "")] = (now, {1: []}, 300)
    flea_api._TX_BY_WEEK[("55555", 2026, "")] = (now, {1: []}, 300)

    flea_api.clear_fleaflicker_league_caches("92916", 2026)

    # The refreshed league's payloads go, standings included.
    assert standings not in flea_api._CACHE
    assert scoreboard not in flea_api._CACHE
    assert seasonless not in flea_api._CACHE
    assert scoreboard not in flea_api._FAIL_CACHE
    assert ("92916", 2026, "") not in flea_api._TX_BY_WEEK
    # Other seasons of the same room and other leagues survive.
    assert prior_season in flea_api._CACHE
    assert other_standings in flea_api._CACHE
    assert ("55555", 2026, "") in flea_api._TX_BY_WEEK


class _FakeFleaResp:
    def __init__(self, payload):
        self.status_code = 200
        self.headers = {}
        self.text = "{}"
        self._payload = payload

    def json(self):
        return self._payload


def test_fleaflicker_refresh_refetches_standings_after_clear(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _FakeFleaResp({"league": {"name": f"L{len(calls)}"}})

    monkeypatch.setattr(flea_api, "_request_get", fake_get)
    provider = flea_api.FleaflickerProvider()
    first = provider._call(
        "FetchLeagueStandings", "92916", 2026, ttl=1800, token="tok")
    again = provider._call(
        "FetchLeagueStandings", "92916", 2026, ttl=1800, token="tok")
    assert again is first
    assert len(calls) == 1

    flea_api.clear_fleaflicker_league_caches("92916", 2026)
    fresh = provider._call(
        "FetchLeagueStandings", "92916", 2026, ttl=1800, token="tok")
    assert fresh is not first
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# Refresh endpoint wiring
# ---------------------------------------------------------------------------

pytest.importorskip("pandas")
pytest.importorskip("openai")

import app as appmod  # noqa: E402


def _post_refresh(monkeypatch, platform, league_id, season=2026):
    key = appmod._cache_key(platform, season, league_id)
    appmod.DASHBOARD_CACHE[key] = {
        "ctx": {"platform": platform, "league_id": league_id, "season": season},
        "ts": time.time() - 1000,
        "page_html": {"dashboard": (0.0, "<old/>")},
    }
    monkeypatch.setattr(
        appmod, "_warm_league_ctx_async",
        lambda p, l, s, revalidate=False: False,
    )
    client = appmod.app.test_client()
    with client.session_transaction() as sess:
        sess["last_league_id"] = league_id
    try:
        return client.post(
            "/api/refresh-league",
            json={"platform": platform, "season": season, "league_id": league_id},
        )
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


def test_refresh_league_endpoint_clears_yahoo_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(
        yahoo_api, "clear_yahoo_league_caches",
        lambda league_id=None: calls.append(league_id),
    )
    res = _post_refresh(monkeypatch, "yahoo", "1307110")
    assert res.status_code == 200
    assert calls == ["1307110"]


def test_refresh_league_endpoint_clears_fleaflicker_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(
        flea_api, "clear_fleaflicker_league_caches",
        lambda league_id=None, season=None: calls.append((league_id, season)),
    )
    res = _post_refresh(monkeypatch, "fleaflicker", "92916")
    assert res.status_code == 200
    assert calls == [("92916", 2026)]
