"""
Persistent CFBD response store (ingestion, opt-in CFBD_PERSIST_STORE=1).

The TTL-3600 in-memory cache meant every retry of the derive /
reference-population build / backtest re-bought the same immutable
historical responses until the monthly CFBD allowance was exhausted.
The persistent store keeps successful, non-empty responses in
Postgres (cfbd_response_cache) so each endpoint + params is fetched
exactly once, ever.

Pinned here:
- flag ON: first call fetches + stores; a second identical call (with
  the in-memory cache cleared, as in a new process) is a store hit
  with ZERO additional network calls;
- empty and failed responses are NEVER stored (no poisoning);
- flag OFF: no DB contact at all and behavior is unchanged (retry
  ladder intact, counters untouched);
- CFBD_CALL_BUDGET: the call that would exceed it raises
  CfbdBudgetExhausted BEFORE fetching;
- a 429 under the flag stops after at most 2 attempts (the live
  path's long back-off ladder does not apply);
- flag ON without DATABASE_URL degrades to flag-off behavior;
- a store save failure still returns the fetched data.

No network, no live DB: requests.get is faked and _persist_connect
returns an in-memory fake connection.
"""

import json
import os
import sys

import pytest
import requests

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402


# ─────────────────────────────────────────────────────────────────────
# Fakes
# ─────────────────────────────────────────────────────────────────────

class _FakeCursor:
    def __init__(self, store):
        self.store = store
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        norm = " ".join(sql.split()).upper()
        if norm.startswith("CREATE TABLE"):
            return
        if norm.startswith("SELECT RESPONSE FROM CFBD_RESPONSE_CACHE"):
            key = params[0]
            self._row = (self.store[key],) if key in self.store else None
            return
        if norm.startswith("INSERT INTO CFBD_RESPONSE_CACHE"):
            if self.store.get("__fail_insert__"):
                raise RuntimeError("insert blew up")
            self.store[params[0]] = json.loads(params[1])
            return
        raise AssertionError(f"unexpected SQL: {sql}")

    def fetchone(self):
        return self._row


class _FakeConn:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _FakeCursor(self.store)


class _Resp:
    def __init__(self, payload=None, status=200):
        self._payload = payload
        self.status_code = status
        self.reason = "OK" if status == 200 else f"status {status}"
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self):
        return self._payload


class _Transport:
    """Fake requests.get: serves queued responses, logs every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append((url, params))
        if not self.responses:
            raise AssertionError("transport called with no queued response")
        return self.responses.pop(0)


def _boom_connect():
    raise AssertionError("_persist_connect must not be called here")


@pytest.fixture()
def cfbd(monkeypatch):
    """Clean CFBD state: empty in-memory cache, zeroed counters, no
    sleeps, and _persist_connect wired to an in-memory store dict."""
    ing._CFBD_CACHE.clear()
    monkeypatch.setattr(ing, "CFBD_NETWORK_CALLS", 0)
    monkeypatch.setattr(ing, "CFBD_STORE_HITS", 0)
    monkeypatch.setattr(ing, "_PERSIST_TABLE_READY", False)
    monkeypatch.setattr(ing, "_PERSIST_NO_DB_WARNED", False)
    monkeypatch.setattr(ing.time, "sleep", lambda _s: None)
    store: dict = {}
    monkeypatch.setattr(ing, "_persist_connect", lambda: _FakeConn(store))
    return store


@pytest.fixture()
def store_on(cfbd, monkeypatch):
    monkeypatch.setenv("CFBD_PERSIST_STORE", "1")
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    monkeypatch.delenv("CFBD_CALL_BUDGET", raising=False)
    return cfbd


# ─────────────────────────────────────────────────────────────────────
# Flag ON: fetch once, store, hit forever
# ─────────────────────────────────────────────────────────────────────

class TestPersistentStore:
    def test_first_call_fetches_and_stores_second_is_store_hit(
            self, store_on, monkeypatch):
        payload = [{"player": "A", "yards": 10}]
        transport = _Transport([_Resp(payload)])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        data = ing._cfbd_get("/stats/season", {"year": 2016})
        assert data == payload
        assert len(transport.calls) == 1
        assert len(store_on) == 1  # exactly one stored response

        # A new process has an empty in-memory cache; the store must
        # serve the response with zero additional network calls.
        ing._CFBD_CACHE.clear()
        again = ing._cfbd_get("/stats/season", {"year": 2016})
        assert again == payload
        assert len(transport.calls) == 1
        assert ing.CFBD_STORE_HITS == 1
        assert ing.CFBD_NETWORK_CALLS == 1

    def test_param_order_does_not_matter(self, store_on, monkeypatch):
        transport = _Transport([_Resp([{"x": 1}])])
        monkeypatch.setattr(ing.requests, "get", transport.get)
        ing._cfbd_get("/stats/season", {"year": 2016, "seasonType": "both"})
        ing._CFBD_CACHE.clear()
        data = ing._cfbd_get("/stats/season",
                             {"seasonType": "both", "year": 2016})
        assert data == [{"x": 1}]
        assert len(transport.calls) == 1

    def test_empty_response_never_stored(self, store_on, monkeypatch):
        transport = _Transport([_Resp([])])
        monkeypatch.setattr(ing.requests, "get", transport.get)
        assert ing._cfbd_get("/stats/season", {"year": 2016}) == []
        assert store_on == {}

    def test_failed_response_never_stored(self, store_on, monkeypatch):
        transport = _Transport([_Resp(status=500), _Resp(status=500)])
        monkeypatch.setattr(ing.requests, "get", transport.get)
        assert ing._cfbd_get("/stats/season", {"year": 2016}) is None
        assert store_on == {}
        # Under the flag the retry ladder collapses to 2 attempts.
        assert len(transport.calls) == 2

    def test_save_failure_still_returns_data(self, store_on, monkeypatch):
        store_on["__fail_insert__"] = True
        transport = _Transport([_Resp([{"x": 1}])])
        monkeypatch.setattr(ing.requests, "get", transport.get)
        assert ing._cfbd_get("/stats/season", {"year": 2016}) == [{"x": 1}]
        assert len(transport.calls) == 1


# ─────────────────────────────────────────────────────────────────────
# Budget: stop BEFORE the call that would exceed it
# ─────────────────────────────────────────────────────────────────────

class TestCallBudget:
    def test_budget_exhaustion_raises_before_fetching(
            self, store_on, monkeypatch):
        monkeypatch.setenv("CFBD_CALL_BUDGET", "1")
        transport = _Transport([_Resp([{"x": 1}]), _Resp([{"y": 2}])])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        assert ing._cfbd_get("/stats/season", {"year": 2016}) == [{"x": 1}]
        with pytest.raises(ing.CfbdBudgetExhausted):
            ing._cfbd_get("/stats/season", {"year": 2017})
        # The second request never reached the network.
        assert len(transport.calls) == 1
        assert ing.CFBD_NETWORK_CALLS == 1

    def test_store_hits_do_not_consume_budget(self, store_on, monkeypatch):
        monkeypatch.setenv("CFBD_CALL_BUDGET", "1")
        transport = _Transport([_Resp([{"x": 1}])])
        monkeypatch.setattr(ing.requests, "get", transport.get)
        ing._cfbd_get("/stats/season", {"year": 2016})
        ing._CFBD_CACHE.clear()
        # Store hit: free, even with the budget fully spent.
        assert ing._cfbd_get("/stats/season", {"year": 2016}) == [{"x": 1}]
        assert ing.CFBD_NETWORK_CALLS == 1


# ─────────────────────────────────────────────────────────────────────
# 429 discipline under the flag
# ─────────────────────────────────────────────────────────────────────

class TestRateLimitDiscipline:
    def test_429_stops_after_two_attempts(self, store_on, monkeypatch):
        transport = _Transport([_Resp(status=429)] * 6)
        monkeypatch.setattr(ing.requests, "get", transport.get)
        assert ing._cfbd_get("/stats/season", {"year": 2016}) is None
        assert len(transport.calls) == 2
        assert store_on == {}

    def test_429_ladder_unchanged_with_flag_off(self, cfbd, monkeypatch):
        monkeypatch.delenv("CFBD_PERSIST_STORE", raising=False)
        monkeypatch.setattr(ing, "_persist_connect", _boom_connect)
        transport = _Transport([_Resp(status=429)] * 6)
        monkeypatch.setattr(ing.requests, "get", transport.get)
        assert ing._cfbd_get("/stats/season", {"year": 2016},
                             retries=3) is None
        assert len(transport.calls) == 3


# ─────────────────────────────────────────────────────────────────────
# Flag OFF / degraded: the live path is untouched
# ─────────────────────────────────────────────────────────────────────

class TestFlagOff:
    def test_flag_off_never_touches_the_store(self, cfbd, monkeypatch):
        monkeypatch.delenv("CFBD_PERSIST_STORE", raising=False)
        monkeypatch.setenv("DATABASE_URL", "postgres://fake")
        monkeypatch.setattr(ing, "_persist_connect", _boom_connect)
        transport = _Transport([_Resp([{"x": 1}])])
        monkeypatch.setattr(ing.requests, "get", transport.get)
        assert ing._cfbd_get("/stats/season", {"year": 2016}) == [{"x": 1}]
        assert len(transport.calls) == 1
        # Counters belong to the opt-in path; the live path is unchanged.
        assert ing.CFBD_NETWORK_CALLS == 0
        assert ing.CFBD_STORE_HITS == 0

    def test_flag_on_without_database_url_degrades_to_live(
            self, cfbd, monkeypatch):
        monkeypatch.setenv("CFBD_PERSIST_STORE", "1")
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setattr(ing, "_persist_connect", _boom_connect)
        transport = _Transport([_Resp([{"x": 1}])])
        monkeypatch.setattr(ing.requests, "get", transport.get)
        assert ing._cfbd_get("/stats/season", {"year": 2016}) == [{"x": 1}]
        assert len(transport.calls) == 1



# ─────────────────────────────────────────────────────────────────────
# The /games seed contract (Film Room schedule reader)
# ─────────────────────────────────────────────────────────────────────

class TestGamesSeedKey:
    def test_games_store_key_matches_film_room_reader(self):
        # scripts/seed_cfbd_games_cache.py stores each season under
        # this key; dashboard_services.film_room reads the schedule
        # with cache_key LIKE '/games|%'. If the key format drifts,
        # the Film Room picker silently falls back to the generic
        # team list for every player — pin the two ends together.
        key = ing._cfbd_store_key("/games", {"year": 2025})
        assert key == '/games|{"year":2025}'
        assert key.startswith("/games|")


# ─────────────────────────────────────────────────────────────────────
# The /games self-seed (ingestion.ensure_cfbd_games_cache)
#
# The seed used to be a manual step (run the CLI where DATABASE_URL
# + CFBD_API_KEY can reach production) and was simply never run, so
# the store held zero /games rows and the Film Room picker fell back
# for everyone. The staged pipeline now calls this as Stage 0.
# ─────────────────────────────────────────────────────────────────────

_GAMES_2025 = [{"id": 1, "season": 2025, "week": 1,
                "homeTeam": "Texas A&M", "awayTeam": "UTSA",
                "startDate": "2025-08-30T17:00:00.000Z"}]


class TestGamesCacheSelfSeed:
    def test_missing_season_fetched_and_stored_under_canonical_key(
            self, cfbd, monkeypatch):
        # CFBD_PERSIST_STORE deliberately NOT set by the caller: the
        # seed switches the store on itself, so no caller config can
        # leave the picker unseeded again.
        monkeypatch.setenv("DATABASE_URL", "postgres://fake")
        monkeypatch.delenv("CFBD_PERSIST_STORE", raising=False)
        monkeypatch.delenv("CFBD_CALL_BUDGET", raising=False)
        transport = _Transport([_Resp(_GAMES_2025)])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_games_cache([2025])

        assert out == {2025: {"status": "fetched", "games": 1}}
        assert cfbd['/games|{"year":2025}'] == _GAMES_2025
        assert len(transport.calls) == 1
        # The caller's env is restored: the flag was off, stays off.
        assert "CFBD_PERSIST_STORE" not in os.environ

    def test_stored_season_is_never_refetched(self, store_on, monkeypatch):
        store_on['/games|{"year":2025}'] = _GAMES_2025
        transport = _Transport([])  # any network call raises
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_games_cache([2025])

        assert out == {2025: {"status": "stored", "games": 1}}
        assert transport.calls == []

    def test_dry_run_reports_missing_without_fetching(
            self, store_on, monkeypatch):
        transport = _Transport([])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_games_cache([2025], write=False)

        assert out == {2025: {"status": "missing", "games": None}}
        assert transport.calls == []
        assert store_on == {}

    def test_fetch_failure_marks_failed_and_the_run_continues(
            self, store_on, monkeypatch):
        def fake_get(path, params=None, retries=5):
            if params["year"] == 2024:
                raise ing.CfbdBudgetExhausted("budget gone")
            return _GAMES_2025

        monkeypatch.setattr(ing, "_cfbd_get", fake_get)

        out = ing.ensure_cfbd_games_cache([2024, 2025])

        assert out[2024]["status"] == "failed"
        assert out[2025]["status"] == "fetched"
        assert '/games|{"year":2024}' not in store_on

    def test_empty_fetch_is_a_failure_not_a_store(
            self, store_on, monkeypatch):
        transport = _Transport([_Resp([])])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_games_cache([2025])

        assert out[2025]["status"] == "failed"
        assert store_on == {}

    def test_no_database_url_skips_without_buying_a_fetch(
            self, cfbd, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        transport = _Transport([])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_games_cache([2025])

        assert out == {2025: {"status": "skipped", "games": None}}
        assert transport.calls == []

    def test_pipeline_stage_zero_calls_the_seed(self):
        # The wiring pin: run_rookie_pipeline_staged must call the
        # seed, before Stage 1, or the manual step is skippable again.
        import inspect

        from data_building.rookie_pipeline import pipeline
        src = inspect.getsource(pipeline.run_rookie_pipeline_staged)
        assert "ensure_cfbd_games_cache" in src
        assert (src.index("ensure_cfbd_games_cache")
                < src.index("STAGE 1: Fetch Prospects"))

    def test_seed_cli_without_env_is_a_clean_refusal(self):
        import subprocess
        env = {k: v for k, v in os.environ.items()
               if k not in ("DATABASE_URL", "CFBD_API_KEY")}
        proc = subprocess.run(
            [sys.executable,
             os.path.join(_REPO, "scripts", "seed_cfbd_games_cache.py")],
            capture_output=True, text=True, env=env, timeout=180)
        assert proc.returncode == 2
        assert "DATABASE_URL is not set" in proc.stdout


# ─────────────────────────────────────────────────────────────────────
# The /stats/player/season seed contract (archive season stats)
# ─────────────────────────────────────────────────────────────────────

class TestSeasonStatsSeedKey:
    def test_sps_store_key_matches_archive_reader(self):
        # fetch_cfbd_college_stats reads each season via
        # _cfbd_get("/stats/player/season", {"year": yr,
        # "seasonType": "both"}); the seed must store under the key
        # that exact call produces, or the reader keeps missing and
        # re-buys the payload. Pin the literal key.
        key = ing._cfbd_store_key(
            "/stats/player/season", {"year": 2016, "seasonType": "both"})
        assert key == '/stats/player/season|{"seasonType":"both","year":2016}'


# ─────────────────────────────────────────────────────────────────────
# The /stats/player/season self-seed
# (ingestion.ensure_cfbd_season_stats_cache)
#
# Same failure story as the /games seed: the combined season-stats
# payloads for 2016-2026 were never fetched with the store on, so
# the store holds only 2012-2015 and the archive build re-buys a
# decade of immutable payloads. The staged pipeline now calls this
# as Stage 0 alongside the /games seed.
# ─────────────────────────────────────────────────────────────────────

_SPS_2020 = [{"player": "Test Passer", "playerId": 1,
              "position": "QB", "team": "Test U", "season": 2020,
              "category": "passing", "statType": "YDS", "stat": "3000"},
             {"player": "Test Runner", "playerId": 2,
              "position": "RB", "team": "Test U", "season": 2020,
              "category": "rushing", "statType": "YDS", "stat": "900"}]

_SPS_2020_KEY = '/stats/player/season|{"seasonType":"both","year":2020}'


class TestSeasonStatsCacheSelfSeed:
    def test_missing_season_fetched_and_stored_under_canonical_key(
            self, cfbd, monkeypatch):
        # CFBD_PERSIST_STORE deliberately NOT set by the caller: the
        # seed switches the store on itself.
        monkeypatch.setenv("DATABASE_URL", "postgres://fake")
        monkeypatch.delenv("CFBD_PERSIST_STORE", raising=False)
        monkeypatch.delenv("CFBD_CALL_BUDGET", raising=False)
        transport = _Transport([_Resp(_SPS_2020)])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_season_stats_cache([2020])

        assert out == {2020: {"status": "fetched", "rows": 2}}
        assert cfbd[_SPS_2020_KEY] == _SPS_2020
        assert len(transport.calls) == 1
        # The fetch carries the reader's exact params.
        assert transport.calls[0][1] == {"year": 2020,
                                         "seasonType": "both"}
        # The caller's env is restored: the flag was off, stays off.
        assert "CFBD_PERSIST_STORE" not in os.environ

    def test_stored_season_is_never_refetched(self, store_on, monkeypatch):
        store_on[_SPS_2020_KEY] = _SPS_2020
        transport = _Transport([])  # any network call raises
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_season_stats_cache([2020])

        assert out == {2020: {"status": "stored", "rows": 2}}
        assert transport.calls == []

    def test_dry_run_reports_missing_without_fetching(
            self, store_on, monkeypatch):
        transport = _Transport([])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_season_stats_cache([2020], write=False)

        assert out == {2020: {"status": "missing", "rows": None}}
        assert transport.calls == []
        assert store_on == {}

    def test_fetch_failure_marks_failed_and_the_run_continues(
            self, store_on, monkeypatch):
        def fake_get(path, params=None, retries=5):
            if params["year"] == 2019:
                raise ing.CfbdBudgetExhausted("budget gone")
            return _SPS_2020

        monkeypatch.setattr(ing, "_cfbd_get", fake_get)

        out = ing.ensure_cfbd_season_stats_cache([2019, 2020])

        assert out[2019]["status"] == "failed"
        assert out[2020]["status"] == "fetched"
        assert ('/stats/player/season|{"seasonType":"both","year":2019}'
                not in store_on)

    def test_empty_fetch_is_a_failure_not_a_store(
            self, store_on, monkeypatch):
        transport = _Transport([_Resp([])])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_season_stats_cache([2020])

        assert out[2020]["status"] == "failed"
        assert store_on == {}

    def test_no_database_url_skips_without_buying_a_fetch(
            self, cfbd, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        transport = _Transport([])
        monkeypatch.setattr(ing.requests, "get", transport.get)

        out = ing.ensure_cfbd_season_stats_cache([2020])

        assert out == {2020: {"status": "skipped", "rows": None}}
        assert transport.calls == []

    def test_pipeline_stage_zero_calls_the_seed(self):
        # The wiring pin: run_rookie_pipeline_staged must call the
        # seed, before Stage 1, or the manual step is skippable again.
        import inspect

        from data_building.rookie_pipeline import pipeline
        src = inspect.getsource(pipeline.run_rookie_pipeline_staged)
        assert "ensure_cfbd_season_stats_cache" in src
        assert (src.index("ensure_cfbd_season_stats_cache")
                < src.index("STAGE 1: Fetch Prospects"))

    def test_seed_cli_without_env_is_a_clean_refusal(self):
        import subprocess
        env = {k: v for k, v in os.environ.items()
               if k not in ("DATABASE_URL", "CFBD_API_KEY")}
        proc = subprocess.run(
            [sys.executable,
             os.path.join(_REPO, "scripts",
                          "seed_cfbd_season_stats_cache.py")],
            capture_output=True, text=True, env=env, timeout=180)
        assert proc.returncode == 2
        assert "DATABASE_URL is not set" in proc.stdout
