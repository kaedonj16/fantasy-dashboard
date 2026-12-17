"""Rankings payload stale-while-revalidate + snapshot-only ADP ensures.

Kaedon, 2026-12-17: Player Rankings hydration took ~a minute when cold.
Profile of _build_league_players_payload_uncached: 21-55s per build, ~15s
of a 21s profile in LIVE ESPN ADP HTTP fetches via
ensure_global_adp_snapshot -> _live_fetch_global_sources, and the build
sat inside the request (memo/disk keyed on the exact signature, no stale
fallback, one build at a time).

Two fixes pinned here:

1. _build_league_players_payload serves the last-good payload (in-process
   memo, or the disk tier that survives worker recycles) when the
   signature has moved, and kicks ONE background rebuild that swaps the
   fresh payload in and clears the overlay / board-body / ETag caches
   that may have been derived from the stale payload. Only a cold start
   with nothing built anywhere still builds synchronously.
2. The payload build's ADP attach (_attach_all_adp_sources) resolves in
   snapshot-only mode: ensure_global_adp_snapshot resolves disk -> DB
   hydrate, never live-fetches, and kicks a background ensure on a total
   miss. Default (cron/admin) ensure behavior is unchanged.

Plus /api/sparklines, the identical pattern (single global result,
signature-keyed, no stale fallback): stale result served + background
rebuild on a cold key.
"""

import json
import threading
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as appmod
import dashboard_services.adp_service as adp_service


def _wait_for(pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


@pytest.fixture(autouse=True)
def _reset_lp_state(monkeypatch):
    # The background kicks refuse to run under app.testing (the CI-hang
    # fix); these tests exist to exercise them, so pin testing off even
    # if another suite leaked TESTING=True into the shared app config.
    monkeypatch.setitem(appmod.app.config, "TESTING", False)
    appmod._LP_PAYLOAD_CACHE.clear()
    appmod._LP_REBUILD_STATE.clear()
    appmod._SPARKLINES_CACHE.update({"key": None, "ts": 0.0, "result": None})
    appmod._SPARKLINES_REBUILD_STATE.update({"inflight": False, "last_fail": 0.0})
    yield
    appmod._LP_PAYLOAD_CACHE.clear()
    appmod._LP_REBUILD_STATE.clear()
    appmod._SPARKLINES_CACHE.update({"key": None, "ts": 0.0, "result": None})
    appmod._SPARKLINES_REBUILD_STATE.update({"inflight": False, "last_fail": 0.0})


def _stub_signature(monkeypatch, tmp_path, ts=1000.0):
    """Pin the payload signature inputs; redirect the disk tier to tmp_path."""
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", ts)
    monkeypatch.setattr(
        adp_service, "global_adp_snapshot_signature", lambda: 7.0)
    monkeypatch.setattr(appmod, "_lp_weekly_signature", lambda: ())
    monkeypatch.setattr(
        appmod, "_lp_payload_disk_path",
        lambda key, mts, sig, weekly_sig=(): str(tmp_path / f"lp_exact_{mts}.json"))


def _payload(tag):
    return {"players": [{"id": "1", "name": tag, "value": 10.0}],
            "tier_thresholds": {}}


# ── (a) Signature change + last-good: stale served, one background rebuild ──

def test_signature_change_serves_stale_and_kicks_one_rebuild(monkeypatch, tmp_path):
    _stub_signature(monkeypatch, tmp_path, ts=1000.0)
    builds = []

    def _uncached(kdef=False):
        builds.append(kdef)
        return _payload("fresh-%d" % len(builds))

    monkeypatch.setattr(appmod, "_build_league_players_payload_uncached", _uncached)
    kicks = []
    monkeypatch.setattr(
        appmod, "_lp_kick_background_rebuild",
        lambda key: kicks.append(key) or True)

    first = appmod._build_league_players_payload()
    assert first["players"][0]["name"] == "fresh-1"
    assert len(builds) == 1

    # Values refresh: the signature moves. The last-good payload must come
    # back immediately -- the uncached builder must NOT run in this call.
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 2000.0)
    stale = appmod._build_league_players_payload()
    assert stale is first
    assert len(builds) == 1, "builder ran synchronously despite a last-good payload"
    assert kicks == [False], "exactly one background rebuild should be kicked"


def test_background_rebuild_swaps_fresh_payload_and_clears_downstream(monkeypatch, tmp_path):
    _stub_signature(monkeypatch, tmp_path, ts=1000.0)
    payloads = [_payload("gen-1"), _payload("gen-2")]
    monkeypatch.setattr(
        appmod, "_build_league_players_payload_uncached",
        lambda kdef=False: payloads.pop(0))

    first = appmod._build_league_players_payload()
    assert first["players"][0]["name"] == "gen-1"

    # Downstream caches hold bodies derived from the stale payload under
    # what will be the new signature's keys.
    appmod._LP_OVERLAY_CACHE["junk"] = {"key": None, "payload": {}}
    appmod._LP_BOARD_JSON_CACHE["junk"] = "stale-body"
    appmod._LP_ETAG_CACHE["junk"] = '"lp-junk"'

    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 2000.0)
    appmod._lp_background_rebuild(False)

    entry = appmod._LP_PAYLOAD_CACHE[False]
    assert entry["ts"] == 2000.0
    assert entry["payload"]["players"][0]["name"] == "gen-2"
    assert appmod._LP_OVERLAY_CACHE == {}
    assert appmod._LP_BOARD_JSON_CACHE == {}
    assert appmod._LP_ETAG_CACHE == {}
    # And the wrapper now serves the fresh payload as a memo hit.
    assert appmod._build_league_players_payload() is entry["payload"]


def test_disk_last_good_serves_after_worker_recycle(monkeypatch, tmp_path):
    _stub_signature(monkeypatch, tmp_path, ts=3000.0)
    # A previous worker's build on the shared disk tier (any signature).
    disk_good = _payload("disk-gen")
    (tmp_path / "br_lp_payload_std_111_7_wk0.json").write_text(json.dumps(disk_good))
    builds = []
    monkeypatch.setattr(
        appmod, "_build_league_players_payload_uncached",
        lambda kdef=False: builds.append(kdef) or _payload("rebuilt"))
    kicks = []
    monkeypatch.setattr(
        appmod, "_lp_kick_background_rebuild",
        lambda key: kicks.append(key) or True)

    served = appmod._build_league_players_payload()
    assert served == disk_good
    assert builds == [], "builder ran even though a disk last-good existed"
    assert kicks == [False]


def test_kick_background_rebuild_is_singleflight_with_failure_backoff(monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(appmod, "_lp_background_rebuild",
                        lambda key: gate.wait(5.0))
    assert appmod._lp_kick_background_rebuild(False) is True
    assert appmod._lp_kick_background_rebuild(False) is False  # already inflight
    gate.set()
    assert _wait_for(lambda: not appmod._LP_REBUILD_STATE[False]["inflight"])
    assert appmod._lp_kick_background_rebuild(False) is True
    assert _wait_for(lambda: not appmod._LP_REBUILD_STATE[False]["inflight"])

    def _boom(key):
        raise RuntimeError("build broke")

    monkeypatch.setattr(appmod, "_lp_background_rebuild", _boom)
    assert appmod._lp_kick_background_rebuild(False) is True
    assert _wait_for(lambda: appmod._LP_REBUILD_STATE[False]["last_fail"] > 0
                     and not appmod._LP_REBUILD_STATE[False]["inflight"])
    # A just-failed rebuild is not re-kicked by every stale-window request.
    assert appmod._lp_kick_background_rebuild(False) is False
    monkeypatch.setattr(appmod, "_LP_REBUILD_FAIL_BACKOFF_S", 0.0)
    assert appmod._lp_kick_background_rebuild(False) is True
    assert _wait_for(lambda: not appmod._LP_REBUILD_STATE[False]["inflight"])


# ── (b) No last-good anywhere: synchronous build ────────────────────────────

def test_no_last_good_builds_synchronously(monkeypatch, tmp_path):
    _stub_signature(monkeypatch, tmp_path, ts=1000.0)
    builds = []
    monkeypatch.setattr(
        appmod, "_build_league_players_payload_uncached",
        lambda kdef=False: builds.append(kdef) or _payload("cold"))
    kicks = []
    monkeypatch.setattr(
        appmod, "_lp_kick_background_rebuild",
        lambda key: kicks.append(key) or True)

    served = appmod._build_league_players_payload()
    assert served["players"][0]["name"] == "cold"
    assert builds == [False], "cold start must build synchronously"
    assert kicks == [], "no background rebuild when the sync build just ran"


# ── (c) Snapshot-only ADP: the build path never live-fetches ───────────────

def _stub_adp_miss(monkeypatch):
    """Every global snapshot misses disk + DB; live fetch is a tripwire."""
    live_calls = []
    kicks = []
    monkeypatch.setattr(adp_service, "snapshot_adp_map", lambda *a, **k: {})
    monkeypatch.setattr(adp_service, "_hydrate_snapshot_from_db",
                        lambda *a, **k: False)
    monkeypatch.setattr(
        adp_service, "_live_fetch_global_sources",
        lambda sources, season: live_calls.append((sources, season)) or {})
    monkeypatch.setattr(
        adp_service, "_kick_background_global_adp_ensure",
        lambda source, season, axis="redraft": kicks.append((source, season, axis)))
    return live_calls, kicks


def test_ensure_snapshot_only_mode_never_live_fetches(monkeypatch):
    live_calls, kicks = _stub_adp_miss(monkeypatch)

    adp_service.ensure_global_adp_snapshot("espn", 2026, allow_live=False)
    assert live_calls == []
    assert kicks == [("espn", 2026, "redraft")]

    kicks.clear()
    with adp_service.snapshot_only_adp():
        adp_service.ensure_global_adp_snapshot("yahoo", 2026)
        adp_service.ensure_global_adp_snapshots(2026)
    assert live_calls == []
    assert ("yahoo", 2026, "redraft") in kicks
    assert ("espn", 2026, "redraft") in kicks
    assert ("mfl", 2026, "redraft") in kicks


def test_ensure_default_mode_still_live_fetches(monkeypatch):
    # Cron / admin refresh paths keep retrieve-on-miss with a live fetch.
    live_calls, kicks = _stub_adp_miss(monkeypatch)
    adp_service.ensure_global_adp_snapshot("espn", 2026)
    assert live_calls == [(("espn",), 2026)]
    assert kicks == []


def test_attach_all_adp_sources_never_live_fetches(monkeypatch):
    live_calls, kicks = _stub_adp_miss(monkeypatch)
    players = [{"id": "1", "name": "A Player"}]
    columns = appmod._attach_all_adp_sources(
        players, 2026, ["espn", "yahoo", "mfl", "consensus"])
    assert live_calls == [], "payload build path reached a live ADP fetch"
    assert kicks, "a total snapshot miss should kick a background ensure"
    assert columns == []  # no snapshot data anywhere -> no columns, no crash


# ── Sparklines: same SWR treatment ──────────────────────────────────────────

def _stub_sparklines_db(monkeypatch):
    import dashboard_services.db as dbmod

    rows = [
        {"player_id": "p1", "value": 10.0, "value_sf": 20.0, "value_8": None,
         "value_12": None, "value_14": None, "sf_value_8": None,
         "sf_value_12": None, "sf_value_14": None,
         "calibrated_value_1qb": 11.0, "calibrated_value_sf": 22.0},
        {"player_id": "p1", "value": 12.0, "value_sf": 24.0, "value_8": None,
         "value_12": None, "value_14": None, "sf_value_8": None,
         "sf_value_12": None, "sf_value_14": None,
         "calibrated_value_1qb": 11.0, "calibrated_value_sf": 22.0},
    ]
    queries = []

    class _Conn:
        def execute(self, sql, *a, **k):
            queries.append(sql)

            class _Res:
                def fetchall(self):
                    return rows
            return _Res()

    class _Ctx:
        def __enter__(self):
            return _Conn()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(dbmod, "get_conn", lambda: _Ctx())
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 111.0)
    return queries


def test_sparklines_signature_change_serves_stale_and_rebuilds_in_background(monkeypatch):
    queries = _stub_sparklines_db(monkeypatch)
    real_kick = appmod._sparklines_kick_rebuild
    stale = {"pOld": {"value": [1.0, 2.0]}}
    appmod._SPARKLINES_CACHE.update(
        {"key": 999.0, "ts": time.time(), "result": stale})
    kicks = []
    monkeypatch.setattr(
        appmod, "_sparklines_kick_rebuild",
        lambda key: kicks.append(key) or True)

    with appmod.app.test_request_context("/api/sparklines"):
        resp = appmod.api_sparklines()
    assert resp.get_json() == stale
    assert queries == [], "stale serve must not run the DB build synchronously"
    assert kicks == [111.0]

    # The real background rebuild swaps the fresh result in under the new key.
    assert real_kick(111.0) is True
    assert _wait_for(lambda: appmod._SPARKLINES_CACHE["key"] == 111.0)
    assert "p1" in appmod._SPARKLINES_CACHE["result"]
    assert len(queries) == 1


def test_sparklines_first_build_is_synchronous(monkeypatch):
    queries = _stub_sparklines_db(monkeypatch)
    with appmod.app.test_request_context("/api/sparklines"):
        resp = appmod.api_sparklines()
    assert "p1" in resp.get_json()
    assert len(queries) == 1
    assert appmod._SPARKLINES_CACHE["key"] == 111.0


def test_no_background_kicks_under_testing(monkeypatch, tmp_path):
    """Regression for the PR #3756 CI hang: with TESTING on, a stale
    serve must NOT kick a background rebuild (the thread would outlive
    the test's stubs and run the real build in the shared process)."""
    monkeypatch.setitem(appmod.app.config, "TESTING", True)
    _stub_signature(monkeypatch, tmp_path, ts=1000.0)
    monkeypatch.setattr(
        appmod, "_build_league_players_payload_uncached",
        lambda kdef=False: _payload("gen-1"))
    first = appmod._build_league_players_payload()
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", 2000.0)
    assert appmod._build_league_players_payload() is first  # stale serve
    assert appmod._lp_kick_background_rebuild(False) is False
    assert appmod._sparklines_kick_rebuild(("k",)) is False
