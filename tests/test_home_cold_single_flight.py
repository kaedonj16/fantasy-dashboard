"""Guest-home cold builders are single-flighted (Jan 1, 2027).

The guest homepage's first hit on a fresh worker paid two cold builds
inline: the landing demo payload (a DB read of current values, ~0.4s
in production) and the hero trade count (a COUNT(*) over the 2.5M-row
trades table). Both builders now run behind a lock with the cache
re-checked inside it (the load_ros_map pattern), so concurrent cold
hits share one build; both are also warmed at startup
(dashboard_services.startup_warmup). These tests pin the
one-build-under-concurrency behavior for each.
"""
import threading
import time

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _run_concurrently(fn, n=6):
    results = []
    threads = [threading.Thread(target=lambda: results.append(fn()))
               for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert all(not t.is_alive() for t in threads)
    return results


def test_landing_demo_concurrent_cold_hits_build_once(monkeypatch):
    import app as appmod
    import dashboard_services.landing_demos as ld

    appmod._LANDING_DEMO_CACHE["key"] = None
    appmod._LANDING_DEMO_CACHE["ts"] = 0.0
    appmod._LANDING_DEMO_CACHE["json"] = None
    monkeypatch.setattr(
        appmod, "get_nfl_state",
        lambda *a, **k: {"season": "2026", "week": 7, "season_type": "reg"})
    counts = {"n": 0}

    def fake_build():
        counts["n"] += 1
        time.sleep(0.2)  # hold the build open so the other hits queue
        return {"value_pairs": [{"a": 1}], "start_sit_pairs": [],
                "week_label": "Week 7"}

    monkeypatch.setattr(ld, "build_landing_demo_data", fake_build)
    results = _run_concurrently(appmod._landing_demo_json)
    assert counts["n"] == 1
    assert len(set(results)) == 1
    assert '"value_pairs": [{"a": 1}]' in results[0]


def test_trade_count_concurrent_cold_hits_query_once(monkeypatch):
    import dashboard_services.db as db
    import routes.misc_api_bp as m

    m._TRADE_COUNT_CACHE.clear()
    queries = {"n": 0}

    class _Cursor:
        def execute(self, _q, _params=None):
            queries["n"] += 1
            time.sleep(0.2)  # hold the count open so other hits queue

        def fetchone(self):
            return {"n": 2570169}

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def cursor(self):
            return _Cursor()

    monkeypatch.setattr(db, "get_conn", lambda: _Conn())
    results = _run_concurrently(m.get_trade_count_total)
    assert queries["n"] == 1
    assert results == [2570169] * 6
    # And the warm path still serves from the cache with no new query.
    assert m.get_trade_count_total() == 2570169
    assert queries["n"] == 1
