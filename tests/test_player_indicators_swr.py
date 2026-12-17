"""Player indicators stale-while-revalidate, per format.

Kaedon, 2026-12-17 (audit follow-up to the rankings payload SWR):
/api/player-indicators recomputed in-request with NO stale fallback.
_compute_player_indicators scans the ~10k-player index, runs the
breakout DB query and sorts per-position value pools; an in-code comment
records this endpoint historically at 74-83s. The route cache was keyed
on (model_ts, league_type, league_size, season), so every model values
refresh made the next request pay the full synchronous recompute. The
trade view also called the compute directly, bypassing the route cache.

Fix pinned here: _get_player_indicators_cached keeps a last-good store
keyed by FORMAT ONLY -- (league_type, league_size, season), deliberately
without model_ts. When the table moves (or the 15-min window lapses) the
format's last-good is served immediately and ONE background recompute
(singleflight per format, 30s failure backoff, the idiom PR #3756
established for the league-players payload / sparklines) swaps the
fresh result in. A different format NEVER receives another format's
last-good: with no last-good of its own it computes synchronously. Only
a true cold start computes in-request, single-flight with a post-lock
re-check.
"""

import threading
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app as appmod

FMT = ("1qb", 10, 2026)


def _wait_for(pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


@pytest.fixture(autouse=True)
def _reset_indicator_state():
    appmod._PLAYER_INDICATORS_CACHE.clear()
    appmod._PLAYER_INDICATORS_LAST_GOOD.clear()
    appmod._INDICATORS_REBUILD_STATE.clear()
    yield
    appmod._PLAYER_INDICATORS_CACHE.clear()
    appmod._PLAYER_INDICATORS_LAST_GOOD.clear()
    appmod._INDICATORS_REBUILD_STATE.clear()


def _pin_table(monkeypatch, ts):
    """Pin the model-value table timestamp the accessor keys freshness on."""
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])
    monkeypatch.setattr(appmod, "_MODEL_VALUE_CACHE_TS", ts)


def _payload(tag):
    return {"rookies": [tag], "breakouts": [], "elites": [], "prospects": []}


def test_stale_served_on_table_move_and_exactly_one_background_kick(monkeypatch):
    """(a) model_ts moves with a format last-good present: the stale
    payload returns immediately (the compute is still blocked when the
    call returns) and repeat calls in the stale window kick only ONE
    background recompute."""
    _pin_table(monkeypatch, 1000.0)
    appmod._indicators_store(FMT, 1000.0, _payload("stale"))

    started = threading.Event()
    release = threading.Event()
    entries = []

    def blocking_compute(league_type, league_size, season):
        entries.append((league_type, league_size, season))
        started.set()
        release.wait(timeout=10)
        return _payload("fresh")

    monkeypatch.setattr(appmod, "_compute_player_indicators", blocking_compute)
    _pin_table(monkeypatch, 2000.0)  # values refreshed

    try:
        got = appmod._get_player_indicators_cached(*FMT)
        assert got == _payload("stale")  # served stale, did not wait
        assert started.wait(timeout=5), "background recompute never kicked"
        # Second call in the stale window: still stale, no second kick.
        got2 = appmod._get_player_indicators_cached(*FMT)
        assert got2 == _payload("stale")
        assert entries == [FMT]  # singleflight: exactly one compute running
    finally:
        release.set()
    assert _wait_for(
        lambda: appmod._PLAYER_INDICATORS_LAST_GOOD[FMT][2] == _payload("fresh"))


def test_background_recompute_swaps_fresh_result_in(monkeypatch):
    """(d) After the background recompute lands, subsequent calls serve
    the fresh payload (stamped with the new table ts)."""
    _pin_table(monkeypatch, 1000.0)
    appmod._indicators_store(FMT, 1000.0, _payload("stale"))
    monkeypatch.setattr(appmod, "_compute_player_indicators",
                        lambda *a: _payload("fresh"))
    _pin_table(monkeypatch, 2000.0)

    assert appmod._get_player_indicators_cached(*FMT) == _payload("stale")
    assert _wait_for(
        lambda: appmod._PLAYER_INDICATORS_LAST_GOOD.get(FMT, (None,) * 3)[2]
        == _payload("fresh"))
    assert appmod._PLAYER_INDICATORS_LAST_GOOD[FMT][0] == 2000.0
    assert appmod._get_player_indicators_cached(*FMT) == _payload("fresh")


def test_other_format_never_gets_this_formats_last_good(monkeypatch):
    """(b) A different league_type, league_size or season has no
    last-good of its own: it computes synchronously and gets ITS result,
    never the seeded format's stale payload."""
    _pin_table(monkeypatch, 1000.0)
    appmod._indicators_store(FMT, 1000.0, _payload("oneqb-10-2026"))
    _pin_table(monkeypatch, 2000.0)  # table moved: FMT itself would go stale

    calls = []

    def compute(league_type, league_size, season):
        calls.append((league_type, league_size, season))
        return _payload(f"fresh-{league_type}-{league_size}-{season}")

    monkeypatch.setattr(appmod, "_compute_player_indicators", compute)

    for fmt in (("sf", 10, 2026), ("1qb", 12, 2026), ("1qb", 10, 2025)):
        got = appmod._get_player_indicators_cached(*fmt)
        assert got == _payload(f"fresh-{fmt[0]}-{fmt[1]}-{fmt[2]}")
    assert calls == [("sf", 10, 2026), ("1qb", 12, 2026), ("1qb", 10, 2025)]
    # The seeded format's last-good is untouched by the other formats.
    assert appmod._PLAYER_INDICATORS_LAST_GOOD[FMT][2] == _payload("oneqb-10-2026")


def test_cold_start_computes_synchronously_once(monkeypatch):
    """(c) No last-good anywhere for the format: the first call computes
    synchronously; the second is a fresh cache hit with no recompute."""
    _pin_table(monkeypatch, 1000.0)
    calls = []

    def compute(league_type, league_size, season):
        calls.append((league_type, league_size, season))
        return _payload("fresh")

    monkeypatch.setattr(appmod, "_compute_player_indicators", compute)

    assert appmod._get_player_indicators_cached(*FMT) == _payload("fresh")
    assert calls == [FMT]
    assert appmod._get_player_indicators_cached(*FMT) == _payload("fresh")
    assert calls == [FMT]  # still one: second call was a fresh hit


def test_failed_background_recompute_backs_off(monkeypatch):
    """A failed background recompute records the failure and the 30s
    backoff stops every stale-window request re-kicking it; the stale
    payload keeps serving throughout."""
    _pin_table(monkeypatch, 1000.0)
    appmod._indicators_store(FMT, 1000.0, _payload("stale"))
    attempts = []

    def boom(league_type, league_size, season):
        attempts.append((league_type, league_size, season))
        raise RuntimeError("db down")

    monkeypatch.setattr(appmod, "_compute_player_indicators", boom)
    _pin_table(monkeypatch, 2000.0)

    assert appmod._get_player_indicators_cached(*FMT) == _payload("stale")
    assert _wait_for(
        lambda: appmod._INDICATORS_REBUILD_STATE.get(FMT, {}).get("last_fail", 0) > 0)
    assert _wait_for(
        lambda: not appmod._INDICATORS_REBUILD_STATE[FMT]["inflight"])
    # Still inside the backoff window: stale served, no new attempt.
    assert appmod._get_player_indicators_cached(*FMT) == _payload("stale")
    assert attempts == [FMT]


def test_route_serves_accessor_payload(monkeypatch):
    """The route returns the accessor's payload for the requested format."""
    _pin_table(monkeypatch, 1000.0)
    monkeypatch.setattr(appmod, "get_nfl_state", lambda: {"season": 2026})
    monkeypatch.setattr(appmod, "_compute_player_indicators",
                        lambda *a: _payload("routed"))
    client = appmod.app.test_client()
    resp = client.get("/api/player-indicators?league_type=1qb&league_size=10")
    assert resp.status_code == 200
    assert resp.get_json() == _payload("routed")
