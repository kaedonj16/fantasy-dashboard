"""ScoreZone play-by-play fast path (2026-12-03).

Three legs, each pinned here:

  * The store-poll cron (scripts/scorezone_poll.py) loops poll_once()
    inside its minute while games are live instead of one poll per tick,
    exits by its run budget, stays at one poll on idle runs, and never
    stacks a second poll behind an overrunning one. Driven by a fake
    clock/sleep injected into the script module -- no real waiting, and
    every timestamp is relative to the fake clock's start.
  * The league collect cache and the user aggregate cache expire after
    the short live TTL (~10s) when the payload has a game in progress,
    and keep the 60s TTL otherwise (app.py _rz_collect_ttl_for /
    _rz_user_ttl_for, applied in _rz_collect_build / _rz_user_build).
  * The client's live poll interval is 8s (static/scorezone.js
    _pollInterval), with the pre-game branches unchanged.
"""
from __future__ import annotations

import importlib.util
import re
import time
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]


# ── Leg 1: the cron loop ─────────────────────────────────────────────────────

def _load_poll_module():
    path = ROOT / "scripts" / "scorezone_poll.py"
    spec = importlib.util.spec_from_file_location("scorezone_poll_fastpath", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeClock:
    """Monotonic clock advanced only by sleep() or explicit advance()."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture()
def poll_mod(monkeypatch):
    mod = _load_poll_module()
    clock = _FakeClock()
    monkeypatch.setattr(mod, "_clock", clock.time)
    monkeypatch.setattr(mod, "_sleep", clock.sleep)
    return mod, clock


def test_cron_loop_polls_repeatedly_and_exits_by_deadline(poll_mod):
    mod, clock = poll_mod
    calls = []

    def fake_poll():
        calls.append(clock.now)
        return {"games": 3, "plays": 40}

    stats, polls = mod.run_poll_loop(fake_poll)
    assert polls > 1, "a live run must poll more than once per cron tick"
    assert polls == len(calls)
    # Polls are spaced by the interval and the last one starts inside the
    # budget: the run is done before the next minute's tick.
    assert calls[0] == 0.0
    assert all(b - a == mod.POLL_INTERVAL_S for a, b in zip(calls, calls[1:]))
    assert calls[-1] + mod.POLL_INTERVAL_S > mod.RUN_BUDGET_S
    assert calls[-1] < mod.RUN_BUDGET_S
    assert stats == {"games": 3, "plays": 40}


def test_cron_loop_idle_run_is_a_single_poll(poll_mod):
    mod, clock = poll_mod
    calls = []

    def fake_poll():
        calls.append(1)
        return {"games": 0, "plays": 0}

    _stats, polls = mod.run_poll_loop(fake_poll)
    assert polls == 1
    assert clock.sleeps == [], "an idle run must not sit out the budget"


def test_cron_loop_never_stacks_behind_an_overrunning_poll(poll_mod):
    mod, clock = poll_mod
    calls = []

    def slow_poll():
        calls.append(1)
        clock.advance(mod.RUN_BUDGET_S + 30)  # one poll eats the whole run
        return {"games": 2, "plays": 9}

    _stats, polls = mod.run_poll_loop(slow_poll)
    assert polls == 1, "an overrunning poll ends the run; no second poll stacks"


def test_cron_loop_propagates_poll_errors(poll_mod):
    mod, _clock = poll_mod

    def boom():
        raise RuntimeError("upstream exploded")

    with pytest.raises(RuntimeError):
        mod.run_poll_loop(boom)


# ── Leg 2: live-aware collect TTLs ───────────────────────────────────────────

_LIVE_PAYLOAD = {
    "games": {"20261203_BUF@KC": {"status": "live", "game_code": "1"}},
    "player_info": {},
}
_FINAL_PAYLOAD = {
    "games": {"20261203_BUF@KC": {"status": "final", "game_code": "2"}},
    "player_info": {"p1": {"game_code": "2"}},
}
_PREGAME_PAYLOAD = {"games": {}, "player_info": {"p1": {"game_code": "0"}}}


@pytest.fixture()
def app_mod(monkeypatch):
    import app

    monkeypatch.setattr(app, "_RZ_COLLECT_CACHE", {})
    monkeypatch.setattr(app, "_RZ_COLLECT_INFLIGHT", {})
    monkeypatch.setattr(app, "_RZ_USER_CACHE", {})
    monkeypatch.setattr(app, "_RZ_USER_INFLIGHT", {})
    return app


def test_live_detection_matches_client_any_live(app_mod):
    assert app_mod._rz_payload_has_live_game(_LIVE_PAYLOAD)
    assert app_mod._rz_payload_has_live_game(
        {"games": {}, "player_info": {"p1": {"game_code": "1"}}}
    ), "player_info game_code is the fallback authority"
    assert app_mod._rz_payload_has_live_game(
        {"games": {"g": {"status": "halftime", "game_code": ""}}}
    )
    assert not app_mod._rz_payload_has_live_game(_FINAL_PAYLOAD)
    assert not app_mod._rz_payload_has_live_game(_PREGAME_PAYLOAD)
    assert not app_mod._rz_payload_has_live_game({})
    assert not app_mod._rz_payload_has_live_game(None)


def test_collect_ttl_is_short_live_and_60s_otherwise(app_mod):
    assert app_mod._RZ_COLLECT_LIVE_TTL == 10.0
    assert app_mod._RZ_USER_LIVE_TTL == 10.0
    assert app_mod._rz_collect_ttl_for(_LIVE_PAYLOAD) == 10.0
    assert app_mod._rz_collect_ttl_for(_FINAL_PAYLOAD) == 60.0
    assert app_mod._rz_user_ttl_for(_LIVE_PAYLOAD) == 10.0
    assert app_mod._rz_user_ttl_for(_FINAL_PAYLOAD) == 60.0
    assert app_mod._RZ_COLLECT_TTL == 60.0
    assert app_mod._RZ_USER_TTL == 60.0


def test_collect_build_caches_live_payload_under_the_short_ttl(app_mod, monkeypatch):
    monkeypatch.setattr(app_mod, "_scorezone_collect", lambda *a: dict(_LIVE_PAYLOAD))
    before = time.time()
    app_mod._rz_collect_build(("sleeper", 2026, "L1", 14), "sleeper", "L1", 2026, 14)
    (expires, _etag, _at, _d), = app_mod._RZ_COLLECT_CACHE.values()
    assert 0 < expires - before <= 11, "live collect must expire on the live TTL"


def test_collect_build_caches_nonlive_payload_under_60s(app_mod, monkeypatch):
    monkeypatch.setattr(app_mod, "_scorezone_collect", lambda *a: dict(_FINAL_PAYLOAD))
    before = time.time()
    app_mod._rz_collect_build(("sleeper", 2026, "L1", 14), "sleeper", "L1", 2026, 14)
    (expires, _etag, _at, _d), = app_mod._RZ_COLLECT_CACHE.values()
    assert 55 < expires - before <= 61, "non-live collect keeps the 60s TTL"


def test_user_build_caches_live_payload_under_the_short_ttl(app_mod, monkeypatch):
    monkeypatch.setattr(app_mod, "_scorezone_fetch_user", lambda *a: dict(_LIVE_PAYLOAD))
    before = time.time()
    app_mod._rz_user_build(("acct:1", "sleeper", 2026, "L1", 14), "sleeper", "L1", 2026, 14)
    (expires, _etag, _d), = app_mod._RZ_USER_CACHE.values()
    assert 0 < expires - before <= 11, "live user aggregate must expire on the live TTL"


def test_live_collect_rebuilds_after_the_short_ttl_not_60s(app_mod, monkeypatch):
    # Behavioural: with the live TTL shrunk, a live entry rebuilds once it
    # lapses; a non-live entry built at the same moment does not.
    monkeypatch.setattr(app_mod, "_RZ_COLLECT_LIVE_TTL", 0.05)
    calls = []

    def fake_collect(platform, league_id, season, week):
        calls.append(league_id)
        return dict(_LIVE_PAYLOAD if league_id == "LIVE" else _FINAL_PAYLOAD)

    monkeypatch.setattr(app_mod, "_scorezone_collect", fake_collect)
    app_mod._rz_cached_collect("sleeper", "LIVE", 2026, 14)
    app_mod._rz_cached_collect("sleeper", "DONE", 2026, 14)
    time.sleep(0.08)
    app_mod._rz_cached_collect("sleeper", "LIVE", 2026, 14)
    app_mod._rz_cached_collect("sleeper", "DONE", 2026, 14)
    assert calls.count("LIVE") == 2, "live collect should rebuild after its short TTL"
    assert calls.count("DONE") == 1, "non-live collect should still be cached at 60s"


# ── Leg 3: the client's live poll interval ───────────────────────────────────

def test_frontend_live_poll_interval_is_8s():
    src = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
    m = re.search(r"function _pollInterval\(\) \{(.*?)\n  \}", src, re.S)
    assert m, "_pollInterval not found in scorezone.js"
    body = m.group(1)
    assert "if (_anyLive()) return 8;" in body
    # The pre-game branches are unchanged.
    assert "if (minsUntil < 30) return 60;" in body
    assert "if (minsUntil < 120) return 180;" in body
    assert "return 300;" in body
