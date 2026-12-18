#!/usr/bin/env python3
"""Timing harness: cold on-demand modal build vs precomputed-bundle serve.

For each sample player, against the real Flask app in-process:
  1. cold   -- clear the payload cache AND the bundle store, time the
               slim+deferred (no-league) request: today's on-demand build.
  2. served -- clear ONLY the per-process payload cache (simulating a
               worker recycle / sibling worker: the shared bundle store
               survives), time the same request: the precompute read.

The background precompute kick is stubbed out so a pass cannot pollute
the measurements. Numbers are local-machine only; production timings
differ. Usage: python scripts/measure_player_precompute.py [pid ...]
"""
import sys
import time

sys.path.insert(0, ".")

import app as appmod  # noqa: E402
from dashboard_services import player_precompute as pc  # noqa: E402

appmod._kick_player_precompute = lambda *a, **k: None  # isolate timings
client = appmod.app.test_client()

DEFAULT_SAMPLE = ["4046", "6794", "4018"]


def _timed(url):
    t0 = time.perf_counter()
    resp = client.get(url)
    dt = time.perf_counter() - t0
    return dt, resp.status_code, len(resp.get_data() or b"")


def main():
    sample = sys.argv[1:] or DEFAULT_SAMPLE
    print(f"{'player':<10} {'cold build':>12} {'bundle serve':>13}  codes")
    for pid in sample:
        url = (f"/api/player-details/{pid}?slim=1&deferred=1&season=2026"
               "&league_type=1qb&league_size=10")
        appmod._PLAYER_DETAILS_CACHE.clear()
        pc._LOCAL.clear()
        cold_dt, cold_code, cold_bytes = _timed(url)
        appmod._PLAYER_DETAILS_CACHE.clear()  # bundle store survives
        hot_dt, hot_code, hot_bytes = _timed(url)
        print(f"{pid:<10} {cold_dt:>11.3f}s {hot_dt:>12.3f}s  "
              f"cold={cold_code}/{cold_bytes}B served={hot_code}/{hot_bytes}B")


if __name__ == "__main__":
    main()
