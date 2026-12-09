"""Cold-load guard for /api/waiver-candidates (2026-12-09).

Production evidence: a cold pipeline build for a real league measured
12-28s, while the result cache only held a payload for 300s and the
Waivers page aborted the fetch at 20s. Nearly every real visit was
therefore a cold build that the page gave up on, and Best moves showed
"Unable to load waiver data." These pins keep the two bounds on the
right side of the measured build time.
"""
import time
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]


def test_result_cache_ttl_covers_cold_builds():
    import routes.waiver_bp as waiver
    # An hour: repeat visits inside it are warm, and the cache key (not
    # the TTL) is what invalidates on roster/delta/value changes.
    assert waiver._WAIVER_CANDIDATES_CACHE_TTL >= 1800.0


def test_cache_hit_survives_past_the_old_300s_ttl():
    import routes.waiver_bp as waiver
    key = ("sleeper", "L-cold", 2026, "this_week", "", "1")
    waiver._WAIVER_CANDIDATES_CACHE[key] = (
        time.monotonic() - 900.0, {"candidates": [], "ok": True})
    try:
        hit = waiver._waiver_candidates_cache_get(key)
        assert hit is not None and hit["ok"] is True
    finally:
        waiver._WAIVER_CANDIDATES_CACHE.pop(key, None)


def test_page_fetch_bound_exceeds_measured_cold_build():
    page = (ROOT / "dashboard_services" / "pages" / "waivers_page.py"
            ).read_text(encoding="utf-8")
    # The candidates load (wvLoadCandidates) waits 45s before aborting
    # and 50s before the DOM failsafe forces the error state.
    assert "}}, 45000);" in page
    assert "}}, 50000);" in page
