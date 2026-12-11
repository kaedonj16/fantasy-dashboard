"""Pins for the 2026-12-11 site-improvement fixes (three finds, one PR).

- The guides added for search/AdSense traffic funneled readers only to
  other guides: no in-article path into a live tool, board, or the
  trial. Every guide article now closes with ONE shared CTA block (the
  uniformity rule): the guide's paired tool/board, paired once in the
  guide metadata (GUIDE_TOOL_LINKS), plus the standing trial line.
- /metrics cold first hit: the Dec 1 availability day-cache is
  in-process, so the first request on a fresh worker still paid the
  multi-second table scan (3.21s on Dec 8, 3.71s on Dec 11, vs ~0.6s
  warm). Computed availability is now also persisted, date-stamped, in
  the shared app_state table; a cold worker reads that primary-key
  lookup instead of scanning, a new day never serves yesterday's
  persisted value, and clear_daily_caches() drops the persisted rows so
  a rebuild is picked up on the next cold read.
- /trade's redraft explainer claimed "Age is a strength, not a
  liability." Redraft values carry no age term at all (the redraft
  prior is this-season market value), so age is neither a strength nor
  a discount there. The line now says the true thing.
"""
import contextlib
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = (ROOT / "routes" / "public_bp.py").read_text(encoding="utf-8")
TRADE = (ROOT / "routes" / "trade_bp.py").read_text(encoding="utf-8")


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


# ── Fix 1: guide CTA pairings live in the guide metadata ────────────────────

def test_every_guide_has_a_tool_pairing():
    from routes.guides_content import GUIDE_ORDER, guide_tool_link

    for slug in GUIDE_ORDER:
        href, label = guide_tool_link(slug)
        assert href.startswith("/"), slug
        assert label, slug


def test_guide_pairings_match_the_article():
    from routes.guides_content import guide_tool_link

    assert guide_tool_link("fantasy-playoff-checklist") == (
        "/rankings/rest-of-season", "rest-of-season rankings")
    assert guide_tool_link("panic-meter-week-9")[0] == "/rankings/rest-of-season"
    assert guide_tool_link("dynasty-outlook-chase-st-brown-lamb")[0] == (
        "/dynasty-trade-value-chart")
    assert guide_tool_link("usage-over-box-score")[0] == "/metrics"
    assert guide_tool_link("reading-advanced-metrics")[0] == "/metrics"
    assert guide_tool_link("using-the-trade-calculator")[0] == "/trade"


def test_guide_template_renders_the_shared_cta_block():
    # One shared block in the article template, fed by the metadata
    # pairing, never a per-article hardcoded link.
    assert "guide_tool_link(slug)" in PUBLIC
    assert 'class="guide-cta"' in PUBLIC
    assert ".guide-cta{" in PUBLIC


# ── Fix 1: rendered guides carry the CTA + trial link ───────────────────────

def test_playoff_checklist_renders_cta_and_trial(offline_client):
    html = _html(offline_client, "/guides/fantasy-playoff-checklist")
    assert html.count('class="guide-cta"') == 1
    assert 'href="/rankings/rest-of-season"' in html
    assert 'href="/pro-trial/start"' in html
    assert "Try PRO free for 7 days" in html
    assert "no card required" in html


def test_dynasty_guide_renders_its_own_pairing(offline_client):
    html = _html(offline_client, "/guides/dynasty-trade-value")
    assert html.count('class="guide-cta"') == 1
    assert 'href="/dynasty-trade-value-chart"' in html
    assert 'href="/pro-trial/start"' in html


def test_metrics_guide_renders_its_own_pairing(offline_client):
    html = _html(offline_client, "/guides/usage-over-box-score")
    assert html.count('class="guide-cta"') == 1
    assert 'href="/metrics"' in html


# ── Fix 3: /trade redraft age line ──────────────────────────────────────────

def test_redraft_age_line_is_accurate():
    assert "Age is a strength, not a liability" not in TRADE
    assert "Age is not the discount it is in dynasty" in TRADE
    assert "priced on what he produces now" in TRADE


# ── Fix 2: persisted availability layer ─────────────────────────────────────

class _StatefulConn:
    """Fake conn serving both the availability scans (counted) and the
    app_state persisted layer (an in-memory dict)."""

    def __init__(self, scan_rows, store, counter):
        self._scan_rows = scan_rows
        self._store = store
        self._counter = counter
        self._pending = None

    def execute(self, sql, params=None):
        upper = sql.upper()
        if "APP_STATE" in upper:
            if upper.strip().startswith("SELECT"):
                self._pending = self._store.get(params[0])
            elif "INSERT" in upper:
                self._store[params[0]] = params[1]
            elif "DELETE" in upper:
                for key in params:
                    self._store.pop(key, None)
            return self
        self._counter["n"] += 1
        return self

    def fetchall(self):
        return self._scan_rows

    def fetchone(self):
        if self._pending is None:
            return None
        return {"value": self._pending}

    def commit(self):
        pass


def _patch_stateful_conn(monkeypatch, metrics, scan_rows, store, counter):
    @contextlib.contextmanager
    def conn():
        yield _StatefulConn(scan_rows, store, counter)

    monkeypatch.setattr(metrics, "get_conn", conn)


def _seed(store, key, value, day):
    store["metrics_availability:" + key] = json.dumps(
        {"date": day.isoformat(), "value": value})


def test_cold_worker_reads_persisted_seasons_without_scanning(monkeypatch):
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    store, counter = {}, {"n": 0}
    _seed(store, "seasons", [2026, 2025], date.today())
    _patch_stateful_conn(monkeypatch, metrics, [{"season": 1999}], store, counter)
    try:
        assert metrics.get_available_seasons() == [2026, 2025]
        assert counter["n"] == 0
    finally:
        metrics._AVAILABILITY_CACHE.clear()


def test_scan_result_is_persisted_for_the_next_cold_worker(monkeypatch):
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    store, counter = {}, {"n": 0}
    rows = [{"season": 2026}, {"season": 2025}]
    _patch_stateful_conn(monkeypatch, metrics, rows, store, counter)
    try:
        assert metrics.get_available_seasons() == [2026, 2025]
        assert counter["n"] == 1
        payload = json.loads(store["metrics_availability:seasons"])
        assert payload["date"] == date.today().isoformat()
        assert payload["value"] == [2026, 2025]
        # A fresh worker (empty in-process cache) reuses the persisted
        # value instead of scanning again.
        metrics._AVAILABILITY_CACHE.clear()
        assert metrics.get_available_seasons() == [2026, 2025]
        assert counter["n"] == 1
    finally:
        metrics._AVAILABILITY_CACHE.clear()


def test_stale_day_persisted_value_is_never_served(monkeypatch):
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    store, counter = {}, {"n": 0}
    _seed(store, "seasons", [1900], date.today() - timedelta(days=1))
    _patch_stateful_conn(monkeypatch, metrics, [{"season": 2026}], store, counter)
    try:
        assert metrics.get_available_seasons() == [2026]
        assert counter["n"] == 1
    finally:
        metrics._AVAILABILITY_CACHE.clear()


def test_clear_daily_caches_drops_persisted_availability(monkeypatch):
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    store, counter = {}, {"n": 0}
    _patch_stateful_conn(monkeypatch, metrics, [{"season": 2026}], store, counter)
    try:
        assert metrics.get_available_seasons() == [2026]
        assert "metrics_availability:seasons" in store
        metrics.clear_daily_caches()
        assert "metrics_availability:seasons" not in store
        # The next read rescans (and re-persists) rather than serving
        # the pre-rebuild value.
        assert metrics.get_available_seasons() == [2026]
        assert counter["n"] == 2
    finally:
        metrics._AVAILABILITY_CACHE.clear()


def test_persisted_weeks_round_trip(monkeypatch):
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    store, counter = {}, {"n": 0}
    _seed(store, "weeks_by_season", {"2026": [1, 2]}, date.today())
    rows = [{"season": 1999, "week": 9}]
    _patch_stateful_conn(monkeypatch, metrics, rows, store, counter)
    try:
        assert metrics.get_available_weeks_by_season() == {"2026": [1, 2]}
        assert counter["n"] == 0
    finally:
        metrics._AVAILABILITY_CACHE.clear()
