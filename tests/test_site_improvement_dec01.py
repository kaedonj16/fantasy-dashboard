"""Source-level pins for the 2026-12-01 site-improvement fixes.

Three finds, one PR:
- The FAQ's flat "read-only / never modifies your league" claim was false
  once Autopilot shipped (real ESPN lineup writes, PRO + pilot). The
  answer is now scoped: read-only by default, Autopilot is the opt-in
  exception. Autopilot also gets its first public mentions: one
  pilot-framed line on /pricing and one /faq entry.
- /support's social pills used emoji glyphs, against the house
  no-emoji-in-UI rule; they now use the same brand-icon images /contact
  uses. No public info page may carry UI emojis.
- /metrics was 6-9x slower than sibling boards: its builder (and the
  /api/advanced-metrics/seasons endpoint) ran two uncached availability
  scans of the big metrics tables on every request. The lookups are now
  day-cached like the module's other read-path caches. The page shell
  also lagged the sibling boards: bare title, boilerplate meta, no H1,
  absent from the sitemap.

Source-level contracts (plus cache unit tests) so they run in the
lightweight CI job; rendered-page pins live in
test_site_improvement_dec01_pages.py.
"""
import contextlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = (ROOT / "routes" / "public_bp.py").read_text(encoding="utf-8")
BILLING = (ROOT / "routes" / "billing_bp.py").read_text(encoding="utf-8")
LEAGUE_PAGES = (ROOT / "routes" / "league_pages_bp.py").read_text(encoding="utf-8")
AM_PAGE = (ROOT / "dashboard_services" / "pages" / "advanced_metrics_page.py").read_text(encoding="utf-8")

_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u25B6]")


# ── Item 1: Autopilot copy ────────────────────────────────────────────────────

def test_faq_read_only_claim_is_scoped_to_default():
    # The old flat denial is gone.
    assert "No. The dashboard is read-only. It just reads public data" not in PUBLIC
    # The scoped truth: read-only by default, Autopilot the opt-in exception.
    assert "By default, no. The dashboard is read-only" in PUBLIC
    assert "The one exception is Autopilot" in PUBLIC
    assert "an opt-in PRO feature for ESPN leagues" in PUBLIC
    assert "rolling out to pilot" not in PUBLIC
    assert "(Off, Approve, or Auto)" in PUBLIC
    assert "kill switch and protected players" in PUBLIC
    assert "nothing in your league is ever changed" in PUBLIC


def test_faq_has_autopilot_entry():
    assert '"What is Autopilot?"' in PUBLIC
    assert "sets your ESPN lineup for you" in PUBLIC
    assert "start/sit scores" in PUBLIC
    assert "You control each league separately" in PUBLIC
    assert "works waiver pickups for bye and" in PUBLIC
    assert "available to all PRO" in PUBLIC
    assert "rolling out to pilot" not in PUBLIC


def test_pricing_has_autopilot_line():
    assert "<h3>Autopilot</h3>" in BILLING
    assert "Autopilot (pilot)" not in BILLING
    assert "sets your ESPN lineup for you" in BILLING
    assert "works waiver pickups for bye and injury coverage gaps" in BILLING
    assert "included with PRO for ESPN leagues" in BILLING
    assert "currently rolling out to pilot leagues" not in BILLING


# ── Item 3: no emojis on the public info pages ────────────────────────────────

def test_public_pages_have_no_ui_emojis():
    assert not _EMOJI.search(PUBLIC), "emoji found in routes/public_bp.py"
    assert not _EMOJI.search(BILLING), "emoji found in routes/billing_bp.py"


def test_support_social_pills_use_brand_icons_like_contact():
    for img in ("youtube-brands-solid.png", "twitch-brands-solid.png",
                "x-twitter-brands-solid.png"):
        assert img in PUBLIC
    # The pills link where they always linked.
    assert "https://youtube.com/@hoodiekj" in PUBLIC
    assert "https://twitch.tv/hoodiekj1" in PUBLIC
    assert "https://x.com/brfantasyhq" in PUBLIC
    assert "hoodiekj16" not in PUBLIC
    assert "https://x.com/hoodiekj" not in PUBLIC


# ── Item 2: /metrics shell parity ─────────────────────────────────────────────

def test_metrics_route_passes_dated_title_and_description():
    assert 'f"Advanced Metrics {_season_year} | BR Fantasy"' in LEAGUE_PAGES
    assert "Advanced fantasy football metrics updated {_as_of}" in LEAGUE_PAGES


def test_metrics_page_has_an_h1():
    assert '<h1 class="am-cmd-title">Advanced Metrics</h1>' in AM_PAGE
    assert '<div class="am-cmd-title">Advanced Metrics</div>' not in AM_PAGE


def test_metrics_is_in_the_sitemap():
    assert '("/metrics", "0.8", "weekly")' in PUBLIC


# ── Item 2: availability lookups are day-cached ───────────────────────────────

class _FakeConn:
    def __init__(self, rows, counter):
        self._rows = rows
        self._counter = counter

    def execute(self, sql):
        self._counter["n"] += 1
        return self

    def fetchall(self):
        return self._rows


def _patch_conn(monkeypatch, metrics, rows, counter):
    @contextlib.contextmanager
    def conn():
        yield _FakeConn(rows, counter)

    monkeypatch.setattr(metrics, "get_conn", conn)


def test_available_seasons_queries_once_per_day(monkeypatch):
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    counter = {"n": 0}
    _patch_conn(monkeypatch, metrics, [{"season": 2026}, {"season": 2025}], counter)
    try:
        assert metrics.get_available_seasons() == [2026, 2025]
        assert metrics.get_available_seasons() == [2026, 2025]
        assert counter["n"] == 1
        # The cron-rebuild hook drops the cache so fresh data is served.
        metrics.clear_daily_caches()
        assert metrics.get_available_seasons() == [2026, 2025]
        assert counter["n"] == 2
    finally:
        metrics._AVAILABILITY_CACHE.clear()


def test_available_weeks_queries_once_per_day(monkeypatch):
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    counter = {"n": 0}
    rows = [{"season": 2026, "week": 1}, {"season": 2026, "week": 2}]
    _patch_conn(monkeypatch, metrics, rows, counter)
    try:
        assert metrics.get_available_weeks_by_season() == {"2026": [1, 2]}
        assert metrics.get_available_weeks_by_season() == {"2026": [1, 2]}
        assert counter["n"] == 1
    finally:
        metrics._AVAILABILITY_CACHE.clear()


def test_availability_empty_results_are_not_cached(monkeypatch):
    # A transient empty state (mid-rebuild) must not be locked in all day.
    import data_building.advanced_metrics as metrics

    metrics._AVAILABILITY_CACHE.clear()
    counter = {"n": 0}
    _patch_conn(monkeypatch, metrics, [], counter)
    try:
        assert metrics.get_available_seasons() == []
        assert metrics.get_available_seasons() == []
        assert counter["n"] == 2
    finally:
        metrics._AVAILABILITY_CACHE.clear()
