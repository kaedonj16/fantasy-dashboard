"""Trade-count surfacing (2026-10-29): the live trade total as quiet
metadata in four places, per Kaedon's approved legit mock.

1. Trade Database: header subtitle total (lazy-filled from /api/trade-count)
   plus a results summary line above the grid that follows the filters.
2. Trade Calculator: a muted "Values calibrated from" line under the title,
   server-rendered from the shared count cache (the client lazy fetch
   still refreshes it and the tooltip's #tradeCount after load).
3. Trade Intelligence: subtitle leads with the live dynasty trade count
   (/api/trade-count?format=dynasty&season=<year>).
4. Guest homepage proof strip (2026-12-05): a single stat directly
   under the hero card, the same rounded "<count>+" label plus "real
   trades analyzed", guests only. The strip is dropped entirely when
   the count is unavailable (the helper returns None), and signed-in
   users never see it. The shared label helper (floored to the nearest
   10,000) and its flooring are pinned below.

No count is hardcoded in page copy. The calculator's and the hero's
numbers are read at render time from the same 1h cache the count endpoint
serves, so a render costs no COUNT(*) of its own unless the cache is
cold, exactly like the endpoint's first hit of the hour.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRADE_BP_SRC = (ROOT / "routes" / "trade_bp.py").read_text(encoding="utf-8")
CALC_PAGE_SRC = (
    ROOT / "dashboard_services" / "pages" / "trade_calculator_page.py"
).read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
TI_PAGE_SRC = (
    ROOT / "dashboard_services" / "pages" / "trade_intel_page.py"
).read_text(encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
DASH_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
LITE_CSS = (ROOT / "static" / "landing_lite.css").read_text(encoding="utf-8")


# ── /api/trade-count endpoint ────────────────────────────────────────────────

class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql, params=()):
        self._conn.queries.append((sql, tuple(params)))

    def fetchone(self):
        sql, params = self._conn.queries[-1]
        if "trade_intel_leagues" in sql:
            return {"n": self._conn.dynasty_counts[params[0]]}
        return {"n": self._conn.total_count}


class _FakeConn:
    def __init__(self, total_count=111, dynasty_counts=None):
        self.total_count = total_count
        self.dynasty_counts = dynasty_counts or {}
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self)


@pytest.fixture()
def trade_count_client(monkeypatch):
    from flask import Flask

    import dashboard_services.db as db_module
    from routes import misc_api_bp as misc_mod

    conn = _FakeConn(total_count=111, dynasty_counts={2026: 55, 2025: 44})
    monkeypatch.setattr(db_module, "get_conn", lambda *a, **k: conn)
    misc_mod._TRADE_COUNT_CACHE.clear()
    app = Flask(__name__)
    app.register_blueprint(misc_mod.misc_api_bp)
    return app.test_client(), conn, misc_mod


def test_trade_count_default_unchanged(trade_count_client):
    client, conn, _ = trade_count_client
    resp = client.get("/api/trade-count")
    assert resp.status_code == 200
    assert resp.get_json() == {"count": 111}
    (sql, params), = conn.queries
    assert "JOIN" not in sql.upper()
    assert params == ()


def test_trade_count_dynasty_season(trade_count_client):
    client, conn, _ = trade_count_client
    resp = client.get("/api/trade-count?format=dynasty&season=2026")
    assert resp.status_code == 200
    assert resp.get_json() == {"count": 55}
    (sql, params), = conn.queries
    assert "trade_intel_leagues" in sql
    assert "league_type = 2" in sql
    assert params == (2026,)


def test_trade_count_cache_keyed_by_format_and_season(trade_count_client):
    client, conn, misc_mod = trade_count_client
    client.get("/api/trade-count")
    client.get("/api/trade-count?format=dynasty&season=2026")
    assert set(misc_mod._TRADE_COUNT_CACHE) == {"v1", "dynasty:2026"}
    assert len(conn.queries) == 2
    # Cached: the same dynasty+season request must not query again.
    assert client.get("/api/trade-count?format=dynasty&season=2026").get_json() == {"count": 55}
    assert len(conn.queries) == 2
    # A different season is a different cache entry and a new query.
    assert client.get("/api/trade-count?format=dynasty&season=2025").get_json() == {"count": 44}
    assert len(conn.queries) == 3
    assert "dynasty:2025" in misc_mod._TRADE_COUNT_CACHE


def test_trade_count_dynasty_without_season_uses_default(trade_count_client):
    client, conn, _ = trade_count_client
    resp = client.get("/api/trade-count?format=dynasty")
    assert resp.get_json() == {"count": 111}
    (sql, _), = conn.queries
    assert "JOIN" not in sql.upper()


# ── Trade Database placements ────────────────────────────────────────────────

def test_tdb_subtitle_carries_lazy_count_span():
    assert "<span data-trade-count>…</span> real Sleeper trades indexed" in TRADE_BP_SRC
    # Filled client-side from the cached endpoint, never rendered server-side.
    assert "fetch('/api/trade-count')" in TRADE_BP_SRC
    assert "querySelectorAll('[data-trade-count]')" in TRADE_BP_SRC


def test_tdb_summary_line_above_grid_and_updates_from_pagination():
    assert '<div id="tdbSummary" class="tdb-summary"></div>' in TRADE_BP_SRC
    assert TRADE_BP_SRC.index('id="tdbSummary"') < TRADE_BP_SRC.index('id="tdbList"')
    assert ".tdb-summary {{ font-size: 13px; color: var(--text-muted);" in TRADE_BP_SRC
    assert "updateTDBSummary(paginationData.total_players)" in TRADE_BP_SRC
    for label in ("'All formats'", "'Dynasty'", "'Redraft'", "'Keeper'"):
        assert label in TRADE_BP_SRC
    for label in ("'All season'", "'Last 7 days'", "'Last 30 days'", "'Last 90 days'"):
        assert label in TRADE_BP_SRC
    assert "trades · ${{fmt}} · ${{rng}}" in TRADE_BP_SRC


# ── Trade Calculator placement ───────────────────────────────────────────────

def test_calculator_head_carries_calibrated_from_line():
    # The subtitle interpolates the server-rendered count span; the old
    # literal "…" placeholder span must never come back (on the league
    # trade page the client fill silently never ran, so the placeholder
    # was the final rendered state).
    assert "Values calibrated from {subtitle_count_html}real Sleeper trades" in CALC_PAGE_SRC
    assert '<span data-trade-count>{trade_count}</span>' in CALC_PAGE_SRC
    assert "<span data-trade-count>…</span>" not in CALC_PAGE_SRC
    assert "get_trade_count_total" in CALC_PAGE_SRC


def _calc_body(monkeypatch, total, **kwargs):
    import routes.misc_api_bp as misc_mod
    from dashboard_services.pages.trade_calculator_page import (
        build_trade_calculator_body,
    )

    monkeypatch.setattr(misc_mod, "get_trade_count_total", lambda: total)
    kwargs.setdefault("season", 2026)
    return build_trade_calculator_body(**kwargs)


def test_calculator_subtitle_server_renders_the_count_guest(monkeypatch):
    html = _calc_body(monkeypatch, 633080, league_id=None)
    assert (
        "Values calibrated from <span data-trade-count>633,080</span> "
        "real Sleeper trades" in html
    )
    assert "<span data-trade-count>…</span>" not in html
    assert '<strong id="tradeCount">633,080</strong>' in html


def test_calculator_subtitle_server_renders_the_count_league(monkeypatch):
    # The league-context variant is the page where the unfilled "…" was
    # observed live (/yahoo/2026/1307110/trade).
    html = _calc_body(
        monkeypatch, 633080, league_id="1307110", platform="yahoo"
    )
    assert (
        "Values calibrated from <span data-trade-count>633,080</span> "
        "real Sleeper trades" in html
    )
    assert "<span data-trade-count>…</span>" not in html


def test_calculator_subtitle_drops_the_number_when_count_unavailable(monkeypatch):
    html = _calc_body(monkeypatch, None, league_id="1307110", platform="yahoo")
    # Honest degradation: the sentence survives with no number and no
    # placeholder, in the subtitle and the tooltip alike.
    assert "Values calibrated from real Sleeper trades" in html
    assert "<span data-trade-count>" not in html
    assert "150,000+" not in html


def test_lazy_trade_count_fills_tooltip_and_data_spans():
    fn = APP_JS[APP_JS.index("function _lazyTradeCount()"):]
    fn = fn[: fn.index("\n  }\n") + len("\n  }\n")]
    # Tooltip behavior preserved.
    assert 'root.querySelector("#tradeCount")' in fn
    assert "if (el) el.textContent = label;" in fn
    # The same fetch now fills every [data-trade-count] span too.
    assert 'root.querySelectorAll("[data-trade-count]")' in fn
    assert "fills.forEach" in fn


# ── Trade Intelligence placement ─────────────────────────────────────────────

def test_ti_subtitle_leads_with_dynasty_count_span():
    assert (
        "From <span data-ti-dynasty-count>…</span> real dynasty trades."
        in TI_PAGE_SRC
    )
    assert "thousands of real dynasty trades" not in TI_PAGE_SRC


def test_ti_dynasty_count_filled_from_endpoint_with_page_season():
    assert "'/api/trade-count?format=dynasty&season=' + TI_SEASON" in TI_PAGE_SRC
    assert "querySelectorAll('[data-ti-dynasty-count]')" in TI_PAGE_SRC


def test_ti_body_renders_with_count_span():
    from dashboard_services.pages.trade_intel_page import build_trade_intel_body

    html = build_trade_intel_body(
        platform="sleeper", season=2026, league_id=None, has_premium=True
    )
    assert "<span data-ti-dynasty-count>…</span> real dynasty trades." in html
    assert "/api/trade-count?format=dynasty&season=" in html


# ── Guest homepage proof strip ───────────────────────────────────────────────

def _proof_strip_block() -> str:
    start = APP_PY.index('<section class="ld-proof-strip"')
    return APP_PY[APP_PY.index("{% if hero_trade_count", 0, start):APP_PY.index("{% endif %}", start)]


def test_proof_strip_sits_between_hero_and_main_row():
    hero = APP_PY.index('<section class="home-hero ld-hero">')
    strip = APP_PY.index('<section class="ld-proof-strip"')
    main_row = APP_PY.index('<div class="ld-main-row', strip)
    assert hero < strip < main_row


def test_proof_strip_uses_live_label_and_no_other_stat():
    block = _proof_strip_block()
    assert "not session.get('account_id')" in block
    assert "{{ hero_trade_count }}" in block
    assert "real trades analyzed" in block
    # One stat only: exactly one interpolated value, nothing hardcoded.
    assert block.count("{{") == 1
    assert "1,280" not in block
    assert "1280539" not in block


def test_proof_strip_css_in_both_sheets_without_pill_radius():
    for css in (DASH_CSS, LITE_CSS):
        assert ".ld-proof-strip {" in css
        assert ".ld-proof-value {" in css
        assert ".ld-proof-label {" in css
    proof_css = DASH_CSS[DASH_CSS.index(".ld-proof-strip {"):DASH_CSS.index(".ld-proof-label {")]
    assert "border-radius: 999px" not in proof_css
    # Professionalism pass (2026-12-11): the proof is a quiet hairline
    # row under the hero, not a second card.
    assert "margin-top: 18px" in proof_css
    assert "background: transparent" in proof_css
    assert "border-top: 1px solid var(--border)" in proof_css
    assert "box-shadow: none" in proof_css


def _render_form_body(hero_trade_count, signed_in=False):
    import app as app_module
    from flask import render_template_string, session

    with app_module.app.test_request_context("/"):
        if signed_in:
            session["account_id"] = 1
        return render_template_string(
            app_module.FORM_BODY,
            username="",
            viewed_season=2026,
            current_week=13,
            error=None,
            next_url="",
            recent_updates="",
            yahoo_enabled=True,
            espn_otp_enabled=True,
            landing_demo_json="{}",
            landing_bg_svg="",
            hero_trade_count=hero_trade_count,
        )


def test_proof_strip_renders_for_guest_with_live_label():
    html = _render_form_body("1,280,000+")
    assert '<section class="ld-proof-strip"' in html
    assert "1,280,000+" in html
    assert "real trades analyzed" in html
    assert html.index("ld-hero-card") < html.index("ld-proof-strip")
    assert html.index("ld-proof-strip") < html.index("ld-main-row")


def test_proof_strip_absent_when_count_unavailable():
    html = _render_form_body(None)
    assert "ld-proof-strip" not in html
    assert "real trades analyzed" not in html


def test_proof_strip_absent_for_signed_in_user():
    html = _render_form_body("1,280,000+", signed_in=True)
    assert "ld-proof-strip" not in html
    assert "real trades analyzed" not in html


# ── Hero count label helper ──

def test_hero_count_label_floors_to_nearest_10k(monkeypatch):
    import app as app_module
    import routes.misc_api_bp as misc_mod

    monkeypatch.setattr(misc_mod, "get_trade_count_total", lambda: 633080)
    assert app_module._hero_trade_count_label() == "630,000+"
    monkeypatch.setattr(misc_mod, "get_trade_count_total", lambda: 534911)
    assert app_module._hero_trade_count_label() == "530,000+"
    monkeypatch.setattr(misc_mod, "get_trade_count_total", lambda: None)
    assert app_module._hero_trade_count_label() is None
    monkeypatch.setattr(misc_mod, "get_trade_count_total", lambda: 0)
    assert app_module._hero_trade_count_label() is None


def test_no_hardcoded_trade_total_in_surfaces():
    for src in (TRADE_BP_SRC, CALC_PAGE_SRC, TI_PAGE_SRC, APP_JS):
        assert "534,911" not in src
        assert "534911" not in src
        assert "495,891" not in src
