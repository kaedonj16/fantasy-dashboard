"""Guest payload diet (Dec 22 speed batch, PR 2):

(a) Guest lite pages no longer idle-prefetch the feature bundle + full
    dashboard.css; both still load on demand via the stubs.
(b) First-paint theme logos ship as WebP (PNGs stay on disk for the
    service worker, og/schema, favicon and PIL consumers).
(c) The ~36 KB home critical CSS is inlined only on the home page.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).parent.parent
STATIC = ROOT / "static"
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
APP_JS = (STATIC / "app.js").read_text(encoding="utf-8")


# ── (a) guest idle prefetch cut ───────────────────────────────────────────

def test_guest_lite_skips_idle_prefetch():
    assert "window.__FEATURES_JS && !window._isSignedIn" in APP_JS
    # Signed-in prefetch is untouched (modal / signed-in lite alike).
    assert "requestIdleCallback(_pf, { timeout: 4000 })" in APP_JS
    # The on-demand path is untouched: stubs still route through
    # ensureFeatures, which loads the dashboard CSS + feature bundle.
    assert "function ensureFeatures(cb)" in APP_JS
    assert "function ensureDashboardCss(cb)" in APP_JS


def test_eager_lite_shells_still_load_eagerly():
    # compare / prospects / breakouts need the feature half up front;
    # that eager load predates and survives the idle-prefetch cut.
    assert "if (_eagerLite && window.__FEATURES_JS) _pf();" in APP_JS


# ── (b) WebP theme logos ──────────────────────────────────────────────────

_LOGOS = [
    "BR_Logo", "BR_Logo_dark", "BR_Mark", "BR_Mark_dark",
    "Website_Logo", "Website_Logo_dark",
]


@pytest.mark.parametrize("name", _LOGOS)
def test_webp_logo_matches_png_dimensions_and_is_smaller(name):
    from PIL import Image

    png = STATIC / f"{name}.png"
    webp = STATIC / f"{name}.webp"
    assert png.exists(), "original PNG must stay for SW/og/PIL consumers"
    assert webp.exists(), f"{name}.webp missing"
    assert Image.open(webp).size == Image.open(png).size
    assert webp.stat().st_size < png.stat().st_size * 0.5


def test_first_paint_references_use_webp():
    # Splash + its theme preload.
    assert "/static/BR_Logo.webp?v=6b1bdf16" in APP_PY
    assert "/static/BR_Logo_dark.webp?v=317ddabd" in APP_PY
    # Floating logo pair.
    assert "/static/BR_Mark.webp?v=56f0d2dd" in APP_PY
    assert "/static/BR_Mark_dark.webp?v=b3a4d9bb" in APP_PY
    # Nav logo (light in HTML, dark via the dashboard.css content swap).
    assert "/static/Website_Logo.webp?v=a7597763" in APP_PY
    css = (STATIC / "dashboard.css").read_text(encoding="utf-8")
    assert "/static/Website_Logo_dark.webp?v=3f879147" in css


def test_png_kept_for_non_first_paint_consumers():
    # Favicon, schema.org logo and the redirect endpoints keep the PNG.
    assert 'href="/static/BR_Mark.png?v=6c0c4828" type="image/png"' in APP_PY
    assert "/static/BR_Logo.png?v=6c0c4828" in APP_PY


# ── (c) critical CSS scoped to home ───────────────────────────────────────

def test_critical_css_scoped_to_home_in_render_page():
    assert 'critical_css=_CRITICAL_CSS if active == "home" else ""' in APP_PY
    # The template placeholder itself is unchanged.
    assert "<style>{critical_css}</style>" in APP_PY


def test_rendered_home_inlines_critical_but_interior_does_not():
    import app as app_module

    probe = app_module._CRITICAL_CSS[:60]
    assert probe, "critical CSS failed to load"
    def _text(resp):
        return resp.get_data(as_text=True) if hasattr(resp, "get_data") else resp

    with app_module.app.test_request_context("/"):
        home = _text(app_module.render_page(
            "T", None, "home", "<p>x</p>", lite_js=True))
        interior = _text(app_module.render_page(
            "T", None, "players", "<p>x</p>", lite_js=True))
    assert probe in home
    assert probe not in interior
    # Interior pages still load the full stylesheet link (async bundle),
    # so no above-the-fold styling is lost, just no longer inlined.
    assert "/static/" in interior and ".css" in interior
