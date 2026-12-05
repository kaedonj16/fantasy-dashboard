"""Batch 2 speed guards (2026-12-05): shell diet II + guest HTML caching.

* F-6: the Draft Room's ~143KB of .dr-* CSS must live in the versioned
  static/draft_room.css, not in an inline <style> in every /draft document.
* F-15: board/comp headshots rendered many-at-once carry loading="lazy"
  (+ explicit dimensions where the CSS box is fixed).
* F-4 (guest half): a fully anonymous global page may be publicly cached
  briefly; ANY session identity keeps the historic no-store.
* SW: page HTML lives in the stable PAGE_CACHE_NAME bucket so an
  asset-only deploy no longer wipes it, and the offline fallback still
  finds the precached shell in the asset bucket.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("flask")

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "static"


# ── F-6: draft CSS externalized ──────────────────────────────────────────────

def _draft_body():
    from dashboard_services.pages.draft_room_page import build_draft_room_body

    return build_draft_room_body(None, None, None, is_guest=True)


def test_draft_room_css_lives_in_versioned_static_file():
    body = _draft_body()
    # No inline draft stylesheet left in the document...
    assert "<style>" not in body
    # ...the rules live in the static file...
    css = (STATIC / "draft_room.css").read_text(encoding="utf-8")
    assert ".dr-board {" in css
    assert ".dr-wrap {" in css
    assert len(css.encode("utf-8")) > 100_000
    # ...and the body links the versioned served name.
    m = re.search(r'<link rel="stylesheet" href="/static/(draft_room(?:\.min)?\.css)\?v=([0-9a-f]{8})">', body)
    assert m, body[:400]


def test_draft_room_body_is_compact_without_inline_css():
    body = _draft_body()
    # Was 182,624 bytes with the inline stylesheet; the document itself
    # (markup + cfg + scripts) is well under half of that.
    assert len(body.encode("utf-8")) < 60_000


def test_draft_room_css_is_in_sw_asset_set_and_boot_warm_list():
    sw_cache = (REPO / "utils" / "sw_cache.py").read_text(encoding="utf-8")
    assert '"draft_room.css"' in sw_cache
    app_src = (REPO / "app.py").read_text(encoding="utf-8")
    assert '"draft_room.css"' in app_src


# ── F-15: lazy + dimensioned board images ────────────────────────────────────

def test_prospects_comp_avatars_are_lazy_with_dimensions():
    for name in ("prospects.js", "app.js"):
        src = (STATIC / name).read_text(encoding="utf-8")
        assert 'loading="lazy" decoding="async" width="42" height="42"' in src, name
        assert 'loading="lazy" decoding="async" width="64" height="64"' in src, name


def test_draft_room_player_images_are_lazy():
    src = (STATIC / "draft_room.js").read_text(encoding="utf-8")
    assert "playerImgTag" in src
    # Both branches of the shared tag builder (DEF crest fallback + photo).
    assert src.count('loading="lazy" decoding="async"') >= 4


# ── SW page-cache split ──────────────────────────────────────────────────────

def test_sw_page_cache_is_a_separate_stable_bucket():
    sw = (STATIC / "sw.js").read_text(encoding="utf-8")
    assert "const PAGE_CACHE_NAME = 'br-fantasy-pages-v1';" in sw
    # Navigations read/write the page bucket, not the asset bucket.
    nav = sw[sw.index("async function handleNavigate"):]
    assert "caches.open(PAGE_CACHE_NAME)" in nav
    # Activate keeps both live buckets and purges everything else.
    assert "k !== CACHE_NAME && k !== PAGE_CACHE_NAME" in sw
    # The offline shell is precached in the asset bucket; the fallback
    # must look there or the split strands the offline page.
    fallback = sw[sw.index("async function navigationFallback"):sw.index("async function handleNavigate")]
    assert "caches.open(CACHE_NAME)" in fallback
    assert "assets.match(OFFLINE_URL)" in fallback


# ── F-4: guest HTML caching ──────────────────────────────────────────────────

def test_guest_public_page_is_briefly_public_cacheable(offline_client):
    r = offline_client.get("/privacy")
    assert r.status_code == 200, r.status_code
    cc = r.headers.get("Cache-Control", "")
    assert cc.startswith("public, max-age=120"), cc
    assert "stale-while-revalidate=600" in cc
    assert r.headers.get("CDN-Cache-Control", "").startswith("public, max-age=300")


def test_guest_home_is_briefly_public_cacheable(offline_client):
    r = offline_client.get("/")
    assert r.status_code == 200, r.status_code
    assert r.headers.get("Cache-Control", "").startswith("public, max-age=120")


def test_signed_in_page_is_never_publicly_cached(offline_client):
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 42
    r = offline_client.get("/privacy")
    assert r.status_code == 200, r.status_code
    cc = r.headers.get("Cache-Control", "")
    assert cc.startswith("no-store"), cc
    assert "public" not in cc


def test_viewer_identity_page_is_never_publicly_cached(offline_client):
    with offline_client.session_transaction() as sess:
        sess["viewer_username"] = "someone"
        sess["viewer_user_id"] = "u1"
    r = offline_client.get("/privacy")
    assert r.status_code == 200, r.status_code
    assert r.headers.get("Cache-Control", "").startswith("no-store")
