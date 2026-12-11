"""Guide loading behaviour: cacheable HTML + photo loading attributes.

Guide articles are static between deploys. The anonymous responses carry
a content-hash ETag with conditional-request support and deploy-scale
cache lifetimes (instead of the generic 120s guest policy with no ETag),
and article photos render with dimensions plus lazy/eager loading hints
so a photo-heavy article stops paying full price up front and shifting
layout as each photo lands. The service worker serves cached guide
documents without the nav-fresh reload nudge.
"""

from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

REPO = Path(__file__).resolve().parents[1]


def test_guides_index_etag_and_conditional_request(offline_client):
    r = offline_client.get("/guides")
    assert r.status_code == 200
    etag = r.headers.get("ETag")
    assert etag, "guide index must carry an ETag"
    cc = r.headers.get("Cache-Control", "")
    assert cc.startswith("public, max-age=3600"), cc
    assert "max-age=86400" in (r.headers.get("CDN-Cache-Control") or "")

    r2 = offline_client.get("/guides", headers={"If-None-Match": etag})
    assert r2.status_code == 304
    assert not r2.get_data()


def test_guide_article_etag_and_conditional_request(offline_client):
    r = offline_client.get("/guides/panic-meter-week-9")
    assert r.status_code == 200
    etag = r.headers.get("ETag")
    assert etag, "guide article must carry an ETag"
    r2 = offline_client.get(
        "/guides/panic-meter-week-9", headers={"If-None-Match": etag}
    )
    assert r2.status_code == 304


def test_guide_article_photo_loading_attrs(offline_client):
    import re

    html = offline_client.get("/guides/panic-meter-week-9").get_data(as_text=True)
    tags = re.findall(r'<img class="guide-photo"[^>]*>', html)
    assert len(tags) >= 4, tags
    # Featured photo: eager LCP candidate with reserved dimensions.
    assert 'fetchpriority="high"' in tags[0], tags[0]
    assert 'width="' in tags[0] and 'height="' in tags[0], tags[0]
    assert 'loading="lazy"' not in tags[0], tags[0]
    # Every later photo: lazy + async decode, dimensions reserved.
    for tag in tags[1:]:
        assert 'loading="lazy"' in tag, tag
        assert 'decoding="async"' in tag, tag
        assert 'width="' in tag and 'height="' in tag, tag


def test_sw_serves_cached_guides_without_reload_nudge():
    sw = (REPO / "static" / "sw.js").read_text(encoding="utf-8")
    assert "guideNav" in sw
    branch = sw.split("guideNav && cached", 1)[1].split("}", 1)[0]
    assert "return cached" in branch
    # The guide branch must sit before (and therefore instead of) the
    # nav-fresh reload path in handleNavigate.
    assert sw.index("guideNav && cached") < sw.index("notifyNavFresh(request, networkFetch, cached);\n    return cached;")


def test_app_js_never_auto_reloads_a_guide_page():
    app_js = (REPO / "static" / "app.js").read_text(encoding="utf-8")
    assert 'data-page="guides"' in app_js
    assert "onGuidePage" in app_js
