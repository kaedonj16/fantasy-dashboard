"""Guide loading behaviour: cacheable HTML + photo loading attributes.

Guide articles are static between deploys. The anonymous responses carry
a content-hash ETag with conditional-request support and deploy-scale
cache lifetimes (instead of the generic 120s guest policy with no ETag);
the personalised variants (signed-in, league-scoped) carry the same ETag
under a private, no-cache policy so a repeat in-app visit revalidates to
a 304 instead of re-downloading the document, and signed-in readers get
the lite shell like guests do. Article photos render with dimensions
plus lazy/eager loading hints so a photo-heavy article stops paying
full price up front and shifting layout as each photo lands. The
service worker serves cached guide documents without the nav-fresh
reload nudge.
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


def test_scoped_guide_index_etag_and_conditional_request(offline_client):
    """League-scoped guides are personalised (league chrome), so they
    stay out of shared caches -- but a repeat visit revalidates against
    a content-hash ETag instead of re-downloading the full document."""
    r = offline_client.get("/yahoo/2026/1307110/guides")
    assert r.status_code == 200
    etag = r.headers.get("ETag")
    assert etag, "scoped guide index must carry an ETag"
    cc = r.headers.get("Cache-Control", "")
    assert cc.startswith("private"), cc
    assert "no-store" not in cc, cc

    r2 = offline_client.get(
        "/yahoo/2026/1307110/guides", headers={"If-None-Match": etag}
    )
    assert r2.status_code == 304
    assert not r2.get_data()


def test_scoped_guide_article_etag_and_conditional_request(offline_client):
    r = offline_client.get("/yahoo/2026/1307110/guides/panic-meter-week-9")
    assert r.status_code == 200
    etag = r.headers.get("ETag")
    assert etag, "scoped guide article must carry an ETag"
    r2 = offline_client.get(
        "/yahoo/2026/1307110/guides/panic-meter-week-9",
        headers={"If-None-Match": etag},
    )
    assert r2.status_code == 304
    assert not r2.get_data()


def test_signed_in_guide_uses_lite_shell_and_polls_still_work(offline_client):
    """Guides opt in to the lite shell for signed-in readers: public.js
    + the seo lite stylesheet instead of the full app bundle. Poll
    voting is a self-contained inline script, so a poll guide still
    carries its voting UI and script under the lite shell."""
    import re

    import app as app_mod

    if not getattr(app_mod, "_FEATURES_JS_FILE", None):
        pytest.skip("app-features.js bundle not built in this environment")

    with offline_client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"

    r = offline_client.get("/guides/dynasty-outlook-burden-tate-golden")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    srcs = re.findall(r'<script[^>]+src="([^"]+)"', html)
    assert any("/static/public" in s for s in srcs), srcs
    assert not any(
        s.split("?")[0].endswith(("/static/app.js", "/static/app.min.js"))
        for s in srcs
    ), srcs
    assert re.search(r"/static/seo_lite(?:\.min)?\.css", html)
    assert '<meta name="br-shell" content="lite">' in html
    # The poll half: hidden voting UI injected + the inline driver script.
    assert "data-guide-poll" in html
    assert "guide-poll" in html


def test_signed_in_other_lite_pages_keep_full_bundle(offline_client):
    """The guides' lite opt-in is page-scoped: another lite_js page
    (/compare) still serves the full app bundle to a signed-in reader."""
    import re

    import app as app_mod

    if not getattr(app_mod, "_FEATURES_JS_FILE", None):
        pytest.skip("app-features.js bundle not built in this environment")

    with offline_client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"

    r = offline_client.get("/compare")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    srcs = re.findall(r'<script[^>]+src="([^"]+)"', html)
    assert any(
        s.split("?")[0].endswith(("/static/app.js", "/static/app.min.js"))
        for s in srcs
    ), srcs
    assert not any("/static/public" in s for s in srcs), srcs


def test_last_active_league_written_once_per_session_league(
    offline_client, monkeypatch
):
    """Repeat page views inside one league record the account's last
    active league once per session, not once per render."""
    import dashboard_services.accounts as accounts

    calls = []

    def _record(account_id, platform, league_id, season):
        calls.append((account_id, platform, league_id, season))
        return True

    monkeypatch.setattr(accounts, "set_last_active_league", _record)

    with offline_client.session_transaction() as sess:
        sess["account_id"] = 42
        sess["viewer_username"] = "tester"

    assert offline_client.get("/yahoo/2026/1307110/guides").status_code == 200
    assert offline_client.get(
        "/yahoo/2026/1307110/guides/panic-meter-week-9"
    ).status_code == 200
    assert calls == [(42, "yahoo", "1307110", 2026)], calls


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
