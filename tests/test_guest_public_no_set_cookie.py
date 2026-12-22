"""Guest-public pages must go out with NO Set-Cookie headers.

The Cloudflare "Guest HTML edge cache" rule stores anonymous responses
that pass render_page's strict public gate (``Cache-Control: public,
max-age=120, stale-while-revalidate=600``) and serves them to every
visitor -- but Cloudflare refuses to store any response that sets a
cookie. The analytics pageview hook used to put TWO Set-Cookie headers
on every first-hit guest page:

* ``_analytics_sid`` -- the persistent anonymous-identity cookie, and
* ``session`` -- set only because the hook mirrored the anon id into
  the Flask session (the decoded payload was just
  ``{"_analytics_sid": ...}``).

The fix resolves the anon id for those responses without persisting it
(no session mirror, no cookie stamp). The pageview is still logged, the
visitor's anon identity is established on their first non-cacheable
response, and signed-in / marker behavior is untouched.
"""
from __future__ import annotations

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_BROWSER_UA = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}


def _all_set_cookies(resp):
    headers = resp.headers
    get_all = getattr(headers, "get_all", None) or headers.getlist
    return get_all("Set-Cookie")


def _cookies_named(resp, name):
    return [h for h in _all_set_cookies(resp) if h.startswith(name + "=")]


# ── Unit: the non-persisting anon-id resolution ───────────────────────────

def test_ensure_anon_session_id_without_persist_leaves_session_clean():
    flask = pytest.importorskip("flask")
    from dashboard_services import analytics

    app = flask.Flask(__name__)
    app.secret_key = "test-secret"
    with app.test_request_context("/"):
        sid = analytics.ensure_anon_session_id(persist=False)
        assert sid and len(sid) == 32
        # Nothing mirrored: the session stays untouched, so Flask has
        # no reason to emit a session cookie for this request.
        assert "_analytics_sid" not in flask.session
        assert not flask.session.modified


def test_ensure_anon_session_id_without_persist_still_resolves():
    flask = pytest.importorskip("flask")
    from dashboard_services import analytics

    app = flask.Flask(__name__)
    app.secret_key = "test-secret"
    # Cookie value wins, exactly as with persist=True.
    headers = {"Cookie": "_analytics_sid=" + "a" * 32}
    with app.test_request_context("/", headers=headers):
        assert analytics.ensure_anon_session_id(persist=False) == "a" * 32
        assert "_analytics_sid" not in flask.session
    # A sid already in the session is adopted read-only.
    with app.test_request_context("/"):
        flask.session["_analytics_sid"] = "b" * 32
        assert analytics.ensure_anon_session_id(persist=False) == "b" * 32


# ── Integration: guest-public responses carry no Set-Cookie ──────────────

@pytest.mark.parametrize("path", ["/", "/prospects", "/privacy"])
def test_guest_public_pages_set_no_cookies(offline_client, path):
    resp = offline_client.get(path, headers=_BROWSER_UA)
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control", "").startswith(
        "public, max-age=120"
    )
    assert _all_set_cookies(resp) == []


@pytest.mark.parametrize(
    "path", ["/guides", "/guides/panic-meter-week-9"]
)
def test_guest_guide_pages_set_no_cookies(offline_client, path):
    # Regression (live-verified Dec 22): the guide layer upgrades the
    # anonymous response to "public, max-age=3600" BEFORE the
    # after-request hooks run, so the analytics hook's old exact
    # "public, max-age=120" check missed it and stamped _analytics_sid
    # + session cookies -- Cloudflare answered cf-cache-status: BYPASS
    # on every /guides hit while every other guest page HIT.
    resp = offline_client.get(path, headers=_BROWSER_UA)
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control", "").startswith(
        "public, max-age=3600"
    )
    assert _all_set_cookies(resp) == []


def test_guest_stale_login_marker_expires_but_no_identity_cookies(
    offline_client,
):
    # A just-logged-out browser still carries br_logged_in=1. The
    # marker must clear on this first signed-out response (the standing
    # contract in test_bandwidth_etag_min_raw), and that ONE header is
    # safe on a public page: the CF guest-cache rule excludes any
    # request carrying br_logged_in, so this response is never stored
    # or served to anyone else. What must NOT ride along is any
    # identity cookie (_analytics_sid / session) -- those are what the
    # guard strips.
    offline_client.set_cookie("br_logged_in", "1")
    resp = offline_client.get("/", headers=_BROWSER_UA)
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control", "").startswith("public")
    cookies = _all_set_cookies(resp)
    assert len(cookies) == 1, cookies
    assert cookies[0].startswith("br_logged_in=;")
    assert "Max-Age=0" in cookies[0]


def test_guest_with_anon_cookie_still_sets_no_cookies(offline_client):
    # A returning guest whose browser already holds the anon cookie but
    # no session cookie: the old hook adopted the id into the session
    # and emitted a session cookie, again poisoning the cached copy.
    offline_client.set_cookie("_analytics_sid", "a" * 32)
    resp = offline_client.get("/", headers=_BROWSER_UA)
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control", "").startswith("public")
    assert _all_set_cookies(resp) == []


def test_guest_pageview_still_logged_without_cookies(
    offline_client, monkeypatch
):
    from dashboard_services import analytics

    captured = []
    monkeypatch.setattr(
        analytics,
        "track_event",
        lambda event, **kw: captured.append((event, kw)),
    )
    resp = offline_client.get("/", headers=_BROWSER_UA)
    assert resp.status_code == 200
    assert _all_set_cookies(resp) == []
    pageviews = [
        kw for event, kw in captured
        if event == analytics.EVENT_PAGEVIEW and kw.get("path") == "/"
    ]
    assert len(pageviews) == 1
    sid = pageviews[0].get("session_id")
    assert sid and len(sid) == 32  # resolved (minted), just not persisted


# ── The last-word guard (_perf_record runs last) ─────────────────────────

def test_guard_strips_cookies_from_anonymous_public_html():
    flask = pytest.importorskip("flask")
    import app as app_mod

    with app_mod.app.test_request_context("/"):
        resp = flask.Response("<p>hi</p>", content_type="text/html")
        resp.headers["Cache-Control"] = "public, max-age=120"
        resp.set_cookie("anything", "1")
        out = app_mod._enforce_guest_public_cookie_free(resp)
        assert out.headers.getlist("Set-Cookie") == []
        assert out.headers["Cache-Control"].startswith("public")


def test_guard_preserves_only_the_marker_expiry():
    flask = pytest.importorskip("flask")
    import app as app_mod

    with app_mod.app.test_request_context("/"):
        resp = flask.Response("<p>hi</p>", content_type="text/html")
        resp.headers["Cache-Control"] = "public, max-age=120"
        resp.set_cookie("session", "secret")
        resp.set_cookie("br_logged_in", "", max_age=0, expires=0)
        out = app_mod._enforce_guest_public_cookie_free(resp)
        kept = out.headers.getlist("Set-Cookie")
        assert len(kept) == 1, kept
        assert kept[0].startswith("br_logged_in=;")


def test_guard_downgrades_public_html_with_session_identity():
    flask = pytest.importorskip("flask")
    import app as app_mod

    with app_mod.app.test_request_context("/"):
        flask.session["account_id"] = 42
        resp = flask.Response("<p>hi</p>", content_type="text/html")
        resp.headers["Cache-Control"] = "public, max-age=120"
        resp.headers["CDN-Cache-Control"] = "public, max-age=300"
        out = app_mod._enforce_guest_public_cookie_free(resp)
        # Fail closed: a personalised page is never shared-cacheable,
        # even if a view mislabels it public.
        assert out.headers["Cache-Control"].startswith("no-store")
        assert "CDN-Cache-Control" not in out.headers


def test_guard_leaves_private_responses_alone():
    flask = pytest.importorskip("flask")
    import app as app_mod

    with app_mod.app.test_request_context("/"):
        resp = flask.Response("<p>hi</p>", content_type="text/html")
        resp.headers["Cache-Control"] = "no-store"
        resp.set_cookie("anything", "1")
        out = app_mod._enforce_guest_public_cookie_free(resp)
        assert len(out.headers.getlist("Set-Cookie")) == 1
        assert out.headers["Cache-Control"] == "no-store"


def test_signed_in_guide_is_never_public(offline_client):
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 42
    resp = offline_client.get("/guides", headers=_BROWSER_UA)
    assert resp.status_code == 200
    cc = resp.headers.get("Cache-Control", "")
    assert not cc.startswith("public"), cc
    assert "CDN-Cache-Control" not in resp.headers


# ── Non-public responses behave exactly as before ─────────────────────────

def test_guest_soft_nav_still_stamps_anon_identity(offline_client):
    # The soft-nav variant of the same page is no-store (never
    # edge-cached), so the anon cookie + session mirror still happen:
    # this is where a guest's persistent identity now gets established.
    resp = offline_client.get(
        "/", headers={**_BROWSER_UA, "X-Soft-Nav": "1"}
    )
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control", "").startswith("no-store")
    assert len(_cookies_named(resp, "_analytics_sid")) == 1
    assert len(_cookies_named(resp, "session")) == 1


def test_signed_in_page_still_stamps_anon_and_marker(offline_client):
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 42
    resp = offline_client.get("/privacy", headers=_BROWSER_UA)
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control", "").startswith("no-store")
    assert len(_cookies_named(resp, "_analytics_sid")) == 1
    markers = _cookies_named(resp, "br_logged_in")
    assert len(markers) == 1 and markers[0].startswith("br_logged_in=1;")
