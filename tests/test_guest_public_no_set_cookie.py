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
