"""Bandwidth: ETag revalidation for polled JSON APIs + minified raw static.

The notification bell, League Scores tab and ScoreZone Moments row are
re-fetched on timers while their bodies are deterministic between polls.
Each must carry a strong content-hash ETag and answer a matching
If-None-Match with a bodyless 304, under ``private, no-cache`` so the
client stores the body but revalidates before reusing it.

Separately, the raw /static/app.js and /static/dashboard.css URLs must
serve the boot-minified bundles (the same files templates reference),
not the unminified sources, since crawlers/hotlinks hit the raw URLs at
roughly 3x the transfer size.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _mini_client(monkeypatch):
    from flask import Flask

    import routes.user_pages_bp as bp
    from routes import push_bp

    monkeypatch.setattr(
        bp, "get_nfl_state",
        lambda *a, **k: {"season_type": "reg", "season": 2026, "week": 4, "leg": 4},
    )
    monkeypatch.setattr(
        bp, "get_league_ctx_from_cache",
        lambda *a, **k: {
            "viewer": {"viewer_roster_id": "1"},
            "resolved_league_id": "L1",
        },
    )
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(push_bp.push_bp)
    app.register_blueprint(bp.user_pages_bp)
    return app.test_client(), bp


def _assert_revalidates(client, url, etag_prefix):
    resp = client.get(url)
    assert resp.status_code == 200
    etag = resp.headers.get("ETag") or ""
    assert etag.startswith('"%s-' % etag_prefix), etag
    assert resp.headers.get("Cache-Control") == "private, no-cache"
    assert resp.get_json() is not None

    again = client.get(url, headers={"If-None-Match": etag})
    assert again.status_code == 304
    assert again.data == b""
    assert again.headers.get("ETag") == etag

    stale = client.get(url, headers={"If-None-Match": '"%s-deadbeef"' % etag_prefix})
    assert stale.status_code == 200
    return etag


# ── /api/notifications ────────────────────────────────────────────────────

def test_notifications_etag_revalidation(monkeypatch):
    client, _bp = _mini_client(monkeypatch)
    etag = _assert_revalidates(client, "/api/notifications", "notif")
    resp = client.get("/api/notifications")
    assert resp.get_json() == {"items": [], "unread": 0}
    assert resp.headers["ETag"] == etag


# ── /api/matchup/league-scores ────────────────────────────────────────────

def test_league_scores_etag_revalidation(monkeypatch):
    client, bp = _mini_client(monkeypatch)
    state = {"name": "You"}

    def fake_matchups(platform, league_id, season, week, ctx):
        you = {"roster_id": "1", "name": state["name"], "starters": []}
        opp = {"roster_id": "2", "name": "Opp", "starters": []}
        return ([{"left": you, "right": opp}], {}, {})

    monkeypatch.setattr(bp, "_build_live_matchups", fake_matchups)
    with client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"
    url = "/api/matchup/league-scores?platform=sleeper&league_id=L1&season=2026&week=4"
    etag = _assert_revalidates(client, url, "ls")

    # A changed body must produce a new ETag and a full 200 for the old one.
    state["name"] = "You Changed"
    changed = client.get(url, headers={"If-None-Match": etag})
    assert changed.status_code == 200
    assert changed.headers["ETag"] != etag
    assert changed.get_json()["matchups"][0]["left"]["name"] == "You Changed"


# ── /api/scorezone/moments ────────────────────────────────────────────────

def test_scorezone_moments_etag_revalidation(monkeypatch):
    client, bp = _mini_client(monkeypatch)

    def fake_matchups(platform, league_id, season, week, ctx):
        you = {"roster_id": "1", "name": "You", "starters": [
            {"pid": "123", "name": "Test Player", "pos": "WR"}]}
        opp = {"roster_id": "2", "name": "Opp", "starters": [
            {"pid": "456", "name": "Opp Player", "pos": "RB"}]}
        return ([{"left": you, "right": opp}], {}, {})

    monkeypatch.setattr(bp, "_build_live_matchups", fake_matchups)
    monkeypatch.setattr(
        "utils.scorezone_store.get_plays_for_pids",
        lambda season, pids, **k: [{
            "pid": "123", "is_td": True, "play_id": "p1",
            "game_id": "20260927_KC@BUF", "team": "KC", "name": "Test Player",
            "quarter": "2", "play_text": "Pass complete TOUCHDOWN",
            "stat_line": {"rec_td": 1, "rec_yds": 25},
        }],
    )
    with client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"
    url = "/api/scorezone/moments?platform=sleeper&league_id=L1&season=2026&week=4"
    _assert_revalidates(client, url, "szm")
    body = client.get(url).get_json()
    assert len(body["plays"]) == 1
    assert body["plays"][0]["kind"] == "td"


# ── Login-marker cookie (br_logged_in) ────────────────────────────────────
# The Cloudflare guest-caching rule keys on this marker: present means
# signed-in traffic whose HTML must never be edge-cached, absent means
# guest. It carries no identity, mirrors the session cookie's attributes,
# and is cleared on the first unauthenticated response that carries it.

def _marker_set_cookie_headers(resp):
    headers = resp.headers
    get_all = getattr(headers, "get_all", None) or headers.getlist
    return [h for h in get_all("Set-Cookie") if h.startswith("br_logged_in=")]


def test_login_marker_set_for_account_session(offline_client):
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 42
    resp = offline_client.get("/privacy")
    assert resp.status_code == 200
    markers = _marker_set_cookie_headers(resp)
    assert len(markers) == 1, markers
    marker = markers[0]
    assert marker.startswith("br_logged_in=1;")
    assert "Max-Age=2592000" in marker  # PERMANENT_SESSION_LIFETIME (30d)
    assert "HttpOnly" in marker
    assert "SameSite=Lax" in marker
    assert "Path=/" in marker
    # 3b: the signed-in HTML page itself stays uncacheable by shared caches.
    assert resp.headers.get("Cache-Control", "").startswith("no-store")


def test_login_marker_set_for_viewer_identity(offline_client):
    with offline_client.session_transaction() as sess:
        sess["viewer_username"] = "someone"
        sess["viewer_user_id"] = "u1"
    resp = offline_client.get("/privacy")
    assert resp.status_code == 200
    markers = _marker_set_cookie_headers(resp)
    assert len(markers) == 1 and markers[0].startswith("br_logged_in=1;")


def test_login_marker_absent_for_guest(offline_client):
    resp = offline_client.get("/")
    assert resp.status_code == 200
    assert _marker_set_cookie_headers(resp) == []
    # Guests keep their public edge-cacheable headers (3b guest half).
    assert resp.headers.get("Cache-Control", "").startswith("public")


def test_login_marker_not_restamped_when_present(offline_client):
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 42
    offline_client.set_cookie("br_logged_in", "1")
    resp = offline_client.get("/privacy")
    assert resp.status_code == 200
    assert _marker_set_cookie_headers(resp) == []


def test_login_marker_cleared_when_signed_out(offline_client):
    offline_client.set_cookie("br_logged_in", "1")
    resp = offline_client.get("/")
    assert resp.status_code == 200
    markers = _marker_set_cookie_headers(resp)
    assert len(markers) == 1, markers
    assert markers[0].startswith("br_logged_in=;")
    assert "Max-Age=0" in markers[0]


# ── Raw static URLs serve the minified bundles ────────────────────────────

def test_raw_static_urls_serve_minified():
    import app as app_module

    static_dir = Path(app_module.__file__).parent / "static"
    client = app_module.app.test_client()

    for raw_name, served_name in (
        ("app.js", app_module._APP_JS_FILE),
        ("dashboard.css", app_module._CSS_FILE),
    ):
        resp = client.get("/static/" + raw_name)
        assert resp.status_code == 200, raw_name
        expected = (static_dir / served_name).read_bytes()
        assert resp.data == expected, raw_name
        if served_name != raw_name:
            source = (static_dir / raw_name).read_bytes()
            assert len(resp.data) < len(source), raw_name

    # The minified URLs themselves still serve through the static route.
    assert client.get("/static/" + app_module._APP_JS_FILE).status_code == 200
    assert client.get("/static/" + app_module._CSS_FILE).status_code == 200
