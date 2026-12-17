"""Admin portal theme picker: System / Light / Dark in the portal shell.

The site's top nav (which holds the main theme picker) is suppressed
on /admin paths, so the portal header carries its own picker on the
main site's contract: [data-theme-pref] buttons writing the same
localStorage 'theme' key. The standalone portal documents (hub, both
login pages, Analytics) boot with the shared tri-state resolution —
explicit dark/light win, System follows prefers-color-scheme — instead
of the old binary Analytics boot that ignored System entirely.
"""
import pytest

pytest.importorskip("flask")

from flask import Flask

from dashboard_services import analytics as analytics_svc
from dashboard_services.pages.admin_portal import (
    PORTAL_THEME_JS,
    THEME_BOOT_SCRIPT,
    build_portal_header,
)
from extensions import limiter
from routes import film_room_bp as film_room_routes
from routes import internal_bp as internal_routes
from routes.internal_bp import internal_bp


def test_portal_header_carries_tri_state_picker():
    header = build_portal_header(active="analytics", viewer_name="Owner",
                                 can_analytics=True, logout_href="/out")
    assert 'class="ap-theme-picker"' in header
    assert 'role="radiogroup"' in header
    for pref in ("system", "light", "dark"):
        assert 'data-theme-pref="%s"' % pref in header
    # Server-rendered default matches the main site: System active.
    assert 'class="ap-theme-option is-active" data-theme-pref="system"' in header


def test_portal_theme_js_uses_site_theme_key_and_tracks_os():
    # Same storage key as the main site, so a pick anywhere applies
    # everywhere; System re-resolves live on an OS scheme flip, and an
    # explicit pick is never overridden by one.
    assert "localStorage.getItem('theme')" in PORTAL_THEME_JS
    assert "localStorage.setItem('theme',m)" in PORTAL_THEME_JS
    assert "prefers-color-scheme: dark" in PORTAL_THEME_JS
    assert "pref()==='system'" in PORTAL_THEME_JS


def test_theme_boot_script_is_tri_state():
    # Explicit 'dark' is dark; explicit 'light' beats a dark OS;
    # anything else (system / missing / invalid) follows the OS.
    assert 't==="dark"' in THEME_BOOT_SCRIPT
    assert 't!=="light"' in THEME_BOOT_SCRIPT
    assert "prefers-color-scheme: dark" in THEME_BOOT_SCRIPT


def test_analytics_no_longer_uses_binary_boot():
    source = open(internal_routes.__file__).read()
    assert 'localStorage.getItem("theme")==="dark"' not in source


def test_admin_login_page_boots_theme_and_has_dark_variant():
    page = internal_routes._login_page()
    assert THEME_BOOT_SCRIPT in page
    assert 'html[data-theme="dark"] .card' in page


def test_hub_page_boots_theme_and_carries_picker():
    page = internal_routes._hub_page()
    assert THEME_BOOT_SCRIPT in page
    assert 'data-theme-pref="dark"' in page
    assert 'html[data-theme="dark"] .hub-card' in page


def test_scouting_login_page_boots_theme_and_has_dark_variant():
    page = film_room_routes._login_page()
    assert THEME_BOOT_SCRIPT in page
    assert 'html[data-theme="dark"] .card' in page


def _stub_analytics_data(monkeypatch):
    """Same stub as test_admin_password_login: /admin/analytics renders
    without a DB."""
    monkeypatch.setattr(analytics_svc, "dau_last_30_days", lambda: [])
    monkeypatch.setattr(analytics_svc, "wau_last_12_weeks", lambda: [])
    monkeypatch.setattr(analytics_svc, "signups_per_day", lambda: [])
    monkeypatch.setattr(analytics_svc, "feature_usage_by_week",
                        lambda weeks=8: [])
    monkeypatch.setattr(analytics_svc, "week_over_week_return", lambda: [])
    monkeypatch.setattr(
        analytics_svc, "funnel_last_30_days",
        lambda: {"visitors": 0, "signups": 0, "linked": 0, "pro": 0})
    monkeypatch.setattr(analytics_svc, "events_table_ready", lambda: False)


def test_analytics_page_boots_tri_state_and_carries_picker(monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret123")
    _stub_analytics_data(monkeypatch)
    flask_app = Flask(__name__)
    flask_app.secret_key = "test-secret"
    flask_app.register_blueprint(internal_bp)
    limiter.init_app(flask_app)
    client = flask_app.test_client()
    client.post("/admin/login", data={"password": "secret123"})
    resp = client.get("/admin/analytics")
    assert resp.status_code == 200
    page = resp.get_data(as_text=True)
    assert THEME_BOOT_SCRIPT in page
    assert 'data-theme-pref="system"' in page
    assert 'data-theme-pref="light"' in page
    assert 'data-theme-pref="dark"' in page
