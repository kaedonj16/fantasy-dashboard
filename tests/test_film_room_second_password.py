"""Password-only portal login: exactly two passwords, no usernames.

The owner's password is ADMIN_PASSWORD — it lands him on the portal
hub (Analytics + Prospect Scouting). The second password is set by
the owner in the portal (film_graders table, migration 078), goes
straight to Prospect Scouting, and never opens Analytics.

Builds a minimal Flask app with the film-room and internal
blueprints, with a dict-backed fake for the film_graders store wired
into BOTH scouting_auth.get_conn and film_room.get_conn.
"""
import pytest

pytest.importorskip("flask")

from contextlib import contextmanager

from flask import Flask
from werkzeug.security import check_password_hash

from dashboard_services import analytics as analytics_svc
from dashboard_services import film_room as fr
from dashboard_services import scouting_auth as sa
from routes.film_room_bp import film_room_bp
from routes.internal_bp import internal_bp


class _Cursor:
    def __init__(self, store):
        self.store = store
        self._rows = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def execute(self, sql, params=()):
        s = " ".join(sql.split())
        st = self.store
        self._rows = []
        self.rowcount = 0
        if s.startswith("SELECT password_hash, password_enc, disabled "
                         "FROM film_graders"):
            row = st["second"]
            if row:
                self._rows = [dict(row)]
        elif s.startswith("INSERT INTO film_graders"):
            st["second"] = {"password_hash": params[1],
                            "password_enc": params[2], "disabled": False}
            self.rowcount = 1
        elif s.startswith("DELETE FROM film_graders"):
            self.rowcount = 1 if st["second"] else 0
            st["second"] = None
        elif s.startswith("SELECT c.id FROM film_chartings c") or (
                "FROM film_chartings c" in s and "WHERE c.grader" in s):
            self._rows = []
        else:  # pragma: no cover
            raise AssertionError(f"fake DB: unhandled SQL: {s}")


class _Conn:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _Cursor(self.store)


def _stub_analytics_data(monkeypatch):
    # Stub EVERY analytics function the real /admin/analytics page
    # calls, not just the first block: the page fetches each owner
    # section in isolation, and any unstubbed one reaches the real
    # dashboard_services.db.get_conn — a psycopg connect against the
    # fake DATABASE_URL, which blocks on libpq's unbounded connect
    # timeout (no connect_timeout is set) and stacks a dozen blocked
    # connects into a single page render. That is what hung CI's
    # integration job at the 30-minute timeout. The None/[] returns
    # below are exactly the values the page's own per-section failure
    # fallbacks use, so the page still renders in full.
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
    monkeypatch.setattr(analytics_svc, "dau_breakdown", lambda: None)
    monkeypatch.setattr(analytics_svc, "one_and_done_top_paths",
                        lambda n=5: [])
    monkeypatch.setattr(analytics_svc, "feature_usage_ranking",
                        lambda: None)
    monkeypatch.setattr(analytics_svc, "account_retention", lambda: None)
    monkeypatch.setattr(analytics_svc, "traffic_sources", lambda: None)
    monkeypatch.setattr(analytics_svc, "top_landing_paths", lambda: [])
    monkeypatch.setattr(analytics_svc, "paywall_summary", lambda: None)
    monkeypatch.setattr(analytics_svc, "activation_cohort", lambda: None)
    monkeypatch.setattr(analytics_svc, "revenue_summary", lambda: None)
    monkeypatch.setattr(analytics_svc, "cohort_heatmap", lambda: None)
    monkeypatch.setattr(analytics_svc, "assistant_summary", lambda: None)


@pytest.fixture()
def store(monkeypatch):
    st = {"second": None}

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(st)

    monkeypatch.setattr(sa, "get_conn", fake_get_conn)
    monkeypatch.setattr(fr, "get_conn", fake_get_conn)
    # scouting_auth only consults the DB store when a DATABASE_URL is
    # configured; the fake replaces the real connection either way.
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-pw")
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    _stub_analytics_data(monkeypatch)
    sa._invalidate_password_cache()
    return st


@pytest.fixture()
def app(store):
    from extensions import limiter
    flask_app = Flask(__name__)
    flask_app.secret_key = "test-secret"
    limiter.init_app(flask_app)
    limiter.reset()
    flask_app.register_blueprint(film_room_bp)
    flask_app.register_blueprint(internal_bp)
    return flask_app


def _login_scouting(app, password):
    client = app.test_client()
    resp = client.post("/admin/scouting/login", data={"password": password})
    assert resp.status_code == 302, resp.status_code
    return client, resp


def _owner(app):
    client, _ = _login_scouting(app, "admin-pw")
    return client


def _set_second(owner, password="second-pw"):
    resp = owner.post("/api/film-room/second-password",
                      json={"password": password})
    assert resp.status_code == 200, resp.status_code
    return resp


# ── Owner management flow: set → change → remove ─────────────────────────────

def test_owner_sets_changes_and_removes_second_password(app, store):
    owner = _owner(app)
    assert owner.get("/api/film-room/second-password").get_json() == {
        "set": False}
    # Removing when nothing is set 404s; empty passwords and the
    # admin password itself are refused.
    assert owner.delete(
        "/api/film-room/second-password").status_code == 404
    assert owner.post("/api/film-room/second-password",
                      json={"password": ""}).status_code == 400
    assert owner.post("/api/film-room/second-password",
                      json={"password": "admin-pw"}).status_code == 400

    resp = _set_second(owner)
    body = resp.get_data(as_text=True)
    assert resp.get_json() == {"set": True}
    assert "second-pw" not in body  # never echoed back
    row = store["second"]
    assert row["disabled"] is False
    assert row["password_hash"] != "second-pw"
    assert check_password_hash(row["password_hash"], "second-pw")
    assert row["password_hash"] not in body  # hash never returned either
    assert owner.get("/api/film-room/second-password").get_json() == {
        "set": True}
    assert sa.all_graders() == ["kaedon", "grader"]

    grader, _ = _login_scouting(app, "second-pw")
    assert grader.get("/api/film-room/players").status_code == 200

    # Change: the old password stops working, the new one works.
    _set_second(owner, "new-pw")
    stale = app.test_client()
    resp = stale.post("/admin/scouting/login",
                      data={"password": "second-pw"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data
    grader2, _ = _login_scouting(app, "new-pw")
    assert grader2.get("/api/film-room/players").status_code == 200

    # Remove: no second password remains, and sign-in fails closed.
    assert owner.delete(
        "/api/film-room/second-password").get_json() == {"set": False}
    assert store["second"] is None
    assert sa.all_graders() == ["kaedon"]
    fresh = app.test_client()
    resp = fresh.post("/admin/scouting/login", data={"password": "new-pw"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data


def test_removing_second_password_revokes_live_grader_session(app, store):
    owner = _owner(app)
    _set_second(owner)
    grader, _ = _login_scouting(app, "second-pw")
    assert grader.get("/api/film-room/players").status_code == 200
    assert owner.delete("/api/film-room/second-password").status_code == 200
    # The live session is revoked on its next request.
    assert grader.get("/api/film-room/players").status_code == 403


# ── Landings: owner to the hub, second password straight to scouting ─────────

def test_owner_login_lands_on_hub_with_both_options(app, store):
    client, resp = _login_scouting(app, "admin-pw")
    assert resp.headers["Location"].endswith("/admin")
    hub = client.get("/admin")
    assert hub.status_code == 200
    body = hub.get_data(as_text=True)
    assert "Analytics" in body and "Prospect Scouting" in body
    assert 'href="/admin/analytics"' in body
    assert 'href="/admin/scouting"' in body
    # Both avenues actually open for the owner.
    assert client.get("/admin/analytics").status_code == 200
    assert client.get("/admin/scouting").status_code == 200

    # The admin door lands him on the same hub.
    client2 = app.test_client()
    resp = client2.post("/admin/login", data={"password": "admin-pw"})
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin")
    assert client2.get("/admin").status_code == 200


def test_second_password_goes_straight_to_scouting(app, store):
    owner = _owner(app)
    _set_second(owner)

    grader, resp = _login_scouting(app, "second-pw")
    assert resp.headers["Location"].endswith("/admin/scouting")
    # No hub for the grader: the hub route sends it to scouting, and
    # Analytics denies the session outright.
    hub = grader.get("/admin")
    assert hub.status_code == 302
    assert hub.headers["Location"].endswith("/admin/scouting")
    resp = grader.get("/admin/analytics")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/login")
    assert grader.get("/admin/scouting").status_code == 200

    # The same holds at the admin door: the second password never
    # carries the admin mark, even there.
    client = app.test_client()
    resp = client.post("/admin/login", data={"password": "second-pw"})
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/scouting")
    resp = client.get("/admin/analytics")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/login")
    assert client.get("/api/film-room/players").status_code == 200

    # A browser that previously held an admin mark loses it the
    # moment it signs in with the second password.
    client2 = app.test_client()
    with client2.session_transaction() as sess:
        sess["is_admin"] = True
    assert client2.get("/admin/analytics").status_code == 200
    resp = client2.post("/admin/scouting/login",
                        data={"password": "second-pw"})
    assert resp.status_code == 302
    resp = client2.get("/admin/analytics")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/login")
    assert client2.get("/api/film-room/players").status_code == 200


# ── Management is the owner's alone ──────────────────────────────────────────

def test_grader_session_denied_management_and_card_hidden(app, store):
    owner = _owner(app)
    _set_second(owner)
    grader, _ = _login_scouting(app, "second-pw")

    for client in (grader, app.test_client()):
        assert client.get(
            "/api/film-room/second-password").status_code == 403
        assert client.post("/api/film-room/second-password",
                           json={"password": "other"}).status_code == 403
        assert client.delete(
            "/api/film-room/second-password").status_code == 403
    # The denied POST changed nothing.
    assert sa.verify_password("second-pw")["role"] == "grader"
    assert sa.verify_password("other") is None

    body = owner.get("/admin/scouting").get_data(as_text=True)
    assert 'id="frSecondPw"' in body and "Set password" in body
    body2 = grader.get("/admin/scouting").get_data(as_text=True)
    assert "frSecondPw" not in body2 and "Set password" not in body2


# ── Wrong passwords fail closed at both doors ────────────────────────────────

def test_wrong_password_denied_at_both_doors(app, store):
    owner = _owner(app)
    _set_second(owner)
    for door in ("/admin/scouting/login", "/admin/login"):
        client = app.test_client()
        resp = client.post(door, data={"password": "nope"})
        assert resp.status_code == 200
        assert b"Incorrect password" in resp.data
        assert client.get("/api/film-room/players").status_code == 403
        resp = client.get("/admin/analytics")
        assert resp.status_code == 302
        assert resp.headers["Location"].endswith("/admin/login")
    # The login forms carry a password field only — no username.
    for door in ("/admin/scouting/login", "/admin/login"):
        body = app.test_client().get(door).get_data(as_text=True)
        assert 'name="password"' in body
        assert 'name="username"' not in body
