"""Film Room grader management: the owner adds/removes the second
grader from inside the portal (film_graders table, migration 077),
env-configured graders keep working, and grader sessions are denied
the management surface fail-closed.

Builds the same minimal Flask app as tests/test_film_room.py, with a
dict-backed fake for the film_graders table wired into BOTH
scouting_auth.get_conn and film_room.get_conn.
"""
import pytest

pytest.importorskip("flask")

from contextlib import contextmanager

from flask import Flask
from werkzeug.security import check_password_hash, generate_password_hash

from dashboard_services import film_room as fr
from dashboard_services import scouting_auth as sa
from routes.film_room_bp import film_room_bp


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
        if s.startswith("SELECT username, password_hash, disabled "
                        "FROM film_graders"):
            self._rows = [
                {"username": u, "password_hash": r["password_hash"],
                 "disabled": r["disabled"]}
                for u, r in st["graders"].items()]
        elif s.startswith("INSERT INTO film_graders"):
            username = params[0]
            if "NULL, TRUE" in s:  # remove tombstone for an env grader
                row = st["graders"].setdefault(
                    username, {"password_hash": None, "disabled": False})
                row["password_hash"] = None
                row["disabled"] = True
            else:  # add / re-enable with a fresh hash
                st["graders"][username] = {
                    "password_hash": params[1], "disabled": False}
            self.rowcount = 1
        elif s.startswith("DELETE FROM film_graders"):
            self.rowcount = 1 if st["graders"].pop(params[0], None) else 0
        elif s.startswith("SELECT c.id FROM film_chartings c"):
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


@pytest.fixture()
def store(monkeypatch):
    st = {"graders": {}}

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(st)

    monkeypatch.setattr(sa, "get_conn", fake_get_conn)
    monkeypatch.setattr(fr, "get_conn", fake_get_conn)
    # scouting_auth only consults the DB store when a DATABASE_URL is
    # configured; the fake replaces the real connection either way.
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-pw")
    h2 = generate_password_hash("pw-two")
    monkeypatch.setenv("FILM_ROOM_USERS", f"grader2:{h2}:grader")
    sa._invalidate_grader_cache()
    return st


@pytest.fixture()
def app(store):
    from extensions import limiter
    flask_app = Flask(__name__)
    flask_app.secret_key = "test-secret"
    limiter.init_app(flask_app)
    limiter.reset()
    flask_app.register_blueprint(film_room_bp)
    return flask_app


def _login(app, username, password):
    client = app.test_client()
    resp = client.post("/admin/scouting/login",
                       data={"username": username, "password": password})
    assert resp.status_code == 302, resp.status_code
    return client


def _add_analytics_stub(app):
    from flask import redirect

    from dashboard_services.admin_auth import is_admin as _is_admin

    @app.route("/admin/analytics")
    def _analytics_stub():
        if not _is_admin():
            return redirect("/admin/login")
        return "analytics"


# ── Owner management flow ────────────────────────────────────────────────────

def test_owner_adds_lists_and_removes_portal_grader(app, store):
    owner = _login(app, "kaedon", "admin-pw")
    listed = owner.get("/api/film-room/graders").get_json()
    assert listed["owner"] == "kaedon"
    assert listed["graders"] == [
        {"username": "grader2", "source": "config", "disabled": False}]

    resp = owner.post("/api/film-room/graders",
                      json={"username": "grader3", "password": "new-pw"})
    assert resp.status_code == 201
    body = resp.get_data(as_text=True)
    assert "grader3" in body and "new-pw" not in body  # never echoed back
    row = store["graders"]["grader3"]
    assert row["disabled"] is False
    assert row["password_hash"] != "new-pw"
    assert check_password_hash(row["password_hash"], "new-pw")
    assert row["password_hash"] not in body  # hash never returned either

    listed = owner.get("/api/film-room/graders").get_json()["graders"]
    assert {"username": "grader3", "source": "portal",
            "disabled": False} in listed

    assert owner.delete("/api/film-room/graders/grader3").status_code == 200
    assert "grader3" not in store["graders"]
    listed = owner.get("/api/film-room/graders").get_json()["graders"]
    assert [g["username"] for g in listed] == ["grader2"]


def test_add_validation_and_conflicts(app, store):
    owner = _login(app, "kaedon", "admin-pw")
    # The owner's own username can never become a grader.
    assert owner.post("/api/film-room/graders", json={
        "username": "kaedon", "password": "x"}).status_code == 400
    # Empty password / unusable usernames are refused.
    assert owner.post("/api/film-room/graders", json={
        "username": "grader3", "password": ""}).status_code == 400
    assert owner.post("/api/film-room/graders", json={
        "username": "bad:name", "password": "x"}).status_code == 400
    # Duplicates conflict, whichever store holds the name.
    assert owner.post("/api/film-room/graders", json={
        "username": "grader2", "password": "x"}).status_code == 409
    assert owner.post("/api/film-room/graders", json={
        "username": "grader3", "password": "pw"}).status_code == 201
    assert owner.post("/api/film-room/graders", json={
        "username": "grader3", "password": "pw"}).status_code == 409
    # Removing a non-grader 404s; removing the owner is refused.
    assert owner.delete(
        "/api/film-room/graders/nobody").status_code == 404
    assert owner.delete("/api/film-room/graders/kaedon").status_code == 400


# ── Portal-added grader: scouting yes, Analytics + management no ─────────────

def test_portal_grader_signs_into_scouting_only(app, store):
    _add_analytics_stub(app)
    owner = _login(app, "kaedon", "admin-pw")
    assert owner.post("/api/film-room/graders", json={
        "username": "grader3", "password": "new-pw"}).status_code == 201

    grader = _login(app, "grader3", "new-pw")
    assert grader.get("/api/film-room/players").status_code == 200
    # Analytics denies the grader session, as if the avenue did not exist.
    resp = grader.get("/admin/analytics")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/admin/login")
    # The owner's own two-avenue access is untouched.
    assert owner.get("/admin/analytics").status_code == 200


def test_grader_session_denied_management(app, store):
    owner = _login(app, "kaedon", "admin-pw")
    assert owner.post("/api/film-room/graders", json={
        "username": "grader3", "password": "new-pw"}).status_code == 201

    for client in (_login(app, "grader3", "new-pw"),
                   _login(app, "grader2", "pw-two"),
                   app.test_client()):
        assert client.get("/api/film-room/graders").status_code == 403
        assert client.post("/api/film-room/graders", json={
            "username": "grader4", "password": "pw"}).status_code == 403
        assert client.delete(
            "/api/film-room/graders/grader3").status_code == 403
    assert "grader4" not in store["graders"]


def test_management_ui_owner_only(app, store):
    owner = _login(app, "kaedon", "admin-pw")
    body = owner.get("/admin/scouting").get_data(as_text=True)
    assert 'id="frGraderList"' in body and 'id="frGraderUser"' in body
    assert "Add grader" in body

    grader = _login(app, "grader2", "pw-two")
    body2 = grader.get("/admin/scouting").get_data(as_text=True)
    assert "frGraderList" not in body2 and "frGraderUser" not in body2
    assert "Add grader" not in body2


# ── Env store still works; removal revokes either store ──────────────────────

def test_env_grader_login_still_works(app, store):
    grader = _login(app, "grader2", "pw-two")
    assert grader.get("/api/film-room/players").status_code == 200
    assert sa.verify_user("grader2", "pw-two")["role"] == "grader"


def test_removing_env_grader_revokes_access(app, store):
    grader = _login(app, "grader2", "pw-two")
    assert grader.get("/api/film-room/players").status_code == 200

    owner = _login(app, "kaedon", "admin-pw")
    assert owner.delete("/api/film-room/graders/grader2").status_code == 200
    listed = owner.get("/api/film-room/graders").get_json()["graders"]
    assert listed == [{"username": "grader2", "source": "config",
                       "disabled": True}]
    assert sa.all_graders() == ["kaedon"]

    # The live session is revoked on its next request, and a fresh
    # sign-in with the old env password fails closed.
    assert grader.get("/api/film-room/players").status_code == 403
    fresh = app.test_client()
    resp = fresh.post("/admin/scouting/login",
                      data={"username": "grader2", "password": "pw-two"})
    assert resp.status_code == 200
    assert b"Incorrect username or password" in resp.data


def test_removing_portal_grader_revokes_access(app, store):
    owner = _login(app, "kaedon", "admin-pw")
    assert owner.post("/api/film-room/graders", json={
        "username": "grader3", "password": "new-pw"}).status_code == 201
    grader = _login(app, "grader3", "new-pw")
    assert grader.get("/api/film-room/players").status_code == 200
    assert owner.delete("/api/film-room/graders/grader3").status_code == 200
    assert grader.get("/api/film-room/players").status_code == 403
    assert sa.verify_user("grader3", "new-pw") is None
