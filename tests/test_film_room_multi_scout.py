"""Multi-scout registry: adding scouts end to end (migration 081).

The owner can have any number of scouts. Each scout is a row in the
film_graders registry — an internal key that never changes, a label
the owner sets, and their own password (the password IS the
identity: login stays a single password field). This suite covers
the registry behaviors the fixed two-password suites cannot: add
scout end to end, password uniqueness across the whole registry,
per-scout reveal, and removal as a disabling tombstone that revives
under the same key.

Builds a minimal Flask app with the film-room blueprint and a
dict-backed fake registry, mirroring
test_film_room_password_reveal.py.
"""
import pytest

pytest.importorskip("flask")

from contextlib import contextmanager

from flask import Flask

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
        registry = self.store["registry"]
        self._rows = []
        self.rowcount = 0
        if "film_graders" in s:
            if s.startswith("SELECT"):
                self._rows = [
                    {"username": key, "label": row["label"],
                     "password_hash": row["password_hash"],
                     "password_enc": row["password_enc"],
                     "disabled": row["disabled"]}
                    for key, row in registry.items()]
            elif s.startswith("INSERT INTO film_graders"):
                registry[params[0]] = {
                    "label": params[1], "password_hash": params[2],
                    "password_enc": params[3], "disabled": False}
                self.rowcount = 1
            elif s.startswith("UPDATE film_graders"):
                row = registry.get(params[-1])
                if row is not None:
                    if "password_hash = %s" in s:
                        row["password_hash"] = params[0]
                        row["password_enc"] = params[1]
                        row["disabled"] = False
                        self.rowcount = 1
                    elif "password_hash = NULL" in s:
                        if row["password_hash"]:
                            row["password_hash"] = None
                            row["password_enc"] = None
                            row["disabled"] = True
                            self.rowcount = 1
                    elif "SET label" in s:
                        row["label"] = params[0]
                        self.rowcount = 1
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


@pytest.fixture()
def store(monkeypatch):
    st = {"registry": {}}

    @contextmanager
    def fake_get_conn(*a, **k):
        yield _Conn(st)

    monkeypatch.setattr(sa, "get_conn", fake_get_conn)
    monkeypatch.setattr(fr, "get_conn", fake_get_conn)
    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-pw")
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-secret-key")
    monkeypatch.delenv("PROVIDER_CREDENTIAL_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("ADMIN_KEY", raising=False)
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
    return flask_app


def _login(app, password):
    client = app.test_client()
    resp = client.post("/admin/scouting/login", data={"password": password})
    assert resp.status_code == 302, resp.status_code
    return client


def _owner(app):
    return _login(app, "admin-pw")


def _add(owner, label, password):
    resp = owner.post("/api/film-room/scouts",
                      json={"label": label, "password": password})
    assert resp.status_code == 201, resp.status_code
    return resp.get_json()["scout"]


# ── Add scout, end to end ────────────────────────────────────────────────────

def test_add_scout_end_to_end(app, store):
    owner = _owner(app)
    scout = _add(owner, "Alex", "alex-pw")
    key = scout["key"]
    assert key != "grader" and key.startswith("alex-")
    assert scout == {"key": key, "label": "Alex",
                     "has_password": True, "disabled": False}

    # The manager lists the new scout by label.
    listed = owner.get("/api/film-room/scouts").get_json()["scouts"]
    assert listed == [scout]
    assert sa.scout_labels()[key] == "Alex"
    assert sa.all_graders() == ["kaedon", key]

    # The new password signs in as its own identity — straight to
    # scouting, with the label as the page's viewer name.
    assert sa.verify_password("alex-pw") == {"username": key,
                                             "role": "grader"}
    client = _login(app, "alex-pw")
    assert client.get("/api/film-room/players").status_code == 200
    body = client.get("/admin/scouting").get_data(as_text=True)
    assert "Alex" in body

    # A second scout gets a different key even with the same label.
    scout2 = _add(owner, "Alex", "alex2-pw")
    assert scout2["key"] != key
    assert sa.verify_password("alex2-pw")["username"] == scout2["key"]
    assert sa.all_graders() == ["kaedon", key, scout2["key"]]


def test_rename_keeps_the_key(app, store):
    owner = _owner(app)
    scout = _add(owner, "Alex", "alex-pw")
    key = scout["key"]
    resp = owner.post(f"/api/film-room/scouts/{key}/label",
                      json={"label": "Alex R"})
    assert resp.status_code == 200
    listed = owner.get("/api/film-room/scouts").get_json()["scouts"]
    assert listed == [{"key": key, "label": "Alex R",
                       "has_password": True, "disabled": False}]
    # Identity is the key: the password still resolves to it.
    assert sa.verify_password("alex-pw")["username"] == key
    assert sa.scout_labels()[key] == "Alex R"
    # Unknown keys 404 on every per-scout endpoint.
    assert owner.post("/api/film-room/scouts/nope/label",
                      json={"label": "X"}).status_code == 404
    assert owner.post("/api/film-room/scouts/nope/password",
                      json={"password": "x-pw"}).status_code == 404
    assert owner.delete("/api/film-room/scouts/nope").status_code == 404


# ── Password uniqueness across the whole registry ────────────────────────────

def test_duplicate_passwords_are_rejected(app, store):
    owner = _owner(app)
    a = _add(owner, "Alex", "shared-pw")
    # A second scout cannot be created with the same password...
    assert owner.post("/api/film-room/scouts",
                      json={"label": "Blair",
                            "password": "shared-pw"}).status_code == 400
    # ...nor with the admin password.
    assert owner.post("/api/film-room/scouts",
                      json={"label": "Blair",
                            "password": "admin-pw"}).status_code == 400
    b = _add(owner, "Blair", "blair-pw")
    # Changing B's password to A's is refused, as is the admin's.
    assert owner.post(f"/api/film-room/scouts/{b['key']}/password",
                      json={"password": "shared-pw"}).status_code == 400
    assert owner.post(f"/api/film-room/scouts/{b['key']}/password",
                      json={"password": "admin-pw"}).status_code == 400
    # Re-setting A's OWN current password is fine (it is not another
    # scout's), and a fresh unique password works.
    assert owner.post(f"/api/film-room/scouts/{a['key']}/password",
                      json={"password": "shared-pw"}).status_code == 200
    assert owner.post(f"/api/film-room/scouts/{b['key']}/password",
                      json={"password": "blair-new"}).status_code == 200
    assert sa.verify_password("blair-new")["username"] == b["key"]
    assert sa.verify_password("blair-pw") is None


# ── Reveal is per scout and owner-only ───────────────────────────────────────

def test_reveal_is_per_scout(app, store):
    owner = _owner(app)
    a = _add(owner, "Alex", "alex-pw")
    b = _add(owner, "Blair", "blair-pw")
    data = owner.get("/api/film-room/passwords/reveal").get_json()
    assert data["admin"] == {"password": "admin-pw"}
    assert data["scouts"][a["key"]] == {
        "label": "Alex", "set": True, "password": "alex-pw",
        "reveal_unavailable": False}
    assert data["scouts"][b["key"]] == {
        "label": "Blair", "set": True, "password": "blair-pw",
        "reveal_unavailable": False}
    # Neither scout can read any password, including their own.
    for pw in ("alex-pw", "blair-pw"):
        client = _login(app, pw)
        assert client.get(
            "/api/film-room/passwords/reveal").status_code == 403
    assert app.test_client().get(
        "/api/film-room/passwords/reveal").status_code == 403


# ── Removal: tombstone, revocation, revival under the same key ───────────────

def test_remove_revokes_hides_and_revives(app, store):
    owner = _owner(app)
    a = _add(owner, "Alex", "alex-pw")
    key = a["key"]
    scout = _login(app, "alex-pw")
    assert scout.get("/api/film-room/players").status_code == 200

    assert owner.delete(
        f"/api/film-room/scouts/{key}").get_json() == {"removed": True}
    # The row persists as a disabled tombstone, credentials cleared.
    row = store["registry"][key]
    assert row["disabled"] is True
    assert row["password_hash"] is None and row["password_enc"] is None
    # Sign-in stops, the live session revokes on its next request,
    # and the scout leaves the active lists.
    fresh = app.test_client()
    resp = fresh.post("/admin/scouting/login",
                      data={"password": "alex-pw"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data
    assert scout.get("/api/film-room/players").status_code == 403
    assert sa.all_graders() == ["kaedon"]
    listed = owner.get("/api/film-room/scouts").get_json()["scouts"]
    assert listed == [{"key": key, "label": "Alex",
                       "has_password": False, "disabled": True}]

    # Setting a password again revives the SAME key and label.
    assert owner.post(f"/api/film-room/scouts/{key}/password",
                      json={"password": "alex-back"}).status_code == 200
    assert sa.verify_password("alex-back") == {"username": key,
                                               "role": "grader"}
    assert sa.all_graders() == ["kaedon", key]
    revived = _login(app, "alex-back")
    assert revived.get("/api/film-room/players").status_code == 200


# ── A scout session never sees the manager ───────────────────────────────────

def test_scout_session_never_sees_the_manager(app, store):
    owner = _owner(app)
    _add(owner, "Alex", "alex-pw")
    scout = _login(app, "alex-pw")
    body = scout.get("/admin/scouting").get_data(as_text=True)
    assert "frScoutRows" not in body
    assert "frNewScoutLabel" not in body
    assert "Add scout" not in body
    assert scout.get("/api/film-room/scouts").status_code == 403
