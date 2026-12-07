"""Owner password reveal: the Scouts card on the Prospect Scouting
hub.

The owner can VIEW every password through an owner-only reveal
endpoint (fetched at tap time, never embedded in the page): his own
admin password (env-managed, view only) and each scout's password,
which is stored as a Werkzeug hash for verification plus a Fernet-
encrypted copy (migration 079) the reveal decrypts. A scout or
anonymous session is denied every management endpoint and never
sees the card in its page HTML.

This suite exercises scout #1 (the fixed 'grader' key) through a
dict-backed fake for the film_graders registry, mirroring
test_film_room_second_password.py.
"""
import pytest

pytest.importorskip("flask")

from contextlib import contextmanager

from flask import Flask
from werkzeug.security import generate_password_hash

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
        if "film_graders" in s:
            # The scout registry. This store models the single row
            # for scout #1 (the fixed 'grader' key).
            row = st["second"]
            if s.startswith("SELECT"):
                if row:
                    self._rows = [{"username": "grader",
                                   "label": "Scout 1",
                                   "password_hash": row["password_hash"],
                                   "password_enc": row["password_enc"],
                                   "disabled": row["disabled"]}]
            elif s.startswith("INSERT INTO film_graders"):
                # add_scout: (username, label, password_hash,
                # password_enc)
                st["second"] = {"password_hash": params[2],
                                "password_enc": params[3],
                                "disabled": False}
                self.rowcount = 1
            elif s.startswith("UPDATE film_graders"):
                if row is None:
                    self.rowcount = 0
                elif "password_hash = %s" in s:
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
                else:  # label rename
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


@pytest.fixture()
def store(monkeypatch):
    st = {"second": None}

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


def _seed_scout_one(store, password="seed-pw"):
    # Scout #1's registry row as migration 081 leaves it.
    store["second"] = {
        "password_hash": generate_password_hash(password),
        "password_enc": None, "disabled": False}


def _set_second(owner, password="second-pw"):
    resp = owner.post("/api/film-room/scouts/grader/password",
                      json={"password": password})
    assert resp.status_code == 200, resp.status_code
    return resp


# ── Reveal: the owner sees the currently set passwords ───────────────────────

def test_owner_reveal_returns_current_passwords(app, store):
    owner = _owner(app)
    # Nothing set yet: no scouts, and the admin password is the env
    # value.
    data = owner.get("/api/film-room/passwords/reveal").get_json()
    assert data == {"admin": {"password": "admin-pw"}, "scouts": {}}

    _seed_scout_one(store)
    _set_second(owner)
    # The stored copy is encrypted at rest, never plaintext.
    row = store["second"]
    assert row["password_enc"]
    assert row["password_enc"] != "second-pw"
    assert "second-pw" not in row["password_enc"]
    assert sa._decrypt_password(row["password_enc"]) == "second-pw"

    data = owner.get("/api/film-room/passwords/reveal").get_json()
    assert data["admin"] == {"password": "admin-pw"}
    assert data["scouts"] == {"grader": {
        "label": "Scout 1", "set": True, "password": "second-pw",
        "reveal_unavailable": False}}


def test_reveal_tracks_change_and_remove(app, store):
    _seed_scout_one(store)
    owner = _owner(app)
    _set_second(owner, "first-pw")
    assert owner.get(
        "/api/film-room/passwords/reveal").get_json()["scouts"][
            "grader"]["password"] == "first-pw"

    # Change: reveal shows the new password, the old one no longer
    # signs in, the new one does.
    _set_second(owner, "second-pw-v2")
    assert owner.get(
        "/api/film-room/passwords/reveal").get_json()["scouts"][
            "grader"]["password"] == "second-pw-v2"
    stale = app.test_client()
    resp = stale.post("/admin/scouting/login",
                      data={"password": "first-pw"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data
    grader = _login(app, "second-pw-v2")
    assert grader.get("/api/film-room/players").status_code == 200

    # Remove: the scout's credentials are cleared, so reveal reports
    # not-set for it and sign-in fails closed. The registry row
    # remains as a disabled tombstone.
    assert owner.delete(
        "/api/film-room/scouts/grader").get_json() == {"removed": True}
    data = owner.get("/api/film-room/passwords/reveal").get_json()
    assert data["scouts"]["grader"] == {
        "label": "Scout 1", "set": False, "password": None,
        "reveal_unavailable": False}
    row = store["second"]
    assert row is not None and row["disabled"] is True
    assert row["password_hash"] is None and row["password_enc"] is None
    fresh = app.test_client()
    resp = fresh.post("/admin/scouting/login",
                      data={"password": "second-pw-v2"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data


# ── Only the owner: scout and anonymous are denied everywhere ────────────────

def test_password_endpoints_deny_grader_and_anonymous(app, store):
    _seed_scout_one(store)
    owner = _owner(app)
    _set_second(owner)
    grader = _login(app, "second-pw")

    for client in (grader, app.test_client()):
        assert client.get(
            "/api/film-room/passwords/reveal").status_code == 403
        assert client.get("/api/film-room/scouts").status_code == 403
        assert client.post("/api/film-room/scouts",
                           json={"label": "Sneaky",
                                 "password": "other"}).status_code == 403
        assert client.post("/api/film-room/scouts/grader/password",
                           json={"password": "other"}).status_code == 403
        assert client.delete(
            "/api/film-room/scouts/grader").status_code == 403
    # The denied calls changed nothing.
    assert sa.verify_password("second-pw")["role"] == "grader"
    assert sa.verify_password("other") is None


def test_passwords_card_owner_only_and_values_never_in_html(app, store):
    _seed_scout_one(store)
    owner = _owner(app)
    _set_second(owner)
    grader = _login(app, "second-pw")

    body = owner.get("/admin/scouting").get_data(as_text=True)
    assert "<h2>Scouts</h2>" in body
    assert 'id="frPwRevealBtn"' in body
    assert 'id="frAdminPwVal"' in body
    assert 'id="frNewScoutLabel"' in body and "Add scout" in body
    # Values are fetched at reveal time only: neither password, nor
    # the stored hash or ciphertext, appears in the page HTML.
    assert "second-pw" not in body
    assert "admin-pw" not in body
    assert store["second"]["password_hash"] not in body
    assert store["second"]["password_enc"] not in body

    body2 = grader.get("/admin/scouting").get_data(as_text=True)
    assert "frPwRevealBtn" not in body2
    assert "frAdminPwVal" not in body2
    assert "frNewScoutLabel" not in body2
    assert "Add scout" not in body2
