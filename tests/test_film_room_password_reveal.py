"""Owner password reveal: the Passwords card on the Prospect
Scouting hub.

The owner can VIEW both passwords through an owner-only reveal
endpoint (fetched at tap time, never embedded in the page): his own
admin password (env-managed, view only) and the second password,
which is stored as a Werkzeug hash for verification plus a Fernet-
encrypted copy (migration 079) the reveal decrypts. A grader or
anonymous session is denied every password endpoint and never sees
the card in its page HTML.

Builds a minimal Flask app with the film-room blueprint and a
dict-backed fake for the film_graders store, mirroring
test_film_room_second_password.py.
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


def _set_second(owner, password="second-pw"):
    resp = owner.post("/api/film-room/second-password",
                      json={"password": password})
    assert resp.status_code == 200, resp.status_code
    return resp


# ── Reveal: the owner sees the currently set passwords ───────────────────────

def test_owner_reveal_returns_current_passwords(app, store):
    owner = _owner(app)
    # Nothing set yet: the second password reports not-set, and the
    # admin password is the env value.
    data = owner.get("/api/film-room/passwords/reveal").get_json()
    assert data == {"admin": {"password": "admin-pw"},
                    "second": {"set": False, "password": None,
                               "reveal_unavailable": False}}

    _set_second(owner)
    # The stored copy is encrypted at rest, never plaintext.
    row = store["second"]
    assert row["password_enc"]
    assert row["password_enc"] != "second-pw"
    assert "second-pw" not in row["password_enc"]
    assert sa._decrypt_password(row["password_enc"]) == "second-pw"

    data = owner.get("/api/film-room/passwords/reveal").get_json()
    assert data["admin"] == {"password": "admin-pw"}
    assert data["second"] == {"set": True, "password": "second-pw",
                              "reveal_unavailable": False}


def test_reveal_tracks_change_and_remove(app, store):
    owner = _owner(app)
    _set_second(owner, "first-pw")
    assert owner.get(
        "/api/film-room/passwords/reveal").get_json()["second"][
            "password"] == "first-pw"

    # Change: reveal shows the new password, the old one no longer
    # signs in, the new one does.
    _set_second(owner, "second-pw-v2")
    assert owner.get(
        "/api/film-room/passwords/reveal").get_json()["second"][
            "password"] == "second-pw-v2"
    stale = app.test_client()
    resp = stale.post("/admin/scouting/login",
                      data={"password": "first-pw"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data
    grader = _login(app, "second-pw-v2")
    assert grader.get("/api/film-room/players").status_code == 200

    # Remove: reveal shows not-set and sign-in fails closed.
    assert owner.delete(
        "/api/film-room/second-password").get_json() == {"set": False}
    data = owner.get("/api/film-room/passwords/reveal").get_json()
    assert data["second"] == {"set": False, "password": None,
                              "reveal_unavailable": False}
    assert store["second"] is None
    fresh = app.test_client()
    resp = fresh.post("/admin/scouting/login",
                      data={"password": "second-pw-v2"})
    assert resp.status_code == 200
    assert b"Incorrect password" in resp.data


# ── Only the owner: grader and anonymous are denied everywhere ───────────────

def test_password_endpoints_deny_grader_and_anonymous(app, store):
    owner = _owner(app)
    _set_second(owner)
    grader = _login(app, "second-pw")

    for client in (grader, app.test_client()):
        assert client.get(
            "/api/film-room/passwords/reveal").status_code == 403
        assert client.get(
            "/api/film-room/second-password").status_code == 403
        assert client.post("/api/film-room/second-password",
                           json={"password": "other"}).status_code == 403
        assert client.delete(
            "/api/film-room/second-password").status_code == 403
    # The denied calls changed nothing.
    assert sa.verify_password("second-pw")["role"] == "grader"
    assert sa.verify_password("other") is None


def test_passwords_card_owner_only_and_values_never_in_html(app, store):
    owner = _owner(app)
    _set_second(owner)
    grader = _login(app, "second-pw")

    body = owner.get("/admin/scouting").get_data(as_text=True)
    assert "<h2>Passwords</h2>" in body
    assert 'id="frPwRevealBtn"' in body
    assert 'id="frAdminPwVal"' in body
    assert 'id="frSecondPw"' in body and "Set password" in body
    # Values are fetched at reveal time only: neither password, nor
    # the stored hash or ciphertext, appears in the page HTML.
    assert "second-pw" not in body
    assert "admin-pw" not in body
    assert store["second"]["password_hash"] not in body
    assert store["second"]["password_enc"] not in body

    body2 = grader.get("/admin/scouting").get_data(as_text=True)
    assert "frPwRevealBtn" not in body2
    assert "frAdminPwVal" not in body2
    assert "frSecondPw" not in body2
    assert "Set password" not in body2
