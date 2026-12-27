"""Native app-shell auth (Capacitor Phase 1).

Covers the one-time-code handoff store, Apple identity-token verification,
the /auth/native/exchange + /auth/apple/native endpoints, the Google native
callback redirect, and the app-link association files. DB access is faked at
the ``get_conn`` seam or monkeypatched per-test (per AGENTS.md: stubs stay
scoped to the tests that need them, never in sys.modules at import time).
"""
from __future__ import annotations

import base64
import json
import sys
import time
import types

import pytest

flask = pytest.importorskip("flask")
pytest.importorskip("flask_limiter")
pytest.importorskip("cryptography")


# ── One-time code store (dashboard_services.native_auth) ────────────────────

class _FakeResult:
    def __init__(self, row=None):
        self._row = row

    def fetchone(self):
        return self._row


class _FakeConn:
    """Minimal get_conn stand-in for the native_auth_codes statements."""

    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        norm = " ".join(sql.split())
        if norm.startswith("CREATE TABLE"):
            return _FakeResult()
        if norm.startswith("INSERT INTO native_auth_codes"):
            (token_hash, account_id, email, first_name, provider,
             next_url, extras) = params
            self.store[token_hash] = {
                "account_id": account_id, "email": email,
                "first_name": first_name, "provider": provider,
                "next_url": next_url, "session_extras": extras,
            }
            return _FakeResult()
        if norm.startswith("DELETE FROM native_auth_codes WHERE token_hash"):
            return _FakeResult(self.store.pop(params[0], None))
        if norm.startswith("DELETE FROM native_auth_codes"):
            return _FakeResult()
        raise AssertionError(f"unexpected SQL: {norm}")

    def commit(self):
        pass


@pytest.fixture()
def code_store(monkeypatch):
    from dashboard_services import native_auth

    store: dict = {}
    monkeypatch.setattr(native_auth, "_TABLES_READY", False)
    monkeypatch.setattr(
        "dashboard_services.db.get_conn", lambda: _FakeConn(store)
    )
    return store


def test_native_code_roundtrip_and_single_use(code_store):
    from dashboard_services import native_auth

    code = native_auth.issue_native_auth_code(
        provider="google", account_id=7, email="a@example.com",
        first_name="A", next_url="/yahoo/2026/1/dashboard",
        session_extras={"yahoo_guid": "g1"},
    )
    payload = native_auth.consume_native_auth_code(code)
    assert payload["account_id"] == 7
    assert payload["provider"] == "google"
    assert payload["next_url"] == "/yahoo/2026/1/dashboard"
    assert payload["session_extras"] == {"yahoo_guid": "g1"}
    # Single-use: a second consume of the same code finds nothing.
    assert native_auth.consume_native_auth_code(code) is None
    assert native_auth.consume_native_auth_code("bogus") is None
    assert native_auth.consume_native_auth_code("") is None


def test_native_code_rejects_unknown_provider(code_store):
    from dashboard_services import native_auth

    with pytest.raises(ValueError):
        native_auth.issue_native_auth_code(provider="sleeper")


# ── Apple identity-token verification ───────────────────────────────────────

def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


@pytest.fixture()
def apple_keypair(monkeypatch):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    from dashboard_services import apple_auth

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    numbers = private_key.public_key().public_numbers()
    jwk = {
        "kty": "RSA", "kid": "test-kid", "use": "sig", "alg": "RS256",
        "n": _b64url(numbers.n.to_bytes((numbers.n.bit_length() + 7) // 8, "big")),
        "e": _b64url(numbers.e.to_bytes((numbers.e.bit_length() + 7) // 8, "big")),
    }
    monkeypatch.setattr(apple_auth, "_fetch_jwks", lambda force=False: {"test-kid": jwk})
    monkeypatch.setenv("APPLE_CLIENT_ID", "com.brfantasy.app")

    def make_token(claims, header=None):
        header = {"alg": "RS256", "kid": "test-kid", "typ": "JWT", **(header or {})}
        signing_input = (
            _b64url(json.dumps(header).encode())
            + "."
            + _b64url(json.dumps(claims).encode())
        )
        signature = private_key.sign(
            signing_input.encode(), padding.PKCS1v15(), hashes.SHA256()
        )
        return f"{signing_input}.{_b64url(signature)}"

    return make_token


def _apple_claims(**overrides):
    claims = {
        "iss": "https://appleid.apple.com",
        "aud": "com.brfantasy.app",
        "exp": int(time.time()) + 600,
        "sub": "001122.aabbcc.3344",
        "email": "user@privaterelay.appleid.com",
    }
    claims.update(overrides)
    return claims


def test_apple_token_valid(apple_keypair):
    from dashboard_services import apple_auth

    claims = apple_auth.verify_apple_identity_token(apple_keypair(_apple_claims()))
    assert claims["sub"] == "001122.aabbcc.3344"


def test_apple_token_expired_rejected(apple_keypair):
    from dashboard_services import apple_auth

    token = apple_keypair(_apple_claims(exp=int(time.time()) - 10))
    with pytest.raises(apple_auth.AppleAuthError):
        apple_auth.verify_apple_identity_token(token)


def test_apple_token_wrong_audience_rejected(apple_keypair):
    from dashboard_services import apple_auth

    token = apple_keypair(_apple_claims(aud="com.someoneelse.app"))
    with pytest.raises(apple_auth.AppleAuthError):
        apple_auth.verify_apple_identity_token(token)


def test_apple_token_bad_signature_rejected(apple_keypair):
    from dashboard_services import apple_auth

    token = apple_keypair(_apple_claims())
    head, payload, _sig = token.split(".")
    forged = f"{head}.{payload}.{_b64url(b'not-the-signature')}"
    with pytest.raises(apple_auth.AppleAuthError):
        apple_auth.verify_apple_identity_token(forged)


# ── Blueprint endpoints ─────────────────────────────────────────────────────

@pytest.fixture()
def app(monkeypatch):
    api_stub = types.ModuleType("dashboard_services.api")
    api_stub.get_sleeper_user_by_username = (
        lambda username: {"username": username, "user_id": "uid-1"}
    )
    api_stub.get_sleeper_user_leagues = lambda user_id, season: []
    monkeypatch.setitem(sys.modules, "dashboard_services.api", api_stub)

    import routes.auth_bp as auth_mod
    from extensions import limiter

    test_app = flask.Flask(__name__)
    test_app.config["TESTING"] = True
    test_app.secret_key = "test-secret"
    limiter.init_app(test_app)
    test_app.register_blueprint(auth_mod.auth_bp)
    return test_app


def test_native_exchange_sets_session(app, monkeypatch):
    from dashboard_services import native_auth

    monkeypatch.setattr(
        native_auth, "consume_native_auth_code",
        lambda code: {
            "account_id": 7, "email": "a@example.com", "first_name": "A",
            "provider": "yahoo", "next_url": "/portfolio",
            "session_extras": {"yahoo_guid": "guid-1", "viewer_username": "Team A"},
        },
    )
    client = app.test_client()
    resp = client.get("/auth/native/exchange?code=abc")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/portfolio")
    with client.session_transaction() as sess:
        assert sess["account_id"] == 7
        assert sess["yahoo_guid"] == "guid-1"
        assert sess["viewer_username"] == "Team A"


def test_native_exchange_rejects_bad_code(app, monkeypatch):
    from dashboard_services import native_auth

    monkeypatch.setattr(
        native_auth, "consume_native_auth_code", lambda code: None
    )
    client = app.test_client()
    resp = client.get("/auth/native/exchange?code=nope")
    assert resp.status_code == 302
    assert "native_error=invalid_or_expired_code" in resp.headers["Location"]
    with client.session_transaction() as sess:
        assert "account_id" not in sess


def test_apple_native_signin(app, monkeypatch):
    from dashboard_services import accounts, apple_auth

    monkeypatch.setenv("APPLE_CLIENT_ID", "com.brfantasy.app")
    monkeypatch.setattr(
        apple_auth, "verify_apple_identity_token",
        lambda token: {"sub": "apple-sub-1", "email": "u@example.com"},
    )
    monkeypatch.setattr(
        accounts, "upsert_apple_account",
        lambda sub, email, first_name=None: (42, True),
    )
    monkeypatch.setattr(
        accounts, "get_post_login_destination", lambda account_id: "/dashboard"
    )
    client = app.test_client()
    resp = client.post(
        "/auth/apple/native",
        json={"identity_token": "tok", "first_name": "Kay"},
    )
    assert resp.status_code == 200
    assert resp.get_json() == {"ok": True, "redirect": "/dashboard"}
    with client.session_transaction() as sess:
        assert sess["account_id"] == 42
        assert sess["account_email"] == "u@example.com"


def test_apple_native_not_configured(app, monkeypatch):
    monkeypatch.delenv("APPLE_CLIENT_ID", raising=False)
    client = app.test_client()
    resp = client.post("/auth/apple/native", json={"identity_token": "tok"})
    assert resp.status_code == 503


def test_google_native_callback_redirects_to_scheme(app, monkeypatch):
    import requests as requests_mod
    from google.oauth2 import id_token as google_id_token

    from dashboard_services import accounts, analytics, native_auth

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "secret")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "https://www.brfantasyfootball.com/auth/google/callback")

    class _TokResp:
        def json(self):
            return {"id_token": "raw-id-token"}

    monkeypatch.setattr(requests_mod, "post", lambda *a, **k: _TokResp())
    monkeypatch.setattr(
        google_id_token, "verify_oauth2_token",
        lambda token, req, aud: {
            "sub": "g-sub", "email": "g@example.com",
            "given_name": "Gus", "nonce": "nonce-1",
        },
    )
    monkeypatch.setattr(
        accounts, "upsert_google_account",
        lambda sub, email, first_name=None: (9, False),
    )
    monkeypatch.setattr(analytics, "track_event", lambda *a, **k: None)
    monkeypatch.setattr(
        native_auth, "issue_native_auth_code",
        lambda **kwargs: "CODE42",
    )

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["google_oauth_state"] = "state-1"
        sess["google_oauth_nonce"] = "nonce-1"
        sess["google_pkce_verifier"] = "verifier-1"
        sess["google_oauth_next"] = "/"
        sess["native_auth_provider"] = "google"
    resp = client.get("/auth/google/callback?code=abc&state=state-1")
    assert resp.status_code == 302
    assert resp.headers["Location"] == "brfantasy://auth/callback?code=CODE42"


def test_well_known_files(app):
    client = app.test_client()
    resp = client.get("/.well-known/apple-app-site-association")
    assert resp.status_code == 200
    detail = resp.get_json()["applinks"]["details"][0]
    assert detail["appID"].endswith(".com.brfantasy.app")
    assert detail["paths"] == ["/auth/native/*"]

    resp = client.get("/.well-known/assetlinks.json")
    assert resp.status_code == 200
    target = resp.get_json()[0]["target"]
    assert target["package_name"] == "com.brfantasy.app"
