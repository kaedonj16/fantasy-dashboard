"""Yahoo Phase 1 — token lifecycle & league→owner resolution.

These exercise the plumbing that lets Yahoo data be fetched outside a single
short-lived browser session: the DB-backed, auto-refreshing token accessor, the
league→owner mapping, and the priority order in platform_api._yahoo_token.

The modules under test import the full app stack (flask + pandas + bs4), so the
whole module skips cleanly when that stack isn't installed — matching the other
integration-style tests in this suite.
"""
import types

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("bs4")
yahoo_api = pytest.importorskip("dashboard_services.providers.yahoo_api")
platform_api = pytest.importorskip("dashboard_services.platform_api")


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    """Minimal get_conn() context manager. execute() returns a cursor whose
    fetchall() yields the pre-seeded rows (used for the SELECT); DDL/insert
    execute() calls simply return an empty cursor."""
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        if "SELECT" in sql.upper():
            return _FakeCursor(self._rows)
        return _FakeCursor([])


def _patch_conn(monkeypatch, rows):
    monkeypatch.setattr(yahoo_api, "get_conn", lambda *a, **k: _FakeConn(rows), raising=False)
    # get_conn is imported lazily inside the functions via
    # `from dashboard_services.db import get_conn`, so patch it at the source too.
    import dashboard_services.db as db
    monkeypatch.setattr(db, "get_conn", lambda *a, **k: _FakeConn(rows), raising=False)


# ── get_league_token ────────────────────────────────────────────────────────

def test_get_league_token_returns_first_owner_with_valid_token(monkeypatch):
    _patch_conn(monkeypatch, rows=[{"guid": "G_old"}, {"guid": "G_new"}])
    seen = []

    def fake_valid(guid):
        seen.append(guid)
        return None if guid == "G_old" else "TOK_NEW"

    monkeypatch.setattr(yahoo_api, "get_valid_access_token", fake_valid)
    tok = yahoo_api.get_league_token("L1", 2026)
    assert tok == "TOK_NEW"
    # It should have tried the first owner, found no token, then the second.
    assert seen == ["G_old", "G_new"]


def test_get_league_token_none_when_no_owners(monkeypatch):
    _patch_conn(monkeypatch, rows=[])
    monkeypatch.setattr(yahoo_api, "get_valid_access_token", lambda g: "SHOULD_NOT_BE_USED")
    assert yahoo_api.get_league_token("L1", 2026) is None


def test_get_league_token_empty_league_id_short_circuits(monkeypatch):
    # No DB access at all for an empty league id.
    def boom(*a, **k):
        raise AssertionError("get_conn should not be called for empty league_id")
    monkeypatch.setattr(yahoo_api, "get_conn", boom, raising=False)
    assert yahoo_api.get_league_token("", 2026) is None


# ── save_league_owner ───────────────────────────────────────────────────────

def test_save_league_owner_noops_on_missing_args(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("get_conn should not be called when args are missing")
    monkeypatch.setattr(yahoo_api, "get_conn", boom, raising=False)
    import dashboard_services.db as db
    monkeypatch.setattr(db, "get_conn", boom, raising=False)
    # Neither of these should touch the DB.
    yahoo_api.save_league_owner("", 2026, "G1")
    yahoo_api.save_league_owner("L1", 2026, "")


# ── yahoo_enabled gate ──────────────────────────────────────────────────────

def test_yahoo_enabled_by_default(monkeypatch):
    monkeypatch.delenv("YAHOO_ENABLED", raising=False)
    assert yahoo_api.yahoo_enabled()


def test_yahoo_enabled_can_be_disabled(monkeypatch):
    monkeypatch.setenv("YAHOO_ENABLED", "0")
    assert not yahoo_api.yahoo_enabled()


# ── _yahoo_token priority ───────────────────────────────────────────────────

def test_yahoo_token_prefers_session_guid(monkeypatch):
    from flask import Flask
    app = Flask(__name__)
    app.secret_key = "test"
    monkeypatch.setattr(yahoo_api, "get_valid_access_token",
                        lambda g: "TOK_SESSION" if g == "G1" else None)
    # Should never reach the league-owner path when the session yields a token.
    monkeypatch.setattr(yahoo_api, "get_league_token",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("used league path")))
    with app.test_request_context("/"):
        from flask import session
        session["yahoo_guid"] = "G1"
        assert platform_api._yahoo_token("L1", 2026) == "TOK_SESSION"


def test_yahoo_token_does_not_use_expired_session_bearer(monkeypatch):
    from flask import Flask
    app = Flask(__name__)
    app.secret_key = "test"
    monkeypatch.setattr(yahoo_api, "get_valid_access_token", lambda g: None)
    monkeypatch.setattr(yahoo_api, "get_league_token", lambda *a, **k: "TOK_OWNER")
    with app.test_request_context("/"):
        from flask import session
        session["yahoo_guid"] = "G1"
        session["yahoo_access_token"] = "expired-session-token"
        assert platform_api._yahoo_token("L1", 2026) == "TOK_OWNER"
        assert "yahoo_access_token" not in session


def test_resolve_session_yahoo_token_uses_db_and_clears_session_bearer(monkeypatch):
    from flask import Flask
    app = Flask(__name__)
    app.secret_key = "test"
    monkeypatch.setattr(yahoo_api, "get_valid_access_token",
                        lambda g: "TOK_FRESH" if g == "G1" else None)
    with app.test_request_context("/"):
        from flask import session
        session["yahoo_guid"] = "G1"
        session["yahoo_access_token"] = "expired"
        guid, token = yahoo_api.resolve_session_yahoo_token(session)
        assert (guid, token) == ("G1", "TOK_FRESH")
        # Access token must not remain in the session cookie.
        assert "yahoo_access_token" not in session


def test_resolve_session_yahoo_token_ignores_bearer_without_guid(monkeypatch):
    from flask import Flask
    app = Flask(__name__)
    app.secret_key = "test"
    monkeypatch.setattr(yahoo_api, "get_valid_access_token",
                        lambda g: (_ for _ in ()).throw(AssertionError("no guid")))
    with app.test_request_context("/"):
        from flask import session
        session["yahoo_access_token"] = "orphan-token"
        guid, token = yahoo_api.resolve_session_yahoo_token(session)
        assert (guid, token) == ("", "")
        assert "yahoo_access_token" not in session


def test_yahoo_auth_error_kind_detects_token_expired():
    assert yahoo_api.yahoo_auth_error_kind(
        '401 Client Error: OAuth oauth_problem="token_expired"'
    ) == "expired"
    assert yahoo_api.yahoo_auth_error_kind("403 Forbidden") == "forbidden"
    assert yahoo_api.yahoo_auth_error_kind(
        "You are not allowed to view this page because you are not in this league."
    ) == "forbidden"
    assert yahoo_api.yahoo_auth_error_kind("timeout") == ""


def test_yahoo_token_falls_back_to_league_owner_without_session(monkeypatch):
    # Outside any request context, flask.session access raises RuntimeError, so
    # _yahoo_token must fall through to the league-owner token (the background path).
    monkeypatch.setattr(yahoo_api, "get_valid_access_token", lambda g: None)
    monkeypatch.setattr(yahoo_api, "get_league_token",
                        lambda lid, season: "TOK_OWNER" if lid == "L1" else "")
    assert platform_api._yahoo_token("L1", 2026) == "TOK_OWNER"


def test_yahoo_token_empty_when_nothing_available(monkeypatch):
    monkeypatch.setattr(yahoo_api, "get_valid_access_token", lambda g: None)
    monkeypatch.setattr(yahoo_api, "get_league_token", lambda lid, season: None)
    assert platform_api._yahoo_token("L1", 2026) == ""


# ── _yahoo_get 401 recovery: force-refresh and retry once ─────────────────

import requests as _requests


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise _requests.HTTPError(f"{self.status_code} Client Error")


def _stub_http(monkeypatch, responses):
    """Queue fake responses for requests.get; record the bearer headers."""
    seen = []
    queue = list(responses)

    def fake_get(url, params=None, headers=None, timeout=None):
        seen.append((headers or {}).get("Authorization"))
        return queue.pop(0)

    monkeypatch.setattr(yahoo_api.requests, "get", fake_get)
    yahoo_api._clear_yahoo_request_state()
    return seen


def test_yahoo_get_retries_once_with_force_refreshed_token_on_401(monkeypatch):
    seen = _stub_http(monkeypatch, [
        _Resp(401, text='oauth_problem="token_expired"'),
        _Resp(200, {"fantasy_content": {"league": []}}),
    ])
    monkeypatch.setattr(
        yahoo_api, "_force_refreshed_token", lambda path, tok: "TOK_FRESH")
    out = yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307110")
    assert out == {"fantasy_content": {"league": []}}
    assert seen == ["Bearer TOK_STALE", "Bearer TOK_FRESH"]


def test_yahoo_get_raises_original_401_when_refresh_yields_nothing(monkeypatch):
    seen = _stub_http(monkeypatch, [_Resp(401, text="token_expired")])
    monkeypatch.setattr(yahoo_api, "_force_refreshed_token", lambda path, tok: "")
    with pytest.raises(_requests.HTTPError):
        yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307111")
    # No retry is attempted without a different token.
    assert seen == ["Bearer TOK_STALE"]


def test_yahoo_get_does_not_loop_when_refreshed_token_also_401s(monkeypatch):
    seen = _stub_http(monkeypatch, [_Resp(401), _Resp(401)])
    monkeypatch.setattr(
        yahoo_api, "_force_refreshed_token", lambda path, tok: "TOK_FRESH")
    with pytest.raises(_requests.HTTPError):
        yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307112")
    assert seen == ["Bearer TOK_STALE", "Bearer TOK_FRESH"]


def test_force_refreshed_token_uses_token_owner_with_force_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(yahoo_api, "_guid_for_access_token", lambda tok: "G1")

    def fake_valid(guid, *, force_refresh=False):
        calls.append((guid, force_refresh))
        return "TOK_NEW"

    monkeypatch.setattr(yahoo_api, "get_valid_access_token", fake_valid)
    # Non-league path: only the token's own account is a candidate.
    assert yahoo_api._force_refreshed_token("users;use_login=1", "TOK_OLD") == "TOK_NEW"
    assert calls == [("G1", True)]


def test_force_refreshed_token_empty_when_refresh_returns_same_token(monkeypatch):
    monkeypatch.setattr(yahoo_api, "_guid_for_access_token", lambda tok: "G1")
    monkeypatch.setattr(
        yahoo_api, "get_valid_access_token", lambda g, *, force_refresh=False: "TOK_OLD")
    assert yahoo_api._force_refreshed_token("users;use_login=1", "TOK_OLD") == ""
