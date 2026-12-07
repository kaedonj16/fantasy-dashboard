"""Default league storage, opening resolution, the /api/default-league
endpoint, and the signed-in index route's picker behavior.

The account helpers are exercised against a fake connection (the suite's
established pattern in test_account_league_resolution.py); the route
tests use the offline full-app client.
"""
from contextlib import contextmanager

import pytest

pytest.importorskip("flask")
pytest.importorskip("requests")
pytest.importorskip("pandas")

from dashboard_services import accounts


class _Conn:
    """Minimal stand-in for the psycopg connection the helpers use."""

    def __init__(self, account_row=None, owned_rows=None):
        self.account_row = account_row
        self.owned_rows = owned_rows or []
        self.writes = []
        self._sql = ""

    def execute(self, sql, args=()):
        self._sql = sql
        self.writes.append((sql, args))
        return self

    def fetchone(self):
        if "FROM user_leagues" in self._sql:
            return self.owned_rows[0] if self.owned_rows else None
        return self.account_row

    def fetchall(self):
        return self.owned_rows

    def commit(self):
        pass


def _patch_db(monkeypatch, conn):
    @contextmanager
    def _get_conn():
        yield conn

    monkeypatch.setattr(accounts, "init_accounts_tables", lambda: None)
    monkeypatch.setattr("dashboard_services.db.get_conn", _get_conn)


_LEAGUES = [
    {"platform": "sleeper", "league_id": "A", "season": 2026, "name": "Alpha"},
    {"platform": "espn", "league_id": "B", "season": 2026, "name": "Beta"},
]


# ── set / clear ──────────────────────────────────────────────────────────────

def test_set_default_league_requires_ownership(monkeypatch):
    conn = _Conn(owned_rows=[])
    _patch_db(monkeypatch, conn)
    assert accounts.set_default_league(7, "sleeper", "nope", 2026) is False
    assert not any("UPDATE accounts" in sql for sql, _ in conn.writes)


def test_set_default_league_stores_the_owned_rows_season(monkeypatch):
    conn = _Conn(owned_rows=[{"season": 2026}, {"season": 2025}])
    _patch_db(monkeypatch, conn)
    assert accounts.set_default_league(7, "sleeper", "A", 0) is True
    update = next(args for sql, args in conn.writes if "UPDATE accounts" in sql)
    assert update == ("sleeper", "A", 2026, 7)


def test_set_default_league_honors_a_matching_caller_season(monkeypatch):
    conn = _Conn(owned_rows=[{"season": 2026}, {"season": 2025}])
    _patch_db(monkeypatch, conn)
    assert accounts.set_default_league(7, "sleeper", "A", 2025) is True
    update = next(args for sql, args in conn.writes if "UPDATE accounts" in sql)
    assert update[2] == 2025


def test_clear_default_league_nulls_the_columns(monkeypatch):
    conn = _Conn()
    _patch_db(monkeypatch, conn)
    assert accounts.clear_default_league(7) is True
    sql = next(sql for sql, _ in conn.writes if "UPDATE accounts" in sql)
    assert "default_league_id=NULL" in sql


# ── resolution ───────────────────────────────────────────────────────────────

def test_default_resolution_ignores_a_league_no_longer_owned(monkeypatch):
    conn = _Conn(account_row={
        "default_platform": "sleeper", "default_league_id": "gone",
        "default_season": 2026,
    })
    _patch_db(monkeypatch, conn)
    assert accounts.get_default_league(7, _LEAGUES) is None
    assert accounts.resolve_opening_league(7, _LEAGUES) is None


def test_default_resolution_survives_a_season_rollover(monkeypatch):
    conn = _Conn(account_row={
        "default_platform": "espn", "default_league_id": "B",
        "default_season": 2025,
    })
    _patch_db(monkeypatch, conn)
    chosen = accounts.get_default_league(7, _LEAGUES)
    assert chosen is not None and chosen["league_id"] == "B"


# ── post-login destination ───────────────────────────────────────────────────

def _destination(monkeypatch, default_row):
    conn = _Conn(account_row=default_row)
    _patch_db(monkeypatch, conn)
    monkeypatch.setattr(accounts, "resolve_account_leagues", lambda _id: list(_LEAGUES))
    return accounts.get_post_login_destination(7)


def test_destination_default_beats_everything_else(monkeypatch):
    dest = _destination(monkeypatch, {
        "default_platform": "espn", "default_league_id": "B",
        "default_season": 2026,
    })
    assert dest == "/espn/2026/B/dashboard"


def test_destination_multi_league_no_default_is_the_picker(monkeypatch):
    dest = _destination(monkeypatch, {
        "default_platform": None, "default_league_id": None,
        "default_season": None,
    })
    assert dest == "/"


def test_destination_single_league_goes_straight_in(monkeypatch):
    conn = _Conn(account_row={
        "default_platform": None, "default_league_id": None,
        "default_season": None,
    })
    _patch_db(monkeypatch, conn)
    monkeypatch.setattr(accounts, "resolve_account_leagues",
                        lambda _id: [dict(_LEAGUES[0])])
    assert accounts.get_post_login_destination(7) == "/sleeper/2026/A/dashboard"


def test_destination_no_leagues_is_none(monkeypatch):
    conn = _Conn(account_row=None)
    _patch_db(monkeypatch, conn)
    monkeypatch.setattr(accounts, "resolve_account_leagues", lambda _id: [])
    assert accounts.get_post_login_destination(7) is None


# ── /api/default-league ──────────────────────────────────────────────────────

def _api_client(monkeypatch, set_result=True):
    import flask

    from routes.league_meta_bp import league_meta_bp

    calls = []
    monkeypatch.setattr(
        accounts, "set_default_league",
        lambda *a: calls.append(("set", a)) or set_result)
    monkeypatch.setattr(
        accounts, "clear_default_league",
        lambda *a: calls.append(("clear", a)) or True)
    monkeypatch.setattr(
        accounts, "get_default_league",
        lambda _id: {"platform": "espn", "league_id": "B", "season": 2026})
    app = flask.Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(league_meta_bp)
    return app.test_client(), calls


def test_api_default_league_requires_sign_in(monkeypatch):
    client, _calls = _api_client(monkeypatch)
    resp = client.post("/api/default-league", json={"platform": "espn", "league_id": "B"})
    assert resp.status_code == 401


def test_api_default_league_set_owned(monkeypatch):
    client, calls = _api_client(monkeypatch)
    with client.session_transaction() as session:
        session["account_id"] = 7
    resp = client.post(
        "/api/default-league",
        json={"platform": "espn", "league_id": "B", "season": 2026})
    assert resp.status_code == 200
    assert resp.get_json()["default"]["league_id"] == "B"
    assert calls and calls[0][0] == "set"


def test_api_default_league_set_unowned_is_404(monkeypatch):
    client, _calls = _api_client(monkeypatch, set_result=False)
    with client.session_transaction() as session:
        session["account_id"] = 7
    resp = client.post(
        "/api/default-league",
        json={"platform": "espn", "league_id": "not-mine", "season": 2026})
    assert resp.status_code == 404


def test_api_default_league_clear(monkeypatch):
    client, calls = _api_client(monkeypatch)
    with client.session_transaction() as session:
        session["account_id"] = 7
    resp = client.post("/api/default-league", json={})
    assert resp.status_code == 200
    assert resp.get_json()["default"] is None
    assert calls and calls[0][0] == "clear"


# ── index route ──────────────────────────────────────────────────────────────

def _index_setup(monkeypatch, leagues, default):
    monkeypatch.setattr(accounts, "resolve_account_leagues",
                        lambda _id: list(leagues))
    monkeypatch.setattr(accounts, "get_default_league",
                        lambda _id, _leagues=None: default)


def _signed_in(client, **session_values):
    with client.session_transaction() as session:
        session["account_id"] = 42
        for key, value in session_values.items():
            session[key] = value


def test_index_multi_league_no_default_serves_picker(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, None)
    _signed_in(offline_client, last_league_id="A",
               last_platform="sleeper", last_season=2026)
    resp = offline_client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "lp-backdrop" in body
    assert "Alpha" in body and "Beta" in body


def test_index_with_default_redirects_to_it(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, dict(_LEAGUES[1]))
    _signed_in(offline_client, last_league_id="A",
               last_platform="sleeper", last_season=2026)
    resp = offline_client.get("/")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/espn/2026/B/dashboard")


def test_index_single_league_goes_straight_in(offline_client, monkeypatch):
    _index_setup(monkeypatch, [_LEAGUES[0]], None)
    _signed_in(offline_client)
    resp = offline_client.get("/")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/sleeper/2026/A/dashboard")


def test_index_next_wins_over_picker_and_default(offline_client, monkeypatch):
    _index_setup(monkeypatch, _LEAGUES, dict(_LEAGUES[1]))
    _signed_in(offline_client)
    resp = offline_client.get("/?next=/portfolio")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/portfolio")
