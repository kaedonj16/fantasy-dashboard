"""Yahoo reconnect prompt: a dead-refresh-token 401 must flag the connection.

Regression for Kaedon's Yahoo league 1307110 (2026-12-08): the league 401'd
on every load, yet the league picker and My Leagues showed it as a healthy
7-5 league and the league page showed only a generic "Temporarily
unavailable" -- no reconnect prompt anywhere.

Root cause chain pinned here:

1. Every prompt surface reads ``connection_status == "reauth_required"``
   from ``fantasy_provider_connections`` (via ``list_user_leagues``), but
   Yahoo leagues attach with ``provider_connection_id = NULL`` (tokens live
   in ``yahoo_oauth_tokens``), so the status always defaulted to
   "connected", and ``_yahoo_get`` marked nothing on an unrecoverable 401.
2. The tests that existed were renderer-only: they hand-fed
   ``needs_reconnect`` / ``"reauth_required"`` shapes production never
   produced for Yahoo.

These tests feed the REAL production shape instead: a Yahoo user_leagues
row attached the old way (NULL provider_connection_id), driven through the
real marking / listing / picker / summary functions against a stateful
fake DB whose rows mirror the real table shapes.
"""
import json

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("bs4")

import requests as _requests  # noqa: E402

import dashboard_services.accounts as accounts  # noqa: E402
import dashboard_services.db as db  # noqa: E402
from dashboard_services.providers import yahoo_api  # noqa: E402


# ── Stateful fake DB (rows mirror the real table shapes) ───────────────────

class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeDB:
    def __init__(self):
        self.user_leagues = []       # user_leagues rows (dicts)
        self.connections = []        # fantasy_provider_connections rows
        self.identities = []         # account_identities rows
        self.summary_cache = {}      # portfolio_summary_cache keyed rows
        self._next_conn_id = 100

    # -- connection context manager -------------------------------------
    def get_conn(self):
        return _FakeConn(self)


class _FakeConn:
    def __init__(self, db_):
        self._db = db_

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def commit(self):
        pass

    def execute(self, sql, params=None):
        db_ = self._db
        s = " ".join(str(sql).split()).lower()
        p = params or ()

        if s.startswith("select distinct account_id, season from user_leagues"):
            rows = [
                {"account_id": r["account_id"], "season": r["season"]}
                for r in db_.user_leagues
                if r["platform"] == "yahoo" and r["league_id"] == str(p[0])
            ]
            return _Cursor(rows)

        if s.startswith("insert into fantasy_provider_connections"):
            db_._next_conn_id += 1
            row = {
                "id": db_._next_conn_id, "account_id": int(p[0]),
                "provider": "yahoo", "connection_method": "oauth",
                "status": "connected", "last_error_code": None,
                "last_synced_at": None, "last_successful_sync_at": None,
            }
            db_.connections.append(row)
            return _Cursor([{"id": row["id"]}])

        if s.startswith("select id from fantasy_provider_connections"):
            rows = [
                {"id": c["id"]} for c in db_.connections
                if c["account_id"] == int(p[0]) and c["provider"] == "yahoo"
                and c["connection_method"] == "oauth"
            ]
            return _Cursor(rows[:1])

        if s.startswith("update user_leagues set provider_connection_id"):
            if "league_id=%s" in s:
                cid, acct, league_id = int(p[0]), int(p[1]), str(p[2])
                for r in db_.user_leagues:
                    if (r["account_id"] == acct and r["platform"] == "yahoo"
                            and r["league_id"] == league_id):
                        r["provider_connection_id"] = cid
            else:
                cid, acct = int(p[0]), int(p[1])
                for r in db_.user_leagues:
                    if (r["account_id"] == acct and r["platform"] == "yahoo"
                            and r["provider_connection_id"] is None):
                        r["provider_connection_id"] = cid
            return _Cursor([])

        if s.startswith("update fantasy_provider_connections"):
            if "status='reauth_required'" in s:
                error_code, cid = p[0], int(p[1])
                for c in db_.connections:
                    if c["id"] == cid:
                        c["status"] = "reauth_required"
                        c["last_error_code"] = error_code
            elif "status='connected'" in s:
                cid = int(p[0])
                for c in db_.connections:
                    if c["id"] == cid:
                        c["status"] = "connected"
                        c["last_error_code"] = None
            return _Cursor([])

        if s.startswith("select account_id from account_identities"):
            rows = [
                {"account_id": i["account_id"]} for i in db_.identities
                if i["platform"] == "yahoo" and i["platform_user_id"] == str(p[0])
            ]
            return _Cursor(rows)

        if s.startswith("select c.status, c.last_error_code"):
            acct, platform, league_id, season = int(p[0]), p[1], str(p[2]), int(p[3])
            for r in db_.user_leagues:
                if (r["account_id"] == acct and r["platform"] == platform
                        and r["league_id"] == league_id and r["season"] == season):
                    conn = next(
                        (c for c in db_.connections
                         if c["id"] == r["provider_connection_id"]), None)
                    return _Cursor([{
                        "status": conn["status"] if conn else None,
                        "last_error_code": conn["last_error_code"] if conn else None,
                    }])
            return _Cursor([])

        if "connection_status" in s:  # list_user_leagues
            acct = int(p[0])
            out = []
            for r in db_.user_leagues:
                if r["account_id"] != acct:
                    continue
                conn = next(
                    (c for c in db_.connections
                     if c["id"] == r["provider_connection_id"]), None)
                out.append({
                    "platform": r["platform"], "league_id": r["league_id"],
                    "season": r["season"], "team_id": r["team_id"],
                    "name": r["name"], "added_at": None,
                    "is_favorite": False, "favorited_at": None,
                    "connection_status": conn["status"] if conn else None,
                    "last_synced_at": None, "last_successful_sync_at": None,
                    "last_error_code": conn["last_error_code"] if conn else None,
                })
            return _Cursor(out)

        if "from accounts where id=%s" in s:  # _default_ref: no default set
            return _Cursor([])

        if s.startswith("insert into portfolio_summary_cache"):
            key = (int(p[0]), p[1], str(p[2]), int(p[3]))
            db_.summary_cache[key] = json.loads(p[4])
            return _Cursor([])

        if s.startswith("select summary from portfolio_summary_cache"):
            key = (int(p[0]), p[1], str(p[2]), int(p[3]))
            hit = db_.summary_cache.get(key)
            return _Cursor([{"summary": hit}] if hit is not None else [])

        return _Cursor([])


@pytest.fixture()
def fake_db(monkeypatch):
    fake = _FakeDB()
    # The old-way Yahoo attach: a user_leagues row with NO connection link.
    fake.user_leagues.append({
        "account_id": 7, "platform": "yahoo", "league_id": "1307110",
        "season": 2026, "team_id": "4", "name": "Yahoo H2H-Pts 1307110",
        "provider_connection_id": None,
    })
    fake.identities.append({
        "account_id": 7, "platform": "yahoo", "platform_user_id": "GUID1",
    })
    monkeypatch.setattr(db, "get_conn", fake.get_conn)
    monkeypatch.setattr(accounts, "_TABLES_READY", True)
    return fake


# ── Marking lands for a league attached the old way ────────────────────────

def test_old_way_yahoo_league_starts_connected(fake_db):
    leagues = accounts.list_user_leagues(7)
    assert leagues[0]["connection_status"] == "connected"
    status = accounts.league_connection_status(7, "yahoo", "1307110", 2026)
    assert status["status"] == "connected"


def test_mark_yahoo_reauth_lands_on_old_way_league(fake_db):
    marked = accounts.mark_yahoo_reauth_required(
        "1307110", season=2026, error_code="yahoo_auth_rejected")
    assert marked == [7]
    # The mark linked the previously unlinked row to a connection row.
    assert fake_db.user_leagues[0]["provider_connection_id"] is not None
    assert fake_db.connections[0]["status"] == "reauth_required"
    # ...and the existing readers now report it.
    leagues = accounts.list_user_leagues(7)
    assert leagues[0]["connection_status"] == "reauth_required"
    status = accounts.league_connection_status(7, "yahoo", "1307110", 2026)
    assert status["status"] == "reauth_required"
    assert status["error_code"] == "yahoo_auth_rejected"


def test_mark_yahoo_reauth_season_hint_mismatch_still_marks(fake_db):
    # The season derived from a Yahoo game key can disagree with the stored
    # row (e.g. an "nfl" key read in a new year); the league must still flag.
    marked = accounts.mark_yahoo_reauth_required("1307110", season=2025)
    assert marked == [7]
    assert accounts.list_user_leagues(7)[0]["connection_status"] == "reauth_required"


def test_picker_row_needs_reconnect_after_marking(fake_db):
    from dashboard_services.league_picker import build_picker_rows
    rows, _default = build_picker_rows(7)
    assert rows[0]["needs_reconnect"] is False
    accounts.mark_yahoo_reauth_required("1307110", season=2026)
    rows, _default = build_picker_rows(7)
    assert rows[0]["platform"] == "yahoo"
    assert rows[0]["needs_reconnect"] is True


def test_portfolio_summary_reconnect_required_after_marking(fake_db):
    from dashboard_services.portfolio_summary import (
        build_league_summary, get_cached_summary,
    )
    accounts.mark_yahoo_reauth_required("1307110", season=2026)
    membership = accounts.list_user_leagues(7)[0]

    def _loader(*a, **k):
        raise AssertionError("context must not load for a reauth league")

    result = build_league_summary(7, membership, _loader)
    assert result["state"] == "reconnect_required"
    # Persisted, so cache readers stop serving the last "ready" summary.
    cached = get_cached_summary(7, "yahoo", "1307110", 2026)
    assert cached is not None and cached["state"] == "reconnect_required"


def test_clear_yahoo_reauth_via_guid(fake_db):
    accounts.mark_yahoo_reauth_required("1307110", season=2026)
    cleared = accounts.clear_yahoo_reauth_required(guid="GUID1")
    assert cleared == [7]
    assert accounts.list_user_leagues(7)[0]["connection_status"] == "connected"
    status = accounts.league_connection_status(7, "yahoo", "1307110", 2026)
    assert status["status"] == "connected"


# ── _yahoo_get: marking side effect on unrecoverable 401 only ──────────────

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
    queue = list(responses)

    def fake_get(url, params=None, headers=None, timeout=None):
        return queue.pop(0)

    monkeypatch.setattr(yahoo_api.requests, "get", fake_get)
    yahoo_api._clear_yahoo_request_state()


def _mark_spy(monkeypatch):
    calls = []
    monkeypatch.setattr(
        accounts, "mark_yahoo_reauth_required",
        lambda league_id, season=None, error_code=None: calls.append(
            (league_id, season, error_code)) or [])
    return calls


def test_yahoo_get_unrecoverable_401_marks_reauth(monkeypatch):
    _stub_http(monkeypatch, [_Resp(401, text="token_expired")])
    monkeypatch.setattr(yahoo_api, "_force_refreshed_token", lambda path, tok: "")
    calls = _mark_spy(monkeypatch)
    with pytest.raises(yahoo_api.YahooAuthExpired):
        yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307110")
    assert calls == [("1307110", 2026, "yahoo_auth_rejected")]


def test_yahoo_get_auth_expired_is_still_an_http_error(monkeypatch):
    # Callers that treat Yahoo failures as plain requests.HTTPError (the
    # hollow-build guard, classify_failure, ...) must keep working.
    _stub_http(monkeypatch, [_Resp(401, text="token_expired")])
    monkeypatch.setattr(yahoo_api, "_force_refreshed_token", lambda path, tok: "")
    _mark_spy(monkeypatch)
    with pytest.raises(_requests.HTTPError):
        yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307110")


def test_yahoo_get_recovered_401_does_not_mark(monkeypatch):
    _stub_http(monkeypatch, [
        _Resp(401, text="token_expired"),
        _Resp(200, {"fantasy_content": {"league": []}}),
    ])
    monkeypatch.setattr(
        yahoo_api, "_force_refreshed_token", lambda path, tok: "TOK_FRESH")
    calls = _mark_spy(monkeypatch)
    out = yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307110")
    assert out == {"fantasy_content": {"league": []}}
    assert calls == []


def test_yahoo_get_refreshed_token_also_401s_marks(monkeypatch):
    _stub_http(monkeypatch, [_Resp(401), _Resp(401)])
    monkeypatch.setattr(
        yahoo_api, "_force_refreshed_token", lambda path, tok: "TOK_FRESH")
    calls = _mark_spy(monkeypatch)
    with pytest.raises(yahoo_api.YahooAuthExpired):
        yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307110")
    assert calls == [("1307110", 2026, "yahoo_auth_rejected")]


def test_yahoo_get_500_does_not_mark(monkeypatch):
    _stub_http(monkeypatch, [_Resp(500, text="server error")])
    monkeypatch.setattr(
        yahoo_api, "_force_refreshed_token",
        lambda path, tok: (_ for _ in ()).throw(AssertionError("no refresh on 500")))
    calls = _mark_spy(monkeypatch)
    with pytest.raises(_requests.HTTPError) as excinfo:
        yahoo_api._yahoo_get("TOK", "league/470.l.1307110")
    assert not isinstance(excinfo.value, yahoo_api.YahooAuthExpired)
    assert calls == []


def test_yahoo_get_marking_failure_never_masks_the_401(monkeypatch):
    _stub_http(monkeypatch, [_Resp(401, text="token_expired")])
    monkeypatch.setattr(yahoo_api, "_force_refreshed_token", lambda path, tok: "")

    def _boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(accounts, "mark_yahoo_reauth_required", _boom)
    with pytest.raises(yahoo_api.YahooAuthExpired):
        yahoo_api._yahoo_get("TOK_STALE", "league/470.l.1307110")


# ── save_tokens clears the flag (reconnect / successful refresh) ───────────

class _BareConn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        return _Cursor([])

    def commit(self):
        pass


def test_save_tokens_clears_reauth_flag(monkeypatch):
    monkeypatch.setattr(db, "get_conn", lambda *a, **k: _BareConn())
    cleared = []
    monkeypatch.setattr(
        accounts, "clear_yahoo_reauth_required",
        lambda account_id=None, guid=None: cleared.append(guid) or [])
    yahoo_api.save_tokens("GUID1", "TOK_NEW", "REFRESH_NEW", 3600)
    assert cleared == ["GUID1"]


def test_save_tokens_survives_clearing_failure(monkeypatch):
    monkeypatch.setattr(db, "get_conn", lambda *a, **k: _BareConn())

    def _boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(accounts, "clear_yahoo_reauth_required", _boom)
    # Must not raise: the token save is the important part.
    yahoo_api.save_tokens("GUID1", "TOK_NEW", "REFRESH_NEW", 3600)
