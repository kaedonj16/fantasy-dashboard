"""Yahoo reconnect must actually clear the reconnect state (2026-12-14).

Follow-up to test_yahoo_reauth_prompt.py (PR #3511). Kaedon reconnected
Yahoo on the site and the prompt "didn't work fully": the league could load
again, but surfaces kept saying reconnect. The audited failure chain:

1. Yahoo's token response usually omits xoauth_yahoo_guid, so the OAuth
   callback falls back to a synthetic ``ytok_<hash(token)>`` guid.
   save_tokens clears reauth_required by resolving that guid through
   account_identities -- a synthetic guid matches no identity row, so the
   clear silently no-ops and the flag NEVER clears on this path.
2. A re-consent response that omits the refresh token overwrote the stored
   refresh token with "", so the reconnect died again ~1 hour later.
3. add_user_league never set provider_connection_id, leaving Yahoo rows
   attached the old way (NULL) even after a fresh link.
4. The persisted reconnect_required portfolio summary (stored by
   build_league_summary since #3511) was never invalidated on reconnect,
   and the league picker reads it with no freshness check.

These tests drive the REAL callback / save_tokens / add_user_league /
summary-cache functions against a stateful fake DB whose rows mirror the
real table shapes, with the callback running under a synthetic guid
exactly as production does.
"""
import hashlib
import json

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("bs4")

import dashboard_services.accounts as accounts  # noqa: E402
import dashboard_services.db as db  # noqa: E402
import dashboard_services.portfolio_summary as portfolio_summary  # noqa: E402
from dashboard_services.providers import yahoo_api  # noqa: E402


# ── Stateful fake DB (rows mirror the real table shapes) ───────────────────

class _Cursor:
    def __init__(self, rows, rowcount=0):
        self._rows = rows
        self.rowcount = rowcount

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeDB:
    def __init__(self):
        self.user_leagues = []    # user_leagues rows (dicts)
        self.connections = []     # fantasy_provider_connections rows
        self.identities = []      # account_identities rows
        self.tokens = {}          # yahoo_oauth_tokens by guid
        self.summary_cache = {}   # portfolio_summary_cache keyed rows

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

        # ── yahoo_oauth_tokens (save_tokens upsert) ──
        if s.startswith("insert into yahoo_oauth_tokens"):
            guid, access, refresh, expires_at = p[0], p[1], p[2], p[3]
            existing = db_.tokens.get(guid)
            if existing is not None:
                # The production ON CONFLICT clause:
                # refresh = COALESCE(NULLIF(EXCLUDED.refresh, ''), stored)
                if refresh == "":
                    refresh = existing["refresh_token"]
                existing.update(access_token=access, refresh_token=refresh,
                                expires_at=expires_at)
            else:
                db_.tokens[guid] = {
                    "access_token": access, "refresh_token": refresh,
                    "expires_at": expires_at,
                }
            return _Cursor([])

        if s.startswith("select access_token, refresh_token, expires_at from yahoo_oauth_tokens"):
            row = db_.tokens.get(p[0])
            return _Cursor([row] if row else [])

        # ── account_identities ──
        if s.startswith("select account_id from account_identities"):
            # clear: params (guid,) with platform literal in SQL;
            # link_platform_identity: params (platform, guid).
            guid = str(p[-1])
            rows = [
                {"account_id": i["account_id"]} for i in db_.identities
                if i["platform"] == "yahoo" and i["platform_user_id"] == guid
            ]
            return _Cursor(rows)
        if s.startswith("insert into account_identities"):
            db_.identities.append({
                "account_id": int(p[0]), "platform": p[1],
                "platform_user_id": str(p[2]),
            })
            return _Cursor([])
        if s.startswith("update account_identities"):
            return _Cursor([])

        # ── fantasy_provider_connections ──
        if s.startswith("select id from fantasy_provider_connections"):
            rows = [
                {"id": c["id"]} for c in db_.connections
                if c["account_id"] == int(p[0]) and c["provider"] == "yahoo"
                and c["connection_method"] == "oauth"
            ]
            return _Cursor(rows[:1])
        if s.startswith("update fantasy_provider_connections"):
            if "status='connected'" in s:
                cid = int(p[0])
                for c in db_.connections:
                    if c["id"] == cid:
                        c["status"] = "connected"
                        c["last_error_code"] = None
            return _Cursor([])

        # ── user_leagues ──
        if s.startswith("delete from user_league_exclusions"):
            return _Cursor([])
        if s.startswith("insert into user_leagues"):
            acct, platform, league_id, season = int(p[0]), p[1], str(p[2]), p[3]
            team_id, name, conn_id = p[4], p[5], p[6]
            for r in db_.user_leagues:
                if (r["account_id"] == acct and r["platform"] == platform
                        and r["league_id"] == league_id and r["season"] == season):
                    # ON CONFLICT ... COALESCE(EXCLUDED.x, existing.x)
                    r["team_id"] = team_id if team_id is not None else r["team_id"]
                    r["name"] = name if name is not None else r["name"]
                    if conn_id is not None:
                        r["provider_connection_id"] = conn_id
                    return _Cursor([])
            db_.user_leagues.append({
                "account_id": acct, "platform": platform,
                "league_id": league_id, "season": season,
                "team_id": team_id, "name": name,
                "provider_connection_id": conn_id,
            })
            return _Cursor([])
        if s.startswith("update user_leagues set provider_connection_id"):
            cid, acct = int(p[0]), int(p[1])
            for r in db_.user_leagues:
                if (r["account_id"] == acct and r["platform"] == "yahoo"
                        and r["provider_connection_id"] is None):
                    r["provider_connection_id"] = cid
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

        # ── portfolio_summary_cache ──
        if s.startswith("insert into portfolio_summary_cache"):
            key = (int(p[0]), p[1], str(p[2]), int(p[3]))
            db_.summary_cache[key] = json.loads(p[4])
            return _Cursor([])
        if s.startswith("select summary from portfolio_summary_cache"):
            key = (int(p[0]), p[1], str(p[2]), int(p[3]))
            hit = db_.summary_cache.get(key)
            return _Cursor([{"summary": hit}] if hit is not None else [])
        if s.startswith("delete from portfolio_summary_cache"):
            acct, platform = int(p[0]), p[1]
            doomed = [
                k for k, v in db_.summary_cache.items()
                if k[0] == acct and k[1] == platform
                and isinstance(v, dict) and v.get("state") == "reconnect_required"
            ]
            for k in doomed:
                del db_.summary_cache[k]
            return _Cursor([], rowcount=len(doomed))

        return _Cursor([])


@pytest.fixture()
def fake_db(monkeypatch):
    fake = _FakeDB()
    # Production shape for Kaedon's account 7 / league 1307110 after #3511
    # marked the dead connection: connection row reauth_required, league
    # row linked to it, identity under the REAL Yahoo guid -- while the
    # reconnect callback will run under a synthetic ytok_ guid.
    fake.connections.append({
        "id": 101, "account_id": 7, "provider": "yahoo",
        "connection_method": "oauth", "status": "reauth_required",
        "last_error_code": "yahoo_auth_rejected",
    })
    fake.user_leagues.append({
        "account_id": 7, "platform": "yahoo", "league_id": "1307110",
        "season": 2026, "team_id": "4", "name": "Yahoo H2H-Pts 1307110",
        "provider_connection_id": 101,
    })
    fake.identities.append({
        "account_id": 7, "platform": "yahoo", "platform_user_id": "REALGUID",
    })
    # The persisted reconnect_required summary #3511's build stored.
    fake.summary_cache[(7, "yahoo", "1307110", 2026)] = {
        "platform": "yahoo", "league_id": "1307110", "season": 2026,
        "state": "reconnect_required",
    }
    monkeypatch.setattr(db, "get_conn", fake.get_conn)
    monkeypatch.setattr(accounts, "_TABLES_READY", True)
    # add_user_league's analytics call must not reach a real DB.
    monkeypatch.setattr(
        "dashboard_services.analytics.track_event", lambda *a, **k: None)
    monkeypatch.setattr(
        "dashboard_services.analytics.ensure_anon_session_id", lambda *a, **k: None)
    return fake


def _synthetic_guid(refresh_token):
    return "ytok_" + hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()[:32]


# ── 1. Synthetic-guid reconnect still clears reauth_required ───────────────

def test_guid_only_clear_noops_under_synthetic_guid(fake_db):
    # Pins the bug itself: the pre-fix clear path (guid resolution, as
    # save_tokens performs it) cannot clear under a synthetic guid.
    cleared = accounts.clear_yahoo_reauth_required(
        guid=_synthetic_guid("REFRESH_NEW"))
    assert cleared == []
    assert fake_db.connections[0]["status"] == "reauth_required"


def test_callback_with_synthetic_guid_clears_reauth_and_cache(fake_db, monkeypatch):
    import flask
    from routes.auth_bp import auth_bp

    # Yahoo's re-consent response: NO guid, NO refresh token.
    monkeypatch.setattr(
        yahoo_api, "exchange_code_for_tokens",
        lambda code: {"access_token": "TOK_NEW", "expires_in": 3600})
    monkeypatch.setattr(yahoo_api, "get_login_guid", lambda *a, **k: "")
    monkeypatch.setattr(yahoo_api, "save_league_owner", lambda *a, **k: None)
    monkeypatch.setattr(
        yahoo_api, "resolve_league_key",
        lambda *a, **k: {"status": "found", "season": 2026,
                         "name": "Yahoo H2H-Pts 1307110"})
    monkeypatch.setattr(yahoo_api, "get_login_team_id", lambda *a, **k: "4")
    monkeypatch.setattr(
        "dashboard_services.api.get_nfl_state", lambda: {"season": 2026})

    app = flask.Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(auth_bp)
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["yahoo_oauth_state"] = "state"
            sess["yahoo_oauth_ctx"] = {"league_id": "1307110", "team_name": ""}
            sess["account_id"] = 7
        resp = client.get("/auth/yahoo/callback?code=code&state=state")
    assert resp.status_code == 302
    assert "/yahoo/2026/1307110/dashboard" in resp.headers["Location"]

    # The token row landed under the synthetic guid (production behavior)...
    synthetic = _synthetic_guid("TOK_NEW")  # hash falls back to access token
    assert synthetic in fake_db.tokens
    # ...the guid-only clear inside save_tokens no-oped (no identity row)...
    # ...but the callback's explicit account_id clear landed:
    assert fake_db.connections[0]["status"] == "connected"
    assert fake_db.connections[0]["last_error_code"] is None
    assert accounts.list_user_leagues(7)[0]["connection_status"] == "connected"
    # League row stayed linked to the connection row.
    assert fake_db.user_leagues[0]["provider_connection_id"] == 101
    # And the stale reconnect_required summary is gone, so the picker
    # (which reads the cache with no freshness check) stops flagging it.
    assert (7, "yahoo", "1307110", 2026) not in fake_db.summary_cache


# ── 2. Empty refresh token never clobbers the stored one ───────────────────

def test_save_tokens_empty_refresh_keeps_stored_refresh(fake_db):
    yahoo_api.save_tokens("GUID1", "TOK_1", "REFRESH_GOOD", 3600)
    # Re-consent response omits the refresh token entirely.
    yahoo_api.save_tokens("GUID1", "TOK_2", "", 3600)
    stored = yahoo_api.load_tokens("GUID1")
    assert stored["access_token"] == "TOK_2"
    assert stored["refresh_token"] == "REFRESH_GOOD"


def test_save_tokens_new_refresh_replaces_stored(fake_db):
    yahoo_api.save_tokens("GUID1", "TOK_1", "REFRESH_OLD", 3600)
    yahoo_api.save_tokens("GUID1", "TOK_2", "REFRESH_NEW", 3600)
    assert yahoo_api.load_tokens("GUID1")["refresh_token"] == "REFRESH_NEW"


# ── 3. add_user_league links the Yahoo connection row ──────────────────────

def test_add_user_league_sets_provider_connection_id(fake_db):
    fake_db.user_leagues.clear()
    accounts.add_user_league(7, "yahoo", "1307110", season=2026,
                             team_id="4", name="Yahoo H2H-Pts 1307110")
    assert fake_db.user_leagues[0]["provider_connection_id"] == 101


def test_add_user_league_conflict_update_links_null_row(fake_db):
    fake_db.user_leagues[0]["provider_connection_id"] = None
    accounts.add_user_league(7, "yahoo", "1307110", season=2026, team_id="4")
    assert fake_db.user_leagues[0]["provider_connection_id"] == 101


def test_add_user_league_no_connection_row_stays_null(fake_db):
    fake_db.connections.clear()
    fake_db.user_leagues.clear()
    accounts.add_user_league(7, "yahoo", "1307110", season=2026, team_id="4")
    assert fake_db.user_leagues[0]["provider_connection_id"] is None


def test_add_user_league_non_yahoo_unaffected(fake_db):
    fake_db.user_leagues.clear()
    accounts.add_user_league(7, "sleeper", "999", season=2026, team_id="1")
    assert fake_db.user_leagues[0]["provider_connection_id"] is None


# ── 4. Reconnect invalidates cached reconnect_required summaries ──────────

def test_invalidate_drops_only_reconnect_required_summaries(fake_db):
    fake_db.summary_cache[(7, "yahoo", "222", 2026)] = {
        "platform": "yahoo", "league_id": "222", "season": 2026,
        "state": "ready", "record": "7-5",
    }
    fake_db.summary_cache[(8, "yahoo", "1307110", 2026)] = {
        "platform": "yahoo", "league_id": "1307110", "season": 2026,
        "state": "reconnect_required",
    }
    deleted = portfolio_summary.invalidate_reconnect_required_summaries(7, "yahoo")
    assert deleted == 1
    assert (7, "yahoo", "1307110", 2026) not in fake_db.summary_cache
    # A healthy summary for the same account and another account's stale
    # summary are both untouched.
    assert fake_db.summary_cache[(7, "yahoo", "222", 2026)]["state"] == "ready"
    assert (8, "yahoo", "1307110", 2026) in fake_db.summary_cache
    assert portfolio_summary.get_cached_summary(7, "yahoo", "1307110", 2026) is None
