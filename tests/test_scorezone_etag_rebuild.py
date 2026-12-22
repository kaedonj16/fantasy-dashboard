"""ScoreZone conditional polls must survive cache rebuilds.

The ETag machinery (server If-None-Match handling + client 304 handling)
already existed, but the user-scope (My Leagues) aggregate etag was a
hash of the payload INCLUDING its ``updated_at`` build-time stamp, so
every rebuild minted a new etag even when scores/plays were byte
identical. With a 10s live TTL and an 8s poll cadence, nearly every live
user-scope poll crossed a rebuild and re-downloaded the full ~1MB body.
The lite (drive-bar) fingerprint had the same defect via the collect
time it carries as ``updated_at``. These tests pin the fix: both
fingerprints are true content hashes (the stamp stays in the served
body, out of the hash), and the per-request ``games_today`` stamp is
folded into the endpoint etag so the tag covers the whole response.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_rz_caches(monkeypatch):
    monkeypatch.setattr(app, "_RZ_COLLECT_CACHE", {})
    monkeypatch.setattr(app, "_RZ_COLLECT_INFLIGHT", {})
    monkeypatch.setattr(app, "_RZ_USER_CACHE", {})
    monkeypatch.setattr(app, "_RZ_USER_INFLIGHT", {})


def _user_payload(n=0, points=10.0):
    return {
        "week": 8, "season": 2026, "platform": "sleeper", "league_id": "L1",
        "scope": "user",
        "matchups": [{"roster_id": "0:1", "points": points}],
        "rosters": [], "users": [], "leagues": [],
        "player_info": {}, "scoring": {}, "scoring_by_league": {},
        "pid_league": {}, "pbp_by_game": {}, "games": {},
        "viewer_roster_id": "0:1", "viewer_roster_ids": ["0:1"],
        "updated_at": 1700000000.0 + n,
    }


def _ctx(account_id=42, viewer_uid="u1"):
    ctx = app.app.test_request_context("/sleeper/2026/L1/scorezone?scope=user")
    ctx.push()
    from flask import session
    if account_id is not None:
        session["account_id"] = account_id
    if viewer_uid is not None:
        session["viewer_user_id"] = viewer_uid
    return ctx


def _stub_nfl_state(monkeypatch):
    import dashboard_services.api as api_mod
    monkeypatch.setattr(api_mod, "get_nfl_state", lambda: {"season": 2026, "week": 8})


# ── User aggregate: etag is a content hash, not a build token ──────────────

def test_user_etag_survives_rebuild_when_only_updated_at_moves(monkeypatch):
    calls = []

    def fake(platform, league_id, season, week):
        calls.append(1)
        return _user_payload(len(calls))  # only updated_at differs per build

    monkeypatch.setattr(app, "_scorezone_fetch_user", fake)
    ctx = _ctx()
    try:
        _d1, etag1 = app._rz_cached_fetch_user("sleeper", "L1", 2026, 8)
        app._RZ_USER_CACHE.clear()  # simulate TTL expiry -> next poll rebuilds
        _d2, etag2 = app._rz_cached_fetch_user("sleeper", "L1", 2026, 8)
    finally:
        ctx.pop()
    assert len(calls) == 2, "the second call must really have rebuilt"
    assert etag1 == etag2 and etag1.startswith('"rzu-'), (
        "a rebuild with identical data must reproduce the etag, or the "
        "endpoint can never answer 304 across rebuilds"
    )


def test_user_etag_changes_when_data_changes(monkeypatch):
    state = {"points": 10.0}

    def fake(platform, league_id, season, week):
        return _user_payload(1, points=state["points"])

    monkeypatch.setattr(app, "_scorezone_fetch_user", fake)
    ctx = _ctx()
    try:
        _d1, etag1 = app._rz_cached_fetch_user("sleeper", "L1", 2026, 8)
        app._RZ_USER_CACHE.clear()
        state["points"] = 17.5
        _d2, etag2 = app._rz_cached_fetch_user("sleeper", "L1", 2026, 8)
    finally:
        ctx.pop()
    assert etag1 != etag2, "changed scores must mint a new etag"


def test_api_user_scope_304_across_rebuild_with_unchanged_data(monkeypatch):
    calls = []
    state = {"points": 10.0}

    def fake(platform, league_id, season, week):
        calls.append(1)
        return _user_payload(len(calls), points=state["points"])

    monkeypatch.setattr(app, "_scorezone_fetch_user", fake)
    monkeypatch.setattr(app, "_games_scheduled_today", lambda s, w: False)
    _stub_nfl_state(monkeypatch)
    client = app.app.test_client()
    with client.session_transaction() as sess:
        sess["account_id"] = 42
        sess["viewer_user_id"] = "u1"
    url = "/api/sleeper/2026/L1/scorezone-data?scope=user"
    r1 = client.get(url)
    assert r1.status_code == 200
    etag = r1.headers.get("ETag")
    assert etag and etag.startswith('"rzu-')
    assert r1.get_json()["updated_at"] == 1700000001.0  # stamp still served

    # TTL expiry: the next poll rebuilds the aggregate (new build stamp,
    # same data). The conditional poll must still answer 304.
    app._RZ_USER_CACHE.clear()
    r2 = client.get(url, headers={"If-None-Match": etag})
    assert len(calls) == 2, "the poll should have rebuilt after cache clear"
    assert r2.status_code == 304, "unchanged data across a rebuild must 304"
    assert not r2.get_data(), "a 304 carries no body"

    # A real data change across the next rebuild breaks the match.
    app._RZ_USER_CACHE.clear()
    state["points"] = 24.0
    r3 = client.get(url, headers={"If-None-Match": etag})
    assert r3.status_code == 200
    assert r3.headers.get("ETag") != etag
    assert r3.get_json()["matchups"][0]["points"] == 24.0


def test_fetch_user_etag_covers_games_today(monkeypatch):
    monkeypatch.setattr(app, "_scorezone_fetch_user",
                        lambda *a: _user_payload(1))
    gt = {"value": True}
    monkeypatch.setattr(app, "_games_scheduled_today", lambda s, w: gt["value"])
    _stub_nfl_state(monkeypatch)
    from flask import g
    ctx = _ctx()
    try:
        app._scorezone_fetch("sleeper", "L1", 2026, week=8, scope="user")
        etag_on = g.get("rz_etag")
        gt["value"] = False
        app._scorezone_fetch("sleeper", "L1", 2026, week=8, scope="user")
        etag_off = g.get("rz_etag")
    finally:
        ctx.pop()
    assert etag_on and etag_off and etag_on != etag_off, (
        "games_today is part of the response, so flipping it must bust the etag"
    )


# ── Lite variant: fingerprint excludes the collect-time stamp ──────────────

def _lite_payload(updated_at, pts):
    return {
        "games": {"g1": {"home_pts": pts, "away_pts": "7", "status": "live"}},
        "week": 8, "season": 2026, "platform": "sleeper", "league_id": "L1",
        "scope": "league", "games_today": True, "updated_at": updated_at,
    }


def test_api_lite_etag_survives_rebuild_stamp_change(monkeypatch):
    state = {"updated_at": 1700000000.0, "pts": "14"}
    monkeypatch.setattr(
        app, "_scorezone_fetch",
        lambda *a, **kw: _lite_payload(state["updated_at"], state["pts"]),
    )
    client = app.app.test_client()
    url = "/api/sleeper/2026/L1/scorezone-data?lite=1"
    r1 = client.get(url)
    assert r1.status_code == 200
    etag = r1.headers.get("ETag")
    assert etag and etag.startswith('"rzl-')
    assert r1.get_json()["updated_at"] == 1700000000.0

    state["updated_at"] = 1700000060.0  # rebuild an hour later, same games
    r2 = client.get(url, headers={"If-None-Match": etag})
    assert r2.status_code == 304, "unmoved game state must 304 across rebuilds"

    state["pts"] = "21"  # a score actually changed
    r3 = client.get(url, headers={"If-None-Match": etag})
    assert r3.status_code == 200
    assert r3.headers.get("ETag") != etag
    assert r3.get_json()["games"]["g1"]["home_pts"] == "21"


# ── Client: conditional poll + 304 handling stays wired ────────────────────

def test_client_sends_if_none_match_and_handles_304():
    src = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
    assert "_fetchHeaders['If-None-Match'] = _prevEtag" in src
    assert "_rzEtagByScope[myScope] = _respEtag" in src
    assert "resp.status === 304" in src
    assert "refresh-304" in src
