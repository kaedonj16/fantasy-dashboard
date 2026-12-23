"""ScoreZone lite ETag is derived at collect build time, not per poll.

The lite (drive-bar) variant serves only the collect's games map, but
its ETag used to be a full json.dumps + SHA-1 of the slice recomputed
on EVERY 8s poll. The games map only changes when the collect rebuilds,
so the fingerprint is now computed once in _rz_collect_build (the same
build that already hashes the full payload) and stored per collect
key; _scorezone_fetch folds in the per-request Director stamp and
games_today, covering exactly what the old per-poll slice hash covered.
Polls whose collect predates the fingerprint store fall back to the
per-poll hash unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")
pytest.importorskip("openai")  # app.py pulls openai via dashboard_services.ai.client

import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEY = ("sleeper", 2026, "L1", 8)


@pytest.fixture(autouse=True)
def _isolate_rz_caches(monkeypatch):
    monkeypatch.setattr(app, "_RZ_COLLECT_CACHE", {})
    monkeypatch.setattr(app, "_RZ_COLLECT_INFLIGHT", {})
    monkeypatch.setattr(app, "_RZ_COLLECT_LITE_FP", {})
    monkeypatch.setattr(app, "_RZ_USER_CACHE", {})
    monkeypatch.setattr(app, "_RZ_USER_INFLIGHT", {})


def _collect_payload(pts="14", pbp_plays=1):
    return {
        "games": {"g1": {"home_pts": pts, "away_pts": "7",
                         "status": "live"}},
        "pbp_by_game": {"g1": [{"play": i} for i in range(pbp_plays)]},
        "player_info": {}, "rosters": [], "users": [],
        "matchups": [], "week": 8, "season": 2026,
    }


def _stub_collect(monkeypatch, state):
    monkeypatch.setattr(
        app, "_scorezone_collect",
        lambda *a, **k: _collect_payload(
            pts=state["pts"], pbp_plays=state["pbp"]))


def _fetch_lite_etag():
    from flask import g

    app._scorezone_fetch("sleeper", "L1", 2026, week=8, scope="league")
    return g.get("rz_lite_etag")


def _ctx():
    ctx = app.app.test_request_context("/sleeper/2026/L1/scorezone?lite=1")
    ctx.push()
    return ctx


def test_collect_build_stores_games_fingerprint(monkeypatch):
    state = {"pts": "14", "pbp": 1}
    _stub_collect(monkeypatch, state)
    app._rz_collect_build(KEY, "sleeper", "L1", 2026, 8)
    fp = app._RZ_COLLECT_LITE_FP.get(KEY)
    assert fp, "the build must store a lite fingerprint for the key"
    expected = hashlib.sha1(json.dumps(
        {"games": _collect_payload()["games"]},
        sort_keys=True, default=str).encode()).hexdigest()[:32]
    assert fp == expected


def test_fetch_lite_etag_stable_when_only_pbp_grows(monkeypatch):
    import dashboard_services.api as api_mod

    monkeypatch.setattr(
        api_mod, "get_nfl_state", lambda: {"season": 2026, "week": 8})
    monkeypatch.setattr(app, "_games_scheduled_today", lambda s, w: True)
    state = {"pts": "14", "pbp": 1}
    _stub_collect(monkeypatch, state)
    ctx = _ctx()
    try:
        etag1 = _fetch_lite_etag()
        # Rebuild with more play-by-play but the same game state: the
        # lite body is unchanged, so the lite etag must not move.
        state["pbp"] = 9
        app._RZ_COLLECT_CACHE.clear()
        etag2 = _fetch_lite_etag()
        # A real score change must mint a new tag.
        state["pts"] = "21"
        app._RZ_COLLECT_CACHE.clear()
        etag3 = _fetch_lite_etag()
    finally:
        ctx.pop()
    assert etag1 and etag1.startswith('"rzl-')
    assert etag2 == etag1
    assert etag3 and etag3 != etag1


def test_api_lite_poll_304s_on_derived_etag(monkeypatch):
    import dashboard_services.api as api_mod

    monkeypatch.setattr(
        api_mod, "get_nfl_state", lambda: {"season": 2026, "week": 8})
    monkeypatch.setattr(app, "_games_scheduled_today", lambda s, w: True)
    state = {"pts": "14", "pbp": 1}
    _stub_collect(monkeypatch, state)
    client = app.app.test_client()
    url = "/api/sleeper/2026/L1/scorezone-data?lite=1"
    r1 = client.get(url)
    assert r1.status_code == 200
    etag = r1.headers.get("ETag")
    assert etag and etag.startswith('"rzl-')
    assert r1.get_json()["games"]["g1"]["home_pts"] == "14"

    r2 = client.get(url, headers={"If-None-Match": etag})
    assert r2.status_code == 304
    assert not r2.get_data()

    # Play-by-play growth alone (next rebuild) must not bust the tag.
    state["pbp"] = 12
    app._RZ_COLLECT_CACHE.clear()
    r3 = client.get(url, headers={"If-None-Match": etag})
    assert r3.status_code == 304

    # A score change must.
    state["pts"] = "28"
    app._RZ_COLLECT_CACHE.clear()
    r4 = client.get(url, headers={"If-None-Match": etag})
    assert r4.status_code == 200
    assert r4.headers.get("ETag") != etag


def test_lite_branch_prefers_derived_etag_over_slice_hash():
    src = (ROOT / "app.py").read_text()
    branch = src.split('request.args.get("lite") == "1"')[1].split(
        "# Conditional polls")[0]
    assert "rz_lite_etag" in branch
    assert branch.index("rz_lite_etag") < branch.index("_lite_fp = json.dumps")
