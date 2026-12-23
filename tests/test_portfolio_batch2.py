"""Portfolio batch 2 (2026-12-22): postseason brackets from cache on
card requests, and Front Office fragments kicked on card settle.

Leg 1: _portfolio_postseason must never make a live provider bracket
call on the request thread. A cold bracket cache renders NO postseason
state (fail-closed) and kicks a background rebuild; a warm entry
produces exactly the payload the old live read produced.

Leg 2: a single-league Front Office fragment scan is kicked only when
a portfolio card SETTLES for that league (never for a pending card,
never for a non-PRO viewer), is skipped when a fresh fragment already
exists, and leaves its fragment in the shared store for the board's
later pass.
"""
import time

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _winners():
    # 6-team winners bracket: seeds 1/2 bye into round 2.
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None,
         "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None},
    ]


def _ctx(**over):
    ctx = {
        "league_id": "L1",
        "resolved_league_id": "L1",
        "season": 2026,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 6},
        "rosters": [],
        "users": [],
    }
    ctx.update(over)
    return ctx


@pytest.fixture(autouse=True)
def _clear_batch2_stores():
    import routes.user_pages_bp as bp
    bp._BRACKET_CACHE.clear()
    bp._ACTIONS_FRAGMENTS.clear()
    with bp._BRACKET_LOCKS_GUARD:
        bp._BRACKET_REBUILDING.clear()
    with bp._FRAGMENT_KICK_LOCK:
        bp._FRAGMENT_KICK_INFLIGHT.clear()
    yield
    bp._BRACKET_CACHE.clear()
    bp._ACTIONS_FRAGMENTS.clear()
    with bp._BRACKET_LOCKS_GUARD:
        bp._BRACKET_REBUILDING.clear()
    with bp._FRAGMENT_KICK_LOCK:
        bp._FRAGMENT_KICK_INFLIGHT.clear()


# ── Leg 1: bracket SWR ───────────────────────────────────────────────


def test_cold_bracket_cache_makes_no_live_call_and_renders_no_postseason(
        monkeypatch):
    import routes.user_pages_bp as bp

    calls = {"n": 0}

    def _counting_get_bracket(platform, league_id, kind, season):
        calls["n"] += 1
        return _winners() if kind == "winners" else []

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket", _counting_get_bracket)
    kicks = []
    monkeypatch.setattr(
        bp, "_kick_bracket_rebuild",
        lambda key, platform, resolved, season: kicks.append(key))

    out = bp._portfolio_postseason(_ctx(), "sleeper", "L1", 2026, "1", 15)
    # Fail-closed: no cached bracket, no postseason state on this card,
    # and the provider was never touched on this thread -- the only
    # thing that happened is a background rebuild kick.
    assert out == {}
    assert calls["n"] == 0
    assert kicks == [("sleeper", "L1", 2026)]


def test_warm_bracket_cache_payload_matches_live_derivation(monkeypatch):
    import routes.user_pages_bp as bp
    from utils.standings import postseason_card_info

    winners = _winners()
    bp._BRACKET_CACHE[("sleeper", "L1", 2026)] = (time.time(), winners, [])

    def _boom(*a, **k):
        raise AssertionError("live bracket call on the request thread")

    monkeypatch.setattr("dashboard_services.platform_api.get_bracket", _boom)
    monkeypatch.setattr(bp, "_kick_bracket_rebuild",
                        lambda *a, **k: None)

    out = bp._portfolio_postseason(_ctx(), "sleeper", "L1", 2026, "1", 15)
    info = postseason_card_info(winners, [], "1", 1)
    assert info is not None
    assert out["kind"] == info["kind"]
    assert out["round"] == info["round"]
    assert out["round_label"] == info["round_label"]
    assert out["is_bye"] == info["is_bye"] is True
    assert out["placement"] == info["placement"]
    assert out["feeding_game"]["t1_rid"] == "3"
    assert out["feeding_game"]["t2_rid"] == "6"


def test_negative_bracket_entry_reads_empty_without_rekick(monkeypatch):
    import routes.user_pages_bp as bp

    bp._BRACKET_CACHE[("sleeper", "L1", 2026)] = (time.time(), [], [])
    kicks = []
    monkeypatch.setattr(
        bp, "_kick_bracket_rebuild",
        lambda key, platform, resolved, season: kicks.append(key))
    assert bp._brackets_cached("sleeper", "L1", 2026) == ([], [])
    assert kicks == []
    out = bp._portfolio_postseason(_ctx(), "sleeper", "L1", 2026, "1", 15)
    assert out == {}


def test_stale_bracket_is_served_while_rebuild_is_kicked(monkeypatch):
    import routes.user_pages_bp as bp

    winners = _winners()
    stale_ts = time.time() - (bp._BRACKET_TTL + 10.0)
    bp._BRACKET_CACHE[("sleeper", "L1", 2026)] = (stale_ts, winners, [])
    kicks = []
    monkeypatch.setattr(
        bp, "_kick_bracket_rebuild",
        lambda key, platform, resolved, season: kicks.append(key))
    got = bp._brackets_cached("sleeper", "L1", 2026)
    assert got == (winners, [])
    assert kicks == [("sleeper", "L1", 2026)]


def test_bracket_rebuild_stores_provider_result(monkeypatch):
    import routes.user_pages_bp as bp

    winners = _winners()
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season:
            winners if kind == "winners" else [])
    # Bypass the heavy gate: the rebuild's fetch/store is what is under
    # test here, not app.py's semaphore.
    import app as app_mod
    monkeypatch.setattr(app_mod, "_heavy_kick_acquire", lambda: object())
    monkeypatch.setattr(app_mod, "_heavy_job_start", lambda tok: None)
    monkeypatch.setattr(app_mod, "_heavy_job_end", lambda tok, prev: None)

    bp._kick_bracket_rebuild(("sleeper", "L1", 2026), "sleeper", "L1", 2026)
    deadline = time.time() + 5.0
    ent = None
    while time.time() < deadline:
        ent = bp._BRACKET_CACHE.get(("sleeper", "L1", 2026))
        if ent:
            break
        time.sleep(0.05)
    assert ent is not None
    assert ent[1] == winners and ent[2] == []
    # And the next card read is served from it, live-free.
    assert bp._brackets_cached("sleeper", "L1", 2026) == (winners, [])


# ── Leg 2: fragment kick on card settle ──────────────────────────────


def _membership():
    return {"platform": "sleeper", "league_id": "L1", "season": 2026,
            "name": "League"}


def _wire_card(monkeypatch, cached_summary):
    import routes.user_pages_bp as pages
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership()])
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.get_cached_summary",
        lambda *a: cached_summary)
    monkeypatch.setattr(
        pages, "get_league_ctx_from_cache",
        lambda *a, **k: {"rosters": [], "league": {}})
    monkeypatch.setattr(
        pages, "get_nfl_state", lambda: {"season": 2026, "week": 15})
    monkeypatch.setattr(
        pages, "api_portfolio_matchup",
        lambda: {"live": False, "applicable": False})
    return pages


def _fresh_summary():
    from datetime import datetime, timezone
    return {"state": "ready", "record": "8-6", "league_id": "L1",
            "generated_at": datetime.now(timezone.utc).isoformat()}


def test_fragment_kick_fires_only_after_card_settles(
        offline_client, monkeypatch):
    pages = _wire_card(monkeypatch, _fresh_summary())
    monkeypatch.setattr(
        "dashboard_services.subscriptions.has_premium_for_viewer",
        lambda *a, **k: True)
    kicks = []
    monkeypatch.setattr(
        pages, "_kick_actions_fragment_scan",
        lambda *a, **k: kicks.append(a) or True)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get(
        "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["state"] == "ready"
    assert len(kicks) == 1
    # (user_key, season, week, membership, account_id, viewer_user_id)
    assert kicks[0][0] == "acct:7"
    assert kicks[0][1] == 2026 and kicks[0][2] == 15
    assert kicks[0][3]["league_id"] == "L1"


def test_fragment_kick_does_not_fire_for_pending_card(
        offline_client, monkeypatch):
    import routes.user_pages_bp as pages
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership()])
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.get_cached_summary",
        lambda *a: {"state": "ready", "record": "8-6", "league_id": "L1"})
    # No context: the card cannot settle, it stays pending.
    monkeypatch.setattr(
        pages, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(
        "dashboard_services.subscriptions.has_premium_for_viewer",
        lambda *a, **k: True)
    kicks = []
    monkeypatch.setattr(
        pages, "_kick_actions_fragment_scan",
        lambda *a, **k: kicks.append(a) or True)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get(
        "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["state"] == "pending"
    assert kicks == []


def test_fragment_kick_does_not_fire_for_non_pro_viewer(
        offline_client, monkeypatch):
    pages = _wire_card(monkeypatch, _fresh_summary())
    monkeypatch.setattr(
        "dashboard_services.subscriptions.has_premium_for_viewer",
        lambda *a, **k: False)
    kicks = []
    monkeypatch.setattr(
        pages, "_kick_actions_fragment_scan",
        lambda *a, **k: kicks.append(a) or True)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get(
        "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["state"] == "ready"
    assert kicks == []


def test_fragment_kick_gating_and_scan_invocation(monkeypatch):
    import routes.user_pages_bp as bp

    lg = {"league_id": "L1", "platform": "sleeper", "season": 2026}
    # Bad args never schedule anything.
    assert bp._kick_actions_fragment_scan(None, 2026, 15, lg, 7, "o1") is False
    assert bp._kick_actions_fragment_scan("acct:7", 2026, 0, lg, 7, "o1") is False

    # A fresh fragment already exists: nothing to do.
    key = (("acct:7", 2026, 15), "sleeper", "L1", 2026)
    bp._store_action_fragment(key, [], None)
    assert bp._kick_actions_fragment_scan("acct:7", 2026, 15, lg, 7, "o1") is False
    bp._ACTIONS_FRAGMENTS.clear()

    # Otherwise the single-league scan runs (background) for exactly
    # that league, with the actions key the board's pass will use.
    monkeypatch.setattr(bp, "get_nfl_state",
                        lambda *a, **k: {"season": 2026, "week": 15,
                                          "season_type": "post"})
    monkeypatch.setattr(bp, "get_model_value_table_cached",
                        lambda *a, **k: [])
    scanned = []
    monkeypatch.setattr(
        bp, "_scan_actions_league",
        lambda state, league: scanned.append(
            (state.actions_key, league["league_id"])))
    assert bp._kick_actions_fragment_scan("acct:7", 2026, 15, lg, 7, "o1") is True
    deadline = time.time() + 5.0
    while time.time() < deadline and not scanned:
        time.sleep(0.05)
    assert scanned == [(("acct:7", 2026, 15), "L1")]
    # Single-flight: a second kick while the first is marked in flight
    # (or just finished and cleared) never double-schedules a scan for
    # a league whose fragment is still missing... it may schedule once
    # the first cleared; what must never happen is two scans at once.
    # The inflight mark is the guarantee; assert it is empty again.
    with bp._FRAGMENT_KICK_LOCK:
        assert bp._FRAGMENT_KICK_INFLIGHT == set()
