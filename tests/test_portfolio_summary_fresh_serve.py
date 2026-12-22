"""Regression coverage for /api/portfolio/summary fresh-cache serve.

A fresh cached ready summary is served without the inline
build_league_summary derivation on the request thread (the jobs-app
precompute pass keeps the cache fresh off-web). A warm-context caller
with no usable cache entry still gets the inline build -- that
contract is pinned by test_portfolio_fast_shell and deliberately not
changed here.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


def _membership():
    return {"platform": "sleeper", "league_id": "L1", "season": 2026,
            "name": "League"}


def test_fresh_cached_summary_served_without_build(offline_client, monkeypatch):
    import routes.user_pages_bp as pages
    from datetime import datetime, timezone

    fresh = {
        "platform": "sleeper", "league_id": "L1", "season": 2026,
        "state": "ready", "record": "8-2", "team_name": "Cached Team",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership()])
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.get_cached_summary",
        lambda *a: fresh)
    monkeypatch.setattr(
        pages, "get_nfl_state", lambda: {"season": 2026, "week": 3})
    monkeypatch.setattr(
        pages, "_games_scheduled_today", lambda season, week: False)
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.build_league_summary",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("fresh summary was rebuilt inline")))
    monkeypatch.setattr(
        pages, "get_league_ctx_from_cache",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("fresh summary path read the league context")))
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get(
        "/api/portfolio/summary?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["state"] == "ready"
    assert response.json["record"] == "8-2"
    assert response.json["team_name"] == "Cached Team"


def test_stale_cached_summary_still_builds_inline_when_ctx_warm(
        offline_client, monkeypatch):
    import routes.user_pages_bp as pages
    from datetime import datetime, timedelta, timezone

    stale = {
        "platform": "sleeper", "league_id": "L1", "season": 2026,
        "state": "ready", "record": "0-0",
        "generated_at": (datetime.now(timezone.utc)
                          - timedelta(hours=5)).isoformat(),
    }
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership()])
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.get_cached_summary",
        lambda *a: stale)
    monkeypatch.setattr(
        pages, "get_nfl_state", lambda: {"season": 2026, "week": 3})
    monkeypatch.setattr(
        pages, "_games_scheduled_today", lambda season, week: False)
    monkeypatch.setattr(
        pages, "get_league_ctx_from_cache",
        lambda *a, **k: {"rosters": [], "league": {}})
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.build_league_summary",
        lambda account_id, membership, loader: {
            "platform": "sleeper", "league_id": "L1", "season": 2026,
            "state": "ready", "record": "8-2", "team_name": "Built Team",
        })
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get(
        "/api/portfolio/summary?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["record"] == "8-2"
    assert response.json["team_name"] == "Built Team"
