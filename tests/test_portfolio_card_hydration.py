"""Regression coverage for cache-only, consolidated Portfolio hydration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _membership():
    return {"platform": "sleeper", "league_id": "L1", "season": 2026, "name": "League"}


def test_cold_summary_uses_cache_only_loader(offline_client, monkeypatch):
    import routes.user_pages_bp as pages
    seen = []
    monkeypatch.setattr("dashboard_services.accounts.resolve_account_leagues", lambda *a, **k: [_membership()])
    monkeypatch.setattr("dashboard_services.portfolio_summary.get_cached_summary", lambda *a: None)
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: seen.append(k.get("allow_build")) or {})
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get("/api/portfolio/summary?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["pending"] is True
    assert seen == [False]


def test_cold_card_returns_last_good_while_warming(offline_client, monkeypatch):
    import routes.user_pages_bp as pages
    stale = {"state": "ready", "record": "8-2", "league_id": "L1"}
    monkeypatch.setattr("dashboard_services.accounts.resolve_account_leagues", lambda *a, **k: [_membership()])
    monkeypatch.setattr("dashboard_services.portfolio_summary.get_cached_summary", lambda *a: stale)
    monkeypatch.setattr(pages, "get_league_ctx_from_cache", lambda *a, **k: {})
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get("/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["state"] == "pending"
    assert response.json["summary"]["record"] == "8-2"
    assert response.json["matchup"]["pending"] is True


def _wire_card(monkeypatch, cached):
    import routes.user_pages_bp as pages
    monkeypatch.setattr("dashboard_services.accounts.resolve_account_leagues",
                        lambda *a, **k: [_membership()])
    monkeypatch.setattr("dashboard_services.portfolio_summary.get_cached_summary",
                        lambda *a: cached)
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: {"rosters": [], "league": {}})
    monkeypatch.setattr(pages, "get_nfl_state", lambda: {"season": 2026, "week": 3})
    monkeypatch.setattr(pages, "_games_scheduled_today", lambda season, week: False)
    monkeypatch.setattr(pages, "api_portfolio_matchup",
                        lambda: {"live": False, "applicable": False})
    return pages


def test_card_serves_fresh_cached_summary_without_rebuild(offline_client, monkeypatch):
    """A fresh cached ready summary is what build_league_summary would
    re-derive; the card endpoint must not pay that compute per card."""
    from datetime import datetime, timezone
    fresh = {"state": "ready", "record": "8-2", "league_id": "L1",
             "generated_at": datetime.now(timezone.utc).isoformat()}
    _wire_card(monkeypatch, fresh)

    def _no_build(*a, **k):
        raise AssertionError("fresh cached summary must not be rebuilt")

    monkeypatch.setattr("dashboard_services.portfolio_summary.build_league_summary",
                        _no_build)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get("/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["summary"]["record"] == "8-2"
    assert response.json["state"] == "ready"


def test_card_serves_stale_summary_and_kicks_background_refresh(offline_client, monkeypatch):
    """A stale cached summary is served as last-good and the rebuild is
    kicked in the background (2026-10-27 reliability fix): the card
    request thread never runs build_league_summary inline, which could
    pin one of only four request threads for the full build."""
    from datetime import datetime, timedelta, timezone
    # Recently stale: past the 60-min non-game-day SWR TTL but inside
    # the bounded-stale window (TTL + 75s). Since the 2026-12-21
    # decoupling the card settles on its matchup and reports the stale
    # summary on summary_pending instead of holding the whole card
    # pending while the kicked rebuild lands.
    stale = {"state": "ready", "record": "8-2", "league_id": "L1",
             "generated_at": (datetime.now(timezone.utc) - timedelta(seconds=3610)).isoformat()}
    pages = _wire_card(monkeypatch, stale)

    def _no_build(*a, **k):
        raise AssertionError("stale summary must not be rebuilt inline")

    monkeypatch.setattr("dashboard_services.portfolio_summary.build_league_summary",
                        _no_build)
    kicks = []
    monkeypatch.setattr(pages, "_kick_summary_refresh",
                        lambda account_id, membership: kicks.append(membership["league_id"]))
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get("/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["summary"]["record"] == "8-2"
    # Decoupled settle (2026-12-21): the summary is not fresh, and that
    # is reported on its own flag -- but it no longer holds the card
    # pending. The matchup in this stub is settled (not pending), so
    # the card settles ready with the last-good summary while exactly
    # one background refresh was kicked to revalidate it.
    assert response.json["pending"] is False
    assert response.json["state"] == "ready"
    assert response.json["summary_pending"] is True
    assert response.json["retry_after_ms"] is None
    assert kicks == ["L1"]


def _fresh_summary():
    from datetime import datetime, timezone
    return {"state": "ready", "record": "8-2", "league_id": "L1",
            "generated_at": datetime.now(timezone.utc).isoformat()}


def _stub_card_ready(offline_client, monkeypatch, bust_ts):
    """Card scaffolding where only the bust comparison decides freshness:
    a TTL-fresh ready summary, a warm ctx, a non-pending matchup."""
    import app as app_module
    import routes.user_pages_bp as pages
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership()])
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.get_cached_summary",
        lambda *a: _fresh_summary())
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: {"rosters": [], "users": []})
    monkeypatch.setattr(pages, "api_portfolio_matchup",
                        lambda: {"live": False})
    monkeypatch.setattr(pages, "_kick_summary_refresh", lambda *a, **k: None)
    monkeypatch.setattr(app_module, "_league_bust_mtime", lambda *a: bust_ts)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    return offline_client.get(
        "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")


def test_card_ttl_fresh_summary_settles_ready_without_bust(
        offline_client, monkeypatch):
    response = _stub_card_ready(offline_client, monkeypatch, bust_ts=0.0)
    assert response.status_code == 200
    assert response.json["pending"] is False
    assert response.json["state"] == "ready"


def test_card_summary_predating_a_bust_stays_pending(
        offline_client, monkeypatch):
    # Regression: an explicit refresh busts the league and kicks a
    # summary rebuild, but inside the SWR TTL the card endpoint still
    # called the pre-bust summary fresh, so a pull-to-refresh settled on
    # the old numbers while its rebuild was still queued. A bust newer
    # than the summary's generation must keep the card pending.
    import time
    response = _stub_card_ready(
        offline_client, monkeypatch, bust_ts=time.time() + 60)
    assert response.status_code == 200
    assert response.json["pending"] is True
    assert response.json["state"] == "pending"
    # The pre-bust summary still rides along as last-good.
    assert response.json["summary"]["record"] == "8-2"


def test_card_rejects_unlinked_league(offline_client, monkeypatch):
    monkeypatch.setattr("dashboard_services.accounts.resolve_account_leagues", lambda *a, **k: [])
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get("/api/portfolio/card?platform=sleeper&league_id=NOPE&season=2026")
    assert response.status_code == 403


def test_client_has_one_bounded_card_queue():
    source = (ROOT / "static" / "app.js").read_text()
    assert "var MAX_REQUESTS = 4" in source
    assert "/api/portfolio/card?" in source
    assert "RETRY_DELAYS = [3000, 6000, 10000, 15000, 25000]" in source
    assert "owner.active < MAX_REQUESTS" in source
    # The portfolio card queue hydrates summaries AND the score/result band
    # (restored 2026-10-01) through the same bounded queue.
    assert "Matchup temporarily unavailable" in source


def test_my_leagues_loader_is_single_flight_and_force_invalidates():
    source = (ROOT / "static" / "app.js").read_text()
    block = source.split("window.brGetMyLeagues = function", 1)[1].split("})();", 1)[0]
    assert "if (inflight) return inflight" in block
    assert "if (force) { value = null; expiresAt = 0; }" in block
    assert ".finally(function(){ inflight=null; })" in block
    assert "expiresAt = Date.now() + 5000" in block


def test_hydration_liveness_guard_matches_rendered_grid():
    """The queue must not self-disable before issuing its first card request."""
    source = (ROOT / "app.py").read_text()
    fn = source.split("def build_portfolio_body", 1)[1].split("\ndef ", 1)[0]
    assert "<div class='pf-lg-grid'>" in fn
    assert "Portfolio cards are started by initPageRoot" in fn
    assert "pf-leagues-grid" not in fn


def test_live_polling_reuses_card_queue_after_initial_hydration():
    source = (ROOT / "static" / "app.js").read_text()
    # Poller re-polls live matchup slots and picks up never-hydrated visible
    # cards (summary or matchup), reusing the same bounded queue.
    assert "if (slot && slot._isLive) { schedule(owner, card); return; }" in source
    assert "if (!summaryGood || !matchupGood) schedule(owner, card);" in source
    assert "if (!document.hidden) pump(owner)" in source
    assert "window.__pfQueueCard" in source


def test_warm_and_loading_cards_have_the_same_refresh_hooks():
    """Rendered HTML, rather than source text, proves mixed cards are eligible."""
    import app
    warm = {"league_id": "W", "platform": "sleeper", "season": 2026,
            "name": "Warm", "wins": 2, "losses": 1, "record": "2-1",
            "rank": 2, "total_teams": 10, "streak": ["W"],
            "pos_user_vals": {}, "pos_league_avgs": {}, "pos_user_rank": {}}
    cold = {"league_id": "C", "platform": "espn", "season": 2026,
            "name": "Cold", "loading": True}
    with app.app.test_request_context("/portfolio"):
        rendered = app.build_portfolio_body("viewer", [warm], [warm, cold], 2026)
    assert rendered.count("data-summary-card") == 2
    assert rendered.count("data-summary-stats") == 2
    assert "data-platform='sleeper' data-league-id='W' data-season='2026'" in rendered
    assert "data-platform='espn' data-league-id='C' data-season='2026'" in rendered


# ── Bounded pending: summary settle, honest warm_scheduled, reauth ──────────

def test_card_long_stale_summary_settles_ready_with_stale(offline_client, monkeypatch):
    """A summary stale far past TTL + the pending bound must not hold a
    card with a ready matchup in pending forever: it settles
    ready-with-stale (last-good served, flagged stale) while the rebuild
    keeps revalidating in the background."""
    from datetime import datetime, timedelta, timezone
    stale = {"state": "ready", "record": "8-2", "league_id": "L1",
             "generated_at": (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()}
    pages = _wire_card(monkeypatch, stale)
    kicks = []
    monkeypatch.setattr(pages, "_kick_summary_refresh",
                        lambda account_id, membership: kicks.append(membership["league_id"]) or True)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get("/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["pending"] is False
    assert response.json["state"] == "ready"
    assert response.json["summary"]["record"] == "8-2"
    assert response.json["summary"]["stale"] is True
    # The rebuild is still kicked: settling is not giving up on freshness.
    assert kicks == ["L1"]


def test_card_ctx_miss_reports_warm_scheduled_false_when_no_kick(
        offline_client, monkeypatch, caplog):
    """Ctx-miss used to report warm_scheduled=True unconditionally. With a
    fresh summary no kick is made at all, so the log must say False; the
    matchup shape must be the consulted-cache pending shape, not a
    fabricated claim."""
    import logging
    import routes.user_pages_bp as pages
    monkeypatch.setattr("dashboard_services.accounts.resolve_account_leagues",
                        lambda *a, **k: [_membership()])
    monkeypatch.setattr("dashboard_services.portfolio_summary.get_cached_summary",
                        lambda *a: _fresh_summary())
    monkeypatch.setattr(pages, "get_league_ctx_from_cache", lambda *a, **k: {})
    kicks = []
    monkeypatch.setattr(pages, "_kick_summary_refresh",
                        lambda *a, **k: kicks.append(1) or True)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    with caplog.at_level(logging.INFO, logger=pages.logger.name):
        response = offline_client.get(
            "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["state"] == "pending"
    assert response.json["matchup"]["pending"] is True
    assert response.json["matchup"]["reason"] == "ctx_miss"
    assert response.json["matchup"]["live_cached"] is False
    assert kicks == []  # fresh summary: no kick was made
    assert "warm_scheduled=False" in caplog.text


def test_card_ctx_miss_reports_warm_scheduled_from_real_kick(
        offline_client, monkeypatch, caplog):
    """When the kick itself fails (pool/submit error swallowed inside
    _kick_summary_refresh -> False), warm_scheduled reports False even
    though a kick was attempted for a stale summary."""
    import logging
    import routes.user_pages_bp as pages
    monkeypatch.setattr("dashboard_services.accounts.resolve_account_leagues",
                        lambda *a, **k: [_membership()])
    monkeypatch.setattr("dashboard_services.portfolio_summary.get_cached_summary",
                        lambda *a: {"state": "ready", "record": "8-2",
                                    "league_id": "L1"})
    monkeypatch.setattr(pages, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(pages, "_kick_summary_refresh", lambda *a, **k: False)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    with caplog.at_level(logging.INFO, logger=pages.logger.name):
        response = offline_client.get(
            "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    assert "warm_scheduled=False" in caplog.text


def test_card_reauth_required_is_terminal_not_pending(offline_client, monkeypatch):
    """A reauth_required membership (dead Yahoo token) must answer a
    terminal error shape -- never the last-good ready summary and never
    pending -- so the client scheduler cannot re-hydrate the page's
    reconnect card into a healthy card / skeleton loop."""
    import routes.user_pages_bp as pages
    membership = {**_membership(), "platform": "yahoo",
                  "connection_status": "reauth_required"}
    monkeypatch.setattr("dashboard_services.accounts.resolve_account_leagues",
                        lambda *a, **k: [membership])
    # Even a fresh ready cached summary must not be served for it.
    monkeypatch.setattr("dashboard_services.portfolio_summary.get_cached_summary",
                        lambda *a: _fresh_summary())
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: {"rosters": [], "users": []})
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get("/api/portfolio/card?platform=yahoo&league_id=L1&season=2026")
    assert response.status_code == 200
    assert response.json["state"] == "error"
    assert response.json["pending"] is False
    assert response.json["retry_after_ms"] is None
    assert response.json["summary"]["state"] == "reconnect_required"
    assert response.json["matchup"]["state"] == "error"
