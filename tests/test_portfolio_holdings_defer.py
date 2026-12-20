"""Portfolio holdings deferral + per-section timing (2026-12-20).

The 21.5s production shell (portfolio_shell ... insights_ms=20902)
traced to the holdings compute's two cache enrichments: the
aggregation itself measures ~50ms, but a cold model-value-table
rebuild (0.55s unloaded) or NFL players index load (2.2s unloaded)
inside it can absorb many seconds when the box is contended. The
shell now runs that compute under a hard budget and defers to
/api/portfolio-holdings past it; these tests pin the budget behavior,
the endpoint's fingerprint-keyed cache, and the new per-section
timing lines (matchup bundle build, Front Office scan).
"""
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]


def _summary(**over):
    base = {
        "platform": "sleeper", "league_id": "L1", "season": 2026,
        "name": "Timed League", "state": "ready",
        "wins": 7, "losses": 4, "ties": 0, "record": "7-4", "rank": 2,
        "total_teams": 12, "pf": 1234.5, "streak": ["W"],
        "pos_user_rank": {"QB": 3, "RB": 5, "WR": 2, "TE": 8},
        "pos_user_pctile": {"QB": 70.0, "RB": 55.0, "WR": 85.0, "TE": 30.0},
        "pos_user_vals": {}, "pos_league_avgs": {},
        "all_players": {
            "p1": {"name": "Alpha Back", "position": "RB", "value": 210.0,
                   "pos_rank": "RB4", "nfl_team": "KC"},
            "p2": {"name": "Beta Wideout", "position": "WR", "value": 150.0,
                   "pos_rank": "WR9", "nfl_team": "BUF"},
        },
        "total_value": 360.0, "offseason": False,
        "urgency": 2.8, "team_name": "My Team",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    base.update(over)
    return base


def _wire_shell(monkeypatch, pages, summary):
    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 3,
                                 "season_type": "off"})
    monkeypatch.setattr(pages, "_games_scheduled_today",
                        lambda season, week: False)
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_my_leagues",
        lambda viewer_user_id, account_id, season, **k: (
            [{"league_id": "L1", "platform": "sleeper", "season": 2026,
              "name": "Timed League", "is_favorite": False}], 2026))
    monkeypatch.setattr(
        "dashboard_services.accounts.schedule_account_league_reconciliation",
        lambda *a, **k: None)
    monkeypatch.setattr(pages, "get_cached_summaries",
                        lambda account_id, keys: {
                            (7, "sleeper", "L1", 2026): summary})
    monkeypatch.setattr(pages, "get_cached_summary", lambda *a: summary)
    # Hermetic enrichments: no value table, no players index on disk.
    monkeypatch.setattr(pages, "get_model_value_table_cached", lambda: [])
    import dashboard_services.api as api
    monkeypatch.setattr(api, "get_nfl_players", lambda: {})


@pytest.fixture
def holdings_cache_clean():
    import routes.user_pages_bp as pages
    pages._HOLDINGS_CACHE.clear()
    pages._HOLDINGS_INFLIGHT.clear()
    yield
    pages._HOLDINGS_CACHE.clear()
    pages._HOLDINGS_INFLIGHT.clear()


# ── Shell: warm compute embeds, slow compute defers ─────────────────────────

def test_shell_embeds_holdings_when_compute_is_fast(
        offline_client, monkeypatch, caplog):
    import logging

    import routes.user_pages_bp as pages

    _wire_shell(monkeypatch, pages, _summary())
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    with caplog.at_level(logging.INFO, logger="routes.user_pages_bp"):
        response = offline_client.get("/portfolio")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "pfTable" in body and "Alpha Back" in body
    assert "pfHoldingsBody" not in body  # no deferred placeholder
    line = [r.getMessage() for r in caplog.records
            if r.getMessage().startswith("portfolio_shell")][-1]
    assert "holdings_state=embedded" in line


def test_shell_defers_holdings_when_compute_misses_budget(
        offline_client, monkeypatch, caplog):
    import logging

    import routes.user_pages_bp as pages

    _wire_shell(monkeypatch, pages, _summary())

    def _slow_compute(valid_leagues, season):
        time.sleep(3)
        return ([], [])

    monkeypatch.setattr(pages, "_pf_holdings_compute", _slow_compute)
    monkeypatch.setattr(pages, "_PORTFOLIO_HOLDINGS_BUDGET_S", 0.2)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="routes.user_pages_bp"):
        response = offline_client.get("/portfolio")
    elapsed = time.monotonic() - started
    assert response.status_code == 200
    # The shell must not wait on the 3s compute: budget 0.2s plus the
    # rest of the (fixture-cheap) shell.
    assert elapsed < 2.0
    body = response.get_data(as_text=True)
    assert "pfSecHoldings" in body and "pfHoldingsBody" in body
    assert "Loading your players" in body
    # The table itself arrives via hydration (the string pfTable also
    # appears in the page's CSS, so assert on the rendered rows).
    assert 'id="pfBody"' not in body and "Alpha Back" not in body
    line = [r.getMessage() for r in caplog.records
            if r.getMessage().startswith("portfolio_shell")][-1]
    assert "holdings_state=deferred" in line


# ── Endpoint: same rows as the shell, fingerprint-keyed cache ───────────────

def _wire_endpoint(monkeypatch, pages, summaries):
    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 3,
                                 "season_type": "off"})
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_my_leagues",
        lambda viewer_user_id, account_id, season, **k: (
            [{"league_id": "L1", "platform": "sleeper", "season": 2026,
              "name": "Timed League", "is_favorite": False}], 2026))
    monkeypatch.setattr(pages, "get_cached_summaries",
                        lambda account_id, keys: summaries)


def test_holdings_endpoint_returns_shell_rows(
        offline_client, monkeypatch, holdings_cache_clean):
    import routes.user_pages_bp as pages

    _wire_endpoint(monkeypatch, pages,
                   {(7, "sleeper", "L1", 2026): _summary()})
    monkeypatch.setattr(pages, "get_model_value_table_cached", lambda: [])
    import dashboard_services.api as api
    monkeypatch.setattr(api, "get_nfl_players", lambda: {})
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    data = offline_client.get("/api/portfolio-holdings").get_json()
    assert data["ok"] is True
    assert data["num_leagues"] == 1
    rows = {r["pid"]: r for r in data["holdings"]}
    assert set(rows) == {"p1", "p2"}
    assert rows["p1"]["name"] == "Alpha Back"
    assert rows["p1"]["shares"] == 1
    assert rows["p1"]["in_leagues"] == ["Timed League"]


def test_holdings_endpoint_cache_keys_on_summary_fingerprint(
        offline_client, monkeypatch, holdings_cache_clean):
    import routes.user_pages_bp as pages

    summaries = {(7, "sleeper", "L1", 2026): _summary()}
    _wire_endpoint(monkeypatch, pages, summaries)
    calls = {"n": 0}

    def _counting_compute(cards, season):
        calls["n"] += 1
        return ([{"pid": "p1", "value": 10.0}], [])

    monkeypatch.setattr(pages, "_pf_holdings_compute", _counting_compute)
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    first = offline_client.get("/api/portfolio-holdings").get_json()
    assert first["ok"] is True and calls["n"] == 1
    # Same summaries -> fingerprint hit, no recompute.
    second = offline_client.get("/api/portfolio-holdings").get_json()
    assert second["ok"] is True and calls["n"] == 1
    # A rebuilt summary (new generated_at) re-keys the payload: the
    # next read MUST recompute rather than serve the old rows.
    summaries[(7, "sleeper", "L1", 2026)] = _summary(
        generated_at="2026-12-20T17:00:00+00:00")
    third = offline_client.get("/api/portfolio-holdings").get_json()
    assert third["ok"] is True and calls["n"] == 2


def test_holdings_endpoint_requires_account(offline_client):
    response = offline_client.get("/api/portfolio-holdings")
    assert response.status_code == 401


# ── Per-section timing lines ────────────────────────────────────────────────

def test_matchup_build_logs_component_timing(monkeypatch, caplog):
    import logging

    import routes.user_pages_bp as pages

    monkeypatch.setattr(
        "dashboard_services.matchups.build_matchup_preview",
        lambda **k: [{"matchup_id": 1}])
    monkeypatch.setattr(
        "utils.utils.build_status_for_week", lambda *a: {})
    monkeypatch.setattr(pages, "build_projections_by_week",
                        lambda *a: {3: {"projections": {"p1": 12.0}}})
    pages._LIVE_MATCHUP_CACHE.clear()
    with caplog.at_level(logging.INFO, logger="routes.user_pages_bp"):
        pages._compute_live_matchups(
            ("sleeper", "L1", 2026, 3), "sleeper", "L1", 2026, 3,
            {"roster_map": {}, "players": {}, "players_index": {},
             "teams_index": {}, "raw_scoring_settings": {}})
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith("portfolio_matchup_build")]
    assert lines, "matchup build timing line not emitted"
    for field in ("preview_ms=", "status_ms=", "proj_ms=", "total_ms="):
        assert field in lines[-1]


def test_actions_scan_timing_is_wired():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    assert "portfolio_actions_scan" in source
    assert "_league_times.append" in source
    assert "fragment_hits=%d" in source


def test_holdings_client_hydration_is_wired():
    source = (ROOT / "static" / "app.js").read_text()
    assert "/api/portfolio-holdings" in source
    assert "function loadHoldings(attempt)" in source
    assert "id === 'pfSecHoldings'" in source
    assert "__pfRefreshHoldings" in source
    # The deferred placeholder the client fills lives in the body builder.
    app_source = (ROOT / "app.py").read_text()
    assert "holdings_deferred" in app_source
    assert "pfHoldingsBody" in app_source
