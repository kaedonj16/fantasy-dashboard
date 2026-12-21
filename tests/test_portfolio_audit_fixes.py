"""Portfolio audit fixes (2026-12-20): shell timing + peek-only embed, card
lanes 4, matchup-bundle SWR pin, Fleaflicker per-league circuit breaker,
per-account card-resolution memo, pending-poll backoff, pull-to-refresh
covering all cards, and ESPN-denial -> reconnect_required propagation."""

import threading
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


# ── Client: card lanes, pending backoff, PTR covers all cards ───────────────

def _portfolio_iife():
    source = (ROOT / "static" / "app.js").read_text()
    return source.split("/* Portfolio cards:")[1].split("window.brInitPortfolioCards")[0]


def test_portfolio_card_queue_runs_four_lanes():
    iife = _portfolio_iife()
    # 2 was the 2 GB-box setting; the server build/warm caps are 4 now.
    assert "var MAX_REQUESTS = 4;" in iife
    assert "var MAX_REQUESTS = 2;" not in iife


def test_pending_repoll_backs_off_after_a_minute():
    iife = _portfolio_iife()
    assert "var PENDING_BACKOFF_AFTER_MS = 60000;" in iife
    assert "var PENDING_BACKOFF_DELAY_MS = 15000;" in iife
    # The pending branch tracks the stretch start and picks the delay from it.
    pending = iife.split("if (result.pending) {")[1].split("} else if")[0]
    assert "_pfPendingSince" in pending
    assert "PENDING_BACKOFF_DELAY_MS" in pending
    # A manual (reset) schedule restarts the stretch at the fast cadence.
    assert "card._pfPendingSince = 0" in iife


def test_refresh_covers_all_cards_not_just_visible():
    iife = _portfolio_iife()
    refresh = iife.split("function refresh(ownerArg) {")[1].split("function bind(owner)")[0]
    # PTR (and the sheet refresh sharing this flow) posts every card in
    # <=4 batches; visible-only left below-fold leagues on old timestamps.
    assert "owner.cards(false)" in refresh
    assert "owner.cards(true)" not in refresh
    # The 45s background live poll stays visible-only by design.
    polling = iife.split("function startPolling(owner) {")[1].split("function replaceGeneration")[0]
    assert "owner.cards(true)" in polling


# ── Matchup bundle SWR: serves stale, singleflights the rebuild ────────────

@pytest.fixture()
def live_matchup_env(monkeypatch):
    pytest.importorskip("flask")
    pytest.importorskip("pandas")  # the background rebuild imports app
    import routes.user_pages_bp as pages

    pages._LIVE_MATCHUP_CACHE.clear()
    pages._LIVE_MATCHUP_LOCKS.clear()
    pages._LIVE_MATCHUP_REBUILDING.clear()
    pages._LIVE_MATCHUP_MISS_SINCE.clear()
    pages._LIVE_MATCHUP_RETRY_SCHEDULED.clear()
    calls = {"build": 0}

    def _preview(**_kwargs):
        calls["build"] += 1
        return [{"left": {"roster_id": "1"}, "right": {"roster_id": "2"}}]

    monkeypatch.setattr(
        "dashboard_services.matchups.build_matchup_preview", _preview)
    monkeypatch.setattr(
        "utils.utils.build_status_for_week", lambda *a, **k: {})
    monkeypatch.setattr(
        pages, "build_projections_by_week",
        lambda season, week, _settings=None: {week: {"projections": {}}})
    return pages, calls


def _wait_until(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_matchup_swr_serves_stale_and_singleflights_rebuild(
        live_matchup_env, monkeypatch):
    pages, calls = live_matchup_env
    key = ("sleeper", "L1", 2026, 6)
    stale = ([{"stale": True}], {}, {})
    # Past the 30s TTL, inside the stale grace window.
    pages._LIVE_MATCHUP_CACHE[key] = (time.time() - 60, stale)
    gate = threading.Event()
    entered = threading.Event()

    def _slow_preview(**_kwargs):
        entered.set()
        gate.wait(timeout=5)
        calls["build"] += 1
        return [{"left": {"roster_id": "1"}, "right": {"roster_id": "2"}}]

    monkeypatch.setattr(
        "dashboard_services.matchups.build_matchup_preview", _slow_preview)
    try:
        # Two simultaneous card reads of the same league/week: both serve
        # the stale bundle immediately...
        first = pages._build_live_matchups("sleeper", "L1", 2026, 6, {})
        second = pages._build_live_matchups("sleeper", "L1", 2026, 6, {})
        assert first is stale and second is stale
        # ...and exactly one background rebuild is in flight for the key.
        assert entered.wait(timeout=2.0)
        assert key in pages._LIVE_MATCHUP_REBUILDING
        assert calls["build"] == 0  # still gated: no build has completed
    finally:
        gate.set()
    # The single rebuild lands and replaces the entry; no second build ran.
    assert _wait_until(lambda: pages._LIVE_MATCHUP_CACHE[key][1] is not stale)
    assert _wait_until(lambda: key not in pages._LIVE_MATCHUP_REBUILDING)
    assert calls["build"] == 1


# ── Fleaflicker per-league circuit breaker ──────────────────────────────────

flea = pytest.importorskip("dashboard_services.providers.fleaflicker_api")
from dashboard_services.providers.base import ProviderUnavailableError


@pytest.fixture(autouse=True)
def _clear_flea_state():
    flea._CACHE.clear()
    flea._FAIL_CACHE.clear()
    flea._OPTIONAL_FAIL.clear()
    flea._TX_BY_WEEK.clear()
    flea._LEAGUE_BREAKER.clear()
    yield
    flea._LEAGUE_BREAKER.clear()


def _flea_response(payload, status=200):
    result = Mock(status_code=status, headers={}, cookies={})
    result.json.return_value = payload
    result.raise_for_status.return_value = None
    result.text = ""
    return result


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_fleaflicker_breaker_opens_and_fails_fast_per_league(mock_get, monkeypatch):
    monkeypatch.setattr(flea, "_TRANSIENT_RETRY_SLEEP", 0)
    mock_get.return_value = _flea_response({"error": "boom"}, status=503)
    provider = flea.FleaflickerProvider()
    with pytest.raises(ProviderUnavailableError):
        provider._call("FetchLeagueStandings", "14153", 2026)
    calls_after_trip = mock_get.call_count
    assert flea._league_breaker_failure("14153") is not None

    # A different method for the SAME league (a different per-key fail-cache
    # entry) now fails immediately from the breaker: no new network call.
    with pytest.raises(ProviderUnavailableError):
        provider._call("FetchLeagueRules", "14153", 2026, include_season=False)
    assert mock_get.call_count == calls_after_trip

    # The breaker is per-league: another league still goes live (clear the
    # separate host-down memo, which is auth-scoped, to isolate the league
    # layer -- the league breaker must not leak across leagues).
    flea._OPTIONAL_FAIL.clear()
    mock_get.return_value = _flea_response({"league": {"id": 22222}})
    out = provider._call("FetchLeagueStandings", "22222", 2026)
    assert out["league"]["id"] == 22222
    assert mock_get.call_count > calls_after_trip


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_fleaflicker_breaker_closes_after_cooldown(mock_get, monkeypatch):
    monkeypatch.setattr(flea, "_TRANSIENT_RETRY_SLEEP", 0)
    mock_get.return_value = _flea_response({"error": "boom"}, status=503)
    provider = flea.FleaflickerProvider()
    with pytest.raises(ProviderUnavailableError):
        provider._call("FetchLeagueStandings", "14153", 2026)
    assert flea._league_breaker_failure("14153") is not None
    # Age the trip past the cooldown: the next call goes live again.
    ts, exc = flea._LEAGUE_BREAKER["14153"]
    flea._LEAGUE_BREAKER["14153"] = (
        ts - flea._LEAGUE_BREAKER_COOLDOWN_S - 1, exc)
    assert flea._league_breaker_failure("14153") is None
    flea._FAIL_CACHE.clear()  # the per-key fail cache has its own 30s TTL
    flea._OPTIONAL_FAIL.clear()  # host memo (30s) is shorter than the 60s
    # league cooldown, so it has expired by the time the breaker opens
    mock_get.return_value = _flea_response({"league": {"id": 14153}})
    out = provider._call("FetchLeagueStandings", "14153", 2026)
    assert out["league"]["id"] == 14153


@patch("dashboard_services.providers.fleaflicker_api._request_get")
def test_fleaflicker_explicit_refresh_resets_breaker(mock_get, monkeypatch):
    monkeypatch.setattr(flea, "_TRANSIENT_RETRY_SLEEP", 0)
    mock_get.return_value = _flea_response({"error": "boom"}, status=503)
    provider = flea.FleaflickerProvider()
    with pytest.raises(ProviderUnavailableError):
        provider._call("FetchLeagueStandings", "14153", 2026)
    assert flea._league_breaker_failure("14153") is not None
    # Refresh Data busts the league's caches; it must reset the breaker too
    # or the refresh itself would keep re-raising the remembered outage.
    flea.clear_fleaflicker_league_caches("14153", 2026)
    assert flea._league_breaker_failure("14153") is None
    flea._FAIL_CACHE.clear()  # per-key fail cache, its own 30s TTL
    flea._OPTIONAL_FAIL.clear()  # host memo, its own 30s TTL
    mock_get.return_value = _flea_response({"league": {"id": 14153}})
    out = provider._call("FetchLeagueStandings", "14153", 2026)
    assert out["league"]["id"] == 14153


# ── ESPN denial -> portfolio summary reconnect_required ─────────────────────

def _espn_summary_env(monkeypatch, denied, ctx):
    import dashboard_services.portfolio_summary as ps
    stored = {}
    monkeypatch.setattr(ps, "_store_persistent",
                        lambda key, value: stored.__setitem__(key, value))
    monkeypatch.setattr(
        "dashboard_services.providers.espn_api.espn_denial_current",
        lambda league_id, season: denied)
    # No DB in unit tests: the viewer resolution is not what is under test.
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_viewer_for_league",
        lambda *a, **k: {})
    membership = {"platform": "espn", "league_id": "887776065",
                  "season": 2026, "name": "Denied League"}
    return ps, stored, membership, (lambda p, lid, s: ctx)


def test_espn_denial_current_reads_fresh_denial_memos(monkeypatch):
    pytest.importorskip("espn_api")
    from dashboard_services.providers import espn_api
    monkeypatch.setattr(espn_api, "_anon_denied_until", {})
    monkeypatch.setattr(espn_api, "_auth_denied_until", {})
    assert espn_api.espn_denial_current("887776065", 2026) is False
    # A denial recorded from a fresh ESPN response, inside its window.
    monkeypatch.setattr(
        espn_api, "_anon_denied_until",
        {(2026, "887776065"): time.time() + 300})
    assert espn_api.espn_denial_current("887776065", 2026) is True
    # Another league's denial does not leak into this league's read.
    assert espn_api.espn_denial_current("999", 2026) is False
    # An expired window is not current.
    monkeypatch.setattr(
        espn_api, "_anon_denied_until",
        {(2026, "887776065"): time.time() - 1})
    assert espn_api.espn_denial_current("887776065", 2026) is False
    # Authenticated denials count too (keyed by credential fingerprint).
    monkeypatch.setattr(
        espn_api, "_auth_denied_until",
        {(2026, "887776065", "fp"): time.time() + 300})
    assert espn_api.espn_denial_current("887776065", 2026) is True


def test_espn_denied_summary_becomes_reconnect_required(monkeypatch):
    ps, stored, membership, loader = _espn_summary_env(
        monkeypatch, denied=True, ctx={"_cache_stale": True, "rosters": []})
    result = ps.build_league_summary(7, membership, loader)
    assert result["state"] == "reconnect_required"
    assert result["failure_category"] == "auth_required"
    # Persisted, so card readers stop serving the last "ready" summary.
    assert stored[ps.cache_key(7, "espn", "887776065", 2026)]["state"] \
        == "reconnect_required"


def test_espn_denied_summary_without_context_becomes_reconnect(monkeypatch):
    ps, stored, membership, loader = _espn_summary_env(
        monkeypatch, denied=True, ctx=None)
    result = ps.build_league_summary(7, membership, loader)
    assert result["state"] == "reconnect_required"


def test_espn_no_denial_keeps_normal_summary_flow(monkeypatch):
    ps, stored, membership, loader = _espn_summary_env(
        monkeypatch, denied=False, ctx={"_cache_stale": True, "rosters": []})
    result = ps.build_league_summary(7, membership, loader)
    assert result["state"] != "reconnect_required"


def test_espn_fresh_context_outranks_denial_memo(monkeypatch):
    # A context that just rebuilt successfully means live ESPN loads are
    # working; an earlier denial window must not flip the card.
    ps, stored, membership, loader = _espn_summary_env(
        monkeypatch, denied=True, ctx={"rosters": []})
    result = ps.build_league_summary(7, membership, loader)
    assert result["state"] != "reconnect_required"


# ── Per-account card-resolution memo ────────────────────────────────────────

def test_account_leagues_memoized_per_account(monkeypatch):
    pytest.importorskip("flask")
    import routes.user_pages_bp as pages

    pages._ACCOUNT_LEAGUES_MEMO.clear()
    calls = {"n": 0}

    def _fake_resolve(account_id, current_season=None):
        calls["n"] += 1
        return [{"platform": "sleeper", "league_id": "L1",
                 "season": current_season}]

    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues", _fake_resolve)
    first = pages._resolve_account_leagues_memoized(7, 2026)
    second = pages._resolve_account_leagues_memoized(7, 2026)
    assert first is second and calls["n"] == 1
    # A different account never shares the entry.
    pages._resolve_account_leagues_memoized(8, 2026)
    assert calls["n"] == 2
    # A different season is a different resolution.
    pages._resolve_account_leagues_memoized(7, 2025)
    assert calls["n"] == 3
    # Past the seconds-scale TTL the resolution is re-run.
    key = ("7", 2026)
    ts, value = pages._ACCOUNT_LEAGUES_MEMO[key]
    pages._ACCOUNT_LEAGUES_MEMO[key] = (
        ts - pages._ACCOUNT_LEAGUES_MEMO_TTL_S - 1, value)
    pages._resolve_account_leagues_memoized(7, 2026)
    assert calls["n"] == 4


# ── Shell phase timing ──────────────────────────────────────────────────────

def test_portfolio_shell_logs_phase_timing(offline_client, monkeypatch, caplog):
    import logging
    from datetime import datetime, timezone

    import routes.user_pages_bp as pages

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
    monkeypatch.setattr(pages, "get_cached_summary", lambda *a: {
        "platform": "sleeper", "league_id": "L1", "season": 2026,
        "name": "Timed League", "state": "ready",
        "wins": 7, "losses": 4, "ties": 0, "record": "7-4", "rank": 2,
        "total_teams": 12, "pf": 1234.5, "streak": ["W"],
        "pos_user_rank": {"QB": 3, "RB": 5, "WR": 2, "TE": 8},
        "pos_user_pctile": {"QB": 70.0, "RB": 55.0, "WR": 85.0, "TE": 30.0},
        "all_players": {}, "total_value": 0.0, "offseason": False,
        "urgency": 2.8, "team_name": "My Team",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    })
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    with caplog.at_level(logging.INFO, logger="routes.user_pages_bp"):
        response = offline_client.get("/portfolio")
    assert response.status_code == 200
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith("portfolio_shell")]
    assert lines, "shell timing line not emitted"
    line = lines[-1]
    for field in ("resolver_ms=", "summaries_ms=", "insights_ms=",
                  "render_ms=", "total_ms=", "leagues=1"):
        assert field in line


def test_shell_embed_is_peek_only():
    """The shell embed serves only already-cached Bye/Rooting payloads.

    It used to run the embed compute on a budget thread; the budget
    capped the shell's wait but not the abandoned thread's provider
    work, which fed the thread starvation behind the 2026-12-20
    insights_ms=7833 shell. The computes belong to the endpoints'
    background kicks; the shell peeks the same caches they fill.
    """
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    shell = source.split("def page_portfolio():")[1].split(
        "def build_watchlist_page_body")[0]
    assert "_pf_light_cache_key()" in shell
    assert "_bye_cache_get(_embed_key)" in shell
    assert "_insights_cache_get(_embed_key)" in shell
    assert "_pf_embed_payloads(" not in shell
    assert "_compute_portfolio_bye(" not in shell
    assert "_compute_portfolio_insights(" not in shell
    assert "embed_state=" in shell


def _timed_shell_summary():
    from datetime import datetime, timezone
    return {
        "platform": "sleeper", "league_id": "L1", "season": 2026,
        "name": "Timed League", "state": "ready",
        "wins": 7, "losses": 4, "ties": 0, "record": "7-4", "rank": 2,
        "total_teams": 12, "pf": 1234.5, "streak": ["W"],
        "pos_user_rank": {"QB": 3, "RB": 5, "WR": 2, "TE": 8},
        "pos_user_pctile": {"QB": 70.0, "RB": 55.0, "WR": 85.0, "TE": 30.0},
        "all_players": {}, "total_value": 0.0, "offseason": False,
        "urgency": 2.8, "team_name": "My Team",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def test_shell_embed_miss_computes_nothing_hit_embeds(
        offline_client, monkeypatch, caplog):
    import logging

    import routes.user_pages_bp as pages

    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 15,
                                 "season_type": "reg"})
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
    monkeypatch.setattr(pages, "get_cached_summary",
                        lambda *a: _timed_shell_summary())

    def _boom(*a, **k):
        raise AssertionError("embed compute ran on the shell")

    monkeypatch.setattr(pages, "_compute_portfolio_bye", _boom)
    monkeypatch.setattr(pages, "_compute_portfolio_insights", _boom)
    monkeypatch.setattr(pages, "_pf_light_base", _boom)
    monkeypatch.setattr(pages, "_pf_disk_get", lambda *a, **k: None)
    monkeypatch.setattr(pages, "_pf_slate_ahead", lambda season, week: True)
    pages._BYE_CACHE.clear()
    pages._INSIGHTS_CACHE.clear()

    def _shell_line():
        lines = [r.getMessage() for r in caplog.records
                 if r.getMessage().startswith("portfolio_shell")]
        return lines[-1] if lines else ""

    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    try:
        with caplog.at_level(logging.INFO, logger="routes.user_pages_bp"):
            response = offline_client.get("/portfolio")
        assert response.status_code == 200
        assert "embed_state=miss" in _shell_line()
        assert b"pf-bye-embedded" not in response.data

        # A payload an endpoint compute already cached IS embedded,
        # still without any compute on the shell.
        pages._bye_cache_put((7, 2026, 15), {
            "week": 16, "rows": [], "total_out": 0,
            "scan": {"scanned": 1, "total": 1, "incomplete": False},
        })
        with caplog.at_level(logging.INFO, logger="routes.user_pages_bp"):
            response = offline_client.get("/portfolio")
        assert response.status_code == 200
        assert "embed_state=embedded" in _shell_line()
        assert b"pf-bye-embedded" in response.data
    finally:
        pages._BYE_CACHE.clear()
        pages._INSIGHTS_CACHE.clear()
