"""Speed work for the /portfolio page build (2026-12-20).

Two changes, both behavior-preserving:

1. The account path used to read each league's cached summary with its own
   Postgres round trip (get_cached_summary per league, sequentially). The
   page now bulk-prefetches every league's summary in ONE query via
   get_cached_summaries and only falls back to the per-league read when the
   bulk read is unavailable (returns None).
2. The holdings bye/status enrichment used to copy the entire NFL players
   index (via _pf_players_with_byes) on every load to look up only the
   holdings pids. It now resolves each holding's bye from the per-season
   team bye map directly, with identical semantics.
"""
import json
from datetime import datetime, timezone

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


# ── get_cached_summaries (dashboard_services.portfolio_summary) ─────────────

class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows, calls):
        self._rows = rows
        self._calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self._calls.append((sql, params))
        return _FakeCursor(self._rows)


def _wire_fake_db(monkeypatch, rows, calls):
    import dashboard_services.accounts as accounts
    import dashboard_services.db as db

    monkeypatch.setattr(accounts, "init_accounts_tables", lambda: None)
    monkeypatch.setattr(db, "get_conn", lambda: _FakeConn(rows, calls))


def test_bulk_summary_read_is_one_query_and_keyed(monkeypatch):
    from dashboard_services.portfolio_summary import (
        cache_key, get_cached_summaries,
    )

    calls = []
    rows = [
        {"platform": "sleeper", "league_id": "L1", "season": 2026,
         "summary": json.dumps({"state": "ready", "name": "One"})},
        {"platform": "espn", "league_id": "L2", "season": 2026,
         "summary": {"state": "ready", "name": "Two"}},  # already a dict
    ]
    _wire_fake_db(monkeypatch, rows, calls)

    out = get_cached_summaries(7, [("sleeper", "L1", 2026),
                                   ("ESPN", "L2", 2026),
                                   ("sleeper", "L1", 2026),  # dupe
                                   ("yahoo", "L9", 2026)])   # not stored

    assert len(calls) == 1  # the whole portfolio in a single round trip
    assert out[cache_key(7, "sleeper", "L1", 2026)]["name"] == "One"
    assert out[cache_key(7, "espn", "L2", 2026)]["name"] == "Two"
    assert cache_key(7, "yahoo", "L9", 2026) not in out


def test_bulk_summary_read_unavailable_returns_none(monkeypatch):
    import dashboard_services.accounts as accounts
    import dashboard_services.db as db
    from dashboard_services.portfolio_summary import get_cached_summaries

    monkeypatch.setattr(accounts, "init_accounts_tables", lambda: None)

    def _boom():
        raise RuntimeError("db down")

    monkeypatch.setattr(db, "get_conn", _boom)
    assert get_cached_summaries(7, [("sleeper", "L1", 2026)]) is None


def test_bulk_summary_read_no_keys_skips_db(monkeypatch):
    import dashboard_services.db as db
    from dashboard_services.portfolio_summary import get_cached_summaries

    def _boom():
        raise AssertionError("DB must not be touched for an empty key set")

    monkeypatch.setattr(db, "get_conn", _boom)
    assert get_cached_summaries(7, []) == {}


# ── 8GB un-nerfs that ride along in this PR ─────────────────────────────────

def test_portfolio_refresh_pool_widened_for_8gb():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1]
           / "routes" / "user_pages_bp.py").read_text(encoding="utf-8")
    assert 'max_workers=4, thread_name_prefix="pf-refresh"' in src


def test_league_context_warmup_defaults_on(monkeypatch):
    """WARM_LEAGUE_CONTEXTS shipped opt-in for the 2GB Render box; on the
    8GB box the default flips to on, with an explicit opt-out."""
    import importlib

    import dashboard_services.startup_warmup as sw

    monkeypatch.delenv("WARM_LEAGUE_CONTEXTS", raising=False)
    try:
        importlib.reload(sw)
        assert sw._WARM_LEAGUE_CONTEXTS is True
        monkeypatch.setenv("WARM_LEAGUE_CONTEXTS", "0")
        importlib.reload(sw)
        assert sw._WARM_LEAGUE_CONTEXTS is False
    finally:
        monkeypatch.delenv("WARM_LEAGUE_CONTEXTS", raising=False)
        importlib.reload(sw)


# ── Page-level wiring ───────────────────────────────────────────────────────

def _summary(name="Fast League"):
    return {
        "platform": "sleeper", "league_id": "L1", "season": 2026,
        "name": name, "state": "ready",
        "wins": 7, "losses": 4, "ties": 0, "record": "7-4", "rank": 2,
        "total_teams": 12, "pf": 1234.5,
        "streak": ["W", "L", "W"],
        "pos_user_rank": {"QB": 3, "RB": 5, "WR": 2, "TE": 8},
        "pos_user_pctile": {"QB": 70.0, "RB": 55.0, "WR": 85.0, "TE": 30.0},
        "pos_user_vals": {"QB": 1.0, "RB": 1.0, "WR": 1.0, "TE": 1.0},
        "pos_league_avgs": {"QB": 1.0, "RB": 1.0, "WR": 1.0, "TE": 1.0},
        "all_players": {
            "p1": {"name": "Player One", "position": "WR", "value": 321.0,
                   "pos_rank": "WR12", "nfl_team": "BUF"},
        },
        "total_value": 321.0, "offseason": False, "urgency": 2.8,
        "team_name": "My Team",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _setup_page(offline_client, monkeypatch):
    import routes.user_pages_bp as pages

    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 3,
                                 "season_type": "reg"})
    monkeypatch.setattr(pages, "_games_scheduled_today",
                        lambda season, week: False)

    def resolve(viewer_user_id, account_id, current_season, *,
                enrich_live=True):
        return ([{
            "league_id": "L1", "platform": "sleeper", "season": 2026,
            "name": "Fast League", "is_favorite": True,
        }], 2026)

    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_my_leagues", resolve)
    monkeypatch.setattr(
        "dashboard_services.accounts.schedule_account_league_reconciliation",
        lambda *a, **k: None)
    # Holdings enrichment inputs: player p1 is on BUF (bye 7), questionable.
    monkeypatch.setattr(
        "dashboard_services.api.get_nfl_players",
        lambda: {"p1": {"team": "BUF", "injury_status": "Questionable"}})
    monkeypatch.setattr(pages, "_team_bye_map", lambda season: {"BUF": 7})
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
        sess["account_email"] = "a@example.com"
    return pages


def test_page_uses_bulk_prefetch_without_per_league_reads(
        offline_client, monkeypatch):
    pages = _setup_page(offline_client, monkeypatch)
    from dashboard_services.portfolio_summary import cache_key

    bulk_calls = []

    def _bulk(account_id, keys):
        bulk_calls.append((account_id, list(keys)))
        return {cache_key(7, "sleeper", "L1", 2026): _summary()}

    def _per_league(*a, **k):
        raise AssertionError("per-league read must not run on a bulk hit")

    monkeypatch.setattr(pages, "get_cached_summaries", _bulk)
    monkeypatch.setattr(pages, "get_cached_summary", _per_league)

    response = offline_client.get("/portfolio")
    assert response.status_code == 200
    assert b"Fast League" in response.data
    assert b"Player One" in response.data
    assert len(bulk_calls) == 1
    assert bulk_calls[0][1] == [("sleeper", "L1", 2026)]


def test_page_falls_back_to_per_league_read_when_bulk_unavailable(
        offline_client, monkeypatch):
    pages = _setup_page(offline_client, monkeypatch)

    monkeypatch.setattr(pages, "get_cached_summaries", lambda *a, **k: None)
    monkeypatch.setattr(pages, "get_cached_summary",
                        lambda *a: _summary())

    response = offline_client.get("/portfolio")
    assert response.status_code == 200
    assert b"Fast League" in response.data
    assert b"Player One" in response.data


def test_holdings_bye_enrichment_without_full_index_copy(
        offline_client, monkeypatch):
    """The bye/status columns still populate from the targeted lookup."""
    pages = _setup_page(offline_client, monkeypatch)
    from dashboard_services.portfolio_summary import cache_key

    monkeypatch.setattr(
        pages, "get_cached_summaries",
        lambda *a, **k: {cache_key(7, "sleeper", "L1", 2026): _summary()})

    def _no_copy(*a, **k):
        raise AssertionError("_pf_players_with_byes must not run in the "
                             "page build anymore")

    monkeypatch.setattr(pages, "_pf_players_with_byes", _no_copy)

    response = offline_client.get("/portfolio")
    assert response.status_code == 200
    assert b"Player One" in response.data
