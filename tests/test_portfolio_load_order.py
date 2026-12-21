"""Portfolio load-order fix (Kaedon, 2026-12-21).

The My Leagues page must load in this order: (1) the Overview header,
(2) the league cards WITH their matchup previews, (3) Front Office,
(4) Portfolio Insights. These tests pin the mechanisms behind that
order:

- a card settles its matchup as soon as the live entry exists, even
  while its summary is still revalidating (decoupled settle);
- the shell primes the live-matchup cache (peek + kick during the
  shell request) and seeds the proj tile from last-good entries;
- live-matchup rebuilds get a priority lane at the aggregate heavy
  gate, and dropped rebuilds retry on a ladder instead of waiting for
  the next client poll;
- Front Office is strictly gated on the cards settling (no flat
  timeout fallback);
- one visible sort control, and the header card is "Overview".
"""
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("flask")
pytest.importorskip("pandas")


# ── Decoupled card settle ────────────────────────────────────────────

def _membership():
    return {"platform": "sleeper", "league_id": "L1", "season": 2026,
            "name": "League"}


def test_card_settles_on_ready_matchup_with_stale_summary(
        offline_client, monkeypatch):
    import routes.user_pages_bp as pages
    from datetime import datetime, timedelta, timezone
    stale = {"state": "ready", "record": "8-2", "league_id": "L1",
             "generated_at": (datetime.now(timezone.utc)
                              - timedelta(seconds=3610)).isoformat()}
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership()])
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.get_cached_summary",
        lambda *a: stale)
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: {"rosters": [], "league": {}})
    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 3})
    monkeypatch.setattr(pages, "_kick_summary_refresh",
                        lambda account_id, membership: True)
    monkeypatch.setattr(pages, "api_portfolio_matchup", lambda: {
        "live": True, "status": "pre",
        "you": {"name": "You", "score": 0.0, "proj": 110.0},
        "opp": {"name": "Opp", "score": 0.0, "proj": 100.0},
    })
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get(
        "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    body = response.json
    # The matchup is ready, so the card is ready -- the stale summary
    # reports on its own flag and revalidates in the background.
    assert body["state"] == "ready"
    assert body["pending"] is False
    assert body["matchup_pending"] is False
    assert body["summary_pending"] is True
    assert body["matchup"]["live"] is True


def test_card_still_pending_on_pending_matchup_with_fresh_summary(
        offline_client, monkeypatch):
    import routes.user_pages_bp as pages
    from datetime import datetime, timezone
    fresh = {"state": "ready", "record": "8-2", "league_id": "L1",
             "generated_at": datetime.now(timezone.utc).isoformat()}
    monkeypatch.setattr(
        "dashboard_services.accounts.resolve_account_leagues",
        lambda *a, **k: [_membership()])
    monkeypatch.setattr(
        "dashboard_services.portfolio_summary.get_cached_summary",
        lambda *a: fresh)
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: {"rosters": [], "league": {}})
    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 3})
    monkeypatch.setattr(pages, "api_portfolio_matchup", lambda: {
        "live": False, "state": "pending", "pending": True,
        "retry_after_ms": 3000,
    })
    with offline_client.session_transaction() as sess:
        sess["account_id"] = 7
    response = offline_client.get(
        "/api/portfolio/card?platform=sleeper&league_id=L1&season=2026")
    assert response.status_code == 200
    body = response.json
    assert body["state"] == "pending"
    assert body["pending"] is True
    assert body["matchup_pending"] is True
    assert body["summary_pending"] is False


# ── Heavy-gate priority lane + retry ladder ──────────────────────────

def test_priority_kick_waits_for_a_heavy_slot(monkeypatch):
    import app as appmod
    # Swap in a private gate so the drain/release accounting is exact
    # (the process-wide semaphore may have foreign holders in flight).
    sem = threading.BoundedSemaphore(2)
    monkeypatch.setattr(appmod, "_BG_HEAVY_SEM", sem)
    assert sem.acquire(blocking=False)
    assert sem.acquire(blocking=False)
    # A plain kick drops instantly while the gate is full...
    assert appmod._heavy_kick_acquire() is None
    # ...but a priority kick waits and wins the next freed slot.
    def _release_soon():
        time.sleep(0.3)
        sem.release()
    threading.Thread(target=_release_soon, daemon=True).start()
    token = appmod._heavy_kick_acquire(priority=True)
    assert token == "slot"
    appmod._heavy_kick_release(token)
    # One of the two drained slots came back via the release thread +
    # priority acquire/release cycle above; return the other one.
    sem.release()


def test_retry_ladder_extends_past_one_retry():
    import routes.user_pages_bp as pages
    assert len(pages._LIVE_MATCHUP_RETRY_DELAYS_S) >= 3
    assert list(pages._LIVE_MATCHUP_RETRY_DELAYS_S) == sorted(
        pages._LIVE_MATCHUP_RETRY_DELAYS_S)


# ── Shell priming ────────────────────────────────────────────────────

def _prime_card():
    return {"league_id": "L1", "name": "Alpha", "platform": "sleeper",
            "season": 2026}


def test_prime_kicks_rebuild_for_cache_miss(monkeypatch):
    import routes.user_pages_bp as pages
    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 5,
                                 "season_type": "reg"})
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: {"resolved_league_id": "L1",
                                         "viewer": {"viewer_roster_id": "3"}})
    pages._LIVE_MATCHUP_CACHE.pop(("sleeper", "L1", 2026, 5), None)
    kicks = []
    monkeypatch.setattr(pages, "_schedule_live_matchup_rebuild",
                        lambda *a, **k: kicks.append(a))
    manifest, rows = pages._pf_prime_live_matchups(
        [_prime_card()], 2026, 5, None)
    assert kicks, "a shell-time cache miss must kick the rebuild"
    assert manifest["sleeper|L1|2026"] == {"cached": False, "fresh": False}
    assert rows == []


def test_prime_seeds_receipts_from_last_good_entry(monkeypatch):
    import routes.user_pages_bp as pages
    monkeypatch.setattr(pages, "get_nfl_state",
                        lambda: {"season": 2026, "week": 5,
                                 "season_type": "reg"})
    ctx = {"resolved_league_id": "L1", "viewer": {"viewer_roster_id": "3"}}
    monkeypatch.setattr(pages, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    key = ("sleeper", "L1", 2026, 5)
    # Stale inside the grace window: last-good, still primeable.
    pages._LIVE_MATCHUP_CACHE[key] = (
        time.time() - pages._LIVE_MATCHUP_TTL - 10, ([], {}, {}), False)
    monkeypatch.setattr(pages, "_portfolio_week_receipts", lambda *a, **k: {
        "week": 5, "status": "pre",
        "you": {"name": "You", "score": 0.0, "proj": 120.0},
        "opp": {"name": "Opp", "score": 0.0, "proj": 100.0},
    })
    kicks = []
    monkeypatch.setattr(pages, "_schedule_live_matchup_rebuild",
                        lambda *a, **k: kicks.append(a))
    try:
        manifest, rows = pages._pf_prime_live_matchups(
            [_prime_card()], 2026, 5, None)
    finally:
        pages._LIVE_MATCHUP_CACHE.pop(key, None)
    assert manifest["sleeper|L1|2026"] == {"cached": True, "fresh": False}
    assert len(rows) == 1
    assert rows[0]["key"] == "sleeper|L1|2026"
    assert rows[0]["youProj"] == 120.0 and rows[0]["oppProj"] == 100.0


# ── Rendered order / naming / tile ───────────────────────────────────

def _league(lid="1", name="Alpha", **kw):
    lg = {
        "league_id": lid, "name": name, "platform": "sleeper",
        "season": 2026, "wins": 5, "losses": 2, "ties": 0,
        "record": "5-2", "rank": 2, "total_teams": 10, "pf": 812.4,
        "total_value": 4200.0, "all_players": {}, "streak": ["W", "W", "L"],
        "urgency": 3, "pos_user_vals": {}, "pos_league_avgs": {},
        "pos_user_pctile": {},
        "pos_user_rank": {"QB": 4, "RB": 9, "WR": 2, "TE": 6},
        "offseason": False, "team_name": "Team " + name,
        "is_favorite": False,
    }
    lg.update(kw)
    return lg


def _render(leagues, **kw):
    from app import app, build_portfolio_body
    args = dict(
        num_leagues=len(leagues), holdings=[], nfl_exposure=[],
        cross_pos={}, total_wins=5, total_losses=2, total_ties=0,
        current_week=8,
    )
    args.update(kw)
    with app.test_request_context("/"):
        return build_portfolio_body("kaedon", leagues, leagues, 2026, **args)


def test_overview_heading_and_cards_keep_my_leagues():
    html = _render([_league()])
    assert ">Overview</h1>" in html
    assert "<h2>My Leagues</h2>" in html


def test_league_cards_render_before_front_office():
    # Superseded by Variant 4 (2026-12-21, follow-up PR): the Front
    # Office rail now sits beside the cards in the two-column layout
    # (first in DOM for the mobile order). The load-order invariant
    # that survives is the board's strict primary-settled gate, pinned
    # in test_front_office_strictly_gated_on_cards_settled below.
    html = _render([_league()])
    assert "pf-layout" in html
    assert html.index("id='pfMovesCard'") < html.index("pf-lg-grid")


def test_proj_tile_paints_from_primed_receipts():
    rows = [{"key": "sleeper|1|2026", "name": "Alpha", "opp": "Opp",
             "status": "pre", "youScore": 0.0, "oppScore": 0.0,
             "youProj": 120.0, "oppProj": 100.0}]
    html = _render([_league()], proj_receipts=rows)
    assert "data-portfolio-proj-record>1-0</span>" in html
    # Without primed receipts the tile keeps its loading placeholder.
    html2 = _render([_league()])
    assert "data-portfolio-proj-record>—</span>" in html2


def test_front_office_strictly_gated_on_cards_settled():
    js = (ROOT / "static" / "app.js").read_text()
    board = js[js.index("window.__pfBoardInit"):]
    board = board[:board.index("window.__pfRefreshBoard")]
    assert "setTimeout(kick, 8000)" not in board
    assert "br:portfolio-primary-settled" in board
    assert "__pfPrimarySettled" in board
    # The card owner records the settle so a late board init still kicks.
    assert "window.__pfPrimarySettled = true" in js
