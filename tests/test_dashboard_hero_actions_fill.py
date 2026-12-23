"""Dashboard hero personalization + actions cache + fill-loop fixes.

Stage 2 of the Blackedraw "team not resolved" incident:

LEG 1 (hero): the generic (per-league cached) dashboard body builds
its hero from a viewer-stripped ctx, so the Season Hub hero always
showed league-generic tiles ("League leader / Most points") and no
client fill ever rewrote it -- a signed-in user read as logged-out.
The generic body now carries the hero strip as a lazy mount and the
section API re-renders it for the resolved viewer
(dashboard_hero_section_html, same _dashboard_hero computation the
inline path uses). Guests / unresolved viewers get "" back and keep
the generic hero.

LEG 2 (actions): the Next Steps compute is a full uncached pass
(5-35s in prod) and the fill loop re-asked per poll, re-paying it.
_dashboard_actions_html_cached memoizes the rendered section per
(league, viewer, ctx build) for a short TTL. The Dec 23 follow-up
(the per-worker 120s memo almost never hit for a real visit) moved
it to the player-indicators SWR shape: a shared cross-worker
last-good, stale-while-revalidate on stamp churn, a bust gate so a
league Refresh is never answered with the pre-refresh queue, and a
single-flight synchronous compute only for a true first miss; the
SWR-specific pins live in test_dashboard_actions_cache_swr.py.

LEG 3 (fill loop): the client fill gave up after ~10 tries and froze
the loading placeholder forever. It now retries on a capped backoff
until ready, re-arms on visibility/focus, and after a minute shows a
failure note with a Retry button instead of an eternal placeholder.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

ROOT = Path(__file__).resolve().parents[1]
DASH_SRC = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(encoding="utf-8")
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")


# ── LEG 1: hero ──────────────────────────────────────────────────────────

def _hero_ctx(viewer):
    team_stats = pd.DataFrame([
        {"owner": "Alpha", "Wins": 10, "Losses": 4, "Ties": 0,
         "PF": 1500.0, "PA": 1200.0, "Streak": "W3"},
        {"owner": "Beta", "Wins": 12, "Losses": 2, "Ties": 0,
         "PF": 1400.0, "PA": 1100.0, "Streak": "W1"},
        {"owner": "Gamma", "Wins": 3, "Losses": 11, "Ties": 0,
         "PF": 900.0, "PA": 1600.0, "Streak": "L5"},
    ])
    return {
        "league_id": "123", "current_season": 2026, "platform": "sleeper",
        "current_week": 16, "team_stats": team_stats, "df_weekly": None,
        "proj_by_week": {}, "statuses": {}, "team_game_lookup": {},
        "roster_map": {}, "league": {}, "league_settings": {},
        "viewer": viewer,
    }


@pytest.fixture()
def hero_env(monkeypatch):
    """Neutralize the app-level hero dependencies that need a real
    league ctx (playoff sim caches) and the matchup-state computation
    (its own section, covered elsewhere)."""
    import app as appmod
    from dashboard_services.pages import dashboard_page as dp
    from dashboard_services.ai import league_grades

    monkeypatch.setattr(appmod, "_playoff_sim_cached", lambda *a, **kw: [])
    monkeypatch.setattr(appmod, "_title_tile_from_cache",
                        lambda *a, **kw: None)
    monkeypatch.setattr(appmod, "_playoff_tile_from_cache",
                        lambda *a, **kw: None)
    monkeypatch.setattr(appmod, "_owner_to_rid_map", lambda **kw: {})
    monkeypatch.setattr(league_grades, "viewer_league_context_grade",
                        lambda *a, **kw: {})
    monkeypatch.setattr(
        dp, "_dashboard_matchup_state",
        lambda ctx, *, last_final_week: {
            "win_prob": {}, "matchups": [], "matchup_week": 16,
            "show_preview": False,
            "viewer_rid_str": str(
                (ctx.get("viewer") or {}).get("viewer_roster_id") or ""),
            "playoff_week": False, "bye_feeding": False,
            "preview_html": "",
        })
    return dp


def test_hero_section_shows_viewers_own_team(hero_env):
    dp = hero_env
    out = dp.dashboard_hero_section_html(_hero_ctx(
        {"viewer_roster_id": 2, "viewer_team_name": "Alpha"}))
    # His team identity, his record card, his record -- not the
    # league-generic tiles the generic body carries.
    assert "Alpha" in out
    assert "Your record" in out
    assert "10-4" in out
    assert "League leader" not in out
    assert "Season Hub" not in out


def test_hero_section_empty_without_resolved_viewer(hero_env):
    dp = hero_env
    # No resolved roster: the section renders nothing and the client
    # keeps the league-generic hero already in the body.
    assert dp.dashboard_hero_section_html(_hero_ctx({})) == ""
    assert dp.dashboard_hero_section_html(
        _hero_ctx({"viewer_team_name": "Alpha"})) == ""


def test_generic_body_carries_hero_as_lazy_mount():
    # The generic build wraps its (league-generic) strip in the hero
    # mount the fill loop swaps for the per-viewer render.
    assert '\'<div data-dash-section="hero">\'' in DASH_SRC
    assert "dashboard_hero_section_html" in DASH_SRC
    # The endpoint knows the section and routes it to the renderer.
    start = APP_SRC.index("def api_dashboard_section")
    end = APP_SRC.index("@app.route", start + 10)
    src = APP_SRC[start:end]
    assert '"hero"' in src
    assert "dashboard_hero_section_html" in src


# ── LEG 2: actions cache ─────────────────────────────────────────────────

def _actions_ctx(viewer, synced="2026-12-22T00:00:00"):
    return {
        "league_id": "123", "current_season": 2026, "platform": "sleeper",
        "viewer": viewer, "_cache_synced_at": synced,
    }


def _clear_actions_state(appmod, monkeypatch):
    """Reset every actions-cache layer and keep the shared store
    inert (these tests pin the in-process semantics; the cross-worker
    layer has its own pins in test_dashboard_actions_cache_swr.py)."""
    from dashboard_services import player_details_store as pds

    appmod._DASH_ACTIONS_CACHE.clear()
    appmod._DASH_ACTIONS_LAST_GOOD.clear()
    appmod._DASH_ACTIONS_REBUILD_STATE.clear()
    monkeypatch.setattr(pds, "get_json", lambda *a, **k: None)
    monkeypatch.setattr(pds, "set_json", lambda *a, **k: False)
    # No league Refresh outstanding unless a test says otherwise.
    monkeypatch.setattr(appmod, "_league_bust_mtime", lambda *a: 0.0)


def _sync_kick(appmod, monkeypatch):
    """Run background recomputes synchronously so SWR sequences are
    deterministic."""
    monkeypatch.setattr(
        appmod, "_actions_kick_background_recompute",
        lambda bk, c: appmod._actions_background_recompute(bk, c) or True)


def test_actions_section_second_fill_is_cache_hit(monkeypatch):
    import app as appmod
    from dashboard_services.pages import dashboard_page as dp

    _clear_actions_state(appmod, monkeypatch)
    calls = []

    def counting(ctx):
        calls.append(1)
        return f"ACTIONS-{len(calls)}"

    monkeypatch.setattr(dp, "dashboard_action_queue_html", counting)
    ctx = _actions_ctx({"viewer_roster_id": 2})
    first = appmod._dashboard_actions_html_cached(ctx)
    second = appmod._dashboard_actions_html_cached(ctx)
    assert first == "ACTIONS-1"
    assert second is first
    assert calls == [1]
    _clear_actions_state(appmod, monkeypatch)


def test_actions_cache_is_per_viewer_and_per_ctx_build(monkeypatch):
    import app as appmod
    from dashboard_services.pages import dashboard_page as dp

    _clear_actions_state(appmod, monkeypatch)
    _sync_kick(appmod, monkeypatch)
    calls = []

    def counting(ctx):
        calls.append(1)
        return f"ACTIONS-{len(calls)}"

    monkeypatch.setattr(dp, "dashboard_action_queue_html", counting)
    mine = _actions_ctx({"viewer_roster_id": 2})
    other = _actions_ctx({"viewer_roster_id": 9})
    refreshed = _actions_ctx({"viewer_roster_id": 2},
                             synced="2026-12-22T01:00:00")
    assert appmod._dashboard_actions_html_cached(mine) == "ACTIONS-1"
    # A different viewer never sees my cached queue.
    assert appmod._dashboard_actions_html_cached(other) == "ACTIONS-2"
    # A routine ctx rebuild (new stamp, no Refresh requested) does
    # NOT make the fill wait on a fresh compute: the last-good queue
    # serves stale-while-revalidate and the kicked recompute lands
    # the new build's queue for the next fill. (A real league
    # Refresh -- the bust marker -- still forces a synchronous
    # recompute; see the bust-gate pin in
    # test_dashboard_actions_cache_swr.py.)
    assert appmod._dashboard_actions_html_cached(refreshed) == "ACTIONS-1"
    assert appmod._dashboard_actions_html_cached(refreshed) == "ACTIONS-3"
    assert calls == [1, 1, 1]
    _clear_actions_state(appmod, monkeypatch)


def test_actions_cache_expires_after_ttl(monkeypatch):
    import time

    import app as appmod
    from dashboard_services.pages import dashboard_page as dp

    _clear_actions_state(appmod, monkeypatch)
    _sync_kick(appmod, monkeypatch)
    calls = []

    def counting(ctx):
        calls.append(1)
        return f"ACTIONS-{len(calls)}"

    monkeypatch.setattr(dp, "dashboard_action_queue_html", counting)
    ctx = _actions_ctx({"viewer_roster_id": 2})
    assert appmod._dashboard_actions_html_cached(ctx) == "ACTIONS-1"
    # Age the stored entry past the TTL: the next fill serves the
    # last-good stale and kicks the recompute (run synchronously
    # here) instead of paying the compute on the fill thread; the
    # fill after that serves the recomputed queue.
    key = next(iter(appmod._DASH_ACTIONS_CACHE))
    _ts, payload = appmod._DASH_ACTIONS_CACHE[key]
    appmod._DASH_ACTIONS_CACHE[key] = (
        time.time() - appmod._DASH_ACTIONS_CACHE_TTL - 1, payload)
    assert appmod._dashboard_actions_html_cached(ctx) == "ACTIONS-1"
    assert appmod._dashboard_actions_html_cached(ctx) == "ACTIONS-2"
    assert calls == [1, 1]
    _clear_actions_state(appmod, monkeypatch)


def test_actions_endpoint_serves_through_cache():
    start = APP_SRC.index("def api_dashboard_section")
    end = APP_SRC.index("@app.route", start + 10)
    src = APP_SRC[start:end]
    assert "_dashboard_actions_html_cached(ctx)" in src


# ── LEG 3: fill loop never strands a section ─────────────────────────────

def _fill_scripts(monkeypatch=None):
    from dashboard_services.pages.dashboard_page import (
        _dash_generic_fill_script,
        _dash_injury_fill_script,
    )
    return (
        _dash_generic_fill_script("sleeper", 2026, "123"),
        _dash_injury_fill_script("sleeper", 2026, "123"),
    )


def test_fill_loop_retries_until_ready_with_rearm():
    generic, injury = _fill_scripts()
    for script in (generic, injury):
        # No bounded give-up counter remains in either loop.
        assert "tries < 10" not in script
        assert "tries++ < 10" not in script
        # Re-arm hooks: returning to the tab restarts pending fills.
        assert "visibilitychange" in script
        assert "focus" in script
    # The generic loop fills the hero mount too, first in the list.
    assert "'hero'" in generic


def test_fill_loop_shows_failure_state_not_eternal_loading():
    generic, injury = _fill_scripts()
    for script in (generic, injury):
        assert "Couldn&rsquo;t load this section." in script
        assert "Retry" in script
        assert "data-dash-failed" in script
    assert "data-dash-retry" in generic
    assert "data-dash-retry-injury" in injury
