"""Weekly Hub live-window speed: cached generic page + poll render cache.

Two changes pinned here:

1. ``page_weekly`` no longer bypasses the page cache during NFL live
   windows. A live load serves the (viewer-free) generic cached body --
   or the background-build skeleton on a cold cache -- exactly like a
   non-live load, and the hub's 20s /api/weekly-week poll refreshes the
   live slides. No synchronous non-generic build on the request thread.

2. ``/api/weekly-week`` keeps a ~12s server-side render cache keyed
   (platform, league, season, week, viewer roster, ls variant). A repeat
   poll inside the window serves the stored build and its stored ETag
   (so If-None-Match still answers 304) instead of paying a full
   re-render just to learn nothing changed; after the window the next
   poll rebuilds.
"""
from __future__ import annotations

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import pandas as pd


# ── page_weekly: live windows serve the generic cached body ─────────────────

def test_page_weekly_live_window_serves_cached_generic_body(monkeypatch):
    import app as appmod

    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: True)
    monkeypatch.setattr(appmod, "has_draft_ended", lambda *a, **k: True)
    monkeypatch.setattr(
        appmod, "get_page_html_from_cache", lambda *a, **k: "CACHED_GENERIC_BODY")

    def _boom(*a, **k):
        raise AssertionError("hub body built synchronously on a live load")

    monkeypatch.setattr(appmod, "build_weekly_hub_body", _boom)
    monkeypatch.setattr(
        appmod, "render_page",
        lambda title, league_id, active, body, platform, season, og_tags=None: body)

    with appmod.app.test_request_context("/sleeper/2026/L1/weekly"):
        out = appmod.page_weekly("sleeper", 2026, "L1")
    assert out == "CACHED_GENERIC_BODY"


# ── /api/weekly-week render cache ────────────────────────────────────────────

def _fake_ctx(viewer_rid="7"):
    return {
        "df_weekly": pd.DataFrame(),
        "roster_map": {},
        "players_map": {},
        "proj_by_week": {},
        "rosters": [],
        "users": [],
        "team_game_lookup": {},
        "matchups_by_week": {},
        "statuses": {},
        "players_index": {},
        "teams_index": {},
        "season": 2026,
        "current_week": 5,
        "weeks": 18,
        "resolved_league_id": "L1",
        "viewer": {"viewer_roster_id": viewer_rid},
        "roster_positions": [],
        "scoring_settings": {},
        "raw_scoring_settings": None,
        "league_settings": {},
        "league": {},
        "offseason_mode": False,
        "proj_by_roster": {},
    }


@pytest.fixture()
def weekly_week_env(monkeypatch):
    import app as appmod
    import dashboard_services.ai.weekly_recap as recap_mod
    import dashboard_services.matchups as matchups_mod
    import dashboard_services.pages.history_page as history_mod
    import utils.standings_divisions as divisions_mod

    appmod._WEEKLY_WEEK_RENDER_CACHE.clear()
    builds = {"top": 0}
    state = {"viewer_rid": "7"}

    def _top(*a, **k):
        builds["top"] += 1
        return f"TOP{builds['top']}"

    monkeypatch.setattr(
        appmod, "get_league_ctx_from_cache",
        lambda *a, **k: _fake_ctx(state["viewer_rid"]))
    # Viewer identity is resolved per request from the session
    # resolver (2026-12-30 badge-leak fix), never from the shared
    # ctx's stamp; the fixture models identity through it.
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league",
        lambda *a, **k: {"viewer_roster_id": state["viewer_rid"]})
    monkeypatch.setattr(appmod, "ensure_weekly_bits", lambda ctx: None)
    monkeypatch.setattr(appmod, "render_weekly_top_scorers_for_week", _top)
    monkeypatch.setattr(appmod, "_render_weekly_highlights", lambda *a, **k: "HL")
    monkeypatch.setattr(
        appmod, "render_matchup_carousel_weeks", lambda *a, **k: "CAROUSEL")
    monkeypatch.setattr(appmod, "_compute_fpts_against", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_games_scheduled_today", lambda *a, **k: False)
    monkeypatch.setattr(
        recap_mod, "get_cached_gotw_selection", lambda *a, **k: None)
    monkeypatch.setattr(history_mod, "weekly_wrapped_url", lambda *a, **k: "")
    monkeypatch.setattr(
        divisions_mod, "roster_division_map", lambda *a, **k: {})
    monkeypatch.setattr(
        matchups_mod, "build_slide_proj_lookups", lambda *a, **k: ({}, {}, {}))
    monkeypatch.setattr(
        matchups_mod, "slide_shared_lookups", lambda *a, **k: ({}, {}, {}))
    monkeypatch.setattr(
        matchups_mod, "make_margin_lookup", lambda *a, **k: {})
    monkeypatch.setattr(
        matchups_mod, "build_league_scores_list", lambda *a, **k: [])
    return appmod, builds, state


_URL = "/api/weekly-week?platform=sleeper&season=2026&league_id=L1&week=5&ls=0"


def test_poll_inside_window_builds_once(weekly_week_env):
    appmod, builds, _state = weekly_week_env
    client = appmod.app.test_client()

    first = client.get(_URL)
    assert first.status_code == 200
    assert first.get_json()["top_html"] == "TOP1"
    etag = first.headers.get("ETag")
    assert etag

    second = client.get(_URL)
    assert second.status_code == 200
    assert builds["top"] == 1  # served from the render cache, no rebuild
    assert second.get_json()["top_html"] == "TOP1"
    assert second.headers.get("ETag") == etag


def test_poll_inside_window_answers_304_from_cached_etag(weekly_week_env):
    appmod, builds, _state = weekly_week_env
    client = appmod.app.test_client()

    first = client.get(_URL)
    etag = first.headers.get("ETag")
    assert etag

    second = client.get(_URL, headers={"If-None-Match": etag})
    assert second.status_code == 304
    assert second.headers.get("ETag") == etag
    assert builds["top"] == 1


def _expire_render_cache(appmod):
    cache = appmod._WEEKLY_WEEK_RENDER_CACHE
    assert len(cache) == 1
    key = next(iter(cache))
    ts, payload, stored_etag, entry_ttl = cache[key]
    cache[key] = (ts - entry_ttl - 1.0, payload, stored_etag, entry_ttl)


def test_poll_after_window_rebuilds(weekly_week_env):
    appmod, builds, _state = weekly_week_env
    client = appmod.app.test_client()

    first = client.get(_URL)
    etag = first.headers.get("ETag")
    assert builds["top"] == 1

    _expire_render_cache(appmod)

    second = client.get(_URL, headers={"If-None-Match": etag})
    assert builds["top"] == 2  # expired entry rebuilt
    assert second.status_code == 200  # content moved (TOP2), so no 304
    assert second.get_json()["top_html"] == "TOP2"
    assert second.headers.get("ETag") != etag


def test_rebuild_with_unchanged_content_still_answers_304(weekly_week_env, monkeypatch):
    appmod, builds, _state = weekly_week_env
    # Constant renderer output: a rebuild after expiry is byte-identical,
    # so the ETag path must answer 304 exactly as it did before the cache.
    monkeypatch.setattr(
        appmod, "render_weekly_top_scorers_for_week",
        lambda *a, **k: builds.__setitem__("top", builds["top"] + 1) or "TOP")
    client = appmod.app.test_client()

    first = client.get(_URL)
    etag = first.headers.get("ETag")
    assert builds["top"] == 1

    _expire_render_cache(appmod)

    second = client.get(_URL, headers={"If-None-Match": etag})
    assert builds["top"] == 2  # the rebuild really happened
    assert second.status_code == 304
    assert second.headers.get("ETag") == etag


def test_render_cache_keyed_by_viewer(weekly_week_env):
    appmod, builds, state = weekly_week_env
    client = appmod.app.test_client()

    assert client.get(_URL).status_code == 200
    assert builds["top"] == 1

    state["viewer_rid"] = "9"
    resp = client.get(_URL)
    assert resp.status_code == 200
    assert builds["top"] == 2  # a different viewer never reads another's build
