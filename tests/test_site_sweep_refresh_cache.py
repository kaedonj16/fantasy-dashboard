"""Site-sweep Batch A: refresh must bust every provider cache, and a
refresh must update in place.

Pins:
- MFL: ``clear_mfl_league_caches`` evicts only the refreshed league.
  The MFL ``_CACHE`` had no clearer at all (league / standings ride an
  1800s TTL, draft results 3600s), so Refresh Data could silently
  serve up-to-an-hour-old MFL payloads while the context rebuilt
  around them -- the Dec-20 Yahoo/Fleaflicker defect, one platform
  over. All three refresh paths must call the clearer.
- Sleeper section refresh: ``refresh_league_ctx_section`` now calls
  ``clear_league_provider_cache_for_league``. The activity clearer it
  already called never covered ``_fetch_league`` (300s TTL), so the
  league object (scoring settings / roster positions) survived a
  section refresh while every other platform was busted.
- Prospects: ``rkShowLoading`` keeps a painted board (skeleton only on
  a cold load) and the pull-to-refresh settle waits on the fetch
  actually in flight, so a failed refresh leaves the last-good board.
- Waivers: the loading skeleton paints only when the section holds no
  rendered content, and load failures route through ``wvRefreshFailed``
  (keep last-good + toast) instead of replacing the section with the
  error state.
- team_play_volume: the local-JSON fallback is opt-in
  (``ALLOW_LOCAL_PLAY_VOLUME=1``). The old default keyed off the
  RENDER env var; the post-Render host does not set it, so the
  fallback silently armed itself in production.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("flask")
pytest.importorskip("bs4")

mfl_api = pytest.importorskip("dashboard_services.providers.mfl_api")
tpv = pytest.importorskip("dashboard_services.team_play_volume")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _reset_mfl_cache():
    mfl_api._CACHE.clear()
    yield
    mfl_api._CACHE.clear()


# ---------------------------------------------------------------------------
# MFL clearer
# ---------------------------------------------------------------------------

def _mfl_key(export_type, league_id, season, params=()):
    return (export_type, str(league_id), season, "", "", tuple(params))


def test_mfl_clear_evicts_only_the_refreshed_league_and_season():
    now = time.monotonic()
    mine_league = _mfl_key("league", "12345", 2026)
    mine_standings = _mfl_key("leagueStandings", "12345", 2026)
    mine_draft = _mfl_key("draftResults", "12345", 2026)
    mine_prior_season = _mfl_key("league", "12345", 2025)
    other_league = _mfl_key("league", "67890", 2026)
    for key in (mine_league, mine_standings, mine_draft,
                mine_prior_season, other_league):
        mfl_api._CACHE[key] = (now, {"key": key})

    mfl_api.clear_mfl_league_caches("12345", 2026)

    assert mine_league not in mfl_api._CACHE
    assert mine_standings not in mfl_api._CACHE
    assert mine_draft not in mfl_api._CACHE
    # Other seasons of the same room and other leagues survive.
    assert mine_prior_season in mfl_api._CACHE
    assert other_league in mfl_api._CACHE

    # Seasonless clear drops every season of the league.
    mfl_api.clear_mfl_league_caches("12345")
    assert mine_prior_season not in mfl_api._CACHE
    assert other_league in mfl_api._CACHE


def test_mfl_refresh_refetches_after_clear(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        resp = Mock(status_code=200)
        resp.json.return_value = {"league": {"id": "12345", "n": len(calls)}}
        resp.raise_for_status.return_value = None
        return resp

    monkeypatch.setattr(mfl_api, "_request_get", fake_get)
    provider = mfl_api.MFLProvider()
    first = provider._export("league", "12345", 2026, ttl=1800)
    again = provider._export("league", "12345", 2026, ttl=1800)
    assert again is first
    assert len(calls) == 1

    mfl_api.clear_mfl_league_caches("12345", 2026)
    fresh = provider._export("league", "12345", 2026, ttl=1800)
    assert fresh is not first
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# Refresh-path wiring (endpoint + both app.py paths)
# ---------------------------------------------------------------------------

pytest.importorskip("pandas")
pytest.importorskip("openai")

import app as appmod  # noqa: E402


def _post_refresh(monkeypatch, platform, league_id, season=2026):
    key = appmod._cache_key(platform, season, league_id)
    appmod.DASHBOARD_CACHE[key] = {
        "ctx": {"platform": platform, "league_id": league_id, "season": season},
        "ts": time.time() - 1000,
        "page_html": {"dashboard": (0.0, "<old/>")},
    }
    monkeypatch.setattr(
        appmod, "_warm_league_ctx_async",
        lambda p, l, s, revalidate=False: False,
    )
    client = appmod.app.test_client()
    with client.session_transaction() as sess:
        sess["last_league_id"] = league_id
    try:
        return client.post(
            "/api/refresh-league",
            json={"platform": platform, "season": season, "league_id": league_id},
        )
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


def test_refresh_league_endpoint_clears_mfl_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(
        mfl_api, "clear_mfl_league_caches",
        lambda league_id=None, season=None: calls.append((league_id, season)),
    )
    res = _post_refresh(monkeypatch, "mfl", "12345")
    assert res.status_code == 200
    assert calls == [("12345", 2026)]


def test_ctx_rebuild_and_section_refresh_wire_mfl_and_sleeper_clears():
    """Source contract: the two app.py refresh paths the endpoint test
    cannot reach cheaply (the locked ctx rebuild and the section
    refresh) carry the same clearers as the endpoint path."""
    src = (ROOT / "app.py").read_text()
    rebuild = src[src.index("def _get_league_ctx_from_cache_impl"):]
    rebuild = rebuild[:rebuild.index("\ndef ", 100)]
    assert 'platform == "mfl"' in rebuild
    assert "clear_mfl_league_caches(league_id, season)" in rebuild

    section = src[src.index("def refresh_league_ctx_section"):]
    section = section[:section.index("def _owner_to_rid_map")]
    assert "clear_mfl_league_caches(resolved_league_id, viewed_season)" in section
    # Sleeper: the provider clearer (which covers _fetch_league) runs in
    # the section refresh's core block, with Phase 1 week scoping.
    assert "clear_league_provider_cache_for_league(" in section
    assert "matchup_weeks=_nonfinal_matchup_weeks(ctx)" in section


# ---------------------------------------------------------------------------
# Sleeper section refresh behaviour
# ---------------------------------------------------------------------------

@pytest.fixture()
def _isolate_app_globals():
    saved_cache = dict(appmod.DASHBOARD_CACHE)
    saved_mv = appmod._MODEL_VALUE_CACHE
    saved_mv_ts = appmod._MODEL_VALUE_CACHE_TS
    yield
    appmod.DASHBOARD_CACHE.clear()
    appmod.DASHBOARD_CACHE.update(saved_cache)
    appmod._MODEL_VALUE_CACHE = saved_mv
    appmod._MODEL_VALUE_CACHE_TS = saved_mv_ts


def test_section_refresh_clears_sleeper_provider_cache(monkeypatch, _isolate_app_globals):
    from test_incremental_refresh_phase1 import _section_setup
    import utils.utils as utils_mod

    _section_setup(monkeypatch)
    calls = []
    monkeypatch.setattr(
        utils_mod, "clear_league_provider_cache_for_league",
        lambda league_id, matchup_weeks=None: calls.append(
            (league_id, matchup_weeks)),
    )
    appmod.refresh_league_ctx_section("sleeper", "Lsec", "dashboard", 2026, full=True)
    # Exactly one clear, for the refreshed league, week-scoped (Phase 1:
    # only the non-final weeks the rebuild re-fetches are evicted).
    assert [c[0] for c in calls] == ["Lsec"]
    assert calls[0][1] == list(range(10, 19))


def test_section_refresh_clears_mfl_provider_cache(monkeypatch, _isolate_app_globals):
    from test_incremental_refresh_phase1 import _section_setup

    _section_setup(monkeypatch)
    entry = appmod.DASHBOARD_CACHE.pop(
        appmod._cache_key("sleeper", 2026, "Lsec"))
    appmod.DASHBOARD_CACHE[appmod._cache_key("mfl", 2026, "Lsec")] = entry
    calls = []
    monkeypatch.setattr(
        mfl_api, "clear_mfl_league_caches",
        lambda league_id=None, season=None: calls.append((league_id, season)),
    )
    appmod.refresh_league_ctx_section("mfl", "Lsec", "dashboard", 2026, full=True)
    assert calls == [("Lsec", 2026)]


# ---------------------------------------------------------------------------
# Prospects in-place refresh (source contract)
# ---------------------------------------------------------------------------

def test_prospects_refresh_keeps_painted_board():
    js = (ROOT / "static" / "prospects.js").read_text()
    show = js[js.index("function rkShowLoading()"):]
    show = show[:show.index("function rkLoadFailed()")]
    # Painted rows are detected and kept: the wipe + skeleton only run
    # on the cold-load path (no .pr-player-row in the list).
    assert "listEl.querySelector('.pr-player-row')" in show
    wipe_at = show.index("listEl.innerHTML = ''")
    guard_at = show.index("if (hasRows)")
    assert guard_at < wipe_at
    assert show.index("return;", guard_at) < wipe_at
    # The refresh settle distinguishes "fetch still in flight, old
    # board painted" from "fetch failed with the old board kept".
    assert "var rkFetchInFlight = false;" in js
    assert "rkFetchInFlight = true;" in js
    assert "!rkFetchInFlight" in js[js.index("window.brPageRefresh"):]


# ---------------------------------------------------------------------------
# Waivers in-place refresh (source contract on the rendered script)
# ---------------------------------------------------------------------------

def _waivers_script():
    from dashboard_services.pages.waivers_page import build_waivers_body
    body = build_waivers_body("fleaflicker", 2026, "92916", {})
    scripts = re.findall(r"<script>(.*?)</script>", body, re.S)
    matches = [s for s in scripts if "function wvLoad(" in s]
    assert matches, "waivers inline script not found"
    return matches[0]


def test_waivers_refresh_keeps_painted_sections():
    js = _waivers_script()
    assert "function wvHasPainted(id)" in js
    assert "function wvRefreshFailed(id, message, retry)" in js
    # Skeleton only when the section is not already painted.
    assert "if (!wvHasPainted('wvWaiverList'))" in js
    assert "if (!wvHasPainted('wvStartSit'))" in js
    # Candidate + Start/Sit failure paths keep last-good content.
    assert "wvRefreshFailed('wvWaiverList'" in js
    assert "wvRefreshFailed('wvStartSit'" in js
    cand = js[js.index("function wvLoadCandidates()"):]
    cand = cand[:cand.index("// ── Start/Sit guests")]
    assert "window.brErrorState('wvWaiverList', (d && d.error)" not in cand
    assert "wvRefreshFailed('wvWaiverList', (d && d.error)" in cand


# ---------------------------------------------------------------------------
# team_play_volume local fallback gate
# ---------------------------------------------------------------------------

def test_play_volume_local_fallback_is_opt_in(monkeypatch, tmp_path):
    import json as _json

    monkeypatch.setattr(tpv, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(tpv, "_read_postgres", lambda season: {})
    (tmp_path / "team_play_volume_s2027.json").write_text(
        _json.dumps({"season": 2027, "teams": {"KC": {"plays_faced_pg": 64.0}}}))

    # Default (production): no local fallback, even though the file
    # exists and Postgres came back empty. A stray RENDER var must not
    # matter either way.
    monkeypatch.delenv("ALLOW_LOCAL_PLAY_VOLUME", raising=False)
    monkeypatch.setenv("RENDER", "true")
    tpv.invalidate_team_play_volume(2027)
    assert tpv.load_team_play_volume(2027) == {}

    # Explicit opt-in (dev): the local JSON is served.
    monkeypatch.setenv("ALLOW_LOCAL_PLAY_VOLUME", "1")
    tpv.invalidate_team_play_volume(2027)
    loaded = tpv.load_team_play_volume(2027)
    assert loaded["play_volume_source"] == "local_json"
    assert loaded["teams"]["KC"]["plays_faced_pg"] == 64.0
