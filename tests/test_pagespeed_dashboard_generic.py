"""Dashboard generic-body cache + standings cache fixes (audit #6/#10).

LEG A: the dashboard route serves the league-generic body from the
page_html cache, builds it inline only from a warm (cache-only) ctx,
and never builds a league ctx synchronously on a cold load -- the cold
path delegates to the cached-or-background skeleton. The generic body
is built from a viewer-stripped ctx copy, so one cached body serves
every viewer; viewer data flows only through the per-request
/api/dashboard-section renders.

LEG B: the standings route checks the page cache before its warm-tier
inline build, and /api/standings-week is cache-only on ctx (cold =
pending, no build) with its panels memoized per ctx build.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

ROOT = Path(__file__).resolve().parents[1]
DASH_SRC = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(encoding="utf-8")
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")
BP_SRC = (ROOT / "routes" / "league_pages_bp.py").read_text(encoding="utf-8")


# ── LEG A: dashboard ─────────────────────────────────────────────────────

def test_generic_build_strips_viewer_before_any_ctx_read():
    start = DASH_SRC.index("def build_dashboard_body")
    end = DASH_SRC.index("def build_dashboard_body") + 4000
    src = DASH_SRC[start:end]
    strip = src.index('ctx["viewer"] = {}')
    first_read = src.index('league_id = ctx["league_id"]')
    assert strip < first_read
    # The shared ctx is copied, not mutated.
    assert "ctx = dict(ctx)" in src[:strip]


def test_generic_body_uses_lazy_mounts_for_viewer_sections():
    assert "_DASH_MATCHUP_PENDING_HTML" in DASH_SRC
    assert "_DASH_ACTIONS_PENDING_HTML" in DASH_SRC
    assert "_DASH_AWARDS_PENDING_HTML" in DASH_SRC
    assert "_DASH_GM_MOUNT_HTML" in DASH_SRC
    assert "_DASH_REVIEW_MOUNT_HTML" in DASH_SRC
    assert "_dash_generic_fill_script" in DASH_SRC
    # Generic builds never run the awards computation inline.
    assert "if generic:\n        awards_html = _DASH_AWARDS_PENDING_HTML\n    else:" in DASH_SRC


def _dash_ctx(viewer):
    return {
        "league_id": "123", "current_season": 2026, "platform": "sleeper",
        "users": [], "rosters": [], "viewer": viewer,
        "_cache_synced_at": "2026-12-22T00:00:00",
    }


def test_dashboard_cold_ctx_makes_no_synchronous_build(monkeypatch):
    import app as appmod

    calls = {"getter": [], "build": 0, "serve": None}

    def fake_getter(platform, league_id, season, **kw):
        calls["getter"].append(kw)
        if kw.get("allow_build") is False:
            return {}
        raise AssertionError("default (building) getter used on request thread")

    def fake_serve(platform, season, league_id, cache_key, title, active,
                   build_fn, label, og_tags=None):
        calls["serve"] = (cache_key, build_fn)
        return "SKELETON"

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", fake_getter)
    monkeypatch.setattr(appmod, "get_page_html_from_cache", lambda *a: None)
    monkeypatch.setattr(appmod, "_serve_cached_or_background", fake_serve)
    monkeypatch.setattr(
        appmod, "build_dashboard_body",
        lambda *a, **kw: calls.__setitem__("build", calls["build"] + 1))
    monkeypatch.setattr(
        appmod, "build_offseason_dashboard_body",
        lambda *a, **kw: calls.__setitem__("build", calls["build"] + 1))

    with appmod.app.test_request_context("/sleeper/2026/123/dashboard"):
        out = appmod.page_dashboard("sleeper", 2026, "123")
    assert out == "SKELETON"
    assert calls["build"] == 0
    assert calls["serve"] is not None and calls["serve"][0] == "dashboard"
    assert all(kw.get("allow_build") is False for kw in calls["getter"])


def test_dashboard_warm_generic_body_is_cache_hit_for_both_viewers(monkeypatch):
    import app as appmod

    generic_body = "<body>GENERIC DASHBOARD</body>"
    builds = []

    monkeypatch.setattr(appmod, "get_page_html_from_cache",
                        lambda *a: generic_body)
    monkeypatch.setattr(
        appmod, "build_dashboard_body",
        lambda *a, **kw: builds.append(1) or "REBUILT")
    monkeypatch.setattr(
        appmod, "render_page",
        lambda title, league_id, active, body, platform, season, **kw: body)
    monkeypatch.setattr(appmod, "get_viewer_session_for_league",
                        lambda *a, **kw: None)

    outs = []
    for viewer in ({"viewer_roster_id": 2, "viewer_team_name": "Alpha"},
                   {"viewer_roster_id": 9, "viewer_team_name": "Beta"}):
        monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                            lambda *a, _v=viewer, **kw: _dash_ctx(_v))
        with appmod.app.test_request_context("/sleeper/2026/123/dashboard"):
            outs.append(appmod.page_dashboard("sleeper", 2026, "123"))
    # One cached body, byte-identical for both viewers, no rebuild, and
    # neither viewer's identity anywhere in what was served.
    assert outs == [generic_body, generic_body]
    assert builds == []
    assert "Alpha" not in outs[0] and "Beta" not in outs[1]


def test_dashboard_body_hit_ctx_miss_falls_to_cold_flow(monkeypatch):
    """Regression: the page_html body cache is shared across workers
    but the ctx cache is per-worker. A body hit with a ctx miss in
    THIS worker must NOT serve the generic body -- the viewer is
    unresolved here, so render_page would stamp whatever roster id
    the session last held (another league's team, or none). The load
    falls through to the cold flow, which resolves the viewer once
    the ctx lands."""
    import app as appmod

    calls = {"render": [], "viewer_resolve": 0, "serve": None}

    monkeypatch.setattr(appmod, "get_page_html_from_cache",
                        lambda *a: "<body>GENERIC DASHBOARD</body>")
    # Every cache-only probe misses in this worker.
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **kw: {})

    def fake_render(title, league_id, active, body, platform, season, **kw):
        calls["render"].append(body)
        return body

    def fake_serve(platform, season, league_id, cache_key, title, active,
                   build_fn, label, og_tags=None):
        calls["serve"] = cache_key
        return "SKELETON"

    monkeypatch.setattr(appmod, "render_page", fake_render)
    monkeypatch.setattr(appmod, "_serve_cached_or_background", fake_serve)
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league",
        lambda *a, **kw: calls.__setitem__(
            "viewer_resolve", calls["viewer_resolve"] + 1))

    with appmod.app.test_request_context("/sleeper/2026/123/dashboard"):
        out = appmod.page_dashboard("sleeper", 2026, "123")
    # Cold flow, not the cached body; the generic body was never
    # rendered and no viewer resolution was attempted from a miss.
    assert out == "SKELETON"
    assert calls["serve"] == "dashboard"
    assert calls["render"] == []
    assert calls["viewer_resolve"] == 0


def test_dashboard_body_hit_ctx_hit_serves_cached_body(monkeypatch):
    """Warm counterpart: body hit + probe hit serves the cached body
    directly (no rebuild, no skeleton) after resolving this league's
    viewer from the probed ctx."""
    import app as appmod

    generic_body = "<body>GENERIC DASHBOARD</body>"
    resolved = []

    monkeypatch.setattr(appmod, "get_page_html_from_cache",
                        lambda *a: generic_body)
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **kw: _dash_ctx({}))
    monkeypatch.setattr(
        appmod, "render_page",
        lambda title, league_id, active, body, platform, season, **kw: body)
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league",
        lambda users, rosters, *a, **kw: resolved.append(1))
    monkeypatch.setattr(
        appmod, "_serve_cached_or_background",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("cold flow used on a warm probe hit")))

    with appmod.app.test_request_context("/sleeper/2026/123/dashboard"):
        out = appmod.page_dashboard("sleeper", 2026, "123")
    assert out == generic_body
    assert resolved == [1]


def test_dashboard_section_renders_are_per_viewer(monkeypatch):
    """The viewer-specific data the generic body omits flows only
    through the per-request section API, keyed to the ctx's viewer
    stamp: two viewers get different action queues from the same
    league, and a viewer-less request gets the link-your-team prompt."""
    from dashboard_services.pages.dashboard_page import (
        dashboard_action_queue_html,
        dashboard_gm_card_html,
    )
    import app as appmod

    base = _dash_ctx({})
    base.update({
        "rosters": [], "users": [], "current_week": 16,
        "df_weekly": None, "team_stats": None,
    })
    monkeypatch.setattr(appmod, "_render_next_steps_queue",
                        lambda *a, **kw: "")
    monkeypatch.setattr(appmod, "_losing_streak_trade_html",
                        lambda *a, **kw: "")
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda: [])

    anon = dashboard_action_queue_html(dict(base, viewer={}))
    assert "Link my team" in anon
    linked = dashboard_action_queue_html(
        dict(base, viewer={"viewer_roster_id": 2}))
    assert "Link my team" not in linked
    assert "all set" in linked.lower()
    # The Front Office prompt exists only for a linked viewer.
    assert dashboard_gm_card_html(dict(base, viewer={})) == ""
    assert "Generate Report" in dashboard_gm_card_html(
        dict(base, viewer={"viewer_roster_id": 2}))


# ── LEG B: standings ─────────────────────────────────────────────────────

def test_standings_route_checks_page_cache_before_rendering():
    start = BP_SRC.index("def page_standings")
    end = BP_SRC.index("def api_standings_week")
    src = BP_SRC[start:end]
    cache_check = src.index("get_page_html_from_cache")
    warm_build = src.index('store_page_html(platform, season, league_id, "standings", body)')
    assert cache_check < warm_build


def test_standings_warm_load_serves_page_cache_without_build(monkeypatch):
    from routes import league_pages_bp as mod

    built = []
    monkeypatch.setattr(mod, "get_page_html_from_cache",
                        lambda *a: "CACHED_BODY")
    monkeypatch.setattr(mod, "get_league_ctx_from_cache", lambda *a, **kw: {})
    monkeypatch.setattr(mod, "build_standings_body",
                        lambda ctx: built.append(1) or "REBUILT")
    monkeypatch.setattr(mod, "_build_offseason_standings_body",
                        lambda ctx: built.append(1) or "REBUILT")
    monkeypatch.setattr(
        mod, "render_page",
        lambda title, league_id, active, body, platform, season, **kw: body)
    out = mod.page_standings("sleeper", 2026, "123")
    assert out == "CACHED_BODY"
    assert built == []


def test_standings_week_repeat_click_is_cache_hit(monkeypatch):
    import app as appmod
    from dashboard_services.ai import context_builders

    appmod._STANDINGS_WEEK_CACHE.clear()
    builds = {"standings": 0, "panels": 0}

    def fake_capped(ctx, week, **kw):
        builds["standings"] += 1
        return {"capped_week": week}

    monkeypatch.setattr(appmod, "build_standings_as_of_week", fake_capped)
    monkeypatch.setattr(appmod, "_standings_available_weeks",
                        lambda ctx: [1, 2, 3])
    monkeypatch.setattr(context_builders, "build_power_rankings_context",
                        lambda capped: {"teams": []})
    monkeypatch.setattr(
        appmod, "_standings_panels",
        lambda capped, power_rankings=None, prev_power_ranks=None:
            builds.__setitem__("panels", builds["panels"] + 1) or
            {"standings": "S", "power": "P", "shares": "SH"})

    ctx = _dash_ctx({})
    first = appmod._standings_week_panels_cached(ctx, "sleeper", 2026, "123", 2)
    counts_after_first = dict(builds)
    second = appmod._standings_week_panels_cached(ctx, "sleeper", 2026, "123", 2)
    assert second is first
    assert builds == counts_after_first
    appmod._STANDINGS_WEEK_CACHE.clear()


def test_standings_week_cold_ctx_is_pending_and_builds_nothing(monkeypatch):
    import app as appmod
    from routes import league_pages_bp as mod

    monkeypatch.setattr(mod, "get_league_ctx_from_cache", lambda *a, **kw: {})
    monkeypatch.setattr(
        mod, "_standings_week_panels_cached",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("panels computed on a cold ctx")))

    with appmod.app.test_request_context(
            "/api/standings-week?platform=sleeper&league_id=123"
            "&season=2026&week=3"):
        resp = mod.api_standings_week()
    payload = resp.get_json()
    assert resp.status_code == 200
    assert payload["ok"] is False
    assert payload["pending"] is True
