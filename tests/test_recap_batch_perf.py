"""Recap batch (Dec 22 slow-surface audit, findings #1 + #2).

One PR, five legs, each pinned here:

1. The three recap section APIs share ONE viewer body build per
   (league, week, viewer) via a ~5-min page-store entry, instead of
   each running the full build_recap_body and extracting its section.
2. Weekly / Season Wrapped overlays are result-cached in the page
   store (24h+ for completed weeks/seasons, short TTL for the current
   week, keys carrying scope/team + the PRO CTA flag + viewer digest);
   My Season Wrapped gets a 1h per-account Redis aggregate cache.
3. Season Wrapped's two full-season boxscore sweeps are merged into
   one shared get_matchups pass; weekly player leaders are cached
   once their week is fully finalized.
4. build_standings_as_of_week is memoized on the ctx.
5. The recap OG image is cache-only (allow_build=False): a crawler
   never triggers a synchronous league build, and the response keeps
   its public 3600s cache header.
"""
from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")


# ── Shared fakes ─────────────────────────────────────────────────────────

class _FakePageStore:
    """In-memory stand-in for app.get/store_page_html honoring ttl."""

    def __init__(self):
        import time as _time
        self._time = _time
        self.data = {}

    def get(self, platform, season, league_id, page, ttl=1800.0):
        rec = self.data.get((platform, season, league_id, page))
        if rec is None:
            return None
        ts, html = rec
        if self._time.time() - ts <= ttl:
            return html
        return None

    def store(self, platform, season, league_id, page, html):
        import time as _time
        self.data[(platform, season, league_id, page)] = (_time.time(), html)


_BODY = (
    "<!--recap-ai-start-->AI<!--recap-ai-end-->"
    "<!--recap-upnext-start-->UP<!--recap-upnext-end-->"
    "<!--recap-activity-start-->ACT<!--recap-activity-end-->"
    "<!--recap-myteam-start-->MY<!--recap-myteam-end-->"
    "<!--recap-toggle-start-->TOG<!--recap-toggle-end-->"
)

_QS = "platform=sleeper&season=2026&league_id=L1&week=3"


def _recap_app(monkeypatch, ctx):
    import routes.league_pages_bp as bp

    store = _FakePageStore()
    builds = {"n": 0}

    def fake_build(c, selected_week=None, viewer_snapshot=None,
                   generic=False, defer_activity=False):
        builds["n"] += 1
        return _BODY

    monkeypatch.setattr(bp, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    monkeypatch.setattr(bp, "ensure_weekly_bits", lambda c: None)
    monkeypatch.setattr(bp, "build_recap_body", fake_build)
    monkeypatch.setattr(bp, "get_page_html_from_cache", store.get)
    monkeypatch.setattr(bp, "store_page_html", store.store)
    monkeypatch.setattr(bp, "_fill_activity_section_async",
                        lambda *a, **k: None)
    bp._RECAP_VIEWER_LOCKS.clear()

    from flask import Flask
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(bp.league_pages_bp)
    return app.test_client(), builds


# ── Leg 1: one viewer build for all three section APIs ──────────────────

def test_recap_sections_trigger_one_build(monkeypatch):
    ctx = {"activity_df": pd.DataFrame()}  # sweep landed -> full variant
    client, builds = _recap_app(monkeypatch, ctx)
    with client.session_transaction() as s:
        s["viewer_roster_id"] = "1"
        s["viewer_username"] = "alice"
        s["viewer_user_id"] = "u1"

    r = client.get(f"/api/recap-ai-column?{_QS}")
    assert r.get_json() == {"ready": True, "story_html": "AI",
                            "upnext_html": "UP"}
    r = client.get(f"/api/recap-my-team?{_QS}")
    assert r.get_json() == {"ready": True, "has_team": True,
                            "html": "MY", "toggle_html": "TOG"}
    r = client.get(f"/api/recap-activity?{_QS}")
    assert r.get_json() == {"ready": True, "html": "ACT"}
    # All three extracted from a SINGLE build_recap_body call.
    assert builds["n"] == 1


def test_recap_sections_pending_activity_builds_defer_once(monkeypatch):
    ctx = {"activity_df": None}  # sweep still pending -> defer variant
    client, builds = _recap_app(monkeypatch, ctx)
    with client.session_transaction() as s:
        s["viewer_roster_id"] = "1"
        s["viewer_user_id"] = "u1"

    r = client.get(f"/api/recap-ai-column?{_QS}")
    assert r.get_json()["ready"] is True
    r = client.get(f"/api/recap-my-team?{_QS}")
    assert r.get_json()["ready"] is True
    assert builds["n"] == 1  # one deferred build served both
    # Activity stays pending (background fill kicked by the app fixture's
    # stub) and never builds a body of its own.
    r = client.get(f"/api/recap-activity?{_QS}")
    assert r.get_json() == {"ready": False, "pending": True}
    assert builds["n"] == 1


def test_recap_viewer_bodies_are_viewer_keyed(monkeypatch):
    ctx = {"activity_df": pd.DataFrame()}
    client, builds = _recap_app(monkeypatch, ctx)
    with client.session_transaction() as s:
        s["viewer_user_id"] = "u1"
    client.get(f"/api/recap-ai-column?{_QS}")
    with client.session_transaction() as s:
        s["viewer_user_id"] = "u2"
    client.get(f"/api/recap-ai-column?{_QS}")
    # A different viewer never reads the first viewer's cached body.
    assert builds["n"] == 2


# ── Leg 4: standings caps memoized on the ctx ───────────────────────────

def test_standings_asof_memoized_on_ctx(monkeypatch):
    import importlib

    import app as appmod

    svc = importlib.import_module("dashboard_services.service")
    calls = {"n": 0}
    sentinel = object()

    def fake_finalize(*a, **k):
        calls["n"] += 1
        return sentinel

    monkeypatch.setattr(svc, "finalize_team_stats", fake_finalize)
    rows = []
    for wk in (1, 2, 3):
        for rid in (1, 2):
            rows.append({"week": wk, "roster_id": rid, "owner": f"T{rid}",
                         "points": 100.0, "points_against": 90.0,
                         "matchup_id": 1, "finalized": True, "avatar": ""})
    ctx = {"df_weekly": pd.DataFrame(rows), "team_stats": "ORIG",
           "matchups_by_week": {}, "users": [], "league_settings": {}}

    a = appmod.build_standings_as_of_week(ctx, 2)
    b = appmod.build_standings_as_of_week(ctx, 2)
    assert a is b
    assert calls["n"] == 1  # second call served from the memo

    # A different week is a different cap, computed once more.
    appmod.build_standings_as_of_week(ctx, 3)
    assert calls["n"] == 2

    # Replacing the source frame (section refresh / proj pass) resets
    # the memo instead of serving the stale cap.
    ctx["df_weekly"] = pd.DataFrame(rows)
    appmod.build_standings_as_of_week(ctx, 2)
    assert calls["n"] == 3


# ── Leg 5: OG image never builds ────────────────────────────────────────

def test_recap_og_image_cache_only(monkeypatch):
    pytest.importorskip("PIL")
    import app as appmod

    calls = []

    def fake_getter(platform, league_id, season, **kwargs):
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", fake_getter)
    with appmod.app.test_request_context("/sleeper/2026/L1/recap/og.png"):
        body, status, headers = appmod.recap_og_image("sleeper", 2026, "L1")
    assert status == 200
    assert body[:8] == b"\x89PNG\r\n\x1a\n"  # generic fallback card
    assert headers["Cache-Control"] == "public, max-age=3600"
    assert calls == [{"allow_build": False}]  # zero builds on a cold ctx


# ── Leg 2: Wrapped overlay result caches ────────────────────────────────

def _history_app():
    import routes.history_bp as hb

    from flask import Flask
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(hb.history_bp)
    return app.test_client()


def test_weekly_wrapped_repeat_open_hits_cache(monkeypatch):
    import app as appmod
    import dashboard_services.pages.history_page as hp
    import routes.history_bp as hb

    store = _FakePageStore()
    renders = {"n": 0}

    def fake_render(ctx, week, show_pro_cta=False, scope="league", team="",
                    viewer=None):
        renders["n"] += 1
        return "<div class='wrapped-slide'>DECK</div>"

    df = pd.DataFrame([
        {"week": 3, "roster_id": 1, "points": 100.0, "finalized": True},
        {"week": 3, "roster_id": 2, "points": 90.0, "finalized": True},
    ])
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: {"df_weekly": df})
    monkeypatch.setattr(appmod, "get_page_html_from_cache", store.get)
    monkeypatch.setattr(appmod, "store_page_html", store.store)
    monkeypatch.setattr(hb, "_weekly_wrapped_request_has_premium",
                        lambda *a, **k: True)
    monkeypatch.setattr(hp, "render_weekly_wrapped_overlay", fake_render)

    client = _history_app()
    url = "/api/weekly/sleeper/2026/L1/3/wrapped"
    assert client.get(url).get_json()["html"].startswith("<div")
    assert client.get(url).get_json()["html"].startswith("<div")
    assert renders["n"] == 1  # second open served from the page store
    # A different scope is a different deck, keyed apart.
    client.get(url + "?scope=personal&team=Team+1")
    assert renders["n"] == 2


def test_season_wrapped_repeat_open_hits_cache(monkeypatch):
    import app as appmod
    import dashboard_services.pages.history_page as hp
    import routes.history_bp as hb

    store = _FakePageStore()
    renders = {"n": 0}

    def fake_render(ctx, season, show_pro_cta=False, viewer=None,
                    scope="league", team="", live=False,
                    confirmed_finish=None):
        renders["n"] += 1
        return "<div class='wrapped-slide'>SEASON</div>"

    monkeypatch.setattr(appmod, "get_available_history_seasons",
                        lambda *a, **k: [2025])
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_id": "L0", "season": 2025})
    monkeypatch.setattr(appmod, "build_league_history_map",
                        lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_page_html_from_cache", store.get)
    monkeypatch.setattr(appmod, "store_page_html", store.store)
    monkeypatch.setattr(hb, "resolve_league_id_for_season",
                        lambda **k: "L0")
    monkeypatch.setattr(hb, "_wrapped_request_has_premium",
                        lambda *a, **k: True)
    monkeypatch.setattr(hp, "_build_summary", lambda ctx: {})
    monkeypatch.setattr(hp, "render_history_wrapped_overlay", fake_render)

    client = _history_app()
    url = "/api/history/sleeper/2026/L1/wrapped?history_season=2025"
    assert "SEASON" in client.get(url).get_json()["html"]
    assert "SEASON" in client.get(url).get_json()["html"]
    assert renders["n"] == 1


# ── Live season Wrapped cache tiers (perf, 2026-12-31) ─────────────
# The live Personal deck's result cache used to be nearly useless:
# a 300s TTL for everything, a priors-pending deck was never stored
# at all, and even a hit paid the full league-ctx build first. Now:
# the cache is consulted before the ctx loads, a completed season's
# full deck parks in the long tier under an :f=1 key, and everything
# else live (season running / priors pending) uses the :f=0 short
# tier -- a pending deck can never be promoted into the long tier.

def _live_wrapped_client(monkeypatch, league_status, priors_pending=False):
    import app as appmod
    import dashboard_services.pages.history_page as hp
    import routes.history_bp as hb

    store = _FakePageStore()
    calls = {"renders": 0, "ctx_loads": 0}

    def fake_render(ctx, season, show_pro_cta=False, viewer=None,
                    scope="league", team="", live=False,
                    confirmed_finish=None):
        calls["renders"] += 1
        return "<div class='wrapped-slide'>LIVE</div>"

    ctx = {"league_id": "L1", "season": 2026,
           "league": {"status": league_status}, "summary": {}}

    def fake_ctx(platform, league_id, season, **kw):
        if league_id != "L1":
            return None  # prior-season ctxs stay cold
        calls["ctx_loads"] += 1
        return ctx

    monkeypatch.setattr(appmod, "get_league_ctx_from_cache", fake_ctx)
    monkeypatch.setattr(appmod, "get_page_html_from_cache", store.get)
    monkeypatch.setattr(appmod, "store_page_html", store.store)
    monkeypatch.setattr(
        appmod, "build_league_history_map",
        lambda *a, **k: ({2025: "L0"} if priors_pending else {}))
    monkeypatch.setattr(hb, "resolve_league_id_for_season",
                        lambda **k: "L1")
    monkeypatch.setattr(hb, "_wrapped_request_has_premium",
                        lambda *a, **k: True)
    monkeypatch.setattr(hb, "_live_personal_wrapped_gate",
                        lambda *a, **k: (True, 3))
    monkeypatch.setattr(hp, "render_history_wrapped_overlay", fake_render)
    url = ("/api/history/sleeper/2026/L1/wrapped"
           "?scope=personal&team=Team+1&history_season=2026")
    return _history_app(), store, calls, url


def _stored_pages(store):
    return [page for (_p, _s, _l, page) in store.data]


def test_season_wrapped_live_completed_season_uses_final_tier(monkeypatch):
    client, store, calls, url = _live_wrapped_client(
        monkeypatch, "post_season")
    assert "LIVE" in client.get(url).get_json()["html"]
    assert "LIVE" in client.get(url).get_json()["html"]
    # Second open served from the store -- no rebuild, and the cache
    # hit did not even pay the league-ctx load.
    assert calls == {"renders": 1, "ctx_loads": 1}
    assert any(p.endswith(":f=1") for p in _stored_pages(store))


def test_season_wrapped_live_running_season_uses_short_tier(monkeypatch):
    client, store, calls, url = _live_wrapped_client(
        monkeypatch, "in_season")
    assert "LIVE" in client.get(url).get_json()["html"]
    assert "LIVE" in client.get(url).get_json()["html"]
    assert calls == {"renders": 1, "ctx_loads": 1}
    pages = _stored_pages(store)
    assert pages and all(p.endswith(":f=0") for p in pages)


def test_season_wrapped_live_pending_priors_stay_short_tier(monkeypatch):
    # Season complete BUT the deck was built without its priors: it
    # may only ever sit in the short tier, never the long one.
    client, store, calls, url = _live_wrapped_client(
        monkeypatch, "post_season", priors_pending=True)
    assert "LIVE" in client.get(url).get_json()["html"]
    assert "LIVE" in client.get(url).get_json()["html"]
    assert calls["renders"] == 1  # repeat open no longer rebuilds
    pages = _stored_pages(store)
    assert pages and all(p.endswith(":f=0") for p in pages)


def test_personal_hardware_plaques_match_league_deck_filter(monkeypatch):
    """Your Hardware used to build the whole league deck and filter
    its plaques back out; it now computes them from the shared plaque
    helpers. Pin the equivalence: for every team in the fixture
    league, the personal trophies slide must carry exactly the
    plaques the league-deck filter would have collected."""
    import dashboard_services.pages.history_page as H
    from test_season_wrapped_expansion import BOX, DRAFT_PICKS, _ctx, _summary

    def _fake_matchups(platform, league_id, week, season=None):
        return [{"roster_id": rid, "starters": list(pp.keys()),
                 "players_points": dict(pp)}
                for rid, pp in (BOX.get(int(week)) or {}).items()]

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_matchups", _fake_matchups)
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_draft_picks",
        lambda platform, league_id, season, draft_id=None: list(DRAFT_PICKS))
    monkeypatch.setattr(
        "dashboard_services.season_efficiency.compute_league_season_efficiency",
        lambda ctx: {"by_rid": {
            1: {"actual": 500.0, "optimal": 520.0, "eff": 96.2},
            2: {"actual": 400.0, "optimal": 460.0, "eff": 87.0},
        }})
    monkeypatch.setattr(H, "_wrapped_luck",
                        lambda ctx: (("Alpha", 2.4), ("Gamma", -1.8)))
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()

    ctx = _ctx()
    summary = _summary()
    league_raw = H._build_wrapped_slides(ctx, summary, "Expansion League",
                                         2025, viewer=None)
    rmap = ctx.get("roster_map") or {}
    for rid, team in rmap.items():
        team = str(team)
        expected = []
        for s in league_raw:
            if s.get("kind") == "hardware":
                expected += [p for p in (s.get("plaques") or [])
                             if str(p.get("team") or "") == team]
            elif s.get("kind") == "playerawards":
                expected += [p for p in (s.get("plaques") or [])
                             if team in str(p.get("mgr") or "")]
            elif s.get("kind") == "moves":
                for p in (s.get("plaques") or []):
                    if str(p.get("team") or "") == team or \
                            str(p.get("mgr") or "") == f"dropped by {team}":
                        expected.append(p)
        slides = H._build_season_personal_slides(
            ctx, summary, "Expansion League", 2025, team, rid)
        trophies = next(s for s in slides if s["kind"] == "trophies")
        beats_html = " ".join(b["html"] for b in trophies.get("beats") or [])
        if expected:
            assert H._ws_plaques_html(expected[:6]) in beats_html
        else:
            assert "The shelf is empty" in beats_html
    H._WRAPPED_PLAYER_CACHE.clear()
    H._WRAPPED_ROSTER_WEEK_CACHE.clear()


def test_my_season_wrapped_store_roundtrip(monkeypatch):
    from dashboard_services import my_season_wrapped_store as store

    class FakeRedis:
        def __init__(self):
            self.data = {}

        def setex(self, key, ttl, blob):
            self.data[key] = blob

        def get(self, key):
            return self.data.get(key)

    fake = FakeRedis()
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.delenv("MY_SEASON_WRAPPED_STORE_DISABLED", raising=False)
    monkeypatch.setattr(store, "_redis_client", lambda: fake)

    assert store.load("acct1", 2026) is None
    assert store.save("acct1", 2026, "<div>deck</div>") is True
    assert store.load("acct1", 2026) == "<div>deck</div>"
    # Per-account: another account never reads this deck.
    assert store.load("acct2", 2026) is None
    # Kill switch: reads degrade to a rebuild.
    monkeypatch.setenv("MY_SEASON_WRAPPED_STORE_DISABLED", "1")
    assert store.load("acct1", 2026) is None


# ── Premium gate: the shared body key carries the account identity ────
# The AI column gate keys off the Google account_id, so the snapshot
# captures it and the body key digests it. Before this fix the key held
# only the viewer triple: all guests and all no-team-in-league accounts
# share that empty triple, so whoever built first decided the premium
# column for every colliding viewer for the body's 5-minute TTL.

def _recap_app_premium(monkeypatch, ctx):
    """_recap_app variant whose fake build mirrors build_recap_body's
    premium contract: the AI section is the full column exactly when
    the snapshot's account is PRO (account 111), else the teaser."""
    import routes.league_pages_bp as bp

    store = _FakePageStore()
    builds = {"n": 0}

    def fake_build(c, selected_week=None, viewer_snapshot=None,
                   generic=False, defer_activity=False):
        builds["n"] += 1
        pro = (viewer_snapshot or {}).get("account_id") in (111, "111")
        ai = "AI-FULL" if pro else "AI-TEASER"
        return (
            f"<!--recap-ai-start-->{ai}<!--recap-ai-end-->"
            "<!--recap-upnext-start-->UP<!--recap-upnext-end-->"
            "<!--recap-activity-start-->ACT<!--recap-activity-end-->"
            "<!--recap-myteam-start-->MY<!--recap-myteam-end-->"
            "<!--recap-toggle-start-->TOG<!--recap-toggle-end-->"
        )

    monkeypatch.setattr(bp, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    monkeypatch.setattr(bp, "ensure_weekly_bits", lambda c: None)
    monkeypatch.setattr(bp, "build_recap_body", fake_build)
    monkeypatch.setattr(bp, "get_page_html_from_cache", store.get)
    monkeypatch.setattr(bp, "store_page_html", store.store)
    monkeypatch.setattr(bp, "_fill_activity_section_async",
                        lambda *a, **k: None)
    bp._RECAP_VIEWER_LOCKS.clear()

    from flask import Flask
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(bp.league_pages_bp)
    return app.test_client(), builds


def test_recap_premium_pro_first_guest_still_gets_teaser(monkeypatch):
    ctx = {"activity_df": pd.DataFrame()}
    client, builds = _recap_app_premium(monkeypatch, ctx)
    # PRO Google account with no Sleeper viewer identity in this
    # league: the empty viewer triple that collides with every guest.
    with client.session_transaction() as s:
        s["account_id"] = 111
    r = client.get(f"/api/recap-ai-column?{_QS}")
    assert r.get_json()["story_html"] == "AI-FULL"
    # The guest who arrives second never inherits the PRO body.
    with client.session_transaction() as s:
        s.clear()
    r = client.get(f"/api/recap-ai-column?{_QS}")
    assert r.get_json()["story_html"] == "AI-TEASER"
    assert builds["n"] == 2


def test_recap_premium_guest_first_pro_still_gets_full_column(monkeypatch):
    ctx = {"activity_df": pd.DataFrame()}
    client, builds = _recap_app_premium(monkeypatch, ctx)
    r = client.get(f"/api/recap-ai-column?{_QS}")
    assert r.get_json()["story_html"] == "AI-TEASER"
    # The PRO viewer who arrives second gets the column he paid for,
    # not the guest's teaser body.
    with client.session_transaction() as s:
        s["account_id"] = 111
    r = client.get(f"/api/recap-ai-column?{_QS}")
    assert r.get_json()["story_html"] == "AI-FULL"
    assert builds["n"] == 2


def test_recap_premium_same_account_still_shares_one_build(monkeypatch):
    ctx = {"activity_df": pd.DataFrame()}
    client, builds = _recap_app_premium(monkeypatch, ctx)
    with client.session_transaction() as s:
        s["account_id"] = 111
    client.get(f"/api/recap-ai-column?{_QS}")
    client.get(f"/api/recap-my-team?{_QS}")
    # Identical identity (same account, same viewer triple): the
    # batching win is preserved -- one build serves every section API.
    assert builds["n"] == 1


def test_recap_viewer_body_key_includes_account_id():
    import routes.league_pages_bp as bp

    base = {"viewer_user_id": "", "viewer_username": "",
            "viewer_roster_id": ""}
    pro = dict(base, account_id=111)
    guest = dict(base, account_id=None)
    assert (bp._recap_viewer_body_key(3, pro, "full")
            != bp._recap_viewer_body_key(3, guest, "full"))
    assert (bp._recap_viewer_body_key(3, pro, "full")
            == bp._recap_viewer_body_key(3, dict(pro), "full"))


# ── Leg 3: one boxscore sweep + cached weekly leaders ───────────────────

def _wrapped_ctx(weeks=(1, 2, 3)):
    rows = []
    for wk in weeks:
        for rid in (1, 2):
            rows.append({"week": wk, "roster_id": rid, "owner": f"T{rid}",
                         "points": 100.0, "points_against": 90.0,
                         "matchup_id": 1, "finalized": True, "avatar": ""})
    return {
        "platform": "sleeper", "league_id": "SWEEP-L", "season": 2025,
        "league": {"settings": {"playoff_week_start": 14}},
        "df_weekly": pd.DataFrame(rows),
        "players_map": {"p1": {"name": "Player One", "pos": "RB",
                               "team": "KC"}},
    }


def test_season_wrapped_single_boxscore_sweep(monkeypatch):
    import dashboard_services.pages.history_page as hp
    import dashboard_services.platform_api as papi

    hp._WRAPPED_BOXSCORE_CACHE.clear()
    hp._WRAPPED_PLAYER_CACHE.clear()
    hp._WRAPPED_ROSTER_WEEK_CACHE.clear()
    fetches = {"n": 0}

    def fake_get_matchups(platform, league_id, week, season):
        fetches["n"] += 1
        return [{"roster_id": 1, "starters": ["p1"],
                 "players_points": {"p1": 10.0 + week}},
                {"roster_id": 2, "starters": [],
                 "players_points": {"p1": 5.0}}]

    monkeypatch.setattr(papi, "get_matchups", fake_get_matchups)
    ctx = _wrapped_ctx()
    leaders = hp._wrapped_player_leaders(ctx)
    rwp = hp._wrapped_roster_week_points(ctx)
    # Two consumers, ONE pass: 3 weeks fetched once each, not twice.
    assert fetches["n"] == 3
    assert leaders["mvp"]["pid"] == "p1"
    assert rwp[("1", 2)] == {"p1": 12.0}


def test_weekly_leaders_cached_once_week_final(monkeypatch):
    import dashboard_services.pages.history_page as hp
    import dashboard_services.platform_api as papi

    hp._WRAPPED_WEEKLY_LEADERS_CACHE.clear()
    fetches = {"n": 0}

    def fake_get_matchups(platform, league_id, week, season):
        fetches["n"] += 1
        return [{"roster_id": 1, "matchup_id": 1, "starters": ["p1"],
                 "players_points": {"p1": 20.0}}]

    monkeypatch.setattr(papi, "get_matchups", fake_get_matchups)
    ctx = _wrapped_ctx()
    a = hp._wrapped_weekly_player_leaders(ctx, 3)
    b = hp._wrapped_weekly_player_leaders(ctx, 3)
    assert a == b and a
    assert fetches["n"] == 1  # finalized week: second call is a cache hit

    # A week still in progress is never cached.
    ctx2 = _wrapped_ctx()
    ctx2["league_id"] = "SWEEP-L2"
    ctx2["df_weekly"] = ctx2["df_weekly"].copy()
    ctx2["df_weekly"].loc[ctx2["df_weekly"]["week"] == 3, "finalized"] = False
    hp._wrapped_weekly_player_leaders(ctx2, 3)
    hp._wrapped_weekly_player_leaders(ctx2, 3)
    assert fetches["n"] == 3
