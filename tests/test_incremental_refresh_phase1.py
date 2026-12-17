"""Phase 1 incremental league refresh.

Pins:
- build_tables reuses the previous build's raw matchup rows for weeks
  that were finalized at that build (ZERO get_matchups calls for them),
  re-fetches the current / not-yet-final weeks, and stamps the new
  finalized-through watermark + previews on build_out for the next build.
- A dashboard (full) section refresh makes ZERO activity/injury calls:
  activity_df/injury_df go back to the pending marker and the async
  fill is kicked, while an Activity-page refresh still builds them
  inline. Statuses are built once, and the weekly previews build_tables
  just built are reused instead of rebuilt.
- ensure_weekly_bits reuses ctx previews that cover the range instead
  of calling build_matchups_by_week a second time.
- The provider-cache clear evicts matchup payloads only for the weeks
  a rebuild will re-fetch; finalized weeks' payloads survive.
"""
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import pandas as pd  # noqa: E402

import dashboard_services.api as api_mod  # noqa: E402
import dashboard_services.matchups as matchups_mod  # noqa: E402
import dashboard_services.service as service  # noqa: E402

N_TEAMS = 12


@pytest.fixture(autouse=True)
def _isolate_app_globals():
    """Keep this module's stubs out of the app's shared caches.

    The section-refresh tests stub get_model_value_table_cached to []
    and clear DASHBOARD_CACHE, and refresh_league_ctx_section(full=True)
    writes ctx["model_value_table"] into the global _MODEL_VALUE_CACHE
    (trade block). Without isolation that leaves an EMPTY value table
    cached for its 15-min TTL, and later test files then see no values
    at all (dynasty rankings 503, empty slug index, cold portfolio
    scans). Snapshot and restore every shared global these tests can
    touch, around every test in this module.
    """
    import app as appmod

    saved_cache = dict(appmod.DASHBOARD_CACHE)
    saved_mv = appmod._MODEL_VALUE_CACHE
    saved_mv_ts = appmod._MODEL_VALUE_CACHE_TS
    saved_slug = appmod._PLAYER_SLUG_CACHE
    saved_slug_ts = appmod._PLAYER_SLUG_TS
    yield
    appmod.DASHBOARD_CACHE.clear()
    appmod.DASHBOARD_CACHE.update(saved_cache)
    appmod._MODEL_VALUE_CACHE = saved_mv
    appmod._MODEL_VALUE_CACHE_TS = saved_mv_ts
    appmod._PLAYER_SLUG_CACHE = saved_slug
    appmod._PLAYER_SLUG_TS = saved_slug_ts


def _users_rosters(n=N_TEAMS):
    users = [{
        "user_id": f"u{i}", "display_name": f"Owner{i}", "username": f"owner{i}",
        "metadata": {"team_name": f"Team {i}"},
    } for i in range(1, n + 1)]
    rosters = [{
        "roster_id": i, "owner_id": f"u{i}",
        "metadata": {"team_name": f"Team {i}"},
        "settings": {"wins": 0, "losses": 0, "fpts": 0, "fpts_decimal": 0},
        "players": [f"p{i}_{j}" for j in range(15)],
        "starters": [f"p{i}_{j}" for j in range(9)],
    } for i in range(1, n + 1)]
    return users, rosters


def _players():
    players = {}
    for i in range(1, N_TEAMS + 1):
        for j in range(15):
            players[f"p{i}_{j}"] = {
                "name": f"Player {i}-{j}", "pos": "RB", "team": "BUF",
                "full_name": f"Player {i}-{j}", "position": "RB",
            }
    return players


def _fake_matchups(week, *, points_delta=0.0):
    """Real-shaped Sleeper /league/{id}/matchups/{week} rows."""
    rows = []
    for mid, (a, b) in enumerate([(i, i + 1) for i in range(1, N_TEAMS, 2)], start=1):
        for rid in (a, b):
            rows.append({
                "roster_id": rid, "matchup_id": mid,
                "points": float(90 + rid * 3 + week) + points_delta,
                "starters": [f"p{rid}_{j}" for j in range(9)],
                "players": [f"p{rid}_{j}" for j in range(15)],
                "players_points": {f"p{rid}_{j}": 5.0 for j in range(9)},
            })
    return rows


@pytest.fixture()
def fake_provider(monkeypatch):
    users, rosters = _users_rosters()
    state = {"calls": [], "points_delta": 0.0}

    def svc(platform, league_id, week, season, **k):
        state["calls"].append(week)
        return _fake_matchups(week, points_delta=state["points_delta"])

    monkeypatch.setattr(service, "get_matchups", svc)
    monkeypatch.setattr(
        service, "get_nfl_state",
        lambda: {"season": 2026, "season_type": "regular", "week": 10, "leg": 10},
    )
    monkeypatch.setattr(service, "team_avatar", lambda *a, **k: None)
    monkeypatch.setattr(
        matchups_mod, "get_matchups",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("preview self-fetch: raw rows must be supplied")),
    )
    monkeypatch.setattr(matchups_mod, "get_users", lambda *a, **k: users)
    monkeypatch.setattr(matchups_mod, "get_rosters", lambda *a, **k: rosters)
    monkeypatch.setattr(matchups_mod, "get_league_settings", lambda: {"playoff_week_start": 15})
    monkeypatch.setattr(api_mod, "get_league_settings", lambda: {"playoff_week_start": 15})
    return state


def test_rebuild_fetches_zero_finalized_weeks(fake_provider):
    users, rosters = _users_rosters()
    players = _players()
    state = fake_provider

    out1 = {}
    df1, _, _ = service.build_tables(
        league_id="L1", max_week=10, players=players, users=users,
        rosters=rosters, season=2026, platform="sleeper", build_out=out1,
    )
    # Cold build: previews + weekly rows cover weeks 1..14 in one pass.
    assert sorted(state["calls"]) == list(range(1, 15))
    # NFL state leg=10 -> weeks < 10 were finalized at this build.
    assert out1["finalized_through"] == 9
    assert sorted(out1["raw_by_week"]) == list(range(1, 15))

    # The provider's week-5 numbers "change" after the fact -- a finalized
    # week's cached rows must win anyway (they are immutable), while the
    # not-yet-final weeks pick up the new numbers.
    state["calls"] = []
    state["points_delta"] = 1000.0
    out2 = {}
    df2, _, _ = service.build_tables(
        league_id="L1", max_week=10, players=players, users=users,
        rosters=rosters, season=2026, platform="sleeper",
        cached_raw_by_week=out1["raw_by_week"],
        cached_finalized_through=out1["finalized_through"],
        build_out=out2,
    )
    # ZERO provider calls for finalized weeks 1..9; only 10..14 re-fetched.
    assert sorted(state["calls"]) == [10, 11, 12, 13, 14]
    assert out2["finalized_through"] == 9

    w5_old = df1[df1["week"] == 5]["points"].tolist()
    w5_new = df2[df2["week"] == 5]["points"].tolist()
    w10_old = df1[df1["week"] == 10]["points"].tolist()
    w10_new = df2[df2["week"] == 10]["points"].tolist()
    assert w5_new == w5_old  # reused, not re-fetched
    assert w10_new == [p + 1000.0 for p in w10_old]  # re-fetched fresh


def test_rebuild_without_stash_fetches_everything(fake_provider):
    users, rosters = _users_rosters()
    players = _players()
    state = fake_provider
    service.build_tables(
        league_id="L1", max_week=10, players=players, users=users,
        rosters=rosters, season=2026, platform="sleeper",
        cached_raw_by_week=None, cached_finalized_through=0,
    )
    assert sorted(state["calls"]) == list(range(1, 15))


# ── Section refresh: dashboard must not pay the activity sweep ─────────

def _section_setup(monkeypatch):
    import app as appmod

    calls = {"activity": 0, "injury": 0, "statuses": 0, "previews": 0, "fill_kicks": []}
    users, rosters = _users_rosters()

    monkeypatch.setattr(appmod, "get_league", lambda *a, **k: {"name": "L", "settings": {}})
    monkeypatch.setattr(appmod, "get_users", lambda *a, **k: users)
    monkeypatch.setattr(appmod, "get_rosters", lambda *a, **k: rosters)
    monkeypatch.setattr(appmod, "get_traded_picks", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_drafts", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_most_recent_valid_draft_for_season", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "sync_league_globals", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_normalized_scoring_settings", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_roster_positions", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_league_settings", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_total_rosters", lambda *a, **k: N_TEAMS)
    monkeypatch.setattr(appmod, "get_nfl_scores_for_date", lambda *a, **k: "")
    monkeypatch.setattr(appmod, "build_team_game_lookup", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "clear_activity_cache_for_league", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "clear_weekly_cache_for_league", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_viewer_session_for_league", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_week_schedule", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_live_game_ids_for_today", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "build_and_save_week_stats_for_league", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_week_projections_cached", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "build_projections_by_week", lambda *a, **k: {})

    def _statuses(*a, **k):
        calls["statuses"] += 1
        return {}
    monkeypatch.setattr(appmod, "build_status_by_week", _statuses)

    def _previews(*a, **k):
        calls["previews"] += 1
        return {}
    monkeypatch.setattr(appmod, "build_matchups_by_week", _previews)
    monkeypatch.setattr(appmod, "compute_team_projections_for_weeks", lambda *a, **k: {})

    def _activity(*a, **k):
        calls["activity"] += 1
        return pd.DataFrame(columns=["kind", "week", "ts", "data"])
    monkeypatch.setattr(appmod, "build_week_activity", _activity)

    def _injury(*a, **k):
        calls["injury"] += 1
        return pd.DataFrame()
    monkeypatch.setattr(appmod, "build_injury_report", _injury)
    monkeypatch.setattr(
        appmod, "_fill_activity_section_async",
        lambda p, l, s: calls["fill_kicks"].append((p, l, s)))

    def _bt(*a, **k):
        out = k.get("build_out")
        if out is not None:
            out["raw_by_week"] = {w: _fake_matchups(w) for w in range(1, 11)}
            out["matchups_by_week"] = {w: [] for w in range(1, 11)}
            out["finalized_through"] = 9
        df = pd.DataFrame({"week": [10], "roster_id": ["1"], "points": [100.0]})
        return df, pd.DataFrame(), {str(i): f"Team {i}" for i in range(1, N_TEAMS + 1)}
    monkeypatch.setattr(appmod, "build_tables", _bt)

    ctx = {
        "platform": "sleeper", "league_id": "Lsec", "resolved_league_id": "Lsec",
        "season": 2026, "current_season": 2026, "current_week": 10, "weeks": 10,
        "season_type": "regular", "season_complete": False, "offseason_mode": False,
        "league": {}, "users": users, "rosters": rosters, "traded": [], "drafts": [],
        "latest_draft": None, "players": {}, "players_map": {}, "players_index": {},
        "teams_index": {}, "roster_map": {}, "league_settings": {},
        "raw_scoring_settings": {}, "activity_df": pd.DataFrame(),
        "injury_df": pd.DataFrame(),
        "_raw_matchups_by_week": {w: _fake_matchups(w) for w in range(1, 11)},
        "_raw_matchups_finalized_through": 9,
    }
    appmod.DASHBOARD_CACHE.clear()
    key = appmod._cache_key("sleeper", 2026, "Lsec")
    appmod.DASHBOARD_CACHE[key] = {"ctx": ctx, "ts": time.time(), "page_html": {}}
    return appmod, ctx, calls


def test_dashboard_section_refresh_makes_zero_activity_calls(monkeypatch):
    appmod, ctx, calls = _section_setup(monkeypatch)
    out = appmod.refresh_league_ctx_section("sleeper", "Lsec", "dashboard", 2026, full=True)
    assert calls["activity"] == 0
    assert calls["injury"] == 0
    # Deferred, not dropped: pending markers + one async fill kick.
    assert out["activity_df"] is None
    assert out["injury_df"] is None
    assert calls["fill_kicks"] == [("sleeper", "Lsec", 2026)]
    # Weekly previews built once (inside build_tables), statuses once.
    assert calls["previews"] == 0
    assert calls["statuses"] == 1
    # The ctx stash survived for the next rebuild.
    assert out["_raw_matchups_finalized_through"] == 9
    assert sorted(out["_raw_matchups_by_week"]) == list(range(1, 11))


def test_activity_section_refresh_still_builds_activity_inline(monkeypatch):
    appmod, ctx, calls = _section_setup(monkeypatch)
    out = appmod.refresh_league_ctx_section("sleeper", "Lsec", "activity", 2026, full=True)
    assert calls["activity"] == 1
    assert calls["injury"] >= 1
    assert out["activity_df"] is not None
    assert calls["fill_kicks"] == []


def test_section_refresh_empty_value_table_does_not_poison_global_cache(monkeypatch):
    """Regression: a full section refresh whose ctx model_value_table is
    empty must NOT write it into the global _MODEL_VALUE_CACHE or stamp
    a fresh _MODEL_VALUE_CACHE_TS -- in production that poisons every
    value reader for the cache's 15-min TTL (dynasty rankings 503,
    empty player index). A non-empty table still writes through."""
    appmod, ctx, calls = _section_setup(monkeypatch)
    sidecar_calls = []
    monkeypatch.setattr(appmod, "_model_value_sidecar", lambda: sidecar_calls.append(1))

    sentinel = [{"player_id": "keep-me", "value": 42}]
    appmod._MODEL_VALUE_CACHE = sentinel
    appmod._MODEL_VALUE_CACHE_TS = 12345.0

    # _section_setup stubs get_model_value_table_cached to [] -> the
    # refreshed ctx table is empty.
    appmod.refresh_league_ctx_section("sleeper", "Lsec", "dashboard", 2026, full=True)
    assert appmod._MODEL_VALUE_CACHE is sentinel
    assert appmod._MODEL_VALUE_CACHE_TS == 12345.0
    assert sidecar_calls == []

    # Non-empty table still writes through with a fresh timestamp.
    fresh_table = [{"player_id": "p1_0", "value": 7}]
    monkeypatch.setattr(
        appmod, "get_model_value_table_cached", lambda *a, **k: list(fresh_table))
    appmod.refresh_league_ctx_section("sleeper", "Lsec", "dashboard", 2026, full=True)
    assert appmod._MODEL_VALUE_CACHE == fresh_table
    assert appmod._MODEL_VALUE_CACHE_TS > 12345.0
    assert sidecar_calls == [1]


# ── ensure_weekly_bits: previews built once ────────────────────────────

def _weekly_ctx(monkeypatch, previews):
    import app as appmod

    calls = {"previews": 0}

    def _bm(*a, **k):
        calls["previews"] += 1
        return {w: [] for w in range(1, 11)}
    monkeypatch.setattr(appmod, "build_matchups_by_week", _bm)
    monkeypatch.setattr(appmod, "build_projections_by_week", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "build_status_by_week", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "compute_team_projections_for_weeks", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_roster_positions", lambda *a, **k: [])
    ctx = {
        "offseason_mode": False, "season": 2026, "weeks": 10,
        "platform": "sleeper", "league_id": "Lw", "resolved_league_id": "Lw",
        "players": {}, "players_index": {}, "teams_index": {},
        "roster_map": {}, "raw_scoring_settings": {}, "league_settings": {},
        "df_weekly": pd.DataFrame({"week": [10], "roster_id": ["1"]}),
    }
    if previews is not None:
        ctx["matchups_by_week"] = previews
    return appmod, ctx, calls


def test_ensure_weekly_bits_reuses_ctx_previews(monkeypatch):
    appmod, ctx, calls = _weekly_ctx(monkeypatch, {w: [] for w in range(1, 11)})
    appmod.ensure_weekly_bits(ctx)
    assert calls["previews"] == 0
    assert ctx["proj_by_roster"] == {}


def test_ensure_weekly_bits_builds_when_previews_incomplete(monkeypatch):
    appmod, ctx, calls = _weekly_ctx(monkeypatch, {w: [] for w in range(1, 8)})
    appmod.ensure_weekly_bits(ctx)
    assert calls["previews"] == 1


def test_cache_rebuild_keeps_three_arg_build_signature(tmp_path, monkeypatch):
    """Regression (CI): the cache path must call build_league_context
    with the historic 3 args only. Fixed-signature wrappers depend on
    that contract -- the portfolio scan stubs it as
    _fake_build(platform, league_id, season), and passing the Phase 1
    stash as extra args (positional or keyword) made every build raise
    TypeError, so scans served skipped_cold forever. The stash now
    travels via the previous cache entry, read inside the build."""
    import app as appmod

    platform, season, league_id = "sleeper", 2026, "sigtest"
    key = appmod._cache_key(platform, season, league_id)
    monkeypatch.setattr(
        appmod, "_league_bust_path", lambda *a: str(tmp_path / "bust"))
    monkeypatch.setitem(
        appmod.DASHBOARD_CACHE, key,
        {"ts": time.time() - 10, "ctx": {"users": [], "rosters": []}})

    def _fake_build(platform_, league_id_, season_):
        return {"users": [], "rosters": [],
                "_raw_matchups_by_week": {}, "_raw_matchups_finalized_through": 0}

    monkeypatch.setattr(appmod, "build_league_context", _fake_build)
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league", lambda *a, **k: {})
    appmod._touch_league_bust(platform, season, league_id)
    ctx = appmod.get_league_ctx_from_cache(platform, league_id, season)
    assert ctx["users"] == []
    assert appmod.DASHBOARD_CACHE[key]["ts"] > time.time() - 10


# ── Week-scoped provider-cache clear ───────────────────────────────────

def test_matchup_clear_only_evicts_refetched_weeks(monkeypatch):
    import utils.data_cache as dc

    api_mod.get_matchups.clear_cache()
    monkeypatch.setattr(api_mod, "fetch_json", lambda url, **k: _fake_matchups(1))
    api_mod.get_matchups("Lclear", 3)
    api_mod.get_matchups("Lclear", 12)
    api_mod.get_matchups("Lother", 12)

    def _weeks_cached(league_id):
        return {
            int(args[1])
            for (name, args, _kw) in api_mod.get_matchups._cache.keys()
            if name == "get_matchups" and str(args[0]) == league_id
        }

    assert _weeks_cached("Lclear") == {3, 12}
    dc.clear_league_provider_cache_for_league("Lclear", matchup_weeks=[10, 11, 12, 13, 14])
    # Finalized week 3 survives; the re-fetched week 12 is evicted; the
    # other league is untouched.
    assert _weeks_cached("Lclear") == {3}
    assert _weeks_cached("Lother") == {12}
    # Legacy behaviour (no week list) still evicts everything.
    dc.clear_league_provider_cache_for_league("Lclear")
    assert _weeks_cached("Lclear") == set()
    api_mod.get_matchups.clear_cache()
