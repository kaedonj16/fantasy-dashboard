"""Phase 2: per-section delta refresh.

Pins:
- Redis envelope is v2 and carries section stamps; a v1 envelope is
  rejected (falls through to a build, the existing fail-soft path).
- Per-section bust markers live in the singleflight marker file and
  survive mark_success.
- _sections_due: TTLs (scores/weekly 120s live / 900s quiet, core 24h),
  dependency moves (roster sig / week), the standings-follows-scores
  rule, and cross-worker section busts.
- The current-week matchup probe: a changed signature zeroes the
  scores/weekly/standings stamps and kicks a section refresh; an
  unchanged probe does nothing.
- refresh_league_ctx_section stamps exactly the sections it rebuilt,
  and a roster change cascades: standings + weekly rebuild even on a
  page that would not normally run them.
- A Redis-hydrated entry restores the builder's section stamps.
"""
import pickle
import time
from datetime import datetime

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import pandas as pd  # noqa: E402

import app as appmod  # noqa: E402
import dashboard_services.league_ctx_store as store  # noqa: E402
import dashboard_services.league_singleflight as sf  # noqa: E402

SEASON = datetime.now().year


@pytest.fixture(autouse=True)
def _isolate_app_globals():
    """Keep this module's stubs out of the app's shared caches.

    Same isolation as the Phase 1 module (CI fix): the section tests
    stub get_model_value_table_cached to [] and clear DASHBOARD_CACHE,
    and refresh_league_ctx_section(full=True) writes the ctx table
    into the global _MODEL_VALUE_CACHE -- an empty stub table left
    cached there poisons every later value-dependent test file
    (dynasty rankings 503, empty slug index, cold portfolio scans).
    Snapshot and restore the shared globals around every test here.
    """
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


def _rosters(players_a=("p1", "p2"), players_b=("p3", "p4")):
    return [
        {"roster_id": 1, "owner_id": "u1", "players": list(players_a),
         "metadata": {"team_name": "Team 1"}},
        {"roster_id": 2, "owner_id": "u2", "players": list(players_b),
         "metadata": {"team_name": "Team 2"}},
    ]


def _ctx(league_id="Lp2", rosters=None):
    return {
        "platform": "sleeper", "league_id": league_id,
        "resolved_league_id": league_id, "season": SEASON,
        "current_season": SEASON, "current_week": 10, "weeks": 10,
        "season_type": "regular", "season_complete": False,
        "offseason_mode": False, "rosters": rosters if rosters is not None else _rosters(),
    }


def _stamped_entry(ctx, ts=None):
    entry = {"ctx": ctx, "ts": ts or time.time(), "page_html": {}}
    appmod._stamp_entry_sections(entry, ctx, appmod._CTX_SECTIONS, ts=entry["ts"])
    return entry


# ── Envelope v2 ────────────────────────────────────────────────────────

def test_envelope_v2_roundtrips_section_stamps():
    blob = store.dump_envelope(
        3, 123.0, {"league": {}},
        section_ts={"scores": 100.0}, section_deps={"scores": {"roster_sig": "x", "week": 9}},
    )
    assert blob is not None
    env = store.parse_envelope(blob)
    assert env["v"] == 2
    assert env["section_ts"] == {"scores": 100.0}
    assert env["section_deps"]["scores"]["roster_sig"] == "x"


def test_envelope_v1_is_rejected():
    v1 = pickle.dumps({
        "v": 1, "generation": 1, "built_at": time.time(), "ctx": {"league": {}},
    }, protocol=4)
    assert store.parse_envelope(v1) is None


# ── Per-section bust markers ───────────────────────────────────────────

def test_section_busts_survive_mark_success():
    lid = "Lp2-bust-marker"
    sf.touch_section_bust("sleeper", SEASON, lid, "scores")
    busts = sf.read_section_busts("sleeper", SEASON, lid)
    assert busts.get("scores", 0) > 0
    gen_before = sf.read_generation("sleeper", SEASON, lid)["generation"]
    sf.mark_success("sleeper", SEASON, lid)
    assert sf.read_generation("sleeper", SEASON, lid)["generation"] == gen_before + 1
    assert sf.read_section_busts("sleeper", SEASON, lid).get("scores", 0) > 0


# ── _sections_due ──────────────────────────────────────────────────────

@pytest.fixture()
def no_busts(monkeypatch):
    monkeypatch.setattr(sf, "read_section_busts", lambda *a, **k: {})


def test_sections_due_none_when_fresh(monkeypatch, no_busts):
    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: False)
    ctx = _ctx()
    entry = _stamped_entry(ctx)
    assert appmod._sections_due(entry, ctx) == []


def test_sections_due_scores_ttl_quiet_and_live(monkeypatch, no_busts):
    ctx = _ctx()
    entry = _stamped_entry(ctx, ts=time.time() - 1000)
    # Quiet window: 900s TTL -- a 1000s-old scores section is due.
    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: False)
    due = appmod._sections_due(entry, ctx)
    assert "scores" in due and "weekly" in due
    # Live window: 120s TTL -- even 200s is due.
    entry2 = _stamped_entry(ctx, ts=time.time() - 200)
    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: True)
    assert "scores" in appmod._sections_due(entry2, ctx)
    # ...but 200s is fresh in a quiet window.
    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: False)
    assert "scores" not in appmod._sections_due(entry2, ctx)


def test_sections_due_on_roster_sig_change(monkeypatch, no_busts):
    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: False)
    ctx = _ctx()
    entry = _stamped_entry(ctx)
    changed = _ctx(rosters=_rosters(players_a=("p1", "p2", "pNEW")))
    due = appmod._sections_due(entry, changed)
    assert {"scores", "weekly", "standings"} <= set(due)


def test_sections_due_core_daily_and_standings_follow_scores(monkeypatch, no_busts):
    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: False)
    ctx = _ctx()
    entry = _stamped_entry(ctx)
    entry["section_ts"]["core"] = time.time() - 90000
    entry["section_ts"]["standings"] = time.time() - 500
    entry["section_ts"]["scores"] = time.time() - 100
    due = appmod._sections_due(entry, ctx)
    assert "core" in due
    assert "standings" in due  # scores moved after standings were built


def test_sections_due_on_cross_worker_section_bust(monkeypatch):
    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: False)
    ctx = _ctx()
    entry = _stamped_entry(ctx)
    monkeypatch.setattr(
        sf, "read_section_busts",
        lambda *a, **k: {"scores": time.time() + 5})
    assert "scores" in appmod._sections_due(entry, ctx)


# ── Matchup probe ──────────────────────────────────────────────────────

def _matchup_rows(points):
    return [
        {"roster_id": 1, "matchup_id": 1, "points": points},
        {"roster_id": 2, "matchup_id": 1, "points": 50.0},
    ]


def _probe_setup(monkeypatch, rows):
    import dashboard_services.platform_api as papi

    ctx = _ctx(league_id="Lp2-probe")
    ctx["season"] = SEASON
    entry = _stamped_entry(ctx)
    entry["section_deps"]["scores"]["matchup_sig"] = appmod._matchup_sig(_matchup_rows(100.0))
    key = appmod._cache_key("sleeper", SEASON, "Lp2-probe")
    appmod.DASHBOARD_CACHE[key] = entry
    appmod._MATCHUP_FRESH_CHECK.clear()
    kicks = []
    monkeypatch.setattr(
        appmod, "_kick_section_refresh_async",
        lambda p, l, s, due: kicks.append(list(due)) or True)
    monkeypatch.setattr(papi, "get_matchups", lambda *a, **k: rows)
    return ctx, entry, key, kicks


def _wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def test_matchup_probe_change_marks_sections_due(monkeypatch):
    ctx, entry, key, kicks = _probe_setup(monkeypatch, _matchup_rows(140.0))
    try:
        appmod._maybe_check_matchup_freshness("sleeper", "Lp2-probe", SEASON, key, ctx)
        assert _wait_for(lambda: entry["section_ts"].get("scores") == 0.0)
        assert _wait_for(lambda: len(kicks) == 1)
        assert set(kicks[0]) == {"scores", "weekly", "standings"}
        assert entry["section_ts"]["weekly"] == 0.0
        assert entry["section_ts"]["standings"] == 0.0
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


def test_matchup_probe_unchanged_is_quiet(monkeypatch):
    ctx, entry, key, kicks = _probe_setup(monkeypatch, _matchup_rows(100.0))
    try:
        before = entry["section_ts"]["scores"]
        appmod._maybe_check_matchup_freshness("sleeper", "Lp2-probe", SEASON, key, ctx)
        # Give the probe thread time to run; nothing may change.
        _wait_for(lambda: key not in appmod._MATCHUP_FRESH_BUILDING, timeout=5.0)
        time.sleep(0.2)
        assert kicks == []
        assert entry["section_ts"]["scores"] == before
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


# ── Section refresh stamps + roster cascade ────────────────────────────

def _section_setup(monkeypatch, *, roster_change=False):
    calls = {"build_tables": 0}
    users = [
        {"user_id": "u1", "display_name": "Owner1", "metadata": {"team_name": "Team 1"}},
        {"user_id": "u2", "display_name": "Owner2", "metadata": {"team_name": "Team 2"}},
    ]
    old_rosters = _rosters()
    new_rosters = _rosters(players_a=("p1", "p2", "pNEW")) if roster_change else _rosters()

    monkeypatch.setattr(appmod, "get_league", lambda *a, **k: {"name": "L", "settings": {}})
    monkeypatch.setattr(appmod, "get_users", lambda *a, **k: users)
    monkeypatch.setattr(appmod, "get_rosters", lambda *a, **k: new_rosters)
    monkeypatch.setattr(appmod, "get_traded_picks", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_drafts", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_most_recent_valid_draft_for_season", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "sync_league_globals", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_normalized_scoring_settings", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_roster_positions", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_league_settings", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_total_rosters", lambda *a, **k: 2)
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
    monkeypatch.setattr(appmod, "build_status_by_week", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "build_matchups_by_week", lambda *a, **k: {w: [] for w in range(1, 11)})
    monkeypatch.setattr(appmod, "compute_team_projections_for_weeks", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "_fill_activity_section_async", lambda *a, **k: None)
    monkeypatch.setattr(sf, "touch_section_bust", lambda *a, **k: None)

    def _bt(*a, **k):
        calls["build_tables"] += 1
        out = k.get("build_out")
        if out is not None:
            out["raw_by_week"] = {}
            out["matchups_by_week"] = {w: [] for w in range(1, 11)}
            out["finalized_through"] = 9
        df = pd.DataFrame({"week": [10], "roster_id": ["1"], "points": [100.0]})
        return df, pd.DataFrame(), {"1": "Team 1", "2": "Team 2"}
    monkeypatch.setattr(appmod, "build_tables", _bt)

    ctx = _ctx(league_id="Lp2-sec", rosters=old_rosters)
    ctx.update({
        "league": {}, "users": users, "traded": [], "drafts": [],
        "latest_draft": None, "players": {}, "players_map": {},
        "players_index": {}, "teams_index": {}, "roster_map": {},
        "league_settings": {}, "raw_scoring_settings": {},
        "activity_df": pd.DataFrame(), "injury_df": pd.DataFrame(),
    })
    appmod.DASHBOARD_CACHE.clear()
    key = appmod._cache_key("sleeper", SEASON, "Lp2-sec")
    entry = {"ctx": ctx, "ts": time.time() - 5000, "page_html": {}}
    appmod._stamp_entry_sections(entry, ctx, appmod._CTX_SECTIONS, ts=time.time() - 5000)
    appmod.DASHBOARD_CACHE[key] = entry
    return ctx, entry, key, calls


def test_section_refresh_stamps_rebuilt_sections(monkeypatch):
    ctx, entry, key, calls = _section_setup(monkeypatch)
    try:
        appmod.refresh_league_ctx_section("sleeper", "Lp2-sec", "dashboard", SEASON, full=True)
        assert calls["build_tables"] == 1
        for name in ("core", "rosters", "standings", "weekly", "scores"):
            assert entry["section_ts"][name] >= entry["ts"] - 1
            assert entry["section_deps"][name]["roster_sig"] == appmod._roster_sig(ctx)
        # Nothing due right after a full section refresh.
        monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: False)
        monkeypatch.setattr(sf, "read_section_busts", lambda *a, **k: {})
        assert appmod._sections_due(entry, ctx) == []
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


def test_roster_change_cascades_to_standings_and_weekly(monkeypatch):
    ctx, entry, key, calls = _section_setup(monkeypatch, roster_change=True)
    try:
        # A "teams" refresh would normally skip standings + weekly; the
        # roster change must force both downstream blocks in this call.
        appmod.refresh_league_ctx_section("sleeper", "Lp2-sec", "teams", SEASON, full=False)
        assert calls["build_tables"] == 1
        assert entry["section_deps"]["standings"]["roster_sig"] == appmod._roster_sig(ctx)
        assert entry["section_deps"]["weekly"]["roster_sig"] == appmod._roster_sig(ctx)
    finally:
        appmod.DASHBOARD_CACHE.pop(key, None)


# ── Redis hydration restores stamps ────────────────────────────────────

def test_redis_load_restores_section_stamps(monkeypatch):
    import dashboard_services.league_ctx_store as store_mod

    built_at = time.time()
    ctx_slice = {
        "platform": "sleeper", "league_id": "Lp2-redis", "season": SEASON,
        "users": [], "rosters": [], "offseason_mode": False,
        "team_stats": pd.DataFrame({"owner": ["Team 1"]}),
    }
    blob = store.dump_envelope(
        5, built_at, ctx_slice,
        section_ts={"scores": built_at - 10},
        section_deps={"scores": {"roster_sig": "abc", "week": 10}},
    )
    monkeypatch.setattr(store_mod, "enabled", lambda: True)
    monkeypatch.setattr(store_mod, "load", lambda *a, **k: store.parse_envelope(blob))
    monkeypatch.setattr(appmod, "_league_bust_mtime", lambda *a, **k: 0)
    monkeypatch.setattr(appmod, "get_players_global", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_players_map", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_players_index", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "load_teams_index", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_model_value_table_cached", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "_load_rookie_rankings_for_ctx", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_viewer_session_for_league", lambda *a, **k: {})
    import dashboard_services.league_singleflight as sf_mod
    monkeypatch.setattr(sf_mod, "read_generation", lambda *a, **k: {"generation": 5, "completed_at": built_at})
    appmod.DASHBOARD_CACHE.clear()
    out = appmod._league_ctx_redis_load("sleeper", "Lp2-redis", SEASON)
    assert out is not None
    key = appmod._cache_key("sleeper", SEASON, "Lp2-redis")
    entry = appmod.DASHBOARD_CACHE[key]
    assert entry["section_ts"]["scores"] == built_at - 10
    assert entry["section_deps"]["scores"]["roster_sig"] == "abc"
    appmod.DASHBOARD_CACHE.pop(key, None)
