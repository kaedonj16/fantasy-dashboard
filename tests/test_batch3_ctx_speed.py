"""Batch 3 (site-wide speed audit F-1/F-2/F-10): league-context diet.

Pins:
- build_tables dedupes its two weekly provider fan-outs into ONE pass and
  caps the preview range at the weeks SOS can consume -- with byte-level
  parity of df_weekly / team_stats against the old two-pass behaviour
  computed independently (old preview over range(1, 18) self-fetching,
  old weekly pass re-calling get_matchups per week).
- Live-window stale-while-revalidate: a resident-but-expired ctx is
  served stale with a background revalidation kick instead of a
  synchronous rebuild; force_revalidate (the warm's own call) bypasses it.
- Light ctx tier: slice endpoints (/api/teams, /api/league-rosters) are
  served from a core-only ctx (no build_tables) with responses identical
  to the full-ctx path, and a light ctx never lands in DASHBOARD_CACHE.
"""
import time

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")
pytest.importorskip("openai")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dashboard_services.api as api_mod  # noqa: E402
import dashboard_services.matchups as matchups_mod  # noqa: E402
import dashboard_services.service as service  # noqa: E402

N_TEAMS = 12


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


def _fake_matchups(platform, league_id, week, season, **k):
    rows = []
    for mid, (a, b) in enumerate([(i, i + 1) for i in range(1, N_TEAMS, 2)], start=1):
        for rid in (a, b):
            rows.append({
                "roster_id": rid, "matchup_id": mid,
                "points": None if week > 10 else float(90 + rid * 3 + week),
                "starters": [f"p{rid}_{j}" for j in range(9)],
                "players": [f"p{rid}_{j}" for j in range(15)],
                "players_points": {f"p{rid}_{j}": 5.0 for j in range(9)},
            })
    return rows


@pytest.fixture()
def fake_provider(monkeypatch):
    users, rosters = _users_rosters()
    calls = {"service": [], "matchups": []}

    def svc(platform, league_id, week, season, **k):
        calls["service"].append(week)
        return _fake_matchups(platform, league_id, week, season)

    def mp(platform, league_id, week, season, **k):
        calls["matchups"].append(week)
        return _fake_matchups(platform, league_id, week, season)

    monkeypatch.setattr(service, "get_matchups", svc)
    monkeypatch.setattr(
        service, "get_nfl_state",
        lambda: {"season": 2026, "season_type": "regular", "week": 10, "leg": 10},
    )
    monkeypatch.setattr(service, "team_avatar", lambda *a, **k: None)
    monkeypatch.setattr(matchups_mod, "get_matchups", mp)
    monkeypatch.setattr(matchups_mod, "get_users", lambda *a, **k: users)
    monkeypatch.setattr(matchups_mod, "get_rosters", lambda *a, **k: rosters)
    monkeypatch.setattr(matchups_mod, "get_league_settings", lambda: {"playoff_week_start": 15})
    monkeypatch.setattr(api_mod, "get_league_settings", lambda: {"playoff_week_start": 15})
    return calls


def _old_behaviour_expected(roster_map, players, users, *, max_week, season, finalized_fn, last_week):
    """The pre-Batch-3 build, recomputed from the same fake provider data:
    previews over range(1, 18) (self-fetching through the preview path) and
    a separate weekly pass, then the shared finalize_team_stats tail."""
    old_matchups = service.build_matchups_by_week(
        "L1", range(1, 18), roster_map, players, season, "sleeper")
    weekly_rows = []
    for week in range(1, max_week + 1):
        for m in _fake_matchups("sleeper", "L1", week, season):
            rid = str(m.get("roster_id"))
            weekly_rows.append({
                "week": week, "matchup_id": m.get("matchup_id"), "roster_id": rid,
                "owner": roster_map.get(rid, f"Roster {rid}"),
                "points": float(m.get("points") or 0.0),
            })
    df = pd.DataFrame(weekly_rows)
    df["points_against"] = np.nan
    for (_, _mid), grp in df.groupby(["week", "matchup_id"]):
        if len(grp) == 2:
            i1, i2 = grp.index.tolist()
            p1, p2 = df.loc[i1, "points"], df.loc[i2, "points"]
            df.loc[i1, "points_against"] = p2
            df.loc[i2, "points_against"] = p1
    df["avatar"] = None
    df["finalized"] = finalized_fn(df)
    df_fin = df[df["finalized"] == True].copy()
    owner_avatar = {f"Team {i}": None for i in range(1, N_TEAMS + 1)}
    stats = service.finalize_team_stats(
        df_fin, owner_avatar, old_matchups, users, last_week, median_match=False)
    return df, stats


def _assert_frames_equal(a, b, sort_keys):
    a = a.sort_values(sort_keys).reset_index(drop=True)
    b = b.sort_values(sort_keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_build_tables_dedupes_and_matches_old_output_midseason(fake_provider):
    users, rosters = _users_rosters()
    players = _players()
    calls = fake_provider

    df_new, stats_new, roster_map = service.build_tables(
        league_id="L1", max_week=10, players=players, users=users,
        rosters=rosters, season=2026, platform="sleeper",
    )
    # One provider pass: weeks 1..14 (max_week=10, regular season=14).
    # The old code called get_matchups 17 (preview) + 10 (weekly) = 27 times.
    assert sorted(calls["service"]) == list(range(1, 15))
    # The preview never self-fetched: every preview week was fed raw rows.
    assert calls["matchups"] == []

    df_old, stats_old = _old_behaviour_expected(
        roster_map, players, users, max_week=10, season=2026,
        finalized_fn=lambda d: d["week"] < 10, last_week=9,
    )
    _assert_frames_equal(df_new, df_old, ["week", "roster_id"])
    _assert_frames_equal(stats_new, stats_old, ["owner"])
    # ROS SOS is non-trivial in this fixture (future pairings weeks 11-14
    # drive it), so parity here proves the future weeks survived the cap.
    assert stats_new["ros_sos"].nunique() > 1


def test_build_tables_dedupes_and_matches_old_output_historical(fake_provider):
    users, rosters = _users_rosters()
    players = _players()
    calls = fake_provider

    df_new, stats_new, roster_map = service.build_tables(
        league_id="L1", max_week=18, players=players, users=users,
        rosters=rosters, season=2024, platform="sleeper",
    )
    # Historical: weekly pass covers 1..18, previews 1..17 (the old range).
    assert sorted(calls["service"]) == list(range(1, 19))
    assert calls["matchups"] == []

    df_old, stats_old = _old_behaviour_expected(
        roster_map, players, users, max_week=18, season=2024,
        finalized_fn=lambda d: True, last_week=18,
    )
    _assert_frames_equal(df_new, df_old, ["week", "roster_id"])
    _assert_frames_equal(stats_new, stats_old, ["owner"])


# ── F-2: stale-while-revalidate ─────────────────────────────────────────────

def _swr_setup(monkeypatch, *, live=True):
    import app as appmod

    monkeypatch.setattr(appmod, "_is_nfl_live_window", lambda *a, **k: live)
    monkeypatch.setattr(appmod, "_kick_player_modal_warm", lambda *a, **k: None)
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league", lambda *a, **k: {"viewer_roster_id": "1"})
    kicks = []
    monkeypatch.setattr(
        appmod, "_warm_league_ctx_async",
        lambda p, l, s, revalidate=False: kicks.append(revalidate))
    monkeypatch.setattr(
        appmod, "build_league_context",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("sync build on SWR path")))
    appmod.DASHBOARD_CACHE.clear()
    ctx = {"platform": "sleeper", "league_id": "L9", "season": 2026,
           "users": [], "rosters": [], "team_stats": pd.DataFrame({"owner": ["A"]})}
    key = appmod._cache_key("sleeper", 2026, "L9")
    appmod.DASHBOARD_CACHE[key] = {"ctx": ctx, "ts": time.time() - 300, "page_html": {}}
    return appmod, ctx, kicks


def test_swr_serves_stale_and_kicks_revalidation_in_live_window(monkeypatch):
    appmod, ctx, kicks = _swr_setup(monkeypatch, live=True)
    out = appmod.get_league_ctx_from_cache("sleeper", "L9", 2026)
    assert out is ctx
    assert out["_cache_stale"] is True
    assert kicks == [True]


def test_swr_does_not_apply_outside_live_window(monkeypatch):
    appmod, ctx, kicks = _swr_setup(monkeypatch, live=False)
    # Outside a live window the TTL is 12h, so age the entry past it --
    # a 300s-old entry would (correctly) be a fresh hit there.
    key = appmod._cache_key("sleeper", 2026, "L9")
    appmod.DASHBOARD_CACHE[key]["ts"] = time.time() - 13 * 3600
    # Outside a live window the expired entry follows the pre-existing
    # path: a synchronous rebuild (stubbed to a fresh ctx here).
    fresh = {"platform": "sleeper", "league_id": "L9", "season": 2026,
             "users": [], "rosters": [], "_fresh": True}
    monkeypatch.setattr(appmod, "build_league_context", lambda *a, **k: fresh)
    monkeypatch.setattr(appmod, "_league_ctx_redis_load", lambda *a, **k: None)
    out = appmod.get_league_ctx_from_cache("sleeper", "L9", 2026)
    assert out.get("_fresh") is True
    assert kicks == []


def test_swr_force_refresh_marker_still_rebuilds(monkeypatch):
    appmod, ctx, kicks = _swr_setup(monkeypatch, live=True)
    key = appmod._cache_key("sleeper", 2026, "L9")
    appmod.DASHBOARD_CACHE[key]["force_refresh"] = True
    fresh = {"platform": "sleeper", "league_id": "L9", "season": 2026,
             "users": [], "rosters": [], "_fresh": True}
    monkeypatch.setattr(appmod, "build_league_context", lambda *a, **k: fresh)
    monkeypatch.setattr(appmod, "_league_ctx_redis_load", lambda *a, **k: None)
    out = appmod.get_league_ctx_from_cache("sleeper", "L9", 2026)
    assert out.get("_fresh") is True
    assert kicks == []


# ── F-10: light ctx tier ────────────────────────────────────────────────────

def _light_setup(monkeypatch):
    import app as appmod

    users, rosters = _users_rosters()
    league = {
        "name": "Light League", "total_rosters": N_TEAMS,
        "scoring_settings": {"rec": 1.0, "pass_yd": 0.04},
        "settings": {"playoff_week_start": 15},
        "roster_positions": ["QB", "RB", "WR", "TE"],
    }
    monkeypatch.setattr(appmod, "get_league", lambda *a, **k: league)
    monkeypatch.setattr(appmod, "get_users", lambda *a, **k: users)
    monkeypatch.setattr(appmod, "get_rosters", lambda *a, **k: rosters)
    monkeypatch.setattr(appmod, "get_traded_picks", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_drafts", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "sync_league_globals", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "_league_ctx_redis_load", lambda *a, **k: None)
    monkeypatch.setattr(
        appmod, "get_viewer_session_for_league",
        lambda *a, **k: {"viewer_roster_id": "3"})
    monkeypatch.setattr(
        appmod, "build_tables",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("build_tables on light path")))
    import utils.league_rules as lr
    monkeypatch.setattr(lr, "apply_rules_overlay", lambda ctx, deriver=None: ctx)
    monkeypatch.setattr(lr, "update_designated_keepers", lambda *a, **k: None)
    appmod.DASHBOARD_CACHE.clear()
    appmod._LIGHT_CTX_CACHE.clear()
    return appmod, league, users, rosters


def test_light_ctx_builds_core_only_and_never_enters_dashboard_cache(monkeypatch):
    appmod, league, users, rosters = _light_setup(monkeypatch)
    ctx = appmod.get_league_ctx_light("sleeper", "L7", 2026)
    assert ctx["_light_ctx"] is True
    assert ctx["users"] == users and ctx["rosters"] == rosters
    assert ctx["raw_scoring_settings"]["rec"] == 1.0
    assert "team_stats" not in ctx and "df_weekly" not in ctx
    key = appmod._cache_key("sleeper", 2026, "L7")
    assert key not in appmod.DASHBOARD_CACHE
    assert key in appmod._LIGHT_CTX_CACHE


def test_light_ctx_core_failure_raises_honest_error(monkeypatch):
    appmod, league, users, rosters = _light_setup(monkeypatch)
    import requests
    from dashboard_services.providers.base import ProviderUnavailableError

    def _boom(*a, **k):
        raise requests.HTTPError("401 Client Error: Unauthorized")

    monkeypatch.setattr(appmod, "get_rosters", _boom)
    with pytest.raises(ProviderUnavailableError):
        appmod.get_league_ctx_light("sleeper", "L7", 2026)


def test_slice_endpoints_identical_on_light_and_full_ctx(monkeypatch):
    appmod, league, users, rosters = _light_setup(monkeypatch)
    client = appmod.app.test_client()

    # Cold: served by the light tier (build_tables is rigged to explode).
    r1 = client.get("/api/teams?platform=sleeper&league_id=L7&season=2026")
    assert r1.status_code == 200
    light_teams = r1.get_json()
    r2 = client.get("/api/league-rosters?platform=sleeper&league_id=L7&season=2026")
    assert r2.status_code == 200
    light_rosters = r2.get_json()

    # Warm a full ctx (superset) and confirm identical responses.
    appmod._LIGHT_CTX_CACHE.clear()
    appmod._ROSTER_API_CACHE.clear()
    full_ctx = {
        "platform": "sleeper", "league": league, "league_id": "L7",
        "resolved_league_id": "L7", "season": 2026, "users": users,
        "rosters": rosters, "traded": [], "drafts": [], "latest_draft": None,
        "roster_map": {}, "picks_by_roster": {},
        "draft_capital_available": False,
        "scoring_settings": {"rec": 1.0, "pass_yd": 0.04},
        "raw_scoring_settings": {"rec": 1.0, "pass_yd": 0.04},
        "roster_positions": ["QB", "RB", "WR", "TE"],
        "league_settings": {"playoff_week_start": 15}, "total_rosters": N_TEAMS,
        "team_stats": pd.DataFrame({"owner": ["Team 1"]}),
    }
    key = appmod._cache_key("sleeper", 2026, "L7")
    appmod.DASHBOARD_CACHE[key] = {"ctx": full_ctx, "ts": time.time(), "page_html": {}}
    r3 = client.get("/api/teams?platform=sleeper&league_id=L7&season=2026")
    r4 = client.get("/api/league-rosters?platform=sleeper&league_id=L7&season=2026")
    assert r3.get_json() == light_teams
    assert r4.get_json() == light_rosters
    assert len(light_teams) == N_TEAMS
    assert light_rosters["viewer_roster_id"] == "3"
    assert len(light_rosters["teams"]) == N_TEAMS
