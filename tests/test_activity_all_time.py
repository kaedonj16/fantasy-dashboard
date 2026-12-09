"""Activity season picker + All time view.

Covers:
- build_week_activity's explicit weeks sweep (week 0 included when the
  caller asks for it, never in the default sweep);
- app.build_activity_all_time_df: walks the league history chain newest
  first, tags each row with its season, dedupes the same offseason trade
  surfacing in two chain leagues (newest season's copy wins), drops
  non trade/waiver rows, passes injury_df=None and weeks 0..18, and
  caches the built frame;
- build_activity_body: the season picker renders only seasons the
  history map returned (plus All time), default mode has NO season
  headers, All time mode groups under season headers newest first with
  year-bearing day labels, and counts follow the supplied frame.
"""
from __future__ import annotations

import pytest

pytest.importorskip("flask")
pd = pytest.importorskip("pandas")


# ── build_week_activity weeks sweep ──────────────────────────────────────

@pytest.fixture
def svc_env(monkeypatch):
    from dashboard_services import service as svc

    monkeypatch.setattr(
        svc, "build_roster_display_maps",
        lambda *a, **k: ({"1": "Team A", "2": "Team B"}, {}),
    )
    # Ambiguous NFL state -> the default sweep is the full 1..18 (no week 0).
    monkeypatch.setattr(svc, "get_nfl_state", lambda: {})
    captured = {}

    def _fake_tx(league_id, weeks, platform=None, season=None):
        captured["weeks"] = list(weeks)
        captured["season"] = season
        return {}

    monkeypatch.setattr(svc, "get_transactions_by_week", _fake_tx)
    return svc, captured


def test_build_week_activity_explicit_weeks_include_week_zero(svc_env):
    svc, captured = svc_env
    svc.build_week_activity("L1", "sleeper", 2025, weeks=list(range(0, 19)))
    assert captured["weeks"] == list(range(0, 19))


def test_build_week_activity_default_sweep_has_no_week_zero(svc_env):
    svc, captured = svc_env
    # A past season (not the live NFL season) sweeps the full 1..18.
    svc.build_week_activity("L1", "sleeper", 2025)
    assert captured["weeks"] == list(range(1, 19))
    assert 0 not in captured["weeks"]


# ── build_activity_all_time_df ───────────────────────────────────────────

def _player(pid, name):
    return {"pid": pid, "name": name, "pos": "WR", "team": "NYJ"}


def _trade_data(team_name, gets_pid, sends_pid):
    return {
        "teams": [
            {
                "roster_id": 1, "rid": "1", "name": team_name, "avatar": "",
                "gets": [_player(gets_pid, "Got Player")],
                "sends": [_player(sends_pid, "Sent Player")],
            },
            {
                "roster_id": 2, "rid": "2", "name": "Other Team", "avatar": "",
                "gets": [_player(sends_pid, "Sent Player")],
                "sends": [_player(gets_pid, "Got Player")],
            },
        ],
        "draft_picks": [],
    }


@pytest.fixture
def all_time_env(monkeypatch):
    import app as appmod

    appmod._ACTIVITY_ALL_TIME_CACHE.clear()
    monkeypatch.setattr(
        appmod, "build_league_history_map",
        lambda platform, league_id, season: {2026: "L26", 2025: "L25"},
    )
    monkeypatch.setattr(appmod, "get_users", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "get_rosters", lambda *a, **k: [])

    shared_ts = pd.Timestamp("2026-01-15", tz="UTC")
    frames = {
        "L26": pd.DataFrame([
            {  # the shared offseason trade, newest season's copy
                "kind": "trade", "week": 0, "ts": shared_ts,
                "data": _trade_data("New Name", "p1", "p2"),
            },
            {  # a trade unique to 2026
                "kind": "trade", "week": 5,
                "ts": pd.Timestamp("2026-10-01", tz="UTC"),
                "data": _trade_data("New Name", "p3", "p4"),
            },
            {  # injury rows are a live snapshot, never history
                "kind": "injury", "week": 5,
                "ts": pd.Timestamp("2026-10-02", tz="UTC"),
                "data": {"name": "Hurt Player"},
            },
        ]),
        "L25": pd.DataFrame([
            {  # the SAME offseason trade surfacing in the 2025 league
                "kind": "trade", "week": 18, "ts": shared_ts,
                "data": _trade_data("Old Name", "p1", "p2"),
            },
            {  # a waiver unique to 2025
                "kind": "waiver", "week": 9,
                "ts": pd.Timestamp("2025-11-02", tz="UTC"),
                "data": {
                    "rid": "1", "name": "Old Name", "avatar": "",
                    "adds": [_player("p9", "Waiver Player")],
                },
            },
        ]),
    }
    calls = []

    def _fake_bwa(league_id, platform, season, players_map=None, users=None,
                  rosters=None, injury_df=None, weeks=None):
        calls.append({
            "league_id": league_id, "season": season,
            "injury_df": injury_df, "weeks": weeks,
        })
        return frames[league_id]

    monkeypatch.setattr(appmod, "build_week_activity", _fake_bwa)
    ctx = {
        "platform": "sleeper", "league_id": "L26",
        "resolved_league_id": "L26", "season": 2026,
        "players_map": {}, "users": [], "rosters": [],
    }
    return appmod, ctx, calls


def test_all_time_df_dedupes_tags_and_sorts(all_time_env):
    appmod, ctx, calls = all_time_env
    df = appmod.build_activity_all_time_df(ctx)

    # Shared trade once + unique 2026 trade + 2025 waiver; injury dropped.
    assert len(df) == 3
    assert list(df["kind"]) == ["trade", "trade", "waiver"]
    # Sorted by ts descending, each row tagged with its own season.
    assert list(df["season"]) == [2026, 2026, 2025]
    ts_list = list(df["ts"])
    assert ts_list == sorted(ts_list, reverse=True)
    # The duplicate kept the NEWEST season's copy (2026 team name).
    shared = df[df["ts"] == pd.Timestamp("2026-01-15", tz="UTC")]
    assert len(shared) == 1
    assert shared.iloc[0]["data"]["teams"][0]["name"] == "New Name"
    assert int(shared.iloc[0]["season"]) == 2026


def test_all_time_df_sweeps_weeks_0_to_18_without_injuries(all_time_env):
    appmod, ctx, calls = all_time_env
    appmod.build_activity_all_time_df(ctx)
    assert {c["league_id"] for c in calls} == {"L26", "L25"}
    for c in calls:
        assert c["weeks"] == list(range(0, 19))
        assert c["injury_df"] is None


def test_all_time_df_cache_and_force(all_time_env):
    appmod, ctx, calls = all_time_env
    first = appmod.build_activity_all_time_df(ctx)
    n_calls = len(calls)
    second = appmod.build_activity_all_time_df(ctx)
    assert second is first
    assert len(calls) == n_calls  # served from cache, no rescan
    appmod.build_activity_all_time_df(ctx, force=True)
    assert len(calls) > n_calls  # force bypasses the cache


# ── Renderer: picker + grouping ──────────────────────────────────────────

PICK_VALUES = {"2027_2_early": 137.7, "2027_2_mid": 120.0, "2027_2_late": 100.0, "2027_2": 110.0}

VALUE_TABLE = [
    {
        "id": "8146", "name": "Garrett Wilson", "search_name": "garrett wilson",
        "position": "WR", "team": "NYJ", "value": 517.4, "pos_rank_label": "WR10",
    },
    {
        "id": "11631", "name": "Brian Thomas Jr.", "search_name": "brian thomas",
        "position": "WR", "team": "JAX", "value": 167.6, "pos_rank_label": "WR43",
    },
]


@pytest.fixture
def render_env(monkeypatch):
    import app as appmod

    monkeypatch.setattr(appmod, "ensure_activity_bits", lambda ctx: None)
    monkeypatch.setattr(appmod, "get_users", lambda *a, **k: [])
    monkeypatch.setattr(appmod, "load_pick_value_table", lambda **_kw: dict(PICK_VALUES))
    monkeypatch.setattr(appmod, "resolve_exact_pick_slot", lambda *a, **k: None)
    return appmod


def _ctx(activity_df):
    return {
        "league_id": "L26",
        "resolved_league_id": "L26",
        "platform": "sleeper",
        "season": 2026,
        "activity_df": activity_df,
        "injury_df": pd.DataFrame(),
        "standings_map": {1: 1, 2: 2},
        "model_value_table": VALUE_TABLE,
        "scoring_settings": {},
        "roster_positions": ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX"],
        "rosters": [{"roster_id": i} for i in range(1, 11)],
        "users": [],
    }


def _trade_row(ts, season=None):
    wilson = {"pid": "8146", "name": "Garrett Wilson", "pos": "WR", "team": "NYJ"}
    thomas = {"pid": "11631", "name": "Brian Thomas Jr.", "pos": "WR", "team": "JAX"}
    row = {
        "kind": "trade", "week": 1, "ts": ts,
        "data": {
            "teams": [
                {"roster_id": 1, "name": "Team One", "avatar": "",
                 "gets": [wilson], "sends": [thomas]},
                {"roster_id": 2, "name": "Team Two", "avatar": "",
                 "gets": [thomas], "sends": [wilson]},
            ],
            "draft_picks": [],
        },
    }
    if season is not None:
        row["season"] = season
    return row


def test_picker_renders_without_season_headers_in_default_mode(render_env):
    from dashboard_services.pages.activity_page import build_activity_body

    df = pd.DataFrame([_trade_row(pd.Timestamp("2026-08-12", tz="UTC"))])
    html = build_activity_body(
        _ctx(df), history_map={2026: "L26", 2025: "L25"},
    )
    # Picker offers the past season's own league URL and the All time view.
    assert "/sleeper/2025/L25/activity" in html
    assert "/sleeper/2026/L26/activity?range=all" in html
    assert "All time" in html
    # Default mode: no season segment headers anywhere (the CSS class
    # definition alone does not count -- check for the element markup).
    assert "<div class='act-seasonhdr'>" not in html


def test_no_picker_for_single_season_league(render_env):
    from dashboard_services.pages.activity_page import build_activity_body

    df = pd.DataFrame([_trade_row(pd.Timestamp("2026-08-12", tz="UTC"))])
    html = build_activity_body(_ctx(df), history_map={2026: "L26"})
    assert "act-tgl act-season-link" not in html
    assert "?range=all" not in html


def test_all_time_grouping_headers_year_labels_and_counts(render_env):
    from dashboard_services.pages.activity_page import build_activity_body

    waiver_row = {
        "kind": "waiver", "week": 9,
        "ts": pd.Timestamp("2025-08-13", tz="UTC"),
        "data": {
            "rid": "1", "name": "Team One", "avatar": "",
            "adds": [{"pid": "8146", "name": "Garrett Wilson", "pos": "WR", "team": "NYJ"}],
        },
        "season": 2025,
    }
    df = pd.DataFrame([
        _trade_row(pd.Timestamp("2026-08-12", tz="UTC"), season=2026),
        _trade_row(pd.Timestamp("2025-08-12", tz="UTC"), season=2025),
        waiver_row,
    ])
    html = build_activity_body(
        _ctx(None), activity_df=df, activity_range="all",
        history_map={2026: "L26", 2025: "L25"},
    )
    # Season headers present, newest season first.
    assert "<div class='act-seasonhdr'>2026 season</div>" in html
    assert "<div class='act-seasonhdr'>2025 season</div>" in html
    assert html.index("2026 season") < html.index("2025 season")
    # Past-season day labels carry the year.
    assert "Aug 12, 2025" in html
    # Counts follow the supplied frame: 2 trades + 1 waiver = 3 events.
    assert "3 events" in html
    # The All time picker item is the active one.
    assert "act-season-link active" in html
