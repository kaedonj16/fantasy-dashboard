"""Yahoo shared-GUID identity aggregation regression tests (PR 2 surfaces).

Real Yahoo shape for league 1307110: the provider stamps the fetching
caller's manager GUID as the owner_id/user_id of ALL 10 rosters (roster 10,
"Free win", last). Any aggregation keyed by that GUID merged all 10 teams
into one owner. These tests pin the fix principle:

- an owner id shared by >1 roster in a season keys roster-distinctly, with
  the label taken from that roster's own team_name;
- an empty owner id stays scoped per roster;
- a unique owner id (Sleeper/ESPN shape) is byte-identical to before, and
  the same real owner still aggregates across seasons under the raw id.
"""
from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")

from dashboard_services.historical_identity import (  # noqa: E402
    canonicalize_weekly_owners,
    roster_id_for_owner,
    season_owner_index,
)
from dashboard_services.pages.graphs_page import build_career_graphs_ctx  # noqa: E402

GUID = "CALLER-GUID"
TEAM_NAMES = [f"Team {i}" for i in range(1, 10)] + ["Free win"]


def _yahoo_ctx(owner_id=GUID):
    rosters = [
        {"roster_id": rid, "owner_id": owner_id,
         "metadata": {"team_name": TEAM_NAMES[rid - 1]}}
        for rid in range(1, 11)
    ]
    users = [
        {"user_id": owner_id, "roster_id": rid,
         "display_name": f"mgr{rid}", "username": f"mgr{rid}",
         "metadata": {"team_name": TEAM_NAMES[rid - 1]}}
        for rid in range(1, 11)
    ]
    rows = []
    for rid in range(1, 11):
        rows.append({
            "roster_id": rid, "owner": TEAM_NAMES[rid - 1], "week": 1,
            "matchup_id": (rid + 1) // 2, "points": 100.0 + rid,
            "points_against": 90.0, "finalized": True,
        })
    return {
        "league_id": "1307110", "resolved_league_id": "1307110",
        "season": 2026, "league": {"settings": {"playoff_week_start": 15}},
        "rosters": rosters, "users": users,
        "roster_map": {str(r): TEAM_NAMES[r - 1] for r in range(1, 11)},
        "df_weekly": pd.DataFrame(rows),
    }


# ── historical_identity ──────────────────────────────────────────────────

def test_shared_guid_gives_ten_distinct_owners_with_own_team_names():
    roster_to_owner, labels = season_owner_index(_yahoo_ctx())
    assert len(roster_to_owner) == 10
    assert len(set(roster_to_owner.values())) == 10
    for rid in range(1, 11):
        key = roster_to_owner[str(rid)]
        assert key == f"{GUID}#roster:{rid}"
        assert labels[key] == TEAM_NAMES[rid - 1]
    # The last roster ("Free win") must not swallow the other nine.
    assert labels[roster_to_owner["10"]] == "Free win"


def test_shared_guid_canonicalize_keeps_rows_distinct():
    ctx = _yahoo_ctx()
    df = canonicalize_weekly_owners(ctx["df_weekly"], ctx)
    assert df["owner_key"].nunique() == 10
    by_rid = df.set_index(df["roster_id"].astype(str))
    for rid in range(1, 11):
        assert by_rid.loc[str(rid), "owner"] == TEAM_NAMES[rid - 1]


def test_shared_guid_roster_resolution_needs_the_roster_key():
    ctx = _yahoo_ctx()
    assert roster_id_for_owner(ctx, f"{GUID}#roster:3") == "3"
    # The bare shared GUID identifies no single roster anymore.
    assert roster_id_for_owner(ctx, GUID) is None


def test_empty_owner_id_stays_roster_scoped():
    ctx = _yahoo_ctx(owner_id="")
    roster_to_owner, labels = season_owner_index(ctx)
    assert len(set(roster_to_owner.values())) == 10
    for rid in range(1, 11):
        assert labels[roster_to_owner[str(rid)]] == TEAM_NAMES[rid - 1]
    df = canonicalize_weekly_owners(ctx["df_weekly"], ctx)
    assert df["owner_key"].nunique() == 10


# ── graphs_page career aggregation (consumer of historical_identity) ─────

def test_career_graphs_do_not_merge_shared_guid_teams(monkeypatch):
    ctx = _yahoo_ctx()
    monkeypatch.setattr(
        "dashboard_services.api.resolve_league_id_for_season",
        lambda *a, **k: "1307110")
    result = build_career_graphs_ctx(
        "yahoo", "1307110", 2026, [2026], lambda _p, lid, s: ctx)
    rows = result["team_stats"].set_index("owner_key")
    assert len(rows) == 10
    for rid in range(1, 11):
        row = rows.loc[f"{GUID}#roster:{rid}"]
        assert row["owner"] == TEAM_NAMES[rid - 1]
        assert row["PF"] == 100.0 + rid


# ── unique-owner control: byte-identical keys, cross-season aggregation ──

def test_unique_owner_aggregates_across_seasons_under_raw_id(monkeypatch):
    def _ctx(league, season, teams):
        rosters = [{"roster_id": rid, "owner_id": uid} for rid, uid, _ in teams]
        users = [{"user_id": uid, "display_name": name} for _, uid, name in teams]
        rows = [{"roster_id": rid, "owner": name, "week": 1, "matchup_id": 1,
                 "points": 100 + rid, "points_against": 90, "finalized": True}
                for rid, _uid, name in teams]
        return {"league_id": league, "resolved_league_id": league,
                "season": season,
                "league": {"settings": {"playoff_week_start": 15}},
                "rosters": rosters, "users": users,
                "roster_map": {str(r): n for r, _, n in teams},
                "df_weekly": pd.DataFrame(rows)}

    old = _ctx("old", 2024, [(1, "owner-1", "Team A"), (2, "owner-2", "Team B")])
    new = _ctx("new", 2025, [(8, "owner-1", "Team A2"), (9, "owner-2", "Team B2")])
    contexts = {("old", 2024): old, ("new", 2025): new}
    monkeypatch.setattr(
        "dashboard_services.api.resolve_league_id_for_season",
        lambda *a, **k: "old" if (k.get("target_season") or a[-1]) == 2024 else "new")
    result = build_career_graphs_ctx(
        "sleeper", "new", 2025, [2024, 2025],
        lambda _p, lid, season: contexts[(lid, season)])
    rows = result["team_stats"].set_index("owner_key")
    assert set(rows.index) == {"owner-1", "owner-2"}  # raw ids, unchanged
    assert rows.loc["owner-1", "PF"] == 101 + 108  # both seasons, one identity


# ── app.py awards / all-time aggregate builder ───────────────────────────

def test_awards_builder_keeps_shared_guid_teams_distinct(monkeypatch):
    import app as app_module

    ctx = _yahoo_ctx()
    monkeypatch.setattr(app_module, "get_awards_agg_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(app_module, "store_awards_agg", lambda *a, **k: None)
    monkeypatch.setattr(app_module, "get_available_history_seasons", lambda *a, **k: [])
    monkeypatch.setattr(app_module, "resolve_league_id_for_season", lambda *a, **k: "1307110")
    monkeypatch.setattr(app_module, "get_league_ctx_from_cache", lambda *a, **k: ctx)
    monkeypatch.setattr(app_module, "get_champion_and_runner_up", lambda c: ("–", "-"))
    monkeypatch.setattr(app_module, "_build_history_summary", lambda c: {})
    monkeypatch.setattr("dashboard_services.service.get_transactions_by_week",
                        lambda *a, **k: {})
    monkeypatch.setattr("dashboard_services.platform_api.get_matchups",
                        lambda *a, **k: [])

    _available, career, _champs, records, names = app_module._collect_all_season_data(
        "yahoo", "1307110", 2026)

    assert len(career) == 10
    for rid in range(1, 11):
        key = f"{GUID}#roster:{rid}"
        assert career[key]["PF"] == pytest.approx(100.0 + rid)
        assert career[key]["seasons"] == 1
        assert career[key]["team_name"] == TEAM_NAMES[rid - 1]
        assert names[key] == f"mgr{rid}"
    standings = records[0]["cur_standings"]
    assert len({s["uid"] for s in standings}) == 10


# ── commissioner_page multi-season history layer ─────────────────────────

def test_commissioner_history_layer_counts_shared_guid_rosters_separately(monkeypatch):
    import dashboard_services.pages.commissioner_page as commish

    rosters = [
        {"roster_id": rid, "owner_id": GUID,
         "metadata": {"team_name": TEAM_NAMES[rid - 1]},
         "settings": {"wins": 5, "losses": 5}}
        for rid in range(1, 11)
    ]
    # Yahoo user shape collapsed to the caller alone.
    users = [{"user_id": GUID, "display_name": "Caller Name", "username": "caller"}]
    monkeypatch.setattr("dashboard_services.api.build_league_history_map",
                        lambda *a, **k: {2025: "LID2025"})
    monkeypatch.setattr("dashboard_services.api.get_league", lambda *a, **k: {})
    monkeypatch.setattr("dashboard_services.platform_api.get_rosters",
                        lambda *a, **k: rosters)
    monkeypatch.setattr("dashboard_services.platform_api.get_users",
                        lambda *a, **k: users)
    monkeypatch.setattr("dashboard_services.service.get_transactions_by_week",
                        lambda *a, **k: {})
    commish._COMMISH_HISTORY_CACHE.clear()

    layer = commish._commissioner_history_layer("sleeper", "1307110", 2026)
    owners = layer["owners"]
    assert len(owners) == 10
    for rid in range(1, 11):
        entry = owners[f"{GUID}#roster:{rid}"]
        assert entry["seasons_present"] == 1  # not 10 on one merged owner
        assert entry["name"] == TEAM_NAMES[rid - 1]
    assert layer["seasons"][0]["n_teams"] == 10
