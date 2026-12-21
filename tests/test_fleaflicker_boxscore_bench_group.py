"""Regression: Fleaflicker's boxscore bench group is unlabeled, and a
no-IR team's real lineup was deleted as a "full-roster dump" (0.0 card).

Real shape, captured live 2026-12-21 from FetchLeagueScoreboard +
FetchLeagueBoxscore for league 92916, Week 15, game 59711686
(dolphins fan 675051 vs Tua in the Pink 643462), trimmed to the fields
the provider reads and saved as
tests/fixtures/fleaflicker_boxscore_92916_wk15.json:

- The bench group dict carries NO "group" key at all, and each bench
  slot's position carries only {"label": "BN", "max": 10} (no "group").
- _slot_group_label therefore returned "" for every bench slot and
  _starters_from_boxscore skipped them, so bench never entered the
  row's players list.
- dolphins fan has no IR/taxi players that week, so players == the 10
  starters, _starters_look_like_full_roster fired in
  _team_block_from_match_row, and the real starters were deleted.
  team_live_totals then summed zero starters: the portfolio card
  showed the opponent at 0.0 while Fleaflicker's official total was
  98.8. Tua in the Pink survived only because Drew Lock on IR made
  his players list 11.
"""
import json
import os
from unittest import mock

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from dashboard_services.matchups import build_matchup_preview, team_live_totals
from dashboard_services.providers.fleaflicker_api import FleaflickerProvider
from utils.league import _starters_look_like_full_roster

_FIXTURE = json.load(open(os.path.join(
    os.path.dirname(__file__), "fixtures",
    "fleaflicker_boxscore_92916_wk15.json",
)))

DOLPHINS_FAN = 675051
TUA = 643462


def _provider_rows():
    provider = FleaflickerProvider()
    provider._call = (
        lambda method, *_a, **_kw: _FIXTURE["scoreboard"]
        if method == "FetchLeagueScoreboard" else _FIXTURE["boxscore"]
    )
    provider._canonical_map = lambda *_a, **_kw: {}
    provider._build_name_index = lambda: {}
    provider._canonical_lookup = (
        lambda pro, _xw, _bn: str(pro["id"]) if pro.get("id") is not None else None
    )
    return provider.get_matchups("92916", 2026, 15)


def test_fixture_bench_group_really_is_unlabeled():
    # Lock the captured shape: if a future refresh "fixes" the fixture
    # by inventing a BENCH label, the regression below stops proving
    # anything.
    groups = _FIXTURE["boxscore"]["lineups"]
    bench_group = groups[1]
    assert "group" not in bench_group
    assert bench_group["slots"][0]["position"] == {"label": "BN", "max": 10}


def test_unlabeled_bench_slots_populate_bench_and_players():
    rows = {r["roster_id"]: r for r in _provider_rows()}
    fan = rows[DOLPHINS_FAN]
    assert len([s for s in fan["starters"] if s != "0"]) == 10
    assert len(fan["bench"]) == 10
    assert len(fan["players"]) == 20
    # The guard that used to delete this lineup must not fire now.
    assert not _starters_look_like_full_roster(fan["starters"], fan["players"])
    # Starter points reconcile with Fleaflicker's official team total.
    assert fan["points"] == pytest.approx(98.8, abs=0.01)
    assert sum(
        p for p in fan["starters_points"] if p is not None
    ) == pytest.approx(98.8, abs=0.01)


def test_teammate_with_ir_still_parses_reserve():
    rows = {r["roster_id"]: r for r in _provider_rows()}
    tua = rows[TUA]
    assert len(tua["reserve"]) == 1
    assert len(tua["players"]) == 21
    assert sum(
        p for p in tua["starters_points"] if p is not None
    ) == pytest.approx(125.5, abs=0.01)


def test_preview_keeps_no_ir_team_starters_and_live_total():
    rows = _provider_rows()
    players_map = {
        pid: {"name": pid, "pos": "RB", "team": "KC"}
        for r in rows for pid in r["players"]
    }
    roster_map = {str(DOLPHINS_FAN): "dolphins fan", str(TUA): "Tua in the Pink"}
    rosters = [
        {"roster_id": int(rid), "owner_id": f"o{rid}", "players": [],
         "starters": [], "reserve": [],
         "settings": {"wins": 9, "losses": 5}}
        for rid in roster_map
    ]
    users = [
        {"user_id": f"o{rid}", "roster_id": int(rid), "display_name": name}
        for rid, name in roster_map.items()
    ]
    with mock.patch("dashboard_services.matchups.get_rosters",
                    return_value=rosters), \
            mock.patch("dashboard_services.matchups.get_users",
                       return_value=users), \
            mock.patch("dashboard_services.matchups.get_league_settings",
                       return_value={"playoff_week_start": 15}), \
            mock.patch("dashboard_services.matchups.get_league",
                       return_value={}), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       return_value=[]), \
            mock.patch("dashboard_services.matchups.team_avatar",
                       return_value=""):
        preview = build_matchup_preview(
            league_id="92916", week=15, roster_map=roster_map,
            players_map=players_map, season="2026", platform="fleaflicker",
            raw_matchups=rows, league_settings={"playoff_week_start": 15},
        )
    blocks = {}
    for m in preview:
        for side in ("left", "right"):
            team = m.get(side) or {}
            if team.get("roster_id"):
                blocks[team["roster_id"]] = team
    fan = blocks[str(DOLPHINS_FAN)]
    assert len([s for s in fan["starters"] if s]) == 10
    actual, _proj = team_live_totals(fan, {}, {})
    assert actual == pytest.approx(98.8, abs=0.01)
