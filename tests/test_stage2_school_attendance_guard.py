"""
Stage 2 school-attendance guard (2026-12-11): the Joseph Williams rule.

fetch_cfbd_college_stats keys seasons by canonical NAME only, so two
different players sharing a name had their rows folded into one
season line by _build_cfbd_season: the 2027 intake graded the Holy
Cross RB Joseph Williams on a file whose rushing was his and whose
receiving belonged to the Colorado WR of the same name (talent
90.06; his own lines price at 66.00). The unknown-position attach
always gated on school; the main index never did.

These tests prove, on a fake CFBD transport (same fixture pattern as
test_matcher_repair.py):
- a name match whose schools are disjoint from the prospect's
  attended schools is rejected and logged by name;
- a transfer keeps every attended school eligible (list and string
  transfer_history forms);
- the CFBD_NAME_MAPPINGS alias pairs still attach (attendance is
  judged on the prospect's school record, in canonical key space);
- without prospect context the fetch is byte-for-byte the old
  behavior (archive / backtest callers are untouched);
- the lookback window covers draft_year-5 (the 2022 seasons the
  2026-12-11 provenance audit found missing at draft_year-5 for
  eight of the 43 discovery additions).
"""

import os
import sys

import pytest

pytest.importorskip("pandas")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402

_DRAFT_YEAR = 2027

_TEAMS = ("Holy Cross", "Colorado", "Tulsa", "Alabama", "Other State",
          "Incarnate Word", "Washington State", "Miami")
_TEAM_ROWS = []
for _team in _TEAMS:
    _TEAM_ROWS += [
        {"team": _team, "statName": "netPassingYards", "statValue": 3200},
        {"team": _team, "statName": "passingTDs", "statValue": 30},
        {"team": _team, "statName": "rushingYards", "statValue": 1800},
        {"team": _team, "statName": "rushingTDs", "statValue": 20},
        {"team": _team, "statName": "passAttempts", "statValue": 400},
        {"team": _team, "statName": "rushingAttempts", "statValue": 500},
    ]


def _rows(player, pid, position, team, category, stats):
    return [
        {"player": player, "playerId": pid, "position": position,
         "team": team, "conference": "SEC",
         "category": category, "statType": stat_type, "stat": stat}
        for stat_type, stat in stats
    ]


def _player_rows():
    rows = []
    # The Williams pair: an FCS back and a Big 12 receiver, one name.
    rows += _rows("Joseph Williams", 101, "RB", "Holy Cross", "rushing",
                  (("CAR", 191), ("YDS", 1120), ("TD", 8)))
    rows += _rows("Joseph Williams", 101, "RB", "Holy Cross", "receiving",
                  (("REC", 25), ("YDS", 202), ("TD", 1)))
    rows += _rows("Joseph Williams", 102, "WR", "Colorado", "receiving",
                  (("REC", 71), ("YDS", 1081), ("TD", 8)))
    rows += _rows("Joseph Williams", 102, "WR", "Tulsa", "receiving",
                  (("REC", 30), ("YDS", 588), ("TD", 5)))
    # A three-school transfer QB (the Ward shape).
    rows += _rows("Transfer Quarterback", 103, "QB", "Incarnate Word",
                  "passing", (("ATT", 300), ("YDS", 3000), ("TD", 25)))
    rows += _rows("Transfer Quarterback", 103, "QB", "Washington State",
                  "passing", (("ATT", 350), ("YDS", 3400), ("TD", 28)))
    rows += _rows("Transfer Quarterback", 103, "QB", "Miami",
                  "passing", (("ATT", 320), ("YDS", 3300), ("TD", 30)))
    # The alias pair: CFBD files him "Ryan Williams"; the listing
    # (and the prospect record) is "Ryan Coleman-Williams". A second
    # school carries a same-spelling namesake's rows.
    rows += _rows("Ryan Williams", 104, "WR", "Alabama", "receiving",
                  (("REC", 60), ("YDS", 900), ("TD", 8)))
    rows += _rows("Ryan Williams", 105, "WR", "Other State", "receiving",
                  (("REC", 10), ("YDS", 100), ("TD", 1)))
    return rows


@pytest.fixture()
def cfbd_env(monkeypatch):
    def fake_cfbd_get(path, params=None, retries=5):
        if path == "/stats/season":
            return list(_TEAM_ROWS)
        if path == "/stats/player/season":
            return _player_rows()
        return []

    monkeypatch.setattr(ing, "CFBD_KEY", "test-key")
    monkeypatch.setattr(ing, "_cfbd_get", fake_cfbd_get)
    monkeypatch.setattr(
        ing, "_filter_years_needing_fetch",
        lambda all_years, draft_year, player_ids=None: sorted(all_years))
    monkeypatch.setattr(ing, "_get_existing_games_played",
                        lambda draft_year, years: {})
    monkeypatch.setattr(ing, "_get_fetched_weeks", lambda kind, years: {})
    monkeypatch.setattr(ing, "_mark_weeks_fetched", lambda *a, **k: None)
    monkeypatch.setattr(ing, "fetch_cfbd_targets_from_plays",
                        lambda *a, **k: {})
    monkeypatch.setattr(ing.time, "sleep", lambda _s: None)


def _fetch(cfbd_env, **kwargs):
    kwargs.setdefault("skip_sagarin", True)
    return ing.fetch_cfbd_college_stats(_DRAFT_YEAR, **kwargs)


def _seasons(result, name):
    return result.get(ing.canonical_prospect_key(name), [])


class TestWilliamsShape:
    def test_namesake_rows_rejected_for_the_back(self, cfbd_env, capsys):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Joseph Williams", "school": "Holy Cross",
             "position": "RB"},
        ])
        seasons = _seasons(result, "Joseph Williams")
        assert seasons, "the back's own rows must survive"
        for s in seasons:
            assert s["team"] == "Holy Cross"
            assert s["rush_attempts"] == 191
            assert s["rush_yards"] == 1120
            # His own receiving only - not the WR's 71/1081 or 30/588.
            assert s["receptions"] == 25
            assert s["receiving_yards"] == 202
        out = capsys.readouterr().out
        assert "identity guard: rejected" in out
        assert "Colorado" in out and "Tulsa" in out

    def test_namesake_rows_rejected_for_the_receiver(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Joseph Williams", "school": "Colorado",
             "position": "WR", "transfer_history": "Tulsa"},
        ])
        seasons = _seasons(result, "Joseph Williams")
        assert seasons
        for s in seasons:
            # The back's 191 carries never reach the receiver's file.
            assert s["rush_attempts"] == 0
            # His two attended schools' receiving folds (the
            # pipeline's existing mid-career transfer fold).
            assert s["receptions"] == 71 + 30
            assert s["receiving_yards"] == 1081 + 588

    def test_no_prospect_context_is_the_old_behavior(self, cfbd_env):
        result = _fetch(cfbd_env)
        seasons = _seasons(result, "Joseph Williams")
        assert seasons
        # Unguarded: every same-name row folds in, as before.
        assert seasons[0]["receptions"] == 25 + 71 + 30


class TestTransferAttendance:
    def test_all_attended_schools_attach_list_form(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Transfer Quarterback", "school": "Miami",
             "position": "QB",
             "transfer_history": ["Incarnate Word", "Washington State"]},
        ])
        seasons = _seasons(result, "Transfer Quarterback")
        assert seasons
        for s in seasons:
            assert s["pass_attempts"] == 300 + 350 + 320
            assert s["pass_yards"] == 3000 + 3400 + 3300

    def test_all_attended_schools_attach_string_form(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Transfer Quarterback", "school": "Miami",
             "position": "QB",
             "transfer_history": "Incarnate Word → Washington State"},
        ])
        seasons = _seasons(result, "Transfer Quarterback")
        assert seasons
        assert seasons[0]["pass_attempts"] == 970


class TestAliasAttendance:
    def test_alias_rows_attach_and_namesake_school_rejected(
            self, cfbd_env, capsys):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Ryan Coleman-Williams", "school": "Alabama",
             "position": "WR"},
        ])
        seasons = _seasons(result, "Ryan Coleman-Williams")
        assert seasons, "the CFBD-spelling alias rows must attach"
        for s in seasons:
            assert s["team"] == "Alabama"
            assert s["receiving_yards"] == 900
        assert "Other State" in capsys.readouterr().out


class TestLookbackWindow:
    def test_window_covers_draft_year_minus_5(self, cfbd_env, monkeypatch):
        seen = {}

        def spy(all_years, draft_year, player_ids=None):
            seen["all_years"] = list(all_years)
            return sorted(all_years)

        monkeypatch.setattr(ing, "_filter_years_needing_fetch", spy)
        _fetch(cfbd_env)
        assert seen["all_years"] == [2026, 2025, 2024, 2023, 2022]
