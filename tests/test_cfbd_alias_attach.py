"""CFBD alias name-form attach: the Round 4 rules (R1-R7 + subset).

The December 2026 Round 4 fold-in attached 134 college seasons by
hand to players CFBD files under a name form no listing uses - a
legal first name ("Cameron Ward"), a middle-name form ("Devin
Lewis Fuller"), a misspelling ("Jhurell Pressley"), a nickname
("P.J. Walker"). _attach_alias_name_rows teaches the production
fetch the same adjudication rules so a re-derivation reproduces
the fold-in instead of losing those seasons at the name join.

Fake CFBD transport in the matcher-repair fixture pattern (no
network, no DB). The payload rows carry the REAL CFBD spellings
and schools from the adjudicated pairs: Michael Thomas at Ohio
State AND Southern Miss, Joshua Perkins at Washington, Jhurell
Pressley at New Mexico, P.J. Walker at Temple, Cameron Ward at
Washington State, Marcus Rosemy at Georgia. The gates are the
point of the exercise: school, claimant uniqueness, the
cross-owner rule and the no-stacking rule are what keep a name
relation from becoming a wrong-player attach.
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_building"))

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402


def _rows(player, pid, position, team, category, stats):
    return [
        {"player": player, "playerId": pid, "position": position,
         "team": team, "conference": "SEC",
         "category": category, "statType": stat_type, "stat": stat}
        for stat_type, stat in stats
    ]


@pytest.fixture()
def cfbd_env(monkeypatch):
    """Install a fake CFBD transport serving `rows_by_year` (set by
    the test via cfbd_env.rows_by_year) and empty DB state."""
    state = {"rows_by_year": {}}

    def fake_cfbd_get(path, params=None, retries=5):
        params = params or {}
        if path == "/stats/player/season":
            return list(state["rows_by_year"].get(
                int(params.get("year", 0)), []))
        return []  # /stats/season, /games/players, /ppa, anything else

    monkeypatch.setattr(ing, "CFBD_KEY", "test-key")
    monkeypatch.setattr(ing, "_cfbd_get", fake_cfbd_get)
    monkeypatch.setattr(
        ing, "_filter_years_needing_fetch",
        lambda all_years, draft_year, player_ids=None: sorted(all_years))
    monkeypatch.setattr(ing, "_get_existing_games_played",
                        lambda draft_year, years: {})
    monkeypatch.setattr(ing, "_get_fetched_weeks",
                        lambda kind, years: {})
    monkeypatch.setattr(ing, "_mark_weeks_fetched",
                        lambda *a, **k: None)
    monkeypatch.setattr(ing, "fetch_cfbd_targets_from_plays",
                        lambda *a, **k: {})
    monkeypatch.setattr(ing.time, "sleep", lambda _s: None)
    return state


def _fetch(draft_year, **kwargs):
    kwargs.setdefault("skip_sagarin", True)
    return ing.fetch_cfbd_college_stats(draft_year, **kwargs)


def _by_season_team(result, name):
    seasons = result.get(ing.canonical_prospect_key(name), [])
    return {(s["season"], s.get("team")): s for s in seasons}


# The two Thomases, exactly as CFBD files them: one payload name,
# two schools, two men. Mike Thomas (the prospect) attended
# Southern Miss - spelled "Southern Mississippi" in the nflverse
# draft-class record, the spelling gap _SCHOOL_KEY_ALIASES bridges;
# the other Michael Thomas attended Ohio State.
def _thomas_rows():
    rows = []
    rows += _rows("Michael Thomas", 1, "WR", "Ohio State", "receiving",
                  (("REC", 56), ("YDS", 781), ("TD", 5)))
    rows += _rows("Michael Thomas", 2, "WR", "Southern Miss",
                  "receiving", (("REC", 71), ("YDS", 1391), ("TD", 14)))
    return {2015: rows}


MIKE = {"name": "Mike Thomas", "school": "Southern Mississippi",
        "position": "WR"}
MICHAEL = {"name": "Michael Thomas", "school": "Ohio State",
           "position": "WR"}


def test_r5_cross_owner_split_by_school(cfbd_env):
    """The adjudicated Mike Thomas case: the Southern Miss groups
    under the payload key "Michael Thomas" belong to Mike Thomas
    (R5 diminutive); the Ohio State groups stay with their owner."""
    cfbd_env["rows_by_year"] = _thomas_rows()
    out = _fetch(2016, prospects=[MIKE, MICHAEL])
    mike = _by_season_team(out, "Mike Thomas")
    michael = _by_season_team(out, "Michael Thomas")
    assert mike[(2015, "Southern Miss")]["receptions"] == 71
    assert mike[(2015, "Southern Miss")]["receiving_yards"] == 1391
    assert (2015, "Ohio State") not in mike
    assert michael[(2015, "Ohio State")]["receptions"] == 56
    assert michael[(2015, "Ohio State")]["receiving_yards"] == 781
    assert (2015, "Southern Miss") not in michael


def test_r5_without_the_other_prospect_in_the_run(cfbd_env):
    """Mike Thomas alone in the run still claims the Southern Miss
    groups; the Ohio State groups stay under the payload key,
    unattached (no prospect claims them, nothing is invented)."""
    cfbd_env["rows_by_year"] = _thomas_rows()
    out = _fetch(2016, prospects=[MIKE])
    mike = _by_season_team(out, "Mike Thomas")
    assert mike[(2015, "Southern Miss")]["receiving_yards"] == 1391
    leftover = _by_season_team(out, "Michael Thomas")
    assert leftover[(2015, "Ohio State")]["receiving_yards"] == 781
    assert (2015, "Southern Miss") not in leftover


def test_alias_attach_needs_prospect_context(cfbd_env):
    """No prospects, no attach: the payload key keeps every row
    (the pre-fix behavior - both schools' rows fold into the one
    name key's season, the conflation the prospect-context passes
    exist to undo)."""
    cfbd_env["rows_by_year"] = _thomas_rows()
    out = _fetch(2016)
    assert "mike thomas" not in out
    seasons = out["michael thomas"]
    total = sum(s["receiving_yards"] for s in seasons
                if s["season"] == 2015)
    assert total == 781 + 1391


def test_r2_legal_first_name(cfbd_env):
    """Josh Perkins' Washington rows are filed as "Joshua Perkins"
    (R2 first-name prefix)."""
    cfbd_env["rows_by_year"] = {2015: _rows(
        "Joshua Perkins", 3, "TE", "Washington", "receiving",
        (("REC", 25), ("YDS", 315), ("TD", 3)))}
    out = _fetch(2016, prospects=[{"name": "Josh Perkins",
                                   "school": "Washington",
                                   "position": "TE"}])
    seasons = _by_season_team(out, "Josh Perkins")
    assert seasons[(2015, "Washington")]["receptions"] == 25
    assert seasons[(2015, "Washington")]["receiving_yards"] == 315
    assert "joshua perkins" not in out


def test_r3_misspelling(cfbd_env):
    """Jhurrell Pressley's New Mexico rows are filed one letter off
    as "Jhurell Pressley" (R3 edit distance 1)."""
    cfbd_env["rows_by_year"] = {2015: _rows(
        "Jhurell Pressley", 4, "RB", "New Mexico", "rushing",
        (("CAR", 61), ("YDS", 394), ("TD", 3)))}
    out = _fetch(2016, prospects=[{"name": "Jhurrell Pressley",
                                   "school": "New Mexico",
                                   "position": "RB"}])
    seasons = _by_season_team(out, "Jhurrell Pressley")
    assert seasons[(2015, "New Mexico")]["rush_attempts"] == 61
    assert seasons[(2015, "New Mexico")]["rush_yards"] == 394
    assert "jhurell pressley" not in out


def test_r7_unique_nickname_form(cfbd_env):
    """Phillip Walker's Temple rows are filed as "P.J. Walker" -
    no name relation at all (R7). The attach fires because Walker
    is the only payload surname at Temple in the window and the
    filed position agrees."""
    cfbd_env["rows_by_year"] = {2016: _rows(
        "P.J. Walker", 5, "QB", "Temple", "passing",
        (("YDS", 3295), ("TD", 22), ("ATT", 395)))}
    out = _fetch(2017, prospects=[{"name": "Phillip Walker",
                                   "school": "Temple",
                                   "position": "QB"}])
    seasons = _by_season_team(out, "Phillip Walker")
    assert seasons[(2016, "Temple")]["pass_yards"] == 3295
    assert seasons[(2016, "Temple")]["pass_tds"] == 22
    assert "pj walker" not in out


def test_r7_refused_when_surname_not_unique_at_school(cfbd_env):
    """A second Walker at Temple in the window kills the R7 claim:
    the nickname form can no longer be told apart from the other
    man's rows, so nothing moves."""
    rows = _rows("P.J. Walker", 5, "QB", "Temple", "passing",
                 (("YDS", 3295), ("TD", 22)))
    rows += _rows("Anthony Walker", 6, "QB", "Temple", "passing",
                  (("YDS", 900), ("TD", 5)))
    cfbd_env["rows_by_year"] = {2016: rows}
    out = _fetch(2017, prospects=[{"name": "Phillip Walker",
                                   "school": "Temple",
                                   "position": "QB"}])
    assert "phillip walker" not in out
    seasons = _by_season_team(out, "P.J. Walker")
    assert seasons[(2016, "Temple")]["pass_yards"] == 3295


def test_subset_surname_part_drop(cfbd_env):
    """Marcus Rosemy-Jacksaint's Georgia rows are filed as
    "Marcus Rosemy" (payload tokens a strict subset, same first
    token)."""
    cfbd_env["rows_by_year"] = {2023: _rows(
        "Marcus Rosemy", 7, "WR", "Georgia", "receiving",
        (("REC", 29), ("YDS", 535), ("TD", 4)))}
    out = _fetch(2024, prospects=[{"name": "Marcus Rosemy-Jacksaint",
                                   "school": "Georgia",
                                   "position": "WR"}])
    seasons = _by_season_team(out, "Marcus Rosemy-Jacksaint")
    assert seasons[(2023, "Georgia")]["receptions"] == 29
    assert seasons[(2023, "Georgia")]["receiving_yards"] == 535
    assert "marcus rosemy" not in out


def test_wrong_school_groups_never_move(cfbd_env):
    """A name relation is not enough: "Cameron Ward" rows at a
    school Cam Ward never attended stay put."""
    rows = _rows("Cameron Ward", 8, "QB", "Washington State",
                 "passing", (("YDS", 3735), ("TD", 25)))
    rows += _rows("Cameron Ward", 9, "QB", "Fresno State",
                  "passing", (("YDS", 1200), ("TD", 8)))
    cfbd_env["rows_by_year"] = {2023: rows}
    prospect = {"name": "Cam Ward", "school": "Washington State",
                "position": "QB",
                "transfer_history": [{"school": "Miami",
                                      "seasons": [2024]}]}
    out = _fetch(2025, prospects=[prospect])
    seasons = _by_season_team(out, "Cam Ward")
    assert seasons[(2023, "Washington State")]["pass_yards"] == 3735
    assert (2023, "Fresno State") not in seasons
    leftover = _by_season_team(out, "Cameron Ward")
    assert leftover[(2023, "Fresno State")]["pass_yards"] == 1200


def test_competing_claimants_refuse_the_group(cfbd_env):
    """Two prospects in the run whose names both relate to the same
    payload groups at the same school: the group goes to neither."""
    cfbd_env["rows_by_year"] = {2020: _rows(
        "Christopher Brooks", 10, "RB", "California", "rushing",
        (("CAR", 116), ("YDS", 607), ("TD", 6)))}
    prospects = [
        {"name": "Chris Brooks", "school": "California",
         "position": "RB"},
        {"name": "Christoph Brooks", "school": "California",
         "position": "RB"},
    ]
    out = _fetch(2023, prospects=prospects)
    assert "chris brooks" not in out
    assert "christoph brooks" not in out
    seasons = _by_season_team(out, "Christopher Brooks")
    assert seasons[(2020, "California")]["rush_yards"] == 607


def test_cross_owner_same_school_refused(cfbd_env):
    """When the payload key is another prospect's exact key AND he
    attends the claimed school, the alias claim is refused: the
    rows are the owner's own."""
    cfbd_env["rows_by_year"] = {2020: _rows(
        "Christopher Brooks", 10, "RB", "California", "rushing",
        (("CAR", 116), ("YDS", 607), ("TD", 6)))}
    prospects = [
        {"name": "Chris Brooks", "school": "California",
         "position": "RB"},
        {"name": "Christopher Brooks", "school": "California",
         "position": "RB"},
    ]
    out = _fetch(2023, prospects=prospects)
    assert "chris brooks" not in out
    seasons = _by_season_team(out, "Christopher Brooks")
    assert seasons[(2020, "California")]["rush_yards"] == 607


def test_no_stacking_onto_own_rows(cfbd_env):
    """When the prospect's own key already covers the team-season,
    alias rows for the same team-season do not fold on top."""
    rows = _rows("Cam Ward", 11, "QB", "Washington State", "passing",
                 (("YDS", 100), ("TD", 1)))
    rows += _rows("Cameron Ward", 12, "QB", "Washington State",
                  "passing", (("YDS", 3231), ("TD", 23)))
    cfbd_env["rows_by_year"] = {2022: rows}
    out = _fetch(2025, prospects=[{"name": "Cam Ward",
                                   "school": "Washington State",
                                   "position": "QB"}])
    seasons = _by_season_team(out, "Cam Ward")
    assert seasons[(2022, "Washington State")]["pass_yards"] == 100
    leftover = _by_season_team(out, "Cameron Ward")
    assert leftover[(2022, "Washington State")]["pass_yards"] == 3231


def test_school_key_aliases_bridge_source_spellings():
    """nflverse's formal school names and CFBD's short forms key
    alike; the neighbouring school (Mississippi State) does NOT
    collapse into Ole Miss."""
    key = ing._team_key
    assert key("Southern Mississippi") == key("Southern Miss")
    assert key("Mississippi") == key("Ole Miss")
    assert key("Mississippi State") != key("Ole Miss")
    assert key("Mississippi State") == key("Mississippi State")


def test_own_rows_survive_under_formal_school_spelling(cfbd_env):
    """Laquon Treadwell's shape: the draft-class record says
    "Mississippi", CFBD files his rows at "Ole Miss". His own
    seasons must survive the fetch (the attendance guard keys
    schools through the same bridge)."""
    cfbd_env["rows_by_year"] = {2015: _rows(
        "Laquon Treadwell", 13, "WR", "Ole Miss", "receiving",
        (("REC", 82), ("YDS", 1153), ("TD", 10)))}
    out = _fetch(2016, prospects=[{"name": "Laquon Treadwell",
                                   "school": "Mississippi",
                                   "position": "WR"}])
    seasons = _by_season_team(out, "Laquon Treadwell")
    assert seasons[(2015, "Ole Miss")]["receptions"] == 82
    assert seasons[(2015, "Ole Miss")]["receiving_yards"] == 1153


def test_alias_rule_classification():
    """The adjudicated pairs classify under their adjudicated
    rules; the nickname forms classify as no rule (R7 candidacy is
    decided by the gates, not the classifier)."""
    rule = ing._cfbd_alias_rule
    key = ing.canonical_prospect_key
    assert rule(key("Devin Fuller"), key("Devin Lewis Fuller")) \
        == "R1-middle"
    assert rule(key("Jacory Croskey-Merritt"),
                key("Jacory Merritt")) == "R1-middle"
    assert rule(key("Cam Ward"), key("Cameron Ward")) == "R2-prefix"
    assert rule(key("Ced Wilson"), key("Cedrick Wilson")) \
        == "R2-prefix"
    assert rule(key("Jhurrell Pressley"), key("Jhurell Pressley")) \
        == "R3-edit1"
    assert rule(key("Bisi Johnson"), key("Olabisi Johnson")) \
        == "R4-suffix"
    assert rule(key("Mike Thomas"), key("Michael Thomas")) \
        == "R5-diminutive"
    assert rule(key("Marcus Rosemy-Jacksaint"),
                key("Marcus Rosemy")) == "SUBSET-surname-part"
    assert rule(key("Phillip Walker"), key("P.J. Walker")) is None
    assert rule(key("DJ Pumphrey"), key("Donnel Pumphrey")) is None
    assert rule(key("Josh Allen"), key("Josh Rosen")) is None
    assert rule(key("Mike Thomas"), key("Mike Davis")) is None
