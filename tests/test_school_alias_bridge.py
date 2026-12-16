"""
School-alias bridge for the Stage 2 attendance guard (2026-12-16).

The guard (test_stage2_school_attendance_guard.py) compares CFBD
team spellings against the prospect's documented schools through
_team_key. In the archive rebuild path the prospect school strings
come from nflverse, which lists formal names ("Southern
California", "Texas Christian", "Brigham Young") where CFBD files
short forms ("USC", "TCU", "BYU"). Before this bridge the guard
stripped ~30 archive players' ENTIRE files on the spelling gap
alone (Cody Kessler, Trevone Boykin, Josh Doctson, Tyler Ervin,
Mitch Mathews among them) and the 2016 class failed its regrade
gate on exactly that movement.

The pairs in _SCHOOL_KEY_ALIASES were derived from the 2026-12-16
census of the 2016-2025 rebuild inputs: each nflverse college
string against the CFBD team spellings on its drafted players'
stored season lines. Every pair equates two spellings of ONE
school. These tests pin:
- every admitted pair (both spellings key to the CFBD key);
- the separations that must NEVER merge (Miami FL vs Miami OH,
  New Mexico vs New Mexico State, Northwestern vs Northwestern
  State, Mississippi vs Mississippi State, Ohio vs Ohio State);
- the dict's structural safety (no chaining, no two schools
  sharing a key);
- guard behavior end to end on the fake transport: bridged
  players keep their files, and the repaired contamination cases
  (Joseph Williams, Jaxon Potter, Xavier Johnson, John Lovett)
  still filter - including the Marquis Bundy trap, where CFBD
  misfiles a New Mexico State athlete under "New Mexico" and the
  guard must keep rejecting his rows rather than bridge two
  different schools.
"""

import os
import sys

import pytest

pytest.importorskip("pandas")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from data_building.rookie_pipeline import ingestion as ing  # noqa: E402

# (nflverse formal spelling, CFBD spelling, shared key)
PAIRS = [
    ("Southern Mississippi", "Southern Miss", "southern miss"),
    ("Mississippi", "Ole Miss", "ole miss"),
    ("Louisiana State", "LSU", "lsu"),
    ("Texas Christian", "TCU", "tcu"),
    ("Southern California", "USC", "usc"),
    ("Brigham Young", "BYU", "byu"),
    ("North Carolina State", "NC State", "nc state"),
    ("Central Florida", "UCF", "ucf"),
    ("Southern Methodist", "SMU", "smu"),
    ("Alabama-Birmingham", "UAB", "uab"),
    ("Texas-San Antonio", "UTSA", "utsa"),
    ("Texas-El Paso", "UTEP", "utep"),
    ("Nevada-Las Vegas", "UNLV", "unlv"),
    ("Connecticut", "UConn", "uconn"),
    ("Tennessee-Martin", "UT Martin", "ut martin"),
    ("Louisiana-Monroe", "UL Monroe", "ul monroe"),
    ("Louisiana-Lafayette", "Louisiana", "louisiana"),
    ("Appalachian State", "App State", "app state"),
    ("Miami (Fla.)", "Miami", "miami"),
    ("Miami (Ohio)", "Miami (OH)", "miami oh"),
    ("Miami, O.", "Miami (OH)", "miami oh"),
    ("Northwestern State-Louisiana", "Northwestern State",
     "northwestern state"),
    ("Northwestern State, La.", "Northwestern State",
     "northwestern state"),
    ("North Carolina-Charlotte", "Charlotte", "charlotte"),
    ("Ohio U.", "Ohio", "ohio"),
    ("Southeast Missouri", "Southeast Missouri State",
     "southeast missouri state"),
    ("Monmouth (N.J.)", "Monmouth", "monmouth"),
    ("Monmouth, N.J.", "Monmouth", "monmouth"),
    ("Southeastern Louisiana", "SE Louisiana", "se louisiana"),
    ("Albany, N.Y.", "UAlbany", "ualbany"),
    ("Albany", "UAlbany", "ualbany"),
    ("Bowling Green State", "Bowling Green", "bowling green"),
    ("Nicholls State", "Nicholls", "nicholls"),
    ("Stephen F. Austin St.", "Stephen F. Austin",
     "stephen f austin"),
    ("Central Connecticut State", "Central Connecticut",
     "central connecticut"),
    ("Grambling State", "Grambling", "grambling"),
    ("Cal Poly-S.L.O.", "Cal Poly", "cal poly"),
    ("California-Davis", "UC Davis", "uc davis"),
    ("Sam Houston State", "Sam Houston", "sam houston"),
    ("Prairie View", "Prairie View A&M", "prairie view a and m"),
    ("Middle Tennessee State", "Middle Tennessee",
     "middle tennessee"),
    ("San Jose State", "San José State", "san jos state"),
    ("Hawaii", "Hawai'i", "hawai i"),
    ("Florida A&amp;M", "Florida A&M", "florida a and m"),
    ("William &amp; Mary", "William & Mary", "william and mary"),
]

# Different schools whose keys must stay apart.
DISTINCT = [
    ("Miami", "Miami (OH)"),
    ("New Mexico", "New Mexico State"),
    ("Northwestern", "Northwestern State"),
    ("Mississippi", "Mississippi State"),
    ("Ohio", "Ohio State"),
    ("USC", "South Carolina"),
    ("TCU", "Texas"),
    ("Louisiana", "Louisiana Tech"),
    ("Louisiana", "UL Monroe"),
    ("San Jose State", "San Diego State"),
    ("Charlotte", "North Carolina"),
    ("UTSA", "Texas State"),
    ("UAB", "Alabama"),
]


@pytest.mark.parametrize("formal,cfbd,key", PAIRS)
def test_alias_pair_keys_together(formal, cfbd, key):
    assert ing._team_key(formal) == key
    assert ing._team_key(cfbd) == key


@pytest.mark.parametrize("a,b", DISTINCT)
def test_distinct_schools_stay_distinct(a, b):
    assert ing._team_key(a) != ing._team_key(b)


def test_alias_map_structure_is_safe():
    aliases = ing._SCHOOL_KEY_ALIASES
    for k, v in aliases.items():
        assert k != v, f"self-alias {k!r}"
        assert v not in aliases, f"chained alias {k!r} -> {v!r}"
    # A CFBD key may be claimed by several formal spellings only
    # when they are the same school (the Miami (OH), UAlbany and
    # Northwestern State variant groups).
    from collections import defaultdict
    by_value = defaultdict(set)
    for k, v in aliases.items():
        by_value[v].add(k)
    multi = {v: ks for v, ks in by_value.items() if len(ks) > 1}
    assert multi == {
        "miami oh": {"miami o", "miami ohio"},
        "ualbany": {"albany", "albany n y"},
        "northwestern state": {"northwestern state louisiana",
                               "northwestern state la"},
    }


def test_prospect_school_keys_use_the_bridge():
    keys = ing._prospect_school_keys({"school": "Southern California"})
    assert keys == {"usc"}
    keys = ing._prospect_school_keys(
        {"school": "Texas Christian", "transfer_history": ["Wyoming"]})
    assert keys == {"tcu", "wyoming"}


# ── guard behavior on the fake transport ────────────────────────────

_DRAFT_YEAR = 2027

_TEAMS = ("USC", "South Carolina", "TCU", "Texas", "San José State",
          "Holy Cross", "Colorado", "Murray State", "Old Dominion",
          "Ohio State", "North Alabama", "Princeton", "Baylor",
          "New Mexico", "New Mexico State")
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
    # Kessler shape: USC's QB, plus a same-name trap at South
    # Carolina (a different school whose name contains USC's).
    rows += _rows("Cody Kessler", 201, "QB", "USC", "passing",
                  (("ATT", 400), ("YDS", 3800), ("TD", 39)))
    rows += _rows("Cody Kessler", 202, "QB", "South Carolina", "passing",
                  (("ATT", 100), ("YDS", 900), ("TD", 5)))
    # Doctson shape: TCU's receiver, plus a same-name trap at Texas.
    rows += _rows("Josh Doctson", 203, "WR", "TCU", "receiving",
                  (("REC", 79), ("YDS", 1327), ("TD", 14)))
    rows += _rows("Josh Doctson", 204, "WR", "Texas", "receiving",
                  (("REC", 10), ("YDS", 100), ("TD", 1)))
    # Ervin shape: the accented CFBD spelling.
    rows += _rows("Tyler Ervin", 205, "RB", "San José State", "rushing",
                  (("CAR", 200), ("YDS", 1600), ("TD", 13)))
    # The Williams pair (repaired contamination, Dec 2026).
    rows += _rows("Joseph Williams", 206, "RB", "Holy Cross", "rushing",
                  (("CAR", 191), ("YDS", 1120), ("TD", 8)))
    rows += _rows("Joseph Williams", 207, "WR", "Colorado", "receiving",
                  (("REC", 71), ("YDS", 1081), ("TD", 8)))
    # The Potter pair: a Murray State receiver and an ODU passer.
    rows += _rows("Jaxon Potter", 208, "WR", "Murray State", "receiving",
                  (("REC", 62), ("YDS", 871), ("TD", 4)))
    rows += _rows("Jaxon Potter", 209, "QB", "Old Dominion", "passing",
                  (("ATT", 300), ("YDS", 2400), ("TD", 18)))
    # The Xavier Johnson pair: Ohio State and North Alabama.
    rows += _rows("Xavier Johnson", 210, "WR", "Ohio State", "receiving",
                  (("REC", 26), ("YDS", 329), ("TD", 0)))
    rows += _rows("Xavier Johnson", 211, "WR", "North Alabama",
                  "receiving", (("REC", 40), ("YDS", 500), ("TD", 3)))
    # The Lovett pair: a Princeton QB and a Baylor back, one name.
    rows += _rows("John Lovett", 212, "RB", "Baylor", "rushing",
                  (("CAR", 120), ("YDS", 700), ("TD", 6)))
    # The Bundy trap: CFBD misfiles the NMSU receiver under the
    # OTHER New Mexico school. No alias may rescue these rows.
    rows += _rows("Marquis Bundy", 213, "WR", "New Mexico", "receiving",
                  (("REC", 19), ("YDS", 261), ("TD", 2)))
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


class TestBridgedPlayersKeepTheirFiles:
    def test_kessler_usc_attaches_south_carolina_rejected(
            self, cfbd_env, capsys):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Cody Kessler", "school": "Southern California",
             "position": "QB"},
        ])
        seasons = _seasons(result, "Cody Kessler")
        assert seasons, "the bridged USC file must survive"
        for s in seasons:
            assert s["team"] == "USC"
            assert s["pass_yards"] == 3800
        assert "South Carolina" in capsys.readouterr().out

    def test_doctson_tcu_attaches_texas_rejected(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Josh Doctson", "school": "Texas Christian",
             "position": "WR"},
        ])
        seasons = _seasons(result, "Josh Doctson")
        assert seasons
        for s in seasons:
            assert s["team"] == "TCU"
            assert s["receptions"] == 79
            assert s["receiving_yards"] == 1327

    def test_ervin_accented_spelling_attaches(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Tyler Ervin", "school": "San Jose State",
             "position": "RB"},
        ])
        seasons = _seasons(result, "Tyler Ervin")
        assert seasons
        for s in seasons:
            assert s["team"] == "San José State"
            assert s["rush_yards"] == 1600


class TestContaminationStillFilters:
    def test_williams_pair_still_separates(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Joseph Williams", "school": "Holy Cross",
             "position": "RB"},
        ])
        seasons = _seasons(result, "Joseph Williams")
        assert seasons
        for s in seasons:
            assert s["team"] == "Holy Cross"
            assert s["receptions"] == 0

    def test_potter_pair_still_separates(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Jaxon Potter", "school": "Murray State",
             "position": "WR"},
        ])
        seasons = _seasons(result, "Jaxon Potter")
        assert seasons
        for s in seasons:
            assert s["team"] == "Murray State"
            assert s["receptions"] == 62
            assert s["pass_attempts"] == 0

    def test_xavier_johnson_pair_still_separates(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Xavier Johnson", "school": "Ohio State",
             "position": "WR"},
            {"name": "Xavier Johnson", "school": "North Alabama",
             "position": "WR"},
        ])
        # Both prospects share one name key in the fetch result; the
        # guard keeps the union of the two men's attended schools,
        # which here is exactly their own two schools - and nothing
        # else in the index carries the name, so the merged seasons
        # are the pair's own rows only (the pipeline's existing
        # same-name fold, unchanged by the bridge).
        seasons = _seasons(result, "Xavier Johnson")
        assert seasons
        teams = {s["team"] for s in seasons}
        assert teams <= {"Ohio State", "North Alabama"}

    def test_lovett_qb_gets_none_of_the_backs_rows(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "John Lovett", "school": "Princeton",
             "position": "QB"},
        ])
        # The only Lovett rows in the index are the Baylor back's;
        # for the Princeton QB they are all rejected, so he derives
        # no seasons at all rather than grading on another man's.
        assert _seasons(result, "John Lovett") == []

    def test_bundy_trap_new_mexico_is_not_new_mexico_state(
            self, cfbd_env, capsys):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Marquis Bundy", "school": "New Mexico State",
             "position": "WR"},
        ])
        assert _seasons(result, "Marquis Bundy") == []
        assert "New Mexico" in capsys.readouterr().out
