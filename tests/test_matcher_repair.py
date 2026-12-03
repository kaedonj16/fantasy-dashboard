"""
Matcher repair: the fetch/join defects behind the empty prospect files
(matcher-repair scope, 2026-11-29).

Four mechanisms, each proven here on a fake CFBD transport (no network,
no DB - same fixture pattern as test_derive_games_played.py):

- CFBD files a large slice of early-2010s skill players with position
  "?" (and fullbacks as "FB"); fetch_cfbd_college_stats dropped every
  such row, so those players graded on empty files. "?" rows now go to
  a secondary index and attach only under the identity standard
  (name + team + window + skill position); FB rows attach as RB.
- The backtest harness kept its own name normalizer that DELETED
  hyphens where ingestion turns them into spaces, stranding every
  hyphenated player's seasons at the harness join. The harness now
  delegates to ingestion.normalize_name and joins the CFBD result
  through canonical_prospect_key, like every other consumer.
- CFBD_NAME_MAPPINGS gains the verified diminutive/legal-name pairs
  (Trubisky / Dell / Atwell) and the December 2026 name-variant pairs
  (Pacheco / Thompson / Irving), and normalize_name folds diacritics
  instead of deleting them (Estimé).
- An FCS season whose games_played covers an implausibly small share
  of the team's games is flagged partial_coverage at fetch time
  instead of being silently stored as a complete season.
"""

import os
import sys

import pytest

pytest.importorskip("pandas")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import backtest_prospect_model as bt  # noqa: E402
from data_building.rookie_pipeline import ingestion as ing  # noqa: E402


# ─────────────────────────────────────────────────────────────────────
# Normalizer parity + diacritics
# ─────────────────────────────────────────────────────────────────────

class TestNormalizerParity:
    @pytest.mark.parametrize("name", [
        "JuJu Smith-Schuster",
        "Clyde Edwards-Helaire",
        "Amon-Ra St. Brown",
        "Jaxon Smith-Njigba",
        "Wan'Dale Robinson",
        "Travis Etienne Jr.",
        "Audric Estimé",
        "K.C. Concepcion",
        "Ryan Coleman-Williams",
    ])
    def test_harness_normalizer_is_ingestion_normalizer(self, name):
        assert bt._normalize_name(name) == ing.normalize_name(name)

    @pytest.mark.parametrize("name,expected", [
        ("JuJu Smith-Schuster", "juju smith schuster"),
        ("Clyde Edwards-Helaire", "clyde edwards helaire"),
        ("Amon-Ra St. Brown", "amon ra st brown"),
        ("Jaxon Smith-Njigba", "jaxon smith njigba"),
    ])
    def test_hyphens_become_spaces(self, name, expected):
        assert bt._normalize_name(name) == expected
        assert ing.canonical_prospect_key(name) == expected

    def test_diacritic_folds_instead_of_deleting(self):
        # CFBD files him without the accent; the accented spelling must
        # land on the same key, letter intact.
        assert ing.normalize_name("Audric Estimé") == "audric estime"
        assert ing.normalize_name("Audric Estime") == "audric estime"


class TestNameMappings:
    @pytest.mark.parametrize("cfbd_name,listing_name", [
        ("Mitch Trubisky", "Mitchell Trubisky"),
        ("Nathaniel Dell", "Tank Dell"),
        ("Chatarius Atwell", "Tutu Atwell"),
        # December 2026 matcher backfill: CFBD carries these players
        # ONLY under a misspelling / legal middle name / birth name.
        ("Isaih Pacheco", "Isiah Pacheco"),
        ("Skylar John Thompson", "Skylar Thompson"),
        ("Mar'Keise Irving", "Bucky Irving"),
        # December 2026 targets-sweep name-form residuals: the CFBD
        # roster/box form carries a suffix, punctuated initials, an
        # apostrophe or a hyphen that the stored player_id slug
        # strips; each pair verified against the cached payloads and
        # the player's own composed targets/coverage.
        ("Bryant Wesco Jr.", "Bryant Wesco"),
        ("T.J. Moore", "TJ Moore"),
        ("Trey'Dez Green", "Trey'Dez Green"),
        ("Lynn Wyche-El", "Lynn Wyche-El"),
        ("Que'Sean Brown", "Que'Sean Brown"),
        ("Emmanuel Henderson Jr.", "Emmanuel Henderson Jr."),
        ("Kevin Coleman Jr.", "Kevin Coleman Jr."),
        ("Chris Hilton Jr.", "Chris Hilton Jr."),
        ("Dae'Quan Wright", "Dae'Quan Wright"),
        ("De'Zhaun Stribling", "De'Zhaun Stribling"),
        ("E.J. Williams Jr.", "E.J. Williams Jr."),
        ("Omar Cooper Jr.", "Omar Cooper Jr."),
        ("Ja'Kobi Lane", "Ja'Kobi Lane"),
        # Miami's box-score payloads file him "C.J. Daniels" while
        # its roster payload and every listing use "CJ Daniels".
        ("C.J. Daniels", "CJ Daniels"),
    ])
    def test_verified_pairs_share_a_key(self, cfbd_name, listing_name):
        assert (ing.canonical_prospect_key(cfbd_name)
                == ing.canonical_prospect_key(listing_name))


# ─────────────────────────────────────────────────────────────────────
# Fake CFBD transport (same pattern as test_derive_games_played.py)
# ─────────────────────────────────────────────────────────────────────

_DRAFT_YEAR = 2024  # stats years 2023..2020; GP years 2023..2021

_TEAM_ROWS = []
for _team in ("State U", "Other U", "Eastern Washington", "Georgia"):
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
    # Unknown-position feature back (the Chubb shape).
    rows += _rows("Test Back", 201, "?", "State U", "rushing",
                  (("CAR", 219), ("YDS", 1547), ("TD", 14)))
    # Fullback filed as FB (the Hicks shape).
    rows += _rows("Test Fullback", 202, "FB", "State U", "rushing",
                  (("CAR", 40), ("YDS", 160), ("TD", 3)))
    # A known non-skill position: still dropped.
    rows += _rows("Test Corner", 203, "DB", "State U", "receiving",
                  (("REC", 5), ("YDS", 60), ("TD", 0)))
    # Fragment-gate players: an FCS receiver with a 1-game GP line, his
    # full-season teammate, and an FBS receiver with the same 1-game
    # GP line (real short season - must NOT be flagged).
    rows += _rows("Frag Receiver", 204, "WR", "Eastern Washington",
                  "receiving", (("REC", 80), ("YDS", 1200), ("TD", 10)))
    rows += _rows("Team Mate", 205, "WR", "Eastern Washington",
                  "receiving", (("REC", 40), ("YDS", 500), ("TD", 4)))
    rows += _rows("Fbs Receiver", 206, "WR", "Georgia",
                  "receiving", (("REC", 60), ("YDS", 900), ("TD", 8)))
    rows += _rows("Fbs Mate", 207, "WR", "Georgia",
                  "receiving", (("REC", 50), ("YDS", 700), ("TD", 6)))
    return rows


def _game(game_id, names):
    return {"id": game_id, "teams": [{"categories": [
        {"name": "receiving",
         "types": [{"athletes": [{"name": n} for n in names]}]}]}]}


@pytest.fixture()
def cfbd_env(monkeypatch):
    """Fake CFBD transport + empty DB state for fetch_cfbd_college_stats."""

    def fake_cfbd_get(path, params=None, retries=5):
        params = params or {}
        if path == "/stats/season":
            return list(_TEAM_ROWS)
        if path == "/stats/player/season":
            return _player_rows()
        if path == "/games/players":
            if params.get("year") != 2023 or params.get("week", 99) > 12:
                return []
            names = ["Team Mate", "Fbs Mate"]
            if params["week"] == 1:
                names += ["Frag Receiver", "Fbs Receiver"]
            return [_game(9000 + params["week"], names)]
        return []  # /ppa/players/season and anything else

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


# ─────────────────────────────────────────────────────────────────────
# Unknown-position ("?") gated attach + FB mapping
# ─────────────────────────────────────────────────────────────────────

class TestUnknownPositionAttach:
    def test_attaches_under_the_standard(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Test Back", "school": "State U", "position": "RB"},
        ])
        seasons = _seasons(result, "Test Back")
        assert seasons, "verified '?' rows must attach"
        s2023 = next(s for s in seasons if s["season"] == 2023)
        assert s2023["rush_attempts"] == 219
        assert s2023["rush_yards"] == 1547
        assert s2023["rush_tds"] == 14
        # Attached with the prospect's known position, so the dominator
        # prices on the scrimmage basis like any RB season.
        assert s2023["dominator_rating"] is not None

    def test_refused_without_prospect_context(self, cfbd_env):
        result = _fetch(cfbd_env)
        assert _seasons(result, "Test Back") == []

    def test_refused_on_school_mismatch(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Test Back", "school": "Other U", "position": "RB"},
        ])
        assert _seasons(result, "Test Back") == []

    def test_refused_for_non_skill_prospect(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Test Back", "school": "State U", "position": "DB"},
        ])
        assert _seasons(result, "Test Back") == []

    def test_refused_when_prospect_absent(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Someone Else", "school": "State U",
             "position": "RB"},
        ])
        assert _seasons(result, "Test Back") == []

    def test_attaches_at_documented_transfer_school(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Test Back", "school": "Other U", "position": "RB",
             "transfer_history": ["State U", "Other U"]},
        ])
        assert _seasons(result, "Test Back"), \
            "rows at a documented transfer school must attach"

    def test_fb_rows_attach_as_rb_without_gating(self, cfbd_env):
        result = _fetch(cfbd_env)
        seasons = _seasons(result, "Test Fullback")
        assert seasons, "FB rows must reach the index as RB"
        s2023 = next(s for s in seasons if s["season"] == 2023)
        assert s2023["rush_attempts"] == 40

    def test_known_non_skill_rows_still_dropped(self, cfbd_env):
        result = _fetch(cfbd_env, prospects=[
            {"name": "Test Corner", "school": "State U",
             "position": "DB"},
        ])
        assert _seasons(result, "Test Corner") == []


class TestSportradarSeedFilter:
    def test_fb_prospect_seeds_as_rb(self):
        raw = {"name": "Test Fullback", "position": "FB",
               "team_name": "State U",
               "conference": {"name": "SEC", "alias": "SEC"},
               "height": 72, "weight": 240, "experience": "SR",
               "birth_place": "Town, ST, USA"}
        parsed = ing._parse_sportradar_prospect(raw, 2026)
        assert parsed is not None
        assert parsed["position"] == "RB"

    def test_non_skill_prospect_still_filtered(self):
        raw = {"name": "Test Corner", "position": "DB",
               "team_name": "State U",
               "conference": {"name": "SEC", "alias": "SEC"}}
        assert ing._parse_sportradar_prospect(raw, 2026) is None


# ─────────────────────────────────────────────────────────────────────
# Fragment coverage gate
# ─────────────────────────────────────────────────────────────────────

class TestFragmentCoverageGate:
    def test_fcs_fragment_flagged_fbs_short_season_not(self, cfbd_env):
        result = _fetch(cfbd_env, fetch_games_played=True)

        frag = next(s for s in _seasons(result, "Frag Receiver")
                    if s["season"] == 2023)
        assert frag["games_played"] == 1
        assert frag.get("partial_coverage") is True

        mate = next(s for s in _seasons(result, "Team Mate")
                    if s["season"] == 2023)
        assert mate["games_played"] == 12
        assert not mate.get("partial_coverage")

        fbs = next(s for s in _seasons(result, "Fbs Receiver")
                   if s["season"] == 2023)
        assert fbs["games_played"] == 1
        assert not fbs.get("partial_coverage")

    def test_no_flag_without_games_played(self, cfbd_env):
        result = _fetch(cfbd_env)
        frag = next(s for s in _seasons(result, "Frag Receiver")
                    if s["season"] == 2023)
        assert frag["games_played"] is None
        assert not frag.get("partial_coverage")


# ─────────────────────────────────────────────────────────────────────
# Backtest loader: canonical join + prospects forwarding
# ─────────────────────────────────────────────────────────────────────

class TestBacktestLoaderJoin:
    def _capture(self, monkeypatch, raw):
        calls = []

        def fake_fetch(draft_year, **kwargs):
            calls.append(kwargs)
            return raw

        monkeypatch.setattr(bt, "fetch_cfbd_college_stats", fake_fetch)
        return calls

    def test_alias_and_hyphen_keys_join(self, monkeypatch):
        season = {"season": 2015, "games_played": 13}
        raw = {
            ing.canonical_prospect_key("Mitch Trubisky"): [season],
            ing.canonical_prospect_key("JuJu Smith-Schuster"): [season],
        }
        calls = self._capture(monkeypatch, raw)
        draft_class = [
            {"gsis_id": "g1", "name": "Mitchell Trubisky",
             "college": "North Carolina", "position": "QB"},
            {"gsis_id": "g2", "name": "JuJu Smith-Schuster",
             "college": "USC", "position": "WR"},
        ]
        out = bt._load_cfbd_college_stats(2017, draft_class)
        assert out == {"g1": [season], "g2": [season]}
        # The class is forwarded as prospect context so the fetch can
        # gate unknown-position rows against it.
        assert calls[0]["prospects"] == [
            {"name": "Mitchell Trubisky", "school": "North Carolina",
             "position": "QB"},
            {"name": "JuJu Smith-Schuster", "school": "USC",
             "position": "WR"},
        ]
