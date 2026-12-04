"""Tests for the hardened mock-board matcher (2026-12-04).

The census behind this file (production, class of 2027): of 59
below-board prospects, 55 are genuinely absent from every stored
board - but 4 (Beau Brungard, Jordan Cooke, Marquis Willis, Pat
McQuaide) sit on Stick to the Model with the literal position
"NA", invisible to latest_market's skill filter (the read-path
tests live in test_draft_board_snapshots.py). These tests pin the
matcher half: the canonical match_key (accent folding), the
alias-aware school_key, and the December-standard namesake guard.
Name pairs below are the real forms from the stored snapshots.
"""

import re

import pytest

from data_building.rookie_pipeline import draft_board_snapshots as B
from data_building.rookie_pipeline import market_blend as MB


def _idx(market):
    return MB._MarketIndex(market)


def _row(name, school, pos, rank):
    return {"player_name": name, "school": school, "position": pos,
            "board_rank": rank}


class TestKeys:
    def test_match_key_folds_accents_player_key_deletes_them(self):
        # The defect class: player_key deletes the accented letter,
        # so the two spellings of one player key differently.
        assert B.player_key("Audric Estimé") != B.player_key(
            "Audric Estime")
        assert B.match_key("Audric Estimé") == B.match_key(
            "Audric Estime") == "audricestime"

    def test_match_key_unifies_punctuation_and_suffixes(self):
        assert B.match_key("Demond Williams Jr.") == B.match_key(
            "Demond Williams Jr") == "demondwilliams"
        assert B.match_key("J'Koby Williams") == B.match_key(
            "JKoby Williams")
        assert B.match_key("Ryan Coleman-Williams") == B.match_key(
            "Ryan Coleman Williams")
        assert B.match_key("K C Concepcion") == B.match_key(
            "KC Concepcion")

    def test_school_key_aliases(self):
        assert B.school_key("Louisiana State") == B.school_key(
            "LSU") == "lsu"
        assert B.school_key("Mississippi") == B.school_key(
            "Ole Miss") == "ole miss"
        assert B.school_key("Miami (FL)") == "miami"
        assert B.school_key("North Carolina State") == B.school_key(
            "NC State")

    def test_school_key_placeholders_are_unknown(self):
        for s in ("NA", "Transfer", "Unaffiliated", "", None):
            assert B.school_key(s) == ""


class TestAccentFold:
    def test_board_accented_prospect_plain(self):
        idx = _idx({"audricestim": {"sticktothemodel": _row(
            "Audric Estimé", "Notre Dame", "RB", 120)}})
        hit = idx.lookup({"name": "Audric Estime",
                          "school": "Notre Dame", "position": "RB"})
        assert hit["sticktothemodel"]["board_rank"] == 120

    def test_board_plain_prospect_accented(self):
        idx = _idx({"audricestime": {"sticktothemodel": _row(
            "Audric Estime", "Notre Dame", "RB", 120)}})
        hit = idx.lookup({"name": "Audric Estimé",
                          "school": "Notre Dame", "position": "RB"})
        assert hit["sticktothemodel"]["board_rank"] == 120


class TestNameForms:
    def test_apostrophe_form(self):
        idx = _idx({"jkobywilliams": {"drafttek": _row(
            "J'Koby Williams", "Texas Tech", "RB", 210)}})
        hit = idx.lookup({"name": "JKoby Williams",
                          "school": "Texas Tech", "position": "RB"})
        assert hit["drafttek"]["board_rank"] == 210

    def test_alias_school_loose_with_nickname(self):
        # First names differ (loose territory) AND the schools are
        # the same school in two dialects: the old loose key
        # ("louisianast" vs "lsu") missed this outright.
        idx = _idx({"nicholascarr": {"sticktothemodel": _row(
            "Nicholas Carr", "Louisiana State", "QB", 150)}})
        hit = idx.lookup({"name": "Nick Carr", "school": "LSU",
                          "position": "QB"})
        assert hit["sticktothemodel"]["board_rank"] == 150

    def test_hyphenated_surname_loose_split_vs_squash(self):
        idx = _idx({"lynnwycheel": {"sticktothemodel": _row(
            "Lynn Wyche-El", "Youngstown State", "WR", 300)}})
        hit = idx.lookup({"name": "Lynne Wycheel",
                          "school": "Youngstown State",
                          "position": "WR"})
        assert hit["sticktothemodel"]["board_rank"] == 300


class TestUnassignedRows:
    def test_na_row_matches_by_exact_name(self):
        # The census four's shape: no position, no school - the
        # exact name is the only evidence, and under the December
        # standard a single uncontradicted candidate is a match.
        idx = _idx({"beaubrungard": {"sticktothemodel": _row(
            "Beau Brungard", "NA", "NA", 560)}})
        hit = idx.lookup({"name": "Beau Brungard",
                          "school": "Youngstown State",
                          "position": "QB"})
        assert hit["sticktothemodel"]["board_rank"] == 560

    def test_placeholder_schools_do_not_contradict(self):
        idx = _idx({"brendansorsby": {"sticktothemodel": _row(
            "Brendan Sorsby", "Unaffiliated", "QB", 113)}})
        hit = idx.lookup({"name": "Brendan Sorsby",
                          "school": "Texas Tech", "position": "QB"})
        assert hit["sticktothemodel"]["board_rank"] == 113


class TestNamesakeGuard:
    def test_double_contradiction_is_refused(self):
        # Same name, different school AND different position: the
        # namesake signature. The old index matched the bare name.
        idx = _idx({"jordanellis": {"sticktothemodel": _row(
            "Jordan Ellis", "Texas", "WR", 90)}})
        assert idx.lookup({"name": "Jordan Ellis",
                           "school": "Georgia", "position": "RB"}) == {}

    def test_school_only_contradiction_still_matches(self):
        # A transfer or a stale school on one side: one contradiction
        # is not the namesake signature (the December rule).
        idx = _idx({"jordanellis": {"sticktothemodel": _row(
            "Jordan Ellis", "Texas", "WR", 90)}})
        hit = idx.lookup({"name": "Jordan Ellis",
                          "school": "Georgia", "position": "WR"})
        assert hit["sticktothemodel"]["board_rank"] == 90

    def test_folded_key_collision_picks_the_corroborated_identity(self):
        # Two different players whose names fold to one match_key
        # ("José Hart" stored as joshart, "Jose Hart" as josehart):
        # the school decides, never the bare name.
        market = {
            "joshart": {"sticktothemodel": _row(
                "José Hart", "Alabama", "WR", 50)},
            "josehart": {"drafttek": _row(
                "Jose Hart", "Clemson", "TE", 200)},
        }
        idx = _idx(market)
        hit = idx.lookup({"name": "Jose Hart", "school": "Clemson",
                          "position": "TE"})
        assert hit["drafttek"]["board_rank"] == 200
        hit = idx.lookup({"name": "Jose Hart", "school": "Alabama",
                          "position": "WR"})
        assert hit["sticktothemodel"]["board_rank"] == 50
        # Neither identity: no match, not a coin flip.
        assert idx.lookup({"name": "Jose Hart", "school": "Georgia",
                           "position": "QB"}) == {}


# ── No-regression property over real stored-snapshot rows ─────────
#
# The fixture is built from the production census of 2026-12-04:
# twelve real matched players, their real board rows (the per-source
# value is the one market_pick consumed) and their real blended
# picks. The reference index below is the pre-hardening matcher,
# copied verbatim; on all-classified rows the hardened matcher must
# return the identical pick for every one of them.

class _OldIndex:
    """The pre-2026-12-04 _MarketIndex, verbatim, as reference."""

    def __init__(self, market):
        self.exact = market
        self.loose = {}
        for key, by_src in market.items():
            for row in by_src.values():
                k = self._loose(row.get("player_name"),
                                row.get("school"), row.get("position"))
                if k and key not in self.loose.setdefault(k, []):
                    self.loose[k].append(key)
        self._pk = B.player_key

    @staticmethod
    def _school(s):
        s = (s or "").lower().replace("state", "st")
        return re.sub(r"[^a-z]", "", s)

    def _loose(self, name, school, pos):
        parts = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "",
                       (name or "").lower()).split()
        if not parts or not school:
            return None
        last = re.sub(r"[^a-z]", "", parts[-1])
        return (last, self._school(school), (pos or "").upper())

    def lookup(self, prospect):
        hit = self.exact.get(self._pk(prospect.get("name") or ""))
        if hit:
            return hit
        k = self._loose(prospect.get("name"), prospect.get("school"),
                        prospect.get("position"))
        keys = self.loose.get(k) if k else None
        if keys and len(keys) == 1:
            return self.exact[keys[0]]
        return {}


_REAL = {
    'Ahmad Hardy': {'position': 'RB', 'school': 'Missouri',
                    'pick': 97.6, 'rows': {
        'drafttek': ('Ahmad Hardy', 'Missouri', 'RB', 89.0),
        'pfn_board': ('Ahmad Hardy', 'Missouri', 'RB', 160.8),
        'sticktothemodel': ('Ahmad Hardy', 'Missouri', 'RB', 65.0)}},
    'Anthony Evans III': {'position': 'WR',
                          'school': 'Mississippi State',
                          'pick': 183.5, 'rows': {
        'drafttek': ('Anthony Evans III', 'Mississippi State', 'WR',
                     187.0),
        'sticktothemodel': ('Anthony Evans III', 'Mississippi State',
                            'WR', 180.0)}},
    'Antwan Raymond': {'position': 'RB', 'school': 'Rutgers',
                       'pick': 213.3, 'rows': {
        'drafttek': ('Antwan Raymond', 'Rutgers', 'RB', 254.0),
        'pfn_board': ('Antwan Raymond', 'Rutgers', 'RB', 186.3),
        'sticktothemodel': ('Antwan Raymond', 'Rutgers', 'RB', 205.0)}},
    'Arch Manning': {'position': 'QB', 'school': 'Texas',
                     'pick': 12.2, 'rows': {
        'pfn_board': ('Arch Manning', 'Texas', 'QB', 30.0),
        'pfn_consensus': ('Arch Manning', 'Texas', 'QB', 4.3),
        'sticktothemodel': ('Arch Manning', 'Texas', 'QB', 14.0)}},
    'Benjamin Brahmer': {'position': 'TE', 'school': 'Penn State',
                         'pick': 185.8, 'rows': {
        'drafttek': ('Benjamin Brahmer', 'Penn State', 'TE', 152.0),
        'pfn_board': ('Benjamin Brahmer', 'Penn State', 'TE', 170.1),
        'sticktothemodel': ('Benjamin Brahmer', 'Penn State', 'TE',
                            248.0)}},
    'Brendan Sorsby': {'position': 'QB', 'school': 'Texas Tech',
                       'pick': 124.8, 'rows': {
        'drafttek': ('Brendan Sorsby', 'Transfer', 'QB', 130.0),
        'pfn_board': ('Brendan Sorsby', 'Texas Tech', 'QB', 132.2),
        'sticktothemodel': ('Brendan Sorsby', 'Unaffiliated', 'QB',
                            113.0)}},
    'Brett Norfleet': {'position': 'TE', 'school': 'Missouri',
                       'pick': 313.4, 'rows': {
        'drafttek': ('Brett Norfleet', 'Missouri', 'TE', 287.0),
        'pfn_board': ('Brett Norfleet', 'Missouri', 'TE', 207.0),
        'sticktothemodel': ('Brett Norfleet', 'Missouri', 'TE',
                            518.0)}},
    'Bryant Wesco': {'position': 'WR', 'school': 'Clemson',
                     'pick': 100.4, 'rows': {
        'drafttek': ('Bryant Wesco Jr.', 'Clemson', 'WR', 84.0),
        'pfn_board': ('Bryant Wesco Jr.', 'Clemson', 'WR', 132.2),
        'sticktothemodel': ('Bryant Wesco Jr', 'Clemson', 'WR',
                            91.0)}},
    'Cam Coleman': {'position': 'WR', 'school': 'Texas',
                    'pick': 21.4, 'rows': {
        'drafttek': ('Cam Coleman', 'Texas', 'WR', 38.0),
        'pfn_board': ('Cam Coleman', 'Texas', 'WR', 28.3),
        'pfn_consensus': ('Cam Coleman', 'Texas', 'WR', 11.4),
        'sticktothemodel': ('Cam Coleman', 'Texas', 'WR', 17.0)}},
    'Cam Cook': {'position': 'RB', 'school': 'West Virginia',
                 'pick': 239.7, 'rows': {
        'drafttek': ('Cam Cook', 'West Virginia', 'RB', 262.0),
        'pfn_board': ('Cam Cook', 'West Virginia', 'RB', 216.3),
        'sticktothemodel': ('Cam Cook', 'West Virginia', 'RB',
                            243.0)}},
    'Cayden Lee': {'position': 'WR', 'school': 'Missouri',
                   'pick': 252.4, 'rows': {
        'drafttek': ('Cayden Lee', 'Missouri', 'WR', 219.0),
        'sticktothemodel': ('Cayden Lee', 'Missouri', 'WR', 291.0)}},
    'Charlie Becker': {'position': 'WR', 'school': 'Indiana',
                       'pick': 7.9, 'rows': {
        'drafttek': ('Charlie Becker', 'Indiana', 'WR', 5.0),
        'pfn_board': ('Charlie Becker', 'Indiana', 'WR', 10.2),
        'pfn_consensus': ('Charlie Becker', 'Indiana', 'WR', 15.0),
        'sticktothemodel': ('Charlie Becker', 'Indiana', 'WR', 5.0)}},
}


def _real_market():
    market = {}
    for name, spec in _REAL.items():
        by_src = {}
        for src, (pname, school, pos, value) in spec["rows"].items():
            by_src[src] = {"player_name": pname, "school": school,
                           "position": pos, "board_rank": value}
        market[B.player_key(name)] = by_src
    return market


def test_no_regression_over_real_stored_rows():
    market = _real_market()
    old, new = _OldIndex(market), _idx(market)
    for name, spec in _REAL.items():
        prospect = {"name": name, "position": spec["position"],
                    "school": spec["school"]}
        for idx in (old, new):
            mp = MB.market_pick(idx.lookup(prospect))
            assert mp is not None, (name, idx)
            assert mp["pick"] == pytest.approx(spec["pick"],
                                               abs=0.051), name
