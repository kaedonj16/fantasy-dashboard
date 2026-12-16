"""Value categories (monthly snapshot classification, formula_v7 port).

The reproduction tests run the production classifier
(dashboard_services.value_categories) against the Dec 11 2026 snapshot
inputs the prototype validated on — the 264-player feature rows from
results_v2.6 (slimmed to the fields the classifier reads) plus the
Superflex values walked out of the league-players payload snapshot —
and assert it reproduces insulation_v9 exactly, all 264 players keyed
by name+position (the two Antonio Williamses, RB and WR, are distinct
keys), and picks_categories for all 42 picks.

The cross-positional rank is BEST-OF, not a blend (Kaedon ruling):
the better of the player's 1QB and SF overall ranks, so a player who
is super valuable in Superflex is still a valuable asset in 1QB.
Under best-of, Caleb Williams and Brock Purdy are Blue Chip and
C.J. Stroud and Jordan Love are Centerpiece.

Pick rules under test: a pick's category comes from the expected
rookie at the slot; when the expected player is in the classified
pool the pick inherits HIS category (the Jeremiah Smith tie), and
until then the slot mapping is the fallback (2027 early 1st = the
Blue Chip Smith placeholder).

The loader tests pin the fail-closed contract: no snapshot (or any
read error) returns {}, and the Rankings page hides the By Category
view on {} rather than painting an empty classification as real.
"""
import json
import os

import pytest

from dashboard_services import value_categories as vc

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures",
                        "value_categories")


def _load(name):
    with open(os.path.join(FIXTURES, name)) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def classified():
    rows = _load("rows_fixture.json")
    sf = _load("sf_fixture.json")
    for r in rows:
        r["value_sf"] = sf.get(f"{r['name']}|{r['position']}")
    return vc.compute_player_categories(rows, season_key="2026")


def test_reproduces_insulation_v9_for_all_264_players(classified):
    expected = _load("expected_categories.json")
    got = {f"{p['name']}|{p['position']}": p["category"]
           for p in classified}
    assert len(classified) == 264
    assert len(got) == 264  # name+position keys are unique (2x Williams)
    mismatches = {k: (expected.get(k), got.get(k))
                  for k in expected if expected[k] != got.get(k)}
    assert not mismatches, mismatches
    assert set(got) == set(expected)


def test_category_counts_match_the_settled_snapshot(classified):
    from collections import Counter
    counts = Counter(p["category"] for p in classified)
    assert counts == {
        "Blue Chip": 13, "Centerpiece": 29, "On the Rise": 12,
        "Next Wave": 24, "Locked-In Starter": 23, "Final Window": 8,
        "Fading Star": 5, "Fading Asset": 19, "Reliable Depth": 42,
        "Next Man Up": 7, "Stash": 25, "Roster Fringe": 57,
    }
    assert set(counts) == set(vc.CATEGORY_ORDER)


def test_best_of_rank_lands_the_superflex_qbs(classified):
    got = {p["name"]: p["category"] for p in classified}
    # Priced as top assets by their SF rank under best-of (their 1QB
    # ranks alone would leave them a tier lower under a 50/50 blend).
    assert got["Caleb Williams"] == "Blue Chip"
    assert got["Brock Purdy"] == "Blue Chip"
    assert got["C.J. Stroud"] == "Centerpiece"
    assert got["Jordan Love"] == "Centerpiece"


def test_reproduces_pick_categories_for_all_42_picks(classified):
    by_name = {p["name"]: p["category"] for p in classified}
    picks = vc.compute_pick_categories(_load("picks_fixture.json"), by_name)
    expected = _load("expected_pick_categories.json")
    got = {p["name"]: p["category"] for p in picks}
    assert len(picks) == 42
    assert got == expected


def test_pick_inherits_expected_players_category_once_he_is_classified():
    picks = [{"id": "2027_1_early", "name": "2027 1st (Early)",
              "value": 320.8, "sf_value": 320.8}]
    # Smith not in the data yet: the Blue Chip placeholder holds.
    out = vc.compute_pick_categories(picks, {})
    assert out[0]["category"] == "Blue Chip"
    # Once Smith carries his own category, the pick ties to it.
    out = vc.compute_pick_categories(picks, {"Jeremiah Smith": "Centerpiece"})
    assert out[0]["category"] == "Centerpiece"


def test_pick_id_parsing_and_names():
    assert vc.parse_pick_id("2027_1_early") == (2027, 1, "Early")
    assert vc.parse_pick_id("2028_2_mid") == (2028, 2, "Mid")
    assert vc.parse_pick_id("2029_3_late") == (2029, 3, "Late")
    assert vc.parse_pick_id("2027_1_01") == (2027, 1, "Early")
    assert vc.parse_pick_id("2027_1_07") == (2027, 1, "Mid")
    assert vc.parse_pick_id("2027_1_11") == (2027, 1, "Late")
    assert vc.parse_pick_id("not_a_pick") is None
    assert vc.pick_display_name("2027_1_early") == "2027 1st (Early)"
    assert vc.pick_display_name("2027_1_01") == "2027 1.01"
    assert vc.pick_id_from_name("2027 1st (Early)") == "2027_1_early"
    assert vc.pick_id_from_name("2027 1.01") == "2027_1_01"


# ------------------------------------------------------- storage / loader
class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        pass

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self._rows)

    def commit(self):
        pass


def _reset_cache():
    vc._CATEGORIES_CACHE["data"] = None
    vc._CATEGORIES_CACHE["ts"] = 0.0


def test_loader_fails_closed_when_the_db_is_unreachable(monkeypatch):
    import dashboard_services.db as db

    def _boom():
        raise RuntimeError("no db")

    monkeypatch.setattr(db, "get_conn", _boom)
    _reset_cache()
    assert vc.get_value_categories() == {}


def test_loader_returns_the_snapshot(monkeypatch):
    import datetime

    import dashboard_services.db as db

    rows = [
        {"asset_id": "9221", "category": "Blue Chip",
         "snapshot_date": datetime.date(2026, 12, 1)},
        {"asset_id": "2027_1_early", "category": "Blue Chip",
         "snapshot_date": datetime.date(2026, 12, 1)},
    ]
    monkeypatch.setattr(db, "get_conn", lambda: _FakeConn(rows))
    monkeypatch.setattr(vc, "init_value_categories_db", lambda: None)
    _reset_cache()
    snap = vc.get_value_categories()
    assert snap["snapshot_date"] == "2026-12-01"
    assert snap["categories"] == {"9221": "Blue Chip",
                                  "2027_1_early": "Blue Chip"}
    _reset_cache()
