"""Comparable-player matching: profile-fit similarity, ranking, headshots.

The old logic matched on grade alone inside a +-5 band, so opposite
profiles with the same total ranked as identical comps. The similarity
now blends grade proximity with the component-leg profile both players
share, the pool widens to +-10, and each comp carries a resolved
headshot (stored URL, else the Sleeper CDN thumb by sleeper_id).
"""
import pytest

pytest.importorskip("flask")

import dashboard_services.rookie_api as ra
from dashboard_services.rookie_api import (
    _comp_headshot,
    _comp_similarity,
    _rank_comparables,
)


def _cand(name, score, **legs):
    row = {
        "player_id": "HIST_" + name.replace(" ", "_").upper(),
        "name": name, "position": "WR", "draft_class_year": 2020,
        "school": "State", "prospect_score": score, "tier": 1,
        "tier_label": "Elite", "overall_rank": 1, "position_rank": 1,
        "actual_pick": 10, "actual_round": 1, "actual_nfl_team": "DAL",
        "headshot_url": None, "sleeper_id": None,
    }
    row.update(legs)
    return row


PROSPECT = {
    "prospect_score": 90.0,
    "production_score": 95.0, "efficiency_score": 60.0,
    "breakout_profile_score": 90.0, "competition_score": 85.0,
    "athleticism_score": 70.0, "age_score": 80.0,
}


def test_profile_fit_beats_same_grade_opposite_profile():
    twin = _cand("Profile Twin", 90.0, production_score=94.0,
                 efficiency_score=62.0, breakout_profile_score=88.0,
                 competition_score=84.0, athleticism_score=71.0,
                 age_score=79.0)
    opposite = _cand("Opposite", 90.0, production_score=55.0,
                     efficiency_score=98.0, breakout_profile_score=50.0,
                     competition_score=60.0, athleticism_score=99.0,
                     age_score=40.0)
    sim_twin, _ = _comp_similarity(PROSPECT, twin)
    sim_opp, _ = _comp_similarity(PROSPECT, opposite)
    assert sim_twin > sim_opp
    ranked = _rank_comparables(PROSPECT, [opposite, twin])
    assert ranked[0]["name"] == "Profile Twin"
    assert ranked[0]["similarity"] == sim_twin


def test_grade_only_fallback_when_legs_missing():
    bare = _cand("Bare", 88.0)
    sim, gap = _comp_similarity(PROSPECT, bare)
    assert gap == 2.0
    assert sim == 80  # grade-only: 100 * (1 - 2/10)


def test_similarity_clamped_to_50_99():
    far = _cand("Far", 80.0, production_score=10.0, efficiency_score=10.0,
                breakout_profile_score=10.0, competition_score=10.0,
                athleticism_score=10.0, age_score=10.0)
    sim, _ = _comp_similarity(PROSPECT, far)
    assert 50 <= sim <= 99


def test_ranking_caps_at_five_and_orders_by_similarity():
    rows = [_cand(f"P{i}", 90.0 - i, production_score=95.0 - i * 5,
                  efficiency_score=60.0, breakout_profile_score=90.0,
                  competition_score=85.0, athleticism_score=70.0,
                  age_score=80.0) for i in range(8)]
    ranked = _rank_comparables(PROSPECT, rows)
    assert len(ranked) == 5
    sims = [r["similarity"] for r in ranked]
    assert sims == sorted(sims, reverse=True)


def test_headshot_resolution_order():
    assert _comp_headshot({"headshot_url": "https://img/x.png",
                           "sleeper_id": "123"}) == "https://img/x.png"
    assert _comp_headshot({"headshot_url": None, "sleeper_id": "123"}) == \
        "https://sleepercdn.com/content/nfl/players/thumb/123.jpg"
    assert _comp_headshot({"headshot_url": None, "sleeper_id": None}) == ""
    ranked = _rank_comparables(PROSPECT, [_cand("Shot", 90.0, sleeper_id="999")])
    assert ranked[0]["headshot"].endswith("/999.jpg")


def test_components_payload_rounded_and_partial():
    ranked = _rank_comparables(PROSPECT, [_cand(
        "Legs", 90.0, production_score=94.6, efficiency_score=61.5,
        breakout_profile_score=88.2)])
    comps = ranked[0]["components"]
    assert comps == {"production": 95, "efficiency": 62, "breakout": 88}


def test_weak_matches_are_cut_by_the_floor():
    weak = _cand("Weak", 84.0, production_score=30.0, efficiency_score=30.0,
                 breakout_profile_score=30.0, competition_score=30.0,
                 athleticism_score=30.0, age_score=30.0)
    sim, _ = _comp_similarity(PROSPECT, weak)
    assert sim < 60
    assert _rank_comparables(PROSPECT, [weak]) == []


def _fake_index(monkeypatch, by_name):
    monkeypatch.setattr(ra, "_players_index_by_name", lambda: by_name)


class _FakeConn:
    def __init__(self, calls):
        self.calls = calls

    def execute(self, sql, params=None):
        self.calls.append((sql, params))

    def commit(self):
        self.calls.append(("COMMIT", None))


class _FakeConnCtx:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return _FakeConn(self.calls)

    def __exit__(self, *exc):
        return False


def test_index_resolver_exact_match(monkeypatch):
    _fake_index(monkeypatch, {"jamarr chase": [("7564", "WR")]})
    row = {"name": "Ja'Marr Chase", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) == "7564"
    assert _comp_headshot(row) == \
        "https://sleepercdn.com/content/nfl/players/thumb/7564.jpg"


def test_index_resolver_suffix_and_punctuation_variant(monkeypatch):
    # The index stores "Marvin Harrison Jr."; the historical row
    # stores "Marvin Harrison Jr". Both normalize to the same key.
    assert ra._normalize_player_name("Marvin Harrison Jr.") == \
        ra._normalize_player_name("Marvin Harrison Jr") == "marvin harrison"
    _fake_index(monkeypatch, {"marvin harrison": [("11628", "WR")]})
    row = {"name": "Marvin Harrison Jr", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) == "11628"


def test_index_resolver_position_mismatch_rejected(monkeypatch):
    _fake_index(monkeypatch, {"chris smith": [("111", "RB")]})
    row = {"name": "Chris Smith", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) is None
    assert _comp_headshot(row) == ""


def test_index_resolver_duplicate_name_ambiguity_rejected(monkeypatch):
    _fake_index(monkeypatch, {"sam smith": [("1", "WR"), ("2", "WR")]})
    row = {"name": "Sam Smith", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) is None
    assert _comp_headshot(row) == ""


def test_index_resolver_missing_index_returns_empty(monkeypatch):
    _fake_index(monkeypatch, {})
    row = {"name": "Ja'Marr Chase", "position": "WR",
           "headshot_url": None, "sleeper_id": None}
    assert ra._comp_index_sleeper_id(row) is None
    assert _comp_headshot(row) == ""


def test_rank_comparables_resolves_headshot_and_persists(monkeypatch):
    _fake_index(monkeypatch, {"real comp": [("4242", "WR")]})
    calls = []
    monkeypatch.setattr("dashboard_services.db.get_conn",
                        lambda: _FakeConnCtx(calls))
    comp = _cand("Real Comp", 90.0, production_score=94.0,
                 efficiency_score=62.0, breakout_profile_score=88.0,
                 competition_score=84.0, athleticism_score=71.0,
                 age_score=79.0)
    ranked = _rank_comparables(PROSPECT, [comp])
    assert ranked[0]["headshot"] == \
        "https://sleepercdn.com/content/nfl/players/thumb/4242.jpg"
    # headshot_url stays the raw stored value (NULL here).
    assert ranked[0]["headshot_url"] is None
    updates = [c for c in calls if "UPDATE historical_prospect_grades" in c[0]]
    assert updates and updates[0][1] == ("4242", comp["player_id"])


def test_draft_capital_leg_counts_toward_profile():
    base = dict(production_score=94.0, efficiency_score=62.0,
                breakout_profile_score=88.0, competition_score=84.0,
                athleticism_score=71.0, age_score=79.0)
    prospect = dict(PROSPECT, projected_draft_capital_score=95.0)
    same_cap = _cand("SameCap", 90.0, draft_capital_score=94.0, **base)
    no_cap = _cand("NoCap", 90.0, draft_capital_score=30.0, **base)
    sim_same, _ = _comp_similarity(prospect, same_cap)
    sim_no, _ = _comp_similarity(prospect, no_cap)
    assert sim_same > sim_no


# ── Route: scarce-band widening ─────────────────────────────────────
# The candidate selection runs at +-10; only when that band yields
# fewer than 3 candidate rows does the route re-run it at +-15. The
# similarity floor (60) applies unchanged inside the widened band.

def _client():
    from flask import Flask
    app = Flask(__name__)
    app.register_blueprint(ra.rookie_bp)
    return app.test_client()


_ROUTE_PROSPECT = {
    "player_id": "ROOKIE_2026_TEST_PROSPECT", "name": "Test Prospect",
    "position": "WR", "prospect_score": 90.0,
    "production_score": 95.0, "efficiency_score": 60.0,
    "breakout_profile_score": 90.0, "competition_score": 85.0,
    "athleticism_score": 70.0, "age_score": 80.0,
}

_TWIN_LEGS = dict(production_score=94.0, efficiency_score=62.0,
                  breakout_profile_score=88.0, competition_score=84.0,
                  athleticism_score=71.0, age_score=79.0)

_WEAK_LEGS = dict(production_score=30.0, efficiency_score=30.0,
                  breakout_profile_score=30.0, competition_score=30.0,
                  athleticism_score=30.0, age_score=30.0)


def _route_cand(name, score, **legs):
    row = {
        "player_id": "HIST_" + name.replace(" ", "_").upper(),
        "name": name, "position": "WR", "draft_class_year": 2020,
        "school": "State", "prospect_score": score, "tier": 1,
        "tier_label": "Elite", "overall_rank": 1, "position_rank": 1,
        "actual_pick": 10, "actual_round": 1, "actual_nfl_team": "DAL",
        "headshot_url": None, "sleeper_id": "4242",
    }
    row.update(legs)
    return row


class _BandRes:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _BandConn:
    """Fake conn serving different rows per band width, recording
    the band of every candidate query it answers."""

    def __init__(self, narrow, wide):
        self.narrow = narrow
        self.wide = wide
        self.bands = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        _pos, lo, hi, _year, _score = params
        band = (hi - lo) / 2
        self.bands.append(band)
        return _BandRes(self.narrow if band <= 10.0 else self.wide)


def _get_comps(monkeypatch, conn):
    monkeypatch.setattr(ra, "_get_rankings", lambda yr: [_ROUTE_PROSPECT])
    monkeypatch.setattr("dashboard_services.db.get_conn", lambda: conn)
    resp = _client().get(
        "/api/prospects/comparables/ROOKIE_2026_TEST_PROSPECT?year=2026")
    assert resp.status_code == 200
    return resp.get_json()["comparables"]


class TestComparablesBandWidening:
    def test_scarce_band_widens_to_15(self, monkeypatch):
        weak = _route_cand("Weak", 88.0, **_WEAK_LEGS)
        twin = _route_cand("Wide Twin", 86.0, **_TWIN_LEGS)
        conn = _BandConn(narrow=[weak], wide=[weak, twin])
        comps = _get_comps(monkeypatch, conn)
        assert conn.bands == [10.0, 15.0]
        assert [c["name"] for c in comps] == ["Wide Twin"]
        assert comps[0]["similarity"] == 80

    def test_full_band_does_not_widen(self, monkeypatch):
        twin_a = _route_cand("Twin A", 86.0, **_TWIN_LEGS)
        twin_b = _route_cand("Twin B", 88.0, **_TWIN_LEGS)
        weak = _route_cand("Weak", 88.0, **_WEAK_LEGS)
        ringer = _route_cand("Ringer", 90.0, **_TWIN_LEGS)
        conn = _BandConn(narrow=[twin_a, twin_b, weak], wide=[ringer])
        comps = _get_comps(monkeypatch, conn)
        assert conn.bands == [10.0]
        assert [c["name"] for c in comps] == ["Twin B", "Twin A"]

    def test_floor_still_applies_inside_widened_band(self, monkeypatch):
        weak = _route_cand("Weak", 88.0, **_WEAK_LEGS)
        # No legs at all: grade-only similarity = 100 * (1 - 4.1/10)
        # = 59, one point under the floor, reachable only via the
        # widened selection in this fake.
        bare59 = _route_cand("Bare Fifty Nine", 85.9)
        twin = _route_cand("Wide Twin", 86.0, **_TWIN_LEGS)
        conn = _BandConn(narrow=[weak], wide=[weak, bare59, twin])
        comps = _get_comps(monkeypatch, conn)
        assert conn.bands == [10.0, 15.0]
        assert [c["name"] for c in comps] == ["Wide Twin"]
