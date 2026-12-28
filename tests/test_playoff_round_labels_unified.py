"""Unified dynamic playoff round labels (Kaedon, 2026-12-22).

League Scores bracket tags and the Weekly Hub carousel playoff banner
must ALWAYS show the same label for the same game. Both format the one
shared round name from ``matchup_round_name``:

- last confirmed round: Championship (winners) / Final (toilet bowl)
- second-to-last confirmed round: Semifinals
- earlier rounds: Round N (existing "Playoffs Rd N" / banner
  "Playoffs · Round N" formatting)

Fail-closed: the named rounds require a CONFIRMED total rounds (the
provider bracket positively identifies its own final). An unknown or
partial total keeps the numbered label -- never a manufactured
semifinal/final claim. Placement games keep their placement labels.
"""
from __future__ import annotations

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from unittest import mock

from dashboard_services.matchups import (
    confirmed_bracket_total_rounds,
    matchup_bracket_tag,
    matchup_round_name,
)


def _m(kind, rnd, total="missing", placement=None):
    m = {"bracket": kind, "bracket_round": rnd, "placement": placement}
    if total != "missing":
        m["bracket_total_rounds"] = total
    return m


# ── round-name matrix ────────────────────────────────────────────────

def test_three_round_bracket():
    assert matchup_round_name(_m("winners", 1, 3)) == "Round 1"
    assert matchup_round_name(_m("winners", 2, 3)) == "Semifinals"
    assert matchup_round_name(_m("winners", 3, 3)) == "Championship"
    assert matchup_bracket_tag(_m("winners", 1, 3)) == "Playoffs Rd 1"
    assert matchup_bracket_tag(_m("winners", 2, 3)) == "Semifinals"
    assert matchup_bracket_tag(_m("winners", 3, 3)) == "Championship"


def test_four_round_bracket():
    assert matchup_bracket_tag(_m("winners", 1, 4)) == "Playoffs Rd 1"
    # Round 2 is NOT a semifinal in a 4-round bracket.
    assert matchup_bracket_tag(_m("winners", 2, 4)) == "Playoffs Rd 2"
    assert matchup_bracket_tag(_m("winners", 3, 4)) == "Semifinals"
    assert matchup_bracket_tag(_m("winners", 4, 4)) == "Championship"


def test_two_and_one_round_brackets():
    assert matchup_bracket_tag(_m("winners", 1, 2)) == "Semifinals"
    assert matchup_bracket_tag(_m("winners", 2, 2)) == "Championship"
    assert matchup_bracket_tag(_m("winners", 1, 1)) == "Championship"


def test_unknown_total_rounds_stays_numbered():
    # No total stamped at all (legacy/manual provenance).
    assert matchup_bracket_tag(_m("winners", 2)) == "Playoffs Rd 2"
    assert matchup_bracket_tag(_m("winners", 3)) == "Playoffs Rd 3"
    assert matchup_bracket_tag(_m("losers", 3)) == "Toilet Bowl Rd 3"
    # Explicitly unconfirmed, and totals that cannot contain the round.
    assert matchup_bracket_tag(_m("winners", 3, None)) == "Playoffs Rd 3"
    assert matchup_bracket_tag(_m("winners", 3, 2)) == "Playoffs Rd 3"
    assert matchup_bracket_tag(_m("winners", 3, 0)) == "Playoffs Rd 3"


def test_toilet_bowl_mirror():
    assert matchup_bracket_tag(_m("losers", 1, 3)) == "Toilet Bowl Rd 1"
    assert matchup_bracket_tag(_m("losers", 2, 3)) == "Toilet Bowl Semifinals"
    # The losers final is a Final, never a Championship.
    assert matchup_bracket_tag(_m("losers", 3, 3)) == "Toilet Bowl Final"
    assert matchup_bracket_tag(_m("losers", 1, 2)) == "Toilet Bowl Semifinals"
    assert matchup_bracket_tag(_m("losers", 2, 2)) == "Toilet Bowl Final"
    assert matchup_round_name(_m("losers", 3, 3)) == "Final"


def test_placement_games_never_overridden():
    assert matchup_bracket_tag(_m("winners", 3, 3, placement=3)) == "3rd Place"
    assert matchup_bracket_tag(_m("winners", 2, 3, placement=5)) == "5th Place"
    assert matchup_bracket_tag(_m("losers", 3, 3, placement=3)) == "3rd Place"
    assert matchup_round_name(_m("winners", 3, 3, placement=3)) == "3rd Place"


# ── confirmed totals (fail-closed) ───────────────────────────────────

def _bracket(*specs):
    return [{"m": i + 1, "r": r, "p": p, "t1": None, "t2": None}
            for i, (r, p) in enumerate(specs)]


def test_confirmed_total_full_bracket():
    # 2 + 2 + 1: the last round's lone match is the final.
    full = _bracket((1, None), (1, None), (2, None), (2, None), (3, 1))
    assert confirmed_bracket_total_rounds(full) == 3


def test_confirmed_total_ignores_placement_games():
    # A 3rd-place game shares the final round but is not a round.
    full = _bracket((1, None), (1, None), (2, None), (2, None),
                    (3, 1), (3, 3))
    assert confirmed_bracket_total_rounds(full) == 3


def test_confirmed_total_partial_bracket_is_none():
    # Only round 1 posted so far (ESPN-style partial): its counted
    # total would manufacture a final out of round 1.
    assert confirmed_bracket_total_rounds(
        _bracket((1, None), (1, None))) is None
    # Rounds 1-2 posted, final round not yet: last round has 2 games
    # and no final marker.
    assert confirmed_bracket_total_rounds(
        _bracket((1, None), (1, None), (2, None), (2, None))) is None
    assert confirmed_bracket_total_rounds([]) is None
    assert confirmed_bracket_total_rounds(None) is None


# ── preview stamps the confirmed total per bracket ───────────────────

_ROSTER_MAP = {str(i): f"Team {i}" for i in range(1, 11)}
_PLAYERS = {f"p{i}": {"name": f"P{i}", "pos": "RB", "team": "KC"}
            for i in range(1, 11)}


def _rosters():
    return [
        {"roster_id": i, "owner_id": f"o{i}", "players": [f"p{i}"],
         "starters": [f"p{i}"], "reserve": [],
         "settings": {"wins": 10, "losses": 4}}
        for i in range(1, 11)
    ]


def _rows(pairs):
    rows = []
    for mid, (a, b) in enumerate(pairs, start=1):
        for rid in (a, b):
            rows.append({"matchup_id": mid, "roster_id": rid, "points": 0.0,
                         "starters": [f"p{rid}"], "players": [f"p{rid}"],
                         "players_points": {}})
    return rows


def test_preview_stamps_confirmed_total_and_labels_agree():
    from dashboard_services.matchups import build_matchup_preview

    winners = [
        {"m": 1, "r": 1, "t1": 1, "t2": 2, "w": 1, "l": 2},
        {"m": 2, "r": 1, "t1": 3, "t2": 4, "w": 3, "l": 4},
        {"m": 3, "r": 2, "t1": 1, "t2": 3, "w": None, "l": None},
        {"m": 4, "r": 2, "t1": 2, "t2": 4, "w": None, "l": None},
        {"m": 5, "r": 3, "t1_from": {"w": 3}, "t2_from": {"w": 4},
         "w": None, "l": None},
    ]
    losers = [
        {"m": 1, "r": 1, "t1": 5, "t2": 6, "w": 5, "l": 6},
        {"m": 2, "r": 1, "t1": 7, "t2": 8, "w": 7, "l": 8},
        {"m": 3, "r": 2, "t1": 5, "t2": 7, "w": None, "l": None},
    ]
    brackets = {"winners": winners, "losers": losers}
    users = [{"user_id": f"o{i}", "roster_id": i, "display_name": f"U{i}"}
             for i in range(1, 11)]
    with mock.patch("dashboard_services.matchups.get_matchups",
                    return_value=_rows([(1, 3), (2, 4), (5, 7)])), \
            mock.patch("dashboard_services.matchups.get_rosters",
                       return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users",
                       return_value=users), \
            mock.patch("dashboard_services.matchups.get_league_settings",
                       return_value={"playoff_week_start": 15}), \
            mock.patch("dashboard_services.matchups.get_league",
                       return_value={}), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar",
                       return_value=""):
        preview = build_matchup_preview(
            league_id="L1", week=16, roster_map=_ROSTER_MAP,
            players_map=_PLAYERS, season="2026", platform="sleeper",
            league_settings={"playoff_week_start": 15},
        )
    by_kind = {}
    for m in preview:
        by_kind.setdefault(m.get("bracket"), []).append(m)
    # Week 16 is round 2 for both brackets.
    assert all(m["bracket_total_rounds"] == 3 for m in by_kind["winners"])
    assert all(m["bracket_total_rounds"] == 2 for m in by_kind["losers"])
    # Round 2 of 3 = Semifinals; round 2 of 2 = the toilet bowl final.
    assert {matchup_bracket_tag(m) for m in by_kind["winners"]} == {"Semifinals"}
    assert {matchup_bracket_tag(m) for m in by_kind["losers"]} == {"Toilet Bowl Final"}


# ── parity: carousel banner and League Scores tag agree ─────────────

_BASE_SLIDE = {
    "left": {"name": "Left", "roster_id": "1", "pts_total": 12.0,
             "starters": [{"pid": "1", "name": "Starter QB", "pos": "QB",
                           "nfl": "BUF", "pts": 12.0}], "bench": []},
    "right": {"name": "Right", "roster_id": "2", "pts_total": 9.0,
              "starters": [{"pid": "9", "name": "Right RB", "pos": "RB",
                            "nfl": "MIA", "pts": 9.0}], "bench": []},
}


@pytest.mark.parametrize("extra,banner,tag", [
    ({"bracket": "winners", "bracket_round": 1, "bracket_total_rounds": 3},
     "Playoffs · Round 1", "Playoffs Rd 1"),
    ({"bracket": "winners", "bracket_round": 2, "bracket_total_rounds": 3},
     "Playoffs · Semifinals", "Semifinals"),
    ({"bracket": "winners", "bracket_round": 3, "bracket_total_rounds": 3},
     "Playoffs · Championship", "Championship"),
    ({"bracket": "losers", "bracket_round": 2, "bracket_total_rounds": 3},
     "Toilet Bowl · Semifinals", "Toilet Bowl Semifinals"),
    ({"bracket": "losers", "bracket_round": 3, "bracket_total_rounds": 3},
     "Toilet Bowl · Final", "Toilet Bowl Final"),
    ({"bracket": "winners", "bracket_round": 3, "bracket_total_rounds": 3,
      "placement": 3},
     "3rd Place Game", "3rd Place"),
    # Unconfirmed total: both surfaces keep the numbered label.
    ({"bracket": "winners", "bracket_round": 2},
     "Playoffs · Round 2", "Playoffs Rd 2"),
])
def test_carousel_and_league_scores_labels_agree(monkeypatch, extra, banner, tag):
    import tests.test_matchup_game_sheet as gs

    m = dict(_BASE_SLIDE, **extra)
    html = gs._render_slide(monkeypatch, {}, m)
    assert banner in html
    assert matchup_bracket_tag(m) == tag
    # The shared round name is the same string in both surfaces.
    name = matchup_round_name(m)
    assert name in banner
    if not name.startswith("Round"):
        assert name in tag


# ── blackedraw real shape: losers p counts from the bottom ───────────
# Kaedon, 2026-12-28: blackedraw (Sleeper league 1312067280816832512,
# 10 rosters) showed its Week 16 toilet-bowl game -- roster 6
# (113.32) vs roster 4 (122.82) -- under a "3RD PLACE GAME" banner.
# Sleeper's losers-bracket ``p`` counts from the BOTTOM of the
# standings (the loser advances toward last place: in Week 15
# roster 6 outscored roster 9 yet Sleeper recorded w=9, l=6), so
# losers p=3 in a 10-team league decides 7th/8th and its loser
# finishes 8th -- the 8th place game. The winners-bracket ``p`` is a
# true overall place and must stay verbatim. Both bracket payloads
# below are the league's real 2026 shapes.

BLACKEDRAW_WINNERS = [
    {"m": 1, "r": 1, "t1": 10, "t2": 8, "w": 8, "l": 10},
    {"m": 2, "r": 1, "t1": 5, "t2": 1, "w": 5, "l": 1},
    {"m": 3, "r": 2, "t1": 2, "t2": 8, "t2_from": {"w": 1},
     "w": None, "l": None},
    {"m": 4, "r": 2, "t1": 7, "t2": 5, "t2_from": {"w": 2},
     "w": None, "l": None},
    {"m": 5, "r": 2, "p": 5, "t1": 10, "t2": 1,
     "t1_from": {"l": 1}, "t2_from": {"l": 2}, "w": None, "l": None},
    {"m": 6, "r": 3, "p": 1, "t1": None, "t2": None,
     "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None},
    {"m": 7, "r": 3, "p": 3, "t1": None, "t2": None,
     "t1_from": {"l": 3}, "t2_from": {"l": 4}, "w": None, "l": None},
]

BLACKEDRAW_LOSERS = [
    {"m": 1, "r": 1, "l": 6, "w": 9, "t1": 6, "t2": 9},
    {"m": 2, "r": 1, "l": 4, "w": 3, "t1": 4, "t2": 3},
    {"p": 1, "m": 3, "r": 2, "t1": 9, "t2": 3,
     "t1_from": {"w": 1}, "t2_from": {"w": 2}},
    {"p": 3, "m": 4, "r": 2, "t1": 6, "t2": 4,
     "t1_from": {"l": 1}, "t2_from": {"l": 2}},
]


def _blackedraw_preview(week):
    from dashboard_services.matchups import build_matchup_preview

    brackets = {"winners": BLACKEDRAW_WINNERS, "losers": BLACKEDRAW_LOSERS}
    users = [{"user_id": f"o{i}", "roster_id": i, "display_name": f"U{i}"}
             for i in range(1, 11)]
    with mock.patch("dashboard_services.matchups.get_matchups",
                    return_value=_rows([(2, 8), (7, 5), (10, 1),
                                        (9, 3), (6, 4)])), \
            mock.patch("dashboard_services.matchups.get_rosters",
                       return_value=_rosters()), \
            mock.patch("dashboard_services.matchups.get_users",
                       return_value=users), \
            mock.patch("dashboard_services.matchups.get_league_settings",
                       return_value={"playoff_week_start": 15}), \
            mock.patch("dashboard_services.matchups.get_league",
                       return_value={}), \
            mock.patch("dashboard_services.matchups.get_bracket",
                       side_effect=lambda p, l, k, s: brackets[k]), \
            mock.patch("dashboard_services.matchups.team_avatar",
                       return_value=""):
        return build_matchup_preview(
            league_id="1312067280816832512", week=week,
            roster_map=_ROSTER_MAP, players_map=_PLAYERS,
            season="2026", platform="sleeper",
            league_settings={"playoff_week_start": 15},
        )


def _game(preview, kind, rids):
    for m in preview:
        if m.get("bracket") != kind:
            continue
        pair = {str((m.get("left") or {}).get("roster_id")),
                str((m.get("right") or {}).get("roster_id"))}
        if pair == {str(r) for r in rids}:
            return m
    raise AssertionError(f"no {kind} game for {rids}")


def test_blackedraw_toilet_p3_is_the_8th_place_game():
    game = _game(_blackedraw_preview(16), "losers", (6, 4))
    # Translated at stamp time: 10 rosters + 1 - p3 = 8th place.
    assert game["placement"] == 8
    assert matchup_round_name(game) == "8th Place"
    assert matchup_bracket_tag(game) == "8th Place"


def test_blackedraw_toilet_final_stamps_no_placement():
    game = _game(_blackedraw_preview(16), "losers", (9, 3))
    # p=1 in the losers bracket is the last-place game: no placement
    # stamp, so round naming calls it the Toilet Bowl Final.
    assert game["placement"] is None
    assert matchup_round_name(game) == "Final"
    assert matchup_bracket_tag(game) == "Toilet Bowl Final"


def test_blackedraw_winners_placements_stay_true_places():
    preview16 = _blackedraw_preview(16)
    fifth = _game(preview16, "winners", (10, 1))
    assert fifth["placement"] == 5
    assert matchup_round_name(fifth) == "5th Place"
    semi = _game(preview16, "winners", (2, 8))
    assert matchup_bracket_tag(semi) == "Semifinals"
    preview17 = _blackedraw_preview(17)
    by_mid = {m["matchup_id"]: m for m in preview17
              if m.get("bracket") == "winners"}
    assert matchup_round_name(by_mid[7]) == "3rd Place"
    assert matchup_bracket_tag(by_mid[7]) == "3rd Place"
    assert matchup_round_name(by_mid[6]) == "Championship"


def test_blackedraw_banner_reads_8th_place_game(monkeypatch):
    import tests.test_matchup_game_sheet as gs

    game = _game(_blackedraw_preview(16), "losers", (6, 4))
    html = gs._render_slide(monkeypatch, {}, game)
    assert ">8th Place Game<" in html
    assert "3rd Place Game" not in html
