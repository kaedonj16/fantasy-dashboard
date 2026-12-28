"""Priority 2: postseason /portfolio league cards.

Pure bracket-state tests for utils.standings.postseason_card_info
(the payload's source of truth) plus source-level checks that the
banner strip / seed / bye / final treatments are wired into the
server render, the card client, and the matchup payload.
"""
import pathlib

import pytest

pytest.importorskip("flask")

ROOT = pathlib.Path(__file__).resolve().parent.parent

from utils.standings import bracket_next_step, postseason_card_info  # noqa: E402


def _winners():
    # 6-team winners bracket: seeds 1/2 bye into round 2.
    return [
        {"r": 1, "m": 1, "t1": 3, "t2": 6, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 4, "t2": 5, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 1, "t2": None, "t2_from": {"w": 1}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 2, "t2": None, "t2_from": {"w": 2}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None,
         "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None},
    ]


def _losers():
    # Toilet bracket: losers drop in via {"l": match} feeders.
    return [
        {"r": 1, "m": 1, "t1": 9, "t2": 12, "w": None, "l": None},
        {"r": 1, "m": 2, "t1": 10, "t2": 11, "w": None, "l": None},
        {"r": 2, "m": 3, "t1": 7, "t2": None, "t2_from": {"l": 1}, "w": None, "l": None},
        {"r": 2, "m": 4, "t1": 8, "t2": None, "t2_from": {"l": 2}, "w": None, "l": None},
        {"r": 3, "m": 5, "t1": None, "t2": None,
         "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None},
    ]


def test_playoff_quarterfinal_state():
    info = postseason_card_info(_winners(), [], 3, 1)
    assert info["kind"] == "winners"
    assert info["round"] == 1
    assert info["round_label"] == "Quarterfinal"
    assert info["is_bye"] is False
    assert info["placement"] is None


def test_playoff_bye_feeding_game_is_winners_feeder():
    info = postseason_card_info(_winners(), [], 1, 1)
    assert info["is_bye"] is True
    assert info["kind"] == "winners"
    assert info["feeding_match"]["m"] == 1
    assert info["feeding_advances"] == "winner"


def test_bracket_next_step_resolves_loser_feeder():
    # The toilet-bye team's feeding game arrives via an {"l": ...}
    # spec; bracket_next_step must resolve it (loser-advances).
    step = bracket_next_step(_losers(), 7)
    assert step is not None and step["is_bye"] is True
    assert step["feeding_match"]["m"] == 1


def _live_shape_winners():
    # Blackedraw 2026 winners bracket as Sleeper served it on
    # 2026-12-28 (Kaedon's screenshot): both quarterfinals decided,
    # the losers (rosters 10 and 1) dropped into the p=5 game in
    # round 2 while the winners (8 and 5) play the semifinals.
    return [
        {"m": 1, "r": 1, "t1": 10, "t2": 8, "w": 8, "l": 10},
        {"m": 2, "r": 1, "t1": 5, "t2": 1, "w": 5, "l": 1},
        {"m": 3, "r": 2, "t1": 2, "t2": 8, "t2_from": {"w": 1},
         "w": None, "l": None},
        {"m": 4, "r": 2, "t1": 7, "t2": 5, "t2_from": {"w": 2},
         "w": None, "l": None},
        {"p": 5, "m": 5, "r": 2, "t1": 10, "t2": 1,
         "t1_from": {"l": 1}, "t2_from": {"l": 2}, "w": None, "l": None},
        {"p": 1, "m": 6, "r": 3, "t1": None, "t2": None,
         "t1_from": {"w": 3}, "t2_from": {"w": 4}, "w": None, "l": None},
        {"p": 3, "m": 7, "r": 3, "t1": None, "t2": None,
         "t1_from": {"l": 3}, "t2_from": {"l": 4}, "w": None, "l": None},
    ]


def test_placement_game_teams_get_no_next_step():
    # The 5th Place game is terminal: neither of its teams may be
    # told the winner faces the semifinal opponent from the
    # quarterfinal it lost.
    for rid in (1, 10):
        step = bracket_next_step(_live_shape_winners(), rid)
        assert step is not None
        assert step["next_match"] is None
        assert step["next_round"] is None
        assert step["next_opponent_rid"] is None
        assert step["next_winner_of"] is None


def test_quarterfinal_winner_current_match_is_the_semifinal():
    step = bracket_next_step(_live_shape_winners(), 5)
    assert step["current_round"] == 2
    assert step["next_match"]["m"] == 6
    assert step["next_round"] == 3
    assert step["next_winner_of"]["m"] == 3


def test_semifinal_loser_gets_no_final_line():
    wb = _live_shape_winners()
    for b in wb:
        if b["m"] == 3:
            b["w"], b["l"] = 2, 8
    step = bracket_next_step(wb, 8)
    assert step["current_round"] == 2
    assert step["next_match"] is None
    assert step["next_opponent_rid"] is None
    assert step["next_winner_of"] is None


def test_toilet_bye_feeding_advances_is_loser():
    info = postseason_card_info([], _losers(), 7, 1)
    assert info["kind"] == "losers"
    assert info["is_bye"] is True
    assert info["feeding_match"]["m"] == 1
    # The LOSER of the feeding game drops into the bye team's path.
    assert info["feeding_advances"] == "loser"


def test_toilet_round_one_state():
    info = postseason_card_info([], _losers(), 9, 1)
    assert info["kind"] == "losers"
    assert info["round"] == 1
    assert info["is_bye"] is False


def test_champion_and_runner_up():
    wb = _winners()
    for b in wb:
        if b["m"] == 5:
            b["w"], b["l"] = 1, 2
    champ = postseason_card_info(wb, [], 1, 3)
    runner = postseason_card_info(wb, [], 2, 3)
    assert champ["placement"] == "champion"
    assert runner["placement"] == "runner_up"


def test_toilet_champion_is_the_loser_of_the_losers_final():
    lb = _losers()
    for b in lb:
        if b["m"] == 5:
            b["w"], b["l"] = 7, 8
    info = postseason_card_info([], lb, 8, 3)
    assert info["placement"] == "toilet_champion"
    # The team that WON the toilet final gets no special card. Its
    # semifinal win is not stamped in this fixture, so the fail-closed
    # derivation cannot confirm its state at all: None (no card
    # state) is the honest answer, never a manufactured placement.
    winner = postseason_card_info([], lb, 7, 3)
    assert winner is None or winner["placement"] is None


def test_unknown_team_returns_none():
    assert postseason_card_info(_winners(), _losers(), 99, 1) is None


def test_payload_and_render_wiring():
    bp = (ROOT / "routes" / "user_pages_bp.py").read_text()
    assert "_portfolio_postseason" in bp
    assert '"postseason": {**_po, "feeding_game": _feed_out}' in bp
    assert 'payload["postseason"] = _po' in bp
    assert '"bye": True' in bp

    app = (ROOT / "app.py").read_text()
    for marker in ("pf-lg-po-strip", "PLAYOFFS \\u00b7 FIRST-ROUND BYE",
                   "TOILET BOWL", "pf-lg-po-bye", "pf-lg-po-champion",
                   "pf-lg-po-runnerup", "pf-lg-po-toilet-champ",
                   "1st Place", "2nd Place", "Last Place"):
        assert marker in app, marker
    # P1 markers survive (stacked PR).
    assert ".pf-lg-rec{font-size:50px" in app or "pf-lg-rec" in app
    assert "nowrap" in app

    js = (ROOT / "static" / "app.js").read_text()
    for marker in ("renderPoStrip", "postseason_placement", "playoff_seed",
                   "Feeding game", "Loser advances", "Champion · Won by"):
        assert marker in js, marker


def test_no_banned_pill_radius_in_postseason_css():
    app = (ROOT / "app.py").read_text()
    start = app.index(".pf-lg-po-strip{")
    block = app[start:start + 4000]
    assert "999px" not in block
