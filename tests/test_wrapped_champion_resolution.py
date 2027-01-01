"""Pins for get_champion_and_runner_up's bracket reading.

The champion is named ONLY from a confirmed championship game:
the completed p == 1 game, or a lone unmarked game in the deepest
round. A completed placement game (p >= 2) must never be promoted
into a crowning, and a multi-game deepest round is a semifinal
round, not a final.

Regression case (2027-01-01, Sleeper league 1312067280816832512,
Blackedraw 2026): the winners bracket's p == 1 final is a
ONE-WEEK final in Week 17 (playoffs start Week 15, one week per
round; Trustfund QBs vs Fire Lincoln Riley). At audit time it
was in progress -- first games played, w/l not yet set in the
provider data -- while the p == 5 fifth-place game from Week 16
(Nunky Figgas over reg season warriors) was complete. The old
fallback sorted by deepest round then largest placement and
crowned Nunky Figgas league champion on The Crown slide.
Fail-closed is correct only while that final is undecided: the
moment Sleeper settles it, the completed p == 1 game must crown
its actual winner (pinned below on this league's real bracket).
"""
import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

import dashboard_services.pages.history_page as hp


def _ctx():
    return {
        "platform": "sleeper",
        "season": 2026,
        "league_id": "1312067280816832512",
        "roster_map": {str(i): name for i, name in enumerate(
            ["", "Alpha", "Bravo", "Charlie", "Delta", "Echo",
             "Foxtrot"], start=0)},
    }


def _run(monkeypatch, bracket):
    monkeypatch.setattr(hp, "get_bracket", lambda *a, **k: bracket)
    return hp.get_champion_and_runner_up(_ctx())


def test_completed_p1_final_names_champion(monkeypatch):
    bracket = [
        {"r": 2, "m": 3, "p": None, "w": 3, "l": 1},
        {"r": 3, "m": 6, "p": 1, "w": 3, "l": 2},
    ]
    assert _run(monkeypatch, bracket) == ("Charlie", "Bravo")


def test_unplayed_final_plus_completed_placement_game_names_nobody(
        monkeypatch):
    # The Blackedraw shape: p == 1 one-week final in progress
    # (w/l unset), the deepest completed round holds two
    # semifinals (p unset) and the p == 5 fifth-place game.
    # No champion is confirmed yet.
    bracket = [
        {"r": 1, "m": 1, "p": None, "w": 3, "l": 1},
        {"r": 1, "m": 2, "p": None, "w": 2, "l": 4},
        {"r": 2, "m": 3, "p": None, "w": 3, "l": 2},
        {"r": 2, "m": 4, "p": None, "w": 4, "l": 1},
        {"r": 2, "m": 5, "p": 5, "w": 5, "l": 6},
        {"r": 3, "m": 6, "p": 1, "w": None, "l": None},
        {"r": 3, "m": 7, "p": 3, "w": None, "l": None},
    ]
    assert _run(monkeypatch, bracket) == ("-", "-")


def test_lone_unmarked_deepest_game_is_the_final(monkeypatch):
    bracket = [
        {"r": 1, "m": 1, "p": None, "w": 1, "l": 4},
        {"r": 1, "m": 2, "p": None, "w": 2, "l": 3},
        {"r": 2, "m": 3, "p": None, "w": 1, "l": 2},
    ]
    assert _run(monkeypatch, bracket) == ("Alpha", "Bravo")


def test_completed_placement_game_alone_names_nobody(monkeypatch):
    bracket = [
        {"r": 2, "m": 5, "p": 3, "w": 5, "l": 6},
    ]
    assert _run(monkeypatch, bracket) == ("-", "-")


# --- Blackedraw 2026: the league's real winners bracket -----------
# Roster ids and results exactly as Sleeper serves them for league
# 1312067280816832512 (fetched 2027-01-01). Playoffs start Week 15,
# one week per round (playoff_round_type 0), 6 playoff teams:
# R1 = Week 15, R2 = Week 16 (semifinals + the p == 5 game),
# R3 = Week 17 (the p == 1 final + the p == 3 game).

_BLACKEDRAW_NAMES = {
    "1": "reg season warriors",
    "2": "Pitt Playoff Poopers",
    "5": "Make Kamaraca Great Again",
    "7": "Fire Lincoln Riley",
    "8": "Trustfund QBs",
    "10": "Nunky Figgas",
}

_BLACKEDRAW_BRACKET = [
    # Week 15, Round 1
    {"r": 1, "m": 1, "p": None, "w": 8, "l": 10},
    {"r": 1, "m": 2, "p": None, "w": 5, "l": 1},
    # Week 16, Round 2: semifinals + fifth-place game
    {"r": 2, "m": 3, "p": None, "w": 8, "l": 2},
    {"r": 2, "m": 4, "p": None, "w": 7, "l": 5},
    {"r": 2, "m": 5, "p": 5, "w": 10, "l": 1},
    # Week 17, Round 3: the one-week final + third-place game
    {"r": 3, "m": 6, "p": 1, "w": None, "l": None},
    {"r": 3, "m": 7, "p": 3, "w": None, "l": None},
]


def _run_blackedraw(monkeypatch, bracket):
    ctx = _ctx()
    ctx["roster_map"] = dict(_BLACKEDRAW_NAMES)
    monkeypatch.setattr(hp, "get_bracket", lambda *a, **k: bracket)
    return hp.get_champion_and_runner_up(ctx)


def test_blackedraw_final_in_progress_names_nobody(monkeypatch):
    # The final started Week 17 and is genuinely undecided (the
    # live matchup shows partial points, w/l unset on the p == 1
    # entry). The completed fifth-place game must not crown
    # Nunky Figgas in the meantime.
    assert _run_blackedraw(monkeypatch, _BLACKEDRAW_BRACKET) == ("-", "-")


def test_blackedraw_final_decided_crowns_its_winner(monkeypatch):
    # Same bracket the moment Sleeper settles the final: the
    # completed p == 1 game is picked on the primary path (before
    # the fallback) and crowns the actual winner, with the loser
    # as runner-up -- fail-closed never applies to a decided
    # one-week final.
    bracket = [dict(m) for m in _BLACKEDRAW_BRACKET]
    bracket[5] = {"r": 3, "m": 6, "p": 1, "w": 8, "l": 7}
    assert _run_blackedraw(monkeypatch, bracket) == (
        "Trustfund QBs", "Fire Lincoln Riley")


def test_resolver_reads_the_winners_bracket_only(monkeypatch):
    # The losers bracket carries its own p == 1 (the toilet-bowl
    # final); it must never be consulted for the championship.
    seen = {}

    def _fake_get_bracket(platform, league_id, kind, season):
        seen["kind"] = kind
        return _BLACKEDRAW_BRACKET

    monkeypatch.setattr(hp, "get_bracket", _fake_get_bracket)
    ctx = _ctx()
    ctx["roster_map"] = dict(_BLACKEDRAW_NAMES)
    hp.get_champion_and_runner_up(ctx)
    assert seen["kind"] == "winners"
