"""Fail-closed postseason derivation (Kaedon, 2026-12-21): "If it
can't tell what I'm in I don't want to manufacture it."

Two live bugs drove this:

- Two Warrens, One Cup (ESPN): the strip read TOILET BOWL · FINAL
  while the card body said Season over / Eliminated. ESPN
  materializes consolation rounds as they are played, so the losers
  bracket in hand held only round 1 -- counting its rounds
  manufactured a "Final" out of round 1, and alive/posture were
  derived from the winners bracket independently of the strip.
- Rebuild from Hell (Sleeper 1312054460171718656): a losers-bracket
  BYE rendered nothing -- no strip, blank footer, posture
  Eliminated -- because playoff_alive came from the winners bracket
  only and the bye's opponent was direct (no feeding game).

Rules pinned here: a strip / seed / bye / feeding game / placement
renders only on a positively confirmed bracket state; ambiguous or
inferred states (feeder-only or future-only appearance, placement
games, partial brackets) yield no postseason state at all; alive and
posture come from the SAME confirmed state as the strip.
"""
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from utils.standings import postseason_card_info  # noqa: E402
from dashboard_services import portfolio_board as pb  # noqa: E402


# ── Real brackets: League of Greatness (Sleeper, fetched live) ─────
# Winners: 5-team field, seeds 1/2 (rosters 1/8) bye into round 2.
# Losers: rosters 6/7 play round 1; roster 10 (Kaedon, 3-11, 9 seed)
# enters round 2 DIRECTLY against roster 2 -- a toilet-bowl bye with
# no feeding game. p=1 matches are the finals, p=3 the placement
# games, exactly as Sleeper serves them.

def _sleeper_winners():
    return [
        {"m": 1, "r": 1, "l": None, "w": None, "t1": 9, "t2": 4},
        {"m": 2, "r": 2, "l": None, "w": None, "t1": 1, "t2": None,
         "t2_from": {"w": 1}},
        {"m": 3, "r": 2, "l": None, "w": None, "t1": 8, "t2": 5},
        {"p": 1, "m": 4, "r": 3, "l": None, "w": None, "t1": None,
         "t2": None, "t2_from": {"w": 3}, "t1_from": {"w": 2}},
        {"p": 3, "m": 5, "r": 3, "l": None, "w": None, "t1": None,
         "t2": None, "t2_from": {"l": 3}, "t1_from": {"l": 2}},
    ]


def _sleeper_losers():
    return [
        {"m": 1, "r": 1, "l": None, "w": None, "t1": 6, "t2": 7},
        {"m": 2, "r": 2, "l": None, "w": None, "t1": 3, "t2": None,
         "t2_from": {"w": 1}},
        {"m": 3, "r": 2, "l": None, "w": None, "t1": 10, "t2": 2},
        {"p": 1, "m": 4, "r": 3, "l": None, "w": None, "t1": None,
         "t2": None, "t2_from": {"w": 3}, "t1_from": {"w": 2}},
        {"p": 3, "m": 5, "r": 3, "l": None, "w": None, "t1": None,
         "t2": None, "t2_from": {"l": 3}, "t1_from": {"l": 2}},
    ]


def test_rebuild_from_hell_toilet_bye_is_confirmed():
    info = postseason_card_info(
        _sleeper_winners(), _sleeper_losers(), 10, 1)
    assert info is not None
    assert info["kind"] == "losers"
    assert info["is_bye"] is True
    assert info["eliminated"] is False
    assert info["placement"] is None
    # No feeding game feeds his match; the opponent is direct and
    # confirmed, and must be what the footer can show.
    assert info["feeding_match"] is None
    assert info["next_opponent_rid"] == "2"


def test_winners_bye_still_confirmed_on_real_shape():
    info = postseason_card_info(
        _sleeper_winners(), _sleeper_losers(), 1, 1)
    assert info["kind"] == "winners"
    assert info["is_bye"] is True
    assert info["feeding_match"]["m"] == 1
    assert info["feeding_advances"] == "winner"


# ── Bug 1: partial ESPN ladder must not manufacture a Final ────────

def _espn_partial_losers():
    # ESPN consolation ladder mid-playoffs (real captured shape,
    # league 252353 2026): only round 1 has materialized, every game
    # undecided. Counting these rounds called round 1 the "Final".
    return [
        {"r": 1, "m": 68, "t1": 1, "t2": 8, "t1_from": None,
         "t2_from": None, "w": None, "l": None},
        {"r": 1, "m": 69, "t1": 13, "t2": 4, "t1_from": None,
         "t2_from": None, "w": None, "l": None},
        {"r": 1, "m": 70, "t1": 10, "t2": 12, "t1_from": None,
         "t2_from": None, "w": None, "l": None},
    ]


def test_partial_bracket_round_label_is_numbered_not_final():
    info = postseason_card_info([], _espn_partial_losers(), 1, 1)
    assert info is not None
    assert info["kind"] == "losers"
    assert info["round"] == 1
    assert info["round_label"] == "Round 1"
    assert info["placement"] is None


def test_eliminated_team_in_losers_feeders_gets_no_final_strip():
    # Team 7 LOST its decided round-1 losers game and shows up only
    # in a later placement game's slots. No current losers matchup,
    # no final: no postseason state may be manufactured from the
    # feeder/placement appearance.
    losers = [
        {"r": 1, "m": 1, "t1": 7, "t2": 8, "w": 8, "l": 7},
        {"r": 1, "m": 2, "t1": 9, "t2": 10, "w": 9, "l": 10},
        {"p": 3, "r": 2, "m": 3, "t1": 7, "t2": 10, "w": None,
         "l": None, "t1_from": {"l": 1}, "t2_from": {"l": 2}},
        {"r": 2, "m": 4, "t1": 8, "t2": 9, "w": None, "l": None},
    ]
    info = postseason_card_info([], losers, 7, 2)
    assert info is None or (
        info["placement"] is None and info["round_label"] != "Final")


def test_future_only_appearance_is_unknown_not_a_round_claim():
    # Won round 1 (decided) and is named directly in a round-3 match
    # posted early, with no round-2 match in the data and the current
    # round at 2: the old "future" branch claimed the round-3 label.
    # Fail-closed: unknown.
    winners = [
        {"r": 1, "m": 1, "t1": 5, "t2": 6, "w": 5, "l": 6},
        {"r": 2, "m": 2, "t1": 3, "t2": 4, "w": None, "l": None},
        {"r": 3, "m": 9, "t1": 5, "t2": None, "t2_from": {"w": 2},
         "w": None, "l": None},
    ]
    assert postseason_card_info(winners, [], 5, 2) is None


def test_won_earlier_round_next_unposted_is_not_eliminated():
    # Won his decided round-1 game; round 2 is not in the data yet
    # (ESPN posts rounds as they are played). Absence from the
    # current round is not elimination.
    winners = [
        {"r": 1, "m": 1, "t1": 5, "t2": 6, "w": 5, "l": 6},
        {"r": 1, "m": 2, "t1": 3, "t2": 4, "w": 3, "l": 4},
        {"r": 1, "m": 3, "t1": 7, "t2": 9, "w": 7, "l": 9},
        {"r": 1, "m": 4, "t1": 8, "t2": 11, "w": 8, "l": 11},
        {"r": 2, "m": 5, "t1": 7, "t2": 8, "w": None, "l": None},
    ]
    assert postseason_card_info(winners, [], 5, 2) is None


def test_confirmed_elimination_still_reads_eliminated():
    # Positive control: a decided loss, no later appearance, is a
    # confirmed elimination (the state the season-over body renders).
    winners = [
        {"r": 1, "m": 1, "t1": 5, "t2": 6, "w": 6, "l": 5},
        {"r": 1, "m": 2, "t1": 3, "t2": 4, "w": 3, "l": 4},
        {"r": 2, "m": 3, "t1": 6, "t2": 3, "w": None, "l": None},
    ]
    info = postseason_card_info(winners, [], 5, 2)
    assert info is not None and info["eliminated"] is True


# ── Alive / posture come from the same confirmed state ────────────

def _started(rows, current_week=0, playoff_week_start=None):
    if rows and (rows[0] or {}).get("is_complete"):
        return True
    return bool(playoff_week_start and current_week
                and current_week >= playoff_week_start)


def _install_app(monkeypatch, rows, champ=()):
    fake = SimpleNamespace(
        _playoff_sim_cached=lambda ctx, platform, block=False: rows,
        _championship_sim_cached=lambda ctx, platform, prows: list(champ),
        _playoffs_started=_started,
    )
    monkeypatch.setitem(sys.modules, "app", fake)


def _ctx(**over):
    ctx = {
        "league_id": "1312054460171718656",
        "resolved_league_id": "1312054460171718656",
        "season": 2026,
        "current_week": 15,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 5},
        "rosters": [],
    }
    ctx.update(over)
    return ctx


def test_toilet_bye_summary_state_is_alive_not_eliminated(monkeypatch):
    rows = [{"roster_id": "10", "playoff_pct": 0.0, "is_complete": True}]
    champ = [{"roster_id": "10", "title_pct": 0.0}]
    _install_app(monkeypatch, rows, champ)
    brackets = {"winners": _sleeper_winners(), "losers": _sleeper_losers()}
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season: brackets[kind],
    )
    out = pb.playoff_state_for_ctx(_ctx(), "sleeper", "10")
    assert out["playoffs_started"] is True
    assert out["postseason_kind"] == "losers"
    assert out["postseason_is_bye"] is True
    # The winners-bracket-only alive read said False for this team;
    # the confirmed losers-bye state must win, and posture must
    # follow it even at zero title odds.
    assert out["alive"] is True
    assert pb.playoff_posture_for(
        alive=out["alive"], title_pct=out["title_pct"]) == (
            "Alive", "contend")


def test_posture_zero_title_eliminates_only_when_not_alive():
    assert pb.playoff_posture_for(alive=True, title_pct=0.0) == (
        "Alive", "contend")
    assert pb.playoff_posture_for(alive=False, title_pct=0.0) == (
        "Eliminated", "longshot")
    assert pb.playoff_posture_for(alive=None, title_pct=0.0) == (
        "Eliminated", "longshot")
    # Unchanged title-driven reads for alive teams.
    assert pb.playoff_posture_for(alive=True, title_pct=25.0) == (
        "Contend", "contend")
    assert pb.playoff_posture_for(alive=True, title_pct=2.0) == (
        "Long Shot", "longshot")
