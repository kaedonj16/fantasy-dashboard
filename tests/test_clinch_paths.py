"""Focused tests for compute_clinch_paths (Clinch Scenarios).

The engine enumerates every completion of the remaining schedule and
seeds each one with the site's real seeding (utils.standings
playoff_seed_order: division winners are seeds 1 and 2 only, then
record, division record, PF). A path "holds" only when the outcome is
true in EVERY completion consistent with this week's results named in
it, so the conditions are guarantees, not odds.

PF honesty: future PF cannot be known, so the enumeration holds each
team's PF at today's value and future tiebreaks resolve in today's PF
order, exactly like the site's projected Playoff Picture. On top of
that, the 70 point rule pins when a path may lean on that held order
silently: a PF gap beyond 70 is locked, but a path whose guarantee
turns on a tiebreak inside the gap carries an explicit points
condition (a margin on a head to head loss, or a stay-ahead segment),
so a PF dependent path is never presented as cleaner than it is.

The module skips where utils.standings cannot import (the lint shard
installs a minimal dependency set); the integration environment runs
every test.
"""
import pytest

try:
    from utils.standings import playoff_seed_order  # noqa: F401
except Exception:
    pytest.skip("utils.standings unavailable in this environment",
                allow_module_level=True)

from data_building.playoff_scenarios import compute_clinch_paths


def _team(rid, wins, pf, division=None, div_record=None):
    return {
        "roster_id": rid, "wins": wins, "ties": 0, "pf": float(pf),
        "pa": 0.0, "division": division, "div_record": div_record,
    }


def _paths(entry, kind):
    for tg in entry.get("targets") or []:
        if tg["kind"] == kind:
            return tg["paths"]
    return None


def _norm(path):
    out = []
    for c in path:
        if c["kind"] == "self":
            out.append(("self", c["result"]))
            if c.get("margin_below") is not None:
                out.append(("margin", c["margin_rid"], c["margin_below"]))
        elif c["kind"] == "points":
            out.append(("points", c["roster_id"], c["lead"]))
        else:
            out.append(("loss", c["roster_id"]))
    return tuple(out)


def _normset(paths):
    return {_norm(p) for p in paths or []}


# ---------------------------------------------------------------------------
# League A: 8 teams, 2 divisions, final week. Division winners take
# seeds 1 and 2 only; teams 5 and 6 are tied on wins and split by
# division record (team 6 ahead), which the old wins-then-PF seeding
# got backwards.
# ---------------------------------------------------------------------------

def _league_a():
    teams = [
        _team(1, 10, 1700, 1, (4, 1, 0)),
        _team(2, 10, 1650, 2, (4, 1, 0)),
        _team(3, 9, 1600, 1, (3, 2, 0)),
        _team(4, 8, 1550, 2, (3, 2, 0)),
        _team(5, 8, 1500, 1, (2, 3, 0)),
        _team(6, 8, 1450, 2, (3, 2, 0)),
        _team(7, 5, 1200, 1, (1, 4, 0)),
        _team(8, 4, 1100, 2, (0, 5, 0)),
    ]
    matchups = {14: [(1, 3), (2, 4), (5, 6), (7, 8)]}
    return teams, matchups


def _clinch_a():
    teams, matchups = _league_a()
    return compute_clinch_paths(teams, matchups, 4, n_byes=2, divisions=True)


def test_league_a_show_and_counts():
    res = _clinch_a()
    assert res["show"] is True
    assert res["exact"] is True
    assert res["week"] == 14
    assert res["counts"] == {
        "can_clinch": 4, "bye_race": 2,
        "can_be_eliminated": 4, "already_clinched": 2,
    }
    assert sorted(res["eliminated"]) == [7, 8]


def test_division_winners_are_seeds_1_and_2_only():
    res = _clinch_a()
    teams = res["teams"]
    assert teams[1]["seed"] == 1
    assert teams[2]["seed"] == 2
    # Wildcards follow in seed order with no seed skipped: team 6 (8
    # wins, better division record) seeds ahead of team 5 (8 wins).
    assert teams[3]["seed"] == 3
    assert teams[4]["seed"] == 4
    assert teams[6]["seed"] == 5
    assert teams[5]["seed"] == 6
    assert teams[7]["seed"] == 7
    assert teams[8]["seed"] == 8


def test_first_seed_minimal_alternative_paths():
    res = _clinch_a()
    first = _paths(res["teams"][1], "first")
    # Two distinct one-result paths, and nothing longer: a path that
    # merely adds results to a working one is not minimal. Both paths
    # lean on the PF tiebreak against team 2 (level on wins and
    # division record, team 1 ahead by 50, inside the reachable gap),
    # so each also carries the stay-ahead points condition.
    assert _normset(first) == {
        (("self", "win"), ("points", 2, 50.0)),
        (("loss", 2), ("points", 2, 50.0)),
    }


def test_first_seed_path_can_require_two_results():
    res = _clinch_a()
    first = _paths(res["teams"][2], "first")
    assert _normset(first) == {
        (("self", "win"), ("loss", 1)),
    }


def test_win_and_in_and_lose_and_out():
    res = _clinch_a()
    entry = res["teams"][4]
    assert entry["status"] == "alive"
    assert _normset(_paths(entry, "berth")) == {(("self", "win"),)}
    assert _normset(entry["eliminated_if"]) == {(("self", "loss"),)}


def test_needed_loss_in_own_game_is_not_double_counted():
    # Team 5 plays team 6: team 5's win already IS team 6's loss, so no
    # path for team 5 may also name team 6 losing as a second condition.
    res = _clinch_a()
    entry = res["teams"][5]
    berth = _paths(entry, "berth")
    assert _normset(berth) == {(("self", "win"), ("loss", 4))}
    for path in berth:
        assert all(c.get("roster_id") != 6 for c in path)
    for path in entry["eliminated_if"]:
        assert all(c.get("roster_id") != 6 for c in path)


def test_already_clinched_bye_status():
    res = _clinch_a()
    assert res["teams"][1]["status"] == "clinched_bye"
    assert res["teams"][2]["status"] == "clinched_bye"


def test_already_eliminated_teams_have_no_scenarios():
    res = _clinch_a()
    for rid in (7, 8):
        entry = res["teams"][rid]
        assert entry["status"] == "eliminated"
        assert entry["targets"] == []
        assert entry["eliminated_if"] == []


# ---------------------------------------------------------------------------
# League B: 6 teams, no divisions, 4 playoff spots, 2 byes. The top
# four have all secured a berth; the bye is what is left to clinch.
# ---------------------------------------------------------------------------

def _league_b(pf3=1300):
    teams = [
        _team(1, 9, 1500), _team(2, 8, 1400), _team(3, 8, pf3),
        _team(4, 7, 1200), _team(5, 5, 1100), _team(6, 4, 1000),
    ]
    return teams, {14: [(1, 6), (2, 3), (4, 5)]}


def test_bye_clinch_path_for_clinched_team():
    teams, matchups = _league_b()
    res = compute_clinch_paths(teams, matchups, 4, n_byes=2, divisions=False)
    assert res["show"] is True
    entry = res["teams"][2]
    assert entry["status"] == "clinched"
    assert _normset(_paths(entry, "bye")) == {(("self", "win"),)}
    # The berth is already secured, so no berth line is offered.
    assert _paths(entry, "berth") is None


def test_locked_one_seed_note():
    teams, matchups = _league_b()
    res = compute_clinch_paths(teams, matchups, 4, n_byes=2, divisions=False)
    entry = res["teams"][1]
    assert entry["status"] == "clinched_bye"
    assert entry["targets"] == []
    assert entry["note"] == "locked"


def test_seeding_only_note():
    teams, matchups = _league_b()
    res = compute_clinch_paths(teams, matchups, 4, n_byes=2, divisions=False)
    entry = res["teams"][4]
    assert entry["status"] == "clinched"
    assert entry["targets"] == []
    assert entry["eliminated_if"] == []
    assert entry["note"] == "seeding_only"


def test_paths_turn_on_held_pf_order():
    # With today's PF order (team 1 ahead of team 3), team 3 cannot take
    # the 1 seed this week: tied on wins, it loses the PF tiebreak in
    # every completion. Flip today's PF and the path appears. This pins
    # the held-PF behavior: paths are exactly as strong as today's PF
    # order, never stronger.
    teams, matchups = _league_b()
    res = compute_clinch_paths(teams, matchups, 4, n_byes=2, divisions=False)
    assert _paths(res["teams"][3], "first") is None

    teams, matchups = _league_b(pf3=1600)
    res = compute_clinch_paths(teams, matchups, 4, n_byes=2, divisions=False)
    assert _normset(_paths(res["teams"][3], "first")) == {
        (("self", "win"), ("loss", 1)),
    }


# ---------------------------------------------------------------------------
# League C: 4 teams, 2 playoff spots, no byes. Team 2 plays team 3, so
# each one's loss is the other's win.
# ---------------------------------------------------------------------------

def test_head_to_head_loser_is_out_without_double_count():
    teams = [
        _team(1, 10, 1500), _team(2, 8, 1400),
        _team(3, 8, 1300), _team(4, 3, 1000),
    ]
    res = compute_clinch_paths(teams, {14: [(1, 4), (2, 3)]}, 2,
                               n_byes=0, divisions=False)
    assert res["show"] is True
    for rid in (2, 3):
        entry = res["teams"][rid]
        assert _normset(_paths(entry, "berth")) == {(("self", "win"),)}
        assert _normset(entry["eliminated_if"]) == {(("self", "loss"),)}
    assert res["teams"][1]["status"] == "clinched"
    assert res["teams"][4]["status"] == "eliminated"
    assert res["eliminated"] == [4]


# ---------------------------------------------------------------------------
# The 70 point rule: a clinch path that leans on a PF tiebreak against
# a team within POINTS_GAP_LIMIT carries an explicit points condition.
# A gap beyond the limit is locked, so the path stays pure results.
# ---------------------------------------------------------------------------

from data_building.playoff_scenarios import POINTS_GAP_LIMIT


def test_points_gap_limit_is_70():
    assert POINTS_GAP_LIMIT == 70.0


def _league_d(pf_rival):
    # Team 2 (8 wins, PF 1500) plays team 3 head to head. Team 4
    # (8 wins) takes the last berth on wins if it wins, so team 2's
    # loss only survives when team 4 also loses, and then the berth
    # turns on the PF tiebreak against team 3.
    teams = [
        _team(1, 11, 2000), _team(2, 8, 1500), _team(3, 7, pf_rival),
        _team(4, 8, 1420), _team(5, 3, 900), _team(6, 3, 800),
    ]
    return teams, {14: [(2, 3), (4, 5), (1, 6)]}


def test_narrow_loss_clinch_path_exists_head_to_head():
    # Team 2 leads team 3 by 50 PF, inside the reachable gap: the
    # berth can be clinched by losing narrowly to team 3 (plus a
    # team 4 loss). The old held-PF engine could only state this as a
    # stay-ahead condition on some other path; the margin path is a
    # genuinely new, sufficient path whose only extra condition is
    # the margin itself.
    teams, matchups = _league_d(1450)
    res = compute_clinch_paths(teams, matchups, 2, n_byes=0, divisions=False)
    entry = res["teams"][2]
    assert entry["status"] == "alive"
    berth = _paths(entry, "berth")
    assert _normset(berth) == {
        (("self", "win"),),
        (("self", "loss"), ("margin", 3, 50.0), ("loss", 4)),
    }


def test_gap_over_limit_stays_pure_results():
    # Same league with the PF gap at 100: the tiebreak is locked, so
    # no margin and no points condition anywhere on team 2's paths.
    teams, matchups = _league_d(1400)
    res = compute_clinch_paths(teams, matchups, 2, n_byes=0, divisions=False)
    berth = _paths(res["teams"][2], "berth")
    assert _normset(berth) == {
        (("self", "win"),),
        (("loss", 4),),
    }
    for path in berth:
        assert all(c["kind"] != "points" for c in path)
        assert all(c.get("margin_below") is None for c in path)


def _league_e(pf_rival):
    # Team 2 (8 wins, PF 1500) and team 3 (8 wins) chase one berth
    # behind locked team 1, but do not play each other: team 2's win
    # only holds if it stays ahead of team 3 on points.
    teams = [
        _team(1, 10, 2000), _team(2, 8, 1500), _team(3, 8, pf_rival),
        _team(4, 7, 1550), _team(5, 3, 900), _team(6, 3, 800),
    ]
    return teams, {14: [(2, 4), (3, 5), (1, 6)]}


def test_stay_ahead_points_segment_when_not_head_to_head():
    teams, matchups = _league_e(1460)
    res = compute_clinch_paths(teams, matchups, 2, n_byes=0, divisions=False)
    berth = _paths(res["teams"][2], "berth")
    assert _normset(berth) == {
        (("self", "win"), ("points", 3, 40.0)),
    }


def test_stay_ahead_segment_dropped_beyond_the_limit():
    teams, matchups = _league_e(1400)
    res = compute_clinch_paths(teams, matchups, 2, n_byes=0, divisions=False)
    berth = _paths(res["teams"][2], "berth")
    assert _normset(berth) == {(("self", "win"),)}


# ---------------------------------------------------------------------------
# Gating: no exact enumeration, no surface.
# ---------------------------------------------------------------------------

def test_out_of_window_returns_no_show():
    teams = [_team(i + 1, 8 - (i % 3), 1500 - 10 * i) for i in range(8)]
    matchups = {
        wk: [(1, 2), (3, 4), (5, 6), (7, 8)] for wk in range(8, 15)
    }
    res = compute_clinch_paths(teams, matchups, 4, n_byes=2, divisions=False)
    assert res["show"] is False


def test_too_many_games_for_exact_mode_returns_no_show():
    teams = [_team(i + 1, 9 - (i // 2), 1800 - 40 * i) for i in range(12)]
    week = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
    matchups = {12: week, 13: week, 14: week}
    res = compute_clinch_paths(teams, matchups, 6, n_byes=2, divisions=False)
    assert res["show"] is False
    assert res["exact"] is False
