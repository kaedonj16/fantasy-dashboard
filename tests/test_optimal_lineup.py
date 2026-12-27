"""Unit tests for utils.optimal_lineup.compute_optimal_lineup.

Pure logic — no app / DB import — so these run anywhere pytest does.
"""
from utils.optimal_lineup import analyze_lineup, compute_optimal_lineup
from dashboard_services.pages.optimal_page import verified_completed_weeks


def test_single_position_slots_pick_top_scorers():
    pts = {"a": 20, "b": 5, "c": 15, "d": 1}
    pos = {"a": "QB", "b": "QB", "c": "RB", "d": "RB"}
    roster = ["QB", "RB"]
    starters, total = compute_optimal_lineup(pts, pos, roster, list(pts))
    assert starters == {"a", "c"}
    assert total == 35.0


def test_flex_takes_best_remaining_rb_wr_te():
    # One RB, one WR slot, plus a FLEX. FLEX should grab the best leftover.
    pts = {"rb1": 30, "rb2": 25, "wr1": 20, "te1": 10}
    pos = {"rb1": "RB", "rb2": "RB", "wr1": "WR", "te1": "TE"}
    roster = ["RB", "WR", "FLEX"]
    starters, total = compute_optimal_lineup(pts, pos, roster, list(pts))
    # RB slot -> rb1, WR slot -> wr1, FLEX -> rb2 (25 > te1 10)
    assert starters == {"rb1", "wr1", "rb2"}
    assert total == 75.0


def test_super_flex_can_take_a_qb():
    pts = {"qb1": 28, "qb2": 22, "rb1": 18}
    pos = {"qb1": "QB", "qb2": "QB", "rb1": "RB"}
    roster = ["QB", "SUPER_FLEX"]
    starters, total = compute_optimal_lineup(pts, pos, roster, list(pts))
    # QB slot -> qb1, SUPER_FLEX -> qb2 (22 > rb1 18)
    assert starters == {"qb1", "qb2"}
    assert total == 50.0


def test_sflex_alias_equivalent_to_super_flex():
    pts = {"qb1": 28, "qb2": 22, "rb1": 18}
    pos = {"qb1": "QB", "qb2": "QB", "rb1": "RB"}
    a = compute_optimal_lineup(pts, pos, ["QB", "SUPER_FLEX"], list(pts))
    b = compute_optimal_lineup(pts, pos, ["QB", "SFLEX"], list(pts))
    assert a == b


def test_missing_points_treated_as_zero():
    pts = {"a": 10}  # b has no entry
    pos = {"a": "RB", "b": "RB"}
    starters, total = compute_optimal_lineup(pts, pos, ["RB"], ["a", "b"])
    assert starters == {"a"}
    assert total == 10.0


def test_not_enough_players_fills_what_it_can():
    pts = {"a": 10}
    pos = {"a": "QB"}
    starters, total = compute_optimal_lineup(pts, pos, ["QB", "RB", "WR"], ["a"])
    assert starters == {"a"}
    assert total == 10.0


def test_no_double_counting_across_slots():
    # A player eligible for both RB and FLEX must not be counted twice.
    pts = {"rb1": 30}
    pos = {"rb1": "RB"}
    starters, total = compute_optimal_lineup(pts, pos, ["RB", "FLEX"], ["rb1"])
    assert starters == {"rb1"}
    assert total == 30.0


def test_empty_roster_returns_empty():
    starters, total = compute_optimal_lineup({"a": 10}, {"a": "RB"}, [], ["a"])
    assert starters == set()
    assert total == 0.0


def test_case_insensitive_positions_and_slots():
    pts = {"a": 20, "b": 15}
    pos = {"a": "qb", "b": "rb"}
    starters, total = compute_optimal_lineup(pts, pos, ["qb", "flex"], list(pts))
    assert starters == {"a", "b"}
    assert total == 35.0


def test_complete_actual_is_optimizer_candidate_and_adjustment_is_separate():
    result = analyze_lineup({"a": 7.2, "b": 18.4}, {"a": "WR", "b": "WR"},
                            ["WR"], ["a", "b"], ["a"], official_total=8.2)
    assert result["complete"] is True
    assert (result["actual"], result["optimal"], result["missed"]) == (7.2, 18.4, 11.2)
    assert result["official_total"] == 8.2
    assert sum(group["gain"] for group in result["groups"]) == result["missed"]


def test_unknown_position_bench_player_does_not_block_week():
    # Real case (League of Greatness, Dec 2026): a depth RB missing from the
    # players index sat on one roster's bench all season; his unknown
    # position zeroed that team's EFF / Max PF even though he never started.
    scores = {"qb": 20.0, "rb1": 12.0, "rb2": 9.0, "ghost": 30.0}
    pos = {"qb": "QB", "rb1": "RB", "rb2": "RB"}  # ghost has no position
    result = analyze_lineup(scores, pos, ["QB", "RB"], list(scores), ["qb", "rb1"])
    assert result["complete"] is True
    assert result["unknown_positions"] == ["ghost"]
    assert result["unknown_nonstarters"] == ["ghost"]
    assert result["unknown_starters"] == []
    # Optimal is computed from known players only: ghost's 30 cannot slot.
    assert result["actual"] == 32.0
    assert result["optimal"] == 32.0
    assert "ghost" not in result["optimal_assignment"]


def test_unknown_position_starter_still_blocks_week():
    scores = {"qb": 20.0, "ghost": 12.0, "rb1": 9.0}
    pos = {"qb": "QB", "rb1": "RB"}  # ghost started but has no position
    result = analyze_lineup(scores, pos, ["QB", "RB"], list(scores), ["qb", "ghost"])
    assert result["complete"] is False
    assert result["unknown_starters"] == ["ghost"]
    assert result["unknown_nonstarters"] == []


def test_team_week_with_unknown_bench_player_completes():
    from utils.optimal_lineup import analyze_team_week

    rows = [{"roster_id": 2, "players": ["qb", "rb1", "ghost"],
             "starters": ["qb", "rb1"],
             "players_points": {"qb": 20.0, "rb1": 12.0, "ghost": 30.0},
             "points": 32.0}]
    players = {"qb": {"pos": "QB", "name": "Q"}, "rb1": {"pos": "RB", "name": "R"}}
    out = analyze_team_week(rows, 2, players, ["QB", "RB"], week=3)
    assert out["complete"] is True
    assert out["actual"] == out["optimal"] == 32.0
    assert out["unknown_nonstarters"] == ["ghost"]


def test_missing_score_is_unknown_but_zero_is_complete():
    missing = analyze_lineup({"a": 0.0}, {"a": "RB", "b": "RB"}, ["RB"], ["a", "b"], ["a"])
    assert missing["complete"] is False
    assert missing["missing_scores"] == ["b"]
    zero = analyze_lineup({"a": 0.0}, {"a": "RB"}, ["RB"], ["a"], ["a"])
    assert zero["complete"] is True
    assert zero["actual"] == zero["optimal"] == 0.0


def test_negative_starter_still_fills_required_slot():
    result = analyze_lineup({"bad": -3.0}, {"bad": "K"}, ["K"], ["bad"], ["bad"])
    assert result["complete"] is True
    assert result["actual"] == -3.0
    assert result["optimal"] == -3.0
    assert result["optimal_assignment"] == ["bad"]


def test_superflex_chain_reconciles_as_one_group():
    scores = {"qb1": 20, "qb2": 19, "rb1": 18, "rb2": 5}
    pos = {"qb1": "QB", "qb2": "QB", "rb1": "RB", "rb2": "RB"}
    result = analyze_lineup(scores, pos, ["QB", "RB", "SUPER_FLEX"], list(scores),
                            ["qb1", "rb2", "rb1"])
    assert result["optimal"] >= result["actual"]
    assert len(result["groups"]) == 1
    assert result["groups"][0]["gain"] == result["missed"]


def test_equal_score_tie_retains_actual_starter():
    result = analyze_lineup({"a": 10, "b": 10}, {"a": "WR", "b": "WR"},
                            ["WR"], ["b", "a"], ["a"])
    assert result["optimal_assignment"] == ["a"]
    assert result["groups"] == []


def test_completed_week_selection_uses_final_status_and_keeps_playoffs():
    class FrameStub:
        def __init__(self, rows):
            self._rows = rows
            self.empty = not rows
            self.columns = set().union(*(row.keys() for row in rows)) if rows else set()

        def to_dict(self, orient):
            assert orient == "records"
            return list(self._rows)

    current = FrameStub([{"week": 1, "finalized": True}, {"week": 2, "finalized": False}])
    assert verified_completed_weeks(current) == [1]
    historical = FrameStub([{"week": 14, "finalized": True}, {"week": 15, "finalized": True}])
    assert verified_completed_weeks(historical) == [14, 15]
    assert verified_completed_weeks(None, season_complete=True,
                                    matchups_by_week={1: [], 17: []}) == [1, 17]


def test_large_roster_search_is_bounded_by_starter_slots():
    # Regression: a player-bitmask search grows as 2**roster_size and caused the
    # complete CI shard to time out on deep dynasty rosters.
    points = {f"wr{i}": float(i) for i in range(40)}
    positions = {pid: "WR" for pid in points}
    starters, total = compute_optimal_lineup(
        points, positions, ["WR", "WR", "FLEX"], list(points),
    )
    assert starters == {"wr37", "wr38", "wr39"}
    assert total == 114.0


def test_kicker_and_defense_aliases_are_legal_and_zero_is_authoritative():
    scores = {"k": 0.0, "dst": 12.0, "bench_dst": 4.0}
    positions = {"k": "PK", "dst": "D/ST", "bench_dst": "DST"}
    result = analyze_lineup(scores, positions, ["K", "DEF"], list(scores), ["k", "dst"])
    assert result["complete"] is True
    assert result["actual"] == result["optimal"] == 12.0
    assert result["missing_scores"] == []


def test_solver_matches_brute_force_on_random_small_cases():
    # The DP solver was rewritten to carry backpointers instead of copying
    # the full assignment tuple per transition (waiver evaluation calls it
    # thousands of times per request). Pin it against an exhaustive search
    # over every legal slot assignment on deterministic random cases,
    # including tied scores and missing-score players.
    import itertools
    import random

    from utils.lineups import assign_optimal_lineup
    from utils.lineup_slots import slot_eligible_positions

    rng = random.Random(20261022)
    pos_pool = ["QB", "RB", "WR", "TE", "K", "DEF"]
    slot_sets = [
        ["QB", "RB", "WR", "TE", "FLEX"],
        ["QB", "RB", "RB", "WR", "TE", "SUPER_FLEX"],
        ["RB", "WR", "FLEX", "K", "DEF"],
    ]
    for _ in range(120):
        n = rng.randint(3, 8)
        pids = [f"p{i}" for i in range(n)]
        positions = {p: rng.choice(pos_pool) for p in pids}
        pts = {}
        for p in pids:
            if rng.random() < 0.15:
                continue
            pts[p] = rng.choice([0, 5, 10, 10, 12.5, -2, 20])
        slots = rng.choice(slot_sets)
        got = assign_optimal_lineup(pts, positions, slots, pids)
        # Brute force: choose an ordered assignment of distinct scored
        # players to slots (or leave a slot empty), maximise filled count,
        # then total.
        scored = [p for p in pids if p in pts]
        best = None
        for combo in itertools.product([None] + scored, repeat=len(slots)):
            chosen = [c for c in combo if c is not None]
            if len(set(chosen)) != len(chosen):
                continue
            if any(c is not None and positions[c] not in slot_eligible_positions(s)
                   for c, s in zip(combo, slots)):
                continue
            key = (len(chosen), sum(pts[c] for c in chosen))
            if best is None or key > best:
                best = key
        assert got["filled"] == best[0]
        assert got["total"] == round(best[1], 2)
        assert got["starters"] <= set(scored)
        assert len(got["starters"]) == got["filled"]
        assert sum(pts[p] for p in got["starters"]) == got["total"]
