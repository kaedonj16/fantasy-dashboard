"""Unit tests for utils.pick_score.

Pure logic — no app / DB import — so these run anywhere pytest does.
"""
import pytest

from utils.pick_score import PS_WEIGHTS, compute_pick_score, empirical_slot_allocation, ps_tier_of


# ---- ps_tier_of -----------------------------------------------------------

def test_ps_tier_of_none_without_thresholds():
    assert ps_tier_of(500, []) is None
    assert ps_tier_of(500, None) is None


def test_ps_tier_of_descends():
    thr = [800, 600, 400]
    assert ps_tier_of(900, thr) == 1
    assert ps_tier_of(700, thr) == 2
    assert ps_tier_of(500, thr) == 3
    assert ps_tier_of(100, thr) == 4  # below all -> len+1


# ---- compute_pick_score: contract -----------------------------------------

def _base(**over):
    kw = dict(
        pos="RB", value=5000, vor=2000, tier=2, age=23, rank_change_7d=0,
        avg_pick=10, pick_no=10, max_val=10000, draft_type="startup", is_sf=False,
        need_raw=0.5, qb_count=0, total_picks=180, num_teams=12,
    )
    kw.update(over)
    return kw


def test_returns_int_in_0_100():
    out = compute_pick_score(**_base())
    assert isinstance(out, int)
    assert 0 <= out <= 100


def test_higher_value_scores_higher():
    lo = compute_pick_score(**_base(value=1000, vor=200))
    hi = compute_pick_score(**_base(value=9000, vor=5000))
    assert hi > lo


def test_unknown_draft_type_falls_back_to_startup():
    a = compute_pick_score(**_base(draft_type="startup"))
    b = compute_pick_score(**_base(draft_type="not-a-type"))
    assert a == b


def test_qb_overfill_penalty_in_1qb():
    # Early-round second QB in 1QB is penalized vs. the same pick with no prior QB.
    no_qb = compute_pick_score(**_base(pos="QB", tier=1, qb_count=0, pick_no=5))
    overfill = compute_pick_score(**_base(pos="QB", tier=1, qb_count=1, pick_no=5))
    assert overfill < no_qb


def test_superflex_has_no_qb_penalty():
    one_qb = compute_pick_score(**_base(pos="QB", tier=1, qb_count=1, pick_no=5, is_sf=False))
    sf = compute_pick_score(**_base(pos="QB", tier=1, qb_count=1, pick_no=5, is_sf=True))
    assert sf >= one_qb


def test_overdraft_penalty_hits_saturated_positions():
    # A pick at a position already at its depth target (need_raw=0) grades below
    # the same pick when the position is still a need - the redundancy penalty.
    te_need = compute_pick_score(**_base(pos="TE", need_raw=1.0, pick_no=25))
    te_full = compute_pick_score(**_base(pos="TE", need_raw=0.0, pick_no=25))
    rb_need = compute_pick_score(**_base(pos="RB", need_raw=1.0, pick_no=25))
    rb_full = compute_pick_score(**_base(pos="RB", need_raw=0.0, pick_no=25))
    assert te_full < te_need and rb_full < rb_need
    # Single-start TE is punished harder than multi-start RB at equal saturation.
    assert (te_need - te_full) > (rb_need - rb_full)


def test_overdraft_penalty_tapers_in_late_rounds():
    # A bench body at a full position is normal late, so the penalty fades out.
    early = compute_pick_score(**_base(pos="TE", need_raw=0.0, pick_no=25))
    late = compute_pick_score(**_base(pos="TE", need_raw=0.0, pick_no=175))
    assert late >= early


def test_te_premium_boosts_te():
    plain = compute_pick_score(**_base(pos="TE", tep=0.0))
    tep = compute_pick_score(**_base(pos="TE", tep=1.0))
    assert tep >= plain


def test_six_point_passing_tds_boost_qb_only():
    qb_four = compute_pick_score(**_base(pos="QB", pass_td=4))
    qb_six = compute_pick_score(**_base(pos="QB", pass_td=6))
    rb_four = compute_pick_score(**_base(pos="RB", pass_td=4))
    rb_six = compute_pick_score(**_base(pos="RB", pass_td=6))
    assert qb_six > qb_four
    assert rb_six == rb_four


def test_tier_cliff_boosts_score():
    flat = compute_pick_score(**_base(is_tier_cliff=False))
    cliff = compute_pick_score(**_base(is_tier_cliff=True))
    assert cliff >= flat


def test_none_numeric_fields_do_not_raise():
    out = compute_pick_score(**_base(vor=None, age=None, rank_change_7d=None, avg_pick=None))
    assert 0 <= out <= 100


def test_weights_roughly_normalized():
    # Weights are approximately normalized (not exactly 1.0 by design).
    for row in PS_WEIGHTS.values():
        assert 0.9 <= sum(row.values()) <= 1.1


def test_rookie_momentum_is_down_weighted():
    # Pinned by the draft backtest: a 7-day ranking blip is noise for predicting
    # a rookie's season, so rookie momentum stays low (was 0.06, cut to 0.03).
    # Don't restore it without re-running data_building/run_draft_backtest.py.
    assert PS_WEIGHTS["rookie"]["mom"] <= 0.03


def test_youth_weight_is_the_backtest_winner():
    # 600-league multi-year sweep: youth 0.10 was #1 for rookie (unchanged).
    assert PS_WEIGHTS["rookie"]["youth"] == pytest.approx(0.10)
    # Startup youth was cut by the learning loop (pass 2, 2026-12-02): proven
    # production, not youth, separates startup winners; the freed mass moved
    # to ppg (see the PS_WEIGHTS note in utils/draft.py). Don't restore 0.10
    # without re-running the loop gate in candidate2-results.md.
    assert PS_WEIGHTS["startup"]["youth"] == pytest.approx(0.0477)
    assert PS_WEIGHTS["startup"]["ppg"] == pytest.approx(0.1704)
    # Need was not part of this change.
    assert PS_WEIGHTS["rookie"]["need"] == pytest.approx(0.05)
    assert PS_WEIGHTS["startup"]["need"] == pytest.approx(0.0902)  # renormalized by the pass-2 transfer above
    # Redraft need moved 0.09 -> 0.0821 as a renormalization consequence of the
    # learning-loop ADP +0.10 nudge (2026-12-02): _perturb rescales every other
    # component to hold the row sum, so need was not independently retuned.
    assert PS_WEIGHTS["redraft"]["need"] == pytest.approx(0.0821)


def test_redraft_adp_weight_is_the_learning_loop_winner():
    # Learning loop (2026-12-02): price discipline is redraft's validated
    # separator (corpus + held-out 2025 + harness sweep on 220 frozen leagues,
    # no segment regressed). The shipped redraft row is the ADP +0.10 nudge of
    # the prior table, renormalized to the same 1.04 sum. Don't move it
    # without re-running the sweep in ~/workspace/draft-learning-loop.
    assert PS_WEIGHTS["redraft"]["adp"] == pytest.approx(0.2554)
    assert sum(PS_WEIGHTS["redraft"].values()) == pytest.approx(1.04)


def test_kernel_has_no_live_timing_parameters():
    import inspect
    names = set(inspect.signature(compute_pick_score).parameters)
    leaked = {"wait_penalty", "survive", "survive_pct", "handcuff", "handcuff_bonus",
              "upside", "upside_bonus", "wait_loss"}
    assert not (names & leaked)


def test_vor_is_scarcity_residual_not_a_second_value_copy():
    # Same value, higher VOR/value share (scarcer position) scores higher.
    common = dict(_base(pos="RB", value=5000, need_raw=1.0, max_val=10000))
    scarce = compute_pick_score(**dict(common, vor=4000))
    deep = compute_pick_score(**dict(common, vor=2000))
    assert scarce > deep
    # Same scarcity ratio: VOR no longer re-ranks two close same-position stars
    # the way vor/max_val did. Value still separates them.
    bijan = compute_pick_score(**_base(value=9990, vor=7990, need_raw=1.0, max_val=10000))
    gibbs = compute_pick_score(**_base(value=9800, vor=7800, need_raw=1.0, max_val=10000))
    # Residual shares are 7990/9990 ≈ 7800/9800, so VOR no longer doubles the
    # 190-value gap. The integer grade may even tie.
    assert abs(bijan - gibbs) <= 2


def test_two_te_league_is_not_punished_like_one_te():
    # Dedicated 2-TE start uses the milder multi-slot redundancy penalty.
    one = compute_pick_score(**_base(pos="TE", need_raw=0.0, pick_no=25, starter_slots=1))
    two = compute_pick_score(**_base(pos="TE", need_raw=0.0, pick_no=25, starter_slots=2))
    assert two > one


def test_empirical_superflex_is_filled_by_best_available_qb():
    players = ([{"position": "QB", "value": 1000-i} for i in range(24)]
               + [{"position": "WR", "value": 700-i} for i in range(40)]
               + [{"position": "RB", "value": 650-i} for i in range(40)]
               + [{"position": "TE", "value": 400-i} for i in range(20)])
    allocation = empirical_slot_allocation(
        players, ["QB", "RB", "RB", "WR", "WR", "TE", "SUPER_FLEX"], 12
    )
    assert allocation["QB"] == 2.0


def test_empirical_flex_responds_to_player_pool_strength():
    pool = ([{"position": "QB", "value": 500}] * 12
            + [{"position": "RB", "value": 400}] * 24
            + [{"position": "WR", "value": 900}] * 36
            + [{"position": "TE", "value": 300}] * 12)
    allocation = empirical_slot_allocation(pool, ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX"], 12)
    assert allocation["WR"] == 3.0
    assert allocation["RB"] == 2.0


# ---- depth_slope override (tunable depth normalization) --------------------

def _late_pick(**over):
    base = dict(pos="WR", value=3000, vor=1000, tier=4, age=25, rank_change_7d=0,
                avg_pick=120, pick_no=120, max_val=10000, draft_type="startup",
                is_sf=False, need_raw=0.5, qb_count=0, total_picks=180, num_teams=12,
                ppg_norm=0.4)
    base.update(over)
    return compute_pick_score(**base)


def test_depth_slope_default_matches_shipped():
    # None (default) must equal the shipped 0.44 slope exactly — this is what
    # keeps the JS<->Python parity test valid.
    assert _late_pick() == _late_pick(depth_slope=0.44)


def test_depth_slope_steeper_lifts_late_picks():
    # A steeper slope boosts later picks more (the fix direction for the mid/late
    # round dip). Shipped 0.44 < steeper 0.70 for a deep pick.
    assert _late_pick(depth_slope=0.70) > _late_pick()


def test_depth_slope_leaves_first_pick_unchanged():
    # At pick 1 depth is ~0, so par is ~1.0 regardless of slope.
    assert _late_pick(pick_no=1, avg_pick=1, depth_slope=0.70) == \
           _late_pick(pick_no=1, avg_pick=1)


def test_untrusted_adp_does_not_manufacture_elite_steal():
    """A 0-value, ~0-PPG player with selected-only ADP 57 at pick 136 must not
    grade like an elite steal (the Jam Miller / Tanner Koziol rec bug)."""
    junk = compute_pick_score(
        pos="RB", value=0, vor=0, tier=None, age=22, rank_change_7d=0,
        avg_pick=57.8, pick_no=136, max_val=10000, draft_type="redraft",
        is_sf=False, need_raw=1.0, qb_count=0, total_picks=192, num_teams=12,
        ppg_norm=0.05,
    )
    real = compute_pick_score(
        pos="RB", value=6000, vor=2000, tier=2, age=24, rank_change_7d=0,
        avg_pick=57.8, pick_no=136, max_val=10000, draft_type="redraft",
        is_sf=False, need_raw=1.0, qb_count=0, total_picks=192, num_teams=12,
        ppg_norm=0.7,
    )
    assert junk < 70
    assert real > junk
    # Same player with no ADP should not be punished relative to the junk ADP.
    no_adp = compute_pick_score(
        pos="RB", value=0, vor=0, tier=None, age=22, rank_change_7d=0,
        avg_pick=None, pick_no=136, max_val=10000, draft_type="redraft",
        is_sf=False, need_raw=1.0, qb_count=0, total_picks=192, num_teams=12,
        ppg_norm=0.05,
    )
    assert abs(junk - no_adp) <= 15
