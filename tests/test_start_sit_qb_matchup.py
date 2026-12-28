"""QB matchup tiebreaker widened to +/-5% (2026-12-03).

The matchup residual shipped at +/-2% for every position on
2026-11-07. The variant backtests over the Thursday boards widened
the QB band to +/-5%: below the locked tier a QB start is a streaming
decision, and the matchup is the part of that decision the score most
under-weights.

Evidence: 2026 W6-W12 points Spearman .210 -> .217 (both split halves
up, tier hit .561 -> .573), and the points gain repeated across
2022-2025 at the same size (pooled .311 -> .319, up in 3 of 4
seasons). Honest caveat: the tier hit rate did NOT follow it across
years (pooled .636 -> .630) — this is a points-correlation change.

Two sibling winners from the same 2026 run were cut after the
multi-year check and are deliberately NOT here: the RB season-heavy
base (points Spearman down in 3 of 4 prior seasons, pooled
.426 -> .420) and the TE opportunity-share factor (pooled wash,
.265 -> .265). RB/WR/TE keep the +/-2% band: widening graded as
noise at WR and negative at TE.
"""
import pytest

from utils.start_sit_score import compute_start_score


def test_qb_matchup_tiebreaker_is_five_percent():
    s_easy, easy, _ = compute_start_score(
        20.0, position="QB", def_rank=1, def_total=32)
    s_hard, hard, _ = compute_start_score(
        20.0, position="QB", def_rank=32, def_total=32)
    assert easy["matchup"] == 1.05
    assert hard["matchup"] == 0.95
    assert s_easy == pytest.approx(21.0)
    assert s_hard == pytest.approx(19.0)


def test_qb_matchup_scales_linearly_with_ease():
    # Quarter of the way up the ease range: 0.95 + 0.25 * 0.10.
    _, factors, _ = compute_start_score(
        20.0, position="QB", def_rank=24, def_total=32)
    # ease = (32 - 24) / 31 = 8/31
    assert factors["matchup"] == pytest.approx(
        round(0.95 + (8.0 / 31.0) * 0.10, 3))


def test_qb_matchup_midpoint_is_neutral():
    # def_rank 17 of 33 sits exactly mid-range: ease 0.5, factor 1.0.
    _, factors, _ = compute_start_score(
        20.0, position="QB", def_rank=17, def_total=33)
    assert factors["matchup"] == 1.0


def test_non_qb_matchup_stays_two_percent():
    # An unstacked call (no position) keeps the shipped +-2% band.
    _, easy, _ = compute_start_score(20.0, def_rank=1, def_total=32)
    _, hard, _ = compute_start_score(20.0, def_rank=32, def_total=32)
    assert easy["matchup"] == 1.02
    assert hard["matchup"] == 0.98


def test_stacked_non_qb_positions_have_no_matchup_leg():
    # 2026-12-28 per-position stacks: RB/WR/TE dropped the matchup
    # tiebreaker (it graded neutral-to-negative at those positions on
    # the graded Weeks 7-15 snapshots); QB alone keeps it.
    for pos in ("RB", "WR", "TE"):
        _, easy, _ = compute_start_score(
            20.0, position=pos, def_rank=1, def_total=32)
        _, hard, _ = compute_start_score(
            20.0, position=pos, def_rank=32, def_total=32)
        assert easy["matchup"] == 1.0, pos
        assert hard["matchup"] == 1.0, pos


def test_qb_matchup_stays_a_tiebreaker_not_a_hammer():
    # Even at +/-5% a real projection gap survives: the better QB
    # against the toughest defense (20.0 * 0.95 = 19.0) still beats
    # the lesser QB against the softest (18.0 * 1.05 = 18.9).
    s_best_tough, _, _ = compute_start_score(
        20.0, position="QB", def_rank=32, def_total=32)
    s_worse_soft, _, _ = compute_start_score(
        18.0, position="QB", def_rank=1, def_total=32)
    assert s_best_tough > s_worse_soft


def test_qb_matchup_can_still_be_forced_off():
    s, factors, _ = compute_start_score(
        20.0, position="QB", def_rank=1, def_total=32,
        apply_matchup=False)
    assert factors["matchup"] == 1.0
    assert s == 20.0


def test_qb_matchup_missing_ranks_stay_neutral():
    # The tiebreaker never invents a matchup.
    for kwargs in ({}, {"def_rank": 1}, {"def_total": 32},
                   {"def_rank": 0, "def_total": 32},
                   {"def_rank": 1, "def_total": 1}):
        _, factors, _ = compute_start_score(
            20.0, position="QB", **kwargs)
        assert factors["matchup"] == 1.0, kwargs
