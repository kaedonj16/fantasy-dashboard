"""Superflex QB cross-position leg for start-score solves (2026-12-23).

The bug: in a Superflex league the optimal solver (and the Start/Sit
Advise seating) compared a QB's raw start score directly against an
RB/WR/TE's for the SUPER_FLEX seat. Start score is a within-position
rating whose QB legs are the least reliable on the site (Weeks 6-12
audit: QB score/points correlation .22 vs RB .44), so a QB projected
15.3 whose score was discounted to ~11 lost the seat to an RB
projected 13.2 scoring ~13.4 -- the solver benched the higher-
projected QB in the format built for starting a second QB.

The fix (utils.lineups.superflex_solver_scores /
superflex_qb_cross_position_value, opt-in via superflex_proj_map):
in a Superflex lineup a QB's solver value is re-anchored to his
projection, with the score's deviation from projection clamped to
+/-5%. 1QB solves and solves without a projection map (projections,
historical actuals) are unchanged.
"""
import pytest

from utils.lineups import (
    assign_optimal_lineup,
    compute_optimal_lineup,
    projection_upgrades,
    seat_flex_starts,
    superflex_qb_cross_position_value,
    superflex_solver_scores,
)

SF_SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "SUPER_FLEX", "BN", "BN"]
ONE_QB_SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "BN", "BN"]

POS = {
    "qb1": "QB", "qb2": "QB",
    "rb1": "RB", "rb2": "RB", "rb3": "RB",
    "wr1": "WR", "wr2": "WR", "wr3": "WR",
    "te1": "TE",
}
ALL = list(POS)

# The reported shape, generic players: QB2 projects MORE than the RB
# but his start score is discounted far below it.
SCORES = {
    "qb1": 20.0, "qb2": 11.0,
    "rb1": 16.0, "rb2": 14.0, "rb3": 13.4,
    "wr1": 15.0, "wr2": 13.0, "wr3": 14.5,
    "te1": 11.0,
}
PROJ = {
    "qb1": 21.0, "qb2": 15.3,
    "rb1": 16.5, "rb2": 14.2, "rb3": 13.2,
    "wr1": 15.5, "wr2": 13.1, "wr3": 14.8,
    "te1": 11.2,
}


def _sf_assignment(scores, proj):
    return assign_optimal_lineup(
        scores, POS, SF_SLOTS, ALL, superflex_proj_map=proj)


def test_qb_keeps_superflex_seat_over_lower_projected_rb():
    # Starter-set level: the solver rotates interchangeable slots, so
    # the claim is qb2 starts (his only seat is SUPER_FLEX) and the
    # player he beat for it is not what pushed him out.
    out = _sf_assignment(SCORES, PROJ)
    assert "qb2" in out["starters"]


def test_without_proj_map_raw_score_bug_is_unchanged():
    # No opt-in: the historical/projection solver path is byte-identical
    # (this is the old, wrong-on-scores assignment, kept for callers
    # solving on real points).
    out = assign_optimal_lineup(SCORES, POS, SF_SLOTS, ALL)
    assert "qb2" not in out["starters"]


def test_weak_qb_still_loses_superflex_to_elite_rb():
    scores = dict(SCORES, qb2=7.0, rb3=18.0)
    proj = dict(PROJ, qb2=8.0, rb3=18.0)
    out = _sf_assignment(scores, proj)
    assert "qb2" not in out["starters"] and "rb3" in out["starters"]


def test_top_qb_never_loses_to_mid_rb():
    scores = dict(SCORES, qb2=22.0)
    proj = dict(PROJ, qb2=24.0)
    out = _sf_assignment(scores, proj)
    assert out["assignment"][out["slots"].index("SUPER_FLEX")] == "qb2"


def test_qb_leg_is_band_clamped_not_always_start_qb():
    # Score far above projection is also clamped: the leg keeps only
    # +/-5% of the score's own signal in either direction.
    assert superflex_qb_cross_position_value(20.0, 10.0) == pytest.approx(10.5)
    assert superflex_qb_cross_position_value(5.0, 10.0) == pytest.approx(9.5)
    assert superflex_qb_cross_position_value(10.3, 10.0) == pytest.approx(10.3)
    # Unusable inputs fall back to the raw score; a zero projection
    # (no game) never resurrects a score.
    assert superflex_qb_cross_position_value(11.0, 0.0) == 11.0
    assert superflex_qb_cross_position_value(11.0, None) == 11.0


def test_solver_scores_noop_without_superflex_or_proj():
    scores = dict(SCORES)
    assert superflex_solver_scores(scores, POS, ONE_QB_SLOTS, PROJ) is scores
    assert superflex_solver_scores(scores, POS, SF_SLOTS, None) is scores
    assert superflex_solver_scores(scores, POS, SF_SLOTS, {}) is scores


def test_solver_scores_only_moves_qbs():
    out = superflex_solver_scores(dict(SCORES), POS, SF_SLOTS, PROJ)
    for pid, val in SCORES.items():
        if POS[pid] == "QB":
            continue
        assert out[pid] == val
    # qb2: 15.3 * clamp(11/15.3 -> 0.95) ; qb1 ratio .952 is inside the band.
    assert out["qb2"] == pytest.approx(15.3 * 0.95)
    assert out["qb1"] == pytest.approx(20.0)


def test_1qb_lineup_unchanged_by_leg():
    scores = dict(SCORES)
    proj = dict(PROJ)
    plain = assign_optimal_lineup(scores, POS, ONE_QB_SLOTS, ALL)
    legged = assign_optimal_lineup(
        scores, POS, ONE_QB_SLOTS, ALL, superflex_proj_map=proj)
    assert legged["assignment"] == plain["assignment"]
    assert legged["total"] == plain["total"]


def test_op_alias_superflex_also_legs():
    slots = ["QB", "RB", "WR", "TE", "OP", "BN"]
    pos = {"qb1": "QB", "qb2": "QB", "rb1": "RB", "wr1": "WR", "te1": "TE"}
    scores = {"qb1": 20.0, "qb2": 11.0, "rb1": 13.4, "wr1": 12.0, "te1": 9.0}
    proj = {"qb1": 21.0, "qb2": 15.3, "rb1": 13.2, "wr1": 12.1, "te1": 9.2}
    out = assign_optimal_lineup(scores, pos, slots, list(pos),
                                superflex_proj_map=proj)
    assert out["assignment"][out["slots"].index("SUPER_FLEX")] == "qb2"


def test_compute_optimal_lineup_passthrough():
    starters, _total = compute_optimal_lineup(
        SCORES, POS, SF_SLOTS, ALL, superflex_proj_map=PROJ)
    assert "qb2" in starters


def test_projection_upgrades_superflex_qb_not_displaced_in_solver():
    # projection_upgrades pairs same-position only, but its solver set
    # decides the pairs: with the leg, the SF QB stays in the optimal
    # set, so no phantom room is manufactured for the RB.
    starters = ["qb1", "rb1", "rb2", "wr1", "wr2", "te1", "wr3", "qb2"]
    swaps = projection_upgrades(
        starters, ALL, SCORES, POS, SF_SLOTS, min_gain=0.5,
        superflex_proj_map=PROJ)
    assert all(s["out"] != "qb2" for s in swaps)


def test_seat_flex_starts_uses_sf_score_for_superflex_pool():
    def row(pid, score, sf=None):
        r = {"player_id": pid, "_score": score, "start": False,
             "on_bye": False, "flex_eligible": False}
        if sf is not None:
            r["sf_score"] = sf
        return r

    positions_out = {
        "QB": [row("qb1", 20.0), row("qb2", 11.0, sf=14.5)],
        "RB": [row("rb1", 16.0), row("rb2", 14.0), row("rb3", 13.4)],
        "WR": [row("wr1", 15.0)],
        "TE": [row("te1", 11.0)],
    }
    # Dedicated starters already flagged by the caller, as in Advise.
    for pos, n in (("QB", 1), ("RB", 2), ("WR", 1), ("TE", 1)):
        for p in positions_out[pos][:n]:
            p["start"] = True
    reqs = {"QB": 1, "RB": 2, "WR": 1, "TE": 1, "SUPER_FLEX": 1}
    seat_flex_starts(positions_out, reqs)
    qb2 = positions_out["QB"][1]
    rb3 = positions_out["RB"][2]
    assert qb2["start"] and qb2["flex_slot"] == "SUPER_FLEX"
    assert not rb3["start"]
