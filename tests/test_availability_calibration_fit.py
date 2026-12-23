"""Tests for the Student C availability calibration fit (Batch 7A).

The end-to-end test runs on SYNTHETIC drafts generated in-test by
data_building/make_batch7_synthetic_fixture.py's DGP (true slot spread is
1.8x the model's sigma, so a correct fit must beat the shipped knots on
held-out drafts). Synthetic data proves the harness; it says nothing about
the real corpus, which needs the prod picks export (see the module
docstring in data_building/availability_calibration_fit.py).
"""
import random

from data_building import availability_calibration_fit as fit
from data_building import make_batch7_synthetic_fixture as synth


# ── pure pieces ─────────────────────────────────────────────────────────────

def test_normal_cdf_matches_known_values():
    assert abs(fit.normal_cdf(0.0) - 0.5) < 1e-3
    assert abs(fit.normal_cdf(1.0) - 0.8413) < 1e-3
    assert abs(fit.normal_cdf(-1.96) - 0.025) < 1e-3


def test_shipped_calibration_mirrors_js_table():
    # Knot points of the hand-drawn table in static/draft_board_core.js.
    assert fit.shipped_calibrate(57, "redraft", False) == 25
    assert fit.shipped_calibrate(57, "startup", True) == 36
    assert fit.shipped_calibrate(100, "redraft", False) == 60
    assert fit.shipped_calibrate(0, "startup", False) == 0
    # Rookie bypasses calibration in production today.
    assert fit.shipped_calibrate(57, "rookie", True) == 57


def test_apply_knots_interpolates_like_js():
    knots = [[0, 0], [50, 20], [100, 80]]
    assert fit.apply_knots(knots, 50) == 20
    assert fit.apply_knots(knots, 25) == 10
    assert fit.apply_knots(knots, 100) == 80


def test_isotonic_is_nondecreasing_and_weighted():
    xs = [0, 10, 20, 30]
    ys = [50.0, 20.0, 40.0, 30.0]   # violations at both steps
    out = fit.isotonic_nondecreasing(xs, ys, [1, 1, 1, 1])
    assert out == sorted(out)
    assert abs(out[0] - 35.0) < 1e-9 and abs(out[-1] - 35.0) < 1e-9


def test_split_is_deterministic_and_disjoint():
    a = fit.split_of("draft-123", 0.3, 42)
    assert a == fit.split_of("draft-123", 0.3, 42)
    assert a in ("train", "heldout")


def test_aggregator_brier_perfect_and_worst():
    agg = fit.Aggregator()
    for _ in range(10):
        agg.add(100.0, 1)
        agg.add(0.0, 0)
    assert agg.brier() == 0.0
    agg2 = fit.Aggregator()
    agg2.add(100.0, 0)
    assert agg2.brier() == 1.0


# ── end-to-end on synthetic drafts (labeled synthetic; see module docstring) ─

def _small_export():
    rng = random.Random(7)
    drafts, adp = [], []
    counter = 0
    for draft_type, sf, teams, rounds, n_drafts in (
            ("startup", True, 12, 8, 60), ("rookie", False, 12, 4, 60),
            ("redraft", True, 12, 8, 20)):
        pool = synth.build_pool(rng, draft_type, teams, rounds)
        for p in pool:
            adp.append({"player_id": p["player_id"], "draft_type": draft_type,
                        "season": 2025, "is_superflex": sf, "num_teams": teams,
                        "avg_pick": p["avg_pick"], "std_pick": 0,
                        "sample_size": 500})
        for _ in range(n_drafts):
            counter += 1
            drafts.append({
                "draft_id": f"test-synth-{counter}", "season": 2025,
                "draft_type": draft_type, "is_superflex": sf,
                "num_teams": teams,
                "picks": synth.simulate_draft(rng, pool, teams * rounds)})
    return {"drafts": drafts, "adp": adp}


def test_fit_on_synthetic_beats_shipped_and_gates_per_segment():
    report = fit.run(_small_export(), min_drafts=50)
    segs = report["segments"]
    # The two sufficiently-sampled synthetic segments fit and pass: the DGP
    # is overconfident by construction, so isotonic must win held-out.
    for seg in ("startup_sf", "rookie_1qb"):
        entry = segs[seg]
        assert entry["sufficient"]
        assert entry["gate_pass"] is True
        cand = entry["metrics"]["candidate_heldout"]
        ship = entry["metrics"]["shipped_heldout"]
        assert cand["brier"] < ship["brier"]
        assert cand["reliability_err"] < ship["reliability_err"]
        ys = [y for _x, y in entry["candidate_knots"]]
        assert ys == sorted(ys)  # candidate knots are monotone
    # Rookie gets its OWN fit (today it bypasses calibration entirely).
    assert "rookie_1qb" in report["candidate_knots"]
    # The 20-draft segment is below the minimum: reported, never fitted.
    assert segs["redraft_sf"]["sufficient"] is False
    assert "redraft_sf" not in report["candidate_knots"]
    assert report["gate"]["all_fitted_segments_pass"] is True
