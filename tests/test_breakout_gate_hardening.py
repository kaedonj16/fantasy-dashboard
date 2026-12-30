"""Hardened champion/challenger adoption gate (2026-12-30 study + addendum).

The old gate compared two gate_metric point estimates on the 2022-2024
footing (n=114) and flipped KEEP/ADOPT between rebuilds. The hardened gate
judges on the expanded graded pool (2016-2024), attaches a paired-bootstrap
interval to the gate difference, and returns HOLD (too close to call) when
the interval covers zero. These tests pin that decision logic on synthetic
rows; the AUC paths need sklearn and are guarded accordingly.
"""
import pytest

pytest.importorskip("pandas")

mh = pytest.importorskip("data_building.breakout_engine.model_health")


def _rows(n_seasons=8, per_season=40, seed=7):
    """Synthetic eval rows: `prob` is the champion's prob, `alt` the
    challenger's. Base signal is weak; hits are ~25%."""
    import random
    rng = random.Random(seed)
    rows_by_season = {}
    for si in range(n_seasons):
        season = 2016 + si
        rows = []
        for i in range(per_season):
            hit = 1 if rng.random() < 0.25 else 0
            rows.append({
                "pid": f"{season}-{i}", "pos": "WR",
                "feats": {f: 50.0 for f in mh.FEATURES},
                "score": 0.5, "prob": 0.25, "hit": hit,
                "prev_ppg": 8.0, "actual_ppg": 12.0 if hit else 6.0,
                "alt": 0.25,
            })
        rows_by_season[season] = rows
    return rows_by_season


def _metrics(rows_by_season, fn):
    return mh.pooled_metrics(rows_by_season, fn)


def _decide(rows_by_season, champ_fn, chal_fn, resamples=300):
    boot = mh.gate_bootstrap(rows_by_season, champ_fn, chal_fn, resamples=resamples)
    verdict, reason = mh.gate_decision(_metrics(rows_by_season, champ_fn),
                                       _metrics(rows_by_season, chal_fn), boot)
    return verdict, reason, boot


def test_gate_eval_seasons_cover_the_expanded_pool():
    assert mh.GATE_EVAL_SEASONS == tuple(range(2016, 2025))


def test_identical_models_hold():
    pytest.importorskip("sklearn")
    rows = _rows()
    verdict, reason, boot = _decide(rows, lambda r: r["prob"], lambda r: r["prob"])
    assert boot["delta"] == pytest.approx(0.0)
    assert boot["ci_low"] <= 0.0 <= boot["ci_high"]
    assert verdict == "HOLD"


def test_clearly_better_challenger_adopts():
    pytest.importorskip("sklearn")
    rows = _rows()
    for rows_s in rows.values():
        for r in rows_s:
            r["alt"] = 0.9 if r["hit"] else 0.1
    verdict, reason, boot = _decide(rows, lambda r: r["prob"], lambda r: r["alt"])
    assert boot["ci_low"] > 0
    assert verdict == "ADOPT"


def test_clearly_worse_challenger_keeps_on_interval():
    pytest.importorskip("sklearn")
    rows = _rows()
    for rows_s in rows.values():
        for r in rows_s:
            # ranking reversed but probs squashed to the base rate, so the
            # Brier stays within tolerance and the KEEP must come from the
            # interval, not the calibration guard
            r["alt"] = 0.24 if r["hit"] else 0.26
    verdict, reason, boot = _decide(rows, lambda r: r["prob"], lambda r: r["alt"])
    assert boot["ci_high"] < 0
    assert verdict == "KEEP"
    assert "CI" in reason


def test_brier_regression_keeps_despite_better_ranking():
    pytest.importorskip("sklearn")
    rows = _rows()
    for rows_s in rows.values():
        for r in rows_s:
            # perfect ranking, terrible calibration: hits ~1.0, misses ~0.99
            r["alt"] = 0.999 if r["hit"] else 0.99
    verdict, reason, boot = _decide(rows, lambda r: r["prob"], lambda r: r["alt"])
    assert boot["delta"] > 0
    assert verdict == "KEEP"
    assert "Brier" in reason


def test_thin_footing_holds_even_for_a_perfect_challenger():
    pytest.importorskip("sklearn")
    rows = _rows(n_seasons=2, per_season=40)  # 80 rows / 2 seasons
    for rows_s in rows.values():
        for r in rows_s:
            r["alt"] = 0.9 if r["hit"] else 0.1
    verdict, reason, boot = _decide(rows, lambda r: r["prob"], lambda r: r["alt"])
    assert verdict == "HOLD"
    assert "footing" in reason


def test_bootstrap_is_deterministic_and_matches_pooled_gate():
    pytest.importorskip("sklearn")
    rows = _rows()
    champ_fn = lambda r: r["prob"]  # noqa: E731
    chal_fn = lambda r: r["alt"]    # noqa: E731
    b1 = mh.gate_bootstrap(rows, champ_fn, chal_fn, resamples=200)
    b2 = mh.gate_bootstrap(rows, champ_fn, chal_fn, resamples=200)
    assert b1["ci_low"] == b2["ci_low"] and b1["ci_high"] == b2["ci_high"]
    # point estimates agree with the pooled_metrics path the CLI prints
    assert b1["champ_gate"] == pytest.approx(
        mh.gate_metric(mh.pooled_metrics(rows, champ_fn)))
    assert b1["chal_gate"] == pytest.approx(
        mh.gate_metric(mh.pooled_metrics(rows, chal_fn)))
    # per-season diagnostics are reported for every loaded season
    assert sorted(b1["per_season"]["champion"]) == sorted(rows)
    assert sorted(b1["per_season"]["challenger"]) == sorted(rows)
