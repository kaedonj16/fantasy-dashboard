"""Tests for the prospect release gate (data_building/rookie_pipeline/
gate.py and scripts/prospect_gate.py): horizon, holdout split,
paired bootstrap, and the beat-draft-slot partial correlation."""

import json
import os
import sys
from datetime import date

import pytest

# The CI lint job installs no scientific stack (only requests /
# beautifulsoup4 / flask), so numpy must be import-or-skipped before
# importing it or the module under test -- otherwise collection raises
# ModuleNotFoundError (a hard error) instead of skipping. Same convention
# as tests/test_playoff_strength_blend.py.
pytest.importorskip("numpy")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_building.rookie_pipeline import gate as G  # noqa: E402
from scripts import prospect_gate as PG  # noqa: E402


class TestHorizon:
    def test_last_completed_season(self):
        assert G.last_completed_nfl_season(date(2026, 11, 29)) == 2025
        assert G.last_completed_nfl_season(date(2026, 2, 1)) == 2025
        # Early January: the 2025 season may still be finishing.
        assert G.last_completed_nfl_season(date(2026, 1, 10)) == 2024

    def test_completed_seasons_capped(self):
        assert G.completed_seasons(2019, 2025) == 4
        assert G.completed_seasons(2023, 2025) == 3
        assert G.completed_seasons(2025, 2025) == 1
        assert G.completed_seasons(2026, 2025) == 0

    def test_per_season_reads_only_completed_years(self):
        # A 2023 rookie on a Nov 2026 run: y4 (2026) is in progress
        # and must not enter, even though the row carries a number.
        row = {"draft_year": 2023, "ppr_y1": 90, "ppr_y2": 120,
               "ppr_y3": 150, "ppr_y4": 40}
        assert G.outcome_per_season(row, 2025) == pytest.approx(120.0)

    def test_cum_needs_explicit_flag(self):
        row = {"draft_year": 2024, "ppr_cum": 300}
        assert G.outcome_per_season(row, 2025) is None
        row["_cum_is_completed"] = True
        assert G.outcome_per_season(row, 2025) == pytest.approx(150.0)


class TestSplit:
    def test_holdout_classes_leave_tuning(self):
        rows = [{"draft_year": y} for y in range(2016, 2026)]
        tune, held = G.split_rows(rows)
        assert {r["draft_year"] for r in held} == set(G.HOLDOUT_CLASSES)
        assert not {r["draft_year"] for r in tune} & set(G.HOLDOUT_CLASSES)
        assert len(tune) + len(held) == len(rows)


class TestCorrelations:
    def test_spearman_ties_and_monotone(self):
        assert G.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
        assert G.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
        # Tied x values share a rank instead of being ordered arbitrarily.
        assert G.spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(
            G.pearson([0.5, 0.5, 2.5, 2.5], [0, 1, 2, 3]))

    def test_partial_is_zero_when_grade_is_just_the_pick(self):
        rng = np.random.default_rng(0)
        slot = rng.normal(size=4000)
        outcome = slot + rng.normal(size=4000)
        grade = slot + 0.01 * rng.normal(size=4000)
        assert abs(G.partial_spearman(grade, outcome, slot)) < 0.05

    def test_partial_positive_when_grade_adds_signal(self):
        rng = np.random.default_rng(1)
        slot = rng.normal(size=4000)
        talent = rng.normal(size=4000)
        outcome = slot + talent + rng.normal(size=4000)
        grade = 0.5 * slot + talent
        assert G.partial_spearman(grade, outcome, slot) > 0.3


class TestBootstrap:
    def test_identical_grades_are_noise(self):
        rng = np.random.default_rng(2)
        g = rng.normal(size=300)
        y = g + rng.normal(size=300)
        d = G.paired_bootstrap_delta(g, g, y, iters=200)
        assert d["delta"] == 0 and d["lo"] == 0 and d["hi"] == 0
        assert G.verdict(d["lo"]) == "NOISE"

    def test_tiny_tweak_is_noise(self):
        # The 3.x pattern: a small reshuffle that moves r by ~.01.
        rng = np.random.default_rng(3)
        y = rng.normal(size=500)
        base = y + 1.4 * rng.normal(size=500)
        cand = base + 0.15 * rng.normal(size=500)
        d = G.paired_bootstrap_delta(base, cand, y, iters=500)
        assert d["lo"] < 0 < d["hi"]
        assert G.verdict(d["lo"]) == "NOISE"

    def test_real_improvement_ships(self):
        rng = np.random.default_rng(4)
        y = rng.normal(size=500)
        base = y + 2.0 * rng.normal(size=500)
        cand = y + 0.8 * rng.normal(size=500)
        d = G.paired_bootstrap_delta(base, cand, y, iters=500)
        assert G.verdict(d["lo"]) == "SHIP"

    def test_seeded_and_deterministic(self):
        rng = np.random.default_rng(5)
        y = rng.normal(size=200)
        a, b = y + rng.normal(size=200), y + rng.normal(size=200)
        assert (G.paired_bootstrap_delta(a, b, y, iters=100)
                == G.paired_bootstrap_delta(a, b, y, iters=100))


class TestPositionMetrics:
    def test_bust_rate_from_tier_and_quantile(self):
        g = [80, 75, 60, 50] * 5
        o = [10, 200, 30, 40] * 5
        m = G.position_metrics(g, o, ["Poor", None, None, None] * 5)
        assert m["bust_source"] == "tier"
        assert m["bust_ge_band"] == pytest.approx(100.0)
        m2 = G.position_metrics(g, o)
        assert m2["bust_source"].startswith("bottom")

    def test_pick_metrics_need_ten_picked(self):
        m = G.position_metrics([1] * 9, [1] * 9, picks=[5] * 9)
        assert "partial_vs_pick" not in m


def _synthetic_frame(n_per_class=30, seed=7):
    rng = np.random.default_rng(seed)
    rows, cand, base = [], {}, {}
    for dy in range(2016, 2026):
        for i in range(n_per_class):
            pos = ("QB", "RB", "WR", "TE")[i % 4]
            talent = rng.normal()
            pick = int(rng.integers(1, 260))
            ys = {f"ppr_y{k}": float(max(0, 100 + 40 * talent
                                         - 10 * np.log(pick)
                                         + 20 * rng.normal()))
                  for k in range(1, 5)}
            name = f"P{dy}_{i}"
            rows.append(dict(name=name, draft_year=dy, position=pos,
                             _prospect={"name": name}, pick=pick, **ys))
            key = f"{name}|{dy}"
            cand[key] = [70 + 10 * talent, pos]
            base[key] = [70 + 10 * talent + 15 * rng.normal(), pos]
    return (rows, {"model_version": "cand", "grades": cand},
            {"model_version": "base", "grades": base})


class TestHarness:
    def test_evaluate_reports_every_position(self):
        rows, cand, base = _synthetic_frame()
        tune, _ = G.split_rows(rows)
        PG.attach_picks(tune, None, allow_fetch=False)
        rep = PG.evaluate(tune, cand, base, 2025, False)
        assert set(rep["positions"]) == {"QB", "RB", "WR", "TE"}
        for m in rep["positions"].values():
            assert m["delta_spearman"]["delta"] > 0
            assert m["partial_vs_pick"] > 0
        # The 2025 class has one completed season: dropped.
        assert rep["dropped"] == 30

    def test_holdout_requires_label(self, tmp_path):
        with pytest.raises(SystemExit):
            PG.main(["--frame", str(tmp_path / "x.json"),
                     "--split", "holdout"])

    def test_holdout_look_is_logged(self, tmp_path, monkeypatch):
        rows, cand, _ = _synthetic_frame()
        frame = tmp_path / "frame.json"
        frame.write_text(json.dumps(rows))
        log = tmp_path / "looks.jsonl"
        monkeypatch.setattr(PG, "LOOKS_LOG", str(log))
        monkeypatch.setattr(PG, "grade_frame", lambda f, d: cand)
        rc = PG.main(["--frame", str(frame), "--split", "holdout",
                      "--label", "test", "--no-fetch"])
        assert rc == 0
        entry = json.loads(log.read_text().strip())
        assert entry["label"] == "test"
        assert entry["holdout_classes"] == list(G.HOLDOUT_CLASSES)

    def test_name_normalizer_for_pick_join(self):
        assert PG._norm("Harold Fannin Jr.") == PG._norm("harold fannin")
        assert PG._norm("Ja'Marr Chase") == "jamarrchase"


def test_verdict_flags_worse():
    assert G.verdict(-0.05, -0.01) == "WORSE"
    assert G.verdict(-0.05, 0.02) == "NOISE"
    assert G.verdict(0.01, 0.05) == "SHIP"
