"""DynastyProcess pick priors for the WLS pick solve (2026-12-16).

The pick table audit found bucket priors were circular (pick stats are
computed using the pick table itself), structurally absent for round 5
(pick stats cap at round 4), and SF used a flat x1.5 on the 1QB prior.
DP publishes independent bucket values for both formats in the CSV the
player boards already read; these tests pin:

  1. DP bucket priors load, normalized by the top-ratio pattern, for a
     round-1 AND a round-5 bucket, in both formats.
  2. The SF prior for a DP bucket is DP's 2QB value, not 1QB x 1.5.
  3. A DP-backed bucket counts as a REAL prior, so the [0.75, 1.25]x
     band binds its solve output.
  4. A bucket DP does not publish keeps the old behavior: pick-stats
     fallback (SF at x1.5) or floor-only (None) — never fabricated.
"""
import csv

import pytest

pytest.importorskip("numpy")  # trade_value_model imports numpy at load
pytest.importorskip("pandas")  # value_model_training imports pandas at load
pytest.importorskip("flask")  # utils.utils (via value_model_training) needs flask
pytest.importorskip("bs4")  # utils.utils also imports BeautifulSoup

import numpy as np

from data_building.trade_intel.trade_value_model import (
    _band_pick_values,
    _load_dp_pick_priors,
    _resolve_pick_prior,
)

CSV_HEADER = ["player", "pos", "team", "value_1qb", "value_2qb"]


def _write_dp_csv(tmp_path, rows):
    path = tmp_path / "dynastyprocess_values.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_HEADER)
        w.writerows(rows)
    return path


# DP board top is 10000 in both formats, so with board tops of 1000 the
# normalization scale is exactly 0.1 per format.
PLAYERS = [
    ["Top Player", "WR", "CIN", 10000, 10000],
    ["Other Player", "RB", "DET", 5000, 6000],
]
PICKS = [
    ["2027 Early 1st", "PICK", "", 4101, 5206],
    ["2027 Mid 1st", "PICK", "", 1872, 2317],
    ["2027 Early 5th", "PICK", "", 6, 8],
]


def test_dp_priors_load_round1_and_round5_both_formats(tmp_path):
    path = _write_dp_csv(tmp_path, PLAYERS + PICKS)
    priors = _load_dp_pick_priors(1000.0, 1000.0, path=path)
    assert priors["2027_1_early"] == {"1qb": pytest.approx(410.1),
                                      "sf": pytest.approx(520.6)}
    # Round 5: pick stats can never produce this prior (round cap 4).
    assert priors["2027_5_early"] == {"1qb": pytest.approx(0.6),
                                      "sf": pytest.approx(0.8)}


def test_dp_priors_normalized_by_board_top_ratio(tmp_path):
    path = _write_dp_csv(tmp_path, PLAYERS + PICKS)
    priors = _load_dp_pick_priors(500.0, 2000.0, path=path)
    # 1QB scale 500/10000 = 0.05; SF scale 2000/10000 = 0.2.
    assert priors["2027_1_early"]["1qb"] == pytest.approx(4101 * 0.05)
    assert priors["2027_1_early"]["sf"] == pytest.approx(5206 * 0.2)


def test_dp_priors_missing_file_or_bad_tops(tmp_path):
    assert _load_dp_pick_priors(1000.0, 1000.0,
                                 path=tmp_path / "nope.csv") == {}
    path = _write_dp_csv(tmp_path, PLAYERS + PICKS)
    assert _load_dp_pick_priors(0.0, 1000.0, path=path) == {}


def test_sf_prior_comes_from_dp_2qb_not_flat_1p5(tmp_path):
    path = _write_dp_csv(tmp_path, PLAYERS + PICKS)
    dp = _load_dp_pick_priors(1000.0, 1000.0, path=path)
    sf = _resolve_pick_prior("pick_2027_1_early", "sf", dp, {})
    assert sf == pytest.approx(520.6)
    # The old flat rule would have given 410.1 * 1.5 = 615.15.
    assert sf != pytest.approx(410.1 * 1.5)
    assert _resolve_pick_prior("pick_2027_1_early", "1qb", dp, {}) \
        == pytest.approx(410.1)


def test_dp_bucket_is_banded_as_real_prior(tmp_path):
    path = _write_dp_csv(tmp_path, PLAYERS + PICKS)
    dp = _load_dp_pick_priors(1000.0, 1000.0, path=path)
    prior = _resolve_pick_prior("pick_2027_1_early", "1qb", dp, {})
    has_real = [_resolve_pick_prior("pick_2027_1_early", "1qb", dp, {})
                is not None]
    out = _band_pick_values(np.array([prior * 3.0]), np.array([prior]),
                            has_real, 0.75, 1.25)
    assert out[0] == pytest.approx(prior * 1.25)
    out = _band_pick_values(np.array([prior * 0.1]), np.array([prior]),
                            has_real, 0.75, 1.25)
    assert out[0] == pytest.approx(prior * 0.75)


def test_unpublished_bucket_falls_back_without_fabrication():
    ext = {"2028_1_early": 300.0}
    # No DP entry: pick-stats fallback, SF at the legacy x1.5.
    assert _resolve_pick_prior("pick_2028_1_early", "1qb", {}, ext) \
        == pytest.approx(300.0)
    assert _resolve_pick_prior("pick_2028_1_early", "sf", {}, ext) \
        == pytest.approx(450.0)
    # Nothing anywhere: floor-only (None), never an invented value.
    assert _resolve_pick_prior("pick_2029_3_late", "1qb", {}, ext) is None
    assert _resolve_pick_prior("pick_2029_3_late", "sf", {}, ext) is None
    # Floor-only picks are NOT banded (existing _band_pick_values rule).
    out = _band_pick_values(np.array([999.0]), np.array([50.0]),
                            [False], 0.75, 1.25)
    assert out[0] == pytest.approx(999.0)


def test_dp_wins_over_pick_stats_for_published_bucket(tmp_path):
    path = _write_dp_csv(tmp_path, PLAYERS + PICKS)
    dp = _load_dp_pick_priors(1000.0, 1000.0, path=path)
    ext = {"2027_1_early": 111.0}  # circular pick-stats value
    assert _resolve_pick_prior("pick_2027_1_early", "1qb", dp, ext) \
        == pytest.approx(410.1)
