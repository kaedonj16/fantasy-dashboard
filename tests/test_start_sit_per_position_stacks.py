"""Per-position start-score stacks, QB/WR calibration-band cutoffs and
close-call gating (Phase 3, 2026-12-28).

The stacks were ablated on the graded 2026 Weeks 7-15 live snapshots
(64 graded roster-weeks, 1,855 within-position pairs): each position
keeps only the core legs that beat the raw projection order at that
position. These tests pin the selection and the leg gating in
``compute_start_score`` so a future stack change is a deliberate edit,
not a drift.
"""
from dashboard_services import start_sit_tracking as trk
from utils.start_sit import (
    CLOSE_CALL_WIN_PROB_BAND,
    POSITION_STACKS,
    close_call_in_band,
    compute_start_score,
)


def _score(pos, **kw):
    kw.setdefault("position", pos)
    score, factors, _ = compute_start_score(12.0, **kw)
    return score, factors


# ---------------------------------------------------------------------------
# Stack selection
# ---------------------------------------------------------------------------

def test_position_stacks_selection():
    assert POSITION_STACKS["QB"] == frozenset({"blend", "form", "matchup"})
    assert POSITION_STACKS["RB"] == frozenset({"blend", "form"})
    assert POSITION_STACKS["WR"] == frozenset({"roletrend"})
    assert POSITION_STACKS["TE"] == frozenset()


def test_qb_keeps_blend_form_and_matchup():
    base, _ = _score("QB")
    blended, _ = _score("QB", last4_ppg=20.0, last4_games=4)
    assert blended > base  # form blend lifts the base toward last-4
    formed, f = _score("QB", recent_ppg=26.0, season_ppg=20.0)
    assert f["form"] > 1.0 and formed > base
    matched, f = _score("QB", def_rank=1, def_total=32)
    assert f["matchup"] > 1.0 and matched > base


def test_rb_drops_usage_matchup_and_role_trend():
    base, _ = _score("RB")
    used, f = _score("RB", usage_delta=3.0, usage_season_avg=10.0)
    assert f["usage"] == 1.0 and used == base
    matched, f = _score("RB", def_rank=32, def_total=32)
    assert f["matchup"] == 1.0 and matched == base
    trended, f = _score("RB", snap_trend=0.16)
    assert f["role_trend"] == 1.0 and trended == base
    # The legs RB keeps still move the score.
    formed, f = _score("RB", recent_ppg=16.0, season_ppg=12.0)
    assert f["form"] > 1.0 and formed > base
    blended, _ = _score("RB", last4_ppg=20.0, last4_games=4)
    assert blended > base


def test_wr_keeps_only_role_trend():
    base, _ = _score("WR")
    blended, f = _score("WR", last4_ppg=20.0, last4_games=4)
    assert f["base"] == 12.0 and blended == base  # no form blend at WR
    formed, f = _score("WR", recent_ppg=16.0, season_ppg=12.0)
    assert f["form"] == 1.0 and formed == base
    used, f = _score("WR", usage_delta=2.0, usage_season_avg=8.0)
    assert f["usage"] == 1.0 and used == base
    matched, f = _score("WR", def_rank=32, def_total=32)
    assert f["matchup"] == 1.0 and matched == base
    trended, f = _score("WR", snap_trend=0.16)
    assert f["role_trend"] > 1.0 and trended > base


def test_te_runs_no_core_leg():
    base, _ = _score("TE")
    blended, f = _score("TE", last4_ppg=20.0, last4_games=4)
    assert f["base"] == 12.0 and blended == base
    formed, f = _score("TE", recent_ppg=16.0, season_ppg=12.0)
    assert f["form"] == 1.0 and formed == base
    used, f = _score("TE", usage_delta=2.0, usage_season_avg=8.0)
    assert f["usage"] == 1.0 and used == base
    matched, f = _score("TE", def_rank=32, def_total=32)
    assert f["matchup"] == 1.0 and matched == base
    trended, f = _score("TE", snap_trend=0.16)
    assert f["role_trend"] == 1.0 and trended == base


def test_unlisted_position_keeps_full_stack():
    # Positions with no stack entry (here a WR-like flex label the map
    # does not name) run every leg, exactly as before the stacks.
    _, f = _score("FLEX", recent_ppg=16.0, season_ppg=12.0,
                  usage_delta=2.0, usage_season_avg=8.0)
    assert f["form"] > 1.0


def test_non_core_factors_still_apply_at_stacked_positions():
    # Vegas is not a stack leg: it still moves a WR score.
    _, f = _score("WR", implied_total=30.0)
    assert f["vegas"] != 1.0
    # The bust floor is not a stack leg either: it still moves a TE.
    _, f = _score("TE", bust_rate=0.0)
    assert f["floor"] > 1.0


# ---------------------------------------------------------------------------
# Close-call gating
# ---------------------------------------------------------------------------

def test_close_call_band_edges():
    assert CLOSE_CALL_WIN_PROB_BAND == (0.35, 0.65)
    assert close_call_in_band(0.35)
    assert close_call_in_band(0.5)
    assert close_call_in_band(0.65)
    assert not close_call_in_band(0.349)
    assert not close_call_in_band(0.651)
    assert not close_call_in_band(0.9)
    assert not close_call_in_band(None)
    assert not close_call_in_band("close")


# ---------------------------------------------------------------------------
# Per-position calibration-band cutoffs
# ---------------------------------------------------------------------------

def test_score_band_default_cutoffs_unchanged():
    assert trk._score_band(95) == "90-100"
    assert trk._score_band(85) == "80-89"
    assert trk._score_band(75) == "70-79"
    assert trk._score_band(65) == "60-69"
    assert trk._score_band(59) == "Under 60"
    assert trk._score_band(None) is None
    # Positions without re-derived cutoffs keep the shared bands.
    assert trk._score_band(95, "K") == "90-100"
    assert trk._score_band(95, "DEF") == "90-100"


def test_score_band_rb_cutoffs():
    # RB's derivation lands on the WR cutoffs (see start_sit_tracking).
    assert trk._score_band(99, "RB") == "98-100"
    assert trk._score_band(97, "RB") == "78-97"
    assert trk._score_band(58, "RB") == "58-77"
    assert trk._score_band(57, "RB") == "37-57"
    assert trk._score_band(36, "RB") == "Under 37"


def test_score_band_te_cutoffs():
    assert trk._score_band(97, "TE") == "96-100"
    assert trk._score_band(95, "TE") == "76-95"
    assert trk._score_band(56, "TE") == "56-75"
    assert trk._score_band(55, "TE") == "39-55"
    assert trk._score_band(38, "TE") == "Under 39"


def test_score_band_qb_cutoffs():
    assert trk._score_band(95, "QB") == "88-100"
    assert trk._score_band(88, "QB") == "88-100"
    assert trk._score_band(87, "QB") == "78-87"
    assert trk._score_band(71, "QB") == "71-77"
    assert trk._score_band(70, "QB") == "49-70"
    assert trk._score_band(48, "QB") == "Under 49"


def test_score_band_wr_cutoffs():
    assert trk._score_band(99, "WR") == "98-100"
    assert trk._score_band(97, "WR") == "78-97"
    assert trk._score_band(58, "WR") == "58-77"
    assert trk._score_band(57, "WR") == "37-57"
    assert trk._score_band(36, "WR") == "Under 37"


def test_band_sort_key_orders_highest_first():
    labels = ["Under 37", "37-57", "98-100", "58-77", "78-97"]
    ordered = sorted(labels, key=trk._band_sort_key, reverse=True)
    assert ordered == ["98-100", "78-97", "58-77", "37-57", "Under 37"]
    legacy = ["60-69", "Under 60", "90-100", "70-79", "80-89"]
    ordered = sorted(legacy, key=trk._band_sort_key, reverse=True)
    assert ordered == ["90-100", "80-89", "70-79", "60-69", "Under 60"]
