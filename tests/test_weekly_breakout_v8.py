"""weekly-v8 behavior pins: routes-leg removal, profile-match tiering
(brief Step 3), first-down quality legs (brief Step 4), and the
player_weekly_metrics air-yards / first-down columns that feed them.

The routes leg read routes / team_dropbacks inputs the production
metrics table dropped on 2026-10-05 while carrying the largest WR/TE
role weights (.40/.45 of current role, .35 of role change). v8 removes
the leg outright - no proxy is substituted - and redistributes the
weight over the surviving signals (the isolated 2022-2025 cache
backtest: redistribution beat zeroing on precision(useful), .572 vs
.522, the harness's product-value read).
"""
import pytest

pytest.importorskip("pandas")

from data_building.breakout_engine import weekly_breakout as wb  # noqa: E402


def wk(week, snap, share, tgt, pts=6.0, **extra):
    row = {"week": week, "snap_pct": snap, "target_share": share,
           "targets": tgt, "carries": 0, "ppr_pts": pts}
    row.update(extra)
    return row


WR = {"player_id": "w", "position": "WR", "season": 2026, "years_exp": 1}
RB = {"player_id": "r", "position": "RB", "season": 2026, "years_exp": 1}
TE = {"player_id": "t", "position": "TE", "season": 2026, "years_exp": 2}


# ---------------------------------------------------------------------------
# routes leg removal
# ---------------------------------------------------------------------------

def test_no_routes_signals_even_when_rows_carry_routes_data():
    rows = [wk(1, 25, 8, 2, routes=10, team_dropbacks=35),
            wk(2, 28, 9, 3, routes=11, team_dropbacks=36),
            wk(3, 70, 24, 8, routes=31, team_dropbacks=38),
            wk(4, 72, 25, 8, routes=33, team_dropbacks=39)]
    for player in (WR, TE):
        res = wb.score_player(player, rows, cutoff_week=4)
        assert "routes_pg" not in res["signals"]
        assert "route_participation" not in res["signals"]
        assert "routes_pg" not in res["coverage"]["expected"]
    rb_rows = [wk(1, 25, 0, 1, routes=5, team_dropbacks=35, carries=6),
               wk(2, 28, 0, 1, routes=6, team_dropbacks=36, carries=7),
               wk(3, 70, 0, 2, routes=20, team_dropbacks=38, carries=16),
               wk(4, 72, 0, 2, routes=22, team_dropbacks=39, carries=17)]
    res = wb.score_player(RB, rb_rows, cutoff_week=4)
    assert "routes_pg" not in res["signals"]


def test_role_weights_sum_to_one_after_redistribution():
    for table in (wb.ROLE_CHANGE_WEIGHTS, wb.CURRENT_ROLE_WEIGHTS):
        for position, weights in table.items():
            assert abs(sum(weights.values()) - 1.0) < 1e-9, (position, weights)
            assert not any("route" in key for key in weights)


def test_routes_labels_kept_for_historical_rows_only():
    # Pre-v8 stored snapshots carry routes signals; the label map keeps
    # rendering them even though the engine no longer produces them.
    assert wb._SIGNAL_LABELS["routes_pg"] == ("Routes/game", "")
    assert wb._SIGNAL_LABELS["route_participation"] == (
        "Route participation", "%")


# ---------------------------------------------------------------------------
# profile legs (played-weeks aggregation)
# ---------------------------------------------------------------------------

def test_profile_legs_played_weeks_aggregation():
    rows = [
        {"targets": 8, "target_share": 25, "rec_air_yards": 60,
         "air_yards_share": 28, "snaps": 40, "team_snaps": 65},
        {"targets": 9, "target_share": 25, "rec_air_yards": 65,
         "air_yards_share": 29, "snaps": 42, "team_snaps": 65},
    ]
    legs = wb._profile_legs(rows)
    assert legs["adj_target_share"] == pytest.approx(25.0)
    assert legs["adj_air_share"] == pytest.approx(28.51, abs=0.01)
    assert legs["snap_share"] == pytest.approx(82 / 130 * 100)


def test_profile_legs_unavailable_when_a_producing_week_lacks_share():
    legs = wb._profile_legs([{"targets": 5, "target_share": None}])
    assert legs["adj_target_share"] is None
    # A zero-target week contributes nothing and does not poison the leg.
    legs = wb._profile_legs([{"targets": 0, "target_share": 0},
                             {"targets": 8, "target_share": 25}])
    assert legs["adj_target_share"] == pytest.approx(25.0)


def _matched_wr_rows():
    shares = [16, 17, 18, 20, 22, 24, 26, 28, 29, 30]
    tgts = [5, 5, 6, 6, 7, 8, 9, 9, 10, 10]
    airs = [40, 44, 48, 52, 58, 64, 70, 76, 82, 88]
    air_shares = [24, 25, 26, 27, 28, 29, 30, 31, 32, 33]
    pprs = [5, 6, 6, 7, 8, 9, 10, 12, 13, 14]
    snaps = [50, 52, 55, 58, 62, 66, 70, 74, 77, 80]
    return [wk(i + 1, snaps[i], shares[i], tgts[i], pprs[i],
               rec_air_yards=airs[i], air_yards_share=air_shares[i])
            for i in range(10)]


def test_matched_pre_production_wr_stays_full_call():
    res = wb.score_player(WR, _matched_wr_rows(), cutoff_week=10)
    assert res["pre_production"] is True
    assert res["profile_match"] is True
    assert res["profile_legs"]["adj_target_share"]["value"] >= 22.0
    assert res["profile_legs"]["adj_air_share"]["value"] >= 25.0
    assert res["profile_distance"] == 0.0
    assert res["classification"] == "emerging_breakout"
    assert res["call_tier"] == "full"
    assert res["main_board_eligible"] is True
    assert any("Profile match" in r for r in res["reasons"])


def test_matched_pre_production_rb_stays_full_call():
    snaps = [30, 34, 38, 42, 45, 47, 48, 50]
    tsh = [6, 8, 9, 11, 12, 14, 15, 17]
    tg = [2, 3, 3, 4, 4, 5, 5, 6]
    car = [8, 10, 12, 14, 15, 17, 18, 19]
    pp = [6, 7, 8, 9, 10, 13, 15, 17]
    rows = [{"week": i + 1, "snap_pct": round(100 * snaps[i] / 65, 1),
             "snaps": snaps[i], "team_snaps": 65, "target_share": tsh[i],
             "targets": tg[i], "carries": car[i], "ppr_pts": pp[i]}
            for i in range(8)]
    res = wb.score_player(RB, rows, cutoff_week=8)
    assert res["pre_production"] is True
    assert res["profile_match"] is True
    assert res["profile_legs"]["snap_share"]["value"] >= 60.0
    assert res["profile_legs"]["adj_target_share"]["value"] >= 10.0
    assert res["classification"] == "emerging_breakout"
    assert res["call_tier"] == "full"


def test_producing_player_is_never_tiered_by_profile():
    # Baseline-window PPG >= 15 (WR line): the call is on an already-
    # producing player, so an unmatched profile changes nothing.
    rows = [wk(1, 45, 13, 5, 16.0), wk(2, 46, 14, 5, 17.0),
            wk(3, 44, 13, 5, 16.0), wk(4, 47, 14, 6, 17.0),
            wk(5, 12, 3, 1, 1.0), wk(6, 70, 24, 10, 12.0),
            wk(7, 73, 26, 11, 13.0)]
    res = wb.score_player(WR, rows, cutoff_week=7)
    assert res["pre_production"] is False
    assert res["profile_match"] is False
    assert res["classification"] == "emerging_breakout"
    assert res["call_tier"] == "full"
    assert res["main_board_eligible"] is True


def test_temporary_opportunity_is_never_tiered_by_profile():
    # A vacancy call is not a growth call: the profile tier does not
    # apply even when the fill-in is pre-production and unmatched.
    rows = [wk(6, 28, 12, 3, pts=4.0), wk(7, 66, 22, 7, pts=13.0)]
    res = wb.score_player(WR, rows, cutoff_week=7,
                          injury_context={"vacated": True,
                                          "source": "Starter X (IR)"})
    assert res["pre_production"] is True
    assert res["profile_match"] is False
    assert res["classification"] == "temporary_opportunity"
    assert res["call_tier"] == "full"


def test_te_profile_is_watchlist_only_and_never_tiers():
    tsh = [10, 12, 14, 16, 18, 20]
    tt = [3, 4, 5, 6, 7, 8]
    ta = [15, 20, 25, 30, 36, 42]
    tas = [12, 14, 16, 18, 20, 22]
    rows = [wk(i + 1, 40 + 5 * i, tsh[i], tt[i],
               rec_air_yards=ta[i], air_yards_share=tas[i])
            for i in range(6)]
    res = wb.score_player(TE, rows, cutoff_week=6)
    assert res["profile_watchlist"] is True       # 15/15 clears
    assert res["profile_match"] is False          # TE has no full test
    assert res["pre_production"] is None          # no validated line
    assert res["call_tier"] == "full"
    assert any("15/15 watchlist" in r for r in res["reasons"])


# ---------------------------------------------------------------------------
# first-down quality legs (Step 4)
# ---------------------------------------------------------------------------

def test_fd_leg_available_without_ppr_over_expected():
    baseline = [{"targets": 5, "rec_first_downs": 1}] * 3   # rate .20
    recent = [{"targets": 6, "rec_first_downs": 3}] * 3     # rate .50
    q = wb._production_quality(recent, baseline, "WR")
    assert q["available"] is True
    assert q["first_downs"]["available"] is True
    assert q["first_downs"]["basis"] == "fd_per_target"
    assert q["first_downs"]["baseline_rate"] == 0.2
    assert q["first_downs"]["recent_rate"] == 0.5
    # (.50 - .20) * 50 = 15, bounded to the leg's +/-5 share of budget.
    assert q["adjustment"] == 5.0


def test_rb_fd_leg_uses_rush_rate():
    baseline = [{"carries": 15, "rush_first_downs": 4}] * 3
    recent = [{"carries": 16, "rush_first_downs": 7}] * 3
    q = wb._production_quality(recent, baseline, "RB")
    assert q["first_downs"]["basis"] == "rush_fd_rate"
    assert q["first_downs"]["available"] is True
    assert q["adjustment"] == 5.0


def test_fd_leg_needs_a_minimum_attempt_base():
    baseline = [{"targets": 5, "rec_first_downs": 1}] * 3
    recent = [{"targets": 2, "rec_first_downs": 1}] * 3  # only 6 attempts
    q = wb._production_quality(recent, baseline, "WR")
    assert q["first_downs"]["available"] is False
    assert q["available"] is False


def test_fd_leg_combines_with_ppr_over_expected_inside_budget():
    baseline = [{"targets": 5, "rec_first_downs": 1,
                 "ppr_over_expected": 0.0}] * 3
    recent = [{"targets": 6, "rec_first_downs": 3,
               "ppr_over_expected": 0.3}] * 3
    q = wb._production_quality(recent, baseline, "WR")
    assert q["first_downs"]["adjustment"] == 5.0
    assert q["adjustment"] == 5.6  # 0.3 * 2 (ppoe) + 5.0 (FD), under the cap


def test_no_fd_data_keeps_v7_quality_semantics():
    baseline = [{"targets": 5, "ppr_over_expected": 0.0}] * 3
    recent = [{"targets": 6, "ppr_over_expected": 1.0}] * 3
    q = wb._production_quality(recent, baseline, "WR")
    assert q["first_downs"]["available"] is False
    assert q["adjustment"] == 2.0


# ---------------------------------------------------------------------------
# metrics-table columns + backtest loader carry the legs' inputs
# ---------------------------------------------------------------------------

def test_weekly_metrics_schema_and_selects_carry_new_columns():
    import inspect

    from data_building import weekly_metrics
    src = inspect.getsource(weekly_metrics)
    for col in ("rec_air_yards", "air_yards_share",
                "rec_first_downs", "rush_first_downs"):
        assert col in src
    create = src[src.index("CREATE TABLE IF NOT EXISTS player_weekly_metrics"):]
    create = create[:create.index(");")]
    create = " ".join(create.split())  # normalize alignment spacing
    for col in ("rec_air_yards NUMERIC", "air_yards_share NUMERIC",
                "rec_first_downs INTEGER", "rush_first_downs INTEGER"):
        assert col in create
    for fn in (weekly_metrics.get_player_weekly_series,
               weekly_metrics.get_weekly_series_by_player):
        body = inspect.getsource(fn)
        for col in ("rec_air_yards", "air_yards_share",
                    "rec_first_downs", "rush_first_downs"):
            assert col in body


def test_cache_loader_carries_air_and_fd_fields():
    from data_building.breakout_engine import backtest_weekly_breakout as bt
    series, _meta = bt.load_cached_season_series(2020)
    if not series:
        pytest.skip("no committed 2020 cache in this checkout")
    row = next(r for rows in series.values() for r in rows)
    for key in ("rec_air_yards", "air_yards_share",
                "rec_first_downs", "rush_first_downs"):
        assert key in row


def test_backtest_report_has_profile_splits():
    from data_building.breakout_engine import backtest_weekly_breakout as bt
    riser = [wk(1, 25, 8, 2, 3), wk(2, 28, 9, 3, 4), wk(3, 55, 18, 6, 6),
             wk(4, 64, 22, 8, 8), wk(5, 68, 24, 8, 10), wk(6, 70, 25, 9, 13),
             wk(7, 69, 24, 8, 12), wk(8, 71, 26, 9, 14)]
    for r in riser:
        r["carries"] = None
        r["pass_att"] = None
        r["snaps"] = r["snap_pct"]
    rep = bt.run_backtest({"r": riser}, {"r": {"position": "WR"}},
                          eval_weeks=[5], top_n=1, horizon=3)
    assert set(rep["profile_splits"]) == {
        "pre_production", "pre_production_matched",
        "pre_production_unmatched", "producing"}
