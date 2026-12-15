"""FU3: team conservation is a real guard, not a log line.

When a team's scored candidates' projected targets/carries sum past 110%
of the team's prior-season total, only the credit above each candidate's
prior usage is scaled (proportionally), baselines are never cut, and the
adjusted players' projections are recomputed through the multitask path.
"""
import json

import pytest

pytest.importorskip("pandas")

from data_building.breakout_engine import build_historical_scores as bhs


def _row(name, team, proj_t, prior_t, proj_c=0.0, prior_c=0.0, season1=200.0):
    cd = {"projections": {
        "season1_ppr": season1, "prev_ppr_ppg": 10.0,
        "projected_targets": proj_t, "projected_carries": proj_c,
        "prior_targets": prior_t, "prior_carries": prior_c,
    }}
    return {
        "player_id": name, "player_name": name, "team": team,
        "position": "WR", "season1_ppr": season1, "cumulative_ppr": 380.0,
        "peak_ppr": 210.0, "prev_ppr_ppg": 10.0,
        "component_details": json.dumps(cd),
    }


def _ctx(proj_t, prior_t):
    return {
        "projected_usage": {"targets": proj_t, "carries": 0.0, "snap_share": 0.6},
        "efficiency_metrics": {"yards_per_target": 8.0, "catch_rate": 0.65,
                               "yards_per_carry": 4.3},
        "prev_usage": {"targets": prior_t, "carries": 0.0, "ppr_ppg": 10.0,
                       "games": 17, "snap_share": 0.6},
        "age": 24, "aggregate": 60.0,
        "component_scores": {"player_readiness": 70.0, "confidence": 80.0,
                             "role_trajectory": 60.0, "opportunity_opened": 60.0,
                             "competition_removed": 30.0, "team_environment": 40.0},
        "competition_threat": 0.0, "contested_share_targets": None,
    }


def _prior_usage(team, total_t):
    # One prior player carrying the whole team total (not a candidate).
    return {"gsis-x": {"team": team, "targets": total_t, "carries": 0.0}}


def test_over_subscribed_team_credit_scaled_to_cap():
    # Team prior total 200 targets; cap = 220. Two candidates project
    # 150 + 150 = 300 on priors of 100 + 100 (credits of 50 + 50).
    # Base sum = 200, credit sum = 100 -> factor (220-200)/100 = 0.20,
    # so each lands at 100 + 50*0.2 = 110 and the team sum is exactly 220.
    rows = [_row("A", "KC", 150.0, 100.0), _row("B", "KC", 150.0, 100.0)]
    ctxs = [_ctx(150.0, 100.0), _ctx(150.0, 100.0)]
    n = bhs._enforce_team_conservation(rows, ctxs, _prior_usage("KC", 200.0))
    assert n == 2
    total = 0.0
    for r in rows:
        proj = json.loads(r["component_details"])["projections"]
        assert proj["projected_targets"] == pytest.approx(110.0)
        assert proj["conservation_adjusted"] is True
        assert proj["conservation_factor_targets"] == pytest.approx(0.2)
        total += proj["projected_targets"]
        # Projection was recomputed through the multitask path, not left
        # at the pre-guard value, and it moved DOWN with the usage cut:
        # on the current calibration scale (PR7 WR uplift 1.22) the
        # recomputed value must sit below the pre-guard value grossed up
        # by that uplift (200 x 1.22 = 244).
        assert r["season1_ppr"] != 200.0
        assert r["season1_ppr"] < 200.0 * 1.22
        assert proj["season1_ppr"] == r["season1_ppr"]
    assert total == pytest.approx(220.0)


def test_under_cap_team_untouched():
    rows = [_row("A", "KC", 120.0, 100.0)]
    ctxs = [_ctx(120.0, 100.0)]
    n = bhs._enforce_team_conservation(rows, ctxs, _prior_usage("KC", 200.0))
    assert n == 0
    proj = json.loads(rows[0]["component_details"])["projections"]
    assert proj["projected_targets"] == 120.0
    assert "conservation_adjusted" not in proj


def test_baseline_never_cut_when_candidate_below_prior():
    # Candidate A projects BELOW his prior (a decline): his full projected
    # volume counts as base and is never scaled. Only B's credit shrinks.
    rows = [_row("A", "KC", 80.0, 100.0), _row("B", "KC", 160.0, 100.0)]
    ctxs = [_ctx(80.0, 100.0), _ctx(160.0, 100.0)]
    # prior team total 200 -> cap 220; sum = 240; base = 80 + 100 = 180;
    # credit = 60 (B only) -> factor (220-180)/60 = 0.667; B -> 140, A stays 80.
    n = bhs._enforce_team_conservation(rows, ctxs, _prior_usage("KC", 200.0))
    assert n == 1
    pa = json.loads(rows[0]["component_details"])["projections"]
    pb = json.loads(rows[1]["component_details"])["projections"]
    assert pa["projected_targets"] == 80.0
    assert pb["projected_targets"] == pytest.approx(140.0)


def test_arrival_baseline_counts_as_credit_not_base():
    # Arrival A earned 140 targets on another team and projects 150 here;
    # stayer B projects 100 on a prior of 100. Team prior total is 200
    # (cap 220) and does NOT include A's old-team baseline. A's whole
    # projection is credit: base = 100 (B), credit = 150 (A) + 0 (B),
    # factor = (220-100)/150 = 0.80 -> A lands at 120, B untouched, sum 220.
    rows = [_row("A", "KC", 150.0, 140.0), _row("B", "KC", 100.0, 100.0)]
    ca = _ctx(150.0, 140.0)
    ca["prev_usage"]["team"] = "NYJ"
    cb = _ctx(100.0, 100.0)
    cb["prev_usage"]["team"] = "KC"
    n = bhs._enforce_team_conservation(rows, [ca, cb], _prior_usage("KC", 200.0))
    assert n == 1
    pa = json.loads(rows[0]["component_details"])["projections"]
    pb = json.loads(rows[1]["component_details"])["projections"]
    assert pa["projected_targets"] == pytest.approx(120.0)
    assert pb["projected_targets"] == 100.0
