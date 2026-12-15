"""PR3 usage de-stacking: contested share credit, no spillover, H2 blend,
halved+gated succession, conservation diagnostic."""
import pytest

bhs = pytest.importorskip("data_building.breakout_engine.build_historical_scores")
_compute_projected_usage = bhs._compute_projected_usage
_log_team_conservation = bhs._log_team_conservation


def _usage(pos="TE", prev=None, opp=None, **kw):
    prev = prev or {"targets": 80, "carries": 5, "snap_share": 0.60}
    details = {"opportunity_opened": opp or {}, "competition_added_penalty": {}}
    return _compute_projected_usage(pos, prev, details, **kw)


def test_contested_share_credited_not_gross_x_tier():
    out = _usage(opp={"vacated_targets": 100, "share_targets": 30,
                      "vacated_carries": 0, "share_carries": 0})
    # Old code: 80 + 100*0.27 (snap tier) = 107. New: 80 + contested 30.
    assert out["targets"] == pytest.approx(110)


def test_spillover_gone():
    vac = {("CHI", "WR"): {"targets": 100}, ("CHI", "TE"): {"targets": 50}}
    out = _usage(prev={"targets": 80, "carries": 0, "snap_share": 0.6},
                 opp={"vacated_targets": 0, "share_targets": 0},
                 team="CHI", vacated_cache=vac)
    assert out["targets"] == pytest.approx(80)  # no +15% WR spillover


def test_h2_blend_not_replacement():
    prev = {"targets": 80, "carries": 0, "snap_share": 0.6, "h2_games": 8,
            "trend_factor": 1.5, "h2_rec_pg": 8.0, "catch_rate": 0.5,
            "h2_carries_pg": 0.0}
    out = _usage(prev=prev, opp={"share_targets": 0, "share_carries": 0})
    h2_impl = (8.0 / 0.5) * 17  # 272
    assert out["targets"] == pytest.approx(0.45 * 80 + 0.55 * h2_impl)  # PR7: H2 weight 0.40 -> 0.55
    assert out["targets"] < h2_impl  # not a pure H2 annualization


def test_succession_halved_and_gated():
    inc = {("CLE", "TE"): [{"player_id": "old1", "player_age": 34,
                            "last_season_targets": 100, "last_season_carries": 0}]}
    gated = _usage(prev={"targets": 50, "carries": 0, "snap_share": 0.20},
                   opp={"share_targets": 0, "share_carries": 0},
                   team="CLE", incumbents_cache=inc, player_gsis_id="me")
    assert gated["targets"] == pytest.approx(50)  # snap < 0.35: no credit
    credited = _usage(prev={"targets": 50, "carries": 0, "snap_share": 0.60},
                      opp={"share_targets": 0, "share_carries": 0},
                      team="CLE", incumbents_cache=inc, player_gsis_id="me")
    assert credited["targets"] == pytest.approx(50 + 100 * 0.25)  # halved from 0.50


def test_conservation_warns_over_110(capsys):
    scored = [{"team": "CHI", "component_details": {
        "projections": {"projected_targets": 700, "projected_carries": 10}}}]
    prior = {"p1": {"team": "CHI", "targets": 500, "carries": 400}}
    _log_team_conservation(scored, prior)
    out = capsys.readouterr().out
    assert "[conservation]" in out and "CHI" in out


def test_core_role_change_uses_contested_share():
    src = open("data_building/breakout_engine/core.py").read()
    assert "share_targets" in src and "targets_delta = int(share_targets)" in src
    builder = open("data_building/breakout_engine/build_historical_scores.py").read()
    assert "wr_vac * 0.15" not in builder and "te_vac * 0.08" not in builder
    assert "(vac_targets - 60.0) / 400.0" not in builder  # large-vacancy boost deleted
