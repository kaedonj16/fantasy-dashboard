"""Room-share parity: the Team tab and the roles engine print ONE share.

The modal Team tab used to derive room target share from season
count totals (player targets / team targets over EVERY team week),
while the roles engine averaged the weekly share column over the
weeks the player played. Same player, two numbers (CeeDee Lamb
2026: 31% on the Team tab, 34.0% in the roles panel). Both now
consume data_building.weekly_metrics.played_weeks_share_map: the
aggregate of the player's stat over his played weeks divided by his
team's aggregate over those same weeks.

The fixture is the Lamb shape: the alpha misses Week 3, and his
high-share weeks are his team's low-volume weeks, so the three
candidate methods all give different numbers and the test can prove
which one shipped:
  played-weeks aggregate (the unified method) .. 35.6
  mean of weekly shares (old roles method) ..... 33.3
  all-weeks season totals (old Team tab method)  22.9
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from data_building.weekly_metrics import played_weeks_share_map


def _row(week, targets=0, carries=0, ts=None, cs=None, snaps=50,
         team_snaps=60):
    return {"week": week, "targets": targets, "carries": carries,
            "receptions": 0, "rec_yards": 0.0, "rush_yards": 0.0,
            "pass_att": 0, "rec_tds": 0, "rush_tds": 0, "pass_tds": 0,
            "rz_targets": 0, "rz_carries": 0, "snap_pct": 80.0,
            "snaps": snaps, "team_snaps": team_snaps,
            "target_share": ts, "carry_share": cs, "ppr_pts": 10.0}


# Alpha: plays weeks 1, 2, 4 (misses Week 3). Team target totals in
# his played weeks: 50 + 20 + 20 = 90; the missed Week 3 had 50 more.
ALPHA_SERIES = [
    _row(1, targets=20, ts=40.0),
    _row(2, targets=6, ts=30.0),
    _row(4, targets=6, ts=30.0),
]
# Second: plays every week at a flat 20% (team totals 50/20/50/20).
SECOND_SERIES = [
    _row(1, targets=10, ts=20.0),
    _row(2, targets=4, ts=20.0),
    _row(3, targets=10, ts=20.0),
    _row(4, targets=4, ts=20.0),
]
# Back: carries + targets every week; team carries 30/20/30/20.
BACK_SERIES = [
    _row(1, targets=2, carries=15, ts=4.0, cs=50.0),
    _row(2, targets=2, carries=5, ts=10.0, cs=25.0),
    _row(3, targets=2, carries=15, ts=4.0, cs=50.0),
    _row(4, targets=2, carries=5, ts=10.0, cs=25.0),
]

BY_PLAYER = {"alpha": ALPHA_SERIES, "second": SECOND_SERIES,
             "back": BACK_SERIES}


def test_helper_is_played_weeks_aggregate_not_mean_not_totals():
    shares = played_weeks_share_map(BY_PLAYER)
    alpha = shares["alpha"]
    assert alpha["target_share"] == 35.6          # 32 / 90 played weeks
    assert alpha["team_targets"] == 90.0          # Week 3's 50 excluded
    assert alpha["target_share"] != 33.3          # mean of weekly shares
    assert alpha["target_share"] != 22.9          # all-weeks totals
    assert shares["second"]["target_share"] == 20.0
    assert shares["second"]["team_targets"] == 140.0
    # RB opportunity share aggregates carries + targets the same way.
    assert shares["back"]["opp_share"] == 20.0    # 48 / 240
    assert shares["back"]["carry_share"] == 40.0  # 40 / 100


def test_roles_engine_reads_the_same_number():
    from dashboard_services import player_roles as pr
    pool = {
        "alpha": {"pos": "WR", "team": "DAL", "name": "Alpha",
                  "series": ALPHA_SERIES},
        "second": {"pos": "WR", "team": "DAL", "name": "Second",
                   "series": SECOND_SERIES},
        "back": {"pos": "RB", "team": "DAL", "name": "Back",
                 "series": BACK_SERIES},
    }
    computed = pr.compute_pool(pool)
    assert computed["alpha"]["feats"]["opp_share"] == 35.6
    assert computed["second"]["feats"]["opp_share"] == 20.0
    assert computed["back"]["feats"]["opp_share"] == 20.0


def _dal_players():
    def p(name, pos, order):
        return {"full_name": name, "team": "DAL", "position": pos,
                "depth_chart_order": order, "injury_status": "",
                "depth_chart_position": pos}
    return {"alpha": p("Alpha", "WR", 1), "second": p("Second", "WR", 2),
            "back": p("Back", "RB", 1)}


def _totals_usage():
    """The OLD Team tab basis: shares from all-weeks season counts."""
    def u(tgt, car, games, team_tgt, team_car):
        return {"games": games, "total_targets": float(tgt),
                "target_share": tgt / team_tgt if team_tgt else 0.0,
                "carry_share": car / team_car if team_car else 0.0,
                "touch_share": (tgt + car) / (team_tgt + team_car),
                "avg_targets": tgt / games, "avg_carries": car / games,
                "avg_receptions": 0.0, "avg_rec_yards": 0.0,
                "avg_rec_tds": 0.0, "ppr_ppg": 10.0,
                "avg_off_snap_pct": 0.8, "season_team": "DAL"}
    # Team totals run over all 4 weeks (140 targets / 100 carries),
    # including the week the alpha missed.
    return {"alpha": u(32, 0, 3, 140, 100),
            "second": u(28, 0, 4, 140, 100),
            "back": u(8, 40, 4, 140, 100)}


def test_team_tab_matches_roles_engine_on_the_same_series():
    import app
    chart = app._build_player_team_depth_chart(
        "alpha", "DAL", _dal_players(), {}, _totals_usage(), {}, {},
        series_by_player=BY_PLAYER)
    focus = next(r for r in chart["WR"] if r["is_focus"])
    # The percentage is the played-weeks aggregate, rounded for the
    # room row exactly the way the usage-table value used to be...
    assert focus["tgt_share"] == 36  # round(35.6), not round(22.9) == 23
    # ...and the "X of Y" counts beside it describe the same basis:
    # his 32 targets over the 90 team targets of the weeks he played.
    assert focus["targets"] == 32
    assert focus["team_targets"] == 90
    strip_pct = round(100 * focus["targets"] / focus["team_targets"], 1)
    assert strip_pct == 35.6
    # Parity, stated once: Team tab strip == roles engine opp_share.
    from dashboard_services import player_roles as pr
    pool = {"alpha": {"pos": "WR", "team": "DAL", "name": "Alpha",
                      "series": ALPHA_SERIES}}
    roles_pct = pr.compute_pool(pool)["alpha"]["feats"]["opp_share"]
    assert strip_pct == roles_pct

    second = next(r for r in chart["WR"] if r["id"] == "second")
    assert second["tgt_share"] == 20
    assert second["team_targets"] == 140  # he played every week
    back = next(r for r in chart["RB"] if r["id"] == "back")
    assert back["carry_share"] == 40
    assert back["touch_share"] == 20


def test_team_tab_without_series_keeps_usage_table_shares():
    import app
    chart = app._build_player_team_depth_chart(
        "alpha", "DAL", _dal_players(), {}, _totals_usage(), {}, {})
    focus = next(r for r in chart["WR"] if r["is_focus"])
    assert focus["tgt_share"] == 23  # the totals fallback, unchanged
    # The fallback denominator is the usage table's own attribution:
    # the summed total_targets of the DAL rows in the table (32+28+8).
    assert focus["team_targets"] == 68


def test_latest_store_week_reads_the_store_edge(monkeypatch):
    import contextlib
    import data_building.weekly_metrics as wm

    class _Cursor:
        def fetchone(self):
            return {"max_week": 14}

    class _Conn:
        def execute(self, *a, **k):
            return _Cursor()

    @contextlib.contextmanager
    def _fake_conn():
        yield _Conn()

    monkeypatch.setattr(wm, "_TABLE_READY", True)
    monkeypatch.setattr(wm, "get_conn", _fake_conn)
    assert wm.latest_weekly_metrics_week(2026) == 14
