"""Pinning tests for the 2026-12-16 player_value_history consolidation.

data_building.player_value_history is the canonical module: it is the
reader the player modal uses (app.py imports get_player_value_history
from it) and the only snapshot writer. The dashboard_services copy's
unique live readers (load_current_values_from_db, get_values_as_of,
load_latest_value_snapshot, load_calibration_overrides,
clear_current_values_cache) moved into it verbatim;
dashboard_services.player_value_history re-exports them so its import
paths keep working against the one implementation. Its dead writer
record_model_value_snapshot (zero production callers) is gone.

These tests pin:
- the modal's reader chain is the canonical module, end to end;
- the /api/player-details payload's value_history /
  value_history_redraft are byte-identical to the canonical reader's
  rows for a seeded fixture (incl. an SF gap date), i.e. the
  consolidation did not change what the modal chart receives;
- /api/trade-outcome, now reading the canonical reader, skips
  value=None gap rows in its closest-snapshot search (a gap row must
  not price a trade at 0 or block a real snapshot);
- the _safe_float swaps point at the utils.core contracts, including
  the one deliberate change: NaN now drops to None in rookie_api /
  utils/players (their copies let NaN pass through).
"""
from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

PID = "4046"
LID = "league-x"
FULL_URL = (
    f"/api/player-details/{PID}?league_id={LID}&platform=sleeper"
    "&season=2026&league_type=1qb&league_size=10"
)

DYNASTY = [
    {"as_of_date": "2026-12-01", "player_id": PID, "name": "Patrick Mahomes",
     "position": "QB", "team": "KC", "value": 365.0, "value_1qb": 365.0,
     "value_sf": 890.0, "delta_from_prev": None, "source": "model"},
    # SF gap date: no SF value stored, 1QB present. The row is kept with
    # value_sf=None so the chart breaks the SF line instead of plunging.
    {"as_of_date": "2026-12-02", "player_id": PID, "name": "Patrick Mahomes",
     "position": "QB", "team": "KC", "value": 366.0, "value_1qb": 366.0,
     "value_sf": None, "delta_from_prev": 1.0, "source": "model"},
    {"as_of_date": "2026-12-03", "player_id": PID, "name": "Patrick Mahomes",
     "position": "QB", "team": "KC", "value": 367.5, "value_1qb": 367.5,
     "value_sf": 895.0, "delta_from_prev": 1.5, "source": "model"},
]
REDRAFT = [
    {"as_of_date": "2026-12-02", "player_id": PID, "name": "Patrick Mahomes",
     "position": "QB", "team": "KC", "value": 700.0, "value_1qb": 700.0,
     "value_sf": 980.0, "delta_from_prev": None, "source": "model"},
    {"as_of_date": "2026-12-03", "player_id": PID, "name": "Patrick Mahomes",
     "position": "QB", "team": "KC", "value": 705.0, "value_1qb": 705.0,
     "value_sf": 985.0, "delta_from_prev": 5.0, "source": "model"},
]


def _fixture_reader(player_id, days=365, league_type="1qb", league_size=10,
                    scoring_type="dynasty"):
    rows = REDRAFT if scoring_type == "redraft" else DYNASTY
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Canonical source identity
# ---------------------------------------------------------------------------

def test_modal_reader_is_the_canonical_module():
    import app as appmod
    from data_building import player_value_history as canonical

    assert appmod.get_player_value_history is canonical.get_player_value_history
    assert appmod.get_top_movers is canonical.get_top_movers
    assert appmod.init_value_history_db is canonical.init_value_history_db


def test_dashboard_services_reexports_canonical_readers():
    from dashboard_services import player_value_history as ds
    from data_building import player_value_history as canonical

    for name in ("load_current_values_from_db", "get_values_as_of",
                 "load_latest_value_snapshot", "load_calibration_overrides",
                 "clear_current_values_cache"):
        assert getattr(ds, name) is getattr(canonical, name), name
    # The dead writer (0.70 EMA default, zero production callers) is gone
    # from the non-canonical module; the canonical writer remains.
    assert not hasattr(ds, "record_model_value_snapshot")
    assert hasattr(canonical, "record_model_value_snapshot")


def test_cached_value_history_passes_rows_through(monkeypatch):
    import app as appmod

    appmod._VALUE_HISTORY_CACHE.clear()
    monkeypatch.setattr(appmod, "get_player_value_history", _fixture_reader)
    dynasty = appmod._cached_value_history(
        PID, days=365, league_type="1qb", league_size=10)
    redraft = appmod._cached_value_history(
        PID, days=365, league_type="1qb", league_size=10,
        scoring_type="redraft")
    assert json.dumps(dynasty, sort_keys=True, default=str) == \
        json.dumps(DYNASTY, sort_keys=True, default=str)
    assert json.dumps(redraft, sort_keys=True, default=str) == \
        json.dumps(REDRAFT, sort_keys=True, default=str)
    appmod._VALUE_HISTORY_CACHE.clear()


# ---------------------------------------------------------------------------
# Golden modal payload (seeded fixture, byte-identical series)
# ---------------------------------------------------------------------------

def _warm_ctx():
    return {
        "rosters": [{"roster_id": 3, "owner_id": "u1", "players": [PID]}],
        "users": [{
            "user_id": "u1",
            "display_name": "Manager One",
            "metadata": {"team_name": "Team Alpha"},
        }],
        "scoring_settings": {"rec": 1.0},
    }


def _mock_modal_handler(monkeypatch):
    """test_player_details_slim's stub set, with the value-history reader
    returning the seeded fixture instead of []. The model value table is
    empty, so the FC/DP rescale pass is skipped and the payload must carry
    the reader's rows exactly."""
    import app as appmod

    monkeypatch.setattr(
        "utils.data_cache.load_relevant_index",
        lambda: {PID: {"name": "Patrick Mahomes", "pos": "QB", "team": "KC"}},
    )
    monkeypatch.setattr("dashboard_services.api.get_league", lambda league_id: {})
    monkeypatch.setattr(
        appmod, "get_normalized_scoring_settings", lambda platform: {"rec": 1.0}
    )
    monkeypatch.setattr(
        appmod, "get_league_ctx_from_cache", lambda *a, **k: _warm_ctx()
    )
    monkeypatch.setattr(appmod, "get_model_value_table_cached", list)
    monkeypatch.setattr(appmod, "get_player_value_history", _fixture_reader)
    monkeypatch.setattr(appmod, "_player_nfl_eligibility", lambda *a, **k: (False, False))
    monkeypatch.setattr(appmod, "_load_usage_rows_cached", lambda season: [])
    monkeypatch.setattr(appmod, "_oline_for_player", lambda *a, **k: None)
    monkeypatch.setattr(appmod, "get_players_global", dict)
    monkeypatch.setattr(appmod, "_load_season_weekly_points", lambda *a, **k: {})
    monkeypatch.setattr(appmod, "get_league", dict)
    monkeypatch.setattr(
        "dashboard_services.adp_service.fetch_sleeper_adp", lambda season: {}
    )
    monkeypatch.setattr(
        "dashboard_services.api.get_nfl_state",
        lambda: {"week": 7, "season": 2026, "season_type": "regular"},
    )
    monkeypatch.setattr(
        "utils.utils.load_week_projection", lambda season, week: {PID: {}}
    )
    monkeypatch.setattr(
        "utils.fantasy_scoring.weekly_projection_points", lambda *a, **k: 20.0
    )
    monkeypatch.setattr(appmod, "_team_bye_map", lambda season: {})
    monkeypatch.setattr(
        "utils.utils.load_week_sched",
        lambda season, week: [{"home": "KC", "away": "BUF", "gameDate": "20261011"}],
    )
    monkeypatch.setattr(
        "utils.game_conditions.build_week_conditions", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        "utils.start_sit_score.bottom_teams_by_implied_total",
        lambda *a, **k: set(),
    )
    monkeypatch.setattr(
        "utils.start_sit_context.build_absence_index", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        "utils.start_sit_context.absence_notes",
        lambda *a, **k: {"teammates": [], "opponents": []},
    )
    monkeypatch.setattr(
        "utils.start_sit_context.productive_pids_from_weekly_points",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "utils.start_sit_context.starting_lineman_pids", lambda *a, **k: None
    )
    monkeypatch.setattr(appmod, "_startsit_compare_extras", lambda *a, **k: {})
    monkeypatch.setattr(
        "utils.start_sit_score.compute_start_score",
        lambda *a, **k: (55.0, {"projection": 1.0}, None),
    )
    monkeypatch.setattr(appmod, "start_score_league_index", lambda *a, **k: 55)
    monkeypatch.setattr(
        "dashboard_services.player_league_trades.get_player_league_trades",
        lambda *a, **k: {"trades": []},
    )
    monkeypatch.setattr(
        "dashboard_services.player_league_trades.get_player_acquisition_events",
        lambda *a, **k: {"events": []},
    )
    appmod.app.config.update(TESTING=True)
    appmod._PLAYER_DETAILS_CACHE.clear()
    appmod._VALUE_HISTORY_CACHE.clear()
    return appmod


def test_player_details_payload_value_history_is_byte_identical(monkeypatch):
    appmod = _mock_modal_handler(monkeypatch)
    with appmod.app.test_client() as client:
        resp = client.get(FULL_URL)
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert json.dumps(data["value_history"], sort_keys=True) == \
        json.dumps(DYNASTY, sort_keys=True)
    assert json.dumps(data["value_history_redraft"], sort_keys=True) == \
        json.dumps(REDRAFT, sort_keys=True)
    # The SF gap survives to the payload as None, not the 1QB value.
    assert data["value_history"][1]["value_sf"] is None
    assert data["value_history"][1]["value_1qb"] == 366.0
    appmod._PLAYER_DETAILS_CACHE.clear()
    appmod._VALUE_HISTORY_CACHE.clear()


# ---------------------------------------------------------------------------
# Trade outcome: gap rows cannot win the closest-snapshot search
# ---------------------------------------------------------------------------

_TRADE_TABLE = [
    {"id": "1", "name": "Alpha WR", "position": "WR", "team": "NYJ",
     "value": 400.0, "sf_value": 450.0},
    {"id": "2", "name": "Beta RB", "position": "RB", "team": "DEN",
     "value": 350.0, "sf_value": 320.0},
]

# Player 1's history has a value=None gap row ONE day before the trade
# and the real snapshot nine days before it. Without the guard, the gap
# row wins "closest" at value 0 and the trade is left ungraded; with it,
# the real 500.0 snapshot prices the trade.
_TRADE_HISTORY = {
    "1": [
        {"as_of_date": "2026-06-10", "value": 500.0},
        {"as_of_date": "2026-06-18", "value": None},
    ],
    "2": [
        {"as_of_date": "2026-06-19", "value": 100.0},
    ],
}


@pytest.fixture
def trade_client(monkeypatch):
    import app as appmod
    import dashboard_services.picks as picks_mod
    import dashboard_services.trade_time_values as ttv
    from data_building import player_value_history as canonical

    monkeypatch.setattr(
        appmod, "get_model_value_table_cached",
        lambda: [dict(r) for r in _TRADE_TABLE],
    )
    monkeypatch.setattr(
        picks_mod, "load_pick_value_table", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        ttv, "get_or_persist_trade_value_meta", lambda pid, trade_date: None
    )
    monkeypatch.setattr(
        canonical, "get_player_value_history",
        lambda pid, days=800: list(_TRADE_HISTORY.get(str(pid), [])),
    )
    appmod.app.config.update(TESTING=True)
    return appmod.app.test_client()


def test_trade_outcome_skips_gap_rows(trade_client):
    res = trade_client.post("/api/trade-outcome", json={
        "assets_received": [{"id": "1", "name": "Alpha WR"}],
        "assets_sent": [{"id": "2", "name": "Beta RB"}],
        "trade_date": "2026-06-19",
    })
    assert res.status_code == 200, res.get_data(as_text=True)
    data = res.get_json()
    # Then: received 500 vs sent 100 (+400). Now: 400 vs 350 (+50).
    # Graded on the since-trade change: 50 - 400 = -350 -> LOSS.
    assert data["graded"] is True
    assert data["then_complete"] is True
    assert data["net_change"] == -350.0
    assert data["verdict"] == "LOSS"


# ---------------------------------------------------------------------------
# _safe_float consolidation contracts
# ---------------------------------------------------------------------------

def test_safe_float_swaps_point_at_core_contracts():
    from utils.core import safe_float, safe_float_finite, safe_float_or_none
    from dashboard_services import trade_hub, rookie_api
    from data_building import player_distributions, value_model_training
    from utils import players as players_mod

    assert trade_hub._safe_float is safe_float
    assert player_distributions._safe_float is safe_float_finite
    assert rookie_api._safe_float is safe_float_or_none
    assert players_mod._safe_float is safe_float_or_none
    assert not hasattr(value_model_training, "_safe_float")

    # Dashboard contract (trade_hub): NaN/Inf pass, errors -> 0.0.
    assert trade_hub._safe_float(None) == 0.0
    assert trade_hub._safe_float("abc") == 0.0
    assert trade_hub._safe_float("3.5") == 3.5
    assert math.isnan(trade_hub._safe_float(float("nan")))
    assert trade_hub._safe_float(float("inf")) == float("inf")

    # Finite contract (player_distributions): NaN/Inf -> default.
    assert player_distributions._safe_float(float("nan")) == 0.0
    assert player_distributions._safe_float(float("inf"), 7.0) == 7.0
    assert player_distributions._safe_float("2.5") == 2.5

    # None contract (rookie_api, utils/players): missing stays blank.
    for fn in (rookie_api._safe_float, players_mod._safe_float):
        assert fn(None) is None
        assert fn("") is None
        assert fn("abc") is None
        assert fn("3.5") == 3.5
        assert fn(0) == 0.0
        # Deliberate change, flagged in the PR: NaN drops to None
        # (the retired private copies let NaN pass through).
        assert fn(float("nan")) is None
        assert fn(float("inf")) == float("inf")


def test_safe_float_deferred_copies_untouched():
    # Load-bearing NaN->default copies Kaedon has not ruled on, plus
    # app.py's own dashboard copy: all still define their own _safe_float.
    import inspect

    import app as appmod
    from dashboard_services.pages import history_page
    from data_building import lineup_lab, simulate_playoff_odds

    for mod in (appmod, history_page, lineup_lab, simulate_playoff_odds):
        fn = mod._safe_float
        assert inspect.isfunction(fn) and fn.__module__ == mod.__name__, mod
