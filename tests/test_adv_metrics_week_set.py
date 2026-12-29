"""Non-contiguous week-set aggregation for the player-modal chip selector.

weeks=5,9,10,11,12 must aggregate over exactly those weeks with the same
formulas as the contiguous range builder: it equals a manual aggregation
over the set, differs from the 5-12 range when weeks 6-8 carry data, and
a contiguous set equals the matching week_start/week_end range.
"""
import contextlib

import pytest

import data_building.advanced_metrics as am

SEASON = 2025
PID = "p1"

# Per-week raw data. Weeks 6-8 are deliberately huge so any leak of the
# in-between weeks into a set aggregation is obvious.
ADV = {  # week: (passing_epa total, epa_per_play rate, w_dropbacks weight)
    5: (10.0, 1.0, 10.0),
    6: (100.0, 0.0, 10.0),
    7: (100.0, 0.0, 10.0),
    8: (100.0, 0.0, 10.0),
    9: (20.0, 1.0, 10.0),
    10: (20.0, 1.0, 10.0),
    11: (20.0, 1.0, 10.0),
    12: (20.0, 1.0, 10.0),
}
USAGE = {  # week: targets
    5: 5, 6: 50, 7: 50, 8: 50, 9: 10, 10: 10, 11: 10, 12: 10,
}
SET_WEEKS = [5, 9, 10, 11, 12]


def _filter_weeks(params):
    """Emulate the SQL week predicate: params end with [weeks] or lo, hi."""
    last = params[-1]
    if isinstance(last, list):
        return set(last)
    return set(range(params[-2], params[-1] + 1))


def _adv_row(week):
    row = {c: None for c in am.WEEKLY_ADV_METRIC_COLS + am.WEEKLY_ADV_WEIGHT_COLS}
    epa, rate, w = ADV[week]
    row.update({
        "position": "WR", "week": week,
        "passing_epa": epa, "epa_per_play": rate, "w_dropbacks": w,
    })
    return row


def _usage_row(week):
    return {
        "position": "WR", "snap_pct": 80.0, "targets": USAGE[week],
        "receptions": 0, "rec_yards": 0, "carries": 0, "rush_yards": 0,
        "touches": USAGE[week], "target_share": 20.0, "ppr_pts": 0.0,
        "rec_tds": 0, "rush_tds": 0, "rz_targets": 0, "rz_carries": 0,
    }


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _Conn:
    def execute(self, sql, params=()):
        keep = _filter_weeks(params)
        if "player_weekly_advanced_metrics" in sql and "GROUP BY" not in sql:
            return _Result([_adv_row(w) for w in sorted(keep) if w in ADV])
        if "player_weekly_metrics" in sql and "GROUP BY" not in sql:
            return _Result([_usage_row(w) for w in sorted(keep) if w in USAGE])
        raise AssertionError(f"unexpected SQL in fake conn: {sql}")


@pytest.fixture
def fake_db(monkeypatch):
    @contextlib.contextmanager
    def conn():
        yield _Conn()

    monkeypatch.setattr(am, "get_conn", conn)
    monkeypatch.setattr(am, "init_weekly_advanced_metrics_db", lambda: None)
    # Avg Sep Score pool is a separate serve-time computation; isolate the
    # aggregation under test from it.
    monkeypatch.setattr(am, "_avg_sep_scores_for_range", lambda *a, **k: {})


def test_parse_weeks_arg():
    assert am.parse_weeks_arg("5,9,10,11,12") == SET_WEEKS
    assert am.parse_weeks_arg("12,9,9,5") == [5, 9, 12]
    assert am.parse_weeks_arg(None) is None
    assert am.parse_weeks_arg("") is None
    assert am.parse_weeks_arg("a,b") is None
    assert am.parse_weeks_arg("0,99") is None


def test_week_set_matches_manual_aggregation(fake_db):
    out = am.get_player_weekly_adv_range(PID, SEASON, 5, 12, weeks=SET_WEEKS)
    # Manual aggregation over exactly the set weeks.
    exp_epa = sum(ADV[w][0] for w in SET_WEEKS)
    exp_rate = (sum(ADV[w][1] * ADV[w][2] for w in SET_WEEKS)
                / sum(ADV[w][2] for w in SET_WEEKS))
    exp_targets = sum(USAGE[w] for w in SET_WEEKS)
    assert out["passing_epa"] == exp_epa == 90.0
    assert out["epa_per_play"] == exp_rate == 1.0
    assert out["total_targets"] == exp_targets == 45
    assert out["targets_per_game"] == exp_targets / len(SET_WEEKS)


def test_week_set_differs_from_full_range(fake_db):
    by_set = am.get_player_weekly_adv_range(PID, SEASON, 5, 12, weeks=SET_WEEKS)
    by_range = am.get_player_weekly_adv_range(PID, SEASON, 5, 12)
    assert by_range["passing_epa"] == 390.0
    assert by_range["total_targets"] == 195
    assert by_set["passing_epa"] != by_range["passing_epa"]
    assert by_set["epa_per_play"] != by_range["epa_per_play"]


def test_contiguous_set_equals_range(fake_db):
    by_set = am.get_player_weekly_adv_range(PID, SEASON, 9, 12, weeks=[9, 10, 11, 12])
    by_range = am.get_player_weekly_adv_range(PID, SEASON, 9, 12)
    assert by_set == by_range


def test_range_without_weeks_is_unchanged(fake_db):
    out = am.get_player_weekly_adv_range(PID, SEASON, 9, 12)
    assert out["passing_epa"] == 80.0
    assert out["total_targets"] == 40


# ── API: weeks wins over week_start/week_end ────────────────────────────────

def _wire_range_spy(monkeypatch):
    seen = {}

    def _range(pid, season, ws, we, weeks=None):
        seen.update(pid=pid, season=season, ws=ws, we=we, weeks=weeks)
        return {"position": "WR", "season": season, "passing_epa": 90.0}

    monkeypatch.setattr(am, "get_available_seasons_for_player", lambda pid: [2025])
    monkeypatch.setattr(am, "get_player_metrics_by_season",
                        lambda pid, season: {"position": "WR", "season": season})
    monkeypatch.setattr(am, "get_available_metric_weeks",
                        lambda pid, season: list(range(1, 17)))
    monkeypatch.setattr(am, "get_player_weekly_adv_range", _range)
    monkeypatch.setattr(am, "get_player_value_metrics", lambda *a, **k: {"metrics": {}})
    return seen


def test_api_weeks_param_wins_over_range(offline_client, monkeypatch):
    seen = _wire_range_spy(monkeypatch)
    resp = offline_client.get(
        "/api/player-advanced-metrics/p1?season=2025"
        "&week_start=5&week_end=12&weeks=5,9,10,11,12")
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    assert seen["weeks"] == SET_WEEKS
    assert (seen["ws"], seen["we"]) == (5, 12)
    assert data["weeks"] == SET_WEEKS
    assert data["week_start"] == 5 and data["week_end"] == 12
    assert data["metrics"]["passing_epa"] == 90.0


def test_api_range_without_weeks_stays_range(offline_client, monkeypatch):
    seen = _wire_range_spy(monkeypatch)
    resp = offline_client.get(
        "/api/player-advanced-metrics/p1?season=2025&week_start=9&week_end=12")
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    assert seen["weeks"] is None
    assert (seen["ws"], seen["we"]) == (9, 12)
    assert data["weeks"] is None


def test_api_ranks_weeks_param_wins(offline_client, monkeypatch):
    seen = {}

    def _ranks(pid, season, ws, we, weeks=None):
        seen.update(ws=ws, we=we, weeks=weeks)
        return {"position": "WR", "season": season, "week_start": ws,
                "week_end": we, "weeks": weeks, "ranks": {}, "counts": {},
                "bounds": {}}

    monkeypatch.setattr(am, "get_player_weekly_metric_ranks", _ranks)
    resp = offline_client.get(
        "/api/player-metric-ranks/p1?season=2025"
        "&week_start=5&week_end=12&weeks=5,9,10,11,12")
    assert resp.status_code == 200, resp.get_data(as_text=True)
    assert seen["weeks"] == SET_WEEKS
    assert resp.get_json()["weeks"] == SET_WEEKS


# ── Ranks over a week set ───────────────────────────────────────────────────

P2_ADV = {w: (10.0, 1.0, 10.0) for w in (5, 9, 10, 11, 12)}
P2_ADV.update({w: (200.0, 0.0, 10.0) for w in (6, 7, 8)})
P2_USAGE = {w: 1 for w in (5, 9, 10, 11, 12)}
P2_USAGE.update({w: 99 for w in (6, 7, 8)})


class _RanksConn:
    def execute(self, sql, params=()):
        keep = _filter_weeks(params[:-1]) if "GROUP BY" in sql else _filter_weeks(params)
        if "LIMIT 1" in sql:
            return _Result([{"position": "WR"}])
        if "player_weekly_metrics" in sql and "GROUP BY" in sql:
            rows = []
            for pid, data in ((PID, USAGE), ("p2", P2_USAGE)):
                ks = [w for w in sorted(keep) if w in data]
                if not ks:
                    continue
                rows.append({
                    "player_id": pid, "weeks": len(ks),
                    "targets": sum(data[w] for w in ks), "receptions": 0,
                    "rec_yards": 0, "carries": 0, "rush_yards": 0,
                    "touches": sum(data[w] for w in ks), "ppr_pts": 0.0,
                    "snap_pct": 80.0, "target_share": 20.0,
                })
            return _Result(rows)
        if "player_weekly_advanced_metrics" in sql and "GROUP BY" in sql:
            rows = []
            for pid, data in ((PID, ADV), ("p2", P2_ADV)):
                ks = [w for w in sorted(keep) if w in data]
                if not ks:
                    continue
                den = sum(data[w][2] for w in ks)
                rows.append({
                    "player_id": pid,
                    "passing_epa": sum(data[w][0] for w in ks),
                    "epa_per_play": sum(data[w][1] * data[w][2] for w in ks) / den,
                })
            return _Result(rows)
        raise AssertionError(f"unexpected SQL in ranks fake conn: {sql}")


class _Policy:
    games_min = 4
    completed_weeks = (5, 9, 10, 11, 12)
    provisional = False

    def minimum(self, column, full=None):
        return 1

    def note(self):
        return None


@pytest.fixture
def ranks_db(monkeypatch):
    @contextlib.contextmanager
    def conn():
        yield _RanksConn()

    monkeypatch.setattr(am, "get_conn", conn)
    monkeypatch.setattr(am, "init_weekly_advanced_metrics_db", lambda: None)
    import utils.season_qualification as sq
    monkeypatch.setattr(sq, "qualification_policy", lambda *a, **k: _Policy())
    monkeypatch.setattr(sq, "player_qualification_note", lambda *a, **k: (None, False))


def test_ranks_over_week_set_use_only_set_weeks(ranks_db):
    by_set = am.get_player_weekly_metric_ranks(PID, SEASON, 5, 12, weeks=SET_WEEKS)
    # Set: p1 passing_epa 90 vs p2 50 -> rank 1; range: 390 vs 650 -> rank 2.
    assert by_set["ranks"]["passing_epa"] == 1
    assert by_set["weeks"] == SET_WEEKS
    by_range = am.get_player_weekly_metric_ranks(PID, SEASON, 5, 12)
    assert by_range["ranks"]["passing_epa"] == 2
    assert "weeks" not in by_range


def test_ranks_contiguous_set_equals_range(ranks_db):
    by_set = am.get_player_weekly_metric_ranks(PID, SEASON, 9, 12, weeks=[9, 10, 11, 12])
    by_range = am.get_player_weekly_metric_ranks(PID, SEASON, 9, 12)
    assert by_set["ranks"] == by_range["ranks"]
    assert by_set["bounds"] == by_range["bounds"]
