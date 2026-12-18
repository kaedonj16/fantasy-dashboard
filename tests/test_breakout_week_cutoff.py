"""Tests for the weekly breakout call week cutoff (Kaedon, 2026-12-18).

New breakout calls are allowed through Week 11 only. Weeks 12-14 are
monitor-only: a snapshot may continue players who already had a
surfaced call, but may not add brand-new players. From Week 15 on no
new weekly snapshot is generated at all. Grading of earlier calls is
unaffected - a Week 11 call still grades over its Weeks 12-14 outcome
window.

The runner tests drive ``run_weekly_breakout`` with the DB/data layer
stubbed, mirroring tests/test_weekly_breakout.py.
"""
from __future__ import annotations

import sys
import types
from datetime import date

import pytest

wr = pytest.importorskip("data_building.breakout_engine.weekly_runner")
wg = pytest.importorskip("data_building.breakout_engine.weekly_grading")
from data_building.breakout_engine import weekly_store  # noqa: E402


def wk(week, snap=None, ts=None, tgt=None, car=None, pa=None, ppr=0.0, snaps=1):
    return {
        "week": week, "snap_pct": snap, "target_share": ts, "targets": tgt,
        "carries": car, "pass_att": pa, "ppr_pts": ppr, "snaps": snaps,
    }


def _series(through_week):
    """A rising WR series for every week up to ``through_week``."""
    rows = []
    for w in range(1, through_week + 1):
        if w <= 2:
            rows.append(wk(w, 25, 8, 2, ppr=3.0))
        elif w <= 4:
            rows.append(wk(w, 40, 14, 5, ppr=7.0))
        else:
            rows.append(wk(w, 68, 24, 8, ppr=13.0))
    return rows


# ---------------------------------------------------------------------------
# phase classification (pure)
# ---------------------------------------------------------------------------

def test_phase_new_calls_through_week_11():
    for week in (1, 4, 11):
        assert wr.breakout_week_phase(week) == wr.PHASE_NEW_CALLS


def test_phase_monitor_only_weeks_12_to_14():
    for week in (12, 13, 14):
        assert wr.breakout_week_phase(week) == wr.PHASE_MONITOR_ONLY


def test_phase_stopped_from_week_15():
    for week in (15, 16, 18):
        assert wr.breakout_week_phase(week) == wr.PHASE_STOPPED


def test_cutoff_constants():
    assert wr.LAST_NEW_CALL_WEEK == 11
    assert wr.LAST_MONITOR_WEEK == 14


# ---------------------------------------------------------------------------
# result filtering (pure)
# ---------------------------------------------------------------------------

def _res(pid):
    return {"player_id": pid, "breakout_score": 50.0}


def test_filter_week_11_allows_brand_new_player():
    kept, dropped = wr.filter_results_for_week_cutoff(
        [_res("new"), _res("old")], 11, prior_call_player_ids=set())
    assert [r["player_id"] for r in kept] == ["new", "old"]
    assert dropped == []


def test_filter_week_12_excludes_new_keeps_prior_call():
    kept, dropped = wr.filter_results_for_week_cutoff(
        [_res("new"), _res("old")], 12, prior_call_player_ids={"old"})
    assert [r["player_id"] for r in kept] == ["old"]
    assert [r["player_id"] for r in dropped] == ["new"]


def test_filter_week_14_monitor_still_works():
    kept, dropped = wr.filter_results_for_week_cutoff(
        [_res("new"), _res("old")], 14, prior_call_player_ids={"old"})
    assert [r["player_id"] for r in kept] == ["old"]
    assert [r["player_id"] for r in dropped] == ["new"]


def test_filter_week_15_drops_everything():
    kept, dropped = wr.filter_results_for_week_cutoff(
        [_res("new"), _res("old")], 15, prior_call_player_ids={"old", "new"})
    assert kept == []
    assert len(dropped) == 2


# ---------------------------------------------------------------------------
# prior-call set (store loader, DB faked)
# ---------------------------------------------------------------------------

class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *_a, **_k):
        return _FakeResult(self._rows)


def test_load_prior_call_player_ids_uses_surfaced_definition(monkeypatch):
    rows = [
        {"player_id": "surfaced", "classification": "emerging_breakout",
         "breakout_score": 55.0},
        {"player_id": "low", "classification": "watchlist",
         "breakout_score": 10.0},
        {"player_id": "thin", "classification": "emerging_breakout",
         "breakout_score": 20.0},
    ]
    monkeypatch.setattr(weekly_store, "init_weekly_breakout_db", lambda: None)
    monkeypatch.setattr(weekly_store, "get_conn", lambda: _FakeConn(rows))
    assert weekly_store.load_prior_call_player_ids(2026, 12) == {"surfaced"}


# ---------------------------------------------------------------------------
# runner orchestration (stubbed DB/data layer)
# ---------------------------------------------------------------------------

def _install_stubs(monkeypatch, *, prior_ids):
    wm = types.ModuleType("data_building.weekly_metrics")
    wm.build_weekly_metrics = lambda season, weeks=None: 0
    wm.get_weekly_series_by_player = (
        lambda season, cutoff: {pid: _series(cutoff) for pid in ("1", "2")})
    monkeypatch.setitem(sys.modules, "data_building.weekly_metrics", wm)

    calls = {"save": [], "record": []}

    def _publish(season, week, results, **kwargs):
        calls["save"].append(
            (season, week, [r["player_id"] for r in results]))
        return len(results)

    monkeypatch.setattr(weekly_store, "publish_weekly_snapshot", _publish)
    monkeypatch.setattr(
        weekly_store, "record_run",
        lambda *a, **k: calls["record"].append(k.get("status")))
    monkeypatch.setattr(
        weekly_store, "load_previous_week_scores", lambda s, w: {})
    monkeypatch.setattr(
        weekly_store, "load_prior_call_player_ids",
        lambda s, w: set(prior_ids))
    monkeypatch.setattr(
        weekly_store, "load_weekly_over_expected", lambda s, w: {})
    return calls


_PLAYERS = {
    "1": {"pos": "WR", "team": "AAA", "name": "Prior Call WR"},
    "2": {"pos": "WR", "team": "BBB", "name": "Brand New WR"},
}


def _run(monkeypatch, week, prior_ids):
    calls = _install_stubs(monkeypatch, prior_ids=prior_ids)
    ctx = wr.ScoringContext(
        season=2026, mode=wr.MODE_WEEKLY, as_of_date=date(2026, 12, 1),
        cutoff_week=week, completed_weeks=list(range(1, week + 1)))
    summary = wr.run_weekly_breakout(
        ctx, refresh=False, players_index_override=_PLAYERS,
        full_players_override={})
    return summary, calls


def test_runner_week_11_publishes_new_players(monkeypatch):
    summary, calls = _run(monkeypatch, 11, prior_ids=set())
    assert summary["status"] == "completed"
    assert summary["cutoff_phase"] == wr.PHASE_NEW_CALLS
    assert sorted(calls["save"][0][2]) == ["1", "2"]


def test_runner_week_12_publishes_only_prior_call_players(monkeypatch):
    summary, calls = _run(monkeypatch, 12, prior_ids={"1"})
    assert summary["status"] == "completed"
    assert summary["cutoff_phase"] == wr.PHASE_MONITOR_ONLY
    assert calls["save"][0][2] == ["1"]
    assert summary["week_cutoff"]["excluded_new_players"] == 1


def test_runner_week_14_monitor_still_publishes(monkeypatch):
    summary, calls = _run(monkeypatch, 14, prior_ids={"2"})
    assert summary["status"] == "completed"
    assert calls["save"][0][2] == ["2"]


def test_runner_week_15_publishes_no_snapshot(monkeypatch):
    summary, calls = _run(monkeypatch, 15, prior_ids={"1", "2"})
    assert summary["status"] == "skipped"
    assert summary["cutoff_phase"] == wr.PHASE_STOPPED
    assert "past the breakout cutoff" in summary["reason"]
    assert calls["save"] == []
    assert calls["record"] == ["skipped"]


# ---------------------------------------------------------------------------
# grading of earlier calls is unaffected by the cutoff
# ---------------------------------------------------------------------------

def test_week_11_call_matures_and_grades_over_weeks_12_to_14():
    assert wg.is_mature(11, 14)
    assert not wg.is_mature(11, 13)
    call = {
        "player_id": "101", "player_name": "Test Player", "season": 2026,
        "as_of_week": 11, "as_of_date": date(2026, 11, 20),
        "scoring_version": "weekly-v5",
        "classification": "emerging_breakout",
        "breakout_score": 55.0, "confidence": 0.8,
        "baseline_source": "current_season", "baseline_weeks": [1, 2],
        "evidence": {
            "fantasy": {"baseline_ppg": 8.0, "recent_ppg": 14.0},
            "signals": {
                "snap_share": {"baseline": 40.0, "recent": 62.0},
                "carry_opportunity_pg": {"baseline": 10.0, "recent": 16.0},
            },
        },
    }
    rows = [
        {"week": 1, "snap_pct": 20, "targets": 1, "carries": 2,
         "ppr_pts": 3.0, "snaps": 50},
        {"week": 2, "snap_pct": 20, "targets": 1, "carries": 2,
         "ppr_pts": 3.0, "snaps": 50},
        # Outcome window Weeks 12-14: role held, production jumped.
        {"week": 12, "snap_pct": 65, "targets": 9, "carries": 11,
         "ppr_pts": 18.0, "snaps": 50},
        {"week": 13, "snap_pct": 65, "targets": 9, "carries": 11,
         "ppr_pts": 18.0, "snaps": 50},
        {"week": 14, "snap_pct": 65, "targets": 9, "carries": 11,
         "ppr_pts": 18.0, "snaps": 50},
    ]
    grade = wg.grade_call(call, rows)
    assert grade["grade"] == "hit"
    assert grade["outcome_weeks"] == [12, 13, 14]
