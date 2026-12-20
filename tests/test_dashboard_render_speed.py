"""Dashboard document render speed: the role-state memo fixes.

Production incident (2026-12-20): with the league context JUST rebuilt
by a manual refresh, the dashboard document still took 6s and 28s --
the service worker's 3.5s navigation race was lost every time, so the
cached shell painted and the visit depended on the nav-fresh swap.

Profiling a warm-ctx render (cProfile, UI audit fixture) put ~10.7s of
a 12.6s build_dashboard_body inside role-state derivation, via two
multipliers in utils/role_state.py:

* ``_derive_state``'s "had the job" probe called ``_week_projections``
  once per zero-projection player per prior week, and each call rebuilt
  a full string-keyed copy of that week's projection bundle (~29k
  calls, ~5.8s of dict copying in one render).
* ``get_role_states`` memoized exactly ONE week per ctx, while the
  dashboard's collectors ask for the current week and the last final
  week in alternation -- five full ~12k-player builds per render.

These tests pin both fixes (per-build projection-map memo, per-week
serve-time memo) plus the warm-render budget itself, and the
dashboard_shell phase-timing line that names the slow phase in prod.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")

import utils.role_state as role_state
from utils.role_state import build_role_states, get_role_states

ROOT = Path(__file__).resolve().parents[1]
APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")

WEEK = 9


def _player(team, pos, order, status="", name="", **extra):
    row = {
        "team": team,
        "position": pos,
        "depth_chart_order": order,
        "depth_chart_position": pos,
        "injury_status": status,
        "status": "Active" if not status else "Inactive",
        "full_name": name,
    }
    row.update(extra)
    return row


def test_get_role_states_alternating_weeks_builds_once_per_week(monkeypatch):
    players = {"rb1": _player("DAL", "RB", 1, "", "Lead Back")}
    ctx = {
        "players": players,
        "proj_by_week": {WEEK: {"projections": {"rb1": 15.0}}},
        "current_week": WEEK,
    }
    builds = []
    real_build = role_state.build_role_states

    def counting_build(c, w):
        builds.append(w)
        return real_build(c, w)

    monkeypatch.setattr(role_state, "build_role_states", counting_build)
    first = get_role_states(ctx, WEEK)
    other = get_role_states(ctx, WEEK - 1)
    # Alternating back must hit the per-week memo, not rebuild: the
    # single-slot memo this replaces rebuilt on every switch.
    assert get_role_states(ctx, WEEK) is first
    assert get_role_states(ctx, WEEK - 1) is other
    assert get_role_states(ctx, WEEK) is first
    assert builds == [WEEK, WEEK - 1]
    # The legacy single-slot wrapper mirrors the most recently served
    # week (utils.waiver_role unwraps it).
    assert ctx["_role_states"]["week"] == WEEK
    assert ctx["_role_states"]["states"] is first


def test_week_projections_built_once_per_week_per_build(monkeypatch):
    # 40 healthy RBs with NO current-week projection (so every one of
    # them runs the "had the job" probe) and a starter-level line only
    # in the LAST prior week, so the probe walks all three prior weeks.
    players = {
        f"rb{i}": _player("DAL", "RB", 2, "", f"Back {i}")
        for i in range(40)
    }
    proj_by_week = {
        WEEK: {"projections": {}},
        WEEK - 1: {"projections": {f"rb{i}": 15.0 for i in range(40)}},
        WEEK - 2: {"projections": {f"rb{i}": 0.0 for i in range(40)}},
        WEEK - 3: {"projections": {f"rb{i}": 0.0 for i in range(40)}},
    }
    ctx = {"players": players, "proj_by_week": proj_by_week,
           "current_week": WEEK}
    calls = []
    real_wp = role_state._week_projections

    def counting_wp(c, w):
        calls.append(w)
        return real_wp(c, w)

    monkeypatch.setattr(role_state, "_week_projections", counting_wp)
    states = build_role_states(ctx, WEEK)
    assert len(states) == 40
    # One build per distinct week touched (current + 3 priors), NOT one
    # per player per prior week (the pre-fix count here was ~120).
    assert len(calls) <= 4, calls


def test_dashboard_shell_phase_timing_line():
    start = APP_SRC.index("def page_dashboard")
    route = APP_SRC[start:start + 3200]
    assert "dashboard_shell platform=%s" in route
    for phase in ("ctx_ms=%d", "weekly_ms=%d", "body_ms=%d",
                  "render_ms=%d", "total_ms=%d"):
        assert phase in route, phase


def test_dashboard_body_warm_render_under_sw_race_budget(monkeypatch):
    """A warm-context dashboard body renders well under the SW's 3.5s
    navigation race (NAV_TIMEOUT_MS), so the fresh document wins the
    race instead of painting the cached shell."""
    import app as appmod
    import utils.data_cache as data_cache
    from utils.ui_audit_fixture import build_ui_audit_league_context

    monkeypatch.setattr(appmod, "get_model_value_table_cached",
                        lambda: [])
    # The playoff checklist reads per-week projection FILES via
    # load_week_projection; production keeps those files fresh from
    # the league build, but the fixture season has none on disk, so an
    # unstubbed read would fetch from Sleeper mid-render. Stub the
    # file read to isolate the render's own CPU (the incident profile
    # was taken with every file warm).
    monkeypatch.setattr(data_cache, "load_week_projection",
                        lambda season, w, **k: {})
    # Same reasoning for the Awards section: highest_single_game_points
    # reads per-week matchups through the provider TTL cache, which the
    # league build warms in production (it fetches every week's
    # matchups itself). The fixture league exists on no provider, so
    # stub the provider read to an empty week.
    import dashboard_services.awards as awards_mod

    monkeypatch.setattr(awards_mod, "get_matchups",
                        lambda *a, **k: [])
    # Same reasoning for the activity feed: get_transactions_by_week is
    # a provider read the league build warms in production.
    import dashboard_services.service as service_mod

    monkeypatch.setattr(service_mod, "get_transactions_by_week",
                        lambda *a, **k: {})
    ctx = build_ui_audit_league_context()
    ctx["viewer"] = {
        "viewer_roster_id": "1",
        "viewer_team_name": "Audit Team A",
        "viewer_owner": "audit-user-a",
    }
    # Warm weekly bits, synthetically (the point is the render, not the
    # projection builders): all four keys present makes
    # ensure_weekly_bits a no-op check, exactly as after a league build.
    ctx["proj_by_week"] = {
        w: {"projections": {}} for w in range(1, 19)
    }
    ctx["statuses"] = {}
    ctx["matchups_by_week"] = {}
    ctx["proj_by_roster"] = {}
    appmod.ensure_weekly_bits(ctx)

    # One warm-up render (fills the process-level caches a served
    # league's build leaves warm), then the budget applies to every
    # render after it -- the incident condition.
    body = appmod.build_dashboard_body(ctx, defer_injury=True)
    assert len(body) > 10000
    for _ in range(2):
        t0 = time.perf_counter()
        body = appmod.build_dashboard_body(ctx, defer_injury=True)
        warm_s = time.perf_counter() - t0
        assert len(body) > 10000
        assert warm_s < 3.5, f"warm dashboard body took {warm_s:.2f}s"
