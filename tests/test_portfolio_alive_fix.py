"""My Leagues "alive" bug: private ESPN leagues never showed eliminated.

Root cause, two halves:

1. Portfolio summaries are built on a background thread pool with no
   Flask session, and ESPN credential resolution was session-bound, so
   a private ESPN league's winners bracket never loaded there. Alive
   devolved to the championship sim's title pct, which can be a stale
   pre-completion row that prices an eliminated team as alive forever.
   Fix: build_league_summary passes account_id into
   playoff_state_for_ctx, which binds the owner's account around the
   ESPN bracket fetch (espn_account_scope); _resolve_espn_request_creds
   and _has_bound_espn_credentials consult that binding when no session
   resolves credentials.

2. Even with a bracket, the title fallback could resurrect an out
   team. Fix: deterministic elimination in playoff_state_for_ctx --
   once the regular season is complete, the viewer's own 0.0 playoff
   pct (or a final seed outside the playoff field) sets alive=False
   BEFORE the title fallback runs.
"""
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("espn_api")

from dashboard_services import portfolio_board as pb
from dashboard_services.providers import espn_api


# ── playoff_state_for_ctx: deterministic elimination ──────────────────


def _started(rows, current_week=0, playoff_week_start=None):
    """Mirror app._playoffs_started (the sim rows' is_complete flag,
    else the week check)."""
    if rows and (rows[0] or {}).get("is_complete"):
        return True
    return bool(playoff_week_start and current_week
                and current_week >= playoff_week_start)


def _install_app(monkeypatch, rows, champ):
    fake = SimpleNamespace(
        _playoff_sim_cached=lambda ctx, platform, block=False: rows,
        _championship_sim_cached=lambda ctx, platform, prows: champ,
        _playoffs_started=_started,
    )
    monkeypatch.setitem(sys.modules, "app", fake)


def _ctx(**over):
    ctx = {
        "league_id": "230916797",
        "season": 2026,
        "current_week": 15,
        "league_settings": {"playoff_week_start": 15, "playoff_teams": 6},
    }
    ctx.update(over)
    return ctx


def _no_bracket(monkeypatch):
    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket",
        lambda platform, league_id, kind, season: [],
    )


def test_completed_zero_pct_beats_stale_title_pct(monkeypatch):
    rows = [
        {"roster_id": "7", "playoff_pct": 0.0, "is_complete": True},
        {"roster_id": "3", "playoff_pct": 100.0, "is_complete": True},
    ]
    champ = [{"roster_id": "7", "title_pct": 18.4}]  # stale, pre-completion
    _install_app(monkeypatch, rows, champ)
    _no_bracket(monkeypatch)
    out = pb.playoff_state_for_ctx(_ctx(), "espn", "7")
    assert out["playoffs_started"] is True
    assert out["title_pct"] == 18.4  # still reported...
    assert out["alive"] is False     # ...but never resurrects the team


def test_final_seed_beyond_field_beats_stale_title_pct(monkeypatch):
    # Rows not yet flagged complete, but the calendar says the regular
    # season is over (week 15 >= playoff start 15) and the final
    # standings seed the viewer 9th in a 6-team field.
    rows = [
        {"roster_id": "7", "playoff_pct": 55.0},
        {"roster_id": "3", "playoff_pct": 100.0},
    ]
    champ = [{"roster_id": "7", "title_pct": 12.0}]
    _install_app(monkeypatch, rows, champ)
    _no_bracket(monkeypatch)
    ctx = _ctx(standings_map={"7": {"seed": 9}, "3": {"seed": 1}})
    out = pb.playoff_state_for_ctx(ctx, "espn", "7")
    assert out["alive"] is False


def test_alive_team_still_alive_via_title_fallback(monkeypatch):
    rows = [
        {"roster_id": "7", "playoff_pct": 100.0, "is_complete": True},
        {"roster_id": "3", "playoff_pct": 0.0, "is_complete": True},
    ]
    champ = [{"roster_id": "7", "title_pct": 25.0}]
    _install_app(monkeypatch, rows, champ)
    _no_bracket(monkeypatch)
    ctx = _ctx(standings_map={"7": 2, "3": 8})
    out = pb.playoff_state_for_ctx(ctx, "espn", "7")
    assert out["alive"] is True


def test_midseason_zero_pct_does_not_eliminate(monkeypatch):
    # Season not complete (week 10 of a week-15 playoff start, rows not
    # flagged complete): the deterministic check must not fire, so a
    # 0.0 in-season sim row leaves alive to the normal paths.
    rows = [{"roster_id": "7", "playoff_pct": 0.0}]
    _install_app(monkeypatch, rows, [])
    _no_bracket(monkeypatch)
    out = pb.playoff_state_for_ctx(_ctx(current_week=10), "espn", "7")
    assert out["playoffs_started"] is False
    assert out["alive"] is None


# ── playoff_state_for_ctx: ESPN account binding around the bracket ──


def test_bracket_fetch_runs_inside_account_scope(monkeypatch):
    rows = [{"roster_id": "7", "playoff_pct": 100.0, "is_complete": True}]
    _install_app(monkeypatch, rows, [])
    seen = {}

    def fake_bracket(platform, league_id, kind, season):
        seen["bound"] = espn_api._bound_espn_account_id.get()
        return [{"t1": 7, "t2": 3, "w": 3, "l": 7}]

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket", fake_bracket)
    out = pb.playoff_state_for_ctx(_ctx(), "espn", "7", account_id=4242)
    assert seen["bound"] == 4242
    assert out["alive"] is False  # bracket itself says out (lost round 1)
    # Scope is restored on exit.
    assert espn_api._bound_espn_account_id.get() is None


def test_no_scope_for_non_espn(monkeypatch):
    rows = [{"roster_id": "7", "playoff_pct": 100.0, "is_complete": True}]
    _install_app(monkeypatch, rows, [])
    seen = {}

    def fake_bracket(platform, league_id, kind, season):
        seen["bound"] = espn_api._bound_espn_account_id.get()
        return []

    monkeypatch.setattr(
        "dashboard_services.platform_api.get_bracket", fake_bracket)
    pb.playoff_state_for_ctx(_ctx(), "sleeper", "7", account_id=4242)
    assert seen["bound"] is None


# ── espn_api: background credential resolution ────────────────────────


@pytest.fixture
def stored_creds(monkeypatch):
    monkeypatch.setattr(espn_api, "_espn_creds", lambda: (None, None))
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda account_id, league_id, season: {
            "espn_s2": "S2-VALUE", "swid": "ABC-123",
        },
    )
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda account_id: None,
    )


def test_background_resolution_without_scope_gets_nothing(stored_creds):
    # No Flask request context in this process: the session-bound path
    # resolves nothing, exactly the production background-thread state.
    s2, swid = espn_api._resolve_espn_request_creds("230916797", 2026)
    assert (s2, swid) == (None, None)
    assert espn_api._has_bound_espn_credentials("230916797", 2026) is False


def test_background_resolution_inside_account_scope(stored_creds):
    with espn_api.espn_account_scope(4242):
        s2, swid = espn_api._resolve_espn_request_creds("230916797", 2026)
        assert s2 == "S2-VALUE"
        assert swid == "{ABC-123}"  # normalized to the braced form
        assert espn_api._has_bound_espn_credentials("230916797", 2026) is True
    # Binding is gone again after the block.
    s2, swid = espn_api._resolve_espn_request_creds("230916797", 2026)
    assert (s2, swid) == (None, None)


def test_account_scope_falls_back_to_any_account_login(monkeypatch):
    monkeypatch.setattr(espn_api, "_espn_creds", lambda: (None, None))
    monkeypatch.setattr(
        "dashboard_services.accounts.get_espn_league_credentials",
        lambda account_id, league_id, season: {},
    )
    monkeypatch.setattr(
        "dashboard_services.accounts.get_any_espn_account_credentials",
        lambda account_id: {"espn_s2": "ANY-S2", "swid": "{ZZ-9}"},
    )
    with espn_api.espn_account_scope(99):
        s2, swid = espn_api._resolve_espn_request_creds("230916797", 2026)
    assert (s2, swid) == ("ANY-S2", "{ZZ-9}")
