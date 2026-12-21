"""Playoff-run sim-state verdict must be cheap and cached.

Production regression, 2026-12-20 (Blackedraw, Sleeper 1312067280816832512,
playoff week 2): dashboard_shell body_ms was 10451/10676 on consecutive
loads. Profiling build_dashboard_body on the real league context showed
_render_next_steps_queue at ~3.1s of a 3.3s warm-process body, and inside
it two build_sim_state calls at ~1.05s each. The league's regular season
is complete, so _build_sim_state_impl's answer is None -- but it reached
that verdict only AFTER build_ppg_map, which runs a player_values query
plus a live Sleeper projection fetch (fetch_week_projections has no
cache), and build_sim_state cached only non-None states, so the None
verdict was re-paid in full by both callers on every render, all
playoffs long. A fresh process paid ~10.2s for its first body.

The fixture below is that production shape: 12 teams, every record
finalized through week 14, playoff_week_start 15, current_week 16.
"""

import pytest

# simulate_playoff_odds imports numpy at module load and the fixtures
# build pandas frames. The fast "lint" CI shard lacks both, so guard
# first -- otherwise importing here raises at COLLECTION and aborts the
# whole run (same convention as test_playoff_odds_season_guard.py).
pytest.importorskip("numpy")
pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

import data_building.simulate_playoff_odds as spo  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_sim_caches():
    spo._SIM_STATE_CACHE.clear()
    spo._SIM_FREEZE_CACHE.clear()
    yield
    spo._SIM_STATE_CACHE.clear()
    spo._SIM_FREEZE_CACHE.clear()


def _team_stats(records):
    owners = [f"Team {i}" for i in range(1, len(records) + 1)]
    return pd.DataFrame({
        "owner": owners,
        "Wins": [w for w, _ in records],
        "Losses": [l for _, l in records],
        "Ties": [0] * len(records),
        "PF": [1500.0 + 31.0 * i for i in range(len(records))],
        "PA": [1400.0 + 17.0 * i for i in range(len(records))],
        "AVG": [112.0 + i for i in range(len(records))],
        "STD": [18.0] * len(records),
        "G": [w + l for w, l in records],
    })


def _playoff_ctx(games=14):
    """Regular season complete: every team has `games` finalized games
    and playoff_week_start is games+1, so no regular-season weeks
    remain. current_week sits inside the playoffs, as in production."""
    records = [(10, 4), (10, 4), (9, 5), (9, 5), (8, 6), (8, 6),
               (7, 7), (7, 7), (6, 8), (5, 9), (4, 10), (3, 11)]
    records = [(w * games // 14, l * games // 14) for w, l in records]
    owners = [f"Team {i}" for i in range(1, 13)]
    return {
        "league_id": "1312067280816832512",
        "season": 2026,
        "current_week": games + 2,
        "league_settings": {"playoff_week_start": games + 1,
                            "playoff_teams": 6},
        "team_stats": _team_stats(records),
        "roster_map": {i + 1: owner for i, owner in enumerate(owners)},
        "rosters": [
            {"roster_id": i + 1, "owner_id": f"u{i + 1}",
             "players": [f"{1000 + i * 20 + j}" for j in range(16)],
             "starters": [f"{1000 + i * 20 + j}" for j in range(9)],
             "settings": {"wins": w, "losses": l}}
            for i, (w, l) in enumerate(records)
        ],
        "roster_positions": ["QB", "RB", "RB", "WR", "WR", "WR", "TE",
                             "FLEX", "K", "DEF", "BN", "BN", "BN", "BN"],
        "raw_scoring_settings": {"rec": 1.0, "pass_td": 4.0},
    }


class _PpgConsulted(Exception):
    """Sentinel: build_ppg_map (the projection fetch + values sweep) ran."""


def _raising_ppg(_ctx):
    raise _PpgConsulted


def test_playoff_complete_verdict_never_consults_ppg_map(monkeypatch):
    # The old impl called build_ppg_map BEFORE the season-complete
    # check, so this stub would raise out of both entry points.
    monkeypatch.setattr(spo, "build_ppg_map", _raising_ppg)
    ctx = _playoff_ctx()
    assert spo._build_sim_state_impl(ctx) is None
    assert spo.build_sim_state(ctx) is None
    assert spo.peek_sim_state(ctx) is None


def test_inseason_ctx_still_consults_ppg_map(monkeypatch):
    # The reorder must not skip the projection build while regular
    # season weeks remain: with 10 of 14 weeks finalized the impl
    # proceeds into build_ppg_map (the sentinel proves it was reached).
    monkeypatch.setattr(spo, "build_ppg_map", _raising_ppg)
    ctx = _playoff_ctx(games=10)
    with pytest.raises(_PpgConsulted):
        spo._build_sim_state_impl(ctx)


def test_negative_verdict_cached_under_signature(monkeypatch):
    calls = {"n": 0}

    def _impl(_ctx, platform="sleeper"):
        calls["n"] += 1
        return None

    monkeypatch.setattr(spo, "_build_sim_state_impl", _impl)
    ctx = _playoff_ctx()
    assert spo.build_sim_state(ctx) is None
    assert spo.build_sim_state(ctx) is None
    assert calls["n"] == 1  # second call served by the negative entry
    assert spo.peek_sim_state(ctx) is None
    # A changed roster is a different signature: the verdict must not
    # leak across inputs.
    ctx2 = _playoff_ctx()
    ctx2["rosters"][0]["players"] = ctx2["rosters"][0]["players"] + ["9999"]
    assert spo.build_sim_state(ctx2) is None
    assert calls["n"] == 2


def test_positive_state_still_cached_and_copied(monkeypatch):
    calls = {"n": 0}

    def _impl(_ctx, platform="sleeper"):
        calls["n"] += 1
        return {"teams": [{"roster_id": 1}], "seed": 7}

    monkeypatch.setattr(spo, "_build_sim_state_impl", _impl)
    ctx = _playoff_ctx()
    first = spo.build_sim_state(ctx)
    second = spo.build_sim_state(ctx)
    assert calls["n"] == 1
    assert first == second == {"teams": [{"roster_id": 1}], "seed": 7}
    assert first is not second  # callers get copies, never the entry
    assert spo.peek_sim_state(ctx) == first
