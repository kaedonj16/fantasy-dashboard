"""The start-score pool must score K and DEF, not just QB/RB/WR/TE —
with the TRIMMED K/DEF scoring (projection x one leg).

Regression for Kaedon's Week 15, 2026 report (Fleaflicker 92916):
Next Steps told him to start Washington D/ST (proj 6.3) over Seattle
(proj 5.0) while the Lineup Lab's start score ranked Seattle higher.
Root cause: ``start_score_pool_scores`` filtered bundles to
``_SS_POOL_POSITIONS`` (QB/RB/WR/TE), so K/DEF never entered by_pid
and the Next Steps overlay fell back to raw projections for them —
even though the bundle builder has always built K/DEF bundles and
the Start/Sit page scores those rows through the same
``compute_start_score`` path. The pool now includes K/DEF.

But NOT with the generic formula. The 2026-12-17 audit (2026 Weeks
4-14 backtest) found the generic PPG-history legs rank DEF worse
than the raw projection (Spearman 0.245 vs 0.271, top-12 0.530 vs
0.568), the oline leg reads a defense's OWN team's line, and the
pace leg reads its own OFFENSE's plays. So K/DEF pool scores are
trimmed: DEF = projection x the inverted opponent-total Vegas leg
only; K = projection x the weather leg only; every other leg is
neutralized at the scoring call sites. Under the trim the original
Seattle/Washington inversion is GONE: Seattle's hot last-4 no longer
lifts it over Washington — the projection leads again, and only the
opponent-total leg can nudge a defense past a near-tied projection.

These tests pin all of that: K/DEF appear in by_pid / by_pos with
score-kind values, the trimmed values are exactly projection x the
one kept leg with the dropped legs provably ignored, and the
QB/RB/WR/TE values are byte-identical to the pre-widening pool.

The league index originally stayed gated to the four skill positions
(no K/DEF index was printed anywhere). The 2026-12-18 alignment sweep
(item 8) deliberately unified it: every row's %/index derives from
the same value that seated the row, one formula for all positions,
so K/DEF rows now carry an index computed from their trimmed pool
values like everyone else.
"""
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("flask")

import app as appmod  # noqa: E402
import data_building.start_score_bundle as bundle_mod  # noqa: E402


def _bundles():
    out = {}
    for i in range(45):
        out[f"rb{i}"] = {"pos": "RB", "proj_pts": 30.0 - 0.5 * i}
    # Seattle D/ST: proj 5.0 with a hot last-4 (12.0 over 4 played
    # games). Under the GENERIC formula the form blend lifted this to
    # 6.4; under the trim the last-4 is not an input at all, and with
    # no opponent implied total the Vegas leg is neutral, so Seattle
    # scores its raw projection.
    out["dst_sea"] = {
        "pos": "DEF", "proj_pts": 5.0, "last4_ppg": 12.0,
        "recent_ppg": 5.0, "season_ppg": 5.0, "played_games": 4,
    }
    # Washington D/ST: proj 6.3, no form inputs — scores on projection.
    out["dst_was"] = {"pos": "DEF", "proj_pts": 6.3}
    out["k_gano"] = {"pos": "K", "proj_pts": 9.0}
    return out


def _build_pool(monkeypatch, bundles=None):
    if bundles is None:
        bundles = _bundles()
    monkeypatch.setattr(bundle_mod, "variant_for_exact_scoring",
                        lambda *a, **k: "ppr")
    monkeypatch.setattr(bundle_mod, "load_start_score_bundles",
                        lambda *a, **k: bundles)
    index = {pid: {} for pid in bundles}
    monkeypatch.setattr(appmod, "get_players_index_global",
                        lambda *a, **k: index)
    monkeypatch.setattr(appmod, "_live_injury_status_map", lambda: {})
    monkeypatch.setattr(appmod, "_matchup_rank_table",
                        lambda *a, **k: ({}, 32, {}, False))
    appmod._SS_POOL_CACHE.clear()
    appmod._SS_POOL_CACHE_TS.clear()
    pool = appmod.start_score_pool_scores(2026, 15, {"rec": 1.0})
    appmod._SS_POOL_CACHE.clear()
    appmod._SS_POOL_CACHE_TS.clear()
    return pool


def _with_skill_bundles(extra):
    out = {}
    for i in range(45):
        out[f"rb{i}"] = {"pos": "RB", "proj_pts": 30.0 - 0.5 * i}
    out.update(extra)
    return out


def test_pool_scores_k_and_def(monkeypatch):
    pool = _build_pool(monkeypatch)
    assert pool["kind"] == "score"
    # DEF enters by_pid with the pool-computed TRIMMED score: the
    # form blend is gone, so Seattle scores its projection (5.0) and
    # Washington's higher projection (6.3) leads again — the exact
    # opposite of the generic-formula inversion #3784 first shipped.
    assert pool["by_pid"]["dst_sea"] == pytest.approx(5.0)
    assert pool["by_pid"]["dst_was"] == pytest.approx(6.3)
    assert pool["by_pos"]["DEF"] == [
        pytest.approx(6.3), pytest.approx(5.0)]
    # K is scored too (no weather tag -> projection stands).
    assert pool["by_pid"]["k_gano"] == pytest.approx(9.0)
    assert pool["by_pos"]["K"] == [pytest.approx(9.0)]


def test_def_score_is_projection_times_inverted_opp_total(monkeypatch):
    # The one kept DEF leg: a LOW opponent implied total lifts the
    # score (17.0 -> x1.04, the top of the inverted ramp), a HIGH one
    # cuts it (27.0 -> x0.94, the bottom), a mid total is neutral.
    pool = _build_pool(monkeypatch, _with_skill_bundles({
        "dst_low": {"pos": "DEF", "proj_pts": 10.0,
                    "opp_implied_total": 17.0},
        "dst_mid": {"pos": "DEF", "proj_pts": 10.0,
                    "opp_implied_total": 21.0},
        "dst_high": {"pos": "DEF", "proj_pts": 10.0,
                     "opp_implied_total": 27.0},
    }))
    assert pool["by_pid"]["dst_low"] == pytest.approx(10.4)
    assert pool["by_pid"]["dst_mid"] == pytest.approx(10.0)
    assert pool["by_pid"]["dst_high"] == pytest.approx(9.4)


def test_def_dropped_legs_are_provably_ignored(monkeypatch):
    # Same projection and opponent total, wildly different dropped-leg
    # inputs (hot form, perfect bust profile, elite own-team O-line,
    # huge own-offense pace, a wind tag, zero role confidence): the
    # trimmed score must not move a hair.
    pool = _build_pool(monkeypatch, _with_skill_bundles({
        "dst_plain": {"pos": "DEF", "proj_pts": 10.0,
                      "opp_implied_total": 21.0},
        "dst_loaded": {
            "pos": "DEF", "proj_pts": 10.0, "opp_implied_total": 21.0,
            "last4_ppg": 20.0, "recent_ppg": 20.0, "season_ppg": 5.0,
            "played_games": 12, "bust_rate": 0.0, "oline_index": 100,
            "expected_team_plays": 80.0, "league_average_plays": 60.0,
            "weather_kind": "wind", "role_confidence": 0.0,
            "usage_delta": 5.0, "snap_trend": 0.5,
            "implied_total": 30.0,
        },
    }))
    assert pool["by_pid"]["dst_plain"] == pytest.approx(10.0)
    assert pool["by_pid"]["dst_loaded"] == pytest.approx(10.0)


def test_k_score_is_projection_times_weather_only(monkeypatch):
    pool = _build_pool(monkeypatch, _with_skill_bundles({
        # Wind is the largest K leg in the formula: x0.90.
        "k_wind": {"pos": "K", "proj_pts": 10.0,
                   "weather_kind": "wind"},
        # No weather tag -> neutral, projection stands.
        "k_clear": {"pos": "K", "proj_pts": 10.0},
        # Loaded with dropped-leg bait: a 27.0 own implied total would
        # pay +3% under the generic K Vegas leg, the hot last-4 would
        # blend up, the bust profile would lift the floor. Trimmed:
        # none of it counts.
        "k_loaded": {
            "pos": "K", "proj_pts": 10.0, "implied_total": 27.0,
            "opp_implied_total": 17.0, "last4_ppg": 20.0,
            "recent_ppg": 20.0, "season_ppg": 5.0, "played_games": 12,
            "bust_rate": 0.0, "oline_index": 100,
            "expected_team_plays": 80.0, "league_average_plays": 60.0,
            "role_confidence": 0.0,
        },
        # Wind AND a fat implied total: weather counts, Vegas doesn't.
        "k_wind_loaded": {
            "pos": "K", "proj_pts": 10.0, "weather_kind": "wind",
            "implied_total": 27.0, "last4_ppg": 20.0,
            "recent_ppg": 20.0, "season_ppg": 5.0, "played_games": 12,
        },
    }))
    assert pool["by_pid"]["k_wind"] == pytest.approx(9.0)
    assert pool["by_pid"]["k_clear"] == pytest.approx(10.0)
    assert pool["by_pid"]["k_loaded"] == pytest.approx(10.0)
    assert pool["by_pid"]["k_wind_loaded"] == pytest.approx(9.0)


def test_pool_skill_values_unchanged_by_widening(monkeypatch):
    pool = _build_pool(monkeypatch)
    # The 45 RBs score exactly as before the widening (neutral inputs:
    # score == projection), in the same order.
    assert pool["by_pos"]["RB"] == [30.0 - 0.5 * i for i in range(45)]
    for i in range(45):
        assert pool["by_pid"][f"rb{i}"] == 30.0 - 0.5 * i


def test_league_index_covers_k_def_from_trimmed_pool(monkeypatch):
    pool = _build_pool(monkeypatch)
    # Alignment sweep (item 8): the index gate widened from the four
    # skill positions to every pool position, so K/DEF rows resolve an
    # index from their trimmed pool values against their own pool
    # anchors, on the same compressed scale as skill positions.
    def_anchor = appmod.start_score_pool_anchor(pool["by_pos"]["DEF"])
    assert appmod.start_score_league_index(
        2026, 15, {"rec": 1.0}, "DEF", 5.0, 5.0,
        player_id="dst_sea") == appmod.start_score_pct_index(
            5.0, def_anchor)
    k_anchor = appmod.start_score_pool_anchor(pool["by_pos"]["K"])
    assert appmod.start_score_league_index(
        2026, 15, {"rec": 1.0}, "K", 9.0, 9.0,
        player_id="k_gano") == appmod.start_score_pct_index(
            9.0, k_anchor) == 100
    # Skill positions still resolve an index from the same pool.
    assert appmod.start_score_league_index(
        2026, 15, {"rec": 1.0}, "RB", 30.0, 30.0,
        player_id="rb0") == 100
