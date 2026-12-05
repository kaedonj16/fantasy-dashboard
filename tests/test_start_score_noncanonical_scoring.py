"""Non-canonical scoring (milestone bonuses, 2pt conversions) must still
get a score-based start/sit pool.

Regression (2026-12-05, Blackedraw): PR #3432 moved Next Steps onto
``start_score_pool_scores``, but for a league whose scoring matches no
canonical variant the pool silently fell back to raw projections, so
Blackedraw's Next Steps kept saying "start Judkins over Gordon" (the
legacy sub-threshold quiet pass) while the Start/Sit score ranked
Gordon higher. Root cause in ``load_start_score_bundles_for_scoring``'s
re-derivation branch: it REPLACED every bundle's proj_pts with
``weekly_projection_points(load_week_projection(...))``. That loader
returns {} whenever the week's projection file is missing and its
Sleeper fetch is inside the failure-backoff window — exactly the state
of a freshly restarted web process (ephemeral disk, no week file yet)
— so every re-derived proj_pts became 0.0, every score collapsed to 0,
the pool came back kind=None, and callers fell back to projections.
Canonical leagues were immune: their proj_pts comes from the Postgres
bundle plus the live overlay, never from ``load_week_projection``.
The same zeroing hit form fields when the stat-file derivation came
back empty. And every failure was swallowed at logger.debug, so
production logs showed nothing.

The fix: re-derivation only overwrites a field when its source has
data (an empty projection map / empty derivation keeps the bundle's
values), and degradations log at WARNING.

Blackedraw's settings below are verbatim from the Sleeper API
(GET /v1/league/1312067280816832512, captured 2026-12-05).
"""
import json
import logging

import pytest

from data_building import start_score_bundle as ssb

BLACKEDRAW_SCORING = {
    "blk_kick": 2.0,
    "blk_kick_ret_yd": 0.0,
    "bonus_def_fum_td_50p": 0.0,
    "bonus_def_int_td_50p": 0.0,
    "bonus_fd_qb": 0.0,
    "bonus_fd_rb": 0.0,
    "bonus_fd_te": 0.0,
    "bonus_fd_wr": 0.0,
    "bonus_pass_cmp_25": 0.0,
    "bonus_pass_yd_300": 0.0,
    "bonus_pass_yd_400": 3.0,
    "bonus_rec_rb": 0.0,
    "bonus_rec_te": 0.0,
    "bonus_rec_wr": 0.0,
    "bonus_rec_yd_100": 0.0,
    "bonus_rec_yd_200": 5.0,
    "bonus_rush_att_20": 0.0,
    "bonus_rush_rec_yd_100": 0.0,
    "bonus_rush_rec_yd_200": 0.0,
    "bonus_rush_yd_100": 0.0,
    "bonus_rush_yd_200": 5.0,
    "bonus_sack_2p": 0.0,
    "bonus_tkl_10p": 0.0,
    "def_2pt": 0.0,
    "def_3_and_out": 0.5,
    "def_4_and_stop": 1.0,
    "def_forced_punts": 0.0,
    "def_kr_yd": 0.0,
    "def_pass_def": 0.0,
    "def_pr_yd": 0.0,
    "def_st_ff": 1.0,
    "def_st_fum_rec": 1.0,
    "def_st_td": 6.0,
    "def_st_tkl_solo": 0.0,
    "def_td": 6.0,
    "ff": 1.0,
    "fg_ret_yd": 0.0,
    "fgm": 0.0,
    "fgm_0_19": 3.0,
    "fgm_20_29": 3.0,
    "fgm_30_39": 3.0,
    "fgm_40_49": 4.0,
    "fgm_50_59": 5.0,
    "fgm_50p": 0.0,
    "fgm_60p": 6.0,
    "fgm_yds": 0.0,
    "fgm_yds_over_30": 0.0,
    "fgmiss": -1.0,
    "fgmiss_0_19": 0.0,
    "fgmiss_20_29": 0.0,
    "fgmiss_30_39": 0.0,
    "fgmiss_40_49": 0.0,
    "fgmiss_50_59": 0.0,
    "fgmiss_50p": 0.0,
    "fgmiss_60p": 0.0,
    "fum": 0.0,
    "fum_lost": -2.0,
    "fum_rec": 2.0,
    "fum_rec_td": 6.0,
    "fum_ret_yd": 0.0,
    "idp_pass_def_3p": 0.0,
    "idp_sack_yd": 0.0,
    "int": 2.0,
    "int_ret_yd": 0.0,
    "kr_yd": 0.0,
    "pass_2pt": 2.0,
    "pass_att": 0.0,
    "pass_cmp": 0.0,
    "pass_cmp_40p": 0.0,
    "pass_fd": 0.0,
    "pass_inc": 0.0,
    "pass_int": -2.0,
    "pass_int_td": 0.0,
    "pass_sack": 0.0,
    "pass_td": 4.0,
    "pass_td_40p": 0.0,
    "pass_td_50p": 0.0,
    "pass_yd": 0.04,
    "pr_yd": 0.0,
    "pts_allow": 0.0,
    "pts_allow_0": 10.0,
    "pts_allow_14_20": 1.0,
    "pts_allow_1_6": 7.0,
    "pts_allow_21_27": 0.0,
    "pts_allow_28_34": -1.0,
    "pts_allow_35p": -4.0,
    "pts_allow_7_13": 4.0,
    "qb_hit": 0.0,
    "rec": 1.0,
    "rec_0_4": 0.0,
    "rec_10_19": 0.0,
    "rec_20_29": 0.0,
    "rec_2pt": 2.0,
    "rec_30_39": 0.0,
    "rec_40p": 0.0,
    "rec_5_9": 0.0,
    "rec_fd": 0.0,
    "rec_td": 6.0,
    "rec_td_40p": 0.0,
    "rec_td_50p": 0.0,
    "rec_yd": 0.1,
    "rush_2pt": 2.0,
    "rush_40p": 0.0,
    "rush_att": 0.0,
    "rush_fd": 0.0,
    "rush_td": 6.0,
    "rush_td_40p": 0.0,
    "rush_td_50p": 0.0,
    "rush_yd": 0.1,
    "sack": 1.0,
    "sack_yd": 0.0,
    "safe": 2.0,
    "st_ff": 1.0,
    "st_fum_rec": 1.0,
    "st_td": 6.0,
    "st_tkl_solo": 0.0,
    "tkl": 0.0,
    "tkl_ast": 0.0,
    "tkl_loss": 0.0,
    "tkl_solo": 0.0,
    "xpm": 1.0,
    "xpmiss": -1.0,
    "yds_allow": 0.0,
    "yds_allow_0_100": 0.0,
    "yds_allow_100_199": 0.0,
    "yds_allow_200_299": 0.0,
    "yds_allow_300_349": 0.0,
    "yds_allow_350_399": 0.0,
    "yds_allow_400_449": 0.0,
    "yds_allow_450_499": 0.0,
    "yds_allow_500_549": 0.0,
    "yds_allow_550p": 0.0
}

SEASON, WEEK = 2031, 7
GORDON, JUDKINS = "12495", "12512"


# ---------------------------------------------------------------------------
# Fakes (mirrors tests/test_start_score_bundle.py's prod-shaped fake DB:
# bundle rows served as already-parsed JSONB dicts, as psycopg3 returns).
# ---------------------------------------------------------------------------

class _FakeResult:
    def __init__(self, rows=None):
        self._rows = rows or []

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else {}


class _FakeConn:
    def __init__(self, bundles):
        self._bundles = bundles  # {pid: bundle dict} for variant "ppr"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        if "FROM start_score_bundle" in sql:
            _season, _week, _variant, pids = params
            rows = [{"player_id": p, "bundle": self._bundles[p]}
                    for p in pids if p in self._bundles]
            return _FakeResult(rows)
        return _FakeResult()


def _bundle(pid, proj, recent, last4, season_ppg, played=11):
    return {
        "pos": "RB", "team": "MIA" if pid == GORDON else "CLE",
        "opponent": "NYJ", "on_bye": False, "proj_pts": proj,
        "recent_ppg": recent, "last4_ppg": last4, "last4_ppg_lead": None,
        "lead_pid": None, "season_ppg_lead": None, "recent_ppg_lead": None,
        "usage_delta_lead": None, "snap_trend_lead": None,
        "exp_last4_ppg": 10.0, "absence_weeks": None,
        "season_ppg": season_ppg, "bust_rate": 0.25, "usage_delta": 1.0,
        "usage_season_avg": 15.0, "played_games": played,
        "snap_trend": 0.0, "implied_total": 23.0, "low_total_team": False,
        "weather_kind": None, "weather_label": None, "oline_index": 60.0,
        "expected_team_plays": 64.0, "league_average_plays": 63.0,
        "role_confidence": 0.8, "injury_status": None,
    }


def _base_bundles(n_fillers=44):
    bundles = {
        GORDON: _bundle(GORDON, 9.7, 10.0, 11.0, 10.2),
        JUDKINS: _bundle(JUDKINS, 11.5, 10.0, 11.0, 10.2),
    }
    for i in range(n_fillers):
        pid = str(30000 + i)
        bundles[pid] = _bundle(pid, 5.0, 6.0, 6.0, 6.0)
    return bundles


def _patch_loader(monkeypatch, bundles, proj_map, derived):
    from contextlib import contextmanager

    @contextmanager
    def _fake_conn():
        yield _FakeConn(bundles)

    monkeypatch.setattr("dashboard_services.db.get_conn", _fake_conn)
    # No live-projection network fetch inside load_start_score_bundles.
    monkeypatch.setattr(ssb, "_fetch_live_projection_map",
                        lambda season, week: {})
    monkeypatch.setattr(ssb, "derive_start_sit_inputs",
                        lambda season, scoring: derived)
    monkeypatch.setattr(ssb, "_variant_week_points",
                        lambda season, scoring: ({}, {}))
    import utils.utils as uu
    monkeypatch.setattr(uu, "load_week_projection",
                        lambda s, w: proj_map)


def _derived_strong_gordon():
    return {
        GORDON: {"recent_ppg": 14.0, "last4_ppg": 15.0, "season_ppg": 13.0,
                 "usage_delta": 2.0, "usage_season_avg": 16.0,
                 "played_games": 11},
        JUDKINS: {"recent_ppg": 8.0, "last4_ppg": 8.0, "season_ppg": 9.0,
                  "usage_delta": -1.0, "usage_season_avg": 18.0,
                  "played_games": 11},
    }


# ---------------------------------------------------------------------------
# The gate: Blackedraw is non-canonical, so the re-derivation branch runs.
# ---------------------------------------------------------------------------

def test_blackedraw_settings_are_noncanonical():
    assert ssb.variant_for_exact_scoring(BLACKEDRAW_SCORING) is None
    from utils.proj_variant import pick_proj_variant
    assert pick_proj_variant(BLACKEDRAW_SCORING) == "ppr"


# ---------------------------------------------------------------------------
# (a) Bundles are produced, re-derived exactly under the league's settings
# ---------------------------------------------------------------------------

def test_rederived_bundles_use_league_exact_projection(monkeypatch):
    from utils.fantasy_scoring import score_stats

    bundles = _base_bundles(0)
    # Judkins' projected line crosses the 200-rush-yard milestone:
    # under Blackedraw that is +5 the plain PPR total does not have.
    raw = {"rush_att": 24, "rush_yd": 210, "rush_td": 1, "rec_tgt": 2,
           "rec": 1, "rec_yd": 6}
    proj_map = {
        JUDKINS: {"raw_stats": raw, "ppr": 28.6},
        GORDON: {"raw_stats": {"rush_att": 13, "rush_yd": 58, "rec": 2,
                               "rec_yd": 13, "rec_tgt": 3}, "ppr": 9.7},
    }
    _patch_loader(monkeypatch, bundles, proj_map, _derived_strong_gordon())

    out = ssb.load_start_score_bundles_for_scoring(
        SEASON, WEEK, BLACKEDRAW_SCORING, list(bundles))
    assert set(out) == {GORDON, JUDKINS}
    expected = score_stats(raw, BLACKEDRAW_SCORING, "RB")
    ppr_expected = score_stats(raw, ssb.VARIANT_SCORING["ppr"], "RB")
    assert out[JUDKINS]["proj_pts"] == pytest.approx(round(expected, 1))
    assert out[JUDKINS]["proj_pts"] > ppr_expected  # milestone bonus in
    # Form fields came from the derivation, not the base bundle.
    assert out[GORDON]["recent_ppg"] == 14.0
    assert out[GORDON]["last4_ppg"] == 15.0


# ---------------------------------------------------------------------------
# The prod trap: projection source unavailable must not zero the pool
# ---------------------------------------------------------------------------

def test_empty_proj_map_keeps_bundle_proj_pts(monkeypatch, caplog):
    bundles = _base_bundles(0)
    _patch_loader(monkeypatch, bundles, {}, _derived_strong_gordon())

    with caplog.at_level(logging.WARNING,
                         logger="data_building.start_score_bundle"):
        out = ssb.load_start_score_bundles_for_scoring(
            SEASON, WEEK, BLACKEDRAW_SCORING, list(bundles))
    assert set(out) == {GORDON, JUDKINS}
    # Bundle proj_pts (batch + live overlay) stand; nothing zeroed.
    assert out[GORDON]["proj_pts"] == 9.7
    assert out[JUDKINS]["proj_pts"] == 11.5
    # Form still re-derived exactly from the healthy derivation.
    assert out[GORDON]["recent_ppg"] == 14.0
    assert any("week projection map unavailable" in r.message
               for r in caplog.records if r.levelno >= logging.WARNING)


def test_empty_derivation_keeps_bundle_form(monkeypatch, caplog):
    bundles = _base_bundles(0)
    proj_map = {GORDON: {"ppr": 9.7}, JUDKINS: {"ppr": 11.5}}
    _patch_loader(monkeypatch, bundles, proj_map, {})

    with caplog.at_level(logging.WARNING,
                         logger="data_building.start_score_bundle"):
        out = ssb.load_start_score_bundles_for_scoring(
            SEASON, WEEK, BLACKEDRAW_SCORING, list(bundles))
    assert set(out) == {GORDON, JUDKINS}
    for pid in (GORDON, JUDKINS):
        assert out[pid]["recent_ppg"] == 10.0   # bundle value, not 0.0
        assert out[pid]["last4_ppg"] == 11.0
        assert out[pid]["season_ppg"] == 10.2
        assert out[pid]["played_games"] == 11
        assert out[pid]["bust_rate"] == 0.25    # not erased to None
    assert any("form derivation empty" in r.message
               for r in caplog.records if r.levelno >= logging.WARNING)


# ---------------------------------------------------------------------------
# (c) Failures inside re-derivation are loud, never swallowed
# ---------------------------------------------------------------------------

def test_rederivation_exception_is_logged_loudly(monkeypatch, caplog):
    bundles = _base_bundles(0)
    _patch_loader(monkeypatch, bundles, {}, _derived_strong_gordon())

    def _boom(season, scoring):
        raise RuntimeError("stat files exploded")

    monkeypatch.setattr(ssb, "derive_start_sit_inputs", _boom)
    with caplog.at_level(logging.WARNING,
                         logger="data_building.start_score_bundle"):
        out = ssb.load_start_score_bundles_for_scoring(
            SEASON, WEEK, BLACKEDRAW_SCORING, list(bundles))
    assert out == {}  # fail-open for callers, as before
    loud = [r for r in caplog.records if r.levelno >= logging.WARNING
            and "load_start_score_bundles_for_scoring failed" in r.message]
    assert loud and loud[0].exc_info is not None


def test_missing_base_bundles_is_logged_loudly(monkeypatch, caplog):
    _patch_loader(monkeypatch, {}, {}, {})
    with caplog.at_level(logging.WARNING,
                         logger="data_building.start_score_bundle"):
        out = ssb.load_start_score_bundles_for_scoring(
            SEASON, WEEK, BLACKEDRAW_SCORING, [GORDON, JUDKINS])
    assert out == {}
    assert any("no ppr bundles" in r.message
               for r in caplog.records if r.levelno >= logging.WARNING)


# ---------------------------------------------------------------------------
# (d) Canonical PPR path is untouched by the re-derivation changes
# ---------------------------------------------------------------------------

def test_canonical_ppr_bundles_pass_through(monkeypatch):
    bundles = _base_bundles(0)

    def _no_rederive(*a, **k):
        raise AssertionError("canonical path must not re-derive")

    _patch_loader(monkeypatch, bundles, {}, {})
    monkeypatch.setattr(ssb, "derive_start_sit_inputs", _no_rederive)
    out = ssb.load_start_score_bundles_for_scoring(
        SEASON, WEEK, {"rec": 1.0, "pass_td": 4.0}, list(bundles))
    assert out == bundles


# ---------------------------------------------------------------------------
# (b) The pool itself: score-kind under Blackedraw even with the
# projection source down (the exact production state from 2026-12-05)
# ---------------------------------------------------------------------------

def test_pool_is_score_kind_for_blackedraw_with_proj_source_down(monkeypatch):
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    import app as appmod

    bundles = _base_bundles()
    _patch_loader(monkeypatch, bundles, {}, _derived_strong_gordon())
    monkeypatch.setattr(appmod, "get_players_index_global",
                        lambda *a, **k: {pid: {"pos": "RB", "team": "MIA"}
                                         for pid in bundles})
    monkeypatch.setattr(appmod, "get_players_global", lambda *a, **k: {})
    appmod._SS_POOL_CACHE.clear()
    appmod._SS_POOL_CACHE_TS.clear()
    try:
        pool = appmod.start_score_pool_scores(
            SEASON, WEEK, BLACKEDRAW_SCORING)
    finally:
        appmod._SS_POOL_CACHE.clear()
        appmod._SS_POOL_CACHE_TS.clear()
    assert pool["kind"] == "score"
    # Gordon's stronger form beats Judkins' higher raw projection —
    # the W13 call the boards made and Next Steps contradicted.
    assert pool["by_pid"][GORDON] > pool["by_pid"][JUDKINS] > 0
