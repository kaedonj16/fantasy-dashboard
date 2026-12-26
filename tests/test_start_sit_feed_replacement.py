"""Feed-priced replacement release (Kaedon, 2026-12-17): when the
projection feed publishes NO line at all for a player's room lead
this week while pricing the player himself at a starter's level,
the feed has already moved the role -- so the projection cap
(2026-11-20) and the handcuff lead rule (2026-11-19) stand down
for that player and his raw inputs score, exactly as they do when
the lead is Out / on bye.

Why: Week 15, 2026, the TB room. The lead was only Questionable
(ankle, plus off-field noise the feed had clearly acted on): the
feed carried no projection line for him at all, while his backup
was priced as the starter (a 12.9-point line on 13.4 projected
carries). The two rules still judged the backup on his old
handcuff world -- the cap cut 12.9 to about 6.0 against a 5-game,
19-carry workload sample (4.2 expected PPG), and the lead blend
pulled what was left toward his shared-games average -- so he
scored below the pool floor (7.3) and the board shipped with no
TB RB at all.

The release test (utils.start_sit.feed_priced_replacement) is
narrow and fails closed on every leg: the lead must have no line
(None / non-positive), the lead must have a demonstrated per-game
level, and the player's own projection must reach PROJ_CAP_RATIO
(0.70 -- the module's one credibility ratio) of that level.

Guards pinned here:
- a lead who is active WITH a projection line keeps the backup
  filtered and capped exactly as before (the Emmett Johnson case:
  his lead was active with a line);
- a Questionable lead WITH a line, even a small one, is still
  filtered -- only the no-line lead trips the release;
- a no-line lead whose backup is priced below the starter share
  (a part-share replacement) changes nothing.

Layers covered:
- the pure predicate (utils.start_sit.feed_priced_replacement):
  fires on the Week 15 shape, exact ratio boundary, every guard;
- the adjusted helpers (cap_projection /
  lead_adjusted_last4_ppg / lead_adjusted_score_inputs): the
  lead_released flag returns raw inputs, and the default path is
  byte-for-byte the old behavior;
- the ranked paths (app.build_start_sit_pool_export +
  app.start_score_pool_scores): the scorer receives the raw
  projection and raw form for the released backup, identically on
  both paths, and the capped + blended inputs under each guard;
- Autopilot's pool-identical scorer
  (dashboard_services.autopilot_plan._player_score) agrees.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

from utils.start_sit import (
    PROJ_CAP_RATIO, cap_projection, feed_priced_replacement,
    lead_adjusted_last4_ppg, lead_adjusted_score_inputs)


# ---------------------------------------------------------------------------
# Pure predicate
# ---------------------------------------------------------------------------

def test_release_fires_on_the_week15_shape():
    # No line at all for the lead (None, or the 0.0 a bundle carries
    # when the feed publishes nothing), a demonstrated lead level,
    # and a starter-level line for the backup.
    assert feed_priced_replacement(12.9, None, 18.3) is True
    assert feed_priced_replacement(12.9, 0.0, 18.3) is True


def test_release_boundary_is_the_cap_ratio_of_the_lead_level():
    line = PROJ_CAP_RATIO * 18.3
    assert feed_priced_replacement(line, None, 18.3) is True
    assert feed_priced_replacement(line - 0.01, None, 18.3) is False


def test_release_blocked_when_lead_has_any_line():
    # The Emmett Johnson guard: the lead is active WITH a projection
    # line, so the backup stays a handcuff for scoring purposes no
    # matter how big his own line is.
    assert feed_priced_replacement(16.0, 19.8, 20.0) is False
    # A Questionable lead with even a small line is still filtered:
    # only the no-line lead trips the release.
    assert feed_priced_replacement(12.9, 3.0, 18.3) is False


def test_release_blocked_for_a_part_share_replacement():
    # No line for the lead, but the feed prices the backup well
    # below the starter share of the lead's level: a committee
    # replacement, not the room's starter.
    assert feed_priced_replacement(8.0, None, 18.3) is False


def test_release_fails_closed_without_evidence():
    assert feed_priced_replacement(12.9, None, None) is False
    assert feed_priced_replacement(12.9, None, 0.0) is False
    assert feed_priced_replacement(None, None, 18.3) is False
    assert feed_priced_replacement(0.0, None, 18.3) is False
    assert feed_priced_replacement("junk", None, 18.3) is False
    assert feed_priced_replacement(12.9, "junk", 18.3) is False


# ---------------------------------------------------------------------------
# The adjusted helpers under the flag (and unchanged without it)
# ---------------------------------------------------------------------------

def test_cap_stands_down_only_when_released():
    # The Week 15 numbers: 4.2 expected on the old workload would
    # cap 12.9 to 6.0; released, the line stands raw.
    assert cap_projection(12.9, 4.2) == pytest.approx(4.2 / PROJ_CAP_RATIO)
    assert cap_projection(12.9, 4.2, lead_released=True) == 12.9
    assert cap_projection(12.9, None, lead_released=True) == 12.9


def test_lead_inputs_stand_down_only_when_released():
    raw = (12.9, 4.3, 4.9, 2.0, 0.05)
    kw = dict(season_ppg_lead=4.9, recent_ppg_lead=4.3,
              usage_delta_lead=0.5, snap_trend_lead=0.0,
              lead_pid="1", lead_status="Questionable")
    assert lead_adjusted_score_inputs(*raw, lead_released=True,
                                      **kw) == raw
    # Default path unchanged: the projection blends toward the
    # shared-games average and the inputs swap.
    adj = lead_adjusted_score_inputs(*raw, **kw)
    assert adj != raw
    assert adj[0] == pytest.approx(0.5 * 12.9 + 0.5 * 4.9)
    assert adj[1:] == (4.3, 4.9, 0.5, 0.0)


def test_lead_last4_stands_down_only_when_released():
    assert lead_adjusted_last4_ppg(
        6.5, 4.3, "1", lead_status="Questionable",
        lead_released=True) == 6.5
    assert lead_adjusted_last4_ppg(
        6.5, 4.3, "1", lead_status="Questionable") == 4.3


# ---------------------------------------------------------------------------
# Ranked paths: export (fake scorer) + pool parity (real scorer)
# ---------------------------------------------------------------------------

FAKE_INDEX = {
    "1": {"full_name": "Room Lead", "team": "TB"},
    "2": {"full_name": "The Replacement", "team": "TB"},
}


def _bundle(pos, proj, **over):
    b = {
        "pos": pos, "proj_pts": proj, "on_bye": False,
        "recent_ppg": 10.0, "season_ppg": 9.0, "last4_ppg": None,
        "last4_ppg_lead": None, "lead_pid": None, "played_games": None,
        "season_ppg_lead": None, "recent_ppg_lead": None,
        "usage_delta_lead": None, "snap_trend_lead": None,
        "exp_last4_ppg": None,
        "opponent": None, "usage_delta": None, "usage_season_avg": None,
        "injury_status": "", "implied_total": None, "bust_rate": None,
        "weather_kind": None, "oline_index": None,
        "expected_team_plays": None, "league_average_plays": None,
        "role_confidence": None, "snap_trend": None,
        "low_total_team": False,
    }
    b.update(over)
    return b


def _room_bundles(lead_proj=0.0, backup_proj=12.9):
    """The Week 15 TB room shape: a Questionable lead whose bundle
    carries no usable line, and his backup priced as the starter on
    a thin handcuff workload sample."""
    return {
        "1": _bundle("RB", lead_proj, recent_ppg=18.0, season_ppg=18.3,
                     last4_ppg=18.5, played_games=13, opponent="NO",
                     injury_status="Questionable"),
        "2": _bundle("RB", backup_proj, recent_ppg=4.3, season_ppg=4.9,
                     last4_ppg=6.5, last4_ppg_lead=4.3,
                     season_ppg_lead=4.9, recent_ppg_lead=4.3,
                     usage_delta=2.0, usage_delta_lead=0.5,
                     snap_trend=0.05, snap_trend_lead=0.0,
                     exp_last4_ppg=4.2, played_games=5, lead_pid="1",
                     opponent="NO"),
    }


def _fake_compute_start_score(
    proj_pts, *, on_bye=False, recent_ppg=0.0, season_ppg=0.0,
    last4_ppg=None, def_rank=None, def_total=32, usage_delta=None,
    usage_season_avg=None, injury_status=None, played_games=None,
    implied_total=None, opp_implied_total=None, bust_rate=None,
    weather_kind=None, position=None,
    oline_index=None, expected_team_plays=None, league_average_plays=None,
    role_confidence=None, snap_trend=None, low_total_team=False,
):
    _fake_compute_start_score.seen.append(
        {"proj_pts": proj_pts, "last4_ppg": last4_ppg,
         "recent_ppg": recent_ppg, "season_ppg": season_ppg,
         "usage_delta": usage_delta, "snap_trend": snap_trend,
         "played_games": played_games})
    return (float(proj_pts) * 2.0, {}, None)


_fake_compute_start_score.seen = []


@pytest.fixture()
def export_env(monkeypatch):
    import app as appmod
    import data_building.start_score_bundle as bundle_mod
    import utils.start_sit_score as score_mod

    state = {"bundles": {}}
    monkeypatch.setattr(bundle_mod, "variant_for_exact_scoring",
                        lambda scoring: "ppr")
    monkeypatch.setattr(
        bundle_mod, "load_start_score_bundles",
        lambda season, week, variant, pids: dict(state["bundles"]))
    # The export gates on bundle existence before loading (2026-12-26);
    # the fake layer answers it from the same fake bundle set.
    monkeypatch.setattr(bundle_mod, "start_score_bundles_exist",
                        lambda season, week, variant: bool(state["bundles"]))
    monkeypatch.setattr(score_mod, "compute_start_score",
                        _fake_compute_start_score)
    _fake_compute_start_score.seen = []
    monkeypatch.setattr(appmod, "get_players_index_global",
                        lambda: dict(FAKE_INDEX))
    monkeypatch.setattr(appmod, "get_players_global", lambda: {})
    monkeypatch.setattr(
        appmod, "_matchup_rank_table",
        lambda season, position, scoring_settings=None: (
            {"NO": 20}, 32, {}, False))
    appmod._SS_EXPORT_CACHE.clear()
    appmod._SS_EXPORT_CACHE_TS.clear()
    appmod._SS_EXPORT_MISS_CACHE_TS.clear()
    yield state
    appmod._SS_EXPORT_CACHE.clear()
    appmod._SS_EXPORT_CACHE_TS.clear()
    appmod._SS_EXPORT_MISS_CACHE_TS.clear()


def _backup_seen():
    # The lead's own row is scored too (and dropped when his line
    # is 0.0); the backup is the call with his 5 played games.
    mine = [s for s in _fake_compute_start_score.seen
            if s["played_games"] == 5]
    assert len(mine) == 1
    return mine[0]


def test_export_released_backup_scores_on_raw_inputs(export_env):
    import app as appmod

    export_env["bundles"] = _room_bundles()
    out = appmod.build_start_sit_pool_export(2026, 15)
    seen = _backup_seen()
    # Uncapped, unblended: the scorer saw the raw line and raw form.
    assert seen["proj_pts"] == 12.9
    assert seen["last4_ppg"] == 6.5
    assert seen["usage_delta"] == 2.0
    assert seen["snap_trend"] == 0.05
    rows = {r["pid"]: r for r in out["RB"]}
    assert rows["2"]["value"] == pytest.approx(2.0 * 12.9)
    # The displayed projection line stays the raw bundle value.
    assert rows["2"]["proj"] == 12.9


def test_export_guard_lead_with_a_line_stays_filtered(export_env):
    import app as appmod

    export_env["bundles"] = _room_bundles(lead_proj=17.5)
    appmod.build_start_sit_pool_export(2026, 15)
    seen = _backup_seen()
    # Capped to 6.0, then blended halfway toward the shared-games
    # average (4.9): 5.45 -- and the form runs on the shared games.
    capped = cap_projection(12.9, 4.2)
    assert seen["proj_pts"] == pytest.approx(0.5 * capped + 0.5 * 4.9)
    assert seen["last4_ppg"] == 4.3
    assert seen["usage_delta"] == 0.5
    assert seen["snap_trend"] == 0.0


def test_export_guard_part_share_backup_stays_filtered(export_env):
    import app as appmod

    # 8.0 is below 0.70 x the lead's 18.3: no release, same
    # capped + blended treatment as the guard above.
    export_env["bundles"] = _room_bundles(backup_proj=8.0)
    appmod.build_start_sit_pool_export(2026, 15)
    seen = _backup_seen()
    capped = cap_projection(8.0, 4.2)
    assert seen["proj_pts"] == pytest.approx(0.5 * capped + 0.5 * 4.9)
    assert seen["last4_ppg"] == 4.3


def test_export_no_bundles_short_circuits_before_index_load(
        export_env, monkeypatch):
    """A bundle-less week (the next week before its batch exists) must
    503 off the existence probe alone: the players index and the live
    injury map -- whose load can trigger the locked ~38MB Sleeper
    players fetch -- are never touched, and the miss is negative-cached
    so a repeat poll inside the TTL does not even re-probe."""
    import app as appmod
    import data_building.start_score_bundle as bundle_mod

    probes = []

    def _no_bundles(season, week, variant):
        probes.append((season, week, variant))
        return False

    monkeypatch.setattr(bundle_mod, "start_score_bundles_exist", _no_bundles)

    def _boom():
        raise AssertionError(
            "index / injury load must not run for a bundle-less week")

    monkeypatch.setattr(appmod, "get_players_index_global", _boom)
    monkeypatch.setattr(appmod, "_live_injury_status_map", _boom)
    appmod._SS_EXPORT_MISS_CACHE_TS.clear()
    try:
        assert appmod.build_start_sit_pool_export(2026, 17) is None
        assert probes == [(2026, 17, "ppr")]
        # Negative cache: the repeat request answers from the miss
        # cache, no second probe, still no index load.
        assert appmod.build_start_sit_pool_export(2026, 17) is None
        assert probes == [(2026, 17, "ppr")]
    finally:
        appmod._SS_EXPORT_MISS_CACHE_TS.clear()


def test_export_inconclusive_probe_falls_through_to_the_load(
        export_env, monkeypatch):
    """Probe None (DB unreachable) is not "no bundles": the export
    proceeds down the normal load path, which decides on its own
    result exactly as it did before the gate existed."""
    import app as appmod
    import data_building.start_score_bundle as bundle_mod

    monkeypatch.setattr(bundle_mod, "start_score_bundles_exist",
                        lambda season, week, variant: None)
    export_env["bundles"] = _room_bundles(lead_proj=17.5)
    out = appmod.build_start_sit_pool_export(2026, 15)
    assert out is not None
    assert {r["pid"] for r in out["RB"]} == {"1", "2"}


@pytest.fixture()
def parity_env(monkeypatch):
    import app as appmod
    import data_building.start_score_bundle as bundle_mod

    state = {"bundles": {}}
    monkeypatch.setattr(bundle_mod, "variant_for_exact_scoring",
                        lambda scoring: "ppr")
    monkeypatch.setattr(
        bundle_mod, "load_start_score_bundles",
        lambda season, week, variant, pids: dict(state["bundles"]))
    monkeypatch.setattr(bundle_mod, "start_score_bundles_exist",
                        lambda season, week, variant: bool(state["bundles"]))
    monkeypatch.setattr(
        bundle_mod, "load_start_score_bundles_for_scoring",
        lambda season, week, scoring, pids: dict(state["bundles"]))
    monkeypatch.setattr(appmod, "get_players_index_global",
                        lambda: dict(FAKE_INDEX))
    monkeypatch.setattr(appmod, "get_players_global", lambda: {})
    monkeypatch.setattr(
        appmod, "_matchup_rank_table",
        lambda season, position, scoring_settings=None: (
            {"NO": 20}, 32, {}, False))
    monkeypatch.setattr(appmod, "_SS_POOL_MIN_BUNDLES", 1)
    appmod._SS_EXPORT_CACHE.clear()
    appmod._SS_EXPORT_CACHE_TS.clear()
    appmod._SS_EXPORT_MISS_CACHE_TS.clear()
    appmod._SS_POOL_CACHE.clear()
    appmod._SS_POOL_CACHE_TS.clear()
    yield state
    appmod._SS_EXPORT_CACHE.clear()
    appmod._SS_EXPORT_CACHE_TS.clear()
    appmod._SS_EXPORT_MISS_CACHE_TS.clear()
    appmod._SS_POOL_CACHE.clear()
    appmod._SS_POOL_CACHE_TS.clear()


_COMMON = dict(on_bye=False, def_rank=20, def_total=32,
               usage_season_avg=None, injury_status="",
               implied_total=None, opp_implied_total=None,
               bust_rate=None, weather_kind=None, position="RB",
               oline_index=None, expected_team_plays=None,
               league_average_plays=None, role_confidence=None,
               low_total_team=False)


def _raw_score():
    from utils.start_sit_score import compute_start_score
    val, _, _ = compute_start_score(
        12.9, recent_ppg=4.3, season_ppg=4.9, last4_ppg=6.5,
        usage_delta=2.0, snap_trend=0.05, played_games=5, **_COMMON)
    return val


def _adjusted_score():
    from utils.start_sit_score import compute_start_score
    capped = cap_projection(12.9, 4.2)
    (proj, recent, season, usage, trend) = lead_adjusted_score_inputs(
        capped, 4.3, 4.9, 2.0, 0.05,
        season_ppg_lead=4.9, recent_ppg_lead=4.3,
        usage_delta_lead=0.5, snap_trend_lead=0.0,
        lead_pid="1", lead_status="Questionable")
    last4 = lead_adjusted_last4_ppg(
        6.5, 4.3, "1", lead_status="Questionable")
    val, _, _ = compute_start_score(
        proj, recent_ppg=recent, season_ppg=season, last4_ppg=last4,
        usage_delta=usage, snap_trend=trend, played_games=5, **_COMMON)
    return val


def test_pool_and_export_agree_on_the_released_backup(parity_env):
    import app as appmod

    parity_env["bundles"] = _room_bundles()
    export = appmod.build_start_sit_pool_export(2026, 15)
    pool = appmod.start_score_pool_scores(2026, 15, {"rec": 1.0})
    assert pool["kind"] == "score"
    exported = {r["pid"]: r["value"]
                for rows in export.values() for r in rows}
    assert exported["2"] == round(pool["by_pid"]["2"], 2)
    # The agreed value is the REAL scorer's output on the raw
    # inputs -- and it is not the capped + blended value.
    assert exported["2"] == round(_raw_score(), 2)
    assert exported["2"] != round(_adjusted_score(), 2)


def test_pool_and_export_agree_on_the_guarded_backup(parity_env):
    import app as appmod

    parity_env["bundles"] = _room_bundles(lead_proj=17.5)
    export = appmod.build_start_sit_pool_export(2026, 15)
    pool = appmod.start_score_pool_scores(2026, 15, {"rec": 1.0})
    exported = {r["pid"]: r["value"]
                for rows in export.values() for r in rows}
    assert exported["2"] == round(pool["by_pid"]["2"], 2)
    assert exported["2"] == round(_adjusted_score(), 2)
    assert exported["2"] != round(_raw_score(), 2)


# ---------------------------------------------------------------------------
# Autopilot's pool-identical scorer
# ---------------------------------------------------------------------------

def test_autopilot_scorer_agrees_on_release_and_guard():
    from dashboard_services import autopilot_plan as ap
    from utils.start_sit_score import compute_start_score

    def_rank, def_total = ap._def_rank(2026, "RB", "NO")
    common = dict(_COMMON, def_rank=def_rank, def_total=def_total)

    released = ap._player_score("2", _room_bundles(), 2026, None)
    raw, _, _ = compute_start_score(
        12.9, recent_ppg=4.3, season_ppg=4.9, last4_ppg=6.5,
        usage_delta=2.0, snap_trend=0.05, played_games=5, **common)
    assert released["score"] == pytest.approx(raw)

    guarded = ap._player_score(
        "2", _room_bundles(lead_proj=17.5), 2026, None)
    capped = cap_projection(12.9, 4.2)
    (proj, recent, season, usage, trend) = lead_adjusted_score_inputs(
        capped, 4.3, 4.9, 2.0, 0.05,
        season_ppg_lead=4.9, recent_ppg_lead=4.3,
        usage_delta_lead=0.5, snap_trend_lead=0.0,
        lead_pid="1", lead_status="Questionable")
    last4 = lead_adjusted_last4_ppg(
        6.5, 4.3, "1", lead_status="Questionable")
    adj, _, _ = compute_start_score(
        proj, recent_ppg=recent, season_ppg=season, last4_ppg=last4,
        usage_delta=usage, snap_trend=trend, played_games=5, **common)
    assert guarded["score"] == pytest.approx(adj)
    assert guarded["score"] != pytest.approx(raw)
