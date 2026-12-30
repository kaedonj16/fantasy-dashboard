"""Alignment sweep acceptance tests (2026-12-18 audit, "fix it all").

One test per audit item where a unit/page fixture can pin it: every
start/sit-flavored surface must decide on the blended start score, not
raw projection, and must never claim "optimal" on partial math.
"""

import json
import shutil
import subprocess

import pytest

pytest.importorskip("flask")


# ── Item 4: digest swap note follows the score path ──────────────────────

def _digest_note(score_map=None):
    from utils import digest as dg

    players = {
        "a": {"full_name": "Alpha Back", "position": "RB", "team": "KC"},
        "b": {"full_name": "Beta Back", "position": "RB", "team": "BUF"},
    }
    return dg.start_sit_swap_note(
        starters=["a"], roster={"players": ["a", "b"]}, pidx={},
        nfl_players=players, proj_map={"a": 10.0, "b": 12.0},
        roster_positions=["RB", "BN"], score_map=score_map)


def test_digest_note_proj_path_unchanged_without_scores():
    note = _digest_note()
    assert note is not None
    assert note["in_id"] == "b"
    assert note["gain_unit"] == "projected"
    assert "(+2.0 projected)" in note["body"]


def test_digest_note_score_path_vetoes_proj_only_swap():
    # Beta out-projects Alpha by 2.0 but scores LOWER: the email must
    # not recommend the swap on projection alone.
    assert _digest_note(score_map={"a": 11.0, "b": 9.0}) is None


def test_digest_note_score_path_quotes_start_score():
    note = _digest_note(score_map={"a": 10.0, "b": 12.5})
    assert note is not None
    assert note["gain_unit"] == "start score"
    assert "(+2.5 start score)" in note["body"]


# ── Item 5: evaluate_pickup current week on start score ─────────────────

def _pickup_eval(score_map=None):
    from utils.waivers import evaluate_pickup

    weekly = [{"pts_map": {"s1": 10.0, "b1": 8.0, "c1": 12.0},
               "covered": True}]
    return evaluate_pickup(
        "c1", "RB", ["s1", "b1"], weekly,
        {"s1": "RB", "b1": "RB", "c1": "RB"}, ["RB", "BN"],
        week0_score_map=score_map)


def test_evaluate_pickup_proj_baseline_starts_now():
    res = _pickup_eval()
    assert res.starts_now is True
    assert res.outcome in ("add_drop", "add")


def test_evaluate_pickup_score_path_blocks_proj_only_start():
    # Candidate out-projects the starter (12 vs 10) but scores lower
    # (9 vs 11): the current-week verdict must not start him.
    res = _pickup_eval(score_map={"s1": 11.0, "b1": 8.0, "c1": 9.0})
    assert res.starts_now is False
    assert res.outcome == "hold"
    assert res.detail["week0_basis"] == "start_score"


def test_evaluate_pickup_locked_starter_never_displaced():
    from utils.waivers import evaluate_pickup

    weekly = [{"pts_map": {"s1": 10.0, "b1": 8.0, "c1": 12.0},
               "covered": True}]
    res = evaluate_pickup(
        "c1", "RB", ["s1", "b1"], weekly,
        {"s1": "RB", "b1": "RB", "c1": "RB"}, ["RB", "BN"],
        locked_starter_pids={"s1"})
    # The only starter is locked, so the candidate cannot start now.
    assert res.starts_now is False


# ── Item 6: streaming ranks by the trimmed start score ──────────────────

def _streaming_fixture(monkeypatch, *, k_weather, defs):
    import utils.data_cache as dc
    import utils.projections as proj_mod
    import utils.start_sit as ss_mod
    from utils import waivers as wv

    sched = [{"home": "KC", "away": "BUF"}, {"home": "MIA", "away": "NYJ"}]
    monkeypatch.setattr(dc, "load_week_sched", lambda s, w: list(sched))
    monkeypatch.setattr(
        ss_mod, "build_week_conditions",
        lambda season, week, games=None: {
            "KC": {"implied_total": 30.0, "weather": k_weather},
            "BUF": {"implied_total": 17.0, "weather": None},
            "MIA": {"implied_total": 20.0, "weather": None},
            "NYJ": {"implied_total": 10.0, "weather": None},
        })
    players = {
        "kKC": {"pos": "K", "team": "KC", "name": "Windy Kick"},
        "kMIA": {"pos": "K", "team": "MIA", "name": "Calm Kick"},
    }
    proj = {"kKC": 10.0, "kMIA": 10.0, "BUF": 8.0, "NYJ": 8.0}
    proj.update(defs)
    monkeypatch.setattr(
        dc, "load_week_projection",
        lambda season, week: {pid: {} for pid in proj})
    monkeypatch.setattr(
        proj_mod, "weekly_projection_points",
        lambda meta, pid, settings, pos=None: proj.get(str(pid)))
    ctx = {"current_week": 6, "rosters": [], "players_index": players,
           "roster_positions": ["K", "DEF"], "raw_scoring_settings": {}}
    return wv.streaming_targets(ctx, 2026)


def test_streaming_kicker_weather_trumps_implied_total(monkeypatch):
    out = _streaming_fixture(
        monkeypatch, k_weather={"kind": "wind"}, defs={"KC": 12.0, "MIA": 8.0})
    kickers = out["kicker"]
    # Equal projections: the windy kicker (implied 30) drops below the
    # calm kicker (implied 20) once the weather-trimmed score ranks.
    assert [r["team"] for r in kickers] == ["MIA", "KC"]
    assert kickers[0]["start_score"] == pytest.approx(10.0)
    assert kickers[1]["start_score"] == pytest.approx(9.0)


def test_streaming_defense_trimmed_score_trumps_implied(monkeypatch):
    out = _streaming_fixture(
        monkeypatch, k_weather=None, defs={"KC": 12.0, "MIA": 8.0})
    defenses = out["defense"]
    # Old order (opponent implied ascending) put MIA (opp 10) first;
    # the trimmed score (proj x inverted-total leg) puts KC first.
    assert [r["team"] for r in defenses[:2]] == ["KC", "MIA"]
    assert defenses[0]["start_score"] > defenses[1]["start_score"]


# ── Item 7: Front Office fill-in picks the score leader ─────────────────

def test_fo_fill_pick_prefers_start_score_over_value(monkeypatch):
    from dashboard_services.ai import front_office_report as fo

    fills = [{"id": "rich", "value": 9000}, {"id": "hot", "value": 100}]
    monkeypatch.setattr(fo, "_fo_score_map",
                        lambda *a, **k: {"rich": 5.0, "hot": 15.0})
    pick = fo._fill_pick(fills, ctx={}, season=2026, week=6)
    assert pick["id"] == "hot"
    # No score pool: value remains the last-resort order.
    pick = fo._fill_pick(fills, ctx=None)
    assert pick["id"] == "rich"


# ── Item 12: waiver push gate on start score ────────────────────────────

def _push_pick(score_by_pid=None):
    from utils.waivers import pick_waiver_push_candidate_for_roster

    pool = [{"player_id": "c1", "name": "Cand", "position": "RB",
             "value": 9000}]
    return pick_waiver_push_candidate_for_roster(
        pool, ["s1", "s2"],
        {"s1": "RB", "s2": "RB", "c1": "RB"},
        roster_positions=["RB", "RB", "BN"],
        roster_values_by_pid={"s1": 5000, "s2": 4000},
        score_by_pid=score_by_pid)


def test_push_gate_value_only_baseline():
    assert _push_pick() is not None


def test_push_gate_score_blocks_value_leader():
    # Candidate clears the value gate easily but scores below the
    # weakest starter: no push.
    assert _push_pick({"s1": 12.0, "s2": 10.0, "c1": 5.0}) is None
    pick = _push_pick({"s1": 12.0, "s2": 10.0, "c1": 11.0})
    assert pick is not None and pick["player_id"] == "c1"


# ── Items 8 + 11: league index unification and pool-kind disclosure ─────

def _pool_stub(monkeypatch, pool):
    import app as appmod

    monkeypatch.setattr(appmod, "start_score_pool_scores",
                        lambda *a, **k: pool)
    return appmod


def test_index_suppressed_on_surface_when_pool_is_projection(monkeypatch):
    appmod = _pool_stub(monkeypatch, {
        "kind": "proj", "by_pos": {"RB": [30.0, 25.0, 20.0]},
        "by_pid": {"rbA": 25.0}})
    assert appmod.start_score_league_index(
        2026, 6, {}, "RB", 25.0, 25.0, player_id="rbA") is None


def test_index_covers_kicker_and_defense_from_trimmed_pool(monkeypatch):
    appmod = _pool_stub(monkeypatch, {
        "kind": "score",
        "by_pos": {"K": [10.0, 9.0, 8.0], "DEF": [9.0, 8.0, 7.0]},
        "by_pid": {"kA": 9.0, "dA": 8.0}})
    k_idx = appmod.start_score_league_index(
        2026, 6, {}, "K", 9.0, 10.0, player_id="kA")
    d_idx = appmod.start_score_league_index(
        2026, 6, {}, "DEF", 8.0, 9.0, player_id="dA")
    assert k_idx is not None and d_idx is not None


# ── Items 2 + 9: the banner never claims optimal on partial math ────────

@pytest.fixture(scope="module")
def waivers_body():
    from dashboard_services.pages.waivers_page import build_waivers_body

    return build_waivers_body("sleeper", 2026, "league", {})


def _advice_render(body, payloads):
    start = body.index("function wvLineupAdvice()")
    end = body.index("Start/Sit tracking", start)
    func = body[start:end]
    func = func[: func.rfind("}") + 1]
    driver = (
        "var wvStartSitData = {};\n" + func
        + "\nfunction run(advice) { wvStartSitData = {lineup_advice: advice};"
          " return wvLineupAdvice(); }\n"
          "const cases = " + json.dumps(payloads) + ";\n"
          "const out = {}; for (const k in cases) out[k] = run(cases[k]);\n"
          "process.stdout.write(JSON.stringify(out));\n"
    )
    res = subprocess.run(["node", "-e", driver], capture_output=True,
                         text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_banner_never_optimal_with_delta_or_uncovered(waivers_body):
    out = _advice_render(waivers_body, {
        # Item 2's residue state: delta > 0 but no surviving swaps.
        "delta_only": {"has_current": True, "swaps": [], "delta": 2.8,
                       "optimal_pts": 159.5, "current_pts": 156.7,
                       "evaluated": True, "uncovered_starters": []},
        # Item 9: a starter the engine could not score.
        "uncovered": {"has_current": True, "swaps": [], "delta": 0,
                      "optimal_pts": 100.0, "current_pts": 100.0,
                      "evaluated": True,
                      "uncovered_starters": ["Ghost Runner"]},
        "clean": {"has_current": True, "swaps": [], "delta": 0,
                  "optimal_pts": 100.0, "current_pts": 100.0,
                  "evaluated": True, "uncovered_starters": []},
    })
    assert "Your lineup is optimal" not in out["delta_only"]
    assert "Nearly optimal" in out["delta_only"]
    assert "Your lineup is optimal" not in out["uncovered"]
    assert "Ghost Runner" in out["uncovered"]
    assert "Your lineup is optimal" in out["clean"]


# ── Items 3 + 9 + 11: Start/Sit page end to end ─────────────────────────

from test_start_sit_league_index import league_client, _ctx  # noqa: E402, F811


def _get_options(client):
    res = client.get("/api/start-sit-options?platform=sleeper"
                     "&league_id=L1&season=2026")
    assert res.status_code == 200, res.get_data(as_text=True)[:300]
    return res.get_json()


def test_page_pool_kind_disclosed_and_index_suppressed(league_client):  # noqa: F811
    payload = _get_options(league_client)
    # The league fixture's pool is the projection fallback.
    assert payload["pool_kind"] == "proj"
    assert payload["index_basis"] is None
    for rows in payload["positions"].values():
        for row in rows:
            assert row["start_score_pct"] is None


def test_page_close_call_outscore_favors_the_starter(league_client):  # noqa: F811
    payload = _get_options(league_client)
    closes = [row["close_call"] for rows in payload["positions"].values()
              for row in rows if row.get("close_call")]
    assert closes, "expected a close call on the marginal RB row"
    # The seated starter out-scores the best bench option, so his
    # chance to outscore must be at least a coin flip.
    assert all(c["win_prob"] >= 0.5 for c in closes)


def test_page_uncovered_starter_is_reported(league_client, monkeypatch):  # noqa: F811
    import app as appmod

    ctx = _ctx()
    ctx["rosters"][0]["starters"] = ["rb1", "rb2", "qb1", "ghost9"]
    monkeypatch.setattr(appmod, "get_league_ctx_from_cache",
                        lambda *a, **k: ctx)
    appmod._SS_OPTIONS_CACHE.clear()
    payload = _get_options(league_client)
    advice = payload["lineup_advice"]
    assert advice["uncovered_starters"] == ["ghost9"]
    assert advice["evaluated"] is True


# ── Item 13: Weekly Hub scorers pre-kickoff order ───────────────────────

def test_scorers_prekickoff_follow_pool_scores(monkeypatch):
    pytest.importorskip("pandas")
    import pandas as pd

    import app as appmod

    players = {
        "rbA": {"position": "RB", "name": "Proj Leader",
                "full_name": "Proj Leader", "team": "KC"},
        "rbB": {"position": "RB", "name": "Score Leader",
                "full_name": "Score Leader", "team": "BUF"},
    }
    monkeypatch.setattr(appmod, "start_score_pool_scores",
                        lambda *a, **k: {
                            "kind": "score",
                            "by_pid": {"rbA": 9.0, "rbB": 15.0},
                            "by_pos": {"RB": [15.0, 9.0]}})
    projections = {5: {"sleeper": {"rbA": 20.0, "rbB": 12.0}}}
    html = appmod.render_weekly_top_scorers_for_week(
        "L1", pd.DataFrame(), {}, players, projections, {}, 5, [],
        "sleeper", "2026", roster_positions=["RB"], top_n=5,
        scoring_settings={})
    assert html.index("Score Leader") < html.index("Proj Leader")
    assert "Ranked by projection" not in html

    html_proj = appmod.render_weekly_top_scorers_for_week(
        "L1", pd.DataFrame(), {}, players, projections, {}, 5, [],
        "sleeper", "2026", roster_positions=["RB"], top_n=5)
    assert html_proj.index("Proj Leader") < html_proj.index("Score Leader")
    # No sort label in either pool (Kaedon, 2026-12-30: "Remove the
    # label, keep start-score order"); the sort itself is unchanged.
    assert "Ranked by projection" not in html_proj
    assert "Ranked by start score" not in html_proj


# ── Item 1: BR Assistant follows its own candidate ranking ──────────────

@pytest.fixture
def assistant_env(monkeypatch):
    """The base fixture from test_assistant_roster_start_sit, rebuilt
    here so the per-player metrics can vary."""
    from test_assistant_roster_start_sit import INDEX, PROJ

    import dashboard_services.assistant.evidence as ev

    monkeypatch.setattr(ev, "get_players_index_global",
                        lambda *a, **k: dict(INDEX))
    monkeypatch.setattr(ev, "get_model_value_table_cached",
                        lambda *a, **k: [{"id": pid, "value": 3000}
                                         for pid in INDEX])
    monkeypatch.setattr(ev, "_metrics_for",
                        lambda pid, season=None: ({"ppg": 10.0}, []))
    monkeypatch.setattr(ev, "load_week_projection",
                        lambda season, week: {"map": 1})
    monkeypatch.setattr("utils.fantasy_scoring.weekly_projection_points",
                        lambda week_map, pid, scoring, pos:
                        PROJ.get(str(pid)))
    monkeypatch.setattr(ev, "load_week_sched", lambda season, week: [])
    monkeypatch.setattr(ev, "load_sleeper_week_stats",
                        lambda season, week: {})
    return ev


def test_assistant_no_swap_when_score_flips_projection(
        assistant_env, monkeypatch):
    from test_assistant_roster_start_sit import _bundle

    ev = assistant_env
    # The bench RB out-projects the marginal RB starter 12.6 to 12.3,
    # but his recent form is ice cold (2.0 PPG over his last four) while
    # the starter is running at his projection: the blended start
    # score flips the order, so the assistant must not recommend the
    # swap. The challenger plays RB here: the form blend is an RB/QB
    # stack leg since the 2026-12-28 per-position stacks -- at WR the
    # stacks removed it, so a cold last four no longer flips a WR
    # projection order (the original WR version of this scenario).
    from test_assistant_roster_start_sit import INDEX
    rb_index = {pid: dict(meta) for pid, meta in INDEX.items()}
    rb_index["btj"] = {**rb_index["btj"], "position": "RB"}
    monkeypatch.setattr(ev, "get_players_index_global",
                        lambda *a, **k: rb_index)
    monkeypatch.setattr(
        ev, "load_sleeper_week_stats",
        lambda season, week: {"btj": {"pts": 2.0}, "rb2": {"pts": 12.3}})
    monkeypatch.setattr(
        "utils.projections.week_stat_points",
        lambda line, scoring, pos: float(line.get("pts") or 0.0))
    pack, _ = ev.build_start_sit(
        _bundle(), {"slot": "RB", "start_mode": "start"}, [])
    assert pack["available"] is True
    assert pack["pick_player_id"] == "rb2"
    assert pack["decisions"] == []


# ── Item 14a: Autopilot has no gain floor ─────────────────────────────
# Updated 2026-12-23: Kaedon removed the minimum-gain guardrail, so
# the 0.5 coin-flip floor this item originally added is gone. A small
# positive preference gain now plans, and an empty slot still fills.

def test_autopilot_no_floor_small_gain_plans_and_fills_empty_slot():
    pytest.importorskip("pandas")
    from test_autopilot_plan import (SWID, FakeTransport, make_bundles,
                                     make_payload)

    from dashboard_services import autopilot_plan as plan_mod
    from dashboard_services import autopilot_store as store

    h = {"settings": dict(store.DEFAULT_SETTINGS, mode="approve"),
         "saved_plans": [], "bundles": make_bundles(), "kill": False}
    import dashboard_services.accounts as accounts
    import dashboard_services.providers.espn_api as espn_api
    import data_building.start_score_bundle as bundle_mod
    from test_autopilot_plan import CANON

    mp = pytest.MonkeyPatch.context()
    with mp as m:
        m.setattr(accounts, "get_espn_league_credentials",
                  lambda *a: {"espn_s2": "s2", "swid": SWID})
        m.setattr(accounts, "get_any_espn_account_credentials",
                  lambda *a: {"espn_s2": "s2", "swid": SWID})
        m.setattr(espn_api, "_espn_to_canon_cached", lambda: {})
        m.setattr(espn_api, "resolve_espn_player_id",
                  lambda pid, mm, player=None: CANON.get(str(pid)))
        m.setattr(bundle_mod,
                  "load_start_score_bundles_for_scoring",
                  lambda season, week, scoring, pids: {
                      p: h["bundles"][p] for p in pids
                      if p in h["bundles"]})
        m.setattr(plan_mod, "_def_rank", lambda *a: (None, 32))
        m.setattr("dashboard_services.autopilot_schedule.schedule_locked_teams",
                  lambda *a, **k: set())
        m.setattr("dashboard_services.autopilot_schedule.kickoffs_by_team",
                  lambda *a, **k: {})
        m.setattr(store, "get_settings", lambda *a: dict(h["settings"]))
        m.setattr(store, "get_kill_switch", lambda *a: h["kill"])
        m.setattr(store, "save_plan",
                  lambda *a: dict(a[4], id=100, status="open"))
        m.setattr(store, "record_audit", lambda *a, **k: None)

        # rb3 (bench) beats rb1 (starter) by only 0.3 of start score:
        # with no gain floor, that small positive preference swap IS
        # planned now (it executes the optimal lineup to the T).
        scores = dict(h["bundles"])
        flat = {pid: dict(b) for pid, b in scores.items()}
        flat["rb3"] = dict(flat["rb3"], proj_pts=8.3, recent_ppg=8.3,
                           season_ppg=8.3, last4_ppg=8.3)
        h["bundles"] = flat
        out = plan_mod.build_plan(
            42, "espn", "887776065", 2026,
            transport=FakeTransport(make_payload()))
        swaps = (out.get("plan") or {}).get("swaps") or []
        assert any(
            any(e.get("canon_id") == "rb3" for e in s["in"])
            for s in swaps), out

        # Empty RB slot: a low-scoring bench back still fills it (a
        # hard issue, not a preference swap). rb2 is off the roster
        # here, and both bench backs score under the old 0.5 floor.
        flat2 = {pid: dict(b) for pid, b in h["bundles"].items()}
        for pid, pts in (("rb3", 0.3), ("rb4", 0.2)):
            flat2[pid] = dict(flat2[pid], proj_pts=pts, recent_ppg=pts,
                              season_ppg=pts, last4_ppg=pts)
        h["bundles"] = flat2
        slots = {101: 0, 102: 2, 104: 4, 105: 4, 106: 6, 107: 23,
                 108: 17, -16007: 16, 110: 20, 111: 20, 112: 20,
                 113: 20, 114: 20, 115: 20, 116: 21}
        out2 = plan_mod.build_plan(
            42, "espn", "887776065", 2026,
            transport=FakeTransport(make_payload(slots)))
        swaps2 = (out2.get("plan") or {}).get("swaps") or []
        assert any(
            any(e.get("canon_id") == "rb3" for e in s["in"])
            for s in swaps2), out2
