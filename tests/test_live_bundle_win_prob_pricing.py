"""League Scores + card win probs are priced by the live bundle build.

Finding #11 of the Dec 22 slow-surface audit: /api/matchup/league-scores
ran one 2,000-sim win-prob call per matchup on the request thread, per
request. The sim's own 600s line cache absorbed an unchanged slate, but
every score change invalidated the affected games for every viewer's
next poll on every worker, simultaneously.

The fix prices the slate inside _compute_live_matchups (the 30s bundle
build, on the background rebuild thread behind the heavy gate) and
stores the probs in _LIVE_MATCHUP_WIN_PROBS. A per-pair state hash --
built from the sim's own input decomposition -- is checked before the
sim loop, so a rebuild whose score state has not moved runs zero sims.
Both endpoints read the stored prob and only fall back to pricing per
request when the build did not price the pair. The bundle tuple and
both endpoints' payload shapes are unchanged.
"""
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import dashboard_services.api as api_mod
import dashboard_services.matchups as matchups
import routes.user_pages_bp as bp
import utils.utils as utils_mod

ROOT = Path(__file__).resolve().parents[1]
KEY = ("sleeper", "L1", 2026, 4)
CTX = {"roster_map": {}, "players": {}, "players_index": {},
       "teams_index": {}, "raw_scoring_settings": {}}


def _team(rid, pid):
    return {"roster_id": rid, "name": "Team %s" % rid,
            "starters": [{"pid": pid, "pos": "QB", "pts": 0.0,
                          "nfl": "KC"}]}


@pytest.fixture()
def build_env(monkeypatch):
    """Wire _compute_live_matchups to fakes with a counting sim."""
    state = {
        "proj": {"p1": 20.0, "p2": 18.0},
        "sim_calls": 0,
        "analytic_calls": 0,
    }
    matchups_list = [{"left": _team("1", "p1"), "right": _team("2", "p2")}]

    def fake_sim(left, right, status, proj, **kw):
        state["sim_calls"] += 1
        return {"win_prob": 0.63}

    def fake_analytic(left, right, status, proj, **kw):
        state["analytic_calls"] += 1
        return 0.5

    monkeypatch.setattr(matchups, "simulate_matchup_line", fake_sim)
    monkeypatch.setattr(matchups, "compute_win_prob", fake_analytic)
    monkeypatch.setattr(
        matchups, "build_matchup_preview", lambda **k: matchups_list)
    monkeypatch.setattr(
        utils_mod, "build_status_for_week", lambda *a, **k: {})
    monkeypatch.setattr(
        bp, "build_projections_by_week",
        lambda *a, **k: {4: {"projections": dict(state["proj"])}})
    monkeypatch.setattr(
        api_mod, "get_nfl_scores_for_date", lambda *a, **k: None)
    monkeypatch.setattr(
        utils_mod, "load_week_projection", lambda *a, **k: {})
    bp._LIVE_MATCHUP_CACHE.clear()
    bp._LIVE_MATCHUP_WIN_PROBS.clear()
    return state


def _build():
    bp._compute_live_matchups(KEY, "sleeper", "L1", 2026, 4, dict(CTX))


def test_build_prices_slate_once_and_stores_prob(build_env):
    _build()
    assert build_env["sim_calls"] == 1
    assert build_env["analytic_calls"] == 0
    entry = bp._LIVE_MATCHUP_WIN_PROBS[KEY][("1", "2")]
    assert entry[1] == 0.63
    # The bundle itself keeps its historical 3-tuple shape.
    _ts, bundle, _neg = bp._LIVE_MATCHUP_CACHE[KEY]
    assert len(bundle) == 3


def test_unchanged_rebuild_runs_zero_sims(build_env):
    _build()
    _build()
    assert build_env["sim_calls"] == 1, (
        "an unchanged score state must reuse the stored prob via the "
        "state hash, not re-run the sim loop")


def test_changed_state_resims_inside_the_build_only(build_env):
    _build()
    build_env["proj"]["p1"] = 26.0  # a projection move changes the slices
    _build()
    assert build_env["sim_calls"] == 2
    assert bp._LIVE_MATCHUP_WIN_PROBS[KEY][("1", "2")][1] == 0.63


# ── Endpoints read the bundle price; sims stay off the request thread ──

def _mini_client(monkeypatch):
    from flask import Flask

    from routes import push_bp

    monkeypatch.setattr(
        bp, "get_nfl_state",
        lambda *a, **k: {"season_type": "reg", "season": 2026,
                         "week": 4, "leg": 4})
    monkeypatch.setattr(
        bp, "get_league_ctx_from_cache",
        lambda *a, **k: {"viewer": {"viewer_roster_id": "1"},
                         "resolved_league_id": "L1"})
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(push_bp.push_bp)
    app.register_blueprint(bp.user_pages_bp)
    return app.test_client()


def test_league_scores_serves_bundle_price_with_zero_request_sims(
        build_env, monkeypatch):
    _build()
    build_env["sim_calls"] = 0
    client = _mini_client(monkeypatch)
    with client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"
    resp = client.get(
        "/api/matchup/league-scores?platform=sleeper&league_id=L1"
        "&season=2026&week=4")
    assert resp.status_code == 200
    body = resp.get_json()
    assert build_env["sim_calls"] == 0, (
        "a bundle hit must not run any sim on the request thread")
    assert body["matchups"][0]["win_prob"] == 63.0
    # Payload shape is the historical one, top level and per matchup.
    assert set(body) == {"matchups", "week", "count"}
    assert set(body["matchups"][0]) == {
        "left", "right", "win_prob", "status", "is_you",
        "bracket_tag", "is_gotw", "is_div_game"}
    assert set(body["matchups"][0]["left"]) == {
        "name", "avatar", "roster_id", "score", "proj",
        "record", "rank", "seed"}


def test_league_scores_falls_back_when_build_did_not_price(
        build_env, monkeypatch):
    # A bundle served without the pricing pass (e.g. built by an older
    # worker during a deploy) must still price correctly per request.
    def fake_matchups(platform, league_id, season, week, ctx):
        return ([{"left": _team("1", "p1"), "right": _team("2", "p2")}],
                {}, dict(build_env["proj"]))

    monkeypatch.setattr(bp, "_build_live_matchups", fake_matchups)
    client = _mini_client(monkeypatch)
    with client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "u1"
    resp = client.get(
        "/api/matchup/league-scores?platform=sleeper&league_id=L1"
        "&season=2026&week=4")
    assert resp.status_code == 200
    assert resp.get_json()["matchups"][0]["win_prob"] == 63.0
    assert build_env["sim_calls"] == 1


def test_card_endpoint_reads_bundle_price_before_fallback():
    source = (ROOT / "routes" / "user_pages_bp.py").read_text()
    endpoint = source.split("def api_portfolio_matchup")[1].split(
        "\n@user_pages_bp.route")[0]
    assert "_bundle_priced_win_prob" in endpoint
    assert endpoint.index("_bundle_priced_win_prob") < endpoint.index(
        "_site_win_prob_left(")
    # The priced pair is the matchup's original left/right, never you-first.
    assert "_pair_left, _pair_right" in endpoint


def test_priced_prob_lookup_distinguishes_missing_from_none():
    bp._LIVE_MATCHUP_WIN_PROBS.clear()
    left, right = {"roster_id": "1"}, {"roster_id": "2"}
    assert bp._bundle_priced_win_prob(
        "sleeper", "L1", 2026, 4, left, right) is bp._LIVE_PROB_NOT_PRICED
    bp._LIVE_MATCHUP_WIN_PROBS[KEY] = {("1", "2"): ("hash", None)}
    try:
        # A stored None is a real priced result, not a miss.
        assert bp._bundle_priced_win_prob(
            "sleeper", "L1", 2026, 4, left, right) is None
    finally:
        bp._LIVE_MATCHUP_WIN_PROBS.clear()
