"""Portfolio Front Office bench swaps must run on the blended start score.

Regression for the same Week 13 contradiction that moved Next Steps
off raw projections (2026-12-05): the Start/Sit score ranked Ollie
Gordon II over Quinshon Judkins (11.35 vs 10.94), but the portfolio
board's Part C swap scan fed raw projections (11.5 vs 9.7) to the
solver, so it could tell the viewer to start Judkins over Gordon.
Every other advice surface (Start/Sit, Autopilot, Lineup Lab, Next
Steps) uses the blended score; the portfolio board was the last
projection-only one. These tests pin the score path through the real
/api/portfolio-actions scan: projection order never overrides score
order, a genuine score upgrade surfaces with score-quoting copy, a
sub-0.5 score edge is a coin flip, and when the pool cannot score
anyone the legacy projection behaviour remains as the fail-open
fallback (min_gain 2.0, projection copy).
"""
import time

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_LEAGUES = [{"league_id": "L1", "platform": "sleeper", "season": 2026,
             "name": "Alpha"}]

# pid: (name, team) - all RBs, two RB slots, no flex: pure same-position
# pairing, exactly the Gordon/Judkins shape.
PLAYERS = {
    "gordon": ("Ollie Gordon II", "MIA"),
    "judkins": ("Quinshon Judkins", "CLE"),
    "rb_ok": ("Steady Back", "DET"),
    "weak": ("Weak Starter", "NYJ"),
    "riser": ("Rising Back", "BUF"),
    "close": ("Close Back", "TEN"),
}

SCORING = {"rec": 1.0, "pf_test_marker": "start-score"}


def _nfl_players():
    return {
        pid: {"full_name": name, "team": team, "position": "RB",
              "injury_status": ""}
        for pid, (name, team) in PLAYERS.items()
    }


def _ctx(*, proj, starters, players):
    return {
        "rosters": [{
            "roster_id": 1, "owner_id": "owner-1",
            "starters": list(starters), "players": list(players),
            "reserve": [], "taxi": [], "settings": {},
        }],
        "league": {"name": "Alpha", "settings": {}},
        "users": [{"user_id": "owner-1", "display_name": "tester"}],
        "roster_positions": ["RB", "RB", "BN", "BN", "BN"],
        "proj_by_week": {7: {"projections": dict(proj)}},
        "players_index": {
            pid: {"position": "RB", "team": team, "name": name}
            for pid, (name, team) in PLAYERS.items()
        },
        "model_value_table": [],
        "raw_scoring_settings": dict(SCORING),
    }


class _FakeConn:
    """Tolerant fake: no-ops every portfolio_board store query."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def commit(self):
        pass

    def execute(self, sql, params=()):
        return self

    def fetchall(self):
        return []

    def fetchone(self):
        return None


def _client(monkeypatch, *, proj, scores, starters, players):
    from flask import Flask

    import dashboard_services.accounts as accounts
    import dashboard_services.api as ds_api
    import dashboard_services.db as db
    import dashboard_services.subscriptions as subs
    import routes.user_pages_bp as bp_mod
    import utils.utils as uu
    from dashboard_services import portfolio_board as pb

    for cache in (bp_mod._ACTIONS_CACHE, bp_mod._ACTIONS_INFLIGHT,
                  bp_mod._ACTIONS_PENDING, bp_mod._ACTIONS_FRAGMENTS,
                  bp_mod._ACTIONS_LATEST):
        cache.clear()
    monkeypatch.setattr(db, "get_conn", lambda *a, **k: _FakeConn())
    monkeypatch.setattr(pb, "_DONE_TABLE_READY", True)
    monkeypatch.setattr(pb, "_SNAP_TABLE_READY", True)
    monkeypatch.setattr(pb, "odds_for_ctx",
                        lambda *a, **k: {"pct": None, "delta": None})
    monkeypatch.setattr(pb, "playoff_state_for_ctx",
                        lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(
        bp_mod, "get_nfl_state",
        lambda *a, **k: {"season": 2026, "week": 7, "season_type": "reg"})
    the_ctx = _ctx(proj=proj, starters=starters, players=players)
    monkeypatch.setattr(
        bp_mod, "get_league_ctx_from_cache",
        lambda plat, lid, season, allow_build=True: the_ctx)
    monkeypatch.setattr(
        bp_mod, "get_model_value_table_cached", lambda *a, **k: [])
    monkeypatch.setattr(
        accounts, "resolve_my_leagues",
        lambda uid, aid, season: (list(_LEAGUES), 2026))
    monkeypatch.setattr(subs, "has_premium_for_viewer",
                        lambda *a, **k: True)
    monkeypatch.setattr(ds_api, "get_nfl_players",
                        lambda *a, **k: _nfl_players())
    monkeypatch.setattr(uu, "load_week_schedule", lambda season, week: [])

    pool_calls = []
    if scores is None:
        pool = {"kind": None, "by_pos": {}, "by_pid": {}}
    else:
        pool = {"kind": "score", "by_pos": {}, "by_pid": dict(scores)}

    def _fake_pool(season, week, scoring_settings=None):
        pool_calls.append((season, week, scoring_settings))
        return pool

    # raising=False: on the pre-fix code the shim does not exist, and
    # the score tests must fail on behaviour, not on the patch itself
    # (the fallback tests below are the control that passes either way).
    monkeypatch.setattr(bp_mod, "start_score_pool_scores", _fake_pool,
                        raising=False)
    app = Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(bp_mod.user_pages_bp)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["viewer_username"] = "tester"
        sess["viewer_user_id"] = "owner-1"
    return client, pool_calls


def _completed_board(client):
    data = client.get("/api/portfolio-actions").get_json()
    deadline = time.time() + 8.0
    while time.time() < deadline:
        if data and not (data.get("scan") or {}).get("incomplete"):
            return data
        time.sleep(0.1)
        data = client.get("/api/portfolio-actions").get_json()
    return data


def _swaps(data):
    moves = [m for g in (data.get("board") or {}).get("groups") or []
             for m in g.get("moves") or []]
    return [m for m in moves
            if str(m.get("dismiss_key") or "").startswith("swap:")]


GORDON_JUDKINS_PROJ = {"gordon": 9.7, "judkins": 11.5, "rb_ok": 12.0}
GORDON_JUDKINS_SCORE = {"gordon": 11.35, "judkins": 10.94, "rb_ok": 12.5}


def test_score_order_beats_projection_order_no_judkins_swap(monkeypatch):
    # The Week 13 case verbatim: Judkins out-projects Gordon by 1.8 but
    # Gordon's start score is higher. No Judkins-over-Gordon action, and
    # no bench swap at all (the score-optimal lineup is already set).
    client, pool_calls = _client(
        monkeypatch,
        proj=GORDON_JUDKINS_PROJ, scores=GORDON_JUDKINS_SCORE,
        starters=["gordon", "rb_ok"],
        players=["gordon", "rb_ok", "judkins"],
    )
    data = _completed_board(client)
    assert data["scan"]["incomplete"] is False
    assert _swaps(data) == []
    # The pool was consulted for this league, under the league ctx's
    # own scoring settings (lctx raw_scoring_settings).
    assert pool_calls
    assert pool_calls[0][0] == 2026 and pool_calls[0][1] == 7
    assert pool_calls[0][2] == SCORING


def test_genuine_score_upgrade_surfaces_with_score_copy(monkeypatch):
    # Riser projects LESS than Weak (10.0 vs 11.0) but his start score
    # is far higher (13.5 vs 9.0): the swap fires and the copy quotes
    # the scores, not a projected-points gain that does not exist.
    client, _calls = _client(
        monkeypatch,
        proj={"weak": 11.0, "riser": 10.0, "rb_ok": 12.0},
        scores={"weak": 9.0, "riser": 13.5, "rb_ok": 12.5},
        starters=["weak", "rb_ok"],
        players=["weak", "rb_ok", "riser"],
    )
    data = _completed_board(client)
    swaps = _swaps(data)
    assert len(swaps) == 1
    a = swaps[0]
    assert a["title"] == "Start Rising Back over Weak Starter"
    assert a["detail"] == (
        "Rising Back's start score is 13.5 vs Weak Starter's 9.0")
    assert {"k": "Start", "v": "Rising Back · start score 13.5"} in a["evidence"]
    assert {"k": "Bench", "v": "Weak Starter · start score 9.0"} in a["evidence"]
    assert {"k": "Gain", "v": "+4.5 start score"} in a["evidence"]
    assert a["verify"] == {"type": "swap", "in": "riser", "out": "weak"}
    assert a["dismiss_key"] == "swap:weak>riser"


def test_sub_half_point_score_edge_is_a_coin_flip(monkeypatch):
    # Close out-scores Gordon by only 0.25: under the score path's 0.5
    # floor that is not a nudge, so no swap is suggested.
    client, _calls = _client(
        monkeypatch,
        proj={"gordon": 9.7, "close": 10.1, "rb_ok": 12.0},
        scores={"gordon": 11.35, "close": 11.6, "rb_ok": 12.5},
        starters=["gordon", "rb_ok"],
        players=["gordon", "rb_ok", "close"],
    )
    data = _completed_board(client)
    assert _swaps(data) == []


def test_projection_fallback_when_pool_cannot_score(monkeypatch):
    # Fail-open: no pool scores at all, so the legacy projection path
    # stands (min_gain 2.0, projection copy). Riser out-projects Weak
    # by 3.0, so the old call fires unchanged.
    client, _calls = _client(
        monkeypatch,
        proj={"weak": 8.0, "riser": 11.0, "rb_ok": 12.0},
        scores=None,
        starters=["weak", "rb_ok"],
        players=["weak", "rb_ok", "riser"],
    )
    data = _completed_board(client)
    swaps = _swaps(data)
    assert len(swaps) == 1
    a = swaps[0]
    assert a["title"] == "Start Rising Back over Weak Starter"
    assert a["detail"] == "Rising Back projects 11.0 vs Weak Starter's 8.0"
    assert {"k": "Gain", "v": "+3.0 projected pts"} in a["evidence"]


def test_projection_fallback_keeps_two_point_bar(monkeypatch):
    # Fail-open bar: the Gordon/Judkins projection gap is only 1.8,
    # under the legacy 2.0 floor, so the fallback stays silent too
    # (the score path's 0.5 floor must not leak into it).
    client, _calls = _client(
        monkeypatch,
        proj=GORDON_JUDKINS_PROJ, scores=None,
        starters=["gordon", "rb_ok"],
        players=["gordon", "rb_ok", "judkins"],
    )
    data = _completed_board(client)
    assert _swaps(data) == []
