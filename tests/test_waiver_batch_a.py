"""Waiver batch A (2026-12-08): shared why-line, honest no-moves
state, personalized pushes.

Kaedon approved the full follow-up batch after PR #3518: every surface
explains a suggestion in the same words (utils.waivers.suggestion_why),
the Best-moves list admits when no move is worth making instead of
dressing stashes up as recommendations, and the weekly waiver push is
picked per roster instead of broadcast league-wide (a covered QB room
must never be pushed a QB).
"""
import pytest

from utils.waivers import (
    pick_waiver_push_candidate,
    pick_waiver_push_candidate_for_roster,
    rank_team_waiver_suggestions,
    suggestion_why,
    waiver_push_copy,
    waiver_push_pool,
)

RP = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX",
      "BN", "BN", "BN", "BN", "BN", "BN"]


# ── suggestion_why ────────────────────────────────────────────────────────────

def test_why_hole_gain_replaces_drop():
    why = suggestion_why({
        "position": "TE", "outcome": "add_drop", "lineup_gain": 6.24,
        "starter_gap": 1.0,
        "replaces": {"name": "Old Tight End"},
        "drop": {"name": "Bench Back"},
    })
    assert why == ("Fills your TE hole · +6.2 lineup pts this week · "
                   "starts over Old Tight End · drop Bench Back")


def test_why_stash_and_cannot_evaluate():
    assert suggestion_why({"position": "RB", "outcome": "stash"}) == \
        "Stash: no lineup gain yet"
    assert "Not enough projection data" in suggestion_why(
        {"position": "RB", "outcome": "cannot_evaluate"})
    # A bare hold with no facts says nothing rather than inventing a case.
    assert suggestion_why({"position": "QB", "outcome": "hold"}) == ""


def test_why_names_resolved_from_map():
    why = suggestion_why(
        {"position": "WR", "outcome": "add", "lineup_gain": 2.0,
         "replaces_pid": "w9", "drop_pid": "w8"},
        names_by_pid={"w9": "Weak Starter", "w8": "Cut Bait"})
    assert why == "+2.0 lineup pts this week · starts over Weak Starter · drop Cut Bait"


def test_selector_results_carry_why():
    candidates = [{
        "player_id": "tefa", "name": "Wire Tight End", "position": "TE",
        "team": "BUF", "value": 900, "age": 25, "pos_rank": 20,
        "weekly_pts": [9.5, 9.5, 9.5, 9.5], "ros_ppg": 9.5,
    }]
    results = rank_team_waiver_suggestions(
        candidates,
        owned_ids={"q1", "te1"}, roster_pids=["q1", "te1"],
        positions_by_pid={"q1": "QB", "te1": "TE", "tefa": "TE"},
        injured_by_pid={"te1": "Out"},
        roster_positions=RP, is_redraft=True, min_value=25.0,
        roster_values_by_pid={"q1": 2000, "te1": 2400},
        starter_gaps={"TE": 1.0},
        weekly_maps=[{"pts_map": {"q1": 18.0, "te1": 0.0, "tefa": 9.5},
                      "covered": True} for _ in range(4)],
    )
    assert results, "the TE hole fill must survive the selector"
    assert results[0]["why"].startswith("Fills your TE hole")


# ── push pool + per-roster pick ───────────────────────────────────────────────

def _vtbl():
    return [
        {"id": "qb1", "name": "Star QB", "position": "QB", "team": "KC",
         "value": 4000},
        {"id": "te1", "name": "Solid TE", "position": "TE", "team": "BUF",
         "value": 900},
        {"id": "rb1", "name": "Back RB", "position": "RB", "team": "GB",
         "value": 1500},
        {"id": "hurt", "name": "Hurt WR", "position": "WR", "team": "NYJ",
         "value": 5000},
    ]


def test_push_pool_keeps_order_and_screens_injuries():
    pool = waiver_push_pool(
        _vtbl(), set(),
        players={"hurt": {"injury_status": "Out"}})
    assert [c["player_id"] for c in pool] == ["qb1", "rb1", "te1"]
    # The historical single pick is exactly pool[0].
    assert pick_waiver_push_candidate(
        _vtbl(), set(),
        players={"hurt": {"injury_status": "Out"}})["player_id"] == "qb1"


def test_push_pick_covered_qb_room_gets_no_qb():
    pool = waiver_push_pool(_vtbl(), set())
    pick = pick_waiver_push_candidate_for_roster(
        pool, ["a", "b", "c"],
        {"a": "QB", "b": "QB", "c": "QB"},
        roster_positions=RP,
        roster_values_by_pid={"a": 3000, "b": 2800, "c": 2600})
    assert pick is not None
    assert pick["position"] != "QB"


def test_push_pick_hole_beats_value():
    pool = waiver_push_pool(_vtbl(), set())
    pick = pick_waiver_push_candidate_for_roster(
        pool, ["a", "t"],
        {"a": "QB", "t": "TE"},
        injured_by_pid={"t": "Out"},
        roster_positions=RP,
        calendar_need={"TE": {"starter_gap": 1.0}},
        roster_values_by_pid={"a": 3000, "t": 100})
    assert pick["player_id"] == "te1"
    assert pick["fills_hole"] == "TE"
    title, body = waiver_push_copy(pick, hole_position=pick["fills_hole"])
    assert "fills your TE hole" in body


def test_push_pick_no_fit_no_push():
    pool = waiver_push_pool(_vtbl(), set())
    # A complete, strong roster: every room filled, every candidate
    # below the x1.05 weakest-starter bar.
    roster = ["q", "r1", "r2", "w1", "w2", "w3", "t", "f"]
    pos = {"q": "QB", "r1": "RB", "r2": "RB", "w1": "WR", "w2": "WR",
           "w3": "WR", "t": "TE", "f": "RB"}
    vals = {p: 5000 for p in roster}
    pick = pick_waiver_push_candidate_for_roster(
        pool, roster, pos, roster_positions=RP, roster_values_by_pid=vals)
    assert pick is None


# ── Waivers API: has_real_move + why on rows ──────────────────────────────────

_POS = {"will": "QB", "nix": "QB", "purdy": "QB",
        "rb1": "RB", "rb2": "RB", "rb3": "RB",
        "wr1": "WR", "wr2": "WR", "wr3": "WR",
        "te1": "TE", "mayf": "QB", "tefa": "TE"}
_NAMES = {"will": "Caleb Williams", "nix": "Bo Nix", "purdy": "Brock Purdy",
          "rb1": "Back One", "rb2": "Back Two", "rb3": "Back Three",
          "wr1": "Wide One",
          "wr2": "Wide Two", "wr3": "Wide Three", "te1": "Healthy Tight End",
          "mayf": "Baker Mayfield", "tefa": "Wire Tight End"}
_TEAMS = {p: "BUF" for p in _POS}
_VAL = {"will": 2400, "nix": 2100, "purdy": 1500, "rb1": 4000, "rb2": 2600,
        "rb3": 1500,
        "wr1": 4200, "wr2": 3400, "wr3": 2600, "te1": 2400,
        "mayf": 2600, "tefa": 500}
_PROJ = {"will": 19.5, "nix": 18.0, "purdy": 16.5, "rb1": 15.0, "rb2": 12.0,
         "rb3": 9.0,
         "wr1": 15.0, "wr2": 13.0, "wr3": 11.0, "te1": 12.0,
         "mayf": 21.5, "tefa": 6.0}
_ROSTER = ["will", "nix", "purdy", "rb1", "rb2", "rb3",
           "wr1", "wr2", "wr3", "te1"]


def _api_client(monkeypatch):
    pytest.importorskip("flask")
    pytest.importorskip("pandas")
    from flask import Flask
    import routes.waiver_bp as waiver

    ctx = {
        "current_week": 15, "current_season": 2026,
        "league": {"type": 2, "settings": {"type": 2, "waiver_type": 0}},
        "settings": {"type": 2, "waiver_type": 0},
        "scoring_settings": {}, "raw_scoring_settings": {"rec": 0.5},
        "rosters": [
            {"roster_id": 1, "players": list(_ROSTER), "reserve": [], "taxi": []},
            {"roster_id": 2, "players": ["o1"], "reserve": [], "taxi": []},
        ],
        "users": [],
        "players_index": {
            **{p: {"name": _NAMES[p], "pos": _POS[p], "team": "BUF"}
               for p in _POS},
            "o1": {"name": "o1", "pos": "RB", "team": "GB"},
        },
        "roster_positions": list(RP),
    }
    rows = [{"id": p, "name": _NAMES[p], "position": _POS[p], "team": "BUF",
             "value": _VAL[p], "sf_value": _VAL[p], "age": 25,
             "pos_rank_label": ""} for p in _POS]
    app = Flask(__name__)
    app.register_blueprint(waiver.waiver_bp)
    monkeypatch.setattr(waiver, "get_nfl_state",
                        lambda: {"season": 2026, "week": 15,
                                 "season_type": "reg"})
    monkeypatch.setattr(waiver, "get_league_ctx_from_cache", lambda *a: ctx)
    monkeypatch.setattr(waiver, "get_model_value_table_cached",
                        lambda *a, **k: rows)
    monkeypatch.setattr(waiver, "get_players_global", lambda *a, **k: {
        p: {"injury_status": "", "team": "BUF"} for p in _POS})
    monkeypatch.setattr(waiver, "_sleeper_trending_adds", lambda limit=50: [])
    monkeypatch.setattr("utils.utils.load_week_projection",
                        lambda season, week: {})
    monkeypatch.setattr("utils.utils.load_week_schedule",
                        lambda season, week: [{"away": "BUF", "home": "GB"}])
    monkeypatch.setattr("utils.utils.load_usage_table", lambda *a, **k: [
        {"player_id": p, "ppr_ppg": _PROJ[p]} for p in _PROJ])
    waiver._WAIVER_CANDIDATES_CACHE.clear()
    return app.test_client()


def test_api_complete_roster_reports_no_real_move(monkeypatch):
    client = _api_client(monkeypatch)
    resp = client.get("/api/waiver-candidates?platform=sleeper&league_id=L1"
                      "&season=2026&rid=1&horizon=this_week")
    assert resp.status_code == 200
    data = resp.get_json()
    # The roster is complete and strong: the wire QB is a covered-room
    # hold and the wire TE is worse than the rostered starter, so the
    # payload must admit there is no real move instead of implying one.
    assert data["has_real_move"] is False
    for row in data["candidates"]:
        assert "why" in row
    qb = next(r for r in data["candidates"] if r["player_id"] == "mayf")
    assert qb["outcome"] == "hold"
