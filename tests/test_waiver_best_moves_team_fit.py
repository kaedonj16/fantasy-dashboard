"""Best-moves team-fit regression (2026-12-08).

Kaedon: the waiver "Best moves for your team" list makes no sense — he
rosters 3 QBs and QBs still top the list, and he has no TE for the week
yet gets no TE suggestions.

Root causes pinned here:

* the Waivers page API ranked by the generic pickup score and truncated
  to a global top 30 BEFORE any team-fit evaluation, so a TE who fills
  an actual hole (low cross-position score: TE projections are ~10 ppg
  where QBs are ~20+) was crowded out of the shown list entirely;
* the covered-QB downgrade to ``hold`` existed, but the hold row kept
  its top-of-list position, and the page rendered an unknown outcome
  with an ADD badge;
* the shared selector sorted adds by generic score, never by the
  lineup gain it had already computed, and its ``limit`` cut had no
  reservation for a candidate filling an attested starter hole;
* skill-position pills only filtered the already-truncated list
  client-side, so the TE view could be empty while TE free agents
  existed (only K/DEF refetched server-side).
"""
import pytest

from utils.waivers import rank_team_waiver_suggestions

RP = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX",
      "BN", "BN", "BN", "BN", "BN", "BN"]
POS = {"will": "QB", "nix": "QB", "purdy": "QB",
       "rb1": "RB", "rb2": "RB", "rb3": "RB", "rb4": "RB", "rb5": "RB",
       "wr1": "WR", "wr2": "WR", "wr3": "WR", "wr4": "WR", "wr5": "WR",
       "te1": "TE",
       "mayf": "QB", "tefa": "TE"}
NAMES = {"will": "Caleb Williams", "nix": "Bo Nix", "purdy": "Brock Purdy",
         "mayf": "Baker Mayfield", "tefa": "Wire Tight End",
         "te1": "Hurt Tight End"}
TEAMS = {"will": "CHI", "nix": "DEN", "purdy": "SF", "mayf": "TB",
         "tefa": "BUF", "te1": "MIA"}
VAL = {"will": 2400, "nix": 2100, "purdy": 1500,
       "rb1": 4000, "rb2": 2600, "rb3": 1500, "rb4": 800, "rb5": 300,
       "wr1": 4200, "wr2": 3400, "wr3": 2600, "wr4": 1400, "wr5": 700,
       "te1": 2400, "mayf": 2600, "tefa": 900}
PROJ = {"will": 19.5, "nix": 18.0, "purdy": 16.5,
        "rb1": 15.0, "rb2": 12.0, "rb3": 9.0, "rb4": 6.0, "rb5": 3.0,
        "wr1": 15.0, "wr2": 13.0, "wr3": 11.0, "wr4": 8.0, "wr5": 5.0,
        "te1": 0.0, "mayf": 21.5, "tefa": 9.5}
ROSTER = ["will", "nix", "purdy", "rb1", "rb2", "rb3", "rb4", "rb5",
          "wr1", "wr2", "wr3", "wr4", "wr5", "te1"]
# 32 high-scoring RB/WR fillers: on the old global-score top-30 cut they
# fill the whole shown list and the TE never reaches team-fit evaluation.
FILLERS = [f"f{i:02d}" for i in range(32)]
for _f in FILLERS:
    POS[_f] = "RB" if int(_f[1:]) % 2 == 0 else "WR"
    NAMES[_f] = f"Filler {_f}"
    TEAMS[_f] = "BUF" if int(_f[1:]) % 2 == 0 else "GB"
    VAL[_f] = 2000
    PROJ[_f] = 14.0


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
            {"roster_id": 1, "players": list(ROSTER), "reserve": [], "taxi": []},
            {"roster_id": 2, "players": ["o1", "o2", "o3"],
             "reserve": [], "taxi": []},
        ],
        "users": [],
        "players_index": {
            **{p: {"name": NAMES.get(p, p), "pos": POS[p],
                    "team": TEAMS.get(p, "BUF")} for p in POS},
            **{p: {"name": p, "pos": "RB", "team": "GB"}
               for p in ("o1", "o2", "o3")},
        },
        "roster_positions": list(RP),
    }
    rows = [{"id": p, "name": NAMES.get(p, p), "position": POS[p],
             "team": TEAMS.get(p, "BUF"), "value": VAL[p], "sf_value": VAL[p],
             "age": 25, "pos_rank_label": ""}
            for p in POS]
    app = Flask(__name__)
    app.register_blueprint(waiver.waiver_bp)
    monkeypatch.setattr(waiver, "get_nfl_state",
                        lambda: {"season": 2026, "week": 15,
                                 "season_type": "reg"})
    monkeypatch.setattr(waiver, "get_league_ctx_from_cache", lambda *a: ctx)
    monkeypatch.setattr(waiver, "get_model_value_table_cached",
                        lambda *a, **k: rows)
    monkeypatch.setattr(waiver, "get_players_global", lambda *a, **k: {
        p: {"injury_status": "Out" if p == "te1" else "",
            "team": TEAMS.get(p, "BUF")} for p in POS})
    monkeypatch.setattr(waiver, "_sleeper_trending_adds", lambda limit=50: [])
    monkeypatch.setattr("utils.utils.load_week_projection",
                        lambda season, week: {})
    all_teams = ["CHI", "DEN", "SF", "TB", "BUF", "GB"]
    games = [{"away": all_teams[i], "home": all_teams[i + 1]}
             for i in range(0, len(all_teams) - 1, 2)]
    monkeypatch.setattr("utils.utils.load_week_schedule",
                        lambda season, week: games)
    monkeypatch.setattr("utils.utils.load_usage_table", lambda *a, **k: [
        {"player_id": p, "ppr_ppg": PROJ[p]} for p in PROJ])
    waiver._WAIVER_CANDIDATES_CACHE.clear()
    return app.test_client()


def test_best_moves_te_hole_surfaces_and_covered_qb_drops(monkeypatch):
    client = _api_client(monkeypatch)
    resp = client.get("/api/waiver-candidates?platform=sleeper&league_id=L1"
                      "&season=2026&rid=1&horizon=this_week")
    assert resp.status_code == 200
    cands = resp.json["candidates"]
    ids = [c["player_id"] for c in cands]
    by_pid = {c["player_id"]: c for c in cands}

    # The TE who fills the hole is in the list at all (he was crowded
    # out of the global top-30 cut before), as a real move.
    assert "tefa" in by_pid
    tefa = by_pid["tefa"]
    assert tefa["outcome"] in ("add", "add_drop")
    assert tefa["lineup_gain"] >= 5.0
    # The hole is named as such: te1 is Out, so TE is a this-week hole
    # even though a TE body is rostered.
    assert tefa["position_hole"] is True

    # The covered room's QB is NOT a move: with 30+ real moves
    # available he does not take a Best-moves slot at all (he stays
    # browsable through the QB position view, pinned in the next
    # test's sibling fixture); if he does appear, he is a hold ranked
    # behind every real move.
    if "mayf" in by_pid:
        assert by_pid["mayf"]["outcome"] == "hold"
        add_idx = [i for i, c in enumerate(cands)
                   if c["outcome"] in ("add", "add_drop")]
        assert add_idx and ids.index("mayf") > max(add_idx)
    assert ids[0] != "mayf"

    # Real moves are ordered by the gain they actually give this team.
    gains = [c["lineup_gain"] for c in cands
             if c["outcome"] in ("add", "add_drop")]
    assert gains == sorted(gains, reverse=True)


def test_best_moves_position_filter_returns_position_list(monkeypatch):
    client = _api_client(monkeypatch)
    resp = client.get("/api/waiver-candidates?platform=sleeper&league_id=L1"
                      "&season=2026&rid=1&horizon=this_week&position=TE")
    assert resp.status_code == 200
    cands = resp.json["candidates"]
    assert cands and all(c["position"] == "TE" for c in cands)
    assert cands[0]["player_id"] == "tefa"
    # And the covered QB is still browsable in his own position view,
    # as a hold — just never as a Best move.
    resp = client.get("/api/waiver-candidates?platform=sleeper&league_id=L1"
                      "&season=2026&rid=1&horizon=this_week&position=QB")
    assert resp.status_code == 200
    qb = {c["player_id"]: c for c in resp.json["candidates"]}
    assert qb["mayf"]["outcome"] == "hold"
    assert qb["mayf"]["position_hole"] is False


# ---------------------------------------------------------------------------
# Shared selector: gain-first ordering + hole reservation under limit
# ---------------------------------------------------------------------------

_SEL_POS = {"will": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB",
            "rb4": "RB", "wr1": "WR",
            "wr2": "WR", "wr3": "WR", "te1": "TE",
            "big": "RB", "lean": "RB", "tefa2": "TE",
            "rba": "RB", "rbb": "RB", "rbc": "RB"}
_SEL_VAL = {"will": 2400, "rb1": 4000, "rb2": 2600, "rb3": 800,
            "rb4": 300, "wr1": 4200,
            "wr2": 3400, "wr3": 2600, "te1": 2400,
            "big": 4000, "lean": 900, "tefa2": 900,
            "rba": 2000, "rbb": 2100, "rbc": 2200}
_SEL_ROSTER = ["will", "rb1", "rb2", "rb3", "rb4",
               "wr1", "wr2", "wr3", "te1"]
_SEL_PROJ = {"will": 19.5, "rb1": 15.0, "rb2": 12.0, "rb3": 9.0,
             "rb4": 6.0, "wr1": 15.0,
             "wr2": 13.0, "wr3": 11.0, "te1": 10.0}


def _sel(cands, roster_proj=None, **kw):
    base = dict(owned_ids=set(_SEL_ROSTER), roster_pids=list(_SEL_ROSTER),
                roster_positions=list(RP), positions_by_pid=dict(_SEL_POS),
                roster_values_by_pid={p: _SEL_VAL[p] for p in _SEL_ROSTER},
                is_redraft=False, min_value=25.0,
                weekly_maps=[{"pts_map": dict(roster_proj or _SEL_PROJ),
                              "covered": True} for _ in range(4)])
    base.update(kw)
    return rank_team_waiver_suggestions(cands, **base)


def _sel_cand(pid, weekly, value, ros):
    return {"player_id": pid, "name": pid, "position": _SEL_POS[pid],
            "team": "BUF", "value": value, "age": 25, "pos_rank": 20,
            "weekly_pts": list(weekly), "ros_ppg": ros}


def test_selector_adds_order_by_lineup_gain_not_generic_score():
    # "big" has the far higher generic score (value 4000) but gains only
    # ~1.5 pts over the flex; "lean" gains ~9. Team fit ranks lean first.
    out = _sel([_sel_cand("big", [12.5] * 4, 4000, 12.5),
                _sel_cand("lean", [20.0] * 4, 900, 20.0)])
    ids = [r["player_id"] for r in out]
    assert ids.index("lean") < ids.index("big")
    lean = next(r for r in out if r["player_id"] == "lean")
    big = next(r for r in out if r["player_id"] == "big")
    assert lean["lineup_gain"] > big["lineup_gain"]


def test_selector_limit_reserves_hole_position():
    # Three RB adds out-gain and out-score the TE, but TE is an attested
    # starter hole (roster TE projects 4, candidate 6): with limit=3 the
    # hole fill must survive the cut.
    proj = dict(_SEL_PROJ, te1=4.0)
    out = _sel([_sel_cand("rba", [13.5] * 4, 2000, 13.5),
                _sel_cand("rbb", [14.0] * 4, 2100, 14.0),
                _sel_cand("rbc", [14.5] * 4, 2200, 14.5),
                _sel_cand("tefa2", [6.0] * 4, 900, 6.0)],
               roster_proj=proj, starter_gaps={"TE": 1.0}, limit=3)
    ids = {r["player_id"] for r in out}
    assert len(out) == 3
    assert "tefa2" in ids


# ---------------------------------------------------------------------------
# Page rendering: hold is not ADD, skill pills refetch server-side
# ---------------------------------------------------------------------------

def test_page_hold_badge_and_skill_pill_refetch():
    from dashboard_services.pages.waivers_page import build_waivers_body
    html = build_waivers_body("sleeper", 2026, "123", {})
    # A hold outcome renders as HOLD, never through the ADD fallback.
    assert "hold: ['HOLD'" in html
    # Position changes refetch: the server ranks per position, so a TE
    # view is the league's real TE list, not a filter over the top-30.
    setpos = html.split("function wvSetPos")[1].split("}}")[0]
    assert "wvLoadCandidates()" in setpos
    assert "requestedPos !== 'ALL'" in html
