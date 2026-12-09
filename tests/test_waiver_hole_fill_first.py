"""Hole fills outrank bigger upgrades elsewhere (2026-12-09).

Kaedon's question: with no startable TE, why wouldn't the top
suggestion be a TE? The Best moves sort was pure lineup gain within
real moves, so a bigger RB upgrade could top the list while the TE
slot sat empty. A hole fill now forms its own top tier. (This change
was first pushed to PR #3534 minutes after Kaedon merged it, so it
ships as its own PR off the merged main.)
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

_RP = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX",
       "BN", "BN", "BN", "BN", "BN", "BN"]
_POS = {"qb1": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB",
        "wr1": "WR", "wr2": "WR", "wr3": "WR", "te1": "TE",
        "tefill": "TE", "rbup": "RB"}
_VAL = {"qb1": 2400, "rb1": 4000, "rb2": 2600, "rb3": 800,
        "wr1": 4200, "wr2": 3400, "wr3": 2600, "te1": 2400,
        "tefill": 300, "rbup": 4500}
_PROJ = {"qb1": 19.5, "rb1": 15.0, "rb2": 12.0, "rb3": 6.0,
         "wr1": 15.0, "wr2": 13.0, "wr3": 11.0, "te1": 0.0,
         "tefill": 9.5, "rbup": 24.0}
_ROSTER = ["qb1", "rb1", "rb2", "rb3", "wr1", "wr2", "wr3", "te1"]


def _client(monkeypatch):
    from flask import Flask
    import routes.waiver_bp as waiver

    ctx = {
        "current_week": 15, "current_season": 2026,
        "league": {"type": 2, "settings": {"type": 2, "waiver_type": 0}},
        "settings": {"type": 2, "waiver_type": 0},
        "scoring_settings": {}, "raw_scoring_settings": {"rec": 0.5},
        "rosters": [
            {"roster_id": 1, "players": list(_ROSTER),
             "reserve": [], "taxi": []},
            {"roster_id": 2, "players": ["o1"], "reserve": [], "taxi": []},
        ],
        "users": [],
        "players_index": {
            **{p: {"name": p.title(), "pos": _POS[p], "team": "BUF"}
               for p in _POS},
            "o1": {"name": "o1", "pos": "RB", "team": "GB"},
        },
        "roster_positions": list(_RP),
    }
    rows = [{"id": p, "name": p.title(), "position": _POS[p], "team": "BUF",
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
        p: {"injury_status": "Out" if p == "te1" else "", "team": "BUF"}
        for p in _POS})
    monkeypatch.setattr(waiver, "_sleeper_trending_adds", lambda limit=50: [])
    monkeypatch.setattr("utils.utils.load_week_projection",
                        lambda season, week: {})
    monkeypatch.setattr("utils.utils.load_week_schedule",
                        lambda season, week: [{"away": "BUF", "home": "GB"}])
    monkeypatch.setattr("utils.utils.load_usage_table", lambda *a, **k: [
        {"player_id": p, "ppr_ppg": _PROJ[p]} for p in _PROJ])
    waiver._WAIVER_CANDIDATES_CACHE.clear()
    return app.test_client()


def test_hole_fill_outranks_bigger_upgrade_elsewhere(monkeypatch):
    client = _client(monkeypatch)
    resp = client.get("/api/waiver-candidates?platform=sleeper&league_id=L1"
                      "&season=2026&rid=1&horizon=this_week")
    assert resp.status_code == 200
    data = resp.get_json()
    rows = {r["player_id"]: r for r in data["candidates"]}
    # The fixture's RB upgrade really is the bigger points move, so
    # only the hole-first tier can put the TE on top.
    assert (rows["rbup"]["lineup_gain"] or 0) > (rows["tefill"]["lineup_gain"] or 0)
    assert data["candidates"][0]["player_id"] == "tefill"
    assert data["candidates"][0]["position_hole"] is True
