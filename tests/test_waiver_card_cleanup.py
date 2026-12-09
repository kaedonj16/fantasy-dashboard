"""Best-moves card cleanup pins (2026-12-09).

From Kaedon's phone screenshot: every healthy player wore an amber
"Active" pill (wvInjBadge's fall-through treated Sleeper's healthy
status as a questionable tag), the pill pushed long names onto a
second line, the why-line named the drop twice ("starts over
Terrance Ferguson · drop Terrance Ferguson"), and at phone widths
the badge + proj column squeezed the text into tall narrow strips.
"""
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]


def test_inj_badge_ignores_healthy_statuses():
    page = (ROOT / "dashboard_services" / "pages" / "waivers_page.py"
            ).read_text(encoding="utf-8")
    block = page.split("function wvInjBadge(inj)")[1].split("}}")[0]
    assert "'ACTIVE'" in block and "return ''" in block


def test_why_line_never_names_the_same_player_twice():
    from utils.waivers import suggestion_why
    row = {
        "position": "TE", "outcome": "add_drop", "lineup_gain": 5.2,
        "starter_gap": 5.2,
        "replaces": {"name": "Terrance Ferguson", "player_id": "12487"},
        "drop": {"name": "Terrance Ferguson", "player_id": "12487"},
    }
    why = suggestion_why(row)
    assert why.count("Terrance Ferguson") == 1
    assert "starts over Terrance Ferguson" in why
    # A different drop is still named.
    row2 = dict(row, drop={"name": "Bench Guy", "player_id": "99"})
    why2 = suggestion_why(row2)
    assert "drop Bench Guy" in why2 and "starts over Terrance Ferguson" in why2


# ── Position-filtered views rank by team fit too ──────────────────────────────
# Regression (2026-12-09): the fit sort was gated on "no position
# filter", so the TE view ranked by the generic composite score and
# put Eli Raridon (+5.2, trending) above Chig Okonkwo (+9.2, the best
# fill) — and the page's Top move verdict named Raridon.

_RP2 = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX",
        "BN", "BN", "BN", "BN", "BN", "BN"]
_POS2 = {"qb1": "QB", "rb1": "RB", "rb2": "RB", "rb3": "RB",
         "wr1": "WR", "wr2": "WR", "wr3": "WR", "te1": "TE",
         "tefill": "TE", "tehype": "TE", "rbup": "RB"}
_VAL2 = {"qb1": 2400, "rb1": 4000, "rb2": 2600, "rb3": 800,
         "wr1": 4200, "wr2": 3400, "wr3": 2600, "te1": 2400,
         "tefill": 300, "tehype": 4000, "rbup": 4500}
_PROJ2 = {"qb1": 19.5, "rb1": 15.0, "rb2": 12.0, "rb3": 6.0,
          "wr1": 15.0, "wr2": 13.0, "wr3": 11.0, "te1": 0.0,
          "tefill": 9.5, "tehype": 7.0, "rbup": 24.0}
_ROSTER2 = ["qb1", "rb1", "rb2", "rb3", "wr1", "wr2", "wr3", "te1"]


def _te_view_client(monkeypatch):
    from flask import Flask
    import routes.waiver_bp as waiver

    ctx = {
        "current_week": 15, "current_season": 2026,
        "league": {"type": 2, "settings": {"type": 2, "waiver_type": 0}},
        "settings": {"type": 2, "waiver_type": 0},
        "scoring_settings": {}, "raw_scoring_settings": {"rec": 0.5},
        "rosters": [
            {"roster_id": 1, "players": list(_ROSTER2),
             "reserve": [], "taxi": []},
            {"roster_id": 2, "players": ["o1"], "reserve": [], "taxi": []},
        ],
        "users": [],
        "players_index": {
            **{p: {"name": p.title(), "pos": _POS2[p], "team": "BUF"}
               for p in _POS2},
            "o1": {"name": "o1", "pos": "RB", "team": "GB"},
        },
        "roster_positions": list(_RP2),
    }
    rows = [{"id": p, "name": p.title(), "position": _POS2[p], "team": "BUF",
             "value": _VAL2[p], "sf_value": _VAL2[p], "age": 25,
             "pos_rank_label": ""} for p in _POS2]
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
        for p in _POS2})
    monkeypatch.setattr(waiver, "_sleeper_trending_adds", lambda limit=50: [])
    monkeypatch.setattr("utils.utils.load_week_projection",
                        lambda season, week: {})
    monkeypatch.setattr("utils.utils.load_week_schedule",
                        lambda season, week: [{"away": "BUF", "home": "GB"}])
    monkeypatch.setattr("utils.utils.load_usage_table", lambda *a, **k: [
        {"player_id": p, "ppr_ppg": _PROJ2[p]} for p in _PROJ2])
    waiver._WAIVER_CANDIDATES_CACHE.clear()
    return app.test_client()


def test_te_position_view_orders_by_lineup_gain(monkeypatch):
    client = _te_view_client(monkeypatch)
    resp = client.get("/api/waiver-candidates?platform=sleeper&league_id=L1"
                      "&season=2026&rid=1&horizon=this_week&position=TE")
    assert resp.status_code == 200
    data = resp.get_json()
    ids = [r["player_id"] for r in data["candidates"]]
    # tefill projects more (+9.5 into an empty TE slot) on a fraction
    # of tehype's value; the generic score prefers tehype, the team's
    # Best moves must not.
    assert ids.index("tefill") < ids.index("tehype")


def test_hole_fill_outranks_bigger_upgrade_elsewhere(monkeypatch):
    # With no startable TE, the top suggestion is the TE fill even when
    # an upgrade at another position is worth more points (2026-12-09).
    client = _te_view_client(monkeypatch)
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


def test_phone_cleanup_block_present():
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".wv-cx-main > .wv-cx-chip" in css
    block = css.split("Phone cleanup for the shared compact rows")[1]
    block = block.split("@media (max-width: 640px)")[1].split("}")[0:6]
    joined = "}".join(block)
    assert ".wv-cx-row" in joined and "12px" in joined
    assert ".wv-cx-badge" in joined
