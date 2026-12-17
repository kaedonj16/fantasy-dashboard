"""Focused pins for the Kicker / Defense / Draft Pick modals.

Covers: DEF player-details never exposes an NFL/ESPN logo as a headshot;
the modal renders brTeamBadge for DEF (and as the kicker fallback); the
game-log table emits kicking columns for K and defensive columns + Rank
for DEF; weekly finish ranks include the K (PK) and DEF pools; the NFL
Rankings tab payload + link format; the pick modal renders the ticket
slot + value history and carries no owner/via/became panel and no "WLS"
wording.
"""
import os
import re

import pytest

pytest.importorskip("pandas")
pytest.importorskip("flask")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def _flask_app():
    try:
        from app import app as flask_app
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"app not importable ({type(exc).__name__})")
    flask_app.config.update(TESTING=True)
    return flask_app


# ── Backend: DEF details never hand the modal a logo headshot ───────────────

def test_def_details_headshot_is_not_a_logo(monkeypatch):
    flask_app = _flask_app()
    monkeypatch.setattr("utils.utils.load_relevant_index", lambda: {})
    monkeypatch.setattr("app.load_players_index", lambda: {})
    monkeypatch.setattr("app.load_teams_index", lambda: {"WAS": {"teamId": "32"}})
    monkeypatch.setattr("app.get_model_value_table_cached", lambda: [])
    monkeypatch.setattr("app.get_player_value_history", lambda *a, **k: [])
    monkeypatch.setattr("app._load_usage_rows_cached", lambda season: [])
    monkeypatch.setattr("app._oline_for_player", lambda *a, **k: None)
    monkeypatch.setattr("app.get_players_global", lambda: {})

    with flask_app.test_client() as client:
        resp = client.get("/api/player-details/WSH")
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert data["position"] == "DEF"
    shot = data.get("espnHeadshot") or ""
    assert shot == ""
    assert "espn" not in shot.lower()
    assert "logo" not in shot.lower()


# ── Backend: weekly finish ranks cover the K and DEF pools ──────────────────

def test_weekly_finish_ranks_include_kickers_and_defenses(monkeypatch):
    import app as app_module

    rows = {
        # Kickers are indexed by player id with position PK in the index.
        "1001": {"fgm_0_19": 1, "xpm": 2},   # 3 + 2 = 5 pts
        "1002": {"fgm_0_19": 3, "xpm": 1},   # 9 + 1 = 10 pts
        # Defenses are keyed by team abbreviation, absent from positions.
        "JAX": {"sack": 4},                  # 4 pts
        "KC": {"sack": 1},                   # 1 pt
        # A skill player keeps working alongside.
        "2001": {"rec": 5},                  # 5 pts at rec=1
    }
    monkeypatch.setattr(app_module, "_week_stat_index_rows",
                        lambda season, week: rows)
    monkeypatch.setattr(app_module, "load_teams_index",
                        lambda: {"JAX": {}, "KC": {}})
    app_module._WEEK_FINISH_RANK_CACHE.clear()
    positions = {"1001": "PK", "1002": "PK", "2001": "WR"}
    scoring = {"fgm_0_19": 3, "xpm": 1, "sack": 1, "rec": 1}
    ranks = app_module._weekly_finish_ranks(2026, 3, scoring, positions)
    assert ranks["1002"] == 1
    assert ranks["1001"] == 2
    assert ranks["JAX"] == 1
    assert ranks["KC"] == 2
    assert ranks["2001"] == 1


# ── Backend: NFL Rankings tab payload ───────────────────────────────────────

def test_def_rankings_endpoint(monkeypatch):
    flask_app = _flask_app()
    import app as app_module

    week1 = {
        "JAX": {"pts_allow": 10, "yds_allow": 250, "sack": 3, "int": 1, "fum_rec": 1},
        "KC": {"pts_allow": 24, "yds_allow": 380, "sack": 1, "int": 0, "fum_rec": 0},
        "BUF": {"pts_allow": 17, "yds_allow": 300, "sack": 2, "int": 2, "fum_rec": 0},
    }
    monkeypatch.setattr(app_module, "_week_stat_index_rows",
                        lambda season, week: week1 if week == 1 else {})
    monkeypatch.setattr(app_module, "load_teams_index",
                        lambda: {"JAX": {}, "KC": {}, "BUF": {}})
    monkeypatch.setattr(
        app_module, "_compute_defense_vs_position",
        lambda season: {"teams": {"JAX": {"QB": {"fpts_ppr_pg": 21.5, "rank": 3, "total": 32}}}})
    app_module._DEF_RANKINGS_CACHE.clear()

    with flask_app.test_client() as client:
        resp = client.get("/api/player-def-rankings/JAX?season=2026")
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert data["team"] == "JAX"
    assert data["games"] == 1
    assert data["metrics"]["pts_allow_pg"] == {"value": 10.0, "rank": 1, "teams": 3}
    assert data["metrics"]["yds_allow_pg"]["rank"] == 1
    assert data["metrics"]["sacks"] == {"value": 3.0, "rank": 1, "teams": 3}
    assert data["metrics"]["takeaways"]["value"] == 2.0
    assert data["vs_position"]["QB"]["fpts_ppr_pg"] == 21.5


# ── Backend: pick details payload (values + ladder from the pick table) ────

def test_pick_details_endpoint(monkeypatch):
    flask_app = _flask_app()

    table_1qb = {"2027_1_early": 320.0, "2027_1_mid": 234.9, "2027_1_late": 150.0,
                 "2027_2_mid": 60.0, "2026_1_mid": 200.0}
    table_sf = {"2027_1_early": 350.0, "2027_1_mid": 271.0, "2027_1_late": 165.0,
                "2027_2_mid": 66.0, "2026_1_mid": 220.0}
    monkeypatch.setattr(
        "dashboard_services.picks.load_pick_value_table",
        lambda teams=10, is_sf=False: table_sf if is_sf else table_1qb)

    with flask_app.test_client() as client:
        resp = client.get("/api/pick-details/2027_1_mid")
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert data["name"] == "2027 1st (Mid)"
    assert data["value"] == 234.9
    assert data["sf_value"] == 271.0
    ladder_ids = [r["id"] for r in data["ladder"]]
    assert ladder_ids == ["2027_1_early", "2027_1_mid", "2027_1_late"]
    current = [r for r in data["ladder"] if r["is_current"]]
    assert len(current) == 1 and current[0]["id"] == "2027_1_mid"
    assert isinstance(data["trades"], list)


# ── Frontend pins: player_modal.js ──────────────────────────────────────────

def test_modal_defense_badge_and_kicker_fallback():
    src = _read("static/player_modal.js")
    assert "pm-def-badge" in src
    assert "window.brTeamBadge" in src
    # DEF always takes the badge branch; kickers only when no headshot.
    assert "_isDefId || (_isKickId && !data.espnHeadshot)" in src


def test_modal_kick_and_defense_columns():
    src = _read("static/player_modal.js")
    assert "label: 'Kicking'" in src
    assert "label: 'Defense'" in src
    for col in ("'FGM'", "'FGA'", "'0-19'", "'20-29'", "'30-39'", "'40-49'", "'50+'",
                "'XPM'", "'XPA'", "'Long'"):
        assert col in src, col
    for col in ("'PA'", "'Sack'", "'INT'", "'FR'", "'TD'", "'Sfty'"):
        assert col in src, col
    # Rank rides the shared Fantasy group (server-tagged g.rank).
    assert "_C('rank', 'Rank', (g) => _num(g.rank)" in src
    # Real Sleeper keys only: 50+ makes come from fgm_50p, never summed with
    # its own components.
    assert "s.fgm_50p" in src


def test_modal_kd_tab_gating_and_nfl_rankings_tab():
    src = _read("static/player_modal.js")
    assert "_isKd" in src
    assert "nflrankings" in src
    assert "/api/player-def-rankings/" in src
    # The tab ends with the site-style link to the NFL Teams page.
    assert '"/nfl-teams?team=" + encodeURIComponent(team)' in src or '"/nfl-teams?team=\' + encodeURIComponent(team)' in src
    assert "'&season=' + encodeURIComponent(season)" in src
    assert "Open ' + team + ' on NFL Team Rankings" in src


def test_pick_modal_ticket_history_and_forbidden_panels():
    src = _read("static/player_modal.js")
    start = src.index("// ── Draft Pick Modal")
    end = src.index("window.openPickModal = openPickModal;")
    block = src[start:end]
    # Ticket slot, no background/border treatment (CSS pins below).
    assert "pm-pick-ticket" in block
    assert "fa-solid fa-ticket" in block
    # Real value-history endpoint + range pills + ladder + trades.
    assert "/api/player-value-history/" in block
    assert "/api/pick-details/" in block
    for lbl in ("'7D'", "'30D'", "'90D'", "'All'"):
        assert lbl in block, lbl
    assert "Pick Class" in block
    assert "Recent Trades" in block
    # A pick is a class asset: no owner/via/became panel, no WLS wording.
    assert not re.search(r"\bowner\b", block, re.I)
    assert not re.search(r"\bbecame\b", block, re.I)
    assert not re.search(r"\bvia\b", block, re.I)
    assert "WLS" not in block


def test_pick_entry_points_wired():
    rankings = _read("static/rankings.js")
    assert "window.openPickModal" in rankings
    app_js = _read("static/app.js")
    assert "window.openPickModal" in app_js


def test_pick_and_badge_css():
    css = _read("static/dashboard.css")
    assert ".pm-pick-ticket" in css
    ticket = css[css.index(".pm-pick-ticket {"):css.index(".pm-pick-ticket-icon")]
    assert "background: none" in ticket
    assert "border: none" in ticket
    assert ".pm-def-badge" in css
    assert ".nt-erow" in css and ".nt-def4" in css and ".nt-rbadge" in css
    # Standing ban: no 999px pill radius anywhere in the stylesheet.
    assert "border-radius: 999px" not in css
    assert "border-radius:999px" not in css
