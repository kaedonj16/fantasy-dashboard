"""Discovery fixes (2026-12-16): the nine surfacing fixes shipped as one PR.

1. Locked Autopilot item in the Weekly nav (desktop + mobile sheet)
   when autopilot_surface_visible() is false; real item only when true.
2. Five new NAV_COMMANDS in the nav search.
3. Trade Hub Market Intel sub-tab is URL-addressable and /trade-intel
   redirects onto it.
4. Next Steps all-set state carries one discovery row (Scout when the
   viewer has a matchup this week, Front Office otherwise).
5. Standings Playoff Path banner renders only inside the path window.
6. Portfolio Rooting Guide row renders open on game day (covered in
   test_portfolio_insights_demoted.py; the non-game-day side is here).
7. Teams page Roster Intel band container + teams.js gating.
8. Draft Recap in every Draft nav surface; Season in Review card
   footer links to League History and Awards.
9. Matchup slide cross-links row (viewer slide only, hub-gated).
"""
import re
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def nav_env(monkeypatch):
    import app

    monkeypatch.setattr(
        app, "get_nfl_state",
        lambda: {"season": "2026", "season_type": "reg", "week": 4},
    )
    monkeypatch.setattr(app, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: True)
    monkeypatch.setattr(app, "_games_live_or_imminent", lambda *a, **k: False)
    monkeypatch.setattr(app, "_breakouts_are_new", lambda: False)
    monkeypatch.setattr(app, "_nav_show_keeper", lambda *a, **k: True)
    monkeypatch.setattr(app, "_nav_is_best_ball", lambda *a, **k: False)
    return app


def _league_nav(app, active="dashboard"):
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        app.session["account_id"] = 42
        return app.build_nav("L", active, "sleeper", 2026)


def _league_sheet(app, active="dashboard"):
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        app.session["account_id"] = 42
        return app._mobile_nav(active, "L", "sleeper", 2026)


# ── 1. Locked Autopilot ──────────────────────────────────────────────

def _ap_state(is_pro, league_ids):
    # Entry-state seam (2026-12-21 league chooser): the nav consults
    # autopilot_entry_state, split by PRO status and usable ESPN
    # league count, instead of the old single surface_visible boolean.
    leagues = [
        {"platform": "espn", "league_id": lid, "season": 2026,
         "name": "ESPN League", "team_name": ""}
        for lid in league_ids
    ]
    return {"signed_in": True, "is_pro": is_pro, "leagues": leagues,
            "count": len(leagues), "current_usable": False}


def test_locked_autopilot_desktop_when_gate_closed(nav_env, monkeypatch):
    # Non-PRO with exactly one usable ESPN league elsewhere: the
    # paywall row, exactly as the old gate-closed case rendered.
    monkeypatch.setattr("dashboard_services.autopilot_preview.autopilot_entry_state",
                        lambda *a, **k: _ap_state(False, ["E1"]))
    html = _league_nav(nav_env)
    menu = re.search(r"id='weeklyNavMenu'.*?</div>", html, re.S).group(0)
    # Locked item: paywall button, never a link to /autopilot.
    assert "showPaywall('autopilot')" in menu
    assert "nav-locked-item" in menu
    assert "/autopilot" not in menu
    # Single line, exactly like its siblings (Kaedon, 2026-12-18): title +
    # PRO badge only, no subtitle stacked in the nav entry, so the row is
    # the same height/size as Lineup Lab / Opponent Scout.
    assert "Autopilot <span class='nav-pro-badge'>PRO</span>" in menu
    assert "Sets your ESPN lineup for you" not in menu
    assert "nav-locked-main" not in menu
    assert "nav-locked-sub" not in menu
    assert "fa-lock" not in menu
    # Position: after Lineup Lab, before Opponent Scout.
    assert menu.index("Lineup Lab") < menu.index("Autopilot") < menu.index("Opponent Scout")


def test_locked_autopilot_row_css_single_line():
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert "border-radius: 999px" not in css
    # No stacked-subline wrappers remain, and the locked row renders muted
    # (Kaedon, 2026-12-17 muted pick, kept 2026-12-18).
    assert ".nav-locked-main" not in css
    assert ".nav-locked-sub" not in css
    assert ".br-sheet-locked-main" not in css
    item_rule = re.search(r"\.nav-locked-item \{([^}]*)\}", css).group(1)
    assert "color: var(--text-muted)" in item_rule
    # The button must match the sibling dropdown items exactly: the old
    # font: inherit shorthand reset it to 16px, making the row taller.
    assert "font-size: 13px" in item_rule
    assert "font-weight: 500" in item_rule
    assert ".nav-locked-icon" not in css
    assert ".nav-locked-note" not in css
    # No muted badge variant (Kaedon, 2026-12-18: the bordered muted-purple
    # chip was ugly, removed). The locked row's PRO badge is the exact same
    # standard badge as every other PRO badge; only the title text is muted.
    assert ".nav-locked-item .nav-pro-badge" not in css
    assert ".br-sheet-locked .br-sheet-pro" not in css
    assert "#ede9fe" not in css
    badge_rule = re.search(r"\.nav-pro-badge \{([^}]*)\}", css).group(1)
    assert "background: var(--pro-gradient)" in badge_rule
    assert "color: #fff" in badge_rule


def test_pro_badges_use_purple_gradient():
    # All PRO badges go purple site-wide (Kaedon, 2026-12-18): the token is
    # the single source, in both sheets that define it.
    for sheet in ("dashboard.css", "landing_lite.css", "seo_lite.css"):
        css = (ROOT / "static" / sheet).read_text(encoding="utf-8")
        assert "--pro-gradient: linear-gradient(135deg, #7c3aed 0%, #8b5cf6 55%, #a855f7 100%)" in css, sheet
        assert "linear-gradient(135deg, #122d4b 0%, #1e3a5f 100%)" not in css, sheet
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    badge_rule = re.search(r"\.nav-pro-badge \{([^}]*)\}", css).group(1)
    assert "background: var(--pro-gradient)" in badge_rule
    paywall = (ROOT / "static" / "paywall.css").read_text(encoding="utf-8")
    assert paywall.count("var(--pro-gradient") >= 2


def test_real_autopilot_only_when_gate_open(nav_env, monkeypatch):
    # PRO with exactly one usable ESPN league: a direct Autopilot item.
    monkeypatch.setattr("dashboard_services.autopilot_preview.autopilot_entry_state",
                        lambda *a, **k: _ap_state(True, ["L"]))
    html = _league_nav(nav_env)
    menu = re.search(r"id='weeklyNavMenu'.*?</div>", html, re.S).group(0)
    assert "/autopilot" in menu
    assert "showPaywall('autopilot')" not in menu
    assert "Sets your ESPN lineup for you" not in menu


def test_locked_autopilot_sheet_when_gate_closed(nav_env, monkeypatch):
    monkeypatch.setattr("dashboard_services.autopilot_preview.autopilot_entry_state",
                        lambda *a, **k: _ap_state(False, ["E1"]))
    html = _league_sheet(nav_env)
    start = html.index("data-br-sheet-panel='weekly'")
    panel = html[start:html.index("</section>", start)]
    assert "showPaywall('autopilot')" in panel
    assert "Sets your ESPN lineup for you" not in panel
    assert "br-sheet-locked" in panel
    assert "/autopilot" not in panel
    assert panel.index("Lineup Lab") < panel.index("Autopilot") < panel.index("Opponent Scout")


def test_real_autopilot_sheet_only_when_gate_open(nav_env, monkeypatch):
    monkeypatch.setattr("dashboard_services.autopilot_preview.autopilot_entry_state",
                        lambda *a, **k: _ap_state(True, ["L"]))
    html = _league_sheet(nav_env)
    start = html.index("data-br-sheet-panel='weekly'")
    panel = html[start:html.index("</section>", start)]
    assert "/autopilot" in panel
    assert "showPaywall('autopilot')" not in panel


def test_paywall_knows_autopilot_feature():
    js = (ROOT / "static" / "paywall.js").read_text(encoding="utf-8")
    assert "'autopilot'" in js and "Autopilot" in js


# ── 2. Search commands ───────────────────────────────────────────────

def _nav_commands_block():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    start = js.index("var NAV_COMMANDS")
    return js[start:js.index("];", start)]


def test_nav_commands_include_the_five_discovery_targets():
    block = _nav_commands_block()
    for title in ("Autopilot", "Front Office", "Draft Database",
                  "NFL Team Rankings", "Strategy Guides"):
        assert f"label: '{title}'" in block, title
    assert "path: '/autopilot'" in block
    assert "suffix: '#os-jump-report-card'" in block
    assert "path: '/draft-database'" in block
    assert "path: '/nfl-teams'" in block
    assert "path: '/guides'" in block
    # Keyword hooks the task named (the matcher checks every query word
    # against the keyword list, so "draft data" and "nfl team" resolve
    # through their individual words).
    for kw in ("'front'", "'auto'", "'draft'", "'data'", "'nfl'", "'team'", "'guides'"):
        assert kw in block, kw


# ── 3. Market Intel linkable ─────────────────────────────────────────

def test_trade_intel_redirect_lands_on_market_intel_subtab(nav_env):
    client = nav_env.app.test_client()
    r = client.get("/sleeper/2026/L/trade-intel")
    assert r.status_code in (301, 302, 308)
    assert "tab=hub" in r.headers["Location"]
    assert "subtab=market-intel" in r.headers["Location"]
    r2 = client.get("/trade-intel")
    assert r2.status_code in (301, 302, 308)
    assert "subtab=market-intel" in r2.headers["Location"]


def test_trade_subtab_url_sync_in_app_js():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert 'market: "market-intel"' in js
    assert "_hubUrlSubtab" in js
    # URL param wins over the stored sub-tab on load.
    assert "let _activeSubtab    = _hubUrlSubtab() || _hubStoredSubtab();" in js
    assert "history.replaceState" in js


# ── 4. Next Steps discovery row ──────────────────────────────────────

def _ns_ctx(**kw):
    ctx = {
        "platform": "sleeper", "season": 2026, "current_season": 2026,
        "league_id": "L", "current_week": 15,
        "viewer": {"viewer_roster_id": "1"},
        "matchups_by_week": {15: [{"left": {"roster_id": "1"},
                                   "right": {"roster_id": "2"}}]},
        "roster_map": {"2": "Rival Team"},
        "rosters": [], "players_index": {}, "players_map": {},
    }
    ctx.update(kw)
    return ctx


def test_next_steps_discovery_row_scout_variant(nav_env):
    app = nav_env
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        out = app._render_next_steps_queue(_ns_ctx(), "1", [], season=2026, current_week=15)
    assert "Opponent Scout" in out
    assert "Rival Team" in out
    assert 'data-discovery-key="ns-discovery:2026:15:scout"' in out
    assert "tab=scout" in out
    assert "data-dismiss-discovery" in out


def test_next_steps_discovery_row_front_office_variant(nav_env):
    app = nav_env
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        out = app._render_next_steps_queue(
            _ns_ctx(matchups_by_week={}), "1", [], season=2026, current_week=15)
    assert "Front Office" in out
    assert 'data-discovery-key="ns-discovery:2026:15:front-office"' in out
    assert "#os-jump-report-card" in out


def test_next_steps_discovery_dismiss_wiring_in_app_js():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "initDiscoveryRows" in js
    assert "localStorage.setItem(key, '1')" in js


# ── 5. Playoff Path banner ───────────────────────────────────────────

def test_standings_banner_source_contract():
    src = (ROOT / "dashboard_services" / "pages" / "standings_page.py").read_text(encoding="utf-8")
    assert 'panels.get("path_live")' in src
    assert "Playoff Path is live for the final stretch" in src
    assert "activatePlayoffPath" in src
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert '"path_live": _path_live' in app_src
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    # The clinch banner stacks into the same slot instead of replacing it.
    assert "insertAdjacentHTML('afterbegin'" in js
    assert "function activatePlayoffPath" in js


# ── 7. Roster Intel band ─────────────────────────────────────────────

def test_teams_band_container_and_gating():
    page = (ROOT / "dashboard_services" / "pages" / "teams_page.py").read_text(encoding="utf-8")
    assert 'id="rosterIntelBand"' in page
    # The band sits after the grids, inside the teams section.
    assert page.index('id="teamsGrid"') < page.index('id="rosterIntelBand"')
    js = (ROOT / "static" / "teams.js").read_text(encoding="utf-8")
    assert "function loadRosterIntelBand" in js
    # Fail-closed guards: viewer, This Season pass, label coverage.
    assert "window.__teamsValueMode === 'redraft'" in js
    assert "myLabel.primary" in js or "!myLabel || !myLabel.primary" in js
    assert "_RI_BAND_PRIORITY" in js
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".ri-band" in css


# ── 8a. Draft Recap on all nav surfaces ──────────────────────────────

def test_draft_recap_league_desktop_and_sheet(nav_env):
    html = _league_nav(nav_env)
    menu = re.search(r"id='draftNavMenu'.*?</div>", html, re.S).group(0)
    assert menu.index("Draft History") < menu.index("Draft Recap") < menu.index("Draft Database")
    sheet = _league_sheet(nav_env)
    start = sheet.index("data-br-sheet-panel='draft'")
    panel = sheet[start:sheet.index("</section>", start)]
    assert panel.index("Draft History") < panel.index("Draft Recap") < panel.index("Draft Database")


def test_draft_recap_guest_surfaces(nav_env):
    app = nav_env
    with app.app.test_request_context("/"):
        guest = app.build_nav(None, "home", "sleeper", 2026)
    menu = re.search(r"id='draftNavMenu'.*?</div>", guest, re.S).group(0)
    assert menu.index("Draft History") < menu.index("Draft Recap") < menu.index("Draft Database")
    assert "/draft/recap" in menu
    with app.app.test_request_context("/"):
        sheet = app._mobile_nav_guest("home")
    start = sheet.index("data-br-sheet-panel='draft'")
    panel = sheet[start:sheet.index("</section>", start)]
    assert panel.index("Draft History") < panel.index("Draft Recap") < panel.index("Draft Database")


# ── 8b. Season in Review links ───────────────────────────────────────

def test_season_review_card_links(nav_env):
    import pandas as pd

    app = nav_env
    df = pd.DataFrame([
        {"week": 1, "points": 120.5, "win": 1.0, "owner": "My Team", "finalized": True},
        {"week": 2, "points": 98.0, "win": 0.0, "owner": "My Team", "finalized": True},
        {"week": 1, "points": 110.0, "win": 0.0, "owner": "Other", "finalized": True},
        {"week": 2, "points": 130.0, "win": 1.0, "owner": "Other", "finalized": True},
    ])
    ts = pd.DataFrame([
        {"owner": "My Team", "Wins": 1, "PF": 218.5, "PA": 240.0},
        {"owner": "Other", "Wins": 1, "PF": 240.0, "PA": 218.5},
    ])
    ctx = {"platform": "sleeper", "season": 2026, "current_season": 2026,
           "league_id": "L", "roster_map": {"1": "My Team"},
           "viewer": {"viewer_roster_id": "1", "viewer_team_name": "My Team"}}
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        card = app._render_season_review_card(ctx, "1", df, ts)
    assert "sr-links" in card
    assert "/sleeper/2026/L/history" in card
    assert "/sleeper/2026/L/awards" in card


def test_season_review_card_real_df_shape_no_win_column(nav_env):
    # Regression (2026-12-29): the real df_weekly from build_tables
    # carries week/matchup_id/roster_id/owner/points/points_against/
    # finalized and NO "win" column. The card read r["win"], raised
    # KeyError on every real league and rendered "" -- so the Season
    # in Review section never existed and the dashboard's "View Your
    # Recap" anchor had no target. (2026-12-31: the card is league-only
    # now, so the render check below pins its league totals instead of
    # the viewer's old 1-1 record; the no-win-column shape must still
    # render the card, not "".)
    import pandas as pd

    app = nav_env
    df = pd.DataFrame([
        {"week": 1, "matchup_id": 1, "roster_id": "1", "owner": "My Team",
         "points": 120.5, "points_against": 110.0, "finalized": True},
        {"week": 2, "matchup_id": 2, "roster_id": "1", "owner": "My Team",
         "points": 98.0, "points_against": 130.0, "finalized": True},
        {"week": 1, "matchup_id": 1, "roster_id": "2", "owner": "Other",
         "points": 110.0, "points_against": 120.5, "finalized": True},
        {"week": 2, "matchup_id": 2, "roster_id": "2", "owner": "Other",
         "points": 130.0, "points_against": 98.0, "finalized": True},
    ])
    assert "win" not in df.columns
    ts = pd.DataFrame([
        {"owner": "My Team", "Wins": 1, "PF": 218.5, "PA": 240.0},
        {"owner": "Other", "Wins": 1, "PF": 240.0, "PA": 218.5},
    ])
    ctx = {"platform": "sleeper", "season": 2026, "current_season": 2026,
           "league_id": "L", "roster_map": {"1": "My Team"},
           "viewer": {"viewer_roster_id": "1", "viewer_team_name": "My Team"}}
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        card = app._render_season_review_card(ctx, "1", df, ts)
    assert 'id="dash-sec-season-review"' in card
    assert "Season in Review" in card
    # League-only totals from both teams' rows: 218.5 + 240 = 458.5,
    # rendered as the card's Total Points / lead figures.
    assert "Total Points" in card
    assert "459" in card or "458" in card


# ── 9. Matchup slide cross-links (removed 2026-12-17) ──────────────
# Kaedon did not like the Scout / Schedule Rankings buttons on the
# matchup slide, so the cross-links row is gone entirely: no builder,
# no holder, no slide placement. The Scout tab and the Schedule
# Rankings page themselves are untouched.

def test_hub_xlinks_builder_removed():
    import dashboard_services.pages.weekly_hub_page as hub

    assert not hasattr(hub, "hub_xlinks_html")
    src = (ROOT / "dashboard_services" / "pages" / "weekly_hub_page.py").read_text(encoding="utf-8")
    assert "Scout this matchup" not in src
    assert "data-hub-xlinks" not in src
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "hub_xlinks_html" not in app_src


def test_matchup_slide_renders_no_xlinks():
    from dashboard_services.matchups import render_matchup_slide

    matchup = {
        "left": {"roster_id": "1", "team_name": "Alpha", "players": []},
        "right": {"roster_id": "2", "team_name": "Beta", "players": []},
    }
    html = render_matchup_slide(
        "2026", matchup, 4, 3, {}, {}, {}, {}, {},
    )
    assert "m-xlinks" not in html
    assert "Scout this matchup" not in html
