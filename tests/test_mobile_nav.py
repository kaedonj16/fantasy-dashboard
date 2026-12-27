"""Render tests for the mobile navigation (dynamic bottom dock + More sheet).

These go through the real Flask stack via the ``offline_client`` fixture (Sleeper
HTTP mocked), so they exercise build_nav() and _mobile_nav() end to end. Skipped
automatically when Flask/pandas aren't installed; they run in CI where the full
stack is present.

The dock replaces the top nav pills on phones, so the assertions here are the
contract the CSS/JS relies on:
  - a dynamic dock (`.br-tabbar`) with a More button and a More sheet,
  - mount points the client moves Search and the settings menu into,
  - top-nav marker classes so CSS keeps the logo + league chip on phones,
  - stable destinations with More active for a secondary page (here: Graphs).
"""
import pytest
from pathlib import Path

pytest.importorskip("flask")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]

# Tour pages render from seeded mock data with a real league context, so they
# carry the full league chrome (dock + sheet) without needing live data. Graphs
# is deliberately not one of the dock's default slots, so it must be pulled in.
GRAPHS = "/sleeper/2026/tourdemo/graphs?tour=1"


def _html(client, path):
    r = client.get(path)
    assert r.status_code == 200, f"{path} -> {r.status_code}"
    return r.get_data(as_text=True)


def test_dock_and_sheet_present(offline_client):
    html = _html(offline_client, GRAPHS)
    # The dock, its More button, and the sheet.
    assert "class='br-tabbar'" in html
    assert "id='brMoreTab'" in html
    assert "id='brMoreSheet'" in html
    # Search is a row that expands the search widget in place (the
    # full-screen search screen still exists for the top-bar button); the
    # settings menu is relocated into the Account mount.
    assert "id='brSheetSearchRow'" in html
    assert "id='brSearchScreen'" in html
    assert "id='brSearchMount'" in html
    assert "id='brSheetAccount'" in html
    assert "id='brSheetRefresh'" in html
    assert "id='brSheetRefreshTime'" in html
    # Refresh is a <button class="br-sheet-link">; UA button chrome must be
    # stripped so it matches full-width anchor rows (not a half-width pill).
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert "button.br-sheet-link" in css
    assert "appearance: none" in css
    assert "Refresh Data" in html
    # The widgets that get relocated must exist in the server HTML.
    assert "id='navSearchWrapper'" in html
    assert "id='settingsDropdown'" in html


def test_top_bar_marker_off_dashboard(offline_client):
    # The bar carries the br-mnav marker on every league page (CSS slims it to
    # logo + league chip on phones); br-mnav-home marks only the dashboard.
    html = _html(offline_client, GRAPHS)
    assert "top-nav br-mnav" in html
    assert "br-mnav-home" not in html


def test_league_chip_omits_week_and_season_state(offline_client):
    # The league belongs in the top bar on every league page, without adding
    # regular-season, preseason, or offseason status text beside it.
    html = _html(offline_client, GRAPHS)
    assert "id='brLeagueChrome'" in html
    assert "br-ctx-name" in html
    assert "br-ctx-week" not in html


def test_secondary_page_keeps_dock_stable_and_activates_more(offline_client):
    # Graphs is identified in the sheet while the season-specific dock remains
    # stable, so repeated navigation never changes the user's destinations.
    html = _html(offline_client, GRAPHS)
    assert "br-tabbar-lbl'>Graphs<" not in html
    # More is active because Graphs lives in the sheet. Assert on the class tail
    # rather than "br-more-tab active": when a game is live/imminent the dock
    # inserts a `br-more-live` glow class between the two, so the adjacent-token
    # form is wall-clock fragile.
    assert "active' id='brMoreTab'" in html
    assert "current page: Graphs" in html
    assert "br-sheet-link active" in html
    assert "aria-current='page'" in html


def test_more_sheet_lists_core_pages(offline_client):
    html = _html(offline_client, GRAPHS)
    # A scannable, grouped list of everything else lives in the sheet.
    assert "br-sheet-h'>Find<" in html
    for section in ("League", "Draft", "Players", "Research"):
        assert f"data-br-sheet-panel='{section.lower()}'" in html
        assert f"data-br-sheet-target='{section.lower()}'" in html
    # Account is a true drill-down, separate from product utilities.
    assert "data-br-sheet-target='account'" in html
    assert "data-br-sheet-panel='account'" in html
    # Watchlist is a plain link to the full page (no popover to reposition).
    assert "href='/watchlist'" in html
    # Categories and core league navigation outrank account utilities.
    find_at = html.index("br-sheet-h'>Find<")
    account_at = html.index("data-br-sheet-target='account'")
    navigate_at = html.index("br-sheet-h'>Navigate<")
    tools_at = html.index("br-sheet-h'>Tools<")
    assert find_at < navigate_at < tools_at < account_at
    assert html.index("id='brSheetRefresh'") < account_at
    # Recent Updates moved out of the More sheet to the mobile top-bar bell.
    tools_section = html.split("br-sheet-h'>Tools<", 1)[1].split("data-br-sheet-target='account'", 1)[0]
    assert "What's New" not in tools_section
    assert html.index("Help &amp; Tours") < account_at
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "brSheetAcctDot" in js


def test_mobile_scorezone_glow_styles_present():
    """The mobile ScoreZone live dot contract must exist in the CSS.

    The server only emits .rz-mnav-live / .br-more-live / .rz-mnav-dot while a
    game is live or imminent (gated by app._games_live_or_imminent), so this
    guards the styling contract those classes rely on from silent deletion.
    Unified dot system: the dot is the ONLY live signal (shared green, one
    pulse); it never recolours the More tab, the sheet icon or the row.
    """
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert ".rz-mnav-dot" in css
    assert "background: var(--dot-live)" in css
    assert "animation: br-live-pulse 1.6s ease-out infinite" in css
    assert ".br-more-tab.br-more-live {" not in css
    assert ".br-sheet-link.rz-mnav-live .nav-svg-icon" not in css
    # The live class survives only as a reduced-motion kill-list entry.
    for chunk in css.split(".br-sheet-link.rz-mnav-live {")[1:]:
        assert chunk.split("}", 1)[0].strip().startswith("animation: none")
    # The desktop dropdown item keeps its own live pulse keyframes.
    assert "@keyframes rz-nav-live-pulse" in css


def test_guest_more_sheet_uses_category_drilldown_before_account():
    """Guest More keeps search direct and puts taxonomy ahead of utilities."""
    import app
    with app.app.test_request_context("/players"):
        html = app._mobile_nav_guest("players")
    find_at = html.index("br-sheet-h'>Find<")
    account_at = html.index("data-br-sheet-target='account'")
    trades_at = html.index("data-br-sheet-target='trades'")
    assert find_at < trades_at < account_at
    assert "data-br-sheet-panel='account'" in html
    assert "id='brSheetAccount'" in html


def test_more_drilldown_controller_and_motion_contract():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    assert "showSheetPanel" in js
    assert "data-br-sheet-target" in js
    assert "data-br-sheet-back" in js
    assert "prefers-reduced-motion: reduce" in js
    assert "br-sheet-panel-in" in css
    assert "br-sheet-panel-leave" in css
    assert "br-sheet-panel-out" in css
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert "_brReturnFocus" in js
    assert "e.stopPropagation()" in js


def test_more_information_architecture_and_shared_utilities(offline_client):
    html = _html(offline_client, GRAPHS)
    root = html.split("data-br-sheet-panel='root'", 1)[1].split("</section>", 1)[0]
    assert "br-sheet-h'>Navigate<" in root
    assert "br-sheet-h'>Tools<" in root
    # Account is no longer a root group: it is the sheet's pinned footer,
    # rendered after the panels and visible from every panel.
    assert "br-sheet-h'>Account<" not in root
    assert "data-br-sheet-target='account'" not in root
    assert "br-sheet-footer" in html
    assert html.index("br-sheet-footer") > html.index("data-br-sheet-panel='account'")
    for category in ("league", "players", "draft", "research"):
        assert f"data-br-sheet-target='{category}'" in root
    # Weekly and Trades are dock destinations, but their extra tools (Recap,
    # Scout, Lineup Efficiency, Schedule, Trade Database, Intel...) only live in
    # the More panels, so the root must still offer a way in. Trades is always
    # built; Weekly only once its panel exists (in season / after the draft).
    assert "data-br-sheet-target='trades'" in root
    if "data-br-sheet-panel='weekly'" in html:
        assert "data-br-sheet-target='weekly'" in root
    assert "My Leagues" in root or "Link a league" in root
    assert "Refresh Data" in root and "Help &amp; Tours" in root
    # Recent Updates moved out of the More sheet to the mobile top-bar bell.
    assert "What's New" not in root
    assert "br-top-notif" in html
    account = html.split("data-br-sheet-panel='account'", 1)[1].split("</section>", 1)[0]
    assert "My Leagues" not in account
    assert "brSheetRefresh" not in account


def test_more_sheet_aplus_structure_and_motion(offline_client):
    """A+ Full More sheet: locked height, two-line categories with the
    current page leading the sublabel, a Quick group, a pinned Account
    footer, unified search, and the solid morphing More icon."""
    html = _html(offline_client, GRAPHS)
    root = html.split("data-br-sheet-panel='root'", 1)[1].split("</section>", 1)[0]
    # Quick group sits between Find and Navigate with direct page rows.
    assert "br-sheet-h'>Quick<" in root
    assert html.index("br-sheet-h'>Find<") < html.index("br-sheet-h'>Quick<") < html.index("br-sheet-h'>Navigate<")
    assert ">Standings</span>" in root and ">Player Rankings</span>" in root
    # Category rows carry an icon, a label and a sublabel; on the current
    # section (League, for the Graphs page, under its History group) the current page leads the
    # sublabel in accent and the old active dot is gone.
    assert "br-sheet-cat-sub" in root
    assert "<span class='br-sheet-cat-current'>Graphs</span> &middot; Standings, Teams, Activity" in root
    assert "br-sheet-active-dot" not in root
    for sub in ("Calculator, Hub, Database", "Standings, Teams, Activity",
                "Rankings, Compare, Top Movers", "Draft Room, Cheat Sheet, History"):
        assert sub in root
    # Pinned Account footer: gear button, the account dot id exactly once.
    assert "br-sheet-foot-acct" in html
    assert html.count("id='brSheetAcctDot'") == 1
    # One search only (Kaedon, 2026-12-27): the More sheet's Search row
    # opens the same full-screen search as the top-bar button; there is
    # no separate in-sheet expand/mount/cancel anywhere in the sheet.
    assert "id='brSheetSearchRow'" in root
    assert "brSheetSearchExpand" not in html
    assert "brSheetSearchMount" not in html
    assert "brSheetSearchCancel" not in html
    # Solid More dots inside the morph wrapper (dots + chevron).
    assert "br-more-ic" in html and "br-more-dots" in html and "br-more-chev" in html
    assert "fill='currentColor' stroke='none'" in html
    # Motion + locked-height contract in the shared CSS/JS.
    css = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "height: 86dvh" in css
    assert "transition: transform .46s var(--ease-soft), visibility .46s" in css
    assert ".br-sheet-panel { height: 100%; overflow-y: auto" in css
    assert "openInlineSearch" not in js and "closeInlineSearch" not in js
    assert "if (e.target.closest('#brSheetSearchRow')) { setOpen(false); openSearch(); return; }" in js
    assert "window.brOpenSearch = openSearch;" in js
    assert "}, 370);" in js  # panel timer matches the 360ms drill
    assert "br-more-open" in js
    # Guest sheet gets the same structure (icons + sublabels, Quick, footer,
    # unified search), with its own Learn sublabel.
    import app
    with app.app.test_request_context("/players"):
        guest = app._mobile_nav_guest("players")
    assert "br-sheet-h'>Quick<" in guest
    assert "Guides, Glossary, FAQ" in guest
    assert "<span class='br-sheet-cat-current'>Player Rankings</span>" in guest
    assert "br-sheet-foot-acct" in guest and "brSheetSearchExpand" not in guest
    assert guest.count("id='brSheetAcctDot'") == 1


def test_desktop_profile_menu_exposes_shared_tools(monkeypatch):
    import app
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})
    monkeypatch.setattr(app, "get_league_ctx_from_cache", lambda *a, **k: {})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: False)
    with app.app.test_request_context("/sleeper/2026/L/dashboard"):
        app.session["account_id"] = 42
        html = app.build_nav("L", "dashboard", "sleeper", 2026)
    assert "id='settingsRefreshBtn' data-br-action='refresh'" in html
    # The What's New row retired with the notification center; the
    # Notifications row (notification settings) replaced it.
    assert "id='settingsChangelogBtn'" not in html
    assert "id='settingsNotifBtn' data-br-action='notifications'" in html
    assert "id='settingsHelpToursBtn' data-br-action='help-tours'" in html
    assert "href='/logout'" in html


def test_mobile_notifications_click_outside_handles_relocated_dropdown():
    """Panel click-outside must treat the relocated panel + top-bar bell as
    inside; otherwise opening Notifications on mobile instantly closes it."""
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert 'e.target.closest("#settingsChangelogBtn")' not in js
    assert 'e.target.closest(".br-top-notif")' in js
    assert "dropdown.contains(e.target)" in js
    assert "dismissNotifToasts" in js
    assert 'dropdown.scrollIntoView' in js
    assert "brSheetAccount" in js  # mobile inline settings-dot path


def test_mobile_topbar_bell_wired_like_search_button(offline_client):
    """The mobile top-bar bell must open Recent Updates via an inline onclick
    to window.brToggleChangelog (same pattern as the working search button),
    so the tap never depends on closure bind timing."""
    html = _html(offline_client, GRAPHS)
    assert "window.brToggleChangelog&&window.brToggleChangelog(event)" in html
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "window.brToggleChangelog = function" in js


@pytest.mark.parametrize("settings,expected", [
    ({"type": 1},                    True),   # keeper league
    ({"type": 0, "max_keepers": 3},  True),   # redraft with a keeper limit
    ({"type": 0, "max_keepers": 0},  False),  # pure redraft
    ({"type": 2, "max_keepers": 0},  False),  # true dynasty
    ({"type": 2, "max_keepers": 20}, False),  # dynasty that still reports a limit
    ({},                             False),  # unknown / non-Sleeper, no limit
])
def test_nav_show_keeper_rules(monkeypatch, settings, expected):
    """Dynasty (type 2) never shows a Keeper dock tab, even with a max_keepers
    value; keeper leagues and configured keeper limits do."""
    import app
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": settings})
    assert app._nav_show_keeper("sleeper", "L", 2026) is expected


def _no_games_this_week(monkeypatch):
    """Pin offseason dock tests to the no-slate case.

    Production treats a regular-season game in the current Tue–Mon window as
    in-season even when Sleeper still says ``off``/``pre``. These tests are
    about the August-style offseason dock, so they stub that check.
    """
    import app
    monkeypatch.setattr(app, "_regular_season_week_with_games", lambda *a, **k: None)


def test_dynasty_offseason_dock_has_no_keeper(monkeypatch):
    """A dynasty league in the offseason gets the redraft dock layout
    (Draft, Trades, Teams) rather than a Keeper tab."""
    import app, re
    _no_games_this_week(monkeypatch)
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": {"type": 2, "max_keepers": 20}})
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: False)
    with app.app.test_request_context("/x"):
        labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", app._mobile_nav("dashboard", "L", "sleeper", 2026))
    assert labels == ["Home", "Draft", "Trades", "Teams", "More"]
    assert "Keeper" not in labels


def test_offseason_dock_swaps_draft_for_matchups_once_drafted(monkeypatch):
    """A league that has finished its draft is effectively underway, so the
    offseason Draft dock tab becomes Matchups (weekly)."""
    import app, re
    _no_games_this_week(monkeypatch)
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": {"type": 0, "max_keepers": 0}})
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: True)
    with app.app.test_request_context("/x"):
        labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", app._mobile_nav("dashboard", "L", "sleeper", 2026))
    assert labels == ["Home", "Matchups", "Trades", "Teams", "More"]
    assert "Draft" not in labels


def test_redraft_offseason_dock_shows_teams_not_keeper(monkeypatch):
    """A redraft league (Sleeper type 0) keeps the Teams dock slot in the
    offseason even when Sleeper reports a default keeper limit — only real
    keeper leagues get the Keeper tab."""
    import app, re
    _no_games_this_week(monkeypatch)
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": {"type": 0, "max_keepers": 1}})
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: False)
    with app.app.test_request_context("/x"):
        labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", app._mobile_nav("dashboard", "L", "sleeper", 2026))
    assert labels == ["Home", "Draft", "Trades", "Teams", "More"]
    assert "Keeper" not in labels


def test_keeper_offseason_dock_still_shows_keeper(monkeypatch):
    """A real keeper league (Sleeper type 1) still gets the Keeper dock tab."""
    import app, re
    _no_games_this_week(monkeypatch)
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": {"type": 1, "max_keepers": 2}})
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: False)
    with app.app.test_request_context("/x"):
        labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", app._mobile_nav("dashboard", "L", "sleeper", 2026))
    assert labels == ["Home", "Draft", "Trades", "Keeper", "More"]


def test_preseason_is_treated_as_offseason(monkeypatch):
    """Preseason ("pre", ~August) has no fantasy games, so it gets the same
    offseason dock as "off" — not the empty in-season layout."""
    import app, re
    _no_games_this_week(monkeypatch)
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": {"type": 2, "max_keepers": 20}})
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "pre"})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: False)
    with app.app.test_request_context("/x"):
        labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", app._mobile_nav("dashboard", "L", "sleeper", 2026))
    assert labels == ["Home", "Draft", "Trades", "Teams", "More"]


def test_game_this_week_uses_inseason_dock_even_in_preseason(monkeypatch):
    """A regular-season game on this week's slate (including tomorrow) flips
    the dock to in-season even when Sleeper still reports season_type 'pre'."""
    import app, re
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": {"type": 2, "max_keepers": 20}})
    monkeypatch.setattr(app, "get_nfl_state",
                        lambda: {"season": "2026", "week": 0, "season_type": "pre"})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: True)
    monkeypatch.setattr(app, "_regular_season_week_with_games", lambda *a, **k: 1)
    with app.app.test_request_context("/x"):
        labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", app._mobile_nav("dashboard", "L", "sleeper", 2026))
    assert labels == ["Home", "Matchups", "Trades", "Teams", "More"]


@pytest.mark.parametrize("settings,shown", [
    ({"type": 1, "max_keepers": 2}, True),   # keeper league
    ({"type": 0, "max_keepers": 3}, True),   # redraft with a keeper limit
    ({"type": 2, "max_keepers": 0}, False),  # dynasty
    ({"type": 0, "max_keepers": 0}, False),  # plain redraft
])
def test_keeper_assistant_gated_everywhere(monkeypatch, settings, shown):
    """Keeper Assistant appears in the mobile sheet and the desktop Draft
    dropdown only for keeper leagues, hidden for dynasty and plain redraft."""
    import app
    _no_games_this_week(monkeypatch)
    monkeypatch.setattr(app, "get_league_ctx_from_cache",
                        lambda *a, **k: {"league_settings": settings})
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})
    monkeypatch.setattr(app, "has_draft_ended", lambda *a, **k: False)
    with app.app.test_request_context("/x"):
        sheet = app._mobile_nav("draft", "L", "sleeper", 2026)
        nav = app.build_nav("L", "draft", "sleeper", 2026)
    assert ("Keeper Assistant" in sheet) is shown
    assert ("Keeper Assistant" in nav) is shown


def test_guest_dock_present_on_public_pages():
    """Logged-out visitors get the same bottom dock + More sheet on public pages,
    reusing the ids the shared app.js/public.js controller wires up."""
    import app, re
    with app.app.test_request_context("/players"):
        html = app._mobile_nav_guest("players")
    assert "class='br-tabbar'" in html
    for _id in ("brMoreTab", "brMoreSheet", "brSheetSearchRow",
                "brSearchScreen", "brSearchMount", "brSheetAccount"):
        assert f"id='{_id}'" in html
    labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", html)
    assert labels == ["Home", "Trades", "Rankings", "Draft", "More"]
    # The page you're on lights up its parent tab.
    assert "br-tabbar-item active" in html


def test_guest_dock_groups_subpages_under_parent_tab():
    """Prospects (a Players sub-page) keeps the Rankings tab active, matching how
    the desktop Players dropdown groups it."""
    import app, re
    with app.app.test_request_context("/prospects"):
        html = app._mobile_nav_guest("prospects")
    # Only one active tab, and it's Rankings (the Players parent).
    active = re.findall(r"br-tabbar-item active'[^>]*>.*?br-tabbar-lbl'>([^<]+)<", html)
    assert active == ["Rankings"]


def test_guest_dock_present_on_landing():
    """The landing page gets the dock too (Home tab active)."""
    import app, re
    with app.app.test_request_context("/"):
        html = app._mobile_nav_guest("home")
    assert "class='br-tabbar'" in html
    labels = re.findall(r"br-tabbar-lbl'>([^<]+)<", html)
    assert labels == ["Home", "Trades", "Rankings", "Draft", "More"]
    # Home lights up its own tab.
    active = re.findall(r"br-tabbar-item active'[^>]*>.*?br-tabbar-lbl'>([^<]+)<", html)
    assert active == ["Home"]


def test_guest_nav_yields_to_dock_everywhere(monkeypatch):
    """The guest top bar carries br-mnav on every public page (CSS slims it to a
    logo so the dock is the primary nav) - including the landing page."""
    import app
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})
    with app.app.test_request_context("/players"):
        assert "top-nav br-mnav" in app.build_nav(None, "players", "sleeper", 2026)
    with app.app.test_request_context("/"):
        assert "top-nav br-mnav" in app.build_nav(None, "home", "sleeper", 2026)


def test_signed_out_public_settings_offer_sign_in_without_changing_signed_in_menu(monkeypatch):
    """The missing account action was limited to signed-out public pages."""
    import app
    monkeypatch.setattr(app, "get_nfl_state", lambda: {"season": "2026", "season_type": "off"})

    with app.app.test_request_context("/players"):
        signed_out = app.build_nav(None, "players", "sleeper", 2026)
    assert "/auth/google?intent=login&amp;next=/" in signed_out
    assert "<span class='settings-menu-label'>Sign In</span>" in signed_out

    with app.app.test_request_context("/players"):
        app.session["account_id"] = 42
        signed_in = app.build_nav(None, "players", "sleeper", 2026)
    assert "/auth/google?intent=login" not in signed_in
    assert "<span class='settings-menu-label'>Sign In</span>" not in signed_in


def test_home_has_no_ticker_band(offline_client):
    """The LIVE VALUES ticker band was removed from the guest home in
    the professionalism pass (2026-12-11): nothing sits between the
    top nav and the hero."""
    html = _html(offline_client, "/")
    assert "home-ticker-band" not in html
    assert "homeTicker" not in html


def test_account_overlays_dismiss_more_sheet_before_opening():
    """Link a league / Sign in open at --z-modal, but the open More sheet sits at
    z-notif-toast+2. Closing the sheet first keeps those dialogs tappable on phones.
    """
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "window.brCloseMoreSheet" in js
    assert "brCloseMoreSheet" in js[js.index("window.brOpenSignin"):js.index("window.brCloseSignin")]
    # The link-modal JS lives in its own versioned bundle now
    # (static/link_modal.js, Batch 1 shell diet), not inline in app.py.
    modal = (ROOT / "static" / "link_modal.js").read_text(encoding="utf-8")
    open_fn = modal[modal.index("window.openLinkModal=function"):modal.index("window.closeLinkModal=function")]
    assert "brCloseMoreSheet" in open_fn


def test_background_context_build_has_no_request_session_dependency():
    import app

    with app.app.app_context():
        assert app.get_viewer_session_for_league([], [], "sleeper", "league", 2026) == {}


def test_draft_room_cfg_show_keeper():
    """The draft room only offers the Keeper draft type when show_keeper is set."""
    from dashboard_services.pages.draft_room_page import build_draft_room_body
    assert '"showKeeper": false' in build_draft_room_body("L", 2026, "sleeper", show_keeper=False)
    assert '"showKeeper": true' in build_draft_room_body("L", 2026, "sleeper", show_keeper=True)
