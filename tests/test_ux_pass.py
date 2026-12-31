"""Tests for the focused UX implementation pass."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DASH = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(encoding="utf-8")
OS_DASH = (ROOT / "dashboard_services" / "pages" / "offseason_dashboard_page.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
PAYWALL_JS = (ROOT / "static" / "paywall.js").read_text(encoding="utf-8")
CHEAT_JS = (ROOT / "static" / "cheat_sheet.js").read_text(encoding="utf-8")
PLAYER_MODAL = (ROOT / "static" / "player_modal.js").read_text(encoding="utf-8")
WAIVERS = (ROOT / "dashboard_services" / "pages" / "waivers_page.py").read_text(encoding="utf-8")
DASH_CSS = (ROOT / "static" / "dashboard.css").read_text(encoding="utf-8")
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")


def test_dashboard_action_first_hierarchy():
    assert "os-action-queue" in DASH
    assert 'id="os-jump-actions"' in DASH
    assert "matchup_html" in DASH
    assert "_matchup_preview_html" in DASH
    # Main column is action-first: hero strip, matchup preview, next steps, usage movers.
    assert DASH.index("{_hero_strip_html}") < DASH.index("{_matchup_preview_html}")
    assert DASH.index("{_matchup_preview_html}") < DASH.index("{_action_queue_html}")
    assert DASH.index("{_action_queue_html}") < DASH.index("{usage_movers_html}")
    assert DASH.index("sinceLastVisitCard") > DASH.index("{_action_queue_html}")
    assert DASH.index("do_next_waiver_html") < DASH.index("{_matchup_preview_html}")
    # Left rail order (Dec 30, 2026): Front Office Report at the top,
    # Season in Review below it, Standings below that.
    left = DASH[DASH.index("os-left-col"): DASH.index('class="os-main-col"')]
    assert "{gm_card_html}" in left
    assert left.index("{gm_card_html}") < left.index("{season_review_html}")
    assert left.index("{season_review_html}") < left.index("dash-standings-body")
    assert "{_matchup_preview_html}" not in left
    assert "Waiver Wire Targets" not in DASH
    assert "_render_next_steps_queue" in DASH
    assert "bench-ok" in APP_PY
    assert "bench-miss" in APP_PY


def test_offseason_dashboard_action_queue():
    assert "os-action-queue" in OS_DASH
    assert "_render_do_next_waiver_card" in OS_DASH
    assert "draft_prep_hrefs" in OS_DASH
    assert "Draft Room" in OS_DASH
    assert "Waiver Wire Targets" not in OS_DASH
    assert "Best waiver available" not in OS_DASH


def test_cheat_sheet_terminology_tooltips():
    assert "VALUE: Value over replacement" in CHEAT_JS
    assert "MARKET: Where market signals" in CHEAT_JS
    assert "cs-advanced-col" not in CHEAT_JS
    assert "csShowAdvanced" not in CHEAT_JS


def test_rankings_table_unchanged_from_main():
    rankings = (ROOT / "static" / "rankings.js").read_text(encoding="utf-8")
    players_page = (ROOT / "dashboard_services" / "pages" / "players_page.py").read_text(encoding="utf-8")
    assert "prShowAdvanced" not in rankings
    assert "prAdvancedToggle" not in players_page


def test_cross_feature_links():
    assert "pmInjectContextActions" in PLAYER_MODAL
    assert "Trade For" in PLAYER_MODAL
    assert "pm-actions-menu" in PLAYER_MODAL
    assert "pm-actions-dropdown" in PLAYER_MODAL
    assert "pm-context-actions" not in PLAYER_MODAL
    assert "playerModalCompareBtn" not in PLAYER_MODAL
    assert "player-modal-compare-btn" not in PLAYER_MODAL
    assert "wv-ctx-link" in WAIVERS
    assert "Compare to roster" in WAIVERS
    assert "View schedule" in WAIVERS
    assert "wvLeaguePath('/compare')}}?p1=" in WAIVERS
    assert "wvLeaguePath('/schedule')}}?add=" in WAIVERS
    assert "wvLeaguePath('/compare')}}?a=" not in WAIVERS
    # Compare page accepts the waiver deep-link (?p1= or legacy ?a=) and
    # prefills player 1 so the user can pick a roster player as p2.
    assert "params.get('p1') || params.get('a')" in APP_JS


def test_command_palette_feature_navigation():
    assert "NAV_COMMANDS" in APP_JS
    assert "nav-search-cmd" in APP_JS
    assert "nav-search-group-label" in APP_JS
    assert "Trade Calculator" in APP_JS
    assert "brNavLeagueUrl" in APP_JS
    assert "Search players or jump to" in APP_PY


def test_player_search_still_works():
    assert "nav-search-result" in APP_JS
    assert "openPlayerModal" in APP_JS
    assert "/api/league-players" in APP_JS


def test_keyboard_command_palette_behavior():
    assert "ArrowDown" in APP_JS
    assert "ArrowUp" in APP_JS
    assert "Escape" in APP_JS
    assert 'e.key === "Enter"' in APP_JS or "e.key === 'Enter'" in APP_JS
    assert "ctrlKey" in APP_JS and "metaKey" in APP_JS


def test_pro_preview_does_not_expose_gated_details():
    assert "brProPreview" in PAYWALL_JS
    assert "preview_count" not in PAYWALL_JS.lower() or "opts.count" in PAYWALL_JS
    assert "br-pro-preview-msg" in PAYWALL_JS
    assert "brProPreview" in APP_JS



def test_do_next_waiver_card_helper():
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def _render_do_next_waiver_card" in app_src
    assert "def _render_next_steps_queue" in app_src
    assert "Next steps" in app_src
    assert "Do this next" not in app_src
    assert "Most important first." not in app_src


def test_hub_column_height_sync_helper():
    app_js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "initHubColumnHeightSync" in app_js
    assert "os-hub-cols-synced" in app_js
    assert "os-side-rail" in DASH
    assert "viewportFillHeight" in app_js
    assert "ResizeObserver" in app_js


def test_dashboard_css_action_and_palette_styles():
    assert ".os-action-queue" in DASH_CSS
    assert ".os-do-next-card" in DASH_CSS
    assert ".os-do-next-draft" in DASH_CSS
    assert ".lineup-alert-card" in DASH_CSS
    assert "--alert-tone" in DASH_CSS
    assert ".nav-search-group-label" in DASH_CSS
    assert ".br-pro-preview" in DASH_CSS
    assert ".pm-actions-menu" in DASH_CSS
    assert ".pm-actions-dropdown" in DASH_CSS
    assert ".pm-context-actions" not in DASH_CSS
    assert ".player-modal-compare-btn" not in DASH_CSS
    assert ".pr-advanced-col" not in DASH_CSS
    assert ".cs-advanced-col" not in DASH_CSS
