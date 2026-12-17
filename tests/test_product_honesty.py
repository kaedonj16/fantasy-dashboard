"""Guards for product-honesty and PRO-gating decisions.

These are source-level contracts so they run in the lightweight CI job (no
Flask/pandas). They lock the settled product rules:

- Home still lists Yahoo/MFL, with capability labels.
- Nav hides the standalone Trade Intel page everywhere (it lives in the Trade
  Hub now); ScoreZone still shows on every platform.
- Live cheat-sheet sync is free; custom board edits stay PRO.
- Paywall copy matches shipped PRO features.
- Playoff Impact and offseason breakouts are server-gated.
- Front Office is not auto-generated on page load; users click Generate Report.
- Trade Suggestions hides Build Around / Strategy for non-PRO users.
- Player Insights Targets tab is clickable and shows an in-panel upgrade state.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PY = (ROOT / "app.py").read_text(encoding="utf-8")
PAYWALL_JS = (ROOT / "static" / "paywall.js").read_text(encoding="utf-8")
CHEAT_JS = (ROOT / "static" / "cheat_sheet.js").read_text(encoding="utf-8")
DRAFT_JS = (ROOT / "static" / "draft_room.js").read_text(encoding="utf-8")
BREAKOUT_BP = (ROOT / "routes" / "advanced_metrics_bp.py").read_text(encoding="utf-8")
TRADE_BP = (ROOT / "routes" / "trade_bp.py").read_text(encoding="utf-8")
TRADE_INTEL_PAGE = (ROOT / "dashboard_services" / "pages" / "trade_intel_page.py").read_text(encoding="utf-8")
TRADE_PAGE = (ROOT / "dashboard_services" / "pages" / "trade_calculator_page.py").read_text(encoding="utf-8")
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")


def test_home_platform_buttons_label_yahoo_and_mfl():
    # The hero platform chips were removed with the 2026-11-19 extras;
    # the connect card's platform buttons carry the honest labels now.
    assert 'data-platform="yahoo"><span class="plat-name">Yahoo</span>' in APP_PY
    assert 'data-platform="mfl"><span class="plat-name">MFL</span>' in APP_PY
    assert 'data-platform="fleaflicker"><span class="plat-name">Fleaflicker</span>' in APP_PY
    assert "Sleeper, ESPN, Yahoo, MFL, and Fleaflicker." in APP_PY
    assert "Yahoo coming soon" not in APP_PY


def test_paywall_and_pricing_explain_pro_and_plan_coverage():
    billing = (ROOT / "routes" / "billing_bp.py").read_text(encoding="utf-8")
    # These pin the rendered "What PRO includes" groups in _pricing_body()
    # (the single source for PRO feature copy since the unused _PRO_FEATURES
    # list was removed in the PR 2 pitch-copy sweep).
    locked = [
        "Roster-based suggestions",
        "Trade Intel",
        "AI trade analysis and counters",
        "Breakout Engine",
        "playoff-impact simulations",
        "Front Office Report",
        "premium AI weekly recap storyline",
        "Custom Draft Board",
        "Trend Scout",
        "Draft Grades",
    ]
    for name in locked:
        assert name in billing
    for source in (billing, PAYWALL_JS):
        assert source.index("Starter") < source.index("All-Pro")
        assert source.index("All-Pro") < source.index("Hall of Fame")
        assert "Recommended" in source
        assert "Most popular" not in source
        assert "Your league mates are not upgraded" in source
        assert "your choice" in source
    # Plan-change flexibility copy (banned "Pick them after checkout..." phrasing removed)
    assert "switch anytime" in billing
    assert "change it anytime" in PAYWALL_JS
    assert "What PRO includes" in billing
    assert "What remains free" in billing
    assert "Sample preview" in billing
    assert "premium AI weekly recap storyline" in billing
    assert "non-storyline sections of Weekly Recap also remain free" in billing
    assert "pricing-features-grid" in billing
    assert "pricing-feature-item" in billing
    paywall_css = (ROOT / "static" / "paywall.css").read_text(encoding="utf-8")
    assert ".pricing-plan-grid" in paywall_css
    assert "Advanced Metrics" in billing
    assert "Auction Values" in billing
    assert "All future premium features" not in billing


def test_plan_cards_keep_original_keys_and_annual_prices():
    billing = (ROOT / "routes" / "billing_bp.py").read_text(encoding="utf-8")
    expected = {
        "starter": "$10/year",
        "all_pro": "$30/year",
        "hall_of_fame": "$50/year",
    }
    for key, price in expected.items():
        assert f'("{key}",' in billing
        assert "initiatePurchase('{key}', this)" in billing
        assert f"key: '{key}'" in PAYWALL_JS
        assert price in billing
        assert price in PAYWALL_JS
    # The paywall cards build onclick from the BR_PRO_PLANS key at runtime.
    assert "initiatePurchase('${plan.key}', this)" in PAYWALL_JS


def test_nav_hides_trade_intel_everywhere():
    # Trade Intel lives in the Trade Hub now: no standalone nav entry anywhere
    # (mobile More sheet, desktop Trades dropdowns, guest nav).
    assert '_sl("trade-intel", "Trade Intel", pro=True)' not in APP_PY
    assert '_gl("/trade-intel", "Trade Intel", "trade-intel", pro=True)' not in APP_PY
    assert '"/trade-intel", "trade-intel"' not in APP_PY
    assert '"trade-intel"' not in APP_PY
    assert '_sl("scorezone", "ScoreZone")' in APP_PY
    assert 'if platform == "sleeper" and not offseason' not in APP_PY
    assert "Trade Intel uses Sleeper trade data - not applicable for ESPN" not in APP_PY
    assert 'if platform == "sleeper":\n                _weekly_items.append((_rz_label' not in APP_PY
    assert '_rz_item = (_rz_label, "page_scorezone", "scorezone", False)' in APP_PY
    # The standalone page is gone: both routes redirect into the Trade Hub.
    # Discovery fix (2026-12-16): they land on the Market Intel sub-tab
    # itself (tab=hub&subtab=market-intel), not the hub's default tab.
    assert 'return redirect(f"/{platform}/{season}/{league_id}/trade?tab=hub&subtab=market-intel", code=302)' in TRADE_BP
    assert 'return redirect("/trade?tab=hub&subtab=market-intel", code=302)' in TRADE_BP


def test_trade_intel_explains_sleeper_source():
    # The note's canonical source is the extracted Trade Intelligence builder.
    assert "Market comps come from real Sleeper dynasty trades" in TRADE_INTEL_PAGE


def test_paywall_lists_shipped_pro_features_only():
    assert "'auction-values'" not in PAYWALL_JS
    assert "'advanced-metrics'" not in PAYWALL_JS
    assert "'draft-cheat-sheet': 'Custom Draft Board'" in PAYWALL_JS
    assert "'draft-trends-scout': 'Trend Scout'" in PAYWALL_JS
    assert "'playoff-impact': 'Playoff Impact'" in PAYWALL_JS
    assert "'gm-memo': 'Front Office Report'" in PAYWALL_JS
    assert "playoff-impact simulations" in PAYWALL_JS
    assert "'weekly-recap': 'Weekly Recap'" in PAYWALL_JS
    am = (ROOT / "dashboard_services" / "pages" / "advanced_metrics_page.py").read_text(encoding="utf-8")
    assert "amPaywall" not in am
    calc = (ROOT / "dashboard_services" / "pages" / "trade_calculator_page.py").read_text(encoding="utf-8")
    assert "Sleeper dynasty comps" in calc
    assert "Market comps come from real Sleeper dynasty trades" in TRADE_INTEL_PAGE
    rz = (ROOT / "static" / "scorezone.js").read_text(encoding="utf-8")
    assert "ESPN box scores" in rz
    recap = (ROOT / "dashboard_services" / "pages" / "recap_page.py").read_text(encoding="utf-8")
    assert "recap-preview-watermark" in recap
    assert "SAMPLE PREVIEW" in APP_PY


def test_live_cheat_sheet_sync_is_not_premium_gated():
    assert "liveBtn.style.display = (cfg.leagueId && cfg.platform) ? '' : 'none';" in CHEAT_JS
    assert "if (!cfg.hasPremium || !cfg.leagueId || !cfg.platform)" not in CHEAT_JS
    assert "if (!cfg.leagueId || !cfg.platform) return Promise.resolve(false);" in CHEAT_JS
    assert "window.showPaywall('draft-cheat-sheet')" not in DRAFT_JS
    # Custom board edits remain PRO. CSV export is free. (Multiline after
    # the cheat-sheet script wrap; keep the paywall call next to the gate.)
    assert "if (!cfg.hasPremium) {" in CHEAT_JS
    assert "window.showPaywall('draft-cheat-sheet')" in CHEAT_JS


def test_playoff_impact_and_offseason_breakouts_are_server_gated():
    impact = APP_PY[APP_PY.index("def api_trade_eval_playoff_impact"):]
    impact = impact[:impact.index("def _trade_future_outlook")]
    assert 'return jsonify({"paywall": True, "error": "Premium required", "available": False}), 403' in impact
    offseason = BREAKOUT_BP[BREAKOUT_BP.index("def api_offseason_breakout_candidates"):]
    assert 'return jsonify({"paywall": True, "error": "Premium required"}), 403' in offseason
    assert "Breakout candidates are now available to all users" not in BREAKOUT_BP


def test_in_season_front_office_is_premium_gated():
    dash = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(encoding="utf-8")
    assert "get_team_gm_memo" not in dash
    assert "gm_memo_html" not in dash
    assert 'id="generateGmMemoBtn"' in dash
    assert "Generate Report" in dash
    # Result stays empty until the user clicks Generate Report.
    assert 'id="gm-memo-result" style="display:none;"' in dash
    gm_api = APP_PY[APP_PY.index("def api_gm_memo"):APP_PY.index("def api_power_rankings")]
    assert 'return jsonify({"paywall": True, "error": "Premium required"}), 403' in gm_api


def test_trade_suggestions_hides_build_around_without_pro():
    """Free users on the Trade Hub should only see the upgrade CTA, not the
    locked hub tabs underneath it."""
    calc = (ROOT / "dashboard_services" / "pages" / "trade_calculator_page.py").read_text(encoding="utf-8")
    assert 'id="otcSuggProContent"' in calc
    assert 'sugg_pro_display = "" if has_premium else "display:none;"' in calc
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert 'root.querySelector("#otcSuggProContent")' in js
    assert 'content.style.display = hasPremium ? "" : "none"' in js

    from dashboard_services.pages.trade_calculator_page import build_trade_calculator_body

    free = build_trade_calculator_body(None, 2026, has_premium=False)
    pro = build_trade_calculator_body(None, 2026, has_premium=True)

    def style_for(html, el_id):
        match = re.search(rf'id="{el_id}"[^>]*style="([^"]*)"', html)
        assert match, f"{el_id} missing from rendered calculator"
        return match.group(1)

    assert "display:none" in style_for(free, "otcSuggProContent")
    assert "display:none" not in style_for(pro, "otcSuggProContent")
    assert "display:none" not in style_for(free, "otcSuggPaywall")
    assert "display:none" in style_for(pro, "otcSuggPaywall")
    assert 'id="otcSubtabSuggestions"' in free
    assert 'id="otcSubtabTargets"' in free
    assert 'id="otcSubtabMarket"' in free
    assert 'id="otcSubtabSaved"' in free
    # No market-intel markup leaks to non-PRO (endpoints 403 too).
    assert "tiGrid" not in free


def test_player_insights_targets_tab_shows_upgrade_state_like_breakouts():
    """Targets should switch like Breakouts: clickable tab, in-panel upgrade
    empty state, no lock-on-tab that blocks the click and pops a modal."""
    calc = (ROOT / "dashboard_services" / "pages" / "trade_calculator_page.py").read_text(encoding="utf-8")
    assert 'data-tab="targets">Targets</button>' in calc
    assert "targetsLockIcon" not in calc
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert 'if (tab === "targets" && !hasPremium)' not in js
    assert "Upgrade to see players to pursue based on your roster gaps." in js
    assert "Upgrade to see offseason breakout candidates for your roster." in js


def test_draft_room_nav_does_not_claim_sleeper_live_only():
    assert "nav-capability-note'>Sleeper live" not in APP_PY
    assert '("Draft Room", "/draft", "draft")' in APP_PY
    assert '("Draft Room", "tool_pages.page_draft_room", "draft", False)' in APP_PY


def test_player_page_yahoo_is_live_not_soon():
    pp = (ROOT / "static" / "player_page.js").read_text(encoding="utf-8")
    assert "pp-plat-soon" not in pp
    assert "data-platform='yahoo'>Yahoo</button>" in pp
    assert "Connect Yahoo" in pp
    assert "data-platform='mfl'>MFL</button>" in pp
    assert "data-platform='fleaflicker'>Fleaflicker</button>" in pp
    assert "/api/link/mfl/preview" in pp
    assert "/api/link/fleaflicker/preview" in pp


def test_features_md_does_not_call_yahoo_soon_or_mfl_public_only():
    features = (ROOT / "FEATURES.md").read_text(encoding="utf-8")
    assert "shown as Soon" not in features
    assert "public leagues only" not in features
    assert "ESPN football does not expose future draft picks" in features
    assert "Custom Cheat Sheet board" in features


def test_features_md_matches_current_ui_placement():
    """Keep FEATURES.md honest about tabs, PRO gates, and platform coverage."""
    features = (ROOT / "FEATURES.md").read_text(encoding="utf-8")
    # Weekly hub tabs (not Power Rankings / SOS)
    assert "**Matchups**" in features
    assert "**Scorers**" in features
    assert "**Scout**" in features
    assert "**Lineup**" in features
    assert "Power Rankings** — Weekly power ranking" not in features
    assert "Strength of Schedule (SOS)** — Schedule difficulty" not in features
    # Teams sidebar tabs
    assert "Value (Beat the Market)" in features
    assert "Roster Intel" in features
    assert "Schedule (SOS)" in features
    assert "Draft Grades** — Grades every rookie draft pick" not in features
    # Standings hosts Power Rankings + Playoff Odds Outlook
    assert "Power Rankings" in features
    assert "Outlook" in features
    assert "no separate Commissioner nav item" in features
    # PRO / generate honesty
    assert "never auto-served on page load" in features
    assert "**AI trade analysis (PRO)**" in features
    assert "**Deep Dive (PRO)**" in features
    assert "Trend Scout (PRO)" in features
    # Platforms
    assert "Sleeper, ESPN, or Yahoo" in features
    assert "Sleeper, Yahoo, and ESPN" in features
    assert "Fleaflicker" in features
    assert "public or private email/token" in features
    # Streaming lives on Waivers
    assert "Streaming this week" in features
    assert "lives on the Waivers page" in features
    # Playoff Impact dynasty-only future outlook
    assert "Future Outlook" in features
    assert "stripped for redraft" in features
    # Advanced Metrics documented
    assert "**Advanced Metrics**" in features
    # No stale Sleeper-only live-sync claims
    assert "live Sleeper draft sync" not in features
    assert "connect to a live Sleeper or ESPN draft" not in features
    assert "a Sleeper in-draft overlay" not in features


def test_app_js_has_no_league_bulletins_client():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "initLeagueBulletins" not in js
    assert "leagueBulletinsContainer" not in js
    assert ".bulletins-list" not in js
    assert "No league bulletins yet" not in js


def test_draft_room_loads_custom_board_overrides():
    assert "applyCustomBoardOverrides" in DRAFT_JS
    assert "loadCustomBoardOverrides" in DRAFT_JS
    assert "/api/draft-board/overrides" in DRAFT_JS
    core = (ROOT / "static" / "draft_board_core.js").read_text(encoding="utf-8")
    assert "function applyCustomBoardOverrides" in core
    assert "applyCustomBoardOverrides: applyCustomBoardOverrides" in core


def test_lineup_lock_push_has_no_em_dash():
    push = (ROOT / "utils" / "push_notifications.py").read_text(encoding="utf-8")
    hint = (ROOT / "routes" / "league_meta_bp.py").read_text(encoding="utf-8")
    assert "kicks off soon —" not in push
    assert "kicks off soon —" not in hint
    assert "lock soon —" not in push
    assert "lock soon —" not in hint
    # Per-day lineup-lock copy (Thu/Sun/Mon).
    assert "players lock soon." in push
    assert "games kick off soon." in push
    assert "kicks off soon." in hint


def test_teams_page_hides_cap_row_without_a_pick_feed():
    teams = (ROOT / "dashboard_services" / "pages" / "teams_page.py").read_text(encoding="utf-8")
    # Per-mode guard inside _build_mode_assets: CAP shows only in dynasty
    # mode and only when a pick feed exists.
    assert "if not is_redraft_m and ctx.get(\"draft_capital_available\", True):" in teams


def test_public_pages_opt_into_lite_js():
    public = (ROOT / "routes" / "public_bp.py").read_text(encoding="utf-8")
    assert "lite_js=True" in public


def test_league_compare_opts_into_lite_js():
    seo = (ROOT / "routes" / "seo_pages_bp.py").read_text(encoding="utf-8")
    compare = seo[seo.index("def page_compare"):seo.index("def _rankings_page")]
    assert "lite_js=True" in compare
    assert compare.count("lite_js=True") >= 2


def test_league_bulletins_are_off_for_all_platforms():
    bulletins = APP_PY[APP_PY.index("def api_league_bulletins"):]
    next_route = bulletins.find("@app.route", 1)
    if next_route != -1:
        bulletins = bulletins[:next_route]
    assert '{"bulletins": [], "unavailable": True}' in bulletins
    assert "api.sleeper.app" not in bulletins
    dash = (ROOT / "dashboard_services" / "pages" / "dashboard_page.py").read_text(encoding="utf-8")
    assert 'id="leagueBulletinsContainer"' not in dash
    assert "League Bulletins" not in dash


def test_trade_targets_returns_top_chips():
    # Targets tab chips: the viewer's most valuable players for one-tap
    # build-around. Ranked by model value, QB/RB/WR/TE only, top 6.
    body = APP_PY[APP_PY.index("def api_trade_targets"):]
    next_route = body.find("@app.route", 1)
    if next_route != -1:
        body = body[:next_route]
    assert "top_chips = sorted(" in body
    assert '"top_chips": top_chips' in body
    assert ")[:6]" in body


def test_targets_tab_has_top_chips_strip():
    assert 'id="otcTopChipsWrap"' in TRADE_PAGE
    assert 'id="otcTopChips"' in TRADE_PAGE
    assert "Your top trade chips" in TRADE_PAGE
    assert "Tap to search this player" in TRADE_PAGE
    # Rendered + wired in the hub JS: untouchables filtered, chip tap runs
    # the same search as the player dropdown. The strip collapses once a
    # player is picked and returns when the search box is cleared.
    assert "function _renderTopChips(chips)" in APP_JS
    assert "function _setTopChipsCollapsed(collapsed)" in APP_JS
    assert "_untouchableIds.has(String(c.player_id))" in APP_JS
    assert 'runSearchForCurrent(chip.dataset.id, chip.dataset.name)' in APP_JS
    assert "_setTopChipsCollapsed(true)" in APP_JS
    assert "_setTopChipsCollapsed(false)" in APP_JS
    # Empty state (Option C) renders when no player is searched
    assert "function _renderEmptyState(data)" in APP_JS
    assert 'id="otcEmptyState"' in TRADE_PAGE


def test_strategy_cards_are_decluttered():
    # The fit eyebrow ("From their WR surplus") duplicated the first sentence
    # of the Why-this line, so it was removed from the card template. The
    # accept % now folds into the value-grade pill instead of a second pill.
    body = APP_JS[APP_JS.index("function _renderStrategyCards"):]
    end = body.find("})();")
    body = body[:end] if end != -1 else body
    assert "otc-rt-fit" not in body
    assert "acptHtml" not in body
    assert "&nbsp;&middot;&nbsp;${acpt}% accept" in body
    # Pill order is grade, win delta, playoff delta. The delta slots are
    # wpdOut/podOut since progressive loading: they carry wpdHtml/podHtml
    # once the group's sim lands, a shimmer while pending, retry on error.
    assert "${gradeHtml}${wpdOut}${podOut}" in body
    assert "let wpdOut = wpdHtml, podOut = podHtml;" in body


def test_why_this_label_stacks_above_text():
    assert "flex-direction:column" in TRADE_PAGE.split(".th-why {{")[1].split("}}")[0]
