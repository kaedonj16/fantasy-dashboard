import logging
from html import escape as _esc
from typing import Optional

logger = logging.getLogger(__name__)

# AdSense Tier 3: public-only editorial for the guest trade calculator.
# Rendered only when build_trade_calculator_body is called with
# include_public_editorial=True (the public /trade route). League-scoped
# pages never pass the flag and render exactly as before. No em dashes.
TRADE_PUBLIC_EDITORIAL_HTML = """
    <div data-tier3="trade-editorial" style="background:var(--card);border:1px solid var(--border);border-radius:14px;margin-top:18px;padding:22px 24px;">
      <h2 style="font-size:15px;font-weight:700;margin:0 0 12px;">How the calculator grades fairness, and when fair is still wrong</h2>
      <p style="font-size:13px;color:var(--text-muted);margin:0 0 12px;line-height:1.65;">
        The calculator grades a deal the way the market would price it. Every player
        and pick on both sides carries the same dynasty value used on the
        <a href="/dynasty-trade-value-chart">trade value chart</a>, the totals are
        compared, and the verdict describes the gap: close enough to call fair, or
        tilted toward one side. Fair does not mean identical. Small gaps are noise,
        because values are estimates and they move daily as the market moves. Treat a near even
        grade as a tie that your roster gets to break, and treat a large gap as a
        demand for a reason: if you cannot name why you are paying it, the grade is
        probably right.
      </p>
      <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.65;">
        A fair trade can still be the wrong trade. Consolidating two good players
        into one star loses raw value on paper and wins starting lineups in practice,
        because only one of them could start for you anyway. Unpacking a star into
        younger pieces grades light for a rebuilder and is still correct when the
        star will age out before the team is ready. Picks carry their own trap: a
        future first is priced as a mid first because nobody knows where it lands,
        and its value is an option on a player who does not exist yet. Set the format
        toggles to your league first: Superflex, league size, scoring and TE premium
        all move the verdict. Then use the
        <a href="/guides/evaluating-a-trade">trade evaluation guide</a> to judge the
        fit the numbers cannot see.
      </p>
    </div>
"""

SUPPORTED_LEAGUE_SIZES = [8, 10, 12, 14]

SUPPORTED_SCORING_FORMATS = [("ppr", "PPR"), ("half", "Half"), ("std", "STD")]


def build_trade_calculator_body(
        league_id: Optional[str],
        season: Optional[int],
        num_teams: Optional[int] = None,
        scoring_format: Optional[str] = None,
        viewer_roster_id: Optional[str] = None,
        has_premium: bool = False,
        is_superflex: bool = False,
        platform: Optional[str] = None,
        te_premium: float = 0.0,
        seo_footer: str = "",
        scoring_type: Optional[str] = None,
        include_public_editorial: bool = False,
) -> str:
    league_val = league_id or ""
    season_val = season if season is not None else ""
    viewer_roster_val = viewer_roster_id or ""
    is_guest = not league_id
    platform_val = platform or "sleeper"

    # Trade count is server-rendered from the shared 1h cache behind
    # /api/trade-count (routes.misc_api_bp.get_trade_count_total), so the
    # subtitle and tooltip carry the real number in the HTML itself. The
    # client lazy-fill still refreshes both spans after load, but the
    # copy no longer depends on it: on the league trade page that fill
    # could silently never run and left the subtitle on a literal "…"
    # forever. When the count is unavailable, the subtitle drops the
    # number entirely rather than printing an invented one.
    try:
        from routes.misc_api_bp import get_trade_count_total

        _trade_total = get_trade_count_total()
    except Exception:
        _trade_total = None
    if _trade_total:
        trade_count = f"{int(_trade_total):,}"
        subtitle_count_html = (
            f'<span data-trade-count>{trade_count}</span> '
        )
    else:
        trade_count = "hundreds of thousands of"
        subtitle_count_html = ""

    # Clamp logged-in league size to nearest supported value
    if num_teams and not is_guest:
        closest = min(SUPPORTED_LEAGUE_SIZES, key=lambda s: abs(s - int(num_teams)))
        num_teams_val = closest
    else:
        num_teams_val = 10  # default for guest

    # Scoring format: use league value when logged in, default PPR for guests
    scoring_format_val = (scoring_format or "ppr").strip().lower()
    if scoring_format_val not in {s for s, _ in SUPPORTED_SCORING_FORMATS}:
        scoring_format_val = "ppr"

    # Create dynamic URLs based on login status
    if is_guest:
        breakouts_url = "#"
        breakouts_link_text = "Sign in to see more →"
        breakouts_link_class = "otc-view-all-link otc-guest-link"
        players_url = "/players"
    else:
        breakouts_url = f"/{platform_val}/{season_val}/{league_val}/breakouts"
        breakouts_link_text = "View All →"
        breakouts_link_class = "otc-view-all-link"
        players_url = f"/{platform_val}/{season_val}/{league_val}/players"

    # Breakouts header: for logged-in users the section title itself is the link
    # to the breakouts page (no redundant "View All" button). Guests instead get
    # a distinct sign-in prompt, so keep the plain title + that CTA for them.
    if is_guest:
        breakouts_header_html = (
            '<div style="display:flex;justify-content:space-between;align-items:center;">'
            '<div class="otc-mini-section-title">Breakouts</div>'
            f'<a href="{breakouts_url}" class="{breakouts_link_class}">{breakouts_link_text}</a>'
            '</div>'
        )
    else:
        breakouts_header_html = (
            f'<a href="{breakouts_url}" class="otc-mini-section-title otc-mini-section-title-link">'
            'Breakouts <span class="otc-title-arrow" aria-hidden="true">&rarr;</span></a>'
        )

    # ----------------------------------------------------------------
    # Pre-compute all conditional HTML blocks outside the f-string
    # to avoid nested triple-quote SyntaxErrors
    # ----------------------------------------------------------------

    # Show owner tags for all users (updated by viewer side selection)
    side_a_owner_tag = '<div class="otc-team-owner-tag" id="sideAOwnerTag">Your side</div>'
    side_b_owner_tag = '<div class="otc-team-owner-tag otc-team-owner-tag-muted" id="sideBOwnerTag">Other side</div>'

    analyze_btn_disabled = 'disabled' if is_guest else ''
    analyze_btn_label = 'Connect League to Analyze' if is_guest else 'Analyze Trade'

    # Team dropdown removed per Kaedon (redundant - viewer team known from context).
    team_select_block = '' 

    # Roster filter (logged-in only): restrict each side to that team's players.
    # Side A locks to the viewer's team; Side B is chosen here or auto-binds to the
    # first player added. The toggle lets the user fall back to free global search.
    # Roster-filter toggle - sits inline with the other top controls.
    restrict_toggle_block = '' if is_guest else """
                <label class="otc-restrict-toggle" title="Limit each side's search to that team's roster">
                  <input type="checkbox" id="restrictRosterToggle" checked>
                  <span>Roster filter</span>
                </label>
    """
    # Opponent picker rendered inline as the team-name part of the Team 2 title.
    # Hidden until the roster filter activates (JS toggles it); default option reads
    # "Team 2" so the heading reads "Team 2 gets…" until a team is chosen/bound.
    side_b_team_block = '' if is_guest else """<select id="sideBTeamSelect" class="otc-team-select-dropdown otc-inline-team-select" style="display:none;"><option value="">Team 2</option></select>"""

    ai_empty_title = 'Sign In for AI Analysis' if is_guest else 'Waiting on a deal'
    ai_empty_sub = (
        'Connect your league to get personalized trade analysis powered by AI.'
        if is_guest else
        'Once both sides have assets, this panel can explain whether the trade fits your team build.'
    )

    # Sample trade for guests: the worked example named on the page is
    # pre-loaded automatically (guest trust, 2026-12-14) so a visitor
    # sees a verdict instantly instead of an empty calculator and a
    # button. The button stays as the manual path if the auto-load
    # cannot run (slow player pool, JS partially blocked).
    sample_trade_block = """
                <div class="otc-guest-settings-note" style="margin-top:10px;text-align:center;font-size:12px;color:var(--text-muted);">
                  Guest values use Dynasty &middot; Full PPR &middot; 1QB &middot; 12-team &middot; TE standard by default.
                  Use the settings gear above to switch to Superflex, change scoring, league size, or TE premium.
                </div>
                <div id="sampleTradeWrap" style="margin-top:10px;text-align:center;">
                  <button type="button" id="sampleTradeBtn" onclick="window._loadSampleTrade && window._loadSampleTrade()"
                    style="padding:8px 18px;border-radius:8px;border:1px solid var(--accent);
                           background:var(--accent);color:#fff;font-size:13px;font-weight:700;cursor:pointer;">
                    Try a sample trade
                  </button>
                  <div style="font-size:11px;color:var(--text-muted);margin-top:6px;">
                    Ja'Marr Chase for Ashton Jeanty + 2027 1st
                  </div>
                </div>
                <script>
                (function () {
                  // Never overwrite a trade the visitor already built:
                  // a shared-link trade in the URL or a saved calculator
                  // state in localStorage wins over the sample.
                  try {
                    var q = new URLSearchParams(window.location.search);
                    if (q.get('a') || q.get('b')) return;
                    for (var i = 0; i < localStorage.length; i++) {
                      var k = localStorage.key(i);
                      if (k && k.indexOf('tradeCalc_') === 0) {
                        var saved = JSON.parse(localStorage.getItem(k) || '{}');
                        if ((saved.sideAPlayers || []).length ||
                            (saved.sideBPlayers || []).length ||
                            (saved.sideAPicks || []).length ||
                            (saved.sideBPicks || []).length) return;
                      }
                    }
                  } catch (e) {}
                  var tries = 0;
                  var timer = setInterval(function () {
                    tries++;
                    var btn = document.getElementById('sampleTradeBtn');
                    if (!btn) { clearInterval(timer); return; }
                    if (window._loadSampleTrade) {
                      window._loadSampleTrade();
                      if (!document.getElementById('sampleTradeBtn')) {
                        clearInterval(timer);
                      }
                    }
                    if (tries >= 20) clearInterval(timer);
                  }, 700);
                })();
                </script>""" if is_guest else ""

    is_guest_str = 'true' if is_guest else 'false'
    has_premium_str = 'true' if has_premium else 'false'
    # Non-PRO users only see the Trade Hub paywall CTA -- hide the hub tabs.
    sugg_paywall_display = "display:none;" if has_premium else ""
    sugg_pro_display = "" if has_premium else "display:none;"

    # Trade Hub: Market Intel tab embeds the Trade Intelligence UI. Rendered
    # server-side only for PRO (the endpoints 403 for non-PRO anyway); the
    # script self-loads when the tab opens.
    try:
        from dashboard_services.pages.trade_intel_page import build_trade_intel_body
        _hub_season = season if season else 2026
        _hub_num_teams = int(num_teams_val or 10)
        market_intel_html = build_trade_intel_body(
            platform=platform_val,
            season=int(_hub_season),
            league_id=league_val or None,
            has_premium=has_premium,
            league_type="sf" if is_superflex else "1qb",
            league_size=_hub_num_teams,
            embedded=True,
        ) if has_premium else ""
    except Exception:
        logger.warning("trade hub: market intel embed failed", exc_info=True)
        market_intel_html = ""

    # League type toggle: checkbox with 1QB and SF labels
    sf_checked = ' checked' if is_superflex else ''
    league_type_block = f"""
              <div class="otc-ctrl-group" id="leagueTypeControl">
                <span class="otc-toggle-label">1QB</span>
                <label class="otc-pill-switch">
                  <input type="checkbox" id="leagueTypeToggle"{sf_checked}>
                  <span class="otc-pill-track"></span>
                </label>
                <span class="otc-toggle-label">SF</span>
              </div>"""

    # League size dropdown: always shown
    size_options = ""
    for s in SUPPORTED_LEAGUE_SIZES:
        selected = 'selected' if s == num_teams_val else ''
        size_options += f'<option value="{s}" {selected}>{s}-team</option>\n'
    league_size_block = f"""
              <div class="otc-ctrl-group otc-toggle-divider" id="leagueSizeControl">
                <select class="otc-ctrl-select" id="leagueSizeSelect" name="leagueSize">
                  {size_options}
                </select>
              </div>"""

    # Scoring format dropdown: always shown
    fmt_options = ""
    for val, label in SUPPORTED_SCORING_FORMATS:
        selected = 'selected' if val == scoring_format_val else ''
        fmt_options += f'<option value="{val}" {selected}>{label}</option>\n'
    scoring_format_block = f"""
              <div class="otc-ctrl-group" id="scoringFormatControl">
                <select class="otc-ctrl-select" id="scoringFormatSelect" name="scoringFormat" style="width: 60px;">
                  {fmt_options}
                </select>
              </div>"""

    # Scoring type dropdown: Dynasty (default) vs Redraft. When the league is a
    # Sleeper redraft/keeper league, pre-select redraft so the analyst sees the
    # right format instead of dynasty pick-based counters.
    scoring_type_val = (scoring_type or "dynasty").strip().lower()
    if scoring_type_val not in ("dynasty", "redraft"):
        scoring_type_val = "dynasty"
    if is_guest:
        ai_sub_text = (
            "AI-powered trade analysis for this season"
            if scoring_type_val == "redraft"
            else "AI-powered trade analysis for dynasty leagues"
        )
    elif scoring_type_val == "redraft":
        ai_sub_text = "Personalized to your playoff standing and roster"
    else:
        ai_sub_text = "Personalized to your team direction and roster lens"
    _st_dyn = " selected" if scoring_type_val == "dynasty" else ""
    _st_rd = " selected" if scoring_type_val == "redraft" else ""
    scoring_type_block = f"""
              <div class="otc-ctrl-group otc-toggle-divider" id="scoringTypeControl">
                <select class="otc-ctrl-select" id="scoringTypeSelect" name="scoringType">
                  <option value="dynasty"{_st_dyn}>Dynasty</option>
                  <option value="redraft"{_st_rd}>Redraft</option>
                </select>
              </div>"""

    # TE premium dropdown: scales tight-end values when leagues award bonus TE points.
    # Defaults to the league's actual setting (Sleeper bonus_rec_te) when known, snapped
    # to the nearest supported option, so TE-premium leagues are applied automatically.
    try:
        _tep_raw = float(te_premium or 0)
    except (TypeError, ValueError):
        _tep_raw = 0.0
    _tep_val = 1.0 if _tep_raw >= 0.75 else 0.5 if _tep_raw >= 0.25 else 0.0
    def _tep_sel(v: float) -> str:
        return " selected" if abs(_tep_val - v) < 1e-9 else ""
    te_premium_block = f"""
              <div class="otc-ctrl-group" id="tePremiumControl">
                <select class="otc-ctrl-select" id="tePremiumSelect" name="tePremium" style="width: 78px;">
                  <option value="0"{_tep_sel(0.0)}>TE Std</option>
                  <option value="0.5"{_tep_sel(0.5)}>TE +0.5</option>
                  <option value="1"{_tep_sel(1.0)}>TE +1.0</option>
                </select>
              </div>"""

    # Roster filter lives inside the settings dropdown (when not a guest),
    # separated from the value controls by a divider.
    restrict_field = (
        f"""<div class="otc-settings-field otc-settings-field-divider">{restrict_toggle_block}</div>"""
        if restrict_toggle_block else ""
    )

    # Settings dropdown groups the less-frequently-changed controls so the toolbar
    # only surfaces Scoring Type (Dynasty/Redraft) and Scoring Format inline.
    settings_dropdown_block = f"""
              <div class="otc-settings-menu" id="otcSettingsMenu">
                <button type="button" class="otc-settings-toggle-btn" id="otcSettingsBtn"
                        aria-haspopup="true" aria-expanded="false" aria-label="Settings" title="Settings">
                  <svg class="otc-settings-gear" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="vertical-align:-2px;"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>
                </button>
                <div class="otc-settings-dropdown" id="otcSettingsDropdown" style="display:none;">
                  <div class="otc-settings-dropdown-header">League Settings</div>
                  <div class="otc-settings-field" id="otcSideSlot">
                    <span class="otc-settings-field-label">Trade side</span>
                  </div>
                  <div class="otc-settings-grid2 otc-mobile-only-slots" id="otcMobileControlSlots">
                    <div class="otc-settings-field" id="otcFormatSlot">
                      <span class="otc-settings-field-label">Format</span>
                    </div>
                    <div class="otc-settings-field" id="otcScoringSlot">
                      <span class="otc-settings-field-label">Scoring</span>
                    </div>
                  </div>
                  <div class="otc-settings-grid2">
                    <div class="otc-settings-field">
                      <span class="otc-settings-field-label">League Size</span>
                      {league_size_block}
                    </div>
                    <div class="otc-settings-field">
                      <span class="otc-settings-field-label">TE Premium</span>
                      {te_premium_block}
                    </div>
                  </div>
                  <div class="otc-settings-field">
                    <span class="otc-settings-field-label">League Format</span>
                    {league_type_block}
                  </div>
                  {restrict_field}
                </div>
              </div>"""

    league_type_js = repr("sf" if is_superflex else "1qb")
    scoring_type_js = repr(scoring_type_val)
    return f"""
    <script>var _leagueType = {league_type_js}; var _leagueSize = {num_teams_val}; var _scoringType = {scoring_type_js};</script>
    <div class="otc-layout">
      <main class="otc-main">
        <input type="hidden" id="leagueIdInput" value="{_esc(str(league_val))}">
        <input type="hidden" id="seasonInput" value="{_esc(str(season_val))}">
        <input type="hidden" id="platformInput" value="{_esc(str(platform_val))}">
        <input type="hidden" id="leagueScoringTypeInput" value="{_esc(str(scoring_type_val))}">
        <input type="hidden" id="viewerRosterIdInput" value="{_esc(str(viewer_roster_val))}">
        <input type="hidden" id="viewerSideInput" value="a">
        <input type="hidden" id="isGuestMode" value="{is_guest_str}">
        <input type="hidden" id="otcHasPremium" value="{has_premium_str}">

        <div class="otc-shell">
          <div class="otc-main-tabs" data-br-slide-tabs>
            <button class="otc-main-tab is-active" data-tab="calculator">Calculator</button>
            <button class="otc-main-tab" data-tab="suggestions">
              Trade Hub <span class="nav-pro-badge">PRO</span>
            </button>
            <!-- Insights tab only shows on mobile (CSS): it surfaces the Player
                 Insights sidebar as a peer tab so the calc reads like other tabbed
                 pages. On desktop the sidebar stays put and this button is hidden. -->
            <button class="otc-main-tab otc-tab-insights" data-tab="insights">Insights</button>
          </div>

          <div id="otcCalcTab">
          <div class="otc-page-head">
            <div class="otc-page-title-wrap">
              <div style="display: flex; align-items: center; gap: 8px;">
                <h1 class="otc-page-title">Trade Calculator</h1>
                <div class="otc-info-tooltip-wrapper">
                  <button type="button" class="otc-info-btn" id="otcInfoBtn">ⓘ</button>
                  <div class="otc-info-tooltip" id="otcInfoTooltip" style="display:none;">
                    <div class="otc-info-tooltip-header">BR Value Model</div>
                    <div class="otc-info-tooltip-body">
                      <p>Player values are built directly from real dynasty trades, capturing how the market prices players and picks in actual deals.</p>
                      <p>We translate over <strong id="tradeCount">{trade_count}</strong> trade relationships into a unified value scale, then layer in production, age trajectory, and role stability to sharpen the signal.</p>
                    </div>
                  </div>
                </div>
              </div>
              <div class="otc-page-subtitle" style="font-size:13px;color:var(--text-muted);margin-top:2px;">Values calibrated from {subtitle_count_html}real Sleeper trades</div>
              <div class="otc-context-line" id="otcContextLine"></div>
            </div>
            <div class="otc-page-head-controls">
              <div class="otc-settings-row">
                <div class="otc-viewer-toggles">
                  <label class="otc-viewer-toggle">
                    <input type="radio" name="viewerSide" value="a" checked>
                    <span>Team 1</span>
                  </label>
                  <label class="otc-viewer-toggle">
                    <input type="radio" name="viewerSide" value="b">
                    <span>Team 2</span>
                  </label>
                </div>
                {scoring_type_block}
                {scoring_format_block}
                {settings_dropdown_block}
              </div>
            </div>
          </div>

          <div class="otc-builder-grid">
            <section class="otc-team-card">
              <div class="otc-team-head">
                <div class="otc-team-title-cell">
                  <h2 class="otc-team-title" id="sideATitle">Team 1 gets...</h2>
                </div>
                <div class="otc-team-head-right">
                  {side_a_owner_tag}
                </div>
              </div>

              <div class="otc-slot">
                <div class="otc-slot-empty" id="sideAEmptyState">
                  <div class="otc-slot-empty-title">Add players or picks</div>
                  <div class="otc-slot-empty-sub">
                    Search players to build the first side of the trade.
                  </div>
                </div>

                <div class="otc-search-wrap">
                  <div class="search-wrapper">
                    <span class="otc-search-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg></span>
                    <input
                      id="sideASearch"
                      class="otc-search-input"
                      type="text"
                      autocomplete="off"
                      placeholder="Start typing a player name..." />
                    <div id="sideADropdown" class="dropdown otc-search-dropdown" style="display:none;"></div>
                  </div>
                </div>

                <div class="chips" id="sideAChips"></div>
              </div>
            </section>

            <section class="otc-team-card">
              <div class="otc-team-head">
                <div class="otc-team-title-row">
                  <h2 class="otc-team-title" id="sideBTitle"><span id="sideBTeamFallback">Team 2</span>{side_b_team_block} gets...</h2>
                </div>
                <div class="otc-team-head-right">
                  {side_b_owner_tag}
                </div>
              </div>

              <div class="otc-slot">
                <div class="otc-slot-empty" id="sideBEmptyState">
                  <div class="otc-slot-empty-title">Add players or picks</div>
                  <div class="otc-slot-empty-sub">
                    Search players to build the second side of the trade.
                  </div>
                </div>

                <div class="otc-search-wrap">
                  <div class="search-wrapper">
                    <span class="otc-search-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg></span>
                    <input
                      id="sideBSearch"
                      class="otc-search-input"
                      type="text"
                      autocomplete="off"
                      placeholder="Start typing a player name..." />
                    <div id="sideBDropdown" class="dropdown otc-search-dropdown" style="display:none;"></div>
                  </div>
                </div>

                <div class="chips" id="sideBChips"></div>
              </div>
            </section>
          </div>

          <div id="tradeUnvaluedStrip" class="otc-unvalued-strip" style="display:none;" role="note"></div>

          <!-- Phone flow (CSS shows it only at phone widths): the relocation
               script at the end of this page moves Analyze, the summary's
               balance section, and Share into these slots so the builder
               closes with its actions; the Clear button is static here and
               calls the page's own window._clearTrade reset path. -->
          <div class="otc-mobile-flow" id="otcMobileFlow">
            <div class="otc-mobile-analyze" id="otcMobileAnalyze"></div>
            <div class="otc-mobile-balance" id="otcMobileBalance"></div>
            <div class="otc-mobile-pair" id="otcMobilePair">
              <button type="button" class="otc-mobile-clear-btn" id="otcMobileClearBtn">Clear Calculator</button>
            </div>
          </div>

          <div class="otc-lower-grid otc-lower-grid--top2">
            <section class="otc-summary-card">
              <div class="otc-summary-head">
                <div>
                  <h2 class="otc-summary-title">Trade Summary</h2>
                  <div class="otc-summary-sub">Live balance as you add assets</div>
                </div>
                <div class="otc-summary-actions">
                  {team_select_block}
                  <button type="button" id="clearTradeBtn" class="otc-clear-btn" {analyze_btn_disabled}>{analyze_btn_label}</button>
                  <button type="button" id="shareTradeBtn" class="otc-share-btn" title="Copy shareable link">
                    <svg class="otc-share-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                      <circle cx="18" cy="5" r="3"></circle>
                      <circle cx="6" cy="12" r="3"></circle>
                      <circle cx="18" cy="19" r="3"></circle>
                      <line x1="8.59" y1="13.51" x2="15.42" y2="17.49"></line>
                      <line x1="15.41" y1="6.51" x2="8.59" y2="10.49"></line>
                    </svg>
                    <span class="otc-share-label">Share Trade</span>
                  </button>
                </div>
              </div>

              <div class="otc-summary-stats">
                <div class="otc-stat-box">
                  <div class="otc-stat-label">Team 1 Receives</div>
                  <div class="otc-stat-value" id="sideATotal">0.0</div>
                </div>
                <div class="otc-stat-box otc-stat-box-highlight">
                  <div class="otc-stat-label">Difference</div>
                  <div class="otc-stat-value" id="tradeDiff">0.0</div>
                </div>
                <div class="otc-stat-box">
                  <div class="otc-stat-label">Team 2 Receives</div>
                  <div class="otc-stat-value" id="sideBTotal">0.0</div>
                </div>
              </div>

              <div id="tradeFitTile" class="otc-fit" style="display:none;">
                <div class="otc-fit-score-block">
                  <span class="otc-stat-label">Trade Fit</span>
                  <span class="otc-fit-score"><span id="tradeFitScore">-</span><span class="otc-fit-max">/10</span></span>
                </div>
                <div class="otc-fit-grid" id="tradeFitGrid"></div>
              </div>

              <div class="otc-balance-wrap">
                <div class="otc-balance-bar">
                  <div class="otc-balance-fair" title="Fair range"></div>
                  <div class="trade-bar-indicator" id="tradeBarIndicator"></div>
                </div>
                <div class="otc-balance-labels">
                  <span>Team 1 favored</span>
                  <span class="otc-balance-fair-label">Fair range</span>
                  <span>Team 2 favored</span>
                </div>
              </div>

              <div class="otc-verdict-shell">
                <div class="otc-verdict-row">
                  <div id="tradeVerdict" class="otc-verdict">
                    Add players to both sides to see the trade balance.
                  </div>
                  <span id="tradeAcceptChip" class="otc-accept-chip" style="display:none;"></span>
                </div>
                {sample_trade_block}
                <div id="tradeScarcityNotes" style="display:none;"></div>
                <div id="errorBox" class="error" style="display:none;"></div>
              </div>
            </section>

            <section id="playoffImpactSection" class="otc-pi-card">
              <div class="otc-pi-head">
                <div>
                  <h2 class="otc-pi-title">Playoff Impact</h2>
                  <div class="otc-pi-sub">How this trade affects your playoff odds</div>
                </div>
                <div class="pi-info-wrap">
                  <button type="button" class="pi-info-btn" aria-label="Metric explanations">&#9432;</button>
                  <div class="pi-tooltip">
                    <div class="pi-tooltip-title">What each stat means</div>
                    <div class="pi-tooltip-row"><strong>Playoff Odds</strong> Monte Carlo sim. % of seasons your roster makes the playoffs.</div>
                    <div class="pi-tooltip-row"><strong>Proj. Wins</strong> Expected regular-season win total based on your projected PPG.</div>
                    <div class="pi-tooltip-row"><strong>Proj. PPG</strong> Projected points per game using your starters after the swap.</div>
                    {"" if scoring_type_val == "redraft" else '''<div class="pi-tooltip-row"><strong>Top-3 Pick</strong> Odds of finishing bottom-3 and landing a top-3 rookie pick.</div>
                    <div class="pi-tooltip-row"><strong>Roster Age</strong> Value-weighted avg age of your whole roster before vs after the swap.</div>
                    <div class="pi-tooltip-row"><strong>Prime Yrs Left</strong> Value-weighted avg of seasons until age 30 for the traded players. Higher is more prime years ahead.</div>'''}
                  </div>
                </div>
              </div>
              <div id="playoffImpactBody" class="otc-pi-body"></div>
            </section>

            <section class="otc-ai-card otc-ai-card--fullrow" id="tradeAiPanel">
              <div class="otc-ai-head">
                <div>
                  <h2 class="otc-ai-title">BR Trade Analyst</h2>
                  <div class="otc-ai-sub">{ai_sub_text}</div>
                </div>
                <div id="aiVerdictSlot" class="otc-ai-verdict-slot"></div>
              </div>

              <div id="tradeAiBody" class="otc-ai-body">
                <div class="otc-ai-empty" id="aiLoadingState" style="display:none;">
                  <div class="otc-ai-empty-title">Analyzing Trade...</div>
                  <div class="otc-ai-empty-sub">
                    <div class="loading-spinner" style="margin: 10px auto; width: 30px; height: 30px; border: 3px solid var(--border); border-radius: 50%; border-top-color: var(--accent); animation: spin 1s linear infinite; border-right-color: transparent;"></div>
                  </div>
                </div>
                <div class="otc-ai-empty" id="aiEmptyState">
                  <div class="otc-ai-empty-compact">
                    <div class="otc-ai-empty-icon"><i class="fa-solid fa-scale-balanced"></i></div>
                    <div>
                      <div class="otc-ai-empty-title">{ai_empty_title}</div>
                      <div class="otc-ai-empty-sub">{ai_empty_sub}</div>
                    </div>
                  </div>
                </div>
                <div id="aiAnalysisResult" style="display:none;"></div>
              </div>
            </section>

            <section id="tradeCounterCard" class="otc-ai-card otc-ai-card--fullrow" style="display:none;">
              <div class="otc-ai-head">
                <div>
                  <h2 class="otc-ai-title">Counter</h2>
                  <div class="otc-ai-sub">The adjustment that evens this deal out</div>
                </div>
                <div class="trade-ai-verdict-frag" data-verdict="COUNTER">
                  <div class="trade-ai-verdict-badge trade-ai-verdict-badge-counter">&#8646; COUNTER</div>
                </div>
              </div>
              <div class="trade-ai-block">
                <div class="trade-ai-label">Advice</div>
                <div class="trade-ai-copy-line" id="tradeCounterText"></div>
                <button type="button" class="otc-apply-btn" id="tradeCounterApply">Apply counter</button>
                <div class="otc-counter-note" id="tradeCounterNote" style="display:none;"></div>
              </div>
            </section>
          </div>

          <div id="tradeStickyBar" class="otc-sticky-bar" style="display:none;" role="button" tabindex="0" aria-label="Go to trade summary">
            <span class="otc-sticky-value" id="tradeStickyValueA"></span>
            <span class="otc-sticky-band" aria-hidden="true">
              <span class="otc-sticky-band-fair" id="tradeStickyBandFair"></span>
              <span class="otc-sticky-band-marker" id="tradeStickyBandMarker"></span>
            </span>
            <span class="otc-sticky-value" id="tradeStickyValueB"></span>
          </div>

          <div id="similarTradesSection" style="display:none;margin-top:28px;">
            <div style="margin-bottom:14px;">
              <h3 class="stl-title">Recent Similar Trades</h3>
              <div class="stl-sub">{
                  "Sleeper redraft comps -- real trades where these players moved to opposite sides."
                  if scoring_type_val == "redraft"
                  else "Sleeper dynasty comps -- real trades where these players moved to opposite sides. A teaser of the full Trade Intel feed."
              }</div>
            </div>
            <div id="similarTradesList" class="stl-list"></div>
          </div>

          <style>
            /* ── Top-row 2-col + full-width AI row ──────────────── */
            .otc-lower-grid--top2 {{
              margin-top:16px;
              grid-template-columns: 2fr 1fr;
              align-items: stretch;
            }}
            /* Zero out margin-top on direct grid children so the grid's
               gap is the only spacing and align-items:stretch can work. */
            .otc-lower-grid--top2 > .otc-summary-card,
            .otc-lower-grid--top2 > .otc-pi-card {{ margin-top: 0; }}
            /* Mid widths: give Playoff Impact more room so its 3 stat
               columns aren't squeezed. */
            @media(max-width:1300px) {{ .otc-lower-grid--top2 {{ grid-template-columns: 3fr 2fr; }} }}
            @media(max-width:980px) {{ .otc-lower-grid--top2 {{ grid-template-columns: 1fr; }} }}
            .otc-ai-card--fullrow {{ grid-column: 1 / -1; }}

            .otc-pi-card {{
              border:1px solid var(--border);border-radius:20px;
              padding:10px 15px;background:var(--card-bg);display:flex;flex-direction:column;
              container-type:inline-size;container-name:pi;
            }}
            .otc-pi-head {{ margin-bottom:14px;display:flex;align-items:flex-start;justify-content:space-between; }}
            .otc-pi-title {{ font-size:15px;font-weight:700;margin:0 0 2px; }}
            .otc-pi-sub   {{ font-size:13px;color:var(--text-muted); }}
            .pi-info-wrap {{ position:relative;flex-shrink:0;margin-top:2px; }}
            .pi-info-btn  {{
              font-size:15px;color:var(--text-muted);opacity:.55;line-height:1;
              font-family:inherit;background:none;border:none;padding:0;
              cursor:pointer;transition:opacity .15s;user-select:none;
            }}
            .pi-info-btn:hover {{ opacity:1; }}
            .pi-tooltip {{
              display:none;position:absolute;right:0;top:calc(100% + 6px);
              width:260px;z-index:200;
              background:var(--tooltip-bg,var(--card-bg,#fff));border:1px solid var(--tooltip-border,var(--border-color));
              border-radius:var(--tooltip-radius,10px);padding:12px 14px;
              box-shadow:var(--tooltip-shadow,0 8px 24px rgba(0,0,0,.12));
            }}
            /* Transparent bridge across the gap so the hover doesn't drop when
               moving the mouse from the icon down onto the tooltip. */
            .pi-tooltip::before {{
              content:"";position:absolute;left:0;right:0;top:-8px;height:8px;
            }}
            .pi-info-wrap:hover .pi-tooltip, .pi-info-wrap:focus-within .pi-tooltip {{ display:block; }}
            .pi-tooltip-title {{
              font-size:11px;font-weight:800;text-transform:uppercase;
              letter-spacing:.06em;color:var(--text-muted);margin-bottom:8px;
            }}
            .pi-tooltip-row {{
              font-size:11px;color:var(--text);line-height:1.45;
              padding:5px 0;border-top:1px solid var(--border-color);
            }}
            .pi-tooltip-row:first-of-type {{ border-top:none; }}
            .pi-tooltip-row strong {{ color:var(--text);font-weight:700; }}
            .otc-pi-body  {{ flex:1;display:flex;flex-direction:column;justify-content:center; }}

            /* ── Playoff Impact stats ────────────────────────────── */
            .pi-grid {{
              display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;
            }}
            .pi-stat {{
              border:1px solid var(--border-color);border-radius:9px;
              padding:8px 9px;background:var(--bg-alt,rgba(0,0,0,.02));
              min-width:0;
            }}
            .pi-stat-label {{
              font-size:11px;font-weight:700;text-transform:uppercase;
              letter-spacing:.05em;color:var(--text-muted);margin-bottom:5px;
              white-space:normal;line-height:1.15;
              display:block;
            }}
            .pi-stat-values {{
              display:flex;align-items:baseline;gap:5px;min-width:0;
            }}
            .pi-stat-before {{
              font-size:11px;color:var(--text-muted);min-width:0;flex-shrink:0;
              white-space:nowrap;
            }}
            .pi-stat-arrow  {{ font-size:13px;opacity:.55;flex-shrink:0;align-self:center; }}
            .pi-stat-after  {{ font-size:18px;font-weight:800;line-height:1;flex-shrink:0;white-space:nowrap; }}
            /* Size the numbers off the CARD's own width (not the viewport) so
               they fit whether the card is full-width on mobile or a narrow
               sub-column on desktop. The viewport can't tell us the card width
               because it depends on the sidebar and the lower-grid split. */
            @container pi (max-width:360px) {{
              .pi-grid {{ gap:5px; }}
              .pi-stat {{ padding:7px 5px; }}
              .pi-stat-label {{ font-size:10px;letter-spacing:.01em; }}
              .pi-stat-before {{ font-size:10px; }}
              .pi-stat-after {{ font-size:14px; }}
              .pi-stat-arrow {{ font-size:10px; }}
              .pi-stat-values {{ gap:2px; }}
            }}
            /* Extremely narrow cards: drop the secondary "before" value and
               arrow so the headline number is never clipped. */
            @container pi (max-width:285px) {{
              .pi-stat-before, .pi-stat-arrow {{ display:none; }}
              .pi-stat-after {{ font-size:14px; }}
            }}
            .pi-delta-pill  {{ display:none; }}
            .pi-locked {{
              display:flex;flex-direction:column;align-items:center;
              text-align:center;padding:22px 16px;
              border:1px solid var(--border-color);border-radius:12px;
              background:var(--bg-alt,rgba(0,0,0,.02));
            }}
            .pi-locked-icon {{ font-size:22px;color:var(--text-muted);opacity:.5;margin-bottom:8px; }}
            .pi-locked-title {{ font-size:15px;font-weight:700;margin-bottom:4px; }}
            .pi-locked-sub   {{ font-size:13px;color:var(--text-muted);max-width:260px;line-height:1.5;margin-bottom:12px; }}
            .pi-locked-btn {{
              padding:7px 18px;border-radius:8px;border:none;cursor:pointer;font-size:13px;font-weight:600;
              background:linear-gradient(135deg,#122d4b,#2563eb);color:#fff;
            }}

            /* ── Message / empty states ──────────────────────────── */
            .pi-message {{
              display:flex;flex-direction:column;align-items:center;text-align:center;
              padding:24px 16px;gap:6px;
            }}
            .pi-message-icon  {{ font-size:22px;color:var(--text-muted);opacity:.55;margin-bottom:2px; }}
            .pi-message-title {{ font-size:13px;font-weight:700; }}
            .pi-message-sub   {{ font-size:13px;color:var(--text-muted);max-width:240px;line-height:1.5; }}
            .pi-roster-warn {{
              display:flex;align-items:flex-start;gap:6px;margin-top:8px;
              padding:7px 9px;border-radius:8px;font-size:11px;line-height:1.5;
              background:color-mix(in srgb, var(--warning) 12%, transparent);border:1px solid color-mix(in srgb, var(--warning) 30%, transparent);
            }}
            .pi-roster-warn i {{ color:var(--warning);margin-top:1px;flex-shrink:0; }}

            /* ── Verdict banner ──────────────────────────────────── */
            .pi-verdict {{
              display:flex;align-items:center;gap:9px;margin-bottom:10px;
              padding:9px 11px;border-radius:11px;border:1px solid;
            }}
            .pi-verdict-icon {{
              flex-shrink:0;width:28px;height:28px;border-radius:8px;color:#fff;
              display:flex;align-items:center;justify-content:center;font-size:13px;
            }}
            .pi-verdict-title {{ font-size:13px;font-weight:800;line-height:1.1;margin-bottom:1px; }}
            .pi-verdict-sub   {{ font-size:11px;color:var(--text-muted);line-height:1.35; }}

            /* ── Future Outlook inline row ───────────────────────── */
            .pi-outlook-row {{
              display:flex;align-items:center;justify-content:space-between;
              margin-top:8px;padding:7px 9px;
              border:1px solid var(--border-color);border-radius:9px;
              background:var(--bg-alt,rgba(0,0,0,.02));
            }}
            .pi-outlook-left {{
              display:flex;flex-direction:column;gap:2px;
            }}
            .pi-outlook-label {{
              font-size:11px;font-weight:700;text-transform:uppercase;
              letter-spacing:.05em;color:var(--text-muted);
            }}
            .pi-outlook-vals {{
              display:flex;align-items:center;gap:4px;
            }}
            .pi-outlook-before {{ font-size:11px;color:var(--text-muted); }}
            .pi-outlook-after  {{ font-size:15px;font-weight:800; }}
            .pi-section-label {{
              font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;
              color:var(--text-muted);margin:10px 0 5px;
              display:flex;align-items:center;gap:7px;
            }}
            .pi-section-label::after {{
              content:"";flex:1;height:1px;background:var(--border-color);opacity:.6;
            }}
            .pi-chip-row {{ display:flex;flex-wrap:wrap;gap:5px;margin-top:7px; }}
            .pi-chip {{
              display:inline-flex;align-items:center;gap:4px;
              padding:3px 8px;border-radius:8px;font-size:11px;font-weight:700;
            }}
            .pi-chip i {{ font-size:11px; }}

            .stl-title {{ font-size:15px;font-weight:700;color:var(--text-color);margin:0 0 3px; }}
            .stl-sub   {{ font-size:13px;color:var(--text-muted); }}
            .stl-list  {{ display:grid;grid-template-columns:repeat(2,1fr);gap:10px; }}
            @media(max-width:600px) {{ .stl-list {{ grid-template-columns:1fr; }} }}
            .stl-loading, .stl-empty {{ font-size:13px;color:var(--text-muted);padding:12px 0;grid-column:1/-1; }}

            .stl-card {{
              border:1px solid var(--border-color);
              border-radius:12px;
              overflow:hidden;
              background:var(--card-bg);
            }}
            .stl-card-head {{
              display:flex;
              justify-content:space-between;
              align-items:center;
              padding:7px 12px;
              border-bottom:1px solid var(--border-color);
              background:var(--bg-alt, rgba(0,0,0,.03));
            }}
            .stl-date {{ font-size:11px;color:var(--text-muted);font-weight:500; }}
            .stl-badges {{ display:flex;gap:4px;flex-wrap:wrap; }}
            .stl-badge {{
              font-size:11px;font-weight:700;
              padding:2px 7px;border-radius:6px;
              background:var(--row,#1e293b);
              color:var(--text);
              border:1px solid var(--border-color);
            }}
            .stl-badge-sf {{ background:color-mix(in srgb, var(--indigo) 15%, transparent);color:var(--indigo);border-color:color-mix(in srgb, var(--indigo) 32%, transparent); }}

            .stl-card-body {{
              display:grid;
              grid-template-columns:1fr 1px 1fr;
            }}
            .stl-col {{ padding:10px 12px;display:flex;flex-direction:column;gap:4px; }}
            .stl-col-divider {{ background:var(--border-color); }}

            .stl-asset {{
              font-size:15px;
              color:var(--text);
              font-weight:500;
              display:flex;align-items:center;gap:5px;flex-wrap:wrap;
            }}
            .stl-asset.stl-key  {{ font-weight:800;color:var(--accent-color,#3b82f6); }}
            .stl-asset.stl-pick {{ color:var(--text-muted);font-size:15px; }}
            .stl-asset.stl-muted {{ color:var(--text-muted); }}
            .stl-pos {{
              font-size:11px;font-weight:700;
              padding:1px 5px;border-radius:6px;
              background:var(--row,#1e293b);
              color:var(--text);flex-shrink:0;
            }}
            @media(max-width:480px) {{
              .stl-card-body {{ grid-template-columns:1fr; }}
              .stl-col-divider {{ height:1px;width:auto; }}
            }}
            /* ── Gaps | Strategy segmented toggle ─────────────────── */
            .otc-mode-toggle {{
              display:flex;gap:2px;padding:2px;border-radius:9px;
              background:var(--row);border:1px solid var(--border);
            }}
            .otc-mode-btn {{
              padding:5px 14px;font-size:13px;font-weight:700;
              border:none;border-radius:7px;background:transparent;
              color:var(--text-muted);cursor:pointer;transition:transform .15s ease,opacity .15s ease,background-color .15s ease,color .15s ease,border-color .15s ease,box-shadow .15s ease;
            }}
            .otc-mode-btn:hover:not(.is-active) {{ color:var(--text); }}
            .otc-mode-btn.is-active {{
              background:var(--text);color:var(--card);
            }}
            /* Dark: the inverted --text fill is near-white on the dark ground.
               Match .otc-main-tab instead: raised card surface, normal text. */
            [data-theme="dark"] .otc-mode-btn.is-active {{
              background:var(--card);color:var(--text);
              box-shadow:0 1px 4px rgba(0,0,0,.35);
            }}

            /* ── Archetype chips (2×2 grid) ───────────────────────── */
            #otcArchetypeChips {{
              display:none;grid-template-columns:1fr 1fr;gap:6px;margin-top:10px;
            }}
            .otc-arch-chip {{
              padding:6px 16px;font-size:13px;font-weight:600;
              border-radius:20px;border:1px solid var(--border);
              background:var(--card);color:var(--text-muted);
              cursor:pointer;transition:transform .15s ease,opacity .15s ease,background-color .15s ease,color .15s ease,border-color .15s ease,box-shadow .15s ease;
              white-space:nowrap;flex-shrink:0;
            }}
            .otc-arch-chip:hover {{ border-color:var(--accent);color:var(--text); }}
            .otc-arch-chip.is-active {{
              background:var(--accent);border-color:var(--accent);color:#fff;
            }}

            /* ── Strategy result cards (clean list, matches Gaps) ── */
            .otc-arch-card {{
              padding:10px 14px;border-bottom:1px solid var(--border);
              display:flex;flex-direction:column;gap:7px;
              transition:background .1s;
            }}
            .otc-arch-card:last-child {{ border-bottom:none; }}
            .otc-arch-card:hover {{ background:var(--row); }}
            .otc-arch-head {{ display:flex;align-items:center;gap:8px;min-width:0; }}
            .otc-arch-away-row {{ margin-bottom:2px; }}
            .otc-arch-away {{
              display:inline-block;font-size:11px;font-weight:700;text-transform:uppercase;
              letter-spacing:.06em;color:var(--warning);
              background:color-mix(in srgb, var(--warning) 12%, transparent);padding:2px 6px;border-radius:6px;
            }}
            .otc-arch-pos {{
              font-size:11px;font-weight:700;padding:2px 5px;border-radius:6px;
              flex-shrink:0;min-width:24px;text-align:center;
            }}
            .otc-arch-name {{
              font-size:13px;font-weight:700;color:var(--text);
              flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
            }}
            .otc-arch-why {{ font-size:11px;color:var(--text-muted);line-height:1.45; }}
            .otc-arch-deal {{ font-size:11px;color:var(--text-muted); }}
            .otc-arch-deal-label {{
              font-weight:700;text-transform:uppercase;letter-spacing:.04em;
              font-size:11px;color:var(--text-muted);margin-right:4px;
            }}
            .otc-arch-deal-assets {{ color:var(--text);font-weight:600; }}
            .otc-arch-deal-assets .v {{ color:var(--text-muted);font-weight:400; }}
            .otc-arch-foot {{
              display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:11px;
            }}
            .otc-arch-wp {{ font-weight:700;padding:2px 8px;border-radius:6px;font-size:11px; }}
            .otc-arch-wp.pos {{ background:color-mix(in srgb, var(--win) 14%, transparent);color:var(--win); }}
            .otc-arch-wp.neg {{ background:color-mix(in srgb, var(--loss) 14%, transparent);color:var(--loss); }}
            .otc-arch-partner {{
              display:inline-flex;align-items:center;gap:4px;
              color:var(--text-muted);font-weight:600;
            }}
            .otc-arch-partner .dot {{ width:6px;height:6px;border-radius:50%;flex-shrink:0; }}
            .otc-arch-vmatch {{
              padding:2px 6px;border-radius:6px;font-size:11px;font-weight:700;
            }}
            .otc-arch-vmatch-great {{ background:color-mix(in srgb, var(--win) 14%, transparent);color:var(--win); }}
            .otc-arch-vmatch-fair  {{ background:var(--border);color:var(--text-muted); }}
            .otc-arch-vmatch-light {{ background:color-mix(in srgb, var(--warning) 14%, transparent);color:var(--warning); }}
            /* ── Suggestions sub-tab bar ── */
            .otc-sugg-subtab-bar {{
              display:flex;padding:10px 14px;gap:2px;
              background:var(--card);border-bottom:1px solid var(--border);
            }}
            .otc-sugg-subtab-toggle {{
              display:flex;gap:2px;padding:2px;border-radius:9px;
              background:var(--row);border:1px solid var(--border);
            }}
            .otc-sugg-subtab {{
              padding:6px 18px;font-size:13px;font-weight:700;
              border:none;border-radius:7px;background:transparent;
              color:var(--text-muted);cursor:pointer;transition:transform .15s ease,opacity .15s ease,background-color .15s ease,color .15s ease,border-color .15s ease,box-shadow .15s ease;
              white-space:nowrap;
            }}
            .otc-sugg-subtab:hover:not(.is-active) {{ color:var(--text); }}
            .otc-sugg-subtab.is-active {{
              background:var(--text);color:var(--card);
            }}
            /* Sliding indicator carries the fill when JS ran (no regression otherwise). */
            .otc-sugg-subtab-toggle.br-slide-tabs .otc-sugg-subtab.is-active {{
              background:transparent;
            }}
            .otc-sugg-subtab-toggle .br-slide-ind {{
              background:var(--text);border-radius:7px;
            }}
            /* Dark: same fix as .otc-mode-btn -- raised card surface instead
               of the near-white inverted fill (static pill and slider). */
            [data-theme="dark"] .otc-sugg-subtab.is-active {{
              background:var(--card);color:var(--text);
              box-shadow:0 1px 4px rgba(0,0,0,.35);
            }}
            [data-theme="dark"] .otc-sugg-subtab-toggle .br-slide-ind {{
              background:var(--card);
              box-shadow:0 1px 4px rgba(0,0,0,.35);
            }}
            /* ── Trade Hub: shared "why this" ranking-explanation line ── */
            .th-why {{
              display:flex;flex-direction:column;gap:2px;align-items:stretch;
              margin-top:8px;padding-top:8px;
              border-top:1px dashed var(--border);
              font-size:11px;line-height:1.45;color:var(--text-muted);
            }}
            .th-why-lbl {{
              font-weight:700;font-size:11px;letter-spacing:.04em;
              text-transform:uppercase;color:var(--accent,#2563eb);
            }}
            /* Stacked variant: label above full-width text (trade targets list). */
            .th-why-stacked {{
              display:block;
            }}
            .th-why-stacked .th-why-lbl {{
              display:block;margin-bottom:3px;padding-top:0;
            }}
            /* ── Trade Hub: saved packages ── */
            .th-save-btn {{
              border:1px solid var(--border);background:var(--card);color:var(--text-muted);
              border-radius:8px;font-size:11px;font-weight:600;padding:4px 10px;cursor:pointer;
              display:inline-flex;align-items:center;gap:5px;white-space:nowrap;
            }}
            .th-save-btn:hover {{ color:var(--text);border-color:var(--accent); }}
            .th-save-btn.is-saved {{ color:var(--accent);border-color:var(--accent); }}
            .th-saved-row {{
              border:1px solid var(--border);border-radius:12px;padding:12px 14px;
              background:var(--card);margin-bottom:10px;
            }}
            .th-saved-title {{ font-weight:700;font-size:13px; }}
            .th-saved-actions {{ display:flex;gap:6px;flex-wrap:wrap;margin-top:8px; }}
            .th-chip-btn {{
              border:1px solid var(--border);background:var(--row);color:var(--text);
              border-radius:8px;font-size:11px;font-weight:600;padding:5px 10px;cursor:pointer;
            }}
            .th-chip-btn:hover {{ border-color:var(--accent);color:var(--accent); }}
            /* ── Trade Hub: shop-to-all-teams ── */
            .th-shop-row {{
              border:1px solid var(--border);border-radius:12px;padding:12px 14px;
              background:var(--card);margin-bottom:10px;
            }}
            .th-shop-team {{ font-weight:700;font-size:13px; }}
            .th-shop-meta {{ font-size:11px;color:var(--text-muted);margin-top:2px; }}
            /* ── Strategy panel ── */
            .otc-strategy-chips {{
              display:flex;overflow-x:auto;gap:6px;
              padding:10px 14px 8px;
              scrollbar-width:none;
            }}
            .otc-strategy-chips::-webkit-scrollbar {{ display:none; }}
            /* Hub flow stepper: mobile only (shown in the 600px block below). */
            .otc-hub-stepper {{ display:none; }}
            .otc-strategy-section-head {{
              display:flex;align-items:center;justify-content:space-between;
              padding:8px 14px 4px;
            }}
            .otc-strategy-section-hint {{
              font-size:11px;color:var(--text-muted);font-weight:500;
            }}
            .otc-strategy-clear-filter {{
              font-size:11px;font-weight:700;color:var(--accent);
              background:none;border:none;cursor:pointer;padding:2px 6px;
              border-radius:6px;
            }}
            .otc-strategy-clear-filter:hover {{ background:var(--row); }}
            /* ── Impact table rows ── */
            #otcStrategyImpact {{
              display:grid;grid-template-columns:1fr 1fr;
            }}
            #otcStrategyImpact > .empty-state,
            #otcStrategyImpact > .error-state {{
              grid-column:1/-1;
            }}
            .otc-strategy-impact-row {{
              display:flex;align-items:center;gap:8px;
              padding:8px 14px;border-bottom:1px solid var(--border);
              cursor:pointer;transition:background .1s;min-width:0;
            }}
            #otcStrategyImpact > .otc-strategy-impact-row:nth-child(odd) {{ border-right:1px solid var(--border); }}
            .otc-strategy-impact-row:hover,
            .otc-strategy-impact-row.is-active {{ background:var(--row); }}
            .otc-strategy-impact-name {{
              flex:1;font-size:13px;font-weight:700;color:var(--text);
              overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
            }}
            .otc-strategy-impact-stats {{
              display:flex;align-items:center;gap:6px;flex-shrink:0;
            }}
            .otc-strategy-impact-badge {{
              padding:2px 7px;border-radius:6px;font-size:11px;font-weight:700;
            }}
            /* ── Strategy cards container ── */
            #otcStrategyCards {{
              padding:10px 14px;display:grid;grid-template-columns:1fr 1fr;gap:8px;
            }}
            #otcStrategyCards > .otc-real-trade-card,
            #otcStrategyCards > .otc-strategy-card {{
              margin-bottom:0;
            }}
            #otcStrategyCards > .empty-state,
            #otcStrategyCards > .error-state,
            #otcStrategyCards > .pagination {{
              grid-column:1/-1;
            }}
            /* partner line inside otc-rt-footer */
            .otc-strategy-partner {{
              display:inline-flex;align-items:center;gap:4px;
              font-size:11px;font-weight:600;color:var(--text-muted);
            }}
            .otc-strategy-partner .dot {{
              width:6px;height:6px;border-radius:50%;flex-shrink:0;
            }}

            /* ── Mobile: 600px ── */
            @media (max-width:600px) {{
              .otc-arch-chip {{
                font-size:11px;
                padding:6px 6px;
              }}
              #otcStrategyImpact,
              #otcStrategyCards {{
                grid-template-columns:1fr;
              }}
              #otcStrategyImpact > .otc-strategy-impact-row:nth-child(odd) {{ border-right:none; }}
              .otc-strategy-impact-badge {{
                font-size:11px;
                padding:2px 5px;
              }}
              .otc-sugg-subtab {{
                padding:6px 10px;
                font-size:11px;
              }}
            }}

            /* ── Mobile: 480px ── */
            @media (max-width:480px) {{
              .otc-strategy-chips {{
                padding:8px 10px 6px;
              }}
              .otc-arch-chip {{
                font-size:11px;
                padding:5px 12px;
              }}
              #otcStrategyCards {{
                padding:8px 10px;
              }}
              .otc-strategy-impact-row {{
                padding:7px 10px;
                gap:6px;
              }}
              .otc-strategy-impact-stats {{
                gap:4px;
              }}
              .otc-strategy-impact-badge {{
                font-size:11px;
                padding:2px 4px;
              }}
              .otc-strategy-impact-name {{
                font-size:13px;
              }}
              .otc-strategy-section-head {{
                padding:6px 10px 2px;
              }}
              .otc-sugg-subtab-bar {{
                padding:8px 10px;
              }}
              .otc-sugg-subtab {{
                padding:5px 8px;
                font-size:11px;
              }}
            }}
            /* ── Trade Hub mobile flow: one sticky hub bar, a Goal / Deals /
               Review stepper, the strategy picker as a 2x2 grid of large
               targets, Impact attached directly above the deal cards,
               a sticky Targets search head, and de-nested Market / Saved
               panels. Mobile only: desktop keeps the existing layout. ── */
            @media (max-width:600px) {{
              .otc-hub-stepper {{
                display:flex;align-items:center;gap:8px;padding:10px 14px 0;
              }}
              .otc-hub-step {{
                display:inline-flex;align-items:center;gap:5px;white-space:nowrap;
                font-size:11px;font-weight:700;letter-spacing:.04em;
                text-transform:uppercase;color:var(--text-muted);
              }}
              .otc-hub-step-num {{
                display:inline-flex;align-items:center;justify-content:center;
                width:18px;height:18px;border-radius:50%;flex-shrink:0;
                border:1px solid var(--border);background:var(--card);
                font-size:11px;font-weight:700;color:var(--text-muted);
              }}
              .otc-hub-step.is-active {{ color:var(--text); }}
              .otc-hub-step.is-active .otc-hub-step-num {{
                background:var(--accent);border-color:var(--accent);color:#fff;
              }}
              .otc-hub-step.is-done .otc-hub-step-num {{
                background:var(--row);color:var(--text);
              }}
              .otc-hub-step-sep {{ flex:1;height:1px;background:var(--border); }}
              .otc-sugg-subtab-bar {{ position:sticky;top:0;z-index:30; }}
              .otc-sugg-subtab-toggle {{ display:flex;width:100%; }}
              .otc-sugg-subtab {{
                flex:1 1 0;min-height:44px;padding:10px 4px;font-size:12px;
                display:inline-flex;align-items:center;justify-content:center;
              }}
              .otc-strategy-chips {{
                display:grid;grid-template-columns:1fr 1fr;gap:8px;
                overflow:visible;padding:12px 14px 4px;
              }}
              .otc-arch-chip {{
                min-height:48px;padding:10px 12px;font-size:13px;
                border-radius:12px;white-space:normal;text-align:center;
              }}
              #otcStrategyDeals {{
                border-top:1px solid var(--border);margin-top:10px;
              }}
              .otc-sugg-build-head {{
                position:sticky;top:64px;z-index:20;
                background:var(--card);padding:10px 0 8px;
              }}
              .otc-top-chips {{ scroll-snap-type:x proximity; }}
              .otc-top-chip {{ scroll-snap-align:start; }}
              #otcMarketIntelPanel {{ padding:8px !important; }}
              #otcSavedPanel {{ padding:10px !important; }}
            }}
            /* ── Selected-player bar + excluded toggle (all widths;
               the bar is a plain row inside the build head, the
               chevron only renders on phones below). ── */
            .otc-selected-player-bar {{
              flex-basis:100%;display:flex;align-items:center;gap:8px;
              padding:7px 10px;border:1px solid var(--border);
              border-radius:10px;background:var(--row);
            }}
            .otc-selected-player-main {{
              flex:1;min-width:0;display:flex;align-items:baseline;
              gap:8px;flex-wrap:wrap;
            }}
            .otc-selected-player-label {{ font-size:13px;font-weight:800;color:var(--text); }}
            .otc-selected-player-meta {{ font-size:12px;font-weight:600;color:var(--text-muted); }}
            .otc-selected-player-clear {{
              border:none;background:none;cursor:pointer;flex-shrink:0;
              font-size:18px;line-height:1;color:var(--text-muted);
              padding:2px 6px;border-radius:6px;
            }}
            .otc-targets-story-head {{ display:none; }}
            .otc-excluded-head {{
              display:flex;align-items:center;justify-content:space-between;gap:8px;
            }}
            .otc-excluded-chevron {{ display:none; }}
            /* Embedded intel legend summary row: phones only (the
               mobile rule below turns it on); desktop keeps the
               full key as today. These rules live here, not in the
               shared intel styles, so the standalone page's render
               carries no hub styling at all. */
            .ti-key-toggle-row {{ display:none; }}
            /* ── Trade Hub Targets + Market Intel mobile flow: one
               Targets story under a single heading, compact empty
               state, the excluded bar collapsed to one tappable row,
               and the embedded intel trades modal as a bottom sheet
               with stacked sides. Mobile only, hub panel only: the
               standalone Trade Intel page never loads these rules. ── */
            @media (max-width:600px) {{
              .otc-targets-story-head {{
                display:block;font-size:13px;font-weight:800;
                color:var(--text);padding:2px 2px 0;
              }}
              #otcBuildAroundPanel .otc-sugg-targets-section {{
                border:none;border-radius:0;background:transparent;overflow:visible;
              }}
              #otcBuildAroundPanel .otc-sugg-section-head {{
                background:transparent;border-bottom:none;padding:10px 2px 4px;
              }}
              #otcBuildAroundPanel .otc-sugg-section-title {{
                font-size:12px;letter-spacing:.05em;
                text-transform:uppercase;color:var(--text-muted);
              }}
              #otcBuildAroundPanel .otc-empty-need-card {{ padding:6px 8px; }}
              #otcBuildAroundPanel .otc-empty-needs-grid {{ gap:6px; }}
              #otcBuildAroundPanel .otc-empty-trending {{ margin-top:8px; }}
              .otc-excluded-head {{ cursor:pointer;min-height:32px; }}
              .otc-excluded-chevron {{
                display:inline-block;width:8px;height:8px;margin-right:6px;flex-shrink:0;
                border-right:2px solid var(--text-muted);
                border-bottom:2px solid var(--text-muted);
                transform:rotate(-45deg);
              }}
              #otcExcludedBar:not(.is-collapsed) .otc-excluded-chevron {{ transform:rotate(45deg); }}
              #otcExcludedBar.is-collapsed #otcExcludedChips {{ display:none; }}
              #otcMarketIntelPanel #tiTradesOverlay {{ align-items:flex-end !important; }}
              #otcMarketIntelPanel .ti-trades-modal {{
                width:100%;max-height:92vh;border-radius:12px 12px 0 0;
              }}
              #otcMarketIntelPanel .ti-trade-sides {{ grid-template-columns:1fr;gap:6px; }}
              #otcMarketIntelPanel .ti-trade-arrow {{ display:none; }}
              #otcMarketIntelPanel .ti-trades-pager button {{ min-height:44px;padding:10px 18px; }}
              #otcMarketIntelPanel .ti-profile-btn {{ min-height:36px; }}
              /* Embedded intel: sticky filter row, collapsed legend,
                 slim cards, touch pagination (.ti-embed only exists
                 in this hub render). */
              .ti-embed .ti-controls {{
                position:sticky;top:64px;z-index:20;
                background:var(--card);padding:8px 0 10px;margin-bottom:12px;
              }}
              .ti-embed .ti-tabs {{ overflow-x:auto;flex-wrap:nowrap;max-width:100%; }}
              .ti-embed .ti-tab {{
                white-space:nowrap;min-height:40px;padding:8px 12px;flex-shrink:0;
              }}
              .ti-embed .ti-key-toggle-row {{
                display:flex;align-items:center;justify-content:space-between;gap:10px;
                font-size:13px;color:var(--text-muted);line-height:1.4;
                background:var(--bg-alt, #f8fafc);border:1px solid var(--border);
                border-radius:10px;padding:10px 14px;margin-bottom:20px;
              }}
              .ti-embed .ti-key-toggle {{
                border:1px solid var(--border);background:var(--card);color:var(--text);
                border-radius:8px;padding:8px 14px;font-size:12px;font-weight:700;
                cursor:pointer;min-height:36px;flex-shrink:0;
              }}
              .ti-embed .ti-key-collapsible {{ display:none; }}
              .ti-embed .ti-key-collapsible.is-open {{ display:grid;margin-top:-12px; }}
              .ti-embed .ti-grid {{ grid-template-columns:1fr;gap:8px; }}
              .ti-embed .ti-card {{ padding:10px 12px; }}
              .ti-embed .ti-card-top {{ margin-bottom:6px; }}
              .ti-embed .ti-divider {{ margin:6px 0; }}
              .ti-embed .ti-row {{ margin-top:3px; }}
              .ti-embed .ti-heat {{ padding:6px 8px;margin-top:6px; }}
              .ti-embed .ti-card .ti-split {{ display:none; }}
              .ti-embed .ti-page-numbers {{ display:none; }}
              .ti-embed .ti-pagination-controls {{ width:100%; }}
              .ti-embed .ti-pagination-btn {{
                min-height:44px;padding:10px 18px;flex:1;justify-content:center;
              }}
            }}
            /* Hit-area floor (44px rule, 2026-11-14): coarse pointers only.
               The info glyph was a 15x15px target; negative margins keep the
               header layout while the box grows to 44px. */
            @media (pointer: coarse) {{
              .pi-info-btn {{
                min-width:44px; min-height:44px; margin:-14px -12px;
              }}
            }}
          </style>

          </div><!-- /#otcCalcTab -->

          <div id="otcSuggestionsTab" style="display:none;">
            <!-- Upgrade CTA shown when user doesn't have PRO (hidden by JS when premium) -->
            <div id="otcSuggPaywall" style="{sugg_paywall_display}text-align:center;padding:56px 16px 40px;">
              <i class="fa-solid fa-lock" style="font-size:28px;color:var(--text-muted);opacity:.5;"></i>
              <div style="font-weight:700;font-size:18px;margin-top:14px;">Trade Suggestions is a PRO feature</div>
              <div style="font-size:13px;color:var(--text-muted);margin:6px 0 20px;max-width:340px;margin-left:auto;margin-right:auto;">
                Get personalized trade ideas based on your roster's needs, scoring format, and positional scarcity.
              </div>
              <button onclick="if(window.showPaywall)showPaywall('trade-suggestions')"
                style="font-size:13px;font-weight:700;padding:10px 22px;border:none;border-radius:10px;
                       background:linear-gradient(135deg,#122d4b,#2563eb);color:#fff;cursor:pointer;">
                Upgrade to PRO &rarr;
              </button>
            </div>
            <!-- Build Around / Strategy tools -- hidden when the user is not PRO -->
            <div id="otcSuggProContent" style="{sugg_pro_display}">
            <!-- Sub-tab bar: the unified Trade Hub -->
            <div class="otc-sugg-subtab-bar">
              <div class="otc-sugg-subtab-toggle" data-br-slide-tabs>
                <button id="otcSubtabSuggestions" class="otc-sugg-subtab is-active" data-hubtab="suggestions">Suggestions</button>
                <button id="otcSubtabTargets" class="otc-sugg-subtab" data-hubtab="targets">Targets</button>
                <button id="otcSubtabMarket" class="otc-sugg-subtab" data-hubtab="market">Market Intel</button>
                <button id="otcSubtabSaved" class="otc-sugg-subtab" data-hubtab="saved">Saved</button>
              </div>
            </div>

            <!-- ── Targets panel (build-around / find-returns search + trade targets) ── -->
            <div id="otcBuildAroundPanel" style="display:none;">
              <div class="otc-sugg-tab-layout">

                <!-- Build Around / Find Returns search -->
                <div class="otc-sugg-build-section">
                  <div class="otc-sugg-build-head">
                    <div class="otc-mode-toggle" id="otcSearchModeToggle">
                      <button id="otcSearchModeGet" class="otc-mode-btn is-active">Build around</button>
                      <button id="otcSearchModeSend" class="otc-mode-btn">Find returns</button>
                    </div>
                    <div class="otc-sugg-search-wrap">
                      <input id="suggPlayerInput" class="otc-sugg-player-input"
                        type="text" autocomplete="off"
                        placeholder="Search any player…" />
                      <button id="suggPlayerClear" class="otc-sugg-clear" type="button"
                        aria-label="Clear search" style="display:none;">&#215;</button>
                      <div id="suggPlayerDropdown" class="otc-sugg-player-dropdown" style="display:none;"></div>
                    </div>
                    <!-- Selected-player bar: app.js syncs it from
                         runSearchForCurrent so the packages below always
                         carry who they are for (mobile-sticky via the
                         build head; a plain row on desktop). -->
                    <div id="otcSelectedPlayerBar" class="otc-selected-player-bar" style="display:none;">
                      <div class="otc-selected-player-main">
                        <span id="otcSelectedPlayerLabel" class="otc-selected-player-label"></span>
                        <span id="otcSelectedPlayerMeta" class="otc-selected-player-meta"></span>
                      </div>
                      <button id="otcSelectedPlayerClear" class="otc-selected-player-clear" type="button" aria-label="Clear selected player">&#215;</button>
                    </div>
                  </div>
                  <!-- Mobile one-story heading for the Targets panel
                       (CSS shows it on phones only; app.js hides it
                       while a player is selected). -->
                  <div id="otcTargetsStoryHead" class="otc-targets-story-head" aria-hidden="true">Targets for you</div>
                  <div id="otcTopChipsWrap" style="display:none;">
                    <div class="otc-top-chips-head">
                      <div class="otc-top-chips-label">Your top trade chips</div>
                      <div class="otc-top-chips-hint">Tap to search this player</div>
                    </div>
                    <div id="otcTopChips" class="otc-top-chips"></div>
                  </div>
                  <div id="otcEmptyState" style="display:none;"></div>
                  <div id="suggResultsMeta" class="otc-sugg-meta" style="display:none;"></div>
                  <div id="suggResultsList" class="otc-sugg-list"></div>
                </div>

                <!-- Gaps trade targets (always Gaps in Build Around) -->
                <div class="otc-sugg-targets-section">
                  <div class="otc-sugg-section-head">
                    <span class="otc-sugg-section-title">Build-Around Targets</span>
                  </div>
                  <div id="otcSuggTargetsBody">
                    <div class="empty-state is-compact">
                      <span class="empty-state-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m20 20-4.7-4.7"/></svg></span>
                      <p class="empty-state-title">Select your team</p>
                      <p class="empty-state-msg">Choose a roster above to see trade targets.</p>
                    </div>
                  </div>
                  <!-- Excluded players bar (header toggles collapse on
                       mobile; app.js flips .is-collapsed, renderers and
                       restore handlers untouched) -->
                  <div id="otcExcludedBar" class="is-collapsed" style="display:none;border-top:1px solid var(--border);">
                    <div class="otc-excluded-head" id="otcExcludedToggle" role="button" tabindex="0" aria-expanded="false" style="padding:8px 14px 4px;">
                      <span style="font-size:11px;font-weight:700;color:var(--text-muted);letter-spacing:.05em;text-transform:uppercase;">Excluded from suggestions</span>
                      <span class="otc-excluded-chevron" aria-hidden="true"></span>
                    </div>
                    <div id="otcExcludedChips"></div>
                  </div>
                </div>

              </div>
            </div><!-- /#otcBuildAroundPanel -->

            <!-- ── Suggestions panel (archetype engine) ───────────────────────────── -->
            <div id="otcStrategyPanel">

              <!-- Mobile flow stepper: Goal -> Deals -> Review (CSS shows
                   it on phones only; app.js syncs it in _setStrategyChip) -->
              <div class="otc-hub-stepper" id="otcHubStepper" aria-hidden="true">
                <span class="otc-hub-step is-active" data-hubstep="1"><span class="otc-hub-step-num">1</span>Goal</span>
                <span class="otc-hub-step-sep"></span>
                <span class="otc-hub-step" data-hubstep="2"><span class="otc-hub-step-num">2</span>Deals</span>
                <span class="otc-hub-step-sep"></span>
                <span class="otc-hub-step" data-hubstep="3"><span class="otc-hub-step-num">3</span>Review</span>
              </div>

              <!-- Archetype chips (single scrollable pill row on desktop,
                   2x2 grid on mobile) -->
              <div id="otcStrategyChips" class="otc-strategy-chips">
                <button class="otc-arch-chip" data-arch="contending">Contending</button>
                {"" if scoring_type_val == "redraft" else '<button class="otc-arch-chip" data-arch="rebuilding">Rebuilding</button>'}
                <button class="otc-arch-chip" data-arch="consolidate">Consolidate</button>
                <button class="otc-arch-chip" data-arch="distribute">Distribute</button>
              </div>

              <!-- One-line explanation of the selected strategy -->
              <div id="otcStrategyDesc" class="otc-strategy-desc" style="display:none;font-size:13px;line-height:1.45;color:var(--text-muted);margin:8px 2px 4px;"></div>

              <!-- Deals: Impact stays attached directly above the cards it
                   filters (one wrapper so mobile can hairline them together) -->
              <div id="otcStrategyDeals">
              <!-- Impact table (current PO badge is inline on the right) -->
              <div class="otc-strategy-section-head">
                <span class="otc-sugg-section-title">Impact <span id="otcStrategySpinner" style="display:none;font-size:11px;font-weight:500;color:var(--text-muted);"><i class="fa-solid fa-circle-notch" style="animation:spin .9s linear infinite;margin-right:2px;"></i>Simulating…</span></span>
                <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
                  <span id="otcCurrentPOBadge" style="display:none;font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;background:color-mix(in srgb, var(--accent) 13%, transparent);color:var(--accent);"></span>
                  <span class="otc-strategy-section-hint" id="otcStrategyImpactHint" title="wk is typical remaining-week win chance. po is simulated playoff-make odds. They can move in opposite directions: playoffs depend on the rest of the season, schedule, and ceiling -- not just average weekly scoring.">Win % if acquired</span>
                </div>
              </div>
              <div id="otcStrategyImpact">
                <div class="empty-state is-compact">
                  <span class="empty-state-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19h16"/><path d="M7 16V9"/><path d="M12 16V5"/><path d="M17 16v-6"/></svg></span>
                  <p class="empty-state-title">Pick a strategy</p>
                  <p class="empty-state-msg">{"Choose Contending, Consolidate, or Distribute above." if scoring_type_val == "redraft" else "Choose Contending, Rebuilding, Consolidate, or Distribute above."}</p>
                </div>
              </div>

              <!-- Trade cards -->
              <div class="otc-strategy-section-head" id="otcStrategyCardsHead" style="display:none;">
                <span class="otc-sugg-section-title">Suggested trades</span>
                <button class="otc-strategy-clear-filter" id="otcStrategyClearFilter" style="display:none;">Show all</button>
              </div>
              <div id="otcStrategyCards"></div>
              </div><!-- /#otcStrategyDeals -->

            </div><!-- /#otcStrategyPanel -->

            <!-- ── Market Intel panel (embedded Trade Intelligence) ─────────────── -->
            <div id="otcMarketIntelPanel" style="display:none;padding:14px;">
              {market_intel_html}
            </div><!-- /#otcMarketIntelPanel -->

            <!-- ── Saved packages panel (localStorage) ────────────────────────── -->
            <div id="otcSavedPanel" style="display:none;padding:14px;">
              <div class="otc-sugg-section-head" style="margin-bottom:10px;">
                <span class="otc-sugg-section-title">Saved packages</span>
                <span style="font-size:11px;color:var(--text-muted);">Kept on this device</span>
              </div>
              <div id="otcSavedBody"></div>
              <div id="otcShopResults" style="display:none;margin-top:14px;"></div>
            </div><!-- /#otcSavedPanel -->
            </div><!-- /#otcSuggProContent -->

          </div><!-- /#otcSuggestionsTab -->

        </div><!-- /.otc-shell -->
        {seo_footer}
        {TRADE_PUBLIC_EDITORIAL_HTML if include_public_editorial else ""}
      </main>

      <aside class="otc-side">
        <div class="otc-side-stack">

          <div class="otc-side-panel otc-movers-panel">
            <div class="otc-mini-head">
              <div class="otc-mini-head-row">
                <h3 class="otc-mini-title">Player Insights</h3>
                <div class="otc-mini-tabs">
                  <button class="otc-mini-tab is-active" data-tab="movers">Movers</button>
                  <button class="otc-mini-tab" data-tab="breakouts">Breakouts</button>
                  <button class="otc-mini-tab" data-tab="targets">Targets</button>
                </div>
              </div>
              <div class="otc-mini-sub" id="moversSub">Biggest 7-day 1QB dynasty BR value movers</div>
              <div class="otc-movers-filter-row">
                <div class="otc-day-filters">
                  <button class="otc-day-filter active" data-days="7" onclick="changeMoversDays(7)">7d</button>
                  <button class="otc-day-filter" data-days="14" onclick="changeMoversDays(14)">14d</button>
                  <button class="otc-day-filter" data-days="30" onclick="changeMoversDays(30)">30d</button>
                </div>
                <div class="otc-day-filters otc-movers-format-filters" role="group" aria-label="Movers value format">
                  <button class="otc-day-filter otc-movers-format active" data-movers-format="dynasty" onclick="changeMoversFormat('dynasty')">Dynasty</button>
                  <button class="otc-day-filter otc-movers-format" data-movers-format="redraft" onclick="changeMoversFormat('redraft')">Redraft</button>
                </div>
              </div>
            </div>

            <div id="moversTabContent" class="otc-tab-content is-active">
              <div class="otc-mini-section">
                <a href="/top-movers" class="otc-mini-section-title otc-mini-section-title-link">Top Risers <span class="otc-title-arrow" aria-hidden="true">&rarr;</span></a>
                <div id="otcRisersList" class="otc-mini-list">
                  <div class="loading-state-msg"><div class="loading-spinner" aria-hidden="true"></div><span>Loading movers…</span></div>
                </div>
              </div>

              <div class="otc-mini-section">
                <div class="otc-mini-section-title">Top Fallers</div>
                <div id="otcFallersList" class="otc-mini-list">
                  <div class="loading-state-msg"><div class="loading-spinner" aria-hidden="true"></div><span>Loading movers…</span></div>
                </div>
              </div>
            </div>

            <div id="breakoutsTabContent" class="otc-tab-content">
              <div class="otc-mini-section">
                {breakouts_header_html}
                <div id="otcBreakoutsList" class="otc-mini-list">
                  <div class="loading-state-msg"><div class="loading-spinner" aria-hidden="true"></div><span>Loading breakouts…</span></div>
                </div>
              </div>
            </div>

            <div id="targetsTabContent" class="otc-tab-content">
              <div class="otc-mini-section">
                <div id="tradeTargetsBody" class="otc-mini-list" style="padding:8px 12px;display:flex;flex-direction:column;gap:8px;">
                  <div class="empty-state is-compact">
                    <span class="empty-state-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m20 20-4.7-4.7"/></svg></span>
                    <p class="empty-state-title">Set your team</p>
                    <p class="empty-state-msg">Pick a roster to see trade targets.</p>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="otc-spacer" style="height: 16px; width: 100%;"></div>

          <div class="otc-side-panel">
            <div class="otc-side-head">
              <div class="otc-side-title-row">
                <div>
                  <h2 class="otc-side-title"><a href="{players_url}" class="otc-side-title-link">Player Values <span class="otc-title-arrow" aria-hidden="true">&rarr;</span></a></h2>
                  <div class="otc-side-sub">Filter by position</div>
                </div>
              </div>
            </div>

            <div class="otc-day-filters otc-filter-row" id="posFilterRow">
              <button class="otc-day-filter otc-filter-chip pos-filter is-active" data-pos="ALL">All</button>
              <button class="otc-day-filter otc-filter-chip pos-filter" data-pos="QB">QB</button>
              <button class="otc-day-filter otc-filter-chip pos-filter" data-pos="RB">RB</button>
              <button class="otc-day-filter otc-filter-chip pos-filter" data-pos="WR">WR</button>
              <button class="otc-day-filter otc-filter-chip pos-filter" data-pos="TE">TE</button>
              <button class="otc-day-filter otc-filter-chip pos-filter" data-pos="PICK">Picks</button>
              <button class="otc-day-filter otc-filter-chip pos-filter" data-pos="ROOKIE">Rookies</button>
            </div>

            <div id="allPlayersList" class="otc-values-list">
              <!-- Filled by JS -->
            </div>
          </div>
        </div>
      </aside>

      <div id="tradeLoginModal" class="trade-login-modal" style="display:none;">
        <div class="trade-login-overlay"></div>
        <div class="trade-login-content">
          <button type="button" class="trade-login-close" id="closeLoginModal" aria-label="Close">&times;</button>
          <h2 class="trade-login-title">Connect Your League</h2>
          <p class="trade-login-subtitle">Connect your Sleeper league to get personalized trade analysis — no sign-in required</p>

          <div class="trade-login-form">
            <div class="trade-login-row">
              <label for="tradeUsername">Sleeper Username</label>
              <input type="text" id="tradeUsername" placeholder="Enter your username">
            </div>

            <div class="trade-login-row">
              <button type="button" id="tradeLookupBtn" class="otc-btn otc-btn-primary">Find My Leagues</button>
            </div>

            <div class="trade-login-row" id="tradeLeagueSelectWrap" style="display:none;">
              <label for="tradeLeagueSelect">Choose League</label>
              <select id="tradeLeagueSelect">
                <option value="">Select a league</option>
              </select>
            </div>

            <div class="trade-login-row" id="tradeGoWrap" style="display:none;">
              <button type="button" id="tradeGoBtn" class="otc-btn otc-btn-primary">Open Trade Calculator</button>
            </div>

            <div id="tradeLookupError" class="trade-login-error" style="display:none;"></div>
          </div>
        </div>
      </div>
    </div>
    <script>
      /* Phone layout: reparent the toolbar controls into the Settings
         dropdown and the summary's balance section to the end of the
         builder, so the phone page reads: slim head (title, context line,
         gear), flat sides, Analyze, balance, Share/Clear, then the summary
         card carrying Trade Fit. The SAME elements move (ids, state and
         change-bindings stay intact) rather than being duplicated, and
         widening back past the breakpoint restores every node to its
         recorded home slot. Restores run in reverse move order so each
         recorded next-sibling is back in its parent before it is used as
         an insertBefore anchor. */
      (function () {{
        var mq = window.matchMedia('(max-width:640px)');
        var moves = [
          ['.otc-page-head-controls .otc-viewer-toggles', 'otcSideSlot'],
          ['#scoringTypeControl', 'otcFormatSlot'],
          ['#scoringFormatControl', 'otcScoringSlot'],
          ['#clearTradeBtn', 'otcMobileAnalyze'],
          ['#shareTradeBtn', 'otcMobilePair'],
          ['.otc-summary-stats', 'otcMobileBalance'],
          ['.otc-balance-wrap', 'otcMobileBalance'],
          ['.otc-verdict-shell', 'otcMobileBalance']
        ];
        var homes = null;
        function recordHomes() {{
          homes = moves.map(function (m) {{
            var el = document.querySelector(m[0]);
            return el ? {{ el: el, parent: el.parentElement, next: el.nextElementSibling }} : null;
          }});
        }}
        function place() {{
          if (!homes) recordHomes();
          if (mq.matches) {{
            moves.forEach(function (m, i) {{
              var home = homes[i];
              if (!home || !home.el) return;
              var slot = document.getElementById(m[1]);
              if (!slot || home.el.parentElement === slot) return;
              if (m[0] === '#shareTradeBtn') {{
                /* Share leads the pair; the static Clear button follows. */
                slot.insertBefore(home.el, slot.firstChild);
              }} else {{
                slot.appendChild(home.el);
              }}
            }});
          }} else {{
            for (var i = moves.length - 1; i >= 0; i--) {{
              var home = homes[i];
              if (!home || !home.el || home.el.parentElement === home.parent) continue;
              home.parent.insertBefore(home.el, home.next);
            }}
          }}
        }}
        place();
        if (mq.addEventListener) mq.addEventListener('change', place);
        else if (mq.addListener) mq.addListener(place);
      }})();
    </script>
    """
