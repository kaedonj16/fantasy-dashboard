"""Trade Intelligence page body, shared by the standalone /trade-intel page
and the Trade Hub's Market Intel tab.

The markup, styles, and script are one self-contained unit (ti- prefixed
classes, an IIFE, global onclick helpers). It renders in exactly one place
per page, so embedding it in the hub tab needs no ID namespacing.
"""
from __future__ import annotations

_TI_SOURCE_NOTE = (
    "Market comps come from real Sleeper dynasty trades. Values still apply to "
    "your ESPN, Yahoo, and MFL rosters."
)


def build_trade_intel_body(
    *,
    platform: str,
    season: int,
    league_id,
    has_premium: bool,
    league_type: str = "1qb",
    league_size: int = 10,
    embedded: bool = False,
) -> str:
    """Render the Trade Intelligence UI.

    ``embedded=True`` strips the outer card wrapper and page header so the
    hub tab can host the same controls/grid/modal/script without a
    card-in-card. PRO gating stays server-side: the /api/trade-intel/*
    endpoints 403 for non-PRO, and the caller renders the paywall teaser
    for non-PRO users.
    """
    _has_premium_str = "true" if has_premium else "false"
    league_id = league_id or ""
    # Legend / Settings panel toggles: the Legend text item opens the
    # (hidden) .ti-key panel and the Settings text item opens the panel
    # holding the league format, on both the standalone page and the
    # embedded hub render.
    _ti_embedded_script = """
    <script>
    window.toggleTIKey = function() {
      var key = document.querySelector('.ti-key-collapsible');
      var btn = document.getElementById('tiKeyToggle');
      if (!key) return;
      var open = key.classList.toggle('is-open');
      if (btn) btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    };
    window.toggleTISettings = function() {
      var panel = document.getElementById('tiSettingsPanel');
      var btn = document.getElementById('tiSettingsBtn');
      if (!panel) return;
      var open = panel.style.display !== 'block';
      panel.style.display = open ? 'block' : 'none';
      if (btn) btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    };
    </script>
    """
    if embedded:
        open_html = (
            '<div class="ti-embed">'
            '<div style="margin-bottom:14px;">'
            '<div class="page-head-title" style="font-size:15px;">Trade Intelligence</div>'
            '<div style="font-size:13px;color:var(--text-muted);margin-top:2px;">'
            f"{_TI_SOURCE_NOTE}</div>"
            "</div>"
        )
        close_html = "</div>"
    else:
        open_html = (
            '<div class="card central" style="max-width:960px;">'
            '<div class="card-header" style="border-bottom:1px solid var(--border);'
            'padding-bottom:16px;margin-bottom:0;">'
            '<div><h1 class="page-head-title">Trade Intelligence</h1>'
            '<p class="page-head-sub">From <span data-ti-dynasty-count>…</span> real dynasty trades.</p></div>'
            "</div>"
            '<div class="card-body" style="padding-top:20px;">'
        )
        close_html = "</div></div>"
    return f"""
    {open_html}

        <div class="ti-controls">
          <div class="ti-tabs">
            <button class="ti-tab active" data-tab="trending" onclick="switchTITab('trending')"><i class="fa-solid fa-fire"></i> Trending</button>
            <button class="ti-tab" data-tab="heating"  onclick="switchTITab('heating')"><i class="fa-solid fa-arrow-trend-up"></i> Heating up</button>
            <button class="ti-tab" data-tab="cooling" onclick="switchTITab('cooling')"><i class="fa-solid fa-arrow-trend-down"></i> Cooling off</button>
          </div>
          <div class="tdb-search-outer" style="flex:1;min-width:140px;max-width:240px;">
            <input id="tiSearchInput" type="text" autocomplete="off" placeholder="Search player…" class="tdb-search">
          </div>
          <div class="otc-day-filters ti-pos-filters">
            <button class="otc-day-filter ti-pos" data-pos="QB"  onclick="filterTI('QB')">QB</button>
            <button class="otc-day-filter ti-pos" data-pos="RB"  onclick="filterTI('RB')">RB</button>
            <button class="otc-day-filter ti-pos" data-pos="WR"  onclick="filterTI('WR')">WR</button>
            <button class="otc-day-filter ti-pos" data-pos="TE"  onclick="filterTI('TE')">TE</button>
          </div>
          <span class="ti-util-group">
            <button type="button" class="filter-settings-btn" id="tiKeyToggle" onclick="toggleTIKey()" aria-expanded="false">Legend</button>
            <span style="position:relative;">
              <button type="button" class="filter-settings-btn" id="tiSettingsBtn" onclick="toggleTISettings()" aria-expanded="false">Settings</button>
              <div id="tiSettingsPanel" class="filter-settings-panel" style="display:none;">
                <div class="settings-section">
                  <span class="settings-section-label">League Format</span>
                  <div class="settings-toggle-group" id="tiLeagueTypeBar">
                    <button class="settings-toggle ti-lf-btn {'active' if league_type != 'sf' else ''}" data-lf="1qb" onclick="switchTILeagueType('1qb')">1QB</button>
                    <button class="settings-toggle ti-lf-btn {'active' if league_type == 'sf' else ''}" data-lf="sf"  onclick="switchTILeagueType('sf')">SF</button>
                  </div>
                </div>
              </div>
            </span>
          </span>
        </div>

        <div class="ti-key ti-key-collapsible">
          <div class="ti-key-item">
            <span class="ti-key-swatch" style="background:#3b82f6;opacity:.7;border-radius:3px;"></span>
            <span><span class="ti-key-label">Market</span> Real Trade-weighted Median Value</span>
          </div>
          <div class="ti-key-item">
            <span style="display:inline-flex;gap:3px;align-items:center;">
              <i style="width:6px;height:13px;border-radius:3px;background:#f59e0b;display:inline-block;"></i>
              <i style="width:6px;height:13px;border-radius:3px;background:#f59e0b;display:inline-block;"></i>
              <i style="width:6px;height:13px;border-radius:3px;background:var(--border);display:inline-block;"></i>
            </span>
            <span><span class="ti-key-label">Heat</span> Trades in the last 90 days, with Heating up / Cooling off / Steady trend</span>
          </div>
          <div class="ti-key-item">
            <span class="ti-key-swatch" style="background:#16a34a;opacity:.7;border-radius:50%;width:9px;height:9px;"></span>
            <span><span class="ti-key-label">Who pays what</span> Top package shape paid by contender vs rebuilder buyers, from each side's record at trade time</span>
          </div>
          <div class="ti-key-item">
            <span style="display:inline-flex;align-items:center;vertical-align:middle;">
              <span style="width:8px;height:8px;border-radius:50%;color:#10b981;display:flex;align-items:center;line-height:1;">▲</span>
              <span style="width:8px;height:8px;border-radius:50%;color:#ef4444;display:inline-block;line-height:1;">▼</span>
            </span>
            <span><span class="ti-key-label">Momentum</span> Rising or Falling Market Price</span>
          </div>
        </div>

        <div id="tiPagination" class="ti-pagination" style="display:none;">
          <div class="ti-pagination-info">
            <span id="tiPaginationText">Showing 1-20 of 100 players</span>
          </div>
          <div class="ti-pagination-controls">
            <button id="tiPrevBtn" class="ti-pagination-btn" onclick="loadTIPage('prev')" disabled>
              <i class="fa-solid fa-chevron-left"></i> Previous
            </button>
            <div id="tiPageNumbers" class="ti-page-numbers"></div>
            <button id="tiNextBtn" class="ti-pagination-btn" onclick="loadTIPage('next')" disabled>
              Next <i class="fa-solid fa-chevron-right"></i>
            </button>
          </div>
        </div>

        <div id="tiLoading" style="text-align:center;padding:48px 0;color:var(--text-muted);">
          <div class="loading-spinner" style="margin:0 auto 12px;"></div>
          Loading trade data...
        </div>
        <div id="tiEmpty" style="display:none;text-align:center;padding:48px 0;color:var(--text-muted);">
          No data for this filter yet - analytics need to run to populate this view.
        </div>
        <div id="tiGrid" class="ti-grid" style="display:none;"></div>

    {close_html}

    <!-- Trade History Modal -->
    <div id="tiTradesOverlay" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:1000;align-items:center;justify-content:center;" onclick="if(event.target===this)closeTITradesModal()">
      <div class="ti-trades-modal">
        <div class="ti-trades-header">
          <div>
            <div id="tiTradesName" class="ti-trades-name"></div>
            <div id="tiTradesMeta" class="ti-trades-meta"></div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">
            <button class="ti-profile-btn" onclick="viewTIPlayerProfile()">View Profile</button>
            <button class="ti-trades-close" onclick="closeTITradesModal()">&#x2715;</button>
          </div>
        </div>
        {'<div id="tiTradesSplit" style="display:none;padding:12px 20px 0;"></div>' if embedded else ''}
        <div class="otc-day-filters ti-trades-lf-bar">
          <button class="otc-day-filter ti-lf-btn active" data-lf="all" onclick="switchTILF('all')">All</button>
          <button class="otc-day-filter ti-lf-btn" data-lf="sf"  onclick="switchTILF('sf')">Superflex</button>
          <button class="otc-day-filter ti-lf-btn" data-lf="1qb" onclick="switchTILF('1qb')">1QB</button>
        </div>
        <div id="tiTradesBody" class="ti-trades-body">
          <div class="ti-trades-msg">Loading trades&hellip;</div>
        </div>
        <div id="tiTradesPager" class="ti-trades-pager" style="display:none;">
          <button id="tiTradesPrev" onclick="prevTITrades()" disabled>&larr; Prev</button>
          <span id="tiTradesPagerInfo"></span>
          <button id="tiTradesNext" onclick="nextTITrades()" disabled>Next &rarr;</button>
        </div>
      </div>
    </div>

    <style>
      .ti-controls {{
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 20px;
        flex-wrap: wrap;
      }}
      .ti-tabs {{
        display: flex;
        background: var(--bg-alt, #f1f5f9);
        border-radius: 10px;
        padding: 3px;
        gap: 2px;
      }}
      .ti-tab {{
        padding: 7px 16px;
        border-radius: 8px;
        border: none;
        background: transparent;
        color: var(--text-muted);
        cursor: pointer;
        font-size: 13px;
        font-weight: 500;
        transition: transform .15s ease,opacity .15s ease,background-color .15s ease,color .15s ease,border-color .15s ease,box-shadow .15s ease;
      }}
      .ti-tab.active {{
        background: var(--card);
        color: var(--text);
        box-shadow: 0 1px 3px rgba(0,0,0,.12);
      }}
      .ti-pos-filters {{
        display: flex;
        gap: 6px;
      }}
      /* Utility group on the chip row's line, right-aligned: Legend and
         Settings as slim text buttons (the Player Rankings
         .filter-settings-btn at its .pr-util-group sizing) with the
         league format inside the Settings panel. */
      .ti-util-group {{ margin-left: auto; display: flex; align-items: center; gap: 8px; flex: none; }}
      .filter-settings-btn {{
        padding: 5px 12px;
        min-height: 32px;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: var(--card-bg);
        color: var(--text);
        font-size: 12.5px;
        font-weight: 600;
        cursor: pointer;
        display: flex;
        align-items: center;
        gap: 6px;
        white-space: nowrap;
        transition: transform 0.12s ease,opacity 0.12s ease,background-color 0.12s ease,color 0.12s ease,border-color 0.12s ease,box-shadow 0.12s ease;
      }}
      .filter-settings-btn:hover {{
        background: var(--accent-soft);
        border-color: var(--accent);
        color: var(--accent);
      }}
      .filter-settings-panel {{
        position: absolute;
        top: 100%;
        right: 0;
        margin-top: 8px;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.15);
        padding: 16px;
        min-width: 260px;
        z-index: 1000;
      }}
      .settings-section {{ margin-bottom: 16px; }}
      .settings-section:last-of-type {{ margin-bottom: 0; }}
      .settings-section-label {{
        display: block;
        font-size: 11px;
        font-weight: 700;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 8px;
      }}
      .settings-toggle-group {{ display: flex; gap: 6px; }}
      .settings-toggle {{
        flex: 1;
        padding: 8px 12px;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: var(--card-bg);
        color: var(--text-muted);
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        transition: transform 0.12s ease,opacity 0.12s ease,background-color 0.12s ease,color 0.12s ease,border-color 0.12s ease,box-shadow 0.12s ease;
      }}
      .settings-toggle.active {{
        background: var(--accent);
        color: #fff;
        border-color: var(--accent);
      }}
      .ti-key-collapsible {{ display: none; }}
      .ti-key-collapsible.is-open {{ display: grid; }}
      .ti-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
        gap: 12px;
      }}
      .ti-card {{
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px;
        cursor: pointer;
        transition: transform .12s, box-shadow .12s;
        background: var(--card);
      }}
      .ti-card:hover {{ transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0,0,0,.12); }}
      .ti-card-top {{ display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:10px; }}
      .ti-name {{ font-weight:700; font-size:15px; line-height:1.3; }}
      .ti-meta {{ font-size:11px; color:var(--text-muted); margin-top:2px; }}
      .ti-chip {{
        font-size:11px; font-weight:700;
        padding:3px 9px; border-radius:10px; white-space:nowrap; flex-shrink:0;
      }}
      .ti-divider {{ height:1px; background:var(--border); margin:8px 0; }}
      .ti-row {{ display:flex; justify-content:space-between; font-size:13px; margin-top:5px; }}
      .ti-row-label {{ color:var(--text-muted); }}
      .ti-row-val {{ font-weight:600; }}
      .ti-delta-pos {{ color:#10b981; }}
      .ti-delta-neg {{ color:#ef4444; }}
      .ti-momentum {{ font-size:11px; font-weight:600; margin-top:6px; display:flex; align-items:center; gap:4px; }}
      /* Market heat strip (90d trade velocity) */
      .ti-heat {{
        display:flex; align-items:center; gap:8px;
        border:1px solid var(--border); border-radius:10px;
        padding:8px 10px; margin-top:8px;
      }}
      .ti-heat-dots {{ display:flex; gap:3px; flex-shrink:0; }}
      .ti-heat-dots i {{ width:6px; height:13px; border-radius:3px; background:var(--border); }}
      .ti-heat-dots i.on {{ background:#f59e0b; }}
      .ti-heat-text {{ font-size:11px; font-weight:700; line-height:1.3; }}
      .ti-heat-trend {{ margin-left:auto; font-size:11px; font-weight:800; white-space:nowrap; }}
      /* Who pays what (contender vs rebuilder buyer split) */
      .ti-split {{ border:1px solid var(--border); border-radius:10px; overflow:hidden; margin-top:8px; }}
      .ti-split-head {{
        padding:7px 10px; border-bottom:1px solid var(--border);
        font-size:11px; font-weight:700; color:var(--text-muted);
        letter-spacing:.05em; text-transform:uppercase;
      }}
      .ti-split-row {{ display:flex; align-items:center; gap:7px; padding:7px 10px; }}
      .ti-split-row + .ti-split-row {{ border-top:1px solid var(--border); }}
      .ti-split-dot {{ width:8px; height:8px; border-radius:50%; flex-shrink:0; }}
      .ti-split-who {{ font-size:11px; font-weight:800; white-space:nowrap; }}
      .ti-split-paid {{
        font-size:11px; color:var(--text-muted); flex:1; min-width:0;
        overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
      }}
      .ti-split-n {{ font-size:11px; font-weight:700; color:var(--text-muted); white-space:nowrap; }}
      .ti-split-foot {{
        padding:6px 10px; font-size:11px; color:var(--text-muted);
        border-top:1px solid var(--border); background:rgba(0,0,0,.015);
      }}
      .ti-split-empty {{ padding:8px 10px; font-size:11px; color:var(--text-muted); }}
      .ti-key {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px 24px;
        font-size: 13px; color: var(--text-muted);
        background: var(--bg-alt, #f8fafc);
        border: 1px solid var(--border);
        border-radius: 10px; padding: 12px 16px;
        margin-bottom: 20px; line-height: 1.4;
      }}
      .ti-key-item {{
        display: flex; align-items: center; gap: 8px;
      }}
      .ti-key-swatch {{
        display: inline-block; width: 12px; height: 12px;
        flex-shrink: 0; margin-top: 1px;
      }}
      .ti-key-delta {{
        background: linear-gradient(135deg, #10b981 50%, #ef4444 50%);
        border-radius: 3px; opacity: .8;
      }}
      .ti-key-label {{
        font-weight: 600; color: var(--text);
        margin-right: 4px;
      }}
      .ti-pagination {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 8px 0;
        padding: 8px 0;
        border-top: 1px solid var(--border);
      }}
      .ti-pagination-info {{
        font-size: 13px;
        color: var(--text-muted);
      }}
      .ti-pagination-controls {{
        display: flex;
        align-items: center;
        gap: 8px;
      }}
      .ti-pagination-btn {{
        padding: 5px 10px;
        border: 1px solid var(--border);
        border-radius: 8px;
        background: var(--surface);
        color: var(--text);
        cursor: pointer;
        font-size: 12px;
        font-weight: 600;
        transition: transform .15s ease,opacity .15s ease,background-color .15s ease,color .15s ease,border-color .15s ease,box-shadow .15s ease;
        display: flex;
        align-items: center;
        gap: 4px;
      }}
      .ti-pagination-btn:hover:not(:disabled) {{
        background: var(--bg-alt);
        border-color: var(--accent);
      }}
      .ti-pagination-btn:disabled {{
        opacity: 0.5;
        cursor: not-allowed;
      }}
      .ti-page-numbers {{
        display: flex;
        gap: 4px;
      }}
      .ti-page-number {{
        padding: 5px 10px;
        border: 1px solid var(--border);
        border-radius: 8px;
        background: var(--surface);
        color: var(--text);
        cursor: pointer;
        font-size: 12px;
        font-weight: 600;
        min-width: 28px;
        text-align: center;
      }}
      .ti-page-number:hover {{
        background: var(--bg-alt);
      }}
      .ti-page-number.active {{
        background: var(--accent, #3b82f6);
        color: var(--card);
        border-color: var(--accent, #3b82f6);
        font-weight: 700;
      }}
      /* Mobile: stack the info above the controls and let the page buttons wrap,
         instead of one flex row that overflows the screen edge. */
      @media (max-width: 600px) {{
        .ti-pagination {{
          flex-direction: column;
          align-items: stretch;
          gap: 12px;
        }}
        .ti-pagination-info {{
          text-align: center;
        }}
        .ti-pagination-controls {{
          justify-content: center;
          flex-wrap: wrap;
          gap: 8px;
        }}
      }}

      /* Shared "why this" ranking-explanation line (trade hub component). */
      .th-why {{
        display: flex;
        gap: 6px;
        align-items: flex-start;
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px dashed var(--border);
        font-size: 11px;
        line-height: 1.45;
        color: var(--text-muted);
      }}
      .th-why-lbl {{
        flex-shrink: 0;
        font-weight: 700;
        font-size: 11px;
        letter-spacing: .04em;
        text-transform: uppercase;
        color: var(--accent, #2563eb);
        padding-top: 1px;
      }}
      /* -- Trade History Modal -- */
      .ti-trades-modal {{
        background: var(--card);
        border-radius: 16px;
        width: min(600px, 96vw);
        max-height: 82vh;
        display: flex;
        flex-direction: column;
        overflow: hidden;
        box-shadow: 0 20px 60px rgba(0,0,0,.35);
      }}
      .ti-trades-header {{
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        padding: 20px 20px 14px;
        border-bottom: 1px solid var(--border);
        flex-shrink: 0;
      }}
      .ti-trades-name {{ font-size: 18px; font-weight: 700; }}
      .ti-trades-meta {{ font-size: 13px; color: var(--text-muted); margin-top: 3px; }}
      .ti-trades-close {{
        background: none; border: none; font-size: 22px;
        color: var(--text-muted); cursor: pointer; padding: 0 4px; line-height: 1;
      }}
      .ti-trades-close:hover {{ color: var(--text); }}
      .ti-profile-btn {{
        padding: 5px 12px; border-radius: 8px; font-size: 13px; font-weight: 600;
        border: 1px solid var(--border); background: var(--bg-alt, #f1f5f9);
        color: var(--text); cursor: pointer; white-space: nowrap;
        transition: opacity .15s;
      }}
      .ti-profile-btn:hover {{ opacity: .75; }}
      .ti-trades-lf-bar {{
        display: flex; gap: 6px; padding: 12px 20px;
        border-bottom: 1px solid var(--border); flex-shrink: 0;
      }}
      .ti-trades-body {{ overflow-y: auto; overflow-x: hidden; flex: 1; padding: 0 20px; overscroll-behavior: contain; }}
      .ti-trades-msg {{ text-align: center; padding: 40px 0; color: var(--text-muted); font-size: 15px; }}
      .ti-trade-item {{
        padding: 14px 0;
        border-bottom: 1px solid var(--border);
      }}
      .ti-trade-item:last-child {{ border-bottom: none; }}
      .ti-trade-date {{
        font-size: 11px; color: var(--text-muted); font-weight: 600;
        text-transform: uppercase; letter-spacing: .05em; margin-bottom: 10px;
      }}
      .ti-trade-sides {{
        display: grid; grid-template-columns: 1fr 28px 1fr; gap: 8px; align-items: start;
      }}
      .ti-trade-side-label {{
        font-size: 11px; font-weight: 700; letter-spacing: .06em;
        color: var(--text-muted); margin-bottom: 6px; text-transform: uppercase;
      }}
      .ti-trade-asset {{ font-size: 13px; padding: 2px 0; line-height: 1.4; }}
      .ti-trade-asset.focus {{ font-weight: 700; }}
      .ti-trade-asset.other {{ color: var(--text-muted); }}
      .ti-trade-asset.pick {{ color: var(--text-muted); font-style: italic; }}
      .ti-trade-arrow {{ text-align: center; color: var(--text-muted); padding-top: 22px; font-size: 15px; }}
      .ti-trades-pager {{
        display: flex; align-items: center; justify-content: space-between;
        padding: 12px 20px; border-top: 1px solid var(--border); flex-shrink: 0;
      }}
      .ti-trades-pager button {{
        padding: 6px 14px; border-radius: 8px;
        border: 1px solid var(--border); background: var(--card);
        color: var(--text); font-size: 13px; cursor: pointer;
      }}
      .ti-trades-pager button:disabled {{ opacity: .4; cursor: default; }}
      #tiTradesPagerInfo {{ font-size: 13px; color: var(--text-muted); }}
      @media (max-width: 480px) {{
        .ti-trades-modal {{ border-radius: 12px 12px 0 0; max-height: 90vh; align-self: flex-end; width: 100%; }}
        #tiTradesOverlay {{ align-items: flex-end !important; }}
      }}
    </style>

    <script>
    (function() {{
      const TI_SEASON = {season};
      const TI_HAS_PREMIUM = {_has_premium_str};
      const TI_PLATFORM = '{platform}';
      const TI_LEAGUE_ID = '{league_id}';
      const TI_LEAGUE_FORMAT = TI_PLATFORM === 'espn' ? 'redraft' : TI_PLATFORM === 'sleeper' ? 'dynasty' : 'all';
      let TI_LEAGUE_TYPE = '{league_type}';
      const TI_LEAGUE_SIZE = {league_size};
      let currentPage = 1;
      let paginationData = null;
      let currentTab = 'trending';
      let currentPos = 'ALL';

      loadTIPage(1);

      // Header subtitle dynasty total: lazy-fill from the cached count
      // endpoint so no COUNT(*) runs during page render.
      fetch('/api/trade-count?format=dynasty&season=' + TI_SEASON)
        .then(r => r.ok ? r.json() : null)
        .then(d => {{
          if (d && d.count) {{
            document.querySelectorAll('[data-ti-dynasty-count]').forEach(el => {{
              el.textContent = Number(d.count).toLocaleString();
            }});
          }}
        }})
        .catch(() => {{}});

      function loadTIPage(page) {{
        if (typeof page === 'string') {{
          if (page === 'prev' && currentPage > 1) {{
            page = currentPage - 1;
          }} else if (page === 'next' && paginationData && paginationData.has_next) {{
            page = currentPage + 1;
          }} else {{
            return;
          }}
        }}
        currentPage = page;
        document.getElementById('tiLoading').style.display = '';
        document.getElementById('tiGrid').style.display = 'none';
        document.getElementById('tiPagination').style.display = 'none';
        fetch('/api/trade-intel/trending?season=' + TI_SEASON + '&page=' + page + '&league_type=' + TI_LEAGUE_TYPE + '&league_size=' + TI_LEAGUE_SIZE + '&platform=' + encodeURIComponent(TI_PLATFORM) + '&league_id=' + encodeURIComponent(TI_LEAGUE_ID))
          .then(r => r.json())
          .then(data => {{
            if (data.error) throw new Error(data.error);
            paginationData = data.pagination;
            document.getElementById('tiLoading').style.display = 'none';
            document.getElementById('tiGrid').style.display = '';
            updatePaginationControls();
            renderTI(data.players || []);
          }})
          .catch(() => {{
            document.getElementById('tiLoading').innerHTML =
              '<div style="color:var(--text-muted)">Trade data unavailable.</div>';
          }});
      }}

      function updatePaginationControls() {{
        if (!paginationData) return;
        if (!paginationData.total_players) {{
          document.getElementById('tiPagination').style.display = 'none';
          return;
        }}
        const prevBtn = document.getElementById('tiPrevBtn');
        const nextBtn = document.getElementById('tiNextBtn');
        const pageNumbers = document.getElementById('tiPageNumbers');
        const paginationText = document.getElementById('tiPaginationText');
        prevBtn.disabled = !paginationData.has_prev;
        nextBtn.disabled = !paginationData.has_next;
        const start = (paginationData.current_page - 1) * paginationData.per_page + 1;
        const end = Math.min(paginationData.current_page * paginationData.per_page, paginationData.total_players);
        paginationText.textContent = `Showing ${{start}}-${{end}} of ${{paginationData.total_players}} players`;
        pageNumbers.innerHTML = '';
        const maxPages = 5;
        let startPage = Math.max(1, paginationData.current_page - Math.floor(maxPages / 2));
        let endPage = Math.min(paginationData.total_pages, startPage + maxPages - 1);
        if (endPage - startPage < maxPages - 1) startPage = Math.max(1, endPage - maxPages + 1);
        for (let i = startPage; i <= endPage; i++) {{
          const pageBtn = document.createElement('button');
          pageBtn.className = 'ti-page-number' + (i === paginationData.current_page ? ' active' : '');
          pageBtn.textContent = i;
          pageBtn.onclick = () => loadTIPage(i);
          pageNumbers.appendChild(pageBtn);
        }}
        document.getElementById('tiPagination').style.display = 'flex';
      }}

      window.switchTITab = function(tab) {{
        currentTab = tab;
        document.querySelectorAll('.ti-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
        renderTI();
      }};

      // No All chip: no selection means all positions, and tapping the
      // active chip clears it back to all.
      window.filterTI = function(pos) {{
        currentPos = (pos === currentPos) ? 'ALL' : pos;
        document.querySelectorAll('.ti-pos').forEach(b => b.classList.toggle('active', b.dataset.pos === currentPos));
        loadTIPage(currentPage);
      }};

      window.switchTILeagueType = function(lt) {{
        TI_LEAGUE_TYPE = lt;
        document.querySelectorAll('#tiLeagueTypeBar .ti-lf-btn').forEach(b => b.classList.toggle('active', b.dataset.lf === lt));
        loadTIPage(1);
      }};

      function tiEsc(s) {{
        return String(s == null ? "" : s)
          .replace(/&/g, "&amp;").replace(/</g, "&lt;")
          .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
      }}

      // Market heat strip: 90d trade velocity with Heating up / Cooling off /
      // Steady trend. Same dot rule as the Trade Hub (1 dot per ~3 trades).
      function tiHeatHtml(p) {{
        const v = p.velocity || {{}};
        const n = v.recent_90d || 0;
        if (!n) return '';
        const filled = Math.min(5, Math.max(1, Math.round(n / 3)));
        let dots = '';
        for (let i = 0; i < 5; i++) dots += `<i class="${{i < filled ? 'on' : ''}}"></i>`;
        const trend = v.trend === 'heating_up'
          ? `<span class="ti-heat-trend" style="color:#16a34a;">&#8599; Heating up</span>`
          : v.trend === 'cooling_off'
            ? `<span class="ti-heat-trend" style="color:#6b7280;">&#8600; Cooling off</span>`
            : v.trend === 'steady'
              ? `<span class="ti-heat-trend" style="color:#6b7280;">&rarr; Steady</span>` : '';
        return `<div class="ti-heat"><span class="ti-heat-dots">${{dots}}</span>`
          + `<span class="ti-heat-text">Traded ${{n}}&times; in the last 90 days</span>${{trend}}</div>`;
      }}

      // Who pays what: top package shape per buyer class, from each side's
      // record at trade time. Honest empty state when trades exist but none
      // carry a usable context snapshot; silent when there are no 90d trades.
      function tiSplitHtml(p) {{
        const s = p.buyer_split || {{}};
        const row = (cls, dot, name) => {{
          const e = s[cls];
          if (!e || !e.total) return '';
          const n = e.count || 0;
          return `<div class="ti-split-row"><span class="ti-split-dot" style="background:${{dot}};"></span>`
            + `<span class="ti-split-who">${{name}}</span>`
            + `<span class="ti-split-paid">${{tiEsc(e.label)}}</span>`
            + `<span class="ti-split-n">${{n}} trade${{n === 1 ? '' : 's'}}</span></div>`;
        }};
        const rows = [row('contender', '#16a34a', 'Contenders'),
                      row('rebuilder', '#f59e0b', 'Rebuilders')].filter(Boolean);
        if (!rows.length) {{
          const n = (p.velocity && p.velocity.recent_90d) || 0;
          if (!n) return '';
          return `<div class="ti-split"><div class="ti-split-head">Who pays what</div>`
            + `<div class="ti-split-empty">Not enough recent trades to split by buyer type.</div></div>`;
        }}
        return `<div class="ti-split"><div class="ti-split-head">Who pays what</div>${{rows.join('')}}`
          + `<div class="ti-split-foot">From each side's record at trade time.</div></div>`;
      }}

      function renderTI(players = null) {{
        if (!players) {{ loadTIPage(currentPage); return; }}
        let filteredPlayers = currentPos === 'ALL' ? players : players.filter(p => p.position === currentPos);
        if (currentTab === 'heating') {{
          filteredPlayers = filteredPlayers
            .filter(p => p.velocity && p.velocity.trend === 'heating_up')
            .sort((a, b) => (b.velocity.recent_90d || 0) - (a.velocity.recent_90d || 0));
        }} else if (currentTab === 'cooling') {{
          filteredPlayers = filteredPlayers
            .filter(p => p.velocity && p.velocity.trend === 'cooling_off')
            .sort((a, b) => (b.velocity.recent_90d || 0) - (a.velocity.recent_90d || 0));
        }}
        const grid  = document.getElementById('tiGrid');
        const empty = document.getElementById('tiEmpty');
        if (filteredPlayers.length === 0) {{ grid.style.display = 'none'; empty.style.display = ''; return; }}
        empty.style.display = 'none';
        grid.style.display = '';
        grid.innerHTML = filteredPlayers.map(p => {{
          const name   = p.name || 'Unknown';
          const pos    = p.position || '?';
          const team   = p.team || '?';
          const cnt7   = p.trade_count_7d  || 0;
          const cnt30  = p.trade_count_30d || 0;
          const cntAll = p.trade_count_all || 0;
          const market = p.market_value != null ? p.market_value.toFixed(1) : '-';
          const trend  = p.market_trend;
          const chipBg = '#3b82f620', chipColor = '#3b82f6', chipText = cntAll + ' trades';
          let momentumHtml = '';
          if (trend != null) {{
            if (trend >= 5) momentumHtml = '<span style="color:#10b981;">▲</span> Rising';
            else if (trend <= -5) momentumHtml = '<span style="color:#ef4444;">▼</span> Falling';
          }}
          const player_json = JSON.stringify(p).replace(/&/g, '&amp;').replace(/"/g, '&quot;');
          return `<div class="ti-card" data-player="${{player_json}}" onclick="openTIPlayerCard(${{p.player_id}}, '${{(p.name || '').replace(/'/g, "\\'")}}', ${{(p.is_rookie && p.is_rookie !== 'False') ? 'true' : 'false'}})">
            <div class="ti-card-top">
              <div>
                <div class="ti-name">${{name}}</div>
                <div class="ti-meta">${{pos}} · ${{team}}</div>
              </div>
              <div class="ti-chip" style="background:${{chipBg}};color:${{chipColor}};">${{chipText}}</div>
            </div>
            <div class="ti-divider"></div>
            <div class="ti-row"><span class="ti-row-label">Market</span><span class="ti-row-val">${{market}}</span></div>
            <div class="ti-row"><span class="ti-row-label">Trades 7d/30d</span><span class="ti-row-val">${{cnt7}} / ${{cnt30}}</span></div>
            ${{momentumHtml ? `<div class="ti-momentum">${{momentumHtml}}</div>` : ''}}
            ${{tiHeatHtml(p)}}
            ${{tiSplitHtml(p)}}
            ${{p.why_line ? `<div class="th-why"><span class="th-why-lbl">Why this</span><span>${{tiEsc(p.why_line)}}</span></div>` : ''}}
          </div>`;
        }}).join('');
      }}

      const _tiTrades = {{ player: null, page: 1, leagueFilter: 'all', total: 0, totalPages: 1 }};

      window.openTITradesModal = function(playerData) {{
        if (!TI_HAS_PREMIUM) {{ showPaywall('trade-history'); return; }}
        _tiTrades.player = playerData;
        _tiTrades.page = 1;
        _tiTrades.leagueFilter = 'all';
        document.getElementById('tiTradesName').textContent = playerData.name || 'Player';
        const pos  = playerData.position || '';
        const team = playerData.team || '';
        const cnt  = playerData.trade_count_all;
        const cntTxt = cnt ? ` · ${{cnt}} trades tracked` : '';
        document.getElementById('tiTradesMeta').textContent = [pos, team].filter(Boolean).join(' · ') + cntTxt;
        // Embedded hub only: the modal carries the Who pays what split
        // (the container is not rendered on the standalone page), so
        // mobile hub cards can stay slim without dropping the data.
        const splitBox = document.getElementById('tiTradesSplit');
        if (splitBox) {{
          const splitHtml = tiSplitHtml(playerData);
          splitBox.innerHTML = splitHtml;
          splitBox.style.display = splitHtml ? '' : 'none';
        }}
        document.querySelectorAll('.ti-lf-btn').forEach(b => b.classList.toggle('active', b.dataset.lf === 'all'));
        const overlay = document.getElementById('tiTradesOverlay');
        overlay.style.display = 'flex';
        document.body.style.overflow = 'hidden';
        _loadTITrades(1);
      }};

      window.closeTITradesModal = function() {{
        document.getElementById('tiTradesOverlay').style.display = 'none';
        document.body.style.overflow = '';
      }};

      window.viewTIPlayerProfile = function() {{
        const p = _tiTrades.player;
        if (!p) return;
        closeTITradesModal();
        if (p.is_rookie && p.is_rookie !== 'False') {{
          rkOpenModal(p);
        }} else {{
          const name = (p.name || '').replace(/'/g, "\\'");
          openPlayerModal(p.player_id, name, {{ tab: 'trades' }});
        }}
      }};

      window.switchTILF = function(lf) {{
        _tiTrades.leagueFilter = lf;
        document.querySelectorAll('.ti-lf-btn').forEach(b => b.classList.toggle('active', b.dataset.lf === lf));
        _loadTITrades(1);
      }};

      window.prevTITrades = function() {{ if (_tiTrades.page > 1) _loadTITrades(_tiTrades.page - 1); }};
      window.nextTITrades = function() {{ if (_tiTrades.page < _tiTrades.totalPages) _loadTITrades(_tiTrades.page + 1); }};

      function _loadTITrades(page) {{
        const p = _tiTrades.player;
        if (!p) return;
        _tiTrades.page = page;
        document.getElementById('tiTradesBody').innerHTML = '<div class="ti-trades-msg">Loading&hellip;</div>';
        document.getElementById('tiTradesPager').style.display = 'none';
        const qs = new URLSearchParams({{ season: TI_SEASON, league_type: _tiTrades.leagueFilter, page, limit: 15, league_format: TI_LEAGUE_FORMAT, platform: TI_PLATFORM, league_id: TI_LEAGUE_ID }});
        fetch(`/api/trade-intel/player-trades/${{p.player_id}}?${{qs}}`)
          .then(r => {{ if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }})
          .then(_renderTITrades)
          .catch(() => {{
            document.getElementById('tiTradesBody').innerHTML =
              '<div class="ti-trades-msg">Failed to load trades.</div>';
          }});
      }}

      function _renderTITrades(data) {{
        const body = document.getElementById('tiTradesBody');
        _tiTrades.total = data.total || 0;
        _tiTrades.totalPages = data.total_pages || 1;
        let trades = data.trades || [];
        if (TI_PLATFORM === 'espn') {{
          trades = trades.filter(t =>
            !(t.side_a || []).some(a => a.type === 'pick') &&
            !(t.side_b || []).some(a => a.type === 'pick')
          );
        }}
        if (trades.length === 0) {{
          body.innerHTML = '<div class="ti-trades-msg">No trades found for this filter.</div>';
          return;
        }}
        function assetHtml(a) {{
          if (a.type === 'pick') return `<div class="ti-trade-asset pick">${{a.name}}</div>`;
          const posTag = a.position && a.position !== '?' ? ` <span style="font-size:11px;opacity:.6;">${{a.position}}</span>` : '';
          const cls = a.is_focus ? 'focus' : 'other';
          return `<div class="ti-trade-asset ${{cls}}">${{a.name}}${{posTag}}</div>`;
        }}
        body.innerHTML = trades.map(t => {{
          const sideA = (t.side_a || []).map(assetHtml).join('');
          const sideB = (t.side_b || []).map(assetHtml).join('');
          const fmt   = t.is_superflex ? 'SF' : t.is_superflex === false ? '1QB' : '';
          const teams = t.num_teams ? `${{t.num_teams}}-team` : '';
          const ctx   = [teams, fmt].filter(Boolean).join(' ');
          const meta  = [t.date, ctx].filter(Boolean).join(' · ');
          return `<div class="ti-trade-item">
            <div class="ti-trade-date">${{meta}}</div>
            <div class="ti-trade-sides">
              <div><div class="ti-trade-side-label">Side A</div>${{sideA}}</div>
              <div class="ti-trade-arrow">&#x21C4;</div>
              <div><div class="ti-trade-side-label">Side B</div>${{sideB}}</div>
            </div>
          </div>`;
        }}).join('');
        if (_tiTrades.totalPages > 1 || _tiTrades.total > 0) {{
          document.getElementById('tiTradesPager').style.display = 'flex';
          document.getElementById('tiTradesPrev').disabled = !data.has_prev;
          document.getElementById('tiTradesNext').disabled = !data.has_next;
          document.getElementById('tiTradesPagerInfo').textContent =
            `Page ${{data.page}} of ${{data.total_pages}} · ${{data.total}} trades`;
        }}
      }}

      window.openTIPlayerCard = function(playerId, playerName, isRookie) {{
        openPlayerModal(playerId, playerName, {{ tab: 'trades' }});
      }};

      // ── Player search ─────────────────────────────────────────────
      (function() {{
        const input   = document.getElementById('tiSearchInput');
        const grid    = document.getElementById('tiGrid');
        const loading = document.getElementById('tiLoading');
        const empty   = document.getElementById('tiEmpty');
        if (!input || !grid) return;

        let _searching = false;

        let _allPlayers = null;
        let _playersLoadFailed = false;
        let _searchTimer = null;

        // _allPlayers stays null until a load SUCCEEDS: a failed pool load
        // must render as "could not load" (and stay retryable on the next
        // keystroke), never as an empty "No players found" search.
        async function ensurePlayers() {{
          if (_allPlayers) return true;
          try {{
            const res = await fetch('/api/league-players?view=search');
            if (!res.ok) throw new Error('league-players HTTP ' + res.status);
            const raw = await res.json();
            const data = Array.isArray(raw) ? raw : (raw.players || []);
            _allPlayers = data.filter(p => ['QB','RB','WR','TE'].includes(p.position));
            _playersLoadFailed = false;
            return true;
          }} catch(_) {{ _playersLoadFailed = true; return false; }}
        }}

        const posColor = p => ({{ QB:'#3b82f6', RB:'#22c55e', WR:'#f59e0b', TE:'#8b5cf6' }}[p] || '#888');

        function buildCard(p, r) {{
          const market = r.market_value != null ? r.market_value.toFixed(1) : '-';
          const cnt7   = r.trade_count_7d  || 0;
          const cnt30  = r.trade_count_30d || 0;
          const cntAll = r.trade_count_all || 0;
          const trend  = r.market_trend;
          let momentumHtml = '';
          if (trend != null) {{
            if      (trend >= 5)  momentumHtml = '<div class="ti-momentum"><span style="color:#10b981;">▲</span> Rising</div>';
            else if (trend <= -5) momentumHtml = '<div class="ti-momentum"><span style="color:#ef4444;">▼</span> Falling</div>';
          }}
          const col = posColor(p.position);
          const safeName = (p.name||'').replace(/'/g, "\\'");
          return `<div class="ti-card" style="cursor:pointer;" onclick="openTIPlayerCard(${{p.id}}, '${{safeName}}', false)">
            <div class="ti-card-top">
              <div>
                <div class="ti-name">${{p.name||p.id}}</div>
                <div class="ti-meta"><span style="color:${{col}};font-weight:600;">${{p.position}}</span> · ${{p.team||''}}</div>
              </div>
              <span class="ti-chip" style="background:#3b82f620;color:#3b82f6;">${{cntAll.toLocaleString()}} trades</span>
            </div>
            <div class="ti-divider"></div>
            <div class="ti-row"><span class="ti-row-label">Market</span><span class="ti-row-val">${{market}}</span></div>
            <div class="ti-row"><span class="ti-row-label">Trades 7d/30d</span><span class="ti-row-val">${{cnt7}} / ${{cnt30}}</span></div>
            ${{momentumHtml}}
            ${{tiHeatHtml(r)}}
            ${{tiSplitHtml(r)}}
          </div>`;
        }}

        input.addEventListener('input', async () => {{
          clearTimeout(_searchTimer);
          const q = input.value.trim().toLowerCase();
          if (q.length < 2) {{
            // Restore normal paginated view if search is cleared
            if (_searching) {{
              _searching = false;
              grid.innerHTML = '';
              grid.style.display = 'none';
              if (empty) empty.style.display = 'none';
              loadTIPage(1);
            }}
            return;
          }}
          _searching = true;
          if (loading) loading.style.display = 'none';
          if (empty)   empty.style.display   = 'none';
          const _loaded = await ensurePlayers();
          if (!_loaded || _playersLoadFailed) {{
            grid.style.display = '';
            grid.innerHTML = '<div style="color:var(--text-muted);font-size:13px;padding:12px 0;">Player list could not load. Check your connection and try again.</div>';
            return;
          }}
          const matches = (typeof brRankPlayersByName === 'function')
            ? brRankPlayersByName(_allPlayers, q, p => (p.value || 0), 8)
            : _allPlayers.filter(p => (p.name||'').toLowerCase().includes(q)).sort((a,b) => (b.value||0) - (a.value||0)).slice(0, 8);
          if (!matches.length) {{
            grid.style.display = '';
            grid.innerHTML = '<div style="color:var(--text-muted);font-size:13px;padding:12px 0;">No players found.</div>';
            return;
          }}
          grid.style.display = '';
          grid.innerHTML = matches.map(p =>
            `<div class="ti-card ti-card-loading" data-id="${{p.id}}" style="min-height:160px;display:flex;align-items:center;justify-content:center;">
              <div style="color:var(--text-muted);font-size:13px;">${{p.name}}</div>
            </div>`).join('');

          _searchTimer = setTimeout(async () => {{
            const fetches = matches.map(p =>
              fetch(`/api/trade-intel/player/${{encodeURIComponent(p.id)}}?season=${{TI_SEASON}}&league_type=${{TI_LEAGUE_TYPE}}`)
                .then(r => r.ok ? r.json() : null)
                .catch(() => null)
            );
            const results = await Promise.all(fetches);
            const cards = matches.map((p, i) => results[i] ? buildCard(p, results[i]) :
              `<div class="ti-card"><div class="ti-name">${{p.name}}</div><div class="ti-meta" style="color:var(--text-muted);margin-top:8px;">No data</div></div>`
            );
            grid.innerHTML = cards.join('');
          }}, 300);
        }});
      }})();

      window.loadTIPage = loadTIPage;

      // Targeted refresh: reload the current trending page through the
      // page's own loader (tab/position filters are applied inside
      // renderTI from the same closure state, so they are preserved).
      // Settles when the loading state clears; the loader's
      // unavailable message rejects.
      window.brPageRefresh = function() {{
        var grid = document.getElementById('tiGrid');
        if (!grid || grid.isConnected === false) {{
          delete window.brPageRefresh;
          return Promise.resolve();
        }}
        loadTIPage(currentPage);
        return new Promise(function(resolve, reject) {{
          var started = Date.now();
          var iv = setInterval(function() {{
            var loadingEl = document.getElementById('tiLoading');
            if (loadingEl && loadingEl.textContent.indexOf('Trade data unavailable') !== -1) {{
              clearInterval(iv); reject(new Error('trade intel load failed')); return;
            }}
            if (Date.now() - started > 300 && loadingEl && loadingEl.style.display === 'none') {{
              clearInterval(iv); resolve(); return;
            }}
            if (Date.now() - started > 20000) {{
              clearInterval(iv); reject(new Error('trade intel load timed out'));
            }}
          }}, 120);
        }});
      }};
    }})();
    </script>
{_ti_embedded_script}
    """
