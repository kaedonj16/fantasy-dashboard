"""
Trade-related page routes.

Routes: /trade, /trade-intel, /trade-database
Also handles: /<platform>/<season>/<league_id>/trade|trade-intel|trade-database
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from flask import Blueprint, redirect, session

from dashboard_services.subscriptions import has_premium_access, has_premium_for_viewer

logger = logging.getLogger(__name__)

trade_bp = Blueprint("trade", __name__)


# Crawlable explanatory content shown beneath the public trade calculator. Gives
# search engines (and AdSense reviewers) real text to index instead of a bare widget.
_TRADE_CALCULATOR_SEO_CONTENT = """
    <div style="background:var(--card);border:1px solid var(--border);border-radius:14px;margin-top:18px;padding:22px 24px;">

      <!-- Section bridge header -->
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:20px;">
        <i class="fa-solid fa-circle-info" style="color:var(--text-muted);font-size:13px;"></i>
        <span style="font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--text-muted);">About This Calculator</span>
      </div>

      <div>

        <!-- How it works: 3-step strip -->
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:28px;">
          <div style="background:var(--bg-alt,rgba(0,0,0,.03));border:1px solid var(--border);border-radius:12px;padding:16px 18px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
              <span style="width:28px;height:28px;border-radius:8px;background:#3b82f620;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                <i class="fa-solid fa-plus" style="color:#3b82f6;font-size:13px;"></i>
              </span>
              <span style="font-size:13px;font-weight:700;">1. Add Players</span>
            </div>
            <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.55;">
              Search for players and picks on each side of the deal using your league's scoring format.
            </p>
          </div>
          <div style="background:var(--bg-alt,rgba(0,0,0,.03));border:1px solid var(--border);border-radius:12px;padding:16px 18px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
              <span style="width:28px;height:28px;border-radius:8px;background:#8b5cf620;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                <i class="fa-solid fa-scale-balanced" style="color:#8b5cf6;font-size:13px;"></i>
              </span>
              <span style="font-size:13px;font-weight:700;">2. Compare Values</span>
            </div>
            <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.55;">
              Values are built from thousands of real Sleeper dynasty trades, not guesses.
              They still apply to ESPN, Yahoo, and MFL rosters.
            </p>
          </div>
          <div style="background:var(--bg-alt,rgba(0,0,0,.03));border:1px solid var(--border);border-radius:12px;padding:16px 18px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
              <span style="width:28px;height:28px;border-radius:8px;background:#10b98120;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                <i class="fa-solid fa-flag-checkered" style="color:#10b981;font-size:13px;"></i>
              </span>
              <span style="font-size:13px;font-weight:700;">3. Get a Verdict</span>
            </div>
            <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.55;">
              The calculator shows which side wins and by how much, updated daily as the market shifts.
            </p>
          </div>
        </div>

        <!-- Dynasty vs Redraft: two-column -->
        <div style="border-top:1px solid var(--border);padding-top:22px;margin-bottom:22px;">
          <h2 style="font-size:15px;font-weight:700;margin:0 0 14px;display:flex;align-items:center;gap:8px;">
            <i class="fa-solid fa-arrow-right-arrow-left" style="color:var(--text-muted);font-size:13px;"></i>
            Dynasty vs. Redraft Trade Values
          </h2>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
            <div style="border:1px solid var(--border);border-radius:10px;padding:14px 16px;">
              <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#3b82f6;margin-bottom:6px;">Redraft</div>
              <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.6;">
                Only this season matters. Proven veterans and high-floor producers carry the most value.
                Age is not the discount it is in dynasty: a veteran is priced on what he produces now.
              </p>
            </div>
            <div style="border:1px solid var(--border);border-radius:10px;padding:14px 16px;">
              <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#8b5cf6;margin-bottom:6px;">Dynasty</div>
              <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.6;">
                Rosters carry over year after year. Youth, long-term upside, and rookie picks
                weigh much more heavily than near-term production.
              </p>
            </div>
          </div>
          <p style="font-size:13px;color:var(--text-muted);margin:10px 0 0;line-height:1.6;">
            The calculator also supports <strong>superflex</strong> scoring, where quarterbacks jump
            dramatically in value because you can start two of them.
          </p>
        </div>

        <!-- Trade tips: 2x2 grid -->
        <div style="border-top:1px solid var(--border);padding-top:22px;margin-bottom:22px;">
          <h2 style="font-size:15px;font-weight:700;margin:0 0 14px;display:flex;align-items:center;gap:8px;">
            <i class="fa-solid fa-lightbulb" style="color:var(--text-muted);font-size:13px;"></i>
            Tips for Evaluating a Trade
          </h2>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
            <div style="display:flex;gap:10px;align-items:flex-start;">
              <span style="width:28px;height:28px;border-radius:7px;background:#f59e0b35;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">
                <i class="fa-solid fa-layer-group" style="color:#f59e0b;font-size:13px;"></i>
              </span>
              <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.6;">
                Don't trade purely by total value, roster construction matters. Two solid
                starters often beat one star plus a bench piece.
              </p>
            </div>
            <div style="display:flex;gap:10px;align-items:flex-start;">
              <span style="width:28px;height:28px;border-radius:7px;background:#ef444435;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">
                <i class="fa-solid fa-gem" style="color:#ef4444;font-size:13px;"></i>
              </span>
              <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.6;">
                Account for positional scarcity. An elite tight end or superflex QB is harder
                to replace than a mid-tier running back.
              </p>
            </div>
            <div style="display:flex;gap:10px;align-items:flex-start;">
              <span style="width:28px;height:28px;border-radius:7px;background:#3b82f635;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">
                <i class="fa-solid fa-clock-rotate-left" style="color:#3b82f6;font-size:13px;"></i>
              </span>
              <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.6;">
                In dynasty, weigh your timeline. Contenders should pay a premium for win-now
                talent; rebuilders should bank youth and picks.
              </p>
            </div>
            <div style="display:flex;gap:10px;align-items:flex-start;">
              <span style="width:28px;height:28px;border-radius:7px;background:#10b98135;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">
                <i class="fa-solid fa-magnifying-glass-chart" style="color:#10b981;font-size:13px;"></i>
              </span>
              <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.6;">
                Use real trade comparisons to sanity-check a deal, if similar trades have
                happened before, you'll see how the market actually valued them.
              </p>
            </div>
          </div>
        </div>

        <!-- How to read a result -->
        <div style="border-top:1px solid var(--border);padding-top:22px;margin-bottom:22px;">
          <h2 style="font-size:15px;font-weight:700;margin:0 0 14px;display:flex;align-items:center;gap:8px;">
            <i class="fa-solid fa-compass" style="color:var(--text-muted);font-size:13px;"></i>
            How to Read a Calculator Result
          </h2>
          <p style="font-size:13px;color:var(--text-muted);margin:0 0 10px;line-height:1.6;">
            A player's value here is a <strong>market price</strong>: what the trade market
            currently pays for him, built from real completed trades. It is not a verdict on
            the player, not a projection of his points, and not a promise that the deal in
            front of you is a good one. Prices tell you what a trade costs. They cannot tell
            you whether your roster should pay it.
          </p>
          <p style="font-size:13px;color:var(--text-muted);margin:0 0 10px;line-height:1.6;">
            That is why <strong>a fair trade can still be the wrong trade</strong>. A deal can
            balance to the point and still move your team backwards: it can leave you with
            three startable receivers and no second running back, or hand your playoff
            opponent the exact piece he was missing. Read the verdict as the price check,
            then make the roster decision yourself: who starts, who sits, and what hole
            opens up behind the players you sent away.
          </p>
          <p style="font-size:13px;color:var(--text-muted);margin:0 0 10px;line-height:1.6;">
            Consolidation is the clearest case. Trading two good players for one star
            usually <strong>loses raw value on paper</strong>, because the star's price
            rarely equals the pair's combined price, and it <strong>wins starting
            lineups</strong>, because only one of the two could start for you anyway while
            the star upgrades a slot every single week. The calculator shows you the paper
            loss honestly. Whether the lineup win is worth it depends on your bench: a
            team with real depth can pay it, a thin team is selling its insurance.
          </p>
          <p style="font-size:13px;color:var(--text-muted);margin:0;line-height:1.6;">
            When the prices land close, let your <strong>timeline</strong> break the tie. A
            contender should take the side that scores more this season, even at a small
            paper loss. A rebuilder should take the youth and the picks, even at a small
            paper loss the other way. The full method is in our guides:
            <a href="/guides/evaluating-a-trade">how to evaluate a dynasty trade</a>,
            <a href="/guides/dynasty-trade-value">how dynasty trade value works</a>, and
            <a href="/guides/using-the-trade-calculator">how to use this calculator</a>.
          </p>
        </div>

        <!-- FAQ accordion -->
        <div style="border-top:1px solid var(--border);padding-top:22px;">
          <h2 style="font-size:15px;font-weight:700;margin:0 0 14px;display:flex;align-items:center;gap:8px;">
            <i class="fa-solid fa-circle-question" style="color:var(--text-muted);font-size:13px;"></i>
            Frequently Asked Questions
          </h2>
          <div class="tc-faq">
            <details class="tc-faq-item">
              <summary class="tc-faq-q">Is the trade calculator free?</summary>
              <p class="tc-faq-a">
                Yes. The trade calculator and player trade values are free to use, no account
                required. Connecting your Sleeper, ESPN, or Yahoo league unlocks personalized
                analysis tailored to your roster and scoring settings.
              </p>
            </details>
            <details class="tc-faq-item">
              <summary class="tc-faq-q">How often are player values updated?</summary>
              <p class="tc-faq-a">
                Values refresh daily based on the latest real trades, news, and expert rankings, so
                they reflect the current market rather than a static preseason list.
              </p>
            </details>
            <details class="tc-faq-item">
              <summary class="tc-faq-q">Does it support superflex and tight-end premium?</summary>
              <p class="tc-faq-a">
                Yes. Toggle superflex to value quarterbacks correctly for two-QB formats, and switch
                between PPR, half-PPR, and standard scoring to match your league settings.
              </p>
            </details>
          </div>
        </div>

      </div>
    </div>

    <style>
      .tc-faq { display: flex; flex-direction: column; gap: 2px; }
      .tc-faq-item {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
      }
      .tc-faq-q {
        padding: 12px 16px;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        list-style: none;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        user-select: none;
        background: var(--card);
        transition: background .12s;
      }
      .tc-faq-q::-webkit-details-marker { display: none; }
      .tc-faq-q::after {
        content: '+';
        font-size: 18px;
        font-weight: 400;
        color: var(--text-muted);
        flex-shrink: 0;
        line-height: 1;
      }
      details.tc-faq-item[open] .tc-faq-q::after { content: '\2212'; }
      .tc-faq-q:hover { background: var(--bg-alt, rgba(0,0,0,.03)); }
      .tc-faq-a {
        font-size: 13px;
        color: var(--text-muted);
        line-height: 1.65;
        margin: 0;
        padding: 12px 16px 14px;
        background: var(--card);
        border-top: 1px solid var(--border);
      }
      @media (max-width: 560px) {
        .tc-tips-grid { grid-template-columns: 1fr !important; }
        .tc-format-grid { grid-template-columns: 1fr !important; }
      }
    </style>
"""


# ── Trade Calculator ───────────────────────────────────────────────────────────

@trade_bp.route("/trade")
@trade_bp.route("/<platform>/<int:season>/<league_id>/trade")
def page_trade(platform: Optional[str] = None, season: Optional[int] = None,
               league_id: Optional[str] = None):
    from app import (
        build_trade_calculator_body, get_league_ctx_from_cache,
        get_nfl_state, get_viewer_session_for_league, render_page,
        _league_is_redraft,
    )
    user_id = session.get("viewer_username") or None
    # Redirect to league-specific URL when user is logged in but hit the public /trade path
    if not league_id and user_id:
        _lid = session.get("last_league_id") or session.get("viewer_league_id") or None
        _plt = session.get("last_platform") or session.get("viewer_platform") or "sleeper"
        _ssn = session.get("last_season") or session.get("viewer_season") or None
        if _lid and _ssn:
            from flask import redirect as _redir
            return _redir(f"/{_plt}/{_ssn}/{_lid}/trade", 302)
    if league_id:
        ctx = get_league_ctx_from_cache(platform, league_id, season)
        league_id_safe = ctx.get("league_id") or league_id
        season_safe = int(ctx.get("season") or season or datetime.now().year)
        num_teams = ctx.get("total_rosters") or None
        _ss = ctx.get("scoring_settings") or {}
        rec = float(_ss.get("rec") or 0)
        scoring_format = "ppr" if rec >= 1.0 else "half" if rec >= 0.5 else "std"
        # Auto-apply the league's TE-premium bonus (Sleeper bonus_rec_te) so TE values
        # reflect the actual scoring without the user having to set it manually.
        te_premium = float(_ss.get("bonus_rec_te") or 0)
        viewer = get_viewer_session_for_league(
            ctx.get("users") or [], ctx.get("rosters") or [],
            platform, league_id, season,
        )
        viewer_roster_id = viewer.get("viewer_roster_id") or ""
        has_premium = has_premium_for_viewer(user_id, session.get("viewer_user_id"), league_id, platform or "sleeper", season)
        _rp = ctx.get("roster_positions") or []
        from utils.lineup_slots import is_superflex_lineup
        _is_sf = is_superflex_lineup(_rp)
        scoring_type = "redraft" if _league_is_redraft(ctx) else "dynasty"
        body = build_trade_calculator_body(league_id_safe, season_safe, num_teams=num_teams,
                                           scoring_format=scoring_format,
                                           viewer_roster_id=viewer_roster_id,
                                           has_premium=has_premium,
                                           is_superflex=_is_sf,
                                           te_premium=te_premium,
                                           platform=platform,
                                           scoring_type=scoring_type)
    else:
        state = get_nfl_state() or {}
        current_season = int(state.get("season") or datetime.now().year)
        has_premium = has_premium_access(user_id, None, "sleeper")
        body = build_trade_calculator_body(None, current_season, has_premium=has_premium,
                                           seo_footer=_TRADE_CALCULATOR_SEO_CONTENT,
                                           include_public_editorial=True)

    return render_page(
        "Fantasy Football Trade Calculator - Dynasty & Redraft Trade Values | BR Fantasy",
        league_id, "trade", body, platform, season,
        description=(
            "Free fantasy football trade calculator. Compare any trade with dynasty and "
            "redraft player values built from thousands of real Sleeper trades. "
            "Get instant verdicts, superflex values, and pick valuations."
        ),
    )


# ── Trade Intelligence ─────────────────────────────────────────────────────────



@trade_bp.route("/<platform>/<int:season>/<league_id>/trade-intel")
def page_trade_intel(platform: str, season: int, league_id: str):
    """Trade Intel now lives in the Trade Hub (Market Intel tab)."""
    return redirect(f"/{platform}/{season}/{league_id}/trade?tab=hub&subtab=market-intel", code=302)


@trade_bp.route("/trade-intel")
def page_trade_intel_guest():
    """Trade Intel now lives in the Trade Hub (Market Intel tab)."""
    return redirect("/trade?tab=hub&subtab=market-intel", code=302)


# ── Trade Database ─────────────────────────────────────────────────────────────

def _trade_db_default_format(platform: str, season: int, league_id: Optional[str]) -> str:
    """Default the Trade DB dynasty/redraft toggle from the open league."""
    if not league_id:
        return "all"
    try:
        from app import _league_is_redraft, get_league_ctx_from_cache
        ctx = get_league_ctx_from_cache(platform, league_id, season) or {}
        if not ctx:
            return "all"
        return "redraft" if _league_is_redraft(ctx) else "dynasty"
    except Exception:
        logger.debug("trade-db default format lookup failed", exc_info=True)
        return "all"


@trade_bp.route("/<platform>/<int:season>/<league_id>/trade-database")
def page_trade_database(platform: str, season: int, league_id: str):
    from app import render_page
    _tdb_fmt = _trade_db_default_format(platform, season, league_id)
    _tdb_all = " active" if _tdb_fmt == "all" else ""
    _tdb_dyn = " active" if _tdb_fmt == "dynasty" else ""
    _tdb_rd = " active" if _tdb_fmt == "redraft" else ""
    _tdb_lid = league_id or ""
    body_html = f"""
    <div class="card central tdb-page-card">
      <div class="card-header tdb-page-header">
        <h1 class="page-head-title">Trade Database</h1>
        <p class="tdb-page-sub page-head-sub"><span data-trade-count>…</span> real Sleeper trades indexed</p>
      </div>
      <div class="card-body tdb-page-body">

        <div class="tdb-toolbar">
          <div class="tdb-sides-row tdb-search-card">
            <div class="tdb-side-wrap">
              <div class="tdb-side-label">Side A<span id="tdbSideACount" class="tdb-side-count" style="display:none;"></span></div>
              <div id="tdbSideAChip" class="tdb-chip-area" style="display:none;"></div>
              <div class="tdb-search-outer">
                <input id="tdbSideASearch" type="text" placeholder="Search player or pick…" class="tdb-search" autocomplete="off">
                <div id="tdbSideADropdown" class="tdb-dropdown" style="display:none;"></div>
              </div>
            </div>
            <div class="tdb-sep-wrap">
              <div class="tdb-side-label tdb-sep-spacer" aria-hidden="true">&nbsp;</div>
              <div class="tdb-sep-btn-row">
                <button type="button" class="tdb-side-sep" onclick="tdbSwapSides()" aria-label="Swap sides" title="Swap sides"><i class="fa-solid fa-arrow-right-arrow-left" aria-hidden="true"></i></button>
              </div>
            </div>
            <div class="tdb-side-wrap">
              <div class="tdb-side-label">Side B<span id="tdbSideBCount" class="tdb-side-count" style="display:none;"></span></div>
              <div id="tdbSideBChip" class="tdb-chip-area" style="display:none;"></div>
              <div class="tdb-search-outer">
                <input id="tdbSideBSearch" type="text" placeholder="Search player or pick…" class="tdb-search" autocomplete="off">
                <div id="tdbSideBDropdown" class="tdb-dropdown" style="display:none;"></div>
              </div>
            </div>
          </div>
          <div class="tdb-filter-row">
            <div class="tdb-fgroup">
              <div class="tdb-fgroup-label">Format</div>
              <div class="otc-day-filters tdb-seg tdb-lt-filters">
                <button class="otc-day-filter tdb-lt active" data-lt="all" onclick="tdbFilter('all')">All</button>
                <button class="otc-day-filter tdb-lt" data-lt="1qb" onclick="tdbFilter('1qb')">1QB</button>
                <button class="otc-day-filter tdb-lt" data-lt="sf"  onclick="tdbFilter('sf')">SF</button>
              </div>
            </div>
            <div class="tdb-fgroup">
              <div class="tdb-fgroup-label">League type</div>
              <div class="otc-day-filters tdb-seg tdb-lf-filters">
                <button class="otc-day-filter tdb-lf{_tdb_all}" data-lf="all" onclick="tdbFormatFilter('all')">All</button>
                <button class="otc-day-filter tdb-lf{_tdb_dyn}" data-lf="dynasty" onclick="tdbFormatFilter('dynasty')">Dynasty</button>
                <button class="otc-day-filter tdb-lf{_tdb_rd}" data-lf="redraft" onclick="tdbFormatFilter('redraft')">Redraft</button>
                <button class="otc-day-filter tdb-lf" data-lf="keeper" onclick="tdbFormatFilter('keeper')">Keeper</button>
              </div>
            </div>
            <div class="tdb-fgroup">
              <div class="tdb-fgroup-label">Trades within</div>
              <div class="otc-day-filters tdb-seg tdb-tr-filters">
                <button class="otc-day-filter tdb-tr active" data-tr="all" onclick="tdbRangeFilter('all')">All season</button>
                <button class="otc-day-filter tdb-tr" data-tr="7d" onclick="tdbRangeFilter('7d')">7D</button>
                <button class="otc-day-filter tdb-tr" data-tr="30d" onclick="tdbRangeFilter('30d')">30D</button>
                <button class="otc-day-filter tdb-tr" data-tr="90d" onclick="tdbRangeFilter('90d')">90D</button>
              </div>
            </div>
          </div>
        </div>

        <div id="tdbStatus" class="tdb-status"></div>
        <div class="tdb-results-line">
          <div id="tdbSummary" class="tdb-summary"></div>
          <div class="tdb-sort-inline">
            <label class="tdb-fgroup-label" for="tdbSort">Sort</label>
            <select id="tdbSort" class="tdb-sort" onchange="tdbSortChange(this.value)">
              <option value="date_desc">Newest first</option>
              <option value="date_asc">Oldest first</option>
              <option value="value_desc">Value: high to low</option>
              <option value="value_asc">Value: low to high</option>
            </select>
          </div>
        </div>
        <div id="tdbList"   class="tdb-list"></div>

        <div id="tdbLoading" class="tdb-loading" style="display:none;">
          <div class="tdb-skeleton-grid" id="tdbSkeletonGrid"></div>
        </div>

        <div id="tdbPagination" class="ti-pagination" style="display:none;">
          <div class="ti-pagination-info">
            <span id="tdbPaginationText">Showing 1-20 of 100 trades</span>
          </div>
          <div class="ti-pagination-controls">
            <button id="tdbPrevBtn" class="ti-pagination-btn" onclick="loadTDBPage('prev')" disabled>
              <i class="fa-solid fa-chevron-left"></i> Previous
            </button>
            <div id="tdbPageNumbers" class="ti-page-numbers"></div>
            <button id="tdbNextBtn" class="ti-pagination-btn" onclick="loadTDBPage('next')" disabled>
              Next <i class="fa-solid fa-chevron-right"></i>
            </button>
          </div>
        </div>

      </div>
    </div>

    <style>
      /* Trade DB page layout: wider on desktop for the 2-col card grid */
      .tdb-page-card {{ max-width: 960px; }}
      @media(min-width: 1100px) {{ .tdb-page-card {{ max-width: 1100px; }} }}
      .tdb-page-header {{
        border-bottom: 1px solid var(--border);
        padding-bottom: 16px; margin-bottom: 0;
      }}
      .tdb-page-header h2 {{ margin: 0 0 4px; font-size: 22px; }}
      .tdb-page-sub {{ margin: 0; }}
      .tdb-summary {{ font-size: 13px; color: var(--text-muted); margin: 0; }}
      /* Results line: the count on the left, Sort as a compact inline
         control on the right (moved out of the filter panel). */
      .tdb-results-line {{
        display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
        margin: 0 0 10px;
      }}
      .tdb-sort-inline {{ margin-left: auto; display: flex; align-items: center; gap: 8px; }}
      .tdb-page-body {{ padding-top: 20px; }}
      /* Skeleton loading for trade cards */
      .tdb-loading {{ padding: 8px 0; }}
      .tdb-skeleton-grid {{
        display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;
      }}
      @media(max-width: 600px) {{ .tdb-skeleton-grid {{ grid-template-columns: 1fr; }} }}
      .tdb-skeleton-card {{
        border: 1px solid var(--border); border-radius: 12px;
        overflow: hidden; background: var(--card);
      }}
      .tdb-skeleton-head {{
        height: 34px; border-bottom: 1px solid var(--border);
        background: var(--bg-alt, rgba(0,0,0,.03));
      }}
      .tdb-skeleton-body {{ display: grid; grid-template-columns: 1fr 28px 1fr; min-height: 96px; }}
      .tdb-skeleton-col {{ padding: 12px 14px; display: flex; flex-direction: column; gap: 8px; }}
      .tdb-skeleton-line {{
        height: 14px; border-radius: 4px;
        background: linear-gradient(90deg, var(--bg-alt) 25%, var(--border) 50%, var(--bg-alt) 75%);
        background-size: 200% 100%;
        animation: tdb-skeleton-shimmer 1.2s infinite;
      }}
      .tdb-skeleton-line.short {{ width: 60%; }}
      @keyframes tdb-skeleton-shimmer {{
        0% {{ background-position: 200% 0; }}
        100% {{ background-position: -200% 0; }}
      }}
      /* One unified toolbar card (cleaned-up control panel, 2026-12-20):
         the two sides form ONE joined unit with the swap button centered
         on the divider between them, then a hairline divider and one row
         of labeled filter groups that all share the single .tdb-seg
         segmented template. Sort no longer lives in the panel; it sits
         on the results line above the trade grid. Padding and gaps are
         tightened throughout so the panel stays compact on phones. */
      .tdb-toolbar {{
        display: block; margin-bottom: 16px;
        background: var(--card); border: 1px solid var(--border);
        border-radius: 14px; padding: 12px;
        box-shadow: 0 1px 3px rgba(18,45,75,.05);
      }}
      .tdb-sides-row {{
        display: flex; gap: 0; flex: 1; min-width: 0; flex-wrap: nowrap;
        align-items: stretch;
      }}
      /* Two-sided search row: lives inside the toolbar card, so it carries
         no card chrome of its own. */
      .tdb-sides-row.tdb-search-card {{
        background: transparent; border: none;
        border-radius: 0; padding: 0; align-items: stretch;
      }}
      .tdb-side-wrap {{
        flex: 1; min-width: 160px; display: flex; flex-direction: column; gap: 6px;
      }}
      .tdb-side-label {{
        font-size: 11px; font-weight: 700; text-transform: uppercase;
        letter-spacing: .05em; color: var(--text-muted);
      }}
      .tdb-side-count {{
        margin-left: 6px; font-weight: 600; text-transform: none;
        letter-spacing: 0; color: var(--accent, #60a5fa);
      }}
      /* Swap button: a navy filled button centered on the divider
         between the two sides. The wrapper mirrors the side column
         (hidden label spacer + a flex row), so the button centers on
         the search INPUT row instead of floating up at the label row,
         and its negative margins pull it to zero net width so it
         overlaps both sides equally and sits ON the seam. The card
         colored ring in the shadow keeps the navy disc readable in
         light and dark mode alike. */
      .tdb-sep-wrap {{
        flex-shrink: 0; position: relative; z-index: 2;
        width: 36px; margin: 0 -18px;
        display: flex; flex-direction: column; gap: 6px;
      }}
      .tdb-sep-spacer {{ visibility: hidden; }}
      .tdb-sep-btn-row {{
        flex: 1; display: flex; align-items: center; justify-content: center;
      }}
      .tdb-side-sep {{
        flex-shrink: 0;
        width: 36px; height: 36px; padding: 0;
        display: flex; align-items: center; justify-content: center;
        border: 1px solid #122d4b; border-radius: 50%;
        background: #122d4b; color: #fff;
        box-shadow: 0 0 0 2px var(--card), 0 2px 8px rgba(18,45,75,.35);
        font-size: 15px; line-height: 1; cursor: pointer; font-family: inherit;
        transition: background-color .15s ease, color .15s ease, border-color .15s ease;
      }}
      .tdb-side-sep:hover {{ background: var(--accent, #38bdf8); border-color: var(--accent, #38bdf8); color: #122d4b; }}
      .tdb-side-sep:focus-visible {{ outline: 2px solid var(--accent, #38bdf8); outline-offset: 2px; }}
      .tdb-search-outer {{
        position: relative;
        border: 1px solid var(--border); border-radius: 8px;
        background: var(--card);
      }}
      .tdb-search {{
        width: 100%; padding: 9px 12px; border: none !important; background: transparent;
        color: var(--text); font-size: 15px; outline: none; box-sizing: border-box;
        border-radius: 8px; appearance: none;
      }}
      .tdb-search-outer:focus-within {{ border-color: var(--accent, #3b82f6); }}
      .tdb-dropdown {{
        position: absolute; top: 100%; left: 0; right: 0;
        background: var(--card); border: 1px solid var(--border);
        border-radius: 0 0 8px 8px; z-index: 100; max-height: 240px;
        overflow-y: auto; box-shadow: 0 4px 16px rgba(0,0,0,.15);
      }}
      .tdb-dropdown-item {{
        padding: 8px 12px; cursor: pointer; display: flex;
        align-items: center; gap: 8px;
        border-bottom: 1px solid var(--border);
      }}
      .tdb-dropdown-item:last-child {{ border-bottom: none; }}
      .tdb-dropdown-item:hover {{ background: var(--bg-alt); }}
      .tdb-di-hs {{ width: 26px; height: 26px; }}
      .tdb-di-main {{ display: flex; flex-direction: column; min-width: 0; }}
      .tdb-di-name {{ font-size: 15px; font-weight: 600; color: var(--text); }}
      .tdb-di-pos {{ font-size: 11px; color: var(--text-muted); margin-top: 1px; }}
      /* Selected assets: one full player row per asset (headshot, name,
         position · team · age, remove x). No value and no side total:
         a selection here is a search filter, not a trade offer. */
      .tdb-chip-area {{ display: flex; flex-direction: column; gap: 6px; }}
      .tdb-chip {{
        display: flex; align-items: center; gap: 8px;
        background: var(--bg-alt); color: var(--text);
        border: 1px solid var(--border);
        border-radius: var(--radius-pill); padding: 5px 8px 5px 5px;
      }}
      .tdb-sel-hs {{ width: 30px; height: 30px; }}
      .tdb-chip-main {{ display: flex; flex-direction: column; min-width: 0; flex: 1; }}
      .tdb-chip-name {{
        font-size: 14px; font-weight: 700; color: var(--text); line-height: 1.15;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }}
      .tdb-chip-sub {{ font-size: 11px; color: var(--text-muted); margin-top: 1px; letter-spacing: .02em; }}
      .tdb-chip-x {{
        background: none; border: none; cursor: pointer; flex-shrink: 0;
        color: var(--text-muted); font-size: 14px; line-height: 1;
        padding: 4px; opacity: .7;
      }}
      .tdb-chip-x:hover {{ opacity: 1; }}
      .tdb-filter-row {{
        display: flex; gap: 20px; align-items: flex-end; flex-wrap: wrap;
        margin-top: 10px; padding-top: 10px;
        border-top: 1px solid color-mix(in srgb, var(--border) 55%, transparent);
      }}
      .tdb-fgroup {{ display: flex; flex-direction: column; gap: 5px; }}
      .tdb-fgroup-label {{
        font-size: 11px; font-weight: 700; text-transform: uppercase;
        letter-spacing: .05em; color: var(--text-muted);
      }}
      /* ONE shared segmented template for Format, League type and Trades
         within: same height, same radius token, same gaps everywhere. */
      .tdb-seg {{ display: flex; gap: 6px; }}
      .tdb-seg > button {{
        height: 38px; min-height: 38px; padding: 0 14px;
        border-radius: var(--radius-pill); font-size: 13px;
      }}
      .tdb-sort {{
        padding: 5px 8px; border-radius: 8px; border: 1px solid var(--border);
        background: var(--card); color: var(--text); font-size: 13px; font-weight: 600;
        cursor: pointer; outline: none; height: 32px;
      }}
      .tdb-sort:hover {{ border-color: var(--accent, #3b82f6); }}
      .tdb-status {{ font-size: 13px; color: var(--text-muted); margin-bottom: 8px; min-height: 16px; }}
      .tdb-list {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
      @media(max-width: 600px) {{ .tdb-list {{ grid-template-columns: 1fr; }} }}
      .tdb-card {{
        border: 1px solid var(--border); border-radius: 14px;
        overflow: hidden; background: var(--card);
        display: flex; flex-direction: column;
        box-shadow: 0 1px 3px rgba(18,45,75,.05);
      }}
      /* Meta line: relative date (bold) then league context, dot-separated.
         No badges, no Team A/B labels, no footer (approved side-by-side mock). */
      .tdb-card-head {{
        padding: 10px 14px 8px;
        border-bottom: 1px solid color-mix(in srgb, var(--border) 55%, transparent);
      }}
      .tdb-meta {{
        display: block; font-size: 12px; color: var(--text-muted);
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }}
      .tdb-when {{ color: var(--text); font-weight: 700; }}
      .tdb-dot {{ margin: 0 5px; opacity: .5; }}
      /* Two asset columns at EVERY width (the old <=480px stacking is gone):
         a circled swap badge sits in the fixed middle track. */
      .tdb-card-body {{ display: grid; grid-template-columns: 1fr 28px 1fr; padding: 11px 14px 12px; align-items: start; }}
      .tdb-col {{ display: flex; flex-direction: column; gap: 10px; min-width: 0; }}
      .tdb-swap {{
        align-self: center; justify-self: center;
        width: 24px; height: 24px; border: 1px solid var(--border); border-radius: 50%;
        background: var(--bg-alt, rgba(0,0,0,.03)); color: var(--text-muted);
        font-size: 12px; display: flex; align-items: center; justify-content: center;
      }}
      .tdb-asset {{ display: flex; gap: 8px; align-items: center; min-width: 0; }}
      /* Headshots everywhere on this page (trade rows, selected rows,
         search suggestions): boxy rounded-square frame, NO background
         fill behind the photo (transparent container), and a 1px border
         in the theme line color, in light and dark mode alike. */
      .tdb-hs {{
        position: relative; width: 31px; height: 31px; border-radius: var(--radius-pill);
        background: transparent; flex-shrink: 0; overflow: hidden;
        border: 1px solid var(--border); box-sizing: border-box;
      }}
      .tdb-hs-init {{
        position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
        font-size: 10px; font-weight: 800; color: #33526f;
      }}
      [data-theme="dark"] .tdb-hs-init {{ color: #9fc3e8; }}
      .tdb-hs img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: top; }}
      .tdb-hs-def img {{ object-fit: contain; object-position: center; padding: 3px; box-sizing: border-box; }}
      .tdb-a-main {{ display: flex; flex-direction: column; min-width: 0; }}
      .tdb-a-name {{
        font-size: 14px; font-weight: 700; color: var(--text); line-height: 1.15;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }}
      .tdb-asset.tdb-match .tdb-a-name {{ color: var(--accent, #3b82f6); font-weight: 800; }}
      .tdb-a-sub {{ font-size: 11px; color: var(--text-muted); margin-top: 1px; letter-spacing: .02em; }}
      .tdb-pick-ic {{
        width: 31px; height: 31px; border-radius: var(--radius-pill); background: #3c4f63; color: #fff;
        display: flex; align-items: center; justify-content: center;
        font-size: 13px; font-weight: 800; flex-shrink: 0;
      }}
      .tdb-pick-ic.r1 {{ background: linear-gradient(145deg, #a8842a, #8a6d1f); color: #fde68a; }}
      /* Analyze bar: pinned to the card bottom via margin-top:auto so bars
         align in a flat row across equal-height cards (the 2026-10-08
         footer-pinning rule, carried over to the new action bar). Opens the
         trade calculator preloaded with both sides (?a=&b=&ap=&bp=). */
      .tdb-analyze {{
        margin: auto 12px 12px;
        background: #122d4b; color: #fff; border-radius: 9px;
        padding: 9px; font-size: 13px; font-weight: 700; letter-spacing: .01em;
        display: flex; align-items: center; justify-content: center; gap: 7px;
        text-decoration: none;
      }}
      .tdb-analyze:hover {{ background: #1a3d63; color: #fff; }}
      [data-theme="dark"] .tdb-analyze {{ background: #1e3a56; }}
      [data-theme="dark"] .tdb-analyze:hover {{ background: #274b70; }}
      @media(max-width: 600px) {{
        .tdb-toolbar {{ padding: 10px; margin-bottom: 12px; }}
        .tdb-sides-row {{ flex-direction: column; gap: 20px; width: 100%; flex-wrap: nowrap; }}
        .tdb-side-wrap {{ min-width: 0; width: 100%; flex: none; }}
        .tdb-search-outer {{ width: 100%; box-sizing: border-box; }}
        .tdb-chip-area {{ gap: 6px; min-height: 0; }}
        /* Stacked sides: the swap button sits in the 20px seam between
           the two side blocks, overlapping each block's edge by 5px
           (negative vertical margins cancel the seam back out, so the
           button adds no net height and never covers input text). */
        .tdb-sep-wrap {{ flex-direction: row; align-self: center; width: auto; height: 36px; margin: -28px auto; }}
        .tdb-sep-spacer {{ display: none; }}
        .tdb-sep-btn-row {{ flex: none; }}
        .tdb-side-sep {{ transform: rotate(90deg); font-size: 14px; }}
        .tdb-filter-row {{ gap: 12px; margin-top: 10px; padding-top: 10px; }}
        .tdb-fgroup {{ width: 100%; }}
        .tdb-seg {{ width: 100%; display: flex; }}
        .tdb-seg > button {{ flex: 1; text-align: center; white-space: nowrap; padding: 0 6px; }}
        .tdb-sort-inline {{ margin-left: auto; }}
      }}
      /* ── Pagination (matches site-wide style) ── */
      .ti-pagination {{
        display: flex; justify-content: space-between; align-items: center;
        margin: 20px 0; padding: 12px 0; border-top: 1px solid var(--border);
      }}
      .ti-pagination-info {{ font-size: 13px; color: var(--text-muted); }}
      .ti-pagination-controls {{ display: flex; align-items: center; gap: 12px; }}
      .ti-pagination-btn {{
        padding: 6px 12px; border: 1px solid var(--border); border-radius: 6px;
        background: var(--card); color: var(--text); cursor: pointer;
        font-size: 13px; font-weight: 500; transition: transform .15s ease,opacity .15s ease,background-color .15s ease,color .15s ease,border-color .15s ease,box-shadow .15s ease;
        display: flex; align-items: center; gap: 4px;
      }}
      .ti-pagination-btn:hover:not(:disabled) {{ background: var(--bg-alt); border-color: var(--accent, #3b82f6); }}
      .ti-pagination-btn:disabled {{ opacity: .5; cursor: not-allowed; }}
      .ti-page-numbers {{ display: flex; gap: 4px; }}
      .ti-page-number {{
        padding: 4px 8px; border: 1px solid var(--border); border-radius: 4px;
        background: var(--card); color: var(--text); cursor: pointer;
        font-size: 13px; font-weight: 500; min-width: 28px; text-align: center;
      }}
      .ti-page-number:hover {{ background: var(--bg-alt); }}
      .ti-page-number.active {{
        background: var(--accent, #3b82f6); color: #fff;
        border-color: var(--accent, #3b82f6); font-weight: 700;
      }}
    </style>

    <script>
    (function() {{
      const TDB_SEASON = {season};
      const TDB_PLATFORM = '{platform}';
      const TDB_LEAGUE_ID = '{_tdb_lid}';
      let currentPage = 1;
      let paginationData = null;
      let leagueType = 'all';
      let leagueFormat = '{_tdb_fmt}';
      let timeRange = 'all'; // all | 7d | 30d | 90d
      let tdbSort = 'date_desc'; // date_desc | date_asc | value_desc | value_asc
      // Latest-wins request handling: a new filter change aborts the in-flight
      // trade search instead of being silently dropped (the old `loading`
      // guard left stale single-side results on screen with both chips set
      // when the Side B player was added while the Side A request was in flight).
      let tdbAbort = null;
      let selectedA = []; // [{{ id, name }}, ...]
      let selectedB = [];
      let tdbAllPlayers = null;
      let tdbPlayersPromise = null;

      const listEl   = document.getElementById('tdbList');
      const statusEl = document.getElementById('tdbStatus');

      // Header subtitle trade total: lazy-fill from the cached count
      // endpoint so no COUNT(*) runs during page render.
      fetch('/api/trade-count')
        .then(r => r.ok ? r.json() : null)
        .then(d => {{
          if (d && d.count) {{
            document.querySelectorAll('[data-trade-count]').forEach(el => {{
              el.textContent = Number(d.count).toLocaleString();
            }});
          }}
        }})
        .catch(() => {{}});

      const TDB_FORMAT_LABELS = {{ all: 'All formats', dynasty: 'Dynasty', redraft: 'Redraft', keeper: 'Keeper' }};
      const TDB_RANGE_LABELS  = {{ all: 'All season', '7d': 'Last 7 days', '30d': 'Last 30 days', '90d': 'Last 90 days' }};
      function updateTDBSummary(total) {{
        const el = document.getElementById('tdbSummary');
        if (!el) return;
        const fmt = TDB_FORMAT_LABELS[leagueFormat] || 'All formats';
        const rng = TDB_RANGE_LABELS[timeRange] || 'All season';
        el.textContent = `${{Number(total || 0).toLocaleString()}} trades · ${{fmt}} · ${{rng}}`;
      }}

      const initQ = new URLSearchParams(window.location.search).get('q') || '';

      loadTDBPage(1);

      async function ensureTDBPlayers() {{
        if (tdbAllPlayers) return tdbAllPlayers;
        if (!tdbPlayersPromise) {{
          // Fetch a compact list; server-side `q` filtering is used per keystroke
          // via tdbSearchPlayers() below, so we only need a small initial set
          // for the dropdown. Use limit to keep the payload small.
          tdbPlayersPromise = fetch('/api/players?limit=100')
            .then(r => r.json())
            .then(data => {{ tdbAllPlayers = Array.isArray(data) ? data : (data.players || []); return tdbAllPlayers; }});
        }}
        return tdbPlayersPromise;
      }}

      async function tdbSearchPlayers(q) {{
        // Server-side search: returns top matches without downloading the full list
        try {{
          const r = await fetch('/api/players?q=' + encodeURIComponent(q) + '&limit=15');
          const data = await r.json();
          return Array.isArray(data) ? data : (data.players || []);
        }} catch (e) {{
          return [];
        }}
      }}

      function tdbScore(name, q) {{
        if (!name || !q) return 0;
        const n = name.toLowerCase(), query = q.toLowerCase();
        if (n === query) return 4;
        if (n.startsWith(query)) return 3;
        if (n.includes(' ' + query)) return 2;
        if (n.includes(query)) return 1;
        return 0;
      }}

      // Avatar for a selected asset: picks keep their round tile (in the
      // shared boxy radius), players and defenses reuse the same boxy,
      // background-free, bordered headshot frame as the trade rows.
      function tdbSelAvatar(p) {{
        if (p.pick) {{
          const rnd = parseInt(p.pickRound, 10) || 0;
          return `<span class="tdb-pick-ic${{rnd === 1 ? ' r1' : ''}}">${{rnd || '?'}}</span>`;
        }}
        const posU = String(p.position || '').toUpperCase();
        const isDef = posU === 'DEF' || posU === 'DST';
        const defTeam = isDef ? tdbCanonTeam(p.team || p.id) : '';
        if (isDef && defTeam) {{
          return `<span class="tdb-hs tdb-hs-def tdb-sel-hs"><img loading="lazy" alt="" src="/static/images/team_logos/${{encodeURIComponent(defTeam)}}.png" data-team="${{tdbEsc(defTeam)}}" data-init="${{tdbInitials(p.name)}}" onerror="tdbDefFallback(this)"></span>`;
        }}
        if (p.id) {{
          return `<span class="tdb-hs tdb-sel-hs">${{tdbPlayerImg(p, String(p.id), p.name)}}</span>`;
        }}
        return `<span class="tdb-hs tdb-sel-hs"><span class="tdb-hs-init">${{tdbInitials(p.name)}}</span></span>`;
      }}

      function renderTDBChips(side) {{
        const arr      = side === 'A' ? selectedA : selectedB;
        const chipArea = document.getElementById(side === 'A' ? 'tdbSideAChip' : 'tdbSideBChip');
        const countEl  = document.getElementById(side === 'A' ? 'tdbSideACount' : 'tdbSideBCount');
        const input    = document.getElementById(side === 'A' ? 'tdbSideASearch' : 'tdbSideBSearch');
        chipArea.style.display = arr.length ? 'flex' : 'none';
        if (countEl) {{
          countEl.style.display = arr.length ? '' : 'none';
          countEl.textContent = arr.length ? `· ${{arr.length}} selected` : '';
        }}
        if (input) {{
          input.placeholder = arr.length ? 'Add another player or pick…' : 'Search player or pick…';
        }}
        chipArea.innerHTML = arr.map(p => {{
          const ageNum = Number(p.age);
          const ageTxt = (p.age !== '' && p.age != null && !isNaN(ageNum)) ? 'Age ' + Math.floor(ageNum) : '';
          const sub = [p.position, p.team, ageTxt].filter(Boolean).join(' · ');
          return `<div class="tdb-chip">${{tdbSelAvatar(p)}}<span class="tdb-chip-main"><span class="tdb-chip-name">${{tdbEsc(p.name)}}</span>${{sub ? `<span class="tdb-chip-sub">${{tdbEsc(sub)}}</span>` : ''}}</span><button class="tdb-chip-x" onclick="removeTDBPlayer('${{side}}','${{p.id}}')" aria-label="Remove ${{tdbEsc(p.name)}}">&#x2715;</button></div>`;
        }}).join('');
      }}

      window.tdbSwapSides = function() {{
        const tmp = selectedA;
        selectedA = selectedB;
        selectedB = tmp;
        renderTDBChips('A');
        renderTDBChips('B');
        loadTDBPage(1);
      }};

      window.removeTDBPlayer = function(side, id) {{
        if (side === 'A') selectedA = selectedA.filter(p => p.id !== id);
        else              selectedB = selectedB.filter(p => p.id !== id);
        renderTDBChips(side);
        loadTDBPage(1);
      }};

      function bindTDBSearch(side) {{
        const input    = document.getElementById(side === 'A' ? 'tdbSideASearch' : 'tdbSideBSearch');
        const drop     = document.getElementById(side === 'A' ? 'tdbSideADropdown' : 'tdbSideBDropdown');
        if (!input) return;
        let tdbDebounce = null;

        input.addEventListener('input', function() {{
          clearTimeout(tdbDebounce);
          tdbDebounce = setTimeout(async function() {{
          const q = input.value.trim();
          drop.innerHTML = '';
          drop.style.display = 'none';
          if (!q || q.length < 2) return;

          const arr     = side === 'A' ? selectedA : selectedB;
          const already = new Set(arr.map(p => p.id));
          // Server-side search: fast, no full-list download
          const matches = (await tdbSearchPlayers(q))
            .filter(p => !already.has(String(p.player_id)))
            .slice(0, 15);

          if (!matches.length) return;

          matches.forEach(p => {{
            const item = document.createElement('div');
            item.className = 'tdb-dropdown-item';
            const pos = [p.position, p.team].filter(Boolean).join(' · ');
            const hs = p.player_id
              ? `<span class="tdb-hs tdb-di-hs">${{tdbPlayerImg(p, String(p.player_id), p.name)}}</span>`
              : '';
            item.innerHTML = `${{hs}}<span class="tdb-di-main"><span class="tdb-di-name">${{tdbEsc(p.name)}}</span>${{pos ? `<span class="tdb-di-pos">${{tdbEsc(pos)}}</span>` : ''}}</span>`;
            item.addEventListener('click', () => {{
              const sel = {{ id: String(p.player_id), name: p.name, position: p.position || '', team: p.team || '', age: (p.age == null ? '' : p.age), espnHeadshot: p.espnHeadshot || '', espnID: p.espnID || '' }};
              if (side === 'A') selectedA.push(sel);
              else              selectedB.push(sel);
              input.value = '';
              drop.style.display = 'none';
              renderTDBChips(side);
              loadTDBPage(1);
            }});
            drop.appendChild(item);
          }});
          drop.style.display = 'block';
          }}, 250);
        }});

        // Enter selects the top match, matching the nav search and compare
        // pickers; the dropdown items are not focusable, so a keyboard user
        // otherwise has no way to pick one.
        input.addEventListener('keydown', (e) => {{
          if (e.key !== 'Enter') return;
          const first = drop.querySelector('.tdb-dropdown-item');
          if (first) {{ e.preventDefault(); first.click(); }}
        }});

        input.addEventListener('blur', () => {{
          setTimeout(() => {{ drop.style.display = 'none'; }}, 150);
        }});
      }}

      bindTDBSearch('A');
      bindTDBSearch('B');

      // Auto-select player from ?q= URL param. Resolve through the same
      // server-side search an interactive pick uses (tdbSearchPlayers):
      // the old path searched only the limit=100 starter pool from
      // ensureTDBPlayers(), so a ?q= naming anyone outside that pool
      // silently staged nothing. The starter pool stays as a fallback
      // when the search comes back empty (e.g. a transient error).
      if (initQ) {{
        tdbSearchPlayers(initQ).then(async players => {{
          if (!players.length) players = await ensureTDBPlayers();
          const q = initQ.toLowerCase();
          const match = players.find(p => p.name && p.name.toLowerCase().includes(q));
          if (match) {{
            selectedA = [{{ id: String(match.player_id), name: match.name, position: match.position || '', team: match.team || '', age: (match.age == null ? '' : match.age), espnHeadshot: match.espnHeadshot || '', espnID: match.espnID || '' }}];
            renderTDBChips('A');
            loadTDBPage(1);
          }}
        }});
      }}

      function showTDBSkeletons() {{
        const grid = document.getElementById('tdbSkeletonGrid');
        let html = '';
        for (let i = 0; i < 6; i++) {{
          html += `<div class="tdb-skeleton-card">
            <div class="tdb-skeleton-head"></div>
            <div class="tdb-skeleton-body">
              <div class="tdb-skeleton-col">
                <div class="tdb-skeleton-line"></div>
                <div class="tdb-skeleton-line short"></div>
                <div class="tdb-skeleton-line"></div>
              </div>
              <div></div>
              <div class="tdb-skeleton-col">
                <div class="tdb-skeleton-line short"></div>
                <div class="tdb-skeleton-line"></div>
              </div>
            </div>
          </div>`;
        }}
        grid.innerHTML = html;
      }}
      showTDBSkeletons();

      function loadTDBPage(page) {{
        if (tdbAbort) tdbAbort.abort();
        tdbAbort = new AbortController();
        const tdbSignal = tdbAbort.signal;
        if (typeof page === 'string') {{
          if (page === 'prev' && currentPage > 1) page = currentPage - 1;
          else if (page === 'next' && paginationData && paginationData.has_next) page = currentPage + 1;
          else return;
        }}
        currentPage = page;
        statusEl.textContent = '';
        listEl.style.display = 'none';
        document.getElementById('tdbLoading').style.display = '';
        document.getElementById('tdbPagination').style.display = 'none';
        const params = new URLSearchParams({{ page: page - 1, limit: 20, league_type: leagueType, season: TDB_SEASON, league_format: leagueFormat, sort: tdbSort, range: timeRange }});
        if (selectedA.length) params.set('player_a', selectedA.map(p => p.id).join(','));
        if (selectedB.length) params.set('player_b', selectedB.map(p => p.id).join(','));
        fetch('/api/trade-database?' + params, {{ signal: tdbSignal }})
          .then(r => r.json())
          .then(data => {{
            if (data.error) throw new Error(data.error);
            const trades = data.trades || [];
            document.getElementById('tdbLoading').style.display = 'none';
            if (trades.length === 0) {{
              listEl.innerHTML = '<div style="color:var(--text-muted);padding:20px 0;text-align:center;grid-column:1/-1;">No trades found.</div>';
              listEl.style.display = '';
              document.getElementById('tdbPagination').style.display = 'none';
              updateTDBSummary(data.total);
              return;
            }}
            paginationData = data.pagination;
            listEl.style.display = '';
            updateTDBSummary(paginationData.total_players);
            updateTDBPaginationControls();
            renderTDBTrades(trades);
          }})
          .catch(err => {{
            if (err && err.name === 'AbortError') return; // superseded by a newer request
            console.error('Error loading trades:', err);
            document.getElementById('tdbLoading').style.display = 'none';
            statusEl.textContent = 'Error loading trades';
          }});
      }}

      function updateTDBPaginationControls() {{
        if (!paginationData) return;
        const prevBtn        = document.getElementById('tdbPrevBtn');
        const nextBtn        = document.getElementById('tdbNextBtn');
        const pageNumbers    = document.getElementById('tdbPageNumbers');
        const paginationText = document.getElementById('tdbPaginationText');
        prevBtn.disabled = !paginationData.has_prev;
        nextBtn.disabled = !paginationData.has_next;
        const start = (paginationData.current_page - 1) * paginationData.per_page + 1;
        const end   = Math.min(paginationData.current_page * paginationData.per_page, paginationData.total_players);
        paginationText.textContent = `Showing ${{start}}-${{end}} of ${{paginationData.total_players}} trades`;
        pageNumbers.innerHTML = '';
        const maxPages = 5;
        let startPage = Math.max(1, paginationData.current_page - Math.floor(maxPages / 2));
        let endPage   = Math.min(paginationData.total_pages, startPage + maxPages - 1);
        if (endPage - startPage < maxPages - 1) startPage = Math.max(1, endPage - maxPages + 1);
        for (let i = startPage; i <= endPage; i++) {{
          const btn = document.createElement('button');
          btn.className = 'ti-page-number' + (i === paginationData.current_page ? ' active' : '');
          btn.textContent = i;
          btn.onclick = () => loadTDBPage(i);
          pageNumbers.appendChild(btn);
        }}
        document.getElementById('tdbPagination').style.display = 'flex';
      }}

      function tdbEsc(s) {{
        return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
          .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
      }}
      function tdbShortName(name) {{
        const parts = String(name || '').trim().split(/\\s+/);
        if (parts.length < 2) return name || '';
        return parts[0].charAt(0) + '. ' + parts.slice(1).join(' ');
      }}
      function tdbInitials(name) {{
        const parts = String(name || '').trim().split(/\\s+/).filter(Boolean);
        if (!parts.length) return '?';
        return (parts[0].charAt(0) + (parts.length > 1 ? parts[parts.length - 1].charAt(0) : '')).toUpperCase();
      }}
      // Hi-res headshots: ESPN's stored full PNG (600x436) re-rendered
      // by the ESPN combiner at 160px wide (the brPlayerThumbUrl width
      // in app.js, about 5x the 31px frame), never Sleeper's small
      // compressed thumb (350x254, only 250x181 for IDPs) as the primary
      // source. tdbHiRes mirrors _hiResHeadshot in app.js exactly. The
      // raw URL derives from espnID when no espnHeadshot string is
      // stored, which is the case for every IDP in the index.
      function tdbEspnRaw(p) {{
        const stored = String((p && (p.espnHeadshot || p.espn_headshot)) || '').trim();
        if (stored) return stored;
        const eid = String((p && (p.espnID || p.espn_id)) || '').replace(/\\D/g, '');
        return eid ? `https://a.espncdn.com/i/headshots/nfl/players/full/${{eid}}.png` : '';
      }}
      function tdbHiRes(url, width) {{
        if (!url || typeof url !== 'string') return url || '';
        if (url.indexOf('/combiner/') !== -1) return url;
        const m = url.match(/espncdn\\.com(\\/i\\/headshots\\/[^?]+\\.(?:png|jpg|jpeg))/i);
        if (!m) return url;
        const w = Math.max(1, Math.round(width || 200));
        return 'https://a.espncdn.com/combiner/i?img=' + m[1] + '&w=' + w + '&scale=crop&cquality=100';
      }}
      // One <img> for a player headshot carrying the full fallback
      // chain: ESPN combiner -> raw ESPN URL -> Sleeper thumb ->
      // initials (tdbHsFallback, only when every photo source fails).
      function tdbPlayerImg(p, pid, name) {{
        const raw = tdbEspnRaw(p);
        const sleeper = pid ? `https://sleepercdn.com/content/nfl/players/thumb/${{encodeURIComponent(pid)}}.jpg` : '';
        const init = tdbInitials(name);
        if (raw) {{
          return `<img loading="lazy" alt="" src="${{tdbHiRes(raw, 160)}}" data-raw="${{tdbEsc(raw)}}" data-sleeper="${{tdbEsc(sleeper)}}" data-init="${{init}}" onerror="tdbHsChainFallback(this)">`;
        }}
        if (sleeper) {{
          return `<img loading="lazy" alt="" src="${{sleeper}}" data-init="${{init}}" onerror="tdbHsFallback(this)">`;
        }}
        return '';
      }}
      function tdbHsChainFallback(img) {{
        if (img.dataset.raw && !img.dataset.rawTried && img.src !== img.dataset.raw) {{
          img.dataset.rawTried = '1';
          img.src = img.dataset.raw;
          return;
        }}
        if (img.dataset.sleeper && !img.dataset.sleeperTried && img.src !== img.dataset.sleeper) {{
          img.dataset.sleeperTried = '1';
          img.src = img.dataset.sleeper;
          return;
        }}
        tdbHsFallback(img);
      }}
      // Headshots render WITHOUT initials layered behind the photo; the
      // monogram is only the fallback when the photo itself fails to load.
      function tdbHsFallback(img) {{
        const s = document.createElement('span');
        s.className = 'tdb-hs-init';
        s.textContent = img.dataset.init || '';
        img.replaceWith(s);
      }}
      // Defenses have no Sleeper headshot (their player id is the team
      // abbreviation); the avatar is the team logo, local first, then the
      // ESPN CDN, then the monogram. Mirrors brCanonNflTeam in app.js.
      function tdbCanonTeam(t) {{
        t = String(t || '').trim().toUpperCase();
        if (t === 'WSH') return 'WAS';
        if (t === 'JAC') return 'JAX';
        if (t === 'LA') return 'LAR';
        return t;
      }}
      function tdbDefFallback(img) {{
        const t = tdbCanonTeam(img.dataset.team || '');
        if (t && !img.dataset.espnTried) {{
          img.dataset.espnTried = '1';
          const slug = t === 'WAS' ? 'wsh' : t.toLowerCase();
          img.src = 'https://a.espncdn.com/i/teamlogos/nfl/500/' + slug + '.png';
          return;
        }}
        tdbHsFallback(img);
      }}
      // Inline onerror handlers can only reach globals, so the two
      // headshot fallbacks must live on window (until now they were
      // closure-only and a failed photo silently kept its broken img).
      window.tdbHsFallback = tdbHsFallback;
      window.tdbHsChainFallback = tdbHsChainFallback;
      window.tdbDefFallback = tdbDefFallback;
      function tdbWhen(t) {{
        if (t.created_at) {{
          const d = new Date(t.created_at);
          if (!isNaN(d)) {{
            const days = Math.floor((Date.now() - d.getTime()) / 86400000);
            if (days <= 0) return 'Today';
            if (days < 30) return days + 'd ago';
          }}
        }}
        return t.date || '-';
      }}
      function tdbPickId(a) {{
        // Calculator pick-id convention: YYYY_R_SS for slotted picks,
        // YYYY_R_mid for a generic round pick (the site's own default bucket).
        if (!a.pick_season || !a.pick_round) return '';
        const third = a.pick_slot ? String(a.pick_slot).padStart(2, '0') : 'mid';
        return `${{a.pick_season}}_${{a.pick_round}}_${{third}}`;
      }}
      function tdbPickLabel(a) {{
        const rnd = parseInt(a.pick_round, 10);
        if (!a.pick_season || !rnd) return a.name || '';
        if (a.pick_slot) return `${{a.pick_season}} ${{rnd}}.${{String(a.pick_slot).padStart(2, '0')}}`;
        const ord = ({{ 1: '1st', 2: '2nd', 3: '3rd' }})[rnd] || (rnd + 'th');
        return `${{a.pick_season}} ${{ord}}`;
      }}

      function renderTDBTrades(trades) {{
        const matchIdsA = new Set(selectedA.map(p => p.id));
        const matchIdsB = new Set(selectedB.map(p => p.id));
        const calcBase = TDB_LEAGUE_ID
          ? `/${{TDB_PLATFORM}}/${{TDB_SEASON}}/${{TDB_LEAGUE_ID}}/trade`
          : '/trade';
        listEl.innerHTML = '';
        trades.forEach(t => {{
          function renderAsset(a) {{
            if (a.type === 'pick') {{
              const rnd = parseInt(a.pick_round, 10);
              return `<div class="tdb-asset"><span class="tdb-pick-ic${{rnd === 1 ? ' r1' : ''}}">${{rnd || '?'}}</span><span class="tdb-a-name">${{tdbEsc(tdbPickLabel(a))}}</span></div>`;
            }}
            const pid   = a.player_id ? String(a.player_id) : '';
            const match = pid && (matchIdsA.has(pid) || matchIdsB.has(pid));
            const sub = [a.position, a.team].filter(Boolean).join(' · ');
            // Player names open the player modal (global delegated
            // handler); defenses and kickers stay plain, like elsewhere.
            const posU = String(a.position || '').toUpperCase();
            const isDef = posU === 'DEF' || posU === 'DST';
            const defTeam = isDef ? tdbCanonTeam(a.team || pid) : '';
            const hs = isDef && defTeam
              ? `<span class="tdb-hs tdb-hs-def"><img loading="lazy" alt="" src="/static/images/team_logos/${{encodeURIComponent(defTeam)}}.png" data-team="${{tdbEsc(defTeam)}}" data-init="${{tdbInitials(a.name)}}" onerror="tdbDefFallback(this)"></span>`
              : pid
              ? `<span class="tdb-hs">${{tdbPlayerImg(a, pid, a.name)}}</span>`
              : `<span class="tdb-hs"><span class="tdb-hs-init">${{tdbInitials(a.name)}}</span></span>`;
            // Defenses show the full team name; everyone else gets the
            // initial-surname treatment.
            const displayName = isDef ? (a.name || '') : tdbShortName(a.name);
            const nameHtml = (pid && posU !== 'DEF' && posU !== 'K')
              ? `<span class="tdb-a-name player-clickable" style="cursor:pointer;" data-player-id="${{tdbEsc(pid)}}" data-player-name="${{tdbEsc(a.name)}}">${{tdbEsc(displayName)}}</span>`
              : `<span class="tdb-a-name">${{tdbEsc(displayName)}}</span>`;
            return `<div class="tdb-asset${{match ? ' tdb-match' : ''}}" title="${{tdbEsc(a.name)}}">${{hs}}<span class="tdb-a-main">${{nameHtml}}${{sub ? `<span class="tdb-a-sub">${{tdbEsc(sub)}}</span>` : ''}}</span></div>`;
          }}
          const sideA = (t.side_a || []).map(renderAsset).join('') || '<div class="tdb-asset" style="color:var(--text-muted)">-</div>';
          const sideB = (t.side_b || []).map(renderAsset).join('') || '<div class="tdb-asset" style="color:var(--text-muted)">-</div>';
          // Meta line: when · teams · league type · SF/1QB · scoring · week
          // (fields the API actually has; no TEP exists in the trade DB, so
          // none is shown). The league type is only spelled out when the
          // League type filter is All: under a specific filter every card
          // shares it, so repeating it on each card is noise.
          const scoreLabel = ({{ ppr: 'PPR', half: 'Half PPR', std: 'Standard' }})[String(t.scoring_type || '').toLowerCase()]
            || (t.scoring_type ? String(t.scoring_type).toUpperCase() : '');
          const fmtLabel = ({{ dynasty: 'Dynasty', redraft: 'Redraft', keeper: 'Keeper' }})[String(t.league_format || '').toLowerCase()] || '';
          const metaSegs = [
            t.num_teams ? t.num_teams + '-team' : '',
            (leagueFormat === 'all' && fmtLabel) ? fmtLabel : '',
            t.is_superflex === true ? 'SF' : t.is_superflex === false ? '1QB' : '',
            scoreLabel,
            t.week ? 'Wk ' + t.week : '',
          ].filter(Boolean);
          const meta = `<span class="tdb-when">${{tdbEsc(tdbWhen(t))}}</span>`
            + metaSegs.map(s => `<span class="tdb-dot">·</span>${{tdbEsc(s)}}`).join('');
          // Analyze: open the calculator preloaded with this exact trade.
          const idsOf = assets => assets.filter(a => a.type === 'player' && a.player_id).map(a => a.player_id).join(',');
          const picksOf = assets => assets.filter(a => a.type === 'pick').map(tdbPickId).filter(Boolean).join(',');
          const qs = new URLSearchParams();
          const aIds = idsOf(t.side_a || []), bIds = idsOf(t.side_b || []);
          const apIds = picksOf(t.side_a || []), bpIds = picksOf(t.side_b || []);
          if (aIds) qs.set('a', aIds);
          if (bIds) qs.set('b', bIds);
          if (apIds) qs.set('ap', apIds);
          if (bpIds) qs.set('bp', bpIds);
          const analyzeUrl = calcBase + (qs.toString() ? '?' + qs.toString() : '');
          const card = document.createElement('div');
          card.className = 'tdb-card';
          card.innerHTML = `
            <div class="tdb-card-head"><span class="tdb-meta">${{meta}}</span></div>
            <div class="tdb-card-body">
              <div class="tdb-col">${{sideA}}</div>
              <div class="tdb-swap"><i class="fa-solid fa-arrow-right-arrow-left" aria-hidden="true"></i></div>
              <div class="tdb-col">${{sideB}}</div>
            </div>
            <a class="tdb-analyze" href="${{analyzeUrl}}"><i class="fa-solid fa-chart-simple"></i>Analyze</a>
`;
          listEl.appendChild(card);
        }});
      }}

      window.tdbFilter = function(lt) {{
        leagueType = lt;
        document.querySelectorAll('.tdb-lt').forEach(b => b.classList.toggle('active', b.dataset.lt === lt));
        loadTDBPage(1);
      }};

      window.tdbFormatFilter = function(lf) {{
        leagueFormat = lf;
        document.querySelectorAll('.tdb-lf').forEach(b => b.classList.toggle('active', b.dataset.lf === lf));
        loadTDBPage(1);
      }};

      window.tdbRangeFilter = function(r) {{
        timeRange = r;
        document.querySelectorAll('.tdb-tr').forEach(b => b.classList.toggle('active', b.dataset.tr === r));
        loadTDBPage(1);
      }};

      window.tdbSortChange = function(v) {{
        tdbSort = v;
        loadTDBPage(1);
      }};

      window.loadTDBPage = loadTDBPage;

      // Targeted refresh: reload the current results page through the
      // page's own loader. Filters, sort and the selected players live
      // in the same closure the loader reads, so all of them are
      // preserved (this is also why the page is swap-blocked for the
      // background pass: only its own loader may repaint the list).
      // Settles when the loading state clears.
      window.brPageRefresh = function() {{
        var list = document.getElementById('tdbList');
        if (!list || list.isConnected === false) {{
          delete window.brPageRefresh;
          return Promise.resolve();
        }}
        loadTDBPage(currentPage);
        return new Promise(function(resolve, reject) {{
          var started = Date.now();
          var iv = setInterval(function() {{
            var loadingEl = document.getElementById('tdbLoading');
            if (statusEl && statusEl.textContent === 'Error loading trades') {{
              clearInterval(iv); reject(new Error('trade database load failed')); return;
            }}
            if (Date.now() - started > 300 && loadingEl && loadingEl.style.display === 'none') {{
              clearInterval(iv); resolve(); return;
            }}
            if (Date.now() - started > 20000) {{
              clearInterval(iv); reject(new Error('trade database load timed out'));
            }}
          }}, 120);
        }});
      }};
    }})();
    </script>
    """
    return render_page(
        "Fantasy Football Trade Database - Search Real Dynasty Trades | BR Fantasy",
        league_id, "trade-database", body_html, platform, season,
        description=(
            "Search thousands of real Sleeper dynasty trades to see how players and draft "
            "picks are actually valued. Filter by player to study dynasty and redraft market "
            "prices. Values still apply to ESPN, Yahoo, and MFL rosters."
        ),
    )


@trade_bp.route("/trade-database")
def page_trade_database_guest():
    from app import get_nfl_state
    nfl_state = get_nfl_state() or {}
    current_season = int(nfl_state.get("season") or datetime.now().year)
    return page_trade_database(platform="sleeper", season=current_season, league_id=None)
