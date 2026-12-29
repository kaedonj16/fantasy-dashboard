"""
Standalone Draft Room page.

Supports manual drafting for both startup (all players) and rookie drafts,
with snake / linear / third-round-reversal pick order. Live Sleeper sync,
ESPN live companion sync (observe-only), persistence/history, and the full
command-center panels.

The page's CSS lives in static/draft_room.css and its JS in
static/draft_room.js (both loaded as external versioned assets so the browser
caches them across visits instead of re-receiving ~140KB of inline CSS and
~210KB of inline JS on every load). Server
values are passed via a small window.__draftCfg JSON blob the script reads on
start; the JS file needs no f-string brace escaping.
"""
from __future__ import annotations

import json
import os
from typing import Optional

# Cache-busting hash for the external Draft Room script (mirrors app.js's ?v=).
# The 4k-line draft IIFE lives in static/draft_room.js so the browser caches it
# across visits instead of re-receiving it inline on every Draft Room load.


def _static_src(name: str) -> str:
    from utils.static_minify import served_name
    return served_name(name)


def _static_v(name: str) -> str:
    from utils.static_minify import served_name, static_hash
    return static_hash(served_name(name))


def build_draft_room_body(
        league_id: Optional[str],
        season: Optional[int],
        platform: Optional[str] = None,
        *,
        is_guest: bool = False,
        num_teams: Optional[int] = None,
        is_superflex: bool = False,
        roster_positions: Optional[list] = None,
        scoring: Optional[dict] = None,
        viewer_user_id: Optional[str] = None,
        viewer_roster_id: Optional[str] = None,
        num_rounds_rookie: Optional[int] = None,
        num_rounds_startup: Optional[int] = None,
        keepers: Optional[dict] = None,
        show_keeper: bool = True,
        has_premium: bool = False,
        is_auction: bool = False,
        auction_budget: Optional[float] = None,
        is_best_ball: bool = False,
) -> str:
    _dr_has_league = bool(league_id and platform and season)
    cfg = {
        "leagueId": league_id or "",
        "season": int(season) if season else None,
        "platform": platform or "sleeper",
        # Link target for the Draft History page (league-scoped when available).
        "historyUrl": (
            f"/{platform}/{int(season)}/{league_id}/draft/history"
            if _dr_has_league else "/draft/history"
        ),
        "cheatSheetUrl": (
            f"/{platform}/{int(season)}/{league_id}/draft/cheat-sheet"
            if _dr_has_league else "/draft/cheat-sheet"
        ),
        "cheatSheetEmbedUrl": (
            f"/{platform}/{int(season)}/{league_id}/draft/cheat-sheet/embed"
            if _dr_has_league else "/draft/cheat-sheet/embed"
        ),
        "isGuest": bool(is_guest),
        "numTeams": int(num_teams) if num_teams else None,
        "isSuperflex": bool(is_superflex),
        "rosterPositions": list(roster_positions) if roster_positions else None,
        "scoring": scoring or None,
        "viewerUserId": str(viewer_user_id) if viewer_user_id else "",
        "viewerRosterId": str(viewer_roster_id) if viewer_roster_id else "",
        "numRoundsRookie": int(num_rounds_rookie) if num_rounds_rookie else None,
        "numRoundsStartup": int(num_rounds_startup) if num_rounds_startup else None,
        # League keepers (from the keeper tool) to drop from the board. Omitted /
        # empty for non-keeper leagues, where the draft room behaves exactly as before.
        "keepers": keepers or None,
        # Whether to offer the Keeper draft type at all. False for dynasty and
        # plain redraft leagues, where keepers do not apply; draft_room.js then
        # removes the Keeper option and its fields.
        "showKeeper": bool(show_keeper),
        # hasPremium still gates Draft Deep Dive and custom-board persistence.
        # Live cheat-sheet overlay / sync is free.
        "hasPremium": bool(has_premium),
        # Auction detection (R02.1): snake UX stays default; auction leagues get
        # an honest banner until auction grades/values ship.
        "isAuction": bool(is_auction),
        "auctionBudget": float(auction_budget) if auction_budget is not None else None,
        "isBestBall": bool(is_best_ball),
        "chromeExtensionStoreUrl": (os.environ.get("CHROME_EXTENSION_URL") or "").strip(),
        "chromeExtensionZipUrl": "/static/extension/br-fantasy-espn-connector.zip",
    }
    # Forward-facing startup (next-season era): the season in progress, the
    # forward season, and the pick-value-table bundle for each forward
    # 1st-round slot. Claiming a forward 1st at slot X also implies that
    # owner's 2.0X / 3.0X / 4.0X in the linear rookie draft, so the slot's
    # value is the SUM of rounds 1-4 at that slot from the shared pick value
    # table (dashboard_services.picks + utils.draft.pick_value_from_table),
    # per QB axis. Empty when the table has no forward data -- the room then
    # keeps the asset draftable but unpriced rather than inventing a value.
    try:
        from datetime import date as _date

        _cur_season = None
        try:
            from dashboard_services.api import get_nfl_state as _gns
            _cur_season = int((_gns() or {}).get("season") or 0) or None
        except Exception:
            _cur_season = None
        if not _cur_season:
            _cur_season = int(season) if season else _date.today().year
        _fwd_season = _cur_season + 1
        cfg["currentSeason"] = _cur_season
        cfg["forwardSeason"] = _fwd_season
        _fwd_values = {}
        try:
            from dashboard_services.picks import load_pick_value_table as _lpvt
            from utils.draft import pick_value_from_table as _pvft

            for _ax, _is_sf in (("1qb", False), ("sf", True)):
                _tbl = _lpvt(is_sf=_is_sf) or {}
                _slots = {}
                for _slot in range(1, 17):
                    _bundle = sum(
                        _pvft(_tbl, _fwd_season, _r, _slot, num_teams=12)
                        for _r in (1, 2, 3, 4)
                    )
                    if _bundle > 0:
                        _slots[str(_slot)] = round(_bundle, 1)
                if _slots:
                    _fwd_values[_ax] = _slots
        except Exception:
            _fwd_values = {}
        cfg["forwardPickValues"] = _fwd_values
    except Exception:
        cfg["currentSeason"] = None
        cfg["forwardSeason"] = None
        cfg["forwardPickValues"] = {}
    cfg_json = json.dumps(cfg)
    # cfg is a plain inline script so it runs during parse, before the deferred
    # external draft_room.js reads window.__draftCfg. The page is a full document
    # (render_page), so a deferred external script executes normally.
    return (
            f'<script>window.__draftCfg = {cfg_json};</script>\n'
            # Draft Room CSS as a versioned external stylesheet (it used to be
            # a ~143KB inline <style> in every /draft document, re-downloaded
            # and re-parsed on every visit because HTML is no-store). The link
            # sits before the room markup so the rules apply as it parses.
            # Headshots come from two cross-origin CDNs; preconnect so the
            # first board photos do not each pay DNS+TLS setup.
            + '\n<link rel="preconnect" href="https://a.espncdn.com">\n'
            + '\n<link rel="preconnect" href="https://sleepercdn.com">\n'
            + f'\n<link rel="stylesheet" href="/static/{_static_src("draft_room.css")}?v={_static_v("draft_room.css")}">\n'
            + _DRAFT_ROOM_HTML
            # draft_grade_curve.js is intentionally not loaded: live grades are absolute
            # (no field curve). The file remains for backtests + parity tests only.
            + f'\n<script src="/static/{_static_src("pick_score.js")}?v={_static_v("pick_score.js")}" defer></script>\n'
            + f'\n<script src="/static/{_static_src("draft_board_core.js")}?v={_static_v("draft_board_core.js")}" defer></script>\n'
            + f'\n<script src="/static/{_static_src("draft_grade_team.js")}?v={_static_v("draft_grade_team.js")}" defer></script>\n'
            + f'\n<script src="/static/{_static_src("draft_room.js")}?v={_static_v("draft_room.js")}" defer></script>\n'
            # Setup wizard (Phase 1 of the draft room visual redesign). Runs after
            # draft_room.js and drives the original setup inputs, so every setting
            # keeps its exact semantics.
            + f'\n<script src="/static/{_static_src("draft_room_wizard.js")}?v={_static_v("draft_room_wizard.js")}" defer></script>\n'
    )


# Plain (non-f) string -- safe to contain { } freely.
_DRAFT_ROOM_HTML = r"""
<div class="dr-wrap">
  <div class="dr-hero" id="drHero">
    <div class="dr-hero-centered">
      <h1 class="dr-title page-head-title">Draft Room</h1>
      <div class="dr-hero-actions">
        <a class="dr-hero-link" id="drToCheatSheet" href="/draft/cheat-sheet">Cheat Sheet</a>
        <a class="dr-hero-link" id="drToHistory" href="/draft/history">Draft History</a>
      </div>
    </div>
    <div class="dr-auction-note" id="drAuctionNote" hidden style="margin-top:12px;padding:10px 12px;border-radius:10px;background:var(--accent-soft,rgba(37,99,235,.08));border:1px solid var(--border);font-size:13px;line-height:1.45;color:var(--text);">
      <strong>Auction league detected.</strong> Recommendation Rank and Pick Score still help nominations. Suggested $ amounts are guidance from BR values, not clearing prices. Snake-round draft grades are disabled for auction.
    </div>
  </div>

  <!-- Setup -->
  <!-- Setup: 3-step wizard (Phase 1 visual redesign). All original setup inputs
       stay in the DOM inside .wz-orig (visually hidden); the wizard writes
       through to them so every setting keeps its exact semantics. -->
  <div class="dr-setup" id="drSetup">
    <div class="dr-setup-card wz" id="drSetupCard">
      <header class="dr-setup-modal-head" id="drSetupModalHead" hidden>
        <div>
          <div class="dr-setup-modal-kicker">Current draft</div>
          <h2 class="dr-setup-modal-title" id="drEditTitle">Edit Setup</h2>
        </div>
        <button type="button" class="dr-setup-modal-close" id="drEditClose" aria-label="Close">&times;</button>
      </header>
      <p class="dr-setup-desc" id="drEditNote" hidden>Changes apply to this draft. Picks stay on the board unless you change teams, pick order, or your slot. Reset wipes the board and returns to setup.</p>

      <!-- Presets: collapsed by default -->
      <div class="wz-preset-wrap" id="wzPresetWrap">
        <button type="button" class="wz-preset-head" id="wzPresetHead" aria-expanded="false" aria-controls="wzPresetPanel">
          <span>
            <span class="wz-lt">Start from a preset</span>
            <span class="wz-ls"><span id="wzPresetCurName">Custom</span><span class="wz-opt">optional</span></span>
          </span>
          <svg class="wz-chev" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>
        </button>
        <div class="wz-preset-panel" id="wzPresetPanel">
          <div class="wz-preset-grid" aria-label="Presets">
            <button type="button" class="wz-pcard" data-preset="ppr10">
              <span class="wz-pname">10-Team PPR</span>
              <span class="wz-pdesc">Redraft, 1QB, snake, full PPR</span>
              <span class="wz-ppills"><span>10 teams</span><span>1QB</span><span>15 rds</span><span>Full PPR</span></span>
              <span class="wz-pcheck" aria-hidden="true">&#10003;</span>
            </button>
            <button type="button" class="wz-pcard" data-preset="sf12">
              <span class="wz-pname">12-Team SF TEP</span>
              <span class="wz-pdesc">Redraft, superflex, snake, TE premium</span>
              <span class="wz-ppills"><span>12 teams</span><span>SF</span><span>15 rds</span><span>+1.0 TEP</span></span>
              <span class="wz-pcheck" aria-hidden="true">&#10003;</span>
            </button>
            <button type="button" class="wz-pcard" data-preset="dynasty">
              <span class="wz-pname">Dynasty Startup</span>
              <span class="wz-pdesc">Startup, superflex, snake, full PPR</span>
              <span class="wz-ppills"><span>12 teams</span><span>SF</span><span>25 rds</span><span>Dynasty</span></span>
              <span class="wz-pcheck" aria-hidden="true">&#10003;</span>
            </button>
            <button type="button" class="wz-pcard" data-preset="keeper2">
              <span class="wz-pname">Keeper 2</span>
              <span class="wz-pdesc">Redraft with 2 keepers, half PPR</span>
              <span class="wz-ppills"><span>10 teams</span><span>1QB</span><span>15 rds</span><span>2 keepers</span></span>
              <span class="wz-pcheck" aria-hidden="true">&#10003;</span>
            </button>
            <button type="button" class="wz-pcard" data-preset="custom" hidden>
              <span class="wz-pname">Custom</span>
              <span class="wz-pdesc">Your tweaks, tracked as you go</span>
              <span class="wz-ppills"><span id="wzCustomPills">Custom</span></span>
              <span class="wz-pcheck" aria-hidden="true">&#10003;</span>
            </button>
          </div>
        </div>
      </div>

      <!-- Live draft connect: one button for the connected league -->
      <div class="wz-live-card" id="wzLiveCard">
        <div class="wz-live-simple">
          <span class="wz-livedot" aria-hidden="true"></span>
          <span>
            <span class="wz-lt" id="wzLiveTitle">Sync your live draft</span>
            <span class="wz-ls">Connected league. Setup comes from your live draft.</span>
          </span>
          <button type="button" class="wz-btn" id="wzLiveGo">Connect live draft</button>
        </div>
      </div>
      <div class="dr-live-list wz-live-list" id="drLiveList" style="display:none;"></div>

      <div class="wz-steps" aria-label="Setup progress">
        <div class="wz-step on" id="wzStepDot1"><span class="n">1</span>Format</div>
        <div class="wz-step-line"></div>
        <div class="wz-step" id="wzStepDot2"><span class="n">2</span>League</div>
        <div class="wz-step-line"></div>
        <div class="wz-step" id="wzStepDot3"><span class="n">3</span>Your Picks</div>
      </div>

      <!-- STEP 1: FORMAT -->
      <div class="wz-card" id="wzStep1">
        <h2>Format</h2>
        <p class="wz-sub">What kind of draft this is and how scoring works.</p>

        <div class="wz-field">
          <label id="wzLblDtype">Draft type</label>
          <div class="wz-segrow">
            <div class="wz-seg" data-wz-seg="dtype" role="group" aria-labelledby="wzLblDtype"><button type="button" data-val="startup">Startup Dynasty</button><button type="button" data-val="rookie">Rookie Dynasty</button><button type="button" data-val="redraft">Redraft</button><button type="button" data-val="keeper" id="wzSegKeeper">Keeper</button></div>
          </div>
        </div>

        <div class="wz-field" id="wzEraBox" hidden>
          <label id="wzLblEra">Draft for</label>
          <div class="wz-segrow">
            <div class="wz-seg" data-wz-seg="era" role="group" aria-labelledby="wzLblEra"><button type="button" data-val="current"><span data-era-label="current">This season</span></button><button type="button" data-val="forward"><span data-era-label="forward">Next season</span></button></div>
          </div>
          <p class="wz-fhint">Next season prices the pool from live ADP and makes the <span data-era-label="forward">next</span> 1st-round rookie pick draftable. Slots are assigned in order: the first one taken is the 1.01, then 1.02, and so on.</p>
        </div>

        <div class="wz-keeper-box" id="wzKeeperBox" hidden>
          <div class="wz-field">
            <label id="wzLblKsrc">Keepers source</label>
            <div class="wz-segrow">
              <div class="wz-seg" data-wz-seg="ksrc" role="group" aria-labelledby="wzLblKsrc"><button type="button" data-val="assistant">Use Keeper Assistant</button><button type="button" data-val="manual">Pick my own</button></div>
            </div>
          </div>
          <div class="wz-field">
            <label id="wzLblKeepers">Keepers per team</label>
            <div class="wz-stepper" data-wz-stepper="keepers" data-min="0" data-max="10" role="group" aria-labelledby="wzLblKeepers"><button type="button" data-dir="-1" aria-label="Fewer keepers">&minus;</button><span class="val">2</span><button type="button" data-dir="1" aria-label="More keepers">+</button></div>
            <p class="wz-fhint">Keeper picks are removed from the board before the draft starts.</p>
          </div>
        </div>

        <div class="wz-field-row">
          <div class="wz-field">
            <label id="wzLblQb">QB format</label>
            <div class="wz-segrow">
              <div class="wz-seg" data-wz-seg="qb" role="group" aria-labelledby="wzLblQb"><button type="button" data-val="0">1QB</button><button type="button" data-val="1">Superflex</button></div>
            </div>
          </div>
          <div class="wz-field">
            <label id="wzLblOrder">Pick order</label>
            <div class="wz-segrow">
              <div class="wz-seg" data-wz-seg="order" role="group" aria-labelledby="wzLblOrder"><button type="button" data-val="snake">Snake</button><button type="button" data-val="linear">Linear</button><button type="button" data-val="3rr">3rd Round Reversal</button></div>
            </div>
          </div>
        </div>

        <div class="wz-field-row">
          <div class="wz-field">
            <label id="wzLblPpr">PPR</label>
            <div class="wz-segrow">
              <div class="wz-seg" data-wz-seg="ppr" role="group" aria-labelledby="wzLblPpr"><button type="button" data-val="1">Full</button><button type="button" data-val="0.5">Half</button><button type="button" data-val="0">Standard</button></div>
            </div>
          </div>
          <div class="wz-field">
            <label id="wzLblTep">TE premium</label>
            <div class="wz-segrow">
              <div class="wz-seg" data-wz-seg="tep" role="group" aria-labelledby="wzLblTep"><button type="button" data-val="0">None</button><button type="button" data-val="0.5">+0.5</button><button type="button" data-val="1">+1.0</button></div>
            </div>
          </div>
          <div class="wz-field">
            <label id="wzLblPtd">Passing TDs</label>
            <div class="wz-segrow">
              <div class="wz-seg" data-wz-seg="ptd" role="group" aria-labelledby="wzLblPtd"><button type="button" data-val="4">4 pts</button><button type="button" data-val="6">6 pts</button></div>
            </div>
          </div>
        </div>

        <div class="wz-nav">
          <span class="wz-edit-later">You can change all of this mid-draft.</span>
          <span class="wz-spacer"></span>
          <button type="button" class="wz-btn wz-btn-primary" id="wzToStep2">Continue</button>
        </div>
      </div>

      <!-- STEP 2: LEAGUE AND ROSTER -->
      <div class="wz-card" id="wzStep2" hidden>
        <h2>League</h2>
        <p class="wz-sub">League size, your seat at the table, and roster slots.</p>

        <div class="wz-field-row">
          <div class="wz-field">
            <label id="wzLblTeams">Teams</label>
            <div class="wz-stepper" data-wz-stepper="teams" data-min="6" data-max="16" role="group" aria-labelledby="wzLblTeams"><button type="button" data-dir="-1" aria-label="Fewer teams">&minus;</button><span class="val">12</span><button type="button" data-dir="1" aria-label="More teams">+</button></div>
          </div>
          <div class="wz-field">
            <label id="wzLblRounds">Rounds</label>
            <div class="wz-stepper" data-wz-stepper="rounds" data-min="1" data-max="40" role="group" aria-labelledby="wzLblRounds"><button type="button" data-dir="-1" aria-label="Fewer rounds">&minus;</button><span class="val">15</span><button type="button" data-dir="1" aria-label="More rounds">+</button></div>
          </div>
          <div class="wz-field">
            <label for="drCpuAdpSource">CPU drafts from</label>
            <!-- Original select: draft_room.js rebuilds its options per draft type. -->
            <select class="wz-inline" id="drCpuAdpSource" title="Which ADP source the CPU opponents draft against. Consensus blends every platform. Live (14d) is recent BR Fantasy drafts only.">
              <option value="consensus" selected>Consensus (all platforms)</option>
              <option value="sleeper">Sleeper</option>
              <option value="brfantasy">BR Fantasy</option>
              <option value="brfantasy_live">BR Fantasy Live (14d)</option>
              <option value="espn">ESPN</option>
              <option value="mfl">MFL</option>
              <option value="yahoo">Yahoo</option>
            </select>
          </div>
        </div>

        <div class="wz-field">
          <label id="wzLblSlot">Your draft slot</label>
          <div class="wz-slots" id="wzSlotPicker" role="radiogroup" aria-labelledby="wzLblSlot"></div>
          <p class="wz-slot-note" id="wzSlotNote"></p>
        </div>

        <div class="wz-field">
          <label id="wzLblRoster">Roster slots</label>
          <div class="wz-roster-lock" id="wzRosterLock" hidden></div>
          <div class="wz-rostergrid" id="wzRosterGrid" role="group" aria-labelledby="wzLblRoster"></div>
          <p class="wz-fhint">Starter slots plus bench. Set SF to 1 for superflex lineups.</p>
        </div>

        <div class="wz-nav">
          <button type="button" class="wz-btn" id="wzBackToStep1">Back</button>
          <span class="wz-spacer"></span>
          <button type="button" class="wz-btn wz-btn-primary" id="wzToStep3">Continue</button>
        </div>
      </div>

      <!-- STEP 3: YOUR PICKS -->
      <div class="wz-card" id="wzStep3" hidden>
        <h2>Your picks</h2>
        <p class="wz-sub">Your draft capital. Tweak it for any traded picks.</p>
        <p class="wz-cap-summary" id="wzCapSummary"></p>
        <div class="wz-picklist" id="wzPickList"></div>
        <p class="wz-fhint">Defaults to your slot's picks for the chosen order. Use x to remove a pick you traded away, or + add pick for one you traded in.</p>
        <div class="dr-setup-cta wz-cta3" id="drSetupStartCta">
          <button type="button" class="wz-btn wz-btn-primary wz-btn-lg" id="drStartSim">Start Mock Draft</button>
          <button type="button" class="wz-btn wz-btn-lg" id="drStart">Draft Manually</button>
          <button type="button" class="wz-btn wz-btn-live" id="drConnect">Connect Live Draft</button>
        </div>
        <div class="wz-nav">
          <button type="button" class="wz-btn" id="wzBackToStep2">Back</button>
          <span class="wz-spacer"></span>
          <span class="wz-edit-later">Edit later in settings.</span>
        </div>
      </div>

      <div class="dr-setup-cta dr-setup-edit-cta" id="drSetupEditCta" hidden>
        <button type="button" class="dr-btn dr-btn-ghost dr-btn-danger" id="drEditReset"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>Reset Draft</button>
        <span class="dr-setup-edit-spacer"></span>
        <button type="button" class="dr-btn dr-btn-ghost" id="drEditCancel">Cancel</button>
        <button type="button" class="dr-btn dr-btn-primary" id="drEditApply">Apply Settings</button>
      </div>

      <p class="wz-resume" id="wzResumeWrap" hidden>Already in a draft? <a href="#" id="wzResume">Resume where you left off</a></p>

      <!-- Original setup controls. Kept in the DOM (visually hidden) so
           draft_room.js keeps working unchanged; the wizard writes through to
           these inputs and reads back the sections it renders into. -->
      <div class="wz-orig" aria-hidden="true">
        <select id="drType" tabindex="-1">
          <option value="startup">Startup (Dynasty)</option>
          <option value="rookie">Rookie (Dynasty)</option>
          <option value="redraft">Redraft</option>
          <option value="keeper">Keeper</option>
        </select>
        <!-- Era: current season (default everywhere) vs forward (next-season
             startup only; draft_room.js forces 'current' for other types). -->
        <select id="drEra" tabindex="-1">
          <option value="current" selected>Current season</option>
          <option value="forward">Next season</option>
        </select>
        <!-- Keeper-only options; shown when Draft Type is Keeper. A keeper
             draft is a redraft where each kept player costs that team the pick
             at his keeper round, so those picks come off the board up front. -->
        <div class="dr-keeper-only" style="display:none;">
          <select id="drKeeperSource" tabindex="-1">
            <option value="assistant">Use Keeper Assistant</option>
            <option value="manual">Pick my own</option>
          </select>
        </div>
        <div class="dr-keeper-only" style="display:none;">
          <input id="drKeeperCount" type="number" min="0" max="10" step="1" value="2" tabindex="-1">
        </div>
        <select id="drSf" tabindex="-1">
          <option value="0">1QB</option>
          <option value="1">Superflex</option>
        </select>
        <select id="drOrder" tabindex="-1">
          <option value="snake">Snake</option>
          <option value="linear">Linear</option>
          <option value="3rr">3rd Round Reversal</option>
        </select>
        <select id="drPpr" tabindex="-1" aria-label="Reception scoring" title="Projected PPG uses this reception scoring (full, half, or standard).">
          <option value="1" selected>Full PPR</option>
          <option value="0.5">Half PPR</option>
          <option value="0">Standard</option>
        </select>
        <select id="drTep" tabindex="-1" aria-label="Tight end premium" title="Projected PPG for tight ends includes this TE premium.">
          <option value="0" selected>None</option>
          <option value="0.5">+0.5 PPR</option>
          <option value="1">+1.0 PPR</option>
        </select>
        <select id="drPassTd" tabindex="-1" aria-label="Points per passing touchdown" title="Adjusts quarterback projected PPG, recommendations, and pick grades">
          <option value="4" selected>4 points</option>
          <option value="6">6 points</option>
        </select>
        <select id="drTeams" tabindex="-1">
          <option value="6">6</option><option value="7">7</option><option value="8">8</option><option value="9">9</option><option value="10">10</option><option value="11">11</option><option value="12" selected>12</option><option value="13">13</option><option value="14">14</option><option value="15">15</option><option value="16">16</option>
        </select>
        <div class="dr-field" id="drRoundsField" style="display:none;">
          <input id="drRounds" type="number" min="1" max="40" value="3" tabindex="-1">
        </div>
        <select id="drSlot" tabindex="-1"></select>
        <div id="drRosterSection"></div>
        <div id="drCapitalSection"></div>
      </div>
    </div>
  </div>

  <!-- Board + side -->
  <div class="dr-main" id="drMain" style="display:none;">
    <div class="dr-start-banner" id="drStartBanner" style="display:none;"></div>
    <div class="dr-start-banner dr-espn-fallback" id="drEspnFallback" style="display:none;" hidden></div>
    <div class="dr-espn-tools" id="drEspnTools" style="display:none;" hidden></div>
    <!-- Slim sticky command bar (Phase 2 draft-view redesign) -->
    <header class="dr-cmdbar" id="drCmdbar">
      <span class="dr-cb-name" id="drDraftName">Draft</span>
      <span class="dr-cb-pills">
        <button type="button" class="dr-league-meta" id="drLeagueMeta" hidden></button>
        <span class="dr-pill dr-pill-live" id="drLiveBadge" style="display:none;">&#9679; LIVE</span>
        <span class="dr-pill dr-pill-upcoming" id="drUpcomingBadge" style="display:none;">Upcoming</span>
        <span class="dr-pill dr-pill-espn" id="drEspnSync" style="display:none;" hidden>ESPN Draft</span>
        <button type="button" class="dr-pill-reconnect" id="drEspnReconnect" style="display:none;" hidden title="Reestablish extension sync">↻ Reconnect</button>
        <span class="dr-poll-status" id="drPollStatus" style="display:none;"></span>
        <span class="dr-save" id="drSave"></span>
      </span>
      <div class="dr-cb-onclock" id="drOnClockWrap">
        <span class="dr-timer-ring" aria-hidden="true">
          <svg viewBox="0 0 40 40"><circle class="dr-tr-bg" cx="20" cy="20" r="16"/><circle class="dr-tr-fg" id="drTimerRingFg" cx="20" cy="20" r="16"/></svg>
          <span class="dr-pick-timer" id="drPickTimer" style="display:none;"></span>
        </span>
        <span class="dr-cb-who">
          <span class="dr-onclock-label">On the clock</span>
          <b id="drOnClock">Team 1</b>
          <span class="dr-cb-sub dr-ss-stat" id="drPickPill">Pick: 1.01</span>
        </span>
      </div>
      <div class="dr-cb-youclock" id="drYouClock" hidden>
        <span class="dr-you-flag">YOU</span>
        <span class="dr-you-txt">YOU ARE ON THE CLOCK</span>
        <span class="dr-timer-ring you" aria-hidden="true">
          <svg viewBox="0 0 40 40"><circle class="dr-tr-bg" cx="20" cy="20" r="16"/><circle class="dr-tr-fg" id="drYouTimerFg" cx="20" cy="20" r="16"/></svg>
          <span class="dr-pick-timer" id="drYouTimer" style="display:none;"></span>
        </span>
      </div>
      <span class="dr-your-next" id="drYourNext" style="display:none;"></span>
      <span class="dr-cb-spacer"></span>
      <button class="dr-btn dr-btn-primary" id="drSimStart" style="display:none;">&#9654;&nbsp; Start Draft</button>
      <button class="dr-btn dr-btn-ghost" id="drSimToggle" style="display:none;">Pause</button>
      <button class="dr-btn dr-btn-ghost" id="drAutoBtn" style="display:none;" title="Auto-draft best available on your picks">Auto Draft</button>
      <button class="dr-btn dr-btn-ghost" id="drPractice" style="display:none;">Practice Mock</button>
      <span class="dr-pill dr-pill-you" id="drNextPill" style="display:none;"></span>
      <span class="dr-pill dr-pill-grade" id="drGradePill" style="display:none;cursor:pointer;" title="View your draft report card"></span>
      <div class="dr-side-opts">
        <button type="button" class="dr-cb-icon" id="drThemeToggle" title="Toggle light/dark mode" aria-label="Toggle theme"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button>
        <button type="button" class="dr-cb-icon dr-undo-trigger" id="drUndo" aria-label="Undo last pick" title="Undo last pick"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></svg></button>
        <a class="dr-opts-trigger dr-cs-trigger" id="drOptsCheatSheet" href="/draft/cheat-sheet" rel="noopener" title="Open your value board / cheat sheet (Cmd/Ctrl-click for a new tab)" aria-label="Cheat Sheet"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="8" y="2" width="8" height="4" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M9 12h6M9 16h4"/></svg><span class="dr-cs-trigger-lbl">Cheat</span></a>
        <button type="button" class="dr-cb-icon dr-pt-trigger" id="drPickTradeBtn" aria-label="Pick trade evaluator" title="Pick trade evaluator">Trade</button>
        <button type="button" class="dr-cb-icon" id="drShare" aria-label="Share draft board" title="Share draft board"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg></button>
        <button type="button" class="dr-cb-icon" id="drOptsBtn" aria-label="Settings" title="Settings"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg></button>
        <div class="dr-opts-panel" id="drOptsPanel">
          <!-- Auto-draft settings: mocks only, collapsed by default so the
               menu is not cluttered by three selectors most people set once. -->
          <div class="dr-opts-auto" id="drAutoSettings" style="display:none;">
            <button type="button" class="dr-opts-expander" id="drAutoSettingsToggle" aria-expanded="false" aria-controls="drAutoSettingsBody">
              <span>Auto-draft settings</span>
              <svg class="dr-opts-chev" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
            </button>
            <div class="dr-opts-auto-body" id="drAutoSettingsBody" hidden>
              <select class="dr-sim-speed" id="drSimSpeed" title="Simulation speed">
                <option value="1400">Speed: Slow</option>
                <option value="700" selected>Speed: Normal</option>
                <option value="300">Speed: Fast</option>
                <option value="60">Speed: Instant</option>
              </select>
              <select class="dr-sim-speed" id="drMyStrat" title="Strategy your auto-draft follows on your picks">
                <option value="">Auto: Balanced</option>
                <option value="rb_heavy">Auto: RB heavy</option>
                <option value="wr_heavy">Auto: WR heavy</option>
                <option value="zero_rb">Auto: Zero RB</option>
                <option value="hero_rb">Auto: Hero RB</option>
                <option value="elite_te">Auto: Elite TE</option>
                <option value="early_qb">Auto: Early QB</option>
              </select>
              <select class="dr-sim-speed" id="drMyAgeLean" title="Age lean your auto-draft follows on your picks">
                <option value="">Age: Neutral</option>
                <option value="win_now">Age: Win now</option>
                <option value="youth">Age: Youth</option>
              </select>
            </div>
          </div>
          <div class="dr-opts-sec">
            <button class="dr-btn dr-btn-ghost" id="drSummaryBtn" style="display:none;"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>Summary</button>
            <button class="dr-btn dr-btn-ghost" id="drEdit"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>Edit Setup</button>
            <button class="dr-btn dr-btn-ghost dr-btn-danger" id="drReset"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>Reset</button>
          </div>
        </div>
      </div>
    </header>

    <!-- Draft progress line -->
    <div class="dr-progressline" id="drProgressLine" aria-label="Draft progress">
      <div class="dr-pl-labels">
        <span class="dr-pl-round" id="drPlRound"></span>
        <span class="dr-pl-you"><i aria-hidden="true"></i><span id="drPlNext"></span></span>
        <span class="dr-progress" id="drProgress"></span>
      </div>
      <div class="dr-pl-track" id="drPlTrack">
        <div class="dr-pl-fill" id="drPlFill"></div>
        <span id="drPlTicks" aria-hidden="true"></span>
        <span class="dr-pl-you-mk" id="drPlYou" title="Your next pick"></span>
      </div>
    </div>

    <div class="dr-cols" id="drCols">
      <section class="dr-panel dr-board-panel" aria-label="Draft board">
        <div class="dr-panel-head">
          <h2>Draft Board</h2>
          <span class="dr-count" id="drBoardCount"></span>
          <span class="dr-panel-kicker" id="drBoardKicker"></span>
          <span class="dr-panel-sp"></span>
        </div>
        <div id="drBoardError" style="display:none;"></div>
        <div class="dr-board-scroll"><div class="dr-board" id="drBoard"></div></div>
      </section>
      <section class="dr-panel dr-pool-panel dr-side" id="drSide" aria-label="Player pool">
        <button class="dr-sheet-handle" id="drSheetHandle" aria-label="Resize panel"><span class="dr-sheet-grip"></span></button>
        <div id="drCompleteBar" style="display:none;">
          <button class="dr-btn dr-btn-primary" id="drCompleteSummaryBtn" style="width:100%;">Draft Summary</button>
          <button class="dr-btn dr-btn-deepdive" id="drCompleteDeepDiveBtn" style="width:100%;"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="vertical-align:-2px;margin-right:5px;"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></svg>Deep Dive<span class="dr-dd-prochip">PRO</span></button>
          <button class="dr-btn" id="drCompleteShareBtn" style="width:100%;"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="vertical-align:-1px;margin-right:4px;"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>Share</button>
        </div>
        <div class="dr-panel-head" id="drPoolHead">
          <h2>Best Available</h2>
          <span class="dr-count" id="drBaCount"></span>
        </div>
        <div class="dr-side-head" id="drBestControls">
          <div class="dr-side-controls">
            <!-- Sort control: a custom dropdown (the native <select> popup
                 mis-anchors inside the transformed mobile sheet). data-val holds
                 the current sort; renderBA reads it. -->
            <div class="dr-sortsel" id="drBaSortUI">
              <button type="button" class="dr-sortsel-btn" id="drBaSortBtn" data-val="ps" aria-haspopup="listbox" aria-expanded="false">
                Sort: <span id="drBaSortLbl">Recommendation Rank</span>
                <svg class="dr-sortsel-caret" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>
              </button>
              <div class="dr-sortsel-menu" id="drBaSortMenu" role="listbox" hidden>
                <button type="button" class="dr-sortsel-opt" role="option" data-val="ps">Recommendation Rank</button>
                <button type="button" class="dr-sortsel-opt" role="option" data-val="pickscore">Pick Score</button>
                <button type="button" class="dr-sortsel-opt" role="option" data-val="value">Value</button>
                <button type="button" class="dr-sortsel-opt" role="option" data-val="ppg">Proj PPG</button>
                <button type="button" class="dr-sortsel-opt" role="option" data-val="adp">ADP</button>
              </div>
            </div>
            <input id="drSearch" type="search" placeholder="Search…" autocomplete="off">
            <button class="dr-help-btn" id="drHelpBtn" type="button" aria-label="What do these terms mean?" title="What do these terms mean?">?</button>
          </div>
          <div class="otc-day-filters dr-pos-filters" id="drPosFilters">
            <button class="otc-day-filter dr-pos" data-pos="QB">QB</button>
            <button class="otc-day-filter dr-pos" data-pos="RB">RB</button>
            <button class="otc-day-filter dr-pos" data-pos="WR">WR</button>
            <button class="otc-day-filter dr-pos" data-pos="TE">TE</button>
            <button class="otc-day-filter dr-pos dr-pos-kdef" data-pos="K" style="display:none;">K</button>
            <button class="otc-day-filter dr-pos dr-pos-kdef" data-pos="DEF" style="display:none;">DEF</button>
          </div>
          <div class="dr-adp-src" id="drAdpSrc"></div>
        </div>
        <div id="drBestChips" style="display:none;"></div>
        <div class="dr-ba-list" id="drBaList">
          <div class="sk-list" aria-hidden="true">
            <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
            <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
            <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
            <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
            <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-60"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
            <div class="sk-card-row"><div class="skeleton sk-av"></div><div class="sk-lines"><div class="skeleton skeleton-line w-80"></div><div class="skeleton skeleton-line w-40"></div></div><div class="skeleton sk-chip"></div></div>
          </div>
        </div>
      </section>
      <!-- Assistant rail: Queue / My Team / Team Needs / League Activity -->
      <aside class="dr-rail" id="drRail" aria-label="Assistant rail">
        <div class="dr-rail-bar">
          <span class="dr-rail-bar-lbl">Assistant</span>
          <button type="button" class="dr-rail-collapse" id="drRailCollapse" aria-label="Collapse queue and team panel" title="Collapse this panel so the draft board gets the space">&#8250;&#8250;</button>
        </div>
        <section class="dr-panel" id="drQueuePanel" aria-label="Queue">
          <div class="dr-panel-head"><h2>Queue</h2><span class="dr-count" id="drQueueCount"></span></div>
          <div class="dr-queue-list" id="drQueueList"></div>
        </section>
        <section class="dr-panel" id="drMyTeamPanel" aria-label="My team">
          <div class="dr-panel-head"><h2>My Team</h2><span class="dr-count" id="drMyTeamCount"></span></div>
          <div class="dr-myteam" id="drMyTeamList"></div>
        </section>
        <section class="dr-panel" id="drNeedsPanel" aria-label="Team needs">
          <div class="dr-panel-head"><h2>Team Needs</h2><span class="dr-count" id="drNeedsCount"></span></div>
          <div class="dr-needs-matrix" id="drNeedsMatrix"></div>
        </section>
        <section class="dr-panel" id="drLeaguePanel" aria-label="League activity">
          <div class="dr-panel-head"><h2 id="drLeagueHeadTitle">League Activity</h2></div>
          <div class="dr-feed" id="drLeagueFeed"></div>
        </section>
      </aside>
    </div>
    <!-- Completed-draft overview: a finished draft is a review page with a
         single full-width column. The tab row swaps three panes in place:
         Overview (board + slim summary bar), Draft Grades (the league
         grades/recap panel) and My Team (the my-team panel). The board,
         league and my-team panels are MOVED into these panes by
         _applyCompleteLayout() in draft_room.js; live drafts never see
         this container and keep the 3-column room untouched. The ghost
         actions delegate to the complete bar's own buttons (Summary /
         Deep Dive / Share) so their handlers and PRO gating are shared. -->
    <div class="dr-cv" id="drCompleteView" style="display:none;">
      <div class="dr-cv-tabrow">
        <div class="dr-cv-tabs" role="tablist" aria-label="Completed draft views">
          <button type="button" class="dr-cv-tab is-active" data-cvtab="overview" role="tab" aria-selected="true">Overview</button>
          <button type="button" class="dr-cv-tab" data-cvtab="grades" role="tab" aria-selected="false">Draft Grades</button>
          <button type="button" class="dr-cv-tab" data-cvtab="myteam" role="tab" aria-selected="false">My Team</button>
        </div>
        <div class="dr-cv-actions">
          <button type="button" class="dr-cv-ghost" id="drCvSummaryBtn">Summary</button>
          <button type="button" class="dr-cv-ghost" id="drCvDeepDiveBtn">Deep Dive</button>
          <button type="button" class="dr-cv-ghost" id="drCvShareBtn">Share</button>
        </div>
      </div>
      <div class="dr-cv-pane" id="drCvOverview">
        <div id="drCvBoardMount"></div>
        <div class="dr-sb" id="drSummaryBar" style="display:none;"></div>
      </div>
      <div class="dr-cv-pane" id="drCvGrades" style="display:none;"></div>
      <div class="dr-cv-pane" id="drCvMyTeam" style="display:none;"></div>
    </div>
    <button type="button" class="dr-rail-open" id="drRailOpen" hidden>&#8249;&#8249;&nbsp; Queue / My Team</button>
  </div>

  <!-- Player preview / draft confirm -->
  <div class="dr-preview-overlay" id="drPreview" style="display:none;">
    <div class="dr-preview-card" id="drPreviewCard"></div>
  </div>

  <!-- Player comparison -->
  <div class="dr-cmp-overlay" id="drCompare" style="display:none;">
    <div class="dr-cmp-card" id="drCompareCard"></div>
  </div>
  <!-- Team needs tooltip (board cell hover) -->
  <div id="drTeamTip" style="display:none;position:fixed;z-index:300;pointer-events:none;"></div>

  <!-- End-of-draft summary -->
  <div class="dr-summary-overlay" id="drSummary" style="display:none;">
    <div class="dr-summary-card" id="drSummaryCard"></div>
  </div>

  <!-- Deep Dive analyzer (Pro) -->
  <div class="dr-dd-overlay" id="drDeepDive" style="display:none;">
    <div class="dr-dd-card" id="drDeepDiveCard"></div>
  </div>

  <!-- Glossary / term explainer -->
  <div class="dr-gloss-overlay" id="drGloss" style="display:none;">
    <div class="dr-gloss-card">
      <button class="dr-gloss-close" id="drGlossClose" aria-label="Close">&times;</button>
      <div class="dr-gloss-title">What the numbers mean</div>
      <div id="drGlossBody"></div>
    </div>
  </div>

  <!-- Share preview -->
  <div class="dr-shareview-overlay" id="drShareView" style="display:none;">
    <div class="dr-shareview-card">
      <button class="dr-prev-close" id="drShareViewClose" aria-label="Close">&times;</button>
      <div class="dr-shareview-tabs" id="drShareViewTabs">
        <button class="dr-shareview-tab is-active" data-sv="dark">Dark</button>
        <button class="dr-shareview-tab" data-sv="light">Light</button>
      </div>
      <img class="dr-shareview-img" id="drShareViewImg" alt="Draft preview">
      <div class="dr-shareview-footer">
        <button class="dr-btn dr-btn-primary" id="drShareViewShare"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="vertical-align:-1px;margin-right:4px;"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>Share</button>
        <button class="dr-btn" id="drShareViewDl">Download</button>
      </div>
    </div>
  </div>

  <!-- In-draft cheat sheet (chrome-less iframe embed) -->
  <div class="dr-cheat-overlay" id="drCheatSheet" role="dialog" aria-modal="true" aria-labelledby="drCheatTitle" style="display:none;">
    <div class="dr-cheat-card">
      <div class="dr-cheat-head">
        <span class="dr-cheat-title" id="drCheatTitle">Cheat Sheet</span>
        <a class="dr-cheat-pop" id="drCheatPop" href="/draft/cheat-sheet" target="_blank" rel="noopener" title="Open in a new tab">Open in tab &#8599;</a>
        <button class="dr-cheat-close" id="drCheatClose" aria-label="Close">&times;</button>
      </div>
      <iframe class="dr-cheat-frame" id="drCheatFrame" title="Draft cheat sheet"></iframe>
    </div>
  </div>

  <!-- Custom modal (replaces browser confirm/alert) -->
  <div id="drModal" style="display:none;position:fixed;inset:0;z-index:9999;background:rgba(0,0,0,.52);align-items:center;justify-content:center;padding:20px;">
    <div class="dr-modal-box">
      <div class="dr-modal-msg" id="drModalMsg"></div>
      <div class="dr-modal-btns" id="drModalBtns"></div>
    </div>
  </div>
</div>


"""


def build_draft_history_body(
        league_id: Optional[str],
        season: Optional[int],
        platform: Optional[str] = None,
) -> str:
    """Draft History page: the league's real drafts (from Sleeper), openable by
    any league member to review the board."""
    has_league = bool(league_id and platform and season)
    base = f"/{platform}/{int(season)}/{league_id}/draft" if has_league else "/draft"
    cfg = {
        "base": base,
        "leagueId": league_id or "",
        "platform": platform or "sleeper",
        "season": int(season) if season else None,
        "hasLeague": has_league,
    }
    cfg_json = json.dumps(cfg)
    return (
            f'<script>window.__draftHistCfg = {cfg_json};</script>\n'
            + _DRAFT_HISTORY_HTML
    )


_DRAFT_HISTORY_HTML = r"""
<div class="dr-wrap">
  <div class="dr-hero">
    <h1 class="dr-title page-head-title">Draft History</h1>
    <p class="dr-sub">Every draft in your league's history. Open any board to review the picks pick-by-pick.</p>
    <div class="dr-hero-actions">
      <a class="dr-hero-link" id="drHistToRoom" href="/draft">&larr; Draft Room</a>
      <a class="dr-hero-link" id="drHistToRecap" href="/draft/recap" hidden>Draft Recap</a>
    </div>
  </div>
  <div id="drHistList" class="dr-hist-list">
    <div class="dr-loading"><div class="loading-spinner" style="width:22px;height:22px;"></div><span>Loading…</span></div>
  </div>
</div>

<style>
  .dr-wrap { max-width: 900px; margin: 0 auto; padding: 14px 14px 48px; }
  .dr-hero { margin-bottom: 18px; }
  .dr-title { font-size: 22px; font-weight: 800; color: var(--text); margin: 0 0 4px; letter-spacing: -0.02em; text-align: left; }
  .dr-title::after { content: none; display: none; }
  .dr-sub { font-size: 15px; color: var(--text-muted); margin: 0; line-height: 1.5; max-width: 520px; }
  .dr-hero-actions { display: inline-flex; gap: 8px; margin-top: 12px; }
  .dr-hero-link {
    display: inline-flex; align-items: center; padding: 7px 12px; font-size: 13px; font-weight: 700;
    color: var(--text-muted); text-decoration: none; border: 1px solid var(--border);
    border-radius: var(--radius-pill, 8px); background: color-mix(in srgb, var(--card) 80%, transparent);
    transition: color .15s, border-color .15s, background .15s;
  }
  .dr-hero-link:hover {
    color: var(--brand-blue, #3b82f6); border-color: color-mix(in srgb, var(--brand-blue, #3b82f6) 45%, var(--border));
    background: color-mix(in srgb, var(--brand-blue, #3b82f6) 8%, transparent); text-decoration: none;
  }
  .dr-hist-list { display: flex; flex-direction: column; gap: 10px; position: relative; z-index: 1; }
  .dr-hist-card { display: flex; align-items: center; gap: 12px; padding: 14px 16px; border: 1px solid var(--border);
    border-radius: 12px; background: var(--card); box-shadow: var(--shadow-sm, 0 2px 8px rgba(15, 23, 42, 0.05)); }
  .dr-hist-body { flex: 1; min-width: 0; }
  .dr-hist-title { font-size: 15px; font-weight: 700; color: var(--text); }
  .dr-hist-meta { font-size: 13px; color: var(--text-muted); margin-top: 2px; }
  .dr-hist-tag { font-size: 11px; font-weight: 800; text-transform: uppercase; padding: 1px 7px; border-radius: var(--radius-pill, 8px);
    background: color-mix(in srgb, var(--accent) 14%, transparent); color: var(--accent,#38bdf8); margin-right: 6px;
    border: 1px solid color-mix(in srgb, currentColor 30%, transparent); }
  .dr-hist-tag-live { background: color-mix(in srgb, var(--loss) 16%, transparent); color: var(--loss); }
  .dr-hist-tag-complete { background: rgba(148,163,184,.16); color: var(--text-subtle); }
  .dr-hist-actions { display: flex; gap: 6px; flex-shrink: 0; }
  .dr-btn { padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 700; cursor: pointer;
    border: 1px solid var(--border); background: var(--bg); color: var(--text); text-decoration: none; }
  .dr-btn-primary { background: var(--accent,#38bdf8); border-color: var(--accent,#38bdf8); color: var(--on-accent, #fff); }
  .dr-btn-danger { color: var(--loss); border-color: color-mix(in srgb, var(--loss) 40%, transparent); background: transparent; }
  .dr-loading {
    display: flex; align-items: center; justify-content: center; gap: 10px;
    padding: 28px 16px; color: var(--text-muted); font-size: 13px;
  }
  .dr-hist-empty {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 6px; padding: 36px 18px; text-align: center; color: var(--text-muted); font-size: 13px;
    line-height: 1.45;
  }
</style>

<script>
(function(){
  var cfg = window.__draftHistCfg || { base: '/draft', hasLeague: false };
  var listEl = document.getElementById('drHistList');
  // Point the hero's Draft Room link at the league-scoped board when available.
  var _toRoom = document.getElementById('drHistToRoom');
  if (_toRoom && cfg.base) _toRoom.setAttribute('href', cfg.base);
  // Draft Recap grades the league's most recent draft by actual performance;
  // only meaningful with a league context (cfg.base is the league draft URL).
  var _toRecap = document.getElementById('drHistToRecap');
  if (_toRecap && cfg.hasLeague && cfg.base) {
    _toRecap.setAttribute('href', cfg.base + '/recap');
    _toRecap.hidden = false;
  }

  function esc(s){ return String(s == null ? '' : s).replace(/[&<>"]/g, function(c){
    return ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]; }); }

  function statusTag(s){
    var c = (s === 'drafting') ? 'dr-hist-tag-live' : (s === 'complete' ? 'dr-hist-tag-complete' : '');
    var label = (s === 'drafting') ? 'Live now' : (s === 'pre_draft' ? 'Upcoming' : (s === 'complete' ? 'Complete' : (s || '')));
    return '<span class="dr-hist-tag ' + c + '">' + esc(label) + '</span>';
  }

  function histEmpty(title, message, htmlMsg){
    if (htmlMsg) {
      listEl.innerHTML = '<div class="empty-state is-compact">'
        + '<p class="empty-state-title">' + esc(title) + '</p>'
        + '<p class="empty-state-msg">' + htmlMsg + '</p></div>';
      return;
    }
    if (window.brEmptyState) {
      window.brEmptyState(listEl, { icon: 'empty', title: title, message: message, compact: true });
      return;
    }
    listEl.innerHTML = '<div class="empty-state is-compact"><p class="empty-state-title">'
      + esc(title) + '</p><p class="empty-state-msg">' + esc(message) + '</p></div>';
  }

  function render(drafts){
    if (!drafts.length){
      histEmpty('No drafts yet', 'Drafts for this league will show up here once they are created.');
      return;
    }
    // Live/upcoming first, then completed; newest season first within each.
    var rank = { drafting: 0, pre_draft: 1, complete: 2 };
    drafts.sort(function(a, b){
      var ra = (rank[a.status] != null ? rank[a.status] : 3), rb = (rank[b.status] != null ? rank[b.status] : 3);
      if (ra !== rb) return ra - rb;
      return (Number(b.season) || 0) - (Number(a.season) || 0);
    });
    var html = '';
    drafts.forEach(function(d){
      var typeLabel = d.draft_type ? (d.draft_type.charAt(0).toUpperCase() + d.draft_type.slice(1)) : 'Draft';
      var title = (d.season ? (String(d.season) + ' ') : '') + typeLabel + ' Draft'
        + ' · ' + (d.teams || '?') + ' teams · ' + (d.rounds || '?') + ' rounds';
      html += '<div class="dr-hist-card">'
        + '<div class="dr-hist-body"><div class="dr-hist-title">' + esc(title) + ' ' + statusTag(d.status) + '</div>'
        + '<div class="dr-hist-meta">' + esc((d.order || 'snake')) + ' order</div></div>'
        + '<div class="dr-hist-actions">'
        + '<a class="dr-btn dr-btn-primary" href="' + esc(cfg.base) + '?live=' + encodeURIComponent(d.draft_id) + '">Open board</a>'
        + '</div></div>';
    });
    listEl.innerHTML = html;
  }

  function loadList(){
    if (!cfg.hasLeague){
      histEmpty('Open from your league', '',
        'Open Draft History from your league to see its drafts. '
        + 'You can still run a mock in the <a href="' + esc(cfg.base) + '">Draft Room</a>.');
      return;
    }
    return fetch('/api/draft/detect?history=1&platform=' + encodeURIComponent(cfg.platform)
        + '&league_id=' + encodeURIComponent(cfg.leagueId) + '&season=' + (cfg.season || ''), { cache: 'no-store' })
      .then(function(r){ return r.json(); })
      .then(function(resp){
        if (resp.unsupported){
          var plat = String(cfg.platform || '').toLowerCase();
          if (plat === 'espn') {
            histEmpty('ESPN drafts are not listed here', 'Open the Draft Room to run a mock. Live ESPN draft boards are not imported into Draft History.');
          } else if (!cfg.hasLeague) {
            histEmpty('Open from your league', '',
              'Open Draft History from your league to see its drafts. '
              + 'You can still run a mock in the <a href="' + esc(cfg.base) + '">Draft Room</a>.');
          } else {
            histEmpty('Sleeper only', 'Draft history is available for Sleeper leagues. Other platforms can still run a mock in the Draft Room.');
          }
          return;
        }
        render(resp.drafts || []);
      })
      .catch(function(){
        if (window.brErrorState) window.brErrorState(listEl, 'Could not load drafts.', loadList, { compact: true });
        else listEl.innerHTML = '<div class="dr-hist-empty">Could not load drafts.</div>';
      });
  }

  // Targeted refresh: the history list is the page's only data, and
  // its loader is idempotent with no user state to preserve.
  window.brPageRefresh = function(){
    if (!listEl || listEl.isConnected === false) {
      delete window.brPageRefresh;
      return Promise.resolve();
    }
    return Promise.resolve(loadList()).then(function(){
      if (listEl.textContent.indexOf('Could not load drafts.') !== -1) {
        throw new Error('draft history load failed');
      }
    });
  };

  loadList();
})();
</script>
"""
