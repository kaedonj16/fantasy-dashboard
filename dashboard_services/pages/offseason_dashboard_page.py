"""Offseason dashboard HTML builder.

Moved from app.py so the Flask monolith can keep shrinking. Helpers that still
live in app.py are lazy-imported inside the builder (request time).
"""
from __future__ import annotations

from typing import Dict

def build_offseason_dashboard_body(ctx: dict, generic: bool = False) -> str:
    from app import (  # noqa: E402  (lazy: avoids a circular import at module load)
        _render_do_next_waiver_card,
        _league_is_redraft,
        _rank_move_html,
        _ranking_movement,
        _render_season_review_card,
        _section_title_link,
        get_model_value_table_cached,
        url_for,
    )

    if generic:
        # The generic body is cached per league in page_html (see
        # build_dashboard_body): build from a viewer-less shallow copy
        # so no viewer data can enter it. The offseason body's viewer
        # pieces -- season review, Front Office prompt, projected
        # playoff tile -- render as lazy mounts the client fills from
        # the cache-only /api/dashboard-section API (the in-season
        # pattern), so a signed-in viewer gets his own cards and a
        # guest's mounts simply unwrap. See the mount overrides below
        # and _offseason_generic_fill_script.
        ctx = dict(ctx)
        ctx["viewer"] = {}

    league = ctx["league"]
    platform = ctx["platform"]
    season = ctx["season"]
    rosters = ctx["rosters"]
    roster_map = ctx["roster_map"]
    # Read the live cached model table directly (the same source the player modal
    # uses) instead of ctx["model_value_table"], which gets pinned into the
    # longer-lived league-context cache and goes stale -- making the waiver list
    # and roster values disagree with the modal after a value rebuild.
    model_value_table = list(get_model_value_table_cached() or []) or (ctx.get("model_value_table") or [])
    ctx["model_value_table"] = model_value_table

    viewer = ctx.get("viewer") or {}
    viewer_roster_id = viewer.get("viewer_roster_id")

    # Season-in-review of the just-completed season (renders nothing if the
    # offseason ctx has no finalized weekly data for the viewer).
    season_review_html = _render_season_review_card(
        ctx, viewer_roster_id, ctx.get("df_weekly"), ctx.get("team_stats")
    )

    # Draft / kickoff countdown state (shared with the calendar timeline).
    _cd = _offseason_countdown(ctx)

    # The one value pass every offseason surface reads: snapshot cards,
    # per-position values, viewer picks (see _offseason_prep).
    _prep = _offseason_prep(ctx, model_value_table)
    roster_cards = _prep["roster_cards"]
    pick_by_key = _prep["pick_by_key"]

    # Day-over-day movement in the value ranking (▲/▼ spots), so a trade shows up.
    # Its own kind: this leaderboard's value math is computed here, independently
    # of the standings value table, so they must not share a daily snapshot.
    _snap_mv = _ranking_movement(
        ctx.get("league_id"), season, "dash_value",
        [c["roster_id"] for c in roster_cards])

    # Value leaderboard: rank medallion (gold/silver/bronze for the top 3), a bar
    # scaled to the leader so magnitudes read at a glance, and canonical chips.
    max_value = roster_cards[0]["roster_value"] if roster_cards and roster_cards[0]["roster_value"] > 0 else 1
    ranked_snapshot_html = []
    for idx, card in enumerate(roster_cards, start=1):
        rv = card["roster_value"]
        pct = max(4, min(100, round(rv / max_value * 100)))
        fr = card["first_round_count"]
        pc = card["pick_count"]
        chips = []
        if fr > 0:
            chips.append(f"<span class='chip chip--sm'>{fr} first{'s' if fr != 1 else ''}</span>")
        if pc > 0:
            chips.append(f"<span class='chip chip--sm'>{pc} future pick{'s' if pc != 1 else ''}</span>")
        chips_html = f"<div class=\"os-snap-chips\">{''.join(chips)}</div>" if chips else ""
        medal_cls = f"is-{idx}" if idx <= 3 else ""
        ranked_snapshot_html.append(
            f"""
            <div class="os-snap-row {medal_cls} team-clickable" style="cursor:pointer;" data-roster-id="{card['roster_id']}" data-team-name="{card['team_name']}">
              <div class="os-snap-medal">{idx}{_rank_move_html(_snap_mv.get(str(card['roster_id'])))}</div>
              <div class="os-snap-body">
                <div class="os-snap-head">
                  <div class="os-snap-name">{card['team_name']}</div>
                  <div class="os-snap-valblock">
                    <div class="os-snap-value">{rv:,.0f}</div>
                    <div class="os-snap-kicker">Total value</div>
                  </div>
                </div>
                <div class="os-snap-bar"><span style="width:{pct}%"></span></div>
                {chips_html}
              </div>
            </div>
            """
        )

    roster_cards_html = "".join(ranked_snapshot_html)

    _draft_url = url_for("tool_pages.page_draft_room", platform=platform, season=season, league_id=ctx.get("league_id"))
    _cheat_url = url_for("tool_pages.page_cheat_sheet", platform=platform, season=season, league_id=ctx.get("league_id"))

    # Draft prep follows the league type (no user-facing toggle): dynasty
    # leagues are heading into a rookie draft, so prep points at the
    # prospect board and the draft room; keeper/redraft leagues prep for
    # their full draft with the draft room and the cheat sheet.
    if not _league_is_redraft(ctx):
        _rookie_url = url_for("page_prospects", platform=platform, season=season, league_id=ctx.get("league_id"))
        _draft_prep_hrefs = [
            ("Rookie Prospects", _rookie_url),
            ("Draft Room", _draft_url),
        ]
    else:
        _draft_prep_hrefs = [
            ("Draft Room", _draft_url),
            ("Cheat Sheet", _cheat_url),
        ]

    _do_next_html = _render_do_next_waiver_card(
        ctx,
        model_value_table,
        platform=platform,
        season=season,
        league_id=ctx.get("league_id"),
        draft_prep_hrefs=_draft_prep_hrefs,
    )

    _action_queue_html = f"""
        <div class="os-action-queue os-tab-panel os-tab-active" id="os-jump-actions">
          {_do_next_html}
        </div>"""

    gm_card_html = _offseason_gm_card_html(
        viewer_roster_id, viewer.get("viewer_team_name"),
        ctx.get("league_id"), ctx.get("season"), ctx.get("platform"))

    # Projected playoff-odds tile -- serve a warm cache on first paint; a cold
    # sim is kicked off in the background and the client fills or removes the tile.
    _os_playoff_tile_html = _offseason_playoff_tile_html(ctx, viewer_roster_id)

    if generic:
        # The odds tile inside the generic hero rides as its lazy mount;
        # the hero fill swaps the whole hero for the viewer's version
        # (with the real tile) once a viewer resolves.
        _os_playoff_tile_html = _OS_PLAYOFF_MOUNT_HTML

    # Viewer-first hero (team identity on top, four viewer stat columns
    # below) + the offseason calendar timeline (league-level dates, so it
    # renders identically in both bodies).
    hero_html = _offseason_hero_html(ctx, _prep, _cd, _os_playoff_tile_html)
    timeline_html = _offseason_timeline_html(ctx, _cd)

    # Viewer rail cards + trade matches: inline for a resolved viewer,
    # lazy mounts in the generic body (filled from /api/dashboard-section).
    if generic:
        hero_html = _OS_HERO_MOUNT_OPEN + hero_html + "</div>"
        shape_html = _OS_SHAPE_MOUNT_HTML
        capital_html = _OS_CAPITAL_MOUNT_HTML
        trend_html = _OS_TREND_MOUNT_HTML
        matches_html = _OS_MATCHES_MOUNT_HTML
    else:
        shape_html = _offseason_roster_shape_html(ctx, _prep)
        capital_html = _offseason_draft_capital_html(ctx, _prep)
        trend_html = _offseason_value_trend_html(ctx, _prep)
        matches_html = _offseason_trade_matches_html(ctx, _prep)

    if generic:
        # The viewer pieces computed above are empty under the stripped
        # viewer; the generic body carries lazy mounts in their slots
        # instead, filled per viewer from /api/dashboard-section (the
        # Report panel's gm + review mounts).
        season_review_html = _OS_REVIEW_MOUNT_HTML
        gm_card_html = _OS_GM_MOUNT_HTML

    body = f"""
    <div class="os-layout">
      <aside class="os-left-col os-tab-panel os-side-rail" id="os-jump-roster">
        <section class="os-card os-card-soft os-col-fill">
          <div class="os-section-head">
            <div class="os-section-head-content">
              {_section_title_link("Offseason Team Snapshot", "page_teams", platform, season, ctx.get("league_id"))}
              <div class="os-section-subtitle">Roster value and future capital across the league</div>
            </div>
            <div class="os-section-head-actions">
              <button type="button" class="card-collapse-toggle" aria-label="Toggle section" aria-expanded="true" data-target="team-snapshot-body">▼</button>
            </div>
          </div>
          <div class="os-snapshot-list card-collapsible-body" id="team-snapshot-body">
            {roster_cards_html or "<p>No offseason roster data available yet.</p>"}
          </div>
        </section>
      </aside>

      <main class="os-main-col">
        {hero_html}
        {timeline_html}
        <div id="sinceLastVisitCard" class="slv-wrap" data-slv-init="1"></div>

        <nav class="os-jump-nav" aria-label="Jump to section">
          <button type="button" class="active" data-jump="os-jump-actions">Actions</button>
          <button type="button" data-jump="os-jump-report">Report</button>
          <button type="button" data-jump="os-jump-roster">Team Values</button>
          <button type="button" data-jump="os-jump-teams">My Team</button>
        </nav>

        {_action_queue_html}

        {matches_html}

        <div id="os-jump-report" class="os-tab-panel">
          {gm_card_html}
          {season_review_html}
        </div>

      </main>

      <aside class="os-right-col os-tab-panel os-side-rail" id="os-jump-teams">
        {shape_html}
        {capital_html}
        {trend_html}
      </aside>
    </div>
    <script>
    (function(){{
      var nav = document.querySelector('.os-jump-nav');
      if (!nav) return;
      var ids = Array.prototype.map.call(nav.querySelectorAll('[data-jump]'), function(b){{ return b.getAttribute('data-jump'); }});
      function activate(id){{
        ids.forEach(function(pid){{
          var p = document.getElementById(pid);
          if (p) p.classList.toggle('os-tab-active', pid === id);
        }});
        nav.querySelectorAll('button').forEach(function(x){{ x.classList.toggle('active', x.getAttribute('data-jump') === id); }});
      }}
      nav.querySelectorAll('[data-jump]').forEach(function(btn){{
        btn.addEventListener('click', function(){{ activate(btn.getAttribute('data-jump')); }});
      }});
      var init = nav.querySelector('button.active') || nav.querySelector('button');
      if (init) activate(init.getAttribute('data-jump'));
    }})();
    </script>
    """
    if generic:
        body += _offseason_generic_fill_script(
            platform, season, ctx.get("league_id"))
    return body


# ── Generic-body lazy mounts (shell-first sections) ─────────────────────
# In a generic (per-league cached) offseason body, the viewer-specific
# pieces render as these invisible mounts; the client fills each from
# the cache-only /api/dashboard-section API (see
# _offseason_generic_fill_script) and removes the mount when the
# section renders empty for the viewer. The gm mount shares its section
# name with the in-season Front Office card (the endpoint dispatches
# on the ctx's offseason_mode); the review mount reuses the in-season
# season-review renderer outright -- both bodies call
# _render_season_review_card with the same ctx fields.
_OS_GM_MOUNT_HTML = '<div data-dash-section="gm"></div>'
_OS_REVIEW_MOUNT_HTML = '<div data-dash-section="review"></div>'
_OS_PLAYOFF_MOUNT_HTML = '<div data-dash-section="os_playoff"></div>'
# The hero is the exception (the in-season hero pattern): the generic
# hero itself is the guest content, so it rides WRAPPED in the mount
# and an empty answer (no viewer resolved) unwraps it and keeps it.
_OS_HERO_MOUNT_OPEN = '<div data-dash-section="hero">'
_OS_SHAPE_MOUNT_HTML = '<div data-dash-section="os_shape"></div>'
_OS_CAPITAL_MOUNT_HTML = '<div data-dash-section="os_capital"></div>'
_OS_TREND_MOUNT_HTML = '<div data-dash-section="os_trend"></div>'
_OS_MATCHES_MOUNT_HTML = '<div data-dash-section="os_matches"></div>'


def _offseason_gm_card_html(viewer_roster_id, viewer_team_name, league_id,
                            season, platform) -> str:
    """Offseason Front Office Report prompt card (prompt-only until
    Generate Report), extracted from build_offseason_dashboard_body so
    the section API renders identical markup for the generic body's
    lazy mount. "" when the viewer has no roster in this league."""
    gm_card_html = ""
    if viewer_roster_id:
        # Show button to generate GM memo instead of auto-generating
        gm_card_html = f"""
        <section class="os-card">
          <div class="os-section-head">
            <div class="os-section-head-content">
              <h2 class="os-section-title">Front Office Report</h2>
              <div class="os-section-subtitle">{viewer_team_name or "Your Team"}</div>
            </div>
            <div class="os-section-head-actions">
              <button type="button" id="generateGmMemoBtn" class="recap-generate-btn"
                      data-league-id="{league_id}"
                      data-season="{season}"
                      data-platform="{platform}"
                      data-viewer-roster-id="{viewer_roster_id}">
                Generate Report
              </button>
              <button type="button" class="card-collapse-toggle" aria-label="Toggle section" aria-expanded="true" data-target="gm-memo-body">▼</button>
            </div>
          </div>
          <div class="os-ai-copy card-collapsible-body" id="gm-memo-body">
            <div class="otc-ai-empty" id="gm-memo-empty">
              <div class="otc-ai-empty-sub">
                Get personalized analysis on your roster, trade targets, and offseason strategy.
              </div>
            </div>
            <div class="otc-ai-empty" id="gm-memo-loading" style="display:none;">
              <div class="otc-ai-empty-title">Analyzing Your Roster...</div>
              <div class="otc-ai-empty-sub">
                <div class="loading-spinner" style="margin: 10px auto; width: 30px; height: 30px; border: 3px solid var(--border); border-radius: 50%; border-top-color: var(--accent); animation: spin 1s linear infinite; border-right-color: transparent;"></div>
              </div>
            </div>
            <div id="gm-memo-result" style="display:none;"></div>
          </div>
        </section>
        """
    return gm_card_html


def dashboard_offseason_gm_section_html(ctx: dict) -> str:
    """The viewer's offseason Front Office prompt card for
    /api/dashboard-section (the generic offseason body's gm mount)."""
    viewer = ctx.get("viewer") or {}
    return _offseason_gm_card_html(
        viewer.get("viewer_roster_id"), viewer.get("viewer_team_name"),
        ctx.get("league_id"), ctx.get("season"),
        ctx.get("platform", "sleeper"))


# The tile's own fill: fetch the sim odds and fill the tile in place, or
# remove it when the sim has no genuine preseason projection for the
# viewer. The script rides INSIDE the tile fragment so the section
# fill's swap re-activates it exactly as the inline body did.
_OS_PLAYOFF_TILE_SCRIPT = """
<script>
(function() {
  var el = document.getElementById('os-playoff-tile');
  if (!el) return;
  if (el.classList.contains('is-loaded')) return;
  var rid = el.getAttribute('data-roster');
  var qs = 'platform=' + encodeURIComponent(el.getAttribute('data-platform')) +
           '&league_id=' + encodeURIComponent(el.getAttribute('data-league')) +
           '&season=' + encodeURIComponent(el.getAttribute('data-season'));
  fetch('/api/playoff-odds?' + qs)
    .then(function(r) { return r.ok ? r.json() : null; })
    .then(function(d) {
      var odds = (d && d.odds) || [];
      var row = null;
      for (var i = 0; i < odds.length; i++) {
        if (String(odds[i].roster_id) === String(rid)) { row = odds[i]; break; }
      }
      // Only a genuine preseason projection belongs here; if the sim
      // couldn't project (no schedule/rosters yet) there's nothing to show.
      if (!row || !row.is_projected) { el.remove(); return; }
      var pct = Math.round(row.playoff_pct || 0);
      var valEl = document.getElementById('os-playoff-val');
      var subEl = document.getElementById('os-playoff-sub');
      if (valEl) {
        if (window.brCountUp) window.brCountUp(valEl, { to: pct, dp: 0, suffix: '%', dur: 800 });
        else valEl.textContent = pct + '%';
      }
      var first = Math.round(row.first_seed_pct || 0);
      if (subEl) subEl.textContent = first > 0
        ? ('Projected · ' + first + '% top seed')
        : 'Projected from current rosters';
      el.classList.add('is-loaded');
    })
    .catch(function() { el.remove(); });
})();
</script>"""


def _offseason_playoff_tile_html(ctx: dict, viewer_roster_id) -> str:
    """The viewer's projected playoff-odds tile: a warm sim cache
    fills it on first paint; a cold sim leaves the placeholder and the
    tile's own script fills or removes it from /api/playoff-odds.
    Extracted from build_offseason_dashboard_body so the section API
    renders the identical tile for the generic body's lazy mount.
    "" when the viewer has no roster in this league."""
    from app import (  # noqa: E402  (lazy: avoids a circular import)
        _playoff_sim_cached,
        _playoff_tile_from_cache,
        html,
        logger,
    )

    if not viewer_roster_id:
        return ""
    platform = ctx.get("platform")
    season = ctx.get("season")
    _os_val, _os_sub, _os_loaded = "-", "Projecting&hellip;", ""
    try:
        _os_warm = _playoff_sim_cached(ctx, platform, block=False) or []
        _os_filled = _playoff_tile_from_cache(
            _os_warm, viewer_roster_id, projected=True)
        if _os_filled:
            _os_val = f"{_os_filled[0]}%"
            _os_sub = html.escape(_os_filled[1])
            _os_loaded = " is-loaded"
    except Exception:
        logger.debug("offseason playoff prefetch failed", exc_info=True)
    return f"""<div class="os-stat-card os-stat-playoff{_os_loaded}" id="os-playoff-tile"
          data-platform="{html.escape(str(platform))}"
          data-league="{html.escape(str(ctx.get('league_id', '')))}"
          data-season="{html.escape(str(season))}"
          data-roster="{html.escape(str(viewer_roster_id))}">
          <div class="os-stat-label">Projected playoff odds</div>
          <div class="os-stat-value" id="os-playoff-val">{_os_val}</div>
          <div class="os-stat-sub" id="os-playoff-sub">{_os_sub}</div>
          {_OS_PLAYOFF_TILE_SCRIPT}
        </div>"""


def dashboard_offseason_playoff_section_html(ctx: dict) -> str:
    """The viewer's projected playoff-odds tile for
    /api/dashboard-section (the generic offseason body's os_playoff
    mount). Offseason-only: an in-season ctx answers "" (the in-season
    dashboard carries its own hero playoff tile), as does a ctx with
    no resolved viewer -- the client then removes the mount."""
    if not ctx.get("offseason_mode"):
        return ""
    viewer = ctx.get("viewer") or {}
    return _offseason_playoff_tile_html(ctx, viewer.get("viewer_roster_id"))


def _offseason_generic_fill_script(platform, season, league_id) -> str:
    """Client fill for the generic offseason body's lazy mounts (the
    in-season _dash_generic_fill_script contract): poll the cache-only
    section API per section while it reports pending, then swap the
    mount for the rendered section, or remove the mount when the
    section renders empty for this viewer. Scripts inside a swapped
    fragment are re-activated after the swap (the odds tile's fill
    script must run). Retries continue on a capped backoff until the
    section is ready and the loop re-arms on visibility / focus, so a
    section is never stranded; the offseason mounts are invisible, so
    the in-season failure note has no placeholder to attach to."""
    import json as _json

    qs = (
        "platform=" + str(platform)
        + "&season=" + str(season) + "&league_id=" + str(league_id)
    )
    return f"""
<script>
(function() {{
  var qs = {_json.dumps(qs)};
  var SECTIONS = ['hero', 'gm', 'review', 'os_playoff', 'os_shape',
    'os_capital', 'os_trend', 'os_matches'];
  var pending = {{}};
  var flying = {{}};
  var startedAt = {{}};
  var fillWaiters = [];
  function anyPending() {{
    return SECTIONS.some(function(s) {{ return !!pending[s]; }});
  }}
  function notifyFillWaiters() {{
    if (anyPending()) return;
    var w = fillWaiters.splice(0, fillWaiters.length);
    w.forEach(function(fn) {{ fn(); }});
  }}
  function viewerSignedIn() {{
    var m = document.querySelector('meta[name="br-viewer-state"]');
    var c = m ? (m.getAttribute('content') || '') : '';
    return c.indexOf('v1:1:') === 0;
  }}
  function swapIn(section, mount, htmlText) {{
    if (!mount) return;
    if (!htmlText) {{
      if (section === 'hero') {{
        // The generic hero IS the guest view: unwrap, don't remove.
        while (mount.firstChild) {{
          mount.parentNode.insertBefore(mount.firstChild, mount);
        }}
      }}
      mount.remove();
      return;
    }}
    var t = document.createElement('div');
    t.innerHTML = htmlText;
    var frag = t.firstElementChild || mount;
    mount.replaceWith(frag);
    frag.querySelectorAll('script').forEach(function(old) {{
      var s = document.createElement('script');
      s.textContent = old.textContent;
      old.replaceWith(s);
    }});
  }}
  function retry(section, attempt) {{
    var delay = 2000 * Math.pow(1.6, attempt);
    if (delay > 15000) delay = 15000;
    setTimeout(function() {{ fill(section, attempt + 1); }}, delay);
  }}
  function fill(section, attempt) {{
    var mount = document.querySelector(
      '[data-dash-section="' + section + '"]');
    if (!mount) {{ pending[section] = false; notifyFillWaiters(); return; }}
    if (flying[section]) return;
    flying[section] = true;
    if (!startedAt[section]) startedAt[section] = Date.now();
    fetch('/api/dashboard-section?section=' + section + '&' + qs)
      .then(function(r) {{ return r.json(); }})
      .then(function(d) {{
        flying[section] = false;
        if (d && d.ready) {{
          if (section === 'hero' && !(d.html || '') && viewerSignedIn()) {{
            // Same rule as the in-season fill: a per-request viewer
            // miss must not make the generic hero terminal for a
            // signed-in viewer. Keep it pending; past the attempt
            // cap the chain stops and a rearm restarts it.
            if (attempt < 6) retry(section, attempt);
            return;
          }}
          // Same rule as the in-season fill: a swap during the
          // fetch can have replaced the mount node, so swap into
          // the mount the document holds NOW, never the captured
          // (detached) one -- that strands the live mount generic
          // with the section marked done.
          var liveMount = document.querySelector(
            '[data-dash-section="' + section + '"]');
          if (liveMount) mount = liveMount;
          pending[section] = false;
          swapIn(section, mount, d.html || '');
          notifyFillWaiters();
          return;
        }}
        retry(section, attempt);
      }})
      .catch(function() {{
        flying[section] = false;
        retry(section, attempt);
      }});
  }}
  // Mount-driven rearm, mirroring the in-season fill: scan the
  // document for mounts actually present and restart any of them,
  // including ones this loop believes are done.
  function rearm() {{
    SECTIONS.forEach(function(section) {{
      var mount = document.querySelector(
        '[data-dash-section="' + section + '"]');
      if (mount && !pending[section]) {{
        pending[section] = true;
        startedAt[section] = 0;
      }}
      if (pending[section]) fill(section, 0);
    }});
  }}
  document.addEventListener('visibilitychange', function() {{
    if (!document.hidden) rearm();
  }});
  window.addEventListener('focus', rearm);
  window.addEventListener('pageshow', rearm);
  // Re-arm + in-place refresh surface for the refresh machinery
  // (app.js), mirroring the in-season fill script's contract.
  window.brRunDashboardFills = function() {{
    rearm();
    if (!anyPending()) return Promise.resolve();
    return new Promise(function(resolve) {{ fillWaiters.push(resolve); }});
  }};
  window.brRefreshDashboardSections = function(sections) {{
    var list = (sections && sections.length ? sections : SECTIONS)
      .filter(function(s) {{ return s === 'hero'; }});
    return Promise.all(list.map(function(section) {{
      var strip = document.querySelector('.os-hero-strip');
      if (!strip || (strip.closest
          && strip.closest('[data-dash-section]'))) {{
        return Promise.resolve();
      }}
      return fetch('/api/dashboard-section?section=' + section + '&' + qs)
        .then(function(r) {{ return r.json(); }})
        .then(function(d) {{
          if (!d || !d.ready || !d.html) return;
          var el = document.querySelector('.os-hero-strip');
          if (el && !(el.closest
              && el.closest('[data-dash-section]'))) {{
            swapIn(section, el, d.html);
          }}
        }})
        .catch(function() {{}});
    }}));
  }};
  SECTIONS.forEach(function(section) {{
    pending[section] = true;
    fill(section, 0);
  }});
}})();
</script>"""



# ── Shared offseason data pass ──────────────────────────────────────
# One value computation feeds every offseason surface (snapshot,
# hero tiles, Roster Shape, Draft Capital, Value Trend, Trade
# Matches) so they can never disagree: player values come from the
# live model table through _waiver_value_keys with TE-premium scaling,
# pick values from _team_pick_value over the WLS pick table -- the
# exact primitives the Team Snapshot has always used. The body builder
# and the /api/dashboard-section renderers both read this pass.

def _offseason_prep(ctx: dict, model_value_table=None) -> dict:
    from app import (  # noqa: E402  (lazy: avoids a circular import)
        _league_is_redraft,
        _safe_int,
        _team_pick_value,
        _waiver_value_keys,
        apply_te_premium,
        get_model_value_table_cached,
        load_pick_value_table,
        logger,
        te_premium_from_settings,
    )

    if model_value_table is None:
        model_value_table = list(get_model_value_table_cached() or []) or (
            ctx.get("model_value_table") or [])
    platform = ctx.get("platform")
    season = ctx.get("season")
    rosters = ctx.get("rosters") or []
    roster_map = ctx.get("roster_map") or {}
    players_index = ctx.get("players_index") or {}

    picks_by_roster = ctx.get("picks_by_roster", {})
    if _league_is_redraft(ctx) or not ctx.get("draft_capital_available", True):
        picks_by_roster = {}
    if not isinstance(picks_by_roster, dict):
        picks_by_roster = {}

    _vk_primary, _vk_fallback = _waiver_value_keys(ctx)
    values_by_id = {}
    for row in model_value_table:
        if isinstance(row, dict) and row.get("id") is not None:
            try:
                values_by_id[str(row["id"])] = float(
                    row.get(_vk_primary) or row.get(_vk_fallback) or 0.0
                )
            except Exception:
                values_by_id[str(row["id"])] = 0.0

    # Pick-value lookup from the WLS-derived table (overlays
    # FantasyCalc/DynastyProcess).
    pick_by_key: Dict[str, float] = load_pick_value_table() or {}

    # TE-premium scaling so the totals match the team modal (and the
    # trade calculator / activity feed), which scale TE values up for
    # leagues that award bonus points per TE reception.
    tep = te_premium_from_settings(ctx.get("scoring_settings"))

    roster_cards = []
    pos_values: Dict[str, Dict[str, float]] = {}
    pos_top: Dict[str, Dict[str, tuple]] = {}
    total_draft_capital = 0.0
    league_id_str = str(ctx.get("league_id") or "")

    for r in rosters:
        rid = str(r.get("roster_id"))
        team_name = roster_map.get(rid, f"Roster {rid}")
        player_ids = [str(pid) for pid in (r.get("players") or [])]
        roster_value = 0.0
        raw_value = 0.0
        pv: Dict[str, float] = {}
        pt: Dict[str, tuple] = {}
        for pid in player_ids:
            meta = players_index.get(pid) or {}
            pos = str(meta.get("pos") or "").upper()
            base = values_by_id.get(pid, 0.0)
            raw_value += base
            v = apply_te_premium(base, meta.get("pos"), tep)
            roster_value += v
            if pos in ("QB", "RB", "WR", "TE"):
                pv[pos] = pv.get(pos, 0.0) + v
                name = (
                    meta.get("name") or meta.get("full_name")
                    or " ".join(
                        x for x in (meta.get("first_name"),
                                    meta.get("last_name")) if x)
                )
                if pos not in pt or v > pt[pos][1]:
                    pt[pos] = (str(name or ""), v)
        pos_values[rid] = pv
        pos_top[rid] = pt

        team_picks = picks_by_roster.get(rid, [])
        pick_count = len(team_picks)
        pick_value = _team_pick_value(
            team_picks, pick_by_key,
            platform=platform, league_id=league_id_str,
            season=_safe_int(season, 0),
        )
        roster_value += pick_value
        # The league Draft Capital Index tile keeps its historical
        # basis (raw player values, no TE premium, unresolved slots).
        total_draft_capital += raw_value + _team_pick_value(
            team_picks, pick_by_key)

        first_round_count = 0
        for pk in team_picks:
            try:
                if int(pk.get("round") or 0) == 1:
                    first_round_count += 1
            except Exception:
                logger.debug("suppressed exception", exc_info=True)

        roster_cards.append({
            "team_name": team_name,
            "roster_value": roster_value,
            "pick_count": pick_count,
            "first_round_count": first_round_count,
            "roster_id": rid,
            "pick_value": pick_value,
        })

    roster_cards.sort(key=lambda x: x["roster_value"], reverse=True)

    return {
        "model_value_table": model_value_table,
        "values_by_id": values_by_id,
        "pick_by_key": pick_by_key,
        "tep": tep,
        "picks_by_roster": picks_by_roster,
        "roster_cards": roster_cards,
        "pos_values": pos_values,
        "pos_top": pos_top,
        "total_draft_capital": total_draft_capital,
    }


def _offseason_countdown(ctx: dict) -> dict:
    """Draft / Week 1 countdown state for the hero tile, plus the raw
    dates the calendar timeline positions its nodes from. The tile
    counts down to the league draft while it is upcoming, then to NFL
    Week 1 kickoff once the draft is done (JS mirrors this live)."""
    from app import (  # noqa: E402  (lazy: avoids a circular import)
        EASTERN,
        _nfl_regular_season_kickoff_ms,
        _safe_int,
        datetime,
        logger,
    )

    league = ctx.get("league") or {}
    season = ctx.get("season")
    latest_draft = ctx.get("latest_draft")
    countdown_label = "Draft countdown"
    draft_text = "Draft date not set"
    countdown_text = "TBD"
    draft_subtext = "Set once your league schedules the draft."

    # First NFL regular-season game kickoff (from the app's schedule),
    # not the preseason. See _nfl_regular_season_kickoff_ms.
    _week1_delta = None
    _week1_date_txt = ""
    _week1_date = None
    _week1_ts_ms = _nfl_regular_season_kickoff_ms(int(season))
    if _week1_ts_ms:
        try:
            _week1_dt = datetime.fromtimestamp(_week1_ts_ms / 1000, tz=EASTERN)
            _week1_date = _week1_dt.date()
            _week1_delta = (_week1_date - datetime.now(EASTERN).date()).days
            _week1_date_txt = _week1_dt.strftime("%b %d, %Y")
        except Exception as e:
            logger.info(f"[offseason] kickoff parse failed: {e}")

    draft_ts_ms = None
    if isinstance(latest_draft, dict):
        draft_ts_ms = _safe_int(latest_draft.get("start_time"))
    if draft_ts_ms is None:
        draft_ts_ms = _safe_int(league.get("draft_day"))

    # The timestamp the card counts down to: the draft while it's
    # upcoming, then NFL Week 1 kickoff once the draft is done.
    _target_ts_ms = draft_ts_ms or 0
    _draft_status = (
        str((latest_draft or {}).get("status") or "").lower()
        if isinstance(latest_draft, dict) else ""
    )
    draft_date = None
    draft_done = False

    if draft_ts_ms:
        try:
            draft_dt = datetime.fromtimestamp(draft_ts_ms / 1000, tz=EASTERN)
            draft_date = draft_dt.date()
            now_dt = datetime.now(EASTERN)
            delta_days = (draft_dt.date() - now_dt.date()).days
            # "Done" = the draft is complete. A past scheduled time
            # with an official pre-draft status is a stale date, not a
            # finished draft (Fleaflicker keepers often keep last
            # year's timestamp).
            draft_done = _draft_status == "complete" or (
                delta_days < 0 and _draft_status not in ("pre_draft", "drafting")
            )

            if not draft_done:
                countdown_label = "Draft countdown"
                countdown_text = "Today!" if delta_days == 0 else f"{delta_days} days"
                draft_text = draft_dt.strftime("%b %d, %Y at %I:%M %p %Z")
                draft_subtext = "Countdown to your next league draft."
                _target_ts_ms = draft_ts_ms
            else:
                countdown_label = "Season kickoff"
                _target_ts_ms = _week1_ts_ms or 0
                if _week1_delta is not None:
                    if _week1_delta > 0:
                        countdown_text = f"{_week1_delta} days"
                        draft_text = f"Week 1 kicks off {_week1_date_txt}"
                        draft_subtext = "Countdown to Week 1 kickoff."
                    elif _week1_delta == 0:
                        countdown_text = "Today!"
                        draft_text = "Week 1 starts today"
                        draft_subtext = "Week 1 starts today!"
                    else:
                        countdown_text = "Season started"
                        draft_text = f"Week 1 kicked off {_week1_date_txt}"
                        draft_subtext = "Week 1 is underway!"
                else:
                    countdown_text = "Draft complete"
                    draft_text = "Draft has finished"
                    draft_subtext = "Awaiting season start date."
        except Exception:
            logger.debug("suppressed exception", exc_info=True)
    elif _week1_delta is not None and _week1_delta >= 0:
        # No draft on the calendar: count down to the season itself
        # instead of sitting on a dead "TBD" tile all summer.
        countdown_label = "Season kickoff"
        _target_ts_ms = _week1_ts_ms or 0
        if _week1_delta == 0:
            countdown_text = "Today!"
            draft_text = "Week 1 starts today"
        else:
            countdown_text = f"{_week1_delta} days"
            draft_text = f"Week 1 kicks off {_week1_date_txt}"
        draft_subtext = "Draft date not set - schedule it before kickoff."

    return {
        "countdown_label": countdown_label,
        "countdown_text": countdown_text,
        "draft_text": draft_text,
        "draft_subtext": draft_subtext,
        "draft_ts_ms": draft_ts_ms,
        "week1_ts_ms": _week1_ts_ms,
        "target_ts_ms": _target_ts_ms,
        "draft_date": draft_date,
        "draft_done": draft_done,
        "week1_date": _week1_date,
    }


# The hero countdown's live tick / draft-detect script. It rides
# inside the hero fragment (not the body) so the generic body's hero
# fill re-activates it after the swap, exactly like the odds tile's
# fill script.
_OS_COUNTDOWN_SCRIPT = """
<script>
(function(){
  var card = document.getElementById('osDraftCdCard');
  if (!card) return;
  var week1Ts  = parseInt(card.getAttribute('data-week1-ts')  || '0', 10);
  var targetTs = parseInt(card.getAttribute('data-target-ts') || card.getAttribute('data-draft-ts') || '0', 10);
  var detectUrl = card.getAttribute('data-detect-url');
  var labelEl = document.getElementById('osDraftCdLabel');
  var valEl = document.getElementById('osDraftCdVal');
  var subEl = document.getElementById('osDraftCdSub');
  var subtextEl = document.getElementById('osDraftSubtext');
  function fmtCountdown(ms){
    if (ms <= 0) return 'Kickoff!';
    var t = Math.floor(ms / 1000);
    var d = Math.floor(t / 86400);
    var h = Math.floor((t % 86400) / 3600);
    var m = Math.floor((t % 3600) / 60);
    var s = t % 60;
    var pad = function(n){ return (n < 10 ? '0' : '') + n; };
    var clock = pad(h) + ':' + pad(m) + ':' + pad(s);
    return d > 0 ? (d + 'd ' + clock) : clock;
  }
  function tick(){
    if (!targetTs) return;
    var remaining = targetTs - Date.now();
    if (remaining > 0 && valEl) valEl.textContent = fmtCountdown(remaining);
  }
  function showDraft(ts){
    targetTs = ts;
    if (labelEl) labelEl.textContent = 'Draft countdown';
    if (subEl) subEl.textContent = new Date(ts).toLocaleString('en-US', { month:'short', day:'numeric', year:'numeric', hour:'numeric', minute:'2-digit', timeZoneName:'short' });
    if (subtextEl) subtextEl.textContent = 'Countdown to your next league draft.';
    tick();
  }
  function showWeek1(){
    targetTs = week1Ts;
    if (labelEl) labelEl.textContent = 'Season kickoff';
    if (week1Ts && subEl) subEl.textContent = 'Week 1 kicks off ' + new Date(week1Ts).toLocaleDateString('en-US', { month:'short', day:'numeric', year:'numeric' });
    if (subtextEl) subtextEl.textContent = 'Countdown to Week 1 kickoff.';
    tick();
  }
  // Only an UPCOMING, not-yet-complete draft resets the target to the
  // draft. Once every detected draft is complete/past, count to Week 1.
  function applyDrafts(drafts){
    if (!Array.isArray(drafts)) return;
    var now = Date.now();
    var best = null;
    drafts.forEach(function(d){
      var st = parseInt(d.start_time || 0, 10);
      var done = String(d.status || '').toLowerCase() === 'complete';
      if (st > now && !done && (best === null || st < best)) best = st;
    });
    if (best !== null){
      if (best !== targetTs) showDraft(best);
    } else if (week1Ts && targetTs !== week1Ts){
      showWeek1();
    }
  }
  function refresh(){
    if (!detectUrl) return;
    fetch(detectUrl, { cache: 'no-store' }).then(function(r){ return r.json(); }).then(function(resp){
      applyDrafts((resp && resp.drafts) || []);
    }).catch(function(){});
  }
  tick();
  setInterval(tick, 1000);
  setInterval(refresh, 30000);
  refresh();
})();
</script>"""


def _offseason_parity_tile(roster_cards) -> str:
    """League Parity tile: how lopsided roster strength is (leader vs
    cellar). The hero's third slot for redraft leagues, whose managers
    hold no tradeable draft capital to summarize."""
    _rvs = [c["roster_value"] for c in roster_cards if c["roster_value"] > 0]
    _ratio = (_rvs[0] / _rvs[-1]) if len(_rvs) >= 2 and _rvs[-1] > 0 else None
    if _ratio is None:
        _parity_word, _parity_sub = "&mdash;", "Not enough roster data yet"
    else:
        if _ratio > 1.6:
            _parity_word = "Top-heavy"
        elif _ratio > 1.25:
            _parity_word = "Balanced"
        else:
            _parity_word = "Wide open"
        _parity_sub = f"Leader worth {_ratio:.1f}&times; the last-place roster"
    return f"""
            <div class="os-stat-card">
              <div class="os-stat-label">League Parity</div>
              <div class="os-stat-value">{_parity_word}</div>
              <div class="os-stat-sub">{_parity_sub}</div>
            </div>"""


def _offseason_capital_unavailable_tile(platform) -> str:
    from app import html  # noqa: E402  (lazy: avoids a circular import)
    from utils.draft_capital import draft_capital_unavailable_copy
    _cap_note = html.escape(draft_capital_unavailable_copy(platform))
    return f"""
            <div class="os-stat-card">
              <div class="os-stat-label">Draft Capital</div>
              <div class="os-stat-value">n/a</div>
              <div class="os-stat-sub">{_cap_note}</div>
            </div>"""


def _offseason_league_capital_tile(ctx: dict, prep: dict) -> str:
    """The league-level third hero tile (guest / generic hero):
    Draft Capital Index, or Parity / n/a where capital doesn't apply."""
    from app import _league_is_redraft, url_for  # noqa: E402
    if _league_is_redraft(ctx):
        return _offseason_parity_tile(prep["roster_cards"])
    if not ctx.get("draft_capital_available", True):
        return _offseason_capital_unavailable_tile(ctx.get("platform"))
    _breakdown_href = url_for(
        "page_teams", platform=ctx.get("platform"), season=ctx.get("season"),
        league_id=ctx.get("league_id", ""))
    return f"""
            <div class="os-stat-card">
              <div class="os-stat-label">Draft Capital Index</div>
              <div class="os-stat-value">{prep['total_draft_capital']:,.0f}</div>
              <div class="os-stat-sub"><a class="os-stat-sub-link" href="{_breakdown_href}">View team breakdown &rarr;</a></div>
            </div>"""


def _offseason_viewer_capital_tile(ctx: dict, prep: dict, viewer_rid) -> str:
    """The viewer's own draft capital tile: pick count with his top
    pick as the sub-line. Redraft leagues hold no picks, so they keep
    the League Parity read in this slot."""
    from app import _league_is_redraft, html  # noqa: E402
    if _league_is_redraft(ctx):
        return _offseason_parity_tile(prep["roster_cards"])
    if not ctx.get("draft_capital_available", True):
        return _offseason_capital_unavailable_tile(ctx.get("platform"))
    rows = _offseason_viewer_pick_rows(ctx, prep, viewer_rid)
    if not rows:
        return """
            <div class="os-stat-card">
              <div class="os-stat-label">Your draft capital</div>
              <div class="os-stat-value">0 picks</div>
              <div class="os-stat-sub">No future picks</div>
            </div>"""
    _count = len(rows)
    _top = html.escape(rows[0]["label"])
    return f"""
            <div class="os-stat-card">
              <div class="os-stat-label">Your draft capital</div>
              <div class="os-stat-value">{_count} pick{'s' if _count != 1 else ''}</div>
              <div class="os-stat-sub">Top pick {_top}</div>
            </div>"""


def _offseason_hero_html(ctx: dict, prep: dict, cd: dict,
                         playoff_tile_html: str) -> str:
    """The offseason hero card. With a resolved viewer it is
    viewer-first: his team identity (name, league-context grade,
    win-window tag -- the Teams page's own grade source) on top, then
    four stat columns (draft countdown, his roster value, his draft
    capital, projected playoff odds). Without a viewer it renders the
    league version (the generic body's guest hero)."""
    from app import html, logger  # noqa: E402
    from utils.format import ordinal as _ordinal

    platform = ctx.get("platform")
    season = ctx.get("season")
    viewer = ctx.get("viewer") or {}
    viewer_rid = viewer.get("viewer_roster_id")
    roster_cards = prep["roster_cards"]

    countdown_tile = f"""
            <div class="os-stat-card" id="osDraftCdCard" data-draft-ts="{cd['draft_ts_ms'] or 0}" data-week1-ts="{cd['week1_ts_ms'] or 0}" data-target-ts="{cd['target_ts_ms'] or 0}" data-detect-url="/api/draft/detect?platform={platform}&league_id={ctx.get('league_id', '')}&season={season}">
              <div class="os-stat-label" id="osDraftCdLabel">{cd['countdown_label']}</div>
              <div class="os-stat-value" id="osDraftCdVal">{cd['countdown_text']}</div>
              <div class="os-stat-sub" id="osDraftCdSub">{cd['draft_text']}</div>
            </div>"""

    viewer_card = None
    if viewer_rid:
        for _idx, _c in enumerate(roster_cards):
            if str(_c["roster_id"]) == str(viewer_rid):
                viewer_card = (_idx, _c)
                break

    if viewer_card is not None:
        _idx, _vc = viewer_card
        _rank = _idx + 1
        _team_name = str(
            _vc.get("team_name") or viewer.get("viewer_team_name")
            or "Your Team")
        _grade_badge = ""
        _window_tag = ""
        try:
            # League-context grade (same source as the Teams page and
            # the in-season hero strip) so the hero never disagrees
            # with Teams on grade/window.
            from dashboard_services.ai.league_grades import (
                viewer_league_context_grade,
            )
            _gctx = dict(ctx)
            _gctx["model_value_table"] = prep["model_value_table"]
            _gd = viewer_league_context_grade(_gctx, viewer_rid) or {}
            _g = str(_gd.get("grade") or "").strip()
            _w = str(_gd.get("win_window") or "").strip()
            if _g and _g.upper() != "N/A":
                _grade_badge = (
                    f'<span class="os-grade-badge">{html.escape(_g)}</span>')
            if _w and _w.lower() not in ("", "unknown"):
                _window_tag = (
                    f'<span class="os-archetype-tag">{html.escape(_w)}</span>')
        except Exception:
            logger.debug("offseason hero grade failed", exc_info=True)
        _badges = (
            f'<div class="os-hero-id-badges">{_grade_badge}{_window_tag}</div>'
            if (_grade_badge or _window_tag) else "")
        _value_tile = f"""
            <div class="os-stat-card">
              <div class="os-stat-label">Your roster value</div>
              <div class="os-stat-value">{_vc['roster_value']:,.0f}</div>
              <div class="os-stat-sub">{_ordinal(_rank)} of {len(roster_cards)} in the league</div>
            </div>"""
        _capital_tile = _offseason_viewer_capital_tile(ctx, prep, viewer_rid)
        return f"""
        <section class="os-hero-card">
          <div class="os-hero-top os-hero-id">
            <div class="os-hero-id-main">
              <h1 class="os-hero-title">{html.escape(_team_name)}</h1>
              {_badges}
            </div>
          </div>

          <div class="os-hero-stats">
            {countdown_tile}
            {_value_tile}
            {_capital_tile}
            {playoff_tile_html}
          </div>

          <div class="os-hero-footer" id="osDraftSubtext">
            {cd['draft_subtext']}
          </div>
          {_OS_COUNTDOWN_SCRIPT}
        </section>"""

    roster_leader = roster_cards[0]["team_name"] if roster_cards else "N/A"
    highest_roster_value = (
        f"{roster_cards[0]['roster_value']:,.0f}" if roster_cards else "0")
    _capital_tile = _offseason_league_capital_tile(ctx, prep)
    return f"""
        <section class="os-hero-card">
          <div class="os-hero-top">
            <div>
              <h1 class="os-hero-title">Offseason Hub</h1>
              <p class="os-hero-copy">
                What changed, what needs attention, and your next offseason moves.
              </p>
            </div>
          </div>

          <div class="os-hero-stats">
            {countdown_tile}
            <div class="os-stat-card">
              <div class="os-stat-label">Value leader</div>
              <div class="os-stat-value os-stat-value-name">{html.escape(str(roster_leader))}</div>
              <div class="os-stat-sub">{highest_roster_value} roster value</div>
            </div>
            {_capital_tile}
            {playoff_tile_html}
          </div>

          <div class="os-hero-footer" id="osDraftSubtext">
            {cd['draft_subtext']}
          </div>
          {_OS_COUNTDOWN_SCRIPT}
        </section>"""


def dashboard_offseason_hero_section_html(ctx: dict) -> str:
    """The viewer's offseason hero for /api/dashboard-section (the
    generic body's hero mount). "" when no viewer is resolved: the
    client then unwraps the mount and keeps the generic league hero."""
    if not ctx.get("offseason_mode"):
        return ""
    viewer = ctx.get("viewer") or {}
    viewer_rid = viewer.get("viewer_roster_id")
    if not viewer_rid:
        return ""
    prep = _offseason_prep(ctx)
    cd = _offseason_countdown(ctx)
    tile = _offseason_playoff_tile_html(ctx, viewer_rid)
    return _offseason_hero_html(ctx, prep, cd, tile)


# ── Offseason calendar timeline ─────────────────────────────────────
# A proportional timeline from the start of the offseason calendar
# year to Week 1 kickoff. Every dated node comes from a real source:
# the NFL Draft from the rookie pipeline's maintained
# rookie_active_class.draft_date record, the league draft from the
# same draft state the hero countdown reads, kickoff from the app's
# schedule helper. A league draft with no known date renders as a
# dashed node labeled "date not set" at a symbolic position -- never
# an invented date. (NFL free agency has no date source anywhere in
# the codebase, so it is not a node.)

def _offseason_nfl_draft_date(class_year):
    """The NFL Draft date recorded for a draft class year, or None
    when the rookie pipeline has no record (the node is then omitted
    rather than dated by guesswork)."""
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            row = conn.execute(
                "SELECT draft_date FROM rookie_active_class "
                "WHERE draft_class_year = %s",
                (int(class_year),),
            ).fetchone()
        if not row or not row["draft_date"]:
            return None
        d = row["draft_date"]
        if isinstance(d, str):
            from datetime import datetime as _dt
            d = _dt.strptime(d[:10], "%Y-%m-%d").date()
        return d
    except Exception:
        return None


def _offseason_timeline_events(*, today, kickoff_date, nfl_draft_date,
                               league_draft_date, league_draft_label):
    """Pure timeline math: node positions as percentages of the track
    (Jan 1 of the kickoff year to kickoff), so the distances between
    nodes are the true distances between the dates. Returns None when
    there is no kickoff to anchor the track."""
    from datetime import date as _date
    if not kickoff_date:
        return None
    start = _date(kickoff_date.year, 1, 1)
    span = (kickoff_date - start).days
    if span <= 0:
        return None

    def _pct(d):
        return max(0.0, min(100.0, (d - start).days / span * 100.0))

    nodes = []
    _nfl_pct = None
    if nfl_draft_date and nfl_draft_date > start:
        _nfl_pct = _pct(nfl_draft_date)
        nodes.append({
            "key": "nfl_draft", "name": "NFL Draft",
            "date": nfl_draft_date, "pct": _nfl_pct, "kind": "ring",
        })
    if league_draft_date:
        nodes.append({
            "key": "league_draft", "name": league_draft_label,
            "date": league_draft_date, "pct": _pct(league_draft_date),
            "kind": "ring",
        })
    else:
        # No known date: a symbolic dashed node between the NFL Draft
        # and kickoff. Its position claims nothing; the label says so.
        _sym = ((_nfl_pct + 100.0) / 2.0) if _nfl_pct is not None else 62.0
        nodes.append({
            "key": "league_draft", "name": league_draft_label,
            "date": None, "pct": _sym, "kind": "unset",
        })
    nodes.append({
        "key": "kickoff", "name": "Week 1 kickoff",
        "date": kickoff_date, "pct": 100.0, "kind": "final",
    })
    nodes.sort(key=lambda n: n["pct"])
    return {"nodes": nodes, "today_pct": _pct(today), "start": start}


def _offseason_timeline_html(ctx: dict, cd: dict) -> str:
    """The Offseason Calendar card: a horizontal timeline under the
    hero, capped at 680px. League-level dates only, so it renders
    identically in the viewer and generic bodies. "" when no Week 1
    kickoff is known to anchor the track."""
    from app import EASTERN, _league_is_redraft, datetime, html  # noqa: E402

    kickoff_date = cd.get("week1_date")
    today = datetime.now(EASTERN).date()
    if kickoff_date and (today - kickoff_date).days > 14:
        # The ctx season's kickoff is well past (a completed-season
        # league viewed late): anchor on next season's Week 1 instead.
        try:
            from app import _nfl_regular_season_kickoff_ms
            _ts = _nfl_regular_season_kickoff_ms(int(ctx.get("season") or 0) + 1)
            if _ts:
                kickoff_date = datetime.fromtimestamp(
                    _ts / 1000, tz=EASTERN).date()
        except Exception:
            pass
    if not kickoff_date:
        return ""

    nfl_draft_date = _offseason_nfl_draft_date(kickoff_date.year)
    league_label = (
        "League draft" if _league_is_redraft(ctx) else "Rookie draft")
    events = _offseason_timeline_events(
        today=today,
        kickoff_date=kickoff_date,
        nfl_draft_date=nfl_draft_date,
        league_draft_date=cd.get("draft_date"),
        league_draft_label=league_label,
    )
    if not events:
        return ""

    node_html = []
    _last = len(events["nodes"]) - 1
    _row_last = [None, None]  # last label pct on the upper / low row
    _has_low = False
    for _i, node in enumerate(events["nodes"]):
        _pct = node["pct"]
        _label_cls = ""
        if _i == 0 and _pct < 10:
            _label_cls = " is-first"
        elif _i == _last:
            _label_cls = " is-last"
        # Labels are ~118px wide on a ~640px track: a node within
        # ~17% of the previous label on its row would collide with
        # it (a rookie draft days after the NFL Draft), so its label
        # drops to the second row when that row is free.
        if _row_last[0] is not None and _pct - _row_last[0] < 17:
            if _row_last[1] is None or _pct - _row_last[1] >= 17:
                _label_cls += " is-low"
                _has_low = True
                _row_last[1] = _pct
            else:
                _row_last[0] = _pct
        else:
            _row_last[0] = _pct
        if node["kind"] == "unset":
            _sub = "date not set"
            _cls = "os-tl-node is-unset"
        else:
            _d = node["date"]
            _days = (_d - today).days
            _sub = _d.strftime("%b %d")
            if _days > 0:
                _sub += f" &middot; in {_days} days"
            elif _days == 0:
                _sub += " &middot; today"
            _cls = "os-tl-node" + (
                " is-final" if node["kind"] == "final" else "")
            if _days < 0:
                _cls += " is-past"
        node_html.append(
            f'<div class="{_cls}" style="left:{_pct:.1f}%">'
            f'<span class="os-tl-dot"></span>'
            f'<div class="os-tl-label{_label_cls}">'
            f'<div class="os-tl-name">{html.escape(node["name"])}</div>'
            f'<div class="os-tl-sub">{_sub}</div>'
            f"</div></div>"
        )

    _today_pct = events["today_pct"]
    _today_label_cls = " is-first" if _today_pct < 10 else ""
    _card_cls = "os-card os-tl-card has-low" if _has_low else "os-card os-tl-card"
    return f"""
        <section class="{_card_cls}">
          <div class="os-section-head">
            <div class="os-section-head-content">
              <h2 class="os-section-title">Offseason Calendar</h2>
              <div class="os-section-subtitle">Key dates on the road to Week 1</div>
            </div>
          </div>
          <div class="os-tl">
            <div class="os-tl-track">
              <div class="os-tl-fill" style="width:{_today_pct:.1f}%"></div>
              <div class="os-tl-today" style="left:{_today_pct:.1f}%">
                <span class="os-tl-today-dot"></span>
                <span class="os-tl-today-label{_today_label_cls}">Today</span>
              </div>
              {''.join(node_html)}
            </div>
          </div>
        </section>"""


# ── Viewer pick rows (hero tile + Draft Capital card) ───────────────

def _offseason_viewer_pick_rows(ctx: dict, prep: dict, viewer_rid) -> list:
    """The viewer's picks with per-pick values, highest value first.
    Per-pick resolution mirrors _team_pick_value exactly (exact slot
    key when the slot resolves, else the round average), so the rows
    sum to the pick component of the snapshot total."""
    from app import (  # noqa: E402  (lazy: avoids a circular import)
        _avg_pick_value_for_round,
        _safe_int,
        resolve_exact_pick_slot,
    )
    from utils.draft import pick_label

    if not viewer_rid:
        return []
    picks = prep["picks_by_roster"].get(str(viewer_rid), [])
    pick_by_key = prep["pick_by_key"]
    platform = ctx.get("platform")
    league_id = str(ctx.get("league_id") or "")
    season = _safe_int(ctx.get("season"), 0)
    rows = []
    for pk in picks:
        try:
            pk_season = int(pk.get("season") or 0)
            rnd = int(pk.get("round") or 0)
        except (TypeError, ValueError):
            continue
        if not pk_season or not rnd:
            continue
        exact_slot = None
        if pk.get("original_owner"):
            try:
                exact_slot = resolve_exact_pick_slot(
                    platform, league_id, season,
                    {"season": pk_season, "round": rnd,
                     "previous_owner_id": pk.get("original_owner")})
            except Exception:
                exact_slot = None
        value = None
        if exact_slot:
            value = pick_by_key.get(f"{pk_season}_{rnd}_{exact_slot:02d}")
        if value is None:
            value = _avg_pick_value_for_round(pick_by_key, pk_season, rnd)
        rows.append({
            "label": pick_label(pk_season, rnd, exact_slot),
            "value": float(value or 0.0),
            "season": pk_season,
            "round": rnd,
        })
    rows.sort(key=lambda r: (-r["value"], r["season"], r["round"]))
    return rows


# ── Roster Shape (right rail) ───────────────────────────────────────

def _offseason_roster_shape_rows(pos_values: dict, viewer_rid):
    """Pure Roster Shape math: per position, the viewer's value,
    league rank, median, and bar scale (league max), plus which
    position is his weakest (worst rank, then worst value-vs-median).
    None when there is no viewer roster or no league to compare."""
    import statistics

    viewer_rid = str(viewer_rid or "")
    if viewer_rid not in pos_values or len(pos_values) < 2:
        return None
    rows = []
    for pos in ("QB", "RB", "WR", "TE"):
        vals = [pv.get(pos, 0.0) for pv in pos_values.values()]
        v = pos_values[viewer_rid].get(pos, 0.0)
        rank = 1 + sum(1 for x in vals if x > v)
        med = statistics.median(vals) if vals else 0.0
        rows.append({
            "pos": pos,
            "value": v,
            "rank": rank,
            "of": len(vals),
            "median": med,
            "max": max(vals) if vals else 0.0,
            "ratio": (v / med) if med > 0 else (1.0 if v == 0 else 2.0),
        })
    weakest = max(rows, key=lambda r: (r["rank"], -r["ratio"]))
    for r in rows:
        r["weakest"] = r is weakest
    return rows


def _offseason_roster_shape_html(ctx: dict, prep: dict = None) -> str:
    """Roster Shape rail card: the viewer's roster value by position
    vs the league (bar to the league max, marker at the league
    median, his rank), with a one-line read on his weakest room.
    "" when the viewer has no roster or there is no league data."""
    from app import html  # noqa: E402  (lazy: avoids a circular import)
    from utils.format import ordinal as _ordinal

    viewer = ctx.get("viewer") or {}
    viewer_rid = viewer.get("viewer_roster_id")
    if not viewer_rid:
        return ""
    prep = prep if prep is not None else _offseason_prep(ctx)
    rows = _offseason_roster_shape_rows(prep["pos_values"], viewer_rid)
    if not rows:
        return ""

    row_html = []
    for r in rows:
        _max = r["max"] if r["max"] > 0 else 1.0
        _w = max(3.0, min(100.0, r["value"] / _max * 100.0))
        _med = max(0.0, min(100.0, r["median"] / _max * 100.0))
        _read = ""
        if r["weakest"] and r["rank"] * 2 > r["of"]:
            _top = prep["pos_top"].get(str(viewer_rid), {}).get(r["pos"])
            _top_name = _top[0] if _top else ""
            if _top_name:
                _read = (
                    f'<div class="osr-shape-read">Thin behind '
                    f'{html.escape(_top_name)}</div>')
            else:
                _read = (
                    f'<div class="osr-shape-read">Thin at {r["pos"]}</div>')
        row_html.append(f"""
          <div class="osr-shape-row">
            <div class="osr-shape-top">
              <span class="osr-pos">{r['pos']}</span>
              <span class="osr-shape-val">{r['value']:,.0f}</span>
              <span class="osr-shape-rank">{_ordinal(r['rank'])} of {r['of']}</span>
            </div>
            <div class="osr-bar">
              <span class="osr-bar-fill" style="width:{_w:.0f}%"></span>
              <span class="osr-bar-median" style="left:{_med:.0f}%" title="League median"></span>
            </div>
            {_read}
          </div>""")

    return f"""
        <section class="os-side-plain cc-st-card osr-card">
          <div class="cc-st-head">
            <div class="cc-st-head-icon"><i class="fa-solid fa-chart-column" aria-hidden="true"></i></div>
            <div class="cc-st-head-title"><h2 class="os-section-title">Roster Shape</h2></div>
            <div class="cc-st-sub">Your value by position</div>
            <button type="button" class="card-collapse-toggle cc-head-toggle" aria-label="Toggle section" aria-expanded="true" data-target="osr-shape-body">&#9660;</button>
          </div>
          <div class="card-collapsible-body osr-body" id="osr-shape-body">
            {''.join(row_html)}
            <div class="osr-legend">Bar: league best &middot; marker: league median</div>
          </div>
        </section>"""


def dashboard_offseason_shape_section_html(ctx: dict) -> str:
    """The viewer's Roster Shape card for /api/dashboard-section."""
    if not ctx.get("offseason_mode"):
        return ""
    return _offseason_roster_shape_html(ctx)


# ── Draft Capital (right rail) ──────────────────────────────────────

def _offseason_class_context_line() -> str:
    """One class-context line for the Draft Capital card, derived
    from the current prospect board: each position's top-12 mean
    prospect grade in the active class vs the same mean averaged
    over the prior three classes. "Strong RB class, thin at TE" only
    when a position clears the +/-2 grade-point band; "" when the
    board cannot support the read (never a guessed class take)."""
    try:
        from dashboard_services.db import get_conn
        from data_building.rookie_pipeline.pipeline import (
            get_active_rookie_class,
        )
        year = int(get_active_rookie_class())
        years = [year, year - 1, year - 2, year - 3]
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT r.draft_class_year AS yr, p.position AS pos, "
                "r.prospect_score AS grade "
                "FROM rookie_rankings r "
                "JOIN rookie_prospects p ON p.player_id = r.player_id "
                "WHERE r.draft_class_year = ANY(%s) "
                "AND r.prospect_score IS NOT NULL",
                (years,),
            ).fetchall() or []

        def _top12_mean(yr, pos):
            grades = sorted(
                (float(r["grade"]) for r in rows
                 if int(r["yr"]) == yr
                 and str(r["pos"] or "").upper() == pos),
                reverse=True,
            )[:12]
            if len(grades) < 6:
                return None
            return sum(grades) / len(grades)

        strong = None  # (pos, diff)
        thin = None
        for pos in ("QB", "RB", "WR", "TE"):
            cur = _top12_mean(year, pos)
            if cur is None:
                continue
            base = [m for m in (_top12_mean(y, pos) for y in years[1:])
                    if m is not None]
            if not base:
                continue
            diff = cur - (sum(base) / len(base))
            if diff >= 2.0 and (strong is None or diff > strong[1]):
                strong = (pos, diff)
            if diff <= -2.0 and (thin is None or diff < thin[1]):
                thin = (pos, diff)
        parts = []
        if strong:
            parts.append(f"Strong {strong[0]} class")
        if thin:
            parts.append(f"thin at {thin[0]}")
        if not parts:
            return ""
        line = ", ".join(parts)
        return line[0].upper() + line[1:]
    except Exception:
        return ""


def _offseason_draft_capital_html(ctx: dict, prep: dict = None) -> str:
    """Draft Capital rail card: the viewer's picks with their values
    (the snapshot's own pick math), top pick first, a class-context
    line under the top pick when the prospect board supports one,
    and the total. "" when the viewer holds no picks (always the
    case in redraft, where the prep pass clears them)."""
    from app import html  # noqa: E402  (lazy: avoids a circular import)

    viewer = ctx.get("viewer") or {}
    viewer_rid = viewer.get("viewer_roster_id")
    if not viewer_rid:
        return ""
    prep = prep if prep is not None else _offseason_prep(ctx)
    rows = _offseason_viewer_pick_rows(ctx, prep, viewer_rid)
    if not rows:
        return ""

    context_line = _offseason_class_context_line()
    row_html = []
    for _i, r in enumerate(rows):
        row_html.append(f"""
          <div class="osr-pick-row">
            <span class="osr-pick-label">{html.escape(r['label'])}</span>
            <span class="osr-pick-val">{r['value']:,.0f}</span>
          </div>""")
        if _i == 0 and context_line:
            row_html.append(
                f'<div class="osr-pick-note">{html.escape(context_line)}</div>')
    _total = sum(r["value"] for r in rows)

    return f"""
        <section class="os-side-plain cc-st-card osr-card">
          <div class="cc-st-head">
            <div class="cc-st-head-icon"><i class="fa-solid fa-ticket" aria-hidden="true"></i></div>
            <div class="cc-st-head-title"><h2 class="os-section-title">Draft Capital</h2></div>
            <div class="cc-st-sub">Your picks, valued</div>
            <button type="button" class="card-collapse-toggle cc-head-toggle" aria-label="Toggle section" aria-expanded="true" data-target="osr-capital-body">&#9660;</button>
          </div>
          <div class="card-collapsible-body osr-body" id="osr-capital-body">
            {''.join(row_html)}
            <div class="osr-pick-total">
              <span>Total pick value</span>
              <span>{_total:,.0f}</span>
            </div>
          </div>
        </section>"""


def dashboard_offseason_capital_section_html(ctx: dict) -> str:
    """The viewer's Draft Capital card for /api/dashboard-section."""
    if not ctx.get("offseason_mode"):
        return ""
    return _offseason_draft_capital_html(ctx)


# ── Value Trend (right rail) ────────────────────────────────────────
# The series is rebuilt from the daily player_value_history snapshots
# (the same store get_values_as_of reads): each team's CURRENT roster
# valued at each snapshot date's prices, TE premium applied, plus the
# team's current pick value held constant across the window (no
# pick-value history exists, so pick movement cannot be shown; the
# player-value movement is the real recorded series). The final point
# is pinned to the exact current snapshot total. When the history
# store has no usable window, the card does not render at all --
# never a fabricated series.

_TREND_COLUMNS = {
    (False, False): "value",
    (False, True): "value_sf",
    (True, False): "redraft_value",
    (True, True): "redraft_sf_value",
}


def _offseason_trend_column(ctx: dict) -> str:
    """The player_value_history column matching the dashboard's own
    value axis (the _waiver_value_keys axes: redraft vs dynasty,
    1QB vs superflex)."""
    from app import _league_is_redraft  # noqa: E402
    from utils.lineups import is_superflex_lineup
    is_sf = bool(is_superflex_lineup(ctx.get("roster_positions") or []))
    return _TREND_COLUMNS[(_league_is_redraft(ctx), is_sf)]


def _offseason_value_history_rows(player_ids, column: str, days: int = 95):
    """(date, player_id, value) rows from the daily value snapshots
    for the given players over the last `days`. Fail-soft: any DB
    problem returns [] and the card simply does not render."""
    ids = sorted({str(i) for i in (player_ids or [])})
    if not ids or column not in _TREND_COLUMNS.values():
        return []
    try:
        from dashboard_services.db import get_conn
        with get_conn() as conn:
            rows = conn.execute(
                f"SELECT as_of_date, player_id, "
                f"COALESCE({column}, value) AS v "
                f"FROM player_value_history "
                f"WHERE source = 'model' "
                f"AND as_of_date >= CURRENT_DATE - %s "
                f"AND player_id = ANY(%s)",
                (int(days), ids),
            ).fetchall() or []
        out = []
        for r in rows:
            try:
                out.append((r["as_of_date"], str(r["player_id"]),
                            float(r["v"] or 0.0)))
            except (TypeError, ValueError):
                continue
        return out
    except Exception:
        return []


def _offseason_trend_series(rows, players_by_roster, pos_by_id, value_fn,
                            pick_totals, current_totals, today):
    """Pure series builder: {roster_id: [(date, total), ...]} with
    each date's total = the team's current players at that date's
    snapshot prices (value_fn applies the TE premium) + the team's
    current pick value, and the final point pinned to the exact
    current snapshot total."""
    by_date: Dict[object, Dict[str, float]] = {}
    for d, pid, v in rows or []:
        by_date.setdefault(d, {})[str(pid)] = v
    series: Dict[str, list] = {}
    for rid, pids in (players_by_roster or {}).items():
        pts = []
        for d in sorted(by_date):
            snap = by_date[d]
            total = float(pick_totals.get(rid, 0.0))
            for pid in pids:
                if pid in snap:
                    total += value_fn(snap[pid], pos_by_id.get(pid))
            pts.append((d, total))
        cur = current_totals.get(rid)
        if cur is not None:
            if pts and pts[-1][0] == today:
                pts[-1] = (today, float(cur))
            else:
                pts.append((today, float(cur)))
        if pts:
            series[str(rid)] = pts
    return series


def _offseason_trend_baseline(pts, today, days_back):
    """The series point at (or just before) today - days_back, else
    the earliest point. Returns (date, value) or None."""
    if not pts:
        return None
    from datetime import timedelta
    target = today - timedelta(days=days_back)
    eligible = [p for p in pts if p[0] <= target]
    return eligible[-1] if eligible else pts[0]


def _offseason_value_trend_html(ctx: dict, prep: dict = None) -> str:
    """Value Trend rail card: the viewer's roster-value sparkline
    over the recorded window with its delta, plus the league's
    biggest value mover up and down over the last ~30 days.
    "" when the history store cannot support an honest series."""
    from app import (  # noqa: E402  (lazy: avoids a circular import)
        EASTERN,
        apply_te_premium,
        datetime,
        html,
    )

    viewer = ctx.get("viewer") or {}
    viewer_rid = viewer.get("viewer_roster_id")
    if not viewer_rid:
        return ""
    prep = prep if prep is not None else _offseason_prep(ctx)
    rosters = ctx.get("rosters") or []
    players_index = ctx.get("players_index") or {}
    players_by_roster = {
        str(r.get("roster_id")): [str(p) for p in (r.get("players") or [])]
        for r in rosters
    }
    all_ids = [pid for pids in players_by_roster.values() for pid in pids]
    rows = _offseason_value_history_rows(
        all_ids, _offseason_trend_column(ctx))
    if not rows:
        return ""
    pos_by_id = {
        pid: (players_index.get(pid) or {}).get("pos")
        for pids in players_by_roster.values() for pid in pids
    }
    tep = prep["tep"]
    pick_totals = {c["roster_id"]: c["pick_value"]
                   for c in prep["roster_cards"]}
    current_totals = {c["roster_id"]: c["roster_value"]
                      for c in prep["roster_cards"]}
    today = datetime.now(EASTERN).date()
    series = _offseason_trend_series(
        rows, players_by_roster, pos_by_id,
        lambda v, pos: apply_te_premium(v, pos, tep),
        pick_totals, current_totals, today)
    vpts = series.get(str(viewer_rid)) or []
    if len(vpts) < 2:
        return ""
    base = _offseason_trend_baseline(vpts, today, 90)
    if base is None:
        return ""
    span = (today - base[0]).days
    if span < 14:
        return ""
    cur_val = vpts[-1][1]
    delta = cur_val - base[1]
    _delta_cls = "up" if delta >= 0 else "dn"
    _delta_txt = f"{'+' if delta >= 0 else '-'}{abs(delta):,.0f}"

    # Sparkline geometry (date-proportional x, value-scaled y).
    _d0 = vpts[0][0]
    _x_span = max(1, (today - _d0).days)
    _vals = [v for _, v in vpts]
    _vmin, _vmax = min(_vals), max(_vals)
    _v_span = (_vmax - _vmin) or 1.0
    _coords = []
    for _d, _v in vpts:
        _x = 4 + (_d - _d0).days / _x_span * 252
        _y = 48 - (_v - _vmin) / _v_span * 40
        _coords.append(f"{_x:.1f},{_y:.1f}")
    _points = " ".join(_coords)
    _lx, _ly = _coords[-1].split(",")

    # League movers over the last ~30 days (same construction).
    mover_html = ""
    _movers = []
    for _rid, _pts in series.items():
        if len(_pts) < 2:
            continue
        _b30 = _offseason_trend_baseline(_pts, today, 30)
        if _b30 is None or (today - _b30[0]).days < 14:
            continue
        _movers.append((_rid, _pts[-1][1] - _b30[1],
                        (today - _b30[0]).days))
    if _movers:
        _names = {c["roster_id"]: c["team_name"]
                  for c in prep["roster_cards"]}
        _up = max(_movers, key=lambda m: m[1])
        _dn = min(_movers, key=lambda m: m[1])
        _span30 = _up[2]
        _mrow = []
        if _up[1] > 0:
            _mrow.append(
                f'<div class="osr-mover-row"><span class="osr-mover-team">'
                f'{html.escape(str(_names.get(_up[0], "Team")))}</span>'
                f'<span class="osr-delta up">+{_up[1]:,.0f}</span></div>')
        if _dn[1] < 0:
            _mrow.append(
                f'<div class="osr-mover-row"><span class="osr-mover-team">'
                f'{html.escape(str(_names.get(_dn[0], "Team")))}</span>'
                f'<span class="osr-delta dn">-{abs(_dn[1]):,.0f}</span></div>')
        if _mrow:
            mover_html = (
                f'<div class="osr-movers-head">Biggest movers, '
                f'last {_span30} days</div>' + "".join(_mrow))

    return f"""
        <section class="os-side-plain cc-st-card osr-card">
          <div class="cc-st-head">
            <div class="cc-st-head-icon"><i class="fa-solid fa-arrow-trend-up" aria-hidden="true"></i></div>
            <div class="cc-st-head-title"><h2 class="os-section-title">Value Trend</h2></div>
            <div class="cc-st-sub">Your roster value</div>
            <button type="button" class="card-collapse-toggle cc-head-toggle" aria-label="Toggle section" aria-expanded="true" data-target="osr-trend-body">&#9660;</button>
          </div>
          <div class="card-collapsible-body osr-body" id="osr-trend-body">
            <div class="osr-trend-top">
              <span class="osr-trend-val">{cur_val:,.0f}</span>
              <span class="osr-delta {_delta_cls}">{_delta_txt}</span>
              <span class="osr-trend-span">over {span} days</span>
            </div>
            <svg class="osr-spark" viewBox="0 0 260 56" preserveAspectRatio="none" aria-hidden="true">
              <polyline points="{_points}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"></polyline>
              <circle cx="{_lx}" cy="{_ly}" r="3.5" fill="#38bdf8"></circle>
            </svg>
            {mover_html}
          </div>
        </section>"""


def dashboard_offseason_trend_section_html(ctx: dict) -> str:
    """The viewer's Value Trend card for /api/dashboard-section."""
    if not ctx.get("offseason_mode"):
        return ""
    return _offseason_value_trend_html(ctx)


# ── Trade Matches (main column) ─────────────────────────────────────

def _offseason_pos_stats(pos_values: dict) -> dict:
    """{roster_id: {pos: (rank, value/median)}} for every team, the
    shared strength read behind Roster Shape and Trade Matches."""
    import statistics
    stats: Dict[str, Dict[str, tuple]] = {}
    teams = list(pos_values.keys())
    for pos in ("QB", "RB", "WR", "TE"):
        vals = [pos_values[t].get(pos, 0.0) for t in teams]
        med = statistics.median(vals) if vals else 0.0
        for t in teams:
            v = pos_values[t].get(pos, 0.0)
            rank = 1 + sum(1 for x in vals if x > v)
            ratio = (v / med) if med > 0 else (1.0 if v == 0 else 2.0)
            stats.setdefault(t, {})[pos] = (rank, ratio)
    return stats


def _offseason_trade_match_rows(pos_values: dict, viewer_rid,
                                pick_info: dict, limit: int = 3) -> list:
    """Pure trade-match construction. A match exists when another
    team's weakest position is the viewer's surplus position AND that
    team holds something that fits the viewer back: a surplus at the
    viewer's weak position (a two-way fit, ranked first) or draft
    picks. Fewer than `limit` rows when fewer honest matches exist;
    never a forced third."""
    viewer_rid = str(viewer_rid or "")
    if viewer_rid not in pos_values or len(pos_values) < 2:
        return []
    stats = _offseason_pos_stats(pos_values)

    def _surplus(st):
        return min(st, key=lambda p: (st[p][0], -st[p][1]))

    def _weak(st):
        return max(st, key=lambda p: (st[p][0], -st[p][1]))

    v_stats = stats[viewer_rid]
    surplus_pos = _surplus(v_stats)
    weak_pos = _weak(v_stats)

    matches = []
    for rid, st in stats.items():
        if rid == viewer_rid:
            continue
        their_weak = _weak(st)
        if their_weak != surplus_pos:
            continue
        their_surplus = _surplus(st)
        if their_surplus == weak_pos and their_surplus != surplus_pos:
            gives = (f"their {their_surplus} surplus fits "
                     f"your {weak_pos} hole")
            two_way = True
        else:
            info = pick_info.get(rid) or {}
            if not info.get("count"):
                continue
            gives = f"they hold {info['count']} pick" + (
                "s" if info["count"] != 1 else "")
            if info.get("firsts"):
                gives += " incl. a 1st"
            two_way = False
        matches.append({
            "roster_id": rid,
            "line": (f"Your {surplus_pos} surplus fits their "
                     f"{their_weak} hole · {gives}"),
            "two_way": two_way,
            "need_rank": st[their_weak][0],
        })
    matches.sort(key=lambda m: (not m["two_way"], -m["need_rank"]))
    return matches[:limit]


def _offseason_trade_matches_html(ctx: dict, prep: dict = None) -> str:
    """Trade Matches card: up to three teams whose hole is the
    viewer's surplus, with what they hold that fits back. Window
    pills come from the Teams page's own grade source. "" when the
    viewer has no roster or no honest match exists."""
    from app import html  # noqa: E402  (lazy: avoids a circular import)

    viewer = ctx.get("viewer") or {}
    viewer_rid = viewer.get("viewer_roster_id")
    if not viewer_rid:
        return ""
    prep = prep if prep is not None else _offseason_prep(ctx)
    pick_info = {
        c["roster_id"]: {"count": c["pick_count"],
                         "firsts": c["first_round_count"]}
        for c in prep["roster_cards"]
    }
    matches = _offseason_trade_match_rows(
        prep["pos_values"], viewer_rid, pick_info)
    if not matches:
        return ""
    names = {c["roster_id"]: c["team_name"] for c in prep["roster_cards"]}

    row_html = []
    for m in matches:
        _pill = ""
        try:
            from dashboard_services.ai.league_grades import (
                viewer_league_context_grade,
            )
            _gctx = dict(ctx)
            _gctx["model_value_table"] = prep["model_value_table"]
            _gd = viewer_league_context_grade(
                _gctx, m["roster_id"]) or {}
            _w = str(_gd.get("win_window") or "").strip()
            if _w and _w.lower() not in ("", "unknown"):
                _pill = (
                    f' <span class="osm-window-pill">'
                    f'{html.escape(_w)}</span>')
        except Exception:
            _pill = ""
        row_html.append(f"""
          <div class="osm-row">
            <div class="osm-team">{html.escape(str(names.get(m['roster_id'], 'Team')))}{_pill}</div>
            <div class="osm-line">{html.escape(m['line'])}</div>
          </div>""")

    return f"""
        <section class="os-card osm-card">
          <div class="os-section-head">
            <div class="os-section-head-content">
              <h2 class="os-section-title">Trade Matches</h2>
              <div class="os-section-subtitle">Your surplus fits their hole</div>
            </div>
          </div>
          {''.join(row_html)}
        </section>"""


def dashboard_offseason_matches_section_html(ctx: dict) -> str:
    """The viewer's Trade Matches card for /api/dashboard-section."""
    if not ctx.get("offseason_mode"):
        return ""
    return _offseason_trade_matches_html(ctx)
