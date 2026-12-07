"""Standings page HTML builder.

Moved from app.py so the Flask monolith can keep shrinking. Helpers that still
live in app.py are lazy-imported inside the builder (request time).
"""
from __future__ import annotations

import html as _html

def build_standings_body(ctx: dict) -> str:
    from app import (  # noqa: E402  (lazy: avoids a circular import at module load)
        _standings_available_weeks, _standings_panels, _standings_week_selector,
        build_standings_as_of_week,
    )

    # Live Standings Power Rankings card (in-season: all-play, PPG tie-break).
    # The week-selector re-renders past weeks with the performance
    # PowerScore, which is what past weeks can reconstruct faithfully, and
    # the latest week with this same blended list. The weekly recap follows
    # the same split, so the same week reads the same on both pages.
    try:
        from dashboard_services.ai.context_builders import build_power_rankings_context
        _pr_teams = (build_power_rankings_context(ctx) or {}).get("teams") or []
    except Exception:
        _pr_teams = []

    # Week-over-week power movement: recompute last week's ranking from the
    # week-capped ctx and diff ranks by roster_id (team names are not a
    # safe join key: they can carry trailing spaces team_stats strips).
    # Deterministic from weekly scores, so it works even if nobody visited
    # last week. Empty until 2+ finalized weeks exist; the card then shows
    # constant grey dashes.
    _prev_power_ranks = {}
    try:
        _weeks = _standings_available_weeks(ctx)
        if len(_weeks) >= 2:
            _capped = build_standings_as_of_week(ctx, _weeks[-2])
            _prev_teams = (
                build_power_rankings_context(_capped) or {}
            ).get("teams") or []
            _prev_power_ranks = {
                str(t.get("roster_id")): int(t.get("rank") or (i + 1))
                for i, t in enumerate(_prev_teams)
                if t.get("roster_id") is not None
            }
    except Exception:
        _prev_power_ranks = {}

    panels = _standings_panels(
        ctx, power_rankings=_pr_teams, prev_power_ranks=_prev_power_ranks)
    week_bar = _standings_week_selector(ctx, _standings_available_weeks(ctx))

    body = f"""
    <div class="std-rework">
    <div class="page-head"><div><h1 class="page-head-title">Standings</h1></div></div>
    {week_bar}
    <div id="stTilesInner">{panels.get('tiles', '')}</div>
    <div class="opt-seg st-sec-seg" role="tablist" aria-label="Standings sections">
      <button type="button" class="opt-seg-btn st-sec-btn active" role="tab" aria-selected="true" onclick="switchStandingsSection(this, 'standings')">Standings</button>
      <button type="button" class="opt-seg-btn st-sec-btn" role="tab" aria-selected="false" onclick="switchStandingsSection(this, 'power')">Power Rankings</button>
    </div>
    <div class="standings-main two-col-standings">
      <div class="standings-col st-sec-col-st">
        <!-- Clinch scenarios banner slot: stays empty unless the
             scenarios payload carries a live clinch object (exact
             window, at least one team able to clinch or be eliminated
             this week); app.js fills it and owns the modal. The
             standings table itself is untouched. -->
        <div data-clinch-banner data-platform="{_html.escape(str(ctx.get('platform') or ''), quote=True)}" data-league-id="{_html.escape(str(ctx.get('league_id') or ''), quote=True)}" data-season="{_html.escape(str(ctx.get('season') or ''), quote=True)}"></div>
        <div class="card">
          <div class="card-tabs">
            <div class="tab-strip">
              <button class="tab-btn active" data-tab="standings">Standings</button>
              <button class="tab-btn" data-tab="shares">Value Share</button>
              <label class="st-detail-toggle" title="Show extra stat columns">
                <input type="checkbox" id="stDetailToggle">
                <span class="st-detail-switch" aria-hidden="true"></span>
                <span>Detailed</span>
              </label>
            </div>
            <div class="tab-panels">
              <div class="tab-panel active" data-tab="standings">
                <div id="stStandingsInner">{panels['standings']}</div>
              </div>
              <div class="tab-panel standings-shares-panel" data-tab="shares">
                <div id="stSharesInner">{panels['shares']}</div>
              </div>
            </div>
          </div>
        </div>
      </div>
      <div class="standings-col st-sec-col-pw">
        <div id="stPowerInner">{panels['power']}</div>
      </div>
    </div>
    </div>
    <script>
    (function() {{
      var KEY = 'br-standings-detailed';
      function table() {{ return document.querySelector('table[data-page="standings"]'); }}
      // Re-applied after week-selector swaps re-render the table, so the
      // toggle state survives "Standings through Week N" changes.
      window.applyStandingsDetail = function() {{
        var on = false;
        try {{ on = localStorage.getItem(KEY) === '1'; }} catch (e) {{}}
        var t = table();
        if (t) t.classList.toggle('show-detail', on);
        var cb = document.getElementById('stDetailToggle');
        if (cb) cb.checked = on;
      }};
      // The playoff-rules confirm note is league-generic markup rendered
      // hidden in the cached body; reveal it only for a linked viewer.
      // Re-applied after week-selector swaps (the app.py swap handler calls
      // it alongside applyStandingsDetail).
      window.applyConfirmNoteGate = function() {{
        var linked = window._viewerRid !== undefined && window._viewerRid !== null
          && String(window._viewerRid) !== '';
        document.querySelectorAll('[data-confirm-note]').forEach(function(n) {{
          n.hidden = !linked;
        }});
      }};
      function init() {{
        window.applyConfirmNoteGate();
        var cb = document.getElementById('stDetailToggle');
        if (!cb || cb.__stDetailBound) return;
        cb.__stDetailBound = true;
        cb.addEventListener('change', function() {{
          try {{ localStorage.setItem(KEY, cb.checked ? '1' : '0'); }} catch (e) {{}}
          var t = table();
          if (t) t.classList.toggle('show-detail', cb.checked);
        }});
        window.applyStandingsDetail();
      }}
      if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
      else init();
    }})();
    </script>
    """

    return body
